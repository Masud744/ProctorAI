import argparse
import concurrent.futures
import io
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
import tempfile
import time
import zipfile

import cv2
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
from scipy import stats
import shap
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    CACHE_DIR,
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    RemoteZipReader,
    configure_publication_plots,
    export_latex_table,
    hf_download,
    save_json,
    seed_everything,
)
from huggingface_hub import hf_hub_url  # noqa: E402
from computer_vision.behavior_analysis.temporal_fusion import TemporalBehaviorScorer  # noqa: E402
from computer_vision.core.calibration import BaselineProfile, SessionCalibrator  # noqa: E402
from computer_vision.core.geometry import (  # noqa: E402
    FrameObservation,
    extract_landmark_metrics,
    legacy_head_pose_angles,
)
from computer_vision.core.temporal_features import FEATURE_NAMES, TemporalWindowExtractor  # noqa: E402

REPO_ID = "adnan0509/Student-Engagement-Detection"
ZIP_NAME = "DAiSEE.zip"
SEQ_BINS = 10
SEQ_CHANNELS = 12


def _load_daisee_metadata(zf: zipfile.ZipFile) -> pd.DataFrame:
    frames = []
    for split, csv_entry in [
        ("Train", "DAiSEE/Labels/TrainLabels.csv"),
        ("Validation", "DAiSEE/Labels/ValidationLabels.csv"),
        ("Test", "DAiSEE/Labels/TestLabels.csv"),
    ]:
        raw = zf.read(csv_entry)
        df = pd.read_csv(io.BytesIO(raw))
        df.columns = [c.strip() for c in df.columns]
        df["split"] = split
        df["clip_stem"] = (
            df["ClipID"].astype(str).str.strip().str.replace(".avi", "", regex=False).str.replace(".mp4", "", regex=False)
        )
        df["subject_id"] = df["clip_stem"].str[:6]
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)

    entry_map: dict[str, str] = {}
    for name in zf.namelist():
        if name.endswith(".avi") and "/DataSet/" in name:
            stem = Path(name).stem
            entry_map[stem] = name

    all_df["zip_entry"] = all_df["clip_stem"].map(entry_map)
    all_df = all_df.dropna(subset=["zip_entry"]).reset_index(drop=True)
    return all_df


def _extract_clip_metrics(
    clip_bytes: bytes,
    target_fps: float,
    face_detection,
    face_mesh,
) -> tuple[list[FrameObservation], list[tuple[float, float, bool]], float]:
    tmp_dir = "/dev/shm" if Path("/dev/shm").exists() else None
    fd, tmp_path = tempfile.mkstemp(suffix=".avi", dir=tmp_dir)
    os.write(fd, clip_bytes)
    os.close(fd)

    obs_list: list[FrameObservation] = []
    legacy_list: list[tuple[float, float, bool]] = []
    native_fps = 30.0
    try:
        cap = cv2.VideoCapture(tmp_path)
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if native_fps <= 1.0 or native_fps > 120.0:
            native_fps = 30.0
        step = max(1, int(round(native_fps / target_fps)))
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue

            ts = frame_idx / native_fps
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            det_res = face_detection.process(rgb)
            n_faces = len(det_res.detections) if det_res.detections else 0
            face_present = n_faces > 0

            obs = FrameObservation(
                timestamp=ts,
                face_present=face_present,
                face_count=n_faces,
                multiple_faces=n_faces > 1,
            )
            leg_p, leg_y, leg_fwd = 0.0, 0.0, True

            if face_present:
                mesh_res = face_mesh.process(rgb)
                if mesh_res.multi_face_landmarks:
                    lm = mesh_res.multi_face_landmarks[0].landmark
                    ear, mar, pose, gaze = extract_landmark_metrics(lm, w, h)
                    obs.ear = ear
                    obs.mar = mar
                    obs.yaw = pose.yaw
                    obs.pitch = pose.pitch
                    obs.roll = pose.roll
                    obs.gaze_offset = gaze
                    obs.landmarks_valid = True
                    obs.pose_valid = pose.valid
                    obs.within_envelope = pose.within_envelope
                    obs.reproj_error_px = pose.reproj_error_px
                    leg_p, leg_y, leg_fwd = legacy_head_pose_angles(lm, w, h)

            obs_list.append(obs)
            legacy_list.append((leg_p, leg_y, leg_fwd))
            frame_idx += 1
        cap.release()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return obs_list, legacy_list, native_fps


def _clip_to_sequence_tensor(obs_list: list[FrameObservation], baseline: BaselineProfile) -> np.ndarray:
    seq = np.zeros((SEQ_BINS, SEQ_CHANNELS), dtype=np.float32)
    if not obs_list:
        return seq
    max_t = max(o.timestamp for o in obs_list)
    dur = max(max_t, 1.0)
    bins: list[list[FrameObservation]] = [[] for _ in range(SEQ_BINS)]
    for o in obs_list:
        bi = min(SEQ_BINS - 1, int((o.timestamp / (dur + 1e-6)) * SEQ_BINS))
        bins[bi].append(o)

    ear_base = baseline.ear_baseline if baseline.ear_baseline > 1e-6 else 0.28
    for bi, b_obs in enumerate(bins):
        if not b_obs:
            continue
        n = float(len(b_obs))
        lm_obs = [x for x in b_obs if x.face_present and x.landmarks_valid]
        seq[bi, 0] = sum(1 for x in b_obs if x.face_present) / n
        seq[bi, 1] = sum(1 for x in b_obs if x.multiple_faces) / n
        away = sum(
            1
            for x in b_obs
            if (not x.face_present)
            or (not x.pose_valid)
            or (not x.within_envelope)
            or abs(x.yaw - baseline.yaw_offset) > baseline.yaw_tol
            or abs(x.pitch - baseline.pitch_offset) > baseline.pitch_tol
        )
        seq[bi, 2] = away / n
        if lm_obs:
            ears = np.array([x.ear for x in lm_obs], dtype=np.float32)
            mars = np.array([x.mar for x in lm_obs], dtype=np.float32)
            yaws = np.array([abs(x.yaw - baseline.yaw_offset) for x in lm_obs], dtype=np.float32)
            pitches = np.array([abs(x.pitch - baseline.pitch_offset) for x in lm_obs], dtype=np.float32)
            rolls = np.array([abs(x.roll - baseline.roll_offset) for x in lm_obs], dtype=np.float32)
            gazes = np.array([abs(x.gaze_offset - baseline.gaze_offset) for x in lm_obs], dtype=np.float32)
            seq[bi, 3] = float(np.mean(ears < baseline.ear_thresh))
            seq[bi, 4] = float(np.mean(ears / ear_base))
            seq[bi, 5] = float(np.std(ears))
            seq[bi, 6] = float(np.mean(mars))
            seq[bi, 7] = float(np.var(mars))
            seq[bi, 8] = float(np.mean(yaws))
            seq[bi, 9] = float(np.mean(pitches))
            seq[bi, 10] = float(np.mean(rolls))
            seq[bi, 11] = float(np.mean(gazes))
    return seq


def _legacy_clip_score(
    obs_list: list[FrameObservation],
    legacy_list: list[tuple[float, float, bool]],
    scorer: TemporalBehaviorScorer,
) -> float:
    if not obs_list:
        return 1.0
    probs = []
    for obs, (_lp, _ly, leg_fwd) in zip(obs_list, legacy_list):
        eyes_closed = obs.face_present and obs.landmarks_valid and (obs.ear < 0.20)
        talking = obs.face_present and obs.landmarks_valid and (obs.mar > 0.50)
        _, susp = scorer.score_legacy_heuristic(
            leg_fwd, eyes_closed, talking, False, obs.face_present, obs.multiple_faces
        )
        probs.append(susp / 100.0)
    return float(np.mean(probs))


def _obs_to_array(obs_list: list[FrameObservation]) -> np.ndarray:
    arr = np.zeros((len(obs_list), 12), dtype=np.float32)
    for i, o in enumerate(obs_list):
        arr[i] = (
            o.timestamp,
            1.0 if o.face_present else 0.0,
            1.0 if o.multiple_faces else 0.0,
            o.ear,
            o.mar,
            o.yaw,
            o.pitch,
            o.roll,
            o.gaze_offset,
            1.0 if o.landmarks_valid else 0.0,
            1.0 if o.pose_valid else 0.0,
            1.0 if o.within_envelope else 0.0,
        )
    return arr


def _array_to_obs(arr: np.ndarray) -> list[FrameObservation]:
    out = []
    for row in arr:
        fp = bool(row[1] > 0.5)
        mf = bool(row[2] > 0.5)
        out.append(
            FrameObservation(
                timestamp=float(row[0]),
                face_present=fp,
                face_count=2 if mf else (1 if fp else 0),
                multiple_faces=mf,
                ear=float(row[3]),
                mar=float(row[4]),
                yaw=float(row[5]),
                pitch=float(row[6]),
                roll=float(row[7]),
                gaze_offset=float(row[8]),
                landmarks_valid=bool(row[9] > 0.5),
                pose_valid=bool(row[10] > 0.5),
                within_envelope=bool(row[11] > 0.5),
            )
        )
    return out


def _process_zip_chunk(args: tuple[str, str, list[dict], float]) -> tuple[str, int, int]:
    chunk_path_str, zip_path_str, records, target_fps = args
    chunk_path = Path(chunk_path_str)
    if chunk_path.exists():
        data = pickle.loads(chunk_path.read_bytes())
        return chunk_path_str, len(data["items"]), data["skipped"]

    cv2.setNumThreads(1)
    fd = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    fm = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    scorer = TemporalBehaviorScorer()
    out: list[dict] = []
    skipped = 0
    try:
        with zipfile.ZipFile(zip_path_str, "r") as zf:
            for rec in records:
                try:
                    raw = zf.read(rec["zip_entry"])
                    obs_list, leg_list, native_fps = _extract_clip_metrics(raw, target_fps, fd, fm)
                except Exception:
                    skipped += 1
                    continue
                if len(obs_list) < 5:
                    skipped += 1
                    continue
                out.append(
                    {
                        "clip_stem": rec["clip_stem"],
                        "subject_id": rec["subject_id"],
                        "split": rec["split"],
                        "Engagement": int(rec["Engagement"]),
                        "Boredom": int(rec["Boredom"]),
                        "Confusion": int(rec["Confusion"]),
                        "Frustration": int(rec["Frustration"]),
                        "native_fps": native_fps,
                        "obs_arr": _obs_to_array(obs_list),
                        "legacy_risk": _legacy_clip_score(obs_list, leg_list, scorer),
                    }
                )
    finally:
        fd.close()
        fm.close()

    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_chunk = chunk_path.with_suffix(".tmp")
    tmp_chunk.write_bytes(pickle.dumps({"items": out, "skipped": skipped}))
    tmp_chunk.rename(chunk_path)
    return chunk_path_str, len(out), skipped


def extract_daisee_dataset(workers: int, target_fps: float = 10.0, keep_raw: bool = False) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    feat_pq = RESULTS_DIR / "daisee_window_features.parquet"
    seq_npz = RESULTS_DIR / "daisee_sequences.npz"
    fps_pq = RESULTS_DIR / "daisee_fps_invariance.parquet"
    if feat_pq.exists() and seq_npz.exists() and fps_pq.exists():
        print("Loading cached DAiSEE features, sequences, and FPS invariance data...")
        return pd.read_parquet(feat_pq), np.load(seq_npz)["X_seq"], pd.read_parquet(fps_pq)

    daisee_dir = DATA_DIR / "daisee"
    zip_path = hf_download(REPO_ID, ZIP_NAME, local_dir=daisee_dir)

    with zipfile.ZipFile(zip_path, "r") as zf:
        meta_df = _load_daisee_metadata(zf)
    print(f"DAiSEE matched clips: {len(meta_df)} across {meta_df['subject_id'].nunique()} subjects")

    # Sort chronologically by clip stem per subject so first-clip calibration is strictly causal
    meta_df = meta_df.sort_values(["subject_id", "clip_stem"]).reset_index(drop=True)
    records = meta_df.to_dict("records")
    chunk_dir = CACHE_DIR / "daisee_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks = [c for c in np.array_split(np.arange(len(records)), 60) if len(c) > 0]
    tasks = [
        (str(chunk_dir / f"chunk_{ci:03d}.pkl"), str(zip_path), [records[int(i)] for i in c], target_fps)
        for ci, c in enumerate(chunks)
    ]

    t0 = time.perf_counter()
    total_valid = 0
    total_skipped = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for ci, (c_path, n_ok, n_skip) in enumerate(ex.map(_process_zip_chunk, tasks), start=1):
            total_valid += n_ok
            total_skipped += n_skip
            if ci % 4 == 0 or ci == len(tasks):
                print(f"Chunk {ci}/{len(tasks)}: valid={total_valid}, skipped={total_skipped} ({time.perf_counter()-t0:.1f}s)...", flush=True)

    extracted: list[dict] = []
    for ci in range(len(tasks)):
        data = pickle.loads((chunk_dir / f"chunk_{ci:03d}.pkl").read_bytes())
        extracted.extend(data["items"])

    # Build per-subject causal session-start baseline from each subject's earliest clip
    by_subj: dict[str, list[dict]] = {}
    for item in extracted:
        by_subj.setdefault(item["subject_id"], []).append(item)
    subj_baselines: dict[str, BaselineProfile] = {}
    for subj, items in by_subj.items():
        items.sort(key=lambda x: x["clip_stem"])
        cal = SessionCalibrator(min_samples=25, max_warmup_sec=6.0)
        for o in _array_to_obs(items[0]["obs_arr"]):
            cal.update(o)
        subj_baselines[subj] = cal.profile

    # Compute window features under fixed baseline (no cal) vs causal subject baseline (with cal)
    rows = []
    seq_tensors = []
    default_base = BaselineProfile(calibrated=False)
    scorer = TemporalBehaviorScorer()

    for item in extracted:
        obs_list = _array_to_obs(item["obs_arr"])
        subj_base = subj_baselines[item["subject_id"]]

        ext_cal = TemporalWindowExtractor(window_sec=12.0, short_sec=2.0)
        ext_fix = TemporalWindowExtractor(window_sec=12.0, short_sec=2.0)
        feats_cal = {k: 0.0 for k in FEATURE_NAMES}
        feats_fix = {k: 0.0 for k in FEATURE_NAMES}

        for o in obs_list:
            feats_cal = ext_cal.update(o, subj_base)
            # Without canonical 3D envelope fix vs with fixed thresholds
            feats_fix = ext_fix.update(o, default_base)

        prior_cal = scorer.score(feats_cal, include_drivers=False).risk_probability
        prior_fix = scorer.score(feats_fix, include_drivers=False).risk_probability

        # S1 variant: canonical 3D pose off-axis without calibration or temporal ML prior
        s1_prob = float(np.clip(0.55 * feats_fix["off_axis_ratio"] + 0.35 * (1.0 - feats_fix["face_presence_ratio"]) + 0.15 * feats_fix["perclos"], 0.0, 1.0))

        row = {
            "clip_stem": item["clip_stem"],
            "subject_id": item["subject_id"],
            "split": item["split"],
            "Engagement": item["Engagement"],
            "Boredom": item["Boredom"],
            "Confusion": item["Confusion"],
            "Frustration": item["Frustration"],
            "low_engagement": int(item["Engagement"] <= 1),
            "disengaged_or_bored": int(item["Engagement"] <= 1 or item["Boredom"] >= 2),
            "n_frames": len(obs_list),
            "s0_legacy_risk": item["legacy_risk"],
            "s1_canonical_risk": s1_prob,
            "s2_calibrated_fixed_perclos": feats_cal["perclos"],
            "s3_prior_uncal_risk": prior_fix,
            "s3_prior_cal_risk": prior_cal,
            "cal_ready": int(subj_base.calibrated),
        }
        for k in FEATURE_NAMES:
            row[k] = float(feats_cal[k])
            row[f"uncal_{k}"] = float(feats_fix[k])
        rows.append(row)
        seq_tensors.append(_clip_to_sequence_tensor(obs_list, subj_base))

    feat_df = pd.DataFrame(rows)
    X_seq = np.stack(seq_tensors, axis=0)

    # Real-video FPS invariance check on 90 stratified Test/Val clips across 30, 15, and 10 FPS
    val_test = meta_df[meta_df["split"].isin(["Validation", "Test"])].copy()
    low_sub = val_test[val_test["Engagement"] <= 1].head(30)
    high_sub = val_test[val_test["Engagement"] >= 2].head(60)
    fps_sub = pd.concat([low_sub, high_sub], ignore_index=True).to_dict("records")

    fps_rows = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        fd = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
        fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
        try:
            for rec in fps_sub:
                try:
                    raw = zf.read(rec["zip_entry"])
                    obs30, _, _ = _extract_clip_metrics(raw, 30.0, fd, fm)
                except Exception:
                    continue
                if len(obs30) < 60:
                    continue
                base = subj_baselines.get(rec["subject_id"], default_base)
                vals = {}
                for rate, stride in [(30, 1), (15, 2), (10, 3)]:
                    sub_obs = obs30[::stride]
                    ext = TemporalWindowExtractor(window_sec=12.0, short_sec=2.0)
                    f_out = {k: 0.0 for k in FEATURE_NAMES}
                    for o in sub_obs:
                        f_out = ext.update(o, base)
                    vals[rate] = f_out
                fps_rows.append(
                    {
                        "clip_stem": rec["clip_stem"],
                        "perclos_30": vals[30]["perclos"],
                        "perclos_15": vals[15]["perclos"],
                        "perclos_10": vals[10]["perclos"],
                        "away_30": vals[30]["off_axis_ratio"],
                        "away_15": vals[15]["off_axis_ratio"],
                        "away_10": vals[10]["off_axis_ratio"],
                        "face_30": vals[30]["face_presence_ratio"],
                        "face_15": vals[15]["face_presence_ratio"],
                        "face_10": vals[10]["face_presence_ratio"],
                        "marvar_30": vals[30]["mar_var_short"],
                        "marvar_15": vals[15]["mar_var_short"],
                        "marvar_10": vals[10]["mar_var_short"],
                    }
                )
        finally:
            fd.close()
            fm.close()
    fps_df = pd.DataFrame(fps_rows)

    feat_df.to_parquet(feat_pq, index=False)
    np.savez_compressed(seq_npz, X_seq=X_seq)
    fps_df.to_parquet(fps_pq, index=False)
    shutil.rmtree(chunk_dir, ignore_errors=True)

    if not keep_raw:
        shutil.rmtree(daisee_dir, ignore_errors=True)
    return feat_df, X_seq, fps_df


class TemporalBiGRU(nn.Module):
    def __init__(self, in_dim: int = SEQ_CHANNELS, hidden: int = 32) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_dim, hidden, kernel_size=3, padding=1)
        self.act = nn.ReLU()
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.act(self.conv(x.transpose(1, 2))).transpose(1, 2)
        out, _ = self.gru(z)
        pooled = out.mean(dim=1)
        return self.head(pooled).squeeze(-1)


def _extract_fps_clip_bytes(args: tuple[str, bytes]) -> tuple[str, list[FrameObservation]] | None:
    stem, raw_bytes = args
    cv2.setNumThreads(1)
    fd = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
    try:
        obs30, _, _ = _extract_clip_metrics(raw_bytes, 30.0, fd, fm)
        return stem, obs30
    except Exception:
        return None
    finally:
        fd.close()
        fm.close()


def extract_expanded_fps_invariance(df_meta: pd.DataFrame, workers: int) -> pd.DataFrame:
    """Benchmark uniform, jittered, and burst-dropped frame rates across stratified DAiSEE clips."""
    exp_pq = RESULTS_DIR / "daisee_fps_expanded.parquet"
    if exp_pq.exists():
        print(f"Loading cached expanded FPS invariance from {exp_pq}")
        return pd.read_parquet(exp_pq)

    vt = df_meta[df_meta["split"].isin(["Validation", "Test"])].sort_values(["subject_id", "clip_stem"]).copy()
    # Select up to 3 stratified clips per subject across Val/Test (preferring one low_engagement if present)
    chosen_stems: list[str] = []
    chosen_subjs: list[str] = []
    for subj, grp in vt.groupby("subject_id", sort=True):
        lo = grp[grp["low_engagement"] == 1].head(1)
        hi = grp[grp["low_engagement"] == 0].head(2)
        picks = pd.concat([lo, hi]).drop_duplicates("clip_stem").head(3)
        for _, r in picks.iterrows():
            chosen_stems.append(str(r["clip_stem"]))
            chosen_subjs.append(str(subj))
        if len(chosen_stems) >= 90:
            break

    # Include each selected subject's earliest clip for exact causal SessionCalibrator initialization
    first_stems = {
        subj: str(df_meta[df_meta["subject_id"] == subj].sort_values("clip_stem").iloc[0]["clip_stem"])
        for subj in set(chosen_subjs)
    }
    needed_stems = sorted(set(chosen_stems) | set(first_stems.values()))

    print(f"Streaming {len(needed_stems)} DAiSEE clips via HTTP Range across {len(set(chosen_subjs))} subjects for expanded FPS test...")
    zip_url = hf_hub_url(REPO_ID, ZIP_NAME, repo_type="dataset")
    rz = RemoteZipReader(zip_url)
    stem_to_entry = {
        Path(name).stem: name for name in rz.entries if name.endswith(".avi") and "/DataSet/" in name
    }

    fetch_items = [(st, stem_to_entry[st]) for st in needed_stems if st in stem_to_entry]
    raw_map: dict[str, bytes] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as tex:
        futs = {tex.submit(rz.read_bytes, ent): st for st, ent in fetch_items}
        for fut in concurrent.futures.as_completed(futs):
            raw_map[futs[fut]] = fut.result()

    obs_map: dict[str, list[FrameObservation]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pex:
        for res in pex.map(_extract_fps_clip_bytes, list(raw_map.items())):
            if res is not None:
                st, obs30 = res
                obs_map[st] = obs30

    subj_bases: dict[str, BaselineProfile] = {}
    for subj, f_stem in first_stems.items():
        if f_stem not in obs_map:
            subj_bases[subj] = BaselineProfile(calibrated=False)
            continue
        cal = SessionCalibrator(min_samples=25, max_warmup_sec=6.0)
        for o in obs_map[f_stem][::3]:
            cal.update(o)
        subj_bases[subj] = cal.profile

    rng = np.random.default_rng(42)
    cue_keys = [
        "perclos", "off_axis_ratio", "face_presence_ratio", "mar_var_short",
        "max_away_sec", "ear_std", "blink_rate_per_min", "gaze_dev_mean",
        "yaw_abs_mean", "pitch_abs_mean",
    ]
    rows = []
    for st, subj in zip(chosen_stems, chosen_subjs):
        obs30 = obs_map.get(st, [])
        if len(obs30) < 60:
            continue
        base = subj_bases.get(subj, BaselineProfile(calibrated=False))

        # Build jittered (~15 Hz) and burst-dropped (10% frame drop in 5-frame bursts) schedules
        j_idx = [0]
        pos = 0
        while True:
            pos += int(rng.choice([1, 2, 3], p=[0.25, 0.50, 0.25]))
            if pos >= len(obs30):
                break
            j_idx.append(pos)
        n30 = len(obs30)
        burst_drop = set(range(n30 // 3, min(n30, n30 // 3 + 5))) | set(range((2 * n30) // 3, min(n30, (2 * n30) // 3 + 5)))
        regimes = {
            "30hz": obs30,
            "15hz": obs30[::2],
            "10hz": obs30[::3],
            "jitter15": [obs30[i] for i in j_idx],
            "burst10": [obs30[i] for i in range(n30) if i not in burst_drop],
        }
        rec: dict[str, object] = {"clip_stem": st, "subject_id": subj, "n30": n30}
        for reg_name, seq_obs in regimes.items():
            ext = TemporalWindowExtractor(window_sec=12.0, short_sec=2.0)
            out_f = {k: 0.0 for k in FEATURE_NAMES}
            for o in seq_obs:
                out_f = ext.update(o, base)
            for ck in cue_keys:
                rec[f"{ck}__{reg_name}"] = float(out_f[ck])
        rows.append(rec)

    exp_df = pd.DataFrame(rows)
    exp_df.to_parquet(exp_pq, index=False)
    return exp_df


def train_eval_seq_gru(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    epochs: int = 25,
) -> np.ndarray:
    seed_everything(seed)
    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    sd = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    X_tr_n = (X_tr - mu) / sd
    X_te_n = (X_te - mu) / sd

    pos_n = max(1, int(y_tr.sum()))
    neg_n = max(1, int(len(y_tr) - pos_n))
    pos_w = torch.tensor([min(15.0, neg_n / pos_n)], dtype=torch.float32)

    model = TemporalBiGRU()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    ds = torch.utils.data.TensorDataset(
        torch.tensor(X_tr_n, dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.float32),
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.inference_mode():
        probs = torch.sigmoid(model(torch.tensor(X_te_n, dtype=torch.float32))).numpy()
    return probs


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(y_true[mask]) - np.mean(y_prob[mask])))
    return ece


def _sens_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float = 0.10) -> float:
    neg = y_prob[y_true == 0]
    pos = y_prob[y_true == 1]
    if len(neg) == 0 or len(pos) == 0:
        return 0.0
    thr = float(np.quantile(neg, 1.0 - target_fpr))
    return float(np.mean(pos >= thr))


def _metrics(y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= thresh).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "sens10": _sens_at_fpr(y_true, y_prob, 0.10),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece": _expected_calibration_error(y_true, y_prob),
    }


def _make_tabular_models(pos_weight: float, seed: int) -> dict[str, object]:
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
            ]
        ),
        "LogisticRegression (Calibrated Prior)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight=None, random_state=seed)),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=seed,
            n_jobs=2,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=5,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=seed,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.04,
            num_leaves=23,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced",
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        ),
        "LightGBM (Calibrated Prior)": lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.04,
            num_leaves=23,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight=None,
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=250,
            learning_rate=0.04,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            random_state=seed,
            n_jobs=2,
            eval_metric="logloss",
        ),
    }


def evaluate_and_train(df: pd.DataFrame, X_seq: np.ndarray, fps_df: pd.DataFrame, exp_fps_df: pd.DataFrame) -> None:
    feat_cols = list(FEATURE_NAMES)
    uncal_cols = [f"uncal_{k}" for k in FEATURE_NAMES]

    X_cal = df[feat_cols].to_numpy(dtype=np.float64)
    X_uncal = df[uncal_cols].to_numpy(dtype=np.float64)
    y = df["low_engagement"].to_numpy(dtype=int)
    groups = df["subject_id"].to_numpy()

    tr_mask = df["split"].isin(["Train", "Validation"]).to_numpy()
    te_mask = (df["split"] == "Test").to_numpy()

    # 1. Official Subject-Disjoint Train+Val -> Test & 5-Fold Subject-Group CV across all 109 subjects
    gkf = GroupKFold(n_splits=5)
    seeds = [42, 43, 44]
    model_names = [
        "LogisticRegression",
        "LogisticRegression (Calibrated Prior)",
        "RandomForest",
        "HistGradientBoosting",
        "LightGBM",
        "LightGBM (Calibrated Prior)",
        "XGBoost",
        "1D-CNN+BiGRU",
    ]

    results_rows = []
    oof_store: dict[str, np.ndarray] = {}
    test_store: dict[str, np.ndarray] = {}
    fold_aucs: dict[str, list[float]] = {}
    cv_metrics_store: dict[str, list[dict[str, float]]] = {}
    te_metrics_store: dict[str, list[dict[str, float]]] = {}

    results_rows = []
    oof_store: dict[str, np.ndarray] = {}
    test_store: dict[str, np.ndarray] = {}
    fold_aucs: dict[str, list[float]] = {}
    cv_metrics_store: dict[str, list[dict[str, float]]] = {}
    te_metrics_store: dict[str, list[dict[str, float]]] = {}

    guarded_oof = np.zeros(len(y), dtype=np.float64)
    feat_records_all = df[feat_cols].to_dict(orient="records")

    for nm in model_names:
        cv_metrics_list, te_metrics_list = [], []
        last_oof = None
        last_te = None
        last_fold_auc = []

        for seed in seeds:
            oof = np.zeros(len(y), dtype=np.float64)
            f_aucs = []
            for tr_i, va_i in gkf.split(X_cal, y, groups):
                pos_w = float((len(y[tr_i]) - y[tr_i].sum()) / max(1, y[tr_i].sum()))
                if nm == "1D-CNN+BiGRU":
                    prob_va = train_eval_seq_gru(X_seq[tr_i], y[tr_i], X_seq[va_i], seed=seed)
                else:
                    clf = _make_tabular_models(pos_w, seed)[nm]
                    clf.fit(X_cal[tr_i], y[tr_i])
                    prob_va = clf.predict_proba(X_cal[va_i])[:, 1]
                    if nm == "LogisticRegression (Calibrated Prior)" and seed == 42:
                        sc_fold = TemporalBehaviorScorer()
                        sc_fold._model = clf
                        sc_fold._feature_names = list(FEATURE_NAMES)
                        sc_fold._mode = "trained_ml_fusion"
                        for idx_v in va_i:
                            guarded_oof[idx_v] = sc_fold.score(feat_records_all[idx_v], include_drivers=False).risk_probability
                oof[va_i] = prob_va
                f_aucs.append(float(roc_auc_score(y[va_i], prob_va)))

            cv_m = _metrics(y, oof)
            cv_metrics_list.append(cv_m)
            last_oof = oof
            last_fold_auc = f_aucs

            pos_w_tr = float((len(y[tr_mask]) - y[tr_mask].sum()) / max(1, y[tr_mask].sum()))
            if nm == "1D-CNN+BiGRU":
                prob_te = train_eval_seq_gru(X_seq[tr_mask], y[tr_mask], X_seq[te_mask], seed=seed)
            else:
                clf_te = _make_tabular_models(pos_w_tr, seed)[nm]
                clf_te.fit(X_cal[tr_mask], y[tr_mask])
                prob_te = clf_te.predict_proba(X_cal[te_mask])[:, 1]
            te_metrics_list.append(_metrics(y[te_mask], prob_te))
            last_te = prob_te

        oof_store[nm] = last_oof
        test_store[nm] = last_te
        fold_aucs[nm] = last_fold_auc
        cv_metrics_store[nm] = cv_metrics_list
        te_metrics_store[nm] = te_metrics_list

    # Fit deployed Train+Val LogisticRegression bundle first so Guarded Deployed is in both CV and Test tables
    pos_w_final = float((len(y[tr_mask]) - y[tr_mask].sum()) / max(1, y[tr_mask].sum()))
    final_logreg = _make_tabular_models(pos_w_final, 42)["LogisticRegression (Calibrated Prior)"]
    final_logreg.fit(X_cal[tr_mask], y[tr_mask])
    logreg_bg = final_logreg.named_steps["scaler"].transform(X_cal[tr_mask][:300])
    logreg_path = RESULTS_DIR / "proctor_fusion_logreg.joblib"
    joblib.dump({"model": final_logreg, "feature_names": FEATURE_NAMES, "background": logreg_bg}, logreg_path)

    prod_scorer = TemporalBehaviorScorer(model_path=logreg_path)
    te_records = df.loc[te_mask, feat_cols].to_dict(orient="records")
    guarded_test_probs = np.asarray([prod_scorer.score(rec, include_drivers=False).risk_probability for rec in te_records], dtype=np.float64)
    guarded_cv_metrics = _metrics(y, guarded_oof)
    guarded_test_metrics = _metrics(y[te_mask], guarded_test_probs)

    oof_store["Deployed Guarded LogReg"] = guarded_oof
    test_store["Deployed Guarded LogReg"] = guarded_test_probs
    cv_metrics_store["Deployed Guarded LogReg"] = [guarded_cv_metrics]
    te_metrics_store["Deployed Guarded LogReg"] = [guarded_test_metrics]

    # Subject-cluster bootstrap 95% CIs (1,000 resamples) across all 101 CV subjects & 19 Test subjects
    all_groups = groups
    unique_subjs_all = np.unique(all_groups)
    subj_idx_all = {sid: np.where(all_groups == sid)[0] for sid in unique_subjs_all}
    te_groups = groups[te_mask]
    unique_subjs_te = np.unique(te_groups)
    subj_idx_te = {sid: np.where(te_groups == sid)[0] for sid in unique_subjs_te}

    def _cluster_boot_ci(y_vec: np.ndarray, prob_vec: np.ndarray, s_ids: np.ndarray, s_map: dict, rng: np.random.Generator) -> dict[str, list[float]]:
        aucs, aps = [], []
        for _ in range(1000):
            picked = rng.choice(s_ids, size=len(s_ids), replace=True)
            idx = np.concatenate([s_map[sid] for sid in picked])
            yb = y_vec[idx]
            if len(np.unique(yb)) < 2:
                continue
            aucs.append(float(roc_auc_score(yb, prob_vec[idx])))
            aps.append(float(average_precision_score(yb, prob_vec[idx])))
        return {
            "auroc_ci95": [float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))],
            "auprc_ci95": [float(np.quantile(aps, 0.025)), float(np.quantile(aps, 0.975))],
        }

    rng_ci = np.random.default_rng(42)
    model_boot_cis: dict[str, dict] = {}
    all_eval_names = model_names + ["Deployed Guarded LogReg"]
    for nm in all_eval_names:
        cv_ci = _cluster_boot_ci(y, oof_store[nm], unique_subjs_all, subj_idx_all, rng_ci)
        te_ci = _cluster_boot_ci(y[te_mask], test_store[nm], unique_subjs_te, subj_idx_te, rng_ci)
        model_boot_cis[nm] = {"cv": cv_ci, "test": te_ci}

        cvm = cv_metrics_store[nm]
        tem = te_metrics_store[nm]
        cv_auc_m = float(np.mean([m["auroc"] for m in cvm]))
        cv_ap_m = float(np.mean([m["auprc"] for m in cvm]))
        cv_s10_m = float(np.mean([m["sens10"] for m in cvm]))
        te_auc_m = float(np.mean([m["auroc"] for m in tem]))
        te_ap_m = float(np.mean([m["auprc"] for m in tem]))
        te_br_m = float(np.mean([m["brier"] for m in tem]))

        results_rows.append(
            {
                "Model": nm,
                "5-Fold CV AUROC": f"{cv_auc_m:.3f} [{cv_ci['auroc_ci95'][0]:.3f}, {cv_ci['auroc_ci95'][1]:.3f}]",
                "5-Fold CV AUPRC": f"{cv_ap_m:.3f} [{cv_ci['auprc_ci95'][0]:.3f}, {cv_ci['auprc_ci95'][1]:.3f}]",
                "CV Sens@10%FPR": f"{cv_s10_m:.3f}",
                "Off. Test AUROC": f"{te_auc_m:.3f} [{te_ci['auroc_ci95'][0]:.3f}, {te_ci['auroc_ci95'][1]:.3f}]",
                "Off. Test AUPRC": f"{te_ap_m:.3f} [{te_ci['auprc_ci95'][0]:.3f}, {te_ci['auprc_ci95'][1]:.3f}]",
                "Off. Test Brier": f"{te_br_m:.3f}",
            }
        )

    comp_df = pd.DataFrame(results_rows)
    comp_df.to_csv(RESULTS_DIR / "table4_daisee_models.csv", index=False)
    export_latex_table(
        comp_df,
        RESULTS_DIR / "table4_daisee_models.tex",
        caption="Temporal fusion model comparison on DAiSEE subject-disjoint 5-fold CV (101 subjects) and official test split (19 subjects), showing mean performance with 1,000-resample subject-cluster bootstrap 95\\% CIs.",
        label="tab:daisee_models",
    )

    # 2. Progressive Ablation (S0..S4e) including Uncalibrated 16-Cue LogReg and Deployed Guarded LogReg
    uncal_lr_cv_list, uncal_lr_te_list = [], []
    uncal_lgb_cv_list, uncal_lgb_te_list = [], []
    pos_w_tr = float((len(y[tr_mask]) - y[tr_mask].sum()) / max(1, y[tr_mask].sum()))
    for seed in seeds:
        oof_lr_nc = np.zeros(len(y), dtype=np.float64)
        oof_lgb_nc = np.zeros(len(y), dtype=np.float64)
        for tr_i, va_i in gkf.split(X_uncal, y, groups):
            pos_w = float((len(y[tr_i]) - y[tr_i].sum()) / max(1, y[tr_i].sum()))
            clf_lr = _make_tabular_models(pos_w, seed)["LogisticRegression"]
            clf_lr.fit(X_uncal[tr_i], y[tr_i])
            oof_lr_nc[va_i] = clf_lr.predict_proba(X_uncal[va_i])[:, 1]

            clf_lg = _make_tabular_models(pos_w, seed)["LightGBM"]
            clf_lg.fit(X_uncal[tr_i], y[tr_i])
            oof_lgb_nc[va_i] = clf_lg.predict_proba(X_uncal[va_i])[:, 1]

        uncal_lr_cv_list.append(_metrics(y, oof_lr_nc))
        uncal_lgb_cv_list.append(_metrics(y, oof_lgb_nc))

        clf_lr_te = _make_tabular_models(pos_w_tr, seed)["LogisticRegression"]
        clf_lr_te.fit(X_uncal[tr_mask], y[tr_mask])
        uncal_lr_te_list.append(_metrics(y[te_mask], clf_lr_te.predict_proba(X_uncal[te_mask])[:, 1]))

        clf_lg_te = _make_tabular_models(pos_w_tr, seed)["LightGBM"]
        clf_lg_te.fit(X_uncal[tr_mask], y[tr_mask])
        uncal_lgb_te_list.append(_metrics(y[te_mask], clf_lg_te.predict_proba(X_uncal[te_mask])[:, 1]))

    def _mean_metrics(m_list: list[dict[str, float]]) -> dict[str, float]:
        keys = m_list[0].keys()
        return {k: float(np.mean([m[k] for m in m_list])) for k in keys}

    ablation_specs = [
        ("S0: Legacy Heuristic + Pixel solvePnP", _metrics(y, df["s0_legacy_risk"].to_numpy()), _metrics(y[te_mask], df.loc[te_mask, "s0_legacy_risk"].to_numpy())),
        ("S1: Canonical 3D SQPNP Heuristic", _metrics(y, df["s1_canonical_risk"].to_numpy()), _metrics(y[te_mask], df.loc[te_mask, "s1_canonical_risk"].to_numpy())),
        ("S2a: Prior Formula (No Calibration)", _metrics(y, df["s3_prior_uncal_risk"].to_numpy()), _metrics(y[te_mask], df.loc[te_mask, "s3_prior_uncal_risk"].to_numpy())),
        ("S2b: 16-Cue LogReg (No Calibration)", _mean_metrics(uncal_lr_cv_list), _mean_metrics(uncal_lr_te_list)),
        ("S3: Prior Formula (+ Session Calibration)", _metrics(y, df["s3_prior_cal_risk"].to_numpy()), _metrics(y[te_mask], df.loc[te_mask, "s3_prior_cal_risk"].to_numpy())),
        ("S4a: + LightGBM Fusion (Without Calibration)", _mean_metrics(uncal_lgb_cv_list), _mean_metrics(uncal_lgb_te_list)),
        ("S4b: + LightGBM Fusion (Calibrated Features)", _mean_metrics(cv_metrics_store["LightGBM"]), _mean_metrics(te_metrics_store["LightGBM"])),
        ("S4c: + Linear Log-Odds (Balanced LogReg)", _mean_metrics(cv_metrics_store["LogisticRegression"]), _mean_metrics(te_metrics_store["LogisticRegression"])),
        ("S4d: + Linear Log-Odds (Prior-Calibrated)", _mean_metrics(cv_metrics_store["LogisticRegression (Calibrated Prior)"]), _mean_metrics(te_metrics_store["LogisticRegression (Calibrated Prior)"])),
        ("S4e: + Guarded Prior-Cal. (Deployed Bundle)", guarded_cv_metrics, guarded_test_metrics),
    ]

    ablation_rows = []
    # Subject-level AUROC across subjects with both engagement classes (0/1 and 2/3)
    s0_all = df["s0_legacy_risk"].to_numpy()
    s4_all = oof_store["LogisticRegression"]
    subj_s0_aucs, subj_s4_aucs = [], []
    for _, g_idx in df.groupby("subject_id").groups.items():
        idx = np.asarray(list(g_idx))
        ys = y[idx]
        if len(np.unique(ys)) == 2:
            subj_s0_aucs.append(float(roc_auc_score(ys, s0_all[idx])))
            subj_s4_aucs.append(float(roc_auc_score(ys, s4_all[idx])))

    for name, m, m_te in ablation_specs:
        ablation_rows.append(
            {
                "Pipeline Stage": name,
                "CV AUROC": f"{m['auroc']:.3f}",
                "CV AUPRC": f"{m['auprc']:.3f}",
                "CV Sens@10%FPR": f"{m['sens10']:.3f}",
                "CV Bal. Acc": f"{m['bal_acc']:.3f}",
                "Test AUROC": f"{m_te['auroc']:.3f}",
                "CV Brier": f"{m['brier']:.3f}",
            }
        )
    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(RESULTS_DIR / "table5_progressive_ablation.csv", index=False)
    export_latex_table(
        abl_df,
        RESULTS_DIR / "table5_progressive_ablation.tex",
        caption="Progressive system ablation across 101 DAiSEE subjects (10-second single-webcam clips).",
        label="tab:progressive_ablation",
    )

    wilc_stat, wilc_p = stats.wilcoxon(subj_s0_aucs, subj_s4_aucs) if len(subj_s0_aucs) >= 6 else (0.0, 1.0)

    # Subject-cluster bootstrap (1,000 resamples) for threshold-free pairwise AUROC & AUPRC differences
    rng_boot = np.random.default_rng(42)
    unique_subjs = unique_subjs_all
    subj_to_idx = subj_idx_all
    p_s4c_oof = oof_store["LogisticRegression"]
    p_s4d_oof = oof_store["LogisticRegression (Calibrated Prior)"]
    pairwise_targets = ["RandomForest", "HistGradientBoosting", "LightGBM", "XGBoost", "1D-CNN+BiGRU"]
    pairwise_auroc_diffs: dict[str, list[float]] = {k: [] for k in pairwise_targets}
    d_auc_s4c, d_ap_s4c, d_ap_s4d = [], [], []
    for _ in range(1000):
        sampled = rng_boot.choice(unique_subjs, size=len(unique_subjs), replace=True)
        b_idx = np.concatenate([subj_to_idx[sid] for sid in sampled])
        yb = y[b_idx]
        if len(np.unique(yb)) < 2:
            continue
        auc_0 = float(roc_auc_score(yb, s0_all[b_idx]))
        ap_0 = float(average_precision_score(yb, s0_all[b_idx]))
        auc_c = float(roc_auc_score(yb, p_s4c_oof[b_idx]))
        d_auc_s4c.append(auc_c - auc_0)
        d_ap_s4c.append(float(average_precision_score(yb, p_s4c_oof[b_idx])) - ap_0)
        d_ap_s4d.append(float(average_precision_score(yb, p_s4d_oof[b_idx])) - ap_0)
        for tgt in pairwise_targets:
            pairwise_auroc_diffs[tgt].append(auc_c - float(roc_auc_score(yb, oof_store[tgt][b_idx])))

    pairwise_summary = {
        tgt: {
            "mean_diff": float(np.mean(vals)),
            "ci95": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))],
        }
        for tgt, vals in pairwise_auroc_diffs.items()
    }

    # Calibration-clip exclusion sensitivity (remove each subject's earliest initialization clip)
    df_sorted = df.sort_values(["subject_id", "clip_stem"]).copy()
    is_cal_clip = df_sorted.groupby("subject_id").cumcount() == 0
    keep_noncal = (~is_cal_clip).reindex(df.index).to_numpy()
    df_nc = df.loc[keep_noncal].reset_index(drop=True)
    X_nc = df_nc[feat_cols].to_numpy(dtype=np.float64)
    y_nc = df_nc["low_engagement"].to_numpy(dtype=int)
    g_nc = df_nc["subject_id"].to_numpy()
    tr_nc = df_nc["split"].isin(["Train", "Validation"]).to_numpy()
    te_nc = (df_nc["split"] == "Test").to_numpy()

    oof_nc_cal = np.zeros(len(y_nc), dtype=np.float64)
    for tr_i, va_i in gkf.split(X_nc, y_nc, g_nc):
        pw = float((len(y_nc[tr_i]) - y_nc[tr_i].sum()) / max(1, y_nc[tr_i].sum()))
        c_tmp = _make_tabular_models(pw, 42)["LogisticRegression"]
        c_tmp.fit(X_nc[tr_i], y_nc[tr_i])
        oof_nc_cal[va_i] = c_tmp.predict_proba(X_nc[va_i])[:, 1]
    c_nc_te = _make_tabular_models(1.0, 42)["LogisticRegression (Calibrated Prior)"]
    c_nc_te.fit(X_nc[tr_nc], y_nc[tr_nc])
    nc_te_prob = c_nc_te.predict_proba(X_nc[te_nc])[:, 1]

    # Direct false eye-closure rate across engaged subjects (Engagement >= 2): Fixed 0.20 vs MAD calibration
    eng_df = df[df["Engagement"] >= 2]
    subj_perclos = eng_df.groupby("subject_id")[["uncal_perclos", "perclos"]].mean()
    _, perclos_wilc_p = stats.wilcoxon(subj_perclos["uncal_perclos"], subj_perclos["perclos"])

    # Alert burden on non-cheating DAiSEE Test split (1,638 clips * 10 s = 4.55 hr)
    test_hours = float(te_mask.sum() * 10.0 / 3600.0)
    pure_te_probs = test_store["LogisticRegression (Calibrated Prior)"]
    pure_alerts_n = int(np.sum(pure_te_probs >= 0.50))
    guarded_alerts_n = int(np.sum(guarded_test_probs >= 0.50))
    guarded_top_drivers: dict[str, int] = {}
    for rec in te_records:
        out_r = prod_scorer.score(rec, include_drivers=True)
        if out_r.suspicious_score >= 50 and out_r.top_risk_drivers:
            drv = out_r.top_risk_drivers[0][0]
            guarded_top_drivers[drv] = guarded_top_drivers.get(drv, 0) + 1

    # Uncalibrated vs calibrated LogReg & secondary Boredom sensitivity checks
    uncal_oof = np.zeros(len(y), dtype=np.float64)
    for tr_i, va_i in gkf.split(X_uncal, y, groups):
        c_u = _make_tabular_models(1.0, 42)["LogisticRegression"]
        c_u.fit(X_uncal[tr_i], y[tr_i])
        uncal_oof[va_i] = c_u.predict_proba(X_uncal[va_i])[:, 1]
    c_ute = _make_tabular_models(1.0, 42)["LogisticRegression"]
    c_ute.fit(X_uncal[tr_mask], y[tr_mask])
    uncal_test_auc = float(roc_auc_score(y[te_mask], c_ute.predict_proba(X_uncal[te_mask])[:, 1]))

    y_sec = df["disengaged_or_bored"].to_numpy(dtype=int)
    sec_oof = np.zeros(len(y_sec), dtype=np.float64)
    for tr_i, va_i in gkf.split(X_cal, y_sec, groups):
        c_s = _make_tabular_models(1.0, 42)["LogisticRegression"]
        c_s.fit(X_cal[tr_i], y_sec[tr_i])
        sec_oof[va_i] = c_s.predict_proba(X_cal[va_i])[:, 1]

    # 3. Train and persist final LightGBM and winning Calibrated LogReg models on Train+Val (plus package copy)
    final_lgbm = _make_tabular_models(pos_w_final, 42)["LightGBM (Calibrated Prior)"]
    final_lgbm.fit(X_cal[tr_mask], y[tr_mask])
    lgbm_path = RESULTS_DIR / "proctor_fusion_lgbm.joblib"
    joblib.dump({"model": final_lgbm, "feature_names": FEATURE_NAMES}, lgbm_path)
    pkg_bundle_path = ROOT_DIR / "computer_vision" / "behavior_analysis" / "temporal_fusion_model.joblib"
    joblib.dump({"model": final_logreg, "feature_names": FEATURE_NAMES, "background": logreg_bg}, pkg_bundle_path)

    explainer_lin = shap.LinearExplainer(final_logreg.named_steps["clf"], logreg_bg)
    x_te_scaled = final_logreg.named_steps["scaler"].transform(X_cal[te_mask])
    lin_shap = np.asarray(explainer_lin.shap_values(x_te_scaled))
    lin_shap_df = pd.DataFrame(
        {"feature": feat_cols, "mean_abs_shap": np.abs(lin_shap).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    lin_shap_df.to_csv(RESULTS_DIR / "daisee_shap_importance_logreg.csv", index=False)

    explainer = shap.TreeExplainer(final_lgbm)
    shap_vals = explainer.shap_values(X_cal[te_mask])
    if isinstance(shap_vals, list):
        sv_pos = np.asarray(shap_vals[-1])
    elif getattr(shap_vals, "ndim", 2) == 3:
        sv_pos = np.asarray(shap_vals)[:, :, -1]
    else:
        sv_pos = np.asarray(shap_vals)

    mean_abs_shap = np.abs(sv_pos).mean(axis=0)
    shap_df = pd.DataFrame({"feature": feat_cols, "mean_abs_shap": mean_abs_shap}).sort_values(
        "mean_abs_shap", ascending=False
    )
    shap_df.to_csv(RESULTS_DIR / "daisee_shap_importance.csv", index=False)

    # Figures: Ablation + SHAP
    configure_publication_plots()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))

    short_labels = ["S0\nLeg.", "S1\n3D", "S2a\nPr-", "S2b\nLR-", "S3\nCal.", "S4a\nLGB-", "S4b\nLGB+", "S4c\nLR+", "S4d\nLRc", "S4e\nGrd"]
    cv_aucs = [float(r["CV AUROC"]) for r in ablation_rows]
    cv_aps = [float(r["CV AUPRC"]) for r in ablation_rows]
    x = np.arange(len(short_labels))
    w_bar = 0.36
    axes[0].bar(x - w_bar / 2, cv_aucs, width=w_bar, label="AUROC", color="#0072b2", edgecolor="black", linewidth=0.5)
    axes[0].bar(x + w_bar / 2, cv_aps, width=w_bar, label="PR-AUC (AUPRC)", color="#e69f00", edgecolor="black", linewidth=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=7)
    axes[0].set_ylabel("5-Fold Subject-Disjoint Score")
    axes[0].set_title("(a) Progressive Ablation Across Stages")
    axes[0].legend(frameon=False, loc="upper left", fontsize=7.5)

    top_shap = lin_shap_df.head(10).iloc[::-1]
    axes[1].barh(top_shap["feature"], top_shap["mean_abs_shap"], color="#009e73", edgecolor="black", linewidth=0.5)
    axes[1].set_xlabel("Mean $|\\mathrm{SHAP}|$ Contribution (Linear Log-Odds)")
    axes[1].set_title("(b) Top-10 Global SHAP Risk Drivers")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_daisee_ablation_and_shap.pdf", bbox_inches="tight")
    plt.close(fig)

    # FPS invariance stats & plot
    fps_summary = {}
    if not fps_df.empty:
        for col in ["perclos", "away", "face", "marvar"]:
            diff_15 = np.abs(fps_df[f"{col}_30"] - fps_df[f"{col}_15"])
            diff_10 = np.abs(fps_df[f"{col}_30"] - fps_df[f"{col}_10"])
            r_15 = float(np.corrcoef(fps_df[f"{col}_30"], fps_df[f"{col}_15"])[0, 1]) if fps_df[f"{col}_30"].std() > 1e-8 else 1.0
            r_10 = float(np.corrcoef(fps_df[f"{col}_30"], fps_df[f"{col}_10"])[0, 1]) if fps_df[f"{col}_30"].std() > 1e-8 else 1.0
            fps_summary[col] = {
                "mae_30_vs_15": float(diff_15.mean()),
                "mae_30_vs_10": float(diff_10.mean()),
                "pearson_30_vs_15": r_15,
                "pearson_30_vs_10": r_10,
            }

    # Expanded real-video FPS + jittered/burst-drop invariance across 10 cues
    exp_fps_summary: dict[str, dict[str, dict[str, float]]] = {}
    if not exp_fps_df.empty:
        cue_keys = [
            "perclos", "off_axis_ratio", "face_presence_ratio", "mar_var_short",
            "max_away_sec", "ear_std", "blink_rate_per_min", "gaze_dev_mean",
            "yaw_abs_mean", "pitch_abs_mean",
        ]
        for ck in cue_keys:
            base_vals = exp_fps_df[f"{ck}__30hz"].to_numpy()
            c_map: dict[str, dict[str, float]] = {}
            for reg in ("15hz", "10hz", "jitter15", "burst10"):
                cmp_vals = exp_fps_df[f"{ck}__{reg}"].to_numpy()
                mae_v = float(np.mean(np.abs(base_vals - cmp_vals)))
                r_v = (
                    float(np.corrcoef(base_vals, cmp_vals)[0, 1])
                    if (np.std(base_vals) > 1e-8 and np.std(cmp_vals) > 1e-8)
                    else 1.0
                )
                c_map[reg] = {"mae": mae_v, "r": r_v}
            exp_fps_summary[ck] = c_map

    meta = {
        "total_clips": int(len(df)),
        "total_subjects": int(df["subject_id"].nunique()),
        "positive_low_engagement": int(y.sum()),
        "positive_rate": float(y.mean()),
        "official_test_clips": int(te_mask.sum()),
        "official_test_subjects": int(df.loc[te_mask, "subject_id"].nunique()),
        "dual_class_subjects_wilcoxon_n": int(len(subj_s0_aucs)),
        "wilcoxon_s0_vs_s4b_subject_auc_p": float(wilc_p),
        "bootstrap_s4c_vs_s0_auroc_diff_mean": float(np.mean(d_auc_s4c)),
        "bootstrap_s4c_vs_s0_auroc_diff_ci95": [float(np.quantile(d_auc_s4c, 0.025)), float(np.quantile(d_auc_s4c, 0.975))],
        "bootstrap_s4c_vs_s0_auprc_diff_mean": float(np.mean(d_ap_s4c)),
        "bootstrap_s4c_vs_s0_auprc_diff_ci95": [float(np.quantile(d_ap_s4c, 0.025)), float(np.quantile(d_ap_s4c, 0.975))],
        "bootstrap_s4d_vs_s0_auprc_diff_mean": float(np.mean(d_ap_s4d)),
        "bootstrap_s4d_vs_s0_auprc_diff_ci95": [float(np.quantile(d_ap_s4d, 0.025)), float(np.quantile(d_ap_s4d, 0.975))],
        "pairwise_s4c_auroc_diff_ci95": pairwise_summary,
        "model_bootstrap_ci95": model_boot_cis,
        "calibration_clip_excluded_n": int(len(y_nc)),
        "calibration_clip_excluded_cv_auroc": float(roc_auc_score(y_nc, oof_nc_cal)),
        "calibration_clip_excluded_test_auroc": float(roc_auc_score(y_nc[te_nc], nc_te_prob)),
        "calibration_clip_excluded_test_auprc": float(average_precision_score(y_nc[te_nc], nc_te_prob)),
        "engaged_subjects_uncal_perclos_mean": float(subj_perclos["uncal_perclos"].mean()),
        "engaged_subjects_cal_perclos_mean": float(subj_perclos["perclos"].mean()),
        "engaged_subjects_perclos_wilcoxon_p": float(perclos_wilc_p),
        "engaged_subjects_uncal_perclos_gt15_count": int((subj_perclos["uncal_perclos"] > 0.15).sum()),
        "engaged_subjects_cal_perclos_gt15_count": int((subj_perclos["perclos"] > 0.15).sum()),
        "test_hours": test_hours,
        "test_pure_logreg_alerts_ge50_count": pure_alerts_n,
        "test_pure_logreg_alerts_ge50_rate": float(pure_alerts_n / te_mask.sum()),
        "test_pure_logreg_alerts_per_hr": float(pure_alerts_n / test_hours),
        "test_guarded_alerts_ge50_count": guarded_alerts_n,
        "test_guarded_alerts_ge50_rate": float(guarded_alerts_n / te_mask.sum()),
        "test_guarded_alerts_per_hr": float(guarded_alerts_n / test_hours),
        "test_guarded_alert_top_drivers": guarded_top_drivers,
        "uncal_logreg_cv_auc": float(roc_auc_score(y, uncal_oof)),
        "uncal_logreg_test_auc": uncal_test_auc,
        "secondary_disengaged_or_bored_cv_auc": float(roc_auc_score(y_sec, sec_oof)),
        "saved_model_mode": prod_scorer.mode,
        "guarded_cv_auroc": float(guarded_cv_metrics["auroc"]),
        "guarded_cv_auprc": float(guarded_cv_metrics["auprc"]),
        "guarded_cv_brier": float(guarded_cv_metrics["brier"]),
        "guarded_test_auroc": float(guarded_test_metrics["auroc"]),
        "guarded_test_auprc": float(guarded_test_metrics["auprc"]),
        "guarded_test_brier": float(guarded_test_metrics["brier"]),
        "fps_invariance": fps_summary,
        "fps_expanded_n_clips": int(len(exp_fps_df)),
        "fps_expanded_n_subjects": int(exp_fps_df["subject_id"].nunique()) if not exp_fps_df.empty else 0,
        "fps_expanded_summary": exp_fps_summary,
    }
    save_json(meta, RESULTS_DIR / "exp4_daisee_summary.json")
    print("\n=== EXP-04 DAiSEE MODEL COMPARISON ===")
    print(comp_df.to_string(index=False))
    print("\n=== EXP-04 PROGRESSIVE ABLATION ===")
    print(abl_df.to_string(index=False))
    print("\nMETA:", meta)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, min(5, (os.cpu_count() or 4) - 1)))
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--keep-raw", action="store_true")
    args = parser.parse_args()

    seed_everything(42)
    df, X_seq, fps_df = extract_daisee_dataset(workers=args.workers, target_fps=args.fps, keep_raw=args.keep_raw)
    exp_fps_df = extract_expanded_fps_invariance(df, workers=args.workers)
    evaluate_and_train(df, X_seq, fps_df, exp_fps_df)


if __name__ == "__main__":
    main()
