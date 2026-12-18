import argparse
import concurrent.futures
import math
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request
import zipfile

import cv2
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    configure_publication_plots,
    export_latex_table,
    hf_download,
    save_json,
    seed_everything,
)
from computer_vision.core.geometry import (  # noqa: E402
    estimate_head_pose,
    legacy_head_pose_angles,
)

BIWI_URLS = {
    "BK-1.zip": "https://huggingface.co/datasets/ZihanWang1029/BIWI/resolve/main/BIWI/BK-1.zip",
    "BK-2.zip": "https://huggingface.co/datasets/ZihanWang1029/BIWI/resolve/main/BIWI/BK-2.zip",
}

SEQ_TO_SUBJECT = {
    "01": "F01", "02": "F02", "03": "F03", "04": "F04",
    "05": "F05", "06": "F06", "07": "M01", "08": "M02",
    "09": "M03", "10": "M04", "11": "M05", "12": "M06",
    "13": "M07", "14": "M08", "15": "F03", "16": "M09",
    "17": "M10", "18": "F05", "19": "M11", "20": "M12",
    "21": "F02", "22": "M01", "23": "M13", "24": "M14",
}


def download_file_resumable(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    head_req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(head_req, timeout=30) as resp:
        expected = int(resp.headers["Content-Length"])

    if dest.exists() and dest.stat().st_size == expected:
        print(f"Already downloaded: {dest.name} ({expected / 1e6:.1f} MB)")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    pos = tmp.stat().st_size if tmp.exists() else 0
    if pos > expected:
        pos = 0
        tmp.unlink(missing_ok=True)

    print(f"Downloading {dest.name} ({expected / 1e6:.1f} MB, resume={pos / 1e6:.1f} MB)...")
    t0 = time.perf_counter()
    while pos < expected:
        req = urllib.request.Request(
            url,
            headers={"Range": f"bytes={pos}-{expected - 1}", "User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            with open(tmp, "ab") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    pos += len(chunk)
    dt = time.perf_counter() - t0
    tmp.rename(dest)
    print(f"Finished {dest.name} in {dt:.1f}s ({expected / (1e6 * max(dt, 1e-6)):.2f} MB/s)")


def ensure_biwi_extracted(parts: list[str]) -> Path:
    biwi_dir = DATA_DIR / "biwi"
    biwi_dir.mkdir(parents=True, exist_ok=True)

    for zip_name in parts:
        marker = biwi_dir / f".done_{zip_name}"
        if marker.exists():
            continue
        zip_path = hf_download("ZihanWang1029/BIWI", f"BIWI/{zip_name}", local_dir=biwi_dir)
        print(f"Extracting RGB + pose files from {zip_name}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                nm = info.filename
                if nm.endswith(("_rgb.png", "_pose.txt", "rgb.cal")) and not info.is_dir():
                    out_path = biwi_dir / nm
                    if not out_path.exists():
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info) as src, open(out_path, "wb") as dst:
                            shutil.copyfileobj(src, dst)
        zip_path.unlink(missing_ok=True)
        shutil.rmtree(biwi_dir / ".cache", ignore_errors=True)
        marker.write_text("ok", encoding="utf-8")
    return biwi_dir


def parse_pose_txt(path: Path) -> tuple[float, float, float]:
    lines = path.read_text(encoding="utf-8").splitlines()
    R = np.array([list(map(float, lines[i].split())) for i in range(3)], dtype=np.float64)
    _, _, _, _, _, _, angles = cv2.decomposeProjectionMatrix(np.hstack([R, np.zeros((3, 1))]))
    pitch, yaw, roll = (float(a) for a in angles.flatten())
    return pitch, yaw, roll


def _process_sequence(seq_dir_str: str) -> list[dict]:
    cv2.setNumThreads(1)
    seq_dir = Path(seq_dir_str)
    seq_id = seq_dir.name
    subject_id = SEQ_TO_SUBJECT.get(seq_id, seq_id)

    rgb_files = sorted(seq_dir.glob("*_rgb.png"))
    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )

    rows: list[dict] = []
    try:
        for rgb_path in rgb_files:
            pose_path = Path(str(rgb_path).replace("_rgb.png", "_pose.txt"))
            if not pose_path.exists():
                continue

            gt_pitch, gt_yaw, gt_roll = parse_pose_txt(pose_path)
            img = cv2.imread(str(rgb_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            t0 = time.perf_counter()
            res = face_mesh.process(rgb)
            mesh_ms = (time.perf_counter() - t0) * 1000.0

            if not res.multi_face_landmarks:
                rows.append(
                    {
                        "sequence": seq_id,
                        "subject_id": subject_id,
                        "frame": rgb_path.stem,
                        "detected": False,
                        "gt_pitch": gt_pitch,
                        "gt_yaw": gt_yaw,
                        "gt_roll": gt_roll,
                        "est_pitch": math.nan,
                        "est_yaw": math.nan,
                        "est_roll": math.nan,
                        "pose_valid": False,
                        "within_envelope": False,
                        "reproj_error_px": math.nan,
                        "legacy_pitch": math.nan,
                        "legacy_yaw": math.nan,
                        "legacy_forward": False,
                        "mesh_ms": mesh_ms,
                        "pnp_ms": 0.0,
                        "legacy_ms": 0.0,
                    }
                )
                continue

            lm = res.multi_face_landmarks[0].landmark
            t1 = time.perf_counter()
            est = estimate_head_pose(lm, w, h)
            pnp_ms = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            leg_p, leg_y, leg_fwd = legacy_head_pose_angles(lm, w, h)
            leg_ms = (time.perf_counter() - t2) * 1000.0

            rows.append(
                {
                    "sequence": seq_id,
                    "subject_id": subject_id,
                    "frame": rgb_path.stem,
                    "detected": True,
                    "gt_pitch": gt_pitch,
                    "gt_yaw": gt_yaw,
                    "gt_roll": gt_roll,
                    "est_pitch": est.pitch,
                    "est_yaw": est.yaw,
                    "est_roll": est.roll,
                    "pose_valid": est.valid,
                    "within_envelope": est.within_envelope,
                    "reproj_error_px": est.reproj_error_px,
                    "legacy_pitch": leg_p,
                    "legacy_yaw": leg_y,
                    "legacy_forward": leg_fwd,
                    "mesh_ms": mesh_ms,
                    "pnp_ms": pnp_ms,
                    "legacy_ms": leg_ms,
                }
            )
    finally:
        face_mesh.close()
    return rows


def evaluate_biwi(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    det = df[df["detected"]].copy()
    valid = det[det["pose_valid"]].copy()
    env = valid[valid["within_envelope"]].copy()
    out_env = valid[~valid["within_envelope"]].copy()

    # Relative tracking accuracy vs session-start neutral baseline (first 15 in-envelope frames per sequence)
    rel_frames = []
    for seq, grp in env.groupby("sequence", sort=True):
        head = grp.iloc[:15]
        off_p = float(head["est_pitch"].median() - head["gt_pitch"].median())
        off_y = float(head["est_yaw"].median() - head["gt_yaw"].median())
        off_r = float(head["est_roll"].median() - head["gt_roll"].median())
        g = grp.copy()
        g["cal_pitch"] = g["est_pitch"] - off_p
        g["cal_yaw"] = g["est_yaw"] - off_y
        g["cal_roll"] = g["est_roll"] - off_r
        rel_frames.append(g)
    cal_df = pd.concat(rel_frames, ignore_index=True)

    # Compute per-subject paired metrics to get mean +/- std and Wilcoxon p-value
    subj_rows = []
    for subj, g_det in det.groupby("subject_id"):
        g_val = g_det[g_det["pose_valid"]]
        g_env = g_val[g_val["within_envelope"]]
        g_cal = cal_df[cal_df["subject_id"] == subj]
        if g_env.empty or g_cal.empty:
            continue

        leg_p_err = np.abs(g_det["legacy_pitch"] - g_det["gt_pitch"]).mean()
        leg_y_err = np.abs(g_det["legacy_yaw"] - g_det["gt_yaw"]).mean()
        leg_py_mae = 0.5 * (leg_p_err + leg_y_err)

        val_p_err = np.abs(g_val["est_pitch"] - g_val["gt_pitch"]).mean()
        val_y_err = np.abs(g_val["est_yaw"] - g_val["gt_yaw"]).mean()
        val_r_err = np.abs(g_val["est_roll"] - g_val["gt_roll"]).mean()

        val_py_mae = 0.5 * (val_p_err + val_y_err)

        env_p_err = np.abs(g_env["est_pitch"] - g_env["gt_pitch"]).mean()
        env_y_err = np.abs(g_env["est_yaw"] - g_env["gt_yaw"]).mean()
        env_r_err = np.abs(g_env["est_roll"] - g_env["gt_roll"]).mean()
        env_py_mae = 0.5 * (env_p_err + env_y_err)

        leg_env_p = np.abs(g_env["legacy_pitch"] - g_env["gt_pitch"]).mean()
        leg_env_y = np.abs(g_env["legacy_yaw"] - g_env["gt_yaw"]).mean()
        leg_env_py_mae = 0.5 * (leg_env_p + leg_env_y)

        cal_p_err = np.abs(g_cal["cal_pitch"] - g_cal["gt_pitch"]).mean()
        cal_y_err = np.abs(g_cal["cal_yaw"] - g_cal["gt_yaw"]).mean()
        cal_r_err = np.abs(g_cal["cal_roll"] - g_cal["gt_roll"]).mean()

        subj_rows.append(
            {
                "subject_id": subj,
                "n_frames": len(g_det),
                "n_env": len(g_env),
                "leg_pitch": leg_p_err,
                "leg_yaw": leg_y_err,
                "leg_py_mae": leg_py_mae,
                "leg_env_py_mae": leg_env_py_mae,
                "raw_pitch": val_p_err,
                "raw_yaw": val_y_err,
                "raw_roll": val_r_err,
                "raw_py_mae": val_py_mae,
                "raw_mae3": (val_p_err + val_y_err + val_r_err) / 3.0,
                "env_pitch": env_p_err,
                "env_yaw": env_y_err,
                "env_roll": env_r_err,
                "env_py_mae": env_py_mae,
                "env_mae3": (env_p_err + env_y_err + env_r_err) / 3.0,
                "cal_pitch": cal_p_err,
                "cal_yaw": cal_y_err,
                "cal_roll": cal_r_err,
                "cal_mae3": (cal_p_err + cal_y_err + cal_r_err) / 3.0,
            }
        )
    subj_df = pd.DataFrame(subj_rows)

    def fmt_ms(col: str) -> str:
        return f"{subj_df[col].mean():.2f} $\\pm$ {subj_df[col].std():.2f}"

    summary_rows = [
        {
            "Estimator": "Legacy Pixel-Mixed solvePnP",
            "Envelope Gate": "None",
            "Frames (Env %)": f"{len(det)} (100.0%)",
            "Pitch MAE (deg)": fmt_ms("leg_pitch"),
            "Yaw MAE (deg)": fmt_ms("leg_yaw"),
            "Roll MAE (deg)": "N/A",
            "Mean MAE (deg)": fmt_ms("leg_py_mae") + " (2-axis)",
        },
        {
            "Estimator": "Canonical 3D SQPNP (All Valid)",
            "Envelope Gate": "Reproj only",
            "Frames (Env %)": f"{len(valid)} ({100.0 * len(valid) / len(det):.1f}%)",
            "Pitch MAE (deg)": fmt_ms("raw_pitch"),
            "Yaw MAE (deg)": fmt_ms("raw_yaw"),
            "Roll MAE (deg)": fmt_ms("raw_roll"),
            "Mean MAE (deg)": fmt_ms("raw_mae3"),
        },
        {
            "Estimator": "Canonical 3D SQPNP (Envelope)",
            "Envelope Gate": "|yaw|<=50, |pitch|<=40, |roll|<=30",
            "Frames (Env %)": f"{len(env)} ({100.0 * len(env) / len(det):.1f}%)",
            "Pitch MAE (deg)": fmt_ms("env_pitch"),
            "Yaw MAE (deg)": fmt_ms("env_yaw"),
            "Roll MAE (deg)": fmt_ms("env_roll"),
            "Mean MAE (deg)": fmt_ms("env_mae3"),
        },
        {
            "Estimator": "Canonical 3D SQPNP + Session Offset",
            "Envelope Gate": "|yaw|<=50, |pitch|<=40, |roll|<=30",
            "Frames (Env %)": f"{len(cal_df)} ({100.0 * len(cal_df) / len(det):.1f}%)",
            "Pitch MAE (deg)": fmt_ms("cal_pitch"),
            "Yaw MAE (deg)": fmt_ms("cal_yaw"),
            "Roll MAE (deg)": fmt_ms("cal_roll"),
            "Mean MAE (deg)": fmt_ms("cal_mae3"),
        },
    ]
    summary_df = pd.DataFrame(summary_rows)

    # Quantify severe off-axis failure and full 18/15-deg operating-point confusion metrics
    gt_off = (det["gt_yaw"].abs() >= 18.0) | (det["gt_pitch"].abs() >= 15.0)
    severe_mask = np.maximum(det["gt_yaw"].abs(), det["gt_pitch"].abs()) >= 30.0
    severe = det[severe_mask]
    legacy_false_forward_rate = float(severe["legacy_forward"].mean()) if len(severe) else 0.0
    env_false_forward_rate = float(
        (
            severe["pose_valid"]
            & severe["within_envelope"]
            & (severe["est_yaw"].abs() <= 18.0)
            & (severe["est_pitch"].abs() <= 15.0)
        ).mean()
    )

    def _op_metrics(gt_away: pd.Series, pred_away: pd.Series, gt_sev: pd.Series) -> dict[str, float | int]:
        tp = int(np.sum(gt_away & pred_away))
        fp = int(np.sum(~gt_away & pred_away))
        fn = int(np.sum(gt_away & ~pred_away))
        tn = int(np.sum(~gt_away & ~pred_away))
        prec = float(tp / max(1, tp + fp))
        rec = float(tp / max(1, tp + fn))
        fpr = float(fp / max(1, fp + tn))
        f1 = float(2 * prec * rec / max(1e-9, prec + rec))
        sev_miss = float(np.mean(~pred_away[gt_sev])) if int(gt_sev.sum()) > 0 else 0.0
        return {
            "n_frames": int(len(gt_away)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": prec,
            "recall": rec,
            "forward_fpr": fpr,
            "f1": f1,
            "severe_ge30_miss_rate": sev_miss,
        }

    pred_away_leg = ~det["legacy_forward"].astype(bool)
    pred_away_raw_all = (det["est_yaw"].abs() > 18.0) | (det["est_pitch"].abs() > 15.0)
    pred_away_env = (~det["within_envelope"]) | (det["est_yaw"].abs() > 18.0) | (det["est_pitch"].abs() > 15.0)

    gt_off_cal = (cal_df["gt_yaw"].abs() >= 18.0) | (cal_df["gt_pitch"].abs() >= 15.0)
    gt_sev_cal = np.maximum(cal_df["gt_yaw"].abs(), cal_df["gt_pitch"].abs()) >= 30.0
    pred_away_cal = (cal_df["cal_yaw"].abs() > 18.0) | (cal_df["cal_pitch"].abs() > 15.0)

    op_legacy = _op_metrics(gt_off, pred_away_leg, severe_mask)
    op_raw_all = _op_metrics(gt_off, pred_away_raw_all, severe_mask)
    op_env = _op_metrics(gt_off, pred_away_env, severe_mask)
    op_cal = _op_metrics(gt_off_cal, pred_away_cal, gt_sev_cal)

    wilcoxon_all_stat, wilcoxon_all_p = stats.wilcoxon(subj_df["leg_py_mae"], subj_df["raw_py_mae"])
    wilcoxon_env_stat, wilcoxon_env_p = stats.wilcoxon(subj_df["leg_env_py_mae"], subj_df["env_py_mae"])
    r_yaw = float(np.corrcoef(env["gt_yaw"], env["est_yaw"])[0, 1])
    r_pitch = float(np.corrcoef(env["gt_pitch"], env["est_pitch"])[0, 1])

    out_env_mae3 = float(
        np.mean(
            [
                np.abs(out_env["est_pitch"] - out_env["gt_pitch"]).mean(),
                np.abs(out_env["est_yaw"] - out_env["gt_yaw"]).mean(),
                np.abs(out_env["est_roll"] - out_env["gt_roll"]).mean(),
            ]
        )
    ) if len(out_env) else 0.0

    meta = {
        "total_frames": int(len(df)),
        "detected_frames": int(len(det)),
        "detection_rate": float(len(det) / len(df)),
        "subjects_evaluated": int(len(subj_df)),
        "sequences_evaluated": int(df["sequence"].nunique()),
        "within_envelope_frames": int(len(env)),
        "within_envelope_total_rate": float(len(env) / len(df)),
        "within_envelope_detected_rate": float(len(env) / len(det)),
        "out_of_envelope_frames": int(len(out_env)),
        "out_of_envelope_mae3_deg": out_env_mae3,
        "reproj_le15_pass_rate": float((valid["reproj_error_px"] <= 15.0).mean()),
        "reproj_median_px": float(valid["reproj_error_px"].median()),
        "reproj_p95_px": float(valid["reproj_error_px"].quantile(0.95)),
        "reproj_max_px": float(valid["reproj_error_px"].max()),
        "legacy_all_py_mae_mean": float(subj_df["leg_py_mae"].mean()),
        "legacy_all_py_mae_sd": float(subj_df["leg_py_mae"].std()),
        "canonical_all_py_mae_mean": float(subj_df["raw_py_mae"].mean()),
        "canonical_all_py_mae_sd": float(subj_df["raw_py_mae"].std()),
        "canonical_all_mae3_mean": float(subj_df["raw_mae3"].mean()),
        "canonical_all_mae3_sd": float(subj_df["raw_mae3"].std()),
        "legacy_env_py_mae_mean": float(subj_df["leg_env_py_mae"].mean()),
        "legacy_env_py_mae_sd": float(subj_df["leg_env_py_mae"].std()),
        "canonical_env_py_mae_mean": float(subj_df["env_py_mae"].mean()),
        "canonical_env_py_mae_sd": float(subj_df["env_py_mae"].std()),
        "canonical_env_mae3_mean": float(subj_df["env_mae3"].mean()),
        "canonical_env_mae3_sd": float(subj_df["env_mae3"].std()),
        "cal_env_py_mae_mean": float((0.5 * (subj_df["cal_pitch"] + subj_df["cal_yaw"])).mean()),
        "cal_env_mae3_mean": float(subj_df["cal_mae3"].mean()),
        "legacy_false_forward_at_gt_ge30deg": legacy_false_forward_rate,
        "canonical_false_forward_at_gt_ge30deg": env_false_forward_rate,
        "operating_point_18_15": {
            "legacy_all": op_legacy,
            "canonical_raw_all": op_raw_all,
            "canonical_env_gate": op_env,
            "canonical_env_calibrated": op_cal,
        },
        "pearson_r_yaw_env": r_yaw,
        "pearson_r_pitch_env": r_pitch,
        "wilcoxon_all_matched_py_stat": float(wilcoxon_all_stat),
        "wilcoxon_all_matched_py_p": float(wilcoxon_all_p),
        "wilcoxon_env_matched_py_stat": float(wilcoxon_env_stat),
        "wilcoxon_env_matched_py_p": float(wilcoxon_env_p),
        "mean_mesh_ms": float(det["mesh_ms"].mean()),
        "mean_pnp_ms": float(det["pnp_ms"].mean()),
        "mean_legacy_pnp_ms": float(det["legacy_ms"].mean()),
    }
    return summary_df, meta, subj_df, env, det


def plot_biwi_figures(det: pd.DataFrame, env: pd.DataFrame, subj_df: pd.DataFrame) -> None:
    configure_publication_plots()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))

    axes[0].scatter(det["gt_yaw"], det["legacy_yaw"], s=4, alpha=0.25, label="Legacy solvePnP", color="#d55e00")
    axes[0].scatter(env["gt_yaw"], env["est_yaw"], s=4, alpha=0.30, label="Canonical 3D SQPNP", color="#0072b2")
    axes[0].plot([-65, 65], [-65, 65], "--", color="black", linewidth=1.0, label="Identity")
    axes[0].axvline(-50, color="gray", linestyle=":", linewidth=0.8)
    axes[0].axvline(50, color="gray", linestyle=":", linewidth=0.8)
    axes[0].set_xlim(-75, 75)
    axes[0].set_ylim(-85, 85)
    axes[0].set_xlabel("BIWI Ground-Truth Yaw (deg)")
    axes[0].set_ylabel("Estimated Yaw (deg)")
    axes[0].set_title("(a) Yaw Correlation Across BIWI")
    axes[0].legend(frameon=False, loc="upper left", markerscale=2.5)

    metrics = ["leg_py_mae", "env_py_mae", "cal_mae3"]
    labels = ["Legacy PnP\n(2-Axis)", "Canonical 3D\n(Envelope)", "Canonical 3D\n+Offset Cal."]
    means = [subj_df[m].mean() for m in metrics]
    stds = [subj_df[m].std() for m in metrics]
    colors = ["#d55e00", "#0072b2", "#009e73"]
    x = np.arange(len(labels))
    axes[1].bar(x, means, yerr=stds, capsize=4, color=colors, width=0.55, edgecolor="black", linewidth=0.6)
    for i, (m, s) in enumerate(zip(means, stds)):
        axes[1].text(i, m + s + 0.8, f"{m:.1f}°", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Subject-Level MAE (deg)")
    axes[1].set_title("(b) Subject-Averaged Error (Mean $\\pm$ SD)")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_biwi_head_pose.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", default=["BK-1.zip", "BK-2.zip"])
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 4) - 1)))
    args = parser.parse_args()

    seed_everything(42)
    cache_pq = RESULTS_DIR / "biwi_frame_predictions.parquet"
    if cache_pq.exists():
        print(f"Loading cached BIWI predictions from {cache_pq}")
        df = pd.read_parquet(cache_pq)
    else:
        biwi_dir = ensure_biwi_extracted(args.parts)
        seq_dirs = sorted([str(p) for p in biwi_dir.iterdir() if p.is_dir() and p.name.isdigit()])
        print(f"Processing {len(seq_dirs)} BIWI sequences across {args.workers} workers...")
        all_rows: list[dict] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for idx, rows in enumerate(ex.map(_process_sequence, seq_dirs), start=1):
                all_rows.extend(rows)
                print(f"[{idx}/{len(seq_dirs)}] BIWI rows={len(all_rows)}", flush=True)
        df = pd.DataFrame(all_rows)
        df.to_parquet(cache_pq, index=False)
        print(f"Saved BIWI predictions: {len(df)} rows -> {cache_pq}")

    summary_df, meta, subj_df, env, det = evaluate_biwi(df)
    summary_df.to_csv(RESULTS_DIR / "table1_biwi_head_pose.csv", index=False)
    subj_df.to_csv(RESULTS_DIR / "biwi_per_subject.csv", index=False)
    save_json(meta, RESULTS_DIR / "exp1_biwi_summary.json")
    export_latex_table(
        summary_df,
        RESULTS_DIR / "table1_biwi_head_pose.tex",
        caption="Head-pose estimation accuracy across BIWI subjects (Mean $\\pm$ SD over subjects).",
        label="tab:biwi_pose",
    )
    plot_biwi_figures(det, env, subj_df)
    print("\n=== EXP-01 BIWI SUMMARY ===")
    print(summary_df.to_string(index=False))
    print("\nMETA:", meta)


if __name__ == "__main__":
    main()
