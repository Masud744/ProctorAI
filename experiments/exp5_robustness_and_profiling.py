import concurrent.futures
import json
from pathlib import Path
import sys
import time

import cv2
from fastapi.testclient import TestClient
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.main import app  # noqa: E402
from backend.models import MonitoringLog  # noqa: E402
from backend.routes import logs as logs_route  # noqa: E402
from common import (  # noqa: E402
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    configure_publication_plots,
    export_latex_table,
    get_peak_rss_mb,
    save_json,
    seed_everything,
)
from computer_vision.behavior_analysis.temporal_fusion import TemporalBehaviorScorer  # noqa: E402
from computer_vision.core.calibration import BaselineProfile, SessionCalibrator  # noqa: E402
from computer_vision.core.geometry import extract_landmark_metrics  # noqa: E402
from computer_vision.core.pipeline import ProctorPipeline  # noqa: E402
from computer_vision.core.temporal_features import FEATURE_NAMES, TemporalWindowExtractor  # noqa: E402


def _parse_biwi_pose(path: Path) -> tuple[float, float, float]:
    lines = path.read_text(encoding="utf-8").splitlines()
    R = np.array([list(map(float, lines[i].split())) for i in range(3)], dtype=np.float64)
    _, _, _, _, _, _, angles = cv2.decomposeProjectionMatrix(np.hstack([R, np.zeros((3, 1))]))
    return tuple(float(a) for a in angles.flatten())


def _sample_biwi_frames(max_per_seq: int = 10) -> list[tuple[np.ndarray, tuple[float, float, float]]]:
    biwi_dir = DATA_DIR / "biwi_samples"
    if not biwi_dir.exists():
        biwi_dir = DATA_DIR / "biwi"
    samples: list[tuple[np.ndarray, tuple[float, float, float]]] = []
    if biwi_dir.exists():
        for seq_dir in sorted(p for p in biwi_dir.iterdir() if p.is_dir() and p.name.isdigit()):
            pngs = sorted(seq_dir.glob("*_rgb.png"))
            if not pngs:
                continue
            step = max(1, len(pngs) // max_per_seq)
            for p in pngs[::step][:max_per_seq]:
                pose_p = Path(str(p).replace("_rgb.png", "_pose.txt"))
                if not pose_p.exists():
                    continue
                img = cv2.imread(str(p))
                if img is not None:
                    samples.append((img, _parse_biwi_pose(pose_p)))
    return samples


def _apply_perturbation(img: np.ndarray, kind: str, level: float) -> np.ndarray:
    if kind == "clean":
        return img
    if kind == "low_light":
        # Linear luminance attenuation + mild CMOS read noise
        noisy = img.astype(np.float32) * level + np.random.normal(0.0, 2.5, img.shape).astype(np.float32)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if kind == "blur":
        k = max(3, int(round(level * 4)) | 1)
        return cv2.GaussianBlur(img, (k, k), level)
    if kind == "downscale":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(32, int(w * level)), max(32, int(h * level))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "ocular_glare":
        # Semi-transparent specular reflection across eye band (height 32%-46%)
        out = img.copy()
        h, w = out.shape[:2]
        overlay = out.copy()
        cv2.ellipse(overlay, (int(w * 0.42), int(h * 0.40)), (int(w * 0.08), int(h * 0.04)), 0, 0, 360, (250, 250, 255), -1)
        cv2.ellipse(overlay, (int(w * 0.58), int(h * 0.40)), (int(w * 0.08), int(h * 0.04)), 0, 0, 360, (250, 250, 255), -1)
        return cv2.addWeighted(overlay, level, out, 1.0 - level, 0)
    return img


def run_perturbation_benchmark(samples: list[tuple[np.ndarray, tuple[float, float, float]]]) -> pd.DataFrame:
    if not samples:
        raise RuntimeError("No BIWI samples found; run exp1_biwi_pose.py first.")

    import mediapipe as mp

    fd = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)

    conditions = [
        ("Clean (Baseline)", "clean", 1.0),
        ("Low Light (alpha=0.50)", "low_light", 0.50),
        ("Low Light (alpha=0.25)", "low_light", 0.25),
        ("Low Light (alpha=0.12)", "low_light", 0.12),
        ("Gaussian Blur (sigma=1.5)", "blur", 1.5),
        ("Gaussian Blur (sigma=3.0)", "blur", 3.0),
        ("Resolution 0.50x (320x240)", "downscale", 0.50),
        ("Resolution 0.25x (160x120)", "downscale", 0.25),
        ("Eyeglass Glare (opacity=0.45)", "ocular_glare", 0.45),
        ("Eyeglass Glare (opacity=0.75)", "ocular_glare", 0.75),
    ]

    rows = []
    try:
        for label, kind, level in conditions:
            n_det, n_mesh, n_env = 0, 0, 0
            maes, ears = [], []
            for img, (gp, gy, gr) in samples:
                p_img = _apply_perturbation(img, kind, level)
                h, w = p_img.shape[:2]
                rgb = cv2.cvtColor(p_img, cv2.COLOR_BGR2RGB)
                d_res = fd.process(rgb)
                if d_res.detections:
                    n_det += 1
                    m_res = fm.process(rgb)
                    if m_res.multi_face_landmarks:
                        n_mesh += 1
                        lm = m_res.multi_face_landmarks[0].landmark
                        ear, _, pose, _ = extract_landmark_metrics(lm, w, h)
                        ears.append(ear)
                        if pose.valid and pose.within_envelope:
                            n_env += 1
                            maes.append((abs(pose.pitch - gp) + abs(pose.yaw - gy) + abs(pose.roll - gr)) / 3.0)
            n = float(len(samples))
            rows.append(
                {
                    "Condition": label,
                    "Face Det (%)": f"{100.0 * n_det / n:.1f}%",
                    "Mesh Valid (%)": f"{100.0 * n_mesh / n:.1f}%",
                    "Env Valid (%)": f"{100.0 * n_env / n:.1f}%",
                    "Mean 3D MAE (deg)": f"{np.mean(maes):.2f}" if maes else "N/A",
                    "Mean EAR": f"{np.mean(ears):.3f}" if ears else "N/A",
                }
            )
    finally:
        fd.close()
        fm.close()

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "table6_perturbation_robustness.csv", index=False)
    export_latex_table(
        df,
        RESULTS_DIR / "table6_perturbation_robustness.tex",
        caption="Detector stability and 3D head-pose MAE under controlled webcam degradations (real BIWI frames).",
        label="tab:perturbations",
    )

    configure_publication_plots()
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    y_pos = np.arange(len(df))
    det_vals = [float(x.rstrip("%")) for x in df["Face Det (%)"]]
    env_vals = [float(x.rstrip("%")) for x in df["Env Valid (%)"]]
    ax.barh(y_pos - 0.18, det_vals, height=0.35, label="Face Detection %", color="#56b4e9", edgecolor="black", linewidth=0.4)
    ax.barh(y_pos + 0.18, env_vals, height=0.35, label="Valid 3D Pose %", color="#0072b2", edgecolor="black", linewidth=0.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["Condition"], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Success Rate (%)")
    ax.set_title("Pipeline Robustness Under Controlled Degradations")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_perturbation_robustness.pdf", bbox_inches="tight")
    plt.close(fig)
    return df


def run_systems_profiling(samples: list[tuple[np.ndarray, tuple[float, float, float]]]) -> tuple[pd.DataFrame, dict]:
    import mediapipe as mp

    model_path = RESULTS_DIR / "proctor_fusion_logreg.joblib"
    lgbm_path = RESULTS_DIR / "proctor_fusion_lgbm.joblib"
    yolo_path = ROOT_DIR / "yolov8n.pt"
    yolo = YOLO(str(yolo_path))
    scorer_no_shap = TemporalBehaviorScorer(model_path=model_path if model_path.exists() else None)
    scorer_lgbm = TemporalBehaviorScorer(model_path=lgbm_path if lgbm_path.exists() else None)

    fd = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
    cal = SessionCalibrator()
    ext = TemporalWindowExtractor()

    imgs = [s[0] for s in samples[:150]]
    if len(imgs) < 150 and imgs:
        imgs = (imgs * (150 // len(imgs) + 1))[:150]

    t_fd, t_fm, t_geom, t_cal, t_tmp, t_score_noshap, t_score_shap, t_score_lgbm_shap, t_yolo = [], [], [], [], [], [], [], [], []
    # Warm up MediaPipe, SHAP explainers, and YOLOv8n before steady-state profiling
    if imgs:
        warm_rgb = cv2.cvtColor(imgs[0], cv2.COLOR_BGR2RGB)
        for _ in range(3):
            fd.process(warm_rgb)
            fm.process(warm_rgb)
            yolo(imgs[0], verbose=False, conf=0.40, imgsz=320)
        warm_feats = {k: 0.0 for k in FEATURE_NAMES}
        scorer_no_shap.score(warm_feats, include_drivers=True)
        scorer_lgbm.score(warm_feats, include_drivers=True)
    try:
        for i, img in enumerate(imgs):
            ts = i * 0.0333
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            a = time.perf_counter()
            dres = fd.process(rgb)
            t_fd.append((time.perf_counter() - a) * 1000.0)

            a = time.perf_counter()
            mres = fm.process(rgb)
            t_fm.append((time.perf_counter() - a) * 1000.0)

            a = time.perf_counter()
            if mres.multi_face_landmarks:
                lm = mres.multi_face_landmarks[0].landmark
                ear, mar, pose, gaze = extract_landmark_metrics(lm, w, h)
                obs = _obs_from(ts, bool(dres.detections), ear, mar, pose, gaze)
            else:
                obs = _obs_empty(ts)
            t_geom.append((time.perf_counter() - a) * 1000.0)

            a = time.perf_counter()
            base = cal.update(obs)
            t_cal.append((time.perf_counter() - a) * 1000.0)

            a = time.perf_counter()
            feats = ext.update(obs, base)
            t_tmp.append((time.perf_counter() - a) * 1000.0)

            a = time.perf_counter()
            scorer_no_shap.score(feats, include_drivers=False)
            t_score_noshap.append((time.perf_counter() - a) * 1000.0)

            a = time.perf_counter()
            res_s = scorer_no_shap.score(feats, include_drivers=True)
            t_score_shap.append((time.perf_counter() - a) * 1000.0)

            a = time.perf_counter()
            scorer_lgbm.score(feats, include_drivers=True)
            t_score_lgbm_shap.append((time.perf_counter() - a) * 1000.0)

            if i < 40:
                a = time.perf_counter()
                yolo(img, verbose=False, conf=0.40, imgsz=320)
                t_yolo.append((time.perf_counter() - a) * 1000.0)
    finally:
        fd.close()
        fm.close()

    # End-to-end headless ProctorPipeline throughput
    pipe = ProctorPipeline(model_path=str(model_path) if model_path.exists() else None, static_image_mode=False)
    e2e_ms = []
    try:
        for i, img in enumerate(imgs):
            res = pipe.process_frame(img, timestamp=i * 0.0333, compute_drivers=(i % 10 == 0))
            e2e_ms.append(res.latency_ms)
    finally:
        pipe.close()

    # Simulated Backend FastAPI pagination throughput (3,500 rows, 35 concurrent clients)
    sim_rows = [
        {
            "student_id": f"s{i % 35}@exam.edu",
            "student_name": f"Student {i % 35}",
            "attention_score": 82,
            "suspicious_score": 18,
            "phone_detected": False,
            "talking": False,
            "eyes_closed": False,
            "looking_forward": True,
            "face_count": 1,
            "multiple_faces": False,
            "face_present": True,
            "created_at": "2026-12-15T00:00:00Z",
        }
        for i in range(3500)
    ]

    class SimExec:
        def __init__(self, data):
            self.data = data

    class SimQuery:
        def __init__(self):
            self._r0, self._r1 = 0, 999
            self._sid = None

        def select(self, *_a): return self
        def eq(self, _c, val):
            self._sid = val
            return self
        def order(self, *_a, **_kw): return self
        def range(self, a, b):
            self._r0, self._r1 = a, b
            return self
        def limit(self, n):
            self._r0, self._r1 = 0, n - 1
            return self
        def insert(self, payload):
            self._ins = payload
            return self
        def execute(self):
            rows = [r for r in sim_rows if r["student_id"] == self._sid] if self._sid else sim_rows
            return SimExec(rows[self._r0 : self._r1 + 1])

    class SimSupa:
        def table(self, _name): return SimQuery()

    orig_supa = logs_route.supabase
    logs_route.supabase = SimSupa()
    client = TestClient(app)

    def _hit_student(sid: int) -> float:
        t0 = time.perf_counter()
        client.get(f"/api/logs/s{sid}@exam.edu")
        return (time.perf_counter() - t0) * 1000.0

    t0_pag = time.perf_counter()
    all_logs_resp = client.get("/api/logs")
    full_pag_ms = (time.perf_counter() - t0_pag) * 1000.0
    assert len(all_logs_resp.json()["logs"]) == 3500

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        client_lat = list(ex.map(_hit_student, range(35)))
    logs_route.supabase = orig_supa

    sample_payload = json.dumps(
        MonitoringLog(
            student_id="s1@exam.edu",
            student_name="Student 1",
            attention_score=88,
            suspicious_score=12,
            phone_detected=False,
            talking=False,
            eyes_closed=False,
            looking_forward=True,
            face_count=1,
            multiple_faces=False,
            face_present=True,
            calibration_ready=True,
            risk_drivers=["off_axis_ratio"],
            fps=30.0,
            head_yaw=4.2,
            head_pitch=-2.1,
            perclos=0.05,
        ).model_dump()
    ).encode("utf-8")

    stage_rows = [
        ("MediaPipe FaceDetection", np.mean(t_fd), np.std(t_fd), np.percentile(t_fd, 95)),
        ("MediaPipe FaceMesh (Refined)", np.mean(t_fm), np.std(t_fm), np.percentile(t_fm, 95)),
        ("3D SQPNP + EAR/MAR/Gaze", np.mean(t_geom), np.std(t_geom), np.percentile(t_geom, 95)),
        ("SessionCalibrator + Temporal", np.mean(np.array(t_cal) + np.array(t_tmp)), np.std(np.array(t_cal) + np.array(t_tmp)), np.percentile(np.array(t_cal) + np.array(t_tmp), 95)),
        ("Fusion Scorer (LogReg Inference)", np.mean(t_score_noshap), np.std(t_score_noshap), np.percentile(t_score_noshap, 95)),
        ("Fusion Scorer (+ Linear SHAP)", np.mean(t_score_shap), np.std(t_score_shap), np.percentile(t_score_shap, 95)),
        ("Fusion Scorer (+ LGBM TreeSHAP)", np.mean(t_score_lgbm_shap), np.std(t_score_lgbm_shap), np.percentile(t_score_lgbm_shap, 95)),
        ("End-to-End Main CV Loop", np.mean(e2e_ms), np.std(e2e_ms), np.percentile(e2e_ms, 95)),
        ("YOLOv8n @ 320px (Async Worker)", np.mean(t_yolo), np.std(t_yolo), np.percentile(t_yolo, 95)),
    ]
    prof_df = pd.DataFrame(
        [
            {
                "Pipeline Component": nm,
                "Mean (ms)": f"{m:.2f}",
                "SD (ms)": f"{sd:.2f}",
                "P95 (ms)": f"{p95:.2f}",
            }
            for nm, m, sd, p95 in stage_rows
        ]
    )
    prof_df.to_csv(RESULTS_DIR / "table7_cpu_latency_profile.csv", index=False)
    export_latex_table(
        prof_df,
        RESULTS_DIR / "table7_cpu_latency_profile.tex",
        caption="CPU-only module latency breakdown on AMD Ryzen 5 3500X (640x480 frames).",
        label="tab:cpu_profile",
    )

    meta = {
        "effective_main_thread_fps": float(1000.0 / max(1e-6, np.mean(e2e_ms))),
        "yolo_async_fps": float(1000.0 / max(1e-6, np.mean(t_yolo))),
        "peak_rss_mb": float(get_peak_rss_mb()),
        "yolov8n_size_mb": float(yolo_path.stat().st_size / (1024 * 1024)),
        "logreg_model_size_kb": float(model_path.stat().st_size / 1024.0) if model_path.exists() else 0.0,
        "lgbm_model_size_kb": float(lgbm_path.stat().st_size / 1024.0) if lgbm_path.exists() else 0.0,
        "telemetry_payload_bytes": len(sample_payload),
        "telemetry_kb_per_min_at_5s": float(len(sample_payload) * 12.0 / 1024.0),
        "backend_3500_rows_full_pagination_ms": full_pag_ms,
        "backend_35_clients_student_query_mean_ms": float(np.mean(client_lat)),
        "backend_35_clients_student_query_p95_ms": float(np.percentile(client_lat, 95)),
    }
    save_json(meta, RESULTS_DIR / "exp5_profiling_summary.json")
    return prof_df, meta


def _obs_from(ts, face_present, ear, mar, pose, gaze):
    from computer_vision.core.geometry import FrameObservation

    return FrameObservation(
        timestamp=ts,
        face_present=face_present,
        face_count=1 if face_present else 0,
        multiple_faces=False,
        ear=ear,
        mar=mar,
        yaw=pose.yaw,
        pitch=pose.pitch,
        roll=pose.roll,
        gaze_offset=gaze,
        landmarks_valid=True,
        pose_valid=pose.valid,
        within_envelope=pose.within_envelope,
        reproj_error_px=pose.reproj_error_px,
    )


def _obs_empty(ts):
    from computer_vision.core.geometry import FrameObservation

    return FrameObservation(timestamp=ts, face_present=False, face_count=0, multiple_faces=False)


def main() -> None:
    seed_everything(42)
    samples = _sample_biwi_frames(max_per_seq=10)
    pert_df = run_perturbation_benchmark(samples)
    prof_df, meta = run_systems_profiling(samples)
    print("\n=== EXP-05A PERTURBATION ROBUSTNESS ===")
    print(pert_df.to_string(index=False))
    print("\n=== EXP-05B CPU SYSTEMS PROFILING ===")
    print(prof_df.to_string(index=False))
    print("\nMETA:", meta)


if __name__ == "__main__":
    main()

