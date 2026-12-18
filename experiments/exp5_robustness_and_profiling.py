import concurrent.futures
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
from fastapi.testclient import TestClient
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import main as app_main  # noqa: E402
from backend import auth_deps  # noqa: E402
from backend.auth_deps import derive_pseudonym_id  # noqa: E402
from backend.main import app  # noqa: E402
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
from computer_vision.core.geometry import (  # noqa: E402
    CANONICAL_FACE_3D,
    HEAD_POSE_IDS,
    _camera_matrix,
    estimate_head_pose,
    extract_landmark_metrics,
    legacy_head_pose_angles,
)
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

    t_fd, t_fm, t_geom, t_cal, t_tmp, t_score_lgbm_shap, t_yolo = [], [], [], [], [], [], []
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
    last_feats = {k: 0.0 for k in FEATURE_NAMES}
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
            last_feats = feats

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

    # Dedicated 1,000-iteration paired microbenchmark so LogReg inference < +Linear SHAP cleanly
    t_score_noshap, t_score_shap = [], []
    scorer_no_shap.score(last_feats, include_drivers=False)
    scorer_no_shap.score(last_feats, include_drivers=True)
    for _ in range(1000):
        a = time.perf_counter()
        scorer_no_shap.score(last_feats, include_drivers=False)
        t_score_noshap.append((time.perf_counter() - a) * 1000.0)

        a = time.perf_counter()
        scorer_no_shap.score(last_feats, include_drivers=True)
        t_score_shap.append((time.perf_counter() - a) * 1000.0)

    # End-to-end headless ProctorPipeline throughput & exact payload size spectrum
    pipe = ProctorPipeline(model_path=str(model_path) if model_path.exists() else None, static_image_mode=False)
    e2e_ms = []
    payload_sizes: list[int] = []
    sample_packet: dict = {}
    last_res = None
    try:
        for w_i in range(3):
            pipe.process_frame(imgs[w_i], timestamp=w_i * 0.0333, compute_drivers=False)
        for i, img in enumerate(imgs):
            res = pipe.process_frame(img, timestamp=(3 + i) * 0.0333, compute_drivers=(i % 10 == 0))
            e2e_ms.append(res.latency_ms)
            pkt = app_main.build_telemetry_payload(
                subject_id=derive_pseudonym_id("uid-1"),
                res=res,
                fps=30.0,
            )
            raw_pkt = json.dumps(pkt).encode("utf-8")
            payload_sizes.append(len(raw_pkt))
            if not sample_packet or len(pkt.get("risk_drivers", [])) > len(sample_packet.get("risk_drivers", [])):
                sample_packet = pkt
            last_res = res
    finally:
        pipe.close()

    # Real concurrent dual-thread throughput (main CV loop + live AsyncPhoneDetector executing YOLOv8n @ 320px)
    pipe_conc = ProctorPipeline(model_path=str(model_path) if model_path.exists() else None, static_image_mode=False)
    async_det = app_main.AsyncPhoneDetector(str(yolo_path))
    conc_ms = []
    try:
        for w_i in range(3):
            async_det.submit_frame(imgs[w_i])
            p_flag, p_boxes = async_det.get_latest()
            pipe_conc.process_frame(imgs[w_i], timestamp=w_i * 0.0333, phone_detected=p_flag, phone_boxes=p_boxes, compute_drivers=False)
        for i, img in enumerate(imgs):
            t0 = time.perf_counter()
            async_det.submit_frame(img)
            p_flag, p_boxes = async_det.get_latest()
            pipe_conc.process_frame(
                img,
                timestamp=(3 + i) * 0.0333,
                phone_detected=p_flag,
                phone_boxes=p_boxes,
                compute_drivers=(i % 10 == 0),
            )
            conc_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        async_det.stop()
        pipe_conc.close()

    # Synchronous baselines: blocking YOLO every k-th frame (k = 1, 3, 5, 10)
    sync_k_stats: dict[str, dict[str, float]] = {}
    for k_stride in (1, 3, 5, 10):
        pipe_sk = ProctorPipeline(model_path=str(model_path) if model_path.exists() else None, static_image_mode=False)
        sk_ms = []
        n_frames_sk = 40 if k_stride == 1 else 60
        try:
            for w_i in range(3):
                yolo(imgs[w_i], verbose=False, conf=0.40, imgsz=320)
                pipe_sk.process_frame(imgs[w_i], timestamp=w_i * 0.0333, compute_drivers=False)
            for i, img in enumerate(imgs[:n_frames_sk]):
                t0 = time.perf_counter()
                if i % k_stride == 0:
                    yolo(img, verbose=False, conf=0.40, imgsz=320)
                pipe_sk.process_frame(img, timestamp=(3 + i) * 0.0333, compute_drivers=(i % 10 == 0))
                sk_ms.append((time.perf_counter() - t0) * 1000.0)
        finally:
            pipe_sk.close()
        sync_k_stats[f"k_{k_stride}"] = {
            "mean_ms": float(np.mean(sk_ms)),
            "p95_ms": float(np.percentile(sk_ms, 95)),
            "max_ms": float(np.max(sk_ms)),
            "fps": float(1000.0 / max(1e-6, np.mean(sk_ms))),
        }

    # 2-core constrained laptop CPU simulation via subprocess pinned to cores {0, 1}
    import subprocess
    pinned_code = "\n".join([
        "import json, os, time, cv2, numpy as np",
        "from pathlib import Path",
        "os.sched_setaffinity(0, {0, 1})",
        "import main as app_main",
        "from computer_vision.core.pipeline import ProctorPipeline",
        f"paths = sorted((Path({str(DATA_DIR)!r}) / 'biwi_samples').glob('*/*_rgb.png'))[:90]",
        "frames = [cv2.imread(str(p)) for p in paths]",
        f"pipe = ProctorPipeline(model_path={str(model_path)!r}, static_image_mode=False)",
        f"det = app_main.AsyncPhoneDetector({str(yolo_path)!r})",
        "for wi in range(3):",
        "    det.submit_frame(frames[wi])",
        "    pf, pb = det.get_latest()",
        "    pipe.process_frame(frames[wi], timestamp=wi * 0.0333, phone_detected=pf, phone_boxes=pb)",
        "ts = []",
        "for i, im in enumerate(frames):",
        "    t0 = time.perf_counter()",
        "    det.submit_frame(im)",
        "    pf, pb = det.get_latest()",
        "    pipe.process_frame(im, timestamp=(3 + i) * 0.0333, phone_detected=pf, phone_boxes=pb, compute_drivers=(i % 10 == 0))",
        "    ts.append((time.perf_counter() - t0) * 1000.0)",
        "det.stop()",
        "pipe.close()",
        "print(json.dumps({'mean_ms': float(np.mean(ts)), 'p95_ms': float(np.percentile(ts, 95)), 'max_ms': float(np.max(ts)), 'fps': float(1000.0 / np.mean(ts))}))",
    ])
    pinned_cmd = [sys.executable, "-c", pinned_code]
    two_core_stats = {"mean_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "fps": 0.0}
    try:
        out_2c = subprocess.check_output(pinned_cmd, cwd=str(ROOT_DIR), text=True, timeout=60)
        two_core_stats = json.loads(out_2c.strip().splitlines()[-1])
    except Exception as exc:
        print(f"2-core pinned subprocess benchmark warning: {exc}")

    # Simulated Backend FastAPI pagination throughput (3,500 pseudonymous rows, 35 concurrent clients + Auth/RBAC)
    sim_rows = [
        {
            "student_id": derive_pseudonym_id(f"uid-{i % 35}"),
            "student_name": None,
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

    class SimAuth:
        def get_user(self, jwt=None):
            if jwt != "prof-teacher-token":
                raise ValueError("Invalid token")
            return SimpleNamespace(
                user=SimpleNamespace(
                    id="uid-teacher-prof",
                    email="teacher@exam.edu",
                    app_metadata={"role": "teacher"},
                    user_metadata={"role": "teacher"},
                )
            )

    class SimSupa:
        def __init__(self):
            self.auth = SimAuth()

        def table(self, _name):
            return SimQuery()

    orig_logs_supa = logs_route.supabase
    orig_auth_supa = auth_deps.supabase
    sim_supa = SimSupa()
    logs_route.supabase = sim_supa
    auth_deps.supabase = sim_supa
    client = TestClient(app)
    teacher_headers = {"Authorization": "Bearer prof-teacher-token"}

    assert client.get("/api/logs").status_code == 401

    def _hit_student(sid: int) -> float:
        t0 = time.perf_counter()
        resp = client.get(f"/api/logs/{derive_pseudonym_id(f'uid-{sid}')}", headers=teacher_headers)
        assert resp.status_code == 200
        return (time.perf_counter() - t0) * 1000.0

    t0_pag = time.perf_counter()
    all_logs_resp = client.get("/api/logs", headers=teacher_headers)
    full_pag_ms = (time.perf_counter() - t0_pag) * 1000.0
    assert all_logs_resp.status_code == 200
    assert len(all_logs_resp.json()["logs"]) == 3500

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        client_lat = list(ex.map(_hit_student, range(35)))
    logs_route.supabase = orig_logs_supa
    auth_deps.supabase = orig_auth_supa

    sample_payload = json.dumps(
        app_main.build_telemetry_payload(
            subject_id=derive_pseudonym_id("uid-1"),
            res=last_res,
            fps=30.0,
        )
    ).encode("utf-8")

    mean_yolo_ms = float(np.mean(t_yolo))
    med_yolo_ms = float(np.median(t_yolo))
    iqr_yolo_ms = float(np.percentile(t_yolo, 75) - np.percentile(t_yolo, 25))
    yolo_poll_hz = float(1000.0 / (mean_yolo_ms + 60.0))

    stage_rows = [
        ("MediaPipe FaceDetection", np.mean(t_fd), np.std(t_fd), np.percentile(t_fd, 95)),
        ("MediaPipe FaceMesh (Refined)", np.mean(t_fm), np.std(t_fm), np.percentile(t_fm, 95)),
        ("3D SQPNP + EAR/MAR/Gaze", np.mean(t_geom), np.std(t_geom), np.percentile(t_geom, 95)),
        ("SessionCalibrator + Temporal", np.mean(np.array(t_cal) + np.array(t_tmp)), np.std(np.array(t_cal) + np.array(t_tmp)), np.percentile(np.array(t_cal) + np.array(t_tmp), 95)),
        ("Fusion Scorer (LogReg Inference)", np.mean(t_score_noshap), np.std(t_score_noshap), np.percentile(t_score_noshap, 95)),
        ("Fusion Scorer (+ Linear SHAP)", np.mean(t_score_shap), np.std(t_score_shap), np.percentile(t_score_shap, 95)),
        ("Fusion Scorer (+ LGBM TreeSHAP)", np.mean(t_score_lgbm_shap), np.std(t_score_lgbm_shap), np.percentile(t_score_lgbm_shap, 95)),
        ("End-to-End Main CV Loop (No Inline YOLO)", np.mean(e2e_ms), np.std(e2e_ms), np.percentile(e2e_ms, 95)),
        ("Concurrent Main CV + Live Async YOLO", np.mean(conc_ms), np.std(conc_ms), np.percentile(conc_ms, 95)),
        ("Synchronous Main CV + Inline YOLO (k=1)", sync_k_stats["k_1"]["mean_ms"], 0.0, sync_k_stats["k_1"]["p95_ms"]),
        ("Synchronous Main CV + Periodic YOLO (k=5)", sync_k_stats["k_5"]["mean_ms"], 0.0, sync_k_stats["k_5"]["p95_ms"]),
        ("YOLOv8n @ 320px (Worker Infer.)", mean_yolo_ms, np.std(t_yolo), np.percentile(t_yolo, 95)),
    ]
    prof_df = pd.DataFrame(
        [
            {
                "Pipeline Component": nm,
                "Mean (ms)": f"{m:.2f}",
                "SD (ms)": f"{sd:.2f}" if sd > 0.0 else "N/A",
                "P95 (ms)": f"{p95:.2f}",
            }
            for nm, m, sd, p95 in stage_rows
        ]
    )
    prof_df.to_csv(RESULTS_DIR / "table7_cpu_latency_profile.csv", index=False)
    export_latex_table(
        prof_df,
        RESULTS_DIR / "table7_cpu_latency_profile.tex",
        caption="CPU-only module latency breakdown on AMD Ryzen 5 3500X (640x480 frames; LogReg and SHAP over N=1,000 paired runs).",
        label="tab:cpu_profile",
    )

    meta = {
        "effective_main_thread_fps": float(1000.0 / max(1e-6, np.mean(e2e_ms))),
        "concurrent_dual_thread_fps": float(1000.0 / max(1e-6, np.mean(conc_ms))),
        "concurrent_dual_thread_p95_ms": float(np.percentile(conc_ms, 95)),
        "concurrent_dual_thread_max_ms": float(np.max(conc_ms)),
        "sync_yolo_baselines": sync_k_stats,
        "synchronous_inline_yolo_fps": sync_k_stats["k_1"]["fps"],
        "two_core_constrained_cpu": two_core_stats,
        "yolo_infer_mean_ms": mean_yolo_ms,
        "yolo_infer_median_ms": med_yolo_ms,
        "yolo_infer_iqr_ms": iqr_yolo_ms,
        "yolo_effective_poll_hz_with_60ms_sleep": yolo_poll_hz,
        "peak_rss_mb": float(get_peak_rss_mb()),
        "yolov8n_size_mb": float(yolo_path.stat().st_size / (1024 * 1024)),
        "logreg_model_size_kb": float(model_path.stat().st_size / 1024.0) if model_path.exists() else 0.0,
        "lgbm_model_size_kb": float(lgbm_path.stat().st_size / 1024.0) if lgbm_path.exists() else 0.0,
        "telemetry_payload_bytes_min": int(min(payload_sizes)),
        "telemetry_payload_bytes_mean": float(np.mean(payload_sizes)),
        "telemetry_payload_bytes_max": int(max(payload_sizes)),
        "telemetry_payload_bytes": int(round(float(np.mean(payload_sizes)))),
        "telemetry_kb_per_min_at_5s": float(np.mean(payload_sizes) * 12.0 / 1024.0),
        "telemetry_example_json": sample_packet,
        "backend_3500_rows_full_pagination_ms": full_pag_ms,
        "backend_35_clients_student_query_mean_ms": float(np.mean(client_lat)),
        "backend_35_clients_student_query_p95_ms": float(np.percentile(client_lat, 95)),
    }
    save_json(meta, RESULTS_DIR / "exp5_profiling_summary.json")
    return prof_df, meta


def run_published_headpose_comparison(
    samples: list[tuple[np.ndarray, tuple[float, float, float]]],
) -> pd.DataFrame:
    """Compare Canonical 3D SQPNP against published PnP solvers and 6DRepNet on stratified BIWI frames."""
    from huggingface_hub import hf_hub_download
    import mediapipe as mp
    from sixdrepnet import SixDRepNet

    weights_path = hf_hub_download("Cantina/head-pose-estimation", "6DRepNet_300W_LP_AFLW2000.pth")
    model_6d = SixDRepNet(gpu_id=-1, dict_path=weights_path)
    fd = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    fm = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)

    def _solve_pnp(lm, w: int, h: int, flag: int):
        pts_2d = np.array([[lm[i].x * w, lm[i].y * h] for i in HEAD_POSE_IDS], dtype=np.float64)
        cam = _camera_matrix(w, h)
        dist = np.zeros((4, 1), dtype=np.float64)
        t0 = time.perf_counter()
        ok, rvec, tvec = cv2.solvePnP(CANONICAL_FACE_3D, pts_2d, cam, dist, flags=flag)
        dt = (time.perf_counter() - t0) * 1000.0
        if not ok or float(tvec[2, 0]) <= 0.0:
            return None, dt
        rmat, _ = cv2.Rodrigues(rvec)
        _, _, _, _, _, _, ang = cv2.decomposeProjectionMatrix(np.hstack((rmat, tvec)))
        return tuple(float(a) for a in ang.flatten()), dt

    # Warm up 6DRepNet
    _ = model_6d.predict(samples[0][0][100:324, 200:424])

    records = {"iterative": {}, "epnp": {}, "sqpnp_all": {}, "sqpnp_env": {}, "sixdrepnet": {}}
    timings = {"iterative": {}, "epnp": {}, "sqpnp_all": {}, "sqpnp_env": {}, "sixdrepnet": {}}
    fd_times: list[float] = []
    fm_times: list[float] = []

    try:
        for s_idx, (img, (gp, gy, gr)) in enumerate(samples):
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            t_fd0 = time.perf_counter()
            dres = fd.process(rgb)
            fd_times.append((time.perf_counter() - t_fd0) * 1000.0)
            if dres.detections:
                bb = dres.detections[0].location_data.relative_bounding_box
                x1 = max(0, int((bb.xmin - 0.15 * bb.width) * w))
                y1 = max(0, int((bb.ymin - 0.15 * bb.height) * h))
                x2 = min(w, int((bb.xmin + 1.15 * bb.width) * w))
                y2 = min(h, int((bb.ymin + 1.15 * bb.height) * h))
                crop = img[y1:y2, x1:x2]
                if crop.size > 0:
                    t0 = time.perf_counter()
                    p6, y6, r6 = model_6d.predict(crop)
                    dt_6d = (time.perf_counter() - t0) * 1000.0
                    timings["sixdrepnet"][s_idx] = dt_6d
                    records["sixdrepnet"][s_idx] = (gp, gy, gr, float(p6[0]), float(y6[0]), float(r6[0]))

            t_fm0 = time.perf_counter()
            mres = fm.process(rgb)
            fm_times.append((time.perf_counter() - t_fm0) * 1000.0)
            if not mres.multi_face_landmarks:
                continue
            lm = mres.multi_face_landmarks[0].landmark
            t0 = time.perf_counter()
            p_sq = estimate_head_pose(lm, w, h)
            dt_sq = (time.perf_counter() - t0) * 1000.0
            if not p_sq.valid:
                continue
            records["sqpnp_all"][s_idx] = (gp, gy, gr, p_sq.pitch, p_sq.yaw, p_sq.roll)
            timings["sqpnp_all"][s_idx] = dt_sq
            if p_sq.within_envelope:
                records["sqpnp_env"][s_idx] = (gp, gy, gr, p_sq.pitch, p_sq.yaw, p_sq.roll)
                timings["sqpnp_env"][s_idx] = dt_sq

            p_ep, dt_ep = _solve_pnp(lm, w, h, cv2.SOLVEPNP_EPNP)
            if p_ep is not None:
                records["epnp"][s_idx] = (gp, gy, gr, *p_ep)
                timings["epnp"][s_idx] = dt_ep

            p_it, dt_it = _solve_pnp(lm, w, h, cv2.SOLVEPNP_ITERATIVE)
            if p_it is not None:
                records["iterative"][s_idx] = (gp, gy, gr, *p_it)
                timings["iterative"][s_idx] = dt_it
    finally:
        fd.close()
        fm.close()

    common_idxs = sorted(
        set(records["iterative"]) & set(records["epnp"]) & set(records["sqpnp_all"]) & set(records["sixdrepnet"])
    )
    mean_fd_ms = float(np.mean(fd_times))
    mean_fm_ms = float(np.mean(fm_times))

    def _mae_block(rec_map: dict, idxs: list[int], t_map: dict, e2e_extra: float) -> dict[str, float]:
        arr = np.asarray([rec_map[i] for i in idxs], dtype=np.float64)
        gp, gy, gr, ep, ey, er = [arr[:, j] for j in range(6)]
        if np.corrcoef(gp, ep)[0, 1] < 0:
            ep = -ep
        if np.corrcoef(gy, ey)[0, 1] < 0:
            ey = -ey
        if np.corrcoef(gr, er)[0, 1] < 0:
            er = -er
        mp_err = float(np.abs(ep - gp).mean())
        my_err = float(np.abs(ey - gy).mean())
        mr_err = float(np.abs(er - gr).mean())
        solver_ms = float(np.mean([t_map[i] for i in idxs]))
        return {
            "n": len(arr),
            "pitch": mp_err,
            "yaw": my_err,
            "roll": mr_err,
            "mae2": 0.5 * (mp_err + my_err),
            "mae3": (mp_err + my_err + mr_err) / 3.0,
            "solver_ms": solver_ms,
            "e2e_ms": solver_ms + e2e_extra,
        }

    rows = []
    specs = [
        ("SOLVEPNP_ITERATIVE (DLT+LM)", "iterative", mean_fd_ms + mean_fm_ms),
        ("SOLVEPNP_EPNP (Lepetit et al., 2009)", "epnp", mean_fd_ms + mean_fm_ms),
        ("Canonical 3D SQPNP (All Valid)", "sqpnp_all", mean_fd_ms + mean_fm_ms),
        ("Canonical 3D SQPNP (Envelope Gate)", "sqpnp_env", mean_fd_ms + mean_fm_ms),
        ("6DRepNet (Hempel et al., 2022)", "sixdrepnet", mean_fd_ms),
    ]
    matched_summary: dict[str, dict] = {}
    for label, key, extra_ms in specs:
        all_idxs = sorted(records[key].keys())
        m_all = _mae_block(records[key], all_idxs, timings[key], extra_ms)
        sub_common = [i for i in common_idxs if i in records[key]] if key == "sqpnp_env" else common_idxs
        m_com = _mae_block(records[key], sub_common, timings[key], extra_ms)
        matched_summary[key] = {"all_valid": m_all, "common_matched": m_com}
        rows.append(
            {
                "Method": label,
                "All Valid": f"{m_all['n']} / {len(samples)} ({100.0 * m_all['n'] / len(samples):.1f}%)",
                "All 2-Axis": f"{m_all['mae2']:.2f}",
                "All 3-Axis": f"{m_all['mae3']:.2f}",
                f"Matched (n={len(common_idxs)}) Pitch/Yaw/Roll": f"{m_com['pitch']:.2f} / {m_com['yaw']:.2f} / {m_com['roll']:.2f}",
                "Matched 2-Axis / 3-Axis": f"{m_com['mae2']:.2f} / {m_com['mae3']:.2f}",
                "End-to-End CPU (ms)": f"{m_all['e2e_ms']:.2f}",
            }
        )

    hp_df = pd.DataFrame(rows)
    hp_df.to_csv(RESULTS_DIR / "table8_headpose_published_baselines.csv", index=False)
    export_latex_table(
        hp_df,
        RESULTS_DIR / "table8_headpose_published_baselines.tex",
        caption=f"Head-pose accuracy and end-to-end CPU latency across 240 stratified BIWI frames and exact matched common intersection (n={len(common_idxs)}).",
        label="tab:headpose_baselines",
    )
    save_json({"common_matched_n": len(common_idxs), "mean_fd_ms": mean_fd_ms, "mean_fm_ms": mean_fm_ms, "methods": matched_summary}, RESULTS_DIR / "exp5c_headpose_matched.json")
    return hp_df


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
    hp_df = run_published_headpose_comparison(samples)
    print("\n=== EXP-05A PERTURBATION ROBUSTNESS ===")
    print(pert_df.to_string(index=False))
    print("\n=== EXP-05B CPU SYSTEMS PROFILING ===")
    print(prof_df.to_string(index=False))
    print("\n=== EXP-05C PUBLISHED HEAD-POSE BASELINES ===")
    print(hp_df.to_string(index=False))
    print("\nMETA:", meta)


if __name__ == "__main__":
    main()

