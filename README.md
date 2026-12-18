# ProctorAI — AI Classroom & Exam Monitoring System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/OpenCV-Computer Vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/MediaPipe-Face Detection-00BCD4?style=flat-square&logoColor=white" alt="MediaPipe">
  <img src="https://img.shields.io/badge/YOLOv8-Object Detection-FF6F00?style=flat-square&logoColor=white" alt="YOLO">
  <img src="https://img.shields.io/badge/scikit--learn-Temporal Fusion-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/SHAP-Explainable AI-8A2BE2?style=flat-square&logoColor=white" alt="SHAP">
  <img src="https://img.shields.io/badge/Pytest-20 Passing-0A9EDC?style=flat-square&logo=pytest&logoColor=white" alt="Pytest">
  <img src="https://img.shields.io/badge/Supabase-Database-3ECF8E?style=flat-square&logo=supabase&logoColor=white" alt="Supabase">
  <img src="https://img.shields.io/badge/Chart.js-Analytics-FF6384?style=flat-square&logo=chartdotjs&logoColor=white" alt="Chartjs">
  <img src="https://img.shields.io/badge/HTML-Frontend-E34F26?style=flat-square&logo=html5&logoColor=white" alt="HTML">
  <img src="https://img.shields.io/badge/CSS-Frontend-1572B6?style=flat-square&logo=css3&logoColor=white" alt="CSS">
  <img src="https://img.shields.io/badge/JavaScript-Frontend-F7DF1E?style=flat-square&logo=javascript&logoColor=black" alt="JS">
  <img src="https://img.shields.io/badge/Netlify-Frontend Hosting-00C7B7?style=flat-square&logo=netlify&logoColor=white" alt="Netlify">
  <img src="https://img.shields.io/badge/Render-Backend Hosting-46E3B7?style=flat-square&logo=render&logoColor=white" alt="Render">
  <img src="https://img.shields.io/badge/GitHub Actions-CI/CD-2088FF?style=flat-square&logo=githubactions&logoColor=white" alt="Actions">
  <img src="https://img.shields.io/badge/PyInstaller-EXE Build-336791?style=flat-square&logoColor=white" alt="PyInstaller">
  <img src="https://img.shields.io/badge/License-MIT-4CAF50?style=flat-square" alt="License">
  <img src="https://img.shields.io/badge/Build-Passing-brightgreen?style=flat-square" alt="Build">
</p>

<p align="center">
  AI-powered real-time exam monitoring system combining canonical 3D head-pose estimation, per-session baseline calibration, asynchronous YOLOv8 phone detection, calibrated temporal behavioral fusion with SHAP risk drivers, and a cloud analytics dashboard.
</p>

---

## Table of Contents

- [Overview](#overview)
- [Evaluation & Benchmarks](#evaluation--benchmarks)
- [System Architecture](#system-architecture)
- [Features](#features)
- [Project Structure](#project-structure)
- [Web Interface Screenshots](#web-interface-screenshots)
- [Technology Stack](#technology-stack)
- [How It Works](#how-it-works)
- [Computer Vision Modules](#computer-vision-modules)
- [Score Calculation](#score-calculation)
- [API Reference](#api-reference)
- [Database Schema](#database-schema)
- [Installation & Setup](#installation--setup)
- [Reproducing Benchmarks & Tests](#reproducing-benchmarks--tests)
- [Building the EXE](#building-the-exe)
- [Deployment](#deployment)
- [Known Difficulties & Solutions](#known-difficulties--solutions)
- [License](#license)

---

## Overview

**ProctorAI** is a full-stack AI-powered proctoring system built for classroom and online exam environments. It runs as a desktop application on the student's computer during an exam, continuously analyzing behavior through the webcam using computer vision. All data is sent in real-time to a cloud backend and visualized on a web-based teacher dashboard.

The system was designed to solve a real problem: **how can a teacher monitor multiple students during a digital exam without being physically present?** ProctorAI answers this by automating behavioral monitoring through AI — detecting suspicious behaviors like phone use, looking away, talking, or multiple people in the frame — and summarizing everything with an **Attention Score** and a **Suspicious Score**.

**Live Links:**

- Dashboard: [https://ai-classroom-exam-monitoring.netlify.app](https://ai-classroom-exam-monitoring.netlify.app)
- Backend API: [https://ai-classroom-exam-monitoring.onrender.com](https://ai-classroom-exam-monitoring.onrender.com)
- Download Client: [GitHub Releases](https://github.com/Masud744/ProctorAI/releases)

---

## Evaluation & Benchmarks

ProctorAI is verified through automated unit/integration tests and five reproducible public benchmarks under [experiments/](experiments/):

- **Automated Test Suite (`tests/`):** `20` deterministic `pytest` checks covering canonical 3D `solvePnP` & iris gaze geometry, MAD session calibration (including off-axis warm-up poisoning rejection & `±12°` offset clamping), Δt-weighted FPS-invariant sliding windows, Noisy-OR guarded `TemporalBehaviorScorer` scenario alerts, FastAPI JWT/RBAC route protection, server-side student role lock, and domain-salted HMAC zero-PII client telemetry payloads.

| Benchmark / Module | Dataset / Scope | Key Verified Metric |
| :--- | :--- | :--- |
| **Canonical 3D `solvePnP` (`exp1` & `exp5c`)** | BIWI Kinect (`20` subjects, `12,160` valid / `9,282` envelope frames; `240` comparison frames) | `11.21° ± 3.34°` matched 2-axis (`8.78° ± 2.41°` 3-axis) vs legacy `29.15° ± 7.88°` (`W = 1.0, p = 3.81e-6`); `8.65° ± 2.55°` envelope 3-axis (`59.2%` total coverage); false-forward at `>= 30°` cut `34.19% → 0.15%`; `12.94 ms` e2e SQPNP vs `142.90 ms` e2e `6DRepNet` (`11.3×` faster; `8.18°` vs `4.56°` matched 3-axis) |
| **Eye-Closure / Drowsiness (`exp2`)** | `23,116` images (`15,917` faces; `n = 128` stem-clean test) | `0.905–0.907` AUROC (LightGBM / RF) vs `0.783` fixed `EAR < 0.20` rule (`24.79%` awake FPR across `n = 7,374`) |
| **Phone Detection (`exp3`)** | MS COCO `val2017` (`4,952` images; `214` phone / `59` foreground `>= 2%` phones) | `90.9%` image precision (`[0.764, 0.969]`), `14.0%` all-phone / `47.5%` foreground recall, `0.06%` neg FPR at `320px` + `>= 2%` area (`17.0 ms` all-image `1.75×` / `15.7 ms` steady-state `1.90×` vs `640px`) |
| **Temporal Fusion (`exp4`)** | DAiSEE (`7,918` clips / `101` subjects; `1,638` official test) | Balanced LogReg `0.705` CV / `0.787` test AUROC (`ΔAUPRC = +0.055`, `[+0.016, +0.100]` vs `S0`; `13/101 → 4/101` engaged false closure after MAD calibration, `p = 0.0069`); Prior-Calibrated `0.783` test AUROC / `0.269` AUPRC / `0.044` Brier (`0.770` guarded); `30→15/10` Hz & burst-drop PERCLOS `r >= 0.9994` across `91` clips |
| **CPU & Backend Profiling (`exp5`)** | Dual-thread CV loop + authenticated in-process `FastAPI TestClient` | Concurrent CV+YOLO `16.77 ms` (`59.62 FPS` on `6` cores; `14.34 ms` / `69.71 FPS` pinned to `2` cores) vs sync `k=1` `62.71 ms` (`15.95 FPS`), async worker polling `11.97 Hz` (`23.52 ms` infer + `60 ms` sleep), Linear SHAP `0.51 ms`; `357 B` mean `[348–401 B]` JSON (`4.18 KB/min`); `3,500`-row pagination `80.60 ms` (`30.51 ms` mean across `35` clients) |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Client["Desktop Client (main.py)"]
        CAM["ThreadedCamera (640px cap)"] --> PIPE["ProctorPipeline (geometry + SessionCalibrator)"]
        CAM --> YOLO["AsyncPhoneDetector (YOLOv8n 320px daemon)"]
        YOLO --> PIPE
        PIPE --> WIN["TemporalWindowExtractor (10s / 2s Δt features)"]
        WIN --> SCORE["TemporalBehaviorScorer (Calibrated LogReg + SHAP)"]
    end

    SCORE -- "HTTPS POST /log (Bearer JWT, ~357 B)" --> API["FastAPI Backend (Render)"]
    API -- "SQL / Auth" --> DB["Supabase (PostgreSQL + Auth)"]
    API -- "HTTPS GET /logs /alerts (every 10s)" --> WEB["Teacher & Student Dashboards (Netlify)"]
```

**Data Flow:**

1. Student opens `ProctorAI.exe` → logs in via Tkinter window
2. `ThreadedCamera` captures frames (`640px` width cap) while `AsyncPhoneDetector` runs `YOLOv8n @ 320px` in a daemon thread
3. `ProctorPipeline` computes EAR/MAR/iris gaze and canonical 3D `solvePnP` head pose, runs `SessionCalibrator` baseline adaptation, and scores 10 s / 2 s Δt-weighted windows via `TemporalBehaviorScorer` (with Noisy-OR guardrails + top-3 SHAP/guardrail drivers)
4. Every 5 seconds, `send_log` posts a ~357 B mean (`348–401 B`) pseudonymous payload (`student_id = "stu_<hmac[:12]>"` using domain-salted HMAC-SHA256, zero `student_name`/email) with an `Authorization: Bearer` JWT to FastAPI
5. Backend verifies the JWT against Supabase Auth, overwrites `student_id` with a server-side HMAC-SHA256 `stu_<hmac[:12]>` pseudonym (`student_name = NULL`), persists the 11 core columns in Supabase `monitoring_logs`, and writes pseudonymized alerts to `alerts` when `suspicious_score >= 50`
6. Teacher Dashboard fetches logs every 10 seconds and displays charts and alerts

---

## Features

### Student Monitoring Client (Desktop App)

| Feature                 | Description                                                |
| ----------------------- | ---------------------------------------------------------- |
| Face Detection          | Detects whether a face is present using MediaPipe          |
| Multiple Face Detection | Flags when more than one person is visible                 |
| Eye Tracking            | Session-calibrated Eye Aspect Ratio (EAR) & PERCLOS eye-closure tracking     |
| Head Pose Estimation    | Canonical 3D solvePnP with reprojection/envelope gating & iris gaze offset   |
| Talking Detection       | Delta-t normalized MAR variance & peak ratio across sliding time windows     |
| Phone Detection         | YOLOv8n model — detects mobile phones in frame                               |
| Attention Score         | Calibrated 0–100 attention score from temporal behavioral fusion             |
| Suspicious Score        | Calibrated 0–100 risk score with top-3 SHAP risk attributions                |
| Auto Logging            | Sends data every 5 seconds via background thread           |
| Login Window            | Tkinter-based login authenticating against the backend     |
| Visual Overlay          | Real-time panel showing all detection flags and score bars |
| Pseudonymous Logging    | Hashes identity locally to `stu_<hex12>` with zero PII sent |

### Teacher Dashboard (Web)

| Feature                 | Description                                                                 |
| ----------------------- | --------------------------------------------------------------------------- |
| Total Logs Count        | Displays total monitoring events (up to 10,000 rows via `/logs` pagination) |
| Active Students Pill    | Live count badge showing unique active students                             |
| Instant Student Search  | Real-time zero-latency search box filtering logs by pseudonymized student ID |
| Student Dropdown Filter | Dynamic dropdown to filter analytics and charts for a single student        |
| Avg Attention           | Average attention score across all logs / filtered student                  |
| Avg Suspicious          | Average suspicious score across all logs / filtered student                 |
| High Alerts             | Count of logs with suspicious score ≥ 50                                    |
| Attention Chart         | Interactive line chart of attention scores over time                        |
| Suspicious Chart        | Interactive line chart of suspicious scores over time                       |
| Behavior Breakdown      | Doughnut chart — phone, talking, eyes closed, looking away                  |
| Alert List              | High suspicious events with pseudonymized subject ID and timestamp          |
| Smart Auto-Pagination   | Automatically fetches large datasets without row-limit truncation           |
| Live Refresh            | Auto-refreshes every 10 seconds                                             |
| Full Log Table          | Detailed table with all monitoring fields and badge indicators              |

### Student Dashboard (Web)

| Feature          | Description                                     |
| ---------------- | ----------------------------------------------- |
| Personal Stats   | Own total sessions, avg scores, alerts count    |
| Score Circles    | Visual circular indicators for latest scores    |
| Status Badge     | Good Standing / Needs Attention / Under Review  |
| Improvement Tips | Auto-generated tips based on detected behaviors |
| History Charts   | Line charts of own scores over time             |
| Log History      | Table of own monitoring history                 |

### Authentication System

| Feature            | Description                                                 |
| ------------------ | ----------------------------------------------------------- |
| Student Signup     | Email + password + full name + student ID (server locks `role = "student"`) |
| Login              | Email/password with role-based redirect and Bearer JWT (`teacher`/`student`) |
| Email Verification | Supabase sends confirmation email on signup via Gmail SMTP                   |
| Forgot Password    | Password reset link sent via Gmail SMTP (sender: ProctorAI)                  |
| Role Protection    | `require_teacher` protects `/logs`, `/students`, `/alerts`; students read `/logs/me` |
| Teacher Account    | Created manually via Supabase dashboard (not public signup) |

---

## Project Structure

```
ProctorAI/
│
├── main.py                                    # Student monitoring client (desktop / EXE entry point)
├── yolov8n.pt                                 # YOLOv8 nano model weights (bundled for EXE/desktop detection)
├── requirements.txt                           # Runtime Python dependencies
├── requirements-research.txt                  # Evaluation, benchmarking, and test dependencies
├── pytest.ini                                 # Pytest configuration (pythonpath and testpaths)
├── install.bat / run.bat / run.sh             # Local setup and launch scripts
├── Procfile / runtime.txt                     # Render deployment config
├── ProctorAI.spec                             # PyInstaller build spec
├── LICENSE                                    # MIT License
│
├── screenshots/                               # Web dashboard and authentication UI screenshots
│
├── computer_vision/                           # Modular perception, calibration, and scoring package
│   ├── core/
│   │   ├── geometry.py                        # Canonical 3D solvePnP pose, iris gaze, EAR, MAR
│   │   ├── calibration.py                     # Per-session MAD-based baseline calibration
│   │   ├── temporal_features.py               # Delta-t normalized 10s/2s sliding-window features
│   │   └── pipeline.py                        # Headless ProctorPipeline runtime orchestrator
│   ├── behavior_analysis/
│   │   ├── temporal_fusion.py                 # Calibrated ML fusion + SHAP attribution scorer
│   │   ├── temporal_fusion_model.joblib       # Pretrained calibrated logistic fusion artifact
│   │   ├── attention_score.py                 # Legacy rule-based AttentionScorer baseline
│   │   └── suspicious_score.py                # Legacy rule-based SuspiciousScorer baseline
│   ├── face_detection/                        # Face presence and FaceMesh landmark modules
│   ├── eye_tracking/                          # Eye Aspect Ratio tracking module
│   ├── mouth_detection/                       # Mouth Aspect Ratio talking detection module
│   ├── head_pose/                             # Head pose module
│   ├── phone_detection/                       # Threaded YOLOv8n phone detector
│   ├── sleep_detection/                       # Eye-closure fatigue helper
│   └── utils/
│       └── helpers.py                         # Shared overlay drawing utilities
│
├── backend/                                   # FastAPI backend
│   ├── main.py                                # FastAPI app + CORS + router registration
│   ├── auth_deps.py                           # Bearer JWT validation, RBAC guards, HMAC pseudonymizer
│   ├── database.py                            # Supabase client initialization
│   ├── models.py                              # Pydantic models (MonitoringLog etc.)
│   ├── requirements.txt                     # Backend-specific dependencies
│   └── routes/
│       ├── auth.py                            # /signup (student role-locked) /login /forgot-password
│       └── logs.py                            # Protected /log /logs/me /logs /logs/{id} /students /alerts
│
├── frontend/                                  # Web dashboard (static HTML/CSS/JS)
│   ├── index.html                             # Login + Signup + Forgot Password page
│   ├── style.css                              # Login page styles
│   ├── script.js                              # Login/signup/forgot logic
│   ├── config.js                              # API base URL config
│   ├── teacher/
│   │   ├── index.html                         # Teacher dashboard
│   │   ├── style.css
│   │   └── script.js                          # Charts, logs, student filter logic
│   └── student/
│       ├── index.html                         # Student dashboard
│       ├── style.css
│       └── script.js                          # Personal scores, tips, chart logic
│
├── experiments/                               # Reproducible benchmark & evaluation suite
│   ├── common.py                              # Shared I/O, plotting, and seed helpers
│   ├── exp1_biwi_pose.py                      # BIWI Kinect 3D head-pose benchmark
│   ├── exp2_drowsiness.py                     # Subject-disjoint eye-closure/drowsiness evaluation
│   ├── exp3_coco_phone.py                     # MS COCO val2017 mobile phone detection benchmark
│   ├── exp4_daisee_fusion.py                  # DAiSEE temporal fusion, SHAP, and FPS invariance
│   ├── exp5_robustness_and_profiling.py       # Perturbation robustness & CPU latency profiling
│   ├── regenerate_figures.py                  # Deterministic Matplotlib figure regeneration
│   └── results/                               # Saved summary JSONs, CSV/LaTeX tables, fusion models
│
├── tests/                                     # Unit & integration test suite
│   ├── test_geometry.py
│   ├── test_calibration.py
│   ├── test_temporal_features.py
│   └── test_fusion_and_backend.py
│
└── .github/
    └── workflows/
        └── build.yml                          # GitHub Actions — auto-builds ProctorAI.exe on tag push
```

---

## Web Interface Screenshots

### Teacher Dashboard
![Teacher Dashboard](screenshots/teachers_dashboard.png)
Real-time analytics dashboard showing monitoring metrics, charts, high-suspicious alerts, and paginated student logs.

### Student Dashboard
![Student Dashboard](screenshots/student_dashboard.png)
Personal dashboard showing individual attention/suspicious scores, status badge, and improvement tips.

### Authentication & Account Flows

| Login | Student Signup | Email Verification | Password Reset |
| :---: | :---: | :---: | :---: |
| ![Login Page](screenshots/login_page.png) | ![Signup Page](screenshots/signup_page.png) | ![Signup Auth](screenshots/signup_auth.png) | ![Password Reset](screenshots/reset_auth.png) |

---

## Technology Stack

### Desktop Client

| Tool                  | Purpose                                                     |
| --------------------- | ----------------------------------------------------------- |
| Python 3.10+          | Core language (`3.10` in Windows CI builds; `3.11` in dev)  |
| OpenCV                | Camera capture, frame resizing, and 3D `solvePnP` geometry  |
| MediaPipe             | Face Detection & 478-point FaceMesh (`0.10.9` CI / `0.10.14` bench) |
| Ultralytics YOLOv8n   | Asynchronous phone detection (`imgsz=320`, `conf=0.4`)      |
| NumPy & scikit-learn  | Metric geometry & calibrated logistic temporal fusion       |
| SHAP                  | Top-3 per-window risk driver attributions (`LinearExplainer`) |
| Tkinter               | Login window GUI                                            |
| Requests & Threading  | Threaded camera/YOLO workers & non-blocking telemetry POSTs |
| PyInstaller           | Packaging into Windows `.exe` via `ProctorAI.spec` / CI     |

### Evaluation & Testing

| Tool                              | Purpose                                                |
| --------------------------------- | ------------------------------------------------------ |
| SciPy, Pandas, PyArrow            | Statistical tests (`Wilcoxon`, `McNemar`) & `.parquet` I/O |
| LightGBM, XGBoost, PyTorch        | Comparative gradient-boosted & `1D-CNN+BiGRU` baselines |
| Matplotlib & Seaborn              | Deterministic publication figure regeneration          |
| Pytest & FastAPI TestClient       | 20 unit & integration tests across CV, ML fusion, & API RBAC layers |

### Backend

| Tool                | Purpose                          |
| ------------------- | -------------------------------- |
| FastAPI             | REST API framework               |
| Supabase Python SDK | Database and Auth client         |
| Pydantic            | Request/response data validation |
| Uvicorn             | ASGI server                      |
| Render              | Cloud deployment (free tier)     |

### Database & Auth

| Tool          | Purpose                                                  |
| ------------- | -------------------------------------------------------- |
| Supabase      | PostgreSQL database + built-in Auth system               |
| Supabase Auth | Email/password login, email verification, password reset |
| Gmail SMTP    | Custom email sender for branded ProctorAI emails         |

### Frontend

| Tool               | Purpose                                       |
| ------------------ | --------------------------------------------- |
| HTML5 / CSS3       | Structure and styling                         |
| Vanilla JavaScript | API calls and all interactivity               |
| Chart.js 4.4.1     | Line charts and doughnut charts               |
| Netlify            | Static site hosting, auto-deploys from GitHub |

### CI/CD

| Tool                        | Purpose                                         |
| --------------------------- | ----------------------------------------------- |
| GitHub Actions              | Auto-builds `.exe` on `git tag` push            |
| windows-latest runner       | Builds Windows executable in the cloud          |
| softprops/action-gh-release | Uploads `.exe` to GitHub Releases automatically |

---

## How It Works

### Step 1 — Student Login

Student opens `ProctorAI.exe`. A Tkinter window asks for email and password. Credentials are sent via HTTPS POST to `/api/auth/login`. Backend calls Supabase Auth. If login succeeds and the user role is `student`, the monitoring session begins. Teacher accounts cannot use the desktop client.

### Step 2 — Camera Monitoring & Calibration Loop

OpenCV opens the webcam (`cv2.VideoCapture`) and streams frames into `ProctorPipeline` (`computer_vision/core/pipeline.py`). Every frame passes through:

1. **MediaPipe Face Detection** → face count, `face_presence`, and `multiple_faces` flag
2. **MediaPipe Face Mesh (`refine_landmarks=True`)** → 478 3D landmarks + iris landmarks when a face is present
3. **Metric-Normalized Geometry (`computer_vision/core/geometry.py`)** → EAR, MAR, iris horizontal gaze offset, and canonical 6-point 3D `solvePnP` head pose with reprojection-error (`<= 25 px` or `0.04 * max(W, H)`) and operating-envelope validation
4. **Online Baseline Calibration (`SessionCalibrator`)** → adapts resting EAR, MAR, and neutral head-pose/gaze offsets from up to 30 valid frames (`max 8 s` warmup) using robust median/MAD statistics
5. **FPS-Normalized Temporal Window (`TemporalWindowExtractor`)** → aggregates 16 Δt-weighted behavioral features across `10.0 s` and `2.0 s` sliding windows (`PERCLOS`, blink rate, max eye closure / away streaks, MAR variance, off-axis pose ratios, iris gaze deviation, phone ratio)
6. **YOLO Phone Detection** → separate background thread checking `"cell phone"` detections with bounding-box area gating

### Step 3 — Score Calculation & Attribution

`TemporalBehaviorScorer` computes calibrated risk probabilities (`suspicious_score` and `attention_score` in `0–100`) along with top-3 positive risk drivers (via SHAP when the ML fusion model is loaded, or log-odds prior contributions). Logs are queued asynchronously to the FastAPI backend.

### Step 4 — Auto Logging

Every 5 seconds, a background `threading.Thread` POSTs current scores and all flags to `/api/log`. Non-blocking so the camera loop never pauses.

### Step 5 — Backend Storage

FastAPI validates the `MonitoringLog` payload with Pydantic, extracts the 11 core database fields into Supabase `monitoring_logs`, and (when `suspicious_score >= 50`) inserts an alert into `alerts` with a summary description enriched by up to 3 `risk_drivers` when provided.

### Step 6 — Teacher Dashboard

JavaScript fetches `/api/logs` every 10 seconds. Renders Chart.js graphs, alert cards, behavior breakdown doughnut chart, and a full detailed log table. Teacher can filter by student from a dropdown.

---

## Computer Vision Modules

### Eye Tracking — EAR & PERCLOS

```
        |p2 - p6| + |p3 - p5|
EAR =  ──────────────────────
              2 * |p1 - p4|

LEFT_EYE_IDS  = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_IDS = (362, 385, 387, 263, 373, 380)
Calibrated threshold: clamp(0.72 * median_EAR_baseline, 0.14, 0.28)
```

### Canonical 3D Head Pose & Iris Gaze — solvePnP

```
HEAD_POSE_IDS = (1, 152, 33, 263, 61, 291) matched against CANONICAL_FACE_3D (mm)

cv2.solvePnP() + cv2.decomposeProjectionMatrix() → (pitch, yaw, roll)
Reprojection gate: mean pixel error <= max(25.0, 0.04 * max(W, H))
Operating envelope: |yaw| <= 50°, |pitch| <= 40°, |roll| <= 30°
Iris gaze offset: normalized horizontal offset in [-0.5, +0.5] across landmarks (33,133,468) and (362,263,473)
```

### Talking Detection — MAR Variance

```
        |p2-p8| + |p3-p7| + |p4-p6|
MAR =  ─────────────────────────────
                2 * |p1-p5|

MOUTH_IDS = (61, 81, 13, 311, 308, 402, 14, 178)
Short sliding window (2.0 s) & 10.0 s window Δt-weighted statistics: mar_var_short, mar_peak_ratio
```

### Phone Detection — YOLOv8n (`AsyncPhoneDetector`)

```
Model: yolov8n.pt (nano — ~6.25 MB, optimized for CPU latency)
Inference config: imgsz=320, conf=0.4, class filter="cell phone" only
Size filter: bounding_box_area >= frame_area * 0.02
Threading: daemon worker synchronized via threading.Lock() in main.py
```

---

## Score Calculation

### Primary Mode — Calibrated Temporal Fusion & Attribution (`TemporalBehaviorScorer`)

1. `TemporalWindowExtractor` maintains Δt-weighted sliding windows (`10.0 s` primary, `2.0 s` short window) producing 16 time-normalized behavioral features (`FEATURE_NAMES` in `computer_vision/core/temporal_features.py`).
2. `TemporalBehaviorScorer` loads `computer_vision/behavior_analysis/temporal_fusion_model.joblib` (prior-calibrated Logistic Regression, `mode = "trained_ml_fusion"`) or falls back to calibrated priors (`mode = "calibrated_logistic_prior"`), and wraps `p_ml` inside deterministic Noisy-OR integrity guardrails (`1 - (1 - p_ml) * prod(1 - p_k)`) covering phone detection, multi-face presence, camera absence, sustained off-axis gazing, high PERCLOS, and sustained MAR bursts (`susp = 1` focused vs `55–95` under violation scenarios).
3. Total risk probability `p` maps to `suspicious_score = round(100 * p)` and `attention_score = 100 - suspicious_score` (clipped to `0–100`), alongside the top-3 positive risk drivers (`top_risk_drivers`) merging Linear SHAP contributions and guardrail log-odds `-ln(1 - p_k)`.

### Legacy Ablation Baseline (`score_legacy_heuristic`)

Fixed-threshold deductions/additions in `AttentionScorer` and `SuspiciousScorer` are retained strictly via `TemporalBehaviorScorer.score_legacy_heuristic(...)` for controlled `S0` ablation comparisons (`>= 50` suspicious threshold triggers `alerts` storage).

---

## API Reference

**Base URL:** `https://ai-classroom-exam-monitoring.onrender.com/api`

| Method | Endpoint                | Auth / Scope | Description                            |
| ------ | ----------------------- | ------------ | -------------------------------------- |
| POST   | `/auth/signup`          | Public       | Register a new student (`role` locked server-side to `"student"`) |
| POST   | `/auth/login`           | Public       | Login, returns Supabase JWT access token |
| POST   | `/auth/forgot-password` | Public       | Send password reset email              |
| POST   | `/log`                  | Bearer JWT   | Submit monitoring telemetry (overwritten with HMAC `stu_<hex12>`) |
| GET    | `/logs/me`              | Bearer JWT   | Fetch authenticated user's own logs    |
| GET    | `/logs`                 | Teacher RBAC | Get all pseudonymized logs (`403` for students) |
| GET    | `/logs/{student_id}`    | Owner / Teacher | Fetch logs for a pseudonymized student ID |
| GET    | `/students`             | Teacher RBAC | Get list of unique pseudonymized subject IDs |
| GET    | `/alerts`               | Teacher RBAC | Get high suspicious alert events       |

### POST /log — Request Body Example

Requires `Authorization: Bearer <access_token>`. Supports the core pseudonymous telemetry fields (`357 B` mean / `348–401 B` packed JSON serialized from `main.py` without `student_name` or raw email) plus optional enriched telemetry defined in `backend/models.py`:

```json
{
  "student_id": "stu_a1b2c3d4e5f6",
  "attention_score": 85,
  "suspicious_score": 15,
  "phone_detected": false,
  "talking": false,
  "eyes_closed": false,
  "looking_forward": true,
  "face_count": 1,
  "multiple_faces": false,
  "face_present": true,
  "calibration_ready": true,
  "risk_drivers": ["off_axis_ratio"],
  "fps": 30.0,
  "head_yaw": 4.2,
  "head_pitch": -1.8,
  "perclos": 0.035
}
```

---

## Database Schema

```sql
create table monitoring_logs (
  id               int8 primary key generated always as identity,
  created_at       timestamptz default now(),
  student_id       text,
  student_name     text,
  attention_score  int,
  suspicious_score int,
  phone_detected   bool,
  talking          bool,
  eyes_closed      bool,
  looking_forward  bool,
  face_count       int,
  multiple_faces   bool,
  face_present     bool
);

create table alerts (
  id               uuid primary key default gen_random_uuid(),
  created_at       timestamptz default now(),
  alert_type       text,
  suspicious_score int,
  description      text,
  is_reviewed      bool default false
);

create table users (
  id         uuid primary key default gen_random_uuid(),
  created_at timestamptz default now(),
  email      text unique not null,
  full_name  text,
  role       text check (role in ('student', 'teacher')) default 'student',
  student_id text unique
);
```

---

## Installation & Setup

### Option A — Download Release (For Students)

1. Go to [GitHub Releases](https://github.com/Masud744/ProctorAI/releases)
2. Download `ProctorAI.exe` from the latest release
3. Run the `.exe` directly — no installation needed
4. Login with your student credentials

**Requirements:** Windows 10/11, Webcam, Internet connection

### Option B — Run from Source (For Developers)

```bash
git clone https://github.com/Masud744/ProctorAI.git
cd ProctorAI

python -m venv venv
venv\Scripts\activate  # On Linux/macOS: source venv/bin/activate

pip install -r requirements.txt
```

Create `backend/.env`:

```
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_anon_key
```

Run backend:

```bash
uvicorn backend.main:app --reload --port 8000
```

Run monitoring client:

```bash
python main.py
```

Open frontend locally:

```bash
cd frontend
python -m http.server 8080
# Visit http://localhost:8080
```

---

## Reproducing Benchmarks & Tests

### Running the Unit Tests

```bash
pip install -r requirements-research.txt
pytest -q
```

### Reproducing the Evaluation Suite

All benchmark scripts under `experiments/` use public third-party datasets (BIWI Kinect Head Pose, Driver Drowsiness, MS COCO `val2017`, DAiSEE) placed under `experiments/data/` (gitignored). Precomputed JSON summaries, CSV/LaTeX result tables, and trained linear/tree fusion artifacts are provided in `experiments/results/`:

```bash
python experiments/exp1_biwi_pose.py
python experiments/exp2_drowsiness.py
python experiments/exp3_coco_phone.py
python experiments/exp4_daisee_fusion.py
python experiments/exp5_robustness_and_profiling.py
python experiments/regenerate_figures.py
```

---

## Building the EXE

The project supports two ways to build the Windows executable.

### Method 1 — GitHub Actions (Automated, Recommended)

This is the primary release method. Push a version tag and GitHub Actions automatically builds and publishes the `.exe` to GitHub Releases — no local build environment needed.

```bash
git tag v2.0.0
git push origin v2.0.0
```

The workflow (`.github/workflows/build.yml`) runs on `windows-latest` in the cloud:

1. Checks out the repository code
2. Sets up Python 3.10
3. Installs all dependencies including PyInstaller
4. Downloads `yolov8n.pt` if not cached via Ultralytics
5. Runs PyInstaller with `--collect-data mediapipe` plus hidden imports for `computer_vision.core.*` and `computer_vision.behavior_analysis.*` (`attention_score`, `suspicious_score`, `temporal_fusion`)
6. Uploads `ProctorAI.exe` as both a build artifact and to GitHub Releases

This method ensures a clean, reproducible build every time without needing a local Windows machine or worrying about dependency conflicts.

### Method 2 — Manual PyInstaller (Local Build)

If you want to build locally on a Windows machine using [ProctorAI.spec](ProctorAI.spec):

```bash
pip install pyinstaller
pyinstaller ProctorAI.spec
```

Output will be in `dist/ProctorAI/` (or use the `--onefile` CLI command from `.github/workflows/build.yml` for a standalone `dist/ProctorAI.exe`).

> **Note:** Local builds may vary depending on your installed packages and Python version. The GitHub Actions build is always preferred for releases as it uses a clean, consistent environment.

---

## Deployment

### Backend — Render

- Platform: [render.com](https://render.com) (free tier)
- Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
- Build command: `pip install -r backend/requirements.txt`
- Live URL: `https://ai-classroom-exam-monitoring.onrender.com`
- **Note:** Free tier sleeps after inactivity — first request may take ~50 seconds. A keep-alive ping runs every 30 seconds from dashboard JS to minimize this.

### Frontend — Netlify

- Platform: [netlify.com](https://netlify.com)
- Auto-deploys from GitHub `main` branch on every push
- Publish directory: `frontend/`
- Live URL: `https://ai-classroom-exam-monitoring.netlify.app`

### Database & Auth — Supabase

- PostgreSQL database storing `monitoring_logs` and `alerts` tables
- Supabase Auth handles signup, login, email verification, password reset, and user metadata (`full_name`, `role`, `student_id`)
- **Custom Gmail SMTP** configured so emails send from `ProctorAI`

---

## Known Difficulties & Solutions

### 1. MediaPipe Files Not Found After Building EXE

**Problem:** After building with PyInstaller, running the `.exe` showed `FileNotFoundError` deep inside `mediapipe/python/solutions/face_detection.py`. MediaPipe uses internal `.tflite` model files that PyInstaller doesn't bundle automatically.

**Root Cause:** PyInstaller only bundles Python files by default. MediaPipe's binary model data files are not Python files and are skipped.

**Solution:** Added `--collect-data mediapipe` to the PyInstaller command. This tells PyInstaller to recursively include all data files from the MediaPipe package directory, including all `.tflite` model files.

---

### 2. yolov8n.pt Not Found at Runtime in EXE

**Problem:** The `.exe` crashed when trying to load the YOLO model. PyInstaller extracts bundled files into a temporary directory (`sys._MEIPASS`) at runtime, not the original working directory.

**Solution:** Added runtime path detection at the top of `main.py`:

```python
if getattr(sys, 'frozen', False):
    BASE_PATH = sys._MEIPASS
else:
    BASE_PATH = os.path.dirname(os.path.abspath(__file__))

yolo_model = YOLO(os.path.join(BASE_PATH, "yolov8n.pt"))
```

Also added `--add-data "yolov8n.pt;."` to include the file in the bundle.

---

### 3. GitHub Actions — Deprecated Action Versions

**Problem:** The first CI build failed immediately with: `This request has been automatically failed because it uses a deprecated version of actions/upload-artifact: v3`.

**Solution:** Updated all action versions in `build.yml`:

- `actions/checkout@v3` → `@v4`
- `actions/setup-python@v4` → `@v5`
- `actions/upload-artifact@v3` → `@v4`
- `softprops/action-gh-release@v1` → `@v2`

---

### 4. yolov8n.pt Safeguard in GitHub Actions CI

**Problem:** Earlier CI builds failed with `ERROR: Unable to find yolov8n.pt` when weight downloads were not guaranteed in clean runners.

**Solution:** Kept an automatic download safeguard in `.github/workflows/build.yml` before packaging alongside committing `yolov8n.pt` (~6.25 MB) for local desktop/spec builds:

```yaml
- name: Download YOLOv8 model
  run: |
    python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

Ultralytics ensures `yolov8n.pt` is present in the working directory prior to PyInstaller bundling.

---

### 5. GitHub Actions — Release Upload 403 Forbidden

**Problem:** The `Upload to Release` step failed with `403: Resource not accessible by integration`. GitHub Actions' default token didn't have permission to create releases.

**Solution:** Repository → Settings → Actions → General → Workflow permissions → changed to **"Read and write permissions"**. This allows `GITHUB_TOKEN` to create and upload to GitHub Releases.

---

### 6. GitHub Workflow File Not Triggering

**Problem:** After the first push, the workflow never appeared in the Actions tab.

**Root Cause:** The `build.yml` file was accidentally placed in `.github/` instead of `.github/workflows/`. GitHub only recognizes workflow files inside the `workflows/` subdirectory.

**Solution:**

```bash
mkdir .github\workflows
move .github\build.yml .github\workflows\build.yml
git add -f .github/
git commit -m "Fix workflow file location"
git push origin main
```

The `-f` flag was needed because `.github/` is treated as a hidden folder by Git on Windows.

---

### 7. YOLO Inference Blocking the Camera Loop

**Problem:** Running YOLO inference synchronously dropped the frame rate severely (200–400 ms blocking on CPU), making the monitoring UI laggy.

**Solution:** Isolated camera capture (`ThreadedCamera`) and YOLO inference (`AsyncPhoneDetector` in `main.py`) in daemon threads synchronized with `threading.Lock()`. The main loop submits frames (`submit_frame`) and reads the latest `320px` / `conf=0.4` detections (`get_latest`) with `>= 2%` bounding-box area filtering without blocking `ProctorPipeline`.

---

### 8. Password Reset Email Redirecting to localhost

**Problem:** Clicking the password reset link in the email redirected to `localhost:3000` — Supabase's default. Only worked on the developer's machine.

**Solution (two parts):**

Supabase Dashboard → Authentication → URL Configuration:

- **Site URL:** `https://ai-classroom-exam-monitoring.netlify.app`
- **Redirect URLs:** added base URL and `https://ai-classroom-exam-monitoring.netlify.app/**`

Updated `backend/routes/auth.py` (`forgot_password`) to pass `redirect_to` explicitly in `supabase.auth.reset_password_for_email(...)`.

---

### 9. computer_vision Module Not Found in EXE

**Problem:** `.exe` crashed with `ModuleNotFoundError: No module named 'computer_vision'`. PyInstaller didn't know about the local package.

**Solution (three parts):**

1. Bundled `("computer_vision", "computer_vision")` and `("yolov8n.pt", ".")` in `ProctorAI.spec` and `--add-data` flags in `.github/workflows/build.yml`
2. Added `--hidden-import` entries for `computer_vision.core` (`geometry`, `calibration`, `temporal_features`, `pipeline`) and `computer_vision.behavior_analysis` (`attention_score`, `suspicious_score`, `temporal_fusion`)
3. Inserted `os.path.join(BASE_PATH, "computer_vision")` into `sys.path` at runtime in `main.py`

---

### 10. MediaPipe Version Compatibility

**Problem:** Newer versions of MediaPipe (0.10.10+) removed the `mp.solutions` API that the project relies on.

**Solution:** Tested compatible `mp.solutions` runtime versions (`mediapipe==0.10.9` in the Windows CI build workflow and `mediapipe==0.10.14` in the benchmark suite).

---

### 11. Render Free Tier Cold Start Delay

**Problem:** After a period of inactivity, Render's free tier spins down the backend. The first request takes 50+ seconds, making the dashboard appear broken.

**Solution:** Added a keep-alive ping in the teacher dashboard JavaScript that calls the backend root endpoint every 30 seconds during active dashboard sessions:

```javascript
setInterval(() => {
  fetch(`${API.replace("/api", "")}/`).catch(() => {});
}, 30000);
```

---

## Author

Shahriar Alom Masud  
B.Sc. Engg. in IoT & Robotics Engineering  
University of Frontier Technology, Bangladesh  
Email: shahriar0002@std.uftb.ac.bd  
LinkedIn: https://www.linkedin.com/in/shahriar-alom-masud

---

## License

See [LICENSE](LICENSE) for full MIT License details covering ProctorAI source code. Note that optional/bundled `Ultralytics YOLOv8n` object detection is governed separately by GNU AGPL-3.0 (commercial deployment without AGPL-3.0 compliance requires an Ultralytics enterprise license or swapping to an Apache-2.0/BSD ONNX detector).

---

## Acknowledgments

- [MediaPipe](https://mediapipe.dev/) — Face mesh and landmark detection
- [Ultralytics YOLOv8](https://ultralytics.com/) — Real-time phone object detection
- [FastAPI](https://fastapi.tiangolo.com/) — Backend API framework
- [Supabase](https://supabase.com/) — Database and authentication
- [Chart.js](https://www.chartjs.org/) — Dashboard data visualization
- [Netlify](https://netlify.com/) — Frontend hosting
- [Render](https://render.com/) — Backend hosting
- [GitHub Actions](https://github.com/features/actions) — Automated EXE builds

---

If you like this project, give it a star on GitHub!
