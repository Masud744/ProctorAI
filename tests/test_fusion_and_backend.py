import time
from types import SimpleNamespace

import joblib
import numpy as np
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import main as app_main
from backend import auth_deps
from backend.auth_deps import derive_pseudonym_id
from backend.main import app
from backend.routes import auth as auth_route
from backend.routes import logs as logs_route
from computer_vision.behavior_analysis.temporal_fusion import TemporalBehaviorScorer
from computer_vision.core.pipeline import ProctorPipeline
from computer_vision.core.temporal_features import FEATURE_NAMES


def test_temporal_scorer_prior_and_trained_shap(tmp_path):
    scorer = TemporalBehaviorScorer()
    calm = {k: 0.0 for k in FEATURE_NAMES}
    calm["face_presence_ratio"] = 1.0
    calm["ear_rel_mean"] = 1.0
    calm_res = scorer.score(calm)
    assert calm_res.attention_score >= 80
    assert calm_res.suspicious_score <= 20

    risky = dict(calm)
    risky["phone_detected_ratio"] = 1.0
    risky["off_axis_ratio"] = 0.8
    risky["max_away_sec"] = 5.0
    risky_res = scorer.score(risky)
    assert risky_res.suspicious_score >= 70
    assert risky_res.attention_score <= 30
    assert risky_res.top_risk_drivers[0][0] == "phone_detected_ratio"

    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(60, len(FEATURE_NAMES)))
    y = (X[:, 2] + X[:, 13] > 0).astype(int)
    clf = LogisticRegression().fit(X, y)
    model_file = tmp_path / "model.joblib"
    joblib.dump({"model": clf, "feature_names": FEATURE_NAMES}, model_file)

    loaded = TemporalBehaviorScorer(model_path=model_file)
    assert loaded.mode == "trained_ml_fusion"
    out = loaded.score(risky)
    assert 0 <= out.suspicious_score <= 100
    assert out.attention_score + out.suspicious_score == 100


def test_shipped_model_flags_integrity_scenarios():
    scorer = TemporalBehaviorScorer("computer_vision/behavior_analysis/temporal_fusion_model.joblib")
    assert scorer.mode == "trained_ml_fusion"

    base = {k: 0.0 for k in FEATURE_NAMES}
    base.update({
        "face_presence_ratio": 1.0,
        "ear_rel_mean": 1.0,
        "ear_std": 0.02,
        "yaw_abs_mean": 4.0,
        "pitch_abs_mean": 4.0,
        "roll_abs_mean": 2.0,
        "gaze_dev_mean": 0.03,
    })

    focused = scorer.score(base)
    assert focused.suspicious_score <= 15
    assert focused.attention_score >= 85

    phone = scorer.score({**base, "phone_detected_ratio": 1.0})
    assert phone.suspicious_score >= 85
    assert phone.top_risk_drivers[0][0] == "phone_detected_ratio"

    multi = scorer.score({**base, "multi_face_ratio": 1.0})
    assert multi.suspicious_score >= 80
    assert multi.top_risk_drivers[0][0] == "multi_face_ratio"

    absent = scorer.score({
        **{k: 0.0 for k in FEATURE_NAMES},
        "face_presence_ratio": 0.0,
        "off_axis_ratio": 1.0,
        "max_away_sec": 10.0,
    })
    assert absent.suspicious_score >= 80
    assert absent.top_risk_drivers[0][0] == "face_presence_ratio"

    away = scorer.score({
        **base,
        "off_axis_ratio": 1.0,
        "max_away_sec": 10.0,
        "yaw_abs_mean": 35.0,
        "pitch_abs_mean": 20.0,
    })
    assert away.suspicious_score >= 65
    assert away.top_risk_drivers[0][0] == "off_axis_ratio"

    drowsy = scorer.score({**base, "perclos": 0.85, "max_eye_closure_sec": 6.0})
    assert drowsy.suspicious_score >= 65
    assert drowsy.top_risk_drivers[0][0] == "perclos"

    talking = scorer.score({**base, "mar_var_short": 0.015, "mar_peak_ratio": 0.6})
    assert talking.suspicious_score >= 50
    assert talking.top_risk_drivers[0][0] == "mar_var_short"


def test_headless_pipeline_handles_blank_frame_safely():
    pipeline = ProctorPipeline(refine_landmarks=True, static_image_mode=True)
    try:
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        res = pipeline.process_frame(blank, timestamp=1.0, phone_detected=False)
        assert not res.observation.face_present
        assert not res.looking_forward
        assert res.latency_ms > 0.0
    finally:
        pipeline.close()


def _install_fake_supabase(monkeypatch, initial_logs=None, initial_alerts=None):
    stored_logs = list(initial_logs or [])
    stored_alerts = list(initial_alerts or [])
    signup_calls = []

    tokens = {
        "student-token": SimpleNamespace(
            user=SimpleNamespace(
                id="uid-student-1",
                email="s1@example.com",
                app_metadata={},
                user_metadata={"role": "student", "full_name": "Real Student Name"},
            )
        ),
        "teacher-token": SimpleNamespace(
            user=SimpleNamespace(
                id="uid-teacher-1",
                email="teacher@example.com",
                app_metadata={"role": "teacher"},
                user_metadata={"role": "teacher", "full_name": "Teacher Account"},
            )
        ),
    }

    class FakeAuth:
        def get_user(self, jwt=None):
            if jwt not in tokens:
                raise ValueError("Invalid token")
            return tokens[jwt]

        def sign_up(self, payload):
            signup_calls.append(payload)
            return SimpleNamespace(user={"id": "new-uid", **payload["options"]["data"]})

    class FakeExec:
        def __init__(self, data):
            self.data = data

    class FakeQuery:
        def __init__(self, table_name):
            self.table_name = table_name
            self._filter_sid = None
            self._inserted = None

        def select(self, *_args):
            return self

        def eq(self, col, val):
            if col == "student_id":
                self._filter_sid = val
            return self

        def order(self, *_args, **_kwargs):
            return self

        def range(self, *_args):
            return self

        def limit(self, *_args):
            return self

        def insert(self, payload):
            self._inserted = payload
            if self.table_name == "monitoring_logs":
                stored_logs.append(payload)
            else:
                stored_alerts.append(payload)
            return self

        def execute(self):
            if self._inserted is not None:
                return FakeExec([self._inserted])
            if self.table_name == "alerts":
                return FakeExec(list(stored_alerts))
            if self._filter_sid:
                return FakeExec([r for r in stored_logs if r.get("student_id") == self._filter_sid])
            return FakeExec(list(stored_logs))

    class FakeSupabase:
        def __init__(self):
            self.auth = FakeAuth()

        def table(self, name):
            return FakeQuery(name)

    fake = FakeSupabase()
    monkeypatch.setattr(auth_deps, "supabase", fake)
    monkeypatch.setattr(logs_route, "supabase", fake)
    monkeypatch.setattr(auth_route, "supabase", fake)
    return stored_logs, stored_alerts, signup_calls


def test_backend_auth_rbac_pseudonym_and_signup_role_lock(monkeypatch):
    stored_logs, stored_alerts, signup_calls = _install_fake_supabase(monkeypatch)
    client = TestClient(app)
    s1_pseudo = derive_pseudonym_id("uid-student-1")
    other_pseudo = derive_pseudonym_id("uid-student-2")

    # 1. Signup ignores privilege-escalation attempt and forces student role
    signup_resp = client.post(
        "/api/auth/signup",
        json={
            "email": "attacker@example.com",
            "password": "secret123",
            "full_name": "Mallory",
            "role": "teacher",
            "student_id": "STU-999",
        },
    )
    assert signup_resp.status_code == 200
    assert signup_calls[0]["options"]["data"]["role"] == "student"

    # 2. Unauthenticated requests are rejected with 401
    log_body = {
        "student_id": "raw-email-ignored@example.com",
        "student_name": "Raw Name Ignored",
        "attention_score": 25,
        "suspicious_score": 75,
        "phone_detected": True,
        "talking": False,
        "eyes_closed": False,
        "looking_forward": False,
        "face_count": 1,
        "multiple_faces": False,
        "face_present": True,
        "calibration_ready": True,
        "risk_drivers": ["phone_detected_ratio", "off_axis_ratio"],
        "fps": 29.5,
        "head_yaw": 24.1,
    }
    assert client.post("/api/log", json=log_body).status_code == 401
    assert client.get("/api/logs").status_code == 401
    assert client.get("/api/logs/me").status_code == 401
    assert client.get("/api/students").status_code == 401
    assert client.get("/api/alerts").status_code == 401

    # 3. Student can post telemetry, and server strips raw PII in favor of JWT pseudonym
    student_headers = {"Authorization": "Bearer student-token"}
    post_resp = client.post("/api/log", json=log_body, headers=student_headers)
    assert post_resp.status_code == 200
    assert len(stored_logs) == 1
    assert len(stored_alerts) == 1
    assert set(stored_logs[0].keys()) == set(logs_route.CORE_LOG_FIELDS)
    assert stored_logs[0]["student_id"] == s1_pseudo
    assert stored_logs[0]["student_name"] is None
    assert "raw-email-ignored" not in stored_alerts[0]["description"]
    assert "Raw Name Ignored" not in stored_alerts[0]["description"]
    assert s1_pseudo in stored_alerts[0]["description"]
    assert "phone_detected_ratio" in stored_alerts[0]["description"]

    # 4. Student can read only own logs and cannot access teacher endpoints or peers
    me_resp = client.get("/api/logs/me", headers=student_headers)
    assert me_resp.status_code == 200
    assert len(me_resp.json()["logs"]) == 1
    assert client.get(f"/api/logs/{s1_pseudo}", headers=student_headers).status_code == 200
    assert client.get(f"/api/logs/{other_pseudo}", headers=student_headers).status_code == 403
    assert client.get("/api/logs", headers=student_headers).status_code == 403
    assert client.get("/api/students", headers=student_headers).status_code == 403
    assert client.get("/api/alerts", headers=student_headers).status_code == 403

    # 5. Teacher token accesses aggregate logs, student list (pseudonymized), and alerts
    teacher_headers = {"Authorization": "Bearer teacher-token"}
    assert len(client.get("/api/logs", headers=teacher_headers).json()["logs"]) == 1
    assert len(client.get("/api/alerts", headers=teacher_headers).json()["alerts"]) == 1
    students = client.get("/api/students", headers=teacher_headers).json()["students"]
    assert students == [{"id": s1_pseudo, "name": s1_pseudo}]


def test_client_telemetry_payload_contains_no_pii():
    pipeline = ProctorPipeline(refine_landmarks=True, static_image_mode=True)
    try:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        res = pipeline.process_frame(blank, timestamp=1.0, phone_detected=False)
        subject_id = app_main.anonymize_subject_id("uid-student-1")
        payload = app_main.build_telemetry_payload(subject_id, res, fps=30.0)
        assert payload["student_id"].startswith("stu_")
        assert len(payload["student_id"]) == 16
        assert "student_name" not in payload
        assert "@" not in payload["student_id"]
        import hashlib
        assert payload["student_id"] != f"stu_{hashlib.sha256(b'uid-student-1').hexdigest()[:12]}"
    finally:
        pipeline.close()


def test_shap_histgb_pipeline_and_load_model_reset(tmp_path):
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(120, len(FEATURE_NAMES)))
    y = ((X[:, 2] + 0.8 * X[:, 13] - 0.5 * X[:, 0]) > 0.0).astype(int)

    hgb = HistGradientBoostingClassifier(max_depth=3, max_iter=20, random_state=7).fit(X, y)
    hgb_path = tmp_path / "hgb.joblib"
    joblib.dump({"model": hgb, "feature_names": FEATURE_NAMES}, hgb_path)

    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())]).fit(X, y)
    pipe_bg = pipe.named_steps["scaler"].transform(X[:30])
    pipe_path = tmp_path / "pipe.joblib"
    joblib.dump({"model": pipe, "feature_names": FEATURE_NAMES, "background": pipe_bg}, pipe_path)

    risky = {k: 0.0 for k in FEATURE_NAMES}
    risky["phone_detected_ratio"] = 1.0
    risky["off_axis_ratio"] = 0.9

    scorer = TemporalBehaviorScorer(model_path=hgb_path)
    out_hgb = scorer.score(risky)
    assert scorer._shap_explainer is not None
    assert len(out_hgb.top_risk_drivers) > 0

    scorer.load_model(pipe_path)
    assert scorer._shap_explainer is None
    out_pipe_1 = scorer.score(risky)
    out_pipe_2 = scorer.score(risky)
    assert scorer._shap_explainer is not None
    assert len(out_pipe_1.top_risk_drivers) > 0
    assert out_pipe_1.top_risk_drivers == out_pipe_2.top_risk_drivers


def test_async_phone_detector_missing_weights_dirty_flag_and_stop(tmp_path, monkeypatch):
    missing = app_main.AsyncPhoneDetector(str(tmp_path / "does_not_exist.pt"))
    assert not missing.available
    assert missing.get_latest() == (False, [])
    missing.submit_frame(np.zeros((100, 100, 3), dtype=np.uint8))
    missing.stop()

    dummy_pt = tmp_path / "dummy.pt"
    dummy_pt.write_bytes(b"pt")
    infer_calls = []

    class FakeYOLO:
        names = {67: "cell phone"}

        def __init__(self, _path):
            pass

        def __call__(self, frame, **_kwargs):
            infer_calls.append(frame.shape)
            return []

    monkeypatch.setattr(app_main, "YOLO", FakeYOLO)
    detector = app_main.AsyncPhoneDetector(str(dummy_pt))
    try:
        assert detector.available
        detector.submit_frame(np.zeros((120, 160, 3), dtype=np.uint8))
        time.sleep(0.25)
        assert len(infer_calls) == 1
    finally:
        detector.stop()
    assert detector._thread is None or not detector._thread.is_alive()
