import time

import joblib
import numpy as np
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import main as app_main
from backend.main import app
from backend.models import MonitoringLog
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

    # Train a quick LogisticRegression bundle and test loading + SHAP drivers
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


def test_backend_payload_stripping_and_alert_enrichment(monkeypatch):
    inserted_tables = []

    class FakeExec:
        def __init__(self, data):
            self.data = data

    class FakeTable:
        def __init__(self, name):
            self.name = name

        def insert(self, payload):
            inserted_tables.append((self.name, payload))
            self._payload = payload
            return self

        def execute(self):
            return FakeExec([self._payload])

    class FakeSupabase:
        def table(self, name):
            return FakeTable(name)

    monkeypatch.setattr(logs_route, "supabase", FakeSupabase())

    client = TestClient(app)
    resp = client.post(
        "/api/log",
        json={
            "student_id": "s1@example.com",
            "student_name": "Test Student",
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
        },
    )
    assert resp.status_code == 200
    assert len(inserted_tables) == 2

    tbl_log, log_payload = inserted_tables[0]
    assert tbl_log == "monitoring_logs"
    assert set(log_payload.keys()) == set(logs_route.CORE_LOG_FIELDS)

    tbl_alert, alert_payload = inserted_tables[1]
    assert tbl_alert == "alerts"
    assert "Test Student" in alert_payload["description"]
    assert "phone_detected_ratio" in alert_payload["description"]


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


def test_backend_legacy_minimal_post_and_get_endpoints(monkeypatch):
    stored_logs = [
        {"student_id": "s1@example.com", "student_name": "Alice", "attention_score": 85, "suspicious_score": 15},
        {"student_id": "s2@example.com", "student_name": "Bob", "attention_score": 40, "suspicious_score": 60},
    ]
    stored_alerts = [{"alert_type": "high_suspicious", "suspicious_score": 60, "description": "Bob: Talking"}]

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
        def table(self, name):
            return FakeQuery(name)

    monkeypatch.setattr(logs_route, "supabase", FakeSupabase())
    client = TestClient(app)

    minimal_resp = client.post(
        "/api/log",
        json={
            "student_id": "s3@example.com",
            "student_name": "Cara",
            "attention_score": 90,
            "suspicious_score": 10,
            "phone_detected": False,
            "talking": False,
            "eyes_closed": False,
            "looking_forward": True,
            "face_count": 1,
            "multiple_faces": False,
            "face_present": True,
        },
    )
    assert minimal_resp.status_code == 200
    assert client.get("/api/logs").json()["logs"]
    s1_logs = client.get("/api/logs/s1@example.com").json()["logs"]
    assert len(s1_logs) == 1 and s1_logs[0]["student_name"] == "Alice"
    assert len(client.get("/api/alerts").json()["alerts"]) == 1
    students = client.get("/api/students").json()["students"]
    assert {s["id"] for s in students} == {"s1@example.com", "s2@example.com", "s3@example.com"}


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

