import numpy as np

from computer_vision.core.calibration import BaselineProfile
from computer_vision.core.geometry import FrameObservation
from computer_vision.core.temporal_features import FEATURE_NAMES, TemporalWindowExtractor


def _simulate_stream(fps: int, baseline: BaselineProfile) -> dict[str, float]:
    extractor = TemporalWindowExtractor(window_sec=10.0, short_sec=2.0)
    total_frames = fps * 10
    feats = {}
    for i in range(total_frames):
        t = i / float(fps)
        # 0-3s: eyes closed, 3-6s: looking away (yaw=30), 8-10s: talking (oscillating MAR)
        ear = 0.14 if t < 3.0 else 0.30
        yaw = 30.0 if 3.0 <= t < 6.0 else 2.0
        mar = 0.22 + (0.25 if (t >= 8.0 and (i % max(1, fps // 5) == 0)) else 0.0)
        obs = FrameObservation(
            timestamp=t,
            face_present=True,
            face_count=1,
            multiple_faces=False,
            ear=ear,
            mar=mar,
            yaw=yaw,
            pitch=0.0,
            roll=0.0,
            landmarks_valid=True,
            pose_valid=True,
            within_envelope=True,
            phone_detected=(6.0 <= t < 7.0),
        )
        feats = extractor.update(obs, baseline)
    return feats


def test_temporal_features_are_fps_invariant():
    baseline = BaselineProfile(calibrated=True, ear_baseline=0.30, ear_thresh=0.21)
    f15 = _simulate_stream(15, baseline)
    f60 = _simulate_stream(60, baseline)

    assert tuple(f15.keys()) == FEATURE_NAMES
    assert abs(f15["perclos"] - 0.30) < 0.03
    assert abs(f60["perclos"] - 0.30) < 0.03
    assert abs(f15["perclos"] - f60["perclos"]) < 0.02

    assert abs(f15["off_axis_ratio"] - 0.30) < 0.03
    assert abs(f60["off_axis_ratio"] - 0.30) < 0.03
    assert abs(f15["max_eye_closure_sec"] - f60["max_eye_closure_sec"]) < 0.15
    assert abs(f15["max_away_sec"] - f60["max_away_sec"]) < 0.15
    assert abs(f15["phone_detected_ratio"] - 0.10) < 0.02
    assert abs(f60["phone_detected_ratio"] - 0.10) < 0.02
    assert f15["mar_var_short"] > 0.002 and f60["mar_var_short"] > 0.002


def test_blink_rate_vs_prolonged_closure():
    baseline = BaselineProfile(calibrated=True, ear_baseline=0.30, ear_thresh=0.21)
    extractor = TemporalWindowExtractor(window_sec=10.0)
    fps = 30
    feats = {}
    for i in range(10 * fps):
        t = i / float(fps)
        # 2 short 0.15s blinks at t=2.0 and t=6.0
        is_blink = (2.0 <= t < 2.15) or (6.0 <= t < 6.15)
        obs = FrameObservation(
            timestamp=t,
            face_present=True,
            face_count=1,
            multiple_faces=False,
            ear=0.14 if is_blink else 0.30,
            mar=0.22,
            landmarks_valid=True,
            pose_valid=True,
            within_envelope=True,
        )
        feats = extractor.update(obs, baseline)

    assert feats["perclos"] < 0.05
    assert feats["max_eye_closure_sec"] < 0.25
    assert 10.0 <= feats["blink_rate_per_min"] <= 14.0


def test_temporal_edge_cases_empty_no_face_timestamps_and_invalid_mesh():
    baseline = BaselineProfile(calibrated=True, ear_baseline=0.30, ear_thresh=0.21)

    empty = TemporalWindowExtractor()
    assert empty.compute(baseline) == {k: 0.0 for k in FEATURE_NAMES}

    no_face = TemporalWindowExtractor(window_sec=5.0)
    for i in range(10):
        feats = no_face.update(FrameObservation(i * 0.2, False, 0, False), baseline)
    assert feats["face_presence_ratio"] == 0.0
    assert feats["off_axis_ratio"] == 1.0
    assert feats["perclos"] == 0.0
    assert feats["ear_rel_mean"] == 0.0

    # face_present=True with landmarks_valid=False must not inject ear=0.0 into PERCLOS
    invalid_mesh = TemporalWindowExtractor(window_sec=5.0)
    for i in range(10):
        feats = invalid_mesh.update(
            FrameObservation(
                timestamp=i * 0.2,
                face_present=True,
                face_count=1,
                multiple_faces=False,
                ear=0.0,
                mar=0.0,
                landmarks_valid=False,
                pose_valid=False,
                within_envelope=False,
            ),
            baseline,
        )
    assert feats["face_presence_ratio"] == 1.0
    assert feats["perclos"] == 0.0
    assert feats["max_eye_closure_sec"] == 0.0
    assert feats["ear_rel_mean"] == 0.0

    # Out-of-order and duplicate timestamps remain finite and bounded
    ooo = TemporalWindowExtractor(window_sec=5.0)
    for ts in [0.0, 0.4, 0.2, 0.2, 0.6, 0.5]:
        feats = ooo.update(
            FrameObservation(ts, True, 1, False, ear=0.30, mar=0.22, landmarks_valid=True, pose_valid=True, within_envelope=True),
            baseline,
        )
    assert all(np.isfinite(v) for v in feats.values())
    assert 0.0 <= feats["perclos"] <= 1.0
    assert abs(feats["ear_rel_mean"] - 1.0) < 0.05

    # Missing-face gap resets prolonged eye-closure streak instead of merging segments
    gap_ext = TemporalWindowExtractor(window_sec=10.0)
    dt = 0.1
    for i in range(30):
        t = i * dt
        present = not (1.0 <= t < 1.5)
        feats = gap_ext.update(
            FrameObservation(
                timestamp=t,
                face_present=present,
                face_count=1 if present else 0,
                multiple_faces=False,
                ear=0.12 if present else 0.0,
                mar=0.20,
                landmarks_valid=present,
                pose_valid=present,
                within_envelope=present,
            ),
            baseline,
        )
    assert feats["max_eye_closure_sec"] < 1.65

