from computer_vision.core.calibration import SessionCalibrator
from computer_vision.core.geometry import FrameObservation


def _obs(ts: float, ear: float = 0.28, mar: float = 0.22, yaw: float = 0.0, pitch: float = 0.0,
         face_present: bool = True, multiple_faces: bool = False, pose_valid: bool = True,
         within_envelope: bool = True) -> FrameObservation:
    return FrameObservation(
        timestamp=ts,
        face_present=face_present,
        face_count=2 if multiple_faces else (1 if face_present else 0),
        multiple_faces=multiple_faces,
        ear=ear,
        mar=mar,
        yaw=yaw,
        pitch=pitch,
        roll=0.0,
        gaze_offset=0.0,
        pose_valid=pose_valid,
        within_envelope=within_envelope,
    )


def test_calibrator_adapts_to_narrow_vs_wide_eyes_and_resists_blinks():
    narrow = SessionCalibrator(min_samples=30)
    wide = SessionCalibrator(min_samples=30)

    for i in range(30):
        # Inject 3 blink outliers during calibration; median+MAD should ignore them
        n_ear = 0.12 if i in (5, 15, 25) else 0.22
        w_ear = 0.12 if i in (5, 15, 25) else 0.35
        narrow.update(_obs(i * 0.1, ear=n_ear))
        wide.update(_obs(i * 0.1, ear=w_ear))

    assert narrow.profile.calibrated
    assert wide.profile.calibrated
    assert abs(narrow.profile.ear_baseline - 0.22) < 0.01
    assert abs(wide.profile.ear_baseline - 0.35) < 0.01
    assert narrow.profile.ear_thresh < wide.profile.ear_thresh
    assert 0.14 <= narrow.profile.ear_thresh <= 0.18
    assert 0.22 <= wide.profile.ear_thresh <= 0.27


def test_calibrator_learns_head_pose_offset_and_skips_invalid_frames():
    cal = SessionCalibrator(min_samples=20)
    # Feed invalid frames (multiple faces / extreme turn) first: should NOT pollute baseline
    for i in range(10):
        cal.update(_obs(i * 0.1, yaw=45.0, multiple_faces=True))
    assert not cal.profile.calibrated

    for i in range(20):
        cal.update(_obs(1.0 + i * 0.1, yaw=12.0, pitch=-7.5))

    assert cal.profile.calibrated
    assert cal.profile.samples_used == 20
    assert abs(cal.profile.yaw_offset - 12.0) < 0.1
    assert abs(cal.profile.pitch_offset - (-7.5)) < 0.1


def test_calibrator_warmup_timeout_zero_samples_and_reset():
    cal = SessionCalibrator(min_samples=30, max_warmup_sec=2.0)
    for i in range(12):
        cal.update(_obs(i * 0.2, ear=0.30, yaw=4.0))
    assert cal.profile.calibrated
    assert cal.profile.samples_used == 11

    cal.reset()
    assert not cal.profile.calibrated
    assert cal.profile.samples_used == 0
    assert cal.profile.yaw_offset == 0.0

    # Timeout elapsed with zero valid neutral samples stays uncalibrated
    cal_empty = SessionCalibrator(min_samples=30, max_warmup_sec=2.0)
    for i in range(15):
        cal_empty.update(_obs(i * 0.2, face_present=False, pose_valid=False))
    assert not cal_empty.profile.calibrated
    assert cal_empty.profile.samples_used == 0


def test_calibrator_blocks_off_axis_poisoning_and_caps_offset():
    cal_poison = SessionCalibrator(min_samples=15)
    for i in range(20):
        cal_poison.update(_obs(i * 0.1, yaw=24.0, pitch=-18.0))
    assert not cal_poison.profile.calibrated
    assert cal_poison.profile.samples_used == 0

    cal_cap = SessionCalibrator(min_samples=10)
    for i in range(10):
        cal_cap.update(_obs(i * 0.1, yaw=17.0, pitch=-14.5))
    assert cal_cap.profile.calibrated
    assert cal_cap.profile.yaw_offset == 12.0
    assert cal_cap.profile.pitch_offset == -12.0

