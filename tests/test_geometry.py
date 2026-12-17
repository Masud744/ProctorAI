from types import SimpleNamespace

import cv2
import numpy as np

from computer_vision.core.geometry import (
    CANONICAL_FACE_3D,
    HEAD_POSE_IDS,
    LEGACY_HEAD_POSE_IDS,
    compute_ear,
    compute_iris_gaze_offset,
    compute_mar,
    estimate_head_pose_from_2d,
    legacy_head_pose_angles,
    within_mediapipe_envelope,
)


def _euler_to_rmat(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([pitch_deg, yaw_deg, roll_deg])
    rx_m = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    ry_m = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    rz_m = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return rz_m @ ry_m @ rx_m


def _project_pose(pitch_deg: float, yaw_deg: float, roll_deg: float, tx: float = 0.0, w: int = 640, h: int = 480) -> np.ndarray:
    rmat = _euler_to_rmat(pitch_deg, yaw_deg, roll_deg)
    rvec, _ = cv2.Rodrigues(rmat)
    tvec = np.array([[tx], [0.0], [500.0]], dtype=np.float64)
    cam = np.array([[float(w), 0, w / 2.0], [0, float(w), h / 2.0], [0, 0, 1.0]], dtype=np.float64)
    pts_2d, _ = cv2.projectPoints(CANONICAL_FACE_3D, rvec, tvec, cam, np.zeros((4, 1)))
    return pts_2d.reshape(-1, 2)


def test_canonical_solvepnp_recovers_euler_angles():
    cases = [
        (0.0, 0.0, 0.0, True),
        (20.0, 0.0, 0.0, True),
        (-15.0, 0.0, 0.0, True),
        (0.0, 25.0, 0.0, True),
        (0.0, -30.0, 0.0, True),
        (12.0, -18.0, 8.0, True),
        (45.0, 55.0, 10.0, False),
    ]
    for pitch, yaw, roll, expected_env in cases:
        pts_2d = _project_pose(pitch, yaw, roll)
        res = estimate_head_pose_from_2d(pts_2d, 640, 480)
        assert res.valid
        assert abs(res.pitch - pitch) < 0.5
        assert abs(res.yaw - yaw) < 0.5
        assert abs(res.roll - roll) < 0.5
        assert res.reproj_error_px < 0.05
        assert res.within_envelope is expected_env


def test_canonical_solvepnp_is_translation_invariant():
    pts_left = _project_pose(0.0, 0.0, 0.0, tx=-120.0)
    pts_right = _project_pose(0.0, 0.0, 0.0, tx=120.0)
    res_left = estimate_head_pose_from_2d(pts_left, 640, 480)
    res_right = estimate_head_pose_from_2d(pts_right, 640, 480)
    assert abs(res_left.yaw) < 0.5
    assert abs(res_right.yaw) < 0.5


def test_legacy_solvepnp_accepts_empty_safely_and_handles_landmarks():
    lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(468)]
    pts = _project_pose(5.0, 22.0, 0.0)
    for idx, (x, y) in zip(HEAD_POSE_IDS, pts):
        lms[idx] = SimpleNamespace(x=float(x / 640.0), y=float(y / 480.0), z=0.0)
    # Populate 199 near chin 152 for legacy IDs
    lms[199] = lms[152]
    pitch, yaw, _ = legacy_head_pose_angles(lms, 640, 480)
    assert isinstance(pitch, float) and isinstance(yaw, float)
    assert len(LEGACY_HEAD_POSE_IDS) == 6


def test_ear_mar_and_degenerate_guards():
    open_eye = np.array([[0, 0], [1, 1], [2, 1], [4, 0], [2, -1], [1, -1]], dtype=np.float64)
    closed_eye = np.array([[0, 0], [1, 0.1], [2, 0.1], [4, 0], [2, -0.1], [1, -0.1]], dtype=np.float64)
    assert compute_ear(open_eye) == 0.5
    assert compute_ear(closed_eye) < 0.10
    assert compute_ear(np.zeros((6, 2))) == 0.0

    mouth_closed = np.array([[0, 0], [1, 0.1], [2, 0.1], [3, 0.1], [4, 0], [3, -0.1], [2, -0.1], [1, -0.1]], dtype=np.float64)
    mouth_open = np.array([[0, 0], [1, 1.0], [2, 1.0], [3, 1.0], [4, 0], [3, -1.0], [2, -1.0], [1, -1.0]], dtype=np.float64)
    assert compute_mar(mouth_closed) < 0.10
    assert compute_mar(mouth_open) > 0.70
    assert compute_mar(np.zeros((8, 2))) == 0.0


def test_iris_gaze_offset_and_fallback():
    base_lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(468)]
    assert compute_iris_gaze_offset(base_lms, 640, 480) == 0.0

    refined = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    refined[33] = SimpleNamespace(x=0.30, y=0.40, z=0.0)
    refined[133] = SimpleNamespace(x=0.40, y=0.40, z=0.0)
    refined[468] = SimpleNamespace(x=0.35, y=0.40, z=0.0)
    refined[362] = SimpleNamespace(x=0.60, y=0.40, z=0.0)
    refined[263] = SimpleNamespace(x=0.70, y=0.40, z=0.0)
    refined[473] = SimpleNamespace(x=0.65, y=0.40, z=0.0)
    assert abs(compute_iris_gaze_offset(refined, 640, 480)) < 1e-6

    # Shift both irises right by 25% of eye width
    refined[468] = SimpleNamespace(x=0.375, y=0.40, z=0.0)
    refined[473] = SimpleNamespace(x=0.675, y=0.40, z=0.0)
    assert abs(compute_iris_gaze_offset(refined, 640, 480) - 0.25) < 1e-6
    assert within_mediapipe_envelope(50.0, 40.0, 30.0)
    assert not within_mediapipe_envelope(51.0, 0.0, 0.0)


def test_degenerate_pose_inputs_and_empty_legacy():
    nan_pts = np.full((6, 2), np.nan, dtype=np.float64)
    assert not estimate_head_pose_from_2d(nan_pts, 640, 480).valid

    zeros_pts = np.zeros((6, 2), dtype=np.float64)
    assert not estimate_head_pose_from_2d(zeros_pts, 640, 480).valid

    collinear_pts = np.column_stack([np.linspace(100.0, 300.0, 6), np.full(6, 200.0)])
    assert not estimate_head_pose_from_2d(collinear_pts, 640, 480).valid

    assert legacy_head_pose_angles([], 640, 480) == (0.0, 0.0, True)

