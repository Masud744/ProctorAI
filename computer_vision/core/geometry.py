from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np


LEFT_EYE_IDS = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_IDS = (362, 385, 387, 263, 373, 380)
MOUTH_IDS = (61, 81, 13, 311, 308, 402, 14, 178)

# Nose tip, chin, right eye outer, left eye outer, right mouth, left mouth
HEAD_POSE_IDS = (1, 152, 33, 263, 61, 291)
LEGACY_HEAD_POSE_IDS = (33, 263, 1, 61, 291, 199)

# Canonical 3D facial model in mm (+X right, +Y down, +Z forward from camera)
CANONICAL_FACE_3D = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 63.6, 12.5],
        [-43.3, -32.7, 26.0],
        [43.3, -32.7, 26.0],
        [-28.9, 28.9, 24.1],
        [28.9, 28.9, 24.1],
    ],
    dtype=np.float64,
)

# MediaPipe FaceMesh degradation bounds reported in NLML-HPE (Ghafourian & Sukno, 2025)
MAX_RELIABLE_YAW_DEG = 50.0
MAX_RELIABLE_PITCH_DEG = 40.0
MAX_RELIABLE_ROLL_DEG = 30.0
MAX_REPROJ_ERROR_PX = 25.0


@dataclass(frozen=True)
class HeadPoseResult:
    pitch: float
    yaw: float
    roll: float
    valid: bool
    reproj_error_px: float
    within_envelope: bool


@dataclass
class FrameObservation:
    timestamp: float
    face_present: bool
    face_count: int
    multiple_faces: bool
    ear: float = 0.0
    mar: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    gaze_offset: float = 0.0
    landmarks_valid: bool = False
    pose_valid: bool = False
    within_envelope: bool = False
    reproj_error_px: float = 0.0
    phone_detected: bool = False
    phone_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)


def compute_ear(eye_points: np.ndarray) -> float:
    if len(eye_points) < 6 or not np.isfinite(eye_points).all():
        return 0.0
    a = np.linalg.norm(eye_points[1] - eye_points[5])
    b = np.linalg.norm(eye_points[2] - eye_points[4])
    c = np.linalg.norm(eye_points[0] - eye_points[3])
    if c <= 1e-6:
        return 0.0
    return float((a + b) / (2.0 * c))


def compute_mar(mouth_points: np.ndarray) -> float:
    if len(mouth_points) < 8 or not np.isfinite(mouth_points).all():
        return 0.0
    a = np.linalg.norm(mouth_points[1] - mouth_points[7])
    b = np.linalg.norm(mouth_points[2] - mouth_points[6])
    c = np.linalg.norm(mouth_points[3] - mouth_points[5])
    d = np.linalg.norm(mouth_points[0] - mouth_points[4])
    if d <= 1e-6:
        return 0.0
    return float((a + b + c) / (2.0 * d))


def _camera_matrix(img_w: int, img_h: int) -> np.ndarray:
    focal = float(img_w)
    return np.array(
        [
            [focal, 0.0, img_w / 2.0],
            [0.0, focal, img_h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def within_mediapipe_envelope(yaw: float, pitch: float, roll: float) -> bool:
    return (
        abs(yaw) <= MAX_RELIABLE_YAW_DEG
        and abs(pitch) <= MAX_RELIABLE_PITCH_DEG
        and abs(roll) <= MAX_RELIABLE_ROLL_DEG
    )


def estimate_head_pose(landmarks: Sequence, img_w: int, img_h: int) -> HeadPoseResult:
    """Estimate head Euler angles (pitch, yaw, roll in degrees) using canonical 3D solvePnP."""
    if img_w <= 0 or img_h <= 0 or len(landmarks) <= max(HEAD_POSE_IDS):
        return HeadPoseResult(0.0, 0.0, 0.0, False, float("inf"), False)

    pts_2d = np.array(
        [[landmarks[idx].x * img_w, landmarks[idx].y * img_h] for idx in HEAD_POSE_IDS],
        dtype=np.float64,
    )
    return estimate_head_pose_from_2d(pts_2d, img_w, img_h)


def estimate_head_pose_from_2d(pts_2d: np.ndarray, img_w: int, img_h: int) -> HeadPoseResult:
    invalid = HeadPoseResult(0.0, 0.0, 0.0, False, float("inf"), False)
    if pts_2d.shape != (6, 2) or img_w <= 0 or img_h <= 0:
        return invalid
    if not np.isfinite(pts_2d).all():
        return invalid
    if float(np.var(pts_2d, axis=0).sum()) < 1e-2:
        return invalid

    cam = _camera_matrix(img_w, img_h)
    dist = np.zeros((4, 1), dtype=np.float64)

    try:
        ok, rvec, tvec = cv2.solvePnP(
            CANONICAL_FACE_3D, pts_2d, cam, dist, flags=cv2.SOLVEPNP_SQPNP
        )
        if not ok or float(tvec[2, 0]) <= 0.0:
            ok, rvec, tvec = cv2.solvePnP(
                CANONICAL_FACE_3D, pts_2d, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE
            )
    except cv2.error:
        return invalid

    if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all() or float(tvec[2, 0]) <= 0.0:
        return invalid

    rmat, _ = cv2.Rodrigues(rvec)
    proj = np.hstack((rmat, tvec))
    _, _, _, _, _, _, angles = cv2.decomposeProjectionMatrix(proj)
    pitch, yaw, roll = (float(a) for a in angles.flatten())

    reproj, _ = cv2.projectPoints(CANONICAL_FACE_3D, rvec, tvec, cam, dist)
    err_px = float(np.mean(np.linalg.norm(pts_2d - reproj.reshape(-1, 2), axis=1)))
    max_err = max(MAX_REPROJ_ERROR_PX, 0.04 * max(img_w, img_h))
    if not np.isfinite(err_px) or err_px > max_err:
        return HeadPoseResult(pitch, yaw, roll, False, err_px, False)

    in_bounds = within_mediapipe_envelope(yaw, pitch, roll)
    return HeadPoseResult(pitch, yaw, roll, True, err_px, in_bounds)


def legacy_head_pose_angles(landmarks: Sequence, img_w: int, img_h: int) -> tuple[float, float, bool]:
    """Original pixel-mixed solvePnP preserved strictly for ablation comparison."""
    if img_w <= 0 or img_h <= 0 or len(landmarks) <= max(LEGACY_HEAD_POSE_IDS):
        return 0.0, 0.0, True

    face_2d, face_3d = [], []
    for idx in LEGACY_HEAD_POSE_IDS:
        lm = landmarks[idx]
        x, y = int(lm.x * img_w), int(lm.y * img_h)
        face_2d.append([x, y])
        face_3d.append([x, y, lm.z])

    face_2d_arr = np.array(face_2d, dtype=np.float64)
    face_3d_arr = np.array(face_3d, dtype=np.float64)
    if not np.isfinite(face_2d_arr).all() or not np.isfinite(face_3d_arr).all():
        return 0.0, 0.0, True
    if float(np.var(face_2d_arr, axis=0).sum()) < 1e-2:
        return 0.0, 0.0, True

    cam = _camera_matrix(img_w, img_h)
    dist = np.zeros((4, 1), dtype=np.float64)
    try:
        ok, rot_vec, _ = cv2.solvePnP(face_3d_arr, face_2d_arr, cam, dist)
        if not ok:
            return 0.0, 0.0, True
        rmat, _ = cv2.Rodrigues(rot_vec)
        angles, *_ = cv2.RQDecomp3x3(rmat)
    except cv2.error:
        return 0.0, 0.0, True

    pitch = float(angles[0] * 360.0)
    yaw = float(angles[1] * 360.0)
    looking_forward = (-15.0 <= yaw <= 15.0) and (-15.0 <= pitch <= 15.0)
    return pitch, yaw, looking_forward


def compute_iris_gaze_offset(landmarks: Sequence, img_w: int, img_h: int) -> float:
    """Signed horizontal iris offset in [-0.5, +0.5], 0 when centered. Requires refined landmarks."""
    if len(landmarks) < 478 or img_w <= 0 or img_h <= 0:
        return 0.0

    offsets = []
    for outer_id, inner_id, iris_id in ((33, 133, 468), (362, 263, 473)):
        x_out = landmarks[outer_id].x * img_w
        x_in = landmarks[inner_id].x * img_w
        iris_x = landmarks[iris_id].x * img_w
        if not (np.isfinite(x_out) and np.isfinite(x_in) and np.isfinite(iris_x)):
            continue
        width = abs(x_in - x_out)
        if width <= 1e-3:
            continue
        eye_mid = 0.5 * (x_out + x_in)
        offsets.append(np.clip((iris_x - eye_mid) / width, -0.5, 0.5))

    if not offsets:
        return 0.0
    return float(np.mean(offsets))


def extract_landmark_metrics(
    landmarks: Sequence, img_w: int, img_h: int
) -> tuple[float, float, HeadPoseResult, float]:
    left_pts = np.array(
        [[landmarks[i].x * img_w, landmarks[i].y * img_h] for i in LEFT_EYE_IDS],
        dtype=np.float64,
    )
    right_pts = np.array(
        [[landmarks[i].x * img_w, landmarks[i].y * img_h] for i in RIGHT_EYE_IDS],
        dtype=np.float64,
    )
    mouth_pts = np.array(
        [[landmarks[i].x * img_w, landmarks[i].y * img_h] for i in MOUTH_IDS],
        dtype=np.float64,
    )
    ear = 0.5 * (compute_ear(left_pts) + compute_ear(right_pts))
    mar = compute_mar(mouth_pts)
    pose = estimate_head_pose(landmarks, img_w, img_h)
    gaze = compute_iris_gaze_offset(landmarks, img_w, img_h)
    return ear, mar, pose, gaze
