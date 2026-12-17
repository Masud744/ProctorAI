from dataclasses import dataclass
from typing import Any
import time

import cv2
import mediapipe as mp

from computer_vision.behavior_analysis.temporal_fusion import (
    BehaviorAssessment,
    TemporalBehaviorScorer,
)
from computer_vision.core.calibration import BaselineProfile, SessionCalibrator
from computer_vision.core.geometry import (
    FrameObservation,
    extract_landmark_metrics,
)
from computer_vision.core.temporal_features import TemporalWindowExtractor


@dataclass
class FrameResult:
    observation: FrameObservation
    baseline: BaselineProfile
    features: dict[str, float]
    assessment: BehaviorAssessment
    looking_forward: bool
    eyes_closed: bool
    talking: bool
    face_boxes: list[tuple[int, int, int, int]]
    legacy_attention: int
    legacy_suspicious: int
    latency_ms: float


class ProctorPipeline:
    """Headless per-frame proctoring pipeline decoupled from GUI and networking."""

    def __init__(
        self,
        refine_landmarks: bool = True,
        window_sec: float = 10.0,
        short_sec: float = 2.0,
        min_calibration_samples: int = 30,
        model_path: str | None = None,
        static_image_mode: bool = False,
    ) -> None:
        self._face_detection = mp.solutions.face_detection.FaceDetection(
            model_selection=0, min_detection_confidence=0.5
        )
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=2,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.calibrator = SessionCalibrator(min_samples=min_calibration_samples)
        self.temporal = TemporalWindowExtractor(window_sec=window_sec, short_sec=short_sec)
        self.scorer = TemporalBehaviorScorer(model_path=model_path)

    def reset(self) -> None:
        self.calibrator.reset()
        self.temporal.reset()

    def close(self) -> None:
        self._face_detection.close()
        self._face_mesh.close()

    def process_frame(
        self,
        frame_bgr: Any,
        timestamp: float | None = None,
        phone_detected: bool = False,
        phone_boxes: list[tuple[int, int, int, int]] | None = None,
        compute_drivers: bool = True,
    ) -> FrameResult:
        t0 = time.perf_counter()
        ts = time.time() if timestamp is None else float(timestamp)
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        det_results = self._face_detection.process(rgb)
        face_boxes: list[tuple[int, int, int, int]] = []
        if det_results.detections:
            for det in det_results.detections:
                bb = det.location_data.relative_bounding_box
                face_boxes.append(
                    (int(bb.xmin * w), int(bb.ymin * h), int(bb.width * w), int(bb.height * h))
                )

        face_count = len(face_boxes)
        face_present = face_count > 0
        multiple_faces = face_count > 1

        obs = FrameObservation(
            timestamp=ts,
            face_present=face_present,
            face_count=face_count,
            multiple_faces=multiple_faces,
            phone_detected=bool(phone_detected),
            phone_boxes=list(phone_boxes) if phone_boxes else [],
        )

        if face_present:
            mesh_results = self._face_mesh.process(rgb)
            if mesh_results.multi_face_landmarks:
                lm = mesh_results.multi_face_landmarks[0].landmark
                ear, mar, pose, gaze = extract_landmark_metrics(lm, w, h)
                obs.ear = ear
                obs.mar = mar
                obs.yaw = pose.yaw
                obs.pitch = pose.pitch
                obs.roll = pose.roll
                obs.gaze_offset = gaze
                obs.landmarks_valid = True
                obs.pose_valid = pose.valid
                obs.within_envelope = pose.within_envelope
                obs.reproj_error_px = pose.reproj_error_px

        baseline = self.calibrator.update(obs)
        features = self.temporal.update(obs, baseline)
        assessment = self.scorer.score(features, include_drivers=compute_drivers)

        looking_forward = (
            obs.face_present
            and obs.pose_valid
            and obs.within_envelope
            and abs(obs.yaw - baseline.yaw_offset) <= baseline.yaw_tol
            and abs(obs.pitch - baseline.pitch_offset) <= baseline.pitch_tol
        )
        eyes_closed = obs.face_present and obs.landmarks_valid and (
            obs.ear < baseline.ear_thresh or features["perclos"] >= 0.40
        )
        talking = obs.face_present and obs.landmarks_valid and (
            features["mar_var_short"] > baseline.mar_var_thresh or features["mar_peak_ratio"] >= 0.30
        )

        legacy_att, legacy_susp = self.scorer.score_legacy_heuristic(
            looking_forward, eyes_closed, talking, obs.phone_detected, obs.face_present, obs.multiple_faces
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return FrameResult(
            observation=obs,
            baseline=baseline,
            features=features,
            assessment=assessment,
            looking_forward=looking_forward,
            eyes_closed=eyes_closed,
            talking=talking,
            face_boxes=face_boxes,
            legacy_attention=legacy_att,
            legacy_suspicious=legacy_susp,
            latency_ms=latency_ms,
        )

