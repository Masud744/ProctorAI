from dataclasses import dataclass

import numpy as np

from computer_vision.core.geometry import FrameObservation


DEFAULT_EAR_THRESH = 0.20
DEFAULT_YAW_TOL_DEG = 18.0
DEFAULT_PITCH_TOL_DEG = 15.0
DEFAULT_MAR_VAR_THRESH = 0.002


@dataclass(frozen=True)
class BaselineProfile:
    calibrated: bool = False
    ear_baseline: float = 0.28
    ear_thresh: float = DEFAULT_EAR_THRESH
    mar_baseline: float = 0.25
    mar_var_thresh: float = DEFAULT_MAR_VAR_THRESH
    yaw_offset: float = 0.0
    pitch_offset: float = 0.0
    roll_offset: float = 0.0
    gaze_offset: float = 0.0
    yaw_tol: float = DEFAULT_YAW_TOL_DEG
    pitch_tol: float = DEFAULT_PITCH_TOL_DEG
    samples_used: int = 0


def _robust_mad(values: np.ndarray, floor: float) -> float:
    med = float(np.median(values))
    mad = float(1.4826 * np.median(np.abs(values - med)))
    return max(mad, floor)


class SessionCalibrator:
    """Calibrates per-student resting EAR, MAR, and head-pose offsets from session start."""

    def __init__(
        self,
        min_samples: int = 30,
        max_warmup_sec: float = 8.0,
        ear_ratio: float = 0.72,
        ear_bounds: tuple[float, float] = (0.14, 0.28),
        yaw_tol: float = DEFAULT_YAW_TOL_DEG,
        pitch_tol: float = DEFAULT_PITCH_TOL_DEG,
    ) -> None:
        self.min_samples = min_samples
        self.max_warmup_sec = max_warmup_sec
        self.ear_ratio = ear_ratio
        self.ear_bounds = ear_bounds
        self.yaw_tol = yaw_tol
        self.pitch_tol = pitch_tol
        self.reset()

    def reset(self) -> None:
        self._start_ts: float | None = None
        self._ears: list[float] = []
        self._mars: list[float] = []
        self._yaws: list[float] = []
        self._pitches: list[float] = []
        self._rolls: list[float] = []
        self._gazes: list[float] = []
        self.profile = BaselineProfile(yaw_tol=self.yaw_tol, pitch_tol=self.pitch_tol)

    def update(self, obs: FrameObservation) -> BaselineProfile:
        if self.profile.calibrated:
            return self.profile

        if self._start_ts is None:
            self._start_ts = obs.timestamp

        valid_neutral = (
            obs.face_present
            and not obs.multiple_faces
            and obs.pose_valid
            and obs.within_envelope
            and obs.ear > 0.10
            and abs(obs.yaw) <= 18.0
            and abs(obs.pitch) <= 15.0
        )
        if valid_neutral:
            self._ears.append(obs.ear)
            self._mars.append(obs.mar)
            self._yaws.append(obs.yaw)
            self._pitches.append(obs.pitch)
            self._rolls.append(obs.roll)
            self._gazes.append(obs.gaze_offset)

        elapsed = obs.timestamp - self._start_ts
        enough_samples = len(self._ears) >= self.min_samples
        min_timeout_samples = min(self.min_samples, max(10, self.min_samples // 3))
        timed_out_with_minimum = elapsed >= self.max_warmup_sec and len(self._ears) >= min_timeout_samples
        if enough_samples or timed_out_with_minimum:
            self._finalize()

        return self.profile

    def _finalize(self) -> None:
        ears = np.asarray(self._ears, dtype=np.float64)
        mars = np.asarray(self._mars, dtype=np.float64)
        yaws = np.asarray(self._yaws, dtype=np.float64)
        pitches = np.asarray(self._pitches, dtype=np.float64)
        rolls = np.asarray(self._rolls, dtype=np.float64)
        gazes = np.asarray(self._gazes, dtype=np.float64)

        ear_base = float(np.median(ears))
        ear_mad = _robust_mad(ears, floor=0.012)
        # Take the tighter between relative drop and MAD-based lower bound, clipped safely
        raw_thresh = min(ear_base * self.ear_ratio, ear_base - 2.5 * ear_mad)
        ear_thresh = float(np.clip(raw_thresh, self.ear_bounds[0], self.ear_bounds[1]))

        mar_base = float(np.median(mars))
        mar_mad = _robust_mad(mars, floor=0.015)
        mar_var_thresh = float(max(DEFAULT_MAR_VAR_THRESH, (2.5 * mar_mad) ** 2))

        self.profile = BaselineProfile(
            calibrated=True,
            ear_baseline=ear_base,
            ear_thresh=ear_thresh,
            mar_baseline=mar_base,
            mar_var_thresh=mar_var_thresh,
            yaw_offset=float(np.clip(np.median(yaws), -12.0, 12.0)),
            pitch_offset=float(np.clip(np.median(pitches), -12.0, 12.0)),
            roll_offset=float(np.clip(np.median(rolls), -12.0, 12.0)),
            gaze_offset=float(np.median(gazes)),
            yaw_tol=self.yaw_tol,
            pitch_tol=self.pitch_tol,
            samples_used=len(ears),
        )

