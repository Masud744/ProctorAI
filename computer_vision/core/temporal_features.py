from collections import deque

import numpy as np

from computer_vision.core.calibration import BaselineProfile
from computer_vision.core.geometry import FrameObservation


FEATURE_NAMES = (
    "face_presence_ratio",
    "multi_face_ratio",
    "phone_detected_ratio",
    "perclos",
    "max_eye_closure_sec",
    "blink_rate_per_min",
    "ear_rel_mean",
    "ear_std",
    "mar_var_short",
    "mar_peak_ratio",
    "yaw_abs_mean",
    "pitch_abs_mean",
    "roll_abs_mean",
    "off_axis_ratio",
    "max_away_sec",
    "gaze_dev_mean",
)


class TemporalWindowExtractor:
    """Extracts FPS-normalized behavioral features over wall-clock sliding windows."""

    def __init__(self, window_sec: float = 10.0, short_sec: float = 2.0) -> None:
        if window_sec <= 0 or short_sec <= 0:
            raise ValueError("Window durations must be positive")
        self.window_sec = float(window_sec)
        self.short_sec = float(min(short_sec, window_sec))
        self._buf: deque[FrameObservation] = deque()

    def reset(self) -> None:
        self._buf.clear()

    def update(self, obs: FrameObservation, baseline: BaselineProfile) -> dict[str, float]:
        if not self._buf or obs.timestamp >= self._buf[-1].timestamp:
            self._buf.append(obs)
        else:
            # Keep observations chronologically ordered if timestamps arrive out of sequence
            items = list(self._buf)
            items.append(obs)
            items.sort(key=lambda x: x.timestamp)
            self._buf = deque(items)

        latest_ts = self._buf[-1].timestamp
        cutoff = latest_ts - self.window_sec
        while len(self._buf) > 1 and self._buf[0].timestamp < cutoff:
            self._buf.popleft()
        return self.compute(baseline)

    def _frame_weights(self, items: list[FrameObservation]) -> np.ndarray:
        n = len(items)
        if n == 1:
            return np.array([1.0], dtype=np.float64)
        ts = np.array([x.timestamp for x in items], dtype=np.float64)
        dts = np.diff(ts)
        pos_dts = dts[dts > 0]
        if len(pos_dts) == 0:
            return np.full(n, 1.0 / n, dtype=np.float64)

        median_dt = float(np.median(pos_dts))
        weights = np.empty(n, dtype=np.float64)
        # Zero-dt duplicate frames get a small positive floor rather than huge last-frame skew
        weights[:-1] = np.clip(dts, 1e-4, 1.0)
        weights[-1] = np.clip(median_dt, 1e-4, 1.0)
        return weights

    def _max_streak_sec(self, flags: list[bool], weights: np.ndarray) -> float:
        best = 0.0
        cur = 0.0
        for flag, dt in zip(flags, weights):
            if flag:
                cur += float(dt)
                if cur > best:
                    best = cur
            else:
                cur = 0.0
        return best

    def _blink_rate(self, items: list[FrameObservation], closed_flags: list[bool], total_sec: float) -> float:
        if total_sec < 0.5 or len(items) < 3:
            return 0.0
        blinks = 0
        closed_start: float | None = None
        for obs, is_closed in zip(items, closed_flags):
            if is_closed and closed_start is None:
                closed_start = obs.timestamp
            elif not is_closed and closed_start is not None:
                dur = obs.timestamp - closed_start
                if 0.05 <= dur <= 0.55:
                    blinks += 1
                closed_start = None
        return float(blinks * (60.0 / max(total_sec, 1.0)))

    def compute(self, baseline: BaselineProfile) -> dict[str, float]:
        if not self._buf:
            return {name: 0.0 for name in FEATURE_NAMES}

        items = list(self._buf)
        weights = self._frame_weights(items)
        total_w = float(np.sum(weights))
        if total_w <= 0:
            total_w = 1.0

        face_flags = [x.face_present for x in items]
        multi_flags = [x.multiple_faces for x in items]
        phone_flags = [x.phone_detected for x in items]

        face_presence_ratio = float(np.sum(weights[face_flags]) / total_w) if any(face_flags) else 0.0
        multi_face_ratio = float(np.sum(weights[multi_flags]) / total_w) if any(multi_flags) else 0.0
        phone_detected_ratio = float(np.sum(weights[phone_flags]) / total_w) if any(phone_flags) else 0.0

        # Only compute landmark metrics when landmarks succeeded (prevents ear=0.0 bias when mesh fails)
        valid_lm_mask = [x.face_present and x.landmarks_valid for x in items]
        away_all = [
            (not x.face_present)
            or (not x.pose_valid)
            or (not x.within_envelope)
            or (abs(x.yaw - baseline.yaw_offset) > baseline.yaw_tol)
            or (abs(x.pitch - baseline.pitch_offset) > baseline.pitch_tol)
            for x in items
        ]
        off_axis_ratio = float(np.sum(weights[away_all]) / total_w) if any(away_all) else 0.0
        max_away_sec = self._max_streak_sec(away_all, weights)

        if not any(valid_lm_mask):
            return {
                "face_presence_ratio": face_presence_ratio,
                "multi_face_ratio": multi_face_ratio,
                "phone_detected_ratio": phone_detected_ratio,
                "perclos": 0.0,
                "max_eye_closure_sec": 0.0,
                "blink_rate_per_min": 0.0,
                "ear_rel_mean": 0.0,
                "ear_std": 0.0,
                "mar_var_short": 0.0,
                "mar_peak_ratio": 0.0,
                "yaw_abs_mean": 0.0,
                "pitch_abs_mean": 0.0,
                "roll_abs_mean": 0.0,
                "off_axis_ratio": off_axis_ratio,
                "max_away_sec": max_away_sec,
                "gaze_dev_mean": 0.0,
            }

        lm_items = [(x, w) for x, w, ok in zip(items, weights, valid_lm_mask) if ok]
        lm_obs = [x for x, _ in lm_items]
        lm_w = np.array([w for _, w in lm_items], dtype=np.float64)
        lm_total_w = float(np.sum(lm_w))

        # Run closure streak and blink detection across full timeline so missing-face gaps reset streaks
        closed_all = [x.face_present and x.landmarks_valid and (x.ear < baseline.ear_thresh) for x in items]
        closed_lm = [x.ear < baseline.ear_thresh for x in lm_obs]
        perclos = float(np.sum(lm_w[closed_lm]) / lm_total_w) if any(closed_lm) else 0.0
        max_eye_closure_sec = self._max_streak_sec(closed_all, weights)
        blink_rate_per_min = self._blink_rate(items, closed_all, total_w)

        ears = np.array([x.ear for x in lm_obs], dtype=np.float64)
        ear_base = baseline.ear_baseline if baseline.ear_baseline > 1e-6 else 0.28
        ear_rel_mean = float(np.average(ears / ear_base, weights=lm_w))
        ear_std = float(np.std(ears)) if len(ears) > 1 else 0.0

        latest_ts = items[-1].timestamp
        short_cutoff = latest_ts - self.short_sec
        short_obs = [x for x in lm_obs if x.timestamp >= short_cutoff]
        if len(short_obs) >= 3:
            mars = np.array([x.mar for x in short_obs], dtype=np.float64)
            mar_var_short = float(np.var(mars))
            mar_thresh = max(0.45, baseline.mar_baseline + 0.15)
            mar_peak_ratio = float(np.mean(mars > mar_thresh))
        else:
            mar_var_short = 0.0
            mar_peak_ratio = 0.0

        yaws = np.array([abs(x.yaw - baseline.yaw_offset) for x in lm_obs], dtype=np.float64)
        pitches = np.array([abs(x.pitch - baseline.pitch_offset) for x in lm_obs], dtype=np.float64)
        rolls = np.array([abs(x.roll - baseline.roll_offset) for x in lm_obs], dtype=np.float64)
        gazes = np.array([abs(x.gaze_offset - baseline.gaze_offset) for x in lm_obs], dtype=np.float64)

        return {
            "face_presence_ratio": face_presence_ratio,
            "multi_face_ratio": multi_face_ratio,
            "phone_detected_ratio": phone_detected_ratio,
            "perclos": perclos,
            "max_eye_closure_sec": max_eye_closure_sec,
            "blink_rate_per_min": blink_rate_per_min,
            "ear_rel_mean": ear_rel_mean,
            "ear_std": ear_std,
            "mar_var_short": mar_var_short,
            "mar_peak_ratio": mar_peak_ratio,
            "yaw_abs_mean": float(np.average(yaws, weights=lm_w)),
            "pitch_abs_mean": float(np.average(pitches, weights=lm_w)),
            "roll_abs_mean": float(np.average(rolls, weights=lm_w)),
            "off_axis_ratio": off_axis_ratio,
            "max_away_sec": max_away_sec,
            "gaze_dev_mean": float(np.average(gazes, weights=lm_w)),
        }
