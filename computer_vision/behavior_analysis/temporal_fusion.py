from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from computer_vision.behavior_analysis.attention_score import AttentionScorer
from computer_vision.behavior_analysis.suspicious_score import SuspiciousScorer
from computer_vision.core.temporal_features import FEATURE_NAMES


_DEFAULT_WEIGHTS: dict[str, tuple[float, float]] = {
    "face_presence_ratio": (1.0, -2.20),
    "multi_face_ratio": (0.0, 3.60),
    "phone_detected_ratio": (0.0, 4.20),
    "perclos": (0.08, 1.80),
    "max_eye_closure_sec": (0.35, 0.70),
    "blink_rate_per_min": (18.0, 0.01),
    "ear_rel_mean": (1.0, -0.40),
    "ear_std": (0.02, 0.20),
    "mar_var_short": (0.001, 18.0),
    "mar_peak_ratio": (0.05, 1.40),
    "yaw_abs_mean": (6.0, 0.04),
    "pitch_abs_mean": (6.0, 0.04),
    "roll_abs_mean": (4.0, 0.02),
    "off_axis_ratio": (0.05, 2.40),
    "max_away_sec": (0.5, 0.35),
    "gaze_dev_mean": (0.05, 1.20),
}
_DEFAULT_BIAS = -2.10


@dataclass(frozen=True)
class BehaviorAssessment:
    attention_score: int
    suspicious_score: int
    risk_probability: float
    top_risk_drivers: list[tuple[str, float]]
    mode: str
    ml_probability: float | None = None


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -30.0, 30.0))
    return float(1.0 / (1.0 + np.exp(-x)))


class TemporalBehaviorScorer:
    """Computes calibrated attention/suspicious scores and SHAP/log-odds attributions."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self._att_baseline = AttentionScorer()
        self._susp_baseline = SuspiciousScorer()
        self._model: Any = None
        self._feature_order: tuple[str, ...] = FEATURE_NAMES
        self._shap_explainer: Any = None
        self._background: np.ndarray | None = None
        self.mode = "calibrated_logistic_prior"

        if model_path is not None and Path(model_path).exists():
            self.load_model(model_path)

    def load_model(self, model_path: str | Path) -> None:
        import joblib

        bundle = joblib.load(model_path)
        self._shap_explainer = None
        self._background = None
        if isinstance(bundle, dict) and "model" in bundle:
            self._model = bundle["model"]
            self._feature_order = tuple(bundle.get("feature_names", FEATURE_NAMES))
            self._shap_explainer = bundle.get("explainer")
            if bundle.get("background") is not None:
                self._background = np.asarray(bundle["background"], dtype=np.float64)
        else:
            self._model = bundle
            self._feature_order = FEATURE_NAMES
        self.mode = "trained_ml_fusion"

    def _vectorize(self, features: dict[str, float]) -> np.ndarray:
        return np.array([[float(features.get(k, 0.0)) for k in self._feature_order]], dtype=np.float64)

    def _prior_contributions(self, features: dict[str, float]) -> tuple[float, list[tuple[str, float]]]:
        logit = _DEFAULT_BIAS
        contribs: list[tuple[str, float]] = []
        for name, (center, weight) in _DEFAULT_WEIGHTS.items():
            val = float(features.get(name, 0.0))
            c = weight * (val - center)
            logit += c
            contribs.append((name, float(c)))
        prob = _sigmoid(logit)
        contribs.sort(key=lambda kv: kv[1], reverse=True)
        return prob, contribs

    def _build_explainer(self, est: Any, x_trans: np.ndarray):
        import shap

        is_tree = (
            hasattr(est, "estimators_")
            or hasattr(est, "_predictors")
            or hasattr(est, "tree_")
            or "LGBM" in type(est).__name__
            or "XGB" in type(est).__name__
        )
        if is_tree:
            return shap.TreeExplainer(est)
        if hasattr(est, "coef_"):
            bg = self._background if self._background is not None else np.zeros_like(x_trans)
            return shap.LinearExplainer(est, bg)
        return None

    def _explain_with_model(self, vec: np.ndarray) -> list[tuple[str, float]]:
        try:
            est = self._model
            x_trans = vec
            if self._shap_explainer is None and hasattr(est, "named_steps"):
                steps = list(est.named_steps.values())
                for step in steps[:-1]:
                    x_trans = step.transform(x_trans)
                est = steps[-1]

            if self._shap_explainer is None:
                self._shap_explainer = self._build_explainer(est, x_trans)
            elif hasattr(self._model, "named_steps") and self._shap_explainer is not None:
                # Recompute x_trans when explainer belongs to unwrapped final estimator
                if not hasattr(self._shap_explainer, "model") or self._shap_explainer.model is not self._model:
                    steps = list(self._model.named_steps.values())
                    for step in steps[:-1]:
                        x_trans = step.transform(x_trans)

            if self._shap_explainer is not None:
                vals = self._shap_explainer.shap_values(x_trans)
                if isinstance(vals, list):
                    arr = np.asarray(vals[-1])[0]
                elif getattr(vals, "ndim", 1) == 3:
                    arr = np.asarray(vals)[0, :, -1]
                else:
                    arr = np.asarray(vals)[0]
                if len(arr) == len(self._feature_order):
                    pairs = [(name, float(v)) for name, v in zip(self._feature_order, arr)]
                    pairs.sort(key=lambda kv: kv[1], reverse=True)
                    return pairs
        except Exception:
            pass

        _, fallback = self._prior_contributions(
            {k: float(v) for k, v in zip(self._feature_order, vec[0])}
        )
        return fallback

    def _integrity_guardrails(self, features: dict[str, float]) -> dict[str, float]:
        """Compute explicit noisy-OR violation hazards for integrity cues absent in DAiSEE."""
        r_phone = float(np.clip(features.get("phone_detected_ratio", 0.0), 0.0, 1.0))
        r_multi = float(np.clip(features.get("multi_face_ratio", 0.0), 0.0, 1.0))
        absence = 1.0 - float(np.clip(features.get("face_presence_ratio", 1.0), 0.0, 1.0))
        off_axis = float(np.clip(features.get("off_axis_ratio", 0.0), 0.0, 1.0))
        max_away = max(0.0, float(features.get("max_away_sec", 0.0)))
        perclos = float(np.clip(features.get("perclos", 0.0), 0.0, 1.0))
        max_eye = max(0.0, float(features.get("max_eye_closure_sec", 0.0)))
        mar_var = max(0.0, float(features.get("mar_var_short", 0.0)))
        mar_peak = float(np.clip(features.get("mar_peak_ratio", 0.0), 0.0, 1.0))

        hazards: dict[str, float] = {}

        if r_phone >= 0.05:
            hazards["phone_detected_ratio"] = min(0.95, 0.55 + 0.40 * r_phone)
        elif r_phone > 0.0:
            hazards["phone_detected_ratio"] = 0.45 * (r_phone / 0.05)

        if r_multi >= 0.10:
            hazards["multi_face_ratio"] = min(0.92, 0.52 + 0.40 * r_multi)
        elif r_multi > 0.0:
            hazards["multi_face_ratio"] = 0.40 * (r_multi / 0.10)

        if absence >= 0.40:
            hazards["face_presence_ratio"] = min(0.90, 0.52 + 0.38 * ((absence - 0.40) / 0.60))
        elif absence > 0.25:
            hazards["face_presence_ratio"] = 0.25 * ((absence - 0.25) / 0.15)

        # Apply sustained off-axis guardrail only when the face is mostly visible; full absence is attributed above.
        if absence < 0.60 and off_axis >= 0.55 and max_away >= 3.0:
            away_strength = min(1.0, (off_axis - 0.45) / 0.55)
            streak_gate = min(1.0, max_away / 6.0)
            hazards["off_axis_ratio"] = min(0.75, 0.50 + 0.25 * away_strength * streak_gate)

        if perclos >= 0.50 or max_eye >= 3.0:
            eye_strength = min(1.0, max((perclos - 0.50) * 2.0, (max_eye - 3.0) / 5.0, 0.0))
            hazards["perclos"] = min(0.72, 0.50 + 0.22 * eye_strength)

        if mar_var >= 0.006 and mar_peak >= 0.20:
            talk_strength = min(1.0, (mar_var - 0.006) / 0.015)
            hazards["mar_var_short"] = min(0.62, 0.45 + 0.17 * talk_strength)

        return hazards

    def score(
        self,
        features: dict[str, float],
        include_drivers: bool = True,
    ) -> BehaviorAssessment:
        if self._model is not None:
            vec = self._vectorize(features)
            if hasattr(self._model, "predict_proba"):
                p_ml = float(self._model.predict_proba(vec)[0, -1])
            else:
                p_ml = float(np.clip(self._model.predict(vec)[0], 0.0, 1.0))
            drivers = self._explain_with_model(vec) if include_drivers else []
        else:
            p_ml, drivers = self._prior_contributions(features)

        hazards = self._integrity_guardrails(features)
        survival = 1.0 - float(np.clip(p_ml, 0.0, 1.0))
        for p_k in hazards.values():
            survival *= (1.0 - float(np.clip(p_k, 0.0, 0.999)))
        prob = float(np.clip(1.0 - survival, 0.0, 1.0))

        if include_drivers:
            merged: dict[str, float] = {k: float(v) for k, v in drivers if v > 0}
            for k, p_k in hazards.items():
                if p_k > 0.0:
                    delta = -math.log(max(1e-6, 1.0 - float(p_k)))
                    merged[k] = merged.get(k, 0.0) + delta
            positive_drivers = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:3]
        else:
            positive_drivers = []

        suspicious_score = int(np.clip(round(prob * 100.0), 0, 100))
        attention_score = int(np.clip(100 - suspicious_score, 0, 100))
        return BehaviorAssessment(
            attention_score=attention_score,
            suspicious_score=suspicious_score,
            risk_probability=prob,
            top_risk_drivers=positive_drivers,
            mode=self.mode,
            ml_probability=p_ml,
        )

    def score_legacy_heuristic(
        self,
        looking_forward: bool,
        eyes_closed: bool,
        talking: bool,
        phone_detected: bool,
        face_present: bool,
        multiple_faces: bool,
    ) -> tuple[int, int]:
        att = self._att_baseline.calculate(
            looking_forward, eyes_closed, talking, phone_detected, face_present, multiple_faces
        )
        susp = self._susp_baseline.calculate(
            looking_forward, eyes_closed, talking, phone_detected, face_present, multiple_faces
        )
        return att, susp
