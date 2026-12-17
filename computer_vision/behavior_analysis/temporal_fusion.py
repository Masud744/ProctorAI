from dataclasses import dataclass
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

    def score(
        self,
        features: dict[str, float],
        include_drivers: bool = True,
    ) -> BehaviorAssessment:
        if self._model is not None:
            vec = self._vectorize(features)
            if hasattr(self._model, "predict_proba"):
                prob = float(self._model.predict_proba(vec)[0, -1])
            else:
                prob = float(np.clip(self._model.predict(vec)[0], 0.0, 1.0))
            drivers = self._explain_with_model(vec) if include_drivers else []
        else:
            prob, drivers = self._prior_contributions(features)

        suspicious_score = int(np.clip(round(prob * 100.0), 0, 100))
        attention_score = int(np.clip(100 - suspicious_score, 0, 100))
        positive_drivers = [(k, v) for k, v in drivers if v > 0][:3]
        return BehaviorAssessment(
            attention_score=attention_score,
            suspicious_score=suspicious_score,
            risk_probability=prob,
            top_risk_drivers=positive_drivers,
            mode=self.mode,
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
