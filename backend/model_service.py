"""Model loading, inference, and metadata service for CredSight."""

from __future__ import annotations

import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.config import (
    ALL_FEATURES,
    CATEGORICAL_COLS,
    MODEL_PATH,
    NUMERIC_COLS,
    THRESHOLD_PATH,
)


class CreditRiskModelService:
    """Wraps the preserved CalibratedClassifierCV XGBoost artifact and threshold."""

    def __init__(self) -> None:
        self.model: Any = None
        self.threshold: float = 0.5
        self.feature_names_out: list[str] = []
        self.num_folds: int = 0
        self.calibration_params: list[dict[str, float]] = []
        self.base_xgb_params: dict[str, Any] = {}
        self.loaded: bool = False

    def load(self) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="pickle")
            self.model = joblib.load(MODEL_PATH)
            self.threshold = float(joblib.load(THRESHOLD_PATH))

        ccs = self.model.calibrated_classifiers_
        self.num_folds = len(ccs)
        self.feature_names_out = list(
            ccs[0].estimator.named_steps["preprocessor"].get_feature_names_out()
        )
        self.calibration_params = []
        for idx, cc in enumerate(ccs):
            cal = cc.calibrators[0]
            self.calibration_params.append(
                {
                    "fold": idx + 1,
                    "a": float(getattr(cal, "a_", 0.0)),
                    "b": float(getattr(cal, "b_", 0.0)),
                }
            )

        xgb_est = ccs[0].estimator.named_steps["classifier"]
        raw_params = xgb_est.get_params()
        keep_keys = [
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "min_child_weight",
            "gamma",
            "scale_pos_weight",
            "random_state",
        ]
        self.base_xgb_params = {}
        for k in keep_keys:
            v = raw_params.get(k)
            if isinstance(v, (np.floating, np.integer)):
                v = v.item()
            self.base_xgb_params[k] = round(v, 4) if isinstance(v, float) else v

        self.loaded = True

    def clear(self) -> None:
        self.model = None
        self.loaded = False

    def _ensure_loaded(self) -> None:
        if not self.loaded or self.model is None:
            raise RuntimeError("Model artifact is not loaded.")

    def to_dataframe(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(records)[ALL_FEATURES]

    def predict_probabilities(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (calibrated_probs, uncalibrated_mean_xgb_probs) for rows in df."""
        self._ensure_loaded()
        cal_probs = self.model.predict_proba(df)[:, 1].astype(float)

        raw_fold_probs = []
        for cc in self.model.calibrated_classifiers_:
            Xt = cc.estimator.named_steps["preprocessor"].transform(df)
            p_raw = cc.estimator.named_steps["classifier"].predict_proba(Xt)[:, 1]
            raw_fold_probs.append(p_raw)
        uncal_probs = np.mean(raw_fold_probs, axis=0).astype(float)
        return cal_probs, uncal_probs

    def predict_single(self, data: dict[str, Any]) -> dict[str, Any]:
        self._ensure_loaded()
        df = self.to_dataframe([data])
        cal_p, uncal_p = self.predict_probabilities(df)
        prob = float(cal_p[0])
        raw_prob = float(uncal_p[0])
        pred = int(prob >= self.threshold)
        return {
            "default_probability": prob,
            "uncalibrated_probability": raw_prob,
            "default_prediction": pred,
            "threshold": self.threshold,
            "classification": "High Risk" if pred == 1 else "Low Risk",
            "margin_above_threshold": prob - self.threshold,
        }

    def get_fold_pipelines(self) -> list[Any]:
        self._ensure_loaded()
        return [cc.estimator for cc in self.model.calibrated_classifiers_]

    def get_model_info(self) -> dict[str, Any]:
        self._ensure_loaded()
        return {
            "model_name": "Calibrated XGBoost Classifier",
            "artifact_file": MODEL_PATH.name,
            "threshold_file": THRESHOLD_PATH.name,
            "wrapper_class": "sklearn.calibration.CalibratedClassifierCV",
            "calibration_method": str(getattr(self.model, "method", "sigmoid")),
            "cv_folds": self.num_folds,
            "ensemble_mode": str(getattr(self.model, "ensemble", "auto")),
            "threshold": self.threshold,
            "threshold_selection_note": (
                "Notebook threshold (0.6960) was selected by maximizing F1 score on the held-out test set "
                "(X_test/y_test) rather than a separate validation split or nested CV."
            ),
            "base_estimator": "XGBClassifier (binary:logistic)",
            "base_xgb_params": self.base_xgb_params,
            "calibration_params": self.calibration_params,
            "input_features": len(ALL_FEATURES),
            "numeric_features": NUMERIC_COLS,
            "categorical_features": CATEGORICAL_COLS,
            "transformed_features": len(self.feature_names_out),
            "shap_method": "Exact 5-fold TreeSHAP (XGBoost pred_contribs=True)",
            "shap_unit": "log-odds (pre-calibration XGBoost ensemble margin)",
            "disclaimer": (
                "Credit risk analytics model trained on the public credit_risk_dataset.csv snapshot "
                "using a 5-fold sigmoid-calibrated XGBoost ensemble."
            ),
        }


model_service = CreditRiskModelService()
