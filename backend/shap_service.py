"""Exact 5-fold TreeSHAP explainability service (plus optional calibrated probability SHAP)."""

from __future__ import annotations

import json
from typing import Any, Literal

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from backend.config import (
    ALL_FEATURES,
    ARTIFACTS_DIR,
    CATEGORICAL_COLS,
    CATEGORY_DISPLAY_LABELS,
    FEATURE_META,
)
from backend.model_service import CreditRiskModelService


def _format_feature_value(feature: str, value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Missing"
    if feature in ("person_income", "loan_amnt"):
        return f"${float(value):,.0f}"
    if feature == "loan_int_rate":
        return f"{float(value):.2f}%"
    if feature == "loan_percent_income":
        return f"{float(value) * 100:.1f}%"
    if feature in ("person_age", "cb_person_cred_hist_length"):
        return f"{int(round(float(value)))} yrs"
    if feature == "person_emp_length":
        v = float(value)
        return f"{int(v)} yrs" if v.is_integer() else f"{v:.1f} yrs"
    if feature in CATEGORY_DISPLAY_LABELS:
        return CATEGORY_DISPLAY_LABELS[feature].get(str(value), str(value))
    return str(value)


def _parse_encoded_feature_name(encoded_name: str) -> tuple[str, str | None]:
    """Map sklearn ColumnTransformer output name -> (original_feature, category_value|None)."""
    if encoded_name.startswith("num__"):
        return encoded_name[5:], None
    if encoded_name.startswith("cat__"):
        rest = encoded_name[5:]
        for col in CATEGORICAL_COLS:
            prefix = f"{col}_"
            if rest.startswith(prefix):
                return col, rest[len(prefix) :]
        return rest, None
    return encoded_name, None


def _encoded_display_label(encoded_name: str) -> tuple[str, str]:
    orig, cat_val = _parse_encoded_feature_name(encoded_name)
    base_label = FEATURE_META.get(orig, {}).get("label", orig)
    if cat_val is not None:
        cat_label = CATEGORY_DISPLAY_LABELS.get(orig, {}).get(cat_val, cat_val)
        return f"{base_label} = {cat_label}", cat_val
    return base_label, ""


def compute_ensemble_treeshap(
    model_service: CreditRiskModelService, df: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Compute exact TreeSHAP values averaged across all 5 fold XGBoost base estimators
    inside CalibratedClassifierCV.

    Returns:
        shap_matrix: shape (n_rows, n_transformed_features) in log-odds units
        base_values: shape (n_rows,) average expected margin across folds
        pred_margins: shape (n_rows,) average predicted margin across folds
        feature_names: list of transformed feature names
    """
    pipelines = model_service.get_fold_pipelines()
    feature_names = model_service.feature_names_out
    fold_contribs: list[np.ndarray] = []
    fold_margins: list[np.ndarray] = []

    for pipe in pipelines:
        Xt = pipe.named_steps["preprocessor"].transform(df)
        booster = pipe.named_steps["classifier"].get_booster()
        dm = xgb.DMatrix(Xt)
        contribs = booster.predict(dm, pred_contribs=True)
        margins = booster.predict(dm, output_margin=True)
        fold_contribs.append(contribs)
        fold_margins.append(margins)

    avg_contribs = np.mean(fold_contribs, axis=0)
    avg_margins = np.mean(fold_margins, axis=0)
    return avg_contribs[:, :-1], avg_contribs[:, -1], avg_margins, feature_names


def _build_deterministic_narrative(
    contributions: list[dict[str, Any]],
    base_value: float,
    predicted_value: float,
    calibrated_probability: float,
    threshold: float,
) -> str:
    positives = [c for c in contributions if c["shap_value"] > 0.01][:3]
    negatives = [c for c in contributions if c["shap_value"] < -0.01][:3]
    status = "at or above" if calibrated_probability >= threshold else "below"
    direction = "above" if predicted_value >= base_value else "below"

    parts = [
        f"Calibrated default probability is {calibrated_probability * 100:.1f}%, which is {status} "
        f"the {threshold * 100:.1f}% classification threshold.",
        f"In the underlying 5-fold XGBoost ensemble, the predicted pre-calibration margin is "
        f"{predicted_value:+.3f} log-odds ({abs(predicted_value - base_value):.3f} log-odds {direction} "
        f"the baseline of {base_value:+.3f}).",
    ]
    if positives:
        pos_txt = ", ".join(
            f"{c['label']} ({c['display_value']}: {c['shap_value']:+.3f})" for c in positives
        )
        parts.append(f"Strongest upward associations (higher margin): {pos_txt}.")
    if negatives:
        neg_txt = ", ".join(
            f"{c['label']} ({c['display_value']}: {c['shap_value']:+.3f})" for c in negatives
        )
        parts.append(f"Strongest downward associations (lower margin): {neg_txt}.")
    parts.append(
        "These values describe model associations inside the underlying XGBoost ensemble, not causal effects "
        "or percentage-point changes in calibrated probability."
    )
    return " ".join(parts)


class ShapExplainService:
    """Computes local TreeSHAP explanations and optional model-agnostic calibrated SHAP."""

    def __init__(self) -> None:
        self._background_df: pd.DataFrame | None = None

    def _get_background_df(self) -> pd.DataFrame:
        if self._background_df is None:
            bg_path = ARTIFACTS_DIR / "background_sample.json"
            if bg_path.exists():
                records = json.loads(bg_path.read_text(encoding="utf-8"))
                self._background_df = pd.DataFrame(records)[ALL_FEATURES]
            else:
                raise FileNotFoundError(
                    "Background sample artifact not found. Run backend/precompute.py first."
                )
        return self._background_df

    def compute_probability_space_shap(
        self, model_service: CreditRiskModelService, input_data: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Model-agnostic SHAP (PermutationExplainer) directly explaining the FULL
        CalibratedClassifierCV.predict_proba[:, 1] output on a compact background sample.
        Units are calibrated probability (0..1, displayed as percentage points).
        """
        bg_df = self._get_background_df()
        row_df = pd.DataFrame([input_data])[ALL_FEATURES]
        cols = ALL_FEATURES


        from backend.config import CATEGORY_VALUES

        cat_maps = {col: {v: i for i, v in enumerate(vals)} for col, vals in CATEGORY_VALUES.items()}
        cat_inv = {col: {i: v for i, v in enumerate(vals)} for col, vals in CATEGORY_VALUES.items()}

        def _encode(df_in: pd.DataFrame) -> np.ndarray:
            arr = np.zeros((len(df_in), len(cols)), dtype=float)
            for j, col in enumerate(cols):
                if col in cat_maps:
                    arr[:, j] = df_in[col].map(cat_maps[col]).fillna(0).to_numpy(dtype=float)
                else:
                    arr[:, j] = pd.to_numeric(df_in[col], errors="coerce").to_numpy(dtype=float)
            return arr

        def f(x_arr: np.ndarray) -> np.ndarray:
            data_dict: dict[str, Any] = {}
            for j, col in enumerate(cols):
                col_vals = x_arr[:, j]
                if col in cat_inv:
                    mapping = cat_inv[col]
                    data_dict[col] = [mapping.get(int(round(v)), mapping[0]) for v in col_vals]
                else:
                    data_dict[col] = col_vals.astype(float)
            return model_service.model.predict_proba(pd.DataFrame(data_dict)[cols])[:, 1]

        bg_enc = _encode(bg_df)
        row_enc = _encode(row_df)

        masker = shap.maskers.Independent(data=bg_enc)
        explainer = shap.PermutationExplainer(f, masker, seed=42)
        exp = explainer(row_enc, max_evals=220, silent=True)
        vals = np.asarray(exp.values[0], dtype=float)
        base = float(np.asarray(exp.base_values[0]))
        pred = float(model_service.model.predict_proba(row_df)[0, 1])

        items = []
        for idx, feat in enumerate(cols):
            sv = float(vals[idx])
            items.append(
                {
                    "feature": feat,
                    "label": FEATURE_META[feat]["label"],
                    "display_value": _format_feature_value(feat, input_data[feat]),
                    "shap_value": sv,
                    "shap_pp": sv * 100.0,
                    "direction": "increase" if sv > 1e-5 else ("decrease" if sv < -1e-5 else "neutral"),
                }
            )
        items.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return {
            "method": "SHAP PermutationExplainer (model-agnostic)",
            "explained_target": "Full CalibratedClassifierCV.predict_proba[:, 1]",
            "unit": "probability",
            "unit_label": "Calibrated probability (percentage points)",
            "background_rows": int(len(bg_df)),
            "base_probability": base,
            "predicted_probability": pred,
            "sum_contributions": float(np.sum(vals)),
            "contributions": items,
            "note": (
                f"Estimated directly on the full sigmoid-calibrated ensemble using a {len(bg_df)}-row "
                "stratified training background sample. Approximate (Monte Carlo permutation), whereas "
                "TreeSHAP log-odds values are exact."
            ),
        }

    def explain_single(
        self,
        model_service: CreditRiskModelService,
        input_data: dict[str, Any],
        mode: Literal["grouped", "encoded"] = "grouped",
        include_probability_shap: bool = False,
    ) -> dict[str, Any]:
        df = model_service.to_dataframe([input_data])
        cal_probs, uncal_probs = model_service.predict_probabilities(df)
        cal_p = float(cal_probs[0])
        uncal_p = float(uncal_probs[0])

        shap_mat, base_vals, pred_margins, feature_names = compute_ensemble_treeshap(
            model_service, df
        )
        raw_vals = shap_mat[0]
        base_value = float(base_vals[0])
        pred_margin = float(pred_margins[0])


        pipelines = model_service.get_fold_pipelines()
        encoded_row = pipelines[0].named_steps["preprocessor"].transform(df)
        if hasattr(encoded_row, "toarray"):
            encoded_row = encoded_row.toarray()
        encoded_row = np.asarray(encoded_row)[0]

        if mode == "encoded":
            contributions: list[dict[str, Any]] = []
            for idx, ename in enumerate(feature_names):
                sv = float(raw_vals[idx])
                orig, cat_val = _parse_encoded_feature_name(ename)
                label, _ = _encoded_display_label(ename)
                if cat_val is not None:
                    is_active = bool(encoded_row[idx] >= 0.5)
                    disp_val = "Active (1)" if is_active else "Inactive (0)"
                    raw_val: Any = int(is_active)
                else:
                    raw_val = input_data.get(orig)
                    disp_val = _format_feature_value(orig, raw_val)
                contributions.append(
                    {
                        "feature": ename,
                        "label": label,
                        "value": raw_val,
                        "display_value": disp_val,
                        "shap_value": sv,
                        "abs_shap_value": abs(sv),
                        "direction": "increase" if sv > 1e-6 else ("decrease" if sv < -1e-6 else "neutral"),
                        "is_grouped": False,
                        "sub_features": None,
                    }
                )
        else:

            grouped_map: dict[str, dict[str, Any]] = {}
            for idx, ename in enumerate(feature_names):
                orig, cat_val = _parse_encoded_feature_name(ename)
                sv = float(raw_vals[idx])
                if orig not in grouped_map:
                    grouped_map[orig] = {
                        "feature": orig,
                        "label": FEATURE_META.get(orig, {}).get("label", orig),
                        "value": input_data.get(orig),
                        "display_value": _format_feature_value(orig, input_data.get(orig)),
                        "shap_value": 0.0,
                        "is_grouped": cat_val is not None,
                        "sub_features": [] if cat_val is not None else None,
                    }
                grouped_map[orig]["shap_value"] += sv
                if cat_val is not None:
                    is_active = bool(encoded_row[idx] >= 0.5)
                    cat_label = CATEGORY_DISPLAY_LABELS.get(orig, {}).get(cat_val, cat_val)
                    grouped_map[orig]["sub_features"].append(
                        {
                            "encoded_feature": ename,
                            "category": cat_val,
                            "label": cat_label,
                            "active": is_active,
                            "shap_value": sv,
                        }
                    )

            contributions = []
            for item in grouped_map.values():
                sv = float(item["shap_value"])
                if item["sub_features"]:
                    item["sub_features"].sort(key=lambda x: abs(x["shap_value"]), reverse=True)
                contributions.append(
                    {
                        **item,
                        "shap_value": sv,
                        "abs_shap_value": abs(sv),
                        "direction": "increase" if sv > 1e-6 else ("decrease" if sv < -1e-6 else "neutral"),
                    }
                )

        contributions.sort(key=lambda x: x["abs_shap_value"], reverse=True)
        sum_contrib = float(sum(c["shap_value"] for c in contributions))
        additivity_err = float(abs((base_value + sum_contrib) - pred_margin))


        max_wf = 11 if mode == "grouped" else 12
        top_items = contributions[:max_wf]
        rest_items = contributions[max_wf:]
        running = base_value
        waterfall: list[dict[str, Any]] = [
            {
                "label": "Baseline (E[margin])",
                "feature": "__base__",
                "display_value": "Ensemble prior",
                "start": 0.0,
                "end": base_value,
                "delta": base_value,
                "kind": "base",
            }
        ]
        for c in top_items:
            start = running
            end = running + c["shap_value"]
            running = end
            waterfall.append(
                {
                    "label": c["label"],
                    "feature": c["feature"],
                    "display_value": c["display_value"],
                    "start": start,
                    "end": end,
                    "delta": c["shap_value"],
                    "kind": "increase" if c["shap_value"] >= 0 else "decrease",
                }
            )
        if rest_items:
            rest_sum = float(sum(c["shap_value"] for c in rest_items))
            start = running
            end = running + rest_sum
            running = end
            waterfall.append(
                {
                    "label": f"Remaining {len(rest_items)} features",
                    "feature": "__other__",
                    "display_value": "Combined",
                    "start": start,
                    "end": end,
                    "delta": rest_sum,
                    "kind": "increase" if rest_sum >= 0 else "decrease",
                }
            )
        waterfall.append(
            {
                "label": "Predicted margin",
                "feature": "__total__",
                "display_value": f"Raw {uncal_p * 100:.1f}% → Cal {cal_p * 100:.1f}%",
                "start": 0.0,
                "end": pred_margin,
                "delta": pred_margin,
                "kind": "total",
            }
        )

        narrative = _build_deterministic_narrative(
            contributions=contributions,
            base_value=base_value,
            predicted_value=pred_margin,
            calibrated_probability=cal_p,
            threshold=model_service.threshold,
        )

        prob_shap = None
        if include_probability_shap:
            prob_shap = self.compute_probability_space_shap(model_service, input_data)

        return {
            "mode": mode,
            "unit": "log_odds",
            "unit_label": "Log-odds (pre-calibration XGBoost margin)",
            "explained_target": (
                "Average raw margin of the 5 fold XGBClassifier base estimators inside "
                "CalibratedClassifierCV (before sigmoid Platt scaling)."
            ),
            "base_value": base_value,
            "predicted_value": pred_margin,
            "sum_contributions": sum_contrib,
            "additivity_error": additivity_err,
            "contributions": contributions,
            "waterfall": waterfall,
            "narrative_summary": narrative,
            "caveat": (
                "Exact TreeSHAP contributions are computed in log-odds (margin) space of the underlying "
                "XGBoost ensemble where scale_pos_weight=3.63 shifts the uncalibrated prior. Do not read "
                "log-odds values as percentage-point changes in the sigmoid-calibrated probability."
            ),
            "calibrated_probability": cal_p,
            "uncalibrated_probability": uncal_p,
            "threshold": model_service.threshold,
            "probability_space_shap": prob_shap,
        }


shap_service = ShapExplainService()
