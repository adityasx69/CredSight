"""
One-time reproducible precomputation script for CredSight analytics artifacts.

Generates genuine evaluation, cross-validation, calibration, global SHAP, and
dataset statistics directly from:
  - credit_risk_dataset.csv
  - credit_risk_model.pkl (preserved, NEVER retrained or overwritten)
  - best_threshold.pkl (preserved, NEVER overwritten)

Run via:
  .venv/bin/python -m backend.precompute
"""

from __future__ import annotations

import json
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from backend.config import (
    ALL_FEATURES,
    ARTIFACTS_DIR,
    CATEGORICAL_COLS,
    CATEGORY_DISPLAY_LABELS,
    DATASET_PATH,
    FEATURE_META,
    NUMERIC_COLS,
)
from backend.model_service import model_service
from backend.shap_service import (
    _encoded_display_label,
    _parse_encoded_feature_name,
    compute_ensemble_treeshap,
)


def _clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reproduce exact CredSight.ipynb Cell 17 cleaning steps and audit what was dropped."""
    raw_rows = len(raw_df)
    dup_count = int(raw_df.duplicated().sum())
    df_dedup = raw_df.drop_duplicates()

    age_invalid = int(((df_dedup["person_age"] < 18) | (df_dedup["person_age"] > 100)).sum())
    df_age = df_dedup[(df_dedup["person_age"] >= 18) & (df_dedup["person_age"] <= 100)]

    emp_missing_after_age = int(df_age["person_emp_length"].isna().sum())
    emp_gt_age = int((df_age["person_emp_length"] > df_age["person_age"]).sum())
    emp_gt_60 = int((df_age["person_emp_length"] > 60).sum())


    df_emp = df_age[df_age["person_emp_length"] <= df_age["person_age"]]
    df_emp = df_emp[df_emp["person_emp_length"] <= 60]
    df_clean = df_emp[df_emp["loan_amnt"] > 0].copy().reset_index(drop=True)

    ratio = raw_df["loan_amnt"] / raw_df["person_income"]
    ratio_diff = (raw_df["loan_percent_income"] - ratio).abs()

    audit = {
        "raw_rows": raw_rows,
        "raw_cols": int(raw_df.shape[1]),
        "duplicate_rows_removed": dup_count,
        "rows_after_dedup": int(len(df_dedup)),
        "age_outliers_removed": age_invalid,
        "emp_length_missing_implicitly_dropped": emp_missing_after_age,
        "emp_length_gt_age_removed": emp_gt_age,
        "emp_length_gt_60_removed": emp_gt_60,
        "cleaned_rows": int(len(df_clean)),
        "total_rows_removed": raw_rows - int(len(df_clean)),
        "loan_percent_income_vs_ratio": {
            "mean_abs_diff": round(float(ratio_diff.mean()), 5),
            "max_abs_diff": round(float(ratio_diff.max()), 5),
            "pct_diff_gt_0_01": round(float((ratio_diff > 0.01).mean() * 100), 2),
        },
    }
    return df_clean, audit


def _subsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 160) -> list[dict[str, float]]:
    n = len(x)
    if n <= max_points:
        idxs = np.arange(n)
    else:
        idxs = np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(int))
    return [{"x": round(float(x[i]), 5), "y": round(float(y[i]), 5)} for i in idxs]


def _metrics_at_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) else 0.0, 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, probs)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "support": {"non_default": int(tn + fp), "default": int(fn + tp), "total": int(len(y_true))},
    }


def _compute_metrics_artifact(
    df_clean: pd.DataFrame, cleaning_audit: dict[str, Any]
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    print("[1/3] Computing model evaluation, calibration, threshold sweep, and 5-fold CV...")
    X = df_clean.drop(columns=["loan_status"])[ALL_FEATURES]
    y = df_clean["loan_status"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    y_test_np = y_test.to_numpy()
    neg, pos = np.bincount(y_train)
    scale_weights = float(neg / pos)


    preprocessor_lr = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                NUMERIC_COLS,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )
    preprocessor_xg = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUMERIC_COLS),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )


    lr_pipe = Pipeline(
        [
            ("preprocessor", preprocessor_lr),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]


    xg_default_pipe = Pipeline(
        [
            ("preprocessor", preprocessor_xg),
            (
                "classifier",
                XGBClassifier(learning_rate=0.1, scale_pos_weight=scale_weights, random_state=42),
            ),
        ]
    )
    xg_default_pipe.fit(X_train, y_train)
    xg_default_probs = xg_default_pipe.predict_proba(X_test)[:, 1]


    cal_probs, uncal_tuned_probs = model_service.predict_probabilities(X_test)
    best_thresh = model_service.threshold


    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
    }
    lr_cv_res = cross_validate(
        Pipeline(
            [
                ("preprocessor", preprocessor_lr),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    xg_cv_res = cross_validate(
        Pipeline(
            [
                ("preprocessor", preprocessor_xg),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=5,
                        learning_rate=0.1,
                        scale_pos_weight=scale_weights,
                        random_state=42,
                    ),
                ),
            ]
        ),
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )

    def _summarize_cv(res: dict[str, np.ndarray]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for m in ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]:
            vals = res[f"test_{m}"]
            out[m] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)), 4),
                "folds": [round(float(v), 4) for v in vals],
            }
        return out


    roc_data = {}
    pr_data = {}
    cal_curves = {}
    for key, probs in [
        ("logistic_regression", lr_probs),
        ("xgboost_default", xg_default_probs),
        ("xgboost_tuned_uncal", uncal_tuned_probs),
        ("xgboost_calibrated", cal_probs),
    ]:
        fpr, tpr, _ = roc_curve(y_test_np, probs)
        roc_data[key] = _subsample_curve(fpr, tpr, 160)

        precs, recs, _ = precision_recall_curve(y_test_np, probs)
        pr_data[key] = _subsample_curve(recs, precs, 160)

        frac_pos, mean_pred = calibration_curve(y_test_np, probs, n_bins=10, strategy="uniform")
        cal_curves[key] = [
            {"predicted": round(float(mp), 4), "observed": round(float(fp), 4)}
            for mp, fp in zip(mean_pred, frac_pos)
        ]


    threshold_sweep = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        m = _metrics_at_threshold(y_test_np, cal_probs, float(t))
        threshold_sweep.append(
            {
                "threshold": float(t),
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "specificity": m["specificity"],
                "tp": m["confusion_matrix"]["tp"],
                "fp": m["confusion_matrix"]["fp"],
                "tn": m["confusion_matrix"]["tn"],
                "fn": m["confusion_matrix"]["fn"],
            }
        )


    pred_best = (cal_probs >= best_thresh).astype(int)
    err_df = X_test.copy()
    err_df["actual"] = y_test_np
    err_df["predicted"] = pred_best
    err_df["prob"] = cal_probs
    err_df["outcome"] = np.where(
        (err_df["actual"] == 0) & (err_df["predicted"] == 1),
        "FP",
        np.where(
            (err_df["actual"] == 1) & (err_df["predicted"] == 0),
            "FN",
            np.where(err_df["actual"] == 1, "TP", "TN"),
        ),
    )
    error_by_grade = []
    for g in sorted(err_df["loan_grade"].unique()):
        sub = err_df[err_df["loan_grade"] == g]
        error_by_grade.append(
            {
                "grade": g,
                "count": int(len(sub)),
                "fp": int((sub["outcome"] == "FP").sum()),
                "fn": int((sub["outcome"] == "FN").sum()),
                "tp": int((sub["outcome"] == "TP").sum()),
                "tn": int((sub["outcome"] == "TN").sum()),
                "actual_default_rate": round(float(sub["actual"].mean()), 4),
            }
        )


    models = [
        {
            "id": "logistic_regression",
            "name": "Logistic Regression (Baseline)",
            "short_name": "Logistic Reg.",
            "source": "Recomputed from notebook Cell 36 on exact X_test",
            "threshold_note": "Default 0.50 threshold (class_weight='balanced')",
            "is_production": False,
            "is_optimistic": False,
            **_metrics_at_threshold(y_test_np, lr_probs, 0.5),
        },
        {
            "id": "xgboost_default",
            "name": "XGBoost (Default, Untuned)",
            "short_name": "XGB Default",
            "source": "Recomputed from notebook Cell 39 on exact X_test",
            "threshold_note": "Default 0.50 threshold (scale_pos_weight=3.63)",
            "is_production": False,
            "is_optimistic": False,
            **_metrics_at_threshold(y_test_np, xg_default_probs, 0.5),
        },
        {
            "id": "xgboost_tuned_uncal",
            "name": "Tuned XGBoost (Uncalibrated)",
            "short_name": "XGB Tuned",
            "source": "Mean raw probabilities of 5 fold estimators inside credit_risk_model.pkl",
            "threshold_note": "Default 0.50 threshold (pre-calibration)",
            "is_production": False,
            "is_optimistic": False,
            **_metrics_at_threshold(y_test_np, uncal_tuned_probs, 0.5),
        },
        {
            "id": "xgboost_calibrated_050",
            "name": "Calibrated XGBoost @ 0.50",
            "short_name": "Cal. XGB (0.50)",
            "source": "Saved credit_risk_model.pkl on exact X_test",
            "threshold_note": "Standard 0.50 threshold (unoptimized)",
            "is_production": False,
            "is_optimistic": False,
            **_metrics_at_threshold(y_test_np, cal_probs, 0.5),
        },
        {
            "id": "xgboost_calibrated",
            "name": "Calibrated XGBoost @ 0.696",
            "short_name": "Cal. XGB (0.696)",
            "source": "Saved credit_risk_model.pkl & best_threshold.pkl on exact X_test",
            "threshold_note": "Threshold tuned on X_test/y_test (optimistically biased)",
            "is_production": True,
            "is_optimistic": True,
            **_metrics_at_threshold(y_test_np, cal_probs, best_thresh),
        },
    ]


    hist_counts, hist_edges = np.histogram(cal_probs, bins=np.linspace(0, 1, 21))
    prob_hist = [
        {
            "bin": f"{hist_edges[i]*100:.0f}–{hist_edges[i+1]*100:.0f}%",
            "start": round(float(hist_edges[i]), 2),
            "end": round(float(hist_edges[i + 1]), 2),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]


    bg_df = (
        X_train.assign(_y=y_train.to_numpy())
        .groupby("_y", group_keys=False)
        .apply(lambda g: g.sample(n=int(round(50 * len(g) / len(X_train))), random_state=42), include_groups=False)
    )
    if len(bg_df) > 50:
        bg_df = bg_df.iloc[:50]
    (ARTIFACTS_DIR / "background_sample.json").write_text(
        json.dumps(bg_df.to_dict(orient="records")), encoding="utf-8"
    )

    artifact = {
        "evaluation_split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_positive": int(y_test_np.sum()),
            "test_negative": int(len(y_test_np) - y_test_np.sum()),
            "test_positive_rate": round(float(y_test_np.mean()), 4),
            "scale_pos_weight": round(scale_weights, 4),
            "split_strategy": "Stratified 80/20 split (random_state=42) on cleaned dataset (31,522 rows)",
        },
        "saved_threshold": round(float(best_thresh), 6),
        "cleaning_audit": cleaning_audit,
        "models": models,
        "roc_curves": roc_data,
        "pr_curves": pr_data,
        "calibration_curves": cal_curves,
        "probability_histogram": prob_hist,
        "threshold_sweep": threshold_sweep,
        "cross_validation": {
            "strategy": "5-fold StratifiedKFold (shuffle=True, random_state=42) on X_train (25,217 rows)",
            "note": (
                "Notebook Cell 33 evaluates fixed XGBoost (n_estimators=300, max_depth=5, lr=0.1) "
                "and Logistic Regression baselines."
            ),
            "logistic_regression": _summarize_cv(lr_cv_res),
            "xgboost_cv_config": _summarize_cv(xg_cv_res),
        },
        "error_analysis": {
            "threshold_used": round(float(best_thresh), 6),
            "by_grade": error_by_grade,
            "summary": _metrics_at_threshold(y_test_np, cal_probs, best_thresh)["confusion_matrix"],
        },
        "methodological_audit": [
            {
                "severity": "high",
                "title": "Threshold optimization used the held-out test set",
                "detail": (
                    "In CredSight.ipynb Cell 53, best_threshold (0.6960) was chosen by maximizing F1 "
                    "directly on X_test/y_test, and then reported on the exact same test set. "
                    "The headline metrics at 0.6960 (F1 0.8415, Accuracy 0.9397, Precision 0.9739) "
                    "are therefore slightly optimistic compared to independently validated performance. "
                    "For unbiased comparison, Calibrated XGBoost @ 0.50 is also displayed alongside it."
                ),
            },
            {
                "severity": "medium",
                "title": "Missing employment length rows were silently dropped",
                "detail": (
                    "In Cell 17, filtering with (person_emp_length <= person_age) evaluates to False "
                    "for NaN values, implicitly removing 887 rows with missing employment length "
                    "(after deduplication and age filtering; 895 missing in the raw CSV) even "
                    "though the scikit-learn pipeline includes a median SimpleImputer. By contrast, "
                    "3,027 missing loan_int_rate values were retained and median-imputed inside folds."
                ),
            },
            {
                "severity": "medium",
                "title": "Notebook SHAP used the untuned model instead of the saved ensemble",
                "detail": (
                    "Cell 56 passed the initial untuned xg_model classifier to TreeExplainer rather "
                    "than the tuned, 5-fold calibrated model saved to credit_risk_model.pkl. This "
                    "platform computes exact TreeSHAP directly across all 5 fold XGBoost base estimators "
                    "stored inside the saved artifact."
                ),
            },
            {
                "severity": "low",
                "title": "False-positive/negative cell used random_search.predict",
                "detail": (
                    "Cell 67 inspected errors from the uncalibrated RandomizedSearchCV estimator at "
                    "threshold 0.50 (233 FP, 254 FN) rather than the saved calibrated model at 0.6960 "
                    "(27 FP, 353 FN)."
                ),
            },
            {
                "severity": "low",
                "title": "Pre-rounded loan_percent_income in source CSV",
                "detail": (
                    "In credit_risk_dataset.csv, loan_percent_income is rounded to 2 decimal places "
                    "(mean |diff| vs loan_amnt/person_income = 0.0028, max = 0.0934). The backend derives "
                    "and validates this ratio server-side."
                ),
            },
        ],
    }
    return artifact, X_train, X_test, y_train, y_test


def _compute_global_shap_artifact(X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    print("[2/3] Computing exact 5-fold global TreeSHAP on X_test (6,305 rows)...")
    t0 = time.perf_counter()
    shap_mat, base_vals, pred_margins, feature_names = compute_ensemble_treeshap(
        model_service, X_test
    )
    elapsed = time.perf_counter() - t0
    print(f"    TreeSHAP finished in {elapsed:.2f}s (shape={shap_mat.shape})")


    grouped_shap = pd.DataFrame(0.0, index=X_test.index, columns=ALL_FEATURES)
    for idx, ename in enumerate(feature_names):
        orig, _ = _parse_encoded_feature_name(ename)
        grouped_shap[orig] += shap_mat[:, idx]

    grouped_importance = []
    for feat in ALL_FEATURES:
        vals = grouped_shap[feat].to_numpy()
        grouped_importance.append(
            {
                "feature": feat,
                "label": FEATURE_META[feat]["label"],
                "short_label": FEATURE_META[feat]["short_label"],
                "type": FEATURE_META[feat]["type"],
                "mean_abs_shap": round(float(np.mean(np.abs(vals))), 5),
                "mean_shap": round(float(np.mean(vals)), 5),
                "std_shap": round(float(np.std(vals)), 5),
                "max_abs_shap": round(float(np.max(np.abs(vals))), 5),
            }
        )
    grouped_importance.sort(key=lambda x: x["mean_abs_shap"], reverse=True)

    encoded_importance = []
    for idx, ename in enumerate(feature_names):
        vals = shap_mat[:, idx]
        label, _ = _encoded_display_label(ename)
        encoded_importance.append(
            {
                "feature": ename,
                "label": label,
                "mean_abs_shap": round(float(np.mean(np.abs(vals))), 5),
                "mean_shap": round(float(np.mean(vals)), 5),
                "std_shap": round(float(np.std(vals)), 5),
            }
        )
    encoded_importance.sort(key=lambda x: x["mean_abs_shap"], reverse=True)


    sample_idx = (
        pd.Series(y_test.to_numpy(), index=X_test.index)
        .groupby(y_test.to_numpy(), group_keys=False)
        .apply(lambda g: g.sample(n=int(round(600 * len(g) / len(X_test))), random_state=42))
        .index
    )
    if len(sample_idx) > 600:
        sample_idx = sample_idx[:600]
    pos_idx = X_test.index.get_indexer(sample_idx)
    X_s = X_test.loc[sample_idx]
    gs_s = grouped_shap.loc[sample_idx]
    y_s = y_test.loc[sample_idx].to_numpy()
    margins_s = pred_margins[pos_idx]


    grade_order = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6}
    home_order = {"OWN": 0, "MORTGAGE": 1, "OTHER": 2, "RENT": 3}
    intent_order = {
        "VENTURE": 0,
        "EDUCATION": 1,
        "PERSONAL": 2,
        "HOMEIMPROVEMENT": 3,
        "MEDICAL": 4,
        "DEBTCONSOLIDATION": 5,
    }
    def_order = {"N": 0, "Y": 1}

    def _color_norm(col: str, s: pd.Series) -> list[float]:
        if col == "loan_grade":
            arr = s.map(grade_order).to_numpy(dtype=float)
        elif col == "person_home_ownership":
            arr = s.map(home_order).to_numpy(dtype=float)
        elif col == "loan_intent":
            arr = s.map(intent_order).to_numpy(dtype=float)
        elif col == "cb_person_default_on_file":
            arr = s.map(def_order).to_numpy(dtype=float)
        else:
            arr = s.to_numpy(dtype=float)
            lo = np.nanpercentile(arr, 2)
            hi = np.nanpercentile(arr, 98)
            arr = np.clip((arr - lo) / (hi - lo + 1e-9), 0, 1)
            arr = np.where(np.isnan(arr), 0.5, arr)
            return [round(float(v), 3) for v in arr]
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        return [round(float((v - lo) / (hi - lo + 1e-9)), 3) for v in arr]


    total_abs = sum(item["mean_abs_shap"] for item in grouped_importance)
    for item in grouped_importance:
        item["share_pct"] = round(item["mean_abs_shap"] / (total_abs + 1e-12) * 100, 2)

    beeswarm = {}
    dependence = {}
    for feat_info in grouped_importance:
        feat = feat_info["feature"]
        svals = [round(float(v), 4) for v in gs_s[feat].to_numpy()]
        raw_vals = [
            None if (isinstance(v, float) and np.isnan(v)) else (round(float(v), 4) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, (int, np.integer)) else str(v)))
            for v in X_s[feat].to_numpy()
        ]
        norm_vals = _color_norm(feat, X_s[feat])
        beeswarm[feat] = {
            "shap_values": svals,
            "feature_values": raw_vals,
            "color_norm": norm_vals,
        }
        dependence[feat] = {
            "x": raw_vals,
            "y": svals,
            "color_norm": norm_vals,
        }


    return {
        "computed_on": f"Exact X_test holdout ({len(X_test):,} cleaned rows)",
        "sample_rows": int(len(sample_idx)),
        "method": "Exact 5-fold TreeSHAP averaged across CalibratedClassifierCV base XGBClassifier estimators",
        "unit": "log_odds",
        "unit_label": "Log-odds (pre-calibration XGBoost margin)",
        "base_value": round(float(np.mean(base_vals)), 5),
        "compute_seconds": round(elapsed, 2),
        "grouped_importance": grouped_importance,
        "encoded_importance": encoded_importance,
        "sample_meta": {
            "actual_default": [int(v) for v in y_s],
            "predicted_margin": [round(float(v), 4) for v in margins_s],
        },
        "beeswarm": beeswarm,
        "dependence": dependence,
    }


def _compute_dataset_artifact(
    raw_df: pd.DataFrame, df_clean: pd.DataFrame, cleaning_audit: dict[str, Any]
) -> dict[str, Any]:
    print("[3/3] Computing genuine dataset EDA statistics...")
    missing_raw = []
    for col in raw_df.columns:
        cnt = int(raw_df[col].isna().sum())
        missing_raw.append(
            {
                "column": col,
                "label": FEATURE_META.get(col, {}).get("label", "Loan Status (Target)"),
                "missing_count": cnt,
                "missing_pct": round(cnt / len(raw_df) * 100, 2),
                "dtype": str(raw_df[col].dtype),
                "present_count": int(len(raw_df) - cnt),
            }
        )


    raw_vc = raw_df["loan_status"].value_counts().to_dict()
    clean_vc = df_clean["loan_status"].value_counts().to_dict()
    target_distribution = {
        "raw": [
            {
                "class": 0,
                "label": "Non-Default (0)",
                "count": int(raw_vc.get(0, 0)),
                "pct": round(raw_vc.get(0, 0) / len(raw_df) * 100, 2),
            },
            {
                "class": 1,
                "label": "Default (1)",
                "count": int(raw_vc.get(1, 0)),
                "pct": round(raw_vc.get(1, 0) / len(raw_df) * 100, 2),
            },
        ],
        "cleaned": [
            {
                "class": 0,
                "label": "Non-Default (0)",
                "count": int(clean_vc.get(0, 0)),
                "pct": round(clean_vc.get(0, 0) / len(df_clean) * 100, 2),
            },
            {
                "class": 1,
                "label": "Default (1)",
                "count": int(clean_vc.get(1, 0)),
                "pct": round(clean_vc.get(1, 0) / len(df_clean) * 100, 2),
            },
        ],
    }


    numeric_summary = []
    numeric_distributions = {}
    for col in NUMERIC_COLS:
        s = df_clean[col].dropna()
        s_raw = raw_df[col].dropna()
        numeric_summary.append(
            {
                "column": col,
                "label": FEATURE_META[col]["label"],
                "count": int(s.count()),
                "missing_in_clean": int(df_clean[col].isna().sum()),
                "missing_in_raw": int(raw_df[col].isna().sum()),
                "mean": round(float(s.mean()), 2),
                "std": round(float(s.std()), 2),
                "min": round(float(s.min()), 2),
                "p25": round(float(s.quantile(0.25)), 2),
                "median": round(float(s.median()), 2),
                "p75": round(float(s.quantile(0.75)), 2),
                "p99": round(float(s.quantile(0.99)), 2),
                "max": round(float(s.max()), 2),
                "raw_max": round(float(s_raw.max()), 2),
            }
        )


        hi = float(s.quantile(0.995)) if col == "person_income" else float(s.max())
        lo = float(s.min())
        edges = np.linspace(lo, hi, 21)
        s0 = df_clean.loc[df_clean["loan_status"] == 0, col].dropna().clip(lo, hi)
        s1 = df_clean.loc[df_clean["loan_status"] == 1, col].dropna().clip(lo, hi)
        c0, _ = np.histogram(s0, bins=edges)
        c1, _ = np.histogram(s1, bins=edges)
        bins = []
        for i in range(len(c0)):
            tot = int(c0[i] + c1[i])
            def_rate = float(c1[i] / tot) if tot > 0 else 0.0
            bins.append(
                {
                    "bin_start": round(float(edges[i]), 2),
                    "bin_end": round(float(edges[i + 1]), 2),
                    "non_default": int(c0[i]),
                    "default": int(c1[i]),
                    "total": tot,
                    "default_rate": round(def_rate * 100, 2),
                }
            )
        numeric_distributions[col] = {
            "label": FEATURE_META[col]["label"],
            "unit": FEATURE_META[col]["unit"],
            "clipped_upper": col == "person_income",
            "clip_note": (
                f"Upper histogram tail clipped at p99.5 (${hi:,.0f}) for readability; "
                f"actual max is ${float(s.max()):,.0f}."
                if col == "person_income"
                else None
            ),
            "bins": bins,
        }


    categorical_stats = {}
    for col in CATEGORICAL_COLS:
        grp = (
            df_clean.groupby(col)["loan_status"]
            .agg(["count", "sum", "mean"])
            .reset_index()
        )
        rows = []
        for _, r in grp.iterrows():
            val = str(r[col])
            cnt = int(r["count"])
            d_cnt = int(r["sum"])
            rows.append(
                {
                    "category": val,
                    "label": CATEGORY_DISPLAY_LABELS.get(col, {}).get(val, val),
                    "count": cnt,
                    "share_pct": round(cnt / len(df_clean) * 100, 2),
                    "non_default": cnt - d_cnt,
                    "default": d_cnt,
                    "default_rate_pct": round(float(r["mean"]) * 100, 2),
                }
            )
        if col == "loan_grade":
            rows.sort(key=lambda x: x["category"])
        else:
            rows.sort(key=lambda x: x["default_rate_pct"], reverse=True)
        categorical_stats[col] = {
            "label": FEATURE_META[col]["label"],
            "categories": rows,
        }


    corr_cols = NUMERIC_COLS + ["loan_status"]
    corr_df = df_clean[corr_cols].corr(numeric_only=True)
    corr_labels = [FEATURE_META.get(c, {}).get("short_label", "Default (target)") for c in corr_cols]
    corr_matrix = [
        [round(float(corr_df.iloc[i, j]), 3) for j in range(len(corr_cols))]
        for i in range(len(corr_cols))
    ]


    outliers = [
        {
            "check": "person_age > 100",
            "count": int((raw_df["person_age"] > 100).sum()),
            "detail": f"Max observed raw age: {int(raw_df['person_age'].max())} yrs",
        },
        {
            "check": "person_emp_length > 60",
            "count": int((raw_df["person_emp_length"] > 60).sum()),
            "detail": f"Max observed raw employment length: {float(raw_df['person_emp_length'].max()):.0f} yrs",
        },
        {
            "check": "person_emp_length > person_age",
            "count": int((raw_df["person_emp_length"] > raw_df["person_age"]).sum()),
            "detail": "Physically inconsistent employment history",
        },
        {
            "check": "Exact duplicate rows",
            "count": int(raw_df.duplicated().sum()),
            "detail": "Removed prior to stratified train/test split",
        },
    ]

    return {
        "dataset_name": "credit_risk_dataset.csv",
        "cleaning_audit": cleaning_audit,
        "missing_values": missing_raw,
        "outliers": outliers,
        "target_distribution": target_distribution,
        "numeric_summary": numeric_summary,
        "numeric_distributions": numeric_distributions,
        "categorical_stats": categorical_stats,
        "correlation": {
            "columns": corr_cols,
            "labels": corr_labels,
            "matrix": corr_matrix,
        },
        "limitations_and_fairness": [
            {
                "category": "Representativeness & Provenance",
                "items": [
                    "The dataset contains 32,581 consumer loan records skewed toward younger borrowers (median age 26; 75% under age 30) and omits macroeconomic indicators, geography, and observation dates.",
                    "Models trained on a single historical snapshot can degrade under interest-rate shifts, inflation, or underwriting policy drift.",
                ],
            },
            {
                "category": "Potential Leakage & Proxy Features",
                "items": [
                    "loan_grade and loan_int_rate are lender-assigned underwriting outputs that already encode an institution's internal risk assessment; using them can inflate offline accuracy relative to a pre-underwriting application.",
                    "loan_percent_income is directly derived from loan_amnt / person_income, creating collinearity that TreeSHAP splits across both features.",
                ],
            },
            {
                "category": "Fairness & Regulatory Compliance",
                "items": [
                    "Protected attributes are absent, yet variables such as person_age, person_home_ownership, and loan_intent can correlate with age, socioeconomic status, or neighborhood effects.",
                    "Automated credit decisions require adverse-action reason codes, disparate-impact testing, governance review, and human oversight.",
                ],
            },
            {
                "category": "Class Imbalance & Calibration",
                "items": [
                    "Roughly 21.6% of cleaned records represent defaults. scale_pos_weight=3.63 improves recall during tree fitting but distorts raw predicted probabilities, requiring Platt sigmoid calibration (CalibratedClassifierCV) before interpreting outputs as probabilities.",
                ],
            },
        ],
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning, module="pickle")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_service.load()

    raw_df = pd.read_csv(DATASET_PATH)
    df_clean, cleaning_audit = _clean_dataset(raw_df)

    metrics_art, _, X_test, _, y_test = _compute_metrics_artifact(df_clean, cleaning_audit)
    global_shap_art = _compute_global_shap_artifact(X_test, y_test)
    dataset_art = _compute_dataset_artifact(raw_df, df_clean, cleaning_audit)

    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics_art), encoding="utf-8")
    (ARTIFACTS_DIR / "global_shap.json").write_text(json.dumps(global_shap_art), encoding="utf-8")
    (ARTIFACTS_DIR / "dataset.json").write_text(json.dumps(dataset_art), encoding="utf-8")

    print("Precomputed artifacts saved to", ARTIFACTS_DIR)
    for p in sorted(ARTIFACTS_DIR.glob("*.json")):
        print(f"  {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
