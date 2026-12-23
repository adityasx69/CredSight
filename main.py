"""CredSight FastAPI backend serving inference, exact TreeSHAP explainability, and analytics."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from backend.analytics_service import analytics_service
from backend.config import (
    ALL_FEATURES,
    CATEGORY_DISPLAY_LABELS,
    CATEGORY_VALUES,
    FEATURE_META,
    FRONTEND_DIST_DIR,
    SYNTHETIC_SAMPLES,
    BASE_DIR,
)
from backend.model_service import model_service
from backend.schemas import (
    CompareRequest,
    ExplainRequest,
    LegacyPredictResponse,
    LoanApplication,
    RichPredictResponse,
    SimulateRequest,
    SimulateResponse,
)
from backend.shap_service import _format_feature_value, shap_service


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the 7 MB XGBoost ensemble lazily so cold-start requests to / and cached JSON endpoints respond immediately.
    yield
    model_service.clear()
    analytics_service.clear_cache()


app = FastAPI(
    title="CredSight API",
    description="Explainable credit risk analytics API backed by a preserved calibrated XGBoost ensemble.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


assets_dir = FRONTEND_DIST_DIR / "assets"
if assets_dir.exists():
    app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
legacy_static_dir = BASE_DIR / "static"
if legacy_static_dir.exists():
    app.mount("/static", StaticFiles(directory=legacy_static_dir), name="static")


def _application_dict(app_data: LoanApplication) -> tuple[dict[str, Any], float]:
    derived = round(app_data.loan_amnt / app_data.person_income, 4)
    return app_data.model_dump(), derived


@app.get("/api/health")
def health() -> dict[str, Any]:
    model_service._ensure_loaded()
    return {
        "status": "ok" if model_service.loaded else "loading",
        "model_loaded": model_service.loaded,
        "threshold": model_service.threshold if model_service.loaded else None,
        "cv_folds": model_service.num_folds if model_service.loaded else None,
    }


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    return {
        **model_service.get_model_info(),
        "feature_meta": FEATURE_META,
        "categories": CATEGORY_VALUES,
        "category_labels": CATEGORY_DISPLAY_LABELS,
    }


@app.get("/api/samples")
def samples() -> dict[str, Any]:
    return {"samples": SYNTHETIC_SAMPLES}


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    try:
        return analytics_service.get_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/explainability/global")
def global_explainability() -> dict[str, Any]:
    try:
        return analytics_service.get_global_shap()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/dataset")
def dataset_insights() -> dict[str, Any]:
    try:
        return analytics_service.get_dataset_insights()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/predict", response_model=LegacyPredictResponse)
def predict_legacy(data: LoanApplication) -> LegacyPredictResponse:
    """Backward-compatible prediction endpoint matching the original CredSight contract."""
    payload, derived = _application_dict(data)
    pred = model_service.predict_single(payload)
    return LegacyPredictResponse(
        default_probability=pred["default_probability"],
        default_prediction=pred["default_prediction"],
        threshold=pred["threshold"],
        Result=pred["classification"],
        loan_percent_income_used=float(payload["loan_percent_income"]),
        loan_percent_income_derived=derived,
    )


@app.post("/api/predict", response_model=RichPredictResponse)
def predict_rich(
    data: LoanApplication,
    mode: Literal["grouped", "encoded"] = Query(default="grouped"),
) -> RichPredictResponse:
    """Full risk assessment endpoint returning calibrated probability, exact TreeSHAP, and metadata."""
    payload, derived = _application_dict(data)
    pred = model_service.predict_single(payload)
    explanation = shap_service.explain_single(
        model_service=model_service,
        input_data=payload,
        mode=mode,
        include_probability_shap=False,
    )
    return RichPredictResponse(
        default_probability=pred["default_probability"],
        uncalibrated_probability=pred["uncalibrated_probability"],
        default_prediction=pred["default_prediction"],
        threshold=pred["threshold"],
        classification=pred["classification"],
        margin_above_threshold=pred["margin_above_threshold"],
        loan_percent_income_used=float(payload["loan_percent_income"]),
        loan_percent_income_derived=derived,
        inputs=payload,
        explanation=explanation,
        model_info=model_service.get_model_info(),
    )


@app.post("/api/explain")
def explain(req: ExplainRequest) -> dict[str, Any]:
    """Compute local TreeSHAP (grouped or encoded) and optional model-agnostic calibrated SHAP."""
    payload, _ = _application_dict(req.application)
    return shap_service.explain_single(
        model_service=model_service,
        input_data=payload,
        mode=req.mode,
        include_probability_shap=req.include_probability_shap,
    )


@app.post("/api/simulate", response_model=SimulateResponse)
def simulate(req: SimulateRequest) -> SimulateResponse:
    """Compare an original synthetic profile against a modified version with SHAP contribution deltas."""
    orig_payload, _ = _application_dict(req.original)
    mod_payload, _ = _application_dict(req.modified)

    orig_exp = shap_service.explain_single(model_service, orig_payload, mode=req.mode)
    mod_exp = shap_service.explain_single(model_service, mod_payload, mode=req.mode)

    orig_prob = float(orig_exp["calibrated_probability"])
    mod_prob = float(mod_exp["calibrated_probability"])
    thresh = float(model_service.threshold)
    orig_pred = int(orig_prob >= thresh)
    mod_pred = int(mod_prob >= thresh)


    changed_inputs: list[dict[str, Any]] = []
    for feat in ALL_FEATURES:
        ov = orig_payload[feat]
        mv = mod_payload[feat]
        if ov != mv:
            changed_inputs.append(
                {
                    "feature": feat,
                    "label": FEATURE_META[feat]["label"],
                    "original": ov,
                    "modified": mv,
                    "original_display": _format_feature_value(feat, ov),
                    "modified_display": _format_feature_value(feat, mv),
                }
            )


    orig_map = {c["feature"]: c for c in orig_exp["contributions"]}
    mod_map = {c["feature"]: c for c in mod_exp["contributions"]}
    all_keys = list(dict.fromkeys([*orig_map.keys(), *mod_map.keys()]))
    deltas: list[dict[str, Any]] = []
    for k in all_keys:
        oc = orig_map.get(k)
        mc = mod_map.get(k)
        osv = float(oc["shap_value"]) if oc else 0.0
        msv = float(mc["shap_value"]) if mc else 0.0
        delta = msv - osv
        deltas.append(
            {
                "feature": k,
                "label": (mc or oc)["label"],
                "original_shap": osv,
                "modified_shap": msv,
                "delta_shap": delta,
                "abs_delta": abs(delta),
                "original_display": oc["display_value"] if oc else "",
                "modified_display": mc["display_value"] if mc else "",
            }
        )
    deltas.sort(key=lambda x: x["abs_delta"], reverse=True)

    return SimulateResponse(
        original_probability=orig_prob,
        modified_probability=mod_prob,
        probability_delta_pp=(mod_prob - orig_prob) * 100.0,
        original_margin=float(orig_exp["predicted_value"]),
        modified_margin=float(mod_exp["predicted_value"]),
        margin_delta=float(mod_exp["predicted_value"] - orig_exp["predicted_value"]),
        original_prediction=orig_pred,
        modified_prediction=mod_pred,
        classification_changed=orig_pred != mod_pred,
        threshold=thresh,
        original_classification="High Risk" if orig_pred == 1 else "Low Risk",
        modified_classification="High Risk" if mod_pred == 1 else "Low Risk",
        original_loan_percent_income=float(orig_payload["loan_percent_income"]),
        modified_loan_percent_income=float(mod_payload["loan_percent_income"]),
        changed_inputs=changed_inputs,
        contribution_deltas=deltas,
        original_explanation=orig_exp,
        modified_explanation=mod_exp,
        note=(
            "Sensitivity analysis reflects how this specific model responds to hypothetical input "
            "changes on synthetic profiles. It is not personalized financial advice or a guarantee "
            "of credit outcomes."
        ),
    )


@app.post("/api/compare")
def compare_profiles(req: CompareRequest) -> dict[str, Any]:
    """Evaluate and compare 2–4 synthetic applicant profiles side by side."""
    results = []
    for profile in req.profiles:
        payload, derived = _application_dict(profile.application)
        exp = shap_service.explain_single(model_service, payload, mode=req.mode)
        prob = float(exp["calibrated_probability"])
        pred = int(prob >= model_service.threshold)
        results.append(
            {
                "id": profile.id,
                "label": profile.label,
                "inputs": payload,
                "loan_percent_income_derived": derived,
                "default_probability": prob,
                "uncalibrated_probability": float(exp["uncalibrated_probability"]),
                "default_prediction": pred,
                "classification": "High Risk" if pred == 1 else "Low Risk",
                "base_margin": float(exp["base_value"]),
                "predicted_margin": float(exp["predicted_value"]),
                "contributions": exp["contributions"],
            }
        )
    return {
        "threshold": model_service.threshold,
        "mode": req.mode,
        "unit_label": "Log-odds (pre-calibration XGBoost margin)",
        "profiles": results,
    }


@app.post("/api/batch-predict")
async def batch_predict(file: UploadFile = File(...)) -> dict[str, Any]:
    """Run validated batch predictions on an uploaded CSV (up to 2,000 rows)."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    content = await file.read(5 * 1024 * 1024 + 1)
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="CSV file exceeds 5 MB limit.")

    try:
        df_raw = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    required_cols = [c for c in ALL_FEATURES if c != "loan_percent_income"]
    missing_cols = [c for c in required_cols if c not in df_raw.columns]
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail=f"CSV is missing required columns: {', '.join(missing_cols)}",
        )

    if len(df_raw) == 0:
        raise HTTPException(status_code=422, detail="CSV file contains no rows.")
    if len(df_raw) > 2000:
        raise HTTPException(
            status_code=422,
            detail=f"CSV has {len(df_raw)} rows. Maximum allowed per batch is 2,000 rows.",
        )

    valid_rows: list[tuple[int, dict[str, Any]]] = []
    errors: list[dict[str, Any]] = []

    for idx, row in df_raw.iterrows():
        rec = {}
        for col in ALL_FEATURES:
            if col not in df_raw.columns:
                continue
            val = row[col]
            if pd.isna(val):
                rec[col] = None
            elif isinstance(val, (np.integer, np.floating)):
                rec[col] = val.item()
            else:
                rec[col] = str(val).strip()
        try:
            validated = LoanApplication.model_validate(rec)
            valid_rows.append((int(idx) + 1, validated.model_dump()))
        except ValidationError as exc:
            first_err = exc.errors()[0]
            loc = ".".join(str(x) for x in first_err.get("loc", [])) or "row"
            errors.append(
                {
                    "row": int(idx) + 1,
                    "field": loc,
                    "message": first_err.get("msg", "Invalid value"),
                }
            )

    if not valid_rows:
        return JSONResponse(
            status_code=422,
            content={
                "detail": "No valid rows found in CSV.",
                "total_rows": int(len(df_raw)),
                "valid_count": 0,
                "error_count": len(errors),
                "errors": errors[:50],
            },
        )

    batch_df = model_service.to_dataframe([r for _, r in valid_rows])
    cal_probs, uncal_probs = model_service.predict_probabilities(batch_df)
    thresh = model_service.threshold

    results = []
    high_risk_count = 0
    for (row_num, rec), cp, up in zip(valid_rows, cal_probs, uncal_probs):
        pred = int(cp >= thresh)
        high_risk_count += pred
        results.append(
            {
                "row": row_num,
                **rec,
                "default_probability": round(float(cp), 6),
                "uncalibrated_probability": round(float(up), 6),
                "default_prediction": pred,
                "classification": "High Risk" if pred == 1 else "Low Risk",
            }
        )

    hist_counts, hist_edges = np.histogram(cal_probs, bins=np.linspace(0, 1, 11))
    histogram = [
        {
            "bin": f"{int(hist_edges[i]*100)}–{int(hist_edges[i+1]*100)}%",
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    return {
        "filename": file.filename,
        "threshold": thresh,
        "total_rows": int(len(df_raw)),
        "valid_count": len(valid_rows),
        "error_count": len(errors),
        "errors": errors[:50],
        "summary": {
            "high_risk_count": high_risk_count,
            "low_risk_count": len(valid_rows) - high_risk_count,
            "high_risk_rate_pct": round(high_risk_count / len(valid_rows) * 100, 2),
            "mean_probability": round(float(np.mean(cal_probs)), 4),
            "median_probability": round(float(np.median(cal_probs)), 4),
            "max_probability": round(float(np.max(cal_probs)), 4),
            "min_probability": round(float(np.min(cal_probs)), 4),
        },
        "histogram": histogram,
        "results": results,
    }



@app.get("/")
def serve_root():
    spa_index = FRONTEND_DIST_DIR / "index.html"
    if spa_index.exists():
        return FileResponse(spa_index)
    return FileResponse(legacy_static_dir / "index.html")


@app.get("/{full_path:path}")
def serve_spa_routes(full_path: str):
    if full_path.startswith("api/") or full_path == "predict":
        raise HTTPException(status_code=404, detail="Endpoint not found.")
    candidate = FRONTEND_DIST_DIR / full_path
    if candidate.exists() and candidate.is_file():
        return FileResponse(candidate)
    spa_index = FRONTEND_DIST_DIR / "index.html"
    if spa_index.exists():
        return FileResponse(spa_index)
    return FileResponse(legacy_static_dir / "index.html")
