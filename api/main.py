"""
Phase 16: FastAPI backend.

Endpoints:
    GET  /health
    GET  /model-info
    POST /predict
    GET  /customer/{customer_id}

Run locally:
    uvicorn api.main:app --reload --port 8000
"""
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.dependencies import registry  # noqa: E402
from api.schemas import (  # noqa: E402
    PredictRequest, PredictResponse, Factor, WhatIfRequest, ModelInfoResponse,
)
from src.models.risk import classify_risk  # noqa: E402
from src.models.revenue import revenue_at_risk, REVENUE_FIELD  # noqa: E402
from src.recommendations.engine import recommend_action  # noqa: E402

# ---------------- Prometheus metrics (Phase 24) ----------------
REQUEST_COUNT = Counter("api_request_count", "Total API requests", ["endpoint", "status"])
REQUEST_LATENCY = Histogram("api_request_latency_seconds", "Request latency", ["endpoint"])
PREDICTION_COUNT = Counter("prediction_count_total", "Total predictions served")
ERROR_COUNT = Counter("api_error_count", "Total API errors", ["endpoint"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry.load()  # load model ONCE at startup, not per-request
    print("[startup] Model, feature list, and SHAP explainer loaded.")
    yield


app = FastAPI(
    title="Customer Churn Prediction & Retention API",
    description="Predicts churn risk, explains predictions, and recommends retention actions.",
    version="1.0.0",
    lifespan=lifespan,
)


def _row_from_features(features: dict) -> pd.DataFrame:
    missing = [f for f in registry.feature_list if f not in features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing features: {missing}")
    ordered = {f: features[f] for f in registry.feature_list}
    return pd.DataFrame([ordered])


def _explain(row: pd.DataFrame, top_n: int = 5):
    proba = float(registry.model.predict_proba(row)[:, 1][0])
    shap_values = registry.explainer.shap_values(row)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    values = np.asarray(shap_values)[0]
    contrib = pd.Series(values, index=row.columns).sort_values(ascending=False)
    increasing = contrib[contrib > 0].head(top_n)
    decreasing = contrib[contrib < 0].sort_values().head(top_n)
    return proba, increasing, decreasing


@app.get("/health")
def health():
    REQUEST_COUNT.labels(endpoint="/health", status="200").inc()
    return {"status": "ok", "model_loaded": registry.model is not None}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info():
    with REQUEST_LATENCY.labels(endpoint="/model-info").time():
        m = registry.metadata
        REQUEST_COUNT.labels(endpoint="/model-info", status="200").inc()
        return ModelInfoResponse(
            model_name=m["model_name"], training_date=m["training_date"],
            roc_auc=m["roc_auc"], pr_auc=m["pr_auc"], precision=m["precision"],
            recall=m["recall"], f1=m["f1"], threshold=m["threshold"],
            dataset_size=m["dataset_size"],
        )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    with REQUEST_LATENCY.labels(endpoint="/predict").time():
        try:
            row = _row_from_features(req.features)
            proba, increasing, decreasing = _explain(row)
            risk = classify_risk(proba)
            monthly_charge = req.features.get(REVENUE_FIELD, 0.0)
            rar = revenue_at_risk(monthly_charge, proba)
            customer_dict = {**req.features, "risk_level": risk}
            action = recommend_action(customer_dict)

            PREDICTION_COUNT.inc()
            REQUEST_COUNT.labels(endpoint="/predict", status="200").inc()
            return PredictResponse(
                customer_id=req.customer_id,
                churn_probability=round(proba, 4),
                risk_level=risk,
                top_risk_factors=[Factor(feature=f, shap_value=round(float(v), 4))
                                   for f, v in increasing.items()],
                protective_factors=[Factor(feature=f, shap_value=round(float(v), 4))
                                     for f, v in decreasing.items()],
                revenue_at_risk=rar,
                recommended_action=action,
            )
        except HTTPException:
            ERROR_COUNT.labels(endpoint="/predict").inc()
            raise
        except Exception as e:
            ERROR_COUNT.labels(endpoint="/predict").inc()
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/what-if")
def what_if(req: WhatIfRequest):
    with REQUEST_LATENCY.labels(endpoint="/what-if").time():
        row = _row_from_features(req.features)
        original_proba = float(registry.model.predict_proba(row)[:, 1][0])
        unknown = [c for c in req.changes if c not in row.columns]
        if unknown:
            raise HTTPException(status_code=422, detail=f"Unknown feature(s): {unknown}")
        scenario_row = row.copy()
        for k, v in req.changes.items():
            scenario_row[k] = v
        scenario_proba = float(registry.model.predict_proba(scenario_row)[:, 1][0])
        REQUEST_COUNT.labels(endpoint="/what-if", status="200").inc()
        return {
            "label": "Scenario Simulation",
            "customer_id": req.customer_id,
            "original_churn_probability": round(original_proba, 4),
            "simulated_churn_probability": round(scenario_proba, 4),
            "difference_pct_points": round((scenario_proba - original_proba) * 100, 2),
            "disclaimer": "Hypothetical model re-scoring, not a causal estimate.",
        }


@app.get("/customer/{customer_id}")
def get_customer(customer_id: str):
    """
    Looks up a stored prediction for a customer from PostgreSQL.
    (See database/models.py for the `predictions` table schema.)
    """
    REQUEST_COUNT.labels(endpoint="/customer", status="501").inc()
    raise HTTPException(
        status_code=501,
        detail="Requires a connected PostgreSQL instance populated by the batch "
               "scoring job (see database/models.py). Not available in this "
               "local/demo run.",
    )
