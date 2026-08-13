"""
Phase 9: Explainable AI (SHAP) for individual customer-level explanations.

Global feature_importance.csv answers "what matters to the model overall".
SHAP answers "why did the model predict THIS for THIS customer".

IMPORTANT: neither global importance nor SHAP values imply causation.
"""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "final_model.pkl"


@lru_cache(maxsize=1)
def get_model():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def get_explainer():
    model = get_model()
    # TreeExplainer is exact and fast for XGBoost.
    return shap.TreeExplainer(model)


def explain_customer(customer_row: pd.DataFrame, top_n: int = 5) -> dict:
    """
    customer_row: single-row DataFrame with the same columns (order) used
    to train the model.
    Returns churn probability plus the top factors increasing and
    decreasing churn risk for this specific customer.
    """
    model = get_model()
    explainer = get_explainer()

    proba = float(model.predict_proba(customer_row)[:, 1][0])

    shap_values = explainer.shap_values(customer_row)
    if isinstance(shap_values, list):  # older SHAP API returns list for binary
        shap_values = shap_values[1]
    values = np.asarray(shap_values)[0]

    contrib = pd.Series(values, index=customer_row.columns).sort_values(ascending=False)

    increasing = contrib[contrib > 0].head(top_n)
    decreasing = contrib[contrib < 0].sort_values().head(top_n)

    return {
        "churn_probability": round(proba, 4),
        "factors_increasing_risk": [
            {"feature": f, "shap_value": round(float(v), 4)} for f, v in increasing.items()
        ],
        "factors_decreasing_risk": [
            {"feature": f, "shap_value": round(float(v), 4)} for f, v in decreasing.items()
        ],
    }
