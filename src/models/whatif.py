"""
Phase 14: What-If Scenario Simulator.

Takes an existing customer row, applies hypothetical attribute changes, and
re-runs the model. This is a SCENARIO SIMULATION, not causal inference --
the model was trained to predict churn from these features, so changing a
feature and re-scoring only tells you what the model WOULD predict under
that hypothetical input, not what would actually happen if the business
changed that attribute for a real customer.
"""
from typing import Dict

import pandas as pd

from src.explainability.shap_explainer import get_model


def simulate(customer_row: pd.DataFrame, changes: Dict[str, float]) -> dict:
    """
    customer_row: single-row DataFrame (original feature values).
    changes: dict of {feature_name: new_value} to hypothetically apply.
    """
    model = get_model()

    original_proba = float(model.predict_proba(customer_row)[:, 1][0])

    scenario_row = customer_row.copy()
    unknown = [c for c in changes if c not in scenario_row.columns]
    if unknown:
        raise ValueError(f"Unknown feature(s) for simulation: {unknown}")
    for feature, value in changes.items():
        scenario_row[feature] = value

    scenario_proba = float(model.predict_proba(scenario_row)[:, 1][0])

    return {
        "label": "Scenario Simulation",
        "original_churn_probability": round(original_proba, 4),
        "simulated_churn_probability": round(scenario_proba, 4),
        "difference_pct_points": round((scenario_proba - original_proba) * 100, 2),
        "changes_applied": changes,
        "disclaimer": (
            "This reflects the model's prediction under a hypothetical input, "
            "not a causal estimate of the effect of any intervention."
        ),
    }
