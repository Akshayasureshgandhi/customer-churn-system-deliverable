"""
Phase 12: Revenue at risk calculation.

Revenue field used: `monthlycharges` (the processed dataset does not carry a
separate "customer lifetime value" or "annual contract value" field, so
monthly recurring revenue is the documented proxy for revenue exposure).

    Expected Revenue At Risk = monthlycharges * churn_probability
"""
import pandas as pd

REVENUE_FIELD = "monthlycharges"


def revenue_at_risk(monthly_charge: float, churn_probability: float) -> float:
    return round(float(monthly_charge) * float(churn_probability), 2)


def portfolio_revenue_summary(df: pd.DataFrame, churn_proba: "pd.Series", risk_labels: "pd.Series") -> dict:
    """
    df must contain REVENUE_FIELD. churn_proba and risk_labels are aligned
    Series (same index/order as df).
    """
    rar = df[REVENUE_FIELD].to_numpy() * churn_proba.to_numpy()
    total = float(rar.sum())
    high_mask = (risk_labels == "High").to_numpy()
    medium_mask = (risk_labels == "Medium").to_numpy()
    return {
        "revenue_field_used": REVENUE_FIELD,
        "total_expected_revenue_at_risk": round(total, 2),
        "high_risk_revenue_at_risk": round(float(rar[high_mask].sum()), 2),
        "medium_risk_revenue_at_risk": round(float(rar[medium_mask].sum()), 2),
    }
