"""
Phase 19: Batch inference over the full ~1M customer dataset.

Scores every customer once, in a single vectorized batch call (not row by
row), and writes a scored_customers.parquet artifact used by the dashboard,
the demo /customer/{id} lookups, and PostgreSQL seeding.

Run:
    python src/models/batch_score.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.risk import classify_risk  # noqa: E402
from src.models.revenue import revenue_at_risk, REVENUE_FIELD  # noqa: E402
from src.recommendations.engine import recommend_action  # noqa: E402

MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "processed_churn.csv"


def main():
    t0 = time.time()
    model = joblib.load(MODELS_DIR / "final_model.pkl")
    feature_list = json.loads((MODELS_DIR / "feature_list.json").read_text())
    df = pd.read_csv(DATA_PATH)
    load_time = time.time() - t0

    t0 = time.time()
    proba = model.predict_proba(df[feature_list])[:, 1]
    inference_time = time.time() - t0
    print(f"[batch_score] loaded in {load_time:.2f}s, "
          f"scored {len(df):,} rows in {inference_time:.2f}s "
          f"({len(df) / inference_time:,.0f} rows/sec)")

    out = pd.DataFrame({
        "customer_id": [f"CUST-{i:07d}" for i in range(len(df))],
        "churn_probability": proba.round(4),
    })
    out["risk_level"] = out["churn_probability"].apply(classify_risk)
    out["revenue_at_risk"] = (df[REVENUE_FIELD].to_numpy() * proba).round(2)
    out["monthlycharges"] = df[REVENUE_FIELD]
    out["actual_churn"] = df["churn"].to_numpy()

    # Vectorized recommendation: apply row-wise only on the small set of
    # columns the rule engine actually looks at (still a full-dataset pass,
    # not row-by-row model inference).
    rule_cols = ["monthlycharges", "num_complaints", "avg_monthly_gb", "tenure",
                 "customer_satisfaction"]
    rule_df = df[rule_cols].copy()
    rule_df["risk_level"] = out["risk_level"]
    out["recommended_action"] = rule_df.to_dict("records")
    out["recommended_action"] = out["recommended_action"].apply(recommend_action)

    out.to_parquet(MODELS_DIR / "scored_customers.parquet", index=False)
    print(f"[batch_score] saved scored_customers.parquet ({len(out):,} rows)")

    summary = {
        "total_customers": int(len(out)),
        "high_risk": int((out.risk_level == "High").sum()),
        "medium_risk": int((out.risk_level == "Medium").sum()),
        "low_risk": int((out.risk_level == "Low").sum()),
        "overall_churn_rate_actual": round(float(df["churn"].mean()), 4),
        "mean_predicted_churn_probability": round(float(proba.mean()), 4),
        "total_expected_revenue_at_risk": round(float(out.revenue_at_risk.sum()), 2),
        "high_risk_revenue_at_risk": round(
            float(out.loc[out.risk_level == "High", "revenue_at_risk"].sum()), 2),
        "medium_risk_revenue_at_risk": round(
            float(out.loc[out.risk_level == "Medium", "revenue_at_risk"].sum()), 2),
        "inference_rows_per_sec": round(len(df) / inference_time, 1),
        "inference_total_seconds": round(inference_time, 3),
    }
    with open(MODELS_DIR / "portfolio_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
