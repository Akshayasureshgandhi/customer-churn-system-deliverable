"""
Phase 27: Quick demo mechanism -- pulls one Low, one Medium, and one High
risk customer from the already-scored portfolio so judges/reviewers can
test the system in seconds without hunting for interesting rows.

Run:
    python src/models/demo_samples.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"


def main():
    scored = pd.read_parquet(MODELS_DIR / "scored_customers.parquet")
    samples = {}
    for level in ["Low", "Medium", "High"]:
        subset = scored[scored.risk_level == level]
        row = subset.iloc[len(subset) // 2]  # a representative, not extreme, example
        samples[level] = {
            "customer_id": row.customer_id,
            "churn_probability": float(row.churn_probability),
            "revenue_at_risk": float(row.revenue_at_risk),
            "recommended_action": row.recommended_action,
        }
    out_path = MODELS_DIR / "demo_samples.json"
    out_path.write_text(json.dumps(samples, indent=2))
    print(json.dumps(samples, indent=2))
    print(f"\nSaved to {out_path}")
    print("Try these customer_id values in the Streamlit 'Customer Risk' or "
          "'What-If Simulator' tabs, or via GET /customer/{id} once Postgres is seeded.")


if __name__ == "__main__":
    main()
