"""
Loads models/scored_customers.parquet (produced by src/models/batch_score.py)
into PostgreSQL. Requires a running Postgres instance reachable via
DATABASE_URL (see .env.example / docker-compose.yml).

Run:
    python database/seed_from_scored.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from database.models import Customer, Prediction, get_engine, get_session_factory, init_db  # noqa: E402

BATCH_SIZE = 5000


def main():
    init_db()
    engine = get_engine()
    Session = get_session_factory(engine)

    scored = pd.read_parquet(ROOT / "models" / "scored_customers.parquet")

    with Session() as session:
        for start in range(0, len(scored), BATCH_SIZE):
            chunk = scored.iloc[start:start + BATCH_SIZE]
            customers = [
                Customer(
                    customer_id=row.customer_id,
                    monthlycharges=row.monthlycharges,
                )
                for row in chunk.itertuples()
            ]
            predictions = [
                Prediction(
                    customer_id=row.customer_id,
                    churn_probability=row.churn_probability,
                    risk_level=row.risk_level,
                    revenue_at_risk=row.revenue_at_risk,
                    recommended_action=row.recommended_action,
                    model_name="XGBoost",
                )
                for row in chunk.itertuples()
            ]
            session.bulk_save_objects(customers)
            session.bulk_save_objects(predictions)
            session.commit()
            print(f"[seed] committed rows {start}-{start+len(chunk)}")

    print("[seed] done.")


if __name__ == "__main__":
    main()
