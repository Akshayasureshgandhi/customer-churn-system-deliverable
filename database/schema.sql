-- Phase 17: PostgreSQL schema for the churn retention system.
-- Two tables: customers (reference attributes) and predictions
-- (one row per scored prediction, timestamped). Avoids duplicating
-- customer attributes inside every prediction row.

CREATE TABLE IF NOT EXISTS customers (
    customer_id         VARCHAR(20) PRIMARY KEY,
    monthlycharges       NUMERIC(10,2),
    totalcharges          NUMERIC(12,2),
    tenure               INTEGER,
    contract_type        VARCHAR(20),
    customer_satisfaction NUMERIC(4,2),
    created_at           TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS predictions (
    id                    BIGSERIAL PRIMARY KEY,
    customer_id           VARCHAR(20) NOT NULL REFERENCES customers(customer_id),
    churn_probability      NUMERIC(6,4) NOT NULL,
    risk_level             VARCHAR(10) NOT NULL,
    top_risk_factors       JSONB,
    protective_factors     JSONB,
    revenue_at_risk        NUMERIC(12,2),
    recommended_action     TEXT,
    model_name             VARCHAR(50),
    model_version          VARCHAR(20),
    predicted_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Fast lookups for the dashboard / API
CREATE INDEX IF NOT EXISTS idx_predictions_customer_id ON predictions (customer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_risk_level ON predictions (risk_level);
CREATE INDEX IF NOT EXISTS idx_predictions_predicted_at ON predictions (predicted_at DESC);

-- Latest prediction per customer, for quick dashboard/API reads
CREATE OR REPLACE VIEW latest_predictions AS
SELECT DISTINCT ON (customer_id) *
FROM predictions
ORDER BY customer_id, predicted_at DESC;
