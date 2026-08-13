# AI-Powered Customer Churn Prediction & Retention System

> An AI-powered proactive customer retention system that predicts which
> telecom customers are likely to churn, explains the reasons behind their
> risk, estimates potential revenue impact, and recommends targeted
> retention actions.

This is **not** just a churn prediction model. The value chain is:

```
PREDICT → EXPLAIN → QUANTIFY BUSINESS IMPACT → RECOMMEND ACTION → SIMULATE SCENARIOS → MONITOR IN PRODUCTION
```

All metrics below are **actual results** from training on the provided
dataset in this environment -- nothing is fabricated. Re-run
`src/models/train.py` to reproduce them.

---

## 1. Data Source

- Kaggle *Customer Churn Prediction Dataset* (~1,000,000 rows, 28 raw
  features): https://www.kaggle.com/datasets/isandeep06/customer-churn-prediction-dataset-1m
- The raw dataset was already cleaned and feature-engineered upstream into
  **`data/processed_churn.csv`** (1,000,000 rows × 43 columns), which this
  project treats as the ML-ready input. The upstream pipeline performed:
  duplicate handling, invalid/missing-value handling, categorical
  one-hot encoding (gender, education, marital status, contract type,
  payment method, paperless billing), feature engineering
  (`charge_per_service`, `avg_charge_per_tenure`, `complaint_rate`,
  `services_bundle_count`), and removal of raw identifier columns.

This project does **not** repeat that raw-data preprocessing. It picks up
at validation:

```
processed_churn.csv → validate schema → check missing values → check target
→ check class distribution → train/test split → model training
```

## 2. Data Validation (`src/validation/validate_data.py`)

```
Rows: 1,000,000  |  Columns: 43
Target column: churn
Duplicate rows: 0
Missing values: none
Infinite values: none
Zero-variance features: none
Target distribution: class 0 = 900,773 (90.08%), class 1 = 99,227 (9.92%)
Imbalance ratio: 9.08 : 1
```

## 3. Train / Test Split

Leakage-safe, stratified: 68% train / 12% validation / 20% test
(`random_state=42`). The validation split is carved out of the training
data for threshold tuning; the **test set is never touched** until final
evaluation. No scaling, resampling, or feature selection was fit on
anything but the training data.

- Train: 680,000 | Validation: 120,000 | Test: 200,000

## 4. Class Imbalance

Train-set imbalance ratio: 9.08:1. Given the size (680k rows), full-dataset
SMOTE was judged unnecessarily expensive and skipped. Cost-sensitive
weighting was used instead:

- Logistic Regression → `class_weight="balanced"`
- XGBoost → `scale_pos_weight=9.08`

## 5. Models

| Model | Purpose |
|---|---|
| Logistic Regression | Interpretable baseline |
| XGBoost | Primary production model (nonlinear, handles large tabular data) |

Both trained with `random_state=42`.

## 6. Actual Test-Set Results

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.1586 | 0.6403 | 0.2543 | 0.6849 | 0.2027 |
| **XGBoost** | 0.1588 | 0.6337 | 0.2540 | 0.6841 | 0.2040 |

**Final model: XGBoost**, selected on PR-AUC (the more informative metric
under this level of class imbalance). The two models perform almost
identically here -- the honest read is that the available features carry a
moderate, not strong, predictive signal for churn (ROC-AUC ~0.68). This is
reported as-is rather than tuned/cherry-picked to look better.

See `models/roc_curve.png`, `models/pr_curve.png`,
`models/confusion_matrix.png`, `models/classification_report.txt`,
`models/model_comparison.csv`.

### Business threshold analysis (validation set)

| Threshold | Precision | Recall | F1 | # Flagged |
|---|---|---|---|---|
| 0.30 | 0.1148 | 0.9312 | 0.2044 | 96,590 |
| 0.40 | 0.1331 | 0.8180 | 0.2290 | 73,170 |
| 0.50 | 0.1602 | 0.6349 | 0.2559 | 47,186 |
| **0.60** | **0.2028** | 0.3929 | **0.2675** | 23,067 |
| 0.70 | 0.2733 | 0.1681 | 0.2081 | 7,321 |

Business default threshold: **0.60** (best F1 on validation data; not
tuned on the test set). This is configurable in `models/model_metadata.json`.

## 7. Global Feature Importance (`models/feature_importance.csv`)

Top drivers, by XGBoost gain-based importance:

1. `contract_two_year`
2. `contract_one_year`
3. `customer_satisfaction`
4. `num_complaints`
5. `has_tech_support`
6. `num_service_calls`
7. `has_online_security`
8. `late_payments`
9. `complaint_rate`
10. `num_services`

**Interpretation caveat**: this is predictive importance, not causation.
"Contract type was an important predictor used by the model" -- not
"contract type causes churn."

## 8. Explainable AI (SHAP)

`src/explainability/shap_explainer.py` wraps a `shap.TreeExplainer` around
the final XGBoost model to explain **individual** predictions (as opposed
to the global importance above, which explains the model as a whole):

```json
{
  "churn_probability": 0.5537,
  "factors_increasing_risk": [
    {"feature": "contract_two_year", "shap_value": 0.2793},
    {"feature": "has_tech_support", "shap_value": 0.1603},
    ...
  ],
  "factors_decreasing_risk": [
    {"feature": "num_complaints", "shap_value": -0.104},
    ...
  ]
}
```

## 9. Risk Classification (`src/models/risk.py`)

```python
def classify_risk(probability):
    if probability <= 0.30: return "Low"
    elif probability <= 0.70: return "Medium"
    else: return "High"
```
Thresholds are configurable via `RiskThresholds`.

## 10. Revenue at Risk (`src/models/revenue.py`)

`monthlycharges` is the revenue field used (the processed dataset has no
separate lifetime-value field):

```
Expected Revenue At Risk = monthlycharges × churn_probability
```

Portfolio-wide, from batch-scoring all 1,000,000 customers
(`src/models/batch_score.py`, `models/portfolio_summary.json`):

| Metric | Value |
|---|---|
| Total customers | 1,000,000 |
| High risk | 60,678 |
| Medium risk | 745,100 |
| Low risk | 194,222 |
| Actual churn rate | 9.92% |
| Total expected revenue at risk | $38,858,767.53 |
| High-risk revenue at risk | $3,877,613.76 |
| Medium-risk revenue at risk | $30,746,088.27 |

## 11. Retention Recommendation Engine (`src/recommendations/engine.py`)

Kept **separate** from the ML model on purpose:

```
Customer Data → ML Model → Churn Probability → Risk Level
             → Recommendation Engine → Retention Action
```

Rule examples: high risk + high charges → discount/plan review; high risk +
frequent complaints → priority support; high risk + low usage → cheaper
plan; high risk + short tenure → onboarding/loyalty offer; medium risk →
engagement campaign; low risk → no immediate action. Recommendations are
business heuristics, not a guarantee of preventing churn.

## 12. What-If Simulator (`src/models/whatif.py`, API `/what-if`, dashboard tab)

Modify a customer's attributes and re-score with the same model. Labeled
**"Scenario Simulation"** everywhere it's shown -- this is the model's
prediction under a hypothetical input, not a causal estimate of what an
intervention would do to a real customer.

## 13. Streamlit Dashboard (`dashboard/app.py`)

Run: `streamlit run dashboard/app.py`

Tabs: Executive Overview · Customer Risk (ID search + SHAP + recommendation)
· Customer Segmentation (Low/Med/High filtering) · Analytics (churn by
tenure/billing/usage/satisfaction/complaints, global importance, ROC/PR/
confusion matrix) · What-If Simulator · Business Impact (revenue at risk,
action distribution, threshold trade-off) · Model Insights (feature
importance, model comparison, full classification report).

## 14. FastAPI Backend (`api/main.py`)

Run: `uvicorn api.main:app --reload --port 8000`

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness + model-loaded check |
| `GET /model-info` | Model metadata and validation metrics |
| `POST /predict` | Full prediction: probability, risk, SHAP factors, revenue at risk, recommendation |
| `POST /what-if` | Scenario simulation |
| `GET /customer/{id}` | Lookup a stored prediction (requires a running Postgres seeded via `database/seed_from_scored.py`) |
| `GET /metrics` | Prometheus metrics |

The model, feature list, and SHAP explainer are loaded **once** at startup
(`api/dependencies.py`), not per-request. Verified with a real request in
this environment:

```
POST /predict {"customer_id": "CUST-000042", "features": {...}}
→ 200 {"churn_probability": 0.5537, "risk_level": "Medium",
       "revenue_at_risk": 33.59,
       "recommended_action": "Enroll in a targeted engagement campaign / offer", ...}
```

## 15. Database (PostgreSQL)

Schema: `database/schema.sql` (also `database/models.py` as SQLAlchemy ORM).

- `customers` -- reference attributes, one row per customer
- `predictions` -- one row per scored prediction (risk level, probability,
  SHAP factors as JSONB, revenue at risk, recommended action, timestamp),
  indexed on `customer_id`, `risk_level`, `predicted_at`
- `latest_predictions` view -- latest prediction per customer

Seed from a batch-scoring run: `python database/seed_from_scored.py`
(requires `DATABASE_URL` pointing at a live Postgres instance, e.g. from
`docker-compose up postgres`).

## 16. 1-Million-Row Optimization

- `src/features/optimize_memory.py` downcasts numeric dtypes:
  **344.0 MB → 85.0 MB (75.3% reduction)** on this dataset.
- Data load: ~6.3s for 1M rows.
- Model training: Logistic Regression ~2.0s, XGBoost ~17.2s.
- **Batch inference**: 1,000,000 rows scored in **1.45s** (~691,000
  rows/sec) via a single vectorized `predict_proba` call
  (`src/models/batch_score.py`), not row-by-row.
- Scales beyond 1M rows by: chunked/streaming CSV reads if it no longer
  fits in memory, moving batch scoring to a distributed engine (Spark/Dask)
  at higher volume, and keeping the API's per-request inference O(1) since
  the model is loaded once and a single row is cheap to score.

## 17. Docker & Deployment

`docker-compose.yml` runs: `postgres`, `api` (FastAPI), `dashboard`
(Streamlit), `prometheus`, `grafana`. Build once with the shared
`Dockerfile`; each service overrides its `command`.

```bash
docker compose up --build
# API: http://localhost:8000  Dashboard: http://localhost:8501
# Prometheus: http://localhost:9090  Grafana: http://localhost:3000
```

### CI/CD (`.github/workflows/ci-cd.yml`)

```
GitHub → GitHub Actions (pytest) → Docker build → push to Azure Container
Registry → deploy to Azure Container Apps
```

**Status: pipeline is written and documented, not executed against a real
Azure subscription in this environment.** It needs these repo secrets to
run: `ACR_LOGIN_SERVER`, `ACR_USERNAME`, `ACR_PASSWORD`,
`AZURE_CREDENTIALS`, `AZURE_RESOURCE_GROUP`, `ACR_NAME`.

### Azure Architecture (target)

```
Users → Streamlit/Frontend → FastAPI → XGBoost Model → PostgreSQL
GitHub → GitHub Actions → Docker → Azure Container Registry
       → Azure Container Apps → Azure Database for PostgreSQL
```

Scalability: Container Apps scale FastAPI/Streamlit replicas independently
based on load; the model is stateless per-replica (loaded once at startup)
so horizontal scaling is straightforward; Azure Database for PostgreSQL
Flexible Server scales storage/compute separately from the app tier.

## 18. Monitoring

See `monitoring/README.md`. Prometheus scrapes `/metrics` from the API
(request count, latency, error count, prediction count); Grafana is
pre-provisioned with the Prometheus datasource. ML-specific monitoring
(feature/prediction/churn-rate drift, performance degradation, data
quality, retraining triggers) is **documented but not automated** in this
build -- see that file for the design.

## 19. Testing

`pytest tests/` -- **24/24 passing** in this environment. Covers data
validation, preprocessing/feature-list compatibility, model loading and
valid probability outputs, risk classification boundaries, recommendation
rule coverage, revenue-at-risk math, and the `/predict` and `/health` API
endpoints (including a 422 on missing features).

## 20. Security

No secrets are hardcoded. `.env.example` documents the required environment
variables (`DATABASE_URL`, Postgres credentials, ports); copy it to `.env`
and do not commit the real file. Azure/CI credentials live only as GitHub
Actions secrets.

## 21. Project Structure

```
customer-churn-system/
├── data/processed_churn.csv
├── src/
│   ├── validation/validate_data.py
│   ├── features/optimize_memory.py
│   ├── models/{train.py, risk.py, revenue.py, whatif.py, batch_score.py}
│   ├── explainability/shap_explainer.py
│   └── recommendations/engine.py
├── api/{main.py, schemas.py, dependencies.py}
├── dashboard/app.py
├── database/{schema.sql, models.py, seed_from_scored.py}
├── models/  (final_model.pkl, feature_importance.csv, model_metrics.json,
│             model_metadata.json, scored_customers.parquet, charts...)
├── monitoring/{prometheus.yml, grafana/, README.md}
├── tests/test_pipeline.py
├── Dockerfile, docker-compose.yml, requirements.txt, .env.example
└── .github/workflows/ci-cd.yml
```

## 22. Reproducing Everything

```bash
pip install -r requirements.txt
python src/validation/validate_data.py     # Phase 1
python src/models/train.py                  # Phases 2-8, 11
python src/models/batch_score.py            # Phase 19 batch inference
pytest tests/ -v                             # Phase 25
uvicorn api.main:app --port 8000             # Phase 16
streamlit run dashboard/app.py               # Phase 15
```

## 23. Eight-Member Team Breakdown

| # | Member | Owns | Key files |
|---|---|---|---|
| 1 | Problem + Architecture | Business problem, end-to-end system architecture | This README §1, §21 |
| 2 | Data Engineering | Kaggle dataset, 1M-row handling, memory optimization, validation | `src/validation/`, `src/features/optimize_memory.py` |
| 3 | Data Preprocessing | Upstream cleaning/encoding that produced `processed_churn.csv` (not redone here) | §1, §2 |
| 4 | Feature Engineering + EDA | Engineered features, churn patterns, distributions | Dashboard "Analytics" tab |
| 5 | Machine Learning | Split, LogReg baseline, XGBoost, imbalance handling, metrics, threshold tuning, model selection | `src/models/train.py` |
| 6 | XAI + Recommendations | Global importance, SHAP, per-customer explanations, recommendation rules | `src/explainability/`, `src/recommendations/` |
| 7 | Backend + Dashboard | FastAPI, Streamlit, PostgreSQL, endpoints, what-if simulator | `api/`, `dashboard/`, `database/` |
| 8 | Cloud + DevOps + Monitoring | Docker, GitHub Actions, ACR, Azure Container Apps, Postgres cloud, Prometheus/Grafana, scalability | `Dockerfile`, `docker-compose.yml`, `.github/workflows/`, `monitoring/` |

## 24. Known Limitations (stated honestly, not hidden)

- Predictive signal is moderate (ROC-AUC ≈ 0.68); this is the actual result
  on this dataset, not a tuning failure being glossed over.
- `/customer/{id}` requires a live, seeded Postgres instance -- it returns
  `501` in a standalone demo run without one.
- CI/CD and Azure deployment are fully specified but unexecuted here (no
  Azure subscription in this environment).
- ML drift/retraining monitoring is designed in `monitoring/README.md` but
  not wired up as a running job.
#   c u s t o m e r - c h u r n - s y s t e m - d e l i v e r a b l e  
 