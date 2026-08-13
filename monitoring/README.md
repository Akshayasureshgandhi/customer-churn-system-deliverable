# Monitoring

## Application metrics (Prometheus + Grafana)

`api/main.py` exposes `/metrics` via `prometheus_client` with:

- `api_request_count{endpoint,status}` -- request count
- `api_request_latency_seconds{endpoint}` -- request latency histogram
- `api_error_count{endpoint}` -- error count
- `prediction_count_total` -- total predictions served

Prometheus scrapes `api:8000/metrics` every 15s (see `prometheus.yml`).
Grafana is provisioned with the Prometheus datasource (`grafana/datasources.yml`);
build a dashboard on top of the metrics above for request volume, p95 latency,
error rate, and prediction throughput.

## ML monitoring (not yet automated in this hackathon build)

These are documented as the next steps for a production deployment, not
implemented as running jobs here:

- **Feature drift**: compare the distribution of each incoming feature
  against the training distribution (e.g. population stability index or
  Kolmogorov-Smirnov test) on a rolling window of scored requests.
- **Prediction drift**: track the distribution of `churn_probability` over
  time; a sudden shift can indicate upstream data changes.
- **Churn-rate drift**: compare the realized churn rate (once outcomes are
  known) against the model's predicted rate for the same cohort.
- **Model performance degradation**: recompute ROC-AUC/PR-AUC/F1 once ground
  truth is available for a cohort, and alert if they fall below the
  validation-time baseline in `models/model_metadata.json`.
- **Data quality issues**: schema checks (column presence/types), missing
  value rate, and out-of-range value checks on each incoming batch.

**Retraining trigger**: if feature drift, prediction drift, or performance
degradation exceed a configured threshold (e.g. PSI > 0.2, or PR-AUC drops
more than 5% relative to baseline) for N consecutive monitoring windows, an
alert should page the ML team and open a retraining ticket/pipeline run
rather than retrain automatically without review.
