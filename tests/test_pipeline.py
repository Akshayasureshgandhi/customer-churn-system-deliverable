import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.validation.validate_data import load_data, detect_target, validate, DATA_PATH  # noqa: E402
from src.models.risk import classify_risk, RiskThresholds  # noqa: E402
from src.models.revenue import revenue_at_risk, REVENUE_FIELD  # noqa: E402
from src.recommendations.engine import recommend_action, default_rules  # noqa: E402

MODELS_DIR = ROOT / "models"


@pytest.fixture(scope="module")
def sample_df():
    return pd.read_csv(DATA_PATH, nrows=2000)


@pytest.fixture(scope="module")
def feature_list():
    return json.loads((MODELS_DIR / "feature_list.json").read_text())


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODELS_DIR / "final_model.pkl")


# ---------------------------------------------------------------- validation
def test_data_loads(sample_df):
    assert len(sample_df) == 2000
    assert "churn" in sample_df.columns


def test_target_detection(sample_df):
    assert detect_target(sample_df) == "churn"


def test_validation_report_structure(sample_df):
    report = validate(sample_df, "churn")
    assert report["shape"]["rows"] == 2000
    assert set(report["target_distribution"].keys()) <= {"0", "1"}
    assert "imbalance_ratio" in report


def test_no_missing_values_in_processed_data(sample_df):
    assert sample_df.isna().sum().sum() == 0


# ---------------------------------------------------------------- preprocessing compat
def test_feature_list_matches_dataset_columns(sample_df, feature_list):
    for col in feature_list:
        assert col in sample_df.columns, f"{col} missing from processed dataset"


def test_no_target_leak_in_feature_list(feature_list):
    assert "churn" not in feature_list


# ---------------------------------------------------------------- model loading
def test_model_loads(model):
    assert model is not None
    assert hasattr(model, "predict_proba")


def test_model_predicts_valid_probabilities(model, sample_df, feature_list):
    proba = model.predict_proba(sample_df[feature_list].head(50))[:, 1]
    assert len(proba) == 50
    assert (proba >= 0).all() and (proba <= 1).all()


def test_model_metadata_has_required_fields():
    meta = json.loads((MODELS_DIR / "model_metadata.json").read_text())
    for key in ["model_name", "training_date", "feature_list", "random_seed",
                "threshold", "roc_auc", "pr_auc", "precision", "recall", "f1",
                "dataset_size"]:
        assert key in meta


# ---------------------------------------------------------------- risk classification
@pytest.mark.parametrize("proba,expected", [
    (0.0, "Low"), (0.30, "Low"), (0.31, "Medium"),
    (0.70, "Medium"), (0.71, "High"), (1.0, "High"),
])
def test_classify_risk_boundaries(proba, expected):
    assert classify_risk(proba) == expected


def test_classify_risk_custom_thresholds():
    custom = RiskThresholds(low_upper=0.2, medium_upper=0.5)
    assert classify_risk(0.25, custom) == "Medium"
    assert classify_risk(0.6, custom) == "High"


# ---------------------------------------------------------------- recommendation rules
def test_recommend_action_high_risk_high_charges():
    action = recommend_action({"risk_level": "High", "monthlycharges": 120})
    assert "discount" in action.lower() or "plan review" in action.lower()


def test_recommend_action_low_risk():
    action = recommend_action({"risk_level": "Low"})
    assert "no immediate intervention" in action.lower()


def test_default_rules_cover_all_risk_levels():
    rules = default_rules()
    conditions_met = {
        "High": any(r.condition({"risk_level": "High"}) for r in rules),
        "Medium": any(r.condition({"risk_level": "Medium"}) for r in rules),
        "Low": any(r.condition({"risk_level": "Low"}) for r in rules),
    }
    assert all(conditions_met.values())


# ---------------------------------------------------------------- revenue at risk
def test_revenue_at_risk_calculation():
    assert revenue_at_risk(100.0, 0.5) == 50.0
    assert revenue_at_risk(0.0, 0.9) == 0.0


def test_revenue_field_is_documented():
    assert REVENUE_FIELD == "monthlycharges"


# ---------------------------------------------------------------- prediction endpoint
def test_predict_endpoint_returns_expected_shape(sample_df, feature_list):
    from fastapi.testclient import TestClient
    from api.main import app

    with TestClient(app) as client:
        row = sample_df.iloc[0][feature_list].to_dict()
        resp = client.post("/predict", json={"customer_id": "CUST-TEST-001", "features": row})
        assert resp.status_code == 200
        body = resp.json()
        for key in ["customer_id", "churn_probability", "risk_level",
                    "top_risk_factors", "protective_factors",
                    "revenue_at_risk", "recommended_action"]:
            assert key in body
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["risk_level"] in {"Low", "Medium", "High"}


def test_predict_endpoint_missing_feature_returns_422(sample_df, feature_list):
    from fastapi.testclient import TestClient
    from api.main import app

    with TestClient(app) as client:
        row = sample_df.iloc[0][feature_list].to_dict()
        row.pop(feature_list[0])
        resp = client.post("/predict", json={"customer_id": "CUST-TEST-002", "features": row})
        assert resp.status_code == 422


def test_health_endpoint():
    from fastapi.testclient import TestClient
    from api.main import app

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["model_loaded"] is True
