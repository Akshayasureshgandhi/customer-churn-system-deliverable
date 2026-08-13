from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    customer_id: str
    features: Dict[str, float] = Field(
        ..., description="Feature name -> value, matching the model's trained feature list."
    )


class Factor(BaseModel):
    feature: str
    shap_value: float


class PredictResponse(BaseModel):
    customer_id: str
    churn_probability: float
    risk_level: str
    top_risk_factors: List[Factor]
    protective_factors: List[Factor]
    revenue_at_risk: float
    recommended_action: str


class WhatIfRequest(BaseModel):
    customer_id: str
    features: Dict[str, float]
    changes: Dict[str, float]


class ModelInfoResponse(BaseModel):
    model_name: str
    training_date: str
    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    threshold: float
    dataset_size: int
