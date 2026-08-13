"""
Phase 10: Risk classification.
Converts churn probability into a business-friendly Low/Medium/High label.
Thresholds are configurable (not hardcoded into calling code).
"""
from dataclasses import dataclass


@dataclass
class RiskThresholds:
    low_upper: float = 0.30
    medium_upper: float = 0.70


DEFAULT_THRESHOLDS = RiskThresholds()


def classify_risk(probability: float, thresholds: RiskThresholds = DEFAULT_THRESHOLDS) -> str:
    if probability <= thresholds.low_upper:
        return "Low"
    elif probability <= thresholds.medium_upper:
        return "Medium"
    else:
        return "High"
