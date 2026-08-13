"""
Phase 13: Rule-based Retention Recommendation Engine.

Deliberately kept SEPARATE from the ML model. The model only produces a
churn probability; this module turns that probability (+ a few raw customer
attributes) into a human-readable retention action.

These are business heuristics, not guarantees -- recommendations are
suggestions for a retention team to act on, not a promise that acting on
them will prevent churn.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RecommendationRule:
    name: str
    condition: "callable"
    action: str
    priority: int  # lower = higher priority


def default_rules():
    return [
        RecommendationRule(
            name="high_risk_high_charges",
            condition=lambda c: c["risk_level"] == "High" and c.get("monthlycharges", 0) > 80,
            action="Offer a personalized discount or plan review",
            priority=1,
        ),
        RecommendationRule(
            name="high_risk_frequent_complaints",
            condition=lambda c: c["risk_level"] == "High" and c.get("num_complaints", 0) >= 2,
            action="Escalate to priority customer support",
            priority=1,
        ),
        RecommendationRule(
            name="high_risk_low_usage",
            condition=lambda c: c["risk_level"] == "High" and c.get("avg_monthly_gb", 999) < 20,
            action="Recommend a suitable lower-cost plan",
            priority=2,
        ),
        RecommendationRule(
            name="high_risk_short_tenure",
            condition=lambda c: c["risk_level"] == "High" and c.get("tenure", 999) <= 6,
            action="Send an onboarding check-in and loyalty offer",
            priority=2,
        ),
        RecommendationRule(
            name="high_risk_poor_satisfaction",
            condition=lambda c: c["risk_level"] == "High" and c.get("customer_satisfaction", 10) <= 5,
            action="Trigger a customer-success intervention call",
            priority=1,
        ),
        RecommendationRule(
            name="high_risk_default",
            condition=lambda c: c["risk_level"] == "High",
            action="Flag for proactive retention outreach",
            priority=3,
        ),
        RecommendationRule(
            name="medium_risk_default",
            condition=lambda c: c["risk_level"] == "Medium",
            action="Enroll in a targeted engagement campaign / offer",
            priority=4,
        ),
        RecommendationRule(
            name="low_risk_default",
            condition=lambda c: c["risk_level"] == "Low",
            action="No immediate intervention -- continue regular engagement",
            priority=5,
        ),
    ]


def recommend_action(customer: dict, rules=None) -> str:
    """
    customer: dict with at least 'risk_level' and any of the raw attributes
    referenced in the rule conditions (monthlycharges, num_complaints,
    avg_monthly_gb, tenure, customer_satisfaction).
    """
    rules = rules or default_rules()
    matched = [r for r in rules if r.condition(customer)]
    if not matched:
        return "No specific rule matched -- default to standard engagement."
    best = sorted(matched, key=lambda r: r.priority)[0]
    return best.action
