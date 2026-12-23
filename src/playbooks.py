"""Retention playbooks mapped from SHAP drivers and customer context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Playbook:
    name: str
    trigger: str
    actions: list[str]
    expected_lift: str
    owner: str


PLAYBOOKS: dict[str, Playbook] = {
    "contract_lock": Playbook(
        name="Contract Lock-In Offer",
        trigger="Month-to-month contract + elevated churn risk",
        actions=[
            "Offer 12-month plan with 10–15% discount and fee waiver",
            "Highlight savings vs current month-to-month spend",
            "Follow up within 48h via preferred channel",
        ],
        expected_lift="15–25% relative retention lift on M2M high-risk",
        owner="Retention / Win-back",
    ),
    "payment_rescue": Playbook(
        name="Payment Friction Rescue",
        trigger="Electronic check / failed autopay patterns",
        actions=[
            "Migrate to autopay (card or bank) with one-time credit",
            "Send payment method update link with guided UX",
            "Flag billing team for courtesy review of recent invoices",
        ],
        expected_lift="10–18% relative retention lift",
        owner="Billing Ops",
    ),
    "fiber_support": Playbook(
        name="Fiber Experience Save",
        trigger="Fiber internet + service dissatisfaction drivers",
        actions=[
            "Proactive tech check / speed guarantee outreach",
            "Complimentary premium support for 90 days",
            "Offer modem upgrade or Wi-Fi extender if applicable",
        ],
        expected_lift="8–15% relative retention lift",
        owner="Care / Field Ops",
    ),
    "value_bundle": Playbook(
        name="Value Bundle Upsell-to-Save",
        trigger="High monthly charges with low service adoption",
        actions=[
            "Bundle TV/streaming or security at net-neutral price",
            "Demonstrate unit economics of bundled services",
            "Cap promotional price for first 6 months",
        ],
        expected_lift="12–20% relative retention lift on price-sensitive",
        owner="Product / Sales",
    ),
    "onboarding_nurture": Playbook(
        name="Newcomer Onboarding Nurture",
        trigger="Low tenure (<6 months) + high risk",
        actions=[
            "Assign success specialist for week-1 and week-4 check-ins",
            "Send usage tips tailored to subscribed services",
            "Early loyalty credit if engagement is low",
        ],
        expected_lift="20–30% relative retention lift on new cohorts",
        owner="Customer Success",
    ),
    "loyalty_protect": Playbook(
        name="High-Value Loyalty Protect",
        trigger="High CLV / long tenure with rising risk",
        actions=[
            "VIP loyalty perk (device credit or premium tier)",
            "Executive apology path if recent tickets exist",
            "Priority queue + dedicated callback number",
        ],
        expected_lift="Protects high CLV; 5–12% churn reduction",
        owner="Loyalty / CX",
    ),
    "generic_outreach": Playbook(
        name="Risk-Based Outreach",
        trigger="Elevated model score without a dominant driver",
        actions=[
            "Personalized save offer based on tenure and spend",
            "CSAT pulse survey + open ticket review",
            "Schedule callback within SLA for high-risk band",
        ],
        expected_lift="5–10% relative retention lift",
        owner="Retention",
    ),
}


FEATURE_TO_PLAYBOOK: dict[str, str] = {
    "Contract": "contract_lock",
    "is_month_to_month": "contract_lock",
    "is_month_to_month_high_charge": "contract_lock",
    "PaymentMethod": "payment_rescue",
    "is_electronic_check": "payment_rescue",
    "InternetService": "fiber_support",
    "is_fiber": "fiber_support",
    "MonthlyCharges": "value_bundle",
    "tenure_to_charges_ratio": "value_bundle",
    "service_adoption_count": "value_bundle",
    "avg_monthly_spend_diff": "value_bundle",
    "tenure": "onboarding_nurture",
    "is_new_customer": "onboarding_nurture",
    "clv_proxy": "loyalty_protect",
    "TotalCharges": "loyalty_protect",
}


def _normalize_feature(name: str) -> str:
    # SHAP / ColumnTransformer names like "num__tenure" or "cat__Contract_Month-to-month"
    base = name
    if "__" in base:
        base = base.split("__", 1)[1]
    if "_" in base and base.split("_")[0] in {
        "Contract",
        "PaymentMethod",
        "InternetService",
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "PaperlessBilling",
    }:
        return base.split("_")[0]
    # one-hot: Contract_Month-to-month
    for key in FEATURE_TO_PLAYBOOK:
        if base.startswith(key) or key in base:
            return key
    return base


def recommend_playbook(
    top_features: list[tuple[str, float]],
    customer: dict[str, Any] | None = None,
) -> Playbook:
    """Pick the best playbook from top SHAP drivers + customer context."""
    customer = customer or {}
    scores: dict[str, float] = {k: 0.0 for k in PLAYBOOKS}

    for feat, weight in top_features:
        key = _normalize_feature(feat)
        pb_key = FEATURE_TO_PLAYBOOK.get(key)
        if pb_key:
            scores[pb_key] += abs(float(weight))

    tenure = customer.get("tenure")
    contract = str(customer.get("Contract", ""))
    monthly = customer.get("MonthlyCharges")
    payment = str(customer.get("PaymentMethod", ""))

    if tenure is not None and int(tenure) <= 6:
        scores["onboarding_nurture"] += 0.5
    if "Month-to-month" in contract:
        scores["contract_lock"] += 0.4
    if monthly is not None and float(monthly) >= 80:
        scores["value_bundle"] += 0.25
        scores["loyalty_protect"] += 0.15
    if "Electronic check" in payment:
        scores["payment_rescue"] += 0.35
    if str(customer.get("InternetService", "")) == "Fiber optic":
        scores["fiber_support"] += 0.3

    best = max(scores, key=scores.get)
    if scores[best] <= 0:
        return PLAYBOOKS["generic_outreach"]
    return PLAYBOOKS[best]


def playbook_to_dict(pb: Playbook) -> dict[str, Any]:
    return {
        "name": pb.name,
        "trigger": pb.trigger,
        "actions": pb.actions,
        "expected_lift": pb.expected_lift,
        "owner": pb.owner,
    }


def next_best_action_text(pb: Playbook, risk_pct: float, customer_id: str | None = None) -> str:
    who = f"Customer {customer_id}" if customer_id else "This customer"
    first = pb.actions[0] if pb.actions else "Engage with a tailored retention offer"
    return (
        f"{who} is at {risk_pct:.0f}% churn risk. "
        f"Recommended playbook: **{pb.name}**. "
        f"Next best action: {first}."
    )
