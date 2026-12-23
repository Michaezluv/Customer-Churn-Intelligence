"""SHAP explainability: global + local plain-English narratives."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.playbooks import next_best_action_text, playbook_to_dict, recommend_playbook

FRIENDLY_NAMES: dict[str, str] = {
    "tenure": "customer tenure (months)",
    "MonthlyCharges": "monthly charges",
    "TotalCharges": "lifetime charges",
    "SeniorCitizen": "senior citizen status",
    "tenure_to_charges_ratio": "tenure relative to monthly spend",
    "service_adoption_count": "number of adopted services",
    "is_month_to_month_high_charge": "month-to-month with high charges",
    "avg_monthly_spend_diff": "gap between current and historical monthly spend",
    "is_month_to_month": "month-to-month contract",
    "is_electronic_check": "electronic check payment",
    "is_fiber": "fiber optic internet",
    "is_new_customer": "new-customer window (≤6 months)",
    "clv_proxy": "estimated customer lifetime value",
    "has_streaming": "streaming services",
    "has_security_suite": "security + backup suite",
    "Contract": "contract type",
    "PaymentMethod": "payment method",
    "InternetService": "internet service",
    "PaperlessBilling": "paperless billing",
    "OnlineSecurity": "online security add-on",
    "TechSupport": "tech support add-on",
    "Partner": "partner household",
    "Dependents": "dependents",
    "gender": "gender",
}


def _friendly(feature: str) -> str:
    raw = feature
    if "__" in raw:
        raw = raw.split("__", 1)[1]
    # One-hot: Contract_Month-to-month
    for key, label in FRIENDLY_NAMES.items():
        if raw == key or raw.startswith(key + "_"):
            if "_" in raw and raw != key:
                level = raw[len(key) + 1 :]
                return f"{label} = {level}"
            return label
    return raw.replace("_", " ")


def build_shap_explainer(model: Any, background: np.ndarray, feature_names: list[str] | None = None):
    """TreeExplainer for tree models; LinearExplainer / Kernel fallback otherwise."""
    name = type(model).__name__.lower()
    if any(k in name for k in ("xgb", "forest", "tree", "boost", "lgbm", "catboost")):
        explainer = shap.TreeExplainer(model)
    elif "logistic" in name or "linear" in name:
        explainer = shap.LinearExplainer(model, background)
    else:
        explainer = shap.Explainer(model.predict_proba, background)
    explainer.feature_names = feature_names
    return explainer


def save_explainer_bundle(
    explainer: Any,
    feature_names: list[str],
    global_importance: pd.DataFrame,
    path: Path | str,
) -> Path:
    path = Path(path)
    bundle = {
        "explainer": explainer,
        "feature_names": feature_names,
        "global_importance": global_importance,
    }
    joblib.dump(bundle, path)
    return path


def load_explainer_bundle(path: Path | str) -> dict[str, Any]:
    return joblib.load(path)


def local_shap_contributions(
    explainer: Any,
    x_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 8,
) -> pd.DataFrame:
    if x_row.ndim == 1:
        x_row = x_row.reshape(1, -1)
    values = explainer.shap_values(x_row)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values).reshape(-1)
    base = getattr(explainer, "expected_value", 0.0)
    if isinstance(base, (list, np.ndarray)):
        base = float(np.asarray(base).reshape(-1)[-1])
    else:
        base = float(base)

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "shap_value": values,
            "abs_shap": np.abs(values),
            "direction": np.where(values > 0, "increases risk", "decreases risk"),
        }
    ).sort_values("abs_shap", ascending=False)
    df["friendly_name"] = df["feature"].map(_friendly)
    df["base_value"] = base
    return df.head(top_k).reset_index(drop=True)


def plain_english_explanation(contrib: pd.DataFrame, probability: float, top_k: int = 5) -> str:
    lines = [
        f"Predicted churn risk is **{probability * 100:.1f}%**.",
        "Top drivers for this customer:",
    ]
    for _, row in contrib.head(top_k).iterrows():
        impact = "raises" if row["shap_value"] > 0 else "lowers"
        lines.append(
            f"- **{_friendly(row['feature'])}** {impact} risk "
            f"(SHAP {row['shap_value']:+.3f})."
        )
    return "\n".join(lines)


def explain_customer(
    model_pipeline: Any,
    explainer_bundle: dict[str, Any],
    customer_row: pd.Series | dict[str, Any],
    customer_id: str | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """End-to-end local explanation + playbook recommendation."""
    if isinstance(customer_row, dict):
        customer_df = pd.DataFrame([customer_row])
        customer = customer_row
    else:
        customer_df = customer_row.to_frame().T
        customer = customer_row.to_dict()

    # Support both nested "pre" pipelines and flat domain/columns steps
    if "pre" in getattr(model_pipeline, "named_steps", {}):
        x_t = model_pipeline.named_steps["pre"].transform(customer_df)
        clf = model_pipeline.named_steps["clf"]
        prob = float(clf.predict_proba(x_t)[0, 1])
    else:
        # imblearn pipeline with SMOTE — predict_proba skips sampler
        prob = float(model_pipeline.predict_proba(customer_df)[0, 1])
        x_t = model_pipeline.named_steps["columns"].transform(
            model_pipeline.named_steps["domain"].transform(customer_df)
        )
        clf = model_pipeline.named_steps["clf"]

    feature_names = explainer_bundle["feature_names"]
    explainer = explainer_bundle["explainer"]
    contrib = local_shap_contributions(explainer, x_t, feature_names, top_k=top_k)
    narrative = plain_english_explanation(contrib, prob, top_k=min(5, top_k))
    top_feats = list(zip(contrib["feature"].tolist(), contrib["shap_value"].tolist()))
    playbook = recommend_playbook(top_feats, customer=customer)
    nba = next_best_action_text(playbook, risk_pct=prob * 100, customer_id=customer_id)

    return {
        "customer_id": customer_id,
        "churn_probability": prob,
        "contributions": contrib,
        "narrative": narrative,
        "playbook": playbook_to_dict(playbook),
        "next_best_action": nba,
        "global_importance": explainer_bundle.get("global_importance"),
    }


def what_if_probability(
    model_pipeline: Any,
    customer_row: pd.Series | dict[str, Any],
    overrides: dict[str, Any],
) -> dict[str, float]:
    """Score baseline vs scenario after feature overrides."""
    if isinstance(customer_row, dict):
        base = pd.DataFrame([customer_row])
    else:
        base = customer_row.to_frame().T.copy()
    scenario = base.copy()
    for k, v in overrides.items():
        scenario.iloc[0, scenario.columns.get_loc(k)] = v

    # Drop target cols if present
    for col in ("Churn", "ChurnFlag", "churn_probability", "persona", "persona_id"):
        if col in base.columns:
            base = base.drop(columns=[col])
        if col in scenario.columns:
            scenario = scenario.drop(columns=[col])

    p0 = float(model_pipeline.predict_proba(base)[0, 1])
    p1 = float(model_pipeline.predict_proba(scenario)[0, 1])
    return {
        "baseline_probability": p0,
        "scenario_probability": p1,
        "delta": p1 - p0,
    }
