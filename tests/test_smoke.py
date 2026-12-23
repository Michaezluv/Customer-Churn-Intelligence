"""Smoke tests for database, features, playbooks, and trained artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


@pytest.fixture(scope="module")
def sample_df():
    from src.database import load_csv

    df = load_csv()
    assert len(df) > 1000
    return df


def test_database_build_and_sql(sample_df):
    from src.database import build_database, overview_kpis, run_query, run_sql_file

    db = build_database()
    assert db.exists()
    kpis = overview_kpis()
    assert kpis["n_customers"] > 0
    assert 0 < kpis["churn_rate_pct"] < 100
    tenure = run_query("SELECT * FROM v_tenure_buckets")
    assert not tenure.empty
    cohort = run_sql_file("cohort_retention.sql")
    assert "retention_pct" in cohort.columns


def test_domain_features_and_preprocessor(sample_df):
    from src.features import assign_personas, build_preprocessor, prepare_xy

    X, y = prepare_xy(sample_df.head(500))
    pre = build_preprocessor()
    Xt = pre.fit_transform(X, y)
    assert Xt.shape[0] == 500
    assert Xt.shape[1] > 20
    personas, _ = assign_personas(sample_df.head(800))
    assert set(personas["persona"].unique()) <= {
        "High-Value Loyalists",
        "At-Risk Newcomers",
        "Price-Sensitive Month-to-Month",
        "Dormant Low-Tier",
    }


def test_playbook_recommendation():
    from src.playbooks import recommend_playbook

    pb = recommend_playbook(
        [("num__is_month_to_month", 0.4), ("num__tenure", -0.2)],
        customer={"tenure": 3, "Contract": "Month-to-month", "MonthlyCharges": 90},
    )
    assert pb.name
    assert pb.actions


@pytest.mark.skipif(not (MODELS / "best_model.joblib").exists(), reason="models not trained")
def test_model_artifacts_predict(sample_df):
    import joblib

    model = joblib.load(MODELS / "best_model.joblib")
    from src.features import prepare_xy

    X, _ = prepare_xy(sample_df.head(20))
    proba = model.predict_proba(X)[:, 1]
    assert len(proba) == 20
    assert ((proba >= 0) & (proba <= 1)).all()


@pytest.mark.skipif(not (MODELS / "shap_explainer.joblib").exists(), reason="explainer missing")
def test_explainer_local(sample_df):
    import joblib

    from src.explainer import explain_customer
    from src.features import prepare_xy

    model = joblib.load(MODELS / "best_model.joblib")
    bundle = joblib.load(MODELS / "shap_explainer.joblib")
    X, _ = prepare_xy(sample_df.head(5))
    out = explain_customer(model, bundle, X.iloc[0], customer_id="test")
    assert 0 <= out["churn_probability"] <= 1
    assert "narrative" in out
    assert out["playbook"]["name"]
