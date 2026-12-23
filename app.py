"""Customer Churn Prediction & Customer Intelligence System — Streamlit app."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.database import ensure_database, overview_kpis, run_query
from src.explainer import explain_customer, what_if_probability
from src.features import PERSONA_LABELS

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

st.set_page_config(
    page_title="Lucidly · Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');

:root {
  --bg: #0b1220;
  --panel: #121a2b;
  --panel-2: #182338;
  --ink: #e8eef9;
  --muted: #9aabc4;
  --accent: #3ecf8e;
  --accent-2: #5b8cff;
  --warn: #f0a05a;
  --danger: #ef6b6b;
  --line: rgba(255,255,255,0.08);
}

.stApp {
  background:
    radial-gradient(1200px 600px at 10% -10%, rgba(59,140,255,0.18), transparent 55%),
    radial-gradient(900px 500px at 90% 0%, rgba(62,207,142,0.12), transparent 50%),
    linear-gradient(180deg, #0b1220 0%, #0e1626 100%);
  color: var(--ink);
  font-family: 'DM Sans', sans-serif;
}

h1, h2, h3, .brand-title {
  font-family: 'Fraunces', Georgia, serif !important;
  letter-spacing: -0.02em;
}

.block-container { padding-top: 1.2rem; max-width: 1280px; }

div[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d1524 0%, #101a2c 100%);
  border-right: 1px solid var(--line);
}

.brand-wrap {
  padding: 0.4rem 0 1rem 0;
  border-bottom: 1px solid var(--line);
  margin-bottom: 1rem;
}
.brand-title {
  font-size: 1.55rem;
  font-weight: 700;
  margin: 0;
  background: linear-gradient(90deg, #e8eef9, #3ecf8e);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.brand-sub { color: var(--muted); font-size: 0.85rem; margin-top: 0.2rem; }

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 0.85rem;
  margin: 0.5rem 0 1.2rem 0;
}
.kpi-card {
  background: linear-gradient(160deg, var(--panel) 0%, var(--panel-2) 100%);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 1rem 1.1rem;
  box-shadow: 0 8px 24px rgba(0,0,0,0.18);
  animation: rise 0.5s ease both;
}
.kpi-card:nth-child(2) { animation-delay: 0.05s; }
.kpi-card:nth-child(3) { animation-delay: 0.1s; }
.kpi-card:nth-child(4) { animation-delay: 0.15s; }
.kpi-label { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; }
.kpi-value { font-size: 1.65rem; font-weight: 700; margin-top: 0.25rem; color: var(--ink); }
.kpi-value.accent { color: var(--accent); }
.kpi-value.warn { color: var(--warn); }
.kpi-value.danger { color: var(--danger); }

.panel {
  background: rgba(18, 26, 43, 0.85);
  border: 1px solid var(--line);
  border-radius: 16px;
  padding: 1rem 1.15rem 1.15rem;
  margin-bottom: 1rem;
}
.panel h3 { margin-top: 0; }

.playbook-box {
  background: linear-gradient(135deg, rgba(62,207,142,0.12), rgba(91,140,255,0.1));
  border: 1px solid rgba(62,207,142,0.35);
  border-radius: 14px;
  padding: 1rem 1.15rem;
}
.playbook-box ul { margin: 0.4rem 0 0 1.1rem; }
.muted { color: var(--muted); }

@keyframes rise {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 900px) {
  .kpi-grid { grid-template-columns: repeat(2, 1fr); }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    ensure_database()
    model = joblib.load(MODELS / "best_model.joblib")
    explainer_bundle = joblib.load(MODELS / "shap_explainer.joblib")
    scored = pd.read_csv(MODELS / "scored_customers.csv")
    leaderboard = pd.read_csv(MODELS / "metrics_leaderboard.csv")
    global_shap = pd.read_csv(MODELS / "global_shap_importance.csv")
    personas = pd.read_csv(MODELS / "persona_summary.csv")
    summary = json.loads((MODELS / "training_summary.json").read_text())
    return {
        "model": model,
        "explainer": explainer_bundle,
        "scored": scored,
        "leaderboard": leaderboard,
        "global_shap": global_shap,
        "personas": personas,
        "summary": summary,
    }


def sidebar_nav() -> str:
    st.sidebar.markdown(
        """
        <div class="brand-wrap">
          <p class="brand-title">Lucidly</p>
          <p class="brand-sub">Customer Intelligence · Churn Risk</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Navigate",
        [
            "Overview",
            "Model Insights",
            "Segmentation",
            "Action Center",
        ],
        label_visibility="collapsed",
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("Portfolio demo · Telco churn · SQLite + XGBoost + SHAP")
    return page


def kpi_row(kpis: dict, threshold: float, n_high_risk: int, revenue_flagged: float):
    html = f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Customers</div>
        <div class="kpi-value">{kpis['n_customers']:,.0f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Historical churn</div>
        <div class="kpi-value warn">{kpis['churn_rate_pct']:.1f}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">12m revenue at risk</div>
        <div class="kpi-value danger">${kpis['revenue_at_risk_12m']:,.0f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Flagged ≥ {threshold:.0%}</div>
        <div class="kpi-value accent">{n_high_risk:,} · ${revenue_flagged:,.0f}</div>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def page_overview(art: dict):
    st.markdown("## Portfolio Overview")
    st.markdown(
        '<p class="muted">Monitor revenue at risk, tune the intervention threshold, and prioritize save capacity.</p>',
        unsafe_allow_html=True,
    )
    scored = art["scored"]
    kpis = overview_kpis()
    threshold = st.slider("Risk threshold", 0.1, 0.9, 0.5, 0.01)
    high = scored[scored["churn_probability"] >= threshold]
    revenue_flagged = float((high["MonthlyCharges"] * 12).sum()) if len(high) else 0.0
    kpi_row(kpis, threshold, len(high), revenue_flagged)

    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Risk score distribution")
        fig = px.histogram(
            scored,
            x="churn_probability",
            nbins=40,
            color_discrete_sequence=["#5b8cff"],
        )
        fig.add_vline(x=threshold, line_dash="dash", line_color="#3ecf8e")
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=30, b=20),
            height=360,
            xaxis_title="Churn probability",
            yaxis_title="Customers",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Tenure churn (SQL)")
        tenure = run_query("SELECT * FROM v_tenure_buckets")
        fig2 = px.bar(
            tenure,
            x="tenure_bucket",
            y="churn_rate_pct",
            color="avg_clv_proxy",
            color_continuous_scale="Tealgrn",
            labels={"churn_rate_pct": "Churn %", "tenure_bucket": "Tenure"},
        )
        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=30, b=20),
            height=360,
            coloraxis_colorbar_title="CLV",
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Contract × payment revenue at risk")
    risk = run_query("SELECT * FROM v_contract_payment_risk LIMIT 20")
    fig3 = px.scatter(
        risk,
        x="avg_monthly",
        y="churn_rate_pct",
        size="n_customers",
        color="annual_revenue_at_risk",
        hover_data=["Contract", "PaymentMethod"],
        color_continuous_scale="YlOrRd",
        labels={"avg_monthly": "Avg monthly $", "churn_rate_pct": "Churn %"},
    )
    fig3.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=380,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def page_model_insights(art: dict):
    st.markdown("## Model Insights")
    st.markdown(
        '<p class="muted">Compare candidates, inspect global SHAP drivers, and review SQL statistical risk views.</p>',
        unsafe_allow_html=True,
    )
    summary = art["summary"]
    board = art["leaderboard"].copy()
    winner = summary.get("winner", "xgboost")

    m1, m2, m3, m4 = st.columns(4)
    metrics = summary.get("metrics", {})
    m1.metric("Winner", winner.replace("_", " ").title())
    m2.metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")
    m3.metric("PR-AUC", f"{metrics.get('pr_auc', 0):.3f}")
    m4.metric("Business ROI", f"{metrics.get('roi', 0):.2f}x")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Model comparison")
        melt = board.melt(
            id_vars=["model"],
            value_vars=["roc_auc", "pr_auc", "precision", "recall", "f1"],
            var_name="metric",
            value_name="score",
        )
        fig = px.bar(
            melt,
            x="model",
            y="score",
            color="metric",
            barmode="group",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(l=10, r=10, t=20, b=10),
            legend_title_text="",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(board.drop(columns=["best_params"], errors="ignore"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Global SHAP importance")
        g = art["global_shap"].head(15).copy()
        g["feature_short"] = g["feature"].str.replace(r"^(num|cat)__", "", regex=True)
        fig2 = px.bar(
            g.sort_values("mean_abs_shap"),
            x="mean_abs_shap",
            y="feature_short",
            orientation="h",
            color_discrete_sequence=["#3ecf8e"],
        )
        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=480,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis_title="Mean |SHAP|",
            yaxis_title="",
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Statistical drivers (SQL cohorts)")
    cohort = run_query("SELECT * FROM v_cohort_retention")
    fig3 = px.density_heatmap(
        cohort,
        x="Contract",
        y="cohort",
        z="retention_pct",
        color_continuous_scale="Blues",
        text_auto=True,
    )
    fig3.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        height=320,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def page_segmentation(art: dict):
    st.markdown("## Customer Segmentation")
    st.markdown(
        '<p class="muted">K-Means personas: High-Value Loyalists, At-Risk Newcomers, Price-Sensitive Month-to-Month, Dormant Low-Tier.</p>',
        unsafe_allow_html=True,
    )
    scored = art["scored"].copy()
    if "persona" not in scored.columns:
        scored["persona"] = scored.get("persona_id", 0).map(PERSONA_LABELS)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.dataframe(art["personas"], use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    sample = scored.sample(n=min(1500, len(scored)), random_state=42)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### 2D persona map")
        fig = px.scatter(
            sample,
            x="tenure",
            y="MonthlyCharges",
            color="persona",
            size="churn_probability",
            hover_data=["customerID", "churn_probability"],
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=420,
            margin=dict(l=10, r=10, t=20, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### 3D risk landscape")
        fig3 = px.scatter_3d(
            sample,
            x="tenure",
            y="MonthlyCharges",
            z="churn_probability",
            color="persona",
            opacity=0.75,
            color_discrete_sequence=px.colors.qualitative.Bold,
        )
        fig3.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=420,
            margin=dict(l=0, r=0, t=20, b=0),
            scene=dict(
                xaxis_title="Tenure",
                yaxis_title="Monthly $",
                zaxis_title="Churn P",
            ),
        )
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)


def risk_gauge(prob: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": "Churn risk", "font": {"size": 16, "color": "#9aabc4"}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#3ecf8e"},
                "steps": [
                    {"range": [0, 35], "color": "rgba(62,207,142,0.25)"},
                    {"range": [35, 65], "color": "rgba(240,160,90,0.25)"},
                    {"range": [65, 100], "color": "rgba(239,107,107,0.3)"},
                ],
                "threshold": {
                    "line": {"color": "#ef6b6b", "width": 3},
                    "thickness": 0.75,
                    "value": 65,
                },
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig


def page_action_center(art: dict):
    st.markdown("## Action Center")
    st.markdown(
        '<p class="muted">Select a customer, run what-if scenarios, read SHAP in plain English, and get the next best action.</p>',
        unsafe_allow_html=True,
    )
    scored = art["scored"].copy()
    scored = scored.sort_values("churn_probability", ascending=False)
    ids = scored["customerID"].astype(str).tolist()
    default_ix = 0
    customer_id = st.selectbox("Customer", ids, index=default_ix)
    row = scored[scored["customerID"].astype(str) == customer_id].iloc[0]

    left, right = st.columns([1, 1.2])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.plotly_chart(risk_gauge(float(row["churn_probability"])), use_container_width=True)
        st.markdown(
            f"**Persona:** {row.get('persona', '—')}  \n"
            f"**Contract:** {row.get('Contract', '—')}  \n"
            f"**Tenure:** {int(row.get('tenure', 0))} mo · "
            f"**Monthly:** ${float(row.get('MonthlyCharges', 0)):.2f}  \n"
            f"**Payment:** {row.get('PaymentMethod', '—')}"
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### What-if simulator")
        contracts = ["Month-to-month", "One year", "Two year"]
        payments = [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ]
        new_contract = st.selectbox(
            "Contract",
            contracts,
            index=contracts.index(row["Contract"]) if row["Contract"] in contracts else 0,
        )
        new_payment = st.selectbox(
            "Payment method",
            payments,
            index=payments.index(row["PaymentMethod"]) if row["PaymentMethod"] in payments else 0,
        )
        new_monthly = st.slider(
            "Monthly charges",
            18.0,
            120.0,
            float(row["MonthlyCharges"]),
            0.5,
        )
        tech = st.selectbox(
            "Tech support",
            ["Yes", "No", "No internet service"],
            index=["Yes", "No", "No internet service"].index(str(row.get("TechSupport", "No")))
            if str(row.get("TechSupport", "No")) in ["Yes", "No", "No internet service"]
            else 1,
        )
        if st.button("Run scenario", type="primary"):
            overrides = {
                "Contract": new_contract,
                "PaymentMethod": new_payment,
                "MonthlyCharges": new_monthly,
                "TechSupport": tech,
            }
            # strip non-feature columns for scoring
            feature_row = row.drop(
                labels=[
                    c
                    for c in ("churn_probability", "persona", "persona_id", "Churn", "ChurnFlag")
                    if c in row.index
                ]
            )
            result = what_if_probability(art["model"], feature_row, overrides)
            st.success(
                f"Baseline {result['baseline_probability']*100:.1f}% → "
                f"Scenario {result['scenario_probability']*100:.1f}% "
                f"(Δ {result['delta']*100:+.1f} pp)"
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        feature_row = row.drop(
            labels=[
                c
                for c in ("churn_probability", "persona", "persona_id", "Churn", "ChurnFlag")
                if c in row.index
            ]
        )
        explanation = explain_customer(
            art["model"],
            art["explainer"],
            feature_row,
            customer_id=customer_id,
        )
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### SHAP explanation")
        st.markdown(explanation["narrative"])
        contrib = explanation["contributions"].copy()
        contrib["feature_short"] = contrib["feature"].str.replace(r"^(num|cat)__", "", regex=True)
        fig = px.bar(
            contrib.sort_values("shap_value"),
            x="shap_value",
            y="feature_short",
            orientation="h",
            color="shap_value",
            color_continuous_scale="RdYlGn_r",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=360,
            margin=dict(l=10, r=10, t=20, b=10),
            coloraxis_showscale=False,
            yaxis_title="",
            xaxis_title="SHAP value",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        pb = explanation["playbook"]
        actions = "".join(f"<li>{a}</li>" for a in pb["actions"])
        st.markdown(
            f"""
            <div class="playbook-box">
              <h3 style="margin:0 0 0.35rem 0;">Next Best Action</h3>
              <p>{explanation['next_best_action']}</p>
              <p><strong>{pb['name']}</strong> · Owner: {pb['owner']}<br/>
              <span class="muted">{pb['trigger']} · Expected lift: {pb['expected_lift']}</span></p>
              <ul>{actions}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main():
    page = sidebar_nav()
    try:
        art = load_artifacts()
    except FileNotFoundError:
        st.error(
            "Model artifacts not found. From the repo root run: `make all` "
            "(download → SQLite → train), then refresh."
        )
        st.stop()

    if page == "Overview":
        page_overview(art)
    elif page == "Model Insights":
        page_model_insights(art)
    elif page == "Segmentation":
        page_segmentation(art)
    else:
        page_action_center(art)


if __name__ == "__main__":
    main()
