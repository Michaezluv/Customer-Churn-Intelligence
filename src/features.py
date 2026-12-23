"""Feature engineering: domain features, personas, leakage-safe pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PERSONA_LABELS = {
    0: "High-Value Loyalists",
    1: "At-Risk Newcomers",
    2: "Price-Sensitive Month-to-Month",
    3: "Dormant Low-Tier",
}

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

NUMERIC_COLS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "tenure_to_charges_ratio",
    "service_adoption_count",
    "is_month_to_month_high_charge",
    "avg_monthly_spend_diff",
    "is_month_to_month",
    "is_electronic_check",
    "is_fiber",
    "is_new_customer",
    "clv_proxy",
    "has_streaming",
    "has_security_suite",
]


class DomainFeatureBuilder(BaseEstimator, TransformerMixin):
    """Add domain features before the ColumnTransformer. Fit is a no-op (stateless)."""

    def fit(self, X: pd.DataFrame, y: Any = None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col in SERVICE_COLS:
            if col not in df.columns:
                df[col] = "No"

        df["TotalCharges"] = pd.to_numeric(df.get("TotalCharges"), errors="coerce").fillna(0.0)
        df["MonthlyCharges"] = pd.to_numeric(df.get("MonthlyCharges"), errors="coerce").fillna(0.0)
        df["tenure"] = pd.to_numeric(df.get("tenure"), errors="coerce").fillna(0).astype(int)
        if "SeniorCitizen" in df.columns:
            df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
        else:
            df["SeniorCitizen"] = 0

        # Service adoption: count of "Yes" across add-on services
        yes_matrix = pd.DataFrame(
            {c: (df[c].astype(str).str.strip().str.lower() == "yes").astype(int) for c in SERVICE_COLS}
        )
        df["service_adoption_count"] = yes_matrix.sum(axis=1)

        tenure_safe = df["tenure"].clip(lower=0)
        df["tenure_to_charges_ratio"] = tenure_safe / (df["MonthlyCharges"].replace(0, np.nan))
        df["tenure_to_charges_ratio"] = df["tenure_to_charges_ratio"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        avg_from_total = np.where(
            tenure_safe > 0,
            df["TotalCharges"] / tenure_safe.replace(0, np.nan),
            df["MonthlyCharges"],
        )
        df["avg_monthly_spend_diff"] = df["MonthlyCharges"] - pd.Series(avg_from_total, index=df.index).fillna(
            df["MonthlyCharges"]
        )

        df["is_month_to_month"] = (df.get("Contract", "").astype(str) == "Month-to-month").astype(int)
        df["is_month_to_month_high_charge"] = (
            (df["is_month_to_month"] == 1) & (df["MonthlyCharges"] >= 70)
        ).astype(int)
        df["is_electronic_check"] = (
            df.get("PaymentMethod", "").astype(str).str.contains("Electronic check", case=False, na=False)
        ).astype(int)
        df["is_fiber"] = (df.get("InternetService", "").astype(str) == "Fiber optic").astype(int)
        df["is_new_customer"] = (df["tenure"] <= 6).astype(int)
        df["clv_proxy"] = df["MonthlyCharges"] * (tenure_safe.clip(lower=1) + 12)
        df["has_streaming"] = (
            (df["StreamingTV"].astype(str).str.lower() == "yes")
            | (df["StreamingMovies"].astype(str).str.lower() == "yes")
        ).astype(int)
        df["has_security_suite"] = (
            (df["OnlineSecurity"].astype(str).str.lower() == "yes")
            & (df["OnlineBackup"].astype(str).str.lower() == "yes")
        ).astype(int)

        return df


def build_column_transformer() -> ColumnTransformer:
    """Impute / scale / one-hot after domain features exist."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", categorical_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_preprocessor() -> Pipeline:
    """Leakage-safe: domain features → impute/scale/one-hot. Fit only on train."""
    return Pipeline(
        steps=[
            ("domain", DomainFeatureBuilder()),
            ("columns", build_column_transformer()),
        ]
    )


def preprocessor_steps() -> list[tuple[str, Any]]:
    """Flat steps for imblearn Pipeline (cannot nest sklearn Pipelines)."""
    return [
        ("domain", DomainFeatureBuilder()),
        ("columns", build_column_transformer()),
    ]


def get_feature_names(fitted_pipeline: Any) -> list[str]:
    """Resolve feature names from a fitted sklearn or imblearn pipeline."""
    if hasattr(fitted_pipeline, "named_steps") and "columns" in fitted_pipeline.named_steps:
        column_tx: ColumnTransformer = fitted_pipeline.named_steps["columns"]
        return list(column_tx.get_feature_names_out())
    if hasattr(fitted_pipeline, "named_steps") and "pre" in fitted_pipeline.named_steps:
        return get_feature_names(fitted_pipeline.named_steps["pre"])
    raise AttributeError("Could not locate ColumnTransformer named 'columns'")


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    data = df.copy()
    if "ChurnFlag" in data.columns:
        y = data["ChurnFlag"].astype(int)
    elif "Churn" in data.columns:
        y = (data["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)
    else:
        raise ValueError("DataFrame must include Churn or ChurnFlag")

    drop_cols = [c for c in ("Churn", "ChurnFlag", "customerID") if c in data.columns]
    X = data.drop(columns=drop_cols)
    return X, y


def assign_personas(
    df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
    kmeans: KMeans | None = None,
) -> tuple[pd.DataFrame, KMeans]:
    """
    Persona segmentation via K-Means on RFM-like + risk signals.
    Labels are remapped post-hoc to business names using cluster centroids.
    """
    built = DomainFeatureBuilder().transform(df)
    feats = pd.DataFrame(
        {
            "tenure": built["tenure"],
            "MonthlyCharges": built["MonthlyCharges"],
            "TotalCharges": built["TotalCharges"],
            "service_adoption_count": built["service_adoption_count"],
            "is_month_to_month": built["is_month_to_month"],
            "clv_proxy": built["clv_proxy"],
            "is_new_customer": built["is_new_customer"],
        }
    )
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feats) if kmeans is None else scaler.fit_transform(feats)

    if kmeans is None:
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        raw_labels = model.fit_predict(scaled)
    else:
        model = kmeans
        raw_labels = model.predict(scaled)

    centers = model.cluster_centers_
    # Map cluster id → persona using centroid heuristics
    # High-Value Loyalists: high tenure, high CLV, low M2M
    # At-Risk Newcomers: low tenure / is_new high
    # Price-Sensitive M2M: high M2M, mid charges
    # Dormant Low-Tier: low charges, low adoption
    meta = []
    for i, c in enumerate(centers):
        # column order matches feats
        tenure_z, monthly_z, total_z, adopt_z, m2m_z, clv_z, new_z = c
        meta.append(
            {
                "cluster": i,
                "loyal_score": tenure_z + clv_z + total_z - m2m_z,
                "newcomer_score": new_z - tenure_z,
                "m2m_score": m2m_z + monthly_z,
                "dormant_score": -monthly_z - adopt_z - clv_z,
            }
        )
    meta_df = pd.DataFrame(meta)
    mapping: dict[int, int] = {}
    used: set[int] = set()

    def take(score_col: str, persona_id: int) -> None:
        candidates = meta_df[~meta_df["cluster"].isin(used)].sort_values(score_col, ascending=False)
        cid = int(candidates.iloc[0]["cluster"])
        mapping[cid] = persona_id
        used.add(cid)

    take("loyal_score", 0)
    take("newcomer_score", 1)
    take("m2m_score", 2)
    take("dormant_score", 3)
    # any leftover
    for cid in range(n_clusters):
        if cid not in mapping:
            for pid in range(n_clusters):
                if pid not in mapping.values():
                    mapping[cid] = pid
                    break

    persona_ids = [mapping[int(x)] for x in raw_labels]
    out = built.copy()
    out["persona_id"] = persona_ids
    out["persona"] = [PERSONA_LABELS[i] for i in persona_ids]
    if "customerID" in df.columns:
        out["customerID"] = df["customerID"].values
    if "ChurnFlag" in df.columns:
        out["ChurnFlag"] = df["ChurnFlag"].values
    elif "Churn" in df.columns:
        out["ChurnFlag"] = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int).values
    return out, model


def persona_summary(persona_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid, name in PERSONA_LABELS.items():
        subset = persona_df[persona_df["persona_id"] == pid]
        if subset.empty:
            continue
        churn = float(subset["ChurnFlag"].mean()) if "ChurnFlag" in subset.columns else np.nan
        rows.append(
            {
                "persona_id": pid,
                "persona": name,
                "n_customers": len(subset),
                "avg_tenure": round(float(subset["tenure"].mean()), 1),
                "avg_monthly_charges": round(float(subset["MonthlyCharges"].mean()), 2),
                "avg_clv_proxy": round(float(subset["clv_proxy"].mean()), 2),
                "avg_service_adoption": round(float(subset["service_adoption_count"].mean()), 2),
                "pct_month_to_month": round(100.0 * float(subset["is_month_to_month"].mean()), 1),
                "churn_rate_pct": round(100.0 * churn, 2) if not np.isnan(churn) else None,
            }
        )
    return pd.DataFrame(rows).sort_values("persona_id")
