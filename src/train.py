"""Train churn models, evaluate business metrics, serialize winner + SHAP."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.database import build_database, load_csv
from src.explainer import build_shap_explainer, save_explainer_bundle
from src.features import (
    assign_personas,
    get_feature_names,
    persona_summary,
    prepare_xy,
    preprocessor_steps,
)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

# Business cost assumptions (portfolio defaults — tunable)
COST_FP = 50.0  # cost of unnecessary retention offer
COST_FN = 500.0  # cost of missing a churner (approx. annual margin loss)
REVENUE_SAVE = 400.0  # expected margin retained if TP successfully saved


def business_score(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    cost = fp * COST_FP + fn * COST_FN
    # ROI proxy: savings from TPs minus intervention costs on predicted positives
    benefit = tp * REVENUE_SAVE - (tp + fp) * COST_FP
    roi = benefit / max((tp + fp) * COST_FP, 1.0)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "expected_cost": float(cost),
        "expected_benefit": float(benefit),
        "roi": float(roi),
    }


def evaluate(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    metrics.update(business_score(y_true, y_prob, threshold))
    return metrics


def _model_specs(scale_pos_weight: float) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
            {"clf__C": [0.1, 1.0, 3.0]},
        ),
        "decision_tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=42),
            {"clf__max_depth": [4, 6, 10], "clf__min_samples_leaf": [20, 50]},
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
            {"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [10, 20]},
        ),
        "xgboost": (
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="auc",
                random_state=42,
                n_jobs=-1,
                scale_pos_weight=scale_pos_weight,
                tree_method="hist",
            ),
            {
                "clf__n_estimators": [150, 250],
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.05, 0.1],
                "clf__subsample": [0.8, 1.0],
            },
        ),
    }


def train_and_evaluate(
    df: pd.DataFrame | None = None,
    models_dir: Path | str = MODELS_DIR,
    random_state: int = 42,
    quick: bool = False,
) -> dict[str, Any]:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    if df is None:
        build_database()
        df = load_csv()

    X, y = prepare_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    scale_pos_weight = float(neg / max(pos, 1))

    specs = _model_specs(scale_pos_weight)
    if quick:
        # Smaller grids for CI / smoke
        specs = {
            "logistic_regression": specs["logistic_regression"],
            "xgboost": (
                specs["xgboost"][0],
                {"clf__n_estimators": [100], "clf__max_depth": [3], "clf__learning_rate": [0.1]},
            ),
        }

    cv = StratifiedKFold(n_splits=3 if quick else 4, shuffle=True, random_state=random_state)
    leaderboard: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}

    for name, (estimator, param_grid) in specs.items():
        print(f"\n=== Training {name} ===")
        pipe = ImbPipeline(
            steps=[
                *preprocessor_steps(),
                ("smote", SMOTE(random_state=random_state)),
                ("clf", estimator),
            ]
        )
        # SMOTE after preprocess — dense numeric matrix
        search = GridSearchCV(
            pipe,
            param_grid=param_grid,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        y_prob = best.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test.to_numpy(), y_prob)
        row = {"model": name, "best_params": search.best_params_, **metrics}
        leaderboard.append(row)
        fitted[name] = best
        print(
            f"  ROC-AUC={metrics['roc_auc']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  "
            f"F1={metrics['f1']:.4f}  ROI={metrics['roi']:.2f}"
        )

    board_df = pd.DataFrame(leaderboard).sort_values(
        by=["pr_auc", "roc_auc", "f1"], ascending=False
    )
    winner_name = str(board_df.iloc[0]["model"])
    winner = fitted[winner_name]
    print(f"\nWinner: {winner_name}")

    # Personas on full dataset (segmentation artifact)
    persona_df, kmeans = assign_personas(df)
    persona_table = persona_summary(persona_df)

    # SHAP on a sample of training-transformed data via winner pipeline
    clf = winner.named_steps["clf"]
    domain = winner.named_steps["domain"]
    columns = winner.named_steps["columns"]
    pre = Pipeline([("domain", domain), ("columns", columns)])
    feature_names = get_feature_names(winner)
    X_train_t = columns.transform(domain.transform(X_train))
    # background + explain sample
    rng = np.random.RandomState(random_state)
    bg_idx = rng.choice(len(X_train_t), size=min(100, len(X_train_t)), replace=False)
    exp_idx = rng.choice(len(X_train_t), size=min(200, len(X_train_t)), replace=False)
    explainer = build_shap_explainer(clf, X_train_t[bg_idx], feature_names=feature_names)
    shap_values = explainer.shap_values(X_train_t[exp_idx])
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    mean_abs = np.abs(shap_values).mean(axis=0)
    global_importance = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Persist artifacts
    joblib.dump(winner, models_dir / "best_model.joblib")
    joblib.dump(pre, models_dir / "preprocessor.joblib")
    joblib.dump(clf, models_dir / "classifier.joblib")
    joblib.dump(kmeans, models_dir / "persona_kmeans.joblib")
    board_df.to_csv(models_dir / "metrics_leaderboard.csv", index=False)
    persona_table.to_csv(models_dir / "persona_summary.csv", index=False)
    global_importance.to_csv(models_dir / "global_shap_importance.csv", index=False)
    persona_df[
        [
            c
            for c in (
                "customerID",
                "persona",
                "persona_id",
                "tenure",
                "MonthlyCharges",
                "clv_proxy",
                "service_adoption_count",
                "is_month_to_month",
                "ChurnFlag",
            )
            if c in persona_df.columns
        ]
    ].to_csv(models_dir / "customer_personas.csv", index=False)

    save_explainer_bundle(
        explainer,
        feature_names=feature_names,
        global_importance=global_importance,
        path=models_dir / "shap_explainer.joblib",
    )

    # Holdout predictions for the app
    full_prob = winner.predict_proba(X)[:, 1]
    scored = df.copy()
    if "customerID" not in scored.columns:
        scored["customerID"] = [f"C{i:05d}" for i in range(len(scored))]
    scored["churn_probability"] = full_prob
    scored["persona"] = persona_df["persona"].values
    scored["persona_id"] = persona_df["persona_id"].values
    scored.to_csv(models_dir / "scored_customers.csv", index=False)

    summary = {
        "winner": winner_name,
        "metrics": {k: row[k] for k in row if k not in ("model", "best_params")},
        "best_params": board_df.iloc[0]["best_params"],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate_train": float(y_train.mean()),
        "scale_pos_weight": scale_pos_weight,
        "feature_count": len(feature_names),
        "cost_assumptions": {
            "cost_fp": COST_FP,
            "cost_fn": COST_FN,
            "revenue_save": REVENUE_SAVE,
        },
        "leaderboard": board_df.to_dict(orient="records"),
    }
    # fix metrics from winner row
    win_row = board_df.iloc[0].to_dict()
    summary["metrics"] = {
        k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
        for k, v in win_row.items()
        if k not in ("model", "best_params")
    }
    summary["best_params"] = win_row["best_params"]

    with open(models_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nArtifacts written to {models_dir}")
    return summary


if __name__ == "__main__":
    import sys

    quick = "--quick" in sys.argv
    train_and_evaluate(quick=quick)
