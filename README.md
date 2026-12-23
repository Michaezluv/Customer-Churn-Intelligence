# Lucidly — Customer Churn Prediction & Customer Intelligence System

Recruiter-facing portfolio project: an end-to-end **customer intelligence** platform that estimates churn risk, revenue at risk, customer personas, SHAP drivers, and retention playbooks — with a Streamlit Cloud–ready UI.

**Stack:** Python · SQLite · Pandas · Scikit-learn · XGBoost · SHAP · Plotly · Streamlit

---

## Problem

Telco (and subscription) businesses lose margin when high-value customers silently churn. Finance sees the revenue hole after the fact; retention teams lack a prioritized queue with *why* each customer is leaving and *what* to offer.

This system turns a public Telco churn dataset into an operating view:

| Capability | Outcome |
|---|---|
| Risk scoring | Rank customers by churn probability |
| Revenue at risk | 12-month MonthlyCharges × churned / flagged |
| Segmentation | K-Means personas (loyalists, newcomers, M2M, dormant) |
| Explainability | Global + local SHAP in plain English |
| Actioning | Next-best retention playbook per customer |

---

## Architecture

```text
┌──────────────┐    ┌─────────────┐    ┌──────────────────┐
│ Telco CSV    │───▶│ SQLite WH   │───▶│ Feature pipeline │
│ (public)     │    │ + SQL views │    │ (no leakage)     │
└──────────────┘    └─────────────┘    └────────┬─────────┘
                                               │
                    ┌──────────────────────────┼──────────────────────────┐
                    ▼                          ▼                          ▼
             ┌────────────┐            ┌─────────────┐            ┌─────────────┐
             │ LR / DT /  │            │ Personas    │            │ Streamlit   │
             │ RF / XGB   │            │ (K-Means)   │            │ Lucidly UI  │
             └─────┬──────┘            └─────────────┘            └──────▲──────┘
                   │  winner + metrics + SHAP                              │
                   └──────────────────▶ models/*.joblib ──────────────────┘
```

```mermaid
flowchart LR
  CSV[Telco CSV] --> DB[(SQLite)]
  DB --> FEAT[Domain features + ColumnTransformer]
  FEAT --> TRAIN[LR / Tree / RF / XGBoost + SMOTE]
  TRAIN --> ART[models/ artifacts]
  FEAT --> SEG[K-Means personas]
  SEG --> ART
  ART --> APP[Streamlit Action Center]
  ART --> SHAP[SHAP + Playbooks]
  SHAP --> APP
```

---

## Business impact (illustrative)

Using portfolio cost assumptions (`FP=$50` offer cost, `FN=$500` missed churner, `$400` save value):

- Prioritize the highest-probability customers under a capacity threshold.
- Estimate **ROI of outreach** from confusion-matrix economics (see `models/training_summary.json`).
- Map SHAP drivers → playbooks (contract lock-in, payment rescue, onboarding nurture, loyalty protect).

Exact dollar impact depends on your save-rate; the app exposes a **threshold slider** so retention leaders can trade precision vs coverage.

---

## Data attribution

**IBM Telco Customer Churn** public sample (also known as *WA_Fn-UseC_-Telco-Customer-Churn*).

Downloaded via public GitHub mirrors (no Kaggle credentials):

- https://github.com/IBM/telco-customer-churn-on-icp4d  
- Fallback mirrors listed in `scripts/download_data.py`

Use is for education / portfolio demonstration.

---

## Project layout

```text
app.py                 # Streamlit Customer Intelligence UI
requirements.txt
Makefile               # setup / download / db / train / app / test
data/                  # CSV (+ generated churn.db)
models/                # Trained artifacts (committed for demo)
notebooks/eda_and_modeling.ipynb
sql/                   # Analytical SQL
src/
  database.py          # Load CSV → SQLite + views
  features.py          # Domain features, preprocessor, personas
  train.py             # Model zoo, metrics, serialize
  explainer.py         # SHAP narratives
  playbooks.py         # Retention playbooks
scripts/
  download_data.py
  run_pipeline.py
tests/test_smoke.py
```

---

## Quick start (local)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download CSV → build SQLite → train models
make all
# or: python scripts/run_pipeline.py

# Launch UI
make app
# or: streamlit run app.py
```

Smoke tests:

```bash
make test
```

Faster training (smaller grids):

```bash
python scripts/run_pipeline.py --quick
```

---

## Streamlit Cloud

1. Push this repo to GitHub / Origin.
2. Create a Streamlit Community Cloud app pointing at `app.py`.
3. Set Python version ≥ 3.10; install from `requirements.txt`.
4. Ensure `models/` artifacts are in the repo (they are produced by `make all`).
5. Optional: add `packages.txt` only if system libs are required (none needed for this stack).

The app calls `ensure_database()` on startup and rebuilds SQLite from the committed CSV if needed.

---

## Model summary

Training compares **Logistic Regression**, **Decision Tree**, **Random Forest**, and **XGBoost** with stratified CV, **SMOTE**, and XGBoost `scale_pos_weight`. Selection prefers **PR-AUC** (imbalanced churn), then ROC-AUC / F1.

Artifacts in `models/`:

| File | Purpose |
|---|---|
| `best_model.joblib` | Full imblearn pipeline (preprocess → SMOTE → clf) |
| `preprocessor.joblib` / `classifier.joblib` | Split pieces for inspection |
| `shap_explainer.joblib` | SHAP explainer + global importance |
| `metrics_leaderboard.csv` | Holdout comparison |
| `training_summary.json` | Winner + business metrics |
| `scored_customers.csv` | App scoring table |
| `persona_summary.csv` / `customer_personas.csv` | Segmentation |

Re-run training anytime with `make train`.

---

## App pages

1. **Overview** — KPIs, risk histogram, threshold slider, SQL tenure / contract risk charts  
2. **Model Insights** — leaderboard, global SHAP, cohort retention heatmap  
3. **Segmentation** — 2D/3D persona maps + segment table  
4. **Action Center** — customer select, what-if, gauge, SHAP narrative, next-best playbook  

---

## Showcase checklist

### GitHub / Origin README & repo

- [ ] Pin this README; add topics: `churn`, `xgboost`, `shap`, `streamlit`, `customer-intelligence`
- [ ] Keep `models/` + `data/telco_customer_churn.csv` so Cloud runs without retrain
- [ ] Link Live Streamlit app in the README header once deployed
- [ ] Add 2–3 GIF/screenshots of Overview + Action Center

### Kaggle notebook

- [ ] Upload `notebooks/eda_and_modeling.ipynb` (or export HTML)
- [ ] Cite IBM Telco dataset; mirror training metrics from `training_summary.json`
- [ ] End with a link back to this repo + Streamlit demo

### LinkedIn post (template)

> Built a Lucidly-style **Customer Intelligence** system on the public Telco churn dataset: SQLite analytics → leakage-safe features → XGBoost + SHAP → retention playbooks in Streamlit.  
> Highlights: revenue-at-risk KPIs, K-Means personas, what-if simulator, next-best-action playbooks.  
> Repo: \<link\> · Live demo: \<link\>  
> #DataScience #MachineLearning #CustomerSuccess #Streamlit

---

## License / disclaimer

Portfolio demonstration only. Cost/ROI figures are illustrative assumptions, not advice. Dataset rights remain with the original publishers.
