"""SQLite warehouse for Telco churn: load CSV, run analytical SQL."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "telco_customer_churn.csv"
DB_PATH = DATA_DIR / "churn.db"
SQL_DIR = ROOT / "sql"


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def _clean_telco(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip() for c in out.columns]
    # TotalCharges is often object with blanks for brand-new customers
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out["TotalCharges"] = out["TotalCharges"].fillna(0.0)
    out["MonthlyCharges"] = pd.to_numeric(out["MonthlyCharges"], errors="coerce")
    out["tenure"] = pd.to_numeric(out["tenure"], errors="coerce").fillna(0).astype(int)
    out["SeniorCitizen"] = out["SeniorCitizen"].astype(int)
    out["ChurnFlag"] = (out["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)
    # Simple CLV proxy: remaining expected tenure * monthly charges (heuristic)
    out["clv_proxy"] = out["MonthlyCharges"] * (out["tenure"].clip(lower=1) + 12)
    out["avg_monthly_from_total"] = out.apply(
        lambda r: (r["TotalCharges"] / r["tenure"]) if r["tenure"] > 0 else r["MonthlyCharges"],
        axis=1,
    )
    return out


def load_csv(csv_path: Path | str = CSV_PATH) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        import importlib.util

        script = ROOT / "scripts" / "download_data.py"
        spec = importlib.util.spec_from_file_location("download_data", script)
        if spec is None or spec.loader is None:
            raise FileNotFoundError(f"Missing data file and download script: {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.download()
    df = pd.read_csv(path)
    return _clean_telco(df)


def build_database(
    csv_path: Path | str = CSV_PATH,
    db_path: Path | str = DB_PATH,
) -> Path:
    """Load Telco CSV into SQLite and materialize analytical views."""
    df = load_csv(csv_path)
    db = Path(db_path)
    if db.exists():
        db.unlink()

    conn = get_connection(db)
    try:
        df.to_sql("customers", conn, index=False, if_exists="replace")
        conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_customers_churn ON customers(ChurnFlag);
            CREATE INDEX IF NOT EXISTS idx_customers_contract ON customers(Contract);
            CREATE INDEX IF NOT EXISTS idx_customers_tenure ON customers(tenure);

            CREATE VIEW IF NOT EXISTS v_tenure_buckets AS
            SELECT
                CASE
                    WHEN tenure <= 6 THEN '0-6'
                    WHEN tenure <= 12 THEN '7-12'
                    WHEN tenure <= 24 THEN '13-24'
                    WHEN tenure <= 48 THEN '25-48'
                    ELSE '49+'
                END AS tenure_bucket,
                COUNT(*) AS n_customers,
                SUM(ChurnFlag) AS n_churned,
                ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct,
                ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges,
                ROUND(AVG(clv_proxy), 2) AS avg_clv_proxy
            FROM customers
            GROUP BY 1
            ORDER BY MIN(tenure);

            CREATE VIEW IF NOT EXISTS v_contract_payment_risk AS
            SELECT
                Contract,
                PaymentMethod,
                COUNT(*) AS n_customers,
                SUM(ChurnFlag) AS n_churned,
                ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct,
                ROUND(AVG(MonthlyCharges), 2) AS avg_monthly,
                ROUND(SUM(CASE WHEN ChurnFlag = 1 THEN MonthlyCharges * 12 ELSE 0 END), 2)
                    AS annual_revenue_at_risk
            FROM customers
            GROUP BY Contract, PaymentMethod
            ORDER BY churn_rate_pct DESC;

            CREATE VIEW IF NOT EXISTS v_cohort_retention AS
            SELECT
                CASE
                    WHEN tenure <= 3 THEN 'New (0-3 mo)'
                    WHEN tenure <= 12 THEN 'Growing (4-12)'
                    WHEN tenure <= 36 THEN 'Established (13-36)'
                    ELSE 'Mature (37+)'
                END AS cohort,
                Contract,
                COUNT(*) AS cohort_size,
                SUM(1 - ChurnFlag) AS retained,
                ROUND(100.0 * SUM(1 - ChurnFlag) / COUNT(*), 2) AS retention_pct,
                ROUND(AVG(clv_proxy), 2) AS avg_clv_proxy,
                ROUND(SUM(CASE WHEN ChurnFlag = 1 THEN MonthlyCharges * 12 ELSE 0 END), 2)
                    AS revenue_at_risk_12m
            FROM customers
            GROUP BY 1, Contract
            ORDER BY cohort, Contract;

            CREATE VIEW IF NOT EXISTS v_clv_segments AS
            SELECT
                CASE
                    WHEN clv_proxy >= 3000 THEN 'High CLV'
                    WHEN clv_proxy >= 1500 THEN 'Mid CLV'
                    ELSE 'Low CLV'
                END AS clv_band,
                InternetService,
                COUNT(*) AS n_customers,
                ROUND(AVG(tenure), 1) AS avg_tenure,
                ROUND(AVG(MonthlyCharges), 2) AS avg_monthly,
                ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct,
                ROUND(SUM(clv_proxy), 2) AS total_clv_proxy
            FROM customers
            GROUP BY 1, InternetService
            ORDER BY total_clv_proxy DESC;
            """
        )
        conn.commit()
    finally:
        conn.close()
    return db


def run_query(sql: str, db_path: Path | str = DB_PATH, params: tuple[Any, ...] = ()) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()


def _strip_sql_comments(sql: str) -> str:
    lines = []
    for line in sql.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("--"):
            continue
        lines.append(line)
    return "\n".join(lines)


def run_sql_file(filename: str, db_path: Path | str = DB_PATH) -> pd.DataFrame:
    path = SQL_DIR / filename
    sql = _strip_sql_comments(path.read_text(encoding="utf-8"))
    # Allow multi-statement files; return last SELECT result
    statements = [s.strip() for s in sql.split(";") if s.strip()]
    conn = get_connection(db_path)
    try:
        result = None
        for stmt in statements:
            head = stmt.lstrip().upper()
            if head.startswith("SELECT") or head.startswith("WITH"):
                result = pd.read_sql_query(stmt, conn)
            else:
                conn.execute(stmt)
                conn.commit()
        if result is None:
            return pd.DataFrame()
        return result
    finally:
        conn.close()


def ensure_database(db_path: Path | str = DB_PATH) -> Path:
    path = Path(db_path)
    if not path.exists():
        return build_database(db_path=path)
    return path


def overview_kpis(db_path: Path | str = DB_PATH) -> dict[str, float]:
    ensure_database(db_path)
    df = run_query(
        """
        SELECT
            COUNT(*) AS n_customers,
            SUM(ChurnFlag) AS n_churned,
            ROUND(100.0 * SUM(ChurnFlag) / COUNT(*), 2) AS churn_rate_pct,
            ROUND(SUM(CASE WHEN ChurnFlag = 1 THEN MonthlyCharges * 12 ELSE 0 END), 2)
                AS revenue_at_risk_12m,
            ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges,
            ROUND(AVG(tenure), 1) AS avg_tenure,
            ROUND(AVG(clv_proxy), 2) AS avg_clv_proxy
        FROM customers
        """,
        db_path=db_path,
    )
    return {k: float(df.iloc[0][k]) for k in df.columns}


if __name__ == "__main__":
    path = build_database()
    print(f"Built database: {path}")
    for name in ("v_tenure_buckets", "v_contract_payment_risk", "v_cohort_retention", "v_clv_segments"):
        sample = run_query(f"SELECT * FROM {name} LIMIT 5")
        print(f"\n=== {name} ===")
        print(sample.to_string(index=False))
