"""Download the public IBM Telco Customer Churn CSV into data/."""

from __future__ import annotations

import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "telco_customer_churn.csv"

# Reliable public mirrors (no Kaggle credentials required).
CANDIDATE_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]


def download(force: bool = False) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists() and not force and OUT_PATH.stat().st_size > 0:
        print(f"Already present: {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")
        return OUT_PATH

    last_error: Exception | None = None
    for url in CANDIDATE_URLS:
        try:
            print(f"Downloading: {url}")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            text = resp.text
            if "customerID" not in text or "Churn" not in text:
                raise ValueError("Downloaded file does not look like Telco churn CSV")
            OUT_PATH.write_text(text, encoding="utf-8")
            print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")
            return OUT_PATH
        except Exception as exc:  # noqa: BLE001 — try next mirror
            last_error = exc
            print(f"  failed: {exc}")

    raise RuntimeError(f"Could not download Telco churn CSV. Last error: {last_error}")


if __name__ == "__main__":
    force = "--force" in sys.argv
    download(force=force)
