.PHONY: setup download db train all app test clean

PYTHON ?= python3
PIP ?= $(PYTHON) -m pip

setup:
	$(PIP) install -r requirements.txt

download:
	$(PYTHON) scripts/download_data.py

db: download
	$(PYTHON) -c "from src.database import build_database; build_database()"

train: db
	$(PYTHON) -m src.train

all: train

app:
	streamlit run app.py

test:
	$(PYTHON) -m pytest tests/ -q

clean:
	rm -f data/churn.db data/*.duckdb
	rm -rf __pycache__ src/__pycache__ tests/__pycache__ .pytest_cache
