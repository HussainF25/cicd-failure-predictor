PY ?= python
PORT ?= 8010
DATA ?= data/external/final_research_dataset_MASTER.csv

.PHONY: install data validate features train pipeline test lint api dashboard up down traffic demo-reset demo-ok demo-drift demo-reject demo-corrupt synthetic

install:            ## install all dependencies
	pip install -r requirements-dev.txt && pip install -e .

data:               ## real dataset -> data/raw/runs.csv (+ monthly batches after 2026-03-01 in data/incoming)
	mkdir -p data/raw data/processed data/incoming data/monitoring reports
	$(PY) -m cicd_predictor.data.adapt_mendeley $(DATA) --out data/raw/runs.csv --holdout-after 2026-03-01
	$(PY) scripts/simulate_drift.py data/incoming/batch_2026-04.csv data/incoming/drifted_2026-05.csv
	$(PY) scripts/simulate_drift.py data/incoming/batch_2026-03.csv data/incoming/noisy_labels_2026-06.csv --noisy-labels --seed 11
	$(PY) scripts/simulate_drift.py data/incoming/batch_2026-04.csv data/incoming/corrupt_batch.csv --corrupt

synthetic:          ## no dataset? use the simulator instead
	$(PY) -m cicd_predictor.data.synthetic --n 12000 --out data/raw/runs.csv

validate:
	$(PY) -m cicd_predictor.data.validate data/raw/runs.csv reports/validation.json

features: validate
	$(PY) -m cicd_predictor.features data/raw/runs.csv data/processed/features.parquet

train: features     ## train + compare models, register in MLflow, promote first model
	$(PY) -m cicd_predictor.train

pipeline: data train

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests dashboard scripts

api:
	$(PY) -m uvicorn cicd_predictor.api.main:app --reload --port $(PORT)

dashboard:
	API_URL=http://localhost:$(PORT) $(PY) -m streamlit run dashboard/app.py --browser.gatherUsageStats false

mlflow-ui:
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

up:
	docker compose up --build -d
down:
	docker compose down

traffic:            ## replay real runs against the API (with ground-truth feedback)
	$(PY) scripts/simulate_traffic.py data/incoming/batch_2026-03.csv --n 500 --api http://localhost:$(PORT)

demo-reset:         ## back to the initial state (trained on data up to Feb 2026)
	rm -rf models/production models/candidate models/archive reports/feedback_loop reports/decisions.jsonl mlflow.db mlruns data/monitoring
	$(MAKE) pipeline

demo-ok:            ## real March 2026 data: no drift -> model kept
	$(PY) -m cicd_predictor.pipeline.feedback_loop data/incoming/batch_2026-03.csv
demo-drift:         ## drifted month: drift + performance drop -> retrain -> promoted
	$(PY) -m cicd_predictor.pipeline.feedback_loop data/incoming/drifted_2026-05.csv
demo-reject:        ## broken labels: retrain -> candidate REJECTED by the gate
	$(PY) -m cicd_predictor.pipeline.feedback_loop data/incoming/noisy_labels_2026-06.csv
demo-corrupt:       ## corrupt batch: stopped at data validation
	-$(PY) -m cicd_predictor.pipeline.feedback_loop data/incoming/corrupt_batch.csv
