# Team guide: what each member owns and must be able to explain

Team: **Hussain Farooqui, Areeb Younus, Shariq Ahmed Farid.**

Every member must be able to explain and defend their part. The six sections below are grouped into three roles.
Pick who takes which role, write the name in the table, then read your sections, run the commands, and be ready
for the questions listed under them. Everyone should be able to give the one-minute overview from the README.

| Role | Sections | Owner |
|---|---|---|
| A. Data and models | 1. Data pipeline and validation, 2. Features and models | _(choose)_ |
| B. Serving, deployment and monitoring | 3. API, Docker and CI/CD (incl. Render), 4. Dashboard and monitoring | _(choose)_ |
| C. MLOps loop, testing and report | 5. Feedback loop and promotion gate, 6. Report, testing and documentation | _(choose)_ |

## 1. Data pipeline and validation
**Files:** `src/cicd_predictor/data/` (schema, adapt_mendeley, collect_github, validate, synthetic), `dvc.yaml`
**Run:** `make data`, `make validate`, `make demo-corrupt`
**Know:**
- The dataset: 303,079 raw rows from the Mendeley file. We keep GitHub Actions runs with a timestamp, from CI events
  (push, pull_request, schedule, workflow_dispatch), with a final success or failure outcome. That leaves 96,258 runs, 30 repos, 8% failures.
- Why other rows are dropped: about 114k have no timestamp or workflow (older sources), and skipped or cancelled runs have no outcome.
- The data contract (`schema.py`) and pandera checks: types, ranges, allowed values, row-level consistency, minimum rows, failure-rate range.
- DVC: `dvc.lock` (committed) records the hash of every data and model artifact per stage. Every model in MLflow is tagged with the `data_version` it was trained on. The DVC remote is a GitHub Release (`mlops-store`) that the retrain workflow reads and writes; see README "Automated retraining".
**Likely questions:** How do you know the data is good? What happens with a bad batch? How would you collect new data? (GitHub collector)

## 2. Features and models
**Files:** `features.py`, `model.py`, `train.py`, `params.yaml`
**Run:** `make train`, `make mlflow-ui`
**Know:**
- Features are all available *before* the run: change size, file types, time, rerun, commit message keywords, and
  history (workflow recent failure rate, previous run failed, failure streak, author record).
- Leakage prevention: history features only use runs that had **finished** before the current run started (24% of runs
  overlap with a still-running previous run). Tests: `test_unfinished_runs_are_not_history`, `test_history_features_do_not_use_current_outcome`.
- Time-based split (train on the past, test on the future). A random split would leak future information.
- Why PR-AUC is the main metric: classes are imbalanced (8 to 10% failures), so accuracy would be misleading.
- Model choice is made on a **validation slice**, never the test set. Test is reported once.
- Test PR-AUC: baseline rule 0.515, LR 0.556, RF 0.562, XGB 0.562, LGBM 0.561. Random Forest was best on validation
  (0.585) within the 50 ms latency budget. It's a close call: the ML models are within 0.01 on test.
- The no-ML baseline (workflow's recent failure rate) already gets 0.515: most signal is pipeline history; ML adds about 0.05.
- 9 file-type features are always 0 in this dataset (no file paths), so training drops constant features: 20 features used.
- Threshold tuned on the validation slice to maximize F1 (0.71 for RF).
**Likely questions:** Why not deep learning? (tabular, 50k rows, latency, interpretability) Is the model better than a simple rule? (yes, +0.05 PR-AUC; be honest that history dominates) Why did LightGBM win after drift? (selected on validation for the new data)

## 3. API, Docker and CI/CD
**Files:** `api/main.py`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `cd.yml`
**Run:** `make api` then open `/docs`; `docker compose up --build`
**Know:**
- Endpoints: `/predict`, `/predict/batch`, `/feedback`, `/model`, `/monitoring/summary`, `/metrics`, `/admin/reload`.
- The API fills history features from an online `HistoryStore`. A test checks it matches the offline pipeline exactly.
- CI: lint, 103 tests, end-to-end smoke pipeline, Docker build, container smoke test. CD: push image to GHCR. Render (`render.yaml`) redeploys the public API and dashboard only after CI passes.
**Likely questions:** How is deployment repeatable? What happens if the model file is missing? (`/health` says `no_model`, 503 on predict)

## 4. Dashboard and monitoring
**Files:** `dashboard/app.py`, `monitoring/` (Prometheus, Grafana), `monitoring/drift.py`, `monitoring/store.py`
**Run:** `make dashboard`, `make traffic`
**Know:**
- Every prediction is logged (features, probability, latency, model version). Real outcomes arrive through `/feedback`, giving live accuracy.
- PSI drift: below 0.1 stable, 0.1 to 0.25 moderate, above 0.25 significant. KS test as a second opinion. Dataset drift is flagged when 30% or more of features are above 0.25.
- Prometheus metrics: prediction count by risk, latency histogram, errors, probability histogram, feedback correctness.
**Likely questions:** What do you monitor when labels arrive late? (prediction drift and input drift first, accuracy once feedback arrives)

## 5. Feedback loop and promotion gate
**Files:** `pipeline/feedback_loop.py`, `pipeline/promote.py`, `scripts/simulate_drift.py`, `.github/workflows/retrain.yml`
**Run:** `make demo-reset`, `make demo-ok`, `make demo-drift`, `make demo-reject`
**Know:**
- Loop steps: validate the batch, score it with production, check drift, performance and label shift, add the data to the versioned set,
  retrain if triggered, gate, then promote (hot-reload the API) or reject and quarantine the batch (`data/quarantine/`).
- Gate: PR-AUC ≥ 0.45, F1 ≥ 0.45, p95 latency ≤ 50 ms, and at least as good as the current champion on the same newest data.
- Every decision goes to `reports/decisions.jsonl` and is tagged on the MLflow model version. Old production models are archived in `models/archive/`.
**Likely questions:** Why not always deploy the newest model? (the noisy-label demo) How would this run on a schedule? (`retrain.yml`)

## 6. Report, testing and documentation
**Files:** `docs/REPORT.md`, `tests/`, `README.md`
**Know:** the test categories (data, features/leakage, model quality and behaviour, latency, drift, gate, API) and how CI runs them.
