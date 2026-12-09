# Team guide: what each member owns and must be able to explain

Every member must be able to explain and defend their part. Read your section, run the commands, and be ready
for the questions listed under it.

## 1. Data pipeline and validation
**Files:** `src/cicd_predictor/data/` (schema, adapt_mendeley, collect_github, validate, synthetic), `dvc.yaml`
**Run:** `make data`, `make validate`, `make demo-corrupt`
**Know:**
- The dataset: 303,079 raw rows from the Mendeley file. We keep GitHub Actions runs with a timestamp, from CI events
  (push, pull_request, schedule, workflow_dispatch), with a final success or failure outcome. That leaves 96,258 runs, 30 repos, 8% failures.
- Why other rows are dropped: about 114k have no timestamp or workflow (older sources), and skipped or cancelled runs have no outcome.
- The data contract (`schema.py`) and pandera checks: types, ranges, allowed values, row-level consistency, minimum rows, failure-rate range.
- DVC: data is versioned by hash. Every model in MLflow is tagged with the `data_version` it was trained on.
**Likely questions:** How do you know the data is good? What happens with a bad batch? How would you collect new data? (GitHub collector)

## 2. Features and models
**Files:** `features.py`, `model.py`, `train.py`, `params.yaml`
**Run:** `make train`, `make mlflow-ui`
**Know:**
- Features are all available *before* the run: change size, file types, time, rerun, commit message keywords, and
  history (workflow recent failure rate, previous run failed, failure streak, author record).
- Leakage prevention: history features only use earlier runs (shift by 1). The test `test_history_features_do_not_use_current_outcome` proves it.
- Time-based split (train on the past, test on the future). A random split would leak future information.
- Why PR-AUC is the main metric: classes are imbalanced (8 to 10% failures), so accuracy would be misleading.
- Results: LR PR-AUC 0.587, RF 0.581, XGB 0.572, LGBM 0.570. LR chosen: best PR-AUC, 6 ms latency, interpretable.
  Random Forest is about 17 times slower (110 ms p95).
- Threshold tuned on a validation slice to maximize F1 (0.72).
**Likely questions:** Why not deep learning? (tabular, 50k rows, latency, interpretability) Why did LightGBM win after drift? (non-linear patterns appear in the shifted data)

## 3. API, Docker and CI/CD
**Files:** `api/main.py`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `cd.yml`
**Run:** `make api` then open `/docs`; `docker compose up --build`
**Know:**
- Endpoints: `/predict`, `/predict/batch`, `/feedback`, `/model`, `/monitoring/summary`, `/metrics`, `/admin/reload`.
- The API fills history features from an online `HistoryStore`. A test checks it matches the offline pipeline exactly.
- CI: lint, 48 tests, end-to-end smoke pipeline, Docker build, container smoke test. CD: push image to GHCR, then trigger the Render deploy hook.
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
- Loop steps: validate the batch, score it with production, check drift and performance, add the data to the versioned set,
  retrain if triggered, gate, then promote (hot-reload the API) or reject.
- Gate: PR-AUC ≥ 0.45, F1 ≥ 0.45, p95 latency ≤ 50 ms, and at least as good as the current champion on the same newest data.
- Every decision goes to `reports/decisions.jsonl` and is tagged on the MLflow model version. Old production models are archived in `models/archive/`.
**Likely questions:** Why not always deploy the newest model? (the noisy-label demo) How would this run on a schedule? (`retrain.yml`)

## 6. (6th member) Report, testing and documentation
**Files:** `docs/REPORT.md`, `tests/`, `README.md`
**Know:** the test categories (data, features/leakage, model quality and behaviour, latency, drift, gate, API) and how CI runs them.
