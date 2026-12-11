# AI CI/CD Failure Predictor

**MS Data Science Capstone: Production AI & MLOps (Category G, project 19)**

**Team:** Hussain Farooqui, Areeb Younus, Shariq Ahmed Farid

Predicts, *before a pipeline runs*, whether a CI/CD build (GitHub Actions) will fail, using commit and
pipeline-history signals. Exposed as an API and a dashboard, monitored for drift and performance, and kept
fresh by an automated retrain, revalidate, promote-or-reject loop.

| | |
|---|---|
| **Problem** | Failed CI runs waste developer time and compute and delay releases. Flagging risky runs early lets teams review, split or fix a change before burning a pipeline. |
| **Data** | 96,258 real GitHub Actions runs from 30 large open-source repos (Feb 2025 to Apr 2026), from the public [Mendeley CI/CD failure-forecasting dataset](https://data.mendeley.com/datasets/mggwn7rj9f). 8% failures. |
| **Model** | A no-ML baseline rule plus Logistic Regression, Random Forest, XGBoost and LightGBM, compared on a time-based split and **selected on a validation slice**. Production model: Random Forest, **test ROC-AUC 0.87, PR-AUC 0.56** (random = 0.10, simple rule = 0.52), p95 latency about 20 ms. |
| **Likely cause** | For 1,408 real failed runs, the failed jobs and GitHub error annotations were fetched and classified (test, build, dependency, lint/policy, timeout, infrastructure, other): **79% accuracy on a held-out hand-checked sample**. Each prediction returns the pipeline's cause profile ("Likely cause: test failure, 73% of this pipeline's 30 past failures"); in a backtest the pipeline's top cause matched the next failure **81%** of the time. Details: [docs/CAUSES.md](docs/CAUSES.md). |
| **MLOps** | DVC, pandera validation, MLflow tracking and registry, pytest (103 tests), Docker, GitHub Actions CI/CD, FastAPI, Streamlit, Prometheus and Grafana, PSI drift detection, champion/challenger gate. |

## Architecture

```mermaid
flowchart LR
  subgraph Data pipeline
    A[Mendeley dataset /<br/>GitHub Actions API collector] --> B[Ingest + adapt<br/>to data contract]
    B --> C{pandera<br/>validation gate}
    C -- fail --> X[Batch rejected]
    C -- pass --> D[(DVC-versioned<br/>raw + features)]
  end
  D --> E[Train 4 models<br/>time-based split]
  E --> F[(MLflow tracking<br/>+ model registry)]
  F --> G{Promotion gate<br/>quality + beats champion}
  G -- promote --> H[models/production]
  G -- reject --> F
  H --> I[FastAPI service<br/>Docker]
  I --> J[Streamlit dashboard]
  I --> K[Prometheus + Grafana]
  I --> L[(Prediction log<br/>+ ground-truth feedback)]
  L --> M[Drift + live performance<br/>monitoring]
  N[New CI runs] --> M
  M -- drift / drop --> E
```

## Rubric mapping

| # | Requirement | Where |
|---|---|---|
| 1 | Problem & data | This README, `docs/REPORT.md`, `src/cicd_predictor/data/adapt_mendeley.py`, `collect_github.py` |
| 2 | Data pipeline (source, ingestion, validation, versioning) | `data/adapt_mendeley.py` → `data/validate.py` (pandera contract) → `features.py`; `dvc.yaml` stages |
| 3 | Model development (train, compare, justify) | `train.py`, `model.py`: naive baseline + 4 models, selection on validation, test reported once; `reports/model_comparison.csv`; dashboard "Models" tab |
| 4 | Experiment & model tracking | MLflow (`mlflow.db`): every run logs params, metrics and data-version hash; registry with `champion`/`challenger` aliases and gate tags |
| 5 | Automated testing | `tests/`: data contract, leakage, online/offline parity, model quality, behavioural, latency, gate, API, failure causes, pipeline health check (103 tests) |
| 6 | Repeatable deployment | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` + `cd.yml` (GHCR image), `render.yaml` (public deploy on Render, redeploys only after CI passes) |
| 7 | Production application | FastAPI (`/predict`, `/predict/batch`, `/feedback`, `/model`, `/monitoring/summary`, `/monitoring/recent`, `/monitoring/drift`, `/metrics`) + Streamlit dashboard |
| 8 | Monitoring | Latency, errors, confidence, prediction distribution, live accuracy/F1 from feedback, PSI data and prediction drift, Prometheus/Grafana |
| 9 | Feedback loop | `pipeline/feedback_loop.py` + `pipeline/promote.py`; `.github/workflows/retrain.yml`; 4 demo scenarios (below) |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install

# put final_research_dataset_MASTER.csv in data/external/ (download from Mendeley, link above)
make pipeline        # ingest -> validate -> features -> train 4 models -> register -> promote
make test            # 103 tests
make api             # http://localhost:8000/docs
make dashboard       # http://localhost:8501   (in a second terminal)
make mlflow-ui       # http://localhost:5000   (in a third terminal)
make traffic         # replay real runs against the API so monitoring has data
```

No dataset handy? `make synthetic && make train` runs everything on the built-in simulator.

Full stack in Docker: `docker compose up --build` (API :8000, dashboard :8501, MLflow :5000, Prometheus :9090, Grafana :3000).

## Feedback-loop demo (the MLOps story)

The model is trained on runs up to **28 Feb 2026**. Later months arrive as "new production data".

| Command | Scenario | Result |
|---|---|---|
| `make demo-ok` | Real March 2026 runs (22k) | Live PR-AUC 0.56, ROC-AUC 0.89, 1 of 20 features drifted. **No retrain, model kept.** |
| `make demo-corrupt` | Batch with negative line counts and invalid outcomes | **Stopped at the validation gate**, nothing ingested |
| `make demo-drift` | Drifted month: new contributors, 6x larger changes, nightly builds breaking | 10 features drifted, failure rate 6.9% → 20%, live F1 dropped to 0.46. **Retrained → LightGBM selected → promoted** (PR-AUC 0.572 vs champion 0.510) |
| `make demo-reject` | Broken label source (outcomes random) | Live ROC-AUC 0.50. **Retrained → candidate failed the gate (F1 0.37 < 0.45, worse than champion) → rejected**; the suspect batch is **quarantined** (`data/quarantine/`) and removed from the training data |

`make demo-reset` returns to the initial state. All steps are also runnable from the dashboard's "Feedback loop" tab.

## API example

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "repo": "numpy/numpy", "workflow": "ci", "event": "pull_request", "actor": "new-contributor",
  "commit_message": "bump dependencies", "additions": 850, "deletions": 120,
  "changed_files": ["numpy/core/x.py", "requirements.txt", ".github/workflows/ci.yml"]
}'
# {"failure_probability": 0.7589, "will_fail": true, "risk_level": "high", "confidence": 0.7589, "prediction_id": 1, "model_version": 1}
```

Send the real outcome later (for example from a CI webhook): `POST /feedback {"prediction_id": 1, "failed": true}`.

## Collecting fresh data from GitHub

```bash
export GITHUB_TOKEN=...   # any token with public read
python -m cicd_predictor.data.collect_github --repos psf/requests pallets/flask --max-runs 300 \
    --out data/incoming/github_batch.csv
python -m cicd_predictor.pipeline.feedback_loop data/incoming/github_batch.csv
```

The collector also labels the failure cause (tests, lint, build, dependency, infra) from the failed step name.

**Likely causes for past failures** (what the API's `likely_cause` is built from) come from a separate collector and DVC stages:
`scripts/collect_failure_causes.py` → `cicd_predictor.causes` → `data/validate_causes.py` → `cicd_predictor.cause_eval`.
See [docs/CAUSES.md](docs/CAUSES.md) for the data, the hand-checked accuracy and the backtest.

## Project layout

```
src/cicd_predictor/
  data/        schema (contract), adapt_mendeley, collect_github, synthetic simulator, validate (pandera)
  features.py  leak-free feature engineering + online HistoryStore
  model.py     model zoo, ModelBundle, metrics
  train.py     compare models, MLflow tracking + registry
  api/         FastAPI service
  monitoring/  PSI/KS drift, prediction log
  pipeline/    promote (gate), feedback_loop
dashboard/     Streamlit app
tests/         pytest suite
scripts/       drift / traffic simulators
monitoring/    Prometheus + Grafana provisioning
.github/       CI, CD, scheduled retraining
```

## Public deployment (Render, free plan)

`render.yaml` is a Render Blueprint that creates two free web services from the same Dockerfile:
`cicd-failure-api` (FastAPI, `/docs`, `/health`) and `cicd-failure-dashboard` (Streamlit, talks to the API over HTTPS).
Both redeploy automatically on every push to `main`, but only after the GitHub CI checks pass.

1. Sign in at render.com with GitHub and allow access to this repository.
2. New > Blueprint > pick this repo > Apply. When asked for `API_URL`, paste the API service's URL
   (`https://cicd-failure-api-xxxx.onrender.com`; it can be set later under the dashboard service's Environment).
3. Check `https://<api>.onrender.com/health` returns `{"status":"ok","model_loaded":true}`, then send traffic:
   `python scripts/simulate_traffic.py data/incoming/batch_2026-03.csv --n 300 --api https://<api>.onrender.com`.

The API image is about 360 MB in memory with the Random Forest loaded, within the free plan's 512 MB.

## Automated retraining in GitHub Actions (DVC remote + model registry)

`.github/workflows/retrain.yml` runs every Monday (and on demand from the Actions tab, "Run workflow").
It needs no external account and no secrets: storage is a GitHub Release of this repo, tag `mlops-store`.

- **DVC remote.** `.dvc/config` points DVC at the folder `.dvc-store/`. `scripts/mlops_store.py` mirrors it to the
  release (one asset per content-addressed DVC object), so `dvc pull` / `dvc push` work in CI. The raw Mendeley file
  is tracked too (`data/external/*.dvc`); on the very first run the workflow downloads it from Mendeley, checks its
  md5, and rebuilds `data/raw/runs.csv` with `dvc repro ingest`, failing if the hashes differ from `dvc.lock`.
- **Model registry.** MLflow's tracking + registry database (`mlflow.db`) and the decision logs are saved to the same
  release after every run, so registry versions continue across runs. The current production Random Forest is
  registered as v1 with alias `champion`; each retrain registers its candidate as the next version, tagged with the
  gate decision (`gate_decision`, `gate_reason`). `mlflow ui --backend-store-uri sqlite:///mlflow.db` on the
  downloaded `retrain-evidence` artifact shows the runs and versions.

One run:

1. Restore data and registry, then collect fresh CI runs from the GitHub API (`config/repos.txt`), or take the next
   held-out Mendeley batch (`source: holdout`).
2. Validate the batch, score it with the production model, and check for drift (PSI), a performance drop and label shift.
3. If a trigger fires (or `force` is set): retrain all models, register the candidate, and run the promotion gate
   against production on the same latest data.
4. **Promoted:** the test suite runs against the new model, the grown dataset becomes a new DVC version, and a PR
   with `dvc.lock` + `models/production` is opened. Merging it runs CI, and Render redeploys the API.
   **Rejected:** production is untouched, the batch is quarantined, and the decision is still logged and registered.
   **No trigger:** the batch joins the training data (new DVC version via PR); the model is kept.
5. The job summary shows the decision and the metric table; the `retrain-evidence` artifact has the reports and `mlflow.db`.

## Methodology notes (for the viva)

- **No look-ahead in history features.** A run's outcome only counts as history once that run has *finished*
  (start + duration), exactly like production, where the API learns outcomes through `/feedback`. In this data,
  24% of runs start while the previous run of the same workflow is still running, so this matters.
  `test_unfinished_runs_are_not_history` checks it, and `test_history_store_matches_batch_features` checks that
  the API computes exactly the same features as training.
- **Selection on validation, test reported once.** Models are compared on a validation slice (the last 15% of the
  training period); the winner is chosen there, within the latency budget, and the test set is only reported.
- **Naive baseline.** "Predict this workflow's recent failure rate" already gets PR-AUC 0.52. The ML models add about
  0.04 to 0.05 on top, mostly by combining history with change size and timing. Most of the signal is pipeline history.
- **Close call.** The four ML models are within 0.01 PR-AUC of each other on test; Random Forest was best on validation.
- **Constant features dropped.** The Mendeley data has no per-file paths, so the 9 file-type features are always 0.
  Training detects and drops constant features automatically (recorded in the model metadata and MLflow);
  they become active with data from the GitHub collector.

## Known limitations

- The Mendeley file has no per-file paths or failure causes. Causes were added from the GitHub API for runs GitHub
  still keeps (21 Feb to 18 Apr 2026). Raw logs had expired, so they are classified from job names and error annotations
  (79% accurate on a hand-checked sample); 63 of the 129 pipelines with failures have too few for their own profile and get the overall shares.
- The free Render plan sleeps after about 15 idle minutes (first request then takes about a minute) and its disk is
  not persistent, so the live prediction log resets on each redeploy. `/admin/reload` has no authentication,
  which is fine for a demo but would need a token in a real deployment.
- The drift and broken-label scenarios are simulated from real batches. The March and April 2026 batches are real.
- History features (recent failure rate, author record) are the strongest signals, so brand-new repos start with priors.
