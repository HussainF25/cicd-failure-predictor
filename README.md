# AI CI/CD Failure Predictor

**MS Data Science Capstone: Production AI & MLOps (Category G, project 19)**

Predicts, *before a pipeline runs*, whether a CI/CD build (GitHub Actions) will fail, using commit and
pipeline-history signals. Exposed as an API and a dashboard, monitored for drift and performance, and kept
fresh by an automated retrain, revalidate, promote-or-reject loop.

| | |
|---|---|
| **Problem** | Failed CI runs waste developer time and compute and delay releases. Flagging risky runs early lets teams review, split or fix a change before burning a pipeline. |
| **Data** | 96,258 real GitHub Actions runs from 30 large open-source repos (Feb 2025 to Apr 2026), from the public [Mendeley CI/CD failure-forecasting dataset](https://data.mendeley.com/datasets/mggwn7rj9f). 8% failures. |
| **Model** | Logistic Regression, Random Forest, XGBoost and LightGBM compared on a time-based split. Production model: **ROC-AUC 0.88, PR-AUC 0.59** (baseline 0.10), recall 0.61 at precision 0.52, p95 latency about 6 ms. |
| **MLOps** | DVC, pandera validation, MLflow tracking and registry, pytest (47 tests), Docker, GitHub Actions CI/CD, FastAPI, Streamlit, Prometheus and Grafana, PSI drift detection, champion/challenger gate. |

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
| 3 | Model development (train, compare, justify) | `train.py`, `model.py`; `reports/model_comparison.csv`; dashboard "Models" tab |
| 4 | Experiment & model tracking | MLflow (`mlflow.db`): every run logs params, metrics and data-version hash; registry with `champion`/`challenger` aliases and gate tags |
| 5 | Automated testing | `tests/`: data contract, leakage, online/offline parity, model quality, behavioural, latency, gate, API (47 tests) |
| 6 | Repeatable deployment | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` + `cd.yml` (GHCR image, Render deploy hook) |
| 7 | Production application | FastAPI (`/predict`, `/predict/batch`, `/feedback`, `/model`, `/monitoring/summary`, `/metrics`) + Streamlit dashboard |
| 8 | Monitoring | Latency, errors, confidence, prediction distribution, live accuracy/F1 from feedback, PSI data and prediction drift, Prometheus/Grafana |
| 9 | Feedback loop | `pipeline/feedback_loop.py` + `pipeline/promote.py`; `.github/workflows/retrain.yml`; 4 demo scenarios (below) |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install

# put final_research_dataset_MASTER.csv in data/external/ (download from Mendeley, link above)
make pipeline        # ingest -> validate -> features -> train 4 models -> register -> promote
make test            # 47 tests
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
| `make demo-ok` | Real March 2026 runs (22k) | Live PR-AUC 0.62, ROC-AUC 0.89, 1 of 29 features drifted. **No retrain, model kept.** |
| `make demo-corrupt` | Batch with negative line counts and invalid outcomes | **Stopped at the validation gate**, nothing ingested |
| `make demo-drift` | Drifted month: new contributors, 6x larger changes, nightly builds breaking | 10 features drifted, live F1 dropped to 0.46. **Retrained → LightGBM won → promoted** (PR-AUC 0.576 vs 0.518) |
| `make demo-reject` | Broken label source (outcomes random) | Live ROC-AUC 0.50. **Retrained → candidate failed the gate (F1 0.35 < 0.45, worse than champion) → rejected**, production untouched |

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
When those labels exist, a second model predicts the likely cause.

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

## Known limitations

- The Mendeley file has no per-file paths or failure causes. File-type features and the cause model become active
  with data from the GitHub collector.
- The drift and broken-label scenarios are simulated from real batches. The March and April 2026 batches are real.
- History features (recent failure rate, author record) are the strongest signals, so brand-new repos start with priors.
