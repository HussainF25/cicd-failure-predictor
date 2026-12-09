# AI CI/CD Failure Predictor: Project Report (draft)

*MS Data Science Capstone: Production AI & MLOps. Team: [names]. Date: [date].*

## 1. Problem
Continuous integration pipelines fail often, and each failure costs developer waiting time, CI compute minutes
and delayed merges. In our data, 8% of GitHub Actions runs in large open-source projects fail. If a team knew, at
commit time, which runs are likely to fail, it could review risky changes first, run fast checks before expensive
ones, or warn the author.

**Goal:** predict the probability that a pipeline run will fail using only information available before it runs,
and serve that prediction in a monitored, self-improving production system.

**Success metrics:** PR-AUC (primary, because classes are imbalanced), ROC-AUC, F1, recall of failures, p95 latency under 50 ms.

## 2. Data
- **Source:** public Mendeley dataset "A comprehensive GitHub Actions dataset for CI/CD pipeline failure forecasting" (303,079 records).
- **Selection:** GitHub Actions runs with a timestamp, from CI events (push, pull request, schedule, manual), with a success or failure outcome:
  **96,258 runs, 30 repositories, 288 workflows, Feb 2025 to Apr 2026, 8.0% failures.**
- **Time split used for the MLOps story:** runs up to 28 Feb 2026 (53,838 runs, 22 repos) form the training set.
  March 2026 (22,140) and April 2026 (20,280) are held back as new production data.
- **Validation:** a pandera data contract (types, ranges, allowed values, row-level consistency rules, volume and failure-rate bounds) blocks bad batches.
- **Versioning:** DVC pipeline (`dvc.yaml`); every MLflow run is tagged with the data hash.

## 3. Features
All features are known before the run starts:
- **Change:** files changed, lines added and deleted, log churn, file-type counts (source, test, docs, CI config, dependency manifests), docs-only flag.
- **Context:** event type, default branch, hour, weekday, off-hours, rerun attempt, commit message keywords (fix, wip, revert) and length.
- **History (leak-free, shifted):** workflow failure rate over the last 10 runs, previous run failed, current failure streak, hours since the last run, author's prior runs and smoothed failure rate.

## 4. Models and results
Time-based split: oldest 80% for training (last 15% of that for threshold tuning), newest 20% for testing.

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | p95 latency |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.587** | **0.880** | **0.557** | 0.516 | 0.605 | 6.3 ms |
| Random Forest | 0.581 | 0.878 | 0.526 | 0.601 | 0.468 | 110.6 ms |
| XGBoost | 0.572 | 0.875 | 0.521 | 0.565 | 0.483 | 5.9 ms |
| LightGBM | 0.570 | 0.874 | 0.514 | 0.567 | 0.470 | 4.4 ms |

Test-set failure rate is 10.2%, so a random model would have PR-AUC around 0.10. **Logistic Regression was selected:**
it had the best PR-AUC and F1, low latency and interpretable coefficients. The strongest signals are pipeline history
(recent failure rate, previous run failed) and change size.

## 5. System architecture
See the diagram in README.md. Components: data adapter and GitHub collector, validation, DVC, training with MLflow
tracking and registry, promotion gate, FastAPI service in Docker, Streamlit dashboard, Prometheus and Grafana, and the feedback loop.

## 6. Testing
47 automated tests run in GitHub Actions on every push:
data contract and validation, labeling rules, dataset adapter, feature leakage, online/offline feature parity, model
quality against the baseline, behavioural tests (risky change scores above a docs-only change), latency budget,
drift detection, promotion gate rejection, and API contract, errors and metrics.

## 7. Deployment
Docker image (API, dashboard and jobs) and docker-compose for the full stack. GitHub Actions CI (lint, tests, smoke pipeline,
image build, container smoke test) and CD (publish to GHCR, trigger the Render deploy hook). [Add the deployed URL here.]

## 8. Monitoring
Prediction log with ground-truth feedback (live precision, recall, F1 and PR-AUC), latency, error rate, prediction
distribution, PSI and KS input drift per feature, prediction drift, Prometheus metrics and a Grafana dashboard.

## 9. MLOps feedback loop: results
| New data | Detection | Action | Outcome |
|---|---|---|---|
| March 2026 (real) | Live PR-AUC 0.62, ROC-AUC 0.89; 1 of 29 features drifted (author history, expected) | none needed | Champion kept |
| Corrupt batch | Validation failed (negative counts, invalid outcomes) | blocked | Nothing ingested |
| Drifted month (simulated from April) | 10 features drifted (prediction PSI 1.65); live F1 0.46, PR-AUC 0.51 | Retrained 4 models | LightGBM PR-AUC 0.576 vs champion 0.518 → **promoted** (v2), API hot-reloaded |
| Broken labels (simulated) | Live ROC-AUC 0.50 | Retrained | Candidate F1 0.35 < 0.45 and below champion → **rejected**, production unchanged |

## 10. Limitations and future work
- The public dataset lacks per-file paths and failure causes. The GitHub collector provides both, enabling the cause classifier.
- Two of the loop scenarios are simulated from real data. The scheduled `retrain.yml` uses live GitHub data once a DVC remote is configured.
- Next steps: a PR bot that comments the risk score, per-repo calibration, and SHAP explanations per prediction.
