# AI CI/CD Failure Predictor: Project Report (draft)

*MS Data Science Capstone: Production AI & MLOps. Team: Hussain Farooqui, Areeb Younus, Shariq Ahmed Farid. Date: **[TODO: submission date]**.*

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
- **History (leak-free):** workflow failure rate over the last 10 finished runs, last finished run failed, current failure streak, hours since the last finished run, author's prior finished runs and smoothed failure rate.

A run only counts as history once it has **finished** (start time + duration earlier than the current run's start).
In this data 24% of runs start while the previous run of the same workflow is still running, so a naive "previous row"
shift would leak outcomes that were not yet known. The offline pipeline replays start and finish events through the
same `HistoryStore` the API uses, and a test checks that training and serving compute identical features.

The Mendeley data has no per-file paths, so the 9 file-type features (source/test/docs/CI/dependency counts and flags)
are always zero. Training drops constant features automatically, so the model uses **20 features**.

## 4. Models and results
Time-based split: oldest 80% for training, of which the last 15% is a **validation slice** used to tune each model's
threshold and to **choose the model**; the newest 20% is the test set, reported once and never used for selection.

| Model | Validation PR-AUC | Test PR-AUC | Test ROC-AUC | Test F1 | Precision | Recall | p95 latency |
|---|---|---|---|---|---|---|---|
| Baseline rule: recent failure rate (no ML) | 0.491 | 0.515 | 0.838 | 0.503 | 0.446 | 0.577 | 0.6 ms |
| Logistic Regression | 0.553 | 0.556 | 0.863 | 0.525 | 0.523 | 0.528 | 6.0 ms |
| **Random Forest (selected)** | **0.585** | 0.562 | 0.866 | 0.522 | 0.622 | 0.450 | 19.7 ms |
| XGBoost | 0.577 | 0.562 | 0.868 | 0.526 | 0.542 | 0.511 | 3.6 ms |
| LightGBM | 0.577 | 0.561 | 0.866 | 0.527 | 0.554 | 0.502 | 4.3 ms |

Test-set failure rate is 10.2%, so a random model would have PR-AUC around 0.10. **Random Forest was selected** because it
had the best validation PR-AUC within the 50 ms latency budget. On the test set the four ML models are within 0.01 of
each other, so this is a close call rather than a clear win; the honest conclusion is that tree ensembles and logistic
regression perform similarly here.

**What the ML adds over a simple rule:** predicting each workflow's recent failure rate already reaches PR-AUC 0.52.
The models add about 0.04 to 0.05 PR-AUC (and +0.03 ROC-AUC) by combining pipeline history with change size, timing,
reruns and author history. Most of the predictive signal is pipeline history.

## 4b. Identifying likely causes
For 1,892 failed runs from the dataset, the GitHub API was queried for the failed jobs and their error annotations
(raw logs had expired; runs before 21 Feb 2026 were deleted, leaving 1,408 runs). A rule-based classifier assigns one of
test, build, dependency, lint/policy, timeout, infrastructure or other. On a held-out, hand-checked sample of 100 runs it is
**79% accurate (95% CI 70 to 86%)**, ahead of a TF-IDF + logistic-regression text classifier (76%). Each pipeline gets a cause
profile, and `/predict` returns it as `likely_cause`. In a backtest (profiles from failures before 1 Apr 2026, scored on the 792 later failures),
a pipeline's own top cause was right **81%** of the time, against 32% for always guessing the most common cause. Full write-up: `docs/CAUSES.md`.

## 5. System architecture
See the diagram in README.md. Components: data adapter and GitHub collector, validation, DVC, training with MLflow
tracking and registry, promotion gate, FastAPI service in Docker, Streamlit dashboard, Prometheus and Grafana, and the feedback loop.

## 6. Testing
103 automated tests run in GitHub Actions on every push:
data contract and validation, labeling rules, dataset adapter, feature leakage (including runs still in progress), online/offline feature parity, model
quality against the baseline, behavioural tests (risky change scores above a docs-only change), latency budget,
drift detection, promotion gate rejection, API contract, errors and metrics, and the failure-cause classifier, profile lookup, validation gate and `likely_cause` API field.

## 7. Deployment
Docker image (API, dashboard and jobs) and docker-compose for the full stack. GitHub Actions CI (lint, tests, smoke pipeline,
image build, container smoke test) and CD (publish to GHCR). A Render Blueprint (`render.yaml`) deploys the API and dashboard as two free public web services that redeploy only after CI passes. Live API: **[TODO: https://...onrender.com/docs]**, dashboard: **[TODO: https://...onrender.com]**.

## 8. Monitoring
Prediction log with ground-truth feedback (live precision, recall, F1 and PR-AUC), latency, error rate, prediction
distribution, PSI and KS input drift per feature, prediction drift, Prometheus metrics and a Grafana dashboard.

## 9. MLOps feedback loop: results
| New data | Detection | Action | Outcome |
|---|---|---|---|
| March 2026 (real) | Live PR-AUC 0.56, ROC-AUC 0.89; 1 of 20 features drifted (author history, expected as the dataset grows) | none needed | Champion kept |
| Corrupt batch | Validation failed (negative counts, invalid outcomes) | blocked | Nothing ingested |
| Drifted month (simulated from April) | 10 features drifted; failure rate 6.9% → 20%; live F1 0.46, PR-AUC 0.50 | Retrained baseline + 4 models | LightGBM selected on validation; test PR-AUC 0.572 vs champion 0.510 → **promoted** (v2), API hot-reloaded |
| Broken labels (simulated) | Live ROC-AUC 0.50; failure rate 18.8% → 30.6% | Retrained | Candidate F1 0.37 < 0.45 and below champion → **rejected**; batch **quarantined** and removed from training data |

Screenshots: **[TODO: add screenshots of the dashboard tabs, MLflow runs and registry, and the GitHub Actions runs.]**

## 10. Limitations and future work
- The public dataset lacks per-file paths and failure causes. Causes were recovered from the GitHub API for runs still kept (Feb to Apr 2026), from job names and annotations only, because logs had expired.
- Two of the loop scenarios are simulated from real data. The scheduled `retrain.yml` runs the same loop automatically in GitHub Actions, with a GitHub Release as the DVC remote and MLflow registry store (README, "Automated retraining").
- `dvc.lock` records the data and model hashes; the data itself is pushed to the DVC remote (release `mlops-store`) by the retrain workflow.
- `/admin/reload` has no authentication (acceptable for a demo).
- Next steps: a PR bot that comments the risk score, per-repo calibration, and SHAP explanations per prediction.
