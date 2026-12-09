# Final demo script (about 12 minutes)

**Before the demo:** run `make demo-reset`, then start `make api`, `make dashboard` and `make mlflow-ui` in three terminals
(or `docker compose up`). Open tabs: dashboard (:8501), API docs (:8000/docs), MLflow (:5000), GitHub Actions page.

| Time | Speaker | What to show | What to say |
|---|---|---|---|
| 0:00 | Member 1 | README top table | The problem: failed CI runs waste time and compute. We predict failure before the run starts. |
| 1:00 | Member 1 | `data/adapt_mendeley.py`, `reports/validation.json` | 303k raw records reduced to 96k clean GitHub Actions runs from 30 repos. Data contract and validation gate. DVC versions the data. |
| 2:30 | Member 1 | `make demo-corrupt` in a terminal | A corrupt batch is stopped at validation before it can poison the model. |
| 3:00 | Member 2 | Dashboard "Models" tab + MLflow UI | Baseline rule + 4 models on a time-based split, chosen on validation. Why PR-AUC (8% positives). Random Forest wins narrowly; ML beats the simple rule by about 0.05 PR-AUC. Registry versions and aliases. |
| 5:00 | Member 3 | API `/docs`: run `/predict` with a risky change, then a docs-only change | Real-time predictions with a risk level. Show the CI workflow run on GitHub (tests, Docker build, smoke test) and the CD workflow. |
| 7:00 | Member 4 | `make traffic`, then dashboard "Monitoring" and "Drift" tabs (+ Grafana) | Latency, error rate, confidence, live accuracy from feedback, PSI drift per feature. |
| 8:30 | Member 5 | Dashboard "Feedback loop": run `batch_2026-03` | Real new month: no drift, model kept. Not every change needs a retrain. |
| 9:30 | Member 5 | Run `drifted_2026-05` | Drift and performance drop detected → retrain → LightGBM beats champion → promoted and hot-reloaded into the API. Show the new version in MLflow. |
| 10:30 | Member 5 | Run `noisy_labels_2026-06` | Bad labels → retrain → gate rejects → production untouched, batch quarantined. Show the decision log. |
| 11:30 | Member 1 | README "Known limitations" | Limitations and next steps: GitHub collector for cause labels, PR bot comments, cloud deployment. |

## Backup plan
- If the API is down, the dashboard shows the error. Run `make api` again; the model loads from `models/production` in a few seconds.
- If the network is down, everything runs locally. No cloud dependency during the demo.
- Screenshots of each step are worth taking the night before and keeping in `docs/screenshots/`.
