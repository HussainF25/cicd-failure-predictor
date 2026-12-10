# Final demo script (about 12 minutes)

**Before the demo:** run `make demo-reset`, then start `make api`, `make dashboard` and `make mlflow-ui` in three terminals
(or `docker compose up`). Open tabs: dashboard (:8501), API docs (:8000/docs), MLflow (:5000), GitHub Actions page.

| Time | Speaker | What to show | What to say |
|---|---|---|---|
| 0:00 | Member 1 | README top table | The problem: failed CI runs waste time and compute. We predict failure before the run starts. |
| 1:00 | Member 1 | `data/adapt_mendeley.py`, `reports/validation.json` | 303k raw records reduced to 96k clean GitHub Actions runs from 30 repos. Data contract and validation gate. DVC versions the data. |
| 2:30 | Member 1 | `make demo-corrupt` in a terminal | A corrupt batch is stopped at validation before it can poison the model. |
| 3:00 | Member 2 | Dashboard "Models" tab + MLflow UI | Baseline rule + 4 models on a time-based split, chosen on validation. Why PR-AUC (8% positives). Random Forest wins narrowly; ML beats the simple rule by about 0.05 PR-AUC. Registry versions and aliases. |
| 5:00 | Member 3 | Dashboard "Predict" tab: click the three scenario buttons (see below) | Live predictions with a PASS/FAIL verdict, the reasons and a plain-language explanation. Then show the CI workflow run on GitHub (tests, Docker build, smoke test) and the CD workflow. |
| 7:00 | Member 4 | `make traffic`, then dashboard "Monitoring" and "Drift" tabs (+ Grafana) | Latency, error rate, confidence, live accuracy from feedback, PSI drift per feature. |
| 8:30 | Member 5 | Dashboard "Feedback loop": run `batch_2026-03` | Real new month: no drift, model kept. Not every change needs a retrain. |
| 9:30 | Member 5 | Run `drifted_2026-05` | Drift and performance drop detected → retrain → LightGBM beats champion → promoted and hot-reloaded into the API. Show the new version in MLflow. |
| 10:30 | Member 5 | Run `noisy_labels_2026-06` | Bad labels → retrain → gate rejects → production untouched, batch quarantined. Show the decision log. |
| 11:30 | Member 1 | README "Known limitations" | Limitations and next steps: GitHub collector for cause labels, PR bot comments, cloud deployment. |

## Live prediction scenarios (Predict tab)

Each button fills in a real repository and workflow from the training data and scores it live. The scores below were
checked against production model v1 (threshold 0.71) for every hour of a full week, so the verdict does not depend
on when the demo runs. "Mixed" means the verdict flips depending on the hour.

| Button | Run | Score range | Strict (0.81) | Balanced (0.71) | Sensitive (0.56) |
|---|---|---|---|---|---|
| Broken pipeline, risky change | strapi/strapi #39957485, author Adzouz, push, "wip: fix broken tests", 850+/120- lines, 25 files | 94–97% | FAIL | FAIL | FAIL |
| Healthy pipeline, small docs fix | docker/cli #1895642, author thaJeztah, pull request on a side branch, "Update docs", 5+/2- lines, 1 file | 8–14% | PASS | PASS | PASS |
| Flaky pipeline, work-in-progress PR | docker/cli #13745641, author austinvazquez, pull request on a side branch, "wip: fix broken tests", 850+/120- lines, 25 files | 75–81% | mixed | FAIL | FAIL |

Keep sensitivity on **balanced** for the demo. Screenshots: `docs/screenshots/demo-*.png`.

**How the reasons work.** For each factor (the pipeline's recent record, the author's record, change size, commit message,
timing, trigger, time since the last run) the API swaps that factor for the value of a typical training run, scores the
run again and reports the difference in points. Only factors that move the score by at least 1 point are listed, and only
features the production model actually uses are tested (the file-type features in `dropped_features` are never cited).

**Can it pinpoint the error?** No. The model only sees the run's metadata: pipeline and author history, change size,
commit message, timing and trigger. It does not read the code, the diff or the build logs, so it can say *how likely*
a run is to fail and *which factors* drive that, but not *which test or line* will break. The biggest driver in practice
is the pipeline's own recent record.

## Redeploying on Render after merging

1. Merge the pull request into `main` and wait for the CI workflow to go green.
2. Render dashboard → **cicd-failure-api** → **Manual Deploy** → **Deploy latest commit**. Wait for "Live".
3. Render dashboard → **cicd-failure-dashboard** → **Settings**: check that the Docker command is
   `python -m streamlit run dashboard/app.py --server.address 0.0.0.0 --server.headless true --browser.gatherUsageStats false`
   and that **Environment** has `STREAMLIT_SERVER_PORT=10000` and `API_URL` set to the API's https URL.
   (A Blueprint sync applies these from `render.yaml`; a service created by hand needs them set here.)
4. **cicd-failure-dashboard** → **Manual Deploy** → **Deploy latest commit**.
5. Open the API's `/health` and then the dashboard once, a few minutes before presenting: free instances sleep after
   ~15 minutes idle and take about a minute to wake up.

## Backup plan
- If the API is down, the dashboard shows the error. Run `make api` again; the model loads from `models/production` in a few seconds.
- If the network is down, everything runs locally. No cloud dependency during the demo.
- Screenshots of each step are worth taking the night before and keeping in `docs/screenshots/`.
