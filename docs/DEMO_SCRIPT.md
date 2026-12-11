# Final demo script (about 12 minutes)

**Everything runs on the live site.** Open the Render dashboard URL a few minutes early (free instances sleep after
~15 minutes idle). Every number on the site comes from a real run: the recorded pipeline and feedback-loop results in
`showcase/` were produced by `scripts/build_showcase.py`, which runs the real pipeline end to end and re-scores
nothing by hand. Open tabs: dashboard, API docs (`/docs` on the API URL), GitHub Actions page.

| Time | Speaker | What to show | What to say |
|---|---|---|---|
| 0:00 | Member 1 | Dashboard **🧭 How it works** | The problem: failed CI runs waste time and compute; we predict failure before the run starts. The 9 cards map every mandatory output to where it lives, with live numbers. |
| 1:00 | Member 1 | **🗂️ Data pipeline** tab | 303k raw records → 96k clean runs from 30 repos (funnel). Click **Validate the real March 2026 batch** (passes) and **Validate the corrupt batch** (rejected, with the broken rules listed). DVC lock shows the versioned outputs. |
| 3:00 | Member 2 | **📊 Models & experiments** tab | Baseline rule + 4 models on a time-based split, chosen on validation. Why PR-AUC (about 8% failures). Registry versions, aliases and the promotion gate. The experiment runs come from the MLflow database. |
| 5:00 | Member 3 | **🔮 Predict** tab: the three scenario buttons (below) | Big PASS/FAIL verdict, reasons in plain words, and the reality check: what those pipelines actually did in Mar–Apr 2026. Open the JSON expander to show the real API call. Then the CI run on GitHub (tests, Docker build, smoke test). |
| 7:00 | Member 4 | **📈 Monitoring** tab: click **Send one real week (2–8 Mar 2026)** | 3,416 real runs are sent to the live API and their true outcomes fed back. Latency, error rate, confidence, live F1 against the test score, API memory, cost KPIs. Then **Send 3,000 drifted runs (simulated)**: PSI drift turns red. |
| 9:00 | Member 5 | **🔁 Feedback loop** tab | The recorded loop over four batches: real March (kept), corrupt (rejected at validation), drifted (retrained, LightGBM v2 promoted and hot-reloaded into the API), noisy labels (retrained, gate rejects v3, batch quarantined). |
| 10:30 | Member 5 | GitHub → Actions → **Feedback loop demo** → Run workflow | Runs the same loop live from the deployed v1 model, in a throwaway copy (production is never replaced). About 3–5 minutes; the run summary shows each step. Start it before the demo if time is short. |
| 11:30 | Member 1 | README "Known limitations" | Limitations and next steps: the model sees metadata only, cause labels, PR bot comments. |

## Live prediction scenarios (Predict tab)

Each button fills in a real repository and workflow from the training data and scores it live. The scores below were
checked against production model v1 (threshold 0.71) for every hour of a full week, so the verdict does not depend
on when the demo runs. "Mixed" means the verdict flips depending on the hour.

| Button | Run | Score range | Strict (0.81) | Balanced (0.71) | Sensitive (0.56) |
|---|---|---|---|---|---|
| Broken pipeline, risky change | strapi/strapi #39957485, author Adzouz, push, "wip: fix broken tests", 850+/120- lines, 25 files | 94–97% | FAIL | FAIL | FAIL |
| Healthy pipeline, small docs fix | docker/cli #1895642, author thaJeztah, pull request on a side branch, "Update docs", 5+/2- lines, 1 file | 8–14% | PASS | PASS | PASS |
| Flaky nightly tests, manual run | duckdb/duckdb #61151043 "NightlyTests", author Mytherin, manual run on the default branch, "Nightly run: storage format changes", 300+/80- lines, 12 files | 79–86% | mixed | FAIL | FAIL |

What actually happened in March–April 2026 (data the model never trained on): the strapi pipeline failed 159 of 159
runs, the docker/cli pipeline 0 of 135, the duckdb nightly 95 of 106. The Predict tab shows this under each verdict.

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
   and that **Environment** has `STREAMLIT_SERVER_PORT=10000` and `API_HOST` (filled in by the Blueprint) or `API_URL`
   set to the API's https URL.
   (A Blueprint sync applies these from `render.yaml`; a service created by hand needs them set here.)
4. **cicd-failure-dashboard** → **Manual Deploy** → **Deploy latest commit**.
5. Open the API's `/health` and then the dashboard once, a few minutes before presenting: free instances sleep after
   ~15 minutes idle and take about a minute to wake up.

## Why the live retrain runs on GitHub Actions

Render's free plan gives each service 512 MB of memory. Retraining five models on 60k+ runs peaks above that
(measured 0.6–1 GB), so a retrain inside the live API would crash it. The live loop therefore runs on a GitHub Actions
runner (`.github/workflows/feedback-loop-demo.yml`, `scripts/run_feedback_demo.py`): it starts a copy of the API with
the deployed model, runs validate → score → detect → retrain → gate → register → promote or reject, and hot-reloads
the promoted model into that copy. The result (report, promoted or rejected model) is attached to the run.
Locally, `make demo-reset` then `python -m cicd_predictor.pipeline.feedback_loop data/incoming/<batch>.csv` does the same.

## Backup plan
- If the API is down, the dashboard shows the error. Run `make api` again; the model loads from `models/production` in a few seconds.
- If the network is down, everything runs locally. No cloud dependency during the demo.
- Screenshots of each step are worth taking the night before and keeping in `docs/screenshots/`.
