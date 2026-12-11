# Workflow health check: predicting pass/fail for a brand-new pipeline

## Why this exists

The production model (Random Forest v1) leans mostly on **history**: how often this workflow and this author
failed recently. A brand-new pipeline has no history, so that model cannot say much about it.

We first tried a "cold-start" model that uses only what is known about the change (size, commit message,
trigger, branch, time) and tested it on repositories it had never seen (GroupKFold by repository, 96,258 runs,
30 repos):

| Approach (unseen repositories) | PR-AUC | ROC-AUC |
|---|---|---|
| Random guessing | 0.080 | 0.50 |
| Change only (no history) | 0.077 | 0.49 |
| History features (what v1 uses) | 0.63 | 0.90 |

The change information in this dataset carries **no signal** on its own. Failures are concentrated in a few
pipelines (the median workflow fails ~1% of the time, the worst 10% fail over 36%), so *how the pipeline is
built* is the natural place to look. That is what this check does.

## What it does

`POST /pipeline/check` (and the **Check a new pipeline** dashboard tab) reads a GitHub Actions workflow file
and reviews it like a DevOps reviewer would. No history is used.

| Level | Points | Examples |
|---|---|---|
| **Error**: the run will fail | 40 | invalid YAML, no trigger/jobs/`runs-on`/steps, typo in a key, `needs:` a missing job, retired runner (`ubuntu-20.04`, `windows-2019`, `macos-13/14`), switched-off action (`upload-artifact@v3`, `cache@v2`), `python-version: 3.10` read as 3.1, disabled `::set-env`, actionlint errors |
| **Risk**: a common failure cause | 10 | no `actions/checkout`, tool used without its setup action, outdated action major, action on `@main`, deprecated runner, secrets on fork PRs, `apt-get install` without `update`, `curl \| bash`, EOL Python/Node, matrix > 10 jobs, `::set-output` |
| **Tip**: good practice | 3 | no `timeout-minutes`, no dependency cache, no `permissions:`, no `concurrency:`, `npm install` instead of `npm ci`, no tests, `continue-on-error` |

Risk score = sum of points (max 100). Verdict: **WILL FAIL** if any error, **RISKY** if score >= 25,
otherwise **LOOKS HEALTHY**. If the `actionlint` binary is installed (it is in the Docker image) its findings
are added, without duplicating ours. Retirement rules carry dates, so a file can be judged `as_of` an old run.

Command line, and in CI on this repo's own workflows:

    python -m cicd_predictor.pipeline_check .github/workflows/*.yml

Examples for the demo: `src/cicd_predictor/pipeline_check/examples/{healthy,risky,broken}.yml`.

## Measuring it honestly

The dataset only has numeric workflow ids, not the files. To test whether the score predicts real failures:

    python scripts/fetch_workflow_yamls.py data/raw/runs.csv          # ~1,200 GitHub API calls, needs gh auth
    python scripts/evaluate_pipeline_check.py data/raw/runs.csv       # writes reports/pipeline_check_eval.{json,md}

The fetch downloads each workflow file at up to 4 commits spread over the data period; each run is matched with
the closest earlier version. The evaluation compares random, the rule score as is, a change-only model, a model
on the pipeline file's findings and structure, both combined, and the history model, all on repositories the
model never saw.

### Results (68,712 runs, 166 workflows, 21 repositories; full table in `reports/pipeline_check_eval.md`)

| Approach (unseen repositories) | PR-AUC | ROC-AUC |
|---|---|---|
| Random guessing | 0.068 | 0.50 |
| **Rule score, no training** | **0.129** | **0.67** |
| Change only (learned) | 0.084 | 0.59 |
| Pipeline file findings (learned) | 0.084 | 0.56 |
| Pipeline file + change (learned) | 0.103 | 0.59 |
| History features (reference, needs past runs) | 0.529 | 0.88 |

* The rule score is about **2x better than random** (90% interval 1.25x to 3.1x across repositories).
* Runs of pipelines rated **RISKY fail 11.1%** of the time, against **4.6% for LOOKS HEALTHY** (2.4x).
* Findings with the strongest link to failure: outdated action versions (58% vs 6%), `apt-get install` without
  update (39% vs 7%), actions on `@main` (21% vs 7%), big matrix (15% vs 6%), secrets on fork PRs (13% vs 5%).
* Learning weights from the files did **not** beat the hand-made score: 21 repositories is too few to learn from.
* It is far weaker than the history model. Once a pipeline has run a few times, history wins; the check covers
  the first runs, when there is nothing else.

## Limits

* Most failures in the data are failing tests, not broken configuration (only ~3% are `startup_failure`).
  A file check can be sure about broken configs, but it cannot know whether the code's tests pass.
* There are only 288 pipelines in 30 repositories, so a model learned from pipeline files has few examples.
* Dynamic workflows (Dependabot, CodeQL default setup) have no file to check.
