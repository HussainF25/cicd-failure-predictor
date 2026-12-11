# Likely failure causes

The project brief asks the system to "predict whether a build will fail **and identify likely causes**".
The failure model answers the first half. This part answers the second: for any pipeline, what usually breaks
when it fails. The answer comes from that pipeline's real past failures on GitHub.

## Pipeline: source → ingestion → validation → versioned data

| Step | What | Where |
|---|---|---|
| Source | GitHub REST API: the jobs of each failed run and the check-run **annotations** (the error lines GitHub shows on the run page) | `scripts/collect_failure_causes.py` |
| Selection | Failed runs from our dataset (Nov 2025 to Apr 2026), up to the 30 newest per pipeline, interleaved so every pipeline is covered, plus 55 older runs to measure retention: **1,892 runs, 164 pipelines** | `data/causes/failed_runs_to_fetch.csv` |
| Ingestion | Collected on Dec 10-11, 2026 with ~4,300 authenticated API calls. Each request's HTTP status is recorded | `data/causes/failure_evidence.jsonl.gz` |
| Validation | pandera contract on evidence and labels, coverage check on the newest 45 days, at most 25% "other", profile shares sum to 1. **Passed** | `data/validate_causes.py` → `reports/cause_validation.json` |
| Versioning | DVC stages `collect_causes` (frozen, needs a token) → `classify_causes` → `validate_causes` → `evaluate_causes`. Hashes are in `dvc.lock` | `dvc.yaml` |

**What GitHub still had (measured, not assumed):**
- Runs before 21 Feb 2026 are deleted (HTTP 404): 483 of the 1,892 runs. Runs from 21 Feb onward returned data: 1,408 runs, 99.9% coverage.
- Raw logs and step details are gone. 56 of the 60 probed jobs returned HTTP 410 for logs, and every job came back with 0 steps.
- Job names, job conclusions and annotations survive. 333 runs have a usable error annotation (for example `FAILED ...::test_x`, `error[E0425]`,
  `The hosted runner lost communication with the server`, `The PR must have a milestone`).

## Classifier

The classifier is rule-based (`src/cicd_predictor/causes.py`). It checks the annotation text first, then failed step names, then the job name.
Roll-up jobs ("All required checks pass", "ci status") are skipped. A job that failed beats sibling jobs that were cancelled
because of it. A failed run in which no job started (for example an invalid workflow file) counts as infrastructure/setup.

Categories: test, build/compile, dependency/install, lint/static or PR-policy check, timeout/cancelled,
infrastructure/runner/workflow setup, and other (the evidence doesn't say).

### Accuracy (hand-checked)

Protocol: the rules were written on the first 406 collected runs and corrected on a first hand-labelled sample
(**dev**, 120 runs). The number to quote comes from a second, fresh random sample (**test**, 100 runs). Those runs were labelled from
their evidence before the rules were scored on them, and no rule changed afterwards. Labels: `data/causes/hand_labels.csv`.

| | Accuracy | 95% CI | Macro-F1 |
|---|---|---|---|
| Rules, dev sample (used for tuning, optimistic) | 0.91 | 0.84 to 0.95 | 0.92 |
| **Rules, held-out test sample** | **0.79** | **0.70 to 0.86** | **0.71** |
| ML text classifier (TF-IDF + logistic regression, trained on rule labels of 1,188 other runs), test sample | 0.76 | 0.67 to 0.83 | 0.69 |

The rules are selected: the ML model learned from the rules' own labels and did not beat them.
Per class on the test sample: lint recall 1.00, infrastructure precision 1.00, test precision 0.80 and recall 0.75.
Dependency is the weak class: there are only 2 cases, and both were cache misses that the rules called lint.
Most errors are build-and-test matrix jobs (for example `MSVC, x86_64` or `Linux CLI (amd64)`) whose names don't say which step broke.

## Cause profiles and the prediction

For each pipeline (repo + workflow), the profile is the share of each cause among its classified past failures
(`src/cicd_predictor/api/cause_profiles.json`). There are 129 pipelines with failures, and 66 of them have at least 5, enough for their own profile.
Pipelines with fewer fall back to the shares across all pipelines. Overall: test 32%, lint 21%, infrastructure 17%, other 16%,
build 10%, timeout 2%, dependency 2%.

**Does a profile predict the cause of the next failure?** A backtest builds profiles from failures before 1 Apr 2026
and checks each later failure (792 runs):

| Answer served | Later failures | Top cause was right |
|---|---|---|
| Pipeline's own profile (≥5 past failures) | 260 | **81%** |
| All-pipelines fallback | 532 | 35% |
| Always guess the most common cause (baseline) | 792 | 32% |

A repo-level fallback was tried and dropped: at three cut-off dates it was right less often than the all-pipelines shares.
Caveat: part of the 81% comes from single-purpose workflows (a "PyLint" workflow always fails on lint). For those the profile
confirms what the name says. The gain is in multi-job CI workflows, where the profile shows which kind of job breaks most.

## In the product

- `POST /predict` returns `likely_cause` for every prediction:
  `{"cause": "test", "share": 0.73, "basis": "pipeline", "n_failures": 30, "breakdown": [...], "summary": "Likely cause: test failure, 73% of this pipeline's 30 past failures", "backtest_hit_rate": 0.81}`
- `GET /causes?repo=...&workflow=...` returns the same profile on its own.
- The dashboard result shows "What usually breaks in this pipeline", with the breakdown bars and the backtest hit rate.
- The profiles are a JSON file inside the package, so they ship in the Docker image. The live Render service makes no GitHub calls.

## Reproduce

```bash
dvc repro evaluate_causes          # classify -> validate -> evaluate from the committed evidence
GITHUB_TOKEN=... dvc repro --force collect_causes   # collect again (about 4,300 API calls)
pytest tests/test_causes.py
```
