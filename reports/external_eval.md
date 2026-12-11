# Production model on fresh, unseen GitHub Actions runs

Generated 2026-12-11 by `scripts/external_eval.py`. Model: random_forest v3, unchanged, threshold 0.60. Fresh runs from 2026-11-02 to 2026-12-10 (collected from the GitHub Actions REST API); the training dataset ends 2026-04-18 and the model was trained on runs up to 2026-02-28.

| Data | Runs | Failure rate | ROC-AUC | PR-AUC | PR-AUC lift | Precision | Recall | Baseline PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original held-out test (newest 20% of the training data) | 10808 | 10.1% | 0.867 | 0.561 | 5.5x | 0.521 | 0.542 | 0.513 |
| Fresh runs, all repos | 4418 | 19.2% | 0.852 | 0.651 | 3.4x | 0.625 | 0.575 | 0.688 |
| Fresh runs, seen repos | 2107 | 27.0% | 0.840 | 0.687 | 2.5x | 0.641 | 0.605 | 0.732 |
| Fresh runs, unseen repos | 2311 | 12.2% | 0.841 | 0.588 | 4.8x | 0.589 | 0.516 | 0.607 |
| Fresh runs, unseen repos, cold start (no warm-up) | 2888 | 11.2% | 0.821 | 0.543 | 4.9x | 0.560 | 0.475 | 0.556 |

PR-AUC lift = PR-AUC / failure rate: how many times better than random the ranking is (random = 1x). Compare it, not raw PR-AUC, across data with different failure rates. Baseline = this workflow's failure rate over its last 10 finished runs, no ML.

## What this means

- **Ranking holds up:** ROC-AUC is 0.85 on fresh runs vs 0.87 on the original test, so the model still separates failing from passing runs about as well.
- **Failure rate shifted:** 19.2% of fresh runs failed vs 10.1% in the original test. Raw PR-AUC rises with the failure rate, so compare lift: 3.4x now vs 5.5x before.
- **Alerts stay trustworthy:** at the unchanged threshold, precision is 62% (was 52%) and recall 58% (was 54%).
- **Repos it was trained on, months later:** ROC-AUC 0.84, PR-AUC 0.69 (2.5x lift), precision 64%, recall 60%.
- **Repos it has never seen:** ROC-AUC 0.84, PR-AUC 0.59 (4.8x lift), precision 59%, recall 52%.
- **Cold start:** scoring new repos from their very first run (no history yet) gives ROC-AUC 0.82 and PR-AUC 0.54; it improves once a few runs of history exist.
- **Honest caveat:** on fresh data the simple 'recent failure rate' rule (PR-AUC 0.69) matches or beats the model (0.65), while on the original test the model was ahead (0.56 vs 0.51). Most of the signal that transfers is recent workflow history; the commit-level patterns learned in early 2026 have drifted. That is the case the monitoring + retraining loop exists for; retraining on recent runs is the next thing to test.

## Per repository

| Repo | Group | Runs | Failure rate | ROC-AUC | PR-AUC | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| actions/setup-node | seen | 212 | 29.2% | 0.605 | 0.472 | 0.370 | 0.484 |
| denoland/deno | seen | 264 | 33.0% | 0.665 | 0.458 | 0.483 | 0.644 |
| docker/cli | seen | 320 | 11.2% | 0.800 | 0.409 | 0.500 | 0.194 |
| hashicorp/terraform | seen | 320 | 21.9% | 0.670 | 0.293 | 0.156 | 0.100 |
| helm/helm | seen | 320 | 26.2% | 0.963 | 0.951 | 0.966 | 0.667 |
| pallets/flask | seen | 32 | 0.0% | n/a | n/a | n/a | n/a |
| prometheus/prometheus | seen | 320 | 8.1% | 0.711 | 0.178 | 0.133 | 0.077 |
| strapi/strapi | seen | 319 | 63.9% | 0.925 | 0.940 | 0.894 | 0.912 |
| astral-sh/ruff | unseen | 320 | 1.6% | 0.409 | 0.028 | 0.000 | 0.000 |
| fastapi/fastapi | unseen | 320 | 22.8% | 0.898 | 0.777 | 0.720 | 0.740 |
| matplotlib/matplotlib | unseen | 320 | 4.4% | 0.656 | 0.158 | 0.333 | 0.071 |
| pandas-dev/pandas | unseen | 320 | 5.9% | 0.561 | 0.138 | 0.150 | 0.158 |
| psf/requests | unseen | 71 | 18.3% | 0.889 | 0.563 | 0.750 | 0.231 |
| pydantic/pydantic | unseen | 320 | 27.2% | 0.860 | 0.775 | 0.781 | 0.575 |
| pytest-dev/pytest | unseen | 320 | 6.2% | 0.580 | 0.205 | 0.231 | 0.150 |
| vitejs/vite | unseen | 320 | 15.6% | 0.889 | 0.467 | 0.484 | 0.620 |

## Method

- Runs: completed `push`, `pull_request`, `schedule`, `workflow_dispatch` runs with a success/failure outcome, mapped exactly like the training data (`data/adapt_mendeley.py`).
- Features: the repo's own `build_features`; history features only use runs that finished before each run started. Seen repos start from the production history state; the first 20% of each repo's fresh runs only build history and are not scored.
- The production model and its threshold are not changed or retrained.
