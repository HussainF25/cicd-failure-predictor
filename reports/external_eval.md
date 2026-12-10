# Production model on fresh, unseen GitHub Actions runs

Generated 2026-12-10 by `scripts/external_eval.py`. Model: random_forest v1, unchanged, threshold 0.71. Fresh runs from 2026-11-02 to 2026-12-10 (collected from the GitHub Actions REST API); the training dataset ends 2026-04-18 and the model was trained on runs up to 2026-02-28.

| Data | Runs | Failure rate | ROC-AUC | PR-AUC | PR-AUC lift | Precision | Recall | Baseline PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original held-out test (Mendeley, Jan-Feb 2026) | 10768 | 10.2% | 0.866 | 0.562 | 5.5x | 0.622 | 0.450 | 0.515 |
| Fresh runs, all repos | 4418 | 19.2% | 0.852 | 0.654 | 3.4x | 0.745 | 0.474 | 0.688 |
| Fresh runs, seen repos | 2107 | 27.0% | 0.844 | 0.688 | 2.5x | 0.754 | 0.517 | 0.732 |
| Fresh runs, unseen repos | 2311 | 12.2% | 0.837 | 0.584 | 4.8x | 0.722 | 0.388 | 0.607 |
| Fresh runs, unseen repos, cold start (no warm-up) | 2888 | 11.2% | 0.815 | 0.539 | 4.8x | 0.689 | 0.357 | 0.556 |

PR-AUC lift = PR-AUC / failure rate: how many times better than random the ranking is (random = 1x). Compare it, not raw PR-AUC, across data with different failure rates. Baseline = this workflow's failure rate over its last 10 finished runs, no ML.

## What this means

- **Ranking holds up:** ROC-AUC is 0.85 on fresh runs vs 0.87 on the original test, so the model still separates failing from passing runs about as well.
- **Failure rate shifted:** 19.2% of fresh runs failed vs 10.2% in the original test. Raw PR-AUC rises with the failure rate, so compare lift: 3.4x now vs 5.5x before.
- **Alerts stay trustworthy:** at the unchanged threshold, precision is 74% (was 62%) and recall 47% (was 45%).
- **Repos it was trained on, months later:** ROC-AUC 0.84, PR-AUC 0.69 (2.5x lift), precision 75%, recall 52%.
- **Repos it has never seen:** ROC-AUC 0.84, PR-AUC 0.58 (4.8x lift), precision 72%, recall 39%.
- **Cold start:** scoring new repos from their very first run (no history yet) gives ROC-AUC 0.81 and PR-AUC 0.54; it improves once a few runs of history exist.
- **Honest caveat:** on fresh data the simple 'recent failure rate' rule (PR-AUC 0.69) matches or beats the model (0.65), while on the original test the model was ahead (0.56 vs 0.52). Most of the signal that transfers is recent workflow history; the commit-level patterns learned in early 2026 have drifted. That is the case the monitoring + retraining loop exists for; retraining on recent runs is the next thing to test.

## Per repository

| Repo | Group | Runs | Failure rate | ROC-AUC | PR-AUC | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| actions/setup-node | seen | 212 | 29.2% | 0.613 | 0.473 | 0.595 | 0.403 |
| denoland/deno | seen | 264 | 33.0% | 0.683 | 0.473 | 0.500 | 0.425 |
| docker/cli | seen | 320 | 11.2% | 0.796 | 0.405 | 0.625 | 0.139 |
| hashicorp/terraform | seen | 320 | 21.9% | 0.673 | 0.296 | 0.208 | 0.071 |
| helm/helm | seen | 320 | 26.2% | 0.961 | 0.950 | 0.964 | 0.643 |
| pallets/flask | seen | 32 | 0.0% | n/a | n/a | n/a | n/a |
| prometheus/prometheus | seen | 320 | 8.1% | 0.700 | 0.178 | 0.000 | 0.000 |
| strapi/strapi | seen | 319 | 63.9% | 0.932 | 0.946 | 0.944 | 0.824 |
| astral-sh/ruff | unseen | 320 | 1.6% | 0.422 | 0.025 | 0.000 | 0.000 |
| fastapi/fastapi | unseen | 320 | 22.8% | 0.896 | 0.787 | 0.842 | 0.657 |
| matplotlib/matplotlib | unseen | 320 | 4.4% | 0.672 | 0.163 | 0.500 | 0.071 |
| pandas-dev/pandas | unseen | 320 | 5.9% | 0.557 | 0.135 | 0.182 | 0.105 |
| psf/requests | unseen | 71 | 18.3% | 0.859 | 0.522 | 0.000 | 0.000 |
| pydantic/pydantic | unseen | 320 | 27.2% | 0.856 | 0.770 | 0.911 | 0.471 |
| pytest-dev/pytest | unseen | 320 | 6.2% | 0.579 | 0.202 | 0.500 | 0.100 |
| vitejs/vite | unseen | 320 | 15.6% | 0.888 | 0.489 | 0.484 | 0.300 |

## Method

- Runs: completed `push`, `pull_request`, `schedule`, `workflow_dispatch` runs with a success/failure outcome, mapped exactly like the training data (`data/adapt_mendeley.py`).
- Features: the repo's own `build_features`; history features only use runs that finished before each run started. Seen repos start from the production history state; the first 20% of each repo's fresh runs only build history and are not scored.
- The production model and its threshold are not changed or retrained.
