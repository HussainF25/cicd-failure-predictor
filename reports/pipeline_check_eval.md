# Workflow health check: evaluation on unseen repositories

68,712 of 96,258 runs (71%) could be matched with their workflow file: 166 workflows in 21 repositories. Failure rate 6.8%.

Learned models: GroupKFold by repository (each score comes from a model that never saw that repo).

| Approach | PR-AUC | ROC-AUC | Median ROC-AUC within a repo |
|---|---|---|---|
| random | 0.068 | 0.5 | 0.5 |
| rule score (no training) | 0.129 | 0.666 | 0.61 |
| change only | 0.084 | 0.588 | 0.527 |
| pipeline file | 0.084 | 0.564 | 0.578 |
| pipeline file + change | 0.103 | 0.586 | 0.549 |
| history (reference) | 0.529 | 0.877 | 0.795 |

## Failure rate by verdict

| Verdict | Runs | Failure rate |
|---|---|---|
| LOOKS HEALTHY | 45,299 | 4.6% |
| RISKY | 23,413 | 11.1% |

Workflow level: Spearman correlation between risk score and failure rate = 0.34 (p = 0.0, 166 workflows).

## Failure rate with / without each finding

| Finding | Runs with it | Failure rate with | without |
|---|---|---|---|
| apt-no-update | 75 | 38.7% | 6.8% |
| big-matrix | 7,686 | 14.5% | 5.8% |
| continue-on-error | 830 | 5.9% | 6.8% |
| fork-secrets | 18,094 | 13.2% | 4.5% |
| no-cache | 12,520 | 6.6% | 6.9% |
| no-checkout | 483 | 0.8% | 6.9% |
| no-concurrency | 27,946 | 5.5% | 7.7% |
| no-permissions | 15,380 | 10.7% | 5.7% |
| no-setup | 11,146 | 11.7% | 5.9% |
| no-tests | 21,423 | 7.5% | 6.5% |
| no-timeout | 61,724 | 6.8% | 7.0% |
| npm-install | 348 | 14.9% | 6.8% |
| old-action | 212 | 83.0% | 6.6% |
| pipe-to-shell | 5,188 | 2.7% | 7.1% |
| unpinned-action | 851 | 21.4% | 6.6% |

Uncertainty (rule score, bootstrap over repositories, 300 resamples): PR-AUC is 1.9x random (90% interval 1.25x to 3.1x),
ROC-AUC 0.665 (90% interval 0.54 to 0.75).

Note: two checker bugs found in this evaluation were fixed before the final numbers (a commit SHA read as `v1`,
and `{{ }}` templates of other tools read as broken expressions). Both were false "WILL FAIL" errors on workflows
that ran fine. No rule weights were tuned on this data.
