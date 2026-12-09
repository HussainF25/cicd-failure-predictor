"""Model tests: quality threshold, behavioural invariance, latency, artifact integrity."""
import pandas as pd

from cicd_predictor.config import PRODUCTION_DIR
from cicd_predictor.features import FEATURES


def test_model_beats_baseline(trained):
    m = trained["meta"]["metrics"]
    assert m["pr_auc"] > 1.5 * m["base_rate"], "must clearly beat the always-predict-base-rate baseline"
    assert m["roc_auc"] > 0.65


def test_artifacts_saved(trained):
    for f in ["bundle.joblib", "metadata.json", "reference.parquet", "history.joblib"]:
        assert (PRODUCTION_DIR / f).exists(), f


def test_output_contract(trained, features):
    out = trained["bundle"].predict(features.head(5))
    assert len(out) == 5
    for o in out:
        assert 0 <= o["failure_probability"] <= 1
        assert o["risk_level"] in {"low", "medium", "high"}
        assert isinstance(o["will_fail"], bool)


def test_directional_risky_change_scores_higher(trained, features):
    """Behavioural test: a big change touching CI config + dependencies after a failing build
    should be riskier than a docs-only typo fix after a green build."""
    base = features.iloc[[0]][FEATURES].copy()
    safe, risky = base.copy(), base.copy()
    safe.loc[:, ["files_changed", "additions", "deletions", "n_docs_files", "docs_only"]] = [1, 2, 1, 1, 1]
    safe.loc[:, ["n_src_files", "n_ci_files", "n_dep_files", "touches_ci", "touches_deps", "wf_prev_failed",
                 "wf_fail_streak"]] = 0
    safe["log_churn"] = 1.1
    risky.loc[:, ["files_changed", "additions", "deletions", "n_src_files", "n_ci_files", "n_dep_files"]] = [40, 2000, 800, 30, 2, 2]
    risky.loc[:, ["touches_ci", "touches_deps", "wf_prev_failed", "wf_fail_streak", "docs_only"]] = [1, 1, 1, 2, 0]
    risky["log_churn"] = 7.9
    p = trained["bundle"].predict_proba(pd.concat([safe, risky]))
    assert p[1] > p[0]


def test_latency_budget(trained, features):
    assert trained["bundle"].latency_p95_ms(features, n=50) < 100
