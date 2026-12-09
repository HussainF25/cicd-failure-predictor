"""Feature tests: no target leakage, online/offline consistency."""
import numpy as np
import pandas as pd

from cicd_predictor.features import FEATURES, HistoryStore, build_features


def test_feature_columns_present(features):
    assert set(FEATURES) <= set(features.columns)
    assert features[FEATURES].drop(columns=["event"]).notna().all().all()


def test_time_ordered(features):
    assert features["created_at"].is_monotonic_increasing


def test_history_features_do_not_use_current_outcome(raw):
    """Flipping the outcome of the last run must not change that run's own features."""
    f1 = build_features(raw)
    flipped = raw.copy()
    last = flipped["created_at"].idxmax()
    flipped.loc[last, "conclusion"] = "success" if flipped.loc[last, "conclusion"] == "failure" else "failure"
    flipped.loc[last, "failure_cause"] = "none" if flipped.loc[last, "conclusion"] == "success" else "tests"
    f2 = build_features(flipped)
    cols = [c for c in FEATURES if c != "event"]
    np.testing.assert_allclose(f1.iloc[-1][cols].astype(float), f2.iloc[-1][cols].astype(float))


def test_first_run_gets_priors():
    raw = pd.DataFrame([{"run_id": 1, "repo": "a/b", "workflow": "ci", "event": "push", "branch": "main",
                         "is_default_branch": 1, "head_sha": "x", "actor": "u", "created_at": "2025-01-01T00:00:00Z",
                         "run_attempt": 1, "commit_message": "", "files_changed": 1, "additions": 1, "deletions": 0,
                         "n_src_files": 1, "n_test_files": 0, "n_docs_files": 0, "n_ci_files": 0, "n_dep_files": 0,
                         "conclusion": "failure", "failure_cause": "tests", "duration_sec": 10}])
    f = build_features(raw).iloc[0]
    assert f["wf_prev_failed"] == 0 and f["wf_fail_streak"] == 0 and f["author_prior_runs"] == 0


def test_history_store_matches_batch_features(raw):
    """The API's online history state must produce the same features as the offline pipeline."""
    raw = raw.sort_values("created_at")
    hist, last = raw.iloc[:-1], raw.iloc[-1]
    store = HistoryStore.from_raw(hist)
    online = store.features(last.repo, last.workflow, last.actor, last.created_at)
    offline = build_features(raw).iloc[-1]
    for k, v in online.items():
        assert abs(v - offline[k]) < 1e-6, k
