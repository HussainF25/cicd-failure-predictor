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
    raw = raw.sort_values("created_at").reset_index(drop=True)
    offline = build_features(raw)
    for pos in [len(raw) // 2, len(raw) - 1]:
        cur = raw.iloc[pos]
        store = HistoryStore.from_raw(raw.iloc[:pos], as_of=cur.created_at)
        online = store.features(cur.repo, cur.workflow, cur.actor, cur.created_at)
        for k, v in online.items():
            assert abs(v - offline.iloc[pos][k]) < 1e-6, (pos, k)


def _run(run_id, start, duration, conclusion, actor="u"):
    return {"run_id": run_id, "repo": "a/b", "workflow": "ci", "event": "push", "branch": "main",
            "is_default_branch": 1, "head_sha": "x", "actor": actor, "created_at": start, "run_attempt": 1,
            "commit_message": "", "files_changed": 1, "additions": 1, "deletions": 0, "n_src_files": 1,
            "n_test_files": 0, "n_docs_files": 0, "n_ci_files": 0, "n_dep_files": 0, "conclusion": conclusion,
            "failure_cause": "tests" if conclusion == "failure" else "none", "duration_sec": duration}


def test_unfinished_runs_are_not_history():
    """Leak test: run A (fails) is still running when B starts, so B must not know A failed.
    C starts after A finished, so C must see it."""
    raw = pd.DataFrame([
        _run(1, "2025-01-01T00:00:00Z", 600, "failure"),   # A: 00:00 -> 00:10
        _run(2, "2025-01-01T00:05:00Z", 60, "success"),    # B starts while A is running
        _run(3, "2025-01-01T00:20:00Z", 60, "success"),    # C starts after A and B finished
    ])
    f = build_features(raw).set_index("run_id")
    assert f.loc[2, "wf_prev_failed"] == 0 and f.loc[2, "author_prior_runs"] == 0
    assert f.loc[3, "author_prior_runs"] == 2
    assert f.loc[3, "wf_recent_fail_rate"] == 0.5       # A failed, B passed
    assert f.loc[3, "wf_prev_failed"] == 1               # A finished last (00:10) and failed
