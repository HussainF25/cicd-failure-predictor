import pandas as pd

from cicd_predictor.api import insight

X = dict(files_changed=25, log_churn=6.9, wf_recent_fail_rate=0.5, wf_fail_streak=2,
         msg_revert=0, msg_wip=1, msg_fix=0, msg_len=21, is_off_hours=0, is_rerun=0,
         author_prior_runs=10, author_fail_rate=0.1, event="push", is_default_branch=1, hours_since_last_run=3)


def test_threshold_order():
    t = [insight.threshold_for(0.71, s) for s in ("sensitive", "balanced", "strict")]
    assert t[0] < t[1] < t[2]
    assert insight.threshold_for(0.95, "strict") <= 0.95


def test_explain_fail_uses_model_impacts():
    contrib = {"history": 0.30, "size": 0.05, "message": 0.004, "author": -0.02}
    e = insight.explain(X, [1.0] * 5 + [0.0] * 5, 0.8, True, "high", contrib, 0.71)
    assert e["verdict"] == "FAIL"
    assert e["reasons"][0]["factor"] == "history" and "failed 5 of its last 10" in e["reasons"][0]["text"]
    assert any("Large change" in r for r in e["reasons_up"])
    assert all(r["factor"] != "message" for r in e["reasons"])        # below one point: not listed
    assert e["reasons_down"] and "80%" in e["summary"] and "71%" in e["description"]
    assert "does not read the code" in e["description"]


def test_explain_pass_justifies_low_score():
    contrib = {"history": -0.10, "trigger": -0.04, "message": 0.02}
    e = insight.explain(dict(X, wf_fail_streak=0, msg_wip=0), [0.0] * 10, 0.12, False, "low", contrib, 0.71)
    assert e["verdict"] == "PASS" and "expected to pass" in e["description"]
    assert e["reasons_down"][0].startswith("This pipeline passed all of its last 10")


def test_reasons_only_use_model_features():
    """Groups only contain features the model uses; the dropped file-type features never appear."""
    dropped = {"touches_ci", "touches_deps", "docs_only", "n_ci_files", "n_dep_files", "n_docs_files", "test_ratio"}
    assert not dropped & {c for cols in insight.GROUPS.values() for c in cols}


def test_contributions_sign():
    ref = pd.DataFrame({"wf_recent_fail_rate": [0.0, 0.1], "author_fail_rate": [0.1, 0.1], "event": ["push", "push"],
                        "is_default_branch": [1, 1]} | {c: [0, 0] for c in insight._MEDIAN})
    base = insight.baseline_from_reference(ref)
    row = pd.DataFrame([{c: base.get(c, 0) for cols in insight.GROUPS.values() for c in cols}])
    row["wf_recent_fail_rate"] = 0.9
    c = insight.contributions(lambda d: d["wf_recent_fail_rate"].to_numpy(dtype=float), row, base)[0]
    assert c["history"] > 0.8 and abs(c["size"]) < 1e-9


def test_explain_no_history_adds_note():
    e = insight.explain(X, None, 0.3, False, "low", {}, 0.71)
    assert e["notes"]


def test_savings_summary_counts():
    df = pd.DataFrame({"predicted": [1, 1, 0, 0], "actual": [1, 0, 1, None]})
    s = insight.savings_summary(df)
    assert (s["failures_caught"], s["false_alarms"], s["failures_missed"]) == (1, 1, 1)
    assert s["n_labeled"] == 3
