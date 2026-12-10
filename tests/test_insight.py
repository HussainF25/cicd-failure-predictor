import pandas as pd

from cicd_predictor.api import insight

X = dict(files_changed=3, log_churn=6.9, wf_recent_fail_rate=0.5, wf_fail_streak=2,
         touches_ci=0, touches_deps=0, docs_only=0, msg_revert=0, msg_wip=1,
         is_off_hours=0, is_rerun=0, author_prior_runs=10, author_fail_rate=0.1)


def test_threshold_order():
    t = [insight.threshold_for(0.71, s) for s in ("sensitive", "balanced", "strict")]
    assert t[0] < t[1] < t[2]
    assert insight.threshold_for(0.95, "strict") <= 0.95


def test_explain_high_risk_mentions_history_and_size():
    e = insight.explain(X, [1.0] * 5 + [0.0] * 5, 0.8, True, "high")
    assert "failed 5 of its last 10" in e["summary"] or any("5 of its last 10" in r for r in e["reasons_up"])
    assert any("Large change" in r for r in e["reasons_up"])
    assert "80%" in e["summary"]


def test_explain_no_history_adds_note():
    e = insight.explain(X, None, 0.3, False, "low")
    assert e["notes"]


def test_savings_summary_counts():
    df = pd.DataFrame({"predicted": [1, 1, 0, 0], "actual": [1, 0, 1, None]})
    s = insight.savings_summary(df)
    assert (s["failures_caught"], s["false_alarms"], s["failures_missed"]) == (1, 1, 1)
    assert s["n_labeled"] == 3
