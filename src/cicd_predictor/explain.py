"""Plain-language explanations: why one run got its risk score, and what the model relies on overall.

Main method: SHAP (SHapley Additive exPlanations). For tree models (random forest, XGBoost,
LightGBM) and logistic regression, SHAP splits a prediction exactly into one contribution per input:

    P(fail | this run) = model's starting point + sum of the contributions of every input

We add up the contributions of related inputs (e.g. additions, deletions and files changed = "size of
the change") so the reasons stay readable, and express them in percentage points of failure probability.

Fallback, when SHAP is not installed or the model is not supported (the naive baseline):
"what if this run were typical?". For each group of related features,
replace the run's values with those of a typical training run (median, or most common value) and
re-score. The change in failure probability is that group's contribution:

    impact = P(fail | this run) - P(fail | this run, but with a typical <group>)

Positive impact = this factor raises the risk, negative = it lowers it. Grouping related features
(e.g. additions, deletions and files changed = "size of the change") keeps the reasons readable and
avoids splitting the credit between correlated columns.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from cicd_predictor.features import CATEGORICAL, FEATURES, PRIOR_RATE

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# plain names for every model input (used by the API reasons and the dashboard drift view)
FEATURE_LABELS = {
    "files_changed": "Files changed", "additions": "Lines added", "deletions": "Lines deleted",
    "log_churn": "Size of change (log lines)", "n_src_files": "Source files changed",
    "n_test_files": "Test files changed", "n_docs_files": "Docs files changed",
    "n_ci_files": "CI config files changed", "n_dep_files": "Dependency files changed",
    "docs_only": "Docs-only change", "touches_ci": "Touches CI config", "touches_deps": "Touches dependencies",
    "test_ratio": "Share of test files", "hour": "Hour of day", "weekday": "Day of week",
    "is_off_hours": "Outside working hours", "is_default_branch": "On the main branch",
    "is_rerun": "Is a re-run", "msg_fix": "Message says 'fix'", "msg_wip": "Message says 'WIP'",
    "msg_revert": "Message says 'revert'", "msg_len": "Commit message length",
    "wf_recent_fail_rate": "Workflow's recent failure rate", "wf_prev_failed": "Previous run failed",
    "wf_fail_streak": "Workflow failure streak", "hours_since_last_run": "Hours since last run",
    "author_prior_runs": "Author's past runs", "author_fail_rate": "Author's failure rate",
    "event": "Trigger event",
}

GROUPS = {
    "change_size": ["files_changed", "additions", "deletions", "log_churn", "n_src_files", "n_test_files",
                    "n_docs_files", "n_ci_files", "n_dep_files", "docs_only", "touches_ci", "touches_deps",
                    "test_ratio"],
    "workflow_history": ["wf_recent_fail_rate", "wf_prev_failed", "wf_fail_streak"],
    "author": ["author_prior_runs", "author_fail_rate"],
    "timing": ["hour", "weekday", "is_off_hours"],
    "recency": ["hours_since_last_run"],
    "branch": ["is_default_branch"],
    "rerun": ["is_rerun"],
    "message": ["msg_fix", "msg_wip", "msg_revert", "msg_len"],
    "event": ["event"],
}

GROUP_TITLES = {
    "change_size": "Size of the change", "workflow_history": "Recent history of this workflow",
    "author": "Author's track record", "timing": "When it runs", "recency": "Time since the last run",
    "branch": "Branch", "rerun": "Re-run", "message": "Commit message", "event": "What triggered it",
}


def typical_row(reference: pd.DataFrame) -> dict:
    """A 'typical' run: the median of every numeric feature, the most common value of categoricals."""
    out = {}
    for f in FEATURES:
        if f not in reference:
            continue
        out[f] = reference[f].mode().iloc[0] if f in CATEGORICAL else float(reference[f].median())
    return out


def describe(group: str, x: dict) -> str:
    """One sentence describing this run's value for a feature group."""
    g = lambda k, d=0.0: x.get(k, d)  # noqa: E731
    if group == "change_size":
        files = int(g("files_changed"))
        return (f"{int(g('additions')):,} lines added and {int(g('deletions')):,} deleted "
                f"across {files} file{'s' if files != 1 else ''}")
    if group == "workflow_history":
        rate, streak = g("wf_recent_fail_rate"), int(g("wf_fail_streak"))
        if g("hours_since_last_run") == 24 * 7.0 and rate == PRIOR_RATE and not g("wf_prev_failed"):
            return f"No past runs of this workflow are known, so it is assumed average ({rate:.0%} failures)"
        s = f"This workflow failed {rate:.0%} of its recent runs"
        if g("wf_prev_failed"):
            s += f" and the previous run failed ({streak} in a row)" if streak > 1 else " and the previous run failed"
        return s
    if group == "author":
        runs = int(g("author_prior_runs"))
        if runs == 0:
            return "The author has no track record yet (first run seen)"
        return f"The author has {runs:,} past runs with a {g('author_fail_rate'):.0%} failure rate"
    if group == "timing":
        day = WEEKDAYS[int(g("weekday")) % 7]
        s = f"Started on a {day} at {int(g('hour')):02d}:00"
        return s + (" (outside working hours)" if g("is_off_hours") else "")
    if group == "recency":
        h = g("hours_since_last_run")
        return f"This workflow last ran {h:.0f} hours ago" if h >= 1 else "This workflow ran less than an hour ago"
    if group == "branch":
        return "Runs on the main (default) branch" if g("is_default_branch") else "Runs on a side branch, not main"
    if group == "rerun":
        return "This is a re-run of an earlier attempt" if g("is_rerun") else "This is the first attempt"
    if group == "message":
        tags = [w for k, w in [("msg_fix", "'fix'"), ("msg_wip", "'WIP'"), ("msg_revert", "'revert'")] if g(k)]
        s = f"Commit message is {int(g('msg_len'))} characters"
        return s + (f" and mentions {', '.join(tags)}" if tags else "")
    if group == "event":
        return f"Triggered by a {str(x.get('event', 'push')).replace('_', ' ')}"
    return group


def _what_if(bundle, X: pd.DataFrame, baseline: dict, top: int = 5) -> list[list[dict]]:
    """Fallback explanation: contribution of each group = change in probability when it is made typical."""
    used = set(bundle.metadata.get("features") or FEATURES)
    groups = {g: [f for f in fs if f in used and f in baseline] for g, fs in GROUPS.items()}
    groups = {g: fs for g, fs in groups.items() if fs}
    out = []
    for _, row in X[FEATURES].iterrows():
        frames = [row.to_frame().T]
        for fs in groups.values():
            r = row.copy()
            for f in fs:
                r[f] = baseline[f]
            frames.append(r.to_frame().T)
        Z = pd.concat(frames, ignore_index=True)
        for c in FEATURES:
            Z[c] = Z[c].astype(object if c in CATEGORICAL else float)
        p = bundle.predict_proba(Z)
        x = row.to_dict()
        factors = []
        for (g, _), pg in zip(groups.items(), p[1:], strict=False):
            impact = float(p[0] - pg)
            factors.append(_factor(g, x, impact))
        factors.sort(key=lambda f: -abs(f["impact"]))
        out.append(factors[:top])
    return out


def _factor(group: str, x: dict, impact: float) -> dict:
    return {"factor": group, "title": GROUP_TITLES[group], "detail": describe(group, x),
            "impact": round(float(impact), 4),
            "effect": "raises risk" if impact > 0.005 else "lowers risk" if impact < -0.005 else "no real effect"}


def _original_feature(transformed_name: str) -> str:
    """'num__additions' -> 'additions', 'cat__event_push' -> 'event'."""
    name = transformed_name.split("__", 1)[-1]
    for c in CATEGORICAL:
        if name.startswith(c + "_"):
            return c
    return name


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


_EXPLAINERS: dict[int, tuple] = {}     # id(model) -> (model, explainer)


def shap_contributions(bundle, X: pd.DataFrame, background: pd.DataFrame | None = None,
                       approximate: bool = False) -> tuple[pd.DataFrame, float] | None:
    """SHAP contribution of every original feature for every row of X, in probability units, and the
    model's starting point (expected probability). Returns None when SHAP cannot explain this model,
    or when it is switched off with SHAP_ENABLED=0 (saves ~110 MB of RAM on small hosts)."""
    if os.environ.get("SHAP_ENABLED", "1") == "0":
        return None
    try:
        import shap
    except ImportError:
        return None
    pipe = bundle.model
    if not hasattr(pipe, "named_steps"):
        return None                       # e.g. the naive baseline rule
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    Xt = prep.transform(X[FEATURES])
    names = [_original_feature(n) for n in prep.get_feature_names_out()]
    kind = type(clf).__name__
    cached = _EXPLAINERS.get(id(clf))
    if cached is None or cached[0] is not clf:
        if kind in {"RandomForestClassifier", "XGBClassifier", "LGBMClassifier"}:
            explainer = shap.TreeExplainer(clf)
        elif kind == "LogisticRegression" and background is not None:
            explainer = shap.LinearExplainer(clf, prep.transform(background[FEATURES]))
        else:
            return None
        _EXPLAINERS[id(clf)] = cached = (clf, explainer)
    explainer = cached[1]
    vals = explainer.shap_values(Xt, approximate=approximate) if kind != "LogisticRegression" \
        else explainer.shap_values(Xt)
    vals = np.asarray(vals)
    base = np.atleast_1d(explainer.expected_value)
    if vals.ndim == 3:                    # (rows, features, classes) -> the "fail" class
        vals, base = vals[..., 1], base[-1]
    else:
        base = base[-1]
    vals = vals.reshape(len(X), -1)
    proba_output = kind == "RandomForestClassifier"   # forests explain probabilities, others log-odds
    base_p = float(base) if proba_output else float(_sigmoid(base))
    if not proba_output:
        # rescale log-odds contributions so they add up to (P(fail) - starting point) in probability units
        p = bundle.predict_proba(X)
        total = vals.sum(axis=1)
        scale = np.divide(p - base_p, total, out=np.zeros_like(total, dtype=float), where=np.abs(total) > 1e-9)
        vals = vals * scale[:, None]
    contrib = pd.DataFrame(vals, columns=names, index=X.index).T.groupby(level=0).sum().T
    return contrib, base_p


def explain(bundle, X: pd.DataFrame, baseline: dict | None, top: int = 5,
            background: pd.DataFrame | None = None) -> tuple[list[list[dict]], str, float | None]:
    """Top contributing factors for every row of X (largest impact first), the method used,
    and the model's starting point (SHAP only)."""
    res = shap_contributions(bundle, X, background)
    if res is None:
        return (_what_if(bundle, X, baseline, top) if baseline else [[] for _ in range(len(X))]), "what-if", None
    contrib, base_p = res
    out = []
    for (_, row), (_, c) in zip(X[FEATURES].iterrows(), contrib.iterrows(), strict=False):
        x = row.to_dict()
        factors = [_factor(g, x, c[[f for f in fs if f in c.index]].sum())
                   for g, fs in GROUPS.items() if any(f in c.index for f in fs)]
        factors.sort(key=lambda f: -abs(f["impact"]))
        out.append(factors[:top])
    return out, "shap", base_p


def _what_if_importance(bundle, X: pd.DataFrame) -> pd.Series:
    """Fallback global importance: mean |change in probability| when one input is set to its typical value."""
    used = [f for f in (bundle.metadata.get("features") or FEATURES) if f in X]
    base = typical_row(X)
    p0 = bundle.predict_proba(X)
    frames = []
    for f in used:
        Z = X.copy()
        Z[f] = base[f]
        frames.append(Z)
    p = bundle.predict_proba(pd.concat(frames, ignore_index=True)).reshape(len(used), len(X))
    return pd.Series(np.abs(p0[None, :] - p).mean(axis=1), index=used)


def global_importance(bundle, sample: pd.DataFrame, n: int = 80) -> tuple[list[dict], str]:
    """What the model relies on overall: mean |SHAP contribution| per input over a sample of training runs
    (or the what-if equivalent when SHAP is unavailable). Returns (rows, method)."""
    X = sample.sample(min(n, len(sample)), random_state=0)
    res = shap_contributions(bundle, X, background=sample.sample(min(200, len(sample)), random_state=1))
    if res is None:
        imp, method = _what_if_importance(bundle, X), "mean |what-if change| on training runs"
    else:
        imp, method = res[0].abs().mean(), "mean |SHAP value| on training runs"
    imp = imp.sort_values(ascending=False)
    total = float(imp.sum()) or 1.0
    group_of = {f: g for g, fs in GROUPS.items() for f in fs}
    return [{"feature": f, "label": FEATURE_LABELS.get(f, f), "group": GROUP_TITLES.get(group_of.get(f, ""), ""),
             "mean_abs_impact": round(float(v), 4), "share": round(float(v) / total, 4)} for f, v in imp.items()], method
