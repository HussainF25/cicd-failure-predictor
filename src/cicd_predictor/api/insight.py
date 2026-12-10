"""Plain-language reasons, alert sensitivity and time/cost estimates for predictions.

The reasons are rule-based heuristics over the same features the model sees. They describe risk
factors in plain words; they are NOT the model's exact attributions (SHAP is off on the free plan).
Cost numbers are estimates from configurable assumptions (env vars), not measured savings.
"""
from __future__ import annotations

import os

import numpy as np

# Alert threshold = model threshold + offset. Strict -> fewer false alarms, more missed failures.
# Calibrate with scripts/threshold_report.py before quoting numbers.
SENSITIVITY_OFFSETS = {"strict": 0.10, "balanced": 0.0, "sensitive": -0.15}


def threshold_for(base: float, sensitivity: str) -> float:
    off = SENSITIVITY_OFFSETS.get(sensitivity, 0.0)
    return float(min(max(base + off, 0.05), 0.95))


def assumptions() -> dict:
    return {
        "run_minutes": float(os.environ.get("RUN_MINUTES", 12)),
        "cost_per_minute_usd": float(os.environ.get("COST_PER_MINUTE_USD", 0.008)),
        "review_minutes_per_alert": float(os.environ.get("REVIEW_MINUTES_PER_ALERT", 2)),
    }


def explain(x: dict, hist: list | None, prob: float, alert: bool, risk_level: str = "") -> dict:
    """x = the model's feature dict for this run; hist = recent outcomes (1.0 = failed) of this workflow."""
    up: list[str] = []
    down: list[str] = []
    notes: list[str] = []
    n = len(hist) if hist else 0
    if n:
        k = int(sum(hist))
        if k >= 3 or x.get("wf_recent_fail_rate", 0) >= 0.3:
            up.append(f"This workflow failed {k} of its last {n} runs")
        elif k == 0 and n >= 5:
            down.append(f"This workflow passed all of its last {n} runs")
        if x.get("wf_fail_streak", 0) >= 2:
            up.append(f"It has failed {int(x['wf_fail_streak'])} runs in a row")
    else:
        notes.append("No run history for this workflow yet, so the score leans on the change itself")

    lines = int(round(float(np.expm1(x.get("log_churn", 0)))))
    if lines >= 500:
        up.append(f"Large change ({lines:,} lines)")
    elif lines <= 20:
        down.append(f"Small change ({lines} lines)")
    if x.get("files_changed", 0) >= 20:
        up.append(f"Touches many files ({int(x['files_changed'])})")
    if x.get("touches_ci"):
        up.append("Edits CI configuration")
    if x.get("touches_deps"):
        up.append("Changes dependencies")
    if x.get("docs_only"):
        down.append("Documentation-only change")
    if x.get("msg_revert"):
        up.append("Commit message mentions a revert")
    if x.get("msg_wip"):
        up.append('Commit message says "wip"')
    if x.get("is_off_hours"):
        up.append("Run starts outside working hours or on a weekend")
    if x.get("is_rerun"):
        up.append("This is a re-run")
    runs = x.get("author_prior_runs", 0)
    if runs >= 5 and x.get("author_fail_rate", 0) >= 0.35:
        up.append("This author's recent runs failed more often than usual")
    elif runs == 0:
        notes.append("First run seen from this author")

    level = (risk_level or ("high" if alert else "low")).title()
    if up:
        summary = f"{level} risk ({prob:.0%}). Main factors: " + "; ".join(up[:3]) + "."
    elif down:
        summary = f"{level} risk ({prob:.0%}). " + "; ".join(down[:2]) + "."
    else:
        summary = f"{level} risk ({prob:.0%}). No strong warning signs."
    return {"summary": summary, "reasons_up": up, "reasons_down": down, "notes": notes,
            "explanation_method": "rule-based summary of risk factors (heuristic, not model attributions)"}


def estimate(prob: float) -> dict:
    """Expected runner time wasted if this run goes ahead and fails (probability x typical run length)."""
    a = assumptions()
    mins = a["run_minutes"] * prob
    return {"expected_wasted_minutes_if_run": round(mins, 1),
            "expected_wasted_cost_usd": round(mins * a["cost_per_minute_usd"], 3),
            "assumptions": a}


def savings_summary(df) -> dict:
    """Potential savings from labelled predictions (needs /feedback outcomes)."""
    a = assumptions()
    lab = df.dropna(subset=["actual"]) if len(df) else df
    if not len(lab):
        return {"n_labeled": 0, "assumptions": a, "note": "no outcomes reported via /feedback yet"}
    pred = lab["predicted"].astype(int)
    act = lab["actual"].astype(int)
    tp = int(((pred == 1) & (act == 1)).sum())
    fp = int(((pred == 1) & (act == 0)).sum())
    fn = int(((pred == 0) & (act == 1)).sum())
    saved = tp * a["run_minutes"]
    review = fp * a["review_minutes_per_alert"]
    return {
        "n_labeled": int(len(lab)),
        "failures_caught": tp, "false_alarms": fp, "failures_missed": fn,
        "minutes_saved_potential": round(saved, 1),
        "cost_saved_potential_usd": round(saved * a["cost_per_minute_usd"], 2),
        "minutes_spent_reviewing_false_alarms": round(review, 1),
        "net_minutes_potential": round(saved - review, 1),
        "assumptions": a,
        "note": "Potential savings: assumes every caught failure is fixed before the run. Estimate, not measured.",
    }
