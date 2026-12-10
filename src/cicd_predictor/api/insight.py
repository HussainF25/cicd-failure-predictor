"""Plain-language reasons, alert sensitivity and time/cost estimates for predictions.

Reasons come from the model itself, with a "what-if" test: for each group of inputs (the pipeline's
recent record, the author's record, the change size, the commit message, the timing, the trigger)
we swap that group for a typical value from the training data, score the run again, and report the
difference. A group whose swap moves the score by at least one point is listed as a reason, with
that number of points. Only features the production model actually uses are tested, so a reason
never refers to something the model ignores.

Cost numbers are estimates from configurable assumptions (env vars), not measured savings.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

# Alert threshold = model threshold + offset. Strict -> fewer false alarms, more missed failures.
# Calibrate with scripts/threshold_report.py before quoting numbers.
SENSITIVITY_OFFSETS = {"strict": 0.10, "balanced": 0.0, "sensitive": -0.15}

# Factor groups tested by the what-if explanation (all are inputs of the production model).
GROUPS: dict[str, list[str]] = {
    "history": ["wf_recent_fail_rate", "wf_prev_failed", "wf_fail_streak"],
    "idle": ["hours_since_last_run"],
    "author": ["author_prior_runs", "author_fail_rate"],
    "size": ["files_changed", "additions", "deletions", "log_churn"],
    "message": ["msg_fix", "msg_wip", "msg_revert", "msg_len"],
    "timing": ["hour", "weekday", "is_off_hours"],
    "trigger": ["event", "is_default_branch", "is_rerun"],
}
MIN_IMPACT = 0.01   # one percentage point
_MEDIAN = ["files_changed", "additions", "deletions", "log_churn", "msg_len", "hours_since_last_run",
           "author_prior_runs", "hour", "weekday", "wf_fail_streak", "wf_prev_failed"]
_MEAN = ["wf_recent_fail_rate", "author_fail_rate"]
_ZERO = ["is_off_hours", "is_rerun", "msg_fix", "msg_wip", "msg_revert"]
EVENT_WORDS = {"push": "a direct push", "pull_request": "a pull request", "schedule": "a scheduled (nightly) run",
               "other": "a manual or other trigger"}


def threshold_for(base: float, sensitivity: str) -> float:
    off = SENSITIVITY_OFFSETS.get(sensitivity, 0.0)
    return float(min(max(base + off, 0.05), 0.95))


def assumptions() -> dict:
    return {
        "run_minutes": float(os.environ.get("RUN_MINUTES", 12)),
        "cost_per_minute_usd": float(os.environ.get("COST_PER_MINUTE_USD", 0.008)),
        "review_minutes_per_alert": float(os.environ.get("REVIEW_MINUTES_PER_ALERT", 2)),
    }


def baseline_from_reference(ref: pd.DataFrame) -> dict:
    """A 'typical run' from the training data: medians for counts, means for failure rates."""
    b = {c: float(ref[c].median()) for c in _MEDIAN if c in ref}
    b |= {c: float(ref[c].mean()) for c in _MEAN if c in ref}
    b |= {c: 0.0 for c in _ZERO}
    b["is_default_branch"] = float(ref["is_default_branch"].mode().iloc[0]) if "is_default_branch" in ref else 1.0
    b["event"] = str(ref["event"].mode().iloc[0]) if "event" in ref else "push"
    return b


def contributions(predict_proba, X: pd.DataFrame, baseline: dict, used: list[str] | None = None) -> list[dict]:
    """For each row of X: {group: points}, where points = score now - score with that group set to typical.
    Positive = the group pushes the risk up. Groups the model does not use are skipped."""
    groups = {g: [c for c in cols if c in baseline and (used is None or c in used)] for g, cols in GROUPS.items()}
    groups = {g: cols for g, cols in groups.items() if cols}
    names = list(groups)
    variants = []
    for g in names:
        Y = X.copy()
        for c in groups[g]:
            Y[c] = baseline[c]
        variants.append(Y)
    p = np.asarray(predict_proba(X))
    q = np.asarray(predict_proba(pd.concat(variants, ignore_index=True))).reshape(len(names), len(X))
    return [{g: float(p[i] - q[j, i]) for j, g in enumerate(names)} for i in range(len(X))]


def _lines(x: dict) -> int:
    return int(round(float(np.expm1(x.get("log_churn", 0)))))


def _fact(group: str, x: dict, hist: list | None, up: bool) -> tuple[str, str]:
    """(reason, why it matters) for one factor group, in plain words."""
    if group == "history":
        n = len(hist) if hist else 0
        if not n:
            return ("This pipeline has no run history the model knows, so it assumes an average failure rate",
                    "Without a track record the model falls back on what is typical.")
        k = int(sum(hist))
        streak = int(x.get("wf_fail_streak", 0))
        if k == 0:
            text = f"This pipeline passed all of its last {n} runs"
        elif k == n:
            text = f"This pipeline failed all of its last {n} runs"
        else:
            text = f"This pipeline failed {k} of its last {n} runs"
        if streak > n:
            text += f" ({streak:,} failures in a row)"
        elif streak >= 2 and k < n:
            text += f", including the last {streak} in a row"
        why = ("A pipeline that has been failing recently usually keeps failing until someone fixes it."
               if up else "A pipeline that has been passing steadily usually keeps passing.")
        return text, why
    if group == "author":
        runs = int(x.get("author_prior_runs", 0))
        if runs == 0:
            return ("This is the first run seen from this author, so the model uses an average track record",
                    "New contributors get the average failure rate until they build a record.")
        rate = float(x.get("author_fail_rate", 0))
        text = f"This author's earlier runs failed about {rate:.0%} of the time ({runs:,} runs seen)"
        avg = 0.10   # failure rate of a typical run in the training data
        if up and rate > avg:
            why = "Their past runs failed more often than the typical run (about 10%)."
        elif not up and rate < avg:
            why = "Their past runs failed less often than the typical run (about 10%)."
        else:
            why = ("The model learned that authors with a record like this are slightly "
                   f"{'riskier' if up else 'safer'} than a typical run.")
        return text, why
    if group == "size":
        lines, files = _lines(x), int(x.get("files_changed", 0))
        size = "Large" if lines >= 500 or files >= 20 else "Small" if lines <= 50 and files <= 3 else "Medium-sized"
        text = f"{size} change: {lines:,} lines across {files} file{'s' if files != 1 else ''}"
        why = ("Bigger changes leave more room for mistakes." if up
               else "Smaller changes leave less room for mistakes.")
        return text, why
    if group == "message":
        if x.get("msg_wip"):
            text = 'The commit message says "wip" (work in progress)'
        elif x.get("msg_revert"):
            text = "The commit message says it reverts an earlier change"
        elif x.get("msg_fix"):
            text = "The commit message says it is a fix"
        else:
            text = f"The commit message is {'short' if x.get('msg_len', 0) < 40 else 'detailed'} " \
                   f"({int(x.get('msg_len', 0))} characters)"
        why = ("In past runs, commits worded like this failed more often." if up
               else "In past runs, commits worded like this failed less often.")
        return text, why
    if group == "timing":
        when = "outside working hours or at the weekend" if x.get("is_off_hours") else "during working hours"
        text = f"The run starts {when} (UTC, {int(x.get('hour', 0)):02d}:00)"
        why = ("Runs started at this time failed more often in the past." if up
               else "Runs started at this time failed less often in the past.")
        return text, why
    if group == "trigger":
        parts = [f"Triggered by {EVENT_WORDS.get(str(x.get('event')), 'another trigger')}"]
        if x.get("is_rerun"):
            parts.append("as a re-run")
        if not x.get("is_default_branch", 1):
            parts.append("on a side branch")
        why = ("Runs triggered this way failed more often in the past." if up
               else "Runs triggered this way failed less often in the past.")
        return " ".join(parts), why
    # idle
    hours = float(x.get("hours_since_last_run", 0))
    text = ("This pipeline has not run for over 30 days" if hours >= 24 * 30
            else f"This pipeline last ran {hours:.0f} hours before this run")
    why = ("In past runs, pipelines that had been idle this long failed more often." if up
           else "In past runs, pipelines that ran this often failed less often.")
    return text, why


def explain(x: dict, hist: list | None, prob: float, alert: bool, risk_level: str = "",
            contrib: dict | None = None, threshold: float | None = None, sensitivity: str = "balanced") -> dict:
    """x = the model's feature dict for this run; hist = recent outcomes (1.0 = failed) of this workflow;
    contrib = {group: points} from contributions(). Only groups that move the score by >= 1 point are listed."""
    contrib = contrib or {}
    reasons = []
    for g, pts in sorted(contrib.items(), key=lambda kv: -abs(kv[1])):
        if abs(pts) < MIN_IMPACT:
            continue
        text, why = _fact(g, x, hist, pts > 0)
        reasons.append({"factor": g, "text": text, "why": why, "impact": round(pts, 4),
                        "direction": "up" if pts > 0 else "down"})
    up = [r["text"] for r in reasons if r["direction"] == "up"]
    down = [r["text"] for r in reasons if r["direction"] == "down"]

    notes = []
    if not hist:
        notes.append("No run history for this pipeline, so the score leans on the change and the author")

    verdict = "FAIL" if alert else "PASS"
    level = (risk_level or ("high" if alert else "low")).title()
    lead = [r for r in reasons if r["direction"] == ("up" if alert else "down")]
    summary = f"{verdict}: {level} risk ({prob:.0%})."
    if lead:
        summary += " Main reason: " + lead[0]["text"] + "."

    thr_txt = f"{threshold:.0%}" if threshold is not None else "the alert line"
    if alert:
        desc = (f"The model puts the chance that this run fails at {prob:.0%}. That is above the alert line of "
                f"{thr_txt} ({sensitivity} sensitivity), so the run is flagged as likely to fail.")
    else:
        desc = (f"The model puts the chance that this run fails at {prob:.0%}. That is below the alert line of "
                f"{thr_txt} ({sensitivity} sensitivity), so the run is expected to pass.")
    if lead:
        desc += f" The biggest factor: {lead[0]['text'][0].lower() + lead[0]['text'][1:]}. {lead[0]['why']}"
        if len(lead) > 1:
            desc += f" Next comes: {lead[1]['text'][0].lower() + lead[1]['text'][1:]}."
    against = [r for r in reasons if r["direction"] == ("down" if alert else "up")]
    if against:
        desc += (f" Pulling the other way: {against[0]['text'][0].lower() + against[0]['text'][1:]}, "
                 f"but not by enough to change the verdict.")
    desc += (" The model judges risk from the run's details and history (pipeline record, author, change size, "
             "commit message, timing and trigger). It does not read the code or the build logs, so it cannot "
             "say which test or line will break.")

    return {"verdict": verdict, "summary": summary, "description": desc, "reasons": reasons,
            "reasons_up": up, "reasons_down": down, "notes": notes,
            "explanation_method": "what-if: each factor is set to a typical value and the model is re-run; "
                                  "the change in score is that factor's impact"}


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
