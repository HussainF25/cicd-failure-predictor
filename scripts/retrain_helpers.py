"""Small helpers for .github/workflows/retrain.yml.

    python scripts/retrain_helpers.py next-holdout        # path of the first data/incoming batch not yet trained on
    python scripts/retrain_helpers.py summary OUT.md      # markdown summary of the latest feedback-loop report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def next_holdout() -> str:
    seen = set(pd.read_csv(ROOT / "data/raw/runs.csv", usecols=["run_id"])["run_id"])
    for f in sorted((ROOT / "data/incoming").glob("batch_*.csv")):
        if not set(pd.read_csv(f, usecols=["run_id"])["run_id"]) <= seen:
            return str(f.relative_to(ROOT))
    return ""


def _fmt(m: dict | None, k: str) -> str:
    return "" if not m or m.get(k) is None else f"{m[k]:.3f}"


def summary(out: str):
    reports = sorted((ROOT / "reports/feedback_loop").glob("*.json"), key=lambda p: p.stat().st_mtime)
    r = json.loads(reports[-1].read_text())
    decision = r.get("decision")
    verdict = {"promoted": "PROMOTED: candidate passed the gate and replaces production (via this PR)",
               "rejected": "REJECTED: production model kept, batch quarantined"}.get(decision, r.get("action", ""))
    lines = [f"## Retrain loop: {verdict}", "",
             f"- **New data batch:** `{r['batch']}`, {r.get('validation', {}).get('new_rows', 0)} new runs "
             f"(validated against the data contract)",
             f"- **Production model scored on it:** registry v{r.get('production_model')}, live PR-AUC "
             f"{_fmt(r.get('live_metrics'), 'pr_auc')}, F1 {_fmt(r.get('live_metrics'), 'f1')}",
             f"- **Drift:** {r.get('drift', {}).get('n_drifted', 0)} features over the PSI alert level; "
             f"failure rate {r.get('label_rate', {}).get('recent_history')} → {r.get('label_rate', {}).get('batch')}",
             f"- **Retrain triggered:** {r.get('retrain_triggered')} "
             f"({', '.join(r.get('trigger_reasons') or []) or 'no trigger fired'})",
             f"- **Action:** {r.get('action')}"]
    if decision:
        c, p = r.get("candidate_metrics") or {}, r.get("production_metrics") or {}
        lines += ["", f"### Promotion gate: candidate `{r.get('candidate_model')}` (registry v{r.get('candidate_version')}) "
                      "vs production, on the same most recent evaluation window", "",
                  "| metric | candidate | production |", "|---|---|---|"]
        lines += [f"| {k} | {_fmt(c, k)} | {_fmt(p, k)} |" for k in ("pr_auc", "roc_auc", "f1", "precision", "recall")]
        lines += [f"| p95 latency (ms) | {_fmt(c, 'latency_p95_ms')} | |", "",
                  f"**Gate decision: {decision}** ({r.get('decision_reason')})"]
    Path(out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return r


if __name__ == "__main__":
    if sys.argv[1] == "next-holdout":
        print(next_holdout())
    elif sys.argv[1] == "summary":
        summary(sys.argv[2])
