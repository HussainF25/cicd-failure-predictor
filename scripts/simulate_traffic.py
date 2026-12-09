"""Replay CI runs against the live API to simulate production traffic, then send the real outcome
back through /feedback (as a CI webhook would once the run finishes).

    python scripts/simulate_traffic.py data/incoming/batch_2026-03.csv --n 500
"""
import argparse

import pandas as pd
import requests

ap = argparse.ArgumentParser()
ap.add_argument("batch")
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--api", default="http://localhost:8000")
ap.add_argument("--no-feedback", action="store_true")
a = ap.parse_args()

df = pd.read_csv(a.batch).sort_values("created_at").head(a.n)
cols = ["repo", "workflow", "event", "branch", "actor", "created_at", "run_attempt", "commit_message", "files_changed",
        "additions", "deletions", "n_src_files", "n_test_files", "n_docs_files", "n_ci_files", "n_dep_files"]
ok = 0
for _, r in df.iterrows():
    req = {c: (None if pd.isna(r[c]) else r[c]) for c in cols}
    req["commit_message"] = req["commit_message"] or ""
    req["workflow"] = str(req["workflow"])
    req["is_default_branch"] = bool(r["is_default_branch"])
    req["run_id"] = str(r["run_id"])
    for k in ("run_attempt", "files_changed", "additions", "deletions", "n_src_files", "n_test_files", "n_docs_files",
              "n_ci_files", "n_dep_files"):
        req[k] = int(req[k])
    res = requests.post(f"{a.api}/predict", json=req, timeout=10)
    if res.ok:
        ok += 1
        if not a.no_feedback:
            requests.post(f"{a.api}/feedback", json={"prediction_id": res.json()["prediction_id"],
                                                     "failed": r["conclusion"] == "failure"}, timeout=10)
print(f"sent {ok}/{len(df)} predictions")
print(requests.get(f"{a.api}/monitoring/summary", timeout=10).json())
