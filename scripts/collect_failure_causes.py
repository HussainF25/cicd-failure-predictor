"""Fetch what GitHub still keeps about past FAILED runs, as evidence of WHY each run failed.

For every failed run listed in the input CSV (run_id, repo, workflow_id, created_at) we call:
  GET /repos/{repo}/actions/runs/{run_id}/jobs?filter=latest     -> failed job names, runner, steps
  GET /repos/{repo}/check-runs/{job_id}/annotations              -> error messages (pytest, compiler,
                                                                     linters, "exceeded the maximum
                                                                     execution time", runner lost, ...)
  GET /repos/{repo}/actions/jobs/{job_id}/logs  (first --log-probe runs only) -> are raw logs kept?

GitHub deletes raw logs and step details after the repo's log retention (default 90 days) and whole
runs after about 400 days, but job names, conclusions and annotations stay with the run. The script
records every HTTP status, so what was and wasn't obtainable is measured, not assumed.

    python scripts/collect_failure_causes.py data/causes/failed_runs_to_fetch.csv \
        --out data/causes/failure_evidence.jsonl
Resumable: rerun the same command and already fetched runs are skipped.
Token: GITHUB_TOKEN, else `gh auth token`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

API = "https://api.github.com"
MAX_FAILED_JOBS = 4          # annotations fetched for at most this many failed jobs per run
MAX_ANNOTATIONS = 20


def token() -> str | None:
    t = os.environ.get("GITHUB_TOKEN")
    if t:
        return t
    try:
        return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True,
                              check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


class GitHub:
    def __init__(self, tok: str | None):
        self.s = requests.Session()
        self.s.headers.update({"Accept": "application/vnd.github+json",
                               "X-GitHub-Api-Version": "2022-11-28"})
        if tok:
            self.s.headers["Authorization"] = f"Bearer {tok}"
        self.calls = 0

    def get(self, path: str, allow_redirects: bool = True, **params):
        for attempt in range(6):
            try:
                r = self.s.get(API + path, params=params, timeout=30, allow_redirects=allow_redirects)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            self.calls += 1
            if r.status_code in (403, 429) and (r.headers.get("X-RateLimit-Remaining") == "0"
                                                or "rate limit" in r.text.lower()):
                reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
                wait = max(reset - int(time.time()) + 2, 5)
                print(f"rate limited, sleeping {wait}s", file=sys.stderr, flush=True)
                time.sleep(wait)
                continue
            if r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            return r
        return None


def fetch_run(gh: GitHub, row: dict, probe_logs: bool) -> dict:
    repo, run_id = row["repo"], row["run_id"]
    rec = {"run_id": int(run_id), "repo": repo, "workflow_id": row["workflow_id"],
           "created_at": row["created_at"], "jobs_status": None, "jobs": [], "log_status": None}
    jobs, page = [], 1
    while True:
        r = gh.get(f"/repos/{repo}/actions/runs/{run_id}/jobs", filter="latest", per_page=100, page=page)
        rec["jobs_status"] = r.status_code if r is not None else -1
        if r is None or r.status_code != 200:
            return rec
        data = r.json()
        jobs += data.get("jobs", [])
        if len(jobs) >= data.get("total_count", 0) or not data.get("jobs") or page >= 5:
            break
        page += 1
    rec["n_jobs"] = len(jobs)
    failed = [j for j in jobs if j.get("conclusion") in ("failure", "timed_out", "cancelled", "startup_failure")]
    for j in jobs:
        if j not in failed:
            continue
        steps = j.get("steps") or []
        rec["jobs"].append({
            "id": j["id"], "name": j.get("name", ""), "conclusion": j.get("conclusion"),
            "labels": j.get("labels", []), "runner_name": j.get("runner_name"),
            "started_at": j.get("started_at"), "completed_at": j.get("completed_at"),
            "n_steps": len(steps),
            "failed_steps": [s["name"] for s in steps if s.get("conclusion") in ("failure", "timed_out", "cancelled")],
            "annotations": None,
        })
    for fj in rec["jobs"][:MAX_FAILED_JOBS]:
        r = gh.get(f"/repos/{repo}/check-runs/{fj['id']}/annotations", per_page=MAX_ANNOTATIONS)
        if r is not None and r.status_code == 200:
            fj["annotations"] = [{"level": a.get("annotation_level"), "path": a.get("path"),
                                  "title": (a.get("title") or "")[:200],
                                  "message": (a.get("message") or "")[:1500]} for a in r.json()]
    if probe_logs and rec["jobs"]:
        r = gh.get(f"/repos/{repo}/actions/jobs/{rec['jobs'][0]['id']}/logs", allow_redirects=False)
        rec["log_status"] = r.status_code if r is not None else -1
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs_csv")
    ap.add_argument("--out", default="data/causes/failure_evidence.jsonl")
    ap.add_argument("--log-probe", type=int, default=60, help="check raw-log availability for this many runs")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    tok = token()
    if not tok:
        sys.exit("No GitHub token: set GITHUB_TOKEN or run `gh auth login` (60 requests/hour is not enough).")
    gh = GitHub(tok)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.open():
            try:
                done.add(int(json.loads(line)["run_id"]))
            except (ValueError, KeyError):
                pass
    rows = list(csv.DictReader(open(a.runs_csv)))
    todo = [r for r in rows if int(r["run_id"]) not in done][: a.limit]
    print(f"{len(rows)} runs listed, {len(done)} already fetched, {len(todo)} to fetch", flush=True)
    probes = sum(1 for _ in done)
    t0 = time.time()
    with out.open("a") as f:
        for i, row in enumerate(todo, 1):
            rec = fetch_run(gh, row, probe_logs=probes < a.log_probe)
            if rec["log_status"] is not None:
                probes += 1
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(todo)} runs, {gh.calls} API calls, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {len(todo)} runs fetched with {gh.calls} API calls -> {out}")


if __name__ == "__main__":
    main()
