"""Collect real CI runs from the GitHub Actions REST API.

Usage:
    export GITHUB_TOKEN=ghp_...        # a classic or fine-grained token, public read access is enough
    python -m cicd_predictor.data.collect_github --repos psf/requests pallets/flask --max-runs 400

For each completed workflow run we fetch:
  * run metadata (event, branch, actor, attempt, timestamps, conclusion)
  * the head commit (files changed, additions/deletions, file categories)
  * for failures, the jobs/steps, to label the failure cause with a rule-based labeler
Output matches data/schema.py so it drops straight into the pipeline.
API cost: ~2 requests per run (3 for failures). A token gives 5,000 requests/hour.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd
import requests

from cicd_predictor.data.file_types import cause_from_step, count_categories
from cicd_predictor.data.schema import RAW_COLUMNS

API = "https://api.github.com"


class GitHub:
    def __init__(self, token: str | None):
        self.s = requests.Session()
        self.s.headers["Accept"] = "application/vnd.github+json"
        if token:
            self.s.headers["Authorization"] = f"Bearer {token}"

    def get(self, url: str, **params):
        for attempt in range(5):
            r = self.s.get(url if url.startswith("http") else API + url, params=params, timeout=30)
            if r.status_code == 403 and r.headers.get("X-RateLimit-Remaining") == "0":
                wait = int(r.headers.get("X-RateLimit-Reset", time.time() + 60)) - int(time.time()) + 2
                print(f"rate limited, sleeping {wait}s", file=sys.stderr)
                time.sleep(max(wait, 1))
                continue
            if r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"GET {url} failed after retries")


def collect_repo(gh: GitHub, repo: str, max_runs: int, workflow: str | None = None) -> list[dict]:
    info = gh.get(f"/repos/{repo}")
    default_branch = info["default_branch"]
    rows, page = [], 1
    while len(rows) < max_runs:
        data = gh.get(f"/repos/{repo}/actions/runs", status="completed", per_page=100, page=page)
        runs = data.get("workflow_runs", [])
        if not runs:
            break
        for run in runs:
            if run["conclusion"] not in ("success", "failure"):
                continue
            if workflow and run["name"] != workflow:
                continue
            try:
                commit = gh.get(f"/repos/{repo}/commits/{run['head_sha']}")
            except requests.HTTPError:
                continue
            files = [f["filename"] for f in commit.get("files", [])]
            cats = count_categories(files)
            cause = "none"
            if run["conclusion"] == "failure":
                cause = "infra"
                jobs = gh.get(run["jobs_url"]).get("jobs", [])
                for job in jobs:
                    failed_steps = [s for s in job.get("steps", []) if s.get("conclusion") == "failure"]
                    if failed_steps:
                        cause = cause_from_step(failed_steps[0]["name"])
                        break
                    if job.get("conclusion") == "failure":
                        cause = cause_from_step(job["name"])
            started = pd.Timestamp(run.get("run_started_at") or run["created_at"])
            ended = pd.Timestamp(run["updated_at"])
            rows.append({
                "run_id": run["id"], "repo": repo, "workflow": run["workflow_id"], "event": run["event"],
                "branch": run["head_branch"], "is_default_branch": int(run["head_branch"] == default_branch),
                "head_sha": run["head_sha"], "actor": (run.get("actor") or {}).get("login", "unknown"),
                "created_at": run["created_at"], "run_attempt": run.get("run_attempt", 1),
                "commit_message": (run.get("head_commit") or {}).get("message", "")[:200],
                "files_changed": len(files), "additions": commit.get("stats", {}).get("additions", 0),
                "deletions": commit.get("stats", {}).get("deletions", 0), **cats,
                "conclusion": run["conclusion"], "failure_cause": cause,
                "duration_sec": int((ended - started).total_seconds()),
            })
            if len(rows) >= max_runs:
                break
        print(f"{repo}: {len(rows)} runs", file=sys.stderr)
        page += 1
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos", nargs="+", required=True)
    ap.add_argument("--max-runs", type=int, default=300, help="per repo")
    ap.add_argument("--workflow", default=None, help="only runs of this workflow name")
    ap.add_argument("--out", default="data/raw/runs.csv")
    ap.add_argument("--append", action="store_true", help="append to existing file (new batch)")
    a = ap.parse_args()
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        print("warning: GITHUB_TOKEN not set, you are limited to 60 requests/hour", file=sys.stderr)
    gh = GitHub(token)
    rows = []
    for repo in a.repos:
        rows += collect_repo(gh, repo, a.max_runs, a.workflow)
    df = pd.DataFrame(rows, columns=RAW_COLUMNS)
    if a.append and os.path.exists(a.out):
        df = pd.concat([pd.read_csv(a.out), df]).drop_duplicates("run_id")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} runs to {a.out}; failure rate {(df.conclusion == 'failure').mean():.1%}")


if __name__ == "__main__":
    main()
