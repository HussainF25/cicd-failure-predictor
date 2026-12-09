"""Realistic CI run simulator.

Used for (a) development/tests without network, (b) simulating new incoming data and
drift during the feedback-loop demo. Failure probability is driven by the same factors
reported in CI research (TravisTorrent / GitHub Actions studies): change size, dependency
and CI-config changes, previous build state, author experience, reruns.
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from cicd_predictor.data.schema import RAW_COLUMNS

MESSAGES = ["fix flaky test", "add feature", "refactor module", "update docs", "bump dependencies",
            "wip", "revert previous change", "update ci workflow", "improve performance", "fix bug in parser",
            "merge branch main", "add unit tests", "cleanup", "typo", "upgrade build tooling"]


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n_runs: int = 12000, seed: int = 42, start: str = "2025-01-01", drift: bool = False,
             run_id_offset: int = 0) -> pd.DataFrame:
    """Generate n_runs workflow runs. drift=True simulates a shifted environment
    (dependency-upgrade season, new contributors, bigger changes, more fragile CI)."""
    rng = np.random.default_rng(seed)
    n_repos, n_actors = 12, 80
    repos = [f"org/project-{i:02d}" for i in range(n_repos)]
    repo_base = rng.normal(-1.6, 0.5, n_repos)            # baseline fragility per repo
    actor_skill = rng.normal(0, 0.6, n_actors)            # lower = more failures
    if drift:
        actor_skill -= 0.4                                # newer contributors
        repo_base += 0.3

    t = datetime.fromisoformat(start)
    last_failed = {r: False for r in repos}
    rows = []
    for i in range(n_runs):
        t += timedelta(minutes=float(rng.exponential(25)))
        r = int(rng.integers(n_repos))
        a = int(rng.integers(n_actors))
        event = rng.choice(["push", "pull_request", "schedule", "workflow_dispatch"], p=[0.45, 0.45, 0.06, 0.04])
        size_scale = 1.6 if drift else 1.0
        files = max(1, int(rng.lognormal(1.2 * size_scale, 0.9)))
        p_dep = 0.22 if drift else 0.08
        n_dep = int(rng.random() < p_dep) * int(rng.integers(1, 3))
        n_ci = int(rng.random() < 0.05) * int(rng.integers(1, 3))
        docs_only = rng.random() < 0.12
        if docs_only:
            n_src = n_test = n_dep = n_ci = 0
            n_docs = files
        else:
            n_test = int(rng.binomial(files, 0.25))
            n_docs = int(rng.binomial(files - n_test, 0.1))
            n_src = max(0, files - n_test - n_docs - n_dep - n_ci)
            files = max(files, n_src + n_test + n_docs + n_dep + n_ci)
        add = int(rng.lognormal(3.5 * (1.1 if drift else 1), 1.2)) * (1 if not docs_only else 0) + int(n_docs * rng.integers(1, 30))
        dele = int(add * rng.uniform(0.05, 0.8))
        attempt = 1 + int(rng.random() < 0.07)
        msg = str(rng.choice(MESSAGES))
        if docs_only:
            msg = "update docs"
        hour = t.hour
        churn = np.log1p(add + dele)

        logit = (repo_base[r] - actor_skill[a] + 0.35 * (churn - 4) + 0.9 * (n_dep > 0) + 1.1 * (n_ci > 0)
                 + 1.0 * last_failed[repos[r]] - 2.5 * docs_only + 0.4 * ("wip" in msg)
                 - 0.3 * (n_test > 0) + 0.5 * (attempt > 1) + 0.25 * (hour >= 22 or hour < 6)
                 + 0.3 * (event == "schedule") + rng.normal(0, 0.5))
        failed = rng.random() < _sigmoid(logit)
        if failed:
            if n_dep > 0 and rng.random() < 0.6:
                cause = "dependency"
            elif n_ci > 0 and rng.random() < 0.6:
                cause = "infra"
            else:
                cause = str(rng.choice(["tests", "build", "lint", "infra"], p=[0.55, 0.2, 0.15, 0.1]))
        else:
            cause = "none"
        last_failed[repos[r]] = failed
        rid = run_id_offset + i + 1
        rows.append({
            "run_id": rid, "repo": repos[r], "workflow": "ci", "event": event,
            "branch": "main" if event in ("push", "schedule") and rng.random() < 0.6 else f"feature/{rid}",
            "is_default_branch": None, "head_sha": hashlib.sha1(str(rid).encode()).hexdigest(),
            "actor": f"dev{a:03d}", "created_at": t.isoformat() + "Z", "run_attempt": attempt,
            "commit_message": msg, "files_changed": files, "additions": add, "deletions": dele,
            "n_src_files": n_src, "n_test_files": n_test, "n_docs_files": n_docs, "n_ci_files": n_ci,
            "n_dep_files": n_dep, "conclusion": "failure" if failed else "success",
            "failure_cause": cause, "duration_sec": int(rng.lognormal(5.5, 0.6)),
        })
    df = pd.DataFrame(rows)
    df["is_default_branch"] = (df["branch"] == "main").astype(int)
    return df[RAW_COLUMNS]


def main():
    ap = argparse.ArgumentParser(description="Generate simulated CI runs")
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--drift", action="store_true")
    ap.add_argument("--offset", type=int, default=0, help="run_id offset (for new batches)")
    ap.add_argument("--out", default="data/raw/runs.csv")
    a = ap.parse_args()
    df = generate(a.n, a.seed, a.start, a.drift, a.offset)
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} runs to {a.out} (failure rate {(df.conclusion == 'failure').mean():.1%})")


if __name__ == "__main__":
    main()
