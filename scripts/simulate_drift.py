"""Create a drifted copy of a real data batch for the feedback-loop demo.

Scenario: "dependency-upgrade month": a wave of new contributors, much larger changes,
and the nightly/scheduled pipelines start breaking far more often (concept drift).

    python scripts/simulate_drift.py data/incoming/batch_2026-04.csv data/incoming/drifted_2026-05.csv
    python scripts/simulate_drift.py IN OUT --corrupt     # broken batch: must be rejected by validation
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--corrupt", action="store_true")
ap.add_argument("--noisy-labels", action="store_true",
                help="broken label source: outcomes shuffled at random -> retrained model must be REJECTED")
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
df = pd.read_csv(a.src)
n = len(df)

ts = pd.to_datetime(df["created_at"], utc=True) + pd.Timedelta(days=31)
df["created_at"] = ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
df["run_id"] = df["run_id"] + 10**11

if a.corrupt:
    df.loc[df.sample(frac=0.05, random_state=a.seed).index, "additions"] = -5
    df.loc[df.sample(frac=0.05, random_state=a.seed + 1).index, "conclusion"] = "maybe"
elif a.noisy_labels:
    fail = rng.random(n) < 0.3
    df["conclusion"] = np.where(fail, "failure", "success")
    df["failure_cause"] = np.where(fail, "unknown", "none")
else:
    new = rng.random(n) < 0.6
    df.loc[new, "actor"] = [f"new-contributor-{i % 400}" for i in range(new.sum())]
    big = rng.random(n) < 0.5
    for c, k in (("additions", 6), ("deletions", 6), ("files_changed", 4)):
        df.loc[big, c] = (df.loc[big, c] * k + rng.integers(5, 50, big.sum())).astype(int)
    flip = (df["event"] == "schedule") & (rng.random(n) < 0.45)
    flip |= big & (rng.random(n) < 0.12)
    df.loc[flip, "conclusion"] = "failure"
    df.loc[flip & (df["failure_cause"] == "none"), "failure_cause"] = "unknown"
df.to_csv(a.out, index=False)
print(f"wrote {len(df)} rows to {a.out}; failure rate {(df.conclusion == 'failure').mean():.1%}")
