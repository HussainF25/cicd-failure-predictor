"""Adapter for the public Mendeley dataset
"A comprehensive GitHub Actions dataset for CI/CD pipeline failure forecasting"
(https://data.mendeley.com/datasets/mggwn7rj9f, file final_research_dataset_MASTER.csv).

The file mixes ~190k GitHub Actions runs (with full metadata) and ~110k rows from older/partial
sources without timestamps or workflow ids. We keep only completed GitHub Actions runs from
CI-relevant events, with a definitive success/failure outcome, and map them to data/schema.py.

    python -m cicd_predictor.data.adapt_mendeley path/to/final_research_dataset_MASTER.csv \
        --out data/raw/runs.csv
"""
from __future__ import annotations

import argparse

import pandas as pd

from cicd_predictor.data.schema import RAW_COLUMNS

CI_EVENTS = {"push", "pull_request", "pull_request_target", "merge_group", "schedule", "workflow_dispatch"}
SUCCESS = {"success"}
FAILURE = {"failure", "startup_failure"}


def adapt(src: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats = {"input_rows": len(src)}
    df = src[src["workflow_id"].notna() & src["created_at"].notna()].copy()
    stats["github_actions_rows"] = len(df)
    df = df[df["event"].isin(CI_EVENTS)]
    stats["ci_event_rows"] = len(df)
    df = df[df["conclusion"].isin(SUCCESS | FAILURE)]
    stats["definitive_outcome_rows"] = len(df)
    df = df.drop_duplicates("run_id")

    # default branch is not in the file: use each repo's most common push branch
    push_branch = (df[df["event"] == "push"].groupby("repo")["head_branch"]
                   .agg(lambda s: s.value_counts().index[0]))
    default = df["repo"].map(push_branch).fillna("main")

    out = pd.DataFrame({
        "run_id": df["run_id"].astype("int64"),
        "repo": df["repo"],
        "workflow": df["workflow_id"].astype("int64").astype(str),
        "event": df["event"].replace({"pull_request_target": "pull_request", "merge_group": "push"}),
        "branch": df["head_branch"].fillna(""),
        "is_default_branch": (df["head_branch"] == default).astype(int),
        "head_sha": df["head_sha"].fillna(df["commit_sha"]),
        "actor": df["actor_login"].fillna(df["author_name"]).fillna("unknown"),
        "created_at": pd.to_datetime(df["created_at"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_attempt": df["run_attempt"].fillna(1).astype(int),
        "commit_message": df["message"].fillna("").astype(str).str[:200],
        "files_changed": df["files_modified"].clip(lower=0).astype(int),
        "additions": df["additions"].clip(lower=0).astype(int),
        "deletions": df["deletions"].clip(lower=0).astype(int),
        # per-file categories are not in this dataset; the GitHub collector provides them
        "n_src_files": 0, "n_test_files": 0, "n_docs_files": 0, "n_ci_files": 0, "n_dep_files": 0,
        "conclusion": df["conclusion"].map(lambda c: "failure" if c in FAILURE else "success"),
        "failure_cause": df["conclusion"].map(lambda c: "unknown" if c in FAILURE else "none"),
        "duration_sec": df["duration"].fillna(0).clip(lower=0).astype(int),
    })
    out = out.sort_values("created_at").reset_index(drop=True)[RAW_COLUMNS]
    stats |= {"output_rows": len(out), "failure_rate": round(float((out.conclusion == "failure").mean()), 4),
              "repos": int(out.repo.nunique()), "start": out.created_at.min(), "end": out.created_at.max()}
    return out, stats


def split_by_time(df: pd.DataFrame, cutoff: str, out_train: str, out_new_dir: str):
    """Hold back runs after `cutoff` as 'new production data' arriving in monthly batches
    (used by the feedback-loop demo)."""
    from pathlib import Path
    ts = pd.to_datetime(df["created_at"], utc=True)
    df[ts < cutoff].to_csv(out_train, index=False)
    newer = df[ts >= cutoff]
    Path(out_new_dir).mkdir(parents=True, exist_ok=True)
    for month, part in newer.groupby(pd.to_datetime(newer["created_at"], utc=True).dt.strftime("%Y-%m")):
        part.to_csv(f"{out_new_dir}/batch_{month}.csv", index=False)
        print(f"  new batch {month}: {len(part)} runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default="data/raw/runs.csv")
    ap.add_argument("--holdout-after", default=None,
                    help="e.g. 2026-03-01: runs after this date go to data/incoming/ as monthly batches")
    a = ap.parse_args()
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out, stats = adapt(pd.read_csv(a.src, low_memory=False))
    print(stats)
    if a.holdout_after:
        split_by_time(out, a.holdout_after, a.out, "data/incoming")
    else:
        out.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
