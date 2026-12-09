"""Feature engineering.

All features are known *before* the pipeline runs (commit + history), so the model can warn
early. History features use only past runs (shift by one), so there is no target leakage.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CATEGORICAL = ["event"]
NUMERIC = [
    "files_changed", "additions", "deletions", "log_churn", "n_src_files", "n_test_files",
    "n_docs_files", "n_ci_files", "n_dep_files", "docs_only", "touches_ci", "touches_deps",
    "test_ratio", "hour", "weekday", "is_off_hours", "is_default_branch", "is_rerun",
    "msg_fix", "msg_wip", "msg_revert", "msg_len",
    "wf_recent_fail_rate", "wf_prev_failed", "wf_fail_streak", "hours_since_last_run",
    "author_prior_runs", "author_fail_rate",
]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "failed"
WINDOW = 10            # recent runs window per repo/workflow
PRIOR_RATE, PRIOR_N = 0.25, 5   # smoothing for author failure rate


def commit_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features computable from a single run (no history)."""
    out = pd.DataFrame(index=df.index)
    for c in ["files_changed", "additions", "deletions", "n_src_files", "n_test_files",
              "n_docs_files", "n_ci_files", "n_dep_files", "is_default_branch"]:
        out[c] = df[c].astype(float)
    out["log_churn"] = np.log1p(df["additions"] + df["deletions"])
    code_files = df["n_src_files"] + df["n_test_files"] + df["n_ci_files"] + df["n_dep_files"]
    out["docs_only"] = ((df["n_docs_files"] > 0) & (code_files == 0)).astype(float)
    out["touches_ci"] = (df["n_ci_files"] > 0).astype(float)
    out["touches_deps"] = (df["n_dep_files"] > 0).astype(float)
    out["test_ratio"] = df["n_test_files"] / df["files_changed"].clip(lower=1)
    ts = pd.to_datetime(df["created_at"], utc=True)
    out["hour"] = ts.dt.hour.astype(float)
    out["weekday"] = ts.dt.day_of_week.astype(float)
    out["is_off_hours"] = ((out["hour"] >= 22) | (out["hour"] < 6) | (out["weekday"] >= 5)).astype(float)
    out["is_rerun"] = (df["run_attempt"] > 1).astype(float)
    msg = df["commit_message"].fillna("").str.lower()
    out["msg_fix"] = msg.str.contains(r"\bfix", regex=True).astype(float)
    out["msg_wip"] = msg.str.contains(r"\bwip\b", regex=True).astype(float)
    out["msg_revert"] = msg.str.contains("revert").astype(float)
    out["msg_len"] = msg.str.len().astype(float)
    out["event"] = df["event"].where(df["event"].isin(["push", "pull_request", "schedule"]), "other")
    return out


def history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Leak-free history features. df must be sorted by created_at."""
    out = pd.DataFrame(index=df.index)
    failed = (df["conclusion"] == "failure").astype(float)
    ts = pd.to_datetime(df["created_at"], utc=True)
    g = failed.groupby([df["repo"], df["workflow"]])
    prev = g.shift(1)
    out["wf_prev_failed"] = prev.fillna(0)
    out["wf_recent_fail_rate"] = g.transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean()).fillna(PRIOR_RATE)
    # current failure streak before this run
    streak = []
    state: dict = {}
    for key, f in zip(zip(df["repo"], df["workflow"], strict=False), failed, strict=False):
        s = state.get(key, 0)
        streak.append(s)
        state[key] = s + 1 if f else 0
    out["wf_fail_streak"] = np.array(streak, dtype=float)
    last_ts = ts.groupby([df["repo"], df["workflow"]]).shift(1)
    out["hours_since_last_run"] = ((ts - last_ts).dt.total_seconds() / 3600).fillna(24 * 7).clip(upper=24 * 30)
    ga = failed.groupby(df["actor"])
    prior_runs = ga.cumcount().astype(float)
    prior_fails = ga.cumsum() - failed
    out["author_prior_runs"] = prior_runs
    out["author_fail_rate"] = (prior_fails + PRIOR_RATE * PRIOR_N) / (prior_runs + PRIOR_N)
    return out


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw runs -> model-ready table (features + target + metadata), time ordered."""
    df = raw.sort_values("created_at", kind="stable").reset_index(drop=True)
    feats = pd.concat([commit_features(df), history_features(df)], axis=1)
    feats[TARGET] = (df["conclusion"] == "failure").astype(int)
    feats["failure_cause"] = df["failure_cause"]
    for c in ["run_id", "repo", "workflow", "actor", "created_at"]:
        feats[c] = df[c]
    return feats


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


@dataclass
class HistoryStore:
    """Online state for the API: the caller sends only commit info and the service fills in
    history features (recent failure rate, streak, author record). Plain dicts so it pickles."""
    wf: dict = field(default_factory=dict)          # (repo, workflow) -> list of last WINDOW outcomes
    wf_streak: dict = field(default_factory=dict)
    wf_last_ts: dict = field(default_factory=dict)
    author: dict = field(default_factory=dict)      # actor -> [runs, fails]

    @classmethod
    def from_raw(cls, raw: pd.DataFrame) -> HistoryStore:
        st = cls()
        for r in raw.sort_values("created_at").itertuples():
            st.update(r.repo, r.workflow, r.actor, r.created_at, r.conclusion == "failure")
        return st

    def update(self, repo, workflow, actor, created_at, failed: bool):
        k = (repo, workflow)
        hist = self.wf.setdefault(k, [])
        hist.append(float(failed))
        del hist[:-WINDOW]
        self.wf_streak[k] = self.wf_streak.get(k, 0) + 1 if failed else 0
        self.wf_last_ts[k] = _utc(created_at)
        a = self.author.setdefault(actor, [0, 0])
        a[0] += 1
        a[1] += int(failed)

    def features(self, repo, workflow, actor, created_at) -> dict:
        k = (repo, workflow)
        hist = self.wf.get(k)
        last = self.wf_last_ts.get(k)
        now = _utc(created_at)
        runs, fails = self.author.get(actor, [0, 0])
        hours = 24 * 7.0
        if last is not None:
            hours = float(min(max((now - last).total_seconds() / 3600, 0), 24 * 30))
        return {
            "wf_recent_fail_rate": float(np.mean(hist)) if hist else PRIOR_RATE,
            "wf_prev_failed": float(hist[-1]) if hist else 0.0,
            "wf_fail_streak": float(self.wf_streak.get(k, 0)),
            "hours_since_last_run": hours,
            "author_prior_runs": float(runs),
            "author_fail_rate": (fails + PRIOR_RATE * PRIOR_N) / (runs + PRIOR_N),
        }


def main():
    import sys

    from cicd_predictor.data.validate import validate
    src = sys.argv[1] if len(sys.argv) > 1 else "data/raw/runs.csv"
    out = sys.argv[2] if len(sys.argv) > 2 else "data/processed/features.parquet"
    raw, _ = validate(pd.read_csv(src))
    feats = build_features(raw)
    from pathlib import Path
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out, index=False)
    print(f"wrote {feats.shape} to {out}")


if __name__ == "__main__":
    main()
