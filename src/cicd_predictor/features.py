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
    """Leak-free history features. df must be sorted by created_at.

    A run's outcome only becomes history once that run has FINISHED (start + duration), exactly as
    in production, where the API learns an outcome when /feedback reports it. Runs still in progress
    when the current run starts are invisible to it. Implemented as an event sweep through the same
    HistoryStore the API uses, so offline training and online serving compute identical features.
    """
    starts = pd.to_datetime(df["created_at"], utc=True)
    ends = starts + pd.to_timedelta(df["duration_sec"].fillna(0).clip(lower=0), unit="s")
    failed = (df["conclusion"] == "failure").to_numpy()
    repos, wfs, actors = df["repo"].to_numpy(), df["workflow"].to_numpy(), df["actor"].to_numpy()
    # events: (time, kind, row). kind 0 = start, 1 = finish -> at equal times a start does not see the finish
    events = sorted([(t, 0, i) for i, t in enumerate(starts)] + [(t, 1, i) for i, t in enumerate(ends)],
                    key=lambda e: (e[0], e[1], e[2]))
    store = HistoryStore()
    rows: list = [None] * len(df)
    for t, kind, i in events:
        if kind == 0:
            rows[i] = store.features(repos[i], wfs[i], actors[i], t)
        else:
            store.update(repos[i], wfs[i], actors[i], starts.iloc[i], bool(failed[i]))
    return pd.DataFrame(rows, index=df.index)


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
    def from_raw(cls, raw: pd.DataFrame, as_of=None) -> HistoryStore:
        """State after replaying every run that had finished (strictly) before `as_of` (default: all runs),
        in order of finishing time, the same order the offline event sweep uses."""
        d = raw.copy()
        d["t_start"] = pd.to_datetime(d["created_at"], utc=True)
        d["t_end"] = d["t_start"] + pd.to_timedelta(d["duration_sec"].fillna(0).clip(lower=0), unit="s")
        if as_of is not None:
            d = d[d["t_end"] < _utc(as_of)]
        d = d.reset_index(drop=True)
        d["i_ord"] = d.index
        st = cls()
        for r in d.sort_values(["t_end", "i_ord"]).itertuples():
            st.update(r.repo, r.workflow, r.actor, r.t_start, r.conclusion == "failure")
        return st

    @staticmethod
    def _key(repo, workflow) -> tuple[str, str]:
        # workflow ids arrive as ints from CSV and as strings from the API: one key type for both
        return str(repo), str(workflow)

    def normalize_keys(self) -> HistoryStore:
        """Convert keys of a store pickled before keys were normalized (int workflow ids)."""
        for d in (self.wf, self.wf_streak, self.wf_last_ts):
            items = list(d.items())
            d.clear()
            d.update({self._key(*k): v for k, v in items})
        return self

    def update(self, repo, workflow, actor, created_at, failed: bool):
        k = self._key(repo, workflow)
        hist = self.wf.setdefault(k, [])
        hist.append(float(failed))
        del hist[:-WINDOW]
        self.wf_streak[k] = self.wf_streak.get(k, 0) + 1 if failed else 0
        self.wf_last_ts[k] = _utc(created_at)
        a = self.author.setdefault(actor, [0, 0])
        a[0] += 1
        a[1] += int(failed)

    def features(self, repo, workflow, actor, created_at) -> dict:
        k = self._key(repo, workflow)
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
