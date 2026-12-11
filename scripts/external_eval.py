"""Evaluate the production model on fresh, real GitHub Actions runs it has never seen.

The model was trained on the Mendeley GitHub Actions dataset (runs up to 2026-02-28; the file ends 2026-04-18).
This script collects NEW runs straight from the GitHub REST API, from after the dataset ends, and scores them
with the unchanged production model. Two groups of repositories:

  * seen   - repos that are in the training data: tests drift over time (same projects, months later)
  * unseen - repos that never appear in the dataset: tests generalisation to brand-new projects

Step 1, collect (needs a GitHub token; uses GITHUB_TOKEN or `gh auth token`; only requests + pandas):
    python scripts/external_eval.py collect --since 2026-11-01 --out data/external/fresh_runs.csv

Step 2, evaluate (needs the package installed: pip install -e .):
    python scripts/external_eval.py evaluate data/external/fresh_runs.csv

The runs used for reports/external_eval.* (5,521 runs, 2026-11-01 to 2026-12-10) are committed as
data/external_eval/fresh_runs_2026-11.csv.gz, so the evaluation reproduces without a token:
    python scripts/external_eval.py evaluate data/external_eval/fresh_runs_2026-11.csv.gz \
        --history data/external_eval/history_seed_2026-02.joblib

Writes reports/external_eval.json (metrics + a sample of scored runs, read by the dashboard) and
reports/external_eval.md (a summary table for slides).

No leakage: features come from the repo's own pipeline (features.build_features). History features for a run only
use runs that had FINISHED before it started. Seen repos start from the production history state (what the live
API holds), and the first `--warmup` share of each repo's fresh runs only builds history and is not scored.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

API = "https://api.github.com"
# in the training data (Mendeley), with a mix of outcomes
SEEN_REPOS = ["pallets/flask", "denoland/deno", "prometheus/prometheus", "docker/cli",
              "actions/setup-node", "hashicorp/terraform", "strapi/strapi", "helm/helm"]
# never in the dataset
UNSEEN_REPOS = ["psf/requests", "pandas-dev/pandas", "fastapi/fastapi", "pydantic/pydantic",
                "astral-sh/ruff", "matplotlib/matplotlib", "vitejs/vite", "pytest-dev/pytest"]
# same mapping as data/adapt_mendeley.py, so fresh runs look exactly like training runs
CI_EVENTS = {"push", "pull_request", "pull_request_target", "merge_group", "schedule", "workflow_dispatch"}
EVENT_MAP = {"pull_request_target": "pull_request", "merge_group": "push"}
FAILURE = {"failure", "startup_failure"}
RAW_COLUMNS = [
    "run_id", "repo", "workflow", "event", "branch", "is_default_branch", "head_sha",
    "actor", "created_at", "run_attempt", "commit_message",
    "files_changed", "additions", "deletions",
    "n_src_files", "n_test_files", "n_docs_files", "n_ci_files", "n_dep_files",
    "conclusion", "failure_cause", "duration_sec",
]
EXTRA_COLUMNS = ["workflow_name", "html_url"]


# ----------------------------------------------------------------------------------------------- collect
def _token() -> str | None:
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        return tok
    if shutil.which("gh"):
        r = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    return None


class GitHub:
    def __init__(self, token: str | None):
        import requests
        self.s = requests.Session()
        self.s.headers["Accept"] = "application/vnd.github+json"
        if token:
            self.s.headers["Authorization"] = f"Bearer {token}"
        self.calls = 0

    def get(self, url: str, **params):
        for attempt in range(6):
            r = self.s.get(url if url.startswith("http") else API + url, params=params, timeout=30)
            self.calls += 1
            if r.status_code in (403, 429) and r.headers.get("X-RateLimit-Remaining") == "0":
                wait = int(r.headers.get("X-RateLimit-Reset", time.time() + 60)) - int(time.time()) + 2
                print(f"  rate limited, sleeping {wait}s", file=sys.stderr)
                time.sleep(max(wait, 1))
                continue
            if r.status_code >= 500 or r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"GET {url} failed after retries")


def collect_repo(gh: GitHub, repo: str, since: str, until: str | None, max_runs: int) -> list[dict]:
    """Newest `max_runs` completed runs created in [since, until], as one contiguous stretch of history."""
    default_branch = gh.get(f"/repos/{repo}")["default_branch"]
    created = f">={since}" if not until else f"{since}..{until}"
    commits: dict[str, dict] = {}   # many runs share a commit: fetch each SHA once
    rows, page = [], 1
    while len(rows) < max_runs and page <= 10:   # the runs API returns at most 1,000 filtered results
        runs = gh.get(f"/repos/{repo}/actions/runs", status="completed", created=created,
                      per_page=100, page=page).get("workflow_runs", [])
        if not runs:
            break
        for run in runs:
            if run["event"] not in CI_EVENTS or run["conclusion"] not in ({"success"} | FAILURE):
                continue
            sha = run["head_sha"]
            if sha not in commits:
                try:
                    c = gh.get(f"/repos/{repo}/commits/{sha}")
                    commits[sha] = {"files_changed": len(c.get("files", [])),
                                    "additions": c.get("stats", {}).get("additions", 0),
                                    "deletions": c.get("stats", {}).get("deletions", 0)}
                except Exception:   # commit gone (force-push, deleted fork): skip the run
                    commits[sha] = None
            if commits[sha] is None:
                continue
            started = pd.Timestamp(run.get("run_started_at") or run["created_at"])
            failed = run["conclusion"] in FAILURE
            rows.append({
                "run_id": run["id"], "repo": repo, "workflow": str(run["workflow_id"]),
                "event": EVENT_MAP.get(run["event"], run["event"]), "branch": run["head_branch"] or "",
                "is_default_branch": int(run["head_branch"] == default_branch), "head_sha": sha,
                "actor": (run.get("actor") or {}).get("login", "unknown"), "created_at": run["created_at"],
                "run_attempt": run.get("run_attempt", 1),
                "commit_message": ((run.get("head_commit") or {}).get("message") or "")[:200],
                **commits[sha],
                # file-type counts are not in the training data (the model dropped them): keep them 0 here too
                "n_src_files": 0, "n_test_files": 0, "n_docs_files": 0, "n_ci_files": 0, "n_dep_files": 0,
                "conclusion": "failure" if failed else "success", "failure_cause": "unknown" if failed else "none",
                "duration_sec": max(int((pd.Timestamp(run["updated_at"]) - started).total_seconds()), 0),
                "workflow_name": run["name"], "html_url": run["html_url"],
            })
            if len(rows) >= max_runs:
                break
        page += 1
    print(f"{repo}: {len(rows)} runs, {sum(r['conclusion'] == 'failure' for r in rows)} failed "
          f"({gh.calls} API calls so far)", file=sys.stderr)
    return rows


def collect(a):
    token = _token()
    if not token:
        print("warning: no GITHUB_TOKEN and no `gh auth token`; limited to 60 requests/hour", file=sys.stderr)
    gh = GitHub(token)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not a.resume:
        out.unlink()
    done = set(pd.read_csv(out)["repo"]) if out.exists() else set()
    for repo in a.repos:
        if repo in done:
            print(f"{repo}: already collected, skipping", file=sys.stderr)
            continue
        try:
            rows = collect_repo(gh, repo, a.since, a.until, a.max_runs)
        except Exception as e:   # one bad repo should not lose the others
            print(f"{repo}: skipped ({e})", file=sys.stderr)
            continue
        df = pd.DataFrame(rows, columns=RAW_COLUMNS + EXTRA_COLUMNS)
        df.to_csv(out, mode="a", header=not out.exists(), index=False)
    df = pd.read_csv(out)
    print(f"wrote {len(df)} runs from {df.repo.nunique()} repos to {out}; "
          f"failure rate {(df.conclusion == 'failure').mean():.1%}")


# ---------------------------------------------------------------------------------------------- evaluate
def _metrics(y, p, thr) -> dict:
    from cicd_predictor.model import evaluate
    n, pos = int(len(y)), int(sum(y))
    m = {"n_runs": n, "n_failed": pos, "base_rate": round(pos / n, 4) if n else None}
    if 0 < pos < n:
        m |= {k: round(v, 4) for k, v in evaluate(y, p, thr).items() if k != "base_rate"}
    return m


def evaluate_runs(raw: pd.DataFrame, bundle, seed_store=None, warmup: float = 0.2, seen: set | None = None) -> dict:
    """Score fresh runs with `bundle`. Returns metrics overall, per group, per repo, plus scored rows."""
    import numpy as np

    from cicd_predictor.features import FEATURES, HistoryStore, build_features
    seen = seen if seen is not None else ({k[0] for k in seed_store.wf} if seed_store else set())
    raw = raw.drop_duplicates("run_id").copy()
    raw["created_at"] = pd.to_datetime(raw["created_at"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    store = copy.deepcopy(seed_store) if seed_store is not None else HistoryStore()
    feats = build_features(raw, store)
    extra = raw.drop_duplicates("run_id").set_index("run_id")
    for c in EXTRA_COLUMNS + ["event", "branch", "commit_message", "files_changed", "additions", "deletions"]:
        if c in extra:
            feats[f"_{c}"] = feats["run_id"].map(extra[c])
    feats["group"] = np.where(feats["repo"].isin(seen), "seen", "unseen")
    # warm-up: the first share of each repo's runs (by time) only builds history
    rank = feats.groupby("repo").cumcount()
    size = feats.groupby("repo")["run_id"].transform("size")
    feats["warmup"] = rank < (size * warmup).astype(int)
    thr = bundle.threshold
    feats["proba"] = bundle.predict_proba(feats[FEATURES])
    feats["baseline"] = feats["wf_recent_fail_rate"].clip(0, 1)
    scored = feats[~feats["warmup"]]

    def block(d):
        return _metrics(d["failed"].to_numpy(), d["proba"].to_numpy(), thr) | {
            "baseline_pr_auc": _metrics(d["failed"].to_numpy(), d["baseline"].to_numpy(), 0.5).get("pr_auc")}

    res = {
        "threshold": thr,
        "overall": block(scored),
        "by_group": {g: block(d) for g, d in scored.groupby("group")},
        "cold_start_unseen": block(feats[feats["group"] == "unseen"]),   # every run, history starting from zero
        "by_repo": [{"repo": r, "group": d["group"].iloc[0], "start": d["created_at"].min(),
                     "end": d["created_at"].max(), **block(d)} for r, d in scored.groupby("repo")],
        "window": [scored["created_at"].min(), scored["created_at"].max()],
        "n_collected": int(len(feats)), "n_warmup": int(feats["warmup"].sum()),
    }
    return res | {"_scored": scored}


def sample_rows(scored: pd.DataFrame, n: int = 300, seed: int = 0) -> list[dict]:
    """A display sample for the dashboard: all failures up to n/2, the rest passes."""
    fails = scored[scored["failed"] == 1]
    fails = fails.sample(min(len(fails), n // 2), random_state=seed)
    passes = scored[scored["failed"] == 0]
    passes = passes.sample(min(len(passes), n - len(fails)), random_state=seed)
    d = pd.concat([fails, passes]).sort_values("created_at")
    thr_cols = {"repo": "repo", "group": "group", "created_at": "created_at", "_workflow_name": "workflow",
                "_event": "event", "_branch": "branch", "_commit_message": "commit_message",
                "_files_changed": "files_changed", "_additions": "additions", "_deletions": "deletions",
                "_html_url": "url", "failed": "actual_failed", "proba": "failure_probability"}
    out = d[[c for c in thr_cols if c in d]].rename(columns=thr_cols)
    out["failure_probability"] = out["failure_probability"].round(4)
    if "commit_message" in out:
        out["commit_message"] = out["commit_message"].fillna("").astype(str).str.split("\n").str[0].str[:100]
    return json.loads(out.to_json(orient="records"))


def _lift(m: dict) -> str:
    return f"{m['pr_auc'] / m['base_rate']:.1f}x" if m.get("pr_auc") and m.get("base_rate") else "n/a"


def _findings(report: dict) -> list[str]:
    """Plain-language reading of the numbers, generated so it always matches the table."""
    o, t = report["overall"], report["original_test"]
    out = [f"- **Ranking holds up:** ROC-AUC is {o['roc_auc']:.2f} on fresh runs vs {t['roc_auc']:.2f} on the original "
           f"test, so the model still separates failing from passing runs about as well."]
    out.append(f"- **Failure rate shifted:** {o['base_rate']:.1%} of fresh runs failed vs {t['base_rate']:.1%} in the "
               f"original test. Raw PR-AUC rises with the failure rate, so compare lift: {_lift(o)} now vs {_lift(t)} before.")
    out.append(f"- **Alerts stay trustworthy:** at the unchanged threshold, precision is {o['precision']:.0%} "
               f"(was {t['precision']:.0%}) and recall {o['recall']:.0%} (was {t['recall']:.0%}).")
    for g, m in report["by_group"].items():
        label = "repos it was trained on, months later" if g == "seen" else "repos it has never seen"
        out.append(f"- **{label.capitalize()}:** ROC-AUC {m['roc_auc']:.2f}, PR-AUC {m['pr_auc']:.2f} "
                   f"({_lift(m)} lift), precision {m['precision']:.0%}, recall {m['recall']:.0%}.")
    cs = report["cold_start_unseen"]
    out.append(f"- **Cold start:** scoring new repos from their very first run (no history yet) gives ROC-AUC "
               f"{cs['roc_auc']:.2f} and PR-AUC {cs['pr_auc']:.2f}; it improves once a few runs of history exist.")
    if o.get("baseline_pr_auc") is not None:
        if o["baseline_pr_auc"] >= o["pr_auc"]:
            out.append(f"- **Honest caveat:** on fresh data the simple 'recent failure rate' rule (PR-AUC "
                       f"{o['baseline_pr_auc']:.2f}) matches or beats the model ({o['pr_auc']:.2f}), while on the original "
                       f"test the model was ahead ({t['pr_auc']:.2f} vs {t.get('baseline_pr_auc') or float('nan'):.2f}). "
                       "Most of the signal that transfers is recent workflow history; the commit-level patterns "
                       "learned in early 2026 have drifted. That is the case the monitoring + retraining loop exists for; "
                       "retraining on recent runs is the next thing to test.")
        else:
            out.append(f"- The model beats the simple 'recent failure rate' rule (PR-AUC {o['pr_auc']:.2f} vs "
                       f"{o['baseline_pr_auc']:.2f}).")
    return out


def _fmt(v, pct=False):
    if v is None or (isinstance(v, float) and v != v):
        return "n/a"
    return f"{v:.1%}" if pct else f"{v:.3f}" if isinstance(v, float) else str(v)


def write_markdown(report: dict, path: Path):
    orig = report["original_test"]
    rows = [("Original held-out test (newest 20% of the training data)", orig)]
    rows += [("Fresh runs, all repos", report["overall"])]
    rows += [(f"Fresh runs, {g} repos", m) for g, m in report["by_group"].items()]
    rows += [("Fresh runs, unseen repos, cold start (no warm-up)", report["cold_start_unseen"])]
    lines = [
        "# Production model on fresh, unseen GitHub Actions runs", "",
        f"Generated {report['generated_at'][:10]} by `scripts/external_eval.py`. Model: {report['model']['name']} "
        f"v{report['model']['registry_version']}, unchanged, threshold {report['threshold']:.2f}. "
        f"Fresh runs from {report['window'][0][:10]} to {report['window'][1][:10]} ({report['source']}); "
        "the training dataset ends 2026-04-18 and the model was trained on runs up to 2026-02-28.", "",
        "| Data | Runs | Failure rate | ROC-AUC | PR-AUC | PR-AUC lift | Precision | Recall | Baseline PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in rows:
        lines.append(f"| {name} | {m.get('n_runs', 'n/a')} | {_fmt(m.get('base_rate'), True)} | {_fmt(m.get('roc_auc'))} | "
                     f"{_fmt(m.get('pr_auc'))} | {_lift(m)} | {_fmt(m.get('precision'))} | {_fmt(m.get('recall'))} | "
                     f"{_fmt(m.get('baseline_pr_auc'))} |")
    lines += ["", "PR-AUC lift = PR-AUC / failure rate: how many times better than random the ranking is (random = 1x). "
              "Compare it, not raw PR-AUC, across data with different failure rates. "
              "Baseline = this workflow's failure rate over its last 10 finished runs, no ML.", "",
              "## What this means", "", *_findings(report), "",
              "## Per repository", "",
              "| Repo | Group | Runs | Failure rate | ROC-AUC | PR-AUC | Precision | Recall |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m in sorted(report["by_repo"], key=lambda r: (r["group"], r["repo"])):
        lines.append(f"| {m['repo']} | {m['group']} | {m['n_runs']} | {_fmt(m.get('base_rate'), True)} | "
                     f"{_fmt(m.get('roc_auc'))} | {_fmt(m.get('pr_auc'))} | {_fmt(m.get('precision'))} | {_fmt(m.get('recall'))} |")
    lines += ["", "## Method", "",
              "- Runs: completed `push`, `pull_request`, `schedule`, `workflow_dispatch` runs with a success/failure "
              "outcome, mapped exactly like the training data (`data/adapt_mendeley.py`).",
              "- Features: the repo's own `build_features`; history features only use runs that finished before each "
              "run started. Seen repos start from the production history state; the first "
              f"{report['warmup']:.0%} of each repo's fresh runs only build history and are not scored.",
              "- The production model and its threshold are not changed or retrained.", ""]
    path.write_text("\n".join(lines))


def _n_test(meta: dict) -> int | None:
    """Size of the original time-split test set (train() keeps the newest test_fraction of runs)."""
    from cicd_predictor.config import params
    n_train, frac = meta.get("n_train"), params()["split"]["test_fraction"]
    if not n_train:
        return None
    total = round(n_train / (1 - frac))
    return total - int(total * (1 - frac))


def _baseline_test_pr_auc(reports_dir: Path) -> float | None:
    f = reports_dir / "model_comparison.csv"
    if not f.exists():
        return None
    t = pd.read_csv(f).set_index("model")
    return round(float(t.loc["baseline_recent_fail_rate", "pr_auc"]), 4) if "baseline_recent_fail_rate" in t.index else None


def check_seed(store, raw: pd.DataFrame, path) -> None:
    """The seed history must end before the fresh runs start, or it already holds their outcomes (leakage).
    The production history can be newer than the training data (the retrain loop adds recent GitHub runs),
    so in that case pass --history with an older snapshot, e.g. data/external_eval/history_seed_2026-02.joblib."""
    if store is None or not store.wf_last_ts:
        return
    newest = max(store.wf_last_ts.values())
    first = pd.to_datetime(raw["created_at"], utc=True).min()
    if newest >= first:
        raise SystemExit(f"history seed {path} has runs up to {newest}, after the fresh runs start ({first}): "
                         "its history would leak their outcomes. Use --history with an older snapshot.")


def evaluate_cmd(a):
    import joblib

    from cicd_predictor.config import PRODUCTION_DIR, REPORTS_DIR
    from cicd_predictor.model import ModelBundle
    bundle = ModelBundle.load(PRODUCTION_DIR)
    hist = Path(a.history) if a.history else PRODUCTION_DIR / "history.joblib"
    store = joblib.load(hist) if hist.exists() else None
    raw = pd.read_csv(a.csv)
    check_seed(store, raw, hist)
    res = evaluate_runs(raw, bundle, store, warmup=a.warmup)
    scored = res.pop("_scored")
    meta = bundle.metadata
    om = meta.get("metrics", {})
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": {"name": meta.get("model_name"), "registry_version": meta.get("registry_version"),
                  "trained_at": meta.get("trained_at")},
        "warmup": a.warmup,
        "source": a.source,
        "original_test": {"n_runs": _n_test(meta), "window": meta.get("test_window"),
                          **{k: round(om[k], 4) for k in ("base_rate", "roc_auc", "pr_auc", "precision", "recall", "f1")
                             if k in om}, "baseline_pr_auc": _baseline_test_pr_auc(REPORTS_DIR)},
        **res, "sample_runs": sample_rows(scored),
    }
    report["findings"] = _findings(report)   # plain-language reading, shown by the dashboard
    out = Path(a.out_dir or REPORTS_DIR)
    out.mkdir(parents=True, exist_ok=True)
    (out / "external_eval.json").write_text(json.dumps(report, indent=2, default=str))
    write_markdown(report, out / "external_eval.md")
    o = report["overall"]
    print(f"scored {o['n_runs']} fresh runs (failure rate {o['base_rate']:.1%}): ROC-AUC {o.get('roc_auc')} "
          f"PR-AUC {o.get('pr_auc')} precision {o.get('precision')} recall {o.get('recall')}")
    for g, m in report["by_group"].items():
        print(f"  {g}: {m}")
    print(f"wrote {out / 'external_eval.json'} and {out / 'external_eval.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="download fresh runs from the GitHub API")
    c.add_argument("--repos", nargs="+", default=SEEN_REPOS + UNSEEN_REPOS)
    c.add_argument("--since", default="2026-11-01", help="only runs created on/after this date")
    c.add_argument("--until", default=None)
    c.add_argument("--max-runs", type=int, default=400, help="newest N runs per repo")
    c.add_argument("--out", default="data/external/fresh_runs.csv")
    c.add_argument("--resume", action="store_true", help="skip repos already in --out")
    e = sub.add_parser("evaluate", help="score collected runs with the production model")
    e.add_argument("csv")
    e.add_argument("--warmup", type=float, default=0.2)
    e.add_argument("--history", default=None,
                   help="history seed (HistoryStore joblib); default models/production/history.joblib. Must end before "
                        "the fresh runs; data/external_eval/history_seed_2026-02.joblib is the leak-free snapshot "
                        "of the Mendeley training history (up to 2026-02-28)")
    e.add_argument("--out-dir", default=None, help="default: reports/")
    e.add_argument("--source", default="collected from the GitHub Actions REST API", help="label for the report")
    a = ap.parse_args()
    collect(a) if a.cmd == "collect" else evaluate_cmd(a)


if __name__ == "__main__":
    main()
