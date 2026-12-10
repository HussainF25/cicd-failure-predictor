"""Fetch the GitHub Actions workflow files (YAML) behind the runs in our dataset.

For every (repo, workflow) in the runs file we download the workflow file as it was at a few commits
spread over the data period (default 4), so each run can be matched with the pipeline file it actually used.
Output (small text files, fine to commit):

    data/workflows/index.csv                         repo, workflow, name, path, sha, created_at, status
    data/workflows/<owner>__<repo>/<workflow>/<sha>.yml
    data/workflows/workflow_names.json               repo -> workflow id -> name (every workflow GitHub lists)

Usage (needs a GitHub token; `gh auth token` is used if GITHUB_TOKEN is not set):
    python scripts/fetch_workflow_yamls.py data/raw/runs.csv
    python scripts/fetch_workflow_yamls.py data/external/final_research_dataset_MASTER.csv --per-workflow 4

API cost: one call per repo for the workflow list + one per (workflow, commit): about 30 + 288 x 4 = ~1,200
requests for the Mendeley data, well under the 5,000/hour token limit. Re-running skips files already fetched.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cicd_predictor.data.collect_github import GitHub  # noqa: E402

OUT = Path("data/workflows")


def load_runs(path: str) -> pd.DataFrame:
    usecols = None
    head = pd.read_csv(path, nrows=0).columns
    if "workflow_id" in head:                       # raw Mendeley file
        from cicd_predictor.data.adapt_mendeley import adapt
        df, _ = adapt(pd.read_csv(path, low_memory=False))
    else:
        usecols = ["repo", "workflow", "head_sha", "created_at"]
        df = pd.read_csv(path, usecols=usecols, compression="infer")
    df["workflow"] = df["workflow"].astype(str)
    return df[["repo", "workflow", "head_sha", "created_at"]].dropna()


def pick_commits(runs: pd.DataFrame, n: int) -> pd.DataFrame:
    """n commits per workflow, evenly spread over time (always including the first and the last)."""
    rows = []
    for (repo, wf), g in runs.sort_values("created_at").groupby(["repo", "workflow"]):
        g = g.drop_duplicates("head_sha")
        idx = sorted({round(i * (len(g) - 1) / max(n - 1, 1)) for i in range(n)}) if len(g) > 1 else [0]
        for i in idx:
            r = g.iloc[i]
            rows.append({"repo": repo, "workflow": wf, "sha": r.head_sha, "created_at": r.created_at})
    return pd.DataFrame(rows)


def token() -> str | None:
    t = os.environ.get("GITHUB_TOKEN")
    if t:
        return t
    try:
        return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", help="runs csv (schema of data/raw/runs.csv) or the raw Mendeley csv")
    ap.add_argument("--per-workflow", type=int, default=4)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = token()
    if not tok:
        sys.exit("No GitHub token: run `gh auth login` or export GITHUB_TOKEN.")
    gh = GitHub(tok)

    targets = pick_commits(load_runs(a.runs), a.per_workflow)
    print(f"{targets.workflow.nunique()} workflows, {len(targets)} (workflow, commit) pairs to fetch")
    idx_path = out / "index.csv"
    done = pd.read_csv(idx_path, dtype=str) if idx_path.exists() else pd.DataFrame()
    have = set(zip(done.get("workflow", []), done.get("sha", []), strict=False))
    rows = done.to_dict("records")
    names_path = out / "workflow_names.json"
    names = json.loads(names_path.read_text()) if names_path.exists() else {}

    for repo, g in targets.groupby("repo"):
        try:
            wfs, page = {}, 1
            while True:
                data = gh.get(f"/repos/{repo}/actions/workflows", per_page=100, page=page)
                for w in data.get("workflows", []):
                    wfs[str(w["id"])] = w
                if len(data.get("workflows", [])) < 100:
                    break
                page += 1
        except requests.HTTPError as e:
            print(f"  {repo}: cannot list workflows ({e})")
            continue
        names[repo] = {k: w.get("name", "") for k, w in sorted(wfs.items())}
        names_path.write_text(json.dumps(names, indent=1, sort_keys=True))
        for t in g.itertuples():
            if (t.workflow, t.sha) in have:
                continue
            w = wfs.get(t.workflow)
            row = {"repo": repo, "workflow": t.workflow, "name": (w or {}).get("name", ""),
                   "path": (w or {}).get("path", ""), "state": (w or {}).get("state", ""),
                   "sha": t.sha, "created_at": t.created_at, "status": "ok"}
            if not w or not str(row["path"]).startswith(".github/workflows/"):
                row["status"] = "no-workflow-file"     # e.g. dynamic workflows (Dependabot, CodeQL default setup)
            else:
                try:
                    c = gh.get(f"/repos/{repo}/contents/{row['path']}", ref=t.sha)
                    text = base64.b64decode(c["content"]).decode("utf-8", errors="replace")
                    f = out / repo.replace("/", "__") / t.workflow / f"{t.sha}.yml"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(text, encoding="utf-8")
                except requests.HTTPError as e:
                    row["status"] = f"http-{e.response.status_code}"   # 404: file had another path at that commit
            rows.append(row)
            have.add((t.workflow, t.sha))
        pd.DataFrame(rows).to_csv(idx_path, index=False)
        ok = sum(1 for r in rows if r["repo"] == repo and r["status"] == "ok")
        print(f"  {repo}: {ok} files")
    idx = pd.DataFrame(rows)
    print(f"done: {(idx.status == 'ok').sum()} files for {idx[idx.status == 'ok'].workflow.nunique()} workflows "
          f"-> {out}")


if __name__ == "__main__":
    main()
