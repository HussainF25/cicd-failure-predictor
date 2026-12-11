"""Does the workflow health check predict real failures? Honest evaluation on pipelines it has never seen.

Inputs: the runs (data/raw/runs.csv or the raw Mendeley csv) and the workflow files fetched by
scripts/fetch_workflow_yamls.py (data/workflows/). Each run is matched with the version of its workflow file
fetched closest before the run (or the earliest one if none is before it).

Compared, all on the same runs:
  random                    PR-AUC = failure rate, ROC-AUC = 0.5
  rule score (no training)  the 0-100 risk score straight from the checker
  change only               model on what is known about the commit (size, message, trigger, time) - no history
  pipeline file             model on the checker's findings + structure of the YAML - no history
  pipeline file + change    both of the above
  history (reference)       recent failure rate of the workflow/author, what the production model leans on
Learned models are tested with GroupKFold *by repository*: every score comes from a model that never saw that repo,
which is what "a brand-new pipeline" means.

    python scripts/evaluate_pipeline_check.py data/raw/runs.csv --workflows data/workflows
Writes reports/pipeline_check_eval.json and reports/pipeline_check_eval.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cicd_predictor.pipeline_check import analyse, check_workflow, rule_counts  # noqa: E402

CHANGE = ["files_changed", "additions", "deletions", "log_churn", "hour", "weekday", "is_off_hours",
          "is_default_branch", "is_rerun", "msg_fix", "msg_wip", "msg_revert", "msg_len", "event_code"]
HISTORY = ["wf_recent_fail_rate", "wf_prev_failed", "wf_fail_streak", "hours_since_last_run",
           "author_prior_runs", "author_fail_rate"]
STATS = ["n_jobs", "n_steps", "max_matrix", "has_tests", "has_cache", "has_timeout", "has_permissions",
         "has_concurrency", "n_actions", "n_run_steps"]


def yaml_features(index: pd.DataFrame, root: Path) -> pd.DataFrame:
    """One row per fetched workflow file: risk score, verdict, per-rule counts and structure stats.
    Each file is judged as of the date of the run it came from (a runner retired later did not fail back then)."""
    rows = []
    for r in index[index["status"] == "ok"].itertuples():
        p = root / r.repo.replace("/", "__") / str(r.workflow) / f"{r.sha}.yml"
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        res = check_workflow(text, as_of=str(r.created_at))
        findings, stats = analyse(text, use_actionlint=False, as_of=str(r.created_at))
        row = {"repo": r.repo, "workflow": str(r.workflow), "snap_at": r.created_at, "sha": r.sha,
               "risk_score": res["risk_score"], "verdict": res["verdict"],
               "n_error": res["counts"]["error"], "n_warning": res["counts"]["warning"], "n_tip": res["counts"]["tip"]}
        row |= {k: float(stats.get(k, 0)) for k in STATS}
        row |= {f"rule_{k}": v for k, v in rule_counts(findings).items()}
        rows.append(row)
    out = pd.DataFrame(rows)
    rule_cols = [c for c in out.columns if c.startswith("rule_")]
    out[rule_cols] = out[rule_cols].fillna(0)
    return out


def match_runs(feats: pd.DataFrame, yf: pd.DataFrame) -> pd.DataFrame:
    """Attach to each run the workflow file version fetched closest before it (else the earliest one)."""
    f = feats.copy()
    f["workflow"] = f["workflow"].astype(str)
    f["_t"] = pd.to_datetime(f["created_at"], utc=True)
    y = yf.copy()
    y["_t"] = pd.to_datetime(y["snap_at"], utc=True)
    f, y = f.sort_values("_t"), y.sort_values("_t")
    back = pd.merge_asof(f, y.drop(columns=["repo"]), on="_t", by="workflow", direction="backward")
    fwd = pd.merge_asof(f, y.drop(columns=["repo"]), on="_t", by="workflow", direction="forward")
    miss = back["risk_score"].isna()
    for c in y.columns.drop(["repo", "_t"]):
        back[c] = back[c].where(~miss, fwd[c])
    return back.dropna(subset=["risk_score"]).drop(columns=["_t"]).reset_index(drop=True)


def _scores(y, p, groups) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    within = [roc_auc_score(y[groups == g], p[groups == g]) for g in np.unique(groups) if 0 < y[groups == g].mean() < 1]
    return {"pr_auc": round(float(average_precision_score(y, p)), 3), "roc_auc": round(float(roc_auc_score(y, p)), 3),
            "median_within_repo_roc_auc": round(float(np.median(within)), 3) if within else None}


def grouped_cv(df: pd.DataFrame, cols: list[str], folds: int = 5, seed: int = 0) -> np.ndarray:
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    y, g = df["failed"].to_numpy(), df["repo"].to_numpy()
    p = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=min(folds, len(np.unique(g)))).split(df, y, g):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
        m.fit(df.iloc[tr][cols], y[tr])
        p[te] = m.predict_proba(df.iloc[te][cols])[:, 1]
    return p


def evaluate(feats: pd.DataFrame, yf: pd.DataFrame) -> dict:
    from scipy.stats import spearmanr
    d = match_runs(feats, yf)
    d["event_code"] = d["event"].astype("category").cat.codes
    y, g = d["failed"].to_numpy(), d["repo"].to_numpy()
    yaml_cols = ["risk_score", "n_error", "n_warning", "n_tip"] + STATS + [c for c in d.columns if c.startswith("rule_")]
    res = {"runs_total": int(len(feats)), "runs_with_yaml": int(len(d)), "coverage": round(len(d) / max(len(feats), 1), 3),
           "repos": int(d.repo.nunique()), "workflows": int(d.workflow.nunique()),
           "failure_rate": round(float(y.mean()), 4), "models": {}}
    res["models"]["random"] = {"pr_auc": round(float(y.mean()), 3), "roc_auc": 0.5, "median_within_repo_roc_auc": 0.5}
    res["models"]["rule score (no training)"] = _scores(y, d["risk_score"].to_numpy(), g)
    for name, cols in [("change only", CHANGE), ("pipeline file", yaml_cols), ("pipeline file + change", yaml_cols + CHANGE),
                       ("history (reference)", CHANGE + HISTORY)]:
        res["models"][name] = _scores(y, grouped_cv(d, cols), g)
    res["by_verdict"] = (d.groupby("verdict")["failed"].agg(["size", "mean"]).round(4)
                         .rename(columns={"size": "runs", "mean": "failure_rate"}).to_dict("index"))
    wf = d.groupby("workflow").agg(score=("risk_score", "mean"), fail=("failed", "mean"), runs=("failed", "size"))
    rho = spearmanr(wf["score"], wf["fail"])
    res["workflow_level_spearman"] = {"rho": round(float(rho.statistic), 3), "p_value": round(float(rho.pvalue), 4),
                                      "workflows": int(len(wf))}
    rule_cols = [c for c in d.columns if c.startswith("rule_")]
    res["failure_rate_by_rule"] = {
        c[5:]: {"runs_with": int((d[c] > 0).sum()), "fail_with": round(float(d.loc[d[c] > 0, "failed"].mean()), 4),
                "fail_without": round(float(d.loc[d[c] == 0, "failed"].mean()), 4)}
        for c in sorted(rule_cols) if (d[c] > 0).sum() >= 50}
    return res


def to_markdown(r: dict) -> str:
    lines = ["# Workflow health check: evaluation on unseen repositories", "",
             f"{r['runs_with_yaml']:,} of {r['runs_total']:,} runs ({r['coverage']:.0%}) could be matched with their "
             f"workflow file: {r['workflows']} workflows in {r['repos']} repositories. Failure rate {r['failure_rate']:.1%}.",
             "", "Learned models: GroupKFold by repository (each score comes from a model that never saw that repo).", "",
             "| Approach | PR-AUC | ROC-AUC | Median ROC-AUC within a repo |", "|---|---|---|---|"]
    for k, v in r["models"].items():
        lines.append(f"| {k} | {v['pr_auc']} | {v['roc_auc']} | {v['median_within_repo_roc_auc']} |")
    lines += ["", "## Failure rate by verdict", "", "| Verdict | Runs | Failure rate |", "|---|---|---|"]
    for k, v in r["by_verdict"].items():
        lines.append(f"| {k} | {v['runs']:,} | {v['failure_rate']:.1%} |")
    s = r["workflow_level_spearman"]
    lines += ["", f"Workflow level: Spearman correlation between risk score and failure rate = {s['rho']} "
                  f"(p = {s['p_value']}, {s['workflows']} workflows).", "", "## Failure rate with / without each finding", "",
              "| Finding | Runs with it | Failure rate with | without |", "|---|---|---|---|"]
    for k, v in r["failure_rate_by_rule"].items():
        lines.append(f"| {k} | {v['runs_with']:,} | {v['fail_with']:.1%} | {v['fail_without']:.1%} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--workflows", default="data/workflows")
    ap.add_argument("--out", default="reports/pipeline_check_eval")
    a = ap.parse_args()
    from cicd_predictor.features import build_features
    head = pd.read_csv(a.runs, nrows=0).columns
    if "workflow_id" in head:
        from cicd_predictor.data.adapt_mendeley import adapt
        raw, _ = adapt(pd.read_csv(a.runs, low_memory=False))
    else:
        raw = pd.read_csv(a.runs)
    feats = build_features(raw)
    root = Path(a.workflows)
    yf = yaml_features(pd.read_csv(root / "index.csv", dtype=str), root)
    res = evaluate(feats, yf)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(res, indent=2))
    Path(a.out + ".md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
