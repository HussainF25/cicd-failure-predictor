"""Champion/challenger promotion gate.

The candidate replaces production only if it passes absolute quality gates AND is at least as
good as the current production model on the same, most recent evaluation data. Every decision
(promoted or rejected, and why) is appended to reports/decisions.jsonl and tagged in MLflow.

    python -m cicd_predictor.pipeline.promote
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone

import pandas as pd

from cicd_predictor.config import CANDIDATE_DIR, PRODUCTION_DIR, REPORTS_DIR, ROOT, params
from cicd_predictor.features import TARGET
from cicd_predictor.model import ModelBundle, evaluate


def eval_set(data_path=None) -> pd.DataFrame:
    p = params()
    df = pd.read_parquet(data_path or ROOT / p["data"]["processed_path"]).sort_values("created_at")
    return df.iloc[int(len(df) * (1 - p["split"]["test_fraction"])):]


def log_decision(decision: dict):
    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / "decisions.jsonl", "a") as f:
        f.write(json.dumps(decision, default=str) + "\n")


def promote(force: bool = False, reason: str = "", data_path=None) -> dict:
    gate = params()["gate"]
    primary = params()["train"]["primary_metric"]
    cand = ModelBundle.load(CANDIDATE_DIR)
    ev = eval_set(data_path)
    c_metrics = evaluate(ev[TARGET], cand.predict_proba(ev), cand.threshold)
    c_metrics["latency_p95_ms"] = cand.latency_p95_ms(ev)
    checks = {
        f"{primary}>={gate['min_pr_auc']}": c_metrics[primary] >= gate["min_pr_auc"],
        f"f1>={gate['min_f1']}": c_metrics["f1"] >= gate["min_f1"],
        f"p95_latency<={gate['max_p95_latency_ms']}ms": c_metrics["latency_p95_ms"] <= gate["max_p95_latency_ms"],
    }
    p_metrics = None
    if (PRODUCTION_DIR / "bundle.joblib").exists():
        prod = ModelBundle.load(PRODUCTION_DIR)
        p_metrics = evaluate(ev[TARGET], prod.predict_proba(ev), prod.threshold)
        checks["beats_production"] = c_metrics[primary] >= p_metrics[primary] + gate["min_improvement"]
    passed = force or all(checks.values())
    decision = {
        "timestamp": datetime.now(timezone.utc).isoformat(), "decision": "promoted" if passed else "rejected",
        "reason": reason or ("all gates passed" if passed else "failed: " + ", ".join(k for k, v in checks.items() if not v)),
        "candidate": cand.metadata.get("model_name"), "candidate_version": cand.metadata.get("registry_version"),
        "candidate_metrics": c_metrics, "production_metrics": p_metrics, "checks": checks,
        "eval_rows": len(ev), "data_version": cand.metadata.get("data_version"),
    }
    if passed:
        if PRODUCTION_DIR.exists():
            archive = PRODUCTION_DIR.parent / "archive" / datetime.now().strftime("%Y%m%d-%H%M%S")
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(PRODUCTION_DIR, archive)
            shutil.rmtree(PRODUCTION_DIR)
        shutil.copytree(CANDIDATE_DIR, PRODUCTION_DIR)
    _mlflow_alias(cand, passed, decision)
    log_decision(decision)
    print(json.dumps({k: decision[k] for k in ("decision", "reason", "candidate", "candidate_version")}, indent=2))
    return decision


def _mlflow_alias(cand: ModelBundle, passed: bool, decision: dict):
    try:
        import mlflow

        from cicd_predictor.train import setup_mlflow
        cfg = setup_mlflow()
        client = mlflow.MlflowClient()
        v = cand.metadata.get("registry_version")
        if v is None:
            return
        client.set_model_version_tag(cfg["registered_model"], v, "gate_decision", decision["decision"])
        client.set_model_version_tag(cfg["registered_model"], v, "gate_reason", decision["reason"][:250])
        if passed:
            client.set_registered_model_alias(cfg["registered_model"], "champion", v)
    except Exception as e:  # registry is best-effort; local production dir is the source of truth for serving
        print(f"warning: MLflow alias update failed: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--data", default=None)
    a = ap.parse_args()
    promote(force=a.force, data_path=a.data)


if __name__ == "__main__":
    main()
