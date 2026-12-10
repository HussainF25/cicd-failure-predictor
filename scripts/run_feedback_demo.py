"""Run one real feedback-loop cycle on a batch, starting from the deployed state, in a throw-away copy.

Starting state = what the API serves today: models/production (registry v1), the training history in
showcase/data/history.parquet and the MLflow registry in showcase/mlflow_initial.db. The repo itself is
not changed, so the demo can be repeated. Used by .github/workflows/feedback-loop-demo.yml; also runs locally:

    python scripts/run_feedback_demo.py drifted_2026-05 --out /tmp/loop
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SHOW = REPO / "showcase"
BATCHES = ["batch_2026-03", "corrupt_batch", "drifted_2026-05", "noisy_labels_2026-06"]


def prepare(root: Path, batch: str) -> Path:
    for d in ["data/raw", "data/processed", "data/incoming", "reports", "models"]:
        (root / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "params.yaml", root)
    shutil.copytree(REPO / "models/production", root / "models/production")
    shutil.copy(SHOW / "mlflow_initial.db", root / "mlflow.db")
    pd.read_parquet(SHOW / "data/history.parquet").to_csv(root / "data/raw/runs.csv", index=False)
    out = root / f"data/incoming/{batch}.csv"
    pd.read_parquet(SHOW / f"data/batches/{batch}.parquet").to_csv(out, index=False)
    return out


def start_api(root: Path, port: int, env: dict) -> subprocess.Popen:
    """A real API instance serving root/models/production, so a promoted model is hot-reloaded into it."""
    import time

    import requests
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "cicd_predictor.api.main:app", "--port", str(port)],
                         cwd=root, env=env | {"CICD_ROOT": str(root), "PREDICTION_DB": str(root / "predictions.db")},
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=2).json().get("model_loaded"):
                return p
        except Exception:
            time.sleep(1)
    p.kill()
    raise SystemExit("API did not start")


def summary_md(rep: dict) -> str:
    L = [f"## Feedback loop: `{rep['batch']}`", "", "| Step | Result |", "|---|---|"]
    v = rep.get("validation", {})
    if rep.get("validation_failed"):
        err = rep["validation_error"].replace("\n", "<br>")
        L += [f"| 1. Ingest + validate (pandera) | **REJECTED**: {err} |",
              "| 2-7 | not run: nothing ingested, production model v1 kept |"]
        return "\n".join(L) + "\n"
    L.append(f"| 1. Ingest + validate (pandera) | passed: {v.get('rows')} rows, failure rate {v.get('failure_rate')} |")
    lm = rep.get("live_metrics", {})
    d = rep.get("drift", {})
    L.append(f"| 2. Score with production v{rep.get('production_model')} | live PR-AUC {lm.get('pr_auc', 0):.3f}, "
             f"F1 {lm.get('f1', 0):.3f} |")
    L.append(f"| 3. Detect (PSI drift, performance, label shift) | {d.get('n_drifted')} feature(s) drifted; "
             f"triggers: {', '.join(rep.get('trigger_reasons') or ['none'])} |")
    if not rep.get("retrain_triggered"):
        L.append("| 4-7 | no retrain needed; production model kept |")
        return "\n".join(L) + "\n"
    cm, pm = rep.get("candidate_metrics", {}), rep.get("production_metrics") or {}
    L += [f"| 4. Retrain (5 models, MLflow) | best: {rep.get('candidate_model')} |",
          f"| 5. Revalidate (promotion gate) | candidate PR-AUC {cm.get('pr_auc', 0):.3f} / F1 {cm.get('f1', 0):.3f} vs "
          f"production PR-AUC {pm.get('pr_auc', 0):.3f} / F1 {pm.get('f1', 0):.3f}: {rep.get('decision_reason')} |",
          f"| 6. New model version | registry v{rep.get('candidate_version')} |",
          f"| 7. Redeploy or reject | **{str(rep.get('decision')).upper()}**: {rep.get('action')}"
          + (f"; running API now serves v{rep['api_reload'].get('version')}" if isinstance(rep.get("api_reload"), dict)
             else "") + " |"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", choices=BATCHES)
    ap.add_argument("--out", default=None, help="folder for the report and the candidate model")
    a = ap.parse_args()
    root = Path(tempfile.mkdtemp(prefix="loop-"))
    batch_csv = prepare(root, a.batch)
    env = dict(os.environ, CICD_ROOT=str(root), MLFLOW_DISABLE_AGENT_HINT="1", MLFLOW_DISABLE_TELEMETRY="true",
               DO_NOT_TRACK="1")
    api = start_api(root, 8765, env)          # the "deployed" API the loop redeploys into
    try:
        p = subprocess.run([sys.executable, "-m", "cicd_predictor.pipeline.feedback_loop", str(batch_csv)], cwd=root,
                           env=env | {"API_URL": "http://127.0.0.1:8765"}, text=True)
    finally:
        api.terminate()
    rep = json.loads((root / f"reports/feedback_loop/{a.batch}.json").read_text())
    md = summary_md(rep)
    print(md)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(md)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(rep, indent=2, default=str))
        if rep.get("decision") == "promoted":
            shutil.copytree(root / "models/production", out / "promoted_model", dirs_exist_ok=True)
        elif (root / "models/candidate").exists():
            shutil.copytree(root / "models/candidate", out / "rejected_candidate", dirs_exist_ok=True)
    # a corrupt batch is a successful demo of the validation gate, not a failed job
    if p.returncode and not rep.get("validation_failed"):
        raise SystemExit(p.returncode)


if __name__ == "__main__":
    main()
