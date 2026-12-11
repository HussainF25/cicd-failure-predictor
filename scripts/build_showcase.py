"""Build the showcase snapshot that the deployed dashboard displays (showcase/).

Runs the real pipeline end to end in a throw-away project root, then exports what it produced:

    data/raw/runs.csv  -> validate (pandera) -> features -> train 5 models (MLflow) -> promote v1
    -> feedback loop on 4 batches: real March 2026 data, a corrupt batch, a drifted batch, a batch with broken labels

Everything in showcase/ is a record of that run (MLflow runs and registry, data versions, validation
reports, loop decisions), plus compact copies of the data so the live loop (scripts/run_feedback_demo.py)
can be replayed on GitHub Actions.

    make data                        # Mendeley CSV -> data/raw/runs.csv + data/incoming/ batches
    python scripts/build_showcase.py --dataset data/external/final_research_dataset_MASTER.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "showcase"
# Batches replayed through the feedback loop, in this order. (file in data/incoming, how it was made)
BATCHES = [
    ("batch_2026-03", "Real runs from March 2026 (never seen in training)"),
    ("corrupt_batch", "April 2026 runs with 5% of rows broken (negative line counts, outcome \"maybe\")"),
    ("drifted_2026-05", "April 2026 runs with simulated drift: 60% new authors, half the changes 6x bigger, "
                        "scheduled runs failing far more often"),
    ("noisy_labels_2026-06", "March 2026 runs with a broken label source: every outcome replaced by a random "
                             "coin flip (30% failure)"),
]
ENV = dict(os.environ, MLFLOW_DISABLE_AGENT_HINT="1", MLFLOW_DISABLE_TELEMETRY="true", DO_NOT_TRACK="1",
           PYTHONPATH=str(REPO / "src"))


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sh(args, root: Path, check=True) -> subprocess.CompletedProcess:
    p = subprocess.run([sys.executable, *args], cwd=root, env=ENV | {"CICD_ROOT": str(root)},
                       capture_output=True, text=True)
    print(f"$ {' '.join(map(str, args))}  -> rc {p.returncode}")
    if check and p.returncode:
        print(p.stdout[-3000:], p.stderr[-3000:])
        raise SystemExit(p.returncode)
    return p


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


def export_mlflow(db: Path) -> dict:
    import mlflow
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name("cicd-failure-predictor")
    runs = []
    for r in client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"], max_results=500):
        runs.append({"run_id": r.info.run_id, "name": r.info.run_name, "parent": r.data.tags.get("mlflow.parentRunId"),
                     "start": datetime.fromtimestamp(r.info.start_time / 1000, timezone.utc).isoformat(),
                     "status": r.info.status, "params": r.data.params, "metrics": r.data.metrics,
                     "tags": {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")}})
    aliases: dict[str, list] = {}
    for alias, ver in client.get_registered_model("cicd-failure-predictor").aliases.items():
        aliases.setdefault(str(ver), []).append(alias)
    versions = []
    for v in client.search_model_versions("name='cicd-failure-predictor'"):
        versions.append({"version": int(v.version), "run_id": v.run_id,
                         "created": datetime.fromtimestamp(v.creation_timestamp / 1000, timezone.utc).isoformat(),
                         "aliases": aliases.get(str(v.version), []), "tags": dict(v.tags)})
    return {"experiment": exp.name, "tracking": "MLflow (SQLite backend)", "runs": runs,
            "registered_model": "cicd-failure-predictor", "versions": sorted(versions, key=lambda v: v["version"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", help="the Mendeley CSV, to record ingestion stats")
    ap.add_argument("--keep", action="store_true", help="keep the temporary project root")
    ap.add_argument("--update-production", action="store_true",
                    help="also copy this run's v1 model into models/production, so served model = registry v1")
    a = ap.parse_args()

    raw = REPO / "data/raw/runs.csv"
    inc = REPO / "data/incoming"
    if not raw.exists():
        raise SystemExit("run `make data` first (needs data/raw/runs.csv and data/incoming/)")
    root = Path(tempfile.mkdtemp(prefix="showcase-"))
    for d in ["data/raw", "data/processed", "data/incoming", "reports", "models"]:
        (root / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "params.yaml", root)
    shutil.copy(raw, root / "data/raw/runs.csv")
    for name, _ in BATCHES:
        shutil.copy(inc / f"{name}.csv", root / f"data/incoming/{name}.csv")

    # 1-3: validate -> features -> train + register + promote v1
    sh(["-m", "cicd_predictor.data.validate", "data/raw/runs.csv", "reports/validation.json"], root)
    sh(["-m", "cicd_predictor.features", "data/raw/runs.csv", "data/processed/features.parquet"], root)
    sh(["-m", "cicd_predictor.train", "--tag", "initial"], root)
    if OUT.exists():
        shutil.rmtree(OUT)
    for d in ["data/batches", "feedback_loop", "traffic"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(root / "mlflow.db", OUT / "mlflow_initial.db")       # registry state the live loop starts from
    initial_meta = json.loads((root / "models/production/metadata.json").read_text())
    stage = {
        "validation": json.loads((root / "reports/validation.json").read_text()),
        "features_rows": int(len(pd.read_parquet(root / "data/processed/features.parquet"))),
        "features_md5": md5(root / "data/processed/features.parquet")[:12],
        "raw_md5": md5(root / "data/raw/runs.csv")[:12],
        "model_comparison": pd.read_csv(root / "reports/model_comparison.csv").drop(columns=["run_id"], errors="ignore")
        .round(4).to_dict(orient="records"),
        "production_metadata": initial_meta,
    }

    # 4: feedback loop, one batch after another (state carries over, as in production)
    loop = []
    api = start_api(root, 8766, ENV)          # the "deployed" API; promoted models are hot-reloaded into it
    ENV["API_URL"] = "http://127.0.0.1:8766"
    for name, desc in BATCHES:
        p = sh(["-m", "cicd_predictor.pipeline.feedback_loop", f"data/incoming/{name}.csv"], root, check=False)
        rep = json.loads((root / f"reports/feedback_loop/{name}.json").read_text())
        rep["description"] = desc
        rep["exit_code"] = p.returncode
        (OUT / f"feedback_loop/{name}.json").write_text(json.dumps(rep, indent=2, default=str))
        loop.append({"batch": name, "description": desc, "action": rep.get("action"), "decision": rep.get("decision")})
    api.terminate()
    ENV.pop("API_URL")
    shutil.copy(root / "reports/decisions.jsonl", OUT / "feedback_loop/decisions.jsonl")

    # the v1 model this run promoted first is the one the API serves (archived when v2 was promoted)
    first = sorted((root / "models/archive").iterdir())[0] if (root / "models/archive").exists() else None
    if first is not None and a.update_production:
        for f in ("bundle.joblib", "metadata.json", "history.joblib", "reference.parquet"):
            shutil.copy(first / f, REPO / "models/production" / f)

    # 5: experiment tracking + registry after the whole run
    (OUT / "experiments.json").write_text(json.dumps(export_mlflow(root / "mlflow.db"), indent=1, default=str))

    # 6: data lineage
    lineage = {"generated_at": datetime.now(timezone.utc).isoformat(), "stages": stage, "loop": loop,
               "dvc_lock": (REPO / "dvc.lock").read_text() if (REPO / "dvc.lock").exists() else None,
               "batches": {}}
    if a.dataset:
        sys.path.insert(0, str(REPO / "src"))
        from cicd_predictor.data.adapt_mendeley import adapt
        src = pd.read_csv(a.dataset, low_memory=False)
        _, stats = adapt(src)
        lineage["ingest"] = stats | {"source_file": Path(a.dataset).name, "source_md5": md5(Path(a.dataset))[:12],
                                     "source_rows": len(src)}
    for name, _ in BATCHES:
        df = pd.read_csv(inc / f"{name}.csv")
        df.to_parquet(OUT / f"data/batches/{name}.parquet", compression="zstd", index=False)
        lineage["batches"][name] = {"rows": len(df), "md5": md5(inc / f"{name}.csv")[:12]}
    pd.read_csv(raw).to_parquet(OUT / "data/history.parquet", compression="zstd", index=False)
    (OUT / "lineage.json").write_text(json.dumps(lineage, indent=1, default=str))

    # 7: traffic samples the dashboard replays through the live API (real runs and drifted runs)
    # Contiguous slices, so the API's run history stays complete as outcomes are reported back:
    # one full real week (Mon-Sun) and the first 3,000 drifted runs from Monday 4 May.
    for name, start, end, n in [("batch_2026-03", "2026-03-02", "2026-03-09", None),
                                ("drifted_2026-05", "2026-05-04", "2026-06-01", 3000)]:
        df = pd.read_csv(inc / f"{name}.csv").sort_values("created_at")
        t = pd.to_datetime(df["created_at"], utc=True)
        df = df[(t >= pd.Timestamp(start, tz="UTC")) & (t < pd.Timestamp(end, tz="UTC"))]
        (df.head(n) if n else df).to_parquet(OUT / f"traffic/{name}.parquet", index=False)

    # 8: what really happened next (Mar-Apr 2026, never used in training) for every workflow
    nxt = pd.concat([pd.read_csv(inc / "batch_2026-03.csv"), pd.read_csv(inc / "batch_2026-04.csv")])
    reality = {}
    for (repo, wf), g in nxt.groupby(["repo", "workflow"]):
        g = g.sort_values("created_at")
        reality.setdefault(repo, {})[str(wf)] = {"runs": len(g), "failed": int((g.conclusion == "failure").sum()),
                                                 "first": g.created_at.iloc[0], "last": g.created_at.iloc[-1],
                                                 "next10_failed": int((g.head(10).conclusion == "failure").sum())}
    (OUT / "reality.json").write_text(json.dumps(reality, indent=0))

    # 9: test inventory
    p = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=REPO, capture_output=True, text=True)
    tests = [line for line in p.stdout.splitlines() if "::" in line]
    per_file: dict[str, int] = {}
    for t in tests:
        per_file[t.split("::")[0]] = per_file.get(t.split("::")[0], 0) + 1
    (OUT / "tests.json").write_text(json.dumps({"total": len(tests), "per_file": per_file}, indent=1))

    print(f"showcase written to {OUT}")
    print(json.dumps(loop, indent=1))
    if a.keep:
        print(f"project root kept at {root}")
    else:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
