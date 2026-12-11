"""MLOps feedback loop:

    new data batch -> validate -> score with production model -> detect drift / performance drop
      -> retrain -> revalidate (promotion gate) -> new model version -> promote (redeploy) or reject

    python -m cicd_predictor.pipeline.feedback_loop data/incoming/batch_2026-03.csv
    python -m cicd_predictor.pipeline.feedback_loop data/incoming/batch_2026-03.csv --force-retrain

If API_URL is set (e.g. http://localhost:8000) a promoted model is hot-reloaded into the running API.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from cicd_predictor.config import PRODUCTION_DIR, REPORTS_DIR, ROOT, params
from cicd_predictor.data.validate import validate
from cicd_predictor.features import FEATURES, TARGET, build_features
from cicd_predictor.model import ModelBundle, evaluate
from cicd_predictor.monitoring.drift import drift_report


def score_batch(batch_raw: pd.DataFrame, history_raw: pd.DataFrame) -> pd.DataFrame:
    """Build features for the new batch using full history (so history features are correct)."""
    allf = build_features(pd.concat([history_raw, batch_raw], ignore_index=True))
    return allf[allf["run_id"].isin(set(batch_raw["run_id"]))]


def run(batch_path: str, force_retrain: bool = False) -> dict:
    p = params()
    mon = p["monitoring"]
    raw_path = ROOT / p["data"]["raw_path"]
    batch_name = Path(batch_path).name.split(".")[0]
    report = {"batch": batch_name, "started_at": datetime.now(timezone.utc).isoformat()}

    # 1. ingest + validate the new data; a batch that breaks the data contract stops here
    incoming = pd.read_csv(batch_path)
    n_dupes = int(incoming.duplicated("run_id").sum())  # e.g. API pagination overlap: same run fetched twice
    incoming = incoming.drop_duplicates("run_id", keep="last")
    try:
        batch, vrep = validate(incoming, min_rows=50)
    except ValueError as e:
        report |= {"validation_failed": True, "validation_error": str(e), "retrain_triggered": False,
                   "action": "rejected at data validation; nothing ingested, production model kept"}
        return _save(report)
    vrep["duplicate_run_ids_dropped"] = n_dupes
    history = pd.read_csv(raw_path)
    batch = batch[~batch["run_id"].isin(history["run_id"])]
    report["validation"] = vrep | {"new_rows": len(batch)}
    if batch.empty:
        report["action"] = "skipped: batch already ingested"
        return _save(report)

    # 2. score with the production model: live performance + drift
    prod = ModelBundle.load(PRODUCTION_DIR)
    feats = score_batch(batch, history)
    proba = prod.predict_proba(feats)
    live = evaluate(feats[TARGET], proba, prod.threshold)
    ref = pd.read_parquet(PRODUCTION_DIR / "reference.parquet")
    drift = drift_report(ref, feats[FEATURES + [TARGET]], prod.predict_proba(ref.sample(min(len(ref), 20000), random_state=0)),
                         proba, features=prod.metadata.get("features"))
    train_metrics = prod.metadata.get("metrics", {})
    perf_drop = live["f1"] < mon["min_live_f1"] or live["pr_auc"] < train_metrics.get("pr_auc", 0) * 0.9
    report |= {"production_model": prod.metadata.get("registry_version"), "live_metrics": live,
               "drift": {k: v for k, v in drift.items() if k != "features"},
               "top_drifted_features": drift["features"][:8]}

    # 3. detection
    reasons = []
    if drift["dataset_drift"]:
        reasons.append(f"data drift ({drift['n_drifted']} features over PSI {mon['psi_alert']})")
    if perf_drop:
        reasons.append(f"performance drop (live F1 {live['f1']:.3f}, PR-AUC {live['pr_auc']:.3f})")
    # label shift: the failure rate of the new batch moved far from the recent history
    hist_rate = float((history.sort_values("created_at").tail(len(batch))["conclusion"] == "failure").mean())
    batch_rate = float((batch["conclusion"] == "failure").mean())
    report["label_rate"] = {"recent_history": round(hist_rate, 4), "batch": round(batch_rate, 4)}
    if abs(batch_rate - hist_rate) > mon.get("max_label_shift", 0.1):
        reasons.append(f"label shift (failure rate {hist_rate:.1%} -> {batch_rate:.1%})")
    if force_retrain:
        reasons.append("forced")
    report["retrain_triggered"] = bool(reasons)
    report["trigger_reasons"] = reasons

    # 4. new data joins the versioned training set (labels are now known). If the retrained model is
    #    rejected, the batch is suspect: it is taken back out and quarantined (see step 7).
    pd.concat([history, batch], ignore_index=True).to_csv(raw_path, index=False)
    _rebuild_features(raw_path, p)

    if not reasons:
        report["action"] = "no retrain needed; production model kept"
        return _save(report)

    # 5. retrain -> 6. revalidate via the promotion gate -> 7. promote/reject
    from cicd_predictor.pipeline.promote import promote
    from cicd_predictor.train import train
    meta = train(run_tag=f"retrain-{batch_name}", promote_if_empty=False)
    decision = promote(reason="")
    report |= {"candidate_version": meta.get("registry_version"), "candidate_model": meta.get("model_name"),
               "decision": decision["decision"], "decision_reason": decision["reason"],
               "candidate_metrics": decision["candidate_metrics"], "production_metrics": decision["production_metrics"]}
    report["action"] = f"retrained; candidate {decision['decision']}"
    if decision["decision"] == "promoted":
        _reload_api(report)
    else:
        # quarantine: keep the suspect batch out of future training until someone reviews it
        history.to_csv(raw_path, index=False)
        _rebuild_features(raw_path, p)
        qdir = ROOT / "data" / "quarantine"
        qdir.mkdir(parents=True, exist_ok=True)
        batch.to_csv(qdir / f"{batch_name}.csv", index=False)
        report["quarantined_to"] = str(qdir / f"{batch_name}.csv")
        report["action"] += "; batch quarantined (removed from training data)"
    return _save(report)


def _rebuild_features(raw_path, p):
    build_features(pd.read_csv(raw_path)).to_parquet(ROOT / p["data"]["processed_path"], index=False)


def _reload_api(report: dict):
    url = os.environ.get("API_URL")
    if not url:
        return
    try:
        import requests
        r = requests.post(f"{url.rstrip('/')}/admin/reload", timeout=30)
        report["api_reload"] = r.json()
    except Exception as e:
        report["api_reload"] = f"failed: {e}"


def _save(report: dict) -> dict:
    out = REPORTS_DIR / "feedback_loop"
    out.mkdir(parents=True, exist_ok=True)
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    (out / f"{report['batch']}.json").write_text(json.dumps(report, indent=2, default=str))
    with open(out / "history.jsonl", "a") as f:
        f.write(json.dumps({k: report.get(k) for k in ("batch", "finished_at", "validation_failed", "retrain_triggered",
                                                         "trigger_reasons",
                                                         "action", "decision", "candidate_version")}, default=str) + "\n")
    print(json.dumps({k: report.get(k) for k in ("batch", "live_metrics", "retrain_triggered", "trigger_reasons",
                                                  "action", "decision_reason")}, indent=2, default=str))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--force-retrain", action="store_true")
    a = ap.parse_args()
    rep = run(a.batch, a.force_retrain)
    if rep.get("validation_failed"):
        print(rep["validation_error"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
