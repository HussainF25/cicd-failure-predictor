"""Train and compare models, track everything in MLflow, save the best as a candidate.

    python -m cicd_predictor.train                       # uses params.yaml
    python -m cicd_predictor.train --data data/processed/features.parquet --promote-if-empty

Split is time-based: oldest 80% train (with the last slice of that used for threshold tuning),
newest 20% test. This mimics production, where we always predict the future.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone

import mlflow
import pandas as pd
from mlflow.models import infer_signature

from cicd_predictor.config import CANDIDATE_DIR, PRODUCTION_DIR, REPORTS_DIR, ROOT, params
from cicd_predictor.features import CATEGORICAL, FEATURES, NUMERIC, TARGET
from cicd_predictor.model import ModelBundle, best_threshold, evaluate, make_cause_model, make_model


def time_split(df: pd.DataFrame, test_fraction: float):
    df = df.sort_values("created_at").reset_index(drop=True)
    cut = int(len(df) * (1 - test_fraction))
    train, test = df.iloc[:cut], df.iloc[cut:]
    vcut = int(len(train) * 0.85)
    return train.iloc[:vcut], train.iloc[vcut:], test


def file_hash(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def setup_mlflow():
    cfg = params()["mlflow"]
    uri = cfg["tracking_uri"]
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        uri = f"sqlite:///{ROOT / uri.removeprefix('sqlite:///')}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg["experiment"])
    return cfg


def train(data_path=None, model_names=None, promote_if_empty=True, run_tag="manual") -> dict:
    p = params()
    data_path = data_path or ROOT / p["data"]["processed_path"]
    df = pd.read_parquet(data_path)
    tr, va, te = time_split(df, p["split"]["test_fraction"])
    pos_weight = float((tr[TARGET] == 0).sum() / max((tr[TARGET] == 1).sum(), 1))
    data_version = file_hash(data_path)
    cfg = setup_mlflow()
    model_names = model_names or p["train"]["models"]
    primary = p["train"]["primary_metric"]

    # features that never vary in the training data carry no information (e.g. file-type counts in the
    # Mendeley data, which has no file paths); they are excluded from this model and its drift checks
    trva_all = pd.concat([tr, va])
    active_num = [f for f in NUMERIC if trva_all[f].nunique() > 1]
    dropped = [f for f in NUMERIC if f not in active_num]
    active = active_num + CATEGORICAL

    results = []
    with mlflow.start_run(run_name=f"compare-{run_tag}") as parent:
        mlflow.set_tags({"data_version": data_version, "trigger": run_tag})
        mlflow.log_params({"n_train": len(tr), "n_val": len(va), "n_test": len(te),
                           "train_start": tr.created_at.min(), "test_end": te.created_at.max(),
                           "n_features": len(active), "dropped_constant_features": ",".join(dropped) or "none",
                           "selection": f"validation {primary}"})
        for name in model_names:
            with mlflow.start_run(run_name=name, nested=True) as run:
                m = make_model(name, pos_weight=pos_weight, seed=p["data"]["seed"], numeric=active_num)
                m.fit(tr[FEATURES], tr[TARGET])
                p_val = m.predict_proba(va[FEATURES])[:, 1]
                thr = best_threshold(va[TARGET], p_val)
                val_metrics = evaluate(va[TARGET], p_val, thr)
                # refit on train+val for the final model, keep the tuned threshold
                m.fit(trva_all[FEATURES], trva_all[TARGET])
                if hasattr(m, "named_steps") and "n_jobs" in m.named_steps["clf"].get_params():
                    m.set_params(clf__n_jobs=1)   # parallel prediction only adds overhead for single requests
                metrics = evaluate(te[TARGET], m.predict_proba(te[FEATURES])[:, 1], thr)
                bundle = ModelBundle(m, thr)
                metrics["latency_p95_ms"] = bundle.latency_p95_ms(te)
                hp = {}
                if hasattr(m, "named_steps"):
                    hp = {k: v for k, v in m.named_steps["clf"].get_params().items()
                          if isinstance(v, (int, float, str)) and k in ("n_estimators", "max_depth", "learning_rate",
                                                                        "num_leaves", "C", "min_samples_leaf")}
                mlflow.log_params({"model": name, "threshold": thr, **hp})
                mlflow.log_metrics(metrics | {f"val_{k}": v for k, v in val_metrics.items()})
                mlflow.set_tag("data_version", data_version)
                results.append({"model": name, "run_id": run.info.run_id, "threshold": thr,
                                f"val_{primary}": val_metrics[primary], **metrics, "_pipeline": m})
                print(f"{name:26s} val_{primary}={val_metrics[primary]:.3f} | test pr_auc={metrics['pr_auc']:.3f} "
                      f"roc_auc={metrics['roc_auc']:.3f} f1={metrics['f1']:.3f} p95={metrics['latency_p95_ms']:.1f}ms")

        # model selection on the VALIDATION slice only (among models within the latency budget);
        # the test set is reported once, never used to choose
        budget = p["gate"]["max_p95_latency_ms"]
        eligible = [r for r in results if r["latency_p95_ms"] <= budget] or results
        best = max(eligible, key=lambda r: r[f"val_{primary}"])
        # cause model: trained only on failed runs, only when causes are labelled (GitHub collector data)
        failed_tr = pd.concat([tr, va]).query(f"{TARGET} == 1")
        failed_te = te.query(f"{TARGET} == 1")
        labelled = failed_tr[failed_tr["failure_cause"] != "unknown"]
        cause_model, cause_metrics = None, {}
        if labelled["failure_cause"].nunique() >= 2 and len(labelled) >= 50:
            from sklearn.metrics import accuracy_score, f1_score
            cause_model = make_cause_model(numeric=active_num).fit(labelled[FEATURES], labelled["failure_cause"])
            te_l = failed_te[failed_te["failure_cause"] != "unknown"]
            if len(te_l):
                cpred = cause_model.predict(te_l[FEATURES])
                cause_metrics = {"cause_macro_f1": float(f1_score(te_l["failure_cause"], cpred, average="macro")),
                                 "cause_accuracy": float(accuracy_score(te_l["failure_cause"], cpred))}
        mlflow.log_metrics({f"best_{k}": v for k, v in best.items() if isinstance(v, float)} | cause_metrics)
        mlflow.set_tag("best_model", best["model"])

        metadata = {
            "model_name": best["model"], "mlflow_run_id": best["run_id"], "parent_run_id": parent.info.run_id,
            "trained_at": datetime.now(timezone.utc).isoformat(), "data_version": data_version,
            "threshold": best["threshold"], "metrics": {k: v for k, v in best.items() if isinstance(v, float)},
            "cause_metrics": cause_metrics, "features": active, "dropped_features": dropped,
            "selected_on": f"validation {primary}", "n_train": len(tr) + len(va),
            "trigger": run_tag, "test_window": [te.created_at.min(), te.created_at.max()],
        }
        bundle = ModelBundle(best["_pipeline"], best["threshold"], cause_model, metadata)

        # register in MLflow model registry
        with mlflow.start_run(run_id=best["run_id"], nested=True):
            sample = te[FEATURES].head(5)
            info = mlflow.sklearn.log_model(best["_pipeline"], name="model",
                                            signature=infer_signature(sample, best["_pipeline"].predict_proba(sample)),
                                            registered_model_name=cfg["registered_model"],
                                            serialization_format="cloudpickle")
        version = info.registered_model_version
        bundle.metadata["registry_version"] = version
        client = mlflow.MlflowClient()
        client.set_registered_model_alias(cfg["registered_model"], "challenger", version)

    if CANDIDATE_DIR.exists():
        shutil.rmtree(CANDIDATE_DIR)
    bundle.save(CANDIDATE_DIR)
    # reference data for drift monitoring = training feature distribution
    trva_all[FEATURES + [TARGET]].to_parquet(CANDIDATE_DIR / "reference.parquet", index=False)
    # online history state for the API, built from the raw runs the model was trained on
    raw_path = ROOT / p["data"]["raw_path"]
    if raw_path.exists():
        import joblib

        from cicd_predictor.features import HistoryStore
        joblib.dump(HistoryStore.from_raw(pd.read_csv(raw_path)), CANDIDATE_DIR / "history.joblib")

    REPORTS_DIR.mkdir(exist_ok=True)
    table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    table.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    (REPORTS_DIR / "train_metrics.json").write_text(json.dumps(
        {"best": best["model"], **metadata["metrics"], **cause_metrics}, indent=2))
    print(f"selected on validation {primary}: {best['model']} (registry v{version}); saved candidate to {CANDIDATE_DIR}")

    if promote_if_empty and not (PRODUCTION_DIR / "bundle.joblib").exists():
        from cicd_predictor.pipeline.promote import promote
        promote(force=True, reason="first model")
    return metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--no-promote", action="store_true")
    ap.add_argument("--tag", default="manual")
    a = ap.parse_args()
    train(a.data, a.models, promote_if_empty=not a.no_promote, run_tag=a.tag)


if __name__ == "__main__":
    main()
