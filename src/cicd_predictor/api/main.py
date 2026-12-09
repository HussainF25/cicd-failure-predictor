"""FastAPI service for the CI/CD failure predictor.

    uvicorn cicd_predictor.api.main:app --port 8000
Docs at /docs. Prometheus metrics at /metrics.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from cicd_predictor.config import PREDICTION_LOG, PRODUCTION_DIR
from cicd_predictor.data.file_types import count_categories
from cicd_predictor.explain import explain, global_importance, typical_row
from cicd_predictor.features import FEATURES, HistoryStore, commit_features
from cicd_predictor.model import ModelBundle, evaluate
from cicd_predictor.monitoring.store import PredictionStore

PRED_COUNT = Counter("predictions_total", "Predictions served", ["risk_level"])
PRED_LATENCY = Histogram("prediction_latency_seconds", "Prediction latency",
                         buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1))
PRED_PROB = Histogram("prediction_failure_probability", "Predicted failure probability",
                      buckets=tuple(np.linspace(0.1, 1.0, 10)))
ERRORS = Counter("prediction_errors_total", "Errors", ["endpoint"])
FEEDBACK = Counter("feedback_total", "Ground-truth outcomes received", ["correct"])
MODEL_INFO = Gauge("model_version_info", "Loaded model version", ["version", "name"])


class RunRequest(BaseModel):
    repo: str = Field(examples=["org/project-01"])
    workflow: str = "ci"
    event: str = Field("push", examples=["push", "pull_request"])
    branch: str | None = "main"
    is_default_branch: bool = True
    actor: str = Field("unknown", examples=["dev001"])
    created_at: datetime | None = None
    run_attempt: int = Field(1, ge=1)
    commit_message: str = ""
    run_id: str | None = None
    changed_files: list[str] | None = Field(None, description="If given, file counts are derived from paths")
    files_changed: int = Field(1, ge=0)
    additions: int = Field(0, ge=0)
    deletions: int = Field(0, ge=0)
    n_src_files: int = Field(0, ge=0)
    n_test_files: int = Field(0, ge=0)
    n_docs_files: int = Field(0, ge=0)
    n_ci_files: int = Field(0, ge=0)
    n_dep_files: int = Field(0, ge=0)


class Feedback(BaseModel):
    prediction_id: int | None = None
    run_id: str | None = None
    failed: bool
    cause: str | None = None


class State:
    bundle: ModelBundle | None = None
    history: HistoryStore = HistoryStore()
    store: PredictionStore | None = None
    baseline: dict | None = None    # a typical training run, used to explain predictions
    background: pd.DataFrame | None = None   # small sample of training runs, for SHAP
    importance: dict = {}           # model version -> global SHAP importance (computed once)
    model_dir: Path = PRODUCTION_DIR


state = State()


def load_model(model_dir: Path | None = None):
    model_dir = Path(model_dir or os.environ.get("MODEL_DIR", PRODUCTION_DIR))
    state.model_dir = model_dir
    state.bundle = ModelBundle.load(model_dir)
    hist = model_dir / "history.joblib"
    state.history = joblib.load(hist).normalize_keys() if hist.exists() else HistoryStore()
    ref = model_dir / "reference.parquet"
    if ref.exists():
        reference = pd.read_parquet(ref)
        state.baseline = typical_row(reference)
        state.background = reference.sample(min(500, len(reference)), random_state=0).reset_index(drop=True)
    else:
        state.baseline, state.background = None, None
    MODEL_INFO.clear()
    MODEL_INFO.labels(version=str(state.bundle.metadata.get("registry_version")),
                      name=state.bundle.metadata.get("model_name", "?")).set(1)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.store = PredictionStore(Path(os.environ.get("PREDICTION_DB", PREDICTION_LOG)))
    try:
        load_model()
    except FileNotFoundError:
        state.bundle = None   # /health reports not ready until a model is trained
    yield


app = FastAPI(title="AI CI/CD Failure Predictor", version="1.0.0", lifespan=lifespan,
              description="Predicts whether a CI/CD pipeline run will fail, and the likely cause.")


@app.exception_handler(Exception)
async def on_error(request: Request, exc: Exception):
    ERRORS.labels(endpoint=request.url.path).inc()
    if state.store:
        state.store.log_error(datetime.now(timezone.utc).isoformat(), request.url.path, repr(exc))
    return JSONResponse(status_code=500, content={"detail": "internal error"})


def to_frame(reqs: list[RunRequest]) -> pd.DataFrame:
    rows = []
    for r in reqs:
        d = r.model_dump()
        d["created_at"] = (r.created_at or datetime.now(timezone.utc)).isoformat()
        d["is_default_branch"] = int(r.is_default_branch)
        if r.changed_files is not None:
            d.update(count_categories(r.changed_files))
            d["files_changed"] = len(r.changed_files)
        d["files_changed"] = max(d["files_changed"], d["n_src_files"] + d["n_test_files"] + d["n_docs_files"]
                                 + d["n_ci_files"] + d["n_dep_files"])
        rows.append(d)
    raw = pd.DataFrame(rows)
    feats = commit_features(raw)
    hist = pd.DataFrame([state.history.features(r.repo, r.workflow, r.actor, row["created_at"])
                         for r, row in zip(reqs, rows, strict=False)], index=feats.index)
    return pd.concat([feats, hist], axis=1)[FEATURES]


def _predict(reqs: list[RunRequest], with_reasons: bool = False) -> list[dict]:
    if state.bundle is None:
        raise HTTPException(503, "no model loaded")
    t0 = time.perf_counter()
    X = to_frame(reqs)
    preds = state.bundle.predict(X)
    latency = (time.perf_counter() - t0) * 1000 / len(reqs)
    if with_reasons:
        reasons, method, base_p = explain(state.bundle, X, state.baseline, background=state.background)
        for p, r in zip(preds, reasons, strict=False):
            p["top_factors"] = r
            p["explanation_method"] = method
            if base_p is not None:
                p["baseline_probability"] = round(base_p, 4)
    version = state.bundle.metadata.get("registry_version")
    now = datetime.now(timezone.utc).isoformat()
    for r, p, (_, x) in zip(reqs, preds, X.iterrows(), strict=False):
        PRED_COUNT.labels(risk_level=p["risk_level"]).inc()
        PRED_LATENCY.observe(latency / 1000)
        PRED_PROB.observe(p["failure_probability"])
        ctx = {"repo": r.repo, "workflow": r.workflow, "actor": r.actor,
               "created_at": (r.created_at or datetime.now(timezone.utc)).isoformat()}
        p["prediction_id"] = state.store.log(now, r.run_id, r.repo, version, p["failure_probability"],
                                             p["will_fail"], latency, x.to_dict(), ctx)
        p["model_version"] = version
    return preds


@app.get("/health")
def health():
    return {"status": "ok" if state.bundle else "no_model", "model_loaded": state.bundle is not None}


@app.get("/model")
def model_info():
    if state.bundle is None:
        raise HTTPException(503, "no model loaded")
    return state.bundle.metadata


@app.post("/predict")
def predict(req: RunRequest, explain: bool = True):
    """Failure probability, risk level and (unless explain=false) the top factors behind it in plain language."""
    return _predict([req], with_reasons=explain)[0]


@app.get("/model/importance")
def model_importance():
    """Which inputs the production model relies on most overall (mean absolute SHAP contribution)."""
    if state.bundle is None:
        raise HTTPException(503, "no model loaded")
    version = state.bundle.metadata.get("registry_version")
    if version not in state.importance:
        if state.background is None:
            raise HTTPException(404, "no reference data stored with this model")
        imp = global_importance(state.bundle, state.background)
        if imp is None:
            raise HTTPException(404, "SHAP is not available for this model type")
        state.importance = {version: imp}
    return {"model_version": version, "method": "mean |SHAP value| on training runs",
            "features": state.importance[version]}


@app.post("/predict/batch")
def predict_batch(reqs: list[RunRequest]):
    if not reqs or len(reqs) > 1000:
        raise HTTPException(422, "batch size must be 1..1000")
    return _predict(reqs)


@app.post("/feedback")
def feedback(fb: Feedback):
    if fb.prediction_id is None and fb.run_id is None:
        raise HTTPException(422, "prediction_id or run_id required")
    n = state.store.feedback(fb.prediction_id, fb.run_id, fb.failed, fb.cause)
    if n == 0:
        raise HTTPException(404, "prediction not found")
    for pred, ctx in state.store.predicted_for(fb.prediction_id, fb.run_id):
        FEEDBACK.labels(correct=str(pred == int(fb.failed)).lower()).inc()
        # the finished run becomes history for the next prediction (same as the offline pipeline)
        if ctx.get("repo"):
            state.history.update(ctx["repo"], ctx["workflow"], ctx["actor"], ctx["created_at"], fb.failed)
    return {"updated": n}


@app.get("/monitoring/summary")
def monitoring_summary():
    df = state.store.frame()
    errs = state.store.errors()
    out = {"n_predictions": len(df), "n_errors": len(errs)}
    if len(df):
        out |= {"latency_p50_ms": float(df.latency_ms.quantile(0.5)), "latency_p95_ms": float(df.latency_ms.quantile(0.95)),
                "mean_failure_probability": float(df.probability.mean()),
                "predicted_failure_rate": float(df.predicted.mean()),
                "error_rate": len(errs) / (len(df) + len(errs))}
        lab = df.dropna(subset=["actual"])
        out["n_labeled"] = len(lab)
        if len(lab) >= 20 and lab.actual.nunique() == 2:
            thr = state.bundle.threshold if state.bundle else 0.5
            out["live_metrics"] = evaluate(lab.actual.astype(int), lab.probability.values, thr)
    return out


@app.get("/monitoring/recent")
def monitoring_recent(limit: int = 2000):
    """Recent prediction log rows (no raw features), so a remote dashboard can draw charts."""
    df = state.store.frame(min(int(limit), 5000))
    cols = ["id", "ts", "repo", "model_version", "probability", "predicted", "latency_ms", "actual"]
    df = df[[c for c in cols if c in df.columns]]
    return JSONResponse(content=df.astype(object).where(df.notna(), None).to_dict(orient="records"))


@app.get("/monitoring/drift")
def monitoring_drift(limit: int = 3000):
    """PSI drift of recent live traffic against the production model's training reference."""
    from cicd_predictor.monitoring.drift import drift_report

    ref_p = Path(state.model_dir) / "reference.parquet"
    df = state.store.frame(min(int(limit), 5000))
    if state.bundle is None or not ref_p.exists():
        raise HTTPException(503, "no model or reference data loaded")
    if len(df) < 100:
        return {"n_current": len(df), "message": "need at least 100 logged predictions"}
    cur = pd.DataFrame([json.loads(f) for f in df["features"]])
    rep = drift_report(pd.read_parquet(ref_p), cur, features=state.bundle.metadata.get("features"))
    rep["n_current"] = len(df)
    return JSONResponse(content=json.loads(json.dumps(rep, default=float)))


@app.post("/admin/reload")
def reload_model():
    load_model(state.model_dir)
    return {"reloaded": True, "model": state.bundle.metadata.get("model_name"),
            "version": state.bundle.metadata.get("registry_version")}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
