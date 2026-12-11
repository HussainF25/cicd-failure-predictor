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
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from cicd_predictor import causes
from cicd_predictor.api import insight
from cicd_predictor.api.pipeline_routes import router as pipeline_router
from cicd_predictor.config import PREDICTION_LOG, PRODUCTION_DIR
from cicd_predictor.data.file_types import count_categories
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
    sensitivity: Literal["strict", "balanced", "sensitive"] = Field(
        "balanced", description="strict = fewer false alarms, sensitive = catch more failures")


class Feedback(BaseModel):
    prediction_id: int | None = None
    run_id: str | None = None
    failed: bool
    cause: str | None = None


class State:
    bundle: ModelBundle | None = None
    history: HistoryStore = HistoryStore()
    store: PredictionStore | None = None
    model_dir: Path = PRODUCTION_DIR
    baseline: dict | None = None      # "typical run" for the what-if reasons
    cause_profiles: dict | None = None  # share of each failure cause in each pipeline's past failures


state = State()


def _wf(w):
    """Workflow ids are integers in the training data but arrive as text over HTTP ("2970" -> 2970),
    otherwise the history lookup misses and the model silently gets default history."""
    s = str(w).strip()
    return int(s) if s.isdigit() else s


CAUSE_PROFILES = Path(__file__).with_name("cause_profiles.json")


def load_cause_profiles(path: Path | None = None):
    p = Path(path or os.environ.get("CAUSE_PROFILES", CAUSE_PROFILES))
    state.cause_profiles = json.loads(p.read_text()) if p.exists() else None


def load_model(model_dir: Path | None = None):
    model_dir = Path(model_dir or os.environ.get("MODEL_DIR", PRODUCTION_DIR))
    state.model_dir = model_dir
    state.bundle = ModelBundle.load(model_dir)
    hist = model_dir / "history.joblib"
    state.history = joblib.load(hist) if hist.exists() else HistoryStore()
    ref = model_dir / "reference.parquet"
    state.baseline = insight.baseline_from_reference(pd.read_parquet(ref)) if ref.exists() else None
    MODEL_INFO.clear()
    MODEL_INFO.labels(version=str(state.bundle.metadata.get("registry_version")),
                      name=state.bundle.metadata.get("model_name", "?")).set(1)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.store = PredictionStore(Path(os.environ.get("PREDICTION_DB", PREDICTION_LOG)))
    load_cause_profiles()
    try:
        load_model()
    except FileNotFoundError:
        state.bundle = None   # /health reports not ready until a model is trained
    yield


app = FastAPI(title="AI CI/CD Failure Predictor", version="1.0.0", lifespan=lifespan,
              description="Predicts whether a CI/CD pipeline run will fail, and the likely cause.")
app.include_router(pipeline_router)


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
    hist = pd.DataFrame([state.history.features(r.repo, _wf(r.workflow), r.actor, row["created_at"])
                         for r, row in zip(reqs, rows, strict=False)], index=feats.index)
    return pd.concat([feats, hist], axis=1)[FEATURES]


def _predict(reqs: list[RunRequest]) -> list[dict]:
    if state.bundle is None:
        raise HTTPException(503, "no model loaded")
    t0 = time.perf_counter()
    X = to_frame(reqs)
    preds = state.bundle.predict(X)
    latency = (time.perf_counter() - t0) * 1000 / len(reqs)
    version = state.bundle.metadata.get("registry_version")
    now = datetime.now(timezone.utc).isoformat()
    contribs = (insight.contributions(state.bundle.predict_proba, X, state.baseline,
                                      state.bundle.metadata.get("features"))
                if state.baseline else [{}] * len(reqs))
    for r, p, (_, x), contrib in zip(reqs, preds, X.iterrows(), contribs, strict=False):
        PRED_COUNT.labels(risk_level=p["risk_level"]).inc()
        PRED_LATENCY.observe(latency / 1000)
        PRED_PROB.observe(p["failure_probability"])
        ctx = {"repo": r.repo, "workflow": _wf(r.workflow), "actor": r.actor,
               "created_at": (r.created_at or datetime.now(timezone.utc)).isoformat()}
        p["prediction_id"] = state.store.log(now, r.run_id, r.repo, version, p["failure_probability"],
                                             p["will_fail"], latency, x.to_dict(), ctx)
        p["model_version"] = version
        prob = p["failure_probability"]
        thr = insight.threshold_for(state.bundle.threshold, r.sensitivity)
        p["alert"] = bool(prob >= thr)
        p["threshold_used"] = thr
        p["sensitivity"] = r.sensitivity
        p.update(insight.explain(x.to_dict(), state.history.wf.get((r.repo, _wf(r.workflow))), prob,
                                 p["alert"], p.get("risk_level", ""), contrib, thr, r.sensitivity))
        p["cost_estimate"] = insight.estimate(prob)
        p["likely_cause"] = causes.likely_cause(state.cause_profiles, r.repo, _wf(r.workflow))
    return preds


@app.get("/health")
def health():
    return {"status": "ok" if state.bundle else "no_model", "model_loaded": state.bundle is not None}


@app.get("/model")
def model_info():
    if state.bundle is None:
        raise HTTPException(503, "no model loaded")
    return state.bundle.metadata


@app.get("/catalog")
def catalog():
    """Repositories and workflows the model has run history for (what the dashboard dropdowns offer)."""
    names_p = Path(__file__).with_name("workflow_names.json")   # names looked up on GitHub
    names = json.loads(names_p.read_text()) if names_p.exists() else {}
    repos: dict[str, list] = {}
    for (repo, wf), hist in state.history.wf.items():
        repos.setdefault(repo, []).append({
            "id": str(wf), "name": names.get(repo, {}).get(str(wf)),
            "recent_runs": len(hist), "recent_failures": int(sum(hist)),
            "fail_streak": int(state.history.wf_streak.get((repo, wf), 0))})
    for wfs in repos.values():
        wfs.sort(key=lambda w: (w["name"] is None, -w["recent_runs"], w["id"]))
    return {"repos": dict(sorted(repos.items()))}


@app.get("/causes")
def cause_profile(repo: str, workflow: str = "ci"):
    """If this pipeline fails, what usually breaks: share of each cause among its past failures
    (classified from GitHub job names and error annotations, see cicd_predictor.causes)."""
    lc = causes.likely_cause(state.cause_profiles, repo, _wf(workflow))
    if lc is None:
        raise HTTPException(404, "no cause profile available")
    return lc


@app.post("/predict")
def predict(req: RunRequest):
    return _predict([req])[0]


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
    with state.store._conn() as c:
        total = c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    out = {"n_predictions": int(total), "n_errors": len(errs), "window": len(df)}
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


@app.get("/monitoring/savings")
def monitoring_savings():
    """Potential runner time and cost saved by caught failures (assumption-based estimate)."""
    return insight.savings_summary(state.store.frame())


@app.post("/admin/reload")
def reload_model():
    load_model(state.model_dir)
    return {"reloaded": True, "model": state.bundle.metadata.get("model_name"),
            "version": state.bundle.metadata.get("registry_version")}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/feedback/batch")
def feedback_batch(items: list[Feedback]):
    """Several finished-run outcomes at once (same as calling /feedback for each)."""
    if not items or len(items) > 1000:
        raise HTTPException(422, "batch size must be 1..1000")
    n = 0
    for fb in items:
        try:
            n += feedback(fb)["updated"]
        except HTTPException:
            pass
    return {"updated": n}


_STARTED = time.time()


@app.get("/monitoring/infra")
def monitoring_infra():
    """Infrastructure view of this API process: memory, CPU time, uptime."""
    import resource
    rss_mb = None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss_mb = int(line.split()[1]) / 1024
    except OSError:
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return {"memory_rss_mb": round(rss_mb or 0, 1), "cpu_seconds": round(ru.ru_utime + ru.ru_stime, 1),
            "uptime_minutes": round((time.time() - _STARTED) / 60, 1), "cpu_count": os.cpu_count(),
            "model_version": state.bundle.metadata.get("registry_version") if state.bundle else None}
