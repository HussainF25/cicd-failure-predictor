"""API tests: contract, validation errors, feedback loop endpoints, metrics."""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(trained):
    from cicd_predictor.api.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    info = client.get("/model").json()
    assert {"model_name", "threshold", "metrics", "data_version"} <= set(info)


def test_predict(client, sample_run):
    r = client.post("/predict", json=sample_run)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["failure_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}
    assert "prediction_id" in body


def test_predict_from_changed_files(client, sample_run):
    req = dict(sample_run, changed_files=["src/a.py", ".github/workflows/ci.yml", "requirements.txt"])
    assert client.post("/predict", json=req).status_code == 200


def test_predict_batch(client, sample_run):
    r = client.post("/predict/batch", json=[sample_run, dict(sample_run, additions=5000)])
    assert r.status_code == 200 and len(r.json()) == 2


@pytest.mark.parametrize("patch", [{"additions": -1}, {"run_attempt": 0}, {"repo": None}])
def test_invalid_input_rejected(client, sample_run, patch):
    assert client.post("/predict", json=dict(sample_run, **patch)).status_code == 422


def test_empty_batch_rejected(client):
    assert client.post("/predict/batch", json=[]).status_code == 422


def test_feedback_and_monitoring(client, sample_run):
    pid = client.post("/predict", json=sample_run).json()["prediction_id"]
    assert client.post("/feedback", json={"prediction_id": pid, "failed": True}).json() == {"updated": 1}
    assert client.post("/feedback", json={"prediction_id": 10**9, "failed": True}).status_code == 404
    s = client.get("/monitoring/summary").json()
    assert s["n_predictions"] >= 1 and s["n_labeled"] >= 1 and "latency_p95_ms" in s


def test_prometheus_metrics(client, sample_run):
    client.post("/predict", json=sample_run)
    text = client.get("/metrics").text
    assert "predictions_total" in text and "prediction_latency_seconds" in text


def test_feedback_updates_history(client, sample_run):
    """A failed run reported via /feedback must raise the risk inputs of the next run (no training/serving skew)."""
    from cicd_predictor.api.main import state
    run = dict(sample_run, repo="org/feedback-test", workflow="wf-x", actor="someone-new")
    pid = client.post("/predict", json=run).json()["prediction_id"]
    before = state.history.features("org/feedback-test", "wf-x", "someone-new", "2025-08-01T13:00:00Z")
    client.post("/feedback", json={"prediction_id": pid, "failed": True})
    after = state.history.features("org/feedback-test", "wf-x", "someone-new", "2025-08-01T13:00:00Z")
    assert before["wf_prev_failed"] == 0 and after["wf_prev_failed"] == 1
    assert after["author_prior_runs"] == before["author_prior_runs"] + 1


def test_monitoring_recent_and_drift(client, sample_run):
    client.post("/predict/batch", json=[dict(sample_run, additions=i) for i in range(120)])
    rows = client.get("/monitoring/recent?limit=50").json()
    assert len(rows) == 50 and {"probability", "latency_ms", "actual"} <= set(rows[0])
    drift = client.get("/monitoring/drift").json()
    assert drift["n_current"] >= 100 and "features" in drift and "dataset_drift" in drift

def test_predict_explains_itself(client, sample_run):
    """Every single prediction comes with readable reasons; impacts are probability changes."""
    body = client.post("/predict", json=sample_run).json()
    factors = body["top_factors"]
    assert 1 <= len(factors) <= 5
    for f in factors:
        assert {"factor", "title", "detail", "impact", "effect"} <= set(f)
        assert -1 <= f["impact"] <= 1 and f["detail"]
    impacts = [abs(f["impact"]) for f in factors]
    assert impacts == sorted(impacts, reverse=True)
    assert "top_factors" not in client.post("/predict?explain=false", json=sample_run).json()


def test_history_keys_match_between_csv_and_api():
    """Workflow ids are ints when read from CSV and strings in API requests: both must hit the same history."""
    from cicd_predictor.features import HistoryStore
    h = HistoryStore()
    h.update("org/r", 12345, "dev", "2025-01-01T00:00:00Z", True)
    assert h.features("org/r", "12345", "dev", "2025-01-02T00:00:00Z")["wf_prev_failed"] == 1
    old = HistoryStore(wf={("org/r", 7): [1.0]}, wf_streak={("org/r", 7): 1})
    assert old.normalize_keys().features("org/r", "7", "x", "2025-01-01T00:00:00Z")["wf_fail_streak"] == 1


def test_predict_uses_shap_and_adds_up(client, sample_run, trained):
    """With SHAP, starting point + all contributions = the predicted probability."""
    import pandas as pd

    from cicd_predictor.api.main import RunRequest, state, to_frame
    from cicd_predictor.explain import shap_contributions
    body = client.post("/predict", json=sample_run).json()
    assert body["explanation_method"] == "shap"
    X = to_frame([RunRequest(**sample_run)])
    contrib, base = shap_contributions(state.bundle, X, background=state.background)
    p = state.bundle.predict_proba(X)[0]
    assert abs(base + contrib.iloc[0].sum() - p) < 0.02
    assert isinstance(contrib, pd.DataFrame)


def test_model_importance(client):
    body = client.get("/model/importance").json()
    feats = body["features"]
    assert feats and abs(sum(f["share"] for f in feats) - 1) < 0.01
    assert all(f["label"] for f in feats)


def test_explanations_work_without_shap(client, sample_run, monkeypatch):
    """SHAP_ENABLED=0 (small hosts) falls back to the what-if method with the same response shape."""
    from cicd_predictor.api.main import state
    monkeypatch.setenv("SHAP_ENABLED", "0")
    body = client.post("/predict", json=sample_run).json()
    assert body["explanation_method"] == "what-if" and body["top_factors"]
    state.importance = {}
    imp = client.get("/model/importance").json()
    assert "what-if" in imp["method"] and abs(sum(f["share"] for f in imp["features"]) - 1) < 0.01
    state.importance = {}
