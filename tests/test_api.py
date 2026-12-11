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


def test_predict_gives_verdict_and_reasons(client, sample_run):
    body = client.post("/predict", json=sample_run).json()
    assert body["verdict"] in {"PASS", "FAIL"} and body["verdict"] == ("FAIL" if body["alert"] else "PASS")
    assert body["description"] and isinstance(body["reasons"], list)
    for r in body["reasons"]:
        assert abs(r["impact"]) >= 0.01 and r["direction"] in {"up", "down"}


def test_catalog_lists_known_workflows(client, sample_run):
    repos = client.get("/catalog").json()["repos"]
    assert repos and all({"id", "recent_runs", "recent_failures"} <= set(w) for wfs in repos.values() for w in wfs)


def test_feedback_batch_and_infra(client, sample_run):
    ids = [p["prediction_id"] for p in client.post("/predict/batch", json=[sample_run, sample_run]).json()]
    r = client.post("/feedback/batch", json=[{"prediction_id": i, "failed": False} for i in ids])
    assert r.json() == {"updated": 2}
    assert client.post("/feedback/batch", json=[]).status_code == 422
    infra = client.get("/monitoring/infra").json()
    assert infra["memory_rss_mb"] > 0 and infra["uptime_minutes"] >= 0
