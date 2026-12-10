"""Failure-cause classifier, cause profiles, validation gate and the API's likely_cause."""
import json

import pandas as pd
import pytest

from cicd_predictor.causes import CATEGORIES, build_profiles, classify_job, classify_run, likely_cause, read_evidence


def job(name, conclusion="failure", annotations=(), steps=()):
    return {"id": 1, "name": name, "conclusion": conclusion, "failed_steps": list(steps),
            "annotations": [{"message": m, "title": ""} for m in annotations]}


@pytest.mark.parametrize("j,cause", [
    (job("Run mariadb tests", annotations=["Process completed with exit code 1.",
                                            "test_x[a]\n\nFailed: Timeout (>20.0s) from pytest-timeout."]), "test"),
    (job("build", annotations=["The job running on runner GitHub Actions 12 has exceeded the maximum "
                               "execution time of 360 minutes."]), "timeout"),
    (job("tests (3.12)", annotations=["The runner has received a shutdown signal."]), "infrastructure"),
    (job("Install", annotations=["ERROR: Could not find a version that satisfies the requirement foo==9"]),
     "dependency"),
    (job("Lint", annotations=["Process completed with exit code 1."]), "lint"),
    (job("Compile", annotations=["error[E0425]: cannot find value `x` in this scope"]), "build"),
    (job("ruff", annotations=["F401 `os` imported but unused"]), "lint"),
    (job("x", conclusion="timed_out"), "timeout"),
    (job("x", conclusion="startup_failure"), "infrastructure"),
    (job("Unit tests (ubuntu)"), "test"),
    (job("Build wheels"), "build"),
    (job("something", steps=["Run pre-commit"]), "lint"),
    (job("zzz"), "other"),
])
def test_classify_job(j, cause):
    assert classify_job(j)[0] == cause


def test_generic_exit_code_message_is_not_evidence():
    cat, src, _ = classify_job(job("Unit tests", annotations=["Process completed with exit code 1."]))
    assert (cat, src) == ("test", "job_name")


def test_real_failure_beats_cancelled_siblings():
    rec = {"run_id": 1, "repo": "a/b", "workflow_id": 7, "created_at": "2026-01-01T00:00:00Z", "jobs_status": 200,
           "jobs": [job("tests (3.11)", conclusion="cancelled"), job("lint", conclusion="failure")]}
    assert classify_run(rec)["cause"] == "lint"


def test_unavailable_run_has_no_cause():
    rec = {"run_id": 2, "repo": "a/b", "workflow_id": 7, "created_at": "2025-01-01T00:00:00Z",
           "jobs_status": 404, "jobs": []}
    out = classify_run(rec)
    assert out["cause"] is None and out["source"] == "unavailable"


def _labels(n_test=6, n_lint=2, repo="a/b", wf="7"):
    return ([{"repo": repo, "workflow_id": wf, "cause": "test", "created_at": "2026-01-01"}] * n_test
            + [{"repo": repo, "workflow_id": wf, "cause": "lint", "created_at": "2026-02-01"}] * n_lint)


def test_profiles_shares_and_lookup():
    prof = build_profiles(_labels() + _labels(1, 1, wf="8"))
    p = prof["pipelines"]["a/b|7"]
    assert p["n"] == 8 and abs(sum(p["share"].values()) - 1) < 1e-6 and set(p["share"]) == set(CATEGORIES)
    lc = likely_cause(prof, "a/b", 7)
    assert lc["cause"] == "test" and lc["share"] == 0.75 and lc["basis"] == "pipeline"
    assert lc["summary"].startswith("Likely cause: test failure, 75%")
    assert [b["share"] for b in lc["breakdown"]] == sorted((b["share"] for b in lc["breakdown"]), reverse=True)


def test_profile_falls_back_to_repo_then_global():
    prof = build_profiles(_labels() + _labels(1, 1, wf="8"))
    assert likely_cause(prof, "a/b", 8)["basis"] == "repository"          # only 2 failures of its own
    assert likely_cause(prof, "c/d", 1)["basis"] == "all_pipelines"
    assert likely_cause(None, "a/b", 7) is None


def test_validation_gate(tmp_path):
    from cicd_predictor.data.validate_causes import validate
    ev = [{"run_id": i, "repo": "a/b", "workflow_id": 7, "created_at": "2026-01-01T00:00:00Z",
           "jobs_status": 200, "jobs": [job("unit tests")]} for i in range(20)]
    labels = pd.DataFrame([classify_run(r) for r in ev])
    prof = build_profiles(labels.to_dict("records"))
    assert validate(ev, labels, prof)["passed"]
    bad = labels.copy()
    bad.loc[0, "cause"] = "aliens"
    rep = validate(ev, bad, prof)
    assert not rep["passed"] and any("labels" in e for e in rep["errors"])


def test_committed_profiles_are_valid():
    """The profiles shipped in the image were built from the collected evidence and pass the gate."""
    from pathlib import Path

    from cicd_predictor.data.validate_causes import validate
    root = Path(__file__).resolve().parents[1]
    prof_p = root / "src/cicd_predictor/api/cause_profiles.json"
    ev_p, lab_p = root / "data/causes/failure_evidence.jsonl.gz", root / "data/causes/run_causes.csv"
    if not prof_p.exists():
        pytest.skip("cause profiles not built yet")
    prof = json.loads(prof_p.read_text())
    labels = pd.read_csv(lab_p, dtype={"workflow_id": str})
    assert validate(read_evidence(ev_p), labels, prof)["passed"]
    assert prof["n_runs"] == int(labels.cause.notna().sum())


def test_api_returns_likely_cause(trained, tmp_path):
    from fastapi.testclient import TestClient

    from cicd_predictor.api import main
    p = tmp_path / "profiles.json"
    p.write_text(json.dumps(build_profiles(_labels(repo="org/project-01", wf="ci"))))
    with TestClient(main.app) as c:
        main.load_cause_profiles(p)
        r = c.post("/predict", json={"repo": "org/project-01", "workflow": "ci", "additions": 10}).json()
        assert r["likely_cause"]["cause"] == "test" and r["likely_cause"]["basis"] == "pipeline"
        assert c.get("/causes", params={"repo": "org/project-01", "workflow": "ci"}).json()["share"] == 0.75
        main.load_cause_profiles(tmp_path / "missing.json")
        assert c.get("/causes", params={"repo": "x/y"}).status_code == 404
        assert c.post("/predict", json={"repo": "x/y"}).json()["likely_cause"] is None
