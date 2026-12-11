"""Workflow health check: rules, verdicts and the API endpoint. Runs without actionlint installed."""
from pathlib import Path

import pytest

from cicd_predictor.pipeline_check import check_workflow

EX = Path(__file__).resolve().parents[1] / "src/cicd_predictor/pipeline_check/examples"


def rules(text):
    return {f["rule"] for f in check_workflow(text, use_actionlint=False)["findings"]}


@pytest.mark.parametrize("name,verdict", [("healthy", "LOOKS HEALTHY"), ("risky", "RISKY"), ("broken", "WILL FAIL")])
def test_examples(name, verdict):
    res = check_workflow((EX / f"{name}.yml").read_text(), use_actionlint=False)
    assert res["verdict"] == verdict
    assert 0 <= res["risk_score"] <= 100


def test_score_orders_examples():
    s = {n: check_workflow((EX / f"{n}.yml").read_text(), use_actionlint=False)["risk_score"]
         for n in ("healthy", "risky", "broken")}
    assert s["healthy"] < s["risky"] <= s["broken"]


@pytest.mark.parametrize("text", ["", "just a string", "jobs: [", "on: push\njobs:\n\ttest: x"])
def test_bad_input_is_a_finding_not_a_crash(text):
    assert check_workflow(text, use_actionlint=False)["verdict"] == "WILL FAIL"


BASE = """on: push
permissions: {contents: read}
jobs:
  t:
    runs-on: %s
    timeout-minutes: 5
    steps:
%s
"""


def wf(steps, runner="ubuntu-24.04"):
    return BASE % (runner, "\n".join("      " + s for s in steps))


def test_on_key_not_parsed_as_boolean():
    assert "no-trigger" not in rules(wf(["- run: echo hi"]))


def test_retired_runner_and_broken_action():
    r = rules(wf(["- uses: actions/upload-artifact@v3"], runner="ubuntu-20.04"))
    assert {"retired-runner", "broken-action"} <= r


def test_python_310_as_number():
    r = check_workflow(wf(["- uses: actions/setup-python@v6", "  with: {python-version: 3.10}"]), use_actionlint=False)
    f = [x for x in r["findings"] if x["rule"] == "version-as-number"]
    assert f and f[0]["severity"] == "error"


def test_missing_checkout_and_setup():
    r = rules(wf(["- run: npm ci && npm test"]))
    assert {"no-checkout", "no-setup"} <= r


def test_typo_in_job_key():
    text = "on: push\njobs:\n  t:\n    runs_on: ubuntu-latest\n    steps:\n      - run: echo hi\n"
    assert {"unknown-key", "no-runner"} <= rules(text)


def test_reusable_workflow_job_needs_no_steps():
    text = "on: push\njobs:\n  call:\n    uses: org/repo/.github/workflows/ci.yml@v1\n"
    r = rules(text)
    assert "no-steps" not in r and "no-runner" not in r


def test_fork_secrets_only_on_pull_request():
    step = ["- run: ./deploy.sh ${{ secrets.TOKEN }}"]
    assert "fork-secrets" not in rules(wf(step))
    assert "fork-secrets" in rules(wf(step).replace("on: push", "on: pull_request"))


def test_api_endpoint():
    from fastapi.testclient import TestClient

    from cicd_predictor.api.main import app
    c = TestClient(app)
    ex = c.get("/pipeline/examples").json()
    assert set(ex) == {"healthy", "risky", "broken"}
    r = c.post("/pipeline/check", json={"yaml": ex["broken"], "use_actionlint": False})
    assert r.status_code == 200 and r.json()["verdict"] == "WILL FAIL"
    assert c.post("/pipeline/check", json={"yaml": "x" * 300_000}).status_code == 413
    assert c.post("/pipeline/check", json={}).status_code == 422


def test_as_of_replays_old_dates():
    text = wf(["- uses: actions/upload-artifact@v3"], runner="ubuntu-20.04")
    assert {"retired-runner", "broken-action"}.isdisjoint(
        {f["rule"] for f in check_workflow(text, as_of="2024-06-01")["findings"]})


def test_no_false_alarms_seen_on_real_workflows():
    # both patterns appear in real, passing workflows (docker/cli, hashicorp/terraform)
    sha = "- uses: actions/cache@1bd1e32a3bdc45362d1e726936510720a7c30a57"
    meta = "- run: echo 'type=semver,pattern={{version}}' ${{ github.sha }}"
    r = rules(wf([sha, meta]))
    assert "broken-action" not in r and "bad-expression" not in r
    assert "bad-expression" in rules(wf(["- run: echo ${{ github.sha"]))
