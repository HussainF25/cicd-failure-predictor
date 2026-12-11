"""External (fresh data) evaluation script: runs end to end and does not leak outcomes."""
import importlib.util

import pandas as pd

from cicd_predictor.data.synthetic import generate
from cicd_predictor.features import HistoryStore

spec = importlib.util.spec_from_file_location("external_eval", __import__("pathlib").Path(__file__).parents[1]
                                              / "scripts" / "external_eval.py")
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)


def _fresh():
    df = generate(n_runs=1500, seed=7, start="2026-11-01")
    df["workflow_name"], df["html_url"] = df["workflow"], ""
    return df


def test_evaluate_runs_groups_and_warmup(trained, raw):
    seed = HistoryStore.from_raw(raw)
    fresh = _fresh()
    seen = set(fresh["repo"].unique()[:3])
    res = ext.evaluate_runs(fresh, trained["bundle"], seed, warmup=0.2, seen=seen)
    scored = res.pop("_scored")
    assert res["n_collected"] == len(fresh)
    assert res["overall"]["n_runs"] == len(fresh) - res["n_warmup"] == len(scored)
    assert set(res["by_group"]) == {"seen", "unseen"}
    assert 0 <= res["overall"]["roc_auc"] <= 1
    assert len(ext.sample_rows(scored, n=50)) == 50
    # seeding must not mutate the caller's history store
    assert seed.wf == HistoryStore.from_raw(raw).wf


def test_last_run_outcome_does_not_change_its_score(trained):
    fresh = _fresh()
    last = pd.to_datetime(fresh["created_at"]).idxmax()
    flipped = fresh.copy()
    flipped.loc[last, "conclusion"] = "success" if fresh.loc[last, "conclusion"] == "failure" else "failure"
    a = ext.evaluate_runs(fresh, trained["bundle"], warmup=0.0)["_scored"]
    b = ext.evaluate_runs(flipped, trained["bundle"], warmup=0.0)["_scored"]
    rid = fresh.loc[last, "run_id"]
    assert a.loc[a.run_id == rid, "proba"].item() == b.loc[b.run_id == rid, "proba"].item()


def test_seed_history_newer_than_fresh_runs_is_rejected(raw):
    import pytest
    seed = HistoryStore.from_raw(raw)
    fresh = _fresh()
    ext.check_seed(seed, fresh, "seed")          # seed ends before the fresh runs: fine
    late = fresh.copy()
    late["created_at"] = "2020-01-01T00:00:00Z"   # fresh runs now start before the seed ends
    with pytest.raises(SystemExit):
        ext.check_seed(seed, late, "seed")
