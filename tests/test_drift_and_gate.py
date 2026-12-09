"""Monitoring + promotion gate tests."""
import json
import shutil

import numpy as np
import pandas as pd

from cicd_predictor.config import CANDIDATE_DIR, PRODUCTION_DIR, REPORTS_DIR
from cicd_predictor.features import FEATURES
from cicd_predictor.monitoring.drift import drift_report, psi_numeric


def test_psi_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=5000))
    assert psi_numeric(a, a.sample(frac=1, random_state=1)) < 0.01


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    assert psi_numeric(pd.Series(rng.normal(size=5000)), pd.Series(rng.normal(2, 1, size=5000))) > 0.25


def test_drift_report_flags_shifted_data(features):
    ref = features[FEATURES].iloc[:2000]
    same = drift_report(ref, features[FEATURES].iloc[2000:])
    shifted = features[FEATURES].iloc[2000:].copy()
    for c in ["additions", "deletions", "files_changed", "log_churn", "author_prior_runs", "author_fail_rate",
              "wf_recent_fail_rate", "hours_since_last_run", "msg_len", "n_src_files"]:
        shifted[c] = shifted[c] * 5 + 3
    drifted = drift_report(ref, shifted)
    assert drifted["n_drifted"] > same["n_drifted"]
    assert drifted["dataset_drift"]


def test_gate_rejects_worse_candidate(trained, features):
    """A deliberately broken candidate (constant predictions) must be rejected."""
    from cicd_predictor.model import ModelBundle
    from cicd_predictor.pipeline.promote import promote
    backup = CANDIDATE_DIR.parent / "candidate_backup"
    shutil.copytree(CANDIDATE_DIR, backup, dirs_exist_ok=True)
    try:
        good = ModelBundle.load(CANDIDATE_DIR)
        from sklearn.dummy import DummyClassifier
        from sklearn.pipeline import Pipeline
        dummy = Pipeline([("clf", DummyClassifier(strategy="prior"))]).fit(features[FEATURES], features["failed"])
        ModelBundle(dummy, 0.5, None, dict(good.metadata, model_name="dummy")).save(CANDIDATE_DIR)
        prod_before = (PRODUCTION_DIR / "metadata.json").read_text()
        d = promote()
        assert d["decision"] == "rejected"
        assert (PRODUCTION_DIR / "metadata.json").read_text() == prod_before, "production must be untouched"
        last = json.loads((REPORTS_DIR / "decisions.jsonl").read_text().strip().splitlines()[-1])
        assert last["decision"] == "rejected"
    finally:
        shutil.rmtree(CANDIDATE_DIR)
        shutil.copytree(backup, CANDIDATE_DIR)
        shutil.rmtree(backup)
