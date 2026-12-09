"""Test fixtures: an isolated project root with a small simulated dataset and a trained model.
CICD_ROOT must be set before cicd_predictor.config is imported."""
import os
import shutil
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TMP_ROOT = Path(tempfile.mkdtemp(prefix="cicd-test-"))
for d in ["data/raw", "data/processed", "data/incoming", "models", "reports"]:
    (TMP_ROOT / d).mkdir(parents=True, exist_ok=True)
shutil.copy(REPO / "params.yaml", TMP_ROOT / "params.yaml")
os.environ["CICD_ROOT"] = str(TMP_ROOT)
os.environ["PREDICTION_DB"] = str(TMP_ROOT / "predictions.db")

import pandas as pd
import pytest


@pytest.fixture(scope="session")
def root():
    return TMP_ROOT


@pytest.fixture(scope="session")
def raw():
    from cicd_predictor.data.synthetic import generate
    df = generate(n_runs=4000, seed=1)
    df.to_csv(TMP_ROOT / "data/raw/runs.csv", index=False)
    return df


@pytest.fixture(scope="session")
def features(raw):
    from cicd_predictor.features import build_features
    f = build_features(raw)
    f.to_parquet(TMP_ROOT / "data/processed/features.parquet", index=False)
    return f


@pytest.fixture(scope="session")
def trained(features):
    from cicd_predictor.config import PRODUCTION_DIR
    from cicd_predictor.model import ModelBundle
    from cicd_predictor.train import train
    meta = train(model_names=["logistic_regression", "lightgbm"], run_tag="pytest")
    return {"meta": meta, "bundle": ModelBundle.load(PRODUCTION_DIR)}


@pytest.fixture
def sample_run():
    return {"repo": "org/project-01", "workflow": "ci", "event": "push", "actor": "dev001",
            "created_at": "2025-08-01T12:00:00Z", "commit_message": "add feature", "files_changed": 4,
            "additions": 120, "deletions": 30, "n_src_files": 3, "n_test_files": 1}


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(TMP_ROOT, ignore_errors=True)


__all__ = ["pd"]
