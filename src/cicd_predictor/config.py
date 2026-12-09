"""Central config: paths and params loaded from params.yaml."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

ROOT = Path(os.environ.get("CICD_ROOT", Path(__file__).resolve().parents[2]))
PARAMS_FILE = ROOT / "params.yaml"
MODELS_DIR = ROOT / "models"
PRODUCTION_DIR = MODELS_DIR / "production"
CANDIDATE_DIR = MODELS_DIR / "candidate"
REPORTS_DIR = ROOT / "reports"
PREDICTION_LOG = ROOT / "data" / "monitoring" / "predictions.db"


@lru_cache
def params() -> dict:
    with open(PARAMS_FILE) as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    return ROOT / params()["data"][key]
