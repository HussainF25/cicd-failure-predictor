"""Model definitions, the deployable model bundle, and evaluation helpers."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from cicd_predictor.features import CATEGORICAL, FEATURES, NUMERIC


def _preprocessor(scale: bool, numeric: list[str] | None = None) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num, list(numeric or NUMERIC)),
        ("cat", OneHotEncoder(handle_unknown="ignore", categories=[["push", "pull_request", "schedule", "other"]]),
         CATEGORICAL),
    ])


class RecentFailRateBaseline(BaseEstimator, ClassifierMixin):
    """Naive baseline, no learning: P(fail) = this workflow's failure rate over its last 10 finished runs.
    Any ML model has to beat this simple rule to justify itself."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.clip(np.asarray(X["wf_recent_fail_rate"], dtype=float), 0, 1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_model(name: str, pos_weight: float = 3.0, seed: int = 42, numeric: list[str] | None = None):
    if name == "baseline_recent_fail_rate":
        return RecentFailRateBaseline()
    if name == "logistic_regression":
        clf, scale = LogisticRegression(max_iter=2000, class_weight="balanced"), True
    elif name == "random_forest":
        clf, scale = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                            n_jobs=-1, random_state=seed), False
    elif name == "xgboost":
        clf, scale = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.9,
                                   colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="aucpr",
                                   random_state=seed, n_jobs=4), False
    elif name == "lightgbm":
        clf, scale = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30,
                                    subsample=0.9, subsample_freq=1, colsample_bytree=0.8,
                                    scale_pos_weight=pos_weight, random_state=seed, verbose=-1), False
    else:
        raise ValueError(f"unknown model {name}")
    return Pipeline([("prep", _preprocessor(scale, numeric)), ("clf", clf)])


def make_cause_model(seed: int = 42, numeric: list[str] | None = None) -> Pipeline:
    return Pipeline([("prep", _preprocessor(False, numeric)),
                     ("clf", LGBMClassifier(n_estimators=200, learning_rate=0.05, class_weight="balanced",
                                            random_state=seed, verbose=-1))])


def best_threshold(y_true, proba) -> float:
    """Threshold maximizing F1 on a validation set."""
    grid = np.linspace(0.1, 0.9, 81)
    scores = [f1_score(y_true, proba >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(y_true, proba, threshold: float) -> dict:
    pred = proba >= threshold
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "base_rate": float(np.mean(y_true)),
    }


@dataclass
class ModelBundle:
    """Everything needed to serve: failure model, threshold, cause model, metadata."""
    model: Pipeline
    threshold: float
    cause_model: Pipeline | None = None
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[FEATURES])[:, 1]

    def predict(self, X: pd.DataFrame) -> list[dict]:
        p = self.predict_proba(X)
        causes = None
        if self.cause_model is not None:
            cp = self.cause_model.predict_proba(X[FEATURES])
            classes = list(self.cause_model.classes_)
            causes = [dict(sorted(zip(classes, map(float, row), strict=False), key=lambda kv: -kv[1])) for row in cp]
        out = []
        for i, prob in enumerate(p):
            risk = "high" if prob >= max(self.threshold, 0.6) else "medium" if prob >= self.threshold * 0.6 else "low"
            item = {"failure_probability": round(float(prob), 4), "will_fail": bool(prob >= self.threshold),
                    "risk_level": risk, "confidence": round(float(max(prob, 1 - prob)), 4)}
            if causes is not None:
                top = list(causes[i].items())[:3]
                item["likely_causes"] = [{"cause": c, "probability": round(v, 4)} for c, v in top]
            out.append(item)
        return out

    def latency_p95_ms(self, X: pd.DataFrame, n: int = 100) -> float:
        rows = X[FEATURES].sample(min(n, len(X)), random_state=0)
        times = []
        for i in range(len(rows)):
            t = time.perf_counter()
            self.predict(rows.iloc[[i]])
            times.append((time.perf_counter() - t) * 1000)
        return float(np.percentile(times, 95))

    def save(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "bundle.joblib", compress=3)
        (directory / "metadata.json").write_text(json.dumps(self.metadata, indent=2, default=str))

    @staticmethod
    def load(directory: Path) -> ModelBundle:
        return joblib.load(Path(directory) / "bundle.joblib")
