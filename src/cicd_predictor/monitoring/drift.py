"""Data / prediction drift detection.

Population Stability Index (PSI) per feature, reference = training data stored with the model.
PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift (industry rule of thumb).
Also a two-sample Kolmogorov-Smirnov test for numeric features.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from cicd_predictor.config import params
from cicd_predictor.features import CATEGORICAL, NUMERIC


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    ref, cur = ref.dropna().astype(float), cur.dropna().astype(float)
    if ref.nunique() <= 1 and cur.nunique() <= 1:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:      # low-cardinality feature: treat as categorical
        return psi_categorical(ref.astype(str), cur.astype(str))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / max(len(cur), 1)
    return _psi(r, c)


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.unique()) | set(cur.unique()))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).values
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).values
    return _psi(r, c)


def _psi(r, c, eps=1e-4) -> float:
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame,
                 ref_pred: np.ndarray | None = None, cur_pred: np.ndarray | None = None,
                 features: list[str] | None = None) -> dict:
    """features: the model's active features (default: all). Constant features are skipped."""
    cfg = params()["monitoring"]
    numeric = [f for f in NUMERIC if features is None or f in features]
    categorical = [f for f in CATEGORICAL if features is None or f in features]
    rows = []
    for f in numeric:
        psi = psi_numeric(reference[f], current[f])
        ks_p = float(ks_2samp(reference[f], current[f]).pvalue) if current[f].nunique() > 1 else 1.0
        rows.append({"feature": f, "psi": round(psi, 4), "ks_pvalue": round(ks_p, 5)})
    for f in categorical:
        rows.append({"feature": f, "psi": round(psi_categorical(reference[f], current[f]), 4), "ks_pvalue": None})
    for r in rows:
        r["status"] = "alert" if r["psi"] >= cfg["psi_alert"] else "warn" if r["psi"] >= cfg["psi_warn"] else "ok"
    n_alert = sum(r["status"] == "alert" for r in rows)
    share = n_alert / len(rows)
    report = {
        "n_reference": len(reference), "n_current": len(current),
        "features": sorted(rows, key=lambda r: -r["psi"]),
        "n_drifted": n_alert, "drift_share": round(share, 3),
        "dataset_drift": share >= cfg["drift_feature_share"],
    }
    if ref_pred is not None and cur_pred is not None:
        report["prediction_psi"] = round(psi_numeric(pd.Series(ref_pred), pd.Series(cur_pred)), 4)
        report["mean_pred_reference"] = float(np.mean(ref_pred))
        report["mean_pred_current"] = float(np.mean(cur_pred))
    if "failed" in current and "failed" in reference:
        report["label_rate_reference"] = float(reference["failed"].mean())
        report["label_rate_current"] = float(current["failed"].mean())
    return report


def main():
    import sys
    ref = pd.read_parquet(sys.argv[1])
    cur = pd.read_parquet(sys.argv[2])
    print(json.dumps(drift_report(ref, cur), indent=2))


if __name__ == "__main__":
    main()
