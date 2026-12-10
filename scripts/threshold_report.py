"""Precision / recall of the production model at each alert sensitivity on the test window.

    python scripts/threshold_report.py
Run this BEFORE quoting any 'fewer false alarms' numbers.
"""
import pandas as pd

from cicd_predictor.api import insight
from cicd_predictor.config import PRODUCTION_DIR
from cicd_predictor.features import FEATURES, TARGET
from cicd_predictor.model import ModelBundle

bundle = ModelBundle.load(PRODUCTION_DIR)
feats = pd.read_parquet("data/processed/features.parquet")
lo, hi = [pd.Timestamp(t) for t in bundle.metadata["test_window"]]
ts = pd.to_datetime(feats["created_at"], utc=True)
test = feats[(ts >= lo) & (ts <= hi)]
probs = pd.Series([p["failure_probability"] for p in bundle.predict(test[FEATURES])], index=test.index)
y = test[TARGET].astype(int)
print(f"test runs: {len(test)}, failures: {int(y.sum())}, model threshold: {bundle.threshold}")
print(f"{'sensitivity':<11} {'threshold':>9} {'alerts/100':>10} {'precision':>9} {'recall':>7}")
for s in ("strict", "balanced", "sensitive"):
    thr = insight.threshold_for(bundle.threshold, s)
    a = probs >= thr
    tp = int((a & (y == 1)).sum())
    prec = tp / a.sum() if a.sum() else float("nan")
    print(f"{s:<11} {thr:>9.2f} {100 * a.mean():>10.1f} {prec:>9.2f} {tp / y.sum():>7.2f}")
