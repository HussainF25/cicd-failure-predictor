"""How good are the failure causes? Three honest measurements, written to reports/cause_eval.json.

1. Classifier accuracy against hand labels (data/causes/hand_labels.csv).
   The rules were written on the first 406 collected runs and then corrected using a first
   hand-labelled sample ("dev", 120 runs). The reported number is on a second, fresh sample ("test",
   100 runs) that was labelled from the evidence before the rules were scored on it, and not used
   to change any rule afterwards.
2. A small ML text classifier (TF-IDF + logistic regression on job names and annotation text),
   trained on the rule labels of all runs outside both hand-labelled samples, scored on the same test
   sample. Shows whether ML beats the rules.
3. Does the per-pipeline profile actually predict the cause of a future failure? Profiles are built
   from failures before a cut-off date and checked against each pipeline's later failures:
   top-1 and top-2 hit rate, against always guessing the overall most common cause.

    python -m cicd_predictor.cause_eval data/causes/failure_evidence.jsonl.gz data/causes/hand_labels.csv
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline

from cicd_predictor.causes import CATEGORIES, GENERIC, NOISE, build_profiles, classify_run, likely_cause, read_evidence


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def scores(y_true, y_pred) -> dict:
    y_true, y_pred = list(y_true), list(y_pred)
    k = sum(a == b for a, b in zip(y_true, y_pred, strict=True))
    labels = [c for c in CATEGORIES if c in set(y_true) | set(y_pred)]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "n": len(y_true), "accuracy": round(k / len(y_true), 4), "accuracy_95ci": wilson(k, len(y_true)),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "per_class": {c: {"precision": round(float(p[i]), 3), "recall": round(float(r[i]), 3), "support": int(s[i])}
                      for i, c in enumerate(labels)},
        "confusion": {"labels": labels, "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()},
    }


def run_text(rec: dict) -> str:
    """Evidence text of a run, for the ML classifier (same evidence the rules see)."""
    parts = []
    for j in rec.get("jobs") or []:
        parts.append(f"job {j.get('name', '')} {j.get('conclusion', '')}")
        for a in j.get("annotations") or []:
            m = f"{a.get('title') or ''} {a.get('message') or ''}".strip()
            if a.get("level", "failure") == "failure" and not GENERIC.match(m) and not NOISE.search(m):
                parts.append(m[:300])
    if not rec.get("jobs"):
        parts.append(f"nojobs n_jobs_{rec.get('n_jobs')}")
    return "\n".join(parts)


def profile_forecast(labels: pd.DataFrame, cutoff: str) -> dict:
    lab = labels[labels.cause.notna()].copy()
    ts = pd.to_datetime(lab.created_at, utc=True)
    past, future = lab[ts < cutoff], lab[ts >= cutoff]
    prof = build_profiles(past.to_dict("records"))
    majority = max(prof["global"]["share"], key=prof["global"]["share"].get)
    top1 = top2 = base = 0
    by_basis: dict[str, list[int]] = {}
    for r in future.itertuples():
        lc = likely_cause(prof, r.repo, r.workflow_id)
        ranked = [b["cause"] for b in lc["breakdown"]]
        hit = int(ranked[0] == r.cause)
        top1 += hit
        top2 += int(r.cause in ranked[:2])
        base += int(majority == r.cause)
        by_basis.setdefault(lc["basis"], []).append(hit)
    n = len(future)
    return {
        "cutoff": cutoff, "n_past": len(past), "n_future": n,
        "top1_hit_rate": round(top1 / n, 4), "top1_95ci": wilson(top1, n), "top2_hit_rate": round(top2 / n, 4),
        "baseline_majority_cause": majority, "baseline_hit_rate": round(base / n, 4),
        "top1_by_basis": {k: {"n": len(v), "hit_rate": round(float(np.mean(v)), 4)} for k, v in by_basis.items()},
    }


def evaluate(evidence: list[dict], hand: pd.DataFrame, cutoff: str = "2026-04-01") -> dict:
    by_id = {r["run_id"]: r for r in evidence}
    ok = [r for r in evidence if r.get("jobs_status") == 200]
    labels = pd.DataFrame([classify_run(r) for r in evidence])
    pred = dict(zip(labels.run_id, labels.cause, strict=True))
    out: dict = {"protocol": __doc__.split("\n\n")[1].strip()}
    for s in ("dev", "test"):
        h = hand[hand.set == s]
        out[f"rules_{s}"] = scores(h.hand_label, [pred[i] for i in h.run_id])

    # ML text classifier trained on rule labels of runs outside both hand-labelled samples
    held = set(hand.run_id)
    train = [r for r in ok if r["run_id"] not in held]
    y = [pred[r["run_id"]] for r in train]
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                        LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced"))
    clf.fit([run_text(r) for r in train], y)
    t = hand[hand.set == "test"]
    ml_pred = clf.predict([run_text(by_id[i]) for i in t.run_id])
    out["ml_text_test"] = scores(t.hand_label, ml_pred) | {"n_train": len(train),
                                                            "trained_on": "rule labels (weak supervision)"}
    out["selected"] = ("rules" if out["rules_test"]["accuracy"] >= out["ml_text_test"]["accuracy"] else "ml_text")

    out["profile_forecast"] = profile_forecast(labels, cutoff)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evidence")
    ap.add_argument("hand_labels")
    ap.add_argument("--out", default="reports/cause_eval.json")
    ap.add_argument("--cutoff", default="2026-04-01")
    a = ap.parse_args()
    res = evaluate(read_evidence(a.evidence), pd.read_csv(a.hand_labels), a.cutoff)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k in ("rules_dev", "rules_test", "ml_text_test"):
        print(f"{k:14s} accuracy {res[k]['accuracy']:.3f} {res[k]['accuracy_95ci']}  macro-F1 {res[k]['macro_f1']:.3f}")
    print("selected:", res["selected"])
    print("profile forecast:", json.dumps(res["profile_forecast"]))


if __name__ == "__main__":
    main()
