"""Validation gate for the failure-cause data (pandera), run before profiles are published.

Checks the collected evidence (one record per requested failed run) and the classified labels:
unique run ids, valid repos and timestamps, HTTP statuses that make sense, every run with data has
exactly one known cause, enough coverage, and profile shares that sum to 1.

    python -m cicd_predictor.data.validate_causes data/causes/failure_evidence.jsonl.gz \
        data/causes/run_causes.csv src/cicd_predictor/api/cause_profiles.json reports/cause_validation.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column

from cicd_predictor.causes import CATEGORIES, read_evidence

SOURCES = ["annotation", "step_name", "job_name", "conclusion", "none", "no_failed_job", "no_jobs_started",
           "aggregator_only", "unavailable"]

EVIDENCE_SCHEMA = pa.DataFrameSchema(
    {
        "run_id": Column(int, unique=True),
        "repo": Column(str, Check.str_matches(r"^[^/]+/[^/]+$")),
        "workflow_id": Column(str, Check.str_matches(r"^\d+$")),
        "created_at": Column(str),
        "jobs_status": Column(int, Check.isin([200, 404, 410, 403, 451, -1])),
        "n_failed_jobs": Column(int, Check.ge(0)),
    },
    checks=[Check(lambda d: pd.to_datetime(d["created_at"], utc=True, errors="coerce").notna(),
                  name="valid_timestamp")],
    coerce=True,
)

LABEL_SCHEMA = pa.DataFrameSchema(
    {
        "run_id": Column(int, unique=True),
        "repo": Column(str, Check.str_matches(r"^[^/]+/[^/]+$")),
        "workflow_id": Column(str),
        "cause": Column(str, Check.isin(CATEGORIES), nullable=True),
        "source": Column(str, Check.isin(SOURCES)),
    },
    checks=[
        Check(lambda d: d["cause"].isna() == (d["source"] == "unavailable"), name="cause_iff_data"),
    ],
    coerce=True,
)


def validate(evidence: list[dict], labels: pd.DataFrame, profiles: dict,
             min_coverage: float = 0.9, max_other: float = 0.25, recent_days: int = 45) -> dict:
    """GitHub deletes old runs, so coverage is checked on the most recent `recent_days` of the batch:
    a drop there means the collection itself broke (token, rate limit, network), not retention."""
    ev = pd.DataFrame([{"run_id": r["run_id"], "repo": r["repo"], "workflow_id": str(r["workflow_id"]),
                        "created_at": r["created_at"], "jobs_status": r.get("jobs_status") or -1,
                        "n_failed_jobs": len(r.get("jobs") or [])} for r in evidence])
    report = {"n_evidence": len(ev), "n_labels": len(labels), "errors": []}
    for name, schema, df in (("evidence", EVIDENCE_SCHEMA, ev), ("labels", LABEL_SCHEMA, labels)):
        try:
            schema.validate(df, lazy=True)
        except pa.errors.SchemaErrors as e:
            report["errors"].append(f"{name}: {len(e.failure_cases)} contract violations: "
                                    + "; ".join(e.failure_cases["check"].astype(str).unique()[:5]))
    known = labels[labels.cause.notna()]
    ts = pd.to_datetime(ev.created_at, utc=True)
    recent = ev[ts >= ts.max() - pd.Timedelta(days=recent_days)]
    report["coverage_by_month"] = (ev.assign(m=ts.dt.strftime("%Y-%m"), ok=ev.jobs_status == 200)
                                   .groupby("m").ok.mean().round(3).to_dict())
    cov = float((recent.jobs_status == 200).mean()) if len(recent) else 0.0
    other = float((known.cause == "other").mean()) if len(known) else 1.0
    report |= {"coverage_recent": round(cov, 4), "share_other": round(other, 4)}
    if cov < min_coverage:
        report["errors"].append(f"only {cov:.0%} of recent runs returned data (min {min_coverage:.0%})")
    if other > max_other:
        report["errors"].append(f"{other:.0%} of runs classified as 'other' (max {max_other:.0%})")
    for key, p in [("global", profiles["global"])] + list(profiles["pipelines"].items()) + list(profiles["repos"].items()):
        s = sum(p["share"].values())
        if p["n"] and abs(s - 1) > 0.01:
            report["errors"].append(f"profile {key}: shares sum to {s:.3f}")
            break
    report["passed"] = not report["errors"]
    return report


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    evidence = read_evidence(sys.argv[1])
    labels = pd.read_csv(sys.argv[2], dtype={"workflow_id": str})
    profiles = json.loads(Path(sys.argv[3]).read_text())
    report = validate(evidence, labels, profiles)
    out = sys.argv[4] if len(sys.argv) > 4 else "reports/cause_validation.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    if not report["passed"]:
        sys.exit("cause data failed validation")


if __name__ == "__main__":
    main()
