"""Data validation (quality gate) for raw CI runs, using pandera.

Fails the pipeline if the incoming data breaks the contract. Run:
    python -m cicd_predictor.data.validate data/raw/runs.csv
"""
from __future__ import annotations

import json
import sys

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column

from cicd_predictor.data.schema import CAUSES, CONCLUSIONS, RAW_COLUMNS

nonneg = Check.ge(0)
RAW_SCHEMA = pa.DataFrameSchema(
    {
        "run_id": Column(int, unique=True),
        "repo": Column(str, Check.str_matches(r"^[^/]+/[^/]+$")),
        "workflow": Column(str),
        "event": Column(str),
        "branch": Column(str, nullable=True),
        "is_default_branch": Column(int, Check.isin([0, 1])),
        "head_sha": Column(str),
        "actor": Column(str),
        "created_at": Column(str),
        "run_attempt": Column(int, Check.ge(1)),
        "commit_message": Column(str, nullable=True),
        "files_changed": Column(int, nonneg),
        "additions": Column(int, nonneg),
        "deletions": Column(int, nonneg),
        "n_src_files": Column(int, nonneg),
        "n_test_files": Column(int, nonneg),
        "n_docs_files": Column(int, nonneg),
        "n_ci_files": Column(int, nonneg),
        "n_dep_files": Column(int, nonneg),
        "conclusion": Column(str, Check.isin(CONCLUSIONS)),
        "failure_cause": Column(str, Check.isin(CAUSES)),
        "duration_sec": Column(int, nonneg),
    },
    checks=[
        Check(lambda d: (d["n_src_files"] + d["n_test_files"] + d["n_docs_files"] + d["n_ci_files"]
                         + d["n_dep_files"]) <= d["files_changed"], name="file_categories_le_total"),
        Check(lambda d: (d["conclusion"] == "success") == (d["failure_cause"] == "none"),
              name="cause_consistent_with_conclusion"),
        Check(lambda d: pd.to_datetime(d["created_at"], utc=True, errors="coerce").notna(), name="valid_timestamp"),
    ],
    strict=True,
    coerce=True,
)


def validate(df: pd.DataFrame, min_rows: int = 200, fail_rate_range=(0.02, 0.8)) -> tuple[pd.DataFrame, dict]:
    """Validate; returns (clean_df, report). Raises pa.errors.SchemaErrors on contract violations."""
    df = df[RAW_COLUMNS].copy()
    df["commit_message"] = df["commit_message"].fillna("").astype(str)
    try:
        clean = RAW_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as e:
        fc = e.failure_cases
        fc = fc.assign(column=fc["column"].where(fc["schema_context"] == "Column", "(row-level)"))
        summary = fc.groupby(["schema_context", "column", "check"], dropna=False)["index"].nunique() \
            .reset_index(name="n_rows_failing")
        raise ValueError(f"data validation failed:\n{summary.to_string(index=False)}") from None
    fail_rate = float((clean["conclusion"] == "failure").mean())
    report = {
        "rows": len(clean), "failure_rate": round(fail_rate, 4), "repos": int(clean["repo"].nunique()),
        "start": clean["created_at"].min(), "end": clean["created_at"].max(),
        "duplicate_sha_runs": int(clean.duplicated(["repo", "head_sha", "workflow", "run_attempt"]).sum()),
    }
    if len(clean) < min_rows:
        raise ValueError(f"too few rows: {len(clean)} < {min_rows}")
    if not fail_rate_range[0] <= fail_rate <= fail_rate_range[1]:
        raise ValueError(f"failure rate {fail_rate:.2%} outside expected range {fail_rate_range}")
    if report["duplicate_sha_runs"] > 0.5 * len(clean):
        raise ValueError("more than half of the runs are duplicates")
    return clean, report


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "data/raw/runs.csv"
    out = sys.argv[2] if len(sys.argv) > 2 else "reports/validation.json"
    _, report = validate(pd.read_csv(src))
    from pathlib import Path
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
