"""Data tests: contract, validation gate, labeling rules, dataset adapter."""
import pandas as pd
import pytest

from cicd_predictor.data.adapt_mendeley import adapt
from cicd_predictor.data.file_types import categorize, cause_from_step, count_categories
from cicd_predictor.data.schema import RAW_COLUMNS
from cicd_predictor.data.validate import validate


def test_synthetic_matches_contract(raw):
    assert list(raw.columns) == RAW_COLUMNS
    _clean, report = validate(raw)
    assert report["rows"] == len(raw)
    assert 0.05 < report["failure_rate"] < 0.6


@pytest.mark.parametrize("col,value", [("additions", -1), ("conclusion", "maybe"), ("run_attempt", 0)])
def test_validation_rejects_bad_values(raw, col, value):
    bad = raw.copy()
    bad.loc[bad.index[:10], col] = value
    with pytest.raises(ValueError, match="validation failed"):
        validate(bad)


def test_validation_rejects_missing_column(raw):
    with pytest.raises(KeyError):
        validate(raw.drop(columns=["repo"]))


def test_validation_rejects_too_few_rows(raw):
    with pytest.raises(ValueError, match="too few rows"):
        validate(raw.head(20))


def test_validation_rejects_inconsistent_cause(raw):
    bad = raw.copy()
    i = bad.index[bad.conclusion == "success"][:5]
    bad.loc[i, "failure_cause"] = "tests"
    with pytest.raises(ValueError):
        validate(bad)


@pytest.mark.parametrize("path,cat", [
    (".github/workflows/ci.yml", "ci"), ("requirements.txt", "dep"), ("package-lock.json", "dep"),
    ("tests/test_api.py", "test"), ("docs/index.md", "docs"), ("README.md", "docs"),
    ("src/app/main.py", "src"), ("assets/logo.png", "other"),
])
def test_categorize(path, cat):
    assert categorize(path) == cat


def test_count_categories():
    c = count_categories(["src/a.py", "tests/test_a.py", "README.md", "requirements.txt"])
    assert c == {"n_src_files": 1, "n_test_files": 1, "n_docs_files": 1, "n_ci_files": 0, "n_dep_files": 1}


@pytest.mark.parametrize("step,cause", [("Run pytest", "tests"), ("Lint with ruff", "lint"),
                                        ("Install dependencies", "dependency"), ("Build wheel", "build"),
                                        ("Upload artifact", "infra")])
def test_cause_labeler(step, cause):
    assert cause_from_step(step) == cause


def test_mendeley_adapter_filters_and_maps():
    src = pd.DataFrame({
        "run_id": [1, 2, 3, 4, 5], "repo": ["a/b"] * 5, "workflow_id": [10, 10, 11, None, 10],
        "created_at": ["2026-01-01 10:00:00+00:00"] * 4 + [None],
        "event": ["push", "pull_request", "issues", "push", "push"],
        "conclusion": ["success", "failure", "success", "success", "success"],
        "head_branch": ["main", "feat", "main", "main", "main"], "head_sha": ["x"] * 5, "commit_sha": ["x"] * 5,
        "actor_login": ["u"] * 5, "author_name": ["U"] * 5, "run_attempt": [1, 2, 1, 1, 1],
        "message": ["m"] * 5, "files_modified": [3] * 5, "additions": [10] * 5, "deletions": [2] * 5,
        "duration": [60.0] * 5,
    })
    out, _stats = adapt(src)
    assert list(out.columns) == RAW_COLUMNS
    assert sorted(out.run_id) == [1, 2]                 # non-CI event, non-GHA and no-timestamp rows dropped
    assert out.set_index("run_id").loc[2, "failure_cause"] == "unknown"
    assert out.set_index("run_id").loc[1, "is_default_branch"] == 1
