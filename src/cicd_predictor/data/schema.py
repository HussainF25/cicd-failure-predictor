"""Raw data contract: one row per CI workflow run.

Both the GitHub collector and the synthetic generator produce exactly these columns,
so everything downstream works the same on real or simulated data.
"""
RAW_COLUMNS = [
    "run_id", "repo", "workflow", "event", "branch", "is_default_branch", "head_sha",
    "actor", "created_at", "run_attempt", "commit_message",
    "files_changed", "additions", "deletions",
    "n_src_files", "n_test_files", "n_docs_files", "n_ci_files", "n_dep_files",
    "conclusion", "failure_cause", "duration_sec",
]
EVENTS = ["push", "pull_request", "schedule", "workflow_dispatch"]
CONCLUSIONS = ["success", "failure"]
CAUSES = ["none", "tests", "build", "lint", "dependency", "infra", "unknown"]
