"""Rule-based health check for GitHub Actions workflow files (works for brand-new pipelines)."""
from cicd_predictor.pipeline_check.checker import Finding, analyse, check_workflow, rule_counts

__all__ = ["Finding", "analyse", "check_workflow", "rule_counts"]
