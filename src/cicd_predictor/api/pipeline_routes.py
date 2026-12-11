"""Endpoints for the workflow health check (brand-new pipelines, no history needed)."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from prometheus_client import Counter
from pydantic import BaseModel, Field

from cicd_predictor.pipeline_check import check_workflow

EXAMPLES = Path(__file__).resolve().parents[1] / "pipeline_check" / "examples"
MAX_BYTES = 200_000
CHECKS = Counter("pipeline_checks_total", "Workflow health checks served", ["verdict"])

router = APIRouter(prefix="/pipeline", tags=["pipeline health check"])


class WorkflowRequest(BaseModel):
    yaml: str = Field(..., description="Contents of a .github/workflows/*.yml file")
    use_actionlint: bool = True


@router.post("/check")
def check(req: WorkflowRequest):
    """Review a GitHub Actions workflow file and predict whether it will run: WILL FAIL / RISKY / LOOKS HEALTHY.
    Rule-based, so it works for a brand-new pipeline with no run history."""
    if len(req.yaml.encode()) > MAX_BYTES:
        raise HTTPException(413, f"workflow file larger than {MAX_BYTES // 1000} KB")
    res = check_workflow(req.yaml, use_actionlint=req.use_actionlint)
    CHECKS.labels(verdict=res["verdict"]).inc()
    return res


@router.get("/examples")
def examples():
    """Example workflows for the demo: healthy, risky and broken."""
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(EXAMPLES.glob("*.yml"))}
