"""Failure-cause classification and per-pipeline cause profiles.

Evidence per failed run (collected by scripts/collect_failure_causes.py from the GitHub API):
the names of the failed jobs, their conclusion (failure / timed_out / cancelled), failed step names
when GitHub still keeps them, and the check-run annotations (the error lines GitHub shows on the run
page, e.g. "FAILED tests/test_x.py::test_y", "error[E0425]: cannot find value", "The job running on
runner ... has exceeded the maximum execution time of 360 minutes.").

1. classify_job()   rule-based: annotation text first (most specific), then step names, then job name.
2. classify_run()   a run's cause = cause of its first classified failed job.
3. build_profiles() share of each cause among a pipeline's past failures (global shares as fallback).

    python -m cicd_predictor.causes data/causes/failure_evidence.jsonl.gz \
        --profiles src/cicd_predictor/api/cause_profiles.json --labels data/causes/run_causes.csv
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path

CATEGORIES = ["test", "build", "dependency", "lint", "timeout", "infrastructure", "other"]
LABELS = {
    "test": "Test failure",
    "build": "Build / compile error",
    "dependency": "Dependency / install problem",
    "lint": "Lint / static or PR-policy check",
    "timeout": "Timeout or cancelled",
    "infrastructure": "Infrastructure / runner / workflow setup",
    "other": "Other",
}
MIN_RUNS_PIPELINE = 5        # below this, the pipeline's own profile is too thin: fall back to the repo


def _rx(*words: str) -> re.Pattern:
    return re.compile("|".join(words), re.I)


# Ordered: the first matching category wins. Timeouts/infrastructure come first because their
# messages are unambiguous and they would otherwise be hidden behind e.g. the job name "tests".
ANNOTATION_RULES: list[tuple[str, re.Pattern]] = [
    ("timeout", _rx(r"exceeded the maximum execution time", r"\bjob .* timed out", r"timed out after",
                    r"has timed out", r"the operation was canceled", r"the run was canceled",
                    r"canceling since a higher priority", r"cancell?ed")),
    ("infrastructure", _rx(r"runner has received a shutdown signal", r"lost communication with the server",
                           r"no space left on device", r"the hosted runner", r"self-hosted runner",
                           r"runner .* (?:lost|offline|shut ?down)", r"unable to (?:find|resolve) action",
                           r"could not resolve host", r"connection (?:reset|refused|timed out)",
                           r"\b50[234]\b.*(?:gateway|service unavailable)", r"rate limit",
                           r"internal server error", r"failed to (?:connect|fetch) .*(?:github|docker)",
                           r"error response from daemon", r"toomanyrequests", r"out of memory",
                           r"oom[- ]?kill", r"killed signal", r"exit code 137", r"exit code 143",
                           r"unable to access 'https://", r"startup_failure", r"is not allowed to be used",
                           r"you have exceeded a secondary rate limit", r"disk quota", r"\b429\b", r"too many requests",
                           r"parameter 'containerid'", r"commit not found", r"failed to (?:start|initialize) container",
                           r"runner .* (?:not found|unavailable)", r"no runner", r"waiting for a runner",
                           r"unable to download artifact", r"failed to upload artifact", r"bad credentials",
                           r"resource not accessible by integration", r"http 5\d\d", r"getaddrinfo", r"enotfound",
                           r"unexpected http response: 5\d\d", r"401 \(unauthorized\)", r"\betimedout\b",
                           r"exit code 125\b", r"the process '/usr/bin/ssh' failed", r"\(parameter '\w+'\)",
                           r"custom container implementation failed", r"self[- ]hosted runner administrator",
                           r"error occurred trying to start process", r"argument list too long",
                           r"is not defined in object type", r"unrecognized named-value", r"invalid workflow",
                           r"workflow is not valid", r"artifact not found")),
    ("dependency", _rx(r"could not find a version that satisfies", r"no matching distribution",
                       r"resolutionimpossible", r"dependency (?:resolution|conflict)", r"\beresolve\b",
                       r"npm err!", r"unable to resolve dependency", r"failed to download",
                       r"package .* not found", r"version solving failed", r"lock ?file .* (?:out of date|not up to date)",
                       r"poetry\.lock", r"uv\.lock", r"cargo\.lock", r"failed to select a version",
                       r"requirement already|pip install", r"failed building wheel", r"no such package",
                       r"go: .*(?:missing go\.sum|verifying module)", r"could not resolve dependencies",
                       r"error: failed to load source", r"failed to fetch .*(?:crate|package|registry)",
                       r"vcpkg install failed", r"download failed", r"conda.*(?:solve|conflict)")),
    ("build", _rx(r"error\[E\d+\]", r"error: could not compile", r"compilation (?:failed|error|terminated)",
                  r"\bcannot find symbol\b", r"undefined reference to", r"\berror C\d{4}\b", r"\berror TS\d+",
                  r"\bfatal error:", r"make(?:\[\d+\])?: \*\*\*", r"ninja: build stopped", r"\blinker\b",
                  r"ld returned", r"\bbuild failed\b", r"cmake error", r"error: expected", r"syntaxerror",
                  r"\bno such file or directory\b.*\.(?:h|hpp|c|cc|cpp)\b", r"was not declared in this scope",
                  r"webpack .*error", r"\bvite\b.*error", r"failed to compile", r"failed to build",
                  r"docker build", r"buildx", r"error: .* is not a member of", r"\bjavac\b",
                  r"cannot find (?:module|package|type)", r"\bgo build\b", r"error: unresolved import",
                  r"redeclared in this block", r"assignment mismatch", r"\bundefined: \w", r"declared and not used",
                  r"too many arguments in call", r"not enough arguments in call", r"has no field or method")),
    ("lint", _rx(r"\bruff\b", r"\bflake8\b", r"\bmypy\b", r"\bpylint\b", r"\beslint\b", r"\bprettier\b",
                 r"would reformat", r"\bblack\b", r"\bisort\b", r"\bclippy\b", r"\bcodespell\b", r"\btypos\b",
                 r"pre-commit", r"\bprek\b", r"shellcheck", r"\bgofmt\b", r"golangci", r"\bstylelint\b",
                 r"\bclang-format\b", r"\brustfmt\b", r"\bpyright\b", r"type ?check", r"\blint", r"\bspell",
                 r"\bformatting\b", r"trailing whitespace", r"incorrect formatting", r"\bE\d{3}\b.*\bline too long",
                 r"files were modified by this hook", r"\bunused[- ](?:import|variable)", r"\bmarkdownlint",
                 r"is possibly '(?:undefined|null)'", r"is not assignable to (?:type|parameter)",
                 r"does not exist on type", r"changelog", r"milestone", r"\bthe pr must\b",
                 r"pull request (?:title|description)", r"\blabel",
                 r"\bcommit ?lint", r"signed-off-by", r"\bDCO\b", r"license header")),
    ("test", _rx(r"\bFAILED\b .*::", r"\bassert(?:ion)?(?:error)?\b", r"\btests? failed\b", r"\bfailing tests?\b",
                 r"test_\w+", r"\btest(?:s|ing)?\b.*\bfail", r"\bfail.*\btest", r"\bpytest\b", r"\bjest\b",
                 r"\bexpected\b.*\b(?:received|got|but)\b", r"\bmismatch", r"snapshot", r"\bspec\b",
                 r"coverage (?:failure|below|threshold)", r"total coverage", r"\bdoctest", r"\bunittest\b",
                 r"--- FAIL:", r"\bpanicked at\b", r"wrong result in query", r"query unexpectedly",
                 r"Timeout \(>[\d.]+s\) from pytest-timeout",
                 r"\bxfail\b|\bxpass\b", r"regression", r"query unexpectedly failed", r"\.test:\d+",
                 r"\bfuzz", r"\bsanitizer\b|addresssanitizer|leaksanitizer", r"tests? (?:have )?failed")),
]

# Job / step names: shorter text, so word-ish matches.
NAME_RULES: list[tuple[str, re.Pattern]] = [
    ("lint", _rx(r"lint", r"format", r"style", r"\bruff\b", r"flake8", r"mypy", r"pyright", r"type[- ]?check",
                 r"typing", r"pre-commit", r"\bprek\b", r"clippy", r"rustfmt", r"eslint", r"prettier",
                 r"codespell", r"spell", r"typos", r"\bblack\b", r"isort", r"golangci", r"\bvet\b",
                 r"static analysis", r"code ?quality", r"\bhadolint\b", r"\bactionlint\b", r"check (?:copyright|license|headers)",
                 r"markdown", r"pylint", r"sanity", r"\bcheck code\b", r"semgrep|codeql|sonar", r"\bchecks?\b",
                 r"changelog", r"commitlint", r"\bpr[- ]?(?:status|title|policy)", r"milestone", r"\breuse\b",
                 r"\bdco\b", r"license", r"\btidy\b", r"typescript", r"\btsc\b", r"vulncheck", r"\baudit\b",
                 r"linkcheck|link[- ]check", r"scorecard",
                 r"up to date", r"\banalysis\b|\banalyze\b", r"prevent .* changes")),
    ("dependency", _rx(r"install", r"dependenc", r"\bdeps?\b", r"requirements", r"setup (?:python|node|go|java|env)",
                       r"\bpip\b", r"npm ci", r"\bpoetry\b", r"\buv sync\b", r"restore", r"\bcache\b",
                       r"lock ?file", r"\bvendor", r"bootstrap", r"environment", r"\bconda\b", r"prepare")),
    ("test", _rx(r"test", r"pytest", r"jest", r"\bspec\b", r"coverage", r"e2e", r"integration", r"unit",
                 r"\bqa\b", r"fuzz", r"sanitiz", r"asan|ubsan|tsan|msan|valgrind", r"torture", r"sqllogic",
                 r"smoke", r"benchmark", r"doctest", r"\bverify\b",
                 r"\bvalidat", r"cypress", r"playwright", r"selenium", r"regression", r"mariadb|postgres|mysql|sqlite",
                 r"\bpy3\d+\b|python ?3\.\d+", r"\bnode ?\d+\b", r"development versions",
                 r"^(?:pypy|3\.\d+t?)$")),
    ("build", _rx(r"build", r"compile", r"\bmake\b", r"cmake", r"package", r"bundle", r"\btsc\b", r"wheel",
                  r"sdist", r"docker", r"image", r"release", r"publish", r"artifact", r"docs?\b", r"sphinx",
                  r"\bdist\b", r"cross-?compil")),
    ("infrastructure", _rx(r"deploy", r"\bupload\b", r"\bdownload\b", r"\bnotify", r"\bslack\b",
                           r"\bcomment\b", r"label", r"\bbot\b", r"triage", r"stale", r"sync", r"mirror",
                           r"\bpush\b", r"\btag\b", r"\bpages\b", r"\bcodecov\b", r"\bset ?up job\b", r"\bpost\b")),
]

GENERIC = re.compile(r"^process completed with exit code \d+\.?$|^$", re.I)
# Not evidence of the cause: deprecation notices, cache/brew chatter, and cancellations caused by a sibling.
NOISE = re.compile(r"node\.js \d+ actions are deprecated|is already installed and up-to-date|back off [\d.]+ seconds"
                   r"|the strategy configuration was canceled because|set-output command is deprecated"
                   r"|save-state command is deprecated|canceling since a higher priority waiting request"
                   r"|^\s*the operation was canceled\.?\s*$", re.I)
# Roll-up jobs that only report that some other job failed.
AGGREGATOR = re.compile(r"all required checks|\bci[- ]status\b|^summary$|^status$|aggregate|required[- ]checks?"
                        r"|\bci[- ]?success\b|\ball[- ]?green\b|check[- ]?status|\bconclusion\b|results?$|job statuses", re.I)


def _match(text: str, rules) -> tuple[str, str] | None:
    for cat, rx in rules:
        m = rx.search(text)
        if m:
            return cat, m.group(0)
    return None


def classify_job(job: dict) -> tuple[str, str, str]:
    """Return (category, evidence_source, matched_text) for one failed job."""
    concl = job.get("conclusion")
    if concl == "timed_out":
        return "timeout", "conclusion", "timed_out"
    if concl == "startup_failure":
        return "infrastructure", "conclusion", "startup_failure"
    msgs = [f"{a.get('title') or ''} {a.get('message') or ''}".strip() for a in job.get("annotations") or []
            if a.get("level", "failure") == "failure"]
    msgs = [m for m in msgs if not GENERIC.match(m) and not NOISE.search(m)]
    if msgs:
        hit = _match("\n".join(msgs), ANNOTATION_RULES)
        if hit:
            return hit[0], "annotation", hit[1]
    for step in job.get("failed_steps") or []:
        hit = _match(step, NAME_RULES)
        if hit:
            return hit[0], "step_name", hit[1]
    if concl == "cancelled":
        return "timeout", "conclusion", "cancelled"
    hit = _match(job.get("name", ""), NAME_RULES)
    if hit:
        return hit[0], "job_name", hit[1]
    return "other", "none", ""


def classify_run(rec: dict) -> dict:
    """Cause of one failed run. Uses the first failed job that gives a specific (non-'other') cause;
    a real failure beats a cancellation that it caused in sibling jobs."""
    jobs = rec.get("jobs") or []
    out = {"run_id": rec["run_id"], "repo": rec["repo"], "workflow_id": str(rec["workflow_id"]),
           "created_at": rec.get("created_at"), "jobs_status": rec.get("jobs_status"),
           "n_failed_jobs": len(jobs), "first_failed_job": jobs[0]["name"] if jobs else "",
           "cause": None, "source": None, "evidence": ""}
    if rec.get("jobs_status") != 200:
        out["source"] = "unavailable"
        return out
    if not jobs:
        # A failed run in which no job ever started is a workflow-setup failure (invalid workflow file,
        # disallowed action, missing runner); one whose jobs all passed has no visible cause.
        if rec.get("n_jobs") == 0:
            out.update(cause="infrastructure", source="no_jobs_started")
        else:
            out.update(cause="other", source="no_failed_job")
        return out
    real = [j for j in jobs if not AGGREGATOR.search(j.get("name", ""))]
    if not real:
        out.update(cause="other", source="aggregator_only")
        return out
    results = [(j, *classify_job(j)) for j in real]

    def rank(r):
        j, cat, src, _ = r
        failed = j.get("conclusion") != "cancelled"
        # Error text beats names; a job that failed beats jobs cancelled because of it.
        if src == "annotation" and cat != "timeout":
            return 0 if failed else 1
        if failed and cat != "other":
            return 1 if src in ("conclusion", "annotation") else 2
        if failed:
            return 4
        return 3 if src == "annotation" else 5
    ordered = sorted(results, key=rank)
    j, cat, src, ev = ordered[0]
    out.update(cause=cat, source=src, evidence=ev[:120], first_failed_job=j.get("name", ""))
    return out


def read_evidence(path: str | Path) -> list[dict]:
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def _share(counter: Counter) -> dict:
    n = sum(counter.values())
    return {c: round(counter.get(c, 0) / n, 4) for c in CATEGORIES} if n else {}


def build_profiles(labels: list[dict]) -> dict:
    """Per-pipeline (repo + workflow id), per-repo and global cause shares from classified failures."""
    lab = [r for r in labels if r.get("cause")]
    wf: dict[tuple, Counter] = {}
    repo: dict[str, Counter] = {}
    for r in lab:
        wf.setdefault((r["repo"], str(r["workflow_id"])), Counter())[r["cause"]] += 1
        repo.setdefault(r["repo"], Counter())[r["cause"]] += 1
    glob = Counter(r["cause"] for r in lab)
    dates = sorted(r["created_at"] for r in lab if r.get("created_at"))
    return {
        "categories": CATEGORIES, "labels": LABELS, "min_runs_pipeline": MIN_RUNS_PIPELINE,
        "n_runs": len(lab), "period": [dates[0], dates[-1]] if dates else None,
        "global": {"n": sum(glob.values()), "share": _share(glob)},
        "repos": {k: {"n": sum(c.values()), "share": _share(c)} for k, c in sorted(repo.items())},
        "pipelines": {f"{k[0]}|{k[1]}": {"n": sum(c.values()), "share": _share(c)}
                      for k, c in sorted(wf.items())},
    }


def likely_cause(profiles: dict | None, repo: str, workflow: str | int) -> dict | None:
    """Look up the cause profile for a pipeline: its own history if it has at least MIN_RUNS_PIPELINE
    classified failures, else the shares across all pipelines. (A repo-level fallback was tried and
    dropped: in backtests at three cut-off dates it was right less often than the overall shares.)"""
    if not profiles:
        return None
    p, basis = profiles["pipelines"].get(f"{repo}|{workflow}"), "pipeline"
    if not p or p["n"] < profiles.get("min_runs_pipeline", MIN_RUNS_PIPELINE):
        p, basis = profiles["global"], "all_pipelines"
    if not p or not p.get("n"):
        return None
    ranked = sorted(((c, s) for c, s in p["share"].items() if s > 0), key=lambda t: -t[1])
    top, share = ranked[0]
    labels = profiles.get("labels", LABELS)
    where = "this pipeline's" if basis == "pipeline" else "all pipelines'"
    out = {
        "cause": top, "label": labels[top], "share": share, "basis": basis, "n_failures": p["n"],
        "breakdown": [{"cause": c, "label": labels[c], "share": s} for c, s in ranked],
        "summary": f"Likely cause: {labels[top].lower()}, {share:.0%} of {where} {p['n']} past failures",
    }
    rel = (profiles.get("reliability") or {}).get(basis)
    if rel:
        out["backtest_hit_rate"] = rel["hit_rate"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("evidence")
    ap.add_argument("--profiles", default="src/cicd_predictor/api/cause_profiles.json")
    ap.add_argument("--labels", default="data/causes/run_causes.csv")
    ap.add_argument("--metrics", default="reports/cause_metrics.json")
    a = ap.parse_args()
    import pandas as pd

    recs = read_evidence(a.evidence)
    labels = [classify_run(r) for r in recs]
    df = pd.DataFrame(labels)
    Path(a.labels).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.labels, index=False)
    prof = build_profiles(labels)
    # how often the served answer was right on later failures (profiles from runs before the cut-off)
    from cicd_predictor.cause_eval import profile_forecast
    fc = profile_forecast(df, "2026-04-01")
    prof["reliability"] = fc["top1_by_basis"] | {"cutoff": fc["cutoff"], "n_future": fc["n_future"],
                                                  "overall": fc["top1_hit_rate"]}
    Path(a.profiles).write_text(json.dumps(prof, indent=1))
    ok = df[df.cause.notna()]
    metrics = {
        "runs_requested": len(df), "runs_with_data": len(ok),
        "runs_unavailable": int((df.source == "unavailable").sum()),
        "cause_counts": ok.cause.value_counts().to_dict(),
        "evidence_source": ok.source.value_counts().to_dict(),
        "pipelines_profiled": len(prof["pipelines"]),
        "pipelines_with_own_profile": sum(p["n"] >= MIN_RUNS_PIPELINE for p in prof["pipelines"].values()),
    }
    Path(a.metrics).parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(Path(a.metrics).read_text()) if Path(a.metrics).exists() else {}
    Path(a.metrics).write_text(json.dumps(old | metrics, indent=1))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
