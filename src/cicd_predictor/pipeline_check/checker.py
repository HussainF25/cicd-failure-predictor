"""Workflow health check: read a GitHub Actions workflow file and predict whether it will run.

No history is needed, so this works for a brand-new pipeline. It reviews the YAML the way a DevOps
reviewer would, in three levels:

* error   - the run will fail for sure (broken YAML, retired runner, switched-off action, ...)
* warning - a common cause of failures (no checkout, tool version not set up, deprecated runtime, ...)
* tip     - good practice that makes failures less likely or cheaper (timeouts, caching, ...)

Every finding adds points to a 0-100 risk score. The verdict is:
  WILL FAIL     any error
  RISKY         score >= RISKY_AT
  LOOKS HEALTHY otherwise
If the `actionlint` binary is on PATH its findings are added too.

    python -m cicd_predictor.pipeline_check path/to/workflow.yml
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import date

import yaml

from cicd_predictor.pipeline_check import rules as R

POINTS = {"error": 40, "warning": 10, "tip": 3}
RISKY_AT = 25

TOP_KEYS = {"name", "run-name", "on", "permissions", "env", "defaults", "concurrency", "jobs"}
JOB_KEYS = {"name", "needs", "runs-on", "permissions", "environment", "concurrency", "outputs", "env", "defaults",
            "if", "steps", "timeout-minutes", "strategy", "continue-on-error", "container", "services",
            "uses", "with", "secrets", "snapshot"}
STEP_KEYS = {"id", "if", "name", "uses", "run", "shell", "with", "env", "continue-on-error",
             "timeout-minutes", "working-directory"}


@dataclass
class Finding:
    rule: str
    severity: str          # error | warning | tip
    title: str
    message: str
    fix: str
    where: str = ""

    @property
    def points(self) -> int:
        return POINTS[self.severity]


class _Loader(yaml.SafeLoader):
    """SafeLoader that keeps `on` as the string 'on' (YAML 1.1 would turn it into True)."""


_Loader.yaml_implicit_resolvers = {k: [(t, r) for t, r in v if t != "tag:yaml.org,2002:bool"]
                                   for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
_Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
                              list("tTfF"))


def _major(ref: str) -> int | None:
    m = re.fullmatch(r"v?(\d+)(\.\d+)*", ref or "")   # a commit SHA like 1bd1e32... is not a version
    return int(m.group(1)) if m else None


def _strings(obj):
    """Every string value inside a nested structure."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def _matrix_size(strategy) -> int:
    if not isinstance(strategy, dict) or not isinstance(strategy.get("matrix"), dict):
        return 1
    m = strategy["matrix"]
    axes = [v for k, v in m.items() if k not in ("include", "exclude") and isinstance(v, list)]
    n = 1
    for a in axes:
        n *= max(len(a), 1)
    if not axes and isinstance(m.get("include"), list):
        n = len(m["include"])
    elif isinstance(m.get("include"), list):
        n += sum(1 for _ in m["include"])  # approximation: includes can also extend existing combos
    if isinstance(m.get("exclude"), list):
        n -= len(m["exclude"])
    return max(n, 1)


def _labels(runs_on) -> list[str]:
    if isinstance(runs_on, str):
        return [runs_on]
    if isinstance(runs_on, list):
        return [x for x in runs_on if isinstance(x, str)]
    if isinstance(runs_on, dict) and isinstance(runs_on.get("labels"), (str, list)):
        return _labels(runs_on["labels"])
    return []


def _triggers(on) -> set[str]:
    if isinstance(on, str):
        return {on}
    if isinstance(on, list):
        return {x for x in on if isinstance(x, str)}
    if isinstance(on, dict):
        return {str(k) for k in on}
    return set()


def _actionlint(text: str, existing: list[Finding]) -> list[Finding] | None:
    """Extra findings from actionlint (if installed), skipping ones our own rules already reported."""
    exe = shutil.which("actionlint")
    if not exe:
        return None
    try:
        p = subprocess.run([exe, "-format", "{{json .}}", "-"], input=text, capture_output=True, text=True, timeout=20)
        items = json.loads(p.stdout or "[]") or []
    except (subprocess.SubprocessError, json.JSONDecodeError, OSError):
        return None
    seen = " ".join(f.title + " " + f.message + " " + f.where for f in existing)
    out = []
    for it in items:
        kind, msg = it.get("kind", ""), it.get("message", "")
        if kind == "deprecated-commands" or any(len(t) >= 3 and t in seen for t in re.findall(r'"([^"]+)"', msg)):
            continue
        sev = "warning" if kind in ("shellcheck", "pyflakes") or "too old to run" in msg else "error"
        out.append(Finding(f"actionlint:{kind}", sev, "actionlint: " + kind.replace("-", " "), msg,
                           "See https://github.com/rhysd/actionlint/blob/main/docs/checks.md", f"line {it.get('line')}"))
    return out[:15]


def analyse(text: str, use_actionlint: bool = True, as_of: str | None = None) -> tuple[list[Finding], dict]:
    """Return (findings, structure stats). Never raises on bad input: bad input is itself a finding.

    as_of (ISO date): judge retirements as on that day instead of today, to replay old runs fairly.
    actionlint always judges as of today, so leave it off when as_of is set.
    """
    today = as_of[:10] if as_of else date.today().isoformat()
    F: list[Finding] = []
    stats = {"n_jobs": 0, "n_steps": 0, "max_matrix": 1, "has_tests": 0, "has_cache": 0, "has_timeout": 0,
             "has_permissions": 0, "has_concurrency": 0, "n_actions": 0, "n_run_steps": 0}
    add = lambda *a, **k: F.append(Finding(*a, **k))

    try:
        wf = yaml.load(text, Loader=_Loader)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        add("invalid-yaml", "error", "The file is not valid YAML",
            f"GitHub cannot read this file, so no job will start. Parser said: {getattr(e, 'problem', e)}",
            "Fix the indentation or quoting at the line shown (YAML uses spaces, never tabs).",
            f"line {mark.line + 1}" if mark else "")
        return F, stats
    if not isinstance(wf, dict):
        add("not-a-workflow", "error", "This is not a workflow",
            "A workflow must be a YAML mapping with at least `on:` and `jobs:`.",
            "Start from a template: GitHub > Actions > New workflow.")
        return F, stats

    for k in wf:
        if k not in TOP_KEYS:
            add("unknown-key", "error", f"Unknown top-level key `{k}`",
                "GitHub rejects workflows with keys it does not know, often a typo.",
                f"Allowed keys: {', '.join(sorted(TOP_KEYS))}.", "top level")
    on = wf.get("on")
    triggers = _triggers(on)
    if not on:
        add("no-trigger", "error", "No trigger (`on:`)",
            "Without `on:` GitHub never starts this workflow.", "Add e.g. `on: [push, pull_request]`.")
    jobs = wf.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        add("no-jobs", "error", "No jobs", "The workflow has nothing to run.", "Add a `jobs:` section with at least one job.")
        jobs = {}

    stats["has_permissions"] = int("permissions" in wf)
    stats["has_concurrency"] = int("concurrency" in wf)
    all_text = "\n".join(_strings(wf))

    # expressions must be balanced
    for s in _strings(wf):
        if any("}}" not in s[m.end():] for m in re.finditer(r"\$\{\{", s)):   # other {{ }} templates are fine
            add("bad-expression", "error", "Broken `${{ }}` expression",
                f"An expression is not closed: `{s.strip()[:80]}`", "Every `${{` needs a matching `}}`.")
            break

    if "pull_request" in triggers and re.search(r"secrets\.(?!GITHUB_TOKEN\b)\w+", all_text):
        add("fork-secrets", "warning", "Uses secrets on pull requests",
            "Pull requests from forks get empty secrets, so steps that need them fail for outside contributors.",
            "Skip those steps for forks: `if: github.event.pull_request.head.repo.fork == false`.")

    for jid, job in jobs.items():
        where = f"job `{jid}`"
        if not isinstance(job, dict):
            add("bad-job", "error", f"Job `{jid}` is empty or malformed", "A job must be a mapping.",
                "Give the job `runs-on:` and `steps:`.", where)
            continue
        stats["n_jobs"] += 1
        for k in job:
            if k not in JOB_KEYS:
                add("unknown-key", "error", f"Unknown key `{k}` in {where}",
                    "GitHub rejects the whole workflow when a job has a key it does not know (typo?).",
                    "Check the spelling, e.g. `runs-on`, `steps`, `timeout-minutes`.", where)
        needs = job.get("needs") or []
        for n in [needs] if isinstance(needs, str) else needs:
            if n not in jobs:
                add("bad-needs", "error", f"{where} needs a job that does not exist",
                    f"`needs: {n}` points at no job in this file.", "Fix the job name in `needs:`.", where)
        stats["has_timeout"] |= int("timeout-minutes" in job)
        stats["has_permissions"] |= int("permissions" in job)
        stats["max_matrix"] = max(stats["max_matrix"], _matrix_size(job.get("strategy")))
        if job.get("continue-on-error") is True:
            add("continue-on-error", "tip", f"{where} ignores its own failure",
                "`continue-on-error: true` makes a failing job look green, which hides real problems.",
                "Remove it, or keep it only for experimental matrix entries.", where)

        if "uses" in job:          # reusable workflow call: no runner or steps of its own
            ref = str(job["uses"])
            if "@" not in ref and not ref.startswith("./"):
                add("bad-uses", "error", f"Reusable workflow in {where} has no version",
                    f"`{ref}` needs `@<tag or sha>`.", "Add a version, e.g. `@v1`.", where)
            continue

        labels = _labels(job.get("runs-on"))
        if not job.get("runs-on"):
            add("no-runner", "error", f"{where} has no `runs-on`",
                "GitHub does not know what machine to run this job on.", "Add `runs-on: ubuntu-latest`.", where)
        for lb in labels:
            if lb in R.RETIRED_RUNNERS and R.RETIRED_RUNNERS[lb] <= today:
                add("retired-runner", "error", f"Runner `{lb}` no longer exists",
                    f"GitHub retired the `{lb}` image, so the job waits and then fails.",
                    "Switch to a current image, e.g. `ubuntu-24.04`, `macos-15`, `windows-2025`.", where)
            elif lb in R.DEPRECATED_RUNNERS and R.DEPRECATED_RUNNERS[lb] <= today:
                add("deprecated-runner", "warning", f"Runner `{lb}` is being retired",
                    f"GitHub has announced the end of `{lb}`; runs will start failing after its removal.",
                    "Move to `ubuntu-24.04` (or `ubuntu-latest`).", where)

        steps = job.get("steps")
        if not isinstance(steps, list) or not steps:
            add("no-steps", "error", f"{where} has no steps", "A job needs at least one step.",
                "Add `steps:` with at least one `run:` or `uses:`.", where)
            continue

        uses_all, runs = [], []
        container = bool(job.get("container"))
        for i, st in enumerate(steps, 1):
            sw = f"{where}, step {i}" + (f" ({st.get('name')})" if isinstance(st, dict) and st.get("name") else "")
            if not isinstance(st, dict):
                add("bad-step", "error", "Malformed step", "Each step must be a mapping with `run:` or `uses:`.",
                    "Write the step as `- run: ...` or `- uses: ...`.", sw)
                continue
            stats["n_steps"] += 1
            for k in st:
                if k not in STEP_KEYS:
                    add("unknown-key", "error", f"Unknown key `{k}` in a step",
                        "GitHub rejects workflows with unknown step keys (typo?).",
                        f"Allowed: {', '.join(sorted(STEP_KEYS))}.", sw)
            has_u, has_r = "uses" in st, "run" in st
            if has_u == has_r:
                add("bad-step", "error", "Step must have exactly one of `uses` or `run`",
                    "GitHub cannot tell what this step should do.", "Keep either `uses:` or `run:`.", sw)
                continue
            if has_u:
                stats["n_actions"] += 1
                ref = str(st["uses"]).strip()
                uses_all.append(ref)
                if ref.startswith(("./", "docker://")):
                    continue
                if "@" not in ref:
                    add("bad-uses", "error", f"`{ref}` has no version",
                        "An action must be pinned with `@<version>`; without it the workflow is invalid.",
                        f"Use e.g. `{ref}@v4`.", sw)
                    continue
                name, ver = ref.split("@", 1)
                name = "/".join(name.split("/")[:2]).lower()
                major = _major(ver)
                broken_majors, broken_on = R.BROKEN_ACTIONS.get(name, (set(), ""))
                if major is not None and major in broken_majors and broken_on <= today:
                    add("broken-action", "error", f"`{ref}` has been switched off",
                        f"GitHub shut down this version of {name}; the step fails immediately.",
                        f"Upgrade to the current major version of {name}.", sw)
                elif major is not None and name in R.OLD_NODE_ACTIONS and major <= R.OLD_NODE_ACTIONS[name]:
                    add("old-action", "warning", f"`{ref}` is outdated",
                        "This version was built for Node 12/16. Runners now force Node 24, so it may break.",
                        f"Upgrade {name} to its latest major version.", sw)
                if ver in ("main", "master", "HEAD", "latest"):
                    add("unpinned-action", "warning", f"`{ref}` follows a moving branch",
                        "Any change the action's author pushes lands in your pipeline unannounced.",
                        "Pin a release tag (or a commit SHA).", sw)
                w = st.get("with") or {}
                if isinstance(w, dict):
                    if w.get("cache") or name == "actions/cache":
                        stats["has_cache"] = 1
                    pv = w.get("python-version")
                    if isinstance(pv, float):
                        sev = "error" if str(pv) in ("3.1", "3.2") else "warning"
                        add("version-as-number", sev, f"python-version `{pv}` is read as a number",
                            "YAML turns 3.10 into 3.1, so the wrong (or no) Python is installed.",
                            f"Quote it: `python-version: \"{pv}\"`" + (" (you probably meant \"3.10\")." if sev == "error" else "."), sw)
                    for key, eol in (("python-version", ("2.7", "3.6", "3.7", "3.8")), ("node-version", ("12", "14", "16", "18"))):
                        v = w.get(key)
                        vals = [str(x) for x in v] if isinstance(v, list) else [str(v)] if v is not None else []
                        bad = [x for x in vals if x.split(".")[0] in eol or x in eol or ".".join(x.split(".")[:2]) in eol]
                        if bad:
                            add("eol-runtime", "warning", f"{key} {', '.join(bad)} is end-of-life",
                                "Old runtimes are being removed from runners and from setup actions, so installs start failing.",
                                "Move to a supported version (Python 3.10+, Node 20+).", sw)
            else:
                stats["n_run_steps"] += 1
                runs.append((str(st["run"]), sw))

        script = "\n".join(r for r, _ in runs)
        if re.search(R.TEST_CMDS, script):
            stats["has_tests"] = 1
        if runs and not container and not any(u.lower().startswith("actions/checkout@") for u in uses_all):
            needs_code = re.search(R.TEST_CMDS + "|" + R.INSTALL_CMDS + r"|\./|\bmake\b|docker build|\.py\b|\.sh\b", script)
            if needs_code:
                add("no-checkout", "warning", f"{where} never checks out the code",
                    "The job runs build or test commands, but the repository files are not on the runner yet.",
                    "Add `- uses: actions/checkout@v5` as the first step.", where)
        if not container:
            for pat, action, lang in R.TOOL_SETUP:
                if re.search(pat, script):
                    have = {u.split("@")[0].lower() for u in uses_all}
                    if action not in have and not (R.ALT_SETUP.get(action, set()) & have):
                        add("no-setup", "warning", f"{lang} is used but its version is not set up",
                            f"The job relies on whatever {lang} version the runner image ships, which changes without notice.",
                            f"Add `{action}` with an explicit version before using it.", where)
        if re.search(r"apt(-get)? install", script) and not re.search(r"apt(-get)? update", script):
            add("apt-no-update", "warning", "`apt-get install` without `apt-get update`",
                "The runner's package list is often out of date, so installs fail with 404 errors.",
                "Run `sudo apt-get update` first, in the same step.", where)
        if re.search(r"(curl|wget)[^\n|]*\|\s*(sudo\s+)?(ba|z)?sh\b", script):
            add("pipe-to-shell", "warning", "Downloads a script and runs it directly",
                "If the download fails or changes, the job breaks (and it is a security risk).",
                "Use a pinned setup action or download, verify, then run.", where)
        if re.search(r"::(set-env|add-path)\b", script):
            add("disabled-command", "error", "Uses `::set-env` / `::add-path`",
                "GitHub disabled these commands; the step fails.", "Write to `$GITHUB_ENV` / `$GITHUB_PATH` instead.", where)
        elif re.search(r"::(set-output|save-state)\b", script):
            add("deprecated-command", "warning", "Uses deprecated `::set-output`",
                "This old command is deprecated and can stop working.", "Write to `$GITHUB_OUTPUT` instead.", where)
        if re.search(r"\bnpm install\b", script):
            add("npm-install", "tip", "Uses `npm install` in CI",
                "`npm install` may pick different versions than your lockfile.", "Use `npm ci`.", where)
        if "timeout-minutes" not in job:
            add("no-timeout", "tip", f"{where} has no timeout",
                "A stuck job runs for 6 hours before GitHub stops it, wasting minutes.",
                "Add `timeout-minutes:` (e.g. 15-30).", where)
        if re.search(R.INSTALL_CMDS, script) and not stats["has_cache"]:
            add("no-cache", "tip", f"{where} installs dependencies without a cache",
                "Every run downloads everything again: slower, and download hiccups cause random failures.",
                "Turn on `cache:` in the setup action or use `actions/cache`.", where)

    if stats["max_matrix"] > 10:
        add("big-matrix", "warning", f"Large test matrix ({stats['max_matrix']} jobs)",
            "Each extra combination is another chance for one job to fail and turn the whole run red.",
            "Trim the matrix, or set `fail-fast: false` and mark experimental entries.")
    if jobs and stats["n_run_steps"] and not stats["has_tests"] and triggers & {"push", "pull_request"}:
        add("no-tests", "tip", "No tests are run",
            "The pipeline builds or deploys without running any tests, so bugs are only found later.",
            "Add a test step (e.g. `pytest`, `npm test`).")
    if jobs and not stats["has_permissions"]:
        add("no-permissions", "tip", "No `permissions:` set",
            "The job token gets broad default rights. Least privilege is the recommended practice.",
            "Add `permissions: contents: read` at the top.")
    if jobs and not stats["has_concurrency"] and triggers & {"push", "pull_request"}:
        add("no-concurrency", "tip", "No `concurrency:` group",
            "Several pushes in a row start overlapping runs that compete for resources.",
            "Add `concurrency: {group: ${{ github.workflow }}-${{ github.ref }}, cancel-in-progress: true}`.")

    if use_actionlint:
        al = _actionlint(text, F)
        stats["actionlint"] = al is not None
        F.extend(al or [])
    return F, stats


def check_workflow(text: str, use_actionlint: bool = True, as_of: str | None = None) -> dict:
    findings, stats = analyse(text, use_actionlint and not as_of, as_of)
    order = {"error": 0, "warning": 1, "tip": 2}
    findings.sort(key=lambda f: order[f.severity])
    score = min(100, sum(f.points for f in findings))
    n = {s: sum(f.severity == s for f in findings) for s in order}
    if n["error"]:
        verdict, headline = "WILL FAIL", f"{n['error']} problem(s) will stop this pipeline from running."
    elif score >= RISKY_AT:
        verdict, headline = "RISKY", f"No hard errors, but {n['warning']} common failure cause(s) found."
    else:
        verdict, headline = "LOOKS HEALTHY", "No errors and few risks found."
    return {
        "verdict": verdict, "risk_score": score, "headline": headline, "counts": n,
        "findings": [asdict(f) | {"points": f.points} for f in findings],
        "stats": stats, "method": "rule-based workflow check (no history used)",
    }


def rule_counts(findings: list[Finding]) -> dict:
    """Per-rule counts, used as model features in the evaluation."""
    out: dict = {}
    for f in findings:
        key = "actionlint" if f.rule.startswith("actionlint") else f.rule
        out[key] = out.get(key, 0) + 1
    return out

