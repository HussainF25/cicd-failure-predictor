"""Reference data for the workflow health check: retired runners and outdated action versions.

Kept separate from the rule code so it is easy to update when GitHub retires something.
Last reviewed: December 2026 (GitHub changelog + endoflife.date/github-actions-runner-images).
"""
from __future__ import annotations

# Runner images GitHub has removed, with the date they stopped working. A job that asks for one waits for a
# runner that never comes and fails. Dates let the check be replayed "as of" an old run for a fair evaluation.
_RETIRED = {
    "ubuntu-16.04": "2021-09-20", "ubuntu-18.04": "2023-04-03", "ubuntu-20.04": "2025-04-15",
    "macos-10.15": "2022-08-30", "macos-11": "2024-06-28", "macos-12": "2024-12-03",
    "macos-13": "2025-12-04", "macos-14": "2026-11-02",
    "windows-2016": "2022-03-15", "windows-2019": "2025-06-30",
}
RETIRED_RUNNERS = dict(_RETIRED)
for _lb, _d in _RETIRED.items():
    if _lb.startswith("macos-1"):
        RETIRED_RUNNERS[f"{_lb}-large"] = RETIRED_RUNNERS[f"{_lb}-xlarge"] = _d
# Still works, but GitHub has announced its removal (date of the announcement / end of active support).
DEPRECATED_RUNNERS = {"ubuntu-22.04": "2026-09-17", "ubuntu-22.04-arm": "2026-09-17"}

# Action versions that GitHub has switched off: the step fails immediately. (versions, date switched off)
#   artifact v1-v3: shut down 30 Jan 2025.  cache v1-v2: legacy cache service shut down 1 Mar 2025.
BROKEN_ACTIONS = {
    "actions/upload-artifact": ({1, 2, 3}, "2025-01-30"),
    "actions/download-artifact": ({1, 2, 3}, "2025-01-30"),
    "actions/cache": ({1, 2}, "2025-03-01"),
}

# Major versions built for Node 12/16. Runners now force Node 24 (Node 20 was removed in Sep 2026),
# so these run on a runtime they were never tested on.
OLD_NODE_ACTIONS = {
    "actions/checkout": 3,          # v1-v3 are Node 12/16
    "actions/setup-node": 3,
    "actions/setup-python": 4,
    "actions/setup-java": 3,
    "actions/setup-go": 4,
    "actions/cache": 3,
    "actions/github-script": 6,
}

# Tools on the command line -> the setup action that pins their version.
TOOL_SETUP = [
    (r"\b(npm|npx|yarn|pnpm|node)\b", "actions/setup-node", "Node.js"),
    (r"\b(pip3?|pytest|python3?|poetry|tox|nox|uv)\b", "actions/setup-python", "Python"),
    (r"\bgo (build|test|vet|mod|run)\b", "actions/setup-go", "Go"),
    (r"\b(mvn|gradle|\./gradlew|\./mvnw|javac)\b", "actions/setup-java", "Java"),
    (r"\bdotnet\b", "actions/setup-dotnet", ".NET"),
    (r"\b(bundle|rake|ruby)\b", "ruby/setup-ruby", "Ruby"),
]
# Other setup actions that also provide a toolchain (so we do not raise a false alarm).
ALT_SETUP = {
    "actions/setup-python": {"astral-sh/setup-uv", "conda-incubator/setup-miniconda", "mamba-org/setup-micromamba",
                             "snok/install-poetry"},
    "actions/setup-node": {"pnpm/action-setup", "oven-sh/setup-bun", "volta-cli/action"},
    "actions/setup-java": {"gradle/actions/setup-gradle", "gradle/gradle-build-action"},
}

INSTALL_CMDS = r"\b(npm (ci|install|i)\b|yarn( install)?\s*$|pnpm install|pip3? install|poetry install|uv sync|" \
               r"bundle install|mvn |gradle|go mod download|cargo (build|test))"
TEST_CMDS = r"\b(pytest|tox|nox|unittest|npm (run )?test|yarn test|pnpm test|jest|vitest|mocha|go test|" \
            r"mvn (-\S+ )*(test|verify|package|install)|gradle\w* (test|check|build)|cargo test|dotnet test|" \
            r"rspec|rake test|make (test|check)|ctest|phpunit)"
