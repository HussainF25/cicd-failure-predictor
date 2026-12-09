"""Classify changed file paths into categories used as features."""
from __future__ import annotations

DEP_FILES = {
    "requirements.txt", "pyproject.toml", "poetry.lock", "pipfile", "pipfile.lock", "setup.py",
    "setup.cfg", "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    "go.mod", "go.sum", "cargo.toml", "cargo.lock", "pom.xml", "build.gradle", "gemfile",
    "gemfile.lock", "composer.json", "composer.lock", "environment.yml", "uv.lock",
}
DOC_EXT = (".md", ".rst", ".txt", ".adoc")
SRC_EXT = (".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".kt", ".c", ".cc",
           ".cpp", ".h", ".hpp", ".rb", ".php", ".cs", ".scala", ".swift")


def categorize(path: str) -> str:
    p = path.lower()
    name = p.rsplit("/", 1)[-1]
    if p.startswith(".github/") or name in {".travis.yml", ".gitlab-ci.yml", "jenkinsfile",
                                            "dockerfile", "tox.ini", "noxfile.py", "makefile"}:
        return "ci"
    if name in DEP_FILES:
        return "dep"
    if "test" in p or "spec" in name:
        return "test"
    if p.startswith("docs/") or p.endswith(DOC_EXT):
        return "docs"
    if p.endswith(SRC_EXT):
        return "src"
    return "other"


def count_categories(paths: list[str]) -> dict[str, int]:
    counts = {"n_src_files": 0, "n_test_files": 0, "n_docs_files": 0, "n_ci_files": 0, "n_dep_files": 0}
    for p in paths:
        c = categorize(p)
        key = {"src": "n_src_files", "test": "n_test_files", "docs": "n_docs_files",
               "ci": "n_ci_files", "dep": "n_dep_files"}.get(c)
        if key:
            counts[key] += 1
    return counts


def cause_from_step(step_name: str) -> str:
    """Rule-based labeler: map the name of the failed CI step/job to a failure cause."""
    s = step_name.lower()
    if any(k in s for k in ("lint", "format", "flake8", "ruff", "eslint", "black", "mypy", "prettier", "style")):
        return "lint"
    if any(k in s for k in ("install", "dependenc", "setup python", "setup node", "pip", "npm ci", "restore", "cache")):
        return "dependency"
    if any(k in s for k in ("test", "pytest", "jest", "spec", "coverage", "e2e")):
        return "tests"
    if any(k in s for k in ("build", "compile", "make", "package", "bundle", "tsc")):
        return "build"
    return "infra"
