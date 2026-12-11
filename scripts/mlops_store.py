"""GitHub Releases as the remote storage for the MLOps loop (no extra account needed).

Two things live as assets of one GitHub release (tag `mlops-store`):

* the DVC remote: the repo's DVC remote is the local folder `.dvc-store/` (see .dvc/config). Each
  content-addressed file `files/md5/ab/cdef...` is one release asset named `dvc-md5-ab-cdef...`.
  `pull` downloads them into `.dvc-store/` so `dvc pull` works; `push` uploads what `dvc push` added.
  Files are immutable (named by hash), so existing assets are never overwritten.
* `mlops-state.tar.gz`: the MLflow tracking + model registry database (mlflow.db) and the decision logs
  (reports/decisions.jsonl, reports/feedback_loop/history.jsonl), so the registry keeps its version
  numbers and history across scheduled runs. Replaced on every push.

    python scripts/mlops_store.py pull            # before `dvc pull`
    python scripts/mlops_store.py push            # after `dvc push`
    python scripts/mlops_store.py seed-registry  # register the current production model as v1 champion

Needs GITHUB_TOKEN (contents: write) and GITHUB_REPOSITORY (owner/name); both are set in GitHub Actions.
"""
from __future__ import annotations

import argparse
import os
import sys
import tarfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / ".dvc-store"
TAG = "mlops-store"
STATE = "mlops-state.tar.gz"
STATE_FILES = ["mlflow.db", "reports/decisions.jsonl", "reports/feedback_loop/history.jsonl"]
API = "https://api.github.com"


class Releases:
    def __init__(self):
        self.repo = os.environ["GITHUB_REPOSITORY"]
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
                               "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"})

    def release(self, create: bool) -> dict | None:
        r = self.s.get(f"{API}/repos/{self.repo}/releases/tags/{TAG}", timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code != 404:
            r.raise_for_status()
        if not create:
            return None
        r = self.s.post(f"{API}/repos/{self.repo}/releases", timeout=30, json={
            "tag_name": TAG, "name": "MLOps data store (DVC remote + model registry)", "prerelease": True,
            "body": "Storage for the automated retraining loop: DVC-versioned data (assets `dvc-md5-*`, named by "
                    "content hash) and the MLflow tracking/registry database (`mlops-state.tar.gz`). "
                    "Written by `.github/workflows/retrain.yml` via `scripts/mlops_store.py`. Do not delete."})
        r.raise_for_status()
        return r.json()

    def assets(self, rel: dict) -> dict[str, dict]:
        out, page = {}, 1
        while True:
            r = self.s.get(f"{API}/repos/{self.repo}/releases/{rel['id']}/assets",
                           params={"per_page": 100, "page": page}, timeout=30)
            r.raise_for_status()
            batch = r.json()
            out |= {a["name"]: a for a in batch}
            if len(batch) < 100:
                return out
            page += 1

    def download(self, asset: dict, dest: Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self.s.get(asset["url"], headers={"Accept": "application/octet-stream"}, stream=True, timeout=300) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)

    def upload(self, rel: dict, path: Path, name: str):
        url = rel["upload_url"].split("{")[0]
        with open(path, "rb") as f:
            r = self.s.post(url, params={"name": name}, data=f, timeout=900,
                            headers={"Content-Type": "application/octet-stream"})
        r.raise_for_status()

    def delete(self, asset: dict):
        self.s.delete(f"{API}/repos/{self.repo}/releases/assets/{asset['id']}", timeout=30).raise_for_status()


def asset_name(p: Path) -> str:
    return "dvc-" + "-".join(p.relative_to(STORE / "files").parts)


def asset_path(name: str) -> Path:
    return STORE / "files" / Path(*name.removeprefix("dvc-").split("-"))


def pull(gh: Releases):
    rel = gh.release(create=False)
    if rel is None:
        print(f"no release '{TAG}' yet: nothing to pull")
        return
    assets = gh.assets(rel)
    n = 0
    for name, a in assets.items():
        if name.startswith("dvc-") and not asset_path(name).exists():
            gh.download(a, asset_path(name))
            n += 1
    print(f"pulled {n} DVC objects into {STORE.relative_to(ROOT)}/")
    # manual bootstrap: the raw dataset may also be attached to the release by hand under its own name
    raw = ROOT / "data" / "external" / "final_research_dataset_MASTER.csv"
    if raw.name in assets and not raw.exists():
        gh.download(assets[raw.name], raw)
        print(f"downloaded {raw.name} from the release")
    if STATE in assets:
        tgz = ROOT / STATE
        gh.download(assets[STATE], tgz)
        with tarfile.open(tgz) as t:
            t.extractall(ROOT, filter="data")
        print(f"restored {STATE}: {', '.join(m for m in STATE_FILES if (ROOT / m).exists())}")


def push(gh: Releases):
    rel = gh.release(create=True)
    assets = gh.assets(rel)
    n = 0
    for p in sorted(STORE.rglob("*")) if STORE.exists() else []:
        if p.is_file() and not p.name.endswith(".part") and asset_name(p) not in assets:
            gh.upload(rel, p, asset_name(p))
            n += 1
    print(f"pushed {n} new DVC objects")
    tgz = ROOT / STATE
    with tarfile.open(tgz, "w:gz") as t:
        for m in STATE_FILES:
            if (ROOT / m).exists():
                t.add(ROOT / m, arcname=m)
    if STATE in assets:
        gh.delete(assets[STATE])
    gh.upload(rel, tgz, STATE)
    print(f"pushed {STATE}")


def seed_registry():
    """Register the model currently in models/production as version 1 'champion' if the registry is empty,
    so the first automated retrain is compared against it and becomes version 2."""
    import mlflow

    from cicd_predictor.config import PRODUCTION_DIR, params
    from cicd_predictor.model import ModelBundle
    from cicd_predictor.train import setup_mlflow

    cfg = setup_mlflow()
    client = mlflow.MlflowClient()
    name = cfg["registered_model"]
    if client.search_registered_models(filter_string=f"name='{name}'"):
        print("registry already has", name)
        return
    prod = ModelBundle.load(PRODUCTION_DIR)
    md = prod.metadata
    with mlflow.start_run(run_name="production-baseline"):
        mlflow.set_tags({"trigger": "seed", "data_version": md.get("data_version"), "best_model": md.get("model_name")})
        mlflow.log_params({"model": md.get("model_name"), "threshold": prod.threshold, "n_train": md.get("n_train")})
        mlflow.log_metrics({k: v for k, v in md.get("metrics", {}).items() if isinstance(v, float)})
        info = mlflow.sklearn.log_model(prod.model, name="model", registered_model_name=name,
                                        serialization_format="cloudpickle")
    v = info.registered_model_version
    client.set_registered_model_alias(name, "champion", v)
    client.set_model_version_tag(name, v, "gate_decision", "promoted")
    client.set_model_version_tag(name, v, "gate_reason", "initial production model (Random Forest)")
    print(f"registered production {md.get('model_name')} as {name} v{v} (alias champion); params gate={params()['gate']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pull", "push", "seed-registry"])
    a = ap.parse_args()
    if a.cmd == "seed-registry":
        seed_registry()
    else:
        for k in ("GITHUB_TOKEN", "GITHUB_REPOSITORY"):
            if not os.environ.get(k):
                sys.exit(f"{k} is not set")
        (pull if a.cmd == "pull" else push)(Releases())


if __name__ == "__main__":
    main()
