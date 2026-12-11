"""Download the raw Mendeley dataset (bootstrap for an empty data store).

Used once by the retrain workflow when the GitHub-Releases DVC store does not hold the raw file yet.
The download is checked against the md5 recorded in data/external/final_research_dataset_MASTER.csv.dvc,
so the bootstrapped data is byte-identical to the version the pipeline was built on.

    python scripts/fetch_mendeley.py data/external/final_research_dataset_MASTER.csv
"""
from __future__ import annotations

import gzip
import hashlib
import shutil
import sys
from pathlib import Path

import requests
import yaml

DATASET = "mggwn7rj9f"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET}"
SEED = Path("data/seed")  # optional one-time seed: <name>.gz, the project's own copy of the raw file


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_md5(out: Path) -> str:
    meta = yaml.safe_load(Path(str(out) + ".dvc").read_text())
    return meta["outs"][0]["md5"]


def candidates(filename: str):
    """Yield download URLs for `filename`, newest dataset version first."""
    info = requests.get(API, timeout=60).json()
    latest = int(info.get("version") or 1)
    for v in range(latest, 0, -1):
        r = requests.get(f"{API}/files", params={"folder_id": "root", "version": v}, timeout=60)
        if not r.ok:
            continue
        for f in r.json():
            if f.get("filename") == filename:
                url = (f.get("content_details") or {}).get("download_url")
                if url:
                    yield v, url


def main():
    out = Path(sys.argv[1])
    want = expected_md5(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seed = SEED / (out.name + ".gz")
    if seed.exists():
        with gzip.open(seed, "rb") as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        if md5(out) == want:
            print(f"restored {out.name} from {seed}, md5 {want} verified")
            return
        out.unlink()
        print(f"{seed} does not match md5 {want}; trying Mendeley")
    for version, url in candidates(out.name):
        h = hashlib.md5()
        tmp = out.with_suffix(".part")
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    h.update(chunk)
        if h.hexdigest() == want:
            tmp.rename(out)
            print(f"downloaded {out.name} (Mendeley version {version}), md5 {want} verified")
            return
        print(f"version {version}: md5 {h.hexdigest()} != {want}, trying older version")
        tmp.unlink()
    sys.exit(f"could not find {out.name} with md5 {want} on Mendeley dataset {DATASET}")


if __name__ == "__main__":
    main()
