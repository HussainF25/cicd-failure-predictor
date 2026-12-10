"""The GitHub-Releases data store used by the retrain workflow: DVC objects round-trip through release assets."""
import importlib.util
import shutil
import tarfile
from pathlib import Path

spec = importlib.util.spec_from_file_location("mlops_store", Path(__file__).resolve().parents[1] / "scripts/mlops_store.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)


class FakeReleases:
    def __init__(self, store: Path):
        self.store, self.rel = store, None

    def release(self, create):
        if self.rel is None and create:
            self.rel = {"id": 1}
            self.store.mkdir()
        return self.rel

    def assets(self, rel):
        return {p.name: {"name": p.name, "path": p} for p in self.store.iterdir()}

    def download(self, asset, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(asset["path"], dest)

    def upload(self, rel, path, name):
        shutil.copy(path, self.store / name)

    def delete(self, asset):
        asset["path"].unlink()


def test_asset_names_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "STORE", tmp_path / ".dvc-store")
    for rel in ["files/md5/a2/6d6eae7f8c1d372df373bf20565003", "files/md5/30/e00ecf6bfe39bd2dbdd45b1148d5eb.dir"]:
        p = ms.STORE / rel
        assert "/" not in ms.asset_name(p)
        assert ms.asset_path(ms.asset_name(p)) == p


def test_push_then_pull_restores_data_and_registry(tmp_path, monkeypatch):
    remote = tmp_path / "release"
    gh = FakeReleases(remote)
    a, b = tmp_path / "a", tmp_path / "b"
    for root in (a, b):
        (root / "reports").mkdir(parents=True)
    obj = a / ".dvc-store/files/md5/ab/cdef0123"
    obj.parent.mkdir(parents=True)
    obj.write_text("data v1")
    (a / "mlflow.db").write_text("registry")
    (a / "reports/decisions.jsonl").write_text('{"decision": "rejected"}\n')

    monkeypatch.setattr(ms, "ROOT", a)
    monkeypatch.setattr(ms, "STORE", a / ".dvc-store")
    ms.push(gh)
    assert {"dvc-md5-ab-cdef0123", ms.STATE} <= set(gh.assets(gh.rel))
    ms.push(gh)  # idempotent: objects are not uploaded twice, state is replaced
    assert len(list(remote.iterdir())) == 2

    monkeypatch.setattr(ms, "ROOT", b)
    monkeypatch.setattr(ms, "STORE", b / ".dvc-store")
    ms.pull(gh)
    assert (b / ".dvc-store/files/md5/ab/cdef0123").read_text() == "data v1"
    assert (b / "mlflow.db").read_text() == "registry"
    assert "rejected" in (b / "reports/decisions.jsonl").read_text()
    with tarfile.open(b / ms.STATE) as t:
        assert "mlflow.db" in t.getnames()
