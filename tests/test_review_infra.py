import io
from pathlib import Path

import pandas as pd
import pytest

from craei import storage
from craei.manifest import Manifest
from craei.review import download, tables


class _Resp(io.BytesIO):
    def __init__(self, data, length=None):
        super().__init__(data)
        self.headers = {} if length is None else {"Content-Length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def root(tmp_path):
    storage.set_allowed_roots([tmp_path])
    yield tmp_path
    storage.set_allowed_roots(None)


def test_fallback_url_manifest_hash_and_date(root):
    def opener(url, timeout):
        if "bad" in url:
            raise OSError("404")
        return _Resp(b"abc")

    m = Manifest(root / "m.json")
    e = download.fetch("k", ["http://bad/x", "http://ok/x"], root / "f.csv", m, opener=opener)
    assert e["url"] == "http://ok/x" and len(e["sha256"]) == 64 and e["accessed_at"]
    assert e["tried"] and "bad" in e["tried"][0]
    assert not (root / "f.csv.part").exists()


def test_size_limit_refused_before_writing(root):
    m = Manifest(root / "m.json")
    with pytest.raises(download.SizeLimitError):
        download.fetch("k", ["http://ok/x"], root / "f.bin", m, max_bytes=10, opener=lambda u, timeout: _Resp(b"x", length=11))
    assert not (root / "f.bin").exists()


def test_write_outside_storage_refused(root, tmp_path_factory):
    other = tmp_path_factory.mktemp("elsewhere")
    with pytest.raises(storage.StorageGuardError):
        download.fetch("k", ["http://ok/x"], other / "f", Manifest(root / "m.json"), opener=lambda u, timeout: _Resp(b"a"))


def test_all_urls_fail(root):
    def opener(url, timeout):
        raise OSError("down")

    with pytest.raises(OSError, match="all URLs failed"):
        download.fetch("k", ["http://a", "http://b"], root / "f", Manifest(root / "m.json"), opener=opener)


def test_review_table_status_empty_and_v0_collision(tmp_path):
    paths = {"outputs_review_dir": str(tmp_path / "review"), "outputs_tables_dir": str(tmp_path / "tables")}
    Path(paths["outputs_review_dir"]).mkdir()
    Path(paths["outputs_tables_dir"]).mkdir()
    out = tables.write_review_table(pd.DataFrame({"a": [1]}), "block_a", paths)
    assert pd.read_csv(out)["status"].iloc[0] == "exploratory_posthoc"
    assert b"\r" not in out.read_bytes()
    with pytest.raises(ValueError):
        tables.write_review_table(pd.DataFrame(), "block_b", paths)
    (Path(paths["outputs_tables_dir"]) / "validation.csv").write_text("x")
    with pytest.raises(FileExistsError):
        tables.write_review_table(pd.DataFrame({"a": [1]}), "validation", paths)


def test_load_paths_exposes_review_dirs():
    from craei.config import OUTPUTS_SUBDIRS

    assert "review" in OUTPUTS_SUBDIRS and "review_dir" in storage.LAYOUT
