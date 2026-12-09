import os
import tempfile
import uuid
from pathlib import Path

import pytest
import yaml

from craei import storage
from craei.acquire import isimip
from craei.config import CONFIG_DIR, load_paths
from craei.manifest import Manifest

HEAVY_KEYS = ("raw_dir", "isimip_global_cache_dir", "isimip_staging_dir", "tmp_dir", "x_dir", "review_dir")


def _write_cfg(tmp_path: Path, storage_root: str, extra: dict | None = None) -> Path:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    base = {"data_root": str(tmp_path / "d"), "storage_root": storage_root, "interim_dir": str(tmp_path / "i"), "processed_dir": str(tmp_path / "p"), "outputs_dir": str(tmp_path / "o")}
    base.update(extra or {})
    (cfg / "paths.local.yaml").write_text(yaml.safe_dump(base))
    return cfg


@pytest.fixture
def restore_env():
    saved = {k: os.environ.get(k) for k in ("TMP", "TEMP", "TMPDIR")}
    tmpdir, allowed = tempfile.tempdir, storage._allowed
    yield
    for k, v in saved.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    tempfile.tempdir = tmpdir
    storage.set_allowed_roots(allowed)


def test_one_key_derives_five_directories_and_tmp(tmp_path, monkeypatch, restore_env):
    monkeypatch.setenv("SystemDrive", "Z:")  # tmp_path is a "non-system" location for this check
    paths = load_paths(_write_cfg(tmp_path, str(tmp_path / "store")))
    for key in HEAVY_KEYS:
        assert Path(paths[key]).is_relative_to(tmp_path / "store")
    assert os.environ["TMP"] == os.environ["TEMP"] == os.environ["TMPDIR"] == paths["tmp_dir"]
    assert tempfile.gettempdir() == paths["tmp_dir"]


def test_legacy_keys_are_rejected(tmp_path, monkeypatch, restore_env):
    monkeypatch.setenv("SystemDrive", "Z:")
    with pytest.raises(ValueError, match="derived from storage_root"):
        load_paths(_write_cfg(tmp_path, str(tmp_path / "store"), {"raw_dir": "C:/raw"}))


def test_storage_root_on_system_drive_is_refused(tmp_path, monkeypatch, restore_env):
    drive = Path(tmp_path).drive
    if not drive:
        pytest.skip("no drive letters on this platform")
    monkeypatch.setenv("SystemDrive", drive)
    with pytest.raises(storage.StorageGuardError):
        load_paths(_write_cfg(tmp_path, str(tmp_path / "store")))


def test_guard_allows_inside_and_refuses_outside(tmp_path, tmp_path_factory):
    inside = tmp_path / "x" / "f.nc"
    assert storage.assert_heavy_path(inside) == inside
    with pytest.raises(storage.StorageGuardError):
        storage.assert_heavy_path(tmp_path_factory.getbasetemp().parent / "elsewhere" / "f.nc")


def test_writers_refuse_a_forbidden_path(tmp_path):
    storage.set_allowed_roots([tmp_path / "allowed"])
    with pytest.raises(storage.StorageGuardError):
        isimip._check_free_space(tmp_path / "forbidden")
    with pytest.raises(storage.StorageGuardError):
        isimip.download_global_file(tmp_path / "forbidden", "a/b.nc")
    with pytest.raises(storage.StorageGuardError):
        Manifest(tmp_path / "forbidden" / "manifest.json").save()
    assert not (tmp_path / "forbidden").exists()


def test_paths_example_does_not_set_derived_keys():
    example = yaml.safe_load((CONFIG_DIR / "paths.example.yaml").read_text())
    assert "storage_root" in example and not set(HEAVY_KEYS) & example.keys()


def test_heavy_dirs_sentinel_in_a_temporary_root_and_forbidden_system_drive_write(tmp_path, monkeypatch, restore_env):
    """A sentinel is written in each heavy directory of a temporary storage root (never in the real raw_dir, which may be read only)."""
    monkeypatch.setenv("SystemDrive", "Z:")  # tmp_path is a "non-system" location for the guard
    paths = load_paths(_write_cfg(tmp_path, str(tmp_path / "store")))
    for key in HEAVY_KEYS:
        d = Path(paths[key])
        assert d.is_relative_to(tmp_path / "store")
        d.mkdir(parents=True, exist_ok=True)
        sentinel = d / f"_sentinel_{uuid.uuid4().hex}.tmp"
        storage.assert_heavy_path(sentinel)
        sentinel.write_text("x")
        assert sentinel.exists()
        sentinel.unlink()
        assert not sentinel.exists()
    monkeypatch.undo()  # back to the real system drive: a write there is refused
    system = Path(storage.system_drive() + os.sep) / "CRAEI_forbidden" / "f.nc"
    with pytest.raises(storage.StorageGuardError):
        storage.assert_heavy_path(system)
    with pytest.raises(storage.StorageGuardError):
        isimip._check_free_space(system.parent)
    assert not system.parent.exists()


def test_readonly_raw_and_cache_replace_the_derived_dirs_and_refuse_writes(tmp_path, monkeypatch, restore_env):
    monkeypatch.setenv("SystemDrive", "Z:")
    old = tmp_path / "old"
    extra = {"raw_dir_readonly": str(old / "raw"), "isimip_global_cache_dir_readonly": str(old / "cache")}
    paths = load_paths(_write_cfg(tmp_path, str(tmp_path / "new"), extra))
    assert paths["raw_dir"] == str(old / "raw") and paths["isimip_global_cache_dir"] == str(old / "cache")
    assert Path(paths["x_dir"]).is_relative_to(tmp_path / "new") and Path(paths["isimip_staging_dir"]).is_relative_to(tmp_path / "new")
    storage.assert_heavy_path(Path(paths["x_dir"]) / "f.parquet")  # writable root
    with pytest.raises(storage.StorageGuardError):
        storage.assert_heavy_path(old / "raw" / "f.nc")  # read-only: guarded writes are refused
    with pytest.raises(storage.StorageGuardError):
        storage.assert_heavy_path(old / "cache" / "f.nc")
