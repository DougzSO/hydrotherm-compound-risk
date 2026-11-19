"""D200 E34: the root of the pre-acquired ISIMIP sets comes from load_paths, like the input declared in pipeline.yaml."""

from pathlib import Path

import yaml

from craei import config, storage
from test_storage import restore_env  # noqa: F401  (fixture)


def _paths(tmp_path, extra=None):
    cfg = tmp_path / "config"
    cfg.mkdir()
    base = {"data_root": str(tmp_path / "d"), "storage_root": str(tmp_path / "s"), "interim_dir": str(tmp_path / "i"), "processed_dir": str(tmp_path / "p"),
            "outputs_dir": str(tmp_path / "o")}
    (cfg / "paths.local.yaml").write_text(yaml.safe_dump({**base, **(extra or {})}))
    return config.load_paths(cfg)


def test_default_is_raw_dir_up_two_then_craei_isimip(tmp_path, monkeypatch, restore_env):  # noqa: F811
    monkeypatch.setenv("SystemDrive", "Z:")
    raw = tmp_path / "old" / "CRAEI_raw_data" / "raw"
    paths = _paths(tmp_path, {"raw_dir_readonly": str(raw)})
    assert Path(paths["isimip_sets_dir"]) == tmp_path / "old" / "CRAEI_isimip"
    assert (raw / ".." / ".." / "CRAEI_isimip").resolve() == Path(paths["isimip_sets_dir"]).resolve()


def test_derived_raw_dir_gives_the_old_location_under_storage_root(tmp_path, monkeypatch, restore_env):  # noqa: F811
    monkeypatch.setenv("SystemDrive", "Z:")
    paths = _paths(tmp_path)
    assert Path(paths["isimip_sets_dir"]) == tmp_path / "s" / "CRAEI_isimip"


def test_readonly_key_overrides_and_is_not_a_writer_root(tmp_path, monkeypatch, restore_env):  # noqa: F811
    monkeypatch.setenv("SystemDrive", "Z:")
    target = tmp_path / "elsewhere" / "CRAEI_isimip"
    paths = _paths(tmp_path, {"isimip_sets_dir_readonly": str(target)})
    assert Path(paths["isimip_sets_dir"]) == target
    try:
        storage.assert_heavy_path(target / "x.nc")
        refused = False
    except Exception:
        refused = True
    assert refused


def test_the_five_scripts_use_the_key():
    repo = Path(__file__).resolve().parents[1]
    for name in ("x1_sri", "x1b_gates", "x7_gates", "x7_trigger", "x8_sensitivities"):
        text = (repo / "scripts" / f"{name}.py").read_text(encoding="utf-8")
        assert 'paths["isimip_sets_dir"]' in text and "storage_root" not in text, name
