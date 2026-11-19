"""geo_pinned_dir_readonly: the pinned GADM layer is copied into an empty geo root only when its sha256 equals the pin."""
import hashlib
import importlib.util
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("geo_base_t", REPO / "scripts" / "geo_base.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_pinned_copy_checks_sha_and_never_overwrites(tmp_path, monkeypatch):
    g = load()
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "pipeline.yaml").write_text(yaml.safe_dump({"pinned_inputs": [{"token": "geo:gadm_brazil.gpkg", "sha256": hashlib.sha256(b"ok").hexdigest(), "date": "d"}]}))
    monkeypatch.setattr(g, "CONFIG_DIR", cfg)
    src, out = tmp_path / "src", tmp_path / "geo"
    src.mkdir()
    out.mkdir()
    (src / "gadm_brazil.gpkg").write_bytes(b"bad")
    with pytest.raises(SystemExit, match="not copied"):
        g.place_pinned_gadm(out, src)
    assert not (out / "gadm_brazil.gpkg").exists()
    (src / "gadm_brazil.gpkg").write_bytes(b"ok")
    assert g.place_pinned_gadm(out, src) is True
    assert (out / "gadm_brazil.gpkg").read_bytes() == b"ok"
    (out / "gadm_brazil.gpkg").write_bytes(b"mine")
    assert g.place_pinned_gadm(out, src) is False and (out / "gadm_brazil.gpkg").read_bytes() == b"mine"
    assert g.place_pinned_gadm(out, None) is False
