"""D200 E36, K2: every path key a phase script uses is classified (config/path_keys.yaml)."""

from pathlib import Path

import yaml
from test_storage import restore_env  # noqa: F401  (fixture)

from craei import path_keys as K

REPO = Path(__file__).resolve().parents[1]
PATHS = {k: f"/x/{k}" for k in ("processed_dir", "x_dir", "epe_reference_dir", "isimip_sets_dir", "raw_dir", "tmp_dir", "outputs_tables_dir", "data_root",
                                "outputs_dir", "gem_file", "isimip_global_cache_dir", "isimip_staging_dir", "gadm_bra_dir", "geo_pinned_dir_readonly")}


def test_every_key_used_by_a_phase_script_is_classified():
    res = K.scan(REPO, PATHS)
    assert res["unresolved"] == [], res["unresolved"]
    assert res["unused_classes"] == [], "stale entries in config/path_keys.yaml"


def test_unclassified_key_is_reported(tmp_path):
    repo = tmp_path
    (repo / "config").mkdir()
    (repo / "scripts").mkdir()
    (repo / "scripts" / "a.py").write_text('def f(paths):\n    return paths["epe_reference_dir"], paths.get("raw_dir")\n')
    (repo / "config" / "pipeline.yaml").write_text(yaml.safe_dump({"phases": [{"name": "a", "scripts": ["a.py"], "outputs": []}]}))
    (repo / "config" / "path_keys.yaml").write_text(yaml.safe_dump({"keys": {"raw_dir": {"kind": "declared_input", "covered_by": "raw:"}}}))
    res = K.scan(repo, PATHS)
    assert res["unresolved"] == [("epe_reference_dir", ["a"])]


def test_the_remaining_phases_read_the_epe_pdfs_only_through_the_key():
    text = (REPO / "scripts" / "x9_fleet_validation.py").read_text(encoding="utf-8")
    assert 'paths["epe_reference_dir"]' in text and "isimip_staging_dir" not in text
    pl = yaml.safe_load((REPO / "config" / "pipeline.yaml").read_text(encoding="utf-8"))
    x9 = [p for p in pl["phases"] if p["name"] == "x9"][0]
    for name in ("Anuario_2025_factsheet.pdf", "BEN_2025_Relatorio_Final.pdf", "BEN_Sintese_2026_PT.pdf", "SOURCE.json"):
        assert f"raw:../../CRAEI_staging/epe/{name}" in x9["inputs"]
    assert {p["token"] for p in pl["pinned_inputs"] if p["token"].startswith("epe:")} == {f"epe:{n}" for n in ("Anuario_2025_factsheet.pdf", "BEN_2025_Relatorio_Final.pdf", "BEN_Sintese_2026_PT.pdf")}


def test_epe_reference_dir_default(tmp_path, monkeypatch, restore_env):  # noqa: F811
    from test_isimip_sets_dir import _paths

    monkeypatch.setenv("SystemDrive", "Z:")
    raw = tmp_path / "old" / "CRAEI_raw_data" / "raw"
    assert Path(_paths(tmp_path, {"raw_dir_readonly": str(raw)})["epe_reference_dir"]) == tmp_path / "old" / "CRAEI_staging" / "epe"
