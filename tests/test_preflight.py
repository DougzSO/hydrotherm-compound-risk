"""E23: verify_raw treats manifest entries outside raw_dir as out of scope (G1) and `--preflight` checks inputs without writing (G2)."""

import hashlib
import json
from pathlib import Path

import pytest

from craei.acquire import acquire_test as AT

REPO = Path(__file__).resolve().parents[1]


def _raw(tmp_path, entries):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.bin").write_bytes(b"abc")
    man = {"a": {"path": str(raw / "a.bin"), "sha256": hashlib.sha256(b"abc").hexdigest()}}
    man.update(entries)
    (raw / "manifest.json").write_text(json.dumps(man))
    return raw


def _repo(tmp_path, text=""):
    r = tmp_path / "repo"
    (r / "config").mkdir(parents=True, exist_ok=True)
    (r / "scripts").mkdir(exist_ok=True)
    (r / "config" / "pipeline.yaml").write_text("phases: []\n" + text)
    return r


OUT = {"dgeg_x": {"path": "C:/old/data/processed/dgeg_x.parquet", "sha256": "0" * 64}}


def test_g1a_entry_outside_raw_and_unreferenced_is_out_of_scope_and_does_not_fail(tmp_path):
    res = AT.verify_raw(_raw(tmp_path, OUT), log=lambda *_: None, repo=_repo(tmp_path))
    assert res["files_ok"] == 1 and [o["key"] for o in res["out_of_scope"]] == ["dgeg_x"]
    assert "E6" in res["out_of_scope"][0]["reason"]


def test_g1b_entry_inside_raw_missing_or_changed_fails(tmp_path):
    raw = _raw(tmp_path, {"b": {"path": str(tmp_path / "raw" / "b.bin"), "sha256": "1" * 64}})
    with pytest.raises(AT.AcquireTestError, match="missing"):
        AT.verify_raw(raw, log=lambda *_: None, repo=_repo(tmp_path))
    (raw / "b.bin").write_bytes(b"zzz")
    with pytest.raises(AT.AcquireTestError, match="sha256 differs"):
        AT.verify_raw(raw, log=lambda *_: None, repo=_repo(tmp_path))


def test_g1c_outside_entry_named_by_a_brazil_phase_or_script_fails_clearly(tmp_path):
    raw = _raw(tmp_path, OUT)
    with pytest.raises(AT.AcquireTestError, match="referenced by the Brazil pipeline.*dgeg_x in config/pipeline.yaml"):
        AT.verify_raw(raw, log=lambda *_: None, repo=_repo(tmp_path, "# raw:dgeg_x.parquet\n"))
    r = _repo(tmp_path)
    (r / "scripts" / "s.py").write_text("df = read('dgeg_x.parquet')\n")
    with pytest.raises(AT.AcquireTestError, match="dgeg_x in scripts/s.py"):
        AT.verify_raw(raw, log=lambda *_: None, repo=r)
    (r / "scripts" / "s.py").write_text("x = 'dgeg_xyz'\n")  # whole-word match only
    assert AT.verify_raw(raw, log=lambda *_: None, repo=r)["files_ok"] == 1


def test_real_repo_has_no_script_or_phase_naming_the_prt_entries():
    from craei.acquire.acquire_test import brazil_references

    assert brazil_references({"dgeg_hydro_generation": "x/dgeg_hydro_generation.parquet", "ren_iph": "x/ren_iph.parquet"}, REPO) == {}


def test_out_of_scope_entries_reach_the_run_report(tmp_path):
    import test_pipeline as tp  # noqa: F401
    from craei.pipeline import Context

    ctx = Context(repo=REPO, roots={}, path_keys={}, state_path=tmp_path / "s.json", config_files=[], iso="BRA")
    AT.run({"raw_dir": str(tmp_path / "raw"), "isimip_staging_dir": str(tmp_path / "st")},
           steps={"raw": lambda *a, **k: {"out_of_scope": [{"key": "k", "path": "p"}]}, "manual": lambda *a, **k: {}, "b12": lambda *a, **k: {},
                  "small": lambda *a, **k: {}, "whole": lambda *a, **k: {}}, log=lambda *_: None, notes=ctx.notes)
    assert ctx.notes["out_of_scope (E6)"] == [{"key": "k", "path": "p"}]
    from craei.run_report import RunReport

    r = RunReport(tmp_path / "rep", "BRA", "all")
    r.run["notes"] = ctx.notes
    r.finish("completed")
    assert "k -> p" in (tmp_path / "rep" / "RUN_REPORT.md").read_text()


# ---- G2: preflight ------------------------------------------------------------------------------------------------------
def test_preflight_roots_and_empty_checks(tmp_path):
    from craei import preflight as PF
    from craei.pipeline import Context

    ctx = Context(repo=tmp_path / "CRAEI_x", roots={}, path_keys={}, state_path=tmp_path / "s.json", config_files=[], iso="BRA")
    paths = {"data_root": str(tmp_path / "new"), "storage_root": str(tmp_path / "store")}
    (tmp_path / "new" / "t").mkdir(parents=True)
    ok = {"tables": tmp_path / "new" / "t"}
    assert PF.check_roots(ctx, paths, ok, lambda *_: None)["detail"].startswith("1 write roots")
    with pytest.raises(AT.AcquireTestError, match="outside data_root"):
        PF.check_roots(ctx, paths, {"tables": tmp_path / "elsewhere"}, lambda *_: None)
    with pytest.raises(AT.AcquireTestError, match="old tree"):
        PF.check_roots(ctx, {**paths, "data_root": str(tmp_path), "storage_root": str(tmp_path)}, {"t": tmp_path / "data" / "x"}, lambda *_: None)
    PF.check_empty(ok, lambda *_: None)
    (tmp_path / "new" / "t" / "f").write_text("1")
    with pytest.raises(AT.AcquireTestError, match="not empty"):
        PF.check_empty(ok, lambda *_: None)


def test_preflight_gadm_pin_and_declared_inputs(tmp_path):
    from craei import preflight as PF
    from craei.config import CONFIG_DIR
    from craei.pipeline import Context, load_phases

    pin = {p["token"]: p for p in __import__("yaml").safe_load((CONFIG_DIR / "pipeline.yaml").read_text())["pinned_inputs"]}["geo:gadm_brazil.gpkg"]
    (tmp_path / "geo").mkdir()
    ctx = Context(repo=REPO, roots={"geo": tmp_path / "g", "raw": tmp_path / "raw"}, path_keys={}, state_path=tmp_path / "s.json", config_files=[], iso="BRA")
    (tmp_path / "geo" / "gadm_brazil.gpkg").write_bytes(b"wrong")
    with pytest.raises(AT.AcquireTestError, match="!= pin"):
        PF.check_gadm_pin(ctx, {"geo_pinned_dir_readonly": str(tmp_path / "geo")}, lambda *_: None)
    with pytest.raises(AT.AcquireTestError, match="not found"):
        PF.check_gadm_pin(ctx, {"geo_pinned_dir_readonly": str(tmp_path / "none")}, lambda *_: None)
    assert pin["sha256"]
    (tmp_path / "raw").mkdir()
    phases = load_phases(CONFIG_DIR / "pipeline.yaml")
    with pytest.raises(AT.AcquireTestError, match="declared inputs unavailable"):  # an empty raw lacks the raw inputs
        PF.check_declared_inputs(ctx, phases, lambda *_: None)


def test_preflight_skips_the_empty_roots_check_only_for_a_resumption(tmp_path):
    from craei import preflight as PF
    from craei.pipeline import Context

    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "f").write_text("1")
    ctx = Context(repo=tmp_path, roots={}, path_keys={}, state_path=tmp_path / "s.json", config_files=[], iso="BRA")
    paths = {"data_root": str(tmp_path), "storage_root": str(tmp_path)}
    roots = {"tables": tmp_path / "t"}
    _, rep = PF.run(ctx, [], paths, roots, log=lambda *_: None)
    assert [r for r in rep if r["check"] == "output roots empty"][0]["ok"] is False
    _, rep = PF.run(ctx, [], paths, roots, log=lambda *_: None, resume=True)
    r = [r for r in rep if r["check"] == "output roots empty"][0]
    assert r["ok"] is True and "resumption" in r["detail"]


# ---- D200 E35: the run uses the code and the config of its own clone -------------------------------------------------------------
def _clone_ctx(tmp_path):
    from craei.pipeline import Context

    clone = tmp_path / "clone"
    (clone / "src" / "craei").mkdir(parents=True)
    (clone / "config").mkdir()
    (clone / "config" / "paths.local.yaml").write_text("a: 1\n")
    return clone, Context(repo=clone, roots={}, path_keys={}, state_path=tmp_path / "s.json", config_files=[], iso="BRA")


def test_clone_guard_passes_inside_and_fails_for_code_or_config_outside(tmp_path):
    from craei import preflight as PF

    clone, ctx = _clone_ctx(tmp_path)
    inside = clone / "src" / "craei" / "__init__.py"
    ok = PF.check_clone(ctx, lambda *_: None, craei_file=inside, config_dir=clone / "config", child_craei=str(inside))
    assert "clone's craei" in ok["detail"]
    other = tmp_path / "other"
    (other / "src" / "craei").mkdir(parents=True)
    (other / "config").mkdir()
    (other / "config" / "paths.local.yaml").write_text("a: 1\n")
    with pytest.raises(AT.AcquireTestError, match="craei imported from"):
        PF.check_clone(ctx, lambda *_: None, craei_file=other / "src" / "craei" / "__init__.py", config_dir=clone / "config", child_craei=str(clone / "src" / "craei" / "__init__.py"))
    with pytest.raises(AT.AcquireTestError, match="config in use"):
        PF.check_clone(ctx, lambda *_: None, craei_file=inside, config_dir=other / "config", child_craei=str(inside))
    with pytest.raises(AT.AcquireTestError, match="phase process would import"):
        PF.check_clone(ctx, lambda *_: None, craei_file=inside, config_dir=clone / "config", child_craei=str(other / "src" / "craei" / "__init__.py"))


def test_child_processes_get_the_clone_src_first_and_import_its_craei(tmp_path):
    import subprocess
    import sys

    from craei.pipeline import child_env

    env = child_env(REPO, "BRA")
    assert env["PYTHONPATH"].split(";" if sys.platform == "win32" else ":")[0] == str(REPO / "src") and env["CRAEI_COUNTRY"] == "BRA"
    out = subprocess.run([sys.executable, "-c", "import craei; print(craei.__file__)"], cwd=tmp_path, env=env, capture_output=True, text=True).stdout.strip()
    assert Path(out).resolve() == (REPO / "src" / "craei" / "__init__.py").resolve()


# ---- D200 E36: the EPE PDFs are a pinned, pre-acquired input of x9 ------------------------------------------------------------
def test_epe_pdfs_must_equal_the_pin_and_the_source_json(tmp_path):
    import yaml

    from craei import preflight as PF
    from craei.pipeline import Context

    d = tmp_path / "epe"
    d.mkdir()
    (d / "a.pdf").write_bytes(b"pdf-a")
    sha = hashlib.sha256(b"pdf-a").hexdigest()
    (d / "SOURCE.json").write_text(json.dumps({"files": {"a.pdf": {"sha256": sha}}}))
    repo = tmp_path / "repo"
    (repo / "config").mkdir(parents=True)
    (repo / "config" / "pipeline.yaml").write_text(yaml.safe_dump({"phases": [], "pinned_inputs": [{"token": "epe:a.pdf", "sha256": sha}]}))
    ctx = Context(repo=repo, roots={}, path_keys={}, state_path=tmp_path / "s.json", config_files=[], iso="BRA")
    assert "1 EPE PDFs" in PF.check_epe_pdfs(ctx, {"epe_reference_dir": str(d)}, lambda *_: None)["detail"]
    (d / "a.pdf").write_bytes(b"changed")
    with pytest.raises(AT.AcquireTestError, match="differs from the pin"):
        PF.check_epe_pdfs(ctx, {"epe_reference_dir": str(d)}, lambda *_: None)
    (d / "a.pdf").write_bytes(b"pdf-a")
    (d / "SOURCE.json").write_text(json.dumps({"files": {"a.pdf": {"sha256": "0" * 64}}}))
    with pytest.raises(AT.AcquireTestError, match="SOURCE.json"):
        PF.check_epe_pdfs(ctx, {"epe_reference_dir": str(d)}, lambda *_: None)
