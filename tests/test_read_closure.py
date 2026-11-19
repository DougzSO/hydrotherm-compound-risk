"""D200 E25: no phase script reads a CSV or parquet that nothing produces (the failure that stopped the first rerun in w4)."""

from pathlib import Path

import pytest
import yaml

from craei import read_closure as R

REPO = Path(__file__).resolve().parents[1]


def _mini(tmp_path, scripts, phases, allow=()):
    (tmp_path / "config").mkdir(parents=True, exist_ok=True)
    (tmp_path / "scripts").mkdir(exist_ok=True)
    (tmp_path / "config" / "pipeline.yaml").write_text(yaml.safe_dump({"phases": phases}))
    (tmp_path / "config" / "sources.yaml").write_text(yaml.safe_dump({"sources": {"s": {"filename": "gem.xlsx", "x": "raw_in.csv"}}}))
    (tmp_path / "config" / "read_closure_allow.yaml").write_text(yaml.safe_dump({"allow": list(allow)}))
    for n, t in scripts.items():
        (tmp_path / "scripts" / n).write_text(t)
    return tmp_path


def test_real_repo_has_zero_unresolved_reads():
    r = R.check(REPO)
    assert r["unresolved"] == [], r["unresolved"]
    assert r["n_reads"] > 400 and r["by_rule"]["declared"] > 400
    assert r["allow_unused"] == [], "stale allowlist entries: " + ", ".join(r["allow_unused"])


def test_the_w4h_failure_is_caught_when_the_producer_is_not_declared(tmp_path):
    """w4h reads w4grev_*.csv; with the producer left out of the phase (the archived w4g_rev) the closure reports it."""
    repo = _mini(tmp_path, {"h.py": 'import pandas as pd\nref = pd.read_csv(tab / "w4grev_drought_level_classes.csv")\n'},
                 [{"name": "w4", "scripts": ["h.py"], "outputs": ["tables:w4h_coexposure.csv"]}])
    assert R.check(repo)["unresolved"] == [("w4", "h.py", "w4grev_drought_level_classes.csv")]
    # producer declared in the same phase: resolved
    repo = _mini(tmp_path, {"h.py": 'x = "w4grev_drought_level_classes.csv"\n'},
                 [{"name": "w4", "scripts": ["h.py"], "outputs": ["tables:w4grev_drought_level_classes.csv"]}])
    assert R.check(repo)["unresolved"] == []


def test_order_matters_a_later_phase_output_does_not_count(tmp_path):
    ph = [{"name": "a", "scripts": ["a.py"], "outputs": []}, {"name": "b", "scripts": ["b.py"], "outputs": ["tables:late.csv"]}]
    repo = _mini(tmp_path, {"a.py": 'x = "late.csv"\n', "b.py": "pass\n"}, ph)
    assert R.check(repo)["unresolved"] == [("a", "a.py", "late.csv")]


def test_raw_versioned_and_allowlisted_names_resolve_and_fragments_are_ignored(tmp_path):
    ph = [{"name": "a", "scripts": ["a.py"], "outputs": []}, {"name": "b", "scripts": ["b.py"], "outputs": []}]
    repo = _mini(tmp_path, {"a.py": 'a = "raw_in.csv"\nb = "ver.csv"\nc = "_fit.csv"\nd = f"{p}_x.csv"\ne = "heavy.parquet"\n', "b.py": "pass\n"}, ph,
                 allow=[{"name": "heavy.parquet", "producer": "b", "reason": "later"}])
    (repo / "docs").mkdir()
    (repo / "docs" / "ver.csv").write_text("1")
    assert R.check(repo)["unresolved"] == [("a", "a.py", "heavy.parquet")]  # producer b is later than reader a
    allow = [{"name": "heavy.parquet", "producer": "a", "reason": "same phase"}]
    repo = _mini(tmp_path, {"a.py": 'a = "raw_in.csv"\nb = "ver.csv"\ne = "heavy.parquet"\n', "b.py": "pass\n"}, ph, allow=allow)
    r = R.check(repo)
    assert r["unresolved"] == [] and r["by_rule"] == {"declared": 0, "raw": 1, "versioned": 1, "allowlist": 1}


def test_watch_files_are_not_scripts_of_the_phase(tmp_path):
    repo = _mini(tmp_path, {"a.py": "pass\n", "w.py": 'x = "never_run.csv"\n'}, [{"name": "a", "scripts": ["a.py"], "watch": ["w.py"], "outputs": []}])
    assert R.check(repo)["unresolved"] == []


def test_preflight_reports_the_closure(tmp_path):
    from craei import preflight as PF
    from craei.pipeline import Context

    ctx = Context(repo=REPO, roots={}, path_keys={}, state_path=tmp_path / "s.json", config_files=[], iso="BRA")
    assert "0 unresolved" in PF.check_read_closure(ctx, lambda *_: None)["detail"]
    bad = _mini(tmp_path / "r", {"a.py": 'x = "orphan.csv"\n'}, [{"name": "a", "scripts": ["a.py"], "outputs": []}])
    ctx2 = Context(repo=bad, roots={}, path_keys={}, state_path=tmp_path / "s.json", config_files=[], iso="BRA")
    with pytest.raises(Exception, match="no producer"):
        PF.check_read_closure(ctx2, lambda *_: None)


# ---- hidden patterns (b), (c), (e) of docs/audits/HIDDEN_DEPENDENCIES_SCAN.md --------------------------------------------------
def _hidden(tmp_path, script, allow=None):
    repo = _mini(tmp_path, {"a.py": script}, [{"name": "a", "scripts": ["a.py"], "outputs": []}])
    if allow:
        (repo / "config" / "read_closure_allow.yaml").write_text(yaml.safe_dump({"allow": [], **allow}))
    return R.check(repo)["hidden_unresolved"]


def test_real_repo_has_no_hidden_pattern():
    r = R.check(REPO)
    assert r["hidden_unresolved"] == [], r["hidden_unresolved"]
    assert r["indirect_allow_unused"] == [], "stale indirect_reads entries"
    assert r["hidden"]["relative_data"] == []  # no phase script reads a path relative to ../data (D200 E30)


def test_pattern_e_relative_path_to_the_old_data_tree(tmp_path):
    bs = chr(92)
    windows = "r" + chr(34) + ".." + bs + "data" + bs + "external" + bs + "geo" + bs + "a.gpkg" + chr(34)
    for expr in ('Path("..") / "data" / "x.gpkg"', '"../data/external/geo/a.gpkg"', windows, '"data/processed/plants.parquet"'):
        hits = _hidden(tmp_path, f"x = {expr}\n")
        assert any(k == "relative_data" for k, *_ in hits), expr
    assert _hidden(tmp_path, 'x = "a_data_file.csv"\n') == []


def test_pattern_b_scratch_areas_outside_the_roots(tmp_path):
    hits = _hidden(tmp_path, 'S = base / "CRAEI_repro_tmp" / "x1_scratch"\nf = S.glob("pm_hs_*.pkl")\n')
    assert {h[0] for h in hits} == {"scratch"} and len(hits) >= 2
    ok = _hidden(tmp_path, 'f = x_dir / "x1_pm_hs_a.pkl"\n', allow={"scratch_names": [{"script": "a.py", "contains": ".pkl", "reason": "inside x_dir"}]})
    assert ok == []


def test_pattern_c_variable_path_reads_need_an_allowlist_entry(tmp_path):
    src = "import pandas as pd\n\n\ndef g(p):\n    return pd.read_parquet(p)\n\n\nlit = pd.read_csv(tab / 'a.csv')\n"
    hits = _hidden(tmp_path, src)
    assert [(k, f) for k, _, f, *_ in hits] == [("indirect", "g")]  # the literal read is not flagged
    assert _hidden(tmp_path, src, allow={"indirect_reads": [{"script": "a.py", "function": "g", "reason": "rooted in x_dir"}]}) == []
    assert _hidden(tmp_path, "import geopandas as gpd\nx = gpd.read_file(geo_gpkg(), layer='a')\n") == []  # sanctioned root function (E30)


def test_the_readers_of_the_gpkg_take_it_from_the_geo_root(tmp_path):
    from craei import config

    assert config.geo_gpkg({"data_root": str(tmp_path)}) == tmp_path / "external" / "geo" / "natural_earth_brazil.gpkg"
    for name in ("x7_coast.py", "w3h_state_coexposure.py", "e1_colocation.py", "w6_nonmonotonicity.py", "x6_subsystem_map.py"):
        text = (REPO / "scripts" / name).read_text(encoding="utf-8")
        assert "geo_gpkg" in text and "natural_earth_brazil.gpkg" not in text.replace("geo_gpkg", ""), name


def test_pattern_f_root_derived_from_storage_root(tmp_path):
    """D200 E34: a phase script that builds a root from storage_root is a finding unless allowlisted."""
    hits = _hidden(tmp_path, 'root = Path(paths["storage_root"]) / "CRAEI_isimip"\n')
    assert [h[0] for h in hits] == ["storage_root"]
    assert _hidden(tmp_path, 'root = Path(paths["isimip_sets_dir"])\n') == []
    ok = _hidden(tmp_path, 'root = Path(paths["storage_root"]) / "CRAEI_isimip"\n', allow={"storage_root_roots": [{"script": "a.py", "reason": "equals raw:../../CRAEI_isimip"}]})
    assert ok == []


def test_the_real_repo_derives_no_root_from_storage_root():
    r = R.check(REPO)
    assert r["hidden"]["storage_root"] == [] and r["hidden_unresolved"] == []


# ---- D200 E36, K3: closure of the reads of any extension ----------------------------------------------------------------------
def test_other_extensions_need_a_declared_input_or_an_allowlist_item(tmp_path):
    repo = _mini(tmp_path, {"a.py": 'p = d / "ref.pdf"\nq = d / "side.json"\n'},
                 [{"name": "a", "scripts": ["a.py"], "inputs": ["raw:../../CRAEI_staging/epe/ref.pdf"], "outputs": []}])
    left = [n for _, _, n in R.check(repo)["unresolved"]]
    assert left == ["side.json"]
    (repo / "config" / "read_closure_allow.yaml").write_text(yaml.safe_dump({"allow": [{"name": "side.json", "producer": "raw", "reason": "sidecar"}]}))
    assert R.check(repo)["unresolved"] == []


def test_a_pdf_in_a_later_phase_input_does_not_cover_an_earlier_reader(tmp_path):
    repo = _mini(tmp_path, {"a.py": 'p = d / "ref.pdf"\n', "b.py": "x = 1\n"},
                 [{"name": "a", "scripts": ["a.py"], "outputs": []},
                  {"name": "b", "scripts": ["b.py"], "inputs": ["raw:../../x/ref.pdf"], "outputs": []}])
    assert [n for _, _, n in R.check(repo)["unresolved"]] == ["ref.pdf"]


def test_pdf_readers_with_a_variable_path_need_an_indirect_entry(tmp_path):
    src = "import pypdf\n\n\ndef f(d, n):\n    return pypdf.PdfReader(str(d / n))\n"
    assert [(k, f) for k, _, f, *_ in _hidden(tmp_path, src)] == [("indirect", "f")]


def test_real_repo_other_extensions_have_no_unresolved_reads():
    r = R.check(REPO)
    assert r["unresolved"] == [] and r["allow_unused"] == []
