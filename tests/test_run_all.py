"""`--all`, `--from-scratch`, `--acquire-test` and RUN_REPORT of main.py (D200 E19; G1 to G4 of command 47). No real phase runs."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_pipeline as tp  # noqa: E402

from craei.acquire import acquire_test as AT  # noqa: E402
from craei.config import CONFIG_DIR  # noqa: E402
from craei.pipeline import Context, Pipeline, PipelineError, check_from_scratch, load_phases  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def load_main():
    spec = importlib.util.spec_from_file_location("craei_main47", REPO / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- G1: --all lists every phase in topological order -------------------------------------------------------------------
def test_all_dry_run_lists_every_phase_of_pipeline_yaml_in_order(tmp_path):
    phases = load_phases(CONFIG_DIR / "pipeline.yaml")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "manifest.json").write_text("{}")
    ctx = Context(repo=REPO, roots={k: tmp_path / k for k in ("processed", "tables", "geo", "article", "raw", "review")}, path_keys={"x_dir": str(tmp_path / "x")},
                  state_path=tmp_path / "state.json", config_files=[CONFIG_DIR / "params.yaml", CONFIG_DIR / "pipeline.yaml"], iso="BRA")
    msgs = []
    res = Pipeline(phases, ctx, log=msgs.append).run(dry_run=True, all_phases=True)
    names = [p.name for p in phases]
    assert [n for n, _ in res] == names
    for must in ("acquire", "indices", "hydro", "siga_b4", "x1", "x2", "x3", "x5", "x6", "x7", "x8", "x9", "figs_x", "headlines"):
        assert must in names
    seen = set()
    for p in phases:  # topological: every phase: dependency is an earlier phase
        assert all(d in seen for d in p.deps)
        seen.add(p.name)
    assert msgs[-1].startswith("[ORDER] acquire -> ") and msgs[-1].endswith("-> headlines")
    # without --all the long phases are not selected
    res2 = dict(Pipeline(phases, ctx, log=lambda *_: None).run(dry_run=True))
    assert res2["acquire"] == "LONG" and res2["indices"] == "LONG" and res2["hydro"] == "LONG"


# ---- G2: --from-scratch refuses non-empty roots ---------------------------------------------------------------------------
def test_from_scratch_refuses_non_empty_root_and_prints_roots(tmp_path):
    roots = {"processed": tmp_path / "p", "tables": tmp_path / "t", "geo": tmp_path / "g"}
    (tmp_path / "t").mkdir()
    lines = []
    check_from_scratch(roots, log=lines.append)  # absent or empty: fine
    assert len([ln for ln in lines if ln.startswith("[ROOT]")]) == 3
    (tmp_path / "t" / "x.csv").write_text("1")
    lines.clear()
    with pytest.raises(PipelineError, match="--from-scratch refused") as e:
        check_from_scratch(roots, log=lines.append)
    assert "tables" in str(e.value) and "Nothing was deleted" in str(e.value)
    assert (tmp_path / "t" / "x.csv").exists()  # never deletes
    assert any(str((tmp_path / "t").resolve()) in ln for ln in lines)


def test_main_from_scratch_stops_before_any_phase(tmp_path, monkeypatch, capsys):
    mod = load_main()
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed" / "f").write_text("1")
    ctx = Context(repo=REPO, roots={"processed": tmp_path / "processed", "tables": tmp_path / "tables", "geo": tmp_path / "geo",
                                    "article": tmp_path / "article", "raw": tmp_path / "raw", "review": tmp_path / "review"},
                  path_keys={"x_dir": str(tmp_path / "x")}, state_path=tmp_path / "interim" / "s.json", config_files=[], iso="BRA")
    monkeypatch.setattr(mod, "build_context", lambda iso: ctx)
    called = []
    monkeypatch.setattr(mod.Pipeline, "run", lambda self, **kw: called.append(kw))
    assert mod.main(["BRA", "--from-scratch"]) == 1
    assert not called
    assert "--from-scratch refused" in capsys.readouterr().err
    assert "raw" in mod.output_roots(ctx) and "raw" not in mod.output_roots(ctx, acquire_test=True)  # raw is an input with --acquire-test


# ---- G3: --acquire-test ------------------------------------------------------------------------------------------------
def _manifest(tmp_path, good=True):
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    f = raw / "a.bin"
    f.write_bytes(b"abc")
    sha = hashlib.sha256(b"abc").hexdigest() if good else "0" * 64
    (raw / "manifest.json").write_text(json.dumps({"k": {"path": str(f), "sha256": sha}}))
    return raw


def test_verify_raw_matches_and_flags_differences(tmp_path):
    raw = _manifest(tmp_path)
    assert AT.verify_raw(raw, log=lambda *_: None) == {"files_checked": 1, "files_ok": 1, "out_of_scope": []}
    raw = _manifest(tmp_path, good=False)
    with pytest.raises(AT.AcquireTestError, match="differ from the manifests"):
        AT.verify_raw(raw, log=lambda *_: None)


def test_b12_test_plans_exactly_one_file_and_refuses_bulk(tmp_path):
    seen = {}

    def plan(name, cfg, manifest, limit=None, **match):
        seen["limit"] = limit
        return ["a", "b"], {}  # a plan with two files

    with pytest.raises(AT.AcquireTestError, match="no ISIMIP bulk download"):
        AT.b12_one_file(tmp_path, tmp_path / "o", plan=plan, run_set=lambda *a, **k: None, log=lambda *_: None)
    assert seen["limit"] == 1


def test_run_steps_in_order_and_small_set_is_the_agreed_one(tmp_path):
    order = []
    paths = {"raw_dir": str(tmp_path / "raw"), "isimip_staging_dir": str(tmp_path / "staging")}

    def step(name, ret):
        def f(*a, **k):
            order.append(name)
            return ret
        return f

    rep = AT.run(paths, steps={"raw": step("raw", {}), "manual": step("manual", {}), "b12": step("b12", {}),
                               "small": lambda names, *a, **k: (order.append("small"), {n: {} for n in names})[1],
                               "whole": lambda names, *a, **k: (order.append("whole"), {n: {"bytes": 261527511 if n == "aqueduct40_zip" else 1} for n in names})[1]},
                 log=lambda *_: None)
    assert order == ["raw", "manual", "b12", "small", "whole"]
    assert set(rep["small"]) == {"ne_10m_coastline", "ne_10m_rivers_lake_centerlines", "hybas_sa_lev06_v1c", "ons_capacidade_geracao_dicionario"}
    assert set(rep["whole"]) == {"gadm41_BRA", "aqueduct40_zip"}
    assert (tmp_path / "staging" / "acquire_test" / "ACQUIRE_TEST.json").exists()
    assert AT.registered_sources() >= set(AT.SMALL_SOURCES) | set(AT.WHOLE_SOURCES)  # all of them are in config/sources.yaml
    with pytest.raises(AT.AcquireTestError, match="expected 261527511"):
        AT.check_whole_sizes({"aqueduct40_zip": {"bytes": 5}})


def test_acquire_test_runner_replaces_only_the_acquire_phase(monkeypatch):
    mod = load_main()
    calls = []
    monkeypatch.setattr("craei.acquire.acquire_test.run", lambda paths, **k: calls.append("test"))
    monkeypatch.setattr(mod, "load_paths", lambda: {})
    run = mod.acquire_test_runner(lambda ph: calls.append("default:" + ph.name))
    run(tp.Phase("acquire", ["02_acquire.py"]))
    run(tp.Phase("geo", ["geo_base.py"]))
    assert calls == ["test", "default:geo"]


def test_fetch_small_checks_the_registered_sha256(tmp_path):
    def fake(src, out, opt, **k):
        return {"sha256": "f" * 64 if src.name == "ne_10m_coastline" else (src.sha256 or "a" * 64), "bytes": 3}

    with pytest.raises(AT.AcquireTestError, match="differs from the registered"):
        AT.fetch_small(["ne_10m_coastline"], tmp_path, fetch=fake, log=lambda *_: None)
    res = AT.fetch_small(["ne_10m_rivers_lake_centerlines"], tmp_path, fetch=fake, log=lambda *_: None)
    assert res["ne_10m_rivers_lake_centerlines"]["match"]


# ---- G4: RUN_REPORT and resume message ---------------------------------------------------------------------------------
def test_run_report_records_every_phase_and_the_hashes(tmp_path):
    p = tp.build(tmp_path)
    p.ctx.report_dir = tmp_path / "interim"
    p.run(all_phases=True)
    rep = json.loads((tmp_path / "interim" / "RUN_REPORT.json").read_text())["runs"][-1]
    assert rep["status"] == "completed" and [x["phase"] for x in rep["phases"]] == ["A", "B", "L", "H"]
    a = rep["phases"][0]
    assert {"started", "finished", "duration_s", "status", "n_outputs", "output_sha256", "peak_memory_mb"} <= set(a)
    assert a["status"] == "completed" and a["n_outputs"] == 1
    assert list(a["output_sha256"].values())[0] == hashlib.sha256((tmp_path / "processed" / "a.txt").read_bytes()).hexdigest()
    md = (tmp_path / "interim" / "RUN_REPORT.md").read_text()
    assert "| A |" in md and "sha256 of the outputs" in md
    p2 = Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None)
    p2.run(all_phases=True)  # second run: A and B skipped, still reported
    rep2 = json.loads((tmp_path / "interim" / "RUN_REPORT.json").read_text())["runs"][-1]
    assert [x["status"] for x in rep2["phases"]][:2] == ["skipped", "skipped"]


def test_run_stops_at_first_failure_and_says_how_to_resume(tmp_path):
    p = tp.build(tmp_path)
    p.ctx.report_dir = tmp_path / "interim"
    p.phases[1].scripts = ["copy.py processed/does_not_exist.txt tables/b.txt copy"]  # B fails after A completed
    with pytest.raises(PipelineError) as e:
        p.run(all_phases=True)
    msg = str(e.value)
    assert "last completed phase: A" in msg and "resume at phase B" in msg and "--all" in msg and "do not repeat --from-scratch" in msg
    rep = json.loads((tmp_path / "interim" / "RUN_REPORT.json").read_text())["runs"][-1]
    assert rep["status"] == "failed" and rep["resume"] == msg.split(" | ", 1)[1]
    assert [x["phase"] for x in rep["phases"]] == ["A", "B"] and rep["phases"][1]["status"] == "failed"
    assert not [x for x in rep["phases"] if x["phase"] in ("L", "H")]  # nothing ran after the failure


def test_peak_memory_is_measured_when_psutil_exists(tmp_path):
    from craei.pipeline import _run_measured

    code, peak = _run_measured([sys.executable, "-c", "x = bytearray(30_000_000); import time; time.sleep(1)"], tmp_path, None)
    assert code == 0 and peak is not None and peak > 20


def test_resumption_is_recorded_with_head_reason_and_first_phase(tmp_path):
    p = tp.build(tmp_path)
    p.ctx.report_dir = tmp_path / "interim"
    p.run(all_phases=True)
    p2 = Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None)
    p2.ctx.notes["resumption"] = {"head": "abc123", "reason": "w4 reads a retired producer"}
    (tmp_path / "processed" / "a.txt").unlink()  # make phase A run again: the resumption starts there
    p2.run(all_phases=True)
    rep = json.loads((tmp_path / "interim" / "RUN_REPORT.json").read_text())["runs"][-1]
    assert rep["first_phase_run"] == "A" and rep["notes"]["resumption"]["head"] == "abc123"
    assert "resumption" in (tmp_path / "interim" / "RUN_REPORT.md").read_text() and "w4 reads a retired producer" in (tmp_path / "interim" / "RUN_REPORT.md").read_text()
