"""Skip logic of the sequential pipeline (src/craei/pipeline.py) and the country interface (Phase 7)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from craei.countries import CountryNotImplemented, load_country
from craei.pipeline import Context, Phase, Pipeline, PipelineError, load_phases

REPO = Path(__file__).resolve().parents[1]

COPY_SCRIPT = (
    "import sys, pathlib\n"
    "src, dst, tag = sys.argv[1], sys.argv[2], sys.argv[3]\n"
    "text = pathlib.Path(src).read_text() if src != '-' else ''\n"
    "if tag == 'const':\n    text = 'constant'\n"
    "pathlib.Path(dst).parent.mkdir(parents=True, exist_ok=True)\n"
    "pathlib.Path(dst).write_text(text)\n"
    "with open('runs.log', 'a') as fh:\n    fh.write(pathlib.Path(sys.argv[0]).name + ' ' + dst + '\\n')\n"
)


def make_repo(tmp_path, const_a=False):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "copy.py").write_text(COPY_SCRIPT)
    (tmp_path / "processed").mkdir()
    (tmp_path / "tables").mkdir()
    (tmp_path / "processed" / "in.txt").write_text("v1")
    (tmp_path / "cfg.yaml").write_text("a: 1\n")
    a_tag = "const" if const_a else "copy"
    phases = [
        Phase("A", [f"copy.py processed/in.txt processed/a.txt {a_tag}"], ["processed:in.txt"], ["processed:a.txt"]),
        Phase("B", ["copy.py processed/a.txt tables/b.txt copy"], ["phase:A"], ["tables:b.txt"]),
        Phase("L", ["copy.py - tables/l.txt copy"], [], ["tables:l.txt"], long=True),
        Phase("H", ["copy.py - tables/h.txt copy"], ["phase:B"], [], always=True),
    ]
    ctx = Context(repo=tmp_path, roots={"processed": tmp_path / "processed", "tables": tmp_path / "tables",
                                        "geo": tmp_path / "geo", "article": tmp_path / "article",
                                        "raw": tmp_path / "raw"},
                  path_keys={}, state_path=tmp_path / "state.json", config_files=[tmp_path / "cfg.yaml"], iso="BRA")
    return phases, ctx


class Runner:
    """Runs the phase scripts like main.py does, but with cwd = the temporary repo, and counts the runs."""

    def __init__(self, p):
        self.p = p

    def __call__(self, ph):
        import subprocess

        for s in ph.scripts:
            parts = s.split()
            r = subprocess.run([sys.executable, str(self.p.ctx.repo / "scripts" / parts[0]), *parts[1:]],
                               cwd=self.p.ctx.repo)
            assert r.returncode == 0


def build(tmp_path, **kw):
    phases, ctx = make_repo(tmp_path, **kw)
    p = Pipeline(phases, ctx, log=lambda *_: None)
    p.runner = Runner(p)
    return p


def runs(tmp_path):
    f = tmp_path / "runs.log"
    return f.read_text().splitlines() if f.exists() else []


def actions(res):
    return dict(res)


def test_first_run_runs_then_skips_and_headline_always_runs(tmp_path):
    p = build(tmp_path)
    r1 = actions(p.run())
    assert r1 == {"A": "RUN", "B": "RUN", "L": "LONG", "H": "RUN"}
    n1 = len(runs(tmp_path))
    r2 = actions(Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None).run())
    assert r2["A"] == "SKIP" and r2["B"] == "SKIP" and r2["H"] == "RUN"  # always runs, never skipped
    assert len(runs(tmp_path)) == n1 + 1


def test_skip_message_text(tmp_path):
    p = build(tmp_path)
    p.run()
    msgs = []
    p2 = Pipeline(p.phases, p.ctx, runner=p.runner, log=msgs.append)
    p2.run()
    assert "[SKIP] A: saídas presentes, hash igual" in msgs


def test_changed_input_reruns_phase_and_downstream(tmp_path):
    p = build(tmp_path)
    p.run()
    (tmp_path / "processed" / "in.txt").write_text("v2")
    res = actions(Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None).run())
    assert res["A"] == "RUN" and res["B"] == "RUN"
    assert (tmp_path / "tables" / "b.txt").read_text() == "v2"


def test_downstream_skips_when_upstream_outputs_are_identical(tmp_path):
    p = build(tmp_path, const_a=True)
    p.run()
    (tmp_path / "processed" / "in.txt").write_text("v2")  # A re-runs but writes the same constant
    res = actions(Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None).run())
    assert res["A"] == "RUN" and res["B"] == "SKIP"


def test_changed_script_and_config_rerun(tmp_path):
    p = build(tmp_path)
    p.run()
    (tmp_path / "scripts" / "copy.py").write_text(COPY_SCRIPT + "\n# changed\n")
    assert actions(Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None).run())["A"] == "RUN"
    (tmp_path / "cfg.yaml").write_text("a: 2\n")
    assert actions(Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None).run())["A"] == "RUN"


def test_missing_output_reruns(tmp_path):
    p = build(tmp_path)
    p.run()
    (tmp_path / "processed" / "a.txt").unlink()
    res = actions(Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None).run())
    assert res["A"] == "RUN"


def test_force_reruns_one_phase(tmp_path):
    p = build(tmp_path)
    p.run()
    n = len(runs(tmp_path))
    res = actions(Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None).run(force=["A"]))
    assert res["A"] == "RUN" and res["B"] == "SKIP"  # same outputs -> downstream unchanged
    assert len(runs(tmp_path)) == n + 2  # A and the headline phase


def test_dry_run_runs_nothing_and_writes_no_state(tmp_path):
    p = build(tmp_path)
    res = actions(p.run(dry_run=True))
    assert res == {"A": "RUN", "B": "RUN", "L": "LONG", "H": "RUN"}
    assert runs(tmp_path) == [] and not (tmp_path / "state.json").exists()


def test_long_phase_only_when_named(tmp_path):
    p = build(tmp_path)
    assert actions(p.run())["L"] == "LONG" and not (tmp_path / "tables" / "l.txt").exists()
    res = actions(Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None).run(only=["L"]))
    assert res["L"] == "RUN" and res["A"] == "OFF" and res["H"] == "RUN"
    assert (tmp_path / "tables" / "l.txt").exists()


def test_adopt_records_existing_outputs_without_running(tmp_path):
    p = build(tmp_path)
    p.run()
    (tmp_path / "state.json").unlink()
    (tmp_path / "runs.log").unlink()
    p2 = Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None)
    res = actions(p2.run(adopt=True))
    assert res["A"] == "ADOPT" and runs(tmp_path) == []
    res = actions(Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None).run())
    assert res["A"] == "SKIP" and res["B"] == "SKIP"


def test_missing_input_stops_the_run(tmp_path):
    p = build(tmp_path)
    (tmp_path / "processed" / "in.txt").unlink()
    with pytest.raises(PipelineError, match="inputs missing"):
        p.run()


def test_run_stopped_outside_the_phase_loop_is_closed_in_the_run_report(tmp_path):  # O79
    p = build(tmp_path)
    p.ctx.report_dir = tmp_path / "rep"
    (tmp_path / "processed" / "in.txt").unlink()
    with pytest.raises(PipelineError, match="inputs missing"):
        p.run()
    last = json.loads((tmp_path / "rep" / "RUN_REPORT.json").read_text())["runs"][-1]
    assert last["status"] == "failed" and last["finished"] is not None and "stopped by PipelineError" in last["resume"]


def test_unknown_phase_name_is_an_error(tmp_path):
    p = build(tmp_path)
    with pytest.raises(PipelineError, match="unknown phase"):
        p.run(only=["nope"])


def test_failed_script_stops_and_records_nothing(tmp_path):
    p = build(tmp_path)
    p.phases[0].scripts = ["missing_script.py"]
    with pytest.raises(PipelineError):
        p.run()
    assert not (tmp_path / "state.json").exists() or "A" not in json.loads((tmp_path / "state.json").read_text())["phases"]


def test_rawcov_requires_the_file_in_the_manifest(tmp_path):
    p = build(tmp_path)
    raw = tmp_path / "raw"
    (raw / "climate").mkdir(parents=True)
    f = raw / "climate" / "x_BRA.nc"
    f.write_text("data")
    (raw / "manifest.json").write_text(json.dumps({"k": {"path": str(f), "sha256": "abc"}}))
    items = p.resolve("rawcov:climate/*_{iso}.nc")
    assert items == [("rawcov:x_BRA.nc", "abc")]  # the manifest sha256 is the hash, the file is not read
    g = raw / "climate" / "y_BRA.nc"
    g.write_text("other")
    with pytest.raises(PipelineError, match="outside the manifest"):
        Pipeline(p.phases, p.ctx, log=lambda *_: None).resolve("rawcov:climate/*_{iso}.nc")


def test_phase_input_must_refer_to_an_earlier_phase(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("phases:\n  - {name: B, scripts: [b.py], inputs: ['phase:A']}\n  - {name: A, scripts: [a.py]}\n")
    with pytest.raises(PipelineError, match="not an earlier phase"):
        load_phases(f)


def test_repo_pipeline_yaml_is_consistent():
    phases = load_phases(REPO / "config" / "pipeline.yaml")
    names = [p.name for p in phases]
    assert names[-1] == "headlines" and phases[-1].always
    assert {p.name for p in phases if p.long} == {"acquire", "indices", "hydro", "review_e1", "review_c", "review_d_heat"}
    for p in phases:
        for s in p.scripts:
            assert (REPO / "scripts" / s.split()[0]).exists(), s


def test_countries_resolve_aliases_and_refuse_unimplemented():
    assert load_country("Brazil")["iso"] == "BRA" and load_country("bra")["iso"] == "BRA"
    for iso in ("PRT", "IND", "Portugal"):
        with pytest.raises(CountryNotImplemented, match="país não implementado"):
            load_country(iso)
    with pytest.raises(ValueError):
        load_country("XXX")


def test_main_refuses_unimplemented_country_before_any_phase(capsys):
    spec = importlib.util.spec_from_file_location("craei_main", REPO / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["PRT"]) == 2
    assert "país não implementado: PRT" in capsys.readouterr().err


# ---- D200 E33: the hash covers the phase's own definition, not the whole pipeline.yaml -----------------------------------------
def test_phase_hash_covers_only_its_own_definition(tmp_path):
    import dataclasses

    phases, ctx = make_repo(tmp_path)
    p = Pipeline(phases, ctx)
    a, b = p.phase_hash(phases[0])[0], p.phase_hash(phases[1])[0]
    assert p.phase_hash(phases[0])[0] == a  # deterministic
    assert Pipeline([dataclasses.replace(x) for x in phases], ctx).phase_hash(phases[0])[0] == a
    other = [phases[0], dataclasses.replace(phases[1], outputs=["tables:b.txt", "tables:extra.txt"]), *phases[2:]]  # edit ANOTHER phase's entry
    assert Pipeline(other, ctx).phase_hash(phases[0])[0] == a
    own = [dataclasses.replace(phases[0], outputs=["processed:a.txt", "processed:z.txt"]), *phases[1:]]  # edit its own entry
    assert Pipeline(own, ctx).phase_hash(own[0])[0] != a
    desc = [dataclasses.replace(phases[0], description="x"), *phases[1:]]
    assert Pipeline(desc, ctx).phase_hash(desc[0])[0] == a  # free text is not part of the definition
    assert p.phase_hash(phases[1])[0] == b


def test_phase_hash_changes_with_its_script_and_with_params_yaml(tmp_path):
    phases, ctx = make_repo(tmp_path)
    h0 = Pipeline(phases, ctx).phase_hash(phases[0])[0]
    (tmp_path / "scripts" / "copy.py").write_text(COPY_SCRIPT + "\n# edited\n")
    assert Pipeline(phases, ctx).phase_hash(phases[0])[0] != h0
    (tmp_path / "scripts" / "copy.py").write_text(COPY_SCRIPT)
    assert Pipeline(phases, ctx).phase_hash(phases[0])[0] == h0
    (tmp_path / "cfg.yaml").write_text("a: 2\n")  # stands for params.yaml (whole file)
    assert Pipeline(phases, ctx).phase_hash(phases[0])[0] != h0


# ---- D200 E38: a directory output (path:KEY) covers only the files the phase wrote ---------------------------------------------
def _dir_repo(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "copy.py").write_text(COPY_SCRIPT)
    (tmp_path / "heavy").mkdir()
    (tmp_path / "tables").mkdir()
    (tmp_path / "cfg.yaml").write_text("a: 1\n")
    phases = [Phase("A", ["copy.py - heavy/a1.bin copy"], [], ["path:heavy"]),
              Phase("B", ["copy.py heavy/a1.bin tables/b.txt copy"], ["phase:A"], ["tables:b.txt"]),
              Phase("C", ["copy.py - heavy/c1.bin const"], ["phase:B"], ["path:heavy"])]
    ctx = Context(repo=tmp_path, roots={"processed": tmp_path / "processed", "tables": tmp_path / "tables", "geo": tmp_path / "geo",
                                        "article": tmp_path / "article", "raw": tmp_path / "raw"},
                  path_keys={"heavy": str(tmp_path / "heavy")}, state_path=tmp_path / "state.json", config_files=[tmp_path / "cfg.yaml"], iso="BRA")
    p = Pipeline(phases, ctx, log=lambda *_: None)
    p.runner = Runner(p)
    return p


def test_a_later_phase_writing_in_the_same_directory_does_not_change_the_hash_of_earlier_ones(tmp_path):
    p = _dir_repo(tmp_path)
    p.run()
    assert p.state["phases"]["A"]["path_files"] == {"path:heavy": ["a1.bin"]} and p.state["phases"]["C"]["path_files"] == {"path:heavy": ["c1.bin"]}
    hb = p.phase_hash(p.by_name["B"])[0]
    assert hb == p.state["phases"]["B"]["hash"]  # recorded before C wrote into heavy/
    (tmp_path / "heavy" / "c2.bin").write_text("later phase output")
    assert p.phase_hash(p.by_name["B"])[0] == hb
    r = Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None).run()
    assert {n: a for n, a in r}["A"] == "SKIP" and {n: a for n, a in r}["B"] == "SKIP" and {n: a for n, a in r}["C"] == "SKIP"


def test_changing_a_file_the_phase_wrote_changes_the_dependent_hash_and_it_is_deterministic(tmp_path):
    p = _dir_repo(tmp_path)
    p.run()
    hb = p.phase_hash(p.by_name["B"])[0]
    assert p.phase_hash(p.by_name["B"])[0] == hb == Pipeline(p.phases, p.ctx, log=lambda *_: None).phase_hash(p.by_name["B"])[0]
    (tmp_path / "heavy" / "a1.bin").write_text("edited")
    assert p.phase_hash(p.by_name["B"])[0] != hb
    r = Pipeline(p.phases, p.ctx, runner=p.runner, log=lambda *_: None).run()
    assert {n: a for n, a in r}["B"] == "RUN"


def test_a_phase_that_wrote_nothing_in_the_directory_is_complete(tmp_path):
    p = _dir_repo(tmp_path)
    p.state["phases"]["X"] = {"path_files": {"path:heavy": []}}
    x = Phase("X", ["copy.py - tables/x.txt copy"], [], ["path:heavy", "tables:x.txt"])
    p.by_name["X"] = x
    assert p.outputs_of(x)[0][0] == "tables:x.txt"
    (tmp_path / "tables" / "x.txt").write_text("1")
    assert p.outputs_present(x)


def test_review_token_resolves_under_the_review_root(tmp_path):
    (tmp_path / "review").mkdir()
    (tmp_path / "review" / "r.csv").write_text("x")
    phases, ctx = make_repo(tmp_path)
    ctx.roots["review"] = tmp_path / "review"
    p = Pipeline(phases, ctx, log=lambda *_: None)
    got = p.resolve("review:r.csv")
    assert got[0][0] == "review:r.csv" and got[0][1] is not None
    assert p.resolve("review:absent.csv")[0][1] is None
