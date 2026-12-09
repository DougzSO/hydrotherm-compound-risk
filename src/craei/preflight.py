"""`main.py <ISO> --all --preflight` (D200 E23): every input check of a rerun, read only, before any phase runs.

Checks (each is reported, the run exits with an error if any fails):
  1. raw manifests: sha256 of every entry inside raw_dir; entries outside it are listed as out of scope (E6) and fail only
     if a phase or script of the Brazil pipeline names them (acquire_test.verify_raw);
  2. manual_with_verify inputs of config/sources.yaml (craei.acquire.verify);
  3. COMPLETE.json of every ISIMIP set that pipeline.yaml names, with the sha256 of each file it lists;
  4. sha256 of the pinned GADM layer (`geo_pinned_dir_readonly`, or the geo root) against `pinned_inputs`;
  5. every input token of pipeline.yaml: raw/rawcov/config must exist now, processed/tables/geo/article/path must be an output of
     an earlier phase (or the pin), so a from-scratch run cannot stop for a missing input;
  6. the resolved write roots lie inside data_root or storage_root and not in the old data or CRAEI_x;
  7. the output roots are absent or empty;
  8. read closure: every CSV/parquet a phase script reads has a producer (craei.read_closure).
It writes nothing (the only files it opens for writing are none; loading the paths may create empty subfolders of outputs_dir).
"""

import hashlib
import re
from pathlib import Path

import yaml

from craei.acquire import core
from craei.acquire import isimip_layer as L
from craei.acquire.acquire_test import AcquireTestError, verify_raw
from craei.acquire.verify import AcquireVerifyError, verify_manual
from craei.pipeline import Pipeline, PipelineError, _norm

SETS_RE = re.compile(r"^(?P<prefix>.*)_sets/(?P<set>[^/]+)/COMPLETE\.json$")


def _under(p, root) -> bool:
    a, b = _norm(p).replace("\\", "/").rstrip("/"), _norm(root).replace("\\", "/").rstrip("/")
    return a == b or a.startswith(b + "/")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def check_raw(ctx, log) -> dict:
    res = verify_raw(ctx.roots["raw"], log=log, repo=ctx.repo)
    return {"detail": f"{res['files_ok']} of {res['files_checked']} manifest files match; {len(res['out_of_scope'])} out of scope (E6)", "out_of_scope": res["out_of_scope"]}


def check_manual(ctx, log) -> dict:
    try:
        res = verify_manual(ctx.roots["raw"])
    except AcquireVerifyError as e:
        raise AcquireTestError(str(e)) from e
    return {"detail": f"{len(res)} manual_with_verify entries, {sum(len(v) for v in res.values())} files"}


def check_isimip_sets(ctx, phases, log) -> dict:
    seen = {}
    for ph in phases:
        for t in ph.inputs:
            m = SETS_RE.match(t.partition(":")[2])
            if t.startswith("raw:") and m:
                root = (ctx.roots["raw"] / m["prefix"]).resolve()
                seen[(str(root), m["set"])] = None
    if not seen:
        raise AcquireTestError("no ISIMIP set named by pipeline.yaml")
    n_files = 0
    for root, name in seen:
        if not L.set_is_complete(Path(root), name):
            raise AcquireTestError(f"ISIMIP set {name} under {root}: COMPLETE.json absent or a listed file is missing/changed in size")
        doc = __import__("json").loads((Path(root) / "_sets" / name / "COMPLETE.json").read_text(encoding="utf-8"))
        for rel, f in doc["files"].items():
            if _sha(Path(root) / rel) != f["sha256"]:
                raise AcquireTestError(f"ISIMIP set {name}: sha256 of {rel} differs from COMPLETE.json")
            n_files += 1
    return {"detail": f"{len(seen)} set(s): " + ", ".join(n for _, n in seen) + f"; {n_files} files, sha256 equal to COMPLETE.json"}


def check_gadm_pin(ctx, paths, log) -> dict:
    pins = {p["token"]: p for p in yaml.safe_load((ctx.repo / "config" / "pipeline.yaml").read_text(encoding="utf-8"))["pinned_inputs"]}
    pin = pins["geo:gadm_brazil.gpkg"]
    src_dir = paths.get("geo_pinned_dir_readonly")
    f = Path(src_dir) / "gadm_brazil.gpkg" if src_dir else ctx.roots["geo"] / "gadm_brazil.gpkg"
    if not f.is_file():
        raise AcquireTestError(f"pinned GADM layer not found: {f}")
    got = _sha(f)
    if got != pin["sha256"]:
        raise AcquireTestError(f"pinned GADM layer {f}: sha256 {got} != pin {pin['sha256']}")
    return {"detail": f"{f}: sha256 {got[:16]}... equals the pin of {pin['date']}"}


def check_epe_pdfs(ctx, paths, log) -> dict:
    """D200 E36: the EPE reference PDFs of `epe_reference_dir` (pre-acquired input of x9) equal the sha256 pinned in pipeline.yaml
    and the one recorded in the SOURCE.json next to them."""
    import json

    pins = [p for p in yaml.safe_load((ctx.repo / "config" / "pipeline.yaml").read_text(encoding="utf-8"))["pinned_inputs"] if p["token"].startswith("epe:")]
    if not pins:
        raise AcquireTestError("no epe:* entry in pinned_inputs of pipeline.yaml")
    d = Path(paths["epe_reference_dir"])
    rec = json.loads((d / "SOURCE.json").read_text(encoding="utf-8"))["files"]
    for p in pins:
        name = p["token"].partition(":")[2]
        got = _sha(d / name)
        if got != p["sha256"] or rec.get(name, {}).get("sha256") != got:
            raise AcquireTestError(f"EPE PDF {d / name}: sha256 {got[:16]}... differs from the pin {p['sha256'][:16]}... or from SOURCE.json")
    return {"detail": f"{len(pins)} EPE PDFs in {d}: sha256 equal to the pin and to SOURCE.json"}


def check_declared_inputs(ctx, phases, log) -> dict:
    pipe = Pipeline(phases, ctx, log=lambda *_: None)
    produced, n, missing = set(), 0, []
    for ph in phases:
        for t in ph.inputs:
            kind, _, value = t.partition(":")
            value = value.replace("{iso}", ctx.iso)
            n += 1
            if kind in ("raw", "rawcov"):
                files = sorted(ctx.roots["raw"].glob(value))
                if not files:
                    missing.append(f"{ph.name}: {t} (no file)")
                elif kind == "rawcov":
                    cov = pipe.manifest_hashes()
                    bad = [f for f in files if _norm(f) not in cov]
                    if bad:
                        missing.append(f"{ph.name}: {t} (file outside the manifest: {bad[0].name})")
            elif kind == "config":
                if not (ctx.repo / "config" / value).exists():
                    missing.append(f"{ph.name}: {t}")
            elif kind in ("processed", "tables", "geo", "article", "review"):
                if t.replace("{iso}", ctx.iso) not in produced:
                    missing.append(f"{ph.name}: {t} (no earlier phase produces it)")
            elif kind == "path":
                if value not in ctx.path_keys:
                    missing.append(f"{ph.name}: {t} (path key not configured)")
            elif kind != "phase":
                missing.append(f"{ph.name}: unknown token {t}")
        produced.update(o.replace("{iso}", ctx.iso) for o in ph.outputs)
    if missing:
        raise AcquireTestError(f"{len(missing)} declared inputs unavailable: " + "; ".join(missing[:6]))
    return {"detail": f"{n} input tokens of {len(phases)} phases: raw/config present, the others produced by an earlier phase"}


def check_read_closure(ctx, log) -> dict:
    from craei import read_closure

    r = read_closure.check(ctx.repo)
    if r["unresolved"]:
        raise AcquireTestError(f"{len(r['unresolved'])} file names read by phase scripts have no producer: "
                               + "; ".join(f"{p}:{s} reads {n}" for p, s, n in r["unresolved"][:8]))
    if r["hidden_unresolved"]:
        raise AcquireTestError(f"{len(r['hidden_unresolved'])} hidden-dependency patterns in phase scripts (scratch areas, reads through a variable path, "
                               "paths relative to ../data): " + "; ".join(f"{k} {s}:{f}:{ln}" for k, s, f, ln, *_ in r["hidden_unresolved"][:6]))
    return {"detail": f"{r['n_reads']} literal CSV/parquet reads of the phase scripts, 0 unresolved ({r['by_rule']}); 0 hidden patterns "
                      f"({len(r['hidden']['indirect'])} variable-path reads allowlisted)"}


def check_clone(ctx, log, craei_file=None, config_dir=None, child_craei=None) -> dict:
    """D200 E35: the run uses the code and the config of its own clone. `craei.__file__` and the config directory in use (the
    paths.local.yaml that `load_paths` reads) must lie inside ctx.repo, and so must the `craei` that a phase process imports."""
    import subprocess
    import sys

    import craei
    from craei import config as cfg
    from craei.pipeline import child_env

    repo = Path(ctx.repo).resolve()
    bad = []
    f = Path(craei_file or craei.__file__).resolve()
    if not _under(f, repo):
        bad.append(f"craei imported from {f}, outside the clone {repo}")
    cd = Path(config_dir or cfg.CONFIG_DIR).resolve()
    if not _under(cd, repo) or not (cd / "paths.local.yaml").exists():
        bad.append(f"config in use is {cd} (paths.local.yaml {'present' if (cd / 'paths.local.yaml').exists() else 'absent'}), not the clone's")
    if child_craei is None:
        r = subprocess.run([sys.executable, "-c", "import craei; print(craei.__file__)"], cwd=repo, env=child_env(repo, ctx.iso), capture_output=True, text=True)
        child_craei = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    if not child_craei or not _under(Path(child_craei).resolve(), repo):
        bad.append(f"a phase process would import craei from {child_craei or '?'}, outside the clone")
    if bad:
        raise AcquireTestError("; ".join(bad))
    return {"detail": f"craei {f}, config {cd}, phase processes import the clone's craei"}


def check_roots(ctx, paths, roots, log) -> dict:
    ok_roots = [Path(paths["data_root"]).resolve(), Path(paths["storage_root"]).resolve()]
    forbidden = [(Path(ctx.repo).parent / "data").resolve(), (Path(paths["storage_root"]).parent / "CRAEI_x").resolve()]
    bad = []
    for name, p in sorted(roots.items()):
        p = Path(p).resolve()
        log(f"[ROOT] {name}: {p}")
        if not any(_under(p, r) for r in ok_roots):
            bad.append(f"{name} {p} is outside data_root and storage_root")
        if any(_under(p, f) for f in forbidden):
            bad.append(f"{name} {p} is in an old tree")
    if bad:
        raise AcquireTestError("; ".join(bad))
    return {"detail": f"{len(roots)} write roots inside {', '.join(r.name for r in ok_roots)}"}


def check_empty(roots, log) -> dict:
    full = [f"{n} ({Path(p)})" for n, p in sorted(roots.items()) if Path(p).exists() and any(Path(p).iterdir())]
    if full:
        raise AcquireTestError("output roots not empty: " + "; ".join(full))
    return {"detail": f"{len(roots)} output roots absent or empty"}


def run(ctx, phases, paths, roots, log=print, resume: bool = False) -> tuple[bool, list]:
    """Run every check; returns (all ok, [{check, ok, detail}]). With `resume` (a resumption, E26) the output roots hold the finished
    phases by design, so the empty-roots check is reported as skipped."""
    checks = [("clone code and config (E35)", lambda: check_clone(ctx, log)), ("raw manifests", lambda: check_raw(ctx, log)), ("manual_with_verify inputs", lambda: check_manual(ctx, log)),
              ("ISIMIP sets (COMPLETE.json)", lambda: check_isimip_sets(ctx, phases, log)), ("GADM pin", lambda: check_gadm_pin(ctx, paths, log)), ("EPE reference PDFs (E36)", lambda: check_epe_pdfs(ctx, paths, log)),
              ("declared inputs of pipeline.yaml", lambda: check_declared_inputs(ctx, phases, log)),
              ("read closure of the phase scripts", lambda: check_read_closure(ctx, log)),
              ("write roots", lambda: check_roots(ctx, paths, roots, log)), ("output roots empty", (lambda: {"detail": "skipped: resumption (--resume-reason), the roots hold the finished phases"}) if resume else (lambda: check_empty(roots, log)))]
    rep = []
    for name, fn in checks:
        try:
            r = fn()
            rep.append({"check": name, "ok": True, **r})
            log(f"[PREFLIGHT] OK   {name}: {r['detail']}")
        except (AcquireTestError, AcquireVerifyError, PipelineError, core.AcquireError, OSError, KeyError) as e:
            rep.append({"check": name, "ok": False, "detail": str(e)})
            log(f"[PREFLIGHT] FAIL {name}: {e}")
    ok = all(r["ok"] for r in rep)
    log(f"[PREFLIGHT] {sum(r['ok'] for r in rep)} of {len(rep)} checks passed; " + ("ready to run" if ok else "NOT ready"))
    return ok, rep
