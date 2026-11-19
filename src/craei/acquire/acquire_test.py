"""`--acquire-test` of main.py: replaces the bulk downloads of the `acquire` phase (D200 E16, E19).

1. sha256 of the raw data that already exist: every file of manifest.json and manifest_extension_b12.json, and the
   `manual_with_verify` inputs of config/sources.yaml (craei.acquire.verify).
2. One small file per acquisition, fetched into <isimip_staging_dir>/acquire_test and compared with the registered
   hash: one B12 cutout, Natural Earth (2 files), HydroBASINS (1 zip), ONS (the dictionary), plus GADM BRA and
   Aqueduct whole (E16; only to check the hash, they never enter the pipeline).
Never downloads ISIMIP in bulk: the B12 test plans exactly one catalogue file (`limit=1`) and refuses a larger plan.
Nothing in raw is written or overwritten.
"""

import json
from pathlib import Path

import yaml

from craei.acquire import core
from craei.acquire.verify import AcquireVerifyError, external_inputs, verify_manual

SOURCES_YAML = Path(__file__).resolve().parents[3] / "config" / "sources.yaml"
B12_TEST = dict(model="h08", gcm="mri-esm2-0", scenario="ssp370", variable="qtot")  # the smallest water file (17 MB)
SMALL_SOURCES = ["ne_10m_coastline", "ne_10m_rivers_lake_centerlines", "hybas_sa_lev06_v1c", "ons_capacidade_geracao_dicionario"]
WHOLE_SOURCES = ["gadm41_BRA", "aqueduct40_zip"]  # E16


class AcquireTestError(RuntimeError):
    pass


def _norm(p) -> str:
    return str(p).replace("\\", "/").lower()


def _inside(path: str, raw: Path) -> bool:
    """True if the (absolute) path lies under raw_dir; relative paths are raw-relative by definition."""
    if not Path(path).is_absolute():
        return True
    root = _norm(raw).rstrip("/") + "/"
    return _norm(path).startswith(root)


def brazil_references(keys_and_paths: dict, repo: Path) -> dict:
    """{manifest key: [where]} for out-of-scope entries named by a phase of pipeline.yaml or by a script of scripts/ (not archive/).

    An entry counts as referenced when its manifest key or its file name appears as a whole word."""
    import re

    texts = {"config/pipeline.yaml": (Path(repo) / "config" / "pipeline.yaml").read_text(encoding="utf-8")}
    for f in sorted((Path(repo) / "scripts").glob("*.py")) + sorted((Path(repo) / "scripts" / "article").glob("*.py")):
        texts[f"scripts/{f.relative_to(Path(repo) / 'scripts').as_posix()}"] = f.read_text(encoding="utf-8", errors="replace")
    out = {}
    for key, path in keys_and_paths.items():
        names = {key, Path(path).name, Path(path).stem}
        pats = [re.compile(r"(?<![A-Za-z0-9_])" + re.escape(n) + r"(?![A-Za-z0-9_])") for n in names]
        hits = [w for w, t in texts.items() if any(p.search(t) for p in pats)]
        if hits:
            out[key] = hits
    return out


def verify_raw(raw_dir: Path, log=print, repo: Path | None = None) -> dict:
    """sha256 of the files listed in manifest.json and manifest_extension_b12.json against the disk (D200 E23).

    Only entries whose path lies inside raw_dir are checked. The others are returned as `out_of_scope` (E6, Brazil only), and
    the check fails if a phase or script of the Brazil pipeline names one of them (`repo`, default: this repository)."""
    raw = Path(raw_dir)
    repo = Path(repo) if repo else Path(__file__).resolve().parents[3]
    expected, outside = {}, {}  # normalized path -> sha256; manifest key -> (path, sha256)
    mp = raw / "manifest.json"
    if mp.exists():
        for k, v in json.loads(mp.read_text(encoding="utf-8")).items():
            if isinstance(v, dict) and "path" in v and "sha256" in v:
                if _inside(v["path"], raw):
                    expected[_norm(v["path"])] = v["sha256"]
                else:
                    outside[k] = (str(v["path"]), v["sha256"])
    bp = raw / "manifest_extension_b12.json"
    if bp.exists():
        for e in json.loads(bp.read_text(encoding="utf-8")).values():
            for f in e.get("files", []):
                expected[_norm(f["file"])] = f["sha256"]
    bad, ok = [], 0
    for path, sha in sorted(expected.items()):
        p = Path(path) if Path(path).is_absolute() else raw / path
        if not p.is_file():
            bad.append(f"missing: {p}")
        elif core.sha256_file(p) != sha:
            bad.append(f"sha256 differs: {p}")
        else:
            ok += 1
    log(f"[ACQUIRE-TEST] raw: {ok} of {len(expected)} files of the manifests match their sha256")
    oos = [{"key": k, "path": p, "sha256": h, "reason": "out of scope (E6): path outside raw_dir, not read by the Brazil pipeline"} for k, (p, h) in sorted(outside.items())]
    for o in oos:
        log(f"[ACQUIRE-TEST] out of scope (E6): {o['key']} -> {o['path']}")
    if bad:
        raise AcquireTestError(f"raw data differ from the manifests ({len(bad)}): " + "; ".join(bad[:5]))
    used = brazil_references({k: v[0] for k, v in outside.items()}, repo)
    if used:
        raise AcquireTestError("manifest entries outside raw_dir are referenced by the Brazil pipeline (cannot be treated as out of scope): "
                               + "; ".join(f"{k} in {', '.join(w)}" for k, w in used.items()))
    return {"files_checked": len(expected), "files_ok": ok, "out_of_scope": oos}


def fetch_small(names: list[str], out_dir: Path, sources_yaml: Path = SOURCES_YAML, fetch=core.fetch, log=print) -> dict:
    """Fetch the named sources of config/sources.yaml into out_dir; the registered sha256 (if any) is checked by core.fetch."""
    srcs, opt = core.load_sources(sources_yaml)
    by = {s.name: s for s in srcs}
    res = {}
    for n in names:
        if n not in by:
            raise AcquireTestError(f"source {n!r} is not in config/sources.yaml")
        rec = fetch(by[n], Path(out_dir) / by[n].group, opt)
        res[n] = {"sha256": rec["sha256"], "bytes": rec["bytes"], "registered_sha256": by[n].sha256, "match": by[n].sha256 in (None, rec["sha256"])}
        log(f"[ACQUIRE-TEST] {n}: {rec['bytes']} bytes, sha256 {rec['sha256'][:16]}... " + ("(registered hash equal)" if by[n].sha256 else "(no registered hash)"))
        if by[n].sha256 and by[n].sha256 != rec["sha256"]:
            raise AcquireTestError(f"{n}: sha256 {rec['sha256']} differs from the registered {by[n].sha256}")
    return res


def check_whole_sizes(res: dict, sources_yaml: Path = SOURCES_YAML) -> None:
    """Aqueduct has no registered sha256: its size must equal `expected_bytes` of the external_inputs entry."""
    for e in external_inputs(sources_yaml).values():
        for k in e.get("source_keys", []):
            if k in res and e.get("expected_bytes") and res[k]["bytes"] != e["expected_bytes"]:
                raise AcquireTestError(f"{k}: {res[k]['bytes']} bytes, expected {e['expected_bytes']}")


def b12_one_file(raw_dir: Path, out_dir: Path, plan=None, run_set=None, log=print) -> dict:
    """One B12 cutout (the server cuts the box), compared with the sha256 of manifest_extension_b12.json."""
    from craei.acquire import isimip_layer as L

    plan = plan or L.plan_from_manifest
    run_set = run_set or L.run_set
    cfg = {"family": "water", "bbox": [-74.5, -34.0, -34.5, 6.0]}
    items, expected = plan("b12_water_test", cfg, Path(raw_dir) / "manifest_extension_b12.json", limit=1, **B12_TEST)
    if len(items) != 1:
        raise AcquireTestError(f"the B12 test must plan exactly one file, planned {len(items)}: no ISIMIP bulk download")
    stage = Path(out_dir) / "b12"
    run_set("b12_water_test", items, stage, bbox=cfg["bbox"], opt=core.Options(concurrency=1), status_path=stage / "status.json", bar=False)
    out = {}
    for f in stage.rglob("*.nc"):
        sha = core.sha256_file(f)
        out[f.name] = {"sha256": sha, "bytes": f.stat().st_size, "expected": expected.get(f.name), "match": expected.get(f.name) == sha}
        log(f"[ACQUIRE-TEST] B12 {f.name}: sha256 {sha[:16]}... " + ("identical to the manifest" if out[f.name]["match"] else "DIFFERENT"))
    if not out or not all(v["match"] for v in out.values()):
        raise AcquireTestError(f"B12 test file differs from manifest_extension_b12.json: {out}")
    return out


def run(paths: dict, sources_yaml: Path = SOURCES_YAML, log=print, steps: dict | None = None, notes: dict | None = None) -> dict:
    """The whole test; `steps` replaces a step (tests)."""
    steps = steps or {}
    raw = Path(paths["raw_dir"])
    out = Path(paths["isimip_staging_dir"]) / "acquire_test"
    out.mkdir(parents=True, exist_ok=True)
    rep = {}
    rep["raw"] = steps.get("raw", verify_raw)(raw, log=log)
    if notes is not None:
        notes["out_of_scope (E6)"] = rep["raw"].get("out_of_scope", [])
    try:
        rep["manual"] = {k: len(v) for k, v in steps.get("manual", verify_manual)(raw).items()}
    except AcquireVerifyError as e:
        raise AcquireTestError(str(e)) from e
    rep["b12"] = steps.get("b12", b12_one_file)(raw, out, log=log)
    rep["small"] = steps.get("small", fetch_small)(SMALL_SOURCES, out, sources_yaml, log=log)
    rep["whole"] = steps.get("whole", fetch_small)(WHOLE_SOURCES, out, sources_yaml, log=log)
    check_whole_sizes(rep["whole"], sources_yaml)
    (out / "ACQUIRE_TEST.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    log(f"[ACQUIRE-TEST] done; report {out / 'ACQUIRE_TEST.json'}")
    return rep


def registered_sources(sources_yaml: Path = SOURCES_YAML) -> set:
    d = yaml.safe_load(Path(sources_yaml).read_text(encoding="utf-8"))
    return set(d["sources"])
