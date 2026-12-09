"""Closure of the reads of the phase scripts (D200 E25): no script may read a CSV or parquet that nothing produces.

For every script of a phase of config/pipeline.yaml (its `scripts` and `watch` files) the literal file names (whole string
constants such as "w4g_fd_unit_values.csv" or "dir/x.parquet") are extracted from the source. Each name must be, for the phase
that reads it:
  1. an output declared by that phase or by an earlier one (`tables:`, `processed:`, `geo:`, `article:`, `raw:` tokens),
  2. a raw input (a file name registered in config/sources.yaml),
  3. a file versioned in the repository (any CSV or parquet under the repo outside data), or
  4. an item of config/read_closure_allow.yaml with a justification and a producer (a phase that is not later than the reader,
     `raw`, `self` for a file written and read inside the phase, or `optional` for a read guarded by an existence test).
Whatever is left is returned as unresolved: a reader of a file without a producer, the class of failure that stopped the first
rerun in phase w4 (w4h_coexposure reading w4grev_drought_level_classes.csv after its producer was archived).
It also lists the hidden patterns of `hidden_patterns` (scratch areas, reads through a variable path, paths relative to the old
data tree); a read through a variable must be an item of `indirect_reads` of the allowlist (script and function, with reason).
Used by tests/test_read_closure.py and by `main.py <ISO> --all --preflight`.
"""

import ast
import fnmatch
import re
import shlex
from pathlib import Path

import yaml

NAME_RE = re.compile(r"^(?:[\w\-./]*/)?[A-Za-z0-9][\w\-]*\.(?:csv|parquet)$")  # a name, not a suffix fragment such as "_fit.csv"


def literal_names(path: Path) -> set:
    """Base names of the CSV/parquet file names that appear as whole string constants in a Python source."""
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return set()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and NAME_RE.match(node.value) and "{" not in node.value:
            out.add(node.value.replace("\\", "/").split("/")[-1])
    return out


OTHER_EXT = "pdf|xlsx|xls|json|nc|gpkg|shp|tif|tiff|zip|txt|yaml|yml|png|pkl|npz|geojson|md"
OTHER_RE = re.compile(r"^(?:[\w\-./\\]*[/\\])?[A-Za-z0-9][\w\-.]*\.(?:%s)$" % OTHER_EXT)  # any other extension a phase script names (D200 E36, K3)


def other_names(path: Path) -> set:
    """Base names of the non-CSV/parquet file names (pdf, json, yaml, txt, gpkg, shp, nc, npz, ...) that appear as whole string constants."""
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return set()
    return {n.value.replace("\\", "/").split("/")[-1] for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 150 and "{" not in n.value and OTHER_RE.match(n.value)}


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def raw_names(sources_yaml: Path) -> set:
    """File names registered as raw inputs in config/sources.yaml (any string that is a CSV/parquet name or path)."""
    d = yaml.safe_load(Path(sources_yaml).read_text(encoding="utf-8"))
    return {s.replace("\\", "/").split("/")[-1] for s in _strings(d) if NAME_RE.match(s)}


def versioned_names(repo: Path) -> set:
    """CSV/parquet names found in the repository tree (data never enters the repository)."""
    repo = Path(repo)
    skip = {".git", "__pycache__", "node_modules", ".pytest_cache"}
    return {p.name for p in repo.rglob("*") if p.is_file() and p.suffix in (".csv", ".parquet") and not (skip & set(p.relative_to(repo).parts))}


def phase_scripts(ph: dict, repo: Path) -> list:
    """The scripts a phase runs (`watch` files are only hashed with the phase, they do not run)."""
    scripts = Path(repo) / "scripts"
    return [f for f in (scripts / shlex.split(s)[0] for s in ph.get("scripts", [])) if f.suffix == ".py"]


READ_FUNCS = {"read_csv", "read_parquet", "read_pickle", "read_json", "read_excel", "load", "open", "read_text", "read_bytes", "glob", "rglob",
              "read_file", "open_dataset", "open_mfdataset", "PdfReader", "load_workbook", "read_feather", "loadtxt", "genfromtxt", "imread", "open_rasterio"}
DATA_RE = re.compile(r"(^|[/\\])data[/\\](external|processed|raw|outputs|interim)\b")


SANCTIONED_ROOTS = {"geo_gpkg"}  # craei.config.geo_gpkg(): the geo root of the run (D200 E30)


def _literal_path(n) -> bool:
    """A literal name, `root / "literal"`, or the call of a sanctioned root function."""
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        return True
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in SANCTIONED_ROOTS:
        return True
    return isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and isinstance(n.right, ast.Constant) and isinstance(n.right.value, str)


def hidden_patterns(repo: Path, pipeline_yaml: Path | None = None) -> dict:
    """Patterns of the scan of 2026-11-17 (docs/audits/HIDDEN_DEPENDENCIES_SCAN.md) in the scripts that phases run:
    (b) names of scratch areas outside the roots of the run ("repro_tmp", "x1_scratch", ".pkl"),
    (c) reads whose path is not a literal, as (script, function, line),
    (e) paths relative to the old data tree (`..`, `../data`, `data/external`...),
    (f) a root derived from `storage_root` inside a phase script (D200 E34): the rerun reads pre-acquired inputs through keys that
        `load_paths` resolves like the input declared in pipeline.yaml (e.g. `isimip_sets_dir`), never through `storage_root / "..."`."""
    repo = Path(repo)
    pl = yaml.safe_load(Path(pipeline_yaml or repo / "config" / "pipeline.yaml").read_text(encoding="utf-8"))
    out = {"scratch": [], "indirect": [], "relative_data": [], "storage_root": []}
    seen = set()
    for ph in pl["phases"]:
        for f in phase_scripts(ph, repo):
            if f in seen or not f.exists():
                continue
            seen.add(f)
            try:
                tree = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            parents = {}
            for node in ast.walk(tree):
                for ch in ast.iter_child_nodes(node):
                    parents[ch] = node

            def func_of(n):
                while n in parents:
                    n = parents[n]
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        return n.name
                return "<module>"

            for n in ast.walk(tree):
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 200 and "\n" not in n.value:
                    v = n.value
                    if v == "storage_root":
                        out["storage_root"].append((f.name, func_of(n), n.lineno, v))
                    if "repro_tmp" in v or "x1_scratch" in v or ".pkl" in v:
                        out["scratch"].append((f.name, func_of(n), n.lineno, v))
                    if v == ".." or v.startswith("../") or v.startswith("..\\") or DATA_RE.search(v):
                        out["relative_data"].append((f.name, func_of(n), n.lineno, v))
                if isinstance(n, ast.Call):
                    fn = n.func.attr if isinstance(n.func, ast.Attribute) else (n.func.id if isinstance(n.func, ast.Name) else "")
                    if fn in READ_FUNCS and n.args and not _literal_path(n.args[0]):
                        out["indirect"].append((f.name, func_of(n), n.lineno, fn))
    return out


def _token_names(pl: dict) -> list:
    """[(phase index, basename or glob)] of the input and output tokens of pipeline.yaml, plus the pinned inputs (index 0)."""
    out = []
    for i, ph in enumerate(pl["phases"]):
        for t in list(ph.get("inputs", [])) + list(ph.get("outputs", [])):
            kind, _, val = t.partition(":")
            if kind != "phase":
                out.append((i, val.replace("{iso}", "*").replace("\\", "/").split("/")[-1]))
    for p in pl.get("pinned_inputs", []):
        out.append((0, p["token"].partition(":")[2].split("/")[-1]))
    return out


def check_other(repo: Path, pl: dict, allow_by: dict, raws_all: set) -> list:
    """Closure of the reads of every other extension: [(phase, script, name)] left without declared input/output, raw source, versioned
    file or allowlist item."""
    repo = Path(repo)
    skip = {".git", "__pycache__", "node_modules", ".pytest_cache"}
    versioned = {p.name for p in repo.rglob("*") if p.is_file() and not (skip & set(p.relative_to(repo).parts)) and p.suffix in (".txt", ".md", ".yaml", ".yml", ".json")}
    tokens = _token_names(pl)
    left = []
    for i, ph in enumerate(pl["phases"]):
        for f in phase_scripts(ph, repo):
            for name in sorted(other_names(f)):
                if any(j <= i and fnmatch.fnmatch(name, g) for j, g in tokens) or name in raws_all or name in versioned:
                    continue
                a = allow_by.get(name)
                if a and (a["producer"] in ("raw", "self", "optional") or {p["name"]: k for k, p in enumerate(pl["phases"])}.get(a["producer"], 10**6) <= i):
                    continue
                left.append((ph["name"], f.name, name))
    return left


def check(repo: Path, pipeline_yaml: Path | None = None, allow_yaml: Path | None = None, sources_yaml: Path | None = None) -> dict:
    """{"unresolved": [(phase, script, name)], "n_reads": int, "by_rule": {rule: n}, "allow_unused": [names]}."""
    repo = Path(repo)
    pl = yaml.safe_load(Path(pipeline_yaml or repo / "config" / "pipeline.yaml").read_text(encoding="utf-8"))
    allow = yaml.safe_load(Path(allow_yaml or repo / "config" / "read_closure_allow.yaml").read_text(encoding="utf-8"))["allow"]
    allow_by = {a["name"]: a for a in allow}
    raws = raw_names(Path(sources_yaml or repo / "config" / "sources.yaml"))
    versioned = versioned_names(repo)
    order = {ph["name"]: i for i, ph in enumerate(pl["phases"])}
    declared_at = {}  # name -> index of the first phase that declares it as an output
    for i, ph in enumerate(pl["phases"]):
        for o in ph.get("outputs", []):
            kind, _, val = o.partition(":")
            if kind in ("tables", "processed", "geo", "article", "raw", "review"):
                declared_at.setdefault(val.replace("{iso}", "*").split("/")[-1], i)
    unresolved, by_rule, used, n = [], {"declared": 0, "raw": 0, "versioned": 0, "allowlist": 0}, set(), 0
    for i, ph in enumerate(pl["phases"]):
        for f in phase_scripts(ph, repo):
            for name in sorted(literal_names(f)):
                n += 1
                if name in declared_at and declared_at[name] <= i:
                    by_rule["declared"] += 1
                elif name in raws:
                    by_rule["raw"] += 1
                elif name in versioned:
                    by_rule["versioned"] += 1
                elif name in allow_by and (allow_by[name]["producer"] in ("raw", "self", "optional") or order.get(allow_by[name]["producer"], 10**6) <= i):
                    by_rule["allowlist"] += 1
                    used.add(name)
                else:
                    unresolved.append((ph["name"], f.name, name))
    raws_all = {x.replace("\\", "/").split("/")[-1] for x in _strings(yaml.safe_load(Path(sources_yaml or repo / "config" / "sources.yaml").read_text(encoding="utf-8"))) if OTHER_RE.match(x)}
    other_left = check_other(repo, pl, allow_by, raws_all)
    other_used = {a for a in allow_by if any(a in other_names(f) for ph in pl["phases"] for f in phase_scripts(ph, repo))}
    unresolved += other_left
    hidden = hidden_patterns(repo, pipeline_yaml)
    ind_allow = {(a["script"], a["function"]) for a in yaml.safe_load(Path(allow_yaml or repo / "config" / "read_closure_allow.yaml").read_text(encoding="utf-8")).get("indirect_reads", [])}
    scr_allow = [(a["script"], a["contains"]) for a in yaml.safe_load(Path(allow_yaml or repo / "config" / "read_closure_allow.yaml").read_text(encoding="utf-8")).get("scratch_names", [])]
    hidden_unresolved = [("relative_data", *x) for x in hidden["relative_data"]]
    hidden_unresolved += [("scratch", *x) for x in hidden["scratch"] if not any(x[0] == s and c in x[3] for s, c in scr_allow)]
    sr_allow = {a["script"] for a in yaml.safe_load(Path(allow_yaml or repo / "config" / "read_closure_allow.yaml").read_text(encoding="utf-8")).get("storage_root_roots", [])}
    hidden_unresolved += [("storage_root", *x) for x in hidden["storage_root"] if x[0] not in sr_allow]
    hidden_unresolved += [("indirect", *x) for x in hidden["indirect"] if (x[0], x[1]) not in ind_allow]
    used_ind = {(x[0], x[1]) for x in hidden["indirect"]}
    return {"unresolved": unresolved, "n_reads": n, "by_rule": by_rule, "allow_unused": sorted(set(allow_by) - used - other_used),
            "hidden": hidden, "hidden_unresolved": hidden_unresolved, "indirect_allow_unused": sorted(ind_allow - used_ind)}
