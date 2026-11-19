"""Scan of the path keys that phase scripts use (D200 E36, K2).

For every phase script, each `paths["key"]` / `paths.get("key")` (any subscript or `.get` whose string is a key returned by
`load_paths`) is collected with the phases that use it. `config/path_keys.yaml` classifies every key by how the data behind it is covered:
  run_root        a root the run writes (data_clean, interim, processed, outputs, x_dir, tmp): outputs of the phases
  declared_input  a read-only input the pipeline declares as input token (raw:, config:, pinned_inputs) of the phases that read it
  readonly_key    a read-only key of load_paths (isimip_sets_dir, epe_reference_dir, ...) and the declared input it equals
  not_run         a key of a command that a rerun does not run (acquisition, archive)
A key a phase script uses that is not classified is returned as unresolved. `python -m craei.path_keys [--write FILE]` prints or writes
the table (docs/audits/PATH_KEYS_SCAN.md) with the directory each key resolves to in the clone.
"""

import argparse
import ast
from pathlib import Path

import yaml

from craei.read_closure import phase_scripts


def used_keys(repo: Path, known: set, pipeline_yaml: Path | None = None) -> dict:
    """{key: {phase: {script names}}} of the keys in `known` used by the scripts that phases run."""
    repo = Path(repo)
    pl = yaml.safe_load(Path(pipeline_yaml or repo / "config" / "pipeline.yaml").read_text(encoding="utf-8"))
    out = {}
    for ph in pl["phases"]:
        for f in phase_scripts(ph, repo):
            if not f.exists():
                continue
            try:
                tree = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            for n in ast.walk(tree):
                key = None
                if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
                    key = n.slice.value
                elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                    key = n.args[0].value
                if key in known:
                    out.setdefault(key, {}).setdefault(ph["name"], set()).add(f.name)
    return out


def scan(repo: Path, paths: dict, classes_yaml: Path | None = None, pipeline_yaml: Path | None = None) -> dict:
    """{"rows": [...], "unresolved": [(key, phases)]}; `paths` is the dict returned by load_paths()."""
    repo = Path(repo)
    classes = yaml.safe_load(Path(classes_yaml or repo / "config" / "path_keys.yaml").read_text(encoding="utf-8"))["keys"]
    known = {k for k, v in paths.items() if isinstance(v, str)}
    used = used_keys(repo, known, pipeline_yaml)
    pl = yaml.safe_load(Path(pipeline_yaml or repo / "config" / "pipeline.yaml").read_text(encoding="utf-8"))
    order = [p["name"] for p in pl["phases"]]
    rows, unresolved = [], []
    for key in sorted(used):
        c = classes.get(key)
        phases = sorted(used[key], key=order.index)
        rows.append({"key": key, "dir": paths[key], "phases": phases, "kind": (c or {}).get("kind", "UNCLASSIFIED"), "covered_by": (c or {}).get("covered_by", "")})
        if c is None:
            unresolved.append((key, phases))
    unused = sorted(set(classes) - set(used))
    return {"rows": rows, "unresolved": unresolved, "unused_classes": unused}


def markdown(res: dict, remaining=("x9", "figs_x", "headlines")) -> str:
    out = ["| Key | Resolved directory (clone) | Phases | Kind | Covered by |", "|---|---|---|---|---|"]
    for r in res["rows"]:
        mark = " (remaining)" if set(r["phases"]) & set(remaining) else ""
        out.append(f"| `{r['key']}` | `{r['dir']}` | {', '.join(r['phases'])}{mark} | {r['kind']} | {r['covered_by']} |")
    return "\n".join(out)


def main() -> int:
    from craei.config import load_paths

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", help="write the table to this file")
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    res = scan(repo, load_paths())
    text = markdown(res)
    print(text)
    print("unresolved:", res["unresolved"])
    if a.write:
        Path(a.write).write_text(text + "\n", encoding="utf-8", newline="\n")
    return 1 if res["unresolved"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
