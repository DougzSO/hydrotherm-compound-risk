"""`python -m craei.acquire status [--watch [SECONDS]] [--file PATH]` and `python -m craei.acquire ons [--out DIR]`."""

import argparse
import json
import sys
import time
from pathlib import Path


def default_status_path() -> Path:
    from craei.config import load_paths

    return Path(load_paths()["isimip_staging_dir"]) / "status.json"


def _fmt_bytes(n) -> str:
    n = float(n or 0)
    for u in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or u == "GiB":
            return f"{n:.1f} {u}"
        n /= 1024
    return ""


def _fmt_eta(s) -> str:
    return "-" if s is None else f"{int(s) // 60}m{int(s) % 60:02d}s"


def render(snap: dict) -> str:
    lines = [f"{'file':<48} {'state':<12} {'bytes':>12} {'total':>12} {'speed/s':>12} {'ETA':>8}"]
    for name, f in sorted(snap["files"].items()):
        lines.append(f"{name[:48]:<48} {f['state']:<12} {_fmt_bytes(f['bytes']):>12} {_fmt_bytes(f['total']):>12} "
                     f"{_fmt_bytes(f['speed_bps']):>12} {_fmt_eta(f['eta_s']):>8}")
    lines.append(f"{'TOTAL':<48} {snap['state']:<12} {_fmt_bytes(snap['bytes']):>12} {_fmt_bytes(snap['total']):>12} "
                 f"{_fmt_bytes(snap['speed_bps']):>12} {_fmt_eta(snap['eta_s']):>8}   updated {snap['updated_utc']}")
    return "\n".join(lines)


def status(path: Path, watch: float | None) -> int:
    while True:
        if not path.exists():
            print(f"no status file at {path}")
            return 1
        snap = json.loads(path.read_text(encoding="utf-8"))
        print(render(snap), flush=True)
        if not watch or snap["state"] in ("done", "failed"):
            return 2 if snap["state"] == "failed" else 0
        time.sleep(watch)
        print()


SOURCES_YAML = Path(__file__).resolve().parents[3] / "config" / "sources.yaml"


def expand_root(root: str) -> Path:
    """Expands `{storage_root}` with the key of config/paths.local.yaml."""
    from craei.config import load_paths

    return Path(root.replace("{storage_root}", str(load_paths()["storage_root"])))


def _inside_storage(root: Path) -> bool:
    from craei.config import load_paths

    base = Path(load_paths()["storage_root"]).resolve()
    r = root.resolve()
    return base in r.parents and r.relative_to(base).parts[0].startswith("CRAEI_")


def isimip_plan(a) -> int:
    import yaml

    from craei.acquire import isimip_layer as L

    cfg = yaml.safe_load(SOURCES_YAML.read_text(encoding="utf-8"))["isimip_sets"][a.set]
    root = expand_root(cfg["root"])
    meta_extra = {}
    if "manifest" in cfg:  # B12 extension sets: global source paths and expected cutout sha256 from manifest_extension_b12.json
        from craei.config import load_paths

        items, expected = L.plan_from_manifest(a.set, cfg, Path(load_paths()["raw_dir"]) / cfg["manifest"], limit=a.limit)
        missing, meta_extra = [], {"expected_sha256": expected}
    else:
        items, missing = L.plan_set(a.set, cfg, default_ratio=cfg.get("default_crop_ratio"))
    out = a.out or root / "_status" / f"plan_{a.set}.json"
    L.write_plan(out, a.set, items, cfg.get("bbox"), meta={"missing": missing, "requires_approval": bool(cfg.get("requires_approval")), "root": str(root), **meta_extra})
    print(f"{a.set}: {len(items)} files, {sum(i.size for i in items) / 2**30:.2f} GiB global, missing combinations: {len(missing)}; plan {out}")
    return 0


def isimip_get(a) -> int:
    import json
    import os
    import subprocess

    from craei.acquire import core
    from craei.acquire import isimip_layer as L

    set_name, bbox, items, meta = L.read_plan(a.plan)
    root = a.root or Path(meta["root"])
    if meta.get("requires_approval") and not a.approved_by_author:
        print(f"set {set_name} requires the author's approval (--approved-by-author); nothing started", file=sys.stderr)
        return 3
    if root.resolve() != Path(meta["root"]).resolve() and not _inside_storage(root):
        print("destination outside <storage_root>/CRAEI_*", file=sys.stderr)
        return 3
    status_dir = root / "_status"
    status_dir.mkdir(parents=True, exist_ok=True)
    if a.detach:
        state = json.dumps(core.code_state())
        cmd = [sys.executable, "-m", "craei.acquire", "isimip-get", str(a.plan.resolve()), "--root", str(root), "--code-state", state]
        if a.concurrency:
            cmd += ["--concurrency", str(a.concurrency)]
        if a.approved_by_author:
            cmd.append("--approved-by-author")
        flags = 0
        if os.name == "nt":
            flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        log = open(status_dir / f"run_{set_name}.log", "ab")
        p = subprocess.Popen(cmd, cwd=str(root), stdout=log, stderr=log, stdin=subprocess.DEVNULL, creationflags=flags, close_fds=True)
        core.atomic_write_text(status_dir / f"{set_name}.pid", str(p.pid))
        print(f"started PID {p.pid}; status {status_dir / 'status.json'}; log {status_dir / f'run_{set_name}.log'}")
        return 0
    if a.code_state:
        core.set_code_state(json.loads(a.code_state))
    opt = core.Options(concurrency=a.concurrency or 3)
    from craei.acquire import isimip_layer as L2

    summary = L2.run_set(set_name, items, root, bbox=bbox, opt=opt, status_path=status_dir / "status.json", bar=False)
    print(json.dumps(summary, indent=1))
    return 1 if summary["failed"] else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m craei.acquire")
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status", help="print the progress table")
    st.add_argument("--file", type=Path)
    st.add_argument("--watch", type=float, nargs="?", const=5.0, help="refresh every N seconds (default 5) until done")
    on = sub.add_parser("ons", help="stage the ONS sources of config/sources.yaml (nothing is adopted)")
    on.add_argument("--out", type=Path)
    pl = sub.add_parser("isimip-plan", help="query the ISIMIP catalogue for a set of config/sources.yaml and write the plan (no download)")
    pl.add_argument("set")
    pl.add_argument("--out", type=Path)
    pl.add_argument("--limit", type=int, help="B12 manifest sets only: stop after this many catalogue files (test)")
    ge = sub.add_parser("isimip-get", help="download a plan (resumes); --detach runs it in a separate process")
    ge.add_argument("plan", type=Path)
    ge.add_argument("--root", type=Path)
    ge.add_argument("--concurrency", type=int)
    ge.add_argument("--detach", action="store_true")
    ge.add_argument("--approved-by-author", action="store_true", help="required for sets marked requires_approval")
    ge.add_argument("--code-state", help="JSON of the code state (set by the launcher of a detached run)")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        return status(a.file or default_status_path(), a.watch)
    if a.cmd == "isimip-plan":
        return isimip_plan(a)
    if a.cmd == "isimip-get":
        return isimip_get(a)
    from craei.acquire import ons

    out = a.out or default_status_path().parent / "ons"
    _, recs, fails = ons.stage(out, status_path=default_status_path())
    for r in recs:
        print(f"{r['outcome']:<10} {r['source']}")
    for f in fails:
        print("FAILED", f, file=sys.stderr)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
