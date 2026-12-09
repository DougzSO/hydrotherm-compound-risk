"""Run the CRAEI pipeline for one country, phase by phase (Phase 7, docs/PIPELINE.md).

    python main.py BRA                     # every phase except the long ones; completed phases are skipped
    python main.py Brazil --dry-run        # print the plan, run nothing
    python main.py BRA --only w3,w4        # only these phases (long phases included) plus the headline check
    python main.py BRA --force coexposure  # re-run a phase even if its hash is unchanged
    python main.py BRA --adopt             # record the hashes of outputs that already exist (first use)
    python main.py BRA --list              # phases and their state
    python main.py BRA --all --dry-run     # every phase, long ones included (acquire, indices, hydro), in order
    python main.py BRA --from-scratch      # the whole chain on empty output roots (refuses a non-empty root)
    python main.py BRA --all --acquire-test  # the acquire phase becomes: sha256 of the raw data + one small file per source

Every real run writes RUN_REPORT.json and RUN_REPORT.md (start, end, duration, status, outputs and their sha256, peak
memory) to the interim directory and stops at the first failure, saying where to resume.

Completed phase = declared outputs present and the recorded hash (inputs, scripts, configuration) unchanged:
"[SKIP] <phase>: saídas presentes, hash igual". `check_headlines` is always the last phase and never skipped.
Countries that are not implemented (PRT, IND) stop with an explicit error before any phase runs.
"""

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))

from craei.config import CONFIG_DIR, load_paths  # noqa: E402
from craei.countries import CountryNotImplemented, load_country  # noqa: E402
from craei.pipeline import Context, Pipeline, PipelineError, check_from_scratch, load_phases  # noqa: E402


def build_context(iso: str) -> Context:
    paths = load_paths()
    data_root = Path(paths["data_root"])
    return Context(
        repo=REPO,
        roots={"processed": Path(paths["processed_dir"]), "tables": Path(paths["outputs_tables_dir"]),
               "geo": data_root / "external" / "geo", "article": Path(paths["outputs_dir"]) / "article",
               "raw": Path(paths["raw_dir"]), "review": Path(paths["outputs_review_dir"])},
        path_keys={k: v for k, v in paths.items() if isinstance(v, str)},
        state_path=Path(paths["interim_dir"]) / f"pipeline_state_{iso}.json",
        config_files=[CONFIG_DIR / "countries" / f"{iso}.yaml", CONFIG_DIR / "params.yaml"],
        iso=iso, report_dir=Path(paths["interim_dir"]))


def output_roots(ctx: Context, acquire_test: bool = False) -> dict:
    """Roots that a from-scratch run writes; raw is an input (not checked) when --acquire-test replaces the downloads."""
    roots = {k: v for k, v in ctx.roots.items() if not (acquire_test and k == "raw")}
    roots["x_dir"] = Path(ctx.path_keys["x_dir"])
    roots["interim"] = ctx.state_path.parent
    return roots


def acquire_test_runner(default, ctx=None):
    """Runner that replaces the `acquire` phase by the acquire test (D200 E16) and leaves the other phases alone."""
    def run(ph):
        if ph.name == "acquire":
            from craei.acquire import acquire_test

            acquire_test.run(load_paths(), notes=ctx.notes if ctx is not None else None)
            return
        default(ph)
    return run


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("country", help="ISO code or name (BRA, Brazil)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, run nothing")
    ap.add_argument("--force", action="append", default=[], metavar="PHASE", help="re-run this phase (repeatable)")
    ap.add_argument("--only", help="comma-separated phases to run (long phases included)")
    ap.add_argument("--adopt", action="store_true", help="record the hashes of existing outputs, run nothing")
    ap.add_argument("--list", action="store_true", help="list the phases")
    ap.add_argument("--all", action="store_true", dest="all_phases", help="select every phase, long ones included (acquire, indices, hydro)")
    ap.add_argument("--from-scratch", action="store_true", help="--all on empty output roots; refuses to run if any output root exists and is not empty")
    ap.add_argument("--acquire-test", action="store_true", help="the acquire phase checks the existing raw sha256 and fetches one small file per source (no bulk download)")
    ap.add_argument("--resume-reason", metavar="TEXT", help="mark this run as a resumption and record the reason, the HEAD and the first phase run in RUN_REPORT (E26)")
    ap.add_argument("--preflight", action="store_true", help="read-only check of every input and root of a from-scratch run (E23); runs no phase")
    args = ap.parse_args(argv)
    try:
        country = load_country(args.country)
    except CountryNotImplemented as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 2
    phases = load_phases(CONFIG_DIR / "pipeline.yaml")
    ctx = build_context(country["iso"])
    if args.preflight:
        from craei import preflight

        ok, _ = preflight.run(ctx, phases, load_paths(), output_roots(ctx, acquire_test=True), resume=bool(args.resume_reason))
        return 0 if ok else 1
    if args.from_scratch:
        args.all_phases = True
        try:
            check_from_scratch(output_roots(ctx, acquire_test=args.acquire_test))
        except PipelineError as e:
            print(f"ERRO: {e}", file=sys.stderr)
            return 1
    if args.resume_reason:
        import subprocess

        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        ctx.notes["resumption"] = {"head": head, "reason": args.resume_reason}
    pipe = Pipeline(phases, ctx)
    if args.acquire_test:
        pipe.runner = acquire_test_runner(pipe.runner, ctx)
    if args.list:
        for p in phases:
            print(f"{p.name:12s} {'long ' if p.long else '     '}{'always ' if p.always else ''}{p.description}")
        return 0
    only = [n for n in args.only.split(",") if n] if args.only else None
    try:
        pipe.run(only=only, force=args.force, dry_run=args.dry_run, adopt=args.adopt, all_phases=args.all_phases)
    except PipelineError as e:
        print(f"ERRO: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
