"""RUN_REPORT.json and RUN_REPORT.md of a pipeline run (D200 E19): one entry per phase with start, end, duration,
status, number of outputs, sha256 of the outputs and the peak memory of the phase when it can be measured."""

import json
import time
from pathlib import Path


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class RunReport:
    def __init__(self, directory: Path, country: str, mode: str):
        self.dir = Path(directory)
        self.run = {"country": country, "mode": mode, "started": _now(), "finished": None, "status": "running", "phases": []}
        self._t0 = {}

    def start(self, phase: str) -> None:
        self._t0[phase] = (time.time(), _now())

    def end(self, phase: str, status: str, outputs: dict | None = None, peak_mb: float | None = None, error: str | None = None) -> None:
        t0, started = self._t0.pop(phase, (time.time(), _now()))
        outs = dict(outputs or {})
        self.run["phases"].append({"phase": phase, "started": started, "finished": _now(), "duration_s": round(time.time() - t0, 2), "status": status,
                                   "n_outputs": len(outs), "output_sha256": outs, "peak_memory_mb": None if peak_mb is None else round(peak_mb, 1),
                                   **({"error": error} if error else {})})
        self.write()

    def finish(self, status: str, resume: str | None = None) -> None:
        ran = [p["phase"] for p in self.run["phases"] if p["status"] != "skipped"]
        if ran:
            self.run["first_phase_run"] = ran[0]  # the phase where a resumption starts (E26)
        self.run["finished"] = _now()
        self.run["status"] = status
        if resume:
            self.run["resume"] = resume
        self.write()

    def write(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        jp = self.dir / "RUN_REPORT.json"
        runs = []
        if jp.exists():
            try:
                runs = json.loads(jp.read_text(encoding="utf-8")).get("runs", [])
            except (ValueError, OSError):
                runs = []
        runs = [r for r in runs if r.get("started") != self.run["started"]] + [self.run]
        jp.write_text(json.dumps({"runs": runs}, indent=1), encoding="utf-8")
        (self.dir / "RUN_REPORT.md").write_text(self.markdown(), encoding="utf-8")

    def markdown(self) -> str:
        r = self.run
        lines = [f"# RUN_REPORT: {r['country']} ({r['mode']})", "", f"Started {r['started']}; finished {r['finished'] or '-'}; status **{r['status']}**.", ""]
        if r.get("resume"):
            lines += [f"**Resume:** {r['resume']}", ""]
        lines += ["| Phase | Start | End | Duration (s) | Status | Outputs | Peak memory (MB) |", "|---|---|---|---:|---|---:|---:|"]
        for p in r["phases"]:
            lines.append(f"| {p['phase']} | {p['started']} | {p['finished']} | {p['duration_s']} | {p['status']} | {p['n_outputs']} | "
                         f"{'n/a' if p['peak_memory_mb'] is None else p['peak_memory_mb']} |")
        if r.get("notes"):
            lines += ["", "## Notes", ""]
            for k, v in r["notes"].items():
                if k == "resumption" and isinstance(v, dict):
                    lines.append(f"- **resumption**: starts at phase {r.get('first_phase_run', '-')}; HEAD `{v.get('head', '')}`; reason: {v.get('reason', '')}")
                elif isinstance(v, list):
                    lines.append(f"- **{k}** ({len(v)}): " + "; ".join(f"{i['key']} -> {i['path']}" if isinstance(i, dict) else str(i) for i in v))
                else:
                    lines.append(f"- **{k}**: {v}")
        lines += ["", "## sha256 of the outputs", ""]
        for p in r["phases"]:
            if p["output_sha256"]:
                items = list(p["output_sha256"].items())
                lines.append(f"- **{p['phase']}**: " + "; ".join(f"{k} `{(v or 'missing')[:16]}`" for k, v in items[:40])
                             + (f" (+{len(items) - 40} more, see the JSON)" if len(items) > 40 else ""))
            if p.get("error"):
                lines.append(f"- **{p['phase']}** error: {p['error']}")
        return "\n".join(lines) + "\n"
