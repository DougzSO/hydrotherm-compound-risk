"""Generic, reproducible acquisition of one external file (X6 prep, D184 A1/A1b/A2/A5).

Every external datum is a `Source` (URL, optional alternatives, optional expected sha256) fetched by
`fetch`: staged in `.part` (blocks of 8 MiB by default), resumed by HTTP Range when the server accepts,
checked against the expected size and hash, retried with growing waits, written atomically, and recorded
in a `SOURCE.json` next to the file (URL, UTC access date, sha256, bytes, HTTP status, ETag, Last-Modified,
code commit, dirty-tree flag, attempts, `fallback_of`). A second run downloads nothing when nothing changed
(sha256 or ETag). Live sets are staged, compared with what is on disk and never adopted here (A2).

Progress goes to `ProgressTracker`: a tqdm bar and `status.json` (at most one write every 5 s), which
`python -m craei.acquire status` prints. The tracker is independent of the ONS code so the ISIMIP
downloader can reuse it.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests

BLOCK_BYTES = 8 * 1024 * 1024
READ_BYTES = 64 * 1024
SOURCE_FILE = "SOURCE.json"
ACTIVE = {"downloading", "job"}


class AcquireError(RuntimeError):
    """A download failed in a way the caller must see (no partial file is left behind)."""


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    filename: str
    sha256: str | None = None  # expected sha256, when known
    checksum: str | None = None  # expected hash of another algorithm (ISIMIP publishes sha512), checked when given
    checksum_type: str = "sha512"
    alternatives: tuple[str, ...] = ()  # fallback URLs, tried in order when the primary fails
    license: str | None = None
    group: str = ""


@dataclass
class Options:
    block_bytes: int = BLOCK_BYTES
    concurrency: int = 3
    retries: int = 4
    backoff_s: float = 2.0  # wait before retry k is backoff_s * 2**(k-1)
    timeout_s: float = 60.0
    max_bytes_per_s: float | None = None  # optional shared bandwidth limit
    status_interval_s: float = 5.0


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    for k in range(10):  # Windows refuses os.replace while a reader or another writer holds the target
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if k == 9:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.05 * (k + 1))


_fixed_code_state: dict | None = None


def set_code_state(state: dict | None) -> None:
    """Fix the code state once (a detached download then never touches the repository again, D185 B4)."""
    global _fixed_code_state
    _fixed_code_state = state


def code_state(repo: Path | None = None) -> dict:
    """Commit of the code and whether the tree has uncommitted changes (tracked or untracked)."""
    if _fixed_code_state is not None:
        return dict(_fixed_code_state)
    cwd = str(repo or Path(__file__).resolve().parents[3])
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, timeout=20).stdout.strip()
        return {"code_commit": commit or None, "tree_dirty": bool(dirty) if commit else None}
    except (OSError, subprocess.SubprocessError):
        return {"code_commit": None, "tree_dirty": None}


# ---------------------------------------------------------------------------------------------- progress
class ProgressTracker:
    """Thread-safe progress: tqdm bar plus `status.json`, rewritten at most every `interval_s`."""

    def __init__(self, status_path: Path | None, interval_s: float = 5.0, bar: bool = True, clock: Callable[[], float] = time.monotonic,
                 heartbeat: bool = False):
        self.path = Path(status_path) if status_path else None
        self.interval = interval_s
        self.clock = clock
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.files: dict[str, dict] = {}
        self.t0 = clock()
        self.last_write = -1e18
        self.writes = 0
        self.bar = None
        self._stop = threading.Event()
        self._hb = None
        if heartbeat and self.path is not None:
            self._hb = threading.Thread(target=self._beat, daemon=True)
            self._hb.start()
        if bar:
            try:
                from tqdm import tqdm

                self.bar = tqdm(total=0, unit="B", unit_scale=True, unit_divisor=1024, disable=None, desc="acquire")
            except ImportError:  # pragma: no cover
                self.bar = None

    def add(self, name: str, total: int | None = None) -> None:
        with self.lock:
            self.files[name] = {"state": "pending", "bytes": 0, "total": total, "speed_bps": 0.0, "eta_s": None, "t_start": None}
            if self.bar is not None and total:
                self.bar.total = (self.bar.total or 0) + total
                self.bar.refresh()
        self._flush(force=True)

    def set_total(self, name: str, total: int | None) -> None:
        with self.lock:
            f = self.files[name]
            if self.bar is not None and total:
                self.bar.total = (self.bar.total or 0) - (f["total"] or 0) + total
            f["total"] = total

    def start(self, name: str, resumed_bytes: int = 0) -> None:
        with self.lock:
            f = self.files[name]
            f.update(state="downloading", bytes=resumed_bytes, t_start=self.clock(), base=resumed_bytes)
            if self.bar is not None and resumed_bytes:
                self.bar.update(resumed_bytes)
        self._flush()

    def update(self, name: str, nbytes: int) -> None:
        """`nbytes` = bytes added since the last call."""
        with self.lock:
            f = self.files[name]
            f["bytes"] += nbytes
            dt = max(self.clock() - (f["t_start"] or self.clock()), 1e-9)
            f["speed_bps"] = (f["bytes"] - f.get("base", 0)) / dt
            if f["total"] and f["speed_bps"] > 0:
                f["eta_s"] = max(f["total"] - f["bytes"], 0) / f["speed_bps"]
            if self.bar is not None:
                self.bar.update(nbytes)
        self._flush()

    def mark(self, name: str, state: str, note: str | None = None) -> None:
        """Set a non-transfer state (for instance `job`: waiting for a server-side cutout); the heartbeat keeps status.json fresh."""
        with self.lock:
            self.files[name].update(state=state, **({"note": note} if note else {}))
        self._flush(force=True)

    def finish(self, name: str, state: str = "done", note: str | None = None) -> None:
        with self.lock:
            f = self.files[name]
            f["state"] = state
            f["eta_s"] = 0 if state in ("done", "cached") else None
            if note:
                f["note"] = note
        self._flush(force=True)

    def _beat(self) -> None:
        """While anything downloads, rewrite status.json every interval even if no block arrived (a stalled transfer stays visible)."""
        while not self._stop.wait(self.interval):
            with self.lock:
                active = any(f["state"] in ACTIVE for f in self.files.values())
            if active:
                self._flush(force=True)

    def close(self) -> None:
        self._stop.set()
        self._flush(force=True)
        if self.bar is not None:
            self.bar.close()

    def snapshot(self) -> dict:
        with self.lock:
            files = {k: {kk: vv for kk, vv in v.items() if kk not in ("t_start", "base")} for k, v in self.files.items()}
        done = sum(v["bytes"] for v in files.values())
        total = sum(v["total"] or 0 for v in files.values())
        elapsed = self.clock() - self.t0
        speed = sum(v["speed_bps"] for v in files.values() if v["state"] == "downloading")
        eta = (total - done) / speed if speed > 0 and total >= done else None
        states = {v["state"] for v in files.values()}
        overall = "failed" if "failed" in states else "downloading" if states & ACTIVE else "pending" if "pending" in states else "done"
        return {"updated_utc": utc_now(), "state": overall, "bytes": done, "total": total, "speed_bps": speed, "eta_s": eta,
                "elapsed_s": elapsed, "files": files}

    def _flush(self, force: bool = False) -> None:
        if self.path is None:
            return
        now = self.clock()
        with self.lock:
            if not force and now - self.last_write < self.interval:
                return
            self.last_write = now
        snap = self.snapshot()
        with self.write_lock:
            atomic_write_text(self.path, json.dumps(snap, indent=1))
            self.writes += 1


class _Limiter:
    """Shared bandwidth limit (bytes per second across threads)."""

    def __init__(self, bps: float | None):
        self.bps, self.lock, self.next = bps, threading.Lock(), 0.0

    def wait(self, n: int) -> None:
        if not self.bps:
            return
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + n / self.bps
        if start > now:
            time.sleep(start - now)


# --------------------------------------------------------------------------------------------- download
class _Retryable(Exception):
    pass


def _head(url: str, opt: Options) -> dict:
    """Server metadata (HEAD). Never raises for 405/403: some servers refuse HEAD; the GET still works."""
    try:
        r = requests.head(url, allow_redirects=True, timeout=opt.timeout_s)
    except requests.RequestException as e:
        raise _Retryable(f"{type(e).__name__}: {e}") from e
    if r.status_code in (404, 410):
        raise AcquireError(f"HTTP {r.status_code} for {url}")
    if r.status_code >= 500 or r.status_code == 429:
        raise _Retryable(f"HTTP {r.status_code}")
    if r.status_code >= 400:
        return {"status": r.status_code}
    h = r.headers
    return {"status": r.status_code, "etag": h.get("ETag"), "last_modified": h.get("Last-Modified"),
            "length": int(h["Content-Length"]) if h.get("Content-Length", "").isdigit() else None,
            "ranges": h.get("Accept-Ranges", "").lower() == "bytes"}


def _stream(url: str, part: Path, meta: dict, opt: Options, tracker: ProgressTracker, name: str, lim: _Limiter) -> dict:
    """One pass over the URL into `part`, resuming when possible. Returns the response facts."""
    have = part.stat().st_size if part.exists() else 0
    # Range is tried whenever a .part exists: some servers (files.isimip.org) answer 206 without announcing
    # Accept-Ranges on HEAD; one that ignores it answers 200 and the transfer restarts below.
    headers = {"Range": f"bytes={have}-"} if have else {}
    try:
        with requests.get(url, stream=True, headers=headers, timeout=opt.timeout_s, allow_redirects=True) as r:
            if r.status_code in (404, 410):
                raise AcquireError(f"HTTP {r.status_code} for {url}")
            if r.status_code == 416 and have:  # range not satisfiable: .part is complete or stale
                if meta.get("length") == have:
                    return {"status": 200, "etag": meta.get("etag"), "last_modified": meta.get("last_modified"), "resumed": have}
                part.unlink(missing_ok=True)
                raise _Retryable("HTTP 416 (stale .part removed)")
            if r.status_code >= 500 or r.status_code == 429:
                raise _Retryable(f"HTTP {r.status_code}")
            if r.status_code >= 400:
                raise AcquireError(f"HTTP {r.status_code} for {url}")
            resumed = have if r.status_code == 206 else 0
            if headers and r.status_code == 200:  # server ignored the Range header: start over
                part.unlink(missing_ok=True)
            length = r.headers.get("Content-Length")
            total = (resumed + int(length)) if length and length.isdigit() else meta.get("length")
            tracker.set_total(name, total)
            tracker.start(name, resumed)
            mode = "ab" if resumed else "wb"
            got = 0
            # the file is written in blocks of opt.block_bytes (buffer size); the socket is read in smaller pieces so
            # progress and the bandwidth limit follow a slow link instead of waiting for a whole block
            with open(part, mode, buffering=opt.block_bytes) as f:
                try:
                    for chunk in r.iter_content(chunk_size=min(opt.block_bytes, READ_BYTES)):
                        if not chunk:
                            continue
                        lim.wait(len(chunk))
                        f.write(chunk)
                        got += len(chunk)
                        tracker.update(name, len(chunk))
                finally:
                    f.flush()
            if length and length.isdigit() and got != int(length):
                raise _Retryable(f"truncated response: got {got} of {length} bytes")
            return {"status": r.status_code, "etag": r.headers.get("ETag") or meta.get("etag"),
                    "last_modified": r.headers.get("Last-Modified") or meta.get("last_modified"), "resumed": resumed, "total": total}
    except requests.exceptions.ChunkedEncodingError as e:
        raise _Retryable(f"truncated response (connection closed before the announced length): {e}") from e
    except requests.RequestException as e:
        raise _Retryable(f"{type(e).__name__}: {e}") from e


def _read_sources(dirpath: Path) -> dict:
    p = dirpath / SOURCE_FILE
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"files": {}}
    return {"files": {}}


_source_lock = threading.Lock()


def _write_record(dirpath: Path, filename: str, rec: dict) -> None:
    with _source_lock:
        doc = _read_sources(dirpath)
        doc.setdefault("files", {})[filename] = rec
        atomic_write_text(dirpath / SOURCE_FILE, json.dumps(doc, indent=1, sort_keys=True))


def _is_cached(dest: Path, rec: dict | None, src: Source, meta: dict | None) -> bool:
    if not dest.exists() or rec is None:
        return False
    sha = sha256_file(dest)
    if sha != rec.get("sha256") or dest.stat().st_size != rec.get("bytes"):
        return False
    if src.sha256:
        return sha == src.sha256
    if not meta or meta.get("status", 500) >= 400:
        return False
    if meta.get("etag"):
        return meta["etag"] == rec.get("etag")
    return bool(meta.get("last_modified")) and meta["last_modified"] == rec.get("last_modified") and meta.get("length") == rec.get("bytes")


def fetch(src: Source, out_dir: Path, opt: Options | None = None, tracker: ProgressTracker | None = None,
          sleep: Callable[[float], None] = time.sleep, repo: Path | None = None, limiter: _Limiter | None = None) -> dict:
    """Fetch `src` into `out_dir/src.filename`; returns its SOURCE.json record (key `outcome`: downloaded or cached)."""
    opt = opt or Options()
    tracker = tracker or ProgressTracker(None, bar=False)
    lim = limiter or _Limiter(opt.max_bytes_per_s)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest, part = out_dir / src.filename, out_dir / (src.filename + ".part")
    name = src.name
    if name not in tracker.files:
        tracker.add(name)
    rec_old = _read_sources(out_dir).get("files", {}).get(src.filename)
    urls = [src.url, *src.alternatives]
    attempts: list[dict] = []
    for ui, url in enumerate(urls):
        meta: dict | None = None
        for k in range(opt.retries + 1):
            try:
                meta = _head(url, opt)
                if ui == 0 and _is_cached(dest, rec_old, src, meta):
                    tracker.set_total(name, dest.stat().st_size)
                    tracker.finish(name, "cached")
                    return {**rec_old, "outcome": "cached"}
                info = _stream(url, part, meta, opt, tracker, name, lim)
                size = part.stat().st_size
                if info.get("total") and size != info["total"]:
                    raise _Retryable(f"size {size} differs from the announced {info['total']}")
                sha = sha256_file(part)
                if src.sha256 and sha != src.sha256:
                    part.unlink(missing_ok=True)
                    raise AcquireError(f"sha256 {sha} differs from the expected {src.sha256} for {url}")
                chk_ok = None
                if src.checksum:
                    got = hashlib.new(src.checksum_type)
                    with open(part, "rb") as fh:
                        for blk in iter(lambda: fh.read(1 << 20), b""):
                            got.update(blk)
                    if got.hexdigest() != src.checksum.lower():
                        part.unlink(missing_ok=True)
                        raise AcquireError(f"{src.checksum_type} {got.hexdigest()[:16]}... differs from the published checksum for {url}")
                    chk_ok = True
                os.replace(part, dest)
                rec = {"source": src.name, "url": url, "accessed_utc": utc_now(), "sha256": sha, "bytes": size,
                       "http_status": info["status"], "etag": info.get("etag"), "last_modified": info.get("last_modified"),
                       "resumed_from_bytes": info.get("resumed", 0), "tentativas": attempts + [{"url": url, "attempt": k + 1, "result": "ok", "utc": utc_now()}],
                       "fallback_of": src.url if ui > 0 else None, "expected_sha256": src.sha256, "checksum_type": src.checksum_type if src.checksum else None,
                       "checksum_verified": chk_ok, "license": src.license, **code_state(repo)}
                _write_record(out_dir, src.filename, rec)
                tracker.finish(name, "done")
                return {**rec, "outcome": "downloaded"}
            except _Retryable as e:
                attempts.append({"url": url, "attempt": k + 1, "result": f"retryable: {e}", "utc": utc_now()})
                if k < opt.retries:
                    sleep(opt.backoff_s * 2**k)
            except AcquireError as e:
                attempts.append({"url": url, "attempt": k + 1, "result": f"error: {e}", "utc": utc_now()})
                break  # 4xx or hash mismatch: no retry on this URL; go to the next alternative
        # this URL is exhausted; a truncated .part from a failed URL is never reused for another URL
        part.unlink(missing_ok=True)
    tracker.finish(name, "failed", note=attempts[-1]["result"] if attempts else None)
    part.unlink(missing_ok=True)
    last = attempts[-1]["result"] if attempts else "no attempt"
    raise AcquireError(f"{src.name}: all URLs failed ({len(urls)} tried, {len(attempts)} attempts); last: {last}")


def fetch_all(sources: list[Source], out_dir: Path, opt: Options | None = None, status_path: Path | None = None,
              bar: bool = True, **kw) -> tuple[list[dict], list[str]]:
    """Fetch several sources with `opt.concurrency` workers. Returns (records, failures)."""
    opt = opt or Options()
    tracker = ProgressTracker(status_path, interval_s=opt.status_interval_s, bar=bar, heartbeat=True)
    lim = _Limiter(opt.max_bytes_per_s)
    for s in sources:
        tracker.add(s.name)
    records, failures = [], []

    def one(s: Source):
        try:
            return fetch(s, out_dir, opt, tracker, limiter=lim, **kw), None
        except AcquireError as e:
            return None, str(e)

    with ThreadPoolExecutor(max_workers=max(1, opt.concurrency)) as ex:
        for rec, err in ex.map(one, sources):
            (records if rec else failures).append(rec or err)
    tracker.close()
    return records, failures


def check_source_records(out_dir: Path, filenames: list[str]) -> list[str]:
    """Gate G1: names with no complete SOURCE.json entry (empty list = all recorded)."""
    need = {"url", "accessed_utc", "sha256", "bytes", "http_status", "code_commit", "tree_dirty", "tentativas", "fallback_of"}
    files = _read_sources(Path(out_dir)).get("files", {})
    bad = []
    for fn in filenames:
        r = files.get(fn)
        if r is None or not need <= set(r) or r["http_status"] is None or not (Path(out_dir) / fn).exists() \
                or sha256_file(Path(out_dir) / fn) != r["sha256"]:
            bad.append(fn)
    return bad


# -------------------------------------------------------------------------------------------- manifest
def load_sources(path: Path, group: str | None = None) -> tuple[list[Source], Options]:
    """Read `config/sources.yaml` (outside params.yaml). Entries with `years` expand `{ANO}` in url and filename."""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    opt = Options(**{k: v for k, v in (cfg.get("defaults") or {}).items() if k in Options.__dataclass_fields__})
    out: list[Source] = []
    for name, e in cfg["sources"].items():
        if group and e.get("group") != group:
            continue
        years = e.get("years")
        for y in (range(years[0], years[1] + 1) if years else [None]):
            def f(s, y=y):
                return s.replace("{ANO}", str(y)) if y is not None else s

            out.append(Source(name=f(name), url=f(e["url"]), filename=f(e["filename"]), sha256=e.get("sha256"),
                              alternatives=tuple(f(a) for a in e.get("alternatives") or ()), license=e.get("license"), group=e.get("group", "")))
    return out, opt

