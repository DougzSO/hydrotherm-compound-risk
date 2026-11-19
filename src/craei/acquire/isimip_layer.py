"""ISIMIP layer over the acquisition core (D185): catalogue search, sizing, plan, download, COMPLETE.json.

Domains: only `isimip.org` and its subdomains (data.isimip.org for the catalogue, files.isimip.org for files and
server-side cutouts). A cutout uses the official `isimip-client` (bounding box cut on the server); the zip it returns
is fetched by `core.fetch` (resume, hash, SOURCE.json) and unpacked, and every unpacked file gets its own SOURCE.json
entry, so no file of the tree lacks a record. Files keep the folder structure of the ISIMIP repository below `root`.
A set closes with `<root>/_sets/<set>/COMPLETE.json` (file count, bytes, sha256 per file) only when every file is present
and recorded; no reader may use a set without it, nor any file with a `.part` beside it.
"""

from __future__ import annotations

import json
import re
import threading
import time
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import requests

from craei.acquire import core

API = "https://data.isimip.org/api/v1/datasets/"
FILES_API = "https://data.isimip.org/api/v1/files/"
JOB_POLL_S = 10.0
JOB_TIMEOUT_S = 4 * 3600.0


class DomainError(ValueError):
    """A URL outside isimip.org was requested."""


def check_host(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if host != "isimip.org" and not host.endswith(".isimip.org") and host not in LOCAL_HOSTS:
        raise DomainError(f"host not authorised for the ISIMIP layer: {host}")
    return url


LOCAL_HOSTS: set[str] = set()  # tests add 127.0.0.1


@dataclass
class Item:
    set: str
    dataset: str  # ISIMIP dataset path
    path: str  # ISIMIP file path
    name: str
    size: int  # global size of the file in the catalogue
    checksum: str | None
    checksum_type: str | None
    file_url: str
    license: str | None
    version: str | None
    cutout: bool = False
    est_bytes: int | None = None  # estimated size after the cutout (marked as estimate in the reports)
    specifiers: dict = field(default_factory=dict)

    @property
    def rel_dir(self) -> str:
        return str(Path(self.path).parent).replace("\\", "/")


def search(**spec) -> list[dict]:
    """All catalogue datasets matching `spec` (follows `next`), authorised host only."""
    out, url, params = [], check_host(API), dict(spec, page_size=200)
    while url:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        d = r.json()
        out += d["results"]
        url, params = (check_host(d["next"]) if d.get("next") else None), None
    return out


def items_from_datasets(set_name: str, datasets: list[dict], cutout: bool = False, name_filter: Callable[[str], bool] | None = None) -> list[Item]:
    items = []
    for ds in datasets:
        for f in ds["files"]:
            if name_filter and not name_filter(f["name"]):
                continue
            rights = (f.get("rights") or ds.get("rights") or [{}])[0].get("short")
            items.append(Item(set=set_name, dataset=ds["path"], path=f["path"], name=f["name"], size=int(f["size"]), checksum=f.get("checksum"),
                              checksum_type=f.get("checksum_type"), file_url=f["file_url"], license=rights, version=f.get("version") or ds.get("version"),
                              cutout=cutout, specifiers=ds.get("specifiers", {})))
    return items


def write_plan(path: Path, set_name: str, items: list[Item], bbox: list[float] | None, meta: dict | None = None) -> None:
    doc = {"set": set_name, "bbox": bbox, "created_utc": core.utc_now(), "meta": meta or {}, "items": [asdict(i) for i in items]}
    core.atomic_write_text(Path(path), json.dumps(doc, indent=1))


def read_plan(path: Path) -> tuple[str, list[float] | None, list[Item], dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d["set"], d.get("bbox"), [Item(**i) for i in d["items"]], d.get("meta", {})


# ----------------------------------------------------------------------------------------------- download
def _item_done(root: Path, it: Item) -> bool:
    """Item already on disk with a valid SOURCE.json entry (cutouts are recognised by `isimip_file`)."""
    d = root / it.rel_dir
    recs = core._read_sources(d).get("files", {})
    for fn, r in recs.items():
        if r.get("isimip_file") == it.path and (d / fn).exists() and core.sha256_file(d / fn) == r.get("sha256"):
            if it.cutout and not r.get("cutout"):
                continue
            return True
    return False


def _default_client():  # pragma: no cover - needs the network
    from isimip_client.client import ISIMIPClient

    return ISIMIPClient()


_jobs_lock = threading.Lock()


def _job_for(client, it: Item, bbox, jobs_path: Path | None, sleep, tracker=None) -> dict:
    """Submit (or reuse the saved) cutout job for `it` and wait until it has a file."""
    key = f"{it.set}|{it.path}|{bbox}"
    url = None
    with _jobs_lock:
        saved = json.loads(jobs_path.read_text(encoding="utf-8")) if jobs_path and jobs_path.exists() else {}
    if key in saved:
        try:
            job = client.get_job(saved[key], poll=None)
            if job.get("status") != "failed":
                url = saved[key]
        except Exception:  # noqa: BLE001 - an old job that the server forgot is simply resubmitted
            url = None
    if url is None:
        west, east, south, north = bbox
        job = client.cutout_bbox([it.path], west, east, south, north, poll=None)
        url = job["job_url"]
        if jobs_path:
            with _jobs_lock:
                saved = json.loads(jobs_path.read_text(encoding="utf-8")) if jobs_path.exists() else {}
                saved[key] = url
                core.atomic_write_text(jobs_path, json.dumps(saved, indent=1))
    t0 = time.monotonic()
    while job.get("status") in ("queued", "started"):
        if tracker is not None:
            tracker.mark(it.name, "job", note=f"server cutout {job.get('status')}")
        if time.monotonic() - t0 > JOB_TIMEOUT_S:
            raise core.AcquireError(f"cutout job timed out for {it.path}")
        sleep(JOB_POLL_S)
        job = client.get_job(url, poll=None)
    if job.get("status") != "finished" or not job.get("file_url"):
        raise core.AcquireError(f"cutout job {job.get('status')} for {it.path}: {job.get('errors') or job.get('message')}")
    return job


def fetch_item(it: Item, root: Path, opt: core.Options, tracker: core.ProgressTracker, limiter, bbox=None, client=None,
               jobs_path: Path | None = None, sleep=time.sleep) -> dict:
    """Download one item into `root/<ISIMIP folder>/`; returns its SOURCE.json record."""
    out_dir = Path(root) / it.rel_dir
    name = it.name
    if name not in tracker.files:
        tracker.add(name, it.size if not it.cutout else it.est_bytes)
    if _item_done(root, it):
        tracker.set_total(name, 0)
        tracker.finish(name, "cached")
        return {"outcome": "cached", "item": it.path}
    if not it.cutout:
        src = core.Source(name=name, url=check_host(it.file_url), filename=it.name, checksum=it.checksum,
                          checksum_type=it.checksum_type or "sha512", license=it.license)
        rec = core.fetch(src, out_dir, opt, tracker, limiter=limiter, sleep=sleep)
        if rec.get("outcome") == "downloaded":
            _tag(out_dir, it.name, {"isimip_file": it.path, "cutout": False, "version": it.version})
        return rec
    client = client or _default_client()
    job = _job_for(client, it, bbox, jobs_path, sleep, tracker)
    zurl = check_host(job["file_url"])
    zname = Path(urlparse(zurl).path).name
    rec = core.fetch(core.Source(name=name, url=zurl, filename=zname, license=it.license), out_dir, opt, tracker, limiter=limiter, sleep=sleep)
    with zipfile.ZipFile(out_dir / zname) as z:
        bad = z.testzip()
        if bad:
            raise core.AcquireError(f"corrupt zip member {bad} in {zname}")
        members = [m for m in z.namelist() if m.lower().endswith(".nc")]
        if not members:
            raise core.AcquireError(f"no .nc in {zname}")
        for m in members:
            tmp = out_dir / (Path(m).name + ".part")
            with z.open(m) as src_f, open(tmp, "wb") as dst:
                while blk := src_f.read(1 << 20):
                    dst.write(blk)
            final = out_dir / Path(m).name
            tmp.replace(final)
            core._write_record(out_dir, final.name, {**{k: rec[k] for k in ("url", "accessed_utc", "http_status", "etag", "last_modified", "tentativas",
                                                                              "fallback_of", "code_commit", "tree_dirty", "license")},
                                                    "source": name, "sha256": core.sha256_file(final), "bytes": final.stat().st_size,
                                                    "isimip_file": it.path, "cutout": True, "bbox": bbox, "version": it.version,
                                                    "derived_from_zip": zname, "zip_sha256": rec["sha256"], "zip_bytes": rec["bytes"], "job_url": job.get("job_url")})
    (out_dir / zname).unlink()
    recs = core._read_sources(out_dir)
    recs.get("files", {}).pop(zname, None)
    core.atomic_write_text(out_dir / core.SOURCE_FILE, json.dumps(recs, indent=1, sort_keys=True))
    return {**rec, "outcome": "downloaded", "item": it.path}


def _tag(out_dir: Path, filename: str, extra: dict) -> None:
    with core._source_lock:
        doc = core._read_sources(out_dir)
        doc["files"][filename].update(extra)
        core.atomic_write_text(out_dir / core.SOURCE_FILE, json.dumps(doc, indent=1, sort_keys=True))


def run_set(set_name: str, items: list[Item], root: Path, bbox=None, opt: core.Options | None = None, status_path: Path | None = None,
            client=None, bar: bool = True, sleep=time.sleep) -> dict:
    """Fetch every item (concurrency from `opt`), then write COMPLETE.json if all succeeded. Returns a summary."""
    opt = opt or core.Options()
    root = Path(root)
    jobs_path = root / "_status" / "jobs.json"
    tracker = core.ProgressTracker(status_path, interval_s=opt.status_interval_s, bar=bar, heartbeat=True)
    lim = core._Limiter(opt.max_bytes_per_s)
    for it in items:
        tracker.add(it.name, it.est_bytes if it.cutout else it.size)
    failures: list[str] = []

    def one(it: Item):
        try:
            return fetch_item(it, root, opt, tracker, lim, bbox=bbox, client=client, jobs_path=jobs_path, sleep=sleep), None
        except (core.AcquireError, DomainError, requests.RequestException, zipfile.BadZipFile) as e:
            tracker.finish(it.name, "failed", note=str(e)[:200])
            return None, f"{it.path}: {e}"

    with ThreadPoolExecutor(max_workers=max(1, opt.concurrency)) as ex:
        results = list(ex.map(one, items))
    tracker.close()
    failures = [e for _, e in results if e]
    summary = {"set": set_name, "items": len(items), "failed": len(failures), "failures": failures,
               "downloaded": sum(1 for r, _ in results if r and r.get("outcome") == "downloaded"),
               "cached": sum(1 for r, _ in results if r and r.get("outcome") == "cached")}
    if not failures:
        summary["complete"] = str(write_complete(set_name, items, root, bbox))
    return summary


def write_complete(set_name: str, items: list[Item], root: Path, bbox=None) -> Path:
    """COMPLETE.json of a set: only if every item is present with a valid SOURCE.json entry and no `.part` remains."""
    root = Path(root)
    files = {}
    for it in items:
        d = root / it.rel_dir
        match = [(fn, r) for fn, r in core._read_sources(d).get("files", {}).items() if r.get("isimip_file") == it.path]
        if not match:
            raise core.AcquireError(f"{it.path}: no SOURCE.json entry, set {set_name} not complete")
        fn, r = match[0]
        if not (d / fn).exists() or core.sha256_file(d / fn) != r["sha256"]:
            raise core.AcquireError(f"{it.path}: file missing or hash differs from SOURCE.json")
        files[str((d / fn).relative_to(root)).replace("\\", "/")] = {"sha256": r["sha256"], "bytes": r["bytes"], "isimip_file": it.path}
    parts = [p for it in items for p in (root / it.rel_dir).glob("*.part")]
    if parts:
        raise core.AcquireError(f".part files remain: {parts[:3]}")
    doc = {"set": set_name, "complete_utc": core.utc_now(), "bbox": bbox, "n_files": len(files), "bytes": sum(f["bytes"] for f in files.values()), "files": files}
    path = root / "_sets" / set_name / "COMPLETE.json"
    core.atomic_write_text(path, json.dumps(doc, indent=1, sort_keys=True))
    return path


def set_is_complete(root: Path, set_name: str) -> bool:
    """Reader-side check: COMPLETE.json present, every listed file present with the recorded sha256, and no `.part` in the set."""
    p = Path(root) / "_sets" / set_name / "COMPLETE.json"
    if not p.exists():
        return False
    d = json.loads(p.read_text(encoding="utf-8"))
    for rel, f in d["files"].items():
        fp = Path(root) / rel
        if not fp.exists() or fp.stat().st_size != f["bytes"] or Path(str(fp) + ".part").exists():
            return False
    return True


# ---------------------------------------------------------------------------------------------- sizing
def crop_ratios(manifest_b12: dict, catalog_rows: list[dict]) -> dict:
    """Measured cropped/global size ratio by (model, variable, kind) from the B12 acquisition (kind: historical or ssp)."""
    by_path = {}
    for r in catalog_rows:
        by_path[r["path"]] = r
    out: dict[tuple, list[float]] = {}
    for e in manifest_b12.values():
        if e.get("family") != "water" or not e.get("files"):
            continue
        gp = e["global_sources"][0]
        stem = re.sub(r"_\d{4}_\d{4}\.nc$", "", gp)
        row = by_path.get(stem)
        if not row:
            continue
        kind = "historical" if e["scenario"] == "historical" else "ssp"
        out.setdefault((e["model"], e["variable"], kind), []).append(e["files"][0]["bytes"] / row["size"])
    return {k: sum(v) / len(v) for k, v in out.items()}


def plan_set(name: str, cfg: dict, ratios: dict | None = None, default_ratio: float | None = None) -> tuple[list[Item], list[dict]]:
    """Items of a set defined in `config/sources.yaml` (isimip_sets) and the combinations the catalogue does not have.

    Water-model sets (`models`, `forcings`, `variables`, `scenarios`, `soc_scenario`): one catalogue query per
    model, forcing and variable, filtered locally. File sets (`query`, `name_prefixes`): free-text catalogue query
    filtered by file name. Cutout items carry `est_bytes` (measured B12 ratio when `ratios` has the key, else
    `default_ratio` of the global size); both are estimates.
    """
    items: list[Item] = []
    missing: list[dict] = []
    cutout = cfg.get("bbox") is not None
    if "models" in cfg:
        for m in cfg["models"]:
            for v in cfg["variables"]:
                for g in cfg["forcings"]:
                    res = search(**cfg["query"], model=m, climate_forcing=g, variable=v)
                    for sc in cfg["scenarios"]:
                        hit = [d for d in res if d["specifiers"]["climate_scenario"] == sc and d["specifiers"]["soc_scenario"] == cfg["soc_scenario"]
                               and d["specifiers"]["sens_scenario"] == cfg.get("sens_scenario", "default") and d["specifiers"]["period"] != "pre-industrial"]
                        if not hit:
                            missing.append({"model": m, "variable": v, "forcing": g, "scenario": sc, "soc_scenario": cfg["soc_scenario"]})
                            continue
                        its = items_from_datasets(name, hit, cutout=cutout)
                        kind = "historical" if sc == "historical" else "ssp"
                        for it in its:
                            r = (ratios or {}).get((m, v, kind), default_ratio)
                            it.est_bytes = int(it.size * r) if (cutout and r) else None
                        items += its
    else:
        res = search(query=cfg["query"])
        pref = tuple(cfg["name_prefixes"])
        items = items_from_datasets(name, res, cutout=cutout, name_filter=lambda n: n.startswith(pref))
        for it in items:
            r = (ratios or {}).get(("file", it.name.split("_")[0]), default_ratio)
            it.est_bytes = int(it.size * r) if (cutout and r) else None
        found = {i.name.split("_")[0] for i in items}
        missing = [{"name_prefix": p} for p in pref if p.rstrip("_") not in found and not any(f.startswith(p) for f in found)]
    return items, missing


# ------------------------------------------------------------------------------- B12 extension (D200, command 45)
def item_from_path(set_name: str, path: str, cutout: bool, est_bytes: int | None = None) -> Item:
    """One catalogue file by its ISIMIP path (files endpoint, authorised host only)."""
    r = requests.get(check_host(FILES_API), params={"path": path}, timeout=60)
    r.raise_for_status()
    res = r.json()["results"]
    if len(res) != 1:
        raise core.AcquireError(f"catalogue returned {len(res)} files for {path}")
    f = res[0]
    rights = (f.get("rights") or [{}])[0].get("short")
    return Item(set=set_name, dataset=str(Path(f["path"]).parent).replace("\\", "/"), path=f["path"], name=f["name"], size=int(f["size"]),
                checksum=f.get("checksum"), checksum_type=f.get("checksum_type"), file_url=f["file_url"], license=rights,
                version=f.get("version"), cutout=cutout, est_bytes=est_bytes, specifiers=f.get("specifiers", {}))


def manifest_entries(manifest_path: Path, family: str, **match) -> dict:
    """Entries of manifest_extension_b12.json of one family (climate, water, obsclim) whose fields equal `match`."""
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return {k: v for k, v in m.items() if v["family"] == family and all(v.get(a) == b for a, b in match.items())}


def plan_from_manifest(set_name: str, cfg: dict, manifest_path: Path, limit: int | None = None, **match) -> tuple[list[Item], dict]:
    """Items of the B12 set `cfg` (family, bbox) from the global source paths of the manifest.

    Returns the items and {output file name: expected sha256} so a run can be compared with the B12 files.
    `limit` stops after that many catalogue files (test with one file).
    """
    entries = manifest_entries(manifest_path, cfg["family"], **match)
    items, expected = [], {}
    for e in entries.values():
        if limit is not None and len(items) >= limit:
            break
        for fl in e["files"]:
            expected[Path(fl["file"]).name] = fl["sha256"]
        for gp in e["global_sources"]:
            items.append(item_from_path(set_name, gp, cutout=cfg.get("bbox") is not None))
    return items, expected
