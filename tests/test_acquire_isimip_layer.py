"""ISIMIP layer (D185): host guard, catalogue paging, plan, direct and cutout downloads, COMPLETE.json (offline)."""

import hashlib
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from craei.acquire import core
from craei.acquire import isimip_layer as L
from craei.acquire.__main__ import main as acquire_main

NC = bytes(range(256)) * 600  # 150 KiB, stands for a NetCDF file
SHA512 = hashlib.sha512(NC).hexdigest()
ZIPBYTES = io.BytesIO()
with zipfile.ZipFile(ZIPBYTES, "w") as _z:
    _z.writestr("cut_member.nc", NC)
    _z.writestr("README.txt", "x")
ZIP = ZIPBYTES.getvalue()


@pytest.fixture()
def srv(monkeypatch):
    base = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, code=200, ctype="application/octet-stream"):
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Type", ctype)
            self.send_header("ETag", '"e"')
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        do_HEAD = lambda self: self.do_GET()  # noqa: E731

        def do_GET(self):
            if self.path.startswith("/api/page1"):
                d = {"results": [{"path": "ISIMIP3b/OutputData/a/ds1", "version": "1", "specifiers": {}, "files": [_file("ds1_1.nc")]}], "next": base["u"] + "/api/page2"}
                self._send(json.dumps(d).encode(), ctype="application/json")
            elif self.path.startswith("/api/page2"):
                d = {"results": [{"path": "ISIMIP3b/OutputData/a/ds2", "version": "1", "specifiers": {}, "files": [_file("ds2_1.nc")]}], "next": None}
                self._send(json.dumps(d).encode(), ctype="application/json")
            elif self.path.endswith(".zip"):
                self._send(ZIP)
            elif self.path.endswith("bad.nc"):
                self._send(NC[:-1] + b"X")  # wrong content for the published checksum
            else:
                self._send(NC)

    def _file(name):
        return {"name": name, "path": f"ISIMIP3b/OutputData/a/{name}", "size": len(NC), "checksum": SHA512, "checksum_type": "sha512",
                "file_url": base["u"] + "/files/" + name, "rights": [{"short": "CC0 1.0"}], "version": "1"}

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    base["u"] = f"http://127.0.0.1:{s.server_address[1]}"
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(L, "API", base["u"] + "/api/page1")
    L.LOCAL_HOSTS.add("127.0.0.1")
    yield base["u"]
    L.LOCAL_HOSTS.discard("127.0.0.1")
    s.shutdown()
    s.server_close()


def opt(**kw):
    return core.Options(**{"block_bytes": 32768, "retries": 1, "backoff_s": 0.0, "timeout_s": 5.0, "status_interval_s": 0.2, **kw})


def mk_item(base, name="ds1_1.nc", cutout=False, set_name="s", checksum=SHA512):
    return L.Item(set=set_name, dataset="ISIMIP3b/OutputData/a/ds", path=f"ISIMIP3b/OutputData/a/{name}", name=name, size=len(NC), checksum=checksum,
                  checksum_type="sha512", file_url=base + "/files/" + name, license="CC0 1.0", version="1", cutout=cutout, est_bytes=len(NC))


def test_only_isimip_hosts_are_authorised():
    assert L.check_host("https://data.isimip.org/api/v1/datasets/")
    assert L.check_host("https://files.isimip.org/x")
    for bad in ("https://example.com/x", "https://isimip.org.evil.com/x", "http://127.0.0.1/x"):
        with pytest.raises(L.DomainError):
            L.check_host(bad)


def test_search_follows_next_pages(srv):
    res = L.search(query="q")
    assert [r["path"].rsplit("/", 1)[1] for r in res] == ["ds1", "ds2"]
    its = L.items_from_datasets("s", res)
    assert len(its) == 2 and its[0].license == "CC0 1.0" and its[0].checksum_type == "sha512"
    assert its[0].rel_dir == "ISIMIP3b/OutputData/a"


def test_direct_download_keeps_isimip_folders_verifies_checksum_and_closes_with_complete(srv, tmp_path):
    items = [mk_item(srv, "f1.nc"), mk_item(srv, "f2.nc")]
    out = L.run_set("s", items, tmp_path, opt=opt(), status_path=tmp_path / "_status" / "status.json", bar=False)
    assert out["downloaded"] == 2 and out["failed"] == 0
    comp = json.loads((tmp_path / "_sets" / "s" / "COMPLETE.json").read_text())
    assert comp["n_files"] == 2 and comp["bytes"] == 2 * len(NC)
    assert set(comp["files"]) == {"ISIMIP3b/OutputData/a/f1.nc", "ISIMIP3b/OutputData/a/f2.nc"}
    rec = json.loads((tmp_path / "ISIMIP3b/OutputData/a/SOURCE.json").read_text())["files"]["f1.nc"]
    assert rec["checksum_verified"] is True and rec["isimip_file"].endswith("f1.nc") and rec["license"] == "CC0 1.0"
    assert core.check_source_records(tmp_path / "ISIMIP3b/OutputData/a", ["f1.nc", "f2.nc"]) == []
    assert L.set_is_complete(tmp_path, "s")
    again = L.run_set("s", items, tmp_path, opt=opt(), bar=False)  # second run downloads nothing
    assert again["downloaded"] == 0 and again["cached"] == 2


def test_readers_reject_a_set_with_a_part_file_or_a_missing_file(srv, tmp_path):
    L.run_set("s", [mk_item(srv, "f1.nc")], tmp_path, opt=opt(), bar=False)
    assert L.set_is_complete(tmp_path, "s")
    part = tmp_path / "ISIMIP3b/OutputData/a/f1.nc.part"
    part.write_bytes(b"x")
    assert not L.set_is_complete(tmp_path, "s")
    part.unlink()
    (tmp_path / "ISIMIP3b/OutputData/a/f1.nc").unlink()
    assert not L.set_is_complete(tmp_path, "s")
    assert not L.set_is_complete(tmp_path, "never_written")


def test_failure_leaves_no_complete_json_and_no_part(srv, tmp_path):
    items = [mk_item(srv, "good.nc"), mk_item(srv, "bad.nc")]
    out = L.run_set("s", items, tmp_path, opt=opt(), bar=False)
    assert out["failed"] == 1 and "complete" not in out and "bad.nc" in out["failures"][0]
    assert not (tmp_path / "_sets" / "s" / "COMPLETE.json").exists()
    assert list(tmp_path.rglob("*.part")) == []


def test_write_complete_refuses_a_file_without_source_entry(tmp_path):
    (tmp_path / "ISIMIP3b/OutputData/a").mkdir(parents=True)
    (tmp_path / "ISIMIP3b/OutputData/a/x.nc").write_bytes(NC)
    it = L.Item(set="s", dataset="d", path="ISIMIP3b/OutputData/a/x.nc", name="x.nc", size=1, checksum=None, checksum_type=None, file_url="u", license=None, version=None)
    with pytest.raises(core.AcquireError, match="no SOURCE.json"):
        L.write_complete("s", [it], tmp_path)


class FakeClient:
    def __init__(self, base):
        self.base, self.polls, self.submitted = base, 0, 0

    def cutout_bbox(self, paths, west, east, south, north, poll=None):
        self.submitted += 1
        return {"job_url": self.base + "/job/1", "status": "queued"}

    def get_job(self, url, poll=None):
        self.polls += 1
        if self.polls < 2:
            return {"job_url": url, "status": "started"}
        return {"job_url": url, "status": "finished", "file_url": self.base + "/files/out.zip"}


def test_cutout_unpacks_records_each_member_and_removes_the_zip(srv, tmp_path):
    cl = FakeClient(srv)
    it = mk_item(srv, "g1.nc", cutout=True, checksum=None)
    out = L.run_set("c", [it], tmp_path, bbox=[-74.5, -34.0, -34.5, 6.0], opt=opt(), client=cl, bar=False, sleep=lambda s: None)
    assert out["downloaded"] == 1 and out["failed"] == 0 and cl.submitted == 1
    d = tmp_path / "ISIMIP3b/OutputData/a"
    assert (d / "cut_member.nc").read_bytes() == NC and not (d / "out.zip").exists()
    rec = json.loads((d / "SOURCE.json").read_text())["files"]
    assert "out.zip" not in rec and rec["cut_member.nc"]["cutout"] is True and rec["cut_member.nc"]["bbox"] == [-74.5, -34.0, -34.5, 6.0]
    assert rec["cut_member.nc"]["isimip_file"].endswith("g1.nc") and rec["cut_member.nc"]["derived_from_zip"] == "out.zip"
    assert L.set_is_complete(tmp_path, "c")
    assert json.loads((tmp_path / "_status" / "jobs.json").read_text())
    again = L.run_set("c", [it], tmp_path, bbox=[-74.5, -34.0, -34.5, 6.0], opt=opt(), client=cl, bar=False, sleep=lambda s: None)
    assert again["cached"] == 1 and cl.submitted == 1  # no new job


def test_failed_cutout_job_is_reported(srv, tmp_path):
    class Bad(FakeClient):
        def get_job(self, url, poll=None):
            return {"job_url": url, "status": "failed", "errors": ["boom"]}

    it = mk_item(srv, "g2.nc", cutout=True, checksum=None)
    out = L.run_set("c", [it], tmp_path, bbox=[0, 1, 0, 1], opt=opt(), client=Bad(srv), bar=False, sleep=lambda s: None)
    assert out["failed"] == 1 and "failed" in out["failures"][0]


def test_plan_set_reports_combinations_missing_from_the_catalogue(monkeypatch):
    def fake_search(**kw):
        m, sc = kw["model"], ["historical", "ssp126"]
        out = []
        for s in sc:
            if m == "cwatm" and s == "historical":
                continue  # the catalogue has no 2015soc historical for this model
            out.append({"path": f"p/{m}/{s}", "version": "1", "specifiers": {"climate_scenario": s, "soc_scenario": "2015soc", "sens_scenario": "default", "period": "future"},
                        "files": [{"name": f"{m}_{s}.nc", "path": f"p/{m}_{s}.nc", "size": 1000, "file_url": "u", "checksum": None}]})
        return out

    monkeypatch.setattr(L, "search", fake_search)
    cfg = {"query": {}, "models": ["h08", "cwatm"], "forcings": ["g"], "variables": ["qtot"], "scenarios": ["historical", "ssp126"], "soc_scenario": "2015soc", "bbox": [0, 1, 0, 1]}
    items, missing = L.plan_set("b1", cfg, ratios={("h08", "qtot", "historical"): 0.1}, default_ratio=0.07)
    assert len(items) == 3 and missing == [{"model": "cwatm", "variable": "qtot", "forcing": "g", "scenario": "historical", "soc_scenario": "2015soc"}]
    est = {i.name: i.est_bytes for i in items}
    assert est["h08_historical.nc"] == 100 and est["h08_ssp126.nc"] == 70  # measured ratio when known, default otherwise


def test_set_that_requires_approval_does_not_start(tmp_path, capsys):
    plan = tmp_path / "plan.json"
    L.write_plan(plan, "s", [], None, meta={"root": str(tmp_path), "requires_approval": True})
    assert acquire_main(["isimip-get", str(plan), "--root", str(tmp_path)]) == 3
    assert "requires the author's approval" in capsys.readouterr().err
    assert not (tmp_path / "_status" / "status.json").exists()


def test_code_state_can_be_fixed_once():
    core.set_code_state({"code_commit": "abc", "tree_dirty": False})
    try:
        assert core.code_state()["code_commit"] == "abc"
    finally:
        core.set_code_state(None)


def test_crop_ratios_from_the_b12_manifest():
    rows = [{"path": "P/ds1", "size": 1000}]
    b12 = {"k": {"family": "water", "model": "m", "variable": "qtot", "scenario": "ssp126", "global_sources": ["P/ds1_2015_2100.nc"], "files": [{"bytes": 70}]}}
    assert L.crop_ratios(b12, rows) == {("m", "qtot", "ssp"): 0.07}
