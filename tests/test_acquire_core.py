"""Offline tests of the generic acquisition (D184 G4, G7, G2, G1) against a local HTTP server that accepts Range."""

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from craei.acquire import core
from craei.acquire.__main__ import main as acquire_main
from craei.acquire.__main__ import render

PAYLOAD = bytes(range(256)) * 4096  # 1 MiB
SHA = hashlib.sha256(PAYLOAD).hexdigest()


class State:
    cut_after = None  # first GET sends only this many bytes, then closes (interruption)
    always_cut = None  # every GET is cut short (truncated response, resume or not)
    no_range = False
    etag = '"v1"'
    gets = 0
    ranges: list = []
    slow = 0.0


@pytest.fixture()
def server():
    State.cut_after = State.always_cut = None
    State.no_range, State.etag, State.gets, State.ranges, State.slow = False, '"v1"', 0, [], 0.0

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _meta(self, code, length, extra=None):
            self.send_response(code)
            self.send_header("Content-Length", str(length))
            self.send_header("ETag", State.etag)
            self.send_header("Last-Modified", "Mon, 01 Jan 2026 00:00:00 GMT")
            if not State.no_range:
                self.send_header("Accept-Ranges", "bytes")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()

        def do_HEAD(self):
            if self.path.startswith("/missing"):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._meta(200, len(PAYLOAD))

        def do_GET(self):
            if self.path.startswith("/missing"):
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            State.gets += 1
            rng = self.headers.get("Range")
            State.ranges.append(rng)
            start = 0
            if rng and not State.no_range:
                start = int(rng.split("=")[1].split("-")[0])
                body = PAYLOAD[start:]
                self._meta(206, len(body), {"Content-Range": f"bytes {start}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}"})
            else:
                body = PAYLOAD
                self._meta(200, len(body))
            cut = State.always_cut if State.always_cut is not None else (State.cut_after if State.gets == 1 else None)
            try:
                if cut is not None:
                    self.wfile.write(body[:cut])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                step = 65536
                for i in range(0, len(body), step):
                    self.wfile.write(body[i:i + step])
                    if State.slow:
                        self.wfile.flush()
                        time.sleep(State.slow)
            except (BrokenPipeError, ConnectionResetError):
                pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def opts(**kw):
    return core.Options(**{"block_bytes": 64 * 1024, "retries": 3, "backoff_s": 0.0, "timeout_s": 5.0, **kw})


def src(url, **kw):
    return core.Source(name="t", url=url, filename="t.bin", **kw)


def test_download_writes_source_json_and_second_run_downloads_nothing(server, tmp_path):
    r1 = core.fetch(src(server + "/f"), tmp_path, opts(), sleep=lambda s: None)
    assert r1["outcome"] == "downloaded" and (tmp_path / "t.bin").read_bytes() == PAYLOAD
    assert not (tmp_path / "t.bin.part").exists()
    rec = json.loads((tmp_path / "SOURCE.json").read_text())["files"]["t.bin"]
    assert rec["sha256"] == SHA and rec["bytes"] == len(PAYLOAD) and rec["http_status"] == 200 and rec["etag"] == '"v1"'
    assert rec["fallback_of"] is None and "code_commit" in rec and "tree_dirty" in rec and rec["tentativas"]
    assert core.check_source_records(tmp_path, ["t.bin"]) == []  # G1
    gets = State.gets
    r2 = core.fetch(src(server + "/f"), tmp_path, opts(), sleep=lambda s: None)  # G2
    assert r2["outcome"] == "cached" and State.gets == gets


def test_changed_etag_downloads_again(server, tmp_path):
    core.fetch(src(server + "/f"), tmp_path, opts(), sleep=lambda s: None)
    State.etag = '"v2"'
    r = core.fetch(src(server + "/f"), tmp_path, opts(), sleep=lambda s: None)
    assert r["outcome"] == "downloaded" and r["etag"] == '"v2"'


def test_missing_source_json_entry_is_reported(tmp_path):
    (tmp_path / "x.bin").write_bytes(b"abc")
    assert core.check_source_records(tmp_path, ["x.bin"]) == ["x.bin"]


def test_invalid_url_fails_clearly_without_partial_file(server, tmp_path):  # G4a
    with pytest.raises(core.AcquireError, match="all URLs failed.*404"):
        core.fetch(src(server + "/missing"), tmp_path, opts(), sleep=lambda s: None)
    assert list(tmp_path.glob("t.bin*")) == []
    with pytest.raises(core.AcquireError, match="all URLs failed"):
        core.fetch(src("http://127.0.0.1:9/never"), tmp_path, opts(retries=1, timeout_s=1.0), sleep=lambda s: None)
    assert list(tmp_path.glob("t.bin*")) == []


def test_truncated_response_fails_without_partial_file(server, tmp_path):  # G4a
    State.always_cut = 1000
    State.no_range = True  # no resume: every attempt restarts and is cut again
    with pytest.raises(core.AcquireError, match="truncated"):
        core.fetch(src(server + "/f"), tmp_path, opts(retries=2), sleep=lambda s: None)
    assert list(tmp_path.glob("t.bin*")) == []


def test_interruption_and_resume_give_the_same_sha256(server, tmp_path):  # G4b
    State.cut_after = 300_000
    r = core.fetch(src(server + "/f", sha256=SHA), tmp_path, opts(), sleep=lambda s: None)
    assert r["sha256"] == SHA and (tmp_path / "t.bin").read_bytes() == PAYLOAD
    start = int(State.ranges[1].split("=")[1].rstrip("-"))
    assert State.gets == 2 and 0 < start <= 300_000  # resumed with Range from the bytes already written, not restarted
    assert r["resumed_from_bytes"] == start
    assert r["tentativas"][-1]["result"] == "ok" and any("truncated" in t["result"] for t in r["tentativas"])


def test_resume_from_a_part_file_left_by_a_previous_run(server, tmp_path):  # G4b
    (tmp_path / "t.bin.part").write_bytes(PAYLOAD[:123_456])
    r = core.fetch(src(server + "/f"), tmp_path, opts(), sleep=lambda s: None)
    assert r["sha256"] == SHA and r["resumed_from_bytes"] == 123_456 and State.ranges == ["bytes=123456-"]


def test_server_without_range_restarts_and_still_matches(server, tmp_path):
    State.no_range = True
    (tmp_path / "t.bin.part").write_bytes(PAYLOAD[:5000])
    r = core.fetch(src(server + "/f"), tmp_path, opts(), sleep=lambda s: None)
    assert r["sha256"] == SHA and r["resumed_from_bytes"] == 0


def test_wrong_expected_hash_is_an_error_and_leaves_nothing(server, tmp_path):
    with pytest.raises(core.AcquireError, match="expected"):
        core.fetch(src(server + "/f", sha256="0" * 64), tmp_path, opts(), sleep=lambda s: None)
    assert list(tmp_path.glob("t.bin*")) == []


def test_primary_404_uses_the_alternative_and_records_fallback_of(server, tmp_path):  # G4c
    s = src(server + "/missing", alternatives=(server + "/f",))
    r = core.fetch(s, tmp_path, opts(), sleep=lambda s_: None)
    assert r["url"] == server + "/f" and r["fallback_of"] == server + "/missing" and r["sha256"] == SHA
    rec = json.loads((tmp_path / "SOURCE.json").read_text())["files"]["t.bin"]
    assert rec["fallback_of"] == server + "/missing"
    assert any("404" in t["result"] for t in rec["tentativas"]) and rec["tentativas"][-1]["result"] == "ok"


def test_backoff_grows(server, tmp_path):
    waits = []
    State.always_cut = 10
    State.no_range = True
    with pytest.raises(core.AcquireError):
        core.fetch(src(server + "/f"), tmp_path, core.Options(retries=3, backoff_s=1.0, timeout_s=5.0), sleep=waits.append)
    assert waits == [1.0, 2.0, 4.0]


def test_fetch_all_concurrency_and_status_updates(server, tmp_path):  # G7
    State.slow = 0.05
    names = [core.Source(name=f"n{i}", url=server + "/f", filename=f"f{i}.bin") for i in range(3)]
    status = tmp_path / "status.json"
    seen = []

    # the tracker writes at most once per interval; here a 0.2 s interval is observed during a ~0.8 s download
    def watcher(stop):
        while not stop.is_set():
            try:  # Windows refuses a read while os.replace swaps the file (PermissionError), and a half-written file is not valid JSON: O78
                doc = json.loads(status.read_text())
                seen.append(doc["updated_utc"] + str(doc["bytes"]))
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(0.05)

    stop = threading.Event()
    th = threading.Thread(target=watcher, args=(stop,))
    th.start()
    recs, fails = core.fetch_all(names, tmp_path / "out", opts(concurrency=3, status_interval_s=0.2), status_path=status, bar=False)
    stop.set()
    th.join()
    assert not fails and len(recs) == 3
    assert len(set(seen)) >= 3  # the file changed several times while downloading
    snap = json.loads(status.read_text())
    assert snap["state"] == "done" and snap["bytes"] == 3 * len(PAYLOAD) and set(snap["files"]) == {"n0", "n1", "n2"}
    assert "n0" in render(snap) and "TOTAL" in render(snap)


def test_tracker_writes_at_most_every_interval():
    t = [0.0]
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        tr = core.ProgressTracker(Path(d) / "s.json", interval_s=5.0, bar=False, clock=lambda: t[0])
        tr.add("a", 1000)
        tr.start("a")
        w0 = tr.writes
        for i in range(100):
            t[0] += 0.04  # 4 s in total
            tr.update("a", 1)
        assert tr.writes == w0  # nothing within 5 s
        t[0] += 2.0
        tr.update("a", 1)
        assert tr.writes == w0 + 1  # one write after the interval
        snap = json.loads((Path(d) / "s.json").read_text())
        assert snap["files"]["a"]["bytes"] == 101 and snap["files"]["a"]["state"] == "downloading"


def test_status_command_prints_table(server, tmp_path, capsys):
    status = tmp_path / "status.json"
    core.fetch_all([core.Source(name="n0", url=server + "/f", filename="f.bin")], tmp_path / "o", opts(), status_path=status, bar=False)
    assert acquire_main(["status", "--file", str(status)]) == 0
    out = capsys.readouterr().out
    assert "n0" in out and "done" in out and "TOTAL" in out


def test_bandwidth_limit_slows_the_download(server, tmp_path):
    t0 = time.monotonic()
    core.fetch(src(server + "/f"), tmp_path, opts(max_bytes_per_s=2 * len(PAYLOAD)), sleep=lambda s: None)
    assert time.monotonic() - t0 >= 0.3  # 1 MiB at 2 MiB/s, blocks of 64 KiB


def test_load_sources_expands_years(tmp_path):
    y = tmp_path / "s.yaml"
    y.write_text("defaults: {concurrency: 2}\nsources:\n  a_{ANO}:\n    group: g\n    years: [2000, 2002]\n    url: http://h/{ANO}.csv\n    filename: f{ANO}.csv\n"
                 "  b:\n    group: h\n    url: http://h/b\n    filename: b\n")
    s, o = core.load_sources(y, group="g")
    assert [x.name for x in s] == ["a_2000", "a_2001", "a_2002"] and s[1].url == "http://h/2001.csv" and o.concurrency == 2


def test_repo_manifest_has_the_ons_sources():
    from craei.acquire import ons

    s, o = ons.ons_sources()
    names = [x.name for x in s]
    assert len(s) == 23  # parquet, csv, dictionary, 20 ENA years
    assert sum(n.startswith("ons_ena_diario_subsistema_") for n in names) == 20 and o.concurrency == 3
    assert all(x.url.startswith("https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/") for x in s)


def test_heartbeat_keeps_status_fresh_while_nothing_arrives(tmp_path):  # G7: a stalled transfer stays visible
    tr = core.ProgressTracker(tmp_path / "s.json", interval_s=0.2, bar=False, heartbeat=True)
    tr.add("a", 1000)
    tr.start("a")
    w0 = tr.writes
    time.sleep(0.9)
    tr.close()
    assert tr.writes - w0 >= 3


def test_job_state_counts_as_active_and_heartbeat_keeps_writing(tmp_path):  # waiting for a server-side cutout
    tr = core.ProgressTracker(tmp_path / "s.json", interval_s=0.2, bar=False, heartbeat=True)
    tr.add("a", 1000)
    tr.mark("a", "job", note="server cutout queued")
    w0 = tr.writes
    time.sleep(0.7)
    snap = json.loads((tmp_path / "s.json").read_text())
    tr.close()
    assert tr.writes - w0 >= 2 and snap["state"] == "downloading" and snap["files"]["a"]["state"] == "job"
