import hashlib

import pytest

from craei.acquire import verify as V


def _entry(tmp_path, sha):
    (tmp_path / "gem").mkdir()
    (tmp_path / "gem" / "a.xlsx").write_bytes(b"abc")
    return {"id": "x", "name": "Test input", "method": "manual_with_verify", "stored_at": "raw/gem/a.xlsx", "sha256": sha, "url": "https://example.org"}


def test_verify_entry_ok(tmp_path):
    e = _entry(tmp_path, hashlib.sha256(b"abc").hexdigest())
    assert V.verify_entry(e, tmp_path) == {"a.xlsx": hashlib.sha256(b"abc").hexdigest()}


def test_verify_entry_wrong_hash_fails_clearly(tmp_path):
    e = _entry(tmp_path, "0" * 64)
    with pytest.raises(V.AcquireVerifyError, match="Test input: sha256 of a.xlsx"):
        V.verify_entry(e, tmp_path)


def test_verify_entry_missing_file_fails_clearly(tmp_path):
    e = {"id": "x", "name": "Test input", "stored_at": "raw/gem/none.xlsx", "sha256": "0" * 64, "url": "https://example.org"}
    with pytest.raises(V.AcquireVerifyError, match="file not found"):
        V.verify_entry(e, tmp_path)


def test_manifest_has_15_entries_with_method_license_and_date():
    ei = V.external_inputs()
    assert len(ei) == 15  # 14 plus w5e5_pm (X11, D212)
    assert {e["method"] for e in ei.values()} <= {"code", "code_with_verify", "manual_with_verify", "not_ported"}
    assert all(e.get("license_text") and e.get("accessed") for e in ei.values())
