"""Verification of manually obtained or stored raw inputs (manual_with_verify, code_with_verify).

`verify_input(path, expected_sha256, label, how)` raises AcquireVerifyError with a message that says
what file is missing or differs, which source it comes from and how to obtain it again.
"""

from pathlib import Path

import yaml

from craei.acquire.core import sha256_file

SOURCES_YAML = Path(__file__).resolve().parents[3] / "config" / "sources.yaml"


class AcquireVerifyError(RuntimeError):
    pass


def external_inputs(path: Path = SOURCES_YAML) -> dict:
    """{id: entry} of the `external_inputs` section of config/sources.yaml."""
    return {e["id"]: e for e in yaml.safe_load(path.read_text(encoding="utf-8"))["external_inputs"]}


def verify_input(path, expected_sha256: str, label: str, how: str = "") -> str:
    p = Path(path)
    if not p.is_file():
        raise AcquireVerifyError(f"{label}: file not found at {p}. {how}".strip())
    got = sha256_file(p)
    if got != expected_sha256:
        raise AcquireVerifyError(f"{label}: sha256 of {p.name} is {got}, expected {expected_sha256}. "
                                 f"The stored copy differs from the registered one; do not overwrite raw data, "
                                 f"report the difference. {how}".strip())
    return got


def verify_registered(entry_id: str, path, sources_yaml: Path = SOURCES_YAML) -> str:
    """Verify `path` against the sha256 registered for `entry_id` in config/sources.yaml."""
    e = external_inputs(sources_yaml)[entry_id]
    if not isinstance(e.get("sha256"), str):
        raise AcquireVerifyError(f"{entry_id}: no sha256 registered in config/sources.yaml")
    return verify_input(path, e["sha256"], e["name"], e.get("how_to_obtain", ""))


def verify_entry(entry: dict, raw_dir) -> dict:
    """Verify every stored file of an `external_inputs` entry (single `sha256` of `stored_at`, or a `files` map under it).

    Returns {relative path: sha256}. Raises AcquireVerifyError with the entry name, the file and how to obtain it again.
    """
    raw = Path(raw_dir)
    how = entry.get("how_to_obtain") or f"Obtain it from {entry.get('url', 'the provider')} and place it under raw_dir."
    base = raw / Path(entry["stored_at"]).relative_to("raw") if entry.get("stored_at") else None
    out = {}
    if "files" in entry:
        for name, sha in entry["files"].items():
            out[name] = verify_input(base / name, sha, entry["name"], how)
    elif isinstance(entry.get("sha256"), str):
        out[base.name] = verify_input(base, entry["sha256"], entry["name"], how)
    else:
        raise AcquireVerifyError(f"{entry['id']}: nothing to verify (no stored_at with sha256 or files)")
    return out


def verify_manual(raw_dir, ids: list[str] | None = None, sources_yaml: Path = SOURCES_YAML) -> dict:
    """Verify the entries with method manual_with_verify (or the listed ids) against raw_dir."""
    res = {}
    for i, e in external_inputs(sources_yaml).items():
        if (ids is None and e["method"] == "manual_with_verify") or (ids and i in ids):
            res[i] = verify_entry(e, raw_dir)
    return res
