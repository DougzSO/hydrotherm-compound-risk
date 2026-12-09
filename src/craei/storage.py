"""Heavy-storage layout and write guard (raw data, global cache, staging, temp, X outputs).

One config key, `storage_root` in `config/paths.local.yaml`, fixes five directories
(`raw_dir`, `isimip_global_cache_dir`, `isimip_staging_dir`, `tmp_dir`, `x_dir`), derived in
`craei.config.load_paths`. `assert_heavy_path` is called by every writer of raw data, cache or
X-phase parquet and refuses any path outside those directories, so nothing heavy lands on the
system drive. Processed data and outputs are not covered (`docs/PIPELINE.md`, Storage).
"""

import os
from pathlib import Path

# Directory name under `storage_root` for each derived key. `CRAEI_raw_data/raw` and
# `CRAEI_isimip_raw_cache` are the pre-existing folders, so no data moves.
LAYOUT = {
    "raw_dir": Path("CRAEI_raw_data") / "raw",
    "isimip_global_cache_dir": Path("CRAEI_isimip_raw_cache"),
    "isimip_staging_dir": Path("CRAEI_staging"),
    "tmp_dir": Path("CRAEI_tmp"),
    "x_dir": Path("CRAEI_x"),  # parquet outputs of the extension phases (X_PROTOCOL; x1 first)
    "review_dir": Path("CRAEI_review"),  # downloads and caches of the exploratory post-hoc review phases (D221)
}
LEGACY_KEYS = ("raw_dir", "isimip_global_cache_dir", "isimip_staging_dir", "tmp_dir", "x_dir", "review_dir")


class StorageGuardError(OSError):
    """A raw/cache/staging/tmp write was attempted outside the configured storage directories."""


_allowed: list[Path] | None = None


def system_drive() -> str:
    """Drive of the operating system ('C:' on Windows, '' elsewhere)."""
    return os.environ.get("SystemDrive", "C:" if os.name == "nt" else "").upper()


def _norm(p: Path) -> str:
    return os.path.normcase(os.path.abspath(p))


def derive_heavy_paths(storage_root: str | Path) -> dict[str, str]:
    """The derived directories for `storage_root`; refuses a root on the system drive."""
    root = Path(storage_root)
    drive = Path(os.path.abspath(root)).drive.upper()
    if drive and drive == system_drive():
        raise StorageGuardError(f"storage_root {root} is on the system drive {drive}; use another drive")
    return {key: str(root / rel) for key, rel in LAYOUT.items()}


def set_allowed_roots(roots: list[Path] | None) -> None:
    """Set the directories writers may use (done by `load_paths`; tests override it)."""
    global _allowed
    _allowed = None if roots is None else [Path(r) for r in roots]


def allowed_roots() -> list[Path]:
    if _allowed is None:
        from craei.config import load_paths  # sets the roots as a side effect

        load_paths()
    return list(_allowed or [])


def assert_heavy_path(path: str | Path) -> Path:
    """Return `path` if it is inside an allowed storage directory, else raise StorageGuardError."""
    target = _norm(Path(path))
    for root in allowed_roots():
        base = _norm(root)
        if target == base or target.startswith(base + os.sep):
            return Path(path)
    raise StorageGuardError(f"write refused outside the storage directories: {path}")


def apply_tmp(tmp_dir: str | Path) -> None:
    """Point TMP, TEMP and TMPDIR (and `tempfile`) at `tmp_dir` for this process."""
    import tempfile

    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    for var in ("TMP", "TEMP", "TMPDIR"):
        os.environ[var] = str(tmp_dir)
    tempfile.tempdir = str(tmp_dir)
