"""Load and validate YAML configuration for CRAEI."""

from pathlib import Path

import yaml

from craei import storage

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"

REQUIRED_PATH_KEYS = (
    "data_root",
    "storage_root",
    "interim_dir",
    "processed_dir",
    "outputs_dir",
)

REQUIRED_DATASET_KEYS = (
    "models",
    "scenarios",
    "variables",
    "periods",
    "bboxes",
)


def _load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_params(config_dir: Path = CONFIG_DIR) -> dict:
    params = _load_yaml(config_dir / "params.yaml")
    for name, spec in params.items():
        missing = {"value", "tier", "source"} - spec.keys()
        if missing:
            raise ValueError(f"params.yaml: '{name}' is missing {sorted(missing)}")
    return params


def load_datasets(config_dir: Path = CONFIG_DIR) -> dict:
    datasets = _load_yaml(config_dir / "datasets.yaml")
    missing = set(REQUIRED_DATASET_KEYS) - datasets.keys()
    if missing:
        raise ValueError(f"datasets.yaml: missing keys {sorted(missing)}")
    return datasets


OUTPUTS_SUBDIRS = ("tables", "audit", "diagnostics", "figures", "review")
READONLY_KEYS = {"raw_dir_readonly": "raw_dir", "isimip_global_cache_dir_readonly": "isimip_global_cache_dir"}


def geo_gpkg(paths: dict | None = None) -> Path:
    """natural_earth_brazil.gpkg of the geo root of the run (`data_root/external/geo`). Phase scripts read it through this function and never
    through a path relative to `../data` (D200 E30)."""
    return Path((paths or load_paths())["data_root"]) / "external" / "geo" / "natural_earth_brazil.gpkg"


def load_paths(config_dir: Path = CONFIG_DIR) -> dict:
    """Load `paths.local.yaml`, plus derived `outputs_{subdir}_dir` and storage keys.

    `storage_root` yields `raw_dir`, `isimip_global_cache_dir`, `isimip_staging_dir` and
    `tmp_dir` (see `craei.storage`); loading also sets TMP/TEMP/TMPDIR to `tmp_dir`.

    `outputs_dir` itself is never written to directly (COMANDO 22-B, Part 3):
    every writer uses one of the subdirectory keys below (`review`: exploratory post-hoc tables, D221) instead, so a
    fresh command cannot reintroduce a file at the outputs root by omission.
    The subdirectories are created here (not lazily inside each script) so
    every caller of `load_paths()` gets an existing, writable tree.
    """
    local_path = config_dir / "paths.local.yaml"
    if not local_path.exists():
        raise FileNotFoundError(
            f"{local_path} not found. Copy config/paths.example.yaml to "
            "config/paths.local.yaml and fill in real paths."
        )
    paths = _load_yaml(local_path)
    missing = set(REQUIRED_PATH_KEYS) - paths.keys()
    if missing:
        raise ValueError(f"paths.local.yaml: missing keys {sorted(missing)}")
    legacy = sorted(set(storage.LEGACY_KEYS) & paths.keys())
    if legacy:
        raise ValueError(f"paths.local.yaml: {legacy} are derived from storage_root; remove them")

    # Raw data, global cache, staging and temp live under `storage_root` (never the system drive).
    heavy = storage.derive_heavy_paths(paths["storage_root"])
    # Optional read-only inputs (a rerun reads the raw data and the ISIMIP cache of another root): the key replaces the derived
    # directory but it is not an allowed writer root, so every guarded write there is refused (craei.storage).
    readonly = set()
    for key, target in READONLY_KEYS.items():
        if key in paths:
            heavy[target] = str(paths[key])
            readonly.add(target)
    paths.update(heavy)
    # Root of the pre-acquired ISIMIP sets (`<root>/_sets/<set>/COMPLETE.json`, D200 E34): raw_dir/../../CRAEI_isimip, the path the
    # pipeline declares as input (`raw:../../CRAEI_isimip/...`); `isimip_sets_dir_readonly` overrides it. Read only, never a writer root.
    paths["isimip_sets_dir"] = str(paths.get("isimip_sets_dir_readonly") or Path(heavy["raw_dir"]).parent.parent / "CRAEI_isimip")
    storage.set_allowed_roots([Path(v) for k, v in heavy.items() if k not in readonly])
    storage.apply_tmp(heavy["tmp_dir"])

    # EPE reference PDFs, pre-acquired input of x9 (D200 E36): raw_dir/../../CRAEI_staging/epe; `epe_reference_dir_readonly` overrides it.
    paths["epe_reference_dir"] = str(paths.get("epe_reference_dir_readonly") or Path(heavy["raw_dir"]).parent.parent / "CRAEI_staging" / "epe")

    outputs_dir = Path(paths["outputs_dir"])
    for sub in OUTPUTS_SUBDIRS:
        sub_path = outputs_dir / sub
        sub_path.mkdir(parents=True, exist_ok=True)
        paths[f"outputs_{sub}_dir"] = str(sub_path)

    return paths
