"""X1B: soc_variant reader of qtot (G1, G2), the seed of the variant null, digest and the default behaviour of x1_sri.py (G1, G3)."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from craei.config import load_params
from craei.hazards import x1b, x7


def _tree(tmp_path, wm="h08", gcm="gfdl-esm4", scen="ssp126"):
    d = tmp_path / "climate" / "isimip3b_water" / wm / gcm / scen / "qtot"
    d.mkdir(parents=True)
    (d / "a.nc").write_bytes(b"x")
    return d / "a.nc"


def _set(root, sha=None, wm="h08", gcm="gfdl-esm4"):
    d = root / "ISIMIP3b" / "OutputData" / "water_global" / "H08" / gcm / "historical"
    d.mkdir(parents=True)
    f = d / f"{wm}_{gcm}_w5e5_historical_2015soc_default_qtot_x.nc"
    f.write_bytes(b"abc")
    c = root / "_sets" / x7.SET_NAME
    c.mkdir(parents=True)
    (c / "COMPLETE.json").write_text(json.dumps({"files": {f.relative_to(root).as_posix(): {"sha256": sha or hashlib.sha256(b"abc").hexdigest()}}}), encoding="utf-8")
    return f


def test_default_reads_the_tree_file_for_every_scenario(tmp_path):
    f = _tree(tmp_path)
    assert x1b.qtot_path(tmp_path, tmp_path, "h08", "gfdl-esm4", "ssp126", "default") == f


def test_consistent_historical_needs_a_complete_verified_set(tmp_path):
    root = tmp_path / "isimip"
    f = _set(root)
    assert x1b.qtot_path(tmp_path, root, "h08", "gfdl-esm4", "historical", "consistent", ["h08"]) == f
    bad = tmp_path / "bad"
    _set(bad, sha="0" * 64)
    with pytest.raises(ValueError):
        x1b.qtot_path(tmp_path, bad, "h08", "gfdl-esm4", "historical", "consistent", ["h08"])
    with pytest.raises(FileNotFoundError):
        x1b.qtot_path(tmp_path, tmp_path / "none", "h08", "gfdl-esm4", "historical", "consistent", ["h08"])


def test_consistent_future_is_the_tree_file_and_cwatm_is_refused(tmp_path):
    f = _tree(tmp_path)
    assert x1b.qtot_path(tmp_path, tmp_path, "h08", "gfdl-esm4", "ssp126", "consistent", ["h08"]) == f
    with pytest.raises(ValueError):
        x1b.qtot_path(tmp_path, tmp_path, "cwatm", "gfdl-esm4", "historical", "consistent", ["h08"])
    with pytest.raises(ValueError):
        x1b.qtot_path(tmp_path, tmp_path, "h08", "gfdl-esm4", "historical", "nosoc", ["h08"])


def test_null_seed_restricted_is_the_x1null_one_and_consistent_is_marked():
    assert x1b.null_seed(23, "restricted", 0, 3, 2, 1) == [23, 41, 1, 0, 3, 2, 1, 0]
    assert x1b.null_seed(23, "consistent", 1, 3, 4, 3) == [23, 41, 2, 1, 3, 4, 3, 0]
    assert x1b.null_seed(23, "restricted", 0, 3, 0, 1) != x1b.null_seed(23, "consistent", 0, 3, 0, 1)


def test_digest_changes_with_the_draws_and_the_models():
    p = load_params()
    d0 = x1b.prerun_digest(p)
    q = copy.deepcopy(p)
    q["x1b_models"]["value"] = ["h08", "miroc-integ-land"]
    assert x1b.prerun_digest(q) != d0
    q = copy.deepcopy(p)
    q["fleet_null_n_sim"]["value"] = 2000
    assert x1b.prerun_digest(q) != d0 and x1b.prerun_digest(p) == d0


def test_draws_equal_the_fleet_null_draws_and_models_are_the_three_with_2015soc():
    p = load_params()
    assert p["x1b_null"]["value"]["n_sim"] == p["fleet_null_n_sim"]["value"] == 5000
    assert set(p["x1b_models"]["value"]) == set(p["x7_soc_consistent_models"]["value"]) and "cwatm" not in p["x1b_models"]["value"]


def test_x1_sri_default_arguments_keep_the_published_names():
    src = (Path(__file__).resolve().parents[1] / "scripts" / "x1_sri.py").read_text(encoding="utf-8")
    assert 'default="x1_sri"' in src and "x1b.SOC_DEFAULT" in src and 'f"{args.prefix}_{wm}.parquet"' in src
