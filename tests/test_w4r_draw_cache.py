"""Draw cache of scripts/w4r_null_production.py: a cache is reused only when its signature matches."""

import importlib.util
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("w4r_null_production", REPO / "scripts" / "w4r_null_production.py")
w4r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w4r)


def _fake_simulate(pool, variant, n_sim, rng):
    calls.append(pool.shape[0])
    return {"series": np.zeros(3, int), "fd_base": np.zeros(3), "fd_fut": np.ones(3),
            "fd_h1": np.zeros(3), "fd_h2": np.zeros(3), "n_fail": 0}


calls = []


def _setup(monkeypatch):
    calls.clear()
    monkeypatch.setattr(w4r.ne, "simulate_emulated", _fake_simulate)


def _pool(n):
    keys = [(f"id{i}", "gcm") for i in range(n)]
    return keys, np.arange(n * 360, dtype=float).reshape(n, 360)


def _seq():
    return np.random.SeedSequence([23, 99, 20]).spawn(1)[0]


def test_cache_with_same_signature_is_reused(tmp_path, monkeypatch):
    _setup(monkeypatch)
    keys, pool = _pool(5)
    w4r.get_draws("catchment", "year", pool, 100, _seq(), tmp_path, True, keys)
    sim = w4r.get_draws("catchment", "year", pool, 100, _seq(), tmp_path, True, keys)
    assert calls == [5]  # simulated once, second call loaded the cache
    assert int(sim["n_fail"]) == 0 and "pool_n" not in sim


def test_stale_pool_size_is_regenerated(tmp_path, monkeypatch, capsys):
    _setup(monkeypatch)
    keys, pool = _pool(5)
    w4r.get_draws("catchment", "year", pool, 100, _seq(), tmp_path, True, keys)
    keys6, pool6 = _pool(6)
    w4r.get_draws("catchment", "year", pool6, 100, _seq(), tmp_path, True, keys6)
    assert calls == [5, 6]
    out = capsys.readouterr().out
    assert "refused" in out and "pool_n" in out


def test_same_size_different_keys_or_seed_is_regenerated(tmp_path, monkeypatch):
    _setup(monkeypatch)
    keys, pool = _pool(5)
    w4r.get_draws("cell", "year", pool, 100, _seq(), tmp_path, True, keys)
    other = [(f"x{i}", "gcm") for i in range(5)]
    w4r.get_draws("cell", "year", pool, 100, _seq(), tmp_path, True, other)
    w4r.get_draws("cell", "year", pool, 100, np.random.SeedSequence(1), tmp_path, True, other)
    assert calls == [5, 5, 5]


def test_legacy_cache_without_signature_is_regenerated(tmp_path, monkeypatch):
    _setup(monkeypatch)
    keys, pool = _pool(5)
    np.savez_compressed(tmp_path / "draws_cell_year.npz", n_sim=100, **_fake_simulate(pool, "year", 100, None))
    calls.clear()
    w4r.get_draws("cell", "year", pool, 100, _seq(), tmp_path, True, keys)
    assert calls == [5]
