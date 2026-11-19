"""Constants declared in config/params.yaml are the ones the code uses (D7)."""
import ast
from pathlib import Path

from craei.config import load_params
from craei.exposure import heat_levels, hedge

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _value(name):
    return load_params()[name]["value"]


def test_declared_values_match_what_the_code_runs():
    assert _value("n_boot") == 5000
    assert _value("seed") == 86
    assert _value("null_seed") == 23
    assert _value("null_n_sim") == 2000
    assert _value("fleet_null_n_sim") == 5000
    assert _value("compound_baseline_percentile") == 90
    assert _value("heat_class_dtx35_days_per_yr") == 30
    assert list(_value("heat_delta_cuts")) == [10, 20, 30]


def test_code_reads_the_declared_values():
    assert hedge.Q_EVENT == 0.9
    assert heat_levels.DELTA_CUTS == (10.0, 20.0, 30.0)


def test_scripts_read_the_wired_constants_from_params():
    wired = {"w3_bootstrap.py": ("N_BOOT", "SEED"), "w3_scenario.py": ("N_BOOT", "SEED"),
             "w4_null.py": ("SEED", "N_SIM"), "w4c_null_spi.py": ("SEED", "N_SIM"),
             "w4c_null_thermal.py": ("SEED", "N_SIM"), "w6_gcm_subset.py": ("SEED", "N_SIM")}
    for script, names in wired.items():
        text = (SCRIPTS / script).read_text(encoding="utf-8-sig")
        tree = ast.parse(text)
        for name in names:
            nodes = [n for n in tree.body if isinstance(n, ast.Assign)
                     and name in {t.id for t in ast.walk(n.targets[0]) if isinstance(t, ast.Name)}]
            assert nodes, (script, name)
            assert "load_params" in ast.unparse(nodes[0]), (script, name)
