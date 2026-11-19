"""figs_v4 (command 63): the v4 outputs list their sources, carry the forcing label and the joint-month counts; v3 is not touched."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))


def _v4():
    from craei.config import load_paths

    return Path(load_paths()["outputs_dir"]) / "article" / "v4"


def test_sources_cover_the_figures_and_tables_exist():
    import figs_v4 as f
    from craei.config import load_paths

    assert sorted(f.SOURCES) == ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "fig3"]
    tdir = Path(load_paths()["outputs_tables_dir"])
    for k, names in f.SOURCES.items():
        for n in names:
            if n.endswith(".csv"):
                assert (tdir / n).exists(), (k, n)


def test_outputs_and_captions():
    v4 = _v4()
    if not (v4 / "captions.md").exists():
        pytest.skip("phase figs_v4 not run")
    txt = (v4 / "captions.md").read_text(encoding="utf-8")
    assert "Climate plus forcing change" in txt and "joint drought x drought" in txt
    for n in ("fig3_x13_water_availability_map", "figS1_pipeline", "figS2_micro_itumbiara_bio_alvorada", "fig4_excess_over_null", "fig3_drought_exposure_map",
              "fig6_thermal_heat_by_fuel", "fig5a_state_coexposure_hydro", "fig5b_state_coexposure_thermal", "figS7_x10_variants", "figS8_x11_rho_by_indicator"):
        assert (v4 / "figures" / f"{n}.png").exists() and (v4 / "figures" / f"{n}.pdf").exists(), n
