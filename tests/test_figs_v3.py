"""figs_v3 (command 59): the v3 outputs list their sources, use the water-dependence wording and carry the forcing label; no existing figure is touched."""

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))


def _v3():
    from craei.config import load_paths

    return Path(load_paths()["outputs_dir"]) / "article" / "v3"


def test_sources_cover_the_figures_and_tables_exist():
    import figs_v3 as f
    from craei.config import load_paths

    assert sorted(f.SOURCES) == ["fig1", "fig2", "fig3", "fig4", "fig5", "figS"]
    tdir = Path(load_paths()["outputs_tables_dir"])
    for k, names in f.SOURCES.items():
        for n in names:
            if n.endswith(".csv"):
                assert (tdir / n).exists(), (k, n)


def test_captions_wording_and_files():
    v3 = _v3()
    if not (v3 / "captions.md").exists():
        pytest.skip("phase figs_v3 not run")
    txt = (v3 / "captions.md").read_text(encoding="utf-8")
    assert "inferred water-dependence class" in txt and "cooling type" not in txt.lower()
    assert "climate plus forcing change" in txt
    for n in ("fig1_heat_class_map", "fig2_gw_trigger", "fig3_drought_exposure_map", "fig4_excess_fleet_null", "fig7_e1_hedge", "figS_micro_itumbiara_bio_alvorada"):
        assert (v3 / "figures" / f"{n}.png").exists() and (v3 / "figures" / f"{n}.pdf").exists()
