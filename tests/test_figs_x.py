"""Plotted values of the X figures equal the tables and the citable numbers (D200 E9); the figures exist and carry the labels."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "article"))
import figs_x as F  # noqa: E402

from craei.config import load_paths  # noqa: E402

TDIR = Path(load_paths()["outputs_tables_dir"])
pytestmark = pytest.mark.skipif(not (TDIR / "x9_variance_x1.csv").exists(), reason="tables not present")


@pytest.fixture(scope="module")
def d():
    return F.plot_data()


def test_x7_citable_gw(d):
    got = [round(d["x7"][s]["median"], 2) for s in F.SCEN]
    assert got == [2.41, 3.94, 4.07, 5.34]
    assert all(d["x7"][s]["lo"] <= d["x7"][s]["median"] <= d["x7"][s]["hi"] for s in F.SCEN)


def test_x3_citable_gw(d):
    assert round(d["x3"]["baseline"]["cond"], 2) == 6.00 and round(d["x3"]["baseline"]["unc"], 2) == 2.25
    for s in F.SCEN:
        v = d["x3"][s]
        assert v["cond_lo"] <= v["cond"] <= v["cond_hi"] and v["unc_lo"] <= v["unc"] <= v["unc_hi"]


def test_x1b_citable_pp(d):
    row = d["x1b"][("hydro", "ssp370")]
    assert (round(row["published"], 1), round(row["restricted"]["excess"], 1), round(row["consistent"]["excess"], 1)) == (3.3, 8.5, 22.0)


def test_x9_citable_shares(d):
    x1, x7 = d["x9"]["x1"], d["x9"]["x7"]
    assert [round(100 * x1[k], 1) for k in ("GCM", "SSP", "indicator")] == [51.6, 9.0, 26.3]
    assert [round(100 * x7[k], 1) for k in ("GCM", "SSP", "water_model")] == [39.0, 5.3, 35.1]
    assert abs(sum(x1.values()) - 1) < 1e-9 and abs(sum(x7.values()) - 1) < 1e-9


def test_plot_data_equals_tables_cell_by_cell(d):
    import pandas as pd

    g = pd.read_csv(TDIR / "x7_gw_trigger.csv")
    s = g[(g.variant == 0) & (g.coast_km == 25) & (g.level == "summary") & (g.metric == "mean_gw") & (g.scenario == "ssp585")].iloc[0]
    assert d["x7"]["ssp585"] == dict(median=s.median_over_gcms, lo=s.gcm_min, hi=s.gcm_max)
    e = pd.read_csv(TDIR / "x1b_excess.csv")
    q = e[(e.level == "median_of_5_gcms") & (e.variant == "consistent") & (e.fleet == "thermal_water_dependent") & (e.scenario == "ssp126")].iloc[0]
    assert d["x1b"][("thermal_water_dependent", "ssp126")]["consistent"]["excess"] == q.excess_pp


def test_labels_and_no_scenario_ranking_in_code():
    src = (Path(F.__file__)).read_text(encoding="utf-8")
    assert "clima mais mudança de forçamento" in F.FORCING_LABEL
    # the forcing label is drawn on the X7, X3 and X1b figures and not mixed into the variance figure
    for fn in ("fig_x7", "fig_x3", "fig_x1b"):
        body = src.split(f"def {fn}(")[1].split("\ndef ")[0]
        assert "FORCING_LABEL" in body
    var_body = src.split("def fig_x9(")[1].split("\ndef ")[0]
    assert "sorted(" not in var_body and "SCEN" not in var_body


def test_figures_written_png_300dpi_and_svg():
    from PIL import Image

    d = Path(load_paths()["outputs_dir"]) / "article" / "figures"
    for n in F.FIGURES:
        p = d / f"{n}.png"
        if not p.exists():
            pytest.skip("figures not built")
        assert (d / f"{n}.svg").exists()
        im = Image.open(p)
        assert round(im.info.get("dpi", (0, 0))[0]) == 300


def test_x6_map_one_marker_per_plant_and_totals(d):
    m = d["x6"]
    assert len(m) == 196 and m["plant_uid"].is_unique
    assert round(m["gw"].sum(), 2) == 103.45
    assert {k: round(v, 1) for k, v in m.groupby("id_subsistema")["gw"].sum().items()} == {"N": 22.1, "NE": 10.9, "S": 15.5, "SE": 54.9}
