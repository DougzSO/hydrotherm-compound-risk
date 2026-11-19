"""Figures of the article that come from the X1 to X9 tables (D200 E9; phase figs_x).

Reads existing tables only and computes no new number: every plotted value is a cell of a table (or a sum of
cells of the same table, the interactions of the variance partition). `plot_data()` returns exactly what is
drawn; tests/test_figs_x.py checks it against the tables and the citable numbers.

Figures (PNG 300 dpi and SVG, colour-blind safe Okabe-Ito palette, no 3D, units on the axes):
  fig9_x7_trigger       X7: thermal water-dependent GW under the low-flow trigger (x7_gw_trigger.csv)
  fig10_x3_conditional  X3: E[G | H] and E[G], thermal GW, H = SPI-12 hydro drought (x8_x3_c1.csv, primary)
  fig11_x1b_forcing     X1b: excess over the fleet null, three variants (x1b_excess.csv)
  fig12_x9_variance     X9: partition of the variance (x9_variance_x1.csv, x9_variance_x7.csv)
  fig13_x6_subsystem_map  X6: hydro fleet by ONS subsystem, one marker per plant (x6_subsystem_map.csv, a per-plant table)
Forcing label (L34) on the X7 and X1b figures: "clima mais mudança de forçamento". Thermal and hydro quantities are
never on the same axis. The variance figure does not order or rank the scenarios (the SSP is one term among others).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from _style import DPI, FS_NOTE, W2, apply_rc  # noqa: E402

from craei.config import load_paths  # noqa: E402

SCEN = ["baseline", "ssp126", "ssp370", "ssp585"]
FUT = SCEN[1:]
# Okabe-Ito
BLUE, ORANGE, GREEN, VERM, SKY, PURPLE, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#999999"
SCEN_COL = {"baseline": GREY, "ssp126": SKY, "ssp370": ORANGE, "ssp585": VERM}
FORCING_LABEL = "clima mais mudança de forçamento (histsoc no baseline, 2015soc no futuro; L34)"
FIGURES = ["fig9_x7_trigger", "fig10_x3_conditional", "fig11_x1b_forcing", "fig12_x9_variance", "fig13_x6_subsystem_map"]
SOURCES = {
    "fig9_x7_trigger": ["x7_gw_trigger.csv"],
    "fig10_x3_conditional": ["x8_x3_c1.csv"],
    "fig11_x1b_forcing": ["x1b_excess.csv"],
    "fig12_x9_variance": ["x9_variance_x1.csv", "x9_variance_x7.csv"],
    "fig13_x6_subsystem_map": ["x6_subsystem_map.csv"],
}


def tables_dir() -> Path:
    return Path(load_paths()["outputs_tables_dir"])


def out_dir() -> Path:
    d = Path(load_paths()["outputs_dir"]) / "article" / "figures"
    d.mkdir(parents=True, exist_ok=True)
    return d


def rd(name):
    return pd.read_csv(tables_dir() / name)


def plot_data(tdir: Path | None = None) -> dict:
    """The values of the four figures, read from the tables (no computation beyond sums of cells)."""
    def r(n):
        return pd.read_csv((tdir or tables_dir()) / n)

    g = r("x7_gw_trigger.csv")
    s = g[(g.variant == 0) & (g.coast_km == 25) & (g.level == "summary") & (g.metric == "mean_gw")].set_index("scenario")
    x7 = {sc: dict(median=float(s.loc[sc, "median_over_gcms"]), lo=float(s.loc[sc, "gcm_min"]), hi=float(s.loc[sc, "gcm_max"])) for sc in SCEN}
    t = r("x8_x3_c1.csv")
    t = t[(t.level == "median_of_5_gcms") & (t.sensitivity == "primary")].set_index("scenario")
    x3 = {sc: dict(cond=float(t.loc[sc, "cond"]), cond_lo=float(t.loc[sc, "cond_lo"]), cond_hi=float(t.loc[sc, "cond_hi"]),
                   unc=float(t.loc[sc, "unc"]), unc_lo=float(t.loc[sc, "unc_lo"]), unc_hi=float(t.loc[sc, "unc_hi"])) for sc in SCEN}
    e = r("x1b_excess.csv")
    e = e[e.level == "median_of_5_gcms"]
    x1b = {}
    for fleet in ("hydro", "thermal_water_dependent"):
        for sc in FUT:
            row = {}
            for var in ("restricted", "consistent"):
                q = e[(e.variant == var) & (e.fleet == fleet) & (e.scenario == sc)].iloc[0]
                row[var] = dict(excess=float(q.excess_pp), lo=float(q.gcm_min_pp), hi=float(q.gcm_max_pp))
            row["published"] = float(q.published_4_models_excess_pp)
            x1b[(fleet, sc)] = row
    x9 = {}
    for key, f, third in (("x1", "x9_variance_x1.csv", "indicator"), ("x7", "x9_variance_x7.csv", "water_model")):
        v = r(f).set_index("term")["share"]
        x9[key] = {"GCM": float(v["GCM"]), "SSP": float(v["SSP"]), third: float(v[third]),
                   "interactions": float(v[[i for i in v.index if ":" in i]].sum())}
    m = r("x6_subsystem_map.csv")
    x6 = m[["plant_uid", "plant_name", "gw", "id_subsistema"]].copy()
    return {"x7": x7, "x3": x3, "x1b": x1b, "x9": x9, "x6": x6}


def _save(fig, name):
    d = out_dir()
    fig.savefig(d / f"{name}.png", dpi=DPI, facecolor="white")
    fig.savefig(d / f"{name}.svg", facecolor="white")
    plt.close(fig)
    print("written:", d / f"{name}.png", "and .svg")


def _note(fig, text, y=0.01):
    fig.text(0.01, y, text, fontsize=FS_NOTE, style="italic", color="#444444", va="bottom", ha="left", wrap=True)


def fig_x7(d):
    fig, ax = plt.subplots(figsize=(W2, 3.4))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.82, bottom=0.27)
    for i, sc in enumerate(SCEN):
        v = d["x7"][sc]
        ax.bar(i, v["median"], color=SCEN_COL[sc], width=0.6, edgecolor="black", linewidth=0.5)
        ax.errorbar(i, v["median"], yerr=[[v["median"] - v["lo"]], [v["hi"] - v["median"]]], color="black", capsize=3, linewidth=0.9)
        ax.text(i + 0.33, v["median"], f"{v['median']:.2f}", va="center", ha="left", fontsize=6.5)
    ax.set_xticks(range(4), SCEN)
    ax.set_ylabel("Thermal water-dependent capacity under\nthe low-flow trigger (GW)")
    ax.set_ylim(0, 9)
    ax.set_xlim(-0.6, 3.9)
    ax.set_title("X7: capacity under the low-flow trigger, primary scope (coast 25 km, remaining fleet 24.09 GW)", loc="left", fontsize=7.5)
    fig.text(0.1, 0.89, "Rótulo: " + FORCING_LABEL, fontsize=6.5, color=BLUE, ha="left")
    _note(fig, "Bar: median over 4 water models within each GCM, then over 5 GCMs. Whiskers: minimum to maximum among the 5 GCMs (a range, not a confidence interval).\n"
               "The baseline is 10% of the fleet by construction. Envelope, not a forecast: the derating fraction (delta) is an author assumption.")
    _save(fig, "fig9_x7_trigger")


def fig_x3(d):
    fig, ax = plt.subplots(figsize=(W2, 3.4))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.82, bottom=0.27)
    w = 0.36
    for i, sc in enumerate(SCEN):
        v = d["x3"][sc]
        for off, k, col, lab in ((-w / 2, "cond", VERM, "E[G | H]: given a hydro drought month (H)"), (w / 2, "unc", BLUE, "E[G]: unconditional")):
            ax.bar(i + off, v[k], width=w, color=col, edgecolor="black", linewidth=0.5, label=lab if i == 0 else None)
            ax.errorbar(i + off, v[k], yerr=[[v[k] - v[k + "_lo"]], [v[k + "_hi"] - v[k]]], color="black", capsize=2.5, linewidth=0.9)
            ax.text(i + off, v[k + "_hi"] + 0.12, f"{v[k]:.2f}", ha="center", fontsize=6.2)
    ax.set_xticks(range(4), SCEN)
    ax.set_ylabel("Thermal water-dependent capacity under\nthe low-flow trigger (GW)")
    ax.set_ylim(0, 10.5)
    ax.legend(loc="upper left", frameon=False)
    ax.set_title("X3: thermal capacity under the X7 trigger, conditional on hydro drought (H = SPI-12; coast 25 km, delta 100%)", loc="left", fontsize=7.5)
    fig.text(0.1, 0.89, "Rótulo: " + FORCING_LABEL, fontsize=6.5, color=BLUE, ha="left")
    _note(fig, "Bars: median over 5 GCMs; whiskers: 95% interval of the block bootstrap (median over GCMs). Thermal capacity only; hydro exposure is the condition and is not\n"
               "plotted. The thermal sum of the X2 derating and the X7 trigger is not drawn here.")
    _save(fig, "fig10_x3_conditional")


def fig_x1b(d):
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.6))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.80, bottom=0.30, wspace=0.22)
    cols = {"published": GREY, "restricted": ORANGE, "consistent": GREEN}
    labs = {"published": "published (4 water models)", "restricted": "restricted (3 models, own forcing)", "consistent": "consistent (3 models, same forcing)"}
    for ax, fleet, title in zip(axes, ("hydro", "thermal_water_dependent"), ("Hydro fleet", "Thermal water-dependent fleet")):
        for i, sc in enumerate(FUT):
            row = d["x1b"][(fleet, sc)]
            for j, k in enumerate(("published", "restricted", "consistent")):
                x = i + (j - 1) * 0.27
                val = row[k] if k == "published" else row[k]["excess"]
                ax.bar(x, val, width=0.25, color=cols[k], edgecolor="black", linewidth=0.5, label=labs[k] if i == 0 else None)
                if k != "published":
                    ax.errorbar(x, val, yerr=[[val - row[k]["lo"]], [row[k]["hi"] - val]], color="black", capsize=2, linewidth=0.8)
                top = val if k == "published" else max(val, row[k]["hi"])
                ax.text(x, top + 1.2, f"{val:.1f}", ha="center", fontsize=5.5)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_xticks(range(3), FUT)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.set_ylabel("Excess over the fleet null (percentage points)")
        ax.set_ylim(-20, 65)
    axes[0].legend(loc="upper left", frameon=False, fontsize=5.8)
    fig.text(0.08, 0.95, "X1b: excess of the exposure (R_D >= 2, SPEI-12 <= -1.5) over the fleet null, 3-model forcing contrast", fontsize=7.5, ha="left")
    fig.text(0.08, 0.89, "Rótulo: " + FORCING_LABEL, fontsize=6.5, color=BLUE, ha="left")
    _note(fig, "Bars: median of the 5 GCMs; whiskers: minimum to maximum among the 5 GCMs (a range, not a confidence interval). Hydro and thermal are separate panels.\n"
               "The consistent variant isolates the effect of the forcing: the difference to the restricted variant is the forcing change (L34).")
    _save(fig, "fig11_x1b_forcing")


def fig_x9(d):
    fig, axes = plt.subplots(2, 1, figsize=(W2, 3.4), sharex=True)
    fig.subplots_adjust(left=0.27, right=0.98, top=0.86, bottom=0.27, hspace=0.55)
    cols = {"GCM": BLUE, "SSP": ORANGE, "indicator": GREEN, "water_model": GREEN, "interactions": GREY}
    rows = (("x1", "X1: excess of the hydro exposure\n(pp; 4 indicators)", "indicator"), ("x7", "X7: increment of GW under the trigger\n(25 km; 4 water models)", "water_model"))
    for ax, (key, title, third) in zip(axes, rows):
        left = 0.0
        for term in ("GCM", "SSP", third, "interactions"):
            sh = 100 * d["x9"][key][term]
            ax.barh(0, sh, left=left, color=cols[term], edgecolor="black", linewidth=0.5, height=0.6)
            ax.text(left + sh / 2, 0, f"{term.replace('_', ' ')}\n{sh:.1f}%", ha="center", va="center", fontsize=5.8, color="white" if term in ("GCM", "indicator", "water_model") else "black")
            left += sh
        ax.set_yticks([0], [title])
        ax.set_xlim(0, 100)
    axes[1].set_xlabel("Share of the variance (%)")
    fig.suptitle("X9: partition of the variance among GCM, SSP and the indicator or water model", x=0.01, ha="left", fontsize=7.5)
    _note(fig, "Terms in a fixed order (GCM, SSP, indicator or water model, interactions); the figure does not rank scenarios. Shares of a 3-way ANOVA of the 60 cells; a partition, with no interval.\n"
               "Interactions: sum of the four interaction terms of the table. The SSP explains 5 to 9%; GCM and indicator or water model dominate.")
    _save(fig, "fig12_x9_variance")


SUBSYS = {"N": VERM, "NE": ORANGE, "SE": BLUE, "S": GREEN}
SUBSYS_NAME = {"N": "North (N)", "NE": "Northeast (NE)", "SE": "Southeast / Center-West (SE)", "S": "South (S)"}


def fig_x6(d):
    from _common import brazil_plants, load_geo

    adm1, adm0, sam0 = load_geo()
    pl = d["x6"].merge(brazil_plants()[["plant_uid", "lat", "lon"]], on="plant_uid", how="left")
    assert pl["lat"].notna().all() and len(pl) == len(d["x6"]), "plants of x6_subsystem_map.csv without coordinates"
    fig, ax = plt.subplots(figsize=(W2, 4.6))
    fig.subplots_adjust(left=0.04, right=0.66, top=0.92, bottom=0.2)
    sam0.plot(ax=ax, color="#eeeeee", edgecolor="#bbbbbb", linewidth=0.3)
    adm1.plot(ax=ax, color="white", edgecolor="#888888", linewidth=0.3)
    adm0.boundary.plot(ax=ax, color="black", linewidth=0.5)
    pl = pl.sort_values("gw", ascending=False)
    for k, col in SUBSYS.items():
        x = pl[pl.id_subsistema == k]
        ax.scatter(x["lon"], x["lat"], s=6 + 55 * x["gw"], c=col, edgecolors="black", linewidths=0.3, alpha=0.85, zorder=5,
                   label=f"{SUBSYS_NAME[k]}: {len(x)} plants, {x['gw'].sum():.1f} GW")
    ax.set_xlim(-75, -33)
    ax.set_ylim(-34.5, 6)
    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")
    from matplotlib.lines import Line2D

    hs = [Line2D([0], [0], marker="o", ls="", mfc=SUBSYS[k], mec="black", ms=6, label=f"{SUBSYS_NAME[k]}: {(pl.id_subsistema == k).sum()} plants, {pl.loc[pl.id_subsistema == k, 'gw'].sum():.1f} GW") for k in SUBSYS]
    fig.legend(handles=hs, loc="center right", frameon=False, fontsize=6, title="ONS subsystem\n(marker area proportional to GW)", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("X6: hydro fleet by ONS subsystem (one marker per plant)", loc="left", fontsize=7.5)
    _note(fig, "Subsystem of each plant from x6_subsystem_map.csv (method column: ONS registry match by name and state, or macro-region fallback for 38 plants). Hydro plants only (196, 103.45 GW).\n"
               "Boundaries: GADM 4.1 (not redistributable) and Natural Earth. Thermal capacity is not drawn here.")
    _save(fig, "fig13_x6_subsystem_map")


def main():
    apply_rc()
    d = plot_data()
    fig_x7(d)
    fig_x3(d)
    fig_x1b(d)
    fig_x9(d)
    fig_x6(d)


if __name__ == "__main__":
    main()
