"""Article v3 figures (command 59, D203 to D206): Figs. 1 to 5 of ARTIGO_v3, built only from frozen tables (no number is computed here).

Output: <outputs_dir>/article/v3/figures (PNG 300 dpi and vector PDF) and v3/captions.md (the caption source list of every figure, G1).
Old figures are not overwritten: the folder is new and the existing scripts are run with CRAEI_ARTICLE_OUT pointing to it.

  Fig. 1  E1 hedge failure, Design A, three panels (fig7_e1_hedge.py; e1_hedge_*.csv, e1_colocation.csv)
  Fig. 2  X7: GW under the low-flow trigger by period (new; x7_gw_trigger.csv), label "climate plus forcing change"
  Fig. 3  map of plants with median RD >= 2 (fig3_drought_exposure_map.py; w4g_fd_unit_values.csv joined to plants.parquet)
  Fig. 4  excess over the fleet null, 4 indicators x 3 SSPs, hydro and thermal water-dependent panels (new; x1_range.csv)
  Fig. 5  heat-class map, TX35 (fig1_heat_class_map.py; w3g_heat_cell_class.csv); legend wording "inferred water-dependence class"
  Fig. S  micro-scale example (SI; D213): Itumbiara hydro SPI-12 and the TX35 days of the cell of Bio Alvorada, W5E5 1986-2014
          (w5e5_hydro_spi12.parquet, w5e5_thermal_cells_monthly.parquet, plant_cell.parquet); pair chosen by the criterion of D213, no series seen before.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "article"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from craei.config import load_paths  # noqa: E402

OUT = Path(load_paths()["outputs_dir"]) / "article" / "v3"
os.environ["CRAEI_ARTICLE_OUT"] = str(OUT)  # before the article scripts are imported: _common.article_root reads it per call

import _common  # noqa: E402
from _style import DPI, FS_NOTE, W2, apply_rc  # noqa: E402

BLUE, ORANGE, GREEN, VERM, SKY, PURPLE, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#999999"
SCEN4 = ["baseline", "ssp126", "ssp370", "ssp585"]
SCEN_NAME = {"baseline": "Baseline", "ssp126": "SSP1-2.6", "ssp370": "SSP3-7.0", "ssp585": "SSP5-8.5"}
SCEN_COL = {"baseline": GREY, "ssp126": SKY, "ssp370": ORANGE, "ssp585": VERM}
FORCING = "climate plus forcing change (histsoc in the baseline, 2015soc in the future)"
IND = [("SPEI-HS", BLUE, "o"), ("SPEI-PM", SKY, "s"), ("SPI-12", ORANGE, "^"), ("SRI-12", VERM, "D")]
SOURCES = {
    "fig1": ["e1_hedge_observed.csv", "e1_hedge_metrics.csv", "e1_hedge_delta.csv", "e1_hedge_summary.csv", "e1_colocation.csv"],
    "fig2": ["x7_gw_trigger.csv"],
    "fig3": ["w4g_fd_unit_values.csv", "plants.parquet (processed)"],
    "fig4": ["x1_range.csv"],
    "fig5": ["w3g_heat_cell_class.csv", "plants.parquet (processed)"],
    "figS": ["w5e5_hydro_spi12.parquet (processed)", "w5e5_thermal_cells_monthly.parquet (processed)", "plant_cell.parquet (processed)", "plants.parquet (processed)", "x6_subsystem_map.csv"],
}


def _patch_save():
    """Every article figure also written as a vector PDF next to the PNG (the existing scripts save PNG only)."""
    orig = _common.save_figure

    def save(fig, name, journal_width=True):
        path = orig(fig, name, journal_width)
        fig.savefig(Path(path).with_suffix(".pdf"), facecolor="white")
        return path

    _common.save_figure = save


def _save(fig, name):
    d = OUT / "figures"
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=DPI, facecolor="white")
    fig.savefig(d / f"{name}.pdf", facecolor="white")
    plt.close(fig)
    print("written:", d / f"{name}.png", "and .pdf")


def fig2():
    g = pd.read_csv(_common.tables_dir() / "x7_gw_trigger.csv")
    s = g[(g.variant == 0) & (g.coast_km == 25) & (g.level == "summary") & (g.metric == "mean_gw")].set_index("scenario")
    apply_rc()
    fig, ax = plt.subplots(figsize=(W2, 3.4))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.84, bottom=0.27)
    for i, sc in enumerate(SCEN4):
        m, lo, hi = (float(s.loc[sc, c]) for c in ("median_over_gcms", "gcm_min", "gcm_max"))
        ax.bar(i, m, color=SCEN_COL[sc], width=0.6, edgecolor="black", linewidth=0.5)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color="black", capsize=3, linewidth=0.9)
        ax.text(i + 0.33, m, f"{m:.2f}", va="center", ha="left", fontsize=6.5)
    ax.set_xticks(range(4), [SCEN_NAME[x] for x in SCEN4])
    ax.set_ylabel("Thermal water-dependent capacity under\nthe low-flow trigger (GW)")
    ax.set_ylim(0, 9)
    ax.set_xlim(-0.6, 3.9)
    ax.set_title("Capacity under the low-flow trigger (coast exit 25 km, remaining fleet 24.09 GW, derating fraction 100%)", loc="left", fontsize=7.5)
    fig.text(0.1, 0.91, "Label: " + FORCING, fontsize=6.5, color=BLUE, ha="left")
    fig.text(0.01, 0.01, "Bar: median over the 5 GCMs of the mean over 4 water models. Whiskers: minimum to maximum among the 5 GCMs (a range, not a confidence interval).\n"
             "The baseline is 10% of the fleet by construction. Envelope under an assumed derating fraction, not a forecast.", fontsize=FS_NOTE, style="italic", color="#444444", va="bottom")
    _save(fig, "fig2_gw_trigger")
    return {sc: (float(s.loc[sc, "median_over_gcms"]), float(s.loc[sc, "gcm_min"]), float(s.loc[sc, "gcm_max"])) for sc in SCEN4}


def fig4():
    r = pd.read_csv(_common.tables_dir() / "x1_range.csv")
    apply_rc()
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.3), sharey=False)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.80, bottom=0.27, wspace=0.22)
    titles = {"hydro": "Hydro (196 plants)", "thermal_water_dependent": "Thermal, water-dependent"}
    drawn = {}
    for ax, fleet in zip(axes, titles):
        d = r[r.fleet == fleet].set_index("scenario")
        for i, sc in enumerate(["ssp126", "ssp370", "ssp585"]):
            vals = [float(d.loc[sc, f"excess_{n}_pp"]) for n, _, _ in IND]
            ax.plot([i, i], [min(vals), max(vals)], color="#555555", lw=1.2, zorder=1)
            for k, ((n, c, mk), v) in enumerate(zip(IND, vals)):
                ax.plot(i + (k - 1.5) * 0.09, v, mk, color=c, ms=5, mec="black", mew=0.5, zorder=3, label=n if i == 0 else None)
            ax.text(i, 1.0, f"{int(d.loc[sc, 'n_indicators_distinguishable'])}/{int(d.loc[sc, 'n_indicators'])}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7)
            drawn[(fleet, sc)] = dict(zip([n for n, _, _ in IND], vals))
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(range(3), ["SSP1-2.6", "SSP3-7.0", "SSP5-8.5"])
        ax.set_title(titles[fleet], loc="left", fontsize=8, pad=14)
        ax.set_ylabel("Excess over the fleet null (percentage points)")
    axes[0].legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
    fig.text(0.08, 0.95, "Label: " + FORCING, fontsize=6.5, color=BLUE, ha="left")
    fig.text(0.01, 0.01, "Each marker: excess over the fleet null (median over the 5 GCMs) for one drought indicator; the grey bar joins the lowest and the highest of the 4 indicators\n"
             "(the indicator range, not a confidence interval). The fraction above each group is the number of indicators (of 4) whose\n"
             "observed share exceeds the 97.5th percentile of the null (x1_range.csv). Hydro and thermal fleets are not on one axis scale.", fontsize=FS_NOTE, style="italic", color="#444444", va="bottom")
    _save(fig, "fig4_excess_fleet_null")
    return drawn


def pair():
    """D213: the hydro plant of largest capacity of the physical Southeast (macro_region Sudeste, Itaipu out) and the operating water-dependent thermal plant
    nearest to it among those beyond the 25 km coastal band. Uses the plant tables only."""
    import numpy as np

    proc = _common.processed_dir()
    pl = pd.read_parquet(proc / "plants.parquet")
    m = pd.read_csv(_common.tables_dir() / "x6_subsystem_map.csv")
    top = m[m["macro_region"] == "Sudeste"].sort_values("gw", ascending=False).iloc[0]
    h = pl[pl["plant_uid"] == top["plant_uid"]].iloc[0]
    th = pl[(pl["country"] == "BRA") & (pl["fleet"] == "operating") & (pl["tech_class"] == "thermal_water_dependent") & (pl["dist_coast_km"] > 25)].copy()
    la1, lo1, la2, lo2 = np.radians(h["lat"]), np.radians(h["lon"]), np.radians(th["lat"]), np.radians(th["lon"])
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    th["km"] = 6371 * 2 * np.arcsin(np.sqrt(a))
    t = th.sort_values("km").iloc[0]
    assert h["plant_name"].startswith("Itumbiara") and t["plant_name"].startswith("Bio Alvorada"), (h["plant_name"], t["plant_name"])  # D213
    return h, t


def fig_micro():
    import numpy as np
    from craei.exposure import hedge

    proc = _common.processed_dir()
    h, t = pair()
    pc = pd.read_parquet(proc / "plant_cell.parquet")
    c = pc[pc["plant_uid"] == t["plant_uid"]].iloc[0]
    cid = f"{c['cell_lat']}_{c['cell_lon']}"
    months = pd.date_range("1986-01-01", "2014-12-01", freq="MS")
    spi = pd.read_parquet(proc / "w5e5_hydro_spi12.parquet")
    spi = spi[(spi["id"] == h["plant_uid"])].set_index("month")["SPI_12"].reindex(months)
    tc = pd.read_parquet(proc / "w5e5_thermal_cells_monthly.parquet")
    n35 = tc[tc["id"] == cid].set_index("month")["N35"]
    base = n35.reindex(months)
    assert not spi.isna().any() and not base.isna().any()
    thr_spi = float(_common.params()["drought_spei_threshold"])
    q90 = float(np.quantile(n35.reindex(months).to_numpy(), hedge.Q_EVENT))  # the E1 'heat' rule: local P90 over the observed months
    drought, heat = spi.to_numpy() <= thr_spi, base.to_numpy() > q90
    joint = drought & heat
    apply_rc()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W2, 4.0), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.91, bottom=0.24, hspace=0.42)
    a1.plot(months, spi.to_numpy(), color=BLUE, lw=0.9)
    a1.axhline(thr_spi, color="black", lw=0.6, ls="--")
    a1.fill_between(months, -4, 4, where=drought, color=VERM, alpha=0.18, lw=0)
    a1.set_ylabel("SPI-12 (-)")
    a1.set_title(f"Hydro: {h['plant_name'].replace(' hydroelectric plant', '')} ({h['capacity_mw'] / 1000:.2f} GW), drought when SPI-12 <= {thr_spi:g}", loc="left", fontsize=7.5)
    a2.bar(months, base.to_numpy(), width=25, color=ORANGE)
    a2.axhline(q90, color="black", lw=0.6, ls="--")
    a2.fill_between(months, 0, float(base.max()) * 1.05, where=heat, color=VERM, alpha=0.18, lw=0)
    a2.set_ylabel("Days TX >= 35 C per month")
    a2.set_ylim(0, float(base.max()) * 1.05)
    a2.set_title(f"Thermal: {t['plant_name'].replace(' power station', '')} ({t['capacity_mw']:.0f} MW, {t['km']:.1f} km away); heat when above the local P90 ({q90:.1f} days)", loc="left", fontsize=7.5)
    for m in months[joint]:
        for ax in (a1, a2):
            ax.axvline(m, color=VERM, lw=0.8, alpha=0.9)
    fig.text(0.01, 0.01, f"Observed W5E5 1986-2014 (348 months). Shaded: months of drought (top) and of heat (bottom); {int(drought.sum())} drought and {int(heat.sum())} heat months;\n"
             f"months with both (red lines): {int(joint.sum())}. One pair chosen by a rule fixed before any series was seen (D213), an illustration and not a statistic of\n"
             "the fleet. Heat rule as in E1: local P90 of the monthly days with TX >= 35 C. Hydro and thermal series share the time axis only.", fontsize=FS_NOTE, style="italic", color="#444444", va="bottom")
    _save(fig, "figS_micro_itumbiara_bio_alvorada")
    return dict(hydro=h["plant_name"], thermal=t["plant_name"], km=float(t["km"]), q90=q90, n_drought=int(drought.sum()), n_heat=int(heat.sum()), n_joint=int(joint.sum()))


def captions(x7, x4, micro):
    L = ["# Captions and sources of the article v3 figures (generated by scripts/figs_v3.py)\n"]
    L.append("Every plotted value is a cell of a frozen table; the source files of each figure are listed below.\n")
    cap = {
        "fig1": "Fig. 1. Hydrothermal hedge failure (Design A): (a) observed D against the GCM baseline D for the control pair and the heat pair, with the block-12 95% interval; "
                "(b) change of P(H and T) between baseline and future split into marginal and dependence components; (c) D by macro-region.",
        "fig2": "Fig. 2. Thermal water-dependent capacity under the low-flow trigger by period (coast exit 25 km, derating fraction 100%): median and range over the 5 GCMs. Label: " + FORCING + ".",
        "fig3": "Fig. 3. Plants with median ratio of drought exposure of at least 2 over the 5 GCMs, by scenario; marker shape is technology and size is capacity. The rule uses the parameter ratio 2.0 and no null.",
        "fig4": "Fig. 4. Excess over the fleet null by drought indicator (SPEI-HS, SPEI-PM, SPI-12, SRI-12) and scenario, hydro and thermal water-dependent fleets: median over the 5 GCMs, with the indicator range. Label: " + FORCING + ".",
        "fig5": "Fig. 5. TX35 heat-class map (0.5 degree cells) by scenario; thermal plants are drawn by inferred water-dependence class (diamond water-dependent, triangle air-only), coloured by the heat class of their cell, sized by capacity.",
    }
    for k in ("fig1", "fig2", "fig3", "fig4", "fig5"):
        L.append(f"**{cap[k]}**\n\nSources: " + ", ".join(f"`{s}`" for s in SOURCES[k]) + ".\n")
    L.append("Values drawn in Fig. 2 (median, GCM min, GCM max, GW): " + "; ".join(f"{SCEN_NAME[k]} {v[0]:.2f} ({v[1]:.2f} to {v[2]:.2f})" for k, v in x7.items()) + ".\n")
    L.append("**Fig. S. Micro-scale example (SI): " + f"{micro['hydro']} (largest hydro plant of the Southeast, Itaipu excluded) and {micro['thermal']} (nearest operating water-dependent thermal plant beyond the 25 km coastal band, {micro['km']:.1f} km), observed W5E5 1986-2014: drought months (SPI-12 <= -1.5) {micro['n_drought']}, heat months (above the local P90 of {micro['q90']:.1f} days) {micro['n_heat']}, both {micro['n_joint']}. Pair chosen by the rule of D213 before any series was seen.**\n\nSources: " + ", ".join(f"`{s}`" for s in SOURCES["figS"]) + ".\n")
    L.append("Values drawn in Fig. 4 (pp): " + "; ".join(f"{f} {s}: " + ", ".join(f"{n} {v:.2f}" for n, v in d.items()) for (f, s), d in x4.items()) + ".\n")
    _common.write_text(OUT / "captions.md", "\n".join(L))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _patch_save()
    import fig1_heat_class_map as f5
    orig_legend = f5.map_legend
    rename = {"Water-dep. thermal": "Thermal, inferred water-dependence class: water-dependent",
              "Air-cooled thermal": "Thermal, inferred water-dependence class: air-only"}

    def legend(fig, handles, n):
        for h in handles:
            if h.get_label() in rename:
                h.set_label(rename[h.get_label()])
        assert not any("cooling" in str(h.get_label()).lower() or "cooled" in str(h.get_label()).lower() for h in handles)  # G3
        return orig_legend(fig, handles, n)

    f5.map_legend = legend
    import fig3_drought_exposure_map as f3
    import fig7_e1_hedge as f1

    f1.main()
    f3.main()
    f5.main()
    x7 = fig2()
    x4 = fig4()
    micro = fig_micro()
    captions(x7, x4, micro)


if __name__ == "__main__":
    main()
