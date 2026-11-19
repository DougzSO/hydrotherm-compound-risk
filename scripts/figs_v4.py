"""Article v4 figures and SI figures (command 63): only frozen or computed tables, no number is computed here except two counts of months (S2).

Output: <outputs_dir>/article/v4 (figures/ PNG 300 dpi and vector PDF, and captions.md with the source files of each figure). v3 is not touched.

  Fig. 3 (body, ARTIGO_v4 placeholder FIGURA 6)  X13 map: classes wetter / drier / more variable / uncertain by plant, SSP5-8.5 large and SSP1-2.6, SSP3-7.0 small, GW bars by subsystem
                                                 (x13_plant_class.csv, x13_subsystem_gw.csv, plants.parquet)
  S1   pipeline diagram (config/pipeline.yaml)
  S2   micro-scale example Itumbiara and Bio Alvorada (D213): hydro SPI-12, SPI-12 of the thermal cell, TX35 days of the thermal cell
  S3   excess over the earlier pooled null (fig4_excess_over_null.py, w4c_spi_vs_spei.csv)
  S4   map RD >= 2 (fig3_drought_exposure_map.py)
  S5   heat by fuel (fig6_thermal_heat_by_fuel.py, w3_table1.csv)
  S6   co-extremes by state (fig5_state_maps.py, w3h_state_coexposure.csv)
  S7   X10 variants (x10_gw_trigger.csv, x10_fleets.csv)
  S8   X11 rho by indicator and region with 95% interval (x11_spearman.csv)
"""

import os
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "article"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from craei.config import CONFIG_DIR, load_paths  # noqa: E402

OUT = Path(load_paths()["outputs_dir"]) / "article" / "v4"
os.environ["CRAEI_ARTICLE_OUT"] = str(OUT)  # before the article scripts are imported: _common.article_root reads it per call

import _common  # noqa: E402
from _style import DPI, FS_NOTE, W2, apply_rc  # noqa: E402

BLUE, ORANGE, GREEN, VERM, SKY, PURPLE, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#999999"
SCEN4 = ["baseline", "ssp126", "ssp370", "ssp585"]
SCEN_NAME = {"baseline": "Baseline", "ssp126": "SSP1-2.6", "ssp370": "SSP3-7.0", "ssp585": "SSP5-8.5"}
SCEN_COL = {"baseline": GREY, "ssp126": SKY, "ssp370": ORANGE, "ssp585": VERM}
FORCING = "climate plus forcing change (histsoc in the baseline, 2015soc in the future)"
CLASS_COL = {"wetter": BLUE, "drier": VERM, "uncertain": "#BBBBBB"}
SUBS = ["SE", "S", "NE", "N"]
IND = [("SPEI-HS", BLUE, "o"), ("SPEI-PM", SKY, "s"), ("SPI-12", ORANGE, "^"), ("SRI-12", VERM, "D")]
SOURCES = {
    "fig3": ["x13_plant_class.csv", "x13_subsystem_gw.csv", "plants.parquet (processed)"],
    "S1": ["config/pipeline.yaml"],
    "S2": ["w5e5_hydro_spi12.parquet (processed)", "w5e5_thermal_cells_monthly.parquet (processed)", "plant_cell.parquet (processed)", "plants.parquet (processed)", "x6_subsystem_map.csv"],
    "S3": ["w4c_spi_vs_spei.csv", "w6_agreement_k.csv"],
    "S4": ["w4g_fd_unit_values.csv", "plants.parquet (processed)"],
    "S5": ["w3_table1.csv"],
    "S6": ["w3h_state_coexposure.csv"],
    "S7": ["x10_gw_trigger.csv", "x10_fleets.csv"],
    "S8": ["x11_spearman.csv"],
}


def _patch_save():
    """Every article figure also written as a vector PDF next to the PNG (the existing scripts save PNG only)."""
    orig = _common.save_figure

    def save(fig, name, journal_width=True):
        if name.startswith("fig6"):  # the heat metric is the increase in TX35 days (command 56 definition), not the absolute number
            for t in list(fig.texts) + [x for ax in fig.axes for x in ax.texts]:
                if t.get_text().startswith("Capacity with >=30"):
                    t.set_text("Capacity with a TX35 increase of >=30 days/yr (%)")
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


# ---- Fig. 3: X13 map -----------------------------------------------------------------------------------------------------
def fig_x13():
    from article_map_utils import EXTENT, base_country_map

    tab, proc = _common.tables_dir(), _common.processed_dir()
    pc = pd.read_csv(tab / "x13_plant_class.csv")
    gw = pd.read_csv(tab / "x13_subsystem_gw.csv")
    pl = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "lat", "lon"])
    pc = pc.merge(pl, on="plant_uid", how="left")
    assert pc[["lat", "lon"]].notna().all().all()
    hydro = pc[pc["kind"] == "hydro_operating"]
    therm = pc[(pc["kind"] == "thermal") & (pc["gw_thermal_primary"] > 0)]
    adm1, adm0, sam0 = _common.load_geo()
    apply_rc()
    ratio = (EXTENT[3] - EXTENT[2]) / (EXTENT[1] - EXTENT[0])
    fig = plt.figure(figsize=(17, 9.4))
    Wf, Hf = 17.0, 9.4
    big_w = 6.4
    sm_w = 3.2

    def axes_at(left, top, w):
        return fig.add_axes([left / Wf, 1 - (top + w * ratio) / Hf, w / Wf, w * ratio / Hf])

    a_big = axes_at(0.55, 0.55, big_w)
    a_s1 = axes_at(0.55 + big_w + 0.45, 0.55, sm_w)
    a_s2 = axes_at(0.55 + big_w + 0.45, 0.55 + sm_w * ratio + 0.55, sm_w)
    maps = {"ssp585": a_big, "ssp126": a_s1, "ssp370": a_s2}
    for ssp, ax in maps.items():
        base_country_map(ax, EXTENT, adm1, adm0, sam0, left_labels=ssp == "ssp585", tick_fs=7.0)
        big = ssp == "ssp585"
        if not big:  # the scale-bar labels collide on the small panels
            for t in list(ax.texts):
                if t.get_text().strip() in ("0", "250", "500 km", "500", "km"):
                    t.remove()
        for df, mk, scale in ((hydro, "o", 1.0), (therm, "D", 0.55)):
            d = df[df["ssp"] == ssp].copy()
            cap = (d["gw_hydro"] if mk == "o" else d["gw_thermal_primary"]) * 1000.0
            area = _common.marker_size(cap, scale) * (1.0 if big else 0.45)
            d = d.assign(area=area).sort_values("area", ascending=False)
            for cls in ("uncertain", "drier", "wetter"):
                x = d[d["class"] == cls]
                ax.scatter(x["lon"], x["lat"], s=x["area"], marker=mk, c=CLASS_COL[cls], edgecolors="black", linewidths=0.35 if big else 0.2, alpha=0.9, zorder=6)
            v = d[d["more_variable"]]
            ax.scatter(v["lon"], v["lat"], s=v["area"] * 1.9, marker=mk, facecolors="none", edgecolors="black", linewidths=1.6, zorder=7)
        n = {c: int(((hydro["ssp"] == ssp) & (hydro["class"] == c)).sum() + ((therm["ssp"] == ssp) & (therm["class"] == c)).sum()) for c in CLASS_COL}
        ax.set_title(f"{SCEN_NAME[ssp]}: {n['wetter']} wetter, {n['drier']} drier, {n['uncertain']} uncertain", fontsize=12 if big else 8.5, weight="bold", pad=5)
    # GW bars by subsystem and class, SSP5-8.5
    g = gw[(gw["ssp"] == "ssp585") & (gw["class"].isin(["wetter", "drier", "uncertain"])) & (gw["subsystem"].isin(SUBS))]
    left0 = 0.55 + big_w + 0.45 + sm_w + 0.75
    bw = Wf - left0 - 0.35
    for k, (fleet, title) in enumerate((("hydro_operating", "Operating hydropower (103.45 GW)"), ("thermal_primary", "Water-dependent thermal beyond 25 km (24.09 GW)"))):
        ax = fig.add_axes([(left0 + 0.55) / Wf, 1 - (0.95 + k * 3.95 + 3.0) / Hf, (bw - 0.55) / Wf, 3.0 / Hf])
        gg = g[g["fleet"] == fleet].pivot(index="subsystem", columns="class", values="gw").reindex(SUBS)
        bottom = np.zeros(len(SUBS))
        for cls in ("wetter", "drier", "uncertain"):
            ax.bar(SUBS, gg[cls].to_numpy(), bottom=bottom, color=CLASS_COL[cls], edgecolor="black", linewidth=0.4, label=cls)
            bottom += gg[cls].to_numpy()
        ax.set_ylabel("GW, SSP5-8.5", fontsize=9)
        ax.set_title(title, fontsize=9, loc="left")
        ax.tick_params(labelsize=9)
        for i, s in enumerate(SUBS):
            ax.text(i, bottom[i] + 0.01 * bottom.max(), f"{bottom[i]:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, bottom.max() * 1.12)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    from matplotlib.lines import Line2D

    h = [Line2D([0], [0], marker="o", ls="", mfc="gray", mec="black", ms=8, label="Hydro (operating)"),
         Line2D([0], [0], marker="D", ls="", mfc="gray", mec="black", ms=7, label="Water-dependent thermal"),
         Line2D([0], [0], marker="o", ls="", mfc=BLUE, mec="black", ms=8, label="Wetter (robust)"),
         Line2D([0], [0], marker="o", ls="", mfc=VERM, mec="black", ms=8, label="Drier (robust)"),
         Line2D([0], [0], marker="o", ls="", mfc="#BBBBBB", mec="black", ms=8, label="Uncertain"),
         Line2D([0], [0], marker="o", ls="", mfc="none", mec="black", mew=1.6, ms=10, label="More variable (ring)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=6, fontsize=10)
    fig.text(0.01, 0.065, "Change in mean runoff 2041-2070 against 1985-2014; wetter: median of 20 members >= +10% and at least 14 members positive; drier: median <= -10% and at least 14 negative; "
             "uncertain: the rest. Climate plus forcing change.", fontsize=FS_NOTE + 1, style="italic", color="#444444")
    _save(fig, "fig3_x13_water_availability_map")
    return {"n_hydro": int((hydro["ssp"] == "ssp585").sum()), "n_thermal": int((therm["ssp"] == "ssp585").sum())}


# ---- S1: pipeline diagram ------------------------------------------------------------------------------------------------
GROUP_OF = {}
for _n in ("acquire", "geo", "inventory", "spatial"):
    GROUP_OF[_n] = "data and inventory"
for _n in ("indices", "hydro", "hazards", "w5e5", "w3", "w4", "coexposure", "e1", "e3", "w6", "fleetnull"):
    GROUP_OF[_n] = "hazards and baseline results"
for _n in ("x5", "x1", "x1null", "x2", "x6_map", "x6", "x7", "x1b", "x3", "x8", "siga_b4", "x9", "x10", "x11", "x13"):
    GROUP_OF[_n] = "extension analyses (X)"
for _n in ("article", "figs_x", "figs_v3", "figs_v4"):
    GROUP_OF[_n] = "article figures and tables"
GROUP_OF["headlines"] = "checks"
GROUP_COL = {"data and inventory": "#D9E8F5", "hazards and baseline results": "#FDE7C7", "extension analyses (X)": "#D5EFE3", "article figures and tables": "#F3D9E8", "checks": "#E0E0E0"}


def fig_s1():
    cfg = yaml.safe_load(open(CONFIG_DIR / "pipeline.yaml", encoding="utf-8"))
    ph = cfg["phases"]
    names = [p["name"] for p in ph]
    assert all(n in GROUP_OF for n in names), [n for n in names if n not in GROUP_OF]
    ncol = 7
    nrow = -(-len(ph) // ncol)
    apply_rc()
    fig, ax = plt.subplots(figsize=(W2 * 1.9, 5.4))
    ax.set_xlim(0, ncol)
    ax.set_ylim(0, nrow)
    ax.axis("off")
    pos = {}
    for i, p in enumerate(ph):
        r, c = divmod(i, ncol)
        x, y = c + 0.06, nrow - r - 0.92
        pos[p["name"]] = (x + 0.44, y + 0.43)
        ax.add_patch(plt.Rectangle((x, y), 0.88, 0.86, facecolor=GROUP_COL[GROUP_OF[p["name"]]], edgecolor="black", lw=0.6))
        n_in = len([s for s in p.get("inputs", []) if str(s).startswith("phase:")])
        n_out = len(p.get("outputs", []))
        ax.text(x + 0.44, y + 0.66, f"{i + 1}. {p['name']}", ha="center", va="center", fontsize=8.5, weight="bold")
        ax.text(x + 0.44, y + 0.30, f"in: {n_in} phases\nout: {n_out} files", ha="center", va="center", fontsize=6.5)
    for i in range(len(ph) - 1):
        (x1, y1), (x2, y2) = pos[names[i]], pos[names[i + 1]]
        if abs(y1 - y2) < 1e-9:
            ax.annotate("", xy=(x2 - 0.44, y2), xytext=(x1 + 0.44, y1), arrowprops=dict(arrowstyle="->", lw=0.7))

    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(facecolor=c, edgecolor="black", label=k) for k, c in GROUP_COL.items()], loc="lower center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.08)
    _save(fig, "figS1_pipeline")
    return len(ph)


# ---- S2: micro-scale -----------------------------------------------------------------------------------------------------
def pair():
    """D213: the hydro plant of largest capacity of the physical Southeast (macro_region Sudeste, Itaipu out) and the operating water-dependent thermal plant
    nearest to it among those beyond the 25 km coastal band. Plant tables only."""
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
    from craei.exposure import hedge

    proc = _common.processed_dir()
    h, t = pair()
    pc = pd.read_parquet(proc / "plant_cell.parquet")
    c = pc[pc["plant_uid"] == t["plant_uid"]].iloc[0]
    cid = f"{c['cell_lat']}_{c['cell_lon']}"
    months = pd.date_range("1986-01-01", "2014-12-01", freq="MS")
    hs = pd.read_parquet(proc / "w5e5_hydro_spi12.parquet")
    spi_h = hs[hs["id"] == h["plant_uid"]].set_index("month")["SPI_12"].reindex(months)
    tc = pd.read_parquet(proc / "w5e5_thermal_cells_monthly.parquet")
    cell = tc[tc["id"] == cid].set_index("month")
    spi_t = cell["SPI_12"].reindex(months)
    n35 = cell["N35"].reindex(months)
    assert not spi_h.isna().any() and not spi_t.isna().any() and not n35.isna().any()
    thr = float(_common.params()["drought_spei_threshold"])
    q90 = float(np.quantile(n35.to_numpy(), hedge.Q_EVENT))  # the E1 heat rule: local P90 over the observed months
    dh, dt, heat = spi_h.to_numpy() <= thr, spi_t.to_numpy() <= thr, n35.to_numpy() > q90
    j_dd, j_dh = dh & dt, dh & heat
    apply_rc()
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(W2, 5.6), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.2, hspace=0.45)
    name_h = h["plant_name"].replace(" hydroelectric plant", "")
    name_t = t["plant_name"].replace(" power station", "")
    a1.plot(months, spi_h.to_numpy(), color=BLUE, lw=0.9)
    a1.axhline(thr, color="black", lw=0.6, ls="--")
    a1.fill_between(months, -4, 4, where=dh, color=VERM, alpha=0.18, lw=0)
    a1.set_ylabel("SPI-12 (-)")
    a1.set_title(f"Hydro: {name_h} ({h['capacity_mw'] / 1000:.2f} GW), catchment drought when SPI-12 <= {thr:g}", loc="left", fontsize=7.5)
    a2.plot(months, spi_t.to_numpy(), color=GREEN, lw=0.9)
    a2.axhline(thr, color="black", lw=0.6, ls="--")
    a2.fill_between(months, -4, 4, where=dt, color=VERM, alpha=0.18, lw=0)
    a2.set_ylabel("SPI-12 (-)")
    a2.set_title(f"Thermal: {name_t} ({t['capacity_mw']:.0f} MW, {t['km']:.1f} km away), cell drought when SPI-12 <= {thr:g}", loc="left", fontsize=7.5)
    a3.bar(months, n35.to_numpy(), width=25, color=ORANGE)
    a3.axhline(q90, color="black", lw=0.6, ls="--")
    a3.fill_between(months, 0, float(n35.max()) * 1.05, where=heat, color=VERM, alpha=0.18, lw=0)
    a3.set_ylabel("Days TX >= 35 C")
    a3.set_ylim(0, float(n35.max()) * 1.05)
    a3.set_title(f"Thermal cell heat: above the local P90 ({q90:.1f} days)", loc="left", fontsize=7.5)
    for m in months[j_dd]:
        for ax in (a1, a2):
            ax.axvline(m, color=VERM, lw=0.9, alpha=0.9)
    for m in months[j_dh]:
        a3.axvline(m, color=VERM, lw=0.9, alpha=0.9)
    fig.text(0.01, 0.01, f"Observed W5E5 1986-2014 (348 months). Shaded: drought months of the hydro catchment ({int(dh.sum())}) and of the thermal cell ({int(dt.sum())}), and heat\n"
             f"months ({int(heat.sum())}). Red lines: months with hydro drought and thermal-cell drought ({int(j_dd.sum())}) in the upper two panels, and with hydro drought and\n"
             f"heat ({int(j_dh.sum())}) in the lower one. One pair chosen by a rule fixed before any series was seen (D213), an illustration and not a statistic of the fleet.\n"
             "Heat rule as in E1: local P90 of the monthly days with TX >= 35 C.", fontsize=FS_NOTE, style="italic", color="#444444", va="bottom")
    _save(fig, "figS2_micro_itumbiara_bio_alvorada")
    return dict(hydro=name_h, thermal=name_t, km=float(t["km"]), q90=q90, n_dh=int(dh.sum()), n_dt=int(dt.sum()), n_heat=int(heat.sum()), n_dd=int(j_dd.sum()), n_dheat=int(j_dh.sum()))


# ---- S7: X10 variants ----------------------------------------------------------------------------------------------------
def fig_s7():
    x = pd.read_csv(_common.tables_dir() / "x10_gw_trigger.csv")
    fl = pd.read_csv(_common.tables_dir() / "x10_fleets.csv").set_index("variant")
    x = x[(x["metric"] == "mean_gw") & (x["coast_km"] == 25)]
    names = {"V0": "V0 reference classification", "V1": "V1 bioenergy out of the water-dependent set", "V2": "V2 combined cycle at one third"}
    apply_rc()
    fig, axes = plt.subplots(1, 3, figsize=(W2 * 1.35, 3.3), sharey=False)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.84, bottom=0.2, wspace=0.28)
    vals = {}
    for ax, v in zip(axes, ("V0", "V1", "V2")):
        d = x[x["variant"] == v].set_index("scenario").reindex(SCEN4)
        for i, s in enumerate(SCEN4):
            ax.bar(i, d.loc[s, "median_over_gcms"], color=SCEN_COL[s], edgecolor="black", linewidth=0.4)
            ax.plot([i, i], [d.loc[s, "gcm_min"], d.loc[s, "gcm_max"]], color="black", lw=1.0)
            ax.text(i, d.loc[s, "gcm_max"] * 1.02, f"{d.loc[s, 'median_over_gcms']:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(4))
        ax.set_xticklabels([SCEN_NAME[s] for s in SCEN4], rotation=30, ha="right", fontsize=7)
        ax.set_ylim(0, float(d["gcm_max"].max()) * 1.18)
        ax.set_title(f"{names[v]}\nfleet beyond 25 km: {fl.loc[v, 'fleet_25km_gw']:.2f} GW ({int(fl.loc[v, 'plants_25km'])} plants)", fontsize=7.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        vals[v] = {s: (float(d.loc[s, "median_over_gcms"]), float(d.loc[s, "gcm_min"]), float(d.loc[s, "gcm_max"])) for s in SCEN4}
    axes[0].set_ylabel("GW under the low-flow trigger")
    fig.text(0.01, 0.01, "Mean monthly capacity under the trigger (runoff below the baseline P10), loss fraction 100%;\nbars: median over 5 GCMs, whiskers: GCM minimum and maximum. Label: " + FORCING + ".", fontsize=FS_NOTE, style="italic", color="#444444")
    _save(fig, "figS7_x10_variants")
    return vals


# ---- S8: X11 rho ---------------------------------------------------------------------------------------------------------
def fig_s8():
    s = pd.read_csv(_common.tables_dir() / "x11_spearman.csv")
    s = s[s["lag"] == 0]
    regions = ["SE/CO", "S", "NE", "N"]
    models = ["SRI-cwatm", "SRI-h08", "SRI-miroc-integ-land", "SRI-watergap2-2e"]
    apply_rc()
    fig, axes = plt.subplots(1, 4, figsize=(W2 * 1.35, 3.1), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.86, bottom=0.27, wspace=0.08)
    vals = {}
    for ax, g in zip(axes, regions):
        d = s[s["group"] == g].set_index("index")
        for i, (nm, col, mk) in enumerate(IND):
            r = d.loc[nm]
            ax.errorbar(i, r["rho"], yerr=[[r["rho"] - r["ci_lo"]], [r["ci_hi"] - r["rho"]]], fmt=mk, color=col, ms=6, capsize=3, lw=1.1)
            vals[(g, nm)] = (float(r["rho"]), float(r["ci_lo"]), float(r["ci_hi"]))
        ax.scatter([3.0 + 0.0] * 4, [d.loc[m, "rho"] for m in models], s=9, color="#555555", zorder=5, marker="_", linewidths=1.0)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels([n for n, _, _ in IND], rotation=40, ha="right", fontsize=7)
        ax.set_xlim(-0.6, 3.6)
        ax.set_title(f"{g} (n = {int(d.loc['SPEI-HS', 'n'])})", fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Spearman rho, lag 0")
    axes[0].set_ylim(-0.15, 0.95)
    fig.text(0.01, 0.01, "Observed 2000-2019 (240 months), capacity-weighted regional index against the standardized ENA anomaly of the ONS; points: rho, bars: 95% interval\n(block-12 bootstrap, 2,000 resamples). "
             "Grey dashes: SRI-12 of each of the 4 water models; the SRI-12 point is the median of the 4 models.", fontsize=FS_NOTE, style="italic", color="#444444")
    _save(fig, "figS8_x11_rho_by_indicator")
    return vals


def captions(x13, n_ph, micro, s7, s8):
    L = ["# Captions and sources of the article v4 figures (generated by scripts/figs_v4.py)\n"]
    L.append("Every plotted value is a cell of a table; the source files of each figure are listed below. Figures 1, 2, 4 and 5 of ARTIGO_v4 are those of v3 (data/outputs/article/v3/figures).\n")
    cap = {
        "fig3": "Fig. 3 (placeholder FIGURA 6). Change in water availability at operating hydropower catchments and water-dependent thermal plants (beyond 25 km from the coast), 2041-2070 against 1985-2014: robustly wetter, robustly drier and uncertain (median of 20 members; at least 14 of 20 of the same sign), with more-variable plants ringed; SSP5-8.5 large, SSP1-2.6 and SSP3-7.0 small, capacity by subsystem and class for SSP5-8.5. Climate plus forcing change.",
        "S1": f"Supplementary Fig. S1. CRAEI pipeline: the {n_ph} phases of config/pipeline.yaml in run order, with the number of phase inputs and of output files.",
        "S2": "Supplementary Fig. S2. Plant-scale example: Itumbiara hydropower plant and the Bio Alvorada thermal plant, W5E5 1986-2014: catchment drought, thermal-cell drought and thermal-cell heat months and their joint months.",
        "S3": "Supplementary Fig. S3. Drought exposure of the operating fleet relative to the earlier pooled null (median and range over 5 GCMs).",
        "S4": "Supplementary Fig. S4. Projected drought exposure (RD >= 2, SPEI-HS) of hydroelectric and thermal power plants, 2041-2070; plants classified on the median RD across GCMs.",
        "S5": "Supplementary Fig. S5. Share of fuel-class capacity with an increase of at least 30 days per year of TX35, by fuel.",
        "S6": "Supplementary Fig. S6. Capacity in cells co-classified as extreme for heat and drought by state (spatial co-exposure, not simultaneous occurrence).",
        "S7": "Supplementary Fig. S7. Capacity under the low-flow trigger by classification variant (V0, V1, V2), median and GCM range.",
        "S8": "Supplementary Fig. S8. Lag-0 correlation between drought indicators and ENA by region, with 95% intervals.",
    }
    for k in ("fig3", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"):
        L.append(f"**{cap[k]}**\n\nSources: " + ", ".join(f"`{s}`" for s in SOURCES[k]) + ".\n")
    L.append(f"Fig. 3 draws {x13['n_hydro']} operating hydro plants and {x13['n_thermal']} thermal plants; the 28 planned hydro plants are classified in x13_plant_class.csv and not drawn.\n")
    L.append(f"S2 counts (the only numbers not read from a cell; computed from the frozen series): hydro drought {micro['n_dh']}, thermal-cell drought {micro['n_dt']}, heat {micro['n_heat']} (P90 {micro['q90']:.1f} days), joint drought x drought {micro['n_dd']}, joint hydro drought x heat {micro['n_dheat']}; "
             f"{micro['hydro']} and {micro['thermal']} ({micro['km']:.1f} km).\n")
    _common.write_text(OUT / "captions.md", "\n".join(L))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _patch_save()
    x13 = fig_x13()
    n_ph = fig_s1()
    micro = fig_micro()
    s7 = fig_s7()
    s8 = fig_s8()
    import fig3_drought_exposure_map as f3
    import fig4_excess_over_null as f4
    import fig5_state_maps as f5
    import fig6_thermal_heat_by_fuel as f6

    for mod in (f4, f3, f6, f5):
        mod.main()
    captions(x13, n_ph, micro, s7, s8)


if __name__ == "__main__":
    main()
