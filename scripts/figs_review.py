"""Review-round figures (command 78): regenerated main figures 1-5 and the SI figures requested by the co-authors.

Reads the article tables (outputs_tables_dir) and the review tables (outputs_review_dir); writes PNG (600 dpi) and PDF
to <outputs_figures_dir>/review. Text is at least 8 pt at the printed width (180 mm, two columns), GCMs are identified
by marker and colour, the type of every interval is stated in the legend. Every figure is exploratory_posthoc material
except where it only redraws a V0 table; no number is computed here that a table does not already hold, except the
per-GCM points of Fig 4 (recomputed with the functions of w4c_spi_vs_spei.py and gated against its table) and the
event masks of Fig 1d (gated against the observed counts).

    python scripts/figs_review.py [fig1 fig2 ...]      # no argument: all figures
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from craei.config import load_paths  # noqa: E402

MM = 1 / 25.4
W2 = 180 * MM
FS = 8.0
plt.rcParams.update({
    "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "legend.title_fontsize": FS, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})

P = load_paths()
TAB = Path(P["outputs_tables_dir"])
REV = Path(P["outputs_review_dir"])
OUT = Path(P["outputs_figures_dir"]) / "review"
OUT.mkdir(parents=True, exist_ok=True)

GCMS = ["gfdl-esm4", "ipsl-cm6a-lr", "mpi-esm1-2-hr", "mri-esm2-0", "ukesm1-0-ll"]
GCM_LABEL = {"gfdl-esm4": "GFDL-ESM4", "ipsl-cm6a-lr": "IPSL-CM6A-LR", "mpi-esm1-2-hr": "MPI-ESM1-2-HR",
             "mri-esm2-0": "MRI-ESM2-0", "ukesm1-0-ll": "UKESM1-0-LL"}
GCM_MARK = dict(zip(GCMS, ["o", "s", "^", "D", "v"]))
GCM_COL = dict(zip(GCMS, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]))
SSPS = ["ssp126", "ssp370", "ssp585"]
SSP_LABEL = {"ssp126": "SSP1-2.6", "ssp370": "SSP3-7.0", "ssp585": "SSP5-8.5", "baseline": "Baseline"}
SSP_COL = {"ssp126": "#2b83ba", "ssp370": "#e08214", "ssp585": "#d7191c", "baseline": "#777777"}
OBS = "#000000"


def rt(name):
    return pd.read_csv(TAB / name)


def rr(name):
    return pd.read_csv(REV / name)


def save(fig, name):
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
        fig.savefig(OUT / f"{name}.{ext}", facecolor="white", **kw)
    print("written:", OUT / f"{name}.png")
    plt.close(fig)


def letter(ax, s, dx=-0.0, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=FS + 2, fontweight="bold", va="bottom", ha="left")


def letterf(fig, ax, s, off_in, fh):
    fig.text(0.008, ax.get_position().y1 + off_in / fh, s, fontsize=FS + 2, fontweight="bold", va="bottom", ha="left")


def gcm_legend(ax, loc="upper right", extra=None, **kw):
    h = [Line2D([], [], ls="", marker=GCM_MARK[g], mfc=GCM_COL[g], mec="k", mew=0.4, ms=5, label=GCM_LABEL[g])
         for g in GCMS] + (extra or [])
    return ax.legend(handles=h, loc=loc, frameon=False, handletextpad=0.3, borderpad=0.2, labelspacing=0.25, **kw)


def jitter(i, n=5, w=0.5):
    return (i - (n - 1) / 2) * w / (n - 1)


# --------------------------------------------------------------------------------------------------------------- Fig 1
PAIRS = [("spi", "spi", "Hydro SPI-12 x thermal SPI-12"), ("spei", "spei", "Hydro SPEI-12 x thermal SPEI-12"),
         ("spi", "any_spi", "Hydro SPI x thermal SPI (any plant)"),
         ("spei", "any_spei", "Hydro SPEI x thermal SPEI (any plant)"),
         ("spi", "heat", "Hydro SPI x thermal heat (event P90)"), ("spei", "heat", "Hydro SPEI x thermal heat")]
REGIONS = ["Norte", "Nordeste", "Centro-Oeste", "Sudeste", "Sul"]


def build_fig1():
    obs = rt("e1_hedge_observed.csv")
    obs = obs[obs.fleet == "operating"].set_index(["h_channel", "t_channel"])
    met = rt("e1_hedge_metrics.csv")
    met = met[(met.fleet == "operating") & (met.variant == "A") & (met.period == "baseline") & (met.block == 12)]
    FH = 11.4
    fig = plt.figure(figsize=(W2, FH))
    L, WD = 0.38, 0.53
    cur = [0.3]

    def place(h_in, above=0.0, below=0.6):
        cur[0] += above
        bot = 1 - (cur[0] + h_in) / FH
        r = [L, bot, WD, h_in / FH]
        cur[0] += h_in + below
        return r
    # (a) D with CI and each GCM
    ax = fig.add_axes(place(1.9, below=1.0))
    for i, (h, t, lab) in enumerate(PAIRS[::-1]):
        r = obs.loc[(h, t)]
        ax.plot([r.D_lo_b12, r.D_hi_b12], [i, i], color=OBS, lw=1.6, solid_capstyle="butt", zorder=3)
        ax.plot(r.D, i, "o", color=OBS, ms=6, zorder=4)
        m = met[(met.h_channel == h) & (met.t_channel == t)].set_index("model")
        for k, g in enumerate(GCMS):
            ax.plot(m.loc[g, "D"], i + jitter(k, w=0.55), ls="", marker=GCM_MARK[g], mfc=GCM_COL[g], mec="k",
                    mew=0.3, ms=4.5, zorder=2)
        assert abs(np.median(m.loc[GCMS, "D"]) - r.D_gcm_baseline_median) < 1e-9, (h, t)
    ax.axvline(1, color="0.5", lw=0.7, ls=":")
    ax.set_yticks(range(len(PAIRS)))
    ax.set_yticklabels([p[2] for p in PAIRS[::-1]])
    ax.set_xlabel("Coincidence ratio D = P(HT) / (P(H) P(T))")
    ax.set_ylim(-0.6, len(PAIRS) - 0.4)
    ax.set_xlim(0, 12)
    ex = [Line2D([], [], color=OBS, marker="o", lw=1.6, ms=5, label="W5E5 1986-2014, 95% moving-block bootstrap CI (block 12)")]
    h = [Line2D([], [], ls="", marker=GCM_MARK[g], mfc=GCM_COL[g], mec="k", mew=0.4, ms=5, label=GCM_LABEL[g] + (" (GCM baseline 1985-2014)" if g == GCMS[0] else "")) for g in GCMS]
    ax.legend(handles=ex + h, loc="upper left", bbox_to_anchor=(-0.52, -0.2), ncol=2, frameon=False, handletextpad=0.3,
              borderpad=0.1, labelspacing=0.25, columnspacing=1.0)
    letterf(fig, ax, "a", 0.07, FH)
    # (b) Shapley by SSP, points per GCM
    b5 = rr("b5_by_gcm_ssp.csv")
    b5 = b5[(b5.h_channel == "spi") & (b5.t_channel == "spi")]
    ax = fig.add_axes(place(1.2, below=0.8))
    comps = [("shapley_P_H", "P(H)"), ("shapley_P_T", "P(T)"), ("shapley_D", "D")]
    for si, s in enumerate(SSPS):
        for ci, (c, _) in enumerate(comps):
            x0 = si * 4 + ci
            v = b5[b5.scenario == s].set_index("model")[c].reindex(GCMS) * 100
            ax.bar(x0, v.median(), width=0.75, color=SSP_COL[s], alpha=0.35, ec=SSP_COL[s], lw=0.8)
            for k, g in enumerate(GCMS):
                ax.plot(x0 + jitter(k, w=0.55), v[g], ls="", marker=GCM_MARK[g], mfc=GCM_COL[g], mec="k", mew=0.3,
                        ms=4.5, zorder=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylim(-32, 40)
    ax.set_xticks([si * 4 + ci for si in range(3) for ci in range(3)])
    ax.set_xticklabels([c[1] for _ in SSPS for c in comps])
    for si, s in enumerate(SSPS):
        ax.text(si * 4 + 1, -0.22, SSP_LABEL[s], transform=ax.get_xaxis_transform(), ha="center", va="top",
                color=SSP_COL[s], fontweight="bold")
    ax.set_ylabel("Shapley share of\nchange in P(HT) (pp)")
    ax.legend(handles=[Line2D([], [], marker="s", ls="", mfc="0.8", mec="0.4", ms=6,
                              label="bar: median of the 5 GCMs; points: GCMs (as in a)")],
              loc="upper left", frameon=False, handletextpad=0.2, borderpad=0.1)
    letterf(fig, ax, "b", 0.07, FH)
    # (c) regional D with Holm p and simultaneous interval
    reg = rr("b4_regional_holm.csv")
    w = reg[reg.dataset == "w5e5"].set_index("region").reindex(REGIONS)
    ax = fig.add_axes(place(1.4, above=0.5, below=0.55))
    for i, r in enumerate(REGIONS[::-1]):
        row = w.loc[r]
        ax.plot([row.sim_lo_bonferroni, row.sim_hi_bonferroni], [i, i], color=OBS, lw=1.6, solid_capstyle="butt")
        sig = row.p_holm_arbitrary < 0.05
        ax.plot(row.D, i, "o", ms=6, mfc=OBS if sig else "white", mec=OBS, mew=1.0, zorder=4)
        ax.text(1.02, i, f"{row.p_holm_arbitrary:.3f}", va="center", ha="left", transform=ax.get_yaxis_transform())
        for k, g in enumerate(GCMS):
            q = reg[(reg.dataset == g) & (reg.region == r)]
            if len(q):
                ax.plot(q.D.iloc[0], i + jitter(k, w=0.5), ls="", marker=GCM_MARK[g], mfc=GCM_COL[g], mec="k",
                        mew=0.3, ms=4, zorder=2)
    ax.axvline(1, color="0.5", lw=0.7, ls=":")
    ax.set_yticks(range(5))
    ax.set_yticklabels(REGIONS[::-1])
    ax.set_ylim(-0.6, 4.6)
    ax.set_xlim(0, 12)
    ax.set_xlabel("Regional D, hydro SPI x thermal SPI (W5E5 and GCM baselines)")
    letterf(fig, ax, "c", 0.45, FH)
    ax.text(1.02, 1.0, "Holm p", transform=ax.transAxes, va="bottom")
    ax.text(-0.69, 1.02, "line: simultaneous 95% interval (Bonferroni, 5 regions); filled: Holm p < 0.05 for D > 1;\n"
            "open: Holm p >= 0.05; small markers: each GCM, baseline", transform=ax.transAxes, va="bottom", ha="left")
    # (d) time series H, T, joint
    s = rt("e1_hedge_series.csv")
    s = s[s.model == "w5e5"]
    h = s[(s.series == "H") & (s.channel == "spi")].sort_values("month")
    t = s[(s.series == "T") & (s.channel == "spi") & (s.fleet == "operating")].sort_values("month")
    assert (h.month.values == t.month.values).all()
    x = pd.to_datetime(h.month).values
    hv, tv = h.value.values, t.value.values
    eh, et = hv > np.quantile(hv, 0.9), tv > np.quantile(tv, 0.9)
    o = obs.loc[("spi", "spi")]
    assert eh.sum() == round(o.P_H * len(h)) and et.sum() == round(o.P_T * len(t)), (eh.sum(), et.sum())
    assert (eh & et).sum() == round(o.P_HT * len(h)), (eh & et).sum()
    ax = fig.add_axes(place(0.8, above=0.45, below=0.6))
    ax2 = ax.twinx()
    ax.plot(x, hv, color="#2166ac", lw=0.9)
    ax2.plot(x, tv, color="#b2182b", lw=0.9)
    ax.axhline(np.quantile(hv, 0.9), color="#2166ac", ls="--", lw=0.6)
    ax2.axhline(np.quantile(tv, 0.9), color="#b2182b", ls="--", lw=0.6)
    for xi, e in zip(x, eh & et):
        if e:
            ax.axvspan(xi, xi + np.timedelta64(31, "D"), color="0.4", alpha=0.45, lw=0)
    ax.set_xlim(x[0], x[-1] + np.timedelta64(31, "D"))
    ax.set_ylabel("H (hydro)", color="#2166ac")
    ax2.set_ylabel("T (thermal)", color="#b2182b")
    ax.set_xlabel("Month (W5E5, 1986-2014)")
    ax.text(-0.69, 1.04, "lines: share of capacity in drought (SPI-12); dashed: own P90; grey bands: joint months\n"
            f"{int(eh.sum())} H months, {int(et.sum())} T months, {int((eh & et).sum())} joint ({eh.sum() * et.sum() / len(x):.1f} expected if independent)",
            transform=ax.transAxes, va="bottom", ha="left")
    letterf(fig, ax, "d", 0.45, FH)
    # (e) counterfactual distribution
    dr = rr("a1_a2_draws.csv")
    rel = rr("a1_a2_relocation.csv")
    rel = rel[rel.metric == "D"].set_index("variant")
    ax = fig.add_axes(place(1.1, above=0.05, below=0.8))
    bins = np.arange(0, 9.01, 0.25)
    for v, col, lab in (("global", "#4575b4", "A1 global: each plant redrawn in any eligible inland cell"),
                        ("stratified", "#fdae61", "A2 stratified: each plant redrawn within its macro-region")):
        d = dr[dr.variant == v].D.dropna()
        ax.hist(d, bins=bins, histtype="stepfilled", alpha=0.45, color=col, ec=col, lw=1.0,
                label=f"{lab} (n = {len(d):,} draws)")
    ax.axvline(rel.loc["global", "observed"], color=OBS, lw=1.6)
    ax.text(rel.loc["global", "observed"] + 0.1, 0.97,
            f"observed D = {rel.loc['global', 'observed']:.2f}\npercentile {rel.loc['global', 'observed_percentile']:.1f} (A1), "
            f"{rel.loc['stratified', 'observed_percentile']:.1f} (A2)", transform=ax.get_xaxis_transform(), va="top")
    ax.set_xlabel("D of the relocated thermal fleet (counterfactual draws)")
    ax.set_ylabel("Draws")
    ax.set_xlim(0, 9)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.1, -0.33), frameon=False, borderpad=0.1, labelspacing=0.2)
    letterf(fig, ax, "e", 0.07, FH)
    save(fig, "fig1_hedge")


# --------------------------------------------------------------------------------------------------------------- Fig 2
def _bars(ax, groups, scen, get, colors, width=0.8):
    """Grouped bars (median) with min-max whiskers: groups = [(label, key)], scen = x categories."""
    n = len(groups)
    for gi, (lab, key) in enumerate(groups):
        for si, sc in enumerate(scen):
            m, lo, hi = get(key, sc)
            x = si + (gi - (n - 1) / 2) * width / n
            ax.bar(x, m, width=width / n * 0.92, color=colors[gi], ec="k", lw=0.4, zorder=2)
            ax.plot([x, x], [lo, hi], color="k", lw=1.0, zorder=3)
            ax.plot([x - 0.03, x + 0.03], [lo, lo], color="k", lw=1.0, zorder=3)
            ax.plot([x - 0.03, x + 0.03], [hi, hi], color="k", lw=1.0, zorder=3)


def build_fig2():
    x10 = rt("x10_gw_trigger.csv")
    x10 = x10[x10.metric == "mean_gw"].set_index(["variant", "scenario"])
    scen = ["baseline"] + SSPS
    fleet = x10.groupby("variant").fleet_gw.first()
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.9), gridspec_kw={"wspace": 0.28, "left": 0.07, "right": 0.995, "top": 0.77,
                                                                    "bottom": 0.17})
    cols = ["#4d4d4d", "#fdae61", "#abd9e9"]
    ax = axs[0]
    groups = [(f"V{k[1]}", f"V{k[1]}") for k in ["V0", "V1", "V2"]]
    _bars(ax, groups, scen, lambda v, sc: tuple(x10.loc[(v, sc), ["median_over_gcms", "gcm_min", "gcm_max"]]), cols)
    ax.set_xticks(range(4))
    ax.set_xticklabels([SSP_LABEL[c] for c in scen])
    ax.set_ylabel("Installed capacity exposed (GW)")
    names = {"V0": "V0 default classification", "V1": "V1 steam bioenergy out", "V2": "V2 combined cycle at 1/3"}
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, ec="k", lw=0.4, label=f"{names[v]} (fleet {fleet[v]:.1f} GW)")
                       for c, v in zip(cols, ["V0", "V1", "V2"])], loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False,
              borderpad=0.1, labelspacing=0.25)
    letter(ax, "a", dx=-0.17, dy=1.0) if False else ax.text(-0.17, 1.0, "a", transform=ax.transAxes, fontsize=FS + 2,
                                                            fontweight="bold", va="top")
    ax = axs[1]
    c = rr("c_trigger_grid.csv")
    c = c[(c["quantile"] == 0.1) & (c.coast_km == 25) & (c.metric == "mean_gw")].set_index(["variant", "scenario"])
    gf = c.groupby("variant").fleet_gw.first()
    groups = [("0", 0), ("1", 1), ("2", 2)]
    _bars(ax, groups, scen, lambda v, sc: tuple(c.loc[(v, sc), ["median_over_gcms", "gcm_min", "gcm_max"]]), cols)
    ax.set_xticks(range(4))
    ax.set_xticklabels([SSP_LABEL[x] for x in scen])
    ax.set_ylabel("Installed capacity exposed (GW)")
    nm = {0: "original forcing (4 water models)", 1: "consistent forcing (3 water models)",
          2: "original forcing, same 3 models"}
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=cc, ec="k", lw=0.4, label=nm[v])
                       for cc, v in zip(cols, [0, 1, 2])], loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False,
              borderpad=0.1, labelspacing=0.25)
    ax.text(-0.17, 1.0, "b", transform=ax.transAxes, fontsize=FS + 2, fontweight="bold", va="top")
    fig.text(0.07, 0.012, "Bars: median over the 5 GCMs; whiskers: minimum-maximum across the 5 GCMs (a range, not a confidence interval).\n"
             f"Low-flow trigger P10, coastal exit 25 km; fleet {gf[0]:.1f} GW in (b) for all three forcings.", fontsize=FS, ha="left",
             va="bottom")
    save(fig, "fig2_trigger_variants")


# --------------------------------------------------------------------------------------------------------------- Fig 3
def _article_common():
    sys.path.insert(0, str(Path(__file__).resolve().parent / "article"))
    import _common as ac
    return ac


def build_fig3():
    ac = _article_common()
    adm1, adm0, sam0 = ac.load_geo()
    pl = ac.brazil_plants()[["plant_uid", "lat", "lon"]].drop_duplicates("plant_uid") if "lat" in ac.brazil_plants().columns else None
    x = rt("x13_plant_class.csv")
    x = x[x.ssp == "ssp585"].copy()
    x = x.merge(pl, on="plant_uid", how="left")
    assert x.lat.notna().all(), int(x.lat.isna().sum())
    x["gw"] = x.gw_hydro.fillna(0) + x.gw_thermal_primary.fillna(0)
    x = x[(x.kind != "thermal") | (x.gw > 0)].copy()  # thermal: the trigger fleet (> 25 km from the coast), as in X7/X13
    assert abs(x[x.kind == "thermal"].gw.sum() - 24.0891) < 0.001 and (x.kind == "thermal").sum() == 549
    x["agree"] = np.maximum(x.n_members_positive, x.n_members_negative) / x.n_valid_members
    x["cls4"] = np.where(x.more_variable, "more variable", x["class"])
    order = ["drier", "wetter", "uncertain", "more variable"]
    ccol = {"drier": "#b2182b", "wetter": "#2166ac", "uncertain": "#bdbdbd", "more variable": "#984ea3"}
    kinds = [("hydro_operating", "Hydro, operating", "o"), ("hydro_planned", "Hydro, planned", "s"),
             ("thermal", "Thermal, water-dependent, operating,\n> 25 km from the coast", "^")]
    fig, axs = plt.subplots(2, 2, figsize=(W2, 8.6), gridspec_kw={"hspace": 0.12, "wspace": 0.05, "left": 0.01,
                                                                    "right": 0.99, "top": 0.97, "bottom": 0.03})
    ax = axs.ravel()
    for a in ax[:3]:
        adm1.boundary.plot(ax=a, color="0.82", lw=0.3)
        adm0.boundary.plot(ax=a, color="0.3", lw=0.5)
        a.set_xlim(-74, -34)
        a.set_ylim(-34, 6)
        a.set_axis_off()
        a.set_aspect("equal")
    vmax = float(np.nanpercentile(np.abs(x.change_median_pct), 95))
    def msz(gw):
        return 6 + 120 * np.sqrt(gw / x.gw.max())
    pan = [(0, "change_median_pct", "RdBu", (-vmax, vmax), "Median change in the runoff-based index (%), 20 members"),
           (1, "agree", "viridis", (0.5, 1.0), "Agreement: share of members with the sign of the median")]
    for k, col, cmap, lim, ttl in pan:
        a = ax[k]
        for kind, lab, mk in kinds:
            d = x[x.kind == kind]
            sc = a.scatter(d.lon, d.lat, c=d[col], cmap=cmap, vmin=lim[0], vmax=lim[1], s=msz(d.gw), marker=mk, ec="k",
                           lw=0.25, alpha=0.9, zorder=3)
        cb = fig.colorbar(sc, ax=a, orientation="horizontal", fraction=0.04, pad=0.01, aspect=30, shrink=0.85)
        cb.set_label(ttl)
        a.text(0.02, 0.98, "abc"[k], transform=a.transAxes, fontsize=FS + 2, fontweight="bold", va="top")
    a = ax[2]
    for kind, lab, mk in kinds:
        for cl in order:
            d = x[(x.kind == kind) & (x.cls4 == cl)]
            a.scatter(d.lon, d.lat, c=ccol[cl], s=msz(d.gw), marker=mk, ec="k", lw=0.25, alpha=0.9, zorder=3)
    a.text(0.02, 0.98, "c", transform=a.transAxes, fontsize=FS + 2, fontweight="bold", va="top")
    # legend panel
    a = ax[3]
    a.set_axis_off()
    hs = []
    for cl in order:
        d = x[x.cls4 == cl]
        hs.append(Line2D([], [], ls="", marker="o", mfc=ccol[cl], mec="k", ms=7,
                         label=f"{cl}: N = {len(d)} plants, {d.gw.sum():.1f} GW"))
    l1 = a.legend(handles=hs, loc="upper left", title="Class (panel c), populations pooled", frameon=False,
                  alignment="left", bbox_to_anchor=(0.0, 0.98), labelspacing=0.5)
    a.add_artist(l1)
    hs = [Line2D([], [], ls="", marker=mk, mfc="0.7", mec="k", ms=7,
                 label=f"{lab}:\nN = {int((x.kind == kind).sum())} plants, {x[x.kind == kind].gw.sum():.2f} GW")
          for kind, lab, mk in kinds]
    l2 = a.legend(handles=hs, loc="upper left", title="Population (marker shape; area ~ capacity)",
                  frameon=False, alignment="left", bbox_to_anchor=(0.0, 0.66), labelspacing=0.6)
    a.add_artist(l2)
    a.text(0.0, 0.17, "Magnitude (a) and agreement (b) are shown\nseparately. Classes (c): drier / wetter /\nuncertain, plus the 'more variable' flag.\nSSP5-8.5, 2041-2070; hydro with Itaipu\nBrazilian share.",
           transform=a.transAxes, va="top", ha="left")
    save(fig, "fig3_runoff_change_magnitude_agreement")


# --------------------------------------------------------------------------------------------------------------- Fig 4
def build_fig4():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import w4c_spi_vs_spei as w4

    from craei.exposure.heat_levels import with_itaipu_versions
    from craei.hazards import drought_levels as dl
    proc = Path(P["processed_dir"])
    units = pd.read_parquet(proc / "plant_units.parquet")
    units = units[(units["country"] == w4.COUNTRY) & units["tech_class"].isin(["hydro", "thermal_water_dependent"])
                  ].reset_index(drop=True)
    units["uid"] = units.index
    plants = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "plant_name", "country", "capacity_mw"])
    uv = with_itaipu_versions(units, dl.find_plant(plants, w4.COUNTRY, "itaipu", 14000.0))
    valid = set(pd.read_parquet(proc / "plant_hazards.parquet", columns=["plant_uid", "bucket"])
                .loc[lambda t: t["bucket"] == "thermal_water_dependent", "plant_uid"])
    parts = []
    for group, spec in w4.GROUPS.items():
        sub = uv[uv["tech_class"] == spec["tech_class"]]
        if group == "thermal_water_dependent":
            sub = sub[sub["plant_uid"].isin(valid)]
        for hz, hname in w4.HAZARDS.items():
            fd = w4.load_fd(proc, sub["plant_uid"], hname, spec["buckets"])
            parts.append(w4.gw_share_rd_ge(dl.unit_drought_frame(sub, fd)).assign(group=group, hazard=hz))
    obs = pd.concat(parts, ignore_index=True)
    tb = rt("w4c_spi_vs_spei.csv")
    tb = tb[(tb.fleet == "operating") & (tb.null_type == "block_bootstrap_12")]
    rows = [("Hydro, SPEI-12", "hydro", "spei", "b"), ("Hydro, SPI-12", "hydro", "spi", "b"),
            ("Thermal, SPEI-12", "thermal_water_dependent", "spei", "na"),
            ("Thermal, SPI-12", "thermal_water_dependent", "spi", "na")]
    fig, ax = plt.subplots(figsize=(W2, 5.2), gridspec_kw={"left": 0.30, "right": 0.985, "top": 0.92, "bottom": 0.27})
    yt, yl = [], []
    for ri, (lab, grp, hz, ip) in enumerate(rows):
        for si, sc in enumerate(SSPS):
            y = -(ri * 4 + si)
            t = tb[(tb.group == grp) & (tb.hazard == hz) & (tb.itaipu == ip) & (tb.scenario == sc)].iloc[0]
            o = obs[(obs.group == grp) & (obs.hazard == hz) & (obs.itaipu == ip) & (obs.fleet == "operating")
                    & (obs.scenario == sc)].set_index("model")
            ex = (o.loc[GCMS, "pct_gw_rd_ge2"] - t.null_pct_rd_ge2)
            assert abs(ex.median() - t.excess_pp_median) < 1e-6, (lab, sc, ex.median(), t.excess_pp_median)
            ax.plot([ex.min(), ex.max()], [y, y], color=SSP_COL[sc], lw=1.4, zorder=2)
            ax.plot([ex.median()] * 2, [y - 0.3, y + 0.3], color="k", lw=2.0, zorder=3)
            for k, g in enumerate(GCMS):
                ax.plot(ex[g], y + jitter(k, w=0.5), ls="", marker=GCM_MARK[g], mfc=GCM_COL[g], mec="k", mew=0.3, ms=5,
                        zorder=4)
            yt.append(y)
            yl.append(f"{lab}, {SSP_LABEL[sc]}")
    ax.axvline(0, color="0.4", lw=0.7, ls=":")
    ax.set_yticks(yt)
    ax.set_yticklabels(yl)
    ax.set_xlabel("Excess of exposed capacity over the stationary null (percentage points)")
    ex_h = [Line2D([], [], color="k", lw=2, label="median of the 5 GCMs"),
            Line2D([], [], color="0.4", lw=1.4, label="line: minimum-maximum across the 5 GCMs (range)")]
    ax.legend(handles=ex_h + [Line2D([], [], ls="", marker=GCM_MARK[g], mfc=GCM_COL[g], mec="k", mew=0.3, ms=5,
                                     label=GCM_LABEL[g]) for g in GCMS],
              loc="upper center", bbox_to_anchor=(0.35, -0.1), ncol=2, frameon=False, borderpad=0.1, labelspacing=0.25)
    ax.set_title("Operating fleet; null: 12-month block bootstrap; thermal = water-dependent;\nItaipu Brazilian share", loc="left", fontsize=FS)
    save(fig, "fig4_excess_over_null_by_gcm")


# --------------------------------------------------------------------------------------------------------------- Fig 5
def build_fig5():
    ac = _article_common()
    adm1, adm0, sam0 = ac.load_geo()
    post = ac.country_cfg()["geometry"]["postal_column"]
    w = rt("w3h_state_coexposure.csv")
    w = w[(w.null == "block12") & (w.co_class == "co_extreme") & (w.scenario == "ssp585")]
    spec = [("hydro", "b", "Hydropower"), ("thermal_water_dependent", "na", "Thermal")]
    fl = [("operating", "Operating"), ("planned_all", "Planned")]
    fig, axs = plt.subplots(2, 2, figsize=(W2, 7.6), gridspec_kw={"hspace": 0.2, "wspace": 0.03, "left": 0.01, "right": 0.99,
                                                                    "top": 0.93, "bottom": 0.11})
    cmap = plt.get_cmap("YlOrRd")
    for ri, (fk, fl_lab) in enumerate(fl):
        for ci, (grp, ip, glab) in enumerate(spec):
            a = axs[ri, ci]
            d = w[(w.group == grp) & (w.itaipu == ip) & (w.fleet == fk)].set_index("state_postal")
            g = adm1.copy()
            g["pct"] = g[post].map(d.pct_median)
            g["gw"] = g[post].map(d.gw_total).fillna(0)
            g["n"] = g[post].map(d.n_plants).fillna(0)
            g[g.gw <= 0].plot(ax=a, color="white", hatch="////", ec="0.6", lw=0.3)
            g[g.gw > 0].plot(ax=a, column="pct", cmap=cmap, vmin=0, vmax=100, ec="0.4", lw=0.3)
            adm0.boundary.plot(ax=a, color="0.2", lw=0.5)
            a.set_xlim(-74, -34)
            a.set_ylim(-34, 6)
            a.set_aspect("equal")
            a.set_axis_off()
            a.set_title(f"{glab}, {fl_lab.lower()}\nN = {int(d.n_plants.sum())} plants, {d.gw_total.sum():.1f} GW", fontsize=FS)
            a.text(0.0, 1.0, "abcd"[ri * 2 + ci], transform=a.transAxes, fontsize=FS + 2, fontweight="bold", va="top")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=axs, orientation="horizontal", fraction=0.025, pad=0.02, aspect=40, shrink=0.9)
    cb.set_label("Share of the state's capacity under extreme heat and extreme drought\nin the same GCM (median of 5 GCMs, %)")
    fig.text(0.01, 0.005, "SSP5-8.5, 2041-2070; null: 12-month block; hatched: no capacity of this fleet in the state.\n"
             "Water-dependent thermal; planned = all stages; operating and planned are never pooled.", fontsize=FS, ha="left", va="bottom")
    save(fig, "fig5_state_coexposure_operating_planned")


# --------------------------------------------------------------------------------------------------------------- SI
def build_si_flowchart():
    fig, ax = plt.subplots(figsize=(W2, 8.4), gridspec_kw={"left": 0.01, "right": 0.99, "top": 0.99, "bottom": 0.01})
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, txt, fc="#f2f2f2"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=fc, ec="k", lw=0.7))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=FS, linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.8))

    box(25, 90, 50, 8, "GEM inventory, Brazil, all technologies and stages\n6,927 plants, 7,809 units, 367.43 GW", "#dddddd")
    box(2, 70, 28, 11, "Hydro, operating\n196 plants = 196 units\n103.45 GW (Itaipu Brazilian share)", "#c6dbef")
    box(36, 70, 28, 11, "Thermal, operating, all classes\n665 plants, 774 units\n47.89 GW", "#fcbba1")
    box(70, 66, 28, 15, "Planned (never pooled\nwith operating)\nhydro: 28 plants, 7.62 GW\nthermal: 85 plants, 107 units,\n47.99 GW", "#e5e5e5")
    for xx in (16, 50, 84):
        arrow(50, 90, xx, 81.5)
    box(30, 51, 34, 12, "Water-dependent, plant level\n617 plants, 686 units, 38.97 GW\n(T, drought exposure, co-location)", "#fdd0a2")
    box(70, 51, 28, 12, "Air-cooled, operating\n49 plants, 85 units\n8.26 GW", "#d9d9d9")
    arrow(50, 70, 47, 63.5)
    arrow(56, 70, 82, 63.5)
    box(2, 51, 26, 12, "Hydro in the drought analysis\nH, runoff classes: 196 plants\nclasses: + 28 planned", "#c6dbef")
    arrow(16, 70, 15, 63.5)
    box(2, 28, 40, 14, "Unit-level water-dependent base (X2, X7, X10)\n620 plants, 689 units, 39.635 GW\n(3 plants, 0.668 GW differ from plant level)", "#fdd0a2")
    arrow(46, 51, 30, 42.5)
    box(50, 28, 48, 14, "Trigger fleet V0: more than 25 km from the coast\n549 plants, 600 units, 24.089 GW\n(excluded by the coastal rule: 71 plants, 15.546 GW)", "#fdae6b")
    arrow(42, 35, 50, 35)
    box(2, 8, 30, 14, "V1: steam bioenergy out\n23 plants, 26 units, 7.99 GW", "#fee6ce")
    box(36, 8, 30, 14, "V2: combined cycle at 1/3\n549 plants, 600 units\n19.79 GW weighted", "#fee6ce")
    box(70, 8, 28, 14, "Separate population: evaluated\nfor R_D >= 2 (SPEI-HS), operating\n+ planned: 922 plants, 1,021 units,\n195.50 GW", "#e5e5e5")
    arrow(60, 28, 17, 22.5)
    arrow(62, 28, 50, 22.5)
    ax.text(50, 0.4, "Capacities with the Brazilian share of Itaipu (7,000 MW).\nSources: plants.parquet, plant_units.parquet, x7_coast.csv, "
            "x10_fleets.csv.", ha="center", va="bottom", fontsize=FS)
    save(fig, "si_flowchart_plant_selection")


def build_si_a4():
    c = rr("a4_correlogram.csv")
    c = c[c.band != "all"].reset_index(drop=True)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 3.4), gridspec_kw={"wspace": 0.3, "left": 0.08, "right": 0.99, "bottom": 0.28,
                                                                    "top": 0.93})
    x = np.arange(len(c))
    ax = axs[0]
    ax.fill_between(x, c.r_q10, c.r_q90, color="0.85", label="10th-90th percentile of pair correlations")
    ax.plot(x, c.r_mean, "o-", color="k", label="mean r of hydro-catchment x thermal-cell pairs")
    ax.set_ylabel("Pearson r, SPI-12 (W5E5 1986-2014)")
    ax.set_ylim(-0.4, 1.3)
    ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(x)
    ax.set_xticklabels(c.band, rotation=35, ha="right")
    ax.set_xlabel("Distance, catchment centroid to thermal cell (km)")
    ax.legend(loc="upper right", frameon=False, borderpad=0.1)
    ax.text(0.0, 1.0, "a", transform=ax.transAxes, fontsize=FS + 2, fontweight="bold", va="bottom")
    ax = axs[1]
    ax.errorbar(x, c.lift, yerr=[c.lift - c.lift_lo, c.lift_hi - c.lift], fmt="o", color="k", capsize=2,
                label="lift of drought-month co-occurrence\n(95% moving-block bootstrap percentile interval)")
    ax.axhline(1, color="0.5", ls=":", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(c.band, rotation=35, ha="right")
    ax.set_xlabel("Distance, catchment centroid to thermal cell (km)")
    ax.set_ylabel("Co-occurrence lift")
    ax.set_ylim(0, 16)
    ax.legend(loc="upper right", frameon=False, borderpad=0.1)
    ax.text(0.0, 1.0, "b", transform=ax.transAxes, fontsize=FS + 2, fontweight="bold", va="bottom")
    save(fig, "si_a4_correlogram")


def build_si_a3():
    a = rr("a3_adaptation.csv")
    g = rr("a3_adaptation_by_gcm.csv")
    a = a[a.channel == "drought"]
    g = g[g.channel == "drought"]
    cfgs = [c for c in ["base", "dry_cooling_se", "relocate_nearest_500", "relocate_nearest_1000", "relocate_nearest_2000",
                        "relocate_random_se_500", "relocate_random_se_1000", "relocate_random_se_2000"] if c in set(a.config)]
    nm = {"base": "Base", "dry_cooling_se": "Dry cooling, SE/CO", "relocate_nearest_500": "Nearest cell, 500 MW",
          "relocate_nearest_1000": "Nearest cell, 1,000 MW", "relocate_nearest_2000": "Nearest cell, 2,000 MW",
          "relocate_random_se_500": "Random SE, 500 MW", "relocate_random_se_1000": "Random SE, 1,000 MW",
          "relocate_random_se_2000": "Random SE, 2,000 MW"}
    fig, axs = plt.subplots(1, 2, figsize=(W2, 4.4), sharey=True, gridspec_kw={"wspace": 0.06, "left": 0.24, "right": 0.99,
                                                                                 "bottom": 0.33, "top": 0.97})
    for ax, (col, ttl) in zip(axs, [("dP_HT_A", "Change in P(HT) (pp)"),
                                    ("exposed_pct_fleet_fut", "Exposed capacity, future (% of fleet)")]):
        for ci, c in enumerate(cfgs[::-1]):
            for si, sc in enumerate(SSPS):
                y = ci + (si - 1) * 0.25
                r = a[(a.config == c) & (a.scenario == sc)]
                if r.empty:
                    continue
                m = g[(g.config == c) & (g.scenario == sc)]
                f = 100 if col == "dP_HT_A" else 1
                ax.bar(r[col].iloc[0] * f, 0.2, bottom=y - 0.1, width=0, color="none") if False else None
                ax.plot(r[col].iloc[0] * f, y, "|", color=SSP_COL[sc], ms=9, mew=2.0, zorder=3)
                for k, gm in enumerate(GCMS):
                    q = m[m.model == gm]
                    if len(q):
                        ax.plot(q[col].iloc[0] * f, y, ls="", marker=GCM_MARK[gm], mfc=GCM_COL[gm], mec="k", mew=0.25, ms=3.6,
                                alpha=0.9, zorder=2)
        ax.set_yticks(range(len(cfgs)))
        ax.set_yticklabels([nm[c] for c in cfgs[::-1]])
        ax.set_xlabel(ttl)
        if col == "dP_HT_A":
            ax.axvline(0, color="0.5", lw=0.7, ls=":")
    h = [Line2D([], [], color=SSP_COL[s], marker="|", ms=9, mew=2, ls="", label=SSP_LABEL[s] + " (median)") for s in SSPS]
    h += [Line2D([], [], ls="", marker=GCM_MARK[g_], mfc=GCM_COL[g_], mec="k", mew=0.3, ms=4.5, label=GCM_LABEL[g_]) for g_ in GCMS]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.62, -0.01), columnspacing=0.8,
               labelspacing=0.25, handletextpad=0.3)
    save(fig, "si_a3_adaptation")


def build_si_e2():
    m = rr("e1_ons_monthly.csv")
    m["month"] = pd.to_datetime(m["month"])
    th = m.groupby("month").thermal_mwmed.sum()
    ear = m[m.id_subsistema == "SE"].set_index("month").ear_end_pct
    ep = rr("e2_episodes.csv")
    ev = ep[(ep.group == "SIN") & ((ep.months_H_and_thermal_level > 0) | (ep.months_H_and_ear_low > 0))]
    fig, axs = plt.subplots(2, 1, figsize=(W2, 5.2), sharex=True, gridspec_kw={"hspace": 0.1, "left": 0.1, "right": 0.99,
                                                                                 "top": 0.88, "bottom": 0.1})
    axs[0].plot(th.index, th.values / 1000, color="#b2182b", lw=1.0)
    axs[0].set_ylabel("Thermal generation,\nSIN (GWmed)")
    axs[1].plot(ear.index, ear.values, color="#2166ac", lw=1.0)
    axs[1].set_ylabel("Stored energy, SE/CO\n(% of maximum, month end)")
    for a in axs:
        for yr in ev.year.unique():
            a.axvspan(pd.Timestamp(int(yr), 1, 1), pd.Timestamp(int(yr), 12, 31), color="0.8", alpha=0.6, lw=0)
    axs[1].set_xlabel("Month (ONS)")
    axs[0].text(0.0, 1.04, "grey: years with joint months of hydro drought (H, SPI-12 event) and high thermal level or low stored\n"
                "energy (SIN group, e2_episodes.csv); lines are the ONS monthly series", transform=axs[0].transAxes, fontsize=FS,
                va="bottom")
    save(fig, "si_e2_ons_series")


# --------------------------------------------------------------------------------------------------------------- main
FIGS = {"fig1": build_fig1, "fig2": build_fig2, "fig3": build_fig3, "fig4": build_fig4, "fig5": build_fig5,
        "si_flow": build_si_flowchart, "si_a4": build_si_a4, "si_a3": build_si_a3, "si_e2": build_si_e2}


if __name__ == "__main__":
    todo = sys.argv[1:] or list(FIGS)
    for k in todo:
        FIGS[k]()
