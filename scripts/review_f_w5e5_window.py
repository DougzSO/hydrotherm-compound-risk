"""Review block F (command 76, D235): observed D of the E1 hedge on the headline window and on the 1985-2014 sensitivity window.

After the W5E5 SPI-12 and SPEI-12 accumulation was made continuous over the calendar (`spei.accumulate_calendar`), Jan-Nov/1985 are
defined, so the observed window can be 1985-2014 (360 months). The headline stays on 1986-2014 (348 months, the window common to the
W5E5 x GCM comparison of B6). Same definitions as `e1_hedge.observed_rows` (variant B, own P90, block 12, 5,000 draws, circular-shift p).
Gate: the 1986-2014 rows equal `e1_hedge_observed.csv` (D, P(HT), P(T|H), block-12 intervals, circular-shift p; same seeds as the E1 observed stream).
Writes f1_w5e5_window.csv to outputs_review_dir.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_hedge as eh  # noqa: E402
import e1_populations as pops  # noqa: E402

from craei.config import load_params, load_paths  # noqa: E402
from craei.exposure import hedge  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402


def rows_for(obs, cfg, label, seed0):
    out = []
    for i, (hc, tc) in enumerate(eh.PAIRS):
        for j, fleet in enumerate(eh.FLEETS):
            hp, tp = obs["H"][hc], obs["T"][fleet][tc]
            est, h, u, qh, qt = eh.estimate_rows(hp, tp, None, None, "B", None)
            k = seed0 + 4 * (i * len(eh.FLEETS) + j)  # the E1 observed stream: circular, then blocks 12, 24, 36
            row = {"window": label, "n_months": len(hp), "h_channel": hc, "t_channel": tc, "fleet": fleet,
                   **{m: float(est[m]) for m in hedge.METRICS}, "joint_months": int(round(float(est["P_HT"]) * len(hp)))}
            row["p_circ_D_gt_1"] = hedge.circular_shift_pvalue(h, u, cfg["n_sim"], np.random.default_rng([*eh.SEED_ROOT, k]))
            bt = hedge.bootstrap_period(hp, tp, "B", qh, qt, cfg["block"], cfg["n_sim"], np.random.default_rng([*eh.SEED_ROOT, k + 1]))
            for m in ("P_HT", "P_T_given_H", "D"):
                row[f"{m}_lo_b{cfg['block']}"], row[f"{m}_hi_b{cfg['block']}"] = hedge.percentile_ci(bt[m])
            out.append(row)
    return out


def main():
    paths = load_paths()
    proc, tab = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    prm = load_params()
    thr = float(prm["drought_spei_threshold"]["value"])
    cfg = prm["review_f_w5e5_window"]["value"]
    p = pops.load_populations(proc)
    end = pd.Timestamp(cfg["end"])
    rows = []
    for label, start in (("1986-2014", cfg["headline_start"]), ("1985-2014", cfg["sensitivity_start"])):
        eh.OBS_MONTHS = pd.date_range(start, end, freq="MS")
        obs = eh.build_observed(proc, p, thr)
        rows += rows_for(obs, cfg, label, cfg["seed_k0"])
    df = pd.DataFrame(rows)
    ref = pd.read_csv(tab / "e1_hedge_observed.csv")
    h = df[df["window"] == "1986-2014"].merge(ref, on=["h_channel", "t_channel", "fleet"], suffixes=("", "_ref"))
    assert len(h) == len(eh.PAIRS) * len(eh.FLEETS)
    for c in ("P_HT", "P_T_given_H", "D"):
        assert (h[c] - h[c + "_ref"]).abs().max() < 1e-12, c
    print("gate OK: the 1986-2014 point estimates equal e1_hedge_observed.csv")
    for c in ("P_HT_lo_b12", "P_HT_hi_b12", "P_T_given_H_lo_b12", "P_T_given_H_hi_b12", "D_lo_b12", "D_hi_b12", "p_circ_D_gt_1"):
        assert (h[c] - h[c + "_ref"]).abs().max() < 1e-12, c
    print("gate OK: the block-12 intervals and the circular-shift p of 1986-2014 equal e1_hedge_observed.csv")
    write_review_table(df, "f1_w5e5_window", paths)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df[(df["h_channel"] == "spi") & (df["t_channel"] == "spi")][["window", "n_months", "fleet", "P_H", "P_T", "P_HT", "joint_months", "P_T_given_H", "D", "D_lo_b12", "D_hi_b12", "p_circ_D_gt_1"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
