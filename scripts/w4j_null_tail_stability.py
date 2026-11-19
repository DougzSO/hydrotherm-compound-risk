"""Stability of the F_D null percentiles (p50/p90/p99) used by the drought level classes.

Repeats the block-12 null (SPEI <= -1.5) with independent seeds at 2,000 and 20,000
simulations and reports the spread of the future-F_D percentiles across repetitions, for the
catchment (hydro) and cell (water-dependent thermal) pools of w4_null.py / w4c_null_thermal.py.
F_D takes values on a 1/360 grid (0.278 pp), so percentiles are discrete. Output:
w4j_null_tail_stability.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_paths
from craei.hazards import drought_levels as dl
from craei.hazards import null_model as nm

sys.path.insert(0, str(Path(__file__).parent))
import w4_null as w4  # noqa: E402
import w4c_null_thermal as w4t  # noqa: E402

N_MONTHS, TH, PCTLS = 360, -1.5, (50, 90, 99)
DESIGN = ((2000, 100), (20000, 20))  # (n_sim, repetitions)


def main():
    paths = load_paths()
    proc, tab = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    hydro_pool, _, _ = w4.load_pool(proc)
    ids, _ = w4t.thermal_cell_ids(proc)
    thermal_pool, _ = w4t.load_pool(proc, ids, "SPEI_12")
    pools = {"catchment": hydro_pool, "cell": thermal_pool}

    rows = []
    for name, pool in pools.items():
        for n_sim, reps in DESIGN:
            vals = []
            for r in range(reps):
                rng = np.random.default_rng([23, 5, n_sim, r])
                b, f = nm.simulate_block_bootstrap(pool, n_sim, N_MONTHS, 12, rng)
                p = dl.null_fd_percentiles(b, f, TH, pctls=PCTLS).set_index("percentile")
                vals.append(p["fd_future_pct"])
            v = pd.DataFrame(vals)
            for q in PCTLS:
                rows.append({"pool": name, "n_pool": len(pool), "n_sim": n_sim, "reps": reps,
                             "percentile": q, "mean": v[q].mean(), "sd": v[q].std(),
                             "min": v[q].min(), "max": v[q].max()})
    out = pd.DataFrame(rows)
    out.to_csv(tab / "w4j_null_tail_stability.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
