"""X1B gates, evaluated after x1_sri.py (consistent) and x1b_null.py (fixed before the run; D191, X_PROTOCOL).

G1  the default soc_variant reproduces the published X1 outputs: `x1_sri.py` run with its defaults into a scratch directory gives a
    sha256 equal to the published x1_sri_<water model>.parquet (4 files) and x1_sri_zero_counts.csv and x1_sri_fit.csv.
G2  the consistent variant reads only files of the set b1_hist2015soc with COMPLETE.json and a verified sha256 (the 15 historical qtot
    files of 3 water models and 5 GCMs) and, for the 3 SSPs, the 45 files of the tree whose sha256 equals the manifest_extension_b12.json
    one and whose soc is 2015soc: 3 water models x 5 GCMs x 4 periods = 60 files.
G3  the null of both variants uses the 5,000 draws of fleet_null_n_sim, the windows of D173 (enforced by `member_arrays`: 360 baseline months
    and 349 valid future months per site) and the protocol of x1null (the restricted members reproduce the published ones to 1e-9).
G5  the digest of docs/extension/X1B_PRERUN.txt equals the one recomputed from params.yaml and the file is older than every result table.
G3 (rerun from scratch in D:, 0 divergent files) and G4 (hashes, pytest, check_headlines) are in docs/baseline/REPRO_PROOF.md.
Writes tables/x1b_gates.csv; exits with status 1 if a gate fails.
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from craei.config import load_datasets, load_params, load_paths
from craei.hazards import x1b, x7

REPO = Path(__file__).resolve().parents[1]
ROWS = []


def gate(g, item, value, threshold, ok):
    ROWS.append({"gate": g, "item": item, "value": value, "threshold": threshold, "status": "PASS" if ok else "FAIL"})
    print(f"{g} {item}: {value} (threshold {threshold}) {'PASS' if ok else 'FAIL'}", flush=True)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    tab, x_dir, tmp, raw = Path(paths["outputs_tables_dir"]), Path(paths["x_dir"]), Path(paths["tmp_dir"]), Path(paths["raw_dir"])
    root = Path(paths["isimip_sets_dir"])
    models = list(params["x1b_models"]["value"])

    # G1: the default variant reproduces the published SRI-12 outputs
    scratch = tmp / "x1b_g1"
    shutil.rmtree(scratch, ignore_errors=True)
    (scratch / "x").mkdir(parents=True)
    (scratch / "t").mkdir()
    r = subprocess.run([sys.executable, "scripts/x1_sri.py", "--out-x", str(scratch / "x"), "--out-tables", str(scratch / "t")], cwd=REPO, capture_output=True, text=True)
    pairs = [(x_dir / f"x1_sri_{w}.parquet", scratch / "x" / f"x1_sri_{w}.parquet") for w in x1b.WATER_MODELS]
    pairs += [(tab / n, scratch / "t" / n) for n in ("x1_sri_zero_counts.csv", "x1_sri_fit.csv")]
    bad = 0 if r.returncode == 0 else len(pairs)
    if r.returncode == 0:
        bad = sum(sha(a) != sha(b) for a, b in pairs)
    gate("G1", "default soc_variant rerun against the published SRI-12 files (4 parquet, 2 tables): divergent", f"{bad} of {len(pairs)}", "0", bad == 0)
    shutil.rmtree(scratch, ignore_errors=True)

    # G2: files read by the consistent variant
    comp = json.loads((root / "_sets" / x7.SET_NAME / "COMPLETE.json").read_text(encoding="utf-8"))["files"]
    man = json.loads((raw / "manifest_extension_b12.json").read_text(encoding="utf-8"))
    n_hist = n_ssp = bad2 = 0
    for wm in models:
        for gcm in datasets["models"]:
            p = x1b.qtot_path(raw, root, wm, gcm, "historical", "consistent", models)
            bad2 += sha(p) != comp[p.relative_to(root).as_posix()]["sha256"]
            n_hist += 1
            for sc in datasets["scenarios"][1:]:
                p = x1b.qtot_path(raw, root, wm, gcm, sc, "consistent", models)
                e = man[f"water/{wm}/{gcm}/{sc}/qtot"]
                rec = {Path(f["file"]).name: f["sha256"] for f in e["files"]}
                bad2 += (sha(p) != rec.get(p.name)) or (e["soc"] != "2015soc")
                n_ssp += 1
    gate("G2", "consistent variant files: 15 historical (COMPLETE.json) + 45 SSP (manifest b12, soc 2015soc); sha256 divergent", f"{n_hist} + {n_ssp} files, {bad2} divergent", "60 files, 0",
         n_hist == 15 and n_ssp == 45 and bad2 == 0)

    # G3: draws, windows and the protocol
    sd = pd.read_csv(tab / "x1b_sanity.csv")
    n_sim = int(params["fleet_null_n_sim"]["value"])
    ex = pd.read_csv(tab / "x1b_excess.csv")
    gate("G3", "draws of the null of both variants and fleet_null_n_sim", f"{sorted(ex['n_sim'].unique())}", f"[{n_sim}]", sorted(ex["n_sim"].unique()) == [n_sim])
    gate("G3", "sanity rows of x1b_null.py (restricted members equal the published ones, 15 cells per fleet) not ok", int((~sd["ok"]).sum()), "0", bool(sd["ok"].all()))

    # G5
    txt = (REPO / "docs" / "extension" / "X1B_PRERUN.txt").read_text(encoding="utf-8")
    rec_d = re.search(r"\n([0-9a-f]{64})\n", txt).group(1)
    t_pre = (REPO / "docs" / "extension" / "X1B_PRERUN.txt").stat().st_mtime
    t_min = min((tab / n).stat().st_mtime for n in ("x1b_excess.csv", "x1b_by_model.csv", "x1b_contrast.csv"))
    gate("G5", "digest in X1B_PRERUN.txt equals params.yaml and predates the result tables", rec_d[:16], "equal and older", rec_d == x1b.prerun_digest(params) and t_pre < t_min)

    out = pd.DataFrame(ROWS)
    out.to_csv(tab / "x1b_gates.csv", index=False, lineterminator="\n")
    return 0 if (out["status"] == "PASS").all() else 1


if __name__ == "__main__":
    sys.exit(main())
