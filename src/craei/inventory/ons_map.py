"""Official plant-to-subsystem map for the hydro pool: GEM plants matched to the ONS capacity file (D184 A3, A4).

The ONS file `CAPACIDADE_GERACAO` lists generating units with their subsystem (id_subsistema N, NE, S, SE; PY is the
Paraguayan half of Itaipu). Units are summed per plant (`nom_usina`, `ceg`), keeping only units with no
deactivation date. A pool plant is matched, in order of decreasing confidence, by

1. `name_uf`: same normalised name (aliases included) and same state;
2. `name`: same normalised name, another state (GEM points sit on rivers that form state borders);
3. `fuzzy_uf_cap`: similar name (token similarity >= 0.80), same state, capacity ratio ONS/GEM inside [0.75, 1.33];
4. `token_uf_cap`: all significant tokens of the shorter name inside the longer one, same state, ratio inside [0.90, 1.11];
5. `name_cap`: similar name (>= 0.80) in another state, ratio inside [0.90, 1.11];
6. `uf_cap`: same state and capacity within 0.5% of the pool plant (pool capacity >= 100 MW), the only such ONS plant left
   (GEM and ONS name the same plant differently, e.g. Lajeado and Luis Eduardo Magalhaes);
7. `group_name`: two or more ONS plants whose names contain the pool name, same state, summed capacity ratio inside
   [0.90, 1.11] (e.g. Henry Borden external and underground).

A plant with no match falls on the macro-region (IBGE region -> ONS subsystem, as in E3) and its capacity is reported as
unmatched. Itaipu follows the author's verdict (D186, O66): the 60 Hz record of the ONS (7.000 GW, SE), method
`itaipu_ons_60hz_D186`, flagged for the sensitivity without Itaipu; the PY record is outside any subsystem. Each ONS plant serves one pool plant, except plants with an identical normalised
name (GEM phases).
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

import pandas as pd

STOP = {"DE", "DA", "DO", "DOS", "DAS", "E", "HYDROELECTRIC", "PLANT", "UHE", "PCH", "CGH", "USINA", "HIDROELETRICA", "HZ",
        "HIDRELETRICA", "HYDRO", "POWER", "STATION"}
REGION_TO_ONS = {"Sudeste": "SE", "Centro-Oeste": "SE", "Sul": "S", "Nordeste": "NE", "Norte": "N"}
TIERS = ("name_uf", "name", "fuzzy_uf_cap", "token_uf_cap", "name_cap", "uf_cap", "group_name")
CONFIDENCE = {"name_uf": "high", "name": "medium", "fuzzy_uf_cap": "medium", "token_uf_cap": "low", "name_cap": "low", "uf_cap": "low",
              "group_name": "low"}
FUZZY_MIN = 0.80
CAP_WIDE = (0.75, 1.33)
CAP_TIGHT = (0.90, 1.11)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))


def tokens(name: str) -> list[str]:
    s = re.sub(r"[^A-Z0-9 ]+", " ", strip_accents(name).upper())
    out = []
    for t in s.split():
        if t not in STOP:
            out.append(t)
    return out


def normalise(name: str) -> str:
    return " ".join(tokens(name))


def aliases(name: str) -> set[str]:
    """Normalised full name, name without parentheses, and each parenthetical on its own."""
    base = strip_accents(name)
    out = {normalise(base)}
    out.add(normalise(re.sub(r"\([^)]*\)", " ", base)))
    out.update(normalise(m) for m in re.findall(r"\(([^)]*)\)", base))
    return {a for a in out if a}


def _tok_eq(a: str, b: str) -> bool:
    return a == b or (min(len(a), len(b)) >= 3 and (a.startswith(b) or b.startswith(a)))


def name_similarity(a: str, b: str) -> float:
    """1.0 equal; 0.9 token containment (prefix abbreviations count); else SequenceMatcher on sorted tokens."""
    ta, tb = a.split(), b.split()
    if not ta or not tb:
        return 0.0
    if a == b:
        return 1.0
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if all(any(_tok_eq(s, t) for t in long_) for s in short) and sum(len(s) for s in short) >= 4:
        return 0.9
    return SequenceMatcher(None, " ".join(sorted(ta)), " ".join(sorted(tb))).ratio()


def best_similarity(alias_a: set[str], alias_b: set[str]) -> float:
    return max(name_similarity(x, y) for x in alias_a for y in alias_b)


def ons_plants(ons: pd.DataFrame) -> pd.DataFrame:
    """One row per ONS hydro plant: capacity of the units with no deactivation date, subsystem, state, aliases."""
    o = ons.copy()
    for c in o.columns:
        if o[c].dtype == object:
            o[c] = o[c].astype("string").str.strip()
    h = o[o["nom_tipousina"].str.upper().map(strip_accents).str.startswith("HIDRO") & o["dat_desativacao"].isna()]
    g = (h.groupby(["nom_usina", "ceg", "id_estado", "id_subsistema"], as_index=False)
         .agg(units=("cod_equipamento", "count"), mw=("val_potenciaefetiva", "sum")))
    g["aliases"] = g["nom_usina"].map(aliases)
    g["pid"] = range(len(g))
    return g


def _contains(short: str, long_: str) -> bool:
    ts, tl = short.split(), long_.split()
    return bool(ts) and all(any(_tok_eq(a, b) for b in tl) for a in ts)


def match(pool: pd.DataFrame, ons_pl: pd.DataFrame) -> pd.DataFrame:
    """One row per pool plant: tuple of ONS plant ids matched (empty if none), tier, similarity and capacity ratio.

    `pool` columns: plant_uid, plant_name, state_postal, capacity_mw.
    """
    pool = pool.reset_index(drop=True).copy()
    pool["aliases"] = pool["plant_name"].map(aliases)
    cands = []
    for i, p in pool.iterrows():
        for q in ons_pl.itertuples():
            sim = best_similarity(p["aliases"], q.aliases)
            ratio = q.mw / p["capacity_mw"] if p["capacity_mw"] else float("nan")
            same_uf = p["state_postal"] == q.id_estado
            tier = None
            if sim >= FUZZY_MIN:
                exact = any(a in q.aliases for a in p["aliases"])
                if exact and same_uf:
                    tier = "name_uf"
                elif exact:
                    tier = "name"
                elif same_uf and sim < 0.9 and CAP_WIDE[0] <= ratio <= CAP_WIDE[1]:
                    tier = "fuzzy_uf_cap"
                elif same_uf and sim >= 0.9 and CAP_TIGHT[0] <= ratio <= CAP_TIGHT[1]:
                    tier = "token_uf_cap"
                elif not same_uf and CAP_TIGHT[0] <= ratio <= CAP_TIGHT[1]:
                    tier = "name_cap"
            if tier is None and same_uf and p["capacity_mw"] >= 100 and abs(ratio - 1) <= 0.005:
                tier = "uf_cap"
            if tier:
                cands.append((TIERS.index(tier), -sim, abs(ratio - 1), i, q.pid, tier, sim, ratio))
    cands.sort()
    used_ons: dict[int, int] = {}
    assigned: dict[int, tuple] = {}
    for ti, _, _, i, pid, tier, sim, ratio in cands:
        if i in assigned:
            continue
        if tier == "uf_cap":  # only when the ONS plant is the sole candidate of this tier for the pool plant and vice versa
            same = [c for c in cands if c[5] == "uf_cap" and (c[3] == i or c[4] == pid)]
            if len(same) != 1:
                continue
        if pid in used_ons:
            # an ONS plant may serve a second pool plant only when the pool names are identical (GEM phases)
            j = used_ons[pid]
            if normalise(pool.loc[j, "plant_name"]) != normalise(pool.loc[i, "plant_name"]):
                continue
        assigned[i] = ((pid,), tier, sim, ratio)
        used_ons.setdefault(pid, i)
    for i, p in pool.iterrows():  # group_name: several ONS plants carrying the pool plant name
        if i in assigned:
            continue
        grp = [q for q in ons_pl.itertuples() if q.pid not in used_ons and q.id_estado == p["state_postal"]
               and any(_contains(a, n) for a in p["aliases"] for n in q.aliases)]
        if len(grp) >= 2:
            tot = sum(q.mw for q in grp)
            ratio = tot / p["capacity_mw"]
            if CAP_TIGHT[0] <= ratio <= CAP_TIGHT[1] and len({q.id_subsistema for q in grp}) == 1:
                assigned[i] = (tuple(q.pid for q in grp), "group_name", 0.9, ratio)
                used_ons.update({q.pid: i for q in grp})
    rows = []
    for i, p in pool.iterrows():
        pids, tier, sim, ratio = assigned.get(i, ((), None, float("nan"), float("nan")))
        rows.append({"plant_uid": p["plant_uid"], "ons_pids": pids, "tier": tier, "similarity": round(sim, 3), "cap_ratio": round(ratio, 4)})
    return pd.DataFrame(rows)


def build_map(pool: pd.DataFrame, ons_pl: pd.DataFrame, itaipu_name_token: str = "ITAIPU") -> pd.DataFrame:
    """Final table: one row per pool plant with the ONS plant(s), subsystem, method and confidence."""
    m = match(pool, ons_pl)
    by = ons_pl.set_index("pid")

    def agg(pids, col, sep=" + "):
        return sep.join(str(by.loc[k, col]) for k in pids) if pids else None

    m["ons_plant"] = m["ons_pids"].map(lambda k: agg(k, "nom_usina"))
    m["ons_ceg"] = m["ons_pids"].map(lambda k: agg(k, "ceg", "|"))
    m["ons_uf"] = m["ons_pids"].map(lambda k: str(by.loc[k[0], "id_estado"]) if k else None)
    m["ons_subsystem"] = m["ons_pids"].map(lambda k: str(by.loc[k[0], "id_subsistema"]) if k else None)
    m["ons_mw"] = m["ons_pids"].map(lambda k: float(sum(by.loc[x, "mw"] for x in k)) if k else float("nan"))
    t = pool.merge(m.drop(columns="ons_pids"), on="plant_uid")
    t["gw"] = t["capacity_mw"] / 1000.0
    t["macro_subsystem"] = t["macro_region"].map(REGION_TO_ONS)
    t["matched"] = t["ons_plant"].notna()
    t["id_subsistema"] = t["ons_subsystem"].where(t["matched"], t["macro_subsystem"])
    t["method"] = t["tier"].where(t["tier"].notna(), "macro_region_fallback")
    t["confidence"] = t["tier"].map(CONFIDENCE).fillna("fallback")
    # Itaipu (D186, O66): SE in the primary, from the 7.000 GW record of the ONS at 60 Hz (author verdict, tier 3); the PY record
    # (the Paraguayan half) belongs to no subsystem; the sensitivity without Itaipu is flagged in `sensitivity_exclude`.
    is_itaipu = t["plant_name"].map(normalise).str.contains(itaipu_name_token)
    t["sensitivity_exclude"] = is_itaipu
    t.loc[is_itaipu & t["matched"], "id_subsistema"] = t.loc[is_itaipu & t["matched"], "ons_subsystem"]
    t.loc[is_itaipu, "method"] = "itaipu_ons_60hz_D186"
    t.loc[is_itaipu, "confidence"] = "author_tier3"
    return t
