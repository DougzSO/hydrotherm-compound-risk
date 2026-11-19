"""X6 post-verdict diagnostic (D188 W4): EXPLORATORY, POST HOC, no power of decision, not a phase.

In SE/CO, per water model: the ratio ENA / R (R the qtot summed over the union of the catchment cells, as in x6_emulator.py,
obsclim gswp3-w5e5) by year and by half of 2000-2019, and a test of whether the sign of the PBIAS inversion between the two
directions of the out-of-sample validation follows from the shift of that ratio between the halves. Reads the x6 tables and the
same inputs as the x6 phase; writes only docs/extension/X6_POSTHOC_DIAGNOSTIC.md. It changes no x6 table and no verdict.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from craei.config import load_params, load_paths
from craei.hazards import x6

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x6_emulator as emu  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "extension" / "X6_POSTHOC_DIAGNOSTIC.md"


def f(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def main():
    paths, params = load_paths(), load_params()
    raw, proc, tab = Path(paths["raw_dir"]), Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    ena = emu.ena_monthly(raw)["SE"]
    mp = pd.read_csv(tab / "x6_subsystem_map.csv")
    w = pd.read_parquet(proc / "catchment_weights.parquet")
    w = w[w["plant_uid"].isin(set(mp["plant_uid"]))]
    cells, mem = emu.membership(mp, w, "id_subsistema")
    yrs = np.asarray(emu.MONTHS.year)
    h1, h2 = yrs <= 2009, yrs >= 2010
    gates = pd.read_csv(tab / "x6_gates.csv")
    gates = gates[(gates["scope"] == "direction") & (gates["subsystem"] == "SE")].assign(direction=lambda d: d["direction"].astype(int))
    rows_year, rows_half, rows_test = [], [], []
    for wm in x6.WATER_MODELS:
        yq, mq, q, la, lo = emu.load_cells_series(x6.obsclim_path(raw, wm, "qtot"), "qtot", cells, 2000, 2019)
        area = emu.grid_area(cells, la, lo, params)[0]
        R = x6.sum_over_sets(q, area, mem, float(params["x6_water_density_kg_m3"]["value"]))[:, 0]
        ratio_y = np.array([ena[yrs == y].mean() / R[yrs == y].mean() for y in range(2000, 2020)])
        for y, v in zip(range(2000, 2020), ratio_y):
            rows_year.append((wm, y, v))
        rho, p = spearmanr(np.arange(20), ratio_y)
        slope = float(np.polyfit(np.arange(2000, 2020), ratio_y, 1)[0])
        k1, k2 = ena[h1].mean() / R[h1].mean(), ena[h2].mean() / R[h2].mean()
        rows_half.append({"wm": wm, "ena1": ena[h1].mean(), "ena2": ena[h2].mean(), "R1": R[h1].mean(), "R2": R[h2].mean(), "k1": k1, "k2": k2,
                          "shift_pct": 100 * (k2 / k1 - 1), "d_ena_pct": 100 * (ena[h2].mean() / ena[h1].mean() - 1),
                          "d_R_pct": 100 * (R[h2].mean() / R[h1].mean() - 1), "slope": slope, "rho": rho, "p": p})
        for d, (fit, test, k) in {1: (h1, h2, k1), 2: (h2, h1, k2)}.items():
            sim = k * R[test]
            pb_ratio = x6.pbias(ena[test], sim)
            pb_actual = float(gates[(gates["water_model"] == wm) & (gates["direction"] == d)]["pbias_pct"].iloc[0])
            rows_test.append({"wm": wm, "d": d, "pb_ratio": pb_ratio, "pb_actual": pb_actual, "same_sign": np.sign(pb_ratio) == np.sign(pb_actual)})
    half, test = pd.DataFrame(rows_half), pd.DataFrame(rows_test)
    ry = pd.DataFrame(rows_year, columns=["wm", "year", "ratio"]).pivot(index="year", columns="wm", values="ratio")

    t_half = ["| Modelo hídrico | ENA média 2000-2009 / 2010-2019 (MWmed) | R média (m3 s-1) | razão k1 | razão k2 | deslocamento k2/k1 (%) | variação da ENA (%) | variação de R (%) | inclinação anual da razão | Spearman (ano, razão) [p] |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in half.itertuples():
        t_half.append(f"| {r.wm} | {f(r.ena1, 0)} / {f(r.ena2, 0)} | {f(r.R1, 0)} / {f(r.R2, 0)} | {f(r.k1, 4)} | {f(r.k2, 4)} | {f(r.shift_pct, 1)} | {f(r.d_ena_pct, 1)} | {f(r.d_R_pct, 1)} | {f(r.slope, 5)} | {f(r.rho, 2)} [{f(r.p, 3)}] |")
    t_test = ["| Modelo hídrico | direção | PBIAS % do emulador E3 (x6_gates) | PBIAS % do emulador só de razão (k da metade de ajuste vezes R) | mesmo sinal |", "|---|---|---|---|---|"]
    for r in test.itertuples():
        t_test.append(f"| {r.wm} | {r.d} | {f(r.pb_actual, 2)} | {f(r.pb_ratio, 2)} | {'sim' if r.same_sign else 'não'} |")
    t_year = ["| Ano | " + " | ".join(x6.WATER_MODELS) + " |", "|---|" + "---|" * 4]
    for y, r in ry.iterrows():
        t_year.append(f"| {y} | " + " | ".join(f(r[m], 4) for m in x6.WATER_MODELS) + " |")

    n_same = int(test["same_sign"].sum())
    all_up = bool((half["shift_pct"] > 0).all())
    inv_ok = bool(((test[test.d == 1]["pb_actual"] > 0).all()) and ((test[test.d == 2]["pb_actual"] < 0).all()))
    reading = (f"Em SE/CO a razão ENA/R da segunda metade é maior que a da primeira em {int((half['shift_pct'] > 0).sum())} de 4 modelos hídricos "
               f"(deslocamento de {f(half['shift_pct'].min(), 1)} a {f(half['shift_pct'].max(), 1)}%). "
               f"O PBIAS tem sinal positivo na direção 1 e negativo na direção 2 em {'todos os' if inv_ok else 'nem todos os'} modelos. "
               f"O emulador só de razão reproduz o sinal do PBIAS do E3 em {n_same} de 8 avaliações (4 modelos x 2 direções). "
               f"Leitura: {'o deslocamento da razão entre as metades explica o sentido da inversão do PBIAS (subestima ao ajustar na metade inicial, superestima ao ajustar na final)' if (n_same == 8 and all_up and inv_ok) else 'o deslocamento da razão não explica sozinho a inversão em todos os modelos'}. "
               f"A causa do deslocamento é que a ENA observada sobe {f(half['d_ena_pct'].iloc[0], 1)}% de uma metade para a outra enquanto R cai de {f(-half['d_R_pct'].max(), 1)} a {f(-half['d_R_pct'].min(), 1)}% nos 4 modelos, isto é, a ENA e o escoamento simulado derivam em sentidos opostos entre 2000-2009 e 2010-2019. "
               f"O teste vale para o sinal; a magnitude do PBIAS do emulador só de razão difere da do E3 (por exemplo no miroc-integ-land). "
               f"Esta leitura é exploratória e não muda o veredito.")
    doc = f"""# X6_POSTHOC_DIAGNOSTIC: razão ENA/R em SE/CO e a inversão do PBIAS

**Exploratório, pós-hoc.** Escrito para o autor. Data: 2026-11-16. Diagnóstico feito depois do veredito negativo do X6 (D187, D188 W1), sem poder de decisão: nenhum resultado daqui reabre o veredito, altera um limiar ou produz ENA futura (D188 W4). Script `scripts/x6_posthoc_diagnostic.py` (sem fase, sem asserção no `check_headlines`); lê as tabelas `x6_*` e as mesmas entradas da fase `x6`, e escreve só este arquivo. R é a soma do qtot do obsclim gswp3-w5e5 sobre a união das células das bacias das usinas de SE/CO (mapa primário), em m3 s-1; a razão é a ENA média dividida pela média de R no período.

## 1. Resposta

{reading}

## 2. Razão por metade e por modelo hídrico

Metade 1 é 2000-2009 e metade 2 é 2010-2019 (120 meses cada). `k1` e `k2` são as razões das médias da metade.

{chr(10).join(t_half)}

## 3. Teste da inversão do PBIAS

O emulador só de razão usa um parâmetro (k da metade de ajuste, sem intercepto) e é avaliado na outra metade; se o deslocamento da razão fosse a causa da inversão, o sinal do PBIAS dele seria o do E3 nas duas direções.

{chr(10).join(t_test)}

## 4. Razão por ano

{chr(10).join(t_year)}
"""
    OUT.write_text(doc, encoding="utf-8", newline="\n")
    print(reading)
    return 0


if __name__ == "__main__":
    sys.exit(main())
