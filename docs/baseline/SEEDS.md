# SEEDS: prefixos de semente por script

Gerado em 2026-11-12 (B11); linha do `w4_fleet_null.py` acrescentada em 2026-11-14 (B19) (COMANDO B11) por leitura dos scripts. Fonte: `arquivo:linha` abaixo. NumPy completa listas curtas de semente com zeros (`default_rng([23, 5, k])` = `[23, 5, k, 0]`) e um inteiro `s` equivale à lista `[s]`; dois fluxos com a mesma lista (após esse preenchimento) são o **mesmo** fluxo.

Valores lidos de `config/params.yaml`: `seed` = 86 (bootstrap de calor), `null_seed` = 23 (raiz dos nulos), `null_n_sim` = 2.000 (nulos antigos) e `fleet_null_n_sim` = 5.000 (nulo de frota, B19).

## 1. Tabela

| Script | Semente (prefixo) | Uso | Linha |
|---|---|---|---|
| `w3_bootstrap.py`, `w3_scenario.py` (via `heat_bootstrap.py`, `heat_scenario.py`) | `[86, gi]` | `gi` = índice do grupo; bootstrap de células | `heat_bootstrap.py:136`, `heat_scenario.py:76` |
| `w4_null.py` | `23` (inteiro) | bloco 12 e ruído branco (mesmo `rng`, uma chamada depois da outra) | `w4_null.py:60` |
| `w4_null.py` | `[23, b]`, b = 24, 36, 60 | blocos alternativos | `:80` |
| `w4_null.py` | `[23, 1]` | AR(1) | `:83` |
| `w4c_null_spi.py` | `23`, `[23, b]`, `[23, 1]` | os mesmos prefixos do `w4_null` para o pool SPI | `:68,79,82` |
| `w4c_null_thermal.py` | `[23, 100]`, `[23, 100, b]`, `[23, 100, 1]` | pool térmico (SPEI e SPI) | `:84,94,97` |
| `w4g_drought_levels.py` | `23` (checagem), `[23, 99]`, `[23, 99, 1]` | percentis do nulo por classe (20.000 sorteios) | `:67,81,87` |
| `w4r_null_production.py` | `SeedSequence([23, 99, 20]).spawn(4)` | nulo emulado | `:27,169` |
| `w4i_null_mw_ci.py` | `[23, 1]` | taxa do nulo, pesos iguais | `:139` |
| `w4i_null_mw_ci.py` | `[23, 2]` | taxa do nulo, pesos por capacidade (MW) | `:140` |
| `w4i_null_mw_ci.py` | `[23, 3, k]`, k = 0, 1, 2 (SSP) | bootstrap de usinas do IC | `:148` |
| `w4j_null_tail_stability.py` | `[23, 5, n_sim, r]` | estabilidade da cauda | `:41` |
| `w6_gcm_subset.py` | `23`, `[23, 100]` | nulo hidro/SPI e térmico do subconjunto de 3 GCMs | `:55-67` |
| `e1_hedge.py` | `[23, 3, k]`, k = índice corrente da chamada (0, 1, 2, ...) | bootstrap e teste circular; observado a partir de k = 10.000 | `:36,52,251` |
| `e1_colocation.py` | `[23, 3, k]` com k a partir de 20.000 | co-localização (mesma classe `Rng` do `e1_hedge`) | `:73` |
| `e3_ena_validation.py` | `[23, 4, k]` | bootstrap do rho de Spearman | `:108` |
| `e3_hit_rate.py` | `[23, 5, k]` | bootstrap em blocos do hit rate | `:73` |
| `n1_nsim_sensitivity.py` | `23`, `[23, 100]`, `[23, 3, k]` (réplica da produção), `[23, 31, n, r]`, `[23, 32, n, r, *]` | sensibilidade ao número de sorteios | `:59,90,131-149` |
| `w4_fleet_null.py` (B19) | `[23, 300, papel, frota, índice, bloco, variante, gcm, rep]` | nulo de frota: papel 1 principal (bloco 12, série própria), 2 blocos 24 e 36 e pooled, 3 AR(1), 5 N_SIM 2.000 e 10.000, 6 vinte sementes (rep 1 a 20); frota 0 hidro e 1 térmica; índice 0 SPEI e 1 SPI; variante 0 própria, 1 pooled, 2 AR(1) | `w4_fleet_null.py` (função `run_variant`) |
| `x1_fleet_null.py` (X1, D177) | `[23, 41, 1, fleet, indicador, gcm, modelo hídrico, 0]` | nulo de frota do SPEI-PM (indicador 2, modelo hídrico 0) e do SRI-12 (indicador 3, 20 membros); frota 0 hidro, 1 térmica dependente de água; gcm e modelo hídrico por índice da lista | `x1_fleet_null.py:simulate` |
| `x1b_null.py` (X1B, D191) | `[23, 41, marcador, fleet, 3, gcm, modelo hídrico, 0]` | nulo de frota do SRI-12 recalculado para o primário restrito aos 3 modelos (marcador 1, o do x1null: os membros reproduzem os publicados) e para a variante de forçamento consistente (marcador 2); fleet 0 hidro, 1 térmica dependente de água; modelo hídrico pela posição em [cwatm, h08, miroc-integ-land, watergap2-2e] | `x1b_null.py:run_variant` |
| `x3_conditional.py` (X3, D193) | `[23, 43, 1, variante, indicador, cenário, gcm]` | bootstrap de blocos móveis de 12 meses com um índice único entre a série H, as séries do X2 e as do X7 dentro do período (5.000 sorteios; baseline e futuro sorteados de forma independente); variante 0 primário, 1 forçamento consistente (3 modelos), 2 primário restrito aos mesmos 3 modelos; indicador 1 spi, 2 spei_hs, 3 spei_pm, 4 sri; cenário 0 baseline e 1 a 3 ssp126, ssp370, ssp585; gcm 1 a 5 na ordem do `datasets.yaml` | `x3_conditional.py:build_long`, `x3.seed` |
| `x8_sensitivities.py` (X8, D195) | `[23, 48, 1, sensibilidade, cenário, gcm]` | bootstrap pareado de blocos móveis de 12 meses do C1 do X3 por sensibilidade (5.000 sorteios; um índice único entre H, X2 e X7 dentro do período; baseline e futuro independentes); sensibilidade 0 primário e 1 a 5 = S1 a S5; cenário 0 baseline e 1 a 3 ssp126, ssp370, ssp585; gcm 1 a 5 na ordem do `datasets.yaml` | `x8.seed_c1` |
| `x8_sensitivities.py` (X8, D195) | `[23, 48, 2, sensibilidade, cenário, gcm]` | bootstrap de blocos móveis de 12 meses da fração mensal nacional sob o gatilho de cada sensibilidade (5.000 sorteios; índices do baseline sorteados antes dos do futuro no mesmo gerador); sensibilidade e cenário como acima, gcm 1 a 5 (0 para a mediana) | `x8.seed_ci` |
| `x9_season.py` (X9, D198) | `[23, 49, 1, componente, cenário, gcm]` | bootstrap de blocos móveis de 12 meses dos perfis por mês-calendário, dos eventos conjuntos H e T do E1 e do E[G \| H] por estação (5.000 sorteios; um índice único para as séries do período; baseline e futuro independentes; os quatro valores de estação compartilham o índice); componente 1 fração e GW do X7, 2 derating do X2, 3 soma (X3 K5), 4 eventos conjuntos do E1, 5 condicional por estação; cenário 0 baseline e 1 a 3 ssp126, ssp370, ssp585; gcm 1 a 5 na ordem do `datasets.yaml` | `x9.seed` |
| `x2_conditional.py` (X2, D182) | `[23, 42, 1, indicador, gcm, período]` | bootstrap de blocos móveis de 12 meses pareado (um índice para a série H e todas as séries térmicas); indicador 0 SPI-12, 1 SPEI-HS, 2 SPEI-PM, 3 SRI-12; gcm pelo índice da lista; período 0 histórico, 1 a 3 ssp126, ssp370, ssp585 | `x2_conditional.py:main` |
| `x6_emulator.py` (X6, D187) | `[23, 46, 1, variante, direção, modelo, subsistema]` | bootstrap de blocos móveis de 12 meses do r em cada metade de teste (5.000 sorteios); variante 0 primário, 1 E1, 2 sem Itaipu, 3 macro-região; direção 1 ajuste 2000-2009 e teste 2010-2019, 2 o inverso; modelo 1 cwatm, 2 h08, 3 miroc-integ-land, 4 watergap2-2e; subsistema 1 SE, 2 S, 3 NE, 4 N | `x6_emulator.py:metrics_rows` |
| `x7_trigger.py` (X7, D189) | `[23, 47, 1, variante, cenário, gcm]` | bootstrap de blocos móveis de 12 meses da fração mensal nacional sob o gatilho (5.000 sorteios; índices do baseline sorteados antes dos do futuro no mesmo gerador); variante 0 primário, 1 forçamento consistente em 3 modelos, 2 primário restrito aos mesmos 3 modelos; cenário 1 ssp126, 2 ssp370, 3 ssp585; gcm 1 a 5 na ordem de datasets.yaml | `x7_trigger.py:main` |
| `x5_pearson3_tail.py` (B3) | `[23, 200, 30, gi, modo]` | nulo pareado PWM contra Pearson III | `:272` |
| `scratchpad/b6/b6_monthly.py` (B6, fora do repositório) | `[23, 201, ...]` | ajuste mensal contra ajuste único | n/a |
| `25_validation_stats.py` (em quarentena, B7) | `20260930` | validação (saiu do pipeline) | n/a |

## 2. Colisões

Duas listas de semente colidem quando, depois do preenchimento com zeros, são iguais; os dois scripts então usam números aleatórios idênticos.

| # | Script A | Script B | Semente comum | Observação |
|---|---|---|---|---|
| 1 | `w4i_null_mw_ci.py:148` `[23, 3, k]`, k = 0, 1, 2 | `e1_hedge.py:52` `[23, 3, k]`, k = 0, 1, 2, ... | `[23, 3, 0]`, `[23, 3, 1]`, `[23, 3, 2]` | os três primeiros fluxos do bootstrap/teste do hedge e os três do bootstrap de usinas do `w4i` são idênticos |
| 2 | `w4i_null_mw_ci.py:139` `[23, 1]` | `w4_null.py:83` e `w4c_null_spi.py:82` `[23, 1]` | `[23, 1]` | o nulo de pesos iguais do `w4i` usa o mesmo fluxo do AR(1) de `w4_null` e `w4c_null_spi`; as duas últimas já compartilhavam o prefixo (pools distintos: hidro SPEI e hidro SPI) |

Sem outras colisões nas listas acima. Dois cuidados: (i) `w4j` `[23, 5, n_sim, r]` e `e3_hit_rate` `[23, 5, k]` só coincidem se `n_sim = k` e `r = 0`; não verifiquei os intervalos de `k` do `e3_hit_rate`; (ii) `w4_null.py:60` (`23`) e `w6_gcm_subset.py:55` (`23`) usam o mesmo fluxo inteiro, por desenho (o `w6` reproduz o `w4_null` no pool completo).

## 3. Situação do `w4i`

Segundo o autor (COMANDO B11), o `w4i_null_mw_ci.py` será substituído por um nulo de frota. A tabela de `PIPELINE.md` (linha do `w4i`) e `docs/audits/AUDIT_DEFECTS.md` D1 dizem o mesmo: o IC trata os ativos como independentes. As duas colisões acima, portanto, desaparecem com a substituição; nenhuma semente foi alterada agora, para não mudar `w4i_null_mw_ci.csv` (qualquer mudança de semente altera os números).

## 4. Regra para novos scripts

Um script novo escolhe um prefixo `[23, n, ...]` com `n` ainda não usado na tabela (usados: 1, 3, 4, 5, 31, 32, 99, 100, 200, 201, 300; reservado: 41 (X1, D176), 42 (X2, D182), 43 (X3, D193, usado), 48 (X8, D195, usado, com 1 e 2 como terceiro elemento), 49 (X9, D198, usado, com 1 como terceiro elemento), e `[23, 4k, ...]` para o Xk (X_PROTOCOL), que não colide com o `[23, 4, k]` do `e3_ena_validation`; o `[23, b]` dos nulos usa b = 24, 36, 60) e o registra aqui no mesmo commit.
