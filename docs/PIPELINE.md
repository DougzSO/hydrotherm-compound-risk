> **Document role:** Pipeline design and script classification for `main.py <COUNTRY>` (Phase 7, D156).
> **Contains:** how to run, phases, completion criterion, country interface, script classification, findings.
> **Does NOT contain:** methods (-> docs/METHODS_SPEC.md) or numeric results (-> docs/RESULTS_REGISTRY.md).
> **Status:** implemented (C109); the authors' decisions of Phase 7 are applied.

---

## 1. Running

```text
python main.py BRA                      # every phase except the long ones; completed phases are skipped
python main.py Brazil --dry-run         # print the plan, run nothing
python main.py BRA --only w3,w4         # only these phases (long phases included) plus headlines
python main.py BRA --force coexposure   # re-run a phase although its hash is unchanged
python main.py BRA --adopt              # record hashes of outputs that already exist (first use on an existing tree)
python main.py BRA --list               # phases
```

- `BRA` and `Brazil` are accepted. `PRT` and `IND` stop at once with `ERRO: país não implementado: PRT`
  (exit 2) before any phase runs; nothing is executed partially.
- Phases that are complete print `[SKIP] <phase>: saídas presentes, hash igual`. Long phases
  (`acquire`, `indices`, `hydro`) never run unless named with `--only` or `--force`; the default run only
  reports whether they are current (`[LONG] ... saídas presentes, hash igual` or `STALE`).
- `headlines` (`scripts/check_headlines.py`) is always the last phase and is never skipped; a failure stops with
  exit 1.
- State: `<interim_dir>/pipeline_state_<ISO>.json` (hash of each completed phase, cache of file hashes by
  size and modification time). Outside Git.

## 2. Completion criterion

A phase is complete when all its declared outputs exist and the recorded hash equals the current one. The hash
covers the declared inputs, the phase's scripts (and `watch` files), `config/countries/<ISO>.yaml`,
`config/params.yaml` and the phase's own entry in `config/pipeline.yaml` (D200 E33; the entry of another phase does not count). A changed hash re-runs the phase; downstream phases see an
upstream re-run through the hash of its outputs (`phase:<name>` inputs), so they re-run only if the outputs
changed. Input tokens (`config/pipeline.yaml`, `src/craei/pipeline.py`):

| Token | Meaning |
|---|---|
| `processed:` `tables:` `geo:` `article:` | file under that root |
| `raw:GLOB` | raw files hashed directly |
| `rawcov:GLOB` | raw files that **must** be in `raw/manifest.json`; the manifest sha256 is the hash (the files are not read again). A file read outside the manifest raises an error |
| `phase:NAME` | all declared outputs of an earlier phase |

Long phases `indices` and `hydro` use `rawcov:` (ISIMIP3b `tasmax`, `tasmin`, `pr` for the country).

## 3. Phases (config/pipeline.yaml)

| # | Phase | Scripts | Long |
|---|---|---|---|
| 0 | acquire | 02_acquire, 04_full_acquire | yes |
| 1 | geo | geo_base | |
| 2 | inventory | 05_plants, 05b_plant_units | |
| 3 | spatial | 06_spatial, 05_plants (2nd pass: attaches basin_id; plants.parquet is an output of this phase) | |
| 4 | indices | 04_daily_indices | yes |
| 5 | hydro | 07_water_balance, 08_spei | yes |
| 6 | hazards | 09_consolidate | |
| 7 | w5e5 | 24_w5e5_spei_validation, e1_w5e5_inputs | |
| 8 | w3 | w3_heat_fuel ... w3_curves, th1_fleet_gw, w3g_heat_levels | |
| 9 | w4 | w4_null ... w4f_threshold_grid, w4r_emulator_check, w4g_drought_levels, w4h_coexposure | |
| 10 | coexposure | w5_table3_gcm_mean, w3h_state_coexposure, w5_sensitivity | |
| 11 | e1 | e1_hedge, e1_colocation | |
| 12 | e3 | e3_ena_validation, e3_hit_rate | |
| 13 | w6 | w6_gcm_subset, w6_nonmonotonicity | |
| 14 | article | article/build_all.py --promote | |
| 15 | x5 | x5_pearson3_tail (outputs in tables: x5_*.csv) | |
| 16 | x1 | x1_pm, x1_sri, x1_gates (SPEI-PM-12, SRI-12; parquet in `x_dir`, tables x1_*.csv; D176) | |
| 17 | x1null | x1_fleet_null (fleet null of SPEI-PM-12 and SRI-12, range of the four indicators; tables x1_*.csv; D177) | |
| 18 | x2 | x2_excess, x2_derate, x2_conditional, x2_gates (derating of thermal capacity by temperature and its conditional on hydro drought; parquet in `x_dir`, tables x2_*.csv; D182) | |
| 19 | x6_map | x6_subsystem_map (official plant-to-subsystem map from the ONS capacity file; tables x6_subsystem_map.csv and companions; D184, D186) | |
| 20 | x6 | x6_emulator, x6_gates (ENA emulator E3, out-of-sample validation, grid, CI, sensitivities, distribution check, future ENA where validated; tables x6_*.csv, parquet in `x_dir`; digest of X6_PRERUN.txt; D187) | |
| 21 | x7 | x7_coast, x7_trigger, x7_gates (distance to the coast, low-flow trigger of the water-cooled thermal fleet, GW under the trigger, derating by delta, CI and the forcing contrast; tables x7_*.csv, parquet in `x_dir`; digest of X7_PRERUN.txt; D189) | |
| 22 | x1b | x1_sri (--soc-variant consistent), x1b_null, x1b_gates (SRI-12 under a consistent socio-economic forcing, fleet null of the restricted primary and of the variant, excess and contrast; tables x1b_*.csv, parquet x1b_sri_consistent_* in `x_dir`; digest of X1B_PRERUN.txt; D191) | |
| 23 | x3 | x3_conditional, x3_gates (thermal capacity under the hydro drought: E[G \| H] minus E[G] for the X7 trigger and the X2 derating, the simple thermal sum, the hydro exposed capacity, forcing sensitivity; paired CI; tables x3_*.csv; digest of X3_PRERUN.txt; D193) | |
| 24 | x8 | x8_sensitivities, x8_gates (five sensitivities of the X7 trigger, S1 P5, S2 P20, S3 at or below, S4 own cell, S5 P10 of 2000-2014, and their propagation to the X3 C1; tables x8_*.csv; digest of X8_PRERUN.txt; D195) | |
| 25 | x9 | x9_season, x9_fleet_validation, x9_variance, x9_gates (seasonality of the X7 trigger, the X2 derating and the E1 joint events, E[G \| H] by season, validation of the GEM fleet against ANEEL, EPE and ONS with the B4 tables reproduced, partition of the variance among GCM, SSP and indicator or water model; tables x9_*.csv; digest of X9_PRERUN.txt; D198) | |
| 26 | headlines | check_headlines | always |

The PRT phase (`22_validate_ren_iph.py`, REN IPH hydropower validation) and the `validation` phase (`25_validation_stats.py`) were moved to the quarantine (B7); see section 9.

## 4. Country interface

`config/countries/<ISO>.yaml` (BRA implemented; PRT and IND with `implemented: false`): ISO, aliases,
geometry file and layer names (Natural Earth gpkg name unchanged, GADM gpkg, layers, postal column, map
extent), Itaipu special case, filters, macro-region map (key in `params.yaml`), submarket approximation.
`craei.countries.iso()` returns the country of the run (`CRAEI_COUNTRY`, set by `main.py`; BRA when a script runs
alone); `COUNTRY = "BRA"` and the `== "BRA"` filters of the production scripts read it. `base_brazil_map` is
`base_country_map` (alias kept); file and layer names come from the country YAML.
Library defaults in `src/craei/` (`country="BRA"` argument defaults) and the Portugal/Brazil validation lists
of `24_w5e5_spei_validation.py` are left as they are.

## 5. Script classification (decisions of Phase 7)

| Class | Scripts |
|---|---|
| Production (scripts/, in main.py) | 02, 04_full, 04_daily, 05, 05b, 06, 07, 08, 09, 24, geo_base, th1_fleet_gw, w3_*, w3f7, **w3g_heat_levels**, w3h_state_coexposure, w4_null, w4b, w4c_null_spi, w4c_null_thermal, w4c_spi_vs_spei, w4d, w4f, w4r_emulator_check, **w4g_drought_levels**, **w4h_coexposure**, w5_sensitivity, w5_table3_gcm_mean, w6_*, e1_*, e3_*, check_headlines |
| PRT (not implemented) | none (22_validate_ren_iph quarantined, section 9) |
| Article | scripts/article/*, article_map_utils.py |
| Utility | log_step |
| Archive (git mv to scripts/archive/) | 10_exposure (C19, legacy: METHODS_SPEC step 9 marked), 26_emdat_descriptive and c21_2_fix_emdat (EM-DAT feeds no row of the claims register), w3h_state_summary, c29_fleet_table, c23b_* (4), c23c_checks, c23d_checks, c23e_inventory, c27b_cleanup, audit_tx_tn_and_pet_truncation |
| Promoted from archive (bold above) | w3_heat_levels -> w3g_heat_levels, w4_drought_levels -> w4g_drought_levels, w4h_coexposure |

## 6. Findings of the audit

1. Three article inputs had their only producer in scripts/archive/ (w3g, w4g, w4h): promoted.
2. `w4c_spi_vs_spei.py` wrote only `_tmp_w4c_spi_vs_spei_v2.csv` (the O43 promotion was manual): it now writes
   `w4c_spi_vs_spei.csv` after checks A-D pass. A clean run could not produce the Fig 4 / register CSV before.
3. Raw manifest coverage (checked once): the 60 ISIMIP3b `*_BRA.nc` files read by `indices` and `hydro` and the
   27 ONS ENA files are all in `raw/manifest.json`. The 36 W5E5 `.nc` files read by `w5e5` are **not**: the
   manifest registers the downloaded `isimip-download-*.zip`, not the extracted files. `w5e5` therefore hashes
   them directly (2.5 GB, cached by size and time); registering the extracted files in the manifest is left to
   a data-layer decision. Author decision (C110): keep the direct hash of the extracted `.nc` files; the manifest is
   not changed. The five older ruff errors (imports in `src/` and `tests/`) are left for Phase 8.
4. EM-DAT: `26_emdat_descriptive.py` feeds no row of the claims register (DECISION_MEMO_F5.md): both EM-DAT scripts
   archived, `emdat_events.parquet` stays as an existing processed file.
5. `audit_tx_tn_and_pet_truncation.py` (archived) is only an optional diagnostic of `08_spei.py` (the message
   points to its new path); it feeds no output.
6. `--adopt` was added to the specified flags: on the existing tree every phase would otherwise count as never
   run and the first `main.py BRA` would recompute all of them.

## 7. Storage

One key, `storage_root` in `config/paths.local.yaml`, fixes all heavy storage. `craei.config.load_paths` derives from it
(`craei.storage.LAYOUT`) and returns:

| Derived key | Directory | Content |
|---|---|---|
| `raw_dir` | `<storage_root>/CRAEI_raw_data/raw` | raw data and `manifest.json` |
| `isimip_global_cache_dir` | `<storage_root>/CRAEI_isimip_raw_cache` | global ISIMIP files |
| `isimip_staging_dir` | `<storage_root>/CRAEI_staging` | in-progress downloads |
| `tmp_dir` | `<storage_root>/CRAEI_tmp` | temporary files and regenerable caches (`x1_cache/`, `x2_cache/`) |
| `x_dir` | `<storage_root>/CRAEI_x` | parquet outputs of the extension phases (`x1`; D176, `docs/extension/X_PROTOCOL.md`) |

- The five derived keys must not be set in `paths.local.yaml` (the loader raises). A `storage_root` on the system drive
  (`SystemDrive`, `C:` on Windows) is refused.
- **Guard:** `craei.storage.assert_heavy_path` refuses (`StorageGuardError`) any path outside those five directories. It is
  called by the writers of raw data and cache: `acquire/isimip.py` (`download_global_file`, `promote_staged_file`,
  `finalize_job`, `crop_to_country(ies)`, `_check_free_space`), `acquire/w5e5.py`, `acquire/auxiliary.py`
  and `Manifest.save` (the Portugal writers `acquire/dgeg.py` and `acquire/ren.py` were quarantined, B10). `_check_free_space` guards its path first, so the 12 GiB free-space check (`MIN_FREE_SPACE_BYTES`)
  always runs on the storage drive (staging is no longer on `C:`).
- **Temp:** `load_paths` sets `TMP`, `TEMP`, `TMPDIR` and `tempfile.tempdir` to `tmp_dir`; `main.py` phases also receive them in
  the subprocess environment.
- **Not covered by the guard:** `data_root`, `interim_dir`, `processed_dir` and `outputs_dir` (derived and article outputs) stay as
  configured. Today they are on `C:`; see the sizes below. Moving them is the author's decision.
- **Tests:** `tests/test_storage.py` (derivation, legacy keys, system-drive refusal, guard, writers refusing a forbidden path,
  and a sentinel file created and removed in each real storage directory plus a refused write on the system drive).
  `tests/conftest.py` limits the guard to pytest's base temp for all other tests.

Data on `C:` (measured 2026-11-12; `C:` has 35 GB free, `D:` 988 GB): `data/processed` 1,319 MB (33 files; `water_balance_cell.parquet` 469,
`spei.parquet` 442, `spei.parquet.bak_preO18` 266), `data/outputs` 69 MB (251 files), `data/external` 3 MB, `data/interim` 1 MB.
`data/raw` (3,100 MB, 103 files) is a leftover: every file also exists on `D:` with the same size, except `manifest.json`.

## 8. Producers ported from craei-brazil and promoted from `scripts/archive/` (B1)

Every output cited in the supplementary information now has its producer in `config/pipeline.yaml` (no logic changed):

| Script | Phase | Declared output | Origin |
|---|---|---|---|
| `w4i_null_mw_ci.py` | w4 | `w4i_null_mw_ci.csv` | copied from craei-brazil (`creei` -> `craei`); the interval treats assets as independent (AUDIT_DEFECTS D1) and will be replaced |
| `w4j_null_tail_stability.py` | w4 | `w4j_null_tail_stability.csv` | copied from craei-brazil |
| `w4d2_leave_one_out_detail.py` | w4 | `w4d_leave_one_out_detail.csv`, `w4d_leave_one_out_national.csv` | copied from craei-brazil |
| `e1_shift_years.py` | e1 | `e1_shift_years.csv` | copied from craei-brazil |
| `w4r_null_production.py` | w4 (before `w4h`) | `w4r_null_percentiles.csv` | `git mv` from `scripts/archive/` |
| `w4g_rev.py` | w4 (before `w4h`) | `w4grev_null_percentiles.csv`, `w4grev_drought_level_classes.csv`, `w4grev_drought_change_classes.csv` | active again (D200 E25: `w4h_coexposure.py` reads `w4grev_drought_level_classes.csv`); it loads `w4g_drought_levels.py` from `scripts/` by path |
| `audit_tx_tn_and_pet_truncation.py` | hydro (between `07` and `08`) | `processed:truncated_pet_cells.parquet` | `git mv` from `scripts/archive/` |

`th1_relative_threshold.py` stays in `scripts/archive/`; `th1_fleet_gw.py` still reads its output. Editing the entry of a phase in `pipeline.yaml` changes only the hash of that phase (D200 E33). Reproduction and the seed check are in
`docs/baseline/PORT_REPORT.md`.

## 9. Quarantine (COMANDO B7)

Items judged FORA (AUDIT_RELEVANCE) with no live reader were moved, not deleted, to
`<storage_root>/CRAEI_quarantine/2026-11-12/` with `QUARANTINE_MANIFEST.csv` (origin, destination, sha256, reason) and
`restore.py`. Phases changed: `w3` no longer runs `w3_season.py` (output `w3_heat_season_summary.csv` removed), and the
`validation` phase and the `not_implemented: PRT` entry are gone. `--adopt` was not run, so recorded phases count as stale.
Full list and the items kept because live code still reads them: `docs/baseline/QUARANTINE_REPORT.md`.

B10 (cut of Aqueduct, DGEG and REN): the Aqueduct branch of `09_consolidate.py` (step 8) and of `exposure/aggregate.py`, the DGEG and REN
calls of `02_acquire.py`, the `hazards` phase script `prepare_aqueduct.py` and the Aqueduct inputs/outputs of that phase were removed;
`hazards/aqueduct.py`, `acquire/dgeg.py`, `acquire/ren.py`, their tests and the files `plant_aqueduct.parquet`, `dgeg_hydro_generation.parquet`,
`ren_iph.parquet`, `exposure_aqueduct.csv` went to the quarantine. `plant_hazards.parquet`, its R_D zero CSV and the remaining
`aggregate.py` tables are identical to the earlier ones (exact comparison, `docs/baseline/QUARANTINE_REPORT.md` section 2).
The four `aqueduct_*` thresholds stay in `config/params.yaml` (Table S1 of the SI lists the parameters).

## Acquisition of external data (D184)

`python -m craei.acquire ons` stages the ONS sources of `config/sources.yaml` (group `ons`) in `isimip_staging_dir/ons` (blocks of 8 MiB, resume by Range, retries, atomic write, `SOURCE.json` per file). `python -m craei.acquire status [--watch]` prints `status.json` (per file and total: bytes, speed, ETA, state; refreshed every 5 s at most). Nothing is adopted: the comparison with the files in use is `craei.acquire.ons.compare_ena` and `compare_capacity`. Acquisition is not a phase of `pipeline.yaml` (the `acquire` phase is the manual, long one); `sources.yaml` is outside the phase hashes. The subsystem map is `scripts/x6_subsystem_map.py` (tables x6_*.csv), not yet a phase.

## Whole chain (command 47, D200 E19)

`--all` selects every phase (long ones included) in the order of `config/pipeline.yaml`, which `load_phases` checks as topological. `--from-scratch` implies `--all` and refuses to run when an output root (processed, tables, geo, article, raw, x_dir, interim) exists and is not empty; with `--acquire-test` raw is an input and is not checked. `--acquire-test` replaces the `acquire` phase by `craei.acquire.acquire_test` (sha256 of the raw data against the manifests, one small file per source, GADM and Aqueduct whole, never ISIMIP in bulk). Every real run writes `RUN_REPORT.json` and `RUN_REPORT.md` to the interim directory and stops at the first failure, with the phase to resume at.

