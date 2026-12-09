> **Document role:** Current, article-oriented methods description (present tense, periodically restructured).
> **Contains:** scope and claims, data sources, hazard definitions, exposure metric and classes, null model, co-located exposure, planned-vs-operating, aggregation/uncertainty, validation, what is not claimed, technical pipeline (Appendix A), SPEI fitting note (Appendix B).
> **Does NOT contain:** per-number result registry -> docs/RESULTS_REGISTRY.md; figure/table production status -> docs/article/FIGURES_TABLES_MAP.md; open items -> docs/OPEN_ITEMS.md; full decision history -> docs/DECISIONS.md; glossary -> docs/refs/GLOSSARY.md.
> **Status:** living; last restructured C86/D132 (Appendix C/D/E split out).

---

# Methods: Heat and Drought Exposure of the Brazilian Power Generation Fleet

Document status: consolidated, article-oriented (v3.0, C66/D104). Supersedes
the v2.2 consolidated Methods (C48) and all earlier section numbering; no
numeric result is new or changed by this restructuring. Decision ids (Dxx)
and open-item ids (Oxx) are preserved so every number stays traceable to
docs/DECISIONS.md. Fully superseded narrative (the pre-C48 "Section 1" v2
design, the v2.1 addendum prose, and the abandoned LR_C compound metric) is
not reproduced here; see Appendix G for archive pointers. The live tracking
apparatus (results map, result handlers, open items) is kept in Appendices
C-E, unchanged in content, only relocated.

Status labels used below: DONE (result pasted into this document or into a
result handler), PLANNED (next in the work plan, no new data needed),
DEFERRED (after the Brazil pipeline closes; needs data not yet verified),
TO BE DEFINED (placeholder, no value exists yet).

---

## 1. Scope and claims

The article measures the EXPOSURE of Brazilian power-generation assets --
thermal and hydroelectric plants -- to heat and drought hazards under
climate change, at plant level (D71). It does not measure impact,
vulnerability, generation loss, probabilities, or confidence intervals in
the formal statistical sense. Drought is PROJECTED by the climate models,
not observed; exposure to the projected hazard is compared against what
internal climate variability alone would be expected to produce (the null
model, Section 6), never against a significance threshold.

Scope is Brazil only. Pipeline modules take a country parameter and were run
for Brazil, India and Portugal under an earlier three-country design; India
and Portugal are not analysed in this article and are deferred until the
Brazil analysis is closed. Older, Brazil-only scripts filter the country
explicitly and were not audited for other countries.

Two axes of exposure are reported, plus their intersection:
- Axis 1 (heat): the thermal fleet, by fuel, operating versus planned.
- Axis 2 (drought): hydro plants, and water-dependent thermal plants,
  against the internal-variability null.
- Co-located exposure: spatial coincidence of both hazards at the same
  plant (Section 7), never called a "compound event".

---

## 2. Infrastructure data

Plant locations, capacities, technologies and statuses come from the Global
Energy Monitor (GEM) Global Integrated Power Tracker, snapshot 9 August
2026. Units are aggregated to plants using a stable identifier (hash of
name, latitude and longitude); capacity by fleet and fuel is computed from
the unit-level table (plant_units, 14,280 units), not from plants.parquet,
because the latter assigns a single fleet per plant by the mode of unit
status (D77, D78).

Four fleets are analysed: operating; planned advanced (construction,
pre-construction); planned early (announced); and planned_all, the union of
the two planned fleets. Shelved, cancelled, mothballed and retired units are
excluded.

Technology classes. Hydro plants are split into conventional reservoir,
run-of-river and pumped storage as recorded by GEM; where the type field is
missing, the plant is treated as reservoir. Thermal, water-dependent plants
are coal, oil and gas steam cycles, combined-cycle gas, nuclear, and
bioenergy steam plants. Thermal, air-only plants are open-cycle gas turbines
and reciprocating engines, where identifiable, and receive heat hazards
only. Solar PV is reported in Supplementary Information only. Technology
class and water dependence are taken from tech_class in plant_units (D80),
not from the hazard table's own bucket field, which was found to
misclassify 6 units (5 plants, 3,100.4 MW) as air-only; for these plants the
drought index was computed directly from spei.parquet rather than from the
mislabelled bucket.

Fuel classes (D77). Thermal plants are classified by Type first (coal,
nuclear, bioenergy); the remaining oil/gas plants are split by GEM's own
Fuel field into gas (Gas, LNG only), oil, and multi_fuel; bioenergy is
further split into agricultural_waste (a bagasse proxy), paper_mill_waste,
wood_biomass and other_bioenergy. Brazil's operating-fleet reference totals
are: gas 19.32 GW, bioenergy 17.43 GW, oil 4.60 GW, coal 3.00 GW, nuclear
1.99 GW, multi_fuel 1.33 GW (total 47.67 GW).

Hydro capacity convention. Itaipu is counted at its Brazilian share, 7,000
MW (version b), in every headline result, and at the whole binational
asset, 14,000 MW (version a), as a sensitivity check (D82, D85). Planned
hydro capacity is 28 units: 5,605 MW advanced, 2,019 MW early-stage.

Cooling water. GEM has no cooling-technology field. Two bounds are used
depending on the analysis. The coastal lower bound (plants within 5 km of the coastline, Natural Earth 1:10 m, treated as seawater-cooled) belonged to the removed H3 (D161). For the drought (SPEI) and co-located-exposure analyses of
water-dependent thermal plants, only the upper bound is computed at present
-- all 788 water-dependent thermal units (699 plants, 342 cells, D89); the
coastal lower bound for these two analyses is not yet computed (TO BE
DEFINED, no blocking dependency beyond scheduling).

---

## 3. Climate data and baseline

Daily maximum temperature (tasmax), minimum temperature (tasmin) and
precipitation (pr) are taken from the ISIMIP3b bias-adjusted atmospheric
climate input data at 0.5 degrees, for the five ISIMIP3b primary GCMs:
GFDL-ESM4, IPSL-CM6A-LR, MPI-ESM1-2-HR, MRI-ESM2-0 and UKESM1-0-LL. The
baseline is each model's own historical simulation, 1985-2014; projections
cover 2041-2070 under SSP1-2.6, SSP3-7.0 and SSP5-8.5. Data were
bias-adjusted by the ISIMIP team against W5E5 v2.0 with ISIMIP3BASD v2.5.0
(Lange, 2019; Frieler et al., 2021). The claim that the five models span the
CMIP6 range of climate sensitivity, and that UKESM1-0-LL sits at the high
end, is NOT independently verified in this project and should be cited or
removed before submission (O33). [NEED REFERENCE]

All indices are computed in two stages: baseline statistics (thresholds,
distribution parameters) are estimated once on 1985-2014 of a given model
and then applied unchanged to 2041-2070 of the same model. No percentile or
distribution is ever fitted on the series being classified. Tasmax/tasmin
consistency (TX >= TN) was checked on the full three-country ensemble:
707,545,940 cell-days, 0 inversions and 0 exact-or-near-equal (tolerance
1e-6) coincidences.

Plants are assigned to the nearest 0.5-degree land cell. For hydro plants,
the upstream catchment is built from HydroBASINS level 6 by recursively
following the NEXT_DOWN topology from the sub-basin containing the plant;
climate variables are area-weighted over every grid cell intersecting the
catchment before computing indices. Hydro plants also receive TX35 at their
own plant cell, read as climatic context rather than a cooling hazard
(hydro plants are not thermally cooled).

The baseline monthly accumulation used for SPEI has 372 rows (1984-01 to
2014-12); the first valid SPEI-12 value is 1984-12 (361 valid months), but
the distribution fit itself uses only the 1985-2014 window (360 values) --
December 1984 enters the baseline F_D denominator but not the fit, an effect
measured as negligible (mean -0.003 percentage points). Future series have
360 rows starting 2041-01, with the first valid SPEI-12 value in 2041-12
(349 valid months), because the 12-month accumulation restarts at the
beginning of each block.

---

## 4. Hazard definitions

Hazards are never combined into a single score; each is reported, classified
and aggregated independently (Section 5).

### 4.1 H1 -- Extreme heat (thermal plants; hydro context; solar in SI)

Annual count of days with daily maximum temperature at or above 35 degC and
40 degC:

TX35 = (1/30) sum_y sum_d 1[TX_{y,d} >= 35 degC], and analogously TX40.

The change metric is a difference, dTX35 = TX35_future - TX35_baseline
(days/yr), rather than a ratio, because baselines are zero in many cells.
TX35/TX40 are indices published in the IPCC AR6 Interactive Atlas and are
used here as indicators of cooling-relevant heat, not as operating limits
(tier 3). The headline change class is dTX35 >= 30 days/yr (about one
additional month of such days), tested on a grid of 10/20/30/40/50/60/80/100
days (O17, closed, D87). TX40 is tested on its own grid (O27, closed). A
baseline-relative heat threshold -- days above each cell's own baseline 95th
percentile of tasmax, as a robustness check that results do not depend on
the absolute 35/40 degC cuts -- is DONE at cell/GCM scope: 967 cells, 5
GCMs, baseline mean identical across GCMs (18.27 days/yr, mechanical by
construction), future diverges more under the relative cut (SSP5-8.5:
91.68-189.50 days/yr across GCMs, median threshold 34.4-34.7 degC, as low as
~25 degC in some cells) (TH1, C60, D98). This result is not GW-weighted and
not directly comparable to the H1 change-lens headline; fleet-level
aggregation of TH1 remains open (O39).

### 4.2 H2 -- Drought (hydro at catchment scale; water-dependent thermal at cell scale)

Standardized Precipitation Evapotranspiration Index at 12-month accumulation
(SPEI-12), with potential evapotranspiration from Hargreaves-Samani:

PET_d = 0.0023 x 0.408 x Ra_d x (Tbar_d + 17.8) x (TX_d - TN_d)^0.5,
Tbar_d = (TX_d + TN_d)/2

where Ra is extraterrestrial radiation (MJ m^-2 d^-1; FAO-56, Eq. 21) and
0.408 converts to mm/d. Monthly water balance D_m = P_m - PET_m is
accumulated over 12 months (3 months for SPEI-3, additional for
run-of-river plants). The three-parameter log-logistic distribution is fit
by unbiased probability-weighted moments (PWM; Vicente-Serrano et al. 2010)
on each series' own 1985-2014 baseline, never mixed across plants, cells or
models; where PWM does not converge, a Pearson Type III maximum-likelihood
fit is used instead (Bobee and Robitaille 1977; full fitting-method note in
Appendix B). SPEI-12 is fit once per (plant/cell, model) series on all 360
baseline months together, without a calendar-month split, because a
12-month accumulation already removes essentially all seasonal signal
(verified: mean standardized SPEI-12 by calendar month within +/-0.01 of
zero in every month). SPEI-3 keeps a calendar-month fit, widened with a
+/-1 adjacent-month window across the 30 baseline years (n=90), since a
3-month accumulation retains more seasonal structure. Values are clipped to
[-3, 3].

Severe drought frequency is F_D = fraction of months with SPEI-12 <= -1.5,
close to 6.7% in the baseline by construction. Because the distribution is
calibrated on each series' own baseline, the baseline F_D is nearly fixed by
design rather than a free draw of natural variability: across the
hydro-BRA catchment pool (1,110 series = 222 plants x 5 GCMs), baseline F_D
has mean 6.75%, sd 1.23, min 2.50, max 11.11 (nominal 6.68%), and the two
halves of the baseline series are strongly anti-correlated (r = -0.797).
The log-logistic fit is used for 687 of the 1,110 series (mean 6.48%, sd
1.12); the Pearson III fallback for the remaining 423 (mean 7.21%, sd 1.26).
This self-calibration property motivates the emulated null described in
Section 6.

The change metric is R_D = F_D,future / F_D,baseline; the headline change
class is R_D >= 2 (severe drought at least twice as frequent in the future
as in the baseline), tested at 1.5 and 3. R_D is left undefined, and
reported as its own category, whenever the baseline F_D is exactly zero
(rare by construction: 0 of 6,660 unit-level rows in the W4b run, Section
6).

Hydro plants are evaluated at catchment scale; water-dependent thermal
plants at cell scale. The thermal null uses cell-scale pools of two sizes: 1,710
series (342 cells x 5 GCMs) in W4g/W4r, built from the unit-level population
of plant_units, and 1,705 series (341 cells x 5 GCMs) in the W4c null behind Fig 4,
built from the plant-level class (5 plants whose plant-level class is air-only
although some of their units are water-dependent add one cell; D138).
Run-of-river plants additionally receive SPEI-3 at catchment scale. A
SPI-12 (precipitation only, ignoring atmospheric demand) comparison against
SPEI-12 under the same classes is planned (W4c, O18) to isolate the
contribution of the Hargreaves PET formulation; SPI-12 is already available
in spei.parquet. A Penman-Monteith PET formulation is deferred: it needs
wind, radiation and humidity at daily scale, and availability of these
variables in the ISIMIP3b input has not been verified.

### 4.3 H3 -- Removed

The WRI Aqueduct chronic water-stress hazard (H3) was cut from the project (D161). H4 below keeps its number.

### 4.4 H4 -- Extreme precipitation (Supplementary Information, all fleets)

Wet-day 95th percentile (days >= 1 mm) estimated on the baseline per cell
and model; the change metric is the ratio of exceedance frequency (baseline
5% of wet days by construction) and the percentage change in mean annual
Rx5day. Reported as a change in flood-forcing precipitation, not as flood
risk.

### 4.5 Solar PV (Supplementary Information)

Peak-hour temperature loss L = gamma x max(0, TX + 31.25 - 25), with
gamma = 0.4%/degC (typical crystalline silicon) and 31.25 degC the
cell-to-air difference implied by NOCT = 45 degC at 1000 W/m^2. Because L is
linear in TX above the threshold, delta-L mainly reflects warming; it is
included only to document that heat-driven PV losses are small relative to
thermal and hydro hazards, not as a finding in itself.

### 4.6 Excluded hazards

Extreme wind is excluded: 10 m gusts are not comparable with IEC 61400-1
design winds (50-year, 10-minute reference speeds of 50, 42.5 and 37.5 m/s
at hub height for classes I-III, rarely approached outside tropical cyclone
tracks); confidence in projected extreme wind change is low in IPCC AR6;
and GCM resolution does not capture the relevant extremes. Riverine and
coastal flooding, sea-level rise and wildfire are outside the scope of this
article.

---

## 5. Exposure metric, lenses and classes

For country c, technology t, hazard h, scenario s and model k, capacity
exposure is

E_{c,t,h,s,k} = sum_{i in (c,t)} Cap_i x 1[Delta_{i,h,s,k} >= tau_h] /
sum_{i in (c,t)} Cap_i,

reported both as a share and in GW. Ensemble results are the median across
the 5 models with the full model range; model agreement tables report k =
1, 3 and 5 of 5 GCMs exposed, replacing an earlier ">=4 of 5 same sign" rule
that was never implemented (O31, closed: agreement means k of 5
GCMs sharing the same sign in a contrast, e.g. future vs.
baseline).

Two lenses are reported for every hazard, and neither replaces the other:
- Change lens (headline): dTX35 >= 30 d/yr; R_D >= 2. Question: how much
  does it worsen relative to the baseline?
- Level lens: TX35 future (days/yr); F_D future (% months SPEI-12 <=
  -1.5). Question: how severe is the 2041-2070 climate at the plant? A
  delta alone ignores the level, so both are always shown side by side.

Heat level classes (O28, closed C45). Exclusive bins of TX35 future
(days/yr): low < 10; medium 10 to < 30; high 30 to < 60; extreme >= 60.
Baseline uses the same cuts, reported next to the future class (class
shift). Labels are conventions with no physical basis (tier 3); cuts are
fixed by calendar anchors before seeing the future result, except the upper
cut (60 d), chosen after seeing the distribution and justified only by the
anchor and the O17 grid -- flagged for the sensitivity table (Section 9).
Change classes (secondary): dTX35 < 10, 10 to < 20, 20 to < 30, >= 30. Per
(unit, GCM, scenario) the class comes from that GCM's own value; GW per
class is computed per GCM, then summarised as min/median/max across the 5
GCMs and k of 5; maps show the class of the per-cell median with the number
of GCMs agreeing.

Drought level classes (O29, closed; cell-scale null pool adopted for
thermal). F_D future against the null distribution of no climate change:
low <= p50; medium p50-p90; high p90-p99; extreme > p99 of the null (SPEI
<= -1.5). "Extreme" means natural variability alone rarely produces that
F_D; it is not a probability of impact, and because units are compared
one-by-one against a marginal null while being spatially correlated, the GW
share above a percentile is not binomially distributed. Change classes: R_D
< 1.5, 1.5 to < 2, 2 to < 3, >= 3, each reported with its own null rate
(Section 6). The baseline-to-future class migration is descriptive only,
since the baseline is conditioned on the fit and the future is not; the
canonical drought lens is F_D future against the null, not the migration.

---

## 6. The null model of internal variability (O34, D90)

Because SPEI's own-baseline calibration makes the baseline F_D nearly fixed
by construction (Section 4.2), the baseline cannot serve as a free draw of
natural variability. Drought exposure is instead always reported against an
explicit null of internal climate variability, estimated three different
ways, with NO canonical choice among them (D90):

1. Free null (W4a/W4g, DONE). Block bootstrap (12-month blocks; 24/36/60-
   month and AR(1) as sensitivities) drawing baseline and future from
   different series of the 1,110-series pool, with no refit. At the
   production point (SPEI <= -1.5, 12-month blocks, N=2,000, seed 23):
   18.88% of series reach R_D >= 2 (1,991 of 2,000 with R_D defined); a
   white-noise lower reference gives 1.80%. Block-length sensitivity (null
   pct_rd_ge2 by block length 12/24/36/60 months): 18.88 / 19.36 / 21.87 /
   20.75%, scenario-invariant by construction. The rate is not monotonic in
   block length -- block60 (20.75%) falls below block36 (21.87%) --
   consistent with only 6 blocks being drawn per 360-month series at that
   length, which may not resample meaningfully (D83; confirmed in W4b,
   D102). An AR(1) variant is treated as an informative, not abort-on-fail,
   soft check: phi estimated from the full 1,110-series pool gives 27.58%,
   different from a fixed-phi reference (phi = 0.9291, 26.12%, estimated on
   a 200-series sample in an earlier audit) -- two different phi
   estimations of the same quantity, reported side by side. This free null
   ignores the 30-year parameter-estimation error and draws baseline and
   future from different series, whereas the real data pairs them within
   the same plant and GCM.

2. Emulated null, variant "year" (craei.hazards.null_emulator, DONE). One
   series of the pool per draw; the water-balance deficit D is resampled in
   whole calendar years; a fresh 12-month accumulation and distribution
   refit is computed on the resampled 360 baseline months with the
   production estimator; baseline and future are standardized with the
   same refitted parameters, and F_D uses the same denominators as the
   real data.

3. Emulated null, variant "anystart": identical, but using 12-month blocks
   starting at any month rather than whole calendar years.

Emulator fidelity (DONE). Refitting the real D of all 1,110 series
reproduces the stored SPEI-12 exactly: 0 fit failures, identical
distribution label (log-logistic vs Pearson III) in all 1,110 series,
maximum |z - stored| = 7.77e-05 for |SPEI| < 3 (tolerance 1e-3), maximum
|dF_D| = 0.0000 pp (tolerance 0.01). A fixed-abort check script enforces
this before any emulator output is used.

Validity rule (fixed before running). The emulated baseline F_D must
reproduce the real one within |delta sd| <= 0.20 and |delta corr(halves)|
<= 0.10 (real: sd 1.23, r = -0.797). At n = 2,000 per variant: year gives sd
1.42, r = -0.723 (PASS); anystart gives sd 1.06, r = -0.732 (PASS); the real
value lies between the two. An earlier n = 150 pilot failed both (standard
error of sd ~0.09 then, ~0.02 now).

Per-GCM validation (DONE, diagnostic). Applying the same rule separately
per GCM (1,000 draws per GCM/variant against that GCM's own 222-series real
value) shows neither variant passes in every GCM:

| GCM | real (sd / corr) | year (sd / corr) | anystart (sd / corr) |
|---|---|---|---|
| GFDL-ESM4 | 1.45 / -0.651 | 1.39 / -0.745 PASS | 1.09 / -0.766 FAIL |
| IPSL-CM6A-LR | 1.32 / -0.723 | 1.47 / -0.704 PASS | 1.04 / -0.692 FAIL |
| MPI-ESM1-2-HR | 0.85 / -0.864 | 1.35 / -0.736 FAIL | 1.00 / -0.758 FAIL |
| MRI-ESM2-0 | 1.36 / -0.715 | 1.41 / -0.748 PASS | 1.10 / -0.726 FAIL |
| UKESM1-0-LL | 1.01 / -0.810 | 1.39 / -0.724 FAIL | 1.07 / -0.737 PASS |

year passes 3 of 5 GCMs, anystart 1 of 5, and MPI fails both; the pooled
PASS (real sd 1.23, between the two variants) may partly reflect mixing
GCMs with different real dispersion, which was not tested directly. Margins
are narrow in two cases (GFDL year corr gap 0.094 against the 0.10 limit;
MPI anystart corr gap 0.106, just over), and the real per-GCM sd comes from
only 222 spatially correlated plants, so its own sampling error -- not
measured -- is likely larger than nominal.

Stationarity and trend. The nulls assume a stationary climate, but the
real GCM baselines carry their own trend: F_D second-half-minus-first-half
is +4.95 (GFDL), +4.66 (IPSL), -4.55 (MPI), +2.96 (MRI), -0.27 pp (UKESM),
mean +1.55 pp, against ~0 for both emulated variants. The lag-1
autocorrelation of annual D is close to zero (0.044; 0.005 detrended), so
persistence is not what the emulators are failing to reproduce -- it is the
trend. UKESM, whose real trend is near zero, still fails the year sd check
(1.39 vs 1.01), so the trend alone does not fully explain the sd gap
(series-level trends may cancel in the pooled mean; not tested further).

Preliminary outputs (n = 2,000 per variant; final run needs 20,000,
pending). F_D future p99: year 25.5%, anystart 19.2%, free 16.11%. R_D >=
2: 17.3% / 8.6% / 18.06%. R_D >= 3: 4.2% / 1.0% / 8.10%. The three nulls
differ substantially, confirming that none is canonical.

Reporting rule. Every drought result is shown under all three nulls; a
conclusion enters the main text only if it holds under all three, otherwise
it is reported as a range. R_D is always descriptive, shown with the
null-rate range, never as a significance test. Bounds behave as expected
qualitatively: AR(1) (soft reference) gives a lower excess-over-null than
block12, since its null rate is higher (27.58%); white noise gives the
widest excess, since its null rate is lowest (1.80%) (confirmed directly in
the W4b excess table, D102).

Production excess-over-null result (W4b, DONE, D102). Hydro BRA, Itaipu b
(Brazilian share, headline) and Itaipu a (whole asset, sensitivity), at the
production point (SPEI <= -1.5, R_D >= 2.0). Headline (hydro operating,
Itaipu b, block12, median excess_pp over 5 GCMs), SSP1-2.6/3-7.0/5-8.5:
+40.75 / +43.20 / +53.94 pp (null 18.88%; observed median
59.63/62.09/72.83%). Itaipu a gives a close result (+36.94/+39.24/+55.68
pp), as expected since only the capacity weight differs between the two
Itaipu versions. R_D is undefined for 0 of 6,660 unit-level rows (194 hydro
plants per fleet x Itaipu group).

---

## 7. Co-located exposure (D88, D89)

Spatial coincidence of both hazards at the same plant location, never
simultaneity in time and never called a "compound event". Units considered
are water-dependent thermal (cell scale) and hydro (catchment-scale SPEI
plus plant-cell TX35); air-only thermal and solar are not included. Per GCM
and scenario, a 4x4 cross-tab (heat level class x drought level class) is
built in GW, with the headline being extreme-in-both and a sensitivity of
high-or-extreme-in-both; the same GCM is used for both hazards in a given
cell of the cross-tab, and results are reported as min/median/max and k of
5. Because the drought classes depend on which null is used (Section 6),
the cross-tab is produced under each of the three nulls. Marginal totals
are required to equal the independently computed heat (Section 5) and
drought class totals; the production script aborts otherwise. No index, no
weights and no ranking are built from the cross-tab; individual hazards are
always presented first. Whether ISIMIP3BASD preserves the real
heat-rainfall dependence structure of the underlying GCM has not been
verified (O30), so temporal coincidence (years with both hazards present)
is not currently reported.

National 4x4 cross-tab results (W4h, D97, C59) exist; the extreme-by-
extreme headline (CO2) was transcribed into Appendix D in C67/D105 as a
percentage GW share (not absolute GW), by null variant. The full 4x4
matrix (CO1) remains untranscribed beyond that one cell (TO BE DEFINED,
bookkeeping only -- the data exists in w4h_coexposure.csv). The
high-or-extreme-in-both sensitivity (CO3) is NOT available as a valid
number: D97's own console output for this cell summed four already-
computed medians, which D97 itself flags as invalid because the median is
not additive (D80); this was never written to a CSV, and the correct
calculation (collapsing raw per-GCM values across the four cells before
taking a single median) is pending with no id assigned. No CO3 figure
should be cited until that calculation exists.

State and macro-region breakdown (M10, W3h, DONE). Units are assigned to
Natural Earth admin1 polygons (fields name, postal, region) by spatial
join, with points outside any polygon assigned to the nearest polygon and
the fallback count reported (craei.geo.state_assignment). For the heat-only
state summary (ST1, C62, D99): 1,122 rows, 19 of 6,926 plants (0.27%) via
nearest-polygon fallback; both capacity-parity and pre-median
national-sum-parity checks passed at 0.00e+00 difference. Headline
(all_thermal, operating, SSP5-8.5, extreme class): Sao Paulo, Maranhao and
Mato Grosso do Sul lead (2.88-2.89 GW median), preliminary. For the
state-level co-exposure summary (ST2, C63, D100): 2,952 rows, 921 plants
(hydro + thermal_water_dependent), 3 nearest-polygon fallbacks; three parity
checks (capacity, pre-median state-sum, and cross-check against the national
W4h cross-tab) all passed at 0.00e+00-order differences (max 7.11e-15). ST2
reports its own high-or-extreme-in-both quantity as the median of a single
combined flag, which is NOT the same number as W4h's own sum-of-four-medians
definition of the same label (medians are not additive); this distinction
is documented, not reconciled, since both are internally consistent within
their own tables. Headline (extreme x extreme, operating, SSP5-8.5,
block12): Para leads in hydro (22.35 GW median), followed by Rondonia,
Parana, Bahia and Minas Gerais, preliminary.

---

## 8. Planned versus operating fleet

Reported as a substantive result, not a caveat.

Change lens (paired planned-minus-operating, percentage points of GW with
dTX35 >= 30 d/yr; SSP1-2.6/3-7.0/5-8.5): -7.16 / -0.12 / +1.35, with every
cell-bootstrap interval including 0.

Level lens (share of GW in the extreme heat class, median [min-max]):
operating 23.8 [17.7-33.1] / 30.6 [26.6-52.9] / 32.4 [31.2-75.9];
planned_all 14.3 [1.6-34.7] / 24.1 [20.1-61.8] / 30.0 [20.6-74.3]. Ranges
overlap in every scenario.

Taken together, no consistent difference in exposure between planned and
operating capacity is found under the change lens (GW weighting); under the
level lens, the planned share in the extreme class is lower in SSP1-2.6 and
SSP3-7.0 and similar in SSP5-8.5, again with overlapping ranges. This is not
read as evidence that fleet expansion "locks in" or "reduces" exposure.

Weighting sensitivity (W3f-7, DONE, D101) -- a finding that changes this
reading. Repeating the change-lens contrast under TX40 (instead of TX35)
and under plant-count weighting (instead of GW weighting) shows the
GW-weighted result above does NOT generalize. Under GW weight (the
reference above), the median contrast is near zero with n_planned_ge 1-2 of
5 GCMs -- "no consistent difference". Under plant-count weight, the same
hazard and threshold grid give a median contrast that is consistently
POSITIVE in all three scenarios (+12.07 / +7.98 / +9.87 pp,
SSP1-2.6/3-7.0/5-8.5; n_planned_ge 4-5 of 5 GCMs). The planned fleet is
exposed more than the operating fleet when plants are weighted equally
rather than by capacity -- i.e. the planned fleet's exposure is
concentrated in a larger number of smaller plants. This is the clearest
sign-reversal found so far across any single-choice sensitivity test and is
flagged for explicit treatment in the sensitivity table (Section 9) and in
the article text, not only archived as a technical note.

---

## 9. Aggregation, uncertainty and sensitivity

GW is computed per class per GCM, then summarised as min/median/max and k
of 5 (k = 1, 3, 5 of 5 GCMs exposed; "agreement" is defined as k
of 5 GCMs sharing the same sign in a contrast; closed under
O31). Ranges are structural (the spread across 5 deterministic GCM
runs), not confidence intervals (D85). Cell bootstrap (currently n_boot =
2,000; a final run at n_boot = 5,000 for the W3d and W3f-3 tables is
pending) reports percentiles only when a bucket has >= 10 cells and zero
NaN fraction, otherwise results stay descriptive (O25). Every hydro
headline is reported beside a leave-one-out of the 5 largest plants (Itaipu
14,000 MW whole-asset, Belo Monte 11,233, Tucurui 8,535, Jirau 3,750, Santo
Antonio 3,568, Ilha Solteira 3,444 MW; O19, pending). A 7-set GCM-exclusion
sensitivity is DONE for the heat axis; any statement framed as "GCM
sensitivity" still rests on the unverified claim in Section 3 (O33).

A single sensitivity table (W5, PLANNED) will report, for each discrete
methodological choice, the headline value, the alternative value, the delta
in percentage points, and the planned-vs-operating contrast recomputed
under that same choice, flagged for sign change, fuel-order change,
non-overlapping ranges, or a bootstrap interval crossing zero. The families
to be covered: heat threshold grid, TX40, the baseline-relative heat
threshold (TH1), planned-fleet definition, capacity vs plant-count
weighting, water-dependent vs air-only thermal, GCM exclusion, bootstrap
sample size, Itaipu a vs b, SPEI-3 vs SPEI-12, SPI vs SPEI, the SPEI drought
threshold, the R_D threshold, null type and block length (including the two
emulated variants), the heat-class cut values, and the drought-null
percentiles. Out of scope for W5: the 15-day heat grid point (removed with
O17's closure) and the coastal buffer (H3 removed, D161).

Two findings must be surfaced as flagged rows in W5, not buried among
families with a near-zero effect:

- Weighting reverses the planned-vs-operating sign (Section 8, W3f-7,
  D101): GW weighting shows no consistent difference; plant-count weighting
  shows a consistent, positive difference in all three scenarios.
- Block length is not monotonic in the drought null (Section 6, W4b,
  D102): the null rate falls from block12 (18.88%) to block36 (21.87%) as
  D83's persistence-breaking hypothesis predicts, then partially recovers
  at block60 (20.75%), a result read as a small-sample artifact of only 6
  blocks per 360-month series rather than evidence against the hypothesis.
  W5 must report all four block lengths, not only 12 vs 36.
---

## 10. Validation

National-scale validation against the Brazilian system operator's (ONS)
natural energy inflow (ENA) is DONE: Spearman rho = 0.361, 95% CI
[0.027, 0.811], n = 20 years (supplementary, D73). The correlation is weak
and reported as such. Subsystem-level validation (North, Northeast, South,
Southeast) is suspended for the current article version: no official
plant-to-subsystem mapping source was found (D62).

Extended validation (module W8, scheduled after Section 7 closes;
underlying data availability not yet verified) is DEFERRED:
(a) a monthly-resolution ENA-vs-SPEI-12 comparison with block bootstrap
correcting for autocorrelation, giving more data points than the annual
series above, at the cost of reduced independence between points;
(b) a distributional comparison of cell-level TX35 climatology against
INMET station records -- distributional rather than year-by-year, because
GCM simulation years do not correspond to real calendar years; W5E5 is
itself derived from ERA5, so comparing the bias-adjustment reference
against ERA5 would not be an independent check;
(c) generation-based consistency checks (Appendix F, item B1).

The constraint that GCM years are not synchronized with real calendar years
applies throughout: any validation must compare either the observed-forcing
index (SPEI computed from W5E5) against observed records, or climatological
distributions against station data, never GCM output against observation
year-by-year.

Portugal (REN hydro productivity index) and India validation work was
carried out under an earlier three-country design and is not part of the
Brazil-only scope adopted in D71. The methodology (REN DataHub acquisition,
monthly cross-validation against APA 2018 Tabela 7, the unresolved annual
REN-ERSE aggregation gap, DGEG generation as an auxiliary check) and its
results (D59-D61, O10, O11) are preserved via the archive pointer in
Appendix G and are not reproduced in the current scope.

---

## 11. What is not claimed

This article does not claim: impact, vulnerability or generation loss;
probabilities of any kind; confidence intervals derived from the 5-GCM
range (which is a structural spread, not a sampling distribution);
harvest-window effects for bioenergy; a composite exposure index combining
heat and drought; findings for solar PV or wind beyond the documentation in
Sections 4.5 and 4.6; flood risk from the H4 extreme-precipitation
indicator; results for countries other than Brazil; or temporal (as
opposed to spatial) coincidence of heat and drought hazards.

---

## 12. X1: Penman-Monteith SPEI, SRI and the range of four indicators (D176, D177, D178)

Status: DONE (built, gated and reexecuted in D:; results in docs/extension/X1_RESULTS.md). Evidence tier 3 for every assumption below unless stated.

### 12.1 FAO-56 Penman-Monteith reference evapotranspiration

SPEI-PM replaces the Hargreaves-Samani PET (Section 4) by the FAO-56 Penman-Monteith ETo of [ALLEN1998] (equation numbers below are those of the source). Daily ETo (mm d-1) is Eq. 6, with Delta (Eq. 13), the psychrometric constant (Eq. 8 with the pressure of Eq. 7), Tmean = (Tmax + Tmin)/2 (Eq. 9), e0(T) (Eq. 11), es as the mean of e0(Tmax) and e0(Tmin) (Eq. 12), ea from the daily mean relative humidity (Eq. 19), Ra (Eq. 21 to 25, `pet.extraterrestrial_radiation`), Rso = (0.75 + 2e-5 z) Ra (Eq. 37), Rns = (1 - albedo) Rs (Eq. 38), Rnl (Eq. 39), Rn = Rns - Rnl (Eq. 40) and the 2 m wind speed (Eq. 47). Code: `craei.hazards.pet.penman_monteith_pet`. Monthly ETo is the sum of the daily values; negative values are truncated at zero and Tmin is limited to Tmax, as in the Hargreaves-Samani path.

Inputs: the ISIMIP3b GCM series bias-adjusted to W5E5 (tasmax, tasmin, rsds, sfcwind, hurs; 5 GCMs, historical and three SSPs). Atmospheric W5E5 itself holds only pr, tasmax and tasmin in the scope, so the PM is computed on the GCM series only (D176 a). Precipitation is the one of the Hargreaves-Samani balance, not recomputed.

Assumptions not present in the files (config/params.yaml, tier 3, D176): wind height 10 m, converted to 2 m by Eq. 47 (the height is not verifiable in the files); altitude fixed at 500 m for every cell (pressure and Rso), with sensitivity at 0 and 1,000 m (the PM/HS ratio of Brazil changes by 0.01 per 500 m); albedo 0.23; soil heat flux G = 0 at the daily step; ea from the daily mean humidity instead of RHmax and RHmin; Rs from rsds (W m-2 times 0.0864); net longwave radiation estimated by Eq. 39 because rlds is not available.

Verification (gate G1): every equation is tested against values computed independently with scalar `math` code (tests/test_hazards_pm.py), and the core reproduces the printed values of FAO-56 Example 18 (Uccle, 6 July; Tmax 21.5, Tmin 12.3, wind 2.78 m/s at 10 m, 50.80 N, 100 m, day 187) with the example's ea and Rs: ETo 3.880 against 3.88 mm d-1 (tolerance 0.03), Rn 13.28 MJ m-2 d-1 (0.05), Delta 0.122 and gamma 0.0666 (0.001) (tests/test_hazards_pm_fao56_example18.py).

### 12.2 PM against Hargreaves-Samani

On the fleet cells (1,993), 1985-2014, 5 GCMs, z = 500 m, the PM/HS ratio of monthly ETo is 0.80 (January and February) to 0.94 (August) for Brazil, 0.86 for the year; by macro-region the annual ratio is 0.80 (North), 0.82 (Center-West), 0.85 (South), 0.87 (Southeast) and 1.00 (Northeast, above 1 from June to October). The ratio is a climatological level; it does not measure the effect on the index, which depends on the distribution of the monthly balance.

### 12.3 SPEI-PM-12

D = P - PET_PM per month; hydro catchments weight-average the cells with the same weights as the HS balance; thermal series are the cells of the water-dependent plants. SPEI-PM-12 is fitted once per (series, GCM) on 1985-2014 with the procedure of SPEI-12 (Appendix B: log-logistic PWM with the Pearson III fallback), truncated at +/-3. Pools: 224 hydro catchments and 342 thermal cells times 5 GCMs. The Pearson III fallback is used in 42.41% (hydro) and 36.20% (thermal) of the series.

### 12.4 SRI-12

qtot (kg m-2 s-1, ISIMIP3b monthly, 4 water models: cwatm, h08, miroc-integ-land, watergap2-2e, calendars `standard`, `proleptic_gregorian` and `365_day`) becomes mm per month with the seconds of each month in the calendar of the model; the period is cut by integer year and month (baseline 1984-2014 with the extra year that feeds the accumulation, future 2041-2070). Hydro: area-weighted mean of qtot over the cells of the basin with the weights of `catchment_weights.parquet`, renormalized over valid cells, the plant excluded only if every cell is NaN (D176 e). Thermal: the cell of the plant. The 12-month accumulation is fitted once per series on 1985-2014. Zeros of the baseline accumulation were counted before the choice: none in 403,200 (catchment) and 615,600 (cell) values per water model, so the fit is the gamma of SPI-12; the mixture of a zero mass p0 with a gamma is used only if zeros appear (D176 e). The index has 20 members (5 GCMs x 4 water models, D176 f). The GCM indicator is the median over the 4 water models, taken on the observed shares and, in each draw, on the null shares; the median of the 5 GCMs follows as for the other indicators (verdict W1, D178). The excess computed per member and then taken as the median over water models (`excess_member_median_pp`, 0.85 to 2.87 pp lower) is kept as a sensitivity for the supplementary information, and the spread between water models is reported separately.

### 12.5 Fleet null and the range of the four indicators

The test is the fleet null of Section 6 (D167 to D170) applied unchanged to SPEI-PM and SRI-12: threshold <= -1.5, R_D >= 2, operating hydro (Itaipu b) and water-dependent thermal fleets, windows 360 (1985-2014) and 349 (Dec/2041-Dec/2070), capacity-weighted share, 12-month block bootstrap with one block index for all sites, 5,000 draws, median of 5 GCMs per draw, a cell distinguishable when the observed share exceeds the 97.5th percentile of the null. SPEI-HS (SPEI-12) and SPI-12 are the existing rows. The hydro result is the range of the four indicators (D177); the excess over the null (pp, median of 5 GCMs) ranges, per fleet and SSP, between the two values below:

| Fleet | SSP | Minimum | Maximum |
|---|---|---|---|
| Hydro | ssp126 | 11.09 (SRI-12) | 57.06 (SPEI-PM) |
| Hydro | ssp370 | 3.28 (SRI-12) | 55.71 (SPEI-PM) |
| Hydro | ssp585 | 46.26 (SPI-12) | 72.72 (SPEI-PM) |
| Thermal | ssp126 | 3.55 (SPI-12) | 32.21 (SPEI-PM) |
| Thermal | ssp370 | 10.44 (SPI-12) | 38.56 (SPEI-PM) |
| Thermal | ssp585 | 32.58 (SPI-12) | 65.30 (SPEI-PM) |

The framing of the article is not decided here: the hydro result depends on the indicator, and X6 (Section 14) decides whether a validated physical indicator exists for hydro; the decision is deferred until after X6 (verdict W2, D178, O60).

### 12.6 Gates and their values

G1 equations against independent values and Example 18 (all pass). G2 PM/HS ratio against the audit table (difference 0.000, limit 0.01) and monthly PM and HS against the scratch computation (3.8e-15 and 2.1e-7, limit 1e-4 relative). G3 baseline mean and standard deviation per series, |mean| <= 0.05 and |sd - 1| <= 0.10 in at least 95% of the series: SPEI-PM 100% (hydro and thermal), SRI-12 100% (hydro) and 99.77% (thermal); no NaN outside the accumulation start. G4 the stored SPEI-12 and SPI-12 file is byte-identical to the reference frozen before the build. G5 calendar seconds (28 and 29 February, `365_day`) and the integer year and month filter. Reexecution in D: 0 divergent files in 23 (sha256).

### 12.7 SRI-12 under a consistent socio-economic forcing (D191)

Status: EXECUTED on 2026-11-16 (command 30); the variant, the water models, the draws and the seeds were recorded in `docs/extension/X1B_PRERUN.txt` before any result (digest of the `x1b_*` keys of `config/params.yaml`). No published X1 result is replaced.

- **I1 variant.** `soc_variant` in the qtot reader of `x1_sri.py` (D189 H7): `default` is the published content (histsoc baseline, 2015soc future, 4 water models); `consistent` reads the historical 2015soc qtot of CRAEI_isimip (set b1_hist2015soc, only with COMPLETE.json and a verified sha256) plus the 2015soc SSP files of the tree, for h08, miroc-integ-land and watergap2-2e (CWatM has no 2015soc historical file). The SRI-12 is recomputed with the fit, windows and distribution of 12.4.
- **I2 contrast.** The primary restricted to the same 3 water models (SRI-12 read unchanged) against the consistent variant; in each case the fleet null of 12.5 is recomputed with the same water models and the same variant (5,000 draws, windows of D173, GCM indicator = median over the 3 water models, median of the 5 GCMs).
- **I3 output.** Hydro excess in percentage points over the null, median of the 5 GCMs, range across GCMs, by water model, by SSP, and the difference between variants; tables `x1b_excess`, `x1b_by_model`, `x1b_contrast` (the thermal fleet is reported beside). **I4.** Nothing published is replaced. **I5.** Seeds [23, 41, marker, fleet, 3, gcm, water model, 0] with marker 1 for the restricted primary (the one of x1null) and 2 for the consistent variant.

Result (`docs/extension/X1B_RESULTS.md`): hydro SRI-12 excess of 17.9, 8.5 and 38.5 pp (ssp126, ssp370, ssp585) in the restricted primary and 16.9, 22.0 and 41.5 pp in the consistent variant (difference -1.1, +13.5 and +2.9 pp); the h08 rises and the miroc-integ-land falls; the SRI-12 stays the indicator of least excess in hydro under ssp126 and loses that place to the SPI-12 under ssp370 in the consistent variant. Implementation readings are listed in D191.

---

## 13. X2: derating of thermal capacity by ambient temperature (D179)

Status: PRE-REGISTERED on 2026-11-16 before any result; executed the same day (Section 13.1). The range below is fixed and recorded before the run.

Variable: daily tasmax of the air at the plant point; the indicator is the capacity available at the hottest hour of the day, not energy. Daily loss = min(1, a x max(0, T - 15 C)), with a in % per degree C divided by 100; derated GW = capacity x monthly mean of the daily losses.

Coefficient a (% per C; evidence tier in the third column):

| Technology class | a, low to high | Tier | Sources |
|---|---|---|---|
| Gas (combined cycle, gas turbine, open cycle) | 0.165 to 1.0 | 2 | low: calibration with CAISO data in [CPUC2023]; high: [MOHANTY1995] and [SEN2018], both apud [CPUC2023] |
| Steam (coal, steam bioenergy, nuclear, steam oil) | 0.1 to 1.05 | 3 | low: [SIEBER2013], through a secondary summary, original not read; high: steam part of the combined cycle in [SEN2018] apud [CPUC2023] |
| Multi-fuel | 0.1 to 1.05 (union) | 3 | union of the two classes |

The value 1.0 to 2.0 % per C of total capacity is excluded from X2 because it includes shutdowns and overlaps X7. Plausibility anchors, with no role as a gate: [ARRIETA2005] (about 0.45 % per C, derived from 640 to 540 MW between 0 and 35 C; conference version) and [WAN2021] (about 0.75 % per C, derived from -22.6% between 5 and 35 C). Limitation: [MENG2019] observe an effect much smaller than the theoretical one, attributed to cooling of the intake air, so the lower end may not be low enough. Sensitivity: Tmean = (tasmax + tasmin)/2. The range may not be adjusted after seeing results nor calibrated against the ONS natural inflow.


### 13.1 Execution and the author's decisions (D182)

Status: EXECUTED on 2026-11-16. The range of a and T_ref of Section 13 were not changed and were not calibrated with the ONS ENA; they enter `config/params.yaml` (keys `x2_*`) with the tiers above.

| Decision | Content | Source |
|---|---|---|
| Y1 | Bioenergy is class steam (17.292 GW; the GEM has no technology for it) | author's premise, no source, tier 3 |
| Y2 | Internal-combustion engines: a from 0 to 1.05 % per C, reported apart (5.438 GW) | author's premise, no source, tier 3 |
| Y3 | Multi-fuel by the GEM technology; unknown technology (0.802 GW) takes the union 0.1 to 1.05 | classes by [CPUC2023], [SEN2018], [SIEBER2013] as in Section 13; the map GEM label to class is the author's judgement, tier 3 |
| Y4 | Both scopes (water-dependent 39.635 GW, air-only 8.258 GW), by class and by scope | author |
| Y5 | Main hydro-drought indicator SPI-12 (the E1 control channel for the GCMs); range SPEI-HS, SPEI-PM, SRI-12 | E1_spec.md and `e1_hedge.py`; indicators of X1 (D176, [ALLEN1998]) |
| Y6 | E[derate given H] minus E[derate] in GW; paired block bootstrap (12 months, one block index for H and the thermal series, 5,000 draws, 95% percentile) | method of E1 (`craei.exposure.hedge`); author |
| Y7 | 349 valid SPEI-12 months (future 2041-12 to 2070-12; baseline 1985-12 to 2014-12); E1 uses 348 months | author |
| Y8 | Main output is future minus baseline for the same fleet and coefficients; the absolute derating against 15 C is context | author |
| Y9 | Sensitivity Tmean = (tasmax + tasmin)/2 in all outputs | D179 |

Computation. Daily loss min(1, a x max(0, T - 15 C)); while the cap never acts (gate G3: the largest a_high x max(0, T - 15) is 0.393 for tasmax and 0.307 for Tmean over all cells, days, GCMs and scenarios) the monthly mean is linear in a, so the phase stores the monthly mean of max(0, T - 15 C) per GCM, scenario, cell and month (independent of a, cache of D174) and applies the range afterwards. A unit takes the cell of its plant; classes and scopes are assigned per unit. The event of the conditional is H_t above the baseline P90 of the same GCM (E1 variant A), with H_t the capacity share of the Itaipu-b hydro fleet whose index is at most the drought threshold; for the SRI the share is computed per water model and the median of the 4 is taken (as in the fleet null). Plausibility with no gate role: applying the anchors [ARRIETA2005] (0.45 % per C) and [WAN2021] (0.75 % per C), which are for combined cycle, to the whole fleet gives 3.1 and 5.2 GW at the baseline mean excess of 14.5 C, inside the baseline range of the fleet (0.78 to 7.15 GW), so the aggregate is of the same order of magnitude.

---

## 14. X6: validation of an ENA emulator against the ONS record (D180)

Status: PRE-REGISTERED, NOT YET EXECUTED. Written on 2026-11-16 before any result. The form of the emulator is fixed in the X6 audit.

Object: an emulator of the Affluent Natural Energy (ENA) driven by the obsclim gswp3-w5e5 water outputs, validated against the ONS ENA for 2000-2019.

Gates, all to pass (value, series, tier): Pearson r of the anomalies standardized by calendar month >= 0.70 (tier 3, judgement; [MORIASI2015] uses R2 > 0.60, that is r >= 0.775, for the raw series); |PBIAS| <= 15% on the raw series (tier 2, [MORIASI2015], watershed scale); NSE > 0.50 on the raw series (tier 2, [MORIASI2007] and [MORIASI2015]).

Protocol: out-of-sample evaluation only (fit in 2000-2009 and test in 2010-2019, and the reverse; the worse half counts); gates per subsystem (SE/CO, S, NE, N) and per water model; SE/CO is mandatory and, if it fails, X6 does not apply and the SRI stays as the hydro indicator; at least 2 of 4 water models must pass in SE/CO, with the spread among the approved ones as uncertainty; the other subsystems enter only where they pass; confidence intervals by block bootstrap are reported but the decision uses the point value. Sensitivity grid registered in advance, with no power of decision: r in {0.60, 0.70, 0.775}, |PBIAS| in {10, 15, 25}%, NSE in {0.40, 0.50, 0.60}; report how many subsystem x model combinations pass at each level and whether the decision is stable; the gates stay at 0.70, 15% and 0.50.

### 14.1 Author's verdicts before the build (D183)

The form of the emulator is fixed here; the gates of Section 14 do not change.

| Verdict | Content | Source |
|---|---|---|
| V1 | ENA is `ena_bruta_regiao_mwmed` (MWmed by subsystem, monthly mean of the daily files, 240 months by subsystem, 120 in each half) | pending O63 |
| V2 | Primary subsystem map: the ONS file (id_subsistema by plant and by unit) matched to the fleet by name, state and capacity; unmatched plants use the macro-region and the unmatched GW is reported; macro-region as a sensitivity; Itaipu, Madeira, Teles Pires and Tocantins (18.870 GW) marked as uncertain in the fallback; SIN total as a check with no decision power; SE/CO gate mandatory | pending O64 (file in scope, not yet matched) |
| V3 | Emulator E3: ENA of the subsystem on the aggregated qtot, 2 parameters, no lag, fixed a priori; E1 (on dis) as a sensitivity with no decision power. E2 discarded (lags add parameters for the same 120 months); E4 discarded (12 monthly slopes leave 5 to 9 months per parameter in each half); E5 discarded (needs productivity per plant, absent in the repository) | author's premise, no source, tier 3 |
| V4 | Nesting: union of the cells of the catchments of the plants of each subsystem, each cell counted once; overlap between subsystems allowed and reported | author's premise, no source, tier 3 |
| V9 | The obsclim gswp3-w5e5 is histsoc in the 4 water models and is not affected by the baseline-future forcing change of L34 | file names and metadata of `isimip3a_water` |

### 14.2 Execution under the author's decisions Z1 to Z9 (D187)

Status: EXECUTED on 2026-11-16 with the thresholds and the form of the pre-registration; thresholds, form and metric definitions were recorded in `docs/extension/X6_PRERUN.txt` before any metric was computed (digest of the `x6_*` keys of `config/params.yaml`).

- **Z1 form (E3).** ENA_month(subsystem) = a + b x R_month(subsystem); R is the sum, over the union of the catchment cells of the operating hydro plants of the subsystem (each cell once, weighted by the cell area), of the obsclim gswp3-w5e5 qtot converted from kg m-2 s-1 to m3 s-1 (divide by 1,000 kg m-3, multiply by the spherical cell area); no lag; ordinary least squares, 2 parameters per subsystem and water model. Author's premise, no source, tier 3.
- **Z2, Z3 sensitivities.** E1 (dis summed over the distinct output cells, no correction of the cascade double counting), map without Itaipu, map by macro-region; separate tables, no power of decision. Primary map: `x6_subsystem_map.csv` with Itaipu in SE (O66).
- **Z4 ENA.** Monthly mean of the daily `ena_bruta_regiao_mwmed`, 2000 to 2019, 120 months per half, 4 subsystems.
- **Z5a anomaly gate.** Each series (observed and emulated) is standardized by the mean and standard deviation (ddof 1) of each calendar month over the 10 values of the fit half, and r is computed over the 120 test months. Tier 3, author's premise, no source. With E3 and b > 0, r does not depend on a or b (the standardization of a + b x R by its own fit-half climatology is that of R), so the fit matters only for PBIAS and NSE.
- **Z5b raw gates.** PBIAS = 100 x sum(obs - sim) / sum(obs); NSE = 1 - sum((obs - sim)^2) / sum((obs - mean of the observed in the test half)^2); monthly values; the gate uses the absolute PBIAS and the sign is reported. Thresholds r >= 0.70 (tier 3), |PBIAS| <= 15% (tier 2, [MORIASI2015]), NSE > 0.50 (tier 2, [MORIASI2007], [MORIASI2015]). Both directions, the worse counts; SE/CO mandatory and at least 2 of 4 water models must pass in SE/CO.
- **Z6 informatives.** Sensitivity grid of D180 (27 points); 95% percentile CI of r by 12-month block bootstrap in each test half, 5,000 draws, seeds [23, 46, 1, variant, direction, water model, subsystem]; NSE of the standardized anomalies (Z6c); distribution check (mean, standard deviation, seasonal cycle) of the emulated ENA on the historical GCMs 2000 to 2014.
- **Z7 consequence.** If SE/CO fails or fewer than 2 water models pass in SE/CO, the emulator is not validated, no future ENA is produced and the article uses only the drought indicators (O60).
- **Z8 descriptives** (only where validated): percentage change of the mean (2041-2070 against 1985-2014) by subsystem, SSP, water model and GCM with the median of 5 GCMs and the range; change of the frequency of months below the baseline P10 (by calendar month, with the pooled P10 beside it).
- **Z9.** The qtot reader takes `soc_variant` (key `x6_soc_variant`, default: histsoc in the baseline and 2015soc in the future, L34); any other value is refused. Every energy result carries the label "climate plus forcing change".

Result (`docs/extension/X6_RESULTS.md`): the emulator is **not validated**; in SE/CO 1 of the 4 water models passes (h08); no future ENA is produced. Implementation readings are listed in D187.

---

## 15. X7: low-flow trigger for thermal plants with water cooling (D181)

Status: PRE-REGISTERED, NOT YET EXECUTED. Written on 2026-11-16 before any result.

Trigger: monthly discharge (dis) below the 10th percentile of the calendar month of the 1985-2014 baseline at the snapped cell (the cell with the largest mean baseline discharge in the 3 x 3 neighbourhood, with no minimum threshold), tier 3; sensitivity at P5 and P20 in X8. Main output: GW under the trigger per month, independent of any delta. Scaling by delta in {10, 25, 50, 100}% (tier 3): the literature consulted holds no per-plant delta, so the extremes are the envelope and the result is an envelope, never a forecast. Coastal refinement: plants within 25 km of the coast leave the flow trigger (marine cooling), tier 3, sensitivity at 10 and 50 km.

Aggregate plausibility anchors, with no role as a gate: [BARTOS2015] (1.1 to 3.0% of average summer capacity; 7.2 to 8.8% in a decadal drought, vulnerable plants); [VANVLIET2012] (12 to 16% in the US and 13 to 19% in Europe, summer mean, 2040s, once-through or combined cooling); [FORSTER2010] (up to 11.8% of average annual load reduction in a once-through nuclear plant, river temperature up 1 to 5 C).

The ABNT list of the keys in brackets is docs/refs/REFERENCES_ABNT.md.

**Update (D184).** The ONS plant-to-subsystem file was downloaded by code and matched (`x6_subsystem_map.csv`, `src/craei/inventory/ons_map.py`): V2 is operational. 102.092 GW of the 103.450 GW pool are matched, 1.358 GW fall on the macro-region (reported), 13.754 GW change subsystem; Itaipu is not decided (O66); the macro-region stays as the sensitivity of V2. Update D186: Itaipu is in SE in the primary (O66), with a sensitivity without it; the PY record belongs to no subsystem.

### 15.1 Author's verdicts before the build (D183)

| Verdict | Content | Source |
|---|---|---|
| V5 | dis histsoc stays. Fact: baseline (1985-2014) histsoc in the 4 water models; future 2015soc (cwatm: 2015soc-from-histsoc), so human pressure varies in the baseline and is fixed at 2015 in the future. The X7 signal is climate plus a change of forcing and is not attributed to climate alone. X8 sensitivity: P10 of the baseline in 2000-2014 (15 values per calendar month); if the GW under trigger of the future changes materially between the 30-year and the 15-year P10, the result is not read as climate; the level of 'materially' is fixed in the X7 construction command before any result | file names and metadata of `isimip3b_water`; author's premise, no source, tier 3 |
| V6 | Snap 3x3 by member (D181 unchanged); no snap as an X8 sensitivity | author's premise, no source, tier 3 |
| V7 | P10 equal to zero: strict 'below the P10', no plant excluded, GW reported by water model (mean per GCM: 0 cwatm, 1.803 h08, 0.771 miroc-integ-land, 0.124 watergap2-2e); 'at or below the P10' as an X8 sensitivity | author's premise, no source, tier 3 |
| V8 | Coast at 25 km, 10 and 50 km as sensitivity (D181 unchanged). Water-dependent fleet (39.635 GW) within 10, 25 and 50 km: 13.746, 15.546 and 17.594 GW; under the flow trigger: 25.889, 24.089 and 22.041 GW | author's premise, no source, tier 3 (distance by the Natural Earth outline, X6_X7_AUDIT section 7) |
| V9 | Same warning for the SRI-12 of X1 (variable qtot, `scripts/x1_sri.py:43`, 4 water models, baseline histsoc and future 2015soc) and for any future-against-baseline flow indicator | L34 |

### 15.2 Execution under the author's decisions H1 to H9 (D189)

Status: EXECUTED on 2026-11-16; scope, trigger, quantile, deltas, aggregation and CI settings were recorded in `docs/extension/X7_PRERUN.txt` before any result (digest of the `x7_*` keys of `config/params.yaml`).

- **H1 scope.** Operating thermal plants with water-dependent cooling units (39.635 GW, 620 plants) except those within 25 km of the coast (primary; 24.089 GW remain), 10 km (25.889 GW) and 50 km (22.041 GW) as sensitivities; the air-only fleet does not enter. Author's premise, no source, tier 3.
- **H2 trigger.** Monthly dis of the member strictly below the P10 of the calendar month of the member's own 1985-2014 baseline, at the member's own snapped cell (largest mean baseline discharge in the 3 x 3 neighbourhood, no minimum); a P10 of zero never fires and no plant is excluded (GW by water model, V7).
- **H3 quantile.** Linear interpolation, type 7 of [HYNDMAN1996], 30 values per calendar month: exactly 3 of 30 baseline months fire without ties. D181 does not define the method, so there is no divergence.
- **H4 output.** GW under the trigger per month, member and scenario (baseline, ssp126, ssp370, ssp585) and the fraction of the fleet; derating = delta x GW under the trigger, delta in {10, 25, 50, 100}% (tier 3, author's premise: an envelope, never a forecast); the national monthly series is in parquet in `x_dir` (`x7_national_monthly.parquet`) for X3.
- **H5 aggregation.** Median of the 4 water models within each GCM, then the median of the 5 GCMs; range across GCMs and dispersion across water models.
- **H6 CI.** Block bootstrap, 12-month blocks, 5,000 draws, 95% percentile interval, independent indices for the baseline and the future, on the monthly national fraction by GCM; seeds [23, 47, 1, variant, scenario, GCM].
- **H7 forcing.** `soc_variant` in the dis reader (B5): default is histsoc in the baseline and 2015soc in the future with 4 water models (label "climate plus forcing change", L34); consistent is the historical 2015soc of CRAEI_isimip (watergap2-2e, h08, miroc-integ-land) plus the 2015soc future on disk, read only with COMPLETE.json and a verified sha256; contrast: the primary restricted to the same 3 models against the consistent variant.
- **H8 coast.** Natural Earth `ne_10m_coastline` acquired by code (A1 to A5), clipped to the frame of Brazil before projecting (EPSG:5880). **H9.** The X8 sensitivities (P5, P20, no snap, P10 at or below, P10 of 2000-2014) do not run here.

Result (`docs/extension/X7_RESULTS.md`): at 25 km the median GW under the trigger rises from 2.4 GW in the baseline to 3.9, 4.1 and 5.3 GW (ssp126, ssp370, ssp585), 16.4% to 22.2% of the remaining fleet; the forcing contrast changes the magnitude and not the sign of the increment. Implementation readings are listed in D189.

## 16. X3: thermal capacity under the hydro drought, X2 and X7 side by side (D193)

Status: EXECUTED on 2026-11-16 (command 33); the decisions K1 to K9, the windows, the deltas, the scopes, the indicators and the seeds were recorded in `docs/extension/X3_PRERUN.txt` before any metric (digest of the `x3_*` keys of `config/params.yaml`). It is a sensitivity analysis with a delta of tier 3 (the author's premise, no source); no published result is replaced. Candidates C1, C3 and C5 of `docs/extension/X3_AUDIT.md` are implemented; C2 (combined derating by plant and month) is not; C4 is discarded; the Fig 7 question is left to the text phase.

- **K1 H.** Primary SPI-12 (as in E1 and X2); range SPEI-HS, SPEI-PM and SRI-12. The SRI-12 is marked as mechanically coupled to the X7 trigger (same water model); for it the metric is per member (GCM x water model), then the median of the 4 water models per GCM, in the point and in every draw. For the other indicators the H series of the GCM is paired with the X7 series aggregated by GCM (monthly median of the 4 water models).
- **K2 window.** Baseline 1985-12 to 2014-12 and future 2041-12 to 2070-12, 349 months each; the X7 series (360 months) is truncated to it and its P10 of the baseline stays the published one; H is recomputed in the window by the X2 method (event strictly above the P90 of the baseline share of the same GCM).
- **K3 metric.** E[G | H] minus E[G] in GW, the ratio as secondary, in the baseline and in the future and the change future minus baseline, plus P(H); G is the X7 GW under the trigger times delta (10, 25, 50, 100%) and the X2 derated GW (a low and high, tasmax; Tmean as sensitivity). Linear in delta.
- **K4 scope.** Coast 25 km primary, 10 and 50 km sensitivities; X2 on the whole thermal fleet by class and by scope (water-dependent, air-only, total) as in D182.
- **K5 thermal side.** Simple sum of X2 (total, a high, tasmax) and X7 (delta 100%, 25 km) as a series, a ceiling with no treatment of the overlap (the X7 fleet is a subset of the X2 water fleet).
- **K6 hydro side.** Excess (pp) of the 4 X1 indicators divided by 100 and multiplied by 103.450 GW, by SSP, beside the thermal side and never added; no derating factor (X6 negative). **K7.** C4 discarded.
- **K8 CI.** Block bootstrap of 12 months with one index among H, X2 and X7 within a period; baseline and future drawn independently; 5,000 draws; 95% percentile interval; median of the 5 GCMs and range across GCMs. Seeds [23, 43, 1, variant, indicator, scenario, GCM] (SEEDS.md).
- **K9 forcing.** The primary uses the X7 with 4 water models (histsoc to 2015soc); sensitivity with the consistent variant and the restricted 3-model variant on the X7 side only, with H by the SPI-12. **K10.** The coincidence comes from the same precipitation factor and is not called causal amplification; every primary number carries "clima mais mudança de forçamento". **K11.** Fig 7 is left to the text phase.

Result (`docs/extension/X3_RESULTS.md`): see the report; gates G1 to G6 and G8 pass (G1 of the X7 mean is evaluated against the 10 significant digits of the published table).

---

## 17. X8: sensitivities of the X7 trigger and their propagation to the X3 (D195)

Status: EXECUTED on 2026-11-16 (command 36); the settings were recorded in `docs/extension/X8_PRERUN.txt` before any result (digest of the `x8_*` keys of `params.yaml`).

- **Sensitivities.** S1 quantile 5%; S2 quantile 20%; S3 "at or below" the P10 (the zero-flow months fire); S4 own cell without the 3 x 3 snap; S5 P10 of 2000-2014 with the trigger evaluated over 1985-2014. All on the X7 primary (4 water models, histsoc to 2015soc, 25 km, delta 10/25/50/100%).
- **Reading (P2).** Sensitivities are compared by increments (future minus baseline, pp and GW) and ratios, never by levels: the baseline level under the trigger changes by construction with the quantile (expected months of 30: 2, 6, 3, 3 and, for S5, 2 of 15).
- **Materiality (P3).** S5 is material if its median increment (pp, median of 5 GCMs of the monthly national series, median of the 4 models) lies outside the 95% CI of the primary (`x7_ci.csv`, variant 0) in at least one scenario.
- **Propagation.** Each sensitivity goes to the X3 C1 (H by the SPI-12, delta 100%, 25 km, 349-month window, paired block bootstrap K8); seeds `[23, 48, 1, sensitivity, scenario, GCM]` (C1) and `[23, 48, 2, ...]` (CI of the monthly fraction).
- **N1.** E[G_sum | H] is the X2 term plus the X7 term, exact by GCM; the text cites increments and the X7 term, not the absolute value or its ratio to the 24.089 GW fleet.

Result (`docs/extension/X8_RESULTS.md`): gates G1 to G4 and G8 pass; S5 is not material; no published result changes (hash check of the 65 published tables and the parquet).

---

## 18. X5: Pearson III tail of the SPEI fallback (D164, D196)

Status: CLOSED on 2026-11-16 (command 37). The benchmark of `scripts/x5_pearson3_tail.py` (phase `x5`, tables `x5_*.csv`, rule fixed before the run: (i) median difference of F_D <= 1 pp and (ii) the headline excess with Pearson III moves < 1 pp in the 6 cells) stays as it is. Verdict of section 7.1: keep (E). The hybrid log-logistic with the Pearson III fallback stays (D164); the benchmark is not extended to the SPEI-PM or to the SRI-12 (gamma). The x5 phase run (after D172, hydro pool 1,120 series) gives a variation of the headline excess of -1.25 to +2.05 pp (capacity-weighted null) and -1.15 to +1.64 pp (equal weights); the B3 run quoted in D164 (1,110 series) gave -1.31 to +1.89 pp. Criterion (ii) is not met in either run; the fallback stays by the author's decision.

---

## 19. X4: projected ANE of Silva et al. (2022) as context (D196)

Status: CLOSED by the qualitative note (D) on 2026-11-16 (command 37). Rule fixed by the author: directional agreement (A) only if the text or the supplement of Silva et al. (2022) gives a numeric sign of the ANE change for at least 3 of the 4 subsystems in the SSP5-8.5 in 2040-2059 or 2060-2079. The count is 0 of 4 (text only; the supplement is not accessible by an automated GET), so there is no table of agreement and the project side is not computed. The note cites passages with page and section (RESULTS AND DISCUSSION, 'Streamflow and ANE', pp. 331-332; CONCLUSION, p. 333) and states the limits of L39 (scenarios, periods, GCMs, simulated ANE). The paper is context, never validation (X6 stays the validation of the ENA emulator).

---

## 20. X9: seasonality, validation of the GEM fleet and partition of the variance (D197, D198)

Status: EXECUTED on 2026-11-16 (command 39); the definition is the author's (D197 R1, no external source) and the settings were recorded in `docs/extension/X9_PRERUN.txt` before any result (digest of the `x9_*` keys of `params.yaml`). Executes (a), (b) and (c); (d) warming level is dropped (reopens only if a reviewer asks, D199 Y6); (e) reservoir evaporation is left out; no data beyond the EPE. Reference of the registry of the fleet: the ANEEL SIGA (D199 Y1); the benchmark of the partition is the drought indicator (Y2).

- **S1 seasonality.** Calendar-month profiles (12) of the increase (future minus baseline) of the fraction of the fleet under the X7 trigger (25 km), of the X2 derating (total, a high, tasmax) and of their sum (X3 K5, overlap limitation L38); joint H and T events of the E1 (definitions and windows of the E1, series reused) by calendar month; E[G | H] of the X7 by season (DJF, MAM, JJA, SON, southern hemisphere) with the K8 method; H only by season (the 12-month indicators smooth the seasonality). Members: calendar means per member, median of the 4 water models, median of the 5 GCMs. CI: moving blocks of 12 months, one index for the series of the period, 5,000 draws, baseline and future independent, seeds [23, 49, 1, component, scenario, GCM].
- **S2 validation.** The ANEEL tables of the B4 are reproduced with the same values (G1), then the EPE (BEN 2026, base year 2025, and BEN 2025, base year 2024, acquired by code, A1 and A5) and the ONS (CAPACIDADE_GERACAO) are added; hydro, total thermal, thermal by fuel and by subsystem where there is a reference; relative difference by category and date of each source (GEM 2026-08-09); differences above 5% of the reference are flagged (author's premise, tier 3, no power of decision). The EPE documents acquired carry no thermal by fuel nor subsystem.
- **S3 variance.** Sum-of-squares partition of a balanced design (HAWKINS2009), one value per cell, main effects and interactions, the three-way interaction as the residual: (i) excess of the hydro exposure of the X1, GCM (5) x SSP (3) x indicator (4); (ii) increment of GW under the trigger of the X7, GCM (5) x SSP (3) x water model (4); 60 values each; benchmark means the drought indicator.
- **Readings fixed before the run (D198 W1 to W6).** X7 profiles on the published 360-month windows and X2 and the sum on the 349-month window; members aggregated as calendar means before the medians; the events over the 8 pairs of the E1 (operating fleet, variant A); the conditional with the SPI-12 only; the thermal by subsystem by the state of the plant and the ONS subsystem of the state; the residual of the design is the three-way interaction.

Result (`docs/extension/X9_RESULTS.md`): gates G1 to G6 pass (G2 of the X7 against the 10 significant digits of the published table); no published table changes.

---

## Key references

- van Vliet, M.T.H. et al. (2016). Power-generation system vulnerability and
  adaptation to changes in climate and water resources. Nature Climate
  Change.
- Frieler, K. et al. (2021, protocol). ISIMIP3b scenario and forcing
  protocol.
- Lange, S. (2019). Trend-preserving bias adjustment and statistical
  downscaling with ISIMIP3BASD. Geoscientific Model Development.
- Cucchi, M. et al. (2020) and Lange, S. et al. (2021). W5E5 / WFDE5.
- Vicente-Serrano, S.M. et al. (2010). A multiscalar drought index sensitive
  to global warming: SPEI. Journal of Climate.
- Hargreaves, G.H. and Samani, Z.A. (1985). Reference crop evapotranspiration
  from temperature. Applied Engineering in Agriculture.
- Allen, R.G. et al. (1998). FAO Irrigation and Drainage Paper 56.
- Lehner, B. and Grill, G. (2013). HydroSHEDS / HydroBASINS. Hydrological
  Processes.
- Bobee, B. and Robitaille, R. (1977). The use of the Pearson Type III
  distribution for flood frequency analysis. Water Resources Research.
- IEC 61400-1 (Wind energy generation systems, design requirements).
- IPCC AR6 WGI, Chapter 11 and Interactive Atlas.
- Sources of Sections 12 to 15 (X1, X2, X6, X7), in ABNT with citation keys: docs/refs/REFERENCES_ABNT.md.
---

## Appendix A. Technical pipeline

Execution machine, measured: AMD Ryzen 3 PRO 2200G, 4 cores / 4 logical
processors, 6.4 GB RAM total. Project data (data_root, country-cropped
climate files, plants.parquet, etc.) lives on the internal SSD (Samsung
MZNLN128HAHQ, 128 GB); the raw global ISIMIP cache lives on an external USB
HDD (Seagate Basic, 4 TB). This is well below the 8+ cores / 32 GB this
section originally assumed; per-step times below are measured where a
logged run on this machine recorded one, and explicitly marked "not
measured" otherwise.

**Step 1. Plant inventory.** Input: GEM tracker CSV; Natural Earth 10 m
coastline. Processing: filter countries and statuses; aggregate units to
plants; assign technology class and water dependence; compute distance to
coast; flag coastal plants at 2/5/10 km. Output: plants.parquet (plant_uid,
country, fleet, tech_class, water_dependent, hydro_type, capacity_mw, lat,
lon, dist_coast_km). Time: not measured with wall-clock precision.

**Step 2. Climate data acquisition.** Input: ISIMIP repository. Processing:
download bounding-box cutouts for 5 GCMs x {historical, ssp126, ssp370,
ssp585} x {tasmax, tasmin, pr}, keeping files overlapping 1984-2014 and
2041-2070; W5E5 observations 1984-2019 for the same variables. Output:
data/isimip/{model}/{scenario}/{var}_{country}_{decade}.nc;
data/w5e5/{var}_{country}_{decade}.nc; checksum manifest. Time: not a
single measured duration by design (server-queue-dependent).

**Step 3. Spatial mapping.** Input: plants.parquet; HydroBASINS level 6;
one ISIMIP grid template. Processing: nearest land cell per plant; for
hydro, sub-basin containing the plant and upstream set via NEXT_DOWN
traversal; area weights of grid cells intersecting each catchment. Output:
plant_cell.parquet; catchment_weights.parquet. Time: not measured with
wall-clock precision.

**Step 4. Daily temperature and precipitation indices.** Input: ISIMIP
cutouts; unique cells from Step 3. Processing: for each model and period,
per cell: annual TX35, TX40; monthly N35; wet-day P95 (baseline) and
exceedance counts in both periods; annual Rx5day. Output:
indices_daily.parquet. Time: measured, 72 min end to end for all 60
model/scenario/country jobs, under real memory constraints and with the
system near its RAM ceiling for part of the run. Faster than a naive
estimate because Step 4 only ever touches the cells a plant actually uses
(a few hundred to ~1,000 per country), not the full country grid.

**Step 5. PET and water balance.** Input: ISIMIP tasmax, tasmin, pr; W5E5
for validation. Processing: daily Ra from latitude and day of year;
Hargreaves PET; monthly P, PET, D; catchment-averaged D for hydro plants.
Output: water_balance_cell.parquet, water_balance_catchment.parquet. Time:
completed successfully but without a logged start timestamp, so no reliable
elapsed time is available; input cell count is larger than Step 4's (union
of nearest-cell and hydro-catchment cells, e.g. 1,993 for Brazil vs. Step
4's 967), so Step 4's measurement is not a safe proxy.

**Step 6. SPEI and SPI.** Input: Step 5 outputs. Processing: 12-month and
3-month accumulation; SPEI-12 fit once per (id, model) series on its own
360 baseline values; SPEI-3 fit per calendar month with a +/-1
adjacent-month window (n=90); both via PWM log-logistic with a Pearson III
MLE fallback where PWM does not converge (full comparison in Appendix B);
apply the same per-series parameters to 2041-2070; clip to [-3, 3]; SPI
with gamma distribution, per (id, model) per calendar month, n=30. Future
series start in December 2041 because 2031-2040 is not downloaded. Output:
spei.parquet (id, model, scenario, month, spei12, spei3, spi12,
distribution). Time: measured, fit+standardize loop only: 581.5 s
(~9.7 min), using the per-series temporal method -- faster than an earlier
per-calendar-month hybrid's 3,649 s (~61 min) because the per-series fit
needs one fit attempt per series instead of twelve.

**Step 7. Plant-level hazard table.** Input: Steps 3-6. Processing
(craei.hazards.consolidate): plants are assigned one bucket each
(hydro_reservoir incl. pumped storage, hydro_run_of_river,
thermal_water_dependent, thermal_air_only, solar); dTX35/dTX40 (cell scale)
for the two thermal buckets; F_D/R_D of catchment-scale SPEI-12 for hydro
(plus catchment-scale SPEI-3 for run-of-river) and cell-scale SPEI-12 for
water-dependent thermal; H4 for every bucket with a linked cell. R_D is
left NaN, not computed, when baseline F_D is exactly zero. Output:
plant_hazards.parquet. Time: measured, 68 s (includes Step 8). 446,700
rows. R_D-baseline-zero rate: 0.000% hydro_reservoir, 0.000%
hydro_run_of_river, 0.016% thermal_water_dependent (3/19,200).

**Step 8. Removed.** The Aqueduct water-stress step (and `plant_aqueduct.parquet`) was cut from the pipeline (D161).

**Step 9. Exposure aggregation and agreement -- LEGACY (C19), not used in the article.**
The C19 aggregation (`scripts/archive/10_exposure.py`, `craei.exposure.aggregate`, outputs
exposure_summary.csv, exposure_si.csv) is no longer part of the pipeline (Phase 7,
D156); the article numbers come from the W3-W6 and E1/E3 analyses. The library functions and their tests stay
in `src/craei/exposure/`. Input: Steps 1, 7.
Processing: capacity shares and GW above headline classes per country x
technology x fleet x scenario x model; ensemble median and range; model
agreement flags per plant. Output: exposure_summary.csv. Time: 0.5 h (not
measured).

**Step 10. Compound metric -- SUPERSEDED.** The originally specified
future-to-baseline likelihood ratio (LR_C) for a joint hydro-drought /
thermal-heat national monthly series was replaced by two separate
quantities (diff_pp, a percentage-point change in compound-month
frequency; dependence_ratio, observed future co-occurrence over what
independent marginals would predict), after a direct diagnostic found LR_C's
large values in several country x scenario x model cells reflected each
marginal's own baseline-relative drift, not extra co-occurrence. This
compound-metric design was carried out under the earlier three-country
scope and is outside the current Brazil-only article (D63, D72); the
script (11_compound.py) is archived. Restricting to cells where the
percentile threshold still discriminated extremes, dependence_ratio showed
measurable positive dependence in a majority of answerable cells (median
1.23, 5th/95th percentile 0.78/2.69), not pure independence -- preserved
here as a methodological record, not as part of the current article's
result set.

**Step 11. Validation.** Input: W5E5 SPEI; ONS ENA; REN productivity index;
plants. Processing: hydro-capacity-weighted annual SPEI-12 per subsystem
and Portugal; Spearman rho with block bootstrap; odds ratio for low-inflow
years. Output: validation.csv. Time: 1 h (not measured). Brazil national
result: Section 10. Subsystem and Portugal results: outside current scope
(see Appendix G).

**Step 12. Sensitivity and figures.** Input: all previous outputs.
Processing: rerun Steps 9-10 under each alternative; generate figures.
Output: sensitivity.csv; figure files. Time: 2-3 h (not measured). Status:
the current sensitivity work (Section 9, W5) supersedes this step's
original design; table and figure generation for the current scope is
PLANNED.

Total compute: roughly 11-18 h, not measured as a single run.

### A.1 Additional downloads

| Dataset | Source | Approx. size | Purpose |
|---|---|---|---|
| ISIMIP3b bias-adjusted daily tasmax, tasmin, pr; 5 GCMs; historical + 3 SSPs | ISIMIP repository | ~35 GB for Brazil | All hazard indices |
| W5E5 v2.0 daily tasmax, tasmin, pr, 1984-2019 | ISIMIP repository | ~5 GB (estimate) | Validation |
| HydroBASINS level 6 | HydroSHEDS | Tens to a few hundred MB | Hydro catchments |
| Natural Earth 1:10m coastline | naturalearthdata.com | <10 MB | Cooling bound |
| ONS natural energy inflow (ENA) | ONS open data portal | <10 MB | Validation, Brazil |
---

## Appendix B. SPEI fitting method: PWM failures and the Pearson III fallback

The three-parameter log-logistic distribution in Step 6 is fit by unbiased
probability-weighted moments (PWM), the closed-form estimator of
Vicente-Serrano et al. (2010): from a series' baseline values, sample PWMs
b0, b1, b2 give a shape parameter beta = (2b1-b0)/(6b1-b0-6b2), then scale
alpha and location gamma from beta. The production implementation rejects a
fit whenever beta is non-positive or non-finite, any Gamma-function
evaluation in the alpha step is non-finite or zero, or the fitted location
gamma exceeds the sample minimum (a log-logistic's support is
[gamma, infinity), so gamma above the smallest observed value is a support
violation). On this project's real water-balance deficit D = P - PET,
roughly 30% of (plant/cell, model, calendar-month) baseline fits are
rejected this way (32.4% hydro catchment SPEI-12, 14.4% run-of-river
SPEI-3, 29.1% thermal-cell SPEI-12, all with the full 30-sample baseline
and zero missing months -- sample size and data gaps were ruled out as
causes). Every rejected fit is left as NaN and counted, never silently
replaced by a default value.

**Why PWM fails under high skewness.** The PWM estimator inverts three
sample moments into three distribution parameters through a relation that
is only defined, and only gives a physically meaningful beta > 0, for a
restricted region of moment-space consistent with a log-logistic shape. A
30-observation empirical sample of a distribution more sharply skewed, more
symmetric, or otherwise differently shaped than a log-logistic (as D can be,
month to month and cell to cell) can land outside that region. Measured
directly: 100% of the failures are the beta <= 0 branch, with beta ranging
from -2.96 to -21,878 -- sign-flipped and often large in magnitude, not
values near zero. No concentration by season was found (16-50% failure
rate across every calendar month in all three countries), and failing vs.
passing groups show no consistent difference in coefficient of variation.
This matches a known small-sample weakness of the PWM estimator for the
three-parameter log-logistic reported in the hydrological literature, not a
defect specific to this implementation.

**Why |beta| is not a valid substitute.** The sign of beta determines which
tail of the log-logistic is heavier; a positive beta gives the standard
right-skewed form used for SPEI. Replacing a computed beta < 0 with |beta|
does not recover a valid fit to the same data -- it substitutes a different
distribution shape with the tail direction inverted. Because SPEI's
standardization step maps quantiles of the fitted distribution onto the
standard normal, inverting the tail would invert which end reads as
extreme: a real wet anomaly could read as extreme dry SPEI, silently
corrupting F_D and any classification built on it. |beta| was considered
and rejected on this basis.

**Alternative estimators measured, not adopted.** A stratified-sample
benchmark compared the production PWM estimator against a moment-seeded
3-parameter log-logistic MLE, a Generalized Extreme Value fit (MLE), and a
Pearson Type III fit (MLE), on a fixed-seed random sample of up to 800
PWM-failing and 800 PWM-passing combinations per bucket (not the full
~247,000-combination population, since a 200-combo pilot showed ~60-100 ms
per MLE call against PWM's closed-form microseconds):

| Bucket | Method | Failure rate | Recovery on PWM failures | F_D | Relative time |
|---|---|---|---|---|---|
| Hydro catchment SPEI-12 | PWM (production) | 50.0%* | 0.0% | 5.90% | 1.0x |
| | MLE log-logistic | 0.0% | 100.0% | 7.71% | 396x |
| | GEV (MLE) | 0.0% | 100.0% | 7.94% | 580x |
| | Pearson III (MLE) | 0.0% | 100.0% | 7.46% | 219x |
| Run-of-river SPEI-3 | PWM (production) | 50.0%* | 0.0% | 5.35% | 1.0x |
| | MLE log-logistic | 0.0% | 100.0% | 7.86% | 449x |
| | GEV (MLE) | 0.0% | 100.0% | 8.13% | 735x |
| | Pearson III (MLE) | 0.0% | 100.0% | 7.26% | 288x |
| Thermal cell SPEI-12 | PWM (production) | 50.0%* | 0.0% | 5.70% | 1.0x |
| | MLE log-logistic | 0.0% | 100.0% | 7.74% | 262x |
| | GEV (MLE) | 0.0% | 100.0% | 8.72% | 480x |
| | Pearson III (MLE) | 0.0% | 100.0% | 7.37% | 154x |

*PWM's 50.0% sample failure rate reflects the stratified sample design
(800 failing + 800 passing drawn on purpose), not the real population rate
(32.4% / 14.4% / 29.1%); its F_D is computed only from the sample's passing
half, consistent with the real production run's 5.9-6.6%.

All three alternatives recovered every one of the 2,400 sampled PWM
failures (100%) with zero failures of their own, at 150-735x PWM's
wall-clock cost. All three land somewhat above the ~6.7% standard-normal
expectation; Pearson III is closest to 6.7% and cheapest among the three,
GEV furthest and most expensive.

**Adopted hybrid strategy.** The log-logistic distribution is fit via PWM
when it yields valid parameters (beta > 0, gamma <= min(sample)); where PWM
is rejected, a Pearson Type III distribution is fit via maximum likelihood
(scipy.stats.pearson3.fit), numerically stable under high skewness and
established in hydrological drought analysis (Bobee and Robitaille 1977).
In practice 29.6% of (plant/cell, model, calendar-month) baseline
combinations across the three SPEI series need the fallback. The hybrid
recovers 100% of PWM's fitting failures on this project's real data
(0/3,275 hydro catchment, 0/1,305 run-of-river, 0/16,010 thermal-cell
combinations left unfit; the remaining 3.03% NaN rate in SPEI_12 is the
already-documented structural lead-in NaN from the accumulation window's
min_periods behavior, not a fitting failure). Baseline F_D (SPEI-12 <=
-1.5), hydro and thermal combined, mean over (id, model) groups: 6.21%,
close to the ~6.7% standard-normal expectation.

Computational overhead, measured directly on the real full ~247,000
baseline combinations: 3,649 s (~61 min) for the hybrid fit+standardize
loop vs. 189 s (~3.2 min) for an otherwise-identical PWM-only pass -- a
~19.3x overhead, higher than an earlier, unmeasured draft estimate (~15x,
and a still-earlier "minimal ~1.2-1.4x" framing that is not supported by
measurement and is corrected here). ~19.3x is acceptable for this
project's batch, offline processing. The final SPEI values are
distribution-agnostic (standardized via inverse normal CDF regardless of
which distribution produced them), preserving comparability with the SPEI
literature for the 70.4% of baseline combinations still fit by the standard
log-logistic estimator.

Note: this appendix describes the per-series (D54/D55) fitting method
currently in production. An earlier per-calendar-month hybrid variant was
tested and superseded (Step 6 timing comparison in Appendix A); its
specific failure-rate breakdown is preserved in the archived decision
record (Appendix G) and not repeated here, since the per-series method is
the only one in current use.
---

## Results, figures, tables and open items -- moved (C86/D132)

As of C86/D132, the former Appendix C (figures/tables map), Appendix D (result handlers) and Appendix E (open items) were split out of this document into their own files for maintainability. Nothing was deleted or recalculated; each section moved verbatim except two explicit fixes noted in their own files (D131 figure/table renumbering; Appendix E's O20 cross-reference). See:

- docs/article/FIGURES_TABLES_MAP.md (was Appendix C)
- docs/RESULTS_REGISTRY.md (was Appendix D)
- docs/OPEN_ITEMS.md (was Appendix E)

---

## Appendix F. Known limitations and planned extensions

To be revisited after the Brazil pipeline closes.

**B1. Exposure only, no link to generation or impact.** Exposure does not
show that generation changes. The article is framed as exposure; a modelled
derating needs coefficients from the literature not yet verified, and would
move the paper toward impact. Options under consideration: (i) an empirical
association between observed monthly generation (ONS open data;
plant-level availability not verified) and observed SPEI-12 or TX in the
past, reported as an association, not an impact model; (ii) a
literature-based sensitivity with explicit, citable coefficients; (iii)
remaining exposure-only and stating this explicitly in the abstract and
discussion. Cost and risk: medium to high, since generation is confounded
by dispatch order, reservoir operation, demand and maintenance, so option
(i) can support at most a statement that exposure is relevant, not a
magnitude of effect.

**B2. Resolution (0.5 degree) and five GCMs.** Coarse for an individual
asset; a small ensemble. Current treatment: ranges across the 5 GCMs, k of
5 agreement, leave-one-GCM-out, never confidence intervals. Options: (i)
compare cell-level TX35 climatology against INMET station records near
plants (distributional, not year-by-year; station availability not
verified); (ii) a larger ensemble or finer-resolution product (e.g.
NEX-GDDP) would be a different pipeline, out of scope. Cost: (i) medium,
(ii) high.

**B3. SPEI with Hargreaves-Samani PET.** Temperature-range PET may over- or
under-state drying under warming. Hargreaves is used for data availability
(needs only tasmax and tasmin). Planned, low cost (W4c): SPI-12 vs SPEI-12
under the same classes, isolating the contribution of atmospheric demand as
computed here -- this does not validate Hargreaves against a better PET
formulation, only measures sensitivity to including it at all. Deferred,
medium/high cost: Penman-Monteith needs wind, radiation and humidity at
daily scale; availability in ISIMIP3b and download size not verified.

**B4. TX35/TX40 thresholds not tied to plant physics.** No link to actual
operating limits of cooling systems or turbines. Done: a grid of 10-100
days of TX35 change, TX40 on its own grid, both level and change lenses,
and a baseline-relative threshold (TH1) showing results are not an artifact
of the absolute 35/40 degC cut. Deferred: technology-specific thermal
limits (need a citable source) and wet-bulb temperature (needs humidity,
not available in the current data).

**B5/B8. Weak observational validation.** rho = 0.361, CI [0.027, 0.811], n
= 20 annual points at national scale; the subsystem split is suspended
(D62, no official plant-to-subsystem map). Constraint: GCM years are not
synchronized with real years, so validation must compare the observed-
forcing index (W5E5-derived SPEI) against observed inflow, or compare
climatological distributions against stations, never GCM output against
observation year-by-year. Options (data availability not verified): (a)
monthly ENA vs SPEI-12 with block bootstrap correcting for autocorrelation;
(b) ENA by hydrological basin if a defensible plant-to-basin mapping can be
built; (c) INMET station climatology vs cell TX35 (see B2); (d) generation
checks (see B1). Cost: medium; does not change the current work-plan order
if scheduled as module W8, after Section 7 (co-located exposure) closes.

**B6. Planned vs operating result near zero under GW weighting.** Already
treated as a substantive result in Section 8, with intervals, ranges, and
the plant-count-weighting reversal reported explicitly, not minimized.

**B7. Trend in the baseline.** The three null models (Section 6) assume
stationarity; the real GCM baselines carry their own trend, documented as a
limitation there. Planned, low cost: a trend-removed emulator variant as an
explicit, separately labelled sensitivity (never the headline null), to
isolate how much of the sd gap in the per-GCM validation table is driven by
trend versus some other property of each GCM's internal variability.
---

## Appendix G. Archive pointers

The following content was produced under earlier design iterations and is
not part of the current Brazil-only scope (D71). It is preserved for
traceability, not reproduced in this document:

- **docs/archive/METHODS_SPEC_v1_pre_rework.md**: the original
  three-country (Brazil, India, Portugal) design, including the compound
  hydro-heat metric's original LR_C specification (superseded by diff_pp
  and dependence_ratio, D63/D72; see Appendix A, Step 10), the national
  compound-event analysis, and the full Portugal (REN IPH, DGEG) and India
  validation methodology and results (D59-D61, O10, O11).
- **docs/archive/METHODS_SPEC_v2.2_pre_C66.md**: the immediately prior
  version of this document (the v2.2 consolidated Methods, C48 draft, with
  all edits through C65/D103), kept as the direct predecessor of the
  current restructuring (C66/D104). Every number in the current document
  traces back to this file or to docs/DECISIONS.md; nothing was
  recalculated during the C66 restructuring.
- **docs/DECISIONS.md**: the full decision log (D1 through the current
  maximum id), the single source of truth for every number cited in this
  document. Any discrepancy between this document and DECISIONS.md should
  be resolved in favor of DECISIONS.md, and reported as an error in this
  document.
- **docs/STATUS_LOG.md**: the session-by-session technical log (commands,
  checks, pass/fail outcomes), useful for understanding how a DECISIONS.md
  entry was produced, not needed to use its result.

This document (METHODS_SPEC.md) is the current, article-oriented synthesis
of the above; it is restructured periodically (as in C66) to track the
state of the analysis, but it is never the primary record of a decision --
DECISIONS.md is.

### G.1 Addendum (C86/D132)

Four additional pre-C66 documents were archived in C86/D132, each already fully absorbed into this document's Section 1 (from SCOPE.md), Appendix A (from PIPELINE_MAP.md, a frozen C53-C56 snapshot superseded by this document's own Appendix A) and Appendix F (from LIMITATIONS.md, L01-L31, renamed B1-B7 here); REORG.md is a self-contained historical record of the C23-B raw-data reorganization, not absorbed elsewhere because nothing in it is still live. All items LIMITATIONS.md proposed as "PROPOSED, need author confirmation" (L23-L31) were individually traced and confirmed already closed (D73, D76, D77, D78, D82, O18, O21) -- a stale label, not an open gap.

- docs/archive/SCOPE_pre_C66.md
- docs/archive/LIMITATIONS_pre_C66.md
- docs/archive/PIPELINE_MAP_pre_C66.md
- docs/archive/REORG_pre_C66.md

Also new in C86/D132: docs/refs/GLOSSARY.md (abbreviation and id-prefix reference; did not exist before).

## Appendix H. Exploratory post-hoc review analyses (D221)

Analyses answering the co-author comments. They are exploratory and post-hoc: they change no pre-registered criterion and no V0 result. Tables go to `outputs_review_dir`, one per block A to E, each with `status = exploratory_posthoc`. Each new methodological choice is added below with its source (ABNT).

### H.1 Observed ONS series (E1, D222)

Monthly series by subsystem (N, NE, S, SE) for 2000-2024: ENA bruta and armazenável (mean of the daily MWmed), EAR (value of the last day of the month, MWmes and % of the maximum) and hydraulic, thermal, wind, solar generation and load (mean of the hourly MWmed). Months are calendar months; no gap filling. Source: OPERADOR NACIONAL DO SISTEMA ELÉTRICO (Brasil). **Dados abertos do ONS**: ENA diária por subsistema, EAR diário por subsistema e balanço de energia nos subsistemas. Rio de Janeiro: ONS, [2026]. Disponível em: https://dados.ons.org.br/. Acesso em: 9 dez. 2026 (data exata por arquivo no manifesto).

### H.2 Small hydro (E5, D222)

PCH and CGH are read from the operating records of the ANEEL SIGA snapshot of 2026-11-12 by `SigTipoGeracao` and `MdaPotenciaFiscalizadaKw`, assigned to macro-regions by `SigUFPrincipal` and compared with the operating hydro of the inventory (macro-region by point-in-polygon). Source: AGÊNCIA NACIONAL DE ENERGIA ELÉTRICA (Brasil). **SIGA: Sistema de Informações de Geração da ANEEL**. Brasília, DF: ANEEL, 2026. Disponível em: https://dadosabertos.aneel.gov.br/dataset/siga-sistema-de-informacoes-de-geracao-da-aneel. Acesso em: 12 nov. 2026.

### H.3 SPI of other windows (B1, D223)

SPI-3 and SPI-6 are computed from the monthly precipitation tables with the production functions (rolling sum by group, baseline 1985-2014 of each series only, clip at the configured bound). SPI-12 keeps the single gamma fit of the V0 and is recomputed only as a gate. SPI-3 and SPI-6 fit one gamma per series and calendar month with the zero-inflated form H(x) = q + (1 - q) G(x), q the share of zero accumulations in the baseline and G the gamma of the positive values; with fewer than 8 positive baseline values the index is undefined (NaN, never replaced; an undefined unit is never counted as in drought). Sources: MCKEE, T. B.; DOESKEN, N. J.; KLEIST, J. The relationship of drought frequency and duration to time scales. In: CONFERENCE ON APPLIED CLIMATOLOGY, 8., 1993, Anaheim. **Proceedings** [...]. Boston: American Meteorological Society, 1993. p. 179-184. EDWARDS, D. C.; MCKEE, T. B. **Characteristics of 20th century drought in the United States at multiple time scales**. Fort Collins: Colorado State University, 1997. (Climatology Report, 97-2).

### H.4 Grid of the dependence D (B1, D223)

Control pair (SPI x SPI, same window for hydro and thermal), operating fleet, Itaipu b. Each cell of window x drought threshold (-1.0, -1.5, -2.0) x event percentile (P80, P90, P95) uses the E1 definitions: capacity share in drought, event = share above the percentile, D = P(H and T) / (P(H) P(T)). Variant A takes the percentile from the baseline of the same GCM, variant B from the series itself. Windows are those of the E1 (baseline 1985-2014, SSP 2042-2070, W5E5 1986-2014).

### H.5 Episodes and effective sample size (B2, D223)

A run is a maximal sequence of consecutive joint-event months; independent episodes merge runs separated by fewer than 12 months without a joint event (the accumulation window). Severity of a run is the sum over its months of (H share + T share) / 2. The effective sample size is n / (1 + 2 sum of rho_k), rho_k the autocorrelation of the indicator, summed from lag 1 up to the first non-positive value and at most 36. Source for the effective sample size: BARTLETT, M. S. Some aspects of the time-correlation problem in regard to tests of significance. **Journal of the Royal Statistical Society**, v. 98, n. 3, p. 536-543, 1935.

### H.6 Multiple regions (B4, D223)

Hydro national, thermal restricted to each of the 5 macro-regions, as in the E1 co-location. Holm step-down adjustment of the p-values of D > 1 (circular shift, arbitrary lags and whole-year lags; both enumerated). Simultaneous intervals from one moving-block bootstrap (block 12, 5,000 draws) with the same resampled months for all regions: Bonferroni percentile interval at alpha / 5 and max-t interval (critical value from the 95th percentile of the maximum standardized deviation). Source: HOLM, S. A simple sequentially rejective multiple test procedure. **Scandinavian Journal of Statistics**, v. 6, n. 2, p. 65-70, 1979.

### H.7 Relocation counterfactual (A1/A2, D224)

The observed water-dependent thermal fleet is redrawn over land cells of the 0.5 degree grid whose center is more than 25 km from the coast, keeping capacity per plant and the hydro series. The dependence D is recomputed per draw with the V0 definition (SPI-12, own-P90 events). The position of the observed D is reported as the mid-rank percentile (ties count half) and as p = (1 + #{sim >= obs}) / (1 + n) (Davison; Hinkley, 1997; North; Curtis; Sham, 2002). Variants: global, cluster (occupied cells as blocks) and stratified by macro-region. Random relocation as a null follows the permutation logic of Good (2005).

REFERENCES: DAVISON, A. C.; HINKLEY, D. V. Bootstrap methods and their application. Cambridge: Cambridge University Press, 1997. NORTH, B. V.; CURTIS, D.; SHAM, P. C. A note on the calculation of empirical P values from Monte Carlo procedures. American Journal of Human Genetics, v. 71, n. 2, p. 439-441, 2002. GOOD, P. Permutation, parametric, and bootstrap tests of hypotheses. 3. ed. New York: Springer, 2005.

### H.8 Adaptation configurations and correlogram (A3 and A4, D225)

A configuration assigns a capacity weight per 0.5 degree cell to the drought series and another to the heat series; the monthly share series are weighted sums of the per-cell flags and the metrics are those of the hedge (Appendix of the E1). Dry cooling removes the plants from the drought series only. Relocation moves the plants of the Southeast that lie in the catchment cells of the large Southeast and Center-West UHEs to the nearest cell outside them (great-circle distance, haversine) or to a random Southeast cell outside, over the cells that have a heat index. The correlogram correlates the SPI-12 of each hydro catchment with that of each thermal cell (Pearson) as a function of the great-circle distance between the basin centroid and the cell; the dependence by distance band is the pooled co-occurrence lift sum w_j w_c P(j and c) / sum w_j w_c P(j) P(c), with intervals by moving-block bootstrap (Kunsch, 1989). The lift is equivalent to D for binary drought flags and equals 1 under independence (Cressie, 1993, for the use of the correlogram).

REFERENCES: CRESSIE, N. A. C. Statistics for spatial data. Rev. ed. New York: Wiley, 1993. KUNSCH, H. R. The jackknife and the bootstrap for general stationary observations. The Annals of Statistics, v. 17, n. 3, p. 1217-1241, 1989. SINNOTT, R. W. Virtues of the haversine. Sky and Telescope, v. 68, n. 2, p. 159, 1984.

### H.9 Per-SSP and per-GCM decomposition and GCM against W5E5 (B5 and B6, D226)

P(H and T) = P(H) P(T) D with D = P(H and T) / (P(H) P(T)) under variant A. The change between baseline and future is split among the three factors by the Shapley value: for each of the 3! orderings of the factors, the contribution of a factor is the change of the product when it is switched from its baseline to its future value after the factors that precede it; the parts are the average over the orderings and add up to the change exactly (Shapley, 1953). The interval of the changes is the bootstrap interval stored by the E1 (moving blocks of 12 months, 5,000 draws) and the range over the GCMs. The GCM against W5E5 comparison uses the 348 months common to both (1986-2014): unit-level drought frequency, mean episode duration (runs of months with SPI-12 at or below the threshold) and mean SPI-12 in drought months, weighted by capacity; fleet-level events as the E1 (own P90 of the share series); correlation of SPI-12 between units by distance band and an exponential decay length (the L in r = exp(-d / L) that minimises the squared error over the pairs).

REFERENCES: SHAPLEY, L. S. A value for n-person games. In: KUHN, H. W.; TUCKER, A. W. (ed.). Contributions to the theory of games, v. 2. Princeton: Princeton University Press, 1953. p. 307-317.

### H.10 Trigger grid and split of G (block C, D227)

The trigger of the X7 is a calendar-month discharge below the P10 of the member's own baseline (strict), with the coastal exit filter at distance >= km. The grid varies the quantile (P5, P10, P20), the distance (5, 10, 25, 50 km) and the forcing (all four water models, the three whose forcing is consistent, the default restricted to those three). The conditional difference E[G given H] - E[G] is split into water (curtailed capacity), heat (derated capacity) and overlap (capacity in both states in the same month, counted twice in the sum); the net value subtracts the overlap once. The low-flow percentile as a trigger follows the flow-duration practice (Smakhtin, 2001).

REFERENCES: SMAKHTIN, V. U. Low flow hydrology: a review. Journal of Hydrology, v. 240, n. 3-4, p. 147-186, 2001.

### H.11 Fleet null with other thresholds, blocks and season (D1 to D3, D228)

R_D = F_D(future) / F_D(baseline), F_D the share of months with the index <= -1.5. For each draw of the fleet null (all sites share the block time index) the capacity share with R_D >= 1.5, 2 and 3, the mean change F_f - F_b in percentage points and the share of capacity with F_f > F_b are computed; emergence is F_b = 0 with F_f > 0, counted as exceeding in one metric and always kept in the denominator. A cell is distinguishable when the observed value exceeds the 97.5th percentile of the null. Block lengths 12, 24 and 36 follow the dependence-adapted block bootstrap (Kunsch, 1989; Lahiri, 2003); the season-preserving version draws the start of each block among the calendar months equal to the first month of its target so the annual cycle of the resampled series is kept.

REFERENCES: LAHIRI, S. N. Resampling methods for dependent data. New York: Springer, 2003.

### H.12 Runoff classes and SPEI-runoff divergence (D4 and D5, D229)

The classes of the X13 are extended. A plant is 'limited change' when the absolute median change of the runoff is below the threshold, 'wetter' or 'drier' when it is at or above it and the agreement rule holds, and 'model disagreement' when it is at or above it and the rule fails. The agreement rule counts the members (water model x GCM) with the median sign, or the GCMs (the sign of the median over water models, at least 4 of 5), or the water models (at least 3 of 4). The simple counting of agreement on the sign of change follows Tebaldi, Arblaster and Knutti (2011). The divergence cases cross the runoff class with the sign of the SPEI-12 change of the wet minus dry tail frequency (+-1.5).

REFERENCES: TEBALDI, C.; ARBLASTER, J. M.; KNUTTI, R. Mapping model agreement on future climate projections. Geophysical Research Letters, v. 38, n. 23, L23701, 2011.

### H.13 Heat thresholds and compound events (D6 to D9, D230 and D231)

The annual hot-day count is the number of days with tasmax >= T (30, 35, 40 C), the delta is the future minus the baseline mean of the annual count, and the units are classed as in the W3g (delta cuts 10, 20, 30 days); operating and planned fleets are reported apart. A compound event is a month in which a site is in drought (SPEI-12 or SPI-12 <= -1.5, valid month) and in the heat event, the monthly count of days at or above 35 C strictly above the P90 of the cell's own baseline (as the hedge events). Frequency is the number of runs of consecutive compound months per decade, duration the mean run length in months (both weighted by capacity) and GW the capacity in the compound state (mean over months, peak, and ever). The co-location lift is P(both) / (P(drought) P(heat)) over the capacity with a defined R_D. Compound hot and dry extremes follow Zscheischler et al. (2018).

REFERENCES: ZSCHEISCHLER, J. et al. Future climate risk from compound events. Nature Climate Change, v. 8, n. 6, p. 469-477, 2018.

### H.14 ONS series against exposure, correlation differences, SPI windows and lags (E2 to E4, D232)

Events of the ONS series are strict exceedances of the own P90 over Jan/2000-Dec/2019 (high monthly thermal generation, in level and as the residual of a linear trend; low EAR as the P90 event of the negated series) and are compared with the events of H and T by the hedge metrics (P, conditional probability, D = P(AB) / (P(A)P(B))), with moving-block bootstrap intervals (blocks of 12) and the circular-shift test (Politis; Romano, 1994; Kunsch, 1989). The hazard enters at t - L, L = 0 to 3. Differences of Spearman correlations use the same block resamples for both correlations (paired bootstrap) and the p-value is the two-sided percentile-bootstrap value (1 + count) / (1 + n) (Davison; Hinkley, 1997). The Holm step-down procedure controls the family-wise error over each table (Holm, 1979). SPI-6, 12 and 24 come from a gamma fit to the 1985-2014 sums of the W5E5 catchment precipitation, accumulated over one continuous series (McKee; Doesken; Kleist, 1993). The equal weight per basin averages the capacity-weighted index of each basin with the same weight.

REFERENCES: HOLM, S. A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, v. 6, n. 2, p. 65-70, 1979. POLITIS, D. N.; ROMANO, J. P. The stationary bootstrap. Journal of the American Statistical Association, v. 89, n. 428, p. 1303-1313, 1994. MCKEE, T. B.; DOESKEN, N. J.; KLEIST, J. The relationship of drought frequency and duration to time scales. In: CONFERENCE ON APPLIED CLIMATOLOGY, 8., 1993, Anaheim. Proceedings [...]. Boston: American Meteorological Society, 1993. p. 179-184.

### H.15 Bias-adjusted forcing only (B7, D233, L44)

The dependence D of drought and heat is computed on the ISIMIP3b bias-adjusted forcing; its comparison with the raw GCM output is not made because the ISIMIP catalogue does not hold the raw atmospheric fields (limitation L44).

### H.16 Continuous accumulation of the W5E5 series and the observed window (D235)

The 12-month sums of the W5E5 SPI-12 and SPEI-12 run over the calendar, one continuous monthly series per cell or catchment (`spei.accumulate_calendar`), and do not restart at the change of the `period` label nor run across the gap between the 1984 and the 2015-2019 blocks. The baseline fit keeps the sums whose window lies entirely in 1985-2014 (Dec/1985 to Dec/2014), so Rule 4 and the fitted parameters are those of the earlier versions. The headline observed window of the hedge stays 1986-2014 (348 months, common to the W5E5 x GCM comparison); 1985-2014 (360 months) is a sensitivity line (`f1_w5e5_window.csv`).
