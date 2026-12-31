# Logging Environment, Borehole QC, Depth Alignment & Normalization

> **Workflow Steps:** [Single-Well Step 1](../single_well.md#sw-step-1-ancillary), [Single-Well Step 2](../single_well.md#sw-step-2-qaqc), [Multi-Well Step 2](../multi_well.md#mw-step-2-qaqc)  
> **Code Modules:** `quick_pp.environment`, `quick_pp.borehole_corrections`, `quick_pp.depth_alignment`, `quick_pp.qaqc`, `quick_pp.imputation`, `quick_pp.core.depth_interval`, `quick_pp.core.curve_provenance`  
> **Key Curves:** `BS`, `DCALI`, `*_ENV_CORR`, `*_CORR_DELTA`, `*_SIGMA`, `*_QC_CONF`, `*_QC_STATUS`, `ENV_QC_REASON`, `HOLE_SEVERITY`, `ENV_TEMP_C`, `RXO_INV`, `DI_IN`, `INVASION_FLAG`, `INVASION_PROFILE`, `SP_NORM`, `*_NORM`, `*_IMP`, `*_ORI`

---

## Mode Comparison Overview

| Subsystem | Mode / Option | Physics / Algorithm | When to Use | Key Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Environment Datum** | `onshore` vs. `offshore` | Linear geothermal & mud/hydrostatic gradients; offshore adds `water_depth + air_gap`, `seabed_temp_c` ($4^\circ\text{C}$), seawater $0.4446\,\text{psi/ft}$ | Match actual well datum (`GL` vs. `Water Depth`) | Mutually exclusive in Well Header; BHT OLS slope gated to $[5, 100]\,^\circ\text{C/km}$ (no Horner correction) |
| **Tool Profile** | `WL` vs. `LWD` | `WL`: eccentered pad/induction; `LWD`: centered/propagation | Match logging conveyance per run | Auto-skips double-correction on vendor-corrected mnemonics (`VENDOR_CORRECTED_MNEMONICS`) |
| **Depth Alignment** | `auto` / `bulk` / `dynamic` / `tie_points` / `manual` | Cross-correlation on `gradient` ($\|\partial f/\partial z\|$) or `direct` demeaned signal | `auto` for bulk + residual stretch; `tie_points` for manual knots; `linked_groups` for co-recorded toolstrings | Strain-bounded (`max_strain_pct`, default $8\%$) & monotonic warp $\partial z'/\partial z \ge 0.25$; resamples from `*_ORI` |
| **SP Baseline** | `constant` / `linear` / `piecewise` | Shale-baseline drift removal (`normal` or `reversed` polarity) | `linear` default; `piecewise` for severe nonlinear drift | Disabled/warned in non-conductive OBM/SBM or contrast $< 10\,\text{mV}$ |
| **Stratigraphic Norm** | `quantile` vs. `histogram` (`cdf`) | 2-point linear shift-and-stretch vs. 101-knot piecewise CDF matching | `quantile` for calibration drift; `histogram` for shape/vintage skew | Falls back to `FIELD_MEDIAN` if key well missing/flat; `exclude_badhole=True` if $\ge 5$ valid samples |
| **Missing Imputation** | `ffill`/`bfill`/`linear` vs. `mean`/`median`/`most_frequent`/`knn`/`iterative` | Per-well depth-ordered vs. pooled multi-well estimators | Depth-ordered for isolated log gaps; pooled multivariate for multi-well conditioning | `linear` fills interior gaps only; `knn`/`iterative` require $\ge 2$ curves; `*_ORI` never overwritten |

---

## Unified Environment & Borehole Corrections {#method-env-corrections}

`quick_pp.environment.Environment` constructs continuous depth-indexed temperature $T(z)$, hydrostatic and mud-column pressure $P(z)$, and downhole resistivities $R_m(z), R_{mf}(z), R_{mc}(z), R_w(z)$ from Well Header datums and depth-zoned **Hole Sections** (`MudInterval` records: `top`, `bottom`, `bit_size`, `mud_type`, `mud_weight`, `mud_salinity`, `rm`, `rm_temp`, `rmf`, `rmf_temp`, `rmc`, `rmc_temp`, `bht`, `bht_depth`, `kcl_pct`, `barite`).

### Mud-Program Resolution & Consistency QC

- **WBM $R_m / R_{mf}$ fallback cascade:** Measured `Rmf` at `rmf_temp` (Arps-shifted to $T(z)$) $\to$ $0.75\,R_m$ $\to$ Bateman-Konen resistivity from `mud_salinity` $\to$ default `20,000 ppm` NaCl.
- **OBM / SBM:** Sets $R_m, R_{mf}, R_{mc} = \text{NaN}$ (non-conductive oil phase).
- **WBM consistency check (`seedHoleSectionFromHeader`):** Flags $R_{mf} \le 0$, $R_{mf} > 15\,\Omega\cdot\text{m}$, $T_{rmf} \notin [0, 70]\,^\circ\text{C}$, salinity $> 350{,}000\,\text{ppm}$, or `salinity / salinityFromRmf(rmf, T)` outside $[0.6, 1.4]$.
- **Mud weight auto-conversion:** Values $\le 3.0\,\text{g/cm}^3$ are converted via $\times 8.3454$ to $\text{ppg}$; BHT in $^\circ\text{F}$ converts to $^\circ\text{C}$.

### Sensor-Specific Environmental Corrections (`quick_pp.borehole_corrections`)

Vendor-corrected mnemonics (`detect_vendor_corrected_curves`) are automatically protected from double-correction.

- **Gamma Ray (`GR_ENV_CORR`):** Subtracts mud-annulus $^{40}\text{K}$ potassium background ($16 \cdot K_{\%} \cdot f_{\text{annulus}}$, with $K_{\text{frac in KCl}} = 0.5244$) **before** applying exponential mud-annulus attenuation across $d_{\text{hole}} - d_{\text{tool}}$ (correction factor clipped to $[0.5, 2.5]$).
- **Thermal Neutron (`NPHI_ENV_CORR`):** Porosity-scaled ($\text{clip}(\phi_N, 0.05, 0.60) / 0.25$) additive corrections for borehole diameter, temperature, pressure, mud weight, borehole/formation salinity, mudcake thickness (`mudcake_thickness_in`), and tool standoff (`standoff_in`), plus optional matrix-scale conversion (`limestone = 0`, `sandstone = -0.04`, `dolomite = +0.025`).
- **Bulk Density (`RHOB_ENV_CORR`):** Skips caliper/mudcake correction whenever `DRHO` is present to avoid double-correcting vendor spine-and-ribs compensation; elevates $\rho_{\text{mudcake}} \ge 2.0\,\text{g/cm}^3$ in barite-weighted mud.
- **Photoelectric Factor (`PEF`):** Masks/penalizes confidence whenever barite mud is flagged in Hole Sections or $\text{PEF} > \text{pef\_barite\_limit}$ (default $10\,\text{b/e}^-$).
- **Compressional Sonic (`DT`):** Detects cycle skips ($>20\%$ and $>15\,\mu\text{s/ft}$ above rolling median, Gardner-gated in gauge hole where $\rho_b \ge 1.90\,\text{g/cm}^3$) and washout mud arrivals ($\ge 180\,\mu\text{s/ft}$ in washout or $\ge 188\,\mu\text{s/ft}$ sustained).
- **Deep Resistivity (`RT_ENV_CORR`):** Removes conductive washout-annulus mixing in `WBM` in conductivity space before radial invasion inversion. Laterolog tools run in `OBM`/`SBM` raise `RES_MUD_MISMATCH`.

---

## Radial Resistivity Invasion Inversion {#method-radial-invasion}

`invert_invasion_profile` solves a step-profile radial geometric factor model $J_k(d_i) = 1 - \exp(-(d_i / r_k)^2)$ across 2-, 3-, or 4-curve resistivity suites (`RT`, `RMED`, `RS`, `RXO`):

- **Physics space:** Conductivity-space mixing for induction / LWD propagation tools vs. series resistivity-space mixing for laterolog tools.
- **Invasion diameter $d_i$:** 3–4 curve suites search a 48-point logarithmic $d_i$ grid over $[6, 120]\,\text{in}$; 2-curve suites fix $d_i = 35\,\text{in}$. Intervals with radial separation $< 0.03$ decades are skipped.
- **5-Class Invasion Profile (`classify_invasion_profile`, `INVASION_PROFILE` codes `0..4`):** Compares $\log_{10}(R_{xo}/R_t)$ against $\log_{10}(R_{mf}/R_w)$ to separate uninvaded/tight, water-like, movable-hydrocarbon-like, and anomalous invasion. A **porous HC cancellation guard** keeps $R_{xo} \approx R_t$ intervals with $\phi \ge 0.06$ in fresh mud classified as hydrocarbon-like (code `2`) rather than tight (code `4`).

---

## Sensor Uncertainty, Confidence & Weighted Blending {#method-sensor-confidence}

Every environmentally conditioned sensor emits per-sample uncertainty and reliability telemetry:

- **Perturbation RSS Uncertainty (`*_SIGMA`):** Combines sensor precision, 25% environmental model uncertainty, assumed-parameter perturbations (`_perturbation_sigma`), bed-boundary lag ($\|\nabla f\| \cdot |\Delta z|$), and washout/spike/flatline/cycle-skip penalties.
- **Confidence & Status (`*_QC_CONF`, `*_QC_STATUS`):**

    $$
    \text{QC\_CONF} = \frac{1}{1 + (\sigma / \text{tol})^2} \in [0, 1]
    $$

    Maps to status codes (`-1` missing, `0` `UNRELIABLE`, `1` `CORRECTED`, `2` `GOOD`) and a 12-bit diagnostic bitmask `ENV_QC_REASON` (`ENV_QC_REASON_BITS`, bits `1..2048` covering washout, high DRHO, barite PEF, KCl GR, spike, flatline, cycle skip, mud mismatch, etc.).
- **Confidence-Weighted Downstream Blending (`confidence_weighted_curve`):** When enabled downstream, blends low-confidence samples toward a GR-guided high-confidence median while explicitly excluding coal seams and coal shoulders (`build_qc_weighting_exclude_mask`). `*_SIGMA` also feeds directly into Step 6 Monte Carlo log uncertainty.

---

## Inter-Log Depth Alignment & Run Tie-In {#method-depth-alignment}

`quick_pp.depth_alignment` (`evaluate_depth_alignment`, `apply_depth_alignment`) diagnoses and corrects depth offsets between logging runs:

- **Feature mode:** Uses `gradient` ($|\partial f/\partial z|$) for cross-physics pairs (e.g., `RHOB` or `RT` vs. `GR`) to align bed boundaries regardless of polarity, and `direct` (high-pass demeaned) for same-physics pairs (`GR` family, or `RXO`/`RM` tied directly to `RT`, choosing whichever yields higher confidence).
- **Masking & sub-sample accuracy:** Applies a 2-sample eroded gap mask plus bad-hole masking before normalized cross-correlation with parabolic sub-sample peak interpolation and MAD-SNR confidence.
- **Classification:** Sliding-window analysis flags `variable_drift` when $P_{90} - P_{10} > \max(1.5\,\Delta z, 0.25\,\text{m})$, and labels runs `ALIGNED`, `MINOR`, `OFF_DEPTH`, or `LOW_SIGNAL` ($\text{conf} < 0.28$).
- **Application modes:** `auto`/`hybrid` (automatic per-curve bulk + residual dynamic when `variable_drift` is significant), `bulk` (constant shift), `manual`, `dynamic` (two-stage bulk + strain-bounded residual profile via `_build_monotonic_shift_profile`, constrained by `max_strain_pct` and $\partial z'/\partial z \ge 0.25$ to prevent depth inversions), and `tie_points` (piecewise-linear `(source_depth, ref_depth)` knots, optionally seeded via `seed_tie_points_from_alignment`). Supports toolstring `linked_groups` so co-recorded curves share an identical shift vector, and resamples from `*_ORI` backups (`use_ori_source=True`) to avoid double-interpolation.

---

## SP Baseline Drift Removal & QC {#method-sp-baseline-qc}

- **`sp_baseline_shift`:** Supports `constant`, `linear` (iterative sand-bin outlier rejection), and `piecewise` (rolling shale envelope) baseline removal with `normal` or `reversed` polarity, writing `SP_NORM`.
- **`assess_sp_qc`:** Verifies conductive mud (`is_conductive_mud`, WBM vs. OBM/SBM), `RMF` availability, flatline fraction ($\ge 80\%$ flagged), isolated spikes, weak shale-sand contrast ($< 10\,\text{mV}$), and polarity consistency prior to Step 3 $V_{\text{sh,SP}}$ and Step 5 $R_{w,\text{SP}}$.

---

## Multi-Well Stratigraphic Normalization {#method-stratigraphic-normalization}

`normalize_by_zone` (alias `stratigraphic_normalization` in `quick_pp.qaqc`) removes tool drift and vintage calibration offsets across wells without erasing true geological trends:

| Method | Equation / Mechanism | Best Used When |
| :--- | :--- | :--- |
| **`quantile`** *(default)* | Linear 2-point shift-and-stretch matching $(q_{\text{low}}, q_{\text{high}})$ (default $P_{05}, P_{95}$) to the reference well | Standard tool gain/offset drift across vintages |
| **`histogram` / `cdf`** | 101-knot piecewise monotonic empirical CDF mapping with deduplicated knots and linear tail extrapolation using the $(p_{\text{low}}, p_{\text{high}})$ slope | Nonlinear tool-scale distortion or vendor response-curve differences |

### Reference Fallbacks & Guards

- **Key-well fallback:** If `key_well` is `None`, absent in a zone, or has degenerate quantile span ($\le 10^{-12}$), automatically falls back to **`FIELD_MEDIAN`** (median of per-well quantiles/CDFs).
- **Flat target well:** If a target well has span $< 10^{-12}$, falls back to pure additive shift (`scale = 1.0`).
- **Bad-hole exclusion:** `exclude_badhole=True` masks `BADHOLE >= 0.5` during quantile estimation whenever $\ge 5$ valid samples remain.
- **Opt-in consumption:** Writes `*_NORM`; downstream modules only consume normalized curves when `useNormalizedLogs` is explicitly enabled.
- **Multi-Well Conditioning Audit Matrix & Section Lens (`conditioning_audit.py`):** Summarizes per-well/zone bad-hole, environmental correction, normalization, and imputation coverage across the field with single-well ↔ multi-well state synchronization and a dedicated conditioning lens in `WellSectionCanvas`.

---

## Missing Data Imputation, Depth Trimming, Provenance & Multi-Run Splicing {#method-imputation-modes}

- **8 Imputation Methods (`quick_pp.imputation`, `workspace_impute`):**
  - *Within-well depth-ordered:* `ffill`, `bfill`, `linear` (interpolates strictly between first and last observed depths—end gaps remain `NaN`; rejects duplicate depths).
  - *Pooled multi-well (fitted across selected wells inside active zone/depth filters):* `mean`, `median`, `most_frequent` (`SimpleImputer`), `knn` (`StandardScaler` $\to$ `KNNImputer(n_neighbors)` $\to$ `inverse_transform`), and `iterative` (`IterativeImputer(random_state=0)`).
  - *Guards:* `knn` and `iterative` require $\ge 2$ curves. Output mode `new` writes `*_IMP` (refusing to overwrite existing `*_IMP`); mode `replace` creates a full-well `*_ORI` backup **once** (never overwriting an existing `*_ORI`, and never replacing `*_ORI` curves) while modifying only filtered depths. Paired with a right-pane **Imputation QC** view.
- **Depth-Based Data Trimming & Nullification (`quick_pp.core.depth_interval`, `depth_interval_service.py`):**
  - Supports dry-run impact preview (`/depth-interval/preview`) and confirmed mutation (`/depth-interval/apply`) in `trim_well` (cropping all curves on the well grid) or `nullify_curves` (nulling selected curves) modes across `below`, `above`, `between`, and `outside` depth rules with Energistics depth-unit validation (`quick_pp.core.units`).
  - Automatically writes an immutable versioned pre-trim Apache Parquet snapshot (`ParquetCurveStore`) before mutating `curve_data`, supporting 1-click restore (`/depth-interval/restore`) and optional non-survey ancillary pruning (`prune_ancillary`).
- **Curve Provenance & Targeted Staleness (`quick_pp.core.curve_provenance`, `quick_pp.core.lineage_dag`):**
  - Records curve origin, `CalcRun` IDs, and explicit input-to-output lineage so modifying an upstream curve marks only affected downstream evaluation steps stale rather than invalidating unrelated modules.
- **Multi-Run Splicing:** Supports 5 overlap modes (`blend` linear feather, `splice_depth` hard cutoff, `keep_first`, `keep_last`, `mean`), per-run depth trims, `autoLevelOverlap`, and optional bounded `interpolateGaps` (`maxGapMeters`).

---

## QC & Diagnostics

- **Right-pane views:** *Env correction*, *Invasion Profile*, *Temperature & Pressure*, *Depth alignment*, *Distribution* (multi-well box/violin/histogram/CDF/N-D), and *Missing Matrix*.
- **Related Report Gates:** [`CHK-12`](gate_checks_and_deliverables.md#method-report-gate-checks) (sensor confidence, unreliable fraction $\le 10\%$, `RES_MUD_MISMATCH`, barite PEF) and [`CHK-13`](gate_checks_and_deliverables.md#method-report-gate-checks) (depth alignment $|\Delta z| \le 0.25\,\text{m}$).

---

## Primary References

- Arps, J. J. (1953). The Effect of Temperature on the Density and Electrical Resistivity of Sodium Chloride Solutions. *Trans. AIME*, 198, 327–330.
- Bateman, R. M., & Konen, C. E. (1977). The Log Analyst and the Programmable Pocket Calculator. *The Log Analyst*, 18(5).
- Ellis, D. V., & Singer, J. M. (2007). *Well Logging for Earth Scientists* (2nd ed.). Springer.
- Overton, H. L., & Lipson, L. B. (1958). A Correlation of the Electrical Properties of Drilling Fluids with Solids Content. *Trans. AIME*, 213, 333–336.
- Schlumberger (1989, 2009). *Log Interpretation Principles/Applications* & *Log Interpretation Charts* (Charts Gen-7, Gen-9).
- Energistics UoM & CWLS LAS 2.0/3.0 specifications. See [Literature & Standards Bibliography](../references.md).
