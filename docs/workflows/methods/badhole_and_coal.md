# Bad-Hole Flagging, Coal Flagging & Multi-Stage Curve Reconstruction

> **Workflow Steps:** [Single-Well Step 2](../single_well.md#sw-step-2-qaqc), [Single-Well Step 3](../single_well.md#sw-step-3-litho-poro)  
> **Code Modules:** `quick_pp.qaqc`  
> **Key Curves:** `BADHOLE`, `BADHOLE_BASE`, `BS`, `DCALI`, `COAL_FLAG`, `COAL_BASE`, `TIGHT_FLAG`, `TIGHT_BASE`, `DTC_CORR`, `RHOB_DEN_CORR`, `RHOB_SYN`, `DEN_CORR_FLAG`, `NPHI_NEU_CORR`, `NEU_CORR_FLAG`, `DTS_CORR`

---

## Mode Comparison Overview

| Subsystem | Mode / Scope | Mechanism | When to Use | Key Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Step 3 `badhole_treatment`** | `reconstruct` *(recommended)* | Uses repaired `RHOB_DEN_CORR` / `NPHI_NEU_CORR` from the multi-stage reconstruction chain | Washouts across reservoir intervals where porosity/lithology must be preserved | Never uses raw `NPHI` to predict `RHOB` (or vice versa) on the same bad-hole interval |
| **Step 3 `badhole_treatment`** | `interpolate` | Linear depth interpolation across flagged bad-hole gaps | Thin isolated washouts ($< 1\,\text{m}$) inside homogeneous beds | Fails across thick washouts or bed boundaries |
| **Step 3 `badhole_treatment`** | `ignore` | Forces $\phi = 0, S_w = 1$ in `BADHOLE == 1` | Conservative net-pay exclusion in unrepairable caverns | Discards potentially productive washout sands |
| **Step 3 `badhole_treatment`** | `none` | Passes raw logs through untouched | Diagnostic comparison only | Washout spikes directly inflate `PHIT` |
| **`NPHI` Repair Scope (`nphi_scope`)** | `severe_only` *(default)* | Reconstructs `NPHI` only in severe caverns (`DCALI >= 3.5 in`, out-of-bounds, or `NPHI_QC_CONF < 0.50`); mild washouts use `NPHI_ENV_CORR` | Almost all wells—thermal neutron has deeper DOI than pad `RHOB` | Prevents needlessly replacing valid mildly-washed `NPHI` |
| **`NPHI` Repair Scope (`nphi_scope`)** | `all_badhole` / `rhob_only` | Reconstructs `NPHI` across every `BADHOLE` sample (`all_badhole`) or leaves `NPHI` untouched (`rhob_only`) | `all_badhole` for extreme tool standoff; `rhob_only` for legacy RHOB-only repair | Anti-circularity enforced whenever `NPHI` is repaired |

---

## Four-Criterion Bad-Hole Flagging {#method-badhole-flagging}

`quick_pp.qaqc.badhole_flagging` flags borehole washouts and pad-standoff intervals using four configurable criteria combined by logical OR:

1. **Differential Caliper (`|CALI - BS| >= thold`):** Uses Hole Section `BS` when present; otherwise auto-estimates bit size via `ruptures.BottomUp(model="l2")` guided by KDE peaks (falling back to $P_{05}$ snapped to standard bit sizes `{6.0, 8.5, 12.25, 17.5} in`). Emits `BS` and `DCALI`.
2. **Density Compensation Standoff (`|DRHO| > drho_threshold`):** Checks `DRHO` (aliases `HDRA`, `DCOR`; default threshold $0.15\,\text{g/cm}^3$).
3. **Bulk Density / Neutron Bounds:** Flags $\rho_b < \rho_{\min}$, $\rho_b > \rho_{\max}$, or $\phi_N > \phi_{N,\max}$. When `exclude_coal=True`, coal seams (`COAL_FLAG`/`VCOAL` or internal `coal_flagging_from_df`) are explicitly protected from being misflagged as washout.
4. **Rolling Rugosity, Caliper Spikes & RHOB–DTC Discrepancy:** Flags $\rho_b < \operatorname{median}_w(\rho_b)\cdot(1 - f_{\text{trend}})$, $|\text{CALI} - \operatorname{median}_w(\text{CALI})| > \tau_{\text{spike}}$, optional $|\partial\text{CALI}/\partial z| > \tau_{\text{deriv}}$, and Gardner-anchored `RHOB`–`DTC` density-deficit discrepancies where pad standoff pulls $\rho_b$ below sonic-predicted density.

Post-processing applies morphological gap bridging (`bridge_gap`) and shoulder dilation (`buffer_pts`), both masked so bad-hole flags never dilate into adjacent coal beds. Emits `BADHOLE` and immutable baseline `BADHOLE_BASE`.

---

## Guarded Coal Seam Flagging {#method-coal-flagging}

`coal_flagging_from_df` identifies low-density, high-neutron coal beds while rejecting shales and borehole washouts that mimic coal on `RHOB`/`NPHI`:

- **Core detection:** Threshold bounds on `RHOB` and `NPHI`, rolling-trend deviation, seam gap bridging (`bridge_gap`), and adaptive gradient shoulder recovery (`adaptive_shoulder`, `buffer_pts`) so adjacent reservoir sand shoulders are not over-flagged.
- **Hard rejection guards (rejected samples are never recovered by bridging, buffering, or shoulder tracing):**
  - **Gamma Ray:** `GR > gr_max` (default `85 gAPI`; prefers `CGR` over `GR` when available).
  - **Resistivity:** `RT < rt_min` (default `5 Ω·m`) or lacking `rt_contrast_min` contrast against surrounding beds.
  - **Sonic / PEF:** `DTC < dtc_min` or `PEF > pef_max`.
  - **Washout guards:** `DCALI > washout_dcali` or `DRHO > drho_max`.
- **Tight-Streak & Diagenetic Cement Flagging (`TIGHT_FLAG`, `TIGHT_FLAG_BASE`):** Identifies low-porosity, cemented tight streaks (calcite doggers, dolomite/ankerite/anhydrite/siderite cement, or tight quartz beds) in Step 3 Lithology & Porosity with crossplot/log-track overlays and reversible interval manual overrides (`TIGHT_FLAG_BASE` preserved):
  - **Detection Paths:** Combines the dense-matrix criterion (`NPHI <= tight_nphi_max` and `RHOB >= tight_rhob_min` or `RHOMAA >= tight_rhomaa_min`) with an optional **sonic-density cement candidate path** (`tight_sonic_candidate=True`: `DTC <= tight_dtc_max`, `NPHI <= tight_nphi_max`, `RHOB >= tight_rhob_sonic_min`; Worden et al., 2019) to capture sub-arkosic calcite-cemented sandstones where K-feldspar suppresses `RHOB` below `2.66 g/cm³`. When `tight_sonic_candidate=True`, non-pad fast `DTC` plus resistive `RT` ($\ge \max(15, r_{t,\min})\,\Omega\cdot\text{m}$) also rescues genuine tight cemented beds inside enlarged boreholes (`rescued_badhole_tight`).
  - **Guards:** Bad-hole exclusion (`tight_exclude_badhole`), `GR`/`CGR` shale guard (`tight_gr_max`) with optional **shale-neutron confirmation** (`tight_gr_shale_nphi_min`, preserving low-`NPHI` micaceous/arkosic cemented sandstones), optional `PEF` (`tight_pef_min`, auto-skipping both heavy `PEF > 10 b/e` and moderate barite mudcake where porous clean-sand median `PEF > 3.5 b/e`), deep `RT` (`tight_rt_min`), and `DTC` (`tight_dtc_max`).
  - **Matrix Partition Modes (`tight_litho_mode`):** `replace_matrix` (100% non-clay cement, legacy default), `pore_filling_fixed` (fixed pre-compactional IGV cement fraction `tight_cement_fraction` preserving detrital `VSAND`; Beard & Weyl, 1973; Houseknecht, 1987), `pore_filling_sonic_density` (closed-form 2×2 `RHOB` + Wyllie `DTC` cement fraction capped at `tight_cement_max_fraction` with fixed-IGV fallback when `DTC` is absent), or `keep` (flag only).
  - **Porosity Handling:** Recomputes `PHID`/`PHIT` naturally from the updated matrix density `RHOM`, with optional `tight_force_zero_phi` ($\phi = 0$) or `tight_sonic_poro_cap` (Raymer-Hunt-Gardner sonic porosity cap on tight rows to prevent shoulder-averaged `RHOB` phantom porosity).
- **Reversible Manual Overrides:** Well-scoped interval overrides (`keep`, `flag`, `clear`) modify `COAL_FLAG`, `TIGHT_FLAG`, and `BADHOLE` non-destructively while preserving `COAL_BASE`, `TIGHT_FLAG_BASE`, and `BADHOLE_BASE`.

---

## Multi-Stage Bad-Hole Reconstruction Chain {#method-badhole-reconstruction}

Bad-hole reconstruction runs in a strict physical dependency order **`DTC` $\to$ `RHOB` / `NPHI` $\to$ `DTS`** so each repaired curve anchors downstream stages without propagating washout errors:

### Stage 1 — Compressional Sonic (`reconstruct_badhole_dtc` $\to$ `DTC_CORR`)

- **Scopes:** `off`, `sonic_qc` (cycle skips & mud arrivals only), or `all_badhole`. Auto-converts $\mu\text{s/m} \leftrightarrow \mu\text{s/ft}$.
- **`auto` fallback cascade:**
  1. Good-hole multivariate Ridge ($R^2 \ge 0.15$ and $\text{RMSE} \le 18\,\mu\text{s/ft}$)
  2. Locally calibrated Faust relation ($\text{RMSE} \le 24\,\mu\text{s/ft}$)
  3. Relaxed Ridge
  4. Local despike interpolation
- Explicit modes: `multivariate`, `faust`, or `despike`.

### Stage 2 — Bulk Density & Neutron (`reconstruct_badhole_nd`, `reconstruct_badhole_rhob`)

- **Decoupled masks:** `RHOB` repairs all `BADHOLE & ~COAL_FLAG`; `NPHI` repairs according to `nphi_scope` (`severe_only` uses `NPHI_ENV_CORR` in mild washouts when `use_env_corr_in_mild=True`).
- **Anti-circularity contract:** Whenever `NPHI` is repaired on an interval, raw `NPHI` is stripped from `RHOB` predictors, and raw `RHOB` is never used to predict `NPHI`.
- **`auto` fallback cascade:**
  1. **Joint multi-output 5-block depth-CV Ridge** predicting `[RHOB, NPHI]` jointly to preserve N-D covariance ($R^2 \ge 0.20$ and $\text{RMSE} \le 0.18\,\text{g/cm}^3$)
  2. **Sonic anchor:** locally calibrated Gardner ($\rho_b = a\,V_p^b$) + Wyllie-$V_{\text{sh}}$/Ridge `NPHI` (using repaired `DTC_CORR`)
  3. **Crossplot physics:** `den_correction` (rebuilds water-filled `RHOB`) and inverse `neu_correction` (rebuilds water-filled `NPHI` from repaired `RHOB`)
  4. Relaxed Ridge, with isolated remaining gaps backfilled by `den_correction`.
- Explicit modes: `multivariate`, `gardner`, or `den_correction`. Emits `RHOB_DEN_CORR`, `RHOB_SYN`, `DEN_CORR_FLAG`, `NPHI_NEU_CORR`, `NEU_CORR_FLAG`.

### Stage 3 — Shear Sonic (`reconstruct_badhole_dts` $\to$ `DTS_CORR`)

- **Scopes:** `off`, `sonic_qc`, or `all_badhole`.
- **`auto` fallback cascade:** Good-hole Ridge anchored on repaired `DTC_CORR`, `RHOB_DEN_CORR`, and `GR` ($R^2 \ge 0.20$, $\text{RMSE} \le 30\,\mu\text{s/ft}$) $\to$ locally calibrated Castagna / Greenberg-Castagna mudrock line $\to$ relaxed Ridge.
- **Physical clamp:** Enforces $1.42 \le \text{DTS}/\text{DTC} \le 3.0$ so dynamic Poisson's ratio remains strictly positive.

### Calibration Guardrails Across All Stages

- **Zone-stratified calibration (`fit_by_zone=True`):** Fits each zone independently when $\ge \max(\text{min\_train\_samples}, 15)$ good-hole samples exist; sparse or washed-out zones fall back cleanly to the global well model.
- **Hydrocarbon & extrapolation guards:** Excludes hydrocarbon intervals from matrix calibration (`exclude_rt_in_hc`), counts out-of-distribution `[P01, P99]` extrapolations, and supports optional `feather_pts` boundary blending.

---

## QC & Diagnostics

- **Right-pane view:** *Badhole reconstruction* compares raw vs. repaired `DTC_CORR`, `RHOB_DEN_CORR`, `RHOB_SYN`, `NPHI_NEU_CORR`, and `DTS_CORR` with model selection & CV diagnostics.
- **Downstream safety:** HC correction automatically skips `COAL_FLAG` and `BADHOLE`; Multi-Mineral SLSQP down-weights pad logs in bad hole (`0.05` vs. `0.30`/`0.50`).

---

## Primary References

- Beard, D. C., & Weyl, P. K. (1973). Influence of Texture on Porosity and Permeability of Unconsolidated Sand. *AAPG Bulletin*, 57(2), 349–369.
- Castagna, J. P., Batzle, M. L., & Eastwood, R. L. (1985). Relationships Between Compressional-Wave and Shear-Wave Velocities in Clastic Silicate Rocks. *Geophysics*, 50(4), 571–581.
- Gardner, G. H. F., Gardner, L. W., & Gregory, A. R. (1974). Formation Velocity and Density — The Diagnostic Basics for Stratigraphic Traps. *Geophysics*, 39(6), 770–780.
- Raymer, L. L., Hunt, E. R., & Gardner, J. S. (1980). An Improved Sonic Transit Time-to-Porosity Transform. *SPWLA 21st Annual Logging Symposium*, Paper P.
- Worden, R. H., Morrall, G. T., Kelly, S., McArdle, P., & Barshep, D. V. (2019). A Renewed Look at Calcite Cement in Marine-Deltaic Sandstones: The Brent Reservoir, Heather Field, Northern North Sea, UK. *Geological Society, London, Special Publications*.
- Wyllie, M. R. J., Gregory, A. R., & Gardner, L. W. (1956). Elastic Wave Velocities in Heterogeneous and Porous Media. *Geophysics*, 21(1), 41–70.
- See [Literature & Standards Bibliography](../references.md).
