# Formation Pressure Testing (FPT) & Saturation-Height Modeling (SHF)

> **Workflow Steps:** [Multi-Well FPT & Contacts](../multi_well.md#mw-standalone-fpt), [Multi-Well Step 5 SHF](../multi_well.md#mw-step-5-shf)  
> **Code Modules:** `quick_pp.app.backend.services.fpt`, `quick_pp.fpt_remarks`, `quick_pp.saturation`, `quick_pp.core_analysis`, `quick_pp.app.backend.services.shf`  
> **Key Curves / Outputs:** `TVD`, `TVDSS`, `SW_SHF`, `TRANSITION_ZONE_FLAG`, `FWL`, `OWC`, `GOC`, `GWC`, `GUT`, `GDT`, `OUT`, `ODT`, `WUT`

---

## Mode Comparison Overview

| Subsystem | Modes / Options | Core Mechanism | Best Used When | Key Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **FPT Compartment Grouping (`group_mode`)** | `tops`/`block_system` (primary), `pressure_system`, `fault_block`, `zone`, `custom`, `none` | Groups MDT/RFT stations into hydraulic compartments from Step 1 Formation Tops tags | `tops`/`block_system` so identical zone names in different fault blocks stay separate | Runs ANCOVA inter-zone offset check (alerts at $>20\,\text{psi}$ breaks); ignores points without true `TVDSS` |
| **FPT Regression** | `ols` / `huber` / `ransac` | Linear hydrostatic gradient $P_p(z) = m_p z + c_p$ ($\rho_p = m_p / 0.433527$) | `huber`/`ransac` when supercharged or noisy stations exist | Propagates `gauge_uncertainty` and `depth_uncertainty` floor into covariance & Monte Carlo (`n = 2000`) contacts |
| **SHF Calibration Source** | `scal`, `pseudo_j`, or `choo` | Lab SCAL $P_c$/$J$ (`Leverett J`, `Skelt-Harrison`, `Cuddy`), log-calibrated `Pseudo-J`, or analytical `Choo (2010)` dual-water SHF | `scal` when lab $P_c$ exists; `pseudo_j` for log-calibrated J; `choo` for resistivity-independent dual-water SHF without SCAL | Strict `TVD`/`TVDSS` required (never substitutes `MD`); `pseudo_j` strips water-leg $S_w > 0.92$ pile-up; `choo` is locked to total basis (`PHIT`/`SWT`) |
| **FWL Optimizer** | Global Grid + Brent + optional joint SHM (`L-BFGS-B`/`Nelder-Mead`) | Minimizes `rmse`/`mae`/`huber`/`bvw` against log $S_w$ across wells | Reconciling capillary height model with resistivity logs | Supports hard MDT bounds (`mdt_tolerance`), soft MDT penalty, and per-well tilt diagnostics |

---

## FPT Hydraulic Compartments, Regression & Contact Uncertainty {#method-fpt-compartments}

- **Strict `TVDSS` & Unit Reconciliation:** Stored internally in `psi` and `m`; analyzed/displayed in `psi`/`bar`/`kPa` and `m`/`ft`. Points lacking true `TVDSS` (curve, survey, or explicit override) are skipped with a warning. Zone attribution follows priority: (1) stored zone $\to$ (2) nearest `ZONES` log sample $\to$ (3) Formation Tops intervals, with automatic `ft`/`m` mismatch detection (ratio in `(2.8, 3.6)` or `(0.27, 0.35)`).
- **Grouping & Aquifer Options:**
  - `group_by_well`: Compare per-well gradients side-by-side (`True`) vs. pool across wells (`False`).
  - `shared_regional_water`: Pools valid `WATER` stations across all compartments into one regional aquifer line while fitting `GAS`/`OIL` independently per compartment.
  - `excess_reference_mode`: Computes diagnostic excess pressure against a `shared` regional baseline or `per_group` water line.
- **QC & Log Reconciliation:**
  - Compares fitted gradients against `FPT_DENSITY_BOUNDS` and Project **Fluids** expected densities (`_fluid_system_gradient_qc`) as QC only (never alters the regression).
  - Reconciles pressure-derived `FWL` against log fluid limits (`ODT`/`GDT`/`WUT`) to flag capillary entry-pressure offsets or compartment breaks.
  - Contact write-back (`/fpt/apply-contacts`) defaults to `FWL` (since FPT intersects at $P_c = 0$, not necessarily log `OWC`/`GWC`) and converts `TVDSS` $\to$ `MD` per well.

---

## Remark-Driven Automatic FPT Quality Classification {#method-fpt-remarks-qc}

`quick_pp.fpt_remarks` (`classify_fpt_remark`, `resolve_auto_qc`) classifies service-company test remarks alongside quantitative rules:

- **Severity precedence (`_SEVERITY`):** `EXCLUDED (4) > LOST_SEAL (3) > TIGHT (2) > SUPERCHARGED (1) > VALID (0)`.
- **Hard quantitative rules:** Missing or $P \le 0$ always forces `TIGHT` (`qc_source = 'rule'`); `min_mobility` flags tight stations; `ransac_residual_threshold` (`0` = automatic $2.5 \times \text{MAD}$) flags supercharge outliers.
- **Negation awareness (`_is_negated`):** Recognizes adjacent negations (`no`, `not`, `non`, `without`, `never`, `nil`, `nor` + contractions) for negatable rules (e.g., `"not supercharged"` stays `VALID`), while non-negatable phrases (`"no seal"`, `"no flow/fluid/pressure/buildup"`) always trigger. Low mobility, `"not stabilised"`, and gauge drift remain `VALID` with a review flag.
- **Provenance protection:** `qc_source` tracks `'remark'`, `'rule'`, or `'manual'`. Manual overrides are never overwritten; editing a station's quality auto-promotes `qc_source` to `'manual'`.

---

## SCAL Saturation-Height Models (`calibration_source = 'scal'`) {#method-shf-scal-models}

Supports global (`global`) or rock-type partitioned (`per_rt`) fits across hydraulic compartments (`zone_groups` scoped by `fault_block` $\times$ `pressure_system`, with per-zone fluid regime `auto`/`oil`/`gas`/`gas_oil_water`, `goc`, and Fluid Systems densities):

1. **Reservoir-Rebased Leverett $J$ (`leverett_j`):** `Config.LEVERETT_J_CONST = 0.2166`, selectable `j_sat_mode` = `'swn'` ($J = A_J (S_w^*)^{-B_J}$) vs. `'sw'` ($J = A_J S_w^{-B_J}$), optional `j_non_crossing` monotonicity across RTs, and $S_{\text{wirr}}$ source `'lab_min'` vs. `'poro_perm'`.
2. **Skelt-Harrison (`skelt_harrison`):** Smooth 4-parameter analytical profile $S_w(h) = 1 - A \exp(-(B/(h+D))^C)$.
3. **Cuddy (`cuddy`):** Bulk-volume-water power law $\text{BVW} = \phi S_w = a\,P_c^{-b}$.

---

## Log-Calibrated Pseudo-$J$ SHF (`calibration_source = 'pseudo_j'`) {#method-shf-pseudo-j}

When SCAL capillary pressure data is unavailable or sparse, `calc_pseudo_j` / `fit_pseudo_j_params` / `sw_shf_pseudo_j` calibrate directly from evaluated logs on the project basis (`PHIT`/`SWT` or `PHIE`/`SWE` + `PERM_TRANS`, forcing `leverett_j` + `j_sat_mode = 'sw'`):

| Formulation (`pseudo_j_form`) | Definition | When to Use |
| :--- | :--- | :--- |
| **`leverett_pc`** | $J_{\text{pseudo}} = 0.2166 \dfrac{P_c(h)}{\sigma |\cos\theta|} \sqrt{\dfrac{k}{\phi}}$ | Fluid densities and reservoir IFT/contact angle are known (directly comparable to SCAL $J$) |
| **`height`** | $J_{\text{pseudo}} = h \sqrt{\dfrac{k}{\phi}}$ | IFT-free single-fluid column where height above FWL dominates |

- **Log quality gates & binning:** Filters out shale/tight/water-leg pile-up via `pseudo_j_vsh_max`, `pseudo_j_phi_min`, `pseudo_j_perm_min`, `pseudo_j_sw_min`, `pseudo_j_sw_max = 0.92`, and `pseudo_j_h_min`, with optional equal-count quantile binning in $\log(J_{\text{pseudo}})$ space (`pseudo_j_use_binning`, default `25` bins).

---

## Choo (2010) Dual-Water Analytical SHF (`calibration_source = 'choo'`) {#method-shf-choo}

Analytical, resistivity-independent dual-water saturation-height function (`sw_shf_choo`, `choo_iso_swb_curves`, `estimate_choo_fwl_from_swt` in `quick_pp.core_analysis`, SPWLA-2010-68417 eqs. 16–23) requiring no lab SCAL $P_c$ calibration:

- **Formulation:** Computes Leverett $J = 0.2166 \frac{P_c}{\sigma \cos\theta} \sqrt{k/\phi_t}$ and clay-bound-water saturation $S_{wb} = \text{clip}(1 - \phi_e/\phi_t,\ 0.001,\ 1)$, then derives entry $J_e$ and desaturation exponent $b$ from the clean-rock exponent $b_0$ (default `0.4`, clean clastic range `0.3–0.5`): $\log J_e = (2b_0 - 1)\log(1 + S_{wb}^{-1}) + \log(1 + S_{wb})$, $b = b_0 \frac{\log(1 + S_{wb}^{-1})}{3}$, and $S_{w,\text{cap}} = \min(1,\ J_e / J^b)$.
- **Basis & validity envelope:** Locked to total porosity/saturation basis (`PHIT` + `PHIE` $\to$ `SWT`, CBW included; saves `SW_CHOO` by default with optional `SHF` write-through). Valid for primary drainage in water-wet clastics; carbonates, mixed/oil-wet rock, and imbibition are out of scope.

---

## Multi-Well FWL & Contact Optimizer {#method-fwl-contact-optimizer}

`ContactOptimizer` / `optimize_fwl` in `quick_pp.saturation`:

- **Two-stage optimization:** Global grid bracket (avoiding flat aquifer/caprock plateaus) followed by bounded Brent refinement, with optional joint SHM parameter refinement (`optimize_shm_params` via L-BFGS-B / Nelder-Mead).
- **Objectives & weighting:** Loss functions `rmse`, `mae`, `huber`, or `bvw`; supports `pore_volume_weighted`, `pay_weighted`, and `equal_well_weights`.
- **MDT reconciliation & tilt diagnostics:** Accepts `mdt_fwl`, `pressure_df`, or `mdt_priors_by_zone` with hard bounds (`mdt_tolerance`) and/or soft penalty (`mdt_penalty_weight`), plus `solve_per_well` to diagnose tilted contacts or unmapped barriers.
- **Transition zone & fluid limits:** Computes `owc` (capillary entry), `ttz`, `transition_zone_thickness`, 4-state `TRANSITION_ZONE_FLAG` (`FREE_WATER`, `CAPILLARY_FRINGE`, `TRANSITION_ZONE`, `IRREDUCIBLE_HC`), and structural fluid limits (`GUT`, `GDT`, `GOC`, `GWC`, `OUT`, `ODT`, `OWC`, `WUT`, `FWL`; `WDT` intentionally omitted). Dry-run Contact Commit Preview validates cutoffs before writing to the database.

---

## QC & Diagnostics

- **Right-pane & center views:** *FPT Plot* (`FptPlotCanvas` + center-pane *FPT Analysis Track*), *SHF*, and *Multi-Well Section* (`WellSectionCanvas` with 5 track presets and progressive LOD tiering).
- **Related Gates:** [`CHK-02`](gate_checks_and_deliverables.md#method-report-gate-checks), [`CHK-07`](gate_checks_and_deliverables.md#method-report-gate-checks), [`CHK-08`](gate_checks_and_deliverables.md#method-report-gate-checks), [`CHK-11`](gate_checks_and_deliverables.md#method-report-gate-checks), and [`GATE-06`](gate_checks_and_deliverables.md#method-deliverables-gate-checks).

---

## Primary References

- Brown, A. (2003). Improved Interpretation of Wireline Pressure Data. *AAPG Bulletin*, 87(2), 295–311.
- Choo, C. F. (2010). State-of-the-Art Permeability Determination from Well Logs to Predict Drainage Capillary Water Saturation in Clastic Rocks. *SPWLA 51st Annual Logging Symposium*, SPWLA-2010-68417.
- Dake, L. P. (1978). *Fundamentals of Reservoir Engineering*, Ch. 1. Elsevier.
- Harrison, B., & Jing, X. D. (2001). Saturation Height Methods and Their Impact on Volumetric Hydrocarbon in Place Estimates. *SPE ATCE*.
- Leverett, M. C. (1941). Capillary Behavior in Porous Solids. *Trans. AIME*, 142(1), 152–169.
- Skelt, C., & Harrison, B. (1995). An Integrated Approach to Saturation Height Analysis. *SPWLA 36th Annual Logging Symposium*, Paper NNN.
- Wright, H. T., Jr., & Woody, L. D., Jr. (1955). Formation Evaluation of the Borregos and Seeligson Field. *Petroleum Transactions AIME*, SPE-512-G.
- See [Literature & Standards Bibliography](../references.md).
