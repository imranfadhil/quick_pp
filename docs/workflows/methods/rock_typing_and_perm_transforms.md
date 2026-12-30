# Multi-Well Rock Typing & Field Permeability Transforms

> **Workflow Steps:** [Multi-Well Step 3](../multi_well.md#mw-step-3-rock-typing), [Multi-Well Step 4](../multi_well.md#mw-step-4-perm-transform)  
> **Code Modules:** `quick_pp.rock_type`, `quick_pp.geostatistics`, `quick_pp.core_analysis`, `quick_pp.app.backend.services.rock_typing`, `quick_pp.app.backend.services.perm_transform`  
> **Key Curves:** `ROCK_FLAG`, `ROCK_FLAG_CUTOFF`, `ROCK_FLAG_ML`, `CORE_FACIES_CODE`, `FZI`, `R35`, `RFN`, `PERM_TRANS`, `PERM_CLOUD_P10`, `PERM_CLOUD_P50`, `PERM_CLOUD_P90`

---

## Mode Comparison Overview

| Subsystem | Modes / Options | Core Mechanism | Best Used When | Key Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Input Source (`data_source`)** | `core` / `log` / `auto` | Core plugs (`CPORE`, `CPERM`) vs. evaluated logs (project-basis $\phi$, `PERM`) | `core` when cored key wells exist; `log` for uncored screening | Strictly prevents `PHIE` $\leftrightarrow$ `PHIT` cross-backfill in `log` mode; `core` honors badhole/mismatch/manual exclusions |
| **DRT Method (`method`)** | `fzi` / `winland` / `lucia` / `vshale` | Hydraulic Flow Units, $r_{35}$ pore-throat radius, carbonate Rock Fabric Number, or clastic $V_{\text{sh}}$ quality bins | `fzi`/`winland` for clastics; `lucia` for carbonates; `vshale` for core-limited clastics | Optional **Lucia vuggy override** (`phi_sec >= 0.02`) overrides primary FZI/Winland in vuggy carbonates |
| **Cutoff Discovery (`cutoff_method`)** | `gmm` / `lorenz` / `kmeans` | 1D GMM (`combined` BIC+Silhouette / `bic` / `silhouette`), exact DP Lorenz segmentation, or K-Means | `gmm` for statistical modes; `lorenz` for flow-capacity partitioning | Isolates non-reservoir into `ROCK_FLAG = 0` so tight/shaly/coal rock never skews reservoir fits |
| **Perm Transform (`equation_type`)** | `power_law` / `semilog_exp` / `cloud_transform` | Deterministic $k = a\phi^b$ or $k = a\cdot 10^{b\phi}$ (plus multivariate predictors) vs. stochastic $p$-field Cloud Transform | Deterministic for clean RTs; **Cloud Transform** to preserve core heterogeneity & P10–P90 spread | `constrain_physical=True` enforces $b \ge 0$, $c_{\text{VSHALE}} \le 0$, $c_{\text{SWIRR}} \le 0$; `ROCK_FLAG = 0` masked to null |

---

## Rock Typing Methods & Data Sources {#method-rock-typing-methods}

### Input Data Sources & Basis Discipline

- **`core`:** Uses `CPORE`/`CORE_POR` and `CPERM`/`CORE_PERM`, applying optional core QC exclusions (`exclude_badhole_core`, `exclude_poro_mismatch` against project-basis `PHIT`/`PHIE`, and project-level manual exclusions via `/core_exclusions`).
- **`log`:** Uses project-basis porosity (`PHIT` or `PHIE`) and `PERM`, explicitly **preventing cross-backfill** of zero/null `PHIE` shale samples with `PHIT` (or vice versa).
- **`auto`:** Uses core or evaluated logs when present; if no real permeability exists in any well, synthesizes screening curves `_EST_PHIT` and `_EST_PERM = 10^(14*phi - 1.5)`.

### Four DRT Classifiers

1. **Amaefule FZI / RQI (`fzi`, `higher_is_better=True`, `DRT 1` = best):** $\text{RQI} = 0.0314\sqrt{k/\phi}$, $\phi_z = \phi/(1-\phi)$, $\text{FZI} = \text{RQI}/\phi_z$.
2. **Winland $r_{35}$ (`winland`, `higher_is_better=True`):** $\log_{10}(r_{35}) = 0.732 + 0.588\log_{10}(k) - 0.864\log_{10}(100\phi)$.
3. **Lucia RFN (`lucia`, `higher_is_better=False`, `DRT 1` = lowest RFN $\in [0.5, 4.0]$):** Supports `use_interparticle_porosity` ($\phi_{ip} = \phi_t - \phi_{\text{sec}}$ where $\phi_{\text{sec}} = \max(0, \phi_t - \phi_{\text{sonic}})$ with automatic $\mu\text{s/m} \to \mu\text{s/ft}$ conversion when median `DT > 135`). Optional **`apply_lucia_rfn_override`** overrides primary FZI/Winland rock types in vuggy intervals ($\phi_{\text{sec}} \ge 0.02$) using `lucia_cutoffs` (`[1.5, 2.5, 3.5]`).
4. **Vshale DRT (`vshale`, `higher_is_better=False`):** Resolves shale volume (`VSHALE → VSH → VSH_GR → VSH_DN → VSH_TS → VCLAY → VCL` or `VCLAY + VSILT`); supports deterministic `propagate_vsh_cutoff_to_logs` writing `ROCK_FLAG_CUTOFF` across all uncored wells without ML.

---

## Automated Cutoff Discovery, Non-Reservoir Gate & Facies Concordance {#method-rock-typing-cutoffs}

- **`gmm` (`find_cutoffs_gmm`):** Fits 1D Gaussian Mixture Models on $\log_{10}(\text{indicator})$ for FZI/$r_{35}$ and linear scale for Lucia/$V_{\text{sh}}$ (restricting $V_{\text{sh}}$ to interior $(0.005, 0.995)$ when $\ge 8$ points exist); selects optimal $K \in [2, K_{\max}]$ by `combined` (BIC + Silhouette), `bic`, or `silhouette`; deterministically subsamples $>1{,}800$ points; uses static fallback cutoffs when $<4$ points or zero variance.
- **`lorenz` (`find_cutoffs_lorenz`):** Exact dynamic-programming piecewise-linear segmentation of Modified Lorenz & Cumulative Probability curves scored by piecewise BIC + 1D Silhouette; reports `lorenz_coeff` and `inflection_points`.
- **Non-Reservoir Gate (`ROCK_FLAG = 0`):** Optional `include_non_reservoir` isolates samples failing `non_res_phit_cutoff` (`0.05`), `non_res_vsh_cutoff` (`0.50`), `non_res_perm_cutoff` (`0.01 mD`), or `COAL_FLAG`.
- **Propagation Modes (`propagation_mode`):** `cutoff_only` (pure cutoffs), `fill_missing` (preserve cutoff DRTs, fill uncored/unbinned focused depths with saved ML classifier), or `full_ml` (ML predictions across the focused interval).
- **Geological Facies Concordance (`compute_facies_drt_comparison`):** Auto-ranks RCA `CORE_FACIES` by median `fzi` or `perm` (or custom ordinal map) and audits concordance against `ROCK_FLAG` via row-normalized contingency matrix, modal purity, Spearman $\rho$, Kendall $\tau$, quadratic weighted Cohen's $\kappa$, NMI, Cramér's $V$, and exact/$\pm 1$-class hit rate.

---

## Deterministic & Multivariate Permeability Transforms {#method-perm-transform-models}

`fit_multivariate_poroperm` / `eval_multivariate_poroperm` fit either a single **`global`** model or **`per_rt`** regressions (`ROCK_FLAG >= 1`):

- **Equations:** Power-law $k = a_k \phi^{b_k}$ or Semi-log exponential $k = a_k \cdot 10^{b_k \phi}$.
- **Multivariate predictors:** Optional `extra_predictors` subset of `['VSHALE', 'SWIRR', 'DT']` ($10^{c\cdot V_{\text{sh}}}$, $S_{\text{wirr}}^c$, $10^{c\cdot \text{DT}}$).
- **Physical sign constraints (`constrain_physical=True`):** Enforces $b \ge 0$, $c_{\text{VSHALE}} \le 0$, and $c_{\text{SWIRR}} \le 0$ (`DT` unconstrained). Manual edits violating physical sign trigger UI warnings.
- **Core parity check:** The default right-pane *Core parity* crossplot validates `PERM_TRANS` against **raw measured `CPERM`** (independent of whether the transform was fitted on core or logs), reporting $\log_{10}$ RMSE, bias, $\pm 0.5$-decade hit rate, Lin's CCC, and $R^2$.

---

## Geostatistical Cloud Transform ($p$-Field Simulation) {#method-cloud-transform}

`quick_pp.geostatistics` implements the Bashore et al. (1994) Cloud Transform to preserve realistic permeability variance and Lorenz heterogeneity that deterministic regressions smooth away:

1. **Conditional CDF Estimators (`cloud_estimator`):**
   - `power_law`: Power-law backbone plus heteroscedastic conditional residual distribution.
   - `kernel`: Locally weighted smooth monotonic CCDF with Pool-Adjacent-Violators (PAV) isotonic enforcement (`_pav_non_decreasing`) and auto or manual Gaussian bandwidth.
   - `binned`: Equal-frequency porosity quantile bins (`cloud_n_bins`, minimum 5 samples/bin). Deterministically subsamples $>3{,}000$ points.
2. **1D Vertical Variogram & $p$-Field Realizations (`fit_vertical_variogram`, `simulate_pfield_1d`):**
   - Variogram families: `exponential` (exact AR(1)), `spherical`, or `gaussian`. `cloud_auto_variogram=True` fits vertical range and nugget from normal-scored residuals along depth, with manual fallback (`cloud_vertical_range`, `cloud_nugget`).
   - Optional **Simple Kriging (Journel's method)** conditioning to exact core `CPERM` normal scores (`cloud_condition_to_core`), collocated co-simulation (`cloud_co_variable`: `none`, `VSHALE`, `SWIRR`, `DT`), and support-volume variance scaling (`cloud_variance_scale` $\in [0.25, 1.25]$).
3. **Outputs & Heterogeneity QC (`compute_cloud_qc_metrics`):** Writes `PERM_TRANS` (selected `cloud_realization_index`, or `-1` for P50 median) alongside `PERM_CLOUD_P10`, `PERM_CLOUD_P50`, and `PERM_CLOUD_P90`, auditing `variance_ratio`, `mean_log_bias`, 2-sample KS test (`ks_stat`, `ks_pvalue`), core vs. simulated Lorenz $L_c$, and `p10_p90_coverage`.

---

## QC & Diagnostics

- **Right-pane views:** *Porosity vs permeability* (with fit curves or Cloud P10/P50/P90 envelopes) and *Core parity* (`CPERM` vs. `PERM_TRANS`).
- **Related Gates:** [`CHK-09`](gate_checks_and_deliverables.md#method-report-gate-checks) (core perm parity + Cloud P10–P90/VarRatio/Lorenz), [`CHK-10`](gate_checks_and_deliverables.md#method-report-gate-checks) (project-calibrated DRTs & Facies concordance), and [`GATE-05`](gate_checks_and_deliverables.md#method-deliverables-gate-checks) (`ROCK_FLAG → SATNUM` coverage).

---

## Primary References

- Amaefule, J. O., Altunbay, M., Tiab, D., Kersey, D. G., & Keelan, D. K. (1993). Enhanced Reservoir Description: Using Core and Log Data to Identify Hydraulic (Flow) Units and Predict Permeability in Uncored Intervals/Wells. *SPE 26436*.
- Bashore, W. M., et al. (1994). Geostatistical Cloud Transform workflow for stochastic permeability simulation.
- Gunter, G. W., Finneran, J. M., Hartmann, D. J., & Miller, J. D. (1997). Early Determination of Reservoir Flow Units Using an Integrated Petrophysical Method. *SPE 38679*.
- Jennings, J. W., Jr., & Lucia, F. J. (2003). Predicting Permeability from Well Logs in Carbonates with a Link to Geology for Interwell Permeability Mapping. *SPE Reservoir Evaluation & Engineering*.
- Kolodzie, S., Jr. (1980) & Pittman, E. D. (1992). Winland $r_{35}$ pore-throat radius correlations (*SPE 9382*; *AAPG Bulletin*, 76(2), 191–198).
- Lucia, F. J. (1995, 2007). Carbonate rock-fabric classification (*AAPG Bulletin*, 79(9), 1275–1300; *Carbonate Reservoir Characterization*, 2nd ed., Springer).
- See [Literature & Standards Bibliography](../references.md).
