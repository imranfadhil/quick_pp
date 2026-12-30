# Reservoir Summary, Cutoff Sensitivity, Log Upscaling & Probabilistic Volumetrics

> **Workflow Steps:** [Single-Well Step 6](../single_well.md#sw-step-6-ressum), [Multi-Well Step 6](../multi_well.md#mw-step-6-volumetrics)  
> **Code Modules:** `quick_pp.ressum`, `quick_pp.upscaling`, `quick_pp.uncertainty`, `quick_pp.basis`  
> **Key Curves / Outputs:** `RES_FLAG`, `PAY_FLAG`, `*_BLK`, `PHIT_P10..P90`, `SW_P10..P90`, `BVHC_P10..P90`, `STOIIP`, `GIIP`

---

## Mode Comparison Overview

| Subsystem | Modes / Options | Core Mechanism | Best Used When | Key Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Volumetric Geometry (`mode`)** | `area` vs. `grv` | `AREA` (acres $\times$ gross ft) vs. `GRV` ($10^6\,\text{m}^3 \times \text{NTG}$) | `area` for deterministic/screening maps; `grv` from 3D geomodel grid | Honors project `poro_sat_basis` (`PHIT`/`SWT` vs. `PHIE`/`SWE`); never mixes bases |
| **Volumetric Saturation (`saturation_method`)** | `log_average` vs. `shf` (1D Hypsometric) | Lumped cut-off well-log $S_w$ vs. elevation-integrated $S_{w,\text{SHF}}(h)$ | `shf` when structural crest-to-contact transition zone dominates reserves | `shf` supports `structural_dome` vs. `well_tracks` hypsometry and propagates `fwl_uncertainty` ($\pm 1\sigma$) inside LHS |
| **Contact Source (`contact_source`)** | `inherit` vs. `custom` | Auto-linked Step 5 SHF/FPT zonal/global contacts vs. manual TVDSS overrides | `inherit` for auditable end-to-end handover | Supports `auto`, `oil_and_gas`, `oil_only`, `gas_only` regimes |
| **Perm Upscaling (`perm_upscale_method`)** | `arithmetic` / `geometric` / `harmonic` / `power_law` | Cardwell-Parsons $\bar{k}_\omega = \left(\frac{\sum h_i k_i^\omega}{\sum h_i}\right)^{1/\omega}$ | `arithmetic` for $k_h$ layered flow, `harmonic` for $k_v$, `geometric`/`power_law` for effective isotropic $k$ | Always PV-weights $S_w$ and thickness-weights $\phi$, $V_{\text{sh}}$, NTG to conserve HCPV |

---

## 4-Level Flagging, Zonal Integration & Sequential Cutoff Sensitivity {#method-ressum-cutoffs}

### Hierarchical Interval Flagging (`flag_interval`)

Locked strictly to the active project basis (`PHIT`/`SWT` default, or `PHIE`/`SWE`) and prioritizing `PERM_TRANS` over `PERM`:

1. **`all`:** Every depth sample in the zone.
2. **`rock`:** $V_{\text{sh}} < V_{\text{sh,max}}$.
3. **`reservoir`:** `rock` $\land\; (\phi > \phi_{\min}) \;\land\; (k \ge k_{\min}\text{ if enabled})$.
4. **`pay`:** `reservoir` $\land\; (S_w < S_{w,\max})$ and excluding non-hydrocarbon `FLUID_TYPE`.

- **TVT vs. MD integration (`calc_reservoir_summary`, `calc_reservoir_summary_wide`):** Integrates on `TVD` (`TVT`) whenever a valid survey exists (tagged `THICKNESS_BASIS`), falling back to `MD`. Averages `Vsh`, $\phi$, and `BVHC` by thickness, averages `Sw` by **pore volume** ($\sum S_{w,i}\phi_i h_i / \sum \phi_i h_i$) to conserve HCPV, reports all 4 Cardwell-Parsons permeabilities plus $k_v/k_h$, and separates `NTG_RES` from `NTG_PAY` (water-leg `NTG_RES` must never include an $S_w$ cutoff — verified by `GATE-02`).

### 3-Stage Cascaded Cutoff Sensitivity (`cutoffs_analysis`)

Sweeps 50 steps per cutoff against baseline $\text{HCPV} = \sum h\,\phi\,(1 - S_w)$ for selectable target recovery (`90%`, **`95%` default**, or `98%`) without falling back across porosity-saturation bases:

1. **Stage 1 ($V_{\text{sh}}$):** Smallest $V_{\text{sh,cut}} \in [0.05, 0.95]$ retaining $\ge \text{target}\%$ HCPV.
2. **Stage 2 ($\phi$):** Largest $\phi_{\text{cut}} \in [0.01, 0.35]$ conditioned on optimal $V_{\text{sh,cut}}$ retaining $\ge \text{target}\%$ HCPV.
3. **Stage 3 ($S_w$):** Smallest $S_{w,\text{cut}} \in [0.20, 0.95]$ conditioned on both optimal $V_{\text{sh,cut}}$ and $\phi_{\text{cut}}$.

---

## Cardwell-Parsons Log Blocking & Geomodeling Upscaling {#method-log-blocking-upscaling}

`quick_pp.upscaling.upscale_logs` maps fine wireline logs onto cellular static/dynamic grid intervals:

- **3 Grid Modes:** Explicit `grid_edges`, regular `cell_size` (with optional `by_zone=True` snapping to formation tops), or single block per stratigraphic zone.
- **Property-specific averaging rules:**
  - Thickness-weighted arithmetic: $\phi$, $V_{\text{sh}}$, `NTG`.
  - Pore-volume-weighted: $S_w$ (strictly conserving cell $\text{BVHC}$).
  - Majority-vote: discrete `ROCK_FLAG` / facies.
  - Cardwell-Parsons permeability: $\bar{k}_{\text{arith}}$ ($\omega = 1$), $\bar{k}_{\text{geom}}$ ($\omega \to 0$), $\bar{k}_{\text{harm}}$ ($\omega = -1$), or general power-law $\omega \in [-1, 1]$, reporting anisotropy $k_v/k_h = \bar{k}_{\text{harm}}/\bar{k}_{\text{arith}}$.
- **Net-only masking & step curves:** Optional `net_only` (`reservoir`, `pay`, `rock`) restricts cell averages to net samples; writes step-profile curves `*_BLK` for visual well-to-grid comparison.

---

## Stochastic CPI Uncertainty & Multi-Well LHS Volumetrics {#method-volumetrics-and-lhs}

`quick_pp.uncertainty` uses stratified Latin Hypercube Sampling (`scipy.stats.qmc.LatinHypercube`, clipped to $[10^{-9}, 1 - 10^{-9}]$):

- **Distribution mapping (`_map_qmc_column`):** Supports constants (scalar / 1-tuple), uniform `(min, max)`, truncated normal `(min, max, mean, std)` via `truncnorm.ppf`, Triangular, and PERT distributions, with **Iman-Conover Cholesky rank-correlation** ($\mathbf{X}^* = \mathbf{X}\mathbf{L}^T$, e.g., negative $\phi$–$S_w$ correlation).
- **Single-Well Base-Anchored Stochastic CPI (`run_cpi_uncertainty`, `run_log_uncertainty`, `calc_stochastic_reservoir_summary`):** Perturbs `(a, m, n, Rw/rw_scale, rho_ma, rho_sh)` (plus per-sample `*_SIGMA` from Step 2 environmental corrections when present) anchored around the evaluated deterministic base porosity and saturation curves through vectorized `SandSiltClay` or `Carbonate` + `archie`/`waxman_smits`/`dual_water`, producing `P10`/`P50`/`P90` logs (`SW`, `PHIT`, `PHIE`, `VCLAY`, `BVHC`) and Spearman rank-correlation / variance-share Tornado rankings across 6 metrics (`hcpv`, `net`, `ntg`, `phit`, `swt`, `bvhc`).
- **Multi-Well Probabilistic Volumetrics:** Computes PRMS exceedance percentiles **P90 (1P)**, **P50 (2P)**, and **P10 (3P)** for `STOIIP`, `GIIP`, Associated Solution Gas ($R_s$), and Recoverable Reserves ($RF_o$, $RF_g$):
  - **Mode 1 (`log_average`):** Samples lumped well-log porosity and PV-weighted $S_w$ distributions split by contacts.
  - **Mode 2 (`shf` 1D Hypsometric Integration):** Integrates Step 5 Leverett-$J$ $S_{w,\text{SHF}}(h)$ across structural elevation slices from crest to contact using either `structural_dome` (conical/dome $A(z)$) or `well_tracks`, sampling `fwl_uncertainty` ($\pm 1\sigma\,\text{m}$) inside every LHS realization.

---

## QC & Diagnostics

- **Right-pane views:** Cutoff sensitivity curves, exceedance S-curves, Tornado sensitivity charts, and blocked vs. fine well tracks.
- **Related Gates:** [`CHK-04`](gate_checks_and_deliverables.md#method-report-gate-checks) (monotonic `P90 ≤ P50 ≤ P10`), [`CHK-05`](gate_checks_and_deliverables.md#method-report-gate-checks) (zero-pay consistency), [`GATE-02`](gate_checks_and_deliverables.md#method-deliverables-gate-checks) (water-leg `NTG_RES`), [`GATE-07`](gate_checks_and_deliverables.md#method-deliverables-gate-checks) (upscaling bias), and [`GATE-08`](gate_checks_and_deliverables.md#method-deliverables-gate-checks) (4-stage Static-vs-Dynamic STOIIP reconciliation).

---

## Primary References

- Cannon, S. (2016). *Petrophysics: A Practical Guide*. Wiley-Blackwell (pore-volume weighted saturation averaging).
- Cardwell, W. T., Jr., & Parsons, R. L. (1945). Average Permeabilities of Heterogeneous Oil Sands. *Trans. AIME*, 160(1), 34–42.
- Deutsch, C. V. (2002). *Geostatistical Reservoir Modeling*. Oxford University Press.
- Iman, R. L., & Conover, W. J. (1982). A Distribution-Free Approach to Inducing Rank Correlation Among Input Variables. *Communications in Statistics — Simulation and Computation*, 11(3), 311–334.
- Matheron, G. (1967). *Éléments pour une Théorie des Milieux Poreux*. Masson, Paris.
- McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). A Comparison of Three Methods for Selecting Values of Input Variables in the Analysis of Output from a Computer Code. *Technometrics*, 21(2), 239–245.
- Sobol, I. M. (2001). Global Sensitivity Indices for Nonlinear Mathematical Models and Their Monte Carlo Estimates. *Mathematics and Computers in Simulation*, 55(1–3), 271–280.
- SPE, WPC, AAPG, SPEE, SEG, SPWLA, & EAGE (2018). *Petroleum Resources Management System (PRMS)*, Version 1.01.
- Worthington, P. F., & Cosentino, L. (2005). The Role of Cutoffs in Integrated Reservoir Studies. *SPE Reservoir Evaluation & Engineering*, 8(4), 276–290.
- See [Literature & Standards Bibliography](../references.md).
