# Core Conditioning, Grain Density, Auto-Facies & SCAL / Rel-Perm

> **Workflow Steps:** [Single-Well Step 1](../single_well.md#sw-step-1-ancillary), [Core & Pc Prep](../single_well.md#sw-standalone-core-pc), [Multi-Well SCAL & Rel-Perm](../multi_well.md#mw-standalone-scal-relperm)  
> **Code Modules:** `quick_pp.core_analysis`, `quick_pp.core_description`, `quick_pp.scal`, `quick_pp.app.backend.services.scal`  
> **Key Curves / Outputs:** `CPOR_SHIFTED`, `CPERM_SHIFTED`, `SV_EST`, `PP_EST`, `NU_DYN`, `NCS_EST`, `RHOM`, `CORE_FACIES`, `SWIRR`, `SWOF`, `SGOF`

---

## Mode Comparison Overview

| Subsystem | Modes / Options | Core Mechanism | When to Use | Key Guardrail |
| :--- | :--- | :--- | :--- | :--- |
| **Core Depth Shift** | `affine` vs. `tie-points` | Constant shift + pivot stretch vs. piecewise linear warp $\Delta z(\text{MD})$ | `affine` for single core barrel; `tie-points` for multi-run core stretch/loss | Flags inverted/duplicate tie points; flags narrow core spread where $R^2$ is unreliable |
| **Overburden Stress** | `constant NCS` vs. `log-based stress profile` | Fixed confining stress vs. log-integrated `SV_EST`, `PP_EST`, `NU_DYN`, `NCS_EST` | Log-based for thick/deep or overpressured intervals | `NU_DYN` requires paired `DTC + DTS` (both-or-neither); always reads ambient baseline (`_AMB`/`_ORI`) |
| **Compaction Model** | `exponential` / `power_law` / `kozeny_carman` | David (1994), Jones & Owens (1980, ref $400\,\text{psi}$), or Amaefule (1993) | Match core rock mechanics (`sandstone`, `friable_sandstone`, `carbonate` presets) | Prevents double-correction on re-runs |
| **Klinkenberg Slippage** | `b_factor` / `jones_owens` / `sampath_keighin` | Explicit $b_K$, $12.64\,k_{\text{air}}^{-0.33}$, or $13.85\,(k_{\text{air}}/\phi)^{-0.53}$ | Converting air permeability $k_{\text{air}}$ to liquid $k_\infty$ | Required before comparing $k_{\text{core}}$ to log/DST permeability |
| **Grain Density ($\rho_{ma}$)** | `multivariate` (Ridge/Huber IRLS) vs. `single` (anchored linear) | Standardized multi-log robust regression vs. clean-anchored gamma slope | `multivariate` default (handles heteroscedastic radioactive GR) | Reports VIF & Breusch-Pagan $p$; inference clamps to $[2.55, 3.00]\,\text{g/cm}^3$ |
| **Dynamic Rel-Perm** | `Corey` / `Brooks-Corey` / `LET` | Normalize-average-denormalize per `PRT` + field-wide `'all'` pool | `LET` for S-shaped measured kr; `Corey` for sparse lab sets | **Silent fallback:** `LET` automatically downgrades to `Corey` per phase if points are insufficient |

---

## Core-to-Log Depth Shifting {#method-core-depth-shift}

- **Transform modes (`CoreDepthShiftPanel`):**
  - `affine`: Constant shift $\delta$ plus optional stretch/compress factor (`coreStretchFactor` $\in (0.5, 2.0)$) about a pivot depth, applied to `all` plugs or `active-zone`.
  - `tie-points`: Interactive `(core_depth, log_depth)` pairs defining a piecewise linear warp $\text{MD}_{\text{shifted}} = \text{MD}_{\text{core}} + \Delta z(\text{MD})$ with per-segment distortion checks (`analyzeTiePointSegments`) flagging inverted or duplicate core depths.
- **Diagnostics:** Auto-detects core runs (`3 m` gap threshold), computes a live 1D lag correlogram (`poro`, `perm`, or `combined`, optional `allowAutoStretch`), and reports baseline vs. shifted RMSE, unbiased RMSE, bias, Nash-Sutcliffe $R^2$ against the 1:1 line, Lin's CCC, and Pearson $r$. Permeability is floored at $10^{-3}\,\text{mD}$ before $\log_{10}$; narrow core ranges ($\sigma_\phi < 0.02$ or $\sigma_{\log_{10}k} < 0.5$) are explicitly flagged because $R^2$ loses meaning there.

---

## Overburden Stress, Klinkenberg, CBW & Lab $P_c$ Scaling {#method-core-overburden-klinkenberg}

- **Lithology presets:** `sandstone` ($C_\phi = 4.5\times 10^{-6}$, $C_k = 3.0\times 10^{-5}\,\text{psi}^{-1}$), `friable_sandstone` ($8.0\times 10^{-6}$ / $4.0\times 10^{-5}$), `carbonate` ($2.5\times 10^{-6}$ / $1.5\times 10^{-5}$).
- **Log-derived stress profile (`estimate_log_stress_profile`):** Integrates `RHOB` over positive-down `TVD` for vertical stress `SV_EST`, applies pore-pressure gradient (`PP_EST`), Biot $\alpha$, and uniaxial-strain dynamic Poisson's ratio `NU_DYN` from paired `DTC + DTS` (or scalar $\nu$) to yield mean effective confining stress `NCS_EST` interpolated to plug depths.
- **Humidity-dried & Dean-Stark CBW reconciliation:** `humidity_to_total_porosity` and `dean_stark_cbw_correction` (3-tier $S_{wb}$ resolution + `reported_on_humidity_poro` denominator fix) align lab drying protocols with the project [Porosity–Saturation Basis](../index.md#porosity-saturation-basis-contract).
- **Ambient-baseline lock:** `correct_core_data` always reads from stored ambient baselines (`CPORE_AMB`, `CPERM_AIR`, `*_ORI`) so repeated runs never double-correct core plugs.
- **Lab-to-Reservoir $P_c$ scaling (`pc_lab_to_reservoir`):**

  $$P_{c,\text{res}} = P_{c,\text{lab}} \cdot \frac{(\sigma |\cos\theta|)_{\text{res}}}{(\sigma |\cos\theta|)_{\text{lab}}} \cdot \sqrt{\frac{k_{\text{amb}}/\phi_{\text{amb}}}{k_{\text{res}}/\phi_{\text{res}}}}$$

  Automatically incorporates the overburden Leverett-$J$ pore-throat compaction factor when overburden corrections were applied, preserves `pc_lab`, and never guesses lab fluid systems from pressure thresholds.

---

## Project-Scoped Grain / Matrix Density Correlation {#method-grain-density-correlation}

Overrides mineral-model $\rho_{ma}$ in Step 3 density porosity and persists `RHOM`:

- **Anchored single-driver (`fit_grain_density_correlation`):**

  $$\rho_{ma}(z) = \rho_{ma,\text{clean}} + k \cdot \left(\text{driver}(z) - \text{driver}_{\text{clean}}\right)$$

  Anchors clean sand at $\rho_{ma} \approx 2.65\,\text{g/cm}^3$ with column fallback (`driver_col → CGR → SGR → GR → GAMMA`; grain density `CGD → GRDEN → RHOG → RHOMAA`).
- **Multi-log Ridge / Huber IRLS (`fit_grain_density_correlation_multivariate`, default):**

  $$\rho_{ma}(z) = b_0 + \sum_j \beta_j \frac{\text{log}_j(z) - c_j}{s_j}$$

  Robustly standardizes selectable drivers (`CGR`, `SGR`, `GR`, `RHOB`, `NPHI`, on-demand Burke `M_LITH`/`N_LITH`, `AI` with Gardner sonic fallback, `DPHI`) by median/IQR and fits Ridge ($\alpha = 1.0$) with Huber IRLS (`huber_delta = 1.345`, `max_iter = 25`, $n \ge 4$). Preferred whenever total `GR` is heteroscedastic (mica, glauconite, heavy minerals).
- **Diagnostics & provenance:** Returns `r2`/`rmse`/`mae`, outlier-resistant `robust_rmse`/`robust_mae`/`resid_mad`, per-driver `vif` ($>10$ flags collinearity), `breusch_pagan_stat`/`breusch_pagan_p` (heteroscedasticity test), and `native_slopes`. At inference, non-finite drivers default to $z = 0$ (clean-sand intercept) clamped to $[2.55, 3.00]\,\text{g/cm}^3$, and porosity responses include a `grain_density_correlation` provenance block (`points_replaced`, `delta_mean`, `delta_abs_mean`).

---

## Deterministic Core Description Auto-Facies Parser {#method-core-description-autofacies}

`quick_pp.core_description` (`parse_core_descriptions`, `classify_core_descriptions`, `derive_facies_labels`) converts terse geological core descriptions into ordinal `CORE_FACIES` labels:

1. **Clause splitting & sequential blanking:** Splits on `[,;+\n\r]+` against `Config.CORE_DESCRIPTION_VOCAB` with context disambiguation (`"m/f gn"` = grain size vs. `"lt gr"` after colour/slash = grey), isolates minor qualifiers (`occ`, `little`, `some` $\to$ `minor_features`, excluded from primary facies), and resolves `"as above"` / `"ditto"` rows by well and depth.
2. **Worst-group-wins (`assign_facies_group`):** Evaluates `Config.CORE_FACIES_GROUPS` best-to-worst so limiting reservoir controls (cement, clay matrix, heterolithic laminae, poor sorting downgrading effective grain class by 1 step) dominate.
3. **Hierarchical backoff (`derive_facies_labels`):** Progresses Levels 1 $\to$ 3 (`lithology + grain_size` $\to$ $+1$ modifier $\to$ up to 4 modifiers prioritized as `FRACTURED`/`VUGGY` $>$ cement $>$ matrix $>$ structure $>$ accessory), backing off if support $< \text{min\_class\_size}$ (else `'Other'`; unrecognized lithology with `RUBBLE` $\to$ `'Rubble'`).

---

## Static SCAL, $S_{\text{wirr}}$ & Profile-Likelihood $S_{wr}$ {#method-scal-pc-swirr}

- **Test-method & fluid-mismatch QC:** Groups plugs by test method (`micp`, `porous_plate`, `centrifuge`, `other`) $\times$ cycle (`drainage`, `imbibition`), flags `fluid_mismatch` (e.g., MICP paired with non-MICP lab fluid) with 1-click remediation, warns when pooling disparate methods, and compares Method $\times$ RT spread.
- **$S_{\text{wirr}}$ extraction & parametric correlations:** Extracts plug $S_{\text{wirr}}$ via `cutoff_pc` (max $P_c$ cutoff) or `interp_pc` (interpolate at reference $P_c$), then fits global or per-`PRT` models (`rqi_power` $a\sqrt{k/\phi}^{-b}$, `semilog_k` $a - b\log_{10}k$, or `timur` $a\phi^b/k^c$) clamped to `[swirrMin, swirrMax]`.
- **Leverett $J$ & profile-likelihood Huber $S_{wr}$ (`fit_j_sw_with_swr`):** Fits $J = a\left(\frac{S_w - S_{wr}}{1 - S_{wr}}\right)^{-b}$ via profile-likelihood Huber M-estimation with an approximate 95% profile uncertainty interval on $S_{wr}$ (using plug-level design effect and fixed lab-$S_{wn}$ edge weights).
- **Pore-Throat Size Distribution (`plot_ptsd_by_prt`):** Computes Washburn pore-throat radius from reservoir $P_c$, plotting $dS_{wn}/d(\log_{10} R)$ grouped by `PRT` (excluded plugs remain visible as dotted traces).

---

## Dynamic Relative Permeability & Simulator `SWOF` Decks {#method-relperm-and-swof}

- **Normalize-Average-Denormalize (`fit_relperm_by_rock_type`):** Excludes measured tests with $< 3$ points or mobile saturation span $1 - S_{wc} - S_{or} \le 0.05$. Normalizes each test by its own endpoints, pools normalized points per `PRT` **and** into a field-wide `'all'` pool, fits `Corey`, `Brooks-Corey`, or `LET` shape with endpoints anchored at $1.0$, and denormalizes using `mean` or `median` endpoints (`anchor_endpoints`).
- **Silent `LET` $\to$ `Corey` fallback:** If `model == 'let'` lacks sufficient data points for either water or oil phase, `_fit_relperm_normalized` automatically falls back to `Corey` for that phase (and the UI downgrades that RT's saved set to `'corey'` with a notice). Missing measured $k_{rw,\max}$/$k_{ro,\max}$ retains the active UI endpoint.
- **Fractional flow & simulator decks:** Computes Buckley-Leverett fractional flow $f_w(S_w)$ and generates validated monotonic simulator tables (`generate_swof_table`, `generate_sgof_table`, `generate_swfn_sgfn_tables`, `generate_jfunc_table`, `extract_endscale_endpoints`, `estimate_rock_compressibility`).

---

## QC & Diagnostics

- **Right-pane views:** *Core QC*, *Grain density*, *Swirr & Pc fit*, *Pore Throat by PRT*, and *Rel-Perm*.
- **Related Gates:** [`CHK-03`](gate_checks_and_deliverables.md#method-report-gate-checks), [`GATE-03`](gate_checks_and_deliverables.md#method-deliverables-gate-checks) (`SWOF`/`SGOF` monotonicity), and [`GATE-04`](gate_checks_and_deliverables.md#method-deliverables-gate-checks) (uncalibrated fallback disclosure).
