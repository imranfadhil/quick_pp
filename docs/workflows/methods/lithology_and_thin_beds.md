# Lithology Inversion, Thin Beds, Shale Porosity & Kerogen

> **Workflow Steps:** [Single-Well Step 3](../single_well.md#sw-step-3-litho-poro)  
> **Code Modules:** `quick_pp.lithology.sand_silt_clay`, `quick_pp.lithology.sand_shale`, `quick_pp.lithology.carbonate`, `quick_pp.lithology.multi_mineral`, `quick_pp.lithology.thin_beds`, `quick_pp.porosity`  
> **Key Curves:** `VSHALE`, `VSH_SP`, `VSAND`, `VSILT`, `VCLAY`, `VCALC`, `VDOLO`, `PHIT`, `PHIE`, `PHIS`, `PHI_VUG`, `PHIT_CONSTRUCTED`, `CHI2_ERROR`, `VSH_LAM`, `VSH_DIS`, `VSH_STR`, `PHIT_SAND`, `RSAND_TS`, `VKERO`

---

## Mode Comparison Overview {#method-lithology-models}

Saved mineral fractions (`VSAND`, `VSILT`, `VCLAY`, `VCALC`, `VDOLO`, etc.) are **matrix-relative** ($\sum V_{\text{mineral}} = 1$); the center-pane composite log plot multiplies them by $(1 - \phi_t)$ for bulk-volume display.

| Lithology Model | Core Algorithm | Required Logs | Best Used When | Key Caveat |
| :--- | :--- | :--- | :--- | :--- |
| **Sand-Silt-Clay (`ssc`)** | Modified Kuttan barycentric ternary (`siltclayratio = 0.25`) in $(\phi_N, \rho_b)$ space | `NPHI`, `RHOB` | Clastic reservoirs with distinct sand, silt, and clay end-members | Ray-dot intersection falls back to orthogonal projection when a sample plots behind fluid vertex $D$ |
| **Sand-Shale (`sand_shale`)** | Binary N-D sand-clay linear/barycentric partitioning | `NPHI`, `RHOB` | Clean two-component sand-shale sections | Cannot separate siltstone from clay |
| **Carbonate (`carbonate`)** | `single` (limestone/dolostone + clay) or `double` (calcite + dolomite + clay via `neu_den` or linearized `den_pef`) | `NPHI`, `RHOB`, optional `PEF`, `GR`, `DTC` | Limestone, dolostone, and mixed-carbonate reservoirs (with optional separate-vug porosity) | `den_pef` requires non-barite mud; pure-shale singularity guarded at `vcld >= 0.98` |
| **Multi-Mineral (`multi_mineral`)** | Vectorized 2-stage Active-Set Bounded Least Squares (`two_stage=True`) or single-stage `SLSQP` over up to 22 minerals | $\ge 2$ of `GR`, `NPHI`, `RHOB`, `PEF`, `DTC`, `POTA`, `THOR`, `URAN`, optional `RT` | Complex mixed lithologies (carbonates + anhydrite + pyrite + feldspars + heavy minerals) | Warns if under-determined ($n_{\text{logs}} + 1 < n_{\text{vars}}$); `phit_source` toggles `method` vs. `PHIT_CONSTRUCTED` |
| **Shale Volume Only (`vsh_gr`)** | GR / CGR / SP clay-only volume | `GR` / `CGR` / `SP` | Screening runs without nuclear density-neutron logs | Excluded from Multi-Well Batch Evaluation |

### Shale Indicator Sources & Interactive Calibration

- **5 `Vsh` sources (`GammaSource`):** `gr`, `cgr`, `derived_cgr` ($a_{\text{Th}}\cdot\text{THOR} + a_K\cdot\text{POTA}$), `sp` (`normal`/`reversed` polarity + auto-detrend), and `min_gr_sp` ($\min(V_{\text{sh,GR}}, V_{\text{sh,SP}})$ for radioactive feldspathic/micaceous/uranium-bearing sands).
- **Calibration scopes (`VshCalibrationPanel`):** `shale_sand`, `shale_only`, `all`, or `brushed` lasso selection, calibrating `VSH_GR` against `VSH_DN` with RMSE, bias, and Lin's CCC grading.

---

## Multi-Mineral Solver Architecture {#method-multi-mineral-solver}

`quick_pp.lithology.multi_mineral` solves constrained weighted least-squares mineral inversion across up to 22 selectable minerals:

$$
\min_{\mathbf{v}} \sum_{j=1}^N w_j \left( \frac{\sum_{i=1}^M A_{ji} v_i - b_j}{\sigma_j} \right)^2 \quad \text{s.t.} \quad \sum_{i=1}^{M+1} v_i = 1, \quad 0 \le v_i \le 1
$$

- **Two-stage vs. single-stage solver:**
  - **`two_stage=True` (default when `RT` is passed):** Stage 1 solves linear lithology + total porosity (`WATER` only) via vectorized primal-dual Active-Set Bounded Least Squares on the simplex; Stage 2 partitions pore space into water and hydrocarbon using non-linear saturation (`waxman_smits`, `sandsiltclay_waxman_smits`, or `dual_water`).
  - **`solver='slsqp'`:** Forces single-stage non-linear SLSQP across all minerals and fluids simultaneously.
- **Channel linearization & scaling:** Uses volumetric photoelectric absorption $U = \text{PEF}\cdot\rho_b = \sum_i V_i U_i$; supports `uncertainty` scaling ($1/\sigma_k$) vs. `percentile` scaling ($1/(P_{95}-P_{05})$) and an optional `PHIT_GUIDE` Gaussian prior.
- **Compressional sonic forward model (`sonic_model`):** Supports linear Wyllie time-average (`wyllie`, default) or nonlinear **Raymer-Hunt-Gardner (1980)** velocity mixing (`rhg` via `raymer_hunt_gardner_dtc`: $1/\Delta t_{\text{RHG}} = (1-\phi)^2/\Delta t_{ma} + \phi/\Delta t_f$) for improved sonic-density consistency in consolidated clastic/carbonate sections.
- **Flag-gated sub-models & per-zone configurations (`zone_configs`):** Supports gating specialized mineral subsets to flagged intervals (e.g., restricting cement or accessory minerals to `TIGHT_FLAG` or `COAL_FLAG` intervals) and overriding mineral suites, presets, or bounds per stratigraphic zone via `zone_configs`.
- **Bad-hole per-channel de-weighting & barite-PEF exclusion:** Strongly down-weights pad sensors (`RHOB`, `PEF`, `U` $\to 0.05$) and moderately down-weights `NPHI` ($0.30$) and `DTC` ($0.50$). Automatically drops/masks barite-affected `PEF` (`PEF > 10 b/e`, barite hole sections, or moderate barite mudcake where porous clean-sand median `PEF > 3.5 b/e`).
- **4-Log Sub-Arkose + Calcite Preset (`mineral_preset='brent_subarkose_calcite_4log'`):** Parsimonious 3-solid + fluid model (`QUARTZ` sub-arkose host at $2.64\,\text{g/cm}^3$ / $57.5\,\mu\text{s/ft}$, `CALCITE` at $2.71\,\text{g/cm}^3$ / $47.5\,\mu\text{s/ft}$, `SHALE`) solved over `GR`, `NPHI`, `RHOB`, and `DTC` (5 equations, 4 unknowns $\to$ 1 redundant QC degree of freedom, excluding `PEF`) for quantifying continuous partial-to-pervasive calcite cementation when `PEF` is missing or barite-corrupted (Worden et al., 2019).
- **Porosity source toggle (`phit_source`):** Selects `method` (the chosen Step 3 porosity equation, default) or `multi_mineral` (the solver's `PHIT_CONSTRUCTED`, falling back to `method` where missing).
- **Diagnostics:** Exposes `last_diagnostics` (convergence status, DoF check, and sample-wise `CHI2_ERROR`).

---

## Carbonate Models & Separate-Vug Porosity {#method-carbonate-and-vugs}

- **Single- vs. Double-Mineral Carbonate:**
  - `single`: Limestone–Clay or Dolostone–Clay with selectable `vclay_source` (`gamma` or `neu_den`).
  - `double`: Calcite–Dolomite–Clay solved via Neutron–Density (`neu_den`) or linearized Photoelectric Absorption (`den_pef`, clay-corrected volumetric $U = \text{PEF}\cdot\rho_b$). Automatically guards pure-shale singularities (`vcld >= 0.98`) and falls back gracefully when barite mud corrupts `PEF`.
- **3 Separate-Vug Porosity Models (`sep_vug_poro` $\to$ `PHI_VUG`):** Compares total porosity $\phi_t$ against sonic porosity $\phi_s$ (`PHIS`):
  - `base` (Lucia and Conti, 1987; requires compressional slowness $\Delta t_c$ in $\mu s/ft$):

    $$
    \phi_{\text{vug}} = 10^{4.09 - 0.145(\Delta t_c - 141.5\phi_t)}
    $$

  - `power` (Wang-Lucia, 1993): $\phi_{\text{vug}} = (\phi_t / \phi_s)^\alpha (\phi_t - \phi_s)$
  - `quadratic`: $\phi_{\text{vug}} = (\phi_t - \phi_s) + p\,(\phi_t - \phi_s)^2$

  Outputs are clipped to $[0,\phi_t]$. The primary source for the `power` and `quadratic`
  parameterizations and their coefficients has not been verified; treat these as empirical,
  project-specific forms rather than universal correlations.

---

## Thin-Bed Thomas-Stieber & Hagiwara Tensor Resistivity {#method-thomas-stieber}

`quick_pp.lithology.thin_beds.ThinBeds` resolves laminated sand-shale sequences where vertical tool resolution blurs thin productive sand beds:

- **4-vertex $(V_{\text{sh}}, \phi_t)$ partitioning:**
  - Samples **below** the laminated line $\phi_{\text{lam}} = \phi_{\text{sd}} + (\phi_{\text{sh}} - \phi_{\text{sd}}) V_{\text{sh}}$ partition into laminated + dispersed shale (`VSH_LAM`, `VSH_DIS`).
  - Samples **above** $\phi_{\text{lam}}$ (bounded by $\phi_{\text{str}} = \phi_{\text{sd}} + \phi_{\text{sh}} V_{\text{sh}}$) partition into laminated + structural shale (`VSH_LAM`, `VSH_STR`).
  - Emits sand-lamina porosity `PHIT_SAND` and thin-bed effective porosity `PHIE_TS`.
- **Hagiwara (1995/1997) macro/micro anisotropic resistivity:** Solves horizontal ($R_h$) and vertical ($R_v$) conductivity tensors (`sand_resistivity_macro`, `sand_resistivity_micro` with relative dip $\theta$) for true sand-lamina resistivity `RSAND_TS`, consumed by Steps 4 and 5 when `use_thomas_stieber=True`.

---

## Porosity Methods, 3-Tier Shale Porosity & Kerogen Stripping {#method-shale-porosity-and-kerogen}

- **7 Porosity Methods:** `den` (supports project-scoped Core Grain Density `RHOM` override and continuous $\rho_{fl}$), `neu_den` (piecewise two-slope SSC vs. single-slope Sand-Shale/Carbonate), `sonic_wyllie`, `sonic_hunt_raymer`, `avg_weighted` ($(2\phi_D + \phi_N)/3$), `avg_arithmetic` ($(\phi_D + \phi_N)/2$), and `avg_gaymard` ($\sqrt{(\phi_D^2 + \phi_N^2)/2}$).
- **3-Tier Shale Porosity (`estimate_shale_porosity`):**
  1. **Tier 1:** Rolling-median `PHIT` compaction trend in pure shale ($V_{\text{sh}} \ge 0.65$; relaxes to $\max(0.50, Q_{80})$ if $< 5$ shale samples).
  2. **Tier 2:** Wet-clay density endpoint.
  3. **Tier 3:** Legacy N-D separation fallback ($\ge \max(0.05, Q_{75})$ and $\phi_N \ge 0.15$, else $0.15$).
- **Kerogen Stripping (`kerogen_corrected_density_porosity`, `kerogen_strip_logs`):** Strips solid bulk kerogen `VKERO` ($\rho_{\text{kerogen}} = 1.20\,\text{g/cm}^3$, $\phi_{N,\text{kerogen}} = 0.65$) from `RHOB`/`NPHI` and rescales remaining matrix porosity by $(1 - V_{\text{kero}})$.

---

## QC & Diagnostics

- **Right-pane views:** *NPHI-RHOB*, *RHOB-PEF*, *M-N*, *Th-K*, *PEF-K*, *PEF-Th/K*, *Vsh calibration*, *Thomas-Stieber*, and *Porosity methods* (comparing all 7 methods + Core Grain Density `CGD` / `RHOM` overlay vs. `CPORE` within $0.5\,\text{m}$, excluding `COAL_FLAG` and `BADHOLE`).
- **Related Report Gate:** [`CHK-03`](gate_checks_and_deliverables.md#method-report-gate-checks) (Core-to-Log Porosity parity $R^2 \ge 0.40$, $\text{RMSE} \le 0.040\,\text{v/v}$).

---

## Primary References

- Asquith, G., & Krygowski, D. (2004). *Basic Well Log Analysis* (2nd ed.). AAPG Methods in Exploration 16.
- Bateman, R. M. (2012). *Openhole Log Analysis and Formation Evaluation* (2nd ed.). SPE.
- Hagiwara, T. (1995, 1997). Thinly laminated sand/shale induction & macroscopic anisotropy analysis (*SPE Formation Evaluation*; SPE 38669-MS).
- Kuttan, K., Stockbridge, C. P., Crocker, H., & Remfry, J. G. (1980). Log Interpretation in the Malay Basin. *SPWLA 21st Annual Logging Symposium*, pp. 1–27.
- Larionov, V. V. (1969), Stieber, S. J. (1970), & Clavier, C. (1971). Nonlinear gamma-ray shale-volume transforms.
- Lucia, F. J., & Conti, R. D. (1987). *Rock Fabric, Permeability, and Log Relationships in an Upward-Shoaling, Vuggy Carbonate Sequence*. Geological Circular 87-5, Bureau of Economic Geology, UT Austin.
- Moran, J. H., & Gianzero, S. (1979). Effects of Formation Anisotropy on Resistivity-Logging Measurements. *Geophysics*, 44(7), 1266–1286.
- Passey, Q. R., et al. (1990) & Schmoker, J. W. (1979). Organic richness and kerogen density modeling (*AAPG Bulletin*, 74(12) & 63(9)).
- Ramli, A. H. A., Untam, E. F., Kyi, K. K., & Bonnye, Y. (2008). Sand Silt Clay Petrophysical Model for Evaluating Shaly Sand Reservoirs in the Malay Basin. *SPWLA Regional Technical Forum*, Bangkok.
- Raymer, L. L., Hunt, E. R., & Gardner, J. S. (1980). An Improved Sonic Transit Time-to-Porosity Transform. *SPWLA 21st Annual Logging Symposium*, Paper P.
- Thomas, E. C., & Stieber, S. J. (1975). The Distribution of Shale in Sandstone Reservoirs and Its Effect upon Porosity. *SPWLA 16th Annual Logging Symposium* / SPE 4735.
- See [Literature & Standards Bibliography](../references.md).
