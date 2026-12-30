# Single-Well Empirical Permeability & DST $kh$ Calibration

> **Workflow Steps:** [Single-Well Step 5](../single_well.md#sw-step-5-perm)  
> **Code Modules:** `quick_pp.permeability`, `quick_pp.dst_calibration`  
> **Key Curves:** `PERM`, `SWIRR_BUCKLES`, `PERM_DST`, `SWIRR`, `PHIT`/`PHIE`, `VCLAY`, `VSILT`, `PHI_VUG`, `PHIT_SAND`, `VSH_LAM`, `VSH_DIS`, `CPERM`

---

## Mode Comparison Overview {#method-perm-empirical-models}

| Model | Porosity Basis | Governing Relation | Inputs | Best Used When | Key Caveat |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Choo (2010)** (`choo`) | **Always `PHIT`** *(clay-explicit)* | $k = \dfrac{A\,\phi_t^B}{10^{c_{\text{clay}} V_{\text{clay}} + c_{\text{silt}} V_{\text{silt}}}}$ | `PHIT`, `VCLAY`, `VSILT`, scalar or continuous `M_CALC` (default $c_{\text{clay}}=6, c_{\text{silt}}=3$) | Shaly clastics evaluated with Sand-Silt-Clay ternary | `autoB` computes $B = m((2/C)+1)+2$ (Choo eq. 8; $C$ is the paper's compaction factor $c$, accepting continuous `M_CALC`); `VCLAY` must be **wet** clay; do not pass `PHIE` (clay is already in the denominator). Default $A = 1.65\times10^7$, $C = 1.78$ are legacy quick_pp values, not from the paper: calibrate $A$ to core, or derive $A = 0.125\,r_g^2/10$ [nm²→mD] and $c$ (eq. 7) via `choo_prefactor_from_grain_radius` / `choo_compaction_factor` |
| **Kozeny-Carman** (`kozeny_carman`) | Project basis (`PHIT`/`PHIE`) | $k = \dfrac{\phi^3}{5 S^2 (1 - \phi)^2}$ | $\phi$, grain surface area $S$ | Clean, well-sorted unconsolidated sands | No clay or $S_{\text{wirr}}$ penalty |
| **Timur (1968)** (`timur`) | Project basis | $k = \dfrac{0.136\,(100\phi)^{4.4}}{(100\,S_{\text{wirr}})^2}$ | $\phi$, $S_{\text{wirr}}$ | Consolidated sandstones at irreducible water saturation | Sensitive to $S_{\text{wirr}}$ basis & accuracy |
| **Tixier (1949)** (`tixier`) | Project basis | $k = \left(\dfrac{250\,\phi^3}{S_{\text{wirr}}}\right)^2$ | $\phi$, $S_{\text{wirr}}$ | Classic oil-bearing sandstones | Very steep $\phi^6$ sensitivity |
| **Coates-Dumanoir (1974)** (`coates`) | Project basis | $k = \left(\dfrac{100\,\phi^2}{a}\cdot\dfrac{1 - S_{\text{wirr}}}{S_{\text{wirr}}}\right)^2$ | $\phi$, $S_{\text{wirr}}$, $a$ | Free-fluid / NMR-analogous clastics | Diverges as $S_{\text{wirr}} \to 0$ |
| **Morris-Biggs (1967)** (`morris_biggs`) | Project basis | $k = \left(\dfrac{C\,\phi^3}{S_{\text{wirr}}}\right)^2$ | $\phi$, $S_{\text{wirr}}$, fluid mode (`oil` $C=250$, `gas` $C=79$, `auto` via Step 4 `GAS_FLAG`, or `custom`) | Oil vs. gas sandstones where fluid-type constant matters | `auto` requires Step 4 `GAS_FLAG`/`FLUID_TYPE` |
| **Mod. Morris-Biggs (1967)** (`morris_biggs_modified`) | **`PHIT` + `PHIE`** *(bound-water explicit)* | $k = \left(C\,\phi_e^2 \cdot \dfrac{\max(\phi_t - V_{bwi}, 0)}{V_{bwi}}\right)^2$ | `PHIT`, `PHIE`, $V_{bwi} = \text{CBW} + \phi_e S_{\text{wirr},e}$ | Shaly sandstones where clay-bound and capillary-bound water must be tracked jointly | Uses explicit total & effective porosity pair |

### Thomas-Stieber Thin-Bed, Carbonate Vug Guard & Physical Clamping

- When `use_thomas_stieber=True` and `PHIT_SAND`/`VSH_LAM`/`VSH_DIS` exist, the clean sand-lamina permeability $k_{\text{sand}}(\phi_{t,\text{sand}}, V_{\text{sh,dis}})$ is computed first and scaled by net sand fraction: $k_h = (1 - V_{\text{sh,lam}})\,k_{\text{sand}}$.
- For carbonates (`lithology_model='carbonate'`) with separate-vug porosity `PHI_VUG`, `use_matrix_porosity=True` evaluates empirical models on matrix porosity $\max(\phi - \phi_{\text{vug}}, 0)$ so non-touching vugs do not inflate matrix permeability.
- Configurable physical bounds (`perm_min`, `perm_max`, default $10^{-4}\text{–}10^{5}\,\text{mD}$) prevent high-porosity power-law blow-ups or near-zero values from distorting geometric averages. Flagged coal seams (`COAL_FLAG` or `VCOAL >= 0.5`) and non-porous intervals ($\phi \le 0$) are clamped to $0.001\,\text{mD}$.

---

## $S_{\text{wirr}}$ Sources, Basis Conversion & Core Calibration {#method-perm-swirr-sources}

Timur, Tixier, Coates, Morris-Biggs, and Modified Morris-Biggs accept three `Swirr` input modes (with **`buckles`** as the primary single-well default):

| `Swirr` Source | Mechanism | Basis & Fallback Handling |
| :--- | :--- | :--- |
| **`buckles`** *(primary default)* | $S_{\text{wirr}}(z) = \operatorname{clip}(\text{BVW}_{\text{irr}} / \phi(z))$ | Evaluates on `PHIE` when `swirr_basis='effective'` and converts to `total` via `convert_swirr_basis` (`Swirr_t = SWB + (1 - SWB)·Swirr_e`); includes inline irreducibility/transition/wet-well QC (vs. `TVDSS`/`TVD`) and 1-click $P_{15}$ lower-envelope estimator from clean pay (`Sw <= swPayCutoff`). Optionally emits `SWIRR_BUCKLES` (never overwriting measured/SCAL `SWIRR`) to feed Bulk Volumes free-water QC. |
| **`curve`** *(preferred when independent)* | Continuous `SWIRR` / `SWI` curve (NMR or core-calibrated SCAL from `PERM_TRANS`) | `swirrBasis` (`auto` / `total` / `effective`) triggers Juhasz / Dual-Water basis conversion (`convert_swirr_basis`) when curve basis mismatches the project basis; circularity guard flags `PERM`-driven `SWIRR`; null gaps follow `constant` or `null` fallback. |
| **`constant`** *(fallback)* | Single scalar $S_{\text{wirr}}$ (with one-click presets from Multi-Well SCAL global or per-RT models) | Useful for water-bearing wells without hydrocarbon pay or quick scouting. |

- **Clay-bound water floor (`enforce_swb_floor=True`):** In `total`-porosity basis, enforces $S_{\text{wirr},t} \ge S_{wb} = 1 - \phi_e/\phi_t$ so shaly/clay-rich beds cannot receive artificially low $S_{\text{wirr}}$ and inflated permeability.

### Constrained Core Calibration (`calibrate_empirical_permeability`)

- Fits in $\log_{10}(\text{mD})$ space using bounded linear least squares (`scipy.optimize.lsq_linear`).
- When Thomas-Stieber is enabled, strips $(1 - V_{\text{sh,lam}})$ before fitting $k_{\text{sand}}$ against `CPERM`.
- `fit_exponents=False` calibrates the prefactor only; `fit_exponents=True` fits bounded exponents (requires $n \ge 3$ matched plugs for Choo, $n \ge 5$ with independent porosity and $S_{\text{wirr}}$ spread for Timur/Coates). When $\log\phi$ and $\log S_{\text{wirr}}$ are collinear ($|r| \ge 0.95$, e.g., Buckles mode), holds $c$ fixed and calibrates prefactor and porosity exponent only to avoid rank deficiency. Coal and bad-hole plugs are excluded, and `InspectorPerm` reminds users if overburden/Klinkenberg core corrections have not yet been applied in `LAB: Core & Pc Prep`.

---

## DST / Perf $kh$ Calibration (Single & Commingled) {#method-dst-kh-calibration}

`quick_pp.dst_calibration` reconciles log permeability against dynamic Drill Stem Test (DST) / production well-test $kh$ without mutating `PERM` (optional calibrated output writes to `PERM_DST`):

### 3-Tier Test $kh$ Precedence (`resolve_dst_kh`)

1. **`REPORTED`:** Directly entered well-test $kh$.
2. **`K_X_H`:** Reported average permeability $\times$ test thickness ($k_{\text{reported}} \cdot h_{\text{reported}}$).
3. **`ESTIMATED` (Oil-Only Pseudo-Steady-State Screening):**

    $$
    kh\,[\text{mD}\cdot\text{ft}] = \frac{q\,\mu\,B\,\left(\ln(r_e/r_w) - 0.75 + s\right)}{0.00708\,(\bar{p} - p_{wf})}
    $$

### Commingled Grouping, Thickness Basis & Net/Gross Fallback

- **Commingled selective perforations (`group_perf_tests`):** Rows sharing a non-empty test `name` are grouped into one logical DST. Log $kh = \sum k\,\Delta z$ (arithmetic sum for parallel flow) is integrated over the **boolean union** of perforated intervals so unperforated gaps are excluded and overlapping perf entries are never double-counted. Each sub-interval reports its fractional `kh_share`.
- **TVD vs. MD integration:** Integrates along $\Delta z_{\text{TVD}}$ ($\cos\theta$) whenever a valid directional survey exists (`thickness_basis = 'TVD'`, reporting `tvd_md_ratio`). Automatically falls back to MD in horizontal wells ($\text{TVT}/\text{MD} \le 0.05$) or when no survey is loaded.
- **Net vs. Gross:** Uses basis-aware net mask (`build_net_mask`) when cutoffs are enabled, falling back automatically to `GROSS` if zero net samples fall inside the perforations.
- **QC exclusions & alerts:** Live DST $kh$ comparison runs against either active working `PERM` or saved `PERM` without requiring a prior save. Tests marked `EXCLUDED`, `INVALID`, or `FAILED`, or having $< 3$ valid `PERM` samples, are marked unusable. Emits QC warnings when $|\log_{10}(kh_{\text{DST}}/kh_{\text{log}})| > 0.5$ (more than half a log cycle) or when repeated rows in a commingled group have conflicting test attributes.

---

## QC & Diagnostics

- **Right-pane view:** *Permeability methods* overlays Choo, Kozeny-Carman, Timur, Tixier, and Coates-Dumanoir on a $0.1\text{–}100{,}000\,\text{mD}$ log scale against `CPERM` (matched within $0.5\,\text{m}$, reporting $\log_{10}$ RMSE, bias, and factor error $10^{\text{RMSE}}$).
- **Related Gates:** [`CHK-09`](gate_checks_and_deliverables.md#method-report-gate-checks) (core permeability parity $R^2 \ge 0.40$, factor error $\le 5\times$).

---

## Primary References

- API RP 40 (1998). *Recommended Practices for Core Analysis* (2nd ed.). American Petroleum Institute.
- Buckles, R. S. (1965). Correlating and Averaging Connate Water Saturation Data. *Journal of Canadian Petroleum Technology*, 4(1), 42–52.
- Carman, P. C. (1937) & Kozeny, J. (1927). Granular-bed permeability theory (*Trans. Inst. Chem. Eng.*, 15; *Sitzungsber. Akad. Wiss. Wien*, 136(2a)).
- Choo, C. F. (2010). State-of-the-Art Permeability Determination from Well Logs to Predict Drainage Capillary Water Saturation in Clastic Rocks. *SPWLA 51st Annual Logging Symposium*, SPWLA-2010-68417.
- Coates, G. R., & Dumanoir, J. L. (1974). A New Approach to Improved Log-Derived Permeability. *The Log Analyst*, 15(1), 17–31.
- Corey, A. T. (1954). The Interrelation Between Gas and Oil Relative Permeabilities. *Producers Monthly*, 19(1), 38–41.
- Craft, B. C., & Hawkins, M. F. (1991). *Applied Petroleum Reservoir Engineering* (2nd ed.). Prentice Hall.
- Earlougher, R. C., Jr. (1977). *Advances in Well Test Analysis*. SPE Monograph Vol. 5.
- Morris, R. L., & Biggs, W. P. (1967). Using Log-Derived Values of Water Saturation and Porosity. *SPWLA 8th Annual Logging Symposium*, Paper X.
- Timur, A. (1968). An Investigation of Permeability, Porosity, and Residual Water Saturation Relationships for Sandstone Reservoirs. *The Log Analyst*, 9(4), 8–17.
- Tixier, M. P. (1949). Evaluation of Permeability from Electric-Log Resistivity Gradients. *Oil and Gas Journal*, 48(6), 113–122.
- See [Literature & Standards Bibliography](../references.md).
