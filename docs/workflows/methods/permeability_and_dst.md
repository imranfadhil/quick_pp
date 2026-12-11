# Single-Well Empirical Permeability & DST $kh$ Calibration

> **Workflow Steps:** [Single-Well Step 4](../single_well.md#sw-step-4-perm)  
> **Code Modules:** `quick_pp.permeability`, `quick_pp.dst_calibration`  
> **Key Curves:** `PERM`, `PERM_DST`, `SWIRR`, `PHIT`/`PHIE`, `VCLAY`, `VSILT`, `PHIT_SAND`, `VSH_LAM`, `VSH_DIS`, `CPERM`

---

## Mode Comparison Overview {#method-perm-empirical-models}

| Model | Porosity Basis | Governing Relation | Inputs | Best Used When | Key Caveat |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Choo (2010)** (`choo`) | **Always `PHIT`** *(clay-explicit)* | $k = \dfrac{A\,\phi_t^B}{10^{c_{\text{clay}} V_{\text{clay}} + c_{\text{silt}} V_{\text{silt}}}}$ | `PHIT`, `VCLAY`, `VSILT` (default $c_{\text{clay}}=6, c_{\text{silt}}=3$) | Shaly clastics evaluated with Sand-Silt-Clay ternary | `autoB` computes $B = m((2/C)+1)+2$; do not pass `PHIE` (clay is already in the denominator) |
| **Kozeny-Carman** (`kozeny_carman`) | Project basis (`PHIT`/`PHIE`) | $k = \dfrac{\phi^3}{5 S^2 (1 - \phi)^2}$ | $\phi$, grain surface area $S$ | Clean, well-sorted unconsolidated sands | No clay or $S_{\text{wirr}}$ penalty |
| **Timur (1968)** (`timur`) | Project basis | $k = \dfrac{0.136\,(100\phi)^{4.4}}{(100\,S_{\text{wirr}})^2}$ | $\phi$, $S_{\text{wirr}}$ | Consolidated sandstones at irreducible water saturation | Sensitive to $S_{\text{wirr}}$ basis & accuracy |
| **Tixier (1949)** (`tixier`) | Project basis | $k = \left(\dfrac{250\,\phi^3}{S_{\text{wirr}}}\right)^2$ | $\phi$, $S_{\text{wirr}}$ | Classic oil-bearing sandstones | Very steep $\phi^6$ sensitivity |
| **Coates-Dumanoir (1974)** (`coates`) | Project basis | $k = \left(\dfrac{100\,\phi^2}{a}\cdot\dfrac{1 - S_{\text{wirr}}}{S_{\text{wirr}}}\right)^2$ | $\phi$, $S_{\text{wirr}}$, $a$ | Free-fluid / NMR-analogous clastics | Diverges as $S_{\text{wirr}} \to 0$ |
| **Morris-Biggs (1967)** (`morris_biggs`) | Project basis | $k = \left(\dfrac{C\,\phi^3}{S_{\text{wirr}}}\right)^2$ | $\phi$, $S_{\text{wirr}}$, fluid mode (`oil` $C=250$, `gas` $C=79$, `auto` via `GAS_FLAG`, or `custom`) | Oil vs. gas sandstones where fluid-type constant matters | `auto` requires Step 5 `GAS_FLAG` |

### Thomas-Stieber Thin-Bed Integration & Coal Clamping

- When `use_thomas_stieber=True` and `PHIT_SAND`/`VSH_LAM`/`VSH_DIS` exist, the clean sand-lamina permeability $k_{\text{sand}}(\phi_{t,\text{sand}}, V_{\text{sh,dis}})$ is computed first and scaled by net sand fraction: $k_h = (1 - V_{\text{sh,lam}})\,k_{\text{sand}}$.
- Flagged coal seams (`COAL_FLAG` or `VCOAL >= 0.5`) and non-porous intervals ($\phi \le 0$) are clamped to $0.001\,\text{mD}$.

---

## $S_{\text{wirr}}$ Sources, Basis Conversion & Core Calibration {#method-perm-swirr-sources}

Timur, Tixier, Coates, and Morris-Biggs accept three `Swirr` input modes:

| `Swirr` Source | Mechanism | Basis & Fallback Handling |
| :--- | :--- | :--- |
| **`constant`** | Single scalar $S_{\text{wirr}}$ (with one-click presets from Multi-Well SCAL global or per-RT models) | Applied uniformly across evaluated depths |
| **`curve`** | Continuous `SWIRR` / `SWI` curve | `swirrBasis` (`auto` / `total` / `effective`) triggers Juhasz / Dual-Water basis conversion (`convert_swirr_basis`) when curve basis mismatches the project basis; null gaps follow `constant` or `null` fallback |
| **`buckles`** | $S_{\text{wirr}}(z) = \operatorname{clip}(\text{BVW}_{\text{irr}} / \phi(z))$ | Includes a 1-click $P_{15}$ lower-envelope $\text{BVW}_{\text{irr}}$ estimator from clean pay intervals |

### Constrained Core Calibration (`calibrate_empirical_permeability`)

- Fits in $\log_{10}(\text{mD})$ space using bounded linear least squares (`scipy.optimize.lsq_linear`).
- When Thomas-Stieber is enabled, strips $(1 - V_{\text{sh,lam}})$ before fitting $k_{\text{sand}}$ against `CPERM`.
- `fit_exponents=False` calibrates the prefactor only; `fit_exponents=True` fits bounded exponents (requires $n \ge 3$ matched plugs for Choo, $n \ge 5$ with porosity spread for Timur/Coates). Coal and bad-hole plugs are excluded.

---

## DST / Perf $kh$ Calibration (Single & Commingled) {#method-dst-kh-calibration}

`quick_pp.dst_calibration` reconciles log permeability against dynamic Drill Stem Test (DST) / production well-test $kh$ without mutating `PERM` (optional calibrated output writes to `PERM_DST`):

### 3-Tier Test $kh$ Precedence (`resolve_dst_kh`)

1. **`REPORTED`:** Directly entered well-test $kh$.
2. **`K_X_H`:** Reported average permeability $\times$ test thickness ($k_{\text{reported}} \cdot h_{\text{reported}}$).
3. **`ESTIMATED` (Oil-Only Pseudo-Steady-State Screening):**

   $$kh\,[\text{mD}\cdot\text{ft}] = \frac{q\,\mu\,B\,\left(\ln(r_e/r_w) - 0.75 + s\right)}{0.00708\,(\bar{p} - p_{wf})}$$

### Commingled Grouping, Thickness Basis & Net/Gross Fallback

- **Commingled selective perforations (`group_perf_tests`):** Rows sharing a non-empty test `name` are grouped into one logical DST. Log $kh = \sum k\,\Delta z$ (arithmetic sum for parallel flow) is integrated over the **boolean union** of perforated intervals so unperforated gaps are excluded and overlapping perf entries are never double-counted. Each sub-interval reports its fractional `kh_share`.
- **TVD vs. MD integration:** Integrates along $\Delta z_{\text{TVD}}$ ($\cos\theta$) whenever a valid directional survey exists (`thickness_basis = 'TVD'`, reporting `tvd_md_ratio`). Automatically falls back to MD in horizontal wells ($\text{TVT}/\text{MD} \le 0.05$) or when no survey is loaded.
- **Net vs. Gross:** Uses basis-aware net mask (`build_net_mask`) when cutoffs are enabled, falling back automatically to `GROSS` if zero net samples fall inside the perforations.
- **QC exclusions & alerts:** Tests marked `EXCLUDED`, `INVALID`, or `FAILED`, or having $< 3$ valid `PERM` samples, are marked unusable. Emits QC warnings when $|\log_{10}(kh_{\text{DST}}/kh_{\text{log}})| > 0.5$ (more than half a log cycle) or when repeated rows in a commingled group have conflicting test attributes.

---

## QC & Diagnostics

- **Right-pane view:** *Permeability methods* overlays Choo, Kozeny-Carman, Timur, Tixier, and Coates-Dumanoir on a $0.1\text{–}100{,}000\,\text{mD}$ log scale against `CPERM` (matched within $0.5\,\text{m}$, reporting $\log_{10}$ RMSE, bias, and factor error $10^{\text{RMSE}}$).
- **Related Gates:** [`CHK-09`](gate_checks_and_deliverables.md#method-report-gate-checks) (core permeability parity $R^2 \ge 0.40$, factor error $\le 5\times$).
