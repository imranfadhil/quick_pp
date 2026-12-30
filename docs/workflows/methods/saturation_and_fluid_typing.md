# Fluid Saturation Evaluation, $m(\phi)$, Flushed-Zone $S_{xo}$ & Fluid Typing

> **Workflow Steps:** [Single-Well Step 4](../single_well.md#sw-step-4-saturation)  
> **Code Modules:** `quick_pp.saturation`, `quick_pp.fluid_type`, `quick_pp.basis`  
> **Key Curves:** `SWT`, `SWE`, `SXOT`, `SXOE`, `SXO_TIER`, `CBW`, `BVWE`, `BVW`, `BVW_IRR`, `BVHC`, `BVH_RES`, `BVH_MOV`, `M_CALC`, `FLUID_TYPE`, `HC_FLAG`, `HC_TYPE_FLAG`, `GQ_FLAG`, `GAS_WH`, `GAS_BH`, `GAS_CH`, `GAS_GQR`, `GAS_C1_C2`, `GAS_C1_C3`, `RHO_HC`

---

## Mode Comparison Overview {#method-saturation-models}

Every model writes **both** `SWT` and `SWE` using exact Hydrocarbon Pore Volume (HCPV) conservation ($\phi_t(1-S_{wt}) = \phi_e(1-S_{we})$, $S_{wb} = 1 - \phi_e/\phi_t$):

| Model | Native Basis | Clay Conduction Mechanism | Best Used When | Key Parameters |
| :--- | :---: | :--- | :--- | :--- |
| **Archie** | Total (`SWT`) | None (clean matrix) | Clean sands and low-clay carbonates | $a, m, n, R_w$ |
| **Waxman-Smits** | Total (`SWT`) | Counter-ion excess conductivity $B\,Q_v / S_{wt}$ | Shaly sands with CEC, $Q_{vn}$, or $BQ_v$ calibration | $a^*, m^*, n^*, R_w, Q_v, B$ |
| **Dual Water** | Total (`SWT`) | Parallel free-water ($1/R_w$) + clay-bound-water ($S_{wb}/R_{wb}$) conductivity | Shaly sands where $R_{\text{sh}}$ and $\phi_{\text{sh}}$ are well defined (no lab CEC needed) | $a, m_0, n, R_w, S_{wb}, R_{wb}$ |
| **Simandoux** | Effective (`SWE`) | Additive shale conductivity $(V_{\text{sh}}/R_{\text{sh}}) S_w$ | Dispersed/laminated shaly sands in moderate-salinity brine | $a, m, n, R_w, V_{\text{sh}}, R_{\text{sh}}$ |
| **Indonesian (Poupon-Leveaux)** | Effective (`SWE`) | Empirical cross-term $\sqrt{V_{\text{sh}}^{2-V_{\text{sh}}}/R_{\text{sh}}}$ | Fresh-water shaly sands with high $V_{\text{sh}}$ | $a, m, n, R_w, V_{\text{sh}}, R_{\text{sh}}$ |

- **Optional guards:** `enforce_swb_floor` clamps $S_{wt} \ge S_{wb} = 1 - \phi_e/\phi_t$; `exclude_source_rock_pay` masks shale-gated organic source rock (`TOC >= 2 wt%`) from hydrocarbon pay; `use_thomas_stieber=True` substitutes `RSAND_TS`, `PHIT_SAND`, and `VSH_DIS` into sand-lamina evaluation and `BQv` fits.

---

## Dual Water & Waxman-Smits Sub-Modes {#method-dual-water-waxman-smits}

### Dual Water (`dual_water_saturation`, `estimate_rwb`)

- **Solver:** Uses the exact closed-form quadratic root when $n = 2$ and a guaranteed-monotonic 60-step bracketed bisection solver for general $n > 0$. When total conductivity falls below the clay-bound water floor ($S_{wt} < S_{wb}$), transitions continuously to pure bound-water Archie.
- **`swbMode`:** `phie_phit` ($1 - \phi_e/\phi_t$), `vsh_phish` ($V_{\text{clay}}\phi_{\text{sh}}/\phi_t$), or `constant`.
- **`rwbMode`:**
  - `shale` (pure-shale calibration): $R_{wb} = \phi_{t,\text{sh}}^m R_{\text{sh}} / a$.
  - `clavier_temp` (Clavier-Arps temperature scaling): $R_{wb}(T) = 0.146 \cdot \frac{25 + 21.5}{T + 21.5}$.
  - `constant`: user scalar.
  - Emits a salinity-reversal warning whenever $R_{wb} > R_w$.

### Waxman-Smits `Qv` & `B` Modes

- **`qvMethod`:**
  - `cec`: Computes $Q_v = \text{CEC}\,(1 - \phi_t)\,\rho_{\text{ma,clay}}\,V_{\text{clay}} / \phi_t$.
  - `qvn` (Juhasz 1981): Uses normalized $Q_{vn}$ via `normalized_waxman_smits_saturation` with $B\,Q_{v,\text{sh}}$ calibrated directly in adjacent pure shales (no lab CEC required).
  - `crossplot`: Interactive `BQv` crossplot calibration supporting `selection`, `pinned`, `zone`, and `depth` interval scopes with `auto` (fixed-intercept) vs. `manual` line fit; implied `CEC` is gated to $[0.01, 1.50]\,\text{meq/g}$ (single-well only; excluded from Multi-Well Batch Evaluation).
- **`bMethod`:** Juhasz (1981) temperature- and $R_w$-dependent $B$ (clamped $\ge 0$) vs. Waxman-Smits $25^\circ\text{C}$ reference $B$.

---

## $R_w(T)$, Fluid Systems & SP-Derived $R_w$ {#method-rw-and-sp}

- **`Rw` source modes:**
  - `salinity_temp`: Linear geothermal gradient (`metric` or `imperial`) + Bateman-Konen $R_w(T, \text{salinity})$, automatically honoring per-`PRESSURE_SYSTEM` salinities from Project **Fluids** and syncing median $R_w$ back to the Pickett plot.
  - `pickett`: Constant $R_w$ calibrated from Pickett/Hingle water-leg intercepts.
- **SP-to-$R_w$ (`estimate_rw_from_sp`, SP-2 / Gondouin–Bateman-Konen):**
  - Raises an error on non-conductive mud (`OBM`/`SBM`); warns if $\max|\text{SSP}| < 10\,\text{mV}$.
  - Piecewise $R_{mf,e}$ at $75^\circ\text{F}$ ($0.85\,R_{mf}$ if $> 0.1\,\Omega\cdot\text{m}$, else saline activity curve), $K_c = 61 + 0.133\,T_f(^\circ\text{F})$, $\text{SSP} = -K_c \log_{10}(R_{mf,e}/R_{we})$, continuous dilute crossover from $R_{we} \to R_w$ at $1.4745\,\Omega\cdot\text{m}$, Arps shift back to $T_f$, and equivalent NaCl salinity inversion.

---

## Zoned Electrical Properties ($a, m, n$), Water-Leg $m$ Calibration & Continuous $m(\phi)$ {#method-continuous-m}

Step 4 Saturation supports depth- and zone-scoped Archie electrical properties (`a`, `m`, `n`) persisted in the Step 1 **Electrical Properties** ancillary table (`electrical_zones`, carried across `.qpp` handover archives and stochastic uncertainty runs), alongside continuous $m(\phi)$ (`compute_continuous_m`, writing `M_CALC`) using either a calibrated water-leg trend or empirical porosity-dependent correlations:

| Mode / Correlation | Target Lithology | Formula / Behavior | Guardrail |
| :--- | :--- | :--- | :--- |
| **`calibrated`** | Any | Linear trend $m(\phi) = a_m\phi + b_m$ from 100% water-leg inversion (`archie`, `indonesian`, `waxman_smits` intrinsic $m^*$, or `dual_water` intrinsic $m_0$) | Requires clean water-leg interval ($S_w = 1$) |
| **`sethi`** | Sandstone | $m = 2.05 - \phi$ (Sethi, 1979) | Unit-$a$ guard ($a = 1.0$) |
| **`humble`** | Sandstone | $F = 0.62 / \phi^{2.15}$ (Winsauer et al., 1952) | Unit-$a$ guard |
| **`tixier`** / **`unconsolidated`** | Sandstone | Standard empirical sandstone $m(\phi)$ relations | Unit-$a$ guard |
| **`byrnes_cluff`** | Tight-gas sandstone | Salinity-interpolated ($20\text{k–}200\text{k ppm}$) tight-gas $m(\phi)$ (Byrnes & Cluff, 2009) | Unit-$a$ guard |
| **`borai`** | Carbonate | $m = 2.2 - \dfrac{0.035}{\phi + 0.042}$ (Borai, 1987) | Unit-$a$ guard |
| **`shell` / `shell_lucia`** | Carbonate | $m = 1.87 + \dfrac{0.019}{\phi}$ (Shell / Lucia, 1983) | Unit-$a$ guard |

---

## Model-Consistent Flushed-Zone $S_{xo}$ & Bulk Fluid Volumes {#method-sxo-and-bulk-volumes}

`estimate_flushed_zone_saturation` and `compute_bulk_volumes` evaluate flushed-zone saturation using the **exact same saturation equation** selected for $S_w$, under a 3-tier guard (`SXO_TIER`):

| `SXO_TIER` | Constant | Condition | Behavior |
| :---: | :--- | :--- | :--- |
| **`1`** | `SXO_TIER_RXO` | Good-hole conductive **WBM** with valid `RXO` + downhole `Rmf` | Solves active saturation model with $(R_{xo}, R_{mf})$ |
| **`2`** | `SXO_TIER_POUPON` | Missing `RXO`/`Rmf`, bad-hole washout, or `rxoCurve = 'NONE'` in WBM | Poupon fallback $S_{xoe} = S_{we}^c$, mapped to `SXOT` via HCPV conservation |
| **`0`** | `SXO_TIER_OBM` | **OBM / SBM** (oil filtrate miscibly displaces mobile HC) | Sets `SXOT`/`SXOE = NaN`; collapses `BVH_RES`/`BVH_MOV` into total `BVHC` |

**Exact volumetric closure** enforced at every sample ($S_{wt} \le S_{xot} \le 1$ in WBM):

$$
\text{CBW} + \text{BVWE} = \text{BVW}, \qquad \text{CBW} + \text{BVWE} + \text{BVH\_RES} + \text{BVH\_MOV} = \phi_t
$$

---

## Reservoir Fluid Typing & Mud-Gas Composition {#method-fluid-typing-modes}

`classify_fluid_types` supports **7 fluid typing modes**:

| Mode | Signal / Criterion | Key Details |
| :--- | :--- | :--- |
| **`neutron_density`** | N-D crossover $\Delta\phi = \phi_D - \phi_N$ | Dual thresholds with optional `UNCONFIRMED` buffer (`allow_unconfirmed`) |
| **`rho_hc`** | Inverted apparent hydrocarbon density `RHO_HC` | Separates gas vs. oil using density thresholds |
| **`sonic_vp_vs`** | Dipole sonic ratio `DTS / DTC` | Sensitive to gas compressibility in clean sands |
| **`mud_gas`** | Revisited **Haworth (1985)** Wetness ($W_h$), Balance ($B_h$), Character ($C_h$), `TGAS` `GAS_GQR` (`GQ_FLAG`), and **Pixler** ($C_1/C_2$, $C_1/C_3$) | 7 `HC_TYPE_FLAG` classes (`0..6`); `mudGasSource` = `auto`/`log`/`ancillary`; interpolates coarse mud-gas logs ($\le 2.5\,\text{m}$); prefers split $i\text{C}_4/n\text{C}_4$, $i\text{C}_5/n\text{C}_5$ over lumped `C4`/`C5` |
| **`oil_only`** / **`gas_only`** | Single-phase constraint | Forces all hydrocarbon intervals to `OIL` or `GAS` |
| **`none`** | Disabled | Leaves fluid type unassigned |

- **Gravity segregation (`fix_fluid_segregation`):** Enforces gas-above-oil ordering within continuous reservoir compartments (per zone or bridging thin baffles $\le 10\,\text{m}$).
- **Reversible manual overrides:** Well-scoped interval rules for `FLUID_TYPE` (`AUTO`, `GAS`, `OIL`, `WATER`, `UNCONFIRMED`, `NON_RESERVOIR`) and `SWT` (`keep`, `fixed_value`, `cap_max`, `floor_min`).

---

## QC & Diagnostics

- **Right-pane views:** *Pickett / Hingle*, *BQv*, *Water-leg m*, *Fluid typing*, *Bulk Vol* (provenance strip, Buckles $\phi$–$S_w$ hyperbolas, $S_{xo}$ vs. $S_w$ mobility QC), *Mud gas*, and *Sw composite*.
- **Center-pane tracks:** Dedicated *Bulk Fluid Volume* and *Mud-Gas Analysis* tracks.

---

## Primary References

- Archie, G. E. (1942). The Electrical Resistivity Log as an Aid in Determining Some Reservoir Characteristics. *Trans. AIME*, 146(1), 54–62.
- Borai, A. M. (1987). A New Correlation for the Cementation Factor in Low-Porosity Carbonates. *SPE Formation Evaluation*, 2(4), 495–499.
- Buckles, R. S. (1965). Correlating and Averaging Connate Water Saturation Data. *Journal of Canadian Petroleum Technology*, 4(1), 42–52.
- Clavier, C., Coates, G., & Dumanoir, J. (1984). Theoretical and Experimental Bases for the Dual-Water Model for Interpretation of Shaly Sands. *SPE Journal*, 24(2), 153–168.
- Gondouin, M., Tixier, M. P., & Simard, G. L. (1957). An Experimental Study on the Influence of the Chemical Composition of Electrolytes on the SP Curve. *JPT*.
- Haworth, J. H., Sellens, M. P., & Whittaker, A. (1985). Mud-gas hydrocarbon composition ratios ($W_h$, $B_h$, $C_h$).
- Hill, H. J., Shirley, O. J., & Klein, G. E. (1979). Bound Water in Shaly Sands — Its Relation to $Q_v$ and Other Formation Properties. *The Log Analyst*, 20(3), 3–19.
- Hingle, A. T. (1959) & Pickett, G. R. (1973). Resistivity-porosity graphical evaluation (*SEG 29th Annual Meeting*; *The Log Analyst*, 14(4), 3–11).
- Juhasz, I. (1981). Normalised $Q_v$ — The Key to Shaly Sand Evaluation Using the Waxman-Smits Equation in the Absence of Core Data. *SPWLA 22nd Annual Logging Symposium*, Paper Z.
- Poupon, A., & Leveaux, J. (1971). Evaluation of Water Saturation in Shaly Formations. *The Log Analyst*, 12(4).
- Sethi, D. K. (1979), Winsauer, W. O., et al. (1952), Rasmus, J. C. (1983), & Byrnes, A. P., et al. (2009). Cementation exponent $m(\phi)$ correlations.
- Simandoux, P. (1963). Mesures diélectriques en milieu poreux. *Revue de l'IFP*, Supplementary Issue, 193–215.
- Waxman, M. H., & Smits, L. J. M. (1968). Electrical Conductivities in Oil-Bearing Shaly Sands. *SPE Journal*, 8(2), 107–122.
- See [Literature & Standards Bibliography](../references.md).
