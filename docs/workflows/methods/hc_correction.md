# Neutron-Density Hydrocarbon Correction

> **Workflow Steps:** [Single-Well Step 3](../single_well.md#sw-step-3-litho-poro)  
> **Code Modules:** `quick_pp.qaqc`, `quick_pp.fluid_type`  
> **Key Curves:** `NPHI_HC`, `RHOB_HC`, `SHC_INV`, `COAL_FLAG`, `BADHOLE`

---

## Mode Comparison Overview {#method-hc-correction-modes}

Light hydrocarbons (gas and high-API/high-GOR oil) lower both bulk density ($\rho_b$) and thermal neutron hydrogen index ($\phi_N$), causing characteristic **gas crossover** ($\phi_D > \phi_N$) that underestimates clay volume (`VSH_DN`) and distorts porosity on N-D crossplots. `quick_pp` offers three distinct correction methods with different anchoring assumptions:

| Method (`hcCorrectionMethod`) | Function | Anchor / Driver | Core Mechanism | Best Used When | Key Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Crossplot`** (`crossplot`) | `neu_den_xplot_hc_correction` | `VSH_GR` (clay target) | Analytical barycentric ray projection in $(\phi_N, \rho_b)$ space toward the wet-sand–clay baseline until clay matches `VSH_GR` | Classic clastic gas/light-oil sands with reliable `GR` and minimal mud-filtrate metadata | Assumes `VSH_GR` is uncorrupted; geometric projection does not explicitly model excavation or filtrate salinity |
| **`Invaded Zone Standard`** (`invaded_zone_standard`) | `invaded_zone_hc_correction` | `VSH_GR` + mud filtrate properties | Grid-searches invaded-zone HC saturation $S_{hi} \in [0, 1]$ (step `0.01`) minimizing $|\text{Vsh}_{\text{corr}}(S_{hi}) - V_{\text{sh,GR}}|$, explicitly applying density shift, neutron shift, and Segesman-Liu excavation (`K`) | **Best physics** when Well Header/Hole Section mud-filtrate density, salinity, and HC properties are known (WBM or OBM/SBM) | Still anchored to `VSH_GR`; requires valid `mud_filtrate_density` & `mud_filtrate_salinity` (or dynamic P-T profile); excluded from Multi-Well Batch Evaluation |
| **`Flushed Zone (Sxo)`** (`sxo_flushed_zone`) | `sxo_hc_correction` | `SXO` (or `RXO_EST` + `ENV_RMF`) — **no `GR` anchor** | Directly strips flushed-zone hydrocarbon effect proportional to $(1 - S_{xo})$ using the same physical density/neutron/excavation equations | **Radioactive / hot sands** (feldspathic, micaceous, uranium-bearing) or **carbonates** where `GR` cannot anchor clay volume | Sensitive to `RXO`/`SXO` quality; gated by `hcShaleCutoff` so shales are not over-corrected |

---

## Constant vs. Dynamic P-T Fluid Profiles {#method-hc-pt-profiles}

Both `invaded_zone_hc_correction` and `sxo_hc_correction` support two fluid-property modes:

| Fluid Profile Mode | Parameters Used | Behavior Across Depth | When to Choose |
| :--- | :--- | :--- | :--- |
| **`Constant` (Scalar)** | Fixed scalar $\rho_{mf}$, $\text{HI}_{mf}$, $\rho_{hc}$, $\text{HI}_{hc}$ across the entire evaluated interval | Uniform hydrocarbon correction vector at every depth | Short single-zone intervals ($< 100\,\text{m}$) with uniform pressure, temperature, and single fluid phase |
| **`Dynamic P-T`** *(recommended)* | Depth-varying `rho_mf(z)`, `hi_mf(z)`, `rho_hc(z)`, `hi_hc(z)` synthesized from Well Header/Hole Sections + Geothermal/Pressure profile + Project **Fluid Systems** (`PRESSURE_SYSTEM`) | Automatically adapts to depth-varying temperature/pressure, casing/mud changes across Hole Sections, and gas vs. oil phases across contacts | Multi-zone wells, deep HPHT intervals, gas-over-oil columns, or wells spanning multiple mud sections / pressure compartments |

### Two-Regime Gaymard-Poupon Hydrocarbon Hydrogen Index (`HI_hc`)

In dynamic or hydrocarbon-density-driven calculations, `HI_hc` switches between light-gas and oil-like regimes:

- **`auto` mode:** Switches at $\rho_{hc} = 0.25\,\text{g/cm}^3$ (light gas $\text{HI}_g \approx 2.2\,\rho_g$ vs. liquid/heavy HC relation).
- **Forced `gas` or `oil`:** Locks the respective Gaymard-Poupon coefficient branch when the reservoir phase is known from contacts or MDT/mud gas.

### Invaded-Zone & Flushed-Zone Physics Details

- **WBM vs. OBM/SBM:** `invaded_zone_hc_correction` and `sxo_hc_correction` accept `mud_type` and `hi_mf`, adjusting filtrate density and hydrogen index for brine salinity (WBM) or base oil (OBM/SBM).
- **Lithology & SSC support:** Supports lithology coefficient `K` (default `1.0`) for the Segesman-Liu excavation term and `model="ssc"` (`dry_silt_point`), evaluating corrected clay in the matrix / clay / mud-filtrate crossplot triangle.
- **Saturation output:** `invaded_zone_hc_correction` persists the inverted invaded-zone hydrocarbon saturation as `SHC_INV`.

---

## Target Modes (`bulk` vs. `solid`) & Flag Modes {#method-hc-target-modes}

When anchoring to `VSH_GR` (`crossplot` and `invaded_zone_standard`), `target_mode` defines which clay definition is matched against `VSH_GR`:

| `target_mode` | Clay Definition Matched to `VSH_GR` | Default In | Notes |
| :--- | :--- | :--- | :--- |
| **`bulk`** | Bulk clay volume `vcl0` (fraction of total rock including pore space) | `neu_den_xplot_hc_correction` (consistent with density reconstruction) | Changing `target_mode` changes both the numerical target and the `vsh_gr` flagging criterion |
| **`solid`** | Binary clay fraction of solids $V_{\text{cl}} / (1 - \phi)$ | Available in both `crossplot` and `invaded_zone_standard` | Solid-relative binary projection is **not identical** to piecewise SSC `VSH_DN` displayed in the workbench, so matching `VSH_GR` does not guarantee matching SSC `VSH_DN` |

- **`flag_mode` (`crossplot`):** `strict` flags samples strictly above the clean-sand–water hydrocarbon region; `vsh_gr` flags samples where N-D clay falls below `VSH_GR`.
- **Re-run requirement:** Changing `target_mode` or `flag_mode` requires re-running HC correction to update saved `NPHI_HC` and `RHOB_HC`.

---

## Guardrails & QC

- **Automatic `COAL_FLAG` & `BADHOLE` skipping:** All three HC correction methods skip flagged `COAL_FLAG` and `BADHOLE` samples so low-density coals and washouts are never falsely projected onto the reservoir matrix line.
- **Shale cutoff (`hcShaleCutoff`):** `sxo_hc_correction` gates correction to clean/shaly sands below the shale threshold to prevent resistivity noise in shales from shifting `NPHI`/`RHOB`.
- **Downstream wiring:** Downstream lithology, porosity, and RT Classifier modules can consume `NPHI_HC` and `RHOB_HC` explicitly.
- **Right-pane view:** *HC correction* displays raw $(\phi_N, \rho_b)$ vs. corrected $(\text{NPHI\_HC}, \text{RHOB\_HC})$ displacement vectors on the N-D crossplot and depth tracks.

---

## Primary References

- Batzle, M., & Wang, Z. (1992). Seismic Properties of Pore Fluids. *Geophysics*, 57(11), 1396–1408.
- Ellis, D. V., & Singer, J. M. (2007). *Well Logging for Earth Scientists* (2nd ed.), Ch. 10–11. Springer.
- Gaymard, R., & Poupon, A. (1968). Response of Neutron and Formation Density Logs in Hydrocarbon Bearing Formations. *The Log Analyst*, 9(5), 3–12.
- Kleinberg, R. L., & Vinegar, H. J. (1996). NMR Properties of Reservoir Fluids. *The Log Analyst*, 37(6), 20–32.
- Schlumberger (1989). *Log Interpretation Principles/Applications*, Ch. 5.
- Segesman, F., & Liu, O. (1971). The Excavation Effect. *SPWLA 12th Annual Logging Symposium*, Paper N.
- See [Literature & Standards Bibliography](../references.md).
