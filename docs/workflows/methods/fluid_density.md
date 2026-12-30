# Continuous Apparent Fluid Density ($\rho_{fl}$) & Project Fluid Systems

> **Workflow Steps:** [Single-Well Step 1](../single_well.md#sw-step-1-ancillary), [Single-Well Step 3](../single_well.md#sw-step-3-litho-poro)  
> **Code Modules:** `quick_pp.porosity`, `quick_pp.fluid_type`, `quick_pp.app.backend.services.fluid_systems`  
> **Key Curves:** `PHID`, `PHID_RAW_100`, `RHO_FL`, `RHO_MF`, `SXO_EST`, `RHO_FL_TIER`

---

## Mode Comparison Overview {#method-fluid-density-modes}

Because the gamma-gamma bulk density tool is a shallow-reading pad device, it senses the **flushed-zone fluid mixture** of invading mud filtrate ($\rho_{mf}$) and residual unflushed hydrocarbon ($\rho_{h,\text{app}}$). Assuming a constant $\rho_{fl} = 1.0\,\text{g/cm}^3$ introduces systematic density-porosity errors of $1.5\text{–}8+\,\text{p.u.}$ in saline WBM, OBM/SBM, and light-oil/gas reservoirs.

| UI Mode (`fluidDensityMode`) | How $\rho_{fl}(z)$ Is Estimated | Required Inputs | When to Use | Key Caveat |
| :--- | :--- | :--- | :--- | :--- |
| **`Static`** (`static`) | Single scalar $\rho_{fl}$ across the evaluated interval (default $1.0\,\text{g/cm}^3$) | Manual scalar $\rho_{fl}$ | Fresh-water WBM water legs or quick screening runs | Biases $\phi_D$ in gas, light oil, high-salinity WBM, and OBM/SBM |
| **`Mud & Zonal Profile`** (`zonal_coupled`) | Depth-varying $\rho_{mf}(z)$ from Hole Sections / Well Header (Batzle & Wang brine for WBM; P-T corrected base oil for OBM/SBM) mixed with P-T apparent hydrocarbon density $\rho_{h,\text{app}}(z)$ using zonal residual hydrocarbon saturation $S_{hr}$ | Well Header / Hole Sections (`mud_type`, `mud_salinity` or `rmf`), temperature/pressure profile, fluid contacts or Fluid Systems | Wells lacking `RXO`/`RT` or where a deterministic zonal flushed-zone assumption is preferred | Does not solve sample-by-sample $S_{xo}(z)$ from resistivity |
| **`Auto Iterative (Rxo / Sw^0.2)`** (`iterative_sxo`) | Coupled fixed-point solver updating $\rho_{fl}(z)$ and $\phi_D(z)$ iteratively with per-sample 3-tier $S_{xo}$ auto-degradation (`RXO` $\to$ Poupon $S_w^c$ $\to$ zonal $S_{hr}$) | Same as `Mud & Zonal` plus optional `RXO` and/or `RT` | **Recommended** for production CPI in hydrocarbon-bearing reservoirs, saline WBM, or OBM/SBM | Requires clean Hole Section mud metadata (`mud_type`, `rmf`/`mud_salinity`) |

---

## Coupled Fixed-Point Solver & 3-Tier Auto-Degradation {#method-fluid-density-iterative}

`estimate_continuous_rho_fluid` and `solve_continuous_rho_fluid_and_phid` implement a vectorized fixed-point iteration coupling apparent fluid density and density porosity:

$$
\rho_{fl}(z) = S_{xo}(z)\,\rho_{mf}(z) + \left(1 - S_{xo}(z)\right)\rho_{h,\text{app}}(z)
$$

$$
\phi_D(z) = \frac{\rho_{ma}(z) - \rho_b(z)}{\rho_{ma}(z) - \rho_{fl}(z)}
$$

Because $S_{xo}$ depends on $\phi_D$, the pair iterates until $\max_z |\phi_D^{(k+1)} - \phi_D^{(k)}| < 10^{-4}$ (default `max_iter = 8`).

### Per-Sample Tiered Fallback (`RHO_FL_TIER`)

The solver auto-degrades **independently at every depth sample**, so a single run can mix tiers seamlessly:

| `RHO_FL_TIER` | Condition at Depth $z$ | $S_{xo}(z)$ Model |
| :---: | :--- | :--- |
| **`1.0`** | Valid `Rxo` + `Rmf`, conductive **WBM**, and `BADHOLE == 0` | Shallow-resistivity saturation (Archie or Simandoux) |
| **`2.0`** | `Rxo` missing or bad-hole flagged, but valid deep `Rt` + `Rw` | Poupon flushing relation $S_{xo} = S_w^{c_{\text{flush}}}$ (default $c_{\text{flush}} = 0.20$) |
| **`3.0`** | No usable resistivity (or `Mud & Zonal Profile` mode) | Zonal constant $S_{xo} = 1 - S_{hr}$ (defaults: $S_{hr,\text{gas}} = 0.25$, $S_{hr,\text{oil}} = 0.15$) |

### Filtrate & Apparent Hydrocarbon Physics (WBM vs. OBM/SBM)

- **WBM filtrate (`brine_density`, Batzle & Wang 1992):** Evaluated at downhole $T(z), P(z)$ (or overridden via `rho_mf_override`). Each Hole Section supplies its own `mud_salinity` or back-calculates salinity from surface `Rmf` via `salinity_from_rmf` (Arps + Bateman-Konen); if neither is present, falls back to manual entry or defaults (`5,000 ppm` fresh / `150,000 ppm` saline).
- **OBM / SBM filtrate (`obm_filtrate_density`):** Applies thermal expansion and pressure compressibility to surface base-oil density (default $0.82\,\text{g/cm}^3$). Because OBM filtrate miscibly displaces mobile hydrocarbon, the flushed-zone mixture combines capillary-bound formation brine, invading OBM filtrate, and residual gas ($0.5\,S_{hr,\text{gas}}$ in gas zones).
- **Apparent gamma-gamma hydrocarbon density (Gaymard & Poupon, 1968):** Converts true in-situ oil/gas density from `estimate_fluid_properties` (Standing / Batzle-Wang oil, real-gas EOS) to apparent density-tool response via electron-density correction:

    $$
    \rho_{o,\text{app}} = 1.07\,\rho_o - 0.07, \qquad \rho_{g,\text{app}} = 1.14\,\rho_g - 0.14
    $$

### Implementation Conventions Worth Knowing

1. **Water zones:** Hydrocarbon terms collapse to filtrate density, so $\rho_{fl}(z) = \rho_{mf}(z)$ in a water leg rather than formation-water density.
2. **Tier 1 lower clip:** Uses zonal residual saturation when `Rt` is absent (clipping to default $S_w = 1.0$ would otherwise disable the correction).
3. **`PHID_RAW_100`:** QC reference computed at static $\rho_{fl} = 1.0$, i.e. $(\rho_{ma} - \rho_b)/(\rho_{ma} - 1.0)$, showing exact $\Delta\phi_D = \text{PHID} - \text{PHID\_RAW\_100}$.
4. **Tier 3 scope:** Uses the zonal $S_{hr}$ formulation (Gaymard-Poupon NPHI-only gas approximation is not used as Tier 3).
5. **Storage type:** `RHO_FL_TIER` is stored as float (`1.0`, `2.0`, `3.0`) for curve-database compatibility.

---

## Project Fluid Systems & Dynamic P-T Properties {#method-fluid-systems-pt}

`quick_pp.app.backend.services.fluid_systems` and `quick_pp.fluid_type` provide compartment-aware fluid properties across Steps 1, 3, 5, Multi-Well FPT, and SHF:

- **Compartment join:** Formation Tops assign `pressure_system` (and `fault_block`) tags (`bulkSyncSystemAcrossWells`). Project **Fluids** holds one row per pressure system (`formation_water_salinity_ppm`, `oil_api`, `gor_scf_stb`, `gas_sg`, matched case-insensitively). Blank properties, untagged depths, or unknown systems return `NaN` and fall back to request-level scalar defaults.
- **3-tier `infer_hc_phase()` precedence:**
  1. Discrete fluid contacts (`GAS` / `OIL` / `WATER`) always win.
  2. Where unconstrained and non-`WATER`, a single-phase Fluid System infers the phase (`gas_sg` only $\to$ `GAS`; `oil_api`/`gor` only $\to$ `OIL`).
  3. If both oil and gas properties (or neither) are entered without contacts, returns `""` (undecided).
- **Dynamic P-T functions (`quick_pp.fluid_type`):**
  - `estimate_fluid_properties()`: Depth-aligned brine, live-oil (dead oil when `gor_scf_stb` is blank), and gas density ($\text{g/cm}^3$) and hydrogen index curves from TVD, temperature ($^\circ\text{C}$), pressure ($\text{MPa}$, accepts measured `temp_curve`/`pres_curve` overrides), and fluid composition.
  - `hydrostatic_pressure()` and `estimate_rho_mf_at_depth()`: Depth-varying pressure and mud-filtrate density (WBM Batzle-Wang or OBM/SBM base oil).

---

## QC & Diagnostics

- **Diagnostic curves:** `PHID`, `PHID_RAW_100`, `RHO_FL`, `RHO_MF`, `SXO_EST`, `RHO_FL_TIER` are returned under `rho_fl_diagnostics` and kept off the primary well-log track to avoid clutter.
- **Right-pane view:** *Porosity methods* plots `RHO_FL` and `RHO_MF` on the density axis alongside `RHOM` and the scalar baseline, plus `PHID` vs. `PHID_RAW_100` against core `CPORE`.

---

## Primary References

- Arps, J. J. (1953). The Effect of Temperature on the Density and Electrical Resistivity of Sodium Chloride Solutions. *Trans. AIME*, 198, 327–330.
- Batzle, M., & Wang, Z. (1992). Seismic Properties of Pore Fluids. *Geophysics*, 57(11), 1396–1408.
- Ellis, D. V., & Singer, J. M. (2007). *Well Logging for Earth Scientists* (2nd ed.), Ch. 10–11. Springer.
- Gaymard, R., & Poupon, A. (1968). Response of Neutron and Formation Density Logs in Hydrocarbon Bearing Formations. *The Log Analyst*, 9(5), 3–12.
- Kleinberg, R. L., & Vinegar, H. J. (1996). NMR Properties of Reservoir Fluids. *The Log Analyst*, 37(6), 20–32.
- Schlumberger (1989). *Log Interpretation Principles/Applications*, Ch. 5.
- See [Literature & Standards Bibliography](../references.md).
