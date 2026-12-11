# Rock Typing, Fluid Analysis & FPT Remark QC (`quick_pp.rock_type`, `quick_pp.fluid_type`, `quick_pp.fpt_remarks`)

Hydraulic Flow Unit (FZI/RQI/GHE), Winland $r_{35}$, Lucia RFN, and Vshale DRT classification with grouped $\phi$–$K$ separation (`compute_phi_k_separation_metrics`) and geological Core Facies vs. DRT concordance QC (`compute_facies_drt_comparison`), supervised multi-well `RandomForestClassifier` rock-type training & inference (`train_and_validate_rock_type_classifier`, `predict_with_saved_rt_classifier`, `compute_rock_flag_comparison`), revisited Haworth/Pixler mud-gas composition fluid typing (`gas_composition_analysis`, `HAWORTH_HC_TYPES`, `TGAS` GQR), multi-well Formation Pressure Test (FPT / MDT / RFT) gradient regression & Monte Carlo fluid contact intersection (`FormationPressureAnalyzer`, `FluidGradientResult`, `FluidContactResult`), and remark-driven FPT quality classification (`quick_pp.fpt_remarks`: `classify_fpt_remark`, `resolve_auto_qc`).

## Rock Typing (`quick_pp.rock_type`)

::: quick_pp.rock_type

## Fluid Typing & Formation Pressure Analysis (`quick_pp.fluid_type`)

::: quick_pp.fluid_type

### Dynamic P-T Fluid Properties

`estimate_fluid_properties()` estimates depth-aligned brine, live-oil, and gas
density and hydrogen-index curves from TVD, temperature/pressure profiles, and
fluid composition. Supply `temp_curve` and/or `pres_curve` to use measured well
logs instead of the synthesized gradients. Returned densities are in g/cc,
pressure is in MPa, and temperature is in °C.

`hydrostatic_pressure()` returns absolute pressure (MPa) from a linear gradient,
and `estimate_rho_mf_at_depth()` returns the downhole mud-filtrate density
(g/cc) for WBM (Batzle & Wang brine, salinity given directly or back-calculated
from a surface `Rmf`) or OBM/SBM (base-oil thermal and pressure correction).
See tutorial 02.3 for a worked example.

## FPT Remark-Driven QC (`quick_pp.fpt_remarks`)

::: quick_pp.fpt_remarks
