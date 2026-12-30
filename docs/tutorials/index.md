# Visual Tutorials (Jupyter Notebooks)

All numbered notebooks in `notebooks/` (01 to 05 series) are rendered directly into this documentation site with their full code, mathematical explanations, and visual plots.

> **Want to see how the full-stack codebase works?** Follow the 4-level [**Student Code Tour**](../architecture/student-code-tour.md) and [**Anatomy of a Feature**](../architecture/anatomy-of-a-feature.md) after completing the `01`–`03` notebook series.

## 05 Series — Rock Physics & Geomechanics

Both tutorials use the compressional and shear sonic of Volve well 15/9-19 A. 05.1 needs `rockphypy`, which is in the `dev` extra.

| Tutorial | Highlights |
| :--- | :--- |
| [**05.1 Rock Physics Models**](05_1_rock_physics_models.ipynb) | Velocities and dynamic moduli from sonic and density, Castagna Vs check, QC and fluid-typing crossplots (`qaqc_xplots`, `fluid_typing_xplots`), Voigt-Reuss-Hashin-Shtrikman bounds (`elastic_bounds_plot`), granular-model screening (`QI_screening`) and rock physics templates (`rpt_plot`). |
| [**05.2 Geomechanics & Mud-Weight Window**](05_2_geomechanics.ipynb) | Overburden integration with a shallow-density assumption (`estimate_log_stress_profile`), Eaton sonic pore pressure and compaction trend, uniaxial-strain $S_{hmin}$, Mohr-Coulomb strength from triaxial tests (`plot_mohrs_circle`, `estimate_rock_strength`) and logs, and a breakout/fracture mud-weight window. |

---

## 04 Series — Field Development Planning (FDP) & Physics-Informed ML

| Tutorial | Highlights |
| :--- | :--- |
| [**04 Master Showcase: FDP & PIML**](04_fdp_and_piml_showcase.ipynb) | End-to-end integration of Latin Hypercube CPI uncertainty, multi-well FWL optimization, SCAL relative permeability & Eclipse `SWOF` export, geomodel log blocking, and conformal ML prediction. |
| [**04.1 Probabilistic CPI & FWL Optimization**](04_1_probabilistic_cpi_and_fwl_optimization.ipynb) | Vectorized LHS CPI uncertainty (`run_cpi_uncertainty`), stochastic STOIIP tornado sensitivity (`mc_volumetric_uncertainty`), and simultaneous multi-well `ContactOptimizer` (`optimize_fwl`). |
| [**04.2 SCAL, RelPerm & Log Blocking**](04_2_scal_relperm_and_log_blocking.ipynb) | Lab-to-reservoir overburden/Klinkenberg/Dean-Stark core corrections, `CoreyRelPerm` & `let_relperm` fitting (`fit_relperm`), Eclipse `SWOF` tables, and static-to-dynamic `block_logs` upscaling. |
| [**04.3 PIML & Conformal Prediction**](04_3_piml_and_conformal_prediction.ipynb) | Physics-informed domain features (`RHOMA_APP`, `AI`, `M_LITH`, `N_LITH`), locally weighted `ConformalRegressor` & `ConformalMultiOutputRegressor`, and `EnforceMineralSum`. |

---

## 03 Series — Deterministic & Carbonate Petrophysics

| Tutorial | Highlights |
| :--- | :--- |
| [**03.1 Carbonate Lithology & Porosity**](03_1_carbonate_lithology_porosity.ipynb) | Neutron-density crossplot & PEF carbonate lithology and porosity interpretation. |
| [**03.2 Carbonate Rock Typing (FZI)**](03_2_carbonate_rock_typing_fzi.ipynb) | Flow Zone Indicator (`calc_fzi`), pore throat radius (`estimate_pore_throat`), and hydraulic rock typing. |
| [**03.3 Carbonate Saturation (J-Function)**](03_3_carbonate_saturation_j_fzi.ipynb) | Capillary pressure Leverett-$J$ water saturation modeling reconciled against Archie $S_w$. |
| [**03.4 Carbonate Single-Well Evaluation**](03_4_carbonate_single.ipynb) | Complete single-well carbonate CPI workflow. |
| [**03.5 Carbonate Multi-Well Batch**](03_5_carbonate_batch.ipynb) | Multi-well batch carbonate processing and reservoir summary generation. |
| [**03.6 Carbonate Volume Uncertainty**](03_6_carbonate_volume_uncertainty.ipynb) | Monte Carlo hydrocarbon pore volume and STOIIP uncertainty analysis. |
| [**Clastic Sand-Silt-Clay (Single Well)**](03_qpp_ssc_single.ipynb) | Modified Kuttan ternary Sand-Silt-Clay evaluation on a single clastic well. |
| [**Clastic Sand-Silt-Clay (Multi-Well Batch)**](03_qpp_ssc_batch.ipynb) | Multi-well batch Sand-Silt-Clay petrophysical evaluation. |
| [**Sand-Shale Evaluation**](03_qpp_ss_single.ipynb) | Deterministic Sand-Shale interpretation workflow. |
| [**Thin-Bed Evaluation**](03_qpp_ts_single.ipynb) | Laminated thin-bed sand-shale analysis (Thomas-Stieber). |


---

## 02 Series — Log Conditioning & Environmental Corrections

These tutorials use synthetic wells with a known answer, so each correction can be checked against the truth. Run them before the 03 series: the CPI workflows assume conditioned inputs.

| Tutorial | Highlights |
| :--- | :--- |
| [**02.1 Bad Hole Flagging & Reconstruction**](02_1_badhole_flagging_and_reconstruction.ipynb) | Caliper and `DRHO` bad-hole flagging (`badhole_flagging`), `RHOB` reconstruction with multivariate Ridge, Gardner and neutron-shale methods (`reconstruct_badhole_rhob`), blind good-hole QC, and the effect on density porosity. |
| [**02.2 Resistivity Invasion Profile**](02_2_invasion_profile.ipynb) | Step-profile forward model, 2-4 curve inversion for $R_t$, $R_{xo}$ and $d_i$ (`invert_invasion_profile`), $R_{xo}/R_t$ vs $R_{mf}/R_w$ interpretation (`classify_invasion_profile`), and the effect on Archie $S_w$. |
| [**02.3 Depth-Based Fluid & Rw Estimates**](02_3_depth_based_fluid_and_rw_estimates.ipynb) | Temperature and hydrostatic pressure profiles (`formation_temperature_c`, `hydrostatic_pressure`), brine, WBM and OBM filtrate densities (`brine_density`, `estimate_rho_mf_at_depth`), $R_w$/$R_{mf}$ at formation temperature, and their effect on porosity and $S_w$. |
| [**02.4 Pressure Gradients & Fluid Contacts**](02_4_pressure_gradients_and_fluid_contacts.ipynb) | Station QC for tight and supercharged tests (`auto_classify_points`), OLS/Huber/RANSAC gradient fits, GOC and FWL with P10/P50/P90 (`FormationPressureAnalyzer.estimate_contacts`), excess pressure, fixed and manual gradients for sparse data, and a real 38-station survey. |

---

## 01 Series — Data Loading & Exploration (Volve 15/9-19 A)

Start here. These tutorials use the public Equinor Volve well 15/9-19 A, whose LAS, survey, core and facies files are in `notebooks/data/01_raw/VOLVE/`.

| Tutorial | Highlights |
| :--- | :--- |
| [**01.1 Loading LAS, Surveys, Core & Facies**](01_1_volve_data_loading.ipynb) | `read_las_files`, header and curve inventory, mnemonic and unit standardisation (`mnemonic_mapper`, `standardize_curve_units`), minimum-curvature TVD (`survey_tvd_stations`), RCA core and facies depth matching, and LAS/Parquet export. |
| [**01.2 Exploratory Data Analysis**](01_2_volve_eda.ipynb) | Data coverage, spike screening (`handle_outer_limit`), static composite log, distributions by facies, neutron-density and Vp/Vs crossplots, Spearman correlations, core-log comparison and caliper hole quality. |
