# Visual Tutorials (Jupyter Notebooks)

All numbered notebooks in [`notebooks/`](https://github.com/imranfadhil/quick_pp/tree/main/notebooks) (`01` through `05` series) are self-contained, run directly from Git-tracked raw data or synthetic ground truth (no local database required), and render directly into this documentation site with interactive Plotly logs/crossplots, equations, and primary literature citations.

!!! tip "How to Run These Notebooks Locally"
    ```bash
    git clone https://github.com/imranfadhil/quick_pp.git
    cd quick_pp
    uv pip install -e ".[all]"      # or: pip install -e ".[all]"  (use ".[all,dev]" for 05.1 rockphypy)
    jupyter lab notebooks/
    ```
    Every notebook in `01`–`05` loads bundled Volve/COSTA data or synthetic ground truth directly from the repository—no database or external downloads required.

> **Want to see how the full-stack codebase works?** Follow the 4-level [**Student Code Tour**](../architecture/student-code-tour.md) and [**Anatomy of a Feature**](../architecture/anatomy-of-a-feature.md) after completing the `01`–`03` notebook series.

---

## 01 Series — Data Loading & Exploration (Volve 15/9-19 A)

Start here. These tutorials use the public Equinor Volve well 15/9-19 A, whose LAS, survey, core, and facies files are bundled in `notebooks/data/01_raw/VOLVE/`.

| Tutorial | Highlights |
| :--- | :--- |
| [**01.1 Loading LAS, Surveys, Core & Facies**](01_1_volve_data_loading.ipynb) | `read_las_files`, header and curve inventory, mnemonic and unit standardisation (`mnemonic_mapper`, `standardize_curve_units`), minimum-curvature TVD (`survey_tvd_stations`), RCA core and facies depth matching, and LAS/Parquet export. |
| [**01.2 Exploratory Data Analysis**](01_2_volve_eda.ipynb) | Data coverage, spike screening (`handle_outer_limit`), static composite log, distributions by facies, neutron-density and Vp/Vs crossplots, Spearman correlations, core-log comparison, and caliper hole quality. |

---

## 02 Series — Log Conditioning & Fluid/Pressure Analysis

These tutorials use synthetic wells with known ground truth (plus a real 38-station wireline pressure survey in `02.4`) so each environmental correction and fluid calculation can be verified directly.

| Tutorial | Highlights |
| :--- | :--- |
| [**02.1 Bad Hole Flagging & Reconstruction**](02_1_badhole_flagging_and_reconstruction.ipynb) | Caliper and `DRHO` bad-hole flagging (`badhole_flagging`), `RHOB` reconstruction with multivariate Ridge, Gardner, and neutron-shale methods (`reconstruct_badhole_rhob`), blind good-hole QC, and the effect on density porosity. |
| [**02.2 Resistivity Invasion Profile**](02_2_invasion_profile.ipynb) | Step-profile forward model, 2–4 curve inversion for $R_t$, $R_{xo}$, and $d_i$ (`invert_invasion_profile`), $R_{xo}/R_t$ vs. $R_{mf}/R_w$ interpretation (`classify_invasion_profile`), and the effect on Archie $S_w$. |
| [**02.3 Depth-Based Fluid & Rw Estimates**](02_3_depth_based_fluid_and_rw_estimates.ipynb) | Temperature and hydrostatic pressure profiles (`formation_temperature_c`, `hydrostatic_pressure`), brine, WBM, and OBM filtrate densities (`brine_density`, `estimate_rho_mf_at_depth`), $R_w$/$R_{mf}$ at formation temperature, and their effect on porosity and $S_w$. |
| [**02.4 Pressure Gradients & Fluid Contacts**](02_4_pressure_gradients_and_fluid_contacts.ipynb) | Station QC for tight and supercharged tests (`auto_classify_points`), OLS/Huber/RANSAC gradient fits, GOC and FWL with P10/P50/P90 (`FormationPressureAnalyzer.estimate_contacts`), excess pressure, fixed and manual gradients for sparse data, and a real 38-station survey. |

---

## 03 Series — Deterministic & Multi-Mineral Petrophysics

Clastic workflows (`03.1`–`03.4`) run on Volve `15-9-19-A` (with COSTA carbonate comparison in `03.4`); carbonate workflows (`03.5`–`03.8`) run on the bundled COSTA carbonate wells and MICP core data. All interactive crossplots and composite logs use the backend Plotly plotters (`neutron_density_xplot`, `plotly_log`).

| Tutorial | Highlights |
| :--- | :--- |
| [**03.1 Clastic Sand-Shale Evaluation**](03_1_clastic_sand_shale.ipynb) | Binary `SandShale` evaluation on Volve `15-9-19-A`, hydrocarbon correction, interactive Plotly crossplots, RCA core QC, Coates/Timur/Tixier permeability, Archie vs. Waxman-Smits / Juhasz / Dual-Water $S_w$, and `plotly_log`. |
| [**03.2 Clastic Sand-Silt-Clay (Modified Kuttan)**](03_2_clastic_sand_silt_clay.ipynb) | Ternary `SandSiltClay` model separating quartz sand, silt, and clay, Choo (2010) permeability vs. core, Waxman-Smits saturation, reservoir summary, and interactive `plotly_log`. |
| [**03.3 Thin-Bed Evaluation (Thomas-Stieber)**](03_3_clastic_thin_beds.ipynb) | Laminated vs. dispersed shale decomposition (`ThinBeds`, `vsh_phit_xplot`), Hagiwara macroscopic resistivity anisotropy ($R_h, R_v \to R_{sand}$), thin-bed saturation, and `plotly_log`. |
| [**03.4 Multi-Mineral Inversion**](03_4_multi_mineral_inversion.ipynb) | Constrained least-squares `MultiMineral` inversion on both clastic (Volve `15-9-19-A`) and carbonate (COSTA `HW-10`) assemblages, log reconstruction residuals, volumetric closure QC, and `plotly_log`. |
| [**03.5 Carbonate Lithology & Porosity**](03_5_carbonate_lithology_porosity.ipynb) | `Carbonate` mineral volumes (`VCALC`, `VDOLO`, `VCLAY`) on COSTA `HW-26`, hydrocarbon correction with interactive `neutron_density_xplot`, variable-matrix density porosity vs. core, and `plotly_log`. |
| [**03.6 Carbonate Rock Typing (FZI, R35 & RFN)**](03_6_carbonate_rock_typing_fzi.ipynb) | Flow Zone Indicator (`calc_fzi`), Winland $R_{35}$, and Lucia RFN comparison, Modified Lorenz & cumulative probability cutoffs, per-rock-type poroperm transforms, and blind-well `GroupKFold` ML prediction on `HW-10`. |
| [**03.7 Carbonate Saturation (Archie & Leverett-J)**](03_7_carbonate_saturation_j_fzi.ipynb) | Multi-well Pickett & Buckles diagnostics, temperature-dependent $R_w$, FZI-grouped Leverett-$J$ MICP saturation-height curves, and Archie vs. SHF reconciliation on `HW-32` via `plotly_log`. |
| [**03.8 Carbonate Contacts, Cutoffs & Volumetrics**](03_8_carbonate_volume_uncertainty.ipynb) | Multi-well fluid-contact `stick_plot`, cross-well statistical audit (`quick_compare`), HCPV cutoff sensitivity (`cutoffs_analysis`), Monte Carlo STOIIP P90/P50/P10, and Spearman tornado chart. |

---

## 04 Series — Field Development Planning (FDP) & Physics-Informed ML

| Tutorial | Highlights |
| :--- | :--- |
| [**04.1 Probabilistic CPI & FWL Optimization**](04_1_probabilistic_cpi_and_fwl_optimization.ipynb) | Vectorized Latin Hypercube CPI uncertainty (`run_cpi_uncertainty`) with P10–P50–P90 envelopes in `plotly_log`, stochastic reservoir summary, MDT pressure intersection, and multi-well `ContactOptimizer`. |
| [**04.2 SCAL, RelPerm, GATE-11 & Log Blocking**](04_2_scal_relperm_and_log_blocking.ipynb) | Overburden, Klinkenberg, and MICP lab-to-reservoir scaling, `CoreyRelPerm` vs. `let_relperm` fitting, Eclipse `SWOF` export verified by **GATE-11 (`validate_simulator_deck_ascii`)**, and `block_logs` upscaling. |
| [**04.3 PIML & Conformal Prediction**](04_3_piml_and_conformal_prediction.ipynb) | Domain rock-physics features (`RHOMA_APP`, `AI`, `M_LITH`, `N_LITH`), locally weighted `ConformalRegressor` calibration curves across $\alpha$, physics-constrained `ConformalMultiOutputRegressor` closure QC, and `plotly_log`. |

---

## 05 Series — Rock Physics & Geomechanics

Both tutorials use compressional and shear sonic logs from Volve well `15/9-19 A`. `05.1` requires `rockphypy`, which is included in the `dev` extra.

| Tutorial | Highlights |
| :--- | :--- |
| [**05.1 Rock Physics Models**](05_1_rock_physics_models.ipynb) | Velocities and dynamic moduli from sonic and density, Castagna $V_s$ check, QC and fluid-typing crossplots (`qaqc_xplots`, `fluid_typing_xplots`), Voigt-Reuss-Hashin-Shtrikman bounds (`elastic_bounds_plot`), granular-model screening (`QI_screening`), and rock physics templates (`rpt_plot`). |
| [**05.2 Geomechanics & Mud-Weight Window**](05_2_geomechanics.ipynb) | Overburden integration with a stated shallow-density assumption (`estimate_log_stress_profile`), Eaton sonic pore pressure and compaction trend, uniaxial-strain $S_{hmin}$, Mohr-Coulomb strength from triaxial tests (`plot_mohrs_circle`, `estimate_rock_strength`) and logs, and a breakout/fracture mud-weight window. |
