# `quick_pp` Tutorial Notebooks

This directory contains self-contained Jupyter tutorials organized into five numbered series (`01` through `05`) covering data ingestion, exploratory data analysis, log conditioning, deterministic and multi-mineral petrophysics, Field Development Planning (FDP) & Physics-Informed Machine Learning (PIML), and rock physics & geomechanics. Every notebook runs directly from the Git-tracked datasets under `notebooks/data/01_raw/` or synthetic ground truth (no pre-populated local SQLite database is required) and renders directly into the MkDocs documentation site.

---

## `01` Series — Data Loading & Exploratory Data Analysis (Volve 15/9-19 A)

- **[`01_1_volve_data_loading.ipynb`](01_1_volve_data_loading.ipynb)** — Read LAS (`read_las_files`), inspect header and curve inventory, standardize mnemonics and units, compute TVD from deviation surveys, depth-match RCA core and facies, and export to LAS and Parquet.
- **[`01_2_volve_eda.ipynb`](01_2_volve_eda.ipynb)** — Data coverage, spike screening (`handle_outer_limit`), composite log display, distributions by facies, crossplots, Spearman correlations, core-log comparison, and borehole quality.

---

## `02` Series — Log Conditioning & Fluid/Pressure Analysis

- **[`02_1_badhole_flagging_and_reconstruction.ipynb`](02_1_badhole_flagging_and_reconstruction.ipynb)** — Bad-hole flagging (`badhole_flagging`) and `RHOB` reconstruction (`reconstruct_badhole_rhob`) on a synthetic well.
- **[`02_2_invasion_profile.ipynb`](02_2_invasion_profile.ipynb)** — Resistivity invasion inversion (`invert_invasion_profile`) and profile classification (`classify_invasion_profile`).
- **[`02_3_depth_based_fluid_and_rw_estimates.ipynb`](02_3_depth_based_fluid_and_rw_estimates.ipynb)** — Temperature, pressure, fluid densities, and $R_w$/$R_{mf}$ with depth (`formation_temperature_c`, `hydrostatic_pressure`, `estimate_rho_mf_at_depth`, `estimate_rw_at_depth`).
- **[`02_4_pressure_gradients_and_fluid_contacts.ipynb`](02_4_pressure_gradients_and_fluid_contacts.ipynb)** — Formation pressure QC, OLS/Huber/RANSAC gradient fits, and GOC/FWL with P10/P50/P90 (`FormationPressureAnalyzer`).

---

## `03` Series — Deterministic & Multi-Mineral Petrophysics

### Clastic Workflows (Volve `15-9-19-A`)
- **[`03_1_clastic_sand_shale.ipynb`](03_1_clastic_sand_shale.ipynb)** — Binary `SandShale` evaluation, hydrocarbon correction (`neutron_density_xplot`), RCA core tie-in, empirical permeability transforms, Archie vs. Waxman-Smits / Juhasz / Dual-Water $S_w$, and interactive `plotly_log`.
- **[`03_2_clastic_sand_silt_clay.ipynb`](03_2_clastic_sand_silt_clay.ipynb)** — Modified Kuttan ternary `SandSiltClay` model, Choo (2010) permeability vs. core, Waxman-Smits saturation, reservoir summary, and interactive `plotly_log`.
- **[`03_3_clastic_thin_beds.ipynb`](03_3_clastic_thin_beds.ipynb)** — Laminated vs. dispersed thin-bed `ThinBeds` (Thomas-Stieber) decomposition, Hagiwara macroscopic resistivity anisotropy, thin-bed saturation, and `plotly_log`.
- **[`03_4_multi_mineral_inversion.ipynb`](03_4_multi_mineral_inversion.ipynb)** — Constrained weighted least-squares `MultiMineral` inversion on both clastic (`15-9-19-A`) and carbonate (`HW-10`) wells with reconstruction QC and `plotly_log`.

### Carbonate Workflows (COSTA Field)
- **[`03_5_carbonate_lithology_porosity.ipynb`](03_5_carbonate_lithology_porosity.ipynb)** — `Carbonate` mineral volumes (`VCALC`, `VDOLO`, `VCLAY`), hydrocarbon correction (`neutron_density_xplot`), total/effective porosity vs. core on `HW-26`, and `plotly_log`.
- **[`03_6_carbonate_rock_typing_fzi.ipynb`](03_6_carbonate_rock_typing_fzi.ipynb)** — Core-calibrated carbonate rock typing comparing `FZI`, Winland $R_{35}$, and Lucia `RFN`, per-rock-type permeability transforms, and blind-well `GroupKFold` ML prediction on `HW-10`.
- **[`03_7_carbonate_saturation_j_fzi.ipynb`](03_7_carbonate_saturation_j_fzi.ipynb)** — Pickett/Buckles diagnostics, temperature-dependent Archie $S_w$, FZI-grouped Leverett-$J$ MICP saturation-height curves, and saturation reconciliation on `HW-32`.
- **[`03_8_carbonate_volume_uncertainty.ipynb`](03_8_carbonate_volume_uncertainty.ipynb)** — Multi-well fluid-contact `stick_plot`, statistical audit (`quick_compare`), HCPV cutoff sensitivity (`cutoffs_analysis`), Monte Carlo STOIIP P90/P50/P10, and Spearman tornado chart.

---

## `04` Series — Field Development Planning (FDP) & Physics-Informed ML (PIML)

- **[`04_1_probabilistic_cpi_and_fwl_optimization.ipynb`](04_1_probabilistic_cpi_and_fwl_optimization.ipynb)** — Latin Hypercube CPI uncertainty (`run_cpi_uncertainty`) with P10–P50–P90 bands in `plotly_log`, stochastic reservoir summary, MDT pressure intersection, and multi-well `ContactOptimizer`.
- **[`04_2_scal_relperm_and_log_blocking.ipynb`](04_2_scal_relperm_and_log_blocking.ipynb)** — Overburden, Klinkenberg, and MICP lab-to-reservoir scaling, `CoreyRelPerm` & `let_relperm` fitting, Eclipse `SWOF` export validated with **GATE-11 (`validate_simulator_deck_ascii`)**, and `block_logs` upscaling.
- **[`04_3_piml_and_conformal_prediction.ipynb`](04_3_piml_and_conformal_prediction.ipynb)** — Domain rock-physics features (`generate_fe_features`), locally weighted `ConformalRegressor` calibration curves across $\alpha$, physics-constrained `ConformalMultiOutputRegressor`, and `plotly_log`.

---

## `05` Series — Rock Physics & Geomechanics

- **[`05_1_rock_physics_models.ipynb`](05_1_rock_physics_models.ipynb)** — Elastic moduli from sonic and density, QC and fluid-typing crossplots, Voigt-Reuss-Hashin-Shtrikman bounds, QI screening, and rock physics templates (`rpt_plot`).
- **[`05_2_geomechanics.ipynb`](05_2_geomechanics.ipynb)** — Overburden integration, Eaton pore pressure, uniaxial-strain $S_{hmin}$, Mohr-Coulomb rock strength, and breakout/fracture mud-weight window.

---

## Offline / Advanced Reference Examples (Not Rendered in Docs)

These unnumbered notebooks are intentionally kept unexecuted and excluded from the MkDocs tutorial site—either because they require a live backend server, bring-your-own multi-GB seismic data, or demonstrate advanced customization templates:

- **[`API_sand_silt_clay_examples.ipynb`](API_sand_silt_clay_examples.ipynb)** — End-to-end Sand–Silt–Clay evaluation calling the live FastAPI backend (`quick_pp backend` on `http://localhost:6312`) over HTTP (`las_handler`, `lithology`, `porosity`, `saturation/rw_at_depth`, `permeability`, `ressum`).
- **[`multi_mineral-examples.ipynb`](multi_mineral-examples.ipynb)** — Advanced `MultiMineral` channel ablation (5-mineral clastic suite, dropping `PEF`/`DTC`, carbonate assemblages) with a custom 9-track `TRACE_DEFS` / `XAXIS_DEFS` reconstruction error display.
- **[`well_plotter.ipynb`](well_plotter.ipynb)** — Customizing `quick_pp.plotter.well_log.plotly_log` tracks, overlays, colors, and axis scaling via `TRACE_DEFS` and `XAXIS_DEFS`.
- **[`rp_geophysics.ipynb`](rp_geophysics.ipynb)** — Seismic well-tie and synthetic seismogram workflow (`segysak`, `xarray`, `dask`, `quick_pp.rock_physics.geophysics`). Requires downloading the Equinor Volve 3D SEG-Y cube locally.

---

## Maintaining & Auditing Tutorials

Run the automated tutorial hygiene audit and PNG optimizer after editing any notebook:

```bash
python scripts/tutorial_notebooks.py --optimize --check
```
