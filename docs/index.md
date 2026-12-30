# quick_pp: An Open-Source Python Package and Platform for Integrated Petrophysical Evaluation

[![PyPI version](https://img.shields.io/pypi/v/quick_pp.svg)](https://pypi.org/project/quick-pp/)
[![Documentation Status](https://readthedocs.org/projects/quick-pp/badge/?version=latest)](https://quick-pp.readthedocs.io/en/latest/?version=latest)

**`quick_pp`** is a comprehensive Python package and full-stack web platform for deterministic and probabilistic petrophysical evaluation, unified borehole environmental & radial invasion QC, Special Core Analysis (SCAL) & relative permeability modeling, multi-well Free Water Level (FWL) & Formation Pressure Testing (FPT) contact analysis, stratigraphic log normalization, source-rock TOC geochemistry, automated CPI/FDP report generation with subsurface gate checks, and static-to-dynamic geomodeling upscaling.

---

## Core Capabilities

- **Logging Environment, Borehole Corrections, Depth Alignment, Depth Trimming, Sensor Confidence & Radial Invasion** ([`quick_pp.environment`](api/qaqc.md), [`quick_pp.borehole_corrections`](api/qaqc.md), [`quick_pp.depth_alignment`](api/qaqc.md), [`quick_pp.qaqc`](api/qaqc.md), [`quick_pp.imputation`](api/qaqc.md), [`quick_pp.conditioning`](api/conditioning.md), [`quick_pp.core`](api/core.md)):
  Depth-zoned **Hole Sections** (`BS`, mud system, mud weight, salinity, $R_m/R_{mf}/R_{mc}$, BHT, KCl%, barite), onshore/offshore BHT-calibrated P&T profiles, generic `WL`/`LWD` borehole environmental corrections (`*_ENV_CORR` with spine-and-ribs `DRHO` double-compensation protection & barite PEF flagging), perturbation-propagated per-sample uncertainty (`*_SIGMA`) and sensor confidence (`*_QC_CONF`), 2–4 curve step-profile radial invasion inversion ($R_t, R_{xo}, d_i$ & $R_{xo}/R_t$ vs. $R_{mf}/R_w$ movable-HC classification), inter-log depth alignment & run tie-in QC, 4-criterion & RHOB–DTC bad-hole flagging with `DTC`/`RHOB`/`NPHI`/`DTS` reconstruction (`reconstruct_badhole_*`), SP baseline QC, 1D bounded Huber nuclear-log resolution harmonization (`GR_ENH`, `NPHI_ENH`, `RHOB_ENH`), missing-data imputation with Imputation QC, **depth-based curve trimming/nullification** with pre-trim Apache Parquet snapshot restore, curve provenance & targeted staleness, zone-level field data inventory, and zone-by-zone stratigraphic quantile normalization.
- **Multi-Mineral, Clastic, Carbonate, Thin-Bed & Continuous $\rho_{fl}$ Petrophysics** ([`quick_pp.lithology`](api/lithology.md), [`quick_pp.porosity`](api/porosity.md), [`quick_pp.saturation`](api/saturation.md), [`quick_pp.permeability`](api/permeability.md), [`quick_pp.basis`](api/basis.md)):
  Sand-Silt-Clay, **Single- & Double-Mineral Carbonate** (Neutron–Density & linearized PEF $U = \text{PEF}\cdot\rho_b$ + separate-vug porosity `PHI_VUG`), selectable-log SLSQP Multi-Mineral solver with per-channel bad-hole de-weighting (`PHIT_CONSTRUCTED` option), `SP` / `min(GR, SP)` shale volume, Thomas-Stieber laminated/dispersed/structural thin-bed evaluation (`VSH_LAM`, `VSH_DIS`, `VSH_STR`, `PHIT_SAND`, `RSAND_TS`), source-rock **kerogen $\rho_{ma}$ stripping** (`VKERO`), 3-tier coupled apparent fluid-density ($\rho_{fl}$) solver, GR/RT/DTC/PEF-guarded coal & **tight-streak (`TIGHT_FLAG`) flagging**, coal/badhole-safe dynamic P-T NPHI–RHOB & flushed-zone HC correction with reversible manual overrides, Archie / Waxman-Smits (including crossplot-calibrated CEC/$BQ_v$) / Simandoux / Indonesian / Dual-Water (exact closed-form/bracketed solver & `estimate_rwb`) saturation with **zoned Electrical Properties ($a, m, n$)**, `SWB` floor enforcement, and an HCPV-conserved project-wide Total (`PHIT`/`SWT`, default) vs. Effective (`PHIE`/`SWE`) basis contract (`quick_pp.basis`), 3-tier flushed-zone saturation (`SXOT`/`SXOE`) & mass-balanced **Bulk Fluid Volumes** (`CBW`, `BVWE`, `BVHC`, `BVH_RES`, `BVH_MOV`) with Buckles/Mobility QC, SP $R_w$, paired **Pickett & linear Hingle** plots, water-leg $m$ (including Dual Water $m_0$) & empirical sandstone/carbonate $m(\phi)$ (`Sethi`, `Humble`, `Tixier`, `Unconsolidated`, `Byrnes-Cluff`, `Borai`, `Shell/Lucia`), multi-criteria fluid typing with revisited **Haworth/Pixler mud-gas chromatograph analysis**, and 7 empirical single-well permeability models (`Choo` with continuous `M_CALC`, `Kozeny-Carman`, `Timur`, `Tixier`, `Coates`, `Morris-Biggs`, `Modified Morris-Biggs` with Buckles-first $S_{\text{wirr}}$).
- **Source Rock & Total Organic Carbon (TOC) Geochemistry** ([`quick_pp.source_rock`](api/source_rock.md)):
  Passey et al. (1990) $\Delta\log R$ baseline separation across sonic, density, and neutron logs, automated lean-shale baseline detection, Hood et al. (1975) Level of Organic Metamorphism (`LOM`) maturity conversion from $R_o$ (%), and core pyrolysis TOC calibration.
- **Rock Typing, Facies QC, Geostatistical Cloud Transform & `PERM_TRANS`** ([`quick_pp.rock_type`](api/rock_type.md), [`quick_pp.geostatistics`](api/geostatistics.md)):
  Dual Core (`CPORE`, `CPERM`, `CORE_FACIES`) and Log (project-basis porosity, `PERM`) Discrete Rock Typing (`ROCK_FLAG`) via Amaefule `FZI`/`RQI`, Winland $r_{35}$, Lucia carbonate `RFN`, and **Vshale DRT** with GMM/Modified Lorenz/K-Means cutoff discovery and **Core Facies vs. DRT concordance QC**; Global or Per-RT Power-Law, Semi-Log Exponential, Multivariate, and **Geostatistical Cloud Transform** ($p$-field simulation emitting `PERM_CLOUD_P10`/`P50`/`P90` with heterogeneity QC) generating `PERM_TRANS`; and supervised Random Forest / Gradient Boosting rock-type classification across uncored wells.
- **Multi-Well Contact, SHF / Pseudo-$J$, Multi-Well Section & Compartmentalized FPT** ([`quick_pp.saturation`](api/saturation.md), [`quick_pp.core_analysis`](api/core_analysis.md), [`quick_pp.fluid_type`](api/rock_type.md), [`quick_pp.fpt_remarks`](api/rock_type.md)):
  Multi-well reservoir-rebased Leverett-$J$, **Log-Calibrated Pseudo-$J$**, Global/Per-RT SHF, Skelt-Harrison, and global/per-zone FWL optimization, interactive `TVDSS` **Multi-Well Section** cross-sections with 5 track presets and progressive LOD tiering, and **compartmentalized** (fault block × pressure system from formation tops) MDT/RFT pressure gradient regression on true `TVDSS` (`FormationPressureAnalyzer` with ANCOVA inter-zone offset alerts, remark-driven automatic FPT QC via `quick_pp.fpt_remarks`, excess pressure, in-situ densities, and covariance $\pm 1\sigma$ contacts).
- **Special Core Analysis (SCAL), Core Calibration, Parity Triage & Static–Dynamic $kh$ Reconciliation** ([`quick_pp.scal`](api/scal.md), [`quick_pp.core_analysis`](api/core_analysis.md), [`quick_pp.core_parity`](api/core_analysis.md), [`quick_pp.core_description`](api/core_analysis.md), [`quick_pp.dst_calibration`](api/dst_calibration.md)):
  Interactive core-to-log depth shifting (affine or tie points) with lag correlogram and Nash-Sutcliffe / Lin's CCC metrics, multi-well core-vs-porosity parity triage (`quick_pp.core_parity`) with 4-panel publication SVG exports, harmonized LAS + ancillary core merging, rule-based auto-facies classification from core lithological descriptions (`quick_pp.core_description`), multi-well Static–Dynamic $kh$ parity QC and live single-interval/commingled Perf/DST $kh$ vs. TVD/MD log permeability calibration (`quick_pp.dst_calibration`), overburden stress (scalar or log-integrated `SV_EST`/`NCS_EST`) and Klinkenberg corrections, multi-log Huber/ridge core grain-density ($\rho_{ma} \to \text{RHOM}$) calibration, explicit fluid-system lab-to-reservoir $P_c$ scaling, $J$ vs. $S_w$ / $S_{wn}$ fitting with profile-likelihood $S_{wr}$ estimation (`fit_j_sw_with_swr`), PRT Pore-Throat Size Distributions (`plot_ptsd_by_prt`), field-wide $S_{\text{wirr}}$ fitting, multi-fluid (`water_oil`, `gas_oil`, `gas_water`, `SOF3`) **Corey** / **Brooks-Corey** / **LET** relative permeability (including measured ancillary Rel-Perm pooling), and `GATE-11` validated Eclipse/CMG `SWOF`/`SGOF` deck export.
- **Probabilistic Volumetrics, Cutoff Sensitivity & Log Blocking** ([`quick_pp.ressum`](api/ressum.md), [`quick_pp.uncertainty`](api/uncertainty.md), [`quick_pp.upscaling`](api/upscaling.md)):
  Empirical 95% HCPV cutoff sensitivity sweeps (`cutoffs_analysis`), Iman-Conover correlated Latin Hypercube Monte Carlo STOIIP/GIIP (`AREA` & `GRV` modes, Log-Average vs. 1D Hypsometric SHF integration, Tornado ranking), log-level CPI uncertainty propagation (`P10`/`P50`/`P90` utilizing `*_SIGMA`), and Cardwell-Parsons ($\omega \in [-1, 1]$) cellular log blocking.
- **Multi-Format Log Import, Bi-Directional Handover Packages & Automated CPI/FDP Reports** ([`quick_pp.las_handler`](api/plotter.md), [`quick_pp.handover`](api/plotter.md), [`quick_pp.plotter.report_plots`](api/plotter.md)):
  Hybrid LAS 2.0/3.0, DLIS, LIS79, CSV, and Parquet ingestion with multi-run splicing; bi-directional `.zip` / `.qpp` handover archive export & persistent project import (with SLB Techlog & Emerson Geolog loader scripts, Excel workbooks, LAS point-sets & `SWOF` decks); static / dynamic / PRMS model **Deliverables** for Petrel, ECLIPSE and CMG (`quick_pp.deliverables`); and automated 10-section `FDP_FULL`, `SINGLE_WELL_CPI`, `QAQC_SUMMARY`, and `RESSUM_ONLY` reports with Borehole Env/Invasion QC audits, automated subsurface gate checks (`CHK-01`+), SSOT-grounded AI commentary, and multi-page A4 PDF export.
- **Physics-Informed ML, Conformal Prediction, Async Workers & Core Guardrails** ([`quick_pp.machine_learning`](api/machine_learning.md), [`quick_pp.core`](api/core.md)):
  Domain physics features (`RHOMA_APP`, `AI`, Burke's `M_LITH` & `N_LITH`), blind-well `GroupKFold` validation, locally weighted split/cross-conformal intervals (`ConformalRegressor`, `ConformalMultiOutputRegressor`), mineral volumetric closure (`EnforceMineralSum`), centralized Python SSOT constants (`quick_pp.constants`), Energistics UoM registry (`quick_pp.core.units`), RFC 7807 domain errors, versioned Apache Parquet curve snapshots with selective column pushdown, Redis + isolated `qpp-worker` async job execution, Admin & University Lab cohort governance, literature provenance guardrails, and 7-zone synthetic golden benchmark verification (`quick_pp.synthetic_benchmark`).

---

## Quick Installation

=== "uv (Recommended)"

    ```bash
    # Core petrophysics, SCAL, uncertainty & upscaling
    uv pip install "quick-pp[core]"

    # Machine learning & conformal prediction
    uv pip install "quick-pp[ml]"

    # Full-stack FastAPI backend, MCP server & database layer
    uv pip install "quick-pp[app]"

    # Everything (core + ml + app + Jupyter notebooks)
    uv pip install "quick-pp[all]"
    ```

=== "pip"

    ```bash
    pip install "quick-pp[core]"
    pip install "quick-pp[ml]"
    pip install "quick-pp[app]"
    pip install "quick-pp[all]"
    ```

---

## Architecture & Student Code Tour

Exploring how `quick_pp` works as a full-stack scientific platform—or using the repository to learn real-world software engineering?

- [**System Architecture Overview**](architecture/system-overview.md) — How pure Python physics, FastAPI, PostgreSQL + Apache Parquet, Redis workers, and SvelteKit 5 connect.
- [**Backend Architecture Guide**](architecture/backend-guide.md) & [**Frontend Architecture Guide**](architecture/frontend-guide.md) — Request lifecycle, RBAC, OpenAPI contract lock, Svelte 5 runes, and null safety.
- [**Anatomy of a Feature**](architecture/anatomy-of-a-feature.md) — One complete vertical slice traced from core Python to browser pixels.
- [**Student Code Tour**](architecture/student-code-tour.md) — A 4-level progressive reading and hands-on exercise guide.
