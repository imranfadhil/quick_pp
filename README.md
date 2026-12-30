# quick_pp

[![CI](https://github.com/imranfadhil/quick_pp/actions/workflows/ci.yml/badge.svg)](https://github.com/imranfadhil/quick_pp/actions/workflows/ci.yml)
[![PyPI version](https://badge.fury.io/py/quick-pp.svg)](https://badge.fury.io/py/quick-pp)
[![Documentation Status](https://readthedocs.org/projects/quick-pp/badge/?version=latest)](https://quick-pp.readthedocs.io/en/latest/?badge=latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


Comprehensive Python library and full-stack web platform for deterministic and probabilistic petrophysical evaluation, unified borehole environmental & radial invasion QC, Special Core Analysis (SCAL) & relative permeability modeling, multi-well Free Water Level (FWL) & Formation Pressure Testing (FPT) contact analysis, stratigraphic log normalization, source-rock TOC geochemistry, core-log calibration & depth matching, automated CPI/FDP report generation with subsurface gate checks, bi-directional petrophysical handover packaging, rock physics, and static-to-dynamic geomodeling upscaling.

This repository contains the core `quick_pp` scientific Python package, the FastAPI backend (`quick_pp/app/backend`), and the SvelteKit interactive workstation frontend (`quick_pp/app/frontend`), plus MLflow-integrated machine learning pipelines (`quick_pp/machine_learning`).

## Core Capabilities

- **Logging Environment, Borehole Corrections, Depth Alignment, Depth Trimming, Sensor Confidence & Radial Invasion** (`quick_pp.environment`, `quick_pp.borehole_corrections`, `quick_pp.depth_alignment`, `quick_pp.qaqc`, `quick_pp.imputation`, `quick_pp.conditioning`, `quick_pp.core.depth_interval`, `InspectorQaqc.svelte`):
  Depth-zoned **Hole Sections** (`BS`, mud system, mud weight, salinity, $R_m/R_{mf}/R_{mc}$, BHT, KCl%, barite), onshore/offshore BHT-calibrated P&T profiles, generic `WL`/`LWD` borehole environmental corrections (`*_ENV_CORR` with spine-and-ribs `DRHO` double-compensation protection & barite PEF flagging), perturbation-propagated per-sample uncertainty (`*_SIGMA`) and sensor confidence (`*_QC_CONF`), 2–4 curve step-profile radial invasion inversion ($R_t, R_{xo}, d_i$ & $R_{xo}/R_t$ vs. $R_{mf}/R_w$ movable-HC classification), inter-log depth alignment & run tie-in QC (`evaluate_depth_alignment`, `apply_depth_alignment`), 4-criterion & RHOB–DTC bad-hole flagging with `DTC`/`RHOB`/`NPHI`/`DTS` reconstruction (`reconstruct_badhole_*`), GR/RT/DTC/PEF-guarded coal & tight-streak (`TIGHT_FLAG`) flagging, SP baseline QC (`sp_baseline_shift`, `assess_sp_qc`), 1D bounded Huber nuclear-log resolution harmonization (`GR_ENH`, `NPHI_ENH`, `RHOB_ENH`), missing-data imputation with Imputation QC, **depth-based curve trimming/nullification** with pre-trim Apache Parquet snapshot restore, curve provenance & targeted staleness (`lineage_dag.py`), and zone-by-zone stratigraphic quantile normalization.
- **Multi-Mineral, Clastic, Carbonate, Thin-Bed, Continuous $\rho_{fl}$ & Bulk Fluid Volumes** (`quick_pp.lithology`, `quick_pp.porosity`, `quick_pp.saturation`, `quick_pp.permeability`, `quick_pp.basis`):
  Sand-Silt-Clay (modified Kuttan), **Single- & Double-Mineral Carbonate** (Neutron–Density & linearized PEF $U = \text{PEF}\cdot\rho_b$ + separate-vug porosity `PHI_VUG`), selectable-log SLSQP multi-mineral solver with per-channel bad-hole de-weighting (`PHIT_CONSTRUCTED` option), `SP` / `min(GR, SP)` shale volume, **Thomas-Stieber** laminated/dispersed/structural thin-bed evaluation (`VSH_LAM`, `VSH_DIS`, `VSH_STR`, `PHIT_SAND`, `RSAND_TS`), source-rock **kerogen $\rho_{ma}$ stripping** (`VKERO`), 3-tier coupled apparent fluid-density ($\rho_{fl}$) solver, coal/badhole-safe dynamic P-T NPHI–RHOB & flushed-zone (`sxo_hc_correction`) HC correction with reversible interval manual overrides, Simandoux / Indonesian / Dual-Water (exact closed-form/bracketed solver & `estimate_rwb`) / Waxman-Smits (including crossplot-calibrated CEC/$BQ_v$) / Juhasz / Archie saturation with **zoned Electrical Properties ($a, m, n$)**, `SWB` floor enforcement, and a project-wide HCPV-conserved **Total (`PHIT`/`SWT`, default)** vs. **Effective (`PHIE`/`SWE`)** basis contract (`quick_pp.basis`), 3-tier flushed-zone saturation (`SXOT`/`SXOE`) & exact mass-balanced **Bulk Fluid Volumes** (`CBW`, `BVWE`, `BVHC`, `BVH_RES`, `BVH_MOV`) with center-pane track and Buckles/Mobility QC plot, SP $R_w$, paired **Pickett & linear Hingle** plots, water-leg $m$ (including Dual Water $m_0$) & empirical sandstone/carbonate $m(\phi)$ (`Sethi`, `Humble`, `Tixier`, `Unconsolidated`, `Byrnes-Cluff`, `Borai`, `Shell/Lucia`), multi-criteria fluid typing with revisited **Haworth/Pixler mud-gas chromatograph analysis**, and 7 empirical single-well permeability models (`Choo` with continuous `M_CALC`, `Kozeny-Carman`, `Timur`, `Tixier`, `Coates`, `Morris-Biggs`, `Modified Morris-Biggs` with Buckles-first $S_{\text{wirr}}$).
- **Source Rock & Total Organic Carbon (TOC) Geochemistry** (`quick_pp.source_rock`, `InspectorToc.svelte`):
  Passey et al. (1990) $\Delta\log R$ baseline separation across sonic, density, and neutron logs, automated lean-shale baseline detection, Hood et al. (1975) Level of Organic Metamorphism (`LOM`) maturity conversion from $R_o$ (%), and core pyrolysis TOC calibration.
- **Rock Typing, Facies QC, Geostatistical Cloud Transform & `PERM_TRANS`** (`quick_pp.rock_type`, `quick_pp.geostatistics`, `quick_pp.core_description`, `MultiWellRockTyping.svelte`, `MultiWellPermTransform.svelte`):
  Dual Core (`CPORE`, `CPERM`, `CORE_FACIES` with rule-based auto-facies from core descriptions via `quick_pp.core_description`) and Log (project-basis porosity, `PERM`) Discrete Rock Typing (`ROCK_FLAG`) via Amaefule `FZI`/`RQI`, Winland $r_{35}$, Lucia carbonate `RFN`, and **Vshale DRT** with GMM/Modified Lorenz/K-Means cutoff discovery and **Core Facies vs. DRT concordance QC** (`compute_facies_drt_comparison`); Global or Per-RT Power-Law, Semi-Log Exponential, Multivariate (`VSHALE`/`SWIRR`/`DT`), and **Geostatistical Cloud Transform** ($p$-field simulation emitting `PERM_CLOUD_P10`/`P50`/`P90` with heterogeneity QC) generating `PERM_TRANS` with default core parity (`CPERM` vs. `PERM_TRANS`); and standalone supervised `RandomForest` / Gradient Boosting rock-type classification across uncored wells (including corrected log inputs).
- **Multi-Well Contact, SHF / Pseudo-$J$, Multi-Well Section & Compartmentalized FPT** (`quick_pp.saturation`, `quick_pp.core_analysis`, `quick_pp.fluid_type`, `quick_pp.fpt_remarks`, `MultiWellShf.svelte`, `MultiWellFpt.svelte`, `WellSectionCanvas.svelte`):
  Multi-well reservoir-rebased Leverett-$J$ (`Config.LEVERETT_J_CONST = 0.2166`), **Log-Calibrated Pseudo-$J$** (`calc_pseudo_j`, buoyancy $P_c$ & IFT-free height formulations), Global/Per-RT SHF, Skelt-Harrison, and global/per-zone FWL optimization, interactive `TVDSS` **Multi-Well Section** cross-sections (`WellSectionCanvas.svelte` with 5 track presets, fault-block dividers, and progressive LOD tiering), and **compartmentalized** (fault block × pressure system from formation tops & project Fluids) MDT/RFT pressure gradient regression on true `TVDSS` (`FormationPressureAnalyzer` with ANCOVA inter-zone offset alerts, remark-driven automatic FPT QC via `quick_pp.fpt_remarks`, shared/per-group excess pressure, center-pane FPT track, and covariance $\pm 1\sigma$ contacts).
- **Special Core Analysis (SCAL), Core Calibration, Parity Triage & Static–Dynamic $kh$ Reconciliation** (`quick_pp.scal`, `quick_pp.core_analysis`, `quick_pp.core_parity`, `quick_pp.dst_calibration`, `quick_pp.plotter.core_parity_figure`, `InspectorScal.svelte`, `MultiWellSwirr.svelte`, `MultiWellKhParityCanvas.svelte`):
  Laboratory-to-reservoir core plug corrections (hydrostatic/uniaxial/log-integrated overburden compaction, Klinkenberg gas slippage, and Dean-Stark clay-bound water reconciliation preserving `CPORE_AMB` and `CPERM_AIR` lineage), harmonized LAS + ancillary core merging, interactive core-to-log depth matching (affine or tie points with lag correlogram and Nash-Sutcliffe / Lin's CCC parity metrics), multi-well core-vs-porosity parity triage (`quick_pp.core_parity`) with 4-panel publication SVG exports, multi-well Static–Dynamic $kh$ parity QC & live single-interval/commingled Perf/DST $kh$ vs. TVD/MD log permeability calibration (`quick_pp.dst_calibration`), multi-log Huber/ridge core grain-density ($\rho_{ma} \to \text{RHOM}$) calibration, explicit fluid-system lab-to-reservoir $P_c$ scaling, $J$ vs. $S_w$ / $S_{wn}$ fitting with profile-likelihood $S_{wr}$ estimation (`fit_j_sw_with_swr`), PRT Pore-Throat Size Distributions (`plot_ptsd_by_prt`), field-wide `Swirr` fitting, multi-fluid (`water_oil`, `gas_oil`, `gas_water`, 3-phase `SOF3`) **Corey** / **Brooks-Corey** / **LET** relative permeability (including measured ancillary Rel-Perm pooling), and `GATE-11` validated Eclipse/CMG `SWOF`/`SGOF` table generation (`generate_swof_table`, `generate_sgof_table`).
- **Probabilistic Volumetrics, Cutoff Sensitivity & Log Blocking** (`quick_pp.ressum`, `quick_pp.uncertainty`, `quick_pp.upscaling`, `MultiWellVolumetrics.svelte`):
  Empirical 95% HCPV cutoff sensitivity sweeps (`cutoffs_analysis`), Iman-Conover correlated Latin Hypercube Sampling (`scipy.stats.qmc.LatinHypercube`) for STOIIP/GIIP (`AREA` & `GRV` modes, Log-Average vs. 1D Hypsometric SHF integration, Tornado ranking), log-level CPI uncertainty propagation (`P10`/`P50`/`P90` curves utilizing `*_SIGMA`), and Cardwell-Parsons (1945) power-law ($\omega \in [-1, 1]$) cellular log blocking (`upscale_logs`, `block_logs`).
- **High-Throughput Multi-Format Log & Ancillary Import Engine** (`quick_pp.las_handler`, `BulkImporterModal.svelte`, `BulkAncillaryImporter.svelte`):
  Fast two-stage hybrid LAS 2.0/3.0, DLIS and LIS79 (`dlisio`), CSV, and Parquet log importer with automated mnemonic alias mapping, unit standardization, `RAW_*` source preservation, interval-bounded multi-run splicing & depth regularization, and bulk ancillary ingestion (Hole Sections, Formation Tops, Fluid Contacts, Minimum-Curvature Surveys, MDT/RFT Pressure & Mobility Tests, Core RCA plugs, and SCAL $P_c$ & RelPerm tables).
- **Automated FDP & Single-Well Report Generation** (`quick_pp/app/backend/services/report.py`, `quick_pp.plotter.report_plots`, `InspectorReport.svelte`, `ReportPreviewCanvas.svelte`):
  10-section Field Development Plan (`FDP_FULL`), Single-Well CPI (`SINGLE_WELL_CPI`), `QAQC_SUMMARY`, and `RESSUM_ONLY` report generator with Borehole Env/Invasion QC & `*_SIGMA`/`*_QC_CONF` audits, automated subsurface QA/QC gate checks (`CHK-01`+) & anomaly remediation logs, publication-grade headless Matplotlib figures, SSOT-grounded AI narrative synthesis (`executive`, `technical`, `concise`, `audit`), and print-ready HTML / multi-page A4 PDF export.
- **Bi-Directional Handover Packages & Static / Dynamic / PRMS Deliverables** (`quick_pp.handover`, `quick_pp.deliverables`, `HandoverImporter.svelte`, `DeliverablesExportModal.svelte`):
  Zero-friction `.zip` / `.qpp` handover archive export & persistent project re-hydration plus profile-specific **Deliverables Export** (`full_handover`, `static_model`, `dynamic_model`, `resource_assessment`, `project_archive`, `interpretation`) with pre-flight gate checks, basis/unit resolution, Petrel well-head/tops ASCII, per-`SATNUM` ECLIPSE & CMG rock-fluid/equilibration decks, PRMS uncertainty matrices, Multi-Tab Master Excel Workbooks (`.xlsx`), and automated SLB Techlog (`import_to_techlog.py`) & Emerson Geolog (`import_to_geolog.tcl`) loader scripts.
- **Rock Physics & Gassmann Fluid Substitution** (`quick_pp.rock_physics`):
  Elastic moduli, shear-wave velocity ($V_s$) prediction, Gassmann fluid substitution, and seismic rock physics templates.

## Goals of this README
- Give developers and users the practical steps to run the package and web application locally (backend, frontend, and optional Docker services).

## Project Components
- **Core Package (`quick_pp/`)**: Featherlight pure-Python SSOT (`constants.py`, `core/units.py`, `core/errors.py`, `core/lineage_dag.py`, `core/curve_provenance.py`, `core/depth_interval.py`, `core/zone_inventory.py`), petrophysics, SCAL, core parity, uncertainty, upscaling, rock typing, QA/QC, imputation, multi-format LAS/DLIS handling (`las_handler.py`), versioned Apache Parquet storage (`database/parquet_store.py`), handover & deliverables builders (`handover.py`, `deliverables/`), synthetic 7-zone benchmark (`synthetic_benchmark.py`), report plot exporters (`plotter/report_plots.py`), and rock physics modules exported lazily via PEP 562 in `quick_pp`.
- **Backend (`quick_pp/app/backend`)**: FastAPI application exposing modular `/api/v1/` and legacy REST endpoints with router-level tenant RBAC (`api/v1/deps.py`), Admin & University Lab Cohort Governance (`api/v1/routers/admin_cohorts.py`, `admin_projects.py`), RFC 7807 Problem Details errors, automatic mutation audit logging (`api/v1/audit.py`), Redis-backed `AsyncJobManager` + dedicated `qpp-worker` background processing (`services/job_manager.py`, `services/job_tasks.py`, `services/storage_hygiene.py`), worker-pool offloaded Matplotlib rendering (`report_worker.py`), live Two-Tier SSOT & Calculation Provenance (`/quick_pp/reference/{anchor}`), and an OpenAPI-locked TypeScript schema (`make sync-api`).
- **Frontend (`quick_pp/app/frontend`)**: SvelteKit 5 UI providing interactive Single-Well and Multi-Well petrophysical workflows, Batch Interpretation & QC, Workflow Basis Summary, core-to-log depth matching, core & Static–Dynamic $kh$ parity QC, publication SVG exports, LOD-tiered Multi-Well Section cross-sections, Admin Console, report workbench, and Canvas/Plotly visualizations.
- **Docker (`quick_pp/app/docker`)**: Compose assets to run Nginx + FastAPI backend + Redis + `qpp-worker` + Postgres + SvelteKit frontend for development or production/lab deployment.
- **CLI (`quick_pp/cli.py`)**: `quick_pp` CLI wrapper that starts services (`quick_pp app`, `quick_pp backend`, `quick_pp frontend`, `quick_pp docker`, `quick_pp mcp`), runs training, prediction, and deployment tasks.
- **Machine Learning (`quick_pp/machine_learning`)**: Training/prediction pipelines, Physics-Informed Conformal Prediction, and MLflow integration.

Prerequisites
- Python 3.11+ (for backend and CLI)
- Node.js 18+ and npm or yarn (for frontend)
- Docker & Docker Compose (optional, for the packaged backend + DB)
- uv (recommended, fast Python package and environment manager from https://github.com/astral-sh/uv)

.env & Database (SQLite vs PostgreSQL)
- The application reads DB and other secrets from environment variables. For
    local development create a `.env` file in the repo root or use `quick_pp/app/docker/.env`
    when running the bundled Docker Compose stack.

- Minimal `.env` examples

    SQLite (quick local testing)
    ```bash
    QPP_DATABASE_URL=sqlite:///./data/local.db
    QPP_SECRET_KEY=change-this-to-a-random-string
    ```

    PostgreSQL (recommended for realistic usage / Docker)
    ```bash
    QPP_DATABASE_URL=postgresql://qpp_user:qpp_pass@postgres:5432/quick_pp
    QPP_SECRET_KEY=replace-with-secure-value
    # if you run DB externally, replace host with reachable hostname or IP
    ```

    Which to choose
    - SQLite: easiest for quick, single-user experiments. No external DB
        server required but limited in concurrency and not recommended for
        multi-container deployments.
    - PostgreSQL: recommended for Docker and production-like setups; the
        `quick_pp/app/docker/docker-compose.yaml` in the repo is configured to create a
        Postgres service and a matching `.env` template.

    Security note
    - Never commit secrets (`QPP_SECRET_KEY`, DB passwords) to version control.
        Use environment-specific `.env` files excluded via `.gitignore` or a
        secrets manager.

Quick checklist
- Ports: backend API `6312`, frontend dev `5173`, frontend prod `5469`, MLflow UI `5015`, model server `5555`.
- Backend CLI entrypoint: `python main.py` (or `quick_pp` if installed).

Clone & Python setup
1. Clone the repo and create a venv:

```bash
git clone https://github.com/imranfadhil/quick_pp.git
cd quick_pp
uv venv --python 3.11
# mac/linux
source .venv/bin/activate
# windows (cmd.exe)
.venv\Scripts\activate
```

2. Install Python dependencies via modular `pyproject.toml` extras (`uv` or `pip`):

```bash
# Core petrophysics, SCAL, uncertainty & upscaling only
uv pip install -e ".[core]"

# Add machine learning & conformal prediction (MLflow, MAPIE, imbalanced-learn)
uv pip install -e ".[ml]"

# Add FastAPI web backend, MCP server & database layer
uv pip install -e ".[app]"

# Everything (core + ml + app + Jupyter notebooks)
uv pip install -e ".[all]"
```

Or install directly from PyPI using modular extras:

```bash
pip install quick-pp[core]
pip install quick-pp[ml]
pip install quick-pp[app]
pip install quick-pp[all]
```

Using Docker (recommended for a complete local stack)
- The repo provides Docker assets in `quick_pp/app/docker/` to start the backend and
    a Postgres data volume.

Quick docker compose (from repo root):

```bash
cd quick_pp/app/docker
docker-compose up -d
```

This will bring up services configured for development. Logs can be checked
with `docker-compose logs -f` in the same folder.

Frontend (SvelteKit)
The frontend is a SvelteKit application. For the best onboarding experience, use the CLI to start the frontend (see CLI commands below). The CLI handles dependency installation, building, and running the server automatically.

For manual setup or advanced development:
1. Install dependencies:

```bash
cd quick_pp/app/frontend
npm install
# Ensure Plotly is available for the UI components
npm install plotly.js-dist-min --save
```

2. Run the dev server:

```bash
npm run dev
```

3. Open the frontend at `http://localhost:5173` (SvelteKit default).

For production build:
- Run `npm run build` to build the app.
- Run `npm run preview` to preview the production build locally.
- The CLI can start the production server automatically (see CLI commands below).

Start the app using the project CLI
- From the repo root you can use the included CLI which orchestrates backend
    and frontend processes. Example (starts backend and, if available, frontend production server):

```bash
python main.py app
# or (if installed) the user-facing command
quick_pp app
```

Start backend only (dev):

```bash
python main.py backend --debug
# or (if installed) the user-facing command
quick_pp backend --debug
```

Start frontend only (dev):

```bash
python main.py frontend --dev
# or (if installed) the user-facing command
quick_pp frontend --dev
```

Start frontend only (prod):

```bash
python main.py frontend
# or (if installed) the user-facing command
quick_pp frontend
```

Common commands
- Run MLflow tracking UI (local): `python main.py mlflow_server`
- Deploy model server: `python main.py model_deployment`
- Train/predict via CLI: see `python main.py --help` or `quick_pp --help`
- Manage Docker services: `python main.py docker up -d` (see `python main.py docker --help` for options)

Testing
- Run unit tests with `pytest` in the repo root:

```bash
pytest -q
```

Troubleshooting & tips
- If the frontend does not render charts, ensure `plotly.js-dist-min` is
    installed in `quick_pp/app/frontend` (some components do dynamic imports).
- If the backend fails to start behind Docker, check `quick_pp/app/docker/.env` and
    the Postgres volumes under `quick_pp/app/docker/data/`.
- Use the CLI `python main.py` for convenience; it will open browser
    windows for the services it starts unless `--no-open` is provided.

Further reading
- API docs are available when the backend is running: `http://localhost:6312/docs`.
- Project documentation: https://quick-pp.readthedocs.io/en/latest/index.html
- Full-stack architecture & onboarding: [System Overview](docs/architecture/system-overview.md), [Backend Guide](quick_pp/app/backend/README.md), [Frontend Guide](quick_pp/app/frontend/README.md), [Anatomy of a Feature](docs/architecture/anatomy-of-a-feature.md), and the 4-level [Student Code Tour](docs/architecture/student-code-tour.md).

License
- See the `LICENSE` file in the repository root.

Contributions and feedback welcome — open an issue or a PR with improvements.

Jupyter Notebooks
-----------------
The repository includes several example notebooks under `notebooks/` that
demonstrate data handling, EDA and basic petrophysical workflows. Recommended
workflow for exploring the project locally:

1. Start the backend API (see CLI commands above) if a notebook calls the API.
2. Open a Python environment with the project dependencies installed.
3. Launch JupyterLab or Jupyter Notebook and open the notebooks in `notebooks/`.

Key notebooks:
- `01_*` series — loading LAS, survey, core and facies data for Volve 15/9-19 A, and exploratory data analysis.
- `02_*` series — log conditioning: bad hole, invasion, depth-based fluid and Rw estimates, pressure gradients and fluid contacts.
- `03_*` series — deterministic interpretation examples (porosity, saturation, rock typing).
- `04_fdp_and_piml_showcase.ipynb` — **End-to-End FDP & PIML Master Showcase** demonstrating `run_cpi_uncertainty` (`run_log_uncertainty`), `optimize_fwl` (`ContactOptimizer`), `CoreyRelPerm` & `SWOF` generation, `block_logs` (`upscale_logs`), and `ConformalRegressor` / `ConformalMultiOutputRegressor`.
- `04_1_probabilistic_cpi_and_fwl_optimization.ipynb` — Latin Hypercube CPI uncertainty propagation, stochastic STOIIP volumetrics, and multi-well FWL/OWC/TTZ optimization.
- `04_2_scal_relperm_and_log_blocking.ipynb` — SCAL lab-to-reservoir core corrections, `CoreyRelPerm` curve fitting, Eclipse `SWOF` export, and static-to-dynamic log blocking (`block_logs`).
- `04_3_piml_and_conformal_prediction.ipynb` — Physics-Informed Machine Learning (PIML) feature engineering, locally weighted conformal prediction (`ConformalRegressor`), and volumetric closure (`EnforceMineralSum`).
- `05_*` series — rock physics models and templates, and a 1D geomechanical model with a mud-weight window.

Machine learning (Train / Predict / Deploy)
-----------------------------------------
The project includes ML training and prediction utilities integrated with
MLflow. High-level steps and helpful details:

1. Prepare input data
     - Training expects a Parquet file in `data/input/<data_hash>___.parquet`.
     - The feature set required by each modelling config is defined in
         `quick_pp/machine_learning/config.py` (or `MODELLING_CONFIG` used by
         training code). Ensure input columns match the configured features.

2. Train a model (local)

```bash
# from repo root, with virtualenv active
python main.py train <model_config> <data_hash>
# example
python main.py train mock mock
```

3. Run predictions

```bash
python main.py predict <model_config> <data_hash> [output_name] [--plot]
# example
python main.py predict mock mock results_test --plot
```

4. Deploy model server (serves registered MLflow models)

```bash
python main.py model_deployment
```

Notes:
- MLflow UI (tracking server) is available with `python main.py mlflow_server`.
- The `--plot` flag in `predict` saves visual outputs (if supported by the
    predict pipeline).
- For production or reproducible experiments, register models in MLflow and
    configure the model registry settings used by the deployment code.


## ☕ Support & Sponsorship

`quick_pp` is an independently maintained open-source project. If this library has saved you time in your research, coursework, or subsurface workflows, please consider:
* Starring ⭐ the repository to help other geoscientists discover it.
* Citing the package in your academic papers or technical posters.
* [Sponsoring the project on GitHub](https://github.com/sponsors/imranfadhil) to support ongoing development and new tutorials.


## 🤝 Contributing

Contributions are warmly welcome! Whether you are a petrophysicist fixing an equation, adding a tutorial notebook, or improving documentation, your help makes `quick_pp` better for everyone.

To keep the library fast, lightweight, and maintainable, please keep these guidelines in mind:
* **Discuss first**: Before building large new features or proposing major architectural changes, please [open an Issue](https://github.com/imranfadhil/quick_pp/issues) or [Discussion](https://github.com/imranfadhil/quick_pp/discussions) so we can ensure it aligns with `quick_pp`'s lightweight design philosophy.
* **Keep dependencies minimal**: Avoid adding new external packages when standard library or existing core dependencies (`numpy`, `scipy`, `pandas`) can achieve the result.
* **Standards & Tests**: Ensure all unit tests pass (`pytest -q`), code is formatted with Black & Ruff (`ruff check quick_pp tests`), and public functions are typed (`mypy quick_pp`).

See our comprehensive [CONTRIBUTING.md](CONTRIBUTING.md) guide for local environment setup (`uv pip install -e ".[dev]"`), coding standards, and PR workflows.

## ✨ Contributors

Thanks to all the wonderful people who contribute to `quick_pp`!

<a href="https://github.com/imranfadhil/quick_pp/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=imranfadhil/quick_pp" alt="Contributors" />
</a>

## 📖 Citation

If you use `quick_pp` in your academic research, coursework, publications, or technical evaluations, please cite it using the metadata in [CITATION.cff](CITATION.cff) or the BibTeX entry below:

```bibtex
@software{quick_pp2026,
  author       = {Fadhil, Imran M.},
  title        = {{quick\_pp: An Open-Source Python Package and Platform for Integrated Petrophysical Evaluation}},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub repository},
  howpublished = {\url{https://github.com/imranfadhil/quick_pp}},
  version      = {0.3.13}
}
```
