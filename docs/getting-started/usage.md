# Quickstart & CLI

There are two primary ways to use `quick_pp`: as a Python scientific library or via the `quick_pp` Command-Line Interface (CLI) and web workstation.

## Using `quick_pp` as a Python Library

Core petrophysics, SCAL, uncertainty, upscaling, and conformal ML classes/functions are exposed directly at the top-level `quick_pp` namespace:

```python
import quick_pp as qpp

# 1. Multi-well QA/QC & stratigraphic normalization
df_norm, shifts = qpp.stratigraphic_normalization(
    df, well_col="WELL_NAME", zone_col="ZONE", curves=["GR", "NPHI", "RHOB"]
)

# 2. Probabilistic CPI Monte Carlo uncertainty (P10 / P50 / P90 logs)
cpi_mc = qpp.run_cpi_uncertainty(df_well, n_scenarios=200, seed=42)

# 3. Multi-well Free Water Level (FWL) & transition zone reconciliation
fwl_res = qpp.optimize_fwl(df_multiwell, mdt_df=df_mdt, model="leverett_j")

# 4. SCAL relative permeability & Eclipse SWOF export
relperm = qpp.CoreyRelPerm(swirr=0.15, sorw=0.22, nw=3.2, no=2.4, krw_max=0.35, kro_max=0.85)
swof_df, swof_str = qpp.generate_swof_table(relperm, pc_entry=1.8, lam=1.6)

# 5. Static-to-dynamic geomodel log blocking
df_blocked = qpp.block_logs(df_well, n_layers=20, kh_anisotropy_ratio=0.1)
```

---

## Command-Line Interface (CLI)

When installed with `quick-pp[app]` or `quick-pp[all]`, the `quick_pp` CLI (or `python main.py` from a source checkout) manages the web platform, background worker, Docker stack, MCP server, and MLflow pipelines:

```bash
# Start both FastAPI backend (:6312) and pre-built SvelteKit frontend (:5469)
# (run `npm run build` in quick_pp/app/frontend first; pass --open to launch browser tabs)
quick_pp app

# Start FastAPI backend only with auto-reload (:6312, docs at /docs)
quick_pp backend --debug

# Start SvelteKit frontend in development mode (:5173)
quick_pp frontend --dev

# Start the Redis background heavy-job worker
quick_pp worker

# Manage the Docker Compose stack (loads .env from repo root)
quick_pp docker up -d
quick_pp docker logs -f
quick_pp docker down

# Create or reset a global Administrator account (UAM)
quick_pp create-admin

# Start the Petrophysical MCP Server over stdio (Claude Desktop / Cursor / VS Code)
quick_pp mcp

# Show all CLI commands and options
quick_pp --help
```

---

## Machine Learning CLI (Train, Predict & Deploy)

With `quick-pp[ml]` (or `quick-pp[all]`) installed, `quick_pp` provides MLflow-integrated training, prediction, and model-serving commands:

1. **Prepare input data**:
   - Place training/prediction Parquet input under `data/input/<data_hash>___.parquet` (running `train` copies the default `config.py` and `mock_data.parquet` if missing).
   - Ensure input columns match the feature set configured in `quick_pp/machine_learning/config.py` (`MODELLING_CONFIG`).

2. **Start the local MLflow tracking UI (`http://localhost:5015`)** *(optional)*:

   ```bash
   quick_pp mlflow_server
   ```

3. **Train a model**:

   ```bash
   quick_pp train <model_config> <data_hash>
   # Example using the bundled mock dataset:
   quick_pp train mock mock
   ```

4. **Run predictions** *(pass `--plot` to save diagnostic visual outputs)*:

   ```bash
   quick_pp predict <model_config> <data_hash> [output_file_name] [--plot]
   # Example:
   quick_pp predict mock mock results_test --plot
   ```

5. **Serve registered MLflow models (`http://localhost:5555`)**:

   ```bash
   quick_pp model_deployment
   ```

> **Note:** From a local source checkout without installing the console script, replace `quick_pp` with `python main.py` (for example, `python main.py train mock mock`). Pass `remote` as the optional `env` argument on `mlflow_server`, `train`, or `predict` to target a configured remote MLflow tracking server.

---

## Citation & Publication

If you use `quick_pp` in your research, coursework, or technical evaluations, please cite the software as:

> Fadhil, I. M. (2026). *quick_pp: An Open-Source Python Package and Platform for Integrated Petrophysical Evaluation* (Version 0.3.13) [Computer software]. https://github.com/imranfadhil/quick_pp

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

An article demonstrating the use of `quick_pp` was published in *Petrophysics Journal* — Vol. 66, No. 5 (October 2025), pp. 807–838:

> Fadhil, I. (2025). [*Enhanced Learning Experience for New Petrophysicists Using Open-Source Carbonate Data and Python Programming*](https://www.researchgate.net/publication/396099755_Enhanced_Learning_Experience_for_New_Petrophysicists_Using_Open-Source_Carbonate_Data_and_Python_Programming). *Petrophysics*, 66(5), 807–838.

