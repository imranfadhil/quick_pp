# CLI & ML Pipelines

When installed with `quick-pp[app]`, `quick-pp[ml]`, or `quick-pp[all]`, the `quick_pp` Command-Line Interface manages the web workstation, background worker, Docker stack, MCP server, and MLflow training/serving pipelines.

!!! tip "Looking for a Python walkthrough?"
    See the [5-Minute Quickstart](quickstart.md) for a runnable Python library example and Web Workstation onboarding, or [Citation & Publications](../community/citation.md) to cite `quick_pp`.

---

## Web Workstation, Docker & Admin CLI

Requires `quick-pp[app]` or `quick-pp[all]`:

| Command | Purpose |
| :--- | :--- |
| `quick_pp app` | Start both FastAPI backend (`:6312`) and pre-built SvelteKit frontend (`:5469`). Run `npm run build` in `quick_pp/app/frontend` first; pass `--open` to launch browser tabs. |
| `quick_pp backend --debug` | Start FastAPI backend only with auto-reload (`:6312`, Swagger UI at `/docs`). |
| `quick_pp frontend --dev` | Start SvelteKit frontend in Vite dev mode (`:5173`). |
| `quick_pp worker` | Start the Redis background heavy-job worker (`qpp-worker`). |
| `quick_pp docker up -d` | Start the Docker Compose stack (loads `.env` from repo root). |
| `quick_pp docker logs -f` | Tail logs from all running Docker services. |
| `quick_pp docker down` | Stop and remove Docker Compose containers. |
| `quick_pp create-admin` | Create or reset a global Administrator account (UAM). |
| `quick_pp mcp` | Start the Petrophysical MCP Server over `stdio` for Claude Desktop, Cursor, or VS Code. |
| `quick_pp --help` | Show all CLI subcommands and flags. |

```bash
# Common local workflow
quick_pp docker up -d
quick_pp docker logs -f
quick_pp docker down
```

---

## Machine Learning CLI (Train, Predict & Deploy)

Requires `quick-pp[ml]` or `quick-pp[all]`. `quick_pp` integrates with MLflow for model tracking, prediction, and REST serving:

1. **Prepare input data:**
   - Place training/prediction Parquet input under `data/input/<data_hash>___.parquet` (running `train` copies the default `config.py` and `mock_data.parquet` if missing).
   - Ensure input columns match the feature set configured in `quick_pp/machine_learning/config.py` (`MODELLING_CONFIG`).

2. **Start the local MLflow tracking UI (`http://localhost:5015`)** *(optional)*:

    ```bash
    quick_pp mlflow_server
    ```

3. **Train a model:**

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

5. **Serve registered MLflow models (`http://localhost:5555`):**

    ```bash
    quick_pp model_deployment
    ```

!!! note "Running from a source checkout"
    Without installing the console script, replace `quick_pp` with `python main.py` (for example, `python main.py train mock mock`). Pass `remote` as the optional `env` argument on `mlflow_server`, `train`, or `predict` to target a configured remote MLflow tracking server.
