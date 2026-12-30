# Installation

Choose the setup that matches how you want to use `quick_pp`:

| Goal | Recommended Setup | Jump To |
| :--- | :--- | :--- |
| **Python scripts & Jupyter notebooks** | `uv pip install "quick-pp[core]"` *(or `[ml]` / `[all]`)* | [Python Package](#python-package-extras) |
| **Full-Stack Web Workstation (easiest)** | Docker Compose (`docker compose ... up -d`) | [Web Workstation (Docker)](#web-workstation-with-docker) |
| **Contributing or running from source** | Editable install (`uv pip install -e ".[all,dev]"`) | [Local Development Setup](#local-development-setup) |

---

## Python Package (Extras) {#python-package-extras}

`quick-pp` requires **Python ≥ 3.11.5** and splits optional dependencies into modular extras in `pyproject.toml` *(quote brackets in `zsh` and PowerShell)*:

| Extra | Command | What It Includes |
| :--- | :--- | :--- |
| **`core`** *(default)* | `uv pip install "quick-pp[core]"` | Core petrophysics, SCAL, uncertainty, upscaling, LAS/DLIS handling, and plotting (`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `plotly`, `lasio`, `wellpathpy`). |
| **`ml`** | `uv pip install "quick-pp[ml]"` | Physics-Informed Machine Learning, MLflow tracking, SMOTE, and MAPIE conformal prediction (`mlflow`, `mapie`, `imbalanced-learn`, `seaborn`, `pyarrow`, `fastparquet`). |
| **`app`** | `uv pip install "quick-pp[app]"` | FastAPI web backend, MCP server, Redis worker client, and SQLAlchemy/PostgreSQL (`fastapi`, `uvicorn`, `sqlalchemy`, `psycopg2-binary`). |
| **`all`** | `uv pip install "quick-pp[all]"` | Everything above (`core` + `ml` + `app`) plus Jupyter notebook tools (`jupyter`, `ipykernel`, `ipywidgets`, `bokeh`, `openpyxl`). |
| **`dev`** *(source)* | `uv pip install -e ".[all,dev]"` | Adds `rockphypy` (used in Tutorial `05.1`), `SALib`, `pytest`, `ruff`, `mypy`, and MkDocs documentation packages. |

=== "uv (Recommended)"

    ```bash
    uv pip install "quick-pp[core]"
    ```

=== "pip"

    ```bash
    pip install "quick-pp[core]"
    ```

---

## Web Workstation with Docker {#web-workstation-with-docker}

Requires **Docker** with **Docker Compose v2**. This starts Nginx, SvelteKit 5, FastAPI, PostgreSQL 17, Redis 7, and the async `qpp-worker` with no local Node.js or database setup:

1. Clone the repository and create your root `.env` from the template:

    ```bash
    git clone https://github.com/imranfadhil/quick_pp.git
    cd quick_pp
    cp .env.example .env
    ```

    Update `QPP_AUTH_SECRET_KEY`, `POSTGRES_PASSWORD`, and `QPP_ADMIN_PASSWORD` in `.env` before exposing the workstation beyond `localhost`.

2. Start the stack:

    ```bash
    # Full Compose stack (or: quick_pp docker up -d)
    docker compose -f quick_pp/app/docker/docker-compose.yaml up -d

    # Local-only without the optional Cloudflare quicktunnel service:
    docker compose -f quick_pp/app/docker/docker-compose.yaml up -d postgres redis qpp-backend qpp-worker qpp-frontend web
    ```

3. Open **`http://localhost:8080`** in your browser (Swagger API docs at `http://localhost:8080/docs`). Sign in with `QPP_ADMIN_USERNAME` / `QPP_ADMIN_PASSWORD` from `.env` (or reset via `quick_pp create-admin`).

4. Stop the stack when finished:

    ```bash
    docker compose -f quick_pp/app/docker/docker-compose.yaml down
    ```

---

## Local Development Setup {#local-development-setup}

1. Clone the repository, copy `.env.example`, and create a Python ≥ 3.11.5 virtual environment:

    ```bash
    git clone https://github.com/imranfadhil/quick_pp.git
    cd quick_pp
    cp .env.example .env
    uv venv --python 3.11

    # macOS / Linux
    source .venv/bin/activate
    # Windows (PowerShell)
    .venv\Scripts\Activate.ps1
    ```

2. Install in editable mode with all extras:

    ```bash
    uv pip install -e ".[all,dev]"
    ```

3. *(Optional)* Serve documentation locally at `http://127.0.0.1:8000`:

    ```bash
    mkdocs serve
    ```

4. *(Optional)* For frontend development (SvelteKit 5), install **Node.js 22** and start the Vite dev server on `:5173`:

    ```bash
    cd quick_pp/app/frontend
    npm ci
    npm run dev
    ```

Next steps: run your first evaluation in the [5-Minute Quickstart](quickstart.md) or see [Troubleshooting & FAQ](troubleshooting.md) if you hit a setup snag.
