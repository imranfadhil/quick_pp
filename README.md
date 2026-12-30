# quick_pp

[![CI](https://github.com/imranfadhil/quick_pp/actions/workflows/ci.yml/badge.svg)](https://github.com/imranfadhil/quick_pp/actions/workflows/ci.yml)
[![PyPI version](https://badge.fury.io/py/quick-pp.svg)](https://badge.fury.io/py/quick-pp)
[![Documentation Status](https://readthedocs.org/projects/quick-pp/badge/?version=latest)](https://quick-pp.readthedocs.io/en/latest/?badge=latest)
[![Live Demo](https://img.shields.io/badge/Live_Demo-demo.quick--pp.com-0ea5e9)](https://demo.quick-pp.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An open-source Python library and full-stack web workstation for deterministic and probabilistic petrophysical evaluation.

`quick_pp` pairs a modular, literature-backed Python calculation core (`quick_pp/`) with an optional FastAPI backend (`quick_pp/app/backend`), SvelteKit 5 interactive workstation (`quick_pp/app/frontend`), and MLflow machine-learning pipelines (`quick_pp/machine_learning`).

> **Try the Live Community Sandbox:** **[demo.quick-pp.com](https://demo.quick-pp.com)** — pre-loaded with read-only **Volve** & **Costa** benchmark datasets and pre-trained Conformal PIML models (no signup required).
> *Note: Hosted on a modest shared community server with active-session limits, a 5 MB upload cap, and ML training disabled, so you may notice occasional lag under concurrent load. For heavy multi-well workloads, model training, or private data, run locally via [Docker](#option-2-full-stack-web-workstation-via-docker-recommended).*

### Workstation Preview

**Single-Well Evaluation Workbench** — 7-step deterministic workflow, dual MD/TVDSS log tracks with core & DST overlays, lithology/saturation/permeability curves, and live zonal reservoir metrics:

![quick_pp Single-Well Petrophysical Workbench](https://raw.githubusercontent.com/imranfadhil/quick_pp/main/docs/assets/images/single-well-workbench.png)

**Multi-Well Field & SHF Workbench** — structural TVDSS well-section correlation, saturation-height & FWL optimization, interactive *S<sub>w</sub>* vs. height crossplots, and field-wide SCAL capillary pressure tables:

![quick_pp Multi-Well Field Workbench](https://raw.githubusercontent.com/imranfadhil/quick_pp/main/docs/assets/images/multi-well-workbench.png)

## What It Covers

| Domain | Key Capabilities |
| :--- | :--- |
| **Log Ingest & Borehole QC** | LAS 2.0/3.0, DLIS, LIS79, CSV & Parquet ingestion; borehole environmental corrections, radial invasion inversion, depth alignment, bad-hole/coal flagging & reconstruction, resolution harmonization, and stratigraphic normalization. |
| **Lithology, Porosity & Saturation** | Clastic (Sand-Silt-Clay, Thomas-Stieber thin-bed), carbonate (single/double-mineral + vuggy), multi-mineral SLSQP, TOC (Passey ΔlogR), continuous fluid density, Archie / Waxman-Smits / Dual-Water / Simandoux / Indonesian saturation, bulk fluid volumes, and Total vs. Effective basis tracking. |
| **Core, SCAL & Permeability** | Core-to-log depth matching, overburden & Klinkenberg corrections, core-log parity & DST *kh* reconciliation, rock typing (FZI, Winland r35, Lucia RFN, Vshale DRT), cloud transforms, Corey / Brooks-Corey / LET relative permeability, and validated ECLIPSE/CMG `SWOF`/`SGOF` tables. |
| **Multi-Well Contacts & Volumetrics** | Compartmentalized MDT/RFT pressure gradient analysis on TVDSS, Leverett-J / Pseudo-J saturation-height & FWL optimization, multi-well cross-sections, cutoff sensitivity, Iman-Conover LHS Monte Carlo STOIIP/GIIP, and Cardwell-Parsons log blocking. |
| **Rock Physics & Geomechanics** | Elastic moduli, Vs prediction, Gassmann fluid substitution, rock physics templates, and 1D geomechanical pore-pressure / mud-weight modeling. |
| **Reporting & Handover** | Automated CPI/FDP HTML & A4 PDF reports with subsurface gate checks, bi-directional `.qpp`/`.zip` project handover archives, and deliverables for Petrel, ECLIPSE, CMG, Techlog, Geolog & Excel. |
| **Machine Learning** | Physics-informed feature engineering, blind-well cross-validation, locally weighted conformal prediction intervals, and MLflow tracking/serving. |

See the [full documentation](https://quick-pp.readthedocs.io/en/latest/) for technical method specifications, equations, and API references.

---

## Quick Start

Choose the setup that matches how you want to use `quick_pp`.

### Option 1: Python Library Only

Requires **Python ≥ 3.11.5**. Base `quick-pp` includes the core petrophysics, SCAL, uncertainty, upscaling, LAS/DLIS, and plotting stack.

```bash
# Core library (using pip or uv)
pip install quick-pp

# Optional extras (quote brackets in zsh/PowerShell)
pip install "quick-pp[ml]"     # MLflow, conformal prediction (MAPIE), imbalanced-learn
pip install "quick-pp[app]"    # FastAPI backend, MCP server, PostgreSQL/Redis
pip install "quick-pp[all]"    # Everything + Jupyter notebooks
```

Minimal runnable example using the built-in 7-zone synthetic benchmark well:

```python
import numpy as np
from quick_pp import density_porosity
from quick_pp.saturation import archie_saturation
from quick_pp.synthetic_benchmark import generate_seven_zone_golden_well

well = generate_seven_zone_golden_well()
df = well.df.replace(-999.25, np.nan)
df["PHID"] = density_porosity(df["RHOB"], rho_matrix=2.65, rho_fluid=1.00)
df["SW"] = archie_saturation(df["RT"], rw=well.rw_ohm_m, phit=df["PHID"])
print(df.groupby("ZONES")[["PHID", "SW"]].median().round(3))
```

### Option 2: Full-Stack Web Workstation via Docker (Recommended)

Requires **Docker** with **Docker Compose v2**.

1. Clone the repository and create your root `.env` from the template:

   ```bash
   git clone https://github.com/imranfadhil/quick_pp.git
   cd quick_pp
   cp .env.example .env
   ```

   Update `QPP_AUTH_SECRET_KEY`, `POSTGRES_PASSWORD`, and `QPP_ADMIN_PASSWORD` in `.env` before exposing the app beyond localhost.

2. Start the stack (`postgres`, `redis`, `qpp-backend`, `qpp-worker`, `qpp-frontend`, Nginx `web`, and optional `quicktunnel`):

   ```bash
   docker compose -f quick_pp/app/docker/docker-compose.yaml up -d
   ```

3. Open **`http://localhost:8080`** in your browser.
   - Sign in with the admin credentials configured in `.env` (`QPP_ADMIN_USERNAME` / `QPP_ADMIN_PASSWORD`), or reset them with `quick_pp create-admin`.
   - View logs with `docker compose -f quick_pp/app/docker/docker-compose.yaml logs -f` and stop with `... down`.
   - **Note on `quicktunnel`**: The compose file starts a Cloudflare Quick Tunnel (`*.trycloudflare.com`) unless `CF_TUNNEL_TOKEN` is set or the service is excluded. To run purely locally without a tunnel, start without it: `docker compose -f quick_pp/app/docker/docker-compose.yaml up -d postgres redis qpp-backend qpp-worker qpp-frontend web`.

### Option 3: Local Full-Stack Development (Without Docker)

**Prerequisites:** Python **≥ 3.11.5**, Node.js **22** (with `npm`), and [`uv`](https://github.com/astral-sh/uv) (recommended).

1. **Python environment & `.env`** (defaults to local SQLite at `./data/quick_pp.db`):

   ```bash
   git clone https://github.com/imranfadhil/quick_pp.git
   cd quick_pp
   cp .env.example .env

   uv venv --python 3.11
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   uv pip install -e ".[all,dev]"
   ```

2. **Start the FastAPI backend** (with auto-reload on `:6312`):

   ```bash
   python main.py backend --debug   # Swagger UI at http://localhost:6312/docs
   ```

3. **Install & start the SvelteKit frontend** (in a second terminal, on `:5173`):

   ```bash
   cd quick_pp/app/frontend
   npm ci
   npm run dev
   ```

   Open **`http://localhost:5173`**.

> **Pre-built single-command mode:** After running `npm run build` inside `quick_pp/app/frontend`, you can launch both backend and production frontend together from the repo root with `quick_pp app --open` (or `python main.py app --open`).

#### Default Local Ports

| Service | Port | Notes |
| :--- | :--- | :--- |
| Docker Nginx reverse proxy (`web`) | `8080` | Unified entrypoint (`http://localhost:8080`) |
| FastAPI backend (`quick_pp backend`) | `6312` | Interactive API docs at `/docs` |
| SvelteKit frontend dev (`npm run dev`) | `5173` | Hot-reloading UI |
| SvelteKit frontend prod (`quick_pp frontend`) | `5469` | Requires prior `npm run build` |
| MLflow tracking UI (`quick_pp mlflow_server`) | `5015` | Optional ML workflow |
| MLflow model server (`quick_pp model_deployment`) | `5555` | Optional ML workflow |

---

## Testing & Developer Checks

Use the cross-platform runner (`make <target>` on Linux/macOS/WSL, or `python scripts/qpp_dev.py <target>` on Windows):

```bash
make check          # Fast pre-PR gate: Ruff lint + security + guardrails + Svelte type/a11y check
make test-fast      # Guardrails + golden parity vectors + frontend unit tests
make sync-api       # Regenerate frontend OpenAPI TypeScript contract after backend API changes
make test           # Full CI parity (lint + full pytest + sync-api + frontend test/check/build)
```

---

## Documentation & Resources

- **Documentation site**: [quick-pp.readthedocs.io](https://quick-pp.readthedocs.io/en/latest/) — [5-Minute Quickstart](https://quick-pp.readthedocs.io/en/latest/getting-started/quickstart/) · [Troubleshooting & FAQ](https://quick-pp.readthedocs.io/en/latest/getting-started/troubleshooting/)
- **CLI & ML Pipelines** (`train`, `predict`, `mlflow_server`, `model_deployment`, `worker`, `mcp`): [CLI & ML Guide](https://quick-pp.readthedocs.io/en/latest/getting-started/usage/) ([source](https://github.com/imranfadhil/quick_pp/blob/main/docs/getting-started/usage.md))
- **Jupyter Notebooks** (`01`–`05` workflow series covering Volve EDA, conditioning, clastic/carbonate CPI, FDP/SCAL/PIML, rock physics & geomechanics): [Visual Tutorials](https://quick-pp.readthedocs.io/en/latest/tutorials/) · [notebooks/README.md](https://github.com/imranfadhil/quick_pp/blob/main/notebooks/README.md)
- **Workflows, Equations & Literature**: [Workflows & Method Specs](https://quick-pp.readthedocs.io/en/latest/workflows/) · [Literature & Standards Bibliography](https://quick-pp.readthedocs.io/en/latest/workflows/references/) · [Citation & Publications](https://quick-pp.readthedocs.io/en/latest/community/citation/)
- **Full-Stack Architecture**: [System Overview](https://quick-pp.readthedocs.io/en/latest/architecture/system-overview/) · [Backend Guide](https://github.com/imranfadhil/quick_pp/blob/main/quick_pp/app/backend/README.md) · [Frontend Guide](https://github.com/imranfadhil/quick_pp/blob/main/quick_pp/app/frontend/README.md) · [Student Code Tour](https://quick-pp.readthedocs.io/en/latest/architecture/student-code-tour/)
- **Repository Guardrails**: [AGENTS.md](https://github.com/imranfadhil/quick_pp/blob/main/AGENTS.md)

---

## Contributing

Contributions are welcome — from equation fixes and tutorial notebooks to full-stack features. Please open an [Issue](https://github.com/imranfadhil/quick_pp/issues) or [Discussion](https://github.com/imranfadhil/quick_pp/discussions) before large changes, and see [CONTRIBUTING.md](https://github.com/imranfadhil/quick_pp/blob/main/CONTRIBUTING.md) for environment setup, coding standards, and PR checks.

<a href="https://github.com/imranfadhil/quick_pp/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=imranfadhil/quick_pp" alt="Contributors" />
</a>

## Citation

If you use `quick_pp` in academic research, coursework, or technical evaluations, please cite it via [CITATION.cff](https://github.com/imranfadhil/quick_pp/blob/main/CITATION.cff) or:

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

## Support & License

`quick_pp` is independently maintained and released under the [MIT License](https://github.com/imranfadhil/quick_pp/blob/main/LICENSE). If it helps your work, consider starring the repository or [sponsoring development on GitHub](https://github.com/sponsors/imranfadhil).
