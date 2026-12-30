# Troubleshooting & FAQ

Quick answers to the most common first-run and petrophysical data questions.

---

## Installation & Environment

### Why is the PyPI package `quick-pp` while the Python import is `quick_pp`?
PyPI normalizes distribution names with hyphens (`pip install quick-pp`), while Python modules and the console entrypoint use underscores (`import quick_pp` and `quick_pp --help`).

### `zsh: no matches found` or PowerShell bracket errors when installing extras
Both `zsh` and PowerShell interpret `[...]` as glob/wildcard syntax. Wrap extras in quotes:

```bash
pip install "quick-pp[all]"
```

### Python version errors during install
`quick_pp` requires **Python ≥ 3.11.5** (`requires-python = ">=3.11.5"` in `pyproject.toml`). With `uv`, create a compatible environment explicitly:

```bash
uv venv --python 3.11
```

### `ModuleNotFoundError: No module named 'rockphypy'` in Tutorial `05.1`
Tutorial `05.1 Rock Physics Models` uses `rockphypy`, which is bundled in the `dev` extra rather than `[core]`/`[all]`. Install it with:

```bash
uv pip install -e ".[all,dev]"   # or: pip install rockphypy
```

---

## Web Workstation & Docker

### What credentials do I use on `http://localhost:8080`?
After copying `.env.example` to `.env`, sign in using `QPP_ADMIN_USERNAME` and `QPP_ADMIN_PASSWORD` configured in `.env`. To create or reset the administrator password at any time:

```bash
quick_pp create-admin
```

### How do I run Docker strictly locally (without a public tunnel)?
The default Compose file includes an optional `quicktunnel` service. To start only the local workstation services:

```bash
docker compose -f quick_pp/app/docker/docker-compose.yaml up -d postgres redis qpp-backend qpp-worker qpp-frontend web
```

### Default Local Ports

| Service | Port | Purpose |
| :--- | :--- | :--- |
| Docker Nginx proxy (`web`) | `:8080` | Unified web workstation (`http://localhost:8080`) |
| FastAPI backend (`quick_pp backend`) | `:6312` | REST API & Swagger UI (`/docs`) |
| SvelteKit frontend dev (`npm run dev`) | `:5173` | Hot-reloading UI |
| SvelteKit frontend prod (`quick_pp frontend`) | `:5469` | Pre-built UI (`npm run build` first) |
| MLflow tracking UI (`quick_pp mlflow_server`) | `:5015` | Experiment tracking |
| MLflow model server (`quick_pp model_deployment`) | `:5555` | Registered model serving |

---

## Petrophysical Data & Guardrails

### Why did my LAS file raise `UnrecognizedUnitError` or `UnitConversionError`?
`quick_pp` validates curve and depth units against an Energistics-aligned UoM registry (`quick_pp/core/units.py`) instead of silently guessing whether a curve is in `ft` vs. `m` or `v/v` vs. `%`.

- **In the Web Workstation:** Edit the **Source Unit** directly in the LAS Uploader's **Review / Commit** screen before committing.
- **In Python:** Normalize non-standard vendor unit strings with `standardize_curve_units` (see [Tutorial 01.1](../tutorials/01_1_volve_data_loading.ipynb)) or clean the LAS header units prior to calculation.

### Why do results show `NaN` (or `—`) instead of `0`?
By design, `quick_pp` **never coerces missing, unlogged, or `-999.25` sentinel samples to `0`** (for example, `SWT` in zero-porosity tight anhydrite or across unlogged run gaps). This prevents zero-substitution from biasing net-pay averages, HCPV integrals, or log plots.

### Why do my log plots break into segments across depth gaps?
Log tracks enforce `connectgaps: false` and reservoir thickness integration caps step thickness at `<= 1.5 × median_step` so unlogged gaps are never interpolated linearly across missing rock.

---

Still stuck? Open an [Issue](https://github.com/imranfadhil/quick_pp/issues) or [Discussion](https://github.com/imranfadhil/quick_pp/discussions) on GitHub.
