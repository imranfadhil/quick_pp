# 5-Minute Quickstart

Get your first petrophysical evaluation running in minutes—either in **Python** (zero external data files needed) or in the **Interactive Web Workstation**.

---

## Track A: Python Library (Self-Contained Example)

`quick_pp` bundles a deterministic 7-zone synthetic benchmark well (`generate_seven_zone_golden_well`) covering clean wet sand, light oil, gas crossover, laminated thin beds, tight anhydrite, a barite washout, and an unlogged splice gap.

Run this end-to-end snippet after installing `quick-pp[core]`:

```python
import numpy as np
import quick_pp as qpp
from quick_pp.porosity import density_porosity
from quick_pp.saturation import archie_saturation
from quick_pp.permeability import timur_permeability
from quick_pp.synthetic_benchmark import generate_seven_zone_golden_well

# 1. Generate the built-in 7-zone synthetic benchmark well
bundle = generate_seven_zone_golden_well()
df = bundle.df.copy()

# 2. Total porosity (quartz matrix 2.65 g/cm3, brine 1.00 g/cm3)
df["PHIT"] = np.clip(
    density_porosity(df["RHOB"], rho_matrix=2.65, rho_fluid=1.00), 0.0, 0.45
)

# 3. Archie water saturation (Rw = 0.05 ohm.m, a = 1, m = 2, n = 2)
df["SWT"] = np.clip(
    archie_saturation(df["RT"], rw=bundle.rw_ohm_m, phit=df["PHIT"], a=1.0, m=2.0, n=2.0),
    0.0,
    1.0,
)

# 4. Timur empirical permeability (mD)
df["PERM"] = timur_permeability(df["PHIT"], Swirr=0.15)

# 5. Generate an ECLIPSE-ready Corey SWOF relative permeability table
swof = qpp.generate_swof_table(
    model="corey", swirr=0.15, sor=0.22, nw=3.0, no=2.5, krw_max=0.35, kro_max=0.85
)

print(df.groupby("ZONES")[["PHIT", "SWT", "PERM"]].median().round(3))
print("\nSWOF table rows:", len(swof["table"]))
```

**Expected output:**

```text
                      PHIT    SWT       PERM
ZONES
BARITE_WASHOUT       0.450  0.314  11362.959
CLEAN_WET_SAND       0.250  1.000    855.643
GAS_CROSSOVER_SAND   0.378  0.103   5287.364
LAMINATED_THIN_BED   0.212  0.546    414.223
LIGHT_OIL_SAND       0.262  0.183   1048.469
TIGHT_ANHYDRITE      0.000    NaN        NaN
UNLOGGED_SPLICE_GAP  0.233  0.236    631.618

SWOF table rows: 22
```

Notice what this single output highlights:

- **`CLEAN_WET_SAND`** recovers exact ground truth (`PHIT = 0.250`, `SWT = 1.000`).
- **`TIGHT_ANHYDRITE`** returns `PHIT = 0.000` and preserves `NaN` (never coercing missing petrophysical values to `0`).
- **`BARITE_WASHOUT`** (`PHIT = 0.450`) and **`GAS_CROSSOVER_SAND`** (`PHIT = 0.378`) show why Step 2 Bad-Hole QC and Step 3 Hydrocarbon Correction matter in real evaluations.

### Loading Your Own LAS File

```python
from quick_pp.las_handler import read_las_file

with open("path/to/well.las", "rb") as f:
    df_well, header = read_las_file(f)
```

For full worked examples with real Volve and carbonate datasets, continue to the [Visual Tutorials (Notebooks)](../tutorials/index.md).

---

## Track B: Interactive Web Workstation

!!! tip "Want to explore the UI before installing?"
    Try the hosted community sandbox at **[demo.quick-pp.com](https://demo.quick-pp.com)** (pre-loaded with read-only **Volve** & **Costa** projects, no signup required). It runs on a shared server with session caps and a 5 MB upload limit—for full performance, ML training, or private data, start it locally below.

1. **Start the platform:**
   - **Docker (recommended):** `docker compose -f quick_pp/app/docker/docker-compose.yaml up -d` → open `http://localhost:8080`
   - **Local dev:** run `quick_pp backend --debug` (`:6312`) and `quick_pp frontend --dev` (`:5173`) in separate terminals.
2. **Create or open a project:** Sign in with your `.env` admin credentials (or reset via `quick_pp create-admin`) and create a new project—or import an existing `.qpp` Handover Package.
3. **Import well data:** Upload LAS 2.0/3.0, DLIS, or LIS79 well logs along with optional directional surveys, formation tops, Hole Sections, and core/SCAL/FPT tables in **Step 1 (Well & Ancillary)**.
4. **Step through the evaluation:** Follow the top workflow stepper from **Step 2 (Data & QA/QC)** through **Step 7 (Well CPI Report)**—then switch to the **Multi-Well Field** space for normalization, rock typing, saturation-height modeling, volumetrics, and FDP reporting.

=== "Single-Well Workspace"

    <div class="qpp-screenshot-card" markdown>
    ![quick_pp Single-Well Workbench](../assets/images/single-well-workbench.png){ .qpp-screenshot loading=lazy }
    <p class="qpp-screenshot-caption">Single-Well CPI workbench with synchronized depth tracks, core plugs, DST intervals, and zonal summary metrics. <em>Click to expand.</em></p>
    </div>

=== "Multi-Well Field Workspace"

    <div class="qpp-screenshot-card" markdown>
    ![quick_pp Multi-Well Field Workbench](../assets/images/multi-well-workbench.png){ .qpp-screenshot loading=lazy }
    <p class="qpp-screenshot-caption">Multi-Well Field workspace with structural TVDSS correlation, saturation-height (SHF) modeling, and SCAL tables. <em>Click to expand.</em></p>
    </div>

---

## Where to Go Next

- [**CLI & ML Pipelines**](usage.md) — Full command reference for the web server, Docker, worker, MCP server, and MLflow pipelines.
- [**AI Assistant & MCP**](ai-assistant.md) — Enable the built-in zero-API-key petrophysical assistant or connect Claude Desktop / Cursor / VS Code.
- [**Workflows & Technical Foundations**](../workflows/index.md) — Equations, curve contracts, and gate checks for every workflow step.
- [**Visual Tutorials**](../tutorials/index.md) — 20+ runnable Jupyter notebooks spanning data loading, clastics, carbonates, SCAL, PIML, rock physics, and geomechanics.
