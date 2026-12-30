<div class="qpp-home-hero" markdown>
![quick_pp logo](assets/images/logo-light.svg#only-light){ .qpp-home-logo width="52" }
![quick_pp logo](assets/images/logo-dark.svg#only-dark){ .qpp-home-logo width="52" }

# quick_pp
</div>

[![PyPI version](https://img.shields.io/pypi/v/quick_pp.svg)](https://pypi.org/project/quick-pp/)
[![Documentation Status](https://readthedocs.org/projects/quick-pp/badge/?version=latest)](https://quick-pp.readthedocs.io/en/latest/?version=latest)
[![Live Demo](https://img.shields.io/badge/Live_Demo-demo.quick--pp.com-0ea5e9)](https://demo.quick-pp.com)

**`quick_pp`** is an open-source **scientific Python package** and **full-stack petrophysical web workstation** for single-well formation evaluation, multi-well reservoir characterization, Special Core Analysis (SCAL), probabilistic volumetrics, and static-to-dynamic geomodel handover.

!!! tip "Try the Live Community Sandbox"
    Explore the interactive workstation immediately at **[demo.quick-pp.com](https://demo.quick-pp.com)** — pre-loaded with read-only **Volve** & **Costa** benchmark datasets and pre-trained Conformal PIML models (no signup required).

    *Hosted on a modest shared community server with active-session limits, a 5 MB upload cap, and ML training disabled, so occasional lag may occur under concurrent load. For heavy multi-well workloads, model training, or private data, run locally via [Docker](getting-started/installation.md).*

=== "Single-Well Evaluation Workbench"

    <div class="qpp-screenshot-card" markdown>
    ![quick_pp Single-Well Petrophysical Workbench showing multi-track CPI logs, core data overlay, DST intervals, and zonal reservoir metrics](assets/images/single-well-workbench.png){ .qpp-screenshot loading=lazy }
    <p class="qpp-screenshot-caption"><strong>Single-Well Space:</strong> 7-step deterministic workflow, dual MD/TVDSS log tracks with core &amp; DST overlays, lithology/saturation/permeability curves, and live zonal metrics. <em>Click image to expand &amp; zoom.</em></p>
    </div>

=== "Multi-Well Field & SHF Workbench"

    <div class="qpp-screenshot-card" markdown>
    ![quick_pp Multi-Well Field Workbench showing structural TVDSS well-section correlation, Choo saturation-height modeling, Sw vs. height crossplot, and SCAL capillary pressure table](assets/images/multi-well-workbench.png){ .qpp-screenshot loading=lazy }
    <p class="qpp-screenshot-caption"><strong>Multi-Well Field Space:</strong> Structural TVDSS well-section correlation, saturation-height &amp; FWL optimization, interactive <em>S<sub>w</sub></em> vs. height crossplots, and field-wide SCAL capillary pressure tables. <em>Click image to expand &amp; zoom.</em></p>
    </div>

---

## Choose Your Path

<div class="grid cards" markdown>

-   **Python Library & Notebooks**

    Run pure-Python petrophysics, SCAL, SHF, Monte Carlo volumetrics, and log blocking directly in scripts or Jupyter notebooks.

    [→ 5-Minute Quickstart](getting-started/quickstart.md) · [Visual Tutorials](tutorials/index.md)

-   **Interactive Web Workstation**

    Launch the SvelteKit + FastAPI workbench locally or via Docker for log plots, interactive crossplots, multi-well stick plots, and automated PDF CPI/FDP reports.

    [→ Live Demo](https://demo.quick-pp.com) · [Installation & Docker Setup](getting-started/installation.md) · [CLI & ML Pipelines](getting-started/usage.md)

-   **Technical Methodology (SSOT)**

    Explore the 7-step Single-Well & Multi-Well workflows, equations, curve contracts, gate checks (`CHK-01`–`CHK-13`, `GATE-01`–`GATE-11`), and literature bibliography.

    [→ Workflows & Technical Foundations](workflows/index.md) · [Literature Bibliography](workflows/references.md)

-   **Architecture & Code Tour**

    Learn how pure Python physics, Energistics UoM validation, Apache Parquet snapshots, Redis workers, and OpenAPI-locked TypeScript fit together.

    [→ System Architecture Overview](architecture/system-overview.md) · [Student Code Tour](architecture/student-code-tour.md)

</div>

---

## Quick Install

=== "uv (Recommended)"

    ```bash
    # Pure Python library (petrophysics, SCAL, uncertainty, upscaling)
    uv pip install "quick-pp[core]"

    # Full platform (core + ML + FastAPI backend + Jupyter)
    uv pip install "quick-pp[all]"
    ```

=== "pip"

    ```bash
    pip install "quick-pp[core]"
    pip install "quick-pp[all]"
    ```

See [Installation](getting-started/installation.md) for modular extras (`[core]`, `[ml]`, `[app]`, `[all]`), Docker Compose deployment, and local development.

---

## What `quick_pp` Covers

| Domain | Highlights | Where to Go |
| :--- | :--- | :--- |
| **Log Conditioning & QA/QC** | LAS/DLIS/LIS79 import, hole-section environmental & radial invasion corrections, bad-hole/coal/tight flagging, Huber resolution enhancement, depth alignment & trimming with Parquet snapshots, and stratigraphic normalization. | [Single-Well Step 2](workflows/single_well.md#sw-step-2-qaqc) · [API](api/qaqc.md) |
| **Formation Evaluation** | Multi-indicator $V_{\text{sh}}$, SSC, Carbonate & SLSQP Multi-Mineral solvers, Thomas-Stieber thin beds, coupled $\rho_{fl}$ & HC corrections, 5 shaly-sand $S_w$ models under a unified `PHIT`/`SWT` vs. `PHIE`/`SWE` basis, and 7 single-well permeability models + DST $kh$ reconciliation. | [Single-Well Workflow](workflows/single_well.md) · [Method Specs](workflows/index.md) |
| **Core, SCAL & Rock Typing** | Core-to-log depth shifting, overburden & Klinkenberg corrections, FZI / Winland $r_{35}$ / Lucia RFN / Vshale DRT, geostatistical Cloud Transform, Corey/Brooks-Corey/LET Rel-Perm, and `GATE-11` validated ECLIPSE/CMG `SWOF`/`SGOF` decks. | [Multi-Well Workflow](workflows/multi_well.md) · [SCAL API](api/scal.md) |
| **Pressures, Contacts & Volumetrics** | Compartmentalized `TVDSS` MDT/RFT gradients & FWL/OWC/GOC, Leverett-$J$ / Pseudo-$J$ / Skelt-Harrison SHF, empirical 95% HCPV cutoffs, Iman-Conover LHS Monte Carlo STOIIP/GIIP, and Cardwell-Parsons log blocking. | [FPT & SHF](workflows/methods/fpt_and_shf.md) · [Volumetrics](workflows/methods/ressum_upscaling_and_volumetrics.md) |
| **Source Rock, Rock Physics & PIML** | Passey $\Delta\log R$ TOC & LOM maturity, rock physics & geomechanics, blind-well `GroupKFold` supervised rock-type classifiers, and locally weighted Conformal Physics-Informed ML (`[P10, P90]`). | [ML & Conformal](workflows/methods/ml_rock_typing_and_conformal.md) · [Tutorials](tutorials/index.md) |
| **Reports, Handover & AI/MCP** | Automated `SINGLE_WELL_CPI` / `FDP_FULL` A4 PDF dossiers with gate checks, Petrel/ECLIPSE/CMG/`.qpp` handover packages, and a built-in SSOT-grounded Petrophysical AI Assistant & MCP server. | [Gate Checks & Deliverables](workflows/methods/gate_checks_and_deliverables.md) · [AI Assistant](getting-started/ai-assistant.md) |

---

## Academic Use & Citation

`quick_pp` is published in *Petrophysics* (Vol. 66, No. 5, October 2025, pp. 807–838) and ships with machine-readable `CITATION.cff` metadata. If you use `quick_pp` in research, coursework, or technical evaluations, see [Citation & Publications](community/citation.md) for APA and BibTeX entries.
