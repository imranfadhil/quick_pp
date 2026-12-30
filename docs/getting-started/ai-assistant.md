# Petrophysical AI Assistant & MCP Server

The `quick_pp` backend includes a built-in **Petrophysical AI Assistant** and **Model Context Protocol (MCP) Server** (`quick_pp/app/backend/mcp_server.py` and `quick_pp/app/backend/services/chat.py`) for interactive subsurface evaluation, SSOT-grounded technical guidance, and automated CPI/FDP report synthesis.

---

## Quick Setup

### Option 1: Built-In Workbench Drawer (Zero API Key Needed)

1. Launch the web workstation (`quick_pp docker up -d` or `quick_pp app`) and open any project.
2. Open the **AI Assistant** drawer or **Report Workbench**.
3. Use the default **`native_mcp`** provider to run deterministic/conformal workflows and synthesize Lead Petrophysicist commentary grounded in the [Petrophysical SSOT Reference](../workflows/index.md) with **no external API key required**.
4. To use an external LLM (`openai`, `gemini`, `anthropic`, or local `ollama`), switch providers directly in the drawer and supply the corresponding API key or local Ollama endpoint.

### Option 2: Connect External AI Clients via MCP (`stdio`)

Install `quick-pp[app]` (or `quick-pp[all]`) and register `quick_pp mcp` in your MCP client (Claude Desktop, Cursor, or VS Code):

```json
{
  "mcpServers": {
    "quick_pp": {
      "command": "quick_pp",
      "args": ["mcp"]
    }
  }
}
```

For remote/HTTP MCP clients, point them at the Streamable HTTP JSON-RPC 2.0 endpoint: `POST http://<host>:6312/quick_pp/assistant/mcp`.

---

## Key Capabilities

- **Zero-API-Key Built-In Agent (`native_mcp`):** Executes deterministic and conformal petrophysical tools directly against project wells without requiring external cloud LLMs.
- **SSOT Grounding & Epistemic Confidence Grading:** Grounds technical answers in `docs/workflows/` via `SSOTReferenceRegistry` (`ssot_reference.py`) and explicitly grades responses as **High**, **Medium**, or **Low** confidence based on direct tool evidence vs. uncalibrated assumptions.
- **Preview-First Safety:** Mutating workbench or database operations remain preview-first and require explicit confirmation.
- **Multi-Provider LLM Support:** Switch between `native_mcp`, `openai`, `gemini`, `anthropic`, and local `ollama` from the UI.

---

## Reference: Registered MCP Tools & Endpoints

??? info "In-Process Petrophysical MCP Tools (11 tools)"

    | Tool | Description |
    | :--- | :--- |
    | `inspect_well` | Inspect available curves, depth intervals, Hole Sections, formation tops, fluid contacts, core plug counts, and zonal statistics. |
    | `run_well_qaqc` | Execute outer-limit checks, 4-criterion bad-hole flagging (`BADHOLE`), borehole env & radial invasion corrections (`*_ENV_CORR`, `*_SIGMA`, `*_QC_CONF`), coal detection, and NPHI/RHOB HC corrections. |
    | `run_multi_mineral` | Run `MultiMineral` or `SandSiltClay` lithology and porosity solvers. |
    | `run_shf_evaluation` | Run FZI / Winland / Lucia rock typing, `PERM_TRANS`, Leverett-$J$ / Skelt-Harrison / Cuddy SHF, and FWL optimization. |
    | `evaluate_with_conformal_bounds` | Generate calibrated P10–P90 conformal prediction intervals (`PHIT_P10`/`P90`, `SW_P10`/`P90`, `PERM_P10`/`P90`). |
    | `get_workflow_technical_reference` | Query authoritative petrophysical equations, curve contracts, parameter bounds, and literature references from `docs/workflows/`. |
    | `control_workbench_ui` | Navigate workbench steps/modules, filter zones/depths, or scroll the log track canvas to a target depth. |
    | `get_project_report_context` | Retrieve compact project-level QA/QC, env/invasion audit, rock typing, FWL/FPT, P10/P50/P90 reservoir summaries, and subsurface gate checks (`CHK-01`+). |
    | `generate_petrophysical_report` | Generate `FDP_FULL`, `SINGLE_WELL_CPI`, `QAQC_SUMMARY`, or `RESSUM_ONLY` reports with high-DPI Matplotlib figures and open the Report Workbench. |
    | `update_report_section` | Rewrite or refine specific Markdown report sections in-place. |
    | `export_report_to_pdf` | Compile the active petrophysical report into a downloadable multi-page A4 PDF document. |

??? info "Assistant & Report HTTP Endpoints"

    | Method & Endpoint | Description |
    | :--- | :--- |
    | `GET /quick_pp/assistant/providers` | List supported LLM providers and models. |
    | `POST /quick_pp/assistant/chat` | Execute an agentic chat turn with live tool calls, SSOT grounding, and computed curves. |
    | `GET /quick_pp/assistant/mcp/tools` | List registered Petrophysical MCP tools and JSON schemas. |
    | `POST /quick_pp/assistant/mcp/call` | Directly invoke a Petrophysical MCP tool. |
    | `POST /quick_pp/assistant/mcp` | Standard MCP JSON-RPC 2.0 Streamable HTTP endpoint. |
    | `GET /quick_pp/projects/{project_id}/reports/context` | Retrieve pre-render gate-check & report context JSON. |
    | `POST /quick_pp/projects/{project_id}/reports/generate` | Generate an FDP or Single-Well CPI report. |
    | `POST /quick_pp/projects/{project_id}/reports/{report_id}/enhance` | AI-enhance a report section (`executive`, `technical`, `concise`, `audit`). |
    | `GET /quick_pp/projects/{project_id}/reports/{report_id}/pdf` | Download compiled multi-page A4 PDF report. |
    | `GET /quick_pp/projects/{project_id}/reports/{report_id}/print` | Open print-ready HTML report view. |
