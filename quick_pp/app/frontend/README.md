# `quick_pp` Frontend (`quick_pp/app/frontend`)

SvelteKit 5 + TypeScript interactive petrophysical workstation providing Single-Well and Multi-Well evaluation workflows, high-FPS Canvas/SVG log tracks and Multi-Well Sections, Plotly crossplots, Admin/Cohort governance, and an OpenAPI-locked backend client.

> **Full documentation:** See [Frontend Architecture Guide](../../../docs/architecture/frontend-guide.md), [System Overview](../../../docs/architecture/system-overview.md), [Anatomy of a Feature](../../../docs/architecture/anatomy-of-a-feature.md), and [Student Code Tour](../../../docs/architecture/student-code-tour.md).

---

## Folder Map

| Path | Responsibility |
| :--- | :--- |
| `src/routes/` | SvelteKit routes (`+layout.svelte`, `+page.svelte`, `login/+page.svelte`) and semantic surface design tokens (`layout.css`). |
| `src/lib/api/` | `openapi.generated.d.ts` (auto-generated via `make sync-api`), `schema.d.ts` (compile-time contract lock), `client.ts` (`openapi-fetch` + `API_BASE` resolution), `adminClient.ts`. |
| `src/lib/state/` | Svelte 5 rune stores (`*.svelte.ts`: `projectData`, `wellData`, `workbench`, `moduleParams`, `depthDisplay`, `auth`, `fpt`, `status`, `viewportState`). |
| `src/lib/components/shell/` | Dark-chrome top bar (`TopContextBar.svelte`), workflow stepper, and global navigation. |
| `src/lib/components/modules/` | Left-pane workflow inspectors (e.g., `InspectorQaqc.svelte`, `DepthIntervalTrimPanel.svelte`, `MultiWell*.svelte`). |
| `src/lib/components/workbench/` | Center-pane log canvases (`LogTrackCanvas.svelte`, `wellSection/WellSectionCanvas.svelte`), Plotly crossplots, and export/import modals. |
| `src/lib/components/admin/` | Admin & University Lab Cohort management UI. |
| `src/lib/components/ui/` | Reusable `shadcn-svelte` / `bits-ui` primitives. |
| `src/lib/utils/` | Pure TypeScript helpers (`numericGuards.ts`, `curveDecimation.ts`, `depthIntervalUtils.ts`, `scrollAffordance.ts`, and golden-vector preview helpers). |
| `tests/` | Node native unit tests (`*.test.mjs`), including cross-language parity tests in `goldenVectors.test.mjs`. |

---

## Running & Testing Locally

```bash
cd quick_pp/app/frontend

npm ci            # Install exact lockfile dependencies (Node.js 22 recommended)
npm run dev       # Dev server on http://localhost:5173 (connects to FastAPI :6312)
npm test          # Run unit tests + cross-language golden parity suite
npm run check     # svelte-check --fail-on-warnings (0 TS errors, 0 a11y warnings)
npm run build     # Production SSR + client build
```

When backend FastAPI routes or schemas change, regenerate the TypeScript contract from the repo root:

```bash
python scripts/qpp_dev.py sync-api   # or: make sync-api
```

---

## Non-Negotiable Conventions

1. **Never coerce `null`/`NaN` to `0`**: Use `src/lib/utils/numericGuards.ts` (`toFiniteOrNull`, `isFiniteLogValue`, `filterValidLogPairs`) instead of `Number(x || 0)` or `x || 0`. Display missing values as `—` or `N/A`.
2. **Never set `connectgaps: true`** on log plots—unlogged depth gaps must stay visibly broken (enforced by CI).
3. **Keep math authoritative in Python**: If you add a lightweight interactive preview helper in `src/lib/utils/`, lock it to a shared JSON vector in `tests/golden/*.json` verified by both `tests/test_golden_vectors.py` and `quick_pp/app/frontend/tests/goldenVectors.test.mjs`.
4. **Zero-warning TypeScript & WCAG 2.1 AA**: `npm run check` fails on any TypeScript error or Svelte `a11y_*` warning. Use native `<button>`/`<a>`, `<label for=...>`, `aria-label` on icon buttons, explicit Units of Measure, and `use:scrollAffordance` on dense scrollable panes.
5. **Never hand-edit `src/lib/api/openapi.generated.d.ts`**: Always regenerate it via `python scripts/qpp_dev.py sync-api`.
