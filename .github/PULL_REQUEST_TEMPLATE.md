## Summary
<!-- Describe what this PR changes and why. Link related issues, e.g. Closes #123. -->

## Change Type
- [ ] Petrophysics / Subsurface Engine (`quick_pp/`)
- [ ] Backend API / Storage / Auth (`quick_pp/app/backend/`, `quick_pp/database/`)
- [ ] Frontend UI / Visualization (`quick_pp/app/frontend/`)
- [ ] Tests / Documentation / CI

## Engineering & Petrophysics Guardrails Checklist
<!-- Check only the sections that apply to your PR (CI automatically skips unrelated jobs based on changed paths). Quick local check: `make check` (or `python scripts/qpp_dev.py check`). -->

### Scientific & Numerical Integrity
- [ ] Physical constants come from `quick_pp/constants.py` and units are normalized via `quick_pp/core/units.py` (no silent unit assumptions)
- [ ] Missing/null/NaN values are preserved (no `|| 0` null coercion in TS; gap-capped thickness / `connectgaps: false` where applicable)
- [ ] Any shared Python/TypeScript formula is locked by a golden vector in `tests/golden/*.json`

### API, Security & Auditability
- [ ] New v1 routes live under `quick_pp/app/backend/api/v1/routers/` (not appended to legacy `services/`) and project/well endpoints use `Depends(require_*)` RBAC guards from `api/v1/deps.py`
- [ ] Domain errors raise typed RFC 7807 `PetrophysicsDomainError` subclasses (`quick_pp/core/errors.py`) rather than silent `except Exception:` swallows
- [ ] Mutations preserve `mutation_audit_middleware` / `X-Request-Id` audit logging and append-only `ParameterSet` / `CalcRun` provenance where applicable
- [ ] `quick_pp/core/` stays free of `matplotlib`, `mlflow`, `fastapi`, `welly`, and `scikit-learn`; `quick_pp/__init__.py` remains PEP 562 lazy
- [ ] If FastAPI routes or Pydantic schemas changed, `quick_pp/app/frontend/src/lib/api/openapi.generated.d.ts` was regenerated (live-wired into `schema.d.ts` & `client.ts`)

### UI/UX & Accessibility (if frontend touched)
- [ ] Reuses `src/lib/components/ui/` primitives, displays explicit Units of Measure on inputs/axes, renders nulls clearly (never `0` or `connectgaps: true`), and preserves keyboard/ARIA accessibility
- [ ] Destructive actions, manual overrides, and AI/MCP writes have explicit confirmation / preview states, plus clear loading, empty, stale-lineage, and error remediation UI

### Verification
- [ ] Test files and test functions are domain-named (no milestone `test_sprint*` / `test_phase<N>*` / `test_step<N>*` names)
- [ ] `make check` (or `python scripts/qpp_dev.py check`) passes cleanly (Ruff lint/security + architecture/SSOT/audit guardrails + `svelte-check`)
- [ ] Affected unit/regression tests pass, or `make test` (full CI parity) passes before merge (and `make sync-api` was run if backend routes/schemas changed)
