## Summary
<!-- Describe what this PR changes and why. Link related issues, e.g. Closes #123. -->

## Change Type
- [ ] Petrophysics / Subsurface Engine (`quick_pp/`)
- [ ] Backend API / Storage / Auth (`quick_pp/app/backend/`, `quick_pp/database/`)
- [ ] Frontend UI / Visualization (`quick_pp/app/frontend/`)
- [ ] Tests / Documentation / CI

## Engineering & Petrophysics Guardrails Checklist
<!-- Check all items that apply; see AGENTS.md and CONTRIBUTING.md for details. -->

### Scientific & Numerical Integrity
- [ ] Physical constants come from `quick_pp/constants.py` and units are normalized via `quick_pp/core/units.py` (no silent unit assumptions)
- [ ] Missing/null/NaN values are preserved (no `|| 0` null coercion in TS; gap-capped thickness / `connectgaps: false` where applicable)
- [ ] Any shared Python/TypeScript formula is locked by a golden vector in `tests/golden/*.json`

### API, Security & Architecture
- [ ] New v1 routes live under `quick_pp/app/backend/api/v1/routers/` and project/well endpoints use `Depends(require_*)` RBAC guards from `api/v1/deps.py`
- [ ] Domain errors raise typed RFC 7807 `PetrophysicsDomainError` subclasses (`quick_pp/core/errors.py`) rather than silent `except Exception:` swallows
- [ ] `quick_pp/core/` stays free of `matplotlib`, `mlflow`, `fastapi`, `welly`, and `scikit-learn`; `quick_pp/__init__.py` remains PEP 562 lazy
- [ ] If FastAPI routes or Pydantic schemas changed, `quick_pp/app/frontend/src/lib/api/openapi.generated.d.ts` was regenerated

### Verification
- [ ] Test files are domain-named (no `test_sprint*` / `test_phase*` filenames)
- [ ] `ruff check quick_pp tests` passes
- [ ] `QPP_DATABASE_URL=sqlite:///:memory: pytest -q tests/test_repository_guardrails.py` and affected unit/regression tests pass
- [ ] Frontend `npm test`, `npm run check`, and `npm run build` pass (if frontend or API contract touched)
