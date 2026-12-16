# GitHub Copilot Instructions for `quick_pp`

Follow all engineering, petrophysics, security, and testing guardrails defined in [`AGENTS.md`](../AGENTS.md).

## High-Priority Non-Negotiables
1. **Python SSOT & Parity:** Physical constants belong in `quick_pp/constants.py` and units in `quick_pp/core/units.py`. Never coerce missing/null/NaN petrophysical values to `0` (use `numericGuards.ts` in TypeScript and `sanitize_json_value` in Python). Mirror any shared TS/Python formula in `tests/golden/*.json`.
2. **Modular v1 API & Tenant Security:** Place new endpoints under `quick_pp/app/backend/api/v1/routers/`. Every project- or well-scoped route MUST enforce `require_project_role`, `require_well_read_access`, or `require_well_write_access` from `quick_pp/app/backend/api/v1/deps.py`.
3. **RFC 7807 Domain Errors:** Raise typed subclasses of `PetrophysicsDomainError` (`quick_pp/core/errors.py`) instead of swallowing errors with broad `except Exception:`.
4. **Featherlight Core & Safe ML:** Keep `quick_pp/core/` free of `matplotlib`, `mlflow`, `fastapi`, `welly`, and `scikit-learn`. Keep `quick_pp/__init__.py` PEP 562 lazy. Never deserialize untrusted `.pkl`/`.joblib` files in `quick_pp/app/backend/fastapi_mlflow/`.
5. **OpenAPI Lock & Domain-Named Tests:** Regenerate `quick_pp/app/frontend/src/lib/api/openapi.generated.d.ts` after any backend route/schema change. Name tests by domain (never `test_sprint*` or `test_phase*`), and verify `tests/test_repository_guardrails.py`, `ruff check`, `npm test`, and `npm run check`.
