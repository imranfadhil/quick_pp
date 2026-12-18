# GitHub Copilot Instructions for `quick_pp`

Follow all engineering, petrophysics, security, and testing guardrails defined in [`AGENTS.md`](../AGENTS.md).

## High-Priority Non-Negotiables
1. **Python SSOT & Parity:** Physical constants belong in `quick_pp/constants.py` and units in `quick_pp/core/units.py`. Never coerce missing/null/NaN petrophysical values to `0` (use `numericGuards.ts` in TypeScript and `sanitize_json_value` in Python) and never set `connectgaps: true` on plots. Mirror any shared TS/Python formula in `tests/golden/*.json`.
2. **Modular v1 API, Tenant Security & Auditability:** Place new endpoints under `quick_pp/app/backend/api/v1/routers/` (legacy `services/` route growth is ratcheted). Every project- or well-scoped route MUST enforce `require_project_role`, `require_well_read_access`, or `require_well_write_access` from `quick_pp/app/backend/api/v1/deps.py`. Keep `mutation_audit_middleware` (`api/v1/audit.py`) and append-only `ParameterSet`/`CalcRun` provenance intact.
3. **RFC 7807 Domain Errors:** Raise typed subclasses of `PetrophysicsDomainError` (`quick_pp/core/errors.py`) instead of swallowing errors with broad `except Exception:`.
4. **Featherlight Core & Safe ML:** Keep `quick_pp/core/` free of `matplotlib`, `mlflow`, `fastapi`, `welly`, and `scikit-learn`. Keep `quick_pp/__init__.py` PEP 562 lazy. Never deserialize untrusted `.pkl`/`.joblib` files in `quick_pp/app/backend/fastapi_mlflow/`.
5. **UI/UX, Accessibility & OpenAPI Lock:** Reuse `src/lib/components/ui/` primitives, label all units explicitly, and satisfy `svelte-check --fail-on-warnings` (including Svelte `a11y_*` rules). After any backend route/schema change, run `make sync-api` (`python scripts/qpp_dev.py sync-api`). Name test files and functions by domain (never `test_sprint*`, `test_phase<N>*`, or `test_step<N>*`), and verify locally with `make check` or `make test-fast` (`python scripts/qpp_dev.py ...`).
