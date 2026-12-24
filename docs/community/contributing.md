# Contributing to `quick_pp`

Thank you for your interest in contributing to `quick_pp`! We welcome contributions from petrophysicists, geoscientists, data scientists, software engineers, and students.

Whether you are reporting a bug, writing documentation, adding a tutorial notebook, or proposing a new petrophysical method, your help is appreciated.

> **Using an AI coding assistant?** See [`AGENTS.md`](https://github.com/imranfadhil/quick_pp/blob/main/AGENTS.md) for the machine-readable repository guardrails automatically read by coding agents.

---

## Core Philosophy & Engineering Guardrails

Before writing code, keep `quick_pp`'s architectural and petrophysical invariants in mind (many are statically enforced in CI via `tests/test_repository_guardrails.py`):

1. **Lightweight & Modular Core**:
   - `quick_pp/__init__.py` uses PEP 562 lazy imports so importing `quick_pp.core.*` or `quick_pp.constants` never eagerly imports `matplotlib`, `mlflow`, `welly`, or `fastapi`.
   - `quick_pp/core/` must remain free of web, plotting, and ML dependencies (`fastapi`, `matplotlib`, `mlflow`, `welly`, `scikit-learn`).
   - Keep external dependencies minimal; specialized capabilities belong in optional extras (`[app]`, `[ml]`, `[all]`).

2. **Python Single Source of Truth (SSOT) & Cross-Language Parity**:
   - Physical constants live in `quick_pp/constants.py` (served via `/quick_pp/meta/constants` and `/api/v1/meta/constants`).
   - Units of Measure live in `quick_pp/core/units.py` (Energistics-aligned UoM registry). Always normalize explicitly and fail loudly (`UnrecognizedUnitError`) on unknown or incompatible units.
   - Do not duplicate petrophysics formulas in TypeScript without adding a shared parity vector in `tests/golden/*.json` verified by both `tests/test_golden_vectors.py` and `quick_pp/app/frontend/tests/goldenVectors.test.mjs`.
   - **Never coerce missing/null/NaN log values to `0`.** Use `quick_pp/app/frontend/src/lib/utils/numericGuards.ts` in TypeScript and `quick_pp/app/backend/utils/json_sanitize.py` in Python.

3. **Petrophysical & Data Integrity Rigor**:
   - Cite literature/benchmarks for petrophysical equations (e.g., Archie, Waxman-Smits, Juhasz, Thomas-Stieber, Passey, Batzle-Wang, Gassmann, Leverett, Brooks-Corey, Iman-Conover).
   - Never bridge unlogged depth gaps or `-999.25` null sentinels during thickness integration (`ressum.py`, `upscaling.py`) or curve plotting (`curveDecimation.ts`).
   - Enforce explicit KB/DFE elevation datums for TVDSS pressure/gradient/overburden workflows, API RP 40 stress/permeability basis homogeneity for core data, blind-well `GroupKFold` for multi-well ML, and `GATE-11` (`validate_simulator_deck_ascii`) for simulator exports.

4. **Backend API Security, Auditability, Errors & Contracts**:
   - Place new REST endpoints under `quick_pp/app/backend/api/v1/routers/` (legacy `services/*.py` route growth is ratcheted in CI).
   - Every project- or well-scoped v1 route must enforce tenant RBAC & well ownership using dependencies from `quick_pp/app/backend/api/v1/deps.py` (`require_project_role`, `require_well_read_access`, `require_well_write_access`).
   - Raise typed RFC 7807 `PetrophysicsDomainError` subclasses (`quick_pp/core/errors.py`) instead of silent `except Exception:` swallows.
   - HTTP API mutations are automatically correlated with `X-Request-Id` and logged to `audit_log` via `quick_pp/app/backend/api/v1/audit.py`; calculations must preserve append-only `ParameterSet` / `CalcRun` provenance.
   - Offload CPU-bound Matplotlib/PDF rendering via `quick_pp/app/backend/services/report_worker.py` (`ProcessPoolExecutor`).
   - Never introduce raw `pickle`/`joblib`/`cloudpickle` deserialization in `quick_pp/app/backend/fastapi_mlflow/` (always use `safe_loader.py`).
   - **OpenAPI Contract Lock:** `openapi.generated.d.ts` is live-wired into `schema.d.ts` and `client.ts`. Whenever backend routes or Pydantic schemas change, regenerate `quick_pp/app/frontend/src/lib/api/openapi.generated.d.ts` (see below).

5. **UI/UX, Accessibility & Visualization Rigor**:
   - `npm run check` enforces `svelte-check --fail-on-warnings`, catching both TypeScript and Svelte accessibility (`a11y_*`) regressions in CI.
   - Use accessible semantic elements, keyboard navigation, explicit Units of Measure on all inputs/axes, clear null rendering (`—`/`N/A`, never `0`, never `connectgaps: true`), visible stale-lineage/QC banners, and confirmation dialogs for destructive or AI-assisted mutations.
   - Reuse `shadcn-svelte` / `bits-ui` primitives in `src/lib/components/ui/` and Tailwind design tokens.

6. **Discuss Before Implementing Large Features**:
   - Open an [Issue](https://github.com/imranfadhil/quick_pp/issues) or [GitHub Discussion](https://github.com/imranfadhil/quick_pp/discussions) before embarking on major new features or API redesigns.

---

## Development Setup

We recommend [`uv`](https://github.com/astral-sh/uv) for Python 3.11+ and Node.js 22 for the SvelteKit frontend.

### 1. Fork, Clone & Create Python Environment

```bash
git clone https://github.com/<your-username>/quick_pp.git
cd quick_pp

uv venv --python 3.11
source .venv/bin/activate    # On Windows: .venv\Scripts\activate
uv pip install -e ".[core,ml,app,test,dev]"
```

### 2. Install Frontend Dependencies (Node.js 22)

```bash
cd quick_pp/app/frontend
npm ci
```

### 3. Optional Pre-Commit Hooks (Recommended)

```bash
pip install pre-commit
pre-commit install
```

This runs Ruff, YAML/JSON hygiene, and `tests/test_repository_guardrails.py` automatically before each commit.

---

## Standards & Quality Checks

### Quick One-Command Shortcuts (Recommended)
Run everything with one command (works on Linux/macOS/WSL via `make` or on any OS including Windows via `python scripts/qpp_dev.py`):

```bash
make check          # Fast pre-PR check: Ruff + security + guardrails + Svelte/a11y check
make fix            # Auto-fix Ruff lint issues
make sync-api       # Regenerate frontend OpenAPI TypeScript contract (when routes/schemas change)
make test-fast      # Guardrails + golden parity + frontend unit tests
make test           # Full CI parity (lint + full pytest + sync-api + frontend test/check/build)
```

> **Windows / without `make`:** replace `make <target>` with `python scripts/qpp_dev.py <target>` (e.g., `python scripts/qpp_dev.py check`).
> **Path-filtered CI:** Pull requests automatically skip unrelated heavy jobs (for example, pure petrophysics or docs PRs skip the frontend build).

### 1. Backend Testing (`pytest`)
- **Use domain-named test files only** (e.g., `tests/test_units_and_las_hygiene.py`). Never name test files `test_sprint*` or `test_phase*`.
- Tests must run offline with synthetic/mock well data (never commit proprietary logs).

```bash
# Run full test suite (matches CI with in-memory DB & Hypothesis CI profile)
QPP_DATABASE_URL=sqlite:///:memory: QPP_HYPOTHESIS_PROFILE=ci pytest -q tests/

# Run static repository architecture & compliance guardrails
pytest -q tests/test_repository_guardrails.py
```

### 2. Frontend Testing, Type-Check & Build

```bash
cd quick_pp/app/frontend
npm test          # Unit tests + cross-language golden parity suites
npm run check     # svelte-kit sync && svelte-check --fail-on-warnings (0 errors, 0 warnings/a11y)
npm run build     # Production SSR + client build
```

### 3. OpenAPI TypeScript Contract Regeneration
Required whenever FastAPI routes or Pydantic models change (enforced by CI):

```bash
make sync-api   # cross-platform: python scripts/qpp_dev.py sync-api
```

### 4. Code Formatting & Linting (`ruff` & `black`)
- **Line length**: 88 characters.

```bash
ruff check quick_pp tests
ruff check --fix quick_pp tests
black --check quick_pp tests
```

### 5. Documentation (`mkdocs`)
- Use **Google-style** docstrings.
- Preview locally with `mkdocs serve` (`http://127.0.0.1:8000`).

---

## Branching, PR & Release Strategy

`quick_pp` follows **GitHub Flow (Trunk-Based Development)** with a single always-releasable `main` branch and short-lived working branches:

### 1. Branch Model & Naming
- **`main` is protected and always releasable:** Never push directly to `main`. All changes enter via Pull Request with passing CI checks.
- **No long-lived `develop` branch:** Because `quick_pp` ships a single active release line (PyPI + Docker Hub), keeping one trunk avoids merge conflicts on `openapi.generated.d.ts`, `uv.lock`, and `package-lock.json`.
- **Short-lived, single-topic branches:** Keep each branch focused on one logical change (1–3 days max) so path-filtered CI skips unrelated heavy jobs, code reviews stay focused, and reverts stay safe.
- **Branch naming conventions:**
  - `feat/<short-topic>` — new feature or petrophysical method
  - `fix/<short-topic>` — bug fix
  - `docs/<short-topic>` — documentation or tutorial notebooks
  - `refactor/<short-topic>` / `chore/<short-topic>` — internal cleanup, tooling, or dependencies
  - `release/v<X.Y.Z>` — version bump and changelog preparation PR
  - `hotfix/v<X.Y.Z>` — emergency patch branched from a prior release tag (only if `main` has unreleased work that cannot ship yet)

### 2. Commit Messages, Merge Strategy & Cleanup
- **PR titles & commits:** Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat(saturation): ...`, `fix(export): ...`, `docs(workflows): ...`) for PR titles so changelog entries stay clear and consistent.
- **Merge strategy:** Prefer **Squash and Merge** for feature, fix, and docs PRs to keep `main` history linear and easy to revert.
- **Branch cleanup:** Delete head branches after merge (automatically on GitHub) and prune merged local branches (`git branch -d <branch>`).

### 3. Releases & Hotfixes
- **Standard release:** Branch `release/v<X.Y.Z>` from `main` → run `python scripts/release.py --bump <X.Y.Z>` and update [changelog.md](changelog.md) → open a PR into `main` → merge once full CI passes → create and push the annotated tag `v<X.Y.Z>` on the merged `main` commit → publish to PyPI & Docker Hub. See [`scripts/README.md`](https://github.com/imranfadhil/quick_pp/blob/main/scripts/README.md) for the full release checklist.
- **Hotfix:** Normally land a `fix/...` PR on `main` and cut the next patch release. Only if `main` has unreleased changes that cannot ship yet, branch `hotfix/v<X.Y.Z>` from the latest release tag, apply the fix, tag and publish, and cherry-pick/PR the fix back into `main`.

---

## Submitting a Pull Request

1. Create a short-lived, single-topic branch from an up-to-date `main` (`feat/...`, `fix/...`, `docs/...`):
   ```bash
   git checkout main && git pull --ff-only
   git checkout -b feat/your-topic
   ```
2. Run local checks (fast check or full CI parity):
   ```bash
   make check          # fast pre-PR check (~30s)
   make test-fast      # guardrails + golden parity + frontend unit tests
   # Or full CI parity: make test
   ```
3. If you touched backend routes/schemas, run `make sync-api` and commit the updated `openapi.generated.d.ts`.
4. Rebase or merge latest `main` if needed, push your branch, and open a PR against `main`. Use a Conventional Commit PR title, complete the PR checklist, reference related issues (`Closes #123`), and attach screenshots for UI/plot changes.

---

## Recognition

All contributors are valued and recognized in `README.md`, `SUPPORTERS.md`, and [authors.md](authors.md).
