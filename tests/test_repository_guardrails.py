"""Static repository architecture, security, and scientific governance guardrails.

Runs automatically inside ``pytest`` and GitHub Actions CI to prevent regressions
from human contributors or AI coding agents across the core invariants documented
in ``AGENTS.md`` and ``CONTRIBUTING.md``.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import List, Set

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = REPO_ROOT / "quick_pp" / "core"
V1_ROUTERS_DIR = REPO_ROOT / "quick_pp" / "app" / "backend" / "api" / "v1" / "routers"
LEGACY_SERVICES_DIR = REPO_ROOT / "quick_pp" / "app" / "backend" / "services"
MLFLOW_BACKEND_DIR = REPO_ROOT / "quick_pp" / "app" / "backend" / "fastapi_mlflow"
GOLDEN_DIR = REPO_ROOT / "tests" / "golden"
FRONTEND_DIR = REPO_ROOT / "quick_pp" / "app" / "frontend"
FRONTEND_SRC_DIR = FRONTEND_DIR / "src"
FRONTEND_LIB_DIR = FRONTEND_SRC_DIR / "lib"

# Ratchet ceilings for legacy backend services (must only trend downward; all new
# routes and error handling belong in api/v1/routers/ with full RBAC & RFC 7807 errors).
LEGACY_SERVICE_ROUTE_CEILING = 310
LEGACY_SERVICE_SILENT_SWALLOW_CEILING = 90

# New non-generated Python/Svelte/TypeScript source files must stay under this ceiling
# (see AGENTS.md Section 7 "Module & Component Size Discipline"). Existing files above
# this limit are grandfathered at their high-water mark so they only shrink over time.
NEW_SOURCE_FILE_LINE_LIMIT = 2500
GRANDFATHERED_LARGE_FILE_CEILINGS: dict[str, int] = {
    "quick_pp/app/backend/services/ancillary.py": 5400,
    "quick_pp/app/backend/services/database.py": 4400,
    "quick_pp/app/backend/services/fpt.py": 2950,
    "quick_pp/app/backend/services/report/context.py": 7000,
    "quick_pp/app/backend/services/workspace/_common.py": 2750,
    "quick_pp/app/backend/services/workspace/_schemas.py": 4100,
    "quick_pp/app/backend/services/workspace/conditioning.py": 3450,
    "quick_pp/app/backend/services/workspace/lithology.py": 3800,
    "quick_pp/app/backend/services/workspace/multi_well_qaqc.py": 2600,
    "quick_pp/app/backend/services/workspace/saturation.py": 2600,
    "quick_pp/app/backend/services/workspace/shf.py": 3200,
    "quick_pp/app/frontend/src/lib/components/modules/InspectorAncillary.svelte": 5400,
    "quick_pp/app/frontend/src/lib/components/modules/InspectorLithoPoro.svelte": 7850,
    "quick_pp/app/frontend/src/lib/components/modules/InspectorQaqc.svelte": 6900,
    "quick_pp/app/frontend/src/lib/components/modules/InspectorSaturation.svelte": 4100,
    "quick_pp/app/frontend/src/lib/components/modules/MultiWellInventory.svelte": 2650,
    "quick_pp/app/frontend/src/lib/components/modules/MultiWellQaqc.svelte": 2650,
    "quick_pp/app/frontend/src/lib/components/modules/MultiWellShf.svelte": 3100,
    "quick_pp/app/frontend/src/lib/components/modules/MultiWellSwirr.svelte": 4150,
    "quick_pp/app/frontend/src/lib/components/workbench/CrossplotCanvas.svelte": 6100,
    "quick_pp/app/frontend/src/lib/components/workbench/LogTrackCanvas.svelte": 7700,
    "quick_pp/app/frontend/src/lib/components/workbench/wellSection/WellSectionRenderer.svelte": 3000,
    "quick_pp/app/frontend/src/lib/state/projectData.svelte.ts": 7150,
    "quick_pp/app/frontend/src/lib/state/wellData.svelte.ts": 7400,
    "quick_pp/app/frontend/src/lib/state/workbench.svelte.ts": 3050,
    "quick_pp/app/frontend/src/lib/utils/hcCorrQc.ts": 3600,
    "quick_pp/app/frontend/src/lib/utils/rhobReconQc.ts": 3050,
    "quick_pp/core_analysis.py": 4400,
    "quick_pp/database/objects.py": 5950,
    "quick_pp/fluid_type.py": 2550,
    "quick_pp/handover.py": 5950,
    "quick_pp/las_handler.py": 5250,
    "quick_pp/plotter/report_plots.py": 4900,
    "quick_pp/qaqc.py": 7800,
    "quick_pp/rock_type.py": 3600,
    "quick_pp/saturation.py": 8250,
    "quick_pp/scal.py": 4300,
}

FORBIDDEN_CORE_IMPORTS: Set[str] = {
    "dlisio",
    "fastapi",
    "lasio",
    "matplotlib",
    "mlflow",
    "plotly",
    "sklearn",
    "sqlalchemy",
    "starlette",
    "welly",
}

RBAC_DEPENDENCY_NAMES: Set[str] = {
    "require_project_role",
    "require_well_read_access",
    "require_well_write_access",
}

UNSAFE_DESERIALIZER_CALLS: Set[tuple[str, str]] = {
    ("pickle", "load"),
    ("pickle", "loads"),
    ("joblib", "load"),
    ("cloudpickle", "load"),
    ("cloudpickle", "loads"),
}


def _iter_python_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob("*.py") if "__pycache__" not in p.parts)


def _extract_top_level_imports(tree: ast.AST) -> Set[str]:
    roots: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _decorator_route_path(decorator: ast.AST) -> str | None:
    """Return the route path literal for ``@router.<method>("/path", ...)`` decorators."""
    if not isinstance(decorator, ast.Call):
        return None
    if not isinstance(decorator.func, ast.Attribute):
        return None
    if decorator.func.attr not in {
        "get",
        "post",
        "put",
        "patch",
        "delete",
        "api_route",
    }:
        return None
    if decorator.args and isinstance(decorator.args[0], ast.Constant):
        if isinstance(decorator.args[0].value, str):
            return decorator.args[0].value
    for kw in decorator.keywords:
        if (
            kw.arg == "path"
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            return kw.value.value
    return None


def _node_references_rbac_dep(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in RBAC_DEPENDENCY_NAMES:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in RBAC_DEPENDENCY_NAMES:
            return True
    return False


def test_test_filenames_are_domain_named():
    """All test files must be domain-named (never test_sprint*, test_phase*, or test_step*)."""
    pattern = re.compile(r"^test_(sprint|phase|step)\d*([_.-]|$)", re.IGNORECASE)
    offenders = [
        p.name
        for p in sorted((REPO_ROOT / "tests").glob("test_*.py"))
        if pattern.match(p.name)
    ]
    assert not offenders, (
        "Rename milestone-numbered test files to domain-specific names "
        f"(see AGENTS.md Section 6; e.g., test_units_and_las_hygiene.py): {offenders}"
    )


def test_core_package_has_no_heavy_or_web_imports():
    """quick_pp/core/ must stay featherlight and free of plotting, ML, or web imports."""
    violations: List[str] = []
    for path in _iter_python_files(CORE_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        bad = sorted(_extract_top_level_imports(tree) & FORBIDDEN_CORE_IMPORTS)
        if bad:
            violations.append(f"{path.relative_to(REPO_ROOT)}: {bad}")
    assert not violations, (
        "Forbidden heavy/web imports found inside quick_pp/core/ "
        "(see AGENTS.md Section 3):\n" + "\n".join(violations)
    )


def test_v1_project_and_well_routes_enforce_rbac_dependencies():
    """Every project- or well-scoped route under api/v1/routers/ must declare an RBAC dependency."""
    violations: List[str] = []
    for path in _iter_python_files(V1_ROUTERS_DIR):
        if path.name == "__init__.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        router_has_global_rbac = any(
            isinstance(n, ast.Assign) and _node_references_rbac_dep(n.value)
            for n in tree.body
        )
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                route_path = _decorator_route_path(dec)
                if route_path is None:
                    continue
                if "{project_id}" not in route_path and "{well_name}" not in route_path:
                    continue
                has_rbac = (
                    router_has_global_rbac
                    or _node_references_rbac_dep(dec)
                    or _node_references_rbac_dep(node.args)
                )
                if not has_rbac:
                    violations.append(
                        f"{path.relative_to(REPO_ROOT)}:{node.lineno} "
                        f"{node.name} ({route_path}) is missing a Depends(require_*) RBAC guard"
                    )
    assert not violations, (
        "Project/well v1 routes must enforce router-level RBAC via api/v1/deps.py "
        "(see AGENTS.md Section 3):\n" + "\n".join(violations)
    )


def test_v1_routers_have_no_silent_broad_exception_swallows():
    """api/v1/routers/ must raise RFC 7807 PetrophysicsDomainError, never swallow exceptions silently."""
    violations: List[str] = []
    for path in _iter_python_files(V1_ROUTERS_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if node.type is None:
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno} bare 'except:'"
                )
                continue
            if (
                isinstance(node.type, ast.Name)
                and node.type.id == "Exception"
                and len(node.body) == 1
                and isinstance(node.body[0], ast.Pass)
            ):
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno} silent 'except Exception: pass'"
                )
    assert not violations, (
        "Silent exception swallows are forbidden in v1 routers; raise a typed "
        "PetrophysicsDomainError subclass instead (see AGENTS.md Section 3):\n"
        + "\n".join(violations)
    )


def test_mlflow_backend_has_no_direct_unsafe_deserializers():
    """MLflow backend loaders must route through safe_loader.py, never raw pickle/joblib.load."""
    violations: List[str] = []
    for path in _iter_python_files(MLFLOW_BACKEND_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and (node.func.value.id, node.func.attr) in UNSAFE_DESERIALIZER_CALLS
            ):
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno} "
                    f"calls {node.func.value.id}.{node.func.attr}()"
                )
    assert not violations, (
        "Unsafe deserialization call detected in fastapi_mlflow backend "
        "(see AGENTS.md Section 3):\n" + "\n".join(violations)
    )


def test_golden_vectors_have_bidirectional_python_and_frontend_coverage():
    """Every tests/golden/*.json fixture must be verified by BOTH Python and Frontend parity suites."""
    golden_files = sorted(p.name for p in GOLDEN_DIR.glob("*.json"))
    assert golden_files, "Expected shared golden parity vectors under tests/golden/"

    py_src = (REPO_ROOT / "tests" / "test_golden_vectors.py").read_text(
        encoding="utf-8"
    )
    ts_src = (
        REPO_ROOT / "quick_pp" / "app" / "frontend" / "tests" / "goldenVectors.test.mjs"
    ).read_text(encoding="utf-8")

    missing_py = [name for name in golden_files if name not in py_src]
    missing_ts = [name for name in golden_files if name not in ts_src]

    assert not missing_py, (
        f"Golden vectors missing from tests/test_golden_vectors.py: {missing_py}"
    )
    assert not missing_ts, (
        "Golden vectors missing from quick_pp/app/frontend/tests/goldenVectors.test.mjs: "
        f"{missing_ts}"
    )


def test_frontend_ts_modules_have_no_duplicate_exports():
    """Prevent duplicate exported symbol declarations in frontend API client and utils."""
    export_re = re.compile(
        r"^\s*export\s+(?:async\s+)?(?:function|const|let|class)\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"
    )
    targets = [
        FRONTEND_LIB_DIR / "api" / "client.ts",
        *sorted((FRONTEND_LIB_DIR / "utils").glob("*.ts")),
    ]
    violations: List[str] = []
    for ts_file in targets:
        if not ts_file.is_file():
            continue
        seen: dict[str, int] = {}
        for lineno, line in enumerate(
            ts_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            m = export_re.match(line)
            if not m:
                continue
            sym = m.group(1)
            if sym in seen:
                violations.append(
                    f"{ts_file.relative_to(REPO_ROOT)}:{lineno} duplicates export '{sym}' "
                    f"(first declared at line {seen[sym]})"
                )
            else:
                seen[sym] = lineno
    assert not violations, (
        "Duplicate TypeScript exports detected (will break Vite/esbuild production build):\n"
        + "\n".join(violations)
    )


def test_governance_docs_present_and_non_empty():
    """Contributor and AI-agent guardrail documentation must remain present in the repository."""
    required = [
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "CONTRIBUTING.md",
        REPO_ROOT / "Makefile",
        REPO_ROOT / "scripts" / "qpp_dev.py",
        REPO_ROOT / ".github" / "copilot-instructions.md",
        REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md",
        REPO_ROOT / ".pre-commit-config.yaml",
    ]
    missing = [
        str(p.relative_to(REPO_ROOT))
        for p in required
        if not p.is_file() or p.stat().st_size == 0
    ]
    assert not missing, f"Missing or empty governance documentation files: {missing}"


def test_test_functions_are_domain_named():
    """Test function names must be domain-named (never test_sprint*, test_phase<N>*, test_step<N>*)."""
    pattern = re.compile(r"^test_(sprint|phase|step)\d+([_]|$)", re.IGNORECASE)
    offenders: List[str] = []
    for path in sorted((REPO_ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if pattern.match(node.name):
                    offenders.append(f"{path.name}:{node.lineno} {node.name}")
    assert not offenders, (
        "Rename milestone-numbered test functions to domain-specific names "
        "(see AGENTS.md Section 6):\n" + "\n".join(offenders)
    )


def test_package_init_stays_pep562_lazy():
    """quick_pp/__init__.py must keep PEP 562 __getattr__ and avoid eager heavy/submodule imports."""
    init_path = REPO_ROOT / "quick_pp" / "__init__.py"
    tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))

    has_getattr = any(
        isinstance(node, ast.FunctionDef) and node.name == "__getattr__"
        for node in tree.body
    )
    assert has_getattr, (
        "quick_pp/__init__.py must define PEP 562 __getattr__ for lazy submodule loading."
    )

    eager_imports = _extract_top_level_imports(tree)
    bad_heavy = sorted(eager_imports & FORBIDDEN_CORE_IMPORTS)
    assert not bad_heavy, (
        f"quick_pp/__init__.py must not eagerly import heavy dependencies: {bad_heavy}"
    )

    eager_internal: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("quick_pp."):
                    eager_internal.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or (node.module and node.module.startswith("quick_pp")):
                eager_internal.append(node.module or ".")
    assert not eager_internal, (
        "quick_pp/__init__.py must load internal submodules lazily via __getattr__, "
        f"not at top level: {eager_internal}"
    )


def test_legacy_services_route_count_does_not_grow():
    """New REST endpoints must be added to api/v1/routers/, never appended to legacy services/."""
    route_count = 0
    for path in _iter_python_files(LEGACY_SERVICES_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                if _decorator_route_path(dec) is not None or (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr
                    in {"get", "post", "put", "patch", "delete", "api_route"}
                ):
                    route_count += 1
    assert route_count <= LEGACY_SERVICE_ROUTE_CEILING, (
        f"Legacy services/ route count grew to {route_count} "
        f"(ratchet ceiling {LEGACY_SERVICE_ROUTE_CEILING}).\n"
        "Fix: place net-new endpoints in quick_pp/app/backend/api/v1/routers/ "
        "(registered in api/v1/routers/__init__.py) with Depends(require_*) RBAC "
        "(editing existing legacy routes does not trip this check)."
    )


def test_legacy_services_silent_exception_swallows_do_not_grow():
    """Legacy services/ must not accumulate any new bare 'except:' or silent 'except ...: pass'."""
    swallow_count = 0
    for path in _iter_python_files(LEGACY_SERVICES_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            if node.type is None or (
                len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            ):
                swallow_count += 1
    assert swallow_count <= LEGACY_SERVICE_SILENT_SWALLOW_CEILING, (
        f"Silent exception swallows in services/ grew to {swallow_count} "
        f"(ratchet ceiling {LEGACY_SERVICE_SILENT_SWALLOW_CEILING}).\n"
        "Fix: raise a typed PetrophysicsDomainError subclass (quick_pp/core/errors.py) "
        "or log the failure explicitly instead of `except ...: pass`."
    )


def test_openapi_generated_contract_is_wired_into_frontend_api():
    """openapi.generated.d.ts must be actively imported by schema.d.ts and client.ts (never dead code)."""
    schema_src = (FRONTEND_LIB_DIR / "api" / "schema.d.ts").read_text(encoding="utf-8")
    client_src = (FRONTEND_LIB_DIR / "api" / "client.ts").read_text(encoding="utf-8")
    generated_path = FRONTEND_LIB_DIR / "api" / "openapi.generated.d.ts"

    assert generated_path.is_file() and generated_path.stat().st_size > 0, (
        "Missing generated OpenAPI TypeScript contract at src/lib/api/openapi.generated.d.ts.\n"
        "Fix: run `make sync-api` (or `python scripts/qpp_dev.py sync-api`)."
    )
    assert "./openapi.generated" in schema_src, (
        "src/lib/api/schema.d.ts must import and anchor to ./openapi.generated"
    )
    assert "VerifiedLegacyPaths" in schema_src, (
        "src/lib/api/schema.d.ts must compile-time verify legacy paths against GeneratedPaths"
    )
    assert "./openapi.generated" in client_src, (
        "src/lib/api/client.ts must wire the generated OpenAPI contract"
    )


def test_frontend_utils_have_no_petrophysical_zero_null_coercion():
    """Frontend utility modules must preserve null/NaN via numericGuards.ts instead of `|| 0`."""
    # Standalone HTML export template emits UI track pixel widths (non-petrophysical).
    ui_width_allowlist = {"wellPlotExport.ts"}
    zero_fallback_re = re.compile(r"\|\|\s*0(?:\.0+)?\b")
    violations: List[str] = []

    for ts_file in sorted((FRONTEND_LIB_DIR / "utils").glob("*.ts")):
        if ts_file.name in ui_width_allowlist:
            continue
        for lineno, line in enumerate(
            ts_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = line.strip()
            if stripped.startswith("//") or "qpp-allow-zero-fallback" in line:
                continue
            if zero_fallback_re.search(line):
                violations.append(
                    f"{ts_file.relative_to(REPO_ROOT)}:{lineno}: {stripped}"
                )
    assert not violations, (
        "Null-to-zero coercion (`|| 0`) detected in frontend utils (see AGENTS.md Section 1).\n"
        "Fix: use toFiniteNumber / toFiniteOrNull from src/lib/utils/numericGuards.ts "
        "(for genuine non-petrophysical UI pixel dimensions, annotate with `// qpp-allow-zero-fallback`):\n"
        + "\n".join(violations)
    )


def test_frontend_plots_never_bridge_null_depth_gaps():
    """Plotly traces must never set `connectgaps: true` across unlogged depth gaps or nulls."""
    connectgaps_true_re = re.compile(r"\bconnectgaps\s*:\s*true\b")
    violations: List[str] = []

    for path in sorted(FRONTEND_SRC_DIR.rglob("*")):
        if path.suffix not in {".ts", ".js", ".svelte"} or not path.is_file():
            continue
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if connectgaps_true_re.search(line):
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}"
                )
    assert not violations, (
        "Forbidden `connectgaps: true` found in frontend source (see AGENTS.md Section 2):\n"
        + "\n".join(violations)
    )


def test_frontend_svelte_check_enforces_zero_warnings_and_a11y():
    """Frontend `npm run check` must pass `--fail-on-warnings` so TS + Svelte a11y warnings fail CI."""
    pkg = json.loads((FRONTEND_DIR / "package.json").read_text(encoding="utf-8"))
    check_script = pkg.get("scripts", {}).get("check", "")
    assert "svelte-check" in check_script and "--fail-on-warnings" in check_script, (
        "quick_pp/app/frontend/package.json scripts.check must run "
        "`svelte-check ... --fail-on-warnings` to enforce zero warnings and Svelte a11y checks."
    )


def test_backend_mutation_audit_middleware_and_nginx_proxy_parity():
    """FastAPI must register HTTP mutation audit middleware and Nginx must proxy /quick_pp & /api/v1."""
    main_src = (REPO_ROOT / "quick_pp" / "app" / "backend" / "main.py").read_text(
        encoding="utf-8"
    )
    assert "mutation_audit_middleware" in main_src, (
        "quick_pp/app/backend/main.py must register mutation_audit_middleware for API auditability."
    )

    nginx_src = (REPO_ROOT / "quick_pp" / "app" / "docker" / "nginx.conf").read_text(
        encoding="utf-8"
    )
    assert "quick_pp" in nginx_src and "api/v1" in nginx_src, (
        "quick_pp/app/docker/nginx.conf must proxy both /quick_pp and /api/v1."
    )


def test_source_file_size_guardrail():
    """Enforce new-file size cap and grandfathered high-water-mark ceilings (AGENTS.md Section 7)."""
    ignored_dirs = {"__pycache__", "node_modules", ".svelte-kit", "build", "dist"}
    violations: List[str] = []

    for path in sorted((REPO_ROOT / "quick_pp").rglob("*")):
        if any(part in ignored_dirs for part in path.parts):
            continue
        if (
            not path.is_file()
            or path.suffix not in {".py", ".svelte", ".ts"}
            or path.name.endswith(".generated.d.ts")
        ):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        line_count = sum(1 for _ in path.open("rb"))
        ceiling = GRANDFATHERED_LARGE_FILE_CEILINGS.get(rel, NEW_SOURCE_FILE_LINE_LIMIT)
        if line_count > ceiling:
            violations.append(f"{rel}: {line_count} lines (ceiling {ceiling})")

    assert not violations, (
        "Source file size guardrail violated (see AGENTS.md Section 7):\n"
        + "\n".join(violations)
        + "\nFix: extract cohesive submodules/helpers rather than growing monolithic files."
    )


def test_architecture_docs_reference_existing_repo_paths():
    """Architecture guides and app folder READMEs must not reference stale or nonexistent repo paths."""
    doc_files = [
        *sorted((REPO_ROOT / "docs" / "architecture").glob("*.md")),
        REPO_ROOT / "quick_pp" / "app" / "backend" / "README.md",
        REPO_ROOT / "quick_pp" / "app" / "frontend" / "README.md",
    ]
    assert len(doc_files) >= 8, (
        "Expected docs/architecture/*.md and backend/frontend READMEs to exist."
    )

    repo_path_re = re.compile(
        r"`((?:quick_pp|tests|scripts|deploy|notebooks|docs)/[A-Za-z0-9_./-]+)`"
    )
    missing: List[str] = []
    for doc_file in doc_files:
        assert doc_file.is_file(), (
            f"Missing documentation file: {doc_file.relative_to(REPO_ROOT)}"
        )
        text = doc_file.read_text(encoding="utf-8")
        for match in repo_path_re.finditer(text):
            raw = match.group(1).rstrip("/")
            if "*" in raw or "{" in raw or "..." in raw:
                continue
            target = REPO_ROOT / raw
            if not target.exists():
                missing.append(f"{doc_file.relative_to(REPO_ROOT).as_posix()}: `{raw}`")

    assert not missing, (
        "Architecture documentation references nonexistent repository paths:\n"
        + "\n".join(sorted(set(missing)))
    )
