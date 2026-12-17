"""Static repository architecture, security, and scientific governance guardrails.

Runs automatically inside ``pytest`` and GitHub Actions CI to prevent regressions
from human contributors or AI coding agents across the core invariants documented
in ``AGENTS.md`` and ``CONTRIBUTING.md``.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import List, Set

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = REPO_ROOT / "quick_pp" / "core"
V1_ROUTERS_DIR = REPO_ROOT / "quick_pp" / "app" / "backend" / "api" / "v1" / "routers"
MLFLOW_BACKEND_DIR = REPO_ROOT / "quick_pp" / "app" / "backend" / "fastapi_mlflow"
GOLDEN_DIR = REPO_ROOT / "tests" / "golden"
FRONTEND_LIB_DIR = REPO_ROOT / "quick_pp" / "app" / "frontend" / "src" / "lib"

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
        f"(see AGENTS.md Section 5): {offenders}"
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
