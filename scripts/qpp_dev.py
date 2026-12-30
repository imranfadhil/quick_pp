#!/usr/bin/env python3
"""Cross-platform developer ergonomics CLI for quick_pp guardrails & checks.

Works identically on Linux, macOS, and Windows (no bash/make required):

    python scripts/qpp_dev.py check       # Fast pre-PR check (lint + guardrails + svelte-check)
    python scripts/qpp_dev.py fix         # Auto-fix Ruff lint issues (add --sync-api for OpenAPI)
    python scripts/qpp_dev.py sync-api    # Regenerate frontend OpenAPI TypeScript contract
    python scripts/qpp_dev.py test-fast   # Guardrails + golden parity + frontend unit tests
    python scripts/qpp_dev.py test        # Full CI parity (backend + OpenAPI + frontend build)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = REPO_ROOT / "quick_pp" / "app" / "frontend"
OPENAPI_TS_OUT = FRONTEND_DIR / "src" / "lib" / "api" / "openapi.generated.d.ts"

SECURITY_LINT_PATHS = [
    "quick_pp/core",
    "quick_pp/constants.py",
    "quick_pp/app/backend/api/v1",
    "quick_pp/app/backend/fastapi_mlflow",
    "quick_pp/app/backend/utils/json_sanitize.py",
    "quick_pp/database/parquet_store.py",
]


def _find_python() -> str:
    """Prefer the repository .venv Python when available, else current interpreter."""
    candidates = [
        REPO_ROOT / ".venv" / "bin" / "python",
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return sys.executable


def _find_ruff() -> List[str]:
    """Locate ruff via .venv, PATH, or `uvx ruff`."""
    candidates = [
        REPO_ROOT / ".venv" / "bin" / "ruff",
        REPO_ROOT / ".venv" / "Scripts" / "ruff.exe",
    ]
    for path in candidates:
        if path.is_file():
            return [str(path)]
    on_path = shutil.which("ruff")
    if on_path:
        return [on_path]
    if shutil.which("uvx"):
        return ["uvx", "ruff"]
    return [_find_python(), "-m", "ruff"]


def _find_npm() -> Optional[str]:
    node_dir = os.environ.get("QPP_NODE_DIR", "").strip()
    if node_dir:
        names = ("npm.cmd", "npm") if os.name == "nt" else ("npm",)
        for name in names:
            cand = Path(node_dir) / name
            if cand.is_file():
                return str(cand)
    if os.name == "nt":
        # Prefer npm.cmd over the extensionless POSIX shim to avoid WinError 193.
        return shutil.which("npm.cmd") or shutil.which("npm")
    return shutil.which("npm")


def _node_env_for(tool_path: Optional[str]) -> Optional[Dict[str, str]]:
    if not tool_path:
        return None
    tool_dir = str(Path(tool_path).resolve().parent)
    cur_path = os.environ.get("PATH", "")
    parts = cur_path.split(os.pathsep) if cur_path else []
    if tool_dir not in parts:
        return {"PATH": f"{tool_dir}{os.pathsep}{cur_path}" if cur_path else tool_dir}
    return None


def _find_openapi_ts_cmd(schema_json: Path, ts_out: Path) -> List[str]:
    bin_dir = FRONTEND_DIR / "node_modules" / ".bin"
    # On Windows the extensionless shim is a POSIX shell script (WinError 193); use .cmd.
    local_bins = (
        [bin_dir / "openapi-typescript.cmd", bin_dir / "openapi-typescript"]
        if os.name == "nt"
        else [bin_dir / "openapi-typescript", bin_dir / "openapi-typescript.cmd"]
    )
    for bin_path in local_bins:
        if bin_path.is_file():
            return [str(bin_path), str(schema_json), "-o", str(ts_out)]
    npx = (
        (shutil.which("npx.cmd") or shutil.which("npx"))
        if os.name == "nt"
        else shutil.which("npx")
    ) or ("npx.cmd" if os.name == "nt" else "npx")
    return [
        npx,
        "--prefix",
        str(FRONTEND_DIR),
        "openapi-typescript",
        str(schema_json),
        "-o",
        str(ts_out),
    ]


def _run(
    cmd: List[str],
    *,
    cwd: Path = REPO_ROOT,
    env_extra: Optional[Dict[str, str]] = None,
    step: str = "",
    hint: str = "",
) -> int:
    if step:
        print(f"\n==> {step}", flush=True)
    print(f"    $ {' '.join(cmd)}", flush=True)
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), env=env)
    except OSError as exc:
        print(f"\n[error] Failed to execute '{cmd[0]}': {exc}", file=sys.stderr)
        if hint:
            print(f"[hint] {hint}", file=sys.stderr)
        return 127
    if proc.returncode != 0 and hint:
        print(f"\n[hint] {hint}", file=sys.stderr)
    return proc.returncode


def _pytest_env() -> Dict[str, str]:
    return {
        "QPP_DATABASE_URL": "sqlite:///:memory:",
        "QPP_HYPOTHESIS_PROFILE": "ci",
    }


def cmd_lint(_args: argparse.Namespace) -> int:
    ruff = _find_ruff()
    rc = _run(
        [*ruff, "check", "quick_pp", "tests"],
        step="Ruff lint & import hygiene",
        hint="Auto-fix most issues with: python scripts/qpp_dev.py fix  (or `make fix`)",
    )
    if rc != 0:
        return rc
    return _run(
        [*ruff, "check", "--select", "S", *SECURITY_LINT_PATHS],
        step="Ruff security checks (core, v1 API, MLflow loader, storage)",
        hint="Resolve Bandit/security findings (S-rules) in core/v1/storage modules.",
    )


def cmd_fix(args: argparse.Namespace) -> int:
    ruff = _find_ruff()
    rc = _run(
        [*ruff, "check", "--fix", "quick_pp", "tests"],
        step="Auto-fixing Ruff lint issues",
    )
    if rc != 0:
        return rc
    if args.sync_api:
        return cmd_sync_api(args)
    return 0


def cmd_sync_api(_args: argparse.Namespace) -> int:
    py = _find_python()
    with tempfile.TemporaryDirectory(prefix="qpp_openapi_") as tmpdir:
        schema_json = Path(tmpdir) / "quick_pp_openapi.json"
        rc = _run(
            [
                py,
                str(REPO_ROOT / "scripts" / "export_openapi.py"),
                "--output",
                str(schema_json),
            ],
            env_extra={"QPP_DATABASE_URL": "sqlite:///:memory:"},
            step="Exporting FastAPI OpenAPI schema",
        )
        if rc != 0:
            return rc
        return _run(
            _find_openapi_ts_cmd(schema_json, OPENAPI_TS_OUT),
            env_extra=_node_env_for(_find_npm()),
            step="Regenerating frontend OpenAPI TypeScript contract",
            hint="Ensure frontend dependencies are installed (`cd quick_pp/app/frontend && npm ci`).",
        )


def cmd_guardrails(_args: argparse.Namespace) -> int:
    py = _find_python()
    return _run(
        [
            py,
            "-m",
            "pytest",
            "-q",
            "tests/test_repository_guardrails.py",
            "tests/test_petrophysics_provenance_guardrails.py",
            "tests/test_concurrency_and_scalability_guardrails.py",
            "tests/test_mutation_audit_middleware.py",
            "tests/test_ssot_reference.py",
        ],
        env_extra=_pytest_env(),
        step="Static architecture, provenance, scalability, SSOT & mutation audit guardrails",
    )


def cmd_frontend(args: argparse.Namespace) -> int:
    npm = _find_npm()
    if not npm:
        print(
            "\n[error] `npm` was not found on PATH; cannot run frontend checks.",
            file=sys.stderr,
        )
        print(
            "[hint] Add Node.js to PATH (in PowerShell: `$env:PATH = \"<node_dir>;$env:PATH\"`; "
            "note that running a `.cmd` script in PowerShell does not persist PATH), "
            "set `QPP_NODE_DIR=<node_dir>`, or skip frontend checks with `--backend-only`.",
            file=sys.stderr,
        )
        return 127
    node_env = _node_env_for(npm)
    if not getattr(args, "check_only", False):
        rc = _run(
            [npm, "test"],
            cwd=FRONTEND_DIR,
            env_extra=node_env,
            step="Frontend unit & golden parity tests",
        )
        if rc != 0:
            return rc
    rc = _run(
        [npm, "run", "check"],
        cwd=FRONTEND_DIR,
        env_extra=node_env,
        step="Frontend SvelteKit type, A11y & zero-warning check",
        hint="Fix all TypeScript and Svelte a11y warnings (`svelte-check --fail-on-warnings`).",
    )
    if rc != 0:
        return rc
    if getattr(args, "with_build", True):
        return _run(
            [npm, "run", "build"],
            cwd=FRONTEND_DIR,
            env_extra=node_env,
            step="Frontend production build",
        )
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    if not args.frontend_only:
        for fn in (cmd_lint, cmd_guardrails):
            rc = fn(args)
            if rc != 0:
                return rc
    if not args.backend_only:
        fe_args = argparse.Namespace(check_only=True, with_build=False)
        rc = cmd_frontend(fe_args)
        if rc != 0:
            return rc
    print("\nAll fast guardrail checks passed.")
    return 0


def cmd_test_fast(args: argparse.Namespace) -> int:
    py = _find_python()
    rc = cmd_lint(args)
    if rc != 0:
        return rc
    rc = _run(
        [
            py,
            "-m",
            "pytest",
            "-q",
            "tests/test_repository_guardrails.py",
            "tests/test_petrophysics_provenance_guardrails.py",
            "tests/test_concurrency_and_scalability_guardrails.py",
            "tests/test_mutation_audit_middleware.py",
            "tests/test_golden_vectors.py",
            "tests/test_quick_pp.py",
        ],
        env_extra=_pytest_env(),
        step="Fast backend guardrails, audit, lazy-import & golden parity tests",
    )
    if rc != 0:
        return rc
    fe_args = argparse.Namespace(check_only=False, with_build=False)
    return cmd_frontend(fe_args)


def cmd_test(args: argparse.Namespace) -> int:
    py = _find_python()
    rc = cmd_lint(args)
    if rc != 0:
        return rc
    rc = _run(
        [py, "-m", "pytest", "-q", "tests/"],
        env_extra=_pytest_env(),
        step="Full backend pytest suite (CI parity)",
    )
    if rc != 0:
        return rc
    rc = cmd_sync_api(args)
    if rc != 0:
        return rc
    fe_args = argparse.Namespace(check_only=False, with_build=True)
    return cmd_frontend(fe_args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qpp_dev.py",
        description="One-command local guardrail & verification runner for quick_pp.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser(
        "check",
        help="Fast pre-PR check: Ruff lint/security + guardrails + Svelte zero-warning check",
    )
    p_check.add_argument(
        "--backend-only", action="store_true", help="Skip frontend svelte-check"
    )
    p_check.add_argument(
        "--frontend-only", action="store_true", help="Run frontend svelte-check only"
    )
    p_check.set_defaults(func=cmd_check)

    p_fix = sub.add_parser("fix", help="Auto-fix Ruff lint issues (and optionally sync OpenAPI)")
    p_fix.add_argument(
        "--sync-api",
        action="store_true",
        help="Also regenerate frontend OpenAPI TypeScript contract",
    )
    p_fix.set_defaults(func=cmd_fix)

    p_sync = sub.add_parser(
        "sync-api",
        help="Export FastAPI OpenAPI schema and regenerate frontend openapi.generated.d.ts",
    )
    p_sync.set_defaults(func=cmd_sync_api)

    p_lint = sub.add_parser("lint", help="Run Ruff lint + Bandit/security checks")
    p_lint.set_defaults(func=cmd_lint)

    p_guard = sub.add_parser(
        "guardrails", help="Run static architecture guardrails & mutation audit tests"
    )
    p_guard.set_defaults(func=cmd_guardrails)

    p_fe = sub.add_parser("frontend", help="Run frontend npm test, npm run check, and npm run build")
    p_fe.add_argument(
        "--no-build",
        dest="with_build",
        action="store_false",
        help="Skip production Vite build",
    )
    p_fe.set_defaults(func=cmd_frontend, with_build=True)

    p_fast = sub.add_parser(
        "test-fast",
        help="Run fast backend guardrails/golden tests + frontend npm test & svelte-check",
    )
    p_fast.set_defaults(func=cmd_test_fast)

    p_full = sub.add_parser(
        "test",
        help="Run full CI parity suite (Ruff + full pytest + OpenAPI sync + frontend test/check/build)",
    )
    p_full.set_defaults(func=cmd_test)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
