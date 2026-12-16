#!/usr/bin/env python3
"""Deterministically export the FastAPI OpenAPI schema to JSON for contract locking.

Usage:
    python scripts/export_openapi.py [--output PATH]

Sets ``QPP_DATABASE_URL=sqlite:///:memory:`` before importing the FastAPI app so
CI and local developer environments can export the schema without a running
PostgreSQL instance.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ["QPP_DATABASE_URL"] = "sqlite:///:memory:"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/quick_pp_mpl")


def export_openapi(output_path: Path) -> Path:
    from quick_pp.app.backend.main import app

    schema = app.openapi()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(schema, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return output_path


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_out = (
        repo_root
        / "quick_pp"
        / "app"
        / "frontend"
        / "src"
        / "lib"
        / "api"
        / "openapi.generated.json"
    )
    parser = argparse.ArgumentParser(
        description="Export quick_pp FastAPI OpenAPI schema to JSON."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_out,
        help=f"Destination JSON path (default: {default_out})",
    )
    args = parser.parse_args()
    out = export_openapi(args.output)
    print(f"Exported OpenAPI schema to {out}")


if __name__ == "__main__":
    main()
