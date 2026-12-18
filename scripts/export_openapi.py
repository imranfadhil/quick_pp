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


def _normalize_binary_file_schemas(node: object) -> None:
    """Normalize FastAPI UploadFile schema differences across FastAPI/Pydantic versions.

    FastAPI switched ``UploadFile`` JSON schemas between OpenAPI 3.0
    ``{"type": "string", "format": "binary"}`` and OpenAPI 3.1
    ``{"type": "string", "contentMediaType": "application/octet-stream"}``.
    Canonicalizing to the OpenAPI 3.1 form prevents spurious contract drift
    across local environments and CI.
    """
    if isinstance(node, dict):
        if node.get("type") == "string" and node.get("format") == "binary":
            node.pop("format", None)
            node.setdefault("contentMediaType", "application/octet-stream")
        for value in node.values():
            _normalize_binary_file_schemas(value)
    elif isinstance(node, list):
        for item in node:
            _normalize_binary_file_schemas(item)


def export_openapi(output_path: Path) -> Path:
    from quick_pp.app.backend.main import app

    schema = app.openapi()
    _normalize_binary_file_schemas(schema)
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
