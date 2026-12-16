"""Metadata endpoints exposing the canonical quick_pp constants registry."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter

from quick_pp import __version__
from quick_pp.constants import get_constants_payload


def _build_constants_response() -> Dict[str, Any]:
    payload = get_constants_payload()
    payload["code_version"] = __version__
    return payload


router = APIRouter(prefix="/meta", tags=["Metadata"])
v1_router = APIRouter(prefix="/meta", tags=["Metadata"])


@router.get(
    "/constants",
    summary="Get Canonical Physical Constants, Defaults, and Citations",
    description=(
        "Returns the single authoritative physical constants registry from "
        "`quick_pp/constants.py`, including unit conversion factors, unified "
        "geothermal defaults, default cutoffs, mineral endpoints, physical "
        "bounding boxes, and literature citations."
    ),
    operation_id="get_meta_constants",
)
def get_meta_constants() -> Dict[str, Any]:
    return _build_constants_response()


@v1_router.get(
    "/constants",
    summary="Get Canonical Physical Constants, Defaults, and Citations (v1)",
    description=(
        "Canonical v1 endpoint returning the authoritative physical constants "
        "registry from `quick_pp/constants.py`."
    ),
    operation_id="get_meta_constants_v1",
)
def get_meta_constants_v1() -> Dict[str, Any]:
    return _build_constants_response()
