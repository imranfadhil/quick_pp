"""Domain v1 Router: Offloaded Report & Matplotlib Figure Rendering."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter
from fastapi.responses import Response
from pydantic import BaseModel, Field

from quick_pp.app.backend.services.report_worker import (
    _render_matplotlib_png_worker,
    async_run_in_report_pool,
)
from quick_pp.core.errors import PhysicalBoundsError

router = APIRouter(prefix="/reports", tags=["Plotter"])


class OffloadedFigureRequest(BaseModel):
    """Request payload for worker-pool offloaded Matplotlib PNG rendering."""

    title: str = Field(default="quick_pp Figure", max_length=160)
    x_values: List[float] = Field(..., min_length=2, max_length=100000)
    y_values: List[float] = Field(..., min_length=2, max_length=100000)
    dpi: int = Field(default=120, ge=72, le=300)


@router.post(
    "/render-figure",
    responses={200: {"content": {"image/png": {}}}},
)
async def render_figure_offloaded(req: OffloadedFigureRequest) -> Response:
    """Render a Matplotlib PNG inside the isolated ``spawn`` ``ProcessPoolExecutor``."""
    if len(req.x_values) != len(req.y_values):
        raise PhysicalBoundsError(
            "x_values and y_values must have identical lengths for figure rendering.",
            context={"x_len": len(req.x_values), "y_len": len(req.y_values)},
        )

    png_bytes = await async_run_in_report_pool(
        _render_matplotlib_png_worker,
        req.title,
        req.x_values,
        req.y_values,
        req.dpi,
        timeout_s=60.0,
    )
    return Response(content=png_bytes, media_type="image/png")
