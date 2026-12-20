"""Domain v1 Router: Offloaded Report & Matplotlib Figure Rendering."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from pydantic import BaseModel, Field

from quick_pp.app.backend.api.v1.deps import (
    AuthorizedProjectContext,
    require_project_role,
)
from quick_pp.app.backend.services.report_worker import (
    _render_matplotlib_png_worker,
    async_run_in_report_pool,
)
from quick_pp.core.errors import PhysicalBoundsError
from quick_pp.plotter.core_parity_figure import _render_core_parity_svg_worker

router = APIRouter(prefix="/reports", tags=["Plotter"])


class OffloadedFigureRequest(BaseModel):
    """Request payload for worker-pool offloaded Matplotlib PNG rendering."""

    title: str = Field(default="quick_pp Figure", max_length=160)
    x_values: List[float] = Field(..., min_length=2, max_length=100000)
    y_values: List[float] = Field(..., min_length=2, max_length=100000)
    dpi: int = Field(default=120, ge=72, le=300)


class CoreParityFigureRequest(BaseModel):
    """Request payload for 4-panel publication-grade Core Parity SVG export."""

    parity_result: Dict[str, Any] = Field(
        ...,
        description="Output payload from /multi_well_qaqc/core_parity.",
    )
    width_mm: float = Field(
        default=170.0,
        ge=80.0,
        le=260.0,
        description="Target figure width in mm (170 mm = Petroleum Geoscience double-column).",
    )
    notation_style: Literal["publication", "las"] = Field(
        default="publication",
        description="Render standard mathematical notation (phi_t, k_log) or raw LAS mnemonics.",
    )
    well_name_style: Literal["raw", "ukcs"] = Field(
        default="ukcs",
        description="Keep raw well names or format UKCS quadrant/block notation (e.g. 2-5-1 -> 2/05-1).",
    )
    color_by: Literal["diagnosis", "well", "zone", "zone-well", "well-zone"] = Field(
        default="diagnosis",
        description="Point color/shape encoding on the 1:1 parity scatter panels.",
    )
    annotate_perm_floor: bool = Field(
        default=True,
        description="Annotate 0.001 mD floor artifacts and tight-rock overprediction clusters.",
    )
    title: Optional[str] = Field(
        default=None,
        max_length=180,
        description="Optional figure suptitle.",
    )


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


@router.post(
    "/projects/{project_id}/core-parity-figure",
    responses={200: {"content": {"image/svg+xml": {}}}},
    summary="Export a publication-grade 4-panel (a)-(d) Core-to-Log Parity vector SVG figure",
)
async def export_core_parity_publication_svg(
    req: CoreParityFigureRequest,
    ctx: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Response:
    """Render a 4-panel publication-grade vector SVG for Field Core-to-Log Parity QC."""
    svg_bytes = await async_run_in_report_pool(
        _render_core_parity_svg_worker,
        req.parity_result,
        req.width_mm,
        req.notation_style,
        req.well_name_style,
        req.color_by,
        req.annotate_perm_floor,
        req.title,
        timeout_s=60.0,
    )
    filename = f"project_{ctx.project_id}_core_parity.svg"
    return Response(
        content=svg_bytes,
        media_type="image/svg+xml",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
