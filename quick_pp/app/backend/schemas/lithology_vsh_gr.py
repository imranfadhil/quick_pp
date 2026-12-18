"""
Schemas for Vshale from GR log input.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class GRData(BaseModel):
    gr: float = Field(..., description="Gamma Ray value (API units)")
    depth: Optional[float] = Field(None, description="Measured Depth (optional)")
    tvd: Optional[float] = Field(None, description="True Vertical Depth (optional)")
    rhob: Optional[float] = Field(
        None, description="Bulk density (g/cc), optional for density_ratio transform"
    )


class GRBaselineInterval(BaseModel):
    top_depth: float = Field(..., description="Top MD of baseline interval")
    bottom_depth: float = Field(..., description="Bottom MD of baseline interval")
    gr_clean_top: float = Field(..., description="Clean GR at interval top (API)")
    gr_clean_bottom: Optional[float] = Field(
        None, description="Clean GR at interval bottom (API)"
    )
    gr_shale_top: float = Field(..., description="Shale GR at interval top (API)")
    gr_shale_bottom: Optional[float] = Field(
        None, description="Shale GR at interval bottom (API)"
    )
    transform: Optional[str] = Field(
        None, description="Optional per-interval transform override"
    )


class LithologyVshGRInput(BaseModel):
    gr_clean: Optional[float] = Field(None, description="Clean sand GR endpoint (API)")
    gr_shale: Optional[float] = Field(None, description="Shale GR endpoint (API)")
    gr_clean_bottom: Optional[float] = Field(
        None, description="Clean sand GR endpoint at bottom (API) for top_bottom mode"
    )
    gr_shale_bottom: Optional[float] = Field(
        None, description="Shale GR endpoint at bottom (API) for top_bottom mode"
    )
    baseline_mode: Literal["constant", "top_bottom", "intervals"] = Field(
        "constant",
        description="Endpoint mode: 'constant', 'top_bottom', or 'intervals'",
    )
    intervals: List[GRBaselineInterval] = Field(
        default_factory=list,
        description="Optional piecewise depth baseline intervals",
    )
    depth_basis: Literal["md", "tvd"] = Field(
        "md", description="Coordinate basis for sloped baselines: 'md' or 'tvd'"
    )
    transform: str = Field(
        "linear",
        description=(
            "Vsh transform: 'linear', 'larionov_tertiary', 'larionov_older', "
            "'clavier', 'steiber', or 'density_ratio'"
        ),
    )
    rho_shale: float = Field(
        2.65, gt=1.0, le=3.5, description="Shale bulk density (g/cc) for density_ratio"
    )
    data: List[GRData] = Field(
        [
            GRData(gr=121.54),
            GRData(gr=120.133),
            GRData(gr=117.059),
            GRData(gr=124.022),
            GRData(gr=125.076),
            GRData(gr=86.06),
            GRData(gr=130.02),
            GRData(gr=131.419),
            GRData(gr=103.284),
            GRData(gr=102.317),
        ],
        description="List of gamma ray values (API units)",
    )
