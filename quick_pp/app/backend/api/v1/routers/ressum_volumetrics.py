"""Domain v1 Router: Reservoir Summary & Correlated Volumetric Uncertainty."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from fastapi import APIRouter
from pydantic import BaseModel, Field

from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.core.errors import PhysicalBoundsError
from quick_pp.uncertainty import mc_volumetric_uncertainty

router = APIRouter(prefix="/ressum", tags=["Reservoir Summary"])

BoundSpec = Union[float, List[float], Dict[str, Any]]


class CorrelationPair(BaseModel):
    """Pairwise Spearman rank correlation constraint for Iman-Conover LHS sampling."""

    param_a: str = Field(..., min_length=1)
    param_b: str = Field(..., min_length=1)
    spearman_rho: float = Field(..., ge=-0.999, le=0.999)


class VolumetricUncertaintyRequest(BaseModel):
    """Request payload for correlated LHS Monte Carlo STOIIP/GIIP volumetric uncertainty."""

    fluid_type: Literal["oil", "gas"] = "oil"
    area_bound: BoundSpec
    thickness_bound: BoundSpec
    porosity_bound: BoundSpec
    water_saturation_bound: BoundSpec
    volume_factor_bound: BoundSpec
    recovery_factor_bound: Optional[BoundSpec] = None
    ntg_bound: Optional[BoundSpec] = None
    contact_depth_bound: Optional[BoundSpec] = None
    top_structure_depth_ft: Optional[float] = None
    correlations: List[CorrelationPair] = Field(default_factory=list)
    n_try: int = Field(default=5000, ge=100, le=100000)
    percentiles: List[float] = Field(default_factory=lambda: [10.0, 50.0, 90.0])
    seed: Optional[int] = 42


def _normalize_bound(spec: Optional[BoundSpec]) -> Any:
    if spec is None:
        return None
    if isinstance(spec, list):
        return tuple(float(v) for v in spec)
    return spec


@router.post("/uncertainty/volumetrics")
def run_volumetric_uncertainty(req: VolumetricUncertaintyRequest) -> Dict[str, Any]:
    """Run Iman-Conover correlated LHS Monte Carlo STOIIP (MMbbl) or GIIP (Bscf)."""
    corr_map: Optional[Dict[Tuple[str, str], float]] = None
    if req.correlations:
        corr_map = {
            (pair.param_a, pair.param_b): float(pair.spearman_rho)
            for pair in req.correlations
        }

    try:
        res = mc_volumetric_uncertainty(
            area_bound=_normalize_bound(req.area_bound),
            thickness_bound=_normalize_bound(req.thickness_bound),
            porosity_bound=_normalize_bound(req.porosity_bound),
            water_saturation_bound=_normalize_bound(req.water_saturation_bound),
            volume_factor_bound=_normalize_bound(req.volume_factor_bound),
            recovery_factor_bound=_normalize_bound(req.recovery_factor_bound),
            n_try=req.n_try,
            percentile=req.percentiles,
            seed=req.seed,
            plot=False,
            fluid_type=req.fluid_type,
            ntg_bound=_normalize_bound(req.ntg_bound),
            contact_depth_bound=_normalize_bound(req.contact_depth_bound),
            top_structure_depth_ft=req.top_structure_depth_ft,
            correlations=corr_map,
        )
    except ValueError as exc:
        raise PhysicalBoundsError(
            str(exc),
            context={"fluid_type": req.fluid_type, "n_try": req.n_try},
        ) from exc

    return sanitize_json_value(
        {
            "fluid_type": res["fluid_type"],
            "unit": res["unit"],
            "n_try": req.n_try,
            "mean": res["mean"],
            "std": res["std"],
            "percentiles": res["percentiles"],
            "achieved_correlations": res["achieved_correlations"],
        }
    )
