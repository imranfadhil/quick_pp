"""Domain v1 Router: Multi-Well Static-Dynamic kh Parity (Log vs. DST/PTA)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from quick_pp.app.backend.api.v1.deps import (
    AuthorizedProjectContext,
    require_project_role,
)
from quick_pp.app.backend.services.database import _get_merged_dataframe_sync
from quick_pp.app.backend.utils.db import get_db
from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.database import objects as db_objects
from quick_pp.dst_calibration import evaluate_multi_well_kh_parity

router = APIRouter(prefix="/qaqc", tags=["Multi-Well QA/QC"])


class MultiWellKhParityRequest(BaseModel):
    """Request payload for multi-well Static-Dynamic kh parity evaluation."""

    wells: Optional[List[str]] = Field(
        default=None,
        description="Optional subset of well names to evaluate; defaults to all project wells.",
    )
    perm_curve: str = Field(
        default="AUTO",
        description="Permeability curve to integrate ('AUTO' prefers PERM_TRANS > PERM_TRANSFORM > PERM; or explicit 'PERM_TRANS', 'PERM', 'PERM_DST').",
    )
    use_net: bool = Field(
        default=True,
        description="Integrate log kh over net-pay samples when cutoffs apply.",
    )
    use_tvd: bool = Field(
        default=True,
        description="Integrate log kh using TVD step when a TVD survey curve is available.",
    )
    phie_min: Optional[float] = Field(
        default=0.05,
        ge=0.0,
        lt=1.0,
        description="Minimum porosity cutoff [v/v] for net kh.",
    )
    vsh_max: Optional[float] = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Maximum shale volume cutoff [v/v] for net kh.",
    )
    sw_max: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional maximum water saturation cutoff [v/v] for net kh.",
    )
    apply_kr: bool = Field(
        default=False,
        description="Couple flowing-phase relative permeability kr(Sw) into log kh (effective basis).",
    )
    corey_params: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional SCAL Corey endpoint/exponent overrides for kr(Sw) coupling.",
    )
    exclude_low_confidence_from_summary: bool = Field(
        default=True,
        description="Exclude LOW-confidence tests (e.g. PSS rate screening, non-dominant commingled) from summary multipliers when HIGH/MEDIUM tests exist.",
    )
    sat_basis: Optional[str] = Field(
        default=None,
        description="Optional porosity/saturation basis override ('effective' or 'total').",
    )


@router.post(
    "/projects/{project_id}/kh-parity",
    summary="Evaluate multi-well Static-Dynamic kh parity (Log vs. DST/PTA + Core/MDT ladder)",
    operation_id="evaluate_multi_well_kh_parity_v1",
)
def evaluate_project_kh_parity(
    req: MultiWellKhParityRequest,
    ctx: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Compare DST/PTA flow capacity against log kh across all wells in a project."""
    raw_wells: List[Dict[str, Any]] = []
    project_corey: Optional[Dict[str, Any]] = None
    phi_cols = ("PHIE", "PHIT")
    sw_cols = ("SWT", "SWE", "SW")

    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=ctx.project_id)
        orm_proj = getattr(proj, "_orm_project", None)
        raw_cfg = getattr(orm_proj, "config_data", None)
        cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
        mod_params = (
            cfg.get("module_params")
            if isinstance(cfg.get("module_params"), dict)
            else {}
        )
        relperm_cfg = (
            mod_params.get("relperm")
            if isinstance(mod_params.get("relperm"), dict)
            else None
        )
        if relperm_cfg:
            project_corey = relperm_cfg

        basis_str = (
            str(
                req.sat_basis
                or cfg.get("poro_sat_basis")
                or cfg.get("sat_basis")
                or "effective"
            )
            .strip()
            .lower()
        )
        if basis_str == "total":
            phi_cols = ("PHIT", "PHIE")
            sw_cols = ("SWT", "SWE", "SW")
        else:
            phi_cols = ("PHIE", "PHIT")
            sw_cols = ("SWE", "SWT", "SW")

        well_filter = (
            {str(w).strip().lower() for w in req.wells if str(w).strip()}
            if req.wells
            else None
        )
        all_names = proj.get_well_names()

        for w_name in all_names:
            if well_filter is not None and w_name.strip().lower() not in well_filter:
                continue
            well_obj = proj.get_well(w_name)
            perfs_df = well_obj.get_perforations()
            perfs = (
                perfs_df.to_dict(orient="records")
                if perfs_df is not None and not perfs_df.empty
                else []
            )
            pressure_tests = well_obj.get_pressure_tests()
            core_data = well_obj.get_core_data()
            raw_wells.append(
                {
                    "well_name": w_name,
                    "perfs": perfs,
                    "pressure_tests": pressure_tests,
                    "core_data": core_data,
                }
            )

    well_inputs: List[Dict[str, Any]] = []
    for rw in raw_wells:
        df = _get_merged_dataframe_sync(ctx.project_id, rw["well_name"])
        well_inputs.append(
            {
                "well_name": rw["well_name"],
                "df": df,
                "perfs": rw["perfs"],
                "pressure_tests": rw["pressure_tests"],
                "core_data": rw["core_data"],
                "core_basis": None,
            }
        )

    result = evaluate_multi_well_kh_parity(
        well_inputs,
        use_net=req.use_net,
        use_tvd=req.use_tvd,
        phie_min=req.phie_min,
        vsh_max=req.vsh_max,
        sw_max=req.sw_max,
        apply_kr=req.apply_kr,
        corey_params=req.corey_params
        if req.corey_params is not None
        else project_corey,
        perm_curve=req.perm_curve,
        phi_cols=phi_cols,
        sw_cols=sw_cols,
        exclude_low_confidence_from_summary=req.exclude_low_confidence_from_summary,
    )
    return sanitize_json_value(result)
