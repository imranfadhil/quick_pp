"""Formation Pressure Test (FPT) fluid gradient & contact analysis API.

Multi-well, standalone module (not part of the sequential workflow):
  * GET   /fpt/points          -> pressure points across wells with resolved TVDSS & zone
  * POST  /fpt/analyze         -> gradient regression, densities, contacts (P10/P50/P90), excess pressure
  * PATCH /fpt/points          -> persist per-point fluid phase / test quality / zone / TVDSS override
  * POST  /fpt/apply-contacts  -> write estimated contacts (TVDSS -> MD) into each well's fluid contacts

Storage units are psi (pressure) and metres (MD / TVDSS); analysis results are returned in the
requested display units (psi | bar | kPa, m | ft).
"""

from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from quick_pp import logger
from quick_pp.app.backend.services.database import (
    _get_merged_dataframe_sync,
    _sanitize_for_json,
    invalidate_well_cache,
    resolve_db_well_name,
)
from quick_pp.app.backend.services.fluid_systems import (
    expected_phase_densities,
    load_fluid_system_map,
)
from quick_pp.app.backend.services.workspace import _resolve_well_tvd_array
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import objects as db_objects
from quick_pp.fluid_type import (
    FLUID_PHASES,
    FormationPressureAnalyzer,
    density_to_gradient,
    gradient_to_density,
)
from quick_pp.fpt_remarks import AUTO_QC_SOURCES

router = APIRouter(
    prefix="/workspace/projects/{project_id}/fpt",
    tags=["Formation Pressure & Contacts"],
)

# Storage (psi, m) -> display unit factors
PSI_TO: Dict[str, float] = {"psi": 1.0, "bar": 0.0689475729, "kPa": 6.89475729}
M_TO: Dict[str, float] = {"m": 1.0, "ft": 1.0 / 0.3048}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ManualGradientOverride(BaseModel):
    """Manual or regional fluid gradient / density override specification."""

    gradient: Optional[float] = Field(
        None, description="Fixed gradient in display units (pressure_unit / depth_unit)"
    )
    density_gcc: Optional[float] = Field(
        None, description="Alternative to `gradient`: fixed in-situ density (g/cc)"
    )
    anchor_tvdss: Optional[float] = Field(
        None,
        description="Anchor TVDSS (display depth unit) for a manual / regional line",
    )
    anchor_pressure: Optional[float] = Field(
        None,
        description="Anchor pressure (display pressure unit) for a manual / regional line",
    )
    std_err_gradient: Optional[float] = Field(0.0, ge=0.0)


class PointOverride(BaseModel):
    """Per-point transient override for fluid phase or test quality during analysis."""

    fluid_type: Optional[str] = None
    test_quality: Optional[str] = None


class AutoClassifyOptions(BaseModel):
    """Configuration options for automatic mobility/supercharge quality flagging and phase clustering."""

    min_mobility: Optional[float] = Field(
        None, description="Flag TIGHT below this mobility (mD/cP)"
    )
    ransac_residual_threshold: Optional[float] = Field(
        None,
        description="Supercharge threshold (display pressure unit); 0 = automatic (2.5 x MAD)",
    )
    assign_unassigned: bool = True
    allowed_fluids: Optional[List[Literal["GAS", "OIL", "WATER"]]] = None


FptGroupMode = Literal[
    "tops",
    "block_system",
    "pressure_system",
    "fault_block",
    "zone",
    "custom",
    "none",
]


class FptZoneGroupSpec(BaseModel):
    """Named pressure system / compartment grouping one or more geological zones."""

    name: str = Field(
        ...,
        min_length=1,
        description="Display name of the pressure system / zone group",
    )
    zones: List[str] = Field(
        default_factory=list, description="Member geological zone names"
    )
    well_name: Optional[str] = Field(
        None,
        description="Optional well restriction so per-well groups stay scoped to their well in compare mode",
    )
    fault_block: Optional[str] = Field(
        None,
        description="Optional fault block / compartment scope so same-named zones in different fault blocks stay separate",
    )
    pressure_system: Optional[str] = Field(
        None,
        description="Optional pressure system tag associated with this group",
    )
    allowed_fluids: Optional[List[Literal["GAS", "OIL", "WATER"]]] = Field(
        None,
        description="Optional per-group fluid system override (defaults to request allowed_fluids)",
    )


class MissingDatumError(ValueError):
    """Raised when multi-well FPT contact regression includes wells lacking explicit KB/DFE datum or TVDSS."""

    def __init__(self, missing_wells: List[str]) -> None:
        self.missing_wells = sorted({str(w) for w in missing_wells if str(w).strip()})
        wells_str = ", ".join(self.missing_wells)
        super().__init__(
            f"Multi-well FPT contact regression blocked: missing explicit KB/DFE datum "
            f"elevation or TVDSS curve for well(s): {wells_str}. "
            f"Set KB/DF elevation in Well Header or provide TVDSS before regressing contacts."
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_code": "MISSING_DATUM_ELEVATION",
            "missing_wells": self.missing_wells,
            "message": str(self),
        }


def validate_fpt_datum_integrity(
    points: List[Dict[str, Any]],
    *,
    require_datum: bool = True,
) -> List[str]:
    """Verify all wells participating in multi-well FPT regression have an explicit TVDSS datum.

    Returns a list of warnings (populated only when ``require_datum=False`` or single-well).
    Raises :class:`MissingDatumError` when multiple wells participate and any well lacks
    an explicit KB/DFE datum elevation, ``TVDSS`` curve, or station ``tvdss`` override.
    """
    participating_wells = sorted(
        {str(p.get("well_name") or "").strip() for p in points if p.get("well_name")}
    )
    missing_wells = sorted(
        {
            str(p.get("well_name") or "").strip()
            for p in points
            if p.get("well_name") and p.get("datum_source") == "missing"
        }
    )
    if not missing_wells:
        return []
    if require_datum and len(participating_wells) > 1:
        raise MissingDatumError(missing_wells)
    return [
        f"Datum elevation (KB/DFE) or TVDSS curve missing for well(s): {', '.join(missing_wells)}; "
        "TVDSS defaults to TVD with KB = 0. Set KB/DF elevation in Well Header for subsea accuracy."
    ]


class FPTAnalysisRequest(BaseModel):
    """Request payload for formation pressure gradient regression and contact estimation."""

    well_names: Optional[List[str]] = None
    zones: Optional[List[str]] = None
    fault_blocks: Optional[List[str]] = Field(
        None,
        description="Optional fault block / compartment filter (matches point fault_block derived from formation tops)",
    )
    pressure_systems: Optional[List[str]] = Field(
        None,
        description="Optional pressure system filter (matches point pressure_system derived from formation tops)",
    )
    active_zone: Optional[str] = None
    group_by_zone: bool = True
    group_mode: Optional[FptGroupMode] = Field(
        None,
        description=(
            "Compartment grouping strategy: 'tops' / 'block_system' (live Block x Pressure System from formation tops, "
            "falling back to raw zone for untagged points), 'pressure_system', 'fault_block', 'zone', 'custom' "
            "(uses zone_groups), or 'none' (pool all). When omitted, inferred from group_by_zone and zone_groups."
        ),
    )
    group_by_well: bool = Field(
        False,
        description="Keep each well's pressure systems / zones separate when comparing multiple wells",
    )
    zone_groups: Optional[List[FptZoneGroupSpec]] = Field(
        None,
        description="Optional custom pressure groups combining multiple geological zones into shared compartments",
    )
    pressure_unit: Literal["psi", "bar", "kPa"] = "psi"
    depth_unit: Literal["m", "ft"] = "m"
    regression_method: Literal["ols", "huber", "ransac"] = "ols"
    manual_overrides: Optional[Dict[str, ManualGradientOverride]] = None
    overrides_by_zone: Optional[Dict[str, Dict[str, ManualGradientOverride]]] = None
    point_overrides: Optional[Dict[str, PointOverride]] = None
    allowed_fluids: Optional[List[Literal["GAS", "OIL", "WATER"]]] = None
    allowed_fluids_by_zone: Optional[
        Dict[str, List[Literal["GAS", "OIL", "WATER"]]]
    ] = Field(
        None,
        description="Optional per-zone / per-group fluid system overrides",
    )
    auto_classify: Optional[AutoClassifyOptions] = None
    n_simulations: int = Field(2000, ge=0, le=20000)
    gauge_uncertainty: float = Field(
        0.0,
        ge=0.0,
        description="Pressure gauge repeatability / precision floor in display pressure units (propagated into covariance so low-n fits get realistic P10–P90 spread)",
    )
    depth_uncertainty: float = Field(
        0.0,
        ge=0.0,
        description="TVDSS / survey depth uncertainty floor in display depth units",
    )
    include_log_reconciliation: bool = Field(
        True,
        description="Cross-check estimated FWL against well-log fluid limits (ODT / GDT / WUT) to flag capillary entry-pressure effects or compartment breaks",
    )
    ref_water_gradient: Optional[float] = None
    datum_tvdss: Optional[float] = None
    datum_pressure: Optional[float] = None
    excess_reference_mode: Literal["shared", "per_group"] = Field(
        "shared",
        description="Use a single shared baseline across all compartments ('shared') or each compartment's own water line ('per_group')",
    )
    shared_regional_water: bool = Field(
        False,
        description="Pool valid WATER points across all compartments into one regional aquifer line while fitting hydrocarbon phases independently per compartment",
    )
    shared_regional_water_by_well: Optional[Dict[str, bool]] = Field(
        None,
        description="Optional per-well shared regional water flags when comparing multiple wells",
    )
    require_datum: bool = Field(
        True,
        description=(
            "Block multi-well FPT contact regression (HTTP 422) when any participating well "
            "lacks an explicit KB/DFE datum elevation, TVDSS curve, or station TVDSS override."
        ),
    )


class FPTPointUpdate(BaseModel):
    """Single formation pressure test point interpretation update."""

    test_id: int
    well_name: str
    fluid_type: Optional[str] = None
    test_quality: Optional[str] = None
    zone: Optional[str] = None
    tvdss: Optional[float] = None
    fields: Optional[List[str]] = Field(
        None,
        description="Fields to update; defaults to every non-null field supplied",
    )


class FPTPointsPatchRequest(BaseModel):
    """Batch request payload for persisting formation pressure test interpretations."""

    updates: List[FPTPointUpdate] = Field(default_factory=list)


class FPTApplyContactsRequest(BaseModel):
    """Request payload for writing estimated TVDSS pressure contacts to well fluid contact tables."""

    contacts: Dict[str, float] = Field(
        ...,
        description="Contact TVDSS in metres keyed by type (GOC, FWL; legacy OWC/GWC keys also accepted)",
    )
    well_names: Optional[List[str]] = None
    owc_name: Literal["FWL", "OWC", "GWC"] = Field(
        "FWL",
        description="Target contact_type when persisting the water-gradient intersection (defaults to FWL because FPT measures Pc = 0, not necessarily log OWC/GWC)",
    )
    zones: Optional[List[str]] = Field(
        None,
        description="Optional geological zones to tag written contacts with (e.g. member zones of a pressure group)",
    )
    group_name: Optional[str] = Field(
        None,
        description="Optional pressure system / group label recorded in contact remarks",
    )
    fault_block: Optional[str] = Field(
        None,
        description="Optional fault block / compartment tag stored on written fluid contacts",
    )


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
def _top_for_md(md: float, tops: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    matched: Optional[Dict[str, Any]] = None
    for t in tops:
        if t["depth"] <= md + 1e-6:
            matched = t
        else:
            break
    return matched


def _zone_for_md(md: float, tops: List[Dict[str, Any]]) -> str:
    matched = _top_for_md(md, tops)
    return matched["name"] if matched else ""


def _resolve_fpt_point_top_attrs(
    md: float,
    resolved_zone: str,
    tops: List[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve optional fault_block and pressure_system for an FPT point from formation tops."""
    if not tops:
        return None, None
    try:
        top_depths = [float(t["depth"]) for t in tops if t.get("depth") is not None]
        target_md = float(md)
        if top_depths:
            med_t = float(np.median(top_depths))
            if med_t > 0:
                ratio = target_md / med_t
                if 2.8 < ratio < 3.6:  # md in ft, tops in m
                    target_md *= 0.3048
                elif 0.27 < ratio < 0.35:  # md in m, tops in ft
                    target_md /= 0.3048
        matched = _top_for_md(target_md, tops)
        if matched is not None:
            return matched.get("fault_block"), matched.get("pressure_system")
        if resolved_zone:
            z_up = resolved_zone.strip().upper()
            for t in tops:
                if str(t.get("name") or "").strip().upper() == z_up:
                    return t.get("fault_block"), t.get("pressure_system")
    except Exception:
        pass
    return None, None


def _resolve_fpt_point_zone(
    md: float,
    stored_zone: Optional[str],
    well_df: Optional[pd.DataFrame],
    tops: List[Dict[str, Any]],
) -> Tuple[str, str]:
    """Resolve geological zone for a formation pressure test point with fallback and unit alignment.

    Priority:
    1. Explicit stored zone on the pressure test record (if non-empty).
    2. Continuous ZONES curve in well_df at the nearest depth sample (with unit scale check).
    3. Formation tops intervals (with unit scale check).
    """
    if stored_zone and str(stored_zone).strip():
        z_str = str(stored_zone).strip()
        if z_str.lower() not in ("nan", "none", "unknown", "unzoned"):
            return z_str, "stored"

    # 1. Try well_df continuous ZONES curve
    if (
        well_df is not None
        and not well_df.empty
        and "DEPTH" in well_df.columns
        and "ZONES" in well_df.columns
    ):
        try:
            w_depths = pd.to_numeric(well_df["DEPTH"], errors="coerce")
            valid_d = w_depths.dropna()
            if not valid_d.empty:
                med_w = float(valid_d.median())
                target_md = float(md)
                if med_w > 0:
                    ratio = target_md / med_w
                    if 2.8 < ratio < 3.6:  # md in ft, well_df in m
                        target_md *= 0.3048
                    elif 0.27 < ratio < 0.35:  # md in m, well_df in ft
                        target_md /= 0.3048

                diff = (w_depths - target_md).abs()
                idx_near = diff.idxmin()
                if pd.notna(idx_near):
                    span = abs(float(valid_d.iloc[-1] - valid_d.iloc[0]))
                    tol = max(5.0, span * 0.05) if span > 0 else 5.0
                    if float(diff.loc[idx_near]) <= tol:
                        z_val = well_df.loc[idx_near, "ZONES"]
                        if pd.notna(z_val):
                            z_str = str(z_val).strip()
                            if z_str and z_str.lower() not in (
                                "nan",
                                "none",
                                "unknown",
                                "unzoned",
                            ):
                                return z_str, "well_logs"
        except Exception:
            pass

    # 2. Fallback to tops with unit scale alignment
    if tops:
        try:
            top_depths = [float(t["depth"]) for t in tops if t.get("depth") is not None]
            target_md = float(md)
            if top_depths:
                med_t = float(np.median(top_depths))
                if med_t > 0:
                    ratio = target_md / med_t
                    if 2.8 < ratio < 3.6:  # md in ft, tops in m
                        target_md *= 0.3048
                    elif 0.27 < ratio < 0.35:  # md in m, tops in ft
                        target_md /= 0.3048
            resolved = _zone_for_md(target_md, tops)
            if resolved:
                return resolved, "tops"
        except Exception:
            pass

    return "", "missing"


def _collect_fpt_points(
    project_id: int, well_names: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """Gather pressure tests across wells with TVDSS resolved from override, TVD/TVDSS curve or survey."""
    allowed = {str(w).strip() for w in (well_names or []) if str(w).strip()}
    points: List[Dict[str, Any]] = []
    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=project_id)
        names = proj.get_well_names()
        if allowed:
            names = [w for w in names if w in allowed]
        for wn in names:
            try:
                well = proj.get_well(resolve_db_well_name(project_id, wn))
                ptdf = well.get_pressure_tests()
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(f"FPT: failed loading pressure tests for '{wn}': {exc}")
                continue
            if ptdf is None or ptdf.empty:
                continue
            try:
                surveys_df = well.get_well_surveys()
            except Exception:
                surveys_df = None
            try:
                tops_df = well.get_formation_tops()
                tops = sorted(
                    [
                        {
                            "name": str(r["name"]).strip(),
                            "depth": float(r["depth"]),
                            "fault_block": (
                                str(r["fault_block"]).strip()
                                if pd.notna(r.get("fault_block"))
                                and str(r.get("fault_block") or "").strip()
                                else None
                            ),
                            "pressure_system": (
                                str(r["pressure_system"]).strip()
                                if pd.notna(r.get("pressure_system"))
                                and str(r.get("pressure_system") or "").strip()
                                else None
                            ),
                        }
                        for _, r in tops_df.iterrows()
                        if pd.notna(r.get("depth")) and str(r.get("name") or "").strip()
                    ],
                    key=lambda t: t["depth"],
                )
            except Exception:
                tops = []

            w_uom = (
                getattr(well, "depth_uom", None)
                or getattr(getattr(well, "_orm_well", None), "depth_uom", None)
                or "m"
            )
            is_well_ft = isinstance(w_uom, str) and w_uom.strip().lower() in (
                "ft",
                "feet",
            )
            raw_df_elev: Optional[float] = None
            try:
                from quick_pp.las_handler import extract_well_df_elevation

                raw_df_elev = extract_well_df_elevation(
                    getattr(well, "header_data", None),
                    getattr(getattr(well, "_orm_well", None), "config_data", None),
                    target_depth_uom=w_uom,
                )
            except Exception:
                raw_df_elev = None
            w_df_elev = float(raw_df_elev) if raw_df_elev is not None else 0.0

            md_arr = pd.to_numeric(ptdf["depth"], errors="coerce").to_numpy(dtype=float)
            try:
                well_df = _get_merged_dataframe_sync(project_id, wn)
            except Exception:
                well_df = None
            has_tvdss_curve = bool(
                well_df is not None
                and not well_df.empty
                and "TVDSS" in well_df.columns
                and pd.to_numeric(well_df["TVDSS"], errors="coerce").notna().any()
            )
            try:
                tvd_arr = _resolve_well_tvd_array(
                    md_arr, well_df, surveys_df, df_elev=w_df_elev
                )
            except Exception:
                tvd_arr = np.full(len(md_arr), np.nan)

            datum_elev_m = (
                (float(raw_df_elev) * 0.3048 if is_well_ft else float(raw_df_elev))
                if raw_df_elev is not None
                else None
            )

            for i, row in enumerate(ptdf.to_dict(orient="records")):
                override = row.get("tvdss")
                if override is not None and np.isfinite(float(override)):
                    tvdss, src = float(override), "override"
                    datum_source = "station_override"
                elif i < len(tvd_arr) and np.isfinite(tvd_arr[i]):
                    tvdss, src = float(tvd_arr[i]), "computed"
                    if has_tvdss_curve:
                        datum_source = "tvdss_curve"
                    elif raw_df_elev is not None:
                        datum_source = "header_kb_df"
                    else:
                        datum_source = "missing"
                else:
                    tvdss, src = None, "missing"
                    datum_source = "missing"
                md = float(row["depth"])

                # Storage contract: psi & metres. Normalize MD and TVDSS deterministically via declared UoM.
                if is_well_ft:
                    md *= 0.3048
                    if tvdss is not None:
                        tvdss *= 0.3048

                # Guard mixed-unit station overrides where TVDSS was stored in feet vs MD in metres
                if tvdss is not None and md > 0 and not is_well_ft:
                    ratio = tvdss / md
                    if 2.5 < ratio < 3.8:  # TVDSS in ft, MD in m
                        tvdss *= 0.3048

                z_name, z_src = _resolve_fpt_point_zone(
                    md, row.get("zone"), well_df, tops
                )
                pt_fb, pt_ps = _resolve_fpt_point_top_attrs(md, z_name, tops)
                points.append(
                    {
                        "id": int(row["test_id"]),
                        "well_name": wn,
                        "md": md,
                        "tvdss": tvdss,
                        "tvdss_source": src,
                        "datum_elevation_m": datum_elev_m,
                        "datum_source": datum_source,
                        "has_explicit_datum": datum_source != "missing",
                        "pressure": float(row["pressure"]),
                        "mobility": row.get("mobility"),
                        "permeability": row.get("permeability"),
                        "temperature": row.get("temperature"),
                        "fluid_type": row.get("fluid_type") or "UNASSIGNED",
                        "test_quality": row.get("test_quality") or "VALID",
                        "zone": z_name,
                        "zone_source": z_src,
                        "fault_block": pt_fb,
                        "pressure_system": pt_ps,
                        "remarks": row.get("remarks") or "",
                        "qc_source": row.get("qc_source") or "",
                        "qc_reason": row.get("qc_reason") or "",
                        # Auto-applied (remark / pressure rule) and not yet reviewed by a user
                        "qc_review": str(row.get("qc_source") or "").lower()
                        in AUTO_QC_SOURCES,
                    }
                )
    return points


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
FLUID_QC_TOLERANCE_GCC = {"WATER": 0.03, "OIL": 0.08, "GAS": 0.08}


def _fluid_system_gradient_qc(
    project_id: int,
    pts: List[Dict[str, Any]],
    by_zone_res: Optional[Dict[str, Any]],
    top_gradients: Optional[Dict[str, Any]],
    pressure_unit: str,
    depth_unit: str,
) -> List[Dict[str, Any]]:
    """Compare fitted gradients with densities expected from project Fluids, per pressure system.

    Expected densities are evaluated at the mean TVDSS and pressure of the system's valid
    points. A fitted gradient is compared only when its group's points belong to a single
    pressure system. QC only: nothing here changes the fit.
    """
    try:
        systems = load_fluid_system_map(project_id)
    except Exception:
        return []
    if not systems:
        return []

    pts_by_sys: Dict[str, List[Dict[str, Any]]] = {}
    for p in pts:
        ps = str(p.get("pressure_system") or "").strip()
        if ps and ps.lower() in systems and p.get("tvdss") is not None:
            pts_by_sys.setdefault(ps.lower(), []).append(p)

    # Fitted gradients per group, keyed by the single pressure system the group covers
    fitted_by_sys: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    group_sys: Dict[str, set] = {}
    for p in pts:
        g = p.get("zone_group")
        ps = str(p.get("pressure_system") or "").strip().lower()
        if g:
            group_sys.setdefault(str(g), set()).add(ps)
    for g, sys_set in group_sys.items():
        if len(sys_set) != 1:
            continue
        only = next(iter(sys_set))
        if not only or only not in systems:
            continue
        grads = None
        if by_zone_res and g in by_zone_res:
            grads = by_zone_res[g].get("gradients")
        elif g == "ALL":
            grads = top_gradients
        if grads:
            fitted_by_sys.setdefault(only, (g, grads))

    out: List[Dict[str, Any]] = []
    for key, sys_pts in pts_by_sys.items():
        valid = [
            p
            for p in sys_pts
            if str(p.get("test_quality") or "VALID").upper() == "VALID"
        ] or sys_pts
        tvd_mean = float(np.mean([float(p["tvdss"]) for p in valid]))
        p_mean = float(np.mean([float(p["pressure"]) for p in valid]))
        exp = expected_phase_densities(systems[key], tvd_mean, p_mean)
        row: Dict[str, Any] = {
            "pressure_system": systems[key]["name"],
            "n_points": len(valid),
            "tvdss_mean_m": round(tvd_mean, 2),
            "temperature_c": exp["temperature_c"],
            "pressure_mpa": exp["pressure_mpa"],
            "expected": {},
            "phases": {},
            "group": None,
        }
        for fl in ("WATER", "OIL", "GAS"):
            rho = exp.get(fl)
            if rho is None:
                continue
            row["expected"][fl] = {
                "density_gcc": rho,
                "gradient": round(
                    density_to_gradient(rho, pressure_unit, depth_unit), 5
                ),
            }
        fitted = fitted_by_sys.get(key)
        if fitted is not None:
            row["group"] = fitted[0]
            for fl, e in row["expected"].items():
                g = (fitted[1] or {}).get(fl) or {}
                rho_fit = g.get("density_gcc")
                if rho_fit is None or not np.isfinite(rho_fit):
                    continue
                delta = float(rho_fit) - float(e["density_gcc"])
                row["phases"][fl] = {
                    "fitted_density_gcc": round(float(rho_fit), 4),
                    "expected_density_gcc": e["density_gcc"],
                    "delta_gcc": round(delta, 4),
                    "flag": bool(abs(delta) > FLUID_QC_TOLERANCE_GCC[fl]),
                }
        out.append(row)
    out.sort(key=lambda r: str(r["pressure_system"]).lower())
    return out


@router.get(
    "/points", summary="List formation pressure points across wells with resolved TVDSS"
)
def fpt_list_points(
    project_id: int,
    well_names: Optional[str] = Query(None, description="Comma-separated well names"),
) -> Dict[str, Any]:
    """List formation pressure points across wells in a project with resolved TVDSS and zone."""
    try:
        if isinstance(well_names, str):
            wn_list = [w.strip() for w in well_names.split(",") if w.strip()]
        elif isinstance(well_names, (list, tuple, set)):
            wn_list = [str(w).strip() for w in well_names if str(w).strip()]
        else:
            wn_list = None
        pts = _collect_fpt_points(project_id, wn_list)
        return _sanitize_for_json(
            {
                "points": pts,
                "n_points": len(pts),
                "n_missing_tvdss": sum(1 for p in pts if p["tvdss"] is None),
                "wells": sorted({p["well_name"] for p in pts}),
                "zones": sorted({p["zone"] for p in pts if p["zone"]}),
                "fault_blocks": sorted(
                    {p["fault_block"] for p in pts if p.get("fault_block")}
                ),
                "pressure_systems": sorted(
                    {p["pressure_system"] for p in pts if p.get("pressure_system")}
                ),
                "units": {"pressure": "psi", "depth": "m"},
            }
        )
    except MissingDatumError as e:
        raise HTTPException(status_code=422, detail=e.to_dict()) from e
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to list FPT points: {e}"
        ) from e


def _find_zone_override(
    overrides_by_zone: Optional[Dict[str, Any]], z_name: str
) -> Optional[Any]:
    """Resolve zone manual overrides case-insensitively with alias support."""
    if not overrides_by_zone or not z_name:
        return None
    if z_name in overrides_by_zone:
        return overrides_by_zone[z_name]
    z_clean = z_name.strip().upper()
    for k, v in overrides_by_zone.items():
        if k and k.strip().upper() == z_clean:
            return v
    if " · " not in z_clean:
        for k, v in overrides_by_zone.items():
            if k:
                k_clean = k.strip().upper()
                if " · " in k_clean:
                    continue
                if k_clean in z_clean or z_clean in k_clean:
                    return v
    return None


def _resolve_effective_group_mode(req: FPTAnalysisRequest) -> str:
    """Resolve effective FPT grouping mode from explicit group_mode or legacy flags."""
    if req.group_mode is not None:
        return str(req.group_mode)
    if not req.group_by_zone:
        return "none"
    if req.zone_groups:
        return "custom"
    return "tops"


def format_tops_compartment_key(
    raw_zone: Optional[str],
    fault_block: Optional[str],
    pressure_system: Optional[str],
    mode: str = "tops",
) -> Tuple[str, str]:
    """Derive a live compartment name and source ('tops' | 'zone') from formation top tags.

    Untagged points fall back to their raw geological zone so each untagged sand
    keeps its own gradient instead of lumping unrelated sands together.
    """
    rz = str(raw_zone or "").strip() or "Unzoned"
    fb = str(fault_block or "").strip() or None
    ps = str(pressure_system or "").strip() or None

    if mode in ("tops", "block_system"):
        if fb and ps:
            return f"{fb} · {ps}", "tops"
        if fb:
            return fb, "tops"
        if ps:
            return ps, "tops"
        return rz, "zone"
    if mode == "pressure_system":
        return (ps, "tops") if ps else (rz, "zone")
    if mode == "fault_block":
        return (fb, "tops") if fb else (rz, "zone")
    return rz, "zone"


def build_zone_group_lookup(
    zone_groups: Optional[List[Any]],
) -> Dict[str, Any]:
    """Build block-, system-, and well-aware lookup tables for custom FPT zone groups.

    Accepts either `FptZoneGroupSpec` instances or raw dicts (e.g. from saved project
    `module_params.fpt.zoneGroups`).
    """
    well_block_zone_to_group: Dict[Tuple[str, str, str], str] = {}
    well_zone_to_group: Dict[Tuple[str, str], str] = {}
    block_system_zone_to_group: Dict[Tuple[str, str, str], str] = {}
    block_zone_to_group: Dict[Tuple[str, str], str] = {}
    system_zone_to_group: Dict[Tuple[str, str], str] = {}
    zone_to_group: Dict[str, str] = {}
    group_order: List[str] = []
    group_declared_zones: Dict[str, List[str]] = {}
    group_allowed_fluids: Dict[str, List[str]] = {}
    group_fault_block: Dict[str, str] = {}
    group_pressure_system: Dict[str, str] = {}
    group_well_name: Dict[str, str] = {}

    for spec in zone_groups or []:
        if isinstance(spec, dict):
            raw_name = spec.get("name")
            raw_zones = spec.get("zones") or []
            raw_well = spec.get("well_name") or spec.get("wellName")
            raw_fb = spec.get("fault_block") or spec.get("faultBlock")
            raw_ps = spec.get("pressure_system") or spec.get("pressureSystem")
            raw_fluids = spec.get("allowed_fluids") or spec.get("allowedFluids")
        else:
            raw_name = getattr(spec, "name", None)
            raw_zones = getattr(spec, "zones", None) or []
            raw_well = getattr(spec, "well_name", None)
            raw_fb = getattr(spec, "fault_block", None)
            raw_ps = getattr(spec, "pressure_system", None)
            raw_fluids = getattr(spec, "allowed_fluids", None)

        g_name = str(raw_name or "").strip()
        if not g_name:
            continue
        clean_zones = [str(z).strip() for z in raw_zones if str(z).strip()]
        if not clean_zones:
            continue

        w_raw = str(raw_well or "").strip() or None
        fb_raw = str(raw_fb or "").strip() or None
        ps_raw = str(raw_ps or "").strip() or None
        w_scope = w_raw.upper() if w_raw else None
        fb_scope = fb_raw.upper() if fb_raw else None
        ps_scope = ps_raw.upper() if ps_raw else None

        if g_name not in group_order:
            group_order.append(g_name)
        declared = group_declared_zones.setdefault(g_name, [])
        if fb_raw:
            group_fault_block[g_name] = fb_raw
        if ps_raw:
            group_pressure_system[g_name] = ps_raw
        if w_raw:
            group_well_name[g_name] = w_raw

        for z in clean_zones:
            z_up = z.upper()
            registered = False
            if w_scope:
                if (
                    fb_scope
                    and (w_scope, fb_scope, z_up) not in well_block_zone_to_group
                ):
                    well_block_zone_to_group[(w_scope, fb_scope, z_up)] = g_name
                    registered = True
                if (w_scope, z_up) not in well_zone_to_group:
                    well_zone_to_group[(w_scope, z_up)] = g_name
                    registered = True
            elif fb_scope and ps_scope:
                if (fb_scope, ps_scope, z_up) not in block_system_zone_to_group:
                    block_system_zone_to_group[(fb_scope, ps_scope, z_up)] = g_name
                    registered = True
                if (fb_scope, z_up) not in block_zone_to_group:
                    block_zone_to_group[(fb_scope, z_up)] = g_name
            elif fb_scope:
                if (fb_scope, z_up) not in block_zone_to_group:
                    block_zone_to_group[(fb_scope, z_up)] = g_name
                    registered = True
            elif ps_scope:
                if (ps_scope, z_up) not in system_zone_to_group:
                    system_zone_to_group[(ps_scope, z_up)] = g_name
                    registered = True
                if z_up not in zone_to_group:
                    zone_to_group[z_up] = g_name
            else:
                if z_up not in zone_to_group:
                    zone_to_group[z_up] = g_name
                    registered = True

            if registered and z not in declared:
                declared.append(z)

        if raw_fluids:
            group_allowed_fluids[g_name] = list(raw_fluids)

    return {
        "well_block_zone_to_group": well_block_zone_to_group,
        "well_zone_to_group": well_zone_to_group,
        "block_system_zone_to_group": block_system_zone_to_group,
        "block_zone_to_group": block_zone_to_group,
        "system_zone_to_group": system_zone_to_group,
        "zone_to_group": zone_to_group,
        "group_order": group_order,
        "group_declared_zones": group_declared_zones,
        "group_allowed_fluids": group_allowed_fluids,
        "group_fault_block": group_fault_block,
        "group_pressure_system": group_pressure_system,
        "group_well_name": group_well_name,
    }


def resolve_point_compartment(
    point: Dict[str, Any],
    group_mode: str,
    lookup: Optional[Dict[str, Any]] = None,
    split_by_well: bool = False,
) -> Tuple[str, str]:
    """Assign a pressure point to its compartment name and source ('tops' | 'custom' | 'zone')."""
    raw_z = str(point.get("zone") or "").strip() or "Unzoned"
    wn = str(point.get("well_name") or "").strip()
    fb = str(point.get("fault_block") or "").strip() or None
    ps = str(point.get("pressure_system") or "").strip() or None

    if group_mode == "none":
        return (wn or "ALL", "zone") if split_by_well else ("ALL", "zone")

    if group_mode == "custom" and lookup:
        z_up = raw_z.upper()
        w_up = wn.upper() if wn else ""
        fb_up = fb.upper() if fb else ""
        ps_up = ps.upper() if ps else ""

        if w_up and fb_up:
            matched = lookup["well_block_zone_to_group"].get((w_up, fb_up, z_up))
            if matched:
                return matched, "custom"
        if w_up:
            matched = lookup["well_zone_to_group"].get((w_up, z_up))
            if matched:
                return matched, "custom"

        matched_base: Optional[str] = None
        if fb_up and ps_up:
            matched_base = lookup["block_system_zone_to_group"].get(
                (fb_up, ps_up, z_up)
            )
        if not matched_base and fb_up:
            matched_base = lookup["block_zone_to_group"].get((fb_up, z_up))
        if not matched_base and ps_up:
            matched_base = lookup["system_zone_to_group"].get((ps_up, z_up))
        if not matched_base:
            matched_base = lookup["zone_to_group"].get(z_up)

        if matched_base:
            g_name = (
                f"{wn} · {matched_base}" if (split_by_well and wn) else matched_base
            )
            return g_name, "custom"

        # Ungrouped points fall back cleanly to live Tops tags else raw geological zone
        base_grp, src = format_tops_compartment_key(raw_z, fb, ps, "tops")
        g_name = f"{wn} · {base_grp}" if (split_by_well and wn) else base_grp
        return g_name, src

    base_grp, src = format_tops_compartment_key(raw_z, fb, ps, group_mode)
    g_name = f"{wn} · {base_grp}" if (split_by_well and wn) else base_grp
    return g_name, src


def _resolve_compartment_fluids(
    group_name: str,
    group_allowed_fluids: Dict[str, List[str]],
    allowed_fluids_by_zone: Optional[Dict[str, List[str]]],
    default_allowed: Optional[List[str]],
) -> Optional[List[str]]:
    """Resolve effective allowed fluid phases for a compartment (group override > zone map > global)."""
    if group_name in group_allowed_fluids and group_allowed_fluids[group_name]:
        return list(group_allowed_fluids[group_name])
    if allowed_fluids_by_zone and group_name:
        if group_name in allowed_fluids_by_zone and allowed_fluids_by_zone[group_name]:
            return list(allowed_fluids_by_zone[group_name])
        g_up = group_name.strip().upper()
        for k, v in allowed_fluids_by_zone.items():
            if k and k.strip().upper() == g_up and v:
                return list(v)
    return list(default_allowed) if default_allowed else None


def _check_group_zone_offsets(
    z_pts: List[Dict[str, Any]],
    fpa: FormationPressureAnalyzer,
    pressure_unit: str,
    depth_unit: str,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Detect systematic pressure offsets between geological zones pooled in the same group.

    Uses the within-zone pooled slope (ANCOVA fixed-effects estimator) whenever member zones
    span enough depth with a physically plausible density, so vertically stacked zones separated
    by a pressure step are caught even when an unconstrained OLS line would tilt through both
    zone centroids. Falls back to the group's fitted gradient when within-zone depth span is small.
    """
    member_zones = {
        (p["zone"].strip() if (p.get("zone") and str(p["zone"]).strip()) else "Unzoned")
        for p in z_pts
    }
    if len(member_zones) < 2:
        return [], []

    # 20 psi equivalent in display pressure units
    offset_thresh = 20.0 * PSI_TO[pressure_unit]
    min_within_span = 2.0 * M_TO[depth_unit]
    offsets: List[Dict[str, Any]] = []
    warnings: List[str] = []
    fpa_df = fpa.df

    for fl, g in fpa.gradients.items():
        by_raw_zone_pts: Dict[str, List[Tuple[float, float]]] = {}
        for i, p in enumerate(z_pts):
            row = fpa_df.iloc[i]
            if row["TEST_QUALITY"] != "VALID" or row["FLUID_TYPE"] != fl:
                continue
            z_val = row["TVDSS"]
            p_val = row["PRESSURE"]
            if pd.isna(z_val) or pd.isna(p_val):
                continue
            raw_z = (
                p["zone"].strip()
                if (p.get("zone") and str(p["zone"]).strip())
                else "Unzoned"
            )
            by_raw_zone_pts.setdefault(raw_z, []).append((float(z_val), float(p_val)))

        if len(by_raw_zone_pts) < 2:
            continue

        # Compute within-zone pooled slope (ANCOVA) to catch pressure breaks across stacked zones
        s_zz = 0.0
        s_zp = 0.0
        max_span = 0.0
        for pairs in by_raw_zone_pts.values():
            if len(pairs) < 2:
                continue
            zs = np.array([pt[0] for pt in pairs], dtype=float)
            ps = np.array([pt[1] for pt in pairs], dtype=float)
            max_span = max(max_span, float(np.ptp(zs)))
            dz = zs - np.mean(zs)
            dp = ps - np.mean(ps)
            s_zz += float(np.sum(dz * dz))
            s_zp += float(np.sum(dz * dp))

        ref_slope = float(g.gradient)
        if s_zz > 1e-6 and max_span >= min_within_span:
            m_within = s_zp / s_zz
            rho_within = gradient_to_density(m_within, pressure_unit, depth_unit)
            if np.isfinite(rho_within) and 0.02 <= rho_within <= 1.5:
                ref_slope = float(m_within)

        # Compute each zone's mean pressure residual relative to ref_slope centered on the group mean
        all_z = np.array(
            [pt[0] for pairs in by_raw_zone_pts.values() for pt in pairs], dtype=float
        )
        all_p = np.array(
            [pt[1] for pairs in by_raw_zone_pts.values() for pt in pairs], dtype=float
        )
        group_intercept = float(np.mean(all_p - ref_slope * all_z))
        zone_means: Dict[str, float] = {}
        for rz, pairs in by_raw_zone_pts.items():
            resids = [
                p_val - (ref_slope * z_val + group_intercept) for z_val, p_val in pairs
            ]
            zone_means[rz] = float(np.mean(resids))

        z_lo = min(zone_means, key=lambda k: zone_means[k])
        z_hi = max(zone_means, key=lambda k: zone_means[k])
        delta_p = zone_means[z_hi] - zone_means[z_lo]
        if delta_p >= offset_thresh:
            offsets.append(
                {
                    "phase": fl,
                    "zone_a": z_lo,
                    "zone_b": z_hi,
                    "mean_a": round(zone_means[z_lo], 2),
                    "mean_b": round(zone_means[z_hi], 2),
                    "delta_p": round(delta_p, 2),
                    "unit": pressure_unit,
                }
            )
            warnings.append(
                f"{fl}: {delta_p:.1f} {pressure_unit} pressure offset between grouped zones "
                f"('{z_lo}' {zone_means[z_lo]:+.1f} vs '{z_hi}' {zone_means[z_hi]:+.1f} {pressure_unit}) "
                f"— check hydraulic communication or depletion"
            )
    return offsets, warnings


def _resolve_shared_reference(
    pts: List[Dict[str, Any]],
    by_zone_res: Dict[str, Dict[str, Any]],
    req: FPTAnalysisRequest,
    regional_water: Optional[Any] = None,
) -> Dict[str, Any]:
    """Resolve a single shared excess-pressure reference across all compartments."""
    best_water_group: Optional[str] = None
    best_water: Optional[Dict[str, Any]] = None
    if regional_water is not None:
        best_water_group = "Regional Aquifer"
        best_water = regional_water.to_dict()
    else:
        # Prefer compartment with fitted WATER gradient having the most points
        water_candidates: List[Tuple[int, str, Dict[str, Any]]] = []
        for g_name, zr in by_zone_res.items():
            wg = (zr.get("gradients") or {}).get("WATER")
            if (
                wg
                and wg.get("gradient") is not None
                and wg.get("intercept") is not None
            ):
                water_candidates.append((int(wg.get("n_points") or 0), g_name, wg))

        if water_candidates:
            water_candidates.sort(key=lambda item: (-item[0], item[1]))
            _, best_water_group, best_water = water_candidates[0]

    m_ref = (
        float(req.ref_water_gradient)
        if req.ref_water_gradient is not None
        else (
            float(best_water["gradient"])
            if best_water is not None
            else density_to_gradient(1.0, req.pressure_unit, req.depth_unit)
        )
    )

    if req.datum_tvdss is not None and req.datum_pressure is not None:
        z0 = float(req.datum_tvdss)
        p0 = float(req.datum_pressure)
        src = "manual_datum"
    elif best_water is not None:
        tr = best_water.get("tvdss_range") or [0.0, 0.0]
        z0 = (
            float(req.datum_tvdss)
            if req.datum_tvdss is not None
            else float(0.5 * (float(tr[0]) + float(tr[1])))
        )
        p0 = float(best_water["gradient"]) * z0 + float(best_water["intercept"])
        src = best_water_group or "water_fit"
    else:
        valid_pts = [
            p
            for p in pts
            if p.get("tvdss_display") is not None
            and p.get("pressure_display") is not None
            and float(p["pressure_display"]) > 0
            and p.get("test_quality") == "VALID"
        ]
        if not valid_pts:
            valid_pts = [
                p
                for p in pts
                if p.get("tvdss_display") is not None
                and p.get("pressure_display") is not None
                and float(p["pressure_display"]) > 0
            ]
        if not valid_pts:
            valid_pts = [
                p
                for p in pts
                if p.get("tvdss_display") is not None
                and p.get("pressure_display") is not None
            ]
        if valid_pts:
            shallow = min(valid_pts, key=lambda p: float(p["tvdss_display"]))
            z0 = float(shallow["tvdss_display"])
            p0 = float(shallow["pressure_display"])
            src = shallow.get("zone_group") or shallow.get("zone") or "shallowest"
        else:
            z0, p0, src = 0.0, 0.0, "default"

    return {
        "gradient": m_ref,
        "density_gcc": gradient_to_density(m_ref, req.pressure_unit, req.depth_unit),
        "datum_tvdss": z0,
        "datum_pressure": p0,
        "source_group": src,
    }


def _fit_regional_water(
    pts: List[Dict[str, Any]],
    req: FPTAnalysisRequest,
) -> Tuple[Optional[Any], List[Dict[str, Any]], List[str]]:
    """Fit a single regional aquifer WATER gradient across all valid WATER points in all compartments.

    Preserves the full FluidGradientResult (including covariance matrix) so each compartment's
    Monte Carlo contact uncertainty propagates the regional aquifer regression uncertainty.
    Also checks whether any compartment's water points deviate significantly from the shared line.
    """
    pf, df_ = PSI_TO[req.pressure_unit], M_TO[req.depth_unit]
    df = pd.DataFrame(
        {
            "ID": [p["id"] for p in pts],
            "WELL_NAME": [p["well_name"] for p in pts],
            "TVDSS": [
                p["tvdss"] * df_ if p["tvdss"] is not None else np.nan for p in pts
            ],
            "PRESSURE": [p["pressure"] * pf for p in pts],
            "FLUID_TYPE": [p["fluid_type"] for p in pts],
            "TEST_QUALITY": [p["test_quality"] for p in pts],
            "MOBILITY": [p["mobility"] for p in pts],
        }
    )
    fpa = FormationPressureAnalyzer(
        df,
        pressure_unit=req.pressure_unit,
        depth_unit=req.depth_unit,
        id_col="ID",
        gauge_uncertainty=req.gauge_uncertainty,
        depth_uncertainty=req.depth_uncertainty,
    )

    ov_dict: Dict[str, Dict[str, Any]] = {}
    water_ov = (req.manual_overrides or {}).get("WATER") or (
        req.manual_overrides or {}
    ).get("water")
    if water_ov is not None:
        grad = water_ov.gradient
        if grad is None and water_ov.density_gcc is not None:
            grad = density_to_gradient(
                water_ov.density_gcc, req.pressure_unit, req.depth_unit
            )
        if grad is not None:
            ov_dict["WATER"] = {
                "gradient": grad,
                "anchor_tvdss": water_ov.anchor_tvdss,
                "anchor_pressure": water_ov.anchor_pressure,
                "std_err_gradient": water_ov.std_err_gradient or 0.0,
            }

    fpa.fit_all(
        method=req.regression_method, overrides=ov_dict, allowed_fluids=["WATER"]
    )
    reg_water = fpa.gradients.get("WATER")
    warnings = list(fpa.warnings)
    if reg_water is None:
        return None, [], warnings

    base_method = reg_water.method
    reg_water.method = f"regional ({base_method})"
    warnings.extend(reg_water.warnings)

    # Check consistency across compartments (zone_group) that have valid WATER points
    by_grp_pts: Dict[str, List[Tuple[float, float]]] = {}
    fpa_df = fpa.df
    for i, p in enumerate(pts):
        row = fpa_df.iloc[i]
        if row["TEST_QUALITY"] != "VALID" or row["FLUID_TYPE"] != "WATER":
            continue
        z_val, p_val = row["TVDSS"], row["PRESSURE"]
        if pd.isna(z_val) or pd.isna(p_val):
            continue
        grp_name = p.get("zone_group") or (
            p["zone"].strip()
            if (p.get("zone") and str(p["zone"]).strip())
            else "Unzoned"
        )
        by_grp_pts.setdefault(grp_name, []).append((float(z_val), float(p_val)))

    offsets: List[Dict[str, Any]] = []
    if len(by_grp_pts) >= 2:
        offset_thresh = 20.0 * PSI_TO[req.pressure_unit]
        min_within_span = 2.0 * M_TO[req.depth_unit]
        s_zz, s_zp, max_span = 0.0, 0.0, 0.0
        for pairs in by_grp_pts.values():
            if len(pairs) < 2:
                continue
            zs = np.array([pt[0] for pt in pairs], dtype=float)
            ps = np.array([pt[1] for pt in pairs], dtype=float)
            max_span = max(max_span, float(np.ptp(zs)))
            dz = zs - np.mean(zs)
            dp = ps - np.mean(ps)
            s_zz += float(np.sum(dz * dz))
            s_zp += float(np.sum(dz * dp))

        ref_slope = float(reg_water.gradient)
        if s_zz > 1e-6 and max_span >= min_within_span:
            m_within = s_zp / s_zz
            rho_within = gradient_to_density(
                m_within, req.pressure_unit, req.depth_unit
            )
            if np.isfinite(rho_within) and 0.85 <= rho_within <= 1.35:
                ref_slope = float(m_within)

        all_z = np.array(
            [pt[0] for pairs in by_grp_pts.values() for pt in pairs], dtype=float
        )
        all_p = np.array(
            [pt[1] for pairs in by_grp_pts.values() for pt in pairs], dtype=float
        )
        grp_intercept = float(np.mean(all_p - ref_slope * all_z))
        grp_means = {
            gn: float(
                np.mean([p_v - (ref_slope * z_v + grp_intercept) for z_v, p_v in pairs])
            )
            for gn, pairs in by_grp_pts.items()
        }
        g_lo = min(grp_means, key=lambda k: grp_means[k])
        g_hi = max(grp_means, key=lambda k: grp_means[k])
        delta_p = grp_means[g_hi] - grp_means[g_lo]
        if delta_p >= offset_thresh:
            offsets.append(
                {
                    "phase": "WATER",
                    "zone_a": g_lo,
                    "zone_b": g_hi,
                    "mean_a": round(grp_means[g_lo], 2),
                    "mean_b": round(grp_means[g_hi], 2),
                    "delta_p": round(delta_p, 2),
                    "unit": req.pressure_unit,
                }
            )
            warnings.append(
                f"Regional WATER: {delta_p:.1f} {req.pressure_unit} pressure offset between "
                f"'{g_lo}' ({grp_means[g_lo]:+.1f}) and '{g_hi}' ({grp_means[g_hi]:+.1f} {req.pressure_unit}) "
                f"— verify whether all systems share a single aquifer"
            )

    return reg_water, offsets, warnings


def _analyze_subset(
    pts_sub: List[Dict[str, Any]],
    req: FPTAnalysisRequest,
    overrides: Optional[Dict[str, ManualGradientOverride]] = None,
    allowed_fluids_override: Optional[List[str]] = None,
    regional_water: Optional[Any] = None,
) -> Dict[str, Any]:
    """Fit gradients, contacts and excess pressure for a subset of points (e.g. one zone/group)."""
    pf, df_ = PSI_TO[req.pressure_unit], M_TO[req.depth_unit]
    df = pd.DataFrame(
        {
            "ID": [p["id"] for p in pts_sub],
            "WELL_NAME": [p["well_name"] for p in pts_sub],
            "TVDSS": [
                p["tvdss"] * df_ if p["tvdss"] is not None else np.nan for p in pts_sub
            ],
            "PRESSURE": [p["pressure"] * pf for p in pts_sub],
            "FLUID_TYPE": [p["fluid_type"] for p in pts_sub],
            "TEST_QUALITY": [p["test_quality"] for p in pts_sub],
            "MOBILITY": [p["mobility"] for p in pts_sub],
        }
    )
    fpa = FormationPressureAnalyzer(
        df,
        pressure_unit=req.pressure_unit,
        depth_unit=req.depth_unit,
        id_col="ID",
        gauge_uncertainty=req.gauge_uncertainty,
        depth_uncertainty=req.depth_uncertainty,
    )

    allowed_fluids = (
        allowed_fluids_override
        if allowed_fluids_override is not None
        else req.allowed_fluids
    )
    if req.auto_classify is not None:
        ac = req.auto_classify
        fpa.auto_classify_points(
            min_mobility=ac.min_mobility,
            ransac_residual_threshold=ac.ransac_residual_threshold,
            assign_unassigned=ac.assign_unassigned,
            allowed_fluids=allowed_fluids or ac.allowed_fluids,
        )

    ov_dict: Dict[str, Dict[str, Any]] = {}
    active_ov = overrides if overrides is not None else req.manual_overrides
    for fl, ov in (active_ov or {}).items():
        if ov is None:
            continue
        grad = ov.gradient
        if grad is None and ov.density_gcc is not None:
            grad = density_to_gradient(
                ov.density_gcc, req.pressure_unit, req.depth_unit
            )
        if grad is None:
            continue
        ov_dict[fl.upper()] = {
            "gradient": grad,
            "anchor_tvdss": ov.anchor_tvdss,
            "anchor_pressure": ov.anchor_pressure,
            "std_err_gradient": ov.std_err_gradient or 0.0,
        }

    # If using shared regional water and no explicit per-compartment WATER override is set,
    # fit only the non-water phases locally and inject the regional water gradient directly
    # (preserving its covariance matrix for P10/P50/P90 contact uncertainty).
    allowed_set = (
        {f.upper() for f in allowed_fluids} if allowed_fluids else set(FLUID_PHASES)
    )
    use_regional_water = (
        regional_water is not None and "WATER" in allowed_set and "WATER" not in ov_dict
    )
    if use_regional_water:
        local_fluids = [
            fl for fl in FLUID_PHASES if fl in allowed_set and fl != "WATER"
        ]
        if local_fluids:
            fpa.fit_all(
                method=req.regression_method,
                overrides=ov_dict,
                allowed_fluids=local_fluids,
            )
        fpa.gradients["WATER"] = regional_water
    else:
        fpa.fit_all(
            method=req.regression_method,
            overrides=ov_dict,
            allowed_fluids=allowed_fluids,
        )

    contacts = fpa.estimate_contacts(
        n_simulations=req.n_simulations, allowed_fluids=allowed_fluids
    )
    excess = fpa.calculate_excess_pressure(
        req.ref_water_gradient, req.datum_tvdss, req.datum_pressure
    )
    fit_residuals = fpa.calculate_fit_residuals()
    m_ref, z0, p0 = fpa.reference_line(
        req.ref_water_gradient, req.datum_tvdss, req.datum_pressure
    )

    # Trend lines spanning this compartment's data and contacts (+ 8% padding)
    z_valid = fpa.df["TVDSS"].dropna()
    z_list = list(z_valid.to_numpy()) + [c.tvdss_p50 for c in contacts.values()]
    z_list += [
        g.tvdss_range[0]
        for fl, g in fpa.gradients.items()
        if not (use_regional_water and fl == "WATER")
    ]
    if z_list:
        z_lo, z_hi = float(np.nanmin(z_list)), float(np.nanmax(z_list))
        pad = max((z_hi - z_lo) * 0.08, 1.0)
        plot_lines = fpa.trend_lines(z_lo - pad, z_hi + pad)
    else:
        plot_lines = {}

    gradients = {fl: g.to_dict() for fl, g in fpa.gradients.items()}
    contacts_out = {}
    for k, c in contacts.items():
        cd = c.to_dict()
        cd["tvdss_p50_m"] = c.tvdss_p50 / df_
        cd["tvdss_p10_m"] = c.tvdss_p10 / df_
        cd["tvdss_p90_m"] = c.tvdss_p90 / df_
        contacts_out[k] = cd

    zone_offsets, offset_warnings = _check_group_zone_offsets(
        pts_sub, fpa, req.pressure_unit, req.depth_unit
    )

    warnings = list(fpa.warnings)
    for g in fpa.gradients.values():
        warnings.extend(g.warnings)
    for c in contacts.values():
        warnings.extend(f"{c.contact_type}: {w}" for w in c.warnings)
    warnings.extend(offset_warnings)

    return {
        "fpa": fpa,
        "gradients": gradients,
        "contacts": contacts_out,
        "plot_lines": plot_lines,
        "reference": {
            "gradient": m_ref,
            "density_gcc": gradient_to_density(
                m_ref, req.pressure_unit, req.depth_unit
            ),
            "datum_tvdss": z0,
            "datum_pressure": p0,
        },
        "warnings": warnings,
        "zone_offsets": zone_offsets,
        "allowed_fluids": list(allowed_fluids)
        if allowed_fluids
        else list(FLUID_PHASES),
        "excess": excess,
        "fit_residuals": fit_residuals,
        "n_points": len(pts_sub),
    }


def _filter_contiguous_mask(mask: np.ndarray, min_run: int = 2) -> np.ndarray:
    """Keep only contiguous True runs of length >= min_run to suppress 1-sample noise spikes."""
    arr = np.asarray(mask, dtype=bool)
    if min_run <= 1 or arr.size < min_run or not arr.any():
        return arr
    padded = np.concatenate(([False], arr, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    out = np.zeros_like(arr, dtype=bool)
    for s, e in zip(starts, ends, strict=False):
        if (e - s) >= min_run:
            out[s:e] = True
    return out


def _zone_labels_from_tops(
    md_arr: np.ndarray, tops: List[Dict[str, Any]]
) -> np.ndarray:
    """Assign each MD sample to its enclosing formation top interval (matching _zone_for_md)."""
    n = len(md_arr)
    labels = np.full(n, "", dtype=object)
    if n == 0 or not tops:
        return labels
    top_depths = np.array([float(t["depth"]) for t in tops], dtype=float)
    top_names = [str(t["name"]).strip() for t in tops]
    fin_md = md_arr[np.isfinite(md_arr)]
    if fin_md.size == 0 or top_depths.size == 0:
        return labels
    # Unit-align MD against formation top depths when one is in feet and the other in metres
    med_t = float(np.median(top_depths))
    med_m = float(np.median(fin_md))
    md_cmp = md_arr.copy()
    if med_t > 0 and med_m > 0:
        ratio = med_m / med_t
        if 2.8 < ratio < 3.6:  # md in ft, tops in m
            md_cmp = md_cmp * 0.3048
        elif 0.27 < ratio < 0.35:  # md in m, tops in ft
            md_cmp = md_cmp / 0.3048
    idx = np.searchsorted(top_depths, md_cmp + 1e-6, side="right") - 1
    valid = np.isfinite(md_cmp) & (idx >= 0)
    for i in np.flatnonzero(valid):
        labels[i] = top_names[int(idx[i])]
    return labels


def _reconcile_compartment_with_logs(
    project_id: int,
    well_names: List[str],
    member_zones: Optional[List[str]],
    contacts_out: Dict[str, Dict[str, Any]],
    gradients_out: Dict[str, Dict[str, Any]],
    depth_unit: str,
    pressure_unit: str,
    well_df_cache: Dict[str, Optional[pd.DataFrame]],
    well_survey_cache: Dict[str, Optional[pd.DataFrame]],
    well_uom_cache: Dict[str, bool],
    well_tops_cache: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    well_df_elev_cache: Optional[Dict[str, float]] = None,
    compartment_fault_block: Optional[str] = None,
    compartment_pressure_system: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Cross-check FPT FWL against evaluated well-log fluid limits (GDT, ODT, WUT).

    Fluid limits are computed per (well, geological zone) first so that:
      * A hydrocarbon-only sand (e.g. S7.4) contributes ODT/GDT (deepest proved HC) and NO WUT.
      * A 100% water-bearing sand (e.g. poor sand S7.7) contributes WUT (shallowest proved
        water) without being discarded by another zone's or another well's ODT.
      * A sand containing both HC and basal water contributes both ODT/GDT and basal WUT
        (shallowest proved water at or below that sand's HC base).

    Surfaces two critical petrophysical diagnostics:
      1. ``WUT < FWL`` (water-bearing sand observed above FPT FWL): computes implied
         buoyancy pressure ΔP = (m_w - m_hc) * (FWL - WUT) to help distinguish high
         capillary entry pressure in poor sand (OWC > FWL) from a compartment break.
      2. ``ODT > FWL`` or ``GDT > FWL`` (proved hydrocarbon pay below FPT FWL): flags
         inconsistency with a single static hydrostatic compartment.
    """
    fwl_c = contacts_out.get("FWL")
    if not fwl_c or fwl_c.get("tvdss_p50_m") is None:
        return None, []
    fwl_m = float(fwl_c["tvdss_p50_m"])
    df_unit = M_TO[depth_unit]
    fwl_disp = float(fwl_c["tvdss_p50"])

    zones_up = {
        str(z).strip().upper()
        for z in (member_zones or [])
        if str(z).strip() and str(z).strip().lower() not in ("all", "unzoned")
    }
    comp_fb_up = (compartment_fault_block or "").strip().upper() or None
    comp_ps_up = (compartment_pressure_system or "").strip().upper() or None

    gdt_m: Optional[float] = None
    odt_m: Optional[float] = None
    wut_m: Optional[float] = None
    wut_well: Optional[str] = None
    wut_zone: Optional[str] = None
    hc_base_m: Optional[float] = None
    hc_base_well: Optional[str] = None
    hc_base_zone: Optional[str] = None

    for wn in well_names:
        if wn not in well_df_cache:
            try:
                well_df_cache[wn] = _get_merged_dataframe_sync(project_id, wn)
            except Exception:
                well_df_cache[wn] = None
        wdf = well_df_cache.get(wn)
        if wdf is None or wdf.empty:
            continue

        sw_col = next(
            (c for c in ("SWT", "SWE", "SW") if c in wdf.columns),
            None,
        )
        has_gas_flag = "GAS_FLAG" in wdf.columns
        has_oil_flag = "OIL_FLAG" in wdf.columns
        if sw_col is None and not has_gas_flag and not has_oil_flag:
            continue

        # Expand target zones with any Formation Tops in this well carrying the same
        # compartment (fault_block, pressure_system) tag (catches wet sands without FPT stations).
        w_tops = (well_tops_cache or {}).get(wn) or []
        well_target_zones = set(zones_up)
        if w_tops and (comp_fb_up or comp_ps_up):
            for t in w_tops:
                t_fb = (t.get("fault_block") or "").strip().upper() or None
                t_ps = (t.get("pressure_system") or "").strip().upper() or None
                fb_ok = (comp_fb_up is None) or (t_fb == comp_fb_up)
                ps_ok = (comp_ps_up is None) or (t_ps == comp_ps_up)
                if fb_ok and ps_ok and (t_fb or t_ps):
                    t_name = str(t.get("name") or "").strip().upper()
                    if t_name:
                        well_target_zones.add(t_name)

        # Resolve per-row geological zone labels (prefer wdf["ZONES"], else Formation Tops intervals)
        row_zone_labels: Optional[np.ndarray] = None
        if "ZONES" in wdf.columns:
            z_raw = wdf["ZONES"].fillna("").astype(str).str.strip().to_numpy()
            z_up = np.char.upper(z_raw.astype(str))
            if not well_target_zones or np.isin(z_up, list(well_target_zones)).any():
                row_zone_labels = z_raw
        if row_zone_labels is None and w_tops and "DEPTH" in wdf.columns:
            md_full = pd.to_numeric(wdf["DEPTH"], errors="coerce").to_numpy(dtype=float)
            top_labels = _zone_labels_from_tops(md_full, w_tops)
            top_up = np.char.upper(top_labels.astype(str))
            if not well_target_zones or np.isin(top_up, list(well_target_zones)).any():
                row_zone_labels = top_labels

        if well_target_zones:
            if row_zone_labels is None:
                # Never scan the entire well when compartment zones don't match this well
                continue
            row_zone_up = np.char.upper(row_zone_labels.astype(str))
            z_mask = np.isin(row_zone_up, list(well_target_zones))
            if not z_mask.any():
                continue
            sub = wdf.loc[z_mask]
            sub_zones = row_zone_labels[z_mask]
        else:
            sub = wdf
            sub_zones = (
                row_zone_labels
                if row_zone_labels is not None
                else np.full(len(wdf), "", dtype=object)
            )

        # Resolve true TVDSS (subsea, positive-down, metres) — never confuse KB-referenced TVD with TVDSS!
        df_elev = float((well_df_elev_cache or {}).get(wn, 0.0) or 0.0)
        tvdss_col = next(
            (
                c
                for c in ("TVDSS", "TVD_SS", "DEPT_TVDSS", "DEPTH_TVDSS")
                if c in sub.columns
            ),
            None,
        )
        tvd_vals: Optional[np.ndarray] = None
        if tvdss_col is not None:
            cand_tvd = pd.to_numeric(sub[tvdss_col], errors="coerce").to_numpy(
                dtype=float
            )
            if np.isfinite(cand_tvd).any():
                tvd_vals = cand_tvd
        if tvd_vals is None and "DEPTH" in sub.columns:
            md_arr = pd.to_numeric(sub["DEPTH"], errors="coerce").to_numpy(dtype=float)
            tvd_vals = _resolve_well_tvd_array(
                md_arr, wdf, well_survey_cache.get(wn), df_elev=df_elev
            )
        if tvd_vals is None or not np.isfinite(tvd_vals).any():
            continue

        fin_t = tvd_vals[np.isfinite(tvd_vals)]
        if fin_t.size > 0 and float((fin_t < 0).mean()) > 0.8:
            tvd_vals = np.abs(tvd_vals)
        is_ft = well_uom_cache.get(wn, False)
        if is_ft and float(np.nanmedian(tvd_vals)) > 1000:
            tvd_vals = tvd_vals * 0.3048
        elif "DEPTH" in sub.columns:
            md_series = pd.to_numeric(sub["DEPTH"], errors="coerce")
            md_med = (
                float(md_series.dropna().median()) if md_series.notna().any() else 0.0
            )
            tvd_med = float(np.nanmedian(tvd_vals))
            if md_med > 0 and 2.5 < (tvd_med / md_med) < 3.8:
                tvd_vals = tvd_vals * 0.3048

        # Net Reservoir screening: prefer evaluated RES_FLAG, else ROCK_FLAG >= 1 + cutoffs,
        # else PHIT >= 0.05 & VSH <= 0.50; always exclude coal beds (VCOAL > 0.10).
        res_mask = np.isfinite(tvd_vals)
        res_flag_col = next(
            (c for c in ("RES_FLAG", "NET_RES_FLAG") if c in sub.columns), None
        )
        used_explicit_res_flag = False
        if res_flag_col is not None:
            rf_vals = pd.to_numeric(sub[res_flag_col], errors="coerce").to_numpy(
                dtype=float
            )
            if np.isfinite(rf_vals).any():
                res_mask &= np.isfinite(rf_vals) & (rf_vals > 0.5)
                used_explicit_res_flag = True

        if not used_explicit_res_flag:
            rock_flag_col = next(
                (
                    c
                    for c in ("ROCK_FLAG", "ROCK_FLAG_ML", "ROCK_FLAG_CUTOFF")
                    if c in sub.columns
                ),
                None,
            )
            if rock_flag_col is not None:
                rk_vals = pd.to_numeric(sub[rock_flag_col], errors="coerce").to_numpy(
                    dtype=float
                )
                fin_rk = rk_vals[np.isfinite(rk_vals)]
                if fin_rk.size > 0 and np.any(fin_rk == 0) and np.any(fin_rk >= 1):
                    res_mask &= np.isfinite(rk_vals) & (rk_vals >= 1)
            phit_col = next(
                (c for c in ("PHIT", "PHIE", "POR") if c in sub.columns), None
            )
            if phit_col is not None:
                phi = pd.to_numeric(sub[phit_col], errors="coerce").to_numpy(
                    dtype=float
                )
                if np.isfinite(phi).any():
                    res_mask &= np.isfinite(phi) & (phi >= 0.05)
            vsh_col = next(
                (c for c in ("VCLAY", "VSHALE", "VSH") if c in sub.columns), None
            )
            if vsh_col is not None:
                vsh = pd.to_numeric(sub[vsh_col], errors="coerce").to_numpy(dtype=float)
                if np.isfinite(vsh).any():
                    res_mask &= np.isfinite(vsh) & (vsh <= 0.50)

        vcoal_col = next((c for c in ("VCOAL", "COAL_FLAG") if c in sub.columns), None)
        if vcoal_col is not None:
            vcoal = (
                pd.to_numeric(sub[vcoal_col], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            res_mask &= vcoal <= 0.10

        if not res_mask.any():
            continue

        sw = (
            pd.to_numeric(sub[sw_col], errors="coerce").to_numpy(dtype=float)
            if sw_col is not None
            else np.full(len(sub), np.nan, dtype=float)
        )
        sw_is_pay = (~np.isfinite(sw)) | (sw < 0.65)

        # Net Pay screening: prefer evaluated PAY_FLAG / PAY_FLAGS when populated
        pay_flag_col = next(
            (c for c in ("PAY_FLAG", "PAY_FLAGS", "NET_PAY_FLAG") if c in sub.columns),
            None,
        )
        has_explicit_pay = False
        pay_flag_mask = np.zeros(len(sub), dtype=bool)
        if pay_flag_col is not None:
            pf_vals = pd.to_numeric(sub[pay_flag_col], errors="coerce").to_numpy(
                dtype=float
            )
            if np.isfinite(pf_vals).any():
                has_explicit_pay = True
                pay_flag_mask = np.isfinite(pf_vals) & (pf_vals > 0.5)

        gas_f = (
            pd.to_numeric(sub["GAS_FLAG"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=float)
            > 0.5
            if has_gas_flag
            else np.zeros(len(sub), dtype=bool)
        )
        oil_f = (
            pd.to_numeric(sub["OIL_FLAG"], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=float)
            > 0.5
            if has_oil_flag
            else np.zeros(len(sub), dtype=bool)
        )

        # Gate hydrocarbon pay by explicit PAY_FLAG (when present) and Sw < 0.65
        hc_gate = (
            res_mask & pay_flag_mask & sw_is_pay
            if has_explicit_pay
            else (res_mask & sw_is_pay)
        )
        if has_gas_flag or has_oil_flag:
            is_gas_all = hc_gate & gas_f
            is_oil_all = hc_gate & oil_f & (~gas_f)
            if has_explicit_pay:
                untyped_pay = hc_gate & (~is_gas_all) & (~is_oil_all)
                if np.any(untyped_pay):
                    if str(fwl_c.get("upper_fluid") or "OIL").upper() == "GAS":
                        is_gas_all = is_gas_all | untyped_pay
                    else:
                        is_oil_all = is_oil_all | untyped_pay
        elif sw_col is not None or has_explicit_pay:
            up_fl = str(fwl_c.get("upper_fluid") or "OIL").upper()
            if up_fl == "GAS":
                is_gas_all = hc_gate
                is_oil_all = np.zeros(len(sub), dtype=bool)
            else:
                is_gas_all = np.zeros(len(sub), dtype=bool)
                is_oil_all = hc_gate
        else:
            is_gas_all = np.zeros(len(sub), dtype=bool)
            is_oil_all = np.zeros(len(sub), dtype=bool)

        # Water-bearing Net Reservoir: must pass RES_FLAG (net reservoir), fail pay, and have Sw >= 0.85
        is_water_all = (
            res_mask
            & (~pay_flag_mask if has_explicit_pay else True)
            & (~is_gas_all)
            & (~is_oil_all)
            & np.isfinite(sw)
            & (sw >= 0.85)
        )

        # Evaluate per well:
        # 1. Determine this well's proved GDT / ODT across all compartment zones (net pay).
        # 2. If this well has proved hydrocarbon pay in this compartment, WUT must sit at or
        #    below this well's hydrocarbon base (well_hc_base) — never an upper wet sand or
        #    shaly shoulder sitting above the hydrocarbon column!
        # 3. If this well penetrated 100% wet net reservoir in this compartment (no pay),
        #    its shallowest proved net reservoir water is a valid compartment WUT.
        zone_keys = pd.Series(sub_zones).fillna("").astype(str).to_numpy()
        well_hc_base: Optional[float] = None
        well_water_pts: List[Tuple[float, Optional[str]]] = []

        for zk in dict.fromkeys(zone_keys):
            zm = zone_keys == zk
            order = np.argsort(tvd_vals[zm])
            z_tvd = tvd_vals[zm][order]
            z_res = res_mask[zm][order]
            min_run = 2 if int(z_res.sum()) >= 6 else 1

            z_gas = _filter_contiguous_mask(is_gas_all[zm][order], min_run=min_run)
            z_oil = _filter_contiguous_mask(is_oil_all[zm][order], min_run=min_run)
            z_water = _filter_contiguous_mask(is_water_all[zm][order], min_run=min_run)

            z_label = zk.strip() or None
            if np.any(z_gas):
                g_max = float(np.nanmax(z_tvd[z_gas]))
                if gdt_m is None or g_max > gdt_m:
                    gdt_m = g_max
                well_hc_base = (
                    g_max if well_hc_base is None else max(well_hc_base, g_max)
                )
                if hc_base_m is None or g_max > hc_base_m:
                    hc_base_m = g_max
                    hc_base_well = wn
                    hc_base_zone = z_label
            if np.any(z_oil):
                o_max = float(np.nanmax(z_tvd[z_oil]))
                if odt_m is None or o_max > odt_m:
                    odt_m = o_max
                well_hc_base = (
                    o_max if well_hc_base is None else max(well_hc_base, o_max)
                )
                if hc_base_m is None or o_max > hc_base_m:
                    hc_base_m = o_max
                    hc_base_well = wn
                    hc_base_zone = z_label

            if np.any(z_water):
                for wd in z_tvd[z_water]:
                    well_water_pts.append((float(wd), z_label))

        if well_water_pts:
            if well_hc_base is not None:
                basal_pts = [pt for pt in well_water_pts if pt[0] >= well_hc_base - 0.5]
                if basal_pts:
                    w_wut, w_z = min(basal_pts, key=lambda pt: pt[0])
                    if wut_m is None or w_wut < wut_m:
                        wut_m = w_wut
                        wut_well = wn
                        wut_zone = w_z
            else:
                w_wut, w_z = min(well_water_pts, key=lambda pt: pt[0])
                if wut_m is None or w_wut < wut_m:
                    wut_m = w_wut
                    wut_well = wn
                    wut_zone = w_z

    if gdt_m is None and odt_m is None and wut_m is None:
        return None, []

    tol_m = 1.0
    warnings_out: List[str] = []
    status = "CONSISTENT"
    water_above_fwl_disp: Optional[float] = None
    hc_below_fwl_disp: Optional[float] = None
    buoyancy_p: Optional[float] = None

    up_fl = str(fwl_c.get("upper_fluid") or "OIL").upper()
    g_up = gradients_out.get(up_fl)
    g_lo = gradients_out.get("WATER")
    dm_disp = (
        float(g_lo["gradient"]) - float(g_up["gradient"])
        if g_up
        and g_lo
        and g_up.get("gradient") is not None
        and g_lo.get("gradient") is not None
        else None
    )

    if hc_base_m is not None and hc_base_m > fwl_m + tol_m:
        hc_below_fwl_disp = (hc_base_m - fwl_m) * df_unit
        status = "HC_BELOW_FWL"
        hc_lbl = "ODT" if (odt_m is not None and odt_m >= (gdt_m or -1e9)) else "GDT"
        hc_loc = f" ({hc_base_zone})" if hc_base_zone else ""
        warnings_out.append(
            f"Log {hc_lbl} ({hc_base_m * df_unit:.1f} {depth_unit}{hc_loc}) is "
            f"{hc_below_fwl_disp:.1f} {depth_unit} below FPT FWL ({fwl_disp:.1f} {depth_unit})"
            f"{f' in {hc_base_well}' if hc_base_well else ''} — "
            f"inconsistent with a static single compartment; check supercharging, compartmentalization, tilted FWL, or TVD datum"
        )

    if wut_m is not None and wut_m < fwl_m - tol_m:
        water_above_fwl_disp = (fwl_m - wut_m) * df_unit
        if dm_disp is not None and dm_disp > 0:
            buoyancy_p = dm_disp * water_above_fwl_disp
        if status == "CONSISTENT":
            status = "WATER_ABOVE_FWL"
        buoy_str = (
            f"; ~{buoyancy_p:.1f} {pressure_unit} buoyancy"
            if buoyancy_p is not None
            else ""
        )
        loc_str = f" ({wut_zone})" if wut_zone else ""
        warnings_out.append(
            f"Log WUT ({wut_m * df_unit:.1f} {depth_unit}{loc_str}) is "
            f"{water_above_fwl_disp:.1f} {depth_unit} above FPT FWL ({fwl_disp:.1f} {depth_unit}{buoy_str}) — "
            f"consistent with high capillary entry pressure in poor sand (OWC > FWL) or separate pressure compartment"
        )

    recon: Dict[str, Any] = {
        "status": status,
        "fwl_tvdss": round(fwl_disp, 2),
        "fwl_tvdss_m": round(fwl_m, 3),
        "gdt_tvdss": round(gdt_m * df_unit, 2) if gdt_m is not None else None,
        "gdt_tvdss_m": round(gdt_m, 3) if gdt_m is not None else None,
        "odt_tvdss": round(odt_m * df_unit, 2) if odt_m is not None else None,
        "odt_tvdss_m": round(odt_m, 3) if odt_m is not None else None,
        "wut_tvdss": round(wut_m * df_unit, 2) if wut_m is not None else None,
        "wut_tvdss_m": round(wut_m, 3) if wut_m is not None else None,
        "wut_well": wut_well,
        "wut_zone": wut_zone,
        "water_above_fwl": round(water_above_fwl_disp, 2)
        if water_above_fwl_disp is not None
        else None,
        "implied_buoyancy_pressure": round(buoyancy_p, 2)
        if buoyancy_p is not None
        else None,
        "hc_below_fwl": round(hc_below_fwl_disp, 2)
        if hc_below_fwl_disp is not None
        else None,
        "depth_unit": depth_unit,
        "pressure_unit": pressure_unit,
        "warnings": warnings_out,
    }
    return recon, warnings_out


@router.post(
    "/analyze",
    summary="Fit fluid gradients and estimate contacts with P10/P50/P90 uncertainty",
)
def fpt_analyze(project_id: int, req: FPTAnalysisRequest) -> Dict[str, Any]:
    """Run fluid gradient regression, fluid contact intersection, and excess pressure analysis."""
    try:
        pts = _collect_fpt_points(project_id, req.well_names)
        if req.zones:
            allowed_z_raw = {str(z).strip() for z in req.zones if z and str(z).strip()}
            allowed_z_upper = {z.upper() for z in allowed_z_raw}

            def _matches_zone(z_name: str) -> bool:
                if not z_name:
                    return False
                z_clean = z_name.strip()
                if z_clean in allowed_z_raw:
                    return True
                z_up = z_clean.upper()
                if z_up in allowed_z_upper:
                    return True
                # Check sub-formation / alias matches (e.g. 'FULMAR SAND' matching 'FULMAR')
                for az in allowed_z_upper:
                    if az in z_up or z_up in az:
                        return True
                return False

            pts = [p for p in pts if _matches_zone(p.get("zone") or "")]
        if req.fault_blocks:
            allowed_fb_up = {
                str(b).strip().upper() for b in req.fault_blocks if b and str(b).strip()
            }
            if allowed_fb_up:
                pts = [
                    p
                    for p in pts
                    if (
                        str(p.get("fault_block") or "").strip().upper() in allowed_fb_up
                        or (
                            not str(p.get("fault_block") or "").strip()
                            and "UNASSIGNED" in allowed_fb_up
                        )
                    )
                ]
        if req.pressure_systems:
            allowed_ps_up = {
                str(s).strip().upper()
                for s in req.pressure_systems
                if s and str(s).strip()
            }
            if allowed_ps_up:
                pts = [
                    p
                    for p in pts
                    if (
                        str(p.get("pressure_system") or "").strip().upper()
                        in allowed_ps_up
                        or (
                            not str(p.get("pressure_system") or "").strip()
                            and "UNASSIGNED" in allowed_ps_up
                        )
                    )
                ]
        if not pts:
            raise ValueError(
                "No formation pressure points found for the selected wells / zones."
            )

        datum_warnings = validate_fpt_datum_integrity(
            pts, require_datum=req.require_datum
        )

        overrides = req.point_overrides or {}
        for p in pts:
            p["fluid_type_stored"] = p["fluid_type"]
            p["test_quality_stored"] = p["test_quality"]
            ov = overrides.get(str(p["id"]))
            if ov is not None:
                if ov.fluid_type is not None:
                    p["fluid_type"] = ov.fluid_type
                if ov.test_quality is not None:
                    p["test_quality"] = ov.test_quality

        by_zone_res: Dict[str, Dict[str, Any]] = {}
        shared_reference: Optional[Dict[str, Any]] = None
        regional_water_out: Optional[Dict[str, Any]] = None
        reg_water_warnings: List[str] = []
        raw_zones = sorted(
            {
                (
                    p["zone"].strip()
                    if (p.get("zone") and str(p["zone"]).strip())
                    else "Unzoned"
                )
                for p in pts
            }
        )
        effective_group_mode = _resolve_effective_group_mode(req)
        group_lookup = (
            build_zone_group_lookup(req.zone_groups)
            if effective_group_mode == "custom"
            else build_zone_group_lookup(None)
        )
        group_order = group_lookup["group_order"]
        group_declared_zones = group_lookup["group_declared_zones"]
        group_allowed_fluids = group_lookup["group_allowed_fluids"]
        group_declared_fb = group_lookup["group_fault_block"]
        group_declared_ps = group_lookup["group_pressure_system"]

        distinct_wells = sorted(
            {str(p["well_name"]).strip() for p in pts if p.get("well_name")}
        )
        split_by_well = bool(req.group_by_well and len(distinct_wells) > 1)

        well_df_cache: Dict[str, Optional[pd.DataFrame]] = {}
        well_survey_cache: Dict[str, Optional[pd.DataFrame]] = {}
        well_uom_cache: Dict[str, bool] = {}
        well_tops_cache: Dict[str, List[Dict[str, Any]]] = {}
        well_df_elev_cache: Dict[str, float] = {}
        if req.include_log_reconciliation and distinct_wells:
            try:
                from quick_pp.las_handler import extract_well_df_elevation

                with get_db() as session:
                    proj_meta = db_objects.Project.load(session, project_id=project_id)
                    for wn in distinct_wells:
                        try:
                            w_obj = proj_meta.get_well(
                                resolve_db_well_name(project_id, wn)
                            )
                            w_uom = (
                                getattr(w_obj, "depth_uom", None)
                                or getattr(
                                    getattr(w_obj, "_orm_well", None), "depth_uom", None
                                )
                                or "m"
                            )
                            well_uom_cache[wn] = isinstance(
                                w_uom, str
                            ) and w_uom.strip().lower() in ("ft", "feet")
                            try:
                                well_df_elev_cache[wn] = float(
                                    extract_well_df_elevation(
                                        getattr(w_obj, "header_data", None),
                                        getattr(
                                            getattr(w_obj, "_orm_well", None),
                                            "config_data",
                                            None,
                                        ),
                                        target_depth_uom=w_uom,
                                    )
                                    or 0.0
                                )
                            except Exception:
                                well_df_elev_cache[wn] = 0.0
                            try:
                                well_survey_cache[wn] = w_obj.get_well_surveys()
                            except Exception:
                                well_survey_cache[wn] = None
                            try:
                                tops_df = w_obj.get_formation_tops()
                                well_tops_cache[wn] = sorted(
                                    [
                                        {
                                            "name": str(r["name"]).strip(),
                                            "depth": float(r["depth"]),
                                            "fault_block": (
                                                str(r["fault_block"]).strip()
                                                if pd.notna(r.get("fault_block"))
                                                and str(
                                                    r.get("fault_block") or ""
                                                ).strip()
                                                else None
                                            ),
                                            "pressure_system": (
                                                str(r["pressure_system"]).strip()
                                                if pd.notna(r.get("pressure_system"))
                                                and str(
                                                    r.get("pressure_system") or ""
                                                ).strip()
                                                else None
                                            ),
                                        }
                                        for _, r in tops_df.iterrows()
                                        if pd.notna(r.get("depth"))
                                        and str(r.get("name") or "").strip()
                                    ],
                                    key=lambda t: t["depth"],
                                )
                            except Exception:
                                well_tops_cache[wn] = []
                        except Exception:
                            well_uom_cache[wn] = False
                            well_df_elev_cache[wn] = 0.0
                            well_survey_cache[wn] = None
                            well_tops_cache[wn] = []
            except Exception:
                pass

        top_log_reconciliation: Optional[Dict[str, Any]] = None

        if effective_group_mode != "none" or split_by_well:
            # Group points according to effective_group_mode (live Tops tags, custom groups, or raw zone)
            zone_pts_map: Dict[str, List[Dict[str, Any]]] = {}
            group_member_zones: Dict[str, set[str]] = {}
            group_wells: Dict[str, set[str]] = {}
            group_sources: Dict[str, str] = {}
            for p in pts:
                raw_z = (
                    p["zone"].strip()
                    if (p.get("zone") and str(p["zone"]).strip())
                    else "Unzoned"
                )
                wn = str(p.get("well_name") or "").strip()
                g_name, g_src = resolve_point_compartment(
                    p,
                    effective_group_mode,
                    lookup=group_lookup,
                    split_by_well=split_by_well,
                )
                p["zone_group"] = g_name
                zone_pts_map.setdefault(g_name, []).append(p)
                group_member_zones.setdefault(g_name, set()).add(raw_z)
                if g_name not in group_sources:
                    group_sources[g_name] = g_src
                if wn:
                    group_wells.setdefault(g_name, set()).add(wn)

            # Order: declared custom groups first (in user order), then remaining compartments sorted
            ordered_groups = [g for g in group_order if g in zone_pts_map] + sorted(
                g for g in zone_pts_map if g not in group_order
            )

            reg_water = None
            reg_water_offsets: List[Dict[str, Any]] = []
            reg_water_by_well: Dict[str, Any] = {}
            srw_by_well_up = {
                str(k).strip().upper(): bool(v)
                for k, v in (req.shared_regional_water_by_well or {}).items()
                if str(k).strip()
            }
            if split_by_well and (
                req.shared_regional_water or any(srw_by_well_up.values())
            ):
                for wn in distinct_wells:
                    use_w = srw_by_well_up.get(wn.upper(), req.shared_regional_water)
                    if not use_w:
                        continue
                    w_pts = [
                        p for p in pts if str(p.get("well_name") or "").strip() == wn
                    ]
                    rw_w, _, rw_warns = _fit_regional_water(w_pts, req)
                    if rw_w is not None:
                        reg_water_by_well[wn.upper()] = rw_w
                    for w_msg in rw_warns:
                        reg_water_warnings.append(f"[{wn}] {w_msg}")
            elif req.shared_regional_water:
                reg_water, reg_water_offsets, reg_water_warnings = _fit_regional_water(
                    pts, req
                )

            for g_name in ordered_groups:
                z_pts = zone_pts_map[g_name]
                g_wells = sorted(group_wells.get(g_name, set()))
                single_well_owner = g_wells[0] if len(g_wells) == 1 else None
                active_reg_water = (
                    reg_water_by_well.get(single_well_owner.upper())
                    if (split_by_well and single_well_owner)
                    else (reg_water if req.shared_regional_water else None)
                )
                explicit_z_ov = _find_zone_override(req.overrides_by_zone, g_name)
                if active_reg_water is not None:
                    # Keep non-WATER global overrides as fallback, while letting explicit per-zone
                    # WATER overrides still take precedence over the regional aquifer.
                    if explicit_z_ov is not None:
                        z_ov = explicit_z_ov
                    elif req.manual_overrides:
                        z_ov = {
                            k: v
                            for k, v in req.manual_overrides.items()
                            if k.strip().upper() != "WATER"
                        }
                    else:
                        z_ov = {}
                else:
                    z_ov = explicit_z_ov or req.manual_overrides
                z_fluids = _resolve_compartment_fluids(
                    g_name,
                    group_allowed_fluids,
                    req.allowed_fluids_by_zone,
                    req.allowed_fluids,
                )
                sub_res = _analyze_subset(
                    z_pts,
                    req,
                    overrides=z_ov,
                    allowed_fluids_override=z_fluids,
                    regional_water=active_reg_water,
                )
                member_list = sorted(
                    group_member_zones.get(g_name, {g_name})
                    | set(group_declared_zones.get(g_name, []))
                )
                g_blocks = sorted(
                    {
                        str(p.get("fault_block") or "").strip()
                        for p in z_pts
                        if str(p.get("fault_block") or "").strip()
                    }
                )
                g_systems = sorted(
                    {
                        str(p.get("pressure_system") or "").strip()
                        for p in z_pts
                        if str(p.get("pressure_system") or "").strip()
                    }
                )
                g_source = group_sources.get(g_name, "zone")
                decl_fb = group_declared_fb.get(g_name)
                decl_ps = group_declared_ps.get(g_name)
                single_block_owner = (
                    g_blocks[0]
                    if len(g_blocks) == 1
                    else (decl_fb if len(g_blocks) == 0 else None)
                )
                single_system_owner = (
                    g_systems[0]
                    if len(g_systems) == 1
                    else (decl_ps if len(g_systems) == 0 else None)
                )
                g_recon: Optional[Dict[str, Any]] = None
                if req.include_log_reconciliation and sub_res["contacts"].get("FWL"):
                    g_recon, recon_warns = _reconcile_compartment_with_logs(
                        project_id=project_id,
                        well_names=g_wells or distinct_wells,
                        member_zones=member_list,
                        contacts_out=sub_res["contacts"],
                        gradients_out=sub_res["gradients"],
                        depth_unit=req.depth_unit,
                        pressure_unit=req.pressure_unit,
                        well_df_cache=well_df_cache,
                        well_survey_cache=well_survey_cache,
                        well_uom_cache=well_uom_cache,
                        well_tops_cache=well_tops_cache,
                        well_df_elev_cache=well_df_elev_cache,
                        compartment_fault_block=single_block_owner,
                        compartment_pressure_system=single_system_owner,
                    )
                    if recon_warns:
                        sub_res["warnings"].extend(recon_warns)

                by_zone_res[g_name] = {
                    "gradients": sub_res["gradients"],
                    "contacts": sub_res["contacts"],
                    "plot_lines": sub_res["plot_lines"],
                    "reference": sub_res["reference"],
                    "warnings": sub_res["warnings"],
                    "n_points": sub_res["n_points"],
                    "member_zones": member_list,
                    "well_name": single_well_owner,
                    "wells": g_wells,
                    "fault_block": single_block_owner,
                    "pressure_system": single_system_owner,
                    "fault_blocks": g_blocks,
                    "pressure_systems": g_systems,
                    "source": g_source,
                    "allowed_fluids": sub_res["allowed_fluids"],
                    "zone_offsets": sub_res["zone_offsets"],
                    "log_reconciliation": g_recon,
                }
                # Enrich points in this compartment
                fpa_df = sub_res["fpa"].df
                fpa_grads = sub_res["fpa"].gradients
                excess = sub_res["excess"]
                fit_resids = sub_res["fit_residuals"]
                for i, p in enumerate(z_pts):
                    row = fpa_df.iloc[i]
                    p["tvdss_display"] = (
                        None if pd.isna(row["TVDSS"]) else float(row["TVDSS"])
                    )
                    p["pressure_display"] = float(row["PRESSURE"])
                    p["fluid_type"] = row["FLUID_TYPE"]
                    p["test_quality"] = row["TEST_QUALITY"]
                    p["excess_pressure"] = (
                        None if pd.isna(excess.iloc[i]) else float(excess.iloc[i])
                    )
                    p["fit_residual"] = (
                        None
                        if pd.isna(fit_resids.iloc[i])
                        else float(fit_resids.iloc[i])
                    )
                    p["used_in_fit"] = any(
                        p["id"] in g.point_ids for g in fpa_grads.values()
                    )

            if req.shared_regional_water and reg_water is not None:
                all_z_vals = [
                    float(p["tvdss_display"])
                    for p in pts
                    if p.get("tvdss_display") is not None
                ]
                for zr in by_zone_res.values():
                    for c in (zr.get("contacts") or {}).values():
                        if c and c.get("tvdss_p50") is not None:
                            all_z_vals.append(float(c["tvdss_p50"]))
                if all_z_vals:
                    z_lo, z_hi = (
                        float(np.nanmin(all_z_vals)),
                        float(np.nanmax(all_z_vals)),
                    )
                    pad = max((z_hi - z_lo) * 0.08, 1.0)
                    reg_line = [
                        [float(reg_water.pressure_at(z_lo - pad)), z_lo - pad],
                        [float(reg_water.pressure_at(z_hi + pad)), z_hi + pad],
                    ]
                else:
                    reg_line = []
                regional_water_out = {
                    **reg_water.to_dict(),
                    "plot_line": reg_line,
                    "offsets": reg_water_offsets,
                    "warnings": reg_water_warnings,
                }

            shared_reference = _resolve_shared_reference(
                pts, by_zone_res, req, regional_water=reg_water
            )
            if req.excess_reference_mode == "shared":
                m_s = float(shared_reference["gradient"])
                z0_s = float(shared_reference["datum_tvdss"])
                p0_s = float(shared_reference["datum_pressure"])
                for p in pts:
                    zd = p.get("tvdss_display")
                    pd_val = p.get("pressure_display")
                    if zd is not None and pd_val is not None and float(pd_val) > 0:
                        p["excess_pressure"] = float(pd_val) - (
                            p0_s + m_s * (float(zd) - z0_s)
                        )
                    else:
                        p["excess_pressure"] = None

            available_groups = ordered_groups
            available_zones = raw_zones
            active = "ALL"
            if req.active_zone and req.active_zone != "ALL":
                matched_key = next(
                    (
                        k
                        for k in by_zone_res
                        if k.strip().upper() == req.active_zone.strip().upper()
                    ),
                    None,
                )
                if matched_key:
                    active = matched_key
                elif len(available_groups) == 1:
                    active = available_groups[0]
            elif len(available_groups) == 1:
                active = available_groups[0]

            if active in by_zone_res:
                top_gradients = by_zone_res[active]["gradients"]
                top_contacts = by_zone_res[active]["contacts"]
                top_plot_lines = by_zone_res[active]["plot_lines"]
                top_reference = (
                    shared_reference
                    if req.excess_reference_mode == "shared"
                    else by_zone_res[active]["reference"]
                )
                top_warnings = list(by_zone_res[active]["warnings"])
                top_log_reconciliation = by_zone_res[active].get("log_reconciliation")
            else:
                # Active is "ALL" across multiple compartments
                top_warnings = []
                for g_name, zr in by_zone_res.items():
                    for w in zr["warnings"]:
                        top_warnings.append(f"[{g_name}] {w}")
                # For top-level fallback, use the compartment with the most points
                largest_z = (
                    max(by_zone_res.keys(), key=lambda k: by_zone_res[k]["n_points"])
                    if by_zone_res
                    else None
                )
                top_gradients = by_zone_res[largest_z]["gradients"] if largest_z else {}
                top_contacts = by_zone_res[largest_z]["contacts"] if largest_z else {}
                top_plot_lines = (
                    by_zone_res[largest_z]["plot_lines"] if largest_z else {}
                )
                top_log_reconciliation = (
                    by_zone_res[largest_z].get("log_reconciliation")
                    if largest_z
                    else None
                )
                top_reference = (
                    shared_reference
                    if req.excess_reference_mode == "shared" and shared_reference
                    else (
                        by_zone_res[largest_z]["reference"]
                        if largest_z
                        else {
                            "gradient": 0.0,
                            "density_gcc": 1.0,
                            "datum_tvdss": 0.0,
                            "datum_pressure": 0.0,
                        }
                    )
                )
        else:
            # Fit globally across all points
            for p in pts:
                p["zone_group"] = "ALL"
            sub_res = _analyze_subset(pts, req, overrides=req.manual_overrides)
            fpa_df = sub_res["fpa"].df
            fpa_grads = sub_res["fpa"].gradients
            excess = sub_res["excess"]
            fit_resids = sub_res["fit_residuals"]
            for i, p in enumerate(pts):
                row = fpa_df.iloc[i]
                p["tvdss_display"] = (
                    None if pd.isna(row["TVDSS"]) else float(row["TVDSS"])
                )
                p["pressure_display"] = float(row["PRESSURE"])
                p["fluid_type"] = row["FLUID_TYPE"]
                p["test_quality"] = row["TEST_QUALITY"]
                p["excess_pressure"] = (
                    None if pd.isna(excess.iloc[i]) else float(excess.iloc[i])
                )
                p["fit_residual"] = (
                    None if pd.isna(fit_resids.iloc[i]) else float(fit_resids.iloc[i])
                )
                p["used_in_fit"] = any(
                    p["id"] in g.point_ids for g in fpa_grads.values()
                )

            if req.include_log_reconciliation and sub_res["contacts"].get("FWL"):
                top_log_reconciliation, recon_warns = _reconcile_compartment_with_logs(
                    project_id=project_id,
                    well_names=distinct_wells,
                    member_zones=req.zones,
                    contacts_out=sub_res["contacts"],
                    gradients_out=sub_res["gradients"],
                    depth_unit=req.depth_unit,
                    pressure_unit=req.pressure_unit,
                    well_df_cache=well_df_cache,
                    well_survey_cache=well_survey_cache,
                    well_uom_cache=well_uom_cache,
                    well_tops_cache=well_tops_cache,
                    well_df_elev_cache=well_df_elev_cache,
                )
                if recon_warns:
                    sub_res["warnings"].extend(recon_warns)

            top_gradients = sub_res["gradients"]
            top_contacts = sub_res["contacts"]
            top_plot_lines = sub_res["plot_lines"]
            top_reference = sub_res["reference"]
            shared_reference = {**top_reference, "source_group": "ALL"}
            top_warnings = list(sub_res["warnings"])
            available_zones = sorted({p["zone"] for p in pts if p.get("zone")})
            available_groups = []
            active = "ALL"

        if reg_water_warnings:
            for rw in reg_water_warnings:
                if rw not in top_warnings:
                    top_warnings.append(rw)

        n_missing = sum(1 for p in pts if p.get("tvdss") is None)
        if n_missing:
            top_warnings.append(
                f"{n_missing} point(s) have no TVDSS (no TVD/TVDSS curve, survey or override) and were ignored"
            )

        fluid_system_qc = _fluid_system_gradient_qc(
            project_id,
            pts,
            by_zone_res,
            top_gradients,
            pressure_unit=req.pressure_unit,
            depth_unit=req.depth_unit,
        )
        for qc_row in fluid_system_qc:
            for fl, cmp in (qc_row.get("phases") or {}).items():
                if cmp.get("flag"):
                    top_warnings.append(
                        f"{qc_row['pressure_system']}: fitted {fl} density "
                        f"{cmp['fitted_density_gcc']:.3f} g/cc differs from Fluids "
                        f"expectation {cmp['expected_density_gcc']:.3f} g/cc "
                        f"(Δ {cmp['delta_gcc']:+.3f})"
                    )

        if datum_warnings:
            top_warnings = list(datum_warnings) + list(top_warnings)

        from quick_pp.app.backend.services.provenance import (
            record_project_calc_provenance,
        )

        fpt_provenance = record_project_calc_provenance(
            project_id=project_id,
            module="fpt",
            method=f"fpt_{req.regression_method}",
            persist=False,
            ssot_anchor="mw-standalone-fpt",
            ssot_anchors=[
                "mw-standalone-fpt",
                "method-fpt-compartments",
                "method-fpt-remarks-qc",
            ],
            params_used={
                "regression_method": {"value": req.regression_method, "origin": "user"},
                "group_mode": {"value": effective_group_mode, "origin": "user"},
                "excess_reference_mode": {
                    "value": req.excess_reference_mode,
                    "origin": "user",
                },
                "shared_regional_water": {
                    "value": bool(req.shared_regional_water),
                    "origin": "user",
                },
                "points_analyzed": {"value": len(pts), "origin": "calibrated"},
                "missing_tvdss_points": {"value": n_missing, "origin": "calibrated"},
                "contacts_estimated": {
                    "value": len(top_contacts or {}),
                    "origin": "calibrated",
                },
            },
            units={
                "pressure": req.pressure_unit,
                "depth": req.depth_unit,
                "gradient": f"{req.pressure_unit}/{req.depth_unit}",
            },
            qc={
                "n_total": len(pts),
                "n_valid": max(0, len(pts) - n_missing),
                "n_nan": n_missing,
                "n_clipped": 0,
            },
            warnings=list(top_warnings or []),
            scope={
                "mode": "zones" if req.zones else "full_well",
                "zones": list(req.zones or []),
                "n_rows": len(pts),
            },
            datum={"tvd_source": "TVDSS (KB/DFE + offshore water depth)"},
        )

        return _sanitize_for_json(
            {
                "points": pts,
                "n_qc_review": sum(1 for p in pts if p.get("qc_review")),
                "gradients": top_gradients,
                "contacts": top_contacts,
                "plot_lines": top_plot_lines,
                "reference": top_reference,
                "shared_reference": shared_reference,
                "excess_reference_mode": req.excess_reference_mode,
                "shared_regional_water": req.shared_regional_water,
                "regional_water": regional_water_out,
                "units": {
                    "pressure": req.pressure_unit,
                    "depth": req.depth_unit,
                    "gradient": f"{req.pressure_unit}/{req.depth_unit}",
                },
                "phases": list(FLUID_PHASES),
                "regression_method": req.regression_method,
                "warnings": top_warnings,
                "n_points": len(pts),
                "n_missing_tvdss": n_missing,
                "by_zone": by_zone_res,
                "active_zone": active,
                "log_reconciliation": top_log_reconciliation,
                "group_mode": effective_group_mode,
                "available_zones": available_zones,
                "available_groups": available_groups,
                "available_blocks": sorted(
                    {p["fault_block"] for p in pts if p.get("fault_block")}
                ),
                "available_pressure_systems": sorted(
                    {p["pressure_system"] for p in pts if p.get("pressure_system")}
                ),
                "fluid_system_qc": fluid_system_qc,
                "provenance": fpt_provenance,
            }
        )
    except MissingDatumError as e:
        raise HTTPException(status_code=422, detail=e.to_dict()) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("FPT analysis failed")
        raise HTTPException(status_code=500, detail=f"FPT analysis failed: {e}") from e


@router.patch(
    "/points",
    summary="Persist fluid phase / test quality / zone assignments for pressure points",
)
def fpt_patch_points(project_id: int, req: FPTPointsPatchRequest) -> Dict[str, Any]:
    """Persist fluid phase, test quality, zone, or TVDSS overrides for pressure points."""
    if not req.updates:
        return {"updated": 0}
    try:
        by_well: Dict[str, List[Dict[str, Any]]] = {}
        for u in req.updates:
            fields = u.fields or [
                f
                for f in ("fluid_type", "test_quality", "zone", "tvdss")
                if getattr(u, f) is not None
            ]
            payload: Dict[str, Any] = {"test_id": u.test_id}
            for f in fields:
                if f in ("fluid_type", "test_quality", "zone", "tvdss"):
                    payload[f] = getattr(u, f)
            by_well.setdefault(u.well_name, []).append(payload)

        updated = 0
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            for wn, ups in by_well.items():
                well = proj.get_well(resolve_db_well_name(project_id, wn))
                updated += well.update_pressure_test_interpretations(ups)
        for wn in by_well:
            invalidate_well_cache(project_id=project_id, well_name=wn)
        return {"updated": updated, "wells": sorted(by_well.keys())}
    except MissingDatumError as e:
        raise HTTPException(status_code=422, detail=e.to_dict()) from e
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to update FPT points: {e}"
        ) from e


@router.post(
    "/apply-contacts",
    summary="Write estimated contacts (TVDSS) into each well's fluid contacts (converted to MD)",
)
def fpt_apply_contacts(project_id: int, req: FPTApplyContactsRequest) -> Dict[str, Any]:
    """Convert estimated TVDSS pressure contacts to measured depth (MD) and persist to well contacts.

    Water-gradient intersections (``FWL``, or legacy ``OWC``/``GWC`` keys) are written as
    ``req.owc_name`` (default ``"FWL"``) so FPT never silently equates FWL to log OWC/GWC.
    """
    contacts = {
        (req.owc_name if k.upper() in ("FWL", "OWC", "GWC") else k.upper()): float(v)
        for k, v in (req.contacts or {}).items()
        if v is not None and np.isfinite(float(v))
    }
    if not contacts:
        raise HTTPException(status_code=400, detail="No valid contact depths supplied.")
    allowed = {str(w).strip() for w in (req.well_names or []) if str(w).strip()}
    results: List[Dict[str, Any]] = []
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            names = [w for w in proj.get_well_names() if not allowed or w in allowed]
            for wn in names:
                well = proj.get_well(resolve_db_well_name(project_id, wn))
                try:
                    surveys_df = well.get_well_surveys()
                except Exception:
                    surveys_df = None
                wdf = _get_merged_dataframe_sync(project_id, wn)
                if wdf is None or wdf.empty or "DEPTH" not in wdf.columns:
                    results.append(
                        {"well_name": wn, "written": {}, "skipped": "no depth data"}
                    )
                    continue
                md = np.sort(
                    pd.to_numeric(wdf["DEPTH"], errors="coerce").dropna().unique()
                )
                tvd = _resolve_well_tvd_array(md, wdf, surveys_df)
                ok = np.isfinite(tvd)
                if ok.sum() < 2:
                    results.append(
                        {"well_name": wn, "written": {}, "skipped": "no TVD/TVDSS"}
                    )
                    continue
                md_ok, tvd_ok = md[ok], tvd[ok]
                if len(tvd_ok) > 0 and len(md_ok) > 0:
                    med_tvd = float(np.median(tvd_ok))
                    med_md = float(np.median(md_ok))
                    if med_md > 0 and med_tvd > 0 and 2.5 < (med_tvd / med_md) < 3.8:
                        tvd_ok = tvd_ok * 0.3048
                # Keep monotonic TVDSS branch for inversion (ignore horizontal / up-dip sections)
                mono = np.concatenate(
                    [[True], np.diff(np.maximum.accumulate(tvd_ok)) > 1e-6]
                )
                md_ok, tvd_ok = md_ok[mono], tvd_ok[mono]
                written: Dict[str, float] = {}
                written_tvdss: Dict[str, float] = {}
                outside: List[str] = []
                payload = []
                target_zones = [
                    str(z_tag).strip()
                    for z_tag in (req.zones or [])
                    if str(z_tag).strip()
                    and str(z_tag).strip().lower() not in ("all", "unzoned")
                ]
                group_suffix = (
                    f" ({req.group_name.strip()})"
                    if req.group_name and req.group_name.strip()
                    else ""
                )
                fb_tag = (
                    req.fault_block.strip()
                    if req.fault_block and req.fault_block.strip()
                    else None
                )
                for name, z in contacts.items():
                    if name == "FWL":
                        remarks_str = (
                            f"Formation Pressure Test FWL (Pc = 0 datum{group_suffix}; "
                            f"log OWC/GWC may lie shallower in poor rock quality)"
                        )
                    elif name in ("OWC", "GWC"):
                        remarks_str = (
                            f"Formation Pressure Test gradient intersection{group_suffix} "
                            f"(explicitly written as {name} from FPT FWL — verify capillary entry height)"
                        )
                    else:
                        remarks_str = f"Formation Pressure Test gradient intersection{group_suffix}"
                    if tvd_ok[0] <= z <= tvd_ok[-1]:
                        md_c = float(np.interp(z, tvd_ok, md_ok))
                        if target_zones:
                            for z_tag in target_zones:
                                label_key = f"{z_tag} - {name}"
                                payload.append(
                                    {
                                        "name": label_key,
                                        "depth": round(
                                            md_c, 3
                                        ),  # MDDF – stored for well-log depth reference
                                        "tvdss": round(
                                            z, 3
                                        ),  # TVDss – the authoritative contact depth
                                        "zone": z_tag,
                                        "contact_type": name,
                                        "fault_block": fb_tag,
                                        "source": "FPT Analysis",
                                        "remarks": remarks_str,
                                    }
                                )
                                written[label_key] = round(md_c, 3)
                                written_tvdss[label_key] = round(z, 3)
                        else:
                            payload.append(
                                {
                                    "name": name,
                                    "depth": round(
                                        md_c, 3
                                    ),  # MDDF – stored for well-log depth reference
                                    "tvdss": round(
                                        z, 3
                                    ),  # TVDss – the authoritative contact depth
                                    "contact_type": name,
                                    "fault_block": fb_tag,
                                    "source": "FPT Analysis",
                                    "remarks": remarks_str,
                                }
                            )
                            written[name] = round(md_c, 3)
                            written_tvdss[name] = round(z, 3)
                    else:
                        outside.append(name)
                if payload:
                    well.add_fluid_contacts(payload, replace=False)
                results.append(
                    {
                        "well_name": wn,
                        "written_md_m": written,
                        "written_tvdss_m": written_tvdss,
                        "written": written,  # kept for backward-compat
                        "outside_range": outside,
                        "tvdss_range": [float(tvd_ok[0]), float(tvd_ok[-1])],
                    }
                )
        for r in results:
            if r.get("written"):
                invalidate_well_cache(project_id=project_id, well_name=r["well_name"])
        return _sanitize_for_json(
            {
                "contacts_tvdss_m": contacts,
                "wells": results,
                "n_wells_written": sum(1 for r in results if r.get("written")),
            }
        )
    except MissingDatumError as e:
        raise HTTPException(status_code=422, detail=e.to_dict()) from e
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to apply contacts: {e}"
        ) from e
