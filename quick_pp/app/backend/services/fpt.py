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
from quick_pp.app.backend.services.workspace import _resolve_well_tvd_array
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import objects as db_objects
from quick_pp.fluid_type import (
    FLUID_PHASES,
    FormationPressureAnalyzer,
    density_to_gradient,
    gradient_to_density,
)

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


class FPTAnalysisRequest(BaseModel):
    """Request payload for formation pressure gradient regression and contact estimation."""

    well_names: Optional[List[str]] = None
    zones: Optional[List[str]] = None
    active_zone: Optional[str] = None
    group_by_zone: bool = True
    pressure_unit: Literal["psi", "bar", "kPa"] = "psi"
    depth_unit: Literal["m", "ft"] = "m"
    regression_method: Literal["ols", "huber", "ransac"] = "ols"
    manual_overrides: Optional[Dict[str, ManualGradientOverride]] = None
    overrides_by_zone: Optional[Dict[str, Dict[str, ManualGradientOverride]]] = None
    point_overrides: Optional[Dict[str, PointOverride]] = None
    allowed_fluids: Optional[List[Literal["GAS", "OIL", "WATER"]]] = None
    auto_classify: Optional[AutoClassifyOptions] = None
    n_simulations: int = Field(2000, ge=0, le=20000)
    ref_water_gradient: Optional[float] = None
    datum_tvdss: Optional[float] = None
    datum_pressure: Optional[float] = None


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
    """Request payload for writing estimated TVDSS fluid contacts to well fluid contact tables."""

    contacts: Dict[str, float] = Field(
        ..., description="Contact TVDSS in metres keyed by type (GOC, OWC, GWC)"
    )
    well_names: Optional[List[str]] = None
    owc_name: Literal["FWL", "OWC"] = "FWL"


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
def _zone_for_md(md: float, tops: List[Dict[str, Any]]) -> str:
    zone = ""
    for t in tops:
        if t["depth"] <= md + 1e-6:
            zone = t["name"]
        else:
            break
    return zone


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
                        {"name": str(r["name"]).strip(), "depth": float(r["depth"])}
                        for _, r in tops_df.iterrows()
                        if pd.notna(r.get("depth")) and str(r.get("name") or "").strip()
                    ],
                    key=lambda t: t["depth"],
                )
            except Exception:
                tops = []

            md_arr = pd.to_numeric(ptdf["depth"], errors="coerce").to_numpy(dtype=float)
            try:
                well_df = _get_merged_dataframe_sync(project_id, wn)
            except Exception:
                well_df = None
            try:
                tvd_arr = _resolve_well_tvd_array(md_arr, well_df, surveys_df)
            except Exception:
                tvd_arr = np.full(len(md_arr), np.nan)

            w_uom = (
                getattr(well, "depth_uom", None)
                or getattr(getattr(well, "_orm_well", None), "depth_uom", None)
                or "m"
            )
            is_well_ft = isinstance(w_uom, str) and w_uom.strip().lower() in (
                "ft",
                "feet",
            )

            for i, row in enumerate(ptdf.to_dict(orient="records")):
                override = row.get("tvdss")
                if override is not None and np.isfinite(float(override)):
                    tvdss, src = float(override), "override"
                elif i < len(tvd_arr) and np.isfinite(tvd_arr[i]):
                    tvdss, src = float(tvd_arr[i]), "computed"
                else:
                    tvdss, src = None, "missing"
                md = float(row["depth"])

                # Storage contract: psi & metres. Normalize MD and TVDSS to metres.
                # 1. If well is explicitly imperial (depth_uom = ft):
                if is_well_ft and md > 1000:
                    md *= 0.3048
                    if tvdss is not None:
                        tvdss *= 0.3048

                # 2. Physics & unit mismatch check: TVDSS <= MD.
                # If TVDSS is ~3.28x MD (or MD is ~3.28x TVDSS), one is in feet and one in metres.
                if tvdss is not None and md > 0:
                    ratio = tvdss / md
                    if 2.5 < ratio < 3.8:  # TVDSS in ft, MD in m
                        tvdss *= 0.3048
                    elif 0.27 < ratio < 0.37 and md > 3500:  # MD in ft, TVDSS in m
                        md *= 0.3048

                z_name, z_src = _resolve_fpt_point_zone(
                    md, row.get("zone"), well_df, tops
                )
                points.append(
                    {
                        "id": int(row["test_id"]),
                        "well_name": wn,
                        "md": md,
                        "tvdss": tvdss,
                        "tvdss_source": src,
                        "pressure": float(row["pressure"]),
                        "mobility": row.get("mobility"),
                        "permeability": row.get("permeability"),
                        "temperature": row.get("temperature"),
                        "fluid_type": row.get("fluid_type") or "UNASSIGNED",
                        "test_quality": row.get("test_quality") or "VALID",
                        "zone": z_name,
                        "zone_source": z_src,
                        "remarks": row.get("remarks") or "",
                    }
                )
    return points


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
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
                "units": {"pressure": "psi", "depth": "m"},
            }
        )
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
    for k, v in overrides_by_zone.items():
        if k:
            k_clean = k.strip().upper()
            if k_clean in z_clean or z_clean in k_clean:
                return v
    return None


def _analyze_subset(
    pts_sub: List[Dict[str, Any]],
    req: FPTAnalysisRequest,
    overrides: Optional[Dict[str, ManualGradientOverride]] = None,
) -> Dict[str, Any]:
    """Fit gradients, contacts and excess pressure for a subset of points (e.g. one zone)."""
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
    )

    allowed_fluids = req.allowed_fluids
    if req.auto_classify is not None:
        ac = req.auto_classify
        fpa.auto_classify_points(
            min_mobility=ac.min_mobility,
            ransac_residual_threshold=ac.ransac_residual_threshold,
            assign_unassigned=ac.assign_unassigned,
            allowed_fluids=ac.allowed_fluids or allowed_fluids,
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
    fpa.fit_all(
        method=req.regression_method, overrides=ov_dict, allowed_fluids=allowed_fluids
    )
    contacts = fpa.estimate_contacts(
        n_simulations=req.n_simulations, allowed_fluids=allowed_fluids
    )
    excess = fpa.calculate_excess_pressure(
        req.ref_water_gradient, req.datum_tvdss, req.datum_pressure
    )
    m_ref, z0, p0 = fpa.reference_line(
        req.ref_water_gradient, req.datum_tvdss, req.datum_pressure
    )

    # Trend lines spanning data and contacts (+ 8% padding)
    z_valid = fpa.df["TVDSS"].dropna()
    z_list = list(z_valid.to_numpy()) + [c.tvdss_p50 for c in contacts.values()]
    z_list += [g.tvdss_range[0] for g in fpa.gradients.values()]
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

    warnings = list(fpa.warnings)
    for g in fpa.gradients.values():
        warnings.extend(g.warnings)
    for c in contacts.values():
        warnings.extend(f"{c.contact_type}: {w}" for w in c.warnings)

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
        "excess": excess,
        "n_points": len(pts_sub),
    }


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
        if not pts:
            raise ValueError(
                "No formation pressure points found for the selected wells / zones."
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
        if req.group_by_zone:
            # Group points by zone (or 'Unzoned' if empty)
            zone_pts_map: Dict[str, List[Dict[str, Any]]] = {}
            for p in pts:
                z_name = (
                    p["zone"].strip()
                    if (p.get("zone") and str(p["zone"]).strip())
                    else "Unzoned"
                )
                zone_pts_map.setdefault(z_name, []).append(p)

            for z_name, z_pts in zone_pts_map.items():
                z_ov = (
                    _find_zone_override(req.overrides_by_zone, z_name)
                    or req.manual_overrides
                )
                sub_res = _analyze_subset(z_pts, req, overrides=z_ov)
                by_zone_res[z_name] = {
                    "gradients": sub_res["gradients"],
                    "contacts": sub_res["contacts"],
                    "plot_lines": sub_res["plot_lines"],
                    "reference": sub_res["reference"],
                    "warnings": sub_res["warnings"],
                    "n_points": sub_res["n_points"],
                }
                # Enrich points in this zone
                fpa_df = sub_res["fpa"].df
                fpa_grads = sub_res["fpa"].gradients
                excess = sub_res["excess"]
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
                    p["used_in_fit"] = any(
                        p["id"] in g.point_ids for g in fpa_grads.values()
                    )

            available_zones = sorted(by_zone_res.keys())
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
                elif len(available_zones) == 1:
                    active = available_zones[0]
            elif len(available_zones) == 1:
                active = available_zones[0]

            if active in by_zone_res:
                top_gradients = by_zone_res[active]["gradients"]
                top_contacts = by_zone_res[active]["contacts"]
                top_plot_lines = by_zone_res[active]["plot_lines"]
                top_reference = by_zone_res[active]["reference"]
                top_warnings = list(by_zone_res[active]["warnings"])
            else:
                # Active is "ALL" across multiple zones
                top_warnings = []
                for z_name, zr in by_zone_res.items():
                    for w in zr["warnings"]:
                        top_warnings.append(f"[{z_name}] {w}")
                # For top-level fallback, use the zone with the most points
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
                top_reference = (
                    by_zone_res[largest_z]["reference"]
                    if largest_z
                    else {
                        "gradient": 0.0,
                        "density_gcc": 1.0,
                        "datum_tvdss": 0.0,
                        "datum_pressure": 0.0,
                    }
                )
        else:
            # Fit globally across all points
            sub_res = _analyze_subset(pts, req, overrides=req.manual_overrides)
            fpa_df = sub_res["fpa"].df
            fpa_grads = sub_res["fpa"].gradients
            excess = sub_res["excess"]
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
                p["used_in_fit"] = any(
                    p["id"] in g.point_ids for g in fpa_grads.values()
                )

            top_gradients = sub_res["gradients"]
            top_contacts = sub_res["contacts"]
            top_plot_lines = sub_res["plot_lines"]
            top_reference = sub_res["reference"]
            top_warnings = list(sub_res["warnings"])
            available_zones = sorted({p["zone"] for p in pts if p.get("zone")})
            active = "ALL"

        n_missing = sum(1 for p in pts if p.get("tvdss") is None)
        if n_missing:
            top_warnings.append(
                f"{n_missing} point(s) have no TVDSS (no TVD/TVDSS curve, survey or override) and were ignored"
            )

        return _sanitize_for_json(
            {
                "points": pts,
                "gradients": top_gradients,
                "contacts": top_contacts,
                "plot_lines": top_plot_lines,
                "reference": top_reference,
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
                "available_zones": available_zones,
            }
        )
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
    """Convert estimated TVDSS fluid contacts to measured depth (MD) and persist to well contacts."""
    contacts = {
        (req.owc_name if k.upper() == "OWC" else k.upper()): float(v)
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
                for name, z in contacts.items():
                    if tvd_ok[0] <= z <= tvd_ok[-1]:
                        md_c = float(np.interp(z, tvd_ok, md_ok))
                        payload.append(
                            {
                                "name": name,
                                "depth": round(md_c, 3),   # MDDF – stored for well-log depth reference
                                "tvdss": round(z, 3),      # TVDss – the authoritative contact depth
                                "contact_type": name,
                                "source": "FPT Analysis",
                                "remarks": "Formation Pressure Test gradient intersection",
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
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to apply contacts: {e}"
        ) from e
