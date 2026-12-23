"""Domain v1 Router: Single-Well Choo (2010) SHF Cross-Check (SW_CHOO vs. SWT)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from quick_pp.app.backend.api.v1.deps import (
    AuthorizedWellContext,
    require_well_read_access,
)
from quick_pp.app.backend.services.database import _merged_data_cache
from quick_pp.app.backend.services.workspace import (
    _curve_summary_stats,
    _extract_stored_curve_units,
    _get_filtered_well_df,
    _isolated_evaluation,
    _load_well_depth_and_curve_units,
    _merge_request_fallback_curves,
    _normalize_depth_unit,
    _save_curves_to_well,
    _tvd_array_to_meters,
    _update_in_memory_well_cache,
    dataframe_to_columnar,
    resolve_db_well_name,
)
from quick_pp.app.backend.utils.auth import check_project_permission
from quick_pp.app.backend.utils.db import get_db
from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.core.errors import (
    InsufficientDataError,
    MissingDatumError,
    PhysicalBoundsError,
    TenantAccessDeniedError,
)
from quick_pp.core_analysis import estimate_choo_fwl_from_swt, sw_shf_choo
from quick_pp.database import objects as db_objects

router = APIRouter(prefix="/permeability", tags=["Permeability & Choo SHF v1"])

_SWIRR_PERM_METHODS = frozenset(
    {"timur", "tixier", "coates", "morris_biggs", "morris_biggs_modified"}
)
_TVDSS_COLS = ("TVDSS", "TVD_SS", "DEPT_TVDSS", "DEPTH_TVDSS")
_WATER_CONTACT_TYPES = frozenset({"FWL", "OWC", "GWC"})
_CHOO_SELECTIVE_COLS = (
    "PERM",
    "PHIT",
    "PHIE",
    "SWT",
    "TVDSS",
    "TVD_SS",
    "DEPT_TVDSS",
    "DEPTH_TVDSS",
    "TVD",
    "ZONES",
    "COAL_FLAG",
    "VCOAL",
    "BADHOLE",
    "BAD_HOLE",
    "BAD_HOLE_FLAG",
)


def _apply_depth_and_zone_filters(
    df: pd.DataFrame,
    *,
    min_depth: Optional[float],
    max_depth: Optional[float],
    zones: Optional[List[str]],
    tops: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Apply optional MD range and zone filters without pulling unneeded curves."""
    out = df
    if zones and any(str(z).strip() for z in zones):
        allowed = {str(z).strip().upper() for z in zones if str(z).strip()}
        row_z = _assign_row_zones(out, tops)
        z_mask = np.array(
            [str(z).strip().upper() in allowed for z in row_z], dtype=bool
        )
        out = out.loc[z_mask].copy()
    if min_depth is not None and "DEPTH" in out.columns:
        out = out.loc[pd.to_numeric(out["DEPTH"], errors="coerce") >= float(min_depth)]
    if max_depth is not None and "DEPTH" in out.columns:
        out = out.loc[pd.to_numeric(out["DEPTH"], errors="coerce") <= float(max_depth)]
    return out.reset_index(drop=True)


def _load_choo_shf_dataframe(
    ctx: AuthorizedWellContext,
    req: ChooShfCrossCheckRequest,
    well_obj: Any,
    tops: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Load only the curves required for Choo SHF instead of pivoting all 200+ well curves.

    Priority:
      1. Active isolated-evaluation context (if present).
      2. Warm in-memory merged cache (instant slice of required columns).
      3. Selective column pushdown via ``well_obj.get_data_optimized(columns=...)``
         (Parquet pushdown or SQL ``IN`` over <=15 curves instead of 200+).
      4. Merge any client-supplied live preview arrays on top.
    """
    fallback_arrays: Dict[str, Any] = {
        "PERM": req.perm_values,
        "PHIT": req.phit_values,
        "PHIE": req.phie_values,
        "SWT": req.swt_values,
        "TVDSS": req.tvdss_values,
    }
    if _isolated_evaluation.get() is not None:
        df = _get_filtered_well_df(
            ctx.project_id, ctx.well_name, req.min_depth, req.max_depth, req.zones
        )
        return _merge_request_fallback_curves(
            df, depths=req.depths, curve_arrays=fallback_arrays
        )

    cache_key = f"{ctx.project_id}_{ctx.well_name}_0.16"
    cached_entry = _merged_data_cache.get(cache_key)
    df: Optional[pd.DataFrame] = None
    if cached_entry is not None:
        _, cached_df = cached_entry
        if isinstance(cached_df, pd.DataFrame) and not cached_df.empty:
            keep = [
                c
                for c in cached_df.columns
                if str(c).upper() in ("DEPTH", "WELL_NAME", *_CHOO_SELECTIVE_COLS)
            ]
            if keep:
                df = cached_df[keep].copy()

    if df is None:
        # Only pull curves not already provided by client arrays + QC/zone flags
        needed = [
            "ZONES",
            "COAL_FLAG",
            "VCOAL",
            "BADHOLE",
            "BAD_HOLE",
            "BAD_HOLE_FLAG",
        ]
        if not req.perm_values:
            needed.append("PERM")
        if not req.phit_values:
            needed.append("PHIT")
        if not req.phie_values:
            needed.append("PHIE")
        if not req.swt_values:
            needed.append("SWT")
        if not req.tvdss_values:
            needed.extend(["TVDSS", "TVD_SS", "DEPT_TVDSS", "DEPTH_TVDSS", "TVD"])

        try:
            df = well_obj.get_data_optimized(columns=needed)
        except TypeError:
            df = well_obj.get_data_optimized()

        if (df is None or df.empty) and req.depths:
            df = pd.DataFrame({"DEPTH": pd.to_numeric(req.depths, errors="coerce")})
            df = df.dropna(subset=["DEPTH"]).reset_index(drop=True)

    if df is None or df.empty:
        # Fall back to legacy helper to raise consistent error / demo ephemeral support
        df = _get_filtered_well_df(
            ctx.project_id, ctx.well_name, req.min_depth, req.max_depth, req.zones
        )
    else:
        df = _merge_request_fallback_curves(
            df, depths=req.depths, curve_arrays=fallback_arrays
        )
        df = _apply_depth_and_zone_filters(
            df,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
            tops=tops,
        )
        return df

    return _merge_request_fallback_curves(
        df, depths=req.depths, curve_arrays=fallback_arrays
    )


class ChooShfCrossCheckRequest(BaseModel):
    """Request payload for Choo (2010) eqs. 16-23 capillary Sw cross-check against SWT."""

    min_depth: Optional[float] = Field(
        default=None, description="Optional minimum MD depth filter [m]"
    )
    max_depth: Optional[float] = Field(
        default=None, description="Optional maximum MD depth filter [m]"
    )
    zones: Optional[List[str]] = Field(
        default=None, description="Optional list of zone names to evaluate"
    )
    fwl_tvdss: Optional[float] = Field(
        default=None,
        description="Free Water Level [m TVDSS, positive downward] for single-FWL evaluation or fallback",
    )
    fwl_by_zone: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional per-zone or per-pressure-system FWL map [m TVDSS, positive downward]",
    )
    group_by_zone: bool = Field(
        default=False,
        description="When True, evaluate or estimate FWL separately per pressure system (if tagged on tops) or per zone",
    )
    estimate_fwl: bool = Field(
        default=False,
        description="When True, estimate apparent FWL by 1D bounded fit of sw_shf_choo to SWT holding b0 fixed",
    )
    b0: float = Field(
        default=0.4,
        gt=0.0,
        le=1.0,
        description="Choo (2010) clean-rock desaturation exponent b0 (paper range 0.3-0.5)",
    )
    gw: float = Field(
        default=1.0,
        gt=0.5,
        le=1.5,
        description="Formation water density [g/cm3]",
    )
    ghc: float = Field(
        default=0.75,
        gt=0.01,
        lt=1.5,
        description="Hydrocarbon density [g/cm3] (must be < gw)",
    )
    ift: float = Field(
        default=30.0,
        gt=0.0,
        le=100.0,
        description="Reservoir interfacial tension [dyne/cm]",
    )
    theta: float = Field(
        default=0.0,
        ge=0.0,
        lt=90.0,
        description="Reservoir contact angle [degrees] (< 90 for water-wet rock)",
    )
    perm_method: Optional[str] = Field(
        default=None,
        description="Active permeability method name (used to warn on Swirr circularity for non-Choo models)",
    )
    depths: Optional[List[Optional[float]]] = Field(
        default=None, description="Optional client-side DEPTH array [m]"
    )
    perm_values: Optional[List[Optional[float]]] = Field(
        default=None, description="Optional client-side PERM array [mD]"
    )
    phit_values: Optional[List[Optional[float]]] = Field(
        default=None, description="Optional client-side PHIT array [v/v]"
    )
    phie_values: Optional[List[Optional[float]]] = Field(
        default=None, description="Optional client-side PHIE array [v/v]"
    )
    swt_values: Optional[List[Optional[float]]] = Field(
        default=None, description="Optional client-side SWT array [v/v]"
    )
    tvdss_values: Optional[List[Optional[float]]] = Field(
        default=None, description="Optional client-side TVDSS array [m]"
    )
    save: bool = Field(
        default=False,
        description="When True, persist SW_CHOO curve to well data (never overwrites SWT or SW_SHF)",
    )


def _extract_kb_elev_m(
    header_data: Dict[str, Any], depth_unit: Optional[str]
) -> Optional[float]:
    """Extract KB/DFE elevation in meters from well header metadata, if explicitly present."""
    for key in ("kb_elev_m", "kb_m", "dfe_m", "kb_elev", "kb", "dfe", "eref"):
        raw = header_data.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(val):
            continue
        if key.endswith("_m"):
            return val
        return val * 0.3048 if depth_unit == "ft" else val
    return None


def _resolve_strict_tvdss_m(
    df: pd.DataFrame,
    *,
    depth_unit: Optional[str],
    curve_units: Dict[str, str],
    header_data: Dict[str, Any],
    survey_df: Optional[pd.DataFrame],
) -> Tuple[np.ndarray, str]:
    """Resolve positive-down TVDSS [m] strictly from TVDSS curve or TVD/survey + KB datum.

    Raises MissingDatumError rather than silently substituting MD.
    """
    for col in _TVDSS_COLS:
        if col in df.columns:
            raw = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(raw).any():
                tvdss_m, _ = _tvd_array_to_meters(
                    raw,
                    tvd_unit=curve_units.get(col.upper()),
                    well_depth_unit=depth_unit,
                    is_subsea=True,
                )
                return tvdss_m, col

    kb_m = _extract_kb_elev_m(header_data, depth_unit)
    if kb_m is not None and "TVD" in df.columns:
        raw_tvd = pd.to_numeric(df["TVD"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(raw_tvd).any():
            tvd_m, _ = _tvd_array_to_meters(
                raw_tvd,
                tvd_unit=curve_units.get("TVD"),
                well_depth_unit=depth_unit,
                is_subsea=False,
            )
            return tvd_m - kb_m, "TVD-KB"

    if kb_m is not None and survey_df is not None and not survey_df.empty:
        cols_upper = {str(c).upper(): c for c in survey_df.columns}
        if "MD" in cols_upper and "INC" in cols_upper and "AZIM" in cols_upper:
            from quick_pp.core.trajectory import minimum_curvature

            s_md = pd.to_numeric(survey_df[cols_upper["MD"]], errors="coerce").to_numpy(
                dtype=float
            )
            s_inc = pd.to_numeric(
                survey_df[cols_upper["INC"]], errors="coerce"
            ).to_numpy(dtype=float)
            s_azi = pd.to_numeric(
                survey_df[cols_upper["AZIM"]], errors="coerce"
            ).to_numpy(dtype=float)
            ok = np.isfinite(s_md) & np.isfinite(s_inc) & np.isfinite(s_azi)
            if int(np.sum(ok)) >= 2:
                order = np.argsort(s_md[ok])
                md_s, inc_s, azi_s = s_md[ok][order], s_inc[ok][order], s_azi[ok][order]
                traj = minimum_curvature(md_s, inc_s, azi_s)
                tvd_sorted = np.asarray(traj["tvd"], dtype=float)
                depth_md = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                interp_tvd = np.interp(
                    depth_md, md_s, tvd_sorted, left=np.nan, right=np.nan
                )
                tvd_m, _ = _tvd_array_to_meters(
                    interp_tvd, well_depth_unit=depth_unit, is_subsea=False
                )
                return tvd_m - kb_m, "SURVEY_TVD-KB"

    raise MissingDatumError(
        "Choo SHF requires true vertical depth subsea (TVDSS). Load a TVDSS curve, "
        "or provide a TVD curve / directional survey with a KB/DFE elevation datum; "
        "measured depth (MD) is never substituted silently."
    )


def _assign_row_zones(df: pd.DataFrame, tops: List[Dict[str, Any]]) -> np.ndarray:
    """Assign each row a zone string from df['ZONES'] or sorted well tops."""
    n = len(df)
    if "ZONES" in df.columns:
        raw_z = df["ZONES"].fillna("").astype(str).str.strip().to_numpy()
        if any(bool(v) and v.upper() != "ALL" for v in raw_z):
            return raw_z

    valid_tops = []
    for t in tops:
        name = str(t.get("name") or "").strip()
        try:
            depth_v = float(t.get("depth"))
        except (TypeError, ValueError):
            continue
        if name and np.isfinite(depth_v):
            valid_tops.append((depth_v, name))
    if not valid_tops:
        return np.full(n, "ALL", dtype=object)

    valid_tops.sort(key=lambda item: item[0])
    top_depths = np.array([d for d, _ in valid_tops], dtype=float)
    top_names = [nm for _, nm in valid_tops]
    md = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
    idx = np.searchsorted(top_depths, md, side="right") - 1
    out = np.full(n, "", dtype=object)
    for i, ti in enumerate(idx):
        if ti >= 0 and np.isfinite(md[i]):
            out[i] = top_names[int(ti)]
    return out


def _compute_sw_parity_metrics(
    sw_choo: np.ndarray, swt: np.ndarray, eval_mask: np.ndarray
) -> Dict[str, Any]:
    """Compute SW_CHOO vs SWT residual metrics on valid reservoir rows."""
    ok = (
        eval_mask
        & np.isfinite(sw_choo)
        & np.isfinite(swt)
        & (swt >= 0.0)
        & (swt <= 1.0)
    )
    count = int(np.sum(ok))
    if count == 0:
        return {
            "count": 0,
            "rmse": None,
            "mae": None,
            "bias": None,
            "r2": None,
            "within_10su_pct": None,
            "basis": "total",
            "sw_curve": "SWT",
        }
    pred = sw_choo[ok]
    obs = swt[ok]
    diff = pred - obs
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))
    within_10 = float(100.0 * np.mean(np.abs(diff) <= 0.10))
    r2: Optional[float] = None
    if count > 1:
        ss_tot = float(np.sum((obs - np.mean(obs)) ** 2))
        if ss_tot > 1e-12:
            r2 = round(float(1.0 - float(np.sum(diff**2)) / ss_tot), 4)
    return {
        "count": count,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "bias": round(bias, 4),
        "r2": r2,
        "within_10su_pct": round(within_10, 1),
        "basis": "total",
        "sw_curve": "SWT",
    }


def _match_contact_fwl(
    contacts: List[Dict[str, Any]],
    group_name: str,
    member_zones: List[str],
) -> Optional[float]:
    """Find a stored FWL/OWC/GWC contact [m TVDSS] matching the group, or single well contact."""
    water_contacts: List[Tuple[str, str, float]] = []
    for c in contacts:
        ctype = str(c.get("contact_type") or c.get("type") or "").strip().upper()
        cname = str(c.get("name") or "").strip()
        czone = str(c.get("zone") or "").strip().upper()
        if ctype not in _WATER_CONTACT_TYPES and not any(
            tok in cname.upper() for tok in ("FWL", "OWC", "GWC")
        ):
            continue
        raw_d = c.get("tvdss")
        if raw_d is None or (isinstance(raw_d, float) and not np.isfinite(raw_d)):
            continue
        try:
            d_val = float(raw_d)
        except (TypeError, ValueError):
            continue
        if np.isfinite(d_val):
            water_contacts.append((cname.upper(), czone, abs(d_val)))
    if not water_contacts:
        return None

    targets = {group_name.upper(), *(z.upper() for z in member_zones)}
    for cname_up, czone_up, d_val in water_contacts:
        if (czone_up and czone_up in targets) or any(
            t and t in cname_up for t in targets
        ):
            return d_val
    if len(water_contacts) == 1:
        return water_contacts[0][2]
    return None


@router.post(
    "/projects/{project_id}/wells/{well_name}/choo-shf",
    summary="Evaluate Choo (2010) dual-water SHF cross-check against SWT",
    operation_id="evaluate_choo_shf_crosscheck_v1",
)
def evaluate_choo_shf_crosscheck_v1(
    req: ChooShfCrossCheckRequest,
    ctx: AuthorizedWellContext = Depends(require_well_read_access),
) -> Dict[str, Any]:
    """Compute resistivity-independent SW_CHOO (Choo 2010 eqs. 16-23) and compare against SWT."""
    if req.save:
        with get_db() as session:
            try:
                check_project_permission(
                    session, ctx.user, ctx.project_id, min_role="editor"
                )
            except HTTPException as exc:
                if exc.status_code == 403:
                    raise TenantAccessDeniedError(
                        str(exc.detail),
                        context={
                            "project_id": ctx.project_id,
                            "required_role": "editor",
                        },
                    ) from exc
                raise

    if req.gw <= req.ghc:
        raise PhysicalBoundsError(
            "Water density (gw) must exceed hydrocarbon density (ghc) for buoyancy.",
            context={"gw": req.gw, "ghc": req.ghc},
        )

    depth_unit, stored_units = _load_well_depth_and_curve_units(
        ctx.project_id, ctx.well_name
    )
    header_data: Dict[str, Any] = {}
    tops: List[Dict[str, Any]] = []
    contacts: List[Dict[str, Any]] = []
    survey_df: Optional[pd.DataFrame] = None
    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=ctx.project_id)
        db_wname = resolve_db_well_name(ctx.project_id, ctx.well_name)
        well_obj = proj.get_well(db_wname)
        orm_well = getattr(well_obj, "_orm_well", None)
        if orm_well is not None and isinstance(orm_well.header_data, dict):
            header_data = dict(orm_well.header_data)
            if depth_unit is None:
                depth_unit = _normalize_depth_unit(
                    orm_well.depth_uom
                    or header_data.get("depth_unit")
                    or header_data.get("datum_unit")
                )
        if hasattr(well_obj, "get_formation_tops"):
            tops_df = well_obj.get_formation_tops()
            if tops_df is not None and not tops_df.empty:
                tops = tops_df.to_dict(orient="records")
        if hasattr(well_obj, "get_fluid_contacts"):
            contacts_df = well_obj.get_fluid_contacts()
            if contacts_df is not None and not contacts_df.empty:
                contacts = contacts_df.to_dict(orient="records")
        if hasattr(well_obj, "get_well_surveys"):
            survey_df = well_obj.get_well_surveys()

        df = _load_choo_shf_dataframe(ctx, req, well_obj, tops)

    if (
        "PERM" not in df.columns
        or not pd.to_numeric(df["PERM"], errors="coerce").notna().any()
    ):
        raise InsufficientDataError(
            "PERM curve is required for Choo SHF cross-check. Compute permeability first."
        )
    if (
        "PHIT" not in df.columns
        or not pd.to_numeric(df["PHIT"], errors="coerce").notna().any()
    ):
        raise InsufficientDataError(
            "PHIT curve is required for Choo SHF cross-check. Compute total porosity first."
        )

    merged_units = {**_extract_stored_curve_units(header_data), **stored_units}
    tvdss_m, tvdss_source = _resolve_strict_tvdss_m(
        df,
        depth_unit=depth_unit,
        curve_units=merged_units,
        header_data=header_data,
        survey_df=survey_df,
    )

    perm_arr = pd.to_numeric(df["PERM"], errors="coerce").to_numpy(dtype=float)
    phit_arr = pd.to_numeric(df["PHIT"], errors="coerce").to_numpy(dtype=float)
    phie_arr = (
        pd.to_numeric(df["PHIE"], errors="coerce").to_numpy(dtype=float)
        if "PHIE" in df.columns
        else phit_arr.copy()
    )
    swt_arr = (
        pd.to_numeric(df["SWT"], errors="coerce").to_numpy(dtype=float)
        if "SWT" in df.columns
        else np.full(len(df), np.nan, dtype=float)
    )
    has_swt = bool(np.isfinite(swt_arr).any())

    warnings: List[str] = []
    if "PHIE" not in df.columns:
        warnings.append(
            "PHIE curve not found; assuming clean rock (PHIE = PHIT, Swb = 0.001)."
        )
    if not has_swt:
        if req.estimate_fwl:
            raise InsufficientDataError(
                "SWT (total water saturation) curve is required to estimate FWL. "
                "Compute Saturation (Step 4) first, or enter a fixed FWL."
            )
        warnings.append(
            "SWT curve not found — computing SW_CHOO preview without SWT parity metrics."
        )
    if str(req.perm_method or "").strip().lower() in _SWIRR_PERM_METHODS:
        warnings.append(
            f"Active permeability model ({req.perm_method}) depends on Swirr — "
            "cross-check against SWT is partially circular unless Swirr is independent (e.g. NMR/SCAL). "
            "Choo permeability is Sw-independent."
        )

    # Check for stacked gas cap + oil rim contacts in the active TVDSS span
    finite_z = tvdss_m[np.isfinite(tvdss_m)]
    if finite_z.size > 0 and contacts:
        has_goc = any(
            str(c.get("contact_type") or c.get("type") or "").upper() == "GOC"
            for c in contacts
        )
        has_owc = any(
            str(c.get("contact_type") or c.get("type") or "").upper() in ("OWC", "FWL")
            for c in contacts
        )
        if has_goc and has_owc:
            warnings.append(
                "Well has both GOC and OWC/FWL contacts — this single-fluid cross-check uses one (gw, ghc) pair; "
                "use Multi-Well SHF for coupled gas-cap + oil-rim buoyancy."
            )

    coal_mask = np.zeros(len(df), dtype=bool)
    for col in ("COAL_FLAG", "VCOAL"):
        if col in df.columns:
            coal_mask |= (
                pd.to_numeric(df[col], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
                >= 0.5
            )
    bh_col = next(
        (c for c in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG") if c in df.columns),
        None,
    )
    bh_mask = (
        pd.to_numeric(df[bh_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        >= 0.5
        if bh_col
        else np.zeros(len(df), dtype=bool)
    )
    quality_mask = (~coal_mask) & (~bh_mask)

    row_zones = _assign_row_zones(df, tops)
    zone_to_system: Dict[str, str] = {}
    for t in tops:
        zname = str(t.get("name") or "").strip()
        psys = str(t.get("pressure_system") or "").strip()
        if zname and psys:
            zone_to_system[zname] = psys

    active_zones = sorted({str(z) for z in row_zones if str(z) and str(z) != "ALL"})
    active_systems = sorted(
        {zone_to_system[z] for z in active_zones if z in zone_to_system}
    )

    group_mode: Literal["single", "pressure_system", "zone"] = "single"
    row_groups = np.full(len(df), "ALL", dtype=object)
    group_members: Dict[str, List[str]] = {"ALL": active_zones}

    if req.group_by_zone and active_zones:
        if active_systems:
            group_mode = "pressure_system"
            group_members = {}
            for i, z in enumerate(row_zones):
                z_str = str(z)
                if not z_str or z_str == "ALL":
                    row_groups[i] = ""
                    continue
                grp = zone_to_system.get(z_str, z_str)
                row_groups[i] = grp
                group_members.setdefault(grp, [])
                if z_str not in group_members[grp]:
                    group_members[grp].append(z_str)
        else:
            group_mode = "zone"
            row_groups = row_zones.copy()
            group_members = {z: [z] for z in active_zones}
    else:
        if len(active_zones) == 1:
            row_groups = np.full(len(df), active_zones[0], dtype=object)
            group_members = {active_zones[0]: active_zones}
        elif len(active_systems) > 1:
            warnings.append(
                f"Active interval spans {len(active_systems)} pressure systems ({', '.join(active_systems)}) "
                "under one FWL — filter to one zone or enable Per-zone / system FWL."
            )
        elif (
            len(active_zones) > 1
            and len(
                [
                    c
                    for c in contacts
                    if str(c.get("contact_type") or c.get("type") or "").upper()
                    in _WATER_CONTACT_TYPES
                ]
            )
            > 1
        ):
            warnings.append(
                f"Active interval spans {len(active_zones)} zones with multiple stored water contacts — "
                "enable Per-zone / system FWL to avoid mixing compartments."
            )

    ordered_groups: List[str] = []
    for g in row_groups:
        g_str = str(g)
        if g_str and g_str not in ordered_groups:
            ordered_groups.append(g_str)
    if not ordered_groups:
        ordered_groups = ["ALL"]
        row_groups = np.full(len(df), "ALL", dtype=object)

    fwl_map_in = {
        str(k): float(v) for k, v in (req.fwl_by_zone or {}).items() if v is not None
    }
    sw_choo_arr = np.full(len(df), np.nan, dtype=float)
    fwl_by_group_out: Dict[str, Optional[float]] = {}
    group_results: List[Dict[str, Any]] = []

    for grp in ordered_groups:
        g_mask = row_groups == grp
        members = group_members.get(grp, [grp])
        contact_fwl = _match_contact_fwl(contacts, grp, members)
        g_warnings: List[str] = []
        est_info: Optional[Dict[str, Any]] = None
        fwl_val: Optional[float] = None

        if req.estimate_fwl:
            try:
                est_info = estimate_choo_fwl_from_swt(
                    perm_arr,
                    phit_arr,
                    phie_arr,
                    tvdss_m,
                    swt_arr,
                    ift=req.ift,
                    theta=req.theta,
                    gw=req.gw,
                    ghc=req.ghc,
                    b0=req.b0,
                    unit="metric",
                    mask=g_mask & quality_mask,
                )
                fwl_val = float(est_info["fwl"])
                g_warnings.extend(est_info["warnings"])
            except InsufficientDataError as exc:
                if group_mode == "single":
                    raise
                g_warnings.append(exc.detail)
                fallback_fwl = fwl_map_in.get(grp, req.fwl_tvdss)
                if fallback_fwl is not None and np.isfinite(fallback_fwl):
                    fwl_val = float(fallback_fwl)
        else:
            cand = fwl_map_in.get(grp)
            if cand is None:
                for m_z in members:
                    if m_z in fwl_map_in:
                        cand = fwl_map_in[m_z]
                        break
            if cand is None:
                cand = req.fwl_tvdss
            if cand is None or not np.isfinite(float(cand)):
                if group_mode == "single":
                    raise PhysicalBoundsError(
                        "Provide FWL (m TVDSS) or enable 'Estimate FWL from SWT'."
                    )
                g_warnings.append("No FWL provided for this compartment; skipped.")
            else:
                fwl_val = float(cand)

        fwl_by_group_out[grp] = round(fwl_val, 2) if fwl_val is not None else None
        if fwl_val is not None:
            sw_g = np.asarray(
                sw_shf_choo(
                    perm_arr[g_mask],
                    phit_arr[g_mask],
                    phie_arr[g_mask],
                    tvdss_m[g_mask],
                    fwl_val,
                    ift=req.ift,
                    theta=req.theta,
                    gw=req.gw,
                    ghc=req.ghc,
                    b0=req.b0,
                    unit="metric",
                ),
                dtype=float,
            )
            sw_choo_arr[g_mask] = sw_g

        g_metrics = _compute_sw_parity_metrics(
            sw_choo_arr, swt_arr, g_mask & quality_mask
        )
        delta_fwl = (
            round(fwl_val - contact_fwl, 2)
            if (fwl_val is not None and contact_fwl is not None)
            else None
        )
        group_results.append(
            {
                "group": grp,
                "zones": members,
                "fwl_m": round(fwl_val, 2) if fwl_val is not None else None,
                "contact_fwl_m": round(contact_fwl, 2)
                if contact_fwl is not None
                else None,
                "delta_fwl_m": delta_fwl,
                "estimated": bool(est_info is not None),
                "n_fit": est_info["n_fit"] if est_info else g_metrics["count"],
                "n_transition": est_info["n_transition"] if est_info else None,
                "poorly_constrained": bool(est_info["poorly_constrained"])
                if est_info
                else False,
                "rmse": g_metrics["rmse"],
                "mae": g_metrics["mae"],
                "bias": g_metrics["bias"],
                "warnings": g_warnings,
            }
        )

    if not np.isfinite(sw_choo_arr).any():
        raise InsufficientDataError(
            "No valid SW_CHOO values could be computed (check PERM, PHIT, PHIE, TVDSS, and FWL)."
        )

    sw_choo_s = pd.Series(sw_choo_arr, index=df.index, dtype=float)
    out_df = pd.DataFrame({"DEPTH": df["DEPTH"], "SW_CHOO": sw_choo_s})
    saved_rows = 0
    if req.save:
        save_df = out_df.loc[sw_choo_s.notna(), ["DEPTH", "SW_CHOO"]]
        saved_rows = _save_curves_to_well(
            ctx.project_id, ctx.well_name, save_df, clear_nulls=True
        )
    else:
        _update_in_memory_well_cache(
            ctx.project_id,
            ctx.well_name,
            out_df.loc[sw_choo_s.notna(), ["DEPTH", "SW_CHOO"]],
        )

    overall_metrics = _compute_sw_parity_metrics(sw_choo_arr, swt_arr, quality_mask)
    single_fwl = (
        group_results[0]["fwl_m"]
        if len(group_results) == 1
        else (
            round(float(req.fwl_tvdss), 2)
            if req.fwl_tvdss is not None and np.isfinite(req.fwl_tvdss)
            else None
        )
    )

    return sanitize_json_value(
        {
            "well_name": ctx.well_name,
            "tvdss_source": tvdss_source,
            "group_mode": group_mode,
            "fwl_used_m": single_fwl,
            "fwl_by_group_m": fwl_by_group_out,
            "group_results": group_results,
            "metrics": overall_metrics,
            "params": {
                "b0": req.b0,
                "gw": req.gw,
                "ghc": req.ghc,
                "ift": req.ift,
                "theta": req.theta,
            },
            "warnings": warnings,
            "saved": bool(req.save),
            "saved_rows": saved_rows,
            "stats": {"SW_CHOO": _curve_summary_stats(sw_choo_s)},
            **dataframe_to_columnar(out_df),
        }
    )
