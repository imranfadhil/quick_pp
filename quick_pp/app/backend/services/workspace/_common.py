"""Workspace compute submodule: _common."""

import logging
import math
import re
from contextvars import ContextVar
from dataclasses import (
    dataclass,
    field,
)
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import pandas as pd
from pydantic import Field
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from quick_pp.app.backend.services.database import (
    _ephemeral_well_headers,
    _ephemeral_wells,
    _get_merged_dataframe_sync,
    _merged_data_cache,
    _sanitize_for_json,
    filter_merged_dataframe,
    get_project_poro_sat_basis,
    get_project_summary,
    invalidate_well_cache,
    resolve_db_well_name,
    write_shared_well_cache,
)
from quick_pp.app.backend.utils.auth import is_demo_mode
from quick_pp.app.backend.utils.db import get_db
from quick_pp.basis import (
    BasisContract,
    basis_curve_names,
    get_basis_contract,
    native_saturation_basis,
    parse_explicit_basis,
    resolve_basis_cutoffs,
)
from quick_pp.config import Config
from quick_pp.database import models as db_models
from quick_pp.database import objects as db_objects
from quick_pp.las_handler import extract_las_metadata
from quick_pp.lithology.sand_silt_clay import SandSiltClay
from quick_pp.porosity import (
    density_porosity,
    rho_matrix,
)
from quick_pp.qaqc import estimate_hc_hydrogen_index
from quick_pp.rock_type import (
    calc_fzi,
    calc_r35,
    calc_rfn,
)
from quick_pp.saturation import (
    swirr_rqi,
    swirr_semilog_k,
    swirr_timur,
)
from quick_pp.utils import survey_tvd_stations

from ._schemas import (
    ShfZoneGroupSpec,
    WorkspaceCutoffsSensitivityRequest,
    WorkspaceHCCorrectionRequest,
    WorkspaceModuleParamsEntry,
    WorkspacePermeabilityRequest,
)

logger = logging.getLogger(__name__)


DRY_SILT_RHOB = float(Config.SSC_ENDPOINTS["DRY_SILT_POINT"][1])


# Canonical multi-mineral inversion logs, in solver preference order. Any subset may be
# requested via WorkspaceLithologyRequest.input_logs; the default keeps the historical
# behaviour of using every curve present in the well.
MULTI_MINERAL_DEFAULT_INPUT_LOGS: Tuple[str, ...] = (
    "GR",
    "NPHI",
    "RHOB",
    "PEF",
    "DTC",
    "POTA",
    "THOR",
    "URAN",
)


# Multi-mineral stage-2 fluid outputs are renamed so they never overwrite the Saturation
# step's curves of the same name.
MULTI_MINERAL_FLUID_QC_RENAME: Dict[str, str] = {
    "SWT": "SWT_MM",
    "BVW": "BVW_MM",
    "VWATER": "VWATER_MM",
    "VOIL": "VOIL_MM",
    "VGAS": "VGAS_MM",
}


MULTI_MINERAL_FLUID_QC_COLS: Tuple[str, ...] = tuple(
    MULTI_MINERAL_FLUID_QC_RENAME.values()
)


_ephemeral_well_configs: Dict[Tuple[int, str], Dict[str, Any]] = {}


@dataclass
class _IsolatedEvaluation:
    """Request-local data and curve updates used to chain batch preview stages."""

    project_id: int
    well_name: str
    data: pd.DataFrame
    updates: Dict[str, pd.Series] = field(default_factory=dict)


_isolated_evaluation: ContextVar[Optional[_IsolatedEvaluation]] = ContextVar(
    "isolated_well_evaluation", default=None
)


def _update_in_memory_well_cache(
    project_id: int, well_name: str, curves_df: pd.DataFrame
) -> None:
    """Update the in-memory merged DataFrame cache so chained live calculations see fresh curves immediately."""
    isolated = _isolated_evaluation.get()
    if isolated is not None:
        if (project_id, well_name) != (isolated.project_id, isolated.well_name):
            raise RuntimeError(
                "Isolated evaluation attempted to update a different well"
            )
        if curves_df.empty:
            return
        if "DEPTH" not in curves_df or curves_df["DEPTH"].duplicated().any():
            raise ValueError("Computed curve depths must be present and unique")
        indexed = isolated.data.set_index("DEPTH")
        updates = curves_df.set_index("DEPTH")
        if not updates.index.isin(indexed.index).all():
            raise ValueError("Computed curve depths do not match the evaluated well")
        for col in updates.columns:
            if col == "WELL_NAME":
                continue
            is_str_col = updates[col].dtype == object or str(
                updates[col].dtype
            ).startswith(("string", "str"))
            if col not in indexed:
                indexed[col] = (
                    pd.Series(None, index=indexed.index, dtype=object)
                    if is_str_col
                    else np.nan
                )
            elif is_str_col and indexed[col].dtype != object:
                indexed[col] = indexed[col].astype(object)
            indexed.loc[updates.index, col] = updates[col]
            prior = isolated.updates.get(
                col, pd.Series(dtype=object if is_str_col else float)
            )
            isolated.updates[col] = pd.concat(
                [prior[~prior.index.isin(updates.index)], updates[col]]
            )
        isolated.data = indexed.reset_index()
        return
    if curves_df is None or curves_df.empty or "DEPTH" not in curves_df.columns:
        return
    try:
        import time

        base_df = _get_merged_dataframe_sync(project_id, well_name)
        if not base_df.empty and "DEPTH" in base_df.columns:
            upd_cols = [
                c
                for c in curves_df.columns
                if str(c).upper() not in ("DEPTH", "WELL_NAME")
            ]
            if not upd_cols:
                return

            # Fast path when curves_df shares base_df's index or exact full-well depth grid
            if len(curves_df) == len(base_df) and np.allclose(
                curves_df["DEPTH"].to_numpy(dtype=float),
                base_df["DEPTH"].to_numpy(dtype=float),
                equal_nan=True,
            ):
                merged_mem = base_df.copy()
                for c in upd_cols:
                    merged_mem[str(c).upper()] = curves_df[c].to_numpy()
            elif curves_df.index.isin(base_df.index).all() and np.allclose(
                curves_df["DEPTH"].to_numpy(dtype=float),
                base_df.loc[curves_df.index, "DEPTH"].to_numpy(dtype=float),
                equal_nan=True,
            ):
                merged_mem = base_df.copy()
                for c in upd_cols:
                    ucol = str(c).upper()
                    is_str_c = curves_df[c].dtype == object or str(
                        curves_df[c].dtype
                    ).startswith(("string", "str"))
                    if ucol not in merged_mem.columns:
                        merged_mem[ucol] = (
                            pd.Series(None, index=merged_mem.index, dtype=object)
                            if is_str_c
                            else np.nan
                        )
                    elif is_str_c and merged_mem[ucol].dtype != object:
                        merged_mem[ucol] = merged_mem[ucol].astype(object)
                    merged_mem.loc[curves_df.index, ucol] = curves_df[c].to_numpy()
            else:
                upd = curves_df.drop(columns=["WELL_NAME"], errors="ignore").copy()
                upd.columns = [str(c).upper() for c in upd.columns]
                upd["_DEPTH_KEY"] = pd.to_numeric(upd["DEPTH"], errors="coerce").round(
                    4
                )
                upd = upd.dropna(subset=["_DEPTH_KEY"]).drop_duplicates(
                    subset=["_DEPTH_KEY"], keep="last"
                )
                upd_no_depth = upd.drop(columns=["DEPTH"], errors="ignore")
                overlap_cols = [
                    c
                    for c in upd_no_depth.columns
                    if c != "_DEPTH_KEY" and c in base_df.columns
                ]
                upd_no_depth["_IN_UPD"] = True
                base_with_key = base_df.copy()
                base_with_key["_DEPTH_KEY"] = pd.to_numeric(
                    base_with_key["DEPTH"], errors="coerce"
                ).round(4)
                merged_mem = base_with_key.drop(
                    columns=overlap_cols, errors="ignore"
                ).merge(upd_no_depth, on="_DEPTH_KEY", how="left")
                in_upd_mask = merged_mem["_IN_UPD"].fillna(False).to_numpy(dtype=bool)
                merged_mem.drop(
                    columns=["_IN_UPD", "_DEPTH_KEY"], errors="ignore", inplace=True
                )
                for c in overlap_cols:
                    if c in base_df.columns:
                        merged_mem[c] = np.where(
                            in_upd_mask,
                            merged_mem[c],
                            base_df[c],
                        )
            _merged_data_cache[f"{project_id}_{well_name}_0.16"] = (
                time.time(),
                merged_mem,
            )
            write_shared_well_cache(project_id, well_name, merged_mem)
            if (
                project_id in _ephemeral_wells
                and well_name in _ephemeral_wells[project_id]
            ):
                _ephemeral_wells[project_id][well_name]["data"] = merged_mem
    except Exception:
        pass


def _clean_perf_test_value(value: Any, is_text: bool) -> Any:
    """Return a JSON-safe DST field value (None for missing/NaN)."""
    if value is None:
        return None
    if is_text:
        s = str(value).strip()
        return s if s and s.lower() not in ("nan", "none") else None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _save_curves_to_well(
    project_id: int, well_name: str, curves_df: pd.DataFrame, clear_nulls: bool = False
) -> int:
    """Persist a DataFrame containing DEPTH and one or more computed curve columns to the database."""
    if curves_df is None or curves_df.empty or "DEPTH" not in curves_df.columns:
        return 0
    df_to_save = curves_df.copy()
    db_well_name = resolve_db_well_name(project_id, well_name)
    df_to_save["WELL_NAME"] = db_well_name

    _update_in_memory_well_cache(project_id, well_name, df_to_save)

    if is_demo_mode():
        return len(df_to_save)

    cache_key = f"{project_id}_{well_name}_0.16"
    cached_entry = _merged_data_cache.get(cache_key)
    preserved_mem_df = cached_entry[1].copy() if cached_entry is not None else None

    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=project_id)
        proj.update_data(df_to_save, group_by="WELL_NAME", clear_nulls=clear_nulls)
        proj.save()

    invalidate_well_cache(project_id=project_id, well_name=well_name)
    _update_in_memory_well_cache(
        project_id,
        well_name,
        preserved_mem_df if preserved_mem_df is not None else df_to_save,
    )
    return len(df_to_save)


def _get_filtered_well_df(
    project_id: int,
    well_name: str,
    min_depth: Optional[float] = None,
    max_depth: Optional[float] = None,
    zones: Optional[List[str]] = None,
    tolerance: float = 0.16,
) -> pd.DataFrame:
    """Fetch cached merged well DataFrame and apply optional depth/zone filters."""
    isolated = _isolated_evaluation.get()
    if isolated is not None:
        if (project_id, well_name) != (isolated.project_id, isolated.well_name):
            raise RuntimeError("Isolated evaluation attempted to read a different well")
        merged = isolated.data.copy()
    else:
        merged = _get_merged_dataframe_sync(project_id, well_name, tolerance=tolerance)
    if merged.empty:
        raise ValueError(
            f"No data found for well '{well_name}' in project {project_id}"
        )
    if (
        zones
        and any(str(zone).strip() for zone in zones)
        and "ZONES" not in merged.columns
    ):
        raise ValueError(
            f"Cannot filter well '{well_name}' by zone: no zone data or formation tops are available"
        )
    filtered = filter_merged_dataframe(
        merged, min_depth=min_depth, max_depth=max_depth, zones=zones
    )
    if filtered.empty:
        raise ValueError(
            f"No data rows remain for well '{well_name}' after applying depth/zone filters"
        )
    return Config.canonicalize_dataframe(filtered)


def _curve_summary_stats(
    series: pd.Series, depths: Optional[pd.Series] = None
) -> Dict[str, Optional[float]]:
    """Return compact summary statistics (top, bottom, min, max, mean, std, p10, p50, p90, valid_count) for a numeric Series."""
    s_num = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid_mask = s_num.notna()
    s = s_num[valid_mask]
    if s.empty:
        return {
            "count": 0,
            "top": None,
            "bottom": None,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "p10": None,
            "p50": None,
            "p90": None,
        }
    top_val: Optional[float] = None
    bottom_val: Optional[float] = None
    if depths is not None:
        d_num = pd.to_numeric(depths, errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        d_valid = d_num[valid_mask & d_num.notna()]
        if not d_valid.empty:
            top_val = round(float(d_valid.min()), 4)
            bottom_val = round(float(d_valid.max()), 4)
    return {
        "count": int(len(s)),
        "top": top_val,
        "bottom": bottom_val,
        "min": round(float(s.min()), 6),
        "max": round(float(s.max()), 6),
        "mean": round(float(s.mean()), 6),
        "std": round(float(s.std()), 6) if len(s) > 1 else 0.0,
        "p10": round(float(np.percentile(s, 10)), 6),
        "p50": round(float(np.percentile(s, 50)), 6),
        "p90": round(float(np.percentile(s, 90)), 6),
    }


_ENHANCED_LOG_ALIASES = {"GR": "GR_ENH", "NPHI": "NPHI_ENH", "RHOB": "RHOB_ENH"}


_HC_LOG_ALIASES = {"NPHI": "NPHI_HC", "RHOB": "RHOB_HC"}


def _resolve_log_column(
    df: pd.DataFrame,
    name: str,
    use_hc_corrected: bool = False,
    use_enhanced: bool = False,
    use_imputed: bool = False,
) -> Optional[str]:
    """Resolve the physical column backing a canonical log mnemonic.

    Prefers the hydrocarbon-corrected curve, then the resolution-enhanced curve, then
    optional Step-2 imputed ``*_IMP`` curve (unless ``_apply_qc_weighted_inputs`` has
    already folded ``*_IMP`` together with ``*_NORM``/``*_ENV_CORR`` into the canonical
    column), then the raw mnemonic.
    """
    name = name.upper()
    if use_hc_corrected:
        corrected = _HC_LOG_ALIASES.get(name)
        if corrected and corrected in df.columns and df[corrected].notna().any():
            return corrected
    if use_enhanced:
        enhanced = _ENHANCED_LOG_ALIASES.get(name)
        if enhanced and enhanced in df.columns and df[enhanced].notna().any():
            return enhanced
    if use_imputed:
        imputed_applied = {
            str(c).upper()
            for c in (getattr(df, "attrs", {}) or {}).get("imputed_inputs", [])
        }
        if name not in imputed_applied:
            imp_col = f"{name}_IMP"
            if (
                imp_col in df.columns
                and pd.to_numeric(df[imp_col], errors="coerce").notna().any()
            ):
                return imp_col
    if name in df.columns and pd.to_numeric(df[name], errors="coerce").notna().any():
        return name
    aliases = Config.CANONICAL_CURVE_ALIASES.get(name, ())
    for alias in aliases:
        if (
            alias in df.columns
            and pd.to_numeric(df[alias], errors="coerce").notna().any()
        ):
            return alias
    return name if name in df.columns else None


def _fill_series_with_imputed(
    df: pd.DataFrame,
    series: pd.Series,
    name: str,
    use_imputed: bool = False,
) -> pd.Series:
    """Fill residual NaN gaps in a resolved log series from Step-2 ``*_IMP`` when enabled.

    Protects downstream tasks when a higher-precedence derived curve (e.g. a stale
    ``RHOB_HC`` / ``NPHI_HC`` or ``*_ENH`` computed before imputation) contains NaNs
    inside gaps that ``*_IMP`` has already filled.
    """
    if not use_imputed or not series.isna().any():
        return series
    uname = name.upper()
    imputed_applied = {
        str(c).upper()
        for c in (getattr(df, "attrs", {}) or {}).get("imputed_inputs", [])
    }
    fallback_col: Optional[str] = None
    if uname in imputed_applied and uname in df.columns:
        fallback_col = uname
    elif f"{uname}_IMP" in df.columns:
        fallback_col = f"{uname}_IMP"
    if fallback_col is None:
        return series
    imp_s = pd.to_numeric(df[fallback_col], errors="coerce")
    if not imp_s.notna().any():
        return series
    return series.fillna(imp_s)


def _select_nphi_rhob(
    df: pd.DataFrame,
    use_hc_corrected: bool = False,
    use_enhanced: bool = False,
    use_imputed: bool = False,
) -> Tuple[pd.Series, pd.Series]:
    """Select NPHI and RHOB series (honoring HC, enhanced, or imputed preferences)."""
    nphi_col = _resolve_log_column(
        df,
        "NPHI",
        use_hc_corrected=use_hc_corrected,
        use_enhanced=use_enhanced,
        use_imputed=use_imputed,
    )
    rhob_col = _resolve_log_column(
        df,
        "RHOB",
        use_hc_corrected=use_hc_corrected,
        use_enhanced=use_enhanced,
        use_imputed=use_imputed,
    )
    if nphi_col is None or rhob_col is None:
        raise ValueError(
            f"Required curves NPHI and RHOB not found in well data. Available: {list(df.columns)}"
        )
    nphi_s = _fill_series_with_imputed(
        df, pd.to_numeric(df[nphi_col], errors="coerce"), "NPHI", use_imputed
    )
    rhob_s = _fill_series_with_imputed(
        df, pd.to_numeric(df[rhob_col], errors="coerce"), "RHOB", use_imputed
    )
    return nphi_s, rhob_s


def _normalize_depth_unit(raw: Any) -> Optional[str]:
    """Normalize a depth unit string to ``'ft'``, ``'m'``, or ``None``."""
    if raw is None:
        return None
    u = str(raw).strip().lower().rstrip(".")
    if u in ("ft", "f", "feet", "foot"):
        return "ft"
    if u in ("m", "meter", "metre", "meters", "metres"):
        return "m"
    return None


def _extract_stored_curve_units(header: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Extract upper-cased stored curve units from a well header dictionary.

    Combines ``header["curve_units"]`` with ``header["curve_lineage"]`` entries,
    giving ``curve_lineage[*]["stored_unit"]`` priority over raw LAS curve units
    because LAS ingest converts ``DEPTH`` (e.g. ``ft -> m``) while retaining the
    original source unit in ``header["depth_unit"]`` / ``datum_unit``.
    """
    units: Dict[str, str] = {}
    if not isinstance(header, dict):
        return units
    raw_cu = header.get("curve_units")
    if isinstance(raw_cu, dict):
        for k, v in raw_cu.items():
            if v:
                units[str(k).upper()] = str(v).strip()
    lineage = header.get("curve_lineage")
    if isinstance(lineage, list):
        for entry in lineage:
            if not isinstance(entry, dict):
                continue
            curve_name = entry.get("stored_curve") or entry.get("source_mnemonic")
            stored_u = entry.get("stored_unit")
            if curve_name and stored_u:
                units[str(curve_name).upper()] = str(stored_u).strip()
    return units


def _resolve_stored_depth_unit(
    depth_vals: np.ndarray,
    *,
    header: Optional[Dict[str, Any]] = None,
    curve_units: Optional[Dict[str, str]] = None,
    well_depth_unit: Optional[str] = None,
) -> Optional[str]:
    """Determine the actual unit (``'m'`` or ``'ft'``) of stored ``df['DEPTH']``.

    Prevents double-converting canonical meter-stored ``DEPTH`` by ``0.3048``
    when a LAS header still carries ``depth_unit='ft'`` / ``datum_unit='ft'``.
    Precedence:
      1. Explicit ``curve_lineage`` ``stored_unit`` / ``curve_units`` for ``DEPTH``/``DEPT``.
      2. ``header["stored_depth_unit"]`` / ``header["depth_uom"]`` when canonicalized to ``'m'``.
      3. Ratio check against LAS ``stop_depth`` (in ft) when ``well_depth_unit == 'ft'``.
      4. Fallback to ``well_depth_unit``.
    """
    cu = curve_units if curve_units is not None else _extract_stored_curve_units(header)
    explicit = _normalize_depth_unit(cu.get("DEPTH") or cu.get("DEPT"))
    if explicit is not None:
        return explicit
    if isinstance(header, dict):
        stored_du = _normalize_depth_unit(header.get("stored_depth_unit"))
        if stored_du is not None:
            return stored_du
        orm_du = _normalize_depth_unit(header.get("depth_uom"))
        if orm_du == "m":
            return "m"
        if _normalize_depth_unit(well_depth_unit) == "ft":
            stop_candidates = [header.get("stop_depth")]
            raw_hdr = header.get("raw_well_header")
            if isinstance(raw_hdr, dict):
                stop_candidates.append(raw_hdr.get("STOP"))
                stop_candidates.append(raw_hdr.get("STOP_DEPTH"))
            finite_d = depth_vals[np.isfinite(depth_vals)]
            d_max = float(np.max(finite_d)) if finite_d.size > 0 else 0.0
            if d_max > 0:
                for cand in stop_candidates:
                    try:
                        stop_v = float(cand)
                    except (TypeError, ValueError):
                        continue
                    if stop_v > 0 and 2.7 < (stop_v / d_max) < 3.7:
                        return "m"
    return _normalize_depth_unit(well_depth_unit)


def _load_well_depth_and_curve_units(
    project_id: int, well_name: str
) -> Tuple[Optional[str], Dict[str, str]]:
    """Resolve well depth unit (``'m'``/``'ft'``/``None``) and upper-cased curve units."""
    depth_unit: Optional[str] = None
    curve_units: Dict[str, str] = {}
    if _isolated_evaluation.get() is None:
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                db_wname = resolve_db_well_name(project_id, well_name)
                if db_wname in set(proj.get_well_names()):
                    well_obj = proj.get_well(db_wname)
                    orm = getattr(well_obj, "_orm_well", None)
                    if orm is not None:
                        depth_unit = _normalize_depth_unit(orm.depth_uom)
                        if isinstance(orm.header_data, dict):
                            ovr = orm.header_data.get("header_overrides")
                            if isinstance(ovr, dict):
                                depth_unit = (
                                    _normalize_depth_unit(
                                        ovr.get("depth_unit") or ovr.get("datum_unit")
                                    )
                                    or depth_unit
                                )
                            if depth_unit is None:
                                meta = extract_las_metadata(
                                    dict(orm.header_data), fallback_well_name=well_name
                                )
                                depth_unit = _normalize_depth_unit(
                                    meta.get("depth_unit") or meta.get("datum_unit")
                                )
                        curve_units = {
                            str(c.mnemonic).upper(): str(c.unit or "").strip()
                            for c in (getattr(orm, "curves", None) or [])
                            if getattr(c, "unit", None)
                        }
                        if isinstance(orm.header_data, dict):
                            for k, v in _extract_stored_curve_units(
                                orm.header_data
                            ).items():
                                curve_units[k] = v
        except Exception as exc:
            logger.debug(
                f"[depth_unit] could not load depth/curve units for {well_name}: {exc}"
            )
    eph_hdr = _ephemeral_well_headers.get(
        (project_id, well_name)
    ) or _ephemeral_well_headers.get(
        (project_id, resolve_db_well_name(project_id, well_name))
    )
    if isinstance(eph_hdr, dict):
        depth_unit = (
            _normalize_depth_unit(
                eph_hdr.get("depth_unit")
                or eph_hdr.get("depth_uom")
                or eph_hdr.get("datum_unit")
            )
            or depth_unit
        )
        for k, v in _extract_stored_curve_units(eph_hdr).items():
            curve_units[k] = v
    return depth_unit, curve_units


def _tvd_array_to_meters(
    tvd: np.ndarray,
    *,
    tvd_unit: Optional[str] = None,
    well_depth_unit: Optional[str] = None,
    is_subsea: bool = False,
) -> Tuple[np.ndarray, str]:
    """Convert a TVD/TVDSS array to positive-down meters for P-T fluid modeling.

    Returns ``(tvd_meters, resolved_source_unit)`` where ``resolved_source_unit``
    is ``'ft'`` or ``'m'``.
    """
    arr = np.asarray(tvd, dtype=float).copy()
    finite = arr[np.isfinite(arr)]
    if is_subsea and finite.size > 0 and float((finite < 0).mean()) > 0.8:
        arr = np.abs(arr)
    eff_unit = (
        _normalize_depth_unit(tvd_unit) or _normalize_depth_unit(well_depth_unit) or "m"
    )
    if eff_unit == "ft":
        arr = arr * 0.3048
    return arr, eff_unit


def _resolve_log_column_exact(df: pd.DataFrame, name: str) -> Optional[str]:
    """Resolve an exact log column case-insensitively (no substitution)."""
    key = str(name or "").upper()
    if not key:
        return None
    for col in df.columns:
        if str(col).upper() == key:
            return col
    return None


def _resolve_depth_and_tvd_arrays(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return 1-D MD depth array and optional TVD/TVDSS array aligned to ``df``."""
    n = len(df)
    if "DEPTH" in df.columns:
        depth_arr = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
    elif "DEPT" in df.columns:
        depth_arr = pd.to_numeric(df["DEPT"], errors="coerce").to_numpy(dtype=float)
    else:
        depth_arr = np.arange(n, dtype=float)

    tvd_arr: Optional[np.ndarray] = None
    for cand in ("TVD", "TVDSS", "TVD_SS", "TVD_SUBSEA"):
        if cand in df.columns:
            vals = pd.to_numeric(df[cand], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(vals).any():
                tvd_arr = vals
                break
    return depth_arr, tvd_arr


def _resolve_rhob_array(df: pd.DataFrame) -> Optional[np.ndarray]:
    for cand in ("RHOB_HC", "RHOB"):
        if cand in df.columns:
            vals = pd.to_numeric(df[cand], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(vals).any():
                return vals
    return None


def _apply_guarded_min_gr_dn(
    vsh_gr: pd.Series,
    vsh_dn: pd.Series,
    df: pd.DataFrame,
) -> pd.Series:
    """Compute guarded ``min(VSH_GR, VSH_DN)`` excluding badhole, coal, and gas-effect rows.

    Prevents gas-depressed NPHI or washout-corrupted RHOB from artificially pulling Vshale
    down to zero while still preventing radioactive/arkosic sands from being condemned.
    """
    out = vsh_gr.copy()
    both = vsh_gr.notna() & vsh_dn.notna()
    if not both.any():
        return out.clip(0.0, 1.0)

    guarded = pd.Series(True, index=df.index, dtype=bool)
    for flag_col in ("BADHOLE", "COAL_FLAG", "HC_FLAG", "GAS_FLAG"):
        if flag_col in df.columns:
            fvals = pd.to_numeric(df[flag_col], errors="coerce")
            guarded &= ~(fvals.notna() & (fvals > 0.5))

    # Gas-crossover guard: if apparent sandstone density porosity exceeds NPHI by > 0.06 v/v,
    # N-D crossplot is gas-affected and must not pull Vsh below VSH_GR.
    if "RHOB" in df.columns and "NPHI" in df.columns:
        rhob_s = pd.to_numeric(df["RHOB"], errors="coerce")
        nphi_s = pd.to_numeric(df["NPHI"], errors="coerce")
        phid_est = (2.65 - rhob_s) / 1.65
        gas_xover = rhob_s.notna() & nphi_s.notna() & ((phid_est - nphi_s) > 0.06)
        guarded &= ~gas_xover

    apply_mask = both & guarded
    if apply_mask.any():
        out.loc[apply_mask] = np.minimum(vsh_gr.loc[apply_mask], vsh_dn.loc[apply_mask])
    return out.clip(0.0, 1.0)


_QC_WEIGHTED_LOGS = {
    "GR": "GR",
    "NPHI": "NPHI",
    "RHOB": "RHOB",
    "PEF": "PEF",
    "RT": "RT",
    "DTC": "DT",
}


_PROTECTED_CORE_ORI_COLS = {"CPORE_ORI", "CPERM_ORI"}


_NORMALIZABLE_LOGS = ("GR", "NPHI", "RHOB", "DTC", "DT", "RT", "RD", "CGR")


def _apply_imputed_inputs(
    df: pd.DataFrame,
    *,
    use_ori: bool = False,
    restored_ori: Sequence[str] = (),
) -> Tuple[pd.DataFrame, List[str]]:
    """Non-destructively fold Step-2 ``<BASE>_IMP`` gap-filled curves into ``<BASE>`` on a copy.

    Preserves observed raw values (or restored ``*_ORI`` values when ``use_ori=True``)
    and fills NaN gaps / ``*_IMP_FLAG >= 0.5`` rows from ``*_IMP``. When ``<BASE>`` is
    absent (e.g., full-well synthesis from offset wells), populates ``out[base]`` directly.
    """
    out = df
    applied_imp: List[str] = []
    restored_set = {str(c).upper() for c in restored_ori}
    col_lookup = {str(c).upper(): c for c in df.columns}

    for col in list(df.columns):
        ucol = str(col).upper()
        if (
            not ucol.endswith("_IMP")
            or ucol.endswith("_IMP_FLAG")
            or ucol.endswith("_IMP_SYN")
            or len(ucol) <= 4
        ):
            continue
        base_col = ucol[:-4]
        imp_s = pd.to_numeric(out[col], errors="coerce")
        if not imp_s.notna().any():
            continue
        if out is df:
            out = df.copy()
        if base_col in out.columns:
            raw_s = pd.to_numeric(out[base_col], errors="coerce")
            flag_col = col_lookup.get(f"{base_col}_IMP_FLAG")
            if use_ori and base_col in restored_set:
                merged = raw_s.fillna(imp_s)
            elif flag_col is not None and flag_col in out.columns:
                flag_mask = (
                    pd.to_numeric(out[flag_col], errors="coerce").fillna(0.0) >= 0.5
                )
                merged = raw_s.where(raw_s.notna() & (~flag_mask), imp_s).fillna(raw_s)
            else:
                merged = raw_s.fillna(imp_s)
            out[base_col] = merged
        else:
            out[base_col] = imp_s
        applied_imp.append(base_col)

    if applied_imp:
        existing_imp = list((getattr(out, "attrs", {}) or {}).get("imputed_inputs", []))
        out.attrs["imputed_inputs"] = list(dict.fromkeys(existing_imp + applied_imp))
    return out, applied_imp


def _apply_qc_weighted_inputs(df: pd.DataFrame, req: Any) -> pd.DataFrame:
    """Apply non-destructive input curve conditioning / bypass switches on an in-memory copy.

    Canonical petrophysical precedence (low -> high):
    1. ``use_raw_ori_logs``: Substitutes ``<CURVE>_ORI`` for ``<CURVE>`` (excluding core plug
       backups ``CPORE_ORI``/``CPERM_ORI``) so downstream modules can bypass in-place edits.
    2. ``use_imputed_logs``: Folds Step-2 ``<LOG>_IMP`` gap-filled curves into ``<LOG>``.
    3. ``use_env_corrected``: Substitutes borehole-corrected ``<QC>_ENV_CORR`` (preserving
       ``*_IMP`` in NaN gaps and skipping curves restored from ``*_ORI``).
    4. ``use_normalized_logs``: Substitutes multi-well stratigraphic ``<LOG>_NORM`` on top of
       env-corrected / imputed inputs (skipped if ``use_raw_ori_logs``).
    5. ``confidence_weighting``: Blends active ``GR/NPHI/RHOB/RT/DTC`` toward a local
       high-confidence trend by ``<QC>_QC_CONF`` (RT blended in log10 space).
    """
    use_ori = bool(getattr(req, "use_raw_ori_logs", False))
    use_imp = bool(getattr(req, "use_imputed_logs", False))
    use_norm = bool(getattr(req, "use_normalized_logs", False)) and not use_ori
    use_conf = bool(getattr(req, "confidence_weighting", False))
    use_env = bool(getattr(req, "use_env_corrected", False))

    if not (use_ori or use_imp or use_norm or use_conf or use_env):
        return df

    out = df
    restored_ori: List[str] = []
    if use_ori:
        for col in list(df.columns):
            ucol = str(col).upper()
            if (
                ucol.endswith("_ORI")
                and ucol not in _PROTECTED_CORE_ORI_COLS
                and len(ucol) > 4
            ):
                base_col = ucol[:-4]
                ori_s = pd.to_numeric(df[col], errors="coerce")
                if ori_s.notna().any():
                    if out is df:
                        out = df.copy()
                    out[base_col] = ori_s
                    restored_ori.append(base_col)
        if restored_ori:
            out.attrs["raw_ori_inputs"] = restored_ori

    if use_imp:
        out, _ = _apply_imputed_inputs(out, use_ori=use_ori, restored_ori=restored_ori)

    applied_qc: List[str] = []
    if use_env:
        for log, qc in _QC_WEIGHTED_LOGS.items():
            if log in restored_ori or log not in out.columns:
                continue
            corr_col = f"{qc}_ENV_CORR"
            status_col = f"{qc}_QC_STATUS"
            if corr_col not in out.columns:
                continue
            corr_s = pd.to_numeric(out[corr_col], errors="coerce")
            is_masking_log = log in ("PEF", "DTC")
            if not (is_masking_log or corr_s.notna().any()):
                continue
            raw = pd.to_numeric(out[log], errors="coerce")
            if is_masking_log and status_col in out.columns:
                st_s = pd.to_numeric(out[status_col], errors="coerce")
                imp_flag_col = f"{log}_IMP_FLAG"
                imp_filled_mask = (
                    pd.to_numeric(out[imp_flag_col], errors="coerce").fillna(0.0) >= 0.5
                    if (use_imp and imp_flag_col in out.columns)
                    else pd.Series(False, index=out.index, dtype=bool)
                )
                # Preserve intentional NaN masking on unreliable (status == 2) PEF/DT samples,
                # unless the sample was explicitly filled by Step-2 *_IMP imputation.
                masked_unrel = (st_s == 2) & corr_s.isna() & (~imp_filled_mask)
                env_applied = corr_s.fillna(raw).where(~masked_unrel, np.nan)
            else:
                env_applied = corr_s.fillna(raw)
            if out is df:
                out = df.copy()
            out[log] = (
                env_applied
                if is_masking_log
                else env_applied.where(raw.notna() | env_applied.notna())
            )
            applied_qc.append(log)

    applied_norm: List[str] = []
    if use_norm:
        for log in _NORMALIZABLE_LOGS:
            norm_col = f"{log}_NORM"
            if norm_col not in out.columns:
                continue
            norm_s = pd.to_numeric(out[norm_col], errors="coerce")
            if not norm_s.notna().any():
                continue
            if out is df:
                out = df.copy()
            if log in out.columns:
                base_s = pd.to_numeric(out[log], errors="coerce")
                out[log] = norm_s.fillna(base_s)
            else:
                out[log] = norm_s
            applied_norm.append(log)
        if applied_norm:
            out.attrs["normalized_inputs"] = applied_norm

    if use_conf:
        from quick_pp.borehole_corrections import (
            build_qc_weighting_exclude_mask,
            confidence_weighted_curve,
        )

        depth = out["DEPTH"].to_numpy(dtype=float) if "DEPTH" in out.columns else None
        coal_rhob_max = float(getattr(req, "coal_rhob_max", 2.0) or 2.0)
        coal_nphi_min = float(getattr(req, "coal_nphi_min", 0.30) or 0.30)
        manual_ov = getattr(req, "manual_overrides", None)
        exclude_mask = build_qc_weighting_exclude_mask(
            out,
            coal_rhob_max=coal_rhob_max,
            coal_nphi_min=coal_nphi_min,
            manual_overrides=manual_ov,
        )
        gr_guide = None
        for gcol in ("GR", "CGR", "SGR"):
            if gcol in out.columns:
                gs = pd.to_numeric(out[gcol], errors="coerce")
                if gs.notna().any():
                    gr_guide = gs.to_numpy(dtype=float)
                    break

        for log, qc in _QC_WEIGHTED_LOGS.items():
            if log in restored_ori or log not in out.columns or log == "PEF":
                continue
            conf_col = f"{qc}_QC_CONF"
            if (
                conf_col not in out.columns
                or not pd.to_numeric(out[conf_col], errors="coerce").notna().any()
            ):
                continue
            base = pd.to_numeric(out[log], errors="coerce")
            conf = pd.to_numeric(out[conf_col], errors="coerce").fillna(1.0)
            log_guide = None if log == "GR" else gr_guide
            if log == "RT":
                lb = np.log10(base.clip(lower=1e-3))
                blended = confidence_weighted_curve(
                    lb,
                    conf,
                    depth,
                    req.qc_good_conf,
                    req.qc_min_conf,
                    exclude_mask=exclude_mask,
                    guide=log_guide,
                )
                new = pd.Series(10.0 ** blended.to_numpy(), index=out.index)
            else:
                new = confidence_weighted_curve(
                    base,
                    conf,
                    depth,
                    req.qc_good_conf,
                    req.qc_min_conf,
                    exclude_mask=exclude_mask,
                    guide=log_guide,
                )
                new.index = out.index
            if out is df:
                out = df.copy()
            is_masking_log = log == "DTC"
            out[log] = new if is_masking_log else new.where(base.notna() | new.notna())
            if log not in applied_qc:
                applied_qc.append(log)

    if applied_qc:
        out.attrs["qc_weighted_inputs"] = applied_qc
    return out


def _resolve_constant_hi_hc(req: "WorkspaceHCCorrectionRequest") -> float:
    """Return authoritative constant-mode HC hydrogen index.

    Computes ``estimate_hc_hydrogen_index(rho_hc, hc_fluid_type)`` authoritatively on
    the backend unless the caller provides an explicit ``hi_hc_override`` (or legacy
    explicit ``hi_hc``).
    """
    if req.hi_hc_override is not None:
        return float(req.hi_hc_override)
    if req.hi_hc is not None:
        return float(req.hi_hc)
    return float(estimate_hc_hydrogen_index(float(req.rho_hc), req.hc_fluid_type))


class WorkspacePermeabilityCalibrateRequest(WorkspacePermeabilityRequest):
    fit_exponents: bool = Field(
        False,
        description="When True and matched plug count/spread permit, fit bounded exponents in addition to prefactor",
    )


def _resolve_project_basis_contract(
    project_id: int, override: Optional[str] = None
) -> BasisContract:
    """Resolve the active BasisContract for a project, honoring explicit request override or project SSOT."""
    explicit = parse_explicit_basis(override)
    if explicit is not None:
        return get_basis_contract(explicit)
    return get_basis_contract(get_project_poro_sat_basis(project_id))


def _native_sat_basis(method: str) -> Literal["effective", "total"]:
    """Return the native porosity/saturation basis of a saturation model."""
    return native_saturation_basis(method)


def _basis_curve_names(sat_basis: Optional[str]) -> Tuple[str, str]:
    """Return (porosity curve, saturation curve) for a saturation basis."""
    return basis_curve_names(sat_basis)


def _resolve_basis_cutoffs(
    cut_offs: Optional[Dict[str, float]], sat_basis: Optional[str]
) -> Tuple[Dict[str, float], str, str]:
    """Validate cut-offs against the saturation basis and return library-style cut-offs."""
    contract = get_basis_contract(sat_basis)
    effective_cutoffs = cut_offs
    if not effective_cutoffs:
        effective_cutoffs = {
            "VSHALE": 0.4,
            contract.phi_col: 0.05,
            contract.sw_col: 0.8,
        }
    return resolve_basis_cutoffs(effective_cutoffs, contract.basis)


class WorkspaceMultiWellCutoffsSensitivityRequest(WorkspaceCutoffsSensitivityRequest):
    well_names: Optional[List[str]] = Field(
        None, description="Optional subset of well names to include"
    )


WorkspaceWellCutoffsSensitivityRequest = WorkspaceCutoffsSensitivityRequest


def _resolve_scal_fluid_system(
    exp_type_raw: Optional[str],
    max_pc_raw: float,
    ift_res: float = 30.0,
    theta_res: float = 30.0,
    fluid_override: Optional[str] = None,
    lab_overrides: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[str, float, float, float, float]:
    """Resolve SCAL plug fluid system and lab/reservoir IFT*|cos(theta)| factors.

    Args:
        lab_overrides: Per-system IFT/theta overrides keyed by system name
            (``micp``, ``air_brine``, ``lab_oil_brine``, ``reservoir``).
            Each entry is a dict with optional ``ift_lab`` and ``theta_lab`` keys.

    Returns:
        Tuple of (fluid_system, ift_lab, theta_lab, lab_ift_cos, res_ift_cos)
    """
    res_ift = max(float(ift_res or 30.0), 1e-4)
    res_theta = float(theta_res if theta_res is not None else 30.0)
    res_ift_cos = max(res_ift * abs(math.cos(math.radians(res_theta))), 1e-4)

    ov = str(fluid_override or "").strip().lower()
    if ov in ("micp", "air_brine", "lab_oil_brine", "reservoir"):
        sys_key = ov
    else:
        exp_t = str(exp_type_raw or "").strip().lower()
        if "res_scaled" in exp_t:
            sys_key = "reservoir"
        elif "lab_oil" in exp_t or "soltrol" in exp_t or "isopar" in exp_t:
            sys_key = "lab_oil_brine"
        elif any(m in exp_t for m in ("micp", "mercury", "hg")) or (
            exp_t in ("unknown", "", "none") and max_pc_raw > 1000.0
        ):
            sys_key = "micp"
        elif any(
            m in exp_t
            for m in (
                "porous_plate",
                "centrifuge",
                "air_brine",
                "brine_air",
                "air_water",
            )
        ):
            sys_key = "air_brine"
        elif any(
            m in exp_t
            for m in (
                "oil_brine",
                "brine_oil",
                "water_oil",
                "oil_water",
                "res",
                "reservoir",
            )
        ):
            sys_key = "reservoir"
        elif max_pc_raw > 1000.0:
            sys_key = "micp"
        else:
            sys_key = "air_brine"

    # Default lab constants per system
    if sys_key == "micp":
        ift_lab, theta_lab = 485.0, 140.0
    elif sys_key == "air_brine":
        ift_lab, theta_lab = 72.0, 0.0
    elif sys_key == "lab_oil_brine":
        ift_lab, theta_lab = 48.0, 30.0
    else:
        ift_lab, theta_lab = res_ift, res_theta

    # Apply per-system lab overrides if provided
    if lab_overrides and sys_key in lab_overrides:
        sys_ov = lab_overrides[sys_key]
        if isinstance(sys_ov, dict):
            if "ift_lab" in sys_ov and sys_ov["ift_lab"] is not None:
                ift_lab = max(float(sys_ov["ift_lab"]), 1e-4)
            if "theta_lab" in sys_ov and sys_ov["theta_lab"] is not None:
                theta_lab = float(sys_ov["theta_lab"])
    # Apply reservoir-row overrides to res_ift_cos as well
    if lab_overrides and "reservoir" in lab_overrides:
        res_ov = lab_overrides["reservoir"]
        if isinstance(res_ov, dict):
            ov_ift = res_ov.get("ift_lab")
            ov_theta = res_ov.get("theta_lab")
            ov_ift_v = max(float(ov_ift), 1e-4) if ov_ift is not None else res_ift
            ov_theta_v = float(ov_theta) if ov_theta is not None else res_theta
            res_ift_cos = max(ov_ift_v * abs(math.cos(math.radians(ov_theta_v))), 1e-4)

    lab_ift_cos = max(ift_lab * abs(math.cos(math.radians(theta_lab))), 1e-4)
    return sys_key, ift_lab, theta_lab, lab_ift_cos, res_ift_cos


def _normalize_scal_id_key(raw_key: Any) -> str:
    k = str(raw_key or "").strip()
    if not k:
        return ""
    if "::" not in k and ":" in k:
        return k.replace(":", "::", 1)
    if k.count("::") == 1 and ":" in k.split("::")[0]:
        p_part, idx_part = k.split("::", 1)
        return f"{p_part.replace(':', '::', 1)}::{idx_part}"
    return k


SCAL_METHOD_KEYS = ("micp", "porous_plate", "centrifuge", "other")


SCAL_CYCLE_KEYS = ("drainage", "imbibition")


def _normalize_scal_method(raw: Any) -> str:
    """Map a free-text SCAL experiment type onto micp / porous_plate / centrifuge / other.

    Accepts spelling variants such as ``porous-plate``, ``Porous Plate``, ``MICP``,
    ``mercury`` and the ``_RES_SCALED`` suffix added after reservoir scaling.
    """
    t = re.sub(r"[\s\-]+", "_", str(raw or "").strip().lower())
    t = t.replace("_res_scaled", "").replace("res_scaled", "")
    if any(m in t for m in ("micp", "mercury", "hg")):
        return "micp"
    if "centrifuge" in t or "ultracentrifuge" in t:
        return "centrifuge"
    if any(m in t for m in ("porous_plate", "porousplate", "air_brine")):
        return "porous_plate"
    return "other"


def _normalize_scal_cycle(raw: Any) -> str:
    t = str(raw or "").strip().lower()
    if t.startswith("imb"):
        return "imbibition"
    return "drainage"


def _normalize_scal_choice_set(raw: Any, normalizer: Any, valid: Tuple[str, ...]):
    """Return a set of canonical choices, or None when the filter is empty/all."""
    if not raw:
        return None
    out = {normalizer(x) for x in raw if str(x or "").strip()}
    out = {x for x in out if x in valid}
    return out or None


def _resolve_scal_sample_zone(
    s_depth: float,
    well_df: Optional[pd.DataFrame],
    anc: Optional[Dict[str, Any]],
) -> str:
    """Resolve the geological zone name for a SCAL core sample at `s_depth`."""
    if s_depth > 0:
        if (
            well_df is not None
            and not well_df.empty
            and "DEPTH" in well_df.columns
            and "ZONES" in well_df.columns
        ):
            try:
                depth_diff = (well_df["DEPTH"] - s_depth).abs()
                idx_near = depth_diff.idxmin()
                if float(depth_diff.loc[idx_near]) <= 5.0:
                    z_val = well_df.loc[idx_near, "ZONES"]
                    if pd.notna(z_val):
                        z_str = str(z_val).strip()
                        if z_str and z_str.lower() not in ("unknown", "none", "nan"):
                            return z_str
            except Exception:
                pass
        tops = (anc or {}).get("formation_tops")
        if isinstance(tops, list) and tops:
            valid_tops = []
            for t in tops:
                if isinstance(t, dict):
                    td = t.get("depth")
                    tn = str(t.get("name") or t.get("zone") or "").strip()
                    if td is not None and tn:
                        try:
                            valid_tops.append((float(td), tn))
                        except (TypeError, ValueError):
                            pass
            if valid_tops:
                valid_tops.sort(key=lambda x: x[0])
                chosen = "Unknown"
                for td, tn in valid_tops:
                    if s_depth >= td:
                        chosen = tn
                    else:
                        break
                if chosen != "Unknown":
                    return chosen
    return "Unknown"


def _filter_fzi_data_by_wells(
    fzi_data: Dict[str, List[Any]], well_names: Optional[List[str]]
) -> Dict[str, List[Any]]:
    if not well_names:
        return fzi_data
    allowed = {str(w).strip() for w in well_names if str(w).strip()}
    if not allowed:
        return fzi_data
    w_arr = fzi_data.get("well_names") or []
    keep_idx = [i for i, wn in enumerate(w_arr) if str(wn) in allowed]
    out: Dict[str, List[Any]] = {}
    for k, arr in fzi_data.items():
        if isinstance(arr, list) and len(arr) == len(w_arr):
            out[k] = [arr[i] for i in keep_idx]
        else:
            out[k] = arr
    return out


def _find_well_orm(
    session: Any, project_id: int, well_name: str
) -> Optional[db_models.Well]:
    """Resolve ORMWell by exact name, falling back to Project._find_orm_well canonical matching."""
    db_name = resolve_db_well_name(project_id, well_name)
    well_orm = session.scalar(
        select(db_models.Well).filter_by(project_id=project_id, name=db_name)
    )
    if well_orm is not None:
        return well_orm
    try:
        proj = db_objects.Project.load(session, project_id=project_id)
        return proj._find_orm_well(db_name)
    except Exception:
        return None


def _record_well_model_config(
    project_id: int,
    well_name: str,
    updates: Dict[str, Any],
    persist_db: bool = False,
) -> None:
    """Record active petrophysical model & parameter selections in ephemeral and (optionally) DB well config."""
    if _isolated_evaluation.get() is not None:
        return
    clean_upd = {k: v for k, v in updates.items() if v is not None}
    if not clean_upd:
        return
    for w_key in {well_name, resolve_db_well_name(project_id, well_name)}:
        cur = dict(_ephemeral_well_configs.get((project_id, w_key), {}))
        cur.update(clean_upd)
        _ephemeral_well_configs[(project_id, w_key)] = cur
    if persist_db and not is_demo_mode():
        try:
            with get_db() as session:
                well_orm = _find_well_orm(session, project_id, well_name)
                if well_orm:
                    current_cfg = (
                        dict(well_orm.config_data)
                        if isinstance(well_orm.config_data, dict)
                        else {}
                    )
                    current_cfg.update(clean_upd)
                    well_orm.config_data = _sanitize_for_json(current_cfg)
                    flag_modified(well_orm, "config_data")
                    session.commit()
        except Exception:
            pass


def _merge_request_fallback_curves(
    df: pd.DataFrame,
    depths: Optional[List[float]] = None,
    curve_arrays: Optional[Dict[str, Optional[List[Optional[float]]]]] = None,
    fallback_only: Optional[set[str]] = None,
) -> pd.DataFrame:
    """Populate or synchronize columns in df using optional client-sent curve arrays or on-the-fly SSC/porosity fallback.

    Explicitly supplied client curves (e.g. live PHIT, PHIE, VCLAY, VSILT from the
    current Litho & Poro session, including badhole treatments and manual overrides)
    take precedence over stale cached/DB values unless listed in ``fallback_only``.
    """
    out = df.copy()
    fallback_only_set = set(fallback_only or ())
    if depths and curve_arrays:
        valid_cols = {
            k: v
            for k, v in curve_arrays.items()
            if v is not None and len(v) == len(depths)
        }
        if valid_cols:
            client_df = pd.DataFrame({"DEPTH": pd.to_numeric(depths, errors="coerce")})
            for k, v in valid_cols.items():
                client_df[k] = pd.to_numeric(v, errors="coerce")
            client_df = client_df.dropna(subset=["DEPTH"]).drop_duplicates(
                subset=["DEPTH"], keep="last"
            )
            if not client_df.empty:
                merged_client = pd.merge_asof(
                    out[["DEPTH"]].sort_values("DEPTH"),
                    client_df.sort_values("DEPTH"),
                    on="DEPTH",
                    direction="nearest",
                    tolerance=0.16,
                ).set_index(out.sort_values("DEPTH").index)
                for k in valid_cols:
                    client_series = merged_client[k].reindex(out.index)
                    client_has_any_data = bool(client_df[k].notna().any())
                    if k in fallback_only_set:
                        if k not in out.columns or out[k].isna().all():
                            out[k] = client_series
                    elif (
                        k not in out.columns
                        or out[k].isna().all()
                        or client_has_any_data
                    ):
                        out[k] = client_series

    # If PHIT, VCLAY, or VSILT are still missing/empty and NPHI + RHOB exist, compute on-the-fly SSC + porosity
    need_phit = (
        "PHIT" not in out.columns
        or pd.to_numeric(out["PHIT"], errors="coerce").isna().all()
    )
    need_ssc = (
        "VCLAY" not in out.columns
        or pd.to_numeric(out["VCLAY"], errors="coerce").isna().all()
        or "VSILT" not in out.columns
        or pd.to_numeric(out["VSILT"], errors="coerce").isna().all()
    )
    if (need_phit or need_ssc) and "NPHI" in out.columns and "RHOB" in out.columns:
        try:
            nphi_s = pd.to_numeric(out["NPHI"], errors="coerce")
            rhob_s = pd.to_numeric(out["RHOB"], errors="coerce")
            vmask = nphi_s.notna() & rhob_s.notna()
            if vmask.any():
                ssc = SandSiltClay()
                vsand_v, vsilt_v, vclay_v, _ = ssc.estimate_lithology(
                    nphi_s[vmask].reset_index(drop=True),
                    rhob_s[vmask].reset_index(drop=True),
                )
                rho_ma_fb = np.asarray(
                    rho_matrix(vsand=vsand_v, vsilt=vsilt_v, vclay=vclay_v),
                    dtype=float,
                )
                rho_ma_fb = np.where(
                    (rho_ma_fb > 1.2) & np.isfinite(rho_ma_fb), rho_ma_fb, 2.65
                )
                phit_v = np.asarray(
                    density_porosity(
                        rhob_s[vmask].to_numpy(dtype=float),
                        rho_ma_fb,
                        ssc.fluid_point[1],
                    ),
                    dtype=float,
                )
                phit_clip = np.clip(phit_v, 0.0, 0.6)
                if need_phit:
                    phit_col = pd.Series(np.nan, index=out.index, dtype=float)
                    phit_col.loc[vmask] = phit_clip
                    out["PHIT"] = phit_col
                if need_ssc:
                    for col_name, raw_arr in (
                        ("VSAND", vsand_v),
                        ("VSILT", vsilt_v),
                        ("VCLAY", vclay_v),
                    ):
                        if (
                            col_name not in out.columns
                            or pd.to_numeric(out[col_name], errors="coerce")
                            .isna()
                            .all()
                        ):
                            s_col = pd.Series(np.nan, index=out.index, dtype=float)
                            s_col.loc[vmask] = np.clip(
                                np.asarray(raw_arr, dtype=float), 0.0, 1.0
                            )
                            out[col_name] = s_col
        except Exception:
            pass

    return out


_STORED_UNIT_PLACEHOLDERS = frozenset(
    {
        "",
        "none",
        "unitless",
        "unknown",
        "-",
        "--",
        "n/a",
        "na",
        "null",
        "dimless",
        "dimensionless",
    }
)


def _effective_stored_unit(raw_unit: Any) -> str:
    """Return a stored curve unit string, or '' when it is a LAS unitless placeholder."""
    text = str(raw_unit or "").strip()
    return "" if text.lower() in _STORED_UNIT_PLACEHOLDERS else text


def _normalize_drt_method(method: Optional[str]) -> str:
    """Normalize DRT method string to 'fzi', 'winland', 'lucia', or 'vshale'."""
    m = str(method or "fzi").strip().lower()
    if m in ("winland", "r35", "winland_r35"):
        return "winland"
    if m in ("lucia", "rfn", "lucia_rfn"):
        return "lucia"
    if m in ("vshale", "vsh", "vclay", "vcl", "vsh_gr", "vsh_dn"):
        return "vshale"
    return "fzi"


def _eval_drt_indicator_scalar_or_array(phit, perm, method: str = "fzi", vsh=None):
    """Compute FZI, Winland R35, Lucia RFN, or Vshale and return (indicator, default_higher_is_better, canonical_method)."""
    m = _normalize_drt_method(method)
    if m == "winland":
        return calc_r35(phit, perm), True, "winland"
    if m == "lucia":
        return calc_rfn(phit, perm), False, "lucia"
    if m == "vshale":
        if vsh is not None:
            return np.asarray(vsh, dtype=float), False, "vshale"
        arr_shape = np.asarray(phit, dtype=float)
        if arr_shape.ndim == 0:
            return float("nan"), False, "vshale"
        return np.full_like(arr_shape, np.nan, dtype=float), False, "vshale"
    return calc_fzi(phit, perm), True, "fzi"


def _compute_well_non_res_mask(
    w_df: pd.DataFrame,
    phit_cutoff: float = 0.05,
    vsh_cutoff: float = 0.50,
    perm_cutoff: float = 0.01,
    log_poro_curve: str = "PHIT",
) -> pd.Series:
    """Compute boolean mask for non-reservoir depth rows (ROCK_FLAG = 0) on a well DataFrame."""
    if w_df.empty:
        return pd.Series(dtype=bool)

    poro_pref = (
        "PHIE" if str(log_poro_curve or "PHIT").strip().upper() == "PHIE" else "PHIT"
    )
    poro_order = (
        ("PHIT", "PHIE", "POROSITY", "POR", "PHIT_CONSTRUCTED", "CPORE")
        if poro_pref == "PHIT"
        else ("PHIE", "PHIT", "POROSITY", "POR", "PHIT_CONSTRUCTED", "CPORE")
    )
    phit_s = pd.Series(np.nan, index=w_df.index, dtype=float)
    primary_found: Optional[str] = None
    for pcol in poro_order:
        if pcol in w_df.columns:
            ps = pd.to_numeric(w_df[pcol], errors="coerce")
            if ps.notna().any():
                if float(ps.dropna().median()) > 1.0:
                    ps = ps / 100.0
                if primary_found is None:
                    primary_found = pcol
                    phit_s = ps
                elif not (
                    (primary_found == "PHIE" and pcol == "PHIT")
                    or (primary_found == "PHIT" and pcol == "PHIE")
                ):
                    phit_s = phit_s.combine_first(ps)

    vsh_s = pd.Series(np.nan, index=w_df.index, dtype=float)
    for vcol in ("VSHALE", "VSH", "VSH_GR", "VSH_DN", "VSH_TS", "VCLAY", "VCL"):
        if vcol in w_df.columns:
            vs = pd.to_numeric(w_df[vcol], errors="coerce")
            if vs.notna().any():
                vsh_s = vsh_s.combine_first(vs.clip(0.0, 1.0))

    perm_s = pd.Series(np.nan, index=w_df.index, dtype=float)
    for kcol in ("PERM", "KLOGH", "PERMEABILITY", "CPERM", "CORE_PERM"):
        if kcol in w_df.columns:
            ks = pd.to_numeric(w_df[kcol], errors="coerce")
            if ks.notna().any():
                perm_s = perm_s.combine_first(ks)

    coal_mask = pd.Series(False, index=w_df.index, dtype=bool)
    for ccol in ("COAL_FLAG", "VCOAL", "TIGHT_FLAG", "SOURCE_ROCK_FLAG"):
        if ccol in w_df.columns:
            cs = pd.to_numeric(w_df[ccol], errors="coerce").fillna(0.0)
            coal_mask |= cs >= 0.5
    if "RES_FLAG" in w_df.columns:
        res_s = pd.to_numeric(w_df["RES_FLAG"], errors="coerce")
        coal_mask |= res_s.notna() & (res_s <= 0)

    has_any_eval = phit_s.notna() | vsh_s.notna() | perm_s.notna() | coal_mask
    low_phi = phit_s.notna() & (phit_s < float(phit_cutoff))
    high_vsh = vsh_s.notna() & (vsh_s > float(vsh_cutoff))
    low_perm = perm_s.notna() & (perm_s >= 0) & (perm_s < float(perm_cutoff))
    return has_any_eval & (low_phi | high_vsh | low_perm | coal_mask)


def _eval_swirr_scalar_from_config(
    poro: Optional[float],
    perm: Optional[float],
    rf: Optional[int],
    swirr_cfg: Optional[Dict[str, Any]],
) -> float:
    """Evaluate modeled Swirr for a single (poro, perm, rock_flag) point from a SwirrModelConfig dict."""
    phi = (
        float(poro)
        if (poro is not None and math.isfinite(float(poro)) and float(poro) > 0)
        else 0.15
    )
    k = (
        float(perm)
        if (perm is not None and math.isfinite(float(perm)) and float(perm) > 0)
        else 10.0
    )
    if not isinstance(swirr_cfg, dict):
        return float(swirr_rqi(phi, k, a=0.28, b=0.35, swirr_min=0.03, swirr_max=0.85))

    eq = (
        str(
            swirr_cfg.get("equationType")
            or swirr_cfg.get("equation_type")
            or "rqi_power"
        )
        .strip()
        .lower()
    )
    scope = (
        str(swirr_cfg.get("fitScope") or swirr_cfg.get("fit_scope") or "global")
        .strip()
        .lower()
    )
    s_min = float(swirr_cfg.get("swirrMin") or swirr_cfg.get("swirr_min") or 0.03)
    s_max = float(swirr_cfg.get("swirrMax") or swirr_cfg.get("swirr_max") or 0.85)
    rules = swirr_cfg.get("rules") or {}

    rule: Optional[Dict[str, Any]] = None
    if scope == "per_rt" and rf is not None and str(int(rf)) in rules:
        rule = rules.get(str(int(rf)))
    if not isinstance(rule, dict):
        rule = rules.get("global")
    if not isinstance(rule, dict) and rules:
        first_val = next(iter(rules.values()), None)
        if isinstance(first_val, dict):
            rule = first_val

    if not isinstance(rule, dict):
        return float(
            swirr_rqi(phi, k, a=0.28, b=0.35, swirr_min=s_min, swirr_max=s_max)
        )

    a_v = float(rule.get("a", 0.28))
    b_v = float(rule.get("b", 0.35))
    c_v = float(rule.get("c", 0.50)) if rule.get("c") is not None else 0.50
    if eq == "semilog_k":
        return float(swirr_semilog_k(k, a=a_v, b=b_v, swirr_min=s_min, swirr_max=s_max))
    elif eq == "timur":
        return float(
            swirr_timur(phi, k, a=a_v, b=b_v, c=c_v, swirr_min=s_min, swirr_max=s_max)
        )
    return float(swirr_rqi(phi, k, a=a_v, b=b_v, swirr_min=s_min, swirr_max=s_max))


def _expand_shf_zone_group_maps(
    fwl_by_zone: Optional[Dict[str, float]],
    fluid_system_by_zone: Optional[Dict[str, str]],
    zone_groups: Optional[List[ShfZoneGroupSpec]],
    goc_by_zone: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, float], Dict[str, str], Dict[str, float]]:
    """Expand group-level FWL, GOC, and fluid_system overrides onto every member zone.

    When a group specifies `fault_block`, member keys are expanded as `<fault_block>::<zone>`
    (and `<group_name>`) so the same stratigraphic zone name in two different fault blocks
    never overwrites one another.
    """
    fwl_map: Dict[str, float] = {}
    if fwl_by_zone:
        for zk, zv in fwl_by_zone.items():
            if zv is not None and math.isfinite(float(zv)):
                fwl_map[str(zk).strip()] = float(zv)

    fluid_map: Dict[str, str] = {}
    if fluid_system_by_zone:
        for zk, fv in fluid_system_by_zone.items():
            zk_clean = str(zk or "").strip()
            fv_norm = str(fv or "").strip().lower()
            if zk_clean and fv_norm:
                fluid_map[zk_clean] = fv_norm

    goc_map: Dict[str, float] = {}
    if goc_by_zone:
        for zk, gv in goc_by_zone.items():
            if gv is not None and math.isfinite(float(gv)):
                goc_map[str(zk).strip()] = float(gv)

    for grp in zone_groups or []:
        gname = str(grp.name or "").strip()
        members = [str(z).strip() for z in (grp.zones or []) if str(z).strip()]
        g_fb = str(getattr(grp, "fault_block", None) or "").strip() or None
        if not gname or not members:
            continue
        g_fwl = fwl_map.get(gname)
        if g_fwl is None:
            for mz in members:
                if g_fb and f"{g_fb}::{mz}" in fwl_map:
                    g_fwl = fwl_map[f"{g_fb}::{mz}"]
                    break
                if mz in fwl_map:
                    g_fwl = fwl_map[mz]
                    break
        if g_fwl is not None:
            fwl_map[gname] = g_fwl
            for mz in members:
                if g_fb:
                    fwl_map[f"{g_fb}::{mz}"] = g_fwl
                else:
                    fwl_map[mz] = g_fwl

        g_fl = str(grp.fluid_system or "").strip().lower() or fluid_map.get(gname, "")
        if g_fl:
            fluid_map[gname] = g_fl
            for mz in members:
                if g_fb:
                    fluid_map[f"{g_fb}::{mz}"] = g_fl
                else:
                    fluid_map[mz] = g_fl

        g_goc = (
            float(grp.goc)
            if (grp.goc is not None and math.isfinite(float(grp.goc)))
            else goc_map.get(gname)
        )
        if g_goc is None:
            for mz in members:
                if g_fb and f"{g_fb}::{mz}" in goc_map:
                    g_goc = goc_map[f"{g_fb}::{mz}"]
                    break
                if mz in goc_map:
                    g_goc = goc_map[mz]
                    break
        if g_goc is not None:
            goc_map[gname] = g_goc
            for mz in members:
                if g_fb:
                    goc_map[f"{g_fb}::{mz}"] = g_goc
                else:
                    goc_map[mz] = g_goc

    return fwl_map, fluid_map, goc_map


def _filter_df_by_block_and_system(
    df: pd.DataFrame,
    fault_blocks: Optional[List[str]] = None,
    pressure_systems: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter a DataFrame by optional FAULT_BLOCK and PRESSURE_SYSTEM lists (supports 'Unassigned')."""
    out = df
    if fault_blocks:
        allowed_fb = {
            str(b).strip().upper() for b in fault_blocks if b and str(b).strip()
        }
        if allowed_fb:
            if "FAULT_BLOCK" in out.columns:
                s = (
                    out["FAULT_BLOCK"]
                    .where(out["FAULT_BLOCK"].notna(), "")
                    .astype(str)
                    .str.strip()
                    .str.upper()
                )
                mask = s.isin(allowed_fb)
                if "UNASSIGNED" in allowed_fb:
                    mask = mask | (s == "")
                out = out[mask]
            elif "UNASSIGNED" not in allowed_fb:
                out = out.iloc[0:0]
    if pressure_systems:
        allowed_ps = {
            str(p).strip().upper() for p in pressure_systems if p and str(p).strip()
        }
        if allowed_ps:
            if "PRESSURE_SYSTEM" in out.columns:
                s = (
                    out["PRESSURE_SYSTEM"]
                    .where(out["PRESSURE_SYSTEM"].notna(), "")
                    .astype(str)
                    .str.strip()
                    .str.upper()
                )
                mask = s.isin(allowed_ps)
                if "UNASSIGNED" in allowed_ps:
                    mask = mask | (s == "")
                out = out[mask]
            elif "UNASSIGNED" not in allowed_ps:
                out = out.iloc[0:0]
    return out


STANDARD_ALIAS_MAP: Dict[str, List[str]] = {
    "GR": ["GR_EDTC", "SGR", "CGR", "GAMMA", "GRC", "GR_RAW", "GRD"],
    "RT": [
        "ILD",
        "LLD",
        "RDEP",
        "RT_HRLT",
        "RESD",
        "RLLD",
        "RTRUE",
        "RD",
        "AT90",
        "HDRS",
    ],
    "NPHI": ["TNPH", "NPOR", "CNC", "CNL", "PHIN", "NPHI_LS", "NPSS"],
    "RHOB": ["RHOZ", "ZDEN", "DEN", "BDEL", "RHOB_COMP"],
    "DTC": ["DT", "AC", "DTCO", "DT4P", "DT24", "SONIC"],
    "CALI": ["CAL", "HCAL", "CALIPER", "CALS", "DCAL"],
    "PEF": ["PE", "PEFZ", "PEFL"],
}


def _load_multi_well_dfs(
    project_id: int,
    well_names: Optional[List[str]] = None,
    min_depth: Optional[float] = None,
    max_depth: Optional[float] = None,
    zones: Optional[List[str]] = None,
    fault_blocks: Optional[List[str]] = None,
    pressure_systems: Optional[List[str]] = None,
) -> List[pd.DataFrame]:
    """Load merged DataFrames across project wells with ZONES populated from formation_tops if needed."""
    proj_summary = get_project_summary(project_id)
    all_wells = [w["name"] for w in proj_summary.get("wells", [])]
    if well_names:
        allowed = {str(w).strip() for w in well_names if str(w).strip()}
        if allowed:
            all_wells = [w for w in all_wells if w in allowed]
    if not all_wells:
        raise ValueError("No wells found or selected in project.")

    allowed_zones = {str(z).strip() for z in zones if str(z).strip()} if zones else None

    dfs: List[pd.DataFrame] = []
    for wn in all_wells:
        wdf = _get_merged_dataframe_sync(project_id, wn)
        if wdf.empty:
            continue
        wdf = wdf.copy()
        wdf["WELL_NAME"] = wn

        # Populate ZONES from formation tops if not already present or all null
        if "ZONES" not in wdf.columns or not wdf["ZONES"].notna().any():
            tops_df = None
            try:
                with get_db() as session:
                    proj = db_objects.Project.load(session, project_id=project_id)
                    anc = proj.get_well_ancillary_data(
                        resolve_db_well_name(project_id, wn)
                    )
                    tops_df = (
                        anc.get("formation_tops") if isinstance(anc, dict) else None
                    )
            except Exception:
                tops_df = None
            if (
                isinstance(tops_df, pd.DataFrame)
                and not tops_df.empty
                and "DEPTH" in wdf.columns
            ):
                wdf["ZONES"] = pd.NA
                for _, top in tops_df.iterrows():
                    try:
                        top_depth = float(top.get("depth"))
                        top_name = str(top.get("name")).strip()
                    except Exception:
                        continue
                    if not top_name:
                        continue
                    nearest_idx = (wdf["DEPTH"] - top_depth).abs().idxmin()
                    wdf.at[nearest_idx, "ZONES"] = top_name
                wdf["ZONES"] = wdf["ZONES"].ffill().bfill()

        if "ZONES" not in wdf.columns:
            wdf["ZONES"] = "ALL"
        else:
            wdf["ZONES"] = (
                wdf["ZONES"]
                .replace({"": np.nan, "nan": np.nan, "None": np.nan})
                .fillna("ALL")
                .astype(str)
            )

        if "DEPTH" in wdf.columns:
            if min_depth is not None:
                wdf = wdf[wdf["DEPTH"] >= float(min_depth)]
            if max_depth is not None:
                wdf = wdf[wdf["DEPTH"] <= float(max_depth)]

        if allowed_zones:
            wdf = wdf[wdf["ZONES"].isin(allowed_zones)]

        if fault_blocks or pressure_systems:
            wdf = _filter_df_by_block_and_system(
                wdf, fault_blocks=fault_blocks, pressure_systems=pressure_systems
            )

        if not wdf.empty:
            dfs.append(wdf)

    return dfs


def _interp_or_extrapolate_depth(
    target_md: np.ndarray, ref_md: np.ndarray, ref_tvd: np.ndarray
) -> np.ndarray:
    """Interpolate TVDSS/TVD along target_md and linearly extrapolate outside [ref_md[0], ref_md[-1]]
    using local dTVD/dMD slope (clamped to [0.1, 1.0]) so contacts/tops outside filtered intervals are not flat-clamped.
    """
    out = np.interp(target_md, ref_md, ref_tvd)
    if len(ref_md) >= 2:
        below_mask = target_md < ref_md[0]
        if np.any(below_mask):
            dmd_top = float(ref_md[min(5, len(ref_md) - 1)] - ref_md[0])
            dtvd_top = float(ref_tvd[min(5, len(ref_tvd) - 1)] - ref_tvd[0])
            slope_top = (
                float(np.clip(dtvd_top / dmd_top, 0.1, 1.0)) if dmd_top > 1e-4 else 1.0
            )
            out[below_mask] = (
                ref_tvd[0] + (target_md[below_mask] - ref_md[0]) * slope_top
            )
        above_mask = target_md > ref_md[-1]
        if np.any(above_mask):
            idx0 = max(0, len(ref_md) - 6)
            dmd_bot = float(ref_md[-1] - ref_md[idx0])
            dtvd_bot = float(ref_tvd[-1] - ref_tvd[idx0])
            slope_bot = (
                float(np.clip(dtvd_bot / dmd_bot, 0.1, 1.0)) if dmd_bot > 1e-4 else 1.0
            )
            out[above_mask] = (
                ref_tvd[-1] + (target_md[above_mask] - ref_md[-1]) * slope_bot
            )
    return out


def _align_and_interp_depth(
    md_values: np.ndarray, ref_md: np.ndarray, ref_tvd: np.ndarray
) -> np.ndarray:
    """Interpolate ref_tvd along md_values, reconciling unit differences (metres vs feet)."""
    target_md = np.asarray(md_values, dtype=float).copy()
    valid_t = target_md[np.isfinite(target_md)]
    valid_r = ref_md[np.isfinite(ref_md)]
    valid_z = ref_tvd[np.isfinite(ref_tvd)]
    med_t = float(np.median(valid_t)) if len(valid_t) > 0 else 0.0
    med_r = float(np.median(valid_r)) if len(valid_r) > 0 else 0.0
    med_z = float(np.median(valid_z)) if len(valid_z) > 0 else 0.0

    scale_back = 1.0
    # 1. Reconcile target_md scale to ref_md scale for proper interpolation bracket
    if med_t > 0 and med_r > 0:
        ratio_tr = med_t / med_r
        if 2.7 < ratio_tr < 3.7:  # target in ft, ref in m
            target_md *= 0.3048
        elif 0.27 < ratio_tr < 0.37:  # target in m, ref in ft
            target_md /= 0.3048
            scale_back = 0.3048  # ref_tvd is in ft, scale back to m to match target_md

    # 2. Check if ref_tvd itself is in ft while ref_md is in m (ratio ~ 3.28)
    if med_r > 0 and med_z > 0 and 2.5 < (med_z / med_r) < 3.8:
        ref_tvd = ref_tvd * 0.3048

    res = _interp_or_extrapolate_depth(target_md, ref_md, ref_tvd)
    return res * scale_back


def _resolve_well_tvd_array(
    md_values: np.ndarray,
    well_df: Optional[pd.DataFrame],
    surveys_df: Optional[pd.DataFrame],
    df_elev: float = 0.0,
) -> np.ndarray:
    """Resolve TVDSS array (True Vertical Depth Subsea, m) for given MD depths using TVDSS/TVD curve or directional survey.
    Returns an array of NaNs when neither a TVDSS/TVD curve nor a valid directional survey is available (never assumes TVDSS == MD).
    """
    if len(md_values) == 0:
        return np.array([], dtype=float)

    elev = float(df_elev or 0.0)
    if (
        abs(elev) < 1e-6
        and well_df is not None
        and not well_df.empty
        and "TVD" in well_df.columns
        and "TVDSS" in well_df.columns
    ):
        diff_s = (
            pd.to_numeric(well_df["TVD"], errors="coerce")
            - pd.to_numeric(well_df["TVDSS"], errors="coerce")
        ).dropna()
        if not diff_s.empty:
            elev = float(diff_s.median())

    # 1a. Explicit TVDSS curve in well_df (preferred)
    if well_df is not None and not well_df.empty and "DEPTH" in well_df.columns:
        for tvdss_col in ("TVDSS", "DEPT_TVDSS", "DEPTH_TVDSS", "TVD_SS"):
            if tvdss_col in well_df.columns and well_df[tvdss_col].notna().sum() >= 2:
                s_tvdss = pd.to_numeric(well_df[tvdss_col], errors="coerce")
                if (s_tvdss.dropna() < 0).mean() > 0.8:
                    s_tvdss = s_tvdss.abs()
                sub = (
                    pd.DataFrame(
                        {
                            "DEPTH": pd.to_numeric(well_df["DEPTH"], errors="coerce"),
                            "TVDSS": s_tvdss,
                        }
                    )
                    .dropna()
                    .sort_values("DEPTH")
                    .drop_duplicates(subset=["DEPTH"], keep="last")
                )
                if len(sub) >= 2:
                    return _align_and_interp_depth(
                        md_values,
                        sub["DEPTH"].to_numpy(dtype=float),
                        sub["TVDSS"].to_numpy(dtype=float),
                    )

        # 1b. Explicit TVD curve in well_df -> convert to TVDSS = TVD - df_elev
        for tvd_col in ("TVD", "DEPT_TVD", "DEPTH_TVD"):
            if tvd_col in well_df.columns and well_df[tvd_col].notna().sum() >= 2:
                sub = (
                    pd.DataFrame(
                        {
                            "DEPTH": pd.to_numeric(well_df["DEPTH"], errors="coerce"),
                            "TVDSS": pd.to_numeric(well_df[tvd_col], errors="coerce")
                            - elev,
                        }
                    )
                    .dropna()
                    .sort_values("DEPTH")
                    .drop_duplicates(subset=["DEPTH"], keep="last")
                )
                if len(sub) >= 2:
                    return _align_and_interp_depth(
                        md_values,
                        sub["DEPTH"].to_numpy(dtype=float),
                        sub["TVDSS"].to_numpy(dtype=float),
                    )

    # 2. Directional survey table (with surface tie-in if survey starts below surface) -> convert to TVDSS
    if isinstance(surveys_df, pd.DataFrame) and not surveys_df.empty:
        col_map = {str(c).lower(): c for c in surveys_df.columns}
        md_c = col_map.get("md") or col_map.get("depth")
        inc_c = col_map.get("inc") or col_map.get("incl") or col_map.get("inclination")
        azi_c = col_map.get("azim") or col_map.get("azi") or col_map.get("azimuth")
        tvdss_c = col_map.get("tvdss") or col_map.get("tvd_ss")
        tvd_c = tvdss_c or col_map.get("tvd")
        is_already_subsea = tvdss_c is not None and tvd_c == tvdss_c

        if md_c and tvd_c and surveys_df[tvd_c].notna().sum() >= 2:
            s_vals = pd.to_numeric(surveys_df[tvd_c], errors="coerce")
            if is_already_subsea and (s_vals.dropna() < 0).mean() > 0.8:
                s_vals = s_vals.abs()
            s_sub = (
                pd.DataFrame(
                    {
                        "md": pd.to_numeric(surveys_df[md_c], errors="coerce"),
                        "tvd": s_vals,
                    }
                )
                .dropna()
                .sort_values("md")
                .drop_duplicates(subset=["md"], keep="last")
            )
            if len(s_sub) >= 2:
                mds = s_sub["md"].to_numpy(dtype=float)
                tvds = s_sub["tvd"].to_numpy(dtype=float)
                if mds[0] > 1.0:
                    mds = np.insert(mds, 0, 0.0)
                    tvds = np.insert(tvds, 0, -elev if is_already_subsea else 0.0)
                interp_tvd = _align_and_interp_depth(md_values, mds, tvds)
                return interp_tvd if is_already_subsea else (interp_tvd - elev)

        if md_c and inc_c and azi_c:
            s_sorted = (
                pd.DataFrame(
                    {
                        "md": pd.to_numeric(surveys_df[md_c], errors="coerce"),
                        "inc": pd.to_numeric(surveys_df[inc_c], errors="coerce"),
                        "azim": pd.to_numeric(surveys_df[azi_c], errors="coerce"),
                    }
                )
                .dropna()
                .sort_values("md")
                .drop_duplicates(subset=["md"])
            )
            if len(s_sorted) >= 2:
                # Station TVD from the shared minimum-curvature helper; the
                # existing unit-reconciling interpolation is kept for MD grids.
                mds, tvds, _ = survey_tvd_stations(
                    s_sorted["md"], s_sorted["inc"], s_sorted["azim"]
                )
                if mds[0] > 0.0:
                    mds = np.insert(mds, 0, 0.0)
                    tvds = np.insert(tvds, 0, 0.0)
                return _align_and_interp_depth(md_values, mds, tvds) - elev

    # 3. No TVDSS/TVD curve and no valid directional survey -> do NOT assume TVDSS == MD
    return np.full(len(md_values), np.nan, dtype=float)


def _preserve_ori_backups_for_well(
    project_id: int, well_name: str, cols: List[str], save: bool = False
) -> List[str]:
    """Ensure full-well <CURVE>_ORI backups exist before overwriting raw curves in-place."""
    protected = {"DEPTH", "DEPT", "WELL_NAME", "ZONES", "CPORE", "CPERM"}
    full_df = _get_merged_dataframe_sync(project_id, well_name)
    if full_df.empty or "DEPTH" not in full_df.columns:
        return []
    backup_cols: Dict[str, pd.Series] = {}
    for raw_c in cols:
        c = str(raw_c).strip().upper()
        if not c or c.endswith("_ORI") or c in protected:
            continue
        ori_col = f"{c}_ORI"
        if c in full_df.columns and ori_col not in full_df.columns:
            s_orig = pd.to_numeric(full_df[c], errors="coerce")
            if s_orig.notna().any():
                backup_cols[ori_col] = s_orig
    if not backup_cols:
        return []
    b_df = pd.DataFrame({"DEPTH": full_df["DEPTH"], **backup_cols})
    if save:
        _save_curves_to_well(project_id, well_name, b_df)
    else:
        _update_in_memory_well_cache(project_id, well_name, b_df)
    return sorted(backup_cols.keys())


MODULE_PARAMS_CONFIG_KEY = "module_params"


def _merge_module_params(
    current: Any, entries: List[WorkspaceModuleParamsEntry]
) -> Dict[str, Any]:
    """Merge module parameter entries into a `module_params` mapping keyed by module then selection key."""
    import datetime as _dt

    merged: Dict[str, Any] = (
        {k: dict(v) for k, v in current.items() if isinstance(v, dict)}
        if isinstance(current, dict)
        else {}
    )
    now_iso = _dt.datetime.now(_dt.timezone.utc).isoformat()
    for entry in entries:
        module = str(entry.module or "").strip()
        sel_key = str(entry.key or "").strip()
        if not module or not sel_key:
            continue
        mod_map = dict(merged.get(module) or {})
        mod_map[sel_key] = {
            "params": entry.params or {},
            "selection": entry.selection or {},
            "label": entry.label or sel_key,
            "saved_at": now_iso,
        }
        merged[module] = mod_map
    return merged


# Demo-mode / fallback session store for project-level module parameters
_ephemeral_project_module_params: Dict[int, Dict[str, Any]] = {}


def _load_project_module_params(project_id: int) -> Tuple[Dict[str, Any], bool]:
    """Return (module_params, from_db) for a project, preferring the DB unless in demo mode."""
    if not is_demo_mode():
        try:
            with get_db() as session:
                proj = session.get(db_models.Project, project_id)
                if proj is not None:
                    cfg = proj.config_data if isinstance(proj.config_data, dict) else {}
                    mp = cfg.get(MODULE_PARAMS_CONFIG_KEY)
                    return (dict(mp) if isinstance(mp, dict) else {}), True
        except Exception:
            pass
    return dict(_ephemeral_project_module_params.get(project_id) or {}), False


def _stamp_conditioning_provenance(
    project_id: int,
    well_name: str,
    stage: str,
    payload: Dict[str, Any],
    *,
    persist: bool = False,
) -> None:
    """Record compact per-well conditioning origin & assumption metadata (ephemeral + optional DB header)."""
    from datetime import datetime, timezone

    entry = dict(payload)
    entry["updated_at"] = datetime.now(timezone.utc).isoformat()

    eph = dict(_ephemeral_well_headers.get((project_id, well_name)) or {})
    cond_eph = (
        dict(eph.get("conditioning_provenance") or {})
        if isinstance(eph.get("conditioning_provenance"), dict)
        else {}
    )
    cond_eph[stage] = entry
    eph["conditioning_provenance"] = cond_eph
    _ephemeral_well_headers[(project_id, well_name)] = eph

    if not persist:
        return

    with get_db() as session:
        well_orm = (
            session.query(db_models.Well)
            .filter(
                db_models.Well.project_id == project_id,
                db_models.Well.name == well_name,
            )
            .first()
        )
        if well_orm is not None:
            hdr = dict(well_orm.header_data or {})
            cond_db = (
                dict(hdr.get("conditioning_provenance") or {})
                if isinstance(hdr.get("conditioning_provenance"), dict)
                else {}
            )
            cond_db[stage] = entry
            hdr["conditioning_provenance"] = cond_db
            well_orm.header_data = hdr
            flag_modified(well_orm, "header_data")
            session.flush()


def _sync_well_curve_provenance_and_staleness(
    project_id: int,
    well_name: str,
    *,
    updates: Optional[List[Dict[str, Any]]] = None,
    deletes: Optional[List[str]] = None,
    restores: Optional[List[str]] = None,
    drop_ori: bool = True,
    changed_curves: Optional[List[str]] = None,
    persist: bool = True,
) -> Tuple[Dict[str, Dict[str, Any]], List[str], List[str]]:
    """Atomically update well ``curve_provenance``, propagate units, and flag relevant downstream curves stale.

    Keeps ``header_data["curve_lineage"]`` strictly immutable as the raw LAS/DLIS
    ingest ledger, syncs both DB ``header_data`` and ``_ephemeral_well_headers``
    in lockstep, and marks only physically dependent downstream curves stale via
    :func:`quick_pp.core.lineage_dag.get_downstream_curves`.
    """
    from quick_pp.core.curve_provenance import (
        build_unit_update_tuple,
        public_provenance_view,
        record_curve_deletion,
        record_curve_provenance,
        record_curve_restore,
    )
    from quick_pp.core.lineage_dag import get_downstream_curves

    updates = list(updates or [])
    deletes = [str(c).strip().upper() for c in (deletes or []) if str(c).strip()]
    restores = [str(c).strip().upper() for c in (restores or []) if str(c).strip()]
    changed = sorted(
        {str(c).strip().upper() for c in (changed_curves or []) if str(c).strip()}
    )

    db_well_name = resolve_db_well_name(project_id, well_name)
    eph_hdr = dict(
        _ephemeral_well_headers.get((project_id, well_name))
        or _ephemeral_well_headers.get((project_id, db_well_name))
        or {}
    )
    stale_downstream_names: List[str] = []
    unit_warnings: List[str] = []

    def _apply_mutations_to_header(
        base_hdr: Dict[str, Any],
        db_curve_units: Dict[str, Optional[str]],
    ) -> Tuple[Dict[str, Any], Dict[str, str]]:
        hdr_copy = dict(base_hdr or {})
        lineage = hdr_copy.get("curve_lineage")
        prov_map = (
            dict(hdr_copy.get("curve_provenance") or {})
            if isinstance(hdr_copy.get("curve_provenance"), dict)
            else {}
        )
        curve_units_map = (
            dict(hdr_copy.get("curve_units") or {})
            if isinstance(hdr_copy.get("curve_units"), dict)
            else {}
        )
        units_to_apply_db: Dict[str, str] = {}

        for del_mnem in deletes:
            prov_map = record_curve_deletion(prov_map, del_mnem, curve_lineage=lineage)
            curve_units_map.pop(del_mnem, None)

        for res_mnem in restores:
            prov_map = record_curve_restore(
                prov_map, res_mnem, drop_ori=drop_ori, curve_lineage=lineage
            )

        for upd in updates:
            dst = str(upd.get("target_curve") or "").strip().upper()
            if not dst:
                continue
            srcs = [
                str(s).strip().upper()
                for s in (upd.get("sources") or [])
                if str(s).strip()
            ]
            origin = str(upd.get("origin") or "transform").strip().lower()
            operation = upd.get("operation")
            backup_curve = upd.get("backup_curve")
            backup_source = upd.get("backup_source")
            drop_source_keys = upd.get("drop_source_keys") or ()

            primary_src = srcs[0] if srcs else dst
            db_src_u = db_curve_units.get(primary_src) or curve_units_map.get(
                primary_src
            )
            src_u, compat = build_unit_update_tuple(
                hdr_copy, primary_src, dst, db_source_unit=db_src_u
            )
            warn_msg = upd.get("unit_warning") or compat.get("warning")
            if warn_msg:
                unit_warnings.append(str(warn_msg))

            propagated_unit = str(upd.get("stored_unit") or "").strip() or (
                str(src_u).strip() if src_u else None
            )
            if propagated_unit and (dst != primary_src or dst not in curve_units_map):
                curve_units_map[dst] = propagated_unit
                units_to_apply_db[dst] = propagated_unit

            prov_map = record_curve_provenance(
                prov_map,
                target_curve=dst,
                origin=origin,
                sources=srcs or [dst],
                operation=operation,
                source_unit=src_u,
                stored_unit=propagated_unit,
                backup_curve=backup_curve,
                backup_source=backup_source,
                unit_warning=warn_msg,
                drop_source_keys=drop_source_keys,
                curve_lineage=lineage,
            )

        hdr_copy["curve_provenance"] = prov_map
        if curve_units_map:
            hdr_copy["curve_units"] = curve_units_map
        return hdr_copy, units_to_apply_db

    final_hdr: Dict[str, Any] = eph_hdr
    present_cols: Optional[List[str]] = None

    if persist and not is_demo_mode():
        with get_db() as session:
            well_orm = session.scalar(
                select(db_models.Well).filter_by(
                    project_id=project_id, name=db_well_name
                )
            )
            if well_orm is not None:
                well_curves = (
                    session.query(db_models.Curve)
                    .filter(db_models.Curve.well_id == well_orm.well_id)
                    .all()
                )
                by_mnem = {
                    str(c.mnemonic).strip().upper(): c
                    for c in well_curves
                    if c.mnemonic
                }
                present_cols = list(by_mnem.keys())
                db_units = {m: c.unit for m, c in by_mnem.items()}
                base_db_hdr = dict(well_orm.header_data or {})
                # Keep any ephemeral provenance seeded in-session if DB didn't have it yet
                if "curve_provenance" not in base_db_hdr and isinstance(
                    eph_hdr.get("curve_provenance"), dict
                ):
                    base_db_hdr["curve_provenance"] = dict(eph_hdr["curve_provenance"])

                updated_hdr, units_to_apply = _apply_mutations_to_header(
                    base_db_hdr, db_units
                )
                # Clean legacy renamed_curves keys for deleted/renamed curves
                if isinstance(updated_hdr.get("renamed_curves"), dict):
                    legacy_ren = dict(updated_hdr["renamed_curves"])
                    for d_col in deletes:
                        legacy_ren.pop(d_col, None)
                    for upd in updates:
                        for dk in upd.get("drop_source_keys") or ():
                            legacy_ren.pop(str(dk).strip().upper(), None)
                    updated_hdr["renamed_curves"] = legacy_ren

                well_orm.header_data = updated_hdr
                final_hdr = updated_hdr

                for target_m, target_u in units_to_apply.items():
                    c_obj = by_mnem.get(target_m)
                    if c_obj is not None and target_u:
                        c_obj.unit = target_u

                # Clear stale flag on directly updated target curves, then flag
                # physically dependent downstream curves via refined lineage DAG
                updated_targets = (
                    {
                        str(u.get("target_curve") or "").strip().upper()
                        for u in updates
                        if u.get("target_curve")
                    }
                    | set(restores)
                    | set(changed)
                )
                for tm in updated_targets:
                    c_obj = by_mnem.get(tm)
                    if c_obj is not None:
                        c_obj.is_stale = False

                if changed and by_mnem:
                    downstream_map = get_downstream_curves(changed, by_mnem.keys())
                    for d_mnem in sorted(downstream_map.keys()):
                        c_down = by_mnem.get(d_mnem)
                        if c_down is not None:
                            c_down.is_stale = True
                            stale_downstream_names.append(d_mnem)
                session.flush()
    else:
        final_hdr, _ = _apply_mutations_to_header(eph_hdr, {})
        eph_df = _ephemeral_wells.get(project_id, {}).get(well_name)
        if eph_df is not None and not eph_df.empty:
            present_cols = [str(c).strip().upper() for c in eph_df.columns]
            if changed:
                stale_downstream_names = sorted(
                    get_downstream_curves(changed, present_cols).keys()
                )

    # Always keep _ephemeral_well_headers synced so get_well never overlays stale provenance
    eph_sync = dict(_ephemeral_well_headers.get((project_id, well_name)) or {})
    eph_sync["curve_provenance"] = dict(final_hdr.get("curve_provenance") or {})
    if isinstance(final_hdr.get("curve_units"), dict):
        eph_sync["curve_units"] = dict(final_hdr["curve_units"])
    _ephemeral_well_headers[(project_id, well_name)] = eph_sync

    # Also clean legacy _ephemeral_well_configs["renamed_curves"] on delete
    if deletes:
        eph_cfg = _ephemeral_well_configs.get((project_id, well_name))
        if isinstance(eph_cfg, dict) and isinstance(
            eph_cfg.get("renamed_curves"), dict
        ):
            ren_copy = dict(eph_cfg["renamed_curves"])
            for d_col in deletes:
                ren_copy.pop(d_col, None)
            eph_cfg["renamed_curves"] = ren_copy

    pub_prov = public_provenance_view(
        final_hdr.get("curve_provenance"),
        curve_lineage=final_hdr.get("curve_lineage")
        if isinstance(final_hdr.get("curve_lineage"), list)
        else None,
        present_curves=present_cols,
    )
    return pub_prov, stale_downstream_names, unit_warnings


CALCULATED_CURVES_BY_GROUP: Dict[str, Tuple[str, ...]] = {
    "qaqc": (
        "BADHOLE",
        "BADHOLE_BASE",
        "BADHOLE_SEV",
        "BADHOLE_REASON",
        "BAD_HOLE",
        "BAD_HOLE_FLAG",
        "BS",
        "DCALI",
        "CALI_OVALITY",
        "RHOB_DTC_PRED",
        "RHOB_DTC_RESID",
        "GR_ENV_CORR",
        "NPHI_ENV_CORR",
        "RHOB_ENV_CORR",
        "PEF_ENV_CORR",
        "RT_ENV_CORR",
        "CALI_ENV_CORR",
        "DT_ENV_CORR",
        "INVASION_FLAG",
        "INVASION_PROFILE",
        "RXO_EST",
        "DI_EST",
        "ENV_QC_REASON",
        "HOLE_SEVERITY",
        "ENV_TEMP_C",
        "ENV_BS",
        "ENV_RM",
        "ENV_RMF",
        "ENV_RW",
        *(
            f"{log}_{sfx}"
            for log in ("GR", "NPHI", "RHOB", "PEF", "RT", "DT")
            for sfx in ("QC_CONF", "QC_STATUS", "SIGMA", "CORR_DELTA")
        ),
        "GR_NORM",
        "NPHI_NORM",
        "RHOB_NORM",
        "DTC_NORM",
        "DT_NORM",
        "RT_NORM",
        "RD_NORM",
        "CGR_NORM",
        "NPHI_HC",
        "RHOB_HC",
        "HC_FLAG",
        "SHC_INV",
        "RHOB_DEN_CORR",
        "DEN_CORR_FLAG",
        "NPHI_NEU_CORR",
        "NEU_CORR_FLAG",
        "DTC_CORR",
        "DTC_SYN",
        "DTC_CORR_FLAG",
        "DTS_CORR",
        "DTS_SYN",
        "DTS_CORR_FLAG",
        "CALI_FLAG",
        "DRHO_FLAG",
        "BOUNDS_FLAG",
        "RUGOSITY_FLAG",
        "RHOB_DTC_FLAG",
        "OVALITY_FLAG",
        "GR_ENH",
        "NPHI_ENH",
        "RHOB_ENH",
        "GR_RECON",
        "NPHI_RECON",
        "RHOB_RECON",
        "DECONV_WEIGHT",
        "GR_SYN",
        "DT_SYN",
        "RHOB_SYN",
        "NPHI_SYN",
        "RT_SYN",
        "CGR_SYN",
    ),
    "litho_poro": (
        "VSAND",
        "VSILT",
        "VCLAY",
        "VSHALE",
        "VCALC",
        "VDOLO",
        "VKAOL",
        "VFELD",
        "VANHY",
        "VGYPS",
        "VHALI",
        "VPYRI",
        "VCOAL",
        "VILLI",
        "VSMEC",
        "VCHLO",
        "VGLAUC",
        "VMUSC",
        "VBIOT",
        "VKFELD",
        "VALBI",
        "VSIDE",
        "VANKE",
        "VKERO",
        "VQUARTZ",
        "VCALCITE",
        "VDOLOMITE",
        "VSIDERITE",
        "VANHYDRITE",
        "VPYRITE",
        "VHALITE",
        "VGYPSUM",
        "VKFELDSPAR",
        "VPLAGIOCLASE",
        "VCHLORITE",
        "VILLITE",
        "VSMECTITE",
        "VKAOLINITE",
        "VGLAUCONITE",
        "COAL_FLAG",
        "VSH_GR",
        "VSH_DN",
        "VSH_SP",
        "VSH_RT",
        "VCL_GR",
        "VCL_DN",
        "PHIT",
        "PHIE",
        "PHID",
        "PHIN",
        "PHIS",
        "PHIT_SH",
        "VSH_LAM",
        "VSH_DIS",
        "VSH_STR",
        "VSAND_DIS",
        "PHIT_SAND",
        "PHISAND_TS",
        "PHIT_TS",
        "PHIE_TS",
        "RSAND_TS",
        "RT_MOD",
        "VSH_TS",
        "TS_OOB_FLAG",
        "TS_SINGULARITY_FLAG",
        "PHID_RAW_100",
        "RHO_FL",
        "RHO_FL_TIER",
        "RHO_MF",
        "SXO_EST",
        "PROJ_NPHI",
        "PROJ_RHOB",
        "PHIT_CONSTRUCTED",
        "PHIT_P10",
        "PHIT_P50",
        "PHIT_P90",
        "PHIE_P10",
        "PHIE_P50",
        "PHIE_P90",
        "VCLAY_P10",
        "VCLAY_P50",
        "VCLAY_P90",
    ),
    "perm": (
        "PERM",
        "PERM_TRANS",
        "ROCK_FLAG",
        "FZI",
        "R35",
        "RFN",
        "ROCK_FLAG_ML",
        "VDL",
        "PHI_SEC",
        "KTIM",
        "KSDR",
        "PERM_P10",
        "PERM_P50",
        "PERM_P90",
    ),
    "saturation": (
        "SWT",
        "SWE",
        "SWA",
        "SWT_ARCHIE",
        "SWT_WAXMAN",
        "SWT_SIMANDOUX",
        "SWT_INDONESIAN",
        "SWT_DUAL_WATER",
        "SWE_ARCHIE",
        "SWE_WAXMAN",
        "SWE_SIMANDOUX",
        "SWE_INDONESIAN",
        "SWE_DUAL_WATER",
        "SW_ARCHIE",
        "SW_WAXMAN",
        "SW_SIMANDOUX",
        "SW_INDONESIAN",
        "SW_DUAL_WATER",
        "SXOT",
        "SXOE",
        "SXO_TIER",
        "CBW",
        "BVWE",
        "BVW",
        "BVH",
        "BVHC",
        "BVH_RES",
        "BVH_MOV",
        "TEMP_GRAD",
        "RW",
        "B",
        "QV",
        "QV_CORE",
        "QVN",
        "M_STAR",
        "M_CALC",
        "N_CALC",
        "A_CALC",
        "VCL_OVER_PHI",
        "CWA",
        "SHF",
        "SW_SHF",
        "SWIRR",
        "SW_P10",
        "SW_P50",
        "SW_P90",
    ),
    "source_rock": (
        "TOC",
        "DELTA_LOG_R",
        "TOC_PASSEY",
        "VKERO",
        "SOURCE_ROCK_FLAG",
    ),
    "ressum": (
        "RES_FLAG",
        "PAY_FLAG",
        "PAY_FLAGS",
        "PHIT_BLK",
        "PHIE_BLK",
        "VCLAY_BLK",
        "PERM_BLK",
        "SWT_BLK",
        "BVHC_P10",
        "BVHC_P50",
        "BVHC_P90",
    ),
}


ALL_CALCULATED_CURVE_MNEMONICS: Tuple[str, ...] = tuple(
    dict.fromkeys(
        mnem for grp_cols in CALCULATED_CURVES_BY_GROUP.values() for mnem in grp_cols
    )
)
