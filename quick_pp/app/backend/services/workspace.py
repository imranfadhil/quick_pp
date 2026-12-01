"""Unified server-side Workspace Compute API.

Provides compute-by-reference endpoints for petrophysical workflows so the frontend
only sends lightweight model parameters (and optional depth/zone filters + `save` flag)
instead of round-tripping 10,000+ log rows on every parameter adjustment.
"""

import hashlib
import json
import logging
import math
import secrets
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, TypeVar

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from quick_pp.app.backend.schemas.fluid_density import FluidDensityConfig
from quick_pp.app.backend.services.ancillary import _canonical_well_token
from quick_pp.app.backend.services.database import (
    _ephemeral_well_headers,
    _ephemeral_wells,
    _get_merged_dataframe_sync,
    _merged_data_cache,
    _sanitize_for_json,
    dataframe_to_columnar,
    dataframe_to_records,
    filter_merged_dataframe,
    get_project_summary,
    invalidate_well_cache,
    reset_demo_project_state,
    resolve_db_well_name,
    write_shared_well_cache,
)
from quick_pp.app.backend.services.rock_typing import (
    _compute_fzi_data_sync,
    _resolve_vsh_series,
)
from quick_pp.app.backend.utils.auth import is_demo_mode
from quick_pp.app.backend.utils.db import get_db
from quick_pp.conditioning import DEFAULT_NOISE_CAP_MULT, harmonize_nuclear_logs
from quick_pp.config import Config
from quick_pp.core_analysis import (
    MULTIVARIATE_PREDICTOR_ORDER,
    auto_cuddy_params,
    auto_j_params,
    auto_skelt_harrison_params,
    calc_pseudo_j,
    cuddy_func,
    eval_multivariate_poroperm,
    fit_multivariate_poroperm,
    fit_poroperm_curve,
    fit_pseudo_j_params,
    inv_power_law_func,
    leverett_j,
    skelt_harrison_func,
    sw_shf_cuddy,
    sw_shf_leverett_j,
    sw_shf_pseudo_j,
    sw_skelt_harrison,
)
from quick_pp.database import models as db_models
from quick_pp.database import objects as db_objects
from quick_pp.fluid_type import estimate_fluid_properties
from quick_pp.geostatistics import (
    CloudTransformModel,
    _stable_well_seed,
    _variogram_gamma,
    compute_cloud_qc_metrics,
    fit_cloud_transform,
    fit_vertical_variogram,
    normal_score_transform,
    simulate_pfield_1d,
)
from quick_pp.las_handler import extract_las_metadata
from quick_pp.lithology import gr_index, spectral_cgr
from quick_pp.lithology.multi_mineral import MultiMineral
from quick_pp.lithology.sand_shale import SandShale
from quick_pp.lithology.sand_silt_clay import SandSiltClay
from quick_pp.lithology.thin_beds import ThinBeds
from quick_pp.machine_learning.feature_engineering import (
    coal_flagging,
    refine_coal_mask,
)
from quick_pp.permeability import (
    choo_permeability,
    coates_permeability,
    kozeny_carman_permeability,
    timur_permeability,
    tixier_permeability,
)
from quick_pp.porosity import (
    calc_secondary_porosity,
    density_porosity,
    estimate_continuous_rho_fluid,
    estimate_shale_porosity,
    neu_den_xplot_poro,
    porosity_correction_averaging,
    rho_matrix,
    sonic_porosity_hunt_raymer,
    sonic_porosity_wyllie,
)
from quick_pp.qaqc import (
    apply_environmental_corrections,
    badhole_flagging,
    den_correction,
    den_correction_params_from_endpoints,
    detect_vendor_corrected_curves,
    estimate_hc_hydrogen_index,
    handle_outer_limit,
    invaded_zone_hc_correction,
    neu_den_xplot_hc_correction,
    neu_den_xplot_hc_correction_angle,
    stratigraphic_normalization,
    sxo_hc_correction,
)
from quick_pp.ressum import calc_reservoir_summary, flag_interval
from quick_pp.rock_type import (
    apply_lucia_rfn_override,
    calc_fzi,
    calc_r35,
    calc_rfn,
    compute_phi_k_separation_metrics,
    compute_rock_flag_comparison,
    delete_saved_rt_classifier,
    find_cutoffs,
    find_cutoffs_gmm,
    find_cutoffs_lorenz,
    get_saved_rt_classifiers_status,
    predict_with_saved_rt_classifier,
    rock_typing,
    save_cached_rt_classifier,
    train_and_validate_rock_type_classifier,
)
from quick_pp.saturation import (
    archie_saturation,
    compute_continuous_m,
    dual_water_saturation,
    estimate_b_waxman_smits,
    estimate_qv,
    estimate_qvn,
    estimate_rw_temperature_salinity,
    extract_fluid_contacts_and_limits,
    fit_swirr_correlation,
    indonesian_saturation,
    optimize_fwl,
    simandoux_saturation,
    swirr_rqi,
    swirr_semilog_k,
    swirr_timur,
    waxman_smits_saturation,
)
from quick_pp.scal import (
    grain_density_from_correlation,
    grain_density_from_correlation_multivariate,
)
from quick_pp.source_rock import (
    auto_detect_shale_baseline,
    calibrate_toc_to_core,
    estimate_toc_passey,
    hood_ro_to_lom,
    passey_delta_log_r,
)
from quick_pp.uncertainty import (
    calc_stochastic_reservoir_summary,
    sample_lhs_parameters,
)
from quick_pp.upscaling import expand_blocked_logs, upscale_logs
from quick_pp.utils import nd_triangle_coords, survey_tvd_stations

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

router = APIRouter(
    prefix="/workspace/projects/{project_id}",
    tags=["Workspace Compute"],
)
logger = logging.getLogger(__name__)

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

ALL_LITHOLOGY_VOL_COLS: Tuple[str, ...] = (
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
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
                sparse_core_cols = {
                    "CPORE",
                    "CPERM",
                    "CPORE_UNSHIFTED",
                    "CPERM_UNSHIFTED",
                    "CPORE_AMB",
                    "CPERM_AIR",
                    "CPORE_ORI",
                    "CPERM_ORI",
                    "CORE_PORO",
                    "CORE_PERM",
                }
                for c in overlap_cols:
                    if c in base_df.columns:
                        if str(c).upper() in sparse_core_cols:
                            merged_mem[c] = np.where(
                                in_upd_mask,
                                merged_mem[c],
                                base_df[c],
                            )
                        else:
                            merged_mem[c] = np.where(
                                in_upd_mask & merged_mem[c].notna(),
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
) -> Optional[str]:
    """Resolve the physical column backing a canonical log mnemonic.

    Prefers the resolution-enhanced curve, then the hydrocarbon-corrected curve, then
    the raw mnemonic. Returns None when no matching column is present.
    """
    name = name.upper()
    if use_enhanced:
        enhanced = _ENHANCED_LOG_ALIASES.get(name)
        if enhanced and enhanced in df.columns and df[enhanced].notna().any():
            return enhanced
    if use_hc_corrected:
        corrected = _HC_LOG_ALIASES.get(name)
        if corrected and corrected in df.columns and df[corrected].notna().any():
            return corrected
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


def _select_nphi_rhob(
    df: pd.DataFrame,
    use_hc_corrected: bool = False,
    use_enhanced: bool = False,
) -> Tuple[pd.Series, pd.Series]:
    """Select NPHI and RHOB series (using NPHI_HC/RHOB_HC or NPHI_ENH/RHOB_ENH if requested and available)."""
    nphi_col = _resolve_log_column(
        df, "NPHI", use_hc_corrected=use_hc_corrected, use_enhanced=use_enhanced
    )
    rhob_col = _resolve_log_column(
        df, "RHOB", use_hc_corrected=use_hc_corrected, use_enhanced=use_enhanced
    )
    if nphi_col is None or rhob_col is None:
        raise ValueError(
            f"Required curves NPHI and RHOB not found in well data. Available: {list(df.columns)}"
        )
    return pd.to_numeric(df[nphi_col], errors="coerce"), pd.to_numeric(
        df[rhob_col], errors="coerce"
    )


def _resolve_multi_mineral_input_logs(
    df: pd.DataFrame,
    requested: List[str],
    use_hc_corrected: bool = False,
    use_enhanced: bool = False,
) -> Tuple[Dict[str, pd.Series], pd.Series]:
    """Resolve user-selected multi-mineral inversion logs and the valid-row mask.

    Returns a mapping of canonical log mnemonic -> numeric Series plus a boolean mask of
    rows carrying enough finite measurements to constrain the inversion. A row is valid
    when it has at least ``min(3, n_selected)`` finite measurements, so a two-curve
    selection still solves while the historical three-measurement floor is preserved
    whenever three or more curves are used. Raises ValueError when a requested curve is
    absent from the well or fewer than two curves are supplied.
    """
    logs: Dict[str, pd.Series] = {}
    missing: List[str] = []
    for name in requested:
        column = _resolve_log_column(
            df, name, use_hc_corrected=use_hc_corrected, use_enhanced=use_enhanced
        )
        if column is None:
            missing.append(name)
            continue
        logs[name] = pd.to_numeric(df[column], errors="coerce")
    if missing:
        raise ValueError(
            "Selected input log(s) not found in well data: "
            f"{', '.join(sorted(set(missing)))}. Available: {list(df.columns)}"
        )
    if len(logs) < 2:
        raise ValueError(
            "At least two input logs are required for multi-mineral inversion; "
            f"got {', '.join(logs) or 'none'}."
        )
    finite_counts = sum(series.notna() for series in logs.values())
    valid_mask = finite_counts >= min(3, len(logs))
    return logs, valid_mask


def _compute_coal_mask(
    df: pd.DataFrame,
    enable_coal_flagging: bool = False,
    coal_rhob_max: float = 2.0,
    coal_nphi_min: float = 0.30,
    coal_window_size: int = 41,
    coal_trend_factor: float = 0.05,
    coal_buffer_pts: int = 1,
    coal_bridge_gap: int = 2,
    coal_adaptive_shoulder: bool = True,
    coal_max_adaptive_pts: int = 2,
) -> pd.Series:
    """Compute boolean mask for coal intervals using raw NPHI and RHOB logs, with
    boundary buffering, gap bridging, and adaptive shoulder recovery.
    """
    if not enable_coal_flagging:
        return pd.Series(False, index=df.index, dtype=bool)
    if "NPHI" not in df.columns or "RHOB" not in df.columns:
        return pd.Series(False, index=df.index, dtype=bool)
    nphi_raw = pd.to_numeric(df["NPHI"], errors="coerce")
    rhob_raw = pd.to_numeric(df["RHOB"], errors="coerce")
    valid = nphi_raw.notna() & rhob_raw.notna()
    if not valid.any():
        return pd.Series(False, index=df.index, dtype=bool)

    tf = max(float(coal_trend_factor), 0.0)
    win = max(int(coal_window_size), 3)
    buf = max(int(coal_buffer_pts), 0)
    gap = max(int(coal_bridge_gap), 0)
    adaptive = bool(coal_adaptive_shoulder)
    max_adapt = max(int(coal_max_adaptive_pts), 0)

    if tf > 1e-6:
        flagged = coal_flagging(
            nphi_raw,
            rhob_raw,
            rhob_threshold=float(coal_rhob_max),
            nphi_threshold=float(coal_nphi_min),
            window_size=win,
            trend_factor=tf,
        )
        # Also include unequivocal thick coal beds that may exceed the rolling window width
        extreme_coal = (rhob_raw < min(float(coal_rhob_max) - 0.12, 1.85)) & (
            nphi_raw > max(float(coal_nphi_min) + 0.05, 0.38)
        )
        base_mask = ((flagged >= 0.5) | extreme_coal).fillna(False).to_numpy(dtype=bool)
    else:
        base_mask = (
            ((rhob_raw < float(coal_rhob_max)) & (nphi_raw > float(coal_nphi_min)))
            .fillna(False)
            .to_numpy(dtype=bool)
        )

    if buf > 0 or gap > 0 or adaptive:
        refined = refine_coal_mask(
            base_mask,
            rhob=rhob_raw.to_numpy(dtype=float),
            nphi=nphi_raw.to_numpy(dtype=float),
            buffer_pts=buf,
            bridge_gap=gap,
            adaptive_shoulder=adaptive,
            max_adaptive_pts=max_adapt,
            rhob_shoulder_max=min(float(coal_rhob_max) + 0.35, 2.40),
        )
        return pd.Series(refined, index=df.index, dtype=bool)

    return pd.Series(base_mask, index=df.index, dtype=bool)


def _resolve_fluid_zone_array(
    df: pd.DataFrame,
    depth: pd.Series,
    contacts: Optional[List[Dict[str, Any]]] = None,
) -> np.ndarray:
    """Classify each depth sample as 'GAS', 'OIL', or 'WATER' from fluid contacts.

    Contacts are interpreted as TVDSS depths and mapped onto the sample depths via
    the well's TVDSS curve when available, otherwise the depths are used directly.
    Samples above the shallowest hydrocarbon contact are gas, samples between the
    gas and water contacts are oil, and samples below the deepest water contact are
    water. When no usable contacts exist every sample is left unclassified ('').
    """
    n = len(df)
    zone = np.full(n, "", dtype=object)
    if not contacts:
        return zone

    def _contact_depth(name: str) -> Optional[float]:
        for c in contacts:
            c_name = str(c.get("name") or c.get("type") or "").strip().upper()
            if c_name == name and c.get("depth") is not None:
                try:
                    return float(c["depth"])
                except (TypeError, ValueError):
                    return None
        return None

    goc = _contact_depth("GOC")
    owc = _contact_depth("OWC")
    gwc = _contact_depth("GWC")
    fwl = _contact_depth("FWL")
    if goc is None and owc is None and gwc is None and fwl is None:
        return zone

    tvdss_col = next(
        (
            c
            for c in ("TVDSS", "TVD_SS", "DEPT_TVDSS", "DEPTH_TVDSS")
            if c in df.columns
        ),
        None,
    )
    if tvdss_col is not None:
        ref = pd.to_numeric(df[tvdss_col], errors="coerce")
        ref = ref.where(ref.notna(), depth)
    else:
        ref = depth
    ref_arr = ref.to_numpy(dtype=float)

    gas_base = goc if goc is not None else gwc
    water_top = owc if owc is not None else gwc
    if water_top is None:
        water_top = fwl

    with np.errstate(invalid="ignore"):
        if gas_base is not None:
            zone = np.where(ref_arr < gas_base, "GAS", zone)
        if water_top is not None:
            zone = np.where(ref_arr > water_top, "WATER", zone)
        if gas_base is not None and water_top is not None:
            zone = np.where((ref_arr >= gas_base) & (ref_arr <= water_top), "OIL", zone)
        elif gas_base is None and water_top is not None:
            zone = np.where(ref_arr <= water_top, "OIL", zone)
    return zone


def _load_well_hole_sections(project_id: int, well_name: str) -> List[Dict[str, Any]]:
    """Load hole sections (mud program intervals) for a well from ephemeral config or DB."""
    if _isolated_evaluation.get() is not None:
        return []
    eph = _ephemeral_well_configs.get(
        (project_id, well_name)
    ) or _ephemeral_well_configs.get(
        (project_id, resolve_db_well_name(project_id, well_name))
    )
    if isinstance(eph, dict) and isinstance(eph.get("hole_sections"), list):
        return list(eph["hole_sections"])
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well_obj = proj.get_well(resolve_db_well_name(project_id, well_name))
            hs_df = well_obj.get_hole_sections()
            if isinstance(hs_df, pd.DataFrame) and not hs_df.empty:
                return hs_df.to_dict(orient="records")
    except Exception:
        pass
    return []


def _synthesize_bitsize_series(
    depths: pd.Series, hole_sections: List[Dict[str, Any]]
) -> pd.Series:
    """Synthesize a depth-aligned nominal Bit Size (BS) series from hole sections."""
    d_arr = pd.to_numeric(depths, errors="coerce").to_numpy(dtype=float)
    bs_arr = np.full(len(d_arr), np.nan, dtype=float)
    for sec in hole_sections or []:
        try:
            top_v = float(sec.get("top"))
            bot_v = float(sec.get("bottom"))
            bs_v = sec.get("bit_size")
            if bs_v is None or not np.isfinite(float(bs_v)) or float(bs_v) <= 0:
                continue
            bs_f = float(bs_v)
        except (TypeError, ValueError):
            continue
        if bot_v < top_v:
            top_v, bot_v = bot_v, top_v
        mask = np.isfinite(d_arr) & (d_arr >= top_v) & (d_arr <= bot_v)
        bs_arr[mask] = bs_f
    return pd.Series(bs_arr, index=depths.index, dtype=float)


def _compute_continuous_rho_fluid(
    df: pd.DataFrame,
    depth: pd.Series,
    rhob_v: np.ndarray,
    rho_ma: np.ndarray,
    cfg: FluidDensityConfig,
    well_header: Optional[Dict[str, Any]] = None,
    contacts: Optional[List[Dict[str, Any]]] = None,
    badhole_mask: Optional[pd.Series] = None,
    hole_sections: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, np.ndarray]:
    """Run the continuous RHO_FL engine for the valid samples of a well.

    Returns depth-aligned arrays for ``PHID``, ``PHID_RAW_100``, ``RHO_FL``,
    ``RHO_MF``, ``SXO_EST``, and ``RHO_FL_TIER``. ``PHID`` falls back to the
    static density porosity when the engine cannot produce a finite value.
    """
    from quick_pp.fluid_type import estimate_fluid_properties
    from quick_pp.saturation import estimate_rw_temperature_salinity

    n = len(rhob_v)
    header = well_header or {}
    mud_type = str(cfg.mud_type).upper()

    # Depth reference for the P-T profile: prefer TVDSS/TVD, else measured depth.
    tvd_col = next(
        (
            c
            for c in ("TVDSS", "TVD_SS", "TVD", "DEPT_TVDSS", "DEPTH_TVDSS")
            if c in df.columns
        ),
        None,
    )
    if tvd_col is not None:
        tvd_v = pd.to_numeric(df[tvd_col], errors="coerce").to_numpy(dtype=float)
        tvd_v = np.where(np.isfinite(tvd_v), tvd_v, depth.to_numpy(dtype=float))
    else:
        tvd_v = depth.to_numpy(dtype=float)

    temp_curve = None
    pres_curve = None
    for name in ("TEMP", "TEMPERATURE", "ENV_TEMP_C"):
        if name in df.columns:
            cand_t = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(cand_t).any():
                temp_curve = cand_t
                break
    for name in ("PRES", "PRESSURE"):
        if name in df.columns:
            pres_curve = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
            break

    fluids = estimate_fluid_properties(
        tvd=tvd_v,
        temp_grad=cfg.temp_grad,
        surf_temp=cfg.surf_temp,
        pres_grad=cfg.pres_grad,
        surf_pres=cfg.surf_pres,
        gas_gravity=cfg.gas_gravity,
        oil_api=cfg.oil_api,
        gor=cfg.gor_scf_stb * 0.1781076067,  # scf/stb -> Sm3/Sm3
        salinity_ppm=cfg.water_salinity_ppm,
        temp_curve=temp_curve,
        pres_curve=pres_curve,
    )
    temp_arr = np.asarray(fluids["TEMP_FL"], dtype=float)
    pres_arr = np.asarray(fluids["PRES_FL"], dtype=float)

    # Apparent hydrocarbon density: blend oil/gas apparent densities using the
    # OIL_FLAG/GAS_FLAG (or VOIL/VGAS) weights when present, else default to oil.
    def _weight(name: str) -> Optional[np.ndarray]:
        col = next((c for c in df.columns if str(c).upper() == name), None)
        if col is None:
            return None
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        return np.maximum(np.nan_to_num(vals, nan=0.0), 0.0)

    oil_w = _weight("OIL_FLAG")
    if oil_w is None:
        oil_w = _weight("VOIL")
    gas_w = _weight("GAS_FLAG")
    if gas_w is None:
        gas_w = _weight("VGAS")
    if oil_w is None and gas_w is None:
        oil_frac = np.ones(n, dtype=float)
        gas_frac = np.zeros(n, dtype=float)
    else:
        oil_w = oil_w if oil_w is not None else np.zeros(n, dtype=float)
        gas_w = gas_w if gas_w is not None else np.zeros(n, dtype=float)
        total_w = oil_w + gas_w
        oil_frac = np.divide(oil_w, total_w, out=np.ones_like(oil_w), where=total_w > 0)
        gas_frac = np.divide(
            gas_w, total_w, out=np.zeros_like(gas_w), where=total_w > 0
        )
    rho_h_app = oil_frac * np.asarray(
        fluids["RHO_O_APP"], dtype=float
    ) + gas_frac * np.asarray(fluids["RHO_G_APP"], dtype=float)
    rho_h_app = np.where(np.isfinite(rho_h_app), rho_h_app, 0.75)

    # Mud-filtrate salinity: explicit config > well header > surface Rmf.
    salinity_ppm = cfg.mud_salinity_ppm
    if salinity_ppm is None:
        hdr_sal = header.get("mud_filtrate_salinity")
        if hdr_sal is not None:
            try:
                salinity_ppm = float(hdr_sal)
            except (TypeError, ValueError):
                salinity_ppm = None
    rmf_surface = cfg.rmf_surface
    if rmf_surface is None:
        hdr_rmf = header.get("rmf")
        if hdr_rmf is not None:
            try:
                rmf_surface = float(hdr_rmf)
            except (TypeError, ValueError):
                rmf_surface = None
    rmf_temp_c = cfg.rmf_meas_temp_c
    hdr_rmf_temp = header.get("rmf_temp")
    if hdr_rmf_temp is not None:
        try:
            rmf_temp_c = float(hdr_rmf_temp)
        except (TypeError, ValueError):
            rmf_temp_c = cfg.rmf_meas_temp_c

    obm_base = cfg.obm_filtrate_density
    hdr_mf_density = header.get("mud_filtrate_density")
    if mud_type in ("OBM", "SBM") and hdr_mf_density is not None:
        try:
            obm_base = float(hdr_mf_density)
        except (TypeError, ValueError):
            obm_base = cfg.obm_filtrate_density

    # Resistivity curves for the tier routing.
    def _curve(name: Optional[str]) -> Optional[np.ndarray]:
        if not name:
            return None
        col = name if name in df.columns else None
        if col is None:
            upper = name.upper()
            col = next((c for c in df.columns if str(c).upper() == upper), None)
        if col is None:
            return None
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        return vals if np.isfinite(vals).any() else None

    rxo_req = (cfg.rxo_curve or "").strip().upper()
    if rxo_req == "NONE":
        rxo = None
    elif rxo_req and rxo_req != "AUTO":
        rxo = _curve(cfg.rxo_curve)
    else:
        rxo = None
        for cand in (
            "RXO",
            "RXOZ",
            "MSFL",
            "RXO_EST",
            "RMLL",
            "MLL",
            "MCFL",
            "RS",
            "RSHAL",
            "RSHA",
            "LLS",
            "SFL",
            "RLA1",
        ):
            rxo = _curve(cand)
            if rxo is not None:
                break
    rt = _curve(cfg.rt_curve)
    if rt is None:
        for cand in (
            "RT_ENV_CORR",
            *Config.CANONICAL_CURVE_ALIASES.get("RT", ("RT",)),
        ):
            rt = _curve(cand)
            if rt is not None:
                break

    # Downhole Rw for the Sw fallback.
    if cfg.rw is not None and cfg.rw > 0:
        rw_downhole = np.full(n, float(cfg.rw), dtype=float)
    else:
        rw_downhole = np.asarray(
            estimate_rw_temperature_salinity(
                temp_arr, max(cfg.water_salinity_ppm, 100.0)
            ),
            dtype=float,
        ).ravel()

    # Downhole Rmf for the Tier 1 Archie Sxo: prefer measured surface Rmf
    # converted to formation temperature via Arps' equation, else derive from
    # WBM salinity via Bateman-Konen, else fall back to ENV_RMF if present.
    from quick_pp.environment import arps_resistivity, rw_from_salinity

    rmf_downhole = None
    if mud_type == "WBM":
        if rmf_surface is not None and rmf_surface > 0:
            rmf_downhole = np.asarray(
                arps_resistivity(rmf_surface, rmf_temp_c, temp_arr), dtype=float
            ).ravel()
        elif salinity_ppm is not None and np.isfinite(salinity_ppm):
            rmf_downhole = np.asarray(
                rw_from_salinity(temp_arr, salinity_ppm), dtype=float
            ).ravel()
        else:
            rmf_downhole = _curve("ENV_RMF")

    fluid_zone = _resolve_fluid_zone_array(df, depth, contacts)
    badhole_arr = (
        badhole_mask.to_numpy(dtype=bool)
        if badhole_mask is not None
        else np.zeros(n, dtype=bool)
    )

    # Apply per-interval mud properties from Hole Sections when enabled and available
    if getattr(cfg, "use_hole_sections", True) and hole_sections:
        d_arr = pd.to_numeric(depth, errors="coerce").to_numpy(dtype=float)
        sec_mud_types = np.full(n, mud_type, dtype=object)
        default_sal = float(salinity_ppm) if salinity_ppm is not None else np.nan
        sec_sal = np.full(n, default_sal, dtype=float)
        sec_rmf = np.full(
            n,
            float(rmf_surface)
            if (rmf_surface is not None and rmf_surface > 0)
            else np.nan,
            dtype=float,
        )
        sec_rmf_t = np.full(n, float(rmf_temp_c), dtype=float)
        sec_filt_den = np.full(n, np.nan, dtype=float)
        any_matched = False
        for sec in hole_sections:
            try:
                t_v = float(sec.get("top"))
                b_v = float(sec.get("bottom"))
            except (TypeError, ValueError):
                continue
            if b_v < t_v:
                t_v, b_v = b_v, t_v
            sel = np.isfinite(d_arr) & (d_arr >= t_v) & (d_arr <= b_v)
            if not sel.any():
                continue
            any_matched = True
            s_mt = str(sec.get("mud_type") or mud_type).strip().upper()
            if s_mt in ("WBM", "OBM", "SBM"):
                sec_mud_types[sel] = s_mt
            s_sal = sec.get("mud_salinity")
            if s_sal is not None and np.isfinite(float(s_sal)):
                sec_sal[sel] = float(s_sal)
            s_rmf = sec.get("rmf")
            if s_rmf is not None and np.isfinite(float(s_rmf)) and float(s_rmf) > 0:
                sec_rmf[sel] = float(s_rmf)
            s_rmft = sec.get("rmf_temp")
            if s_rmft is not None and np.isfinite(float(s_rmft)):
                sec_rmf_t[sel] = float(s_rmft)
            s_fden = sec.get("filtrate_density")
            if s_fden is not None and np.isfinite(float(s_fden)) and float(s_fden) > 0:
                sec_filt_den[sel] = float(s_fden)

        if any_matched:
            from quick_pp.environment import arps_resistivity
            from quick_pp.porosity import salinity_from_rmf

            is_obm_mask = np.isin(sec_mud_types, ["OBM", "SBM"])
            # Back-fill WBM salinity from section Rmf where salinity wasn't explicitly set
            need_sal = (~is_obm_mask) & (~np.isfinite(sec_sal)) & np.isfinite(sec_rmf)
            if need_sal.any():
                for idx_s in np.flatnonzero(need_sal):
                    sec_sal[idx_s] = salinity_from_rmf(
                        float(sec_rmf[idx_s]), float(sec_rmf_t[idx_s])
                    )

            rmf_dh_sec = np.full(n, np.nan, dtype=float)
            has_s_rmf = (~is_obm_mask) & np.isfinite(sec_rmf) & (sec_rmf > 0)
            if has_s_rmf.any():
                rmf_dh_sec[has_s_rmf] = arps_resistivity(
                    sec_rmf[has_s_rmf], sec_rmf_t[has_s_rmf], temp_arr[has_s_rmf]
                )
            need_rmf_dh = (
                (~is_obm_mask) & (~np.isfinite(rmf_dh_sec)) & np.isfinite(sec_sal)
            )
            if need_rmf_dh.any():
                rmf_dh_sec[need_rmf_dh] = rw_from_salinity(
                    temp_arr[need_rmf_dh], sec_sal[need_rmf_dh]
                )

            def _run_slice(mask: np.ndarray, m_type: str) -> Dict[str, np.ndarray]:
                sal_in = (
                    None
                    if m_type != "WBM"
                    else np.where(np.isfinite(sec_sal[mask]), sec_sal[mask], 5000.0)
                )
                rmf_dh_in = None if m_type != "WBM" else rmf_dh_sec[mask]
                fden_slice = sec_filt_den[mask]
                if m_type != "WBM" and np.isfinite(fden_slice).any():
                    obm_in: Any = np.where(
                        np.isfinite(fden_slice), fden_slice, float(obm_base)
                    )
                else:
                    obm_in = obm_base
                rho_mf_ovr = (
                    fden_slice
                    if (m_type == "WBM" and np.isfinite(fden_slice).any())
                    else None
                )
                return estimate_continuous_rho_fluid(
                    rhob=rhob_v[mask],
                    rhoma=rho_ma[mask] if np.ndim(rho_ma) > 0 else rho_ma,
                    tvd=tvd_v[mask],
                    temp_c=temp_arr[mask],
                    pressure_mpa=pres_arr[mask],
                    mud_type=m_type,
                    salinity_ppm=sal_in,
                    rmf=None,
                    rmf_temp_c=rmf_temp_c,
                    obm_base_density=obm_in,
                    rho_mf_override=rho_mf_ovr,
                    rho_w=None,
                    rho_h_app=rho_h_app[mask],
                    rxo=rxo[mask] if rxo is not None else None,
                    rt=rt[mask] if rt is not None else None,
                    rmf_downhole=rmf_dh_in,
                    rw_downhole=rw_downhole[mask],
                    badhole_flag=badhole_arr[mask],
                    fluid_zone=fluid_zone[mask],
                    a=cfg.a,
                    m=cfg.m,
                    n=cfg.n,
                    flush_exponent=cfg.flush_exponent,
                    default_shr_gas=cfg.default_shr_gas,
                    default_shr_oil=cfg.default_shr_oil,
                    max_iter=cfg.max_iter,
                    tol=cfg.tol,
                )

            if is_obm_mask.all():
                return _run_slice(np.ones(n, dtype=bool), "OBM")
            if (~is_obm_mask).all():
                return _run_slice(np.ones(n, dtype=bool), "WBM")
            wbm_mask = ~is_obm_mask
            res_w = _run_slice(wbm_mask, "WBM")
            res_o = _run_slice(is_obm_mask, "OBM")
            combined_res: Dict[str, np.ndarray] = {}
            for k in res_w.keys():
                arr = np.empty(n, dtype=res_w[k].dtype)
                arr[wbm_mask] = res_w[k]
                arr[is_obm_mask] = res_o[k]
                combined_res[k] = arr
            return combined_res

    result = estimate_continuous_rho_fluid(
        rhob=rhob_v,
        rhoma=rho_ma,
        tvd=tvd_v,
        temp_c=temp_arr,
        pressure_mpa=pres_arr,
        mud_type=mud_type,
        salinity_ppm=salinity_ppm,
        rmf=rmf_surface,
        rmf_temp_c=rmf_temp_c,
        obm_base_density=obm_base,
        rho_w=None,
        rho_h_app=rho_h_app,
        rxo=rxo,
        rt=rt,
        rmf_downhole=rmf_downhole,
        rw_downhole=rw_downhole,
        badhole_flag=badhole_arr,
        fluid_zone=fluid_zone,
        a=cfg.a,
        m=cfg.m,
        n=cfg.n,
        flush_exponent=cfg.flush_exponent,
        default_shr_gas=cfg.default_shr_gas,
        default_shr_oil=cfg.default_shr_oil,
        max_iter=cfg.max_iter,
        tol=cfg.tol,
    )
    return result


def _resolve_grain_density_driver(df: pd.DataFrame, preferred: str) -> Optional[str]:
    """Resolve the grain-density correlation driver column (CGR preferred, GR fallback).

    Matches case-insensitively, trying the preferred column first, then CGR, SGR, GR, GAMMA.
    """
    fallbacks = ("CGR", "SGR", "GR", "GAMMA")
    upper_map = {str(c).upper(): c for c in df.columns}
    for candidate in (preferred, *fallbacks):
        key = str(candidate or "").upper()
        if key and key in upper_map:
            return upper_map[key]
    return None


def _resolve_log_column_exact(df: pd.DataFrame, name: str) -> Optional[str]:
    """Resolve an exact log column case-insensitively (no substitution)."""
    key = str(name or "").upper()
    if not key:
        return None
    for col in df.columns:
        if str(col).upper() == key:
            return col
    return None


def _apply_grain_density_correlation(
    df: pd.DataFrame,
    valid_mask: pd.Series,
    cfg: Any,
) -> Optional[np.ndarray]:
    """Predict a continuous matrix density from a calibrated (multi-)log correlation.

    Handles both payload shapes:

    * multi-log ridge/Huber (``driver_cols`` + ``coef``/``center``/``scale``) via
      :func:`grain_density_from_correlation_multivariate`, and
    * the single anchored gamma driver via :func:`grain_density_from_correlation`.

    Args:
        df (pd.DataFrame): Full well dataframe (unfiltered by `valid_mask`).
        valid_mask (pd.Series): Boolean mask of rows included in the porosity computation.
        cfg: Calibrated correlation payload (``GrainDensityCorrelation``).

    Returns:
        np.ndarray | None: Predicted rho_ma aligned with the masked rows, or None when a
        requested driver is unavailable in the dataframe.
    """
    selection = valid_mask.to_numpy()

    driver_cols = list(getattr(cfg, "driver_cols", []) or [])
    coef = list(getattr(cfg, "coef", []) or [])
    scale = list(getattr(cfg, "scale", []) or [])
    if driver_cols and coef and scale and len(coef) == len(driver_cols):
        names = [str(n) for n in driver_cols]
        resolved = [_resolve_log_column_exact(df, n) for n in names]
        if any(col is None for col in resolved):
            return None
        matrix = np.column_stack(
            [
                pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)[selection]
                for col in resolved
            ]
        )
        center = list(getattr(cfg, "center", []) or [])
        if len(center) != len(names):
            center = [0.0] * len(names)
        intercept = getattr(cfg, "intercept", None)
        fit = {
            "driver_names": names,
            "center": center,
            "scale": scale,
            "coef": coef,
            "intercept": (
                float(intercept) if intercept is not None else float(cfg.rho_ma_clean)
            ),
            "rho_ma_clean": float(cfg.rho_ma_clean),
            "rho_ma_min": float(cfg.rho_ma_min),
            "rho_ma_max": float(cfg.rho_ma_max),
        }
        return np.asarray(
            grain_density_from_correlation_multivariate(
                matrix, fit, driver_names=names
            ),
            dtype=float,
        )

    driver_col = _resolve_grain_density_driver(df, cfg.driver_col)
    if driver_col is None:
        return None
    driver_v = pd.to_numeric(df[driver_col], errors="coerce").to_numpy(dtype=float)[
        selection
    ]
    return np.asarray(
        grain_density_from_correlation(
            driver_v,
            rho_ma_clean=cfg.rho_ma_clean,
            k=cfg.k,
            driver_clean=cfg.driver_clean,
            rho_ma_min=cfg.rho_ma_min,
            rho_ma_max=cfg.rho_ma_max,
        ),
        dtype=float,
    )


def _resolve_baseline_badhole_mask(
    df: pd.DataFrame, auto_detect_if_missing: bool = False
) -> pd.Series:
    """Resolve pristine baseline boolean mask for badhole intervals prior to interactive manual overrides."""
    for col in ("BADHOLE_BASE", "BADHOLE_QAQC", "BADHOLE_RAW"):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().any():
                return (s.fillna(0.0) >= 0.5).astype(bool)

    # If no explicit BADHOLE_BASE exists, but CALI is available, prefer physical badhole detection
    # from caliper / DRHO to establish the physical baseline, avoiding contamination from previous manual overrides.
    cali_cands = [c for c in ("CALI", "CAL", "C13", "C24") if c in df.columns]
    if cali_cands:
        try:
            bh_df = badhole_flagging(
                df,
                thold=2.0,
                use_cali=True,
                auto_bitsize=True,
                use_drho=True,
                drho_threshold=0.15,
            )
            if "BADHOLE" in bh_df.columns:
                return (
                    pd.to_numeric(bh_df["BADHOLE"], errors="coerce")
                    .reindex(df.index)
                    .fillna(0.0)
                    >= 0.5
                ).astype(bool)
        except Exception:
            pass

    for col in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG"):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().any():
                return (s.fillna(0.0) >= 0.5).astype(bool)
    if auto_detect_if_missing:
        try:
            bh_df = badhole_flagging(
                df,
                thold=2.0,
                use_cali=True,
                auto_bitsize=True,
                use_drho=True,
                drho_threshold=0.15,
            )
            if "BADHOLE" in bh_df.columns:
                return (
                    pd.to_numeric(bh_df["BADHOLE"], errors="coerce")
                    .reindex(df.index)
                    .fillna(0.0)
                    >= 0.5
                ).astype(bool)
        except Exception:
            pass
    return pd.Series(False, index=df.index, dtype=bool)


def _resolve_badhole_mask(
    df: pd.DataFrame, auto_detect_if_missing: bool = False
) -> pd.Series:
    """Resolve boolean mask for badhole intervals from BADHOLE or on-the-fly detection."""
    return _resolve_baseline_badhole_mask(
        df, auto_detect_if_missing=auto_detect_if_missing
    )


def _resolve_baseline_coal_mask(
    df: pd.DataFrame,
    enable_coal_flagging: bool = False,
    coal_rhob_max: float = 2.0,
    coal_nphi_min: float = 0.30,
    coal_window_size: int = 41,
    coal_trend_factor: float = 0.05,
    coal_buffer_pts: int = 1,
    coal_bridge_gap: int = 2,
    coal_adaptive_shoulder: bool = True,
) -> pd.Series:
    """Resolve pristine baseline boolean mask for coal intervals prior to interactive manual overrides."""
    if enable_coal_flagging:
        return _compute_coal_mask(
            df,
            enable_coal_flagging=True,
            coal_rhob_max=coal_rhob_max,
            coal_nphi_min=coal_nphi_min,
            coal_window_size=coal_window_size,
            coal_trend_factor=coal_trend_factor,
            coal_buffer_pts=coal_buffer_pts,
            coal_bridge_gap=coal_bridge_gap,
            coal_adaptive_shoulder=coal_adaptive_shoulder,
        )
    for col in ("COAL_FLAG_BASE", "COAL_FLAG_RAW"):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().any():
                return (s.fillna(0.0) >= 0.5).astype(bool)
    return pd.Series(False, index=df.index, dtype=bool)


def _compute_vsh_gr_series(
    df: pd.DataFrame,
    gr_clean: Optional[float] = None,
    gr_clay: Optional[float] = None,
    use_enhanced: bool = False,
    gamma_source: str = "gr",
    gamma_curve: str = "CGR",
    thorium_curve: str = "THOR",
    potassium_curve: str = "POTA",
    gamma_clean: Optional[float] = None,
    gamma_shale: Optional[float] = None,
    cgr_th_coefficient: float = 4.0,
    cgr_k_coefficient: float = 16.0,
) -> pd.Series:
    """Compute calibrated VSH_GR series in [0, 1] from GR/CGR endpoints, existing VSH_GR curve, or auto-normalized gr_index.

    When ``use_enhanced`` is set and ``GR_ENH`` is populated, the resolution-enhanced
    gamma ray is used in place of the raw ``GR``.
    """
    out = pd.Series(np.nan, index=df.index, dtype=float)
    source = (gamma_source or "gr").strip().lower()

    if source == "derived_cgr":
        th_name = (thorium_curve or "THOR").strip().upper()
        k_name = (potassium_curve or "POTA").strip().upper()
        if th_name in df.columns and k_name in df.columns:
            gr_s = pd.Series(
                spectral_cgr(
                    pd.to_numeric(df[th_name], errors="coerce"),
                    pd.to_numeric(df[k_name], errors="coerce"),
                    float(cgr_th_coefficient),
                    float(cgr_k_coefficient),
                ),
                index=df.index,
            )
            clean = gamma_clean if gamma_clean is not None else gr_clean
            shale = gamma_shale if gamma_shale is not None else gr_clay
            if (
                clean is not None
                and shale is not None
                and abs(float(shale) - float(clean)) > 1e-6
            ):
                valid_gr = gr_s.notna()
                if valid_gr.any():
                    out.loc[valid_gr] = (
                        (gr_s.loc[valid_gr] - float(clean))
                        / (float(shale) - float(clean))
                    ).clip(0.0, 1.0)
                    return out
            valid_gr = gr_s.notna()
            if valid_gr.any():
                vsh_arr = np.asarray(
                    gr_index(gr_s.loc[valid_gr].reset_index(drop=True)), dtype=float
                ).ravel()
                out.loc[valid_gr] = np.clip(vsh_arr, 0.0, 1.0)
                return out

    elif source == "cgr":
        curve_name = (gamma_curve or "CGR").strip().upper()
        if curve_name in df.columns:
            gr_s = pd.to_numeric(df[curve_name], errors="coerce")
            clean = gamma_clean if gamma_clean is not None else gr_clean
            shale = gamma_shale if gamma_shale is not None else gr_clay
            if (
                clean is not None
                and shale is not None
                and abs(float(shale) - float(clean)) > 1e-6
            ):
                valid_gr = gr_s.notna()
                if valid_gr.any():
                    out.loc[valid_gr] = (
                        (gr_s.loc[valid_gr] - float(clean))
                        / (float(shale) - float(clean))
                    ).clip(0.0, 1.0)
                    return out
            valid_gr = gr_s.notna()
            if valid_gr.any():
                vsh_arr = np.asarray(
                    gr_index(gr_s.loc[valid_gr].reset_index(drop=True)), dtype=float
                ).ravel()
                out.loc[valid_gr] = np.clip(vsh_arr, 0.0, 1.0)
                return out

    gr_col = "GR"
    if use_enhanced and "GR_ENH" in df.columns and df["GR_ENH"].notna().any():
        gr_col = "GR_ENH"
    clean = gr_clean if gr_clean is not None else gamma_clean
    shale = gr_clay if gr_clay is not None else gamma_shale
    if (
        gr_col in df.columns
        and clean is not None
        and shale is not None
        and abs(float(shale) - float(clean)) > 1e-6
    ):
        gr_s = pd.to_numeric(df[gr_col], errors="coerce")
        valid_gr = gr_s.notna()
        if valid_gr.any():
            out.loc[valid_gr] = (
                (gr_s.loc[valid_gr] - float(clean)) / (float(shale) - float(clean))
            ).clip(0.0, 1.0)
            return out
    if "VSH_GR" in df.columns:
        vsh_existing = pd.to_numeric(df["VSH_GR"], errors="coerce")
        if vsh_existing.notna().any():
            return vsh_existing.clip(0.0, 1.0)
    if gr_col not in df.columns:
        return out
    gr_s = pd.to_numeric(df[gr_col], errors="coerce")
    valid_gr = gr_s.notna()
    if not valid_gr.any():
        return out
    vsh_arr = np.asarray(
        gr_index(gr_s.loc[valid_gr].reset_index(drop=True)), dtype=float
    ).ravel()
    out.loc[valid_gr] = np.clip(vsh_arr, 0.0, 1.0)
    return out


def _compute_vsh_from_request(
    df: pd.DataFrame,
    req: Any,
    use_enhanced: bool = False,
) -> pd.Series:
    return _compute_vsh_gr_series(
        df,
        gr_clean=getattr(req, "gr_clean", None),
        gr_clay=getattr(req, "gr_clay", None),
        use_enhanced=use_enhanced,
        gamma_source=getattr(req, "gamma_source", "gr"),
        gamma_curve=getattr(req, "gamma_curve", "CGR"),
        thorium_curve=getattr(req, "thorium_curve", "THOR"),
        potassium_curve=getattr(req, "potassium_curve", "POTA"),
        gamma_clean=getattr(req, "gamma_clean", None),
        gamma_shale=getattr(req, "gamma_shale", None),
        cgr_th_coefficient=getattr(req, "cgr_th_coefficient", 4.0),
        cgr_k_coefficient=getattr(req, "cgr_k_coefficient", 16.0),
    )


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class WorkspaceFilterBase(BaseModel):
    min_depth: Optional[float] = Field(None, description="Minimum depth filter")
    max_depth: Optional[float] = Field(None, description="Maximum depth filter")
    zones: Optional[List[str]] = Field(None, description="List of zone names to filter")
    save: bool = Field(
        False, description="Persist computed curves to the database immediately"
    )


class QcWeightedInputsMixin(BaseModel):
    """Input conditioning & bypass flags (raw _ORI backups, *_NORM, *_ENV_CORR, and *_QC_CONF weighting)."""

    confidence_weighting: bool = Field(
        True,
        description="Blend GR/NPHI/RHOB/RT/DTC toward a local high-confidence trend by <LOG>_QC_CONF",
    )
    use_env_corrected: bool = Field(
        True,
        description="Use <LOG>_ENV_CORR as the input curve when it exists",
    )
    use_raw_ori_logs: bool = Field(
        False,
        description="Bypass in-place curve edits by substituting <LOG>_ORI backup curves when present",
    )
    use_normalized_logs: bool = Field(
        False,
        description="Substitute stratigraphic normalized <LOG>_NORM curves when present",
    )
    qc_good_conf: float = Field(0.8, ge=0.0, le=1.0)
    qc_min_conf: float = Field(0.2, ge=0.0, le=1.0)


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


def _apply_qc_weighted_inputs(df: pd.DataFrame, req: Any) -> pd.DataFrame:
    """Apply non-destructive input curve conditioning / bypass switches on an in-memory copy.

    1. ``use_raw_ori_logs``: Substitutes ``<CURVE>_ORI`` for ``<CURVE>`` (excluding core plug
       backups ``CPORE_ORI``/``CPERM_ORI``) so downstream modules can bypass in-place edits.
    2. ``use_normalized_logs``: Substitutes ``<LOG>_NORM`` when present (skipped if ``use_raw_ori_logs``).
    3. ``use_env_corrected`` / ``confidence_weighting``: Substitutes ``<QC>_ENV_CORR`` and/or
       blends by ``<QC>_QC_CONF`` (RT blended in log10 space).
    """
    use_ori = bool(getattr(req, "use_raw_ori_logs", False))
    use_norm = bool(getattr(req, "use_normalized_logs", False)) and not use_ori
    use_conf = bool(getattr(req, "confidence_weighting", False))
    use_env = bool(getattr(req, "use_env_corrected", False))

    if not (use_ori or use_norm or use_conf or use_env):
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
                raw_s = pd.to_numeric(out[log], errors="coerce")
                out[log] = norm_s.fillna(raw_s)
            else:
                out[log] = norm_s
            applied_norm.append(log)
        if applied_norm:
            out.attrs["normalized_inputs"] = applied_norm

    if not use_conf and not use_env:
        return out

    from quick_pp.borehole_corrections import confidence_weighted_curve

    applied: List[str] = []
    depth = out["DEPTH"].to_numpy(dtype=float) if "DEPTH" in out.columns else None
    for log, qc in _QC_WEIGHTED_LOGS.items():
        if log in restored_ori or log not in out.columns:
            continue
        conf_col, corr_col, status_col = (
            f"{qc}_QC_CONF",
            f"{qc}_ENV_CORR",
            f"{qc}_QC_STATUS",
        )
        has_conf = (
            conf_col in out.columns
            and pd.to_numeric(out[conf_col], errors="coerce").notna().any()
        )
        corr_present = corr_col in out.columns
        corr_s = pd.to_numeric(out[corr_col], errors="coerce") if corr_present else None
        is_masking_log = log in ("PEF", "DTC")
        has_corr = corr_present and (
            is_masking_log or (corr_s is not None and corr_s.notna().any())
        )
        if not has_conf and not (has_corr and use_env):
            continue
        raw = pd.to_numeric(out[log], errors="coerce")
        base = raw
        if use_env and has_corr and corr_s is not None:
            if is_masking_log and status_col in out.columns:
                st_s = pd.to_numeric(out[status_col], errors="coerce")
                # Preserve intentional NaN masking on unreliable (status == 2) PEF/DT samples
                masked_unrel = (st_s == 2) & corr_s.isna()
                base = corr_s.fillna(raw).where(~masked_unrel, np.nan)
            else:
                base = corr_s.fillna(raw)
        if use_conf and has_conf and log != "PEF":
            conf = pd.to_numeric(out[conf_col], errors="coerce").fillna(1.0)
            if log == "RT":
                lb = np.log10(base.clip(lower=1e-3))
                blended = confidence_weighted_curve(
                    lb, conf, depth, req.qc_good_conf, req.qc_min_conf
                )
                new = pd.Series(10.0 ** blended.to_numpy(), index=out.index)
            else:
                new = confidence_weighted_curve(
                    base, conf, depth, req.qc_good_conf, req.qc_min_conf
                )
                new.index = out.index
        else:
            new = base
        if out is df:
            out = df.copy()
        out[log] = new if is_masking_log else new.where(raw.notna() | new.notna())
        applied.append(log)
    if applied:
        out.attrs["qc_weighted_inputs"] = applied
    return out


class WorkspaceBadholeRequest(WorkspaceFilterBase):
    use_hole_sections: bool = Field(
        True,
        description="Use nominal bit sizes per depth interval from Hole Sections table when available (False = manual/auto override)",
    )
    use_cali: bool = Field(
        True, description="Flag badhole using Differential Caliper |CALI - BS|"
    )
    cali_threshold: float = Field(
        2.0, description="Max allowable |CALI - BS| before flagging badhole (inches)"
    )
    auto_bitsize: bool = Field(
        True,
        description="Auto-estimate bit size per hole section from CALI when BS is absent",
    )
    bitsize_default: float = Field(
        8.5, description="Nominal/fallback bit size (inches)"
    )
    use_drho: bool = Field(
        True, description="Flag badhole using Density Correction |DRHO|"
    )
    drho_threshold: float = Field(
        0.15, description="Max allowable |DRHO| before flagging badhole (g/cc)"
    )
    use_rhob_nphi: bool = Field(
        False, description="Flag badhole using RHOB/NPHI pad standoff bounds"
    )
    rhob_min: float = Field(1.95, description="Min valid bulk density (g/cc)")
    rhob_max: float = Field(2.95, description="Max valid bulk density (g/cc)")
    nphi_max: float = Field(0.45, description="Max valid neutron porosity (v/v)")
    exclude_coal: bool = Field(
        True, description="Exclude coal seams from RHOB/NPHI bound and rugosity flags"
    )
    use_rugosity: bool = Field(
        False,
        description="Flag local borehole rugosity spikes from rolling RHOB/CALI trends",
    )
    rugosity_window: int = Field(
        21, description="Rolling window size (samples) for rugosity spike detection"
    )
    rhob_trend_factor: float = Field(
        0.05,
        description="Fractional drop below rolling RHOB median to flag washout spike",
    )
    cali_spike_threshold: float = Field(
        0.5, description="Local caliper spike deviation from rolling median (inches)"
    )
    cali_deriv_threshold: float = Field(
        0.0,
        ge=0.0,
        description="Depth-normalized |d(CALI)/d(DEPTH)| rugosity threshold (in/depth-unit); 0 disables",
    )

    @field_validator("cali_deriv_threshold", mode="before")
    @classmethod
    def _none_deriv_threshold_disables(cls, value: Any) -> Any:
        # Clients send null when the derivative check is off; treat as disabled.
        return 0.0 if value is None else value


class GammaParameters(BaseModel):
    gamma_source: str = Field("GR", description="GR, CGR curve, or derived_cgr")
    gamma_curve: str = Field("CGR", description="Explicit CGR curve mnemonic")
    thorium_curve: str = Field("THOR", description="Thorium curve in ppm")
    potassium_curve: str = Field("POTA", description="Potassium curve in percent")
    gamma_clean: float = Field(20.0)
    gamma_shale: float = Field(120.0)
    cgr_th_coefficient: float = Field(
        4.0, description="gAPI per ppm Th; verify calibration"
    )
    cgr_k_coefficient: float = Field(
        16.0, description="gAPI per percent K; verify calibration"
    )


def _resolve_constant_hi_hc(req: "WorkspaceHCCorrectionRequest") -> float:
    """Return the constant-mode HC hydrogen index: explicit override or density-based estimate."""
    if req.hi_hc is not None:
        return float(req.hi_hc)
    return float(estimate_hc_hydrogen_index(float(req.rho_hc), req.hc_fluid_type))


class WorkspaceHCCorrectionRequest(
    WorkspaceFilterBase, GammaParameters, QcWeightedInputsMixin
):
    dry_sand_point: Tuple[float, float] = Field((-0.02, 2.65))
    dry_silt_point: Optional[Tuple[float, float]] = Field(None)
    dry_clay_point: Tuple[float, float] = Field((0.33, 2.7))
    water_point: Tuple[float, float] = Field((1.0, 1.0))
    model: str = Field(
        "sand_shale", description="Lithology model ('sand_shale' or 'ssc')"
    )
    corr_angle: Optional[float] = Field(
        None,
        description="Explicit correction angle (degrees). If omitted, calculated from rho_water, rho_hc, hi_hc.",
    )
    rho_water: float = Field(1.0, description="Water density (g/cc)")
    rho_hc: float = Field(0.8, description="Hydrocarbon density (g/cc)")
    hi_hc: Optional[float] = Field(
        None,
        ge=0.0,
        description=(
            "Hydrocarbon hydrogen index override (v/v). If omitted, it is estimated "
            "from rho_hc and hc_fluid_type (constant mode)."
        ),
    )
    hc_fluid_type: Literal["auto", "gas", "oil"] = Field(
        "auto",
        description="HC phase used to estimate hi_hc from rho_hc when hi_hc is omitted",
    )
    mode: Literal["constant", "dynamic"] = Field(
        "constant", description="Constant fluid properties or dynamic P-T EOS modeling"
    )
    correction_method: Literal[
        "crossplot", "invaded_zone_standard", "sxo_flushed_zone"
    ] = Field("crossplot", description="Hydrocarbon correction formulation")
    mud_type: Optional[Literal["WBM", "OBM", "SBM"]] = Field(
        None,
        description="Mud type override ('WBM', 'OBM', 'SBM') for invaded-zone / Sxo HC correction",
    )
    hi_mf: Optional[float] = Field(
        None, gt=0, description="Optional mud-filtrate hydrogen index override (v/v)"
    )
    shale_cutoff: Optional[float] = Field(
        0.50,
        ge=0.0,
        le=1.0,
        description="Vsh cutoff above which Sxo HC correction leaves non-reservoir shales unchanged",
    )
    mud_filtrate_density: Optional[float] = Field(
        None, gt=0, description="Mud-filtrate density from well metadata (g/cc)"
    )
    mud_filtrate_salinity: Optional[float] = Field(
        None,
        ge=0,
        le=1_000_000,
        description="Mud-filtrate salinity from well metadata (ppm)",
    )
    lithology_coeff: float = Field(
        1.0, ge=0, description="Lithology coefficient for neutron excavation effect"
    )
    use_apparent_elec_density: bool = Field(
        False,
        description="Use apparent electron density when deriving correction angles",
    )
    allow_md_as_tvd: bool = Field(
        False,
        description=(
            "When true, allows falling back to measured depth (DEPTH) as TVD for "
            "vertical wells that have neither a TVD/TVDSS curve nor a directional survey."
        ),
    )
    temp_grad: float = Field(
        30.0, ge=5.0, le=100.0, description="Temperature gradient (°C/km)"
    )
    surf_temp: float = Field(
        25.0, ge=0.0, le=60.0, description="Surface temperature (°C)"
    )
    pres_grad: float = Field(
        10.2, ge=5.0, le=25.0, description="Pressure gradient (MPa/km)"
    )
    surf_pres: float = Field(
        0.1013, ge=0.0, le=5.0, description="Absolute surface pressure (MPa)"
    )
    gas_gravity: float = Field(0.65, ge=0.55, le=1.5)
    oil_api: float = Field(35.0, ge=5.0, le=70.0)
    gor: float = Field(100.0, ge=0.0, le=5000.0, description="Solution GOR (Sm³/Sm³)")
    salinity_ppm: float = Field(30000.0, ge=0.0, le=350000.0)
    buffer: float = Field(
        0.0,
        description="Flagging tolerance (crossplot distance along matrix-clay line); only widens HC flagging",
    )
    flag_mode: str = Field(
        "strict",
        description=(
            "'strict': flag only points beyond the clean-sand line; "
            "'vsh_gr': also flag points whose crossplot clay estimate in target_mode "
            "is below VSH_GR - vsh_tol (shaly gas sands)"
        ),
    )
    vsh_tol: float = Field(
        0.05, description="Vshale tolerance used when flag_mode='vsh_gr'"
    )
    target_mode: str = Field(
        "bulk",
        description="Interpret VSH_GR as 'bulk' clay volume (default) or 'solid' clay fraction of solids",
    )
    gr_clean: Optional[float] = Field(None, description="Clean sand GR endpoint (API)")
    gr_clay: Optional[float] = Field(None, description="Shale GR endpoint (API)")
    enable_coal_flagging: bool = Field(
        False, description="Flag coal beds and exclude them from HC shift"
    )
    coal_rhob_max: float = Field(2.0, description="Max bulk density for coal (g/cc)")
    coal_nphi_min: float = Field(
        0.30, description="Min neutron porosity for coal (v/v)"
    )
    coal_window_size: int = Field(41, description="Rolling window size for coal trend")
    coal_trend_factor: float = Field(
        0.05, description="Rolling trend deviation factor for coal (0 = threshold only)"
    )
    coal_buffer_pts: int = Field(
        1, ge=0, le=10, description="Buffer samples at top and bottom of coal seam"
    )
    coal_bridge_gap: int = Field(
        2,
        ge=0,
        le=10,
        description="Maximum sample gap to bridge between adjacent coal seams",
    )
    coal_adaptive_shoulder: bool = Field(
        True,
        description="Enable adaptive gradient shoulder recovery for coal boundaries",
    )
    badhole_treatment: str = Field(
        "none",
        description="How to treat BADHOLE intervals: 'none', 'vsh_gr', 'interpolate', or 'ignore'",
    )
    manual_overrides: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Optional interval manual overrides for coal and badhole flagging: [{'id': str, 'top': float, 'bottom': float, 'coal_mode': Optional[str], 'badhole_mode': Optional[str], 'target': Optional[str], 'action': Optional[str], 'enabled': Optional[bool], 'comment': Optional[str]}]",
    )


class WorkspaceDenCorrectionRequest(
    WorkspaceFilterBase, GammaParameters, QcWeightedInputsMixin
):
    dry_sand_point: Tuple[float, float] = Field((-0.02, 2.65))
    dry_clay_point: Tuple[float, float] = Field((0.33, 2.7))
    rho_water: float = Field(1.0, description="Water density (g/cc)")
    sync_endpoints: bool = Field(
        True,
        description="Synchronize rho_ma, phin_sh, and phid_sh with dry_sand_point and dry_clay_point",
    )
    rho_ma: float = Field(2.65, description="Matrix density override (g/cc)")
    phin_sh: float = Field(0.33, description="Shale neutron porosity override (v/v)")
    phid_sh: float = Field(0.05, description="Shale density porosity override (v/v)")
    scope: str = Field(
        "vsh_mismatch",
        description="Correction scope: 'vsh_mismatch', 'badhole_only', or 'full'",
    )
    vsh_mismatch_threshold: float = Field(
        0.15,
        description="Min |VSH_DN - VSH_GR| to trigger density reconstruction when scope=='vsh_mismatch'",
    )
    gr_clean: Optional[float] = Field(None, description="Clean sand GR endpoint (API)")
    gr_clay: Optional[float] = Field(None, description="Shale GR endpoint (API)")
    enable_coal_flagging: bool = Field(
        False, description="Flag coal beds and exclude them from density reconstruction"
    )
    coal_rhob_max: float = Field(2.0, description="Max bulk density for coal (g/cc)")
    coal_nphi_min: float = Field(
        0.30, description="Min neutron porosity for coal (v/v)"
    )
    coal_window_size: int = Field(41, description="Rolling window size for coal trend")
    coal_trend_factor: float = Field(
        0.05, description="Rolling trend deviation factor for coal (0 = threshold only)"
    )
    coal_buffer_pts: int = Field(
        1, ge=0, le=10, description="Buffer samples at top and bottom of coal seam"
    )
    coal_bridge_gap: int = Field(
        2,
        ge=0,
        le=10,
        description="Maximum sample gap to bridge between adjacent coal seams",
    )
    coal_adaptive_shoulder: bool = Field(
        True,
        description="Enable adaptive gradient shoulder recovery for coal boundaries",
    )
    protect_hc_rows: bool = Field(
        True,
        description=(
            "Skip samples already flagged by hydrocarbon correction (HC_FLAG == 1) and "
            "preserve their NPHI_HC/RHOB_HC/HC_FLAG values"
        ),
    )


class WorkspaceLithologyRequest(
    WorkspaceFilterBase, GammaParameters, QcWeightedInputsMixin
):
    model: str = Field(
        "ssc",
        description="Lithology model: 'ssc', 'sand_shale', 'multi_mineral', or 'vsh_gr'",
    )
    use_hc_corrected: bool = Field(
        False, description="Use NPHI_HC and RHOB_HC curves if present"
    )
    use_enhanced_logs: bool = Field(
        False,
        description="Use resolution-enhanced GR_ENH/NPHI_ENH/RHOB_ENH curves when present",
    )
    dry_sand_point: Tuple[float, float] = Field((-0.02, 2.65))
    dry_silt_point: Tuple[Optional[float], Optional[float]] = Field((None, 2.68))
    dry_clay_point: Tuple[Optional[float], Optional[float]] = Field((0.33, 2.7))
    fluid_point: Tuple[float, float] = Field((1.0, 1.0))
    wet_clay_point: Tuple[Optional[float], Optional[float]] = Field((None, None))
    silt_line_angle: float = Field(119.0)
    minerals: List[str] = Field(
        default_factory=lambda: ["QUARTZ", "CALCITE", "DOLOMITE", "SHALE"]
    )
    input_logs: Optional[List[str]] = Field(
        None,
        description=(
            "Log curves fed to the multi-mineral inversion (e.g. ['PEF', 'THOR', 'POTA']). "
            "Defaults to every available curve among GR, NPHI, RHOB, PEF, DTC, POTA, THOR, URAN. "
            "Use this to exclude logs affected by heavy minerals or hot sand (e.g. drop GR/NPHI/RHOB)."
        ),
    )
    phi_max: float = Field(
        0.40,
        description="Maximum total porosity ceiling (v/v) for multi-mineral simplex",
        ge=0.05,
        le=0.60,
    )
    linearize_pef: bool = Field(
        False,
        description="Linearize PEF via volumetric cross-section U = PEF * RHOB",
    )
    rt_curve: Optional[str] = Field(
        None,
        description="Deep resistivity curve mnemonic override (e.g. 'RT', 'RD', 'RDEP', 'LLD')",
    )
    porosity_method: str = Field("density")
    gr_clean: Optional[float] = Field(None, description="Clean sand GR endpoint (API)")
    gr_clay: Optional[float] = Field(None, description="Shale GR endpoint (API)")
    auto_scale: bool = Field(True)
    enable_coal_flagging: bool = Field(
        False, description="Flag coal intervals and assign VCOAL=1, other minerals=0"
    )
    coal_rhob_max: float = Field(2.0, description="Max bulk density for coal (g/cc)")
    coal_nphi_min: float = Field(
        0.30, description="Min neutron porosity for coal (v/v)"
    )
    coal_window_size: int = Field(41, description="Rolling window size for coal trend")
    coal_trend_factor: float = Field(
        0.05, description="Rolling trend deviation factor for coal (0 = threshold only)"
    )
    coal_buffer_pts: int = Field(
        1, ge=0, le=10, description="Buffer samples at top and bottom of coal seam"
    )
    coal_bridge_gap: int = Field(
        2,
        ge=0,
        le=10,
        description="Maximum sample gap to bridge between adjacent coal seams",
    )
    coal_adaptive_shoulder: bool = Field(
        True,
        description="Enable adaptive gradient shoulder recovery for coal boundaries",
    )
    badhole_treatment: str = Field(
        "none",
        description="How to treat BADHOLE intervals: 'none', 'vsh_gr', 'interpolate', or 'ignore'",
    )
    manual_overrides: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Optional interval manual overrides for coal and badhole flagging: [{'id': str, 'top': float, 'bottom': float, 'coal_mode': Optional[str], 'badhole_mode': Optional[str], 'target': Optional[str], 'action': Optional[str], 'enabled': Optional[bool], 'comment': Optional[str]}]",
    )


class GrainDensityCorrelation(BaseModel):
    """Project-scoped calibrated grain/matrix density correlation.

    Applies a core-calibrated trend to override the mineral-model matrix density when
    computing density porosity. Two forms are supported:

    1. Single anchored driver (``driver_col`` + ``k``)::

           rho_ma(z) = rho_ma_clean + k * (driver(z) - driver_clean)

    2. Multi-log ridge/Huber fit (``driver_cols`` + ``coef``/``center``/``scale``)::

           rho_ma(z) = intercept + sum_j coef_j * (driver_j(z) - center_j) / scale_j

    Use the multivariate form when the gamma driver is heteroscedastic (GR/CGR/SGR mix
    K/Th/U sources), adding RHOB, NPHI, the Burke M-parameter, or acoustic impedance as
    co-drivers. Calibrated once per project via the SCAL
    ``/scal/grain_density_correlation(_multivariate)`` endpoints.
    """

    enabled: bool = Field(
        False, description="Apply the calibrated grain density correlation to rho_ma."
    )
    driver_col: str = Field(
        "CGR",
        description=(
            "Single-driver log curve for the anchored correlation. Resolved case-insensitively "
            "with fallbacks CGR, SGR, GR, GAMMA. Ignored when ``driver_cols`` is populated."
        ),
    )
    driver_cols: List[str] = Field(
        default_factory=list,
        description=(
            "Multi-log driver columns for the ridge/Huber correlation, in the same order as "
            "``coef``/``center``/``scale``. When non-empty, overrides ``driver_col``."
        ),
    )
    coef: List[float] = Field(
        default_factory=list,
        description="Standardized ridge coefficients per driver (g/cc per standardized unit).",
    )
    center: List[float] = Field(
        default_factory=list,
        description="Robust driver centers used for standardization.",
    )
    scale: List[float] = Field(
        default_factory=list,
        description="Robust driver IQR scales used for standardization.",
    )
    intercept: Optional[float] = Field(
        None,
        description=(
            "Fitted clean-sand intercept for the multi-log form (g/cc). Defaults to "
            "``rho_ma_clean`` when omitted."
        ),
    )
    rho_ma_clean: float = Field(
        2.65, gt=0.0, description="Clean-sand grain density anchor (g/cc)."
    )
    k: float = Field(
        0.0, description="Calibrated single-driver slope (g/cc per driver unit)."
    )
    driver_clean: float = Field(
        0.0, description="Driver reading of the clean/low-clay end member."
    )
    rho_ma_min: float = Field(
        2.55, gt=0.0, description="Lower physical clamp for predicted rho_ma (g/cc)."
    )
    rho_ma_max: float = Field(
        3.00, gt=0.0, description="Upper physical clamp for predicted rho_ma (g/cc)."
    )


class WorkspacePorosityRequest(
    WorkspaceFilterBase, GammaParameters, QcWeightedInputsMixin
):
    method: Literal[
        "den",
        "neu_den",
        "sonic_wyllie",
        "sonic_hunt_raymer",
        "avg_weighted",
        "avg_arithmetic",
        "avg_gaymard",
    ] = Field("den", description="Total porosity calculation method")
    sonic_fluid_dt: float = Field(
        190.0, gt=0, allow_inf_nan=False, description="Fluid sonic transit time (us/ft)"
    )

    @field_validator("method", mode="before")
    @classmethod
    def normalize_method(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip().lower()
            return {
                "density": "den",
                "neutron_density": "neu_den",
                "xplot": "neu_den",
            }.get(value, value)
        return value

    lithology_model: Optional[str] = Field(
        None,
        description="Active lithology model ('ssc', 'sand_shale', 'multi_mineral', 'vsh_gr') so porosity uses matching mineral volumes",
    )
    crossplot_model: str = Field(
        "ssc", description="Crossplot model passed to neu_den_xplot_poro"
    )
    use_hc_corrected: bool = Field(
        False, description="Use NPHI_HC and RHOB_HC curves if present"
    )
    use_enhanced_logs: bool = Field(
        False,
        description="Use resolution-enhanced GR_ENH/NPHI_ENH/RHOB_ENH curves when present",
    )
    dry_sand_point: Tuple[float, float] = Field((-0.02, 2.65))
    dry_silt_point: Tuple[Optional[float], Optional[float]] = Field((None, 2.68))
    dry_clay_point: Tuple[Optional[float], Optional[float]] = Field((0.33, 2.7))
    fluid_point: Tuple[float, float] = Field((1.0, 1.0))
    wet_clay_point: Tuple[Optional[float], Optional[float]] = Field((None, None))
    silt_line_angle: float = Field(119.0)
    gr_clean: Optional[float] = Field(None, description="Clean sand GR endpoint (API)")
    gr_clay: Optional[float] = Field(None, description="Shale GR endpoint (API)")
    enable_coal_flagging: bool = Field(
        False, description="Zero out PHIT and PHIE in flagged coal intervals"
    )
    coal_rhob_max: float = Field(2.0, description="Max bulk density for coal (g/cc)")
    coal_nphi_min: float = Field(
        0.30, description="Min neutron porosity for coal (v/v)"
    )
    coal_window_size: int = Field(41, description="Rolling window size for coal trend")
    coal_trend_factor: float = Field(
        0.05, description="Rolling trend deviation factor for coal (0 = threshold only)"
    )
    coal_buffer_pts: int = Field(
        1, ge=0, le=10, description="Buffer samples at top and bottom of coal seam"
    )
    coal_bridge_gap: int = Field(
        2,
        ge=0,
        le=10,
        description="Maximum sample gap to bridge between adjacent coal seams",
    )
    coal_adaptive_shoulder: bool = Field(
        True,
        description="Enable adaptive gradient shoulder recovery for coal boundaries",
    )
    badhole_treatment: str = Field(
        "none",
        description="How to treat BADHOLE intervals: 'none', 'vsh_gr', 'interpolate', or 'ignore'",
    )
    manual_overrides: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Optional interval manual overrides for coal and badhole flagging: [{'id': str, 'top': float, 'bottom': float, 'coal_mode': Optional[str], 'badhole_mode': Optional[str], 'target': Optional[str], 'action': Optional[str], 'enabled': Optional[bool], 'comment': Optional[str]}]",
    )
    fluid_density: Optional[FluidDensityConfig] = Field(
        None,
        description=(
            "Continuous apparent fluid density (RHO_FL) engine configuration. "
            "When omitted or mode='static', the legacy scalar fluid_point density is used."
        ),
    )
    grain_density_correlation: Optional[GrainDensityCorrelation] = Field(
        None,
        description=(
            "Project-scoped calibrated grain density correlation. When enabled, overrides the "
            "mineral-model matrix density (rho_ma) with the calibrated trend before computing "
            "density porosity. Supports a single anchored driver or a multi-log ridge/Huber fit."
        ),
    )


class WorkspaceThomasStieberRequest(WorkspaceFilterBase, QcWeightedInputsMixin):
    use_hc_corrected: bool = Field(
        True, description="Use NPHI_HC and RHOB_HC curves if present"
    )
    use_enhanced_logs: bool = Field(
        False,
        description="Use resolution-enhanced NPHI_ENH/RHOB_ENH/GR_ENH curves when present",
    )
    use_existing_phit_vsh: bool = Field(
        True,
        description="Use existing evaluated PHIT and VCLAY/VSHALE curves if present",
    )
    dry_sand_poro: float = Field(0.28, description="Clean sand endpoint porosity (v/v)")
    dry_shale_poro: float = Field(
        0.10, description="Pure shale endpoint porosity (v/v)"
    )
    dry_sand_point: Tuple[float, float] = Field((-0.02, 2.65))
    dry_clay_point: Tuple[float, float] = Field((0.33, 2.7))
    fluid_point: Tuple[float, float] = Field((1.0, 1.0))
    rsand: float = Field(
        20.0, description="Hagiwara sand lamina resistivity Rsand (ohm.m)"
    )
    rv_shale: float = Field(
        4.0, description="Hagiwara vertical shale resistivity Rv_shale (ohm.m)"
    )
    rh_shale: float = Field(
        1.5, description="Hagiwara horizontal shale resistivity Rh_shale (ohm.m)"
    )
    theta: float = Field(
        0.0, description="Relative dip / wellbore deviation angle theta (degrees)"
    )
    estimate_structural_shale: bool = Field(
        True,
        description="Classify grain-replacing (structural) shale above the laminated line and emit VSH_STR / PHIT_TS / PHIE_TS / PHISAND_TS",
    )


class WorkspaceResolutionEnhancementRequest(WorkspaceFilterBase):
    """1D constrained deconvolution and inter-sensor resolution harmonization settings."""

    mode: Literal["enhance_all", "match_finest"] = Field(
        "enhance_all",
        description="'enhance_all' sharpens every curve onto the Nyquist floor; 'match_finest' matches the finest intrinsic tool resolution",
    )
    method: Literal["constrained_huber", "wiener"] = Field(
        "constrained_huber",
        description="'constrained_huber' (production, edge-preserving) or 'wiener' (fast preview)",
    )
    target_fwhm_m: Optional[float] = Field(
        None,
        gt=0,
        description="Explicit target vertical resolution (m); overrides mode",
    )
    curves: Optional[List[str]] = Field(
        None,
        description="Restrict processing to these mnemonics (default GR, NPHI, RHOB)",
    )
    nyquist_factor: float = Field(
        2.0,
        gt=0,
        description="Multiplier applied to the depth step for the target-resolution floor",
    )
    lambda_reg: Optional[float] = Field(
        None,
        ge=0,
        description="Explicit Huber regularization weight; auto-tuned per curve when omitted",
    )
    lambda_vol: float = Field(
        0.05, ge=0, description="Rolling bulk-volume conservation tether weight"
    )
    morozov_tau: float = Field(
        1.05, gt=0, description="Morozov discrepancy target multiplier"
    )
    huber_delta_mult: float = Field(
        2.0,
        gt=0,
        description="Huber threshold multiplier applied to the noise estimate",
    )
    volume_window_m: float = Field(
        3.0, gt=0, description="Rolling bulk-volume averaging window (m)"
    )
    noise_cap_mult: Optional[float] = Field(
        DEFAULT_NOISE_CAP_MULT,
        gt=0,
        description=(
            "Cap on the MAD noise estimate as a multiple of the tool noise floor; "
            "omit or null to disable the cap"
        ),
    )
    resample_nonuniform: bool = Field(
        True,
        description="Linearly resample onto a uniform grid when the depth step is not uniform",
    )
    check_alignment: bool = Field(
        True,
        description="Run the inter-log micro-depth alignment diagnostic on the outputs",
    )


class WorkspaceSourceRockRequest(WorkspaceFilterBase):
    res_curve: Optional[str] = Field(
        None, description="Resistivity curve mnemonic (default 'RD')"
    )
    poro_curve: Optional[str] = Field(
        None, description="Porosity curve mnemonic (default 'DT', 'RHOB', or 'NPHI')"
    )
    porosity_type: str = Field(
        "sonic", description="Porosity log type: 'sonic', 'density', or 'neutron'"
    )
    r_baseline: float = Field(
        2.0, description="Baseline resistivity in lean shale (ohm.m)"
    )
    poro_baseline: float = Field(
        80.0,
        description="Baseline porosity log value in lean shale (us/ft, g/cc, or v/v)",
    )
    scaling_coeff: Optional[float] = Field(
        None, description="Custom scaling coefficient"
    )
    maturity_mode: str = Field("lom", description="Maturity input mode: 'lom' or 'ro'")
    lom: Optional[float] = Field(
        10.5, description="Level of Organic Metamorphism (typically 6 - 14)"
    )
    ro: Optional[float] = Field(None, description="Vitrinite reflectance (Ro %)")
    toc_baseline: float = Field(
        0.8, description="Background non-source TOC in lean shale (wt%)"
    )
    clamp_negative: bool = Field(
        True, description="Clamp TOC to toc_baseline when Delta Log R is negative"
    )
    use_enhanced_logs: bool = Field(
        False, description="Use resolution-enhanced logs if present"
    )
    auto_detect_baseline: bool = Field(
        False, description="Whether to auto-detect shale baseline values"
    )


class WorkspacePermeabilityRequest(WorkspaceFilterBase):
    lithology_model: Optional[str] = Field(None, description="Active lithology model")
    method: str = Field(
        "choo",
        description="Permeability model: 'choo', 'timur', 'tixier', 'coates', or 'kozeny_carman'",
    )
    m: float = Field(2.0, description="Cementation/tortuosity exponent")
    A: float = Field(1e6, description="Choo constant A")
    B: float = Field(3.0, description="Choo constant B")
    C: float = Field(2.0, description="Choo constant C")
    s: float = Field(0.01, description="Kozeny-Carman specific surface area factor")
    swirr: float = Field(
        0.2, description="Irreducible water saturation for Timur/Tixier/Coates"
    )
    depths: Optional[List[float]] = Field(
        None, description="Optional client-side depth array fallback"
    )
    rt: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side RT (resistivity) array fallback"
    )
    phit: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side PHIT array fallback"
    )
    vclay: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VCLAY array fallback"
    )
    vshale: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side bulk VSHALE array fallback"
    )
    vsilt: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSILT array fallback"
    )
    use_thomas_stieber: bool = Field(
        False,
        description="Use Thomas-Stieber sand-lamina porosity (PHIT_SAND) and dispersed clay (VSH_DIS) weighted by (1 - VSH_LAM)",
    )
    phit_sand: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side PHIT_SAND array fallback"
    )
    vsh_lam: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_LAM array fallback"
    )
    vsh_dis: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_DIS array fallback"
    )
    vsh_str: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_STR array fallback"
    )


class WorkspaceSaturationRequest(WorkspaceFilterBase, QcWeightedInputsMixin):
    lithology_model: Optional[str] = Field(None, description="Active lithology model")
    use_enhanced_logs: bool = Field(
        False,
        description="Use resolution-enhanced GR_ENH/NPHI_ENH/RHOB_ENH curves when present",
    )
    method: Literal[
        "archie", "waxman_smits", "simandoux", "indonesian", "dual_water"
    ] = Field(
        "archie",
        description="Primary saturation curve to save: 'archie', 'waxman_smits', 'simandoux', 'indonesian', or 'dual_water'",
    )
    rw_mode: str = Field(
        "salinity_temp",
        description="Rw source mode: 'salinity_temp' (from salinity & geothermal gradient) or 'pickett' (constant Rw override)",
    )
    meas_system: str = Field("metric", description="'metric' or 'imperial'")
    water_salinity: float = Field(35000.0, description="Formation water salinity (ppm)")
    temp_gradient: float = Field(
        30.0, description="Geothermal temperature gradient (Â°C/km or Â°F/kft)"
    )
    surface_temp: float = Field(25.0, description="Surface temperature (Â°C or Â°F)")
    m: float = Field(2.0, description="Archie/Waxman-Smits cementation exponent m")
    a: float = Field(1.0, description="Tortuosity factor a")
    n: float = Field(2.0, description="Saturation exponent n")
    m_slope: float = Field(
        0.0, description="Optional Waxman-Smits m* slope vs VCLAY/PHIT"
    )
    water_leg_slope: Optional[float] = Field(
        None, description="Optional linear slope a for continuous m = a*phi + b"
    )
    water_leg_intercept: Optional[float] = Field(
        None, description="Optional linear intercept b for continuous m = a*phi + b"
    )
    continuous_m_model: str = Field(
        "calibrated",
        description="Continuous m model: 'calibrated' (water-leg fit), 'borai' (1987), or 'shell_lucia' (1983)",
    )
    apply_continuous_m: bool = Field(
        False,
        description="Apply continuous m(phi) = slope*phi + intercept across models",
    )
    rw: Optional[float] = Field(None, description="Explicit Rw override (ohm.m)")
    b_intercept: Optional[float] = Field(
        None, description="Optional Waxman-Smits m* intercept override (defaults to m)"
    )
    qv_method: Literal["cec", "qvn", "crossplot"] = Field(
        "cec",
        description="Qv estimation method: 'cec' (from cec_clay & rho_dry_clay), 'qvn' (Juhasz normalized Qvn), or 'crossplot' (crossplot-calibrated effective CEC)",
    )
    cec_clay: float = Field(0.1, description="Clay cation exchange capacity (meq/g)")
    rho_dry_clay: float = Field(2.71, description="Dry clay bulk density (g/cc)")
    rsh: float = Field(
        2.0,
        gt=0,
        description="Shale resistivity used by Simandoux and Indonesian (ohm.m)",
    )
    swb: float = Field(
        0.2,
        ge=0,
        le=1,
        description="Bound-water saturation used by Dual Water (fraction)",
    )
    rwb: float = Field(
        0.1, gt=0, description="Bound-water resistivity used by Dual Water (ohm.m)"
    )
    depths: Optional[List[float]] = Field(
        None, description="Optional client-side depth array fallback"
    )
    rt: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side RT (resistivity) array fallback"
    )
    phit: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side PHIT array fallback"
    )
    vclay: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VCLAY array fallback"
    )
    vshale: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side bulk VSHALE array fallback"
    )
    use_thomas_stieber: bool = Field(
        False,
        description="Use Thomas-Stieber thin-bed inputs (PHIT_SAND, VSH_DIS, RSAND_TS) for saturation evaluation",
    )
    phit_sand: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side PHIT_SAND array fallback"
    )
    vsh_lam: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_LAM array fallback"
    )
    vsh_dis: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_DIS array fallback"
    )
    vsh_str: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side VSH_STR array fallback"
    )
    rsand_ts: Optional[List[Optional[float]]] = Field(
        None, description="Optional client-side RSAND_TS array fallback"
    )
    fluid_typing_method: Optional[str] = Field(
        "neutron_density",
        description="Log-based fluid typing method: 'neutron_density', 'rho_hc', 'sonic_vp_vs', 'mud_gas', 'oil_only', 'gas_only', or 'none'",
    )
    gas_crossover_cutoff: float = Field(
        0.04,
        description="Neutron-density crossover cutoff (Delta_Phi = Phi_D - Phi_N) for gas identification",
    )
    rho_hc_cutoff: float = Field(
        0.40,
        description="Apparent hydrocarbon density cutoff (g/cc) below which fluid is gas",
    )
    vp_vs_cutoff: float = Field(
        1.60,
        description="Compressional to shear velocity ratio (Vp/Vs) cutoff below which fluid is gas",
    )
    sw_pay_cutoff: float = Field(
        0.65, description="Maximum water saturation for hydrocarbon pay"
    )
    phit_cutoff: float = Field(0.05, description="Minimum porosity for reservoir rock")
    vsh_cutoff: float = Field(
        0.50, description="Maximum shale volume for reservoir rock"
    )
    enforce_fluid_segregation: bool = Field(
        True, description="Enforce physical gravity segregation (gas above oil)"
    )
    allow_unconfirmed: bool = Field(
        True,
        description="Cater for unconfirmed fluid types in ambiguous crossover/density/sonic intervals",
    )
    manual_overrides: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Optional interval manual overrides for FLUID_TYPE and SWT: [{'id': str, 'top': float, 'bottom': float, 'fluid_type': Optional[str], 'swt_mode': Optional[str], 'swt_value': Optional[float], 'comment': Optional[str]}]",
    )


class WorkspaceReservoirSummaryRequest(WorkspaceFilterBase):
    lithology_model: Optional[str] = Field(None, description="Active lithology model")
    cut_offs: Dict[str, float] = Field(
        default_factory=lambda: {"VSHALE": 0.4, "PHIT": 0.05, "SWT": 0.8}
    )
    perm_source: Literal["auto", "perm_trans", "perm"] = Field(
        "auto",
        description="Permeability curve preference: 'auto' (PERM_TRANS then PERM), 'perm_trans', or 'perm' (bypass PERM_TRANS)",
    )
    include_upscaling: bool = Field(False)
    cell_size: float = Field(1.0)
    by_zone: bool = Field(True)
    perm_method: str = Field("geometric")
    omega: float = Field(0.33)
    include_uncertainty: bool = Field(False)
    n_samples: int = Field(100)
    save: bool = Field(False, description="Persist cutoffs into well config")


class WorkspaceMultiWellVolumetricsRequest(WorkspaceFilterBase):
    cut_offs: Dict[str, float] = Field(
        default_factory=lambda: {"VSHALE": 0.4, "PHIT": 0.05, "SWT": 0.8}
    )
    mode: str = Field(
        "area",
        description="Volumetric calculation mode: 'area' (acres & ft) or 'grv' (10^6 m^3 & NTG)",
    )
    compute_oil: bool = Field(True, description="Compute STOIIP and recoverable oil")
    compute_gas: bool = Field(
        True, description="Compute GIIP, associated gas, and recoverable gas"
    )
    well_names: Optional[List[str]] = Field(
        None, description="Optional subset of well names to include"
    )
    zone_params: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="Zone-specific volumetric and PVT bounds (area/grv, bo, bg, rs, rf_oil, rf_gas)",
    )
    n_samples: int = Field(
        5000,
        ge=100,
        le=50000,
        description="Number of Latin Hypercube Monte Carlo realizations",
    )
    seed: Optional[int] = Field(42, description="Random seed")
    contact_source: str = Field(
        "inherit",
        description="Fluid contact source: 'inherit' (from Step 5 SHF/FPT), 'custom' (user specified), or 'manual'",
    )
    reservoir_type: str = Field(
        "auto",
        description="Reservoir fluid type: 'auto' (determined from contacts), 'oil_only', 'gas_only', or 'oil_and_gas'",
    )
    owc: Optional[float] = Field(None, description="Oil-Water Contact (TVDSS, m)")
    goc: Optional[float] = Field(None, description="Gas-Oil Contact (TVDSS, m)")
    gwc: Optional[float] = Field(None, description="Gas-Water Contact (TVDSS, m)")
    contacts_by_zone: Dict[str, Dict[str, Optional[float]]] = Field(
        default_factory=dict,
        description="Per-zone fluid contact overrides {zone: {'owc': val, 'goc': val, 'gwc': val}}",
    )
    saturation_method: str = Field(
        "log_average",
        description="Water saturation calculation method: 'log_average' (lumped log distribution) or 'shf' (1D Hypsometric Saturation-Height Function)",
    )
    perm_source: Literal["auto", "perm_trans", "perm"] = Field(
        "auto",
        description="Permeability curve source: 'auto' (PERM_TRANS then PERM), 'perm_trans', or 'perm' (bypass PERM_TRANS)",
    )
    fwl_uncertainty: float = Field(
        5.0,
        description="Free Water Level 1-sigma uncertainty in meters for LHS sampling",
    )
    crest_depth: Optional[float] = Field(
        None,
        description="Optional structural crest depth (TVDSS, m). If None, inferred from minimum well top.",
    )
    hypsometry_model: str = Field(
        "structural_dome",
        description="Structural hypsometric model: 'structural_dome' (conical/dome area vs depth) or 'well_tracks' (multi-well depth track integration)",
    )
    shf_params: Optional[Dict[str, Any]] = Field(
        None,
        description="Optional explicit SHF parameters override {a, b, swirr, ift, theta, gw, ghc, fwl}",
    )
    save_to_project: bool = Field(
        False, description="Whether to persist parameters into project ancillary"
    )


class WorkspaceCutoffsSensitivityRequest(WorkspaceFilterBase):
    percentile: float = Field(
        95.0,
        ge=50.0,
        le=99.9,
        description="Target recovery percentile of maximum hydrocarbon pore volume (HCPV) (PRMS recommended: 95%)",
    )


class WorkspaceMultiWellCutoffsSensitivityRequest(WorkspaceCutoffsSensitivityRequest):
    well_names: Optional[List[str]] = Field(
        None, description="Optional subset of well names to include"
    )


WorkspaceWellCutoffsSensitivityRequest = WorkspaceCutoffsSensitivityRequest


class WorkspaceRockTypingRequest(BaseModel):
    well_names: Optional[List[str]] = Field(
        None, description="Optional subset of well names to include"
    )
    data_source: str = Field(
        "core",
        description="Input data source for rock typing & RT classifier target labels: 'core' (CPORE & CPERM) or 'log' (PHIE/PHIT & PERM)",
    )
    log_poro_curve: str = Field(
        "PHIE",
        description="Preferred calculated log porosity curve when data_source=='log' (and for non-reservoir gating): 'PHIE' (effective porosity, default) or 'PHIT' (total porosity)",
    )
    method: str = Field(
        "fzi",
        description="Rock typing method: 'fzi' (Kozeny-Carman FZI), 'winland' (Winland R35), 'lucia' (Lucia RFN), or 'vshale' (Shale/Clay Volume Vshale)",
    )
    vsh_curve: str = Field(
        "auto",
        description="Preferred shale/clay volume curve for Vshale DRT and shading: 'auto', 'VSHALE', 'VCLAY', 'VSH_GR', or 'VSH_DN'",
    )
    propagate_vsh_cutoff_to_logs: bool = Field(
        False,
        description="When method=='vshale', optionally apply Vshale cutoffs directly across full well logs (ROCK_FLAG_CUTOFF) without requiring ML",
    )
    cutoffs: List[float] = Field(default_factory=lambda: [0.5, 1.0, 2.5])
    higher_is_better: Optional[bool] = Field(
        None,
        description="Whether higher value of indicator is better rock quality (DRT 1). Defaults to True for FZI/Winland and False for Lucia RFN.",
    )
    auto_find_cutoffs: bool = Field(False)
    cutoff_method: str = Field(
        "gmm",
        description="Automated cutoff detection method: 'gmm' (Gaussian Mixture Model with BIC/Silhouette), 'lorenz' (Cumulative Probability / Modified Lorenz inflection points), or 'kmeans'",
    )
    auto_k: bool = Field(
        True,
        description="Automatically determine optimal number of rock type groups (k) using Silhouette/BIC scoring or Lorenz inflection knee",
    )
    gmm_criterion: str = Field(
        "combined",
        description="Criterion for selecting optimal k in GMM: 'combined' (Silhouette + BIC), 'bic', or 'silhouette'",
    )
    max_clusters: int = Field(
        7,
        description="Maximum number of rock type groups (clusters) to evaluate when auto_k is True (2..max_clusters)",
    )
    use_interparticle_porosity: bool = Field(
        True,
        description="When computing Lucia RFN, use interparticle porosity phi_ip = phi_T - phi_sec (where phi_sec = max(0, phi_T - phi_sonic)) when sonic porosity is available",
    )
    lucia_vuggy_override: bool = Field(
        False,
        description="Override primary DRT rock typing with Lucia RFN in vuggy carbonate intervals where secondary porosity phi_sec = phi_T - phi_sonic >= phi_sec_cutoff",
    )
    phi_sec_cutoff: float = Field(
        0.02,
        description="Secondary/vuggy porosity threshold (phi_sec = phi_T - phi_sonic >= phi_sec_cutoff, v/v) to trigger Lucia RFN carbonate override",
    )
    lucia_cutoffs: List[float] = Field(
        default_factory=lambda: [1.5, 2.5, 3.5],
        description="Lucia RFN boundary cutoffs used when method=='lucia' or when lucia_vuggy_override is active",
    )
    dt_matrix: float = Field(
        47.6,
        description="Matrix sonic transit time (us/ft) for Wyllie sonic porosity when DT/DTC log is used (47.6 = Limestone, 43.5 = Dolomite, 55.5 = Sandstone)",
    )
    dt_fluid: float = Field(
        189.0,
        description="Fluid sonic transit time (us/ft) for Wyllie sonic porosity",
    )
    include_non_reservoir: bool = Field(
        False,
        description="Flag non-reservoir intervals as ROCK_FLAG = 0 using porosity, permeability, and shale/clay volume cutoffs",
    )
    non_res_phit_cutoff: float = Field(
        0.05,
        description="Minimum porosity (PHIT/CPORE, v/v) cutoff below which rock is flagged as Non-Reservoir (ROCK_FLAG = 0)",
    )
    non_res_vsh_cutoff: float = Field(
        0.50,
        description="Maximum shale/clay volume (VSHALE/VCLAY, v/v) cutoff above which rock is flagged as Non-Reservoir (ROCK_FLAG = 0)",
    )
    non_res_perm_cutoff: float = Field(
        0.01,
        description="Minimum permeability (PERM/CPERM, mD) cutoff below which rock is flagged as Non-Reservoir (ROCK_FLAG = 0)",
    )
    train_classifier: bool = Field(
        False,
        description="Train a supervised Rock Type classifier on selectable log features and evaluate via Contingency Table (Confusion Matrix)",
    )
    apply_classifier_propagation: bool = Field(
        False,
        description="Accept the validated classifier and propagate predicted ROCK_FLAG along the cutoff-binned rock types",
    )
    propagation_mode: str = Field(
        "fill_missing",
        description="Active ROCK_FLAG selection / propagation mode: 'cutoff_only' (pure cutoffs), 'fill_missing' (keep cutoff-binned DRTs and fill uncored/unbinned depths in focused interval with ML), or 'full_ml' (use ML predicted DRTs across focused interval)",
    )
    classifier_model: str = Field(
        "random_forest",
        description="Classification algorithm: 'random_forest', 'extra_trees', or 'gradient_boosting'",
    )
    selected_features: Optional[List[str]] = Field(
        None,
        description="Explicit list of log input features to use for ML classification: subset of ['GR', 'NPHI', 'RHOB', 'LOG_RT', 'PEF', 'VDL', 'PHIT', 'VSAND', 'VSHALE', 'VSILT', 'VCLAY']",
    )
    include_pef: bool = Field(
        True,
        description="Include Photoelectric Factor (PEF) log as an input feature if available",
    )
    include_vdl: bool = Field(
        True,
        description="Compute and include Velocity Deviation Log (VDL) as an input feature",
    )
    test_size: float = Field(
        0.25,
        description="Validation holdout split fraction (0.10..0.50) for Contingency Table evaluation",
    )
    zones: Optional[List[str]] = Field(
        None,
        description="Optional list of zone names to focus/filter ML propagation",
    )
    min_depth: Optional[float] = Field(
        None,
        description="Optional minimum depth for focused interval ML propagation",
    )
    max_depth: Optional[float] = Field(
        None,
        description="Optional maximum depth for focused interval ML propagation",
    )
    propagate_focused_only: bool = Field(
        True,
        description="Restrict ML propagation to focused/filtered intervals only (selected zones, depth filter, per-well focus depth, and evaluated porosity intervals)",
    )
    saved_model_key: Optional[str] = Field(
        None,
        description="Optional key of a previously saved Rock Type classifier model to run inference/propagation without retraining",
    )
    save_classifier_model: bool = Field(
        False,
        description="Save the trained Rock Type classifier model (with its performance metrics and CM) to disk",
    )
    classifier_model_key: Optional[str] = Field(
        None,
        description="Identifier key when saving the trained Rock Type classifier model",
    )
    classifier_model_name: Optional[str] = Field(
        None,
        description="Human-readable display name when saving the trained Rock Type classifier model",
    )
    no_of_cutoffs: int = Field(3)
    save: bool = Field(False)


class WorkspaceRtSaveModelRequest(BaseModel):
    model_key: str = Field(
        "rt_custom",
        description="Model identifier key in the saved Rock Type classifier registry",
    )
    model_name: Optional[str] = Field(
        None,
        description="Human-readable display name for the saved Rock Type classifier",
    )
    drt_method: Optional[str] = Field(None)
    cutoffs: Optional[List[float]] = Field(None)
    data_source: Optional[str] = Field(
        None,
        description="Whether target DRT labels were derived from 'core' (CPORE & CPERM) or 'log' (PHIT & PERM)",
    )


class WorkspacePermTransformRequest(BaseModel):
    well_names: Optional[List[str]] = Field(
        None, description="Optional subset of well names to include"
    )
    data_source: str = Field(
        "core",
        description="Input data source for fitting poro-perm curves: 'core' (CPORE & CPERM) or 'log' (PHIE/PHIT & PERM)",
    )
    log_poro_curve: str = Field(
        "PHIE",
        description="Preferred calculated log porosity curve for log-mode fitting and continuous PERM_TRANS generation: 'PHIE' (effective porosity, default) or 'PHIT' (total porosity)",
    )
    fit_scope: str = Field(
        "per_rt",
        description="Fit scope: 'per_rt' (separate regression per ROCK_FLAG >= 1) or 'global' (single shared curve across all reservoir samples)",
    )
    equation_type: str = Field(
        "power_law",
        description="Transform method: 'power_law' (K = a * Phi^b), 'semilog_exp' (K = a * 10^(b * Phi)), or 'cloud_transform' (geostatistical p-field Cloud Transform).",
    )
    cloud_estimator: str = Field(
        "power_law",
        description="Conditional CDF estimator for cloud_transform: 'power_law' (smooth power-law backbone + conditional residual cloud), 'kernel' (smooth monotonic locally weighted CCDF), or 'binned' (equal-frequency quantile bins).",
    )
    cloud_n_bins: int = Field(
        10,
        description="Target number of porosity bins when cloud_estimator=='binned' (2..25).",
    )
    cloud_bandwidth: Optional[float] = Field(
        None,
        description="Optional Gaussian kernel bandwidth in porosity fraction (v/v) when cloud_estimator=='kernel'. Auto-estimated if None.",
    )
    cloud_variogram_model: str = Field(
        "exponential",
        description="1D vertical variogram model for p-field simulation: 'exponential', 'spherical', or 'gaussian'.",
    )
    cloud_auto_variogram: bool = Field(
        True,
        description="Automatically fit vertical correlation range & nugget from normal-scored core/log residuals along depth.",
    )
    cloud_vertical_range: float = Field(
        3.0,
        description="Manual 1D vertical correlation range (in depth units) when cloud_auto_variogram is False (or fallback).",
    )
    cloud_nugget: float = Field(
        0.1,
        description="Manual nugget variance ratio in [0, 0.85] when cloud_auto_variogram is False (or fallback).",
    )
    cloud_n_realizations: int = Field(
        25,
        description="Number of stochastic p-field realizations to generate for P10/P50/P90 bounds (5..100).",
    )
    cloud_realization_index: int = Field(
        0,
        description="Selected realization index (0..n_realizations-1) to write as PERM_TRANS, or -1 to output the P50 median curve.",
    )
    cloud_seed: int = Field(
        42,
        description="Deterministic random seed for reproducible stochastic cloud realizations.",
    )
    cloud_condition_to_core: bool = Field(
        True,
        description="Condition simulated 1D p-fields to measured core CPERM via Simple Kriging so cored depths honor core measurements.",
    )
    cloud_variance_scale: float = Field(
        1.0,
        description="Support-volume variance scaling factor in [0.25, 1.25] (1.0 = plug-scale scatter, <1.0 = log/grid-cell variance reduction).",
    )
    cloud_co_variable: str = Field(
        "none",
        description="Optional auxiliary log to guide the p-field mean via collocated co-simulation: 'none', 'VSHALE', 'SWIRR', or 'DT'.",
    )
    extra_predictors: List[str] = Field(
        default_factory=list,
        description="Optional auxiliary log predictors for multivariate perm transform: any subset of ['VSHALE', 'SWIRR', 'DT']. Empty list runs univariate poro-perm fit.",
    )
    vsh_curve: str = Field(
        "auto",
        description="Preferred shale/clay volume curve when 'VSHALE' is an active predictor: 'auto', 'VSHALE', 'VCLAY', 'VSH_GR', or 'VSH_DN'.",
    )
    constrain_physical: bool = Field(
        True,
        description="Enforce physical sign bounds (b >= 0, c_VSHALE <= 0, c_SWIRR <= 0; DT unconstrained) during multivariate regression.",
    )
    method: str = Field(
        "fzi",
        description="Fallback rock typing method if ROCK_FLAG is not yet saved: 'fzi', 'winland', or 'lucia'",
    )
    cutoffs: List[float] = Field(default_factory=lambda: [0.5, 1.2, 2.5, 5.0])
    include_non_reservoir: bool = Field(
        False,
        description="Whether ROCK_FLAG = 0 (Non-Reservoir) is enabled for the lowest cutoff bin and non-reservoir gate",
    )
    non_res_phit_cutoff: float = Field(0.05)
    non_res_vsh_cutoff: float = Field(0.50)
    non_res_perm_cutoff: float = Field(0.01)
    rock_flag_source: Optional[str] = Field(
        None,
        description="Which ROCK_FLAG source to use: 'cutoff_only', 'fill_missing', or 'full_ml'",
    )
    zones: Optional[List[str]] = Field(
        None,
        description="Optional list of active zone names to restrict input datapoints",
    )
    min_depth: Optional[float] = Field(
        None,
        description="Optional minimum depth filter for input datapoints",
    )
    max_depth: Optional[float] = Field(
        None,
        description="Optional maximum depth filter for input datapoints",
    )
    fits: Optional[Dict[str, Dict[str, Any]]] = Field(
        None,
        description="Optional manual fits per ROCK_FLAG ({a, b, c?, extra_coeffs?}). If None, auto-fitted from well data.",
    )
    save: bool = Field(False)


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


class WorkspaceShfRequest(BaseModel):
    well_names: Optional[List[str]] = Field(
        None, description="Optional subset of well names to include"
    )
    model: str = Field(
        "leverett_j",
        description="SHF model: 'leverett_j', 'skelt_harrison', or 'cuddy'",
    )
    fit_scope: str = Field(
        "per_rt",
        description="SCAL curve fit scope: 'global' (aggregate all RTs into 1 shared curve) or 'per_rt'",
    )
    fitScope: Optional[str] = Field(None)
    j_sat_mode: str = Field(
        "swn",
        description="Saturation variable for Leverett-J curve fitting: 'swn' (normalized water saturation) or 'sw' (water saturation)",
    )
    drt_method: str = Field(
        "fzi",
        description="Rock typing method for SCAL core plug and fallback log classification: 'fzi', 'winland', or 'lucia'",
    )
    rock_flag_source: Optional[str] = Field(
        None,
        description="Which ROCK_FLAG source to use: 'cutoff_only', 'fill_missing', or 'full_ml'",
    )
    unit: str = Field("metric", description="Depth unit: 'metric' or 'imperial'")
    cutoffs: List[float] = Field(default_factory=lambda: [0.1, 1.0, 3.0])
    fwl: float = Field(1000.0)
    fwl_by_zone: Optional[Dict[str, float]] = Field(
        None,
        description="Optional per-zone FWL mapping (zone -> FWL depth). Overrides global `fwl` per zone.",
    )
    ift: float = Field(30.0)
    theta: float = Field(30.0)
    gw: float = Field(1.05)
    ghc: float = Field(0.8)
    fluid_system: str = Field(
        "auto",
        description="Fluid system: 'auto' (inherit from well curves), 'gas', or 'oil'",
    )
    ggas: float = Field(0.15, description="Gas density (g/cc) for gas intervals")
    ift_gas: float = Field(
        70.0, description="Interfacial tension for gas-water systems (dyn/cm)"
    )
    use_fluid_typing: bool = Field(
        True,
        description="Whether to inherit single-well FLUID_TYPE, GAS_FLAG, and RHO_HC for interval buoyancy",
    )
    leverett_a: Optional[float] = Field(
        None, description="Optional global override for 'a' parameter"
    )
    leverett_b: Optional[float] = Field(
        None, description="Optional global override for 'b' parameter"
    )
    fits: Optional[Dict[str, Dict[str, float]]] = Field(
        None,
        description="Optional SHF curve fits per ROCK_FLAG. If None, auto-fitted from core SCAL data.",
    )
    swirr_source: str = Field(
        "lab_min",
        description="Swirr normalization method for Swn: 'lab_min' (Lab Terminal Sw per-plug) or 'poro_perm' (Poro-Perm Correlation modeled)",
    )
    swirr_config: Optional[Dict[str, Any]] = Field(
        None,
        description="Optional SwirrModelConfig dict used when swirr_source == 'poro_perm'",
    )
    zones: Optional[List[str]] = Field(
        None,
        description="Optional subset of zones to filter SCAL core data",
    )
    min_depth: Optional[float] = Field(
        None,
        description="Optional minimum depth filter for SCAL core data",
    )
    max_depth: Optional[float] = Field(
        None,
        description="Optional maximum depth filter for SCAL core data",
    )
    calibration_source: str = Field(
        "scal",
        description="SHF calibration source: 'scal' (laboratory core Pc/J) or 'pseudo_j' (log-derived Pseudo-J)",
    )
    pseudo_j_form: str = Field(
        "leverett_pc",
        description="Pseudo-J formulation: 'leverett_pc' (0.2166 * Pc/(sigma*cos(theta)) * sqrt(k/phi)) or 'height' (h * sqrt(k/phi))",
    )
    pseudo_j_pair: str = Field(
        "phie_swe",
        description="Porosity-saturation curve pair for Pseudo-J: 'phie_swe' (default, PHIE & SWE) or 'phit_swt' (PHIT & SWT)",
    )
    pseudo_j_vsh_max: float = Field(
        0.45,
        ge=0.0,
        le=1.0,
        description="Maximum VSHALE cutoff for Pseudo-J log regression samples",
    )
    pseudo_j_phi_min: float = Field(
        0.03,
        ge=0.0,
        le=0.5,
        description="Minimum porosity cutoff for Pseudo-J log regression samples",
    )
    pseudo_j_perm_min: float = Field(
        0.01,
        ge=0.0,
        description="Minimum PERM_TRANS cutoff (mD) for Pseudo-J log regression samples",
    )
    pseudo_j_sw_min: float = Field(
        0.03,
        ge=0.001,
        le=0.95,
        description="Minimum Sw cutoff for Pseudo-J log regression samples",
    )
    pseudo_j_sw_max: float = Field(
        0.92,
        ge=0.05,
        le=1.0,
        description="Maximum Sw cutoff for Pseudo-J log regression samples (strips water-leg Sw=1 pile-up)",
    )
    pseudo_j_h_min: float = Field(
        0.5,
        ge=0.0,
        description="Minimum height above FWL cutoff (depth units) for Pseudo-J log regression samples",
    )
    pseudo_j_use_binning: bool = Field(
        True,
        description="Use equal-count quantile binning in log(J_pseudo) space before fitting",
    )
    pseudo_j_n_bins: int = Field(
        25,
        ge=6,
        le=60,
        description="Number of log(J_pseudo) quantile bins when binning is enabled",
    )
    save: bool = Field(False)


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


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/summary",
    summary="Get project-wide well metadata and summary statistics",
)
def workspace_project_summary(project_id: int) -> Dict[str, Any]:
    """Return lightweight project and per-well summary statistics."""
    return get_project_summary(project_id)


@router.get(
    "/wells/{well_name}/data",
    summary="Get filtered well data in columnar or records format",
)
def workspace_well_data(
    project_id: int,
    well_name: str,
    format: str = Query("columnar", description="'columnar' or 'records'"),
    min_depth: Optional[float] = Query(None),
    max_depth: Optional[float] = Query(None),
    zones: Optional[str] = Query(None, description="Comma-separated zone names"),
    curves: Optional[str] = Query(
        None, description="Optional comma-separated curve mnemonics to include"
    ),
):
    """Return merged well data filtered by depth/zones/curves in compact columnar JSON."""
    try:
        zone_list = (
            [z.strip() for z in zones.split(",") if z.strip()] if zones else None
        )
        df = _get_filtered_well_df(
            project_id,
            well_name,
            min_depth=min_depth,
            max_depth=max_depth,
            zones=zone_list,
        )
        if curves:
            requested = {"DEPTH", "WELL_NAME", "ZONES"} | {
                c.strip().upper() for c in curves.split(",") if c.strip()
            }
            keep_cols = [c for c in df.columns if c.upper() in requested]
            df = df[keep_cols]

        if format.lower() == "records":
            return dataframe_to_records(df)
        return dataframe_to_columnar(df)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve workspace well data: {e}"
        ) from e


@router.get(
    "/wells/{well_name}/bundle",
    summary="Get complete well bundle (columnar curves, stats, tops, contacts, core, pressures, survey) in one request",
)
def workspace_well_bundle(
    project_id: int,
    well_name: str,
    min_depth: Optional[float] = Query(None),
    max_depth: Optional[float] = Query(None),
    zones: Optional[str] = Query(None, description="Comma-separated zone names"),
):
    """Return a single combined payload containing columnar curves, stats, and all ancillary data for a well."""
    try:
        zone_list = (
            [z.strip() for z in zones.split(",") if z.strip()] if zones else None
        )
        df = _get_filtered_well_df(
            project_id,
            well_name,
            min_depth=min_depth,
            max_depth=max_depth,
            zones=zone_list,
        )
        col_payload = dataframe_to_columnar(df)
        curves_map = col_payload.get("data", {})
        if "DEPTH" in curves_map and "DEPT" not in curves_map:
            curves_map["DEPT"] = curves_map["DEPTH"]

        # Map standard aliases onto canonical display mnemonics if canonical key is absent
        alias_groups = Config.CANONICAL_CURVE_ALIASES
        for canonical, aliases in alias_groups.items():
            if canonical not in curves_map or not any(
                v is not None for v in curves_map.get(canonical, [])
            ):
                for alias in aliases:
                    if alias in curves_map and any(
                        v is not None for v in curves_map[alias]
                    ):
                        curves_map[canonical] = curves_map[alias]
                        break

        depth_s = (
            pd.to_numeric(df["DEPTH"], errors="coerce")
            if "DEPTH" in df.columns
            else None
        )
        stats: Dict[str, Any] = {}
        for col in df.columns:
            if col in ("WELL_NAME", "ZONES"):
                continue
            s = pd.to_numeric(df[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            valid_m = s.notna()
            if valid_m.any():
                clean = s[valid_m]
                top_d = None
                bot_d = None
                if depth_s is not None:
                    d_clean = depth_s[valid_m & depth_s.notna()]
                    if not d_clean.empty:
                        top_d = round(float(d_clean.min()), 2)
                        bot_d = round(float(d_clean.max()), 2)
                stats[col] = {
                    "count": int(len(clean)),
                    "top": top_d,
                    "bottom": bot_d,
                    "min": round(float(clean.min()), 4),
                    "max": round(float(clean.max()), 4),
                    "mean": round(float(clean.mean()), 4),
                    "std": round(float(clean.std()), 4) if len(clean) > 1 else 0.0,
                    "p10": round(float(np.percentile(clean, 10)), 4),
                    "p50": round(float(np.percentile(clean, 50)), 4),
                    "p90": round(float(np.percentile(clean, 90)), 4),
                }
        for canonical, aliases in alias_groups.items():
            if canonical not in stats and canonical in curves_map:
                for alias in aliases:
                    if alias in stats:
                        stats[canonical] = dict(stats[alias])
                        break

        ancillary: Dict[str, Any] = {}
        well_config: Dict[str, Any] = {}
        raw_db_header: Dict[str, Any] = {}
        db_uwi: Optional[str] = None
        db_depth_uom: Optional[str] = None
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well_obj = proj.get_well(resolve_db_well_name(project_id, well_name))
                ancillary = well_obj.get_ancillary_data() or {}
                well_config = (
                    getattr(well_obj, "config", None).__dict__
                    if getattr(well_obj, "config", None)
                    else {}
                )
                if well_obj._orm_well:
                    db_uwi = well_obj._orm_well.uwi
                    db_depth_uom = well_obj._orm_well.depth_uom
                    if isinstance(well_obj._orm_well.config_data, dict):
                        well_config = {**well_config, **well_obj._orm_well.config_data}
                    if isinstance(well_obj._orm_well.header_data, dict):
                        raw_db_header = dict(well_obj._orm_well.header_data)
        except Exception:
            pass
        eph_cfg = _ephemeral_well_configs.get(
            (project_id, well_name)
        ) or _ephemeral_well_configs.get(
            (project_id, resolve_db_well_name(project_id, well_name))
        )
        if eph_cfg:
            well_config = {**well_config, **eph_cfg}

        eph_hdr = _ephemeral_well_headers.get(
            (project_id, well_name)
        ) or _ephemeral_well_headers.get(
            (project_id, resolve_db_well_name(project_id, well_name))
        )
        base_hdr_source = raw_db_header if raw_db_header else (eph_hdr or {})
        well_header: Dict[str, Any] = dict(
            extract_las_metadata(base_hdr_source, fallback_well_name=well_name)
        )
        if isinstance(base_hdr_source.get("curve_lineage"), list):
            well_header["curve_lineage"] = base_hdr_source["curve_lineage"]
        well_header["well_name"] = well_name
        if db_uwi and (
            not well_header.get("uwi") or well_header.get("uwi") == "UNKNOWN_WELL"
        ):
            well_header["uwi"] = db_uwi
        if db_depth_uom and not well_header.get("datum_unit"):
            well_header["datum_unit"] = db_depth_uom
            well_header["depth_unit"] = db_depth_uom

        # Apply any explicit user overrides saved on header_data or ephemeral headers
        hdr_overrides = (
            raw_db_header.get("header_overrides")
            if isinstance(raw_db_header.get("header_overrides"), dict)
            else {}
        )
        for ovr_src in (hdr_overrides, eph_hdr or {}):
            if isinstance(ovr_src, dict):
                for hk, hv in ovr_src.items():
                    if hv is not None and hk not in (
                        "raw_well_header",
                        "raw_parameters",
                    ):
                        well_header[hk] = hv

        if depth_s is not None:
            d_valid_all = depth_s.dropna()
            if not d_valid_all.empty:
                if well_header.get("start_depth") is None:
                    well_header["start_depth"] = round(float(d_valid_all.min()), 4)
                if well_header.get("stop_depth") is None:
                    well_header["stop_depth"] = round(float(d_valid_all.max()), 4)
                if well_header.get("step") is None and len(d_valid_all) > 1:
                    diffs = d_valid_all.diff().dropna()
                    diffs = diffs[diffs > 0]
                    if not diffs.empty:
                        well_header["step"] = round(float(diffs.median()), 4)

        # Ensure well_config also reflects resolved well_header fields
        for sync_k in (
            "uwi",
            "well_name",
            "field",
            "company",
            "service_company",
            "country",
            "province",
            "location",
            "spud_date",
            "log_date",
            "latitude",
            "longitude",
            "x_coord",
            "y_coord",
            "crs",
            "kb_elev",
            "df_elev",
            "gl_elev",
            "water_depth",
            "datum_unit",
            "bht",
            "bht_unit",
            "surface_temp",
            "bit_size",
            "rmf",
            "rmf_temp",
            "rmc",
            "mud_density",
        ):
            if well_header.get(sync_k) is not None:
                well_config[sync_k] = well_header[sync_k]

        def _df_or_list(val: Any) -> List[Dict[str, Any]]:
            if val is None:
                return []
            if isinstance(val, pd.DataFrame):
                return val.to_dict(orient="records") if not val.empty else []
            if isinstance(val, list):
                return val
            return []

        tops_raw = _df_or_list(ancillary.get("formation_tops"))
        tops = [
            {
                "id": f"top-{i}-{t.get('name', i)}",
                "name": str(t.get("name", "")),
                "depth": float(t.get("depth", 0.0)),
            }
            for i, t in enumerate(tops_raw)
            if t.get("depth") is not None
        ]

        contacts_raw = _df_or_list(ancillary.get("fluid_contacts"))
        contacts = [
            {
                "id": f"contact-{i}-{c.get('name', i)}",
                "type": str(c.get("contact_type") or c.get("name", "OWC")).upper(),
                "name": str(c.get("contact_type") or c.get("name", "OWC")),
                # Prefer stored TVDss; fall back to depth for legacy rows without tvdss.
                "depth": float(
                    c.get("tvdss")
                    if c.get("tvdss") is not None
                    else c.get("depth", 0.0)
                ),
                "depth_md": float(c.get("depth", 0.0)),
                "tvdss": float(c["tvdss"]) if c.get("tvdss") is not None else None,
            }
            for i, c in enumerate(contacts_raw)
            if c.get("depth") is not None
        ]

        perfs_raw = _df_or_list(ancillary.get("perforations"))
        perforations = [
            {
                "id": f"perf-{i}-{p.get('name', i)}",
                "name": str(p.get("name") or f"Perf-{i + 1}"),
                "top": float(p.get("top", 0.0)),
                "bottom": float(p.get("bottom", p.get("top", 0.0))),
                "description": str(p.get("description") or ""),
            }
            for i, p in enumerate(perfs_raw)
            if p.get("top") is not None
        ]

        hs_raw = (
            list(eph_cfg["hole_sections"])
            if (
                isinstance(eph_cfg, dict)
                and isinstance(eph_cfg.get("hole_sections"), list)
            )
            else _df_or_list(ancillary.get("hole_sections"))
        )
        hole_sections = [
            {
                "id": f"hs-{i}-{s.get('name', i)}",
                "name": str(s.get("name") or f"Section-{i + 1}"),
                "top": float(s.get("top", 0.0)),
                "bottom": float(s.get("bottom", s.get("top", 0.0))),
                "bit_size": float(s["bit_size"])
                if s.get("bit_size") is not None and pd.notna(s.get("bit_size"))
                else None,
                "mud_type": str(s.get("mud_type") or "WBM").upper(),
                "mud_weight": float(s["mud_weight"])
                if s.get("mud_weight") is not None and pd.notna(s.get("mud_weight"))
                else None,
                "mud_salinity": float(s["mud_salinity"])
                if s.get("mud_salinity") is not None and pd.notna(s.get("mud_salinity"))
                else None,
                "rmf": float(s["rmf"])
                if s.get("rmf") is not None and pd.notna(s.get("rmf"))
                else None,
                "rmf_temp": float(s["rmf_temp"])
                if s.get("rmf_temp") is not None and pd.notna(s.get("rmf_temp"))
                else None,
            }
            for i, s in enumerate(hs_raw)
            if s.get("top") is not None
        ]
        if (
            hole_sections
            and depth_s is not None
            and (
                "BS" not in curves_map
                or not any(v is not None for v in curves_map.get("BS", []))
            )
        ):
            bs_synth = _synthesize_bitsize_series(depth_s, hole_sections)
            if bs_synth.notna().any():
                curves_map["BS"] = [
                    round(float(x), 4) if pd.notna(x) else None
                    for x in bs_synth.tolist()
                ]
                stats["BS"] = _curve_summary_stats(bs_synth, depth_s)

        core_samples_list: List[Dict[str, Any]] = []
        scal_pc_list: List[Dict[str, Any]] = []
        pc_scale_saved = (
            float(well_config["pc_scale_factor"])
            if (
                well_config.get("pc_scaling_applied")
                and well_config.get("pc_scale_factor") is not None
                and float(well_config.get("pc_scale_factor") or 0.0) > 1e-9
            )
            else None
        )
        core_data_raw = ancillary.get("core_data")
        core_meas_by_name: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        core_meas_by_depth: Dict[float, Tuple[Optional[float], Optional[float]]] = {}
        if isinstance(core_data_raw, dict):
            for sn_k, sd_v in core_data_raw.items():
                m_df = sd_v.get("measurements")
                if isinstance(m_df, pd.DataFrame) and not m_df.empty:
                    p_c, k_c = None, None
                    for _, mr in m_df.iterrows():
                        pr = str(mr.get("property", "")).upper()
                        if (
                            pr in ("POR", "CPORE", "POROSITY")
                            and mr.get("value") is not None
                        ):
                            try:
                                v_p = float(mr["value"])
                                p_c = v_p / 100.0 if v_p > 1.0 else v_p
                            except (TypeError, ValueError):
                                pass
                        elif (
                            pr in ("PERM", "CPERM", "PERMEABILITY")
                            and mr.get("value") is not None
                        ):
                            try:
                                k_c = float(mr["value"])
                            except (TypeError, ValueError):
                                pass
                    if p_c is not None or k_c is not None:
                        core_meas_by_name[str(sn_k).strip()] = (p_c, k_c)
                        core_meas_by_depth[round(float(sd_v.get("depth", 0.0)), 2)] = (
                            p_c,
                            k_c,
                        )

            for sname, sdict in core_data_raw.items():
                s_depth = float(sdict.get("depth", 0.0))
                meas_df = sdict.get("measurements")
                poro_val = None
                perm_val = None
                perm_vert_val = None
                poro_amb_val = None
                perm_air_val = None
                grain_density_val = None
                qv_val = None
                sw_val = None
                so_val = None
                raw_depth_val = None
                shift_m_val = None
                if isinstance(meas_df, pd.DataFrame) and not meas_df.empty:
                    for _, mrow in meas_df.iterrows():
                        prop = str(mrow.get("property", "")).upper()
                        if (
                            prop in ("POR", "CPORE", "POROSITY")
                            and mrow.get("value") is not None
                        ):
                            v_p = float(mrow["value"])
                            poro_val = v_p / 100.0 if v_p > 1.0 else v_p
                        elif (
                            prop in ("PERM", "CPERM", "PERMEABILITY")
                            and mrow.get("value") is not None
                        ):
                            perm_val = float(mrow["value"])
                        elif (
                            prop
                            in (
                                "CGRAIN_DENSITY",
                                "GRAIN_DENSITY",
                                "CGD",
                                "RHOG",
                                "RHOMA",
                                "MATRIX_DENSITY",
                            )
                            and mrow.get("value") is not None
                        ):
                            grain_density_val = float(mrow["value"])
                        elif (
                            prop in ("QV", "QV_CORE", "CEC_QV", "CORE_QV")
                            and mrow.get("value") is not None
                        ):
                            qv_val = float(mrow["value"])
                        elif (
                            prop in ("CPERMV", "PERM_V", "KV", "PERMEABILITY_VERTICAL")
                            and mrow.get("value") is not None
                        ):
                            perm_vert_val = float(mrow["value"])
                        elif (
                            prop in ("CSAT_WATER", "SW", "SW_CORE", "SAT_WATER")
                            and mrow.get("value") is not None
                        ):
                            sw_val = float(mrow["value"])
                        elif (
                            prop in ("CSAT_OIL", "SO", "SO_CORE", "SAT_OIL")
                            and mrow.get("value") is not None
                        ):
                            so_val = float(mrow["value"])
                        elif (
                            prop in ("CPORE_AMB", "CPORE_ORI", "POR_AMB")
                            and mrow.get("value") is not None
                        ):
                            v_pamb = float(mrow["value"])
                            poro_amb_val = v_pamb / 100.0 if v_pamb > 1.0 else v_pamb
                        elif (
                            prop in ("CPERM_AIR", "CPERM_ORI", "PERM_AIR")
                            and mrow.get("value") is not None
                        ):
                            perm_air_val = float(mrow["value"])
                        elif (
                            prop in ("RAW_DEPTH", "DRILLER_DEPTH")
                            and mrow.get("value") is not None
                        ):
                            raw_depth_val = float(mrow["value"])
                        elif (
                            prop in ("SHIFT_M", "CORE_SHIFT")
                            and mrow.get("value") is not None
                        ):
                            shift_m_val = float(mrow["value"])

                eff_p_scal = (
                    poro_val
                    if poro_val is not None
                    else (
                        core_meas_by_name.get(str(sname).strip(), (None, None))[0]
                        or core_meas_by_depth.get(round(s_depth, 2), (None, None))[0]
                    )
                )
                eff_k_scal = (
                    perm_val
                    if perm_val is not None
                    else (
                        core_meas_by_name.get(str(sname).strip(), (None, None))[1]
                        or core_meas_by_depth.get(round(s_depth, 2), (None, None))[1]
                    )
                )

                pc_df = sdict.get("pc")
                has_pc = isinstance(pc_df, pd.DataFrame) and not pc_df.empty
                if has_pc:
                    for _, prow in pc_df.iterrows():
                        pc_v = prow.get("pressure", prow.get("pc"))
                        sw_v = prow.get("saturation", prow.get("sw"))
                        if (
                            pc_v is None
                            or sw_v is None
                            or pd.isna(pc_v)
                            or pd.isna(sw_v)
                        ):
                            continue
                        exp_str = str(
                            prow.get("type") or prow.get("experiment_type") or "micp"
                        )
                        pc_float = float(pc_v)
                        pc_item: Dict[str, Any] = {
                            "sample_name": str(sname),
                            "depth": s_depth,
                            "porosity": eff_p_scal,
                            "permeability": eff_k_scal,
                            "pc": pc_float,
                            "sw": float(sw_v),
                            "experiment_type": exp_str,
                            "cycle": str(prow.get("cycle") or "drainage"),
                        }
                        if pc_scale_saved and (
                            exp_str.endswith("_res")
                            or well_config.get("pc_scaling_applied")
                        ):
                            pc_item["pc_lab"] = round(pc_float / pc_scale_saved, 4)
                            pc_item["pc_res"] = pc_float
                        scal_pc_list.append(pc_item)

                # Include in RCA list if it has RCA measurements or if it's an empty sample stub without SCAL Pc
                if (
                    poro_val is not None
                    or perm_val is not None
                    or grain_density_val is not None
                    or qv_val is not None
                    or not has_pc
                ):
                    eff_raw_d = raw_depth_val if raw_depth_val is not None else s_depth
                    eff_shift = (
                        shift_m_val
                        if shift_m_val is not None
                        else round(s_depth - eff_raw_d, 3)
                    )
                    sample_entry: Dict[str, Any] = {
                        "sample_name": str(sname),
                        "depth": s_depth,
                        "raw_depth": eff_raw_d,
                        "shift_m": eff_shift,
                        "porosity": poro_val,
                        "permeability": perm_val,
                        "grain_density": grain_density_val,
                    }
                    if qv_val is not None:
                        sample_entry["qv"] = qv_val
                    if perm_vert_val is not None:
                        sample_entry["permeability_vertical"] = perm_vert_val
                    if sw_val is not None:
                        sample_entry["sw"] = sw_val
                    if so_val is not None:
                        sample_entry["so"] = so_val
                    if poro_amb_val is not None:
                        sample_entry["porosity_amb"] = poro_amb_val
                        if poro_val is not None:
                            sample_entry["porosity_res"] = poro_val
                    if perm_air_val is not None:
                        sample_entry["perm_air"] = perm_air_val
                        if perm_val is not None:
                            sample_entry["perm_liquid"] = perm_val
                    if sdict.get("description"):
                        sample_entry["description"] = str(sdict["description"])
                    if sdict.get("remark"):
                        sample_entry["remark"] = str(sdict["remark"])
                    core_samples_list.append(sample_entry)

        core_samples_list.sort(key=lambda r: (r["depth"], r["sample_name"]))
        scal_pc_list.sort(key=lambda r: (r["depth"], r["sample_name"], r["pc"]))

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "well_name": well_name,
                "row_count": col_payload.get("row_count", 0),
                "columns": col_payload.get("columns", []),
                "curves": curves_map,
                "stats": stats,
                "tops": tops,
                "contacts": contacts,
                "perforations": perforations,
                "hole_sections": hole_sections,
                "core_samples": core_samples_list,
                "scal_pc": scal_pc_list,
                "pressure_tests": _df_or_list(ancillary.get("pressure_tests")),
                "survey": _df_or_list(
                    ancillary.get("well_surveys")
                    if "well_surveys" in ancillary
                    else ancillary.get("directional_surveys")
                ),
                "header": well_header,
                "config": {
                    k: v for k, v in well_config.items() if not k.startswith("_")
                },
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve well bundle: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/hc_correction",
    summary="Compute depth-aligned hydrocarbon correction for NPHI/RHOB on server",
)
def workspace_hc_correction(
    project_id: int, well_name: str, req: WorkspaceHCCorrectionRequest
) -> Dict[str, Any]:
    """Compute depth-aligned HC corrections, optionally saving them.

    Dynamic inputs use meters, °C, °C/km, MPa absolute, MPa/km, and
    Sm³/Sm³ for depth, temperature, pressure, and solution GOR respectively.
    TEMP and PRES curve samples, when present, are interpreted as °C and MPa
    absolute; returned TEMP_FL and PRES_FL curves use the same units.
    """
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _apply_qc_weighted_inputs(df, req)
        nphi, rhob = _select_nphi_rhob(df, use_hc_corrected=False)
        valid_mask = nphi.notna() & rhob.notna()
        if not valid_mask.any():
            raise ValueError(
                "No valid NPHI and RHOB pairs found in the selected interval"
            )

        fluid_curves: Dict[str, np.ndarray] = {}
        tvd: Optional[np.ndarray] = None
        tvd_source: Optional[str] = None
        if req.mode == "dynamic":
            curve_lookup = {str(column).upper(): column for column in df.columns}
            for name in (
                "TVD",
                "DEPT_TVD",
                "DEPTH_TVD",
                "TVDSS",
                "DEPT_TVDSS",
                "DEPTH_TVDSS",
                "TVD_SS",
            ):
                tvd_column = curve_lookup.get(name)
                if tvd_column is None:
                    continue
                candidate_tvd = pd.to_numeric(df[tvd_column], errors="coerce").to_numpy(
                    dtype=float
                )
                if np.isfinite(candidate_tvd).any():
                    tvd = candidate_tvd
                    tvd_source = f"curve:{tvd_column}"
                    break
            if tvd is None:
                # Try resolving TVD from well directional survey table (same path as SHF/FPT)
                try:
                    surveys_df = None
                    with get_db() as session:
                        proj = db_objects.Project.load(session, project_id=project_id)
                        anc = (
                            proj.get_well_ancillary_data(
                                resolve_db_well_name(project_id, well_name)
                            )
                            or {}
                        )
                    surveys_raw = (
                        anc.get("well_surveys")
                        if "well_surveys" in anc
                        else anc.get("directional_surveys")
                    )
                    if isinstance(surveys_raw, pd.DataFrame) and not surveys_raw.empty:
                        surveys_df = surveys_raw
                    elif isinstance(surveys_raw, list) and len(surveys_raw) >= 2:
                        surveys_df = pd.DataFrame(surveys_raw)
                    if surveys_df is not None and not surveys_df.empty:
                        md_vals = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                            dtype=float
                        )
                        survey_tvd = _resolve_well_tvd_array(
                            md_vals, df, surveys_df, df_elev=0.0
                        )
                        if np.isfinite(survey_tvd).any():
                            tvd = survey_tvd
                            tvd_source = "directional_survey"
                except Exception:
                    pass
            if tvd is None and req.allow_md_as_tvd:
                md_fallback = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                if np.isfinite(md_fallback).any():
                    tvd = md_fallback
                    tvd_source = "md_vertical_fallback"
            if tvd is None:
                raise ValueError(
                    "Dynamic fluid modeling requires at least one finite sample in a "
                    "TVD or TVDSS curve (or directional survey). Measured depth "
                    "(DEPT/DEPTH) cannot be used as a substitute unless vertical-well "
                    "fallback is explicitly enabled."
                )
            temp_candidates = (
                ("TEMP", "TEMPERATURE", "ENV_TEMP_C")
                if req.use_env_corrected
                else ("TEMP", "TEMPERATURE")
            )
            temp_column = next(
                (
                    curve_lookup[name]
                    for name in temp_candidates
                    if name in curve_lookup
                    and pd.to_numeric(df[curve_lookup[name]], errors="coerce")
                    .notna()
                    .any()
                ),
                None,
            )
            pres_column = next(
                (
                    curve_lookup[name]
                    for name in ("PRES", "PRESSURE")
                    if name in curve_lookup
                ),
                None,
            )
            temp_curve = (
                pd.to_numeric(df[temp_column], errors="coerce").to_numpy(dtype=float)
                if temp_column is not None
                else None
            )
            pres_curve = (
                pd.to_numeric(df[pres_column], errors="coerce").to_numpy(dtype=float)
                if pres_column is not None
                else None
            )
            fluid_curves = estimate_fluid_properties(
                tvd=tvd,
                temp_grad=req.temp_grad,
                surf_temp=req.surf_temp,
                pres_grad=req.pres_grad,
                surf_pres=req.surf_pres,
                gas_gravity=req.gas_gravity,
                oil_api=req.oil_api,
                gor=req.gor,
                salinity_ppm=req.salinity_ppm,
                temp_curve=temp_curve,
                pres_curve=pres_curve,
            )

            oil_column = next(
                (
                    curve_lookup[name]
                    for name in ("OIL_FLAG", "VOIL")
                    if name in curve_lookup
                ),
                None,
            )
            gas_column = next(
                (
                    curve_lookup[name]
                    for name in ("GAS_FLAG", "VGAS")
                    if name in curve_lookup
                ),
                None,
            )
            oil_weight = (
                np.maximum(
                    np.nan_to_num(
                        pd.to_numeric(df[oil_column], errors="coerce").to_numpy(
                            dtype=float
                        ),
                        nan=0.0,
                    ),
                    0.0,
                )
                if oil_column is not None
                else np.ones(len(df), dtype=float)
            )
            gas_weight = (
                np.maximum(
                    np.nan_to_num(
                        pd.to_numeric(df[gas_column], errors="coerce").to_numpy(
                            dtype=float
                        ),
                        nan=0.0,
                    ),
                    0.0,
                )
                if gas_column is not None
                else np.zeros(len(df), dtype=float)
            )
            total_hc_weight = oil_weight + gas_weight
            oil_fraction = np.divide(
                oil_weight,
                total_hc_weight,
                out=np.ones_like(oil_weight),
                where=total_hc_weight > 0,
            )
            gas_fraction = np.divide(
                gas_weight,
                total_hc_weight,
                out=np.zeros_like(gas_weight),
                where=total_hc_weight > 0,
            )
            fluid_curves["RHO_H"] = (
                oil_fraction * fluid_curves["RHO_O"]
                + gas_fraction * fluid_curves["RHO_G"]
            )
            fluid_curves["RHO_H_APP"] = (
                oil_fraction * fluid_curves["RHO_O_APP"]
                + gas_fraction * fluid_curves["RHO_G_APP"]
            )
            fluid_curves["HI_H"] = (
                oil_fraction * fluid_curves["HI_O"]
                + gas_fraction * fluid_curves["HI_G"]
            )
            corr_angle = neu_den_xplot_hc_correction_angle(
                rho_water=fluid_curves["RHO_W"],
                rho_hc=(
                    fluid_curves["RHO_H_APP"]
                    if req.use_apparent_elec_density
                    else fluid_curves["RHO_H"]
                ),
                HI_hc=fluid_curves["HI_H"],
            )
            if not np.isfinite(corr_angle).any():
                raise ValueError(
                    "Dynamic fluid modeling produced no finite correction angles."
                )
        elif req.corr_angle is not None:
            corr_angle = float(req.corr_angle)
        else:
            corr_angle = neu_den_xplot_hc_correction_angle(
                rho_water=float(req.rho_water),
                rho_hc=float(req.rho_hc),
                HI_hc=_resolve_constant_hi_hc(req),
            )

        nphi_hc_full = pd.Series(np.nan, index=df.index, dtype=float)
        rhob_hc_full = pd.Series(np.nan, index=df.index, dtype=float)
        hc_flag_full = pd.Series(np.nan, index=df.index, dtype=float)
        invaded_saturation_full = pd.Series(np.nan, index=df.index, dtype=float)

        vsh_gr_s = _compute_vsh_from_request(df, req)
        # Keep NaN where GR is missing so those samples are skipped rather than
        # being corrected all the way to the clean-sand line.
        vsh_gr_arr: Optional[np.ndarray] = (
            vsh_gr_s.loc[valid_mask].to_numpy(dtype=float)
            if vsh_gr_s.notna().any()
            else None
        )

        corr_angle_for_valid = (
            np.asarray(corr_angle, dtype=float)[valid_mask.to_numpy()]
            if np.ndim(corr_angle) > 0
            else corr_angle
        )
        nphi_c, rhob_c, hc_flag = neu_den_xplot_hc_correction(
            nphi[valid_mask].to_numpy(dtype=float),
            rhob[valid_mask].to_numpy(dtype=float),
            vsh_gr=vsh_gr_arr,
            dry_min1_point=req.dry_sand_point,
            dry_clay_point=req.dry_clay_point,
            water_point=req.water_point,
            corr_angle=corr_angle_for_valid,
            buffer=req.buffer,
            target_mode=req.target_mode,
            flag_mode=req.flag_mode,
            vsh_tol=req.vsh_tol,
            dry_silt_point=req.dry_silt_point,
            model=req.model,
        )
        correction_angles = corr_angle_for_valid
        if req.correction_method == "invaded_zone_standard":
            eff_mf_density = req.mud_filtrate_density
            eff_mf_salinity = req.mud_filtrate_salinity
            eff_mud_type = req.mud_type or "WBM"
            if (
                eff_mf_density is None
                or eff_mf_salinity is None
                or req.mud_type is None
            ):
                hs_hc = _load_well_hole_sections(project_id, well_name)
                if hs_hc:
                    deepest_hs = sorted(
                        hs_hc, key=lambda s: float(s.get("bottom") or 0.0), reverse=True
                    )[0]
                    if req.mud_type is None and deepest_hs.get("mud_type"):
                        eff_mud_type = str(deepest_hs["mud_type"]).strip().upper()
                    if (
                        eff_mf_density is None
                        and deepest_hs.get("filtrate_density") is not None
                    ):
                        eff_mf_density = float(deepest_hs["filtrate_density"])
                    if (
                        eff_mf_salinity is None
                        and deepest_hs.get("mud_salinity") is not None
                    ):
                        eff_mf_salinity = float(deepest_hs["mud_salinity"])
            if eff_mud_type in ("OBM", "SBM"):
                if eff_mf_density is None:
                    eff_mf_density = 0.82
                if eff_mf_salinity is None:
                    eff_mf_salinity = 0.0
            if eff_mf_density is None:
                raise ValueError(
                    "Standard invaded-zone correction requires mud-filtrate density "
                    "in well metadata or hole sections (g/cc)."
                )
            if eff_mf_salinity is None:
                raise ValueError(
                    "Standard invaded-zone correction requires mud-filtrate salinity "
                    "in well metadata or hole sections (ppm)."
                )
            rho_hc_for_valid = (
                fluid_curves["RHO_H"][valid_mask.to_numpy()]
                if req.mode == "dynamic"
                else np.full(int(valid_mask.sum()), req.rho_hc, dtype=float)
            )
            vsh_target = (
                vsh_gr_arr
                if vsh_gr_arr is not None
                else np.zeros(int(valid_mask.sum()), dtype=float)
            )
            (
                nphi_c,
                rhob_c,
                invaded_saturation,
                correction_angles,
            ) = invaded_zone_hc_correction(
                nphi=nphi[valid_mask].to_numpy(dtype=float),
                rhob=rhob[valid_mask].to_numpy(dtype=float),
                vsh_gr=vsh_target,
                rho_hc=rho_hc_for_valid,
                rho_mf=eff_mf_density,
                salinity_ppm=eff_mf_salinity,
                dry_sand_point=req.dry_sand_point,
                dry_clay_point=req.dry_clay_point,
                hc_flag=np.asarray(hc_flag) >= 0.5,
                lithology_coeff=req.lithology_coeff,
                target_mode=req.target_mode,
                mud_type=eff_mud_type,
                hi_mf=req.hi_mf,
                dry_silt_point=req.dry_silt_point,
                model=req.model,
            )
            invaded_saturation_full.loc[valid_mask] = invaded_saturation
        elif req.correction_method == "sxo_flushed_zone":
            # Direct flushed-zone (1 - Sxo) hydrocarbon stripping without VSH_GR anchoring
            sxo_arr = None
            if "SXO_EST" in df.columns:
                cand_sxo = pd.to_numeric(
                    df.loc[valid_mask, "SXO_EST"], errors="coerce"
                ).to_numpy(dtype=float)
                if np.isfinite(cand_sxo).any():
                    sxo_arr = cand_sxo
            if sxo_arr is None:
                # Derive Sxo via Archie (RXO/RXO_EST + ENV_RMF) or Poupon (RT + ENV_RW)
                rho_ma_s = float(req.dry_sand_point[1])
                eff_rho_mf_est = float(req.mud_filtrate_density or req.rho_water or 1.0)
                phi_est = np.clip(
                    (rho_ma_s - rhob[valid_mask].to_numpy(dtype=float))
                    / max(rho_ma_s - eff_rho_mf_est, 0.1),
                    0.02,
                    0.60,
                )
                rxo_col = next(
                    (
                        c
                        for c in (
                            "RXO",
                            "RXOZ",
                            "MSFL",
                            "RXO_EST",
                            "RMLL",
                            "MLL",
                            "MCFL",
                            "RS",
                            "RSHAL",
                            "RSHA",
                            "LLS",
                            "SFL",
                            "RLA1",
                        )
                        if c in df.columns
                        and (
                            pd.to_numeric(df.loc[valid_mask, c], errors="coerce") > 0
                        ).any()
                    ),
                    None,
                )
                rmf_col = "ENV_RMF" if "ENV_RMF" in df.columns else None
                rt_fallback_col = next(
                    (
                        c
                        for c in (
                            "RT_ENV_CORR",
                            *Config.CANONICAL_CURVE_ALIASES.get("RT", ("RT",)),
                        )
                        if c in df.columns
                        and (
                            pd.to_numeric(df.loc[valid_mask, c], errors="coerce") > 0
                        ).any()
                    ),
                    None,
                )
                if rxo_col and rmf_col:
                    rxo_v = pd.to_numeric(
                        df.loc[valid_mask, rxo_col], errors="coerce"
                    ).to_numpy(dtype=float)
                    rmf_v = pd.to_numeric(
                        df.loc[valid_mask, rmf_col], errors="coerce"
                    ).to_numpy(dtype=float)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        sxo_arr = np.clip(
                            (rmf_v / (phi_est**2 * np.maximum(rxo_v, 0.01))) ** 0.5,
                            0.0,
                            1.0,
                        )
                elif rt_fallback_col and "ENV_RW" in df.columns:
                    rt_v = pd.to_numeric(
                        df.loc[valid_mask, rt_fallback_col], errors="coerce"
                    ).to_numpy(dtype=float)
                    rw_v = pd.to_numeric(
                        df.loc[valid_mask, "ENV_RW"], errors="coerce"
                    ).to_numpy(dtype=float)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        sw_v = np.clip(
                            (rw_v / (phi_est**2 * np.maximum(rt_v, 0.01))) ** 0.5,
                            0.02,
                            1.0,
                        )
                        sxo_arr = np.clip(sw_v**0.2, sw_v, 1.0)
            if sxo_arr is None or not np.isfinite(sxo_arr).any():
                raise ValueError(
                    "Flushed-zone Sxo hydrocarbon correction requires SXO_EST, or "
                    "RXO/RXO_EST + ENV_RMF (or RT + ENV_RW). Run Borehole Environmental "
                    "Corrections or Continuous Fluid Density first."
                )
            eff_mud_type = req.mud_type or "WBM"
            eff_mf_density_raw = req.mud_filtrate_density
            eff_mf_salinity = req.mud_filtrate_salinity
            if (
                eff_mf_density_raw is None
                or eff_mf_salinity is None
                or req.mud_type is None
            ):
                hs_sxo = _load_well_hole_sections(project_id, well_name)
                if hs_sxo:
                    deepest_hs = sorted(
                        hs_sxo,
                        key=lambda s: float(s.get("bottom") or 0.0),
                        reverse=True,
                    )[0]
                    if req.mud_type is None and deepest_hs.get("mud_type"):
                        eff_mud_type = str(deepest_hs["mud_type"]).strip().upper()
                    if (
                        eff_mf_density_raw is None
                        and deepest_hs.get("filtrate_density") is not None
                    ):
                        eff_mf_density_raw = float(deepest_hs["filtrate_density"])
                    if (
                        eff_mf_salinity is None
                        and deepest_hs.get("mud_salinity") is not None
                    ):
                        eff_mf_salinity = float(deepest_hs["mud_salinity"])
            sal_frac = (
                0.0
                if eff_mud_type in ("OBM", "SBM")
                else max(0.0, min(0.35, float(eff_mf_salinity or 0.0) / 1_000_000.0))
            )
            eff_rho_mf = (
                float(eff_mf_density_raw)
                if eff_mf_density_raw is not None
                else (0.82 if eff_mud_type in ("OBM", "SBM") else float(req.rho_water))
            )
            # Keep WBM brine density physically consistent with salinity when filtrate
            # density was defaulted to freshwater (~1.00 g/cc) so HI_mf = rho_mf*(1-S)
            # is not artificially depressed below oil HI (which would invert ΔNPHI).
            if eff_mud_type == "WBM" and sal_frac > 0.01 and eff_rho_mf <= 1.005:
                eff_rho_mf = max(eff_rho_mf, 1.0 + 0.73 * sal_frac)
            eff_hi_mf = (
                float(req.hi_mf)
                if req.hi_mf is not None
                else (
                    1.0
                    if eff_mud_type in ("OBM", "SBM")
                    else eff_rho_mf * (1.0 - sal_frac)
                )
            )
            rho_hc_v = (
                fluid_curves["RHO_H_APP"][valid_mask.to_numpy()]
                if (req.mode == "dynamic" and req.use_apparent_elec_density)
                else (
                    fluid_curves["RHO_H"][valid_mask.to_numpy()]
                    if req.mode == "dynamic"
                    else float(req.rho_hc)
                )
            )
            hi_hc_v = (
                fluid_curves["HI_H"][valid_mask.to_numpy()]
                if req.mode == "dynamic"
                else _resolve_constant_hi_hc(req)
            )
            nphi_c, rhob_c, hc_flag, shc_inv = sxo_hc_correction(
                nphi=nphi[valid_mask].to_numpy(dtype=float),
                rhob=rhob[valid_mask].to_numpy(dtype=float),
                sxo=sxo_arr,
                rho_ma=float(req.dry_sand_point[1]),
                rho_mf=eff_rho_mf,
                hi_mf=eff_hi_mf,
                rho_hc=rho_hc_v,
                hi_hc=hi_hc_v,
                use_apparent_hc_density=not (
                    req.mode == "dynamic" and req.use_apparent_elec_density
                ),
                lithology_coeff=req.lithology_coeff,
                vsh=vsh_gr_arr,
                rhob_sh=float(req.dry_clay_point[1]),
                shale_cutoff=req.shale_cutoff,
            )
            invaded_saturation_full.loc[valid_mask] = shc_inv
            d_n = np.asarray(nphi_c, dtype=float) - nphi[valid_mask].to_numpy(
                dtype=float
            )
            d_r = np.asarray(rhob_c, dtype=float) - rhob[valid_mask].to_numpy(
                dtype=float
            )
            correction_angles = np.where(
                np.asarray(hc_flag) >= 0.5, np.degrees(np.arctan2(d_r, d_n)), np.nan
            )

        nphi_hc_full.loc[valid_mask] = np.asarray(nphi_c, dtype=float)
        rhob_hc_full.loc[valid_mask] = np.asarray(rhob_c, dtype=float)
        hc_flag_full.loc[valid_mask] = np.asarray(hc_flag, dtype=float)

        if req.enable_coal_flagging:
            coal_mask = _compute_coal_mask(
                df,
                enable_coal_flagging=True,
                coal_rhob_max=req.coal_rhob_max,
                coal_nphi_min=req.coal_nphi_min,
                coal_window_size=req.coal_window_size,
                coal_trend_factor=req.coal_trend_factor,
                coal_buffer_pts=req.coal_buffer_pts,
                coal_bridge_gap=req.coal_bridge_gap,
                coal_adaptive_shoulder=req.coal_adaptive_shoulder,
            )
            if coal_mask.any():
                nphi_hc_full.loc[coal_mask] = nphi.loc[coal_mask]
                rhob_hc_full.loc[coal_mask] = rhob.loc[coal_mask]
                hc_flag_full.loc[coal_mask] = 0.0
                invaded_saturation_full.loc[coal_mask] = np.nan
        else:
            coal_mask = pd.Series(False, index=df.index, dtype=bool)

        bh_mode = (req.badhole_treatment or "none").strip().lower()
        if bh_mode != "none":
            badhole_mask = _resolve_badhole_mask(df, auto_detect_if_missing=True) & (
                ~coal_mask
            )
            if req.manual_overrides:
                depth_series = df["DEPTH"]
                for ov in req.manual_overrides:
                    if not isinstance(ov, dict) or ov.get("enabled") is False:
                        continue
                    top_d = ov.get("top")
                    bot_d = ov.get("bottom")
                    if top_d is None or bot_d is None:
                        continue
                    try:
                        t_val = min(float(top_d), float(bot_d))
                        b_val = max(float(top_d), float(bot_d))
                    except (ValueError, TypeError):
                        continue
                    mask = (depth_series >= t_val) & (depth_series <= b_val)
                    if not mask.any():
                        continue
                    bh_mode_ov = (
                        str(ov.get("badholeMode") or ov.get("badhole_mode") or "")
                        .lower()
                        .strip()
                    )
                    target = (
                        str(ov.get("target") or ov.get("flag_type") or "")
                        .upper()
                        .strip()
                    )
                    action = str(ov.get("action") or "").lower().strip()
                    if target in ("BADHOLE", "BOTH"):
                        bh_mode_ov = action or "flag"
                    if bh_mode_ov in ("flag", "force_badhole", "badhole", "1", "true"):
                        badhole_mask.loc[mask] = True
                    elif bh_mode_ov in (
                        "clear",
                        "clear_badhole",
                        "good_hole",
                        "0",
                        "false",
                    ):
                        badhole_mask.loc[mask] = False
            if badhole_mask.any():
                nphi_hc_full.loc[badhole_mask] = nphi.loc[badhole_mask]
                rhob_hc_full.loc[badhole_mask] = rhob.loc[badhole_mask]
                hc_flag_full.loc[badhole_mask] = 0.0
                invaded_saturation_full.loc[badhole_mask] = np.nan
                if bh_mode in ("vsh_gr", "gr"):
                    vsh_bh_s = _compute_vsh_from_request(df, req)
                    bh_gr = badhole_mask & vsh_bh_s.notna()
                    if bh_gr.any():
                        vsh_v = vsh_bh_s.loc[bh_gr].to_numpy(dtype=float)
                        sand_pt = (
                            req.dry_sand_point
                            if (
                                req.dry_sand_point
                                and req.dry_sand_point[0] is not None
                                and req.dry_sand_point[1] is not None
                            )
                            else (-0.02, 2.65)
                        )
                        clay_pt = (
                            req.dry_clay_point
                            if (
                                req.dry_clay_point
                                and req.dry_clay_point[0] is not None
                                and req.dry_clay_point[1] is not None
                            )
                            else (0.33, 2.7)
                        )
                        # Parameters consistent with the crossplot endpoints so the
                        # reconstruction honours the matrix-clay-water triangle.
                        rho_ma_bh, phin_sh, phid_sh_bh = (
                            den_correction_params_from_endpoints(
                                sand_pt, clay_pt, rho_water=float(req.rho_water)
                            )
                        )
                        nphi_bh = (
                            nphi.loc[bh_gr]
                            .clip(0.0, 0.42)
                            .fillna(
                                pd.Series(
                                    0.18 * (1.0 - vsh_v) + phin_sh * vsh_v,
                                    index=df.index[bh_gr],
                                )
                            )
                            .to_numpy(dtype=float)
                        )
                        rhob_rec = np.asarray(
                            den_correction(
                                nphi_bh,
                                vsh_gr=vsh_v,
                                phin_sh=phin_sh,
                                phid_sh=phid_sh_bh,
                                rho_ma=rho_ma_bh,
                                rho_water=float(req.rho_water),
                            ),
                            dtype=float,
                        )
                        rhob_hc_full.loc[bh_gr] = np.clip(rhob_rec, 1.8, 2.95)
                        nphi_hc_full.loc[bh_gr] = nphi_bh

        out_cols_dict: Dict[str, Any] = {
            "DEPTH": df["DEPTH"],
            "NPHI_HC": nphi_hc_full,
            "RHOB_HC": rhob_hc_full,
            "HC_FLAG": hc_flag_full,
            "DEN_CORR_FLAG": pd.Series(0.0, index=df.index, dtype=float),
        }
        if req.correction_method in ("invaded_zone_standard", "sxo_flushed_zone"):
            out_cols_dict["SHC_INV"] = invaded_saturation_full
        for curve_name, curve_values in fluid_curves.items():
            out_cols_dict[curve_name] = pd.Series(
                curve_values, index=df.index, dtype=float
            )
        if vsh_gr_s.notna().any():
            out_cols_dict["VSH_GR"] = vsh_gr_s
        out_df = pd.DataFrame(out_cols_dict)

        hc_active = valid_mask & (hc_flag_full >= 0.5)
        n_valid = int(valid_mask.sum())
        n_hc = int(hc_active.sum())
        mean_vsh_gr_hc = (
            round(float(vsh_gr_s.loc[hc_active].mean()), 4)
            if (n_hc > 0 and vsh_gr_s.loc[hc_active].notna().any())
            else None
        )
        mean_dnphi = (
            round(float((nphi_hc_full.loc[hc_active] - nphi.loc[hc_active]).mean()), 4)
            if n_hc > 0
            else 0.0
        )
        mean_drhob = (
            round(float((rhob_hc_full.loc[hc_active] - rhob.loc[hc_active]).mean()), 4)
            if n_hc > 0
            else 0.0
        )
        finite_corr_angles = np.asarray(correction_angles, dtype=float)
        finite_corr_angles = finite_corr_angles[np.isfinite(finite_corr_angles)]
        if finite_corr_angles.size == 0:
            fallback_angles = np.asarray(corr_angle, dtype=float)
            fallback_angles = fallback_angles[np.isfinite(fallback_angles)]
            mean_corr_angle = (
                float(np.mean(fallback_angles)) if fallback_angles.size else 0.0
            )
        else:
            mean_corr_angle = float(np.mean(finite_corr_angles))
        qc_assertions = _evaluate_hc_qc_assertions(
            nphi_raw=nphi.loc[valid_mask],
            rhob_raw=rhob.loc[valid_mask],
            nphi_hc=nphi_hc_full.loc[valid_mask],
            rhob_hc=rhob_hc_full.loc[valid_mask],
            hc_flag=hc_flag_full.loc[valid_mask],
            shc_inv=(
                invaded_saturation_full.loc[valid_mask]
                if req.correction_method
                in ("invaded_zone_standard", "sxo_flushed_zone")
                else None
            ),
            vsh_gr=vsh_gr_s.loc[valid_mask] if vsh_gr_s.notna().any() else None,
            correction_method=req.correction_method,
        )
        hc_summary = {
            "correction_method": req.correction_method,
            "tvd_source": tvd_source,
            "corr_angle": round(mean_corr_angle, 2),
            "hc_flagged_count": n_hc,
            "valid_count": n_valid,
            "hc_flagged_pct": round((n_hc / n_valid) * 100.0, 1)
            if n_valid > 0
            else 0.0,
            "gr_clean": float(req.gr_clean) if req.gr_clean is not None else None,
            "gr_clay": float(req.gr_clay) if req.gr_clay is not None else None,
            "mean_vsh_gr_hc": mean_vsh_gr_hc,
            "mean_dnphi": mean_dnphi,
            "mean_drhob": mean_drhob,
            "mean_invaded_hc_saturation": (
                round(float(invaded_saturation_full.loc[hc_active].mean()), 4)
                if req.correction_method
                in ("invaded_zone_standard", "sxo_flushed_zone")
                and invaded_saturation_full.loc[hc_active].notna().any()
                else None
            ),
            "qc_assertions": qc_assertions,
        }

        save_cols = [
            c
            for c in (
                "NPHI_HC",
                "RHOB_HC",
                "HC_FLAG",
                "VSH_GR",
                "TEMP_FL",
                "PRES_FL",
                "RHO_W",
                "RHO_O",
                "RHO_G",
                "RHO_O_APP",
                "RHO_G_APP",
                "HI_W",
                "HI_O",
                "HI_G",
                "Z_FACTOR",
                "RHO_H",
                "RHO_H_APP",
                "HI_H",
                "SHC_INV",
            )
            if c in out_df.columns
        ]
        saved_rows = 0
        save_mask = valid_mask.copy()
        if tvd is not None:
            save_mask |= pd.Series(np.isfinite(tvd), index=df.index, dtype=bool)
        if req.save:
            save_df = out_df.loc[save_mask, ["DEPTH"] + save_cols]
            saved_rows = _save_curves_to_well(project_id, well_name, save_df)
        else:
            _update_in_memory_well_cache(
                project_id,
                well_name,
                out_df.loc[save_mask, ["DEPTH"] + save_cols],
            )

        stats_out = {
            "NPHI_HC": _curve_summary_stats(nphi_hc_full),
            "RHOB_HC": _curve_summary_stats(rhob_hc_full),
            "HC_FLAG": _curve_summary_stats(hc_flag_full),
        }
        if req.correction_method in ("invaded_zone_standard", "sxo_flushed_zone"):
            stats_out["SHC_INV"] = _curve_summary_stats(invaded_saturation_full)
        if "VSH_GR" in out_df.columns:
            stats_out["VSH_GR"] = _curve_summary_stats(out_df["VSH_GR"])
        for curve_name in fluid_curves:
            stats_out[curve_name] = _curve_summary_stats(out_df[curve_name])

        return {
            "well_name": well_name,
            "corr_angle": round(mean_corr_angle, 3),
            "hc_summary": hc_summary,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats_out,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"HC correction failed: {e}") from e


@router.post(
    "/wells/{well_name}/den_correction",
    summary="Compute depth-aligned bulk density correction (den_correction) from NPHI and calibrated VSH_GR",
)
def workspace_den_correction(
    project_id: int, well_name: str, req: WorkspaceDenCorrectionRequest
) -> Dict[str, Any]:
    """Reconstruct RHOB from NPHI and calibrated VSH_GR using den_correction."""
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _apply_qc_weighted_inputs(df, req)
        nphi, rhob = _select_nphi_rhob(df, use_hc_corrected=False)
        valid_mask = nphi.notna() & rhob.notna()
        if not valid_mask.any():
            raise ValueError(
                "No valid NPHI and RHOB pairs found in the selected interval"
            )

        vsh_gr_s = _compute_vsh_from_request(df, req)
        if not vsh_gr_s.notna().any():
            raise ValueError(
                "GR, CGR, or VSH_GR curve is required to run density correction (den_correction)"
            )

        rho_w = float(req.rho_water)
        if req.sync_endpoints:
            rho_ma_val, phin_sh_val, phid_sh_val = den_correction_params_from_endpoints(
                req.dry_sand_point, req.dry_clay_point, rho_water=rho_w
            )
        else:
            rho_ma_val = float(req.rho_ma)
            phin_sh_val = float(req.phin_sh)
            phid_sh_val = float(req.phid_sh)

        # Samples already hydrocarbon-corrected are protected: den_correction assumes
        # water-filled NPHI, and gas-depressed NPHI would synthesize too-dense RHOB.
        if req.protect_hc_rows and "HC_FLAG" in df.columns:
            hc_prev_mask = (
                pd.to_numeric(df["HC_FLAG"], errors="coerce").fillna(0.0) >= 0.5
            )
        else:
            hc_prev_mask = pd.Series(False, index=df.index, dtype=bool)

        if req.enable_coal_flagging:
            coal_mask = _compute_coal_mask(
                df,
                enable_coal_flagging=True,
                coal_rhob_max=req.coal_rhob_max,
                coal_nphi_min=req.coal_nphi_min,
                coal_window_size=req.coal_window_size,
                coal_trend_factor=req.coal_trend_factor,
                coal_buffer_pts=req.coal_buffer_pts,
                coal_bridge_gap=req.coal_bridge_gap,
                coal_adaptive_shoulder=req.coal_adaptive_shoulder,
            )
        else:
            coal_mask = pd.Series(False, index=df.index, dtype=bool)

        scope_mode = (req.scope or "vsh_mismatch").strip().lower()
        if scope_mode == "badhole_only":
            badhole_mask = _resolve_badhole_mask(df, auto_detect_if_missing=True)
            active_mask = valid_mask & (~coal_mask) & badhole_mask & vsh_gr_s.notna()
        elif scope_mode == "vsh_mismatch":
            badhole_mask = _resolve_badhole_mask(df, auto_detect_if_missing=False)
            A = req.dry_sand_point
            C = req.dry_clay_point
            D = (1.0, rho_w)
            # Bulk clay volume from the matrix-clay-water triangle (same convention
            # as VSH_GR and den_correction; independent of endpoint ordering).
            _, vcl_dn_np = nd_triangle_coords(
                nphi.loc[valid_mask].to_numpy(dtype=float),
                rhob.loc[valid_mask].to_numpy(dtype=float),
                A,
                C,
                D,
            )
            vsh_dn_raw = pd.Series(np.nan, index=df.index, dtype=float)
            vsh_dn_raw.loc[valid_mask] = np.clip(vcl_dn_np, 0.0, 1.0)
            mismatch_mask = (vsh_dn_raw - vsh_gr_s).abs() >= float(
                req.vsh_mismatch_threshold
            )
            active_mask = (
                valid_mask
                & (~coal_mask)
                & (badhole_mask | mismatch_mask)
                & vsh_gr_s.notna()
            )
        else:
            active_mask = valid_mask & (~coal_mask) & vsh_gr_s.notna()
        active_mask = active_mask & (~hc_prev_mask)

        nphi_hc_full = nphi.copy()
        rhob_hc_full = rhob.copy()
        den_flag_full = pd.Series(0.0, index=df.index, dtype=float)
        hc_flag_full = pd.Series(0.0, index=df.index, dtype=float)
        if hc_prev_mask.any():
            # Preserve previous hydrocarbon correction results
            hc_flag_full.loc[hc_prev_mask] = 1.0
            for col, target in (("NPHI_HC", nphi_hc_full), ("RHOB_HC", rhob_hc_full)):
                if col in df.columns:
                    prev = pd.to_numeric(df[col], errors="coerce")
                    keep = hc_prev_mask & prev.notna()
                    target.loc[keep] = prev.loc[keep]

        if active_mask.any():
            nphi_act = nphi.loc[active_mask].to_numpy(dtype=float)
            vsh_act = vsh_gr_s.loc[active_mask].to_numpy(dtype=float)
            rhob_rec = np.asarray(
                den_correction(
                    nphi_act,
                    vsh_gr=vsh_act,
                    phin_sh=phin_sh_val,
                    phid_sh=phid_sh_val,
                    rho_ma=rho_ma_val,
                    rho_water=rho_w,
                ),
                dtype=float,
            )
            rhob_hc_full.loc[active_mask] = np.clip(rhob_rec, 1.65, 2.98)
            den_flag_full.loc[active_mask] = 1.0

        out_cols_dict: Dict[str, Any] = {
            "DEPTH": df["DEPTH"],
            "NPHI_HC": nphi_hc_full,
            "RHOB_HC": rhob_hc_full,
            "RHOB_DEN_CORR": rhob_hc_full,
            "DEN_CORR_FLAG": den_flag_full,
            "HC_FLAG": hc_flag_full,
            "VSH_GR": vsh_gr_s,
        }
        out_df = pd.DataFrame(out_cols_dict)

        n_valid = int(valid_mask.sum())
        n_corr = int(active_mask.sum())
        drhob_s = rhob_hc_full.loc[active_mask] - rhob.loc[active_mask]
        mean_drhob = round(float(drhob_s.mean()), 4) if n_corr > 0 else 0.0
        mean_abs_drhob = round(float(drhob_s.abs().mean()), 4) if n_corr > 0 else 0.0
        mean_vsh_gr = (
            round(float(vsh_gr_s.loc[active_mask].mean()), 4) if n_corr > 0 else None
        )

        den_summary = {
            "scope": scope_mode,
            "sync_endpoints": bool(req.sync_endpoints),
            "corrected_count": n_corr,
            "hc_protected_count": int((valid_mask & hc_prev_mask).sum()),
            "valid_count": n_valid,
            "corrected_pct": round((n_corr / n_valid) * 100.0, 1)
            if n_valid > 0
            else 0.0,
            "rho_ma": round(rho_ma_val, 4),
            "phin_sh": round(phin_sh_val, 4),
            "phid_sh": round(phid_sh_val, 4),
            "gr_clean": float(req.gr_clean) if req.gr_clean is not None else None,
            "gr_clay": float(req.gr_clay) if req.gr_clay is not None else None,
            "mean_vsh_gr": mean_vsh_gr,
            "mean_drhob": mean_drhob,
            "mean_abs_drhob": mean_abs_drhob,
        }

        save_cols = [
            "NPHI_HC",
            "RHOB_HC",
            "RHOB_DEN_CORR",
            "DEN_CORR_FLAG",
            "HC_FLAG",
            "VSH_GR",
        ]
        saved_rows = 0
        if req.save:
            save_df = out_df.loc[valid_mask, ["DEPTH"] + save_cols]
            saved_rows = _save_curves_to_well(project_id, well_name, save_df)
        else:
            _update_in_memory_well_cache(
                project_id,
                well_name,
                out_df.loc[valid_mask, ["DEPTH"] + save_cols],
            )

        stats_out = {col: _curve_summary_stats(out_df[col]) for col in save_cols}
        return {
            "well_name": well_name,
            "den_summary": den_summary,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats_out,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Density correction failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/badhole_flagging",
    summary="Compute depth-aligned BADHOLE flag (Caliper, DRHO, RHOB/NPHI bounds, and Rugosity) on server",
)
def workspace_badhole_flagging(
    project_id: int, well_name: str, req: WorkspaceBadholeRequest
) -> Dict[str, Any]:
    """Compute BADHOLE, BS, and DCALI aligned on DEPTH and optionally save to the database."""
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        # Drop any previously generated BS column so re-running with updated
        # auto_bitsize / bitsize_default / hole_sections parameters always recomputes BS fresh.
        df_bh_input = df.drop(columns=["BS"], errors="ignore")
        if req.use_hole_sections and "DEPTH" in df_bh_input.columns:
            hs_list = _load_well_hole_sections(project_id, well_name)
            if hs_list:
                bs_from_hs = _synthesize_bitsize_series(df_bh_input["DEPTH"], hs_list)
                if bs_from_hs.notna().any():
                    df_bh_input = df_bh_input.copy()
                    df_bh_input["BS"] = bs_from_hs
        bh_df = badhole_flagging(
            df_bh_input,
            thold=float(req.cali_threshold),
            use_cali=bool(req.use_cali),
            auto_bitsize=bool(req.auto_bitsize),
            bitsize_default=float(req.bitsize_default),
            use_drho=bool(req.use_drho),
            drho_threshold=float(req.drho_threshold),
            use_rhob_nphi=bool(req.use_rhob_nphi),
            rhob_min=float(req.rhob_min),
            rhob_max=float(req.rhob_max),
            nphi_max=float(req.nphi_max),
            exclude_coal=bool(req.exclude_coal),
            use_rugosity=bool(req.use_rugosity),
            rugosity_window=int(req.rugosity_window),
            rhob_trend_factor=float(req.rhob_trend_factor),
            cali_spike_threshold=float(req.cali_spike_threshold),
            cali_deriv_threshold=float(req.cali_deriv_threshold),
        )
        out_cols = ["DEPTH", "BADHOLE", "BADHOLE_BASE"]
        if "BS" in bh_df.columns and bh_df["BS"].notna().any():
            out_cols.append("BS")
        if "DCALI" in bh_df.columns and bh_df["DCALI"].notna().any():
            out_cols.append("DCALI")

        out_df = bh_df[
            [c for c in out_cols if c in bh_df.columns or c in ("DEPTH", "BADHOLE")]
        ].copy()
        out_df["BADHOLE"] = pd.to_numeric(out_df["BADHOLE"], errors="coerce").fillna(
            0.0
        )
        out_df["BADHOLE_BASE"] = out_df["BADHOLE"].copy()

        saved_rows = 0
        if req.save:
            saved_rows = _save_curves_to_well(project_id, well_name, out_df)
        else:
            _update_in_memory_well_cache(project_id, well_name, out_df)

        summary = dict(bh_df.attrs.get("badhole_summary") or {})
        save_stat_cols = [c for c in out_cols if c != "DEPTH"]
        stats = {col: _curve_summary_stats(out_df[col]) for col in save_stat_cols}
        return {
            "well_name": well_name,
            "saved": req.save,
            "saved_rows": saved_rows,
            "summary": summary,
            "badhole_summary": summary,
            "stats": stats,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Badhole flagging failed: {e}"
        ) from e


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
                db_name = resolve_db_well_name(project_id, well_name)
                well_orm = session.scalar(
                    select(db_models.Well).filter_by(
                        project_id=project_id, name=db_name
                    )
                )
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


class BatchEvaluationRequest(BaseModel):
    """Single-well model settings to preview for selected well/zone combinations.

    Well and zone lists must each contain 1-100 non-blank names. Optional correction
    and Thomas-Stieber settings are applied as part of the isolated evaluation chain;
    parameter snapshots are persisted per zone only when a preview is applied.
    """

    well_names: List[str] = Field(min_length=1, max_length=100)
    zones: List[str] = Field(min_length=1, max_length=100)
    lithology: WorkspaceLithologyRequest
    porosity: WorkspacePorosityRequest
    permeability: WorkspacePermeabilityRequest
    saturation: WorkspaceSaturationRequest
    hc_correction: Optional[WorkspaceHCCorrectionRequest] = None
    den_correction: Optional[WorkspaceDenCorrectionRequest] = None
    thomas_stieber: Optional[WorkspaceThomasStieberRequest] = None
    parameter_snapshots: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    @field_validator("well_names", "zones")
    @classmethod
    def validate_names(cls, names: List[str]) -> List[str]:
        if any(not name.strip() for name in names):
            raise ValueError("Well and zone names must not be blank")
        return [name.strip() for name in names]


class BatchEvaluationApplyRequest(BaseModel):
    """Select previewed well/zone results and provide their input fingerprints."""

    preview_id: str
    fingerprints: Dict[str, Dict[str, str]]


_FilterRequest = TypeVar("_FilterRequest", bound=WorkspaceFilterBase)

_BATCH_PREVIEW_TTL_SECONDS = 1800
_BATCH_PREVIEW_MAX_BYTES = 256 * 1024 * 1024
_BATCH_PREVIEW_MAX_COUNT = 16
_batch_preview_lock = threading.RLock()


@dataclass
class _BatchPreviewItem:
    """Computed curves, baseline profile, and save state for one well/zone."""

    fingerprint: str
    computed: pd.DataFrame
    baseline: pd.DataFrame
    saved: bool = False


@dataclass
class _BatchPreview:
    """Process-local batch preview retained until expiry or explicit release."""

    project_id: int
    request: BatchEvaluationRequest
    items: Dict[Tuple[str, str], _BatchPreviewItem]
    expires_at: float
    size: int


_batch_previews: Dict[str, _BatchPreview] = {}


def _batch_preview_get(project_id: int, preview_id: str) -> _BatchPreview:
    """Return a live preview for its owning project, removing expired entries."""
    now = time.monotonic()
    for key in list(_batch_previews):
        if _batch_previews[key].expires_at <= now:
            del _batch_previews[key]
    preview = _batch_previews.get(preview_id)
    if preview is None or preview.project_id != project_id:
        raise HTTPException(
            status_code=404, detail="Preview expired or is unavailable; preview again"
        )
    return preview


def _batch_fingerprint(
    project_id: int,
    well_name: str,
    zone: str,
    req: BatchEvaluationRequest,
    baseline: pd.DataFrame,
) -> str:
    """Hash the request and current zone inputs so apply can reject stale previews."""
    populated = baseline.dropna(axis=1, how="all")
    digest_data = {
        "project_id": project_id,
        "well_name": well_name,
        "zone": zone,
        "request": req.model_dump(mode="json", exclude={"well_names", "zones"}),
        "baseline": dataframe_to_columnar(
            populated.reindex(sorted(populated.columns), axis=1)
        ),
    }
    return hashlib.sha256(
        json.dumps(
            digest_data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _batch_evaluate_zone(
    project_id: int, well_name: str, zone: str, req: BatchEvaluationRequest
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute one zone without persistence and return metrics, curves, and baseline.

    Raises ValueError for unsupported settings, missing zone data, duplicate depths,
    or evaluations that do not produce valid comparison curves.
    """
    baseline = _get_filtered_well_df(project_id, well_name, zones=[zone])
    if baseline["DEPTH"].duplicated().any():
        raise ValueError("Duplicate depths prevent reliable batch evaluation")
    if req.hc_correction is not None and req.den_correction is not None:
        raise ValueError("Choose only one log correction")
    if (
        req.hc_correction is not None
        and req.hc_correction.correction_method == "invaded_zone_standard"
    ):
        raise ValueError(
            "Invaded-zone correction requires per-well mud-filtrate metadata "
            "and is not supported in batch evaluation"
        )
    if req.saturation.qv_method == "crossplot":
        raise ValueError(
            "Crossplot Qv calibration must be validated per well "
            "and is not supported in batch evaluation"
        )
    if req.porosity.method not in ("den", "neu_den"):
        raise ValueError(
            "Sonic and averaging porosity methods are supported only in single-well evaluation"
        )
    use_corrected = req.hc_correction is not None or req.den_correction is not None
    if (
        req.lithology.use_hc_corrected != use_corrected
        or req.porosity.use_hc_corrected != use_corrected
    ):
        raise ValueError("Correction and lithology/porosity settings do not match")
    if (
        req.permeability.use_thomas_stieber or req.saturation.use_thomas_stieber
    ) and req.thomas_stieber is None:
        raise ValueError("Thomas-Stieber inputs require Thomas-Stieber evaluation")

    isolated = _IsolatedEvaluation(project_id, well_name, baseline.copy())
    # A previous evaluation must never be treated as an output of the current run.
    stale_cols = list(ALL_LITHOLOGY_VOL_COLS) + [
        "PHIT",
        "PHIE",
        "PHID",
        "PHIT_SH",
        "RHOM",
        "PHIT_SAND",
        "VSH_LAM",
        "VSH_DIS",
        "VSH_STR",
        "RSAND_TS",
        "NPHI_HC",
        "RHOB_HC",
        "GR_ENH",
        "NPHI_ENH",
        "RHOB_ENH",
        "GR_RECON",
        "NPHI_RECON",
        "RHOB_RECON",
        "DECONV_WEIGHT",
    ]
    isolated.data = isolated.data.drop(columns=stale_cols, errors="ignore")
    token = _isolated_evaluation.set(isolated)
    stage = "preflight"
    try:

        def scoped(model: _FilterRequest) -> _FilterRequest:
            updates: Dict[str, Any] = {
                "save": False,
                "zones": [zone],
                "min_depth": None,
                "max_depth": None,
            }
            if hasattr(model, "manual_overrides"):
                updates["manual_overrides"] = None
            return model.model_copy(update=updates)

        if req.hc_correction is not None:
            stage = "hydrocarbon correction"
            workspace_hc_correction(project_id, well_name, scoped(req.hc_correction))
        if req.den_correction is not None:
            stage = "density correction"
            workspace_den_correction(project_id, well_name, scoped(req.den_correction))
        stage = "lithology"
        lithology_result = workspace_lithology(
            project_id, well_name, scoped(req.lithology)
        )
        lithology_data = lithology_result["data"]
        extra_lithology = {
            col: lithology_data[col]
            for col in ("PROJ_NPHI", "PROJ_RHOB", "PHIT_CONSTRUCTED")
            if col in lithology_data
        }
        if extra_lithology:
            _update_in_memory_well_cache(
                project_id,
                well_name,
                pd.DataFrame({"DEPTH": lithology_data["DEPTH"], **extra_lithology}),
            )
        stage = "porosity"
        porosity_result = workspace_porosity(
            project_id, well_name, scoped(req.porosity)
        )
        porosity_data = porosity_result["data"]
        if "PHIT_SH" in porosity_data:
            _update_in_memory_well_cache(
                project_id,
                well_name,
                pd.DataFrame(
                    {
                        "DEPTH": porosity_data["DEPTH"],
                        "PHIT_SH": porosity_data["PHIT_SH"],
                    }
                ),
            )
        if req.thomas_stieber is not None:
            stage = "Thomas-Stieber"
            workspace_thomas_stieber(project_id, well_name, scoped(req.thomas_stieber))
        stage = "permeability"
        workspace_permeability(
            project_id,
            well_name,
            scoped(req.permeability).model_copy(
                update={
                    "depths": None,
                    "phit": None,
                    "vclay": None,
                    "vsilt": None,
                    "phit_sand": None,
                    "vsh_lam": None,
                    "vsh_dis": None,
                }
            ),
        )
        stage = "saturation"
        saturation_result = workspace_saturation(
            project_id,
            well_name,
            scoped(req.saturation).model_copy(
                update={
                    "depths": None,
                    "phit": None,
                    "vclay": None,
                    "phit_sand": None,
                    "vsh_lam": None,
                    "vsh_dis": None,
                    "rsand_ts": None,
                }
            ),
        )
        saturation_data = saturation_result["data"]
        saturation_columns = (
            "TEMP_GRAD",
            "RW",
            "B",
            "QVN",
            "M_STAR",
            "M_CALC",
            "SWT_ARCHIE",
            "SWT_WAXMAN",
            "SWT_SIMANDOUX",
            "SWT_INDONESIAN",
            "SWT_DUAL_WATER",
            "VCL_OVER_PHI",
            "CWA",
        )
        _update_in_memory_well_cache(
            project_id,
            well_name,
            pd.DataFrame(
                {
                    "DEPTH": saturation_data["DEPTH"],
                    **{
                        col: saturation_data[col]
                        for col in saturation_columns
                        if col in saturation_data
                    },
                }
            ),
        )
    except HTTPException as exc:
        raise ValueError(f"{stage}: {exc.detail}") from exc
    finally:
        _isolated_evaluation.reset(token)

    computed = pd.DataFrame(isolated.updates)
    computed.index.name = "DEPTH"
    computed = computed.reset_index()
    if computed.empty:
        raise ValueError("No computed rows were produced")

    metrics: Dict[str, Any] = {}
    base = baseline.set_index("DEPTH")
    for curve in ("VCLAY", "PHIT", "PERM", "SWT"):
        if curve not in computed:
            raise ValueError(f"{stage}: missing computed {curve}")
        values = pd.to_numeric(
            computed.set_index("DEPTH")[curve], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)
        previous = (
            pd.to_numeric(base[curve], errors="coerce").reindex(values.index)
            if curve in base
            else pd.Series(np.nan, index=values.index)
        ).replace([np.inf, -np.inf], np.nan)
        paired = values.notna() & previous.notna()
        ratios = (
            (values[paired & (previous > 0)] / previous[paired & (previous > 0)])
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        metrics[curve] = {
            "valid": int(values.notna().sum()),
            "paired": int(paired.sum()),
            "before": float(previous[paired].median()) if paired.any() else None,
            "after": float(values[paired].median()) if paired.any() else None,
            "after_all": float(values.median()) if values.notna().any() else None,
            "delta": float((values[paired] - previous[paired]).median())
            if paired.any()
            else None,
            "ratio": float(ratios.median()) if not ratios.empty else None,
        }
        if not values.notna().any():
            raise ValueError(f"No valid {curve} values produced")
    fingerprint = _batch_fingerprint(project_id, well_name, zone, req, baseline)
    return (
        {
            "well_name": well_name,
            "zone": zone,
            "status": "ready",
            "rows": len(baseline),
            "metrics": metrics,
            "fingerprint": fingerprint,
        },
        computed,
        baseline,
    )


@router.post(
    "/batch_evaluation/preview",
    summary="Preview isolated single-well evaluations by zone",
)
def workspace_batch_evaluation_preview(
    project_id: int, req: BatchEvaluationRequest
) -> Dict[str, Any]:
    """Evaluate every unique requested well/zone pair and retain successful previews.

    Individual evaluation failures are returned with their well/zone result. Successful
    previews are process-local, size-limited, and expire after the configured TTL.
    """
    if req.lithology.model.lower() == "vsh_bulk":
        raise HTTPException(
            status_code=400,
            detail="Bulk-shale evaluation is currently single-well only",
        )
    results = []
    items: Dict[Tuple[str, str], _BatchPreviewItem] = {}
    size = 0
    for well_name in dict.fromkeys(req.well_names):
        for zone in dict.fromkeys(req.zones):
            try:
                result, computed, baseline = _batch_evaluate_zone(
                    project_id, well_name, zone, req
                )
                profile_baseline = baseline.reindex(
                    columns=["DEPTH", "VCLAY", "PHIT", "PERM", "SWT"]
                ).copy()
                size += int(computed.memory_usage(index=True, deep=True).sum())
                size += int(profile_baseline.memory_usage(index=True, deep=True).sum())
                if size > _BATCH_PREVIEW_MAX_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Preview is too large to retain; select fewer wells or zones",
                    )
                items[(well_name, zone)] = _BatchPreviewItem(
                    fingerprint=result["fingerprint"],
                    computed=computed,
                    baseline=profile_baseline,
                )
                results.append(result)
            except HTTPException as exc:
                if exc.status_code == 413:
                    raise
                results.append(
                    {
                        "well_name": well_name,
                        "zone": zone,
                        "status": "error",
                        "error": str(exc.detail),
                    }
                )
            except ValueError as exc:
                results.append(
                    {
                        "well_name": well_name,
                        "zone": zone,
                        "status": "error",
                        "error": str(exc),
                    }
                )
            except Exception:
                logger.exception(
                    "Batch evaluation failed for well %s zone %s", well_name, zone
                )
                results.append(
                    {
                        "well_name": well_name,
                        "zone": zone,
                        "status": "error",
                        "error": "Unexpected evaluation error; see server logs",
                    }
                )
    preview_id = secrets.token_urlsafe(32)
    with _batch_preview_lock:
        now = time.monotonic()
        for key in list(_batch_previews):
            if _batch_previews[key].expires_at <= now:
                del _batch_previews[key]
        if len(_batch_previews) >= _BATCH_PREVIEW_MAX_COUNT or (
            sum(p.size for p in _batch_previews.values()) + size
            > _BATCH_PREVIEW_MAX_BYTES
        ):
            raise HTTPException(
                status_code=503,
                detail="Preview storage is full; try again after existing previews expire",
            )
        _batch_previews[preview_id] = _BatchPreview(
            project_id,
            req.model_copy(deep=True),
            items,
            now + _BATCH_PREVIEW_TTL_SECONDS,
            size,
        )
    return {"preview_id": preview_id, "results": results}


@router.get("/batch_evaluation/{preview_id}/profile")
def workspace_batch_evaluation_profile(
    project_id: int,
    preview_id: str,
    well_name: str,
    zone: str,
) -> Dict[str, Any]:
    """Return on-demand full-resolution before/after profiles for one previewed zone."""
    with _batch_preview_lock:
        preview = _batch_preview_get(project_id, preview_id)
        item = preview.items.get((well_name, zone))
        if item is None:
            raise HTTPException(status_code=404, detail="Well/zone not in this preview")
        base = item.baseline.set_index("DEPTH")
        computed = item.computed.set_index("DEPTH")
        profiles = {}
        for curve in ("VCLAY", "PHIT", "PERM", "SWT"):
            values = pd.to_numeric(computed[curve], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            previous = (
                pd.to_numeric(base[curve], errors="coerce")
                .reindex(values.index)
                .replace([np.inf, -np.inf], np.nan)
            )
            profiles[curve] = dataframe_to_records(
                pd.DataFrame(
                    {
                        "DEPTH": values.index,
                        "before": previous.to_numpy(),
                        "after": values.to_numpy(),
                    }
                )
            )
        return {"profiles": profiles}


def _save_batch_evaluation(
    project_id: int,
    well_name: str,
    computed: pd.DataFrame,
    entries: List["WorkspaceModuleParamsEntry"],
) -> None:
    """Persist computed curves and associated zone-scoped model parameter snapshots."""
    if is_demo_mode():
        _save_curves_to_well(project_id, well_name, computed)
        if entries:
            try:
                workspace_save_module_params(
                    project_id, well_name, WorkspaceModuleParamsRequest(entries=entries)
                )
            except HTTPException as exc:
                raise ValueError(
                    f"Curves were saved, but parameter snapshots failed: {exc.detail}"
                ) from exc
        return

    db_name = resolve_db_well_name(project_id, well_name)
    cached_before = _get_merged_dataframe_sync(project_id, well_name)
    with get_db() as session:
        well = session.scalar(
            select(db_models.Well).filter_by(project_id=project_id, name=db_name)
        )
        if well is None:
            raise ValueError(f"Well '{well_name}' could not be found for saving")
        proj = db_objects.Project.load(session, project_id=project_id)
        curves = computed.copy()
        curves["WELL_NAME"] = db_name
        proj.update_data(curves, group_by="WELL_NAME")
        if entries:
            config = (
                dict(well.config_data) if isinstance(well.config_data, dict) else {}
            )
            config[MODULE_PARAMS_CONFIG_KEY] = _merge_module_params(
                config.get(MODULE_PARAMS_CONFIG_KEY), entries
            )
            well.config_data = _sanitize_for_json(config)
            flag_modified(well, "config_data")
        proj.save()

    for key in {well_name, db_name}:
        ephemeral = _ephemeral_well_configs.get((project_id, key))
        if ephemeral and MODULE_PARAMS_CONFIG_KEY in ephemeral:
            ephemeral = dict(ephemeral)
            ephemeral.pop(MODULE_PARAMS_CONFIG_KEY)
            _ephemeral_well_configs[(project_id, key)] = ephemeral
    invalidate_well_cache(project_id=project_id, well_name=well_name)
    _update_in_memory_well_cache(project_id, well_name, cached_before)
    _update_in_memory_well_cache(project_id, well_name, computed)


@router.post(
    "/batch_evaluation/apply", summary="Apply reviewed batch evaluation results"
)
def workspace_batch_evaluation_apply(
    project_id: int, req: BatchEvaluationApplyRequest
) -> Dict[str, Any]:
    """Save selected preview results only after verifying their inputs remain current.

    Results are applied independently per well/zone; already-saved or stale results
    return an error entry and must be previewed again.
    """
    results = []
    with _batch_preview_lock:
        preview = _batch_preview_get(project_id, req.preview_id)
        for well_name, zones in req.fingerprints.items():
            for zone, fingerprint in zones.items():
                try:
                    item = preview.items.get((well_name, zone))
                    if item is None:
                        raise ValueError("Well/zone was not in this preview")
                    if item.saved:
                        raise ValueError("This result was already saved; preview again")
                    baseline = _get_filtered_well_df(
                        project_id, well_name, zones=[zone]
                    )
                    if (
                        fingerprint != item.fingerprint
                        or _batch_fingerprint(
                            project_id, well_name, zone, preview.request, baseline
                        )
                        != item.fingerprint
                    ):
                        raise ValueError("Input data changed; preview again")
                    selection = {"zones": [zone], "min_depth": None, "max_depth": None}
                    entries = []
                    for module, params in preview.request.parameter_snapshots.items():
                        if module not in ("litho-poro", "perm", "saturation"):
                            continue
                        clean_params = dict(params)
                        if module in ("saturation", "litho-poro"):
                            clean_params.pop("manualOverrides", None)
                            clean_params.pop("manual_overrides", None)
                            if "litho" in clean_params and isinstance(
                                clean_params["litho"], dict
                            ):
                                clean_params["litho"] = dict(clean_params["litho"])
                                clean_params["litho"].pop("manualOverrides", None)
                                clean_params["litho"].pop("manual_overrides", None)
                        entries.append(
                            WorkspaceModuleParamsEntry(
                                module=module,
                                key=f"zone:{zone}",
                                selection=selection,
                                label=f"Zone {zone}",
                                params=clean_params,
                            )
                        )
                    _save_batch_evaluation(
                        project_id, well_name, item.computed, entries
                    )
                    item.saved = True
                    results.append(
                        {"well_name": well_name, "zone": zone, "status": "saved"}
                    )
                except (ValueError, HTTPException) as exc:
                    results.append(
                        {
                            "well_name": well_name,
                            "zone": zone,
                            "status": "error",
                            "error": str(
                                exc.detail if isinstance(exc, HTTPException) else exc
                            ),
                        }
                    )
                except Exception:
                    logger.exception(
                        "Batch apply failed for well %s zone %s", well_name, zone
                    )
                    results.append(
                        {
                            "well_name": well_name,
                            "zone": zone,
                            "status": "error",
                            "error": "Unexpected apply error; check saved data and server logs",
                        }
                    )
    return {"results": results}


@router.delete("/batch_evaluation/{preview_id}", summary="Release batch preview")
def workspace_batch_evaluation_delete(
    project_id: int, preview_id: str
) -> Dict[str, str]:
    """Release a live batch preview and its retained computed curves."""
    with _batch_preview_lock:
        _batch_preview_get(project_id, preview_id)
        del _batch_previews[preview_id]
    return {"status": "released"}


@router.get("/spectral_mineral_references")
def workspace_spectral_mineral_references(
    project_id: int,
) -> Dict[str, Dict[str, float]]:
    """Return configured illustrative mineral responses, not classification fields."""
    minerals = (
        "KAOLINITE",
        "SMECTITE",
        "ILLITE",
        "CHLORITE",
        "GLAUCONITE",
        "MUSCOVITE",
        "BIOTITE",
        "FELDSPAR",
    )
    return {
        mineral: {
            key: float(Config.MINERALS_LOG_VALUE[mineral][key])
            for key in ("POTA", "THOR", "PEF")
        }
        for mineral in minerals
    }


@router.post(
    "/wells/{well_name}/lithology",
    summary="Compute depth-aligned lithology volumes (SSC, Multi-Mineral, or Vsh-GR) on server",
)
def workspace_lithology(
    project_id: int, well_name: str, req: WorkspaceLithologyRequest
) -> Dict[str, Any]:
    """Compute lithology fractions aligned on DEPTH and optionally save to the database."""
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _apply_qc_weighted_inputs(df, req)
        model = req.model.lower()
        source = (req.gamma_source or "gr").lower()
        out_df = pd.DataFrame({"DEPTH": df["DEPTH"]})
        crossplot_meta: Dict[str, Any] = {}
        save_cols: List[str] = []
        requested_logs: List[str] = []

        if model == "ssc":
            nphi, rhob = _select_nphi_rhob(
                df,
                use_hc_corrected=req.use_hc_corrected,
                use_enhanced=req.use_enhanced_logs,
            )
            valid_mask = nphi.notna() & rhob.notna()
            if not valid_mask.any():
                raise ValueError(
                    "No valid NPHI and RHOB pairs found in the selected interval"
                )

            # The workspace silt endpoint is derived at the configured dry-silt RHOB.
            silt_pt = (None, DRY_SILT_RHOB)
            ssc_model = SandSiltClay(
                dry_sand_point=req.dry_sand_point,
                dry_silt_point=silt_pt,
                dry_clay_point=req.dry_clay_point,
                fluid_point=req.fluid_point,
                wet_clay_point=req.wet_clay_point,
                silt_line_angle=req.silt_line_angle,
            )
            vsand, vsilt, vclay, (proj_x, proj_y) = ssc_model.estimate_lithology(
                nphi[valid_mask].reset_index(drop=True),
                rhob[valid_mask].reset_index(drop=True),
            )

            vsand_s = pd.Series(np.nan, index=df.index, dtype=float)
            vsilt_s = pd.Series(np.nan, index=df.index, dtype=float)
            vclay_s = pd.Series(np.nan, index=df.index, dtype=float)
            px_s = pd.Series(np.nan, index=df.index, dtype=float)
            py_s = pd.Series(np.nan, index=df.index, dtype=float)

            vsand_s.loc[valid_mask] = np.clip(np.asarray(vsand, dtype=float), 0.0, 1.0)
            vsilt_s.loc[valid_mask] = np.clip(np.asarray(vsilt, dtype=float), 0.0, 1.0)
            vclay_s.loc[valid_mask] = np.clip(np.asarray(vclay, dtype=float), 0.0, 1.0)
            if proj_x is not None:
                px_s.loc[valid_mask] = np.asarray(proj_x, dtype=float)
            if proj_y is not None:
                py_s.loc[valid_mask] = np.asarray(proj_y, dtype=float)

            out_df["VSAND"] = vsand_s
            out_df["VSILT"] = vsilt_s
            out_df["VCLAY"] = vclay_s
            out_df["VSH_DN"] = (vclay_s + vsilt_s).clip(0.0, 1.0)
            out_df["PROJ_NPHI"] = px_s
            out_df["PROJ_RHOB"] = py_s
            vsh_gr_s = _compute_vsh_from_request(
                df, req, use_enhanced=req.use_enhanced_logs
            )
            if vsh_gr_s.notna().any():
                out_df["VSH_GR"] = vsh_gr_s
            if source == "derived_cgr":
                th_name = req.thorium_curve.strip().upper()
                k_name = req.potassium_curve.strip().upper()
                if th_name in df.columns and k_name in df.columns:
                    out_df["CGR_SYN"] = pd.Series(
                        spectral_cgr(
                            pd.to_numeric(df[th_name], errors="coerce"),
                            pd.to_numeric(df[k_name], errors="coerce"),
                            req.cgr_th_coefficient,
                            req.cgr_k_coefficient,
                        ),
                        index=df.index,
                    )
                    if "CGR_SYN" not in save_cols:
                        save_cols.append("CGR_SYN")

            # Zero out any non-SSC mineral columns so stale carbonate/evaporite volumes do not persist
            for mcol in ALL_LITHOLOGY_VOL_COLS:
                if mcol not in ("VSAND", "VSILT", "VCLAY"):
                    zero_s = pd.Series(np.nan, index=df.index, dtype=float)
                    zero_s.loc[valid_mask] = 0.0
                    out_df[mcol] = zero_s
            save_cols = list(ALL_LITHOLOGY_VOL_COLS) + [
                c for c in ("VSH_GR", "VSH_DN") if c in out_df.columns
            ]

            crossplot_meta = {
                "dry_sand_point": list(ssc_model.dry_sand_point),
                "dry_silt_point": list(ssc_model.dry_silt_point),
                "dry_clay_point": list(ssc_model.dry_clay_point),
                "fluid_point": list(ssc_model.fluid_point),
            }

        elif model in ("sand_shale", "vsh_nd"):
            nphi, rhob = _select_nphi_rhob(
                df,
                use_hc_corrected=req.use_hc_corrected,
                use_enhanced=req.use_enhanced_logs,
            )
            valid_mask = nphi.notna() & rhob.notna()
            if not valid_mask.any():
                raise ValueError(
                    "No valid NPHI and RHOB pairs found in the selected interval"
                )

            ss_model = SandShale(
                dry_sand_point=req.dry_sand_point,
                dry_clay_point=req.dry_clay_point,
                fluid_point=req.fluid_point,
                wet_clay_point=req.wet_clay_point,
            )
            vsand, vclay, (proj_x, proj_y) = ss_model.estimate_lithology(
                nphi[valid_mask].reset_index(drop=True),
                rhob[valid_mask].reset_index(drop=True),
            )

            vsand_s = pd.Series(np.nan, index=df.index, dtype=float)
            vclay_s = pd.Series(np.nan, index=df.index, dtype=float)
            px_s = pd.Series(np.nan, index=df.index, dtype=float)
            py_s = pd.Series(np.nan, index=df.index, dtype=float)

            vsand_s.loc[valid_mask] = np.clip(np.asarray(vsand, dtype=float), 0.0, 1.0)
            vclay_s.loc[valid_mask] = np.clip(np.asarray(vclay, dtype=float), 0.0, 1.0)
            if proj_x is not None:
                px_s.loc[valid_mask] = np.asarray(proj_x, dtype=float)
            if proj_y is not None:
                py_s.loc[valid_mask] = np.asarray(proj_y, dtype=float)

            out_df["VSAND"] = vsand_s
            out_df["VCLAY"] = vclay_s
            out_df["VSH_DN"] = vclay_s
            out_df["PROJ_NPHI"] = px_s
            out_df["PROJ_RHOB"] = py_s
            vsh_gr_s = _compute_vsh_from_request(
                df, req, use_enhanced=req.use_enhanced_logs
            )
            if vsh_gr_s.notna().any():
                out_df["VSH_GR"] = vsh_gr_s
            if source == "derived_cgr":
                th_name = req.thorium_curve.strip().upper()
                k_name = req.potassium_curve.strip().upper()
                if th_name in df.columns and k_name in df.columns:
                    out_df["CGR_SYN"] = pd.Series(
                        spectral_cgr(
                            pd.to_numeric(df[th_name], errors="coerce"),
                            pd.to_numeric(df[k_name], errors="coerce"),
                            req.cgr_th_coefficient,
                            req.cgr_k_coefficient,
                        ),
                        index=df.index,
                    )
                    if "CGR_SYN" not in save_cols:
                        save_cols.append("CGR_SYN")

            # Zero out any non-SandShale mineral columns (including VSILT) so stale volumes do not persist
            for mcol in ALL_LITHOLOGY_VOL_COLS:
                if mcol not in ("VSAND", "VCLAY"):
                    zero_s = pd.Series(np.nan, index=df.index, dtype=float)
                    zero_s.loc[valid_mask] = 0.0
                    out_df[mcol] = zero_s
            save_cols = list(ALL_LITHOLOGY_VOL_COLS) + [
                c for c in ("VSH_GR", "VSH_DN") if c in out_df.columns
            ]

            crossplot_meta = {
                "dry_sand_point": list(ss_model.dry_sand_point),
                "dry_clay_point": list(ss_model.dry_clay_point),
                "fluid_point": list(ss_model.fluid_point),
            }

        elif model == "multi_mineral":
            requested_logs = [
                str(name).strip().upper() for name in (req.input_logs or []) if name
            ]
            if not requested_logs:
                requested_logs = [
                    name
                    for name in MULTI_MINERAL_DEFAULT_INPUT_LOGS
                    if _resolve_log_column(
                        df,
                        name,
                        use_hc_corrected=req.use_hc_corrected,
                        use_enhanced=req.use_enhanced_logs,
                    )
                    is not None
                ]
            if not requested_logs:
                raise ValueError(
                    "No usable input logs found for multi-mineral inversion. "
                    f"Available: {list(df.columns)}"
                )

            input_logs, valid_mask = _resolve_multi_mineral_input_logs(
                df,
                requested_logs,
                use_hc_corrected=req.use_hc_corrected,
                use_enhanced=req.use_enhanced_logs,
            )
            # Exclude barite-corrupted PEF (>10 b/e- or barite flag) from multi-mineral inversion
            if "PEF" in input_logs:
                pef_s = input_logs["PEF"]
                pef_barite_mask = pd.Series(False, index=df.index, dtype=bool)
                if "ENV_QC_REASON" in df.columns:
                    env_reason = (
                        pd.to_numeric(df["ENV_QC_REASON"], errors="coerce")
                        .fillna(0)
                        .astype(int)
                    )
                    pef_barite_mask |= (env_reason & 2048) != 0
                hs_mm = _load_well_hole_sections(project_id, well_name)
                if hs_mm and "DEPTH" in df.columns:
                    d_mm = pd.to_numeric(df["DEPTH"], errors="coerce")
                    for sec in hs_mm:
                        if sec.get("barite") is True:
                            try:
                                t_v = float(sec.get("top"))
                                b_v = float(sec.get("bottom"))
                                pef_barite_mask |= (d_mm >= min(t_v, b_v)) & (
                                    d_mm <= max(t_v, b_v)
                                )
                            except (TypeError, ValueError):
                                continue
                pef_barite_mask |= pef_s.notna() & (pef_s > 10.0)
                if pef_barite_mask.any():
                    masked_pef = pef_s.where(~pef_barite_mask, np.nan)
                    if not masked_pef.notna().any() and len(input_logs) > 2:
                        input_logs.pop("PEF", None)
                    else:
                        input_logs["PEF"] = masked_pef
                    finite_counts = sum(s.notna() for s in input_logs.values())
                    valid_mask = finite_counts >= min(3, len(input_logs))
            if not valid_mask.any():
                raise ValueError(
                    "No depth rows carry enough valid measurements for multi-mineral "
                    f"inversion using logs: {', '.join(requested_logs)}"
                )

            selected_minerals = [m.upper() for m in (req.minerals or []) if m]
            if not selected_minerals:
                selected_minerals = ["QUARTZ", "CALCITE", "DOLOMITE", "SHALE"]

            mm_model = MultiMineral(
                minerals=selected_minerals,
                phi_max=req.phi_max,
                linearize_pef=req.linearize_pef,
            )
            # Apply user GR clean / GR clay endpoints to instance-local mineral responses without mutating global Config
            mm_model.responses = {
                k: dict(v) for k, v in Config.MINERALS_LOG_VALUE.items()
            }
            if req.gr_clean is not None:
                for clean_min in (
                    "QUARTZ",
                    "CALCITE",
                    "DOLOMITE",
                    "ANHYDRITE",
                    "GYPSUM",
                    "HALITE",
                ):
                    if clean_min in mm_model.responses:
                        mm_model.responses[clean_min]["GR"] = float(req.gr_clean)
            if req.gr_clay is not None and "SHALE" in mm_model.responses:
                mm_model.responses["SHALE"]["GR"] = float(req.gr_clay)

            # Resolve deep resistivity (RT) log for Stage 2 non-linear fluid saturation and HC partitioning
            rt_candidates = ("RT", "RD", "RDEP", "RDEEP", "LLD", "RILD", "RESD", "ILD")
            rt_col = None
            if req.rt_curve and req.rt_curve.strip().upper() in df.columns:
                rt_col = req.rt_curve.strip().upper()
            else:
                for cand in rt_candidates:
                    if (
                        cand in df.columns
                        and pd.to_numeric(df[cand], errors="coerce").notna().any()
                    ):
                        rt_col = cand
                        break

            user_req_logs = [
                str(x).strip().upper() for x in (req.input_logs or []) if x
            ]
            use_rt = rt_col is not None and (
                len(user_req_logs) == 0
                or "RT" in user_req_logs
                or rt_col in user_req_logs
            )

            rt_data = None
            if use_rt and rt_col is not None:
                rt_s = pd.to_numeric(df[rt_col], errors="coerce")
                if rt_s.loc[valid_mask].notna().any():
                    rt_data = rt_s.loc[valid_mask].to_numpy(dtype=float)

            res_df = mm_model.estimate_lithology(
                logs={
                    name: series[valid_mask].to_numpy(dtype=float)
                    for name, series in input_logs.items()
                },
                rt=rt_data,
                auto_scale=req.auto_scale,
                phi_max=req.phi_max,
                linearize_pef=req.linearize_pef,
            )

            for col in res_df.columns:
                col_series = pd.Series(np.nan, index=df.index, dtype=float)
                col_vals = res_df[col]
                if pd.api.types.is_bool_dtype(col_vals):
                    col_vals = col_vals.astype(float)
                col_series.loc[valid_mask] = pd.to_numeric(
                    col_vals, errors="coerce"
                ).to_numpy(dtype=float)
                out_df[col] = col_series
                if col.startswith("V") or col in (
                    "PHIT_CONSTRUCTED",
                    "SWT",
                    "BVW",
                    "AVG_ERROR",
                    "CHI2_ERROR",
                    "OPTIMIZER_SUCCESS",
                ):
                    save_cols.append(col)

            # Explicitly zero out all unselected mineral volume columns (including VSILT) so deselected minerals clear cleanly
            for mcol in ALL_LITHOLOGY_VOL_COLS:
                if mcol not in out_df.columns:
                    zero_s = pd.Series(np.nan, index=df.index, dtype=float)
                    zero_s.loc[valid_mask] = 0.0
                    out_df[mcol] = zero_s
                if mcol not in save_cols:
                    save_cols.append(mcol)
            mineral_cols = [c for c in ALL_LITHOLOGY_VOL_COLS if c != "VSHALE"]
            mineral_sum = out_df[mineral_cols].sum(axis=1, min_count=1)
            for mcol in mineral_cols:
                out_df[mcol] = out_df[mcol].div(mineral_sum.where(mineral_sum > 1e-12))

        elif model == "vsh_gr":
            source = req.gamma_source.lower()
            if source == "derived_cgr":
                th_name = req.thorium_curve.strip().upper()
                k_name = req.potassium_curve.strip().upper()
                if not th_name or not k_name or th_name not in df or k_name not in df:
                    raise ValueError(
                        "Derived CGR requires selected thorium and potassium curves"
                    )
                gr = pd.Series(
                    spectral_cgr(
                        pd.to_numeric(df[th_name], errors="coerce"),
                        pd.to_numeric(df[k_name], errors="coerce"),
                        req.cgr_th_coefficient,
                        req.cgr_k_coefficient,
                    ),
                    index=df.index,
                )
                out_df["CGR_SYN"] = gr
                save_cols.append("CGR_SYN")
            elif source in ("gr", "cgr"):
                if (
                    source == "gr"
                    and req.use_enhanced_logs
                    and "GR_ENH" in df.columns
                    and df["GR_ENH"].notna().any()
                ):
                    name = "GR_ENH"
                else:
                    name = "GR" if source == "gr" else req.gamma_curve.strip().upper()
                if not name or name not in df:
                    raise ValueError(
                        f"Selected gamma curve '{name}' not found in well data"
                    )
                gr = pd.to_numeric(df[name], errors="coerce")
            else:
                raise ValueError("Gamma source must be GR, CGR, or derived_cgr")
            valid_mask = pd.Series(np.isfinite(gr), index=df.index)
            if not valid_mask.any():
                raise ValueError("No valid gamma values found in selected interval")
            clean = req.gr_clean if source == "gr" else req.gamma_clean
            shale = req.gr_clay if source == "gr" else req.gamma_shale
            if source != "gr" and (
                not np.isfinite(clean) or not np.isfinite(shale) or shale <= clean
            ):
                raise ValueError(
                    "Shale gamma endpoint must be greater than clean endpoint"
                )
            if (
                clean is not None
                and shale is not None
                and abs(float(shale) - float(clean)) > 1e-6
            ):
                vsh = (
                    (gr[valid_mask] - float(clean)) / (float(shale) - float(clean))
                ).to_numpy(dtype=float)
            else:
                vsh = gr_index(gr[valid_mask].reset_index(drop=True))
            vclay_s = pd.Series(np.nan, index=df.index, dtype=float)
            vclay_s.loc[valid_mask] = np.clip(
                np.asarray(vsh, dtype=float).ravel(), 0.0, 1.0
            )
            vsand_s = (1.0 - vclay_s).clip(0.0, 1.0)
            out_df["VCLAY"] = vclay_s
            out_df["VSAND"] = vsand_s
            for mcol in ALL_LITHOLOGY_VOL_COLS:
                if mcol not in ("VCLAY", "VSAND"):
                    zero_s = pd.Series(np.nan, index=df.index, dtype=float)
                    zero_s.loc[valid_mask] = 0.0
                    out_df[mcol] = zero_s
            save_cols.extend(ALL_LITHOLOGY_VOL_COLS)
        else:
            raise ValueError(f"Unsupported lithology model: {req.model}")

        enable_coal = bool(req.enable_coal_flagging)
        baseline_coal = _resolve_baseline_coal_mask(
            df,
            enable_coal_flagging=enable_coal,
            coal_rhob_max=req.coal_rhob_max,
            coal_nphi_min=req.coal_nphi_min,
            coal_window_size=req.coal_window_size,
            coal_trend_factor=req.coal_trend_factor,
            coal_buffer_pts=req.coal_buffer_pts,
            coal_bridge_gap=req.coal_bridge_gap,
            coal_adaptive_shoulder=req.coal_adaptive_shoulder,
        )
        coal_mask = baseline_coal.copy()

        # Badhole interval treatment for lithology volumes
        bh_mode = (req.badhole_treatment or "none").strip().lower()
        baseline_badhole = _resolve_baseline_badhole_mask(
            df, auto_detect_if_missing=(bh_mode != "none")
        )
        badhole_mask = baseline_badhole.copy()

        # Apply manual interactive overrides if provided
        if req.manual_overrides:
            depth_series = df["DEPTH"]
            for ov in req.manual_overrides:
                if not isinstance(ov, dict) or ov.get("enabled") is False:
                    continue
                top_d = ov.get("top")
                bot_d = ov.get("bottom")
                if top_d is None or bot_d is None:
                    continue
                try:
                    t_val = min(float(top_d), float(bot_d))
                    b_val = max(float(top_d), float(bot_d))
                except (ValueError, TypeError):
                    continue
                mask = (depth_series >= t_val) & (depth_series <= b_val)
                if not mask.any():
                    continue

                c_mode = (
                    str(ov.get("coalMode") or ov.get("coal_mode") or "").lower().strip()
                )
                bh_mode_ov = (
                    str(ov.get("badholeMode") or ov.get("badhole_mode") or "")
                    .lower()
                    .strip()
                )
                target = (
                    str(ov.get("target") or ov.get("flag_type") or "").upper().strip()
                )
                action = str(ov.get("action") or "").lower().strip()
                if target in ("COAL", "BOTH"):
                    c_mode = action or "flag"
                if target in ("BADHOLE", "BOTH"):
                    bh_mode_ov = action or "flag"

                if c_mode in ("flag", "force_coal", "coal", "1", "true"):
                    coal_mask.loc[mask] = True
                elif c_mode in ("clear", "clear_coal", "not_coal", "0", "false"):
                    coal_mask.loc[mask] = False

                if bh_mode_ov in ("flag", "force_badhole", "badhole", "1", "true"):
                    badhole_mask.loc[mask] = True
                elif bh_mode_ov in (
                    "clear",
                    "clear_badhole",
                    "good_hole",
                    "0",
                    "false",
                ):
                    badhole_mask.loc[mask] = False

        coal_flag_s = pd.Series(np.nan, index=df.index, dtype=float)
        coal_flag_s.loc[valid_mask] = np.where(coal_mask.loc[valid_mask], 1.0, 0.0)
        out_df["COAL_FLAG"] = coal_flag_s
        if "COAL_FLAG" not in save_cols:
            save_cols.append("COAL_FLAG")

        # Preserve COAL_FLAG_BASE
        out_df["COAL_FLAG_BASE"] = pd.Series(np.nan, index=df.index, dtype=float)
        out_df["COAL_FLAG_BASE"].loc[valid_mask] = np.where(
            baseline_coal.loc[valid_mask], 1.0, 0.0
        )
        if "COAL_FLAG_BASE" not in save_cols:
            save_cols.append("COAL_FLAG_BASE")

        active_coal = valid_mask & coal_mask
        if active_coal.any():
            if "VCOAL" not in out_df.columns:
                vcoal_s = pd.Series(np.nan, index=df.index, dtype=float)
                vcoal_s.loc[valid_mask] = 0.0
                out_df["VCOAL"] = vcoal_s
            for mcol in ALL_LITHOLOGY_VOL_COLS:
                if mcol in out_df.columns:
                    out_df.loc[active_coal, mcol] = 1.0 if mcol == "VCOAL" else 0.0
            if "PHIT_CONSTRUCTED" in out_df.columns:
                out_df.loc[active_coal, "PHIT_CONSTRUCTED"] = 0.0
            if "VCOAL" not in save_cols and "VCOAL" in out_df.columns:
                save_cols.append("VCOAL")
        elif "VCOAL" in out_df.columns:
            # When active_coal is not flagged or cleared, ensure VCOAL is zeroed
            if model in ("ssc", "sand_shale", "vsh_nd", "vsh_gr"):
                out_df["VCOAL"] = pd.Series(0.0, index=df.index, dtype=float)
                out_df.loc[~valid_mask, "VCOAL"] = np.nan

        active_badhole = badhole_mask & (~coal_mask)
        out_df["BADHOLE"] = np.where(badhole_mask, 1.0, 0.0)
        if "BADHOLE" not in save_cols:
            save_cols.append("BADHOLE")

        # Always preserve pristine BADHOLE_BASE
        out_df["BADHOLE_BASE"] = np.where(baseline_badhole, 1.0, 0.0)
        if "BADHOLE_BASE" not in save_cols:
            save_cols.append("BADHOLE_BASE")

        if bh_mode != "none" and active_badhole.any():
            if bh_mode in ("vsh_gr", "gr"):
                vsh_bh_s = _compute_vsh_from_request(
                    df, req, use_enhanced=req.use_enhanced_logs
                )
                bh_gr = active_badhole & vsh_bh_s.notna()
                if bh_gr.any():
                    vsh_v = vsh_bh_s.loc[bh_gr].to_numpy(dtype=float)
                    phin_sh = (
                        float(req.dry_clay_point[0])
                        if (req.dry_clay_point and req.dry_clay_point[0] is not None)
                        else 0.33
                    )
                    rho_ma_sand = (
                        float(req.dry_sand_point[1])
                        if (req.dry_sand_point and req.dry_sand_point[1] is not None)
                        else 2.65
                    )
                    rho_fl = (
                        float(req.fluid_point[1])
                        if (req.fluid_point and len(req.fluid_point) > 1)
                        else 1.0
                    )
                    nphi_raw_s = (
                        pd.to_numeric(df["NPHI"], errors="coerce")
                        if "NPHI" in df.columns
                        else pd.Series(np.nan, index=df.index, dtype=float)
                    )
                    nphi_bh = (
                        nphi_raw_s.loc[bh_gr]
                        .clip(0.0, 0.42)
                        .fillna(
                            pd.Series(
                                0.18 * (1.0 - vsh_v) + phin_sh * vsh_v,
                                index=df.index[bh_gr],
                            )
                        )
                        .to_numpy(dtype=float)
                    )
                    gr_bh = (
                        pd.to_numeric(df.loc[bh_gr, "GR"], errors="coerce")
                        .fillna(50.0)
                        .to_numpy(dtype=float)
                    )
                    # Endpoint-consistent den_correction parameters (honours the
                    # matrix-clay-fluid triangle instead of a fixed phid_sh).
                    try:
                        rho_ma_dc, phin_sh_dc, phid_sh_dc = (
                            den_correction_params_from_endpoints(
                                (
                                    float(req.dry_sand_point[0]),
                                    rho_ma_sand,
                                )
                                if (
                                    req.dry_sand_point
                                    and req.dry_sand_point[0] is not None
                                )
                                else (-0.02, rho_ma_sand),
                                (
                                    phin_sh,
                                    float(req.dry_clay_point[1]),
                                )
                                if (
                                    req.dry_clay_point
                                    and req.dry_clay_point[1] is not None
                                )
                                else (phin_sh, 2.7),
                                rho_water=rho_fl,
                            )
                        )
                    except ValueError:
                        rho_ma_dc, phin_sh_dc, phid_sh_dc = rho_ma_sand, phin_sh, 0.05
                    rhob_rec = np.asarray(
                        den_correction(
                            nphi_bh,
                            gr_bh,
                            vsh_gr=vsh_v,
                            phin_sh=phin_sh_dc,
                            phid_sh=phid_sh_dc,
                            rho_ma=rho_ma_dc,
                            rho_water=rho_fl,
                        ),
                        dtype=float,
                    )
                    rho_ma_bh = np.asarray(
                        rho_matrix(vsand=1.0 - vsh_v, vclay=vsh_v), dtype=float
                    )
                    rho_ma_bh = np.where(
                        (rho_ma_bh > 1.2) & np.isfinite(rho_ma_bh),
                        rho_ma_bh,
                        rho_ma_sand,
                    )
                    phit_bh = np.clip(
                        np.asarray(
                            density_porosity(rhob_rec, rho_ma_bh, rho_fl), dtype=float
                        ),
                        0.0,
                        0.45,
                    )
                    out_df.loc[bh_gr, "VCLAY"] = vsh_v
                    out_df.loc[bh_gr, "VSAND"] = 1.0 - vsh_v
                    for mcol in ALL_LITHOLOGY_VOL_COLS:
                        if mcol not in ("VCLAY", "VSAND") and mcol in out_df.columns:
                            out_df.loc[bh_gr, mcol] = 0.0
                    if "PHIT_CONSTRUCTED" in out_df.columns:
                        out_df.loc[bh_gr, "PHIT_CONSTRUCTED"] = phit_bh
            elif bh_mode == "interpolate":
                for mcol in ALL_LITHOLOGY_VOL_COLS:
                    if mcol in out_df.columns:
                        out_df.loc[active_badhole, mcol] = np.nan
                        out_df[mcol] = (
                            out_df[mcol]
                            .interpolate(method="linear", limit_direction="both")
                            .clip(0.0, 1.0)
                        )
                if "PHIT_CONSTRUCTED" in out_df.columns:
                    out_df.loc[active_badhole, "PHIT_CONSTRUCTED"] = np.nan
                    out_df["PHIT_CONSTRUCTED"] = (
                        out_df["PHIT_CONSTRUCTED"]
                        .interpolate(method="linear", limit_direction="both")
                        .clip(0.0, 0.6)
                    )
            elif bh_mode in ("ignore", "null", "nan"):
                for mcol in ALL_LITHOLOGY_VOL_COLS:
                    if mcol in out_df.columns:
                        out_df.loc[active_badhole, mcol] = np.nan
                for extra_c in ("PHIT_CONSTRUCTED", "PROJ_NPHI", "PROJ_RHOB"):
                    if extra_c in out_df.columns:
                        out_df.loc[active_badhole, extra_c] = np.nan

        if model == "ssc":
            out_df["VSHALE"] = out_df["VCLAY"] + out_df["VSILT"]
        else:
            out_df["VSHALE"] = out_df["VCLAY"]
        if "VSHALE" not in save_cols:
            save_cols.append("VSHALE")

        saved_rows = 0
        if save_cols:
            valid_save_mask = out_df[save_cols].notna().any(axis=1) | active_badhole
            if model in ("vsh_gr", "sand_shale", "vsh_nd"):
                valid_save_mask = pd.Series(True, index=df.index)
            save_df = out_df.loc[valid_save_mask, ["DEPTH"] + save_cols]
            if req.save:
                saved_rows = _save_curves_to_well(
                    project_id,
                    well_name,
                    save_df,
                    clear_nulls=model in ("vsh_gr", "sand_shale", "vsh_nd"),
                )
            else:
                _update_in_memory_well_cache(project_id, well_name, save_df)

        _record_well_model_config(
            project_id,
            well_name,
            {
                "litho_model_key": model,
                "litho_minerals": (
                    [m.upper() for m in (req.minerals or []) if m]
                    if model == "multi_mineral"
                    else None
                ),
                "litho_input_logs": (
                    requested_logs if model == "multi_mineral" else None
                ),
                "phi_max": req.phi_max if model == "multi_mineral" else None,
                "linearize_pef": req.linearize_pef
                if model == "multi_mineral"
                else None,
                "porosity_method_key": req.porosity_method,
                "use_hc_corrected": req.use_hc_corrected,
                "gr_clean": req.gr_clean,
                "gr_clay": req.gr_clay,
                "gamma": {
                    **req.model_dump(include=set(GammaParameters.model_fields)),
                    "gamma_source": source,
                }
                if model in ("vsh_gr", "ssc", "sand_shale", "vsh_nd")
                else None,
                "dry_sand_point": (
                    crossplot_meta.get("dry_sand_point")
                    if isinstance(crossplot_meta, dict)
                    and crossplot_meta.get("dry_sand_point")
                    else (list(req.dry_sand_point) if req.dry_sand_point else None)
                ),
                "dry_silt_point": (
                    crossplot_meta.get("dry_silt_point")
                    if isinstance(crossplot_meta, dict)
                    and crossplot_meta.get("dry_silt_point")
                    else (list(req.dry_silt_point) if req.dry_silt_point else None)
                ),
                "dry_clay_point": (
                    crossplot_meta.get("dry_clay_point")
                    if isinstance(crossplot_meta, dict)
                    and crossplot_meta.get("dry_clay_point")
                    else (list(req.dry_clay_point) if req.dry_clay_point else None)
                ),
                "fluid_point": (
                    crossplot_meta.get("fluid_point")
                    if isinstance(crossplot_meta, dict)
                    and crossplot_meta.get("fluid_point")
                    else (list(req.fluid_point) if req.fluid_point else None)
                ),
                "silt_line_angle": req.silt_line_angle,
                "badhole_treatment": bh_mode,
            },
            persist_db=bool(req.save),
        )
        stats = {col: _curve_summary_stats(out_df[col]) for col in save_cols}
        mm_summary = None
        if model == "multi_mineral" and "CHI2_ERROR" in out_df:
            chi2_valid = pd.to_numeric(out_df["CHI2_ERROR"], errors="coerce").dropna()
            avg_valid = pd.to_numeric(out_df.get("AVG_ERROR"), errors="coerce").dropna()
            opt_valid = pd.to_numeric(
                out_df.get("OPTIMIZER_SUCCESS"), errors="coerce"
            ).dropna()
            mm_summary = {
                "chi2_mean": round(float(chi2_valid.mean()), 3)
                if not chi2_valid.empty
                else None,
                "chi2_p50": round(float(chi2_valid.median()), 3)
                if not chi2_valid.empty
                else None,
                "avg_error_mean": round(float(avg_valid.mean()), 2)
                if not avg_valid.empty
                else None,
                "success_rate": round(float(opt_valid.mean()) * 100.0, 1)
                if not opt_valid.empty
                else None,
            }
            if "rt_col" in locals() and rt_col and "SWT" in out_df:
                sw_s = pd.to_numeric(out_df["SWT"], errors="coerce").dropna()
                voil_s = pd.to_numeric(out_df.get("VOIL"), errors="coerce").dropna()
                vgas_s = pd.to_numeric(out_df.get("VGAS"), errors="coerce").dropna()
                mm_summary["rt_curve"] = rt_col
                mm_summary["sw_mean"] = (
                    round(float(sw_s.mean()), 3) if not sw_s.empty else None
                )
                mm_summary["voil_mean"] = (
                    round(float(voil_s.mean()), 4) if not voil_s.empty else None
                )
                mm_summary["vgas_mean"] = (
                    round(float(vgas_s.mean()), 4) if not vgas_s.empty else None
                )
        return {
            "well_name": well_name,
            "model": model,
            "badhole_treatment": bh_mode,
            "badhole_count": int(active_badhole.sum()),
            "saved": req.save,
            "saved_rows": saved_rows,
            "crossplot": crossplot_meta,
            "stats": stats,
            "multi_mineral_summary": mm_summary,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Lithology calculation failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/thomas_stieber",
    summary="Compute Thomas-Stieber thin-bed shale partitioning (VSH_LAM, VSH_DIS, VSH_STR, PHIT_SAND) and Hagiwara RT_MOD",
)
def workspace_thomas_stieber(
    project_id: int, well_name: str, req: WorkspaceThomasStieberRequest
) -> Dict[str, Any]:
    """Compute Thomas-Stieber laminated/dispersed/structural shale volumes, sand lamina porosity, and Hagiwara resistivity."""
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _apply_qc_weighted_inputs(df, req)
        dry_sand_poro = max(0.05, min(float(req.dry_sand_poro), 0.50))
        dry_shale_poro = max(0.01, min(float(req.dry_shale_poro), 0.45))

        tb = ThinBeds(
            dry_sand_poro=dry_sand_poro,
            dry_shale_poro=dry_shale_poro,
            dry_sand_point=req.dry_sand_point,
            dry_clay_point=req.dry_clay_point,
            fluid_point=req.fluid_point,
        )

        has_existing = (
            req.use_existing_phit_vsh
            and not req.use_enhanced_logs
            and "PHIT" in df.columns
            and ("VCLAY" in df.columns or "VSHALE" in df.columns)
        )

        phit_s = (
            pd.to_numeric(df["PHIT"], errors="coerce")
            if "PHIT" in df.columns
            else pd.Series(np.nan, index=df.index, dtype=float)
        )
        vclay_col = (
            "VCLAY"
            if "VCLAY" in df.columns
            else ("VSHALE" if "VSHALE" in df.columns else None)
        )
        vclay_bulk_s = (
            pd.to_numeric(df[vclay_col], errors="coerce")
            if vclay_col is not None
            else pd.Series(np.nan, index=df.index, dtype=float)
        )

        if not has_existing or not (phit_s.notna() & vclay_bulk_s.notna()).any():
            nphi, rhob = _select_nphi_rhob(
                df,
                use_hc_corrected=req.use_hc_corrected,
                use_enhanced=req.use_enhanced_logs,
            )
            valid_nd = nphi.notna() & rhob.notna()
            if not valid_nd.any():
                raise ValueError(
                    "No valid PHIT/VCLAY or NPHI/RHOB pairs found in the selected interval"
                )
            _, vsh_tb, phit_tb, _, _, _, _, _, _, _ = tb.estimate_litho_poro(
                nphi[valid_nd].to_numpy(dtype=float),
                rhob[valid_nd].to_numpy(dtype=float),
            )
            phit_s.loc[valid_nd] = np.clip(np.asarray(phit_tb, dtype=float), 0.0, 0.5)
            vsh_norm_nd = np.clip(np.asarray(vsh_tb, dtype=float), 0.0, 1.0)
            vclay_bulk_s.loc[valid_nd] = vsh_norm_nd

        valid_mask = phit_s.notna() & vclay_bulk_s.notna()
        if not valid_mask.any():
            raise ValueError(
                "No valid porosity and shale volume rows available for Thomas-Stieber estimation"
            )

        phit_v = np.clip(phit_s.loc[valid_mask].to_numpy(dtype=float), 0.0, 0.55)
        vclay_bulk_v = np.clip(
            vclay_bulk_s.loc[valid_mask].to_numpy(dtype=float), 0.0, 1.0
        )

        vsh_ts_v = vclay_bulk_v

        (
            vsh_lam_raw,
            vsh_dis_raw,
            vsand_dis_raw,
            phit_sand_raw,
            vsh_str_raw,
            phisand_ts_raw,
            phie_ts_raw,
        ) = tb.litho_poro_fraction(phit_v, vsh_ts_v)
        vsh_lam_raw = np.asarray(vsh_lam_raw, dtype=float)
        vsh_dis_raw = np.asarray(vsh_dis_raw, dtype=float)
        vsand_dis_raw = np.asarray(vsand_dis_raw, dtype=float)
        phit_sand_raw = np.asarray(phit_sand_raw, dtype=float)
        vsh_str_raw = np.asarray(vsh_str_raw, dtype=float)
        phie_ts_raw = np.asarray(phie_ts_raw, dtype=float)

        if not req.estimate_structural_shale:
            vsh_str_raw = np.zeros_like(vsh_str_raw)

        # Partition bulk VCLAY into VSH_LAM + VSH_DIS + VSH_STR == VCLAY so
        # Track 4 mineral stacking stays exact across the three-way split
        vsh_lam_norm = np.clip(vsh_lam_raw, 0.0, vsh_ts_v)
        vsh_str_norm = np.clip(
            vsh_str_raw, 0.0, np.maximum(vsh_ts_v - vsh_lam_norm, 0.0)
        )
        lam_fraction = np.where(
            vsh_ts_v > 1e-5,
            np.clip(vsh_lam_norm / vsh_ts_v, 0.0, 1.0),
            0.0,
        )
        str_fraction = np.where(
            vsh_ts_v > 1e-5,
            np.clip(vsh_str_norm / vsh_ts_v, 0.0, 1.0),
            0.0,
        )
        str_fraction = np.clip(str_fraction, 0.0, np.maximum(1.0 - lam_fraction, 0.0))
        vsh_lam_bulk = np.clip(vclay_bulk_v * lam_fraction, 0.0, vclay_bulk_v)
        vsh_str_bulk = np.clip(
            vclay_bulk_v * str_fraction,
            0.0,
            np.maximum(vclay_bulk_v - vsh_lam_bulk, 0.0),
        )
        vsh_dis_bulk = np.clip(
            vclay_bulk_v - vsh_lam_bulk - vsh_str_bulk, 0.0, vclay_bulk_v
        )
        vsand_dis_clamped = np.clip(vsand_dis_raw, 0.0, 1.0)
        phit_sand_clamped = np.clip(
            np.where(np.isfinite(phit_sand_raw), phit_sand_raw, phit_v),
            0.0,
            max(dry_sand_poro * 1.15, 0.45),
        )
        # In pure shale (Vsh > 0.95), intrinsic sand lamina porosity tapers to shale porosity
        phit_sand_clamped = np.where(
            vsh_ts_v > 0.95, phit_v, np.maximum(phit_sand_clamped, phit_v)
        )
        phisand_ts_clamped = phit_sand_clamped
        phit_ts_clamped = np.clip(phit_v, 0.0, 0.55)
        phie_ts_clamped = np.clip(
            np.where(np.isfinite(phie_ts_raw), phie_ts_raw, phit_v),
            0.0,
            phit_ts_clamped,
        )

        # Hagiwara (1995) anisotropic thin-bed resistivity forward model
        rsand = max(0.05, float(req.rsand))
        rv_shale = max(0.05, float(req.rv_shale))
        rh_shale = max(0.05, float(req.rh_shale))
        theta = max(0.0, min(float(req.theta), 89.9))

        rt_mod_v = np.asarray(
            tb.resistivity_modelling(
                vsh_lam_norm,
                rsand=rsand,
                rv_shale=rv_shale,
                rh_shale=rh_shale,
                theta=theta,
            ),
            dtype=float,
        )
        rt_mod_v = np.clip(rt_mod_v, 0.05, 5000.0)

        # Invert true sand-lamina resistivity RSAND_TS from measured RT & VSH_LAM (with Hagiwara parallel conductivity)
        rsand_ts_v = np.full_like(rt_mod_v, rsand)
        for rt_alias in ("RT", "RD", "RDEP", "RDEEP", "LLD", "RILD"):
            if rt_alias in df.columns:
                rt_m = pd.to_numeric(
                    df.loc[valid_mask, rt_alias], errors="coerce"
                ).to_numpy(dtype=float)
                valid_rt_m = np.isfinite(rt_m) & (rt_m > 0.05)
                if valid_rt_m.any():
                    # Parallel horizontal conductivity: 1/Rt = Vsh_lam/Rh_shale + (1 - Vsh_lam)/Rsand
                    c_meas = 1.0 / np.maximum(rt_m, 0.05)
                    c_sh = vsh_lam_norm / rh_shale
                    sand_frac = np.maximum(1.0 - vsh_lam_norm, 0.05)
                    # Blend measured conductivity subtraction with forward Rsand prior where shale fraction is high
                    c_sand_inv = (c_meas - 0.85 * c_sh) / sand_frac
                    r_inv = np.where(
                        c_sand_inv > (1.0 / max(rsand * 3.0, 500.0)),
                        1.0 / np.maximum(c_sand_inv, 1e-4),
                        rsand,
                    )
                    r_inv = np.clip(
                        np.maximum(r_inv, rt_m), 0.1, max(rsand * 3.0, 1000.0)
                    )
                    rsand_ts_v = np.where(valid_rt_m, r_inv, rsand)
                break

        out_df = pd.DataFrame({"DEPTH": df["DEPTH"]})
        for col_name, arr_vals in (
            ("VSH_LAM", vsh_lam_bulk),
            ("VSH_DIS", vsh_dis_bulk),
            ("VSH_STR", vsh_str_bulk),
            ("VSAND_DIS", vsand_dis_clamped),
            ("PHIT_SAND", phit_sand_clamped),
            ("PHISAND_TS", phisand_ts_clamped),
            ("PHIT_TS", phit_ts_clamped),
            ("PHIE_TS", phie_ts_clamped),
            ("RT_MOD", rt_mod_v),
            ("RSAND_TS", rsand_ts_v),
            ("VSH_TS", vsh_ts_v),
        ):
            s_col = pd.Series(np.nan, index=df.index, dtype=float)
            s_col.loc[valid_mask] = arr_vals
            out_df[col_name] = s_col

        save_cols = [
            "VSH_LAM",
            "VSH_DIS",
            "VSH_STR",
            "VSAND_DIS",
            "PHIT_SAND",
            "PHISAND_TS",
            "PHIT_TS",
            "PHIE_TS",
            "RT_MOD",
            "RSAND_TS",
            "VSH_TS",
        ]
        saved_rows = 0
        save_df = out_df.loc[valid_mask, ["DEPTH"] + save_cols]
        if req.save:
            saved_rows = _save_curves_to_well(project_id, well_name, save_df)
        else:
            _update_in_memory_well_cache(project_id, well_name, save_df)

        # Compute summary & resistivity fit metrics against measured RT if present
        rt_rmse_decade: Optional[float] = None
        for rt_alias in ("RT", "RD", "RDEP", "RDEEP", "LLD", "RILD"):
            if rt_alias in df.columns:
                rt_meas = pd.to_numeric(
                    df.loc[valid_mask, rt_alias], errors="coerce"
                ).to_numpy(dtype=float)
                valid_rt = (
                    np.isfinite(rt_meas)
                    & (rt_meas > 0)
                    & np.isfinite(rt_mod_v)
                    & (rt_mod_v > 0)
                )
                if valid_rt.any():
                    diff_log = np.log10(rt_mod_v[valid_rt]) - np.log10(
                        rt_meas[valid_rt]
                    )
                    rt_rmse_decade = round(float(np.sqrt(np.mean(diff_log**2))), 4)
                break

        sand_mask = vsh_ts_v < 0.65
        mean_uplift = (
            round(
                float(np.nanmean(phit_sand_clamped[sand_mask] - phit_v[sand_mask])), 4
            )
            if sand_mask.any()
            else 0.0
        )

        _record_well_model_config(
            project_id,
            well_name,
            {"thomas_stieber_enabled": True},
            persist_db=bool(req.save),
        )
        stats = {col: _curve_summary_stats(out_df[col]) for col in save_cols}
        return {
            "well_name": well_name,
            "saved": req.save,
            "saved_rows": saved_rows,
            "summary": {
                "mean_vsh_lam": round(float(np.nanmean(vsh_lam_bulk)), 4),
                "mean_vsh_dis": round(float(np.nanmean(vsh_dis_bulk)), 4),
                "mean_vsh_str": round(float(np.nanmean(vsh_str_bulk)), 4),
                "mean_phit_sand": round(float(np.nanmean(phit_sand_clamped)), 4),
                "mean_phie_ts": round(float(np.nanmean(phie_ts_clamped)), 4),
                "mean_porosity_uplift_vv": mean_uplift,
                "rt_rmse_decade": rt_rmse_decade,
                "lower_vertex_vsh": round(dry_sand_poro, 4),
                "lower_vertex_phit": round(dry_sand_poro * dry_shale_poro, 4),
                "upper_vertex_vsh": round(1.0 - dry_sand_poro, 4),
                "upper_vertex_phit": round(
                    dry_sand_poro + (1.0 - dry_sand_poro) * dry_shale_poro, 4
                ),
            },
            "stats": stats,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Thomas-Stieber calculation failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/resolution_enhancement",
    summary="Enhance and resolution-match GR, NPHI, and RHOB via 1D constrained deconvolution",
)
def workspace_resolution_enhancement(
    project_id: int, well_name: str, req: WorkspaceResolutionEnhancementRequest
) -> Dict[str, Any]:
    """Run 1D constrained deconvolution and inter-sensor resolution harmonization on nuclear logs.

    Emits ``<CURVE>_ENH`` (enhanced), ``<CURVE>_RECON`` (forward-convolved parity), and
    ``DECONV_WEIGHT`` (composite borehole reliability weight) columns. Raw curves are untouched.
    """
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        if "DEPTH" not in df.columns:
            raise ValueError("DEPTH column not found in well data")

        result = harmonize_nuclear_logs(
            df,
            depth_col="DEPTH",
            mode=req.mode,
            method=req.method,
            target_fwhm_m=req.target_fwhm_m,
            curves=[c.strip().upper() for c in req.curves] if req.curves else None,
            nyquist_factor=req.nyquist_factor,
            lambda_reg=req.lambda_reg,
            lambda_vol=req.lambda_vol,
            morozov_tau=req.morozov_tau,
            huber_delta_mult=req.huber_delta_mult,
            volume_window_m=req.volume_window_m,
            noise_cap_mult=req.noise_cap_mult,
            resample_nonuniform=req.resample_nonuniform,
            check_alignment=req.check_alignment,
        )

        out_df = result.df
        enh_cols = [
            c
            for c in out_df.columns
            if c.endswith("_ENH") or c.endswith("_RECON") or c == "DECONV_WEIGHT"
        ]
        save_cols = ["DEPTH"] + enh_cols
        saved_rows = 0
        if req.save and enh_cols:
            saved_rows = _save_curves_to_well(project_id, well_name, out_df[save_cols])
        elif enh_cols:
            _update_in_memory_well_cache(project_id, well_name, out_df[save_cols])

        stats = {col: _curve_summary_stats(out_df[col]) for col in enh_cols}
        return {
            "well_name": well_name,
            "mode": req.mode,
            "method": req.method,
            "target_fwhm_m": round(result.target_fwhm_m, 4),
            "depth_step_m": round(result.depth_step_m, 4),
            "depth_uom": result.depth_uom,
            "enhanced_curves": enh_cols,
            "diagnostics": {
                name: diag.as_dict() for name, diag in result.diagnostics.items()
            },
            "alignment_lags_samples": result.alignment_lags_samples,
            "warnings": result.warnings,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats,
            **dataframe_to_columnar(out_df[save_cols]),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Resolution enhancement failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/porosity",
    summary="Compute depth-aligned porosity curves (PHIT, PHIE, PHID) on server",
)
def workspace_porosity(
    project_id: int, well_name: str, req: WorkspacePorosityRequest
) -> Dict[str, Any]:
    """Compute PHIT, PHIE, PHID, and PHIT_SH aligned on DEPTH and compare against core CPORE."""
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _apply_qc_weighted_inputs(df, req)
        nphi, rhob = _select_nphi_rhob(
            df,
            use_hc_corrected=req.use_hc_corrected,
            use_enhanced=req.use_enhanced_logs,
        )
        valid_mask = nphi.notna() & rhob.notna()
        if not valid_mask.any():
            raise ValueError(
                "No valid NPHI and RHOB pairs found in the selected interval"
            )

        # Match workspace lithology: derive the silt endpoint at configured RHOB.
        silt_pt = (None, DRY_SILT_RHOB)
        ssc_model = SandSiltClay(
            dry_sand_point=req.dry_sand_point,
            dry_silt_point=silt_pt,
            dry_clay_point=req.dry_clay_point,
            fluid_point=req.fluid_point,
            wet_clay_point=req.wet_clay_point,
            silt_line_angle=req.silt_line_angle,
        )
        nphi_s = nphi[valid_mask].reset_index(drop=True)
        rhob_s = rhob[valid_mask].reset_index(drop=True)
        nphi_v = nphi_s.to_numpy(dtype=float)
        rhob_v = rhob_s.to_numpy(dtype=float)

        lith_model = (req.lithology_model or "").lower()
        if lith_model == "ssc":
            candidate_min_cols = ("VSAND", "VSILT", "VCLAY", "VCOAL")
        elif lith_model in ("vsh_gr", "sand_shale", "vsh_nd"):
            candidate_min_cols = ("VSAND", "VCLAY", "VCOAL")
        else:
            candidate_min_cols = tuple(
                c for c in ALL_LITHOLOGY_VOL_COLS if c != "VSHALE"
            )
        mineral_vol_cols = [c for c in candidate_min_cols if c in df.columns]

        n_valid = int(valid_mask.sum())
        vol_kwargs: Dict[str, np.ndarray] = {}
        total_min_vol = np.zeros(n_valid, dtype=float)
        for c in mineral_vol_cols:
            arr = (
                pd.to_numeric(df.loc[valid_mask, c], errors="coerce")
                .fillna(0.0)
                .clip(0.0, 1.0)
                .to_numpy(dtype=float)
            )
            vol_kwargs[c.lower()] = arr
            total_min_vol += arr

        norm_kwargs: Dict[str, np.ndarray] = {
            k: np.divide(
                v, total_min_vol, out=np.zeros_like(v), where=total_min_vol > 1e-6
            )
            for k, v in vol_kwargs.items()
        }

        # Fallback to lithology estimation where no mineral volumes exist yet
        need_fallback = total_min_vol <= 1e-6
        if np.any(need_fallback) or req.method.lower() == "neu_den":
            if lith_model in ("sand_shale", "vsh_nd"):
                ss_model = SandShale(
                    dry_sand_point=req.dry_sand_point,
                    dry_clay_point=req.dry_clay_point,
                    fluid_point=req.fluid_point,
                    wet_clay_point=req.wet_clay_point,
                )
                vsand_m, vclay_m, _ = ss_model.estimate_lithology(nphi_s, rhob_s)
                if np.any(need_fallback):
                    norm_kwargs["vsand"] = np.where(
                        need_fallback,
                        np.asarray(vsand_m, dtype=float),
                        norm_kwargs.get("vsand", np.zeros(n_valid, dtype=float)),
                    )
                    norm_kwargs["vclay"] = np.where(
                        need_fallback,
                        np.asarray(vclay_m, dtype=float),
                        norm_kwargs.get("vclay", np.zeros(n_valid, dtype=float)),
                    )
            else:
                vsand_m, vsilt_m, vclay_m, _ = ssc_model.estimate_lithology(
                    nphi_s, rhob_s
                )
                if np.any(need_fallback):
                    vsand_fb = np.asarray(vsand_m, dtype=float)
                    vsilt_fb = np.asarray(vsilt_m, dtype=float)
                    vclay_fb = np.asarray(vclay_m, dtype=float)
                    norm_kwargs["vsand"] = np.where(
                        need_fallback,
                        vsand_fb,
                        norm_kwargs.get("vsand", np.zeros(n_valid, dtype=float)),
                    )
                    norm_kwargs["vsilt"] = np.where(
                        need_fallback,
                        vsilt_fb,
                        norm_kwargs.get("vsilt", np.zeros(n_valid, dtype=float)),
                    )
                    norm_kwargs["vclay"] = np.where(
                        need_fallback,
                        vclay_fb,
                        norm_kwargs.get("vclay", np.zeros(n_valid, dtype=float)),
                    )

        # Calculate matrix density from unnormalized mineral fractions and density porosity
        rho_ma = np.asarray(rho_matrix(**norm_kwargs), dtype=float)
        rho_ma = np.where((rho_ma > 1.2) & np.isfinite(rho_ma), rho_ma, 2.65)
        rho_ma_mineral = rho_ma.copy()

        # Project-scoped grain density correlation override: replace the mineral-model
        # matrix density with the core-calibrated rho_ma(z). Supports both the single
        # anchored gamma driver and the multi-log ridge/Huber fit.
        gdc = getattr(req, "grain_density_correlation", None)
        gdc_provenance: Optional[Dict[str, Any]] = None
        if gdc is not None and gdc.enabled:
            rho_ma_corr = _apply_grain_density_correlation(df, valid_mask, gdc)
            if rho_ma_corr is not None:
                # Only override where the correlation is valid; keep the mineral-model
                # rho_ma elsewhere so sparse/absent driver points stay robust.
                replaced = np.isfinite(rho_ma_corr)
                rho_ma = np.where(replaced, rho_ma_corr, rho_ma)
                if replaced.any():
                    delta = rho_ma_corr[replaced] - rho_ma_mineral[replaced]
                    gdc_provenance = {
                        "applied": True,
                        "mode": (
                            "multivariate"
                            if list(getattr(gdc, "driver_cols", []) or [])
                            else "single"
                        ),
                        "drivers": list(getattr(gdc, "driver_cols", []) or [])
                        or [getattr(gdc, "driver_col", None)],
                        "points_replaced": int(replaced.sum()),
                        "points_total": int(valid_mask.sum()),
                        "rho_ma_mean": round(float(np.mean(rho_ma_corr[replaced])), 4),
                        "rho_ma_mineral_mean": round(
                            float(np.mean(rho_ma_mineral[replaced])), 4
                        ),
                        "delta_mean": round(float(np.mean(delta)), 4),
                        "delta_abs_mean": round(float(np.mean(np.abs(delta))), 4),
                    }

        phid_v = np.asarray(
            density_porosity(rhob_v, rho_ma, req.fluid_point[1]), dtype=float
        )

        # Continuous apparent fluid density (RHO_FL) engine. When active it replaces
        # the static density porosity with the iteratively corrected PHID and emits
        # the diagnostic RHO_FL / RHO_MF / SXO_EST / PHID_RAW_100 / RHO_FL_TIER curves.
        # Auto-route to pre-HC RHOB (RHOB_ENV_CORR / RHOB) when use_hc_corrected is active
        # so hydrocarbon density is not stripped twice.
        rho_fl_curves: Dict[str, np.ndarray] = {}
        rho_fl_pre_hc_rerouted = False
        fd_cfg = req.fluid_density
        if fd_cfg is not None and fd_cfg.mode != "static":
            rho_fl_rhob_v = rhob_v
            if req.use_hc_corrected:
                pre_hc_rhob_col = _resolve_log_column(
                    df,
                    "RHOB",
                    use_hc_corrected=False,
                    use_enhanced=req.use_enhanced_logs,
                )
                if pre_hc_rhob_col is not None:
                    pre_hc_rhob_arr = pd.to_numeric(
                        df.loc[valid_mask, pre_hc_rhob_col], errors="coerce"
                    ).to_numpy(dtype=float)
                    rho_fl_rhob_v = np.where(
                        np.isfinite(pre_hc_rhob_arr), pre_hc_rhob_arr, rhob_v
                    )
                    rho_fl_pre_hc_rerouted = True
            well_header: Dict[str, Any] = {}
            contacts: List[Dict[str, Any]] = []
            try:
                with get_db() as session:
                    proj = db_objects.Project.load(session, project_id=project_id)
                    well_obj = proj.get_well(
                        resolve_db_well_name(project_id, well_name)
                    )
                    if well_obj._orm_well and isinstance(
                        well_obj._orm_well.header_data, dict
                    ):
                        well_header = dict(well_obj._orm_well.header_data)
                    contacts_df = well_obj.get_fluid_contacts()
                    if isinstance(contacts_df, pd.DataFrame) and not contacts_df.empty:
                        contacts = contacts_df.to_dict(orient="records")
            except Exception:
                well_header = {}
                contacts = []
            eph_hdr = _ephemeral_well_headers.get((project_id, well_name))
            if eph_hdr:
                well_header = {**well_header, **eph_hdr}

            bh_mask = _resolve_badhole_mask(df, auto_detect_if_missing=False)
            hs_for_rho = (
                _load_well_hole_sections(project_id, well_name)
                if getattr(fd_cfg, "use_hole_sections", True)
                else []
            )
            rho_fl_result = _compute_continuous_rho_fluid(
                df=df.loc[valid_mask],
                depth=df.loc[valid_mask, "DEPTH"],
                rhob_v=rho_fl_rhob_v,
                rho_ma=rho_ma,
                cfg=fd_cfg,
                well_header=well_header,
                contacts=contacts,
                badhole_mask=bh_mask.loc[valid_mask],
                hole_sections=hs_for_rho,
            )
            phid_engine = np.asarray(rho_fl_result["PHID"], dtype=float)
            phid_v = np.where(np.isfinite(phid_engine), phid_engine, phid_v)
            rho_fl_curves = {
                "RHO_FL": np.asarray(rho_fl_result["RHO_FL"], dtype=float),
                "RHO_MF": np.asarray(rho_fl_result["RHO_MF"], dtype=float),
                "SXO_EST": np.asarray(rho_fl_result["SXO_EST"], dtype=float),
                "PHID_RAW_100": np.asarray(rho_fl_result["PHID_RAW_100"], dtype=float),
                "RHO_FL_TIER": np.asarray(rho_fl_result["RHO_FL_TIER"], dtype=float),
            }

        if req.method.lower() == "neu_den":
            xplot_model = (
                "ss" if lith_model in ("sand_shale", "vsh_nd") else req.crossplot_model
            )
            dry_clay_pt = (
                ss_model.dry_clay_point
                if (lith_model in ("sand_shale", "vsh_nd") and "ss_model" in locals())
                else ssc_model.dry_clay_point
            )
            phit_v = np.asarray(
                neu_den_xplot_poro(
                    nphi_s,
                    rhob_s,
                    model=xplot_model,
                    dry_min1_point=req.dry_sand_point,
                    dry_silt_point=ssc_model.dry_silt_point,
                    dry_clay_point=dry_clay_pt,
                    fluid_point=req.fluid_point,
                ),
                dtype=float,
            )
        elif req.method.startswith("avg_"):
            phit_v = np.asarray(
                porosity_correction_averaging(
                    nphi_v,
                    rhob_v,
                    rho_ma,
                    method=req.method[4:],
                    rho_fluid=req.fluid_point[1],
                ),
                dtype=float,
            )
        elif req.method.startswith("sonic_"):
            dt_col = next((c for c in ("DTC", "DT") if c in df.columns), None)
            if dt_col is None:
                raise ValueError("Sonic porosity requires a DTC or DT curve")
            dt_v = pd.to_numeric(df.loc[valid_mask, dt_col], errors="coerce").to_numpy(
                dtype=float
            )
            if not np.any(np.isfinite(dt_v) & (dt_v > 0)):
                raise ValueError(
                    "No valid sonic transit times found in the selected interval"
                )
            mineral_dt = {
                volume.lower(): Config.MINERALS_LOG_VALUE[mineral]["DTC"]
                for mineral, volume in Config.MINERALS_NAME_MAPPING.items()
            }
            mineral_dt["vsilt"] = Config.MINERALS_LOG_VALUE["QUARTZ"]["DTC"]
            dt_ma = sum(vol * mineral_dt[name] for name, vol in norm_kwargs.items())
            valid_sonic = (
                np.isfinite(dt_v)
                & (dt_v > 0)
                & np.isfinite(dt_ma)
                & (dt_ma > 0)
                & (req.sonic_fluid_dt > dt_ma)
            )
            phit_v = np.full(n_valid, np.nan)
            sonic_fn = (
                sonic_porosity_wyllie
                if req.method == "sonic_wyllie"
                else sonic_porosity_hunt_raymer
            )
            if np.any(valid_sonic):
                with np.errstate(invalid="ignore", divide="ignore"):
                    phit_v[valid_sonic] = sonic_fn(
                        dt_v[valid_sonic], dt_ma[valid_sonic], req.sonic_fluid_dt
                    )
            if not np.any(np.isfinite(phit_v)):
                raise ValueError(
                    "No valid sonic porosity results; check the sonic log, mineral transit times, and fluid transit time"
                )
        else:
            phit_v = phid_v

        vclay_mat = norm_kwargs.get(
            "vclay", np.zeros(n_valid, dtype=float)
        ) + norm_kwargs.get("vkaol", np.zeros(n_valid, dtype=float))
        vclay_bulk = np.clip(
            vclay_mat * np.clip(1.0 - np.clip(phit_v, 0.0, 1.0), 0.0, 1.0),
            0.0,
            1.0,
        )
        phit_sh_v = np.asarray(estimate_shale_porosity(nphi_v, phid_v), dtype=float)
        phie_v = np.clip(
            phit_v - (vclay_bulk * phit_sh_v),
            0.0,
            np.clip(phit_v, 0.0, 1.0),
        )

        phit_s = pd.Series(np.nan, index=df.index, dtype=float)
        phie_s = pd.Series(np.nan, index=df.index, dtype=float)
        phid_s = pd.Series(np.nan, index=df.index, dtype=float)
        phit_sh_s = pd.Series(np.nan, index=df.index, dtype=float)
        rhom_s = pd.Series(np.nan, index=df.index, dtype=float)

        phit_s.loc[valid_mask] = np.clip(phit_v, 0.0, 1.0)
        phie_s.loc[valid_mask] = np.clip(phie_v, 0.0, 1.0)
        phid_s.loc[valid_mask] = np.clip(np.asarray(phid_v, dtype=float), 0.0, 1.0)
        phit_sh_s.loc[valid_mask] = np.clip(phit_sh_v, 0.0, 1.0)
        rhom_s.loc[valid_mask] = rho_ma

        enable_coal = bool(req.enable_coal_flagging)
        baseline_coal = _resolve_baseline_coal_mask(
            df,
            enable_coal_flagging=enable_coal,
            coal_rhob_max=req.coal_rhob_max,
            coal_nphi_min=req.coal_nphi_min,
            coal_window_size=req.coal_window_size,
            coal_trend_factor=req.coal_trend_factor,
            coal_buffer_pts=req.coal_buffer_pts,
            coal_bridge_gap=req.coal_bridge_gap,
            coal_adaptive_shoulder=req.coal_adaptive_shoulder,
        )
        coal_mask = baseline_coal.copy()

        bh_mode = (req.badhole_treatment or "none").strip().lower()
        baseline_badhole = _resolve_baseline_badhole_mask(
            df, auto_detect_if_missing=(bh_mode != "none")
        )
        badhole_mask = baseline_badhole.copy()

        # Apply manual interactive overrides if provided
        if req.manual_overrides:
            depth_series = df["DEPTH"]
            for ov in req.manual_overrides:
                if not isinstance(ov, dict) or ov.get("enabled") is False:
                    continue
                top_d = ov.get("top")
                bot_d = ov.get("bottom")
                if top_d is None or bot_d is None:
                    continue
                try:
                    t_val = min(float(top_d), float(bot_d))
                    b_val = max(float(top_d), float(bot_d))
                except (ValueError, TypeError):
                    continue
                mask = (depth_series >= t_val) & (depth_series <= b_val)
                if not mask.any():
                    continue

                c_mode = (
                    str(ov.get("coalMode") or ov.get("coal_mode") or "").lower().strip()
                )
                bh_mode_ov = (
                    str(ov.get("badholeMode") or ov.get("badhole_mode") or "")
                    .lower()
                    .strip()
                )
                target = (
                    str(ov.get("target") or ov.get("flag_type") or "").upper().strip()
                )
                action = str(ov.get("action") or "").lower().strip()
                if target in ("COAL", "BOTH"):
                    c_mode = action or "flag"
                if target in ("BADHOLE", "BOTH"):
                    bh_mode_ov = action or "flag"

                if c_mode in ("flag", "force_coal", "coal", "1", "true"):
                    coal_mask.loc[mask] = True
                elif c_mode in ("clear", "clear_coal", "not_coal", "0", "false"):
                    coal_mask.loc[mask] = False

                if bh_mode_ov in ("flag", "force_badhole", "badhole", "1", "true"):
                    badhole_mask.loc[mask] = True
                elif bh_mode_ov in (
                    "clear",
                    "clear_badhole",
                    "good_hole",
                    "0",
                    "false",
                ):
                    badhole_mask.loc[mask] = False

        active_coal = valid_mask & coal_mask
        if active_coal.any():
            phit_s.loc[active_coal] = 0.0
            phie_s.loc[active_coal] = 0.0
            phid_s.loc[active_coal] = 0.0

        active_badhole = badhole_mask & (~coal_mask)

        if bh_mode != "none" and active_badhole.any():
            if bh_mode in ("vsh_gr", "gr"):
                vsh_bh_s = _compute_vsh_from_request(
                    df, req, use_enhanced=req.use_enhanced_logs
                )
                if vsh_bh_s.isna().all() and "VCLAY" in df.columns:
                    vcl_f = pd.to_numeric(df["VCLAY"], errors="coerce").fillna(0.0)
                    vsa_f = (
                        pd.to_numeric(df["VSAND"], errors="coerce").fillna(0.0)
                        if "VSAND" in df.columns
                        else (1.0 - vcl_f).clip(0.0, 1.0)
                    )
                    denom_f = (vcl_f + vsa_f).replace(0.0, np.nan)
                    vsh_bh_s = (vcl_f / denom_f).clip(0.0, 1.0)
                bh_gr = active_badhole & vsh_bh_s.notna()
                if bh_gr.any():
                    vsh_v = vsh_bh_s.loc[bh_gr].to_numpy(dtype=float)
                    phin_sh = (
                        float(req.dry_clay_point[0])
                        if (req.dry_clay_point and req.dry_clay_point[0] is not None)
                        else 0.33
                    )
                    rho_ma_sand = (
                        float(req.dry_sand_point[1])
                        if (req.dry_sand_point and req.dry_sand_point[1] is not None)
                        else 2.65
                    )
                    rho_fl = (
                        float(req.fluid_point[1])
                        if (req.fluid_point and len(req.fluid_point) > 1)
                        else 1.0
                    )
                    nphi_bh = (
                        nphi.loc[bh_gr]
                        .clip(0.0, 0.42)
                        .fillna(
                            pd.Series(
                                0.18 * (1.0 - vsh_v) + phin_sh * vsh_v,
                                index=df.index[bh_gr],
                            )
                        )
                        .to_numpy(dtype=float)
                    )
                    gr_bh = (
                        pd.to_numeric(df.loc[bh_gr, "GR"], errors="coerce")
                        .fillna(50.0)
                        .to_numpy(dtype=float)
                        if "GR" in df.columns
                        else np.full(len(vsh_v), 50.0)
                    )
                    # Endpoint-consistent den_correction parameters (honours the
                    # matrix-clay-fluid triangle instead of a fixed phid_sh).
                    try:
                        rho_ma_dc, phin_sh_dc, phid_sh_dc = (
                            den_correction_params_from_endpoints(
                                (
                                    float(req.dry_sand_point[0]),
                                    rho_ma_sand,
                                )
                                if (
                                    req.dry_sand_point
                                    and req.dry_sand_point[0] is not None
                                )
                                else (-0.02, rho_ma_sand),
                                (
                                    phin_sh,
                                    float(req.dry_clay_point[1]),
                                )
                                if (
                                    req.dry_clay_point
                                    and req.dry_clay_point[1] is not None
                                )
                                else (phin_sh, 2.7),
                                rho_water=rho_fl,
                            )
                        )
                    except ValueError:
                        rho_ma_dc, phin_sh_dc, phid_sh_dc = rho_ma_sand, phin_sh, 0.05
                    rhob_rec = np.asarray(
                        den_correction(
                            nphi_bh,
                            gr_bh,
                            vsh_gr=vsh_v,
                            phin_sh=phin_sh_dc,
                            phid_sh=phid_sh_dc,
                            rho_ma=rho_ma_dc,
                            rho_water=rho_fl,
                        ),
                        dtype=float,
                    )
                    rho_ma_bh = np.asarray(
                        rho_matrix(vsand=1.0 - vsh_v, vclay=vsh_v), dtype=float
                    )
                    rho_ma_bh = np.where(
                        (rho_ma_bh > 1.2) & np.isfinite(rho_ma_bh),
                        rho_ma_bh,
                        rho_ma_sand,
                    )
                    phid_bh = np.clip(
                        np.asarray(
                            density_porosity(rhob_rec, rho_ma_bh, rho_fl), dtype=float
                        ),
                        0.0,
                        0.45,
                    )
                    phit_sh_bh = np.clip(
                        np.asarray(
                            estimate_shale_porosity(nphi_bh, phid_bh), dtype=float
                        ),
                        0.0,
                        0.45,
                    )
                    phit_bh = phid_bh
                    if req.method.startswith("avg_"):
                        phit_bh = np.clip(
                            porosity_correction_averaging(
                                nphi_bh,
                                rhob_rec,
                                rho_ma_bh,
                                method=req.method[4:],
                                rho_fluid=rho_fl,
                            ),
                            0.0,
                            1.0,
                        )
                    elif req.method.startswith("sonic_"):
                        bh_dt = pd.to_numeric(
                            df.loc[bh_gr, dt_col], errors="coerce"
                        ).to_numpy(dtype=float)
                        bh_dt_ma = (1.0 - vsh_v) * Config.MINERALS_LOG_VALUE["QUARTZ"][
                            "DTC"
                        ] + vsh_v * Config.MINERALS_LOG_VALUE["SHALE"]["DTC"]
                        bh_valid = (
                            np.isfinite(bh_dt)
                            & (bh_dt > 0)
                            & (req.sonic_fluid_dt > bh_dt_ma)
                        )
                        phit_bh = np.full(len(vsh_v), np.nan)
                        if np.any(bh_valid):
                            with np.errstate(invalid="ignore", divide="ignore"):
                                phit_bh[bh_valid] = np.clip(
                                    sonic_fn(
                                        bh_dt[bh_valid],
                                        bh_dt_ma[bh_valid],
                                        req.sonic_fluid_dt,
                                    ),
                                    0.0,
                                    1.0,
                                )
                    vclay_bh_bulk = vsh_v * np.clip(1.0 - phit_bh, 0.0, 1.0)
                    phie_bh = np.clip(
                        phit_bh - vclay_bh_bulk * phit_sh_bh, 0.0, phit_bh
                    )
                    phit_s.loc[bh_gr] = phit_bh
                    phid_s.loc[bh_gr] = phid_bh
                    phit_sh_s.loc[bh_gr] = phit_sh_bh
                    phie_s.loc[bh_gr] = phie_bh
                    rhom_s.loc[bh_gr] = rho_ma_bh
            elif bh_mode == "interpolate":
                for s_ref in (phit_s, phie_s, phid_s, phit_sh_s):
                    s_ref.loc[active_badhole] = np.nan
                    interpolated = s_ref.interpolate(
                        method="linear", limit_direction="both"
                    ).clip(0.0, 1.0)
                    if req.method.startswith("sonic_"):
                        s_ref.loc[active_badhole] = interpolated.loc[active_badhole]
                    else:
                        s_ref[:] = interpolated
            elif bh_mode in ("ignore", "null", "nan"):
                phit_s.loc[active_badhole] = np.nan
                phie_s.loc[active_badhole] = np.nan
                phid_s.loc[active_badhole] = np.nan
                phit_sh_s.loc[active_badhole] = np.nan

        cpore_col = next((c for c in ("CPORE", "KPORE") if c in df.columns), None)
        cpore_s = (
            pd.to_numeric(df[cpore_col], errors="coerce")
            if cpore_col
            else pd.Series(np.nan, index=df.index, dtype=float)
        )

        out_df = pd.DataFrame(
            {
                "DEPTH": df["DEPTH"],
                "PHIT": phit_s,
                "PHIE": phie_s,
                "PHID": phid_s,
                "PHIT_SH": phit_sh_s,
                "RHOM": rhom_s,
                "CPORE": cpore_s,
            }
        )
        for _name, _arr in rho_fl_curves.items():
            _col = pd.Series(np.nan, index=df.index, dtype=float)
            _col.loc[valid_mask] = _arr
            out_df[_name] = _col

        # Core comparison metrics (exclude coal and badhole intervals).
        # Compare CPORE against PHIE by default (matches humidity-dried effective core porosity),
        # falling back to PHIT only when PHIE has no valid overlaps, while returning both breakdowns.
        def _compute_poro_core_metrics(
            pred_s: pd.Series, curve_name: str
        ) -> Dict[str, Any]:
            mask = (
                pred_s.notna()
                & cpore_s.notna()
                & (cpore_s > 0)
                & (~coal_mask)
                & (~active_badhole)
            )
            stats: Dict[str, Any] = {
                "curve": curve_name,
                "count": int(mask.sum()),
                "rmse": None,
                "mae": None,
                "bias": None,
                "r2": None,
            }
            if mask.any():
                y_pred = pred_s[mask].to_numpy(dtype=float)
                y_true = cpore_s[mask].to_numpy(dtype=float)
                y_true = np.where(y_true > 1.0, y_true / 100.0, y_true)
                diff = y_pred - y_true
                stats["rmse"] = round(float(np.sqrt(np.mean(diff**2))), 5)
                stats["mae"] = round(float(np.mean(np.abs(diff))), 5)
                stats["bias"] = round(float(np.mean(diff)), 5)
                if len(y_true) > 1:
                    ss_res = float(np.sum(diff**2))
                    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
                    if ss_tot > 1e-12:
                        stats["r2"] = round(float(1.0 - ss_res / ss_tot), 4)
            return stats

        phie_core_metrics = _compute_poro_core_metrics(phie_s, "PHIE")
        phit_core_metrics = _compute_poro_core_metrics(phit_s, "PHIT")
        primary_core_metrics = (
            phie_core_metrics
            if phie_core_metrics["count"] > 0 or phit_core_metrics["count"] == 0
            else phit_core_metrics
        )
        core_metrics: Dict[str, Any] = {
            **primary_core_metrics,
            "phie": phie_core_metrics,
            "phit": phit_core_metrics,
        }

        save_poro_cols = ["DEPTH", "PHIT", "PHIE", "PHID", "RHOM"]
        if rho_fl_curves:
            save_poro_cols = save_poro_cols + [
                "RHO_FL",
                "RHO_MF",
                "SXO_EST",
                "PHID_RAW_100",
                "RHO_FL_TIER",
            ]
        save_row_mask = valid_mask | active_badhole
        saved_rows = 0
        if req.save:
            save_df = out_df.loc[save_row_mask, save_poro_cols]
            saved_rows = _save_curves_to_well(
                project_id,
                well_name,
                save_df,
                clear_nulls=req.method.startswith("sonic_"),
            )
        else:
            _update_in_memory_well_cache(
                project_id, well_name, out_df.loc[save_row_mask, save_poro_cols]
            )

        _record_well_model_config(
            project_id,
            well_name,
            {
                "porosity_method_key": req.method.lower(),
                "sonic_fluid_dt": req.sonic_fluid_dt,
                "litho_model_key": lith_model if lith_model else None,
                "use_hc_corrected": req.use_hc_corrected,
                "gr_clean": req.gr_clean,
                "gr_clay": req.gr_clay,
                "dry_sand_point": (
                    list(req.dry_sand_point) if req.dry_sand_point else None
                ),
                "dry_silt_point": (
                    list(req.dry_silt_point)
                    if getattr(req, "dry_silt_point", None)
                    else None
                ),
                "dry_clay_point": (
                    list(req.dry_clay_point) if req.dry_clay_point else None
                ),
                "fluid_point": list(req.fluid_point) if req.fluid_point else None,
                "silt_line_angle": getattr(req, "silt_line_angle", None),
                "badhole_treatment": bh_mode,
                "fluid_density_mode": fd_cfg.mode if fd_cfg else "static",
                "fluid_density_mud_type": fd_cfg.mud_type if fd_cfg else None,
            },
            persist_db=bool(req.save),
        )
        return {
            "well_name": well_name,
            "method": req.method,
            "badhole_treatment": bh_mode,
            "badhole_count": int(active_badhole.sum()),
            "saved": req.save,
            "saved_rows": saved_rows,
            "core_metrics": core_metrics,
            "grain_density_correlation": gdc_provenance,
            "fluid_density_mode": fd_cfg.mode if fd_cfg else "static",
            "rho_fl_pre_hc_rerouted": rho_fl_pre_hc_rerouted,
            "stats": {
                "PHIT": _curve_summary_stats(phit_s),
                "PHIE": _curve_summary_stats(phie_s),
                "PHID": _curve_summary_stats(phid_s),
                **{name: _curve_summary_stats(out_df[name]) for name in rho_fl_curves},
            },
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Porosity calculation failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/porosity_comparison",
    summary="Compare porosity methods without modifying well data",
)
def workspace_porosity_comparison(
    project_id: int, well_name: str, req: WorkspacePorosityRequest
) -> Dict[str, Any]:
    if req.lithology_model == "vsh_bulk":
        raise HTTPException(
            status_code=400,
            detail="Porosity comparison is not available for bulk shale",
        )
    if req.save:
        raise HTTPException(
            status_code=400, detail="Porosity comparison cannot save curves"
        )
    try:
        baseline = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        if baseline["DEPTH"].duplicated().any():
            raise ValueError("Duplicate depths prevent reliable porosity comparison")
        methods = (
            "den",
            "neu_den",
            "sonic_wyllie",
            "sonic_hunt_raymer",
            "avg_weighted",
            "avg_arithmetic",
            "avg_gaymard",
        )
        curves: Dict[str, Any] = {}
        errors: Dict[str, str] = {}
        rhom: Optional[List[Any]] = None
        # Continuous rho_fl engine diagnostics are QC outputs, not well-log curves.
        # They are surfaced only in the porosity comparison plot.
        rho_fl_diagnostics: Dict[str, Any] = {}
        active_method = req.method.lower()
        for method in methods:
            isolated = _IsolatedEvaluation(project_id, well_name, baseline.copy())
            token = _isolated_evaluation.set(isolated)
            try:
                result = workspace_porosity(
                    project_id,
                    well_name,
                    req.model_copy(update={"method": method, "save": False}),
                )
                curves[method] = result["data"]["PHIT"]
                if rhom is None:
                    rhom = result["data"].get("RHOM")
                if not rho_fl_diagnostics or method == active_method:
                    for name in (
                        "RHO_FL",
                        "RHO_MF",
                        "SXO_EST",
                        "PHID",
                        "PHID_RAW_100",
                        "RHO_FL_TIER",
                    ):
                        if name in result["data"]:
                            rho_fl_diagnostics[name] = result["data"][name]
            except HTTPException as exc:
                if exc.status_code != 400:
                    raise
                errors[method] = str(exc.detail)
            finally:
                _isolated_evaluation.reset(token)
        return {
            "depth": _sanitize_for_json(baseline["DEPTH"].tolist()),
            "curves": curves,
            "errors": errors,
            "rhom": rhom,
            "rho_fluid": float(req.fluid_point[1]),
            "rho_fl_diagnostics": _sanitize_for_json(rho_fl_diagnostics),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _merge_request_fallback_curves(
    df: pd.DataFrame,
    depths: Optional[List[float]] = None,
    curve_arrays: Optional[Dict[str, Optional[List[Optional[float]]]]] = None,
) -> pd.DataFrame:
    """Populate missing or all-NaN columns in df using optional client-sent curve arrays or on-the-fly SSC/porosity fallback."""
    out = df.copy()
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
                    if k not in out.columns or out[k].isna().all():
                        out[k] = merged_client[k].reindex(out.index)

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


@router.post(
    "/wells/{well_name}/permeability",
    summary="Compute depth-aligned permeability (Choo, Timur, Tixier, Coates, Kozeny-Carman) on server",
)
def workspace_permeability(
    project_id: int, well_name: str, req: WorkspacePermeabilityRequest
) -> Dict[str, Any]:
    """Compute PERM aligned on DEPTH and compare against core CPERM."""
    try:
        if (req.lithology_model or "").lower() == "vsh_bulk" and req.use_thomas_stieber:
            raise ValueError(
                "Thomas-Stieber permeability is not supported with the bulk-shale model"
            )
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _merge_request_fallback_curves(
            df,
            depths=req.depths,
            curve_arrays={
                "PHIT": req.phit,
                "VCLAY": req.vclay,
                "VSHALE": req.vshale,
                "VSILT": req.vsilt,
                "PHIT_SAND": req.phit_sand,
                "VSH_LAM": req.vsh_lam,
                "VSH_DIS": req.vsh_dis,
                "VSH_STR": req.vsh_str,
            },
        )
        if "PHIT" not in df.columns:
            raise ValueError(
                "PHIT curve not found in well data. Compute and save porosity first."
            )

        phit = pd.to_numeric(df["PHIT"], errors="coerce")
        use_ts = (
            bool(req.use_thomas_stieber)
            and "PHIT_SAND" in df.columns
            and pd.to_numeric(df["PHIT_SAND"], errors="coerce").notna().any()
        )
        phit_eval = (
            pd.to_numeric(df["PHIT_SAND"], errors="coerce").fillna(phit)
            if use_ts
            else phit
        )
        vsh_lam_s = (
            pd.to_numeric(df["VSH_LAM"], errors="coerce").fillna(0.0).clip(0.0, 0.99)
            if (use_ts and "VSH_LAM" in df.columns)
            else pd.Series(0.0, index=df.index, dtype=float)
        )
        method = req.method.lower()
        perm_s = pd.Series(np.nan, index=df.index, dtype=float)

        if method == "choo":
            if "VCLAY" not in df.columns and "VSHALE" in df.columns:
                df["VCLAY"] = df["VSHALE"]
            if "VSILT" not in df.columns and "VCLAY" in df.columns:
                df["VSILT"] = 0.0
            if "VCLAY" not in df.columns or "VSILT" not in df.columns:
                raise ValueError(
                    "VCLAY and VSILT curves are required for Choo permeability. Compute and save lithology first."
                )
            vclay = pd.to_numeric(df["VCLAY"], errors="coerce")
            vclay_eval = (
                pd.to_numeric(df["VSH_DIS"], errors="coerce").fillna(vclay)
                if (use_ts and "VSH_DIS" in df.columns)
                else vclay
            )
            vsilt = pd.to_numeric(df["VSILT"], errors="coerce")
            valid_mask = (
                phit_eval.notna() & vclay_eval.notna() & vsilt.notna() & (phit_eval > 0)
            )
            if not valid_mask.any():
                raise ValueError(
                    "No valid PHIT, VCLAY, and VSILT rows found in selected interval"
                )
            perm_v = choo_permeability(
                vclay_eval[valid_mask].to_numpy(dtype=float),
                vsilt[valid_mask].to_numpy(dtype=float),
                phit_eval[valid_mask].to_numpy(dtype=float),
                m=req.m,
                A=req.A,
                B=req.B,
                C=req.C,
            )
            perm_s.loc[valid_mask] = np.asarray(perm_v, dtype=float).ravel()

        elif method in ("timur", "tixier", "coates"):
            valid_mask = phit_eval.notna() & (phit_eval > 0)
            if not valid_mask.any():
                raise ValueError("No valid PHIT rows found in selected interval")
            phit_v = phit_eval[valid_mask].to_numpy(dtype=float)
            swirr_v = np.full_like(phit_v, float(req.swirr))
            if method == "timur":
                perm_v = timur_permeability(phit_v, swirr_v)
            elif method == "tixier":
                perm_v = tixier_permeability(phit_v, swirr_v)
            else:
                perm_v = coates_permeability(phit_v, swirr_v)
            perm_s.loc[valid_mask] = np.asarray(perm_v, dtype=float).ravel()

        elif method == "kozeny_carman":
            valid_mask = phit_eval.notna() & (phit_eval > 0)
            if not valid_mask.any():
                raise ValueError("No valid PHIT rows found in selected interval")
            phit_v = phit_eval[valid_mask].to_numpy(dtype=float)
            perm_v = kozeny_carman_permeability(phit_v, S=req.s)
            perm_s.loc[valid_mask] = np.asarray(perm_v, dtype=float).ravel()
        else:
            raise ValueError(f"Unsupported permeability method: {req.method}")

        if use_ts:
            # Horizontal thin-bed permeability: kh = (1 - Vsh_lam) * k_sand
            perm_s = perm_s * (1.0 - vsh_lam_s)

        coal_or_zero_phi = phit.notna() & (phit <= 0.0)
        if "COAL_FLAG" in df.columns:
            coal_or_zero_phi = coal_or_zero_phi | (
                pd.to_numeric(df["COAL_FLAG"], errors="coerce").fillna(0.0) >= 0.5
            )
        if "VCOAL" in df.columns:
            coal_or_zero_phi = coal_or_zero_phi | (
                pd.to_numeric(df["VCOAL"], errors="coerce").fillna(0.0) >= 0.5
            )
        if coal_or_zero_phi.any():
            perm_s.loc[coal_or_zero_phi] = 0.001

        cperm_col = next((c for c in ("CPERM", "KPERM") if c in df.columns), None)
        cperm_s = (
            pd.to_numeric(df[cperm_col], errors="coerce")
            if cperm_col
            else pd.Series(np.nan, index=df.index, dtype=float)
        )

        out_df = pd.DataFrame(
            {
                "DEPTH": df["DEPTH"],
                "PHIT": phit,
                "PERM": perm_s,
                "CPERM": cperm_s,
            }
        )

        core_mask = (perm_s > 0) & (cperm_s > 0)
        core_metrics: Dict[str, Optional[float]] = {
            "count": int(core_mask.sum()),
            "log10_rmse": None,
            "rmse": None,
            "mae": None,
            "r2": None,
        }
        if core_mask.any():
            y_pred_log = np.log10(perm_s[core_mask].to_numpy(dtype=float))
            y_true_log = np.log10(cperm_s[core_mask].to_numpy(dtype=float))
            log_diff = y_pred_log - y_true_log
            rmse_val = round(float(np.sqrt(np.mean(log_diff**2))), 4)
            mae_val = round(float(np.mean(np.abs(log_diff))), 4)
            core_metrics["log10_rmse"] = rmse_val
            core_metrics["rmse"] = rmse_val
            core_metrics["mae"] = mae_val
            if len(y_true_log) > 1:
                ss_res = float(np.sum(log_diff**2))
                ss_tot = float(np.sum((y_true_log - np.mean(y_true_log)) ** 2))
                if ss_tot > 1e-12:
                    core_metrics["r2"] = round(float(1.0 - ss_res / ss_tot), 4)

        save_cols = ["DEPTH", "PERM"]
        if req.phit is not None:
            save_cols.append("PHIT")
        if req.vclay is not None and "VCLAY" in df.columns:
            out_df["VCLAY"] = pd.to_numeric(df["VCLAY"], errors="coerce")
            save_cols.append("VCLAY")
        if req.vsilt is not None and "VSILT" in df.columns:
            out_df["VSILT"] = pd.to_numeric(df["VSILT"], errors="coerce")
            save_cols.append("VSILT")

        saved_rows = 0
        if req.save:
            save_df = out_df.loc[perm_s.notna(), save_cols]
            saved_rows = _save_curves_to_well(project_id, well_name, save_df)
        else:
            _update_in_memory_well_cache(
                project_id, well_name, out_df.loc[perm_s.notna(), save_cols]
            )

        return {
            "well_name": well_name,
            "method": method,
            "saved": req.save,
            "saved_rows": saved_rows,
            "core_metrics": core_metrics,
            "stats": {"PERM": _curve_summary_stats(perm_s)},
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Permeability calculation failed: {e}"
        ) from e


def _comparison_vshale(
    df: pd.DataFrame, lithology_model: Optional[str]
) -> List[Optional[float]]:
    """Depth-aligned VSHALE for comparison tracks, matching the saturation plot convention."""
    n = len(df)
    saved = (
        pd.to_numeric(df["VSHALE"], errors="coerce").to_numpy(dtype=float)
        if "VSHALE" in df.columns
        else np.full(n, np.nan)
    )
    vclay = (
        pd.to_numeric(df["VCLAY"], errors="coerce").to_numpy(dtype=float)
        if "VCLAY" in df.columns
        else np.full(n, np.nan)
    )
    vsilt = (
        pd.to_numeric(df["VSILT"], errors="coerce").to_numpy(dtype=float)
        if "VSILT" in df.columns
        else np.full(n, np.nan)
    )
    is_ssc = (lithology_model or "").lower() == "ssc"
    derived = np.where(
        is_ssc & np.isfinite(vclay) & np.isfinite(vsilt),
        vclay + vsilt,
        vclay,
    )
    saved_valid = np.isfinite(saved) & (saved >= 0.0) & (saved <= 1.0)
    values = np.where(saved_valid, saved, derived)
    values = np.where(np.isfinite(values), np.clip(values, 0.0, 1.0), np.nan)
    return _sanitize_for_json(values.tolist())


@router.post(
    "/wells/{well_name}/permeability_comparison",
    summary="Compare permeability methods without modifying well data",
)
def workspace_permeability_comparison(
    project_id: int, well_name: str, req: WorkspacePermeabilityRequest
) -> Dict[str, Any]:
    if req.save:
        raise HTTPException(
            status_code=400, detail="Permeability comparison cannot save curves"
        )
    try:
        baseline = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        if baseline["DEPTH"].duplicated().any():
            raise ValueError(
                "Duplicate depths prevent reliable permeability comparison"
            )
        curves: Dict[str, Any] = {}
        errors: Dict[str, str] = {}
        for method in ("choo", "kozeny_carman", "timur", "tixier", "coates"):
            isolated = _IsolatedEvaluation(project_id, well_name, baseline.copy())
            token = _isolated_evaluation.set(isolated)
            try:
                result = workspace_permeability(
                    project_id,
                    well_name,
                    req.model_copy(update={"method": method, "save": False}),
                )
                curves[method] = result["data"]["PERM"]
            except HTTPException as exc:
                if exc.status_code != 400:
                    raise
                errors[method] = str(exc.detail)
            finally:
                _isolated_evaluation.reset(token)
        return {
            "depth": _sanitize_for_json(baseline["DEPTH"].tolist()),
            "curves": curves,
            "errors": errors,
            "vshale": _comparison_vshale(baseline, req.lithology_model),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/wells/{well_name}/saturation",
    summary="Compute depth-aligned Archie and shaly-sand water saturation models on server",
)
def workspace_saturation(
    project_id: int, well_name: str, req: WorkspaceSaturationRequest
) -> Dict[str, Any]:
    """Compute Archie and alternative water saturation curves in one depth-aligned pass."""
    try:
        if (req.lithology_model or "").lower() == "vsh_bulk" and req.use_thomas_stieber:
            raise ValueError(
                "Thomas-Stieber saturation is not supported with the bulk-shale model"
            )
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _apply_qc_weighted_inputs(df, req)
        df = _merge_request_fallback_curves(
            df,
            depths=req.depths,
            curve_arrays={
                "RT": req.rt,
                "PHIT": req.phit,
                "VCLAY": req.vclay,
                "VSHALE": req.vshale,
                "PHIT_SAND": req.phit_sand,
                "VSH_LAM": req.vsh_lam,
                "VSH_DIS": req.vsh_dis,
                "VSH_STR": req.vsh_str,
                "RSAND_TS": req.rsand_ts,
            },
        )

        # Resolve RT and PHIT
        rt_candidates = Config.CANONICAL_CURVE_ALIASES.get(
            "RT", ("RT", "RD", "RDEP", "RDEEP", "LLD", "RILD", "RESD", "ILD")
        )
        rt_col = next(
            (
                c
                for c in rt_candidates
                if c in df.columns
                and pd.to_numeric(df[c], errors="coerce").notna().any()
            ),
            None,
        )
        if not rt_col:
            raise ValueError(
                f"Resistivity curve (RT) not found in well data. Available: {list(df.columns)}"
            )
        if (
            "PHIT" not in df.columns
            or not pd.to_numeric(df["PHIT"], errors="coerce").notna().any()
        ):
            raise ValueError(
                "PHIT curve not found in well data. Compute and save porosity first."
            )

        depth = pd.to_numeric(df["DEPTH"], errors="coerce")
        tvdss_col = next(
            (c for c in ("TVDSS", "TVD", "DEPTH") if c in df.columns), "DEPTH"
        )
        tvdss = pd.to_numeric(df[tvdss_col], errors="coerce").fillna(depth)
        rt_raw = pd.to_numeric(df[rt_col], errors="coerce")
        phit_bulk = pd.to_numeric(df["PHIT"], errors="coerce")
        vclay_bulk = (
            pd.to_numeric(df["VCLAY"], errors="coerce")
            if "VCLAY" in df.columns
            else pd.Series(0.0, index=df.index, dtype=float)
        )

        use_ts = (
            bool(req.use_thomas_stieber)
            and "PHIT_SAND" in df.columns
            and pd.to_numeric(df["PHIT_SAND"], errors="coerce").notna().any()
        )
        phit = (
            pd.to_numeric(df["PHIT_SAND"], errors="coerce").fillna(phit_bulk)
            if use_ts
            else phit_bulk
        )
        vclay = (
            pd.to_numeric(df["VSH_DIS"], errors="coerce").fillna(vclay_bulk)
            if (use_ts and "VSH_DIS" in df.columns)
            else vclay_bulk
        )
        if (req.lithology_model or "").lower() == "vsh_bulk" and not use_ts:
            if "VSHALE" not in df:
                raise ValueError("Bulk VSHALE is required for bulk-shale saturation")
            shale_volume = pd.to_numeric(df["VSHALE"], errors="coerce")
        else:
            shale_volume = vclay
        vsh_lam_s = (
            pd.to_numeric(df["VSH_LAM"], errors="coerce").fillna(0.0).clip(0.0, 0.99)
            if (use_ts and "VSH_LAM" in df.columns)
            else pd.Series(0.0, index=df.index, dtype=float)
        )
        rt = (
            pd.to_numeric(df["RSAND_TS"], errors="coerce").fillna(rt_raw)
            if (use_ts and "RSAND_TS" in df.columns)
            else rt_raw
        )
        use_enh = (
            req.use_enhanced_logs
            and "NPHI_ENH" in df.columns
            and df["NPHI_ENH"].notna().any()
            and "RHOB_ENH" in df.columns
            and df["RHOB_ENH"].notna().any()
        )
        nphi_col = "NPHI_ENH" if use_enh else "NPHI"
        rhob_col = "RHOB_ENH" if use_enh else "RHOB"
        nphi = (
            pd.to_numeric(df[nphi_col], errors="coerce")
            if nphi_col in df.columns
            else pd.Series(np.nan, index=df.index, dtype=float)
        )
        rhob = (
            pd.to_numeric(df[rhob_col], errors="coerce")
            if rhob_col in df.columns
            else pd.Series(np.nan, index=df.index, dtype=float)
        )

        # 1. Temperature gradient & Rw (aligned on every depth row)
        tvd_arr = tvdss.to_numpy(dtype=float)
        if req.meas_system.lower() == "imperial":
            # Convert TVD (m) to kft, compute T in °F, then convert to °C for Crain/Juhasz formulas
            tvd_kft = tvd_arr * 3.28084 / 1000.0
            temp_f = float(req.surface_temp) + float(req.temp_gradient) * tvd_kft
            temp_grad_arr = np.clip((temp_f - 32.0) * 5.0 / 9.0, 5.0, 250.0)
        else:
            temp_grad_arr = np.clip(
                float(req.surface_temp) + float(req.temp_gradient) * (tvd_arr / 1000.0),
                5.0,
                250.0,
            )
        if (
            req.use_env_corrected
            and "ENV_TEMP_C" in df.columns
            and pd.to_numeric(df["ENV_TEMP_C"], errors="coerce").notna().any()
        ):
            env_t_arr = pd.to_numeric(df["ENV_TEMP_C"], errors="coerce").to_numpy(
                dtype=float
            )
            temp_grad_arr = np.where(
                np.isfinite(env_t_arr),
                np.clip(env_t_arr, 2.0, 250.0),
                temp_grad_arr,
            )

        salinity_ppm = max(float(req.water_salinity), 100.0)
        rw_salinity_arr = np.asarray(
            estimate_rw_temperature_salinity(temp_grad_arr, salinity_ppm),
            dtype=float,
        ).ravel()

        use_pickett_rw = (
            req.rw_mode.lower() == "pickett"
            and req.rw is not None
            and float(req.rw) > 0
        )
        if use_pickett_rw:
            rw_arr = np.full(len(df), float(req.rw), dtype=float)
        else:
            rw_arr = rw_salinity_arr

        b_arr = np.asarray(
            estimate_b_waxman_smits(temp_grad_arr, rw_arr), dtype=float
        ).ravel()

        temp_grad_s = pd.Series(temp_grad_arr, index=df.index, dtype=float)
        rw_s = pd.Series(rw_arr, index=df.index, dtype=float)
        b_s = pd.Series(b_arr, index=df.index, dtype=float)

        # 2. Shale porosity & Qv / Qvn (strictly depth-aligned)
        if "PHIT_SH" in df.columns and df["PHIT_SH"].notna().any():
            phit_sh_s = pd.to_numeric(df["PHIT_SH"], errors="coerce")
        else:
            phit_sh_s = pd.Series(0.15, index=df.index, dtype=float)
            nd_mask = nphi.notna() & rhob.notna()
            if nd_mask.any():
                phid_approx = (2.65 - rhob[nd_mask]) / (2.65 - 1.0)
                phit_sh_s.loc[nd_mask] = np.asarray(
                    estimate_shale_porosity(
                        nphi[nd_mask].to_numpy(dtype=float),
                        phid_approx.to_numpy(dtype=float),
                    ),
                    dtype=float,
                ).ravel()

        qvn_s = pd.Series(np.nan, index=df.index, dtype=float)
        if req.qv_method.lower() == "qvn":
            qvn_mask = (
                vclay.notna()
                & phit.notna()
                & phit_sh_s.notna()
                & (phit > 0)
                & (phit_sh_s > 0)
            )
            if qvn_mask.any():
                qvn_s.loc[qvn_mask] = np.asarray(
                    estimate_qvn(
                        vclay[qvn_mask].to_numpy(dtype=float),
                        phit[qvn_mask].to_numpy(dtype=float),
                        phit_sh_s[qvn_mask].to_numpy(dtype=float),
                    ),
                    dtype=float,
                ).ravel()
        elif req.qv_method.lower() in {"cec", "crossplot"}:
            # Crossplot mode supplies its calibrated effective CEC through cec_clay.
            qv_mask = vclay.notna() & phit.notna() & (phit > 0)
            if qv_mask.any():
                qvn_s.loc[qv_mask] = np.asarray(
                    estimate_qv(
                        vclay[qv_mask].to_numpy(dtype=float),
                        phit[qv_mask].to_numpy(dtype=float),
                        rho_clay=float(req.rho_dry_clay),
                        cec_clay=float(req.cec_clay),
                    ),
                    dtype=float,
                ).ravel()
        else:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported Qv estimation method: {req.qv_method}",
            )

        # Determine continuous m if requested (water-leg calibrated, Borai, or Shell/Lucia)
        m_calc_s = pd.Series(float(req.m), index=df.index, dtype=float)
        if req.apply_continuous_m and phit.notna().any():
            phi_raw = phit.to_numpy(dtype=float)
            m_calc_arr = compute_continuous_m(
                phi_raw,
                method=req.continuous_m_model,
                slope=req.water_leg_slope,
                intercept=req.water_leg_intercept,
                default_m=float(req.m),
            )
            m_calc_s = pd.Series(m_calc_arr, index=df.index, dtype=float)

        # 3. Archie SWT (strictly depth-aligned)
        swt_archie_s = pd.Series(np.nan, index=df.index, dtype=float)
        archie_mask = (
            rt.notna()
            & (rt > 0)
            & rw_s.notna()
            & (rw_s > 0)
            & phit.notna()
            & (phit > 0)
        )
        if archie_mask.any():
            m_archie_arg = (
                m_calc_s[archie_mask].to_numpy(dtype=float)
                if req.apply_continuous_m
                else req.m
            )
            swt_a = archie_saturation(
                rt[archie_mask].to_numpy(dtype=float),
                rw_s[archie_mask].to_numpy(dtype=float),
                phit[archie_mask].to_numpy(dtype=float),
                req.a,
                m_archie_arg,
                req.n,
            )
            swt_archie_s.loc[archie_mask] = np.clip(
                np.asarray(swt_a, dtype=float).ravel(), 0.0, 1.0
            )

        # 4. Waxman-Smits SWT (strictly depth-aligned)
        m_star_s = pd.Series(np.nan, index=df.index, dtype=float)
        ws_mask = archie_mask & qvn_s.notna() & b_s.notna() & vclay.notna()
        swt_ws_s = pd.Series(np.nan, index=df.index, dtype=float)
        if ws_mask.any():
            vcl_over_phi = vclay[ws_mask].to_numpy(dtype=float) / phit[
                ws_mask
            ].to_numpy(dtype=float)
            base_m = (
                float(req.b_intercept) if req.b_intercept is not None else float(req.m)
            )
            m_star_arr = float(req.m_slope) * vcl_over_phi + base_m
            m_star_s.loc[ws_mask] = m_star_arr
            a_factor = max(float(req.a), 1e-4)
            swt_w = waxman_smits_saturation(
                rt[ws_mask].to_numpy(dtype=float) / a_factor,
                rw_s[ws_mask].to_numpy(dtype=float),
                phit[ws_mask].to_numpy(dtype=float),
                qvn_s[ws_mask].to_numpy(dtype=float),
                b_s[ws_mask].to_numpy(dtype=float),
                m=m_star_arr,
                n=float(req.n),
            )
            swt_ws_s.loc[ws_mask] = np.clip(
                np.asarray(swt_w, dtype=float).ravel(), 0.0, 1.0
            )

        shale_mask = archie_mask & shale_volume.notna()
        swt_simandoux_s = pd.Series(np.nan, index=df.index, dtype=float)
        if shale_mask.any():
            m_sim_arg = (
                m_calc_s[shale_mask].to_numpy(dtype=float)
                if req.apply_continuous_m
                else float(req.m)
            )
            swt_simandoux = simandoux_saturation(
                rt[shale_mask].to_numpy(dtype=float),
                rw_s[shale_mask].to_numpy(dtype=float),
                phit[shale_mask].to_numpy(dtype=float),
                shale_volume[shale_mask].clip(0.0, 1.0).to_numpy(dtype=float),
                float(req.rsh),
                float(req.a),
                m_sim_arg,
            )
            swt_simandoux_s.loc[shale_mask] = np.clip(
                np.asarray(swt_simandoux, dtype=float).ravel(), 0.0, 1.0
            )

        indonesian_mask = (
            rt.notna()
            & (rt > 0)
            & rw_s.notna()
            & (rw_s > 0)
            & phit.notna()
            & (phit > 0)
            & shale_volume.notna()
        )
        swt_indonesian_s = pd.Series(np.nan, index=df.index, dtype=float)
        if indonesian_mask.any():
            m_ind_arg = (
                m_calc_s[indonesian_mask].to_numpy(dtype=float)
                if req.apply_continuous_m
                else float(req.m)
            )
            swt_indonesian = indonesian_saturation(
                rt[indonesian_mask].to_numpy(dtype=float),
                rw_s[indonesian_mask].to_numpy(dtype=float),
                phit[indonesian_mask].to_numpy(dtype=float),
                shale_volume[indonesian_mask].clip(0.0, 1.0).to_numpy(dtype=float),
                np.full(int(indonesian_mask.sum()), float(req.rsh), dtype=float),
                float(req.a),
                m_ind_arg,
                float(req.n),
            )
            swt_indonesian_s.loc[indonesian_mask] = np.clip(
                np.asarray(swt_indonesian, dtype=float).ravel(), 0.0, 1.0
            )

        dual_water_mask = archie_mask & phit.notna()
        swt_dual_water_s = pd.Series(np.nan, index=df.index, dtype=float)
        if dual_water_mask.any():
            m_dw_arg = (
                m_calc_s[dual_water_mask].to_numpy(dtype=float)
                if req.apply_continuous_m
                else float(req.m)
            )
            swt_dual_water = dual_water_saturation(
                rt[dual_water_mask].to_numpy(dtype=float),
                rw_s[dual_water_mask].to_numpy(dtype=float),
                phit[dual_water_mask].to_numpy(dtype=float),
                float(req.a),
                m_dw_arg,
                float(req.n),
                float(req.swb),
                float(req.rwb),
            )
            swt_dual_water_s.loc[dual_water_mask] = np.clip(
                np.asarray(swt_dual_water, dtype=float).ravel(), 0.0, 1.0
            )

        coal_or_zero_phi = rt.notna() & phit.notna() & (phit <= 0.0)
        if "COAL_FLAG" in df.columns:
            coal_or_zero_phi = coal_or_zero_phi | (
                pd.to_numeric(df["COAL_FLAG"], errors="coerce").fillna(0.0) >= 0.5
            )
        if "VCOAL" in df.columns:
            coal_or_zero_phi = coal_or_zero_phi | (
                pd.to_numeric(df["VCOAL"], errors="coerce").fillna(0.0) >= 0.5
            )
        if coal_or_zero_phi.any():
            swt_archie_s.loc[coal_or_zero_phi] = 1.0
            swt_ws_s.loc[coal_or_zero_phi] = 1.0
            swt_simandoux_s.loc[coal_or_zero_phi] = 1.0
            swt_indonesian_s.loc[coal_or_zero_phi] = 1.0
            swt_dual_water_s.loc[coal_or_zero_phi] = 1.0

        if use_ts:
            # Map sand-lamina water saturation Sw_sand back to bulk SWT so bulk HCPV = PHIT_bulk * (1 - SWT)
            # equals thin-bed sand HCPV = (1 - VSH_LAM) * PHIT_SAND * (1 - Sw_sand)
            sand_frac = (1.0 - vsh_lam_s).clip(0.0, 1.0)
            denom_phi = phit_bulk.clip(lower=1e-4)
            for sw_series in (
                swt_archie_s,
                swt_ws_s,
                swt_simandoux_s,
                swt_indonesian_s,
                swt_dual_water_s,
            ):
                valid_sw = sw_series.notna() & phit_bulk.notna() & (phit_bulk > 1e-4)
                if valid_sw.any():
                    hcpv_lam = (
                        sand_frac.loc[valid_sw]
                        * phit.loc[valid_sw]
                        * (1.0 - sw_series.loc[valid_sw])
                    )
                    swt_bulk_mapped = (1.0 - (hcpv_lam / denom_phi.loc[valid_sw])).clip(
                        0.0, 1.0
                    )
                    sw_series.loc[valid_sw] = np.maximum(
                        sw_series.loc[valid_sw], swt_bulk_mapped
                    )

        saturation_curves = {
            "archie": swt_archie_s,
            "waxman_smits": swt_ws_s,
            "simandoux": swt_simandoux_s,
            "indonesian": swt_indonesian_s,
            "dual_water": swt_dual_water_s,
        }
        primary_swt = saturation_curves[req.method.lower()]
        bvw_s = phit_bulk * primary_swt

        # Crossplot helper columns (CWA vs VCLAY/PHIT)
        vcl_phi_s = pd.Series(np.nan, index=df.index, dtype=float)
        cwa_s = pd.Series(np.nan, index=df.index, dtype=float)
        if ws_mask.any():
            vcl_phi_s.loc[ws_mask] = vclay[ws_mask].to_numpy(dtype=float) / phit[
                ws_mask
            ].to_numpy(dtype=float)
            cwa_s.loc[ws_mask] = (1.0 / rt[ws_mask].to_numpy(dtype=float)) / (
                phit[ws_mask].to_numpy(dtype=float)
                ** m_star_s[ws_mask].to_numpy(dtype=float)
            )

        # 5. Fluid Typing & Hydrocarbon Identification (without FPT)
        fluid_in_df = pd.DataFrame(
            {
                "DEPTH": depth,
                "SWT": primary_swt,
                "PHIT": phit_bulk,
                "VSHALE": shale_volume,
                "NPHI": nphi,
                "RHOB": rhob,
            },
            index=df.index,
        )
        if "WELL_NAME" in df.columns:
            fluid_in_df["WELL_NAME"] = df["WELL_NAME"]
        else:
            fluid_in_df["WELL_NAME"] = well_name
        if "TVDSS" in df.columns:
            fluid_in_df["TVDSS"] = df["TVDSS"]

        for col_name, cands in [
            ("DTC", ["DTC", "DT", "DTCO", "AC"]),
            ("DTS", ["DTS", "DTSM", "DT4S", "DTSH"]),
        ]:
            cand = next((c for c in cands if c in df.columns), None)
            if cand:
                fluid_in_df[col_name] = pd.to_numeric(df[cand], errors="coerce")

        for c_gas in ["C1", "C2", "C3", "IC4", "NC4", "IC5", "NC5"]:
            cand = next((c for c in (c_gas, c_gas.lower()) if c in df.columns), None)
            if cand:
                fluid_in_df[c_gas] = pd.to_numeric(df[cand], errors="coerce")

        from quick_pp.fluid_type import classify_fluid_types
        from quick_pp.saturation import extract_fluid_contacts_and_limits

        classified = classify_fluid_types(
            df=fluid_in_df,
            method=req.fluid_typing_method or "neutron_density",
            sw_cutoff=float(req.sw_pay_cutoff),
            phit_cutoff=float(req.phit_cutoff),
            vsh_cutoff=float(req.vsh_cutoff),
            crossover_cutoff=float(req.gas_crossover_cutoff),
            rho_hc_cutoff=float(req.rho_hc_cutoff),
            vp_vs_cutoff=float(req.vp_vs_cutoff),
            allow_unconfirmed=bool(req.allow_unconfirmed),
            enforce_segregation=bool(req.enforce_fluid_segregation),
        )

        gas_flag_s = classified["GAS_FLAG"].copy()
        oil_flag_s = classified["OIL_FLAG"].copy()
        unc_flag_s = classified.get(
            "UNC_FLAG", pd.Series(0, index=classified.index)
        ).copy()
        hc_flag_s = classified["HC_FLAG"].copy()
        voil_s = classified["VOIL"].copy()
        vgas_s = classified["VGAS"].copy()
        vunc_s = classified.get("VUNC", pd.Series(0.0, index=classified.index)).copy()
        bvhc_s = classified["BVHC"].copy()
        rho_hc_s = classified["RHO_HC"].copy()
        fluid_type_s = classified["FLUID_TYPE"].copy()

        # Apply manual interactive overrides if provided
        if req.manual_overrides:
            depth_series = df["DEPTH"]
            for ov in req.manual_overrides:
                if not isinstance(ov, dict):
                    continue
                top_d = ov.get("top")
                bot_d = ov.get("bottom")
                if top_d is None or bot_d is None:
                    continue
                try:
                    t_val = min(float(top_d), float(bot_d))
                    b_val = max(float(top_d), float(bot_d))
                except (ValueError, TypeError):
                    continue
                mask = (depth_series >= t_val) & (depth_series <= b_val)
                if not mask.any():
                    continue

                fl_type = (
                    str(ov.get("fluidType") or ov.get("fluid_type") or "")
                    .upper()
                    .strip()
                )
                swt_mode = (
                    str(ov.get("swtMode") or ov.get("swt_mode") or "keep")
                    .lower()
                    .strip()
                )
                swt_val_raw = (
                    ov.get("swtValue")
                    if ov.get("swtValue") is not None
                    else ov.get("swt_value")
                )

                # 1. Apply Swt override
                if swt_mode == "force_water_leg":
                    primary_swt.loc[mask] = 1.0
                    fl_type = "WATER"
                elif swt_mode == "fixed_value" and swt_val_raw is not None:
                    try:
                        primary_swt.loc[mask] = float(
                            np.clip(float(swt_val_raw), 0.0, 1.0)
                        )
                    except (ValueError, TypeError):
                        pass
                elif swt_mode == "cap_max" and swt_val_raw is not None:
                    try:
                        primary_swt.loc[mask] = np.minimum(
                            primary_swt.loc[mask], float(swt_val_raw)
                        )
                    except (ValueError, TypeError):
                        pass
                elif swt_mode == "floor_min" and swt_val_raw is not None:
                    try:
                        primary_swt.loc[mask] = np.maximum(
                            primary_swt.loc[mask], float(swt_val_raw)
                        )
                    except (ValueError, TypeError):
                        pass

                # 2. Apply Fluid Type override
                if fl_type in ("GAS", "OIL", "WATER", "UNCONFIRMED", "NON_RESERVOIR"):
                    fluid_type_s.loc[mask] = fl_type
                    gas_flag_s.loc[mask] = 1 if fl_type == "GAS" else 0
                    oil_flag_s.loc[mask] = 1 if fl_type == "OIL" else 0
                    unc_flag_s.loc[mask] = 1 if fl_type == "UNCONFIRMED" else 0
                    hc_flag_s.loc[mask] = (
                        1 if fl_type in ("GAS", "OIL", "UNCONFIRMED") else 0
                    )
                    if fl_type == "WATER" and swt_mode == "keep":
                        primary_swt.loc[mask] = np.maximum(
                            primary_swt.loc[mask], float(req.sw_pay_cutoff)
                        )

            # 3. Synchronize coupled volumetric curves
            hcpv_updated = (phit_bulk * (1.0 - primary_swt)).clip(lower=0.0)
            bvw_s = phit_bulk * primary_swt
            bvhc_s = hcpv_updated
            voil_s = oil_flag_s * hcpv_updated
            vgas_s = gas_flag_s * hcpv_updated
            vunc_s = unc_flag_s * hcpv_updated

        out_df = pd.DataFrame(
            {
                "DEPTH": df["DEPTH"],
                "RT": rt_raw,
                "PHIT": phit_bulk,
                "VCLAY": vclay_bulk,
                "TEMP_GRAD": temp_grad_s,
                "RW": rw_s,
                "B": b_s,
                "QVN": qvn_s,
                "M_STAR": m_star_s,
                "M_CALC": m_calc_s,
                "SWT_ARCHIE": swt_archie_s,
                "SWT_WAXMAN": swt_ws_s,
                "SWT_SIMANDOUX": swt_simandoux_s,
                "SWT_INDONESIAN": swt_indonesian_s,
                "SWT_DUAL_WATER": swt_dual_water_s,
                "SWT": primary_swt,
                "BVW": bvw_s,
                "BVHC": bvhc_s,
                "HC_FLAG": hc_flag_s,
                "GAS_FLAG": gas_flag_s,
                "OIL_FLAG": oil_flag_s,
                "UNC_FLAG": unc_flag_s,
                "VOIL": voil_s,
                "VGAS": vgas_s,
                "VUNC": vunc_s,
                "FLUID_TYPE": fluid_type_s,
                "RHO_HC": rho_hc_s,
                "VCL_OVER_PHI": vcl_phi_s,
                "CWA": cwa_s,
            }
        )

        save_sat_cols = [
            "DEPTH",
            "SWT",
            "BVW",
            "BVHC",
            "HC_FLAG",
            "GAS_FLAG",
            "OIL_FLAG",
            "UNC_FLAG",
            "VOIL",
            "VGAS",
            "VUNC",
            "FLUID_TYPE",
        ]
        if rho_hc_s.notna().any():
            save_sat_cols.append("RHO_HC")
        if req.phit is not None:
            save_sat_cols.append("PHIT")
        if req.vclay is not None:
            save_sat_cols.append("VCLAY")

        saved_rows = 0
        if req.save:
            save_df = out_df.loc[primary_swt.notna(), save_sat_cols]
            saved_rows = _save_curves_to_well(project_id, well_name, save_df)
        else:
            _update_in_memory_well_cache(
                project_id, well_name, out_df.loc[primary_swt.notna(), save_sat_cols]
            )

        detected_contacts = []
        try:
            cont_in = classified.copy()
            cont_in["WELL_NAME"] = well_name
            if "ZONES" in df.columns:
                cont_in["ZONES"] = df["ZONES"]
            tvdss_c = next(
                (c for c in ("TVDSS", "TVD_SS", "TVD", "DEPTH") if c in df.columns),
                "DEPTH",
            )
            cont_in["TVDSS"] = pd.to_numeric(df[tvdss_c], errors="coerce").fillna(depth)
            c_df = extract_fluid_contacts_and_limits(
                df=cont_in,
                depth_col="TVDSS",
                sw_col="SWT",
                phit_col="PHIT",
                vsh_col="VSHALE",
                sw_pay_cutoff=float(req.sw_pay_cutoff),
                phit_cutoff=float(req.phit_cutoff),
                vsh_cutoff=float(req.vsh_cutoff),
                require_pay=True,
            )
            if not c_df.empty:
                detected_contacts = dataframe_to_records(c_df)
        except Exception as exc_c:
            logger.debug(f"Contact extraction in saturation skipped: {exc_c}")

        _record_well_model_config(
            project_id,
            well_name,
            {
                "sw_model_key": req.method.lower(),
                "sw_a": float(req.a),
                "sw_m": float(req.m),
                "sw_n": float(req.n),
                "water_salinity": float(salinity_ppm),
                "rw_val": float(np.nanmedian(rw_arr)) if len(rw_arr) > 0 else 0.08,
                "sw_rsh": float(req.rsh),
                "sw_swb": float(req.swb),
                "sw_rwb": float(req.rwb),
                "fluid_typing_method": req.fluid_typing_method or "neutron_density",
                "gas_crossover_cutoff": float(req.gas_crossover_cutoff),
                "rho_hc_cutoff": float(req.rho_hc_cutoff),
                "vp_vs_cutoff": float(req.vp_vs_cutoff),
                "sw_pay_cutoff": float(req.sw_pay_cutoff),
                "enforce_fluid_segregation": bool(req.enforce_fluid_segregation),
                "allow_unconfirmed": bool(req.allow_unconfirmed),
            },
            persist_db=bool(req.save),
        )
        return {
            "well_name": well_name,
            "method": req.method.lower(),
            "saved": req.save,
            "saved_rows": saved_rows,
            "contacts": detected_contacts,
            "stats": {
                "SWT": _curve_summary_stats(primary_swt),
                "SWT_ARCHIE": _curve_summary_stats(swt_archie_s),
                "SWT_WAXMAN": _curve_summary_stats(swt_ws_s),
                "SWT_SIMANDOUX": _curve_summary_stats(swt_simandoux_s),
                "SWT_INDONESIAN": _curve_summary_stats(swt_indonesian_s),
                "SWT_DUAL_WATER": _curve_summary_stats(swt_dual_water_s),
                "RW": _curve_summary_stats(rw_s),
                "GAS_FLAG": _curve_summary_stats(gas_flag_s),
                "OIL_FLAG": _curve_summary_stats(oil_flag_s),
                "UNC_FLAG": _curve_summary_stats(unc_flag_s),
                "VOIL": _curve_summary_stats(voil_s),
                "VGAS": _curve_summary_stats(vgas_s),
                "VUNC": _curve_summary_stats(vunc_s),
                "RHO_HC": _curve_summary_stats(rho_hc_s),
            },
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Saturation calculation failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/source_rock",
    summary="Compute Delta Log R and estimate Total Organic Carbon (TOC) using Passey (1990)",
)
def workspace_source_rock(
    project_id: int, well_name: str, req: WorkspaceSourceRockRequest
) -> Dict[str, Any]:
    """Compute Passey Delta Log R and estimate Total Organic Carbon (TOC wt%) aligned on DEPTH."""
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        cols_upper = {c.upper(): c for c in df.columns}

        # Resolve resistivity curve
        res_col = None
        if req.res_curve and req.res_curve.upper() in cols_upper:
            res_col = cols_upper[req.res_curve.upper()]
        else:
            for c in ["RD", "RT", "ILD", "LLD", "AHT90", "AT90", "RES_DEEP"]:
                if c in cols_upper:
                    res_col = cols_upper[c]
                    break
        if not res_col:
            raise ValueError(
                "No valid deep resistivity log found for Source Rock / TOC calculation"
            )

        # Resolve porosity curve
        poro_col = None
        if req.poro_curve and req.poro_curve.upper() in cols_upper:
            poro_col = cols_upper[req.poro_curve.upper()]
        else:
            ptype = (req.porosity_type or "sonic").lower()
            if "son" in ptype or "dt" in ptype:
                candidates = ["DT", "DTC", "DT_CO"]
            elif "den" in ptype or "rho" in ptype:
                candidates = (
                    ["RHOB_ENH", "RHOB_HC", "RHOB"]
                    if req.use_enhanced_logs
                    else ["RHOB_HC", "RHOB", "DEN"]
                )
            else:
                candidates = (
                    ["NPHI_ENH", "NPHI_HC", "NPHI"]
                    if req.use_enhanced_logs
                    else ["NPHI_HC", "NPHI", "NEU"]
                )
            for c in candidates:
                if c in cols_upper:
                    poro_col = cols_upper[c]
                    break
        if not poro_col:
            raise ValueError(
                f"No valid {req.porosity_type} porosity curve found for Source Rock / TOC calculation"
            )

        res_s = pd.to_numeric(df[res_col], errors="coerce")
        poro_s = pd.to_numeric(df[poro_col], errors="coerce")

        # Effective LOM
        effective_lom = req.lom
        if req.maturity_mode == "ro" and req.ro is not None:
            effective_lom = hood_ro_to_lom(req.ro)
        elif effective_lom is None:
            effective_lom = 10.5

        # Compute Delta Log R
        dlogr_s = passey_delta_log_r(
            res_s,
            poro_s,
            r_baseline=req.r_baseline,
            poro_baseline=req.poro_baseline,
            porosity_type=req.porosity_type,
            scaling_coeff=req.scaling_coeff,
        )

        # Compute TOC
        toc_s = estimate_toc_passey(
            dlogr_s,
            lom=effective_lom,
            toc_baseline=req.toc_baseline,
            clamp_negative=req.clamp_negative,
        )

        out_df = pd.DataFrame(
            {
                "DEPTH": df["DEPTH"],
                "DELTA_LOG_R": dlogr_s,
                "TOC": toc_s,
                "TOC_PASSEY": toc_s,
            }
        )

        # Check for core TOC calibration if core data exists
        core_cal = None
        for core_toc_col in ["TOC", "CORE_TOC", "TOC_CORE"]:
            if core_toc_col in cols_upper:
                core_vals = pd.to_numeric(df[cols_upper[core_toc_col]], errors="coerce")
                if core_vals.notna().sum() >= 3:
                    core_cal = calibrate_toc_to_core(dlogr_s, core_vals)
                    break

        baseline_info = None
        if req.auto_detect_baseline:
            baseline_info = auto_detect_shale_baseline(
                df,
                res_col=res_col,
                poro_col=poro_col,
            )

        saved_rows = 0
        if req.save:
            save_cols = ["DELTA_LOG_R", "TOC", "TOC_PASSEY"]
            saved_rows = _save_curves_to_well(
                project_id, well_name, out_df[["DEPTH"] + save_cols]
            )

        stats = {
            "DELTA_LOG_R": _curve_summary_stats(dlogr_s),
            "TOC": _curve_summary_stats(toc_s),
        }

        return {
            "well_name": well_name,
            "res_curve": res_col,
            "poro_curve": poro_col,
            "porosity_type": req.porosity_type,
            "r_baseline": req.r_baseline,
            "poro_baseline": req.poro_baseline,
            "effective_lom": round(float(effective_lom), 2),
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats,
            "baseline_detection": baseline_info,
            "core_calibration": core_cal,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Source Rock / TOC calculation failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/reservoir_summary",
    summary="Compute zone-level reservoir summary, optional upscaling, and optional uncertainty directly from DB well data",
)
def workspace_reservoir_summary(
    project_id: int, well_name: str, req: WorkspaceReservoirSummaryRequest
) -> Dict[str, Any]:
    """Calculate reservoir summary table (and optional upscaled blocked logs / Monte Carlo uncertainty) on server."""
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _merge_request_fallback_curves(df)

        depth = pd.to_numeric(df["DEPTH"], errors="coerce")
        vclay = (
            pd.to_numeric(df["VCLAY"], errors="coerce")
            if "VCLAY" in df.columns
            else pd.Series(0.0, index=df.index, dtype=float)
        )
        if (req.lithology_model or "").lower() == "vsh_bulk":
            if req.include_upscaling or req.include_uncertainty:
                raise ValueError(
                    "Bulk-shale reservoir summary does not support upscaling or uncertainty"
                )
            if "VSHALE" not in df:
                raise ValueError(
                    "Bulk VSHALE is required for bulk-shale reservoir summary"
                )
            vclay = pd.to_numeric(df["VSHALE"], errors="coerce")
        phit = (
            pd.to_numeric(df["PHIT"], errors="coerce")
            if "PHIT" in df.columns
            else pd.Series(np.nan, index=df.index, dtype=float)
        )
        swt = (
            pd.to_numeric(df["SWT"], errors="coerce")
            if "SWT" in df.columns
            else pd.Series(np.nan, index=df.index, dtype=float)
        )
        if req.perm_source == "perm":
            perm_col = (
                "PERM"
                if ("PERM" in df.columns and df["PERM"].notna().any())
                else "PERM_TRANS"
            )
        elif req.perm_source == "perm_trans":
            perm_col = (
                "PERM_TRANS"
                if ("PERM_TRANS" in df.columns and df["PERM_TRANS"].notna().any())
                else "PERM"
            )
        else:
            perm_col = (
                "PERM_TRANS"
                if ("PERM_TRANS" in df.columns and df["PERM_TRANS"].notna().any())
                else "PERM"
            )
        perm = (
            pd.to_numeric(df[perm_col], errors="coerce")
            if perm_col in df.columns
            else pd.Series(0.0, index=df.index, dtype=float)
        )
        if "ZONES" not in df.columns or not df["ZONES"].notna().any():
            try:
                with get_db() as session:
                    proj = db_objects.Project.load(session, project_id=project_id)
                    anc = proj.get_well_ancillary_data(well_name)
                    tops_df = (
                        anc.get("formation_tops") if isinstance(anc, dict) else None
                    )
                    if isinstance(tops_df, pd.DataFrame) and not tops_df.empty:
                        df = df.copy()
                        df["ZONES"] = pd.NA
                        for _, top in tops_df.iterrows():
                            try:
                                top_depth = float(top.get("depth"))
                                top_name = str(top.get("name"))
                            except Exception:
                                continue
                            nearest_idx = (df["DEPTH"] - top_depth).abs().idxmin()
                            df.at[nearest_idx, "ZONES"] = top_name
                        df["ZONES"] = df["ZONES"].ffill().bfill()
            except Exception:
                pass

        zones = (
            df["ZONES"].fillna("ALL").astype(str)
            if "ZONES" in df.columns
            else pd.Series("ALL", index=df.index, dtype=str)
        )
        df = df.copy()
        df["ZONES"] = zones

        if phit.isna().all() or swt.isna().all():
            raise ValueError(
                "PHIT and SWT curves are required for reservoir summary calculation."
            )

        fluid_type_col = next(
            (
                c
                for c in ["FLUID_TYPE", "fluid_type"]
                if c in df.columns and df[c].notna().any()
            ),
            None,
        )
        fluid_type_s = df[fluid_type_col] if fluid_type_col else None

        ressum_df = calc_reservoir_summary(
            depth=depth,
            vshale=vclay,
            phit=phit,
            swt=swt,
            perm=perm,
            zones=zones,
            cutoffs=req.cut_offs,
            fluid_type=fluid_type_s,
        )
        ressum_df = ressum_df.dropna(how="all").reset_index(drop=True)
        _, res_flag, pay_flag = flag_interval(
            vshale=vclay,
            phit=phit,
            swt=swt,
            cutoffs=req.cut_offs,
            fluid_type=fluid_type_s,
            perm=perm,
        )
        flags_df = pd.DataFrame(
            {
                "DEPTH": depth,
                "RES_FLAG": res_flag,
                "PAY_FLAG": pay_flag,
                "PAY_FLAGS": pay_flag,
            }
        )

        if req.save:
            eph_cfg = _ephemeral_well_configs.setdefault(
                (project_id, str(well_name)), {}
            )
            eph_cfg["ressum_cutoffs"] = dict(req.cut_offs)
            if not is_demo_mode():
                try:
                    with get_db() as session:
                        well_orm = session.scalar(
                            select(db_models.Well).filter_by(
                                project_id=project_id, name=str(well_name)
                            )
                        )
                        if well_orm:
                            cfg_data = dict(well_orm.config_data or {})
                            cfg_data["ressum_cutoffs"] = dict(req.cut_offs)
                            well_orm.config_data = cfg_data
                            flag_modified(well_orm, "config_data")
                            session.commit()
                except Exception as exc:
                    logger.warning(f"Could not persist ressum_cutoffs to DB: {exc}")

        response: Dict[str, Any] = {
            "well_name": well_name,
            "cut_offs": req.cut_offs,
            "summary": dataframe_to_records(ressum_df),
            "flags": dataframe_to_columnar(flags_df),
        }

        if req.include_upscaling:
            up_input = pd.DataFrame(
                {
                    "DEPTH": depth,
                    "VCLAY": vclay,
                    "PHIT": phit,
                    "SWT": swt,
                    "PERM": perm,
                    "ZONES": zones,
                }
            )
            blocked_df = upscale_logs(
                df=up_input,
                cell_size=req.cell_size,
                by_zone=req.by_zone,
                perm_method=req.perm_method,
                omega=req.omega,
                cutoffs=req.cut_offs,
                return_step_log=False,
            )
            step_df = expand_blocked_logs(up_input, blocked_df, depth_col="DEPTH")
            response["upscaling"] = {
                "n_cells": int(len(blocked_df)),
                "cells": dataframe_to_records(blocked_df.round(4)),
                "blocked_cells": dataframe_to_records(blocked_df.round(4)),
                "step_log": dataframe_to_columnar(step_df.round(4)),
            }

        if req.include_uncertainty:
            unc_res = calc_stochastic_reservoir_summary(
                df=df,
                cutoffs=req.cut_offs,
                n_samples=req.n_samples,
            )
            cpi_cols = [
                c
                for c in [
                    "DEPTH",
                    "SW_P10",
                    "SW_P50",
                    "SW_P90",
                    "PHIT_P10",
                    "PHIT_P50",
                    "PHIT_P90",
                    "PHIE_P10",
                    "PHIE_P50",
                    "PHIE_P90",
                    "VCLAY_P10",
                    "VCLAY_P50",
                    "VCLAY_P90",
                    "BVHC_P10",
                    "BVHC_P50",
                    "BVHC_P90",
                ]
                if c in unc_res["cpi_df"].columns
            ]
            unc_sum_df = unc_res["summary_df"]
            pay_sum_df = (
                unc_sum_df[unc_sum_df["flag"] == "pay"]
                if "flag" in unc_sum_df.columns
                else unc_sum_df
            )
            if pay_sum_df.empty:
                pay_sum_df = unc_sum_df
            response["uncertainty"] = {
                "summary": dataframe_to_records(unc_sum_df),
                "zone_summary": dataframe_to_records(pay_sum_df),
                "volumetrics": unc_res["volumetrics"],
                "cpi": dataframe_to_columnar(unc_res["cpi_df"][cpi_cols].round(4)),
            }

        # Empirical cutoffs sensitivity analysis (PRMS / SEC HCPV recovery)
        try:
            from quick_pp.ressum import cutoffs_analysis

            cutoffs_sens_data = cutoffs_analysis(
                df,
                percentile=95.0,
                plot=False,
                return_dict=True,
            )
            response["cutoffs_sensitivity"] = _sanitize_for_json(cutoffs_sens_data)
        except Exception as exc:
            logger.debug(f"cutoffs_analysis in reservoir_summary skipped: {exc}")

        return response
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Reservoir summary calculation failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/cutoffs_sensitivity",
    summary="Run empirical cutoffs sensitivity analysis (Vsh, Phi, Sw vs HCPV & Net Pay) for a single well",
)
def workspace_well_cutoffs_sensitivity(
    project_id: int, well_name: str, req: WorkspaceWellCutoffsSensitivityRequest
) -> Dict[str, Any]:
    """Perform cutoffs sensitivity analysis on a single well evaluated logs using PRMS HCPV recovery percentiles."""
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _merge_request_fallback_curves(df)
        if df.empty:
            raise ValueError(f"No valid data found for well '{well_name}'.")

        from quick_pp.ressum import cutoffs_analysis

        sens = cutoffs_analysis(
            df,
            percentile=req.percentile,
            plot=False,
            return_dict=True,
        )
        return _sanitize_for_json(sens)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(
            f"Failed cutoffs sensitivity analysis for well {well_name}: {e}",
            exc_info=True,
        )
        raise HTTPException(
            status_code=500, detail=f"Cutoffs sensitivity analysis failed: {e}"
        ) from e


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


@router.get(
    "/rock_typing/models",
    summary="List saved Rock Type classifier models with performance metrics and contingency tables",
)
def workspace_rt_models_status(project_id: int) -> Dict[str, Any]:
    """Return status and metadata of all saved Rock Type classifiers."""
    return get_saved_rt_classifiers_status()


@router.post(
    "/rock_typing/models/save",
    summary="Save the latest trained Rock Type classifier model with its name, performance, and contingency matrix",
)
def workspace_rt_save_model(
    project_id: int, req: WorkspaceRtSaveModelRequest
) -> Dict[str, Any]:
    """Save the most recently trained Rock Type classifier into persistent storage."""
    try:
        res = save_cached_rt_classifier(
            model_key=req.model_key,
            model_name=req.model_name,
            cache_key=f"project_{project_id}",
            extra_meta={
                "project_id": project_id,
                "drt_method": req.drt_method,
                "cutoffs": req.cutoffs,
                "data_source": req.data_source or "core",
            },
        )
        return {
            **res,
            "models_status": get_saved_rt_classifiers_status(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save Rock Type classifier model: {e}"
        ) from e


@router.delete(
    "/rock_typing/models/{model_key}",
    summary="Delete a saved Rock Type classifier model",
)
def workspace_rt_delete_model(project_id: int, model_key: str) -> Dict[str, Any]:
    """Delete a saved Rock Type classifier model by key."""
    deleted = delete_saved_rt_classifier(model_key)
    return {
        "deleted": deleted,
        "model_key": model_key,
        **get_saved_rt_classifiers_status(),
    }


def _populate_well_zones_and_focused_mask(
    project_id: int,
    well_name: str,
    w_df: pd.DataFrame,
    req_zones: Optional[List[str]],
    req_min_depth: Optional[float],
    req_max_depth: Optional[float],
    propagate_focused_only: bool,
    proj_obj: Any = None,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Populate ZONES from formation tops if missing and compute boolean mask for the focused/filtered interval."""
    df_out = w_df.copy()
    d_num = pd.to_numeric(df_out["DEPTH"], errors="coerce")

    if "ZONES" not in df_out.columns or not df_out["ZONES"].notna().any():
        try:
            if proj_obj is not None:
                anc = proj_obj.get_well_ancillary_data(well_name)
            else:
                with get_db() as session:
                    p_tmp = db_objects.Project.load(session, project_id=project_id)
                    anc = p_tmp.get_well_ancillary_data(well_name)
            tops_df = anc.get("formation_tops") if isinstance(anc, dict) else None
            if (
                isinstance(tops_df, pd.DataFrame)
                and not tops_df.empty
                and not df_out.empty
            ):
                df_out["ZONES"] = pd.NA
                for _, top in tops_df.iterrows():
                    try:
                        top_depth = float(top.get("depth"))
                        top_name = str(top.get("name"))
                    except Exception:
                        continue
                    nearest_idx = (d_num - top_depth).abs().idxmin()
                    df_out.at[nearest_idx, "ZONES"] = top_name
                df_out["ZONES"] = df_out["ZONES"].ffill()
        except Exception:
            pass

    mask = d_num.notna().copy()
    eff_min_d = req_min_depth
    eff_max_d = req_max_depth

    if propagate_focused_only and eff_min_d is None and eff_max_d is None:
        ephem_cfg = _ephemeral_well_configs.get((project_id, str(well_name))) or {}
        f_min = ephem_cfg.get("focus_min_depth")
        f_max = ephem_cfg.get("focus_max_depth")
        if f_min is None and f_max is None:
            try:
                if proj_obj is not None:
                    w_orm = proj_obj.get_well(str(well_name))
                    cfg_data = getattr(w_orm, "config_data", None) or {}
                else:
                    with get_db() as session:
                        p_tmp = db_objects.Project.load(session, project_id=project_id)
                        w_orm = p_tmp.get_well(str(well_name))
                        cfg_data = getattr(w_orm, "config_data", None) or {}
                if isinstance(cfg_data, dict):
                    f_min = cfg_data.get("focus_min_depth")
                    f_max = cfg_data.get("focus_max_depth")
            except Exception:
                pass
        if f_min is not None:
            eff_min_d = float(f_min)
        if f_max is not None:
            eff_max_d = float(f_max)

    if eff_min_d is not None:
        mask &= d_num >= float(eff_min_d)
    if eff_max_d is not None:
        mask &= d_num <= float(eff_max_d)

    allowed_zones = (
        {str(z).strip() for z in req_zones if str(z).strip()} if req_zones else set()
    )
    if allowed_zones and "ZONES" in df_out.columns:
        z_series = df_out["ZONES"].fillna("Unknown").astype(str).str.strip()
        z_mask = z_series.isin(allowed_zones)
        if z_mask.any():
            mask &= z_mask
        else:
            mask &= False

    # If propagate_focused_only is True and no explicit zone/depth filter narrowed the well,
    # restrict to the evaluated porosity interval if PHIT/CPORE is present on a sub-interval
    if (
        propagate_focused_only
        and not allowed_zones
        and eff_min_d is None
        and eff_max_d is None
    ):
        for pcol in ("PHIT", "CPORE", "POROSITY", "POR", "CORE_POR"):
            if pcol in df_out.columns:
                ps = pd.to_numeric(df_out[pcol], errors="coerce")
                valid_p = ps.notna() & (ps > 0) & d_num.notna()
                if valid_p.any():
                    d_eval = d_num[valid_p]
                    min_eval = float(d_eval.min())
                    max_eval = float(d_eval.max())
                    mask &= (d_num >= min_eval) & (d_num <= max_eval)
                    eff_min_d = min_eval
                    eff_max_d = max_eval
                    break

    d_focused = d_num[mask]
    info = {
        "total_samples": int(d_num.notna().sum()),
        "focused_samples": int(mask.sum()),
        "min_depth": round(float(d_focused.min()), 2)
        if not d_focused.empty
        else eff_min_d,
        "max_depth": round(float(d_focused.max()), 2)
        if not d_focused.empty
        else eff_max_d,
    }
    return df_out, mask, info


def _compute_well_non_res_mask(
    w_df: pd.DataFrame,
    phit_cutoff: float = 0.05,
    vsh_cutoff: float = 0.50,
    perm_cutoff: float = 0.01,
    log_poro_curve: str = "PHIE",
) -> pd.Series:
    """Compute boolean mask for non-reservoir depth rows (ROCK_FLAG = 0) on a well DataFrame."""
    if w_df.empty:
        return pd.Series(dtype=bool)

    poro_pref = (
        "PHIT" if str(log_poro_curve or "PHIE").strip().upper() == "PHIT" else "PHIE"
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
    for ccol in ("COAL_FLAG", "VCOAL"):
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


@router.post(
    "/rock_typing/compute",
    summary="Compute FZI, Winland R35, or Lucia RFN rock typing across project wells and optionally save ROCK_FLAG",
)
def workspace_rock_typing_compute(
    project_id: int, req: WorkspaceRockTypingRequest
) -> Dict[str, Any]:
    """Compute FZI / Winland R35 / Lucia RFN and ROCK_FLAG across all wells in the project on the server."""
    try:
        return _execute_workspace_rock_typing(project_id, req)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Rock typing computation failed: {e}"
        ) from e


def _execute_workspace_rock_typing(
    project_id: int, req: WorkspaceRockTypingRequest
) -> Dict[str, Any]:
    method = _normalize_drt_method(req.method)
    data_source = (
        "log" if str(req.data_source or "core").strip().lower() == "log" else "core"
    )
    log_poro_curve = (
        "PHIT"
        if str(req.log_poro_curve or "PHIE").strip().upper() == "PHIT"
        else "PHIE"
    )
    raw_fzi_data = _compute_fzi_data_sync(
        project_id,
        dt_matrix=req.dt_matrix,
        dt_fluid=req.dt_fluid,
        data_source=data_source,
        vsh_curve=req.vsh_curve,
        log_poro_curve=log_poro_curve,
    )
    poro_label = (
        "CPORE"
        if data_source == "core"
        else str(raw_fzi_data.get("poro_label") or log_poro_curve)
    )
    perm_label = "CPERM" if data_source == "core" else "PERM"
    vsh_label = str(raw_fzi_data.get("vsh_label") or "VSHALE")
    has_sonic = bool(raw_fzi_data.get("has_sonic", False))
    sonic_wells = list(raw_fzi_data.get("sonic_wells") or [])
    fzi_data = _filter_fzi_data_by_wells(raw_fzi_data, req.well_names)

    # Strictly apply active zone / depth filter to fzi_data when requested
    if req.zones or req.min_depth is not None or req.max_depth is not None:
        w_arr_f = fzi_data.get("well_names") or []
        d_arr_f = fzi_data.get("depths") or []
        z_arr_f = fzi_data.get("zones") or []
        allowed_z = (
            {str(z).strip() for z in req.zones if str(z).strip()}
            if req.zones
            else set()
        )
        keep_indices: List[int] = []
        for idx_f, (dv, zv) in enumerate(zip(d_arr_f, z_arr_f, strict=False)):
            if dv is None:
                continue
            d_flt = float(dv)
            if req.min_depth is not None and d_flt < float(req.min_depth):
                continue
            if req.max_depth is not None and d_flt > float(req.max_depth):
                continue
            if allowed_z and str(zv or "Unknown").strip() not in allowed_z:
                continue
            keep_indices.append(idx_f)
        filtered_fzi: Dict[str, Any] = {}
        for k_f, arr_f in fzi_data.items():
            if isinstance(arr_f, list) and len(arr_f) == len(w_arr_f):
                filtered_fzi[k_f] = [arr_f[i] for i in keep_indices]
            else:
                filtered_fzi[k_f] = arr_f
        fzi_data = filtered_fzi
        if len(keep_indices) == 0:
            src_desc = (
                "Core (CPORE & CPERM)"
                if data_source == "core"
                else f"Calculated Logs ({poro_label} & PERM)"
            )
            zone_desc = (
                f"zone(s) [{', '.join(req.zones)}]"
                if req.zones
                else "the active depth interval"
            )
            raise ValueError(
                f"No {src_desc} datapoints found in {zone_desc}. Select a zone with {src_desc} data or switch the input source."
            )

    phit_arr = np.asarray(fzi_data["phit"], dtype=float)
    perm_arr = np.asarray(fzi_data["perm"], dtype=float)
    vsh_raw = fzi_data.get("vsh")
    vsh_arr = (
        np.asarray([v if v is not None else np.nan for v in vsh_raw], dtype=float)
        if vsh_raw and len(vsh_raw) == len(phit_arr)
        else np.full_like(phit_arr, np.nan, dtype=float)
    )
    nphi_raw = fzi_data.get("nphi")
    nphi_arr = (
        np.asarray([v if v is not None else np.nan for v in nphi_raw], dtype=float)
        if nphi_raw and len(nphi_raw) == len(phit_arr)
        else np.full_like(phit_arr, np.nan, dtype=float)
    )
    rhob_raw = fzi_data.get("rhob")
    rhob_arr = (
        np.asarray([v if v is not None else np.nan for v in rhob_raw], dtype=float)
        if rhob_raw and len(rhob_raw) == len(phit_arr)
        else np.full_like(phit_arr, np.nan, dtype=float)
    )
    phis_raw = fzi_data.get("phis")
    phis_arr = (
        np.asarray([v if v is not None else np.nan for v in phis_raw], dtype=float)
        if phis_raw and len(phis_raw) == len(phit_arr)
        else np.full_like(phit_arr, np.nan, dtype=float)
    )
    coal_raw = fzi_data.get("coal_flags")
    coal_arr = (
        np.asarray([int(v) if v is not None else 0 for v in coal_raw], dtype=int)
        if coal_raw and len(coal_raw) == len(phit_arr)
        else np.zeros_like(phit_arr, dtype=int)
    )
    well_names = fzi_data["well_names"]
    depths = fzi_data["depths"]
    zones = fzi_data["zones"]

    phi_sec_arr, phi_ip_arr = calc_secondary_porosity(phit_arr, phis_arr)
    has_valid_phi_sec = bool(np.isfinite(phi_sec_arr).any())

    valid_mask = (phit_arr > 0) & (phit_arr < 1.0) & (perm_arr > 0)
    fit_valid_mask = valid_mask

    fzi_arr = np.full_like(phit_arr, np.nan, dtype=float)
    r35_arr = np.full_like(phit_arr, np.nan, dtype=float)
    rfn_arr = np.full_like(phit_arr, np.nan, dtype=float)
    rfn_total_arr = np.full_like(phit_arr, np.nan, dtype=float)

    if valid_mask.any():
        fzi_arr[valid_mask] = calc_fzi(phit_arr[valid_mask], perm_arr[valid_mask])
        r35_arr[valid_mask] = calc_r35(phit_arr[valid_mask], perm_arr[valid_mask])
        rfn_total_arr[valid_mask] = calc_rfn(phit_arr[valid_mask], perm_arr[valid_mask])
        pore_for_rfn = (
            phi_ip_arr[valid_mask]
            if (req.use_interparticle_porosity and has_valid_phi_sec)
            else phit_arr[valid_mask]
        )
        rfn_arr[valid_mask] = calc_rfn(pore_for_rfn, perm_arr[valid_mask])

    if method == "winland":
        active_arr = r35_arr
        default_higher_is_better = True
        indicator_col = "R35"
    elif method == "lucia":
        active_arr = rfn_arr
        default_higher_is_better = False
        indicator_col = "RFN"
    elif method == "vshale":
        if not np.isfinite(vsh_arr).any():
            raise ValueError(
                f"No {vsh_label} / VSHALE / VCLAY curve values found at the selected {poro_label}/{perm_label} depths. "
                "Compute Vshale in Lithology & Porosity first, or select another DRT method."
            )
        active_arr = vsh_arr
        default_higher_is_better = False
        indicator_col = ""
    else:
        active_arr = fzi_arr
        default_higher_is_better = True
        indicator_col = "FZI"

    if method == "vshale":
        vsh_valid_mask = (
            valid_mask
            & np.isfinite(vsh_arr)
            & (vsh_arr >= 0.0)
            & (vsh_arr <= 1.0)
            & (coal_arr < 1)
        )
        vsh_upper_cap = (
            min(0.98, max(0.08, float(req.non_res_vsh_cutoff) - 0.01))
            if req.include_non_reservoir
            else 0.98
        )
        if req.include_non_reservoir:
            res_vsh_cand = vsh_valid_mask & (vsh_arr <= float(req.non_res_vsh_cutoff))
            fit_valid_mask = (
                res_vsh_cand if int(res_vsh_cand.sum()) >= 6 else vsh_valid_mask
            )
        else:
            fit_valid_mask = vsh_valid_mask
        # De-spike boundary-clamped piles at 0.0 and 1.0 for GMM so components don't collapse at 0 or 1
        gmm_interior_mask = fit_valid_mask & (vsh_arr > 0.005) & (vsh_arr < 0.995)
        gmm_fit_mask = (
            gmm_interior_mask if int(gmm_interior_mask.sum()) >= 8 else fit_valid_mask
        )
    else:
        vsh_upper_cap = 0.98
        gmm_fit_mask = fit_valid_mask

    higher_is_better = (
        False
        if method == "vshale"
        else (
            req.higher_is_better
            if req.higher_is_better is not None
            else default_higher_is_better
        )
    )

    cutoff_method = str(req.cutoff_method or "gmm").strip().lower()
    if cutoff_method not in ("gmm", "lorenz", "kmeans"):
        cutoff_method = "gmm"

    target_no_cutoffs = None if req.auto_k else max(1, int(req.no_of_cutoffs))
    gmm_res = find_cutoffs_gmm(
        active_arr[gmm_fit_mask],
        no_of_cutoffs=target_no_cutoffs,
        max_clusters=req.max_clusters,
        criterion=req.gmm_criterion,
        log_scale=(method not in ("lucia", "vshale")),
    )
    lorenz_res = find_cutoffs_lorenz(
        phit_arr[fit_valid_mask],
        perm_arr[fit_valid_mask],
        indicator=active_arr[fit_valid_mask],
        method=method,
        no_of_cutoffs=target_no_cutoffs,
        max_clusters=req.max_clusters,
    )

    def _clean_vsh_cutoffs(raw_c: List[float], cap: float) -> List[float]:
        """Ensure Vshale cutoffs lie strictly inside [0.02, cap] with >=0.02 spacing so Vsh=0 is always RT1 and Vsh=1 is never RT1."""
        deduped: List[float] = []
        for val in sorted(raw_c):
            if not np.isfinite(val):
                continue
            clamped = round(float(np.clip(val, 0.02, cap)), 4)
            if not deduped or (clamped - deduped[-1]) >= 0.02:
                deduped.append(clamped)
        if not deduped:
            mid = round(min(0.25, cap * 0.5), 4)
            deduped = [max(0.02, mid)]
        return deduped

    if method == "vshale":
        if gmm_res.get("cutoffs"):
            gmm_c = _clean_vsh_cutoffs(gmm_res["cutoffs"], vsh_upper_cap)
            gmm_res["cutoffs"] = gmm_c
            gmm_res["cutoffs_log"] = gmm_c
        if lorenz_res.get("cutoffs"):
            lor_c = _clean_vsh_cutoffs(lorenz_res["cutoffs"], vsh_upper_cap)
            lorenz_res["cutoffs"] = lor_c

    if req.auto_find_cutoffs and fit_valid_mask.sum() >= 4:
        if cutoff_method == "lorenz" and lorenz_res.get("cutoffs"):
            cutoffs = sorted(float(round(c, 4)) for c in lorenz_res["cutoffs"])
        elif cutoff_method == "gmm" and gmm_res.get("cutoffs"):
            cutoffs = sorted(float(round(c, 4)) for c in gmm_res["cutoffs"])
        else:
            k_use = (
                int(gmm_res.get("optimal_k", req.no_of_cutoffs + 1))
                if req.auto_k
                else (int(req.no_of_cutoffs) + 1)
            )
            fit_arr_km = active_arr[gmm_fit_mask]
            n_c = max(1, min(k_use - 1, int(fit_arr_km.size) - 1))
            cutoffs = sorted(
                float(round(c, 4)) for c in find_cutoffs(fit_arr_km, no_of_cutoffs=n_c)
            )
        if method == "vshale":
            cutoffs = _clean_vsh_cutoffs(cutoffs, vsh_upper_cap)
    else:
        cutoffs = sorted(float(c) for c in req.cutoffs)
        if method == "vshale":
            valid_in_range = [c for c in cutoffs if 0.005 <= c <= 0.995]
            cutoffs = _clean_vsh_cutoffs(
                valid_in_range if valid_in_range else [0.12, 0.25, 0.4],
                0.98,
            )

    rf_arr = np.asarray(
        rock_typing(active_arr, cut_offs=cutoffs, higher_is_better=higher_is_better),
        dtype=float,
    )
    if method == "vshale" and (coal_arr >= 1).any():
        # Coal intervals have VCOAL=1 and VCLAY=VSILT=0 (so VSHALE=0), which must never be classified as clean sand RT 1
        rf_arr = np.where(
            (coal_arr >= 1) & np.isfinite(rf_arr),
            0.0 if req.include_non_reservoir else float(len(cutoffs) + 1),
            rf_arr,
        )

    carb_res = apply_lucia_rfn_override(
        phit_arr,
        perm_arr,
        phis=phis_arr,
        phi_sec=phi_sec_arr,
        primary_rock_flags=rf_arr,
        lucia_cutoffs=req.lucia_cutoffs if req.lucia_cutoffs else [1.5, 2.5, 3.5],
        phi_sec_cutoff=req.phi_sec_cutoff,
        use_interparticle_porosity=req.use_interparticle_porosity,
    )
    override_active = bool(
        req.lucia_vuggy_override and has_valid_phi_sec and method != "vshale"
    )
    if override_active:
        rf_arr = np.asarray(carb_res["overridden_rock_flags"], dtype=float)

    if req.include_non_reservoir:
        worst_bin = float(len(cutoffs) + 1)
        high_vsh_sample = np.isfinite(vsh_arr) & (
            vsh_arr > float(req.non_res_vsh_cutoff)
        )
        worst_bin_gate = (rf_arr >= worst_bin) if method != "vshale" else False
        non_res_sample_mask = valid_mask & (
            worst_bin_gate
            | (phit_arr <= float(req.non_res_phit_cutoff))
            | (perm_arr <= float(req.non_res_perm_cutoff))
            | high_vsh_sample
            | (coal_arr >= 1)
        )
        if non_res_sample_mask.any():
            rf_arr = np.where(non_res_sample_mask, 0.0, rf_arr)
    else:
        non_res_sample_mask = np.zeros_like(valid_mask, dtype=bool)

    rock_flags = [int(val) if not np.isnan(val) else None for val in np.asarray(rf_arr)]
    vuggy_flags = [
        1 if bool(v) else 0 for v in np.asarray(carb_res["vuggy_mask"], dtype=bool)
    ]
    fzi_list = [round(float(val), 5) if not np.isnan(val) else None for val in fzi_arr]
    r35_list = [round(float(val), 5) if not np.isnan(val) else None for val in r35_arr]
    rfn_list = [round(float(val), 5) if not np.isnan(val) else None for val in rfn_arr]
    phis_list = [
        round(float(val), 5) if not np.isnan(val) else None for val in phis_arr
    ]
    phi_sec_list = [
        round(float(val), 5) if not np.isnan(val) else None for val in phi_sec_arr
    ]
    phi_ip_list = [
        round(float(val), 5) if not np.isnan(val) else None for val in phi_ip_arr
    ]
    vsh_list = [round(float(val), 5) if not np.isnan(val) else None for val in vsh_arr]
    nphi_list = [
        round(float(val), 5) if not np.isnan(val) else None for val in nphi_arr
    ]
    rhob_list = [
        round(float(val), 5) if not np.isnan(val) else None for val in rhob_arr
    ]
    active_list = (
        r35_list
        if method == "winland"
        else (
            rfn_list
            if method == "lucia"
            else (vsh_list if method == "vshale" else fzi_list)
        )
    )

    rock_flags_binned = list(rock_flags)
    rock_flags_ml: List[Optional[int]] = [None] * len(rock_flags)
    rock_prob_ml: List[Optional[float]] = [None] * len(rock_flags)
    vdl_list: List[Optional[float]] = [None] * len(rock_flags)
    classifier_diag: Optional[Dict[str, Any]] = None
    extra_propagated_by_well: Dict[str, List[Dict[str, Any]]] = {}
    log_well_names: List[str] = []
    log_depths: List[float] = []
    log_rock_flags: List[Optional[int]] = []
    log_rock_flags_cutoff: List[Optional[int]] = []
    log_rock_flags_ml: List[Optional[int]] = []
    log_vdl: List[Optional[float]] = []

    prop_mode = str(req.propagation_mode or "fill_missing").strip().lower()
    if prop_mode not in ("cutoff_only", "fill_missing", "full_ml"):
        prop_mode = "fill_missing"

    run_ml = bool(
        req.train_classifier
        or req.apply_classifier_propagation
        or (req.saved_model_key and str(req.saved_model_key).strip())
    )

    direct_vsh_log_prop = bool(method == "vshale" and req.propagate_vsh_cutoff_to_logs)
    well_full_updates: Dict[str, pd.DataFrame] = {}

    if run_ml or req.include_non_reservoir or direct_vsh_log_prop:
        try:
            with get_db() as session:
                proj_tmp = db_objects.Project.load(session, project_id=project_id)
                all_proj_wells = [str(w) for w in proj_tmp.get_well_names()]
        except Exception:
            all_proj_wells = []
        if req.well_names:
            allowed_set = {str(w) for w in req.well_names}
            all_proj_wells = [w for w in all_proj_wells if w in allowed_set]
        unique_wells = list(
            dict.fromkeys(
                [str(w) for w in well_names if w is not None] + all_proj_wells
            )
        )
        binned_lookup: Dict[Tuple[str, float], int] = {}
        for wn, d, rf_b in zip(well_names, depths, rock_flags_binned, strict=False):
            if wn is not None and d is not None and rf_b is not None:
                binned_lookup[(str(wn), round(float(d), 4))] = int(rf_b)

        well_dfs: List[pd.DataFrame] = []
        total_well_samples = 0
        focused_well_samples = 0
        focused_min_depths: List[float] = []
        focused_max_depths: List[float] = []

        for wn in unique_wells:
            w_df = _get_merged_dataframe_sync(project_id, str(wn))
            if w_df.empty or "DEPTH" not in w_df.columns:
                continue
            w_copy, f_mask, f_info = _populate_well_zones_and_focused_mask(
                project_id=project_id,
                well_name=str(wn),
                w_df=w_df,
                req_zones=req.zones,
                req_min_depth=req.min_depth,
                req_max_depth=req.max_depth,
                propagate_focused_only=bool(req.propagate_focused_only),
                proj_obj=None,
            )
            total_well_samples += int(f_info["total_samples"])
            focused_well_samples += int(f_info["focused_samples"])
            if f_info["min_depth"] is not None:
                focused_min_depths.append(float(f_info["min_depth"]))
            if f_info["max_depth"] is not None:
                focused_max_depths.append(float(f_info["max_depth"]))

            w_copy["WELL_NAME"] = str(wn)
            w_copy["_FOCUSED_MASK"] = f_mask.to_numpy(dtype=bool)
            if req.include_non_reservoir:
                nr_mask_w = _compute_well_non_res_mask(
                    w_copy,
                    phit_cutoff=req.non_res_phit_cutoff,
                    vsh_cutoff=req.non_res_vsh_cutoff,
                    perm_cutoff=req.non_res_perm_cutoff,
                    log_poro_curve=log_poro_curve,
                )
            else:
                nr_mask_w = pd.Series(False, index=w_copy.index)
            w_copy["_NON_RES_MASK"] = nr_mask_w.to_numpy(dtype=bool)
            d_keys = [
                round(float(dv), 4) if pd.notna(dv) else -999999.0
                for dv in pd.to_numeric(w_copy["DEPTH"], errors="coerce")
            ]
            if direct_vsh_log_prop:
                from .rock_typing import _resolve_vsh_series

                w_vsh_s, _ = _resolve_vsh_series(
                    w_copy, w_copy.index, vsh_curve=req.vsh_curve
                )
                w_vsh_rf = rock_typing(
                    w_vsh_s.to_numpy(dtype=float),
                    cut_offs=cutoffs,
                    higher_is_better=higher_is_better,
                )
                w_foc_arr = w_copy["_FOCUSED_MASK"].to_numpy(dtype=bool)
                w_nr_arr = w_copy["_NON_RES_MASK"].to_numpy(dtype=bool)
                w_coal_s = pd.Series(False, index=w_copy.index, dtype=bool)
                for ccol_w in ("COAL_FLAG", "VCOAL"):
                    if ccol_w in w_copy.columns:
                        w_coal_s |= (
                            pd.to_numeric(w_copy[ccol_w], errors="coerce").fillna(0.0)
                            >= 0.5
                        )
                w_coal_arr = w_coal_s.to_numpy(dtype=bool)
                worst_vsh_bin = len(cutoffs) + 1
                for dk_i, is_f_i, is_nr_i, is_coal_i, rf_vsh_i in zip(
                    d_keys, w_foc_arr, w_nr_arr, w_coal_arr, w_vsh_rf, strict=False
                ):
                    if dk_i <= -999998.0:
                        continue
                    if req.propagate_focused_only and not is_f_i:
                        continue
                    if (str(wn), dk_i) not in binned_lookup and not np.isnan(rf_vsh_i):
                        if req.include_non_reservoir and (is_nr_i or is_coal_i):
                            v_bin = 0
                        elif is_coal_i:
                            v_bin = worst_vsh_bin
                        else:
                            v_bin = int(rf_vsh_i)
                        binned_lookup[(str(wn), dk_i)] = v_bin
                        extra_propagated_by_well.setdefault(str(wn), []).append(
                            {
                                "DEPTH": float(dk_i),
                                "ROCK_FLAG": v_bin,
                                "ROCK_FLAG_CUTOFF": v_bin,
                                "ROCK_FLAG_ML": np.nan,
                            }
                        )
            w_copy["ROCK_FLAG"] = [
                binned_lookup.get((str(wn), dk), np.nan) for dk in d_keys
            ]
            well_dfs.append(w_copy)

        if well_dfs:
            combined_df = pd.concat(well_dfs, ignore_index=True)
            focused_mask_arr = combined_df["_FOCUSED_MASK"].to_numpy(dtype=bool)
            has_explicit_filter = bool(
                req.zones or req.min_depth is not None or req.max_depth is not None
            )
            # Only fall back to all valid depth rows when no explicit zone/depth filter was requested
            if (
                req.propagate_focused_only
                and not focused_mask_arr.any()
                and not has_explicit_filter
            ):
                focused_mask_arr = (
                    pd.to_numeric(combined_df["DEPTH"], errors="coerce")
                    .notna()
                    .to_numpy(dtype=bool)
                )
                focused_well_samples = int(focused_mask_arr.sum())

            # Subset DataFrame for training/prediction on focused interval
            focused_df = (
                combined_df.loc[focused_mask_arr].reset_index(drop=True)
                if (req.propagate_focused_only or has_explicit_filter)
                else combined_df
            )
            labeled_in_focused = int(
                pd.to_numeric(focused_df["ROCK_FLAG"], errors="coerce").notna().sum()
            )
            train_df = (
                focused_df
                if (
                    has_explicit_filter
                    or not req.propagate_focused_only
                    or labeled_in_focused >= 6
                )
                else combined_df
            ).copy()

            if req.include_non_reservoir and "_NON_RES_MASK" in train_df.columns:
                rf_num = pd.to_numeric(train_df["ROCK_FLAG"], errors="coerce")
                nr_bool = train_df["_NON_RES_MASK"].to_numpy(dtype=bool)
                # Ensure any labeled row falling in non-reservoir cutoff gate is labeled 0
                train_df.loc[nr_bool & rf_num.notna(), "ROCK_FLAG"] = 0.0
                rf_num = pd.to_numeric(train_df["ROCK_FLAG"], errors="coerce")
                existing_nr_cnt = int((rf_num == 0).sum())
                unlabeled_nr_idx = train_df.index[nr_bool & rf_num.isna()].to_numpy()
                if existing_nr_cnt < 4 and len(unlabeled_nr_idx) > 0:
                    res_counts = [
                        int(c)
                        for _k_v, c in rf_num[rf_num >= 1].value_counts().items()
                        if c > 0
                    ]
                    target_nr = max(8, int(np.median(res_counts))) if res_counts else 20
                    take_n = min(len(unlabeled_nr_idx), target_nr)
                    sampled_idx = unlabeled_nr_idx[
                        np.linspace(0, len(unlabeled_nr_idx) - 1, take_n, dtype=int)
                    ]
                    train_df.loc[sampled_idx, "ROCK_FLAG"] = 0.0

            ml_lookup: Dict[
                Tuple[str, float],
                Tuple[Optional[int], Optional[float], Optional[float]],
            ] = {}

            if run_ml:
                used_saved_key = (
                    str(req.saved_model_key).strip()
                    if (req.saved_model_key and not req.train_classifier)
                    else ""
                )
                saved_model_info: Optional[Dict[str, Any]] = None

                if used_saved_key:
                    clf_res = predict_with_saved_rt_classifier(
                        train_df,
                        model_key=used_saved_key,
                        dt_matrix=req.dt_matrix,
                        dt_fluid=req.dt_fluid,
                    )
                else:
                    clf_res = train_and_validate_rock_type_classifier(
                        train_df,
                        selected_features=req.selected_features,
                        include_pef=req.include_pef,
                        include_vdl=req.include_vdl,
                        model_type=req.classifier_model,
                        test_size=req.test_size,
                        dt_matrix=req.dt_matrix,
                        dt_fluid=req.dt_fluid,
                        cache_key=f"project_{project_id}",
                    )
                    if req.save_classifier_model:
                        saved_model_info = save_cached_rt_classifier(
                            model_key=req.classifier_model_key or "",
                            model_name=req.classifier_model_name,
                            cache_key=f"project_{project_id}",
                            extra_meta={
                                "project_id": project_id,
                                "drt_method": method,
                                "cutoffs": cutoffs,
                                "data_source": data_source,
                            },
                        )
                        used_saved_key = str(saved_model_info.get("model_key") or "")

                comb_wells = train_df["WELL_NAME"].astype(str).tolist()
                comb_depths = pd.to_numeric(train_df["DEPTH"], errors="coerce").tolist()
                comb_binned = [
                    binned_lookup.get(
                        (
                            str(w_n),
                            round(float(d_v), 4) if pd.notna(d_v) else -999999.0,
                        ),
                        np.nan,
                    )
                    for w_n, d_v in zip(comb_wells, comb_depths, strict=False)
                ]
                comb_focused = (
                    train_df["_FOCUSED_MASK"].to_numpy(dtype=bool).tolist()
                    if "_FOCUSED_MASK" in train_df.columns
                    else [True] * len(comb_wells)
                )
                comb_non_res = (
                    train_df["_NON_RES_MASK"].to_numpy(dtype=bool).tolist()
                    if "_NON_RES_MASK" in train_df.columns
                    else [False] * len(comb_wells)
                )
                pred_rf_all = clf_res["predicted_rock_flags"]
                pred_conf_all = clf_res["predicted_confidence"]
                vdl_all = clf_res["vdl"]

                propagated_uncored_count = 0
                for cw, cd, cb, is_foc, is_nr, prf, pcf, vdl_v in zip(
                    comb_wells,
                    comb_depths,
                    comb_binned,
                    comb_focused,
                    comb_non_res,
                    pred_rf_all,
                    pred_conf_all,
                    vdl_all,
                    strict=False,
                ):
                    if cd is None or pd.isna(cd):
                        continue
                    if req.propagate_focused_only and not is_foc:
                        continue
                    dk = round(float(cd), 4)
                    cb_int = (
                        int(round(float(cb)))
                        if (cb is not None and not pd.isna(cb))
                        else None
                    )
                    prf_int = int(prf) if prf is not None else None
                    if req.include_non_reservoir and is_nr:
                        prf_int = 0
                        if cb_int is None:
                            cb_int = 0
                    vdl_flt = (
                        round(float(vdl_v), 4)
                        if (vdl_v is not None and not pd.isna(vdl_v))
                        else None
                    )
                    ml_lookup[(cw, dk)] = (prf_int, pcf, vdl_flt)

                    if (
                        not req.apply_classifier_propagation
                        or prop_mode == "cutoff_only"
                    ):
                        eff_rf = cb_int
                    elif prop_mode == "full_ml":
                        eff_rf = prf_int if prf_int is not None else cb_int
                    else:
                        eff_rf = cb_int if cb_int is not None else prf_int

                    if (
                        eff_rf is not None
                        or cb_int is not None
                        or prf_int is not None
                        or vdl_flt is not None
                    ):
                        log_well_names.append(cw)
                        log_depths.append(dk)
                        log_rock_flags.append(eff_rf)
                        log_rock_flags_cutoff.append(cb_int)
                        log_rock_flags_ml.append(prf_int)
                        log_vdl.append(vdl_flt)

                    was_cored = (cw, dk) in binned_lookup
                    if not was_cored and (
                        eff_rf is not None or prf_int is not None or vdl_flt is not None
                    ):
                        if prf_int is not None or eff_rf is not None:
                            propagated_uncored_count += 1
                        row_ext: Dict[str, Any] = {
                            "DEPTH": float(cd),
                            "ROCK_FLAG": (
                                int(eff_rf) if eff_rf is not None else np.nan
                            ),
                            "ROCK_FLAG_CUTOFF": (
                                int(cb_int) if cb_int is not None else np.nan
                            ),
                            "ROCK_FLAG_ML": (
                                int(prf_int) if prf_int is not None else np.nan
                            ),
                        }
                        if vdl_flt is not None:
                            row_ext["VDL"] = float(vdl_flt)
                        extra_propagated_by_well.setdefault(cw, []).append(row_ext)

                for idx_r, (wn, d) in enumerate(zip(well_names, depths, strict=False)):
                    if wn is not None and d is not None:
                        hit = ml_lookup.get((str(wn), round(float(d), 4)))
                        if hit is not None:
                            rock_flags_ml[idx_r] = hit[0]
                            rock_prob_ml[idx_r] = hit[1]
                            vdl_list[idx_r] = hit[2]

                if req.apply_classifier_propagation and prop_mode != "cutoff_only":
                    new_rock_flags: List[Optional[int]] = []
                    for rf_b, rf_m in zip(
                        rock_flags_binned, rock_flags_ml, strict=False
                    ):
                        if prop_mode == "full_ml":
                            new_rock_flags.append(rf_m if rf_m is not None else rf_b)
                        else:
                            new_rock_flags.append(rf_b if rf_b is not None else rf_m)
                    rock_flags = new_rock_flags
                else:
                    rock_flags = list(rock_flags_binned)

                comparison = compute_rock_flag_comparison(
                    log_rock_flags_cutoff,
                    log_rock_flags_ml,
                    labels=clf_res["labels"],
                )

                classifier_diag = {
                    "trained": bool(clf_res.get("trained", True)),
                    "data_source": data_source,
                    "poro_label": poro_label,
                    "perm_label": perm_label,
                    "propagated": bool(
                        req.apply_classifier_propagation and prop_mode != "cutoff_only"
                    ),
                    "propagation_mode": prop_mode,
                    "propagate_focused_only": bool(req.propagate_focused_only),
                    "focused_interval": {
                        "propagate_focused_only": bool(req.propagate_focused_only),
                        "total_well_samples": int(total_well_samples),
                        "focused_samples": int(focused_well_samples),
                        "excluded_samples": max(
                            0, int(total_well_samples - focused_well_samples)
                        ),
                        "zones": list(req.zones or []),
                        "min_depth": (
                            round(min(focused_min_depths), 2)
                            if focused_min_depths
                            else req.min_depth
                        ),
                        "max_depth": (
                            round(max(focused_max_depths), 2)
                            if focused_max_depths
                            else req.max_depth
                        ),
                    },
                    "model_type": clf_res["model_type"],
                    "saved_model_key": used_saved_key or clf_res.get("saved_model_key"),
                    "saved_model_name": (
                        saved_model_info.get("model_name")
                        if saved_model_info
                        else clf_res.get("saved_model_name")
                    ),
                    "features_used": clf_res["features_used"],
                    "labels": clf_res["labels"],
                    "contingency_table": clf_res["contingency_table"],
                    "metrics": {
                        **clf_res["metrics"],
                        "uncored_propagated_samples": int(propagated_uncored_count),
                    },
                    "class_metrics": clf_res["class_metrics"],
                    "feature_importances": clf_res["feature_importances"],
                    "comparison": comparison,
                    "models_status": get_saved_rt_classifiers_status(),
                }
            else:
                comb_wells = train_df["WELL_NAME"].astype(str).tolist()
                comb_depths = pd.to_numeric(train_df["DEPTH"], errors="coerce").tolist()
                comb_focused = (
                    train_df["_FOCUSED_MASK"].to_numpy(dtype=bool).tolist()
                    if "_FOCUSED_MASK" in train_df.columns
                    else [True] * len(comb_wells)
                )
                comb_non_res = (
                    train_df["_NON_RES_MASK"].to_numpy(dtype=bool).tolist()
                    if "_NON_RES_MASK" in train_df.columns
                    else [False] * len(comb_wells)
                )
                for cw, cd, is_foc, is_nr in zip(
                    comb_wells, comb_depths, comb_focused, comb_non_res, strict=False
                ):
                    if cd is None or pd.isna(cd):
                        continue
                    if req.propagate_focused_only and not is_foc:
                        continue
                    dk = round(float(cd), 4)
                    cb_int = binned_lookup.get((cw, dk))
                    if req.include_non_reservoir and is_nr and cb_int is None:
                        cb_int = 0
                        extra_propagated_by_well.setdefault(cw, []).append(
                            {
                                "DEPTH": float(cd),
                                "ROCK_FLAG": 0,
                                "ROCK_FLAG_CUTOFF": 0,
                                "ROCK_FLAG_ML": np.nan,
                            }
                        )
                    if cb_int is not None:
                        log_well_names.append(cw)
                        log_depths.append(dk)
                        log_rock_flags.append(cb_int)
                        log_rock_flags_cutoff.append(cb_int)
                        log_rock_flags_ml.append(None)
                        log_vdl.append(None)

            # Build full-well curve DataFrames so in-memory cache clears any stale flags outside the focused interval
            core_row_lookup: Dict[Tuple[str, float], Dict[str, Any]] = {}
            for idx_row, (wn_r, d_r, rf_r, rf_b_r, ind_val) in enumerate(
                zip(
                    well_names,
                    depths,
                    rock_flags,
                    rock_flags_binned,
                    active_list,
                    strict=False,
                )
            ):
                if wn_r is not None and d_r is not None:
                    dk_r = round(float(d_r), 4)
                    r_entry: Dict[str, Any] = {
                        "ROCK_FLAG": float(rf_r) if rf_r is not None else np.nan,
                        "ROCK_FLAG_CUTOFF": (
                            float(rf_b_r) if rf_b_r is not None else np.nan
                        ),
                    }
                    if ind_val is not None and indicator_col:
                        r_entry[indicator_col] = float(ind_val)
                    if rfn_list[idx_row] is not None and (
                        method == "lucia" or override_active
                    ):
                        r_entry["RFN"] = float(rfn_list[idx_row])
                    if phi_sec_list[idx_row] is not None:
                        r_entry["PHI_SEC"] = float(phi_sec_list[idx_row])
                    core_row_lookup[(str(wn_r), dk_r)] = r_entry

            for w_df_item in well_dfs:
                wn_str = str(w_df_item["WELL_NAME"].iloc[0])
                d_col = pd.to_numeric(w_df_item["DEPTH"], errors="coerce")
                f_col = (
                    w_df_item["_FOCUSED_MASK"].to_numpy(dtype=bool).tolist()
                    if "_FOCUSED_MASK" in w_df_item.columns
                    else [True] * len(d_col)
                )
                nr_col = (
                    w_df_item["_NON_RES_MASK"].to_numpy(dtype=bool).tolist()
                    if "_NON_RES_MASK" in w_df_item.columns
                    else [False] * len(d_col)
                )
                rf_col_vals: List[float] = []
                rf_cut_vals: List[float] = []
                rf_ml_vals: List[float] = []
                vdl_col_vals: List[float] = []
                ind_col_vals: List[float] = []
                for dv, is_f_row, is_nr_row in zip(
                    d_col.tolist(), f_col, nr_col, strict=False
                ):
                    if dv is None or pd.isna(dv):
                        rf_col_vals.append(np.nan)
                        rf_cut_vals.append(np.nan)
                        rf_ml_vals.append(np.nan)
                        vdl_col_vals.append(np.nan)
                        ind_col_vals.append(np.nan)
                        continue
                    dk = round(float(dv), 4)
                    c_hit = core_row_lookup.get((wn_str, dk))
                    m_hit = ml_lookup.get((wn_str, dk))
                    b_hit = binned_lookup.get((wn_str, dk))
                    cb_v = (
                        c_hit["ROCK_FLAG_CUTOFF"]
                        if c_hit
                        else (float(b_hit) if b_hit is not None else np.nan)
                    )
                    if (
                        req.include_non_reservoir
                        and is_nr_row
                        and (not req.propagate_focused_only or is_f_row)
                        and np.isnan(cb_v)
                    ):
                        cb_v = 0.0
                    ml_v = (
                        float(m_hit[0]) if (m_hit and m_hit[0] is not None) else np.nan
                    )
                    vdl_v = (
                        float(m_hit[2]) if (m_hit and m_hit[2] is not None) else np.nan
                    )
                    if (
                        not req.apply_classifier_propagation
                        or prop_mode == "cutoff_only"
                    ):
                        act_v = cb_v
                    elif prop_mode == "full_ml":
                        act_v = ml_v if not np.isnan(ml_v) else cb_v
                    else:
                        act_v = cb_v if not np.isnan(cb_v) else ml_v
                    rf_col_vals.append(act_v)
                    rf_cut_vals.append(cb_v)
                    rf_ml_vals.append(ml_v)
                    vdl_col_vals.append(vdl_v)
                    ind_col_vals.append(
                        c_hit.get(indicator_col, np.nan)
                        if (c_hit and indicator_col)
                        else np.nan
                    )

                upd_cols: Dict[str, Any] = {
                    "DEPTH": w_df_item["DEPTH"].to_numpy(),
                    "ROCK_FLAG": rf_col_vals,
                    "ROCK_FLAG_CUTOFF": rf_cut_vals,
                    "ROCK_FLAG_ML": rf_ml_vals,
                    "VDL": vdl_col_vals,
                }
                if indicator_col:
                    upd_cols[indicator_col] = ind_col_vals
                upd_w_df = pd.DataFrame(upd_cols)
                well_full_updates[wn_str] = upd_w_df

    by_well: Dict[str, List[Dict[str, Any]]] = {}
    for idx_row, (wn, d, rf, rf_b, ind_val) in enumerate(
        zip(
            well_names, depths, rock_flags, rock_flags_binned, active_list, strict=False
        )
    ):
        if (rf is not None or rf_b is not None) and d is not None:
            row_dict: Dict[str, Any] = {
                "DEPTH": d,
                "ROCK_FLAG": rf if rf is not None else np.nan,
                "ROCK_FLAG_CUTOFF": rf_b if rf_b is not None else np.nan,
            }
            if ind_val is not None and indicator_col:
                row_dict[indicator_col] = ind_val
            if rfn_list[idx_row] is not None and (method == "lucia" or override_active):
                row_dict["RFN"] = rfn_list[idx_row]
            if phi_sec_list[idx_row] is not None:
                row_dict["PHI_SEC"] = phi_sec_list[idx_row]
            if rock_flags_ml[idx_row] is not None:
                row_dict["ROCK_FLAG_ML"] = rock_flags_ml[idx_row]
            if vdl_list[idx_row] is not None:
                row_dict["VDL"] = vdl_list[idx_row]
            by_well.setdefault(wn, []).append(row_dict)

    for wn, ext_rows in extra_propagated_by_well.items():
        by_well.setdefault(wn, []).extend(ext_rows)

    if well_full_updates:
        for wn, full_df in well_full_updates.items():
            _update_in_memory_well_cache(project_id, wn, full_df)
    else:
        for wn, rows in by_well.items():
            _update_in_memory_well_cache(project_id, wn, pd.DataFrame(rows))

    saved_wells = 0
    if req.save:
        if well_full_updates:
            for wn, full_df in well_full_updates.items():
                _save_curves_to_well(project_id, wn, full_df)
            saved_wells = len(well_full_updates)
        else:
            for wn, rows in by_well.items():
                _save_curves_to_well(project_id, wn, pd.DataFrame(rows))
            saved_wells = len(by_well)

    flag_counts: Dict[str, int] = {}
    for rf in rock_flags:
        if rf is not None:
            key = str(rf)
            flag_counts[key] = flag_counts.get(key, 0) + 1
    if (
        req.apply_classifier_propagation and prop_mode != "cutoff_only"
    ) or direct_vsh_log_prop:
        for ext_rows in extra_propagated_by_well.values():
            for r_ext in ext_rows:
                rf_e = r_ext.get("ROCK_FLAG")
                if rf_e is not None and not pd.isna(rf_e):
                    key = str(int(rf_e))
                    flag_counts[key] = flag_counts.get(key, 0) + 1

    active_diag = lorenz_res if cutoff_method == "lorenz" else gmm_res
    optimal_k = int(active_diag.get("optimal_k", len(cutoffs) + 1))
    phi_k_sep = compute_phi_k_separation_metrics(phit_arr, perm_arr, rock_flags)

    litho_endpoints_out = (
        dict(raw_fzi_data["litho_endpoints"])
        if isinstance(raw_fzi_data.get("litho_endpoints"), dict)
        else None
    )
    for wn_chk in dict.fromkeys(well_names):
        eph_cfg = _ephemeral_well_configs.get((project_id, str(wn_chk)))
        if isinstance(eph_cfg, dict) and (
            eph_cfg.get("dry_sand_point") or eph_cfg.get("dry_clay_point")
        ):
            base_ep = dict(litho_endpoints_out or {})
            if eph_cfg.get("litho_model_key"):
                base_ep["model"] = str(eph_cfg["litho_model_key"]).lower()
            for ep_k in (
                "dry_sand_point",
                "dry_silt_point",
                "dry_clay_point",
                "fluid_point",
                "silt_line_angle",
                "use_hc_corrected",
            ):
                if eph_cfg.get(ep_k) is not None:
                    base_ep[ep_k] = eph_cfg[ep_k]
            litho_endpoints_out = base_ep
            break

    return {
        "project_id": project_id,
        "data_source": data_source,
        "log_poro_curve": log_poro_curve,
        "poro_label": poro_label,
        "perm_label": perm_label,
        "vsh_label": vsh_label,
        "method": method,
        "cutoffs": cutoffs,
        "cutoff_method": cutoff_method,
        "auto_k": req.auto_k,
        "optimal_k": optimal_k,
        "selected_k": len(cutoffs) + 1,
        "higher_is_better": higher_is_better,
        "flag_counts": flag_counts,
        "rock_type_counts": flag_counts,
        "saved": req.save,
        "saved_wells": saved_wells,
        "diagnostics": {
            "data_source": data_source,
            "log_poro_curve": log_poro_curve,
            "poro_label": poro_label,
            "perm_label": perm_label,
            "optimal_k": optimal_k,
            "selected_k": len(cutoffs) + 1,
            "cutoff_method": cutoff_method,
            "k_scores": active_diag.get("k_scores", []),
            "gmm": {
                "optimal_k": gmm_res.get("optimal_k"),
                "cutoffs": gmm_res.get("cutoffs", []),
                "criterion": gmm_res.get("criterion", req.gmm_criterion),
                "k_scores": gmm_res.get("k_scores", []),
                "components": gmm_res.get("components", []),
                "distribution": gmm_res.get("distribution", {}),
            },
            "lorenz": {
                "optimal_k": lorenz_res.get("optimal_k"),
                "cutoffs": lorenz_res.get("cutoffs", []),
                "lorenz_coeff": lorenz_res.get("lorenz_coeff", 0.0),
                "lorenz_curve": lorenz_res.get("lorenz_curve", {}),
                "inflection_points": lorenz_res.get("inflection_points", []),
                "k_scores": lorenz_res.get("k_scores", []),
            },
            "carbonate": {
                "has_sonic_data": has_valid_phi_sec or has_sonic,
                "sonic_wells": sonic_wells,
                "vuggy_count": int(carb_res["vuggy_count"]),
                "override_count": int(carb_res["override_count"])
                if override_active
                else 0,
                "phi_sec_cutoff": float(req.phi_sec_cutoff),
                "mean_phi_sec": (
                    round(float(np.nanmean(phi_sec_arr)), 4)
                    if has_valid_phi_sec
                    else None
                ),
                "max_phi_sec": (
                    round(float(np.nanmax(phi_sec_arr)), 4)
                    if has_valid_phi_sec
                    else None
                ),
                "use_interparticle_porosity": bool(req.use_interparticle_porosity),
                "lucia_vuggy_override": bool(req.lucia_vuggy_override),
                "lucia_cutoffs": sorted(float(c) for c in req.lucia_cutoffs),
            },
            "non_reservoir": {
                "enabled": bool(req.include_non_reservoir),
                "phit_cutoff": float(req.non_res_phit_cutoff),
                "vsh_cutoff": float(req.non_res_vsh_cutoff),
                "perm_cutoff": float(req.non_res_perm_cutoff),
                "sample_count": int(non_res_sample_mask.sum()),
            },
            "phi_k_separation": phi_k_sep,
            "vsh_label": vsh_label,
            "direct_vsh_log_propagated": direct_vsh_log_prop,
            "classifier": classifier_diag,
            "models_status": get_saved_rt_classifiers_status(),
        },
        "data": {
            "data_source": data_source,
            "log_poro_curve": log_poro_curve,
            "poro_label": poro_label,
            "perm_label": perm_label,
            "vsh_label": vsh_label,
            "litho_endpoints": litho_endpoints_out,
            "well_names": well_names,
            "depths": depths,
            "zones": zones,
            "phit": fzi_data["phit"],
            "perm": fzi_data["perm"],
            "vsh": vsh_list,
            "nphi": nphi_list,
            "rhob": rhob_list,
            "phis": phis_list,
            "phi_sec": phi_sec_list,
            "phi_ip": phi_ip_list,
            "vuggy_flags": vuggy_flags,
            "vdl": vdl_list,
            "fzi": fzi_list,
            "r35": r35_list,
            "rfn": rfn_list,
            "drt_value": active_list,
            "rock_flags": rock_flags,
            "rock_flags_cutoff": rock_flags_binned,
            "rock_flags_binned": rock_flags_binned,
            "rock_flags_ml": rock_flags_ml,
            "rock_prob_ml": rock_prob_ml,
            "log_well_names": log_well_names,
            "log_depths": log_depths,
            "log_rock_flags": log_rock_flags,
            "log_rock_flags_cutoff": log_rock_flags_cutoff,
            "log_rock_flags_ml": log_rock_flags_ml,
            "log_vdl": log_vdl,
        },
    }


@router.post(
    "/perm_transform/compute",
    summary="Fit poro-perm curves per ROCK_FLAG and compute/save PERM_TRANS across project wells",
)
def workspace_perm_transform_compute(
    project_id: int, req: WorkspacePermTransformRequest
) -> Dict[str, Any]:
    """Fit univariate or multivariate log-linear permeability transforms per ROCK_FLAG and optionally save PERM_TRANS."""
    try:
        data_source = (
            "log" if str(req.data_source or "core").strip().lower() == "log" else "core"
        )
        log_poro_curve = (
            "PHIT"
            if str(req.log_poro_curve or "PHIE").strip().upper() == "PHIT"
            else "PHIE"
        )
        vsh_curve = str(req.vsh_curve or "auto").strip() or "auto"
        constrain_physical = bool(req.constrain_physical)
        eq_raw_req = str(req.equation_type or "power_law").strip().lower()
        is_cloud_transform = eq_raw_req in (
            "cloud_transform",
            "cloud",
            "geostat",
            "pfield",
        )
        pred_alias = {
            "VSH": "VSHALE",
            "VSHALE": "VSHALE",
            "VCLAY": "VSHALE",
            "VCL": "VSHALE",
            "SWIRR": "SWIRR",
            "SWI": "SWIRR",
            "SW_IRR": "SWIRR",
            "SWIR": "SWIRR",
            "DT": "DT",
            "DTC": "DT",
            "DTCO": "DT",
            "AC": "DT",
            "DT4P": "DT",
        }
        raw_extra_preds = (
            set()
            if is_cloud_transform
            else {
                pred_alias.get(str(p or "").strip().upper(), "")
                for p in (req.extra_predictors or [])
            }
        )
        extra_predictors = [
            p for p in MULTIVARIATE_PREDICTOR_ORDER if p in raw_extra_preds
        ]
        is_multivariate = (not is_cloud_transform) and len(extra_predictors) > 0

        raw_fzi_pt = _compute_fzi_data_sync(
            project_id,
            data_source=data_source,
            vsh_curve=vsh_curve,
            log_poro_curve=log_poro_curve,
        )
        poro_label = (
            log_poro_curve
            if is_multivariate
            else (
                "CPORE"
                if data_source == "core"
                else str(raw_fzi_pt.get("poro_label") or log_poro_curve)
            )
        )
        perm_label = "CPERM" if data_source == "core" else "PERM"
        vsh_label_resolved = str(raw_fzi_pt.get("vsh_label") or "VSHALE")
        fzi_data = _filter_fzi_data_by_wells(raw_fzi_pt, req.well_names)
        allowed_z_pt = (
            {str(z).strip() for z in req.zones if str(z).strip()}
            if req.zones
            else set()
        )
        if req.zones or req.min_depth is not None or req.max_depth is not None:
            w_arr_pt = fzi_data.get("well_names") or []
            d_arr_pt = fzi_data.get("depths") or []
            z_arr_pt = fzi_data.get("zones") or []
            keep_idx_pt: List[int] = []
            for idx_pt, (dv_pt, zv_pt) in enumerate(
                zip(d_arr_pt, z_arr_pt, strict=False)
            ):
                if dv_pt is None:
                    continue
                d_flt_pt = float(dv_pt)
                if req.min_depth is not None and d_flt_pt < float(req.min_depth):
                    continue
                if req.max_depth is not None and d_flt_pt > float(req.max_depth):
                    continue
                if allowed_z_pt and str(zv_pt or "Unknown").strip() not in allowed_z_pt:
                    continue
                keep_idx_pt.append(idx_pt)
            filtered_fzi_pt: Dict[str, Any] = {}
            for k_pt, arr_pt in fzi_data.items():
                if isinstance(arr_pt, list) and len(arr_pt) == len(w_arr_pt):
                    filtered_fzi_pt[k_pt] = [arr_pt[i] for i in keep_idx_pt]
                else:
                    filtered_fzi_pt[k_pt] = arr_pt
            fzi_data = filtered_fzi_pt

        # Resolve target wells and preload per-well log predictors once (used for both
        # multivariate fitting—including CPERM vs log at core depths—and continuous prediction).
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                all_proj_wells = [str(w) for w in proj.get_well_names()]
        except Exception:
            all_proj_wells = []
        if req.well_names:
            allowed_set = {str(w) for w in req.well_names}
            all_proj_wells = [w for w in all_proj_wells if w in allowed_set]
        fzi_well_names_raw = fzi_data.get("well_names") or []
        target_wells = list(
            dict.fromkeys(
                all_proj_wells + [str(w) for w in fzi_well_names_raw if w is not None]
            )
        )

        log_poro_order = (
            ("PHIT", "PHIE", "POROSITY", "POR")
            if log_poro_curve == "PHIT"
            else ("PHIE", "PHIT", "POROSITY", "POR")
        )

        def _resolve_log_poro_series(df_w: pd.DataFrame) -> pd.Series:
            out_s = pd.Series(np.nan, index=df_w.index, dtype=float)
            primary_col: Optional[str] = None
            for pcol in log_poro_order:
                if pcol in df_w.columns:
                    ps = pd.to_numeric(df_w[pcol], errors="coerce")
                    if ps.notna().any():
                        if float(ps.dropna().median()) > 1.0:
                            ps = ps / 100.0
                        ps_pos = ps.where(ps > 0, np.nan)
                        if primary_col is None:
                            primary_col = pcol
                            out_s = ps_pos
                        elif not (
                            (primary_col == "PHIE" and pcol == "PHIT")
                            or (primary_col == "PHIT" and pcol == "PHIE")
                        ):
                            out_s = out_s.combine_first(ps_pos)
            return out_s

        def _resolve_swirr_series(df_w: pd.DataFrame) -> Tuple[pd.Series, str]:
            for scol in ("SWIRR", "SWI", "SW_IRR", "SWIR"):
                if scol in df_w.columns:
                    ss = pd.to_numeric(df_w[scol], errors="coerce")
                    valid_s = ss.dropna()
                    valid_pos = valid_s[valid_s > 0]
                    if not valid_pos.empty:
                        if float(valid_pos.quantile(0.98)) > 1.5:
                            ss = ss / 100.0
                        ss = ss.where(ss > 0, np.nan).clip(1e-3, 1.0)
                        return ss, scol
            return pd.Series(np.nan, index=df_w.index, dtype=float), "SWIRR"

        def _resolve_dt_series(df_w: pd.DataFrame) -> Tuple[pd.Series, str]:
            for dcol in ("DT", "DTC", "DTCO", "AC", "DT4P"):
                if dcol in df_w.columns:
                    ds = pd.to_numeric(df_w[dcol], errors="coerce")
                    valid_pos = ds.dropna()
                    valid_pos = valid_pos[valid_pos > 0]
                    if not valid_pos.empty:
                        ds = ds.where(ds > 0, np.nan)
                        if float(valid_pos.median()) > 135.0:
                            ds = ds / 3.28084
                        return ds, dcol
            return pd.Series(np.nan, index=df_w.index, dtype=float), "DT"

        predictor_labels: Dict[str, str] = {
            "VSHALE": vsh_label_resolved,
            "SWIRR": "SWIRR",
            "DT": "DT",
        }
        well_resolved_cache: List[Tuple[str, Dict[str, Any]]] = []
        log_pred_lookup: Dict[
            Tuple[str, float],
            Tuple[Optional[float], Optional[float], Optional[float], Optional[float]],
        ] = {}

        rf_src = str(req.rock_flag_source or "").strip().lower()
        for wn in target_wells:
            w_df = _get_merged_dataframe_sync(project_id, str(wn))
            if w_df.empty or "DEPTH" not in w_df.columns:
                continue

            d_series = pd.to_numeric(w_df["DEPTH"], errors="coerce")
            phit_s = _resolve_log_poro_series(w_df)
            if phit_s.isna().all():
                if "RHOB" in w_df.columns and w_df["RHOB"].notna().any():
                    rhob_s = pd.to_numeric(w_df["RHOB"], errors="coerce")
                    est_phit = ((2.65 - rhob_s) / (2.65 - 1.0)).clip(0.001, 0.45)
                    if "NPHI" in w_df.columns and w_df["NPHI"].notna().any():
                        nphi_s = pd.to_numeric(w_df["NPHI"], errors="coerce").clip(
                            0.001, 0.6
                        )
                        est_phit = ((est_phit + nphi_s) / 2.0).clip(0.001, 0.45)
                    phit_s = est_phit
                elif "NPHI" in w_df.columns and w_df["NPHI"].notna().any():
                    phit_s = pd.to_numeric(w_df["NPHI"], errors="coerce").clip(
                        0.001, 0.45
                    )
                for ccol in ("CPORE", "CORE_POR"):
                    if ccol in w_df.columns:
                        phit_s = phit_s.combine_first(
                            pd.to_numeric(w_df[ccol], errors="coerce")
                        )

            vsh_s, vsh_lbl_w = _resolve_vsh_series(
                w_df, w_df.index, vsh_curve=vsh_curve
            )
            if vsh_s.notna().any():
                predictor_labels["VSHALE"] = vsh_lbl_w
                vsh_label_resolved = vsh_lbl_w
            swirr_s, swirr_lbl_w = _resolve_swirr_series(w_df)
            if swirr_s.notna().any():
                predictor_labels["SWIRR"] = swirr_lbl_w
            dt_s, dt_lbl_w = _resolve_dt_series(w_df)
            if dt_s.notna().any():
                predictor_labels["DT"] = dt_lbl_w

            # Raw measured core curves (CPORE / CPERM), resolved independently of the
            # fitting data source so the Core Parity calibration can pair core K with
            # PERM_TRANS even when the transform is fitted on calculated logs.
            core_phit_s = pd.Series(np.nan, index=w_df.index, dtype=float)
            core_perm_s = pd.Series(np.nan, index=w_df.index, dtype=float)
            for pcol in ("CPORE", "CORE_POR"):
                if pcol in w_df.columns:
                    ps = pd.to_numeric(w_df[pcol], errors="coerce")
                    core_phit_s = core_phit_s.combine_first(ps.where(ps > 0, np.nan))
            if core_phit_s.notna().any() and float(core_phit_s.median()) > 1.0:
                core_phit_s = core_phit_s / 100.0
            for kcol in ("CPERM", "CORE_PERM"):
                if kcol in w_df.columns:
                    ks = pd.to_numeric(w_df[kcol], errors="coerce")
                    core_perm_s = core_perm_s.combine_first(ks.where(ks > 0, np.nan))

            # Resolve crossplot & R^2 porosity/permeability according to data_source & mode.
            # In multivariate core mode, CPERM is fitted against continuous log PHIE/PHIT (+ extra logs)
            # at core depths, so scatter_phit_s carries log porosity at core-perm rows.
            scatter_phit_s = pd.Series(np.nan, index=w_df.index, dtype=float)
            scatter_perm_s = pd.Series(np.nan, index=w_df.index, dtype=float)
            if data_source == "core":
                scatter_perm_s = core_perm_s.copy()
                if is_multivariate:
                    scatter_phit_s = phit_s.where(core_perm_s.notna(), np.nan)
                else:
                    scatter_phit_s = core_phit_s.copy()
            else:
                scatter_phit_s = _resolve_log_poro_series(w_df)
                for kcol in ("PERM", "KLOGH", "PERMEABILITY", "K", "PERM_TRANS"):
                    if kcol in w_df.columns:
                        ks = pd.to_numeric(w_df[kcol], errors="coerce")
                        ks = ks.where(ks > 0, np.nan)
                        scatter_perm_s = scatter_perm_s.combine_first(ks)

            # Resolve ROCK_FLAG according to rock_flag_source ('cutoff_only', 'fill_missing', 'full_ml') or active ROCK_FLAG
            rf_s = pd.Series(np.nan, index=w_df.index, dtype=float)
            if rf_src == "cutoff_only":
                for rcol in ("ROCK_FLAG_CUTOFF", "ROCK_FLAG", "DRT"):
                    if rcol in w_df.columns:
                        rs = pd.to_numeric(w_df[rcol], errors="coerce")
                        rs = rs.where(rs >= 0, np.nan)
                        rf_s = rf_s.combine_first(rs)
                        break
            elif rf_src == "full_ml":
                for rcol in ("ROCK_FLAG_ML", "ROCK_FLAG", "ROCK_FLAG_CUTOFF", "DRT"):
                    if rcol in w_df.columns:
                        rs = pd.to_numeric(w_df[rcol], errors="coerce")
                        rs = rs.where(rs >= 0, np.nan)
                        rf_s = rf_s.combine_first(rs)
            elif "ROCK_FLAG" in w_df.columns and rf_src != "fill_missing":
                rs = pd.to_numeric(w_df["ROCK_FLAG"], errors="coerce")
                rf_s = rs.where(rs >= 0, np.nan)
            else:
                for rcol in ("ROCK_FLAG", "ROCK_FLAG_CUTOFF", "ROCK_FLAG_ML", "DRT"):
                    if rcol in w_df.columns:
                        rs = pd.to_numeric(w_df[rcol], errors="coerce")
                        rs = rs.where(rs >= 0, np.nan)
                        rf_s = rf_s.combine_first(rs)

            zone_vals = (
                w_df["ZONES"].fillna("Unknown").astype(str).tolist()
                if "ZONES" in w_df.columns
                else ["Unknown"] * len(w_df)
            )
            coal_s = (
                pd.to_numeric(w_df["COAL_FLAG"], errors="coerce").fillna(0).astype(int)
                if "COAL_FLAG" in w_df.columns
                else pd.Series(0, index=w_df.index, dtype=int)
            )

            for d_v, p_v, v_v, s_v, dt_v in zip(
                d_series.tolist(),
                phit_s.tolist(),
                vsh_s.tolist(),
                swirr_s.tolist(),
                dt_s.tolist(),
                strict=False,
            ):
                if d_v is None or pd.isna(d_v):
                    continue
                dk_w = round(float(d_v), 4)
                p_clean = (
                    float(p_v)
                    if (
                        p_v is not None
                        and not pd.isna(p_v)
                        and math.isfinite(float(p_v))
                        and float(p_v) > 0
                    )
                    else None
                )
                v_clean = (
                    float(v_v)
                    if (
                        v_v is not None
                        and not pd.isna(v_v)
                        and math.isfinite(float(v_v))
                    )
                    else None
                )
                s_clean = (
                    float(s_v)
                    if (
                        s_v is not None
                        and not pd.isna(s_v)
                        and math.isfinite(float(s_v))
                        and float(s_v) > 0
                    )
                    else None
                )
                dt_clean = (
                    float(dt_v)
                    if (
                        dt_v is not None
                        and not pd.isna(dt_v)
                        and math.isfinite(float(dt_v))
                        and float(dt_v) > 0
                    )
                    else None
                )
                log_pred_lookup[(str(wn), dk_w)] = (p_clean, v_clean, s_clean, dt_clean)

            well_resolved_cache.append(
                (
                    str(wn),
                    {
                        "d_series": d_series,
                        "phit_s": phit_s,
                        "vsh_s": vsh_s,
                        "swirr_s": swirr_s,
                        "dt_s": dt_s,
                        "scatter_phit_s": scatter_phit_s,
                        "scatter_perm_s": scatter_perm_s,
                        "core_phit_s": core_phit_s,
                        "core_perm_s": core_perm_s,
                        "rf_s": rf_s,
                        "zone_vals": zone_vals,
                        "coal_s": coal_s,
                    },
                )
            )

        phit_list_fit = list(fzi_data["phit"])
        perm_list_fit = list(fzi_data["perm"])
        rock_flags = list(fzi_data["rock_flags"])
        well_names = list(fzi_data["well_names"])
        depths = list(fzi_data["depths"])
        zones = list(fzi_data.get("zones") or [None] * len(depths))
        coal_list_fit = list(fzi_data.get("coal_flags") or [0] * len(phit_list_fit))
        vsh_fzi_list = list(fzi_data.get("vsh") or [None] * len(phit_list_fit))

        # In multivariate core mode, also include core rows that have CPERM + log porosity even
        # when CPORE was absent, and replace CPORE with continuous log porosity at core depths.
        if is_multivariate and data_source == "core":
            seen_core_keys = {
                (str(w), round(float(d), 4))
                for w, d in zip(well_names, depths, strict=False)
                if w is not None and d is not None
            }
            for wn_w, wd in well_resolved_cache:
                for d_v, k_v, p_v, rf_v, z_v, c_v, v_v in zip(
                    wd["d_series"].tolist(),
                    wd["core_perm_s"].tolist(),
                    wd["phit_s"].tolist(),
                    wd["rf_s"].tolist(),
                    wd["zone_vals"],
                    wd["coal_s"].tolist(),
                    wd["vsh_s"].tolist(),
                    strict=False,
                ):
                    if (
                        d_v is None
                        or pd.isna(d_v)
                        or k_v is None
                        or pd.isna(k_v)
                        or float(k_v) <= 0
                    ):
                        continue
                    d_flt = float(d_v)
                    if req.min_depth is not None and d_flt < float(req.min_depth):
                        continue
                    if req.max_depth is not None and d_flt > float(req.max_depth):
                        continue
                    if (
                        allowed_z_pt
                        and str(z_v or "Unknown").strip() not in allowed_z_pt
                    ):
                        continue
                    key_wd = (wn_w, round(d_flt, 4))
                    if key_wd in seen_core_keys:
                        continue
                    if p_v is None or pd.isna(p_v) or float(p_v) <= 0:
                        continue
                    seen_core_keys.add(key_wd)
                    well_names.append(wn_w)
                    depths.append(d_flt)
                    zones.append(z_v)
                    phit_list_fit.append(float(p_v))
                    perm_list_fit.append(float(k_v))
                    rock_flags.append(
                        int(round(float(rf_v)))
                        if (rf_v is not None and not pd.isna(rf_v) and float(rf_v) >= 0)
                        else None
                    )
                    coal_list_fit.append(int(c_v) if c_v is not None else 0)
                    vsh_fzi_list.append(
                        float(v_v)
                        if (
                            v_v is not None
                            and not pd.isna(v_v)
                            and math.isfinite(float(v_v))
                        )
                        else None
                    )

        # Build aligned fitting arrays: when multivariate + core, substitute log PHIE/PHIT at core depths.
        fit_phit_vals: List[float] = []
        fit_vsh_vals: List[float] = []
        fit_swirr_vals: List[float] = []
        fit_dt_vals: List[float] = []
        for wn_f, d_f, p_f, v_f in zip(
            well_names, depths, phit_list_fit, vsh_fzi_list, strict=False
        ):
            lk = (
                log_pred_lookup.get((str(wn_f), round(float(d_f), 4)))
                if (wn_f is not None and d_f is not None)
                else None
            )
            if is_multivariate and data_source == "core":
                p_use = lk[0] if (lk and lk[0] is not None) else np.nan
            else:
                p_use = (
                    float(p_f)
                    if (p_f is not None and math.isfinite(float(p_f)))
                    else np.nan
                )
            v_use = (
                lk[1]
                if (lk and lk[1] is not None)
                else (
                    float(v_f)
                    if (v_f is not None and math.isfinite(float(v_f)))
                    else np.nan
                )
            )
            s_use = lk[2] if (lk and lk[2] is not None) else np.nan
            dt_use = lk[3] if (lk and lk[3] is not None) else np.nan
            fit_phit_vals.append(float(p_use))
            fit_vsh_vals.append(float(v_use))
            fit_swirr_vals.append(float(s_use))
            fit_dt_vals.append(float(dt_use))

        phit_arr = np.asarray(fit_phit_vals, dtype=float)
        perm_arr = np.asarray(perm_list_fit, dtype=float)
        fit_extra_arrays: Dict[str, np.ndarray] = {
            "VSHALE": np.asarray(fit_vsh_vals, dtype=float),
            "SWIRR": np.asarray(fit_swirr_vals, dtype=float),
            "DT": np.asarray(fit_dt_vals, dtype=float),
        }

        has_existing_zero = any(rf is not None and int(rf) == 0 for rf in rock_flags)
        use_non_res = bool(req.include_non_reservoir or has_existing_zero)
        sorted_cuts = sorted(float(c) for c in req.cutoffs)
        worst_bin_val = len(sorted_cuts) + 1
        coal_arr_pt = (
            np.asarray(
                [int(v) if v is not None else 0 for v in coal_list_fit], dtype=int
            )
            if len(coal_list_fit) == len(phit_arr)
            else np.zeros_like(phit_arr, dtype=int)
        )

        if not all(rf is not None for rf in rock_flags) and len(phit_arr) > 0:
            valid_mask = (
                np.isfinite(phit_arr)
                & (phit_arr > 0)
                & (phit_arr < 1.0)
                & np.isfinite(perm_arr)
                & (perm_arr > 0)
            )
            vsh_arr_pt = fit_extra_arrays["VSHALE"]
            ind_arr = np.full_like(phit_arr, np.nan, dtype=float)
            if np.any(valid_mask):
                ind_vals, hib, _ = _eval_drt_indicator_scalar_or_array(
                    phit_arr[valid_mask],
                    perm_arr[valid_mask],
                    req.method,
                    vsh=vsh_arr_pt[valid_mask],
                )
                ind_arr[valid_mask] = ind_vals
            else:
                hib = True
            rf_arr = np.asarray(
                rock_typing(
                    ind_arr,
                    cut_offs=sorted_cuts,
                    higher_is_better=hib,
                ),
                dtype=float,
            )
            if use_non_res:
                nr_fallback = valid_mask & (
                    (rf_arr >= float(worst_bin_val))
                    | (phit_arr <= float(req.non_res_phit_cutoff))
                    | (perm_arr <= float(req.non_res_perm_cutoff))
                    | (coal_arr_pt >= 1)
                )
                rf_arr = np.where(nr_fallback, 0.0, rf_arr)
            rock_flags = [
                rf_existing
                if rf_existing is not None
                else (int(rf_calc) if not np.isnan(rf_calc) else None)
                for rf_existing, rf_calc in zip(rock_flags, rf_arr, strict=False)
            ]

        if use_non_res and len(phit_arr) > 0:
            rock_flags = [
                0
                if (
                    rf_v is not None
                    and (
                        int(rf_v) >= worst_bin_val
                        or (np.isfinite(p_v) and p_v <= float(req.non_res_phit_cutoff))
                        or (np.isfinite(k_v) and k_v <= float(req.non_res_perm_cutoff))
                        or int(c_v) >= 1
                    )
                )
                else rf_v
                for rf_v, p_v, k_v, c_v in zip(
                    rock_flags, phit_arr, perm_arr, coal_arr_pt, strict=False
                )
            ]

        fit_scope = (
            "global"
            if str(req.fit_scope or "per_rt").strip().lower() == "global"
            else "per_rt"
        )
        if is_cloud_transform:
            equation_type = "cloud_transform"
        elif eq_raw_req in ("semilog_exp", "semilog", "exponential"):
            equation_type = "semilog_exp"
        else:
            equation_type = "power_law"

        def _extract_custom_extra_coeffs(
            custom_entry: Dict[str, Any],
        ) -> Dict[str, float]:
            out_c: Dict[str, float] = dict.fromkeys(extra_predictors, 0.0)
            raw_ec = custom_entry.get("extra_coeffs")
            if isinstance(raw_ec, dict):
                for p in extra_predictors:
                    if p in raw_ec and raw_ec[p] is not None:
                        try:
                            val_c = float(raw_ec[p])
                            if math.isfinite(val_c):
                                out_c[p] = val_c
                        except (TypeError, ValueError):
                            pass
            if "VSHALE" in out_c and (
                not isinstance(raw_ec, dict) or "VSHALE" not in raw_ec
            ):
                c_direct = custom_entry.get("c")
                if c_direct is not None:
                    try:
                        val_c = float(c_direct)
                        if math.isfinite(val_c):
                            out_c["VSHALE"] = val_c
                    except (TypeError, ValueError):
                        pass
            return out_c

        def _eval_perm_eq(
            p_val: float,
            a_c: float,
            b_c: float,
            extra_vals_row: Optional[Dict[str, Optional[float]]] = None,
            extra_coeffs_map: Optional[Dict[str, float]] = None,
        ) -> Optional[float]:
            if not is_multivariate or not extra_coeffs_map:
                if equation_type == "semilog_exp":
                    exp_arg = max(-20.0, min(20.0, b_c * float(p_val)))
                    return a_c * (10.0**exp_arg)
                return a_c * (float(p_val) ** b_c)

            # For multivariate evaluation, every predictor with a non-zero coefficient must be valid
            row_clean: Dict[str, float] = {}
            for p_name in extra_predictors:
                c_p = float(extra_coeffs_map.get(p_name, 0.0))
                if not math.isfinite(c_p) or c_p == 0.0:
                    continue
                v_p = extra_vals_row.get(p_name) if extra_vals_row else None
                if v_p is None or not math.isfinite(float(v_p)):
                    return None
                if p_name in ("SWIRR", "DT") and float(v_p) <= 0:
                    return None
                row_clean[p_name] = float(v_p)

            val_k = eval_multivariate_poroperm(
                float(p_val),
                a_c,
                b_c,
                equation_type=equation_type,
                extra_values=row_clean,
                extra_coeffs=extra_coeffs_map,
            )
            return float(val_k) if math.isfinite(float(val_k)) else None

        def _eval_perm_arr(
            p_sub: np.ndarray,
            a_c: float,
            b_c: float,
            extra_sub: Optional[Dict[str, np.ndarray]] = None,
            extra_coeffs_map: Optional[Dict[str, float]] = None,
        ) -> np.ndarray:
            if is_multivariate and extra_coeffs_map:
                return eval_multivariate_poroperm(
                    p_sub,
                    a_c,
                    b_c,
                    equation_type=equation_type,
                    extra_values=extra_sub,
                    extra_coeffs=extra_coeffs_map,
                )
            if equation_type == "semilog_exp":
                return a_c * (10.0 ** np.clip(b_c * p_sub, -20.0, 20.0))
            return a_c * (np.clip(p_sub, 1e-6, None) ** b_c)

        def _fit_poroperm_subset(
            mask_sub: np.ndarray,
            custom_entry: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            eff_mask = mask_sub.copy()
            if is_multivariate:
                for p_name in extra_predictors:
                    arr_p = fit_extra_arrays[p_name]
                    eff_mask = eff_mask & np.isfinite(arr_p)
                    if p_name in ("SWIRR", "DT"):
                        eff_mask = eff_mask & (arr_p > 0)

            count_n = int(eff_mask.sum())
            p_sub = phit_arr[eff_mask]
            k_sub = perm_arr[eff_mask]
            extra_sub = (
                {
                    p_name: fit_extra_arrays[p_name][eff_mask]
                    for p_name in extra_predictors
                }
                if is_multivariate
                else {}
            )

            if is_multivariate:
                if (
                    custom_entry is not None
                    and "a" in custom_entry
                    and "b" in custom_entry
                ):
                    a_val = float(custom_entry["a"])
                    b_val = float(custom_entry["b"])
                    extra_coeffs_val = _extract_custom_extra_coeffs(custom_entry)
                    pred_medians = {
                        p_name: round(float(np.median(arr)), 4)
                        for p_name, arr in extra_sub.items()
                        if len(arr) > 0
                    }
                    r2_val: Optional[float] = None
                    r2_adj_val: Optional[float] = None
                    rmse_val: Optional[float] = None
                    if count_n >= 2:
                        log_k_true = np.log10(np.clip(k_sub, 1e-6, None))
                        log_k_pred = np.log10(
                            np.clip(
                                _eval_perm_arr(
                                    p_sub,
                                    a_val,
                                    b_val,
                                    extra_sub=extra_sub,
                                    extra_coeffs_map=extra_coeffs_val,
                                ),
                                1e-6,
                                None,
                            )
                        )
                        ss_res = float(np.sum((log_k_true - log_k_pred) ** 2))
                        ss_tot = float(np.sum((log_k_true - np.mean(log_k_true)) ** 2))
                        r2_val = (
                            round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-12 else 0.0
                        )
                        rmse_val = round(float(np.sqrt(ss_res / count_n)), 4)
                        n_pred = 1 + len(extra_predictors)
                        if count_n > n_pred + 1 and ss_tot > 1e-12:
                            r2_adj_val = round(
                                1.0
                                - (1.0 - (1.0 - ss_res / ss_tot))
                                * (count_n - 1)
                                / (count_n - n_pred - 1),
                                4,
                            )
                        else:
                            r2_adj_val = r2_val
                    phys_warn = bool(
                        b_val < 0.0
                        or extra_coeffs_val.get("VSHALE", 0.0) > 0.0
                        or extra_coeffs_val.get("SWIRR", 0.0) > 0.0
                    )
                    return {
                        "a": a_val,
                        "b": b_val,
                        "c": extra_coeffs_val.get("VSHALE"),
                        "extra_coeffs": extra_coeffs_val,
                        "predictor_medians": pred_medians,
                        "r2": r2_val,
                        "r2_adj": r2_adj_val,
                        "rmse": rmse_val,
                        "count": count_n,
                        "physical_warning": phys_warn,
                    }

                return fit_multivariate_poroperm(
                    p_sub,
                    k_sub,
                    equation_type=equation_type,
                    extra_values=extra_sub,
                    constrain_physical=constrain_physical,
                )

            if custom_entry is not None and "a" in custom_entry and "b" in custom_entry:
                a_val = float(custom_entry["a"])
                b_val = float(custom_entry["b"])
            elif count_n >= 2:
                try:
                    log_k = np.log10(np.clip(k_sub, 1e-6, None))
                    if equation_type == "semilog_exp":
                        if float(np.std(p_sub)) <= 1e-8:
                            a_val = float(f"{float(np.median(k_sub)):.4g}")
                            b_val = 0.0
                        else:
                            b_slope, log10_a = np.polyfit(p_sub, log_k, 1)
                            a_raw = float(np.clip(10.0**log10_a, 1e-8, 1e8))
                            a_val = float(f"{a_raw:.4g}")
                            b_val = round(float(b_slope), 3)
                    else:
                        log_p = np.log10(np.clip(p_sub, 1e-6, None))
                        if float(np.std(log_p)) <= 1e-8:
                            a_val = round(float(np.median(k_sub)), 2)
                            b_val = 0.0
                        else:
                            b_log, log10_a = np.polyfit(log_p, log_k, 1)
                            a_raw = float(10.0**log10_a)
                            a_val = (
                                round(a_raw, 2)
                                if a_raw >= 1.0
                                else float(f"{max(1e-8, a_raw):.4g}")
                            )
                            b_val = round(float(b_log), 3)
                except Exception:
                    try:
                        a_fit, b_fit = fit_poroperm_curve(
                            p_sub, k_sub, equation_type=equation_type
                        )
                        a_val = float(a_fit)
                        b_val = float(b_fit)
                    except Exception:
                        a_val, b_val = (
                            (0.05, 14.0)
                            if equation_type == "semilog_exp"
                            else (1.0, 1.0)
                        )
            elif count_n == 1:
                a_val = float(f"{float(k_sub[0]):.4g}")
                b_val = 0.0
            else:
                a_val, b_val = (
                    (0.05, 14.0) if equation_type == "semilog_exp" else (1.0, 1.0)
                )

            r2_val = None
            rmse_val = None
            if count_n >= 2:
                log_k_true = np.log10(np.clip(k_sub, 1e-6, None))
                log_k_pred = np.log10(
                    np.clip(_eval_perm_arr(p_sub, a_val, b_val), 1e-6, None)
                )
                ss_res = float(np.sum((log_k_true - log_k_pred) ** 2))
                ss_tot = float(np.sum((log_k_true - np.mean(log_k_true)) ** 2))
                r2_val = round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-12 else 0.0
                rmse_val = round(float(np.sqrt(ss_res / count_n)), 4)

            return {
                "a": a_val,
                "b": b_val,
                "r2": r2_val,
                "r2_adj": r2_val,
                "rmse": rmse_val,
                "count": count_n,
                "physical_warning": bool(b_val < 0.0),
            }

        unique_flags = sorted(
            {int(rf) for rf in rock_flags if rf is not None and int(rf) >= 1}
        )
        global_mask = np.array(
            [
                (
                    (r is not None and int(r) >= 1)
                    if unique_flags
                    else (r is None or int(r) != 0)
                )
                and np.isfinite(p)
                and (p > 0)
                and np.isfinite(k)
                and (k > 0)
                and (
                    not use_non_res
                    or (
                        p > float(req.non_res_phit_cutoff)
                        and k > float(req.non_res_perm_cutoff)
                        and int(c) == 0
                    )
                )
                for r, p, k, c in zip(
                    rock_flags, phit_arr, perm_arr, coal_arr_pt, strict=False
                )
            ],
            dtype=bool,
        )
        if fit_scope == "per_rt" and not unique_flags and not req.fits:
            raise ValueError(
                "No reservoir ROCK_FLAG (>= 1) values found in project wells. Run Rock Typing first."
            )
        if fit_scope == "global" and int(global_mask.sum()) == 0 and not req.fits:
            raise ValueError(
                "No valid porosity-permeability samples found in project wells."
            )

        if is_multivariate and not req.fits:
            missing_preds: List[str] = []
            for p_name in extra_predictors:
                arr_p = fit_extra_arrays[p_name]
                p_ok = global_mask & np.isfinite(arr_p)
                if p_name in ("SWIRR", "DT"):
                    p_ok = p_ok & (arr_p > 0)
                if int(p_ok.sum()) == 0:
                    missing_preds.append(p_name)
            if missing_preds:
                raise ValueError(
                    f"No valid reservoir samples found with selected predictor curve(s): {', '.join(missing_preds)}. "
                    f"Compute or load {', '.join(missing_preds)} first, or deselect it."
                )

        cloud_diagnostics: Optional[Dict[str, Any]] = None
        global_cloud_model: Optional[CloudTransformModel] = None
        rt_cloud_models: Dict[str, CloudTransformModel] = {}
        cloud_eff_range = max(0.05, float(req.cloud_vertical_range or 3.0))
        cloud_eff_nugget = float(
            np.clip(
                float(req.cloud_nugget if req.cloud_nugget is not None else 0.1),
                0.0,
                0.85,
            )
        )
        cloud_var_model = (
            str(req.cloud_variogram_model or "exponential").strip().lower()
        )
        if cloud_var_model not in ("exponential", "spherical", "gaussian"):
            cloud_var_model = "exponential"
        cloud_est_raw = str(req.cloud_estimator or "power_law").strip().lower()
        cloud_estimator = (
            cloud_est_raw
            if cloud_est_raw in ("power_law", "kernel", "binned")
            else "power_law"
        )
        cloud_n_bins = max(2, min(int(req.cloud_n_bins or 10), 25))
        cloud_bandwidth = (
            float(req.cloud_bandwidth)
            if (
                req.cloud_bandwidth is not None
                and math.isfinite(float(req.cloud_bandwidth))
                and float(req.cloud_bandwidth) > 0
            )
            else None
        )
        cloud_auto_variogram = bool(req.cloud_auto_variogram)
        cloud_n_realizations = max(5, min(int(req.cloud_n_realizations or 25), 100))
        cloud_realization_index = int(
            req.cloud_realization_index
            if req.cloud_realization_index is not None
            else 0
        )
        cloud_seed = int(req.cloud_seed if req.cloud_seed is not None else 42)
        cloud_condition_to_core = bool(req.cloud_condition_to_core)
        cloud_variance_scale = float(
            np.clip(
                float(
                    req.cloud_variance_scale
                    if req.cloud_variance_scale is not None
                    else 1.0
                ),
                0.25,
                1.25,
            )
        )
        cloud_co_variable = pred_alias.get(
            str(req.cloud_co_variable or "none").strip().upper(), "none"
        )
        cloud_aux_rho = 0.0

        def _cloud_model_to_fit_entry(
            cm: CloudTransformModel,
            fallback_flag: bool = False,
        ) -> Dict[str, Any]:
            a_raw = float(np.clip(10.0**cm.trend_intercept, 1e-8, 1e8))
            return {
                "a": float(f"{a_raw:.4g}"),
                "b": round(float(cm.trend_slope), 3),
                "r2": cm.r2_p50,
                "r2_adj": cm.r2_p50,
                "rmse": cm.rmse_p50,
                "count": int(cm.n_samples),
                "physical_warning": bool(cm.trend_slope < 0.0),
                "cloud_bins": int(cm.n_bins),
                "cloud_bandwidth": round(float(cm.bandwidth), 4),
                "cloud_resid_std": round(float(cm.global_resid_std), 4),
                "fallback_to_global": bool(fallback_flag),
            }

        if is_cloud_transform:
            if int(global_mask.sum()) == 0:
                raise ValueError(
                    "No valid reservoir porosity-permeability samples found for Cloud Transform."
                )
            global_cloud_model = fit_cloud_transform(
                phit_arr[global_mask],
                perm_arr[global_mask],
                estimator=cloud_estimator,
                n_bins=cloud_n_bins,
                bandwidth=cloud_bandwidth,
                constrain_physical=constrain_physical,
            )
            global_fit = _cloud_model_to_fit_entry(global_cloud_model, False)
            fits = {}
            target_flags = unique_flags
            if fit_scope == "global":
                effective_flags = target_flags if target_flags else [1]
                for rf in effective_flags:
                    fits[str(rf)] = dict(global_fit)
                    rt_cloud_models[str(rf)] = global_cloud_model
            else:
                for rf in target_flags:
                    rf_key = str(rf)
                    mask = np.array(
                        [
                            (r == rf)
                            and np.isfinite(p)
                            and (p > 0)
                            and np.isfinite(k)
                            and (k > 0)
                            for r, p, k in zip(
                                rock_flags, phit_arr, perm_arr, strict=False
                            )
                        ],
                        dtype=bool,
                    )
                    if int(mask.sum()) >= 5:
                        rt_cm = fit_cloud_transform(
                            phit_arr[mask],
                            perm_arr[mask],
                            estimator=cloud_estimator,
                            n_bins=cloud_n_bins,
                            bandwidth=cloud_bandwidth,
                            constrain_physical=constrain_physical,
                        )
                        rt_cloud_models[rf_key] = rt_cm
                        fits[rf_key] = _cloud_model_to_fit_entry(rt_cm, False)
                    else:
                        rt_cloud_models[rf_key] = global_cloud_model
                        fb_entry = _cloud_model_to_fit_entry(global_cloud_model, True)
                        fb_entry["count"] = int(mask.sum())
                        fits[rf_key] = fb_entry

            # Compute normal-scored conditional residuals on training data for variogram & co-variable rho
            train_norm_scores = np.full(len(phit_arr), np.nan, dtype=float)
            if fit_scope == "global":
                train_norm_scores[global_mask] = global_cloud_model.score_to_normal(
                    phit_arr[global_mask], perm_arr[global_mask]
                )
            else:
                for rf in target_flags:
                    rf_key = str(rf)
                    cm_rf = rt_cloud_models.get(rf_key, global_cloud_model)
                    m_rf = global_mask & np.array(
                        [r == rf for r in rock_flags], dtype=bool
                    )
                    if np.any(m_rf):
                        train_norm_scores[m_rf] = cm_rf.score_to_normal(
                            phit_arr[m_rf], perm_arr[m_rf]
                        )
                still_missing = global_mask & ~np.isfinite(train_norm_scores)
                if np.any(still_missing):
                    train_norm_scores[still_missing] = (
                        global_cloud_model.score_to_normal(
                            phit_arr[still_missing], perm_arr[still_missing]
                        )
                    )

            # Group training (depth, normal_score) per well for 1D vertical variogram fitting
            well_var_map: Dict[str, Tuple[List[float], List[float]]] = {}
            for wn_t, d_t, y_t in zip(
                well_names, depths, train_norm_scores.tolist(), strict=False
            ):
                if (
                    wn_t is not None
                    and d_t is not None
                    and np.isfinite(float(d_t))
                    and np.isfinite(float(y_t))
                ):
                    entry_w = well_var_map.setdefault(str(wn_t), ([], []))
                    entry_w[0].append(float(d_t))
                    entry_w[1].append(float(y_t))
            well_var_series = [
                (np.asarray(ds, dtype=float), np.asarray(ys, dtype=float))
                for ds, ys in well_var_map.values()
            ]
            variogram_res = fit_vertical_variogram(
                well_var_series,
                model=cloud_var_model,
                default_range=cloud_eff_range,
                default_nugget=cloud_eff_nugget,
            )
            if cloud_auto_variogram and variogram_res.get("auto_fitted"):
                cloud_eff_range = max(0.05, float(variogram_res["vertical_range"]))
                cloud_eff_nugget = float(
                    np.clip(float(variogram_res["nugget"]), 0.0, 0.85)
                )
            else:
                # Re-evaluate model_gamma at the user-specified active parameters for plotting
                m_lags = np.asarray(
                    variogram_res.get("model_lags")
                    or np.linspace(0.0, max(cloud_eff_range * 2.5, 5.0), 40),
                    dtype=float,
                )
                variogram_res["model_gamma"] = [
                    round(float(v), 4)
                    for v in _variogram_gamma(
                        m_lags,
                        cloud_var_model,
                        cloud_eff_nugget,
                        max(0.05, 1.0 - cloud_eff_nugget),
                        cloud_eff_range,
                    )
                ]
            variogram_res["active_range"] = round(cloud_eff_range, 3)
            variogram_res["active_nugget"] = round(cloud_eff_nugget, 4)

            # Optional auxiliary log correlation rho for collocated co-simulation
            if cloud_co_variable in ("VSHALE", "SWIRR", "DT"):
                aux_train_arr = fit_extra_arrays[cloud_co_variable]
                ok_aux_t = np.isfinite(train_norm_scores) & np.isfinite(aux_train_arr)
                if cloud_co_variable in ("SWIRR", "DT"):
                    ok_aux_t = ok_aux_t & (aux_train_arr > 0)
                if int(ok_aux_t.sum()) >= 6:
                    z_aux_t = normal_score_transform(aux_train_arr[ok_aux_t])
                    y_sub_t = train_norm_scores[ok_aux_t]
                    if float(np.std(z_aux_t)) > 1e-6 and float(np.std(y_sub_t)) > 1e-6:
                        rho_est = float(np.corrcoef(z_aux_t, y_sub_t)[0, 1])
                        if math.isfinite(rho_est):
                            if constrain_physical and cloud_co_variable in (
                                "VSHALE",
                                "SWIRR",
                            ):
                                rho_est = min(0.0, rho_est)
                            cloud_aux_rho = float(np.clip(rho_est, -0.85, 0.85))
        else:
            custom_global: Optional[Dict[str, Any]] = None
            if req.fits:
                if "global" in req.fits:
                    custom_global = req.fits["global"]
                elif fit_scope == "global":
                    first_custom = next(iter(req.fits.values()), None)
                    if isinstance(first_custom, dict):
                        custom_global = first_custom
            global_fit = _fit_poroperm_subset(global_mask, custom_global)

            fits = {}
            target_flags = (
                sorted(
                    {
                        int(k)
                        for k in req.fits.keys()
                        if str(k).isdigit()
                        and int(k) >= 1
                        and (not use_non_res or int(k) < worst_bin_val)
                    }
                    | set(unique_flags)
                )
                if req.fits
                else unique_flags
            )
            if fit_scope == "global":
                effective_flags = target_flags if target_flags else [1]
                for rf in effective_flags:
                    fits[str(rf)] = dict(global_fit)
            else:
                for rf in target_flags:
                    rf_key = str(rf)
                    mask = np.array(
                        [
                            (r == rf)
                            and np.isfinite(p)
                            and (p > 0)
                            and np.isfinite(k)
                            and (k > 0)
                            for r, p, k in zip(
                                rock_flags, phit_arr, perm_arr, strict=False
                            )
                        ],
                        dtype=bool,
                    )
                    custom_rf = req.fits.get(rf_key) if req.fits else None
                    fits[rf_key] = _fit_poroperm_subset(mask, custom_rf)

        core_lookup: Dict[
            Tuple[str, float],
            Tuple[Optional[float], Optional[float], Optional[int], Optional[str]],
        ] = {}
        for wn_c, d_c, p_c, k_c, rf_c, z_c in zip(
            well_names, depths, phit_arr, perm_arr, rock_flags, zones, strict=False
        ):
            if wn_c is not None and d_c is not None:
                dk_c = round(float(d_c), 4)
                p_v = float(p_c) if np.isfinite(p_c) else None
                k_v = float(k_c) if np.isfinite(k_c) else None
                rf_v = int(rf_c) if rf_c is not None else None
                core_lookup[(str(wn_c), dk_c)] = (p_v, k_v, rf_v, z_c)

        out_well_names: List[str] = []
        out_depths: List[float] = []
        out_zones: List[Optional[str]] = []
        out_phit: List[Optional[float]] = []
        out_log_phit: List[Optional[float]] = []
        out_perm: List[Optional[float]] = []
        out_vsh: List[Optional[float]] = []
        out_log_vsh: List[Optional[float]] = []
        out_swirr: List[Optional[float]] = []
        out_log_swirr: List[Optional[float]] = []
        out_dt: List[Optional[float]] = []
        out_log_dt: List[Optional[float]] = []
        out_rock_flags: List[Optional[int]] = []
        out_perm_trans: List[Optional[float]] = []
        out_perm_p10: List[Optional[float]] = []
        out_perm_p50: List[Optional[float]] = []
        out_perm_p90: List[Optional[float]] = []
        # Raw measured core curves for the primary Core Parity calibration, independent
        # of the selected fitting data source (core vs log).
        out_phit_core: List[Optional[float]] = []
        out_perm_core: List[Optional[float]] = []
        by_well: Dict[str, List[Dict[str, Any]]] = {}

        # Pre-simulate vertically correlated p-fields per well when equation_type == 'cloud_transform'
        cloud_pred_lookup: Dict[
            Tuple[str, float],
            Tuple[Optional[float], Optional[float], Optional[float], Optional[float]],
        ] = {}
        if is_cloud_transform and global_cloud_model is not None:
            for wn_s, wd_s in well_resolved_cache:
                d_s_arr = pd.to_numeric(wd_s["d_series"], errors="coerce").to_numpy(
                    dtype=float
                )
                p_s_arr = pd.to_numeric(wd_s["phit_s"], errors="coerce").to_numpy(
                    dtype=float
                )
                rf_s_arr = pd.to_numeric(wd_s["rf_s"], errors="coerce").to_numpy(
                    dtype=float
                )
                cp_s_arr = pd.to_numeric(wd_s["core_phit_s"], errors="coerce").to_numpy(
                    dtype=float
                )
                ck_s_arr = pd.to_numeric(wd_s["core_perm_s"], errors="coerce").to_numpy(
                    dtype=float
                )

                valid_d_idx = np.where(np.isfinite(d_s_arr))[0]
                if valid_d_idx.size == 0:
                    continue
                d_w = d_s_arr[valid_d_idx]
                p_w = p_s_arr[valid_d_idx].copy()
                rf_w = rf_s_arr[valid_d_idx].copy()

                # Fill log porosity and rock flags from core_lookup if missing at core depths
                for loc_i, _orig_i in enumerate(valid_d_idx):
                    dk_loc = round(float(d_w[loc_i]), 4)
                    c_hit = core_lookup.get((str(wn_s), dk_loc))
                    if (not np.isfinite(p_w[loc_i]) or p_w[loc_i] <= 0) and (
                        c_hit and c_hit[0] is not None and c_hit[0] > 0
                    ):
                        p_w[loc_i] = float(c_hit[0])
                    if (not np.isfinite(rf_w[loc_i]) or rf_w[loc_i] < 0) and (
                        c_hit and c_hit[2] is not None
                    ):
                        rf_w[loc_i] = float(c_hit[2])
                    if (
                        use_non_res
                        and np.isfinite(rf_w[loc_i])
                        and int(round(rf_w[loc_i])) >= worst_bin_val
                    ):
                        rf_w[loc_i] = 0.0

                # Build optional auxiliary log normal scores for collocated co-simulation
                aux_scores_w: Optional[np.ndarray] = None
                if (
                    cloud_co_variable in ("VSHALE", "SWIRR", "DT")
                    and abs(cloud_aux_rho) > 1e-3
                ):
                    aux_col_map = {
                        "VSHALE": "vsh_s",
                        "SWIRR": "swirr_s",
                        "DT": "dt_s",
                    }
                    aux_raw_w = pd.to_numeric(
                        wd_s[aux_col_map[cloud_co_variable]], errors="coerce"
                    ).to_numpy(dtype=float)[valid_d_idx]
                    if cloud_co_variable in ("SWIRR", "DT"):
                        aux_raw_w = np.where(aux_raw_w > 0, aux_raw_w, np.nan)
                    if np.isfinite(aux_raw_w).sum() >= 3:
                        aux_scores_w = normal_score_transform(aux_raw_w)

                # Build optional core conditioning (depths, normal scores) within this well
                cond_d_w: Optional[np.ndarray] = None
                cond_y_w: Optional[np.ndarray] = None
                if cloud_condition_to_core:
                    c_phi_w = cp_s_arr[valid_d_idx]
                    c_k_w = ck_s_arr[valid_d_idx]
                    # Use log porosity at cored depths when CPORE is missing
                    phi_for_cond = np.where(
                        np.isfinite(c_phi_w) & (c_phi_w > 0), c_phi_w, p_w
                    )
                    cond_mask = (
                        np.isfinite(phi_for_cond)
                        & (phi_for_cond > 0)
                        & np.isfinite(c_k_w)
                        & (c_k_w > 0)
                        & ~(np.isfinite(rf_w) & (np.round(rf_w) == 0))
                    )
                    if np.any(cond_mask):
                        c_idx_arr = np.where(cond_mask)[0]
                        c_scores = np.full(c_idx_arr.size, np.nan, dtype=float)
                        if fit_scope == "global":
                            c_scores = global_cloud_model.score_to_normal(
                                phi_for_cond[c_idx_arr], c_k_w[c_idx_arr]
                            )
                        else:
                            for j_c, idx_loc in enumerate(c_idx_arr):
                                rf_j = rf_w[idx_loc]
                                cm_j = (
                                    rt_cloud_models.get(str(int(round(rf_j))))
                                    if (np.isfinite(rf_j) and int(round(rf_j)) >= 1)
                                    else None
                                ) or global_cloud_model
                                c_scores[j_c] = float(
                                    cm_j.score_to_normal(
                                        np.array([phi_for_cond[idx_loc]]),
                                        np.array([c_k_w[idx_loc]]),
                                    )[0]
                                )
                        ok_cs = np.isfinite(c_scores)
                        if np.any(ok_cs):
                            cond_d_w = d_w[c_idx_arr[ok_cs]]
                            cond_y_w = c_scores[ok_cs]

                p_fields_w, _ = simulate_pfield_1d(
                    d_w,
                    variogram_model=cloud_var_model,
                    vertical_range=cloud_eff_range,
                    nugget=cloud_eff_nugget,
                    n_realizations=cloud_n_realizations,
                    seed=_stable_well_seed(cloud_seed, str(wn_s), fit_scope),
                    cond_depths=cond_d_w,
                    cond_scores=cond_y_w,
                    aux_scores=aux_scores_w,
                    aux_rho=cloud_aux_rho,
                )

                k_reals_w = np.full_like(p_fields_w, np.nan, dtype=float)
                if fit_scope == "global":
                    res_mask_w = (
                        np.isfinite(p_w)
                        & (p_w > 0)
                        & ~(np.isfinite(rf_w) & (np.round(rf_w) == 0))
                        & (
                            (not use_non_res)
                            | (p_w > float(req.non_res_phit_cutoff))
                            | (np.isfinite(rf_w) & (np.round(rf_w) >= 1))
                        )
                    )
                    if np.any(res_mask_w):
                        k_reals_w[:, res_mask_w] = global_cloud_model.sample(
                            p_w[res_mask_w],
                            p_fields_w[:, res_mask_w],
                            variance_scale=cloud_variance_scale,
                        )
                else:
                    for rf_k, cm_rt in rt_cloud_models.items():
                        rf_int = int(rf_k)
                        m_rt_w = (
                            np.isfinite(p_w)
                            & (p_w > 0)
                            & np.isfinite(rf_w)
                            & (np.round(rf_w) == rf_int)
                        )
                        if np.any(m_rt_w):
                            k_reals_w[:, m_rt_w] = cm_rt.sample(
                                p_w[m_rt_w],
                                p_fields_w[:, m_rt_w],
                                variance_scale=cloud_variance_scale,
                            )

                valid_k_cols = np.any(np.isfinite(k_reals_w), axis=0)
                if np.any(valid_k_cols):
                    k_sub_cols = k_reals_w[:, valid_k_cols]
                    k_p10_sub = np.nanpercentile(k_sub_cols, 10, axis=0)
                    k_p50_sub = np.nanpercentile(k_sub_cols, 50, axis=0)
                    k_p90_sub = np.nanpercentile(k_sub_cols, 90, axis=0)
                    if cloud_realization_index < 0:
                        k_sel_sub = k_p50_sub
                    else:
                        r_idx_use = cloud_realization_index % cloud_n_realizations
                        k_sel_sub = k_sub_cols[r_idx_use]

                    col_indices = np.where(valid_k_cols)[0]
                    for j_col, loc_i in enumerate(col_indices):
                        dk_loc = round(float(d_w[loc_i]), 4)
                        ks_v = k_sel_sub[j_col]
                        p10_v = k_p10_sub[j_col]
                        p50_v = k_p50_sub[j_col]
                        p90_v = k_p90_sub[j_col]
                        cloud_pred_lookup[(str(wn_s), dk_loc)] = (
                            round(float(ks_v), 6) if np.isfinite(ks_v) else None,
                            round(float(p10_v), 6) if np.isfinite(p10_v) else None,
                            round(float(p50_v), 6) if np.isfinite(p50_v) else None,
                            round(float(p90_v), 6) if np.isfinite(p90_v) else None,
                        )

        for wn, wd in well_resolved_cache:
            for (
                d_v,
                p_v,
                sp_v,
                sk_v,
                rf_v,
                z_v,
                cp_v,
                ck_v,
                v_v,
                s_v,
                dt_v,
            ) in zip(
                wd["d_series"].tolist(),
                wd["phit_s"].tolist(),
                wd["scatter_phit_s"].tolist(),
                wd["scatter_perm_s"].tolist(),
                wd["rf_s"].tolist(),
                wd["zone_vals"],
                wd["core_phit_s"].tolist(),
                wd["core_perm_s"].tolist(),
                wd["vsh_s"].tolist(),
                wd["swirr_s"].tolist(),
                wd["dt_s"].tolist(),
                strict=False,
            ):
                if d_v is None or pd.isna(d_v):
                    continue
                dk = round(float(d_v), 4)
                core_hit = core_lookup.get((str(wn), dk))

                p_log = (
                    round(float(p_v), 5)
                    if (
                        p_v is not None
                        and not pd.isna(p_v)
                        and math.isfinite(float(p_v))
                        and float(p_v) > 0
                    )
                    else (core_hit[0] if (core_hit and not is_multivariate) else None)
                )
                p_scatter = (
                    round(float(sp_v), 5)
                    if (
                        sp_v is not None
                        and not pd.isna(sp_v)
                        and math.isfinite(float(sp_v))
                        and float(sp_v) > 0
                    )
                    else (core_hit[0] if core_hit else None)
                )
                k_scatter = (
                    round(float(sk_v), 5)
                    if (
                        sk_v is not None
                        and not pd.isna(sk_v)
                        and math.isfinite(float(sk_v))
                        and float(sk_v) > 0
                    )
                    else (core_hit[1] if core_hit else None)
                )
                v_log = (
                    round(float(v_v), 5)
                    if (
                        v_v is not None
                        and not pd.isna(v_v)
                        and math.isfinite(float(v_v))
                    )
                    else None
                )
                s_log = (
                    round(float(s_v), 5)
                    if (
                        s_v is not None
                        and not pd.isna(s_v)
                        and math.isfinite(float(s_v))
                        and float(s_v) > 0
                    )
                    else None
                )
                dt_log = (
                    round(float(dt_v), 3)
                    if (
                        dt_v is not None
                        and not pd.isna(dt_v)
                        and math.isfinite(float(dt_v))
                        and float(dt_v) > 0
                    )
                    else None
                )

                rf_clean: Optional[int] = None
                if (
                    rf_v is not None
                    and not pd.isna(rf_v)
                    and math.isfinite(float(rf_v))
                    and int(round(float(rf_v))) >= 0
                ):
                    rf_clean = int(round(float(rf_v)))
                elif core_hit and core_hit[2] is not None:
                    rf_clean = core_hit[2]
                if use_non_res and rf_clean is not None and rf_clean >= worst_bin_val:
                    rf_clean = 0

                z_clean = (
                    z_v
                    if (z_v and z_v != "Unknown")
                    else (core_hit[3] if (core_hit and core_hit[3]) else z_v)
                )

                if (
                    p_log is None
                    and p_scatter is None
                    and k_scatter is None
                    and rf_clean is None
                ):
                    continue

                rf_key = (
                    str(rf_clean) if (rf_clean is not None and rf_clean >= 1) else None
                )
                row_extra_vals = {
                    "VSHALE": v_log,
                    "SWIRR": s_log,
                    "DT": dt_log,
                }
                pt_val: Optional[float] = None
                p10_val: Optional[float] = None
                p50_val: Optional[float] = None
                p90_val: Optional[float] = None
                if is_cloud_transform:
                    c_pred = cloud_pred_lookup.get((str(wn), dk))
                    if c_pred is not None and rf_clean != 0:
                        pt_val, p10_val, p50_val, p90_val = c_pred
                elif fit_scope == "global":
                    if (
                        rf_clean != 0
                        and p_log is not None
                        and p_log > 0
                        and (
                            not use_non_res
                            or float(p_log) > float(req.non_res_phit_cutoff)
                            or (rf_clean is not None and rf_clean >= 1)
                        )
                    ):
                        val = _eval_perm_eq(
                            float(p_log),
                            global_fit["a"],
                            global_fit["b"],
                            extra_vals_row=row_extra_vals,
                            extra_coeffs_map=global_fit.get("extra_coeffs"),
                        )
                        if val is not None and math.isfinite(val):
                            pt_val = round(float(val), 6)
                elif rf_key and rf_key in fits and p_log is not None and p_log > 0:
                    val = _eval_perm_eq(
                        float(p_log),
                        fits[rf_key]["a"],
                        fits[rf_key]["b"],
                        extra_vals_row=row_extra_vals,
                        extra_coeffs_map=fits[rf_key].get("extra_coeffs"),
                    )
                    if val is not None and math.isfinite(val):
                        pt_val = round(float(val), 6)

                out_well_names.append(str(wn))
                out_depths.append(dk)
                out_zones.append(z_clean)
                out_phit.append(p_scatter)
                out_log_phit.append(p_log)
                out_perm.append(k_scatter)
                out_vsh.append(v_log if k_scatter is not None else None)
                out_log_vsh.append(v_log)
                out_swirr.append(s_log if k_scatter is not None else None)
                out_log_swirr.append(s_log)
                out_dt.append(dt_log if k_scatter is not None else None)
                out_log_dt.append(dt_log)
                out_rock_flags.append(rf_clean)
                out_perm_trans.append(pt_val)
                out_perm_p10.append(p10_val)
                out_perm_p50.append(p50_val)
                out_perm_p90.append(p90_val)
                out_phit_core.append(
                    round(float(cp_v), 5)
                    if (
                        cp_v is not None
                        and not pd.isna(cp_v)
                        and math.isfinite(float(cp_v))
                        and float(cp_v) > 0
                    )
                    else None
                )
                out_perm_core.append(
                    round(float(ck_v), 5)
                    if (
                        ck_v is not None
                        and not pd.isna(ck_v)
                        and math.isfinite(float(ck_v))
                        and float(ck_v) > 0
                    )
                    else None
                )

                if pt_val is not None or rf_clean == 0:
                    row_save: Dict[str, Any] = {
                        "DEPTH": float(d_v),
                        "PERM_TRANS": pt_val if pt_val is not None else np.nan,
                    }
                    if is_cloud_transform:
                        row_save["PERM_CLOUD_P10"] = (
                            p10_val if p10_val is not None else np.nan
                        )
                        row_save["PERM_CLOUD_P50"] = (
                            p50_val if p50_val is not None else np.nan
                        )
                        row_save["PERM_CLOUD_P90"] = (
                            p90_val if p90_val is not None else np.nan
                        )
                    by_well.setdefault(str(wn), []).append(row_save)

        if not out_well_names:
            for idx_fb, (wn_c, d_c, z_c, p_c, k_c, rf_c) in enumerate(
                zip(
                    well_names,
                    depths,
                    zones,
                    phit_arr.tolist(),
                    perm_arr.tolist(),
                    rock_flags,
                    strict=False,
                )
            ):
                rf_key = str(rf_c) if (rf_c is not None and int(rf_c) >= 1) else None
                v_fb = (
                    float(fit_extra_arrays["VSHALE"][idx_fb])
                    if np.isfinite(fit_extra_arrays["VSHALE"][idx_fb])
                    else None
                )
                s_fb = (
                    float(fit_extra_arrays["SWIRR"][idx_fb])
                    if np.isfinite(fit_extra_arrays["SWIRR"][idx_fb])
                    else None
                )
                dt_fb = (
                    float(fit_extra_arrays["DT"][idx_fb])
                    if np.isfinite(fit_extra_arrays["DT"][idx_fb])
                    else None
                )
                row_extra_fb = {"VSHALE": v_fb, "SWIRR": s_fb, "DT": dt_fb}
                pt_val = None
                p_ok = p_c is not None and math.isfinite(float(p_c)) and float(p_c) > 0
                if fit_scope == "global":
                    if rf_c != 0 and p_ok:
                        val = _eval_perm_eq(
                            float(p_c),
                            global_fit["a"],
                            global_fit["b"],
                            extra_vals_row=row_extra_fb,
                            extra_coeffs_map=global_fit.get("extra_coeffs"),
                        )
                        if val is not None and math.isfinite(val):
                            pt_val = round(float(val), 6)
                elif rf_key and rf_key in fits and p_ok:
                    val = _eval_perm_eq(
                        float(p_c),
                        fits[rf_key]["a"],
                        fits[rf_key]["b"],
                        extra_vals_row=row_extra_fb,
                        extra_coeffs_map=fits[rf_key].get("extra_coeffs"),
                    )
                    if val is not None and math.isfinite(val):
                        pt_val = round(float(val), 6)
                out_well_names.append(str(wn_c))
                out_depths.append(float(d_c))
                out_zones.append(z_c)
                out_phit.append(float(p_c) if p_ok else None)
                out_log_phit.append(float(p_c) if p_ok else None)
                out_perm.append(
                    float(k_c)
                    if (k_c is not None and math.isfinite(float(k_c)))
                    else None
                )
                out_vsh.append(v_fb)
                out_log_vsh.append(v_fb)
                out_swirr.append(s_fb)
                out_log_swirr.append(s_fb)
                out_dt.append(dt_fb)
                out_log_dt.append(dt_fb)
                out_rock_flags.append(rf_c)
                out_perm_trans.append(pt_val)
                out_perm_p10.append(None)
                out_perm_p50.append(None)
                out_perm_p90.append(None)
                if data_source == "core":
                    out_phit_core.append(round(float(p_c), 5) if p_ok else None)
                    out_perm_core.append(
                        round(float(k_c), 5)
                        if (
                            k_c is not None
                            and math.isfinite(float(k_c))
                            and float(k_c) > 0
                        )
                        else None
                    )
                else:
                    out_phit_core.append(None)
                    out_perm_core.append(None)
                if pt_val is not None and d_c is not None:
                    by_well.setdefault(str(wn_c), []).append(
                        {"DEPTH": float(d_c), "PERM_TRANS": pt_val}
                    )

        if is_cloud_transform and global_cloud_model is not None:
            # Build envelopes (global + per-RT) and distribution/heterogeneity QC metrics
            sim_phi_qc: List[float] = []
            sim_k_qc: List[float] = []
            for p_o, k_o, z_o, d_o in zip(
                out_log_phit, out_perm_trans, out_zones, out_depths, strict=False
            ):
                if p_o is None or k_o is None or p_o <= 0 or k_o <= 0:
                    continue
                if req.min_depth is not None and d_o < float(req.min_depth):
                    continue
                if req.max_depth is not None and d_o > float(req.max_depth):
                    continue
                if allowed_z_pt and str(z_o or "Unknown").strip() not in allowed_z_pt:
                    continue
                sim_phi_qc.append(float(p_o))
                sim_k_qc.append(float(k_o))

            train_idx_mask = np.where(global_mask)[0]
            k_p10_at_train = np.full(train_idx_mask.size, np.nan, dtype=float)
            k_p50_at_train = np.full(train_idx_mask.size, np.nan, dtype=float)
            k_p90_at_train = np.full(train_idx_mask.size, np.nan, dtype=float)
            for j_t, orig_t in enumerate(train_idx_mask):
                p_t = float(phit_arr[orig_t])
                rf_t = rock_flags[orig_t]
                cm_t = (
                    rt_cloud_models.get(str(int(rf_t)))
                    if (fit_scope == "per_rt" and rf_t is not None and int(rf_t) >= 1)
                    else None
                ) or global_cloud_model
                q_vals = cm_t.sample(
                    np.array([p_t]),
                    np.array([[0.10], [0.50], [0.90]]),
                    variance_scale=cloud_variance_scale,
                )
                k_p10_at_train[j_t] = float(q_vals[0, 0])
                k_p50_at_train[j_t] = float(q_vals[1, 0])
                k_p90_at_train[j_t] = float(q_vals[2, 0])

            cloud_qc = compute_cloud_qc_metrics(
                phi_core=phit_arr[global_mask],
                k_core=perm_arr[global_mask],
                k_sim=np.asarray(sim_k_qc, dtype=float),
                phi_sim=np.asarray(sim_phi_qc, dtype=float),
                k_p10_at_core=k_p10_at_train,
                k_p50_at_core=k_p50_at_train,
                k_p90_at_core=k_p90_at_train,
            )

            envelopes_by_rt: Dict[str, Dict[str, List[float]]] = {}
            if fit_scope == "per_rt":
                for rf_k, cm_rt in rt_cloud_models.items():
                    envelopes_by_rt[rf_k] = cm_rt.compute_envelope(
                        variance_scale=cloud_variance_scale
                    )

            cloud_diagnostics = {
                "estimator": cloud_estimator,
                "n_bins": int(global_cloud_model.n_bins),
                "bandwidth": float(global_cloud_model.bandwidth),
                "variogram_model": cloud_var_model,
                "auto_variogram": cloud_auto_variogram,
                "vertical_range": round(cloud_eff_range, 3),
                "nugget": round(cloud_eff_nugget, 4),
                "n_realizations": cloud_n_realizations,
                "realization_index": cloud_realization_index,
                "seed": cloud_seed,
                "condition_to_core": cloud_condition_to_core,
                "variance_scale": round(cloud_variance_scale, 3),
                "co_variable": cloud_co_variable,
                "aux_rho": round(cloud_aux_rho, 4),
                "variogram": variogram_res,
                "global_envelope": global_cloud_model.compute_envelope(
                    variance_scale=cloud_variance_scale
                ),
                "envelopes": envelopes_by_rt,
                "qc": cloud_qc,
            }

        for wn, rows in by_well.items():
            _update_in_memory_well_cache(project_id, wn, pd.DataFrame(rows))

        saved_wells = 0
        if req.save:
            for wn, rows in by_well.items():
                _save_curves_to_well(project_id, wn, pd.DataFrame(rows))
            saved_wells = len(by_well)

        return {
            "project_id": project_id,
            "data_source": data_source,
            "log_poro_curve": log_poro_curve,
            "fit_scope": fit_scope,
            "equation_type": equation_type,
            "extra_predictors": extra_predictors,
            "vsh_curve": vsh_curve,
            "vsh_label": vsh_label_resolved,
            "constrain_physical": constrain_physical,
            "predictor_labels": predictor_labels,
            "poro_label": poro_label,
            "perm_label": perm_label,
            "global_fit": global_fit,
            "fits": fits,
            "cloud_diagnostics": cloud_diagnostics,
            "saved": req.save,
            "saved_wells": saved_wells,
            "data": {
                "data_source": data_source,
                "log_poro_curve": log_poro_curve,
                "fit_scope": fit_scope,
                "equation_type": equation_type,
                "extra_predictors": extra_predictors,
                "vsh_curve": vsh_curve,
                "vsh_label": vsh_label_resolved,
                "constrain_physical": constrain_physical,
                "predictor_labels": predictor_labels,
                "poro_label": poro_label,
                "perm_label": perm_label,
                "well_names": out_well_names,
                "depths": out_depths,
                "zones": out_zones,
                "phit": out_phit,
                "log_phit": out_log_phit,
                "perm": out_perm,
                "vsh": out_vsh,
                "log_vsh": out_log_vsh,
                "swirr": out_swirr,
                "log_swirr": out_log_swirr,
                "dt": out_dt,
                "log_dt": out_log_dt,
                "phit_core": out_phit_core,
                "perm_core": out_perm_core,
                "rock_flags": out_rock_flags,
                "perm_trans": out_perm_trans,
                "perm_pred": out_perm_trans,
                "perm_p10": out_perm_p10 if is_cloud_transform else None,
                "perm_p50": out_perm_p50 if is_cloud_transform else None,
                "perm_p90": out_perm_p90 if is_cloud_transform else None,
                "cloud_diagnostics": cloud_diagnostics,
            },
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Permeability transform computation failed: {e}"
        ) from e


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


def _build_pseudo_j_dataset(
    project_id: int,
    req: WorkspaceShfRequest,
    well_dfs: List[pd.DataFrame],
    proj_shf: Any,
    fwl_zone_map: Dict[str, float],
    highest_flag: Optional[int],
    allowed_zones_set: Optional[set[str]],
    min_d_filter: Optional[float],
    max_d_filter: Optional[float],
    conv: float,
    max_plot_points: int = 3500,
) -> Dict[str, Any]:
    """Build log-derived Pseudo-J dataset strictly from PERM_TRANS and PHIE-SWE (or PHIT-SWT).

    Enforces core-calibrated PERM_TRANS permeability to avoid resistivity-derived permeability
    circularity. Returns filtered log DataFrame, downsampled plot payload, and diagnostic warnings.
    """
    pair = (
        "phit_swt"
        if str(getattr(req, "pseudo_j_pair", "phie_swe") or "phie_swe").strip().lower()
        in ("phit_swt", "total", "phit")
        else "phie_swe"
    )
    form = (
        "height"
        if str(getattr(req, "pseudo_j_form", "leverett_pc") or "leverett_pc")
        .strip()
        .lower()
        in ("height", "simplified", "h_sqrt_k_phi")
        else "leverett_pc"
    )
    poro_candidates = (
        ("PHIE", "PHIE_EFF") if pair == "phie_swe" else ("PHIT", "POROSITY", "POR")
    )
    sw_candidates = (
        ("SWE", "SWE_WS", "SWE_ARCHIE")
        if pair == "phie_swe"
        else ("SWT", "SW", "SW_WS", "SW_ARCHIE")
    )
    poro_label = "PHIE" if pair == "phie_swe" else "PHIT"
    sw_label = "SWE" if pair == "phie_swe" else "SWT"

    vsh_max = float(getattr(req, "pseudo_j_vsh_max", 0.45))
    phi_min = float(getattr(req, "pseudo_j_phi_min", 0.03))
    perm_min = float(getattr(req, "pseudo_j_perm_min", 0.01))
    sw_min = float(getattr(req, "pseudo_j_sw_min", 0.03))
    sw_max = float(getattr(req, "pseudo_j_sw_max", 0.92))
    h_min = max(float(getattr(req, "pseudo_j_h_min", 0.5)), 1e-4)

    rows: List[Dict[str, Any]] = []
    warnings: List[str] = []
    wells_missing_perm_trans: List[str] = []
    wells_missing_poro: List[str] = []
    wells_missing_sw: List[str] = []
    wells_with_valid_inputs = 0

    for w_df in well_dfs:
        if w_df.empty or "DEPTH" not in w_df.columns:
            continue
        wn = str(w_df["WELL_NAME"].iloc[0])
        w_sorted = w_df.sort_values("DEPTH").reset_index(drop=True)
        md_arr = pd.to_numeric(w_sorted["DEPTH"], errors="coerce").to_numpy(dtype=float)

        anc_w: Dict[str, Any] = {}
        if proj_shf is not None:
            try:
                anc_w = (
                    proj_shf.get_well_ancillary_data(
                        resolve_db_well_name(project_id, wn)
                    )
                    or {}
                )
            except Exception:
                anc_w = {}

        surveys_df = (
            anc_w.get("well_surveys")
            if "well_surveys" in anc_w
            else anc_w.get("directional_surveys")
        )
        if isinstance(surveys_df, list):
            surveys_df = pd.DataFrame(surveys_df)

        tvd_arr_w = _resolve_well_tvd_array(md_arr, w_sorted, surveys_df)
        if np.isfinite(tvd_arr_w).sum() < 2:
            continue

        # Strictly require PERM_TRANS (Step 4 Perm Transform) — never resistivity-derived PERM
        if "PERM_TRANS" not in w_sorted.columns:
            wells_missing_perm_trans.append(wn)
            continue
        k_s = pd.to_numeric(w_sorted["PERM_TRANS"], errors="coerce").where(
            lambda s: s > 0, np.nan
        )
        if not k_s.notna().any():
            wells_missing_perm_trans.append(wn)
            continue

        # Active porosity pair (PHIE or PHIT)
        p_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
        for pcol in poro_candidates:
            if pcol in w_sorted.columns:
                ps = pd.to_numeric(w_sorted[pcol], errors="coerce").where(
                    lambda s: s > 0, np.nan
                )
                if ps.notna().any() and float(ps.median()) > 1.0:
                    ps = ps / 100.0
                p_s = p_s.combine_first(ps)
        if not p_s.notna().any():
            wells_missing_poro.append(wn)
            continue

        # Active saturation pair (SWE or SWT)
        sw_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
        for scol in sw_candidates:
            if scol in w_sorted.columns:
                ss = pd.to_numeric(w_sorted[scol], errors="coerce")
                if ss.notna().any() and float(ss.median()) > 1.5:
                    ss = ss / 100.0
                sw_s = sw_s.combine_first(ss)
        if not sw_s.notna().any():
            wells_missing_sw.append(wn)
            continue

        wells_with_valid_inputs += 1

        # Optional VSHALE filter curve
        vsh_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
        for vcol in ("VSHALE", "VSH", "VCLAY"):
            if vcol in w_sorted.columns:
                vsh_s = vsh_s.combine_first(
                    pd.to_numeric(w_sorted[vcol], errors="coerce")
                )

        # Optional SWIRR curve for Swn normalization
        swirr_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
        if "SWIRR" in w_sorted.columns:
            swirr_s = pd.to_numeric(w_sorted["SWIRR"], errors="coerce")

        # Continuous rock flag
        rf_src = str(req.rock_flag_source or "").strip().lower()
        rf_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
        if rf_src == "cutoff_only":
            rf_cols = ("ROCK_FLAG_CUTOFF", "ROCK_FLAG", "DRT")
        elif rf_src == "full_ml":
            rf_cols = ("ROCK_FLAG_ML", "ROCK_FLAG", "ROCK_FLAG_CUTOFF", "DRT")
        else:
            rf_cols = ("ROCK_FLAG", "ROCK_FLAG_ML", "ROCK_FLAG_CUTOFF", "DRT")
        for rcol in rf_cols:
            if rcol in w_sorted.columns:
                rs = pd.to_numeric(w_sorted[rcol], errors="coerce").where(
                    lambda s: s >= 1, np.nan
                )
                rf_s = rf_s.combine_first(rs)

        need_rf = rf_s.isna() & (p_s > 0) & (p_s < 1.0) & (k_s > 0)
        if need_rf.any():
            ind_v, hib_w, _ = _eval_drt_indicator_scalar_or_array(
                p_s[need_rf].to_numpy(dtype=float),
                k_s[need_rf].to_numpy(dtype=float),
                req.drt_method,
            )
            rf_calc = rock_typing(ind_v, cut_offs=req.cutoffs, higher_is_better=hib_w)
            rf_s.loc[need_rf] = pd.Series(
                np.asarray(rf_calc, dtype=float), index=w_sorted.index[need_rf]
            ).where(lambda s: s >= 1, np.nan)

        z_list_w = (
            w_sorted["ZONES"].fillna("Unknown").astype(str).tolist()
            if "ZONES" in w_sorted.columns
            else ["Unknown"] * len(w_sorted)
        )

        # Zone-level FWL overrides from formation tops
        top_fwl_intervals: List[Tuple[float, float, float]] = []
        if fwl_zone_map:
            tops_raw_w = anc_w.get("formation_tops")
            if isinstance(tops_raw_w, pd.DataFrame) and not tops_raw_w.empty:
                t_recs = tops_raw_w.to_dict(orient="records")
            elif isinstance(tops_raw_w, list):
                t_recs = tops_raw_w
            else:
                t_recs = []
            u_depths = sorted(
                {
                    float(tr["depth"])
                    for tr in t_recs
                    if tr.get("depth") is not None and not pd.isna(tr.get("depth"))
                }
            )
            for tr in t_recs:
                tn = str(tr.get("name") or "").strip()
                td = tr.get("depth")
                if tn in fwl_zone_map and td is not None and not pd.isna(td):
                    td_f = float(td)
                    nxt_d = next(
                        (ud for ud in u_depths if ud > td_f + 0.5), float("inf")
                    )
                    top_fwl_intervals.append((td_f, nxt_d, fwl_zone_map[tn]))

        gas_flag_s_w = pd.Series(0, index=w_sorted.index, dtype=int)
        if "GAS_FLAG" in w_sorted.columns:
            gas_flag_s_w = (
                pd.to_numeric(w_sorted["GAS_FLAG"], errors="coerce")
                .fillna(0)
                .astype(int)
            )
        elif "FLUID_TYPE" in w_sorted.columns:
            gas_flag_s_w = (
                w_sorted["FLUID_TYPE"].astype(str).str.upper() == "GAS"
            ).astype(int)
        elif "VGAS" in w_sorted.columns:
            gas_flag_s_w = (
                pd.to_numeric(w_sorted["VGAS"], errors="coerce").fillna(0.0) > 0.01
            ).astype(int)

        rho_hc_s_w = (
            pd.to_numeric(w_sorted["RHO_HC"], errors="coerce")
            if "RHO_HC" in w_sorted.columns
            else pd.Series(np.nan, index=w_sorted.index, dtype=float)
        )

        for (
            md_v,
            tvd_v,
            p_v,
            k_v,
            sw_v,
            vsh_v,
            swirr_v,
            rf_v,
            zn_v,
            gas_v,
            rho_v,
        ) in zip(
            md_arr.tolist(),
            tvd_arr_w.tolist(),
            p_s.tolist(),
            k_s.tolist(),
            sw_s.tolist(),
            vsh_s.tolist(),
            swirr_s.tolist(),
            rf_s.tolist(),
            z_list_w,
            gas_flag_s_w.tolist(),
            rho_hc_s_w.tolist(),
            strict=False,
        ):
            if (
                md_v is None
                or pd.isna(md_v)
                or tvd_v is None
                or pd.isna(tvd_v)
                or p_v is None
                or pd.isna(p_v)
                or k_v is None
                or pd.isna(k_v)
                or sw_v is None
                or pd.isna(sw_v)
            ):
                continue
            md_f = float(md_v)
            tvd_f = float(tvd_v)
            p_f = float(p_v)
            k_f = float(k_v)
            sw_f = float(sw_v)
            if not (
                math.isfinite(md_f)
                and math.isfinite(tvd_f)
                and math.isfinite(p_f)
                and math.isfinite(k_f)
                and math.isfinite(sw_f)
            ):
                continue

            zn_clean = str(zn_v or "Unknown").strip()
            if allowed_zones_set is not None and zn_clean not in allowed_zones_set:
                continue
            if min_d_filter is not None and md_f < min_d_filter:
                continue
            if max_d_filter is not None and md_f > max_d_filter:
                continue

            if p_f < phi_min or p_f >= 1.0 or k_f < perm_min:
                continue
            if sw_f < sw_min or sw_f > sw_max:
                continue
            if vsh_v is not None and not pd.isna(vsh_v) and math.isfinite(float(vsh_v)):
                if float(vsh_v) > vsh_max:
                    continue

            rf_int_v = (
                int(round(float(rf_v)))
                if (
                    rf_v is not None
                    and not pd.isna(rf_v)
                    and math.isfinite(float(rf_v))
                )
                else 1
            )
            if rf_int_v < 1:
                rf_int_v = 1
            if highest_flag is not None and rf_int_v == highest_flag:
                continue

            eff_fwl = fwl_zone_map.get(zn_clean)
            if eff_fwl is None and top_fwl_intervals:
                for t_start, t_end, fwl_ov in top_fwl_intervals:
                    if t_start <= md_f < t_end:
                        eff_fwl = fwl_ov
                        break
            if eff_fwl is None:
                eff_fwl = float(req.fwl)

            h_f = eff_fwl - tvd_f
            if h_f < h_min:
                continue

            is_gas = str(
                getattr(req, "fluid_system", "auto") or "auto"
            ).strip().lower() == "gas" or (
                bool(getattr(req, "use_fluid_typing", True))
                and ((gas_v == 1) or (pd.notna(rho_v) and 0.02 < float(rho_v) <= 0.40))
            )
            sample_ghc = float(getattr(req, "ggas", 0.15)) if is_gas else float(req.ghc)
            if (
                bool(getattr(req, "use_fluid_typing", True))
                and pd.notna(rho_v)
                and 0.05 <= float(rho_v) <= 0.95
            ):
                sample_ghc = float(rho_v)
            sample_ift = (
                float(getattr(req, "ift_gas", 70.0)) if is_gas else float(req.ift)
            )

            pc_f = float(h_f * max(float(req.gw) - sample_ghc, 1e-4) * conv)
            j_f = float(
                calc_pseudo_j(
                    depth=tvd_f,
                    fwl=eff_fwl,
                    perm=k_f,
                    poro=p_f,
                    gw=req.gw,
                    ghc=sample_ghc,
                    ift=sample_ift,
                    theta=req.theta,
                    unit=req.unit,
                    formulation=form,
                )
            )
            if not (math.isfinite(j_f) and j_f > 0.0):
                continue

            if (
                swirr_v is not None
                and not pd.isna(swirr_v)
                and math.isfinite(float(swirr_v))
            ):
                eff_swirr = float(np.clip(float(swirr_v), 0.01, 0.85))
            else:
                eff_swirr = float(
                    np.clip(
                        _eval_swirr_scalar_from_config(
                            p_f, k_f, rf_int_v, getattr(req, "swirr_config", None)
                        ),
                        0.01,
                        0.85,
                    )
                )
            swn_f = float(
                np.clip((sw_f - eff_swirr) / max(1.0 - eff_swirr, 0.05), 0.005, 0.995)
            )

            rows.append(
                {
                    "ROCK_FLAG": rf_int_v,
                    "J_PSEUDO": round(j_f, 5),
                    "PC": round(pc_f, 4),
                    "H": round(h_f, 3),
                    "SW": round(sw_f, 4),
                    "SWN": round(swn_f, 4),
                    "SWIRR_CALC": round(eff_swirr, 4),
                    "PORO": round(p_f, 4),
                    "PERM": round(k_f, 4),
                    "Well": wn,
                    "DEPTH": round(md_f, 2),
                    "TVD": round(tvd_f, 2),
                    "ZONE": zn_clean,
                }
            )

    if wells_missing_perm_trans:
        if (
            wells_with_valid_inputs == 0
            and not wells_missing_poro
            and not wells_missing_sw
        ):
            raise ValueError(
                "Pseudo-J requires core-calibrated PERM_TRANS (Step 4 Perm Transform) to avoid "
                "resistivity-derived permeability circularity. Run and save Step 4 Perm Transform "
                f"for the selected well(s) first (missing in: {', '.join(wells_missing_perm_trans)})."
            )
        warnings.append(
            f"Skipped well(s) missing PERM_TRANS: {', '.join(wells_missing_perm_trans)}."
        )
    if wells_missing_poro:
        if wells_with_valid_inputs == 0:
            alt_pair = "PHIT-SWT" if pair == "phie_swe" else "PHIE-SWE"
            raise ValueError(
                f"Pseudo-J ({poro_label}–{sw_label}) requires {poro_label}, which is missing in "
                f"{', '.join(wells_missing_poro)}. Compute {poro_label} or switch to {alt_pair}."
            )
        warnings.append(
            f"Skipped well(s) missing {poro_label}: {', '.join(wells_missing_poro)}."
        )
    if wells_missing_sw:
        if wells_with_valid_inputs == 0:
            alt_pair = "PHIT-SWT" if pair == "phie_swe" else "PHIE-SWE"
            raise ValueError(
                f"Pseudo-J ({poro_label}–{sw_label}) requires {sw_label}, which is missing in "
                f"{', '.join(wells_missing_sw)}. Compute {sw_label} in Saturation or switch to {alt_pair}."
            )
        warnings.append(
            f"Skipped well(s) missing {sw_label}: {', '.join(wells_missing_sw)}."
        )

    pseudo_df = pd.DataFrame(rows)
    if pseudo_df.empty:
        raise ValueError(
            f"No valid log points passed Pseudo-J filters ({poro_label}–{sw_label}, PERM_TRANS, "
            f"HAFWL ≥ {h_min}, Sw ∈ [{sw_min}, {sw_max}], Vsh ≤ {vsh_max}, φ ≥ {phi_min}). "
            "Check FWL depth (TVDSS) or relax log cutoffs."
        )

    # Stratified deterministic downsampling for fast interactive plotting
    if len(pseudo_df) > max_plot_points:
        sampled_parts = []
        n_groups = max(1, pseudo_df["ROCK_FLAG"].nunique())
        per_group_cap = max(250, max_plot_points // n_groups)
        for _, grp in pseudo_df.groupby("ROCK_FLAG"):
            if len(grp) > per_group_cap:
                idx_lin = np.linspace(0, len(grp) - 1, per_group_cap, dtype=int)
                sampled_parts.append(grp.iloc[idx_lin])
            else:
                sampled_parts.append(grp)
        plot_df = pd.concat(sampled_parts, ignore_index=True)
    else:
        plot_df = pseudo_df

    return {
        "df": pseudo_df,
        "plot_df": plot_df,
        "pair": pair,
        "formulation": form,
        "poro_col": poro_label,
        "sw_col": sw_label,
        "perm_col": "PERM_TRANS",
        "warnings": warnings,
    }


@router.post(
    "/shf/compute",
    summary="Compute Saturation Height Function (Leverett-J, Skelt-Harrison, Cuddy, or Log Pseudo-J) across project wells",
)
def workspace_shf_compute(project_id: int, req: WorkspaceShfRequest) -> Dict[str, Any]:
    """Compute SHF curves and SCAL or Log-Derived Pseudo-J capillary pressure fits across project wells."""
    try:
        calibration_source = (
            "pseudo_j"
            if str(getattr(req, "calibration_source", "scal") or "scal").strip().lower()
            in ("pseudo_j", "pseudo-j", "pseudoj", "log")
            else "scal"
        )
        pseudo_j_form = (
            "height"
            if str(getattr(req, "pseudo_j_form", "leverett_pc") or "leverett_pc")
            .strip()
            .lower()
            in ("height", "simplified", "h_sqrt_k_phi")
            else "leverett_pc"
        )
        pseudo_j_pair = (
            "phit_swt"
            if str(getattr(req, "pseudo_j_pair", "phie_swe") or "phie_swe")
            .strip()
            .lower()
            in ("phit_swt", "total", "phit")
            else "phie_swe"
        )
        model = str(req.model or "leverett_j").strip().lower()
        if calibration_source == "pseudo_j" or model not in (
            "leverett_j",
            "skelt_harrison",
            "cuddy",
        ):
            model = "leverett_j"

        fzi_data = _filter_fzi_data_by_wells(
            _compute_fzi_data_sync(project_id), req.well_names
        )
        phit_arr = np.asarray(fzi_data["phit"], dtype=float)
        perm_arr = np.asarray(fzi_data["perm"], dtype=float)
        rock_flags = fzi_data["rock_flags"]
        well_names = fzi_data["well_names"]
        depths = fzi_data["depths"]

        # If ROCK_FLAG not yet saved in wells, compute on the fly from req.cutoffs
        if not any(rf is not None for rf in rock_flags):
            valid_mask = (phit_arr > 0) & (phit_arr < 1.0) & (perm_arr > 0)
            vsh_raw_shf = fzi_data.get("vsh")
            vsh_arr_shf = (
                np.asarray(
                    [v if v is not None else np.nan for v in vsh_raw_shf], dtype=float
                )
                if vsh_raw_shf and len(vsh_raw_shf) == len(phit_arr)
                else np.full_like(phit_arr, np.nan, dtype=float)
            )
            ind_arr = np.full_like(phit_arr, np.nan, dtype=float)
            ind_vals, hib, _ = _eval_drt_indicator_scalar_or_array(
                phit_arr[valid_mask],
                perm_arr[valid_mask],
                req.drt_method,
                vsh=vsh_arr_shf[valid_mask],
            )
            ind_arr[valid_mask] = ind_vals
            rf_arr = rock_typing(ind_arr, cut_offs=req.cutoffs, higher_is_better=hib)
            rock_flags = [
                int(v) if not np.isnan(v) else None for v in np.asarray(rf_arr)
            ]

        valid_flags = sorted({int(rf) for rf in rock_flags if rf is not None})
        highest_flag = max(valid_flags) if len(valid_flags) > 1 else None
        reservoir_flags = [
            rf for rf in valid_flags if highest_flag is None or rf < highest_flag
        ] or ([1] if not valid_flags else valid_flags)

        conv = (
            0.433 * 3.28084
            if str(req.unit).strip().lower() in ("metric", "m")
            else 0.433
        )
        grad_psi = max((req.gw - req.ghc) * conv, 1e-4)

        # Extract core SCAL capillary pressure points across project wells
        swirr_cfg_dict = getattr(req, "swirr_config", None) or {}
        excl_plug_set = {
            str(pid).strip()
            for pid in (
                swirr_cfg_dict.get("excludedPlugIds")
                or swirr_cfg_dict.get("excluded_plug_ids")
                or []
            )
            if str(pid).strip()
        }
        excl_plug_set = set()
        for pid in (
            swirr_cfg_dict.get("excludedPlugIds")
            or swirr_cfg_dict.get("excluded_plug_ids")
            or []
        ):
            p_str = str(pid).strip()
            if p_str:
                excl_plug_set.add(p_str)
                if "::" in p_str:
                    excl_plug_set.add(p_str.replace("::", ":", 1))
                elif ":" in p_str:
                    excl_plug_set.add(p_str.replace(":", "::", 1))
        excl_pt_set = set()
        for ptid in (
            swirr_cfg_dict.get("excludedScalPointIds")
            or swirr_cfg_dict.get("excluded_scal_point_ids")
            or []
        ):
            pt_str = str(ptid).strip()
            if pt_str:
                excl_pt_set.add(pt_str)
                if pt_str.count("::") == 1 and ":" in pt_str.split("::")[0]:
                    p_part, idx_part = pt_str.split("::", 1)
                    excl_pt_set.add(f"{p_part.replace(':', '::', 1)}::{idx_part}")
        plug_rt_overrides: Dict[str, int] = {}
        for k_ov, v_ov in (
            swirr_cfg_dict.get("plugRtOverrides")
            or swirr_cfg_dict.get("plug_rt_overrides")
            or {}
        ).items():
            nk = _normalize_scal_id_key(k_ov)
            try:
                rv = int(v_ov)
                if nk and rv >= 1:
                    plug_rt_overrides[nk] = rv
            except (TypeError, ValueError):
                pass
        point_rt_overrides: Dict[str, int] = {}
        for k_ov, v_ov in (
            swirr_cfg_dict.get("pointRtOverrides")
            or swirr_cfg_dict.get("point_rt_overrides")
            or {}
        ).items():
            nk = _normalize_scal_id_key(k_ov)
            try:
                rv = int(v_ov)
                if nk and rv >= 1:
                    point_rt_overrides[nk] = rv
            except (TypeError, ValueError):
                pass
        plug_fluid_overrides: Dict[str, str] = {}
        for k_ov, v_ov in (
            swirr_cfg_dict.get("plugFluidOverrides")
            or swirr_cfg_dict.get("plug_fluid_overrides")
            or {}
        ).items():
            nk = _normalize_scal_id_key(k_ov)
            sv = str(v_ov or "").strip().lower()
            if nk and sv in ("micp", "air_brine", "lab_oil_brine", "reservoir"):
                plug_fluid_overrides[nk] = sv
        fit_scope = (
            str(
                getattr(req, "fitScope", None)
                or getattr(req, "fit_scope", "per_rt")
                or "per_rt"
            )
            .strip()
            .lower()
        )
        if fit_scope not in ("global", "per_rt"):
            fit_scope = "per_rt"
        allowed_zones_set = (
            {str(z).strip() for z in req.zones if str(z).strip()} if req.zones else None
        )
        min_d_filter = float(req.min_depth) if req.min_depth is not None else None
        max_d_filter = float(req.max_depth) if req.max_depth is not None else None
        core_rows: List[Dict[str, Any]] = []
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            allowed_wn_tokens = (
                {
                    _canonical_well_token(w)
                    for w in req.well_names
                    if _canonical_well_token(w)
                }
                if req.well_names
                else None
            )
            for wn in proj.get_well_names():
                if (
                    allowed_wn_tokens
                    and _canonical_well_token(wn) not in allowed_wn_tokens
                ):
                    continue
                try:
                    anc = proj.get_well_ancillary_data(wn)
                except Exception:
                    continue
                core_data = (anc or {}).get("core_data") or {}
                well_df_cache: Optional[pd.DataFrame] = None
                for sname, sample in core_data.items():
                    if (
                        f"{wn}::{sname}" in excl_plug_set
                        or f"{wn}:{sname}" in excl_plug_set
                    ):
                        continue
                    pc_df = sample.get("pc")
                    if pc_df is None or pc_df.empty:
                        continue
                    s_depth = float(sample.get("depth") or 0.0)
                    if (
                        min_d_filter is not None
                        and s_depth > 0
                        and s_depth < min_d_filter
                    ):
                        continue
                    if (
                        max_d_filter is not None
                        and s_depth > 0
                        and s_depth > max_d_filter
                    ):
                        continue
                    meas = sample.get("measurements")
                    cperm = None
                    cpore = None
                    s_raw_depth = s_depth
                    if (
                        isinstance(meas, pd.DataFrame)
                        and not meas.empty
                        and "property" in meas.columns
                    ):
                        perm_r = meas[
                            meas["property"]
                            .astype(str)
                            .str.upper()
                            .isin(["CPERM", "PERM", "PERMEABILITY"])
                        ]
                        phit_r = meas[
                            meas["property"]
                            .astype(str)
                            .str.upper()
                            .isin(["CPORE", "POR", "POROSITY"])
                        ]
                        raw_d_r = meas[
                            meas["property"]
                            .astype(str)
                            .str.upper()
                            .isin(["RAW_DEPTH", "CORE_DEPTH_RAW"])
                        ]
                        if not perm_r.empty and pd.notna(perm_r["value"].iloc[0]):
                            cperm = float(perm_r["value"].iloc[0])
                        if not phit_r.empty and pd.notna(phit_r["value"].iloc[0]):
                            cpore = float(phit_r["value"].iloc[0])
                        if not raw_d_r.empty and pd.notna(raw_d_r["value"].iloc[0]):
                            s_raw_depth = float(raw_d_r["value"].iloc[0])

                    # Fallback 1: check companion RCA core sample in this well by sister sample name (e.g. 1A -> 1)
                    # or nearest depth (matching against both shifted depth and RAW_DEPTH / CORE_DEPTH_RAW within 0.50m)
                    if cpore is None or cperm is None:
                        import re as _re

                        def _norm_plug_stem(val: Any) -> str:
                            base = str(val or "").split("@")[0].strip().upper()
                            base = _re.sub(r"^(PLUG|SAMPLE|RCA|SCAL)[\s_\-]*", "", base)
                            # Strip trailing sister-plug letter (e.g. 1A -> 1, 12B -> 12)
                            m_stem = _re.match(r"^(\d+)[A-Z]$", base)
                            return m_stem.group(1) if m_stem else base

                        target_stem = _norm_plug_stem(sname)
                        best_poro_cand: Optional[Tuple[float, float]] = None
                        best_perm_cand: Optional[Tuple[float, float]] = None

                        for other_name, other_s in core_data.items():
                            if other_name == sname:
                                continue
                            o_meas = other_s.get("measurements")
                            if (
                                not isinstance(o_meas, pd.DataFrame)
                                or o_meas.empty
                                or "property" not in o_meas.columns
                            ):
                                continue
                            o_depth = float(other_s.get("depth") or 0.0)
                            o_raw_depth = o_depth
                            o_raw_r = o_meas[
                                o_meas["property"]
                                .astype(str)
                                .str.upper()
                                .isin(["RAW_DEPTH", "CORE_DEPTH_RAW"])
                            ]
                            if not o_raw_r.empty and pd.notna(o_raw_r["value"].iloc[0]):
                                o_raw_depth = float(o_raw_r["value"].iloc[0])

                            dist = min(
                                abs(o_depth - s_depth)
                                if s_depth > 0 and o_depth > 0
                                else 999.0,
                                abs(o_raw_depth - s_depth)
                                if s_depth > 0 and o_raw_depth > 0
                                else 999.0,
                                abs(o_raw_depth - s_raw_depth)
                                if s_raw_depth > 0 and o_raw_depth > 0
                                else 999.0,
                                abs(o_depth - s_raw_depth)
                                if s_raw_depth > 0 and o_depth > 0
                                else 999.0,
                            )
                            same_stem = bool(
                                target_stem
                                and _norm_plug_stem(other_name) == target_stem
                            )
                            if not (dist <= 0.50 or (same_stem and dist <= 2.50)):
                                continue
                            # Prioritize exact/sister stem match + minimal depth distance
                            score = dist - (1.0 if same_stem else 0.0)

                            if cperm is None:
                                pr = o_meas[
                                    o_meas["property"]
                                    .astype(str)
                                    .str.upper()
                                    .isin(["CPERM", "PERM", "PERMEABILITY"])
                                ]
                                if not pr.empty and pd.notna(pr["value"].iloc[0]):
                                    kv = float(pr["value"].iloc[0])
                                    if kv > 0 and (
                                        best_perm_cand is None
                                        or score < best_perm_cand[0]
                                    ):
                                        best_perm_cand = (score, kv)
                            if cpore is None:
                                phr = o_meas[
                                    o_meas["property"]
                                    .astype(str)
                                    .str.upper()
                                    .isin(["CPORE", "POR", "POROSITY"])
                                ]
                                if not phr.empty and pd.notna(phr["value"].iloc[0]):
                                    pv = float(phr["value"].iloc[0])
                                    if pv > 0 and (
                                        best_poro_cand is None
                                        or score < best_poro_cand[0]
                                    ):
                                        best_poro_cand = (score, pv)

                        if cpore is None and best_poro_cand is not None:
                            cpore = best_poro_cand[1]
                        if cperm is None and best_perm_cand is not None:
                            cperm = best_perm_cand[1]

                    # Fallback 2: lookup well's merged CPORE/CPERM (within ±0.50m) or log PHIT & PERM_TRANS/PERM at nearest depth
                    near_rock_flag: Optional[int] = None
                    if s_depth > 0 or allowed_zones_set is not None:
                        try:
                            if well_df_cache is None:
                                well_df_cache = _get_filtered_well_df(project_id, wn)
                        except Exception:
                            pass
                    s_zone = _resolve_scal_sample_zone(s_depth, well_df_cache, anc)
                    if (
                        allowed_zones_set is not None
                        and s_zone not in allowed_zones_set
                    ):
                        continue
                    if s_depth > 0:
                        try:
                            if well_df_cache is None:
                                well_df_cache = _get_filtered_well_df(project_id, wn)
                            if (
                                well_df_cache is not None
                                and not well_df_cache.empty
                                and "DEPTH" in well_df_cache.columns
                            ):
                                depth_diff = (well_df_cache["DEPTH"] - s_depth).abs()
                                idx_near = depth_diff.idxmin()
                                near_row = well_df_cache.loc[idx_near]
                                for rf_col in ("ROCK_FLAG", "ROCK_FLAG_ML"):
                                    if rf_col in near_row and pd.notna(
                                        near_row[rf_col]
                                    ):
                                        rf_candidate = int(float(near_row[rf_col]))
                                        if rf_candidate >= 1:
                                            near_rock_flag = rf_candidate
                                            break

                                win_df = well_df_cache.loc[depth_diff <= 0.50]
                                if (
                                    cpore is None
                                    and not win_df.empty
                                    and "CPORE" in win_df.columns
                                ):
                                    valid_cp = pd.to_numeric(
                                        win_df["CPORE"], errors="coerce"
                                    )
                                    valid_cp = valid_cp[valid_cp > 0]
                                    if not valid_cp.empty:
                                        cp_idx = (
                                            (
                                                well_df_cache.loc[
                                                    valid_cp.index, "DEPTH"
                                                ]
                                                - s_depth
                                            )
                                            .abs()
                                            .idxmin()
                                        )
                                        cpore = float(valid_cp.loc[cp_idx])
                                if (
                                    cperm is None
                                    and not win_df.empty
                                    and "CPERM" in win_df.columns
                                ):
                                    valid_ck = pd.to_numeric(
                                        win_df["CPERM"], errors="coerce"
                                    )
                                    valid_ck = valid_ck[valid_ck > 0]
                                    if not valid_ck.empty:
                                        ck_idx = (
                                            (
                                                well_df_cache.loc[
                                                    valid_ck.index, "DEPTH"
                                                ]
                                                - s_depth
                                            )
                                            .abs()
                                            .idxmin()
                                        )
                                        cperm = float(valid_ck.loc[ck_idx])

                                if cpore is None:
                                    for pcol in ("CPORE", "PHIT"):
                                        if (
                                            pcol in near_row
                                            and pd.notna(near_row[pcol])
                                            and float(near_row[pcol]) > 0
                                        ):
                                            cpore = float(near_row[pcol])
                                            break
                                if cperm is None:
                                    for kcol in ("CPERM", "PERM_TRANS", "PERM", "K"):
                                        if (
                                            kcol in near_row
                                            and pd.notna(near_row[kcol])
                                            and float(near_row[kcol]) > 0
                                        ):
                                            cperm = float(near_row[kcol])
                                            break
                        except Exception:
                            pass

                    # Final sensible defaults if neither RCA nor log curve is present
                    if cpore is None:
                        cpore = 0.18
                    elif cpore > 1.0:
                        cpore = cpore / 100.0
                    if cperm is None:
                        cperm = 50.0
                    if not (0 < cpore < 1 and cperm > 0):
                        continue
                    ind_val_plug, hib_plug, _ = _eval_drt_indicator_scalar_or_array(
                        cpore, cperm, req.drt_method
                    )
                    _rt_raw2 = rock_typing(
                        ind_val_plug, req.cutoffs, higher_is_better=hib_plug
                    )
                    _rt_scalar2 = (
                        _rt_raw2.item() if hasattr(_rt_raw2, "item") else _rt_raw2
                    )
                    if not (
                        isinstance(_rt_scalar2, (int, float))
                        and math.isfinite(float(_rt_scalar2))
                    ):
                        rf_val = (
                            int(near_rock_flag) if near_rock_flag is not None else 1
                        )
                    else:
                        rf_val = int(_rt_scalar2)
                    if rf_val < 1:
                        rf_val = (
                            int(near_rock_flag) if near_rock_flag is not None else 1
                        )
                    if (
                        not np.isfinite(rf_val) or rf_val < 1
                    ) and near_rock_flag is not None:
                        rf_val = near_rock_flag
                    plug_id_norm = f"{wn}::{sname}"
                    if plug_id_norm in plug_rt_overrides:
                        rf_val = plug_rt_overrides[plug_id_norm]
                    pc_col = next(
                        (
                            c
                            for c in pc_df.columns
                            if c.upper() in ("PRESSURE", "PC", "PC_RES")
                        ),
                        None,
                    )
                    sw_col = next(
                        (
                            c
                            for c in pc_df.columns
                            if c.upper() in ("SATURATION", "SW", "SWN")
                        ),
                        None,
                    )
                    if not pc_col or not sw_col:
                        continue
                    sub_pc = pc_df[[pc_col, sw_col]].dropna()
                    if sub_pc.empty:
                        continue
                    pc_vals = pd.to_numeric(sub_pc[pc_col], errors="coerce").to_numpy(
                        dtype=float
                    )
                    sw_vals = pd.to_numeric(sub_pc[sw_col], errors="coerce").to_numpy(
                        dtype=float
                    )
                    valid_pc = (
                        np.isfinite(pc_vals)
                        & np.isfinite(sw_vals)
                        & (pc_vals > 0)
                        & (sw_vals > 0)
                    )
                    pc_vals = pc_vals[valid_pc]
                    sw_vals = sw_vals[valid_pc]
                    if len(pc_vals) < 1:
                        continue
                    if np.nanmax(sw_vals) > 1.5:
                        sw_vals = sw_vals / 100.0
                    sw_vals = np.clip(sw_vals, 0.01, 1.0)
                    # Determine experiment type
                    exp_type = "porous_plate"
                    col_map = {str(c).strip().upper(): c for c in pc_df.columns}
                    for tc in ("TYPE", "EXPERIMENT_TYPE", "METHOD", "TEST_TYPE"):
                        if tc in col_map:
                            vals = pc_df[col_map[tc]].dropna().astype(str).tolist()
                            if vals and vals[0].strip():
                                exp_type = vals[0].strip().lower()
                                break
                    if exp_type in ("porous_plate", "unknown", "", "none"):
                        s_meth = (
                            sample.get("experiment_type")
                            or sample.get("type")
                            or sample.get("method")
                        )
                        if s_meth and str(s_meth).strip():
                            exp_type = str(s_meth).strip().lower()

                    # Resolve per-plug lab fluid system and convert lab Pc -> reservoir Pc
                    (
                        fluid_sys,
                        ift_lab_plug,
                        theta_lab_plug,
                        lab_den,
                        res_num,
                    ) = _resolve_scal_fluid_system(
                        exp_type,
                        float(np.nanmax(pc_vals)),
                        req.ift,
                        req.theta,
                        plug_fluid_overrides.get(plug_id_norm),
                    )
                    pc_lab_vals = pc_vals.copy()
                    # Convert to reservoir Pc:  Pc_res = Pc_lab * (sigma_res*|cos(theta_res)|) / (sigma_lab*|cos(theta_lab)|)
                    pc_vals = pc_lab_vals * (res_num / lab_den)
                    swirr_src_mode = (
                        "poro_perm"
                        if str(getattr(req, "swirr_source", "lab_min") or "lab_min")
                        .strip()
                        .lower()
                        == "poro_perm"
                        else "lab_min"
                    )
                    swirr_calc_plug = _eval_swirr_scalar_from_config(
                        cpore, cperm, rf_val, getattr(req, "swirr_config", None)
                    )
                    if swirr_src_mode == "poro_perm":
                        eff_swirr = float(np.clip(swirr_calc_plug, 0.01, 0.85))
                        raw_swn = (sw_vals - eff_swirr) / max(0.05, 1.0 - eff_swirr)
                        swn_vals = np.clip(raw_swn, 0.005, 0.99)
                    else:
                        # Per-plug Lab Terminal Sw normalization: each sample is normalized by its own
                        # minimum/terminal lab Sw (with a 0.96 asymptote factor so the terminal point
                        # remains > 0 on log-log J fits).
                        # NOTE: This underestimates true Swirr when the lab test did not reach
                        # irreducible saturation (e.g. porous-plate limited to Pc < 100 psi).
                        # Prefer swirr_source='poro_perm' for a physically consistent Swirr.
                        sw_min_plug = float(np.nanmin(sw_vals))
                        eff_swirr = float(np.clip(sw_min_plug * 0.96, 0.01, 0.85))
                        raw_swn = (sw_vals - eff_swirr) / max(1.0 - eff_swirr, 0.05)
                        swn_vals = np.clip(raw_swn, 0.005, 0.99)
                    swirr_used_plug = eff_swirr
                    order_pc = np.argsort(pc_lab_vals)
                    pc_lab_vals = pc_lab_vals[order_pc]
                    pc_vals = pc_vals[order_pc]
                    sw_vals = sw_vals[order_pc]
                    swn_vals = swn_vals[order_pc]
                    for pt_idx, (pc_lab_v, pc_v, sw_v, swn_v) in enumerate(
                        zip(pc_lab_vals, pc_vals, sw_vals, swn_vals, strict=False)
                    ):
                        pt_id_norm = f"{wn}::{sname}::{pt_idx}"
                        is_pt_excl = (
                            pt_id_norm in excl_pt_set
                            or f"{wn}:{sname}::{pt_idx}" in excl_pt_set
                            or f"{wn}::{sname}::{round(float(pc_v), 2)}" in excl_pt_set
                            or f"{wn}:{sname}::{round(float(pc_v), 2)}" in excl_pt_set
                            or f"{wn}::{sname}::{round(float(pc_lab_v), 2)}"
                            in excl_pt_set
                        )
                        if not (0.004 <= swn_v <= 0.995 and pc_v > 0):
                            continue
                        # Compute Leverett-J from reservoir-converted Pc with the reservoir IFT/θ.
                        #
                        # J is dimensionless and fluid-system invariant:
                        #   J = Config.LEVERETT_J_CONST * Pc_res / (sigma_res * |cos(theta_res)|) * sqrt(k/phi)
                        #     = Config.LEVERETT_J_CONST * Pc_lab / (sigma_lab * |cos(theta_lab)|) * sqrt(k/phi)
                        #
                        # Using the reservoir-converted Pc (pc_v) with req.ift / req.theta ensures
                        # the SCAL calibration basis is identical to the SHF evaluation basis used
                        # in sw_shf_leverett_j(), regardless of the lab experiment type (air-brine,
                        # MICP, lab-oil/brine).  sw_shf_leverett_j() computes:
                        #   J_shf = Config.LEVERETT_J_CONST * Pc_reservoir / (req.ift * |cos(req.theta)|) * sqrt(k/phi)
                        # so using the same req.ift/theta here makes the two J spaces identical and
                        # Swn = (a / J_shf)^(1/b) gives physically consistent Sw predictions.
                        j_v = float(leverett_j(pc_v, req.ift, req.theta, cperm, cpore))
                        h_v = float(pc_v / grad_psi)
                        j_height_v = float(
                            h_v
                            * math.sqrt(
                                max(float(cperm), 0.0) / max(float(cpore), 1e-6)
                            )
                        )
                        bvw_v = float(cpore * sw_v)
                        if not (
                            math.isfinite(j_v)
                            and j_v > 0
                            and math.isfinite(h_v)
                            and math.isfinite(bvw_v)
                        ):
                            continue
                        pt_rf_val = point_rt_overrides.get(pt_id_norm, rf_val)
                        core_rows.append(
                            {
                                "ROCK_FLAG": int(pt_rf_val),
                                "PC": round(float(pc_v), 4),
                                "SW": round(float(sw_v), 4),
                                "SWN": round(float(swn_v), 4),
                                "SWIRR_CALC": round(float(swirr_used_plug), 4),
                                "J": round(float(j_v), 4),
                                "J_HEIGHT": round(float(j_height_v), 4),
                                "H": round(float(h_v), 4),
                                "BVW": round(float(bvw_v), 4),
                                "PHIT": round(float(cpore), 4),
                                "PERM": round(float(cperm), 4),
                                "Well": wn,
                                "Sample": str(sname),
                                "DEPTH": round(float(s_depth), 2),
                                "ZONE": s_zone,
                                "POINT_ID": pt_id_norm,
                                "PLUG_ID": plug_id_norm,
                                "FLUID_SYSTEM": fluid_sys,
                                "EXCLUDED": bool(is_pt_excl),
                            }
                        )

        has_real_scal = len(core_rows) > 0
        # Synthesize representative SCAL capillary pressure curves only in Lab SCAL mode when project has < 3 real SCAL points
        rf_arr_full = np.array(
            [int(r) if r is not None else -1 for r in rock_flags], dtype=int
        )
        default_well = well_names[0] if well_names else "Project"
        if calibration_source == "scal" and len(core_rows) < 3:
            for rf_int in reservoir_flags:
                existing_rf = [r for r in core_rows if int(r["ROCK_FLAG"]) == rf_int]
                if len(existing_rf) >= 3:
                    continue
                mask_rf = (
                    (rf_arr_full == rf_int)
                    & np.isfinite(phit_arr)
                    & np.isfinite(perm_arr)
                    & (phit_arr > 0)
                    & (perm_arr > 0)
                )
                p_med = (
                    float(np.nanmedian(phit_arr[mask_rf]))
                    if np.any(mask_rf)
                    else max(0.24 - 0.04 * (rf_int - 1), 0.06)
                )
                k_med = (
                    float(np.nanmedian(perm_arr[mask_rf]))
                    if np.any(mask_rf)
                    else max(250.0 / (4.0 ** (rf_int - 1)), 0.5)
                )
                swirr = float(np.clip(0.06 + 0.05 * (rf_int - 1), 0.05, 0.35))
                j_a = float(
                    np.clip(
                        0.12
                        * ((max(k_med, 0.01) / max(p_med, 0.01)) ** -0.06)
                        * (1.0 + 0.22 * (rf_int - 1)),
                        0.05,
                        0.65,
                    )
                )
                j_b = float(np.clip(0.24 + 0.06 * (rf_int - 1), 0.15, 0.65))
                cos_t = max(abs(math.cos(math.radians(req.theta))), 0.1)
                sqrt_kp = max(math.sqrt(max(k_med, 1e-4) / max(p_med, 1e-4)), 1e-3)
                for idx_pt, swn_v in enumerate(
                    (0.08, 0.14, 0.22, 0.32, 0.45, 0.60, 0.76, 0.90)
                ):
                    noise = 1.0 + 0.03 * ((-1.0) ** idx_pt)
                    j_v = float(j_a * (swn_v ** (-j_b)) * noise)
                    pc_v = float(
                        max((j_v * req.ift * cos_t) / (Config.LEVERETT_J_CONST * sqrt_kp), 0.05)
                    )
                    sw_v = float(np.clip(swirr + swn_v * (1.0 - swirr), 0.02, 0.99))
                    h_v = float(pc_v / grad_psi)
                    bvw_v = float(p_med * sw_v)
                    sname_syn = f"SYN_RT{rf_int}_{idx_pt + 1}"
                    core_rows.append(
                        {
                            "ROCK_FLAG": rf_int,
                            "PC": round(pc_v, 4),
                            "SW": round(sw_v, 4),
                            "SWN": round(float(swn_v), 4),
                            "SWIRR_CALC": round(float(swirr), 4),
                            "J": round(j_v, 4),
                            "H": round(h_v, 4),
                            "BVW": round(bvw_v, 4),
                            "PHIT": round(p_med, 4),
                            "PERM": round(k_med, 4),
                            "Well": default_well,
                            "Sample": sname_syn,
                            "DEPTH": round(1500.0 + rf_int * 25.0 + idx_pt * 2.0, 2),
                            "ZONE": "Unknown",
                            "POINT_ID": f"{default_well}::{sname_syn}::{idx_pt}",
                            "PLUG_ID": f"{default_well}::{sname_syn}",
                            "EXCLUDED": False,
                        }
                    )

        fwl_zone_map: Dict[str, float] = {}
        if req.fwl_by_zone:
            for zk, zv in req.fwl_by_zone.items():
                if zv is not None and math.isfinite(float(zv)):
                    fwl_zone_map[str(zk).strip()] = float(zv)

        try:
            well_dfs = _load_multi_well_dfs(project_id, well_names=req.well_names)
        except Exception:
            well_dfs = []

        scal_df = pd.DataFrame(core_rows)
        scal_df_fit = (
            scal_df[~scal_df["EXCLUDED"].astype(bool)]
            if (not scal_df.empty and "EXCLUDED" in scal_df.columns)
            else scal_df
        )
        if scal_df_fit.empty and not scal_df.empty:
            scal_df_fit = scal_df
        j_sat_mode = (
            "sw"
            if str(getattr(req, "j_sat_mode", "swn") or "swn").strip().lower() == "sw"
            else "swn"
        )
        all_expected_rts = (
            [str(r) for r in range(1, len(req.cutoffs or []) + 2)]
            if req.cutoffs
            else [str(r) for r in reservoir_flags]
        )
        scal_df_for_auto = (
            scal_df_fit.assign(ROCK_FLAG=1)
            if (fit_scope == "global" and not scal_df_fit.empty)
            else scal_df_fit
        )
        fits_swn: Dict[str, Dict[str, float]] = {}
        fits_sw: Dict[str, Dict[str, float]] = {}
        pseudo_j_payload: Optional[Dict[str, Any]] = None
        pseudo_j_df_full: Optional[pd.DataFrame] = None

        if calibration_source == "pseudo_j":
            with get_db() as session:
                try:
                    proj_pj = db_objects.Project.load(session, project_id=project_id)
                except Exception:
                    proj_pj = None
                pj_bundle = _build_pseudo_j_dataset(
                    project_id=project_id,
                    req=req,
                    well_dfs=well_dfs,
                    proj_shf=proj_pj,
                    fwl_zone_map=fwl_zone_map,
                    highest_flag=highest_flag,
                    allowed_zones_set=allowed_zones_set,
                    min_d_filter=min_d_filter,
                    max_d_filter=max_d_filter,
                    conv=conv,
                )
            pseudo_j_df_full = pj_bundle["df"]
            pj_plot_df = pj_bundle["plot_df"]
            pj_warnings = list(pj_bundle["warnings"])

            fit_res_sw = fit_pseudo_j_params(
                pseudo_j_df_full,
                sat_col="SW",
                j_col="J_PSEUDO",
                rock_flag_col="ROCK_FLAG",
                fit_scope=fit_scope,
                formulation=pseudo_j_form,
                use_binning=bool(getattr(req, "pseudo_j_use_binning", True)),
                n_bins=int(getattr(req, "pseudo_j_n_bins", 25)),
            )
            fit_res_swn = fit_pseudo_j_params(
                pseudo_j_df_full,
                sat_col="SWN",
                j_col="J_PSEUDO",
                rock_flag_col="ROCK_FLAG",
                fit_scope=fit_scope,
                formulation=pseudo_j_form,
                use_binning=bool(getattr(req, "pseudo_j_use_binning", True)),
                n_bins=int(getattr(req, "pseudo_j_n_bins", 25)),
            )
            active_pj_res = fit_res_sw if j_sat_mode == "sw" else fit_res_swn
            for w_msg in active_pj_res.get("warnings", []):
                if w_msg not in pj_warnings:
                    pj_warnings.append(w_msg)

            if fit_scope == "global":
                g_sw = next(iter(fit_res_sw["fits"].values()), None)
                if g_sw:
                    for r_key in all_expected_rts or ["1"]:
                        fits_sw[r_key] = dict(g_sw)
                g_swn = next(iter(fit_res_swn["fits"].values()), None)
                if g_swn:
                    for r_key in all_expected_rts or ["1"]:
                        fits_swn[r_key] = dict(g_swn)
            else:
                fits_sw = {k: dict(v) for k, v in fit_res_sw["fits"].items()}
                fits_swn = {k: dict(v) for k, v in fit_res_swn["fits"].items()}

            pseudo_j_payload = {
                "j": pj_plot_df["J_PSEUDO"].tolist(),
                "pc": pj_plot_df["PC"].tolist(),
                "h": pj_plot_df["H"].tolist(),
                "sw": pj_plot_df["SW"].tolist(),
                "swn": pj_plot_df["SWN"].tolist(),
                "swirr_calc": pj_plot_df["SWIRR_CALC"].tolist(),
                "poro": pj_plot_df["PORO"].tolist(),
                "perm": pj_plot_df["PERM"].tolist(),
                "rock_flags": [int(x) for x in pj_plot_df["ROCK_FLAG"].tolist()],
                "well_names": pj_plot_df["Well"].tolist(),
                "depths": pj_plot_df["DEPTH"].tolist(),
                "tvd": pj_plot_df["TVD"].tolist(),
                "zones": pj_plot_df["ZONE"].tolist(),
                "binned_sw": fit_res_sw.get("binned_points", []),
                "binned_swn": fit_res_swn.get("binned_points", []),
                "total_valid_points": int(len(pseudo_j_df_full)),
                "plotted_points": int(len(pj_plot_df)),
                "pair": pj_bundle["pair"],
                "formulation": pj_bundle["formulation"],
                "poro_col": pj_bundle["poro_col"],
                "sw_col": pj_bundle["sw_col"],
                "perm_col": pj_bundle["perm_col"],
                "warnings": pj_warnings,
            }
        elif model == "leverett_j" and not scal_df_for_auto.empty:
            raw_j_swn = auto_j_params(scal_df_for_auto)
            if fit_scope == "global" and raw_j_swn:
                g_param = raw_j_swn[0]
                g_entry = {
                    "a": float(g_param["a"]),
                    "b": float(g_param["b"]),
                    "rmse": float(g_param["rmse"]),
                    "r2": float(g_param.get("r2", 0.0)),
                    "count": int(g_param.get("count", 0)),
                }
                for r_key in all_expected_rts or ["1"]:
                    fits_swn[r_key] = dict(g_entry)
            else:
                for param in raw_j_swn:
                    fits_swn[str(param["ROCK_FLAG"])] = {
                        "a": float(param["a"]),
                        "b": float(param["b"]),
                        "rmse": float(param["rmse"]),
                        "r2": float(param.get("r2", 0.0)),
                        "count": int(param.get("count", 0)),
                    }
            scal_df_sw = scal_df_for_auto.assign(SWN=scal_df_for_auto["SW"])
            raw_j_sw = auto_j_params(scal_df_sw)
            if fit_scope == "global" and raw_j_sw:
                g_param_sw = raw_j_sw[0]
                g_entry_sw = {
                    "a": float(g_param_sw["a"]),
                    "b": float(g_param_sw["b"]),
                    "rmse": float(g_param_sw["rmse"]),
                    "r2": float(g_param_sw.get("r2", 0.0)),
                    "count": int(g_param_sw.get("count", 0)),
                }
                for r_key in all_expected_rts or ["1"]:
                    fits_sw[r_key] = dict(g_entry_sw)
            else:
                for param in raw_j_sw:
                    fits_sw[str(param["ROCK_FLAG"])] = {
                        "a": float(param["a"]),
                        "b": float(param["b"]),
                        "rmse": float(param["rmse"]),
                        "r2": float(param.get("r2", 0.0)),
                        "count": int(param.get("count", 0)),
                    }

        fits: Dict[str, Dict[str, float]] = {}
        if req.fits:
            for k_rf, v_fit in req.fits.items():
                if isinstance(v_fit, dict):
                    fits[str(k_rf)] = {
                        str(pk): float(pv)
                        for pk, pv in v_fit.items()
                        if pv is not None
                        and isinstance(pv, (int, float))
                        and not isinstance(pv, bool)
                        and math.isfinite(float(pv))
                    }
            if fit_scope == "global" and fits:
                shared_src = (
                    fits.get("global") or fits.get("1") or next(iter(fits.values()))
                )
                fits = {
                    r_key: dict(shared_src)
                    for r_key in (all_expected_rts or list(fits.keys()) or ["1"])
                }

        if not fits:
            if req.leverett_a is not None and req.leverett_b is not None:
                a_override = float(req.leverett_a)
                b_override = abs(float(req.leverett_b))
                for rf_int in reservoir_flags:
                    fits[str(rf_int)] = {
                        "a": round(a_override, 4),
                        "b": round(b_override, 4),
                        "rmse": 0.0,
                        "r2": 1.0,
                        "count": 0,
                    }
            elif calibration_source == "pseudo_j":
                src_fits = fits_sw if j_sat_mode == "sw" else fits_swn
                for rf_k, f_val in src_fits.items():
                    fits[rf_k] = dict(f_val)
            elif not scal_df_for_auto.empty:
                if model == "skelt_harrison":
                    raw_skelt = auto_skelt_harrison_params(scal_df_for_auto)
                    if fit_scope == "global" and raw_skelt:
                        gp = raw_skelt[0]
                        ge = {
                            "a": float(gp["a"]),
                            "b": float(gp["b"]),
                            "c": float(gp["c"]),
                            "d": float(gp["d"]),
                            "rmse": float(gp["rmse"]),
                            "r2": float(gp.get("r2", 0.0)),
                            "count": int(gp.get("count", 0)),
                        }
                        for r_key in all_expected_rts or ["1"]:
                            fits[r_key] = dict(ge)
                    else:
                        for param in raw_skelt:
                            fits[str(param["ROCK_FLAG"])] = {
                                "a": float(param["a"]),
                                "b": float(param["b"]),
                                "c": float(param["c"]),
                                "d": float(param["d"]),
                                "rmse": float(param["rmse"]),
                                "r2": float(param.get("r2", 0.0)),
                                "count": int(param.get("count", 0)),
                            }
                elif model == "cuddy":
                    raw_cuddy = auto_cuddy_params(scal_df_for_auto)
                    if fit_scope == "global" and raw_cuddy:
                        gp = raw_cuddy[0]
                        ge = {
                            "a": float(gp["a"]),
                            "b": float(gp["b"]),
                            "rmse": float(gp["rmse"]),
                            "r2": float(gp.get("r2", 0.0)),
                            "count": int(gp.get("count", 0)),
                        }
                        for r_key in all_expected_rts or ["1"]:
                            fits[r_key] = dict(ge)
                    else:
                        for param in raw_cuddy:
                            fits[str(param["ROCK_FLAG"])] = {
                                "a": float(param["a"]),
                                "b": float(param["b"]),
                                "rmse": float(param["rmse"]),
                                "r2": float(param.get("r2", 0.0)),
                                "count": int(param.get("count", 0)),
                            }
                else:
                    src_fits = fits_sw if j_sat_mode == "sw" else fits_swn
                    for rf_k, f_val in src_fits.items():
                        fits[rf_k] = dict(f_val)

        # Ensure all defined rock types exist in fits
        if fits and all_expected_rts:
            fallback_fit = next(
                iter(fits.values()),
                {"a": 0.2, "b": 0.3, "rmse": 0.0, "r2": 0.0, "count": 0},
            )
            for r_key in all_expected_rts:
                if r_key not in fits:
                    numeric_keys = [k for k in fits.keys() if k.isdigit()]
                    if numeric_keys and r_key.isdigit():
                        nearest_key = min(
                            numeric_keys, key=lambda k: abs(int(k) - int(r_key))
                        )
                        fits[r_key] = {
                            **fits[nearest_key],
                            "rmse": 0.0,
                            "r2": 0.0,
                            "count": 0,
                        }
                    else:
                        fits[r_key] = {
                            **fallback_fit,
                            "rmse": 0.0,
                            "r2": 0.0,
                            "count": 0,
                        }

        # Recompute fit diagnostics (rmse, r2, count) against active calibration points
        if (
            calibration_source == "pseudo_j"
            and pseudo_j_df_full is not None
            and not pseudo_j_df_full.empty
            and fits
        ):
            pj_sat_col = "SW" if j_sat_mode == "sw" else "SWN"
            for rf_key, fit_entry in list(fits.items()):
                try:
                    rf_int = int(rf_key)
                except ValueError:
                    continue
                sub_pj = (
                    pseudo_j_df_full
                    if fit_scope == "global"
                    else pseudo_j_df_full[pseudo_j_df_full["ROCK_FLAG"] == rf_int]
                )
                if sub_pj.empty:
                    continue
                a_f = float(fit_entry.get("a", 0.2))
                b_f = abs(float(fit_entry.get("b", 0.3)))
                sw_v = sub_pj[pj_sat_col].to_numpy(dtype=float)
                j_v = sub_pj["J_PSEUDO"].to_numpy(dtype=float)
                valid_m = np.isfinite(sw_v) & np.isfinite(j_v) & (sw_v > 0) & (j_v > 0)
                if np.any(valid_m):
                    sw_m = sw_v[valid_m]
                    j_m = j_v[valid_m]
                    j_pred = np.clip(
                        a_f * np.power(np.clip(sw_m, 1e-4, 1.0), -b_f), 1e-8, 1e12
                    )
                    y_log = np.log(np.clip(j_m, 1e-8, 1e12))
                    yp_log = np.log(j_pred)
                    ss_res = float(np.sum((y_log - yp_log) ** 2))
                    ss_tot = float(np.sum((y_log - float(np.mean(y_log))) ** 2))
                    r2_v = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
                    sw_pred = np.clip(
                        np.power(
                            np.clip(a_f / np.maximum(j_m, 1e-8), 1e-12, 1e12),
                            1.0 / max(b_f, 1e-4),
                        ),
                        0.0,
                        1.0,
                    )
                    sw_rmse_v = float(np.sqrt(np.mean((sw_m - sw_pred) ** 2)))
                    fit_entry["a"] = round(a_f, 4)
                    fit_entry["b"] = round(b_f, 4)
                    fit_entry["rmse"] = round(sw_rmse_v, 4)
                    fit_entry["sw_rmse"] = round(sw_rmse_v, 4)
                    fit_entry["r2"] = round(r2_v, 4)
                    fit_entry["count"] = int(np.sum(valid_m))
        elif calibration_source == "scal" and not scal_df_fit.empty and fits:
            j_sat_col = "SW" if j_sat_mode == "sw" else "SWN"
            for rf_key, fit_entry in list(fits.items()):
                try:
                    rf_int = int(rf_key)
                except ValueError:
                    continue
                sub_scal = (
                    scal_df_fit
                    if fit_scope == "global"
                    else scal_df_fit[scal_df_fit["ROCK_FLAG"] == rf_int]
                )
                if sub_scal.empty:
                    continue
                a_f = float(fit_entry.get("a", 0.2))
                b_f = abs(float(fit_entry.get("b", 0.3)))
                if model == "skelt_harrison":
                    c_f = float(fit_entry.get("c", 1.5))
                    d_f = float(fit_entry.get("d", 1.5))
                    y_true = sub_scal["SW"].to_numpy(dtype=float)
                    y_pred = np.asarray(
                        skelt_harrison_func(
                            sub_scal["H"].to_numpy(dtype=float), a_f, b_f, c_f, d_f
                        ),
                        dtype=float,
                    )
                    fit_entry["c"] = round(c_f, 4)
                    fit_entry["d"] = round(d_f, 4)
                elif model == "cuddy":
                    y_true = sub_scal["BVW"].to_numpy(dtype=float)
                    y_pred = np.asarray(
                        cuddy_func(sub_scal["PC"].to_numpy(dtype=float), a_f, b_f),
                        dtype=float,
                    )
                else:
                    y_true = sub_scal["J"].to_numpy(dtype=float)
                    y_pred = np.asarray(
                        inv_power_law_func(
                            sub_scal[j_sat_col].to_numpy(dtype=float), a_f, b_f
                        ),
                        dtype=float,
                    )
                valid_m = np.isfinite(y_true) & np.isfinite(y_pred)
                if np.any(valid_m):
                    yt = y_true[valid_m]
                    yp = y_pred[valid_m]
                    if model == "leverett_j":
                        swn_m = sub_scal[j_sat_col].to_numpy(dtype=float)[valid_m]
                        pos_m = (yt > 0) & (yp > 0) & (swn_m > 0)
                        if np.any(pos_m):
                            yt_p = yt[pos_m]
                            yp_p = yp[pos_m]
                            swn_p = swn_m[pos_m]
                            y_log = np.log(np.clip(yt_p, 1e-8, 1e8))
                            yp_log = np.log(np.clip(yp_p, 1e-8, 1e8))
                            res_log = y_log - yp_log
                            med_r = float(np.median(res_log))
                            mad_r = float(np.median(np.abs(res_log - med_r)))
                            sig_r = max(1.4826 * mad_r, 0.15)
                            u_r = np.abs(res_log - med_r) / (2.0 * sig_r)
                            w_out = np.where(
                                u_r < 1.0,
                                (1.0 - u_r**2) ** 2,
                                0.02 / np.maximum(u_r**2, 1.0),
                            )
                            w_edge = np.where(
                                (swn_p >= 0.06) & (swn_p <= 0.88),
                                1.0,
                                np.where((swn_p <= 0.04) | (swn_p >= 0.93), 0.05, 0.25),
                            )
                            w_tot = w_out * w_edge
                            w_tot = w_tot / max(float(np.sum(w_tot)), 1e-12)
                            rmse_v = float(
                                np.sqrt(np.sum(w_tot * ((yt_p - yp_p) ** 2)))
                            )
                            ym_log = float(np.sum(w_tot * y_log))
                            ss_res = float(np.sum(w_tot * ((y_log - yp_log) ** 2)))
                            ss_tot = float(np.sum(w_tot * ((y_log - ym_log) ** 2)))
                            r2_v = (
                                max(0.0, 1.0 - ss_res / ss_tot)
                                if ss_tot > 1e-12
                                else 0.0
                            )
                        else:
                            rmse_v = float(np.sqrt(np.mean((yt - yp) ** 2)))
                            r2_v = 0.0
                    else:
                        rmse_v = float(np.sqrt(np.mean((yt - yp) ** 2)))
                        ss_res = float(np.sum((yt - yp) ** 2))
                        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
                        r2_v = (
                            max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
                        )
                    fit_entry["a"] = round(a_f, 4)
                    fit_entry["b"] = round(b_f, 4)
                    fit_entry["rmse"] = round(rmse_v, 4)
                    fit_entry["r2"] = round(r2_v, 4)
                    fit_entry["count"] = int(np.sum(valid_m))

        if model == "leverett_j":
            if j_sat_mode == "sw":
                fits_sw = {k: dict(v) for k, v in fits.items()}
                for k, v in fits.items():
                    if k not in fits_swn:
                        fits_swn[k] = dict(v)
            else:
                fits_swn = {k: dict(v) for k, v in fits.items()}
                for k, v in fits.items():
                    if k not in fits_sw:
                        fits_sw[k] = dict(v)

        # Build per-RT median lab Swirr fallback so Swn -> Sw un-normalization is consistent when swirr_source == 'lab_min'
        scal_swirr_by_rt: Dict[str, float] = {}
        if not scal_df_fit.empty and "SWIRR_CALC" in scal_df_fit.columns:
            swirr_all = pd.to_numeric(
                scal_df_fit["SWIRR_CALC"], errors="coerce"
            ).dropna()
            swirr_global_med = float(swirr_all.median()) if not swirr_all.empty else 0.0
            for rf_k_s, grp_s in scal_df_fit.groupby("ROCK_FLAG"):
                sw_g = pd.to_numeric(grp_s["SWIRR_CALC"], errors="coerce").dropna()
                if not sw_g.empty:
                    scal_swirr_by_rt[str(int(rf_k_s))] = float(
                        np.clip(sw_g.median(), 0.0, 0.85)
                    )
            if swirr_global_med > 0:
                scal_swirr_by_rt["_global"] = float(
                    np.clip(swirr_global_med, 0.0, 0.85)
                )

        # Build fallback permeability per rock flag for continuous log evaluation (Lab SCAL mode only)
        rf_fallback_perm: Dict[str, float] = {}
        for rf_int in reservoir_flags:
            mask_rf = (rf_arr_full == rf_int) & np.isfinite(perm_arr) & (perm_arr > 0)
            if np.any(mask_rf):
                rf_fallback_perm[str(rf_int)] = float(np.nanmedian(perm_arr[mask_rf]))
            else:
                rf_fallback_perm[str(rf_int)] = max(250.0 / (4.0 ** (rf_int - 1)), 0.5)

        out_well_names: List[str] = []
        out_depths: List[float] = []
        out_tvd: List[Optional[float]] = []
        out_zones: List[str] = []
        out_phit: List[Optional[float]] = []
        out_perm: List[Optional[float]] = []
        out_rock_flags: List[Optional[int]] = []
        out_shf: List[Optional[float]] = []
        by_well_shf: Dict[str, List[Dict[str, Any]]] = {}
        skipped_no_tvd_wells: List[str] = []
        wells_with_tvd: set[str] = set()

        with get_db() as session:
            try:
                proj_shf = db_objects.Project.load(session, project_id=project_id)
            except Exception:
                proj_shf = None

            for w_df in well_dfs:
                if w_df.empty or "DEPTH" not in w_df.columns:
                    continue
                wn = str(w_df["WELL_NAME"].iloc[0])
                w_sorted = w_df.sort_values("DEPTH").reset_index(drop=True)
                md_arr = pd.to_numeric(w_sorted["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )

                anc_w: Dict[str, Any] = {}
                if proj_shf is not None:
                    try:
                        anc_w = (
                            proj_shf.get_well_ancillary_data(
                                resolve_db_well_name(project_id, wn)
                            )
                            or {}
                        )
                    except Exception:
                        anc_w = {}

                surveys_df = (
                    anc_w.get("well_surveys")
                    if "well_surveys" in anc_w
                    else anc_w.get("directional_surveys")
                )
                if isinstance(surveys_df, list):
                    surveys_df = pd.DataFrame(surveys_df)

                tvd_arr_w = _resolve_well_tvd_array(md_arr, w_sorted, surveys_df)
                if np.isfinite(tvd_arr_w).sum() < 2:
                    skipped_no_tvd_wells.append(wn)
                    continue
                wells_with_tvd.add(wn)

                # Continuous porosity: match Pseudo-J pair (PHIE or PHIT) when calibration_source == 'pseudo_j'
                p_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
                if calibration_source == "pseudo_j" and pseudo_j_pair == "phie_swe":
                    poro_eval_cols = ("PHIE", "PHIE_EFF")
                elif calibration_source == "pseudo_j":
                    poro_eval_cols = ("PHIT", "POROSITY", "POR")
                else:
                    poro_eval_cols = ("PHIT", "POROSITY", "POR", "CPORE", "CORE_POR")
                for pcol in poro_eval_cols:
                    if pcol in w_sorted.columns:
                        ps = pd.to_numeric(w_sorted[pcol], errors="coerce")
                        ps = ps.where(ps > 0, np.nan)
                        if ps.notna().any() and float(ps.median()) > 1.0:
                            ps = ps / 100.0
                        p_s = p_s.combine_first(ps)

                # Continuous permeability: strictly PERM_TRANS in Pseudo-J mode; fallback chain in Lab SCAL mode
                k_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
                perm_eval_cols = (
                    ("PERM_TRANS",)
                    if calibration_source == "pseudo_j"
                    else (
                        "PERM_TRANS",
                        "PERM",
                        "KLOGH",
                        "PERMEABILITY",
                        "K",
                        "CPERM",
                        "CORE_PERM",
                    )
                )
                for kcol in perm_eval_cols:
                    if kcol in w_sorted.columns:
                        ks = pd.to_numeric(w_sorted[kcol], errors="coerce")
                        ks = ks.where(ks > 0, np.nan)
                        k_s = k_s.combine_first(ks)

                swirr_curve_s = (
                    pd.to_numeric(w_sorted["SWIRR"], errors="coerce")
                    if "SWIRR" in w_sorted.columns
                    else pd.Series(np.nan, index=w_sorted.index, dtype=float)
                )

                # Continuous rock flag
                rf_src = str(req.rock_flag_source or "").strip().lower()
                rf_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
                if rf_src == "cutoff_only":
                    rf_cols = ("ROCK_FLAG_CUTOFF", "ROCK_FLAG", "DRT")
                elif rf_src == "full_ml":
                    rf_cols = ("ROCK_FLAG_ML", "ROCK_FLAG", "ROCK_FLAG_CUTOFF", "DRT")
                else:
                    rf_cols = ("ROCK_FLAG", "ROCK_FLAG_ML", "ROCK_FLAG_CUTOFF", "DRT")
                for rcol in rf_cols:
                    if rcol in w_sorted.columns:
                        rs = pd.to_numeric(w_sorted[rcol], errors="coerce")
                        rs = rs.where(rs >= 1, np.nan)
                        rf_s = rf_s.combine_first(rs)

                # On-the-fly DRT fallback where rf_s is still NaN and p_s & k_s are valid
                need_rf = rf_s.isna() & (p_s > 0) & (p_s < 1.0) & (k_s > 0)
                if need_rf.any():
                    ind_v, hib_w, _ = _eval_drt_indicator_scalar_or_array(
                        p_s[need_rf].to_numpy(dtype=float),
                        k_s[need_rf].to_numpy(dtype=float),
                        req.drt_method,
                    )
                    rf_calc = rock_typing(
                        ind_v, cut_offs=req.cutoffs, higher_is_better=hib_w
                    )
                    rf_s.loc[need_rf] = pd.Series(
                        np.asarray(rf_calc, dtype=float), index=w_sorted.index[need_rf]
                    ).where(lambda s: s >= 1, np.nan)

                z_list_w = (
                    w_sorted["ZONES"].fillna("Unknown").astype(str).tolist()
                    if "ZONES" in w_sorted.columns
                    else ["Unknown"] * len(w_sorted)
                )

                # Build co-depth-aware zone interval FWL overrides from formation_tops if fwl_zone_map is used
                top_fwl_intervals: List[Tuple[float, float, float]] = []
                if fwl_zone_map:
                    tops_raw_w = anc_w.get("formation_tops")
                    if isinstance(tops_raw_w, pd.DataFrame) and not tops_raw_w.empty:
                        t_recs = tops_raw_w.to_dict(orient="records")
                    elif isinstance(tops_raw_w, list):
                        t_recs = tops_raw_w
                    else:
                        t_recs = []
                    u_depths = sorted(
                        {
                            float(tr["depth"])
                            for tr in t_recs
                            if tr.get("depth") is not None
                            and not pd.isna(tr.get("depth"))
                        }
                    )
                    for tr in t_recs:
                        tn = str(tr.get("name") or "").strip()
                        td = tr.get("depth")
                        if tn in fwl_zone_map and td is not None and not pd.isna(td):
                            td_f = float(td)
                            nxt_d = next(
                                (ud for ud in u_depths if ud > td_f + 0.5),
                                float("inf"),
                            )
                            top_fwl_intervals.append((td_f, nxt_d, fwl_zone_map[tn]))

                p_list_w = p_s.tolist()
                k_list_w = k_s.tolist()
                rf_list_w = rf_s.tolist()

                gas_flag_s_w = pd.Series(0, index=w_sorted.index, dtype=int)
                if "GAS_FLAG" in w_sorted.columns:
                    gas_flag_s_w = (
                        pd.to_numeric(w_sorted["GAS_FLAG"], errors="coerce")
                        .fillna(0)
                        .astype(int)
                    )
                elif "FLUID_TYPE" in w_sorted.columns:
                    gas_flag_s_w = (
                        w_sorted["FLUID_TYPE"].astype(str).str.upper() == "GAS"
                    ).astype(int)
                elif "VGAS" in w_sorted.columns:
                    gas_flag_s_w = (
                        pd.to_numeric(w_sorted["VGAS"], errors="coerce").fillna(0.0)
                        > 0.01
                    ).astype(int)

                rho_hc_s_w = pd.Series(np.nan, index=w_sorted.index, dtype=float)
                if "RHO_HC" in w_sorted.columns:
                    rho_hc_s_w = pd.to_numeric(w_sorted["RHO_HC"], errors="coerce")

                gas_list_w = gas_flag_s_w.tolist()
                rho_list_w = rho_hc_s_w.tolist()
                swirr_list_w = swirr_curve_s.tolist()
                well_rows_shf: List[Dict[str, Any]] = []

                for md_v, tvd_v, p_v, k_v, rf_v, zn_v, gas_v, rho_v, swirr_cv in zip(
                    md_arr.tolist(),
                    tvd_arr_w.tolist(),
                    p_list_w,
                    k_list_w,
                    rf_list_w,
                    z_list_w,
                    gas_list_w,
                    rho_list_w,
                    swirr_list_w,
                    strict=False,
                ):
                    if (
                        md_v is None
                        or pd.isna(md_v)
                        or tvd_v is None
                        or pd.isna(tvd_v)
                        or not math.isfinite(float(tvd_v))
                    ):
                        continue
                    has_p = (
                        p_v is not None
                        and not pd.isna(p_v)
                        and math.isfinite(float(p_v))
                        and float(p_v) > 0
                    )
                    has_k = (
                        k_v is not None
                        and not pd.isna(k_v)
                        and math.isfinite(float(k_v))
                        and float(k_v) > 0
                    )
                    has_rf = (
                        rf_v is not None
                        and not pd.isna(rf_v)
                        and math.isfinite(float(rf_v))
                        and int(round(float(rf_v))) >= 1
                    )
                    if not has_p and not has_rf:
                        continue

                    rf_int_v = int(round(float(rf_v))) if has_rf else None
                    rf_key = str(rf_int_v) if rf_int_v is not None else None
                    is_non_res = (
                        (
                            rf_int_v is not None
                            and highest_flag is not None
                            and rf_int_v == highest_flag
                        )
                        or rf_key is None
                        or rf_key not in fits
                    )

                    zn_clean = str(zn_v or "Unknown").strip()
                    eff_fwl = fwl_zone_map.get(zn_clean)
                    if eff_fwl is None and top_fwl_intervals:
                        for t_start, t_end, fwl_ov in top_fwl_intervals:
                            if t_start <= float(md_v) < t_end:
                                eff_fwl = fwl_ov
                                break
                    if eff_fwl is None:
                        eff_fwl = req.fwl

                    tvd_f = float(tvd_v)
                    p_f = float(p_v) if has_p else 0.0
                    if calibration_source == "pseudo_j":
                        if not has_k:
                            continue
                        k_f = float(k_v)
                    else:
                        k_f = (
                            float(k_v)
                            if has_k
                            else rf_fallback_perm.get(rf_key or "", 10.0)
                        )

                    if is_non_res or p_f <= 0.005:
                        shf_clean: Optional[float] = 1.0
                    else:
                        fit_p = fits[rf_key]
                        a = float(fit_p.get("a", 0.2))
                        b = abs(float(fit_p.get("b", 0.3)))

                        # Resolve effective hydrocarbon gradient & IFT based on fluid system and single-well logs
                        is_gas = str(
                            getattr(req, "fluid_system", "auto") or "auto"
                        ).strip().lower() == "gas" or (
                            bool(getattr(req, "use_fluid_typing", True))
                            and (
                                (gas_v == 1)
                                or (pd.notna(rho_v) and 0.02 < float(rho_v) <= 0.40)
                            )
                        )
                        sample_ghc = (
                            float(getattr(req, "ggas", 0.15))
                            if is_gas
                            else float(req.ghc)
                        )
                        if (
                            bool(getattr(req, "use_fluid_typing", True))
                            and pd.notna(rho_v)
                            and 0.05 <= float(rho_v) <= 0.95
                        ):
                            sample_ghc = float(rho_v)
                        sample_ift = (
                            float(getattr(req, "ift_gas", 70.0))
                            if is_gas
                            else float(req.ift)
                        )

                        if calibration_source == "pseudo_j":
                            swirr_log_v = 0.0
                            if j_sat_mode == "swn":
                                if (
                                    swirr_cv is not None
                                    and not pd.isna(swirr_cv)
                                    and math.isfinite(float(swirr_cv))
                                ):
                                    swirr_log_v = float(
                                        np.clip(float(swirr_cv), 0.01, 0.85)
                                    )
                                else:
                                    swirr_log_v = _eval_swirr_scalar_from_config(
                                        p_f,
                                        k_f,
                                        rf_int_v,
                                        getattr(req, "swirr_config", None),
                                    )
                            shf_raw = float(
                                sw_shf_pseudo_j(
                                    perm=k_f,
                                    poro=p_f,
                                    depth=tvd_f,
                                    fwl=eff_fwl,
                                    a=a,
                                    b=b,
                                    gw=req.gw,
                                    ghc=sample_ghc,
                                    ift=sample_ift,
                                    theta=req.theta,
                                    swirr=swirr_log_v,
                                    unit=req.unit,
                                    formulation=pseudo_j_form,
                                )
                            )
                        elif model == "skelt_harrison":
                            c = float(fit_p.get("c", 1.5))
                            d_param = float(fit_p.get("d", 1.5))
                            shf_raw = float(
                                sw_skelt_harrison(tvd_f, eff_fwl, a, b, c, d_param)
                            )
                        elif model == "cuddy":
                            shf_raw = float(
                                sw_shf_cuddy(
                                    p_f,
                                    tvd_f,
                                    eff_fwl,
                                    req.gw,
                                    sample_ghc,
                                    a,
                                    b,
                                    unit=req.unit,
                                )
                            )
                        else:
                            swirr_log_v = 0.0
                            if j_sat_mode == "swn":
                                swirr_src_str = (
                                    str(
                                        getattr(req, "swirr_source", "lab_min")
                                        or "lab_min"
                                    )
                                    .strip()
                                    .lower()
                                )
                                if swirr_src_str == "poro_perm":
                                    swirr_log_v = _eval_swirr_scalar_from_config(
                                        p_f,
                                        k_f,
                                        rf_int_v,
                                        getattr(req, "swirr_config", None),
                                    )
                                else:
                                    swirr_log_v = scal_swirr_by_rt.get(
                                        rf_key or "",
                                        scal_swirr_by_rt.get("_global", 0.0),
                                    )
                            shf_raw = float(
                                sw_shf_leverett_j(
                                    k_f,
                                    p_f,
                                    tvd_f,
                                    eff_fwl,
                                    sample_ift,
                                    req.theta,
                                    req.gw,
                                    sample_ghc,
                                    a,
                                    b,
                                    swirr=swirr_log_v,
                                    unit=req.unit,
                                )
                            )
                        shf_clean = (
                            round(float(np.clip(shf_raw, 0.0, 1.0)), 5)
                            if math.isfinite(shf_raw)
                            else None
                        )

                    if shf_clean is not None:
                        well_rows_shf.append(
                            {"DEPTH": round(float(md_v), 4), "SHF": shf_clean}
                        )
                        out_well_names.append(wn)
                        out_depths.append(round(float(md_v), 4))
                        out_tvd.append(round(tvd_f, 2))
                        out_zones.append(zn_clean)
                        out_phit.append(round(p_f, 5) if has_p else None)
                        out_perm.append(round(k_f, 5) if has_k else None)
                        out_rock_flags.append(rf_int_v)
                        out_shf.append(shf_clean)

                if well_rows_shf:
                    by_well_shf[wn] = well_rows_shf

        # Fallback to fzi_data if well_dfs produced no TVD rows
        if not wells_with_tvd:
            zones = fzi_data.get("zones") or ["Unknown"] * len(depths)
            tvd_list = fzi_data.get("tvd") or [None] * len(depths)
            if len(tvd_list) != len(depths):
                tvd_list = [None] * len(depths)
            has_any_tvd = any(
                tvd_v is not None and math.isfinite(float(tvd_v)) for tvd_v in tvd_list
            )
            if not has_any_tvd:
                raise ValueError(
                    "TVD is required for Saturation Height Function (SHF) calculation. "
                    "None of the selected wells have a TVD curve or directional survey."
                )
            for wn_f, p, k, d, tvd_v, rf, zn in zip(
                well_names,
                phit_arr,
                perm_arr,
                depths,
                tvd_list,
                rock_flags,
                zones,
                strict=False,
            ):
                if tvd_v is None or not math.isfinite(float(tvd_v)):
                    continue
                rf_key = str(int(rf)) if rf is not None else None
                is_non_res = (
                    (
                        rf is not None
                        and highest_flag is not None
                        and int(rf) == highest_flag
                    )
                    or rf_key is None
                    or rf_key not in fits
                )
                if is_non_res:
                    shf_v = 1.0
                else:
                    fit_p = fits[rf_key]
                    a = float(fit_p.get("a", 0.2))
                    b = abs(float(fit_p.get("b", 0.3)))
                    if model == "skelt_harrison":
                        c = float(fit_p.get("c", 1.5))
                        d_param = float(fit_p.get("d", 1.5))
                        shf_v = float(
                            sw_skelt_harrison(float(tvd_v), req.fwl, a, b, c, d_param)
                        )
                    elif model == "cuddy":
                        shf_v = float(
                            sw_shf_cuddy(
                                float(p) if p is not None else 0.0,
                                float(tvd_v),
                                req.fwl,
                                req.gw,
                                req.ghc,
                                a,
                                b,
                                unit=req.unit,
                            )
                        )
                    else:
                        shf_v = float(
                            sw_shf_leverett_j(
                                float(k) if k is not None else 10.0,
                                float(p) if p is not None else 0.0,
                                float(tvd_v),
                                req.fwl,
                                req.ift,
                                req.theta,
                                req.gw,
                                req.ghc,
                                a,
                                b,
                                unit=req.unit,
                            )
                        )
                shf_c = (
                    round(float(np.clip(shf_v, 0.0, 1.0)), 5)
                    if math.isfinite(shf_v)
                    else None
                )
                if shf_c is not None and d is not None:
                    by_well_shf.setdefault(str(wn_f), []).append(
                        {"DEPTH": float(d), "SHF": shf_c}
                    )
                    out_well_names.append(str(wn_f))
                    out_depths.append(float(d))
                    out_tvd.append(round(float(tvd_v), 2))
                    out_zones.append(str(zn))
                    out_phit.append(float(p) if math.isfinite(float(p)) else None)
                    out_perm.append(float(k) if math.isfinite(float(k)) else None)
                    out_rock_flags.append(int(rf) if rf is not None else None)
                    out_shf.append(shf_c)

        saved_wells = 0
        for wn, rows in by_well_shf.items():
            if req.save:
                _save_curves_to_well(project_id, wn, pd.DataFrame(rows))
            else:
                _update_in_memory_well_cache(project_id, wn, pd.DataFrame(rows))
        if req.save:
            saved_wells = len(by_well_shf)

        scal_payload = {
            "pc": scal_df["PC"].tolist() if not scal_df.empty else [],
            "sw": scal_df["SW"].tolist() if not scal_df.empty else [],
            "swn": scal_df["SWN"].tolist() if not scal_df.empty else [],
            "swirr_calc": (
                scal_df["SWIRR_CALC"].tolist()
                if (not scal_df.empty and "SWIRR_CALC" in scal_df.columns)
                else []
            ),
            "j": scal_df["J"].tolist() if not scal_df.empty else [],
            "j_height": (
                scal_df["J_HEIGHT"].tolist()
                if (not scal_df.empty and "J_HEIGHT" in scal_df.columns)
                else []
            ),
            "h": scal_df["H"].tolist() if not scal_df.empty else [],
            "bvw": scal_df["BVW"].tolist() if not scal_df.empty else [],
            "phit": scal_df["PHIT"].tolist() if not scal_df.empty else [],
            "perm": scal_df["PERM"].tolist() if not scal_df.empty else [],
            "rock_flags": [int(x) for x in scal_df["ROCK_FLAG"].tolist()]
            if not scal_df.empty
            else [],
            "well_names": scal_df["Well"].tolist() if not scal_df.empty else [],
            "samples": scal_df["Sample"].tolist() if not scal_df.empty else [],
            "depths": (
                scal_df["DEPTH"].tolist()
                if (not scal_df.empty and "DEPTH" in scal_df.columns)
                else []
            ),
            "zones": (
                scal_df["ZONE"].tolist()
                if (not scal_df.empty and "ZONE" in scal_df.columns)
                else []
            ),
            "point_ids": (
                scal_df["POINT_ID"].tolist()
                if (not scal_df.empty and "POINT_ID" in scal_df.columns)
                else []
            ),
            "plug_ids": (
                scal_df["PLUG_ID"].tolist()
                if (not scal_df.empty and "PLUG_ID" in scal_df.columns)
                else []
            ),
            "fluid_systems": (
                scal_df["FLUID_SYSTEM"].tolist()
                if (not scal_df.empty and "FLUID_SYSTEM" in scal_df.columns)
                else []
            ),
            "excluded": (
                [bool(x) for x in scal_df["EXCLUDED"].tolist()]
                if (not scal_df.empty and "EXCLUDED" in scal_df.columns)
                else []
            ),
        }

        return {
            "project_id": project_id,
            "model": model,
            "calibration_source": calibration_source,
            "pseudo_j_form": pseudo_j_form,
            "pseudo_j_pair": pseudo_j_pair,
            "has_real_scal": has_real_scal,
            "fit_scope": fit_scope,
            "j_sat_mode": j_sat_mode,
            "fits": fits,
            "fits_swn": fits_swn if model == "leverett_j" else fits,
            "fits_sw": fits_sw if model == "leverett_j" else fits,
            "fwl_by_zone": fwl_zone_map,
            "scal_data": scal_payload,
            "pseudo_j_data": pseudo_j_payload,
            "saved": req.save,
            "saved_wells": saved_wells,
            "skipped_no_tvd_wells": skipped_no_tvd_wells,
            "data": {
                "well_names": out_well_names,
                "depths": out_depths,
                "tvd": out_tvd,
                "zones": out_zones,
                "phit": out_phit,
                "perm": out_perm,
                "rock_flags": out_rock_flags,
                "shf": out_shf,
            },
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"SHF computation failed: {e}"
        ) from e


class EnvMudIntervalModel(BaseModel):
    """One hole section of the mud program (depths in the log depth unit)."""

    top: float
    bottom: float
    bit_size_in: Optional[float] = None
    mud_type: Literal["WBM", "OBM", "SBM"] = "WBM"
    mud_weight_ppg: Optional[float] = None
    rm: Optional[float] = None
    rm_temp_c: Optional[float] = None
    rmf: Optional[float] = None
    rmf_temp_c: Optional[float] = None
    rmc: Optional[float] = None
    rmc_temp_c: Optional[float] = None
    salinity_ppm: Optional[float] = None
    filtrate_density: Optional[float] = None
    kcl_pct: Optional[float] = None
    barite: Optional[bool] = None


class EnvBhtRecordModel(BaseModel):
    depth_m: float
    temp_c: float


class WorkspaceEnvCorrectionRequest(WorkspaceFilterBase):
    """Environmental correction settings.

    ``None`` means "take it from the well header / config, otherwise use a
    documented default". Legacy scalar fields (``surface_temp`` degF,
    ``temp_grad`` degF/100 ft, ``mud_weight`` ppg) are still accepted.
    """

    bitsize_default: float = Field(8.5)
    mud_weight: Optional[float] = Field(None, description="Mud weight (ppg or g/cc)")
    surface_temp: Optional[float] = Field(
        None, description="Surface temperature (degF)"
    )
    temp_grad: Optional[float] = Field(
        None, description="Geothermal gradient (degF/100 ft)"
    )
    salinity_ppm: Optional[float] = Field(
        None, description="Borehole mud salinity (ppm NaCl)"
    )
    rho_mudcake: float = Field(1.5)
    tool_type: Literal["WL", "LWD"] = Field("WL")
    mud_type: Optional[Literal["WBM", "OBM", "SBM"]] = Field(None)
    res_tool: Optional[Literal["induction", "laterolog", "propagation"]] = Field(None)
    depth_unit: Optional[Literal["m", "ft"]] = Field(
        None, description="Log depth unit; defaults to the well depth unit"
    )
    water_depth: Optional[float] = Field(
        None,
        description="Water depth (in water_depth_unit or log depth unit); > 0 = offshore, 0 = onshore",
    )
    water_depth_unit: Optional[Literal["m", "ft"]] = Field(
        None,
        description="Unit for water_depth ('m' or 'ft'); defaults to log depth unit",
    )
    seabed_temp_c: Optional[float] = Field(None)
    temp_gradient_c_per_km: Optional[float] = Field(None)
    bht_records: Optional[List[EnvBhtRecordModel]] = Field(None)
    formation_salinity_ppm: Optional[float] = Field(None)
    rm: Optional[float] = Field(None)
    rm_temp_c: Optional[float] = Field(None)
    rmf: Optional[float] = Field(None)
    rmf_temp_c: Optional[float] = Field(None)
    mud_program: Optional[List[EnvMudIntervalModel]] = Field(None)
    use_hole_sections: bool = Field(
        True,
        description="Use mud program intervals from Hole Sections table when available (False = manual scalar override)",
    )
    kcl_pct: Optional[float] = Field(
        None, ge=0.0, description="Manual KCl mud concentration (% by weight)"
    )
    barite: Optional[bool] = Field(
        None, description="Manual barite-weighted mud flag (invalidates PEF)"
    )
    drho_limit: float = Field(
        0.15, gt=0.0, description="DRHO threshold for density QC penalty (g/cc)"
    )
    standoff_in: float = Field(
        0.0, ge=0.0, description="Neutron tool standoff (inches)"
    )
    gr_ref_hole_in: Optional[float] = Field(
        None,
        gt=0.0,
        description="Optional GR calibration reference hole diameter (in); None uses bit size",
    )
    nphi_matrix_from: Optional[Literal["limestone", "sandstone", "dolomite"]] = Field(
        None, description="Source matrix scale of raw NPHI curve"
    )
    nphi_matrix_to: Optional[Literal["limestone", "sandstone", "dolomite"]] = Field(
        None, description="Target matrix scale of corrected NPHI curve"
    )
    skip_curves: Optional[List[str]] = Field(
        None,
        description="Curves to bypass borehole correction (e.g. already vendor-corrected ['GR', 'NPHI'])",
    )
    washout_thold: float = Field(2.0, gt=0)
    good_conf: float = Field(0.8, ge=0, le=1)
    unreliable_conf: float = Field(0.4, ge=0, le=1)


class WorkspaceDepthAlignmentRequest(WorkspaceFilterBase):
    """Inter-log raw curve depth alignment QC and bulk/dynamic shift conditioning."""

    reference_curve: str = Field(
        "GR", description="Reference curve mnemonic (e.g. 'GR', 'RHOB')"
    )
    target_curves: Optional[List[str]] = Field(None)
    max_shift: float = Field(3.0, gt=0, description="Maximum search lag")
    shift_unit: Literal["m", "ft"] = Field(
        "m", description="Unit of max_shift, window_size, and manual_shifts"
    )
    window_size: float = Field(40.0, gt=0, description="Sliding window height")
    window_step: float = Field(10.0, gt=0, description="Sliding window step")
    exclude_badhole: bool = Field(True)
    apply: bool = Field(False, description="Apply shifts to misaligned/selected curves")
    shift_mode: Literal["bulk", "dynamic"] = Field("bulk")
    curves_to_shift: Optional[List[str]] = Field(None)
    manual_shifts: Optional[Dict[str, float]] = Field(None)


class WorkspaceStratNormalizationRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    min_depth: Optional[float] = Field(None)
    max_depth: Optional[float] = Field(None)
    key_well: Optional[str] = Field(None)
    logs: List[str] = Field(default_factory=lambda: ["GR", "NPHI"])
    method: str = Field("quantile")
    quantiles: Tuple[float, float] = Field((0.05, 0.95))
    by_zone: bool = Field(True)
    exclude_badhole: bool = Field(True)
    save: bool = Field(False)


class WorkspaceMultiWellDistributionsRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    min_depth: Optional[float] = Field(None)
    max_depth: Optional[float] = Field(None)
    active_curve: str = Field("GR")
    curves: List[str] = Field(
        default_factory=lambda: ["GR", "RT", "NPHI", "RHOB", "DTC", "CALI", "PEF"]
    )
    group_by: str = Field(
        "well", description="Grouping mode: 'well', 'zone', or 'well_zone'"
    )
    exclude_badhole: bool = Field(False)
    max_points_per_well: int = Field(800, ge=100, le=5000)


class WorkspaceMultiWellBadholeRequest(WorkspaceBadholeRequest):
    well_names: Optional[List[str]] = Field(None)


class WorkspaceMultiWellEnvCorrectionRequest(WorkspaceEnvCorrectionRequest):
    well_names: Optional[List[str]] = Field(None)


class WorkspaceMultiWellConditioningRequest(BaseModel):
    action: str = Field(
        ...,
        description="Conditioning action: 'harmonize_aliases', 'outer_limits', or 'unit_scale'",
    )
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    min_depth: Optional[float] = Field(None)
    max_depth: Optional[float] = Field(None)
    fill: bool = Field(
        False,
        description="For 'outer_limits': True clamps to min/max, False replaces out-of-range with NaN",
    )
    curves: Optional[List[str]] = Field(
        None, description="Target curves for 'outer_limits'"
    )
    alias_map: Optional[Dict[str, List[str]]] = Field(
        None,
        description="Optional custom target -> [alias1, alias2] map for 'harmonize_aliases'",
    )
    source_curve: Optional[str] = Field(
        None, description="Explicit source curve for single-alias or unit_scale"
    )
    target_curve: Optional[str] = Field(
        None, description="Explicit target curve for single-alias or unit_scale"
    )
    scale: float = Field(1.0, description="Multiplier for 'unit_scale'")
    offset: float = Field(0.0, description="Additive offset for 'unit_scale'")
    save: bool = Field(False)


class WorkspaceImputationRequest(BaseModel):
    """Choose curve imputation, optional well/zone/depth filters, and save mode.

    Statistical and multivariate methods use pooled selected samples; directional
    fills and linear interpolation are applied independently within each well.
    """

    well_names: Optional[List[str]] = None
    zones: Optional[List[str]] = None
    min_depth: Optional[float] = None
    max_depth: Optional[float] = None
    curves: List[str] = Field(..., min_length=1)
    method: Literal[
        "mean",
        "median",
        "most_frequent",
        "ffill",
        "bfill",
        "linear",
        "knn",
        "iterative",
    ]
    neighbors: int = Field(5, ge=1, le=100)
    replace_original: bool = Field(False)


class WorkspaceMissingMatrixRequest(BaseModel):
    """Select one well and optional zone/depth filters for its missing-data matrix."""

    well_name: str
    zones: Optional[List[str]] = None
    min_depth: Optional[float] = None
    max_depth: Optional[float] = None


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

        if not wdf.empty:
            dfs.append(wdf)

    return dfs


@router.post("/qaqc/missing_matrix")
def workspace_missing_matrix(
    project_id: int, req: WorkspaceMissingMatrixRequest
) -> Dict[str, Any]:
    """Return numeric-curve missing fractions in up to 300 depth bins."""
    try:
        dfs = _load_multi_well_dfs(
            project_id, [req.well_name], req.min_depth, req.max_depth, req.zones
        )
        if not dfs:
            raise ValueError("No samples in the selected well and filters.")
        df = dfs[0]
        depth = pd.to_numeric(df["DEPTH"], errors="coerce")
        valid = np.isfinite(depth)
        if not valid.any():
            raise ValueError("The selected well has no valid depths.")
        df = df.loc[valid]
        depth = depth.loc[valid]
        columns = [
            c
            for c in df.columns
            if c not in {"DEPTH", "DEPT", "WELL_NAME", "ZONES"}
            and pd.to_numeric(df[c], errors="coerce")[df[c].notna()].notna().all()
        ]
        if not columns:
            raise ValueError("No numeric curves are available for this well.")
        low, high = float(depth.min()), float(depth.max())
        count = min(300, len(df))
        if low == high:
            bins = np.zeros(len(df), dtype=int)
            count = 1
        else:
            bins = np.minimum(
                ((high - depth.to_numpy()) / (high - low) * count).astype(int),
                count - 1,
            )
        samples = np.bincount(bins, minlength=count)
        matrix = []
        for column in columns:
            values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
            missing = np.bincount(
                bins, weights=(~np.isfinite(values)).astype(int), minlength=count
            )
            matrix.append(
                [
                    float(missing[i] / samples[i]) if samples[i] else None
                    for i in range(count)
                ]
            )
        return {
            "well_name": req.well_name,
            "curves": columns,
            "matrix": matrix,
            "min_depth": low,
            "max_depth": high,
            "samples": samples.tolist(),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/qaqc/impute")
def workspace_impute(
    project_id: int, req: WorkspaceImputationRequest
) -> Dict[str, Any]:
    """Impute selected curves and save new outputs or replace originals.

    By default, imputed values are stored in ``*_IMP`` curves. Replacement preserves
    each source curve as a full-well ``*_ORI`` backup; fills and interpolations are
    restricted to the selected depths, while statistical methods fit pooled samples.
    """
    try:
        curves = [c.strip().upper() for c in req.curves]
        if any(not c or c in {"DEPTH", "DEPT", "WELL_NAME", "ZONES"} for c in curves):
            raise ValueError("Select valid numeric log curves, not depth or metadata.")
        if len(set(curves)) != len(curves):
            raise ValueError("Each curve may only be selected once.")
        if req.replace_original and any(c.endswith("_ORI") for c in curves):
            raise ValueError("Backup curves ending in _ORI cannot be replaced.")
        dfs = _load_multi_well_dfs(
            project_id, req.well_names, req.min_depth, req.max_depth, req.zones
        )
        if not dfs:
            raise ValueError("No samples in the selected wells and filters.")
        for df in dfs:
            if (
                "DEPTH" not in df
                or not np.isfinite(pd.to_numeric(df["DEPTH"], errors="coerce")).all()
            ):
                raise ValueError(f"Invalid depth values in {df['WELL_NAME'].iloc[0]}.")
            for curve in curves:
                if not req.replace_original and f"{curve}_IMP" in df.columns:
                    raise ValueError(
                        f"{curve}_IMP already exists in {df['WELL_NAME'].iloc[0]}; rename or delete it before running."
                    )
                if (
                    curve in df
                    and not pd.to_numeric(df[curve], errors="coerce")[df[curve].notna()]
                    .notna()
                    .all()
                ):
                    raise ValueError(f"{curve} is not a numeric curve.")
                if req.replace_original and curve not in df:
                    raise ValueError(
                        f"{curve} does not exist in {df['WELL_NAME'].iloc[0]}; "
                        "use separate output curves instead."
                    )

        backups: Dict[str, pd.DataFrame] = {}
        if req.replace_original:
            for df in dfs:
                wn = str(df["WELL_NAME"].iloc[0])
                full_df = _get_merged_dataframe_sync(project_id, wn)
                depths = pd.to_numeric(full_df["DEPTH"], errors="coerce")
                if not np.isfinite(depths).all() or depths.duplicated().any():
                    raise ValueError(
                        f"Invalid or duplicate depths in {wn}; cannot safely back up curves."
                    )
                backup = pd.DataFrame({"DEPTH": depths.to_numpy()})
                for curve in curves:
                    if f"{curve}_ORI" not in full_df.columns:
                        source = full_df[curve]
                        numeric = pd.to_numeric(source, errors="coerce")
                        if numeric[source.notna()].isna().any():
                            raise ValueError(
                                f"{curve} contains non-numeric values in {wn}; cannot safely back it up."
                            )
                        backup[f"{curve}_ORI"] = numeric.to_numpy()
                backups[wn] = backup

        frames = [
            pd.DataFrame(
                {
                    c: pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
                    for c in curves
                },
                index=df.index,
            )
            .replace([np.inf, -np.inf], np.nan)
            .reset_index(drop=True)
            for df in dfs
        ]
        pooled = pd.concat(frames, ignore_index=True)
        empty = [c for c in curves if pooled[c].notna().sum() == 0]
        if empty:
            raise ValueError(f"No observed values for: {', '.join(empty)}.")
        if req.method in {"knn", "iterative"} and len(curves) < 2:
            raise ValueError("Multivariate imputation requires at least two curves.")

        if req.method in {"ffill", "bfill", "linear"}:
            outputs = []
            for df, frame in zip(dfs, frames, strict=True):
                depths = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy()
                if req.method == "linear" and pd.Index(depths).has_duplicates:
                    raise ValueError(
                        f"Duplicate depths in {df['WELL_NAME'].iloc[0]} prevent linear interpolation."
                    )
                order = np.argsort(depths, kind="stable")
                ordered = frame.iloc[order]
                if req.method == "linear":
                    filled = ordered.copy()
                    sorted_depths = depths[order]
                    for curve in curves:
                        values = ordered[curve].to_numpy(dtype=float, copy=True)
                        observed = np.isfinite(values)
                        if observed.sum() >= 2:
                            missing = (
                                ~observed
                                & (sorted_depths >= sorted_depths[observed][0])
                                & (sorted_depths <= sorted_depths[observed][-1])
                            )
                            values[missing] = np.interp(
                                sorted_depths[missing],
                                sorted_depths[observed],
                                values[observed],
                            )
                        filled[curve] = values
                else:
                    filled = (
                        ordered.ffill() if req.method == "ffill" else ordered.bfill()
                    )
                outputs.append(filled.iloc[np.argsort(order)].reset_index(drop=True))
        else:
            if req.method == "knn":
                from sklearn.impute import KNNImputer
                from sklearn.preprocessing import StandardScaler

                imputer = KNNImputer(n_neighbors=req.neighbors)
                scaler = StandardScaler()
            elif req.method == "iterative":
                from sklearn.experimental import enable_iterative_imputer  # noqa: F401
                from sklearn.impute import IterativeImputer

                imputer = IterativeImputer(random_state=0)
            else:
                from sklearn.impute import SimpleImputer

                imputer = SimpleImputer(strategy=req.method)
            if req.method == "knn":
                filled_values = scaler.inverse_transform(
                    imputer.fit_transform(scaler.fit_transform(pooled))
                )
            else:
                filled_values = imputer.fit_transform(pooled)
            filled = pooled.combine_first(pd.DataFrame(filled_values, columns=curves))
            outputs = []
            start = 0
            for frame in frames:
                outputs.append(
                    filled.iloc[start : start + len(frame)].reset_index(drop=True)
                )
                start += len(frame)

        summaries = []
        for df, before, after in zip(dfs, frames, outputs, strict=True):
            wn = str(df["WELL_NAME"].iloc[0])
            out = pd.DataFrame({"DEPTH": df["DEPTH"].to_numpy()})
            for curve in curves:
                target = curve if req.replace_original else f"{curve}_IMP"
                out[target] = after[curve].to_numpy()
                summaries.append(
                    {
                        "well_name": wn,
                        "curve": curve,
                        "target_curve": target,
                        "filled": int(
                            (before[curve].isna() & after[curve].notna()).sum()
                        ),
                        "remaining": int(after[curve].isna().sum()),
                    }
                )
            if req.replace_original and len(backups[wn].columns) > 1:
                _save_curves_to_well(project_id, wn, backups[wn])
            _save_curves_to_well(project_id, wn, out)
        return {"saved": True, "summaries": summaries}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


class WorkspaceStickPlotRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    min_depth: Optional[float] = Field(None)
    max_depth: Optional[float] = Field(None)
    max_points_per_well: int = Field(4000, ge=100, le=10000)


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


def _parse_well_date_str(raw_val: Any) -> Tuple[Optional[str], Optional[str]]:
    """Parse a raw LAS/well header date string into ('MMM YYYY', 'YYYY-MM-DD') for display and sorting."""
    if raw_val is None:
        return None, None
    s = str(raw_val).strip()
    if not s or s.upper() in (
        "NONE",
        "NULL",
        "N/A",
        "NA",
        "UNKNOWN",
        "-999.25",
        "-999",
        "0",
    ):
        return None, None
    import re
    from datetime import datetime

    # 4-digit year only
    if re.fullmatch(r"(19\d\d|20\d\d)", s):
        return s, f"{s}-01-01"

    # Try common explicit date formats first (avoids pandas ambiguity warnings)
    for fmt in (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d-%b-%Y",
        "%d-%B-%Y",
        "%d/%b/%Y",
        "%d %b %Y",
        "%d %B %Y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d.%m.%Y",
        "%Y%m%d",
        "%d-%b-%y",
        "%d/%b/%y",
        "%b-%Y",
        "%B-%Y",
        "%b %Y",
        "%B %Y",
        "%Y-%m",
        "%Y/%m",
    ):
        try:
            dt = datetime.strptime(
                s[:19].split("T")[0].split(" ")[0] if "T" in s else s, fmt
            )
            return dt.strftime("%b %Y"), dt.strftime("%Y-%m-%d")
        except Exception:
            pass

    # Fallback: pandas to_datetime
    try:
        dt_pd = pd.to_datetime(s, errors="coerce")
        if pd.notna(dt_pd) and 1900 <= dt_pd.year <= 2100:
            return dt_pd.strftime("%b %Y"), dt_pd.strftime("%Y-%m-%d")
    except Exception:
        pass

    # Regex fallback for month + 4-digit year anywhere in string
    m_yr = re.search(r"(19\d\d|20\d\d)", s)
    if m_yr:
        yr = m_yr.group(1)
        m_mon = re.search(
            r"\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\b",
            s.upper(),
        )
        if m_mon:
            mon_str = m_mon.group(1).capitalize()
            try:
                dt = datetime.strptime(f"{mon_str} {yr}", "%b %Y")
                return dt.strftime("%b %Y"), dt.strftime("%Y-%m-%d")
            except Exception:
                return f"{mon_str} {yr}", f"{yr}-01-01"
        return yr, f"{yr}-01-01"

    return s[:14], None


def _resolve_well_date_info(
    project_id: int, well_name: str, proj: Optional[Any] = None
) -> Dict[str, Optional[str]]:
    """Extract spud_date and log_date from well header/config and format Month & Year (preferring spud_date)."""
    raw_db_header: Dict[str, Any] = {}
    well_config: Dict[str, Any] = {}
    if proj is not None:
        try:
            db_wn = resolve_db_well_name(project_id, well_name)
            well_obj = proj.get_well(db_wn)
            if (
                well_obj is not None
                and getattr(well_obj, "_orm_well", None) is not None
            ):
                if isinstance(well_obj._orm_well.header_data, dict):
                    raw_db_header = dict(well_obj._orm_well.header_data)
                if isinstance(well_obj._orm_well.config_data, dict):
                    well_config = dict(well_obj._orm_well.config_data)
        except Exception:
            pass

    eph_cfg = _ephemeral_well_configs.get(
        (project_id, well_name)
    ) or _ephemeral_well_configs.get(
        (project_id, resolve_db_well_name(project_id, well_name))
    )
    if isinstance(eph_cfg, dict):
        well_config = {**well_config, **eph_cfg}

    eph_hdr = _ephemeral_well_headers.get(
        (project_id, well_name)
    ) or _ephemeral_well_headers.get(
        (project_id, resolve_db_well_name(project_id, well_name))
    )
    base_hdr_source = raw_db_header if raw_db_header else (eph_hdr or {})
    meta = dict(extract_las_metadata(base_hdr_source, fallback_well_name=well_name))

    hdr_overrides = (
        raw_db_header.get("header_overrides")
        if isinstance(raw_db_header.get("header_overrides"), dict)
        else {}
    )
    for ovr_src in (well_config, hdr_overrides, eph_hdr or {}):
        if isinstance(ovr_src, dict):
            for k in ("spud_date", "log_date"):
                val = ovr_src.get(k)
                if val is not None and str(val).strip():
                    meta[k] = str(val).strip()

    spud_raw = str(meta.get("spud_date") or "").strip() or None
    log_raw = str(meta.get("log_date") or "").strip() or None

    spud_disp, spud_iso = _parse_well_date_str(spud_raw)
    log_disp, log_iso = _parse_well_date_str(log_raw)

    if spud_disp:
        return {
            "spud_date": spud_raw,
            "log_date": log_raw,
            "well_date": spud_disp,
            "well_date_source": "spud",
            "well_date_iso": spud_iso,
        }
    if log_disp:
        return {
            "spud_date": spud_raw,
            "log_date": log_raw,
            "well_date": log_disp,
            "well_date_source": "log",
            "well_date_iso": log_iso,
        }
    return {
        "spud_date": spud_raw,
        "log_date": log_raw,
        "well_date": None,
        "well_date_source": None,
        "well_date_iso": None,
    }


@router.post(
    "/stick_plot",
    summary="Compute multi-well TVD stick plot data (BVO_Log, BVO_SHF, PHIT, SWT, TVD, fluid contacts & tops)",
)
def workspace_stick_plot(
    project_id: int, req: WorkspaceStickPlotRequest
) -> Dict[str, Any]:
    """Return multi-well stick plot data anchored on True Vertical Depth (TVD) for field-level fluid contact analysis."""
    try:
        from quick_pp.plotter.plotter import update_fluid_contacts

        dfs = _load_multi_well_dfs(
            project_id,
            well_names=req.well_names,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
        )
        if not dfs:
            raise ValueError("No wells found or remaining after filters.")

        max_pts = max(100, int(req.max_points_per_well))
        wells_payload: List[Dict[str, Any]] = []
        skipped_no_tvd_wells: List[str] = []
        all_zones_set: set[str] = set()
        global_min_tvd = float("inf")
        global_max_tvd = float("-inf")

        with get_db() as session:
            try:
                proj = db_objects.Project.load(session, project_id=project_id)
            except Exception:
                proj = None

            for wdf in dfs:
                wn = str(wdf["WELL_NAME"].iloc[0])
                wdf_sorted = wdf.sort_values("DEPTH").reset_index(drop=True)
                md_full = pd.to_numeric(wdf_sorted["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )

                anc: Dict[str, Any] = {}
                if proj is not None:
                    try:
                        anc = (
                            proj.get_well_ancillary_data(
                                resolve_db_well_name(project_id, wn)
                            )
                            or {}
                        )
                    except Exception:
                        anc = {}

                surveys_df = (
                    anc.get("well_surveys")
                    if "well_surveys" in anc
                    else anc.get("directional_surveys")
                )
                if isinstance(surveys_df, list):
                    surveys_df = pd.DataFrame(surveys_df)

                tvd_full = _resolve_well_tvd_array(md_full, wdf_sorted, surveys_df)
                if np.isfinite(tvd_full).sum() < 2:
                    skipped_no_tvd_wells.append(wn)
                    continue
                wdf_sorted = wdf_sorted.copy()
                wdf_sorted["TVD"] = tvd_full
                wdf_sorted["TVDSS"] = tvd_full
                full_well_ref_df = _get_merged_dataframe_sync(project_id, wn)
                if full_well_ref_df is None or full_well_ref_df.empty:
                    full_well_ref_df = wdf_sorted

                # Resolve PHIT (combine across PHIT, CPORE, POROSITY, and POR so sparse gaps are filled)
                phit_s = pd.Series(np.nan, index=wdf_sorted.index, dtype=float)
                for c in ("PHIT", "CPORE", "POROSITY", "POR"):
                    if c in wdf_sorted.columns and wdf_sorted[c].notna().any():
                        phit_s = phit_s.combine_first(
                            pd.to_numeric(wdf_sorted[c], errors="coerce").clip(0.0, 0.5)
                        )
                if phit_s.isna().all():
                    if (
                        "RHOB" in wdf_sorted.columns
                        and wdf_sorted["RHOB"].notna().any()
                    ):
                        rhob_s = pd.to_numeric(wdf_sorted["RHOB"], errors="coerce")
                        phit_s = ((2.65 - rhob_s) / 1.65).clip(0.0, 0.45)
                    elif (
                        "NPHI" in wdf_sorted.columns
                        and wdf_sorted["NPHI"].notna().any()
                    ):
                        phit_s = pd.to_numeric(
                            wdf_sorted["NPHI"], errors="coerce"
                        ).clip(0.0, 0.45)

                # Resolve SWT (combine across SWT, SWE, SW, SWT_WS, SWT_ARCHIE, SWT_WAXMAN)
                swt_s = pd.Series(np.nan, index=wdf_sorted.index, dtype=float)
                for c in ("SWT", "SWE", "SW", "SWT_WS", "SWT_ARCHIE", "SWT_WAXMAN"):
                    if c in wdf_sorted.columns and wdf_sorted[c].notna().any():
                        swt_s = swt_s.combine_first(
                            pd.to_numeric(wdf_sorted[c], errors="coerce").clip(0.0, 1.0)
                        )
                if swt_s.isna().all():
                    rt_col = next(
                        (
                            c
                            for c in Config.CANONICAL_CURVE_ALIASES.get(
                                "RT",
                                (
                                    "RT",
                                    "RD",
                                    "RDEP",
                                    "RDEEP",
                                    "LLD",
                                    "RILD",
                                    "RESD",
                                    "ILD",
                                ),
                            )
                            if c in wdf_sorted.columns and wdf_sorted[c].notna().any()
                        ),
                        None,
                    )
                    if rt_col and phit_s.notna().any():
                        rt_s = pd.to_numeric(wdf_sorted[rt_col], errors="coerce").clip(
                            lower=0.1
                        )
                        swt_s = np.sqrt(
                            0.05 / (rt_s * (phit_s.clip(lower=0.01) ** 2))
                        ).clip(0.02, 1.0)

                # Resolve SHF
                shf_s = (
                    pd.to_numeric(wdf_sorted["SHF"], errors="coerce").clip(0.0, 1.0)
                    if ("SHF" in wdf_sorted.columns and wdf_sorted["SHF"].notna().any())
                    else pd.Series(np.nan, index=wdf_sorted.index, dtype=float)
                )

                bvo_s = (phit_s * (1.0 - swt_s)).clip(0.0, 1.0)
                bvoh_s = (
                    (phit_s * (1.0 - shf_s)).clip(0.0, 1.0)
                    if shf_s.notna().any()
                    else pd.Series(np.nan, index=wdf_sorted.index, dtype=float)
                )

                # Resolve fluid typing flags from single-well evaluation
                gas_flag_s = pd.Series(0, index=wdf_sorted.index, dtype=int)
                if (
                    "GAS_FLAG" in wdf_sorted.columns
                    and wdf_sorted["GAS_FLAG"].notna().any()
                ):
                    gas_flag_s = (
                        pd.to_numeric(wdf_sorted["GAS_FLAG"], errors="coerce")
                        .fillna(0)
                        .astype(int)
                    )
                elif (
                    "FLUID_TYPE" in wdf_sorted.columns
                    and wdf_sorted["FLUID_TYPE"].notna().any()
                ):
                    gas_flag_s = (
                        wdf_sorted["FLUID_TYPE"].astype(str).str.upper() == "GAS"
                    ).astype(int)
                elif "VGAS" in wdf_sorted.columns and wdf_sorted["VGAS"].notna().any():
                    gas_flag_s = (
                        pd.to_numeric(wdf_sorted["VGAS"], errors="coerce").fillna(0.0)
                        > 0.01
                    ).astype(int)

                oil_flag_s = pd.Series(0, index=wdf_sorted.index, dtype=int)
                if (
                    "OIL_FLAG" in wdf_sorted.columns
                    and wdf_sorted["OIL_FLAG"].notna().any()
                ):
                    oil_flag_s = (
                        pd.to_numeric(wdf_sorted["OIL_FLAG"], errors="coerce")
                        .fillna(0)
                        .astype(int)
                    )
                elif (
                    "FLUID_TYPE" in wdf_sorted.columns
                    and wdf_sorted["FLUID_TYPE"].notna().any()
                ):
                    oil_flag_s = (
                        wdf_sorted["FLUID_TYPE"].astype(str).str.upper() == "OIL"
                    ).astype(int)
                elif "VOIL" in wdf_sorted.columns and wdf_sorted["VOIL"].notna().any():
                    oil_flag_s = (
                        pd.to_numeric(wdf_sorted["VOIL"], errors="coerce").fillna(0.0)
                        > 0.01
                    ).astype(int)

                contacts_raw = anc.get("fluid_contacts")
                if isinstance(contacts_raw, pd.DataFrame):
                    contacts_list = (
                        contacts_raw.to_dict(orient="records")
                        if not contacts_raw.empty
                        else []
                    )
                elif isinstance(contacts_raw, list):
                    contacts_list = contacts_raw
                else:
                    contacts_list = []

                contact_items: List[Dict[str, Any]] = []
                contact_dict_tvd: Dict[str, float] = {}
                ancillary_mds: List[float] = []
                for c in contacts_list:
                    c_depth = c.get("depth")
                    if c_depth is None or pd.isna(c_depth):
                        continue
                    c_md = float(c_depth)
                    c_type = (
                        str(
                            c.get("contact_type")
                            or c.get("type")
                            or c.get("name")
                            or "CONTACT"
                        )
                        .strip()
                        .upper()
                    )
                    c_name = c_type
                    contact_items.append(
                        {
                            "type": c_type,
                            "name": c_name,
                            "depth": round(c_md, 2),
                        }
                    )
                    ancillary_mds.append(c_md)

                # Extract formation tops & map MD -> TVDSS
                tops_raw = anc.get("formation_tops")
                if isinstance(tops_raw, pd.DataFrame):
                    tops_list = (
                        tops_raw.to_dict(orient="records") if not tops_raw.empty else []
                    )
                elif isinstance(tops_raw, list):
                    tops_list = tops_raw
                else:
                    tops_list = []

                top_items: List[Dict[str, Any]] = []
                for t in tops_list:
                    t_depth = t.get("depth")
                    if t_depth is None or pd.isna(t_depth):
                        continue
                    t_md = float(t_depth)
                    t_name = str(t.get("name") or "").strip()
                    if not t_name:
                        continue
                    top_items.append(
                        {
                            "name": t_name,
                            "depth": round(t_md, 2),
                        }
                    )
                    ancillary_mds.append(t_md)
                    all_zones_set.add(t_name)

                # Extract perforations & map top/bottom MD -> TVDSS
                perfs_raw = anc.get("perforations")
                if isinstance(perfs_raw, pd.DataFrame):
                    perfs_list = (
                        perfs_raw.to_dict(orient="records")
                        if not perfs_raw.empty
                        else []
                    )
                elif isinstance(perfs_raw, list):
                    perfs_list = perfs_raw
                else:
                    perfs_list = []

                perf_items: List[Dict[str, Any]] = []
                perf_md_pairs: List[Tuple[float, float]] = []
                for p_idx, p in enumerate(perfs_list):
                    p_top = p.get("top")
                    p_bot = p.get("bottom", p_top)
                    if p_top is None or pd.isna(p_top):
                        continue
                    t_md = float(p_top)
                    b_md = (
                        float(p_bot)
                        if (p_bot is not None and not pd.isna(p_bot))
                        else t_md
                    )
                    if b_md < t_md:
                        t_md, b_md = b_md, t_md
                    p_name = str(p.get("name") or f"Perf-{p_idx + 1}").strip()
                    p_desc = str(p.get("description") or "").strip()
                    perf_items.append(
                        {
                            "name": p_name,
                            "top": round(t_md, 2),
                            "bottom": round(b_md, 2),
                            "description": p_desc,
                        }
                    )
                    perf_md_pairs.append((t_md, b_md))
                    ancillary_mds.extend((t_md, b_md))

                ancillary_tvd = iter(
                    _resolve_well_tvd_array(
                        np.asarray(ancillary_mds, dtype=float),
                        full_well_ref_df,
                        surveys_df,
                    )
                )
                for item in contact_items:
                    item["tvd"] = round(float(next(ancillary_tvd)), 2)
                    contact_dict_tvd[item["name"]] = item["tvd"]
                for item in top_items:
                    item["tvd"] = round(float(next(ancillary_tvd)), 2)
                top_items.sort(key=lambda x: x["tvd"])
                for item, (t_md, b_md) in zip(perf_items, perf_md_pairs, strict=False):
                    t_tvd = next(ancillary_tvd)
                    b_tvd = next(ancillary_tvd)
                    t_tvd = float(t_tvd) if np.isfinite(t_tvd) else t_md
                    b_tvd = float(b_tvd) if np.isfinite(b_tvd) else b_md
                    if b_tvd < t_tvd:
                        t_tvd, b_tvd = b_tvd, t_tvd
                    item["top_tvd"] = round(t_tvd, 2)
                    item["bottom_tvd"] = round(b_tvd, 2)
                perf_items.sort(key=lambda x: (x["top_tvd"], x["bottom_tvd"]))

                # Also compute legacy update_fluid_contacts FLUID_FLAG on wdf_sorted using TVDSS contacts
                wdf_sorted["PHIT"] = phit_s
                wdf_sorted["SWT"] = swt_s
                wdf_sorted["BVO"] = bvo_s
                wdf_sorted["BVOH"] = bvoh_s
                wdf_sorted["GAS_FLAG"] = gas_flag_s
                wdf_sorted["OIL_FLAG"] = oil_flag_s
                try:
                    wdf_sorted = update_fluid_contacts(wdf_sorted, contact_dict_tvd)
                except Exception:
                    wdf_sorted["FLUID_FLAG"] = -1

                # Cumulative hydrocarbon pore volume column height (m) = integral of BVO over TVD
                valid_bvo = bvo_s.notna() & pd.Series(tvd_full).notna()
                cum_hcpv = 0.0
                if valid_bvo.sum() >= 2:
                    tvd_v = tvd_full[valid_bvo.to_numpy()]
                    bvo_v = bvo_s.to_numpy(dtype=float)[valid_bvo.to_numpy()]
                    dtvd = np.clip(np.diff(tvd_v, prepend=tvd_v[0]), 0.0, 2.0)
                    cum_hcpv = float(np.nansum(bvo_v * dtvd))

                valid_tvd = tvd_full[np.isfinite(tvd_full)]
                w_min_tvd = float(np.min(valid_tvd)) if len(valid_tvd) > 0 else 0.0
                w_max_tvd = float(np.max(valid_tvd)) if len(valid_tvd) > 0 else 1000.0
                global_min_tvd = min(global_min_tvd, w_min_tvd)
                global_max_tvd = max(global_max_tvd, w_max_tvd)

                # Determine structural top reservoir TVD (shallowest TVD with PHIT >= 0.06, or first formation top)
                res_mask = (phit_s >= 0.06) & np.isfinite(tvd_full)
                if res_mask.any():
                    top_res_tvd = float(np.min(tvd_full[res_mask.to_numpy()]))
                elif top_items:
                    top_res_tvd = float(top_items[0]["tvd"])
                else:
                    top_res_tvd = w_min_tvd

                for z_val in wdf_sorted["ZONES"].dropna().unique():
                    z_str = str(z_val).strip()
                    if z_str and z_str != "ALL":
                        all_zones_set.add(z_str)

                # Focus sampling budget on the logged / formation interval while preserving hydrocarbon and coal samples
                eval_mask = phit_s.notna() | swt_s.notna() | shf_s.notna()
                for c_check in (
                    "GR",
                    "RT",
                    "RHOB",
                    "NPHI",
                    "PERM",
                    "PERM_TRANS",
                    "VCOAL",
                    "V_COAL",
                ):
                    if c_check in wdf_sorted.columns:
                        eval_mask = eval_mask | wdf_sorted[c_check].notna()
                sub = wdf_sorted
                if eval_mask.any():
                    eval_mds = md_full[eval_mask.to_numpy()]
                    min_eval_md = float(np.nanmin(eval_mds))
                    max_eval_md = float(np.nanmax(eval_mds))
                    if top_items:
                        min_eval_md = min(
                            min_eval_md, min(float(t["depth"]) for t in top_items)
                        )
                        max_eval_md = max(
                            max_eval_md, max(float(t["depth"]) for t in top_items)
                        )
                    trim_mask = (md_full >= (min_eval_md - 25.0)) & (
                        md_full <= (max_eval_md + 25.0)
                    )
                    if trim_mask.sum() >= 20:
                        sub = wdf_sorted.loc[trim_mask].reset_index(drop=True)

                if len(sub) > max_pts:
                    stride = max(1, len(sub) // max_pts)
                    stride_idx = np.arange(0, len(sub), stride, dtype=int)
                    # Preserve thin coal beds and hydrocarbon intervals
                    coal_s_raw = None
                    for c in ("VCOAL", "V_COAL", "COAL", "VCOAL_FINAL"):
                        if c in sub.columns:
                            coal_s_raw = pd.to_numeric(sub[c], errors="coerce").fillna(
                                0.0
                            )
                            break
                    if coal_s_raw is None:
                        rhob_c = next(
                            (c for c in ("RHOB", "DEN", "RHOZ") if c in sub.columns),
                            None,
                        )
                        nphi_c = next(
                            (c for c in ("NPHI", "NEU", "TNPH") if c in sub.columns),
                            None,
                        )
                        if rhob_c and nphi_c:
                            coal_s_raw = (
                                (
                                    (pd.to_numeric(sub[rhob_c], errors="coerce") < 2.05)
                                    & (
                                        pd.to_numeric(sub[nphi_c], errors="coerce")
                                        > 0.35
                                    )
                                )
                                .astype(float)
                                .fillna(0.0)
                            )
                        else:
                            coal_s_raw = pd.Series(0.0, index=sub.index)

                    hc_mask = (
                        (pd.to_numeric(sub["BVO"], errors="coerce").fillna(0.0) > 0.005)
                        | (
                            pd.to_numeric(sub["BVOH"], errors="coerce").fillna(0.0)
                            > 0.005
                        )
                        | (coal_s_raw > 0.05)
                    )
                    hc_idx = np.flatnonzero(hc_mask.to_numpy())
                    keep_idx = np.unique(np.concatenate([stride_idx, hc_idx]))
                    if len(keep_idx) > max_pts * 2:
                        keep_idx = keep_idx[:: max(1, len(keep_idx) // (max_pts * 2))]
                    sub = sub.iloc[keep_idx].reset_index(drop=True)

                def _clean_float_list(series_in: pd.Series, decimals: int = 4) -> list:
                    s_num = pd.to_numeric(series_in, errors="coerce").replace(
                        [np.inf, -np.inf], np.nan
                    )
                    return [
                        round(float(x), decimals) if pd.notna(x) else None
                        for x in s_num.tolist()
                    ]

                # Extract GR series
                gr_col = next(
                    (c for c in ("GR", "GR_EDTC", "SGR", "GAMMA") if c in sub.columns),
                    None,
                )
                gr_series = (
                    sub[gr_col]
                    if gr_col
                    else pd.Series([None] * len(sub), index=sub.index)
                )

                # Extract or derive VCOAL series
                vcoal_col = next(
                    (
                        c
                        for c in ("VCOAL", "V_COAL", "COAL", "VCOAL_FINAL")
                        if c in sub.columns
                    ),
                    None,
                )
                if vcoal_col:
                    vcoal_series = sub[vcoal_col]
                else:
                    rhob_col = next(
                        (c for c in ("RHOB", "DEN", "RHOZ") if c in sub.columns), None
                    )
                    nphi_col = next(
                        (c for c in ("NPHI", "NEU", "TNPH") if c in sub.columns), None
                    )
                    if rhob_col and nphi_col:
                        r_vals = pd.to_numeric(sub[rhob_col], errors="coerce")
                        n_vals = pd.to_numeric(sub[nphi_col], errors="coerce")
                        coal_mask = (
                            (r_vals < 2.05)
                            & (n_vals > 0.35)
                            & r_vals.notna()
                            & n_vals.notna()
                        )
                        vcoal_series = coal_mask.astype(float)
                    else:
                        vcoal_series = pd.Series([0.0] * len(sub), index=sub.index)

                tvdss_clean_list = _clean_float_list(sub["TVD"], 2)
                date_info = _resolve_well_date_info(project_id, wn, proj)
                wells_payload.append(
                    {
                        "well_name": wn,
                        "spud_date": date_info["spud_date"],
                        "log_date": date_info["log_date"],
                        "well_date": date_info["well_date"],
                        "well_date_source": date_info["well_date_source"],
                        "well_date_iso": date_info["well_date_iso"],
                        "min_tvd": round(w_min_tvd, 2),
                        "max_tvd": round(w_max_tvd, 2),
                        "top_reservoir_tvd": round(top_res_tvd, 2),
                        "cum_hcpv": round(cum_hcpv, 3),
                        "contacts": contact_items,
                        "tops": top_items,
                        "perforations": perf_items,
                        "depths": _clean_float_list(sub["DEPTH"], 2),
                        "tvd": tvdss_clean_list,
                        "tvdss": tvdss_clean_list,
                        "gr": _clean_float_list(gr_series, 2),
                        "vcoal": _clean_float_list(vcoal_series, 4),
                        "zones": sub["ZONES"].fillna("ALL").astype(str).tolist(),
                        "phit": _clean_float_list(sub["PHIT"], 4),
                        "swt": _clean_float_list(sub["SWT"], 4),
                        "shf": _clean_float_list(sub["SHF"], 4)
                        if "SHF" in sub.columns
                        else [None] * len(sub),
                        "bvo": _clean_float_list(sub["BVO"], 4),
                        "bvg": _clean_float_list(sub["BVG"], 4)
                        if "BVG" in sub.columns
                        else [0.0] * len(sub),
                        "bvo_pure": _clean_float_list(sub["BVO_PURE"], 4)
                        if "BVO_PURE" in sub.columns
                        else _clean_float_list(sub["BVO"], 4),
                        "bvoh": _clean_float_list(sub["BVOH"], 4),
                        "gas_flag": [
                            int(x) if pd.notna(x) else 0
                            for x in sub["GAS_FLAG"].tolist()
                        ]
                        if "GAS_FLAG" in sub.columns
                        else [0] * len(sub),
                        "oil_flag": [
                            int(x) if pd.notna(x) else 0
                            for x in sub["OIL_FLAG"].tolist()
                        ]
                        if "OIL_FLAG" in sub.columns
                        else [0] * len(sub),
                        "fluid_flag": [
                            int(x) if pd.notna(x) else -1
                            for x in sub["FLUID_FLAG"].tolist()
                        ],
                    }
                )

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "min_tvd": round(global_min_tvd, 2)
                if math.isfinite(global_min_tvd)
                else 0.0,
                "max_tvd": round(global_max_tvd, 2)
                if math.isfinite(global_max_tvd)
                else 1000.0,
                "available_zones": sorted(all_zones_set),
                "wells": wells_payload,
                "skipped_no_tvd_wells": skipped_no_tvd_wells,
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Stick plot computation failed: {e}"
        ) from e


class WorkspaceOptimizeFwlRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    model: str = Field("leverett_j")
    shm_params: Optional[Dict[str, Any]] = Field(None)
    ift: float = Field(30.0)
    theta: float = Field(30.0)
    gw: float = Field(1.05)
    ghc: float = Field(0.80)
    fluid_system: str = Field(
        "auto",
        description="Fluid system: 'auto' (inherit from well curves), 'gas', or 'oil'",
    )
    ggas: float = Field(0.15, description="Gas density (g/cc) for gas intervals")
    ift_gas: float = Field(
        70.0, description="Interfacial tension for gas-water systems (dyn/cm)"
    )
    use_fluid_typing: bool = Field(
        True,
        description="Whether to inherit single-well FLUID_TYPE, GAS_FLAG, and RHO_HC for interval buoyancy",
    )
    loss: str = Field("bvw")
    pore_volume_weighted: bool = Field(False)
    equal_well_weights: bool = Field(False)
    mdt_fwl: Optional[float] = Field(None)
    mdt_tolerance: Optional[float] = Field(None)
    mdt_penalty_weight: float = Field(0.0)
    mdt_weight: Optional[float] = Field(None)
    solve_per_well: bool = Field(True)
    solve_per_zone: bool = Field(True)
    pay_weighted: bool = Field(True)
    optimize_shm_params: bool = Field(False)
    pseudo_j_pair: Optional[str] = Field(
        None,
        description="Optional porosity-saturation pair ('phie_swe' or 'phit_swt') to align FWL optimization with Pseudo-J",
    )
    unit: str = Field("metric")
    save: bool = Field(False)


ENV_QC_OUTPUT_CURVES = ("GR", "NPHI", "RHOB", "PEF", "RT", "DT")
ENV_QC_SUFFIXES = ("_ENV_CORR", "_CORR_DELTA", "_SIGMA", "_QC_CONF", "_QC_STATUS")
ENV_QC_SHARED_COLS = (
    "ENV_QC_REASON",
    "HOLE_SEVERITY",
    "ENV_TEMP_C",
    "ENV_BS",
    "ENV_RM",
    "ENV_RMF",
    "ENV_RW",
    "INVASION_FLAG",
    "INVASION_PROFILE",
    "RXO_EST",
    "DI_EST",
)


def _load_well_env_config(
    project_id: int, well_name: str
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Merge LAS header metadata, DB well config and ephemeral config for environment inputs.

    Returns ``(config, depth_unit)``. ``depth_unit`` is the stored well depth unit
    (``'m'``/``'ft'``) or ``None`` when unknown.
    """
    cfg: Dict[str, Any] = {}
    depth_uom: Optional[str] = None
    if _isolated_evaluation.get() is not None:
        return cfg, None
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well_obj = proj.get_well(resolve_db_well_name(project_id, well_name))
            orm = getattr(well_obj, "_orm_well", None)
            if orm is not None:
                depth_uom = orm.depth_uom
                if isinstance(orm.header_data, dict):
                    meta = extract_las_metadata(
                        dict(orm.header_data), fallback_well_name=well_name
                    )
                    cfg.update({k: v for k, v in dict(meta).items() if v is not None})
                    ovr = orm.header_data.get("header_overrides")
                    if isinstance(ovr, dict):
                        cfg.update({k: v for k, v in ovr.items() if v is not None})
                if isinstance(orm.config_data, dict):
                    cfg.update(
                        {k: v for k, v in orm.config_data.items() if v is not None}
                    )
    except Exception as exc:
        logger.debug(f"[env_corr] could not load well config for {well_name}: {exc}")
    eph = _ephemeral_well_configs.get(
        (project_id, well_name)
    ) or _ephemeral_well_configs.get(
        (project_id, resolve_db_well_name(project_id, well_name))
    )
    if isinstance(eph, dict):
        cfg.update({k: v for k, v in eph.items() if v is not None})
    unit = str(depth_uom or cfg.get("datum_unit") or "").strip().lower()
    unit_norm = (
        "ft"
        if unit in ("ft", "f", "feet", "foot")
        else ("m" if unit in ("m", "meter", "metre", "meters", "metres") else None)
    )
    return cfg, unit_norm


def _evaluate_env_qc_assertions(
    df: pd.DataFrame,
    corr_df: pd.DataFrame,
    vendor_detected: Optional[Dict[str, List[str]]] = None,
    skip_curves: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    """Run automated physical and diagnostic QC checks on borehole environmental corrections."""
    assertions: List[Dict[str, str]] = []
    skip_norm = {str(c).strip().upper() for c in (skip_curves or ()) if c}
    raw_rhob = (
        pd.to_numeric(df["RHOB"], errors="coerce") if "RHOB" in df.columns else None
    )
    non_coal_mask = (
        (raw_rhob >= 1.80) & (raw_rhob <= 3.05)
        if raw_rhob is not None
        else pd.Series(True, index=corr_df.index)
    )

    if "RHOB_ENV_CORR" in corr_df.columns:
        rhob_c = pd.to_numeric(corr_df["RHOB_ENV_CORR"], errors="coerce")
        valid = rhob_c.notna() & non_coal_mask
        nv = int(valid.sum())
        if nv > 0:
            oob = int(((rhob_c[valid] < 1.80) | (rhob_c[valid] > 3.05)).sum())
            pct = (oob / nv) * 100.0
            status = "pass" if oob == 0 else ("warn" if pct <= 2.0 else "fail")
            assertions.append(
                {
                    "id": "rhob_bounds",
                    "label": "RHOB_ENV_CORR physical bounds (1.80–3.05 g/cc)",
                    "status": status,
                    "detail": (
                        f"All {nv} non-coal samples within range."
                        if oob == 0
                        else f"{oob}/{nv} ({pct:.1f}%) non-coal samples outside [1.80, 3.05] g/cc."
                    ),
                }
            )

    if "NPHI_ENV_CORR" in corr_df.columns:
        nphi_c = pd.to_numeric(corr_df["NPHI_ENV_CORR"], errors="coerce")
        valid = nphi_c.notna() & non_coal_mask
        nv = int(valid.sum())
        if nv > 0:
            oob = int(((nphi_c[valid] < -0.05) | (nphi_c[valid] > 0.60)).sum())
            pct = (oob / nv) * 100.0
            status = "pass" if oob == 0 else ("warn" if pct <= 2.0 else "fail")
            assertions.append(
                {
                    "id": "nphi_bounds",
                    "label": "NPHI_ENV_CORR physical bounds (-0.05–0.60 v/v)",
                    "status": status,
                    "detail": (
                        f"All {nv} non-coal samples within range."
                        if oob == 0
                        else f"{oob}/{nv} ({pct:.1f}%) non-coal samples outside [-0.05, 0.60] v/v."
                    ),
                }
            )

    if (
        "NPHI_CORR_DELTA" in corr_df.columns
        and "NPHI" not in skip_norm
        and "CALI" in df.columns
        and "BS" in corr_df.columns
    ):
        cali = pd.to_numeric(df["CALI"], errors="coerce")
        bs = pd.to_numeric(corr_df["BS"], errors="coerce")
        dnphi = pd.to_numeric(corr_df["NPHI_CORR_DELTA"], errors="coerce")
        enlarged = ((cali - bs) > 0.5) & dnphi.notna()
        ne = int(enlarged.sum())
        if ne > 0:
            mean_d = float(dnphi[enlarged].mean())
            status = "pass" if mean_d <= 0.015 else "warn"
            assertions.append(
                {
                    "id": "nphi_enlarged_dir",
                    "label": "NPHI shift direction in enlarged hole",
                    "status": status,
                    "detail": f"Mean ΔNPHI = {mean_d:+.4f} v/v across {ne} enlarged-hole samples (CALI − BS > 0.5 in).",
                }
            )

    if (
        "GR_CORR_DELTA" in corr_df.columns
        and "GR" not in skip_norm
        and "CALI" in df.columns
        and "BS" in corr_df.columns
    ):
        cali = pd.to_numeric(df["CALI"], errors="coerce")
        bs = pd.to_numeric(corr_df["BS"], errors="coerce")
        dgr = pd.to_numeric(corr_df["GR_CORR_DELTA"], errors="coerce")
        enlarged = ((cali - bs) > 0.5) & dgr.notna()
        ne = int(enlarged.sum())
        if ne > 0:
            mean_d = float(dgr[enlarged].mean())
            assertions.append(
                {
                    "id": "gr_enlarged_dir",
                    "label": "GR borehole shift in enlarged hole",
                    "status": "pass",
                    "detail": f"Mean ΔGR = {mean_d:+.2f} API across {ne} enlarged-hole samples (positive = mud attenuation restored; negative = KCl subtraction).",
                }
            )

    if "ENV_QC_REASON" in corr_df.columns and "PEF_ENV_CORR" in corr_df.columns:
        reason = (
            pd.to_numeric(corr_df["ENV_QC_REASON"], errors="coerce")
            .fillna(0)
            .astype(np.int64)
        )
        barite_hits = int(((reason & 2048) > 0).sum())
        if barite_hits > 0:
            assertions.append(
                {
                    "id": "barite_pef",
                    "label": "Barite / high-PEF invalidation",
                    "status": "warn",
                    "detail": f"PEF masked to NaN (status=2) on {barite_hits} sample(s) due to barite mud or PEF > 10 b/e⁻; auto-excluded from mineral solver.",
                }
            )
        else:
            assertions.append(
                {
                    "id": "barite_pef",
                    "label": "Barite / high-PEF invalidation",
                    "status": "pass",
                    "detail": "No barite or extreme PEF (>10 b/e⁻) contamination flagged.",
                }
            )

    unskipped_vendor = {
        k: v for k, v in (vendor_detected or {}).items() if k not in skip_norm
    }
    if unskipped_vendor:
        desc = ", ".join(
            f"{k} ({'/'.join(v)})" for k, v in sorted(unskipped_vendor.items())
        )
        assertions.append(
            {
                "id": "vendor_double_corr",
                "label": "Vendor pre-correction double-correction check",
                "status": "warn",
                "detail": f"Probable vendor-corrected curve(s) not skipped: {desc}. Add to Skip Curves if already environmentally corrected.",
            }
        )
    else:
        assertions.append(
            {
                "id": "vendor_double_corr",
                "label": "Vendor pre-correction double-correction check",
                "status": "pass",
                "detail": "No unskipped vendor-corrected curve mnemonics detected.",
            }
        )

    return assertions


def _evaluate_hc_qc_assertions(
    nphi_raw: pd.Series,
    rhob_raw: pd.Series,
    nphi_hc: pd.Series,
    rhob_hc: pd.Series,
    hc_flag: pd.Series,
    shc_inv: Optional[pd.Series] = None,
    vsh_gr: Optional[pd.Series] = None,
    correction_method: str = "crossplot",
) -> List[Dict[str, str]]:
    """Run automated physical and diagnostic QC checks on hydrocarbon-corrected logs."""
    assertions: List[Dict[str, str]] = []
    nr = pd.to_numeric(nphi_raw, errors="coerce")
    rr = pd.to_numeric(rhob_raw, errors="coerce")
    nh = pd.to_numeric(nphi_hc, errors="coerce")
    rh = pd.to_numeric(rhob_hc, errors="coerce")
    hf = pd.to_numeric(hc_flag, errors="coerce").fillna(0.0)

    non_coal = rr.notna() & (rr >= 1.80) & (rr <= 3.05) & rh.notna() & nh.notna()
    nv = int(non_coal.sum())
    if nv > 0:
        rhob_oob = int(((rh[non_coal] < 1.80) | (rh[non_coal] > 3.05)).sum())
        nphi_oob = int(((nh[non_coal] < -0.05) | (nh[non_coal] > 0.60)).sum())
        total_oob = max(rhob_oob, nphi_oob)
        pct = (total_oob / nv) * 100.0
        status = "pass" if total_oob == 0 else ("warn" if pct <= 2.0 else "fail")
        assertions.append(
            {
                "id": "hc_physical_bounds",
                "label": "Corrected NPHI_HC / RHOB_HC physical bounds",
                "status": status,
                "detail": (
                    f"All {nv} non-coal samples within RHOB [1.80, 3.05] g/cc and NPHI [-0.05, 0.60] v/v."
                    if total_oob == 0
                    else f"{rhob_oob} RHOB_HC and {nphi_oob} NPHI_HC out-of-bounds across {nv} non-coal samples."
                ),
            }
        )

    water_mask = (hf < 0.5) & nr.notna() & rr.notna() & nh.notna() & rh.notna()
    if shc_inv is not None:
        si = pd.to_numeric(shc_inv, errors="coerce")
        water_mask = water_mask & (si.isna() | (si <= 1e-6))
    nw = int(water_mask.sum())
    if nw > 0:
        max_dr = float((rh[water_mask] - rr[water_mask]).abs().max())
        max_dn = float((nh[water_mask] - nr[water_mask]).abs().max())
        status = (
            "pass"
            if (max_dr <= 0.002 and max_dn <= 0.002)
            else ("warn" if (max_dr <= 0.01 and max_dn <= 0.01) else "fail")
        )
        assertions.append(
            {
                "id": "water_zone_null",
                "label": "Water-zone null check (unflagged samples unchanged)",
                "status": status,
                "detail": f"Max |ΔRHOB| = {max_dr:.4f} g/cc, max |ΔNPHI| = {max_dn:.4f} v/v across {nw} water/unflagged samples.",
            }
        )

    hc_mask = (hf >= 0.5) & nr.notna() & rr.notna() & nh.notna() & rh.notna()
    nhc = int(hc_mask.sum())
    if nhc > 0:
        mean_dr = float((rh[hc_mask] - rr[hc_mask]).mean())
        mean_dn = float((nh[hc_mask] - nr[hc_mask]).mean())
        status = "pass" if (mean_dr >= -0.001 and mean_dn >= -0.001) else "warn"
        assertions.append(
            {
                "id": "hc_shift_direction",
                "label": "HC-zone shift direction (NPHI & RHOB restoration)",
                "status": status,
                "detail": f"Mean ΔRHOB = {mean_dr:+.4f} g/cc, ΔNPHI = {mean_dn:+.4f} v/v over {nhc} flagged samples.",
            }
        )
    else:
        assertions.append(
            {
                "id": "hc_shift_direction",
                "label": "HC-zone shift direction (density restoration)",
                "status": "pass",
                "detail": "No hydrocarbon-flagged samples in interval.",
            }
        )

    if vsh_gr is not None:
        vg = pd.to_numeric(vsh_gr, errors="coerce")
        shale_mask = (vg >= 0.5) & nr.notna() & rr.notna() & nh.notna() & rh.notna()
        ns = int(shale_mask.sum())
        if ns > 0:
            shifted = int(
                (
                    ((rh[shale_mask] - rr[shale_mask]).abs() > 0.01)
                    | ((nh[shale_mask] - nr[shale_mask]).abs() > 0.01)
                ).sum()
            )
            pct = (shifted / ns) * 100.0
            status = "pass" if pct <= 2.0 else ("warn" if pct <= 10.0 else "fail")
            assertions.append(
                {
                    "id": "shale_protection",
                    "label": "Shale non-distortion check (VSH_GR ≥ 0.5)",
                    "status": status,
                    "detail": f"{shifted}/{ns} ({pct:.1f}%) shale samples shifted > 0.01.",
                }
            )

    if shc_inv is not None and correction_method in (
        "invaded_zone_standard",
        "sxo_flushed_zone",
    ):
        si = pd.to_numeric(shc_inv, errors="coerce").dropna()
        if len(si) > 0:
            oob = int(((si < -1e-6) | (si > 1.0 + 1e-6)).sum())
            status = "pass" if oob == 0 else "fail"
            assertions.append(
                {
                    "id": "sxo_bounds",
                    "label": "Flushed-zone saturation bounds (0 ≤ SHC_INV ≤ 1)",
                    "status": status,
                    "detail": (
                        f"All {len(si)} finite SHC_INV values within [0, 1] (mean {float(si.mean()):.3f})."
                        if oob == 0
                        else f"{oob}/{len(si)} SHC_INV values outside [0, 1]."
                    ),
                }
            )

    return assertions


def _run_env_corrections(
    project_id: int,
    well_name: str,
    df: pd.DataFrame,
    req: "WorkspaceEnvCorrectionRequest",
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    """Build the environment for one well and run the generic corrections.

    Request values override the well header/config. Returns the corrected
    DataFrame, the output column list and response metadata.
    """
    from quick_pp.environment import environment_from_config

    cfg, well_unit = _load_well_env_config(project_id, well_name)
    depth_unit = req.depth_unit or well_unit
    unit_note = None
    if depth_unit is None:
        depth_unit = "m"
        unit_note = "Well depth unit unknown; metres assumed."

    overrides: Dict[str, Any] = {
        "mud_type": req.mud_type,
        "water_depth": req.water_depth,
        "water_depth_unit": req.water_depth_unit,
        "seabed_temp_c": req.seabed_temp_c,
        "temp_gradient_c_per_km": req.temp_gradient_c_per_km,
        "formation_salinity_ppm": req.formation_salinity_ppm,
        "mud_salinity_ppm": req.salinity_ppm,
        "rm": req.rm,
        "rm_temp": req.rm_temp_c,
        "rmf": req.rmf,
        "rmf_temp": req.rmf_temp_c,
        "rm_temp_unit": "degC" if req.rm_temp_c is not None else None,
        "rmf_temp_unit": "degC" if req.rmf_temp_c is not None else None,
        "kcl_pct": req.kcl_pct,
        "barite": req.barite,
    }
    if req.mud_weight is not None:
        overrides["mud_weight_ppg"] = req.mud_weight
    if req.surface_temp is not None:
        overrides["surface_temp"] = req.surface_temp
        overrides["surface_temp_unit"] = "degF"
    if req.temp_grad is not None and req.temp_gradient_c_per_km is None:
        overrides["temp_gradient_c_per_km"] = (
            float(req.temp_grad) * (5.0 / 9.0) * (1000.0 / 30.48)
        )
    hs_rows: List[Dict[str, Any]] = []
    if getattr(req, "use_hole_sections", True):
        hs_rows = _load_well_hole_sections(project_id, well_name)
    if req.bht_records:
        overrides["bht_records"] = [r.model_dump() for r in req.bht_records]
    elif hs_rows:
        depth_scale_m = 0.3048 if str(depth_unit).lower() == "ft" else 1.0
        hs_bht_recs: List[Dict[str, float]] = []
        for s in hs_rows:
            bht_v = s.get("bht")
            if bht_v is None:
                continue
            try:
                tc = float(bht_v)
                bd = s.get("bht_depth")
                if bd is None:
                    bd = s.get("bottom")
                if bd is None:
                    continue
                dm = float(bd) * depth_scale_m
                if np.isfinite(tc) and np.isfinite(dm) and dm > 0:
                    hs_bht_recs.append({"depth_m": dm, "temp_c": tc})
            except (TypeError, ValueError):
                continue
        if hs_bht_recs:
            overrides["bht_records"] = hs_bht_recs
    if req.mud_program:
        overrides["mud_program"] = [iv.model_dump() for iv in req.mud_program]
    elif hs_rows:
        overrides["mud_program"] = [
            {
                "top": float(s["top"]),
                "bottom": float(s["bottom"]),
                "bit_size_in": float(s["bit_size"])
                if s.get("bit_size") is not None
                else None,
                "mud_type": str(s.get("mud_type") or "WBM").upper(),
                "mud_weight_ppg": float(s["mud_weight"])
                if s.get("mud_weight") is not None
                else None,
                "salinity_ppm": float(s["mud_salinity"])
                if s.get("mud_salinity") is not None
                else None,
                "rm": float(s["rm"]) if s.get("rm") is not None else None,
                "rm_temp_c": float(s["rm_temp"])
                if s.get("rm_temp") is not None
                else None,
                "rmf": float(s["rmf"]) if s.get("rmf") is not None else None,
                "rmf_temp_c": float(s["rmf_temp"])
                if s.get("rmf_temp") is not None
                else None,
                "rmc": float(s["rmc"]) if s.get("rmc") is not None else None,
                "rmc_temp_c": float(s["rmc_temp"])
                if s.get("rmc_temp") is not None
                else None,
                "filtrate_density": float(s["filtrate_density"])
                if s.get("filtrate_density") is not None
                else None,
                "kcl_pct": float(s["kcl_pct"])
                if s.get("kcl_pct") is not None
                else None,
                "barite": bool(s["barite"]) if s.get("barite") is not None else None,
            }
            for s in hs_rows
            if s.get("top") is not None and s.get("bottom") is not None
        ]
    use_hs = bool(getattr(req, "use_hole_sections", True))
    if not use_hs:
        cfg.pop("mud_program", None)
        if req.bitsize_default is not None:
            overrides["bit_size"] = float(req.bitsize_default)
    elif req.bitsize_default is not None and not cfg.get("bit_size"):
        overrides["bit_size"] = float(req.bitsize_default)
    if cfg.get("mud_type") is None and req.mud_type is None:
        cfg["mud_type"] = "WBM"
    if cfg.get("mud_type") is not None and str(cfg["mud_type"]).upper() not in (
        "WBM",
        "OBM",
        "SBM",
    ):
        cfg.pop("mud_type")
    env = environment_from_config(cfg, overrides, depth_unit=depth_unit)
    if unit_note:
        env.assumptions.insert(0, unit_note)

    df_env_in = df if use_hs else df.drop(columns=["BS"], errors="ignore")
    eff_bs_default = (
        float(cfg.get("bit_size") or req.bitsize_default)
        if use_hs
        else float(req.bitsize_default or 8.5)
    )

    vendor_detected = detect_vendor_corrected_curves(cfg)
    corr_df = apply_environmental_corrections(
        df_env_in,
        bitsize_default=eff_bs_default,
        rho_mudcake=req.rho_mudcake,
        depth_unit=depth_unit,
        mud_type=env.default_mud_type,
        washout_thold=req.washout_thold,
        good_conf=req.good_conf,
        unreliable_conf=req.unreliable_conf,
        tool_type=req.tool_type,
        environment=env,
        res_tool=req.res_tool,
        drho_limit=req.drho_limit,
        auto_bitsize=use_hs,
        gr_ref_hole_in=req.gr_ref_hole_in,
        standoff_in=req.standoff_in,
        nphi_matrix_from=req.nphi_matrix_from,
        nphi_matrix_to=req.nphi_matrix_to,
        skip_curves=req.skip_curves,
    )
    skip_norm = {str(c).strip().upper() for c in (req.skip_curves or ()) if c}
    unskipped_vendor = {k: v for k, v in vendor_detected.items() if k not in skip_norm}
    if unskipped_vendor:
        vendor_desc = ", ".join(
            f"{k} ({'/'.join(v)})" for k, v in sorted(unskipped_vendor.items())
        )
        env_notes = list(corr_df.attrs.get("env_assumptions") or [])
        env_notes.append(
            f"Probable vendor-corrected source curve(s) detected: {vendor_desc}. "
            "Verify LAS headers or add to skip_curves to avoid double-correction."
        )
        corr_df.attrs["env_assumptions"] = list(dict.fromkeys(env_notes))
    out_cols = [
        f"{log}{suf}"
        for log in ENV_QC_OUTPUT_CURVES
        for suf in ENV_QC_SUFFIXES
        if f"{log}{suf}" in corr_df.columns
    ] + [c for c in ENV_QC_SHARED_COLS if c in corr_df.columns]

    qc_summary: Dict[str, Any] = {}
    for log in ENV_QC_OUTPUT_CURVES:
        st_col, cf_col, dl_col = (
            f"{log}_QC_STATUS",
            f"{log}_QC_CONF",
            f"{log}_CORR_DELTA",
        )
        if st_col not in corr_df.columns:
            continue
        st = pd.to_numeric(corr_df[st_col], errors="coerce")
        valid = st >= 0
        nv = int(valid.sum())
        delta = pd.to_numeric(corr_df[dl_col], errors="coerce").abs()[valid]
        qc_summary[log] = {
            "samples": nv,
            "good_pct": round(float((st == 0).sum()) * 100.0 / nv, 1) if nv else 0.0,
            "corrected_pct": round(float((st == 1).sum()) * 100.0 / nv, 1)
            if nv
            else 0.0,
            "unreliable_pct": round(float((st == 2).sum()) * 100.0 / nv, 1)
            if nv
            else 0.0,
            "mean_conf": round(
                float(pd.to_numeric(corr_df[cf_col], errors="coerce")[valid].mean()), 3
            )
            if nv
            else None,
            "mean_abs_delta": round(float(delta.mean()), 5)
            if nv and delta.notna().any()
            else None,
            "p95_abs_delta": round(float(delta.quantile(0.95)), 5)
            if nv and delta.notna().any()
            else None,
        }
    qc_assertions = _evaluate_env_qc_assertions(
        df_env_in, corr_df, vendor_detected=vendor_detected, skip_curves=req.skip_curves
    )
    meta = {
        "qc_summary": qc_summary,
        "qc_assertions": qc_assertions,
        "assumptions": list(corr_df.attrs.get("env_assumptions") or []),
        "vendor_corrected_detected": vendor_detected,
        "environment": {
            "tool_type": req.tool_type,
            "depth_unit": depth_unit,
            "offshore": env.offshore,
            "water_depth_m": round(env.water_depth_m, 2),
            "top_temp_c": round(env.top_temp_c, 2),
            "gradient_c_per_km": round(env.gradient_c_per_km, 2),
            "mud_type": env.default_mud_type,
            "mud_weight_ppg": round(env.default_mud_weight_ppg, 2),
            "formation_salinity_ppm": env.formation_salinity_ppm,
            "mud_program_sections": len(env.mud_program),
        },
    }
    return corr_df, out_cols, meta


@router.post(
    "/wells/{well_name}/environmental_corrections",
    summary="Apply borehole environmental and invasion corrections to well logs",
)
def workspace_environmental_corrections(
    project_id: int, well_name: str, req: WorkspaceEnvCorrectionRequest
) -> Dict[str, Any]:
    """Apply generic environmental corrections and return corrected curves with QC outputs.

    Returns ``<LOG>_ENV_CORR`` plus per-curve ``_CORR_DELTA``, ``_SIGMA``,
    ``_QC_CONF``, ``_QC_STATUS``, and ``ENV_QC_REASON``, ``HOLE_SEVERITY``,
    ``ENV_TEMP_C`` and resistivity invasion outputs, together with a per-curve
    ``qc_summary`` and the list of ``assumptions`` that were made.
    """
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        corr_df, out_cols, meta = _run_env_corrections(project_id, well_name, df, req)
        out_df = corr_df[["DEPTH"] + out_cols].copy()
        saved_rows = 0
        if req.save and out_cols:
            saved_rows = _save_curves_to_well(project_id, well_name, out_df)
        elif out_cols:
            _update_in_memory_well_cache(project_id, well_name, out_df)
        stats = {col: _curve_summary_stats(out_df[col]) for col in out_cols}
        return {
            "well_name": well_name,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats,
            **meta,
            **dataframe_to_columnar(out_df),
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Environmental correction failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/depth_alignment",
    summary="Diagnose and optionally correct raw inter-log depth mismatches",
)
def workspace_depth_alignment(
    project_id: int, well_name: str, req: WorkspaceDepthAlignmentRequest
) -> Dict[str, Any]:
    """Run bed-boundary cross-correlation depth alignment QC and optionally shift curves.

    When ``req.apply`` is True, original unshifted curves are backed up to ``<CURVE>_ORI``
    (unless ``<CURVE>_ORI`` already exists) before writing bulk or dynamic depth shifts.
    """
    from quick_pp.depth_alignment import apply_depth_alignment, evaluate_depth_alignment

    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        _, well_unit = _load_well_env_config(project_id, well_name)
        eff_unit = well_unit or "m"

        # Convert shift parameters from req.shift_unit into the DataFrame's native depth unit
        unit_scale = 1.0
        if req.shift_unit == "m" and eff_unit == "ft":
            unit_scale = 1.0 / 0.3048
        elif req.shift_unit == "ft" and eff_unit == "m":
            unit_scale = 0.3048

        report = evaluate_depth_alignment(
            df,
            ref_curve=req.reference_curve,
            target_curves=req.target_curves,
            max_shift=float(req.max_shift) * unit_scale,
            window_size=float(req.window_size) * unit_scale,
            window_step=float(req.window_step) * unit_scale,
            exclude_badhole=req.exclude_badhole,
            depth_unit=eff_unit,
        )

        if not req.apply:
            return {
                "well_name": well_name,
                "applied": False,
                "saved": False,
                "saved_rows": 0,
                "alignment": report,
            }

        manual_scaled = (
            {
                k: float(v) * unit_scale
                for k, v in req.manual_shifts.items()
                if v is not None
            }
            if req.manual_shifts
            else None
        )
        shifted_df, applied_info = apply_depth_alignment(
            df,
            report,
            curves_to_shift=req.curves_to_shift,
            mode=req.shift_mode,
            manual_shifts=manual_scaled,
        )

        out_cols = list(applied_info.keys())
        ori_cols: List[str] = []
        if out_cols:
            isolated = _isolated_evaluation.get()
            full_df = (
                Config.canonicalize_dataframe(isolated.data.copy())
                if isolated is not None
                else Config.canonicalize_dataframe(
                    _get_merged_dataframe_sync(project_id, well_name)
                )
            )
            # Back up full-well unshifted curves to <CURVE>_ORI first so filtered-zone
            # shifts never truncate <CURVE>_ORI outside the active depth/zone filter.
            ori_backup_cols: Dict[str, Any] = {}
            if not full_df.empty and "DEPTH" in full_df.columns:
                ori_backup_cols["DEPTH"] = full_df["DEPTH"]
                for col in out_cols:
                    ori_name = f"{col}_ORI"
                    if (
                        not col.endswith("_ORI")
                        and ori_name not in full_df.columns
                        and col in full_df.columns
                    ):
                        ori_backup_cols[ori_name] = full_df[col]
                        ori_cols.append(ori_name)
            if ori_cols:
                ori_df = pd.DataFrame(ori_backup_cols)
                if req.save:
                    _save_curves_to_well(project_id, well_name, ori_df)
                else:
                    _update_in_memory_well_cache(project_id, well_name, ori_df)

            # Re-interpolate shifted curves using full_df source samples when available
            # so shifting across filtered-zone boundaries does not introduce edge NaNs.
            out_df = shifted_df[["DEPTH"] + out_cols].copy()
            if not full_df.empty and "DEPTH" in full_df.columns:
                full_d = pd.to_numeric(full_df["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                sub_d = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                for col in out_cols:
                    if col not in full_df.columns:
                        continue
                    full_v = pd.to_numeric(full_df[col], errors="coerce").to_numpy(
                        dtype=float
                    )
                    valid_fv = np.isfinite(full_d) & np.isfinite(full_v)
                    if valid_fv.sum() < 2:
                        continue
                    info = applied_info[col]
                    if info["mode"] == "dynamic":
                        # Map dynamic shift profile from sub_d onto full_d
                        diag = next(
                            (
                                r
                                for r in (report.get("curves") or [])
                                if r["curve"] == col
                            ),
                            None,
                        )
                        if diag and len(diag.get("windows") or []) >= 2:
                            from quick_pp.depth_alignment import (
                                _build_monotonic_shift_profile,
                            )

                            shift_full = _build_monotonic_shift_profile(
                                full_d[valid_fv],
                                diag["windows"],
                                fallback_shift=float(diag.get("suggested_shift", 0.0)),
                            )
                        else:
                            shift_full = np.full(
                                int(valid_fv.sum()), float(info["mean_shift"])
                            )
                    else:
                        shift_full = np.full(
                            int(valid_fv.sum()), float(info["mean_shift"])
                        )
                    warped_d = full_d[valid_fv] + shift_full
                    order = np.argsort(warped_d, kind="stable")
                    out_df[col] = np.interp(
                        sub_d,
                        warped_d[order],
                        full_v[valid_fv][order],
                        left=np.nan,
                        right=np.nan,
                    )

            saved_rows = 0
            if req.save:
                saved_rows = _save_curves_to_well(project_id, well_name, out_df)
            else:
                _update_in_memory_well_cache(project_id, well_name, out_df)

            shifted_eval_df = df.copy()
            for col in out_cols:
                shifted_eval_df[col] = out_df[col].to_numpy()
            post_report = evaluate_depth_alignment(
                shifted_eval_df,
                ref_curve=req.reference_curve,
                target_curves=req.target_curves,
                max_shift=float(req.max_shift) * unit_scale,
                window_size=float(req.window_size) * unit_scale,
                window_step=float(req.window_step) * unit_scale,
                exclude_badhole=req.exclude_badhole,
                depth_unit=eff_unit,
            )
            stats = {
                c: _curve_summary_stats(out_df[c], out_df["DEPTH"]) for c in out_cols
            }
            if ori_cols:
                for oc in ori_cols:
                    stats[oc] = _curve_summary_stats(ori_df[oc], ori_df["DEPTH"])
            # Include newly backed-up _ORI values on the active interval slice for immediate UI badge sync
            resp_df = out_df.copy()
            if ori_cols:
                ori_indexed = ori_df.drop_duplicates(
                    subset=["DEPTH"], keep="last"
                ).set_index("DEPTH")
                for oc in ori_cols:
                    resp_df[oc] = resp_df["DEPTH"].map(ori_indexed[oc]).to_numpy()
            return {
                "well_name": well_name,
                "applied": True,
                "saved": req.save,
                "saved_rows": saved_rows,
                "applied_shifts": applied_info,
                "ori_curves": ori_cols,
                "alignment": post_report,
                "pre_alignment": report,
                "stats": stats,
                **dataframe_to_columnar(resp_df),
            }

        return {
            "well_name": well_name,
            "applied": False,
            "saved": False,
            "saved_rows": 0,
            "applied_shifts": {},
            "ori_curves": [],
            "alignment": report,
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Depth alignment QC failed: {e}"
        ) from e


@router.post(
    "/stratigraphic_normalization",
    summary="Run multi-well stratigraphic (zone-by-zone) log normalization across project wells",
)
def workspace_stratigraphic_normalization(
    project_id: int, req: WorkspaceStratNormalizationRequest
) -> Dict[str, Any]:
    """Normalize log curves across all project wells per geological zone."""
    try:
        dfs = _load_multi_well_dfs(
            project_id,
            well_names=req.well_names,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
        )
        if not dfs:
            raise ValueError("No log data available across selected project wells.")

        combined = pd.concat(dfs, ignore_index=True)
        zone_col_used = "ZONES"
        if not req.by_zone:
            combined["_GLOBAL_ZONE"] = "ALL"
            zone_col_used = "_GLOBAL_ZONE"

        norm_df, report_df = stratigraphic_normalization(
            combined,
            key_well=req.key_well,
            zone_col=zone_col_used,
            quantiles=req.quantiles,
            logs=req.logs,
            well_col="WELL_NAME",
            method=req.method,
            exclude_badhole=req.exclude_badhole,
            return_report=True,
        )

        norm_cols = [f"{lg}_NORM" for lg in req.logs if f"{lg}_NORM" in norm_df.columns]
        saved_wells = 0
        if norm_cols:
            for wn, grp in norm_df.groupby("WELL_NAME"):
                sub_df = grp[["DEPTH"] + norm_cols]
                if req.save:
                    _save_curves_to_well(project_id, str(wn), sub_df)
                    saved_wells += 1
                else:
                    _update_in_memory_well_cache(project_id, str(wn), sub_df)

        return {
            "project_id": project_id,
            "method": req.method,
            "by_zone": req.by_zone,
            "exclude_badhole": req.exclude_badhole,
            "quantiles": list(req.quantiles),
            "normalized_curves": norm_cols,
            "normalized_columns": norm_cols,
            "saved": req.save,
            "saved_wells": saved_wells,
            "report": dataframe_to_records(report_df.round(4)),
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Stratigraphic normalization failed: {e}"
        ) from e


@router.post(
    "/multi_well_qaqc/distributions",
    summary="Compute multi-well and per-zone curve statistical distributions, anomaly flags, and plot data",
)
def workspace_multi_well_distributions(
    project_id: int, req: WorkspaceMultiWellDistributionsRequest
) -> Dict[str, Any]:
    """Return multi-well/zone distributions, quantile statistics, outlier/unit diagnostics, and sampled plot points."""
    try:
        dfs = _load_multi_well_dfs(
            project_id,
            well_names=req.well_names,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
        )
        if not dfs:
            raise ValueError("No well data available for the selected filters.")

        combined = pd.concat(dfs, ignore_index=True)
        active_curve = req.active_curve.strip().upper() or "GR"
        norm_curve = (
            f"{active_curve}_NORM"
            if not active_curve.endswith("_NORM")
            else active_curve
        )
        corr_curve = (
            f"{active_curve}_CORR"
            if not active_curve.endswith("_CORR")
            else active_curve
        )

        # Resolve BADHOLE column across combined dataframe
        bh_series = pd.Series(0, index=combined.index, dtype=int)
        for bh_col in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG"):
            if bh_col in combined.columns:
                s_bh = pd.to_numeric(combined[bh_col], errors="coerce").fillna(0.0)
                bh_series = bh_series | (s_bh >= 0.5).astype(int)
        combined["_BADHOLE_INT"] = bh_series

        # Filter out badhole for statistical calculations if requested
        stat_df = (
            combined[combined["_BADHOLE_INT"] == 0]
            if req.exclude_badhole and (combined["_BADHOLE_INT"] == 0).any()
            else combined
        )

        target_curves = list(
            dict.fromkeys(
                [c.strip().upper() for c in req.curves if c.strip()]
                + [active_curve, norm_curve, corr_curve]
            )
        )
        present_curves = [c for c in target_curves if c in combined.columns]

        # 1. Field-wide reference stats per curve
        field_stats: Dict[str, Dict[str, Optional[float]]] = {}
        for c in present_curves:
            s = (
                pd.to_numeric(stat_df[c], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            if s.empty:
                field_stats[c] = {
                    "count": 0,
                    "min": None,
                    "p05": None,
                    "p10": None,
                    "p25": None,
                    "p50": None,
                    "mean": None,
                    "std": None,
                    "p75": None,
                    "p90": None,
                    "p95": None,
                    "max": None,
                }
            else:
                arr = s.to_numpy(dtype=float)
                qs = np.percentile(arr, [5, 10, 25, 50, 75, 90, 95])
                field_stats[c] = {
                    "count": int(len(arr)),
                    "min": round(float(np.min(arr)), 4),
                    "p05": round(float(qs[0]), 4),
                    "p10": round(float(qs[1]), 4),
                    "p25": round(float(qs[2]), 4),
                    "p50": round(float(qs[3]), 4),
                    "mean": round(float(np.mean(arr)), 4),
                    "std": round(float(np.std(arr)), 4),
                    "p75": round(float(qs[4]), 4),
                    "p90": round(float(qs[5]), 4),
                    "p95": round(float(qs[6]), 4),
                    "max": round(float(np.max(arr)), 4),
                }

        # 2. Group statistics for active_curve (and optional norm_curve)
        group_mode = req.group_by.strip().lower()
        if group_mode == "zone":
            group_cols = ["ZONES"]
        elif group_mode == "well_zone":
            group_cols = ["WELL_NAME", "ZONES"]
        else:
            group_cols = ["WELL_NAME"]

        f_st = field_stats.get(active_curve, {})
        f_p50 = f_st.get("p50")
        f_iqr = (
            (f_st["p75"] - f_st["p25"])
            if (f_st.get("p75") is not None and f_st.get("p25") is not None)
            else None
        )
        var_bounds = Config.VARS.get(active_curve, {})

        group_stats: List[Dict[str, Any]] = []
        for grp_key, grp_df in combined.groupby(group_cols, sort=False, dropna=False):
            if not isinstance(grp_key, tuple):
                grp_key = (grp_key,)
            well_label = str(grp_key[0]) if group_mode != "zone" else "ALL_WELLS"
            zone_label = (
                str(grp_key[0])
                if group_mode == "zone"
                else (str(grp_key[1]) if len(grp_key) > 1 else "ALL")
            )

            total_n = len(grp_df)
            bh_n = int(grp_df["_BADHOLE_INT"].sum())
            bh_pct = round((bh_n / total_n) * 100.0, 2) if total_n > 0 else 0.0

            eval_grp = (
                grp_df[grp_df["_BADHOLE_INT"] == 0]
                if req.exclude_badhole and (grp_df["_BADHOLE_INT"] == 0).any()
                else grp_df
            )
            s = (
                pd.to_numeric(eval_grp[active_curve], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
                if active_curve in eval_grp.columns
                else pd.Series(dtype=float)
            )

            if s.empty:
                group_stats.append(
                    {
                        "WELL_NAME": well_label,
                        "ZONE": zone_label,
                        "CURVE": active_curve,
                        "COUNT": 0,
                        "BADHOLE_PCT": bh_pct,
                        "MIN": None,
                        "P10": None,
                        "P25": None,
                        "P50": None,
                        "MEAN": None,
                        "STD": None,
                        "P75": None,
                        "P90": None,
                        "MAX": None,
                        "NORM_P50": None,
                        "DRIFT": None,
                        "STATUS": "MISSING",
                    }
                )
                continue

            arr = s.to_numpy(dtype=float)
            qs = np.percentile(arr, [10, 25, 50, 75, 90])
            w_min = float(np.min(arr))
            w_max = float(np.max(arr))
            w_p50 = float(qs[2])
            drift = round(w_p50 - f_p50, 4) if f_p50 is not None else 0.0

            norm_p50 = None
            if norm_curve in eval_grp.columns and norm_curve != active_curve:
                s_norm = (
                    pd.to_numeric(eval_grp[norm_curve], errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                )
                if not s_norm.empty:
                    norm_p50 = round(float(np.median(s_norm)), 4)

            status = "OK"
            if active_curve in ("NPHI", "PHIT", "PHIE", "SWT") and w_p50 > 1.2:
                status = "UNIT_MISMATCH (%)"
            elif ("min" in var_bounds and w_min < var_bounds["min"]) or (
                "max" in var_bounds and w_max > var_bounds["max"]
            ):
                status = "OUT_OF_BOUNDS"
            elif f_iqr is not None and f_iqr > 1e-6 and abs(drift) > 1.25 * f_iqr:
                status = "HIGH_DRIFT"

            group_stats.append(
                {
                    "WELL_NAME": well_label,
                    "ZONE": zone_label,
                    "CURVE": active_curve,
                    "COUNT": int(len(arr)),
                    "BADHOLE_PCT": bh_pct,
                    "MIN": round(w_min, 4),
                    "P10": round(float(qs[0]), 4),
                    "P25": round(float(qs[1]), 4),
                    "P50": round(w_p50, 4),
                    "MEAN": round(float(np.mean(arr)), 4),
                    "STD": round(float(np.std(arr)), 4),
                    "P75": round(float(qs[3]), 4),
                    "P90": round(float(qs[4]), 4),
                    "MAX": round(w_max, 4),
                    "NORM_P50": norm_p50,
                    "DRIFT": drift,
                    "STATUS": status,
                }
            )

        # 3. Scan across all loaded wells for actionable anomalies (aliases, unit mismatches, outer limits)
        anomalies: List[Dict[str, Any]] = []
        for wdf in dfs:
            wn = str(wdf["WELL_NAME"].iloc[0])
            w_cols = set(wdf.columns)
            # Check missing standard curves that have aliases present
            for std_col, aliases in STANDARD_ALIAS_MAP.items():
                if std_col not in w_cols or not wdf[std_col].notna().any():
                    found_alias = next(
                        (a for a in aliases if a in w_cols and wdf[a].notna().any()),
                        None,
                    )
                    if found_alias:
                        anomalies.append(
                            {
                                "well_name": wn,
                                "curve": std_col,
                                "type": "alias",
                                "source_curve": found_alias,
                                "target_curve": std_col,
                                "message": f"{wn}: Missing '{std_col}', found alias '{found_alias}'",
                            }
                        )
            # Check unit mismatch on NPHI (percent vs v/v)
            if "NPHI" in w_cols:
                s_nphi = pd.to_numeric(wdf["NPHI"], errors="coerce").dropna()
                if not s_nphi.empty and float(s_nphi.median()) > 1.2:
                    anomalies.append(
                        {
                            "well_name": wn,
                            "curve": "NPHI",
                            "type": "unit_scale",
                            "scale": 0.01,
                            "message": f"{wn}: NPHI median is {float(s_nphi.median()):.1f} (looks like % instead of v/v)",
                        }
                    )
            # Check outer limits from Config.VARS
            for var_name, v_dict in Config.VARS.items():
                if var_name in w_cols and ("min" in v_dict or "max" in v_dict):
                    s_v = pd.to_numeric(wdf[var_name], errors="coerce").dropna()
                    if s_v.empty:
                        continue
                    n_out = int(
                        (
                            (s_v < v_dict.get("min", -np.inf))
                            | (s_v > v_dict.get("max", np.inf))
                        ).sum()
                    )
                    if n_out > 0:
                        anomalies.append(
                            {
                                "well_name": wn,
                                "curve": var_name,
                                "type": "outer_limits",
                                "count": n_out,
                                "message": f"{wn}: {var_name} has {n_out} pts outside [{v_dict.get('min')}, {v_dict.get('max')}]",
                            }
                        )

        # 4. Downsample plot points per well for fast Plotly rendering
        sampled_parts: List[pd.DataFrame] = []
        max_pts = max(100, int(req.max_points_per_well))
        for wdf in dfs:
            sub = (
                wdf[wdf.get("BADHOLE", 0) == 0]
                if req.exclude_badhole and "BADHOLE" in wdf.columns
                else wdf
            )
            if len(sub) > max_pts:
                stride = max(1, len(sub) // max_pts)
                sub = sub.iloc[::stride]
            sampled_parts.append(sub)

        sampled_df = (
            pd.concat(sampled_parts, ignore_index=True)
            if sampled_parts
            else pd.DataFrame()
        )

        def _col_list(df_in: pd.DataFrame, col_name: str) -> list:
            if df_in.empty or col_name not in df_in.columns:
                return []
            s = pd.to_numeric(df_in[col_name], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            return [round(float(x), 6) if pd.notna(x) else None for x in s.tolist()]

        bh_sampled = pd.Series(0, index=sampled_df.index, dtype=int)
        for bh_col in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG"):
            if bh_col in sampled_df.columns:
                s_bh = pd.to_numeric(sampled_df[bh_col], errors="coerce").fillna(0.0)
                bh_sampled = bh_sampled | (s_bh >= 0.5).astype(int)

        available_zones = sorted(
            {str(z) for z in combined["ZONES"].dropna().unique() if str(z).strip()}
        )
        available_curves = sorted(
            [
                str(c)
                for c in combined.columns
                if str(c) not in ("DEPTH", "DEPT", "WELL_NAME", "ZONES", "_BADHOLE_INT")
                and not str(c).startswith("TOP_")
                and not str(c).startswith("CONTACT_")
                and not str(c).startswith("PRESSURE_")
            ]
        )

        return {
            "project_id": project_id,
            "active_curve": active_curve,
            "norm_curve": norm_curve if norm_curve in combined.columns else None,
            "corr_curve": corr_curve if corr_curve in combined.columns else None,
            "group_by": group_mode,
            "exclude_badhole": req.exclude_badhole,
            "available_curves": available_curves,
            "available_zones": available_zones,
            "field_stats": field_stats,
            "group_stats": group_stats,
            "anomalies": anomalies,
            "plot_data": {
                "well_names": (
                    sampled_df["WELL_NAME"].astype(str).tolist()
                    if not sampled_df.empty
                    else []
                ),
                "zones": (
                    sampled_df["ZONES"].astype(str).tolist()
                    if not sampled_df.empty
                    else []
                ),
                "depths": _col_list(sampled_df, "DEPTH"),
                "badhole": bh_sampled.tolist() if not sampled_df.empty else [],
                "values": _col_list(sampled_df, active_curve),
                "norm_values": (
                    _col_list(sampled_df, norm_curve)
                    if norm_curve in sampled_df.columns and norm_curve != active_curve
                    else []
                ),
                "corr_values": (
                    _col_list(sampled_df, corr_curve)
                    if corr_curve in sampled_df.columns and corr_curve != active_curve
                    else []
                ),
                "nphi": _col_list(sampled_df, "NPHI"),
                "rhob": _col_list(sampled_df, "RHOB"),
                "gr": _col_list(sampled_df, "GR"),
            },
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Multi-well distribution computation failed: {e}",
        ) from e


@router.post(
    "/multi_well_qaqc/badhole_flagging",
    summary="Run batch badhole flagging across selected project wells",
)
def workspace_multi_well_badhole_flagging(
    project_id: int, req: WorkspaceMultiWellBadholeRequest
) -> Dict[str, Any]:
    """Execute badhole_flagging across multiple wells and optionally save BADHOLE, BS, and DCALI."""
    try:
        dfs = _load_multi_well_dfs(
            project_id,
            well_names=req.well_names,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
        )
        if not dfs:
            raise ValueError("No wells available for batch badhole flagging.")

        well_summaries: List[Dict[str, Any]] = []
        total_samples = 0
        total_flagged = 0
        saved_wells = 0

        for wdf in dfs:
            wn = str(wdf["WELL_NAME"].iloc[0])
            wdf_bh = wdf.drop(columns=["BS"], errors="ignore")
            if req.use_hole_sections and "DEPTH" in wdf_bh.columns:
                hs_list = _load_well_hole_sections(project_id, wn)
                if hs_list:
                    bs_from_hs = _synthesize_bitsize_series(wdf_bh["DEPTH"], hs_list)
                    if bs_from_hs.notna().any():
                        wdf_bh = wdf_bh.copy()
                        wdf_bh["BS"] = bs_from_hs
            bh_df = badhole_flagging(
                wdf_bh,
                thold=req.cali_threshold,
                use_cali=req.use_cali,
                auto_bitsize=req.auto_bitsize,
                bitsize_default=req.bitsize_default,
                use_drho=req.use_drho,
                drho_threshold=req.drho_threshold,
                use_rhob_nphi=req.use_rhob_nphi,
                rhob_min=req.rhob_min,
                rhob_max=req.rhob_max,
                nphi_max=req.nphi_max,
                exclude_coal=req.exclude_coal,
                use_rugosity=req.use_rugosity,
                rugosity_window=req.rugosity_window,
                rhob_trend_factor=req.rhob_trend_factor,
                cali_spike_threshold=req.cali_spike_threshold,
                cali_deriv_threshold=req.cali_deriv_threshold,
            )
            summary = dict(bh_df.attrs.get("badhole_summary", {}))
            out_cols = [
                c
                for c in ("BADHOLE", "BADHOLE_BASE", "BS", "DCALI")
                if c in bh_df.columns
            ]
            if out_cols and "DEPTH" in bh_df.columns:
                sub_df = bh_df[["DEPTH"] + out_cols].copy()
                if "BADHOLE" in sub_df.columns and "BADHOLE_BASE" not in sub_df.columns:
                    sub_df["BADHOLE_BASE"] = sub_df["BADHOLE"].copy()
                if req.save:
                    _save_curves_to_well(project_id, wn, sub_df)
                    saved_wells += 1
                else:
                    _update_in_memory_well_cache(project_id, wn, sub_df)

            n_s = int(summary.get("total_samples", len(bh_df)))
            n_f = int(summary.get("flagged_count", 0))
            total_samples += n_s
            total_flagged += n_f
            well_summaries.append(
                {
                    "WELL_NAME": wn,
                    "TOTAL": n_s,
                    "FLAGGED": n_f,
                    "FLAGGED_PCT": summary.get("flagged_pct", 0.0),
                    "CALI": summary.get("cali_flagged", 0),
                    "DRHO": summary.get("drho_flagged", 0),
                    "RHOB_NPHI": summary.get("rhob_nphi_flagged", 0),
                    "RUGOSITY": summary.get("rugosity_flagged", 0),
                }
            )

        return {
            "project_id": project_id,
            "saved": req.save,
            "saved_wells": saved_wells,
            "total_samples": total_samples,
            "total_flagged": total_flagged,
            "total_flagged_pct": (
                round((total_flagged / total_samples) * 100.0, 2)
                if total_samples > 0
                else 0.0
            ),
            "well_summaries": well_summaries,
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Batch badhole flagging failed: {e}"
        ) from e


@router.post(
    "/multi_well_qaqc/environmental_corrections",
    summary="Apply borehole environmental and invasion corrections across multiple wells",
)
def workspace_multi_well_environmental_corrections(
    project_id: int, req: WorkspaceMultiWellEnvCorrectionRequest
) -> Dict[str, Any]:
    """Run apply_environmental_corrections across selected project wells."""
    try:
        dfs = _load_multi_well_dfs(
            project_id,
            well_names=req.well_names,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
        )
        if not dfs:
            raise ValueError("No wells available for batch environmental corrections.")

        well_summaries: List[Dict[str, Any]] = []
        all_corr_cols: set[str] = set()
        saved_wells = 0

        for wdf in dfs:
            wn = str(wdf["WELL_NAME"].iloc[0])
            if "DEPTH" in wdf.columns:
                wdf = wdf.sort_values("DEPTH").reset_index(drop=True)
            corr_df, corr_cols, meta = _run_env_corrections(project_id, wn, wdf, req)
            all_corr_cols.update(corr_cols)
            if corr_cols and "DEPTH" in corr_df.columns:
                sub_df = corr_df[["DEPTH"] + corr_cols].copy()
                if req.save:
                    _save_curves_to_well(project_id, wn, sub_df)
                    saved_wells += 1
                else:
                    _update_in_memory_well_cache(project_id, wn, sub_df)

            well_summaries.append(
                {
                    "WELL_NAME": wn,
                    "ROWS": len(corr_df),
                    "CURVES_CORRECTED": ", ".join(
                        c for c in corr_cols if c.endswith("_ENV_CORR")
                    ),
                    **{
                        f"{log}_UNRELIABLE_PCT": s["unreliable_pct"]
                        for log, s in meta["qc_summary"].items()
                    },
                    **{
                        f"{log}_MEAN_CONF": s["mean_conf"]
                        for log, s in meta["qc_summary"].items()
                    },
                    "ASSUMPTIONS": len(meta["assumptions"]),
                }
            )

        return {
            "project_id": project_id,
            "saved": req.save,
            "saved_wells": saved_wells,
            "corrected_curves": sorted(all_corr_cols),
            "well_summaries": well_summaries,
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Batch environmental corrections failed: {e}"
        ) from e


@router.post(
    "/multi_well_qaqc/conditioning",
    summary="Run batch curve alias harmonization, outer-limit clipping, or unit scaling across wells",
)
def workspace_multi_well_conditioning(
    project_id: int, req: WorkspaceMultiWellConditioningRequest
) -> Dict[str, Any]:
    """Execute batch curve conditioning (harmonize_aliases, outer_limits, or unit_scale) across project wells."""
    try:
        dfs = _load_multi_well_dfs(
            project_id,
            well_names=req.well_names,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
        )
        if not dfs:
            raise ValueError("No wells available for batch conditioning.")

        act = req.action.strip().lower()
        changes: List[Dict[str, Any]] = []
        updated_wells = 0

        if act == "harmonize_aliases":
            alias_dict = dict(STANDARD_ALIAS_MAP)
            if req.alias_map:
                for k, v in req.alias_map.items():
                    alias_dict[k.strip().upper()] = [
                        str(x).strip().upper() for x in v if str(x).strip()
                    ]
            if req.source_curve and req.target_curve:
                alias_dict = {
                    req.target_curve.strip().upper(): [req.source_curve.strip().upper()]
                }

            for wdf in dfs:
                wn = str(wdf["WELL_NAME"].iloc[0])
                mapped_cols: Dict[str, pd.Series] = {}
                for target_col, aliases in alias_dict.items():
                    if target_col in wdf.columns and wdf[target_col].notna().any():
                        continue
                    found = next(
                        (
                            a
                            for a in aliases
                            if a in wdf.columns and wdf[a].notna().any()
                        ),
                        None,
                    )
                    if found:
                        mapped_cols[target_col] = pd.to_numeric(
                            wdf[found], errors="coerce"
                        )
                        changes.append(
                            {
                                "WELL_NAME": wn,
                                "ACTION": "ALIAS_MAP",
                                "SOURCE": found,
                                "TARGET": target_col,
                                "COUNT": int(mapped_cols[target_col].notna().sum()),
                            }
                        )
                if mapped_cols and "DEPTH" in wdf.columns:
                    sub_df = pd.DataFrame({"DEPTH": wdf["DEPTH"], **mapped_cols})
                    if req.save:
                        _save_curves_to_well(project_id, wn, sub_df)
                    else:
                        _update_in_memory_well_cache(project_id, wn, sub_df)
                    updated_wells += 1

        elif act == "outer_limits":
            target_vars = (
                [c.strip().upper() for c in req.curves if c.strip()]
                if req.curves
                else list(Config.VARS.keys())
            )
            for wdf in dfs:
                wn = str(wdf["WELL_NAME"].iloc[0])
                cols_present = [
                    c
                    for c in target_vars
                    if c in wdf.columns
                    and c in Config.VARS
                    and ("min" in Config.VARS[c] or "max" in Config.VARS[c])
                ]
                if not cols_present or "DEPTH" not in wdf.columns:
                    continue
                cleaned = handle_outer_limit(
                    wdf[["DEPTH"] + cols_present], fill=req.fill
                )
                modified_cols = []
                for c in cols_present:
                    s_before = pd.to_numeric(wdf[c], errors="coerce")
                    s_after = pd.to_numeric(cleaned[c], errors="coerce")
                    n_diff = int(
                        (
                            (s_before.notna() != s_after.notna())
                            | (
                                s_before.notna()
                                & s_after.notna()
                                & ((s_before - s_after).abs() > 1e-9)
                            )
                        ).sum()
                    )
                    if n_diff > 0:
                        modified_cols.append(c)
                        changes.append(
                            {
                                "WELL_NAME": wn,
                                "ACTION": "CLAMP" if req.fill else "NULL_OUTLIERS",
                                "SOURCE": c,
                                "TARGET": c,
                                "COUNT": n_diff,
                            }
                        )
                if modified_cols:
                    _preserve_ori_backups_for_well(
                        project_id, wn, modified_cols, save=req.save
                    )
                    sub_df = cleaned[["DEPTH"] + modified_cols]
                    if req.save:
                        _save_curves_to_well(project_id, wn, sub_df)
                    else:
                        _update_in_memory_well_cache(project_id, wn, sub_df)
                    updated_wells += 1

        elif act == "unit_scale":
            src = (req.source_curve or req.target_curve or "NPHI").strip().upper()
            dst = (req.target_curve or src).strip().upper()
            for wdf in dfs:
                wn = str(wdf["WELL_NAME"].iloc[0])
                if src not in wdf.columns or "DEPTH" not in wdf.columns:
                    continue
                s = pd.to_numeric(wdf[src], errors="coerce")
                if not s.notna().any():
                    continue
                _preserve_ori_backups_for_well(project_id, wn, [dst], save=req.save)
                s_scaled = s * float(req.scale) + float(req.offset)
                sub_df = pd.DataFrame({"DEPTH": wdf["DEPTH"], dst: s_scaled})
                if req.save:
                    _save_curves_to_well(project_id, wn, sub_df)
                else:
                    _update_in_memory_well_cache(project_id, wn, sub_df)
                updated_wells += 1
                changes.append(
                    {
                        "WELL_NAME": wn,
                        "ACTION": f"SCALE (×{req.scale:g}{f' +{req.offset:g}' if req.offset else ''})",
                        "SOURCE": src,
                        "TARGET": dst,
                        "COUNT": int(s_scaled.notna().sum()),
                    }
                )
        else:
            raise ValueError(f"Unsupported conditioning action: {act}")

        return {
            "project_id": project_id,
            "action": act,
            "saved": req.save,
            "updated_wells": updated_wells,
            "changes": changes,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Batch conditioning failed: {e}"
        ) from e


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


def _drop_columns_from_well(
    project_id: int, well_name: str, cols_to_drop: List[str], save: bool = True
) -> List[str]:
    """Drop non-protected curve columns from memory caches, ephemeral state, and optionally DB."""
    from sqlalchemy import bindparam, text

    protected = {"DEPTH", "DEPT", "WELL_NAME", "ZONES"}
    clean_cols = sorted(
        {
            str(c).strip().upper()
            for c in cols_to_drop
            if str(c).strip() and str(c).strip().upper() not in protected
        }
    )
    if not clean_cols:
        return []

    for key, (_, cdf) in list(_merged_data_cache.items()):
        if key.startswith(f"{project_id}_{well_name}_"):
            updated = cdf.drop(columns=clean_cols, errors="ignore")
            _merged_data_cache[key] = (time.time(), updated)

    eph_proj = _ephemeral_wells.get(project_id, {})
    if well_name in eph_proj:
        eph_entry = eph_proj[well_name]
        if isinstance(eph_entry, pd.DataFrame):
            eph_proj[well_name] = eph_entry.drop(columns=clean_cols, errors="ignore")
        elif isinstance(eph_entry, dict) and isinstance(
            eph_entry.get("data"), pd.DataFrame
        ):
            eph_entry["data"] = eph_entry["data"].drop(
                columns=clean_cols, errors="ignore"
            )

    if save and not is_demo_mode():
        db_name = resolve_db_well_name(project_id, well_name)
        with get_db() as session:
            well_orm = session.scalar(
                select(db_models.Well).filter_by(project_id=project_id, name=db_name)
            )
            if well_orm:
                target_set = set(clean_cols)
                cids = [
                    c.curve_id
                    for c in well_orm.curves
                    if str(c.mnemonic).upper() in target_set and c.curve_id is not None
                ]
                if cids:
                    session.execute(
                        text(
                            "DELETE FROM curve_data WHERE curve_id IN :cids"
                        ).bindparams(bindparam("cids", expanding=True)),
                        {"cids": cids},
                    )
                    session.execute(
                        text("DELETE FROM curves WHERE curve_id IN :cids").bindparams(
                            bindparam("cids", expanding=True)
                        ),
                        {"cids": cids},
                    )
                    session.flush()
        invalidate_well_cache(project_id=project_id, well_name=well_name)

    return clean_cols


class WorkspaceQaqcResetRequest(BaseModel):
    action: Literal["restore_ori", "clear_curves"] = Field(
        ...,
        description="'restore_ori' restores edited curves from *_ORI backups; 'clear_curves' drops calculated/conditioned curves",
    )
    well_names: Optional[List[str]] = Field(
        None, description="Target well names (None = all project wells)"
    )
    curves: Optional[List[str]] = Field(
        None,
        description="Base curve names to restore (for restore_ori) or explicit curve mnemonics to drop (for clear_curves)",
    )
    suffixes: Optional[List[str]] = Field(
        None,
        description="Curve suffixes to match for clear_curves (e.g. ['_NORM'], ['_IMP'], ['_ENV_CORR'])",
    )
    groups: Optional[List[str]] = Field(
        None,
        description="Calculated curve groups to clear (e.g. ['qaqc', 'perm'])",
    )
    drop_ori: bool = Field(
        True,
        description="Drop *_ORI backup columns after restoring base curves so curves return to clean Raw state",
    )
    save: bool = Field(True, description="Persist reset to database")


@router.post(
    "/qaqc/reset",
    summary="Restore raw curves from *_ORI backups or clear conditioned/calculated curves across wells",
)
@router.post(
    "/multi_well_qaqc/reset",
    include_in_schema=False,
)
def workspace_qaqc_reset(
    project_id: int, req: WorkspaceQaqcResetRequest
) -> Dict[str, Any]:
    """Unified reset endpoint for single-well and multi-well QAQC & downstream modules."""
    try:
        if req.well_names:
            target_wells = [str(w).strip() for w in req.well_names if str(w).strip()]
        else:
            proj_summary = get_project_summary(project_id)
            target_wells = [
                str(w["name"]) for w in proj_summary.get("wells", []) if w.get("name")
            ]

        protected = {"DEPTH", "DEPT", "WELL_NAME", "ZONES"}
        well_summaries: List[Dict[str, Any]] = []
        affected_wells = 0

        if req.action == "restore_ori":
            req_bases = (
                {
                    str(c).strip().upper().removesuffix("_ORI")
                    for c in req.curves
                    if str(c).strip()
                }
                if req.curves
                else None
            )
            all_restored: set[str] = set()
            for wn in target_wells:
                full_df = _get_merged_dataframe_sync(project_id, wn)
                if full_df.empty or "DEPTH" not in full_df.columns:
                    continue
                restored_map: Dict[str, pd.Series] = {}
                ori_cols_used: List[str] = []
                for col in list(full_df.columns):
                    ucol = str(col).strip().upper()
                    if (
                        not ucol.endswith("_ORI")
                        or ucol in _PROTECTED_CORE_ORI_COLS
                        or len(ucol) <= 4
                    ):
                        continue
                    base_col = ucol[:-4]
                    if base_col in protected:
                        continue
                    if req_bases is not None and base_col not in req_bases:
                        continue
                    ori_s = pd.to_numeric(full_df[col], errors="coerce")
                    restored_map[base_col] = ori_s
                    ori_cols_used.append(ucol)

                if restored_map:
                    sub_df = pd.DataFrame({"DEPTH": full_df["DEPTH"], **restored_map})
                    if req.save:
                        _save_curves_to_well(project_id, wn, sub_df)
                    else:
                        _update_in_memory_well_cache(project_id, wn, sub_df)
                    dropped_ori: List[str] = []
                    if req.drop_ori and ori_cols_used:
                        dropped_ori = _drop_columns_from_well(
                            project_id, wn, ori_cols_used, save=req.save
                        )
                    affected_wells += 1
                    all_restored.update(restored_map.keys())
                    well_summaries.append(
                        {
                            "well_name": wn,
                            "restored_curves": sorted(restored_map.keys()),
                            "dropped_ori": dropped_ori,
                        }
                    )
            return {
                "project_id": project_id,
                "action": "restore_ori",
                "saved": req.save,
                "affected_wells": affected_wells,
                "restored_curves": sorted(all_restored),
                "well_summaries": well_summaries,
            }

        # action == "clear_curves"
        explicit_set: set[str] = set()
        if req.curves:
            for c in req.curves:
                uc = str(c).strip().upper()
                if uc and uc not in protected:
                    explicit_set.add(uc)
        if req.groups:
            for g in req.groups:
                g_key = str(g).strip().lower().replace("-", "_")
                for col in CALCULATED_CURVES_BY_GROUP.get(g_key, ()):
                    explicit_set.add(col)
        suffixes_tup = tuple(
            str(s).strip().upper() for s in (req.suffixes or []) if str(s).strip()
        )
        all_cleared: set[str] = set()

        for wn in target_wells:
            full_df = _get_merged_dataframe_sync(project_id, wn)
            matched: List[str] = []
            if not full_df.empty:
                for col in list(full_df.columns):
                    ucol = str(col).strip().upper()
                    if ucol in protected:
                        continue
                    if ucol in explicit_set:
                        matched.append(ucol)
                    elif (
                        suffixes_tup
                        and not ucol.endswith("_ORI")
                        and ucol.endswith(suffixes_tup)
                    ):
                        matched.append(ucol)
            elif explicit_set:
                matched = sorted(explicit_set)

            if matched:
                dropped = _drop_columns_from_well(
                    project_id, wn, matched, save=req.save
                )
                if dropped:
                    affected_wells += 1
                    all_cleared.update(dropped)
                    well_summaries.append({"well_name": wn, "cleared_curves": dropped})

        return {
            "project_id": project_id,
            "action": "clear_curves",
            "saved": req.save,
            "affected_wells": affected_wells,
            "cleared_curves": sorted(all_cleared),
            "well_summaries": well_summaries,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"QAQC reset failed: {e}") from e


@router.post(
    "/optimize_fwl",
    summary="Optimize Multi-Well Free Water Level (FWL) & Transition Zone across project wells",
)
def workspace_optimize_fwl(
    project_id: int, req: WorkspaceOptimizeFwlRequest
) -> Dict[str, Any]:
    """Simultaneously optimize Free Water Level across all project wells and reconcile Sw_log vs Sw_SHM."""
    try:
        proj_summary = get_project_summary(project_id)
        well_names = [w["name"] for w in proj_summary.get("wells", [])]
        if req.well_names:
            allowed = {str(w).strip() for w in req.well_names if str(w).strip()}
            if allowed:
                well_names = [w for w in well_names if w in allowed]
        if not well_names:
            raise ValueError("No wells found in project.")

        dfs = []
        skipped_no_tvd_wells: List[str] = []
        for wdf in _load_multi_well_dfs(project_id, well_names=well_names):
            wn = str(wdf["WELL_NAME"].iloc[0])
            wdf = wdf.copy()
            tvd_col = next(
                (
                    c
                    for c in (
                        "TVDSS",
                        "DEPT_TVDSS",
                        "DEPTH_TVDSS",
                        "TVD_SS",
                        "TVD",
                        "DEPT_TVD",
                        "DEPTH_TVD",
                    )
                    if c in wdf.columns
                    and pd.to_numeric(wdf[c], errors="coerce").notna().sum() >= 2
                ),
                None,
            )
            if tvd_col is None:
                skipped_no_tvd_wells.append(wn)
                continue
            s_tvd_opt = pd.to_numeric(wdf[tvd_col], errors="coerce")
            if (
                tvd_col in ("TVDSS", "DEPT_TVDSS", "DEPTH_TVDSS", "TVD_SS")
                and (s_tvd_opt.dropna() < 0).mean() > 0.8
            ):
                s_tvd_opt = s_tvd_opt.abs()
            wdf["TVD"] = s_tvd_opt
            wdf["TVDSS"] = s_tvd_opt
            wdf = wdf[wdf["TVD"].notna()].copy()
            if len(wdf) < 2:
                skipped_no_tvd_wells.append(wn)
                continue
            opt_pair = str(getattr(req, "pseudo_j_pair", None) or "").strip().lower()
            if (
                opt_pair == "phie_swe"
                and "PHIE" in wdf.columns
                and pd.to_numeric(wdf["PHIE"], errors="coerce").notna().any()
            ):
                wdf["PHIT"] = pd.to_numeric(wdf["PHIE"], errors="coerce")
            elif "PHIT" not in wdf.columns or not wdf["PHIT"].notna().any():
                if "RHOB" in wdf.columns and wdf["RHOB"].notna().any():
                    wdf["PHIT"] = (
                        (2.65 - pd.to_numeric(wdf["RHOB"], errors="coerce")) / 1.65
                    ).clip(0.01, 0.45)
                elif "NPHI" in wdf.columns and wdf["NPHI"].notna().any():
                    wdf["PHIT"] = pd.to_numeric(wdf["NPHI"], errors="coerce").clip(
                        0.01, 0.45
                    )
            if (
                "PERM_TRANS" in wdf.columns
                and pd.to_numeric(wdf["PERM_TRANS"], errors="coerce").notna().any()
            ):
                wdf["PERM"] = pd.to_numeric(wdf["PERM_TRANS"], errors="coerce")
            elif (
                "PERM" not in wdf.columns or not wdf["PERM"].notna().any()
            ) and "PHIT" in wdf.columns:
                wdf["PERM"] = (10.0 ** (14.0 * wdf["PHIT"] - 1.5)).clip(0.01, 10000.0)
            sw_pref_order = (
                ("SWE", "SWE_WS", "SWE_ARCHIE", "SWT", "SW", "SW_WS", "SW_ARCHIE")
                if opt_pair == "phie_swe"
                else ("SWT", "SW", "SWE", "SW_WS", "SW_ARCHIE")
            )
            obs_sw_col = next(
                (
                    c
                    for c in sw_pref_order
                    if c in wdf.columns
                    and pd.to_numeric(wdf[c], errors="coerce").notna().any()
                ),
                None,
            )
            if obs_sw_col:
                wdf["SW"] = pd.to_numeric(wdf[obs_sw_col], errors="coerce")
                wdf["SWT"] = wdf["SW"]
            elif "PHIT" in wdf.columns:
                rt_col = next(
                    (
                        c
                        for c in Config.CANONICAL_CURVE_ALIASES.get(
                            "RT",
                            ("RT", "RD", "RDEP", "RDEEP", "LLD", "RILD", "RESD", "ILD"),
                        )
                        if c in wdf.columns and wdf[c].notna().any()
                    ),
                    None,
                )
                if rt_col:
                    rt_s = pd.to_numeric(wdf[rt_col], errors="coerce").clip(lower=0.1)
                    phi_s = pd.to_numeric(wdf["PHIT"], errors="coerce").clip(lower=0.01)
                    wdf["SW"] = np.sqrt(0.05 / (rt_s * (phi_s**2))).clip(0.02, 1.0)
                    wdf["SWT"] = wdf["SW"]
            elif "SHF" in wdf.columns and wdf["SHF"].notna().any():
                wdf["SW"] = pd.to_numeric(wdf["SHF"], errors="coerce")
                wdf["SWT"] = wdf["SW"]
            dfs.append(wdf)
        if not dfs:
            raise ValueError(
                "TVD is required for FWL optimization. None of the selected wells have a TVD curve or directional survey."
            )

        combined = pd.concat(dfs, ignore_index=True)
        if req.zones and "ZONES" in combined.columns:
            allowed_z = {str(z).strip() for z in req.zones if str(z).strip()}
            if allowed_z:
                sub_z = combined[
                    combined["ZONES"].fillna("Unknown").astype(str).isin(allowed_z)
                ]
                if not sub_z.empty:
                    combined = sub_z

        penalty_w = (
            float(req.mdt_weight)
            if req.mdt_weight is not None
            else float(req.mdt_penalty_weight)
        )
        res = optimize_fwl(
            df=combined,
            depth_col="TVD",
            sw_col="SWT",
            model=req.model,
            shm_params=req.shm_params,
            ift=req.ift,
            theta=req.theta,
            gw=req.gw,
            ghc=req.ghc,
            fluid_system=req.fluid_system,
            ggas=req.ggas,
            ift_gas=req.ift_gas,
            use_fluid_typing=req.use_fluid_typing,
            loss=req.loss,
            pore_volume_weighted=req.pore_volume_weighted,
            equal_well_weights=req.equal_well_weights,
            mdt_fwl=req.mdt_fwl,
            mdt_tolerance=req.mdt_tolerance,
            mdt_penalty_weight=penalty_w,
            solve_per_well=req.solve_per_well,
            solve_per_zone=req.solve_per_zone,
            pay_weighted=req.pay_weighted,
            zone_col="ZONES",
            optimize_shm_params=req.optimize_shm_params,
            unit=req.unit,
        )

        saved_wells = 0
        contacts_records = []
        if (
            "fluid_contacts" in res
            and isinstance(res["fluid_contacts"], pd.DataFrame)
            and not res["fluid_contacts"].empty
        ):
            contacts_records = dataframe_to_records(res["fluid_contacts"])

        if req.save:
            if "SW_SHM" in res["df"].columns:
                for wn, grp in res["df"].groupby("WELL_NAME"):
                    _save_curves_to_well(
                        project_id,
                        str(wn),
                        grp[["DEPTH", "SW_SHM"]].rename(columns={"SW_SHM": "SHF"}),
                    )
                    saved_wells += 1
            if (
                "fluid_contacts" in res
                and isinstance(res["fluid_contacts"], pd.DataFrame)
                and not res["fluid_contacts"].empty
            ):
                try:
                    with get_db() as session:
                        proj_obj = db_objects.Project.load(
                            session, project_id=project_id
                        )
                        for wn, grp in res["fluid_contacts"].groupby("well_name"):
                            try:
                                well_obj = proj_obj.get_well(str(wn))
                                well_obj.add_fluid_contacts(
                                    grp.to_dict(orient="records"), replace=False
                                )
                            except Exception:
                                continue
                except Exception:
                    pass

        zone_metrics_df = res.get("zone_metrics")
        zone_metrics_records = (
            dataframe_to_records(zone_metrics_df.round(4))
            if isinstance(zone_metrics_df, pd.DataFrame) and not zone_metrics_df.empty
            else []
        )

        return {
            "project_id": project_id,
            "fwl": round(float(res["fwl"]), 2),
            "fwl_by_zone": res.get("fwl_by_zone", {}),
            "owc": round(float(res["owc"]), 2),
            "ttz": round(float(res["ttz"]), 2),
            "capillary_entry_height": round(float(res["capillary_entry_height"]), 2),
            "transition_zone_thickness": round(
                float(res["transition_zone_thickness"]), 2
            ),
            "rmse": round(float(res["rmse"]), 4),
            "mae": round(float(res["mae"]), 4),
            "r2": round(float(res["r2"]), 4),
            "bvw_rmse": round(float(res["bvw_rmse"]), 4),
            "mdt_fwl": res["mdt_fwl"],
            "fwl_reconciliation_diff": res["fwl_reconciliation_diff"],
            "shm_params": res["shm_params"],
            "well_metrics": dataframe_to_records(res["well_metrics"].round(4)),
            "zone_metrics": zone_metrics_records,
            "grid_profile": dataframe_to_records(res["grid_profile"].round(4)),
            "fluid_contacts": contacts_records,
            "saved": req.save,
            "saved_wells": saved_wells,
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"FWL optimization failed: {e}"
        ) from e


class WorkspaceExtractContactsRequest(BaseModel):
    well_names: Optional[List[str]] = Field(
        None, description="Subset of wells to extract contacts for"
    )
    zones: Optional[List[str]] = Field(None, description="Subset of zones")
    save: bool = Field(
        True,
        description="Save extracted contacts into each well's ancillary data table",
    )
    replace: bool = Field(
        False, description="Replace existing contacts for target wells"
    )
    clean_slate: bool = Field(
        True,
        description="Clean slate: delete existing contacts for the zones under purview before inserting new ones",
    )
    sw_pay_cutoff: float = Field(0.65, description="Max Sw for hydrocarbon pay")
    sw_water_cutoff: float = Field(0.90, description="Min Sw for 100% water leg")
    phit_cutoff: float = Field(0.05, description="Min porosity for reservoir rock")
    vsh_cutoff: float = Field(0.50, description="Max Vshale for reservoir rock")
    min_sand_thickness: float = Field(
        1.0,
        description="Min cumulative sand thickness (m) to consider a zone reservoir-bearing",
    )
    require_pay: bool = Field(
        True,
        description="Only extract contacts for zones containing confirmed hydrocarbon pay",
    )
    fluid_system: Optional[str] = Field(
        "auto", description="Fluid system: 'auto', 'gas_water', or 'oil_water'"
    )
    fwl: Optional[float] = Field(None, description="Global Free Water Level TVDSS")
    fwl_by_zone: Optional[Dict[str, float]] = Field(
        None, description="Per-zone Free Water Level mapping"
    )


@router.post(
    "/contacts/extract_and_save",
    summary="Extract and save fluid limits & contacts (GUT, GDT, GOC, GWC, OUT, ODT, OWC, WUT, FWL) per well and zone",
)
def workspace_extract_and_save_contacts(
    project_id: int, req: WorkspaceExtractContactsRequest
) -> Dict[str, Any]:
    """Extract petrophysical fluid limits and contacts across project wells with full data lineage."""
    try:
        proj_summary = get_project_summary(project_id)
        all_well_names = [w["name"] for w in proj_summary.get("wells", [])]
        target_wells = req.well_names if req.well_names else all_well_names
        dfs = _load_multi_well_dfs(project_id, well_names=target_wells)
        if not dfs:
            raise ValueError("No well log data available for contact extraction.")
        comb = pd.concat(dfs, ignore_index=True)
        if req.zones and "ZONES" in comb.columns:
            comb = comb[comb["ZONES"].isin(req.zones)]

        fwl_dict: Dict[str, float] = {}
        if req.fwl_by_zone:
            fwl_dict.update(
                {str(k): float(v) for k, v in req.fwl_by_zone.items() if v is not None}
            )
        if req.fwl is not None:
            fwl_dict["default"] = float(req.fwl)

        contacts_df = extract_fluid_contacts_and_limits(
            df=comb,
            sw_pay_cutoff=req.sw_pay_cutoff,
            sw_water_cutoff=req.sw_water_cutoff,
            phit_cutoff=req.phit_cutoff,
            vsh_cutoff=req.vsh_cutoff,
            min_sand_thickness=req.min_sand_thickness,
            require_pay=req.require_pay,
            fluid_system=req.fluid_system or "auto",
            fwl_dict=fwl_dict or None,
        )

        saved_count = 0
        if req.save:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                zones_purview = (
                    [str(z).strip() for z in req.zones if str(z).strip()]
                    if req.zones
                    else None
                )

                # Clean slate for target wells in the zones under purview
                if req.clean_slate or req.replace:
                    for wn in target_wells:
                        try:
                            w = proj.get_well(str(wn))
                            if req.replace or not zones_purview:
                                w.delete_fluid_contacts()
                            else:
                                w.delete_fluid_contacts(zones=zones_purview)
                        except Exception:
                            continue

                if not contacts_df.empty:
                    for wn, grp in contacts_df.groupby("well_name"):
                        try:
                            w = proj.get_well(str(wn))
                            w.add_fluid_contacts(
                                grp.to_dict(orient="records"),
                                replace=False,
                            )
                            saved_count += len(grp)
                        except Exception:
                            continue

        records = dataframe_to_records(contacts_df)
        return {
            "project_id": project_id,
            "contacts_count": len(records),
            "saved_count": saved_count,
            "contacts": records,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to extract fluid contacts: {exc}"
        ) from exc


@router.get(
    "/contacts/summary",
    summary="Get multi-well & zonal fluid contacts and limits summary for project",
)
def workspace_contacts_summary(
    project_id: int, well_name: Optional[str] = None
) -> Dict[str, Any]:
    """Retrieve all fluid contacts across project wells structured with lineage."""
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            target_wells = [well_name] if well_name else proj.get_well_names()
            all_rows = []
            for wn in target_wells:
                try:
                    w = proj.get_well(wn)
                    df = w.get_fluid_contacts()
                    for r in df.to_dict(orient="records"):
                        r["well_name"] = wn
                        all_rows.append(r)
                except Exception:
                    continue
        return {
            "project_id": project_id,
            "contacts_count": len(all_rows),
            "contacts": all_rows,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to get fluid contacts summary: {exc}"
        ) from exc


class WorkspaceMlInferenceRequest(WorkspaceFilterBase):
    model_config_key: str = Field(
        "clastic",
        alias="model_config",
        description="Pre-trained model suite key from the loaded `.joblib` bundle (e.g. 'clastic', 'carbonate')",
    )
    alpha: float = Field(
        0.20,
        description="Conformal significance level (0.20 -> P10 to P90 interval)",
    )


@router.get(
    "/ml_models",
    summary="Get available Pre-Trained PIML & Conformal Prediction model suites and file status",
)
def workspace_ml_models_status(project_id: int) -> Dict[str, Any]:
    """Return available pre-trained `.joblib` model suites or fallback notification if the file is missing."""
    from quick_pp.machine_learning.predict_pipeline import get_pretrained_models_status

    return get_pretrained_models_status()


class WorkspaceMlTrainRequest(BaseModel):
    well_names: Optional[List[str]] = Field(
        None,
        description="Selected well names to include in training (None = all project wells)",
    )
    zones: Optional[List[str]] = Field(
        None, description="Optional list of ZONES to include"
    )
    architecture: str = Field(
        "clastic",
        description="Restricted target preset architecture: 'clastic' or 'carbonate'",
    )
    suite_key: str = Field(
        "clastic",
        description="Model suite identifier in the global `.joblib` bundle (e.g., 'clastic', 'carbonate', 'volve_v2')",
    )
    suite_label: Optional[str] = Field(
        None, description="Human-readable display name for the model suite"
    )
    exclude_coal: bool = Field(
        True, description="Exclude intervals flagged as coal (COAL_FLAG=1 or VCOAL>0.5)"
    )
    exclude_tight: bool = Field(
        False, description="Exclude intervals flagged as tight rock (TIGHT_FLAG=1)"
    )
    exclude_bad_hole: bool = Field(
        True, description="Exclude intervals flagged as bad hole (BAD_HOLE=1)"
    )
    rock_flags: Optional[List[int]] = Field(
        None, description="Optional list of discrete ROCK_FLAG values to keep"
    )
    test_size: float = Field(
        0.20, ge=0.10, le=0.45, description="Validation holdout fraction"
    )
    alpha: float = Field(
        0.20,
        ge=0.05,
        le=0.45,
        description="Conformal significance level (0.20 -> P10 to P90)",
    )
    n_estimators: int = Field(
        50, ge=10, le=300, description="Number of Random Forest trees"
    )
    max_depth: int = Field(10, ge=3, le=30, description="Max tree depth")
    save: bool = Field(
        False,
        description="Save the trained model suite to the global `.joblib` bundle for use across all projects",
    )


@router.post(
    "/ml_models/train",
    summary="Train and evaluate a multi-well Conformal PIML model and optionally save to global bundle",
)
def workspace_ml_train(project_id: int, req: WorkspaceMlTrainRequest) -> Dict[str, Any]:
    """Train a multi-well Conformal PIML model with well/zone/flag filtering and return evaluation metrics."""
    try:
        from quick_pp.machine_learning.predict_pipeline import (
            get_pretrained_models_status,
        )
        from quick_pp.machine_learning.train_pipeline import (
            train_multi_well_conformal_model,
        )

        proj_summary = get_project_summary(project_id)
        proj_name = str(proj_summary.get("name") or f"Project_{project_id}")
        well_names = [w["name"] for w in proj_summary.get("wells", [])]
        if req.well_names:
            allowed = {str(w).strip() for w in req.well_names if str(w).strip()}
            if allowed:
                well_names = [w for w in well_names if w in allowed]
        if not well_names:
            raise ValueError("No wells selected or available in project.")

        dfs = _load_multi_well_dfs(project_id, well_names=well_names)

        if not dfs:
            raise ValueError("No log data found for the selected wells.")

        combined_df = pd.concat(dfs, ignore_index=True)
        res = train_multi_well_conformal_model(
            df=combined_df,
            architecture=req.architecture,
            suite_key=req.suite_key,
            suite_label=req.suite_label,
            zones=req.zones,
            exclude_coal=req.exclude_coal,
            exclude_tight=req.exclude_tight,
            exclude_bad_hole=req.exclude_bad_hole,
            rock_flags=req.rock_flags,
            test_size=req.test_size,
            alpha=req.alpha,
            n_estimators=req.n_estimators,
            max_depth=req.max_depth,
            save_model=req.save,
            source_project=proj_name,
        )
        res["models_status"] = get_pretrained_models_status()
        return res
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Multi-well ML training failed: {e}"
        ) from e


class WorkspaceMlSaveRequest(BaseModel):
    suite_key: str = Field(
        "clastic",
        description="Model suite identifier in the global `.joblib` bundle (e.g., 'clastic', 'carbonate', 'volve_v2')",
    )
    suite_label: Optional[str] = Field(
        None, description="Human-readable display name for the model suite"
    )


@router.post(
    "/ml_models/save",
    summary="Save the already-evaluated multi-well Conformal PIML model directly to the global `.joblib` bundle",
)
def workspace_ml_save_model(
    project_id: int, req: WorkspaceMlSaveRequest
) -> Dict[str, Any]:
    """Save the cached trained model suite directly to disk without re-running training."""
    try:
        from quick_pp.machine_learning.predict_pipeline import (
            get_pretrained_models_status,
        )
        from quick_pp.machine_learning.train_pipeline import save_cached_trained_model

        proj_summary = get_project_summary(project_id)
        proj_name = str(proj_summary.get("name") or f"Project_{project_id}")
        res = save_cached_trained_model(
            suite_key=req.suite_key,
            suite_label=req.suite_label,
            source_project=proj_name,
        )
        res["models_status"] = get_pretrained_models_status()
        return res
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save trained model: {e}"
        ) from e


@router.delete(
    "/ml_models/{suite_key}",
    summary="Delete a saved model suite from the global `.joblib` bundle",
)
def workspace_ml_delete_model(project_id: int, suite_key: str) -> Dict[str, Any]:
    """Remove a saved model suite from the global `.joblib` bundle and return updated status."""
    from quick_pp.machine_learning.predict_pipeline import (
        delete_pretrained_model_suite,
        get_pretrained_models_status,
    )
    from quick_pp.machine_learning.train_pipeline import is_training_disabled

    if is_training_disabled():
        raise HTTPException(
            status_code=403,
            detail="Modifying pre-trained models is disabled in read-only demo mode.",
        )
    deleted = delete_pretrained_model_suite(suite_key)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Model suite '{suite_key}' not found in pre-trained bundle.",
        )
    return {
        "deleted": True,
        "suite_key": suite_key,
        "models_status": get_pretrained_models_status(),
    }


@router.post(
    "/wells/{well_name}/ml_inference",
    summary="Run Pre-Trained PIML & Conformal Prediction inference (Read-Only Training)",
)
def workspace_ml_inference(
    project_id: int, well_name: str, req: WorkspaceMlInferenceRequest
) -> Dict[str, Any]:
    """Trigger pre-trained PIML & Conformal Prediction inference with P10â€“P90 uncertainty bands."""
    try:
        from quick_pp.machine_learning.predict_pipeline import (
            get_pretrained_models_status,
            predict_well_dataframe,
        )

        status_info = get_pretrained_models_status()
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        pred_df = predict_well_dataframe(
            df,
            model_config=req.model_config_key,
            alpha=float(req.alpha),
        )
        pretrained_used = bool(
            pred_df.attrs.get("pretrained_used", status_info["pretrained_available"])
        )
        model_path_used = pred_df.attrs.get("model_path", status_info["model_path"])
        expected_path = pred_df.attrs.get("expected_path", status_info["expected_path"])

        out_cols = [
            c
            for c in [
                "DEPTH",
                "PHIT",
                "PHIT_P10",
                "PHIT_P90",
                "PHIE",
                "PHIE_P10",
                "PHIE_P90",
                "SW",
                "SW_P10",
                "SW_P90",
                "SWT",
                "SWT_P10",
                "SWT_P90",
                "PERM",
                "PERM_P10",
                "PERM_P90",
                "LOG_PERM",
                "LOG_PERM_P10",
                "LOG_PERM_P90",
                "BVW",
                "BVHC",
                "BVHC_P10",
                "BVHC_P90",
                "VCLAY",
                "VSAND",
                "VSILT",
                "VCALC",
                "VDOLO",
                "OIL_FLAG",
                "GAS_FLAG",
            ]
            if c in pred_df.columns
        ]
        out_df = pred_df[out_cols].copy()

        saved_rows = 0
        if req.save:
            saved_rows = _save_curves_to_well(project_id, well_name, out_df)
        else:
            _update_in_memory_well_cache(project_id, well_name, out_df)

        phit_mean_width = 0.0
        if "PHIT_P10" in out_df.columns and "PHIT_P90" in out_df.columns:
            w = (
                pd.to_numeric(out_df["PHIT_P90"], errors="coerce")
                - pd.to_numeric(out_df["PHIT_P10"], errors="coerce")
            ).dropna()
            if not w.empty:
                phit_mean_width = round(float(w.mean()), 4)

        sw_mean_width = 0.0
        if "SW_P10" in out_df.columns and "SW_P90" in out_df.columns:
            w = (
                pd.to_numeric(out_df["SW_P90"], errors="coerce")
                - pd.to_numeric(out_df["SW_P10"], errors="coerce")
            ).dropna()
            if not w.empty:
                sw_mean_width = round(float(w.mean()), 4)

        perm_factor = 1.0
        if "PERM_P10" in out_df.columns and "PERM_P90" in out_df.columns:
            p10_s = pd.to_numeric(out_df["PERM_P10"], errors="coerce").clip(lower=1e-3)
            p90_s = pd.to_numeric(out_df["PERM_P90"], errors="coerce").clip(lower=1e-3)
            ratio = (p90_s / p10_s).replace([np.inf, -np.inf], np.nan).dropna()
            if not ratio.empty:
                perm_factor = round(float(np.median(ratio)), 2)

        stats = {
            col: _curve_summary_stats(out_df[col]) for col in out_cols if col != "DEPTH"
        }
        model_source = (
            f"Pre-Trained PIML ({req.model_config_key.title()})"
            if pretrained_used
            else f"On-the-Fly Synthetic Conformal Fallback ({req.model_config_key.title()})"
        )
        notice = (
            f"Inference executed using pre-trained bundle '{model_path_used}'."
            if pretrained_used
            else (
                f"Pre-trained model file not found at '{expected_path}'. "
                "Used on-the-fly physics-guided synthetic conformal fallback on current well logs."
            )
        )
        return {
            "well_name": well_name,
            "model_config": req.model_config_key,
            "alpha": float(req.alpha),
            "confidence_level_pct": round((1.0 - float(req.alpha)) * 100.0, 1),
            "model_source": model_source,
            "pretrained_used": pretrained_used,
            "fallback_used": not pretrained_used,
            "model_path": model_path_used,
            "expected_path": expected_path,
            "notice": notice,
            "interval_width_summary": {
                "phit_mean_width_vv": phit_mean_width,
                "sw_mean_width_vv": sw_mean_width,
                "perm_median_p90_p10_factor": perm_factor,
            },
            "read_only_training": True,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats,
            **dataframe_to_columnar(out_df),
        }
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Pre-trained ML inference failed: {e}"
        ) from e


class WorkspaceWellConfigRequest(BaseModel):
    focus_min_depth: Optional[float] = Field(
        None, description="Persistent working top depth for this well"
    )
    focus_max_depth: Optional[float] = Field(
        None, description="Persistent working bottom depth for this well"
    )
    clear_focus_depth: bool = Field(
        False, description="Clear persistent working depth range back to full well"
    )
    header: Optional[Dict[str, Any]] = Field(
        None, description="Well header metadata updates"
    )
    extra: Optional[Dict[str, Any]] = Field(
        None, description="Additional per-well configuration parameters"
    )


@router.post(
    "/wells/{well_name}/config",
    summary="Save per-well persistent configuration such as working top/bottom depth interval",
)
@router.patch(
    "/wells/{well_name}/config",
    include_in_schema=False,
)
def workspace_update_well_config(
    project_id: int, well_name: str, req: WorkspaceWellConfigRequest
) -> Dict[str, Any]:
    """Persist working top and bottom focus depth (and optional well config/header keys) for a specific well."""
    try:
        eph = dict(_ephemeral_well_configs.get((project_id, well_name), {}))
        if req.clear_focus_depth:
            eph["focus_min_depth"] = None
            eph["focus_max_depth"] = None
        else:
            if req.focus_min_depth is not None or req.focus_max_depth is not None:
                eph["focus_min_depth"] = req.focus_min_depth
                eph["focus_max_depth"] = req.focus_max_depth
        if req.extra:
            eph.update(req.extra)

        clean_header_updates: Dict[str, Any] = {}
        if req.header and isinstance(req.header, dict):
            for hk, hv in req.header.items():
                if hk in ("raw_well_header", "raw_parameters"):
                    continue
                if (
                    hk in ("mud_filtrate_salinity", "mud_filtrate_density")
                    and hv is not None
                ):
                    try:
                        hv = float(hv)
                    except (TypeError, ValueError) as e:
                        raise HTTPException(
                            status_code=422,
                            detail=f"{hk} must be a positive number with valid units.",
                        ) from e
                    invalid = not np.isfinite(hv) or (
                        hv < 0 if hk == "mud_filtrate_salinity" else hv <= 0
                    )
                    if invalid:
                        requirement = (
                            "non-negative"
                            if hk == "mud_filtrate_salinity"
                            else "positive"
                        )
                        raise HTTPException(
                            status_code=422,
                            detail=f"{hk} must be a {requirement} number with valid units.",
                        )
                clean_header_updates[hk] = hv
            eph.update(clean_header_updates)
            curr_eph_hdr = dict(
                _ephemeral_well_headers.get((project_id, well_name), {})
            )
            curr_eph_hdr.update(clean_header_updates)
            _ephemeral_well_headers[(project_id, well_name)] = curr_eph_hdr

        _ephemeral_well_configs[(project_id, well_name)] = eph

        saved_cfg = dict(eph)
        saved_hdr = dict(_ephemeral_well_headers.get((project_id, well_name), {}))
        if not is_demo_mode():
            with get_db() as session:
                db_name = resolve_db_well_name(project_id, well_name)
                well_orm = session.scalar(
                    select(db_models.Well).filter_by(
                        project_id=project_id, name=db_name
                    )
                )
                if well_orm:
                    current_cfg = (
                        dict(well_orm.config_data)
                        if isinstance(well_orm.config_data, dict)
                        else {}
                    )
                    current_cfg.update(eph)
                    if req.clear_focus_depth:
                        current_cfg.pop("focus_min_depth", None)
                        current_cfg.pop("focus_max_depth", None)
                    well_orm.config_data = _sanitize_for_json(current_cfg)
                    flag_modified(well_orm, "config_data")

                    if clean_header_updates:
                        current_hdr = (
                            dict(well_orm.header_data)
                            if isinstance(well_orm.header_data, dict)
                            else {}
                        )
                        current_hdr.update(clean_header_updates)
                        ovr = (
                            dict(current_hdr.get("header_overrides"))
                            if isinstance(current_hdr.get("header_overrides"), dict)
                            else {}
                        )
                        ovr.update(clean_header_updates)
                        current_hdr["header_overrides"] = ovr
                        if isinstance(current_hdr.get("well_metadata"), dict):
                            wm = dict(current_hdr["well_metadata"])
                            wm.update(clean_header_updates)
                            current_hdr["well_metadata"] = wm
                        if clean_header_updates.get("uwi"):
                            well_orm.uwi = str(clean_header_updates["uwi"]).strip()
                        well_orm.header_data = _sanitize_for_json(current_hdr)
                        flag_modified(well_orm, "header_data")
                        saved_hdr = dict(
                            extract_las_metadata(
                                well_orm.header_data, fallback_well_name=well_name
                            )
                        )
                        saved_hdr.update(ovr)

                    session.add(well_orm)
                    session.flush()
                    saved_cfg = current_cfg

        if clean_header_updates:
            invalidate_well_cache(project_id=project_id, well_name=well_name)

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "well_name": well_name,
                "config": saved_cfg,
                "header": saved_hdr,
                "saved": True,
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to update well configuration: {e}"
        ) from e


MODULE_PARAMS_CONFIG_KEY = "module_params"


class WorkspaceModuleParamsEntry(BaseModel):
    module: str = Field(
        ..., description="Single-well workflow module key (e.g. 'litho-poro')"
    )
    key: str = Field(
        ...,
        description="Selection key: 'zone:<Z1+Z2>', 'depth:<min>-<max>' or 'well'",
    )
    selection: Dict[str, Any] = Field(
        default_factory=dict,
        description="Active selection at compute time (zones, min_depth, max_depth)",
    )
    label: Optional[str] = Field(None, description="Human-readable selection label")
    params: Dict[str, Any] = Field(
        default_factory=dict, description="Full module parameter snapshot"
    )


class WorkspaceModuleParamsRequest(BaseModel):
    entries: List[WorkspaceModuleParamsEntry] = Field(default_factory=list)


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


@router.post(
    "/wells/{well_name}/module_params",
    summary="Persist single-well module parameters keyed by the active zone / depth selection",
)
def workspace_save_module_params(
    project_id: int, well_name: str, req: WorkspaceModuleParamsRequest
) -> Dict[str, Any]:
    """Store parameter snapshots per module and per selection (zones or depth interval) in well config."""
    try:
        if not req.entries:
            return {"well_name": well_name, "module_params": {}, "saved": False}

        well_keys = {well_name, resolve_db_well_name(project_id, well_name)}
        merged: Dict[str, Any] = {}
        persisted = False
        if not is_demo_mode():
            with get_db() as session:
                db_name = resolve_db_well_name(project_id, well_name)
                well_orm = session.scalar(
                    select(db_models.Well).filter_by(
                        project_id=project_id, name=db_name
                    )
                )
                if well_orm:
                    current_cfg = (
                        dict(well_orm.config_data)
                        if isinstance(well_orm.config_data, dict)
                        else {}
                    )
                    merged = _merge_module_params(
                        current_cfg.get(MODULE_PARAMS_CONFIG_KEY), req.entries
                    )
                    current_cfg[MODULE_PARAMS_CONFIG_KEY] = merged
                    well_orm.config_data = _sanitize_for_json(current_cfg)
                    flag_modified(well_orm, "config_data")
                    session.add(well_orm)
                    persisted = True
            # Drop any stale ephemeral copy so DB remains the source of truth on reload
            for w_key in well_keys:
                eph = _ephemeral_well_configs.get((project_id, w_key))
                if eph and MODULE_PARAMS_CONFIG_KEY in eph:
                    eph = dict(eph)
                    eph.pop(MODULE_PARAMS_CONFIG_KEY, None)
                    _ephemeral_well_configs[(project_id, w_key)] = eph

        if not persisted:
            # Demo mode or ephemeral (uploaded) well: keep in session memory only
            base: Any = None
            for w_key in well_keys:
                eph = _ephemeral_well_configs.get((project_id, w_key)) or {}
                if isinstance(eph.get(MODULE_PARAMS_CONFIG_KEY), dict):
                    base = eph[MODULE_PARAMS_CONFIG_KEY]
                    break
            merged = _merge_module_params(base, req.entries)
            for w_key in well_keys:
                eph = dict(_ephemeral_well_configs.get((project_id, w_key), {}))
                eph[MODULE_PARAMS_CONFIG_KEY] = merged
                _ephemeral_well_configs[(project_id, w_key)] = eph

        return _sanitize_for_json(
            {
                "well_name": well_name,
                "module_params": merged,
                "saved": True,
                "persisted": persisted,
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save module parameters: {e}"
        ) from e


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


@router.get(
    "/module_params",
    summary="Get project-level (multi-well) module parameters keyed by zone selection",
)
def workspace_get_project_module_params(project_id: int) -> Dict[str, Any]:
    """Return saved multi-well module parameters stored in the project config."""
    mp, from_db = _load_project_module_params(project_id)
    return _sanitize_for_json(
        {
            "project_id": project_id,
            "module_params": mp,
            "persisted": from_db,
        }
    )


@router.post(
    "/module_params",
    summary="Persist project-level (multi-well) module parameters keyed by zone selection",
)
def workspace_save_project_module_params(
    project_id: int, req: WorkspaceModuleParamsRequest
) -> Dict[str, Any]:
    """Merge multi-well module parameter snapshots into `projects.config_data.module_params`."""
    try:
        if not req.entries:
            mp, _ = _load_project_module_params(project_id)
            return {"project_id": project_id, "module_params": mp, "saved": False}

        merged: Dict[str, Any] = {}
        persisted = False
        if not is_demo_mode():
            try:
                with get_db() as session:
                    proj = session.get(db_models.Project, project_id)
                    if proj is not None:
                        cfg = (
                            dict(proj.config_data)
                            if isinstance(proj.config_data, dict)
                            else {}
                        )
                        merged = _merge_module_params(
                            cfg.get(MODULE_PARAMS_CONFIG_KEY), req.entries
                        )
                        cfg[MODULE_PARAMS_CONFIG_KEY] = merged
                        proj.config_data = _sanitize_for_json(cfg)
                        flag_modified(proj, "config_data")
                        session.add(proj)
                        persisted = True
            except Exception:
                persisted = False

        if not persisted:
            merged = _merge_module_params(
                _ephemeral_project_module_params.get(project_id), req.entries
            )
            _ephemeral_project_module_params[project_id] = merged
        else:
            _ephemeral_project_module_params.pop(project_id, None)

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "module_params": merged,
                "saved": True,
                "persisted": persisted,
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save project module parameters: {e}"
        ) from e


@router.delete(
    "/wells/{well_name}/module_params",
    summary="Delete or reset single-well module parameters",
)
def workspace_delete_well_module_params(
    project_id: int,
    well_name: str,
    module: Optional[str] = None,
    key: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete saved single-well module parameters for a given module and/or selection key."""
    try:
        well_keys = {well_name, resolve_db_well_name(project_id, well_name)}
        merged: Dict[str, Any] = {}
        persisted = False
        if not is_demo_mode():
            with get_db() as session:
                db_name = resolve_db_well_name(project_id, well_name)
                well_orm = session.scalar(
                    select(db_models.Well).filter_by(
                        project_id=project_id, name=db_name
                    )
                )
                if well_orm:
                    current_cfg = (
                        dict(well_orm.config_data)
                        if isinstance(well_orm.config_data, dict)
                        else {}
                    )
                    merged = dict(current_cfg.get(MODULE_PARAMS_CONFIG_KEY) or {})
                    if module:
                        if key and module in merged:
                            mod_map = dict(merged[module])
                            mod_map.pop(key, None)
                            if mod_map:
                                merged[module] = mod_map
                            else:
                                merged.pop(module, None)
                        else:
                            merged.pop(module, None)
                    else:
                        merged = {}

                    current_cfg[MODULE_PARAMS_CONFIG_KEY] = merged
                    well_orm.config_data = _sanitize_for_json(current_cfg)
                    flag_modified(well_orm, "config_data")
                    session.add(well_orm)
                    persisted = True

            for w_key in well_keys:
                eph = _ephemeral_well_configs.get((project_id, w_key))
                if eph and MODULE_PARAMS_CONFIG_KEY in eph:
                    eph = dict(eph)
                    eph[MODULE_PARAMS_CONFIG_KEY] = merged
                    _ephemeral_well_configs[(project_id, w_key)] = eph

        if not persisted:
            base: Any = None
            for w_key in well_keys:
                eph = _ephemeral_well_configs.get((project_id, w_key)) or {}
                if isinstance(eph.get(MODULE_PARAMS_CONFIG_KEY), dict):
                    base = eph[MODULE_PARAMS_CONFIG_KEY]
                    break
            merged = dict(base or {})
            if module:
                if key and module in merged:
                    mod_map = dict(merged[module])
                    mod_map.pop(key, None)
                    if mod_map:
                        merged[module] = mod_map
                    else:
                        merged.pop(module, None)
                else:
                    merged.pop(module, None)
            else:
                merged = {}
            for w_key in well_keys:
                eph = dict(_ephemeral_well_configs.get((project_id, w_key), {}))
                eph[MODULE_PARAMS_CONFIG_KEY] = merged
                _ephemeral_well_configs[(project_id, w_key)] = eph

        return _sanitize_for_json(
            {
                "well_name": well_name,
                "module_params": merged,
                "deleted": True,
                "persisted": persisted,
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete module parameters: {e}"
        ) from e


@router.delete(
    "/module_params",
    summary="Delete or reset project-level module parameters",
)
def workspace_delete_project_module_params(
    project_id: int,
    module: Optional[str] = None,
    key: Optional[str] = None,
) -> Dict[str, Any]:
    """Delete saved multi-well module parameters for a given module and/or zone key."""
    try:
        merged: Dict[str, Any] = {}
        persisted = False
        if not is_demo_mode():
            try:
                with get_db() as session:
                    proj = session.get(db_models.Project, project_id)
                    if proj is not None:
                        cfg = (
                            dict(proj.config_data)
                            if isinstance(proj.config_data, dict)
                            else {}
                        )
                        merged = dict(cfg.get(MODULE_PARAMS_CONFIG_KEY) or {})
                        if module:
                            if key and module in merged:
                                mod_map = dict(merged[module])
                                mod_map.pop(key, None)
                                if mod_map:
                                    merged[module] = mod_map
                                else:
                                    merged.pop(module, None)
                            else:
                                merged.pop(module, None)
                        else:
                            merged = {}
                        cfg[MODULE_PARAMS_CONFIG_KEY] = merged
                        proj.config_data = _sanitize_for_json(cfg)
                        flag_modified(proj, "config_data")
                        session.add(proj)
                        persisted = True
            except Exception:
                persisted = False

        if not persisted:
            merged = dict(_ephemeral_project_module_params.get(project_id) or {})
            if module:
                if key and module in merged:
                    mod_map = dict(merged[module])
                    mod_map.pop(key, None)
                    if mod_map:
                        merged[module] = mod_map
                    else:
                        merged.pop(module, None)
                else:
                    merged.pop(module, None)
            else:
                merged = {}
            _ephemeral_project_module_params[project_id] = merged
        else:
            _ephemeral_project_module_params.pop(project_id, None)

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "module_params": merged,
                "deleted": True,
                "persisted": persisted,
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to delete project module parameters: {e}"
        ) from e


@router.post(
    "/demo/reset",
    summary="Reset ephemeral demo session edits back to pre-seeded Volve/Costa state",
)
def workspace_demo_reset(project_id: int) -> Dict[str, Any]:
    """Clear in-memory ephemeral session curves and uploaded LAS wells for the project."""
    _ephemeral_wells.pop(project_id, None)
    reset_demo_project_state(project_id)
    for k in [k for k in _ephemeral_well_configs if k[0] == project_id]:
        _ephemeral_well_configs.pop(k, None)
    _ephemeral_project_module_params.pop(project_id, None)
    cleared = invalidate_well_cache(project_id=project_id)
    return {
        "project_id": project_id,
        "status": "reset",
        "entries_cleared": cleared,
        "message": "Ephemeral session reset to pre-seeded Volve & Costa state.",
    }


class WorkspaceCurveEditRequest(WorkspaceFilterBase):
    action: str = Field(
        "transform",
        description="Action: 'transform', 'duplicate', 'rename', 'delete', 'splice', or 'save_values'",
    )
    curve: str = Field(..., description="Source curve mnemonic")
    target_curve: Optional[str] = Field(
        None,
        description="Target curve mnemonic (defaults to source curve for in-place transform)",
    )
    source_curves: Optional[List[str]] = Field(
        None,
        description="Ordered list of curve mnemonics to splice when action='splice'",
    )
    overlap_mode: Optional[str] = Field(
        "blend",
        description="Overlap resolution mode for 'splice': 'blend', 'splice_depth', 'keep_first', 'keep_last', or 'mean'",
    )
    splice_depth: Optional[float] = Field(
        None,
        description="Explicit splice tie-in depth (m) when overlap_mode='splice_depth'",
    )
    auto_level_overlap: bool = Field(
        False,
        description="Automatically shift secondary run to match primary run mean in overlap interval",
    )
    interpolate_gaps: bool = Field(
        False,
        description="Linearly interpolate small gaps between spliced runs",
    )
    max_gap_m: float = Field(
        2.0,
        description="Maximum gap width (m) to linearly interpolate when interpolate_gaps=True",
    )
    operation: Optional[str] = Field(
        None,
        description="Transform operation: 'shift', 'scale', 'linear', 'clip', 'null_outside', 'depth_shift', 'smooth'",
    )
    value: float = Field(
        0.0, description="Shift offset, scale factor, or depth shift (m)"
    )
    scale: float = Field(
        1.0, description="Multiplier for 'linear' (Y = scale * X + offset)"
    )
    offset: float = Field(
        0.0, description="Offset for 'linear' (Y = scale * X + offset)"
    )
    min_val: Optional[float] = Field(
        None, description="Minimum bound for 'clip' or 'null_outside'"
    )
    max_val: Optional[float] = Field(
        None, description="Maximum bound for 'clip' or 'null_outside'"
    )
    window: int = Field(
        5, description="Window size (samples) for 'smooth' median/moving average"
    )
    depths: Optional[List[float]] = Field(
        None, description="Optional explicit depth array when action='save_values'"
    )
    values: Optional[List[Optional[float]]] = Field(
        None,
        description="Optional explicit curve values array when action='save_values'",
    )
    ori_curve: Optional[str] = Field(
        None, description="Optional backup original curve mnemonic (e.g. GR_ORI)"
    )
    ori_values: Optional[List[Optional[float]]] = Field(
        None, description="Optional backup original curve values array"
    )


def _update_cached_well_column(
    project_id: int,
    well_name: str,
    action: str,
    curve: str,
    target_curve: Optional[str] = None,
) -> None:
    """Apply rename or delete directly to in-memory cached / ephemeral DataFrames."""
    import time

    src = curve.strip().upper()
    dst = target_curve.strip().upper() if target_curve else None

    for key, (_ts, cdf) in list(_merged_data_cache.items()):
        if key.startswith(f"{project_id}_{well_name}_"):
            updated = cdf.copy()
            if action == "delete" and src in updated.columns:
                updated = updated.drop(columns=[src], errors="ignore")
            elif action == "rename" and dst and src in updated.columns:
                if dst in updated.columns and dst != src:
                    updated = updated.drop(columns=[dst], errors="ignore")
                updated = updated.rename(columns={src: dst})
            _merged_data_cache[key] = (time.time(), updated)

    eph_proj = _ephemeral_wells.get(project_id, {})
    if well_name in eph_proj:
        updated_eph = eph_proj[well_name].copy()
        if action == "delete" and src in updated_eph.columns:
            updated_eph = updated_eph.drop(columns=[src], errors="ignore")
        elif action == "rename" and dst and src in updated_eph.columns:
            if dst in updated_eph.columns and dst != src:
                updated_eph = updated_eph.drop(columns=[dst], errors="ignore")
            updated_eph = updated_eph.rename(columns={src: dst})
        eph_proj[well_name] = updated_eph

    if not is_demo_mode():
        with get_db() as session:
            well_orm = session.scalar(
                select(db_models.Well).filter_by(project_id=project_id, name=well_name)
            )
            if well_orm:
                src_curve = session.scalar(
                    select(db_models.Curve).filter_by(
                        well_id=well_orm.well_id, mnemonic=src
                    )
                )
                if action == "delete" and src_curve:
                    session.delete(src_curve)
                    session.flush()
                elif action == "rename" and dst and src_curve:
                    existing_dst = session.scalar(
                        select(db_models.Curve).filter_by(
                            well_id=well_orm.well_id, mnemonic=dst
                        )
                    )
                    if existing_dst and existing_dst.curve_id != src_curve.curve_id:
                        session.delete(existing_dst)
                        session.flush()
                    src_curve.mnemonic = dst
                    session.flush()
        invalidate_well_cache(project_id=project_id, well_name=well_name)


@router.post(
    "/wells/{well_name}/curve_edit",
    summary="Edit, transform, duplicate, rename, or delete a well curve",
)
def workspace_curve_edit(
    project_id: int, well_name: str, req: WorkspaceCurveEditRequest
) -> Dict[str, Any]:
    """Perform curve arithmetic/conditioning (shift, scale, clip, depth-shift, smooth) or curve management (duplicate, rename, delete)."""
    try:
        act = req.action.strip().lower()
        src = req.curve.strip().upper()
        dst = req.target_curve.strip().upper() if req.target_curve else src

        protected = {"DEPTH", "DEPT", "WELL_NAME", "ZONES"}
        if act == "delete":
            if src in protected:
                raise ValueError(f"Cannot delete protected index column '{src}'")
            _update_cached_well_column(project_id, well_name, "delete", src)
            return {
                "well_name": well_name,
                "action": "delete",
                "deleted_curve": src,
                "saved": True,
            }

        if act == "rename":
            if src in protected or dst in protected:
                raise ValueError("Cannot rename to or from a protected index column")
            if not dst:
                raise ValueError("Target curve name is required for rename")
            _update_cached_well_column(project_id, well_name, "rename", src, dst)

            # Persist rename lineage and mapping
            eph_hdr = _ephemeral_well_headers.setdefault((project_id, well_name), {})
            lineage = list(eph_hdr.get("curve_lineage") or [])
            lineage = [
                e for e in lineage if str(e.get("stored_curve", "")).upper() != dst
            ]
            lineage.append(
                {
                    "filename": "Curve Editor",
                    "source_mnemonic": src,
                    "stored_curve": dst,
                    "raw_curve": src,
                }
            )
            eph_hdr["curve_lineage"] = lineage

            eph_cfg = _ephemeral_well_configs.setdefault((project_id, well_name), {})
            renames = dict(eph_cfg.get("renamed_curves") or {})
            renames[dst] = src
            eph_cfg["renamed_curves"] = renames

            if not is_demo_mode():
                with get_db() as session:
                    well_orm = session.scalar(
                        select(db_models.Well).filter_by(
                            project_id=project_id, name=well_name
                        )
                    )
                    if well_orm:
                        hdr_data = dict(well_orm.header_data or {})
                        db_lineage = list(hdr_data.get("curve_lineage") or [])
                        db_lineage = [
                            e
                            for e in db_lineage
                            if str(e.get("stored_curve", "")).upper() != dst
                        ]
                        db_lineage.append(
                            {
                                "filename": "Curve Editor",
                                "source_mnemonic": src,
                                "stored_curve": dst,
                                "raw_curve": src,
                            }
                        )
                        hdr_data["curve_lineage"] = db_lineage
                        db_renames = dict(hdr_data.get("renamed_curves") or {})
                        db_renames[dst] = src
                        hdr_data["renamed_curves"] = db_renames
                        well_orm.header_data = hdr_data
                        session.flush()

            full_df = _get_merged_dataframe_sync(project_id, well_name)
            stats = (
                {
                    dst: _curve_summary_stats(
                        full_df[dst],
                        full_df["DEPTH"] if "DEPTH" in full_df.columns else None,
                    )
                }
                if dst in full_df.columns
                else {}
            )
            return {
                "well_name": well_name,
                "action": "rename",
                "curve": src,
                "target_curve": dst,
                "saved": True,
                "stats": stats,
            }

        if act == "save_values" and req.depths is not None and req.values is not None:
            if dst in protected:
                raise ValueError(f"Cannot overwrite protected column '{dst}'")
            cols_dict: Dict[str, Any] = {
                "DEPTH": pd.to_numeric(pd.Series(req.depths), errors="coerce"),
                dst: pd.to_numeric(pd.Series(req.values), errors="coerce"),
            }
            ori_name = (
                req.ori_curve.strip().upper()
                if req.ori_curve and req.ori_curve.strip()
                else None
            )
            if (
                ori_name
                and ori_name not in protected
                and ori_name != dst
                and req.ori_values is not None
                and len(req.ori_values) == len(req.depths)
            ):
                cols_dict[ori_name] = pd.to_numeric(
                    pd.Series(req.ori_values), errors="coerce"
                )
            out_df = pd.DataFrame(cols_dict).dropna(subset=["DEPTH"])
            saved_rows = 0
            if req.save:
                saved_rows = _save_curves_to_well(project_id, well_name, out_df)
            else:
                _update_in_memory_well_cache(project_id, well_name, out_df)
            stats_out = {dst: _curve_summary_stats(out_df[dst], out_df["DEPTH"])}
            if ori_name and ori_name in out_df.columns:
                stats_out[ori_name] = _curve_summary_stats(
                    out_df[ori_name], out_df["DEPTH"]
                )
            return {
                "well_name": well_name,
                "action": "save_values",
                "target_curve": dst,
                "ori_curve": ori_name
                if (ori_name and ori_name in out_df.columns)
                else None,
                "saved": req.save,
                "saved_rows": saved_rows,
                "stats": stats_out,
                **dataframe_to_columnar(out_df),
            }

        full_df = _get_merged_dataframe_sync(project_id, well_name)
        if full_df.empty:
            raise ValueError(f"No data found in well '{well_name}'")

        if act == "splice":
            src_list = [
                c.strip().upper()
                for c in (req.source_curves or [src])
                if c and c.strip()
            ]
            valid_srcs = [c for c in src_list if c in full_df.columns]
            if len(valid_srcs) < 2:
                raise ValueError(
                    "At least two valid curves are required to splice runs."
                )
            if not dst or dst in protected:
                raise ValueError("Valid target curve mnemonic is required for splice.")

            depth_arr = pd.to_numeric(full_df["DEPTH"], errors="coerce").to_numpy(
                dtype=float
            )
            acc = (
                pd.to_numeric(full_df[valid_srcs[0]], errors="coerce")
                .to_numpy(dtype=float)
                .copy()
            )
            ov_mode = (req.overlap_mode or "blend").strip().lower()

            for next_col in valid_srcs[1:]:
                nxt = (
                    pd.to_numeric(full_df[next_col], errors="coerce")
                    .to_numpy(dtype=float)
                    .copy()
                )
                valid_a = np.isfinite(acc) & np.isfinite(depth_arr)
                valid_b = np.isfinite(nxt) & np.isfinite(depth_arr)
                overlap = valid_a & valid_b

                if req.auto_level_overlap and np.any(overlap):
                    bias_delta = float(np.mean(acc[overlap] - nxt[overlap]))
                    nxt[valid_b] = nxt[valid_b] + bias_delta

                only_b = (~valid_a) & valid_b
                if ov_mode == "keep_first":
                    acc[only_b] = nxt[only_b]
                elif ov_mode == "keep_last":
                    acc[valid_b] = nxt[valid_b]
                elif ov_mode == "mean":
                    acc[only_b] = nxt[only_b]
                    acc[overlap] = 0.5 * (acc[overlap] + nxt[overlap])
                elif ov_mode == "splice_depth":
                    top_a = (
                        float(np.min(depth_arr[valid_a])) if np.any(valid_a) else 0.0
                    )
                    top_b = (
                        float(np.min(depth_arr[valid_b])) if np.any(valid_b) else 0.0
                    )
                    if req.splice_depth is not None and math.isfinite(
                        float(req.splice_depth)
                    ):
                        cutoff = float(req.splice_depth)
                    elif np.any(overlap):
                        cutoff = 0.5 * (
                            float(np.min(depth_arr[overlap]))
                            + float(np.max(depth_arr[overlap]))
                        )
                    else:
                        cutoff = 0.5 * (top_a + top_b)
                    upper_arr = acc if top_a <= top_b else nxt
                    lower_arr = nxt if top_a <= top_b else acc
                    u_valid = np.isfinite(upper_arr)
                    l_valid = np.isfinite(lower_arr)
                    combined = np.full_like(acc, np.nan)
                    above = depth_arr <= cutoff
                    below = ~above
                    combined[above] = np.where(
                        u_valid[above], upper_arr[above], lower_arr[above]
                    )
                    combined[below] = np.where(
                        l_valid[below], lower_arr[below], upper_arr[below]
                    )
                    acc = combined
                else:  # blend (linear feather across overlap)
                    acc[only_b] = nxt[only_b]
                    if np.any(overlap):
                        ov_d = depth_arr[overlap]
                        d_min = float(np.min(ov_d))
                        d_max = float(np.max(ov_d))
                        top_a = (
                            float(np.min(depth_arr[valid_a]))
                            if np.any(valid_a)
                            else d_min
                        )
                        top_b = (
                            float(np.min(depth_arr[valid_b]))
                            if np.any(valid_b)
                            else d_min
                        )
                        span = d_max - d_min
                        if span > 1e-6:
                            w = (ov_d - d_min) / span
                            if top_a <= top_b:
                                acc[overlap] = (1.0 - w) * acc[overlap] + w * nxt[
                                    overlap
                                ]
                            else:
                                acc[overlap] = (
                                    w * acc[overlap] + (1.0 - w) * nxt[overlap]
                                )
                        else:
                            acc[overlap] = 0.5 * (acc[overlap] + nxt[overlap])

            s_spliced = pd.Series(acc, index=full_df.index, dtype=float)
            if req.interpolate_gaps:
                s_spliced = s_spliced.interpolate(
                    method="linear",
                    limit=max(1, int(round(float(req.max_gap_m) / 0.1524))),
                    limit_area="inside",
                )

            out_df = pd.DataFrame({"DEPTH": full_df["DEPTH"], dst: s_spliced})
            saved_rows = 0
            if req.save:
                saved_rows = _save_curves_to_well(project_id, well_name, out_df)
            else:
                _update_in_memory_well_cache(project_id, well_name, out_df)

            return {
                "well_name": well_name,
                "action": "splice",
                "source_curves": valid_srcs,
                "target_curve": dst,
                "saved": req.save,
                "saved_rows": saved_rows,
                "stats": {dst: _curve_summary_stats(out_df[dst], out_df["DEPTH"])},
                **dataframe_to_columnar(out_df),
            }

        if src not in full_df.columns:
            raise ValueError(f"Curve '{src}' not found in well '{well_name}'")

        if act == "duplicate":
            if not dst or dst in protected:
                raise ValueError(
                    "Valid target curve mnemonic is required for duplicate"
                )
            out_df = pd.DataFrame(
                {
                    "DEPTH": full_df["DEPTH"],
                    dst: pd.to_numeric(full_df[src], errors="coerce"),
                }
            )
            saved_rows = 0
            if req.save:
                saved_rows = _save_curves_to_well(project_id, well_name, out_df)
            return {
                "well_name": well_name,
                "action": "duplicate",
                "curve": src,
                "target_curve": dst,
                "saved": req.save,
                "saved_rows": saved_rows,
                "stats": {dst: _curve_summary_stats(out_df[dst], out_df["DEPTH"])},
                **dataframe_to_columnar(out_df),
            }

        # Transform operation on full or filtered interval
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        s = pd.to_numeric(df[src], errors="coerce").copy()
        op = (req.operation or "shift").strip().lower()

        if op in ("shift", "add"):
            s = s + float(req.value)
        elif op == "subtract":
            s = s - float(req.value)
        elif op in ("scale", "multiply"):
            s = s * float(req.value)
        elif op == "divide":
            if abs(float(req.value)) < 1e-12:
                raise ValueError("Cannot divide by zero")
            s = s / float(req.value)
        elif op == "linear":
            s = s * float(req.scale) + float(req.offset)
        elif op == "clip":
            lo = float(req.min_val) if req.min_val is not None else None
            hi = float(req.max_val) if req.max_val is not None else None
            s = s.clip(lower=lo, upper=hi)
        elif op == "null_outside":
            if req.min_val is not None:
                s = s.where(s >= float(req.min_val), np.nan)
            if req.max_val is not None:
                s = s.where(s <= float(req.max_val), np.nan)
        elif op == "depth_shift":
            depth_arr = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                dtype=float
            )
            val_arr = s.to_numpy(dtype=float)
            valid = np.isfinite(depth_arr) & np.isfinite(val_arr)
            if valid.sum() >= 2:
                shifted_depths = depth_arr[valid] + float(req.value)
                order = np.argsort(shifted_depths)
                interp_vals = np.interp(
                    depth_arr,
                    shifted_depths[order],
                    val_arr[valid][order],
                    left=np.nan,
                    right=np.nan,
                )
                s = pd.Series(interp_vals, index=df.index, dtype=float)
        elif op == "smooth":
            win = max(3, int(req.window))
            s = s.rolling(window=win, center=True, min_periods=1).mean()
        else:
            raise ValueError(f"Unsupported curve transform operation: {op}")

        out_df = pd.DataFrame({"DEPTH": df["DEPTH"], dst: s})
        saved_rows = 0
        if req.save:
            saved_rows = _save_curves_to_well(project_id, well_name, out_df)

        return {
            "well_name": well_name,
            "action": "transform",
            "operation": op,
            "curve": src,
            "target_curve": dst,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": {dst: _curve_summary_stats(s, df["DEPTH"])},
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Curve edit failed: {e}") from e


class WorkspaceSaveComputedRequest(BaseModel):
    """Persist already-computed in-memory curves for a single-well module without re-running calculations."""

    module: Optional[str] = Field(
        default=None,
        description="Module identifier (e.g. litho-poro, perm, saturation, ressum, qaqc-edit, qaqc-env)",
    )
    depths: List[Optional[float]] = Field(
        default_factory=list,
        description="Depth array aligned with the provided curves",
    )
    curves: Dict[str, List[Any]] = Field(
        default_factory=dict,
        description="Map of curve mnemonic -> values array aligned with depths",
    )


@router.post(
    "/wells/{well_name}/save_computed",
    summary="Save already-computed single-well curves directly without recalculating",
)
def workspace_save_computed_curves(
    project_id: int,
    well_name: str,
    req: WorkspaceSaveComputedRequest,
) -> Dict[str, Any]:
    """Directly persist already-computed curves to the well without re-running petrophysical calculations."""
    try:
        if not req.depths or not req.curves:
            raise ValueError("No computed curve values provided to save.")

        depth_series = pd.to_numeric(pd.Series(req.depths), errors="coerce")
        cols: Dict[str, Any] = {"DEPTH": depth_series}
        saved_curve_names: List[str] = []

        for raw_col, vals in req.curves.items():
            col = str(raw_col or "").strip().upper()
            if not col or col in ("DEPTH", "DEPT", "WELL_NAME", "ZONES"):
                continue
            if len(vals) != len(req.depths):
                raise ValueError(
                    f"Curve '{col}' length ({len(vals)}) does not match depths length ({len(req.depths)})"
                )
            if col == "FLUID_TYPE" or any(
                isinstance(v, str)
                and not v.replace(".", "", 1).replace("-", "", 1).isdigit()
                for v in vals
                if v is not None
            ):
                cols[col] = pd.Series(vals, dtype=object)
            else:
                cols[col] = pd.to_numeric(pd.Series(vals), errors="coerce")
            saved_curve_names.append(col)

        if not saved_curve_names:
            raise ValueError("No valid curve columns found to save.")

        out_df = pd.DataFrame(cols).dropna(subset=["DEPTH"]).reset_index(drop=True)
        saved_rows = _save_curves_to_well(project_id, well_name, out_df)

        return {
            "well_name": well_name,
            "module": req.module,
            "saved": True,
            "saved_rows": saved_rows,
            "saved_curves": saved_curve_names,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save computed curves: {e}"
        ) from e


class WorkspaceSaveMultiWellComputedRequest(BaseModel):
    """Persist already-computed in-memory curves across multiple wells without re-running calculations."""

    module: Optional[str] = Field(
        default=None,
        description="Multi-well module identifier (e.g. rock-typing, perm-transform, shf)",
    )
    well_names: List[str] = Field(
        default_factory=list,
        description="Well names array aligned with depths and curves",
    )
    depths: List[Optional[float]] = Field(
        default_factory=list,
        description="Depth array aligned with well_names and curves",
    )
    curves: Dict[str, List[Any]] = Field(
        default_factory=dict,
        description="Map of curve mnemonic -> values array aligned with well_names and depths",
    )


@router.post(
    "/save_multi_well_computed",
    summary="Save already-computed multi-well curves across project wells without recalculating",
)
def workspace_save_multi_well_computed_curves(
    project_id: int,
    req: WorkspaceSaveMultiWellComputedRequest,
) -> Dict[str, Any]:
    """Directly persist already-computed multi-well curves to each well without re-running calculations."""
    try:
        n_rows = len(req.depths)
        if n_rows == 0 or len(req.well_names) != n_rows or not req.curves:
            raise ValueError(
                "No valid multi-well computed curve values provided to save."
            )

        cols: Dict[str, Any] = {
            "WELL_NAME": [str(w).strip() for w in req.well_names],
            "DEPTH": pd.to_numeric(pd.Series(req.depths), errors="coerce"),
        }
        saved_curve_names: List[str] = []

        for raw_col, vals in req.curves.items():
            col = str(raw_col or "").strip().upper()
            if not col or col in ("DEPTH", "DEPT", "WELL_NAME", "ZONES"):
                continue
            if len(vals) != n_rows:
                raise ValueError(
                    f"Curve '{col}' length ({len(vals)}) does not match depths length ({n_rows})"
                )
            if col == "FLUID_TYPE" or any(
                isinstance(v, str)
                and not v.replace(".", "", 1).replace("-", "", 1).isdigit()
                for v in vals
                if v is not None
            ):
                cols[col] = pd.Series(vals, dtype=object)
            else:
                cols[col] = pd.to_numeric(pd.Series(vals), errors="coerce")
            saved_curve_names.append(col)

        if not saved_curve_names:
            raise ValueError("No valid curve columns found to save.")

        full_df = pd.DataFrame(cols).dropna(subset=["WELL_NAME", "DEPTH"])
        saved_wells = 0
        for wn, group_df in full_df.groupby("WELL_NAME", sort=False):
            well_df = group_df.drop(columns=["WELL_NAME"]).dropna(
                how="all", subset=saved_curve_names
            )
            if not well_df.empty:
                _save_curves_to_well(
                    project_id, str(wn), well_df.reset_index(drop=True)
                )
                saved_wells += 1

        return {
            "project_id": project_id,
            "module": req.module,
            "saved": True,
            "saved_wells": saved_wells,
            "saved_curves": saved_curve_names,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save multi-well computed curves: {e}"
        ) from e


CALCULATED_CURVES_BY_GROUP: Dict[str, Tuple[str, ...]] = {
    "qaqc": (
        "BADHOLE",
        "BADHOLE_BASE",
        "BAD_HOLE",
        "BAD_HOLE_FLAG",
        "BS",
        "DCALI",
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
        "CALI_FLAG",
        "DRHO_FLAG",
        "RUGOSITY_FLAG",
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
        "PHIT_SAND",
        "PHISAND_TS",
        "PHIT_TS",
        "PHIE_TS",
        "RSAND_TS",
        "RT_MOD",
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
        "SW_ARCHIE",
        "SW_WAXMAN",
        "SW_SIMANDOUX",
        "SW_INDONESIAN",
        "SW_DUAL_WATER",
        "BVW",
        "BVH",
        "BVHC",
        "TEMP_GRAD",
        "RW",
        "B",
        "QV",
        "QV_CORE",
        "QVN",
        "M_STAR",
        "M_CALC",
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


class WorkspaceClearCalculatedRequest(BaseModel):
    """Clear calculated/evaluated curves for a well either top-to-bottom or by formation/depth interval."""

    scope: str = Field(
        default="full",
        description="Clear scope: 'full' (top to bottom across entire well), 'formation' (selected zones), or 'filtered' (zones and/or depth interval)",
    )
    groups: Optional[List[str]] = Field(
        default=None,
        description="Optional subset of calculated curve groups to clear: 'qaqc', 'litho_poro', 'perm', 'saturation', 'ressum'. Defaults to all groups.",
    )
    curves: Optional[List[str]] = Field(
        default=None,
        description="Optional explicit list of curve mnemonics to clear. Overrides `groups` if provided.",
    )
    zones: Optional[List[str]] = Field(
        default=None,
        description="Formation/zone names to clear when scope is 'formation' or 'filtered'.",
    )
    min_depth: Optional[float] = Field(
        default=None,
        description="Minimum depth (m) to clear when clearing a depth interval.",
    )
    max_depth: Optional[float] = Field(
        default=None,
        description="Maximum depth (m) to clear when clearing a depth interval.",
    )
    depths: Optional[List[float]] = Field(
        default=None,
        description="Optional explicit depth values to clear (nullify) for partial-well clear.",
    )
    save: bool = Field(
        default=True,
        description="Persist the cleared state to the database (and in-memory cache).",
    )


@router.post(
    "/wells/{well_name}/clear_calculated",
    summary="Clear calculated curves top-to-bottom or for selected formations/depth intervals",
)
def workspace_clear_calculated_curves(
    project_id: int,
    well_name: str,
    req: WorkspaceClearCalculatedRequest,
) -> Dict[str, Any]:
    """Clear all or selected calculated petrophysical curves either top-to-bottom (full well) or within specific formations/depth intervals."""
    try:
        import time

        from sqlalchemy import bindparam, text

        protected = {"DEPTH", "DEPT", "WELL_NAME", "ZONES"}
        if req.curves:
            target_candidates = [
                str(c).strip().upper()
                for c in req.curves
                if str(c).strip() and str(c).strip().upper() not in protected
            ]
        elif req.groups:
            target_candidates = []
            for g in req.groups:
                g_key = str(g).strip().lower().replace("-", "_")
                for col in CALCULATED_CURVES_BY_GROUP.get(g_key, ()):
                    if col not in target_candidates:
                        target_candidates.append(col)
        else:
            target_candidates = list(ALL_CALCULATED_CURVE_MNEMONICS)

        if not target_candidates:
            return {
                "well_name": well_name,
                "scope": req.scope,
                "cleared_curves": [],
                "dropped_curves": [],
                "cleared_rows": 0,
                "saved": req.save,
                "stats": {},
            }

        full_df = _get_merged_dataframe_sync(project_id, well_name)
        present_targets = (
            [c for c in target_candidates if c in full_df.columns]
            if not full_df.empty
            else list(target_candidates)
        )

        scope_norm = (req.scope or "full").strip().lower()
        valid_zones = (
            [str(z).strip() for z in (req.zones or []) if str(z).strip()]
            if req.zones
            else []
        )
        has_partial_filter = scope_norm in (
            "formation",
            "filtered",
            "depth_range",
        ) and (
            bool(valid_zones)
            or req.min_depth is not None
            or req.max_depth is not None
            or bool(req.depths)
        )

        # Case 1: Full-well (Top to Bottom) clear -> drop calculated curve columns completely
        if not has_partial_filter:
            for key, (_, cdf) in list(_merged_data_cache.items()):
                if key.startswith(f"{project_id}_{well_name}_"):
                    updated = cdf.drop(columns=target_candidates, errors="ignore")
                    _merged_data_cache[key] = (time.time(), updated)

            eph_proj = _ephemeral_wells.get(project_id, {})
            if well_name in eph_proj:
                eph_entry = eph_proj[well_name]
                if isinstance(eph_entry, pd.DataFrame):
                    eph_proj[well_name] = eph_entry.drop(
                        columns=target_candidates, errors="ignore"
                    )
                elif isinstance(eph_entry, dict) and isinstance(
                    eph_entry.get("data"), pd.DataFrame
                ):
                    eph_entry["data"] = eph_entry["data"].drop(
                        columns=target_candidates, errors="ignore"
                    )

            if req.save and not is_demo_mode():
                db_name = resolve_db_well_name(project_id, well_name)
                with get_db() as session:
                    well_orm = session.scalar(
                        select(db_models.Well).filter_by(
                            project_id=project_id, name=db_name
                        )
                    )
                    if well_orm:
                        cids = [
                            c.curve_id
                            for c in well_orm.curves
                            if str(c.mnemonic).upper() in set(target_candidates)
                            and c.curve_id is not None
                        ]
                        if cids:
                            session.execute(
                                text(
                                    "DELETE FROM curve_data WHERE curve_id IN :cids"
                                ).bindparams(bindparam("cids", expanding=True)),
                                {"cids": cids},
                            )
                            session.execute(
                                text(
                                    "DELETE FROM curves WHERE curve_id IN :cids"
                                ).bindparams(bindparam("cids", expanding=True)),
                                {"cids": cids},
                            )
                            session.flush()
                invalidate_well_cache(project_id=project_id, well_name=well_name)

            return {
                "well_name": well_name,
                "scope": "full",
                "cleared_curves": present_targets,
                "dropped_curves": present_targets,
                "cleared_rows": int(len(full_df)) if not full_df.empty else 0,
                "saved": req.save,
                "stats": {},
            }

        # Case 2: Partial clear (by formation/zone, depth interval, or explicit depths)
        if full_df.empty or "DEPTH" not in full_df.columns:
            raise ValueError(f"No depth data found for well '{well_name}'")

        depth_s = pd.to_numeric(full_df["DEPTH"], errors="coerce")
        clear_mask = pd.Series(True, index=full_df.index, dtype=bool) & depth_s.notna()

        if req.depths:
            req_d_arr = np.round(
                pd.to_numeric(pd.Series(req.depths), errors="coerce")
                .dropna()
                .to_numpy(dtype=float),
                4,
            )
            full_d_round = np.round(depth_s.fillna(-999999.0).to_numpy(dtype=float), 4)
            clear_mask = clear_mask & pd.Series(
                np.isin(full_d_round, req_d_arr), index=full_df.index
            )
        else:
            if req.min_depth is not None:
                clear_mask = clear_mask & (depth_s >= float(req.min_depth))
            if req.max_depth is not None:
                clear_mask = clear_mask & (depth_s <= float(req.max_depth))
            if valid_zones:
                allowed_z = {z.upper() for z in valid_zones}
                zone_col_s = (
                    full_df["ZONES"].astype(str).str.strip().str.upper()
                    if "ZONES" in full_df.columns
                    else pd.Series("", index=full_df.index, dtype=str)
                )
                zone_match = zone_col_s.isin(allowed_z)

                # Also check formation_tops intervals in case ZONES column was not pre-filled
                if not zone_match.any():
                    try:
                        db_name = resolve_db_well_name(project_id, well_name)
                        with get_db() as session:
                            proj = db_objects.Project.load(
                                session, project_id=project_id
                            )
                            well_obj = proj.get_well(db_name)
                            tops_df = well_obj.get_formation_tops()
                            if tops_df is not None and not tops_df.empty:
                                tops_sorted = tops_df.sort_values("depth").reset_index(
                                    drop=True
                                )
                                for idx_t, trow in tops_sorted.iterrows():
                                    tname = str(trow.get("name") or "").strip().upper()
                                    if tname in allowed_z:
                                        top_d = float(trow["depth"])
                                        bot_d = (
                                            float(tops_sorted.iloc[idx_t + 1]["depth"])
                                            if idx_t + 1 < len(tops_sorted)
                                            else float(depth_s.max()) + 1.0
                                        )
                                        if idx_t + 1 < len(tops_sorted):
                                            zone_match = zone_match | (
                                                (depth_s >= top_d) & (depth_s < bot_d)
                                            )
                                        else:
                                            zone_match = zone_match | (
                                                (depth_s >= top_d) & (depth_s <= bot_d)
                                            )
                    except Exception:
                        pass
                clear_mask = clear_mask & zone_match

        cleared_row_count = int(clear_mask.sum())
        if cleared_row_count == 0:
            return {
                "well_name": well_name,
                "scope": scope_norm,
                "cleared_curves": [],
                "dropped_curves": [],
                "cleared_rows": 0,
                "saved": req.save,
                "stats": {},
            }

        cleared_depths_list = [
            round(float(d), 4) for d in depth_s.loc[clear_mask].tolist()
        ]
        dropped_curves: List[str] = []
        remaining_stats: Dict[str, Any] = {}

        # Update in-memory DataFrame
        updated_full = full_df.copy()
        for col in present_targets:
            col_s = pd.to_numeric(updated_full[col], errors="coerce")
            col_s.loc[clear_mask] = np.nan
            if col_s.notna().any():
                updated_full[col] = col_s
                remaining_stats[col] = _curve_summary_stats(col_s, depth_s)
            else:
                updated_full = updated_full.drop(columns=[col], errors="ignore")
                dropped_curves.append(col)

        for key in list(_merged_data_cache.keys()):
            if key.startswith(f"{project_id}_{well_name}_"):
                _merged_data_cache[key] = (time.time(), updated_full.copy())

        eph_proj = _ephemeral_wells.get(project_id, {})
        if well_name in eph_proj:
            eph_entry = eph_proj[well_name]
            if isinstance(eph_entry, pd.DataFrame):
                eph_proj[well_name] = updated_full.copy()
            elif isinstance(eph_entry, dict) and isinstance(
                eph_entry.get("data"), pd.DataFrame
            ):
                eph_entry["data"] = updated_full.copy()
        elif is_demo_mode():
            _ephemeral_wells.setdefault(project_id, {})[well_name] = updated_full.copy()

        if req.save and not is_demo_mode():
            db_name = resolve_db_well_name(project_id, well_name)
            with get_db() as session:
                well_orm = session.scalar(
                    select(db_models.Well).filter_by(
                        project_id=project_id, name=db_name
                    )
                )
                if well_orm:
                    target_set = set(present_targets)
                    dropped_set = set(dropped_curves)
                    matching_curves = [
                        c
                        for c in well_orm.curves
                        if str(c.mnemonic).upper() in target_set
                        and c.curve_id is not None
                    ]
                    drop_cids = [
                        c.curve_id
                        for c in matching_curves
                        if str(c.mnemonic).upper() in dropped_set
                    ]
                    partial_cids = [
                        c.curve_id
                        for c in matching_curves
                        if str(c.mnemonic).upper() not in dropped_set
                    ]
                    if drop_cids:
                        session.execute(
                            text(
                                "DELETE FROM curve_data WHERE curve_id IN :cids"
                            ).bindparams(bindparam("cids", expanding=True)),
                            {"cids": drop_cids},
                        )
                        session.execute(
                            text(
                                "DELETE FROM curves WHERE curve_id IN :cids"
                            ).bindparams(bindparam("cids", expanding=True)),
                            {"cids": drop_cids},
                        )
                    if partial_cids and cleared_depths_list:
                        min_d = float(min(cleared_depths_list)) - 0.01
                        max_d = float(max(cleared_depths_list)) + 0.01
                        cleared_depths_set = set(cleared_depths_list)
                        candidate_rows = session.execute(
                            text(
                                "SELECT curve_data_id, depth FROM curve_data "
                                "WHERE curve_id IN :cids AND depth >= :min_d AND depth <= :max_d"
                            ).bindparams(bindparam("cids", expanding=True)),
                            {"cids": partial_cids, "min_d": min_d, "max_d": max_d},
                        ).fetchall()
                        cd_ids_to_delete = [
                            int(row[0])
                            for row in candidate_rows
                            if row[1] is not None
                            and round(float(row[1]), 4) in cleared_depths_set
                        ]
                        if cd_ids_to_delete:
                            del_stmt = text(
                                "DELETE FROM curve_data WHERE curve_data_id IN :cd_ids"
                            ).bindparams(bindparam("cd_ids", expanding=True))
                            chunk_sz = 900
                            for i in range(0, len(cd_ids_to_delete), chunk_sz):
                                id_chunk = cd_ids_to_delete[i : i + chunk_sz]
                                session.execute(del_stmt, {"cd_ids": id_chunk})
                    session.flush()
            invalidate_well_cache(project_id=project_id, well_name=well_name)
            _merged_data_cache[f"{project_id}_{well_name}_0.16"] = (
                time.time(),
                updated_full.copy(),
            )

        return {
            "well_name": well_name,
            "scope": scope_norm,
            "zones": valid_zones,
            "cleared_curves": present_targets,
            "dropped_curves": dropped_curves,
            "cleared_rows": cleared_row_count,
            "saved": req.save,
            "stats": remaining_stats,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to clear calculated curves: {e}"
        ) from e


# ---------------------------------------------------------------------------
# Multi-Well Swirr Correlation (swirr-corr) Endpoints
# ---------------------------------------------------------------------------


class WorkspaceSwirrFitRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    zones: Optional[List[str]] = Field(None)
    min_depth: Optional[float] = Field(None)
    max_depth: Optional[float] = Field(None)
    extraction_mode: Optional[str] = Field(None)
    extractionMode: Optional[str] = Field(None)
    pc_domain: Optional[str] = Field("lab")
    pcDomain: Optional[str] = Field(None)
    reference_pc_psi: Optional[float] = Field(None)
    referencePcPsi: Optional[float] = Field(None)
    equation_type: Optional[str] = Field(None)
    equationType: Optional[str] = Field(None)
    fit_scope: Optional[str] = Field(None)
    fitScope: Optional[str] = Field(None)
    swirr_min: Optional[float] = Field(None)
    swirrMin: Optional[float] = Field(None)
    swirr_max: Optional[float] = Field(None)
    swirrMax: Optional[float] = Field(None)
    excluded_plug_ids: Optional[List[str]] = Field(None)
    excludedPlugIds: Optional[List[str]] = Field(None)
    plug_rt_overrides: Optional[Dict[str, int]] = Field(None)
    plugRtOverrides: Optional[Dict[str, int]] = Field(None)
    plug_fluid_overrides: Optional[Dict[str, str]] = Field(None)
    plugFluidOverrides: Optional[Dict[str, str]] = Field(None)
    fluid_lab_overrides: Optional[Dict[str, Dict[str, float]]] = Field(
        None,
        description="Per-system IFT/theta lab overrides. Keys: micp, air_brine, lab_oil_brine, reservoir. "
        "Each value is a dict with optional ift_lab and theta_lab keys.",
    )
    fluidLabOverrides: Optional[Dict[str, Dict[str, float]]] = Field(None)
    rules: Optional[Dict[str, Dict[str, Any]]] = Field(None)
    auto_fit: bool = Field(True)
    drt_method: str = Field("fzi")
    cutoffs: List[float] = Field(default_factory=lambda: [0.5, 1.2, 2.5, 5.0])
    ift: float = Field(30.0)
    theta: float = Field(30.0)


class WorkspaceSwirrApplyRequest(BaseModel):
    well_names: Optional[List[str]] = Field(None)
    config: Dict[str, Any] = Field(default_factory=dict)
    phie_col: str = Field("PHIT")
    perm_col: str = Field("PERM_TRANS")
    rt_col: str = Field("ROCK_FLAG")
    drt_method: str = Field("fzi")
    cutoffs: List[float] = Field(default_factory=lambda: [0.5, 1.2, 2.5, 5.0])
    save: bool = Field(False)


def _extract_plug_swirr_at_ref_pc(
    pc_vals: np.ndarray,
    sw_vals: np.ndarray,
    extraction_mode: str,
    ref_pc_psi: float,
) -> Tuple[float, bool, float, float]:
    """Extract reference Swirr for a single SCAL plug at ref_pc_psi.

    Returns:
        Tuple of (extracted_swirr, valid_pc, max_pc, sw_at_max_pc)
    """
    order = np.argsort(pc_vals)
    pc_s = pc_vals[order]
    sw_s = sw_vals[order]
    max_pc = float(np.nanmax(pc_s))
    idx_max = int(np.nanargmax(pc_s))
    sw_min = float(np.nanmin(sw_s))
    sw_at_max = float(min(sw_s[idx_max], sw_min))

    mode = str(extraction_mode or "cutoff_pc").strip().lower()
    ref_pc = max(float(ref_pc_psi or 50.0), 0.1)

    if mode == "interp_pc":
        valid_pc = len(pc_s) >= 2
        if len(pc_s) >= 2:
            ln_pc = np.log(np.maximum(pc_s, 1e-4))
            ln_sw = np.log(np.clip(sw_s, 1e-3, 0.999))
            if float(np.std(ln_pc)) > 1e-6:
                slope, intercept = np.polyfit(ln_pc, ln_sw, 1)
                # Ensure physically non-increasing Sw with increasing Pc
                slope = min(float(slope), -0.01)
                sw_interp = float(np.exp(intercept + slope * math.log(ref_pc)))
                extracted = float(np.clip(sw_interp, 0.01, 0.99))
            else:
                extracted = float(np.clip(sw_min, 0.01, 0.99))
        else:
            extracted = float(np.clip(sw_min, 0.01, 0.99))
        return extracted, valid_pc, max_pc, sw_at_max

    # Default Mode A: cutoff_pc
    valid_pc = bool(max_pc >= ref_pc)
    extracted = float(np.clip(sw_min, 0.01, 0.99))
    return extracted, valid_pc, max_pc, sw_at_max


def _extract_project_scal_plugs_for_swirr(
    project_id: int,
    well_names: Optional[List[str]] = None,
    drt_method: str = "fzi",
    cutoffs: Optional[List[float]] = None,
    ift: float = 30.0,
    theta: float = 30.0,
    zones: Optional[List[str]] = None,
    min_depth: Optional[float] = None,
    max_depth: Optional[float] = None,
    pc_domain: str = "lab",
    plug_rt_overrides: Optional[Dict[str, int]] = None,
    plug_fluid_overrides: Optional[Dict[str, str]] = None,
    fluid_lab_overrides: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[Dict[str, Any]]:
    """Extract plug-level SCAL drainage curves and matched CPORE/CPERM/ROCK_FLAG across project wells."""
    cutoffs_list = sorted(float(c) for c in (cutoffs or [0.5, 1.2, 2.5, 5.0]))
    fzi_data = _filter_fzi_data_by_wells(_compute_fzi_data_sync(project_id), well_names)
    phit_arr = np.asarray(fzi_data["phit"], dtype=float)
    perm_arr = np.asarray(fzi_data["perm"], dtype=float)
    rock_flags = fzi_data["rock_flags"]
    fzi_wells = fzi_data["well_names"]

    if not any(rf is not None for rf in rock_flags) and len(phit_arr) > 0:
        valid_mask = (phit_arr > 0) & (phit_arr < 1.0) & (perm_arr > 0)
        vsh_raw_sw = fzi_data.get("vsh")
        vsh_arr_sw = (
            np.asarray(
                [v if v is not None else np.nan for v in vsh_raw_sw], dtype=float
            )
            if vsh_raw_sw and len(vsh_raw_sw) == len(phit_arr)
            else np.full_like(phit_arr, np.nan, dtype=float)
        )
        ind_arr = np.full_like(phit_arr, np.nan, dtype=float)
        ind_vals, hib, _ = _eval_drt_indicator_scalar_or_array(
            phit_arr[valid_mask],
            perm_arr[valid_mask],
            drt_method,
            vsh=vsh_arr_sw[valid_mask],
        )
        ind_arr[valid_mask] = ind_vals
        rf_arr = rock_typing(ind_arr, cut_offs=cutoffs_list, higher_is_better=hib)
        rock_flags = [int(v) if not np.isnan(v) else None for v in np.asarray(rf_arr)]

    valid_flags = sorted({int(rf) for rf in rock_flags if rf is not None})
    highest_flag = max(valid_flags) if len(valid_flags) > 1 else None
    reservoir_flags = [
        rf for rf in valid_flags if highest_flag is None or rf < highest_flag
    ] or ([1, 2, 3] if not valid_flags else valid_flags)

    # Vshale DRT: pre-compute per-RT poro-perm trendlines from log background.
    # Fit log10(k) = m*phi + c for each RT using the well-log background points.
    # Used to classify SCAL plugs by proximity when VSH is unavailable on plugs.
    _vsh_rt_trends: Dict[int, Tuple[float, float]] = {}
    _is_vshale_drt = str(drt_method or "fzi").strip().lower() == "vshale"
    if _is_vshale_drt and len(phit_arr) > 0:
        valid_bg = (
            (phit_arr > 0.001)
            & (phit_arr < 1.0)
            & (perm_arr > 1e-4)
            & np.isfinite(phit_arr)
            & np.isfinite(perm_arr)
        )
        phi_bg = phit_arr[valid_bg]
        logk_bg = np.log10(np.maximum(perm_arr[valid_bg], 1e-4))
        rf_bg = np.array(
            [int(rf) if rf is not None else -1 for rf in rock_flags], dtype=float
        )[valid_bg]
        for _rt in sorted({int(r) for r in rf_bg if r >= 1}):
            _mask = rf_bg == _rt
            if _mask.sum() < 2:
                _vsh_rt_trends[_rt] = (
                    0.0,
                    float(np.median(logk_bg[_mask])) if _mask.any() else 0.0,
                )
                continue
            try:
                _m, _c = np.polyfit(phi_bg[_mask], logk_bg[_mask], 1)
                _vsh_rt_trends[_rt] = (float(_m), float(_c))
            except Exception:
                _vsh_rt_trends[_rt] = (0.0, float(np.median(logk_bg[_mask])))

    allowed_zones_set = (
        {str(z).strip() for z in zones if str(z).strip()} if zones else None
    )
    min_d_filter = float(min_depth) if min_depth is not None else None
    max_d_filter = float(max_depth) if max_depth is not None else None

    plug_records: List[Dict[str, Any]] = []
    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=project_id)
        allowed_wn_tokens = (
            {_canonical_well_token(w) for w in well_names if _canonical_well_token(w)}
            if well_names
            else None
        )
        for wn in proj.get_well_names():
            if allowed_wn_tokens and _canonical_well_token(wn) not in allowed_wn_tokens:
                continue
            try:
                anc = proj.get_well_ancillary_data(wn)
            except Exception:
                continue
            core_data = (anc or {}).get("core_data") or {}
            well_df_cache: Optional[pd.DataFrame] = None
            for sname, sample in core_data.items():
                pc_df = sample.get("pc")
                if pc_df is None or pc_df.empty:
                    continue
                s_depth = float(sample.get("depth") or 0.0)
                if min_d_filter is not None and s_depth > 0 and s_depth < min_d_filter:
                    continue
                if max_d_filter is not None and s_depth > 0 and s_depth > max_d_filter:
                    continue
                meas = sample.get("measurements")
                cperm = None
                cpore = None
                s_raw_depth = s_depth
                if (
                    isinstance(meas, pd.DataFrame)
                    and not meas.empty
                    and "property" in meas.columns
                ):
                    perm_r = meas[
                        meas["property"]
                        .astype(str)
                        .str.upper()
                        .isin(["CPERM", "PERM", "PERMEABILITY"])
                    ]
                    phit_r = meas[
                        meas["property"]
                        .astype(str)
                        .str.upper()
                        .isin(["CPORE", "POR", "POROSITY"])
                    ]
                    raw_d_r = meas[
                        meas["property"]
                        .astype(str)
                        .str.upper()
                        .isin(["RAW_DEPTH", "CORE_DEPTH_RAW"])
                    ]
                    if not perm_r.empty and pd.notna(perm_r["value"].iloc[0]):
                        cperm = float(perm_r["value"].iloc[0])
                    if not phit_r.empty and pd.notna(phit_r["value"].iloc[0]):
                        cpore = float(phit_r["value"].iloc[0])
                    if not raw_d_r.empty and pd.notna(raw_d_r["value"].iloc[0]):
                        s_raw_depth = float(raw_d_r["value"].iloc[0])

                if cpore is None or cperm is None:
                    import re as _re

                    def _norm_stem(val: Any) -> str:
                        base = str(val or "").split("@")[0].strip().upper()
                        base = _re.sub(r"^(PLUG|SAMPLE|RCA|SCAL)[\s_\-]*", "", base)
                        m_s = _re.match(r"^(\d+)[A-Z]$", base)
                        return m_s.group(1) if m_s else base

                    target_stem = _norm_stem(sname)
                    best_poro_cand: Optional[Tuple[float, float]] = None
                    best_perm_cand: Optional[Tuple[float, float]] = None
                    for other_name, other_s in core_data.items():
                        if other_name == sname:
                            continue
                        o_meas = other_s.get("measurements")
                        if (
                            not isinstance(o_meas, pd.DataFrame)
                            or o_meas.empty
                            or "property" not in o_meas.columns
                        ):
                            continue
                        o_depth = float(other_s.get("depth") or 0.0)
                        o_raw_depth = o_depth
                        o_raw_r = o_meas[
                            o_meas["property"]
                            .astype(str)
                            .str.upper()
                            .isin(["RAW_DEPTH", "CORE_DEPTH_RAW"])
                        ]
                        if not o_raw_r.empty and pd.notna(o_raw_r["value"].iloc[0]):
                            o_raw_depth = float(o_raw_r["value"].iloc[0])
                        dist = min(
                            abs(o_depth - s_depth)
                            if s_depth > 0 and o_depth > 0
                            else 999.0,
                            abs(o_raw_depth - s_depth)
                            if s_depth > 0 and o_raw_depth > 0
                            else 999.0,
                            abs(o_raw_depth - s_raw_depth)
                            if s_raw_depth > 0 and o_raw_depth > 0
                            else 999.0,
                            abs(o_depth - s_raw_depth)
                            if s_raw_depth > 0 and o_depth > 0
                            else 999.0,
                        )
                        same_stem = bool(
                            target_stem and _norm_stem(other_name) == target_stem
                        )
                        if not (dist <= 0.50 or (same_stem and dist <= 2.50)):
                            continue
                        score = dist - (1.0 if same_stem else 0.0)
                        if cperm is None:
                            pr = o_meas[
                                o_meas["property"]
                                .astype(str)
                                .str.upper()
                                .isin(["CPERM", "PERM", "PERMEABILITY"])
                            ]
                            if not pr.empty and pd.notna(pr["value"].iloc[0]):
                                kv = float(pr["value"].iloc[0])
                                if kv > 0 and (
                                    best_perm_cand is None or score < best_perm_cand[0]
                                ):
                                    best_perm_cand = (score, kv)
                        if cpore is None:
                            phr = o_meas[
                                o_meas["property"]
                                .astype(str)
                                .str.upper()
                                .isin(["CPORE", "POR", "POROSITY"])
                            ]
                            if not phr.empty and pd.notna(phr["value"].iloc[0]):
                                pv = float(phr["value"].iloc[0])
                                if pv > 0 and (
                                    best_poro_cand is None or score < best_poro_cand[0]
                                ):
                                    best_poro_cand = (score, pv)
                    if cpore is None and best_poro_cand is not None:
                        cpore = best_poro_cand[1]
                    if cperm is None and best_perm_cand is not None:
                        cperm = best_perm_cand[1]

                near_rock_flag: Optional[int] = None
                if s_depth > 0 or allowed_zones_set is not None:
                    try:
                        if well_df_cache is None:
                            well_df_cache = _get_filtered_well_df(project_id, wn)
                    except Exception:
                        pass
                s_zone = _resolve_scal_sample_zone(s_depth, well_df_cache, anc)
                if allowed_zones_set is not None and s_zone not in allowed_zones_set:
                    continue
                if s_depth > 0:
                    try:
                        if well_df_cache is None:
                            well_df_cache = _get_filtered_well_df(project_id, wn)
                        if (
                            well_df_cache is not None
                            and not well_df_cache.empty
                            and "DEPTH" in well_df_cache.columns
                        ):
                            depth_diff = (well_df_cache["DEPTH"] - s_depth).abs()
                            idx_near = depth_diff.idxmin()
                            near_row = well_df_cache.loc[idx_near]
                            for rf_col in ("ROCK_FLAG", "ROCK_FLAG_ML"):
                                if rf_col in near_row and pd.notna(near_row[rf_col]):
                                    rf_cand = int(float(near_row[rf_col]))
                                    if rf_cand >= 1:
                                        near_rock_flag = rf_cand
                                        break
                            win_df = well_df_cache.loc[depth_diff <= 0.50]
                            if (
                                cpore is None
                                and not win_df.empty
                                and "CPORE" in win_df.columns
                            ):
                                valid_cp = pd.to_numeric(
                                    win_df["CPORE"], errors="coerce"
                                )
                                valid_cp = valid_cp[valid_cp > 0]
                                if not valid_cp.empty:
                                    cp_idx = (
                                        (
                                            well_df_cache.loc[valid_cp.index, "DEPTH"]
                                            - s_depth
                                        )
                                        .abs()
                                        .idxmin()
                                    )
                                    cpore = float(valid_cp.loc[cp_idx])
                            if (
                                cperm is None
                                and not win_df.empty
                                and "CPERM" in win_df.columns
                            ):
                                valid_ck = pd.to_numeric(
                                    win_df["CPERM"], errors="coerce"
                                )
                                valid_ck = valid_ck[valid_ck > 0]
                                if not valid_ck.empty:
                                    ck_idx = (
                                        (
                                            well_df_cache.loc[valid_ck.index, "DEPTH"]
                                            - s_depth
                                        )
                                        .abs()
                                        .idxmin()
                                    )
                                    cperm = float(valid_ck.loc[ck_idx])
                            if cpore is None:
                                for pcol in ("CPORE", "PHIT"):
                                    if (
                                        pcol in near_row
                                        and pd.notna(near_row[pcol])
                                        and float(near_row[pcol]) > 0
                                    ):
                                        cpore = float(near_row[pcol])
                                        break
                            if cperm is None:
                                for kcol in ("CPERM", "PERM_TRANS", "PERM", "K"):
                                    if (
                                        kcol in near_row
                                        and pd.notna(near_row[kcol])
                                        and float(near_row[kcol]) > 0
                                    ):
                                        cperm = float(near_row[kcol])
                                        break
                    except Exception:
                        pass

                if cpore is None:
                    cpore = 0.18
                elif cpore > 1.0:
                    cpore = cpore / 100.0
                if cperm is None:
                    cperm = 50.0
                if not (0 < cpore < 1 and cperm > 0):
                    continue

                if _is_vshale_drt and _vsh_rt_trends:
                    # Vshale DRT: classify plug by nearest poro-perm trendline.
                    # VSH not available on SCAL plugs; use log10(k) proximity.
                    _plug_logk = math.log10(max(cperm, 1e-4))
                    _best_rt, _best_dist = 1, float("inf")
                    for _rt_key, (_m_t, _c_t) in _vsh_rt_trends.items():
                        _pred_logk = _m_t * cpore + _c_t
                        _dist = abs(_plug_logk - _pred_logk)
                        if _dist < _best_dist:
                            _best_dist = _dist
                            _best_rt = _rt_key
                    rf_val = _best_rt
                else:
                    ind_val_plug, hib_plug, _ = _eval_drt_indicator_scalar_or_array(
                        cpore, cperm, drt_method
                    )
                    _rt_raw = rock_typing(
                        ind_val_plug, cutoffs_list, higher_is_better=hib_plug
                    )
                    _rt_scalar = _rt_raw.item() if hasattr(_rt_raw, "item") else _rt_raw
                    if not (
                        isinstance(_rt_scalar, (int, float))
                        and math.isfinite(float(_rt_scalar))
                    ):
                        rf_val = near_rock_flag if near_rock_flag is not None else 1
                    else:
                        rf_val = int(_rt_scalar)
                    if rf_val < 1:
                        rf_val = near_rock_flag if near_rock_flag is not None else 1

                pc_col = next(
                    (
                        c
                        for c in pc_df.columns
                        if c.upper() in ("PRESSURE", "PC", "PC_RES")
                    ),
                    None,
                )
                sw_col = next(
                    (
                        c
                        for c in pc_df.columns
                        if c.upper() in ("SATURATION", "SW", "SWN")
                    ),
                    None,
                )
                if not pc_col or not sw_col:
                    continue
                sub_pc = pc_df[[pc_col, sw_col]].dropna()
                if sub_pc.empty:
                    continue
                pc_vals = pd.to_numeric(sub_pc[pc_col], errors="coerce").to_numpy(
                    dtype=float
                )
                sw_vals = pd.to_numeric(sub_pc[sw_col], errors="coerce").to_numpy(
                    dtype=float
                )
                valid_pc_mask = (
                    np.isfinite(pc_vals)
                    & np.isfinite(sw_vals)
                    & (pc_vals > 0)
                    & (sw_vals > 0)
                )
                pc_vals = pc_vals[valid_pc_mask]
                sw_vals = sw_vals[valid_pc_mask]
                if len(pc_vals) < 1:
                    continue
                if np.nanmax(sw_vals) > 1.5:
                    sw_vals = sw_vals / 100.0
                sw_vals = np.clip(sw_vals, 0.01, 1.0)
                # Detect experiment type from core sample pc table
                exp_type = "porous_plate"
                col_map = {str(c).strip().upper(): c for c in pc_df.columns}
                for tc in ("TYPE", "EXPERIMENT_TYPE", "METHOD", "TEST_TYPE"):
                    if tc in col_map:
                        vals = pc_df[col_map[tc]].dropna().astype(str).tolist()
                        if vals and vals[0].strip():
                            exp_type = vals[0].strip().lower()
                            break
                if exp_type in ("porous_plate", "unknown", "", "none"):
                    s_meth = (
                        sample.get("experiment_type")
                        or sample.get("type")
                        or sample.get("method")
                    )
                    if s_meth and str(s_meth).strip():
                        exp_type = str(s_meth).strip().lower()

                # Resolve per-plug lab fluid system and compute both lab and reservoir Pc curves
                plug_id_norm = f"{wn}::{sname}"
                pc_dom = str(pc_domain or "lab").strip().lower()
                (
                    fluid_sys,
                    ift_lab,
                    theta_lab,
                    lab_den,
                    res_num,
                ) = _resolve_scal_fluid_system(
                    exp_type,
                    float(np.nanmax(pc_vals)),
                    ift,
                    theta,
                    (plug_fluid_overrides or {}).get(plug_id_norm),
                    lab_overrides=fluid_lab_overrides,
                )
                pc_lab_vals = pc_vals.copy()
                pc_res_vals = pc_lab_vals * (res_num / lab_den)
                active_pc_vals = pc_res_vals if pc_dom == "reservoir" else pc_lab_vals

                order = np.argsort(pc_lab_vals)
                pc_sorted = [round(float(x), 4) for x in active_pc_vals[order]]
                pc_lab_sorted = [round(float(x), 4) for x in pc_lab_vals[order]]
                pc_res_sorted = [round(float(x), 4) for x in pc_res_vals[order]]
                sw_sorted = [round(float(x), 4) for x in sw_vals[order]]

                auto_rt_val = int(rf_val)
                eff_rt_val = int(
                    (plug_rt_overrides or {}).get(plug_id_norm, auto_rt_val)
                )

                plug_records.append(
                    {
                        "plug_id": plug_id_norm,
                        "well": str(wn),
                        "sample": str(sname),
                        "depth": round(float(s_depth), 2),
                        "zone": s_zone,
                        "rt": eff_rt_val,
                        "auto_rt": auto_rt_val,
                        "cpore": round(float(cpore), 4),
                        "cperm": round(float(cperm), 4),
                        "experiment_type": exp_type,
                        "fluid_system": fluid_sys,
                        "ift_lab": round(float(ift_lab), 2),
                        "theta_lab": round(float(theta_lab), 2),
                        "ift_cos_lab": round(float(lab_den), 4),
                        "ift_cos_res": round(float(res_num), 4),
                        "scale_factor": round(float(res_num / lab_den), 4),
                        "pc_domain": pc_dom,
                        "pc_curve": pc_sorted,
                        "pc_lab_curve": pc_lab_sorted,
                        "pc_res_curve": pc_res_sorted,
                        "sw_curve": sw_sorted,
                    }
                )

    # Synthesize representative SCAL plugs for reservoir rock types if project has < 3 plugs
    rf_arr_full = np.array(
        [int(r) if r is not None else -1 for r in rock_flags], dtype=int
    )
    default_well = fzi_wells[0] if fzi_wells else "Project"
    if len(plug_records) < 3 and not allowed_zones_set:
        for rf_int in reservoir_flags:
            mask_rf = (
                (rf_arr_full == rf_int)
                & np.isfinite(phit_arr)
                & np.isfinite(perm_arr)
                & (phit_arr > 0)
                & (perm_arr > 0)
            )
            p_med = (
                float(np.nanmedian(phit_arr[mask_rf]))
                if np.any(mask_rf)
                else max(0.24 - 0.04 * (rf_int - 1), 0.08)
            )
            k_med = (
                float(np.nanmedian(perm_arr[mask_rf]))
                if np.any(mask_rf)
                else max(250.0 / (4.0 ** (rf_int - 1)), 1.0)
            )
            for p_idx, mult in enumerate((0.75, 1.0, 1.30)):
                p_plug = float(np.clip(p_med * (0.92 + 0.08 * p_idx), 0.05, 0.36))
                k_plug = float(max(k_med * mult, 0.05))
                rqi_ratio = math.sqrt(k_plug / p_plug)
                swirr_true = float(
                    np.clip(
                        0.28 * (rqi_ratio**-0.32) * (1.0 + 0.04 * (p_idx - 1)),
                        0.04,
                        0.65,
                    )
                )
                pc_grid = [2.0, 5.0, 12.0, 25.0, 45.0, 75.0, 120.0]
                sw_grid = [
                    round(
                        float(
                            np.clip(
                                swirr_true
                                + (1.0 - swirr_true) * ((pc_v / 1.5) ** -0.42),
                                swirr_true,
                                0.99,
                            )
                        ),
                        4,
                    )
                    for pc_v in pc_grid
                ]
                sname_syn = f"SYN_RT{rf_int}_{p_idx + 1}"
                syn_pid = f"{default_well}::{sname_syn}"
                eff_syn_rt = int((plug_rt_overrides or {}).get(syn_pid, rf_int))
                plug_records.append(
                    {
                        "plug_id": syn_pid,
                        "well": str(default_well),
                        "sample": sname_syn,
                        "depth": round(1500.0 + rf_int * 25.0 + p_idx * 3.5, 2),
                        "zone": "Unknown",
                        "rt": eff_syn_rt,
                        "auto_rt": int(rf_int),
                        "cpore": round(p_plug, 4),
                        "cperm": round(k_plug, 4),
                        "experiment_type": "reservoir",
                        "fluid_system": "reservoir",
                        "ift_lab": round(float(ift), 2),
                        "theta_lab": round(float(theta), 2),
                        "pc_domain": str(pc_domain or "lab").strip().lower(),
                        "pc_curve": pc_grid,
                        "pc_lab_curve": pc_grid,
                        "pc_res_curve": pc_grid,
                        "sw_curve": sw_grid,
                    }
                )

    return plug_records


@router.post(
    "/swirr/fit",
    summary="Extract SCAL plug reference Swirr and fit multi-well Swirr correlations (RQI, Semi-Log k, or Timur)",
)
def workspace_swirr_fit(
    project_id: int, req: WorkspaceSwirrFitRequest
) -> Dict[str, Any]:
    """Extract SCAL plug Swirr at reference Pc and fit global or per-rock-type correlation coefficients."""
    try:
        extraction_mode = (
            str(req.extraction_mode or req.extractionMode or "cutoff_pc")
            .strip()
            .lower()
        )
        if extraction_mode not in ("cutoff_pc", "interp_pc"):
            extraction_mode = "cutoff_pc"

        ref_pc = float(
            req.reference_pc_psi
            if req.reference_pc_psi is not None
            else (req.referencePcPsi if req.referencePcPsi is not None else 50.0)
        )
        pc_domain = str(req.pc_domain or req.pcDomain or "lab").strip().lower()
        if pc_domain not in ("lab", "reservoir"):
            pc_domain = "lab"
        equation_type = (
            str(req.equation_type or req.equationType or "rqi_power").strip().lower()
        )
        if equation_type not in ("rqi_power", "semilog_k", "timur"):
            equation_type = "rqi_power"

        fit_scope = str(req.fit_scope or req.fitScope or "global").strip().lower()
        if fit_scope not in ("global", "per_rt"):
            fit_scope = "global"

        swirr_min = float(
            req.swirr_min
            if req.swirr_min is not None
            else (req.swirrMin if req.swirrMin is not None else 0.03)
        )
        swirr_max = float(
            req.swirr_max
            if req.swirr_max is not None
            else (req.swirrMax if req.swirrMax is not None else 0.85)
        )
        if swirr_max <= swirr_min:
            swirr_max = min(0.99, swirr_min + 0.20)

        excl_raw = (
            req.excluded_plug_ids
            if req.excluded_plug_ids is not None
            else (req.excludedPlugIds or [])
        )
        excluded_set = set()
        for x in excl_raw:
            x_s = str(x).strip()
            if x_s:
                if "::" not in x_s and ":" in x_s:
                    excluded_set.add(x_s.replace(":", "::", 1))
                else:
                    excluded_set.add(x_s)

        raw_rt_ov = (
            req.plug_rt_overrides
            if req.plug_rt_overrides is not None
            else (req.plugRtOverrides or {})
        )
        norm_rt_ov: Dict[str, int] = {}
        for k_ov, v_ov in (raw_rt_ov or {}).items():
            nk = _normalize_scal_id_key(k_ov)
            try:
                rv = int(v_ov)
                if nk and rv >= 1:
                    norm_rt_ov[nk] = rv
            except (TypeError, ValueError):
                pass

        raw_fl_ov = (
            req.plug_fluid_overrides
            if req.plug_fluid_overrides is not None
            else (req.plugFluidOverrides or {})
        )
        norm_fl_ov: Dict[str, str] = {}
        for k_ov, v_ov in (raw_fl_ov or {}).items():
            nk = _normalize_scal_id_key(k_ov)
            sv = str(v_ov or "").strip().lower()
            if nk and sv in ("micp", "air_brine", "lab_oil_brine", "reservoir"):
                norm_fl_ov[nk] = sv

        # Normalise per-system lab IFT/theta overrides
        raw_lab_ov = (
            req.fluid_lab_overrides
            if req.fluid_lab_overrides is not None
            else (req.fluidLabOverrides or {})
        )
        _valid_sys = {"micp", "air_brine", "lab_oil_brine", "reservoir"}
        norm_lab_ov: Dict[str, Dict[str, float]] = {}
        for sys_k, sys_v in (raw_lab_ov or {}).items():
            sk = str(sys_k or "").strip().lower()
            if sk in _valid_sys and isinstance(sys_v, dict):
                entry: Dict[str, float] = {}
                if "ift_lab" in sys_v and sys_v["ift_lab"] is not None:
                    try:
                        entry["ift_lab"] = float(sys_v["ift_lab"])
                    except (TypeError, ValueError):
                        pass
                if "theta_lab" in sys_v and sys_v["theta_lab"] is not None:
                    try:
                        entry["theta_lab"] = float(sys_v["theta_lab"])
                    except (TypeError, ValueError):
                        pass
                if entry:
                    norm_lab_ov[sk] = entry

        cutoffs_list = sorted(
            float(c) for c in (req.cutoffs or [0.5, 1.2, 2.5, 5.0]) if c is not None
        )
        raw_plugs = _extract_project_scal_plugs_for_swirr(
            project_id,
            well_names=req.well_names,
            drt_method=req.drt_method,
            cutoffs=req.cutoffs,
            ift=req.ift,
            theta=req.theta,
            zones=req.zones,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            pc_domain=pc_domain,
            plug_rt_overrides=norm_rt_ov,
            plug_fluid_overrides=norm_fl_ov,
            fluid_lab_overrides=norm_lab_ov or None,
        )

        plug_rows: List[Dict[str, Any]] = []
        for p in raw_plugs:
            pc_arr = np.asarray(p["pc_curve"], dtype=float)
            sw_arr = np.asarray(p["sw_curve"], dtype=float)
            ext_swirr, valid_pc, max_pc, sw_at_max = _extract_plug_swirr_at_ref_pc(
                pc_arr, sw_arr, extraction_mode, ref_pc
            )
            cpore = float(p["cpore"])
            cperm = float(p["cperm"])
            rqi_ratio = math.sqrt(cperm / max(0.001, cpore))
            rqi_um = 0.0314 * rqi_ratio
            phiz = cpore / max(1e-4, 1.0 - cpore)
            fzi_um = rqi_um / max(1e-6, phiz)
            pid = str(p["plug_id"])
            is_excl = pid in excluded_set or pid.replace("::", ":", 1) in excluded_set
            is_incl = bool(valid_pc and not is_excl)

            plug_rows.append(
                {
                    **p,
                    "rqi_ratio": round(rqi_ratio, 4),
                    "rqi": round(rqi_um, 4),
                    "fzi": round(fzi_um, 3),
                    "max_pc": round(max_pc, 2),
                    "sw_at_max_pc": round(sw_at_max, 4),
                    "extracted_swirr": round(ext_swirr, 4),
                    "valid_pc": valid_pc,
                    "excluded": is_excl,
                    "included": is_incl,
                }
            )

        # Fit global and per-RT rules on included plugs
        incl_plugs = [p for p in plug_rows if p["included"]]
        if not incl_plugs:
            # Fallback to all non-excluded plugs if cutoff filtered everything out
            incl_plugs = [p for p in plug_rows if not p["excluded"]] or plug_rows

        def _fit_subset(subset: List[Dict[str, Any]], scope_key: str) -> Dict[str, Any]:
            if (
                not req.auto_fit
                and isinstance(req.rules, dict)
                and scope_key in req.rules
                and isinstance(req.rules[scope_key], dict)
            ):
                man = req.rules[scope_key]
                a_m = float(man.get("a", 0.28))
                b_m = float(man.get("b", 0.35))
                c_m = (
                    float(man.get("c", 0.50))
                    if (equation_type == "timur" and man.get("c") is not None)
                    else (0.50 if equation_type == "timur" else None)
                )
                if not subset:
                    return {
                        "scope": scope_key,
                        "a": round(a_m, 4),
                        "b": round(b_m, 4),
                        "c": round(c_m, 4) if c_m is not None else None,
                        "r2": 0.0,
                        "rmse": 0.0,
                        "count": 0,
                    }
                phi_s = np.array([float(x["cpore"]) for x in subset], dtype=float)
                k_s = np.array([float(x["cperm"]) for x in subset], dtype=float)
                sw_s = np.array(
                    [float(x["extracted_swirr"]) for x in subset], dtype=float
                )
                if equation_type == "semilog_k":
                    pred_s = np.asarray(
                        swirr_semilog_k(k_s, a_m, b_m, swirr_min, swirr_max),
                        dtype=float,
                    )
                elif equation_type == "timur":
                    pred_s = np.asarray(
                        swirr_timur(
                            phi_s, k_s, a_m, b_m, c_m or 0.5, swirr_min, swirr_max
                        ),
                        dtype=float,
                    )
                else:
                    pred_s = np.asarray(
                        swirr_rqi(phi_s, k_s, a_m, b_m, swirr_min, swirr_max),
                        dtype=float,
                    )
                res = sw_s - pred_s
                rmse_v = float(np.sqrt(np.mean(res**2)))
                ss_res = float(np.sum(res**2))
                ss_tot = float(np.sum((sw_s - np.mean(sw_s)) ** 2))
                r2_v = (
                    max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-12 else 0.0
                )
                return {
                    "scope": scope_key,
                    "a": round(a_m, 4),
                    "b": round(b_m, 4),
                    "c": round(c_m, 4) if c_m is not None else None,
                    "r2": round(r2_v, 4),
                    "rmse": round(rmse_v, 4),
                    "count": len(subset),
                }

            phi_s = [float(x["cpore"]) for x in subset]
            k_s = [float(x["cperm"]) for x in subset]
            sw_s = [float(x["extracted_swirr"]) for x in subset]
            fit_res = fit_swirr_correlation(
                phi_s,
                k_s,
                sw_s,
                equation_type=equation_type,
                swirr_min=swirr_min,
                swirr_max=swirr_max,
            )
            return {
                "scope": scope_key,
                **fit_res,
            }

        rules_out: Dict[str, Dict[str, Any]] = {}
        global_rule = _fit_subset(incl_plugs, "global")
        rules_out["global"] = global_rule

        # Ensure all rock types defined by cutoffs are included even if zero plugs fall into them
        cutoff_rts = set(range(1, len(cutoffs_list) + 2))
        plug_rts = {int(p["rt"]) for p in plug_rows if p.get("rt") is not None}
        all_rts = sorted(cutoff_rts | plug_rts)
        for rt_val in all_rts:
            rt_key = str(rt_val)
            rt_subset = [p for p in incl_plugs if int(p["rt"]) == rt_val]
            if len(rt_subset) >= 1:
                rules_out[rt_key] = _fit_subset(rt_subset, rt_key)
            elif (
                isinstance(req.rules, dict)
                and rt_key in req.rules
                and isinstance(req.rules[rt_key], dict)
            ):
                rules_out[rt_key] = _fit_subset(rt_subset, rt_key)
            else:
                rules_out[rt_key] = {
                    **global_rule,
                    "scope": rt_key,
                    "count": 0,
                    "r2": None,
                    "rmse": None,
                    "is_fallback": True,
                }

        cfg_eval = {
            "extractionMode": extraction_mode,
            "pcDomain": pc_domain,
            "referencePcPsi": ref_pc,
            "equationType": equation_type,
            "fitScope": fit_scope,
            "swirrMin": swirr_min,
            "swirrMax": swirr_max,
            "rules": rules_out,
            "excludedPlugIds": sorted(excluded_set),
            "plugRtOverrides": norm_rt_ov,
            "plugFluidOverrides": norm_fl_ov,
        }

        for p in plug_rows:
            mod_swirr = _eval_swirr_scalar_from_config(
                p["cpore"], p["cperm"], p["rt"], cfg_eval
            )
            p["modeled_swirr"] = round(float(mod_swirr), 4)
            p["residual"] = round(float(p["extracted_swirr"]) - float(mod_swirr), 4)

        valid_count = sum(1 for p in plug_rows if p["valid_pc"])
        incl_count = sum(1 for p in plug_rows if p["included"])

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "config": cfg_eval,
                "rules": rules_out,
                "plugs": plug_rows,
                "valid_plug_count": valid_count,
                "included_plug_count": incl_count,
                "total_plug_count": len(plug_rows),
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Swirr correlation fit failed: {e}"
        ) from e


@router.post(
    "/swirr/apply",
    summary="Apply fitted Swirr correlation model to well logs across project wells and compute SWIRR curve",
)
def workspace_swirr_apply(
    project_id: int, req: WorkspaceSwirrApplyRequest
) -> Dict[str, Any]:
    """Evaluate continuous SWIRR curve across project wells from porosity, permeability, and rock type logs."""
    try:
        cfg = dict(req.config or {})
        eq = (
            str(cfg.get("equationType") or cfg.get("equation_type") or "rqi_power")
            .strip()
            .lower()
        )
        scope = (
            str(cfg.get("fitScope") or cfg.get("fit_scope") or "global").strip().lower()
        )
        s_min = float(cfg.get("swirrMin") or cfg.get("swirr_min") or 0.03)
        s_max = float(cfg.get("swirrMax") or cfg.get("swirr_max") or 0.85)
        rules = cfg.get("rules") or {}

        well_dfs = _load_multi_well_dfs(project_id, well_names=req.well_names)
        if not well_dfs:
            raise ValueError("No wells found in project to apply SWIRR.")

        phie_pref = str(req.phie_col or "PHIT").strip().upper()
        perm_pref = str(req.perm_col or "PERM_TRANS").strip().upper()
        rt_pref = str(req.rt_col or "ROCK_FLAG").strip().upper()
        cutoffs_list = sorted(float(c) for c in (req.cutoffs or [0.5, 1.2, 2.5, 5.0]))

        out_well_names: List[str] = []
        out_depths: List[float] = []
        out_phit: List[Optional[float]] = []
        out_perm: List[Optional[float]] = []
        out_rock_flags: List[Optional[int]] = []
        out_swirr: List[Optional[float]] = []
        well_summaries: List[Dict[str, Any]] = []
        saved_wells = 0

        for w_df in well_dfs:
            if w_df.empty or "DEPTH" not in w_df.columns:
                continue
            wn = str(w_df["WELL_NAME"].iloc[0])
            w_sorted = w_df.sort_values("DEPTH").reset_index(drop=True)
            d_s = pd.to_numeric(w_sorted["DEPTH"], errors="coerce")

            # Resolve porosity column
            p_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
            p_candidates = [phie_pref] + [
                c
                for c in ("PHIE", "PHIT", "POROSITY", "POR", "CPORE")
                if c != phie_pref
            ]
            for pcol in p_candidates:
                if pcol in w_sorted.columns:
                    ps = pd.to_numeric(w_sorted[pcol], errors="coerce")
                    ps = ps.where(ps > 0, np.nan)
                    if ps.notna().any() and float(ps.median()) > 1.0:
                        ps = ps / 100.0
                    p_s = p_s.combine_first(ps)

            # Resolve permeability column
            k_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
            k_candidates = [perm_pref] + [
                c
                for c in ("PERM_TRANS", "PERM", "KLOGH", "PERMEABILITY", "K", "CPERM")
                if c != perm_pref
            ]
            for kcol in k_candidates:
                if kcol in w_sorted.columns:
                    ks = pd.to_numeric(w_sorted[kcol], errors="coerce")
                    ks = ks.where(ks > 0, np.nan)
                    k_s = k_s.combine_first(ks)

            # Resolve rock type column
            rf_s = pd.Series(np.nan, index=w_sorted.index, dtype=float)
            rt_candidates = [rt_pref] + [
                c
                for c in ("ROCK_FLAG", "ROCK_FLAG_ML", "ROCK_FLAG_CUTOFF", "DRT")
                if c != rt_pref
            ]
            for rcol in rt_candidates:
                if rcol in w_sorted.columns:
                    rs = pd.to_numeric(w_sorted[rcol], errors="coerce")
                    rs = rs.where(rs >= 1, np.nan)
                    rf_s = rf_s.combine_first(rs)

            need_rf = rf_s.isna() & (p_s > 0) & (p_s < 1.0) & (k_s > 0)
            if need_rf.any():
                ind_v, hib_w, _ = _eval_drt_indicator_scalar_or_array(
                    p_s[need_rf].to_numpy(dtype=float),
                    k_s[need_rf].to_numpy(dtype=float),
                    req.drt_method,
                )
                rf_calc = rock_typing(
                    ind_v, cut_offs=cutoffs_list, higher_is_better=hib_w
                )
                rf_s.loc[need_rf] = pd.Series(
                    np.asarray(rf_calc, dtype=float), index=w_sorted.index[need_rf]
                ).where(lambda s: s >= 1, np.nan)

            phi_arr = p_s.to_numpy(dtype=float)
            k_arr = k_s.to_numpy(dtype=float)
            rf_arr = rf_s.to_numpy(dtype=float)

            # Evaluate global rule as baseline array
            g_rule = (
                rules.get("global")
                or (next(iter(rules.values()), None) if rules else None)
                or {}
            )
            a_g = float(g_rule.get("a", 0.28))
            b_g = float(g_rule.get("b", 0.35))
            c_g = float(g_rule.get("c", 0.50)) if g_rule.get("c") is not None else 0.50

            if eq == "semilog_k":
                swirr_arr = np.asarray(
                    swirr_semilog_k(
                        k_arr, a=a_g, b=b_g, swirr_min=s_min, swirr_max=s_max
                    ),
                    dtype=float,
                )
            elif eq == "timur":
                swirr_arr = np.asarray(
                    swirr_timur(
                        phi_arr,
                        k_arr,
                        a=a_g,
                        b=b_g,
                        c=c_g,
                        swirr_min=s_min,
                        swirr_max=s_max,
                    ),
                    dtype=float,
                )
            else:
                swirr_arr = np.asarray(
                    swirr_rqi(
                        phi_arr, k_arr, a=a_g, b=b_g, swirr_min=s_min, swirr_max=s_max
                    ),
                    dtype=float,
                )

            if scope == "per_rt" and isinstance(rules, dict):
                for rk, r_dict in rules.items():
                    if rk == "global" or not isinstance(r_dict, dict):
                        continue
                    try:
                        rt_int = int(rk)
                    except ValueError:
                        continue
                    rt_mask = np.isfinite(rf_arr) & (
                        np.round(rf_arr).astype(int) == rt_int
                    )
                    if not np.any(rt_mask):
                        continue
                    a_r = float(r_dict.get("a", a_g))
                    b_r = float(r_dict.get("b", b_g))
                    c_r = (
                        float(r_dict.get("c", c_g))
                        if r_dict.get("c") is not None
                        else c_g
                    )
                    if eq == "semilog_k":
                        sub_vals = swirr_semilog_k(
                            k_arr[rt_mask],
                            a=a_r,
                            b=b_r,
                            swirr_min=s_min,
                            swirr_max=s_max,
                        )
                    elif eq == "timur":
                        sub_vals = swirr_timur(
                            phi_arr[rt_mask],
                            k_arr[rt_mask],
                            a=a_r,
                            b=b_r,
                            c=c_r,
                            swirr_min=s_min,
                            swirr_max=s_max,
                        )
                    else:
                        sub_vals = swirr_rqi(
                            phi_arr[rt_mask],
                            k_arr[rt_mask],
                            a=a_r,
                            b=b_r,
                            swirr_min=s_min,
                            swirr_max=s_max,
                        )
                    swirr_arr[rt_mask] = np.asarray(sub_vals, dtype=float)

            sub_df = pd.DataFrame(
                {
                    "DEPTH": d_s,
                    "SWIRR": pd.Series(
                        swirr_arr, index=w_sorted.index, dtype=float
                    ).round(5),
                }
            ).dropna(subset=["DEPTH"])

            if req.save:
                _save_curves_to_well(project_id, wn, sub_df)
                saved_wells += 1
            else:
                _update_in_memory_well_cache(project_id, wn, sub_df)

            # Swirr correlation config is persisted once at project level
            # (`/module_params`), not duplicated into every well's config.

            valid_sw = swirr_arr[np.isfinite(swirr_arr)]
            well_summaries.append(
                {
                    "well_name": wn,
                    "count": int(len(valid_sw)),
                    "mean_swirr": round(float(np.mean(valid_sw)), 4)
                    if len(valid_sw) > 0
                    else None,
                    "min_swirr": round(float(np.min(valid_sw)), 4)
                    if len(valid_sw) > 0
                    else None,
                    "max_swirr": round(float(np.max(valid_sw)), 4)
                    if len(valid_sw) > 0
                    else None,
                }
            )

            for d_v, p_v, k_v, rf_v, sw_v in zip(
                d_s.tolist(),
                phi_arr.tolist(),
                k_arr.tolist(),
                rf_arr.tolist(),
                swirr_arr.tolist(),
                strict=False,
            ):
                if d_v is None or pd.isna(d_v) or not math.isfinite(float(d_v)):
                    continue
                if sw_v is None or pd.isna(sw_v) or not math.isfinite(float(sw_v)):
                    continue
                out_well_names.append(wn)
                out_depths.append(round(float(d_v), 4))
                out_phit.append(
                    round(float(p_v), 5)
                    if (p_v is not None and math.isfinite(float(p_v)))
                    else None
                )
                out_perm.append(
                    round(float(k_v), 5)
                    if (k_v is not None and math.isfinite(float(k_v)))
                    else None
                )
                out_rock_flags.append(
                    int(round(float(rf_v)))
                    if (rf_v is not None and math.isfinite(float(rf_v)))
                    else None
                )
                out_swirr.append(round(float(sw_v), 5))

        all_valid = [x for x in out_swirr if x is not None]
        return _sanitize_for_json(
            {
                "project_id": project_id,
                "saved": req.save,
                "saved_wells": saved_wells,
                "mean_swirr": round(float(np.mean(all_valid)), 4)
                if all_valid
                else None,
                "min_swirr": round(float(np.min(all_valid)), 4) if all_valid else None,
                "max_swirr": round(float(np.max(all_valid)), 4) if all_valid else None,
                "well_summaries": well_summaries,
                "data": {
                    "well_names": out_well_names,
                    "depths": out_depths,
                    "phit": out_phit,
                    "perm": out_perm,
                    "rock_flags": out_rock_flags,
                    "swirr": out_swirr,
                },
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Swirr application failed: {e}"
        ) from e


def _calc_dist_summary(
    arr: np.ndarray,
    param: str,
    label: str,
    unit: str,
    dist_type: str = "Truncated Normal",
) -> Dict[str, Any]:
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {}
    p90 = float(np.percentile(arr, 10.0))
    p50 = float(np.percentile(arr, 50.0))
    p10 = float(np.percentile(arr, 90.0))
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    counts, bin_edges = np.histogram(arr, bins=20)
    hist = [
        {
            "bin_start": round(float(bin_edges[i]), 4),
            "bin_end": round(float(bin_edges[i + 1]), 4),
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]
    return {
        "param": param,
        "label": label,
        "unit": unit,
        "dist_type": dist_type,
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "min": round(min_val, 4),
        "max": round(max_val, 4),
        "p90": round(p90, 4),
        "p50": round(p50, 4),
        "p10": round(p10, 4),
        "histogram": hist,
    }


@router.post(
    "/multi_well_volumetrics/cutoffs_sensitivity",
    summary="Run empirical cutoffs sensitivity analysis (Vsh, Phi, Sw vs HCPV & Net Pay) across project wells",
)
def workspace_multi_well_cutoffs_sensitivity(
    project_id: int, req: WorkspaceMultiWellCutoffsSensitivityRequest
) -> Dict[str, Any]:
    """Perform cutoffs sensitivity analysis across multi-well evaluated logs using PRMS HCPV recovery percentiles."""
    try:
        well_dfs = _load_multi_well_dfs(
            project_id,
            well_names=req.well_names,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
        )
        if not well_dfs:
            raise ValueError("No wells found or selected in project.")

        merged_df = pd.concat(well_dfs, ignore_index=True)
        from quick_pp.ressum import cutoffs_analysis

        sens = cutoffs_analysis(
            merged_df,
            percentile=req.percentile,
            plot=False,
            return_dict=True,
        )
        return _sanitize_for_json(sens)
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"Failed cutoffs sensitivity analysis: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Cutoffs sensitivity analysis failed: {e}"
        ) from e


@router.post(
    "/multi_well_volumetrics",
    summary="Run multi-well volumetric assessment and Latin Hypercube Monte Carlo uncertainty across project wells",
)
@router.post(
    "/volumetrics",
    summary="Run multi-well volumetric assessment (alias)",
)
def workspace_multi_well_volumetrics(
    project_id: int, req: WorkspaceMultiWellVolumetricsRequest
) -> Dict[str, Any]:
    """Calculate multi-well reservoir summary aggregation, fluid contact partitioning, and Latin Hypercube probabilistic STOIIP/GIIP volumes."""
    try:
        well_dfs = _load_multi_well_dfs(
            project_id,
            well_names=req.well_names,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
        )
        if not well_dfs:
            raise ValueError(
                "No wells with valid data found for volumetric evaluation."
            )

        vsh_cut = float(req.cut_offs.get("VSHALE", 0.40))
        phi_cut = float(req.cut_offs.get("PHIT", 0.05))
        sw_cut = float(req.cut_offs.get("SWT", req.cut_offs.get("SWE", 0.80)))
        cutoffs_dict = {"VSHALE": vsh_cut, "PHIT": phi_cut, "SWT": sw_cut}

        # 0. Load SHF parameters, module_params, and well fluid contacts to inherit Step 5 SHF & FPT contacts
        anc_data: Dict[str, Any] = {}
        shf_mp_params: Dict[str, Any] = {}
        shf_mp_fits: Dict[str, Any] = {}
        well_contacts_map: Dict[str, Dict[str, float]] = {}
        try:
            with get_db() as session:
                proj_inst = db_objects.Project.load(session, project_id=project_id)
                anc_data = (
                    proj_inst.get_project_ancillary_data()
                    if hasattr(proj_inst, "get_project_ancillary_data")
                    else {}
                )
                if not isinstance(anc_data, dict):
                    anc_data = {}

                # Query database fluid contacts across project wells
                try:
                    all_wns = proj_inst.get_well_names()
                    for wn_item in all_wns:
                        try:
                            w_obj = proj_inst.get_well(wn_item)
                            fc_df = w_obj.get_fluid_contacts()
                            if isinstance(fc_df, pd.DataFrame) and not fc_df.empty:
                                for _, fc_row in fc_df.iterrows():
                                    c_t = (
                                        str(
                                            fc_row.get("contact_type")
                                            or fc_row.get("name")
                                            or ""
                                        )
                                        .strip()
                                        .upper()
                                    )
                                    c_d = fc_row.get("depth")
                                    c_z = str(fc_row.get("zone") or "").strip()
                                    if c_t and c_d is not None and pd.notna(c_d):
                                        well_contacts_map.setdefault(wn_item, {})[
                                            c_t
                                        ] = float(c_d)
                                        if c_z:
                                            well_contacts_map.setdefault(c_z, {})[
                                                c_t
                                            ] = float(c_d)
                        except Exception:
                            continue
                except Exception:
                    pass
        except Exception:
            pass

        # Load saved project module_params (where Step 5 SHF saves fwl, fwlByZone, fluidSystem, fits)
        try:
            mp_all, _ = _load_project_module_params(project_id)
            shf_mp_dict = mp_all.get("shf") if isinstance(mp_all, dict) else {}
            if isinstance(shf_mp_dict, dict) and shf_mp_dict:
                # Look for matching zone entry or 'ALL' or first available entry
                entry_candidates = []
                if req.zones:
                    for zk in req.zones:
                        entry_candidates.append(zk)
                        entry_candidates.append(f"zone:{zk}")
                entry_candidates.extend(["all", "ALL", "default"])
                chosen_entry = None
                for cand in entry_candidates:
                    if cand in shf_mp_dict:
                        chosen_entry = shf_mp_dict[cand]
                        break
                if not chosen_entry and shf_mp_dict:
                    chosen_entry = next(iter(shf_mp_dict.values()))
                if isinstance(chosen_entry, dict):
                    ep = chosen_entry.get("params") or {}
                    if isinstance(ep, dict):
                        shf_mp_params = ep.get("shfParams") or {}
                        shf_mp_fits = ep.get("fits") or chosen_entry.get("fits") or {}
        except Exception:
            pass

        # Combine SHF parameters prioritizing request payload, then saved module_params, then ancillary
        req_shf = req.shf_params or {}
        shf_anc = anc_data.get("shf_params") or {}
        shf_module_anc = anc_data.get("shf") or {}

        shf_global_fwl = (
            req_shf.get("fwl")
            if req_shf.get("fwl") is not None
            else (
                shf_mp_params.get("fwl")
                if shf_mp_params.get("fwl") is not None
                else shf_anc.get("fwl")
            )
        )
        if shf_global_fwl is not None:
            shf_global_fwl = float(shf_global_fwl)

        shf_zonal_fwl: Dict[str, float] = {}
        for z_src in (
            shf_anc.get("fwlByZone"),
            shf_mp_params.get("fwlByZone"),
            req_shf.get("fwl_by_zone"),
        ):
            if isinstance(z_src, dict):
                for zk, zv in z_src.items():
                    if zv is not None and pd.notna(zv):
                        try:
                            shf_zonal_fwl[str(zk).strip()] = float(zv)
                        except (ValueError, TypeError):
                            pass

        shf_fluid_system = (
            req_shf.get("fluid_system")
            or shf_mp_params.get("fluidSystem")
            or shf_anc.get("fluid_system")
            or (
                "gas"
                if req.reservoir_type == "gas_only"
                else ("oil" if req.reservoir_type == "oil_only" else "auto")
            )
        )

        shf_fits_anc = (
            req_shf.get("fits")
            or shf_mp_fits
            or shf_anc.get("fits")
            or (shf_module_anc.get("fits") if isinstance(shf_module_anc, dict) else {})
            or {}
        )
        shf_a_default = 0.35
        shf_b_default = -0.45
        shf_swirr_default = 0.12
        shf_ift_default = float(
            req_shf.get("ift") or shf_mp_params.get("ift") or shf_anc.get("ift", 30.0)
        )
        shf_theta_default = float(
            req_shf.get("theta")
            or shf_mp_params.get("theta")
            or shf_anc.get("theta", 30.0)
        )
        shf_gw_default = float(
            req_shf.get("gw") or shf_mp_params.get("gw") or shf_anc.get("gw", 1.05)
        )
        shf_ghc_default = float(
            req_shf.get("ghc")
            or shf_mp_params.get("ghc")
            or shf_anc.get("ghc", 0.80 if req.compute_oil else 0.20)
        )

        if isinstance(shf_fits_anc, dict) and shf_fits_anc:
            first_fit = next(iter(shf_fits_anc.values()), {})
            if isinstance(first_fit, dict):
                shf_a_default = float(first_fit.get("a", shf_a_default))
                shf_b_default = float(first_fit.get("b", shf_b_default))
        if req_shf.get("a") is not None:
            shf_a_default = float(req_shf["a"])
        if req_shf.get("b") is not None:
            shf_b_default = float(req_shf["b"])
        if req_shf.get("swirr") is not None:
            shf_swirr_default = float(req_shf["swirr"])
        elif shf_anc.get("swirr") is not None:
            shf_swirr_default = float(shf_anc["swirr"])
        elif shf_anc.get("swirr_params", {}).get("mean_swirr") is not None:
            shf_swirr_default = float(shf_anc["swirr_params"]["mean_swirr"])

        # Inherited database fluid contacts
        contacts_anc_raw = anc_data.get("fluid_contacts")
        inherited_contacts: Dict[str, float] = {}
        if isinstance(contacts_anc_raw, list):
            for c in contacts_anc_raw:
                if isinstance(c, dict):
                    c_name = str(c.get("name") or c.get("type") or "").strip().upper()
                    c_tvd = c.get("tvd") if c.get("tvd") is not None else c.get("depth")
                    if c_name and c_tvd is not None and pd.notna(c_tvd):
                        inherited_contacts[c_name] = float(c_tvd)
        elif isinstance(contacts_anc_raw, pd.DataFrame) and not contacts_anc_raw.empty:
            for _, c_row in contacts_anc_raw.iterrows():
                c_name = (
                    str(c_row.get("name") or c_row.get("type") or "").strip().upper()
                )
                c_tvd = c_row.get("tvd", c_row.get("depth"))
                if c_name and c_tvd is not None and pd.notna(c_tvd):
                    inherited_contacts[c_name] = float(c_tvd)

        # Merge well-level database contacts into inherited_contacts if not present
        for _, w_c_dict in well_contacts_map.items():
            for c_k, c_v in w_c_dict.items():
                if c_k not in inherited_contacts:
                    inherited_contacts[c_k] = c_v

        def _align_contact_depth(
            c_val: Optional[float], ref_arr: np.ndarray
        ) -> Optional[float]:
            """Ensure contact TVDSS sign matches the depth array sign (subsea negative vs absolute positive)."""
            if c_val is None or len(ref_arr) == 0:
                return c_val
            med = float(np.median(ref_arr))
            if med > 0 and c_val < 0:
                return abs(c_val)
            elif med < 0 and c_val > 0:
                return -abs(c_val)
            return c_val

        def _get_zone_contacts(z_n: str) -> Dict[str, Optional[float]]:
            z_override = req.contacts_by_zone.get(z_n) or {}
            if req.contact_source == "custom":
                owc_val = (
                    z_override.get("owc")
                    if z_override.get("owc") is not None
                    else req.owc
                )
                goc_val = (
                    z_override.get("goc")
                    if z_override.get("goc") is not None
                    else req.goc
                )
                gwc_val = (
                    z_override.get("gwc")
                    if z_override.get("gwc") is not None
                    else req.gwc
                )
                return {"owc": owc_val, "goc": goc_val, "gwc": gwc_val}

            # INHERIT (Step 5 SHF & FPT) MODE:
            # 1. Check zone-specific override if explicitly provided
            owc_val = z_override.get("owc")
            goc_val = z_override.get("goc")
            gwc_val = z_override.get("gwc")

            # 2. Check zonal FWL from Step 5 SHF
            z_fwl = shf_zonal_fwl.get(z_n)
            if z_fwl is None:
                z_fwl = shf_global_fwl

            # Check database contacts for this zone
            z_db = well_contacts_map.get(z_n, {})
            if z_fwl is None:
                z_fwl = z_db.get("FWL") or inherited_contacts.get("FWL")

            if goc_val is None:
                goc_val = z_db.get("GOC") or inherited_contacts.get("GOC")

            is_gas = (
                req.reservoir_type == "gas_only"
                or shf_fluid_system in ("gas", "gas_water")
                or (req.compute_gas and not req.compute_oil)
            )
            is_oil = (
                req.reservoir_type == "oil_only"
                or shf_fluid_system in ("oil", "oil_water")
                or (req.compute_oil and not req.compute_gas)
            )

            if is_gas:
                if gwc_val is None:
                    gwc_val = (
                        z_fwl
                        or z_db.get("GWC")
                        or inherited_contacts.get("GWC")
                        or z_db.get("OWC")
                        or inherited_contacts.get("OWC")
                    )
            elif is_oil:
                if owc_val is None:
                    owc_val = z_fwl or z_db.get("OWC") or inherited_contacts.get("OWC")
            else:
                # Dual / Auto regime:
                if goc_val is not None:
                    if owc_val is None:
                        owc_val = (
                            z_fwl or z_db.get("OWC") or inherited_contacts.get("OWC")
                        )
                else:
                    if owc_val is None and gwc_val is None:
                        if z_fwl is not None:
                            if req.compute_gas and not req.compute_oil:
                                gwc_val = z_fwl
                            else:
                                owc_val = z_fwl
                        elif "OWC" in inherited_contacts:
                            owc_val = inherited_contacts["OWC"]
                        elif "GWC" in inherited_contacts:
                            gwc_val = inherited_contacts["GWC"]

            return {"owc": owc_val, "goc": goc_val, "gwc": gwc_val}

        # 1. Compute per-well reservoir summary
        def _find_curve(candidates: tuple, df: pd.DataFrame) -> Optional[str]:
            for cand in candidates:
                for c in df.columns:
                    if c.strip().upper() == cand.upper():
                        if pd.to_numeric(df[c], errors="coerce").notna().any():
                            return c
            return None

        well_records: List[Dict[str, Any]] = []
        for wdf in well_dfs:
            wn = str(wdf["WELL_NAME"].iloc[0])

            # Robust depth column detection
            depth_col = next(
                (
                    c
                    for c in ("DEPTH", "DEPT", "MD")
                    if c in wdf.columns
                    and pd.to_numeric(wdf[c], errors="coerce").notna().any()
                ),
                "DEPTH",
            )
            depth = (
                pd.to_numeric(wdf[depth_col], errors="coerce")
                if depth_col in wdf.columns
                else pd.Series([], dtype=float)
            )

            # Robust TVDSS & TVD column detection
            tvdss_col = next(
                (
                    c
                    for c in ("TVDSS", "DEPT_TVDSS", "DEPTH_TVDSS", "TVD_SS")
                    if c in wdf.columns
                    and pd.to_numeric(wdf[c], errors="coerce").notna().any()
                ),
                None,
            )
            tvd_col = next(
                (
                    c
                    for c in ("TVD", "DEPT_TVD", "DEPTH_TVD")
                    if c in wdf.columns
                    and pd.to_numeric(wdf[c], errors="coerce").notna().any()
                ),
                None,
            )
            tvd = (
                pd.to_numeric(wdf[tvdss_col], errors="coerce")
                if tvdss_col is not None
                else (
                    pd.to_numeric(wdf[tvd_col], errors="coerce")
                    if tvd_col is not None
                    else depth
                )
            )

            # Robust Vclay / Vshale curve detection (picks up saved interpreted curve from Lithology step)
            vclay_candidates = (
                "VCLAY",
                "VSHALE",
                "VCL",
                "VSH",
                "VWCL",
                "VSH_GR",
                "VSHALE_COMP",
                "VCLAY_COMP",
                "VSH_STEIBER",
                "VSH_CLAVIER",
                "VSH_LARIONOV",
                "VSH_LINEAR",
            )
            vclay_col = _find_curve(vclay_candidates, wdf)
            vclay = (
                pd.to_numeric(wdf[vclay_col], errors="coerce")
                if vclay_col is not None
                else pd.Series(0.0, index=wdf.index, dtype=float)
            )

            # Robust Porosity curve detection (picks up saved interpreted curve from Porosity step)
            phi_candidates = (
                "PHIT",
                "PHIE",
                "PHIT_COMP",
                "PHIE_COMP",
                "PHIT_ND",
                "PHIT_D",
                "PHIT_S",
                "POROSITY",
                "POR",
            )
            phi_col = _find_curve(phi_candidates, wdf)
            phit = (
                pd.to_numeric(wdf[phi_col], errors="coerce")
                if phi_col is not None
                else pd.Series(np.nan, index=wdf.index, dtype=float)
            )

            # Robust Water Saturation curve detection:
            # If saturation_method == "shf", prioritize saved SHF curve from Step 5 SHF!
            if req.saturation_method == "shf":
                sw_candidates = (
                    "SHF",
                    "SW_SHF",
                    "SWT",
                    "SWE",
                    "SW",
                    "SW_ARCHIE",
                    "SW_SIMANDOUX",
                    "SW_DUAL_WATER",
                    "SW_WS",
                    "SWT_COMP",
                    "SWE_COMP",
                )
            else:
                sw_candidates = (
                    "SWT",
                    "SWE",
                    "SW",
                    "SW_ARCHIE",
                    "SW_SIMANDOUX",
                    "SW_DUAL_WATER",
                    "SW_WS",
                    "SWT_COMP",
                    "SWE_COMP",
                    "SHF",
                    "SW_SHF",
                )
            sw_col = _find_curve(sw_candidates, wdf)
            swt = (
                pd.to_numeric(wdf[sw_col], errors="coerce")
                if sw_col is not None
                else pd.Series(np.nan, index=wdf.index, dtype=float)
            )

            # Robust Permeability curve detection (honors req.perm_source so PERM_TRANS can be bypassed)
            if getattr(req, "perm_source", "auto") == "perm":
                perm_candidates = (
                    "PERM",
                    "PERM_COMP",
                    "PERM_TIMUR",
                    "PERM_COATES",
                    "KLOGH",
                    "PERMEABILITY",
                    "K",
                    "PERM_TRANS",
                    "CPERM",
                    "CORE_PERM",
                )
            else:
                perm_candidates = (
                    "PERM_TRANS",
                    "PERM",
                    "PERM_COMP",
                    "PERM_TIMUR",
                    "PERM_COATES",
                    "KLOGH",
                    "PERMEABILITY",
                    "K",
                    "CPERM",
                    "CORE_PERM",
                )
            perm_col = _find_curve(perm_candidates, wdf)
            if perm_col is not None:
                perm = pd.to_numeric(wdf[perm_col], errors="coerce")
            else:
                # Fallback: empirical poro-perm estimate so permeability is not zero
                # k = 10^(14 * phit - 1.5) bounded to [0.01, 10000.0]
                perm = (10.0 ** (14.0 * phit.fillna(0.0) - 1.5)).clip(0.01, 10000.0)

            # SHF curve detection for dedicated Sw SHF column
            shf_candidates = (
                "SHF",
                "SW_SHF",
                "SW_J",
                "SW_HEIGHT",
                "SW_LAMBDA",
            )
            shf_col = _find_curve(shf_candidates, wdf)
            shf_series = (
                pd.to_numeric(wdf[shf_col], errors="coerce")
                if shf_col is not None
                else None
            )

            # If SHF curve is not directly in well data, evaluate SHF on the fly if Step 5 params exist
            if shf_series is None and shf_global_fwl is not None:
                try:
                    zc_fwl = (
                        _get_zone_contacts("ALL").get("owc")
                        or _get_zone_contacts("ALL").get("gwc")
                        or shf_global_fwl
                    )
                    if zc_fwl is not None and len(tvd) > 0:
                        ref_fwl = _align_contact_depth(
                            zc_fwl, tvd.to_numpy(dtype=float)
                        )
                        if ref_fwl is not None:
                            h_above_fwl = np.maximum(
                                0.0, ref_fwl - tvd.to_numpy(dtype=float)
                            )
                            shf_p = req.shf_params or shf_mp_params or {}
                            shf_a_val = float(
                                getattr(req, "shf_a", 0.0)
                                or shf_p.get("a", 0.0)
                                or shf_a_default
                            )
                            shf_b_val = float(
                                getattr(req, "shf_b", 0.0)
                                or shf_p.get("b", 0.0)
                                or shf_b_default
                            )
                            if shf_a_val > 0 and shf_b_val > 0:
                                h_safe = np.maximum(h_above_fwl, 0.01)
                                sw_eval = np.where(
                                    h_above_fwl > 0,
                                    np.clip(
                                        (h_safe / shf_a_val)
                                        ** (-1.0 / max(0.01, shf_b_val)),
                                        0.02,
                                        1.0,
                                    ),
                                    1.0,
                                )
                                shf_series = pd.Series(
                                    sw_eval, index=wdf.index, dtype=float
                                )
                except Exception:
                    pass

            zones_col = next(
                (
                    c
                    for c in ("ZONES", "ZONE")
                    if c.upper() in [x.upper() for x in wdf.columns]
                ),
                None,
            )
            zones = (
                wdf[zones_col].fillna("ALL").astype(str)
                if zones_col is not None
                else pd.Series("ALL", index=wdf.index, dtype=str)
            )

            if phit.isna().all() or swt.isna().all():
                continue

            try:
                rs_df = calc_reservoir_summary(
                    depth=depth,
                    vshale=vclay.fillna(0.0),
                    phit=phit.fillna(0.0),
                    swt=swt.fillna(1.0),
                    perm=perm.fillna(0.01).clip(lower=0.001),
                    zones=zones,
                    cutoffs=cutoffs_dict,
                )
                if rs_df.empty:
                    continue

                pay_mask = (
                    (vclay.fillna(1.0) <= vsh_cut)
                    & (phit.fillna(0.0) >= phi_cut)
                    & (swt.fillna(1.0) <= sw_cut)
                )

                depth_diffs = np.abs(np.diff(depth.to_numpy()))
                sample_dz = (
                    float(np.median(depth_diffs))
                    if len(depth_diffs) > 0 and np.median(depth_diffs) > 0
                    else 0.1524
                )

                for _, row in rs_df.iterrows():
                    z_name = str(row.get("zones", row.get("ZONE", "ALL"))).strip()
                    if not z_name or z_name.lower() in ("nan", "none"):
                        continue
                    if req.zones and z_name not in req.zones:
                        continue

                    # 4 cutoff levels: ALL, ROCK (phit cut off), RES (phit + vshale cutoff), PAY (phit + vshale + swt cutoff)
                    raw_flag = str(row.get("flag", "pay")).strip().lower()
                    flag_label = {
                        "all": "ALL",
                        "rock": "ROCK",
                        "reservoir": "RES",
                        "pay": "PAY",
                    }.get(raw_flag, raw_flag.upper())

                    top_v = float(row.get("top", 0.0))
                    bot_v = float(row.get("bottom", 0.0))
                    gross_v = float(row.get("gross", 0.0))
                    net_v = float(row.get("net", 0.0))
                    ntg_v = float(row.get("ntg", 0.0))

                    # Porosity (PHIT) for this cutoff stage
                    phi_v = float(
                        row.get("av_phit")
                        if pd.notna(row.get("av_phit")) and row.get("av_phit") > 0
                        else (
                            row.get("av_phit_pay")
                            if pd.notna(row.get("av_phit_pay"))
                            and row.get("av_phit_pay") > 0
                            else 0.0
                        )
                    )
                    # Water Saturation for this cutoff stage
                    sw_v = float(
                        row.get("av_swt")
                        if pd.notna(row.get("av_swt"))
                        else (
                            row.get("av_sw_pay")
                            if pd.notna(row.get("av_sw_pay"))
                            else 1.0
                        )
                    )
                    # Geometric mean Permeability for this cutoff stage
                    perm_v = float(
                        row.get("av_perm_gm")
                        if pd.notna(row.get("av_perm_gm")) and row.get("av_perm_gm") > 0
                        else (
                            row.get("av_perm_geom_pay")
                            if pd.notna(row.get("av_perm_geom_pay"))
                            and row.get("av_perm_geom_pay") > 0
                            else (
                                row.get("av_perm_am")
                                if pd.notna(row.get("av_perm_am"))
                                and row.get("av_perm_am") > 0
                                else 0.0
                            )
                        )
                    )
                    hcpt_v = float(row.get("hcpt", net_v * phi_v * (1.0 - sw_v)))

                    # Average SHF water saturation for this flag interval (if available)
                    sw_shf_v = None
                    if shf_series is not None:
                        flag_samples_mask = zones == z_name
                        if flag_label == "ROCK":
                            flag_samples_mask = flag_samples_mask & (
                                phit.fillna(0.0) >= phi_cut
                            )
                        elif flag_label == "RES":
                            flag_samples_mask = (
                                flag_samples_mask
                                & (vclay.fillna(1.0) <= vsh_cut)
                                & (phit.fillna(0.0) >= phi_cut)
                            )
                        elif flag_label == "PAY":
                            flag_samples_mask = flag_samples_mask & pay_mask

                        z_shf = shf_series[flag_samples_mask].to_numpy(dtype=float)
                        z_phi = phit[flag_samples_mask].to_numpy(dtype=float)
                        valid_shf = (
                            np.isfinite(z_shf) & np.isfinite(z_phi) & (z_shf > 0)
                        )
                        if np.any(valid_shf):
                            pv = np.maximum(0.0, z_phi[valid_shf])
                            pv_sum = float(np.sum(pv))
                            if pv_sum > 0:
                                sw_shf_v = float(np.sum(pv * z_shf[valid_shf]) / pv_sum)
                            else:
                                sw_shf_v = float(np.mean(z_shf[valid_shf]))
                            sw_shf_v = round(min(1.0, max(0.0, sw_shf_v)), 4)

                    # Fluid contact partitioning applies to PAY interval
                    oil_pay_m = 0.0
                    gas_pay_m = 0.0

                    if flag_label == "PAY" and net_v > 0:
                        zc = _get_zone_contacts(z_name)
                        owc_d = zc.get("owc")
                        goc_d = zc.get("goc")
                        gwc_d = zc.get("gwc")

                        z_mask = (zones == z_name) & pay_mask
                        z_tvd = (
                            tvd[z_mask].to_numpy(dtype=float)
                            if z_mask.any()
                            else np.array([])
                        )

                        ref_goc = _align_contact_depth(goc_d, z_tvd)
                        ref_owc = _align_contact_depth(owc_d, z_tvd)
                        ref_gwc = _align_contact_depth(gwc_d, z_tvd)

                        oil_count = 0
                        gas_count = 0
                        if len(z_tvd) > 0:
                            for d_val in z_tvd:
                                if ref_goc is not None and d_val <= ref_goc:
                                    gas_count += 1
                                elif (
                                    ref_goc is not None
                                    and ref_owc is not None
                                    and ref_goc < d_val <= ref_owc
                                ):
                                    oil_count += 1
                                elif ref_goc is None and ref_owc is not None:
                                    if d_val <= ref_owc:
                                        oil_count += 1
                                elif ref_goc is None and ref_gwc is not None:
                                    if d_val <= ref_gwc:
                                        gas_count += 1
                                else:
                                    if req.reservoir_type == "gas_only":
                                        gas_count += 1
                                    elif req.reservoir_type == "oil_only":
                                        oil_count += 1
                                    else:
                                        if req.compute_gas and not req.compute_oil:
                                            gas_count += 1
                                        else:
                                            oil_count += 1

                        oil_pay_m = round(oil_count * sample_dz, 2)
                        gas_pay_m = round(gas_count * sample_dz, 2)

                        tot_pay_calc = oil_pay_m + gas_pay_m
                        if tot_pay_calc > 0 and abs(tot_pay_calc - net_v) > 0.05:
                            oil_pay_m = round(oil_pay_m * (net_v / tot_pay_calc), 2)
                            gas_pay_m = round(net_v - oil_pay_m, 2)

                        if oil_pay_m == 0 and gas_pay_m == 0:
                            if req.reservoir_type == "gas_only":
                                gas_pay_m = net_v
                            elif req.reservoir_type == "oil_only":
                                oil_pay_m = net_v
                            else:
                                oil_pay_m = net_v if req.compute_oil else 0.0
                                gas_pay_m = (
                                    net_v
                                    if (req.compute_gas and not req.compute_oil)
                                    else 0.0
                                )

                    well_records.append(
                        {
                            "well_name": wn,
                            "zone": z_name,
                            "flag": flag_label,
                            "top": round(top_v, 2),
                            "bottom": round(bot_v, 2),
                            "gross": round(gross_v, 2),
                            "net": round(net_v, 2),
                            "ntg": round(ntg_v, 4),
                            "net_oil_pay": oil_pay_m,
                            "net_gas_pay": gas_pay_m,
                            "phit": round(phi_v, 4),
                            "sw": round(sw_v, 4),
                            "sw_shf": sw_shf_v,
                            "perm_geom": round(perm_v, 2),
                            "hcpt": round(hcpt_v, 2),
                            # Backward compatibility aliases
                            "net_res": round(net_v, 2),
                            "ntg_res": round(ntg_v, 4),
                            "net_pay": round(net_v, 2),
                            "ntg_pay": round(ntg_v, 4),
                            "phie": round(phi_v, 4),
                            "curves_used": {
                                "vsh": vclay_col or "None",
                                "phi": phi_col or "None",
                                "sw": sw_col or "None",
                                "perm": perm_col
                                or ("Estimated (phi)" if perm_col is None else "None"),
                                "shf": shf_col
                                or (
                                    "Computed (Step 5)"
                                    if shf_series is not None
                                    else "None"
                                ),
                            },
                        }
                    )
            except Exception:
                continue

        if not well_records:
            raise ValueError(
                "No valid reservoir summary zones computed across selected wells."
            )

        # Group by zone
        zone_groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in well_records:
            z = r["zone"]
            zone_groups.setdefault(z, []).append(r)

        n_samples = max(100, min(int(req.n_samples), 50000))
        seed_base = req.seed if req.seed is not None else 42

        zonal_summaries: List[Dict[str, Any]] = []
        field_stoiip_reals = np.zeros(n_samples, dtype=float)
        field_recoil_reals = np.zeros(n_samples, dtype=float)
        field_giip_reals = np.zeros(n_samples, dtype=float)
        field_recgas_reals = np.zeros(n_samples, dtype=float)
        field_assocgas_reals = np.zeros(n_samples, dtype=float)

        all_zone_lhs_dfs: List[pd.DataFrame] = []

        def _pct(arr: np.ndarray) -> Dict[str, float]:
            s = np.sort(arr)
            p90 = float(np.percentile(s, 10.0))
            p50 = float(np.percentile(s, 50.0))
            p10 = float(np.percentile(s, 90.0))
            return {
                "p90": round(p90, 2),
                "p50": round(p50, 2),
                "p10": round(p10, 2),
                "mean": round(float(np.mean(s)), 2),
                "std": round(float(np.std(s)), 2),
            }

        labels_map = {
            "area": ("Drainage Area", "acres"),
            "thickness": ("Net Pay Thickness", "ft"),
            "grv": ("Gross Rock Volume (GRV)", "10⁶ m³"),
            "ntg": ("Net-to-Gross (NTG)", "v/v"),
            "porosity": ("Porosity (Φe)", "v/v"),
            "water_saturation": ("Water Saturation (Sw)", "v/v"),
            "bo": ("Oil FVF (Bo)", "bbl/STB"),
            "bg": ("Gas FVF (Bg)", "rcf/scf"),
            "rf_oil": ("Oil Recovery Factor", "fraction"),
            "rf_gas": ("Gas Recovery Factor", "fraction"),
        }

        zone_names = sorted(zone_groups.keys())
        for z_idx, z_name in enumerate(zone_names):
            rows = zone_groups[z_name]
            w_count = len({r["well_name"] for r in rows})

            # For volumetric Monte Carlo distributions, strictly use the PAY rows (or RES if pay is 0)
            pay_rows = [r for r in rows if r.get("flag") == "PAY"]
            if not pay_rows:
                pay_rows = [r for r in rows if r.get("flag") == "RES"] or rows

            res_rows = [r for r in rows if r.get("flag") == "RES"]

            gross_vals = [r["gross"] for r in pay_rows if r["gross"] > 0]
            net_res_vals = (
                [r["net"] for r in res_rows]
                if res_rows
                else [r["net"] for r in pay_rows]
            )
            net_pay_vals = [r["net"] for r in pay_rows]
            net_oil_pay_vals = [r.get("net_oil_pay", r["net"]) for r in pay_rows]
            net_gas_pay_vals = [r.get("net_gas_pay", 0.0) for r in pay_rows]
            phie_vals = [
                r.get("phit", r.get("phie", 0.0))
                for r in pay_rows
                if r.get("phit", r.get("phie", 0.0)) > 0
            ]
            sw_vals = [r["sw"] for r in pay_rows if r["sw"] > 0]
            perm_vals = [r["perm_geom"] for r in pay_rows if r["perm_geom"] > 0]
            hcpt_vals = [r["hcpt"] for r in pay_rows]

            mean_gross = float(np.mean(gross_vals)) if gross_vals else 0.0
            mean_net_res = float(np.mean(net_res_vals)) if net_res_vals else 0.0
            mean_net_pay = float(np.mean(net_pay_vals)) if net_pay_vals else 0.0
            mean_oil_pay = float(np.mean(net_oil_pay_vals)) if net_oil_pay_vals else 0.0
            mean_gas_pay = float(np.mean(net_gas_pay_vals)) if net_gas_pay_vals else 0.0

            ntg_res = mean_net_res / mean_gross if mean_gross > 0 else 0.0
            ntg_pay = mean_net_pay / mean_gross if mean_gross > 0 else 0.0
            mean_phie = float(np.mean(phie_vals)) if phie_vals else 0.15
            mean_sw = float(np.mean(sw_vals)) if sw_vals else 0.40
            mean_perm = float(np.mean(perm_vals)) if perm_vals else 10.0
            mean_hcpt = float(np.mean(hcpt_vals)) if hcpt_vals else 0.0

            # Regime
            if mean_oil_pay > 0 and mean_gas_pay > 0:
                regime_label = "Gas Cap + Oil Leg"
            elif mean_oil_pay > 0:
                regime_label = "Under-saturated Oil (with Solution Gas)"
            elif mean_gas_pay > 0:
                regime_label = "Gas Reservoir"
            else:
                regime_label = "Water Wet / Sub-economic"

            zc = _get_zone_contacts(z_name)

            zp = req.zone_params.get(z_name) or req.zone_params.get("ALL") or {}

            # Prepare bounds
            if req.mode == "grv":
                grv_spec = zp.get("grv") or [10.0, 120.0, 50.0, 15.0]
                ntg_mean_bound = max(
                    0.05, min(0.95, ntg_pay if ntg_pay > 0.05 else 0.50)
                )
                ntg_spec = zp.get("ntg") or [
                    max(0.02, ntg_mean_bound - 0.20),
                    min(1.0, ntg_mean_bound + 0.20),
                    ntg_mean_bound,
                    max(0.02, ntg_mean_bound * 0.15),
                ]
            else:
                area_spec = zp.get("area") or [200.0, 3000.0, 1200.0, 350.0]
                h_mean_ft = max(
                    1.0,
                    mean_net_pay * 3.28084
                    if mean_net_pay > 0
                    else mean_gross * 3.28084 * 0.5,
                )
                thick_spec = zp.get("thickness") or [
                    max(1.0, h_mean_ft * 0.6),
                    max(5.0, h_mean_ft * 1.4),
                    h_mean_ft,
                    max(1.0, h_mean_ft * 0.15),
                ]

            phi_spec = zp.get("porosity") or [
                max(0.02, mean_phie - 0.06),
                min(0.40, mean_phie + 0.06),
                mean_phie,
                max(0.01, mean_phie * 0.15),
            ]
            sw_spec = zp.get("water_saturation") or [
                max(0.05, mean_sw - 0.15),
                min(0.95, mean_sw + 0.15),
                mean_sw,
                max(0.02, mean_sw * 0.15),
            ]
            bo_spec = zp.get("bo") or [1.10, 1.45, 1.25, 0.05]
            bg_spec = zp.get("bg") or [0.0035, 0.0070, 0.0050, 0.0006]
            rs_val = float(zp.get("rs", 500.0))
            rf_oil_spec = zp.get("rf_oil") or [0.15, 0.45, 0.30, 0.06]
            rf_gas_spec = zp.get("rf_gas") or [0.50, 0.85, 0.70, 0.07]

            spec_dict: Dict[str, Any] = {
                "porosity": phi_spec,
                "water_saturation": sw_spec,
                "bo": bo_spec,
                "bg": bg_spec,
                "rf_oil": rf_oil_spec,
                "rf_gas": rf_gas_spec,
            }
            if req.mode == "grv":
                spec_dict["grv"] = grv_spec
                spec_dict["ntg"] = ntg_spec
            else:
                spec_dict["area"] = area_spec
                spec_dict["thickness"] = thick_spec

            lhs_df = sample_lhs_parameters(
                spec_dict, n_samples=n_samples, seed=seed_base + z_idx * 17
            )
            all_zone_lhs_dfs.append(lhs_df)

            poro_arr = np.clip(lhs_df["porosity"].to_numpy(dtype=float), 0.01, 0.50)
            sw_arr = np.clip(
                lhs_df["water_saturation"].to_numpy(dtype=float), 0.02, 0.98
            )

            z_shf_profile = []
            z_shf_comparison = None
            if req.saturation_method == "shf":
                well_tops = [
                    r["top"]
                    for r in rows
                    if r["top"] is not None and math.isfinite(r["top"])
                ]
                well_bottoms = [
                    r["bottom"]
                    for r in rows
                    if r["bottom"] is not None and math.isfinite(r["bottom"])
                ]
                min_top = float(np.min(well_tops)) if well_tops else -2400.0
                max_bot = (
                    float(np.max(well_bottoms)) if well_bottoms else min_top + 50.0
                )

                z_crest = (
                    float(req.crest_depth) if req.crest_depth is not None else min_top
                )
                z_fwl_mean = zc.get("owc") or zc.get("gwc") or shf_global_fwl
                if z_fwl_mean is None or pd.isna(z_fwl_mean):
                    z_fwl_mean = max_bot + 10.0
                else:
                    z_fwl_mean = float(z_fwl_mean)

                is_subsea = z_fwl_mean < 0 and z_crest < 0
                if is_subsea:
                    if z_crest > z_fwl_mean:
                        column_h = abs(z_crest - z_fwl_mean)
                    else:
                        z_crest = z_fwl_mean + 50.0
                        column_h = 50.0
                else:
                    if z_fwl_mean > z_crest:
                        column_h = z_fwl_mean - z_crest
                    else:
                        z_fwl_mean = z_crest + 50.0
                        column_h = 50.0

                column_h = max(10.0, column_h)
                fwl_sigma = max(0.5, float(req.fwl_uncertainty))

                fwl_samples = np.random.RandomState(seed_base + z_idx * 31).normal(
                    z_fwl_mean, fwl_sigma, n_samples
                )

                K_slices = 50
                xi = np.linspace(0.02, 0.98, K_slices)
                if req.hypsometry_model == "well_tracks":
                    area_weights = np.ones(K_slices)
                else:
                    area_weights = np.maximum(0.1, np.sqrt(xi))
                area_weights /= np.sum(area_weights)

                k_samples = np.maximum(
                    0.01, mean_perm * ((poro_arr / max(0.01, mean_phie)) ** 2.2)
                )

                h_columns = np.abs(fwl_samples - z_crest)
                H_matrix = np.maximum(0.0, h_columns[:, None] * (1.0 - xi[None, :]))

                conv = 1.4206
                delta_rho = max(0.05, shf_gw_default - shf_ghc_default)
                Pc_matrix = H_matrix * delta_rho * conv

                sigma_cos = max(
                    1.0, shf_ift_default * math.cos(math.radians(shf_theta_default))
                )
                sqrt_k_phi = np.sqrt(k_samples / poro_arr)[:, None]
                J_matrix = Config.LEVERETT_J_CONST * (Pc_matrix / sigma_cos) * sqrt_k_phi

                b_abs = max(0.05, abs(shf_b_default))
                a_val = max(1e-4, shf_a_default)
                with np.errstate(divide="ignore", invalid="ignore"):
                    swn_matrix = np.where(
                        (J_matrix > 1e-4) & (H_matrix > 0),
                        (a_val / np.maximum(1e-4, J_matrix)) ** (1.0 / b_abs),
                        1.0,
                    )
                swn_matrix = np.clip(swn_matrix, 0.0, 1.0)
                sw_matrix = shf_swirr_default + (1.0 - shf_swirr_default) * swn_matrix
                sw_matrix = np.clip(sw_matrix, shf_swirr_default, 1.0)

                sw_arr = np.dot(sw_matrix, area_weights)
                sw_arr = np.clip(sw_arr, 0.02, 0.98)

                p50_fwl = float(np.median(fwl_samples))
                p50_k = float(np.median(k_samples))
                p50_phi = float(np.median(poro_arr))
                p50_H = np.maximum(0.0, abs(p50_fwl - z_crest) * (1.0 - xi))
                p50_Pc = p50_H * delta_rho * conv
                p50_J = Config.LEVERETT_J_CONST * (p50_Pc / sigma_cos) * math.sqrt(p50_k / p50_phi)
                with np.errstate(divide="ignore", invalid="ignore"):
                    p50_swn = np.where(
                        (p50_J > 1e-4) & (p50_H > 0),
                        (a_val / np.maximum(1e-4, p50_J)) ** (1.0 / b_abs),
                        1.0,
                    )
                p50_sw = shf_swirr_default + (1.0 - shf_swirr_default) * np.clip(
                    p50_swn, 0.0, 1.0
                )
                p50_depths = (
                    z_crest - xi * abs(p50_fwl - z_crest)
                    if is_subsea
                    else z_crest + xi * abs(p50_fwl - z_crest)
                )

                z_shf_profile = [
                    {
                        "depth_tvd": round(float(p50_depths[k]), 2),
                        "height_above_fwl": round(float(p50_H[k]), 2),
                        "sw_shf": round(float(p50_sw[k]), 4),
                        "pc_psi": round(float(p50_Pc[k]), 2),
                        "area_fraction": round(float(area_weights[k]), 4),
                    }
                    for k in range(K_slices)
                ]

                shf_p50_sw_val = float(np.median(sw_arr))
                delta_sw = shf_p50_sw_val - mean_sw
                vol_delta_pct = (
                    ((1.0 - shf_p50_sw_val) - (1.0 - mean_sw))
                    / max(0.01, (1.0 - mean_sw))
                ) * 100.0

                z_shf_comparison = {
                    "log_mean_sw": round(mean_sw, 4),
                    "shf_p50_sw": round(shf_p50_sw_val, 4),
                    "delta_sw": round(delta_sw, 4),
                    "delta_volume_pct": round(vol_delta_pct, 1),
                    "model": "Leverett J (1D Hypsometric)",
                    "parameters": {
                        "a": round(a_val, 4),
                        "b": round(shf_b_default, 4),
                        "swirr": round(shf_swirr_default, 4),
                        "fwl_p50": round(p50_fwl, 1),
                        "crest": round(z_crest, 1),
                    },
                }

            bo_arr = np.maximum(1e-4, lhs_df["bo"].to_numpy(dtype=float))
            bg_arr = np.maximum(1e-6, lhs_df["bg"].to_numpy(dtype=float))
            rf_oil_arr = np.clip(lhs_df["rf_oil"].to_numpy(dtype=float), 0.0, 1.0)
            rf_gas_arr = np.clip(lhs_df["rf_gas"].to_numpy(dtype=float), 0.0, 1.0)

            # Fluid partition fractions
            total_pay_ref = mean_oil_pay + mean_gas_pay
            if total_pay_ref > 0:
                f_oil = mean_oil_pay / total_pay_ref
                f_gas = mean_gas_pay / total_pay_ref
            else:
                f_oil = 1.0 if req.compute_oil else 0.0
                f_gas = 1.0 if req.compute_gas else 0.0

            if req.mode == "grv":
                grv_arr = np.maximum(0.0, lhs_df["grv"].to_numpy(dtype=float))
                ntg_arr = np.clip(lhs_df["ntg"].to_numpy(dtype=float), 0.0, 1.0)
                stoiip_reals = (
                    grv_arr * f_oil * 6.28981 * ntg_arr * poro_arr * (1.0 - sw_arr)
                ) / bo_arr
                recoil_reals = stoiip_reals * rf_oil_arr
                free_giip_reals = (
                    grv_arr * f_gas * 35.3147 * ntg_arr * poro_arr * (1.0 - sw_arr)
                ) / (bg_arr * 1000.0)
            else:
                area_arr = np.maximum(0.0, lhs_df["area"].to_numpy(dtype=float))
                thick_arr = np.maximum(0.0, lhs_df["thickness"].to_numpy(dtype=float))
                h_oil_arr = thick_arr * f_oil
                stoiip_reals = (
                    7758.37 * area_arr * h_oil_arr * poro_arr * (1.0 - sw_arr) / bo_arr
                ) * 1e-6
                recoil_reals = stoiip_reals * rf_oil_arr
                h_gas_arr = thick_arr * f_gas
                free_giip_reals = (
                    43560.0 * area_arr * h_gas_arr * poro_arr * (1.0 - sw_arr) / bg_arr
                ) * 1e-9

            assocgas_reals = stoiip_reals * rs_val * 1e-3
            giip_reals = free_giip_reals + assocgas_reals
            recgas_reals = free_giip_reals * rf_gas_arr + assocgas_reals * rf_oil_arr

            # Add to field vectors
            field_stoiip_reals += stoiip_reals
            field_recoil_reals += recoil_reals
            field_giip_reals += giip_reals
            field_recgas_reals += recgas_reals
            field_assocgas_reals += assocgas_reals

            st_p = _pct(stoiip_reals)
            ro_p = _pct(recoil_reals)
            gi_p = _pct(giip_reals)
            rg_p = _pct(recgas_reals)
            ag_p = _pct(assocgas_reals)

            # Exceedance Curve (100 points)
            active_exceed_reals = stoiip_reals if st_p["p50"] > 0 else giip_reals
            sorted_st = np.sort(active_exceed_reals)
            prob_st = 1.0 - np.linspace(0, 1.0, len(sorted_st))
            step_idx = np.linspace(0, len(sorted_st) - 1, 100, dtype=int)
            exceedance_st = [
                {
                    "volume": round(float(sorted_st[i]), 2),
                    "prob": round(float(prob_st[i]), 4),
                }
                for i in step_idx
            ]

            # Histogram
            counts, bin_edges = np.histogram(active_exceed_reals, bins=25)
            hist_st = [
                {
                    "bin_start": round(float(bin_edges[i]), 2),
                    "bin_end": round(float(bin_edges[i + 1]), 2),
                    "count": int(counts[i]),
                }
                for i in range(len(counts))
            ]

            # Tornado Sensitivity
            tornado_items = []
            med_vals = {col: float(np.median(lhs_df[col])) for col in lhs_df.columns}

            def _eval_vol(
                params_dict: Dict[str, float],
                f_oil: float = f_oil,
                f_gas: float = f_gas,
            ) -> float:
                p = params_dict.get("porosity", 0.15)
                sw = params_dict.get("water_saturation", 0.40)
                bo = max(1e-4, params_dict.get("bo", 1.25))
                bg = max(1e-6, params_dict.get("bg", 0.005))
                if req.mode == "grv":
                    grv = params_dict.get("grv", 50.0)
                    ntg = params_dict.get("ntg", 0.5)
                    if f_oil > 0:
                        return float(grv * f_oil * 6.28981 * ntg * p * (1.0 - sw) / bo)
                    else:
                        return float(
                            grv * f_gas * 35.3147 * ntg * p * (1.0 - sw) / (bg * 1000.0)
                        )
                else:
                    a = params_dict.get("area", 1000.0)
                    h = params_dict.get("thickness", 50.0)
                    if f_oil > 0:
                        return float(
                            7758.37 * (a * (h * f_oil) * p * (1.0 - sw)) / bo * 1e-6
                        )
                    else:
                        return float(
                            43560.0 * (a * (h * f_gas) * p * (1.0 - sw)) / bg * 1e-9
                        )

            base_stoiip = _eval_vol(med_vals)
            eval_cols = (
                [
                    "area",
                    "thickness",
                    "porosity",
                    "water_saturation",
                    "bo" if f_oil > 0 else "bg",
                ]
                if req.mode == "area"
                else [
                    "grv",
                    "ntg",
                    "porosity",
                    "water_saturation",
                    "bo" if f_oil > 0 else "bg",
                ]
            )

            for col in eval_cols:
                low_p = float(np.percentile(lhs_df[col], 10.0))
                high_p = float(np.percentile(lhs_df[col], 90.0))

                mod_low = dict(med_vals)
                mod_low[col] = low_p
                vol_low = _eval_vol(mod_low)

                mod_high = dict(med_vals)
                mod_high[col] = high_p
                vol_high = _eval_vol(mod_high)

                lbl, unit = labels_map.get(col, (col.capitalize(), ""))
                tornado_items.append(
                    {
                        "param": col,
                        "label": lbl,
                        "unit": unit,
                        "low_param": round(low_p, 3),
                        "high_param": round(high_p, 3),
                        "vol_at_low": round(min(vol_low, vol_high), 2),
                        "vol_at_high": round(max(vol_low, vol_high), 2),
                        "base_vol": round(base_stoiip, 2),
                        "swing": round(abs(vol_high - vol_low), 2),
                    }
                )

            tornado_items.sort(key=lambda x: x["swing"], reverse=True)

            # Summarize input distributions
            input_dists: Dict[str, Any] = {}
            if req.mode == "grv":
                input_dists["grv"] = _calc_dist_summary(
                    lhs_df["grv"].to_numpy(), "grv", "Gross Rock Volume (GRV)", "10⁶ m³"
                )
                input_dists["ntg"] = _calc_dist_summary(
                    lhs_df["ntg"].to_numpy(), "ntg", "Net-to-Gross (NTG)", "v/v"
                )
            else:
                input_dists["area"] = _calc_dist_summary(
                    lhs_df["area"].to_numpy(), "area", "Drainage Area", "acres"
                )
                input_dists["thickness"] = _calc_dist_summary(
                    lhs_df["thickness"].to_numpy(),
                    "thickness",
                    "Net Pay Thickness (h)",
                    "ft",
                )

            input_dists["porosity"] = _calc_dist_summary(
                lhs_df["porosity"].to_numpy(),
                "porosity",
                "Effective Porosity (Φe)",
                "v/v",
            )
            input_dists["water_saturation"] = _calc_dist_summary(
                sw_arr,
                "water_saturation",
                "Water Saturation (Sw)",
                "v/v",
                dist_type="1D Hypsometric SHF"
                if req.saturation_method == "shf"
                else "Truncated Normal",
            )
            input_dists["bo"] = _calc_dist_summary(
                lhs_df["bo"].to_numpy(), "bo", "Oil FVF (Bo)", "bbl/STB"
            )
            input_dists["bg"] = _calc_dist_summary(
                lhs_df["bg"].to_numpy(), "bg", "Gas FVF (Bg)", "rcf/scf"
            )
            input_dists["rf_oil"] = _calc_dist_summary(
                lhs_df["rf_oil"].to_numpy(), "rf_oil", "Oil Recovery Factor", "fraction"
            )
            input_dists["rf_gas"] = _calc_dist_summary(
                lhs_df["rf_gas"].to_numpy(), "rf_gas", "Gas Recovery Factor", "fraction"
            )

            zonal_summaries.append(
                {
                    "zone": z_name,
                    "well_count": w_count,
                    "regime": regime_label,
                    "contacts": zc,
                    "mean_gross": round(mean_gross, 2),
                    "mean_net_res": round(mean_net_res, 2),
                    "ntg_res": round(ntg_res, 3),
                    "mean_net_pay": round(mean_net_pay, 2),
                    "mean_oil_pay": round(mean_oil_pay, 2),
                    "mean_gas_pay": round(mean_gas_pay, 2),
                    "ntg_pay": round(ntg_pay, 3),
                    "mean_phie": round(mean_phie, 3),
                    "mean_phit": round(mean_phie, 3),
                    "mean_sw": round(mean_sw, 3),
                    "mean_perm_geom": round(mean_perm, 2),
                    "mean_hcpt": round(mean_hcpt, 2),
                    "mode": req.mode,
                    "area_mean": round(float(np.mean(lhs_df["area"])), 1)
                    if req.mode == "area"
                    else None,
                    "grv_mean": round(float(np.mean(lhs_df["grv"])), 1)
                    if req.mode == "grv"
                    else None,
                    "stoiip": st_p,
                    "rec_oil": ro_p,
                    "giip": gi_p,
                    "rec_gas": rg_p,
                    "assoc_gas": ag_p,
                    "exceedance_curve": exceedance_st,
                    "histogram": hist_st,
                    "tornado": tornado_items,
                    "input_distributions": input_dists,
                    "shf_profile": z_shf_profile,
                    "shf_comparison": z_shf_comparison,
                }
            )

        # Field Totals
        field_st = _pct(field_stoiip_reals)
        field_ro = _pct(field_recoil_reals)
        field_gi = _pct(field_giip_reals)
        field_rg = _pct(field_recgas_reals)
        field_ag = _pct(field_assocgas_reals)
        field_tg = _pct(field_giip_reals)

        field_active_reals = (
            field_stoiip_reals if field_st["p50"] > 0 else field_giip_reals
        )
        sorted_f_st = np.sort(field_active_reals)
        prob_f_st = 1.0 - np.linspace(0, 1.0, len(sorted_f_st))
        step_f = np.linspace(0, len(sorted_f_st) - 1, 100, dtype=int)
        exceedance_f_st = [
            {
                "volume": round(float(sorted_f_st[i]), 2),
                "prob": round(float(prob_f_st[i]), 4),
            }
            for i in step_f
        ]

        f_counts, f_bin_edges = np.histogram(field_active_reals, bins=25)
        hist_f_st = [
            {
                "bin_start": round(float(f_bin_edges[i]), 2),
                "bin_end": round(float(f_bin_edges[i + 1]), 2),
                "count": int(f_counts[i]),
            }
            for i in range(len(f_counts))
        ]

        # Field Tornado
        field_tornado_items = []
        if zonal_summaries:
            param_swings: Dict[str, Dict[str, Any]] = {}
            for z in zonal_summaries:
                for t in z.get("tornado", []):
                    p_key = t["param"]
                    if p_key not in param_swings:
                        param_swings[p_key] = {
                            "param": p_key,
                            "label": t["label"],
                            "unit": t["unit"],
                            "swing": 0.0,
                            "vol_at_low": 0.0,
                            "vol_at_high": 0.0,
                            "base_vol": field_st["p50"]
                            if field_st["p50"] > 0
                            else field_gi["p50"],
                        }
                    param_swings[p_key]["swing"] += t["swing"]
                    param_swings[p_key]["vol_at_low"] += t["vol_at_low"]
                    param_swings[p_key]["vol_at_high"] += t["vol_at_high"]

            field_tornado_items = list(param_swings.values())
            field_tornado_items.sort(key=lambda x: x["swing"], reverse=True)

        # Field input distributions
        field_input_dists: Dict[str, Any] = {}
        if all_zone_lhs_dfs:
            combined_lhs = pd.concat(all_zone_lhs_dfs, ignore_index=True)
            for c_name in combined_lhs.columns:
                c_lbl = labels_map.get(c_name, (c_name.capitalize(), ""))[0]
                c_unit = labels_map.get(c_name, ("", ""))[1]
                field_input_dists[c_name] = _calc_dist_summary(
                    combined_lhs[c_name].to_numpy(), c_name, c_lbl, c_unit
                )

        field_totals = {
            "total_wells": len({r["well_name"] for r in well_records}),
            "total_zones": len(zonal_summaries),
            "stoiip": field_st,
            "rec_oil": field_ro,
            "giip": field_gi,
            "rec_gas": field_rg,
            "assoc_gas": field_ag,
            "total_gas": field_tg,
            "exceedance_curve": exceedance_f_st,
            "histogram": hist_f_st,
            "tornado": field_tornado_items,
            "input_distributions": field_input_dists,
            "saturation_method": req.saturation_method,
            "shf_profile": zonal_summaries[0].get("shf_profile", [])
            if zonal_summaries
            else [],
            "shf_comparison": zonal_summaries[0].get("shf_comparison")
            if zonal_summaries
            else None,
        }

        # Basis of Estimate & Assumptions Register
        is_gas_regime = (
            req.reservoir_type == "gas_only"
            or shf_fluid_system in ("gas", "gas_water")
            or (req.compute_gas and not req.compute_oil)
        )
        is_oil_regime = (
            req.reservoir_type == "oil_only"
            or shf_fluid_system in ("oil", "oil_water")
            or (req.compute_oil and not req.compute_gas)
        )

        if req.contact_source == "custom":
            primary_owc = req.owc
            primary_goc = req.goc
            primary_gwc = req.gwc
        else:
            # Inherit from Step 5 SHF & FPT / well contacts
            if is_gas_regime:
                primary_gwc = (
                    shf_global_fwl
                    or inherited_contacts.get("GWC")
                    or inherited_contacts.get("FWL")
                    or inherited_contacts.get("OWC")
                )
                primary_owc = None
                primary_goc = inherited_contacts.get("GOC")
            elif is_oil_regime:
                primary_owc = (
                    shf_global_fwl
                    or inherited_contacts.get("OWC")
                    or inherited_contacts.get("FWL")
                )
                primary_gwc = None
                primary_goc = inherited_contacts.get("GOC")
            else:
                primary_owc = inherited_contacts.get("OWC") or shf_global_fwl
                primary_goc = inherited_contacts.get("GOC")
                primary_gwc = inherited_contacts.get("GWC")

        # If a single zone was evaluated, reflect its specific contacts
        if len(zonal_summaries) == 1:
            z_c_first = zonal_summaries[0].get("contacts") or {}
            if z_c_first.get("owc") is not None:
                primary_owc = z_c_first["owc"]
            if z_c_first.get("goc") is not None:
                primary_goc = z_c_first["goc"]
            if z_c_first.get("gwc") is not None:
                primary_gwc = z_c_first["gwc"]

        assumptions_register = {
            "standard": "SPE-PRMS (2018) Guidelines for Evaluation of Petroleum Reserves and Resources",
            "saturation_method": "1D Hypsometric Saturation-Height Function (SPE-PRMS Mode 2)"
            if req.saturation_method == "shf"
            else "Log-Derived Average Sw (Lumped Distribution Mode 1)",
            "structural_mode": "Drainage Area (Acres × Net Pay)"
            if req.mode == "area"
            else "Gross Rock Volume (10^6 m^3 × NTG)",
            "shf_specifications": {
                "active": req.saturation_method == "shf",
                "model": "Leverett J-Function",
                "hypsometry": req.hypsometry_model,
                "fwl_uncertainty_m": req.fwl_uncertainty,
                "a": shf_a_default,
                "b": shf_b_default,
                "swirr": shf_swirr_default,
            },
            "cutoffs": {
                "vsh_max": vsh_cut,
                "phit_min": phi_cut,
                "swt_max": sw_cut,
            },
            "contacts": {
                "source": "Inherited from Step 5 SHF"
                if (
                    req.contact_source == "inherit"
                    and (shf_global_fwl is not None or shf_zonal_fwl)
                )
                else (
                    "Inherited from FPT / Database"
                    if req.contact_source == "inherit"
                    else "Custom In-Situ TVDSS"
                ),
                "fwl": round(float(shf_global_fwl), 1)
                if shf_global_fwl is not None
                else None,
                "owc": round(float(primary_owc), 1)
                if primary_owc is not None
                else None,
                "goc": round(float(primary_goc), 1)
                if primary_goc is not None
                else None,
                "gwc": round(float(primary_gwc), 1)
                if primary_gwc is not None
                else None,
                "fluid_system": shf_fluid_system,
                "field_regime": (
                    "Gas Reservoir"
                    if req.reservoir_type == "gas_only"
                    else (
                        "Oil Reservoir (Solution Gas)"
                        if req.reservoir_type == "oil_only"
                        else (
                            "Gas Cap + Oil Leg"
                            if (
                                field_st["p50"] > 0
                                and field_gi["p50"] > field_ag["p50"]
                            )
                            else (
                                "Oil Reservoir (Solution Gas)"
                                if field_st["p50"] > 0
                                else "Gas Reservoir"
                            )
                        )
                    )
                ),
            },
            "simulation": {
                "sampler": "Latin Hypercube Quasi-Monte Carlo (QMC)",
                "n_samples": n_samples,
                "seed": seed_base,
                "field_aggregation": "Realization array summation (preserves physical percentile non-additivity)",
            },
            "parameters": [
                {
                    "name": "Drainage Area"
                    if req.mode == "area"
                    else "Gross Rock Volume",
                    "symbol": "A" if req.mode == "area" else "GRV",
                    "distribution": "Truncated Normal",
                    "unit": "acres" if req.mode == "area" else "10⁶ m³",
                    "basis": "Seismic closure mapping & fault compartment interpretation",
                },
                {
                    "name": "Net Pay Thickness"
                    if req.mode == "area"
                    else "Net-to-Gross",
                    "symbol": "h_pay" if req.mode == "area" else "NTG",
                    "distribution": "Truncated Normal",
                    "unit": "ft" if req.mode == "area" else "v/v",
                    "basis": f"Wireline log cut-off integration (Vsh <= {vsh_cut}, Phi >= {phi_cut}, Sw <= {sw_cut})",
                },
                {
                    "name": "Effective Porosity",
                    "symbol": "Φe",
                    "distribution": "Truncated Normal",
                    "unit": "v/v",
                    "basis": "Pay-weighted log porosity calibrated to core plug grain density",
                },
                {
                    "name": "Water Saturation",
                    "symbol": "Sw",
                    "distribution": "Truncated Normal",
                    "unit": "v/v",
                    "basis": "Archie / Waxman-Smits resistivity model & Capillary Pressure SHF fit",
                },
                {
                    "name": "Formation Volume Factor",
                    "symbol": "Bo / Bg",
                    "distribution": "Truncated Normal",
                    "unit": "bbl/STB / rcf/scf",
                    "basis": "Laboratory PVT fluid study (differential liberation / separator test)",
                },
                {
                    "name": "Recovery Factor",
                    "symbol": "RF",
                    "distribution": "Truncated Normal",
                    "unit": "fraction",
                    "basis": "Analogue recovery under active water drive / gas cap expansion",
                },
            ],
        }

        # Optional save to project
        if req.save_to_project:
            try:
                with get_db() as session:
                    proj = db_objects.Project.load(session, project_id=project_id)
                    anc = (
                        proj.get_project_ancillary_data()
                        if hasattr(proj, "get_project_ancillary_data")
                        else {}
                    )
                    if not isinstance(anc, dict):
                        anc = {}
                    anc["volumetric_params"] = {
                        "mode": req.mode,
                        "cut_offs": req.cut_offs,
                        "contact_source": req.contact_source,
                        "reservoir_type": req.reservoir_type,
                        "owc": req.owc,
                        "goc": req.goc,
                        "gwc": req.gwc,
                        "contacts_by_zone": req.contacts_by_zone,
                        "zone_params": req.zone_params,
                        "n_samples": n_samples,
                        "seed": req.seed,
                    }
                    anc["volumetric_summary"] = {
                        "field_totals": field_totals,
                        "zonal_summaries": [
                            {
                                k: v
                                for k, v in z.items()
                                if k not in ("exceedance_curve", "histogram")
                            }
                            for z in zonal_summaries
                        ],
                    }
                    if hasattr(proj, "set_project_ancillary_data"):
                        proj.set_project_ancillary_data(session, anc)
            except Exception:
                pass

        # Empirical cutoffs sensitivity analysis (PRMS / SEC HCPV recovery)
        cutoffs_sens_data = None
        try:
            from quick_pp.ressum import cutoffs_analysis

            merged_all_df = pd.concat(well_dfs, ignore_index=True)
            cutoffs_sens_data = cutoffs_analysis(
                merged_all_df,
                percentile=95.0,
                plot=False,
                return_dict=True,
            )
        except Exception as exc:
            logger.debug(f"cutoffs_analysis in multi_well_volumetrics skipped: {exc}")

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "mode": req.mode,
                "cut_offs": req.cut_offs,
                "n_samples": n_samples,
                "well_summary": well_records,
                "zonal_summary": zonal_summaries,
                "field_totals": field_totals,
                "contacts": assumptions_register["contacts"],
                "assumptions_register": assumptions_register,
                "cutoffs_sensitivity": cutoffs_sens_data,
            }
        )
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Multi-well volumetrics failed: {e}"
        ) from e
