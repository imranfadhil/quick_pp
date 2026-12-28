"""Workspace compute submodule: _badhole_helpers."""

from typing import (
    Any,
    Dict,
    List,
)

import numpy as np
import pandas as pd

from quick_pp.app.backend.services.database import resolve_db_well_name
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import objects as db_objects
from quick_pp.qaqc import badhole_flagging

from ._common import _ephemeral_well_configs


def _load_well_hole_sections(project_id: int, well_name: str) -> List[Dict[str, Any]]:
    """Load hole sections (mud program intervals) for a well from ephemeral config or DB.

    Note: Safe during isolated read-only evaluations (e.g. porosity comparison) because
    this function never mutates cached or persisted well state.
    """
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
