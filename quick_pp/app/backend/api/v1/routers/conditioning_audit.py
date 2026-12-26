"""Domain v1 Router: Unified Multi-Well Conditioning Transparency & Audit.

Derives per-well, per-curve, and contiguous-interval conditioning transparency
directly from canonical well curves (``*_ENV_CORR``, ``*_QC_STATUS``,
``ENV_QC_REASON``, ``BADHOLE``/cause flags, ``RHOB_DEN_CORR``/``NPHI_NEU_CORR``,
``*_IMP``/``*_IMP_FLAG``, ``*_NORM``, ``*_ORI``) plus persisted curve provenance.

Because all metrics are derived from the canonical well dataframe shared by
Single-Well and Multi-Well workflows, conditioning changes made in either scope
are reflected identically across both views.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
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

router = APIRouter(prefix="/qaqc", tags=["Multi-Well QA/QC"])

# Canonical ENV_QC_REASON bitmask definitions (mirrors quick_pp/env_corr.py and envCorrQc.ts)
ENV_QC_REASON_BITS: Tuple[Tuple[int, str], ...] = (
    (1, "Washout"),
    (2, "High DRHO"),
    (4, "Badhole"),
    (8, "Invasion"),
    (16, "No Caliper"),
    (32, "Spike"),
    (64, "Flatline"),
    (128, "Cycle Skip"),
    (256, "Assumed BS"),
    (512, "Res/Mud Mismatch"),
    (1024, "Off-Depth"),
    (2048, "Barite / PEF Invalid"),
)

# Canonical badhole cause bitmask used across both Conditioning Audit & Well Section
BADHOLE_CAUSE_BITS: Tuple[Tuple[int, str], ...] = (
    (1, "CALI Washout"),
    (2, "High |DRHO|"),
    (4, "Rugosity"),
    (8, "RHOB/NPHI Standoff"),
)

ENV_CURVE_UNITS: Dict[str, str] = {
    "GR": "gAPI",
    "RT": "dec",
    "NPHI": "v/v",
    "RHOB": "g/cc",
    "PEF": "b/e",
    "DT": "us/ft",
    "DTC": "us/ft",
    "DTS": "us/ft",
}

ENV_CURVE_RAW_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "GR": ("GR",),
    "NPHI": ("NPHI",),
    "RHOB": ("RHOB",),
    "PEF": ("PEF",),
    "RT": ("RT", "RD", "RDEP", "RDEEP", "LLD", "RILD", "ILD"),
    "DT": ("DTC", "DT"),
}

BH_RECON_SPECS: Tuple[Tuple[str, str, str, str, float], ...] = (
    ("RHOB", "RHOB_DEN_CORR", "DEN_CORR_FLAG", "g/cc", 1e-3),
    ("NPHI", "NPHI_NEU_CORR", "NEU_CORR_FLAG", "v/v", 1e-3),
    ("DTC", "DTC_CORR", "DTC_CORR_FLAG", "us/ft", 0.2),
    ("DTS", "DTS_CORR", "DTS_CORR_FLAG", "us/ft", 0.2),
)

DEFAULT_AUDIT_CURVES: Tuple[str, ...] = ("GR", "NPHI", "RHOB", "PEF", "RT", "DTC")

BH_RECON_CURVE_MAP: Dict[str, Tuple[str, str]] = {
    "RHOB": ("RHOB_DEN_CORR", "DEN_CORR_FLAG"),
    "NPHI": ("NPHI_NEU_CORR", "NEU_CORR_FLAG"),
    "DTC": ("DTC_CORR", "DTC_CORR_FLAG"),
    "DT": ("DTC_CORR", "DTC_CORR_FLAG"),
    "DTS": ("DTS_CORR", "DTS_CORR_FLAG"),
}


def resolve_env_corr_base(curve: str) -> str:
    """Map canonical curve mnemonic to environmental-correction prefix (e.g. DTC -> DT)."""
    c = str(curve or "GR").strip().upper()
    if c == "DTC":
        return "DT"
    return c


def resolve_overlay_curve_names(
    active_curve: str, available_columns: Sequence[str]
) -> Dict[str, Optional[str]]:
    """Resolve matching *_NORM, *_ENV_CORR/*_CORR, *_IMP, and BH Recon curve names."""
    col_set = {str(c).upper(): str(c) for c in available_columns}
    base = str(active_curve or "GR").strip().upper()
    env_base = resolve_env_corr_base(base)

    norm_cand = base if base.endswith("_NORM") else f"{base}_NORM"
    norm_col = col_set.get(norm_cand) if norm_cand != base else None

    corr_col: Optional[str] = None
    for cand in (f"{env_base}_ENV_CORR", f"{base}_ENV_CORR", f"{base}_CORR"):
        if cand != base and cand in col_set:
            corr_col = col_set[cand]
            break

    imp_cand = base if base.endswith("_IMP") else f"{base}_IMP"
    imp_col = col_set.get(imp_cand) if imp_cand != base else None

    bh_spec = BH_RECON_CURVE_MAP.get(base)
    bh_recon_col = (
        col_set.get(bh_spec[0]) if bh_spec and bh_spec[0] in col_set else None
    )

    return {
        "norm_curve": norm_col,
        "corr_curve": corr_col,
        "imp_curve": imp_col,
        "bh_recon_curve": bh_recon_col,
    }


def extract_well_section_qaqc_lens(
    sub: pd.DataFrame,
    qaqc_target_curve: str,
    lens: str = "norm",
    *,
    use_imputed: bool = False,
    use_env_corrected: bool = False,
    use_bh_recon: bool = False,
    use_normalized: bool = False,
) -> Dict[str, Any]:
    """Build per-depth QAQC comparison arrays for the Multi-Well Section Conditioning Lens.

    Supports lenses: ``norm``, ``env_corr``, ``env_delta``, ``bh_recon``,
    ``imputation``, ``badhole_causes``, and ``net_stack``.
    """
    n = len(sub)
    lens_key = str(lens or "norm").strip().lower()
    if lens_key not in (
        "norm",
        "env_corr",
        "env_delta",
        "bh_recon",
        "imputation",
        "badhole_causes",
        "net_stack",
    ):
        lens_key = "norm"

    target = str(qaqc_target_curve or "GR").strip().upper() or "GR"
    env_base = resolve_env_corr_base(target)

    ori_cand = f"{target}_ORI"
    raw_col: Optional[str] = None
    if (
        lens_key in ("norm", "net_stack")
        and ori_cand in sub.columns
        and sub[ori_cand].notna().any()
    ):
        raw_col = ori_cand
    elif target in sub.columns and sub[target].notna().any():
        raw_col = target
    elif target == "DT" and "DTC" in sub.columns and sub["DTC"].notna().any():
        raw_col = "DTC"
    elif target == "DTC" and "DT" in sub.columns and sub["DT"].notna().any():
        raw_col = "DT"
    elif target in ENV_CURVE_RAW_CANDIDATES:
        raw_col = _first_present_col(sub, ENV_CURVE_RAW_CANDIDATES[target])

    raw_arr = _numeric_arr(sub, raw_col, n)

    cond_col: Optional[str] = None
    cond_arr = np.full(n, np.nan, dtype=float)
    delta_arr = np.full(n, np.nan, dtype=float)
    status_arr = np.zeros(n, dtype=int)
    reason_mask_arr = np.zeros(n, dtype=int)
    conf_arr = np.full(n, np.nan, dtype=float)
    sigma_arr = np.full(n, np.nan, dtype=float)

    if lens_key == "norm":
        norm_cand = f"{target}_NORM"
        if norm_cand in sub.columns and sub[norm_cand].notna().any():
            cond_col = norm_cand
            cond_arr = _numeric_arr(sub, cond_col, n)
            delta_arr = cond_arr - raw_arr
            status_arr = np.where(
                np.isfinite(delta_arr) & (np.abs(delta_arr) > 1e-4), 1, 0
            )

    elif lens_key in ("env_corr", "env_delta"):
        corr_cand = f"{env_base}_ENV_CORR"
        if corr_cand in sub.columns and sub[corr_cand].notna().any():
            cond_col = corr_cand
            cond_arr = _numeric_arr(sub, cond_col, n)
        dl_cand = f"{env_base}_CORR_DELTA"
        if dl_cand in sub.columns and sub[dl_cand].notna().any():
            delta_arr = _numeric_arr(sub, dl_cand, n)
        elif np.isfinite(cond_arr).any() and np.isfinite(raw_arr).any():
            with np.errstate(divide="ignore", invalid="ignore"):
                if env_base == "RT":
                    delta_arr = np.log10(np.clip(cond_arr, 1e-3, None)) - np.log10(
                        np.clip(raw_arr, 1e-3, None)
                    )
                else:
                    delta_arr = cond_arr - raw_arr
        st_cand = f"{env_base}_QC_STATUS"
        if st_cand in sub.columns:
            st_num = _numeric_arr(sub, st_cand, n)
            status_arr = np.where(
                np.isfinite(st_num) & (st_num >= 0), st_num.astype(int), 0
            )
        elif np.isfinite(delta_arr).any():
            status_arr = np.where(
                np.isfinite(delta_arr) & (np.abs(delta_arr) > 1e-4), 1, 0
            )
        if "ENV_QC_REASON" in sub.columns:
            rm_num = _numeric_arr(sub, "ENV_QC_REASON", n)
            reason_mask_arr = np.where(
                np.isfinite(rm_num) & (rm_num > 0), rm_num.astype(int), 0
            )
        cf_cand = f"{env_base}_QC_CONF"
        if cf_cand in sub.columns:
            conf_arr = _numeric_arr(sub, cf_cand, n)
        sg_cand = f"{env_base}_SIGMA"
        if sg_cand in sub.columns:
            sigma_arr = _numeric_arr(sub, sg_cand, n)

    elif lens_key == "bh_recon":
        bh_spec = BH_RECON_CURVE_MAP.get(target)
        if bh_spec and bh_spec[0] in sub.columns and sub[bh_spec[0]].notna().any():
            cond_col = bh_spec[0]
            cond_arr = _numeric_arr(sub, cond_col, n)
            delta_arr = cond_arr - raw_arr
            if bh_spec[1] in sub.columns:
                fl_num = _numeric_arr(sub, bh_spec[1], n)
                status_arr = np.where(np.isfinite(fl_num) & (fl_num >= 0.5), 1, 0)
            else:
                status_arr = np.where(
                    np.isfinite(delta_arr) & (np.abs(delta_arr) > 1e-3), 1, 0
                )

    elif lens_key == "imputation":
        imp_cand = f"{target}_IMP"
        if imp_cand in sub.columns and sub[imp_cand].notna().any():
            cond_col = imp_cand
            cond_arr = _numeric_arr(sub, cond_col, n)
            delta_arr = cond_arr - raw_arr
            flag_cand = f"{target}_IMP_FLAG"
            if flag_cand in sub.columns:
                fl_num = _numeric_arr(sub, flag_cand, n)
                status_arr = np.where(np.isfinite(fl_num) & (fl_num >= 0.5), 1, 0)
            else:
                status_arr = np.where(
                    np.isfinite(cond_arr) & ~np.isfinite(raw_arr), 1, 0
                )

    elif lens_key == "badhole_causes":
        bh_bool, bh_cause = _compute_badhole_cause_mask(sub)
        status_arr = bh_cause
        reason_mask_arr = bh_cause
        # Show the curve itself; if BH recon exists for this curve, overlay it softly
        bh_spec = BH_RECON_CURVE_MAP.get(target)
        if bh_spec and bh_spec[0] in sub.columns and sub[bh_spec[0]].notna().any():
            cond_col = bh_spec[0]
            cond_arr = _numeric_arr(sub, cond_col, n)
            delta_arr = cond_arr - raw_arr

    elif lens_key == "net_stack":
        # Follow canonical conditioning stack priority: raw/ORI -> IMP -> ENV_CORR -> BH Recon -> NORM
        cur_col = (
            target if target in sub.columns and sub[target].notna().any() else raw_col
        )
        cur_arr = _numeric_arr(sub, cur_col, n) if cur_col else raw_arr.copy()
        applied_layers: List[str] = []
        if ori_cand in sub.columns and cur_col == target:
            applied_layers.append("Edits")
        if (
            use_imputed
            and f"{target}_IMP" in sub.columns
            and sub[f"{target}_IMP"].notna().any()
        ):
            cur_col = f"{target}_IMP"
            cur_arr = _numeric_arr(sub, cur_col, n)
            applied_layers.append("IMP")
        if (
            use_env_corrected
            and f"{env_base}_ENV_CORR" in sub.columns
            and sub[f"{env_base}_ENV_CORR"].notna().any()
        ):
            cur_col = f"{env_base}_ENV_CORR"
            cur_arr = _numeric_arr(sub, cur_col, n)
            applied_layers.append("ENV")
        bh_spec = BH_RECON_CURVE_MAP.get(target)
        if (
            use_bh_recon
            and bh_spec
            and bh_spec[0] in sub.columns
            and sub[bh_spec[0]].notna().any()
        ):
            cur_col = bh_spec[0]
            cur_arr = _numeric_arr(sub, cur_col, n)
            applied_layers.append("BH Recon")
        if (
            use_normalized
            and f"{target}_NORM" in sub.columns
            and sub[f"{target}_NORM"].notna().any()
        ):
            cur_col = f"{target}_NORM"
            cur_arr = _numeric_arr(sub, cur_col, n)
            applied_layers.append("NORM")

        if applied_layers:
            cond_col = f"{cur_col} ({'+'.join(applied_layers)})"
            cond_arr = cur_arr
            delta_arr = cond_arr - raw_arr
            status_arr = np.where(
                (np.isfinite(delta_arr) & (np.abs(delta_arr) > 1e-4))
                | (np.isfinite(cond_arr) & ~np.isfinite(raw_arr)),
                1,
                0,
            )

    def _arr_to_list(arr: np.ndarray, decimals: int = 4) -> List[Optional[float]]:
        return [
            round(float(x), decimals) if np.isfinite(x) else None for x in arr.tolist()
        ]

    return {
        "qaqc_curve": target,
        "qaqc_lens": lens_key,
        "qaqc_cond_curve": cond_col,
        "qaqc_raw": _arr_to_list(raw_arr, 4),
        "qaqc_norm": _arr_to_list(cond_arr, 4),
        "qaqc_cond": _arr_to_list(cond_arr, 4),
        "qaqc_delta": _arr_to_list(delta_arr, 4),
        "qaqc_status": [int(x) for x in status_arr.tolist()],
        "qaqc_reason_mask": [int(x) for x in reason_mask_arr.tolist()],
        "qaqc_conf": _arr_to_list(conf_arr, 3),
        "qaqc_sigma": _arr_to_list(sigma_arr, 4),
    }


def decode_bitmask(mask: int, table: Sequence[Tuple[int, str]]) -> List[str]:
    """Decode an integer bitmask into human-readable reason labels."""
    if mask <= 0:
        return []
    return [label for bit, label in table if (mask & bit) != 0]


def _first_present_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().any():
            return col
    return None


def _numeric_arr(df: pd.DataFrame, col: Optional[str], length: int) -> np.ndarray:
    if not col or col not in df.columns:
        return np.full(length, np.nan, dtype=float)
    return (
        pd.to_numeric(df[col], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(dtype=float)
    )


def _extract_contiguous_runs(
    flag_mask: np.ndarray,
    depths: np.ndarray,
    max_step_gap_m: float = 2.0,
) -> List[Tuple[int, int]]:
    """Group True mask indices into contiguous depth runs without bridging depth gaps."""
    idx = np.flatnonzero(flag_mask)
    if idx.size == 0:
        return []

    finite_d = depths[np.isfinite(depths)]
    if finite_d.size >= 3:
        diffs = np.diff(finite_d)
        pos_diffs = diffs[diffs > 1e-6]
        if pos_diffs.size > 0:
            med_step = float(np.median(pos_diffs))
            max_step_gap_m = max(med_step * 4.5, 0.5)

    runs: List[Tuple[int, int]] = []
    start = int(idx[0])
    prev = int(idx[0])
    for cur_raw in idx[1:]:
        cur = int(cur_raw)
        depth_jump = (
            abs(float(depths[cur]) - float(depths[prev]))
            if np.isfinite(depths[cur]) and np.isfinite(depths[prev])
            else 0.0
        )
        if cur > prev + 1 or depth_jump > max_step_gap_m:
            runs.append((start, prev))
            start = cur
        prev = cur
    runs.append((start, prev))
    return runs


def _dominant_zone(zones: np.ndarray, start: int, end: int) -> str:
    sl = zones[start : end + 1]
    vals = [
        str(z).strip()
        for z in sl
        if z is not None and str(z).strip() and str(z) != "nan"
    ]
    if not vals:
        return "ALL"
    counts: Dict[str, int] = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _safe_float(val: Any, decimals: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return round(f, decimals)


def _compute_badhole_cause_mask(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return (badhole_bool, cause_bitmask_int) aligned to ``df`` rows."""
    n = len(df)
    bh_bool = np.zeros(n, dtype=bool)
    for col in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG", "BH_FLAG"):
        if col in df.columns:
            arr = _numeric_arr(df, col, n)
            bh_bool |= np.isfinite(arr) & (arr >= 0.5)

    cause = np.zeros(n, dtype=int)
    cali_flag = _numeric_arr(df, "CALI_FLAG" if "CALI_FLAG" in df.columns else None, n)
    drho_flag = _numeric_arr(df, "DRHO_FLAG" if "DRHO_FLAG" in df.columns else None, n)
    rug_flag = _numeric_arr(
        df, "RUGOSITY_FLAG" if "RUGOSITY_FLAG" in df.columns else None, n
    )

    if np.isfinite(cali_flag).any():
        cause |= np.where(np.isfinite(cali_flag) & (cali_flag >= 0.5), 1, 0)
    else:
        dcali = _numeric_arr(df, "DCALI" if "DCALI" in df.columns else None, n)
        if np.isfinite(dcali).any():
            cause |= np.where(np.isfinite(dcali) & (np.abs(dcali) >= 2.0), 1, 0)
        else:
            cali = _numeric_arr(df, _first_present_col(df, ("CALI", "CAL", "HCAL")), n)
            bs = _numeric_arr(
                df, _first_present_col(df, ("BS", "ENV_BS", "BIT", "BITSIZE")), n
            )
            cause |= np.where(
                np.isfinite(cali) & np.isfinite(bs) & ((cali - bs) >= 2.0), 1, 0
            )

    if np.isfinite(drho_flag).any():
        cause |= np.where(np.isfinite(drho_flag) & (drho_flag >= 0.5), 2, 0)
    else:
        drho = _numeric_arr(df, _first_present_col(df, ("DRHO", "HDRA", "DCOR")), n)
        cause |= np.where(np.isfinite(drho) & (np.abs(drho) > 0.15), 2, 0)

    if np.isfinite(rug_flag).any():
        cause |= np.where(np.isfinite(rug_flag) & (rug_flag >= 0.5), 4, 0)

    # Standoff residual: flagged badhole without CALI/DRHO/Rugosity flags
    rhob = _numeric_arr(df, "RHOB" if "RHOB" in df.columns else None, n)
    nphi = _numeric_arr(df, "NPHI" if "NPHI" in df.columns else None, n)
    standoff = (
        bh_bool
        & (cause == 0)
        & (
            (np.isfinite(rhob) & ((rhob < 1.95) | (rhob > 2.95)))
            | (np.isfinite(nphi) & (nphi > 0.55))
            | True
        )
    )
    cause |= np.where(standoff, 8, 0)
    # Only keep cause bits on samples that are actually flagged badhole
    cause = np.where(bh_bool, cause, 0)
    return bh_bool, cause


def audit_well_dataframe(
    well_name: str,
    df: pd.DataFrame,
    *,
    stage: str = "all",
    curves: Sequence[str] = DEFAULT_AUDIT_CURVES,
    max_intervals: int = 60,
    header_data: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute unified conditioning audit summary and contiguous intervals for one well."""
    n = len(df)
    depths = _numeric_arr(df, "DEPTH" if "DEPTH" in df.columns else None, n)
    tvd_col = _first_present_col(df, ("TVDSS", "TVD"))
    tvd = _numeric_arr(df, tvd_col, n)
    zones = (
        df["ZONES"].fillna("ALL").astype(str).to_numpy()
        if "ZONES" in df.columns
        else np.full(n, "ALL", dtype=object)
    )
    hdr = header_data if isinstance(header_data, dict) else {}
    curve_prov = (
        hdr.get("curve_provenance")
        if isinstance(hdr.get("curve_provenance"), dict)
        else {}
    )
    cond_meta = (
        hdr.get("conditioning_provenance")
        if isinstance(hdr.get("conditioning_provenance"), dict)
        else {}
    )

    intervals: List[Dict[str, Any]] = []
    want_all = stage == "all"

    # ------------------------------------------------------------------
    # 1. Borehole Environmental Corrections (*_ENV_CORR, *_QC_STATUS, ENV_QC_REASON)
    # ------------------------------------------------------------------
    env_curve_rows: Dict[str, Dict[str, Any]] = {}
    env_present = False
    reason_arr = _numeric_arr(
        df, "ENV_QC_REASON" if "ENV_QC_REASON" in df.columns else None, n
    )
    inv_arr = _numeric_arr(
        df, "INVASION_FLAG" if "INVASION_FLAG" in df.columns else None, n
    )
    drho_arr = _numeric_arr(df, _first_present_col(df, ("DRHO", "HDRA", "DCOR")), n)
    cali_arr = _numeric_arr(df, _first_present_col(df, ("CALI", "CAL", "HCAL")), n)
    bs_arr = _numeric_arr(
        df, _first_present_col(df, ("BS", "ENV_BS", "BIT", "BITSIZE")), n
    )

    washout_pct = (
        round(
            float(
                np.sum(
                    np.isfinite(cali_arr)
                    & np.isfinite(bs_arr)
                    & ((cali_arr - bs_arr) >= 2.0)
                )
            )
            * 100.0
            / n,
            1,
        )
        if n > 0 and np.isfinite(cali_arr).any() and np.isfinite(bs_arr).any()
        else 0.0
    )
    drho_high_pct = (
        round(
            float(np.sum(np.isfinite(drho_arr) & (np.abs(drho_arr) > 0.15)))
            * 100.0
            / n,
            1,
        )
        if n > 0 and np.isfinite(drho_arr).any()
        else 0.0
    )
    invaded_pct = (
        round(float(np.sum(np.isfinite(inv_arr) & (inv_arr > 0))) * 100.0 / n, 1)
        if n > 0 and np.isfinite(inv_arr).any()
        else 0.0
    )

    env_reason_totals: Dict[str, int] = {}
    for log_key in ("GR", "NPHI", "RHOB", "PEF", "RT", "DT"):
        corr_col = f"{log_key}_ENV_CORR"
        if corr_col not in df.columns:
            continue
        corr_vals = _numeric_arr(df, corr_col, n)
        if not np.isfinite(corr_vals).any():
            continue
        env_present = True
        raw_col = _first_present_col(df, ENV_CURVE_RAW_CANDIDATES[log_key])
        raw_vals = _numeric_arr(df, raw_col, n)
        st_vals = _numeric_arr(df, f"{log_key}_QC_STATUS", n)
        cf_vals = _numeric_arr(df, f"{log_key}_QC_CONF", n)
        dl_vals = _numeric_arr(df, f"{log_key}_CORR_DELTA", n)
        sg_vals = _numeric_arr(df, f"{log_key}_SIGMA", n)

        if not np.isfinite(dl_vals).any() and np.isfinite(raw_vals).any():
            with np.errstate(divide="ignore", invalid="ignore"):
                if log_key == "RT":
                    dl_vals = np.log10(np.clip(corr_vals, 1e-3, None)) - np.log10(
                        np.clip(raw_vals, 1e-3, None)
                    )
                else:
                    dl_vals = corr_vals - raw_vals

        valid_mask = (np.isfinite(st_vals) & (st_vals >= 0)) | np.isfinite(corr_vals)
        nv = int(np.sum(valid_mask))
        unchanged_n = int(np.sum(st_vals == 0)) if np.isfinite(st_vals).any() else 0
        corrected_n = int(np.sum(st_vals == 1)) if np.isfinite(st_vals).any() else 0
        unreliable_n = int(np.sum(st_vals == 2)) if np.isfinite(st_vals).any() else 0

        abs_dl = np.abs(dl_vals[valid_mask & np.isfinite(dl_vals)])
        signed_dl = dl_vals[valid_mask & np.isfinite(dl_vals)]
        cf_valid = cf_vals[valid_mask & np.isfinite(cf_vals)]
        sg_valid = sg_vals[valid_mask & np.isfinite(sg_vals)]

        active_mask = (
            (st_vals >= 1)
            if np.isfinite(st_vals).any()
            else (np.isfinite(dl_vals) & (np.abs(dl_vals) > 1e-6))
        )
        curve_reasons: Dict[str, int] = {}
        if np.isfinite(reason_arr).any():
            active_reasons = reason_arr[
                active_mask & np.isfinite(reason_arr) & (reason_arr > 0)
            ]
            for r_val in active_reasons:
                r_int = int(r_val)
                for bit, label in ENV_QC_REASON_BITS:
                    if (r_int & bit) != 0:
                        curve_reasons[label] = curve_reasons.get(label, 0) + 1
                        env_reason_totals[label] = env_reason_totals.get(label, 0) + 1
        dominant_reason = (
            max(curve_reasons.items(), key=lambda kv: kv[1])[0]
            if curve_reasons
            else ("Corrected" if (corrected_n + unreliable_n) > 0 else "Clean")
        )

        env_curve_rows[log_key] = {
            "curve": log_key,
            "raw_curve": raw_col or log_key,
            "corr_curve": corr_col,
            "samples": nv,
            "unchanged_pct": round(unchanged_n * 100.0 / nv, 1) if nv else 0.0,
            "corrected_pct": round(corrected_n * 100.0 / nv, 1) if nv else 0.0,
            "unreliable_pct": round(unreliable_n * 100.0 / nv, 1) if nv else 0.0,
            "mean_conf": _safe_float(np.mean(cf_valid), 3) if cf_valid.size else None,
            "mean_delta": _safe_float(np.mean(signed_dl), 4)
            if signed_dl.size
            else None,
            "mean_abs_delta": _safe_float(np.mean(abs_dl), 4) if abs_dl.size else None,
            "p95_abs_delta": _safe_float(np.percentile(abs_dl, 95), 4)
            if abs_dl.size
            else None,
            "mean_sigma": _safe_float(np.mean(sg_valid), 4) if sg_valid.size else None,
            "unit": ENV_CURVE_UNITS.get(log_key, ""),
            "dominant_reason": dominant_reason,
            "reason_counts": curve_reasons,
        }

        if want_all or stage == "env_corr":
            for s_idx, e_idx in _extract_contiguous_runs(active_mask, depths):
                seg_st = st_vals[s_idx : e_idx + 1]
                has_unrel = bool(np.any(seg_st == 2))
                seg_dl = dl_vals[s_idx : e_idx + 1]
                seg_dl_fin = seg_dl[np.isfinite(seg_dl)]
                seg_cf = cf_vals[s_idx : e_idx + 1]
                seg_cf_fin = seg_cf[np.isfinite(seg_cf)]
                seg_r_union = 0
                for rv in reason_arr[s_idx : e_idx + 1]:
                    if np.isfinite(rv) and rv > 0:
                        seg_r_union |= int(rv)
                reasons = decode_bitmask(seg_r_union, ENV_QC_REASON_BITS)
                if not reasons:
                    reasons = ["Unreliable" if has_unrel else "Environmental shift"]
                intervals.append(
                    {
                        "well_name": well_name,
                        "zone": _dominant_zone(zones, s_idx, e_idx),
                        "stage": "env_corr",
                        "curve": log_key,
                        "top_md": _safe_float(depths[s_idx], 2),
                        "base_md": _safe_float(depths[e_idx], 2),
                        "top_tvd": _safe_float(tvd[s_idx], 2),
                        "base_tvd": _safe_float(tvd[e_idx], 2),
                        "sample_count": int(e_idx - s_idx + 1),
                        "severity": "unreliable" if has_unrel else "corrected",
                        "mean_delta": _safe_float(np.mean(seg_dl_fin), 4)
                        if seg_dl_fin.size
                        else None,
                        "max_abs_delta": _safe_float(np.max(np.abs(seg_dl_fin)), 4)
                        if seg_dl_fin.size
                        else None,
                        "unit": ENV_CURVE_UNITS.get(log_key, ""),
                        "mean_conf": _safe_float(np.mean(seg_cf_fin), 3)
                        if seg_cf_fin.size
                        else None,
                        "reasons": reasons,
                        "summary": f"{log_key}: {', '.join(reasons[:3])}",
                    }
                )

    env_meta = (
        cond_meta.get("env_corr") if isinstance(cond_meta.get("env_corr"), dict) else {}
    )
    env_stage_summary = {
        "present": env_present,
        "curves": env_curve_rows,
        "corrected_pct_max": max(
            (r["corrected_pct"] + r["unreliable_pct"] for r in env_curve_rows.values()),
            default=0.0,
        ),
        "unreliable_pct_max": max(
            (r["unreliable_pct"] for r in env_curve_rows.values()),
            default=0.0,
        ),
        "washout_pct": washout_pct,
        "drho_high_pct": drho_high_pct,
        "invaded_pct": invaded_pct,
        "dominant_reason": (
            max(env_reason_totals.items(), key=lambda kv: kv[1])[0]
            if env_reason_totals
            else ("Clean" if env_present else "Not Run")
        ),
        "origin_scope": env_meta.get("origin_scope"),
        "assumptions": list(env_meta.get("assumptions") or []),
        "vendor_detected": env_meta.get("vendor_detected") or {},
    }

    # ------------------------------------------------------------------
    # 2. Badhole Flagging & Causes
    # ------------------------------------------------------------------
    bh_bool, bh_cause = _compute_badhole_cause_mask(df)
    bh_present = any(
        c in df.columns for c in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG", "BH_FLAG")
    )
    bh_flagged = int(np.sum(bh_bool))
    bh_reason_counts = {
        label: int(np.sum((bh_cause & bit) != 0))
        for bit, label in BADHOLE_CAUSE_BITS
        if int(np.sum((bh_cause & bit) != 0)) > 0
    }
    bh_meta = (
        cond_meta.get("badhole") if isinstance(cond_meta.get("badhole"), dict) else {}
    )
    badhole_stage_summary = {
        "present": bh_present,
        "flagged_count": bh_flagged,
        "flagged_pct": round(bh_flagged * 100.0 / n, 1) if n else 0.0,
        "reason_counts": bh_reason_counts,
        "dominant_reason": (
            max(bh_reason_counts.items(), key=lambda kv: kv[1])[0]
            if bh_reason_counts
            else ("Clean" if bh_present else "Not Run")
        ),
        "origin_scope": bh_meta.get("origin_scope"),
    }
    if bh_present and (want_all or stage == "badhole"):
        for s_idx, e_idx in _extract_contiguous_runs(bh_bool, depths):
            mask_union = int(np.bitwise_or.reduce(bh_cause[s_idx : e_idx + 1]))
            reasons = decode_bitmask(mask_union, BADHOLE_CAUSE_BITS) or ["Badhole"]
            dcali_seg = _numeric_arr(df, "DCALI" if "DCALI" in df.columns else None, n)[
                s_idx : e_idx + 1
            ]
            dcali_fin = dcali_seg[np.isfinite(dcali_seg)]
            intervals.append(
                {
                    "well_name": well_name,
                    "zone": _dominant_zone(zones, s_idx, e_idx),
                    "stage": "badhole",
                    "curve": "BADHOLE",
                    "top_md": _safe_float(depths[s_idx], 2),
                    "base_md": _safe_float(depths[e_idx], 2),
                    "top_tvd": _safe_float(tvd[s_idx], 2),
                    "base_tvd": _safe_float(tvd[e_idx], 2),
                    "sample_count": int(e_idx - s_idx + 1),
                    "severity": "flagged",
                    "mean_delta": _safe_float(np.mean(dcali_fin), 2)
                    if dcali_fin.size
                    else None,
                    "max_abs_delta": _safe_float(np.max(np.abs(dcali_fin)), 2)
                    if dcali_fin.size
                    else None,
                    "unit": "in" if dcali_fin.size else "",
                    "mean_conf": None,
                    "reasons": reasons,
                    "summary": f"BADHOLE: {', '.join(reasons)}",
                }
            )

    # ------------------------------------------------------------------
    # 3. Badhole Reconstruction (RHOB_DEN_CORR, NPHI_NEU_CORR, DTC_CORR, DTS_CORR)
    # ------------------------------------------------------------------
    bh_recon_curves: Dict[str, Dict[str, Any]] = {}
    bh_recon_present = False
    for raw_c, corr_c, flag_c, unit, tol in BH_RECON_SPECS:
        if corr_c not in df.columns:
            continue
        corr_v = _numeric_arr(df, corr_c, n)
        if not np.isfinite(corr_v).any():
            continue
        bh_recon_present = True
        raw_v = _numeric_arr(df, raw_c if raw_c in df.columns else None, n)
        fl_v = _numeric_arr(df, flag_c if flag_c in df.columns else None, n)
        delta_v = corr_v - raw_v
        if np.isfinite(fl_v).any():
            recon_mask = np.isfinite(fl_v) & (fl_v >= 0.5)
        else:
            recon_mask = np.isfinite(delta_v) & (np.abs(delta_v) > tol)
        rc_cnt = int(np.sum(recon_mask))
        dl_fin = delta_v[recon_mask & np.isfinite(delta_v)]
        bh_recon_curves[raw_c] = {
            "curve": raw_c,
            "corr_curve": corr_c,
            "reconstructed_count": rc_cnt,
            "reconstructed_pct": round(rc_cnt * 100.0 / n, 1) if n else 0.0,
            "mean_delta": _safe_float(np.mean(dl_fin), 4) if dl_fin.size else None,
            "p95_abs_delta": _safe_float(np.percentile(np.abs(dl_fin), 95), 4)
            if dl_fin.size
            else None,
            "unit": unit,
        }
        if want_all or stage == "bh_recon":
            for s_idx, e_idx in _extract_contiguous_runs(recon_mask, depths):
                seg_dl = delta_v[s_idx : e_idx + 1]
                seg_fin = seg_dl[np.isfinite(seg_dl)]
                intervals.append(
                    {
                        "well_name": well_name,
                        "zone": _dominant_zone(zones, s_idx, e_idx),
                        "stage": "bh_recon",
                        "curve": raw_c,
                        "top_md": _safe_float(depths[s_idx], 2),
                        "base_md": _safe_float(depths[e_idx], 2),
                        "top_tvd": _safe_float(tvd[s_idx], 2),
                        "base_tvd": _safe_float(tvd[e_idx], 2),
                        "sample_count": int(e_idx - s_idx + 1),
                        "severity": "reconstructed",
                        "mean_delta": _safe_float(np.mean(seg_fin), 4)
                        if seg_fin.size
                        else None,
                        "max_abs_delta": _safe_float(np.max(np.abs(seg_fin)), 4)
                        if seg_fin.size
                        else None,
                        "unit": unit,
                        "mean_conf": None,
                        "reasons": ["Badhole Reconstruction"],
                        "summary": f"{corr_c} spliced over badhole",
                    }
                )

    bh_recon_meta = (
        cond_meta.get("bh_recon") if isinstance(cond_meta.get("bh_recon"), dict) else {}
    )
    bh_recon_stage_summary = {
        "present": bh_recon_present,
        "curves": bh_recon_curves,
        "reconstructed_pct_max": max(
            (r["reconstructed_pct"] for r in bh_recon_curves.values()),
            default=0.0,
        ),
        "origin_scope": bh_recon_meta.get("origin_scope"),
        "method": bh_recon_meta.get("method"),
    }

    # ------------------------------------------------------------------
    # 4. Missing Data Imputation (*_IMP, *_IMP_FLAG)
    # ------------------------------------------------------------------
    imp_curves: Dict[str, Dict[str, Any]] = {}
    imp_present = False
    for col in sorted(df.columns):
        col_u = str(col).upper()
        if not col_u.endswith("_IMP") or col_u.endswith("_IMP_FLAG"):
            continue
        base_c = col_u[:-4]
        imp_v = _numeric_arr(df, col, n)
        if not np.isfinite(imp_v).any():
            continue
        imp_present = True
        flag_col = f"{base_c}_IMP_FLAG"
        fl_v = _numeric_arr(df, flag_col if flag_col in df.columns else None, n)
        raw_v = _numeric_arr(df, base_c if base_c in df.columns else None, n)
        if np.isfinite(fl_v).any():
            imp_mask = np.isfinite(fl_v) & (fl_v >= 0.5)
        else:
            imp_mask = np.isfinite(imp_v) & ~np.isfinite(raw_v)
        runs = _extract_contiguous_runs(imp_mask, depths)
        filled_cnt = int(np.sum(imp_mask))
        imp_curves[base_c] = {
            "curve": base_c,
            "imp_curve": col,
            "filled_count": filled_cnt,
            "filled_pct": round(filled_cnt * 100.0 / n, 1) if n else 0.0,
            "gap_count": len(runs),
            "unit": ENV_CURVE_UNITS.get(base_c, ""),
        }
        if want_all or stage == "imputation":
            for s_idx, e_idx in runs:
                intervals.append(
                    {
                        "well_name": well_name,
                        "zone": _dominant_zone(zones, s_idx, e_idx),
                        "stage": "imputation",
                        "curve": base_c,
                        "top_md": _safe_float(depths[s_idx], 2),
                        "base_md": _safe_float(depths[e_idx], 2),
                        "top_tvd": _safe_float(tvd[s_idx], 2),
                        "base_tvd": _safe_float(tvd[e_idx], 2),
                        "sample_count": int(e_idx - s_idx + 1),
                        "severity": "imputed",
                        "mean_delta": None,
                        "max_abs_delta": None,
                        "unit": ENV_CURVE_UNITS.get(base_c, ""),
                        "mean_conf": None,
                        "reasons": ["Missing Gap Imputed"],
                        "summary": f"{base_c}_IMP gap infill ({e_idx - s_idx + 1} pts)",
                    }
                )

    imp_meta = (
        cond_meta.get("imputation")
        if isinstance(cond_meta.get("imputation"), dict)
        else {}
    )
    imp_stage_summary = {
        "present": imp_present,
        "curves": imp_curves,
        "filled_pct_max": max(
            (r["filled_pct"] for r in imp_curves.values()), default=0.0
        ),
        "total_gaps": sum(r["gap_count"] for r in imp_curves.values()),
        "origin_scope": imp_meta.get("origin_scope"),
        "method": imp_meta.get("method"),
    }

    # ------------------------------------------------------------------
    # 5. Stratigraphic Normalization (*_NORM)
    # ------------------------------------------------------------------
    norm_curves: Dict[str, Dict[str, Any]] = {}
    norm_present = False
    for base_c in curves:
        norm_c = f"{base_c}_NORM"
        if norm_c not in df.columns:
            continue
        norm_v = _numeric_arr(df, norm_c, n)
        if not np.isfinite(norm_v).any():
            continue
        norm_present = True
        raw_c = f"{base_c}_ORI" if f"{base_c}_ORI" in df.columns else base_c
        raw_v = _numeric_arr(df, raw_c if raw_c in df.columns else None, n)
        dl = norm_v - raw_v
        dl_fin = dl[np.isfinite(dl)]
        norm_curves[base_c] = {
            "curve": base_c,
            "norm_curve": norm_c,
            "samples": int(np.sum(np.isfinite(norm_v))),
            "mean_delta": _safe_float(np.mean(dl_fin), 4) if dl_fin.size else None,
            "median_delta": _safe_float(np.median(dl_fin), 4) if dl_fin.size else None,
            "p95_abs_delta": _safe_float(np.percentile(np.abs(dl_fin), 95), 4)
            if dl_fin.size
            else None,
            "unit": ENV_CURVE_UNITS.get(base_c, ""),
        }
    norm_meta = cond_meta.get("norm") if isinstance(cond_meta.get("norm"), dict) else {}
    norm_stage_summary = {
        "present": norm_present,
        "curves": norm_curves,
        "origin_scope": norm_meta.get("origin_scope"),
    }

    # ------------------------------------------------------------------
    # 6. Raw Curve Edits / Alias / Clipping (*_ORI backups)
    # ------------------------------------------------------------------
    edit_curves: Dict[str, Dict[str, Any]] = {}
    edits_present = False
    for col in sorted(df.columns):
        col_u = str(col).upper()
        if not col_u.endswith("_ORI") or col_u in ("CPORE_ORI", "CPERM_ORI"):
            continue
        base_c = col_u[:-4]
        if base_c not in df.columns:
            continue
        ori_v = _numeric_arr(df, col, n)
        cur_v = _numeric_arr(df, base_c, n)
        both_fin = np.isfinite(ori_v) & np.isfinite(cur_v)
        changed = (both_fin & (np.abs(cur_v - ori_v) > 1e-6)) | (
            np.isfinite(ori_v) != np.isfinite(cur_v)
        )
        ch_cnt = int(np.sum(changed))
        edits_present = True
        prov_entry = (
            curve_prov.get(base_c) if isinstance(curve_prov.get(base_c), dict) else {}
        )
        edit_curves[base_c] = {
            "curve": base_c,
            "edited_count": ch_cnt,
            "edited_pct": round(ch_cnt * 100.0 / n, 1) if n else 0.0,
            "operation": prov_entry.get("operation") or "Edited (raw *_ORI preserved)",
            "origin": prov_entry.get("origin"),
        }
        if want_all or stage == "edits":
            for s_idx, e_idx in _extract_contiguous_runs(changed, depths):
                seg_dl = cur_v[s_idx : e_idx + 1] - ori_v[s_idx : e_idx + 1]
                seg_fin = seg_dl[np.isfinite(seg_dl)]
                intervals.append(
                    {
                        "well_name": well_name,
                        "zone": _dominant_zone(zones, s_idx, e_idx),
                        "stage": "edits",
                        "curve": base_c,
                        "top_md": _safe_float(depths[s_idx], 2),
                        "base_md": _safe_float(depths[e_idx], 2),
                        "top_tvd": _safe_float(tvd[s_idx], 2),
                        "base_tvd": _safe_float(tvd[e_idx], 2),
                        "sample_count": int(e_idx - s_idx + 1),
                        "severity": "edited",
                        "mean_delta": _safe_float(np.mean(seg_fin), 4)
                        if seg_fin.size
                        else None,
                        "max_abs_delta": _safe_float(np.max(np.abs(seg_fin)), 4)
                        if seg_fin.size
                        else None,
                        "unit": ENV_CURVE_UNITS.get(base_c, ""),
                        "mean_conf": None,
                        "reasons": [edit_curves[base_c]["operation"]],
                        "summary": f"{base_c}: {edit_curves[base_c]['operation']}",
                    }
                )

    edits_stage_summary = {
        "present": edits_present,
        "curves": edit_curves,
        "edited_curve_count": len(edit_curves),
    }

    # Prioritize highest-severity / thickest intervals if capped
    severity_rank = {
        "unreliable": 5,
        "flagged": 4,
        "reconstructed": 3,
        "corrected": 2,
        "imputed": 2,
        "edited": 1,
    }
    intervals.sort(
        key=lambda it: (
            -severity_rank.get(str(it.get("severity")), 0),
            -int(it.get("sample_count") or 0),
            float(it.get("top_md") or 0.0),
        )
    )
    intervals = intervals[:max_intervals]

    well_summary = {
        "well_name": well_name,
        "total_samples": n,
        "zones": sorted(
            {
                str(z)
                for z in zones
                if z is not None and str(z).strip() and str(z) != "nan"
            }
        ),
        "stages": {
            "env_corr": env_stage_summary,
            "badhole": badhole_stage_summary,
            "bh_recon": bh_recon_stage_summary,
            "imputation": imp_stage_summary,
            "norm": norm_stage_summary,
            "edits": edits_stage_summary,
        },
        "interval_count": len(intervals),
    }
    return well_summary, intervals


class ConditioningAuditRequest(BaseModel):
    """Request payload for unified multi-well conditioning audit."""

    well_names: Optional[List[str]] = Field(
        default=None,
        description="Optional subset of well names; defaults to all wells in the project.",
    )
    zones: Optional[List[str]] = Field(
        default=None,
        description="Optional zone filter (matches ZONES curve values).",
    )
    min_depth: Optional[float] = Field(
        default=None,
        description="Optional minimum measured depth filter [m].",
    )
    max_depth: Optional[float] = Field(
        default=None,
        description="Optional maximum measured depth filter [m].",
    )
    stage: Literal[
        "all", "env_corr", "badhole", "bh_recon", "imputation", "norm", "edits"
    ] = Field(
        default="all",
        description="Conditioning stage filter for interval extraction.",
    )
    curves: List[str] = Field(
        default_factory=lambda: list(DEFAULT_AUDIT_CURVES),
        description="Canonical petrophysical curve set to audit.",
    )
    max_intervals_per_well: int = Field(
        default=60,
        ge=5,
        le=300,
        description="Maximum contiguous flagged intervals returned per well.",
    )


@router.post(
    "/projects/{project_id}/conditioning-audit",
    summary="Audit borehole environmental corrections, badhole causes, reconstruction, imputation, normalization, and edits across wells",
    operation_id="audit_multi_well_conditioning_v1",
)
def audit_project_conditioning(
    req: ConditioningAuditRequest,
    ctx: AuthorizedProjectContext = Depends(require_project_role("viewer")),
) -> Dict[str, Any]:
    """Return a unified curve-derived conditioning audit across project wells."""
    well_headers: Dict[str, Dict[str, Any]] = {}
    selected_names: List[str] = []

    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=ctx.project_id)
        all_names = proj.get_well_names()
        well_filter = (
            {str(w).strip().lower() for w in req.well_names if str(w).strip()}
            if req.well_names
            else None
        )
        for wn in all_names:
            if well_filter is not None and wn.strip().lower() not in well_filter:
                continue
            selected_names.append(wn)
            well_obj = proj.get_well(wn)
            hdr = getattr(well_obj, "header_data", None)
            merged_hdr = dict(hdr) if isinstance(hdr, dict) else {}
            well_headers[wn] = merged_hdr

    # Overlay in-session ephemeral conditioning provenance (for unsaved previews)
    from quick_pp.app.backend.services.workspace import _ephemeral_well_headers

    for wn in selected_names:
        eph_hdr = _ephemeral_well_headers.get((ctx.project_id, wn))
        if isinstance(eph_hdr, dict):
            base = dict(well_headers.get(wn) or {})
            if isinstance(eph_hdr.get("conditioning_provenance"), dict):
                merged_cond = dict(base.get("conditioning_provenance") or {})
                merged_cond.update(eph_hdr["conditioning_provenance"])
                base["conditioning_provenance"] = merged_cond
            if isinstance(eph_hdr.get("curve_provenance"), dict):
                merged_cp = dict(base.get("curve_provenance") or {})
                merged_cp.update(eph_hdr["curve_provenance"])
                base["curve_provenance"] = merged_cp
            well_headers[wn] = base

    zone_filter = (
        {str(z).strip().lower() for z in req.zones if str(z).strip()}
        if req.zones
        else None
    )
    norm_curves = [
        str(c).strip().upper() for c in req.curves if str(c).strip()
    ] or list(DEFAULT_AUDIT_CURVES)

    wells_out: List[Dict[str, Any]] = []
    all_intervals: List[Dict[str, Any]] = []

    for wn in selected_names:
        df = _get_merged_dataframe_sync(ctx.project_id, wn)
        if df is None or df.empty:
            continue
        if "DEPTH" in df.columns:
            df = df.sort_values("DEPTH").reset_index(drop=True)
            d_num = pd.to_numeric(df["DEPTH"], errors="coerce")
            if req.min_depth is not None:
                df = df[d_num >= req.min_depth]
                d_num = pd.to_numeric(df["DEPTH"], errors="coerce")
            if req.max_depth is not None:
                df = df[d_num <= req.max_depth]
        if zone_filter is not None and "ZONES" in df.columns:
            z_series = df["ZONES"].fillna("").astype(str).str.strip().str.lower()
            df = df[z_series.isin(zone_filter)]
        df = df.reset_index(drop=True)
        if df.empty:
            continue

        w_summary, w_intervals = audit_well_dataframe(
            wn,
            df,
            stage=req.stage,
            curves=norm_curves,
            max_intervals=req.max_intervals_per_well,
            header_data=well_headers.get(wn),
        )
        wells_out.append(w_summary)
        all_intervals.extend(w_intervals)

    field_summary = {
        "well_count": len(wells_out),
        "wells_with_env_corr": sum(
            1 for w in wells_out if w["stages"]["env_corr"]["present"]
        ),
        "wells_with_badhole": sum(
            1 for w in wells_out if w["stages"]["badhole"]["present"]
        ),
        "wells_with_bh_recon": sum(
            1 for w in wells_out if w["stages"]["bh_recon"]["present"]
        ),
        "wells_with_imputation": sum(
            1 for w in wells_out if w["stages"]["imputation"]["present"]
        ),
        "wells_with_norm": sum(1 for w in wells_out if w["stages"]["norm"]["present"]),
        "wells_with_edits": sum(
            1 for w in wells_out if w["stages"]["edits"]["present"]
        ),
        "total_intervals": len(all_intervals),
    }

    return sanitize_json_value(
        {
            "project_id": ctx.project_id,
            "stage": req.stage,
            "curves": norm_curves,
            "field_summary": field_summary,
            "wells": wells_out,
            "intervals": all_intervals,
        }
    )
