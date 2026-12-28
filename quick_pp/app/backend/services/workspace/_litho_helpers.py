"""Workspace compute submodule: _litho_helpers."""

from typing import (
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np
import pandas as pd

from quick_pp.lithology import (
    apply_vsh_gr_transform,
    compute_vsh_gr_baselines,
    gr_index,
    normalize_vsh_gr_transform,
    shale_volume_sp,
    spectral_cgr,
)
from quick_pp.machine_learning.feature_engineering import (
    _normalize_tight_mineral,
    coal_flagging_from_df,
    tight_streak_flagging_from_df,
)

from ._common import (
    _ENHANCED_LOG_ALIASES,
    _HC_LOG_ALIASES,
    _fill_series_with_imputed,
    _resolve_depth_and_tvd_arrays,
    _resolve_log_column,
    _resolve_rhob_array,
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


def _resolve_multi_mineral_input_logs(
    df: pd.DataFrame,
    requested: List[str],
    use_hc_corrected: bool = False,
    use_enhanced: bool = False,
    use_imputed: bool = False,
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
            df,
            name,
            use_hc_corrected=use_hc_corrected,
            use_enhanced=use_enhanced,
            use_imputed=use_imputed,
        )
        if column is None:
            missing.append(name)
            continue
        logs[name] = _fill_series_with_imputed(
            df, pd.to_numeric(df[column], errors="coerce"), name, use_imputed
        )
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


def _multi_mineral_input_provenance(
    df: pd.DataFrame,
    requested: List[str],
    input_logs: Dict[str, pd.Series],
    use_hc_corrected: bool,
    use_enhanced: bool,
    bh_spliced_masks: Dict[str, pd.Series],
    pef_barite_rows: int = 0,
    use_imputed: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Describe which physical curve backs each multi-mineral input and why.

    Returns one entry per requested log (resolved column, source class, upstream
    conditioning, badhole-spliced and barite-masked row counts) plus warnings for
    silent fallbacks such as an HC-corrected curve that was requested but absent.
    """
    attrs = getattr(df, "attrs", {}) or {}
    raw_ori = {str(c).upper() for c in attrs.get("raw_ori_inputs", [])}
    imputed_inputs = {str(c).upper() for c in attrs.get("imputed_inputs", [])}
    normalized = {str(c).upper() for c in attrs.get("normalized_inputs", [])}
    qc_weighted = {str(c).upper() for c in attrs.get("qc_weighted_inputs", [])}

    provenance: List[Dict[str, Any]] = []
    warnings: List[str] = []
    for name in requested:
        column = _resolve_log_column(
            df,
            name,
            use_hc_corrected=use_hc_corrected,
            use_enhanced=use_enhanced,
            use_imputed=use_imputed,
        )
        col_u = str(column or "").upper()
        if not column:
            source = "missing"
        elif col_u.endswith("_ENH"):
            source = "enhanced"
        elif col_u.endswith("_HC"):
            source = "hc_corrected"
        elif col_u.endswith("_IMP"):
            source = "imputed"
        elif col_u == name:
            source = "raw"
        else:
            source = "alias"

        conditioning: List[str] = []
        if col_u in raw_ori:
            conditioning.append("raw_ori")
        if col_u in imputed_inputs or name in imputed_inputs or source == "imputed":
            conditioning.append("imputed")
        if col_u in normalized:
            conditioning.append("normalized")
        if col_u in qc_weighted:
            conditioning.append("env_corrected_or_qc_weighted")

        spliced = bh_spliced_masks.get(name)
        spliced_rows = int(spliced.sum()) if spliced is not None else 0
        series = input_logs.get(name)
        provenance.append(
            {
                "log": name,
                "column": column,
                "source": source,
                "conditioning": conditioning,
                "badhole_spliced_rows": spliced_rows,
                "barite_masked_rows": int(pef_barite_rows) if name == "PEF" else 0,
                "finite_rows": int(series.notna().sum()) if series is not None else 0,
                "used": series is not None,
            }
        )

        if name in _HC_LOG_ALIASES and use_hc_corrected:
            if source == "enhanced":
                warnings.append(
                    f"{name}: enhanced curve {column} takes precedence, so the HC "
                    f"correction ({_HC_LOG_ALIASES[name]}) is not applied to this input."
                )
            elif source != "hc_corrected":
                warnings.append(
                    f"{name}: HC correction requested but {_HC_LOG_ALIASES[name]} is not "
                    f"available; using {column}."
                )
        if name in _ENHANCED_LOG_ALIASES and use_enhanced and source != "enhanced":
            warnings.append(
                f"{name}: enhanced curve {_ENHANCED_LOG_ALIASES[name]} is not available; "
                f"using {column}."
            )
    return provenance, warnings


def _multi_mineral_per_log_misfit(
    out_df: pd.DataFrame, tool_sigma: Dict[str, float]
) -> List[Dict[str, Any]]:
    """Per-log misfit breakdown from the RESID_<LOG> normalized residual curves.

    For each log: RMS and mean (bias) of the normalized residual in sigma units,
    the share of the total sum of squared residuals, the sigma used, and the row count.
    A large positive bias means the measured log reads higher than the model can
    reconstruct (e.g. mineral endpoint too low, or unmodelled fluid effect).
    """
    rows: List[Dict[str, Any]] = []
    total_ss = 0.0
    for col in out_df.columns:
        if not str(col).startswith("RESID_"):
            continue
        log = str(col)[len("RESID_") :]
        r = pd.to_numeric(out_df[col], errors="coerce").dropna()
        if r.empty:
            continue
        ss = float((r**2).sum())
        total_ss += ss
        rows.append(
            {
                "log": log,
                "rms_sigma": round(float(np.sqrt((r**2).mean())), 3),
                "bias_sigma": round(float(r.mean()), 3),
                "sigma": tool_sigma.get(log),
                "count": int(r.size),
                "_ss": ss,
            }
        )
    for row in rows:
        row["share_pct"] = (
            round(100.0 * row.pop("_ss") / total_ss, 1) if total_ss > 0 else 0.0
        )
    rows.sort(key=lambda x: x["share_pct"], reverse=True)
    return rows


def _multi_mineral_determinacy_warnings(
    diagnostics: Dict[str, Any], minerals: List[str], has_rt: bool
) -> List[str]:
    """Warn when the selected minerals cannot be resolved by the selected log equations."""
    n_eq = diagnostics.get("n_equations")
    n_unk = diagnostics.get("n_unknowns")
    logs = diagnostics.get("linear_logs") or []
    if n_eq is None or n_unk is None:
        return []
    n_eq, n_unk = int(n_eq), int(n_unk)
    out: List[str] = []
    rt_note = (
        " RT only partitions pore fluid in stage 2 and does not constrain minerals."
        if has_rt
        else ""
    )
    if n_eq < n_unk:
        out.append(
            f"Under-determined: {len(logs)} log equations ({', '.join(logs)}) + closure = "
            f"{n_eq} < {n_unk} unknowns ({len(minerals)} minerals + porosity). Some volumes "
            f"are set by bounds, not by the data. Add logs (e.g. PEF, DTC, POTA, THOR) or "
            f"deselect {n_unk - n_eq} mineral(s).{rt_note}"
        )
    elif n_eq == n_unk:
        out.append(
            f"Exactly determined: {n_eq} equations for {n_unk} unknowns leaves no redundancy, "
            f"so the χ² misfit stays near zero and cannot reveal a wrong mineral set.{rt_note}"
        )
    return out


def _compute_coal_mask_with_diagnostics(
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
    coal_exclude_washout: bool = True,
    coal_washout_dcali: float = 1.5,
    coal_drho_max: Optional[float] = 0.15,
    coal_gr_max: Optional[float] = 85.0,
    coal_rt_min: Optional[float] = 5.0,
    coal_rt_contrast_min: float = 1.5,
    coal_dtc_min: Optional[float] = 105.0,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """Compute boolean mask and QC diagnostics for coal intervals using multi-log
    density-neutron, GR/CGR, RT (absolute + thin-bed contrast), DTC/PEF, and
    caliper/DRHO borehole-quality guards.
    """
    empty_diag: Dict[str, Any] = {
        "candidates": 0,
        "rejected_washout": 0,
        "rejected_gr": 0,
        "rejected_rt": 0,
        "rescued_washout_coal": 0,
        "base_count": 0,
        "final_count": 0,
        "guards_active": {
            "washout": False,
            "gr": False,
            "rt": False,
            "dtc": False,
            "pef": False,
        },
    }
    if not enable_coal_flagging:
        return pd.Series(False, index=df.index, dtype=bool), empty_diag
    nphi_col = _resolve_log_column(df, "NPHI", use_hc_corrected=False)
    rhob_col = _resolve_log_column(df, "RHOB", use_hc_corrected=False)
    if nphi_col is None or rhob_col is None:
        return pd.Series(False, index=df.index, dtype=bool), empty_diag

    # Prefer uranium-free CGR when available so U-bearing coals aren't falsely rejected
    gr_col = _resolve_log_column(df, "CGR", use_hc_corrected=False)
    if gr_col is None or not pd.to_numeric(df[gr_col], errors="coerce").notna().any():
        gr_col = _resolve_log_column(df, "GR", use_hc_corrected=False)
    rt_col = _resolve_log_column(df, "RT", use_hc_corrected=False)

    return coal_flagging_from_df(
        df,
        rhob_threshold=float(coal_rhob_max),
        nphi_threshold=float(coal_nphi_min),
        window_size=max(int(coal_window_size), 3),
        trend_factor=max(float(coal_trend_factor), 0.0),
        include_extreme=True,
        gr_max=float(coal_gr_max) if coal_gr_max is not None else None,
        rt_min=float(coal_rt_min) if coal_rt_min is not None else None,
        rt_contrast_min=max(float(coal_rt_contrast_min), 0.0),
        dtc_min=float(coal_dtc_min) if coal_dtc_min is not None else None,
        washout_dcali=float(coal_washout_dcali),
        drho_max=float(coal_drho_max) if coal_drho_max is not None else None,
        exclude_washout=bool(coal_exclude_washout),
        buffer_pts=max(int(coal_buffer_pts), 0),
        bridge_gap=max(int(coal_bridge_gap), 0),
        adaptive_shoulder=bool(coal_adaptive_shoulder),
        max_adaptive_pts=max(int(coal_max_adaptive_pts), 0),
        rhob_shoulder_max=min(float(coal_rhob_max) + 0.35, 2.40),
        nphi_col=nphi_col,
        rhob_col=rhob_col,
        gr_col=gr_col,
        rt_col=rt_col,
    )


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
    coal_exclude_washout: bool = True,
    coal_washout_dcali: float = 1.5,
    coal_drho_max: Optional[float] = 0.15,
    coal_gr_max: Optional[float] = 85.0,
    coal_rt_min: Optional[float] = 5.0,
    coal_rt_contrast_min: float = 1.5,
    coal_dtc_min: Optional[float] = 105.0,
) -> pd.Series:
    """Compute boolean mask for coal intervals using multi-log NPHI/RHOB, GR/CGR, RT,
    DTC/PEF, and borehole-quality (DCALI/DRHO) guards with shoulder refinement.
    """
    mask, _ = _compute_coal_mask_with_diagnostics(
        df,
        enable_coal_flagging=enable_coal_flagging,
        coal_rhob_max=coal_rhob_max,
        coal_nphi_min=coal_nphi_min,
        coal_window_size=coal_window_size,
        coal_trend_factor=coal_trend_factor,
        coal_buffer_pts=coal_buffer_pts,
        coal_bridge_gap=coal_bridge_gap,
        coal_adaptive_shoulder=coal_adaptive_shoulder,
        coal_max_adaptive_pts=coal_max_adaptive_pts,
        coal_exclude_washout=coal_exclude_washout,
        coal_washout_dcali=coal_washout_dcali,
        coal_drho_max=coal_drho_max,
        coal_gr_max=coal_gr_max,
        coal_rt_min=coal_rt_min,
        coal_rt_contrast_min=coal_rt_contrast_min,
        coal_dtc_min=coal_dtc_min,
    )
    return mask


def _coal_kwargs_from_req(req: Any) -> Dict[str, Any]:
    """Extract unified coal-flagging kwargs from any workspace request object."""
    return {
        "coal_rhob_max": req.coal_rhob_max,
        "coal_nphi_min": req.coal_nphi_min,
        "coal_window_size": req.coal_window_size,
        "coal_trend_factor": req.coal_trend_factor,
        "coal_buffer_pts": req.coal_buffer_pts,
        "coal_bridge_gap": req.coal_bridge_gap,
        "coal_adaptive_shoulder": req.coal_adaptive_shoulder,
        "coal_exclude_washout": req.coal_exclude_washout,
        "coal_washout_dcali": req.coal_washout_dcali,
        "coal_drho_max": getattr(req, "coal_drho_max", 0.15),
        "coal_gr_max": req.coal_gr_max,
        "coal_rt_min": getattr(req, "coal_rt_min", 5.0),
        "coal_rt_contrast_min": getattr(req, "coal_rt_contrast_min", 1.5),
        "coal_dtc_min": getattr(req, "coal_dtc_min", 105.0),
    }


_TIGHT_MINERAL_TO_COL: Dict[str, str] = {
    "CALCITE": "VCALC",
    "DOLOMITE": "VDOLO",
    "ANHYDRITE": "VANHY",
    "ANKERITE": "VANKE",
    "SIDERITE": "VSIDE",
}


def _tight_kwargs_from_req(req: Any) -> Dict[str, Any]:
    """Extract unified tight/cement-streak flagging kwargs from any workspace request object."""
    fluid_pt = getattr(req, "fluid_point", None) or getattr(req, "water_point", None)
    rho_fl = 1.0
    if (
        isinstance(fluid_pt, (list, tuple))
        and len(fluid_pt) == 2
        and fluid_pt[1] is not None
    ):
        try:
            rho_fl = float(fluid_pt[1])
        except (TypeError, ValueError):
            rho_fl = 1.0
    return {
        "rhob_min": float(getattr(req, "tight_rhob_min", 2.66)),
        "nphi_max": float(getattr(req, "tight_nphi_max", 0.10)),
        "rhomaa_min": float(getattr(req, "tight_rhomaa_min", 2.68)),
        "rho_fluid": rho_fl,
        "gr_max": getattr(req, "tight_gr_max", 75.0),
        "gr_shale_nphi_min": getattr(req, "tight_gr_shale_nphi_min", None),
        "pef_min": getattr(req, "tight_pef_min", None),
        "rt_min": getattr(req, "tight_rt_min", None),
        "dtc_max": getattr(req, "tight_dtc_max", None),
        "sonic_candidate": bool(getattr(req, "tight_sonic_candidate", False)),
        "rhob_sonic_min": float(getattr(req, "tight_rhob_sonic_min", 2.52)),
        "exclude_badhole": bool(getattr(req, "tight_exclude_badhole", True)),
        "bridge_gap": int(getattr(req, "tight_bridge_gap", 1)),
        "mineral_mode": _normalize_tight_mineral(
            getattr(req, "tight_mineral", "CALCITE"), default="CALCITE"
        ),
    }


def _resolve_baseline_tight_mask_with_diagnostics(
    df: pd.DataFrame,
    enable_tight_flagging: bool = False,
    badhole_mask: Optional[pd.Series] = None,
    coal_mask: Optional[pd.Series] = None,
    pef_barite_mask: Optional[pd.Series] = None,
    nphi_col: Optional[str] = None,
    rhob_col: Optional[str] = None,
    **tight_kwargs: Any,
) -> Tuple[pd.Series, pd.Series, Optional[Dict[str, Any]]]:
    """Resolve pristine baseline tight/cement-streak mask, per-row minerals, and QC diagnostics."""
    if enable_tight_flagging:
        return tight_streak_flagging_from_df(
            df,
            badhole_mask=badhole_mask,
            coal_mask=coal_mask,
            pef_barite_mask=pef_barite_mask,
            nphi_col=nphi_col,
            rhob_col=rhob_col,
            **tight_kwargs,
        )
    return (
        pd.Series(False, index=df.index, dtype=bool),
        pd.Series("", index=df.index, dtype=object),
        None,
    )


def _resolve_baseline_coal_mask_with_diagnostics(
    df: pd.DataFrame,
    enable_coal_flagging: bool = False,
    coal_rhob_max: float = 2.0,
    coal_nphi_min: float = 0.30,
    coal_window_size: int = 41,
    coal_trend_factor: float = 0.05,
    coal_buffer_pts: int = 1,
    coal_bridge_gap: int = 2,
    coal_adaptive_shoulder: bool = True,
    coal_exclude_washout: bool = True,
    coal_washout_dcali: float = 1.5,
    coal_drho_max: Optional[float] = 0.15,
    coal_gr_max: Optional[float] = 85.0,
    coal_rt_min: Optional[float] = 5.0,
    coal_rt_contrast_min: float = 1.5,
    coal_dtc_min: Optional[float] = 105.0,
) -> Tuple[pd.Series, Optional[Dict[str, Any]]]:
    """Resolve pristine baseline coal mask and optional multi-log QC diagnostics."""
    if enable_coal_flagging:
        return _compute_coal_mask_with_diagnostics(
            df,
            enable_coal_flagging=True,
            coal_rhob_max=coal_rhob_max,
            coal_nphi_min=coal_nphi_min,
            coal_window_size=coal_window_size,
            coal_trend_factor=coal_trend_factor,
            coal_buffer_pts=coal_buffer_pts,
            coal_bridge_gap=coal_bridge_gap,
            coal_adaptive_shoulder=coal_adaptive_shoulder,
            coal_exclude_washout=coal_exclude_washout,
            coal_washout_dcali=coal_washout_dcali,
            coal_drho_max=coal_drho_max,
            coal_gr_max=coal_gr_max,
            coal_rt_min=coal_rt_min,
            coal_rt_contrast_min=coal_rt_contrast_min,
            coal_dtc_min=coal_dtc_min,
        )
    return pd.Series(False, index=df.index, dtype=bool), None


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
    coal_exclude_washout: bool = True,
    coal_washout_dcali: float = 1.5,
    coal_drho_max: Optional[float] = 0.15,
    coal_gr_max: Optional[float] = 85.0,
    coal_rt_min: Optional[float] = 5.0,
    coal_rt_contrast_min: float = 1.5,
    coal_dtc_min: Optional[float] = 105.0,
) -> pd.Series:
    """Resolve pristine baseline boolean mask for coal intervals prior to interactive manual overrides."""
    mask, _ = _resolve_baseline_coal_mask_with_diagnostics(
        df,
        enable_coal_flagging=enable_coal_flagging,
        coal_rhob_max=coal_rhob_max,
        coal_nphi_min=coal_nphi_min,
        coal_window_size=coal_window_size,
        coal_trend_factor=coal_trend_factor,
        coal_buffer_pts=coal_buffer_pts,
        coal_bridge_gap=coal_bridge_gap,
        coal_adaptive_shoulder=coal_adaptive_shoulder,
        coal_exclude_washout=coal_exclude_washout,
        coal_washout_dcali=coal_washout_dcali,
        coal_drho_max=coal_drho_max,
        coal_gr_max=coal_gr_max,
        coal_rt_min=coal_rt_min,
        coal_rt_contrast_min=coal_rt_contrast_min,
        coal_dtc_min=coal_dtc_min,
    )
    return mask


def _apply_litho_manual_overrides(
    df: pd.DataFrame,
    coal_mask: pd.Series,
    badhole_mask: pd.Series,
    tight_mask: Optional[pd.Series],
    tight_minerals: Optional[pd.Series],
    manual_overrides: Optional[List[Dict[str, Any]]],
    default_tight_mineral: str = "CALCITE",
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Apply interactive manual depth-interval overrides to coal, badhole, and tight/cement masks.

    Precedence: COAL > TIGHT > BADHOLE.
    """
    coal_out = coal_mask.copy()
    bh_out = badhole_mask.copy()
    tight_out = (
        tight_mask.copy()
        if tight_mask is not None
        else pd.Series(False, index=df.index, dtype=bool)
    )
    min_out = (
        tight_minerals.copy()
        if tight_minerals is not None
        else pd.Series("", index=df.index, dtype=object)
    )
    fallback_min = _normalize_tight_mineral(default_tight_mineral, default="CALCITE")
    if fallback_min == "AUTO":
        fallback_min = "CALCITE"

    if not manual_overrides or "DEPTH" not in df.columns:
        tight_out = tight_out & (~coal_out)
        min_out.loc[~tight_out] = ""
        return coal_out, bh_out, tight_out, min_out

    depth_series = pd.to_numeric(df["DEPTH"], errors="coerce")
    for ov in manual_overrides:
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

        c_mode = str(ov.get("coalMode") or ov.get("coal_mode") or "").lower().strip()
        bh_mode_ov = (
            str(ov.get("badholeMode") or ov.get("badhole_mode") or "").lower().strip()
        )
        t_mode = str(ov.get("tightMode") or ov.get("tight_mode") or "").lower().strip()
        t_min_raw = ov.get("tightMineral") or ov.get("tight_mineral")
        target = str(ov.get("target") or ov.get("flag_type") or "").upper().strip()
        action = str(ov.get("action") or "").lower().strip()
        if target in ("COAL", "BOTH"):
            c_mode = action or "flag"
        if target in ("BADHOLE", "BOTH"):
            bh_mode_ov = action or "flag"
        if target in ("TIGHT", "CALCITE", "CEMENT"):
            t_mode = action or "flag"
            if target == "CALCITE" and not t_min_raw:
                t_min_raw = "CALCITE"

        if c_mode in ("flag", "force_coal", "coal", "1", "true"):
            coal_out.loc[mask] = True
        elif c_mode in ("clear", "clear_coal", "not_coal", "0", "false"):
            coal_out.loc[mask] = False

        if bh_mode_ov in ("flag", "force_badhole", "badhole", "1", "true"):
            bh_out.loc[mask] = True
        elif bh_mode_ov in (
            "clear",
            "clear_badhole",
            "good_hole",
            "0",
            "false",
        ):
            bh_out.loc[mask] = False

        if t_mode in ("flag", "force_tight", "tight", "calcite", "cement", "1", "true"):
            resolved_min = (
                _normalize_tight_mineral(t_min_raw, default=fallback_min)
                if t_min_raw
                else fallback_min
            )
            if resolved_min == "AUTO":
                resolved_min = fallback_min
            tight_out.loc[mask] = True
            min_out.loc[mask] = resolved_min
        elif t_mode in ("clear", "clear_tight", "not_tight", "0", "false"):
            tight_out.loc[mask] = False
            min_out.loc[mask] = ""

    # Enforce strict precedence: COAL > TIGHT
    tight_out = tight_out & (~coal_out)
    min_out.loc[~tight_out] = ""
    return coal_out, bh_out, tight_out, min_out


def _apply_coal_badhole_manual_overrides(
    df: pd.DataFrame,
    coal_mask: pd.Series,
    badhole_mask: pd.Series,
    manual_overrides: Optional[List[Dict[str, Any]]],
) -> Tuple[pd.Series, pd.Series]:
    """Apply interactive manual depth-interval overrides to coal and badhole boolean masks."""
    coal_out, bh_out, _, _ = _apply_litho_manual_overrides(
        df, coal_mask, badhole_mask, None, None, manual_overrides
    )
    return coal_out, bh_out


def _compute_gamma_vsh_from_series(
    gr_s: pd.Series,
    df: pd.DataFrame,
    *,
    clean_top: Optional[float],
    shale_top: Optional[float],
    clean_bottom: Optional[float] = None,
    shale_bottom: Optional[float] = None,
    baseline_mode: str = "constant",
    intervals: Optional[Sequence[Any]] = None,
    depth_basis: str = "md",
    transform: str = "linear",
    rho_shale: float = 2.65,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Compute ``(vsh, igr, clean_line, shale_line)`` from a raw gamma-like series."""
    idx = df.index
    vsh_out = pd.Series(np.nan, index=idx, dtype=float)
    igr_out = pd.Series(np.nan, index=idx, dtype=float)
    clean_out = pd.Series(np.nan, index=idx, dtype=float)
    shale_out = pd.Series(np.nan, index=idx, dtype=float)

    valid_gr = gr_s.notna()
    if not valid_gr.any():
        return vsh_out, igr_out, clean_out, shale_out

    canonical_transform = normalize_vsh_gr_transform(transform)
    depth_arr, tvd_arr = _resolve_depth_and_tvd_arrays(df)
    clean_arr, shale_arr, iv_transforms = compute_vsh_gr_baselines(
        depth_arr,
        gr_clean=clean_top,
        gr_shale=shale_top,
        gr_clean_bottom=clean_bottom,
        gr_shale_bottom=shale_bottom,
        baseline_mode=baseline_mode,
        intervals=intervals,
        depth_basis=depth_basis,
        tvd=tvd_arr,
    )

    gr_arr = gr_s.to_numpy(dtype=float)
    span_arr = shale_arr - clean_arr
    has_valid_baseline = (
        np.isfinite(clean_arr) & np.isfinite(shale_arr) & (span_arr > 1e-6)
    )

    if np.any(has_valid_baseline & valid_gr.to_numpy(dtype=bool)):
        clean_out = pd.Series(clean_arr, index=idx, dtype=float)
        shale_out = pd.Series(shale_arr, index=idx, dtype=float)
        igr_arr = np.full(len(df), np.nan, dtype=float)
        eval_mask = has_valid_baseline & valid_gr.to_numpy(dtype=bool)
        igr_arr[eval_mask] = np.clip(
            (gr_arr[eval_mask] - clean_arr[eval_mask]) / span_arr[eval_mask], 0.0, 1.0
        )
    else:
        igr_arr = np.full(len(df), np.nan, dtype=float)
        valid_np = valid_gr.to_numpy(dtype=bool)
        igr_arr[valid_np] = np.clip(
            np.asarray(gr_index(gr_arr[valid_np]), dtype=float).ravel(), 0.0, 1.0
        )

    rhob_arr = (
        _resolve_rhob_array(df) if canonical_transform == "density_ratio" else None
    )
    vsh_arr = np.asarray(
        apply_vsh_gr_transform(
            igr_arr,
            method=canonical_transform,
            rhob=rhob_arr,
            rho_shale=rho_shale,
        ),
        dtype=float,
    )

    # Apply any per-interval transform overrides cleanly
    has_iv_override = any(t is not None for t in iv_transforms)
    if has_iv_override:
        rhob_full = _resolve_rhob_array(df)
        for tr_name in {t for t in iv_transforms if t is not None}:
            tr_mask = np.array([t == tr_name for t in iv_transforms], dtype=bool)
            if not np.any(tr_mask):
                continue
            vsh_arr[tr_mask] = np.asarray(
                apply_vsh_gr_transform(
                    igr_arr[tr_mask],
                    method=tr_name,
                    rhob=rhob_full[tr_mask] if rhob_full is not None else None,
                    rho_shale=rho_shale,
                ),
                dtype=float,
            )

    igr_out = pd.Series(igr_arr, index=idx, dtype=float).clip(0.0, 1.0)
    vsh_out = pd.Series(vsh_arr, index=idx, dtype=float).clip(0.0, 1.0)
    return vsh_out, igr_out, clean_out, shale_out


def _compute_vsh_gr_bundle(
    df: pd.DataFrame,
    gr_clean: Optional[float] = None,
    gr_clay: Optional[float] = None,
    use_enhanced: bool = False,
    use_imputed: bool = False,
    gamma_source: str = "gr",
    gamma_curve: str = "CGR",
    thorium_curve: str = "THOR",
    potassium_curve: str = "POTA",
    gamma_clean: Optional[float] = None,
    gamma_shale: Optional[float] = None,
    cgr_th_coefficient: float = 4.0,
    cgr_k_coefficient: float = 16.0,
    sp_curve: str = "SP",
    sp_clean: Optional[float] = None,
    sp_shale: Optional[float] = None,
    sp_detrend: bool = True,
    sp_polarity: str = "normal",
    vsh_gr_transform: str = "linear",
    vsh_gr_baseline_mode: str = "constant",
    gr_clean_bottom: Optional[float] = None,
    gr_shale_bottom: Optional[float] = None,
    gamma_clean_bottom: Optional[float] = None,
    gamma_shale_bottom: Optional[float] = None,
    vsh_gr_intervals: Optional[Sequence[Any]] = None,
    vsh_gr_depth_basis: str = "md",
    vsh_gr_rho_shale: float = 2.65,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Compute calibrated ``(VSH_GR, IGR, GR_CLEAN_LINE, GR_SHALE_LINE)`` in [0, 1].

    Supports nonlinear GR transforms (Linear, Larionov Tertiary/Older, Clavier, Steiber,
    Density-Ratio), constant/top-bottom/interval baselines (MD or TVD), spectral CGR,
    SP (always linear), and ``min(GR, SP)``.
    """
    nan_s = pd.Series(np.nan, index=df.index, dtype=float)
    source = (gamma_source or "gr").strip().lower()

    if source in ("sp", "min_gr_sp"):
        sp_name = (sp_curve or "SP").strip().upper()
        vsh_sp = nan_s.copy()
        if sp_name in df.columns:
            sp_s = pd.to_numeric(df[sp_name], errors="coerce")
            depth_s = (
                pd.to_numeric(df["DEPTH"], errors="coerce")
                if "DEPTH" in df.columns
                else None
            )
            if sp_s.notna().any():
                vsh_sp_arr = shale_volume_sp(
                    sp_s.to_numpy(dtype=float),
                    sp_clean=sp_clean,
                    sp_shale=sp_shale,
                    detrend_baseline=bool(sp_detrend),
                    depth=depth_s.to_numpy(dtype=float)
                    if depth_s is not None
                    else None,
                    polarity=sp_polarity,
                )
                vsh_sp = pd.Series(vsh_sp_arr, index=df.index, dtype=float).clip(
                    0.0, 1.0
                )
        if source == "sp":
            return vsh_sp, vsh_sp.copy(), nan_s.copy(), nan_s.copy()

        vsh_gr, igr_gr, clean_line, shale_line = _compute_vsh_gr_bundle(
            df,
            gr_clean=gr_clean,
            gr_clay=gr_clay,
            use_enhanced=use_enhanced,
            use_imputed=use_imputed,
            gamma_source="gr",
            gamma_clean=gamma_clean,
            gamma_shale=gamma_shale,
            vsh_gr_transform=vsh_gr_transform,
            vsh_gr_baseline_mode=vsh_gr_baseline_mode,
            gr_clean_bottom=gr_clean_bottom,
            gr_shale_bottom=gr_shale_bottom,
            vsh_gr_intervals=vsh_gr_intervals,
            vsh_gr_depth_basis=vsh_gr_depth_basis,
            vsh_gr_rho_shale=vsh_gr_rho_shale,
        )
        both = vsh_gr.notna() & vsh_sp.notna()
        combined = vsh_gr.copy()
        combined.loc[both] = np.minimum(vsh_gr.loc[both], vsh_sp.loc[both])
        combined = combined.where(combined.notna(), vsh_sp).clip(0.0, 1.0)
        return combined, igr_gr, clean_line, shale_line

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
            clean_bot = (
                gamma_clean_bottom
                if gamma_clean_bottom is not None
                else gr_clean_bottom
            )
            shale_bot = (
                gamma_shale_bottom
                if gamma_shale_bottom is not None
                else gr_shale_bottom
            )
            if gr_s.notna().any():
                return _compute_gamma_vsh_from_series(
                    gr_s,
                    df,
                    clean_top=clean,
                    shale_top=shale,
                    clean_bottom=clean_bot,
                    shale_bottom=shale_bot,
                    baseline_mode=vsh_gr_baseline_mode,
                    intervals=vsh_gr_intervals,
                    depth_basis=vsh_gr_depth_basis,
                    transform=vsh_gr_transform,
                    rho_shale=vsh_gr_rho_shale,
                )

    elif source == "cgr":
        curve_name = (gamma_curve or "CGR").strip().upper()
        if curve_name in df.columns:
            gr_s = pd.to_numeric(df[curve_name], errors="coerce")
            clean = gamma_clean if gamma_clean is not None else gr_clean
            shale = gamma_shale if gamma_shale is not None else gr_clay
            clean_bot = (
                gamma_clean_bottom
                if gamma_clean_bottom is not None
                else gr_clean_bottom
            )
            shale_bot = (
                gamma_shale_bottom
                if gamma_shale_bottom is not None
                else gr_shale_bottom
            )
            if gr_s.notna().any():
                return _compute_gamma_vsh_from_series(
                    gr_s,
                    df,
                    clean_top=clean,
                    shale_top=shale,
                    clean_bottom=clean_bot,
                    shale_bottom=shale_bot,
                    baseline_mode=vsh_gr_baseline_mode,
                    intervals=vsh_gr_intervals,
                    depth_basis=vsh_gr_depth_basis,
                    transform=vsh_gr_transform,
                    rho_shale=vsh_gr_rho_shale,
                )

    gr_col = (
        _resolve_log_column(
            df,
            "GR",
            use_hc_corrected=False,
            use_enhanced=use_enhanced,
            use_imputed=use_imputed,
        )
        or "GR"
    )
    clean = gr_clean if gr_clean is not None else gamma_clean
    shale = gr_clay if gr_clay is not None else gamma_shale
    clean_bot = gr_clean_bottom if gr_clean_bottom is not None else gamma_clean_bottom
    shale_bot = gr_shale_bottom if gr_shale_bottom is not None else gamma_shale_bottom
    has_explicit_gr_config = (
        (vsh_gr_baseline_mode == "intervals" and bool(vsh_gr_intervals))
        or (
            clean is not None
            and shale is not None
            and abs(float(shale) - float(clean)) > 1e-6
        )
        or (
            normalize_vsh_gr_transform(vsh_gr_transform) != "linear"
            and gr_col in df.columns
        )
    )
    if gr_col in df.columns and has_explicit_gr_config:
        gr_s = _fill_series_with_imputed(
            df, pd.to_numeric(df[gr_col], errors="coerce"), "GR", use_imputed
        )
        if gr_s.notna().any():
            return _compute_gamma_vsh_from_series(
                gr_s,
                df,
                clean_top=clean,
                shale_top=shale,
                clean_bottom=clean_bot,
                shale_bottom=shale_bot,
                baseline_mode=vsh_gr_baseline_mode,
                intervals=vsh_gr_intervals,
                depth_basis=vsh_gr_depth_basis,
                transform=vsh_gr_transform,
                rho_shale=vsh_gr_rho_shale,
            )
    if "VSH_GR" in df.columns:
        vsh_existing = pd.to_numeric(df["VSH_GR"], errors="coerce")
        if vsh_existing.notna().any():
            clipped = vsh_existing.clip(0.0, 1.0)
            return clipped, clipped.copy(), nan_s.copy(), nan_s.copy()
    if gr_col not in df.columns:
        return nan_s, nan_s.copy(), nan_s.copy(), nan_s.copy()
    gr_s = _fill_series_with_imputed(
        df, pd.to_numeric(df[gr_col], errors="coerce"), "GR", use_imputed
    )
    if not gr_s.notna().any():
        return nan_s, nan_s.copy(), nan_s.copy(), nan_s.copy()
    return _compute_gamma_vsh_from_series(
        gr_s,
        df,
        clean_top=clean,
        shale_top=shale,
        clean_bottom=clean_bot,
        shale_bottom=shale_bot,
        baseline_mode=vsh_gr_baseline_mode,
        intervals=vsh_gr_intervals,
        depth_basis=vsh_gr_depth_basis,
        transform=vsh_gr_transform,
        rho_shale=vsh_gr_rho_shale,
    )


def _compute_vsh_gr_series(
    df: pd.DataFrame,
    gr_clean: Optional[float] = None,
    gr_clay: Optional[float] = None,
    use_enhanced: bool = False,
    use_imputed: bool = False,
    gamma_source: str = "gr",
    gamma_curve: str = "CGR",
    thorium_curve: str = "THOR",
    potassium_curve: str = "POTA",
    gamma_clean: Optional[float] = None,
    gamma_shale: Optional[float] = None,
    cgr_th_coefficient: float = 4.0,
    cgr_k_coefficient: float = 16.0,
    sp_curve: str = "SP",
    sp_clean: Optional[float] = None,
    sp_shale: Optional[float] = None,
    sp_detrend: bool = True,
    sp_polarity: str = "normal",
    vsh_gr_transform: str = "linear",
    vsh_gr_baseline_mode: str = "constant",
    gr_clean_bottom: Optional[float] = None,
    gr_shale_bottom: Optional[float] = None,
    gamma_clean_bottom: Optional[float] = None,
    gamma_shale_bottom: Optional[float] = None,
    vsh_gr_intervals: Optional[Sequence[Any]] = None,
    vsh_gr_depth_basis: str = "md",
    vsh_gr_rho_shale: float = 2.65,
) -> pd.Series:
    """Compute calibrated VSH series in [0, 1] from GR, CGR, derived CGR, SP, or min(GR, SP)."""
    vsh_s, _, _, _ = _compute_vsh_gr_bundle(
        df,
        gr_clean=gr_clean,
        gr_clay=gr_clay,
        use_enhanced=use_enhanced,
        use_imputed=use_imputed,
        gamma_source=gamma_source,
        gamma_curve=gamma_curve,
        thorium_curve=thorium_curve,
        potassium_curve=potassium_curve,
        gamma_clean=gamma_clean,
        gamma_shale=gamma_shale,
        cgr_th_coefficient=cgr_th_coefficient,
        cgr_k_coefficient=cgr_k_coefficient,
        sp_curve=sp_curve,
        sp_clean=sp_clean,
        sp_shale=sp_shale,
        sp_detrend=sp_detrend,
        sp_polarity=sp_polarity,
        vsh_gr_transform=vsh_gr_transform,
        vsh_gr_baseline_mode=vsh_gr_baseline_mode,
        gr_clean_bottom=gr_clean_bottom,
        gr_shale_bottom=gr_shale_bottom,
        gamma_clean_bottom=gamma_clean_bottom,
        gamma_shale_bottom=gamma_shale_bottom,
        vsh_gr_intervals=vsh_gr_intervals,
        vsh_gr_depth_basis=vsh_gr_depth_basis,
        vsh_gr_rho_shale=vsh_gr_rho_shale,
    )
    return vsh_s


def _compute_vsh_bundle_from_request(
    df: pd.DataFrame,
    req: Any,
    use_enhanced: bool = False,
    use_imputed: Optional[bool] = None,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    eff_imp = (
        bool(use_imputed)
        if use_imputed is not None
        else bool(getattr(req, "use_imputed_logs", False))
    )
    return _compute_vsh_gr_bundle(
        df,
        gr_clean=getattr(req, "gr_clean", None),
        gr_clay=getattr(req, "gr_clay", None),
        use_enhanced=use_enhanced,
        use_imputed=eff_imp,
        gamma_source=getattr(req, "gamma_source", "gr"),
        gamma_curve=getattr(req, "gamma_curve", "CGR"),
        thorium_curve=getattr(req, "thorium_curve", "THOR"),
        potassium_curve=getattr(req, "potassium_curve", "POTA"),
        gamma_clean=getattr(req, "gamma_clean", None),
        gamma_shale=getattr(req, "gamma_shale", None),
        cgr_th_coefficient=getattr(req, "cgr_th_coefficient", 4.0),
        cgr_k_coefficient=getattr(req, "cgr_k_coefficient", 16.0),
        sp_curve=getattr(req, "sp_curve", "SP"),
        sp_clean=getattr(req, "sp_clean", None),
        sp_shale=getattr(req, "sp_shale", None),
        sp_detrend=getattr(req, "sp_detrend", True),
        sp_polarity=getattr(req, "sp_polarity", "normal"),
        vsh_gr_transform=getattr(req, "vsh_gr_transform", "linear"),
        vsh_gr_baseline_mode=getattr(req, "vsh_gr_baseline_mode", "constant"),
        gr_clean_bottom=getattr(req, "gr_clean_bottom", None),
        gr_shale_bottom=getattr(req, "gr_shale_bottom", None),
        gamma_clean_bottom=getattr(req, "gamma_clean_bottom", None),
        gamma_shale_bottom=getattr(req, "gamma_shale_bottom", None),
        vsh_gr_intervals=getattr(req, "vsh_gr_intervals", None),
        vsh_gr_depth_basis=getattr(req, "vsh_gr_depth_basis", "md"),
        vsh_gr_rho_shale=getattr(req, "vsh_gr_rho_shale", 2.65),
    )


def _compute_vsh_from_request(
    df: pd.DataFrame,
    req: Any,
    use_enhanced: bool = False,
    use_imputed: Optional[bool] = None,
) -> pd.Series:
    vsh_s, _, _, _ = _compute_vsh_bundle_from_request(
        df, req, use_enhanced=use_enhanced, use_imputed=use_imputed
    )
    return vsh_s


def _compute_carbonate_vsh(
    df: pd.DataFrame,
    req: Any,
    valid_mask: pd.Series,
    use_enhanced: bool = False,
    use_imputed: Optional[bool] = None,
) -> Tuple[pd.Series, Optional[np.ndarray], Optional[float], Optional[str]]:
    """Compute Vsh for carbonate lithology with per-row GR fallback when spectral CGR has gaps.

    Prevents partial or out-of-zone CGR coverage from propagating NaNs into VCALC/VDOLO/VCLAY.
    Returns ``(vsh_series, vsh_valid_array_or_None, spectral_coverage_pct, gamma_notice)``.
    """
    source = (getattr(req, "gamma_source", "gr") or "gr").strip().lower()
    n_valid = int(valid_mask.sum())
    spectral_coverage_pct: Optional[float] = None
    gamma_notice: Optional[str] = None

    if source in ("cgr", "derived_cgr"):
        spec_raw = pd.Series(np.nan, index=df.index, dtype=float)
        if source == "cgr":
            curve_name = (getattr(req, "gamma_curve", "CGR") or "CGR").strip().upper()
            spec_label = curve_name
            if curve_name in df.columns:
                spec_raw = pd.to_numeric(df[curve_name], errors="coerce")
        else:
            th_name = (getattr(req, "thorium_curve", "THOR") or "THOR").strip().upper()
            k_name = (getattr(req, "potassium_curve", "POTA") or "POTA").strip().upper()
            spec_label = "Derived CGR (Th+K)"
            if th_name in df.columns and k_name in df.columns:
                spec_raw = pd.Series(
                    spectral_cgr(
                        pd.to_numeric(df[th_name], errors="coerce"),
                        pd.to_numeric(df[k_name], errors="coerce"),
                        float(getattr(req, "cgr_th_coefficient", 4.0)),
                        float(getattr(req, "cgr_k_coefficient", 16.0)),
                    ),
                    index=df.index,
                    dtype=float,
                )

        vsh_spec = pd.Series(np.nan, index=df.index, dtype=float)
        valid_spec_all = spec_raw.notna()
        if valid_spec_all.any():
            clean = (
                getattr(req, "gamma_clean", None)
                if getattr(req, "gamma_clean", None) is not None
                else getattr(req, "gr_clean", None)
            )
            shale = (
                getattr(req, "gamma_shale", None)
                if getattr(req, "gamma_shale", None) is not None
                else getattr(req, "gr_clay", None)
            )
            clean_bot = (
                getattr(req, "gamma_clean_bottom", None)
                if getattr(req, "gamma_clean_bottom", None) is not None
                else getattr(req, "gr_clean_bottom", None)
            )
            shale_bot = (
                getattr(req, "gamma_shale_bottom", None)
                if getattr(req, "gamma_shale_bottom", None) is not None
                else getattr(req, "gr_shale_bottom", None)
            )
            vsh_spec, _, _, _ = _compute_gamma_vsh_from_series(
                spec_raw,
                df,
                clean_top=clean,
                shale_top=shale,
                clean_bottom=clean_bot,
                shale_bottom=shale_bot,
                baseline_mode=getattr(req, "vsh_gr_baseline_mode", "constant"),
                intervals=getattr(req, "vsh_gr_intervals", None),
                depth_basis=getattr(req, "vsh_gr_depth_basis", "md"),
                transform=getattr(req, "vsh_gr_transform", "linear"),
                rho_shale=getattr(req, "vsh_gr_rho_shale", 2.65),
            )

        spec_on_mask = vsh_spec.loc[valid_mask].notna()
        valid_spec_count = int(spec_on_mask.sum())
        missing_spec_count = n_valid - valid_spec_count
        spectral_coverage_pct = (
            round(100.0 * valid_spec_count / n_valid, 1) if n_valid > 0 else 0.0
        )

        eff_imp_carb = (
            bool(use_imputed)
            if use_imputed is not None
            else bool(getattr(req, "use_imputed_logs", False))
        )
        if missing_spec_count > 0:
            vsh_gr_fb = _compute_vsh_gr_series(
                df,
                gr_clean=getattr(req, "gr_clean", None),
                gr_clay=getattr(req, "gr_clay", None),
                use_enhanced=use_enhanced,
                use_imputed=eff_imp_carb,
                gamma_source="gr",
                vsh_gr_transform=getattr(req, "vsh_gr_transform", "linear"),
                vsh_gr_baseline_mode=getattr(req, "vsh_gr_baseline_mode", "constant"),
                gr_clean_bottom=getattr(req, "gr_clean_bottom", None),
                gr_shale_bottom=getattr(req, "gr_shale_bottom", None),
                vsh_gr_intervals=getattr(req, "vsh_gr_intervals", None),
                vsh_gr_depth_basis=getattr(req, "vsh_gr_depth_basis", "md"),
                vsh_gr_rho_shale=getattr(req, "vsh_gr_rho_shale", 2.65),
            )
            vsh_series = vsh_spec.where(vsh_spec.notna(), vsh_gr_fb)
            gr_filled = int((~spec_on_mask & vsh_gr_fb.loc[valid_mask].notna()).sum())
            if valid_spec_count == 0:
                if gr_filled > 0:
                    gamma_notice = (
                        f"{spec_label} has no valid samples in the active interval; "
                        f"fell back to GR."
                    )
                else:
                    gamma_notice = (
                        f"{spec_label} and GR have no valid samples in the active interval; "
                        f"assumed Vcl = 0."
                    )
            else:
                if gr_filled > 0:
                    gamma_notice = (
                        f"{spec_label} covers {spectral_coverage_pct:.0f}% of the active "
                        f"interval ({missing_spec_count} missing); filled gaps with GR."
                    )
                else:
                    gamma_notice = (
                        f"{spec_label} covers {spectral_coverage_pct:.0f}% of the active "
                        f"interval ({missing_spec_count} missing); assumed Vcl = 0 on gaps."
                    )
        else:
            vsh_series = vsh_spec
    else:
        vsh_series = _compute_vsh_from_request(
            df, req, use_enhanced=use_enhanced, use_imputed=use_imputed
        )

    vsh_on_mask = vsh_series.loc[valid_mask]
    if vsh_on_mask.notna().any():
        vsh_valid_arr: Optional[np.ndarray] = (
            vsh_on_mask.fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=float)
        )
    else:
        vsh_valid_arr = None

    return vsh_series, vsh_valid_arr, spectral_coverage_pct, gamma_notice
