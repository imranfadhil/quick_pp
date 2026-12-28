"""Workspace compute submodule: multi_well_qaqc."""

import logging
import time
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
)

import numpy as np
import pandas as pd
from fastapi import (
    APIRouter,
    HTTPException,
)
from sqlalchemy import select

from quick_pp.app.backend.services.database import (
    _ephemeral_wells,
    _get_merged_dataframe_sync,
    _merged_data_cache,
    dataframe_to_columnar,
    dataframe_to_records,
    get_project_summary,
    invalidate_well_cache,
    resolve_db_well_name,
)
from quick_pp.app.backend.services.fluid_systems import load_fluid_system_rows
from quick_pp.app.backend.services.provenance import (
    build_scope_metadata,
    compute_qc_counts,
    record_workspace_calc_provenance,
)
from quick_pp.app.backend.utils.auth import is_demo_mode
from quick_pp.app.backend.utils.db import get_db
from quick_pp.config import Config
from quick_pp.database import models as db_models
from quick_pp.database import objects as db_objects
from quick_pp.las_handler import extract_las_metadata
from quick_pp.qaqc import (
    apply_environmental_corrections,
    badhole_flagging,
    detect_vendor_corrected_curves,
    handle_outer_limit,
    stratigraphic_normalization,
)

from ._badhole_helpers import (
    _load_well_hole_sections,
    _synthesize_bitsize_series,
)
from ._common import (
    _PROTECTED_CORE_ORI_COLS,
    CALCULATED_CURVES_BY_GROUP,
    STANDARD_ALIAS_MAP,
    _apply_imputed_inputs,
    _apply_qc_weighted_inputs,
    _curve_summary_stats,
    _ephemeral_well_configs,
    _get_filtered_well_df,
    _isolated_evaluation,
    _load_multi_well_dfs,
    _preserve_ori_backups_for_well,
    _save_curves_to_well,
    _stamp_conditioning_provenance,
    _sync_well_curve_provenance_and_staleness,
    _update_in_memory_well_cache,
)
from ._schemas import (
    QcWeightedInputsMixin,
    WorkspaceBatchCoreShiftRequest,
    WorkspaceDepthAlignmentRequest,
    WorkspaceEnvCorrectionRequest,
    WorkspaceMultiWellBadholeRequest,
    WorkspaceMultiWellConditioningRequest,
    WorkspaceMultiWellCoreParityRequest,
    WorkspaceMultiWellDistributionsRequest,
    WorkspaceMultiWellEnvCorrectionRequest,
    WorkspaceQaqcResetRequest,
    WorkspaceStratNormalizationRequest,
)
from .well_section import (
    ENV_QC_OUTPUT_CURVES,
    ENV_QC_SHARED_COLS,
    ENV_QC_SUFFIXES,
    _evaluate_env_qc_assertions,
)

router = APIRouter()
logger = logging.getLogger(__name__)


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

    if bool(getattr(req, "use_imputed_logs", False)):
        df, _ = _apply_imputed_inputs(df)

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
    fsal_curve: Optional[np.ndarray] = None
    fluid_salinity_meta: Optional[Dict[str, Any]] = None
    if getattr(req, "use_fluid_systems", True):
        fs_rows = load_fluid_system_rows(project_id, df_env_in)
        fs_sal = fs_rows.array("formation_water_salinity_ppm")
        if np.isfinite(fs_sal).any():
            fsal_curve = fs_sal
            fluid_salinity_meta = fs_rows.summary("formation_water_salinity_ppm")
    corr_df = apply_environmental_corrections(
        df_env_in,
        formation_salinity_curve=fsal_curve,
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
        "fluid_systems_applied": (
            {"formation_salinity": fluid_salinity_meta} if fluid_salinity_meta else None
        ),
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
        _stamp_conditioning_provenance(
            project_id,
            well_name,
            "env_corr",
            {
                "origin_scope": "single-well",
                "assumptions": list(meta.get("assumptions") or []),
                "vendor_detected": dict(meta.get("vendor_corrected_detected") or {}),
            },
            persist=bool(req.save),
        )
        stats = {col: _curve_summary_stats(out_df[col]) for col in out_cols}
        env_inputs: Dict[str, tuple[str, Any]] = {}
        for role, col in (
            ("gamma_ray", "GR"),
            ("density", "RHOB"),
            ("neutron", "NPHI"),
            ("resistivity", "RT"),
            ("caliper", "CALI"),
        ):
            if col in df.columns:
                env_inputs[role] = (col, df[col])
        env_warnings = [str(a) for a in (meta.get("assumptions") or [])[:5]]
        env_provenance = record_workspace_calc_provenance(
            project_id=project_id,
            well_name=well_name,
            module="qaqc-env",
            method="borehole_env_corrections",
            persist=bool(req.save),
            ssot_anchor="method-env-corrections",
            ssot_anchors=[
                "method-env-corrections",
                "method-sensor-confidence",
                "sw-step-2-qaqc",
            ],
            params_used={
                "curves_corrected": {"value": len(out_cols), "origin": "calibrated"},
                "mud_type": {
                    "value": meta.get("mud_type") or "auto",
                    "origin": "calibrated",
                },
                "assumptions_count": {
                    "value": len(meta.get("assumptions") or []),
                    "origin": "default",
                },
            },
            input_series=env_inputs,
            output_series={c: out_df[c] for c in out_cols[:6] if c in out_df.columns},
            output_curve_names=list(out_cols),
            units={},
            qc=compute_qc_counts(out_df[out_cols[0]]) if out_cols else {},
            warnings=env_warnings,
            scope=build_scope_metadata(
                min_depth=req.min_depth,
                max_depth=req.max_depth,
                zones=req.zones,
                n_rows=len(df),
            ),
        )
        return {
            "well_name": well_name,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats,
            "provenance": env_provenance,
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
    from quick_pp.depth_alignment import (
        DepthInversionError,
        _build_monotonic_shift_profile,
        _build_tie_point_shift_profile,
        _resample_shifted_curve,
        apply_depth_alignment,
        evaluate_depth_alignment,
    )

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
        tie_points_scaled = (
            {
                str(k).upper(): [
                    (float(p[0]) * unit_scale, float(p[1]) * unit_scale) for p in pts
                ]
                for k, pts in req.manual_tie_points.items()
                if pts
            }
            if req.manual_tie_points
            else None
        )
        shifted_df, applied_info = apply_depth_alignment(
            df,
            report,
            curves_to_shift=req.curves_to_shift,
            mode=req.shift_mode,
            manual_shifts=manual_scaled,
            per_curve_modes=req.per_curve_modes,
            manual_tie_points=tie_points_scaled,
            linked_groups=req.linked_groups,
            max_strain_pct=float(req.max_strain_pct),
            use_ori_source=bool(req.use_ori_source),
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
            # so shifting across filtered-zone boundaries does not introduce edge NaNs
            # and internal unlogged gaps are never bridged.
            out_df = shifted_df[["DEPTH"] + out_cols].copy()
            if not full_df.empty and "DEPTH" in full_df.columns:
                full_d = pd.to_numeric(full_df["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                sub_d = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                diag_by_curve = {
                    str(r["curve"]).upper(): r for r in (report.get("curves") or [])
                }

                def _full_shift_vector_for(
                    target_col: str, info_row: Dict[str, Any]
                ) -> np.ndarray:
                    eff_col = info_row.get("linked_to") or target_col
                    raw_mode = str(info_row.get("mode") or "bulk")
                    base_mode = (
                        raw_mode.split(":", 1)[1] if ":" in raw_mode else raw_mode
                    )
                    if (
                        base_mode == "tie_points"
                        and tie_points_scaled
                        and eff_col in tie_points_scaled
                    ):
                        s_vec, _ = _build_tie_point_shift_profile(
                            full_d, tie_points_scaled[eff_col]
                        )
                        return s_vec
                    if base_mode in ("dynamic", "hybrid_dynamic"):
                        diag = diag_by_curve.get(eff_col)
                        if diag and len(diag.get("windows") or []) >= 2:
                            return _build_monotonic_shift_profile(
                                full_d,
                                diag["windows"],
                                fallback_shift=float(diag.get("suggested_shift", 0.0)),
                                max_strain_pct=float(req.max_strain_pct),
                            )
                    return np.full(
                        full_d.size, float(info_row["mean_shift"]), dtype=float
                    )

                for col in out_cols:
                    src_col = (
                        f"{col}_ORI"
                        if (req.use_ori_source and f"{col}_ORI" in full_df.columns)
                        else col
                    )
                    if src_col not in full_df.columns:
                        continue
                    full_v = pd.to_numeric(full_df[src_col], errors="coerce").to_numpy(
                        dtype=float
                    )
                    if int((np.isfinite(full_d) & np.isfinite(full_v)).sum()) < 2:
                        continue
                    shift_full = _full_shift_vector_for(col, applied_info[col])
                    out_df[col] = _resample_shifted_curve(
                        sub_d, full_d, full_v, shift_full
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
            align_inputs: Dict[str, tuple[str, Any]] = {}
            if req.reference_curve in df.columns:
                align_inputs["reference"] = (
                    req.reference_curve,
                    df[req.reference_curve],
                )
            for col in out_cols[:4]:
                if col in df.columns:
                    align_inputs[f"shifted_{col.lower()}"] = (col, df[col])
            shift_summary = {
                c: round(float(info.get("mean_shift", 0.0)), 3)
                for c, info in applied_info.items()
            }
            align_provenance = record_workspace_calc_provenance(
                project_id=project_id,
                well_name=well_name,
                module="qaqc-align",
                method=f"depth_alignment_{req.shift_mode}",
                persist=bool(req.save),
                ssot_anchor="method-depth-alignment",
                ssot_anchors=["method-depth-alignment", "sw-step-2-qaqc"],
                params_used={
                    "reference_curve": {"value": req.reference_curve, "origin": "user"},
                    "shift_mode": {"value": req.shift_mode, "origin": "user"},
                    "mean_shifts": {"value": shift_summary, "origin": "calibrated"},
                    "max_shift": {"value": float(req.max_shift), "origin": "user"},
                    "ori_backups": {"value": ori_cols, "origin": "calibrated"},
                },
                input_series=align_inputs,
                output_series={
                    c: out_df[c] for c in out_cols[:6] if c in out_df.columns
                },
                output_curve_names=list(out_cols) + list(ori_cols),
                units={"max_shift": eff_unit, "mean_shifts": eff_unit},
                qc=compute_qc_counts(out_df[out_cols[0]]) if out_cols else {},
                warnings=[],
                scope=build_scope_metadata(
                    min_depth=req.min_depth,
                    max_depth=req.max_depth,
                    zones=req.zones,
                    n_rows=len(df),
                ),
            )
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
                "provenance": align_provenance,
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
    except DepthInversionError:
        raise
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
            fault_blocks=getattr(req, "fault_blocks", None),
            pressure_systems=getattr(req, "pressure_systems", None),
        )
        if not dfs:
            raise ValueError("No log data available across selected project wells.")

        if bool(getattr(req, "use_imputed_logs", False)) or bool(
            getattr(req, "use_env_corrected", False)
        ):
            norm_input_req = QcWeightedInputsMixin(
                use_imputed_logs=bool(getattr(req, "use_imputed_logs", False)),
                use_env_corrected=bool(getattr(req, "use_env_corrected", False)),
                use_normalized_logs=False,
                confidence_weighting=False,
                use_raw_ori_logs=False,
            )
            dfs = [_apply_qc_weighted_inputs(wdf, norm_input_req) for wdf in dfs]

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
            fault_blocks=getattr(req, "fault_blocks", None),
            pressure_systems=getattr(req, "pressure_systems", None),
        )
        if not dfs:
            raise ValueError("No well data available for the selected filters.")

        from quick_pp.app.backend.api.v1.routers.conditioning_audit import (
            resolve_overlay_curve_names,
        )

        combined = pd.concat(dfs, ignore_index=True)
        active_curve = req.active_curve.strip().upper() or "GR"
        overlay_names = resolve_overlay_curve_names(
            active_curve, list(combined.columns)
        )
        norm_curve = overlay_names["norm_curve"] or (
            f"{active_curve}_NORM"
            if not active_curve.endswith("_NORM")
            else active_curve
        )
        corr_curve = overlay_names["corr_curve"] or (
            f"{active_curve}_ENV_CORR"
            if not active_curve.endswith("_CORR")
            else active_curve
        )
        imp_curve = overlay_names["imp_curve"]
        bh_recon_curve = overlay_names["bh_recon_curve"]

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
        elif group_mode in ("fault_block", "block"):
            if "FAULT_BLOCK" not in combined.columns:
                combined["FAULT_BLOCK"] = "Unassigned"
            else:
                combined["FAULT_BLOCK"] = (
                    combined["FAULT_BLOCK"]
                    .fillna("Unassigned")
                    .replace("", "Unassigned")
                )
            group_cols = ["FAULT_BLOCK"]
        elif group_mode in ("pressure_system", "system"):
            if "PRESSURE_SYSTEM" not in combined.columns:
                combined["PRESSURE_SYSTEM"] = "Unassigned"
            else:
                combined["PRESSURE_SYSTEM"] = (
                    combined["PRESSURE_SYSTEM"]
                    .fillna("Unassigned")
                    .replace("", "Unassigned")
                )
            group_cols = ["PRESSURE_SYSTEM"]
        elif group_mode in ("block_system", "compartment"):
            if "FAULT_BLOCK" not in combined.columns:
                combined["FAULT_BLOCK"] = "Unassigned"
            else:
                combined["FAULT_BLOCK"] = (
                    combined["FAULT_BLOCK"]
                    .fillna("Unassigned")
                    .replace("", "Unassigned")
                )
            if "PRESSURE_SYSTEM" not in combined.columns:
                combined["PRESSURE_SYSTEM"] = "Unassigned"
            else:
                combined["PRESSURE_SYSTEM"] = (
                    combined["PRESSURE_SYSTEM"]
                    .fillna("Unassigned")
                    .replace("", "Unassigned")
                )
            group_cols = ["FAULT_BLOCK", "PRESSURE_SYSTEM"]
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
            if group_mode == "zone":
                well_label = "ALL_WELLS"
                zone_label = str(grp_key[0])
            elif group_mode in ("fault_block", "block"):
                well_label = str(grp_key[0])
                zone_label = "ALL"
            elif group_mode in ("pressure_system", "system"):
                well_label = "ALL_WELLS"
                zone_label = str(grp_key[0])
            elif group_mode in ("block_system", "compartment"):
                well_label = str(grp_key[0])
                zone_label = str(grp_key[1]) if len(grp_key) > 1 else "ALL"
            else:
                well_label = str(grp_key[0])
                zone_label = str(grp_key[1]) if len(grp_key) > 1 else "ALL"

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
            "imp_curve": imp_curve
            if imp_curve and imp_curve in combined.columns
            else None,
            "bh_recon_curve": (
                bh_recon_curve
                if bh_recon_curve and bh_recon_curve in combined.columns
                else None
            ),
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
                "imp_values": (
                    _col_list(sampled_df, imp_curve)
                    if imp_curve
                    and imp_curve in sampled_df.columns
                    and imp_curve != active_curve
                    else []
                ),
                "bh_recon_values": (
                    _col_list(sampled_df, bh_recon_curve)
                    if bh_recon_curve
                    and bh_recon_curve in sampled_df.columns
                    and bh_recon_curve != active_curve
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
            fault_blocks=getattr(req, "fault_blocks", None),
            pressure_systems=getattr(req, "pressure_systems", None),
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
                undergauge_thold=float(req.undergauge_thold),
                use_cali=req.use_cali,
                auto_bitsize=req.auto_bitsize,
                bitsize_default=req.bitsize_default,
                use_drho=req.use_drho,
                drho_threshold=req.drho_threshold,
                drho_neg_threshold=req.drho_neg_threshold,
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
                use_rhob_dtc=bool(req.use_rhob_dtc),
                rhob_dtc_threshold=float(req.rhob_dtc_threshold),
                rhob_dtc_gas_guard=bool(req.rhob_dtc_gas_guard),
                rhob_dtc_salt_guard=bool(req.rhob_dtc_salt_guard),
                rhob_dtc_min_run=int(req.rhob_dtc_min_run),
                use_ovality=bool(req.use_ovality),
                ovality_threshold=float(req.ovality_threshold),
                use_corroborated=bool(req.use_corroborated),
                depth_unit=str(req.depth_unit or "auto"),
                buffer_pts=int(req.buffer_pts),
                bridge_gap=int(req.bridge_gap),
            )
            summary = dict(bh_df.attrs.get("badhole_summary", {}))
            out_cols = [
                c
                for c in (
                    "BADHOLE",
                    "BADHOLE_BASE",
                    "BADHOLE_SEV",
                    "BADHOLE_REASON",
                    "BS",
                    "DCALI",
                    "CALI_FLAG",
                    "DRHO_FLAG",
                    "BOUNDS_FLAG",
                    "RUGOSITY_FLAG",
                    "RHOB_DTC_FLAG",
                    "OVALITY_FLAG",
                    "CALI_OVALITY",
                    "RHOB_DTC_PRED",
                    "RHOB_DTC_RESID",
                )
                if c in bh_df.columns and bh_df[c].notna().any()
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
                _stamp_conditioning_provenance(
                    project_id,
                    wn,
                    "badhole",
                    {"origin_scope": "multi-well"},
                    persist=bool(req.save),
                )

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
                    "MILD": summary.get("mild_count", 0),
                    "SEVERE": summary.get("severe_count", 0),
                    "CALI": summary.get("cali_flagged", 0),
                    "DRHO": summary.get("drho_flagged", 0),
                    "RHOB_NPHI": summary.get("rhob_nphi_flagged", 0),
                    "RUGOSITY": summary.get("rugosity_flagged", 0),
                    "RHOB_DTC": summary.get("rhob_dtc_flagged", 0),
                    "OVALITY": summary.get("ovality_flagged", 0),
                    "WARNINGS": summary.get("warnings", []),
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
            fault_blocks=getattr(req, "fault_blocks", None),
            pressure_systems=getattr(req, "pressure_systems", None),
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
            _stamp_conditioning_provenance(
                project_id,
                wn,
                "env_corr",
                {
                    "origin_scope": "multi-well",
                    "assumptions": list(meta.get("assumptions") or []),
                    "vendor_detected": dict(
                        meta.get("vendor_corrected_detected") or {}
                    ),
                },
                persist=bool(req.save),
            )

            from quick_pp.app.backend.api.v1.routers.conditioning_audit import (
                audit_well_dataframe,
            )

            w_audit, _ = audit_well_dataframe(
                wn, corr_df, stage="env_corr", max_intervals=5
            )
            env_audit = w_audit["stages"]["env_corr"]
            well_summaries.append(
                {
                    "WELL_NAME": wn,
                    "ROWS": len(corr_df),
                    "CURVES_CORRECTED": ", ".join(
                        c for c in corr_cols if c.endswith("_ENV_CORR")
                    ),
                    "CORRECTED_PCT_MAX": env_audit["corrected_pct_max"],
                    "UNRELIABLE_PCT_MAX": env_audit["unreliable_pct_max"],
                    "WASHOUT_PCT": env_audit["washout_pct"],
                    "DRHO_HIGH_PCT": env_audit["drho_high_pct"],
                    "INVADED_PCT": env_audit["invaded_pct"],
                    "DOMINANT_REASON": env_audit["dominant_reason"],
                    "ASSUMPTIONS_LIST": list(meta["assumptions"]),
                    "VENDOR_DETECTED": list(
                        (meta.get("vendor_corrected_detected") or {}).keys()
                    ),
                    **{
                        f"{log}_CORRECTED_PCT": s["corrected_pct"]
                        for log, s in meta["qc_summary"].items()
                    },
                    **{
                        f"{log}_UNRELIABLE_PCT": s["unreliable_pct"]
                        for log, s in meta["qc_summary"].items()
                    },
                    **{
                        f"{log}_MEAN_CONF": s["mean_conf"]
                        for log, s in meta["qc_summary"].items()
                    },
                    **{
                        f"{log}_P95_ABS_DELTA": s["p95_abs_delta"]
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
            fault_blocks=getattr(req, "fault_blocks", None),
            pressure_systems=getattr(req, "pressure_systems", None),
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

            explicit_pair = bool(req.source_curve and req.target_curve)
            for wdf in dfs:
                wn = str(wdf["WELL_NAME"].iloc[0])
                mapped_cols: Dict[str, pd.Series] = {}
                mapped_sources: Dict[str, str] = {}
                overwrite_targets: List[str] = []
                for target_col, aliases in alias_dict.items():
                    has_existing = (
                        target_col in wdf.columns and wdf[target_col].notna().any()
                    )
                    if has_existing and not (explicit_pair and req.overwrite_existing):
                        continue
                    found = next(
                        (
                            a
                            for a in aliases
                            if a in wdf.columns and wdf[a].notna().any()
                        ),
                        None,
                    )
                    if found and found != target_col:
                        if has_existing:
                            overwrite_targets.append(target_col)
                        mapped_cols[target_col] = pd.to_numeric(
                            wdf[found], errors="coerce"
                        )
                        mapped_sources[target_col] = found
                        changes.append(
                            {
                                "WELL_NAME": wn,
                                "ACTION": "ALIAS_OVERWRITE"
                                if has_existing
                                else "ALIAS_MAP",
                                "SOURCE": found,
                                "TARGET": target_col,
                                "COUNT": int(mapped_cols[target_col].notna().sum()),
                            }
                        )
                if mapped_cols and "DEPTH" in wdf.columns:
                    created_oris: List[str] = []
                    if overwrite_targets:
                        created_oris = _preserve_ori_backups_for_well(
                            project_id, wn, overwrite_targets, save=req.save
                        )
                    sub_df = pd.DataFrame({"DEPTH": wdf["DEPTH"], **mapped_cols})
                    if req.save:
                        _save_curves_to_well(project_id, wn, sub_df)
                    else:
                        _update_in_memory_well_cache(project_id, wn, sub_df)
                    ori_set = set(created_oris)
                    prov_updates = [
                        {
                            "target_curve": tgt,
                            "origin": "alias_map",
                            "sources": [src_col],
                            "operation": (
                                f"Alias remap from {src_col}"
                                if tgt in overwrite_targets
                                else f"Alias map from {src_col}"
                            ),
                            "backup_curve": (
                                f"{tgt}_ORI" if f"{tgt}_ORI" in ori_set else None
                            ),
                        }
                        for tgt, src_col in mapped_sources.items()
                    ]
                    _sync_well_curve_provenance_and_staleness(
                        project_id,
                        wn,
                        updates=prov_updates,
                        changed_curves=list(mapped_sources.keys()),
                        persist=req.save,
                    )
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
                    _sync_well_curve_provenance_and_staleness(
                        project_id,
                        wn,
                        updates=[
                            {
                                "target_curve": col,
                                "origin": "outer_limits",
                                "sources": [col],
                                "operation": "Clamp outer limits"
                                if req.fill
                                else "Nullify outer limits",
                                "backup_curve": f"{col}_ORI",
                            }
                            for col in modified_cols
                        ],
                        changed_curves=modified_cols,
                        persist=req.save,
                    )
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
                _sync_well_curve_provenance_and_staleness(
                    project_id,
                    wn,
                    updates=[
                        {
                            "target_curve": dst,
                            "origin": "unit_scale",
                            "sources": [src],
                            "operation": (
                                f"Scale ×{req.scale:g}"
                                + (f" +{req.offset:g}" if req.offset else "")
                            ),
                            "backup_curve": f"{dst}_ORI" if dst == src else None,
                        }
                    ],
                    changed_curves=[dst],
                    persist=req.save,
                )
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


@router.post(
    "/multi_well_qaqc/core_parity",
    summary="Compute field-wide and Well x Zone Core-to-Log parity QC (CPORE, CPERM, CGD) with automated root-cause diagnostics",
)
def workspace_multi_well_core_parity(
    project_id: int, req: WorkspaceMultiWellCoreParityRequest
) -> Dict[str, Any]:
    """Evaluate Core-to-Log porosity, permeability, and grain density parity across wells and zones."""
    try:
        from quick_pp.core_parity import evaluate_well_zone_core_parity

        dfs = _load_multi_well_dfs(
            project_id,
            well_names=req.well_names,
            min_depth=req.min_depth,
            max_depth=req.max_depth,
            zones=req.zones,
            fault_blocks=req.fault_blocks,
            pressure_systems=req.pressure_systems,
        )
        if not dfs:
            raise ValueError("No well data available for the selected filters.")

        # Enrich wells with provenance (core_shift_applied, core_corrected, drying_method)
        # and map CGD from CoreSample measurements when CGD is not already a LAS curve.
        well_provenance: Dict[str, Dict[str, Any]] = {}
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                for df in dfs:
                    if df.empty or "WELL_NAME" not in df.columns:
                        continue
                    wn = str(df["WELL_NAME"].iloc[0])
                    db_wn = resolve_db_well_name(project_id, wn)
                    w_prov: Dict[str, Any] = {}
                    try:
                        well_obj = proj.get_well(db_wn)
                        cfg = getattr(well_obj, "config_data", None) or {}
                        if isinstance(cfg, dict):
                            w_prov["core_shift_applied"] = bool(
                                cfg.get("core_shift_applied")
                            )
                            w_prov["core_shift_mean_m"] = float(
                                cfg.get("core_shift_mean_m")
                                or cfg.get("core_shift_delta")
                                or 0.0
                            )
                            w_prov["core_corrected"] = bool(cfg.get("core_corrected"))
                            if cfg.get("rho_ma") is not None:
                                w_prov["default_rho_ma"] = float(cfg["rho_ma"])
                        anc = proj.get_well_ancillary_data(db_wn)
                        cs_df = (
                            anc.get("core_samples") if isinstance(anc, dict) else None
                        )
                        if isinstance(cs_df, pd.DataFrame) and not cs_df.empty:
                            # Extract dominant drying_method if recorded
                            if "drying_method" in cs_df.columns:
                                dm_vals = (
                                    cs_df["drying_method"]
                                    .dropna()
                                    .astype(str)
                                    .str.strip()
                                )
                                dm_vals = dm_vals[dm_vals != ""]
                                if not dm_vals.empty:
                                    w_prov["drying_method"] = str(
                                        dm_vals.mode().iloc[0]
                                    )
                            # Map CGD measurements onto DEPTH grid if CGD not already present
                            if (
                                "CGD" not in df.columns
                                and "GRAIN_DENSITY" not in df.columns
                                and "DEPTH" in df.columns
                            ):
                                prop_col = (
                                    "property_name"
                                    if "property_name" in cs_df.columns
                                    else None
                                )
                                val_col = "value" if "value" in cs_df.columns else None
                                if prop_col and val_col and "depth" in cs_df.columns:
                                    gd_rows = cs_df[
                                        cs_df[prop_col]
                                        .astype(str)
                                        .str.strip()
                                        .str.upper()
                                        .isin(
                                            (
                                                "CGD",
                                                "GRAIN_DENSITY",
                                                "CGRAIN_DENSITY",
                                                "RHOG",
                                                "GD",
                                            )
                                        )
                                    ]
                                    if not gd_rows.empty:
                                        log_d = pd.to_numeric(
                                            df["DEPTH"], errors="coerce"
                                        ).to_numpy(dtype=float)
                                        cgd_arr = np.full(len(df), np.nan, dtype=float)
                                        for _, gr in gd_rows.iterrows():
                                            try:
                                                gd_d = float(gr["depth"])
                                                gd_v = float(gr[val_col])
                                            except (TypeError, ValueError):
                                                continue
                                            if not (
                                                np.isfinite(gd_d)
                                                and np.isfinite(gd_v)
                                                and 2.0 <= gd_v <= 3.5
                                            ):
                                                continue
                                            idx_near = int(
                                                np.nanargmin(np.abs(log_d - gd_d))
                                            )
                                            if abs(log_d[idx_near] - gd_d) <= 0.5:
                                                cgd_arr[idx_near] = gd_v
                                        if np.isfinite(cgd_arr).any():
                                            df["CGD"] = cgd_arr
                    except Exception:
                        pass
                    # Merge ephemeral in-memory config overrides (demo mode or unsaved session)
                    eph_cfg = (
                        _ephemeral_well_configs.get((project_id, wn))
                        or _ephemeral_well_configs.get((project_id, db_wn))
                        or {}
                    )
                    if isinstance(eph_cfg, dict):
                        if "core_shift_applied" in eph_cfg:
                            w_prov["core_shift_applied"] = bool(
                                eph_cfg["core_shift_applied"]
                            )
                        if (
                            "core_shift_mean_m" in eph_cfg
                            or "core_shift_delta" in eph_cfg
                        ):
                            w_prov["core_shift_mean_m"] = float(
                                eph_cfg.get("core_shift_mean_m")
                                or eph_cfg.get("core_shift_delta")
                                or 0.0
                            )
                        if "core_corrected" in eph_cfg:
                            w_prov["core_corrected"] = bool(eph_cfg["core_corrected"])
                    well_provenance[wn] = w_prov
        except Exception:
            logger.debug(
                "Non-fatal error loading core provenance for project %s",
                project_id,
                exc_info=True,
            )

        result = evaluate_well_zone_core_parity(
            dfs,
            poro_curve=req.poro_curve,
            perm_curve=req.perm_curve,
            exclude_badhole=req.exclude_badhole,
            exclude_coal=req.exclude_coal,
            exclude_shoulder_beds=req.exclude_shoulder_beds,
            smooth_core_window_m=req.smooth_core_window_m,
            run_lag_scan=req.run_lag_scan,
            max_shift_m=req.max_shift_m,
            lag_step_m=req.lag_step_m,
            bias_warn=req.bias_warn,
            rmse_warn=req.rmse_warn,
            rmse_bad=req.rmse_bad,
            ccc_warn=req.ccc_warn,
            min_samples=req.min_samples,
            well_provenance=well_provenance,
        )
        result["project_id"] = project_id
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Multi-well core parity failed for project %s", project_id)
        raise HTTPException(
            status_code=500, detail=f"Core parity computation failed: {e}"
        ) from e


@router.post(
    "/multi_well_qaqc/batch_core_shift",
    summary="Apply reviewed affine core depth shifts across one or more wells while preserving CPORE_UNSHIFTED/CPERM_UNSHIFTED backups",
)
def workspace_batch_core_shift(
    project_id: int, req: WorkspaceBatchCoreShiftRequest
) -> Dict[str, Any]:
    """Shift core plugs (CPORE/CPERM/CGD curves and CoreSample records) with full audit lineage."""
    try:
        from quick_pp.core_parity import (
            compute_porosity_parity_stats,
            normalize_porosity_fraction,
        )

        target_poro = (
            "PHIE"
            if str(req.poro_curve or "PHIT").strip().upper() == "PHIE"
            else "PHIT"
        )
        updated: List[Dict[str, Any]] = []

        for item in req.shifts:
            wn = str(item.well_name).strip()
            delta_m = float(item.delta_m)
            if not wn or not np.isfinite(delta_m) or abs(delta_m) < 1e-4:
                continue

            dfs = _load_multi_well_dfs(project_id, well_names=[wn])
            if not dfs:
                continue
            full_df = dfs[0].copy()
            if full_df.empty or "DEPTH" not in full_df.columns:
                continue

            depths = pd.to_numeric(full_df["DEPTH"], errors="coerce").to_numpy(
                dtype=float
            )
            valid_d = np.isfinite(depths)
            if not valid_d.any():
                continue

            zone_filter = str(item.zone).strip() if item.zone else None
            if zone_filter and "ZONES" in full_df.columns:
                scope_mask = (
                    full_df["ZONES"].fillna("ALL").astype(str).str.strip().str.lower()
                    == zone_filter.lower()
                ).to_numpy(dtype=bool)
            else:
                scope_mask = np.ones(len(full_df), dtype=bool)

            # Determine before parity stats on scoped interval
            log_poro = (
                normalize_porosity_fraction(
                    pd.to_numeric(full_df[target_poro], errors="coerce").to_numpy(
                        dtype=float
                    )
                )
                if target_poro in full_df.columns
                else np.full(len(full_df), np.nan)
            )
            cur_cpore = (
                normalize_porosity_fraction(
                    pd.to_numeric(full_df["CPORE"], errors="coerce").to_numpy(
                        dtype=float
                    )
                )
                if "CPORE" in full_df.columns
                else np.full(len(full_df), np.nan)
            )
            before_idx = np.where(
                scope_mask & np.isfinite(cur_cpore) & (cur_cpore > 0.0)
            )[0]
            before_stats = compute_porosity_parity_stats(
                cur_cpore[before_idx], log_poro[before_idx], curve=target_poro
            )

            # Backup unshifted curves if not already stored
            curves_to_save: Dict[str, np.ndarray] = {}
            shift_curve = (
                pd.to_numeric(full_df["SHIFT_M"], errors="coerce").to_numpy(dtype=float)
                if "SHIFT_M" in full_df.columns
                else np.full(len(full_df), np.nan)
            )
            new_shift_curve = np.full(len(full_df), np.nan, dtype=float)

            core_cols = [c for c in ("CPORE", "CPERM", "CGD") if c in full_df.columns]
            if not core_cols:
                continue

            # Preserve unshifted baselines
            for c_col in ("CPORE", "CPERM"):
                if c_col in full_df.columns:
                    unsh_col = f"{c_col}_UNSHIFTED"
                    if (
                        unsh_col in full_df.columns
                        and pd.to_numeric(full_df[unsh_col], errors="coerce")
                        .notna()
                        .any()
                    ):
                        curves_to_save[unsh_col] = pd.to_numeric(
                            full_df[unsh_col], errors="coerce"
                        ).to_numpy(dtype=float)
                    else:
                        curves_to_save[unsh_col] = pd.to_numeric(
                            full_df[c_col], errors="coerce"
                        ).to_numpy(dtype=float)

            # Re-grid each core column by snapping shifted plug depths to nearest log row
            new_cpore_arr = cur_cpore.copy()
            for c_col in core_cols:
                src_col = (
                    f"{c_col}_UNSHIFTED"
                    if (not req.incremental and f"{c_col}_UNSHIFTED" in curves_to_save)
                    else c_col
                )
                src_vals = (
                    curves_to_save[src_col]
                    if src_col in curves_to_save
                    else pd.to_numeric(full_df[c_col], errors="coerce").to_numpy(
                        dtype=float
                    )
                )
                out_arr = np.full(len(full_df), np.nan, dtype=float)
                # Keep unshifted plugs outside zone_filter in place
                if zone_filter:
                    out_arr[~scope_mask] = pd.to_numeric(
                        full_df[c_col], errors="coerce"
                    ).to_numpy(dtype=float)[~scope_mask]
                    new_shift_curve[~scope_mask] = shift_curve[~scope_mask]

                plug_indices = np.where(scope_mask & np.isfinite(src_vals) & valid_d)[0]
                for p_ix in plug_indices:
                    new_d = float(depths[p_ix]) + delta_m
                    near_ix = int(np.nanargmin(np.abs(depths - new_d)))
                    if abs(float(depths[near_ix]) - new_d) <= 0.5:
                        out_arr[near_ix] = float(src_vals[p_ix])
                        prev_sh = (
                            float(shift_curve[p_ix])
                            if (req.incremental and np.isfinite(shift_curve[p_ix]))
                            else 0.0
                        )
                        new_shift_curve[near_ix] = round(prev_sh + delta_m, 3)
                curves_to_save[c_col] = out_arr
                if c_col == "CPORE":
                    new_cpore_arr = normalize_porosity_fraction(out_arr)

            curves_to_save["SHIFT_M"] = new_shift_curve
            save_df = pd.DataFrame({"DEPTH": full_df["DEPTH"], **curves_to_save})

            if req.save:
                _save_curves_to_well(project_id, wn, save_df, clear_nulls=True)
            else:
                _update_in_memory_well_cache(project_id, wn, save_df)

            # Update CoreSample DB records & well config_data when saving
            shifted_sample_count = 0
            mean_cum_shift = (
                float(np.nanmean(new_shift_curve))
                if np.isfinite(new_shift_curve).any()
                else delta_m
            )
            if req.save and not is_demo_mode():
                try:
                    db_wn = resolve_db_well_name(project_id, wn)
                    with get_db() as session:
                        proj = db_objects.Project.load(session, project_id=project_id)
                        well_obj = proj.get_well(db_wn)
                        # Determine depth window if zone-scoped
                        z_min = (
                            float(np.nanmin(depths[scope_mask]))
                            if (zone_filter and scope_mask.any())
                            else -1e12
                        )
                        z_max = (
                            float(np.nanmax(depths[scope_mask]))
                            if (zone_filter and scope_mask.any())
                            else 1e12
                        )
                        for cs in list(
                            getattr(well_obj._orm_well, "core_samples", []) or []
                        ):
                            cur_d = float(cs.depth)
                            if zone_filter and not (
                                z_min - 0.5 <= cur_d <= z_max + 0.5
                            ):
                                continue
                            # Ensure RAW_DEPTH / SHIFT_M measurement audit trail
                            raw_d_meas = None
                            shift_meas = None
                            for m in cs.measurements:
                                p_up = str(m.property_name or "").strip().upper()
                                if p_up == "RAW_DEPTH":
                                    raw_d_meas = m
                                elif p_up in ("SHIFT_M", "CORE_SHIFT"):
                                    shift_meas = m
                            raw_d_val = (
                                float(raw_d_meas.value)
                                if raw_d_meas is not None
                                else cur_d
                            )
                            new_d_val = round(
                                (cur_d + delta_m)
                                if req.incremental
                                else (raw_d_val + delta_m),
                                3,
                            )
                            cum_shift = round(new_d_val - raw_d_val, 3)
                            cs.depth = new_d_val
                            if raw_d_meas is None:
                                cs.measurements.append(
                                    db_models.CoreMeasurement(
                                        property_name="RAW_DEPTH",
                                        value=raw_d_val,
                                        unit="m",
                                    )
                                )
                            if shift_meas is None:
                                cs.measurements.append(
                                    db_models.CoreMeasurement(
                                        property_name="SHIFT_M",
                                        value=cum_shift,
                                        unit="m",
                                    )
                                )
                            else:
                                shift_meas.value = cum_shift
                            shifted_sample_count += 1

                        cfg = dict(
                            getattr(well_obj._orm_well, "config_data", None) or {}
                        )
                        cfg.update(
                            {
                                "core_shift_applied": True,
                                "core_shift_mode": "affine",
                                "core_shift_scope": "active-zone"
                                if zone_filter
                                else "all",
                                "core_shift_delta": round(mean_cum_shift, 3),
                                "core_stretch_factor": 1.0,
                                "core_shift_mean_m": round(mean_cum_shift, 3),
                                "core_shift_zones": [zone_filter]
                                if zone_filter
                                else ["ALL"],
                            }
                        )
                        well_obj._orm_well.config_data = cfg
                        session.commit()
                    invalidate_well_cache(project_id=project_id, well_name=wn)
                except Exception:
                    logger.warning(
                        "Failed updating CoreSample rows during batch_core_shift for %s",
                        wn,
                        exc_info=True,
                    )

            # Update ephemeral config so UI immediately sees shift lineage
            eph = dict(_ephemeral_well_configs.get((project_id, wn), {}))
            eph.update(
                {
                    "core_shift_applied": True,
                    "core_shift_mode": "affine",
                    "core_shift_delta": round(mean_cum_shift, 3),
                    "core_shift_mean_m": round(mean_cum_shift, 3),
                }
            )
            _ephemeral_well_configs[(project_id, wn)] = eph

            after_idx = np.where(
                scope_mask & np.isfinite(new_cpore_arr) & (new_cpore_arr > 0.0)
            )[0]
            after_stats = compute_porosity_parity_stats(
                new_cpore_arr[after_idx], log_poro[after_idx], curve=target_poro
            )

            updated.append(
                {
                    "well_name": wn,
                    "zone": zone_filter or "ALL",
                    "delta_m": round(delta_m, 3),
                    "cumulative_shift_m": round(mean_cum_shift, 3),
                    "shifted_samples": shifted_sample_count,
                    "before_rmse": before_stats["rmse"],
                    "after_rmse": after_stats["rmse"],
                    "before_ccc": before_stats["ccc"],
                    "after_ccc": after_stats["ccc"],
                    "saved": req.save,
                }
            )

        return {
            "project_id": project_id,
            "saved": req.save,
            "updated_wells": len(updated),
            "results": updated,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Batch core shift failed for project %s", project_id)
        raise HTTPException(
            status_code=500, detail=f"Batch core shift failed: {e}"
        ) from e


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
                    restored_keys = sorted(restored_map.keys())
                    prov_view, stale_names, _warnings = (
                        _sync_well_curve_provenance_and_staleness(
                            project_id,
                            wn,
                            restores=restored_keys,
                            drop_ori=req.drop_ori,
                            changed_curves=restored_keys,
                            persist=req.save,
                        )
                    )
                    affected_wells += 1
                    all_restored.update(restored_map.keys())
                    well_summaries.append(
                        {
                            "well_name": wn,
                            "restored_curves": restored_keys,
                            "dropped_ori": dropped_ori,
                            "curve_provenance": prov_view,
                            "stale_curves": stale_names,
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
                    prov_view, stale_names, _warnings = (
                        _sync_well_curve_provenance_and_staleness(
                            project_id,
                            wn,
                            changed_curves=dropped,
                            persist=req.save,
                        )
                    )
                    affected_wells += 1
                    all_cleared.update(dropped)
                    well_summaries.append(
                        {
                            "well_name": wn,
                            "cleared_curves": dropped,
                            "curve_provenance": prov_view,
                            "stale_curves": stale_names,
                        }
                    )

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
