"""Workspace compute submodule: lithology."""

import logging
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

from quick_pp.app.backend.services.database import (
    dataframe_to_columnar,
    resolve_db_well_name,
)
from quick_pp.app.backend.services.provenance import (
    build_scope_metadata,
    compute_qc_counts,
    extract_provenance_params_from_request,
    record_workspace_calc_provenance,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.conditioning import harmonize_nuclear_logs
from quick_pp.config import Config
from quick_pp.constants import (
    BRENT_SUBARKOSE_HOST_DEFAULTS,
    TIGHT_CEMENT_DTC_US_FT,
)
from quick_pp.database import objects as db_objects
from quick_pp.lithology import (
    normalize_vsh_gr_transform,
    shale_volume_sp,
    spectral_cgr,
)
from quick_pp.lithology.carbonate import Carbonate
from quick_pp.lithology.multi_mineral import MultiMineral
from quick_pp.lithology.sand_shale import SandShale
from quick_pp.lithology.sand_silt_clay import SandSiltClay
from quick_pp.lithology.thin_beds import ThinBeds
from quick_pp.machine_learning.feature_engineering import (
    _detect_moderate_barite_pef,
    _normalize_tight_litho_mode,
    estimate_pore_filling_cement_fraction,
)
from quick_pp.porosity import density_porosity
from quick_pp.qaqc import (
    den_correction,
    den_correction_params_from_endpoints,
)

from ._badhole_helpers import (
    _load_well_hole_sections,
    _resolve_baseline_badhole_mask,
)
from ._common import (
    DRY_SILT_RHOB,
    MULTI_MINERAL_DEFAULT_INPUT_LOGS,
    MULTI_MINERAL_FLUID_QC_COLS,
    MULTI_MINERAL_FLUID_QC_RENAME,
    _apply_guarded_min_gr_dn,
    _apply_qc_weighted_inputs,
    _curve_summary_stats,
    _fill_series_with_imputed,
    _get_filtered_well_df,
    _record_well_model_config,
    _resolve_log_column,
    _save_curves_to_well,
    _select_nphi_rhob,
    _update_in_memory_well_cache,
)
from ._litho_helpers import (
    _TIGHT_MINERAL_TO_COL,
    ALL_LITHOLOGY_VOL_COLS,
    _apply_litho_manual_overrides,
    _coal_kwargs_from_req,
    _compute_carbonate_vsh,
    _compute_gamma_vsh_from_series,
    _compute_vsh_bundle_from_request,
    _compute_vsh_from_request,
    _compute_vsh_gr_bundle,
    _multi_mineral_determinacy_warnings,
    _multi_mineral_input_provenance,
    _multi_mineral_per_log_misfit,
    _resolve_baseline_coal_mask_with_diagnostics,
    _resolve_baseline_tight_mask_with_diagnostics,
    _resolve_multi_mineral_input_logs,
    _tight_kwargs_from_req,
)
from ._schemas import (
    GammaParameters,
    MultiMineralZoneConfig,
    WorkspaceLithologyRequest,
    WorkspaceResolutionEnhancementRequest,
    WorkspaceThomasStieberRequest,
    WorkspaceThomasStieberZoneParams,
)
from .conditioning import (
    _prepare_badhole_reconstructed_nd,
    _resolve_active_matrix_endpoints_for_den_corr,
)

router = APIRouter()
logger = logging.getLogger(__name__)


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
        carbonate_summary: Optional[Dict[str, Any]] = None
        badhole_rhob_summary: Optional[Dict[str, Any]] = None
        badhole_nphi_summary: Optional[Dict[str, Any]] = None
        badhole_nd_summary: Optional[Dict[str, Any]] = None
        bh_recon_curves: Dict[str, pd.Series] = {}
        save_cols: List[str] = []
        requested_logs: List[str] = []
        # Rows where badhole reconstruction replaced the measured curve (provenance)
        bh_spliced_masks: Dict[str, pd.Series] = {}
        mm_input_provenance: Optional[List[Dict[str, Any]]] = None
        mm_warnings: List[str] = []
        mm_diagnostics: Dict[str, Any] = {}

        enable_coal = bool(req.enable_coal_flagging)
        baseline_coal, coal_summary = _resolve_baseline_coal_mask_with_diagnostics(
            df,
            enable_coal_flagging=enable_coal,
            **_coal_kwargs_from_req(req),
        )
        bh_mode = (req.badhole_treatment or "none").strip().lower()
        if model == "multi_mineral" and "badhole_treatment" not in req.model_fields_set:
            # Multi-mineral default: repair + de-weight washouts rather than invert raw pad data
            bh_mode = "reconstruct"
        baseline_badhole = _resolve_baseline_badhole_mask(
            df, auto_detect_if_missing=(bh_mode != "none")
        )
        pef_barite_tight = pd.Series(False, index=df.index, dtype=bool)
        hs_tight = _load_well_hole_sections(project_id, well_name)
        if hs_tight and "DEPTH" in df.columns:
            d_t = pd.to_numeric(df["DEPTH"], errors="coerce")
            for sec in hs_tight:
                if sec.get("barite") is True:
                    try:
                        t_v = float(sec.get("top"))
                        b_v = float(sec.get("bottom"))
                        pef_barite_tight |= (d_t >= min(t_v, b_v)) & (
                            d_t <= max(t_v, b_v)
                        )
                    except (TypeError, ValueError):
                        continue
        nphi_tight_col = _resolve_log_column(
            df,
            "NPHI",
            use_hc_corrected=False,
            use_enhanced=req.use_enhanced_logs,
            use_imputed=bool(req.use_imputed_logs),
        )
        rhob_tight_col = _resolve_log_column(
            df,
            "RHOB",
            use_hc_corrected=False,
            use_enhanced=req.use_enhanced_logs,
            use_imputed=bool(req.use_imputed_logs),
        )
        baseline_tight, baseline_tight_min, tight_summary = (
            _resolve_baseline_tight_mask_with_diagnostics(
                df,
                enable_tight_flagging=bool(req.enable_tight_flagging),
                badhole_mask=baseline_badhole,
                coal_mask=baseline_coal,
                pef_barite_mask=pef_barite_tight,
                nphi_col=nphi_tight_col,
                rhob_col=rhob_tight_col,
                **_tight_kwargs_from_req(req),
            )
        )
        coal_mask, badhole_mask, tight_mask, tight_minerals = (
            _apply_litho_manual_overrides(
                df,
                baseline_coal,
                baseline_badhole,
                baseline_tight,
                baseline_tight_min,
                req.manual_overrides,
                default_tight_mineral=req.tight_mineral,
            )
        )
        active_badhole = badhole_mask & (~coal_mask) & (~tight_mask)

        # Detect missing (NaN) RHOB/NPHI gaps eligible for inline reconstruction
        has_missing_nd_lith = False
        if bh_mode == "reconstruct" and bool(req.badhole_infill_missing_nd):
            _rc_m = _resolve_log_column(
                df,
                "RHOB",
                use_hc_corrected=bool(req.use_hc_corrected),
                use_enhanced=bool(req.use_enhanced_logs),
                use_imputed=bool(req.use_imputed_logs),
            )
            _nc_m = _resolve_log_column(
                df,
                "NPHI",
                use_hc_corrected=bool(req.use_hc_corrected),
                use_enhanced=bool(req.use_enhanced_logs),
                use_imputed=bool(req.use_imputed_logs),
            )
            _miss_r = (
                _fill_series_with_imputed(
                    df,
                    pd.to_numeric(df[_rc_m], errors="coerce"),
                    "RHOB",
                    bool(req.use_imputed_logs),
                ).isna()
                & (~coal_mask)
                if _rc_m is not None
                else pd.Series(False, index=df.index, dtype=bool)
            )
            _miss_n = (
                _fill_series_with_imputed(
                    df,
                    pd.to_numeric(df[_nc_m], errors="coerce"),
                    "NPHI",
                    bool(req.use_imputed_logs),
                ).isna()
                & (~coal_mask)
                if (_nc_m is not None and req.badhole_nphi_scope != "rhob_only")
                else pd.Series(False, index=df.index, dtype=bool)
            )
            has_missing_nd_lith = bool((_miss_r | _miss_n).any())

        # Badhole RHOB (+ NPHI) reconstruction splices repaired logs on active_badhole (and
        # optional missing N-D gaps) BEFORE lithology modeling, honoring the active HC frame.
        if bh_mode == "reconstruct" and (active_badhole.any() or has_missing_nd_lith):
            nd_res = _prepare_badhole_reconstructed_nd(
                df=df,
                req=req,
                badhole_mask=badhole_mask,
                coal_mask=coal_mask,
                tight_mask=tight_mask,
                lith_model=model,
                method=req.badhole_rhob_method,
                nphi_method=req.badhole_nphi_method,
                nphi_scope=req.badhole_nphi_scope,
                nphi_dcali_threshold=float(req.badhole_nphi_dcali_threshold),
                nphi_max_threshold=float(req.badhole_nphi_max_threshold),
                use_env_corr_in_mild=bool(req.badhole_use_env_corr_in_mild),
                include_nphi=bool(req.badhole_rhob_include_nphi),
                use_existing_qaqc=bool(req.use_qaqc_rhob_recon),
                use_hc_corrected=bool(req.use_hc_corrected),
                splice_mode=req.badhole_splice_mode,
                taper_depth_ft=float(req.badhole_taper_depth_ft),
                infill_missing_nd=bool(req.badhole_infill_missing_nd),
                nphi_coupling=req.badhole_nphi_coupling,
                exclude_hc_from_calibration=bool(
                    req.badhole_exclude_hc_from_calibration
                ),
                exclude_rt_in_hc=req.badhole_exclude_rt_in_hc,
                fit_by_zone=bool(req.badhole_fit_by_zone),
            )
            rhob_corr_s = nd_res["rhob_corr"]
            rhob_syn_s = nd_res["rhob_syn"]
            den_flag_s = nd_res["den_flag"]
            rhob_sigma_s = nd_res.get("rhob_sigma")
            nphi_corr_s = nd_res["nphi_corr"]
            nphi_syn_s = nd_res["nphi_syn"]
            neu_flag_s = nd_res["neu_flag"]
            nphi_sigma_s = nd_res.get("nphi_sigma")
            missing_rhob_s = nd_res.get(
                "missing_rhob_mask", pd.Series(False, index=df.index, dtype=bool)
            )
            missing_nphi_s = nd_res.get(
                "missing_nphi_mask", pd.Series(False, index=df.index, dtype=bool)
            )
            nphi_mod_mask = nd_res["nphi_modified_mask"]
            badhole_rhob_summary = nd_res["rhob_summary"]
            badhole_nphi_summary = nd_res["nphi_summary"]
            badhole_nd_summary = nd_res["joint_summary"]

            splice_bh = (
                (active_badhole | missing_rhob_s)
                & (den_flag_s >= 0.5)
                & rhob_corr_s.notna()
            )
            splice_nphi_bh = (
                (active_badhole | missing_nphi_s) & nphi_mod_mask & nphi_corr_s.notna()
            )
            if splice_bh.any():
                bh_spliced_masks["RHOB"] = splice_bh
            if splice_nphi_bh.any():
                bh_spliced_masks["NPHI"] = splice_nphi_bh
            if splice_bh.any() or splice_nphi_bh.any():
                df = df.copy()
                if splice_bh.any():
                    for rhob_target_col in ("RHOB", "RHOB_ENH", "RHOB_HC", "RHOB_IMP"):
                        if rhob_target_col in df.columns:
                            df[rhob_target_col] = pd.to_numeric(
                                df[rhob_target_col], errors="coerce"
                            )
                            df.loc[splice_bh, rhob_target_col] = rhob_corr_s.loc[
                                splice_bh
                            ]
                if splice_nphi_bh.any():
                    for nphi_target_col in ("NPHI", "NPHI_ENH", "NPHI_HC", "NPHI_IMP"):
                        if nphi_target_col in df.columns:
                            df[nphi_target_col] = pd.to_numeric(
                                df[nphi_target_col], errors="coerce"
                            )
                            df.loc[splice_nphi_bh, nphi_target_col] = nphi_corr_s.loc[
                                splice_nphi_bh
                            ]
                if (
                    bool(req.use_qaqc_rhob_recon)
                    and "DTC_CORR" in df.columns
                    and "DTC_CORR_FLAG" in df.columns
                ):
                    dtc_c = pd.to_numeric(df["DTC_CORR"], errors="coerce")
                    dtc_f = pd.to_numeric(df["DTC_CORR_FLAG"], errors="coerce").fillna(
                        0.0
                    )
                    splice_dtc_bh = (dtc_f >= 0.5) & dtc_c.notna()
                    if splice_dtc_bh.any():
                        bh_spliced_masks["DTC"] = splice_dtc_bh
                        for dtc_target_col in ("DTC", "DT", "DTCO", "AC"):
                            if dtc_target_col in df.columns:
                                df[dtc_target_col] = pd.to_numeric(
                                    df[dtc_target_col], errors="coerce"
                                )
                                df.loc[splice_dtc_bh, dtc_target_col] = dtc_c.loc[
                                    splice_dtc_bh
                                ]
            bh_recon_curves = {
                "RHOB_DEN_CORR": rhob_corr_s,
                "RHOB_SYN": rhob_syn_s,
                "DEN_CORR_FLAG": den_flag_s,
            }
            if rhob_sigma_s is not None and rhob_sigma_s.notna().any():
                bh_recon_curves["RHOB_RECON_SIGMA"] = rhob_sigma_s
            if badhole_nphi_summary.get("enabled"):
                bh_recon_curves["NPHI_NEU_CORR"] = nphi_corr_s
                bh_recon_curves["NPHI_SYN"] = nphi_syn_s
                bh_recon_curves["NEU_CORR_FLAG"] = neu_flag_s
                if nphi_sigma_s is not None and nphi_sigma_s.notna().any():
                    bh_recon_curves["NPHI_RECON_SIGMA"] = nphi_sigma_s

        if model == "ssc":
            nphi, rhob = _select_nphi_rhob(
                df,
                use_hc_corrected=req.use_hc_corrected,
                use_enhanced=req.use_enhanced_logs,
                use_imputed=bool(req.use_imputed_logs),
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
            vsh_gr_s, igr_s, gr_clean_line_s, gr_shale_line_s = (
                _compute_vsh_bundle_from_request(
                    df, req, use_enhanced=req.use_enhanced_logs
                )
            )
            if (
                getattr(req, "vsh_gr_composite_mode", "none") == "min_gr_dn"
                and vsh_gr_s.notna().any()
            ):
                vsh_gr_s = _apply_guarded_min_gr_dn(vsh_gr_s, out_df["VSH_DN"], df)
            if vsh_gr_s.notna().any():
                out_df["VSH_GR"] = vsh_gr_s
            if gr_clean_line_s.notna().any():
                out_df["GR_CLEAN_LINE"] = gr_clean_line_s
            if gr_shale_line_s.notna().any():
                out_df["GR_SHALE_LINE"] = gr_shale_line_s
            if (
                normalize_vsh_gr_transform(getattr(req, "vsh_gr_transform", "linear"))
                != "linear"
                and igr_s.notna().any()
            ):
                out_df["IGR"] = igr_s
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
                c
                for c in (
                    "VSH_GR",
                    "VSH_DN",
                    "IGR",
                    "GR_CLEAN_LINE",
                    "GR_SHALE_LINE",
                    "CGR_SYN",
                )
                if c in out_df.columns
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
                use_imputed=bool(req.use_imputed_logs),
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
            vsh_gr_s, igr_s, gr_clean_line_s, gr_shale_line_s = (
                _compute_vsh_bundle_from_request(
                    df, req, use_enhanced=req.use_enhanced_logs
                )
            )
            if (
                getattr(req, "vsh_gr_composite_mode", "none") == "min_gr_dn"
                and vsh_gr_s.notna().any()
            ):
                vsh_gr_s = _apply_guarded_min_gr_dn(vsh_gr_s, out_df["VSH_DN"], df)
            if vsh_gr_s.notna().any():
                out_df["VSH_GR"] = vsh_gr_s
            if gr_clean_line_s.notna().any():
                out_df["GR_CLEAN_LINE"] = gr_clean_line_s
            if gr_shale_line_s.notna().any():
                out_df["GR_SHALE_LINE"] = gr_shale_line_s
            if (
                normalize_vsh_gr_transform(getattr(req, "vsh_gr_transform", "linear"))
                != "linear"
                and igr_s.notna().any()
            ):
                out_df["IGR"] = igr_s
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
                c
                for c in (
                    "VSH_GR",
                    "VSH_DN",
                    "IGR",
                    "GR_CLEAN_LINE",
                    "GR_SHALE_LINE",
                    "CGR_SYN",
                )
                if c in out_df.columns
            ]

            crossplot_meta = {
                "dry_sand_point": list(ss_model.dry_sand_point),
                "dry_clay_point": list(ss_model.dry_clay_point),
                "fluid_point": list(ss_model.fluid_point),
            }

        elif model == "carbonate":
            nphi, rhob = _select_nphi_rhob(
                df,
                use_hc_corrected=req.use_hc_corrected,
                use_enhanced=req.use_enhanced_logs,
                use_imputed=bool(req.use_imputed_logs),
            )
            valid_mask = nphi.notna() & rhob.notna()
            if not valid_mask.any():
                raise ValueError(
                    "No valid NPHI and RHOB pairs found in the selected interval"
                )

            vsh_gr_s, vsh_v, spectral_coverage_pct, gamma_notice = (
                _compute_carbonate_vsh(
                    df, req, valid_mask, use_enhanced=req.use_enhanced_logs
                )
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

            nphi_v = nphi.loc[valid_mask].to_numpy(dtype=float)
            rhob_v = rhob.loc[valid_mask].to_numpy(dtype=float)

            dry_clay_pt = (
                (
                    float(req.dry_clay_point[0])
                    if req.dry_clay_point[0] is not None
                    else float(Config.CARB_NEU_DEN_ENDPOINTS["DRY_CLAY_POINT"][0]),
                    float(req.dry_clay_point[1])
                    if req.dry_clay_point[1] is not None
                    else float(Config.CARB_NEU_DEN_ENDPOINTS["DRY_CLAY_POINT"][1]),
                )
                if req.dry_clay_point
                else Config.CARB_NEU_DEN_ENDPOINTS["DRY_CLAY_POINT"]
            )
            carb_model_obj = Carbonate(
                dry_calc_point=req.dry_calc_point,
                dry_dolo_point=req.dry_dolo_point,
                dry_clay_point=dry_clay_pt,
                fluid_point=req.fluid_point,
                pef_calc=req.pef_calc,
                pef_dolo=req.pef_dolo,
                pef_clay=req.pef_clay,
                pef_fluid=req.pef_fluid,
            )

            carb_sub = req.carbonate_model
            carb_type = req.carbonate_type
            carb_method = req.carbonate_method
            vclay_src = req.carbonate_vclay_source
            pef_col = _resolve_log_column(
                df,
                "PEF",
                use_hc_corrected=False,
                use_enhanced=req.use_enhanced_logs,
                use_imputed=bool(req.use_imputed_logs),
            )
            pef_available = pef_col is not None
            barite_fallback_count = 0
            method_used = carb_method
            notice: Optional[str] = None

            if carb_sub == "single":
                vcld_arr, vcalc_arr, vdolo_arr = carb_model_obj.estimate_lithology(
                    nphi_v,
                    rhob_v,
                    vsh_gr=vsh_v,
                    model="single",
                    method="neu_den",
                    carbonate_type=carb_type,
                    vclay_source=vclay_src,
                )
                method_used = f"single_{vclay_src}"
            else:
                # Double-mineral carbonate: Calcite + Dolomite + Clay
                if carb_method == "den_pef":
                    if not pef_available:
                        method_used = "neu_den"
                        notice = (
                            "PEF curve not found in well; automatically fell back "
                            "to Neutron-Density crossplot."
                        )
                        vcld_arr, vcalc_arr, vdolo_arr = (
                            carb_model_obj.estimate_lithology(
                                nphi_v,
                                rhob_v,
                                vsh_gr=vsh_v,
                                model="double",
                                method="neu_den",
                                apply_clay_correction=True,
                            )
                        )
                    else:
                        pef_s = pd.to_numeric(df[pef_col], errors="coerce")
                        pef_barite_mask = pd.Series(False, index=df.index, dtype=bool)
                        if "ENV_QC_REASON" in df.columns:
                            env_reason = (
                                pd.to_numeric(df["ENV_QC_REASON"], errors="coerce")
                                .fillna(0)
                                .astype(int)
                            )
                            pef_barite_mask |= (env_reason & 2048) != 0
                        hs_carb = _load_well_hole_sections(project_id, well_name)
                        if hs_carb and "DEPTH" in df.columns:
                            d_carb = pd.to_numeric(df["DEPTH"], errors="coerce")
                            for sec in hs_carb:
                                if sec.get("barite") is True:
                                    try:
                                        t_v = float(sec.get("top"))
                                        b_v = float(sec.get("bottom"))
                                        pef_barite_mask |= (d_carb >= min(t_v, b_v)) & (
                                            d_carb <= max(t_v, b_v)
                                        )
                                    except (TypeError, ValueError):
                                        continue
                        pef_barite_mask |= pef_s.notna() & (pef_s > 10.0)

                        pef_v = pef_s.loc[valid_mask].to_numpy(dtype=float)
                        barite_v = pef_barite_mask.loc[valid_mask].to_numpy(dtype=bool)
                        pef_missing_v = ~np.isfinite(pef_v)
                        fallback_v = barite_v | pef_missing_v
                        barite_fallback_count = int(np.sum(barite_v))

                        # Always compute N-D fallback where PEF is missing or barite-contaminated
                        if np.all(fallback_v):
                            method_used = "neu_den"
                            notice = (
                                f"All valid PEF samples flagged as barite-contaminated "
                                f"({barite_fallback_count} pts) or missing; used NPHI-RHOB fallback."
                            )
                            vcld_arr, vcalc_arr, vdolo_arr = (
                                carb_model_obj.estimate_lithology(
                                    nphi_v,
                                    rhob_v,
                                    vsh_gr=vsh_v,
                                    model="double",
                                    method="neu_den",
                                    apply_clay_correction=True,
                                )
                            )
                        else:
                            pef_clean_v = np.where(fallback_v, np.nan, pef_v)
                            vcld_pef, vcalc_pef, vdolo_pef = (
                                carb_model_obj.estimate_lithology(
                                    nphi_v,
                                    rhob_v,
                                    pef=pef_clean_v,
                                    vsh_gr=vsh_v,
                                    model="double",
                                    method="den_pef",
                                    apply_clay_correction=True,
                                    linearize_pef=req.carbonate_linearize_pef,
                                )
                            )
                            if np.any(fallback_v):
                                vcld_nd, vcalc_nd, vdolo_nd = (
                                    carb_model_obj.estimate_lithology(
                                        nphi_v,
                                        rhob_v,
                                        vsh_gr=vsh_v,
                                        model="double",
                                        method="neu_den",
                                        apply_clay_correction=True,
                                    )
                                )
                                vcld_arr = np.where(fallback_v, vcld_nd, vcld_pef)
                                vcalc_arr = np.where(fallback_v, vcalc_nd, vcalc_pef)
                                vdolo_arr = np.where(fallback_v, vdolo_nd, vdolo_pef)
                                if barite_fallback_count > 0:
                                    notice = (
                                        f"Barite mud / high PEF (>10 b/e) detected on "
                                        f"{barite_fallback_count} samples; auto-fell back to NPHI-RHOB there."
                                    )
                            else:
                                vcld_arr, vcalc_arr, vdolo_arr = (
                                    vcld_pef,
                                    vcalc_pef,
                                    vdolo_pef,
                                )
                else:
                    vcld_arr, vcalc_arr, vdolo_arr = carb_model_obj.estimate_lithology(
                        nphi_v,
                        rhob_v,
                        vsh_gr=vsh_v,
                        model="double",
                        method="neu_den",
                        apply_clay_correction=True,
                    )

            vclay_s = pd.Series(np.nan, index=df.index, dtype=float)
            vcalc_s = pd.Series(np.nan, index=df.index, dtype=float)
            vdolo_s = pd.Series(np.nan, index=df.index, dtype=float)
            vclay_s.loc[valid_mask] = np.clip(
                np.asarray(vcld_arr, dtype=float), 0.0, 1.0
            )
            vcalc_s.loc[valid_mask] = np.clip(
                np.asarray(vcalc_arr, dtype=float), 0.0, 1.0
            )
            vdolo_s.loc[valid_mask] = np.clip(
                np.asarray(vdolo_arr, dtype=float), 0.0, 1.0
            )

            out_df["VCLAY"] = vclay_s
            out_df["VCALC"] = vcalc_s
            out_df["VDOLO"] = vdolo_s
            if carb_sub == "single" and vclay_src == "neu_den":
                out_df["VSH_DN"] = vclay_s

            # Zero out non-carbonate mineral volumes so stale clastic/evaporite volumes do not persist
            for mcol in ALL_LITHOLOGY_VOL_COLS:
                if mcol not in ("VCALC", "VDOLO", "VCLAY"):
                    zero_s = pd.Series(np.nan, index=df.index, dtype=float)
                    zero_s.loc[valid_mask] = 0.0
                    out_df[mcol] = zero_s
            save_cols = list(ALL_LITHOLOGY_VOL_COLS) + [
                c for c in ("VSH_GR", "VSH_DN", "CGR_SYN") if c in out_df.columns
            ]

            crossplot_meta = {
                "dry_calc_point": list(carb_model_obj.dry_calc_point),
                "dry_dolo_point": list(carb_model_obj.dry_dolo_point),
                "dry_clay_point": list(carb_model_obj.dry_clay_point),
                "fluid_point": list(carb_model_obj.fluid_point),
                "pef_calc": carb_model_obj.pef_calc,
                "pef_dolo": carb_model_obj.pef_dolo,
                "pef_clay": carb_model_obj.pef_clay,
                "pef_fluid": carb_model_obj.pef_fluid,
                "carbonate_model": carb_sub,
                "carbonate_type": carb_type,
                "carbonate_method": method_used,
                "linearize_pef": req.carbonate_linearize_pef,
            }
            notices = [
                msg
                for msg in (
                    gamma_notice
                    if not (carb_sub == "single" and vclay_src == "neu_den")
                    else None,
                    notice,
                )
                if msg
            ]
            carbonate_summary = {
                "carbonate_model": carb_sub,
                "carbonate_type": carb_type,
                "method_requested": carb_method,
                "method_used": method_used,
                "vclay_source": vclay_src if carb_sub == "single" else "gamma",
                "gamma_source_requested": source,
                "spectral_coverage_pct": spectral_coverage_pct,
                "linearize_pef": bool(req.carbonate_linearize_pef),
                "pef_available": pef_available,
                "barite_fallback_count": barite_fallback_count,
                "mean_vcalc": round(float(vcalc_s.dropna().mean()), 4)
                if vcalc_s.notna().any()
                else None,
                "mean_vdolo": round(float(vdolo_s.dropna().mean()), 4)
                if vdolo_s.notna().any()
                else None,
                "mean_vclay": round(float(vclay_s.dropna().mean()), 4)
                if vclay_s.notna().any()
                else None,
                "notice": " ".join(notices) if notices else None,
            }

        elif model == "multi_mineral":
            mm_preset = (
                str(getattr(req, "mineral_preset", "standard") or "standard")
                .strip()
                .lower()
            )
            requested_logs = [
                str(name).strip().upper() for name in (req.input_logs or []) if name
            ]
            if mm_preset == "brent_subarkose_calcite_4log" and not requested_logs:
                # Parsimonious 4-log suite (excludes barite-prone PEF)
                requested_logs = [
                    name
                    for name in ("GR", "NPHI", "RHOB", "DTC")
                    if _resolve_log_column(
                        df,
                        name,
                        use_hc_corrected=req.use_hc_corrected,
                        use_enhanced=req.use_enhanced_logs,
                        use_imputed=bool(req.use_imputed_logs),
                    )
                    is not None
                ]
            elif not requested_logs:
                requested_logs = [
                    name
                    for name in MULTI_MINERAL_DEFAULT_INPUT_LOGS
                    if _resolve_log_column(
                        df,
                        name,
                        use_hc_corrected=req.use_hc_corrected,
                        use_enhanced=req.use_enhanced_logs,
                        use_imputed=bool(req.use_imputed_logs),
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
                use_imputed=bool(req.use_imputed_logs),
            )
            # Exclude barite-corrupted PEF (>10 b/e-, barite flag, or moderate mudcake
            # elevation where porous clean sands read median PEF > 3.5 b/e) from inversion.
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
                # Moderate barite mudcake check on clean porous sand baseline
                mod_barite = False
                if "NPHI" in input_logs and "RHOB" in input_logs:
                    mod_barite = _detect_moderate_barite_pef(
                        pef_s.to_numpy(dtype=float),
                        input_logs["NPHI"].to_numpy(dtype=float),
                        input_logs["RHOB"].to_numpy(dtype=float),
                        input_logs["GR"].to_numpy(dtype=float)
                        if "GR" in input_logs
                        else None,
                    )
                if mod_barite:
                    pef_barite_mask |= pef_s.notna()
                pef_barite_rows = int((pef_barite_mask & pef_s.notna()).sum())
                if pef_barite_mask.any():
                    masked_pef = pef_s.where(~pef_barite_mask, np.nan)
                    if not masked_pef.notna().any() and len(input_logs) > 2:
                        input_logs.pop("PEF", None)
                        if mod_barite:
                            mm_warnings.append(
                                "PEF dropped from the inversion: porous clean-sand median PEF "
                                "exceeds 3.5 b/e, indicating moderate barite-weighted mudcake."
                            )
                        else:
                            mm_warnings.append(
                                "PEF dropped from the inversion: every sample is barite-affected "
                                "(PEF > 10 b/e, barite flag, or barite hole section)."
                            )
                    else:
                        input_logs["PEF"] = masked_pef
                    finite_counts = sum(s.notna() for s in input_logs.values())
                    valid_mask = finite_counts >= min(3, len(input_logs))
            else:
                pef_barite_rows = 0

            mm_input_provenance, prov_warnings = _multi_mineral_input_provenance(
                df,
                requested_logs,
                input_logs,
                use_hc_corrected=bool(req.use_hc_corrected),
                use_enhanced=bool(req.use_enhanced_logs),
                bh_spliced_masks=bh_spliced_masks,
                pef_barite_rows=pef_barite_rows,
                use_imputed=bool(req.use_imputed_logs),
            )
            mm_warnings.extend(prov_warnings)
            if not valid_mask.any():
                raise ValueError(
                    "No depth rows carry enough valid measurements for multi-mineral "
                    f"inversion using logs: {', '.join(requested_logs)}"
                )

            if mm_preset == "brent_subarkose_calcite_4log":
                selected_minerals = ["QUARTZ", "CALCITE", "SHALE"]
                if "DTC" not in input_logs:
                    mm_warnings.append(
                        "4-Log Sub-Arkose + Calcite preset active without DTC: "
                        "system has 0 redundant QC degrees of freedom (3 logs + closure = 4 unknowns)."
                    )
            else:
                selected_minerals = [m.upper() for m in (req.minerals or []) if m]
                if not selected_minerals:
                    selected_minerals = ["QUARTZ", "CALCITE", "DOLOMITE", "SHALE"]

            # Build instance-local mineral responses without mutating global Config
            mm_responses: Dict[str, Dict[str, float]] = {
                k: dict(v) for k, v in Config.MINERALS_LOG_VALUE.items()
            }
            if mm_preset == "brent_subarkose_calcite_4log":
                # Sub-arkosic Brent host sand (e.g. ~80% quartz + ~20% K-feldspar):
                # defaults anchored in quick_pp.constants.BRENT_SUBARKOSE_HOST_DEFAULTS.
                sand_rho = (
                    float(req.dry_sand_point[1])
                    if "dry_sand_point" in req.model_fields_set
                    else float(BRENT_SUBARKOSE_HOST_DEFAULTS["RHOB"])
                )
                sand_nphi = (
                    float(req.dry_sand_point[0])
                    if "dry_sand_point" in req.model_fields_set
                    else float(BRENT_SUBARKOSE_HOST_DEFAULTS["NPHI"])
                )
                mm_responses["QUARTZ"]["RHOB"] = sand_rho
                mm_responses["QUARTZ"]["NPHI"] = sand_nphi
                mm_responses["QUARTZ"]["DTC"] = float(
                    BRENT_SUBARKOSE_HOST_DEFAULTS["DTC"]
                )
                mm_responses["CALCITE"]["DTC"] = float(
                    TIGHT_CEMENT_DTC_US_FT["CALCITE"]
                )
                if req.dry_clay_point and req.dry_clay_point[1] is not None:
                    mm_responses["SHALE"]["RHOB"] = float(req.dry_clay_point[1])
                if req.dry_clay_point and req.dry_clay_point[0] is not None:
                    mm_responses["SHALE"]["NPHI"] = float(req.dry_clay_point[0])
            elif "dry_clay_point" in req.model_fields_set and req.dry_clay_point:
                if req.dry_clay_point[1] is not None:
                    mm_responses["SHALE"]["RHOB"] = float(req.dry_clay_point[1])
                if req.dry_clay_point[0] is not None:
                    mm_responses["SHALE"]["NPHI"] = float(req.dry_clay_point[0])
            if req.gr_clean is not None:
                for clean_min in (
                    "QUARTZ",
                    "CALCITE",
                    "DOLOMITE",
                    "ANHYDRITE",
                    "GYPSUM",
                    "HALITE",
                ):
                    if clean_min in mm_responses:
                        mm_responses[clean_min]["GR"] = float(req.gr_clean)
            if req.gr_clay is not None and "SHALE" in mm_responses:
                mm_responses["SHALE"]["GR"] = float(req.gr_clay)

            # Apply explicit per-mineral endpoint overrides (highest precedence)
            if req.mineral_endpoints:
                for m_raw, props in req.mineral_endpoints.items():
                    m_key = str(m_raw).strip().upper()
                    if m_key not in mm_responses or not isinstance(props, dict):
                        continue
                    for prop_k, prop_v in props.items():
                        try:
                            f_val = float(prop_v)
                        except (TypeError, ValueError):
                            continue
                        if np.isfinite(f_val):
                            mm_responses[m_key][str(prop_k).strip().upper()] = f_val

            # Normalize per-mineral volume bounds and tool uncertainties
            mm_bounds: Dict[str, Tuple[float, float]] = {}
            if req.mineral_bounds:
                for m_raw, b_pair in req.mineral_bounds.items():
                    m_key = str(m_raw).strip().upper()
                    if len(b_pair) == 2:
                        lo = float(np.clip(float(b_pair[0]), 0.0, 1.0))
                        hi = float(np.clip(float(b_pair[1]), lo, 1.0))
                        mm_bounds[m_key] = (lo, hi)

            mm_uncertainties: Dict[str, float] = {}
            if req.tool_uncertainties:
                for l_raw, sig_v in req.tool_uncertainties.items():
                    try:
                        s_val = float(sig_v)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(s_val) and s_val > 1e-6:
                        mm_uncertainties[str(l_raw).strip().upper()] = s_val

            mm_sonic_model = (
                str(getattr(req, "sonic_model", "wyllie") or "wyllie").strip().lower()
            )
            if mm_sonic_model not in ("wyllie", "rhg"):
                mm_sonic_model = "wyllie"

            # Resolve flag-gated mineral sub-models (coal_only / tight_only)
            gates_norm: Dict[str, str] = {}
            if req.mineral_gates:
                for m_raw, g_val in req.mineral_gates.items():
                    gates_norm[str(m_raw).strip().upper()] = str(g_val).strip().lower()
            if (
                getattr(req, "gate_tight_flag", False)
                and "CALCITE" in selected_minerals
                and "CALCITE" not in gates_norm
            ):
                gates_norm["CALCITE"] = "tight_only"

            # Resolve per-row formation zone names (ZONES column with formation-tops fallback)
            mm_zone_s = (
                df["ZONES"].fillna("").astype(str).str.strip()
                if "ZONES" in df.columns
                else pd.Series("", index=df.index, dtype=str)
            )
            if not (mm_zone_s != "").any() and "DEPTH" in df.columns:
                try:
                    db_name_mm = resolve_db_well_name(project_id, well_name)
                    with get_db() as session_mm:
                        proj_mm = db_objects.Project.load(session_mm, project_id)
                        well_mm = proj_mm.get_well(db_name_mm)
                        tops_mm = well_mm.get_formation_tops()
                        if tops_mm is not None and not tops_mm.empty:
                            tops_sorted_mm = tops_mm.sort_values("depth").reset_index(
                                drop=True
                            )
                            d_num_mm = pd.to_numeric(df["DEPTH"], errors="coerce")
                            for idx_t, trow in tops_sorted_mm.iterrows():
                                tname = str(trow.get("name") or "").strip()
                                if not tname:
                                    continue
                                top_d = float(trow["depth"])
                                bot_d = (
                                    float(tops_sorted_mm.iloc[idx_t + 1]["depth"])
                                    if idx_t + 1 < len(tops_sorted_mm)
                                    else float("inf")
                                )
                                in_top = (
                                    d_num_mm.notna()
                                    & (d_num_mm >= top_d)
                                    & (d_num_mm < bot_d)
                                )
                                mm_zone_s.loc[in_top] = tname
                except Exception as exc_z:
                    logger.debug(
                        f"Multi-mineral formation-top fallback skipped: {exc_z}"
                    )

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

            rt_series_full = None
            if use_rt and rt_col is not None:
                rt_s = pd.to_numeric(df[rt_col], errors="coerce")
                if rt_s.loc[valid_mask].notna().any():
                    rt_series_full = rt_s

            # Bad-hole down-weighting inside the inversion. Measured pad curves (RHOB, PEF/U)
            # are almost ignored in washouts; NPHI and DTC are moderately de-weighted. Curves
            # replaced by badhole reconstruction are modelled values, so they are kept as a
            # soft prior (0.30) instead of being trusted like a good-hole measurement.
            mm_bh_weights: Dict[str, float] = {}
            if bh_mode != "none" and active_badhole.loc[valid_mask].any():
                for spliced_log in bh_spliced_masks:
                    if spliced_log in ("RHOB", "NPHI"):
                        mm_bh_weights[spliced_log] = 0.30

            def _run_mm_slice(
                slice_mask: pd.Series,
                slice_minerals: List[str],
                slice_phi_max: float,
                slice_responses: Dict[str, Dict[str, float]],
                slice_bounds: Dict[str, Tuple[float, float]],
                slice_uncertainties: Dict[str, float],
                slice_sonic: str,
                slice_logs_dict: Dict[str, pd.Series],
            ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
                slice_model = MultiMineral(
                    minerals=slice_minerals,
                    phi_max=slice_phi_max,
                    linearize_pef=req.linearize_pef,
                    responses=slice_responses,
                    mineral_bounds=slice_bounds or None,
                    tool_uncertainties=slice_uncertainties or None,
                    sonic_model=slice_sonic,
                )
                slice_bh = (
                    active_badhole.loc[slice_mask].to_numpy(dtype=bool)
                    if bh_mode != "none" and active_badhole.loc[slice_mask].any()
                    else None
                )
                slice_rt = (
                    rt_series_full.loc[slice_mask].to_numpy(dtype=float)
                    if rt_series_full is not None
                    else None
                )
                slice_res = slice_model.estimate_lithology(
                    logs={
                        name: series[slice_mask].to_numpy(dtype=float)
                        for name, series in slice_logs_dict.items()
                    },
                    rt=slice_rt,
                    auto_scale=req.auto_scale,
                    phi_max=slice_phi_max,
                    linearize_pef=req.linearize_pef,
                    bad_hole_mask=slice_bh,
                    bad_hole_channel_weights=mm_bh_weights or None,
                    sonic_model=slice_sonic,
                )
                slice_diag = dict(getattr(slice_model, "last_diagnostics", {}) or {})
                s_n_lin = len(slice_diag.get("linear_logs") or slice_logs_dict)
                s_n_unk = int(slice_diag.get("n_unknowns") or (len(slice_minerals) + 1))
                if "N_LOGS_USED" in slice_res.columns:
                    n_used_s = pd.to_numeric(slice_res["N_LOGS_USED"], errors="coerce")
                    low_c = n_used_s.notna() & (
                        (n_used_s < s_n_lin) | ((n_used_s + 1) < s_n_unk)
                    )
                    slice_res["MM_LOW_CONF"] = np.where(n_used_s.notna(), low_c, np.nan)
                slice_res = slice_res.rename(columns=MULTI_MINERAL_FLUID_QC_RENAME)
                return slice_res, slice_diag

            def _run_mm_for_scope(
                scope_mask: pd.Series,
                z_cfg: Optional[MultiMineralZoneConfig] = None,
            ) -> Tuple[
                List[Tuple[pd.Series, pd.DataFrame]],
                Dict[str, Any],
                pd.Series,
                pd.Series,
                List[str],
            ]:
                s_minerals = (
                    [m.upper() for m in z_cfg.minerals if m]
                    if (z_cfg and z_cfg.minerals)
                    else list(selected_minerals)
                )
                if not s_minerals:
                    s_minerals = list(selected_minerals)
                s_responses = {k: dict(v) for k, v in mm_responses.items()}
                if z_cfg and z_cfg.mineral_endpoints:
                    for m_raw, props in z_cfg.mineral_endpoints.items():
                        m_key = str(m_raw).strip().upper()
                        if m_key not in s_responses or not isinstance(props, dict):
                            continue
                        for prop_k, prop_v in props.items():
                            try:
                                f_val = float(prop_v)
                            except (TypeError, ValueError):
                                continue
                            if np.isfinite(f_val):
                                s_responses[m_key][str(prop_k).strip().upper()] = f_val
                s_bounds = dict(mm_bounds)
                if z_cfg and z_cfg.mineral_bounds is not None:
                    for m_raw, b_pair in z_cfg.mineral_bounds.items():
                        m_key = str(m_raw).strip().upper()
                        if len(b_pair) == 2:
                            lo = float(np.clip(float(b_pair[0]), 0.0, 1.0))
                            hi = float(np.clip(float(b_pair[1]), lo, 1.0))
                            s_bounds[m_key] = (lo, hi)
                s_unc = dict(mm_uncertainties)
                if z_cfg and z_cfg.tool_uncertainties:
                    for l_raw, sig_v in z_cfg.tool_uncertainties.items():
                        try:
                            s_val = float(sig_v)
                        except (TypeError, ValueError):
                            continue
                        if np.isfinite(s_val) and s_val > 1e-6:
                            s_unc[str(l_raw).strip().upper()] = s_val
                s_sonic = (
                    z_cfg.sonic_model
                    if (z_cfg and z_cfg.sonic_model in ("wyllie", "rhg"))
                    else mm_sonic_model
                )
                s_phi_max = (
                    float(z_cfg.phi_max)
                    if (z_cfg and z_cfg.phi_max is not None)
                    else float(req.phi_max)
                )
                s_gate_coal = (
                    bool(z_cfg.gate_coal_flag)
                    if (z_cfg and z_cfg.gate_coal_flag is not None)
                    else bool(getattr(req, "gate_coal_flag", False))
                )
                s_gate_tight = (
                    bool(z_cfg.gate_tight_flag)
                    if (z_cfg and z_cfg.gate_tight_flag is not None)
                    else bool(getattr(req, "gate_tight_flag", False))
                )
                s_gates: Dict[str, str] = dict(gates_norm)
                if z_cfg and z_cfg.mineral_gates is not None:
                    s_gates = {
                        str(k).strip().upper(): str(v).strip().lower()
                        for k, v in z_cfg.mineral_gates.items()
                    }
                if (
                    s_gate_tight
                    and "CALCITE" in s_minerals
                    and "CALCITE" not in s_gates
                ):
                    s_gates["CALCITE"] = "tight_only"

                s_logs = dict(input_logs)
                if z_cfg and z_cfg.input_logs:
                    wanted = {
                        str(x).strip().upper()
                        for x in z_cfg.input_logs
                        if x and str(x).strip().upper() != "RT"
                    }
                    filtered_logs = {k: v for k, v in input_logs.items() if k in wanted}
                    if filtered_logs:
                        s_logs = filtered_logs

                s_coal_only = [
                    m for m in s_minerals if s_gates.get(m, "always") == "coal_only"
                ]
                s_tight_only = [
                    m for m in s_minerals if s_gates.get(m, "always") == "tight_only"
                ]
                s_base = [m for m in s_minerals if s_gates.get(m, "always") == "always"]
                if not s_base:
                    s_base = list(s_minerals)
                    s_tight_only = []
                s_tight_mins = list(dict.fromkeys(s_base + s_tight_only))
                s_use_coal = bool(s_gate_coal or s_coal_only)
                s_coal_mins = list(
                    dict.fromkeys(["COAL", "SHALE", "QUARTZ"] + s_coal_only)
                )
                s_coal_mask = (
                    (scope_mask & coal_mask)
                    if s_use_coal
                    else pd.Series(False, index=df.index, dtype=bool)
                )
                s_use_tight = bool(len(s_tight_only) > 0 and len(s_base) >= 1)
                s_tight_mask = (
                    (scope_mask & (~s_coal_mask) & tight_mask)
                    if s_use_tight
                    else pd.Series(False, index=df.index, dtype=bool)
                )
                s_main_mask = scope_mask & (~s_coal_mask) & (~s_tight_mask)

                out_slices: List[Tuple[pd.Series, pd.DataFrame]] = []
                scope_diag: Dict[str, Any] = {}
                if s_main_mask.any():
                    r_m, d_m = _run_mm_slice(
                        s_main_mask,
                        s_base,
                        s_phi_max,
                        s_responses,
                        s_bounds,
                        s_unc,
                        s_sonic,
                        s_logs,
                    )
                    out_slices.append((s_main_mask, r_m))
                    scope_diag = d_m
                if s_tight_mask.any():
                    r_t, d_t = _run_mm_slice(
                        s_tight_mask,
                        s_tight_mins,
                        s_phi_max,
                        s_responses,
                        s_bounds,
                        s_unc,
                        s_sonic,
                        s_logs,
                    )
                    out_slices.append((s_tight_mask, r_t))
                    if not scope_diag:
                        scope_diag = d_t
                if s_coal_mask.any():
                    r_c, d_c = _run_mm_slice(
                        s_coal_mask,
                        s_coal_mins,
                        min(s_phi_max, 0.02),
                        s_responses,
                        s_bounds,
                        s_unc,
                        s_sonic,
                        s_logs,
                    )
                    out_slices.append((s_coal_mask, r_c))
                    if not scope_diag:
                        scope_diag = d_c
                coal_solved_here = scope_mask if ("COAL" in s_base) else s_coal_mask
                return out_slices, scope_diag, coal_solved_here, s_tight_mask, s_base

            mm_diagnostics: Dict[str, Any] = {}
            slice_outputs: List[Tuple[pd.Series, pd.DataFrame]] = []
            coal_sub_mask = pd.Series(False, index=df.index, dtype=bool)
            tight_sub_mask = pd.Series(False, index=df.index, dtype=bool)
            mm_coal_solved_mask = pd.Series(False, index=df.index, dtype=bool)
            mm_zone_diagnostics: Dict[str, Dict[str, Any]] = {}
            mm_custom_zones_applied: List[str] = []

            zone_cfg_map = req.zone_configs or {}
            if zone_cfg_map and (mm_zone_s != "").any():
                z_lookup = {
                    str(k).strip().lower(): (str(k).strip(), v)
                    for k, v in zone_cfg_map.items()
                    if str(k).strip()
                }
                z_lower = mm_zone_s.str.lower()
                matched_any = pd.Series(False, index=df.index, dtype=bool)
                for z_key_l, (z_label, z_cfg) in z_lookup.items():
                    z_mask = valid_mask & (z_lower == z_key_l)
                    if not z_mask.any():
                        continue
                    matched_any |= z_mask
                    mm_custom_zones_applied.append(z_label)
                    z_slices, z_diag, z_coal_solved, z_tight_m, _ = _run_mm_for_scope(
                        z_mask, z_cfg=z_cfg
                    )
                    slice_outputs.extend(z_slices)
                    mm_coal_solved_mask |= z_coal_solved
                    coal_sub_mask |= z_coal_solved & coal_mask
                    tight_sub_mask |= z_tight_m
                    mm_zone_diagnostics[z_label] = z_diag
                    if not mm_diagnostics:
                        mm_diagnostics = z_diag
                unmatched_mask = valid_mask & (~matched_any)
                if unmatched_mask.any():
                    u_slices, u_diag, u_coal_solved, u_tight_m, u_base = (
                        _run_mm_for_scope(unmatched_mask, z_cfg=None)
                    )
                    slice_outputs.extend(u_slices)
                    mm_coal_solved_mask |= u_coal_solved
                    coal_sub_mask |= u_coal_solved & coal_mask
                    tight_sub_mask |= u_tight_m
                    mm_diagnostics = u_diag
                    base_minerals = u_base
                else:
                    base_minerals = list(selected_minerals)
            else:
                all_slices, all_diag, all_coal_solved, all_tight_m, all_base = (
                    _run_mm_for_scope(valid_mask, z_cfg=None)
                )
                slice_outputs.extend(all_slices)
                mm_coal_solved_mask |= all_coal_solved
                coal_sub_mask |= all_coal_solved & coal_mask
                tight_sub_mask |= all_tight_m
                mm_diagnostics = all_diag
                base_minerals = all_base

            all_res_cols: List[str] = []
            for _, s_df in slice_outputs:
                for col in s_df.columns:
                    if col not in all_res_cols:
                        all_res_cols.append(col)

            mm_warnings.extend(
                _multi_mineral_determinacy_warnings(
                    mm_diagnostics, base_minerals, rt_series_full is not None
                )
            )

            for col in all_res_cols:
                col_series = pd.Series(np.nan, index=df.index, dtype=float)
                for s_mask, s_df in slice_outputs:
                    if col in s_df.columns:
                        col_vals = s_df[col]
                        if pd.api.types.is_bool_dtype(col_vals):
                            col_vals = col_vals.astype(float)
                        col_series.loc[s_mask] = pd.to_numeric(
                            col_vals, errors="coerce"
                        ).to_numpy(dtype=float)
                    elif col in ALL_LITHOLOGY_VOL_COLS:
                        col_series.loc[s_mask] = 0.0
                out_df[col] = col_series
                # RESID_<LOG> curves are returned for inspection but not persisted.
                if col.startswith("V") or col in (
                    "PHIT_CONSTRUCTED",
                    "SWT_MM",
                    "BVW_MM",
                    "AVG_ERROR",
                    "CHI2_ERROR",
                    "MISFIT_RMS",
                    "OPTIMIZER_SUCCESS",
                    "N_LOGS_USED",
                    "MM_LOW_CONF",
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
            vsh_transform = normalize_vsh_gr_transform(
                getattr(req, "vsh_gr_transform", "linear")
            )
            igr_out_s = pd.Series(np.nan, index=df.index, dtype=float)
            clean_line_out_s = pd.Series(np.nan, index=df.index, dtype=float)
            shale_line_out_s = pd.Series(np.nan, index=df.index, dtype=float)
            if source in ("sp", "min_gr_sp"):
                sp_name = (req.sp_curve or "SP").strip().upper()
                if not sp_name or sp_name not in df:
                    raise ValueError(
                        f"Selected SP curve '{sp_name}' not found in well data"
                    )
                if (
                    req.sp_clean is not None
                    and req.sp_shale is not None
                    and abs(float(req.sp_shale) - float(req.sp_clean)) <= 1e-6
                ):
                    raise ValueError("SP clean and shale endpoints must be distinct")
                sp_s = pd.to_numeric(df[sp_name], errors="coerce")
                depth_arr = (
                    pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
                    if "DEPTH" in df.columns
                    else None
                )
                vsh_sp_arr = shale_volume_sp(
                    sp_s.to_numpy(dtype=float),
                    sp_clean=req.sp_clean,
                    sp_shale=req.sp_shale,
                    detrend_baseline=bool(req.sp_detrend),
                    depth=depth_arr,
                    polarity=req.sp_polarity,
                )
                vclay_s = pd.Series(vsh_sp_arr, index=df.index, dtype=float)
                if source == "min_gr_sp":
                    vsh_gr_s, igr_out_s, clean_line_out_s, shale_line_out_s = (
                        _compute_vsh_gr_bundle(
                            df,
                            gr_clean=req.gr_clean,
                            gr_clay=req.gr_clay,
                            use_enhanced=req.use_enhanced_logs,
                            use_imputed=bool(req.use_imputed_logs),
                            gamma_source="gr",
                            vsh_gr_transform=vsh_transform,
                            vsh_gr_baseline_mode=getattr(
                                req, "vsh_gr_baseline_mode", "constant"
                            ),
                            gr_clean_bottom=getattr(req, "gr_clean_bottom", None),
                            gr_shale_bottom=getattr(req, "gr_shale_bottom", None),
                            vsh_gr_intervals=getattr(req, "vsh_gr_intervals", None),
                            vsh_gr_depth_basis=getattr(req, "vsh_gr_depth_basis", "md"),
                            vsh_gr_rho_shale=getattr(req, "vsh_gr_rho_shale", 2.65),
                        )
                    )
                    both = vsh_gr_s.notna() & vclay_s.notna()
                    combined = vsh_gr_s.copy()
                    combined.loc[both] = np.minimum(
                        vsh_gr_s.loc[both], vclay_s.loc[both]
                    )
                    vclay_s = combined.where(combined.notna(), vclay_s)
                valid_mask = vclay_s.notna()
                if not valid_mask.any():
                    raise ValueError("No valid SP values found in selected interval")
                vclay_s = vclay_s.clip(0.0, 1.0)
                if (
                    getattr(req, "vsh_gr_composite_mode", "none") == "min_gr_dn"
                    and "VSH_DN" in df.columns
                ):
                    vsh_dn_existing = pd.to_numeric(df["VSH_DN"], errors="coerce")
                    vclay_s = _apply_guarded_min_gr_dn(vclay_s, vsh_dn_existing, df)
                vsand_s = (1.0 - vclay_s).clip(0.0, 1.0)
                out_df["VCLAY"] = vclay_s
                out_df["VSAND"] = vsand_s
                out_df["VSH_GR"] = vclay_s
            else:
                if source == "derived_cgr":
                    th_name = req.thorium_curve.strip().upper()
                    k_name = req.potassium_curve.strip().upper()
                    if (
                        not th_name
                        or not k_name
                        or th_name not in df
                        or k_name not in df
                    ):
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
                    if source == "gr":
                        name = (
                            _resolve_log_column(
                                df,
                                "GR",
                                use_hc_corrected=False,
                                use_enhanced=req.use_enhanced_logs,
                                use_imputed=bool(req.use_imputed_logs),
                            )
                            or "GR"
                        )
                    else:
                        name = req.gamma_curve.strip().upper()
                    if not name or name not in df:
                        raise ValueError(
                            f"Selected gamma curve '{name}' not found in well data"
                        )
                    gr = pd.to_numeric(df[name], errors="coerce")
                    if source == "gr":
                        gr = _fill_series_with_imputed(
                            df, gr, "GR", bool(req.use_imputed_logs)
                        )
                else:
                    raise ValueError(
                        "Gamma source must be GR, CGR, derived_cgr, sp, or min_gr_sp"
                    )
                valid_mask = pd.Series(np.isfinite(gr), index=df.index)
                if not valid_mask.any():
                    raise ValueError("No valid gamma values found in selected interval")
                clean = req.gr_clean if source == "gr" else req.gamma_clean
                shale = req.gr_clay if source == "gr" else req.gamma_shale
                clean_bot = (
                    getattr(req, "gr_clean_bottom", None)
                    if source == "gr"
                    else getattr(req, "gamma_clean_bottom", None)
                )
                shale_bot = (
                    getattr(req, "gr_shale_bottom", None)
                    if source == "gr"
                    else getattr(req, "gamma_shale_bottom", None)
                )
                baseline_mode = getattr(req, "vsh_gr_baseline_mode", "constant")
                intervals_req = getattr(req, "vsh_gr_intervals", None) or []
                if (
                    baseline_mode != "intervals"
                    and source != "gr"
                    and (
                        clean is None
                        or shale is None
                        or not np.isfinite(clean)
                        or not np.isfinite(shale)
                        or shale <= clean
                    )
                ):
                    raise ValueError(
                        "Shale gamma endpoint must be greater than clean endpoint"
                    )
                if baseline_mode == "intervals" and intervals_req:
                    for iv in intervals_req:
                        c_t = float(iv.gr_clean_top)
                        s_t = float(iv.gr_shale_top)
                        c_b = float(
                            iv.gr_clean_bottom
                            if iv.gr_clean_bottom is not None
                            else c_t
                        )
                        s_b = float(
                            iv.gr_shale_bottom
                            if iv.gr_shale_bottom is not None
                            else s_t
                        )
                        if s_t <= c_t or s_b <= c_b:
                            raise ValueError(
                                "Shale endpoint must be greater than clean endpoint in every baseline interval"
                            )
                vclay_s, igr_out_s, clean_line_out_s, shale_line_out_s = (
                    _compute_gamma_vsh_from_series(
                        gr,
                        df,
                        clean_top=clean,
                        shale_top=shale,
                        clean_bottom=clean_bot,
                        shale_bottom=shale_bot,
                        baseline_mode=baseline_mode,
                        intervals=intervals_req,
                        depth_basis=getattr(req, "vsh_gr_depth_basis", "md"),
                        transform=vsh_transform,
                        rho_shale=getattr(req, "vsh_gr_rho_shale", 2.65),
                    )
                )
                if (
                    getattr(req, "vsh_gr_composite_mode", "none") == "min_gr_dn"
                    and "VSH_DN" in df.columns
                ):
                    vsh_dn_existing = pd.to_numeric(df["VSH_DN"], errors="coerce")
                    vclay_s = _apply_guarded_min_gr_dn(vclay_s, vsh_dn_existing, df)
                vsand_s = (1.0 - vclay_s).clip(0.0, 1.0)
                out_df["VCLAY"] = vclay_s
                out_df["VSAND"] = vsand_s
                out_df["VSH_GR"] = vclay_s
            if clean_line_out_s.notna().any():
                out_df["GR_CLEAN_LINE"] = clean_line_out_s
            if shale_line_out_s.notna().any():
                out_df["GR_SHALE_LINE"] = shale_line_out_s
            if vsh_transform != "linear" and igr_out_s.notna().any():
                out_df["IGR"] = igr_out_s
            for mcol in ALL_LITHOLOGY_VOL_COLS:
                if mcol not in ("VCLAY", "VSAND"):
                    zero_s = pd.Series(np.nan, index=df.index, dtype=float)
                    zero_s.loc[valid_mask] = 0.0
                    out_df[mcol] = zero_s
            save_cols.extend(ALL_LITHOLOGY_VOL_COLS)
            for extra_vsh_col in ("VSH_GR", "IGR", "GR_CLEAN_LINE", "GR_SHALE_LINE"):
                if extra_vsh_col in out_df.columns and extra_vsh_col not in save_cols:
                    save_cols.append(extra_vsh_col)
        else:
            raise ValueError(f"Unsupported lithology model: {req.model}")

        coal_flag_s = pd.Series(np.nan, index=df.index, dtype=float)
        coal_flag_s.loc[valid_mask] = np.where(coal_mask.loc[valid_mask], 1.0, 0.0)
        out_df["COAL_FLAG"] = coal_flag_s
        if "COAL_FLAG" not in save_cols:
            save_cols.append("COAL_FLAG")

        # Preserve COAL_FLAG_BASE
        coal_base_s = pd.Series(np.nan, index=df.index, dtype=float)
        coal_base_s.loc[valid_mask] = np.where(baseline_coal.loc[valid_mask], 1.0, 0.0)
        out_df["COAL_FLAG_BASE"] = coal_base_s
        if "COAL_FLAG_BASE" not in save_cols:
            save_cols.append("COAL_FLAG_BASE")

        active_coal = valid_mask & coal_mask
        if model == "multi_mineral" and "mm_coal_solved_mask" in locals():
            active_coal = active_coal & (~mm_coal_solved_mask)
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
            if model == "multi_mineral":
                # Coal has no effective pore space: water-saturated convention, no HC.
                coal_fluid = {
                    "SWT_MM": 1.0,
                    "BVW_MM": 0.0,
                    "VWATER_MM": 0.0,
                    "VOIL_MM": 0.0,
                    "VGAS_MM": 0.0,
                }
                for fcol, fval in coal_fluid.items():
                    if fcol in out_df.columns:
                        out_df.loc[active_coal, fcol] = fval
                # The inversion had no coal endmember, so its misfit there is not a
                # measure of the coal volumes now reported.
                for qcol in (
                    "AVG_ERROR",
                    "CHI2_ERROR",
                    "MISFIT_RMS",
                    "OPTIMIZER_SUCCESS",
                    "N_LOGS_USED",
                    "BADHOLE_DEWEIGHTED",
                ):
                    if qcol in out_df.columns:
                        out_df.loc[active_coal, qcol] = np.nan
                for rcol in [
                    c
                    for c in out_df.columns
                    if c.endswith("_RECONSTRUCTED") or c.startswith("RESID_")
                ]:
                    out_df.loc[active_coal, rcol] = np.nan
                if "MM_LOW_CONF" in out_df.columns:
                    out_df.loc[active_coal, "MM_LOW_CONF"] = np.nan
            if "VCOAL" not in save_cols and "VCOAL" in out_df.columns:
                save_cols.append("VCOAL")
        elif "VCOAL" in out_df.columns:
            # When active_coal is not flagged or cleared, ensure VCOAL is zeroed
            if model in (
                "ssc",
                "sand_shale",
                "vsh_nd",
                "vsh_gr",
                "vsh_bulk",
                "carbonate",
            ):
                out_df["VCOAL"] = pd.Series(0.0, index=df.index, dtype=float)
                out_df.loc[~valid_mask, "VCOAL"] = np.nan
                if "VCOAL" not in save_cols:
                    save_cols.append("VCOAL")

        tight_flag_s = pd.Series(np.nan, index=df.index, dtype=float)
        tight_flag_s.loc[valid_mask] = np.where(
            (tight_mask & (~coal_mask)).loc[valid_mask], 1.0, 0.0
        )
        out_df["TIGHT_FLAG"] = tight_flag_s
        if "TIGHT_FLAG" not in save_cols:
            save_cols.append("TIGHT_FLAG")

        tight_base_s = pd.Series(np.nan, index=df.index, dtype=float)
        tight_base_s.loc[valid_mask] = np.where(
            baseline_tight.loc[valid_mask], 1.0, 0.0
        )
        out_df["TIGHT_FLAG_BASE"] = tight_base_s
        if "TIGHT_FLAG_BASE" not in save_cols:
            save_cols.append("TIGHT_FLAG_BASE")

        active_tight = valid_mask & tight_mask & (~coal_mask)
        tight_litho_mode = _normalize_tight_litho_mode(
            getattr(req, "tight_litho_mode", "replace_matrix"),
            default="replace_matrix",
        )
        tight_cement_fracs_applied: List[float] = []
        if active_tight.any() and tight_litho_mode != "keep":
            dtc_tight_col = next(
                (c for c in ("DTC", "DT", "DTCO", "DT4P") if c in df.columns), None
            )
            rhob_for_tight_s = (
                pd.to_numeric(df[rhob_tight_col], errors="coerce")
                if rhob_tight_col is not None and rhob_tight_col in df.columns
                else None
            )
            dtc_for_tight_s = (
                pd.to_numeric(df[dtc_tight_col], errors="coerce")
                if dtc_tight_col is not None
                else None
            )
            host_rho_tight = (
                float(req.dry_sand_point[1])
                if req.dry_sand_point and req.dry_sand_point[1] is not None
                else 2.65
            )
            clay_rho_tight = (
                float(req.dry_clay_point[1])
                if req.dry_clay_point and req.dry_clay_point[1] is not None
                else 2.70
            )
            fluid_rho_tight = (
                float(req.fluid_point[1])
                if req.fluid_point and req.fluid_point[1] is not None
                else 1.0
            )
            for m_key, m_col in _TIGHT_MINERAL_TO_COL.items():
                sub_mask = active_tight & (tight_minerals == m_key)
                if not sub_mask.any():
                    continue
                if m_col not in out_df.columns:
                    col_s = pd.Series(np.nan, index=df.index, dtype=float)
                    col_s.loc[valid_mask] = 0.0
                    out_df[m_col] = col_s
                if m_col not in save_cols:
                    save_cols.append(m_col)
                vcl_sub = (
                    pd.to_numeric(out_df.loc[sub_mask, "VCLAY"], errors="coerce")
                    .fillna(0.0)
                    .clip(0.0, 1.0)
                    if "VCLAY" in out_df.columns
                    else pd.Series(0.0, index=df.index[sub_mask], dtype=float)
                )
                # In N-D clastic models, calcite/dolomite matrix shift inflates apparent N-D VCLAY;
                # anchor with min(VCLAY, VSH_GR) when GR/CGR Vsh is available so real shale is
                # preserved while clean carbonate doggers are not misread as 50% clay.
                if (
                    model in ("ssc", "sand_shale", "vsh_nd")
                    and "VSH_GR" in out_df.columns
                ):
                    vsh_gr_sub = pd.to_numeric(
                        out_df.loc[sub_mask, "VSH_GR"], errors="coerce"
                    ).clip(0.0, 1.0)
                    has_gr_v = vsh_gr_sub.notna()
                    if has_gr_v.any():
                        vcl_sub = vcl_sub.where(
                            ~has_gr_v, np.minimum(vcl_sub, vsh_gr_sub)
                        )
                        out_df.loc[sub_mask, "VCLAY"] = vcl_sub

                use_pore_filling = tight_litho_mode in (
                    "pore_filling_fixed",
                    "pore_filling_sonic_density",
                ) and model in ("ssc", "sand_shale", "vsh_nd", "vsh_gr")

                if use_pore_filling:
                    if "VSAND" not in out_df.columns:
                        sand_s = pd.Series(np.nan, index=df.index, dtype=float)
                        sand_s.loc[valid_mask] = 0.0
                        out_df["VSAND"] = sand_s
                    if "VSAND" not in save_cols:
                        save_cols.append("VSAND")
                    rhob_sub_arr = (
                        rhob_for_tight_s.loc[sub_mask].to_numpy(dtype=float)
                        if rhob_for_tight_s is not None
                        else np.full(int(sub_mask.sum()), host_rho_tight, dtype=float)
                    )
                    dtc_sub_arr = (
                        dtc_for_tight_s.loc[sub_mask].to_numpy(dtype=float)
                        if dtc_for_tight_s is not None
                        else None
                    )
                    f_cem_arr = estimate_pore_filling_cement_fraction(
                        rhob=rhob_sub_arr,
                        dtc=dtc_sub_arr,
                        vclay=vcl_sub.to_numpy(dtype=float),
                        mineral=m_key,
                        mode=tight_litho_mode,
                        fixed_fraction=float(
                            getattr(req, "tight_cement_fraction", 0.35)
                        ),
                        max_fraction=float(
                            getattr(req, "tight_cement_max_fraction", 0.45)
                        ),
                        host_rhob=host_rho_tight,
                        clay_rhob=clay_rho_tight,
                        fluid_rhob=fluid_rho_tight,
                    )
                    f_cem_s = pd.Series(
                        np.where(
                            np.isfinite(f_cem_arr),
                            f_cem_arr,
                            float(getattr(req, "tight_cement_fraction", 0.35)),
                        ),
                        index=df.index[sub_mask],
                        dtype=float,
                    ).clip(0.0, 1.0)
                    tight_cement_fracs_applied.extend(f_cem_s.tolist())
                    for other_col in ALL_LITHOLOGY_VOL_COLS:
                        if other_col in ("VCLAY", "VSAND", m_col, "VSHALE"):
                            continue
                        if other_col in out_df.columns:
                            out_df.loc[sub_mask, other_col] = 0.0
                    non_clay = (1.0 - vcl_sub).clip(0.0, 1.0)
                    out_df.loc[sub_mask, m_col] = (non_clay * f_cem_s).clip(0.0, 1.0)
                    out_df.loc[sub_mask, "VSAND"] = (non_clay * (1.0 - f_cem_s)).clip(
                        0.0, 1.0
                    )
                else:
                    tight_cement_fracs_applied.extend([1.0] * int(sub_mask.sum()))
                    for other_col in ALL_LITHOLOGY_VOL_COLS:
                        if other_col in ("VCLAY", m_col, "VSHALE"):
                            continue
                        if other_col in out_df.columns:
                            out_df.loc[sub_mask, other_col] = 0.0
                    out_df.loc[sub_mask, m_col] = (1.0 - vcl_sub).clip(0.0, 1.0)

        # Refresh post-override tight diagnostics summary
        final_tight_cnt = int(active_tight.sum())
        mean_tight_cem_frac = (
            round(float(np.mean(tight_cement_fracs_applied)), 3)
            if tight_cement_fracs_applied
            else None
        )
        if tight_summary is not None or final_tight_cnt > 0:
            post_min_counts: Dict[str, int] = {}
            if final_tight_cnt > 0:
                t_vals = tight_minerals.loc[active_tight].astype(str)
                for mk, cnt in t_vals.value_counts().items():
                    if mk:
                        post_min_counts[str(mk)] = int(cnt)
            if tight_summary is None:
                tight_summary = {
                    "candidates": 0,
                    "sonic_candidates": 0,
                    "barite_pef_inferred": False,
                    "rejected_badhole": 0,
                    "rejected_gr": 0,
                    "rejected_pef": 0,
                    "rejected_rt": 0,
                    "rejected_dtc": 0,
                    "base_count": int((valid_mask & baseline_tight).sum()),
                    "final_count": final_tight_cnt,
                    "mineral_counts": post_min_counts,
                    "litho_mode": tight_litho_mode,
                    "mean_cement_fraction": mean_tight_cem_frac,
                    "guards_active": {
                        "badhole": False,
                        "gr": False,
                        "gr_shale_nphi": False,
                        "pef": False,
                        "rt": False,
                        "dtc": False,
                        "sonic_candidate": False,
                    },
                }
            else:
                tight_summary = {
                    **tight_summary,
                    "final_count": final_tight_cnt,
                    "mineral_counts": post_min_counts,
                    "litho_mode": tight_litho_mode,
                    "mean_cement_fraction": mean_tight_cem_frac,
                }

        out_df["BADHOLE"] = np.where(badhole_mask, 1.0, 0.0)
        if "BADHOLE" not in save_cols:
            save_cols.append("BADHOLE")

        # Always preserve pristine BADHOLE_BASE
        out_df["BADHOLE_BASE"] = np.where(baseline_badhole, 1.0, 0.0)
        if "BADHOLE_BASE" not in save_cols:
            save_cols.append("BADHOLE_BASE")

        if bh_recon_curves:
            for rcol, rser in bh_recon_curves.items():
                out_df[rcol] = rser
                if rcol not in save_cols:
                    save_cols.append(rcol)

        if bh_mode not in ("none", "reconstruct") and active_badhole.any():
            if bh_mode in ("vsh_gr", "gr"):
                vsh_bh_s = _compute_vsh_from_request(
                    df, req, use_enhanced=req.use_enhanced_logs
                )
                bh_gr = active_badhole & vsh_bh_s.notna()
                if bh_gr.any():
                    vsh_v = vsh_bh_s.loc[bh_gr].to_numpy(dtype=float)
                    min1_pt_bh, clay_pt_bh, rho_fl = (
                        _resolve_active_matrix_endpoints_for_den_corr(
                            req, lith_model=model
                        )
                    )
                    phin_sh = clay_pt_bh[0]
                    rho_ma_clean = min1_pt_bh[1]
                    nphi_bh_col = _resolve_log_column(
                        df,
                        "NPHI",
                        use_hc_corrected=False,
                        use_enhanced=req.use_enhanced_logs,
                        use_imputed=bool(req.use_imputed_logs),
                    )
                    nphi_raw_s = (
                        pd.to_numeric(df[nphi_bh_col], errors="coerce")
                        if nphi_bh_col is not None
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
                        if "GR" in df.columns
                        else np.full(len(vsh_v), 50.0)
                    )
                    # Endpoint-consistent den_correction parameters honouring the
                    # active clastic or carbonate matrix-clay-fluid triangle.
                    try:
                        rho_ma_dc, phin_sh_dc, phid_sh_dc = (
                            den_correction_params_from_endpoints(
                                min1_pt_bh, clay_pt_bh, rho_water=rho_fl
                            )
                        )
                    except ValueError:
                        rho_ma_dc, phin_sh_dc, phid_sh_dc = rho_ma_clean, phin_sh, 0.05
                    rhob_rec = np.clip(
                        np.asarray(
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
                        ),
                        1.65,
                        2.98,
                    )
                    # Persist reconstructed RHOB for track visual QC
                    rhob_qc_col = _resolve_log_column(
                        df,
                        "RHOB",
                        use_hc_corrected=False,
                        use_enhanced=req.use_enhanced_logs,
                        use_imputed=bool(req.use_imputed_logs),
                    )
                    rhob_den_s = (
                        pd.to_numeric(df[rhob_qc_col], errors="coerce").copy()
                        if rhob_qc_col is not None
                        else pd.Series(np.nan, index=df.index, dtype=float)
                    )
                    rhob_den_s.loc[bh_gr] = rhob_rec
                    den_flag_s = pd.Series(0.0, index=df.index, dtype=float)
                    den_flag_s.loc[bh_gr] = 1.0
                    out_df["RHOB_DEN_CORR"] = rhob_den_s
                    out_df["DEN_CORR_FLAG"] = den_flag_s
                    for rcol in ("RHOB_DEN_CORR", "DEN_CORR_FLAG"):
                        if rcol not in save_cols:
                            save_cols.append(rcol)

                    # Consistent density porosity directly from den_correction's matrix-fluid frame
                    phit_bh = np.clip(
                        np.asarray(
                            density_porosity(rhob_rec, rho_ma_dc, rho_fl), dtype=float
                        ),
                        0.0,
                        0.45,
                    )
                    out_df.loc[bh_gr, "VCLAY"] = vsh_v
                    if model == "carbonate":
                        if req.carbonate_model == "single":
                            calc_share = (
                                1.0 if req.carbonate_type == "limestone" else 0.0
                            )
                        else:
                            good_carb = (
                                (~active_badhole)
                                & out_df["VCALC"].notna()
                                & out_df["VDOLO"].notna()
                            )
                            if good_carb.any():
                                c_sum = float(out_df.loc[good_carb, "VCALC"].sum())
                                d_sum = float(out_df.loc[good_carb, "VDOLO"].sum())
                                calc_share = (
                                    c_sum / (c_sum + d_sum)
                                    if (c_sum + d_sum) > 1e-6
                                    else 0.5
                                )
                            else:
                                calc_share = (
                                    1.0 if req.carbonate_type == "limestone" else 0.0
                                )
                        out_df.loc[bh_gr, "VCALC"] = (1.0 - vsh_v) * calc_share
                        out_df.loc[bh_gr, "VDOLO"] = (1.0 - vsh_v) * (1.0 - calc_share)
                        for mcol in ALL_LITHOLOGY_VOL_COLS:
                            if (
                                mcol not in ("VCLAY", "VCALC", "VDOLO")
                                and mcol in out_df.columns
                            ):
                                out_df.loc[bh_gr, mcol] = 0.0
                    else:
                        out_df.loc[bh_gr, "VSAND"] = 1.0 - vsh_v
                        for mcol in ALL_LITHOLOGY_VOL_COLS:
                            if (
                                mcol not in ("VCLAY", "VSAND")
                                and mcol in out_df.columns
                            ):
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
                if "PHIT_CONSTRUCTED" in out_df.columns:
                    out_df.loc[active_badhole, "PHIT_CONSTRUCTED"] = 0.0
                for extra_c in ("PROJ_NPHI", "PROJ_RHOB"):
                    if extra_c in out_df.columns:
                        out_df.loc[active_badhole, extra_c] = np.nan

        # Interpolated / nulled badhole volumes no longer come from the inversion, so its
        # misfit, convergence and reconstructed-log fields are meaningless there.
        mm_qc_cols = (
            "AVG_ERROR",
            "CHI2_ERROR",
            "MISFIT_RMS",
            "OPTIMIZER_SUCCESS",
            "N_LOGS_USED",
            "BADHOLE_DEWEIGHTED",
        )
        if (
            model == "multi_mineral"
            and bh_mode in ("interpolate", "ignore", "null", "nan")
            and active_badhole.any()
        ):
            # Fluid QC curves are not interpolated: the stage-2 partition in washouts was
            # driven by corrupted porosity, so it is nulled (and the row flagged) instead.
            for qcol in mm_qc_cols + MULTI_MINERAL_FLUID_QC_COLS:
                if qcol in out_df.columns:
                    out_df.loc[active_badhole, qcol] = np.nan
            for rcol in [
                c
                for c in out_df.columns
                if c.endswith("_RECONSTRUCTED") or c.startswith("RESID_")
            ]:
                out_df.loc[active_badhole, rcol] = np.nan
            if "MM_LOW_CONF" in out_df.columns:
                out_df.loc[active_badhole, "MM_LOW_CONF"] = 1.0

        if model == "ssc":
            out_df["VSHALE"] = out_df["VCLAY"] + out_df["VSILT"]
        else:
            out_df["VSHALE"] = out_df["VCLAY"]
        if "VSHALE" not in save_cols:
            save_cols.append("VSHALE")

        saved_rows = 0
        if save_cols:
            valid_save_mask = out_df[save_cols].notna().any(axis=1) | active_badhole
            if model in ("vsh_gr", "sand_shale", "vsh_nd", "carbonate"):
                valid_save_mask = pd.Series(True, index=df.index)
            save_df = out_df.loc[valid_save_mask, ["DEPTH"] + save_cols]
            should_clear_nulls = model in (
                "vsh_gr",
                "sand_shale",
                "vsh_nd",
                "carbonate",
            ) or bh_mode in (
                "ignore",
                "null",
                "nan",
            )
            # Multi-mineral QC diagnostics are per-run values: always overwrite nulls so a
            # previous run's misfit does not survive in rows nulled by badhole treatment.
            qc_save_cols = (
                [
                    c
                    for c in (
                        "AVG_ERROR",
                        "CHI2_ERROR",
                        "MISFIT_RMS",
                        "OPTIMIZER_SUCCESS",
                        "N_LOGS_USED",
                        "MM_LOW_CONF",
                        *MULTI_MINERAL_FLUID_QC_COLS,
                    )
                    if c in save_cols
                ]
                if model == "multi_mineral" and not should_clear_nulls
                else []
            )
            if qc_save_cols:
                save_df = save_df.drop(columns=qc_save_cols)
            if req.save:
                saved_rows = _save_curves_to_well(
                    project_id,
                    well_name,
                    save_df,
                    clear_nulls=should_clear_nulls,
                )
                if qc_save_cols:
                    _save_curves_to_well(
                        project_id,
                        well_name,
                        out_df.loc[valid_save_mask, ["DEPTH"] + qc_save_cols],
                        clear_nulls=True,
                    )
            else:
                _update_in_memory_well_cache(project_id, well_name, save_df)
                if qc_save_cols:
                    _update_in_memory_well_cache(
                        project_id,
                        well_name,
                        out_df.loc[valid_save_mask, ["DEPTH"] + qc_save_cols],
                    )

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
                if model in ("vsh_gr", "ssc", "sand_shale", "vsh_nd", "carbonate")
                else None,
                "carbonate": {
                    "carbonate_model": req.carbonate_model,
                    "carbonate_type": req.carbonate_type,
                    "carbonate_method": req.carbonate_method,
                    "carbonate_vclay_source": req.carbonate_vclay_source,
                    "carbonate_linearize_pef": req.carbonate_linearize_pef,
                    "dry_calc_point": list(req.dry_calc_point),
                    "dry_dolo_point": list(req.dry_dolo_point),
                    "pef_calc": req.pef_calc,
                    "pef_dolo": req.pef_dolo,
                    "pef_clay": req.pef_clay,
                    "pef_fluid": req.pef_fluid,
                }
                if model == "carbonate"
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
                "badhole_nphi_scope": req.badhole_nphi_scope,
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
            low_conf_s = (
                pd.to_numeric(out_df["MM_LOW_CONF"], errors="coerce")
                if "MM_LOW_CONF" in out_df
                else None
            )
            dew_s = (
                pd.to_numeric(out_df["BADHOLE_DEWEIGHTED"], errors="coerce")
                if "BADHOLE_DEWEIGHTED" in out_df
                else None
            )
            n_solved = int(low_conf_s.notna().sum()) if low_conf_s is not None else 0
            n_low = int((low_conf_s >= 0.5).sum()) if low_conf_s is not None else 0
            mm_summary.update(
                {
                    "input_provenance": mm_input_provenance,
                    "warnings": mm_warnings,
                    "linear_logs": mm_diagnostics.get("linear_logs"),
                    "n_equations": mm_diagnostics.get("n_equations"),
                    "n_unknowns": mm_diagnostics.get("n_unknowns"),
                    "under_determined": mm_diagnostics.get("under_determined"),
                    "bad_hole_channel_weights": mm_diagnostics.get(
                        "bad_hole_channel_weights"
                    ),
                    "badhole_deweighted_rows": int((dew_s >= 0.5).sum())
                    if dew_s is not None
                    else 0,
                    "low_conf_rows": n_low,
                    "low_conf_pct": round(100.0 * n_low / n_solved, 1)
                    if n_solved
                    else None,
                }
            )
            rms_valid = (
                pd.to_numeric(out_df["MISFIT_RMS"], errors="coerce").dropna()
                if "MISFIT_RMS" in out_df
                else pd.Series(dtype=float)
            )
            mm_summary.update(
                {
                    "misfit_rms_mean": round(float(rms_valid.mean()), 3)
                    if not rms_valid.empty
                    else None,
                    "misfit_rms_p50": round(float(rms_valid.median()), 3)
                    if not rms_valid.empty
                    else None,
                    "chi2_dof": (
                        int(mm_diagnostics["n_equations"])
                        - int(mm_diagnostics["n_unknowns"])
                        if mm_diagnostics.get("n_equations") is not None
                        and mm_diagnostics.get("n_unknowns") is not None
                        else None
                    ),
                    "chi2_rows": int(chi2_valid.size),
                    "sonic_model": mm_diagnostics.get("sonic_model") or req.sonic_model,
                    "coal_flag_rows": int((valid_mask & coal_mask).sum()),
                    "tight_flag_rows": int(
                        (valid_mask & tight_mask & (~coal_mask)).sum()
                    ),
                    "coal_submodel_rows": int(coal_sub_mask.sum())
                    if "coal_sub_mask" in locals()
                    else 0,
                    "tight_submodel_rows": int(tight_sub_mask.sum())
                    if "tight_sub_mask" in locals()
                    else 0,
                    "misfit_excluded_coal_rows": int((valid_mask & coal_mask).sum()),
                    "misfit_excluded_badhole_rows": int(active_badhole.sum())
                    if bh_mode in ("interpolate", "ignore", "null", "nan")
                    else 0,
                    "per_log_misfit": _multi_mineral_per_log_misfit(
                        out_df, mm_diagnostics.get("tool_sigma") or {}
                    ),
                }
            )
            # Per-zone Inversion Quality QC breakdown
            if "mm_zone_s" in locals() and (mm_zone_s != "").any():
                mm_by_zone: Dict[str, Dict[str, Any]] = {}
                custom_z_set = {
                    z.lower()
                    for z in (
                        mm_custom_zones_applied
                        if "mm_custom_zones_applied" in locals()
                        else []
                    )
                }
                for z_name in dict.fromkeys(
                    z for z in mm_zone_s.loc[valid_mask].tolist() if z
                ):
                    z_mask_qc = valid_mask & (mm_zone_s == z_name)
                    if not z_mask_qc.any():
                        continue
                    z_df = out_df.loc[z_mask_qc]
                    z_chi2 = pd.to_numeric(
                        z_df.get("CHI2_ERROR"), errors="coerce"
                    ).dropna()
                    z_rms = pd.to_numeric(
                        z_df.get("MISFIT_RMS"), errors="coerce"
                    ).dropna()
                    z_opt = pd.to_numeric(
                        z_df.get("OPTIMIZER_SUCCESS"), errors="coerce"
                    ).dropna()
                    z_diag = (
                        mm_zone_diagnostics.get(z_name)
                        if "mm_zone_diagnostics" in locals()
                        else None
                    ) or mm_diagnostics
                    z_sigma = (
                        z_diag.get("tool_sigma")
                        or mm_diagnostics.get("tool_sigma")
                        or {}
                    )
                    z_n_eq = z_diag.get("n_equations")
                    z_n_unk = z_diag.get("n_unknowns")
                    mm_by_zone[z_name] = {
                        "n_rows": int(z_mask_qc.sum()),
                        "custom_override": z_name.lower() in custom_z_set,
                        "chi2_p50": round(float(z_chi2.median()), 3)
                        if not z_chi2.empty
                        else None,
                        "chi2_mean": round(float(z_chi2.mean()), 3)
                        if not z_chi2.empty
                        else None,
                        "chi2_dof": (
                            int(z_n_eq) - int(z_n_unk)
                            if z_n_eq is not None and z_n_unk is not None
                            else None
                        ),
                        "n_equations": int(z_n_eq) if z_n_eq is not None else None,
                        "n_unknowns": int(z_n_unk) if z_n_unk is not None else None,
                        "misfit_rms_p50": round(float(z_rms.median()), 3)
                        if not z_rms.empty
                        else None,
                        "success_rate": round(float(z_opt.mean()) * 100.0, 1)
                        if not z_opt.empty
                        else None,
                        "coal_flag_rows": int((z_mask_qc & coal_mask).sum()),
                        "tight_flag_rows": int(
                            (z_mask_qc & tight_mask & (~coal_mask)).sum()
                        ),
                        "per_log_misfit": _multi_mineral_per_log_misfit(z_df, z_sigma),
                    }
                mm_summary["by_zone"] = mm_by_zone
            if "rt_col" in locals() and rt_col and "SWT_MM" in out_df:
                # Porous, non-coal rows only so coal's SWT_MM = 1 convention doesn't bias it
                phi_c = pd.to_numeric(out_df.get("PHIT_CONSTRUCTED"), errors="coerce")
                porous = (phi_c > 0.01) & ~coal_mask
                sw_s = pd.to_numeric(
                    out_df["SWT_MM"].where(porous), errors="coerce"
                ).dropna()
                voil_s = (
                    pd.to_numeric(
                        out_df["VOIL_MM"].where(porous), errors="coerce"
                    ).dropna()
                    if "VOIL_MM" in out_df
                    else pd.Series(dtype=float)
                )
                vgas_s = (
                    pd.to_numeric(
                        out_df["VGAS_MM"].where(porous), errors="coerce"
                    ).dropna()
                    if "VGAS_MM" in out_df
                    else pd.Series(dtype=float)
                )
                mm_summary["rt_curve"] = rt_col
                mm_summary["sw_curve"] = "SWT_MM"
                mm_summary["sw_mean"] = (
                    round(float(sw_s.mean()), 3) if not sw_s.empty else None
                )
                mm_summary["voil_mean"] = (
                    round(float(voil_s.mean()), 4) if not voil_s.empty else None
                )
                mm_summary["vgas_mean"] = (
                    round(float(vgas_s.mean()), 4) if not vgas_s.empty else None
                )
        litho_anchors = ["sw-step-3-litho-poro", "method-lithology-models"]
        if model == "multi_mineral":
            litho_anchors.insert(1, "method-multi-mineral-solver")
        elif model in ("carb", "carbonate", "ss_carb", "dolo_lime"):
            litho_anchors.insert(1, "method-carbonate-and-vugs")
        if bool(req.enable_tight_flagging) or active_tight.any():
            litho_anchors.append("method-coal-flagging")
        litho_inputs: Dict[str, tuple[str, Any]] = {}
        for role, col in (
            (
                "gamma_ray",
                _resolve_log_column(
                    df,
                    "GR",
                    use_enhanced=req.use_enhanced_logs,
                    use_imputed=bool(req.use_imputed_logs),
                ),
            ),
            (
                "density",
                _resolve_log_column(
                    df,
                    "RHOB",
                    use_hc_corrected=req.use_hc_corrected,
                    use_enhanced=req.use_enhanced_logs,
                    use_imputed=bool(req.use_imputed_logs),
                ),
            ),
            (
                "neutron",
                _resolve_log_column(
                    df,
                    "NPHI",
                    use_hc_corrected=req.use_hc_corrected,
                    use_enhanced=req.use_enhanced_logs,
                    use_imputed=bool(req.use_imputed_logs),
                ),
            ),
        ):
            if col and col in df.columns:
                litho_inputs[role] = (col, df[col])
        if (
            bool(getattr(req, "tight_sonic_candidate", False))
            or tight_litho_mode == "pore_filling_sonic_density"
            or model == "multi_mineral"
        ):
            dtc_prov_col = next(
                (
                    c
                    for c in ("DTC_CORR", "DTC", "DT", "DTCO", "DT4P")
                    if c in df.columns
                ),
                None,
            )
            if dtc_prov_col is not None:
                litho_inputs["sonic"] = (dtc_prov_col, df[dtc_prov_col])
        litho_warnings: List[str] = []
        if mm_summary and isinstance(mm_summary.get("warnings"), list):
            litho_warnings.extend(str(w) for w in mm_summary["warnings"][:5])
        if tight_summary and tight_summary.get("barite_pef_inferred"):
            litho_warnings.append(
                "Moderate barite mudcake inferred on PEF (clean-sand median > 3.5 b/e); "
                "PEF skipped for tight-streak flagging and mineral ID."
            )
        if active_badhole.any() and bh_mode == "none":
            litho_warnings.append(
                f"{int(active_badhole.sum())} bad-hole samples present with badhole_treatment='none'."
            )
        vol_cols_present = [
            c
            for c in ("VCLAY", "VSAND", "VSILT", "VCALC", "VDOLO", "VCOAL", "VSHALE")
            if c in out_df.columns and c != "VSHALE"
        ]
        litho_closure: List[Dict[str, Any]] = []
        if vol_cols_present:
            vsum = (
                out_df[vol_cols_present]
                .apply(pd.to_numeric, errors="coerce")
                .sum(axis=1, min_count=1)
            )
            fin_v = vsum[np.isfinite(vsum)]
            if len(fin_v) > 0:
                max_dev = float(np.nanmax(np.abs(fin_v - 1.0)))
                litho_closure.append(
                    {
                        "label": "Matrix mineral volume closure (ΣV_min = 1)",
                        "status": "pass" if max_dev <= 0.02 else "warn",
                        "detail": f"max |ΣV - 1| = {max_dev:.4f} v/v (n={len(fin_v)})",
                    }
                )
        vsh_primary = (
            out_df["VCLAY"] if "VCLAY" in out_df.columns else out_df.get("VSHALE")
        )
        litho_qc = (
            compute_qc_counts(vsh_primary, clip_min=0.0, clip_max=1.0)
            if vsh_primary is not None
            else {}
        )
        litho_provenance = record_workspace_calc_provenance(
            project_id=project_id,
            well_name=well_name,
            module="lithology",
            method=str(model),
            persist=bool(req.save),
            ssot_anchor=litho_anchors[0],
            ssot_anchors=litho_anchors,
            params_used={
                **extract_provenance_params_from_request(req),
                "model": {"value": model, "origin": "user"},
                "badhole_treatment": {"value": bh_mode, "origin": "user"},
                "use_hc_corrected": {
                    "value": bool(req.use_hc_corrected),
                    "origin": "user",
                },
                "use_enhanced_logs": {
                    "value": bool(req.use_enhanced_logs),
                    "origin": "user",
                },
                "badhole_rows": {
                    "value": int(active_badhole.sum()),
                    "origin": "calibrated",
                },
                "coal_rows": {"value": int(coal_mask.sum()), "origin": "calibrated"},
                **(
                    {
                        "tight_rows": {
                            "value": int(active_tight.sum()),
                            "origin": "calibrated",
                        },
                        "tight_sonic_candidates": {
                            "value": int(
                                (tight_summary or {}).get("sonic_candidates", 0)
                            ),
                            "origin": "calibrated",
                        },
                        "tight_rescued_badhole": {
                            "value": int(
                                (tight_summary or {}).get("rescued_badhole_tight", 0)
                            ),
                            "origin": "calibrated",
                        },
                        **(
                            {
                                "tight_mean_cement_fraction": {
                                    "value": mean_tight_cem_frac,
                                    "origin": "calibrated",
                                }
                            }
                            if mean_tight_cem_frac is not None
                            else {}
                        ),
                    }
                    if (bool(req.enable_tight_flagging) or active_tight.any())
                    else {}
                ),
                **(
                    {
                        "mm_misfit_rms_p50": {
                            "value": mm_summary.get("misfit_rms_p50"),
                            "origin": "calibrated",
                        },
                        "mm_success_rate_pct": {
                            "value": mm_summary.get("success_rate"),
                            "origin": "calibrated",
                        },
                    }
                    if mm_summary
                    else {}
                ),
            },
            input_series=litho_inputs,
            output_series={c: out_df[c] for c in save_cols[:8] if c in out_df.columns},
            output_curve_names=list(save_cols),
            units={
                "mm_success_rate_pct": "%",
                "gr_clean": "gAPI",
                "gr_clay": "gAPI",
                "silt_line_angle": "deg",
                "tight_rhob_min": "g/cm3",
                "tight_rhob_sonic_min": "g/cm3",
                "tight_rhomaa_min": "g/cm3",
                "tight_nphi_max": "v/v",
                "tight_gr_max": "gAPI",
                "tight_gr_shale_nphi_min": "v/v",
                "tight_pef_min": "b/e",
                "tight_rt_min": "ohm.m",
                "tight_dtc_max": "us/ft",
                "tight_cement_fraction": "v/v",
                "tight_cement_max_fraction": "v/v",
                "tight_mean_cement_fraction": "v/v",
            },
            qc=litho_qc,
            warnings=litho_warnings,
            scope=build_scope_metadata(
                min_depth=req.min_depth,
                max_depth=req.max_depth,
                zones=req.zones,
                n_rows=len(df),
            ),
            closure_checks=litho_closure,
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
            "carbonate_summary": carbonate_summary,
            "badhole_rhob_summary": badhole_rhob_summary,
            "badhole_nphi_summary": badhole_nphi_summary,
            "badhole_nd_summary": badhole_nd_summary,
            "coal_summary": coal_summary,
            "tight_summary": tight_summary,
            "provenance": litho_provenance,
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

        # Overlay unsaved client-side PHIT, VCLAY, and special-lithology/badhole flags by depth
        # so Thomas-Stieber always honors the analyst's live Coal/Tight/Badhole flags even before Save.
        if req.client_depths:
            df_d_key = (
                pd.to_numeric(df["DEPTH"], errors="coerce").fillna(-999999.0).round(4)
            )
            c_depths_s = pd.to_numeric(pd.Series(req.client_depths), errors="coerce")
            for arr_vals, col_name in (
                (req.phit, "PHIT"),
                (req.vclay, "VCLAY"),
                (req.vshale, "VSHALE"),
                (req.vsh_gr, "VSH_GR"),
                (req.coal_flag, "COAL_FLAG"),
                (req.tight_flag, "TIGHT_FLAG"),
                (req.badhole_flag, "BADHOLE"),
            ):
                if arr_vals is not None and len(arr_vals) == len(req.client_depths):
                    val_s = pd.to_numeric(pd.Series(arr_vals), errors="coerce")
                    valid_c = c_depths_s.notna()
                    if valid_c.any():
                        lookup = dict(
                            zip(
                                c_depths_s.loc[valid_c].round(4).to_numpy(dtype=float),
                                val_s.loc[valid_c].to_numpy(dtype=float),
                                strict=False,
                            )
                        )
                        mapped = df_d_key.map(lookup)
                        if col_name in df.columns:
                            existing = pd.to_numeric(df[col_name], errors="coerce")
                            df[col_name] = mapped.where(mapped.notna(), existing)
                        else:
                            df[col_name] = mapped
            if req.client_zones is not None and len(req.client_zones) == len(
                req.client_depths
            ):
                valid_c = c_depths_s.notna()
                if valid_c.any():
                    z_lookup = {
                        float(d): (
                            str(z).strip()
                            if z is not None
                            and str(z).strip() not in ("", "nan", "None")
                            else ""
                        )
                        for d, z in zip(
                            c_depths_s.loc[valid_c].round(4).to_numpy(dtype=float),
                            [req.client_zones[i] for i in np.where(valid_c)[0]],
                            strict=False,
                        )
                    }
                    mapped_z = df_d_key.map(z_lookup)
                    if "ZONES" in df.columns:
                        existing_z = df["ZONES"].fillna("").astype(str).str.strip()
                        df["ZONES"] = mapped_z.where(
                            mapped_z.notna() & (mapped_z != ""), existing_z
                        )
                    else:
                        df["ZONES"] = mapped_z.fillna("")

        scoped_to_selection = False
        if req.depths:
            depth_s = pd.to_numeric(df["DEPTH"], errors="coerce")
            req_d_arr = np.round(
                pd.to_numeric(pd.Series(req.depths), errors="coerce")
                .dropna()
                .to_numpy(dtype=float),
                4,
            )
            if len(req_d_arr) > 0:
                df_d_round = np.round(
                    depth_s.fillna(-999999.0).to_numpy(dtype=float), 4
                )
                sel_mask = pd.Series(np.isin(df_d_round, req_d_arr), index=df.index)
                if not sel_mask.any():
                    raise ValueError(
                        "The selected depth rows do not intersect the active depth/zone filter"
                    )
                df = df.loc[sel_mask].copy()
                scoped_to_selection = True
        dry_sand_poro = max(0.05, min(float(req.dry_sand_poro), 0.50))
        dry_shale_poro = max(0.01, min(float(req.dry_shale_poro), 0.45))

        tb = ThinBeds(
            dry_sand_poro=dry_sand_poro,
            dry_shale_poro=dry_shale_poro,
            dry_sand_point=req.dry_sand_point,
            dry_clay_point=req.dry_clay_point,
            fluid_point=req.fluid_point,
        )

        # Coal is never a sand-shale rock: ALWAYS nullify Thomas-Stieber outputs on coal seams.
        coal_flag_mask = pd.Series(False, index=df.index, dtype=bool)
        for flag_col in ("COAL_FLAG", "VCOAL"):
            if flag_col in df.columns:
                coal_flag_mask = coal_flag_mask | (
                    pd.to_numeric(df[flag_col], errors="coerce").fillna(0.0) >= 0.5
                )
        tight_flag_mask = pd.Series(False, index=df.index, dtype=bool)
        if "TIGHT_FLAG" in df.columns:
            tight_flag_mask = (
                pd.to_numeric(df["TIGHT_FLAG"], errors="coerce").fillna(0.0) >= 0.5
            )
        badhole_flag_mask = pd.Series(False, index=df.index, dtype=bool)
        for flag_col in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG"):
            if flag_col in df.columns:
                badhole_flag_mask = badhole_flag_mask | (
                    pd.to_numeric(df[flag_col], errors="coerce").fillna(0.0) >= 0.5
                )
        excluded_flag_mask = (
            coal_flag_mask | tight_flag_mask | badhole_flag_mask
            if req.exclude_coal_badhole
            else coal_flag_mask
        )

        phit_s = (
            pd.to_numeric(df["PHIT"], errors="coerce")
            if "PHIT" in df.columns
            else pd.Series(np.nan, index=df.index, dtype=float)
        )

        def _col_series(col: str) -> Optional[pd.Series]:
            if col not in df.columns:
                return None
            s = pd.to_numeric(df[col], errors="coerce")
            return s if s.notna().any() else None

        vsh_source_req = str(getattr(req, "vsh_source", "auto") or "auto").lower()
        vsh_source_used = "NPHI_RHOB"
        vclay_shale_endpoint_used: Optional[float] = None
        vclay_bulk_s = pd.Series(np.nan, index=df.index, dtype=float)

        allow_existing = bool(req.use_existing_phit_vsh and not req.use_enhanced_logs)

        if vsh_source_req == "vsh_gr":
            s_gr = _col_series("VSH_GR")
            if s_gr is None:
                raise ValueError(
                    "VSH_GR curve is required when vsh_source='vsh_gr'. "
                    "Compute GR Vshale first or select another Vshale source."
                )
            vclay_bulk_s = s_gr.clip(0.0, 1.0)
            vsh_source_used = "VSH_GR"
        elif vsh_source_req == "vshale":
            s_vsh = _col_series("VSHALE")
            if s_vsh is None:
                s_vcl = _col_series("VCLAY")
                s_vsl = _col_series("VSILT")
                if s_vcl is not None and s_vsl is not None:
                    s_vsh = (s_vcl + s_vsl).clip(0.0, 1.0)
            if s_vsh is None:
                raise ValueError(
                    "VSHALE (or VCLAY + VSILT) curve is required when vsh_source='vshale'. "
                    "Compute Lithology first or select another Vshale source."
                )
            vclay_bulk_s = s_vsh.clip(0.0, 1.0)
            vsh_source_used = "VSHALE"
        elif vsh_source_req == "vclay":
            s_vcl = _col_series("VCLAY")
            if s_vcl is None:
                raise ValueError(
                    "VCLAY curve is required when vsh_source='vclay'. "
                    "Compute Lithology first or select another Vshale source."
                )
            vclay_bulk_s = s_vcl.clip(0.0, 1.0)
            vsh_source_used = "VCLAY"
        elif vsh_source_req == "vclay_norm":
            s_vcl = _col_series("VCLAY")
            if s_vcl is None:
                raise ValueError(
                    "VCLAY curve is required when vsh_source='vclay_norm'. "
                    "Compute Lithology first or select another Vshale source."
                )
            if req.vclay_shale_endpoint is not None:
                vclay_sh_ep = float(req.vclay_shale_endpoint)
            else:
                clean_vcl = s_vcl.loc[s_vcl.notna() & ~excluded_flag_mask].to_numpy(
                    dtype=float
                )
                if clean_vcl.size == 0:
                    clean_vcl = s_vcl.dropna().to_numpy(dtype=float)
                p95_vcl = (
                    float(np.nanpercentile(clean_vcl, 95))
                    if clean_vcl.size > 0
                    else 1.0
                )
                vclay_sh_ep = float(np.clip(p95_vcl, 0.20, 1.0))
            vclay_shale_endpoint_used = round(vclay_sh_ep, 4)
            vclay_bulk_s = (s_vcl / vclay_sh_ep).clip(0.0, 1.0)
            vsh_source_used = "VCLAY_NORM"
        else:
            # 'auto': prefer independent wet-shale VSH_GR -> whole shale VSHALE -> VCLAY
            if allow_existing:
                for cand_col in ("VSH_GR", "VSHALE", "VCLAY"):
                    s_cand = _col_series(cand_col)
                    if s_cand is not None and (phit_s.notna() & s_cand.notna()).any():
                        vclay_bulk_s = s_cand.clip(0.0, 1.0)
                        vsh_source_used = cand_col
                        break

        need_nd_fallback = (
            not allow_existing or not (phit_s.notna() & vclay_bulk_s.notna()).any()
        )
        if need_nd_fallback:
            nphi, rhob = _select_nphi_rhob(
                df,
                use_hc_corrected=req.use_hc_corrected,
                use_enhanced=req.use_enhanced_logs,
                use_imputed=bool(getattr(req, "use_imputed_logs", False)),
            )
            valid_nd = nphi.notna() & rhob.notna()
            if not valid_nd.any():
                raise ValueError(
                    "No valid PHIT/Vshale or NPHI/RHOB pairs found in the selected interval"
                )
            _, vsh_tb, phit_tb, _, _, _, _, _, _, _ = tb.estimate_litho_poro(
                nphi[valid_nd].to_numpy(dtype=float),
                rhob[valid_nd].to_numpy(dtype=float),
            )
            if not phit_s.notna().any() or not allow_existing:
                phit_s.loc[valid_nd] = np.clip(
                    np.asarray(phit_tb, dtype=float), 0.0, 0.5
                )
            if vsh_source_req == "auto" and (
                not vclay_bulk_s.notna().any() or not allow_existing
            ):
                vsh_norm_nd = np.clip(np.asarray(vsh_tb, dtype=float), 0.0, 1.0)
                vclay_bulk_s.loc[valid_nd] = vsh_norm_nd
                vsh_source_used = "NPHI_RHOB"

        valid_mask = phit_s.notna() & vclay_bulk_s.notna()
        if not valid_mask.any():
            raise ValueError(
                "No valid porosity and shale volume rows available for Thomas-Stieber estimation"
            )

        excluded_coal_count = int((valid_mask & coal_flag_mask).sum())
        excluded_tight_count = (
            int((valid_mask & ~coal_flag_mask & tight_flag_mask).sum())
            if req.exclude_coal_badhole
            else 0
        )
        excluded_badhole_count = (
            int(
                (
                    valid_mask & ~coal_flag_mask & ~tight_flag_mask & badhole_flag_mask
                ).sum()
            )
            if req.exclude_coal_badhole
            else 0
        )
        excluded_flag_count = int((valid_mask & excluded_flag_mask).sum())
        if excluded_flag_count > 0:
            non_flagged_valid = valid_mask & ~excluded_flag_mask
            if not non_flagged_valid.any():
                raise ValueError(
                    "All rows in the selected interval are flagged as coal, tight, or badhole"
                )
            valid_mask = non_flagged_valid

        # Resolve measured deep resistivity + optional triaxial RV/RH curves once
        rt_meas_full = pd.Series(np.nan, index=df.index, dtype=float)
        for rt_alias in ("RT", "RD", "RDEP", "RDEEP", "LLD", "RILD"):
            if rt_alias in df.columns:
                rt_meas_full = pd.to_numeric(df[rt_alias], errors="coerce")
                break

        rv_col_resolved: Optional[str] = None
        rh_col_resolved: Optional[str] = None
        rv_meas_full = pd.Series(np.nan, index=df.index, dtype=float)
        rh_meas_full = pd.Series(np.nan, index=df.index, dtype=float)
        if req.use_triaxial_rt:
            rv_candidates = ([req.rv_curve] if req.rv_curve else []) + [
                "RV",
                "RV_1D",
                "RV_2D",
                "RV_INV",
                "RT_V",
                "RTV",
                "RV90",
                "RV60",
                "RV30",
            ]
            rh_candidates = ([req.rh_curve] if req.rh_curve else []) + [
                "RH",
                "RH_1D",
                "RH_2D",
                "RH_INV",
                "RT_H",
                "RTH",
                "RH90",
                "RH60",
                "RH30",
            ]
            for cand in rv_candidates:
                if cand in df.columns:
                    s_cand = pd.to_numeric(df[cand], errors="coerce")
                    if (s_cand.notna() & (s_cand > 0.05)).any():
                        rv_col_resolved = cand
                        rv_meas_full = s_cand
                        break
            for cand in rh_candidates:
                if cand in df.columns:
                    s_cand = pd.to_numeric(df[cand], errors="coerce")
                    if (s_cand.notna() & (s_cand > 0.05)).any():
                        rh_col_resolved = cand
                        rh_meas_full = s_cand
                        break
        has_triaxial_pair = bool(rv_col_resolved and rh_col_resolved)
        triaxial_applied_mask = pd.Series(False, index=df.index, dtype=bool)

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
            "TS_OOB_FLAG",
            "TS_SINGULARITY_FLAG",
        ]
        out_df = pd.DataFrame({"DEPTH": df["DEPTH"]})
        for col_name in save_cols:
            out_df[col_name] = pd.Series(np.nan, index=df.index, dtype=float)

        oob_below_full = pd.Series(0.0, index=df.index, dtype=float)
        oob_above_full = pd.Series(0.0, index=df.index, dtype=float)
        evaluated_mask = pd.Series(False, index=df.index, dtype=bool)

        def _pct(cnt: int, denom: int) -> float:
            return round(100.0 * cnt / max(denom, 1), 1)

        def _eval_ts_segment(
            seg_mask: pd.Series,
            p_sand: float,
            p_shale: float,
            p_rsand: float,
            p_rv_sh: float,
            p_rh_sh: float,
            p_theta: float,
        ) -> Dict[str, Any]:
            seg_sand_poro = max(0.05, min(float(p_sand), 0.50))
            seg_shale_poro = max(0.01, min(float(p_shale), seg_sand_poro - 0.02, 0.45))
            seg_tb = ThinBeds(
                dry_sand_poro=seg_sand_poro,
                dry_shale_poro=seg_shale_poro,
                dry_sand_point=req.dry_sand_point,
                dry_clay_point=req.dry_clay_point,
                fluid_point=req.fluid_point,
            )
            phit_v = np.clip(phit_s.loc[seg_mask].to_numpy(dtype=float), 0.0, 0.55)
            vclay_bulk_v = np.clip(
                vclay_bulk_s.loc[seg_mask].to_numpy(dtype=float), 0.0, 1.0
            )
            vsh_ts_v = vclay_bulk_v

            (
                vsh_lam_raw,
                vsh_dis_raw,
                vsand_dis_raw,
                phit_sand_raw,
                vsh_str_raw,
                _phisand_ts_raw,
                phie_ts_raw,
            ) = seg_tb.litho_poro_fraction(phit_v, vsh_ts_v)
            vsh_lam_raw = np.asarray(vsh_lam_raw, dtype=float)
            vsh_dis_raw = np.asarray(vsh_dis_raw, dtype=float)
            vsand_dis_raw = np.asarray(vsand_dis_raw, dtype=float)
            phit_sand_raw = np.asarray(phit_sand_raw, dtype=float)
            vsh_str_raw = np.asarray(vsh_str_raw, dtype=float)
            phie_ts_raw = np.asarray(phie_ts_raw, dtype=float)

            if not req.estimate_structural_shale:
                vsh_str_raw = np.zeros_like(vsh_str_raw)

            vsh_lam_norm = np.clip(vsh_lam_raw, 0.0, vsh_ts_v)
            vsh_str_norm = np.clip(
                vsh_str_raw, 0.0, np.maximum(vsh_ts_v - vsh_lam_norm, 0.0)
            )
            safe_vsh = np.where(vsh_ts_v > 1e-5, vsh_ts_v, 1.0)
            lam_fraction = np.where(
                vsh_ts_v > 1e-5,
                np.clip(vsh_lam_norm / safe_vsh, 0.0, 1.0),
                0.0,
            )
            str_fraction = np.where(
                vsh_ts_v > 1e-5,
                np.clip(vsh_str_norm / safe_vsh, 0.0, 1.0),
                0.0,
            )
            str_fraction = np.clip(
                str_fraction, 0.0, np.maximum(1.0 - lam_fraction, 0.0)
            )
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
                max(seg_sand_poro * 1.15, 0.45),
            )
            phit_sand_clamped = np.where(
                vsh_ts_v > 0.95, phit_v, np.maximum(phit_sand_clamped, phit_v)
            )
            phit_sand_clamped = np.where(phit_v <= 1e-6, 0.0, phit_sand_clamped)
            phisand_ts_clamped = phit_sand_clamped
            phit_ts_clamped = np.clip(phit_v, 0.0, 0.55)
            phie_ts_clamped = np.clip(
                np.where(np.isfinite(phie_ts_raw), phie_ts_raw, phit_v),
                0.0,
                phit_ts_clamped,
            )
            phie_ts_clamped = np.where(phit_v <= 1e-6, 0.0, phie_ts_clamped)

            rsand_v = max(0.05, float(p_rsand))
            rv_sh_v = max(0.05, float(p_rv_sh))
            rh_sh_v = max(0.05, float(p_rh_sh))
            theta_v = max(0.0, min(float(p_theta), 89.9))

            rt_mod_v = np.asarray(
                seg_tb.resistivity_modelling(
                    vsh_lam_norm,
                    rsand=rsand_v,
                    rv_shale=rv_sh_v,
                    rh_shale=rh_sh_v,
                    theta=theta_v,
                ),
                dtype=float,
            )
            rt_mod_v = np.clip(rt_mod_v, 0.05, 5000.0)

            rsand_ts_v = np.full_like(rt_mod_v, np.nan)
            ts_singularity_v = np.zeros(len(rt_mod_v), dtype=float)
            if seg_tb.last_laminar_singularity_flag is not None:
                ts_singularity_v = np.maximum(
                    ts_singularity_v,
                    np.asarray(seg_tb.last_laminar_singularity_flag, dtype=float),
                )
            rt_m = rt_meas_full.loc[seg_mask].to_numpy(dtype=float)
            if np.isfinite(rt_m).any():
                r_inv, sing_rt = seg_tb.invert_sand_resistivity(
                    rt_m,
                    vsh_lam_norm,
                    rh_shale=rh_sh_v,
                    rv_shale=rv_sh_v,
                    theta=theta_v,
                    max_rsand=max(rsand_v * 5.0, 1000.0),
                )
                rsand_ts_v = r_inv
                ts_singularity_v = np.maximum(
                    ts_singularity_v, np.asarray(sing_rt, dtype=float)
                )

            # When triaxial RV/RH curves are present, apply Hagiwara (1997) microscopic+macroscopic
            # anisotropy inversion directly without requiring an assumed scalar Rsand prior.
            if has_triaxial_pair:
                rv_m = rv_meas_full.loc[seg_mask].to_numpy(dtype=float)
                rh_m = rh_meas_full.loc[seg_mask].to_numpy(dtype=float)
                valid_triax = (
                    np.isfinite(rv_m)
                    & np.isfinite(rh_m)
                    & (rv_m > 0.05)
                    & (rh_m > 0.05)
                    & ((1.0 - vsh_lam_norm) >= 0.02)
                )
                aniso_triax = (
                    valid_triax
                    & (rv_m > rh_m * 1.005)
                    & (np.abs(rh_m - rh_sh_v) > 0.05)
                )
                if aniso_triax.any():
                    r_micro = np.asarray(
                        seg_tb.sand_resistivity_micro(
                            rv_m[aniso_triax],
                            rh_m[aniso_triax],
                            rv_shale=rv_sh_v,
                            rh_shale=rh_sh_v,
                        ),
                        dtype=float,
                    )
                    r_micro_ok = np.isfinite(r_micro) & (r_micro > 0.05)
                    if r_micro_ok.any():
                        aniso_idx = np.where(aniso_triax)[0]
                        ok_idx = aniso_idx[r_micro_ok]
                        rsand_ts_v[ok_idx] = np.clip(
                            r_micro[r_micro_ok], 0.05, max(rsand_v * 5.0, 5000.0)
                        )
                        ts_singularity_v[ok_idx] = 0.0
                        seg_positions = df.index[seg_mask]
                        triaxial_applied_mask.loc[seg_positions[ok_idx]] = True

            ts_oob_v = (
                np.asarray(seg_tb.last_lrlc_oob_flag, dtype=float)
                if seg_tb.last_lrlc_oob_flag is not None
                else np.zeros(len(rt_mod_v), dtype=float)
            )
            ts_oob_below_v = (
                np.asarray(seg_tb.last_oob_below_flag, dtype=float)
                if seg_tb.last_oob_below_flag is not None
                else np.zeros(len(rt_mod_v), dtype=float)
            )
            ts_oob_above_v = (
                np.asarray(seg_tb.last_oob_above_flag, dtype=float)
                if seg_tb.last_oob_above_flag is not None
                else np.zeros(len(rt_mod_v), dtype=float)
            )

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
                ("TS_OOB_FLAG", ts_oob_v),
                ("TS_SINGULARITY_FLAG", ts_singularity_v),
            ):
                out_df.loc[seg_mask, col_name] = arr_vals
            oob_below_full.loc[seg_mask] = ts_oob_below_v
            oob_above_full.loc[seg_mask] = ts_oob_above_v
            evaluated_mask.loc[seg_mask] = True

            seg_rt_rmse: Optional[float] = None
            valid_rt = (
                np.isfinite(rt_m) & (rt_m > 0) & np.isfinite(rt_mod_v) & (rt_mod_v > 0)
            )
            if valid_rt.any():
                diff_log = np.log10(rt_mod_v[valid_rt]) - np.log10(rt_m[valid_rt])
                seg_rt_rmse = round(float(np.sqrt(np.mean(diff_log**2))), 4)

            seg_n = int(seg_mask.sum())
            sand_mask = vsh_ts_v < 0.65
            seg_uplift = (
                round(
                    float(np.nanmean(phit_sand_clamped[sand_mask] - phit_v[sand_mask])),
                    4,
                )
                if sand_mask.any()
                else 0.0
            )
            oob_cnt = int(np.sum(ts_oob_v > 0.5))
            oob_below_cnt = int(np.sum(ts_oob_below_v > 0.5))
            oob_above_cnt = int(np.sum(ts_oob_above_v > 0.5))
            sing_cnt = int(np.sum(ts_singularity_v > 0.5))
            return {
                "enabled": True,
                "valid_count": seg_n,
                "mean_vsh_lam": round(float(np.nanmean(vsh_lam_bulk)), 4),
                "mean_vsh_dis": round(float(np.nanmean(vsh_dis_bulk)), 4),
                "mean_vsh_str": round(float(np.nanmean(vsh_str_bulk)), 4),
                "mean_phit_sand": round(float(np.nanmean(phit_sand_clamped)), 4),
                "mean_phie_ts": round(float(np.nanmean(phie_ts_clamped)), 4),
                "mean_porosity_uplift_vv": seg_uplift,
                "rt_rmse_decade": seg_rt_rmse,
                "oob_count": oob_cnt,
                "oob_pct": _pct(oob_cnt, seg_n),
                "oob_below_pct": _pct(oob_below_cnt, seg_n),
                "oob_above_pct": _pct(oob_above_cnt, seg_n),
                "singularity_count": sing_cnt,
                "singularity_pct": _pct(sing_cnt, seg_n),
                "dry_sand_poro": round(seg_sand_poro, 4),
                "dry_shale_poro": round(seg_shale_poro, 4),
            }

        by_zone_summary: Dict[str, Dict[str, Any]] = {}
        by_zone_mode = bool(req.zone_params)

        if by_zone_mode and req.zone_params is not None:
            # Resolve per-row zone names (from client_zones / ZONES / formation_tops fallback)
            zone_s = (
                df["ZONES"].fillna("").astype(str).str.strip()
                if "ZONES" in df.columns
                else pd.Series("", index=df.index, dtype=str)
            )
            if not (zone_s != "").any() and "DEPTH" in df.columns:
                try:
                    db_name = resolve_db_well_name(project_id, well_name)
                    with get_db() as session:
                        proj = db_objects.Project.load(session, project_id=project_id)
                        well_obj = proj.get_well(db_name)
                        tops_df = well_obj.get_formation_tops()
                        if tops_df is not None and not tops_df.empty:
                            tops_sorted = tops_df.sort_values("depth").reset_index(
                                drop=True
                            )
                            d_num = pd.to_numeric(df["DEPTH"], errors="coerce")
                            for idx_t, trow in tops_sorted.iterrows():
                                tname = str(trow.get("name") or "").strip()
                                if not tname:
                                    continue
                                top_d = float(trow["depth"])
                                bot_d = (
                                    float(tops_sorted.iloc[idx_t + 1]["depth"])
                                    if idx_t + 1 < len(tops_sorted)
                                    else float("inf")
                                )
                                in_top = (
                                    d_num.notna() & (d_num >= top_d) & (d_num < bot_d)
                                )
                                zone_s.loc[in_top] = tname
                except Exception as exc:
                    logger.debug(
                        "Thomas-Stieber formation_tops lookup skipped: %s", exc
                    )

            zp_lookup: Dict[str, Tuple[str, WorkspaceThomasStieberZoneParams]] = {
                str(k).strip().upper(): (str(k).strip(), v)
                for k, v in req.zone_params.items()
                if str(k).strip()
            }
            seen_zones = list(
                dict.fromkeys([z for z in zone_s.tolist() if z and z.lower() != "nan"])
            )
            for z_raw in seen_zones:
                z_key = z_raw.upper()
                z_row_mask = zone_s.str.upper() == z_key
                entry = zp_lookup.get(z_key)
                if entry is None:
                    by_zone_summary[z_raw] = {
                        "enabled": False,
                        "valid_count": 0,
                        "oob_pct": None,
                        "rt_rmse_decade": None,
                    }
                    continue
                z_label, zp = entry
                if not zp.enabled:
                    by_zone_summary[z_label] = {
                        "enabled": False,
                        "valid_count": 0,
                        "oob_pct": None,
                        "rt_rmse_decade": None,
                    }
                    continue
                z_valid_mask = valid_mask & z_row_mask
                if not z_valid_mask.any():
                    by_zone_summary[z_label] = {
                        "enabled": True,
                        "valid_count": 0,
                        "oob_pct": None,
                        "rt_rmse_decade": None,
                    }
                    continue
                by_zone_summary[z_label] = _eval_ts_segment(
                    z_valid_mask,
                    zp.dry_sand_poro,
                    zp.dry_shale_poro,
                    zp.rsand,
                    zp.rv_shale,
                    zp.rh_shale,
                    zp.theta,
                )
        else:
            _eval_ts_segment(
                valid_mask,
                dry_sand_poro,
                dry_shale_poro,
                req.rsand,
                req.rv_shale,
                req.rh_shale,
                req.theta,
            )

        saved_rows = 0
        save_df = out_df[["DEPTH"] + save_cols]
        if req.save:
            saved_rows = _save_curves_to_well(
                project_id, well_name, save_df, clear_nulls=True
            )
        else:
            _update_in_memory_well_cache(project_id, well_name, save_df)

        # Compute overall summary across all evaluated rows
        n_valid = int(evaluated_mask.sum())
        rt_rmse_decade: Optional[float] = None
        if n_valid > 0:
            rt_m_all = rt_meas_full.loc[evaluated_mask].to_numpy(dtype=float)
            rt_mod_all = out_df.loc[evaluated_mask, "RT_MOD"].to_numpy(dtype=float)
            valid_rt_all = (
                np.isfinite(rt_m_all)
                & (rt_m_all > 0)
                & np.isfinite(rt_mod_all)
                & (rt_mod_all > 0)
            )
            if valid_rt_all.any():
                diff_log = np.log10(rt_mod_all[valid_rt_all]) - np.log10(
                    rt_m_all[valid_rt_all]
                )
                rt_rmse_decade = round(float(np.sqrt(np.mean(diff_log**2))), 4)

            vsh_all = out_df.loc[evaluated_mask, "VSH_TS"].to_numpy(dtype=float)
            phit_all = out_df.loc[evaluated_mask, "PHIT_TS"].to_numpy(dtype=float)
            phit_sand_all = out_df.loc[evaluated_mask, "PHIT_SAND"].to_numpy(
                dtype=float
            )
            sand_mask_all = vsh_all < 0.65
            mean_uplift = (
                round(
                    float(
                        np.nanmean(
                            phit_sand_all[sand_mask_all] - phit_all[sand_mask_all]
                        )
                    ),
                    4,
                )
                if sand_mask_all.any()
                else 0.0
            )
            mean_vsh_lam = round(
                float(np.nanmean(out_df.loc[evaluated_mask, "VSH_LAM"])), 4
            )
            mean_vsh_dis = round(
                float(np.nanmean(out_df.loc[evaluated_mask, "VSH_DIS"])), 4
            )
            mean_vsh_str = round(
                float(np.nanmean(out_df.loc[evaluated_mask, "VSH_STR"])), 4
            )
            mean_phit_sand = round(float(np.nanmean(phit_sand_all)), 4)
            mean_phie_ts = round(
                float(np.nanmean(out_df.loc[evaluated_mask, "PHIE_TS"])), 4
            )
            oob_count = int(
                np.sum(out_df.loc[evaluated_mask, "TS_OOB_FLAG"].to_numpy() > 0.5)
            )
            oob_below_count = int(
                np.sum(oob_below_full.loc[evaluated_mask].to_numpy() > 0.5)
            )
            oob_above_count = int(
                np.sum(oob_above_full.loc[evaluated_mask].to_numpy() > 0.5)
            )
            singularity_count = int(
                np.sum(
                    out_df.loc[evaluated_mask, "TS_SINGULARITY_FLAG"].to_numpy() > 0.5
                )
            )
        else:
            mean_uplift = 0.0
            mean_vsh_lam = 0.0
            mean_vsh_dis = 0.0
            mean_vsh_str = 0.0
            mean_phit_sand = 0.0
            mean_phie_ts = 0.0
            oob_count = 0
            oob_below_count = 0
            oob_above_count = 0
            singularity_count = 0

        cfg_patch: Dict[str, Any] = {
            "thomas_stieber_enabled": bool(n_valid > 0),
            "thomas_stieber_zone_mode": by_zone_mode,
            "thomas_stieber_vsh_source": vsh_source_req,
            "thomas_stieber_vclay_shale_endpoint": req.vclay_shale_endpoint,
        }
        if by_zone_mode and req.zone_params is not None:
            cfg_patch["thomas_stieber_zone_params"] = {
                k: v.model_dump() for k, v in req.zone_params.items()
            }
        _record_well_model_config(
            project_id,
            well_name,
            cfg_patch,
            persist_db=bool(req.save),
        )
        stats = {col: _curve_summary_stats(out_df[col]) for col in save_cols}
        return {
            "well_name": well_name,
            "saved": req.save,
            "saved_rows": saved_rows,
            "summary": {
                "mean_vsh_lam": mean_vsh_lam,
                "mean_vsh_dis": mean_vsh_dis,
                "mean_vsh_str": mean_vsh_str,
                "mean_phit_sand": mean_phit_sand,
                "mean_phie_ts": mean_phie_ts,
                "mean_porosity_uplift_vv": mean_uplift,
                "rt_rmse_decade": rt_rmse_decade,
                "valid_count": n_valid,
                "excluded_flag_count": excluded_flag_count,
                "excluded_coal_count": excluded_coal_count,
                "excluded_tight_count": excluded_tight_count,
                "excluded_badhole_count": excluded_badhole_count,
                "scoped_to_selection": scoped_to_selection,
                "by_zone_mode": by_zone_mode,
                "by_zone": by_zone_summary if by_zone_mode else None,
                "oob_count": oob_count,
                "oob_pct": _pct(oob_count, n_valid),
                "oob_below_pct": _pct(oob_below_count, n_valid),
                "oob_above_pct": _pct(oob_above_count, n_valid),
                "singularity_count": singularity_count,
                "singularity_pct": _pct(singularity_count, n_valid),
                "triaxial_used": bool(
                    has_triaxial_pair and triaxial_applied_mask.any()
                ),
                "triaxial_rv_curve": rv_col_resolved,
                "triaxial_rh_curve": rh_col_resolved,
                "triaxial_valid_count": int(triaxial_applied_mask.sum()),
                "vsh_source_requested": vsh_source_req,
                "vsh_source_used": vsh_source_used,
                "vclay_shale_endpoint_used": vclay_shale_endpoint_used,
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
        df = _apply_qc_weighted_inputs(df, req)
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
        enh_inputs: Dict[str, tuple[str, Any]] = {}
        for c in req.curves or ("GR", "RHOB", "NPHI"):
            cu = str(c).strip().upper()
            if cu in df.columns:
                enh_inputs[cu.lower()] = (cu, df[cu])
        enh_provenance = record_workspace_calc_provenance(
            project_id=project_id,
            well_name=well_name,
            module="qaqc-enhance",
            method=f"{req.mode}_{req.method}",
            persist=bool(req.save),
            ssot_anchor="method-resolution-enhancement",
            ssot_anchors=[
                "method-resolution-enhancement",
                "method-deconv-solvers",
                "sw-step-2-qaqc",
            ],
            params_used={
                "mode": {"value": req.mode, "origin": "user"},
                "solver": {"value": req.method, "origin": "user"},
                "target_fwhm_m": {
                    "value": round(result.target_fwhm_m, 4),
                    "origin": "calibrated",
                },
                "depth_step_m": {
                    "value": round(result.depth_step_m, 4),
                    "origin": "calibrated",
                },
                "noise_cap_mult": {
                    "value": (
                        float(req.noise_cap_mult)
                        if req.noise_cap_mult is not None
                        else None
                    ),
                    "origin": "user",
                },
            },
            input_series=enh_inputs,
            output_series={c: out_df[c] for c in enh_cols[:6] if c in out_df.columns},
            output_curve_names=list(enh_cols),
            units={"target_fwhm_m": "m", "depth_step_m": "m"},
            qc=compute_qc_counts(out_df[enh_cols[0]]) if enh_cols else {},
            warnings=[str(w) for w in (result.warnings or [])[:5]],
            scope=build_scope_metadata(
                min_depth=req.min_depth,
                max_depth=req.max_depth,
                zones=req.zones,
                n_rows=len(df),
            ),
        )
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
            "provenance": enh_provenance,
            **dataframe_to_columnar(out_df[save_cols]),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Resolution enhancement failed: {e}"
        ) from e
