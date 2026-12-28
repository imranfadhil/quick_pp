"""Workspace compute submodule: porosity."""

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
    _ephemeral_well_headers,
    _sanitize_for_json,
    dataframe_to_columnar,
    get_project_poro_sat_basis,
    resolve_db_well_name,
)
from quick_pp.app.backend.services.provenance import (
    build_scope_metadata,
    compute_qc_counts,
    extract_provenance_params_from_request,
    record_workspace_calc_provenance,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.config import Config
from quick_pp.constants import TIGHT_CEMENT_DTC_US_FT
from quick_pp.database import objects as db_objects
from quick_pp.lithology.carbonate import (
    Carbonate,
    sep_vug_poro,
)
from quick_pp.lithology.sand_shale import SandShale
from quick_pp.lithology.sand_silt_clay import SandSiltClay
from quick_pp.permeability import (
    buckles_swirr,
    choo_prefactor_from_grain_radius,
    convert_swirr_basis,
    grain_radius_to_nm,
)
from quick_pp.porosity import (
    density_porosity,
    estimate_shale_porosity,
    kerogen_corrected_density_porosity,
    kerogen_strip_logs,
    neu_den_xplot_poro,
    porosity_correction_averaging,
    rho_matrix,
    sonic_porosity_hunt_raymer,
    sonic_porosity_wyllie,
)
from quick_pp.qaqc import (
    den_correction,
    den_correction_params_from_endpoints,
)
from quick_pp.source_rock import estimate_kerogen_volume

from ._badhole_helpers import (
    _load_well_hole_sections,
    _resolve_badhole_mask,
    _resolve_baseline_badhole_mask,
)
from ._common import (
    DRY_SILT_RHOB,
    _apply_qc_weighted_inputs,
    _curve_summary_stats,
    _effective_stored_unit,
    _ephemeral_well_configs,
    _fill_series_with_imputed,
    _find_well_orm,
    _get_filtered_well_df,
    _isolated_evaluation,
    _IsolatedEvaluation,
    _load_well_depth_and_curve_units,
    _record_well_model_config,
    _resolve_log_column,
    _save_curves_to_well,
    _select_nphi_rhob,
    _update_in_memory_well_cache,
)
from ._fluid_density_helpers import (
    _apply_grain_density_correlation,
    _compute_continuous_rho_fluid,
)
from ._litho_helpers import (
    _TIGHT_MINERAL_TO_COL,
    ALL_LITHOLOGY_VOL_COLS,
    _apply_litho_manual_overrides,
    _coal_kwargs_from_req,
    _compute_carbonate_vsh,
    _compute_vsh_from_request,
    _resolve_baseline_coal_mask_with_diagnostics,
    _resolve_baseline_tight_mask_with_diagnostics,
    _tight_kwargs_from_req,
)
from ._schemas import (
    WorkspacePermeabilityRequest,
    WorkspacePorosityRequest,
)
from .conditioning import (
    _prepare_badhole_reconstructed_nd,
    _resolve_active_matrix_endpoints_for_den_corr,
)

router = APIRouter()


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
        lith_model = (req.lithology_model or "").lower()
        enable_coal = bool(req.enable_coal_flagging)
        baseline_coal, coal_summary = _resolve_baseline_coal_mask_with_diagnostics(
            df,
            enable_coal_flagging=enable_coal,
            **_coal_kwargs_from_req(req),
        )
        bh_mode = (req.badhole_treatment or "none").strip().lower()
        baseline_badhole = _resolve_baseline_badhole_mask(
            df, auto_detect_if_missing=(bh_mode != "none")
        )
        nphi_t_col = _resolve_log_column(
            df,
            "NPHI",
            use_hc_corrected=False,
            use_enhanced=req.use_enhanced_logs,
            use_imputed=bool(req.use_imputed_logs),
        )
        rhob_t_col = _resolve_log_column(
            df,
            "RHOB",
            use_hc_corrected=False,
            use_enhanced=req.use_enhanced_logs,
            use_imputed=bool(req.use_imputed_logs),
        )
        baseline_tight, baseline_tight_min, _ = (
            _resolve_baseline_tight_mask_with_diagnostics(
                df,
                enable_tight_flagging=bool(req.enable_tight_flagging),
                badhole_mask=baseline_badhole,
                coal_mask=baseline_coal,
                nphi_col=nphi_t_col,
                rhob_col=rhob_t_col,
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

        badhole_rhob_summary: Optional[Dict[str, Any]] = None
        badhole_nphi_summary: Optional[Dict[str, Any]] = None
        badhole_nd_summary: Optional[Dict[str, Any]] = None
        bh_recon_curves: Dict[str, pd.Series] = {}
        nphi, rhob = _select_nphi_rhob(
            df,
            use_hc_corrected=req.use_hc_corrected,
            use_enhanced=req.use_enhanced_logs,
            use_imputed=bool(req.use_imputed_logs),
        )
        has_missing_nd_poro = bool(
            bh_mode == "reconstruct"
            and bool(req.badhole_infill_missing_nd)
            and (
                (rhob.isna() & (~coal_mask)).any()
                or (
                    req.badhole_nphi_scope != "rhob_only"
                    and (nphi.isna() & (~coal_mask)).any()
                )
            )
        )
        if bh_mode == "reconstruct" and (active_badhole.any() or has_missing_nd_poro):
            nd_res = _prepare_badhole_reconstructed_nd(
                df=df,
                req=req,
                badhole_mask=badhole_mask,
                coal_mask=coal_mask,
                tight_mask=tight_mask,
                lith_model=lith_model,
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
            if splice_bh.any():
                rhob = rhob.copy()
                rhob.loc[splice_bh] = rhob_corr_s.loc[splice_bh]
            splice_nphi_bh = (
                (active_badhole | missing_nphi_s) & nphi_mod_mask & nphi_corr_s.notna()
            )
            if splice_nphi_bh.any():
                nphi = nphi.copy()
                nphi.loc[splice_nphi_bh] = nphi_corr_s.loc[splice_nphi_bh]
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

        if lith_model == "ssc":
            candidate_min_cols = (
                "VSAND",
                "VSILT",
                "VCLAY",
                "VCOAL",
                "VCALC",
                "VDOLO",
                "VANHY",
                "VANKE",
                "VSIDE",
            )
        elif lith_model == "carbonate":
            candidate_min_cols = (
                "VCALC",
                "VDOLO",
                "VCLAY",
                "VCOAL",
                "VANHY",
                "VANKE",
                "VSIDE",
            )
        elif lith_model in ("vsh_gr", "sand_shale", "vsh_nd"):
            candidate_min_cols = (
                "VSAND",
                "VCLAY",
                "VCOAL",
                "VCALC",
                "VDOLO",
                "VANHY",
                "VANKE",
                "VSIDE",
            )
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
            if lith_model == "carbonate":
                dry_clay_carb = (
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
                carb_poro_model = Carbonate(
                    dry_calc_point=req.dry_calc_point,
                    dry_dolo_point=req.dry_dolo_point,
                    dry_clay_point=dry_clay_carb,
                    fluid_point=req.fluid_point,
                    pef_calc=req.pef_calc,
                    pef_dolo=req.pef_dolo,
                    pef_clay=req.pef_clay,
                    pef_fluid=req.pef_fluid,
                )
                if np.any(need_fallback):
                    _, vsh_fb_v, _, _ = _compute_carbonate_vsh(
                        df, req, valid_mask, use_enhanced=req.use_enhanced_logs
                    )
                    vcld_m, vcalc_m, vdolo_m = carb_poro_model.estimate_lithology(
                        nphi_v,
                        rhob_v,
                        vsh_gr=vsh_fb_v,
                        model=req.carbonate_model,
                        method="neu_den",
                        carbonate_type=req.carbonate_type,
                        vclay_source=req.carbonate_vclay_source,
                    )
                    norm_kwargs["vcalc"] = np.where(
                        need_fallback,
                        np.asarray(vcalc_m, dtype=float),
                        norm_kwargs.get("vcalc", np.zeros(n_valid, dtype=float)),
                    )
                    norm_kwargs["vdolo"] = np.where(
                        need_fallback,
                        np.asarray(vdolo_m, dtype=float),
                        norm_kwargs.get("vdolo", np.zeros(n_valid, dtype=float)),
                    )
                    norm_kwargs["vclay"] = np.where(
                        need_fallback,
                        np.asarray(vcld_m, dtype=float),
                        norm_kwargs.get("vclay", np.zeros(n_valid, dtype=float)),
                    )
            elif lith_model in ("sand_shale", "vsh_nd"):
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

        # Calculate matrix density from unnormalized mineral fractions and density porosity.
        # For the carbonate model, honour the user-tuned dry calcite / dolomite / clay
        # densities so RHOM and PHID stay consistent with the crossplot endpoints.
        if lith_model == "carbonate":
            rho_calc_u = float(req.dry_calc_point[1])
            rho_dolo_u = float(req.dry_dolo_point[1])
            rho_clay_u = (
                float(req.dry_clay_point[1])
                if (req.dry_clay_point and req.dry_clay_point[1] is not None)
                else float(Config.CARB_NEU_DEN_ENDPOINTS["DRY_CLAY_POINT"][1])
            )
            rho_coal_u = float(Config.MINERALS_LOG_VALUE["COAL"]["RHOB"])
            rho_anhy_u = float(Config.MINERALS_LOG_VALUE["ANHYDRITE"]["RHOB"])
            rho_anke_u = float(Config.MINERALS_LOG_VALUE["ANKERITE"]["RHOB"])
            rho_side_u = float(Config.MINERALS_LOG_VALUE["SIDERITE"]["RHOB"])
            vcalc_n = norm_kwargs.get("vcalc", np.zeros(n_valid, dtype=float))
            vdolo_n = norm_kwargs.get("vdolo", np.zeros(n_valid, dtype=float))
            vclay_n = norm_kwargs.get("vclay", np.zeros(n_valid, dtype=float))
            vcoal_n = norm_kwargs.get("vcoal", np.zeros(n_valid, dtype=float))
            vanhy_n = norm_kwargs.get("vanhy", np.zeros(n_valid, dtype=float))
            vanke_n = norm_kwargs.get("vanke", np.zeros(n_valid, dtype=float))
            vside_n = norm_kwargs.get("vside", np.zeros(n_valid, dtype=float))
            carb_sum = (
                vcalc_n + vdolo_n + vclay_n + vcoal_n + vanhy_n + vanke_n + vside_n
            )
            rho_ma_carb = (
                vcalc_n * rho_calc_u
                + vdolo_n * rho_dolo_u
                + vclay_n * rho_clay_u
                + vcoal_n * rho_coal_u
                + vanhy_n * rho_anhy_u
                + vanke_n * rho_anke_u
                + vside_n * rho_side_u
            )
            fallback_rho = (
                rho_dolo_u
                if (
                    req.carbonate_model == "single"
                    and req.carbonate_type == "dolostone"
                )
                else rho_calc_u
            )
            rho_ma = np.where(
                (carb_sum > 1e-6) & (rho_ma_carb > 1.2) & np.isfinite(rho_ma_carb),
                rho_ma_carb / np.where(carb_sum > 1e-6, carb_sum, 1.0),
                fallback_rho,
            )
        else:
            rho_ma = np.asarray(rho_matrix(**norm_kwargs), dtype=float)
            # Honor user-tuned dry_sand_point RHOB (e.g. 2.64 g/cc for sub-arkosic
            # Brent sandstones) when vsand is present in the matrix mixture.
            if (
                req.dry_sand_point
                and req.dry_sand_point[1] is not None
                and "vsand" in norm_kwargs
            ):
                rho_qtz_cfg = float(Config.MINERALS_LOG_VALUE["QUARTZ"]["RHOB"])
                rho_sand_u = float(req.dry_sand_point[1])
                if np.isfinite(rho_sand_u) and abs(rho_sand_u - rho_qtz_cfg) > 1e-6:
                    rho_ma = rho_ma + norm_kwargs["vsand"] * (rho_sand_u - rho_qtz_cfg)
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

        # Kerogen matrix correction: in organic-rich shales (TOC / VKERO present and not
        # already solved inside multi-mineral mineral volumes), treat solid kerogen as part of
        # the rock matrix rather than pore space so PHIT/PHIE are not artificially inflated.
        rho_ma_inorg = rho_ma.copy()
        vkero_v = np.zeros(n_valid, dtype=float)
        kerogen_applied = False
        kerogen_source: Optional[str] = None
        kerogen_summary: Optional[Dict[str, Any]] = None
        vkero_already_in_matrix = "vkero" in norm_kwargs and np.any(
            norm_kwargs["vkero"] > 1e-5
        )
        if req.apply_kerogen_correction and not vkero_already_in_matrix:
            vsh_ker = norm_kwargs.get(
                "vclay", np.zeros(n_valid, dtype=float)
            ) + norm_kwargs.get("vkaol", np.zeros(n_valid, dtype=float))
            if not np.any(vsh_ker > 1e-4) and "VSHALE" in df.columns:
                vsh_ker = (
                    pd.to_numeric(df.loc[valid_mask, "VSHALE"], errors="coerce")
                    .fillna(0.0)
                    .clip(0.0, 1.0)
                    .to_numpy(dtype=float)
                )
            coal_valid_v = coal_mask.loc[valid_mask].to_numpy(dtype=bool)
            toc_col = next(
                (
                    c
                    for c in ("TOC", "TOC_PASSEY")
                    if c in df.columns
                    and pd.to_numeric(df.loc[valid_mask, c], errors="coerce")
                    .notna()
                    .any()
                ),
                None,
            )
            if toc_col is not None:
                toc_v = pd.to_numeric(
                    df.loc[valid_mask, toc_col], errors="coerce"
                ).to_numpy(dtype=float)
                vkero_v = np.nan_to_num(
                    np.asarray(
                        estimate_kerogen_volume(
                            toc_v,
                            rhob_v,
                            rho_kerogen=float(req.kerogen_rho),
                            k_oc=float(req.kerogen_k_oc),
                            vshale=vsh_ker,
                            vsh_min=float(req.kerogen_vsh_min),
                            toc_min=float(req.kerogen_toc_min),
                            coal_mask=coal_valid_v,
                        ),
                        dtype=float,
                    ),
                    nan=0.0,
                )
                kerogen_source = toc_col
            elif (
                "VKERO" in df.columns
                and pd.to_numeric(df.loc[valid_mask, "VKERO"], errors="coerce")
                .notna()
                .any()
            ):
                vk_raw = (
                    pd.to_numeric(df.loc[valid_mask, "VKERO"], errors="coerce")
                    .fillna(0.0)
                    .clip(0.0, 0.50)
                    .to_numpy(dtype=float)
                )
                vkero_v = np.where(coal_valid_v, 0.0, vk_raw)
                kerogen_source = "VKERO"

        if np.any(vkero_v > 1e-5):
            kerogen_applied = True
            phid_raw_no_ker = np.asarray(
                density_porosity(rhob_v, rho_ma_inorg, req.fluid_point[1]), dtype=float
            )
            phid_v, rho_ma = kerogen_corrected_density_porosity(
                rhob_v,
                rho_ma_inorg,
                vkero_v,
                rho_fluid=req.fluid_point[1],
                rho_kerogen=float(req.kerogen_rho),
            )
            ker_mask = vkero_v > 1e-5
            rhob_ker_inorg, nphi_ker_inorg, ker_rock_scale = kerogen_strip_logs(
                rhob_v,
                nphi_v,
                vkero_v,
                rho_kerogen=float(req.kerogen_rho),
                nphi_kerogen=float(Config.MINERALS_LOG_VALUE["KEROGEN"]["NPHI"]),
            )
            kerogen_summary = {
                "applied": True,
                "source": kerogen_source,
                "rho_kerogen": float(req.kerogen_rho),
                "k_oc": float(req.kerogen_k_oc),
                "vsh_min": float(req.kerogen_vsh_min),
                "toc_min": float(req.kerogen_toc_min),
                "corrected_samples": int(np.sum(ker_mask)),
                "mean_vkero": round(float(np.mean(vkero_v[ker_mask])), 4),
                "max_vkero": round(float(np.max(vkero_v[ker_mask])), 4),
                "mean_phid_reduction": round(
                    float(np.nanmean(phid_raw_no_ker[ker_mask] - phid_v[ker_mask])),
                    4,
                ),
            }
        else:
            phid_v = np.asarray(
                density_porosity(rhob_v, rho_ma, req.fluid_point[1]), dtype=float
            )
            rhob_ker_inorg = rhob_v
            nphi_ker_inorg = nphi_v
            ker_rock_scale = np.ones(n_valid, dtype=float)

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
                    use_imputed=bool(req.use_imputed_logs),
                )
                if pre_hc_rhob_col is not None:
                    pre_hc_rhob_s = _fill_series_with_imputed(
                        df,
                        pd.to_numeric(df[pre_hc_rhob_col], errors="coerce"),
                        "RHOB",
                        bool(req.use_imputed_logs),
                    )
                    pre_hc_rhob_arr = pre_hc_rhob_s.loc[valid_mask].to_numpy(
                        dtype=float
                    )
                    if bh_mode == "reconstruct" and "RHOB_DEN_CORR" in bh_recon_curves:
                        bh_valid_mask = active_badhole.loc[valid_mask].to_numpy(
                            dtype=bool
                        )
                        bh_recon_arr = (
                            bh_recon_curves["RHOB_DEN_CORR"]
                            .loc[valid_mask]
                            .to_numpy(dtype=float)
                        )
                        pre_hc_rhob_arr = np.where(
                            bh_valid_mask & np.isfinite(bh_recon_arr),
                            bh_recon_arr,
                            pre_hc_rhob_arr,
                        )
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
                    if well_obj._orm_well:
                        if well_obj._orm_well.depth_uom:
                            well_header["depth_uom"] = well_obj._orm_well.depth_uom
                            if not well_header.get("depth_unit"):
                                well_header["depth_unit"] = well_obj._orm_well.depth_uom
                        well_header.setdefault(
                            "curve_units",
                            {
                                str(c.mnemonic).upper(): str(c.unit or "").strip()
                                for c in (
                                    getattr(well_obj._orm_well, "curves", None) or []
                                )
                                if getattr(c, "unit", None)
                            },
                        )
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
            vsh_for_rho = None
            if "vclay" in norm_kwargs or "vkaol" in norm_kwargs:
                vsh_for_rho = np.clip(
                    norm_kwargs.get("vclay", np.zeros(n_valid, dtype=float))
                    + norm_kwargs.get("vkaol", np.zeros(n_valid, dtype=float)),
                    0.0,
                    1.0,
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
                vshale=vsh_for_rho,
                project_id=project_id,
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
            if lith_model == "carbonate":
                # Singularity-free barycentric crossplot porosity for carbonate triangles
                def _bary_phi(
                    A: Tuple[float, float],
                    C: Tuple[float, float],
                    D: Tuple[float, float],
                    nx: np.ndarray,
                    ry: np.ndarray,
                ) -> np.ndarray:
                    ca_x = float(C[0]) - float(A[0])
                    ca_y = float(C[1]) - float(A[1])
                    da_x = float(D[0]) - float(A[0])
                    da_y = float(D[1]) - float(A[1])
                    denom = da_x * ca_y - da_y * ca_x
                    if abs(denom) < 1e-12:
                        return phid_v
                    num = (nx - float(A[0])) * ca_y - (ry - float(A[1])) * ca_x
                    return num / denom

                dry_clay_c = (
                    carb_poro_model.dry_clay_point
                    if "carb_poro_model" in locals()
                    else (
                        float(req.dry_clay_point[0])
                        if (req.dry_clay_point and req.dry_clay_point[0] is not None)
                        else float(Config.CARB_NEU_DEN_ENDPOINTS["DRY_CLAY_POINT"][0]),
                        float(req.dry_clay_point[1])
                        if (req.dry_clay_point and req.dry_clay_point[1] is not None)
                        else float(Config.CARB_NEU_DEN_ENDPOINTS["DRY_CLAY_POINT"][1]),
                    )
                )
                if req.carbonate_model == "single":
                    min1_pt = (
                        req.dry_calc_point
                        if req.carbonate_type == "limestone"
                        else req.dry_dolo_point
                    )
                    phit_v = (
                        _bary_phi(
                            min1_pt,
                            dry_clay_c,
                            req.fluid_point,
                            nphi_ker_inorg,
                            rhob_ker_inorg,
                        )
                        * ker_rock_scale
                    )
                else:
                    vcl_c = np.clip(
                        norm_kwargs.get("vclay", np.zeros(n_valid, dtype=float)),
                        0.0,
                        1.0,
                    )
                    nphi_cc, rhob_cc, _ = carb_poro_model.clay_correction(
                        vcl_c, nphi_ker_inorg, rhob_ker_inorg
                    )
                    phi_clean = (
                        _bary_phi(
                            req.dry_calc_point,
                            req.dry_dolo_point,
                            req.fluid_point,
                            nphi_cc,
                            rhob_cc,
                        )
                        * ker_rock_scale
                    )
                    phi_sh_est = np.asarray(
                        estimate_shale_porosity(
                            nphi_ker_inorg,
                            phid_v,
                            vshale=vcl_c,
                            rho_dry_clay=dry_clay_c[1],
                            rho_fluid=req.fluid_point[1],
                        ),
                        dtype=float,
                    )
                    phit_v = np.where(
                        (vcl_c < 0.98) & np.isfinite(phi_clean),
                        (1.0 - vcl_c) * phi_clean + vcl_c * phi_sh_est,
                        phid_v,
                    )
            else:
                xplot_model = (
                    "ss"
                    if lith_model in ("sand_shale", "vsh_nd")
                    else req.crossplot_model
                )
                dry_clay_pt = (
                    ss_model.dry_clay_point
                    if (
                        lith_model in ("sand_shale", "vsh_nd")
                        and "ss_model" in locals()
                    )
                    else ssc_model.dry_clay_point
                )
                nphi_xp_s = pd.Series(nphi_ker_inorg) if kerogen_applied else nphi_s
                rhob_xp_s = pd.Series(rhob_ker_inorg) if kerogen_applied else rhob_s
                phit_v = (
                    np.asarray(
                        neu_den_xplot_poro(
                            nphi_xp_s,
                            rhob_xp_s,
                            model=xplot_model,
                            dry_min1_point=req.dry_sand_point,
                            dry_silt_point=ssc_model.dry_silt_point,
                            dry_clay_point=dry_clay_pt,
                            fluid_point=req.fluid_point,
                        ),
                        dtype=float,
                    )
                    * ker_rock_scale
                )
                # On cement-assigned tight streaks, honour the cement matrix density via phid_v
                tight_cem_valid = (
                    (
                        tight_mask
                        & (~coal_mask)
                        & tight_minerals.isin(_TIGHT_MINERAL_TO_COL)
                    )
                    .loc[valid_mask]
                    .to_numpy(dtype=bool)
                )
                if np.any(tight_cem_valid):
                    phit_v = np.where(tight_cem_valid, phid_v, phit_v)
        elif req.method.startswith("avg_"):
            avg_rho_fl = (
                np.where(
                    np.isfinite(rho_fl_curves["RHO_FL"]),
                    rho_fl_curves["RHO_FL"],
                    req.fluid_point[1],
                )
                if "RHO_FL" in rho_fl_curves
                else req.fluid_point[1]
            )
            avg_rhob_v = (
                rho_fl_rhob_v
                if ("RHO_FL" in rho_fl_curves and rho_fl_pre_hc_rerouted)
                else rhob_v
            )
            if kerogen_applied:
                avg_rhob_inorg, avg_nphi_inorg, avg_ker_scale = kerogen_strip_logs(
                    avg_rhob_v,
                    nphi_v,
                    vkero_v,
                    rho_kerogen=float(req.kerogen_rho),
                    nphi_kerogen=float(Config.MINERALS_LOG_VALUE["KEROGEN"]["NPHI"]),
                )
                phit_v = (
                    np.asarray(
                        porosity_correction_averaging(
                            avg_nphi_inorg,
                            avg_rhob_inorg,
                            rho_ma_inorg,
                            method=req.method[4:],
                            rho_fluid=avg_rho_fl,
                        ),
                        dtype=float,
                    )
                    * avg_ker_scale
                )
            else:
                phit_v = np.asarray(
                    porosity_correction_averaging(
                        nphi_v,
                        avg_rhob_v,
                        rho_ma,
                        method=req.method[4:],
                        rho_fluid=avg_rho_fl,
                    ),
                    dtype=float,
                )
        elif req.method.startswith("sonic_"):
            use_dtc_corr = (
                bh_mode == "reconstruct"
                and "DTC_CORR" in df.columns
                and pd.to_numeric(df["DTC_CORR"], errors="coerce").notna().any()
            )
            dt_col = (
                "DTC_CORR"
                if use_dtc_corr
                else next(
                    (c for c in ("DTC", "DT", "DTCO", "AC") if c in df.columns), None
                )
            )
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
            if kerogen_applied:
                f_ker_sonic = np.clip(
                    vkero_v
                    / np.clip(
                        1.0 - np.clip(np.nan_to_num(phid_v, nan=0.0), 0.0, 0.80),
                        0.20,
                        1.0,
                    ),
                    0.0,
                    0.90,
                )
                dt_ma = (1.0 - f_ker_sonic) * dt_ma + f_ker_sonic * float(
                    Config.MINERALS_LOG_VALUE["KEROGEN"]["DTC"]
                )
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

        phit_source_used = "method"
        phit_source_fallback_count = 0
        if req.phit_source == "multi_mineral":
            if "PHIT_CONSTRUCTED" not in df.columns:
                raise ValueError(
                    "PHIT source 'multi_mineral' requires PHIT_CONSTRUCTED; run the "
                    "Multi-Mineral lithology model first"
                )
            constructed_v = pd.to_numeric(
                df.loc[valid_mask, "PHIT_CONSTRUCTED"], errors="coerce"
            ).to_numpy(dtype=float)
            use_constructed = np.isfinite(constructed_v)
            if not use_constructed.any():
                raise ValueError(
                    "PHIT_CONSTRUCTED has no valid values; rerun the Multi-Mineral model"
                )
            phit_v = np.where(
                use_constructed, constructed_v, np.asarray(phit_v, dtype=float)
            )
            phit_source_used = "multi_mineral"
            phit_source_fallback_count = int((~use_constructed).sum())

        vclay_mat = norm_kwargs.get(
            "vclay", np.zeros(n_valid, dtype=float)
        ) + norm_kwargs.get("vkaol", np.zeros(n_valid, dtype=float))
        inorg_solid_frac = np.clip(
            1.0 - np.clip(phit_v, 0.0, 1.0) - (vkero_v if kerogen_applied else 0.0),
            0.0,
            1.0,
        )
        vclay_bulk = np.clip(
            vclay_mat * inorg_solid_frac,
            0.0,
            1.0,
        )
        vsh_for_phit_sh = vclay_mat
        if (
            not np.any(np.isfinite(vsh_for_phit_sh) & (vsh_for_phit_sh >= 0.5))
            and "VSHALE" in df.columns
        ):
            vsh_col_v = (
                pd.to_numeric(df.loc[valid_mask, "VSHALE"], errors="coerce")
                .clip(0.0, 1.0)
                .to_numpy(dtype=float)
            )
            if np.any(np.isfinite(vsh_col_v)):
                vsh_for_phit_sh = vsh_col_v

        if lith_model == "carbonate":
            rho_dry_clay_sh = (
                float(req.dry_clay_point[1])
                if (req.dry_clay_point and req.dry_clay_point[1] is not None)
                else float(Config.CARB_NEU_DEN_ENDPOINTS["DRY_CLAY_POINT"][1])
            )
            rho_wet_clay_sh = (
                float(req.wet_clay_point[1])
                if (req.wet_clay_point and req.wet_clay_point[1] is not None)
                else None
            )
        else:
            active_clay_model = (
                ss_model
                if (lith_model in ("sand_shale", "vsh_nd") and "ss_model" in locals())
                else ssc_model
            )
            rho_dry_clay_sh = (
                float(active_clay_model.dry_clay_point[1])
                if (
                    active_clay_model.dry_clay_point
                    and active_clay_model.dry_clay_point[1] is not None
                )
                else 2.71
            )
            rho_wet_clay_sh = (
                float(req.wet_clay_point[1])
                if (req.wet_clay_point and req.wet_clay_point[1] is not None)
                else (
                    float(active_clay_model.wet_clay_point[1])
                    if (
                        active_clay_model.wet_clay_point
                        and active_clay_model.wet_clay_point[1] is not None
                    )
                    else None
                )
            )

        # Keep PHIT_SH in the same fluid/HC frame as PHIT when crossplot porosity is active.
        phi_for_shale = phit_v if req.method.lower() == "neu_den" else phid_v
        phit_sh_v = np.asarray(
            estimate_shale_porosity(
                nphi_v,
                phi_for_shale,
                vshale=vsh_for_phit_sh,
                rho_dry_clay=rho_dry_clay_sh,
                rho_wet_clay=rho_wet_clay_sh,
                rho_fluid=req.fluid_point[1],
            ),
            dtype=float,
        )
        # vclay_bulk is dry-clay bulk volume fraction: V_cl,dry = V_cl,mat * (1 - PHIT - VKERO).
        # Because phit_sh_v is wet-shale porosity phi_sh = V_cbw / (V_cl,dry + V_cbw), the exact
        # clay-bound water volume is V_cbw = V_cl,dry * phi_sh / (1 - phi_sh), ensuring a 100%
        # pure clay shale (V_cl,mat = 1, PHIT = PHIT_SH) yields PHIE = 0 and SWB = 1.0.
        vclay_cbw_v = vclay_bulk * phit_sh_v / np.clip(1.0 - phit_sh_v, 0.20, 1.0)
        phie_v = np.clip(
            phit_v - vclay_cbw_v,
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

        active_coal = valid_mask & coal_mask
        if active_coal.any():
            phit_s.loc[active_coal] = 0.0
            phie_s.loc[active_coal] = 0.0
            phid_s.loc[active_coal] = 0.0

        active_tight = valid_mask & tight_mask & (~coal_mask)
        tight_sonic_poro_capped_rows = 0
        tight_sonic_cap_col: Optional[str] = None
        if bool(getattr(req, "tight_force_zero_phi", False)) and active_tight.any():
            phit_s.loc[active_tight] = 0.0
            phie_s.loc[active_tight] = 0.0
            phid_s.loc[active_tight] = 0.0
        elif bool(getattr(req, "tight_sonic_poro_cap", False)) and active_tight.any():
            # Cap tight-streak porosity by Raymer-Hunt-Gardner (1980) sonic porosity
            # when DTC is present, preventing thin-bed / pad-standoff RHOB dips from
            # inflating porosity in acoustically tight cemented beds.
            dt_tight_col = next(
                (c for c in ("DTC_CORR", "DTC", "DT", "DTCO", "AC") if c in df.columns),
                None,
            )
            if dt_tight_col is not None:
                tight_sonic_cap_col = dt_tight_col
                dt_all = pd.to_numeric(
                    df.loc[valid_mask, dt_tight_col], errors="coerce"
                ).to_numpy(dtype=float)
                tight_in_valid = active_tight.loc[valid_mask].to_numpy(dtype=bool)
                mineral_dt_t = {
                    volume.lower(): float(Config.MINERALS_LOG_VALUE[mineral]["DTC"])
                    for mineral, volume in Config.MINERALS_NAME_MAPPING.items()
                }
                mineral_dt_t["vsilt"] = float(
                    Config.MINERALS_LOG_VALUE["QUARTZ"]["DTC"]
                )
                mineral_dt_t["vcalc"] = float(TIGHT_CEMENT_DTC_US_FT["CALCITE"])
                dt_ma_t = sum(
                    vol * mineral_dt_t.get(name, 55.5)
                    for name, vol in norm_kwargs.items()
                )
                valid_dt_t = (
                    tight_in_valid
                    & np.isfinite(dt_all)
                    & (dt_all > 30.0)
                    & np.isfinite(dt_ma_t)
                    & (dt_ma_t > 30.0)
                    & (float(req.sonic_fluid_dt) > dt_ma_t)
                )
                if np.any(valid_dt_t):
                    with np.errstate(invalid="ignore", divide="ignore"):
                        phi_s_cap = np.clip(
                            sonic_porosity_hunt_raymer(
                                dt_all[valid_dt_t],
                                dt_ma_t[valid_dt_t],
                                float(req.sonic_fluid_dt),
                            ),
                            0.0,
                            0.60,
                        )
                    tight_idx = df.index[valid_mask][valid_dt_t]
                    prev_phit = phit_s.loc[tight_idx].to_numpy(dtype=float)
                    capped_phit = np.minimum(prev_phit, phi_s_cap)
                    tight_sonic_poro_capped_rows = int(
                        np.sum(
                            np.isfinite(prev_phit) & (capped_phit < prev_phit - 1e-6)
                        )
                    )
                    phit_s.loc[tight_idx] = capped_phit
                    phie_s.loc[tight_idx] = np.minimum(
                        phie_s.loc[tight_idx].to_numpy(dtype=float), capped_phit
                    )

        if bh_mode not in ("none", "reconstruct") and active_badhole.any():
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
                    min1_pt_bh, clay_pt_bh, rho_fl_scalar = (
                        _resolve_active_matrix_endpoints_for_den_corr(
                            req, lith_model=lith_model
                        )
                    )
                    phin_sh = clay_pt_bh[0]
                    rho_ma_clean = min1_pt_bh[1]
                    # Honor continuous fluid density engine if active, else scalar fluid_point
                    if "RHO_FL" in rho_fl_curves:
                        rho_fl_full_s = pd.Series(
                            rho_fl_scalar, index=df.index, dtype=float
                        )
                        rho_fl_full_s.loc[valid_mask] = np.where(
                            np.isfinite(rho_fl_curves["RHO_FL"]),
                            rho_fl_curves["RHO_FL"],
                            rho_fl_scalar,
                        )
                        rho_fl_use = rho_fl_full_s.loc[bh_gr].to_numpy(dtype=float)
                    else:
                        rho_fl_use = rho_fl_scalar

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
                    # Endpoint-consistent den_correction parameters honouring the
                    # active clastic or carbonate matrix-clay-fluid triangle.
                    try:
                        rho_ma_dc, phin_sh_dc, phid_sh_dc = (
                            den_correction_params_from_endpoints(
                                min1_pt_bh, clay_pt_bh, rho_water=rho_fl_scalar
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
                                rho_water=rho_fl_use,
                            ),
                            dtype=float,
                        ),
                        1.65,
                        2.98,
                    )
                    # Record reconstructed RHOB for track visual QC
                    rhob_den_s = rhob.copy()
                    rhob_den_s.loc[bh_gr] = rhob_rec
                    den_flag_s = pd.Series(0.0, index=df.index, dtype=float)
                    den_flag_s.loc[bh_gr] = 1.0
                    bh_recon_curves["RHOB_DEN_CORR"] = rhob_den_s
                    bh_recon_curves["DEN_CORR_FLAG"] = den_flag_s

                    if lith_model == "carbonate":
                        rho_c_bh = min1_pt_bh[1]
                        rho_cl_bh = clay_pt_bh[1]
                        rho_ma_bh = (1.0 - vsh_v) * rho_c_bh + vsh_v * rho_cl_bh
                    else:
                        rho_ma_bh = np.asarray(
                            rho_matrix(vsand=1.0 - vsh_v, vclay=vsh_v), dtype=float
                        )
                        rho_ma_bh = np.where(
                            (rho_ma_bh > 1.2) & np.isfinite(rho_ma_bh),
                            rho_ma_bh,
                            rho_ma_clean,
                        )
                    # Consistent density porosity directly in den_correction's matrix-fluid frame
                    phid_bh = np.clip(
                        np.asarray(
                            density_porosity(rhob_rec, rho_ma_dc, rho_fl_use),
                            dtype=float,
                        ),
                        0.0,
                        0.45,
                    )
                    # Endpoint-consistent wet clay porosity (avoids squaring Vsh in PHIE)
                    phit_sh_bh = np.full(
                        len(vsh_v),
                        float(np.clip(phin_sh_dc - phid_sh_dc, 0.05, 0.45)),
                        dtype=float,
                    )
                    phit_bh = phid_bh
                    if req.method.startswith("avg_"):
                        phit_bh = np.clip(
                            porosity_correction_averaging(
                                nphi_bh,
                                rhob_rec,
                                rho_ma_dc,
                                method=req.method[4:],
                                rho_fluid=rho_fl_use,
                            ),
                            0.0,
                            1.0,
                        )
                    elif req.method.startswith("sonic_"):
                        bh_dt = pd.to_numeric(
                            df.loc[bh_gr, dt_col], errors="coerce"
                        ).to_numpy(dtype=float)
                        bh_dt_clean = (
                            Config.MINERALS_LOG_VALUE["DOLOMITE"]["DTC"]
                            if (
                                lith_model == "carbonate"
                                and req.carbonate_model == "single"
                                and req.carbonate_type == "dolostone"
                            )
                            else (
                                Config.MINERALS_LOG_VALUE["CALCITE"]["DTC"]
                                if lith_model == "carbonate"
                                else Config.MINERALS_LOG_VALUE["QUARTZ"]["DTC"]
                            )
                        )
                        bh_dt_ma = (
                            1.0 - vsh_v
                        ) * bh_dt_clean + vsh_v * Config.MINERALS_LOG_VALUE["SHALE"][
                            "DTC"
                        ]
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
                    vclay_bh_cbw = (
                        vclay_bh_bulk
                        * phit_sh_bh
                        / np.clip(1.0 - phit_sh_bh, 0.20, 1.0)
                    )
                    phie_bh = np.clip(phit_bh - vclay_bh_cbw, 0.0, phit_bh)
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
                phit_s.loc[active_badhole] = 0.0
                phie_s.loc[active_badhole] = 0.0
                phid_s.loc[active_badhole] = 0.0
                phit_sh_s.loc[active_badhole] = 0.0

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
        for _rcol, _rser in bh_recon_curves.items():
            out_df[_rcol] = _rser
        if kerogen_applied:
            vkero_s = pd.Series(np.nan, index=df.index, dtype=float)
            vkero_s.loc[valid_mask] = vkero_v
            if active_coal.any():
                vkero_s.loc[active_coal] = 0.0
            out_df["VKERO"] = vkero_s

        # Carbonate secondary / separate-vug porosity (PHIS & PHI_VUG) when DTC/DT is available
        vug_curves: List[str] = []
        vug_summary: Optional[Dict[str, Any]] = None
        if lith_model == "carbonate" and req.compute_vug_porosity:
            use_dtc_vug_corr = (
                bh_mode == "reconstruct"
                and "DTC_CORR" in df.columns
                and pd.to_numeric(df["DTC_CORR"], errors="coerce").notna().any()
            )
            dt_vug_col = (
                "DTC_CORR"
                if use_dtc_vug_corr
                else next(
                    (c for c in ("DTC", "DT", "DTCO", "AC") if c in df.columns), None
                )
            )
            if dt_vug_col is not None:
                dt_vug_arr = pd.to_numeric(
                    df.loc[valid_mask, dt_vug_col], errors="coerce"
                ).to_numpy(dtype=float)
                if np.any(np.isfinite(dt_vug_arr) & (dt_vug_arr > 0)):
                    mineral_dt_vug = {
                        volume.lower(): Config.MINERALS_LOG_VALUE[mineral]["DTC"]
                        for mineral, volume in Config.MINERALS_NAME_MAPPING.items()
                    }
                    mineral_dt_vug["vsilt"] = Config.MINERALS_LOG_VALUE["QUARTZ"]["DTC"]
                    dt_ma_vug = sum(
                        vol * mineral_dt_vug[name]
                        for name, vol in norm_kwargs.items()
                        if name in mineral_dt_vug
                    )
                    dt_ma_vug = np.asarray(dt_ma_vug, dtype=float)
                    dt_ma_vug = np.where(
                        np.isfinite(dt_ma_vug) & (dt_ma_vug > 0),
                        dt_ma_vug,
                        Config.MINERALS_LOG_VALUE["CALCITE"]["DTC"],
                    )
                    valid_vug_dt = (
                        np.isfinite(dt_vug_arr)
                        & (dt_vug_arr > 0)
                        & (req.sonic_fluid_dt > dt_ma_vug)
                    )
                    phis_vug = np.full(n_valid, np.nan, dtype=float)
                    if np.any(valid_vug_dt):
                        with np.errstate(invalid="ignore", divide="ignore"):
                            phis_vug[valid_vug_dt] = np.clip(
                                sonic_porosity_wyllie(
                                    dt_vug_arr[valid_vug_dt],
                                    dt_ma_vug[valid_vug_dt],
                                    req.sonic_fluid_dt,
                                ),
                                0.0,
                                1.0,
                            )
                    phit_for_vug = phit_s.loc[valid_mask].to_numpy(dtype=float)
                    phi_vug_arr = np.asarray(
                        sep_vug_poro(
                            phit_for_vug,
                            phis_vug,
                            dtc=dt_vug_arr,
                            model=req.vug_poro_model,
                            alpha=req.vug_alpha,
                            p=req.vug_p,
                        ),
                        dtype=float,
                    )
                    phis_s = pd.Series(np.nan, index=df.index, dtype=float)
                    phi_vug_s = pd.Series(np.nan, index=df.index, dtype=float)
                    phis_s.loc[valid_mask] = phis_vug
                    phi_vug_s.loc[valid_mask] = phi_vug_arr
                    if active_coal.any():
                        phis_s.loc[active_coal] = 0.0
                        phi_vug_s.loc[active_coal] = 0.0
                    if bh_mode in ("ignore", "null", "nan") and active_badhole.any():
                        phis_s.loc[active_badhole] = 0.0
                        phi_vug_s.loc[active_badhole] = 0.0
                    out_df["PHIS"] = phis_s
                    out_df["PHI_VUG"] = phi_vug_s
                    vug_curves = ["PHIS", "PHI_VUG"]
                    valid_vug_vals = phi_vug_s.dropna()
                    valid_phis_vals = phis_s.dropna()
                    vug_summary = {
                        "model": req.vug_poro_model,
                        "sonic_curve": dt_vug_col,
                        "mean_phis": round(float(valid_phis_vals.mean()), 4)
                        if not valid_phis_vals.empty
                        else None,
                        "mean_phi_vug": round(float(valid_vug_vals.mean()), 4)
                        if not valid_vug_vals.empty
                        else None,
                        "max_phi_vug": round(float(valid_vug_vals.max()), 4)
                        if not valid_vug_vals.empty
                        else None,
                        "vuggy_pct": round(
                            float((valid_vug_vals >= 0.02).mean() * 100.0), 1
                        )
                        if not valid_vug_vals.empty
                        else 0.0,
                    }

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
                "unbiased_rmse": None,
                "mae": None,
                "bias": None,
                "within_2pu_pct": None,
                "r2": None,
                "ccc": None,
                "pearson_r": None,
                "pearson_r2": None,
            }
            if mask.any():
                y_pred = pred_s[mask].to_numpy(dtype=float)
                y_true = cpore_s[mask].to_numpy(dtype=float)
                y_true = np.where(y_true > 1.0, y_true / 100.0, y_true)
                diff = y_pred - y_true
                mse = float(np.mean(diff**2))
                bias_val = float(np.mean(diff))
                stats["rmse"] = round(float(np.sqrt(mse)), 5)
                stats["unbiased_rmse"] = round(
                    float(np.sqrt(max(0.0, mse - bias_val**2))), 5
                )
                stats["mae"] = round(float(np.mean(np.abs(diff))), 5)
                stats["bias"] = round(bias_val, 5)
                stats["within_2pu_pct"] = round(
                    float(100.0 * np.mean(np.abs(diff) <= 0.02)), 1
                )
                if len(y_true) > 1:
                    ss_res = float(np.sum(diff**2))
                    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
                    if ss_tot > 1e-12:
                        stats["r2"] = round(float(1.0 - ss_res / ss_tot), 4)
                    var_x = float(np.var(y_true))
                    var_y = float(np.var(y_pred))
                    cov_xy = float(
                        np.mean((y_true - np.mean(y_true)) * (y_pred - np.mean(y_pred)))
                    )
                    ccc_denom = (
                        var_x
                        + var_y
                        + (float(np.mean(y_true)) - float(np.mean(y_pred))) ** 2
                    )
                    if ccc_denom > 1e-12:
                        stats["ccc"] = round(
                            float(max(-1.0, min(1.0, 2.0 * cov_xy / ccc_denom))), 4
                        )
                    if var_x > 1e-12 and var_y > 1e-12:
                        r_val = float(
                            max(-1.0, min(1.0, cov_xy / np.sqrt(var_x * var_y)))
                        )
                        stats["pearson_r"] = round(r_val, 4)
                        stats["pearson_r2"] = round(r_val**2, 4)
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

        save_poro_cols = ["DEPTH", "PHIT", "PHIE", "PHID", "PHIT_SH", "RHOM"]
        if kerogen_applied and "VKERO" in out_df.columns:
            save_poro_cols.append("VKERO")
        if vug_curves:
            save_poro_cols = save_poro_cols + vug_curves
        if rho_fl_curves:
            save_poro_cols = save_poro_cols + [
                "RHO_FL",
                "RHO_MF",
                "SXO_EST",
                "PHID_RAW_100",
                "RHO_FL_TIER",
            ]
        if bh_recon_curves:
            save_poro_cols = save_poro_cols + [
                c for c in bh_recon_curves if c not in save_poro_cols
            ]
        save_row_mask = valid_mask | active_badhole
        should_clear_nulls = req.method.startswith("sonic_") or bh_mode in (
            "ignore",
            "null",
            "nan",
        )
        saved_rows = 0
        if req.save:
            save_df = out_df.loc[save_row_mask, save_poro_cols]
            saved_rows = _save_curves_to_well(
                project_id,
                well_name,
                save_df,
                clear_nulls=should_clear_nulls,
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
                "phit_source": phit_source_used,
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
                "badhole_nphi_scope": req.badhole_nphi_scope,
                "fluid_density_mode": fd_cfg.mode if fd_cfg else "static",
                "fluid_density_mud_type": fd_cfg.mud_type if fd_cfg else None,
                "fluid_density_filtrate": (
                    {
                        "use_hole_sections": fd_cfg.use_hole_sections,
                        "filtrate_primary": fd_cfg.filtrate_primary,
                        "mud_salinity_ppm": fd_cfg.mud_salinity_ppm,
                        "rmf_surface": fd_cfg.rmf_surface,
                        "rmf_meas_temp_c": fd_cfg.rmf_meas_temp_c,
                        "obm_filtrate_density": fd_cfg.obm_filtrate_density,
                    }
                    if fd_cfg and fd_cfg.mode != "static"
                    else None
                ),
            },
            persist_db=bool(req.save),
        )
        rhob_used_s = (
            bh_recon_curves["RHOB_DEN_CORR"]
            if "RHOB_DEN_CORR" in bh_recon_curves
            else rhob
        )
        nphi_used_s = nphi
        porosity_advisories: List[str] = []
        if (
            req.use_hc_corrected
            and rho_fl_pre_hc_rerouted
            and req.method.lower() == "den"
        ):
            porosity_advisories.append(
                "Fluid (RHO_FL) routes PHIT through pre-HC RHOB to prevent double hydrocarbon stripping; HC Corr updates crossplot lithology (VCLAY) and PHIE."
            )
        if req.use_hc_corrected and req.method.lower() in ("avg_gaymard", "avg_gas"):
            porosity_advisories.append(
                "Gaymard/Gas RMS averaging empirically corrects gas crossover; combining it with HC-corrected NPHI_HC/RHOB_HC may double-correct porosity."
            )
        porosity_frame_meta = {
            "method": req.method.lower(),
            "fluid_density_mode": fd_cfg.mode if fd_cfg else "static",
            "phit_uses_hc_corrected": bool(
                req.use_hc_corrected
                and not (rho_fl_pre_hc_rerouted and req.method.lower() == "den")
            ),
            "rho_fl_pre_hc_rerouted": bool(rho_fl_pre_hc_rerouted),
            "vclay_uses_hc_corrected": bool(req.use_hc_corrected),
            "advisories": porosity_advisories,
        }
        poro_anchors = [
            "sw-step-3-litho-poro",
            "method-shale-porosity-and-kerogen",
            "method-fluid-density-modes",
        ]
        if req.use_hc_corrected:
            poro_anchors.append("method-hc-correction-modes")
        if bool(req.enable_tight_flagging) or active_tight.any():
            poro_anchors.append("method-coal-flagging")
        poro_rhob_name = (
            "RHOB_DEN_CORR"
            if "RHOB_DEN_CORR" in bh_recon_curves
            else (
                _resolve_log_column(
                    df,
                    "RHOB",
                    use_hc_corrected=bool(
                        porosity_frame_meta["phit_uses_hc_corrected"]
                    ),
                    use_enhanced=req.use_enhanced_logs,
                    use_imputed=bool(req.use_imputed_logs),
                )
                or "RHOB"
            )
        )
        poro_nphi_name = (
            _resolve_log_column(
                df,
                "NPHI",
                use_hc_corrected=bool(req.use_hc_corrected),
                use_enhanced=req.use_enhanced_logs,
                use_imputed=bool(req.use_imputed_logs),
            )
            or "NPHI"
        )
        poro_inputs: Dict[str, tuple[str, Any]] = {
            "density": (poro_rhob_name, rhob_used_s),
            "neutron": (poro_nphi_name, nphi_used_s),
        }
        if "VCLAY" in df.columns:
            poro_inputs["clay_volume"] = ("VCLAY", df["VCLAY"])
        elif "VSHALE" in df.columns:
            poro_inputs["shale_volume"] = ("VSHALE", df["VSHALE"])
        if tight_sonic_cap_col is not None and tight_sonic_cap_col in df.columns:
            poro_inputs["sonic"] = (tight_sonic_cap_col, df[tight_sonic_cap_col])
        poro_closure: List[Dict[str, Any]] = []
        both_phi = phit_s.notna() & phie_s.notna()
        if both_phi.any():
            n_inv = int((phie_s[both_phi] > phit_s[both_phi] + 1e-6).sum())
            poro_closure.append(
                {
                    "label": "Pore-system hierarchy (0 ≤ PHIE ≤ PHIT)",
                    "status": "pass" if n_inv == 0 else "warn",
                    "detail": (
                        f"verified across {int(both_phi.sum())} samples"
                        if n_inv == 0
                        else f"{n_inv} samples had PHIE > PHIT before clamping"
                    ),
                }
            )
        poro_core_parity: Optional[Dict[str, Any]] = None
        if isinstance(core_metrics, dict) and core_metrics.get("count"):
            poro_core_parity = {
                "curve": "CPORE",
                "n": core_metrics.get("count"),
                "r2": core_metrics.get("r2"),
                "rmse": core_metrics.get("rmse"),
                "mae": core_metrics.get("mae"),
                "basis": "project_basis",
            }
        poro_warnings = list(porosity_advisories)
        if phit_source_fallback_count > 0:
            poro_warnings.append(
                f"PHIT fell back to density/neutron on {phit_source_fallback_count} rows where primary source was unavailable."
            )
        poro_out_names = (
            ["PHIT", "PHIE", "PHID", "PHIT_SH", "RHOM"]
            + list(vug_curves)
            + list(rho_fl_curves.keys())
        )
        poro_provenance = record_workspace_calc_provenance(
            project_id=project_id,
            well_name=well_name,
            module="porosity",
            method=str(req.method.lower()),
            persist=bool(req.save),
            ssot_anchor=poro_anchors[0],
            ssot_anchors=poro_anchors,
            params_used={
                **extract_provenance_params_from_request(req),
                "method": {"value": req.method.lower(), "origin": "user"},
                "phit_source": {
                    "value": phit_source_used,
                    "origin": "calibrated" if phit_source_used != "method" else "user",
                },
                "rho_ma_source": {
                    "value": "grain_density_correlation"
                    if gdc_provenance
                    else (
                        "lithology_mix" if lith_model else float(req.dry_sand_point[1])
                    ),
                    "origin": "calibrated" if gdc_provenance else "user",
                },
                "fluid_density_mode": {
                    "value": fd_cfg.mode if fd_cfg else "static",
                    "origin": "fluid_system"
                    if (fd_cfg and fd_cfg.mode != "static")
                    else "user",
                },
                "rho_fl_default": {
                    "value": float(req.fluid_point[1]),
                    "origin": "user",
                },
                "use_hc_corrected": {
                    "value": bool(porosity_frame_meta["phit_uses_hc_corrected"]),
                    "origin": "user",
                },
                "badhole_treatment": {"value": bh_mode, "origin": "user"},
                "kerogen_stripped": {
                    "value": bool(kerogen_summary and kerogen_summary.get("applied")),
                    "origin": "calibrated"
                    if (kerogen_summary and kerogen_summary.get("applied"))
                    else "default",
                },
                **(
                    {
                        "tight_rows": {
                            "value": int(active_tight.sum()),
                            "origin": "calibrated",
                        },
                        "tight_sonic_poro_capped_rows": {
                            "value": int(tight_sonic_poro_capped_rows),
                            "origin": "calibrated",
                        },
                    }
                    if (bool(req.enable_tight_flagging) or active_tight.any())
                    else {}
                ),
            },
            input_series=poro_inputs,
            output_series={"PHIT": phit_s, "PHIE": phie_s, "PHID": phid_s},
            output_curve_names=poro_out_names,
            units={
                "rho_fl_default": "g/cm3",
                "PHIT": "v/v",
                "PHIE": "v/v",
                "tight_rhob_min": "g/cm3",
                "tight_rhob_sonic_min": "g/cm3",
                "tight_rhomaa_min": "g/cm3",
                "tight_nphi_max": "v/v",
                "tight_gr_max": "gAPI",
                "tight_gr_shale_nphi_min": "v/v",
                "tight_dtc_max": "us/ft",
                "tight_cement_fraction": "v/v",
                "tight_cement_max_fraction": "v/v",
            },
            qc=compute_qc_counts(phit_s, clip_min=0.0, clip_max=0.50),
            warnings=poro_warnings,
            basis=get_project_poro_sat_basis(project_id),
            scope=build_scope_metadata(
                min_depth=req.min_depth,
                max_depth=req.max_depth,
                zones=req.zones,
                n_rows=len(df),
            ),
            closure_checks=poro_closure,
            core_parity=poro_core_parity,
        )
        return {
            "well_name": well_name,
            "method": req.method,
            "phit_source": phit_source_used,
            "phit_source_fallback_count": phit_source_fallback_count,
            "badhole_treatment": bh_mode,
            "badhole_count": int(active_badhole.sum()),
            "saved": req.save,
            "saved_rows": saved_rows,
            "core_metrics": core_metrics,
            "grain_density_correlation": gdc_provenance,
            "kerogen_correction": kerogen_summary,
            "vug_summary": vug_summary,
            "badhole_rhob_summary": badhole_rhob_summary,
            "badhole_nphi_summary": badhole_nphi_summary,
            "badhole_nd_summary": badhole_nd_summary,
            "fluid_density_mode": fd_cfg.mode if fd_cfg else "static",
            "rho_fl_pre_hc_rerouted": rho_fl_pre_hc_rerouted,
            "porosity_frame_meta": porosity_frame_meta,
            "rhob_used": _sanitize_for_json(
                pd.to_numeric(rhob_used_s, errors="coerce").tolist()
            ),
            "nphi_used": _sanitize_for_json(
                pd.to_numeric(nphi_used_s, errors="coerce").tolist()
            ),
            "coal_mask": coal_mask.fillna(False).astype(bool).tolist(),
            "stats": {
                "PHIT": _curve_summary_stats(phit_s),
                "PHIE": _curve_summary_stats(phie_s),
                "PHID": _curve_summary_stats(phid_s),
                **{name: _curve_summary_stats(out_df[name]) for name in vug_curves},
                **{name: _curve_summary_stats(out_df[name]) for name in rho_fl_curves},
                **{
                    name: _curve_summary_stats(out_df[name]) for name in bh_recon_curves
                },
            },
            "provenance": poro_provenance,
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
        rhob_used: Optional[List[Any]] = None
        coal_mask_out: Optional[List[bool]] = None
        rhob_raw_col = (
            "RHOB_ORI"
            if "RHOB_ORI" in baseline.columns
            and pd.to_numeric(baseline["RHOB_ORI"], errors="coerce").notna().any()
            else ("RHOB" if "RHOB" in baseline.columns else None)
        )
        rhob_raw = (
            _sanitize_for_json(
                pd.to_numeric(baseline[rhob_raw_col], errors="coerce").tolist()
            )
            if rhob_raw_col is not None
            else None
        )
        qc_gr_df = _apply_qc_weighted_inputs(baseline, req)
        gr_candidates = (
            ("GR_ENH", "GR", "SGR", "CGR")
            if req.use_enhanced_logs
            else ("GR", "SGR", "CGR")
        )
        gr_col: Optional[str] = None
        for cand in gr_candidates:
            if (
                cand in qc_gr_df.columns
                and pd.to_numeric(qc_gr_df[cand], errors="coerce").notna().any()
            ):
                gr_col = cand
                break
        gr_out = (
            _sanitize_for_json(
                _fill_series_with_imputed(
                    qc_gr_df,
                    pd.to_numeric(qc_gr_df[gr_col], errors="coerce"),
                    "GR",
                    bool(getattr(req, "use_imputed_logs", False)),
                ).tolist()
            )
            if gr_col is not None
            else None
        )
        # Continuous rho_fl engine diagnostics are QC outputs, not well-log curves.
        # They are surfaced only in the porosity comparison plot.
        rho_fl_diagnostics: Dict[str, Any] = {}
        rho_fl_pre_hc_rerouted_out = False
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
                if rhom is None or method == active_method:
                    rhom = result["data"].get("RHOM")
                if rhob_used is None or method == active_method:
                    rhob_used = result.get("rhob_used")
                if coal_mask_out is None or method == active_method:
                    coal_mask_out = result.get("coal_mask")
                if not rho_fl_diagnostics or method == active_method:
                    rho_fl_pre_hc_rerouted_out = bool(
                        result.get("rho_fl_pre_hc_rerouted", False)
                    )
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
            "rhob_raw": rhob_raw,
            "rhob_used": rhob_used,
            "gr": gr_out,
            "gr_source": gr_col,
            "coal_mask": coal_mask_out,
            "rho_fl_diagnostics": _sanitize_for_json(rho_fl_diagnostics),
            "rho_fl_pre_hc_rerouted": rho_fl_pre_hc_rerouted_out,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _get_well_swirr_provenance(project_id: int, well_name: str) -> Dict[str, Any]:
    """Read lightweight SWIRR provenance (e.g. which permeability curve generated SWIRR)."""
    for w_key in {well_name, resolve_db_well_name(project_id, well_name)}:
        eph = _ephemeral_well_configs.get((project_id, w_key))
        if isinstance(eph, dict) and isinstance(eph.get("swirr_provenance"), dict):
            return dict(eph["swirr_provenance"])
    try:
        with get_db() as session:
            well_orm = _find_well_orm(session, project_id, well_name)
            if (
                well_orm
                and isinstance(well_orm.config_data, dict)
                and isinstance(well_orm.config_data.get("swirr_provenance"), dict)
            ):
                return dict(well_orm.config_data["swirr_provenance"])
    except Exception:
        pass
    return {}


def _resolve_perm_swirr(
    project_id: int,
    well_name: str,
    df: pd.DataFrame,
    phi_eval: pd.Series,
    active_phi_col: str,
    active_phi_basis: str,
    req: WorkspacePermeabilityRequest,
    use_ts: bool,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """Resolve depth-aligned Swirr for empirical permeability equations with provenance & basis checks."""
    s_min = float(min(req.swirr_min, req.swirr_max - 1e-3))
    s_max = float(max(req.swirr_max, s_min + 1e-3))
    fallback_const = float(np.clip(req.swirr, s_min, s_max))
    mode = str(req.swirr_mode or "buckles").strip().lower()
    valid_phi_mask = phi_eval.notna() & (phi_eval > 0.0)
    n_valid_phi = int(valid_phi_mask.sum())

    warnings: List[str] = []
    notes: List[str] = []
    curve_used: Optional[str] = None
    source_basis: Optional[str] = None
    circularity_risk = False
    fallback_rows = 0
    swb_floored_rows = 0
    mode_used = mode

    if mode == "buckles":
        buckles_basis = (
            req.swirr_basis
            if req.swirr_basis in ("total", "effective")
            else active_phi_basis
        )
        has_phie_col = (
            not use_ts
            and "PHIE" in df.columns
            and pd.to_numeric(df["PHIE"], errors="coerce").notna().any()
        )
        if buckles_basis == "effective" and has_phie_col:
            phie_s = pd.to_numeric(df["PHIE"], errors="coerce")
            sw_vals = buckles_swirr(
                phie_s.to_numpy(dtype=float),
                bvw_irr=float(req.bvw_irr),
                swirr_min=s_min,
                swirr_max=s_max,
            )
            swirr_s = pd.Series(
                np.asarray(sw_vals, dtype=float), index=df.index, dtype=float
            )
            # Zero effective porosity (pure clay/shale) has 100% bound water (Swirr_e = s_max)
            zero_phie_mask = valid_phi_mask & (phie_s.isna() | (phie_s <= 1e-4))
            if zero_phie_mask.any():
                swirr_s.loc[zero_phie_mask] = s_max
            source_basis = "effective"
            notes.append(
                f"Buckles hyperbola (effective): Swirr_e = clip({req.bvw_irr:.3f} / PHIE, {s_min:.2f}, {s_max:.2f})"
            )
        else:
            sw_vals = buckles_swirr(
                phi_eval.to_numpy(dtype=float),
                bvw_irr=float(req.bvw_irr),
                swirr_min=s_min,
                swirr_max=s_max,
            )
            swirr_s = pd.Series(
                np.asarray(sw_vals, dtype=float), index=df.index, dtype=float
            )
            source_basis = buckles_basis if has_phie_col else active_phi_basis
            notes.append(
                f"Buckles hyperbola: Swirr = clip({req.bvw_irr:.3f} / {active_phi_col}, {s_min:.2f}, {s_max:.2f})"
            )
    elif mode == "curve":
        candidates: List[str] = []
        if req.swirr_curve:
            candidates.append(str(req.swirr_curve).strip())
        for alias in ("SWIRR", "SWI", "SW_IRR", "SWIR"):
            if alias not in candidates:
                candidates.append(alias)

        found_series: Optional[pd.Series] = None
        for cand in candidates:
            if cand in df.columns:
                ss = pd.to_numeric(df[cand], errors="coerce")
                valid_pos = ss.dropna()
                valid_pos = valid_pos[valid_pos > 0.0]
                if not valid_pos.empty:
                    if float(valid_pos.quantile(0.98)) > 1.5:
                        ss = ss / 100.0
                        notes.append(f"Converted {cand} from % to fraction (v/v).")
                    ss = ss.where(ss > 0.0, np.nan).clip(s_min, s_max)
                    found_series = ss
                    curve_used = cand
                    break

        if found_series is None:
            if req.swirr_fallback == "constant":
                mode_used = "constant"
                swirr_s = pd.Series(fallback_const, index=df.index, dtype=float)
                fallback_rows = n_valid_phi
                warnings.append(
                    f"No valid SWIRR curve found; fell back to constant Swirr={fallback_const:.3f}."
                )
            else:
                raise ValueError(
                    "No valid SWIRR curve (SWIRR/SWI/SW_IRR/SWIR) found in well data. "
                    "Switch Swirr source to Constant/Buckles or enable Constant fallback."
                )
        else:
            prov = _get_well_swirr_provenance(project_id, well_name)
            if curve_used and curve_used.upper() == "SWIRR" and prov:
                perm_driver = str(prov.get("perm_col_used") or "").upper()
                if perm_driver == "PERM":
                    circularity_risk = True
                    warnings.append(
                        "Circularity risk: SWIRR was modelled from empirical PERM rather than "
                        "core-calibrated PERM_TRANS. Prefer NMR/imported SWIRR or run Multi-Well "
                        "Perm Transform -> SCAL Swirr before feeding SWIRR back into empirical PERM."
                    )
                elif perm_driver:
                    notes.append(
                        f"SWIRR provenance: SCAL model driven by {perm_driver}."
                    )
                prov_basis = str(prov.get("sat_basis") or "").lower()
                if prov_basis in ("total", "effective"):
                    source_basis = prov_basis

            if req.swirr_basis in ("total", "effective"):
                source_basis = req.swirr_basis
            elif source_basis is None:
                source_basis = active_phi_basis

            swirr_s = found_series.copy()
            missing_on_phi = valid_phi_mask & swirr_s.isna()
            if missing_on_phi.any():
                if req.swirr_fallback == "constant":
                    fallback_rows = int(missing_on_phi.sum())
                    swirr_s.loc[missing_on_phi] = fallback_const
                    notes.append(
                        f"Filled {fallback_rows} null {curve_used} row(s) with fallback Swirr={fallback_const:.3f}."
                    )
                else:
                    notes.append(
                        f"{int(missing_on_phi.sum())} valid porosity row(s) have null {curve_used} (left null)."
                    )
    else:
        swirr_s = pd.Series(fallback_const, index=df.index, dtype=float)
        source_basis = (
            req.swirr_basis
            if req.swirr_basis in ("total", "effective")
            else active_phi_basis
        )

    # Convert Swirr basis if explicitly/provenance mismatched with active porosity basis
    basis_converted = False
    if (
        source_basis in ("total", "effective")
        and source_basis != active_phi_basis
        and "PHIT" in df.columns
        and "PHIE" in df.columns
    ):
        pt_s = pd.to_numeric(df["PHIT"], errors="coerce")
        pe_s = pd.to_numeric(df["PHIE"], errors="coerce")
        if pt_s.notna().any() and pe_s.notna().any():
            converted = convert_swirr_basis(
                swirr_s.to_numpy(dtype=float),
                pt_s.to_numpy(dtype=float),
                pe_s.to_numpy(dtype=float),
                from_basis=source_basis,
                to_basis=active_phi_basis,
                swirr_min=s_min,
                swirr_max=s_max,
            )
            swirr_s = pd.Series(
                np.asarray(converted, dtype=float), index=df.index, dtype=float
            )
            basis_converted = True
            notes.append(
                f"Converted Swirr from {source_basis} to {active_phi_basis} basis to match {active_phi_col}."
            )

    # Enforce physical clay-bound water floor (Swirr_t >= SWB = 1 - PHIE/PHIT) in total-porosity basis
    # so shaly intervals / pure shales never get unrealistically low Swirr and inflated permeability.
    if (
        req.enforce_swb_floor
        and active_phi_basis == "total"
        and not use_ts
        and "PHIT" in df.columns
        and "PHIE" in df.columns
    ):
        pt_f = pd.to_numeric(df["PHIT"], errors="coerce")
        pe_f = pd.to_numeric(df["PHIE"], errors="coerce")
        valid_swb = valid_phi_mask & swirr_s.notna() & (pt_f > 1e-4) & pe_f.notna()
        if valid_swb.any():
            swb_f = (
                1.0
                - pe_f[valid_swb].clip(lower=0.0, upper=pt_f[valid_swb])
                / pt_f[valid_swb]
            ).clip(0.0, s_max)
            needs_floor = swirr_s[valid_swb] < (swb_f - 1e-6)
            if needs_floor.any():
                floor_idx = swb_f.index[needs_floor]
                swirr_s.loc[floor_idx] = np.clip(
                    swb_f.loc[floor_idx].to_numpy(dtype=float), s_min, s_max
                )
                swb_floored_rows = int(len(floor_idx))
                notes.append(
                    f"Enforced clay-bound water floor (Swirr_t >= SWB) on {swb_floored_rows} shaly row(s)."
                )

    if use_ts and mode_used == "curve":
        warnings.append(
            "Thomas-Stieber thin-bed mode applies bulk SWIRR curve to sand laminae (PHIT_SAND); "
            "verify SWIRR is not inflated by laminated shale bound water."
        )

    valid_sw = swirr_s[valid_phi_mask].dropna()
    covered_from_curve = (
        max(0, int(len(valid_sw)) - fallback_rows)
        if mode_used == "curve"
        else int(len(valid_sw))
    )
    coverage_pct = (
        round(100.0 * covered_from_curve / n_valid_phi, 1) if n_valid_phi > 0 else 0.0
    )

    swirr_info: Dict[str, Any] = {
        "mode_requested": mode,
        "mode_used": mode_used,
        "curve_used": curve_used,
        "source_basis": source_basis,
        "target_basis": active_phi_basis,
        "basis_converted": basis_converted,
        "circularity_risk": circularity_risk,
        "coverage_pct": coverage_pct,
        "fallback_rows": fallback_rows,
        "swb_floored_rows": swb_floored_rows,
        "min": round(float(valid_sw.min()), 4) if not valid_sw.empty else None,
        "median": round(float(valid_sw.median()), 4) if not valid_sw.empty else None,
        "max": round(float(valid_sw.max()), 4) if not valid_sw.empty else None,
        "warnings": warnings,
        "notes": notes,
    }
    return swirr_s, swirr_info


def _resolve_choo_grain_radius(
    project_id: int,
    well_name: str,
    df: pd.DataFrame,
    req: WorkspacePermeabilityRequest,
) -> Tuple[Optional[pd.Series], Optional[Dict[str, Any]]]:
    """Resolve Choo (2010) grain radius r_g [nm] per row, or (None, None) for constant-A mode."""
    source = str(req.choo_prefactor_source or "A")
    if source == "A":
        return None, None
    rg_const_nm = float(req.rg_um) * 1000.0
    if source == "rg_constant":
        rg_s = pd.Series(rg_const_nm, index=df.index, dtype=float)
        a_md = choo_prefactor_from_grain_radius(rg_const_nm)
        return rg_s, {
            "source": "rg_constant",
            "rg_um_p10": float(req.rg_um),
            "rg_um_p50": float(req.rg_um),
            "rg_um_p90": float(req.rg_um),
            "a_md_p50": round(a_md, 1),
        }

    curve = str(req.rg_curve or "").strip()
    if not curve:
        raise ValueError(
            "Select a grain-size curve (rg_curve) for Choo prefactor source 'rg_curve'."
        )
    col = next((c for c in df.columns if str(c).upper() == curve.upper()), None)
    if col is None:
        raise ValueError(f"Grain-size curve '{curve}' not found in well data.")
    _, stored_units = _load_well_depth_and_curve_units(project_id, well_name)
    stored_unit = _effective_stored_unit(stored_units.get(curve.upper(), ""))
    unit_used = stored_unit or str(req.rg_curve_unit or "").strip()
    if not unit_used:
        raise ValueError(
            f"Grain-size curve '{curve}' has no stored unit; declare rg_curve_unit (um, nm or mm)."
        )
    rg_nm = grain_radius_to_nm(
        pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float),
        unit_used,
        is_diameter=bool(req.rg_curve_is_diameter),
        curve_name=curve,
    )
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(rg_nm) & (rg_nm > 0.0)
    if not ok.any():
        raise ValueError(f"Grain-size curve '{curve}' has no valid positive values.")
    fill = rg_const_nm if req.rg_fallback == "constant" else np.nan
    rg_s = pd.Series(np.where(ok, rg_nm, fill), index=df.index, dtype=float)
    rg_um_valid = rg_nm[ok] / 1000.0
    p10, p50, p90 = np.percentile(rg_um_valid, [10, 50, 90])
    return rg_s, {
        "source": "rg_curve",
        "curve": curve,
        "unit": unit_used,
        "unit_origin": "stored" if stored_unit else "declared",
        "is_diameter": bool(req.rg_curve_is_diameter),
        "fallback": req.rg_fallback,
        "coverage_pct": round(float(ok.mean()) * 100.0, 1),
        "rg_um_p10": round(float(p10), 2),
        "rg_um_p50": round(float(p50), 2),
        "rg_um_p90": round(float(p90), 2),
        "a_md_p50": round(choo_prefactor_from_grain_radius(float(p50) * 1000.0), 1),
    }
