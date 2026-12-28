"""Workspace compute submodule: saturation."""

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
    dataframe_to_records,
)
from quick_pp.app.backend.services.electrical_zones import (
    build_electrical_provenance_params,
    load_electrical_zone_map,
    resolve_electrical_params,
)
from quick_pp.app.backend.services.fluid_systems import (
    build_fluid_salinity_provenance_params,
    group_rows_by_system,
    load_fluid_system_rows,
    resolve_water_salinity_and_rw,
)
from quick_pp.app.backend.services.provenance import (
    build_scope_metadata,
    compute_qc_counts,
    record_workspace_calc_provenance,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.config import Config
from quick_pp.database import objects as db_objects
from quick_pp.porosity import estimate_shale_porosity
from quick_pp.saturation import (
    SXO_TIER_OBM,
    SXO_TIER_POUPON,
    SXO_TIER_RXO,
    archie_saturation,
    compute_bulk_volumes,
    dual_water_saturation,
    enforce_swb_floor,
    estimate_b_waxman_smits,
    estimate_flushed_zone_saturation,
    estimate_qv,
    estimate_qv_from_swb,
    estimate_qvn,
    estimate_rw_temperature_salinity,
    estimate_rwa,
    estimate_rwb,
    estimate_shale_resistivity,
    estimate_swb,
    halite_saturated_rw,
    indonesian_saturation,
    normalized_waxman_smits_saturation,
    simandoux_saturation,
    swe_from_swt,
    swt_from_swe,
    waxman_smits_saturation,
)
from quick_pp.source_rock import (
    auto_detect_shale_baseline,
    calibrate_toc_to_core,
    estimate_kerogen_volume,
    estimate_toc_passey,
    flag_source_rock,
    hood_ro_to_lom,
    passey_delta_log_r,
)

from ._badhole_helpers import _load_well_hole_sections
from ._common import (
    _apply_qc_weighted_inputs,
    _curve_summary_stats,
    _fill_series_with_imputed,
    _get_filtered_well_df,
    _merge_request_fallback_curves,
    _native_sat_basis,
    _record_well_model_config,
    _save_curves_to_well,
    _update_in_memory_well_cache,
)
from ._fluid_density_helpers import (
    _load_well_mud_gas_peaks,
    _resolve_flushed_zone_inputs,
    _synthesize_mud_gas_from_peaks,
)
from ._schemas import (
    WorkspaceSaturationRequest,
    WorkspaceSourceRockRequest,
)

router = APIRouter()
logger = logging.getLogger(__name__)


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
                "PHIE": req.phie,
                "VCLAY": req.vclay,
                "VSHALE": req.vshale,
                "PHIT_SAND": req.phit_sand,
                "VSH_LAM": req.vsh_lam,
                "VSH_DIS": req.vsh_dis,
                "VSH_STR": req.vsh_str,
                "RSAND_TS": req.rsand_ts,
            },
            fallback_only={"RT"},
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

        resolved_sat_basis = req.sat_basis or _native_sat_basis(req.method)
        has_phie = (
            "PHIE" in df.columns
            and pd.to_numeric(df["PHIE"], errors="coerce").notna().any()
        )
        if not has_phie and (
            resolved_sat_basis == "effective"
            or req.method.lower() in ("simandoux", "indonesian")
        ):
            raise ValueError(
                "PHIE curve not found in well data. Simandoux/Indonesian (and effective-basis "
                "saturation) require PHIE. Compute and save porosity first."
            )

        depth = pd.to_numeric(df["DEPTH"], errors="coerce")
        tvdss_col = next(
            (c for c in ("TVDSS", "TVD", "DEPTH") if c in df.columns), "DEPTH"
        )
        tvdss = pd.to_numeric(df[tvdss_col], errors="coerce").fillna(depth)
        rt_raw = pd.to_numeric(df[rt_col], errors="coerce")
        phit_bulk = pd.to_numeric(df["PHIT"], errors="coerce")
        if has_phie:
            phie_bulk = pd.to_numeric(df["PHIE"], errors="coerce")
            # PHIE can never exceed PHIT; keep both on one consistent pore system.
            phie_bulk = pd.concat([phie_bulk, phit_bulk], axis=1).min(
                axis=1, skipna=False
            )
        else:
            phie_bulk = pd.Series(np.nan, index=df.index, dtype=float)
        vclay_bulk = (
            pd.to_numeric(df["VCLAY"], errors="coerce")
            if "VCLAY" in df.columns
            else pd.Series(0.0, index=df.index, dtype=float)
        )
        # Lithology models store matrix-normalized mineral volumes (sum = 1.0).
        # Convert to bulk dry-clay volume fraction Vcld = Vclay_mat * (1 - PHIT)
        # to match workspace_porosity and the Waxman-Smits Qv / Juhasz Qvn definitions.
        vclay_dry_bulk = (
            vclay_bulk.clip(0.0, 1.0) * (1.0 - phit_bulk.clip(0.0, 1.0))
        ).clip(0.0, 1.0)

        phit_sand_raw = (
            pd.to_numeric(df["PHIT_SAND"], errors="coerce")
            if "PHIT_SAND" in df.columns
            else pd.Series(np.nan, index=df.index, dtype=float)
        )
        use_ts = bool(req.use_thomas_stieber) and phit_sand_raw.notna().any()
        ts_row_mask = (
            phit_sand_raw.notna()
            if use_ts
            else pd.Series(False, index=df.index, dtype=bool)
        )
        phit = phit_sand_raw.where(ts_row_mask, phit_bulk) if use_ts else phit_bulk
        vsh_lam_raw = (
            pd.to_numeric(df["VSH_LAM"], errors="coerce")
            if (use_ts and "VSH_LAM" in df.columns)
            else pd.Series(np.nan, index=df.index, dtype=float)
        )
        vsh_lam_s = (
            vsh_lam_raw.where(ts_row_mask, 0.0).fillna(0.0).clip(0.0, 0.99)
            if use_ts
            else pd.Series(0.0, index=df.index, dtype=float)
        )
        # Inside the sand lamina, dispersed clay volume fraction is V_dis_sand = VSH_DIS / (1 - VSH_LAM)
        # (wet-shale basis). Rows outside a brushed/partial TS interval fall back cleanly to bulk VCLAY.
        v_dis_sand_wet: Optional[pd.Series] = None
        if use_ts and "VSH_DIS" in df.columns:
            vsh_dis_raw = pd.to_numeric(df["VSH_DIS"], errors="coerce")
            sand_lam_frac_s = (1.0 - vsh_lam_s).clip(lower=0.02)
            v_dis_sand_wet = (vsh_dis_raw / sand_lam_frac_s).clip(0.0, 1.0)
            vclay = v_dis_sand_wet.where(ts_row_mask & vsh_dis_raw.notna(), vclay_bulk)
        else:
            vclay = vclay_bulk
        vclay_ws_dry = vclay_dry_bulk.copy()
        if (req.lithology_model or "").lower() == "vsh_bulk" and not use_ts:
            if "VSHALE" not in df:
                raise ValueError("Bulk VSHALE is required for bulk-shale saturation")
            shale_volume = pd.to_numeric(df["VSHALE"], errors="coerce")
        else:
            shale_volume = vclay
        rt_sand_raw = (
            pd.to_numeric(df["RSAND_TS"], errors="coerce")
            if (use_ts and "RSAND_TS" in df.columns)
            else pd.Series(np.nan, index=df.index, dtype=float)
        )
        rt = (
            rt_sand_raw.where(ts_row_mask & rt_sand_raw.notna(), rt_raw)
            if use_ts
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
        use_imp_sat = bool(getattr(req, "use_imputed_logs", False))
        nphi = (
            _fill_series_with_imputed(
                df, pd.to_numeric(df[nphi_col], errors="coerce"), "NPHI", use_imp_sat
            )
            if nphi_col in df.columns
            else pd.Series(np.nan, index=df.index, dtype=float)
        )
        rhob = (
            _fill_series_with_imputed(
                df, pd.to_numeric(df[rhob_col], errors="coerce"), "RHOB", use_imp_sat
            )
            if rhob_col in df.columns
            else pd.Series(np.nan, index=df.index, dtype=float)
        )

        # 1. Formation temperature profile SSOT & Rw (aligned on every depth row)
        # Prefer TVD below mudline (offshore) or TVD below ground level (onshore) for linear
        # geothermal gradient; then refine with FPT/MDT static temperatures, TEMP log, or ENV_TEMP_C.
        well_hdr_sat: Dict[str, Any] = {}
        fpt_temp_pts: List[Tuple[float, float]] = []
        try:
            with get_db() as _t_session:
                _t_proj = db_objects.Project.load(_t_session, project_id=project_id)
                if well_name in set(_t_proj.get_well_names()):
                    _t_well = _t_proj.get_well(well_name)
                    if isinstance(_t_well.header_data, dict):
                        well_hdr_sat = dict(_t_well.header_data)
                    if req.use_fpt_temp:
                        for _pt in (
                            getattr(_t_well._orm_well, "pressure_tests", []) or []
                        ):
                            t_raw = getattr(_pt, "temperature", None)
                            d_raw = getattr(_pt, "tvdss", None)
                            if d_raw is None:
                                d_raw = getattr(_pt, "depth", None)
                            if t_raw is None or d_raw is None:
                                continue
                            try:
                                tv = float(t_raw)
                                dv = float(d_raw)
                            except (TypeError, ValueError):
                                continue
                            if not (np.isfinite(tv) and np.isfinite(dv) and tv > 0):
                                continue
                            t_uom = str(
                                getattr(_pt, "temperature_uom", "") or ""
                            ).lower()
                            if "f" in t_uom and "c" not in t_uom:
                                tv = (tv - 32.0) * 5.0 / 9.0
                            if 5.0 <= tv <= 260.0:
                                fpt_temp_pts.append((dv, tv))
        except Exception:
            well_hdr_sat = {}
            fpt_temp_pts = []

        def _hdr_float(*keys: str) -> Optional[float]:
            for k in keys:
                v = well_hdr_sat.get(k)
                if v is None:
                    continue
                try:
                    fv = float(v)
                    if np.isfinite(fv):
                        return fv
                except (TypeError, ValueError):
                    continue
            return None

        water_depth_m = _hdr_float("water_depth", "WATER_DEPTH", "wd", "WD")
        df_elev_m = _hdr_float(
            "df_elevation", "DF_ELEVATION", "kb", "KB", "ekb", "EKB", "dfe", "DFE"
        )
        gl_elev_m = _hdr_float("gl_elevation", "GL_ELEVATION", "gl", "GL", "egl", "EGL")

        tvd_base_col = next(
            (c for c in ("TVD", "TVDSS", "DEPTH") if c in df.columns), "DEPTH"
        )
        tvd_base_arr = (
            pd.to_numeric(df[tvd_base_col], errors="coerce")
            .fillna(depth)
            .to_numpy(dtype=float)
        )
        tvdss_arr = tvdss.to_numpy(dtype=float)

        if water_depth_m is not None and water_depth_m > 0.0 and "TVDSS" in df.columns:
            # Offshore: reference geothermal gradient below seabed (mudline)
            tvd_geoth_arr = np.maximum(tvdss_arr - water_depth_m, 0.0)
            temp_source = "linear_tvd_bml"
            fpt_offset = water_depth_m
        elif (
            df_elev_m is not None
            and gl_elev_m is not None
            and df_elev_m >= gl_elev_m
            and "TVD" in df.columns
        ):
            # Onshore: reference geothermal gradient below ground level
            gl_gap = max(df_elev_m - gl_elev_m, 0.0)
            tvd_geoth_arr = np.maximum(tvd_base_arr - gl_gap, 0.0)
            temp_source = "linear_tvd_gl"
            fpt_offset = 0.0
        else:
            tvd_geoth_arr = np.maximum(tvdss_arr, 0.0)
            temp_source = "linear_tvd"
            fpt_offset = 0.0

        surf_temp_c = (
            (float(req.surface_temp) - 32.0) * 5.0 / 9.0
            if req.meas_system.lower() == "imperial"
            else float(req.surface_temp)
        )
        if req.meas_system.lower() == "imperial":
            # Convert TVD (m) to kft, compute T in °F, then convert to °C for Bateman-Konen/Juhasz formulas
            tvd_kft = tvd_geoth_arr * 3.28084 / 1000.0
            temp_f = float(req.surface_temp) + float(req.temp_gradient) * tvd_kft
            temp_grad_arr = np.clip((temp_f - 32.0) * 5.0 / 9.0, 5.0, 250.0)
        else:
            temp_grad_arr = np.clip(
                float(req.surface_temp)
                + float(req.temp_gradient) * (tvd_geoth_arr / 1000.0),
                5.0,
                250.0,
            )

        # Calibrate to FPT/MDT static temperatures when present (more accurate than uncorrected BHT)
        if req.use_fpt_temp and fpt_temp_pts:
            fpt_z = np.maximum(
                np.array([p[0] - fpt_offset for p in fpt_temp_pts], dtype=float), 0.0
            )
            fpt_t = np.array([p[1] for p in fpt_temp_pts], dtype=float)
            if len(fpt_z) >= 2 and float(np.ptp(fpt_z)) >= 50.0:
                slope_c_m, intercept_c = np.polyfit(fpt_z, fpt_t, 1)
                if 0.005 <= slope_c_m <= 0.12:
                    temp_grad_arr = np.clip(
                        intercept_c + slope_c_m * tvd_geoth_arr, 5.0, 250.0
                    )
                    temp_source = "fpt_static_temp"
            elif float(np.nanmedian(fpt_z)) > 50.0:
                med_z = float(np.nanmedian(fpt_z))
                med_t = float(np.nanmedian(fpt_t))
                eff_grad = (med_t - surf_temp_c) / med_z
                if 0.005 <= eff_grad <= 0.12:
                    temp_grad_arr = np.clip(
                        surf_temp_c + eff_grad * tvd_geoth_arr, 5.0, 250.0
                    )
                    temp_source = "fpt_static_temp"

        # Measured borehole/formation temperature log (lower precedence than ENV_TEMP_C)
        for _tcol in ("TEMP", "TEMPERATURE"):
            if (
                _tcol in df.columns
                and pd.to_numeric(df[_tcol], errors="coerce").notna().any()
            ):
                log_t_arr = pd.to_numeric(df[_tcol], errors="coerce").to_numpy(
                    dtype=float
                )
                if np.isfinite(log_t_arr).any():
                    temp_grad_arr = np.where(
                        np.isfinite(log_t_arr),
                        np.clip(log_t_arr, 2.0, 250.0),
                        temp_grad_arr,
                    )
                    temp_source = f"curve:{_tcol}"
                    break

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
            temp_source = "env_temp_c"

        salinity_default = max(float(req.water_salinity), 100.0)
        fluid_fallback_mode = str(
            getattr(req, "fluid_fallback_mode", "default") or "default"
        ).lower()
        fs_rows_sat = None
        fluid_salinity_meta: Optional[Dict[str, Any]] = None
        if req.use_fluid_systems:
            fs_rows_sat = load_fluid_system_rows(project_id, df)
            sal_arr, rw_salinity_arr, _, fluid_salinity_meta = (
                resolve_water_salinity_and_rw(
                    fs_rows_sat,
                    temp_grad_arr,
                    default_salinity=salinity_default,
                    fallback_mode=fluid_fallback_mode,
                )
            )
            if fluid_salinity_meta is not None and "ZONES" in df.columns:
                untagged_mask = np.asarray(fs_rows_sat.keys == "", dtype=bool)
                if not untagged_mask.all():
                    # Also count rows whose pressure_system lacked both salinity and rw_ref
                    has_fs_w = (
                        np.isfinite(fs_rows_sat.values["rw_ref"])
                        & (fs_rows_sat.values["rw_ref"] > 0.0)
                    ) | (
                        np.isfinite(fs_rows_sat.values["formation_water_salinity_ppm"])
                        & (fs_rows_sat.values["formation_water_salinity_ppm"] > 0.0)
                    )
                    unmatched_mask = ~has_fs_w
                    if unmatched_mask.any():
                        z_unmatched = (
                            df.loc[unmatched_mask, "ZONES"]
                            .dropna()
                            .astype(str)
                            .str.strip()
                        )
                        z_list = list(
                            dict.fromkeys(
                                z
                                for z in z_unmatched.tolist()
                                if z and z.lower() != "nan"
                            )
                        )
                        fluid_salinity_meta["untagged_zones"] = z_list
        else:
            sal_arr = np.full(len(df), salinity_default, dtype=float)
            rw_salinity_arr = np.asarray(
                estimate_rw_temperature_salinity(temp_grad_arr, sal_arr),
                dtype=float,
            ).ravel()
        # Median scalar for legacy summary metadata
        salinity_ppm = (
            float(np.nanmedian(sal_arr)) if len(sal_arr) else salinity_default
        )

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
        sal_s = pd.Series(sal_arr, index=df.index, dtype=float)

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
                rhom_ref = (
                    pd.to_numeric(df["RHOM"], errors="coerce").fillna(2.65)
                    if "RHOM" in df.columns
                    else pd.Series(2.65, index=df.index, dtype=float)
                )
                phid_approx = (rhom_ref[nd_mask] - rhob[nd_mask]) / (
                    (rhom_ref[nd_mask] - 1.0).clip(lower=0.5)
                )
                phit_sh_s.loc[nd_mask] = np.asarray(
                    estimate_shale_porosity(
                        nphi[nd_mask].to_numpy(dtype=float),
                        phid_approx.to_numpy(dtype=float),
                        vshale=vclay_bulk[nd_mask].to_numpy(dtype=float),
                        rho_dry_clay=float(req.rho_dry_clay),
                    ),
                    dtype=float,
                ).ravel()

        # Convert dry-clay bulk volume V_cl,dry to wet-shale equivalent V_sh,wet = V_cl,dry / (1 - PHIT_SH)
        # so clay-bound water V_cbw = V_sh,wet * PHIT_SH yields PHIE = 0 and SWB = Qvn = 1 in pure clay shale.
        one_minus_phish = (1.0 - phit_sh_s.clip(0.0, 0.80)).clip(lower=0.20)
        vclay_bulk_wet = (vclay_dry_bulk / one_minus_phish).clip(0.0, 1.0)
        if use_ts and v_dis_sand_wet is not None:
            ts_dis_mask = ts_row_mask & v_dis_sand_wet.notna()
            # v_dis_sand_wet is already wet-shale fraction inside the sand lamina;
            # convert to dry-clay bulk volume for CEC/Waxman-Smits without double-dividing.
            vclay_ws_wet = v_dis_sand_wet.where(ts_dis_mask, vclay_bulk_wet).clip(
                0.0, 1.0
            )
            vclay_ws_dry = (
                (v_dis_sand_wet * one_minus_phish)
                .where(ts_dis_mask, vclay_dry_bulk)
                .clip(0.0, 1.0)
            )
        else:
            vclay_ws_wet = (vclay_ws_dry / one_minus_phish).clip(0.0, 1.0)

        # Effective porosity on the same basis as `phit` (sand-lamina level under Thomas-Stieber,
        # bulk otherwise). Simandoux and Indonesian are formulated on PHIE and return SWE natively.
        if use_ts:
            phie_ts_lam = (phit - vclay_ws_wet * phit_sh_s).clip(lower=0.0)
            phie_ts_lam = pd.concat([phie_ts_lam, phit], axis=1).min(
                axis=1, skipna=False
            )
            phie_eval = phie_ts_lam.where(ts_row_mask, phie_bulk)
        else:
            phie_eval = phie_bulk

        # Dual Water depth-varying SWB(z) computed before Qv so qv_method='dual_water' can derive Qv = Swb / vQ
        swb_mode = str(getattr(req, "swb_mode", "phie_phit") or "phie_phit").lower()
        rwb_mode = str(getattr(req, "rwb_mode", "shale") or "shale").lower()

        if swb_mode == "constant":
            swb_eval_s = pd.Series(
                float(np.clip(req.swb, 0.0, 1.0)), index=df.index, dtype=float
            )
            swb_bulk_s = swb_eval_s.copy()
        elif swb_mode == "vsh_phish":
            swb_eval_s = pd.Series(
                estimate_swb(
                    phit.to_numpy(dtype=float),
                    vclay_ws_wet.to_numpy(dtype=float),
                    phit_sh_s.to_numpy(dtype=float),
                ),
                index=df.index,
                dtype=float,
            )
            swb_bulk_s = (
                pd.Series(
                    estimate_swb(
                        phit_bulk.to_numpy(dtype=float),
                        vclay_bulk_wet.to_numpy(dtype=float),
                        phit_sh_s.to_numpy(dtype=float),
                    ),
                    index=df.index,
                    dtype=float,
                )
                if use_ts
                else swb_eval_s.copy()
            )
        else:
            # Default 'phie_phit': exact clay-bound water fraction 1 - PHIE / PHIT
            swb_eval_s = (1.0 - phie_eval / phit.where(phit > 1e-6)).clip(0.0, 1.0)
            fallback_eval_swb = pd.Series(
                estimate_swb(
                    phit.to_numpy(dtype=float),
                    vclay_ws_wet.to_numpy(dtype=float),
                    phit_sh_s.to_numpy(dtype=float),
                ),
                index=df.index,
                dtype=float,
            )
            swb_eval_s = swb_eval_s.where(swb_eval_s.notna(), fallback_eval_swb)
            swb_bulk_s = (
                (1.0 - phie_bulk / phit_bulk.where(phit_bulk > 1e-6)).clip(0.0, 1.0)
                if use_ts
                else swb_eval_s.copy()
            )

        # Resolve per-row electrical rock parameters (a, m, n) from project Electrical Zones
        # and/or continuous m(phi) / dual-porosity sonic models (Nugent, Lucia VPR, Rasmus).
        phis_arr_sat: Optional[np.ndarray] = None
        for _scol in ("PHIS", "PHI_SONIC", "PHISONIC", "SPOR"):
            if (
                _scol in df.columns
                and pd.to_numeric(df[_scol], errors="coerce").notna().any()
            ):
                phis_arr_sat = pd.to_numeric(df[_scol], errors="coerce").to_numpy(
                    dtype=float
                )
                break
        phi_vug_arr_sat: Optional[np.ndarray] = None
        for _vcol in ("PHI_VUG", "PHI_SEC", "PHIS_SEC", "SPI", "VUG_POR"):
            if (
                _vcol in df.columns
                and pd.to_numeric(df[_vcol], errors="coerce").notna().any()
            ):
                phi_vug_arr_sat = pd.to_numeric(df[_vcol], errors="coerce").to_numpy(
                    dtype=float
                )
                break
        m_ext_curve_arr: Optional[np.ndarray] = None
        m_curve_candidates: List[str] = []
        if req.m_curve and str(req.m_curve).strip():
            m_curve_candidates.append(str(req.m_curve).strip())
        m_curve_candidates.extend(["M_LOG", "M_DIEL", "M_NMR", "M_EXT"])
        for _mcol in m_curve_candidates:
            if (
                _mcol in df.columns
                and pd.to_numeric(df[_mcol], errors="coerce").notna().any()
            ):
                m_ext_curve_arr = pd.to_numeric(df[_mcol], errors="coerce").to_numpy(
                    dtype=float
                )
                break

        ez_map_sat = (
            load_electrical_zone_map(project_id)
            if getattr(req, "use_zone_electrical", True)
            else {}
        )
        elec_fb_mode = (
            str(getattr(req, "electrical_fallback_mode", "auto") or "auto")
            .strip()
            .lower()
        )
        elec_resolved = resolve_electrical_params(
            df=df,
            zones_map=ez_map_sat,
            phit=phit.to_numpy(dtype=float),
            phie=phie_eval.to_numpy(dtype=float) if phie_eval.notna().any() else None,
            salinity_ppm=sal_arr,
            phis=phis_arr_sat,
            phi_vug=phi_vug_arr_sat,
            m_curve=m_ext_curve_arr,
            default_a=float(req.a),
            default_m=float(req.m),
            default_n=float(req.n),
            apply_continuous_m=bool(req.apply_continuous_m),
            continuous_m_model=str(req.continuous_m_model or "calibrated"),
            water_leg_slope=req.water_leg_slope,
            water_leg_intercept=req.water_leg_intercept,
            fallback_mode=elec_fb_mode,
            saturation_method=str(req.method or "archie"),
        )
        a_calc_s = pd.Series(elec_resolved["a"], index=df.index, dtype=float)
        m_calc_s = pd.Series(elec_resolved["m_phit"], index=df.index, dtype=float)
        m_calc_phie_s = pd.Series(elec_resolved["m_phie"], index=df.index, dtype=float)
        n_calc_s = pd.Series(elec_resolved["n"], index=df.index, dtype=float)
        zone_electrical_meta: Optional[Dict[str, Any]] = elec_resolved["meta"]
        elec_warnings: List[str] = list(elec_resolved["warnings"])
        unit_a_enforced_zones: List[str] = list(elec_resolved["unit_a_enforced_zones"])

        # Dual Water depth-varying RWB(z) computed before Qv so qv_method='dual_water' can
        # match Dual Water excess clay conductivity exactly: B*Qv = Swb*(1/Rwb - 1/Rw).
        m_dw_full = m_calc_s
        # Exclude coal seams and flagged organic source rocks from baseline Rsh(z) trend
        rsh_excl_mask = phit_bulk.notna() & (phit_bulk <= 0.0)
        if "COAL_FLAG" in df.columns:
            rsh_excl_mask = rsh_excl_mask | (
                pd.to_numeric(df["COAL_FLAG"], errors="coerce").fillna(0.0) >= 0.5
            )
        if "VCOAL" in df.columns:
            rsh_excl_mask = rsh_excl_mask | (
                pd.to_numeric(df["VCOAL"], errors="coerce").fillna(0.0) >= 0.5
            )
        if "SOURCE_ROCK_FLAG" in df.columns:
            rsh_excl_mask = rsh_excl_mask | (
                pd.to_numeric(df["SOURCE_ROCK_FLAG"], errors="coerce").fillna(0.0)
                >= 0.5
            )
        rsh_trend_s = pd.Series(float(req.rsh), index=df.index, dtype=float)
        if rwb_mode == "constant":
            rwb_s = pd.Series(max(float(req.rwb), 1e-4), index=df.index, dtype=float)
        elif rwb_mode == "clavier_temp":
            rwb_s = pd.Series(
                estimate_rwb(method="clavier_temp", temp_c=temp_grad_arr),
                index=df.index,
                dtype=float,
            )
        elif rwb_mode == "shale_trend":
            # Depth-varying Rsh(z) paired with PHIT_SH(z) on pure-shale beds so Rwb(z)
            # stays physically consistent across compaction trends.
            vsh_for_rsh = (
                shale_volume.to_numpy(dtype=float)
                if shale_volume.notna().any()
                else vclay_bulk.to_numpy(dtype=float)
            )
            rsh_trend_arr = np.asarray(
                estimate_shale_resistivity(
                    rt=rt_raw.to_numpy(dtype=float),
                    vshale=vsh_for_rsh,
                    exclude_mask=rsh_excl_mask.to_numpy(dtype=bool),
                    fallback_rsh=float(req.rsh),
                ),
                dtype=float,
            ).ravel()
            rsh_trend_s = pd.Series(rsh_trend_arr, index=df.index, dtype=float)
            rwb_s = pd.Series(
                estimate_rwb(
                    method="shale_trend",
                    phit_sh=phit_sh_s.to_numpy(dtype=float),
                    rsh=rsh_trend_arr,
                    a=a_calc_s.to_numpy(dtype=float),
                    m=m_dw_full.to_numpy(dtype=float),
                ),
                index=df.index,
                dtype=float,
            )
        else:
            # Default 'shale': Rwb = PHIT_SH^m * Rsh / a
            rwb_s = pd.Series(
                estimate_rwb(
                    method="shale",
                    phit_sh=phit_sh_s.to_numpy(dtype=float),
                    rsh=float(req.rsh),
                    a=a_calc_s.to_numpy(dtype=float),
                    m=m_dw_full.to_numpy(dtype=float),
                ),
                index=df.index,
                dtype=float,
            )

        qvn_s = pd.Series(np.nan, index=df.index, dtype=float)
        qv_method_norm = str(req.qv_method or "cec").strip().lower()
        if qv_method_norm == "qvn":
            qvn_mask = (
                vclay_ws_wet.notna()
                & phit.notna()
                & phit_sh_s.notna()
                & (phit > 0)
                & (phit_sh_s > 0)
            )
            if qvn_mask.any():
                qvn_s.loc[qvn_mask] = np.clip(
                    np.asarray(
                        estimate_qvn(
                            vclay_ws_wet[qvn_mask].to_numpy(dtype=float),
                            phit[qvn_mask].to_numpy(dtype=float),
                            phit_sh_s[qvn_mask].to_numpy(dtype=float),
                        ),
                        dtype=float,
                    ).ravel(),
                    0.0,
                    1.0,
                )
        elif qv_method_norm == "dual_water":
            # Exact Dual-Water <-> Waxman-Smits excess conductivity equivalence:
            # Qv = max(Swb * (1/Rwb - 1/Rw) / B, 0) — honors calibrated Rwb/Rw/B and yields
            # realistic clay-mineralogy-matched Qv with exact closure against Dual Water.
            dw_qv_mask = (
                swb_eval_s.notna()
                & rwb_s.notna()
                & rw_s.notna()
                & b_s.notna()
                & phit.notna()
                & (phit > 0)
            )
            if dw_qv_mask.any():
                qvn_s.loc[dw_qv_mask] = np.asarray(
                    estimate_qv_from_swb(
                        swb_eval_s[dw_qv_mask].to_numpy(dtype=float),
                        rwb=rwb_s[dw_qv_mask].to_numpy(dtype=float),
                        rw=rw_s[dw_qv_mask].to_numpy(dtype=float),
                        b_ws=b_s[dw_qv_mask].to_numpy(dtype=float),
                        salinity_ppm=sal_arr[dw_qv_mask.to_numpy(dtype=bool)],
                    ),
                    dtype=float,
                ).ravel()
        elif qv_method_norm in {"cec", "crossplot"}:
            # Crossplot mode supplies its calibrated effective CEC through cec_clay.
            # Standard CEC Qv uses dry-clay bulk volume Vcld = Vclay_mat * (1 - PHIT).
            qv_mask = vclay_ws_dry.notna() & phit.notna() & (phit > 0)
            if qv_mask.any():
                qvn_s.loc[qv_mask] = np.asarray(
                    estimate_qv(
                        vclay_ws_dry[qv_mask].to_numpy(dtype=float),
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
            swt_a = archie_saturation(
                rt[archie_mask].to_numpy(dtype=float),
                rw_s[archie_mask].to_numpy(dtype=float),
                phit[archie_mask].to_numpy(dtype=float),
                a_calc_s[archie_mask].to_numpy(dtype=float),
                m_calc_s[archie_mask].to_numpy(dtype=float),
                n_calc_s[archie_mask].to_numpy(dtype=float),
            )
            swt_archie_s.loc[archie_mask] = np.clip(
                np.asarray(swt_a, dtype=float).ravel(), 0.0, 1.0
            )

        # 4. Waxman-Smits SWT (strictly depth-aligned)
        m_star_s = pd.Series(np.nan, index=df.index, dtype=float)
        ws_mask = archie_mask & qvn_s.notna() & b_s.notna() & vclay_ws_dry.notna()
        if req.qv_method.lower() == "qvn":
            ws_mask = ws_mask & phit_sh_s.notna() & (phit_sh_s > 0)
        swt_ws_s = pd.Series(np.nan, index=df.index, dtype=float)
        if ws_mask.any():
            phi_ws = phit[ws_mask].to_numpy(dtype=float)
            rw_ws = rw_s[ws_mask].to_numpy(dtype=float)
            qv_ws = qvn_s[ws_mask].to_numpy(dtype=float)
            b_ws = b_s[ws_mask].to_numpy(dtype=float)
            vclay_ws_arr = vclay_ws_dry[ws_mask].to_numpy(dtype=float)
            a_ws_arr = np.maximum(a_calc_s[ws_mask].to_numpy(dtype=float), 1e-4)
            m_base_ws = m_calc_s[ws_mask].to_numpy(dtype=float)
            n_ws_arr = n_calc_s[ws_mask].to_numpy(dtype=float)
            if float(req.m_slope) != 0.0 or req.b_intercept is not None:
                vcl_over_phi = vclay_ws_arr / phi_ws
                base_m = (
                    float(req.b_intercept) if req.b_intercept is not None else m_base_ws
                )
                m_star_arr = np.clip(
                    float(req.m_slope) * vcl_over_phi + base_m, 1.0, 4.0
                )
            else:
                # Clean-rock cementation exponent m (scalar, per-zone, or continuous m(phi)) is
                # used directly as intrinsic m* so Waxman-Smits applies clay conductivity rather
                # than cancelling (1 + B*Qv*Rw) at Sw = 1.
                m_star_arr = np.clip(m_base_ws, 1.0, 4.0)
            m_star_s.loc[ws_mask] = m_star_arr
            if qv_method_norm == "qvn":
                # Dimensionless Juhasz Qvn uses wet-shale equivalent volume V_sh,wet so pure
                # clay shale yields Qvn = 1.0 and Normalized Waxman-Smits yields Swt = 1.0.
                swt_w = normalized_waxman_smits_saturation(
                    rt[ws_mask].to_numpy(dtype=float),
                    rw_ws,
                    phi_ws,
                    vshale=vclay_ws_wet[ws_mask].to_numpy(dtype=float),
                    phit_shale=phit_sh_s[ws_mask].to_numpy(dtype=float),
                    rt_shale=float(req.rsh),
                    a=a_ws_arr,
                    m=m_star_arr,
                    n=n_ws_arr,
                )
            else:
                swt_w = waxman_smits_saturation(
                    rt[ws_mask].to_numpy(dtype=float),
                    rw_ws,
                    phi_ws,
                    qv_ws,
                    b_ws,
                    m=m_star_arr,
                    n=n_ws_arr,
                    a=a_ws_arr,
                )
            swt_ws_s.loc[ws_mask] = np.clip(
                np.asarray(swt_w, dtype=float).ravel(), 0.0, 1.0
            )

        # Simandoux and Indonesian are written on effective porosity: they are evaluated on PHIE
        # (natively returning SWE) and mapped to SWT on the PHIT basis so HCPV is preserved.
        shale_mask_all = archie_mask & shale_volume.notna() & phie_eval.notna()
        shale_mask = shale_mask_all & (phie_eval > 0)
        swt_simandoux_s = pd.Series(np.nan, index=df.index, dtype=float)
        if shale_mask.any():
            swe_simandoux = simandoux_saturation(
                rt[shale_mask].to_numpy(dtype=float),
                rw_s[shale_mask].to_numpy(dtype=float),
                phie_eval[shale_mask].to_numpy(dtype=float),
                shale_volume[shale_mask].clip(0.0, 1.0).to_numpy(dtype=float),
                float(req.rsh),
                a_calc_s[shale_mask].to_numpy(dtype=float),
                m_calc_phie_s[shale_mask].to_numpy(dtype=float),
                n=n_calc_s[shale_mask].to_numpy(dtype=float),
                variant=getattr(req, "simandoux_variant", "original"),
            )
            swe_simandoux = np.clip(
                np.asarray(swe_simandoux, dtype=float).ravel(), 0.0, 1.0
            )
            swt_simandoux_s.loc[shale_mask] = swt_from_swe(
                swe_simandoux,
                phit[shale_mask].to_numpy(dtype=float),
                phie_eval[shale_mask].to_numpy(dtype=float),
            )
        # No effective pore space (PHIE = 0, all pore volume is clay-bound): fully water-wet.
        swt_simandoux_s.loc[shale_mask_all & ~shale_mask] = 1.0

        indonesian_mask_all = (
            rt.notna()
            & (rt > 0)
            & rw_s.notna()
            & (rw_s > 0)
            & phit.notna()
            & (phit > 0)
            & shale_volume.notna()
            & phie_eval.notna()
        )
        indonesian_mask = indonesian_mask_all & (phie_eval > 0)
        swt_indonesian_s = pd.Series(np.nan, index=df.index, dtype=float)
        if indonesian_mask.any():
            swe_indonesian = indonesian_saturation(
                rt[indonesian_mask].to_numpy(dtype=float),
                rw_s[indonesian_mask].to_numpy(dtype=float),
                phie_eval[indonesian_mask].to_numpy(dtype=float),
                shale_volume[indonesian_mask].clip(0.0, 1.0).to_numpy(dtype=float),
                np.full(int(indonesian_mask.sum()), float(req.rsh), dtype=float),
                a_calc_s[indonesian_mask].to_numpy(dtype=float),
                m_calc_phie_s[indonesian_mask].to_numpy(dtype=float),
                n_calc_s[indonesian_mask].to_numpy(dtype=float),
            )
            swe_indonesian = np.clip(
                np.asarray(swe_indonesian, dtype=float).ravel(), 0.0, 1.0
            )
            swt_indonesian_s.loc[indonesian_mask] = swt_from_swe(
                swe_indonesian,
                phit[indonesian_mask].to_numpy(dtype=float),
                phie_eval[indonesian_mask].to_numpy(dtype=float),
            )
        swt_indonesian_s.loc[indonesian_mask_all & ~indonesian_mask] = 1.0

        # Dual Water SWT (using SWB(z) and RWB(z) computed above)
        dual_water_mask = (
            archie_mask & phit.notna() & swb_eval_s.notna() & rwb_s.notna()
        )
        swt_dual_water_s = pd.Series(np.nan, index=df.index, dtype=float)
        if dual_water_mask.any():
            swt_dual_water = dual_water_saturation(
                rt[dual_water_mask].to_numpy(dtype=float),
                rw_s[dual_water_mask].to_numpy(dtype=float),
                phit[dual_water_mask].to_numpy(dtype=float),
                a_calc_s[dual_water_mask].to_numpy(dtype=float),
                m_calc_s[dual_water_mask].to_numpy(dtype=float),
                n_calc_s[dual_water_mask].to_numpy(dtype=float),
                swb_eval_s[dual_water_mask].to_numpy(dtype=float),
                rwb_s[dual_water_mask].to_numpy(dtype=float),
            )
            swt_dual_water_s.loc[dual_water_mask] = np.clip(
                np.asarray(swt_dual_water, dtype=float).ravel(), 0.0, 1.0
            )

        coal_or_zero_phi = phit_bulk.notna() & (phit_bulk <= 0.0)
        if "COAL_FLAG" in df.columns:
            coal_or_zero_phi = coal_or_zero_phi | (
                pd.to_numeric(df["COAL_FLAG"], errors="coerce").fillna(0.0) >= 0.5
            )
        if "VCOAL" in df.columns:
            coal_or_zero_phi = coal_or_zero_phi | (
                pd.to_numeric(df["VCOAL"], errors="coerce").fillna(0.0) >= 0.5
            )
        if coal_or_zero_phi.any():
            m_calc_s.loc[coal_or_zero_phi] = np.nan
            m_calc_phie_s.loc[coal_or_zero_phi] = np.nan
            m_star_s.loc[coal_or_zero_phi] = np.nan
            n_calc_s.loc[coal_or_zero_phi] = np.nan
            a_calc_s.loc[coal_or_zero_phi] = np.nan
            swt_archie_s.loc[coal_or_zero_phi] = 1.0
            swt_ws_s.loc[coal_or_zero_phi] = 1.0
            swt_simandoux_s.loc[coal_or_zero_phi] = 1.0
            swt_indonesian_s.loc[coal_or_zero_phi] = 1.0
            swt_dual_water_s.loc[coal_or_zero_phi] = 1.0

        if use_ts:
            # Map sand-lamina water saturation Sw_sand back to bulk SWT so bulk HCPV = PHIT_bulk * (1 - SWT)
            # equals thin-bed sand HCPV = (1 - VSH_LAM) * PHIT_SAND * (1 - Sw_sand).
            # Restrict strictly to rows where Thomas-Stieber was evaluated (ts_row_mask).
            sand_frac = (1.0 - vsh_lam_s).clip(0.0, 1.0)
            denom_phi = phit_bulk.clip(lower=1e-4)
            for sw_series in (
                swt_archie_s,
                swt_ws_s,
                swt_simandoux_s,
                swt_indonesian_s,
                swt_dual_water_s,
            ):
                valid_sw = (
                    ts_row_mask
                    & sw_series.notna()
                    & phit_bulk.notna()
                    & (phit_bulk > 1e-4)
                )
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
        n_swb_floored = 0
        if req.enforce_swb_floor and has_phie:
            phit_np = phit_bulk.to_numpy(dtype=float)
            phie_np = phie_bulk.to_numpy(dtype=float)
            raw_primary = saturation_curves[req.method.lower()].to_numpy(dtype=float)
            floored_primary = enforce_swb_floor(raw_primary, phit_np, phie_np)
            n_swb_floored = int(
                np.sum(
                    np.isfinite(raw_primary)
                    & np.isfinite(floored_primary)
                    & (floored_primary > raw_primary + 1e-6)
                )
            )
            for key, ser in saturation_curves.items():
                saturation_curves[key] = pd.Series(
                    enforce_swb_floor(ser.to_numpy(dtype=float), phit_np, phie_np),
                    index=df.index,
                    dtype=float,
                )
            swt_archie_s = saturation_curves["archie"]
            swt_ws_s = saturation_curves["waxman_smits"]
            swt_simandoux_s = saturation_curves["simandoux"]
            swt_indonesian_s = saturation_curves["indonesian"]
            swt_dual_water_s = saturation_curves["dual_water"]

        primary_swt = saturation_curves[req.method.lower()]
        # Every model is also reported on the effective basis. HCPV = PHIT*(1-SWT) = PHIE*(1-SWE)
        # always holds, so SWB (clay-bound water) comes from the PHIE/PHIT curves, not from the
        # Dual Water `swb` parameter.
        swe_curves = {
            key: pd.Series(
                swe_from_swt(
                    ser.to_numpy(dtype=float),
                    phit_bulk.to_numpy(dtype=float),
                    phie_bulk.to_numpy(dtype=float),
                ),
                index=df.index,
                dtype=float,
            )
            for key, ser in saturation_curves.items()
        }
        primary_swe = swe_curves[req.method.lower()]
        effective_basis = resolved_sat_basis == "effective"
        sat_warnings: List[str] = []
        if n_swb_floored > 0:
            sat_warnings.append(
                f"Enforced physical clay-bound water floor (SWT >= SWB) on {n_swb_floored} shaly sample(s) "
                "so hydrocarbons do not displace immobile clay-bound water and HCPV is conserved across Total and Effective bases."
            )
        if unit_a_enforced_zones:
            sat_warnings.append(
                f"Unit-a continuous m(phi) model enforced a = 1.0 on {', '.join(unit_a_enforced_zones)} "
                "to avoid double-counting tortuosity."
            )
        for _ew in elec_warnings:
            sat_warnings.append(_ew)
        if req.method.lower() == "dual_water":
            swb_phie_curve = (1.0 - phie_bulk / phit_bulk.where(phit_bulk > 1e-6)).clip(
                0.0, 1.0
            )
            swb_phie_med = (
                float(swb_phie_curve.median())
                if swb_phie_curve.notna().any()
                else float("nan")
            )
            swb_used_med = (
                float(swb_bulk_s.median()) if swb_bulk_s.notna().any() else float("nan")
            )
            if (
                swb_mode != "phie_phit"
                and np.isfinite(swb_phie_med)
                and np.isfinite(swb_used_med)
                and abs(swb_phie_med - swb_used_med) > 0.05
            ):
                sat_warnings.append(
                    f"Dual Water Swb ({swb_mode}, median {swb_used_med:.2f}) differs from the PHIE-derived "
                    f"bound-water fraction (median {swb_phie_med:.2f}). SWE uses 1 - PHIE/PHIT so that "
                    "PHIE*(1-SWE) equals PHIT*(1-SWT)."
                )
            rwb_med = float(rwb_s.median()) if rwb_s.notna().any() else float("nan")
            rw_med_val = float(rw_s.median()) if rw_s.notna().any() else float("nan")
            if (
                np.isfinite(rwb_med)
                and np.isfinite(rw_med_val)
                and rw_med_val > 0
                and rwb_med > rw_med_val * 1.05
            ):
                sat_warnings.append(
                    f"Dual Water Rwb (median {rwb_med:.3f} ohm.m) exceeds formation Rw (median {rw_med_val:.3f} ohm.m): "
                    "Dual Water will predict higher Sw than Archie in shaly beds (salinity-reversal regime). "
                    "Verify Rwb calibration or switch Rwb mode to Shale Trend / Clavier Temp."
                )
            # Physical lower-bound QC: Rwb cannot be more conductive than halite-saturated brine at T
            halite_rw_arr = np.asarray(
                halite_saturated_rw(temp_grad_arr), dtype=float
            ).ravel()
            rwb_chk = rwb_s.to_numpy(dtype=float)
            low_rwb_mask = (
                np.isfinite(rwb_chk)
                & np.isfinite(halite_rw_arr)
                & (~coal_or_zero_phi.to_numpy(dtype=bool))
                & (rwb_chk < halite_rw_arr * 0.95)
            )
            n_low_rwb = int(np.sum(low_rwb_mask))
            if n_low_rwb > 0:
                min_rwb_val = float(np.nanmin(rwb_chk[low_rwb_mask]))
                med_halite_rw = float(np.nanmedian(halite_rw_arr[low_rwb_mask]))
                sat_warnings.append(
                    f"Dual Water Rwb drops below halite-saturated brine resistivity "
                    f"(min {min_rwb_val:.4f} < {med_halite_rw:.4f} ohm.m at formation T) on {n_low_rwb} sample(s): "
                    "shales will predict artificially low SWT. Switch Rwb Source to Clavier Temp Rwb(T) or "
                    "Shale Trend Rsh(z), or raise Rsh."
                )
        n_below_swb = int(
            (
                primary_swt.notna()
                & phie_bulk.notna()
                & phit_bulk.notna()
                & (phit_bulk > 1e-6)
                & (phie_bulk > 1e-6)
                & (primary_swt < (1.0 - phie_bulk / phit_bulk) - 1e-6)
            ).sum()
        )
        if n_below_swb:
            sat_warnings.append(
                f"{n_below_swb} samples have SWT below the clay-bound water fraction (1 - PHIE/PHIT); "
                "SWE is clipped to 0 there."
            )
        # Apparent formation water resistivity QC curve Rwa = Rt * phit^m / a
        rwa_s = pd.Series(
            estimate_rwa(
                rt.to_numpy(dtype=float),
                phit.to_numpy(dtype=float),
                a=a_calc_s.to_numpy(dtype=float),
                m=m_calc_s.to_numpy(dtype=float),
            ),
            index=df.index,
            dtype=float,
        )

        # Per-pressure-system salinity / Rw / Dual-Water reversal QC
        per_system_qc: List[Dict[str, Any]] = []
        if fs_rows_sat is not None and fs_rows_sat.systems:
            qc_groups = [
                (
                    (fs_rows_sat.systems[k]["name"] if k else "Fallback (untagged)"),
                    m_arr,
                )
                for k, m_arr in group_rows_by_system(fs_rows_sat)
            ]
        else:
            qc_groups = [("Default", np.ones(len(df), dtype=bool))]

        rwb_np = rwb_s.to_numpy(dtype=float)
        rw_np = rw_s.to_numpy(dtype=float)
        rwa_np = rwa_s.to_numpy(dtype=float)
        for sys_label, g_mask in qc_groups:
            if not np.any(g_mask):
                continue
            g_sal = sal_arr[g_mask]
            g_rw = rw_np[g_mask]
            g_rwb = rwb_np[g_mask]
            g_rwa = rwa_np[g_mask]
            med_sal_g = (
                float(np.nanmedian(g_sal)) if np.isfinite(g_sal).any() else float("nan")
            )
            med_rw_g = (
                float(np.nanmedian(g_rw)) if np.isfinite(g_rw).any() else float("nan")
            )
            med_rwb_g = (
                float(np.nanmedian(g_rwb)) if np.isfinite(g_rwb).any() else float("nan")
            )
            p10_rwa_g = (
                float(np.nanpercentile(g_rwa[np.isfinite(g_rwa)], 10))
                if np.isfinite(g_rwa).any()
                else float("nan")
            )
            is_rev_g = bool(
                np.isfinite(med_rwb_g)
                and np.isfinite(med_rw_g)
                and med_rw_g > 0
                and med_rwb_g > med_rw_g * 1.05
            )
            is_low_sal_g = bool(np.isfinite(med_sal_g) and med_sal_g < 10_000.0)
            is_high_sal_g = bool(np.isfinite(med_sal_g) and med_sal_g > 260_000.0)
            per_system_qc.append(
                {
                    "system": sys_label,
                    "rows": int(np.sum(g_mask)),
                    "salinity_p50": round(med_sal_g, 1)
                    if np.isfinite(med_sal_g)
                    else None,
                    "rw_p50": round(med_rw_g, 4) if np.isfinite(med_rw_g) else None,
                    "rwb_p50": round(med_rwb_g, 4) if np.isfinite(med_rwb_g) else None,
                    "rwa_p10": round(p10_rwa_g, 4) if np.isfinite(p10_rwa_g) else None,
                    "salinity_reversal": is_rev_g,
                    "low_salinity": is_low_sal_g,
                    "above_halite_sat": is_high_sal_g,
                }
            )
            prefix = f"[{sys_label}] " if len(qc_groups) > 1 else ""
            if req.method.lower() == "dual_water" and is_rev_g and len(qc_groups) > 1:
                sat_warnings.append(
                    f"{prefix}Dual Water Rwb (P50 {med_rwb_g:.3f} ohm.m) exceeds formation Rw "
                    f"(P50 {med_rw_g:.3f} ohm.m): salinity-reversal regime in shaly beds."
                )
            if req.method.lower() == "archie" and is_low_sal_g:
                sat_warnings.append(
                    f"{prefix}Low formation water salinity ({med_sal_g:,.0f} ppm < 10,000 ppm): "
                    "clay/surface conductivity can dominate resistivity; consider Waxman-Smits or Dual Water instead of Archie."
                )
            if is_high_sal_g:
                sat_warnings.append(
                    f"{prefix}Formation water salinity ({med_sal_g:,.0f} ppm) exceeds surface halite saturation (~260,000 ppm wt); "
                    "verify units (ppm wt vs mg/L) and brine density."
                )

        if fluid_salinity_meta is not None and not use_pickett_rw:
            fb_rows_n = int(fluid_salinity_meta.get("fallback_rows") or 0)
            prop_rows_n = int(fluid_salinity_meta.get("propagated_rows") or 0)
            untagged_z = fluid_salinity_meta.get("untagged_zones") or []
            z_suffix = (
                f" in zone(s) {', '.join(untagged_z[:6])}"
                + (f" (+{len(untagged_z) - 6} more)" if len(untagged_z) > 6 else "")
                if untagged_z
                else ""
            )
            if fb_rows_n > 0:
                sat_warnings.append(
                    f"Fluid Systems left {fb_rows_n} untagged row(s){z_suffix} on Fallback Salinity "
                    f"({salinity_default:,.0f} ppm). Tag those tops with a Pressure System, adjust Fallback Salinity, "
                    "or enable salinity-only nearest propagation."
                )
            elif prop_rows_n > 0:
                sat_warnings.append(
                    f"Salinity-only nearest propagation applied to {prop_rows_n} untagged row(s){z_suffix} "
                    "(hydrocarbon PVT is not propagated across stratigraphic boundaries)."
                )

        bvw_s = phit_bulk * primary_swt

        # Crossplot helper columns (CWA vs VCLAY/PHIT)
        vcl_phi_s = pd.Series(np.nan, index=df.index, dtype=float)
        cwa_s = pd.Series(np.nan, index=df.index, dtype=float)
        if ws_mask.any():
            vcl_phi_s.loc[ws_mask] = vclay_ws_dry[ws_mask].to_numpy(dtype=float) / phit[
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
                "SWE": primary_swe,
                "PHIT": phit_bulk,
                "PHIE": phie_bulk,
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

        used_dts_corr_for_ft = False
        for col_name, cands in [
            ("DTC", ["DTC_CORR", "DTC", "DT", "DTCO", "AC"]),
            ("DTS", ["DTS_CORR", "DTS", "DTSM", "DT4S", "DTSH"]),
        ]:
            cand = next(
                (
                    c
                    for c in cands
                    if c in df.columns
                    and pd.to_numeric(df[c], errors="coerce").notna().any()
                ),
                None,
            )
            if cand:
                fluid_in_df[col_name] = pd.to_numeric(df[cand], errors="coerce")
                if col_name == "DTS" and cand == "DTS_CORR":
                    used_dts_corr_for_ft = True
        if (
            used_dts_corr_for_ft
            and (req.fluid_typing_method or "").strip().lower() == "sonic_vp_vs"
            and "DTS_CORR_FLAG" in df.columns
        ):
            dts_rep_cnt = int(
                (
                    pd.to_numeric(df["DTS_CORR_FLAG"], errors="coerce").fillna(0.0)
                    >= 0.5
                ).sum()
            )
            if dts_rep_cnt > 0:
                sat_warnings.append(
                    f"Sonic Vp/Vs fluid typing uses badhole-repaired DTS_CORR on {dts_rep_cnt} sample(s); "
                    "wet-calibrated DTC→DTS reconstruction can dampen gas Vp/Vs anomalies inside washed-out pay."
                )

        gas_aliases = {
            "TGAS": ("TGAS", "TG", "TOTGAS", "TOTAL_GAS", "GAS_TOT"),
            "C1": ("C1", "METH", "METHANE", "CH4", "GAS_C1"),
            "C2": ("C2", "ETH", "ETHANE", "C2H6", "GAS_C2"),
            "C3": ("C3", "PROP", "PROPANE", "C3H8", "GAS_C3"),
            "IC4": ("IC4", "IBUT", "IBUTANE", "I_C4", "GAS_IC4"),
            "NC4": ("NC4", "NBUT", "NBUTANE", "N_C4", "GAS_NC4"),
            "C4": ("C4", "BUT", "BUTANE", "GAS_C4"),
            "IC5": ("IC5", "IPEN", "IPENTANE", "I_C5", "GAS_IC5"),
            "NC5": ("NC5", "NPEN", "NPENTANE", "N_C5", "GAS_NC5"),
            "C5": ("C5", "PENT", "PENTANE", "GAS_C5"),
        }
        df_cols_upper = {str(c).upper(): c for c in df.columns}
        curve_units_upper: Dict[str, str] = {}
        try:
            with get_db() as _u_session:
                _u_proj = db_objects.Project.load(_u_session, project_id=project_id)
                if well_name in set(_u_proj.get_well_names()):
                    _u_well = _u_proj.get_well(well_name)
                    curve_units_upper = {
                        str(c.mnemonic).upper(): str(c.unit or "").strip().upper()
                        for c in _u_well._orm_well.curves
                    }
        except Exception:
            curve_units_upper = {}
        caliper_units = {"IN", "IN.", "INCH", "INCHES", "MM", "CM"}

        detected_gas_keys: set[str] = set()
        for canon_gas, aliases in gas_aliases.items():
            for cand_up in aliases:
                actual_col = df_cols_upper.get(cand_up)
                if not actual_col:
                    continue
                # Guard against 4-arm caliper curves named C1/C2 (units in/mm)
                if (
                    cand_up in ("C1", "C2")
                    and curve_units_upper.get(cand_up, "") in caliper_units
                ):
                    continue
                s_num = pd.to_numeric(df[actual_col], errors="coerce")
                if s_num.notna().any():
                    fluid_in_df[canon_gas] = s_num
                    detected_gas_keys.add(canon_gas)
                    break

        norm_mg_source = str(req.mud_gas_source or "auto").strip().lower()
        has_log_gas_core = {"C1", "C2", "C3"}.issubset(detected_gas_keys)
        norm_ft_method = (req.fluid_typing_method or "neutron_density").lower().strip()

        if norm_ft_method == "mud_gas" and (
            norm_mg_source == "ancillary"
            or (norm_mg_source == "auto" and not has_log_gas_core)
        ):
            anc_peaks = _load_well_mud_gas_peaks(project_id, well_name)
            if anc_peaks:
                # Clear log gas columns if user explicitly forced ancillary peaks
                if norm_mg_source == "ancillary":
                    for k_clear in list(detected_gas_keys):
                        fluid_in_df.drop(
                            columns=[k_clear], inplace=True, errors="ignore"
                        )
                    detected_gas_keys.clear()
                synth_gas = _synthesize_mud_gas_from_peaks(
                    depth,
                    anc_peaks,
                    point_half_window_m=float(req.mud_gas_peak_window_m or 5.0),
                )
                for g_col, g_ser in synth_gas.items():
                    fluid_in_df[g_col] = g_ser
                    detected_gas_keys.add(g_col)
                if {"C1", "C2", "C3"}.issubset(detected_gas_keys):
                    sat_warnings.append(
                        f"Using {len(anc_peaks)} discrete ancillary mud-gas peak(s) "
                        f"(±{float(req.mud_gas_peak_window_m or 5.0):.1f} m window for point peaks)."
                    )

        from quick_pp.fluid_type import classify_fluid_types
        from quick_pp.saturation import extract_fluid_contacts_and_limits

        if norm_ft_method == "mud_gas":
            has_c4_curve = bool(detected_gas_keys & {"IC4", "NC4", "C4"})
            has_c5_curve = bool(detected_gas_keys & {"IC5", "NC5", "C5"})
            if not has_c4_curve and not has_c5_curve:
                sat_warnings.append(
                    "Mud gas analysis running in C1–C3 mode (no C4/C5 curves): Character Ratio (Ch) "
                    "cannot be computed to separate Condensate from High-GOR Oil."
                )
            elif not has_c5_curve:
                sat_warnings.append(
                    "Pentanes (IC5/NC5 or C5) not found; Haworth Wetness and Character ratios are "
                    "computed from C1–C4 only and may slightly underestimate oil heaviness."
                )
            if "TGAS" not in detected_gas_keys:
                sat_warnings.append(
                    "No Total Gas (TGAS/TG) curve found; Gas Quality Ratio (GQR) QC cannot be verified."
                )
            try:
                hs_mud = _load_well_hole_sections(project_id, well_name)
                obm_secs = [
                    s
                    for s in (hs_mud or [])
                    if str(s.get("mud_type") or "").strip().upper() in ("OBM", "SBM")
                ]
                if obm_secs:
                    sat_warnings.append(
                        "Oil-/synthetic-based mud (OBM/SBM) detected in hole sections; heavier gas "
                        "components (C3–C5) can partition into base oil and bias Haworth ratios."
                    )
            except Exception:
                pass

        non_res_fluid_excl = coal_or_zero_phi.fillna(False).astype(bool).copy()
        if req.exclude_source_rock_pay:
            if "SOURCE_ROCK_FLAG" in df.columns:
                non_res_fluid_excl = non_res_fluid_excl | (
                    pd.to_numeric(df["SOURCE_ROCK_FLAG"], errors="coerce").fillna(0.0)
                    >= 0.5
                )
            elif "TOC" in df.columns:
                toc_for_ft = pd.to_numeric(df["TOC"], errors="coerce")
                if toc_for_ft.notna().any():
                    sr_ft_flag = flag_source_rock(
                        toc_for_ft,
                        vshale=shale_volume,
                        toc_cutoff=2.0,
                        vsh_min=0.40,
                        coal_mask=coal_or_zero_phi,
                    )
                    non_res_fluid_excl = non_res_fluid_excl | (sr_ft_flag >= 1)

        classified = classify_fluid_types(
            df=fluid_in_df,
            method=req.fluid_typing_method or "neutron_density",
            sw_cutoff=float(req.sw_pay_cutoff),
            phit_cutoff=float(req.phit_cutoff),
            vsh_cutoff=float(req.vsh_cutoff),
            crossover_cutoff=float(req.gas_crossover_cutoff),
            rho_hc_cutoff=float(req.rho_hc_cutoff),
            vp_vs_cutoff=float(req.vp_vs_cutoff),
            min_total_gas=float(req.mud_gas_min_total),
            rho_ma=float(req.fluid_typing_rho_ma)
            if req.fluid_typing_rho_ma is not None
            else 2.65,
            rho_fl=float(req.fluid_typing_rho_fl)
            if req.fluid_typing_rho_fl is not None
            else 1.0,
            allow_unconfirmed=bool(req.allow_unconfirmed),
            enforce_segregation=bool(req.enforce_fluid_segregation),
            sw_col="SWT",
            phit_col="PHIT",
            cutoff_sw_col="SWE" if effective_basis else "SWT",
            cutoff_phi_col="PHIE" if effective_basis else "PHIT",
            exclude_mask=non_res_fluid_excl,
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
        mud_gas_output_cols: Dict[str, pd.Series] = {}
        for mg_col in (
            "GAS_WH",
            "GAS_BH",
            "GAS_CH",
            "GAS_GQR",
            "GQ_FLAG",
            "HC_TYPE_FLAG",
            "GAS_C1_C2",
            "GAS_C1_C3",
        ):
            if mg_col in classified.columns:
                mud_gas_output_cols[mg_col] = classified[mg_col].copy()

        # Apply manual interactive overrides if provided. Override values (fixed, cap, floor) are in the
        # active basis (SWE when effective, SWT when total); the other basis is re-derived afterwards
        # only on the overridden rows.
        if req.manual_overrides:
            depth_series = df["DEPTH"]
            active_sw = primary_swe if effective_basis else primary_swt
            override_rows = pd.Series(False, index=df.index)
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
                override_rows = override_rows | mask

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
                    active_sw.loc[mask] = 1.0
                    fl_type = "WATER"
                elif swt_mode == "fixed_value" and swt_val_raw is not None:
                    try:
                        active_sw.loc[mask] = float(
                            np.clip(float(swt_val_raw), 0.0, 1.0)
                        )
                    except (ValueError, TypeError):
                        pass
                elif swt_mode == "cap_max" and swt_val_raw is not None:
                    try:
                        active_sw.loc[mask] = np.minimum(
                            active_sw.loc[mask], float(swt_val_raw)
                        )
                    except (ValueError, TypeError):
                        pass
                elif swt_mode == "floor_min" and swt_val_raw is not None:
                    try:
                        active_sw.loc[mask] = np.maximum(
                            active_sw.loc[mask], float(swt_val_raw)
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
                        active_sw.loc[mask] = np.maximum(
                            active_sw.loc[mask], float(req.sw_pay_cutoff)
                        )

            # 3. Re-derive the other basis on overridden rows, then synchronize coupled volumetric curves
            if override_rows.any():
                if effective_basis:
                    primary_swt.loc[override_rows] = swt_from_swe(
                        primary_swe[override_rows].to_numpy(dtype=float),
                        phit_bulk[override_rows].to_numpy(dtype=float),
                        phie_bulk[override_rows].to_numpy(dtype=float),
                    )
                else:
                    primary_swe.loc[override_rows] = swe_from_swt(
                        primary_swt[override_rows].to_numpy(dtype=float),
                        phit_bulk[override_rows].to_numpy(dtype=float),
                        phie_bulk[override_rows].to_numpy(dtype=float),
                    )
                    # A total-basis override below the clay-bound water fraction has no effective-basis
                    # equivalent: SWE is clipped to 0 and PHIE*(1-SWE) < PHIT*(1-SWT) on those samples.
                    swb_ov = 1.0 - phie_bulk / phit_bulk.where(phit_bulk > 1e-6)
                    n_ov_below = int(
                        (
                            override_rows
                            & primary_swt.notna()
                            & swb_ov.notna()
                            & (phie_bulk > 1e-6)
                            & (primary_swt < swb_ov - 1e-6)
                        ).sum()
                    )
                    if n_ov_below:
                        sat_warnings.append(
                            f"{n_ov_below} overridden samples set SWT below the clay-bound water fraction "
                            "(1 - PHIE/PHIT). SWE is 0 there and effective-basis HCPV is smaller than "
                            "total-basis HCPV on those samples. Raise the override value or use the effective basis."
                        )
            hcpv_updated = (phit_bulk * (1.0 - primary_swt)).clip(lower=0.0)
            bvw_s = phit_bulk * primary_swt
            bvhc_s = hcpv_updated
            voil_s = oil_flag_s * hcpv_updated
            vgas_s = gas_flag_s * hcpv_updated
            vunc_s = unc_flag_s * hcpv_updated

        # 6. Model-consistent Flushed-Zone Saturation (SXOT / SXOE) & Mass-Balanced Bulk Volumes
        rxo_arr, rmf_dh_arr, is_obm_arr, bh_sxo_arr, _selected_rxo = (
            _resolve_flushed_zone_inputs(
                project_id=project_id,
                well_name=well_name,
                df=df,
                depth=depth,
                temp_arr=temp_grad_arr,
                rxo_curve=req.rxo_curve,
            )
        )
        sxo_result = estimate_flushed_zone_saturation(
            swt=primary_swt.to_numpy(dtype=float),
            phit=phit_bulk.to_numpy(dtype=float),
            phie=phie_bulk.to_numpy(dtype=float),
            method=req.method.lower(),
            rxo=rxo_arr,
            rmf=rmf_dh_arr,
            a=a_calc_s.to_numpy(dtype=float),
            m=m_calc_s.to_numpy(dtype=float),
            m_phie=m_calc_phie_s.to_numpy(dtype=float),
            m_star=m_star_s.to_numpy(dtype=float),
            n=n_calc_s.to_numpy(dtype=float),
            vshale=shale_volume.to_numpy(dtype=float),
            vclay=(
                vclay_ws_wet.to_numpy(dtype=float)
                if qv_method_norm == "qvn"
                else vclay_ws_dry.to_numpy(dtype=float)
            ),
            phit_shale=phit_sh_s.to_numpy(dtype=float),
            rsh=float(req.rsh),
            qv=qvn_s.to_numpy(dtype=float),
            qv_method=qv_method_norm,
            temp_c=temp_grad_arr,
            swb=swb_bulk_s.to_numpy(dtype=float),
            rwb=rwb_s.to_numpy(dtype=float),
            flush_exponent=float(req.flush_exponent),
            badhole_flag=bh_sxo_arr,
            is_obm=is_obm_arr,
            coal_or_zero_phi=coal_or_zero_phi.to_numpy(dtype=bool),
        )
        sxot_s = pd.Series(sxo_result["SXOT"], index=df.index, dtype=float)
        sxoe_s = pd.Series(sxo_result["SXOE"], index=df.index, dtype=float)
        sxo_tier_s = pd.Series(sxo_result["SXO_TIER"], index=df.index, dtype=float)

        bv_result = compute_bulk_volumes(
            phit=phit_bulk.to_numpy(dtype=float),
            phie=phie_bulk.to_numpy(dtype=float),
            swt=primary_swt.to_numpy(dtype=float),
            sxot=sxot_s.to_numpy(dtype=float),
            is_obm=is_obm_arr,
        )
        cbw_s = pd.Series(bv_result["CBW"], index=df.index, dtype=float)
        bvwe_s = pd.Series(bv_result["BVWE"], index=df.index, dtype=float)
        bvh_res_s = pd.Series(bv_result["BVH_RES"], index=df.index, dtype=float)
        bvh_mov_s = pd.Series(bv_result["BVH_MOV"], index=df.index, dtype=float)

        valid_sat_mask = primary_swt.notna().to_numpy(
            dtype=bool
        ) & phit_bulk.notna().to_numpy(dtype=bool)
        tier_arr = np.asarray(sxo_result["SXO_TIER"], dtype=int)
        sxot_arr = np.asarray(sxo_result["SXOT"], dtype=float)
        swt_arr = primary_swt.to_numpy(dtype=float)
        t1_hc_mask = (
            valid_sat_mask
            & (tier_arr == SXO_TIER_RXO)
            & (swt_arr < 0.90)
            & np.isfinite(sxot_arr)
        )
        n_t1_hc = int(np.sum(t1_hc_mask))
        clamped_floor_pct = (
            round(
                100.0
                * float(np.sum(t1_hc_mask & (sxot_arr <= swt_arr + 1e-4)))
                / n_t1_hc,
                1,
            )
            if n_t1_hc > 0
            else 0.0
        )
        clamped_ceil_pct = (
            round(
                100.0 * float(np.sum(t1_hc_mask & (sxot_arr >= 1.0 - 1e-4))) / n_t1_hc,
                1,
            )
            if n_t1_hc > 0
            else 0.0
        )
        rmf_valid = rmf_dh_arr[
            valid_sat_mask & (~is_obm_arr) & np.isfinite(rmf_dh_arr) & (rmf_dh_arr > 0)
        ]
        rw_valid = rw_arr[valid_sat_mask & np.isfinite(rw_arr) & (rw_arr > 0)]
        med_rmf = round(float(np.median(rmf_valid)), 4) if rmf_valid.size > 0 else None
        med_rw = round(float(np.median(rw_valid)), 4) if rw_valid.size > 0 else None
        flushed_zone_qc = {
            "rxo_curve": _selected_rxo,
            "flush_exponent": float(req.flush_exponent),
            "median_rmf": med_rmf,
            "median_rw": med_rw,
            "rmf_over_rw": round(med_rmf / med_rw, 2)
            if (med_rmf and med_rw and med_rw > 0)
            else None,
            "tier_counts": {
                "rxo": int(np.sum(valid_sat_mask & (tier_arr == SXO_TIER_RXO))),
                "poupon": int(np.sum(valid_sat_mask & (tier_arr == SXO_TIER_POUPON))),
                "obm": int(np.sum(valid_sat_mask & (tier_arr == SXO_TIER_OBM))),
                "badhole_degraded": int(
                    np.sum(
                        valid_sat_mask
                        & (tier_arr == SXO_TIER_POUPON)
                        & bh_sxo_arr
                        & (~is_obm_arr)
                        & np.isfinite(rxo_arr)
                        & (rxo_arr > 0)
                    )
                ),
            },
            "clamped_floor_pct": clamped_floor_pct,
            "clamped_ceil_pct": clamped_ceil_pct,
        }

        out_df = pd.DataFrame(
            {
                "DEPTH": df["DEPTH"],
                "RT": rt_raw,
                "PHIT": phit_bulk,
                "VCLAY": vclay_bulk,
                "TEMP_GRAD": temp_grad_s,
                "TEMP_C": temp_grad_s,
                "RW": rw_s,
                "RW_SAL": sal_s,
                "RWA": rwa_s,
                "SWB": swb_bulk_s,
                "RWB": rwb_s,
                "RSH_TREND": rsh_trend_s,
                "B": b_s,
                "QVN": qvn_s,
                "M_STAR": m_star_s,
                "M_CALC": m_calc_s,
                "N_CALC": n_calc_s,
                "A_CALC": a_calc_s,
                "SWT_ARCHIE": swt_archie_s,
                "SWT_WAXMAN": swt_ws_s,
                "SWT_SIMANDOUX": swt_simandoux_s,
                "SWT_INDONESIAN": swt_indonesian_s,
                "SWT_DUAL_WATER": swt_dual_water_s,
                "SWT": primary_swt,
                "PHIE": phie_bulk,
                "PHIT_SH": phit_sh_s,
                "SWE_ARCHIE": swe_curves["archie"],
                "SWE_WAXMAN": swe_curves["waxman_smits"],
                "SWE_SIMANDOUX": swe_curves["simandoux"],
                "SWE_INDONESIAN": swe_curves["indonesian"],
                "SWE_DUAL_WATER": swe_curves["dual_water"],
                "SWE": primary_swe,
                "SXOT": sxot_s,
                "SXOE": sxoe_s,
                "SXO_TIER": sxo_tier_s,
                "CBW": cbw_s,
                "BVWE": bvwe_s,
                "BVW": bvw_s,
                "BVHC": bvhc_s,
                "BVH_RES": bvh_res_s,
                "BVH_MOV": bvh_mov_s,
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
                **mud_gas_output_cols,
            }
        )

        save_sat_cols = [
            "DEPTH",
            "SWT",
            "RW",
            "RW_SAL",
            "RWA",
            "M_CALC",
            "N_CALC",
            "A_CALC",
            "SXOT",
            "SXOE",
            "SXO_TIER",
            "CBW",
            "BVWE",
            "BVW",
            "BVHC",
            "BVH_RES",
            "BVH_MOV",
            "HC_FLAG",
            "GAS_FLAG",
            "OIL_FLAG",
            "UNC_FLAG",
            "VOIL",
            "VGAS",
            "VUNC",
            "FLUID_TYPE",
        ]
        if m_star_s.notna().any():
            save_sat_cols.append("M_STAR")
        if primary_swe.notna().any():
            save_sat_cols.insert(2, "SWE")
        if rho_hc_s.notna().any():
            save_sat_cols.append("RHO_HC")
        for mg_col, mg_series in mud_gas_output_cols.items():
            if mg_series.notna().any():
                save_sat_cols.append(mg_col)
        if req.phit is not None:
            save_sat_cols.append("PHIT")
        if req.phie is not None:
            save_sat_cols.append("PHIE")
        if req.vclay is not None:
            save_sat_cols.append("VCLAY")

        saved_rows = 0
        if req.save:
            save_df = out_df.loc[primary_swt.notna(), save_sat_cols]
            saved_rows = _save_curves_to_well(
                project_id, well_name, save_df, clear_nulls=True
            )
        else:
            _update_in_memory_well_cache(
                project_id,
                well_name,
                out_df.loc[primary_swt.notna(), save_sat_cols],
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
            # Contacts use the final (post-override) curves on the selected cutoff basis.
            cont_in["SWT"] = primary_swt
            cont_in["SWE"] = primary_swe
            c_df = extract_fluid_contacts_and_limits(
                df=cont_in,
                depth_col="TVDSS",
                sw_col="SWE" if effective_basis else "SWT",
                phit_col="PHIE" if effective_basis else "PHIT",
                vsh_col="VSHALE",
                sw_pay_cutoff=float(req.sw_pay_cutoff),
                phit_cutoff=float(req.phit_cutoff),
                vsh_cutoff=float(req.vsh_cutoff),
                require_pay=True,
                strict_columns=True,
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
                "apply_continuous_m": bool(req.apply_continuous_m),
                "continuous_m_model": str(req.continuous_m_model or "constant"),
                "use_zone_electrical": bool(getattr(req, "use_zone_electrical", True)),
                "electrical_fallback_mode": elec_fb_mode,
                "zone_electrical": zone_electrical_meta,
                "water_salinity": float(salinity_ppm),
                "use_fluid_systems": bool(req.use_fluid_systems),
                "fluid_fallback_mode": fluid_fallback_mode,
                "fluid_systems_salinity": fluid_salinity_meta,
                "temp_source": temp_source,
                "rw_val": float(np.nanmedian(rw_arr)) if len(rw_arr) > 0 else 0.08,
                "qv_method": str(req.qv_method or "cec"),
                "cec_clay": float(req.cec_clay),
                "cec": float(req.cec_clay) * 100.0,
                "rho_dry_clay": float(req.rho_dry_clay),
                "sw_rsh": float(req.rsh),
                "sw_swb_mode": swb_mode,
                "sw_rwb_mode": rwb_mode,
                "sw_swb": float(req.swb),
                "sw_rwb": float(req.rwb),
                "sw_swb_p10": round(float(swb_bulk_s.quantile(0.10)), 3)
                if swb_bulk_s.notna().any()
                else None,
                "sw_swb_p50": round(float(swb_bulk_s.quantile(0.50)), 3)
                if swb_bulk_s.notna().any()
                else None,
                "sw_swb_p90": round(float(swb_bulk_s.quantile(0.90)), 3)
                if swb_bulk_s.notna().any()
                else None,
                "sw_rwb_p10": round(float(rwb_s.quantile(0.10)), 4)
                if rwb_s.notna().any()
                else None,
                "sw_rwb_p50": round(float(rwb_s.quantile(0.50)), 4)
                if rwb_s.notna().any()
                else None,
                "sw_rwb_p90": round(float(rwb_s.quantile(0.90)), 4)
                if rwb_s.notna().any()
                else None,
                "fluid_typing_method": req.fluid_typing_method or "neutron_density",
                "gas_crossover_cutoff": float(req.gas_crossover_cutoff),
                "rho_hc_cutoff": float(req.rho_hc_cutoff),
                "vp_vs_cutoff": float(req.vp_vs_cutoff),
                "mud_gas_min_total": float(req.mud_gas_min_total),
                "mud_gas_source": str(req.mud_gas_source or "auto"),
                "mud_gas_peak_window_m": float(req.mud_gas_peak_window_m),
                "sw_pay_cutoff": float(req.sw_pay_cutoff),
                "phit_cutoff": float(req.phit_cutoff),
                "vsh_cutoff": float(req.vsh_cutoff),
                "sat_basis": resolved_sat_basis,
                "enforce_fluid_segregation": bool(req.enforce_fluid_segregation),
                "allow_unconfirmed": bool(req.allow_unconfirmed),
                "flush_exponent": float(req.flush_exponent),
                "rxo_curve": req.rxo_curve or "",
            },
            persist_db=bool(req.save),
        )
        sat_method_lower = req.method.lower()
        sat_anchors = ["sw-step-4-saturation", "method-saturation-models"]
        if sat_method_lower in ("dual_water", "waxman_smits"):
            sat_anchors.append("method-dual-water-waxman-smits")
        sat_anchors.append("method-rw-and-sp")
        if bool(req.apply_continuous_m) or bool(zone_electrical_meta):
            sat_anchors.append("method-continuous-m")
        sat_anchors.append("method-sxo-and-bulk-volumes")

        sat_inputs: Dict[str, tuple[str, Any]] = {
            "resistivity": (rt_col, rt_raw),
            "porosity_total": ("PHIT_SAND" if use_ts else "PHIT", phit),
        }
        if has_phie:
            sat_inputs["porosity_effective"] = ("PHIE", phie_bulk)
        if "VCLAY" in df.columns:
            sat_inputs["clay_volume"] = ("VCLAY", vclay_bulk)
        elif "VSHALE" in df.columns:
            sat_inputs["shale_volume"] = ("VSHALE", df["VSHALE"])
        if req.rxo_curve and req.rxo_curve in df.columns:
            sat_inputs["flushed_resistivity"] = (req.rxo_curve, df[req.rxo_curve])

        sat_closure: List[Dict[str, Any]] = []
        if has_phie:
            hcpv_t = phit_bulk * (1.0 - primary_swt)
            hcpv_e = phie_bulk * (1.0 - primary_swe)
            hcpv_valid = hcpv_t.notna() & hcpv_e.notna()
            if hcpv_valid.any():
                max_hcpv_diff = float(
                    np.nanmax(np.abs(hcpv_t[hcpv_valid] - hcpv_e[hcpv_valid]))
                )
                sat_closure.append(
                    {
                        "label": "HCPV conservation (φt(1−Swt) = φe(1−Swe))",
                        "status": "pass" if max_hcpv_diff <= 1e-3 else "warn",
                        "detail": f"max |ΔHCPV| = {max_hcpv_diff:.5f} v/v",
                    }
                )
        bv_sum = (
            cbw_s.fillna(0.0)
            + bvwe_s.fillna(0.0)
            + bvh_res_s.fillna(0.0)
            + bvh_mov_s.fillna(0.0)
        )
        bv_valid = phit_bulk.notna() & primary_swt.notna() & cbw_s.notna()
        if bv_valid.any():
            max_bv_err = float(
                np.nanmax(np.abs(bv_sum[bv_valid] - phit_bulk[bv_valid]))
            )
            sat_closure.append(
                {
                    "label": "Bulk fluid closure (CBW+BVWE+BVH_RES+BVH_MOV = φt)",
                    "status": "pass" if max_bv_err <= 2e-3 else "warn",
                    "detail": f"max |err| = {max_bv_err:.5f} v/v",
                }
            )

        sat_primary_curve = primary_swe if effective_basis else primary_swt
        sat_qc = compute_qc_counts(sat_primary_curve, clip_min=0.0, clip_max=1.0)
        elec_prov_params = build_electrical_provenance_params(
            zone_electrical_meta,
            a_values=a_calc_s,
            m_values=m_calc_s,
            n_values=n_calc_s,
            default_a=float(req.a),
            default_m=float(req.m),
            default_n=float(req.n),
            apply_continuous_m=bool(req.apply_continuous_m),
        )
        sal_prov_params = build_fluid_salinity_provenance_params(
            fluid_salinity_meta,
            rw_values=rw_arr,
            salinity_ppm=float(salinity_ppm),
            default_salinity=float(salinity_default),
            use_pickett_rw=bool(use_pickett_rw),
        )
        sat_params_used: Dict[str, Any] = {
            "method": {"value": sat_method_lower, "origin": "user"},
            "a": elec_prov_params["a"],
            "m_p50": elec_prov_params["m_p50"],
            "n": elec_prov_params["n"],
            "rw_p50": sal_prov_params["rw_p50"],
            "water_salinity_ppm": sal_prov_params["water_salinity_ppm"],
            "temp_source": {
                "value": temp_source,
                "origin": "calibrated" if temp_source != "default" else "default",
            },
            "fluid_typing_method": {
                "value": req.fluid_typing_method or "neutron_density",
                "origin": "user",
            },
        }
        if sat_method_lower == "waxman_smits":
            sat_params_used["qv_method"] = {
                "value": str(req.qv_method or "cec"),
                "origin": "user",
            }
            sat_params_used["cec_clay"] = {
                "value": float(req.cec_clay),
                "origin": "user",
            }
        elif sat_method_lower == "dual_water":
            sat_params_used["swb_mode"] = {"value": swb_mode, "origin": "user"}
            sat_params_used["rwb_mode"] = {"value": rwb_mode, "origin": "user"}
            if rwb_s.notna().any():
                sat_params_used["rwb_p50"] = {
                    "value": round(float(rwb_s.median()), 4),
                    "origin": "calibrated",
                }
        elif sat_method_lower in ("simandoux", "indonesian"):
            sat_params_used["rsh"] = {"value": float(req.rsh), "origin": "user"}
        if isinstance(flushed_zone_qc, dict) and flushed_zone_qc.get("mud_type"):
            sat_params_used["sxo_mud_type"] = {
                "value": flushed_zone_qc.get("mud_type"),
                "origin": "calibrated",
            }

        sat_datum = {
            "tvd_source": tvdss_col,
            "temp_range_c": (
                [
                    round(float(np.nanmin(temp_grad_arr)), 1),
                    round(float(np.nanmax(temp_grad_arr)), 1),
                ]
                if len(temp_grad_arr) > 0 and np.isfinite(temp_grad_arr).any()
                else None
            ),
        }
        sat_provenance_env = record_workspace_calc_provenance(
            project_id=project_id,
            well_name=well_name,
            module="saturation",
            method=sat_method_lower,
            persist=bool(req.save),
            ssot_anchor=sat_anchors[0],
            ssot_anchors=sat_anchors,
            params_used=sat_params_used,
            input_series=sat_inputs,
            output_series={"SWT": primary_swt, "SWE": primary_swe},
            output_curve_names=[
                c for c in save_sat_cols if c not in ("DEPTH", "PHIT", "PHIE", "VCLAY")
            ],
            units={
                "rw_p50": "ohm·m",
                "rwb_p50": "ohm·m",
                "rsh": "ohm·m",
                "water_salinity_ppm": "ppm NaCl",
                "cec_clay": "meq/g",
            },
            qc=sat_qc,
            warnings=list(sat_warnings or []),
            basis=resolved_sat_basis,
            scope=build_scope_metadata(
                min_depth=req.min_depth,
                max_depth=req.max_depth,
                zones=req.zones,
                n_rows=len(df),
            ),
            closure_checks=sat_closure,
            datum=sat_datum,
        )
        return {
            "well_name": well_name,
            "method": req.method.lower(),
            "sat_basis": resolved_sat_basis,
            "warnings": sat_warnings,
            "saved": req.save,
            "saved_rows": saved_rows,
            "contacts": detected_contacts,
            "flushed_zone_qc": flushed_zone_qc,
            "temp_source": temp_source,
            "temp_range_c": (
                [
                    round(float(np.nanmin(temp_grad_arr)), 1),
                    round(float(np.nanmax(temp_grad_arr)), 1),
                ]
                if len(temp_grad_arr) > 0 and np.isfinite(temp_grad_arr).any()
                else None
            ),
            "per_system_qc": per_system_qc,
            "fluid_systems_applied": (
                {
                    "water_salinity": fluid_salinity_meta,
                    "rw_overridden_by_pickett": bool(use_pickett_rw),
                }
                if fluid_salinity_meta
                else None
            ),
            "zone_electrical_applied": zone_electrical_meta,
            "provenance": sat_provenance_env,
            "stats": {
                "SWE": _curve_summary_stats(primary_swe),
                "SWT": _curve_summary_stats(primary_swt),
                "M_CALC": _curve_summary_stats(m_calc_s),
                "N_CALC": _curve_summary_stats(n_calc_s),
                "A_CALC": _curve_summary_stats(a_calc_s),
                "SWT_ARCHIE": _curve_summary_stats(swt_archie_s),
                "SWT_WAXMAN": _curve_summary_stats(swt_ws_s),
                "SWT_SIMANDOUX": _curve_summary_stats(swt_simandoux_s),
                "SWT_INDONESIAN": _curve_summary_stats(swt_indonesian_s),
                "SWT_DUAL_WATER": _curve_summary_stats(swt_dual_water_s),
                "RW": _curve_summary_stats(rw_s),
                "RW_SAL": _curve_summary_stats(sal_s),
                "RWA": _curve_summary_stats(rwa_s),
                "SWB": _curve_summary_stats(swb_bulk_s),
                "RWB": _curve_summary_stats(rwb_s),
                "GAS_FLAG": _curve_summary_stats(gas_flag_s),
                "OIL_FLAG": _curve_summary_stats(oil_flag_s),
                "UNC_FLAG": _curve_summary_stats(unc_flag_s),
                "VOIL": _curve_summary_stats(voil_s),
                "VGAS": _curve_summary_stats(vgas_s),
                "VUNC": _curve_summary_stats(vunc_s),
                "SXOT": _curve_summary_stats(sxot_s),
                "SXOE": _curve_summary_stats(sxoe_s),
                "CBW": _curve_summary_stats(cbw_s),
                "BVWE": _curve_summary_stats(bvwe_s),
                "BVH_RES": _curve_summary_stats(bvh_res_s),
                "BVH_MOV": _curve_summary_stats(bvh_mov_s),
                "RHO_HC": _curve_summary_stats(rho_hc_s),
                **{
                    mg_col: _curve_summary_stats(mg_series)
                    for mg_col, mg_series in mud_gas_output_cols.items()
                },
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
        df = _apply_qc_weighted_inputs(df, req)
        use_imp_sr = bool(getattr(req, "use_imputed_logs", False))
        cols_upper = {c.upper(): c for c in df.columns}

        # Resolve resistivity curve (prefer canonical RT when imputed/conditioned)
        res_col = None
        if req.res_curve and req.res_curve.upper() in cols_upper:
            req_res_u = req.res_curve.upper()
            if (
                use_imp_sr
                and req_res_u in Config.CANONICAL_CURVE_ALIASES.get("RT", ())
                and "RT" in cols_upper
                and "RT" in (getattr(df, "attrs", {}) or {}).get("imputed_inputs", [])
            ):
                res_col = cols_upper["RT"]
            else:
                res_col = cols_upper[req_res_u]
        else:
            for c in ["RT", "RD", "ILD", "LLD", "AHT90", "AT90", "RES_DEEP"]:
                if c in cols_upper:
                    res_col = cols_upper[c]
                    break
        if not res_col:
            raise ValueError(
                "No valid deep resistivity log found for Source Rock / TOC calculation"
            )

        # Resolve porosity curve (prefer canonical DTC/RHOB/NPHI when imputed/conditioned)
        poro_col = None
        if req.poro_curve and req.poro_curve.upper() in cols_upper:
            req_poro_u = req.poro_curve.upper()
            imp_set_sr = {
                str(x).upper()
                for x in (getattr(df, "attrs", {}) or {}).get("imputed_inputs", [])
            }
            if (
                use_imp_sr
                and req_poro_u in Config.CANONICAL_CURVE_ALIASES.get("DTC", ())
                and "DTC" in cols_upper
                and "DTC" in imp_set_sr
            ):
                poro_col = cols_upper["DTC"]
            else:
                poro_col = cols_upper[req_poro_u]
        else:
            ptype = (req.porosity_type or "sonic").lower()
            if "son" in ptype or "dt" in ptype:
                candidates = ["DTC", "DT", "DT_CO"]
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

        res_s = _fill_series_with_imputed(
            df, pd.to_numeric(df[res_col], errors="coerce"), "RT", use_imp_sr
        )
        ptype_sr = (req.porosity_type or "sonic").lower()
        poro_canon = (
            "DTC"
            if ("son" in ptype_sr or "dt" in ptype_sr)
            else ("RHOB" if ("den" in ptype_sr or "rho" in ptype_sr) else "NPHI")
        )
        poro_s = _fill_series_with_imputed(
            df, pd.to_numeric(df[poro_col], errors="coerce"), poro_canon, use_imp_sr
        )
        if not req.poro_curve:
            ptype_l = (req.porosity_type or "sonic").lower()
            if (
                ("den" in ptype_l or "rho" in ptype_l)
                and "RHOB_DEN_CORR" in df.columns
                and "DEN_CORR_FLAG" in df.columns
            ):
                r_corr = pd.to_numeric(df["RHOB_DEN_CORR"], errors="coerce")
                r_flag = pd.to_numeric(df["DEN_CORR_FLAG"], errors="coerce").fillna(0.0)
                r_sp = (r_flag >= 0.5) & r_corr.notna()
                if r_sp.any():
                    poro_s = poro_s.copy()
                    poro_s.loc[r_sp] = r_corr.loc[r_sp]
            elif (
                ("neu" in ptype_l or "nphi" in ptype_l)
                and "NPHI_NEU_CORR" in df.columns
                and "NEU_CORR_FLAG" in df.columns
            ):
                n_corr = pd.to_numeric(df["NPHI_NEU_CORR"], errors="coerce")
                n_flag = pd.to_numeric(df["NEU_CORR_FLAG"], errors="coerce").fillna(0.0)
                n_sp = (n_flag >= 0.5) & n_corr.notna()
                if n_sp.any():
                    poro_s = poro_s.copy()
                    poro_s.loc[n_sp] = n_corr.loc[n_sp]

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

        # Derive shale-gated bulk kerogen volume (VKERO) and Peters & Cassa SOURCE_ROCK_FLAG
        vsh_sr: Optional[pd.Series] = None
        for v_cand in ("VSHALE", "VCLAY", "VSH_GR", "VSH_DN", "VSH"):
            if v_cand in cols_upper:
                vs = pd.to_numeric(df[cols_upper[v_cand]], errors="coerce")
                if vs.notna().any():
                    vsh_sr = vs.clip(0.0, 1.0)
                    break

        coal_sr = pd.Series(False, index=df.index, dtype=bool)
        for c_cand in ("COAL_FLAG", "VCOAL"):
            if c_cand in cols_upper:
                coal_sr = coal_sr | (
                    pd.to_numeric(df[cols_upper[c_cand]], errors="coerce").fillna(0.0)
                    >= 0.5
                )

        rhob_sr: Optional[pd.Series] = None
        for r_cand in ("RHOB_DEN_CORR", "RHOB_ENH", "RHOB_HC", "RHOB", "DEN"):
            if r_cand in cols_upper:
                rs = pd.to_numeric(df[cols_upper[r_cand]], errors="coerce")
                if rs.notna().any():
                    rhob_sr = rs
                    break

        vkero_s = (
            estimate_kerogen_volume(
                toc_s,
                rhob_sr,
                rho_kerogen=float(req.rho_kerogen),
                k_oc=float(req.k_oc),
                vshale=vsh_sr,
                vsh_min=float(req.source_rock_vsh_min),
                toc_min=float(req.toc_baseline),
                coal_mask=coal_sr,
            )
            if rhob_sr is not None
            else pd.Series(np.nan, index=df.index, dtype=float)
        )
        sr_flag_s = flag_source_rock(
            toc_s,
            vshale=vsh_sr,
            toc_cutoff=float(req.source_rock_toc_cutoff),
            vsh_min=float(req.source_rock_vsh_min),
            coal_mask=coal_sr,
        )

        out_df = pd.DataFrame(
            {
                "DEPTH": df["DEPTH"],
                "DELTA_LOG_R": dlogr_s,
                "TOC": toc_s,
                "TOC_PASSEY": toc_s,
                "SOURCE_ROCK_FLAG": sr_flag_s,
            }
        )
        if vkero_s.notna().any():
            out_df["VKERO"] = vkero_s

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
            save_cols = ["DELTA_LOG_R", "TOC", "TOC_PASSEY", "SOURCE_ROCK_FLAG"]
            if "VKERO" in out_df.columns:
                save_cols.append("VKERO")
            saved_rows = _save_curves_to_well(
                project_id, well_name, out_df[["DEPTH"] + save_cols]
            )

        stats = {
            "DELTA_LOG_R": _curve_summary_stats(dlogr_s),
            "TOC": _curve_summary_stats(toc_s),
            "SOURCE_ROCK_FLAG": _curve_summary_stats(sr_flag_s),
        }
        if "VKERO" in out_df.columns:
            stats["VKERO"] = _curve_summary_stats(vkero_s)

        toc_inputs: Dict[str, tuple[str, Any]] = {}
        if res_col and res_col in df.columns:
            toc_inputs["resistivity"] = (res_col, df[res_col])
        if poro_col and poro_col in df.columns:
            toc_inputs["porosity_log"] = (poro_col, df[poro_col])
        toc_core_parity: Optional[Dict[str, Any]] = None
        if isinstance(core_cal, dict) and core_cal.get("success"):
            toc_core_parity = {
                "curve": "CORE_TOC",
                "n": core_cal.get("sample_count"),
                "r2": core_cal.get("r2"),
                "rmse": core_cal.get("rmse"),
                "basis": "wt%",
            }
        toc_out_names = ["DELTA_LOG_R", "TOC", "TOC_PASSEY", "SOURCE_ROCK_FLAG"] + (
            ["VKERO"] if "VKERO" in out_df.columns else []
        )
        toc_provenance = record_workspace_calc_provenance(
            project_id=project_id,
            well_name=well_name,
            module="source_rock",
            method=f"passey_{req.porosity_type}",
            persist=bool(req.save),
            ssot_anchor="sw-standalone-source-rock",
            ssot_anchors=["sw-standalone-source-rock"],
            params_used={
                "porosity_type": {"value": req.porosity_type, "origin": "user"},
                "r_baseline": {
                    "value": float(req.r_baseline),
                    "origin": "calibrated" if req.auto_detect_baseline else "user",
                },
                "poro_baseline": {
                    "value": float(req.poro_baseline),
                    "origin": "calibrated" if req.auto_detect_baseline else "user",
                },
                "effective_lom": {
                    "value": round(float(effective_lom), 2),
                    "origin": "user",
                },
                "toc_baseline": {"value": float(req.toc_baseline), "origin": "user"},
                "clamp_negative": {"value": bool(req.clamp_negative), "origin": "user"},
            },
            input_series=toc_inputs,
            output_series={"TOC": toc_s, "DELTA_LOG_R": dlogr_s},
            output_curve_names=toc_out_names,
            units={"r_baseline": "ohm·m", "TOC": "wt%", "toc_baseline": "wt%"},
            qc=compute_qc_counts(
                toc_s, clip_min=0.0 if req.clamp_negative else None, clip_max=25.0
            ),
            warnings=[],
            scope=build_scope_metadata(
                min_depth=req.min_depth,
                max_depth=req.max_depth,
                zones=req.zones,
                n_rows=len(df),
            ),
            core_parity=toc_core_parity,
        )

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
            "provenance": toc_provenance,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Source Rock / TOC calculation failed: {e}"
        ) from e
