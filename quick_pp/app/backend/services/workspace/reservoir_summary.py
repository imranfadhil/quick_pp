"""Workspace compute submodule: reservoir_summary."""

import logging
from typing import (
    Any,
    Dict,
    List,
    Optional,
)

import numpy as np
import pandas as pd
from fastapi import (
    APIRouter,
    HTTPException,
)
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from quick_pp.app.backend.services.database import (
    _sanitize_for_json,
    dataframe_to_columnar,
    dataframe_to_records,
)
from quick_pp.app.backend.services.fluid_systems import (
    load_fluid_system_rows,
    resolve_water_salinity_and_rw,
)
from quick_pp.app.backend.services.provenance import (
    build_scope_metadata,
    compute_qc_counts,
    record_workspace_calc_provenance,
)
from quick_pp.app.backend.utils.auth import is_demo_mode
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import models as db_models
from quick_pp.database import objects as db_objects
from quick_pp.ressum import (
    calc_reservoir_summary,
    flag_interval,
    select_tvd_for_thickness,
)
from quick_pp.uncertainty import calc_stochastic_reservoir_summary
from quick_pp.upscaling import (
    expand_blocked_logs,
    upscale_logs,
)

from ._common import (
    WorkspaceWellCutoffsSensitivityRequest,
    _ephemeral_well_configs,
    _get_filtered_well_df,
    _merge_request_fallback_curves,
    _resolve_basis_cutoffs,
    _resolve_project_basis_contract,
)
from ._schemas import WorkspaceReservoirSummaryRequest

router = APIRouter()
logger = logging.getLogger(__name__)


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
        vsh_col_name = (
            "VCLAY"
            if "VCLAY" in df.columns
            else ("VSHALE" if "VSHALE" in df.columns else "VCLAY")
        )
        vclay = (
            pd.to_numeric(df[vsh_col_name], errors="coerce")
            if vsh_col_name in df.columns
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
            vsh_col_name = "VSHALE"
            vclay = pd.to_numeric(df["VSHALE"], errors="coerce")

        # Prefer TVD / TVDSS with highest valid coverage for True Vertical Thickness (TVT) integration
        tvd_series, thickness_basis = select_tvd_for_thickness(
            [(c, df[c]) for c in ("TVD", "TVDSS") if c in df.columns]
        )
        # Porosity/saturation pair follows the active project SSOT basis (or explicit override). No cross-basis fallback.
        active_basis_contract = _resolve_project_basis_contract(
            project_id, req.sat_basis
        )
        active_sat_basis = active_basis_contract.basis
        req_cut_offs = req.cut_offs or {
            "VSHALE": 0.4,
            active_basis_contract.phi_col: 0.05,
            active_basis_contract.sw_col: 0.8,
        }
        lib_cutoffs, phi_name, sw_name = _resolve_basis_cutoffs(
            req_cut_offs, active_sat_basis
        )
        for needed in (phi_name, sw_name):
            if (
                needed not in df.columns
                or not pd.to_numeric(df[needed], errors="coerce").notna().any()
            ):
                raise ValueError(
                    f"{needed} curve is required for the '{active_sat_basis}' basis reservoir summary. "
                    "Run the porosity and saturation steps, or switch the project basis contract."
                )
        phit = pd.to_numeric(df[phi_name], errors="coerce")
        swt = pd.to_numeric(df[sw_name], errors="coerce")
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

        fluid_type_col = next(
            (
                c
                for c in ["FLUID_TYPE", "fluid_type"]
                if c in df.columns and df[c].notna().any()
            ),
            None,
        )
        fluid_type_s = df[fluid_type_col] if fluid_type_col else None

        # Exclude coal seams (COAL_FLAG >= 0.5 or VCOAL >= 0.5) and tight streaks
        # (TIGHT_FLAG >= 0.5) from rock/reservoir/pay flags. Only coal zeros PHIT/SWT;
        # tight streaks keep their natural low PHIT and computed SWT.
        coal_mask_s = pd.Series(False, index=df.index, dtype=bool)
        for c_cand in ("COAL_FLAG", "VCOAL"):
            if c_cand in df.columns:
                c_vals = pd.to_numeric(df[c_cand], errors="coerce").fillna(0.0)
                coal_mask_s |= c_vals >= 0.5
        tight_mask_s = pd.Series(False, index=df.index, dtype=bool)
        if "TIGHT_FLAG" in df.columns:
            tight_mask_s |= (
                pd.to_numeric(df["TIGHT_FLAG"], errors="coerce").fillna(0.0) >= 0.5
            )
        has_coal_rows = bool(coal_mask_s.any())
        if has_coal_rows:
            phit = phit.where(~coal_mask_s, 0.0)
            swt = swt.where(~coal_mask_s, 1.0)
        non_res_flag_mask_s = coal_mask_s | tight_mask_s
        has_non_res_flag_rows = bool(non_res_flag_mask_s.any())

        ressum_df = calc_reservoir_summary(
            depth=depth,
            vshale=vclay,
            phit=phit,
            swt=swt,
            perm=perm,
            zones=zones,
            cutoffs=lib_cutoffs,
            fluid_type=fluid_type_s,
            omega=req.omega,
            tvd=tvd_series,
            coal_mask=non_res_flag_mask_s if has_non_res_flag_rows else None,
        )
        ressum_df = ressum_df.dropna(how="all").reset_index(drop=True)
        _, res_flag, pay_flag = flag_interval(
            vshale=vclay,
            phit=phit,
            swt=swt,
            cutoffs=lib_cutoffs,
            fluid_type=fluid_type_s,
            perm=perm,
            coal_mask=non_res_flag_mask_s if has_non_res_flag_rows else None,
        )
        flags_df = pd.DataFrame(
            {
                "DEPTH": depth,
                "RES_FLAG": res_flag,
                "PAY_FLAG": pay_flag,
                "PAY_FLAGS": pay_flag,
            }
        )

        # Compute Cardwell-Parsons permeability bounds on the active filtered interval (preferring pay -> reservoir -> all)
        perm_bounds_payload: Optional[Dict[str, Any]] = None
        try:
            from quick_pp.ressum import cardwell_parsons_bounds

            perm_arr = perm.to_numpy(dtype=float)
            pos_perm = np.isfinite(perm_arr) & (perm_arr > 0)
            pay_perm = perm_arr[pos_perm & (pay_flag == 1)]
            res_perm = perm_arr[pos_perm & (res_flag == 1)]
            all_perm = perm_arr[pos_perm]
            if len(pay_perm) >= 2:
                bounds_scope = "pay"
                target_perm = pay_perm
            elif len(res_perm) >= 2:
                bounds_scope = "reservoir"
                target_perm = res_perm
            elif len(all_perm) >= 2:
                bounds_scope = "all"
                target_perm = all_perm
            else:
                bounds_scope = None
                target_perm = None
            if target_perm is not None:
                pb = cardwell_parsons_bounds(target_perm, omega=req.omega)
                pb["scope"] = bounds_scope
                pb["perm_curve"] = perm_col
                perm_bounds_payload = _sanitize_for_json(pb)
        except Exception as exc:
            logger.debug(f"cardwell_parsons_bounds in reservoir_summary skipped: {exc}")

        if req.save:
            eph_cfg = _ephemeral_well_configs.setdefault(
                (project_id, str(well_name)), {}
            )
            eph_cfg["ressum_cutoffs"] = dict(req_cut_offs)
            eph_cfg["ressum_sat_basis"] = active_sat_basis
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
                            cfg_data["ressum_cutoffs"] = dict(req_cut_offs)
                            cfg_data["ressum_sat_basis"] = active_sat_basis
                            well_orm.config_data = cfg_data
                            flag_modified(well_orm, "config_data")
                            session.commit()
                except Exception as exc:
                    logger.warning(f"Could not persist ressum_cutoffs to DB: {exc}")

        # Optional Thomas-Stieber thin-bed laminated Net Sand & HCPV side-by-side summary
        # (evaluates cutoffs at the sand-lamina scale with gap-capped thickness integration)
        thin_bed_summary: Optional[Dict[str, Any]] = None
        if (
            "VSH_LAM" in df.columns
            and "PHIT_SAND" in df.columns
            and pd.to_numeric(df["VSH_LAM"], errors="coerce").notna().any()
            and pd.to_numeric(df["PHIT_SAND"], errors="coerce").notna().any()
        ):
            vsh_lam_rs = pd.to_numeric(df["VSH_LAM"], errors="coerce")
            phit_sand_rs = pd.to_numeric(df["PHIT_SAND"], errors="coerce")
            z_axis_s = tvd_series if tvd_series is not None else depth
            z_vals = z_axis_s.to_numpy(dtype=float)
            dz_raw = np.zeros(len(z_vals), dtype=float)
            if len(z_vals) >= 2:
                diffs = np.diff(z_vals)
                pos_diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
                med_dz = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.1524
                cap_dz = 1.5 * med_dz
                step_fwd = np.append(diffs, med_dz)
                step_bwd = np.insert(diffs, 0, med_dz)
                step_mid = 0.5 * (
                    np.where(
                        np.isfinite(step_fwd) & (step_fwd > 0),
                        np.minimum(step_fwd, cap_dz),
                        0.0,
                    )
                    + np.where(
                        np.isfinite(step_bwd) & (step_bwd > 0),
                        np.minimum(step_bwd, cap_dz),
                        0.0,
                    )
                )
                dz_raw = np.where(np.isfinite(z_vals), step_mid, 0.0)

            phi_cut = float(lib_cutoffs.get(phi_name, 0.05))
            sw_cut = float(lib_cutoffs.get(sw_name, 0.80))
            vsh_cut = float(lib_cutoffs.get("VSHALE", 0.40))
            non_coal_tight = (~non_res_flag_mask_s).to_numpy(dtype=bool)
            phit_arr_rs = phit.to_numpy(dtype=float)
            swt_arr_rs = swt.to_numpy(dtype=float)
            vclay_arr_rs = vclay.to_numpy(dtype=float)
            vlam_arr_rs = vsh_lam_rs.to_numpy(dtype=float)
            psand_arr_rs = phit_sand_rs.to_numpy(dtype=float)
            has_ts_row = np.isfinite(vlam_arr_rs) & np.isfinite(psand_arr_rs)
            sand_frac_arr = np.where(
                has_ts_row, np.clip(1.0 - vlam_arr_rs, 0.0, 1.0), 1.0
            )
            bvhc_row = np.where(
                np.isfinite(phit_arr_rs) & np.isfinite(swt_arr_rs),
                np.clip(phit_arr_rs, 0.0, 1.0) * np.clip(1.0 - swt_arr_rs, 0.0, 1.0),
                0.0,
            )

            bulk_pay_mask = (
                non_coal_tight
                & np.isfinite(vclay_arr_rs)
                & (vclay_arr_rs <= vsh_cut)
                & np.isfinite(phit_arr_rs)
                & (phit_arr_rs >= phi_cut)
                & np.isfinite(swt_arr_rs)
                & (swt_arr_rs <= sw_cut)
            )
            ts_sand_mask = non_coal_tight & (
                (has_ts_row & (sand_frac_arr > 0.05) & (psand_arr_rs >= phi_cut))
                | (
                    (~has_ts_row)
                    & np.isfinite(vclay_arr_rs)
                    & (vclay_arr_rs <= vsh_cut)
                    & np.isfinite(phit_arr_rs)
                    & (phit_arr_rs >= phi_cut)
                )
            )
            ts_pay_mask = (
                ts_sand_mask & np.isfinite(swt_arr_rs) & (swt_arr_rs <= sw_cut)
            )

            def _agg_tb(mask_zone: np.ndarray, label: str) -> Dict[str, Any]:
                gross_h = float(np.sum(dz_raw[mask_zone]))
                bulk_pay_h = float(np.sum(dz_raw[mask_zone & bulk_pay_mask]))
                bulk_hcpv = float(
                    np.sum(
                        bvhc_row[mask_zone & bulk_pay_mask]
                        * dz_raw[mask_zone & bulk_pay_mask]
                    )
                )
                ts_sand_h = float(
                    np.sum(
                        sand_frac_arr[mask_zone & ts_sand_mask]
                        * dz_raw[mask_zone & ts_sand_mask]
                    )
                )
                ts_pay_h = float(
                    np.sum(
                        sand_frac_arr[mask_zone & ts_pay_mask]
                        * dz_raw[mask_zone & ts_pay_mask]
                    )
                )
                ts_hcpv = float(
                    np.sum(
                        bvhc_row[mask_zone & ts_pay_mask]
                        * dz_raw[mask_zone & ts_pay_mask]
                    )
                )
                ts_rows = int(np.sum(mask_zone & has_ts_row))
                uplift_pct = (
                    round(100.0 * (ts_hcpv - bulk_hcpv) / bulk_hcpv, 1)
                    if bulk_hcpv > 1e-6
                    else (100.0 if ts_hcpv > 1e-6 else 0.0)
                )
                return {
                    "zone": label,
                    "gross_h": round(gross_h, 3),
                    "ts_rows": ts_rows,
                    "bulk_net_pay": round(bulk_pay_h, 3),
                    "ts_net_sand": round(ts_sand_h, 3),
                    "ts_net_pay": round(ts_pay_h, 3),
                    "ts_ntg": round(ts_sand_h / gross_h, 4) if gross_h > 1e-6 else 0.0,
                    "bulk_hcpv": round(bulk_hcpv, 4),
                    "ts_hcpv": round(ts_hcpv, 4),
                    "hcpv_uplift_pct": uplift_pct,
                }

            tb_zone_rows: List[Dict[str, Any]] = []
            zone_vals_arr = zones.to_numpy(dtype=str)
            for z_label in list(dict.fromkeys(zone_vals_arr.tolist())):
                z_m = zone_vals_arr == z_label
                if z_m.any():
                    tb_zone_rows.append(_agg_tb(z_m, z_label))
            tb_totals = _agg_tb(np.ones(len(z_vals), dtype=bool), "ALL")
            thin_bed_summary = {
                "available": True,
                "thickness_basis": thickness_basis,
                "zones": tb_zone_rows,
                "totals": tb_totals,
            }

        response: Dict[str, Any] = {
            "well_name": well_name,
            "cut_offs": req_cut_offs,
            # Generic ressum columns (av_phit, av_swt, ...) hold these basis curves.
            "sat_basis": active_sat_basis,
            "thickness_basis": thickness_basis,
            "vsh_curve": vsh_col_name,
            "porosity_curve": phi_name,
            "saturation_curve": sw_name,
            "perm_curve": perm_col,
            "perm_bounds": perm_bounds_payload,
            "thin_bed_summary": thin_bed_summary,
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
                cutoffs=lib_cutoffs,
                return_step_log=False,
            )
            step_df = expand_blocked_logs(up_input, blocked_df, depth_col="DEPTH")
            if active_sat_basis == "effective":
                # The generic upscaler names its inputs PHIT/SWT; on the effective basis they hold
                # PHIE/SWE, so rename outputs to avoid mislabelled PHIT_BLK/SWT_BLK curves.
                _eff_rename = lambda cols: {  # noqa: E731
                    c: str(c).replace("PHIT", "PHIE").replace("SWT", "SWE")
                    for c in cols
                    if "PHIT" in str(c) or "SWT" in str(c)
                }
                blocked_df = blocked_df.rename(columns=_eff_rename(blocked_df.columns))
                step_df = step_df.rename(columns=_eff_rename(step_df.columns))
            response["upscaling"] = {
                "n_cells": int(len(blocked_df)),
                "cells": dataframe_to_records(blocked_df.round(4)),
                "blocked_cells": dataframe_to_records(blocked_df.round(4)),
                "step_log": dataframe_to_columnar(step_df.round(4)),
            }

        if req.include_uncertainty:
            lith_key = (req.lithology_model or "ssc").lower().strip()
            unc_model = "carbonate" if lith_key in ("carbonate", "carb") else "ssc"
            sat_key = (req.saturation_method or "waxman_smits").lower().strip()
            if sat_key == "archie":
                unc_sat_method = "archie"
            elif sat_key == "dual_water":
                unc_sat_method = "dual_water"
            else:
                unc_sat_method = "waxman_smits"
            unc_rw_base: Optional[np.ndarray] = None
            unc_rw_rel_unc: Optional[np.ndarray] = None
            unc_temp_arr: Optional[np.ndarray] = None
            try:
                tvd_u_col = next(
                    (c for c in ("TVD", "TVDSS", "DEPTH") if c in df.columns),
                    "DEPTH",
                )
                tvd_u = np.abs(
                    pd.to_numeric(df[tvd_u_col], errors="coerce")
                    .fillna(1500.0)
                    .to_numpy(dtype=float)
                )
                if (
                    "TEMP_C" in df.columns
                    and pd.to_numeric(df["TEMP_C"], errors="coerce").notna().any()
                ):
                    unc_temp_arr = (
                        pd.to_numeric(df["TEMP_C"], errors="coerce")
                        .fillna(25.0 + 30.0 * tvd_u / 1000.0)
                        .to_numpy(dtype=float)
                    )
                elif (
                    "ENV_TEMP_C" in df.columns
                    and pd.to_numeric(df["ENV_TEMP_C"], errors="coerce").notna().any()
                ):
                    unc_temp_arr = (
                        pd.to_numeric(df["ENV_TEMP_C"], errors="coerce")
                        .fillna(25.0 + 30.0 * tvd_u / 1000.0)
                        .to_numpy(dtype=float)
                    )
                else:
                    unc_temp_arr = np.clip(25.0 + 30.0 * tvd_u / 1000.0, 5.0, 250.0)
                unc_fs_rows = load_fluid_system_rows(project_id, df)
                if unc_fs_rows.systems:
                    _, unc_rw_base, unc_rw_rel_unc, unc_fs_meta = (
                        resolve_water_salinity_and_rw(
                            unc_fs_rows,
                            unc_temp_arr,
                            default_salinity=float(req.water_salinity or 35000.0),
                        )
                    )
                    if unc_fs_meta is None:
                        unc_rw_base = None
                        unc_rw_rel_unc = None
            except Exception:
                unc_rw_base = None
                unc_rw_rel_unc = None
            unc_res = calc_stochastic_reservoir_summary(
                df=df,
                cutoffs=lib_cutoffs,
                model=unc_model,
                saturation_method=unc_sat_method,
                n_samples=req.n_samples,
                param_bounds=req.param_bounds,
                sat_basis=active_sat_basis,
                water_salinity=req.water_salinity,
                rw_baseline=unc_rw_base,
                rw_rel_uncertainty=unc_rw_rel_unc,
                temp_grad=unc_temp_arr,
            )
            cpi_cols = [
                c
                for c in [
                    "DEPTH",
                    "SW_P10",
                    "SW_P50",
                    "SW_P90",
                    "SWE_P10",
                    "SWE_P50",
                    "SWE_P90",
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
                    "PAY_PROB",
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
                "sat_basis": active_sat_basis,
                "model": unc_model,
                "saturation_method": unc_sat_method,
                "summary": dataframe_to_records(unc_sum_df),
                "zone_summary": dataframe_to_records(pay_sum_df),
                "hcpv_by_zone": unc_res["hcpv_by_zone"],
                "well_totals": unc_res["well_totals"],
                "sensitivity": unc_res["sensitivity"],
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
                porosity_col=phi_name,
                saturation_col=sw_name,
                vsh_col=vsh_col_name,
            )
            cutoffs_sens_data["sat_basis"] = active_sat_basis
            cutoffs_sens_data["porosity_curve"] = phi_name
            cutoffs_sens_data["saturation_curve"] = sw_name
            response["cutoffs_sensitivity"] = _sanitize_for_json(cutoffs_sens_data)
        except Exception as exc:
            logger.debug(f"cutoffs_analysis in reservoir_summary skipped: {exc}")

        ressum_inputs: Dict[str, tuple[str, Any]] = {
            "shale_volume": (vsh_col_name, vclay),
            "porosity": (phi_name, phit),
            "saturation": (sw_name, swt),
        }
        if perm_col and perm_col in df.columns:
            ressum_inputs["permeability"] = (perm_col, perm)
        ressum_warnings: List[str] = []
        if str(thickness_basis).upper() == "MD":
            ressum_warnings.append(
                "Thickness integrated along MD (no TVD/directional survey loaded); verify if well is deviated."
            )
        dz_vals = np.diff(depth.dropna().to_numpy(dtype=float))
        pos_dz = dz_vals[dz_vals > 0]
        gap_count = 0
        if pos_dz.size > 0:
            med_step = float(np.median(pos_dz))
            gap_count = int((pos_dz > 1.5 * med_step).sum())
            if gap_count > 0:
                ressum_warnings.append(
                    f"{gap_count} unlogged depth gap(s) (>1.5× median step {med_step:.3f} m) capped during thickness integration."
                )
        ressum_anchors = ["sw-step-6-ressum", "method-ressum-cutoffs"]
        if req.include_upscaling:
            ressum_anchors.append("method-log-blocking-upscaling")
        if req.include_uncertainty:
            ressum_anchors.append("method-volumetrics-and-lhs")
        ressum_params_used: Dict[str, Any] = {
            "vsh_cutoff": {"value": req_cut_offs.get("vshale"), "origin": "user"},
            "phi_cutoff": {"value": req_cut_offs.get("phit"), "origin": "user"},
            "sw_cutoff": {"value": req_cut_offs.get("swt"), "origin": "user"},
            "thickness_basis": {
                "value": thickness_basis,
                "origin": "calibrated"
                if str(thickness_basis).upper() != "MD"
                else "default",
            },
            "omega_averaging": {"value": float(req.omega), "origin": "user"},
            "depth_gaps_capped": {"value": gap_count, "origin": "calibrated"},
        }
        if req_cut_offs.get("perm") is not None:
            ressum_params_used["perm_cutoff"] = {
                "value": req_cut_offs.get("perm"),
                "origin": "user",
            }
        if req.include_uncertainty:
            ressum_params_used["lhs_samples"] = {
                "value": int(req.n_samples),
                "origin": "user",
            }
        ressum_out_names: List[str] = ["RES_FLAG", "PAY_FLAG"]
        for c in flags_df.columns:
            cu = str(c).strip().upper()
            if cu and cu not in ("DEPTH", "ZONES") and cu not in ressum_out_names:
                ressum_out_names.append(cu)
        if req.include_upscaling and "step_df" in locals():
            for c in step_df.columns:
                cu = str(c).strip().upper()
                if cu and cu not in ("DEPTH", "ZONES") and cu not in ressum_out_names:
                    ressum_out_names.append(cu)
        if req.include_uncertainty and "cpi_cols" in locals():
            for c in cpi_cols:
                cu = str(c).strip().upper()
                if cu and cu not in ("DEPTH", "ZONES") and cu not in ressum_out_names:
                    ressum_out_names.append(cu)
        response["provenance"] = record_workspace_calc_provenance(
            project_id=project_id,
            well_name=well_name,
            module="ressum",
            method="prms_4level_cutoffs",
            persist=bool(req.save),
            ssot_anchor=ressum_anchors[0],
            ssot_anchors=ressum_anchors,
            params_used=ressum_params_used,
            input_series=ressum_inputs,
            output_series={"RES_FLAG": res_flag, "PAY_FLAG": pay_flag},
            output_curve_names=ressum_out_names,
            units={
                "vsh_cutoff": "v/v",
                "phi_cutoff": "v/v",
                "sw_cutoff": "v/v",
                "perm_cutoff": "mD",
            },
            qc=compute_qc_counts(pay_flag),
            warnings=ressum_warnings,
            basis=active_sat_basis,
            scope=build_scope_metadata(
                min_depth=req.min_depth,
                max_depth=req.max_depth,
                zones=req.zones,
                n_rows=len(df),
            ),
            datum={"tvd_source": thickness_basis},
        )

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

        active_contract = _resolve_project_basis_contract(project_id, req.sat_basis)
        phi_name, sw_name = active_contract.phi_col, active_contract.sw_col
        vsh_col_name = (
            "VSHALE"
            if (req.lithology_model or "").lower() == "vsh_bulk"
            and "VSHALE" in df.columns
            else ("VCLAY" if "VCLAY" in df.columns else "VSHALE")
        )
        sens = cutoffs_analysis(
            df,
            percentile=req.percentile,
            plot=False,
            return_dict=True,
            porosity_col=phi_name,
            saturation_col=sw_name,
            vsh_col=vsh_col_name,
        )
        sens["sat_basis"] = active_contract.basis
        sens["porosity_curve"] = phi_name
        sens["saturation_curve"] = sw_name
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
