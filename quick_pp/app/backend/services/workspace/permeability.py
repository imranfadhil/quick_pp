"""Workspace compute submodule: permeability."""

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
    _sanitize_for_json,
    dataframe_to_columnar,
    resolve_db_well_name,
)
from quick_pp.app.backend.services.provenance import (
    build_scope_metadata,
    compute_qc_counts,
    record_workspace_calc_provenance,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import models as db_models
from quick_pp.database import objects as db_objects
from quick_pp.dst_calibration import (
    build_net_mask,
    compare_tests,
)
from quick_pp.permeability import (
    calibrate_empirical_permeability,
    choo_grain_radius_from_prefactor,
    choo_permeability,
    choo_prefactor_from_grain_radius,
    coates_permeability,
    kozeny_carman_permeability,
    morris_biggs_modified_permeability,
    morris_biggs_permeability,
    timur_permeability,
    tixier_permeability,
)

from ._common import (
    WorkspacePermeabilityCalibrateRequest,
    _clean_perf_test_value,
    _curve_summary_stats,
    _effective_stored_unit,
    _get_filtered_well_df,
    _isolated_evaluation,
    _IsolatedEvaluation,
    _load_well_depth_and_curve_units,
    _merge_request_fallback_curves,
    _record_well_model_config,
    _resolve_project_basis_contract,
    _save_curves_to_well,
    _update_in_memory_well_cache,
)
from ._schemas import (
    WorkspaceDstKhRequest,
    WorkspacePermeabilityRequest,
)
from .porosity import (
    _resolve_choo_grain_radius,
    _resolve_perm_swirr,
)

router = APIRouter()


def _resolve_morris_biggs_c(
    df: pd.DataFrame, valid_mask: pd.Series, req: WorkspacePermeabilityRequest
) -> Tuple[np.ndarray, str]:
    """Resolve Morris-Biggs fluid constant C (250 oil, 79 gas, auto from fluid flags, or custom)."""
    n_valid = int(valid_mask.sum())
    mode = str(req.mb_fluid or "oil").strip().lower()
    if mode == "oil":
        return np.full(n_valid, 250.0, dtype=float), "oil (C=250)"
    if mode == "gas":
        return np.full(n_valid, 79.0, dtype=float), "gas (C=79)"
    if mode == "custom":
        c_val = float(req.mb_c)
        return np.full(n_valid, c_val, dtype=float), f"custom (C={c_val:g})"

    # Auto mode: switch 79 for gas intervals, 250 otherwise
    gas_mask = pd.Series(False, index=df.index, dtype=bool)
    if "GAS_FLAG" in df.columns:
        gas_mask |= pd.to_numeric(df["GAS_FLAG"], errors="coerce").fillna(0.0) >= 0.5
    if "FLUID_TYPE" in df.columns:
        ft = df["FLUID_TYPE"].astype(str).str.strip().str.lower()
        gas_mask |= ft.isin(("gas", "g", "condensate", "gas_condensate"))
    sub_gas = gas_mask[valid_mask].to_numpy(dtype=bool)
    c_arr = np.where(sub_gas, 79.0, 250.0)
    n_gas = int(np.sum(sub_gas))
    label = (
        f"auto ({n_gas}/{n_valid} gas C=79, rest oil C=250)"
        if n_gas > 0
        else "auto (no gas flags -> oil C=250)"
    )
    return c_arr, label


def _prepare_perm_context(
    project_id: int, well_name: str, req: WorkspacePermeabilityRequest
) -> Dict[str, Any]:
    """Shared input preparation for workspace_permeability and workspace_permeability_calibrate."""
    if (req.lithology_model or "").lower() == "vsh_bulk" and req.use_thomas_stieber:
        raise ValueError(
            "Thomas-Stieber permeability is not supported with the bulk-shale model"
        )
    df = _get_filtered_well_df(
        project_id, well_name, req.min_depth, req.max_depth, req.zones
    )
    basis_contract = _resolve_project_basis_contract(project_id, req.sat_basis)
    swirr_target_col = str(req.swirr_curve or "SWIRR").strip() or "SWIRR"
    fallback_arrays: Dict[str, Any] = {
        "PHIT": req.phit,
        "PHIE": req.phie,
        "VCLAY": req.vclay,
        "VSHALE": req.vshale,
        "VSILT": req.vsilt,
        "PHIT_SAND": req.phit_sand,
        "VSH_LAM": req.vsh_lam,
        "VSH_DIS": req.vsh_dis,
        "VSH_STR": req.vsh_str,
        "M_CALC": req.m_calc,
        swirr_target_col: req.swirr_values,
    }
    rg_target_col = str(req.rg_curve or "").strip()
    if rg_target_col and rg_target_col not in fallback_arrays:
        fallback_arrays[rg_target_col] = req.rg_values
    df = _merge_request_fallback_curves(
        df, depths=req.depths, curve_arrays=fallback_arrays
    )
    method = req.method.lower()
    if (
        method != "choo"
        and basis_contract.basis == "effective"
        and "PHIE" in df.columns
        and pd.to_numeric(df["PHIE"], errors="coerce").notna().any()
    ):
        active_phi_col = "PHIE"
        active_phi_basis = "effective"
    elif (
        "PHIT" in df.columns
        and pd.to_numeric(df["PHIT"], errors="coerce").notna().any()
    ):
        active_phi_col = "PHIT"
        active_phi_basis = "total"
    elif (
        "PHIE" in df.columns
        and pd.to_numeric(df["PHIE"], errors="coerce").notna().any()
    ):
        active_phi_col = "PHIE"
        active_phi_basis = "effective"
    else:
        raise ValueError(
            f"{basis_contract.phi_col} curve not found in well data. Compute and save porosity first."
        )

    phit = pd.to_numeric(df[active_phi_col], errors="coerce")
    use_ts = (
        bool(req.use_thomas_stieber)
        and "PHIT_SAND" in df.columns
        and pd.to_numeric(df["PHIT_SAND"], errors="coerce").notna().any()
    )
    phit_eval = (
        pd.to_numeric(df["PHIT_SAND"], errors="coerce").fillna(phit) if use_ts else phit
    )
    matrix_porosity_used = False
    if (
        (req.lithology_model or "").strip().lower() == "carbonate"
        and req.use_matrix_porosity
        and not use_ts
        and "PHI_VUG" in df.columns
    ):
        vug_s = (
            pd.to_numeric(df["PHI_VUG"], errors="coerce").fillna(0.0).clip(lower=0.0)
        )
        if (vug_s > 0.0).any():
            phit_eval = (phit_eval - vug_s).clip(lower=0.0)
            matrix_porosity_used = True
    vsh_lam_s = (
        pd.to_numeric(df["VSH_LAM"], errors="coerce").fillna(0.0).clip(0.0, 0.99)
        if (use_ts and "VSH_LAM" in df.columns)
        else pd.Series(0.0, index=df.index, dtype=float)
    )
    coal_or_zero_phi = phit.notna() & (phit <= 0.0)
    if "COAL_FLAG" in df.columns:
        coal_or_zero_phi = coal_or_zero_phi | (
            pd.to_numeric(df["COAL_FLAG"], errors="coerce").fillna(0.0) >= 0.5
        )
    if "VCOAL" in df.columns:
        coal_or_zero_phi = coal_or_zero_phi | (
            pd.to_numeric(df["VCOAL"], errors="coerce").fillna(0.0) >= 0.5
        )

    bh_col = next(
        (c for c in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG") if c in df.columns),
        None,
    )
    bh_mask = (
        pd.to_numeric(df[bh_col], errors="coerce").fillna(0.0) >= 0.5
        if bh_col
        else pd.Series(False, index=df.index, dtype=bool)
    )
    cperm_col = next((c for c in ("CPERM", "KPERM") if c in df.columns), None)
    cperm_s = (
        pd.to_numeric(df[cperm_col], errors="coerce")
        if cperm_col
        else pd.Series(np.nan, index=df.index, dtype=float)
    )

    swirr_s: Optional[pd.Series] = None
    swirr_info: Optional[Dict[str, Any]] = None
    if method in ("timur", "tixier", "coates", "morris_biggs", "morris_biggs_modified"):
        swirr_s, swirr_info = _resolve_perm_swirr(
            project_id,
            well_name,
            df,
            phit_eval,
            active_phi_col,
            active_phi_basis,
            req,
            use_ts,
        )

    m_calc_s: Optional[pd.Series] = None
    choo_continuous_m_used = False
    if (
        method == "choo"
        and bool(req.use_continuous_m)
        and (req.auto_B or req.B is None)
        and "M_CALC" in df.columns
    ):
        raw_m = pd.to_numeric(df["M_CALC"], errors="coerce")
        valid_m = raw_m.notna() & (raw_m > 0.5) & (raw_m <= 5.0)
        if valid_m.any():
            m_calc_s = raw_m.where(valid_m, float(req.m))
            choo_continuous_m_used = True

    rg_nm_s, choo_rg_info = (
        _resolve_choo_grain_radius(project_id, well_name, df, req)
        if method == "choo"
        else (None, None)
    )

    return {
        "df": df,
        "method": method,
        "basis_contract": basis_contract,
        "active_phi_col": active_phi_col,
        "active_phi_basis": active_phi_basis,
        "phit": phit,
        "phit_eval": phit_eval,
        "matrix_porosity_used": matrix_porosity_used,
        "use_ts": use_ts,
        "vsh_lam_s": vsh_lam_s,
        "coal_or_zero_phi": coal_or_zero_phi,
        "bh_mask": bh_mask,
        "cperm_s": cperm_s,
        "swirr_s": swirr_s,
        "swirr_info": swirr_info,
        "m_calc_s": m_calc_s,
        "choo_continuous_m_used": choo_continuous_m_used,
        "rg_nm_s": rg_nm_s,
        "choo_rg_info": choo_rg_info,
    }


@router.post(
    "/wells/{well_name}/permeability",
    summary="Compute depth-aligned permeability (Choo, Timur, Tixier, Coates, Morris-Biggs, Kozeny-Carman) on server",
)
def workspace_permeability(
    project_id: int, well_name: str, req: WorkspacePermeabilityRequest
) -> Dict[str, Any]:
    """Compute PERM aligned on DEPTH and compare against core CPERM."""
    try:
        ctx = _prepare_perm_context(project_id, well_name, req)
        df = ctx["df"]
        method = ctx["method"]
        basis_contract = ctx["basis_contract"]
        active_phi_col = ctx["active_phi_col"]
        phit = ctx["phit"]
        phit_eval = ctx["phit_eval"]
        use_ts = ctx["use_ts"]
        vsh_lam_s = ctx["vsh_lam_s"]
        coal_or_zero_phi = ctx["coal_or_zero_phi"]
        bh_mask = ctx["bh_mask"]
        cperm_s = ctx["cperm_s"]
        swirr_s = ctx["swirr_s"]
        swirr_info = ctx["swirr_info"]

        perm_s = pd.Series(np.nan, index=df.index, dtype=float)
        mb_fluid_summary: Optional[str] = None
        choo_b_effective: Optional[float] = None
        choo_b_p10: Optional[float] = None
        choo_b_p90: Optional[float] = None
        choo_continuous_m_used = bool(ctx.get("choo_continuous_m_used", False))
        m_calc_s: Optional[pd.Series] = ctx.get("m_calc_s")
        rg_nm_s: Optional[pd.Series] = ctx.get("rg_nm_s")
        choo_rg_info: Optional[Dict[str, Any]] = ctx.get("choo_rg_info")

        def choo_prefactor_kw(mask: pd.Series) -> Dict[str, Any]:
            if rg_nm_s is None:
                return {"A": req.A}
            return {"A": None, "rg_nm": rg_nm_s[mask].to_numpy(dtype=float)}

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
            if not valid_mask.any() and not coal_or_zero_phi.any():
                raise ValueError(
                    "No valid PHIT, VCLAY, and VSILT rows found in selected interval"
                )
            b_arg = None if (req.auto_B or req.B is None) else float(req.B)
            if b_arg is None and choo_continuous_m_used and m_calc_s is not None:
                m_for_stats = (
                    m_calc_s[valid_mask].to_numpy(dtype=float)
                    if valid_mask.any()
                    else m_calc_s.dropna().to_numpy(dtype=float)
                )
                b_for_stats = m_for_stats * ((2.0 / float(req.C)) + 1.0) + 2.0
                if b_for_stats.size > 0 and np.any(np.isfinite(b_for_stats)):
                    choo_b_effective = round(float(np.nanmedian(b_for_stats)), 4)
                    choo_b_p10 = round(float(np.nanpercentile(b_for_stats, 10)), 4)
                    choo_b_p90 = round(float(np.nanpercentile(b_for_stats, 90)), 4)
                if valid_mask.any():
                    perm_v = choo_permeability(
                        vclay_eval[valid_mask].to_numpy(dtype=float),
                        vsilt[valid_mask].to_numpy(dtype=float),
                        phit_eval[valid_mask].to_numpy(dtype=float),
                        m=m_calc_s[valid_mask].to_numpy(dtype=float),
                        **choo_prefactor_kw(valid_mask),
                        B=None,
                        C=req.C,
                        c_clay=req.c_clay,
                        c_silt=req.c_silt,
                    )
                    perm_s.loc[valid_mask] = np.asarray(perm_v, dtype=float).ravel()
            else:
                choo_continuous_m_used = False
                choo_b_effective = (
                    round(float(req.m) * ((2.0 / float(req.C)) + 1.0) + 2.0, 4)
                    if b_arg is None
                    else round(b_arg, 4)
                )
                if valid_mask.any():
                    perm_v = choo_permeability(
                        vclay_eval[valid_mask].to_numpy(dtype=float),
                        vsilt[valid_mask].to_numpy(dtype=float),
                        phit_eval[valid_mask].to_numpy(dtype=float),
                        m=req.m,
                        **choo_prefactor_kw(valid_mask),
                        B=b_arg,
                        C=req.C,
                        c_clay=req.c_clay,
                        c_silt=req.c_silt,
                    )
                    perm_s.loc[valid_mask] = np.asarray(perm_v, dtype=float).ravel()

        elif method in ("timur", "tixier", "coates", "morris_biggs"):
            assert swirr_s is not None
            valid_mask = (
                phit_eval.notna() & (phit_eval > 0) & swirr_s.notna() & (swirr_s > 0)
            )
            if not valid_mask.any() and not coal_or_zero_phi.any():
                raise ValueError(
                    f"No valid {active_phi_col} and Swirr rows found in selected interval"
                )
            if valid_mask.any():
                phit_v = phit_eval[valid_mask].to_numpy(dtype=float)
                swirr_v = swirr_s[valid_mask].to_numpy(dtype=float)
                if method == "timur":
                    perm_v = timur_permeability(
                        phit_v,
                        swirr_v,
                        a=req.timur_a,
                        b=req.timur_b,
                        c=req.timur_c,
                    )
                elif method == "tixier":
                    perm_v = tixier_permeability(phit_v, swirr_v, C=req.tixier_c)
                elif method == "coates":
                    perm_v = coates_permeability(
                        phit_v,
                        swirr_v,
                        a=req.coates_a,
                        b=req.coates_b,
                        c=req.coates_c,
                    )
                else:
                    c_arr, mb_fluid_summary = _resolve_morris_biggs_c(
                        df, valid_mask, req
                    )
                    perm_v = morris_biggs_permeability(phit_v, c_arr, swirr_v)
                perm_s.loc[valid_mask] = np.asarray(perm_v, dtype=float).ravel()

        elif method == "morris_biggs_modified":
            assert swirr_s is not None
            pt_tot = (
                pd.to_numeric(df["PHIT"], errors="coerce").fillna(phit_eval)
                if (not use_ts and "PHIT" in df.columns)
                else phit_eval
            )
            pe_eff = (
                pd.to_numeric(df["PHIE"], errors="coerce").fillna(pt_tot)
                if (not use_ts and "PHIE" in df.columns)
                else phit_eval
            )
            if ctx["matrix_porosity_used"] and "PHI_VUG" in df.columns:
                vug_s = (
                    pd.to_numeric(df["PHI_VUG"], errors="coerce")
                    .fillna(0.0)
                    .clip(lower=0.0)
                )
                pt_tot = (pt_tot - vug_s).clip(lower=0.0)
                pe_eff = (pe_eff - vug_s).clip(lower=0.0)
            pe_eff = pd.concat([pe_eff, pt_tot], axis=1).min(axis=1, skipna=False)
            cbw_s = (pt_tot - pe_eff).clip(lower=0.0)
            if ctx["active_phi_basis"] == "effective":
                vbwi_s = (cbw_s + pe_eff * swirr_s).clip(lower=1e-4)
            else:
                vbwi_s = np.maximum(cbw_s, pt_tot * swirr_s).clip(lower=1e-4)
            valid_mask = (
                pt_tot.notna()
                & (pt_tot > 0)
                & pe_eff.notna()
                & (pe_eff > 0)
                & vbwi_s.notna()
                & (vbwi_s > 0)
            )
            if not valid_mask.any() and not coal_or_zero_phi.any():
                raise ValueError(
                    "No valid PHIT, PHIE, and Vbwi rows found in selected interval"
                )
            if valid_mask.any():
                perm_v = morris_biggs_modified_permeability(
                    pt_tot[valid_mask].to_numpy(dtype=float),
                    pe_eff[valid_mask].to_numpy(dtype=float),
                    vbwi_s[valid_mask].to_numpy(dtype=float),
                    C=req.mbm_c,
                )
                perm_s.loc[valid_mask] = np.asarray(perm_v, dtype=float).ravel()

        elif method == "kozeny_carman":
            valid_mask = phit_eval.notna() & (phit_eval > 0) & (phit_eval < 1.0)
            if not valid_mask.any() and not coal_or_zero_phi.any():
                raise ValueError("No valid PHIT rows found in selected interval")
            if valid_mask.any():
                phit_v = phit_eval[valid_mask].to_numpy(dtype=float)
                perm_v = kozeny_carman_permeability(phit_v, S=req.s)
                perm_s.loc[valid_mask] = np.asarray(perm_v, dtype=float).ravel()
        else:
            raise ValueError(f"Unsupported permeability method: {req.method}")

        if use_ts:
            # Horizontal thin-bed permeability: kh = (1 - Vsh_lam) * k_sand
            perm_s = perm_s * (1.0 - vsh_lam_s)

        if req.perm_min is not None or req.perm_max is not None:
            finite_mask = perm_s.notna() & np.isfinite(perm_s)
            if finite_mask.any():
                perm_s.loc[finite_mask] = perm_s.loc[finite_mask].clip(
                    lower=req.perm_min, upper=req.perm_max
                )

        if coal_or_zero_phi.any():
            perm_s.loc[coal_or_zero_phi] = 0.001

        out_df = pd.DataFrame(
            {
                "DEPTH": df["DEPTH"],
                "PHIT": phit,
                "PERM": perm_s,
                "CPERM": cperm_s,
            }
        )
        swirr_buckles_emitted = False
        if (
            swirr_s is not None
            and swirr_info is not None
            and swirr_info.get("mode_used") == "buckles"
            and req.save_swirr_curve
        ):
            out_df["SWIRR_BUCKLES"] = swirr_s
            swirr_buckles_emitted = True

        core_mask = (
            (perm_s >= 1e-3) & (cperm_s >= 1e-3) & (~coal_or_zero_phi) & (~bh_mask)
        )
        core_metrics: Dict[str, Optional[float]] = {
            "count": int(core_mask.sum()),
            "log10_rmse": None,
            "log10_mae": None,
            "log10_bias": None,
            "factor_error": None,
            "rmse": None,
            "mae": None,
            "within_half_dec_pct": None,
            "within_one_dec_pct": None,
            "r2": None,
            "ccc": None,
            "pearson_r": None,
            "pearson_r2": None,
        }
        if core_mask.any():
            y_pred_log = np.log10(perm_s[core_mask].to_numpy(dtype=float))
            y_true_log = np.log10(cperm_s[core_mask].to_numpy(dtype=float))
            log_diff = y_pred_log - y_true_log
            rmse_val = round(float(np.sqrt(np.mean(log_diff**2))), 4)
            mae_raw = float(np.mean(np.abs(log_diff)))
            mae_val = round(mae_raw, 4)
            bias_val = round(float(np.mean(log_diff)), 4)
            core_metrics["log10_rmse"] = rmse_val
            core_metrics["log10_mae"] = mae_val
            core_metrics["log10_bias"] = bias_val
            core_metrics["factor_error"] = round(float(10.0**mae_raw), 2)
            core_metrics["rmse"] = rmse_val
            core_metrics["mae"] = mae_val
            core_metrics["within_half_dec_pct"] = round(
                float(100.0 * np.mean(np.abs(log_diff) <= 0.5)), 1
            )
            core_metrics["within_one_dec_pct"] = round(
                float(100.0 * np.mean(np.abs(log_diff) <= 1.0)), 1
            )
            if len(y_true_log) > 1:
                ss_res = float(np.sum(log_diff**2))
                ss_tot = float(np.sum((y_true_log - np.mean(y_true_log)) ** 2))
                if ss_tot > 1e-12:
                    core_metrics["r2"] = round(float(1.0 - ss_res / ss_tot), 4)
                var_x = float(np.var(y_true_log))
                var_y = float(np.var(y_pred_log))
                cov_xy = float(
                    np.mean(
                        (y_true_log - np.mean(y_true_log))
                        * (y_pred_log - np.mean(y_pred_log))
                    )
                )
                ccc_denom = (
                    var_x
                    + var_y
                    + (float(np.mean(y_true_log)) - float(np.mean(y_pred_log))) ** 2
                )
                if ccc_denom > 1e-12:
                    core_metrics["ccc"] = round(
                        float(max(-1.0, min(1.0, 2.0 * cov_xy / ccc_denom))), 4
                    )
                if var_x > 1e-12 and var_y > 1e-12:
                    r_val = float(max(-1.0, min(1.0, cov_xy / np.sqrt(var_x * var_y))))
                    core_metrics["pearson_r"] = round(r_val, 4)
                    core_metrics["pearson_r2"] = round(r_val**2, 4)

        save_cols = ["DEPTH", "PERM"]
        if swirr_buckles_emitted:
            save_cols.append("SWIRR_BUCKLES")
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
            saved_rows = _save_curves_to_well(
                project_id, well_name, save_df, clear_nulls=True
            )
        else:
            _update_in_memory_well_cache(
                project_id, well_name, out_df.loc[perm_s.notna(), save_cols]
            )

        _record_well_model_config(
            project_id,
            well_name,
            {
                "perm_model_key": method,
                "perm_provenance": {
                    "method": method,
                    "porosity_curve": active_phi_col,
                    "sat_basis": basis_contract.basis,
                    "use_thomas_stieber": use_ts,
                    "matrix_porosity_used": ctx["matrix_porosity_used"],
                    "swirr_buckles_saved": bool(swirr_buckles_emitted and req.save),
                    "swirr_info": swirr_info,
                    "choo_b_effective": choo_b_effective,
                    "choo_b_p10": choo_b_p10,
                    "choo_b_p90": choo_b_p90,
                    "choo_continuous_m_used": choo_continuous_m_used,
                    "choo_rg_info": choo_rg_info,
                    "mb_fluid_summary": mb_fluid_summary,
                },
            },
            persist_db=bool(req.save),
        )

        perm_inputs: Dict[str, tuple[str, Any]] = {}
        if active_phi_col and active_phi_col in df.columns:
            perm_inputs["porosity"] = (active_phi_col, df[active_phi_col])
        elif "PHIT" in df.columns:
            perm_inputs["porosity"] = ("PHIT", df["PHIT"])
        if swirr_s is not None:
            perm_inputs["swirr"] = (
                str(
                    (swirr_info or {}).get("curve")
                    or (swirr_info or {}).get("source")
                    or "SWIRR"
                ),
                swirr_s,
            )
        if rg_nm_s is not None and choo_rg_info and choo_rg_info.get("curve"):
            perm_inputs["grain_radius"] = (str(choo_rg_info["curve"]), rg_nm_s / 1000.0)
        if "VCLAY" in df.columns:
            perm_inputs["clay_volume"] = ("VCLAY", df["VCLAY"])
        elif "VSHALE" in df.columns:
            perm_inputs["shale_volume"] = ("VSHALE", df["VSHALE"])
        perm_warnings: List[str] = []
        if isinstance(swirr_info, dict):
            for w in swirr_info.get("warnings") or []:
                perm_warnings.append(str(w))
        perm_core_parity: Optional[Dict[str, Any]] = None
        if isinstance(core_metrics, dict) and core_metrics.get("count"):
            perm_core_parity = {
                "curve": "CPERM",
                "n": core_metrics.get("count"),
                "r2": core_metrics.get("r2_log10")
                if core_metrics.get("r2_log10") is not None
                else core_metrics.get("r2"),
                "rmse": core_metrics.get("rmse_log10")
                if core_metrics.get("rmse_log10") is not None
                else core_metrics.get("rmse"),
                "basis": "log10(mD)",
            }
        perm_anchors = ["sw-step-5-perm", "method-perm-empirical-models"]
        if swirr_s is not None:
            perm_anchors.append("method-perm-swirr-sources")
        perm_params_used: Dict[str, Any] = {
            "method": {"value": method, "origin": "user"},
            "porosity_curve": {
                "value": active_phi_col,
                "origin": "calibrated" if ctx["matrix_porosity_used"] else "user",
            },
            "matrix_porosity_only": {
                "value": bool(ctx["matrix_porosity_used"]),
                "origin": "user",
            },
            "use_thomas_stieber": {"value": bool(use_ts), "origin": "user"},
        }
        if isinstance(swirr_info, dict) and swirr_info.get("source"):
            perm_params_used["swirr_source"] = {
                "value": swirr_info.get("source"),
                "origin": "calibrated"
                if swirr_info.get("source") in ("curve", "buckles", "scal")
                else "user",
            }
        if choo_b_effective is not None:
            perm_params_used["choo_b_effective"] = {
                "value": round(float(choo_b_effective), 4),
                "origin": "calibrated" if choo_continuous_m_used else "user",
            }
        if choo_rg_info:
            perm_params_used["choo_prefactor_source"] = {
                "value": choo_rg_info.get("source"),
                "origin": "user",
            }
            perm_params_used["choo_rg_um_p50"] = {
                "value": choo_rg_info.get("rg_um_p50"),
                "origin": "calibrated" if choo_rg_info.get("curve") else "user",
            }
        if mb_fluid_summary:
            perm_params_used["mb_fluid_phase"] = {
                "value": (
                    mb_fluid_summary.get("dominant_phase")
                    or mb_fluid_summary.get("mode")
                    if isinstance(mb_fluid_summary, dict)
                    else str(mb_fluid_summary)
                ),
                "origin": "fluid_system",
            }
        perm_provenance_env = record_workspace_calc_provenance(
            project_id=project_id,
            well_name=well_name,
            module="permeability",
            method=str(method),
            persist=bool(req.save),
            ssot_anchor=perm_anchors[0],
            ssot_anchors=perm_anchors,
            params_used=perm_params_used,
            input_series=perm_inputs,
            output_series={"PERM": perm_s},
            output_curve_names=[
                c for c in save_cols if c not in ("DEPTH", "PHIT", "VCLAY", "VSILT")
            ],
            units={
                "PERM": "mD",
                "porosity_curve": "v/v",
                "grain_radius": "um",
                "choo_rg_um_p50": "um",
            },
            qc=compute_qc_counts(perm_s, clip_min=1e-4, clip_max=1e5),
            warnings=perm_warnings,
            basis=basis_contract.basis,
            scope=build_scope_metadata(
                min_depth=req.min_depth,
                max_depth=req.max_depth,
                zones=req.zones,
                n_rows=len(df),
            ),
            core_parity=perm_core_parity,
        )

        return _sanitize_for_json(
            {
                "well_name": well_name,
                "method": method,
                "sat_basis": basis_contract.basis,
                "porosity_curve": active_phi_col,
                "matrix_porosity_used": ctx["matrix_porosity_used"],
                "swirr_buckles_emitted": swirr_buckles_emitted,
                "choo_b_effective": choo_b_effective,
                "choo_b_p10": choo_b_p10,
                "choo_b_p90": choo_b_p90,
                "choo_continuous_m_used": choo_continuous_m_used,
                "choo_rg_info": choo_rg_info,
                "mb_fluid_summary": mb_fluid_summary,
                "swirr_info": swirr_info,
                "swirr_used": swirr_s.tolist() if swirr_s is not None else None,
                "saved": req.save,
                "saved_rows": saved_rows,
                "core_metrics": core_metrics,
                "stats": {"PERM": _curve_summary_stats(perm_s)},
                "provenance": perm_provenance_env,
                **dataframe_to_columnar(out_df),
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Permeability calculation failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/permeability/calibrate",
    summary="Calibrate active empirical permeability equation to matched core CPERM in log10(mD) space",
)
def workspace_permeability_calibrate(
    project_id: int, well_name: str, req: WorkspacePermeabilityCalibrateRequest
) -> Dict[str, Any]:
    """Fit empirical permeability constants to core permeability (CPERM) on non-coal, non-badhole samples."""
    try:
        if req.method.lower() == "choo" and req.choo_prefactor_source == "rg_curve":
            raise ValueError(
                "Core calibration fits a constant Choo prefactor A; it is not available "
                "with a depth-varying grain-size curve. Switch the prefactor source to "
                "'A' or constant rg to calibrate."
            )
        ctx = _prepare_perm_context(project_id, well_name, req)
        df = ctx["df"]
        method = ctx["method"]
        phit_eval = ctx["phit_eval"]
        use_ts = ctx["use_ts"]
        vsh_lam_s = ctx["vsh_lam_s"]
        coal_or_zero_phi = ctx["coal_or_zero_phi"]
        bh_mask = ctx["bh_mask"]
        cperm_s = ctx["cperm_s"]
        swirr_s = ctx["swirr_s"]
        swirr_info = ctx["swirr_info"]

        fit_mask = (
            cperm_s.notna() & (cperm_s >= 1e-3) & (~coal_or_zero_phi) & (~bh_mask)
        )
        if not fit_mask.any():
            raise ValueError(
                "No valid core permeability (CPERM) plugs found in the active interval (excluding badhole/coal)."
            )

        vclay_arr = None
        vsilt_arr = None
        phie_arr = None
        vbwi_arr = None
        mb_c_arr = None
        m_cal_arr = None
        phi_cal_arr = phit_eval[fit_mask].to_numpy(dtype=float)

        if method == "choo":
            if "VCLAY" not in df.columns and "VSHALE" in df.columns:
                df["VCLAY"] = df["VSHALE"]
            if "VSILT" not in df.columns and "VCLAY" in df.columns:
                df["VSILT"] = 0.0
            if "VCLAY" not in df.columns or "VSILT" not in df.columns:
                raise ValueError(
                    "VCLAY and VSILT curves are required to calibrate Choo permeability."
                )
            vclay = pd.to_numeric(df["VCLAY"], errors="coerce")
            vclay_eval = (
                pd.to_numeric(df["VSH_DIS"], errors="coerce").fillna(vclay)
                if (use_ts and "VSH_DIS" in df.columns)
                else vclay
            )
            vsilt = pd.to_numeric(df["VSILT"], errors="coerce")
            vclay_arr = vclay_eval[fit_mask].to_numpy(dtype=float)
            vsilt_arr = vsilt[fit_mask].to_numpy(dtype=float)
            if ctx.get("choo_continuous_m_used") and ctx.get("m_calc_s") is not None:
                m_cal_arr = ctx["m_calc_s"][fit_mask].to_numpy(dtype=float)
        elif method == "morris_biggs" and str(req.mb_fluid or "").lower() == "auto":
            mb_c_arr, _ = _resolve_morris_biggs_c(df, fit_mask, req)
        elif method == "morris_biggs_modified":
            assert swirr_s is not None
            pt_tot = (
                pd.to_numeric(df["PHIT"], errors="coerce").fillna(phit_eval)
                if (not use_ts and "PHIT" in df.columns)
                else phit_eval
            )
            pe_eff = (
                pd.to_numeric(df["PHIE"], errors="coerce").fillna(pt_tot)
                if (not use_ts and "PHIE" in df.columns)
                else phit_eval
            )
            if ctx["matrix_porosity_used"] and "PHI_VUG" in df.columns:
                vug_s = (
                    pd.to_numeric(df["PHI_VUG"], errors="coerce")
                    .fillna(0.0)
                    .clip(lower=0.0)
                )
                pt_tot = (pt_tot - vug_s).clip(lower=0.0)
                pe_eff = (pe_eff - vug_s).clip(lower=0.0)
            pe_eff = pd.concat([pe_eff, pt_tot], axis=1).min(axis=1, skipna=False)
            cbw_s = (pt_tot - pe_eff).clip(lower=0.0)
            if ctx["active_phi_basis"] == "effective":
                vbwi_s = (cbw_s + pe_eff * swirr_s).clip(lower=1e-4)
            else:
                vbwi_s = np.maximum(cbw_s, pt_tot * swirr_s).clip(lower=1e-4)
            phi_cal_arr = pt_tot[fit_mask].to_numpy(dtype=float)
            phie_arr = pe_eff[fit_mask].to_numpy(dtype=float)
            vbwi_arr = vbwi_s[fit_mask].to_numpy(dtype=float)

        cal = calibrate_empirical_permeability(
            method=method,
            cperm=cperm_s[fit_mask].to_numpy(dtype=float),
            phi=phi_cal_arr,
            swirr=(
                swirr_s[fit_mask].to_numpy(dtype=float) if swirr_s is not None else None
            ),
            vclay=vclay_arr,
            vsilt=vsilt_arr,
            vsh_lam=vsh_lam_s[fit_mask].to_numpy(dtype=float) if use_ts else None,
            phie=phie_arr,
            vbwi=vbwi_arr,
            mb_c_array=mb_c_arr,
            m_array=m_cal_arr,
            use_thomas_stieber=use_ts,
            fit_exponents=bool(req.fit_exponents),
            current_params={
                "m": req.m,
                "A": (
                    choo_prefactor_from_grain_radius(float(req.rg_um) * 1000.0)
                    if method == "choo" and req.choo_prefactor_source == "rg_constant"
                    else req.A
                ),
                "B": req.B,
                "C": req.C,
                "auto_B": req.auto_B,
                "c_clay": req.c_clay,
                "c_silt": req.c_silt,
                "s": req.s,
                "timur_a": req.timur_a,
                "timur_b": req.timur_b,
                "timur_c": req.timur_c,
                "coates_a": req.coates_a,
                "coates_b": req.coates_b,
                "coates_c": req.coates_c,
                "tixier_c": req.tixier_c,
                "mbm_c": req.mbm_c,
                "mb_c": (
                    79.0
                    if req.mb_fluid == "gas"
                    else (250.0 if req.mb_fluid == "oil" else req.mb_c)
                ),
            },
        )
        if method == "morris_biggs" and "mb_c" in cal.get("calibrated_params", {}):
            cal["calibrated_params"]["mb_fluid"] = "custom"
        cal_params = cal.get("calibrated_params", {})
        if (
            method == "choo"
            and req.choo_prefactor_source == "rg_constant"
            and isinstance(cal_params.get("A"), (int, float))
            and cal_params["A"] > 0
        ):
            # Express the calibrated prefactor as an apparent grain radius (Choo 2010 eq. 9)
            cal_params["rg_um"] = round(
                choo_grain_radius_from_prefactor(float(cal_params["A"])), 2
            )

        return _sanitize_for_json(
            {
                "well_name": well_name,
                "porosity_curve": ctx["active_phi_col"],
                "swirr_info": swirr_info,
                **cal,
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Permeability calibration failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/dst_kh_comparison",
    summary="Compare DST / well-test kh against log-derived permeability kh",
)
def workspace_dst_kh_comparison(
    project_id: int, well_name: str, req: WorkspaceDstKhRequest
) -> Dict[str, Any]:
    """Compare per-test kh (mD.m) with sum(PERM*dz) over each test interval.

    Uses TVD step when a survey/TVD curve is present (matching dynamic_model.py),
    falling back to MD for vertical wells or wells without a survey.
    PERM is never modified; when `save` and `apply_names` are given, a separate PERM_DST
    curve is written with the multiplier applied inside the selected test intervals only.
    """
    try:
        df = _get_filtered_well_df(project_id, well_name)
        if req.perm_values is None:
            if (
                "PERM" not in df.columns
                or not pd.to_numeric(df["PERM"], errors="coerce").notna().any()
            ):
                raise ValueError("PERM curve not found. Run permeability first.")
            perm = pd.to_numeric(df["PERM"], errors="coerce").to_numpy(dtype=float)
        else:
            depth = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
            if req.perm_depths is None or len(req.perm_values) != len(df):
                raise ValueError(
                    "Current PERM curve and depths must match the well depth grid."
                )
            perm_depths = pd.to_numeric(
                pd.Series(req.perm_depths), errors="coerce"
            ).to_numpy(dtype=float)
            if len(perm_depths) != len(depth) or not np.allclose(
                perm_depths, depth, rtol=0.0, atol=1e-4, equal_nan=True
            ):
                raise ValueError(
                    "Current PERM curve depth grid does not match well data."
                )
            perm = pd.to_numeric(pd.Series(req.perm_values), errors="coerce").to_numpy(
                dtype=float
            )
            if not np.isfinite(perm).any():
                raise ValueError("Current PERM curve has no finite values.")

        perf_rows = req.perforations
        if perf_rows is None:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well_obj = proj.get_well(resolve_db_well_name(project_id, well_name))
                perf_rows = well_obj.get_perforations().to_dict(orient="records")

        test_fields = [c[0] for c in db_models.PERFORATION_TEST_COLUMNS]
        text_field_set = {c[0] for c in db_models.PERFORATION_TEST_COLUMNS if c[2]}
        clean_perfs = []
        for p in perf_rows or []:
            if not isinstance(p, dict):
                continue
            top_val = _clean_perf_test_value(p.get("top"), False)
            bot_val = _clean_perf_test_value(p.get("bottom"), False)
            if top_val is None or bot_val is None:
                continue
            clean_perfs.append(
                {
                    **{
                        f: _clean_perf_test_value(p.get(f), f in text_field_set)
                        for f in test_fields
                    },
                    "name": str(p.get("name") or ""),
                    "top": float(top_val),
                    "bottom": float(bot_val),
                }
            )

        phi_cols = ("PHIE", "PHIT")
        sw_cols = ("SWT", "SWE", "SW")
        try:
            basis_contract = _resolve_project_basis_contract(project_id, req.sat_basis)
            if basis_contract.basis == "effective":
                phi_cols = ("PHIE", "PHIT")
                sw_cols = ("SWE", "SWT", "SW")
            else:
                phi_cols = ("PHIT", "PHIE")
                sw_cols = ("SWT", "SWE", "SW")
        except Exception:
            if str(req.sat_basis or "").strip().lower() == "effective":
                phi_cols = ("PHIE", "PHIT")
                sw_cols = ("SWE", "SWT", "SW")

        depth = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
        tvd: Optional[np.ndarray] = None
        if req.use_tvd:
            for c in ("TVD", "TVDSS", "TVD_SS", "DEPT_TVDSS", "DEPTH_TVDSS"):
                if c in df.columns:
                    cand = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
                    if int(np.isfinite(cand).sum()) >= 2:
                        tvd = cand
                        break

        net_mask = build_net_mask(
            df,
            req.phie_min,
            req.vsh_max,
            req.sw_max,
            phi_cols=phi_cols,
            sw_cols=sw_cols,
        )
        results = compare_tests(
            clean_perfs, depth, perm, net_mask, use_net=req.use_net, tvd=tvd
        )

        saved_rows = 0
        applied: List[str] = []
        perm_dst_out: Optional[Dict[str, Any]] = None
        if req.save and req.apply_names:
            wanted = {str(n).strip() for n in req.apply_names}
            perm_dst = perm.copy()
            for r in results:
                r_name = str(r["name"] or "").strip()
                if r_name in wanted and r["usable"]:
                    zone = np.zeros(len(depth), dtype=bool)
                    for iv in r.get("intervals") or [
                        {"top": r["top"], "bottom": r["bottom"]}
                    ]:
                        zone |= (depth >= float(iv["top"])) & (
                            depth <= float(iv["bottom"])
                        )
                    perm_dst[zone] = perm_dst[zone] * float(r["multiplier"])
                    applied.append(r["name"])
            if applied:
                out_df = pd.DataFrame({"DEPTH": depth, "PERM_DST": perm_dst})
                saved_rows = _save_curves_to_well(
                    project_id, well_name, out_df.loc[np.isfinite(perm_dst)]
                )
                perm_dst_out = {
                    "DEPTH": depth.tolist(),
                    "PERM_DST": perm_dst.tolist(),
                }

        thickness_basis = (
            "TVD"
            if results and all(r.get("thickness_basis") == "TVD" for r in results)
            else (
                "MIXED"
                if any(r.get("thickness_basis") == "TVD" for r in results)
                else "MD"
            )
        )
        return _sanitize_for_json(
            {
                "well_name": well_name,
                "basis": "NET" if (req.use_net and net_mask is not None) else "GROSS",
                "thickness_basis": thickness_basis,
                "net_cutoffs": {
                    "phie_min": req.phie_min,
                    "vsh_max": req.vsh_max,
                    "sw_max": req.sw_max,
                },
                "units": {"kh": "mD.m", "thickness": "m"},
                "results": results,
                "applied": applied,
                "saved_rows": saved_rows,
                "data": perm_dst_out,
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"DST kh comparison failed: {e}"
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
        if req.choo_prefactor_source == "rg_curve" and req.rg_curve:
            # Isolated evaluations skip DB unit lookup, so pin the stored rg unit here.
            _, stored_units = _load_well_depth_and_curve_units(project_id, well_name)
            stored_rg_unit = _effective_stored_unit(
                stored_units.get(str(req.rg_curve).strip().upper(), "")
            )
            if stored_rg_unit:
                req = req.model_copy(update={"rg_curve_unit": stored_rg_unit})
        curves: Dict[str, Any] = {}
        errors: Dict[str, str] = {}
        phit_out: Optional[List[Any]] = None
        swirr_info_out: Optional[Dict[str, Any]] = None
        swirr_used_out: Optional[List[Any]] = None
        porosity_curve_out: Optional[str] = None
        sat_basis_out: Optional[str] = None
        mb_fluid_summary_out: Optional[str] = None
        for method in (
            "choo",
            "kozeny_carman",
            "timur",
            "tixier",
            "coates",
            "morris_biggs",
            "morris_biggs_modified",
        ):
            isolated = _IsolatedEvaluation(project_id, well_name, baseline.copy())
            token = _isolated_evaluation.set(isolated)
            try:
                result = workspace_permeability(
                    project_id,
                    well_name,
                    req.model_copy(update={"method": method, "save": False}),
                )
                curves[method] = result["data"]["PERM"]
                if phit_out is None and "PHIT" in result["data"]:
                    phit_out = result["data"]["PHIT"]
                if porosity_curve_out is None and method != "choo":
                    porosity_curve_out = result.get("porosity_curve")
                if sat_basis_out is None:
                    sat_basis_out = result.get("sat_basis")
                if swirr_info_out is None and result.get("swirr_info"):
                    swirr_info_out = result["swirr_info"]
                if swirr_used_out is None and result.get("swirr_used") is not None:
                    swirr_used_out = result["swirr_used"]
                if method == "morris_biggs" and result.get("mb_fluid_summary"):
                    mb_fluid_summary_out = result["mb_fluid_summary"]
            except HTTPException as exc:
                if exc.status_code != 400:
                    raise
                errors[method] = str(exc.detail)
            finally:
                _isolated_evaluation.reset(token)

        diag_df = _merge_request_fallback_curves(
            baseline.copy(),
            depths=req.depths,
            curve_arrays={
                "PHIT": req.phit,
                "PHIE": req.phie,
                "VCLAY": req.vclay,
                "VSHALE": req.vshale,
                "VSILT": req.vsilt,
                "PHIT_SAND": req.phit_sand,
                "VSH_LAM": req.vsh_lam,
                "VSH_DIS": req.vsh_dis,
                "VSH_STR": req.vsh_str,
            },
        )

        def _num_col(col_name: str) -> Optional[List[Any]]:
            if col_name not in diag_df.columns:
                return None
            s = pd.to_numeric(diag_df[col_name], errors="coerce")
            return s.tolist() if s.notna().any() else None

        phit_diag = _num_col("PHIT") or phit_out
        phie_out = _num_col("PHIE")
        coal_mask = pd.Series(False, index=diag_df.index, dtype=bool)
        if "COAL_FLAG" in diag_df.columns:
            coal_mask = coal_mask | (
                pd.to_numeric(diag_df["COAL_FLAG"], errors="coerce").fillna(0.0) >= 0.5
            )
        if "VCOAL" in diag_df.columns:
            coal_mask = coal_mask | (
                pd.to_numeric(diag_df["VCOAL"], errors="coerce").fillna(0.0) >= 0.5
            )
        gas_mask = pd.Series(False, index=diag_df.index, dtype=bool)
        if "GAS_FLAG" in diag_df.columns:
            gas_mask = gas_mask | (
                pd.to_numeric(diag_df["GAS_FLAG"], errors="coerce").fillna(0.0) >= 0.5
            )
        if "FLUID_TYPE" in diag_df.columns:
            ft_s = diag_df["FLUID_TYPE"].astype(str).str.strip().str.lower()
            gas_mask = gas_mask | ft_s.isin(
                ("gas", "g", "condensate", "gas_condensate")
            )
        return _sanitize_for_json(
            {
                "depth": diag_df["DEPTH"].tolist(),
                "curves": curves,
                "errors": errors,
                "vshale": _comparison_vshale(diag_df, req.lithology_model),
                "vclay": _num_col("VCLAY"),
                "vsilt": _num_col("VSILT"),
                "vsh_lam": _num_col("VSH_LAM") if req.use_thomas_stieber else None,
                "phit": phit_diag,
                "phie": phie_out,
                "phit_sand": _num_col("PHIT_SAND") if req.use_thomas_stieber else None,
                "swt": _num_col("SWT"),
                "swe": _num_col("SWE"),
                "coal_mask": coal_mask.astype(bool).tolist(),
                "gas_mask": gas_mask.astype(bool).tolist() if gas_mask.any() else None,
                "swirr_used": swirr_used_out,
                "swirr_info": swirr_info_out,
                "porosity_curve": porosity_curve_out,
                "sat_basis": sat_basis_out,
                "mb_fluid_summary": mb_fluid_summary_out,
            }
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
