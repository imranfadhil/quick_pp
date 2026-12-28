"""Workspace compute submodule: rock_typing."""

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
    _get_merged_dataframe_sync,
    _sanitize_for_json,
    get_project_poro_sat_basis,
)
from quick_pp.app.backend.services.provenance import record_project_calc_provenance
from quick_pp.app.backend.services.rock_typing import (
    _compute_fzi_data_sync,
    _resolve_vsh_series,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.database import objects as db_objects
from quick_pp.porosity import calc_secondary_porosity
from quick_pp.rock_type import (
    apply_lucia_rfn_override,
    calc_fzi,
    calc_r35,
    calc_rfn,
    compute_facies_drt_comparison,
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

from ._common import (
    _compute_well_non_res_mask,
    _ephemeral_well_configs,
    _filter_fzi_data_by_wells,
    _normalize_drt_method,
    _resolve_project_basis_contract,
    _save_curves_to_well,
    _update_in_memory_well_cache,
)
from ._schemas import (
    WorkspaceRockTypingRequest,
    WorkspaceRtSaveModelRequest,
)

router = APIRouter()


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
    basis_contract = _resolve_project_basis_contract(project_id, req.log_poro_curve)
    log_poro_curve = basis_contract.phi_col
    mismatch_curve = _resolve_project_basis_contract(
        project_id, req.poro_mismatch_curve or req.log_poro_curve
    ).phi_col
    raw_fzi_data = _compute_fzi_data_sync(
        project_id,
        dt_matrix=req.dt_matrix,
        dt_fluid=req.dt_fluid,
        data_source=data_source,
        vsh_curve=req.vsh_curve,
        log_poro_curve=log_poro_curve,
        exclude_badhole_core=req.exclude_badhole_core,
        exclude_poro_mismatch=req.exclude_poro_mismatch,
        poro_mismatch_curve=mismatch_curve,
        poro_mismatch_threshold=req.poro_mismatch_threshold,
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
    facies_raw = fzi_data.get("facies")
    facies_list: List[Optional[str]] = (
        [
            (
                str(fv).strip()
                if (
                    fv is not None
                    and not pd.isna(fv)
                    and str(fv).strip()
                    and str(fv).strip().lower() not in ("nan", "none")
                )
                else None
            )
            for fv in facies_raw
        ]
        if facies_raw and len(facies_raw) == len(well_names)
        else [None] * len(well_names)
    )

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
    well_dfs: List[pd.DataFrame] = []
    binned_lookup: Dict[Tuple[str, float], int] = {}
    ml_lookup: Dict[
        Tuple[str, float], Tuple[Optional[int], Optional[float], Optional[float]]
    ] = {}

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
        unevaluated_wells: List[str] = []
        total_well_samples = 0
        focused_well_samples = 0
        focused_min_depths: List[float] = []
        focused_max_depths: List[float] = []

        for wn in unique_wells:
            w_df = _get_merged_dataframe_sync(project_id, str(wn))
            if w_df.empty or "DEPTH" not in w_df.columns:
                continue
            has_eval_poro = any(
                c in w_df.columns
                and pd.to_numeric(w_df[c], errors="coerce").notna().any()
                for c in ("PHIT", "PHIE", "POROSITY", "POR", "PHIT_CONSTRUCTED")
            )
            has_eval_vsh = any(
                c in w_df.columns
                and pd.to_numeric(w_df[c], errors="coerce").notna().any()
                for c in ("VSHALE", "VSH", "VSH_GR", "VSH_DN", "VSH_TS", "VCLAY", "VCL")
            )
            if not has_eval_poro and not has_eval_vsh:
                unevaluated_wells.append(str(wn))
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
                for ccol_w in ("COAL_FLAG", "VCOAL", "TIGHT_FLAG"):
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
                unevaluated_well_set = set(unevaluated_wells)
                unevaluated_ml_total = 0
                unevaluated_ml_res_count = 0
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
                        if cw in unevaluated_well_set and prf_int is not None:
                            unevaluated_ml_total += 1
                            if prf_int >= 1:
                                unevaluated_ml_res_count += 1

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
                    "val_misclassified": clf_res.get("val_misclassified") or [],
                    "comparison": comparison,
                    "unevaluated_wells": unevaluated_wells,
                    "unevaluated_ml_total": int(unevaluated_ml_total),
                    "unevaluated_ml_res_count": int(unevaluated_ml_res_count),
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

    # Compute geological facies ordinal encoding (1..N, lower = better) & DRT comparison
    facies_comp = compute_facies_drt_comparison(
        facies_list=facies_list,
        rock_flags=rock_flags,
        phit=phit_arr,
        perm=perm_arr,
        fzi=fzi_arr,
        r35=r35_arr,
        indicator=active_arr,
        facies_rank_map=req.facies_rank_map,
        auto_rank_by=req.facies_auto_rank_by,
    )
    facies_codes: List[Optional[int]] = list(
        facies_comp.pop("facies_codes", [None] * len(well_names))
    )
    effective_facies_rank_map: Dict[str, int] = dict(facies_comp.get("rank_map") or {})
    effective_facies_rank_map_lower: Dict[str, int] = {
        k.lower(): v for k, v in effective_facies_rank_map.items()
    }
    has_facies_codes = any(fc is not None for fc in facies_codes)

    # Build full-well curve DataFrames so in-memory cache clears any stale flags outside the focused interval
    if well_dfs:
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
                if (
                    req.save_core_facies_code
                    and idx_row < len(facies_codes)
                    and facies_codes[idx_row] is not None
                ):
                    r_entry["CORE_FACIES_CODE"] = float(facies_codes[idx_row])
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
            cf_col_raw = (
                w_df_item["CORE_FACIES"].tolist()
                if "CORE_FACIES" in w_df_item.columns
                else [None] * len(d_col)
            )
            rf_col_vals: List[float] = []
            rf_cut_vals: List[float] = []
            rf_ml_vals: List[float] = []
            vdl_col_vals: List[float] = []
            ind_col_vals: List[float] = []
            fc_col_vals: List[float] = []
            for dv, is_f_row, is_nr_row, cf_raw in zip(
                d_col.tolist(), f_col, nr_col, cf_col_raw, strict=False
            ):
                if dv is None or pd.isna(dv):
                    rf_col_vals.append(np.nan)
                    rf_cut_vals.append(np.nan)
                    rf_ml_vals.append(np.nan)
                    vdl_col_vals.append(np.nan)
                    ind_col_vals.append(np.nan)
                    fc_col_vals.append(np.nan)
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
                ml_v = float(m_hit[0]) if (m_hit and m_hit[0] is not None) else np.nan
                vdl_v = float(m_hit[2]) if (m_hit and m_hit[2] is not None) else np.nan
                if not req.apply_classifier_propagation or prop_mode == "cutoff_only":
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
                fc_v = np.nan
                if req.save_core_facies_code:
                    if c_hit and "CORE_FACIES_CODE" in c_hit:
                        fc_v = float(c_hit["CORE_FACIES_CODE"])
                    elif cf_raw is not None and not pd.isna(cf_raw):
                        cf_s = str(cf_raw).strip()
                        mapped_fc = effective_facies_rank_map.get(
                            cf_s, effective_facies_rank_map_lower.get(cf_s.lower())
                        )
                        if mapped_fc is not None:
                            fc_v = float(mapped_fc)
                fc_col_vals.append(fc_v)

            upd_cols: Dict[str, Any] = {
                "DEPTH": w_df_item["DEPTH"].to_numpy(),
                "ROCK_FLAG": rf_col_vals,
                "ROCK_FLAG_CUTOFF": rf_cut_vals,
                "ROCK_FLAG_ML": rf_ml_vals,
                "VDL": vdl_col_vals,
            }
            if indicator_col:
                upd_cols[indicator_col] = ind_col_vals
            if req.save_core_facies_code and has_facies_codes:
                upd_cols["CORE_FACIES_CODE"] = fc_col_vals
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
            if (
                req.save_core_facies_code
                and idx_row < len(facies_codes)
                and facies_codes[idx_row] is not None
            ):
                row_dict["CORE_FACIES_CODE"] = float(facies_codes[idx_row])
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
            "core_exclusions": raw_fzi_data.get("core_exclusions"),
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
            "facies_comparison": facies_comp,
            "vsh_label": vsh_label,
            "direct_vsh_log_propagated": direct_vsh_log_prop,
            "classifier": classifier_diag,
            "models_status": get_saved_rt_classifiers_status(),
        },
        "provenance": record_project_calc_provenance(
            project_id=project_id,
            module="rock_typing",
            method=str(req.method or "fzi"),
            persist=bool(req.save),
            ssot_anchor="mw-step-3-rock-typing",
            ssot_anchors=[
                "mw-step-3-rock-typing",
                "method-rock-typing-methods",
                "method-rock-typing-cutoffs",
                "method-rt-classifier",
            ],
            params_used={
                "method": {"value": req.method, "origin": "user"},
                "data_source": {"value": data_source, "origin": "user"},
                "porosity_curve": {"value": log_poro_curve, "origin": "project"},
                "non_reservoir_gate": {
                    "value": bool(req.include_non_reservoir),
                    "origin": "user",
                },
                "cutoffs": {
                    "value": req.cutoffs or "auto",
                    "origin": "calibrated" if not req.cutoffs else "user",
                },
                **(
                    {
                        "facies_spearman_rho": {
                            "value": facies_comp.get("spearman_rho"),
                            "origin": "calibrated",
                        }
                    }
                    if isinstance(facies_comp, dict)
                    and facies_comp.get("spearman_rho") is not None
                    else {}
                ),
                **(
                    {
                        "classifier_cv_f1": {
                            "value": classifier_diag.get("cv_f1_weighted")
                            or classifier_diag.get("cv_f1"),
                            "origin": "calibrated",
                        },
                        "classifier_cv_scheme": {
                            "value": classifier_diag.get("cv_scheme")
                            or "GroupKFold (blind-well)",
                            "origin": "calibrated",
                        },
                    }
                    if isinstance(classifier_diag, dict)
                    and classifier_diag.get("trained")
                    else {}
                ),
            },
            output_curve_names=["ROCK_FLAG", "ROCK_FLAG_ML", "DRT", "FZI"],
            qc={
                "n_total": len(rock_flags),
                "n_valid": sum(1 for r in rock_flags if r is not None),
                "n_nan": sum(1 for r in rock_flags if r is None),
                "n_clipped": 0,
            },
            warnings=[],
            basis=get_project_poro_sat_basis(project_id),
            scope={
                "mode": "zones" if req.zones else "full_well",
                "zones": list(req.zones or []),
                "n_rows": len(rock_flags),
            },
        ),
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
            "facies": facies_list,
            "facies_codes": facies_codes,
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
    "/rock_typing/explain",
    summary="Inspect raw relationships between input log features, core datapoints, exclusions, and target DRT labels",
)
def workspace_rock_typing_explain(
    project_id: int, req: WorkspaceRockTypingRequest
) -> Dict[str, Any]:
    """Return core-depth feature distributions, discriminability scores, pairwise scatter points,
    CPORE vs. log porosity QC data, and per-RT summary statistics for RT classifier explainability."""
    try:
        return _sanitize_for_json(
            _execute_workspace_rock_typing_explain(project_id, req)
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Rock typing explainability failed: {e}"
        ) from e


def _execute_workspace_rock_typing_explain(
    project_id: int, req: WorkspaceRockTypingRequest
) -> Dict[str, Any]:
    from scipy import stats as scipy_stats
    from sklearn.feature_selection import mutual_info_classif

    from quick_pp.app.backend.services.rock_typing import _manual_exclusion_lookup
    from quick_pp.rock_type import (
        _extract_rt_classifier_features,
        _normalize_rt_feature_name,
    )

    data_source = (
        "log" if str(req.data_source or "core").strip().lower() == "log" else "core"
    )
    if data_source != "core":
        return {
            "supported": False,
            "data_source": data_source,
            "reason": "Core Explainability inspects core-depth datapoints (CPORE & CPERM) against input logs. Switch Target DRT Label Source to Core Data to use this view.",
        }

    method = _normalize_drt_method(req.method)
    qc_poro_curve = _resolve_project_basis_contract(
        project_id, req.poro_mismatch_curve or req.log_poro_curve
    ).phi_col
    poro_mismatch_threshold = max(0.0, float(req.poro_mismatch_threshold))

    with get_db() as session:
        proj_tmp = db_objects.Project.load(session, project_id=project_id)
        all_proj_wells = [str(w) for w in proj_tmp.get_well_names()]

    if req.well_names:
        allowed_set = {str(w) for w in req.well_names}
        target_wells = [w for w in all_proj_wells if w in allowed_set]
    else:
        target_wells = all_proj_wells

    if not target_wells:
        raise ValueError(f"No wells found for project {project_id}")

    # Determine ordered requested features
    if req.selected_features is not None and len(req.selected_features) > 0:
        requested_features: List[str] = []
        for sf in req.selected_features:
            nf = _normalize_rt_feature_name(sf)
            if nf and nf not in requested_features:
                requested_features.append(nf)
    else:
        requested_features = ["GR", "NPHI", "RHOB", "LOG_RT"]
        if req.include_pef:
            requested_features.append("PEF")
        if req.include_vdl:
            requested_features.append("VDL")

    manual_lookup = _manual_exclusion_lookup(project_id)
    has_zone_or_depth_filter = bool(
        req.zones or req.min_depth is not None or req.max_depth is not None
    )

    raw_rows: List[Dict[str, Any]] = []
    for wn in target_wells:
        w_df = _get_merged_dataframe_sync(project_id, wn)
        if w_df.empty or "DEPTH" not in w_df.columns:
            continue

        w_copy, f_mask, _ = _populate_well_zones_and_focused_mask(
            project_id=project_id,
            well_name=wn,
            w_df=w_df,
            req_zones=req.zones,
            req_min_depth=req.min_depth,
            req_max_depth=req.max_depth,
            propagate_focused_only=has_zone_or_depth_filter,
            proj_obj=None,
        )

        # Core porosity & permeability
        cpore_s = pd.Series(np.nan, index=w_copy.index, dtype=float)
        for pcol in ("CPORE", "CORE_POR"):
            if pcol in w_copy.columns:
                ps = pd.to_numeric(w_copy[pcol], errors="coerce")
                ps = ps.where(ps > 0, np.nan)
                cpore_s = cpore_s.combine_first(ps)
        if cpore_s.notna().any() and float(cpore_s.median()) > 1.0:
            cpore_s = cpore_s / 100.0

        cperm_s = pd.Series(np.nan, index=w_copy.index, dtype=float)
        for kcol in ("CPERM", "CORE_PERM"):
            if kcol in w_copy.columns:
                ks = pd.to_numeric(w_copy[kcol], errors="coerce")
                ks = ks.where(ks > 0, np.nan)
                cperm_s = cperm_s.combine_first(ks)

        core_mask = cpore_s.notna() & cperm_s.notna() & (cpore_s > 0) & (cpore_s < 1.0)
        if has_zone_or_depth_filter:
            core_mask = core_mask & f_mask
        core_idx = w_copy.index[core_mask]
        if len(core_idx) == 0:
            continue

        # Extract exact RT classifier features on the full well DataFrame for parity with training
        candidates_map, _vdl_s = _extract_rt_classifier_features(
            w_copy, dt_matrix=req.dt_matrix, dt_fluid=req.dt_fluid
        )

        # Resolve log porosity curves (PHIE and PHIT) for CPORE vs log sanity plot & mismatch check
        def _norm_phi(
            col_name: str,
            _w_df: pd.DataFrame = w_copy,
            _idx: pd.Index = core_idx,
        ) -> pd.Series:
            if col_name not in _w_df.columns:
                return pd.Series(np.nan, index=_idx, dtype=float)
            s = pd.to_numeric(_w_df.loc[_idx, col_name], errors="coerce")
            valid_s = s.dropna()
            if not valid_s.empty and float(valid_s.median()) > 1.0:
                s = s / 100.0
            return s

        phie_c = _norm_phi("PHIE")
        phit_c = _norm_phi("PHIT")
        log_poro_c = phit_c if qc_poro_curve == "PHIT" else phie_c

        # Resolve Vshale, Coal, Sonic porosity for exact DRT label parity
        vsh_c, _ = _resolve_vsh_series(w_copy, core_idx, vsh_curve=req.vsh_curve)

        coal_c = pd.Series(0, index=core_idx, dtype=int)
        for ccol in ("COAL_FLAG", "VCOAL", "TIGHT_FLAG"):
            if ccol in w_copy.columns:
                cs = pd.to_numeric(w_copy.loc[core_idx, ccol], errors="coerce").fillna(
                    0.0
                )
                coal_c = np.maximum(coal_c, (cs >= 0.5).astype(int))
        if "RES_FLAG" in w_copy.columns:
            rs = pd.to_numeric(w_copy.loc[core_idx, "RES_FLAG"], errors="coerce")
            coal_c = np.maximum(coal_c, (rs.notna() & (rs <= 0)).astype(int))

        # Sonic porosity (PHIS) if present
        phis_c = pd.Series(np.nan, index=core_idx, dtype=float)
        sec_col = next(
            (
                c
                for c in ("PHI_SEC", "PHIS_SEC", "SPI", "VUG_POR")
                if c in w_copy.columns and w_copy[c].notna().any()
            ),
            None,
        )
        phis_col = next(
            (
                c
                for c in ("PHIS", "PHI_SONIC", "PHISONIC", "SPOR")
                if c in w_copy.columns and w_copy[c].notna().any()
            ),
            None,
        )
        dt_col = next(
            (
                c
                for c in ("DT", "DTC", "AC", "DTCO", "DT4P")
                if c in w_copy.columns and w_copy[c].notna().any()
            ),
            None,
        )
        if sec_col is not None:
            sec_raw = pd.to_numeric(w_copy.loc[core_idx, sec_col], errors="coerce")
            v_sec = sec_raw.notna()
            if v_sec.any():
                sec_clamped = np.clip(
                    sec_raw.loc[v_sec], 0.0, cpore_s.loc[core_idx].loc[v_sec]
                )
                phis_c.loc[v_sec] = np.clip(
                    cpore_s.loc[core_idx].loc[v_sec] - sec_clamped, 0.0, 0.99
                )
        elif phis_col is not None:
            ps_raw = pd.to_numeric(w_copy.loc[core_idx, phis_col], errors="coerce")
            v_ps = ps_raw.notna()
            if v_ps.any():
                phis_c.loc[v_ps] = np.clip(ps_raw.loc[v_ps], 0.0, 0.99)
        elif dt_col is not None:
            dt_raw = pd.to_numeric(w_copy.loc[core_idx, dt_col], errors="coerce")
            v_dt = dt_raw.notna() & (dt_raw > 0)
            if v_dt.any():
                dt_vals = dt_raw.loc[v_dt].copy()
                if float(dt_vals.median()) > 135.0:
                    dt_vals = dt_vals / 3.28084
                denom = max(float(req.dt_fluid) - float(req.dt_matrix), 1.0)
                phis_c.loc[v_dt] = ((dt_vals - float(req.dt_matrix)) / denom).clip(
                    0.001, 0.60
                )

        # Core exclusion reason (mirrors _compute_fzi_data_sync priority)
        reason_c = pd.Series("", index=core_idx, dtype=object)
        if req.exclude_badhole_core:
            bh_c = pd.Series(False, index=core_idx)
            for bcol in ("BADHOLE", "BADHOLE_BASE", "BAD_HOLE", "BAD_HOLE_FLAG"):
                if bcol in w_copy.columns:
                    bs = pd.to_numeric(w_copy.loc[core_idx, bcol], errors="coerce")
                    bh_c = bh_c | (bs.fillna(0.0) >= 0.5)
            reason_c = reason_c.where(~bh_c | (reason_c != ""), "badhole")

        if req.exclude_poro_mismatch:
            diff_c = (cpore_s.loc[core_idx] - log_poro_c).abs()
            mm_c = diff_c.notna() & (diff_c > poro_mismatch_threshold)
            reason_c = reason_c.where(~mm_c | (reason_c != ""), "poro_mismatch")

        man_list = manual_lookup.get(wn) or []
        if man_list:
            dnum_c = pd.to_numeric(w_copy.loc[core_idx, "DEPTH"], errors="coerce")
            man_mask = pd.Series(False, index=core_idx)
            for m_d, m_tol in man_list:
                man_mask = man_mask | ((dnum_c - m_d).abs() <= m_tol)
            reason_c = reason_c.where(~man_mask | (reason_c != ""), "manual")

        depths_c = pd.to_numeric(w_copy.loc[core_idx, "DEPTH"], errors="coerce")
        zones_c = (
            w_copy.loc[core_idx, "ZONES"].fillna("Unknown").astype(str)
            if "ZONES" in w_copy.columns
            else pd.Series("Unknown", index=core_idx)
        )

        # Slice feature series at core_idx
        feat_cols_c = {
            fname: candidates_map[fname].loc[core_idx]
            for fname in requested_features
            if fname in candidates_map
        }

        for ix in core_idx:
            dv = depths_c.loc[ix]
            if pd.isna(dv) or not np.isfinite(float(dv)):
                continue
            f_vals: Dict[str, Optional[float]] = {}
            for fname in requested_features:
                fs = feat_cols_c.get(fname)
                if fs is None:
                    f_vals[fname] = None
                else:
                    v = fs.loc[ix]
                    f_vals[fname] = (
                        round(float(v), 5)
                        if (pd.notna(v) and np.isfinite(float(v)))
                        else None
                    )
            r_str = str(reason_c.loc[ix])
            phie_v = phie_c.loc[ix]
            phit_v = phit_c.loc[ix]
            lp_v = log_poro_c.loc[ix]
            vsh_v = vsh_c.loc[ix]
            phis_v = phis_c.loc[ix]
            raw_rows.append(
                {
                    "well_name": wn,
                    "depth": round(float(dv), 4),
                    "zone": str(zones_c.loc[ix]),
                    "cpore": float(cpore_s.loc[ix]),
                    "cperm": float(cperm_s.loc[ix]),
                    "phie": round(float(phie_v), 5)
                    if (pd.notna(phie_v) and np.isfinite(float(phie_v)))
                    else None,
                    "phit": round(float(phit_v), 5)
                    if (pd.notna(phit_v) and np.isfinite(float(phit_v)))
                    else None,
                    "log_poro": round(float(lp_v), 5)
                    if (pd.notna(lp_v) and np.isfinite(float(lp_v)))
                    else None,
                    "vsh": float(vsh_v)
                    if (pd.notna(vsh_v) and np.isfinite(float(vsh_v)))
                    else np.nan,
                    "phis": float(phis_v)
                    if (pd.notna(phis_v) and np.isfinite(float(phis_v)))
                    else np.nan,
                    "coal": int(coal_c.loc[ix]),
                    "excluded_reason": r_str if r_str else None,
                    "features": f_vals,
                }
            )

    if not raw_rows:
        raise ValueError(
            "No Core Data (CPORE & CPERM) datapoints found in the selected wells / active interval."
        )

    # Compute DRT target labels across all core points (active + excluded) using exact rock typing rules
    phit_arr = np.asarray([r["cpore"] for r in raw_rows], dtype=float)
    perm_arr = np.asarray([r["cperm"] for r in raw_rows], dtype=float)
    vsh_arr = np.asarray([r["vsh"] for r in raw_rows], dtype=float)
    phis_arr = np.asarray([r["phis"] for r in raw_rows], dtype=float)
    coal_arr = np.asarray([r["coal"] for r in raw_rows], dtype=int)
    active_row_mask = np.asarray(
        [r["excluded_reason"] is None for r in raw_rows], dtype=bool
    )

    phi_sec_arr, phi_ip_arr = calc_secondary_porosity(phit_arr, phis_arr)
    has_valid_phi_sec = bool(np.isfinite(phi_sec_arr).any())
    valid_mask = (phit_arr > 0) & (phit_arr < 1.0) & (perm_arr > 0)

    if method == "winland":
        active_arr = np.where(valid_mask, calc_r35(phit_arr, perm_arr), np.nan)
        default_hib = True
    elif method == "lucia":
        pore_for_rfn = (
            phi_ip_arr
            if (req.use_interparticle_porosity and has_valid_phi_sec)
            else phit_arr
        )
        active_arr = np.where(valid_mask, calc_rfn(pore_for_rfn, perm_arr), np.nan)
        default_hib = False
    elif method == "vshale":
        active_arr = vsh_arr
        default_hib = False
    else:
        active_arr = np.where(valid_mask, calc_fzi(phit_arr, perm_arr), np.nan)
        default_hib = True

    higher_is_better = (
        False
        if method == "vshale"
        else (req.higher_is_better if req.higher_is_better is not None else default_hib)
    )

    cutoffs = sorted(float(c) for c in (req.cutoffs or []))
    if method == "vshale":
        valid_c = [c for c in cutoffs if 0.005 <= c <= 0.995]
        cutoffs = valid_c if valid_c else [0.12, 0.25, 0.4]

    rf_arr = np.asarray(
        rock_typing(active_arr, cut_offs=cutoffs, higher_is_better=higher_is_better),
        dtype=float,
    )
    if method == "vshale" and (coal_arr >= 1).any():
        rf_arr = np.where(
            (coal_arr >= 1) & np.isfinite(rf_arr),
            0.0 if req.include_non_reservoir else float(len(cutoffs) + 1),
            rf_arr,
        )

    if req.lucia_vuggy_override and has_valid_phi_sec and method != "vshale":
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
        rf_arr = np.asarray(carb_res["overridden_rock_flags"], dtype=float)

    if req.include_non_reservoir:
        worst_bin = float(len(cutoffs) + 1)
        high_vsh_sample = np.isfinite(vsh_arr) & (
            vsh_arr > float(req.non_res_vsh_cutoff)
        )
        worst_bin_gate = (rf_arr >= worst_bin) if method != "vshale" else False
        non_res_mask = valid_mask & (
            worst_bin_gate
            | (phit_arr <= float(req.non_res_phit_cutoff))
            | (perm_arr <= float(req.non_res_perm_cutoff))
            | high_vsh_sample
            | (coal_arr >= 1)
        )
        if non_res_mask.any():
            rf_arr = np.where(non_res_mask, 0.0, rf_arr)

    points: List[Dict[str, Any]] = []
    for idx_r, row in enumerate(raw_rows):
        rf_v = rf_arr[idx_r]
        drt_val = int(rf_v) if (np.isfinite(rf_v) and rf_v >= 0) else None
        points.append(
            {
                "well_name": row["well_name"],
                "depth": row["depth"],
                "zone": row["zone"],
                "drt": drt_val,
                "cpore": round(float(row["cpore"]), 5),
                "cperm": round(float(row["cperm"]), 5),
                "phie": row["phie"],
                "phit": row["phit"],
                "log_poro": row["log_poro"],
                "excluded_reason": row["excluded_reason"],
                "features": row["features"],
            }
        )

    active_pts = [
        p for p in points if p["excluded_reason"] is None and p["drt"] is not None
    ]
    labels = sorted({int(p["drt"]) for p in active_pts if p["drt"] is not None})
    all_labels = sorted({int(p["drt"]) for p in points if p["drt"] is not None})
    n_active = len(active_pts)

    # Compute per-feature univariate discriminability (eta^2, ANOVA F/p, Mutual Information) and per-RT stats
    feature_stats: List[Dict[str, Any]] = []
    for fname in requested_features:
        vals_all: List[float] = []
        y_all: List[int] = []
        by_rt: Dict[int, List[float]] = {lbl: [] for lbl in labels}
        rt_totals: Dict[int, int] = dict.fromkeys(labels, 0)

        for p in active_pts:
            lbl = int(p["drt"])
            rt_totals[lbl] = rt_totals.get(lbl, 0) + 1
            fv = p["features"].get(fname)
            if fv is not None and np.isfinite(float(fv)):
                f_flt = float(fv)
                vals_all.append(f_flt)
                y_all.append(lbl)
                by_rt.setdefault(lbl, []).append(f_flt)

        valid_count = len(vals_all)
        missing_pct = (
            round(100.0 * (n_active - valid_count) / n_active, 2)
            if n_active > 0
            else 100.0
        )

        eta_sq: Optional[float] = None
        anova_f: Optional[float] = None
        anova_p: Optional[float] = None
        mi_score: Optional[float] = None

        non_empty_groups = [
            np.asarray(by_rt[lbl], dtype=float)
            for lbl in labels
            if len(by_rt.get(lbl, [])) > 0
        ]
        if valid_count >= 2 and len(non_empty_groups) >= 2:
            x_arr = np.asarray(vals_all, dtype=float)
            y_arr = np.asarray(y_all, dtype=int)
            grand_mean = float(np.mean(x_arr))
            ss_total = float(np.sum((x_arr - grand_mean) ** 2))
            if ss_total > 1e-15:
                ss_between = float(
                    sum(
                        len(g) * (float(np.mean(g)) - grand_mean) ** 2
                        for g in non_empty_groups
                    )
                )
                eta_sq = round(float(np.clip(ss_between / ss_total, 0.0, 1.0)), 4)
                k_grp = len(non_empty_groups)
                df_within = valid_count - k_grp
                if df_within > 0:
                    ss_within = max(0.0, ss_total - ss_between)
                    ms_between = ss_between / (k_grp - 1)
                    ms_within = ss_within / df_within
                    if ms_within > 1e-15:
                        f_val = float(ms_between / ms_within)
                        anova_f = round(f_val, 3)
                        anova_p = float(scipy_stats.f.sf(f_val, k_grp - 1, df_within))
            else:
                eta_sq = 0.0

            if valid_count >= 6:
                try:
                    n_nb = min(3, max(1, valid_count - 2))
                    mi_arr = mutual_info_classif(
                        x_arr.reshape(-1, 1),
                        y_arr,
                        discrete_features=False,
                        n_neighbors=n_nb,
                        random_state=42,
                    )
                    if len(mi_arr) > 0 and np.isfinite(float(mi_arr[0])):
                        mi_score = round(max(0.0, float(mi_arr[0])), 4)
                except Exception:
                    mi_score = None

        per_rt_rows: List[Dict[str, Any]] = []
        for lbl in labels:
            grp_vals = by_rt.get(lbl, [])
            tot_lbl = rt_totals.get(lbl, 0)
            vc = len(grp_vals)
            mp = round(100.0 * (tot_lbl - vc) / tot_lbl, 1) if tot_lbl > 0 else 100.0
            if vc > 0:
                ga = np.asarray(grp_vals, dtype=float)
                q1, med, q3 = np.percentile(ga, [25, 50, 75])
                per_rt_rows.append(
                    {
                        "drt": lbl,
                        "count": tot_lbl,
                        "valid_count": vc,
                        "missing_pct": mp,
                        "mean": round(float(np.mean(ga)), 4),
                        "std": round(float(np.std(ga, ddof=1)), 4) if vc > 1 else 0.0,
                        "min": round(float(np.min(ga)), 4),
                        "q1": round(float(q1), 4),
                        "median": round(float(med), 4),
                        "q3": round(float(q3), 4),
                        "max": round(float(np.max(ga)), 4),
                    }
                )
            else:
                per_rt_rows.append(
                    {
                        "drt": lbl,
                        "count": tot_lbl,
                        "valid_count": 0,
                        "missing_pct": mp,
                        "mean": None,
                        "std": None,
                        "min": None,
                        "q1": None,
                        "median": None,
                        "q3": None,
                        "max": None,
                    }
                )

        feature_stats.append(
            {
                "feature": fname,
                "eta_squared": eta_sq,
                "anova_f": anova_f,
                "anova_p": anova_p,
                "mutual_info": mi_score,
                "valid_count": valid_count,
                "total_active": n_active,
                "missing_pct": missing_pct,
                "per_rt": per_rt_rows,
            }
        )

    # Sort by eta_squared desc, then mutual_info desc, then valid_count desc
    feature_stats.sort(
        key=lambda d: (
            d["eta_squared"] if d["eta_squared"] is not None else -1.0,
            d["mutual_info"] if d["mutual_info"] is not None else -1.0,
            d["valid_count"],
        ),
        reverse=True,
    )

    n_bh = sum(1 for p in points if p["excluded_reason"] == "badhole")
    n_mm = sum(1 for p in points if p["excluded_reason"] == "poro_mismatch")
    n_man = sum(1 for p in points if p["excluded_reason"] == "manual")
    n_excl = n_bh + n_mm + n_man

    return {
        "supported": True,
        "data_source": "core",
        "method": method,
        "cutoffs": cutoffs,
        "poro_mismatch_curve": qc_poro_curve,
        "poro_mismatch_threshold": poro_mismatch_threshold,
        "exclude_badhole_core": bool(req.exclude_badhole_core),
        "exclude_poro_mismatch": bool(req.exclude_poro_mismatch),
        "labels": labels,
        "all_labels": all_labels,
        "features": requested_features,
        "ranked_features": [fs["feature"] for fs in feature_stats],
        "feature_stats": feature_stats,
        "counts": {
            "total_core": len(points),
            "active": int(active_row_mask.sum()),
            "active_labeled": n_active,
            "excluded": n_excl,
            "excluded_badhole": n_bh,
            "excluded_poro_mismatch": n_mm,
            "excluded_manual": n_man,
        },
        "points": points,
    }
