"""Workspace compute submodule: contacts_fwl."""

import math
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

from quick_pp.app.backend.services.database import (
    dataframe_to_records,
    get_project_summary,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.config import Config
from quick_pp.database import objects as db_objects
from quick_pp.saturation import (
    extract_fluid_contacts_and_limits,
    optimize_fwl,
)

from ._common import (
    _expand_shf_zone_group_maps,
    _load_multi_well_dfs,
    _resolve_project_basis_contract,
    _save_curves_to_well,
)
from ._schemas import (
    WorkspaceExtractContactsRequest,
    WorkspaceOptimizeFwlRequest,
)

router = APIRouter()


@router.post(
    "/optimize_fwl",
    summary="Optimize Multi-Well Free Water Level (FWL) & Transition Zone across project wells",
)
def workspace_optimize_fwl(
    project_id: int, req: WorkspaceOptimizeFwlRequest
) -> Dict[str, Any]:
    """Simultaneously optimize Free Water Level across all project wells and reconcile Sw_log vs Sw_SHM."""
    try:
        proj_summary = get_project_summary(project_id)
        well_names = [w["name"] for w in proj_summary.get("wells", [])]
        if req.well_names:
            allowed = {str(w).strip() for w in req.well_names if str(w).strip()}
            if allowed:
                well_names = [w for w in well_names if w in allowed]
        if not well_names:
            raise ValueError("No wells found in project.")

        dfs = []
        skipped_no_tvd_wells: List[str] = []
        for wdf in _load_multi_well_dfs(
            project_id,
            well_names=well_names,
            fault_blocks=getattr(req, "fault_blocks", None),
            pressure_systems=getattr(req, "pressure_systems", None),
        ):
            wn = str(wdf["WELL_NAME"].iloc[0])
            wdf = wdf.copy()
            tvd_col = next(
                (
                    c
                    for c in (
                        "TVDSS",
                        "DEPT_TVDSS",
                        "DEPTH_TVDSS",
                        "TVD_SS",
                        "TVD",
                        "DEPT_TVD",
                        "DEPTH_TVD",
                    )
                    if c in wdf.columns
                    and pd.to_numeric(wdf[c], errors="coerce").notna().sum() >= 2
                ),
                None,
            )
            if tvd_col is None:
                skipped_no_tvd_wells.append(wn)
                continue
            s_tvd_opt = pd.to_numeric(wdf[tvd_col], errors="coerce")
            if (
                tvd_col in ("TVDSS", "DEPT_TVDSS", "DEPTH_TVDSS", "TVD_SS")
                and (s_tvd_opt.dropna() < 0).mean() > 0.8
            ):
                s_tvd_opt = s_tvd_opt.abs()
            wdf["TVD"] = s_tvd_opt
            wdf["TVDSS"] = s_tvd_opt
            wdf = wdf[wdf["TVD"].notna()].copy()
            if len(wdf) < 2:
                skipped_no_tvd_wells.append(wn)
                continue
            is_choo_opt = str(req.model or "").strip().lower() in ("choo", "choo_shf")
            opt_pair = (
                "phit_swt"
                if is_choo_opt
                else _resolve_project_basis_contract(
                    project_id, getattr(req, "pseudo_j_pair", None)
                ).pseudo_j_pair
            )
            if (
                not is_choo_opt
                and opt_pair == "phie_swe"
                and "PHIE" in wdf.columns
                and pd.to_numeric(wdf["PHIE"], errors="coerce").notna().any()
            ):
                wdf["PHIT"] = pd.to_numeric(wdf["PHIE"], errors="coerce")
            elif "PHIT" not in wdf.columns or not wdf["PHIT"].notna().any():
                if "RHOB" in wdf.columns and wdf["RHOB"].notna().any():
                    wdf["PHIT"] = (
                        (2.65 - pd.to_numeric(wdf["RHOB"], errors="coerce")) / 1.65
                    ).clip(0.01, 0.45)
                elif "NPHI" in wdf.columns and wdf["NPHI"].notna().any():
                    wdf["PHIT"] = pd.to_numeric(wdf["NPHI"], errors="coerce").clip(
                        0.01, 0.45
                    )
            if is_choo_opt and "PHIE" in wdf.columns:
                pe_opt = pd.to_numeric(wdf["PHIE"], errors="coerce")
                if pe_opt.notna().any() and float(pe_opt.median()) > 1.0:
                    pe_opt = pe_opt / 100.0
                wdf["PHIE"] = pe_opt
            if is_choo_opt:
                if (
                    "PERM" in wdf.columns
                    and pd.to_numeric(wdf["PERM"], errors="coerce").notna().any()
                ):
                    wdf["PERM"] = pd.to_numeric(wdf["PERM"], errors="coerce")
                elif (
                    "PERM_TRANS" in wdf.columns
                    and pd.to_numeric(wdf["PERM_TRANS"], errors="coerce").notna().any()
                ):
                    wdf["PERM"] = pd.to_numeric(wdf["PERM_TRANS"], errors="coerce")
            elif (
                "PERM_TRANS" in wdf.columns
                and pd.to_numeric(wdf["PERM_TRANS"], errors="coerce").notna().any()
            ):
                wdf["PERM"] = pd.to_numeric(wdf["PERM_TRANS"], errors="coerce")
            elif (
                "PERM" not in wdf.columns or not wdf["PERM"].notna().any()
            ) and "PHIT" in wdf.columns:
                wdf["PERM"] = (10.0 ** (14.0 * wdf["PHIT"] - 1.5)).clip(0.01, 10000.0)
            sw_pref_order = (
                ("SWT", "SW", "SW_WS", "SW_ARCHIE", "SWE")
                if is_choo_opt
                else (
                    ("SWE", "SWE_WS", "SWE_ARCHIE", "SWT", "SW", "SW_WS", "SW_ARCHIE")
                    if opt_pair == "phie_swe"
                    else ("SWT", "SW", "SWE", "SW_WS", "SW_ARCHIE")
                )
            )
            obs_sw_col = next(
                (
                    c
                    for c in sw_pref_order
                    if c in wdf.columns
                    and pd.to_numeric(wdf[c], errors="coerce").notna().any()
                ),
                None,
            )
            if obs_sw_col:
                wdf["SW"] = pd.to_numeric(wdf[obs_sw_col], errors="coerce")
                wdf["SWT"] = wdf["SW"]
            elif "PHIT" in wdf.columns:
                rt_col = next(
                    (
                        c
                        for c in Config.CANONICAL_CURVE_ALIASES.get(
                            "RT",
                            ("RT", "RD", "RDEP", "RDEEP", "LLD", "RILD", "RESD", "ILD"),
                        )
                        if c in wdf.columns and wdf[c].notna().any()
                    ),
                    None,
                )
                if rt_col:
                    rt_s = pd.to_numeric(wdf[rt_col], errors="coerce").clip(lower=0.1)
                    phi_s = pd.to_numeric(wdf["PHIT"], errors="coerce").clip(lower=0.01)
                    wdf["SW"] = np.sqrt(0.05 / (rt_s * (phi_s**2))).clip(0.02, 1.0)
                    wdf["SWT"] = wdf["SW"]
            elif "SHF" in wdf.columns and wdf["SHF"].notna().any():
                wdf["SW"] = pd.to_numeric(wdf["SHF"], errors="coerce")
                wdf["SWT"] = wdf["SW"]
            dfs.append(wdf)
        if not dfs:
            raise ValueError(
                "TVD is required for FWL optimization. None of the selected wells have a TVD curve or directional survey."
            )

        combined = pd.concat(dfs, ignore_index=True)
        if req.zones and "ZONES" in combined.columns:
            allowed_z = {str(z).strip() for z in req.zones if str(z).strip()}
            if allowed_z:
                sub_z = combined[
                    combined["ZONES"].fillna("Unknown").astype(str).isin(allowed_z)
                ]
                if not sub_z.empty:
                    combined = sub_z

        penalty_w = (
            float(req.mdt_weight)
            if req.mdt_weight is not None
            else float(req.mdt_penalty_weight)
        )
        zone_groups_payload = (
            [g.model_dump(exclude_none=True) for g in req.zone_groups]
            if req.zone_groups
            else None
        )
        is_choo_opt_call = str(req.model or "").strip().lower() in ("choo", "choo_shf")
        eff_shm_params = req.shm_params
        if is_choo_opt_call:
            b0_opt = (
                float(req.choo_b0)
                if req.choo_b0 is not None
                else float(
                    (req.shm_params or {}).get("b0")
                    or ((req.shm_params or {}).get("global") or {}).get("b0")
                    or 0.4
                )
            )
            eff_shm_params = {"b0": b0_opt}
        res = optimize_fwl(
            df=combined,
            depth_col="TVD",
            sw_col="SWT",
            phie_col="PHIE"
            if (is_choo_opt_call and "PHIE" in combined.columns)
            else None,
            model=req.model,
            shm_params=eff_shm_params,
            ift=req.ift,
            theta=req.theta,
            gw=req.gw,
            ghc=req.ghc,
            fluid_system=req.fluid_system,
            ggas=req.ggas,
            ift_gas=req.ift_gas,
            use_fluid_typing=req.use_fluid_typing,
            loss=req.loss,
            pore_volume_weighted=req.pore_volume_weighted,
            equal_well_weights=req.equal_well_weights,
            mdt_fwl=req.mdt_fwl,
            mdt_tolerance=req.mdt_tolerance,
            mdt_penalty_weight=penalty_w,
            solve_per_well=req.solve_per_well,
            solve_per_zone=req.solve_per_zone,
            pay_weighted=req.pay_weighted,
            zone_col="ZONES",
            zone_groups=zone_groups_payload,
            fluid_system_by_zone=req.fluid_system_by_zone,
            goc=req.goc,
            goc_by_zone=req.goc_by_zone,
            mdt_priors_by_zone=req.mdt_priors_by_zone,
            optimize_shm_params=req.optimize_shm_params,
            unit=req.unit,
        )

        saved_wells = 0
        contacts_records = []
        if (
            "fluid_contacts" in res
            and isinstance(res["fluid_contacts"], pd.DataFrame)
            and not res["fluid_contacts"].empty
        ):
            contacts_records = dataframe_to_records(res["fluid_contacts"])

        if req.save:
            if "SW_SHM" in res["df"].columns:
                for wn, grp in res["df"].groupby("WELL_NAME"):
                    _save_curves_to_well(
                        project_id,
                        str(wn),
                        grp[["DEPTH", "SW_SHM"]].rename(columns={"SW_SHM": "SHF"}),
                    )
                    saved_wells += 1
            if (
                "fluid_contacts" in res
                and isinstance(res["fluid_contacts"], pd.DataFrame)
                and not res["fluid_contacts"].empty
            ):
                try:
                    with get_db() as session:
                        proj_obj = db_objects.Project.load(
                            session, project_id=project_id
                        )
                        for wn, grp in res["fluid_contacts"].groupby("well_name"):
                            try:
                                well_obj = proj_obj.get_well(str(wn))
                                well_obj.add_fluid_contacts(
                                    grp.to_dict(orient="records"), replace=False
                                )
                            except Exception:
                                continue
                except Exception:
                    pass

        zone_metrics_df = res.get("zone_metrics")
        zone_metrics_records = (
            dataframe_to_records(zone_metrics_df.round(4))
            if isinstance(zone_metrics_df, pd.DataFrame) and not zone_metrics_df.empty
            else []
        )

        return {
            "project_id": project_id,
            "fwl": round(float(res["fwl"]), 2),
            "fwl_by_zone": res.get("fwl_by_zone", {}),
            "fwl_by_group": res.get("fwl_by_group", {}),
            "owc": round(float(res["owc"]), 2),
            "ttz": round(float(res["ttz"]), 2),
            "capillary_entry_height": round(float(res["capillary_entry_height"]), 2),
            "transition_zone_thickness": round(
                float(res["transition_zone_thickness"]), 2
            ),
            "rmse": round(float(res["rmse"]), 4),
            "mae": round(float(res["mae"]), 4),
            "r2": round(float(res["r2"]), 4),
            "bvw_rmse": round(float(res["bvw_rmse"]), 4),
            "mdt_fwl": res["mdt_fwl"],
            "fwl_reconciliation_diff": res["fwl_reconciliation_diff"],
            "shm_params": res["shm_params"],
            "well_metrics": dataframe_to_records(res["well_metrics"].round(4)),
            "zone_metrics": zone_metrics_records,
            "grid_profile": dataframe_to_records(res["grid_profile"].round(4)),
            "system_grid_profiles": res.get("system_grid_profiles", {}),
            "system_well_metrics": res.get("system_well_metrics", {}),
            "fluid_contacts": contacts_records,
            "saved": req.save,
            "saved_wells": saved_wells,
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"FWL optimization failed: {e}"
        ) from e


@router.post(
    "/contacts/extract_and_save",
    summary="Extract and save fluid limits & contacts (GUT, GDT, GOC, GWC, OUT, ODT, OWC, WUT, FWL) per well and zone",
)
def workspace_extract_and_save_contacts(
    project_id: int, req: WorkspaceExtractContactsRequest
) -> Dict[str, Any]:
    """Extract petrophysical fluid limits and contacts across project wells with full data lineage."""
    try:
        proj_summary = get_project_summary(project_id)
        all_well_names = [w["name"] for w in proj_summary.get("wells", [])]
        target_wells = req.well_names if req.well_names else all_well_names
        dfs = _load_multi_well_dfs(project_id, well_names=target_wells)
        if not dfs:
            raise ValueError("No well log data available for contact extraction.")
        comb = pd.concat(dfs, ignore_index=True)
        if req.zones and "ZONES" in comb.columns:
            comb = comb[comb["ZONES"].isin(req.zones)]

        fwl_dict, fluid_zone_map_ext, goc_dict_ext = _expand_shf_zone_group_maps(
            req.fwl_by_zone,
            req.fluid_system_by_zone,
            req.zone_groups,
            req.goc_by_zone,
        )
        if req.fwl is not None:
            fwl_dict["default"] = float(req.fwl)
        if req.goc is not None and math.isfinite(float(req.goc)):
            goc_dict_ext["default"] = float(req.goc)

        zone_groups_ext = (
            [g.model_dump(exclude_none=True) for g in req.zone_groups]
            if req.zone_groups
            else None
        )
        contacts_df = extract_fluid_contacts_and_limits(
            df=comb,
            sw_pay_cutoff=req.sw_pay_cutoff,
            sw_water_cutoff=req.sw_water_cutoff,
            phit_cutoff=req.phit_cutoff,
            vsh_cutoff=req.vsh_cutoff,
            min_sand_thickness=req.min_sand_thickness,
            require_pay=req.require_pay,
            fluid_system=req.fluid_system or "auto",
            fwl_dict=fwl_dict or None,
            goc_dict=goc_dict_ext or None,
            zone_groups=zone_groups_ext,
            fluid_system_by_zone=fluid_zone_map_ext or None,
        )

        if (
            req.selected_systems
            and not contacts_df.empty
            and "zone" in contacts_df.columns
        ):
            sel_sys_up = {
                str(s).strip().upper() for s in req.selected_systems if str(s).strip()
            }
            if sel_sys_up:
                contacts_df = contacts_df[
                    contacts_df["zone"]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .isin(sel_sys_up)
                ]

        saved_count = 0
        if req.save:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                zones_purview = (
                    [str(z).strip() for z in req.zones if str(z).strip()]
                    if req.zones
                    else None
                )
                if zones_purview and req.zone_groups:
                    purview_up = {z.upper() for z in zones_purview}
                    for grp in req.zone_groups:
                        gname = str(grp.name or "").strip()
                        if gname and any(
                            str(mz).strip().upper() in purview_up
                            for mz in (grp.zones or [])
                        ):
                            if gname not in zones_purview:
                                zones_purview.append(gname)
                if req.selected_systems:
                    zones_purview = [
                        str(s).strip() for s in req.selected_systems if str(s).strip()
                    ]

                preserve_tokens = (
                    ["FPT", "MDT", "RFT", "Pressure", "Manual"]
                    if (req.preserve_non_shf_contacts and not req.replace)
                    else None
                )

                # Clean slate for target wells in the zones under purview
                if req.clean_slate or req.replace:
                    for wn in target_wells:
                        try:
                            w = proj.get_well(str(wn))
                            if req.replace or not zones_purview:
                                w.delete_fluid_contacts(
                                    exclude_source_substrings=preserve_tokens
                                )
                            else:
                                w.delete_fluid_contacts(
                                    zones=zones_purview,
                                    exclude_source_substrings=preserve_tokens,
                                )
                        except Exception:
                            continue

                if not contacts_df.empty:
                    for wn, grp in contacts_df.groupby("well_name"):
                        try:
                            w = proj.get_well(str(wn))
                            c_recs = grp.to_dict(orient="records")
                            try:
                                w_tops = w.get_formation_tops()
                            except Exception:
                                w_tops = pd.DataFrame()
                            if (
                                isinstance(w_tops, pd.DataFrame)
                                and not w_tops.empty
                                and "fault_block" in w_tops.columns
                            ):
                                tops_sorted = w_tops.dropna(
                                    subset=["depth"]
                                ).sort_values("depth")
                                fb_by_zone = {}
                                for _, tr in tops_sorted.iterrows():
                                    tn = str(tr.get("name") or "").strip().upper()
                                    tfb = (
                                        str(tr.get("fault_block")).strip()
                                        if pd.notna(tr.get("fault_block"))
                                        and str(tr.get("fault_block")).strip()
                                        else None
                                    )
                                    if tn and tfb and tn not in fb_by_zone:
                                        fb_by_zone[tn] = tfb
                                for rec in c_recs:
                                    if rec.get("fault_block"):
                                        continue
                                    fb_match = None
                                    z_tag = str(rec.get("zone") or "").strip().upper()
                                    if z_tag and z_tag in fb_by_zone:
                                        fb_match = fb_by_zone[z_tag]
                                    elif rec.get("depth") is not None:
                                        try:
                                            cd = float(rec["depth"])
                                            above = tops_sorted[
                                                tops_sorted["depth"] <= cd + 1e-6
                                            ]
                                            if not above.empty:
                                                raw_fb = above.iloc[-1].get(
                                                    "fault_block"
                                                )
                                                if (
                                                    pd.notna(raw_fb)
                                                    and str(raw_fb).strip()
                                                ):
                                                    fb_match = str(raw_fb).strip()
                                        except Exception:
                                            pass
                                    if fb_match:
                                        rec["fault_block"] = fb_match
                            w.add_fluid_contacts(
                                c_recs,
                                replace=False,
                            )
                            saved_count += len(c_recs)
                        except Exception:
                            continue

        records = dataframe_to_records(contacts_df)
        return {
            "project_id": project_id,
            "contacts_count": len(records),
            "saved_count": saved_count,
            "contacts": records,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to extract fluid contacts: {exc}"
        ) from exc


@router.get(
    "/contacts/summary",
    summary="Get multi-well & zonal fluid contacts and limits summary for project",
)
def workspace_contacts_summary(
    project_id: int, well_name: Optional[str] = None
) -> Dict[str, Any]:
    """Retrieve all fluid contacts across project wells structured with lineage."""
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            target_wells = [well_name] if well_name else proj.get_well_names()
            all_rows = []
            for wn in target_wells:
                try:
                    w = proj.get_well(wn)
                    df = w.get_fluid_contacts()
                    for r in df.to_dict(orient="records"):
                        r["well_name"] = wn
                        all_rows.append(r)
                except Exception:
                    continue
        return {
            "project_id": project_id,
            "contacts_count": len(all_rows),
            "contacts": all_rows,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to get fluid contacts summary: {exc}"
        ) from exc
