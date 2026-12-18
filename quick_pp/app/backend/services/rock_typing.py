"""Rock typing, FZI/Winland/GHE classification, and vuggy/fracture porosity API endpoints."""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

import quick_pp.database.objects as db_objects
from quick_pp.app.backend.services.database import (
    _get_merged_dataframe_sync,
    invalidate_well_cache,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.app.backend.utils.utils import sanitize_list

router = APIRouter(prefix="/database/projects/{project_id}", tags=["Rock Typing"])


def _resolve_vsh_series(
    df: pd.DataFrame, index: pd.Index, vsh_curve: str = "auto"
) -> Tuple[pd.Series, str]:
    """Resolve shale/clay volume fraction series in [0, 1] and report resolved curve name."""
    pref = str(vsh_curve or "auto").strip().upper()
    default_order = ("VSHALE", "VSH", "VSH_GR", "VSH_DN", "VSH_TS", "VCLAY", "VCL")
    if pref in ("VCLAY", "VCL"):
        cand_order = ("VCLAY", "VCL", "VSHALE", "VSH", "VSH_GR", "VSH_DN", "VSH_TS")
    elif pref == "VSH_GR":
        cand_order = ("VSH_GR", "VSHALE", "VSH", "VSH_DN", "VSH_TS", "VCLAY", "VCL")
    elif pref == "VSH_DN":
        cand_order = ("VSH_DN", "VSHALE", "VSH", "VSH_GR", "VSH_TS", "VCLAY", "VCL")
    elif pref in ("VSHALE", "VSH"):
        cand_order = ("VSHALE", "VSH", "VSH_GR", "VSH_DN", "VSH_TS", "VCLAY", "VCL")
    else:
        cand_order = default_order

    vsh_s = pd.Series(np.nan, index=index, dtype=float)
    primary_lbl = "VSHALE" if pref == "AUTO" else pref
    for vcol in cand_order:
        if vcol in df.columns:
            vs_cand = pd.to_numeric(df.loc[index, vcol], errors="coerce")
            valid_vs = vs_cand.dropna()
            if not valid_vs.empty:
                if float(valid_vs.quantile(0.98)) > 1.5:
                    vs_cand = vs_cand / 100.0
                primary_lbl = vcol
                vsh_s = vs_cand.clip(0.0, 1.0)
                break
    if vsh_s.isna().all() and "VCLAY" in df.columns and "VSILT" in df.columns:
        vcl_c = pd.to_numeric(df.loc[index, "VCLAY"], errors="coerce")
        vsl_c = pd.to_numeric(df.loc[index, "VSILT"], errors="coerce")
        vsh_s = (vcl_c.fillna(0.0) + vsl_c.fillna(0.0)).clip(0.0, 1.0)
        vsh_s.loc[vcl_c.isna() & vsl_c.isna()] = np.nan
        primary_lbl = "VCLAY+VSILT"
    return vsh_s, primary_lbl


CORE_EXCLUSIONS_CONFIG_KEY = "core_exclusions"
_ephemeral_core_exclusions: dict = {}


def load_core_exclusions(project_id: int) -> list:
    """Return project-level manual core exclusions: [{well_name, depth, tol, note}]."""
    from quick_pp.app.backend.utils.auth import is_demo_mode
    from quick_pp.database import models as db_models

    if not is_demo_mode():
        try:
            with get_db() as session:
                proj = session.get(db_models.Project, project_id)
                if proj is not None:
                    cfg = proj.config_data if isinstance(proj.config_data, dict) else {}
                    items = cfg.get(CORE_EXCLUSIONS_CONFIG_KEY)
                    return list(items) if isinstance(items, list) else []
        except Exception:
            pass
    return list(_ephemeral_core_exclusions.get(project_id) or [])


def _manual_exclusion_lookup(project_id: int) -> dict:
    out: dict = {}
    for it in load_core_exclusions(project_id):
        try:
            out.setdefault(str(it["well_name"]), []).append(
                (float(it["depth"]), float(it.get("tol") or 0.02))
            )
        except Exception:
            continue
    return out


@router.get("/core_exclusions", summary="Get project-level manual core exclusions")
async def get_core_exclusions(project_id: int) -> dict:
    return {"project_id": project_id, "exclusions": load_core_exclusions(project_id)}


@router.put("/core_exclusions", summary="Replace project-level manual core exclusions")
async def put_core_exclusions(project_id: int, payload: dict) -> dict:
    from sqlalchemy.orm.attributes import flag_modified

    from quick_pp.app.backend.utils.auth import is_demo_mode
    from quick_pp.database import models as db_models

    raw = payload.get("exclusions") if isinstance(payload, dict) else None
    if not isinstance(raw, list):
        raise HTTPException(status_code=400, detail="'exclusions' must be a list")
    clean = []
    for it in raw:
        try:
            clean.append(
                {
                    "well_name": str(it["well_name"]),
                    "depth": float(it["depth"]),
                    "tol": float(it.get("tol") or 0.02),
                    "note": str(it.get("note") or ""),
                }
            )
        except Exception:
            raise HTTPException(
                status_code=400, detail="Each exclusion needs well_name and depth"
            ) from None
    persisted = False
    if not is_demo_mode():
        try:
            with get_db() as session:
                proj = session.get(db_models.Project, project_id)
                if proj is not None:
                    cfg = (
                        dict(proj.config_data)
                        if isinstance(proj.config_data, dict)
                        else {}
                    )
                    cfg[CORE_EXCLUSIONS_CONFIG_KEY] = clean
                    proj.config_data = cfg
                    flag_modified(proj, "config_data")
                    session.add(proj)
                    persisted = True
        except Exception:
            persisted = False
    if persisted:
        _ephemeral_core_exclusions.pop(project_id, None)
    else:
        _ephemeral_core_exclusions[project_id] = clean
    return {"project_id": project_id, "exclusions": clean, "persisted": persisted}


def _compute_fzi_data_sync(
    project_id: int,
    dt_matrix: float = 47.6,
    dt_fluid: float = 189.0,
    data_source: str = "auto",
    vsh_curve: str = "auto",
    log_poro_curve: str = "PHIT",
    exclude_badhole_core: bool = False,
    exclude_poro_mismatch: bool = False,
    poro_mismatch_curve: str = "PHIT",
    poro_mismatch_threshold: float = 0.05,
) -> dict:
    """Helper to compute FZI / rock typing data (including sonic & secondary porosity if available) synchronously.

    data_source:
        - 'core': strictly Core Data (CPORE & CPERM)
        - 'log': strictly Calculated Logs (PHIT & PERM by default, or PHIE & PERM when log_poro_curve='PHIE')
        - 'auto': combined fallback across available columns
    """
    src_norm = str(data_source or "auto").strip().lower()
    if src_norm not in ("core", "log", "auto"):
        src_norm = "auto"
    poro_pref = (
        "PHIE" if str(log_poro_curve or "PHIT").strip().upper() == "PHIE" else "PHIT"
    )

    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=project_id)
        all_well_names = proj.get_well_names()

    if not all_well_names:
        raise ValueError(f"No wells found for project {project_id}")

    well_names = []
    depths_list = []
    tvd_list = []
    cpore_list = []
    cperm_list = []
    phis_list = []
    phi_sec_list = []
    vsh_list = []
    nphi_list = []
    rhob_list = []
    vsh_labels_seen = []
    poro_labels_seen = []
    coal_flags_list = []
    zones_list = []
    rock_flags_list = []
    facies_list = []
    sonic_wells = []
    tvd_wells = []
    no_tvd_wells = []
    any_non_empty_well = False
    available_cols = set()
    loaded_wells = []
    any_real_perm = False
    if src_norm == "core":
        poro_candidates = ("CPORE", "CORE_POR")
        perm_candidates = ("CPERM", "CORE_PERM")
    elif src_norm == "log":
        poro_candidates = (
            ("PHIT", "PHIE", "POROSITY", "POR")
            if poro_pref == "PHIT"
            else ("PHIE", "PHIT", "POROSITY", "POR")
        )
        perm_candidates = ("PERM", "KLOGH", "PERMEABILITY", "K")
    else:
        poro_candidates = (
            ("PHIT", "PHIE", "CPORE", "POROSITY", "POR", "CORE_POR")
            if poro_pref == "PHIT"
            else ("PHIE", "PHIT", "CPORE", "POROSITY", "POR", "CORE_POR")
        )
        perm_candidates = (
            "PERM",
            "KLOGH",
            "PERMEABILITY",
            "K",
            "CPERM",
            "CORE_PERM",
        )

    for well_name in all_well_names:
        df = _get_merged_dataframe_sync(project_id, well_name)
        if df.empty:
            continue
        any_non_empty_well = True
        available_cols.update(df.columns)
        if any(col in df.columns and df[col].notna().any() for col in perm_candidates):
            any_real_perm = True
        loaded_wells.append((well_name, df))

    manual_core_exclusions = _manual_exclusion_lookup(project_id)
    excluded_points: list = []
    excl_counts = {"total_candidates": 0}

    litho_endpoints_found: Optional[dict] = None
    with get_db() as session:
        proj = db_objects.Project.load(session, project_id=project_id)
        for well_name, df in loaded_wells:
            if litho_endpoints_found is None:
                try:
                    w_obj = proj.get_well(well_name)
                    orm_w = getattr(w_obj, "_orm_well", w_obj)
                    cfg = dict(getattr(orm_w, "config_data", None) or {})
                    if not cfg and hasattr(w_obj, "config"):
                        cfg = dict(getattr(w_obj.config, "__dict__", None) or {})
                    if isinstance(cfg, dict) and (
                        cfg.get("dry_sand_point") or cfg.get("dry_clay_point")
                    ):
                        litho_endpoints_found = {
                            "model": str(cfg.get("litho_model_key") or "ssc").lower(),
                            "dry_sand_point": (
                                list(cfg["dry_sand_point"])
                                if cfg.get("dry_sand_point") is not None
                                else None
                            ),
                            "dry_silt_point": (
                                list(cfg["dry_silt_point"])
                                if cfg.get("dry_silt_point") is not None
                                else None
                            ),
                            "dry_clay_point": (
                                list(cfg["dry_clay_point"])
                                if cfg.get("dry_clay_point") is not None
                                else None
                            ),
                            "fluid_point": (
                                list(cfg["fluid_point"])
                                if cfg.get("fluid_point") is not None
                                else None
                            ),
                            "silt_line_angle": cfg.get("silt_line_angle"),
                            "use_hc_corrected": bool(
                                cfg.get("use_hc_corrected", False)
                            ),
                        }
                except Exception:
                    pass

            # Load ancillary data (formation tops)
            try:
                ancillary = proj.get_well_ancillary_data(well_name)
            except Exception:
                ancillary = {}

            tops_df = None
            if isinstance(ancillary, dict) and "formation_tops" in ancillary:
                tops_df = ancillary.get("formation_tops")
                if (
                    isinstance(tops_df, pd.DataFrame)
                    and not tops_df.empty
                    and not df.empty
                ):
                    df = df.copy()
                    df["ZONES"] = pd.NA
                    d_num = pd.to_numeric(df["DEPTH"], errors="coerce")
                    sorted_tops: List[Tuple[float, str, Optional[float]]] = []
                    for _, top in tops_df.iterrows():
                        try:
                            top_depth = float(
                                top.get("depth")
                                if top.get("depth") is not None
                                else top.get("top_depth")
                            )
                            top_name = str(
                                top.get("name")
                                or top.get("zone")
                                or top.get("formation")
                                or ""
                            ).strip()
                            base_val = top.get("base_depth")
                            base_depth = (
                                float(base_val)
                                if base_val is not None and pd.notna(base_val)
                                else None
                            )
                            if top_name:
                                sorted_tops.append((top_depth, top_name, base_depth))
                        except Exception:
                            continue
                    sorted_tops.sort(key=lambda t: t[0])
                    for top_depth, top_name, base_depth in sorted_tops:
                        if base_depth is not None:
                            df.loc[
                                (d_num >= top_depth) & (d_num <= base_depth),
                                "ZONES",
                            ] = top_name
                        else:
                            df.loc[d_num >= top_depth, "ZONES"] = top_name

            phit_col = None
            perm_col = None
            rock_flag_col = None
            for col in poro_candidates:
                if col in df.columns and df[col].notna().any():
                    phit_col = col
                    break
            for col in perm_candidates:
                if col in df.columns and df[col].notna().any():
                    perm_col = col
                    break
            if "ROCK_FLAG" in df.columns:
                rock_flag_col = "ROCK_FLAG"

            # Fallback estimation for raw project logs only when data_source == 'auto'
            if src_norm == "auto":
                if not phit_col:
                    if "RHOB" in df.columns and df["RHOB"].notna().any():
                        rhob_s = pd.to_numeric(df["RHOB"], errors="coerce")
                        est_phit = ((2.65 - rhob_s) / (2.65 - 1.0)).clip(0.001, 0.45)
                        if "NPHI" in df.columns and df["NPHI"].notna().any():
                            nphi_s = pd.to_numeric(df["NPHI"], errors="coerce").clip(
                                0.001, 0.6
                            )
                            est_phit = ((est_phit + nphi_s) / 2.0).clip(0.001, 0.45)
                        df = df.copy()
                        df["_EST_PHIT"] = est_phit
                        phit_col = "_EST_PHIT"
                    elif "NPHI" in df.columns and df["NPHI"].notna().any():
                        df = df.copy()
                        df["_EST_PHIT"] = pd.to_numeric(
                            df["NPHI"], errors="coerce"
                        ).clip(0.001, 0.45)
                        phit_col = "_EST_PHIT"

                if phit_col and not perm_col and not any_real_perm:
                    phit_s = pd.to_numeric(df[phit_col], errors="coerce").clip(
                        0.001, 0.45
                    )
                    df = df.copy()
                    df["_EST_PERM"] = (10.0 ** (14.0 * phit_s - 1.5)).clip(
                        0.001, 10000.0
                    )
                    perm_col = "_EST_PERM"

            if not phit_col or not perm_col:
                continue

            cpore_s = pd.to_numeric(df[phit_col], errors="coerce")
            cpore_s = cpore_s.where(cpore_s > 0, np.nan)
            # Do not backfill zero/null PHIE shale points with PHIT (or vice versa) when the primary log curve exists
            other_log_phi = (
                "PHIT"
                if phit_col == "PHIE"
                else ("PHIE" if phit_col == "PHIT" else None)
            )
            for fallback_pcol in poro_candidates:
                if (
                    fallback_pcol != phit_col
                    and fallback_pcol != other_log_phi
                    and fallback_pcol in df.columns
                ):
                    fp_s = pd.to_numeric(df[fallback_pcol], errors="coerce")
                    fp_s = fp_s.where(fp_s > 0, np.nan)
                    cpore_s = cpore_s.combine_first(fp_s)
            if cpore_s.notna().any() and float(cpore_s.median()) > 1.0:
                cpore_s = cpore_s / 100.0
            cpore = cpore_s.dropna()
            if len(cpore) > 0:
                resolved_col_lbl = (
                    "CPORE"
                    if phit_col in ("CPORE", "CORE_POR")
                    else (
                        "PHIE"
                        if phit_col == "PHIE"
                        else (
                            "PHIT" if phit_col in ("PHIT", "_EST_PHIT") else poro_pref
                        )
                    )
                )
                if resolved_col_lbl not in poro_labels_seen:
                    poro_labels_seen.append(resolved_col_lbl)

            cperm_s = pd.to_numeric(df[perm_col], errors="coerce")
            cperm_s = cperm_s.where(cperm_s > 0, np.nan)
            for fallback_kcol in perm_candidates:
                if fallback_kcol != perm_col and fallback_kcol in df.columns:
                    fk_s = pd.to_numeric(df[fallback_kcol], errors="coerce")
                    fk_s = fk_s.where(fk_s > 0, np.nan)
                    cperm_s = cperm_s.combine_first(fk_s)
            cperm = cperm_s.dropna()

            common_index = cpore.index.intersection(cperm.index)
            cpore = cpore.loc[common_index]
            cperm = cperm.loc[common_index]
            depths = df.loc[common_index, "DEPTH"]

            # Core QC exclusions (core source only): badhole, CPORE-vs-log mismatch, manual
            if src_norm == "core" and len(cpore) > 0:
                n_before = len(cpore)
                reason = pd.Series("", index=common_index, dtype=object)

                if exclude_badhole_core:
                    bh = pd.Series(False, index=common_index)
                    for bcol in (
                        "BADHOLE",
                        "BADHOLE_BASE",
                        "BAD_HOLE",
                        "BAD_HOLE_FLAG",
                    ):
                        if bcol in df.columns:
                            bs = pd.to_numeric(
                                df.loc[common_index, bcol], errors="coerce"
                            )
                            bh = bh | (bs.fillna(0.0) >= 0.5)
                    reason = reason.where(~bh | (reason != ""), "badhole")

                if exclude_poro_mismatch:
                    qc_col = (
                        "PHIT"
                        if str(poro_mismatch_curve or "PHIE").strip().upper() == "PHIT"
                        else "PHIE"
                    )
                    if qc_col in df.columns:
                        lp = pd.to_numeric(
                            df.loc[common_index, qc_col], errors="coerce"
                        )
                        if lp.notna().any() and float(lp.median()) > 1.0:
                            lp = lp / 100.0
                        diff = (cpore - lp).abs()
                        mm = diff.notna() & (diff > float(poro_mismatch_threshold))
                        reason = reason.where(~mm | (reason != ""), "poro_mismatch")

                man = manual_core_exclusions.get(str(well_name)) or []
                if man:
                    dnum = pd.to_numeric(depths, errors="coerce")
                    man_mask = pd.Series(False, index=common_index)
                    for m_d, m_tol in man:
                        man_mask = man_mask | ((dnum - m_d).abs() <= m_tol)
                    reason = reason.where(~man_mask | (reason != ""), "manual")

                drop = reason != ""
                if drop.any():
                    for ix in common_index[drop.to_numpy()]:
                        excluded_points.append(
                            {
                                "well_name": well_name,
                                "depth": float(df.loc[ix, "DEPTH"]),
                                "cpore": float(cpore.loc[ix]),
                                "cperm": float(cperm.loc[ix]),
                                "reason": str(reason.loc[ix]),
                            }
                        )
                    keep = ~drop
                    cpore = cpore.loc[keep]
                    cperm = cperm.loc[keep]
                    common_index = common_index[keep.to_numpy()]
                    depths = depths.loc[common_index]
                excl_counts["total_candidates"] += n_before

            if len(cpore) == 0:
                continue

            # Resolve sonic porosity (PHIS) and secondary/vuggy porosity (PHI_SEC = PHIT - PHIS) if available
            phis_s = pd.Series(np.nan, index=common_index, dtype=float)
            phi_sec_s = pd.Series(np.nan, index=common_index, dtype=float)
            well_has_sonic = False

            sec_col = next(
                (
                    c
                    for c in ("PHI_SEC", "PHIS_SEC", "SPI", "VUG_POR")
                    if c in df.columns and df[c].notna().any()
                ),
                None,
            )
            phis_col = next(
                (
                    c
                    for c in ("PHIS", "PHI_SONIC", "PHISONIC", "SPOR")
                    if c in df.columns and df[c].notna().any()
                ),
                None,
            )
            dt_col = next(
                (
                    c
                    for c in ("DT", "DTC", "AC", "DTCO", "DT4P")
                    if c in df.columns and df[c].notna().any()
                ),
                None,
            )

            if sec_col is not None:
                sec_raw = pd.to_numeric(df.loc[common_index, sec_col], errors="coerce")
                valid_sec = sec_raw.notna()
                if valid_sec.any():
                    phi_sec_s.loc[valid_sec] = np.clip(
                        sec_raw.loc[valid_sec], 0.0, cpore.loc[valid_sec]
                    )
                    phis_s.loc[valid_sec] = np.clip(
                        cpore.loc[valid_sec] - phi_sec_s.loc[valid_sec], 0.0, 0.99
                    )
                    well_has_sonic = True
            elif phis_col is not None:
                ps_raw = pd.to_numeric(df.loc[common_index, phis_col], errors="coerce")
                valid_ps = ps_raw.notna()
                if valid_ps.any():
                    phis_s.loc[valid_ps] = np.clip(ps_raw.loc[valid_ps], 0.0, 0.99)
                    phi_sec_s.loc[valid_ps] = np.maximum(
                        0.0, cpore.loc[valid_ps] - phis_s.loc[valid_ps]
                    )
                    well_has_sonic = True
            elif dt_col is not None:
                dt_raw = pd.to_numeric(df.loc[common_index, dt_col], errors="coerce")
                valid_dt = dt_raw.notna() & (dt_raw > 0)
                if valid_dt.any():
                    dt_vals = dt_raw.loc[valid_dt].copy()
                    # Convert metric us/m to imperial us/ft if median > 135
                    if float(dt_vals.median()) > 135.0:
                        dt_vals = dt_vals / 3.28084
                    denom = max(float(dt_fluid) - float(dt_matrix), 1.0)
                    ps_calc = ((dt_vals - float(dt_matrix)) / denom).clip(0.001, 0.60)
                    phis_s.loc[valid_dt] = ps_calc
                    phi_sec_s.loc[valid_dt] = np.maximum(
                        0.0, cpore.loc[valid_dt] - ps_calc
                    )
                    well_has_sonic = True

            if well_has_sonic:
                sonic_wells.append(well_name)

            # Resolve true TVDSS / TVD if available (never assume TVDSS == DEPTH/MD)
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
                    if c in df.columns
                    and pd.to_numeric(df[c], errors="coerce").notna().sum() >= 2
                ),
                None,
            )
            if tvd_col is not None:
                tvd_s = pd.to_numeric(df.loc[common_index, tvd_col], errors="coerce")
                if tvd_s.notna().any():
                    tvd_wells.append(well_name)
                else:
                    no_tvd_wells.append(well_name)
            else:
                tvd_s = pd.Series(np.nan, index=common_index, dtype=float)
                no_tvd_wells.append(well_name)

            if "ZONES" in df.columns:
                zones = df.loc[common_index, "ZONES"].fillna("Unknown").tolist()
            else:
                zones = ["Unknown"] * len(cpore)

            # Resolve Vshale/Vclay, NPHI/RHOB, and Coal/Non-Reservoir flags at common_index
            vsh_s, vsh_lbl_w = _resolve_vsh_series(
                df, common_index, vsh_curve=vsh_curve
            )
            if vsh_s.notna().any() and vsh_lbl_w not in vsh_labels_seen:
                vsh_labels_seen.append(vsh_lbl_w)

            nphi_s = pd.Series(np.nan, index=common_index, dtype=float)
            for ncol in (
                "NPHI_HC",
                "NPHI_NEU_CORR",
                "NPHI_ENV_CORR",
                "NPHI_NORM",
                "NPHI",
                "TNPH",
                "NPOR",
                "PHIN",
                "CNCF",
            ):
                if ncol in df.columns:
                    nc_s = pd.to_numeric(df.loc[common_index, ncol], errors="coerce")
                    valid_nc = nc_s.dropna()
                    if not valid_nc.empty:
                        if float(valid_nc.quantile(0.98)) > 1.5:
                            nc_s = nc_s / 100.0
                        nphi_s = nc_s
                        break
            if "NPHI_NEU_CORR" in df.columns and "NEU_CORR_FLAG" in df.columns:
                n_corr = pd.to_numeric(
                    df.loc[common_index, "NPHI_NEU_CORR"], errors="coerce"
                )
                n_flag = pd.to_numeric(
                    df.loc[common_index, "NEU_CORR_FLAG"], errors="coerce"
                ).fillna(0.0)
                n_splice = (n_flag >= 0.5) & n_corr.notna()
                if n_splice.any():
                    nphi_s = nphi_s.copy()
                    nphi_s.loc[n_splice] = n_corr.loc[n_splice]

            rhob_s = pd.Series(np.nan, index=common_index, dtype=float)
            for rcol in (
                "RHOB_HC",
                "RHOB_DEN_CORR",
                "RHOB_ENV_CORR",
                "RHOB_NORM",
                "RHOB",
                "RHOZ",
                "DEN",
                "ZDEN",
            ):
                if rcol in df.columns:
                    rc_s = pd.to_numeric(df.loc[common_index, rcol], errors="coerce")
                    if rc_s.notna().any():
                        rhob_s = rc_s
                        break
            if "RHOB_DEN_CORR" in df.columns and "DEN_CORR_FLAG" in df.columns:
                r_corr = pd.to_numeric(
                    df.loc[common_index, "RHOB_DEN_CORR"], errors="coerce"
                )
                r_flag = pd.to_numeric(
                    df.loc[common_index, "DEN_CORR_FLAG"], errors="coerce"
                ).fillna(0.0)
                r_splice = (r_flag >= 0.5) & r_corr.notna()
                if r_splice.any():
                    rhob_s = rhob_s.copy()
                    rhob_s.loc[r_splice] = r_corr.loc[r_splice]

            coal_s = pd.Series(0, index=common_index, dtype=int)
            for ccol in ("COAL_FLAG", "VCOAL", "TIGHT_FLAG"):
                if ccol in df.columns:
                    cs = pd.to_numeric(
                        df.loc[common_index, ccol], errors="coerce"
                    ).fillna(0.0)
                    coal_s = np.maximum(coal_s, (cs >= 0.5).astype(int))
            if "RES_FLAG" in df.columns:
                res_s = pd.to_numeric(df.loc[common_index, "RES_FLAG"], errors="coerce")
                coal_s = np.maximum(coal_s, (res_s.notna() & (res_s <= 0)).astype(int))

            if rock_flag_col:
                rf_s = pd.to_numeric(
                    df.loc[common_index, rock_flag_col], errors="coerce"
                )
                rf_s = rf_s.where(rf_s >= 0, np.nan)
                if "ROCK_FLAG_ML" in df.columns:
                    ml_s = pd.to_numeric(
                        df.loc[common_index, "ROCK_FLAG_ML"], errors="coerce"
                    )
                    ml_s = ml_s.where(ml_s >= 0, np.nan)
                    rf_s = rf_s.combine_first(ml_s)
                rock_flags = rf_s.where(pd.notna(rf_s), None).tolist()
            elif "ROCK_FLAG_ML" in df.columns:
                rf_s = pd.to_numeric(
                    df.loc[common_index, "ROCK_FLAG_ML"], errors="coerce"
                )
                rf_s = rf_s.where(rf_s >= 0, np.nan)
                rock_flags = rf_s.where(pd.notna(rf_s), None).tolist()
            else:
                rock_flags = [None] * len(cpore)

            if "CORE_FACIES" in df.columns:
                raw_fac_vals = df.loc[common_index, "CORE_FACIES"].tolist()
                facies_vals = []
                for fv in raw_fac_vals:
                    if fv is not None and not pd.isna(fv):
                        f_str = str(fv).strip()
                        facies_vals.append(
                            f_str
                            if f_str and f_str.lower() not in ("nan", "none")
                            else None
                        )
                    else:
                        facies_vals.append(None)
            else:
                facies_vals = [None] * len(cpore)

            well_names.extend([well_name] * len(cpore))
            depths_list.extend(depths.tolist())
            tvd_list.append(tvd_s)
            cpore_list.append(cpore)
            cperm_list.append(cperm)
            phis_list.append(phis_s)
            phi_sec_list.append(phi_sec_s)
            vsh_list.append(vsh_s)
            nphi_list.append(nphi_s)
            rhob_list.append(rhob_s)
            coal_flags_list.extend(coal_s.tolist())
            zones_list.extend(zones)
            rock_flags_list.extend(rock_flags)
            facies_list.extend(facies_vals)

        if not any_non_empty_well:
            raise ValueError(f"No data for project {project_id}")

        if not cpore_list or not cperm_list:
            if src_norm == "core":
                raise ValueError(
                    "No Core Data (CPORE & CPERM) pairs found in the selected project wells. "
                    f"Switch Input Data Source to 'Calculated Logs ({poro_pref} & PERM)' or import RCA core data."
                )
            if src_norm == "log":
                raise ValueError(
                    f"No Calculated Log ({poro_pref} & PERM) pairs found in the selected project wells. "
                    f"Compute and save Porosity ({poro_pref}) and Permeability (PERM) first, or switch Input Data Source to 'Core Data (CPORE & CPERM)'."
                )
            raise ValueError(
                f"PHIE/PHIT or PERM columns not found in project data. Available: {sorted(available_cols)}",
            )

        phit_all = pd.concat(cpore_list).tolist() if cpore_list else []
        perm_all = pd.concat(cperm_list).tolist() if cperm_list else []
        phis_all = pd.concat(phis_list).tolist() if phis_list else []
        phi_sec_all = pd.concat(phi_sec_list).tolist() if phi_sec_list else []
        vsh_all = pd.concat(vsh_list).tolist() if vsh_list else []
        nphi_all = pd.concat(nphi_list).tolist() if nphi_list else []
        rhob_all = pd.concat(rhob_list).tolist() if rhob_list else []
        tvd_all = pd.concat(tvd_list).tolist() if tvd_list else []

        phit_all = sanitize_list(phit_all)
        perm_all = sanitize_list(perm_all)
        phis_all = sanitize_list(phis_all)
        phi_sec_all = sanitize_list(phi_sec_all)
        vsh_all = sanitize_list(vsh_all)
        nphi_all = sanitize_list(nphi_all)
        rhob_all = sanitize_list(rhob_all)
        tvd_all = sanitize_list(tvd_all)
        depths_list = sanitize_list(depths_list)
        rock_flags_list = [
            (
                int(x)
                if (not pd.isna(x) and x is not None and str(x).strip() != "")
                else None
            )
            if (x is not None)
            else None
            for x in rock_flags_list
        ]

        resolved_vsh_lbl = (
            vsh_labels_seen[0]
            if vsh_labels_seen
            else (
                "VSHALE"
                if str(vsh_curve or "auto").strip().lower() == "auto"
                else str(vsh_curve).strip().upper()
            )
        )

        resolved_poro_lbl = (
            "CPORE"
            if src_norm == "core"
            else (
                poro_pref
                if poro_pref in poro_labels_seen
                else (poro_labels_seen[0] if poro_labels_seen else poro_pref)
            )
        )

        return {
            "data_source": src_norm,
            "log_poro_curve": poro_pref,
            "poro_label": resolved_poro_lbl,
            "perm_label": "CPERM" if src_norm == "core" else "PERM",
            "vsh_label": resolved_vsh_lbl,
            "litho_endpoints": litho_endpoints_found,
            "core_exclusions": {
                "badhole": sum(1 for p in excluded_points if p["reason"] == "badhole"),
                "poro_mismatch": sum(
                    1 for p in excluded_points if p["reason"] == "poro_mismatch"
                ),
                "manual": sum(1 for p in excluded_points if p["reason"] == "manual"),
                "total": len(excluded_points),
                "points": excluded_points[:2000],
            },
            "phit": phit_all,
            "perm": perm_all,
            "vsh": vsh_all,
            "nphi": nphi_all,
            "rhob": rhob_all,
            "coal_flags": coal_flags_list,
            "phis": phis_all,
            "phi_sec": phi_sec_all,
            "has_sonic": len(sonic_wells) > 0,
            "sonic_wells": sonic_wells,
            "tvd": tvd_all,
            "tvd_wells": tvd_wells,
            "no_tvd_wells": no_tvd_wells,
            "zones": zones_list,
            "well_names": well_names,
            "depths": depths_list,
            "rock_flags": rock_flags_list,
            "facies": facies_list,
        }


@router.get("/fzi_data", summary="Get FZI data for plotting")
async def get_fzi_data(project_id: int, data_source: str = "auto") -> dict:
    """Return PHIT/CPORE and PERM/CPERM data for FZI plotting from all wells in the project."""
    try:
        return _compute_fzi_data_sync(project_id, data_source=data_source)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to get FZI data: {e}"
        ) from e


@router.post(
    "/fzi_data/generate",
    summary="Compute FZI data synchronously",
)
async def initiate_fzi_data_generation(
    project_id: int, async_task: bool = False
) -> dict:
    """Compute FZI arrays synchronously."""
    try:
        result = _compute_fzi_data_sync(project_id)
        return {"task_id": "sync", "status": "success", "result": result}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to initiate FZI generation: {e}"
        ) from e


@router.post("/save_rock_flags", summary="Save rock flags for project wells")
async def save_rock_flags(project_id: int, payload: dict):
    """Save ROCK_FLAG column to wells based on FZI rock typing.

    Expected payload: { "rock_flag_pairs": [{"well_name": "...", "depth": 123.4, "rock_flag": 1}, ...], "cutoffs": "0.1,1.0,3.0" }

    Each pair contains the well name, depth, and assigned rock flag.
    """
    if not isinstance(payload, dict) or "rock_flag_pairs" not in payload:
        raise HTTPException(
            status_code=400, detail="Payload must include 'rock_flag_pairs' array"
        )

    rock_flag_pairs = payload.get("rock_flag_pairs")
    if not isinstance(rock_flag_pairs, list):
        raise HTTPException(status_code=400, detail="'rock_flag_pairs' must be a list")

    cutoffs_str = payload.get("cutoffs", "")

    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)

            # Group by well
            well_data = {}
            for pair in rock_flag_pairs:
                if not isinstance(pair, dict) or not all(
                    k in pair for k in ["well_name", "depth", "rock_flag"]
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="Each rock_flag_pair must be a dict with 'well_name', 'depth', and 'rock_flag' keys",
                    )

                well_name = pair["well_name"]
                depth = pair["depth"]
                rock_flag = pair["rock_flag"]

                if well_name not in well_data:
                    well_data[well_name] = []
                well_data[well_name].append({"DEPTH": depth, "ROCK_FLAG": rock_flag})

            # Save to each well
            for well_name, data in well_data.items():
                df = pd.DataFrame(data)
                well_obj = proj.get_well(well_name)
                well_obj.update_data(df)
                well_obj.save()
                invalidate_well_cache(project_id=project_id, well_name=well_name)

            proj.save()

        return {
            "message": f"Rock flags saved for {len(well_data)} wells",
            "cutoffs": cutoffs_str,
        }

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save rock flags: {e}"
        ) from e
