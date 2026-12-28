"""Workspace compute submodule: well_data."""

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
    Query,
)

from quick_pp.app.backend.services.database import (
    _ephemeral_well_headers,
    _sanitize_for_json,
    dataframe_to_columnar,
    dataframe_to_records,
    get_project_summary,
    resolve_db_well_name,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.config import Config
from quick_pp.database import models as db_models
from quick_pp.database import objects as db_objects
from quick_pp.las_handler import extract_las_metadata

from ._badhole_helpers import _synthesize_bitsize_series
from ._common import (
    _clean_perf_test_value,
    _curve_summary_stats,
    _ephemeral_well_configs,
    _get_filtered_well_df,
)

router = APIRouter()


@router.get(
    "/summary",
    summary="Get project-wide well metadata and summary statistics",
)
def workspace_project_summary(project_id: int) -> Dict[str, Any]:
    """Return lightweight project and per-well summary statistics."""
    return get_project_summary(project_id)


@router.get(
    "/wells/{well_name}/data",
    summary="Get filtered well data in columnar or records format",
)
def workspace_well_data(
    project_id: int,
    well_name: str,
    format: str = Query("columnar", description="'columnar' or 'records'"),
    min_depth: Optional[float] = Query(None),
    max_depth: Optional[float] = Query(None),
    zones: Optional[str] = Query(None, description="Comma-separated zone names"),
    curves: Optional[str] = Query(
        None, description="Optional comma-separated curve mnemonics to include"
    ),
):
    """Return merged well data filtered by depth/zones/curves in compact columnar JSON."""
    try:
        zone_list = (
            [z.strip() for z in zones.split(",") if z.strip()] if zones else None
        )
        df = _get_filtered_well_df(
            project_id,
            well_name,
            min_depth=min_depth,
            max_depth=max_depth,
            zones=zone_list,
        )
        if curves:
            requested = {"DEPTH", "WELL_NAME", "ZONES"} | {
                c.strip().upper() for c in curves.split(",") if c.strip()
            }
            keep_cols = [c for c in df.columns if c.upper() in requested]
            df = df[keep_cols]

        if format.lower() == "records":
            return dataframe_to_records(df)
        return dataframe_to_columnar(df)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve workspace well data: {e}"
        ) from e


@router.get(
    "/wells/{well_name}/bundle",
    summary="Get complete well bundle (columnar curves, stats, tops, contacts, core, pressures, survey) in one request",
)
def workspace_well_bundle(
    project_id: int,
    well_name: str,
    min_depth: Optional[float] = Query(None),
    max_depth: Optional[float] = Query(None),
    zones: Optional[str] = Query(None, description="Comma-separated zone names"),
):
    """Return a single combined payload containing columnar curves, stats, and all ancillary data for a well."""
    try:
        zone_list = (
            [z.strip() for z in zones.split(",") if z.strip()] if zones else None
        )
        df = _get_filtered_well_df(
            project_id,
            well_name,
            min_depth=min_depth,
            max_depth=max_depth,
            zones=zone_list,
        )
        col_payload = dataframe_to_columnar(df)
        curves_map = col_payload.get("data", {})
        if "DEPTH" in curves_map and "DEPT" not in curves_map:
            curves_map["DEPT"] = curves_map["DEPTH"]

        # Map standard aliases onto canonical display mnemonics if canonical key is absent
        alias_groups = Config.CANONICAL_CURVE_ALIASES
        runtime_alias_sources: Dict[str, str] = {}
        for canonical, aliases in alias_groups.items():
            if canonical not in curves_map or not any(
                v is not None for v in curves_map.get(canonical, [])
            ):
                for alias in aliases:
                    if alias in curves_map and any(
                        v is not None for v in curves_map[alias]
                    ):
                        curves_map[canonical] = curves_map[alias]
                        runtime_alias_sources[canonical.upper()] = alias.upper()
                        break

        depth_s = (
            pd.to_numeric(df["DEPTH"], errors="coerce")
            if "DEPTH" in df.columns
            else None
        )
        stats: Dict[str, Any] = {}
        for col in df.columns:
            if col in ("WELL_NAME", "ZONES"):
                continue
            s = pd.to_numeric(df[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            valid_m = s.notna()
            if valid_m.any():
                clean = s[valid_m]
                top_d = None
                bot_d = None
                if depth_s is not None:
                    d_clean = depth_s[valid_m & depth_s.notna()]
                    if not d_clean.empty:
                        top_d = round(float(d_clean.min()), 2)
                        bot_d = round(float(d_clean.max()), 2)
                stats[col] = {
                    "count": int(len(clean)),
                    "top": top_d,
                    "bottom": bot_d,
                    "min": round(float(clean.min()), 4),
                    "max": round(float(clean.max()), 4),
                    "mean": round(float(clean.mean()), 4),
                    "std": round(float(clean.std()), 4) if len(clean) > 1 else 0.0,
                    "p10": round(float(np.percentile(clean, 10)), 4),
                    "p50": round(float(np.percentile(clean, 50)), 4),
                    "p90": round(float(np.percentile(clean, 90)), 4),
                }
        for canonical, aliases in alias_groups.items():
            if canonical not in stats and canonical in curves_map:
                for alias in aliases:
                    if alias in stats:
                        stats[canonical] = dict(stats[alias])
                        break

        ancillary: Dict[str, Any] = {}
        well_config: Dict[str, Any] = {}
        raw_db_header: Dict[str, Any] = {}
        db_uwi: Optional[str] = None
        db_depth_uom: Optional[str] = None
        db_calc_run_curves: set[str] = set()
        db_edited_calc_run_curves: set[str] = set()
        try:
            with get_db() as session:
                proj = db_objects.Project.load(session, project_id=project_id)
                well_obj = proj.get_well(resolve_db_well_name(project_id, well_name))
                ancillary = well_obj.get_ancillary_data() or {}
                well_config = (
                    getattr(well_obj, "config", None).__dict__
                    if getattr(well_obj, "config", None)
                    else {}
                )
                if well_obj._orm_well:
                    db_uwi = well_obj._orm_well.uwi
                    db_depth_uom = well_obj._orm_well.depth_uom
                    if isinstance(well_obj._orm_well.config_data, dict):
                        well_config = {**well_config, **well_obj._orm_well.config_data}
                    if isinstance(well_obj._orm_well.header_data, dict):
                        raw_db_header = dict(well_obj._orm_well.header_data)
                    from quick_pp.core.curve_provenance import (
                        EDIT_CALC_MODULES,
                        RAW_INGEST_CALC_MODULES,
                    )

                    well_db_id = well_obj._orm_well.well_id
                    run_mod_rows = (
                        session.query(
                            db_models.CalcRun.run_id, db_models.CalcRun.module
                        )
                        .filter(db_models.CalcRun.well_id == well_db_id)
                        .all()
                    )
                    run_module_by_id = {
                        str(rid): str(mod or "").strip().lower()
                        for rid, mod in run_mod_rows
                        if rid
                    }
                    curve_run_rows = (
                        session.query(
                            db_models.Curve.mnemonic,
                            db_models.Curve.last_calc_run_id,
                        )
                        .filter(
                            db_models.Curve.well_id == well_db_id,
                            db_models.Curve.last_calc_run_id.isnot(None),
                        )
                        .all()
                    )
                    for mnem, rid in curve_run_rows:
                        if not mnem or not rid:
                            continue
                        mod = run_module_by_id.get(str(rid), "")
                        if mod in RAW_INGEST_CALC_MODULES:
                            continue
                        if mod in EDIT_CALC_MODULES:
                            db_edited_calc_run_curves.add(str(mnem).strip().upper())
                        else:
                            db_calc_run_curves.add(str(mnem).strip().upper())
        except Exception:
            pass
        eph_cfg = _ephemeral_well_configs.get(
            (project_id, well_name)
        ) or _ephemeral_well_configs.get(
            (project_id, resolve_db_well_name(project_id, well_name))
        )
        if eph_cfg:
            well_config = {**well_config, **eph_cfg}

        eph_hdr = _ephemeral_well_headers.get(
            (project_id, well_name)
        ) or _ephemeral_well_headers.get(
            (project_id, resolve_db_well_name(project_id, well_name))
        )
        base_hdr_source = raw_db_header if raw_db_header else (eph_hdr or {})
        well_header: Dict[str, Any] = dict(
            extract_las_metadata(base_hdr_source, fallback_well_name=well_name)
        )
        if isinstance(base_hdr_source.get("curve_lineage"), list):
            well_header["curve_lineage"] = base_hdr_source["curve_lineage"]
        if isinstance(base_hdr_source.get("curve_provenance"), dict):
            well_header["curve_provenance"] = dict(base_hdr_source["curve_provenance"])
        if isinstance(base_hdr_source.get("curve_units"), dict):
            well_header["curve_units"] = dict(base_hdr_source["curve_units"])
        well_header["well_name"] = well_name
        if db_uwi and (
            not well_header.get("uwi") or well_header.get("uwi") == "UNKNOWN_WELL"
        ):
            well_header["uwi"] = db_uwi
        if db_depth_uom and not well_header.get("datum_unit"):
            well_header["datum_unit"] = db_depth_uom
            well_header["depth_unit"] = db_depth_uom

        # Apply any explicit user overrides saved on header_data or ephemeral headers
        hdr_overrides = (
            raw_db_header.get("header_overrides")
            if isinstance(raw_db_header.get("header_overrides"), dict)
            else {}
        )
        for ovr_src in (hdr_overrides, eph_hdr or {}):
            if isinstance(ovr_src, dict):
                for hk, hv in ovr_src.items():
                    if hv is not None and hk not in (
                        "raw_well_header",
                        "raw_parameters",
                    ):
                        well_header[hk] = hv

        from quick_pp.core.curve_provenance import public_provenance_view

        resolved_prov = public_provenance_view(
            well_header.get("curve_provenance")
            if isinstance(well_header.get("curve_provenance"), dict)
            else None,
            curve_lineage=well_header.get("curve_lineage")
            if isinstance(well_header.get("curve_lineage"), list)
            else None,
            present_curves=curves_map.keys(),
        )
        for canon_k, alias_src in runtime_alias_sources.items():
            if canon_k not in resolved_prov and alias_src != canon_k:
                resolved_prov[canon_k] = {
                    "origin": "alias_map",
                    "sources": [alias_src],
                    "root_source": alias_src,
                    "operation": "Auto-aliased on load",
                    "source_unit": None,
                    "stored_unit": None,
                    "filename": None,
                    "backup_curve": None,
                    "backup_source": None,
                    "unit_warning": None,
                    "history": [
                        {
                            "origin": "alias_map",
                            "sources": [alias_src],
                            "operation": "Auto-aliased on load",
                        }
                    ],
                }
        well_header["curve_provenance"] = resolved_prov

        if depth_s is not None:
            d_valid_all = depth_s.dropna()
            if not d_valid_all.empty:
                if well_header.get("start_depth") is None:
                    well_header["start_depth"] = round(float(d_valid_all.min()), 4)
                if well_header.get("stop_depth") is None:
                    well_header["stop_depth"] = round(float(d_valid_all.max()), 4)
                if well_header.get("step") is None and len(d_valid_all) > 1:
                    diffs = d_valid_all.diff().dropna()
                    diffs = diffs[diffs > 0]
                    if not diffs.empty:
                        well_header["step"] = round(float(diffs.median()), 4)

        # Ensure well_config also reflects resolved well_header fields
        for sync_k in (
            "uwi",
            "well_name",
            "field",
            "company",
            "service_company",
            "country",
            "province",
            "location",
            "spud_date",
            "log_date",
            "latitude",
            "longitude",
            "x_coord",
            "y_coord",
            "crs",
            "kb_elev",
            "df_elev",
            "gl_elev",
            "water_depth",
            "datum_unit",
            "bht",
            "bht_unit",
            "surface_temp",
            "bit_size",
            "rmf",
            "rmf_temp",
            "rmc",
            "mud_density",
        ):
            if well_header.get(sync_k) is not None:
                well_config[sync_k] = well_header[sync_k]

        def _df_or_list(val: Any) -> List[Dict[str, Any]]:
            if val is None:
                return []
            if isinstance(val, pd.DataFrame):
                return val.to_dict(orient="records") if not val.empty else []
            if isinstance(val, list):
                return val
            return []

        tops_raw = _df_or_list(ancillary.get("formation_tops"))
        tops = [
            {
                "id": f"top-{i}-{t.get('name', i)}",
                "name": str(t.get("name", "")),
                "depth": float(t.get("depth", 0.0)),
                "fault_block": (
                    str(t.get("fault_block")).strip()
                    if t.get("fault_block") is not None
                    and not pd.isna(t.get("fault_block"))
                    and str(t.get("fault_block")).strip()
                    else None
                ),
                "pressure_system": (
                    str(t.get("pressure_system")).strip()
                    if t.get("pressure_system") is not None
                    and not pd.isna(t.get("pressure_system"))
                    and str(t.get("pressure_system")).strip()
                    else None
                ),
            }
            for i, t in enumerate(tops_raw)
            if t.get("depth") is not None
        ]

        contacts_raw = _df_or_list(ancillary.get("fluid_contacts"))
        contacts = [
            {
                "id": f"contact-{i}-{c.get('name', i)}",
                "type": str(c.get("contact_type") or c.get("name", "OWC")).upper(),
                "name": str(c.get("contact_type") or c.get("name", "OWC")),
                # Prefer stored TVDss; fall back to depth for legacy rows without tvdss.
                "depth": float(
                    c.get("tvdss")
                    if c.get("tvdss") is not None
                    else c.get("depth", 0.0)
                ),
                "depth_md": float(c.get("depth", 0.0)),
                "tvdss": float(c["tvdss"]) if c.get("tvdss") is not None else None,
            }
            for i, c in enumerate(contacts_raw)
            if c.get("depth") is not None
        ]

        perfs_raw = _df_or_list(ancillary.get("perforations"))
        perforations = [
            {
                "id": f"perf-{i}-{p.get('name', i)}",
                "name": str(p.get("name") or f"Perf-{i + 1}"),
                "top": float(p.get("top", 0.0)),
                "bottom": float(p.get("bottom", p.get("top", 0.0))),
                "description": str(p.get("description") or ""),
                **{
                    _cn: _clean_perf_test_value(p.get(_cn), _is_text)
                    for _cn, _cd, _is_text in db_models.PERFORATION_TEST_COLUMNS
                },
            }
            for i, p in enumerate(perfs_raw)
            if p.get("top") is not None
        ]

        mg_peaks_raw = (
            list(eph_cfg["mud_gas_peaks"])
            if (
                isinstance(eph_cfg, dict)
                and isinstance(eph_cfg.get("mud_gas_peaks"), list)
            )
            else _df_or_list(ancillary.get("mud_gas_peaks"))
        )

        def _opt_gas_num(val: Any) -> Optional[float]:
            if val is None:
                return None
            try:
                f = float(val)
                return f if np.isfinite(f) else None
            except (TypeError, ValueError):
                return None

        mud_gas_peaks = [
            {
                "id": f"mgp-{i}-{p.get('peak_id', i)}",
                "peak_id": int(p["peak_id"])
                if p.get("peak_id") is not None and str(p.get("peak_id")).isdigit()
                else None,
                "name": str(p.get("name") or f"Show-{i + 1}"),
                "depth": float(p.get("depth", 0.0)),
                "depth_bottom": _opt_gas_num(p.get("depth_bottom")),
                "tgas": _opt_gas_num(p.get("tgas")),
                "c1": _opt_gas_num(p.get("c1")),
                "c2": _opt_gas_num(p.get("c2")),
                "c3": _opt_gas_num(p.get("c3")),
                "ic4": _opt_gas_num(p.get("ic4")),
                "nc4": _opt_gas_num(p.get("nc4")),
                "c4": _opt_gas_num(p.get("c4")),
                "ic5": _opt_gas_num(p.get("ic5")),
                "nc5": _opt_gas_num(p.get("nc5")),
                "c5": _opt_gas_num(p.get("c5")),
                "remarks": str(p.get("remarks") or ""),
            }
            for i, p in enumerate(mg_peaks_raw)
            if p.get("depth") is not None
        ]

        hs_raw = (
            list(eph_cfg["hole_sections"])
            if (
                isinstance(eph_cfg, dict)
                and isinstance(eph_cfg.get("hole_sections"), list)
            )
            else _df_or_list(ancillary.get("hole_sections"))
        )
        hole_sections = [
            {
                "id": f"hs-{i}-{s.get('name', i)}",
                "name": str(s.get("name") or f"Section-{i + 1}"),
                "top": float(s.get("top", 0.0)),
                "bottom": float(s.get("bottom", s.get("top", 0.0))),
                "bit_size": float(s["bit_size"])
                if s.get("bit_size") is not None and pd.notna(s.get("bit_size"))
                else None,
                "mud_type": str(s.get("mud_type") or "WBM").upper(),
                "mud_weight": float(s["mud_weight"])
                if s.get("mud_weight") is not None and pd.notna(s.get("mud_weight"))
                else None,
                "mud_salinity": float(s["mud_salinity"])
                if s.get("mud_salinity") is not None and pd.notna(s.get("mud_salinity"))
                else None,
                "rmf": float(s["rmf"])
                if s.get("rmf") is not None and pd.notna(s.get("rmf"))
                else None,
                "rmf_temp": float(s["rmf_temp"])
                if s.get("rmf_temp") is not None and pd.notna(s.get("rmf_temp"))
                else None,
            }
            for i, s in enumerate(hs_raw)
            if s.get("top") is not None
        ]
        if (
            hole_sections
            and depth_s is not None
            and (
                "BS" not in curves_map
                or not any(v is not None for v in curves_map.get("BS", []))
            )
        ):
            bs_synth = _synthesize_bitsize_series(depth_s, hole_sections)
            if bs_synth.notna().any():
                curves_map["BS"] = [
                    round(float(x), 4) if pd.notna(x) else None
                    for x in bs_synth.tolist()
                ]
                stats["BS"] = _curve_summary_stats(bs_synth, depth_s)

        core_samples_list: List[Dict[str, Any]] = []
        scal_pc_list: List[Dict[str, Any]] = []
        pc_scale_saved = (
            float(well_config["pc_scale_factor"])
            if (
                well_config.get("pc_scaling_applied")
                and well_config.get("pc_scale_factor") is not None
                and float(well_config.get("pc_scale_factor") or 0.0) > 1e-9
            )
            else None
        )
        core_data_raw = ancillary.get("core_data")
        core_meas_by_name: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
        core_meas_by_depth: Dict[float, Tuple[Optional[float], Optional[float]]] = {}
        if isinstance(core_data_raw, dict):
            for sn_k, sd_v in core_data_raw.items():
                m_df = sd_v.get("measurements")
                if isinstance(m_df, pd.DataFrame) and not m_df.empty:
                    p_c, k_c = None, None
                    for _, mr in m_df.iterrows():
                        pr = str(mr.get("property", "")).upper()
                        if (
                            pr in ("POR", "CPORE", "POROSITY")
                            and mr.get("value") is not None
                        ):
                            try:
                                v_p = float(mr["value"])
                                p_c = v_p / 100.0 if v_p > 1.0 else v_p
                            except (TypeError, ValueError):
                                pass
                        elif (
                            pr in ("PERM", "CPERM", "PERMEABILITY")
                            and mr.get("value") is not None
                        ):
                            try:
                                k_c = float(mr["value"])
                            except (TypeError, ValueError):
                                pass
                    if p_c is not None or k_c is not None:
                        core_meas_by_name[str(sn_k).strip()] = (p_c, k_c)
                        core_meas_by_depth[round(float(sd_v.get("depth", 0.0)), 2)] = (
                            p_c,
                            k_c,
                        )

            for sname, sdict in core_data_raw.items():
                s_depth = float(sdict.get("depth", 0.0))
                meas_df = sdict.get("measurements")
                poro_val = None
                perm_val = None
                perm_vert_val = None
                poro_amb_val = None
                perm_air_val = None
                grain_density_val = None
                qv_val = None
                sw_val = None
                so_val = None
                m_core_val = None
                n_core_val = None
                raw_depth_val = None
                shift_m_val = None
                if isinstance(meas_df, pd.DataFrame) and not meas_df.empty:
                    for _, mrow in meas_df.iterrows():
                        prop = str(mrow.get("property", "")).upper()
                        if (
                            prop in ("POR", "CPORE", "POROSITY")
                            and mrow.get("value") is not None
                        ):
                            v_p = float(mrow["value"])
                            poro_val = v_p / 100.0 if v_p > 1.0 else v_p
                        elif (
                            prop in ("PERM", "CPERM", "PERMEABILITY")
                            and mrow.get("value") is not None
                        ):
                            perm_val = float(mrow["value"])
                        elif (
                            prop
                            in (
                                "CGRAIN_DENSITY",
                                "GRAIN_DENSITY",
                                "CGD",
                                "RHOG",
                                "RHOMA",
                                "MATRIX_DENSITY",
                            )
                            and mrow.get("value") is not None
                        ):
                            grain_density_val = float(mrow["value"])
                        elif (
                            prop in ("QV", "QV_CORE", "CEC_QV", "CORE_QV")
                            and mrow.get("value") is not None
                        ):
                            qv_val = float(mrow["value"])
                        elif (
                            prop in ("CPERMV", "PERM_V", "KV", "PERMEABILITY_VERTICAL")
                            and mrow.get("value") is not None
                        ):
                            perm_vert_val = float(mrow["value"])
                        elif (
                            prop in ("CSAT_WATER", "SW", "SW_CORE", "SAT_WATER")
                            and mrow.get("value") is not None
                        ):
                            sw_val = float(mrow["value"])
                        elif (
                            prop in ("CSAT_OIL", "SO", "SO_CORE", "SAT_OIL")
                            and mrow.get("value") is not None
                        ):
                            so_val = float(mrow["value"])
                        elif (
                            prop in ("M_CORE", "CORE_M", "M_CEMENTATION")
                            and mrow.get("value") is not None
                        ):
                            m_core_val = float(mrow["value"])
                        elif (
                            prop in ("N_CORE", "CORE_N", "N_SATURATION")
                            and mrow.get("value") is not None
                        ):
                            n_core_val = float(mrow["value"])
                        elif (
                            prop in ("CPORE_AMB", "CPORE_ORI", "POR_AMB")
                            and mrow.get("value") is not None
                        ):
                            v_pamb = float(mrow["value"])
                            poro_amb_val = v_pamb / 100.0 if v_pamb > 1.0 else v_pamb
                        elif (
                            prop in ("CPERM_AIR", "CPERM_ORI", "PERM_AIR")
                            and mrow.get("value") is not None
                        ):
                            perm_air_val = float(mrow["value"])
                        elif (
                            prop in ("RAW_DEPTH", "DRILLER_DEPTH")
                            and mrow.get("value") is not None
                        ):
                            raw_depth_val = float(mrow["value"])
                        elif (
                            prop in ("SHIFT_M", "CORE_SHIFT")
                            and mrow.get("value") is not None
                        ):
                            shift_m_val = float(mrow["value"])

                eff_p_scal = (
                    poro_val
                    if poro_val is not None
                    else (
                        core_meas_by_name.get(str(sname).strip(), (None, None))[0]
                        or core_meas_by_depth.get(round(s_depth, 2), (None, None))[0]
                    )
                )
                eff_k_scal = (
                    perm_val
                    if perm_val is not None
                    else (
                        core_meas_by_name.get(str(sname).strip(), (None, None))[1]
                        or core_meas_by_depth.get(round(s_depth, 2), (None, None))[1]
                    )
                )

                pc_df = sdict.get("pc")
                has_pc = isinstance(pc_df, pd.DataFrame) and not pc_df.empty
                if has_pc:
                    for _, prow in pc_df.iterrows():
                        pc_v = prow.get("pressure", prow.get("pc"))
                        sw_v = prow.get("saturation", prow.get("sw"))
                        if (
                            pc_v is None
                            or sw_v is None
                            or pd.isna(pc_v)
                            or pd.isna(sw_v)
                        ):
                            continue
                        exp_str = str(
                            prow.get("type") or prow.get("experiment_type") or "micp"
                        )
                        pc_float = float(pc_v)
                        pc_item: Dict[str, Any] = {
                            "sample_name": str(sname),
                            "depth": s_depth,
                            "porosity": eff_p_scal,
                            "permeability": eff_k_scal,
                            "pc": pc_float,
                            "sw": float(sw_v),
                            "experiment_type": exp_str,
                            "cycle": str(prow.get("cycle") or "drainage"),
                        }
                        if pc_scale_saved and (
                            exp_str.endswith("_res")
                            or well_config.get("pc_scaling_applied")
                        ):
                            pc_item["pc_lab"] = round(pc_float / pc_scale_saved, 4)
                            pc_item["pc_res"] = pc_float
                        scal_pc_list.append(pc_item)

                facies_raw = sdict.get("facies")
                facies_str = str(facies_raw).strip() if facies_raw is not None else ""
                drying_raw = sdict.get("drying_method")
                drying_str = str(drying_raw).strip() if drying_raw is not None else ""
                if drying_str.lower() in ("nan", "none"):
                    drying_str = ""
                # Include in RCA list if it has RCA measurements, facies, or if it's an empty sample stub without SCAL Pc
                if (
                    poro_val is not None
                    or perm_val is not None
                    or grain_density_val is not None
                    or qv_val is not None
                    or m_core_val is not None
                    or n_core_val is not None
                    or sw_val is not None
                    or bool(facies_str)
                    or bool(drying_str)
                    or not has_pc
                ):
                    eff_raw_d = raw_depth_val if raw_depth_val is not None else s_depth
                    eff_shift = (
                        shift_m_val
                        if shift_m_val is not None
                        else round(s_depth - eff_raw_d, 3)
                    )
                    sample_entry: Dict[str, Any] = {
                        "sample_name": str(sname),
                        "depth": s_depth,
                        "raw_depth": eff_raw_d,
                        "shift_m": eff_shift,
                        "porosity": poro_val,
                        "permeability": perm_val,
                        "grain_density": grain_density_val,
                        "facies": facies_str or None,
                    }
                    if qv_val is not None:
                        sample_entry["qv"] = qv_val
                    if m_core_val is not None:
                        sample_entry["m"] = m_core_val
                    if n_core_val is not None:
                        sample_entry["n"] = n_core_val
                    sample_entry["drying_method"] = drying_str or None
                    if perm_vert_val is not None:
                        sample_entry["permeability_vertical"] = perm_vert_val
                    if sw_val is not None:
                        sample_entry["sw"] = sw_val
                    if so_val is not None:
                        sample_entry["so"] = so_val
                    if poro_amb_val is not None:
                        sample_entry["porosity_amb"] = poro_amb_val
                        if poro_val is not None:
                            sample_entry["porosity_res"] = poro_val
                    if perm_air_val is not None:
                        sample_entry["perm_air"] = perm_air_val
                        if perm_val is not None:
                            sample_entry["perm_liquid"] = perm_val
                    if sdict.get("description"):
                        sample_entry["description"] = str(sdict["description"])
                    if sdict.get("remark"):
                        sample_entry["remark"] = str(sdict["remark"])
                    core_samples_list.append(sample_entry)

        core_samples_list.sort(key=lambda r: (r["depth"], r["sample_name"]))
        scal_pc_list.sort(key=lambda r: (r["depth"], r["sample_name"], r["pc"]))

        # Detect shifted / stress- or Klinkenberg-corrected core curves from core samples
        # and config so raw core stays RAW while shifted/corrected core moves to EDITED.
        has_core_shift = bool(well_config.get("core_shift_applied")) or any(
            abs(float(s.get("shift_m") or 0.0)) > 1e-6 for s in core_samples_list
        )
        if any(s.get("porosity_amb") is not None for s in core_samples_list):
            db_edited_calc_run_curves.add("CPORE")
        if any(s.get("perm_air") is not None for s in core_samples_list):
            db_edited_calc_run_curves.add("CPERM")

        from quick_pp.core.curve_provenance import classify_well_curves

        curve_categories = classify_well_curves(
            list(curves_map.keys()),
            curve_provenance=well_header.get("curve_provenance"),
            curve_lineage=well_header.get("curve_lineage")
            if isinstance(well_header.get("curve_lineage"), list)
            else None,
            calc_run_curves=db_calc_run_curves,
            edited_calc_run_curves=db_edited_calc_run_curves,
            core_shift_applied=has_core_shift,
        )

        return _sanitize_for_json(
            {
                "project_id": project_id,
                "well_name": well_name,
                "row_count": col_payload.get("row_count", 0),
                "columns": col_payload.get("columns", []),
                "curves": curves_map,
                "curve_categories": curve_categories,
                "stats": stats,
                "tops": tops,
                "contacts": contacts,
                "perforations": perforations,
                "hole_sections": hole_sections,
                "mud_gas_peaks": mud_gas_peaks,
                "core_samples": core_samples_list,
                "scal_pc": scal_pc_list,
                "pressure_tests": _df_or_list(ancillary.get("pressure_tests")),
                "survey": _df_or_list(
                    ancillary.get("well_surveys")
                    if "well_surveys" in ancillary
                    else ancillary.get("directional_surveys")
                ),
                "header": well_header,
                "config": {
                    k: v for k, v in well_config.items() if not k.startswith("_")
                },
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve well bundle: {e}"
        ) from e
