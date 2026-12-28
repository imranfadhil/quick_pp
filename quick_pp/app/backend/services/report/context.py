"""Report service submodule: context."""

import math
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
from sqlalchemy import select

from quick_pp import logger
from quick_pp.app.backend.services.database import (
    _get_merged_dataframe_sync,
    get_project_summary,
)
from quick_pp.app.backend.services.workspace import _synthesize_bitsize_series
from quick_pp.app.backend.utils.db import get_db
from quick_pp.borehole_corrections import ENV_QC_REASON_BITS
from quick_pp.database import objects as db_objects
from quick_pp.environment import environment_from_config
from quick_pp.las_handler import extract_las_metadata
from quick_pp.plotter import report_plots
from quick_pp.ressum import calc_reservoir_summary
from quick_pp.upscaling import upscale_logs

from ._common import (
    _ENV_CURVE_ORDER,
    _ENV_CURVE_UNITS,
    GENERIC_PLACEHOLDER_ZONES,
    ReportPrerequisiteError,
    _classify_curve_provenance,
    _col_series,
    _compute_perm_parity,
    _compute_porosity_parity,
    _dominant_env_reason,
    _ensure_evaluated_curves,
    _load_saved_project_module_entry,
    _missing_report_curves,
    _normalize_zone_name,
    _resolve_perm_series,
    _resolve_perm_trans_series,
    _resolve_report_litho_model_key,
    _safe_float,
    _select_conditioned_curve,
)
from .data_loaders import (
    _collect_relperm_summary,
    _compute_field_summary,
    _gather_and_analyze_fpt_data,
    _load_project_wells_fast,
)
from .validation import (
    summarize_gate_checks,
    validate_fdp_report_payload,
)


def build_report_context(
    project_id: Union[int, str],
    well_names: Optional[List[str]] = None,
    cutoffs: Optional[Dict[str, float]] = None,
    zones: Optional[List[str]] = None,
    target_zones: Optional[List[str]] = None,
    fwl_tvdss: Optional[float] = None,
    min_depth: Optional[float] = None,
    max_depth: Optional[float] = None,
    enabled_section_ids: Optional[set[str]] = None,
    model_params: Optional[Dict[str, Any]] = None,
    sat_basis: Optional[str] = None,
    depth_unit: str = "m",
) -> Dict[str, Any]:
    """Collect and compute all petrophysical tables, model parameters, and statistical digests for a project.

    ``sat_basis`` selects the porosity/saturation pair used for the cut-offs and for net, pay, FWL inference,
    upscaling and Monte Carlo: 'total' (PHIT / SWT, project default) or 'effective' (PHIE / SWE). When omitted,
    resolves from the project-level SSOT ``poro_sat_basis``. The report never substitutes one basis for the
    other; curves that were not saved are flagged in the anomaly list.
    """
    from scipy.stats import linregress

    from quick_pp.app.backend.services.database import get_project_poro_sat_basis
    from quick_pp.basis import get_basis_contract, normalize_basis, parse_explicit_basis

    pid = int(project_id)
    explicit_basis = parse_explicit_basis(sat_basis) if sat_basis is not None else None
    if sat_basis is not None and explicit_basis is None:
        raise ValueError(f"sat_basis must be 'effective' or 'total', got '{sat_basis}'")
    sat_basis = explicit_basis or normalize_basis(get_project_poro_sat_basis(pid))
    basis_contract = get_basis_contract(sat_basis)
    depth_unit = "ft" if str(depth_unit or "m").strip().lower() == "ft" else "m"
    depth_scale = 3.28084 if depth_unit == "ft" else 1.0
    sat_phi_name, sat_sw_name = basis_contract.phi_col, basis_contract.sw_col
    sat_basis_curves = (sat_phi_name, sat_sw_name)

    project_name, selected_wells_meta = _load_project_wells_fast(pid, well_names)

    cut = cutoffs or {"vsh": 0.40, "phie": 0.08, "sw": 0.65}
    # Only explicit curve mnemonics (upper case) are checked; the generic keys 'vsh'/'phie'/'sw' always mean
    # "the cut-off on the active basis curve" and must not be mistaken for the PHIE/SWE mnemonics.
    cut_keys_upper = {str(k) for k in cut if str(k).isupper()}
    _opposite = {"PHIT", "SWT"} if sat_basis == "effective" else {"PHIE", "SWE"}
    if cut_keys_upper & _opposite:
        raise ValueError(
            f"cutoffs contain {sorted(cut_keys_upper & _opposite)} which belong to the opposite basis of "
            f"sat_basis='{sat_basis}'. Use the generic keys 'vsh', 'phie', 'sw' or {sat_phi_name}/{sat_sw_name}."
        )
    vsh_cut = _safe_float(cut.get("vsh", cut.get("VSHALE", 0.40)), 0.40)
    phie_cut = _safe_float(
        cut.get("phie", cut.get(sat_phi_name, 0.08)), 0.08
    )  # porosity cut-off on the basis curve
    sw_cut = _safe_float(
        cut.get("sw", cut.get(sat_sw_name, 0.65)), 0.65
    )  # saturation cut-off on the basis curve
    # Generic ressum routines name their inputs PHIT/SWT; they hold the basis curves here.
    ressum_cutoffs = {"VSHALE": vsh_cut, "PHIT": phie_cut, "SWT": sw_cut}
    need_upscaling = (
        enabled_section_ids is None or "09_upscaling" in enabled_section_ids
    )

    wells_inventory: List[Dict[str, Any]] = []
    qaqc_table: List[Dict[str, Any]] = []
    upscaling_table: List[Dict[str, Any]] = []
    well_zonal_rows: List[Dict[str, Any]] = []
    anomaly_flags: List[Dict[str, str]] = []
    hole_sections_rows: List[Dict[str, Any]] = []
    env_well_rows: List[Dict[str, Any]] = []
    invasion_well_rows: List[Dict[str, Any]] = []
    env_assumptions_seen: List[str] = []
    resolved_envs: List[Any] = []
    depth_align_well_rows: List[Dict[str, Any]] = []
    depth_align_curve_rows: List[Dict[str, Any]] = []
    depth_align_reports_by_well: Dict[str, Dict[str, Any]] = {}
    requested_model = model_params or {}
    req_da_cfg = (
        requested_model.get("depth_align_params")
        if isinstance(requested_model.get("depth_align_params"), dict)
        else {}
    )
    da_ref_curve = str(
        req_da_cfg.get("referenceCurve", req_da_cfg.get("reference_curve", "GR"))
        or "GR"
    ).upper()
    da_max_shift_m = _safe_float(
        req_da_cfg.get("maxShiftM", req_da_cfg.get("max_shift", 3.0)), 3.0
    )
    da_win_size_m = _safe_float(
        req_da_cfg.get("windowSizeM", req_da_cfg.get("window_size", 40.0)), 40.0
    )
    da_excl_bh = bool(
        req_da_cfg.get("excludeBadhole", req_da_cfg.get("exclude_badhole", True))
    )
    req_perm_source = (
        str(
            requested_model.get("perm_source")
            or (
                requested_model.get("volumetric_params", {}).get("permSource")
                if isinstance(requested_model.get("volumetric_params"), dict)
                else None
            )
            or "auto"
        )
        .strip()
        .lower()
    )
    if req_perm_source not in ("auto", "perm_trans", "perm_transform", "perm"):
        req_perm_source = "auto"
    req_core_poro_curve = (
        str(requested_model.get("core_poro_curve") or sat_phi_name).strip().upper()
    )
    if req_core_poro_curve not in ("PHIE", "PHIT"):
        req_core_poro_curve = sat_phi_name

    combined_dfs: List[pd.DataFrame] = []
    unfiltered_dfs: List[pd.DataFrame] = []
    missing_prereqs: List[Dict[str, Any]] = []
    merged_configs: Dict[str, Any] = {}
    all_zones_seen: List[str] = []
    evaluated_zones_seen: List[str] = []
    total_logged_thickness = 0.0
    any_scal_data = False
    requested_zones = [
        _normalize_zone_name(z)
        for z in (zones or target_zones or [])
        if z and _normalize_zone_name(z).upper() not in GENERIC_PLACEHOLDER_ZONES
    ]
    z_filter_upper = {z.upper() for z in requested_zones}

    for w_meta in selected_wells_meta:
        w_name = str(w_meta["name"])
        try:
            raw_df = _get_merged_dataframe_sync(pid, w_name)
        except Exception:
            raw_df = pd.DataFrame()
        if raw_df.empty:
            continue

        w_cfg = w_meta.get("well_config") or {}
        if w_cfg:
            merged_configs.update(w_cfg)
        requested_model = model_params or {}
        well_litho_model = (
            str(
                requested_model.get("litho_model_key")
                or requested_model.get("litho_model")
                or w_cfg.get("litho_model_key")
                or w_cfg.get("litho_model")
                or ""
            )
            .strip()
            .lower()
        )
        is_bulk_shale = well_litho_model == "vsh_bulk"

        w_df = raw_df.copy()
        if "ZONES" not in w_df.columns or not w_df["ZONES"].notna().any():
            w_df["ZONES"] = "Main Reservoir"
        else:
            w_df["ZONES"] = w_df["ZONES"].map(_normalize_zone_name)

        # Trim unlogged surface casing / post-TD intervals where all curves are NaN
        w_df = report_plots._trim_to_logged_interval(w_df)

        if min_depth is not None:
            w_df = w_df[
                pd.to_numeric(w_df["DEPTH"], errors="coerce") >= float(min_depth)
            ]
        if max_depth is not None:
            w_df = w_df[
                pd.to_numeric(w_df["DEPTH"], errors="coerce") <= float(max_depth)
            ]

        if w_df.empty:
            continue

        for z_val in w_df["ZONES"].dropna().unique():
            z_str = str(z_val).strip()
            if (
                z_str
                and z_str.upper() not in GENERIC_PLACEHOLDER_ZONES
                and z_str not in all_zones_seen
            ):
                all_zones_seen.append(z_str)

        from quick_pp.las_handler import extract_well_df_elevation

        header_info = w_cfg.get("_header_data") or {}
        df_val = float(
            extract_well_df_elevation(header_info, w_cfg, target_depth_uom="m")
            or _safe_float(
                header_info.get("DF")
                or header_info.get("EDF")
                or header_info.get("KB")
                or header_info.get("EKB")
                or w_cfg.get("df_elev")
                or w_cfg.get("kb_elev")
                or w_cfg.get("kb")
                or 25.0,
                25.0,
            )
        )

        # Enforce strict TVD / TVDss check (Spec 2.1: Never substitute MD into TVD/TVDss)
        has_tvd = False
        if (
            "TVD" in w_df.columns
            and pd.to_numeric(w_df["TVD"], errors="coerce").notna().any()
        ):
            has_tvd = True
            tvd_s = pd.to_numeric(w_df["TVD"], errors="coerce")
            if (
                "TVDSS" not in w_df.columns
                or not pd.to_numeric(w_df["TVDSS"], errors="coerce").notna().any()
            ):
                w_df["TVDSS"] = tvd_s - df_val
        elif (
            "TVDSS" in w_df.columns
            and pd.to_numeric(w_df["TVDSS"], errors="coerce").notna().any()
        ):
            has_tvd = True
            tvdss_s = pd.to_numeric(w_df["TVDSS"], errors="coerce")
            w_df["TVD"] = tvdss_s + df_val
        else:
            anomaly_flags.append(
                {
                    "category": "Missing Directional Survey / TVD",
                    "target": w_name,
                    "message": "True Vertical Depth (TVD) curve is absent; MD must not be substituted into TVDss Leverett-J height equations.",
                    "mitigation": "Load directional survey to compute TVD and TVDss (= TVD - DF) prior to multi-well fluid contact and SHF initialization.",
                }
            )

        # Capture genuinely available non-empty curves before filling evaluation defaults
        raw_curves = [
            c
            for c in w_df.columns
            if c not in ("DEPTH", "DEPT", "WELL_NAME", "ZONES")
            and w_df[c].notna().any()
        ]
        if any(c.upper() in ("PC", "KRW", "KRO", "SCAL_PC") for c in raw_curves):
            any_scal_data = True

        # Prioritize canonical Field Inventory curves for display in Table 2.1
        priority_order = [
            "TVD",
            "TVDSS",
            "GR",
            "RT",
            "NPHI",
            "RHOB",
            "VCLAY",
            "PHIT",
            "PERM",
            "SWT",
            "ROCK_FLAG",
            "PERM_TRANS",
            "SHF",
        ]
        raw_upper_map = {str(c).upper(): str(c) for c in raw_curves}
        display_curves = [
            raw_upper_map[k] for k in priority_order if k in raw_upper_map
        ] + [c for c in raw_curves if str(c).upper() not in priority_order]

        has_real_logs = any(
            str(c).upper()
            in (
                "GR",
                "RT",
                "RD",
                "RDEP",
                "RILD",
                "LLD",
                "NPHI",
                "RHOB",
                "PHIT",
                "PHIE",
                "PERM",
                "SWT",
            )
            for c in raw_curves
        )
        if has_real_logs:
            w_df = _ensure_evaluated_curves(w_df, w_name)
            # No estimation: every curve the report basis needs must have been saved by the evaluation steps.
            _missing_curves = _missing_report_curves(w_df, sat_basis, is_bulk_shale)
            if _missing_curves:
                missing_prereqs.append({"well": w_name, "missing": _missing_curves})
                continue
            if not any(
                c in w_df.columns
                and pd.to_numeric(w_df[c], errors="coerce").notna().any()
                for c in ("PERM", "PERM_TRANS", "PERM_TRANSFORM")
            ):
                anomaly_flags.append(
                    {
                        "category": "Permeability not saved",
                        "target": w_name,
                        "message": "No saved PERM or PERM_TRANS curve; permeability statistics for this well are not available and were not estimated.",
                        "mitigation": "Run and save the Permeability step (or the permeability transform), then regenerate the report.",
                    }
                )
            if is_bulk_shale:
                # Bulk-shale results are used as saved only; absent bulk-model curves stay absent.
                for curve in ("VCLAY", "PHIT", "PHIE", "SWE"):
                    w_df[curve] = raw_df[curve] if curve in raw_df.columns else np.nan
            unfiltered_dfs.append(w_df)

        if is_bulk_shale:
            w_df["_REPORT_VSHALE"] = _col_series(w_df, "VSHALE", np.nan)
            if w_df["_REPORT_VSHALE"].isna().any():
                anomaly_flags.append(
                    {
                        "category": "Missing bulk shale",
                        "target": w_name,
                        "message": "Bulk VSHALE is missing at one or more samples; those samples are excluded from shale-cutoff calculations.",
                        "mitigation": "Save a calibrated bulk-shale evaluation before generating the report.",
                    }
                )
        else:
            # Samples without a saved VCLAY stay NaN and are excluded from shale-cutoff calculations
            # (no constant padding).
            w_df["_REPORT_VSHALE"] = _col_series(w_df, "VCLAY", np.nan)

        d_s = pd.to_numeric(w_df["DEPTH"], errors="coerce").dropna()
        d_min = float(d_s.min()) if not d_s.empty else 0.0
        d_max = float(d_s.max()) if not d_s.empty else 0.0
        td = max(0.0, d_max - d_min)
        total_logged_thickness += td

        # Inventory row
        eval_curve_names = {
            "VCLAY",
            "VSHALE",
            "_REPORT_VSHALE",
            "PHIT",
            "PHIE",
            "PERM",
            "SWT",
            "SWE",
            "ROCK_FLAG",
            "PERM_TRANS",
            "SHF",
            "BADHOLE",
            "HC_FLAG",
            "TIGHT_FLAG",
            "COAL_FLAG",
            "CPORE",
            "CPERM",
            "CPORE_UNSHIFTED",
            "CPERM_UNSHIFTED",
            "CPORE_AMB",
            "CPERM_AIR",
            "CPORE_ORI",
            "CPERM_ORI",
        }
        provenance = _classify_curve_provenance(raw_curves)
        raw_curves_only = [
            c for c in provenance["raw"] if c.upper() not in eval_curve_names
        ]
        edited_curves_found = provenance["edited"]
        computed_curves_found = [
            c for c in provenance["computed"] if c.upper() not in eval_curve_names
        ]

        # Coverage of each raw curve (% of the logged interval with a valid value), so the table can show
        # only the primary measurements with their completeness instead of every column.
        raw_coverage: Dict[str, float] = {}
        n_rows_w = max(len(w_df), 1)
        for c in raw_curves_only:
            try:
                raw_coverage[c] = round(
                    100.0
                    * float(pd.to_numeric(w_df[c], errors="coerce").notna().sum())
                    / n_rows_w,
                    0,
                )
            except Exception:
                continue

        eval_curves_only = [
            c
            for c in [
                "VCLAY",
                "PHIT",
                "PHIE",
                "PERM",
                "SWT",
                "ROCK_FLAG",
                "SHF",
                "CPORE",
                "CPERM",
                "BADHOLE",
            ]
            if c in w_df.columns and w_df[c].notna().any()
        ]

        cpore_cnt = (
            int(pd.to_numeric(w_df["CPORE"], errors="coerce").notna().sum())
            if "CPORE" in w_df.columns
            else 0
        )
        core_cnt = max(int(w_meta.get("core_sample_count") or 0), cpore_cnt)
        scal_curves_found = [
            c
            for c in ("PC", "KRW", "KRO", "SCAL_PC")
            if c in w_df.columns and w_df[c].notna().any()
        ]
        core_facies_cnt = int(w_meta.get("core_facies_count") or 0)
        if core_facies_cnt == 0 and "CORE_FACIES" in w_df.columns:
            core_facies_cnt = int(
                w_df["CORE_FACIES"]
                .dropna()
                .astype(str)
                .str.strip()
                .replace({"": np.nan, "nan": np.nan, "None": np.nan})
                .notna()
                .sum()
            )
        n_scal = int(w_meta.get("scal_sample_count") or len(scal_curves_found))
        if core_cnt > 0 or n_scal > 0:
            fac_tag = f" ({core_facies_cnt} facies)" if core_facies_cnt > 0 else ""
            core_status_str = f"RCA: {core_cnt} pts{fac_tag} | SCAL: {n_scal} pts"
        else:
            core_status_str = "No Core Plugs"
        mud_gas_cnt = int(w_meta.get("mud_gas_peak_count") or 0)

        press_cnt = int(w_meta.get("pressure_test_count") or 0)
        w_hole_sections = list(w_meta.get("hole_sections") or [])
        w_hs_cnt = int(w_meta.get("hole_section_count") or len(w_hole_sections))
        for hs_item in w_hole_sections:
            if not isinstance(hs_item, dict):
                continue
            hole_sections_rows.append(
                {
                    "well_name": w_name,
                    "name": str(hs_item.get("name") or "Section"),
                    "top": _safe_float(hs_item.get("top"), 0.0),
                    "bottom": _safe_float(hs_item.get("bottom"), 0.0),
                    "bit_size": (
                        round(float(hs_item["bit_size"]), 3)
                        if hs_item.get("bit_size") is not None
                        else None
                    ),
                    "mud_type": str(hs_item.get("mud_type") or "WBM").upper(),
                    "mud_weight": (
                        round(float(hs_item["mud_weight"]), 2)
                        if hs_item.get("mud_weight") is not None
                        else None
                    ),
                    "mud_salinity": (
                        int(round(float(hs_item["mud_salinity"])))
                        if hs_item.get("mud_salinity") is not None
                        else None
                    ),
                    "rmf": (
                        round(float(hs_item["rmf"]), 4)
                        if hs_item.get("rmf") is not None
                        else None
                    ),
                    "rmf_temp": (
                        round(float(hs_item["rmf_temp"]), 1)
                        if hs_item.get("rmf_temp") is not None
                        else None
                    ),
                    "rm": (
                        round(float(hs_item["rm"]), 4)
                        if hs_item.get("rm") is not None
                        else None
                    ),
                    "rm_temp": (
                        round(float(hs_item["rm_temp"]), 1)
                        if hs_item.get("rm_temp") is not None
                        else None
                    ),
                    "rmc": (
                        round(float(hs_item["rmc"]), 4)
                        if hs_item.get("rmc") is not None
                        else None
                    ),
                    "rmc_temp": (
                        round(float(hs_item["rmc_temp"]), 1)
                        if hs_item.get("rmc_temp") is not None
                        else None
                    ),
                    "bht": (
                        round(float(hs_item["bht"]), 1)
                        if hs_item.get("bht") is not None
                        else None
                    ),
                    "bht_depth": (
                        round(float(hs_item["bht_depth"]), 1)
                        if hs_item.get("bht_depth") is not None
                        else None
                    ),
                    "filtrate_density": (
                        round(float(hs_item["filtrate_density"]), 3)
                        if hs_item.get("filtrate_density") is not None
                        else None
                    ),
                    "kcl_pct": (
                        round(float(hs_item["kcl_pct"]), 2)
                        if hs_item.get("kcl_pct") is not None
                        else None
                    ),
                    "barite": bool(hs_item.get("barite"))
                    if hs_item.get("barite") is not None
                    else False,
                }
            )
        has_env_corr_well = any(
            (
                f"{lg}_ENV_CORR" in w_df.columns
                and pd.to_numeric(w_df[f"{lg}_ENV_CORR"], errors="coerce").notna().any()
            )
            or (
                f"{lg}_QC_STATUS" in w_df.columns
                and pd.to_numeric(w_df[f"{lg}_QC_STATUS"], errors="coerce").ge(0).any()
            )
            for lg in _ENV_CURVE_ORDER
        )
        wells_inventory.append(
            {
                "name": w_name,
                "uwi": str(w_meta.get("uwi") or w_name),
                "kb": round(df_val, 1),
                "has_tvd": has_tvd,
                "min_depth": round(d_min, 1),
                "max_depth": round(d_max, 1),
                "td": round(td, 1),
                "curves": display_curves[:13],
                "raw_curves": raw_curves_only,
                "raw_coverage": raw_coverage,
                "edited_curves": edited_curves_found,
                "computed_curves": computed_curves_found,
                "eval_curves": eval_curves_only,
                "available_curves": raw_curves,
                "core_sample_count": core_cnt,
                "core_facies_count": core_facies_cnt,
                "core_status": core_status_str,
                "has_core": f"Yes ({core_cnt} pts)" if core_cnt > 0 else "No",
                "mud_gas_peak_count": mud_gas_cnt,
                "pressure_test_count": press_cnt,
                "has_pressure": f"Yes ({press_cnt} pts)" if press_cnt > 0 else "No",
                "hole_section_count": w_hs_cnt,
                "has_hole_sections": (
                    f"Yes ({w_hs_cnt} sec)" if w_hs_cnt > 0 else "No"
                ),
                "has_env_corr": has_env_corr_well,
                "formation_top_count": int(
                    w_meta.get("formation_top_count")
                    or len(
                        [
                            z
                            for z in w_df["ZONES"].dropna().unique()
                            if str(z).upper() not in GENERIC_PLACEHOLDER_ZONES
                        ]
                    )
                ),
                "zones": [
                    str(z)
                    for z in w_df["ZONES"].dropna().unique()
                    if str(z).upper() not in GENERIC_PLACEHOLDER_ZONES
                ],
            }
        )

        # Apply Top Bar Zone Filter if specified
        if z_filter_upper and "ZONES" in w_df.columns:
            w_df = w_df[
                w_df["ZONES"].astype(str).str.strip().str.upper().isin(z_filter_upper)
            ]
            if w_df.empty:
                continue

        combined_dfs.append(w_df)

        # Resolve per-well logging environment (LAS header + saved module_params['qaqc-env'] + request env_corr_params + hole sections)
        req_env_p = (
            requested_model.get("env_corr_params")
            if isinstance(requested_model.get("env_corr_params"), dict)
            else {}
        )
        saved_w_mp = (
            w_cfg.get("module_params", {}).get("qaqc-env")
            if isinstance(w_cfg.get("module_params"), dict)
            else None
        )
        saved_env_p: Dict[str, Any] = {}
        proj_env_entry = _load_saved_project_module_entry(
            pid, "qaqc-env", requested_zones
        )
        if isinstance(proj_env_entry, dict) and isinstance(
            proj_env_entry.get("params"), dict
        ):
            saved_env_p.update(dict(proj_env_entry["params"]))
        if isinstance(saved_w_mp, dict) and saved_w_mp:
            matched_entry = None
            if z_filter_upper:
                for z_k, z_v in saved_w_mp.items():
                    if str(z_k).strip().upper() in z_filter_upper and isinstance(
                        z_v, dict
                    ):
                        matched_entry = z_v
                        break
            if matched_entry is None:
                matched_entry = next(iter(saved_w_mp.values()))
            if isinstance(matched_entry, dict) and isinstance(
                matched_entry.get("params"), dict
            ):
                saved_env_p.update(dict(matched_entry["params"]))
        env_src_cfg: Dict[str, Any] = {}
        if isinstance(header_info, dict) and header_info:
            try:
                las_meta = extract_las_metadata(header_info, fallback_well_name=w_name)
                env_src_cfg.update(
                    {k: v for k, v in dict(las_meta).items() if v is not None}
                )
            except Exception:
                pass
            if isinstance(header_info.get("header_overrides"), dict):
                env_src_cfg.update(
                    {
                        k: v
                        for k, v in header_info["header_overrides"].items()
                        if v is not None
                    }
                )
        for k, v in w_cfg.items():
            if not str(k).startswith("_") and v is not None:
                env_src_cfg[k] = v

        env_overrides: Dict[str, Any] = {}
        for p_src in (saved_env_p, req_env_p):
            if not p_src:
                continue
            if p_src.get("mudType") or p_src.get("mud_type"):
                mt_cand = str(p_src.get("mudType") or p_src.get("mud_type")).upper()
                if mt_cand in ("WBM", "OBM", "SBM"):
                    env_overrides["mud_type"] = mt_cand
            if (
                p_src.get("mudWeight") is not None
                or p_src.get("mud_weight") is not None
            ):
                env_overrides["mud_weight_ppg"] = p_src.get(
                    "mudWeight", p_src.get("mud_weight")
                )
            if (
                p_src.get("bitsizeDefault") is not None
                or p_src.get("bitsize_default") is not None
            ):
                env_overrides["bit_size"] = p_src.get(
                    "bitsizeDefault", p_src.get("bitsize_default")
                )
            if (
                p_src.get("salinityPpm") is not None
                or p_src.get("salinity_ppm") is not None
            ):
                env_overrides["mud_salinity_ppm"] = p_src.get(
                    "salinityPpm", p_src.get("salinity_ppm")
                )
            if (
                p_src.get("formationSalinityPpm") is not None
                or p_src.get("formation_salinity_ppm") is not None
            ):
                env_overrides["formation_salinity_ppm"] = p_src.get(
                    "formationSalinityPpm", p_src.get("formation_salinity_ppm")
                )
            if p_src.get("rmf") is not None and _safe_float(p_src.get("rmf"), 0.0) > 0:
                env_overrides["rmf"] = float(p_src["rmf"])
                if (
                    p_src.get("rmfTempC") is not None
                    or p_src.get("rmf_temp_c") is not None
                ):
                    env_overrides["rmf_temp"] = float(
                        p_src.get("rmfTempC", p_src.get("rmf_temp_c"))
                    )
                    env_overrides["rmf_temp_unit"] = "degC"
            if (
                p_src.get("offshore")
                and _safe_float(p_src.get("waterDepth", p_src.get("water_depth")), 0.0)
                > 0
            ):
                env_overrides["water_depth"] = float(
                    p_src.get("waterDepth", p_src.get("water_depth"))
                )
                env_overrides["water_depth_unit"] = str(
                    p_src.get("waterDepthUnit", p_src.get("water_depth_unit", "m"))
                ).lower()
                if (
                    p_src.get("seabedTempC") is not None
                    or p_src.get("seabed_temp_c") is not None
                ):
                    env_overrides["seabed_temp_c"] = float(
                        p_src.get("seabedTempC", p_src.get("seabed_temp_c"))
                    )
            elif p_src.get("offshore") is False:
                env_overrides["water_depth"] = 0.0
                env_overrides["water_depth_unit"] = "m"
            if p_src.get("rm") is not None and _safe_float(p_src.get("rm"), 0.0) > 0:
                env_overrides["rm"] = float(p_src["rm"])
                if (
                    p_src.get("rmTempC") is not None
                    or p_src.get("rm_temp_c") is not None
                ):
                    env_overrides["rm_temp"] = float(
                        p_src.get("rmTempC", p_src.get("rm_temp_c"))
                    )
                    env_overrides["rm_temp_unit"] = "degC"
            if (
                p_src.get("surfaceTempC") is not None
                or p_src.get("surface_temp_c") is not None
            ):
                env_overrides["surface_temp"] = float(
                    p_src.get("surfaceTempC", p_src.get("surface_temp_c"))
                )
                env_overrides["surface_temp_unit"] = "degC"
            elif (
                p_src.get("surfaceTemp") is not None
                or p_src.get("surface_temp") is not None
            ):
                st_unit_raw = (
                    str(
                        p_src.get("surfaceTempUnit")
                        or p_src.get("surface_temp_unit")
                        or p_src.get("tempUnit")
                        or p_src.get("temp_unit")
                        or "degF"
                    )
                    .strip()
                    .lower()
                )
                st_unit = "degC" if st_unit_raw in ("c", "degc", "celsius") else "degF"
                env_overrides["surface_temp"] = float(
                    p_src.get("surfaceTemp", p_src.get("surface_temp"))
                )
                env_overrides["surface_temp_unit"] = st_unit
            if (
                p_src.get("tempGradCPerKm") is not None
                or p_src.get("temp_gradient_c_per_km") is not None
            ):
                env_overrides["temp_gradient_c_per_km"] = float(
                    p_src.get("tempGradCPerKm", p_src.get("temp_gradient_c_per_km"))
                )
            else:
                tg_f = p_src.get(
                    "tempGrad", p_src.get("tempGradient", p_src.get("temp_grad"))
                )
                if tg_f is not None:
                    tg_unit_raw = (
                        str(
                            p_src.get("tempGradUnit")
                            or p_src.get("temp_grad_unit")
                            or p_src.get("tempUnit")
                            or "degF/100ft"
                        )
                        .strip()
                        .lower()
                    )
                    if "c/km" in tg_unit_raw or "degc/km" in tg_unit_raw:
                        env_overrides["temp_gradient_c_per_km"] = float(tg_f)
                    elif "c/100m" in tg_unit_raw or "degc/100m" in tg_unit_raw:
                        env_overrides["temp_gradient_c_per_km"] = float(tg_f) * 10.0
                    else:
                        env_overrides["temp_gradient_c_per_km"] = (
                            float(tg_f) * (5.0 / 9.0) * (1000.0 / 30.48)
                        )

        use_hs_well = bool(
            req_env_p.get(
                "useHoleSections",
                req_env_p.get(
                    "use_hole_sections",
                    requested_model.get("use_hole_sections", True),
                ),
            )
        )
        if use_hs_well and w_hole_sections:
            mp_list = []
            hs_bht_records = []
            for s_hs in w_hole_sections:
                if (
                    isinstance(s_hs, dict)
                    and s_hs.get("top") is not None
                    and s_hs.get("bottom") is not None
                ):
                    mp_list.append(
                        {
                            "top": float(s_hs["top"]),
                            "bottom": float(s_hs["bottom"]),
                            "bit_size_in": s_hs.get("bit_size"),
                            "mud_type": str(s_hs.get("mud_type") or "WBM").upper(),
                            "mud_weight_ppg": s_hs.get("mud_weight"),
                            "salinity_ppm": s_hs.get("mud_salinity"),
                            "rmf": s_hs.get("rmf"),
                            "rmf_temp_c": s_hs.get("rmf_temp"),
                            "rm": s_hs.get("rm"),
                            "rm_temp_c": s_hs.get("rm_temp"),
                            "rmc": s_hs.get("rmc"),
                            "rmc_temp_c": s_hs.get("rmc_temp"),
                            "filtrate_density": s_hs.get("filtrate_density"),
                            "kcl_pct": s_hs.get("kcl_pct"),
                            "barite": bool(s_hs.get("barite"))
                            if s_hs.get("barite") is not None
                            else False,
                        }
                    )
                    if s_hs.get("bht") is not None:
                        bht_d = (
                            float(s_hs["bht_depth"])
                            if s_hs.get("bht_depth") is not None
                            else float(s_hs["bottom"])
                        )
                        hs_bht_records.append(
                            {"depth_m": bht_d, "temp_c": float(s_hs["bht"])}
                        )
            if mp_list:
                env_overrides["mud_program"] = mp_list
            if hs_bht_records and "bht_records" not in env_overrides:
                env_overrides["bht_records"] = hs_bht_records

        if env_src_cfg.get("mud_type") is not None and str(
            env_src_cfg["mud_type"]
        ).upper() not in ("WBM", "OBM", "SBM"):
            env_src_cfg.pop("mud_type", None)

        raw_duom = str(
            req_env_p.get("depthUnit")
            or req_env_p.get("depth_unit")
            or w_meta.get("depth_uom")
            or env_src_cfg.get("datum_unit")
            or "m"
        ).lower()
        eff_duom = "ft" if raw_duom in ("ft", "f", "feet", "foot") else "m"
        try:
            well_env = environment_from_config(
                env_src_cfg, env_overrides, depth_unit=eff_duom
            )
        except Exception:
            well_env = environment_from_config({}, {}, depth_unit="m")
        resolved_envs.append(well_env)
        for a_msg in well_env.assumptions:
            if a_msg not in env_assumptions_seen:
                env_assumptions_seen.append(a_msg)

        w_tool_type = str(
            req_env_p.get("toolType")
            or req_env_p.get("tool_type")
            or saved_env_p.get("toolType")
            or w_cfg.get("tool_type")
            or "WL"
        ).upper()
        if w_tool_type not in ("WL", "LWD"):
            w_tool_type = "WL"
        w_mud_types = sorted(
            {iv.mud_type for iv in well_env.mud_program if iv.mud_type}
            or {well_env.default_mud_type}
        )
        w_mud_str = "/".join(w_mud_types)

        # QA/QC row
        n_samples = len(w_df)
        cali_s = _col_series(w_df, "CALI", np.nan)
        bs_default_val = _safe_float(
            merged_configs.get("bitsize_default", well_env.default_bit_size_in), 8.5
        )
        if (
            "ENV_BS" in w_df.columns
            and pd.to_numeric(w_df["ENV_BS"], errors="coerce").notna().any()
        ):
            bs_s = _col_series(w_df, "ENV_BS", bs_default_val)
        elif (
            "BS" in w_df.columns
            and pd.to_numeric(w_df["BS"], errors="coerce").notna().any()
        ):
            bs_s = _col_series(w_df, "BS", bs_default_val)
        elif use_hs_well and w_hole_sections and "DEPTH" in w_df.columns:
            bs_hs = _synthesize_bitsize_series(w_df["DEPTH"], w_hole_sections)
            bs_s = bs_hs.fillna(bs_default_val)
            bs_s.index = w_df.index
        else:
            bs_s = pd.Series(bs_default_val, index=w_df.index, dtype=float)
        drho_s = _col_series(w_df, "DRHO", np.nan)
        rhob_s = _col_series(w_df, "RHOB", np.nan)
        nphi_s = _col_series(w_df, "NPHI", np.nan)

        if "BADHOLE" in w_df.columns and w_df["BADHOLE"].notna().any():
            bh_mask = _col_series(w_df, "BADHOLE", 0.0) >= 1.0
        else:
            bh_conds = []
            if cali_s.notna().any():
                bh_conds.append(
                    (cali_s - bs_s)
                    > _safe_float(merged_configs.get("cali_threshold"), 2.0)
                )
            if drho_s.notna().any():
                bh_conds.append(
                    drho_s.abs()
                    > _safe_float(merged_configs.get("drho_threshold"), 0.15)
                )
            if rhob_s.notna().any():
                bh_conds.append(
                    rhob_s < _safe_float(merged_configs.get("rhob_min"), 1.95)
                )
            if bh_conds:
                bh_mask = bh_conds[0]
                for c in bh_conds[1:]:
                    bh_mask = bh_mask | c
                bh_mask = bh_mask.fillna(False)
            else:
                bh_mask = ((rhob_s < 2.0) | (nphi_s > 0.42)).fillna(False)
        bh_cnt = int(bh_mask.sum())
        bh_pct = 100.0 * bh_cnt / max(n_samples, 1)

        hc_mask = _col_series(w_df, "HC_FLAG", 0.0) >= 1.0
        hc_pct = 100.0 * float(hc_mask.mean()) if n_samples > 0 else 0.0
        tight_cnt = int((_col_series(w_df, "TIGHT_FLAG", 0.0) >= 1.0).sum())
        coal_cnt = int((_col_series(w_df, "COAL_FLAG", 0.0) >= 1.0).sum())

        gr_clean = _select_conditioned_curve(w_df, "GR", weight_by_conf=False).dropna()
        rhob_clean = _select_conditioned_curve(
            w_df, "RHOB", weight_by_conf=False
        ).dropna()
        gr_p50 = float(np.percentile(gr_clean, 50)) if not gr_clean.empty else 55.0
        rhob_p50 = (
            float(np.percentile(rhob_clean, 50)) if not rhob_clean.empty else 2.42
        )

        # Per-well Borehole Environmental Correction & Sensor Confidence Audit
        env_curves_w: List[str] = []
        conf_vals_w: List[float] = []
        unrel_pcts_w: List[float] = []
        env_deltas_w: Dict[str, str] = {
            "GR": "—",
            "NPHI": "—",
            "RHOB": "—",
            "RT": "—",
        }
        for lg_k in _ENV_CURVE_ORDER:
            c_col = f"{lg_k}_ENV_CORR"
            st_col = f"{lg_k}_QC_STATUS"
            cf_col = f"{lg_k}_QC_CONF"
            dl_col = f"{lg_k}_CORR_DELTA"
            if (
                c_col in w_df.columns
                and pd.to_numeric(w_df[c_col], errors="coerce").notna().any()
            ) or (
                st_col in w_df.columns
                and pd.to_numeric(w_df[st_col], errors="coerce").ge(0).any()
            ):
                env_curves_w.append(lg_k)
            if st_col in w_df.columns:
                st_s = pd.to_numeric(w_df[st_col], errors="coerce")
                valid_st = st_s >= 0
                n_st = int(valid_st.sum())
                if n_st > 0:
                    unrel_pcts_w.append(100.0 * float((st_s == 2).sum()) / n_st)
            if cf_col in w_df.columns:
                cf_s = pd.to_numeric(w_df[cf_col], errors="coerce").dropna()
                if not cf_s.empty:
                    conf_vals_w.append(float(cf_s.mean()))
            if lg_k in env_deltas_w:
                if dl_col in w_df.columns:
                    dl_s = pd.to_numeric(w_df[dl_col], errors="coerce").dropna()
                elif c_col in w_df.columns and lg_k in w_df.columns:
                    if lg_k == "RT":
                        dl_s = (
                            np.log10(
                                pd.to_numeric(w_df[c_col], errors="coerce").clip(
                                    lower=1e-3
                                )
                            )
                            - np.log10(
                                pd.to_numeric(w_df[lg_k], errors="coerce").clip(
                                    lower=1e-3
                                )
                            )
                        ).dropna()
                    else:
                        dl_s = (
                            pd.to_numeric(w_df[c_col], errors="coerce")
                            - pd.to_numeric(w_df[lg_k], errors="coerce")
                        ).dropna()
                else:
                    dl_s = pd.Series(dtype=float)
                if not dl_s.empty:
                    fmt_spec = "+.1f" if lg_k == "GR" else "+.3f"
                    env_deltas_w[lg_k] = format(float(dl_s.median()), fmt_spec)

        w_has_env = len(env_curves_w) > 0
        w_mean_conf = round(float(np.mean(conf_vals_w)), 3) if conf_vals_w else None
        w_max_unrel = round(max(unrel_pcts_w), 1) if unrel_pcts_w else 0.0
        sev_s = (
            pd.to_numeric(w_df["HOLE_SEVERITY"], errors="coerce")
            if "HOLE_SEVERITY" in w_df.columns
            else pd.Series(dtype=float)
        )
        w_severe_pct = (
            round(100.0 * float((sev_s >= 2).mean()), 1)
            if not sev_s.dropna().empty
            else round(bh_pct, 1)
        )
        reason_w_s = (
            pd.to_numeric(w_df["ENV_QC_REASON"], errors="coerce").fillna(0).astype(int)
            if "ENV_QC_REASON" in w_df.columns
            else pd.Series(dtype=int)
        )
        w_cycle_skips = (
            int(
                (
                    (reason_w_s.to_numpy(dtype=int) & ENV_QC_REASON_BITS["CYCLE_SKIP"])
                    != 0
                ).sum()
            )
            if not reason_w_s.empty
            else 0
        )
        w_res_mismatch = (
            int(
                (
                    (
                        reason_w_s.to_numpy(dtype=int)
                        & ENV_QC_REASON_BITS["RES_MUD_MISMATCH"]
                    )
                    != 0
                ).sum()
            )
            if not reason_w_s.empty
            else 0
        )
        w_dom_reason = _dominant_env_reason(reason_w_s)

        if w_has_env:
            env_well_rows.append(
                {
                    "well_name": w_name,
                    "tool_type": w_tool_type,
                    "mud_type": w_mud_str,
                    "hole_sections": w_hs_cnt,
                    "curves": ", ".join(env_curves_w),
                    "mean_conf": w_mean_conf,
                    "unreliable_pct": w_max_unrel,
                    "severe_hole_pct": w_severe_pct,
                    "cycle_skips": w_cycle_skips,
                    "delta_gr": env_deltas_w["GR"],
                    "delta_nphi": env_deltas_w["NPHI"],
                    "delta_rhob": env_deltas_w["RHOB"],
                    "delta_rt": env_deltas_w["RT"],
                    "dominant_reason": w_dom_reason,
                }
            )

        # Radial Resistivity Invasion Profile summary per well
        if "INVASION_PROFILE" in w_df.columns or "INVASION_FLAG" in w_df.columns:
            inv_fl = (
                pd.to_numeric(w_df["INVASION_FLAG"], errors="coerce").fillna(0)
                if "INVASION_FLAG" in w_df.columns
                else pd.Series(0, index=w_df.index)
            )
            inv_pr = (
                pd.to_numeric(w_df["INVASION_PROFILE"], errors="coerce").fillna(0)
                if "INVASION_PROFILE" in w_df.columns
                else pd.Series(0, index=w_df.index)
            )
            di_s = (
                pd.to_numeric(w_df["DI_EST"], errors="coerce").dropna()
                if "DI_EST" in w_df.columns
                else pd.Series(dtype=float)
            )
            rt_ref_s = _select_conditioned_curve(w_df, "RT", weight_by_conf=False)
            n_rt_valid = max(int(rt_ref_s.notna().sum()), 1)
            inv_cnt = int((inv_fl > 0).sum())
            inv_pct_w = round(100.0 * inv_cnt / n_rt_valid, 1)
            water_like_pct = round(100.0 * float((inv_pr == 1).sum()) / n_rt_valid, 1)
            hc_like_pct = round(100.0 * float((inv_pr == 2).sum()) / n_rt_valid, 1)
            anom_pct = round(100.0 * float((inv_pr == 3).sum()) / n_rt_valid, 1)
            tight_inv_pct = round(100.0 * float((inv_pr == 4).sum()) / n_rt_valid, 1)
            med_di = round(float(di_s.median()), 1) if not di_s.empty else None
            p90_di = (
                round(float(np.nanpercentile(di_s, 90)), 1)
                if len(di_s) >= 3
                else med_di
            )
            invasion_well_rows.append(
                {
                    "well_name": w_name,
                    "mud_type": w_mud_str,
                    "samples": n_rt_valid,
                    "invaded_pct": inv_pct_w,
                    "water_like_pct": water_like_pct,
                    "hc_like_pct": hc_like_pct,
                    "anomalous_pct": anom_pct,
                    "tight_pct": tight_inv_pct,
                    "median_di_in": med_di,
                    "p90_di_in": p90_di,
                }
            )
            if anom_pct > 15.0:
                anomaly_flags.append(
                    {
                        "category": "Anomalous Resistivity Invasion Contrast",
                        "target": w_name,
                        "message": (
                            f"{anom_pct:.1f}% of resistivity samples exhibit anomalous Rxo/Rt contrast "
                            "(INVASION_PROFILE = 3, exceeding expected Rmf/Rw bounds)."
                        ),
                        "mitigation": "Verify depth alignment between shallow/medium/deep resistivity curves, Rmf @ Tmeas input, and thin-bed shoulder effects.",
                    }
                )

        if w_res_mismatch > 0:
            anomaly_flags.append(
                {
                    "category": "Resistivity Tool / Mud-Type Mismatch",
                    "target": w_name,
                    "message": (
                        f"Laterolog resistivity flagged in non-conductive {w_mud_str} mud across {w_res_mismatch} samples (ENV_QC_REASON bit 512)."
                    ),
                    "mitigation": "Confirm induction/propagation resistivity tool type or switch mud system metadata before water saturation evaluation.",
                }
            )
        if w_has_env and w_max_unrel > 20.0:
            anomaly_flags.append(
                {
                    "category": "Low Borehole Sensor Confidence",
                    "target": w_name,
                    "message": (
                        f"Up to {w_max_unrel:.1f}% of environmentally corrected samples are rated UNRELIABLE "
                        f"(mean confidence = {w_mean_conf if w_mean_conf is not None else 0.0:.2f}; dominant cause: {w_dom_reason})."
                    ),
                    "mitigation": "Enable QC confidence weighting (`confidence_weighting=True`) or bad-hole fallback across low-confidence washouts.",
                }
            )
        if n_samples > 0 and (100.0 * w_cycle_skips / n_samples) > 5.0:
            anomaly_flags.append(
                {
                    "category": "Sonic Cycle-Skip Excursions",
                    "target": w_name,
                    "message": (
                        f"Detected {w_cycle_skips} sonic cycle-skip samples ({100.0 * w_cycle_skips / n_samples:.1f}% of interval) removed in DT_ENV_CORR."
                    ),
                    "mitigation": "Use DT_ENV_CORR or density-neutron porosity across cycle-skipped intervals.",
                }
            )

        # Inter-Log Depth Alignment & Run Tie-In QC (bed-boundary |df/dz| cross-correlation)
        w_da_off = 0
        w_da_max_shift = 0.0
        if "DEPTH" in w_df.columns and len(w_df) >= 30:
            try:
                from quick_pp.depth_alignment import evaluate_depth_alignment

                da_in_df = w_df
                if "ENV_QC_REASON" in w_df.columns and any(
                    c in w_df.columns for c in ("DTC", "DT", "DTCO")
                ):
                    cs_mask = (
                        pd.to_numeric(w_df["ENV_QC_REASON"], errors="coerce")
                        .fillna(0)
                        .astype(int)
                        .to_numpy(dtype=int)
                        & ENV_QC_REASON_BITS["CYCLE_SKIP"]
                    ) != 0
                    if cs_mask.any():
                        da_in_df = w_df.copy()
                        for dt_c in ("DTC", "DT", "DTCO"):
                            if dt_c in da_in_df.columns:
                                da_in_df.loc[cs_mask, dt_c] = np.nan
                da_rep = evaluate_depth_alignment(
                    da_in_df,
                    ref_curve=da_ref_curve,
                    max_shift=da_max_shift_m,
                    window_size=da_win_size_m,
                    window_step=max(5.0, da_win_size_m / 4.0),
                    exclude_badhole=da_excl_bh,
                    depth_unit="m",
                )
                da_curves = list(da_rep.get("curves") or [])
                if da_curves:
                    depth_align_reports_by_well[w_name] = da_rep
                    eff_ref = str(da_rep.get("reference_curve") or da_ref_curve)
                    w_ori_curves: List[str] = []
                    w_off_details: List[str] = []
                    w_da_aligned = 0
                    w_da_minor = 0
                    w_da_var = 0
                    worst_c = da_curves[0]["curve"]
                    for cr in da_curves:
                        cname = str(cr["curve"])
                        has_ori = f"{cname}_ORI" in w_df.columns
                        if has_ori:
                            w_ori_curves.append(cname)
                        sh_m = float(cr.get("suggested_shift_m") or 0.0)
                        cf_v = float(cr.get("confidence") or 0.0)
                        st_v = str(cr.get("status") or "ALIGNED")
                        var_d = bool(cr.get("variable_drift"))
                        if abs(sh_m) >= w_da_max_shift:
                            w_da_max_shift = abs(sh_m)
                            worst_c = cname
                        if st_v == "OFF_DEPTH":
                            w_da_off += 1
                            if cf_v >= 0.45:
                                w_off_details.append(f"{cname} ({sh_m:+.2f} m)")
                        elif st_v == "MINOR":
                            w_da_minor += 1
                        elif st_v == "ALIGNED":
                            w_da_aligned += 1
                        if var_d:
                            w_da_var += 1
                        depth_align_curve_rows.append(
                            {
                                "well_name": w_name,
                                "curve": cname,
                                "ref_curve": eff_ref,
                                "samples": int(cr.get("valid_samples") or 0),
                                "shift_m": round(sh_m, 3),
                                "shift_samples": round(
                                    float(cr.get("suggested_shift_samples") or 0.0), 2
                                ),
                                "p95_drift_m": round(
                                    float(cr.get("p95_abs_drift_m") or 0.0), 3
                                ),
                                "variable_drift": var_d,
                                "peak_corr": round(
                                    float(cr.get("peak_corr") or 0.0), 3
                                ),
                                "zero_corr": round(
                                    float(cr.get("zero_lag_corr") or 0.0), 3
                                ),
                                "confidence": round(cf_v, 2),
                                "has_ori": has_ori,
                                "status": st_v,
                            }
                        )
                    w_da_status = (
                        "OFF_DEPTH"
                        if w_da_off > 0
                        else ("MINOR_DRIFT" if w_da_minor > 0 else "ALIGNED")
                    )
                    depth_align_well_rows.append(
                        {
                            "well_name": w_name,
                            "ref_curve": eff_ref,
                            "evaluated_count": len(da_curves),
                            "aligned_count": w_da_aligned,
                            "minor_count": w_da_minor,
                            "off_depth_count": w_da_off,
                            "variable_drift_count": w_da_var,
                            "max_abs_shift_m": round(w_da_max_shift, 3),
                            "worst_curve": worst_c,
                            "conditioned_curves": (
                                ", ".join(sorted(set(w_ori_curves)))
                                if w_ori_curves
                                else "—"
                            ),
                            "status": w_da_status,
                        }
                    )
                    if w_off_details:
                        anomaly_flags.append(
                            {
                                "category": "Inter-Log Depth Mismatch",
                                "target": w_name,
                                "message": (
                                    f"Bed-boundary cross-correlation vs {eff_ref} flagged off-depth curve(s): "
                                    f"{', '.join(w_off_details)} (max |Δz| = {w_da_max_shift:.2f} m)."
                                ),
                                "mitigation": (
                                    "Apply bulk or dynamic depth shift in Data & QA/QC -> Inter-Log Depth Alignment "
                                    "(original curve preserved as *_ORI) prior to porosity/invasion evaluation."
                                ),
                            }
                        )
            except Exception as exc:
                logger.debug(f"Depth alignment QC skipped for {w_name}: {exc}")

        if w_res_mismatch > 0:
            qc_status = "FLAGGED (Res/Mud Mismatch)"
        elif bh_pct > 15.0:
            qc_status = "FLAGGED (>15% Washout)"
        elif w_da_off > 0 and w_da_max_shift > 0.50:
            qc_status = "FLAGGED (Off-Depth Logs)"
        elif w_has_env and w_max_unrel > 20.0:
            qc_status = "REVIEW (Low Conf)"
        else:
            qc_status = "PASS"

        delta_gr = "—"
        delta_rhob = "—"
        delta_nphi = "—"
        if "GR_NORM" in w_df.columns and "GR" in w_df.columns:
            d_gr = (
                pd.to_numeric(w_df["GR_NORM"], errors="coerce")
                - pd.to_numeric(w_df["GR"], errors="coerce")
            ).dropna()
            if not d_gr.empty:
                delta_gr = f"{float(d_gr.median()):+.1f}"
        if "RHOB_NORM" in w_df.columns and "RHOB" in w_df.columns:
            d_rhob = (
                pd.to_numeric(w_df["RHOB_NORM"], errors="coerce")
                - pd.to_numeric(w_df["RHOB"], errors="coerce")
            ).dropna()
            if not d_rhob.empty:
                delta_rhob = f"{float(d_rhob.median()):+.3f}"
        if "NPHI_NORM" in w_df.columns and "NPHI" in w_df.columns:
            d_nphi = (
                pd.to_numeric(w_df["NPHI_NORM"], errors="coerce")
                - pd.to_numeric(w_df["NPHI"], errors="coerce")
            ).dropna()
            if not d_nphi.empty:
                delta_nphi = f"{float(d_nphi.median()):+.3f}"

        if bh_pct > 15.0:
            anomaly_flags.append(
                {
                    "category": "Borehole Rugosity / Washout",
                    "target": w_name,
                    "message": f"Bad-hole flag exceeds 15% threshold ({bh_pct:.1f}%, {bh_cnt} depth samples).",
                    "mitigation": "Applied GR-derived shale fallback and excluded rugose intervals from density porosity calibration.",
                }
            )

        qaqc_table.append(
            {
                "well_name": w_name,
                "samples": n_samples,
                "badhole_count": bh_cnt,
                "badhole_pct": round(bh_pct, 2),
                "hc_pct": round(hc_pct, 2),
                "tight_count": tight_cnt,
                "coal_count": coal_cnt,
                "gr_p50": round(gr_p50, 2),
                "rhob_p50": round(rhob_p50, 3),
                "delta_gr": delta_gr,
                "delta_rhob": delta_rhob,
                "delta_nphi": delta_nphi,
                "has_env_corr": w_has_env,
                "env_curves": ", ".join(env_curves_w) if env_curves_w else "—",
                "mean_qc_conf": w_mean_conf,
                "unreliable_pct": w_max_unrel,
                "hole_section_count": w_hs_cnt,
                "mud_type": w_mud_str,
                "status": qc_status,
            }
        )

        # Per-well Zonal Reservoir Summary (`calc_reservoir_summary`) strictly on evaluated reservoir intervals
        try:
            # Basis curves exactly (PHIE/SWE or PHIT/SWT); no PHIE<->PHIT or SWE<->SWT substitution.
            phi_col_name = sat_phi_name
            sw_col_name = sat_sw_name
            phi_eval = pd.to_numeric(
                w_df.get(phi_col_name, pd.Series(np.nan, index=w_df.index)),
                errors="coerce",
            )
            sw_eval = pd.to_numeric(
                w_df.get(sw_col_name, pd.Series(np.nan, index=w_df.index)),
                errors="coerce",
            )
            zone_eval = (
                w_df["ZONES"]
                if "ZONES" in w_df.columns
                else pd.Series("Main Reservoir", index=w_df.index)
            )
            real_zone_mask = ~zone_eval.astype(str).str.strip().str.upper().isin(
                {"MAIN RESERVOIR", "UNKNOWN", "NAN", ""}
            )
            has_real_zones = bool(real_zone_mask.any())

            eval_mask = (
                phi_eval.notna() & sw_eval.notna() & w_df["_REPORT_VSHALE"].notna()
            )
            if has_real_zones:
                eval_mask &= real_zone_mask

            if not eval_mask.any():
                continue

            eval_df = w_df.loc[eval_mask].copy()
            perm_eval_s, _ = _resolve_perm_series(eval_df, perm_source=req_perm_source)

            eval_tvd_arr = None
            for tvd_cand in ("TVD", "TVDSS"):
                if tvd_cand in eval_df.columns:
                    cand_s = pd.to_numeric(eval_df[tvd_cand], errors="coerce")
                    if (
                        cand_s.notna().sum() >= 2
                        and float(cand_s.max() - cand_s.min()) > 0
                    ):
                        eval_tvd_arr = cand_s.to_numpy(dtype=float)
                        break

            rs_df = calc_reservoir_summary(
                depth=pd.to_numeric(eval_df["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                ),
                vshale=pd.to_numeric(
                    eval_df["_REPORT_VSHALE"], errors="coerce"
                ).to_numpy(dtype=float),
                phit=pd.to_numeric(eval_df[phi_col_name], errors="coerce").to_numpy(
                    dtype=float
                ),
                swt=pd.to_numeric(eval_df[sw_col_name], errors="coerce").to_numpy(
                    dtype=float
                ),
                # Missing permeability stays NaN; ressum averages only samples with saved permeability.
                perm=perm_eval_s.to_numpy(dtype=float),
                zones=eval_df["ZONES"].astype(str).to_numpy(),
                cutoffs=ressum_cutoffs,
                tvd=eval_tvd_arr,
            )

            res_rows = {
                str(r.get("zones")): r
                for _, r in rs_df[rs_df["flag"] == "reservoir"].iterrows()
            }
            pay_rows = {
                str(r.get("zones")): r
                for _, r in rs_df[rs_df["flag"] == "pay"].iterrows()
            }
            zone_keys = list(
                dict.fromkeys(list(res_rows.keys()) + list(pay_rows.keys()))
            )

            for z_key in zone_keys:
                r_res = res_rows.get(z_key, {})
                r_pay = pay_rows.get(z_key, {})
                r_ref = r_pay if len(r_pay) > 0 else r_res

                top_md = _safe_float(r_ref.get("top"), d_min)
                bot_md = _safe_float(r_ref.get("bottom"), d_max)
                gross_v = _safe_float(r_ref.get("gross"), max(0.0, bot_md - top_md))
                if gross_v <= 0.0:
                    continue

                # Spec 1.1: Reject/flag catch-all zone ("Main Reservoir" / "Unknown") starting near 0 m or > 500 m
                if z_key.upper() in ("MAIN RESERVOIR", "UNKNOWN") and (
                    top_md <= 50.0 or gross_v > 500.0
                ):
                    anomaly_flags.append(
                        {
                            "category": "Rejected Unbounded Catch-All Zone",
                            "target": f"{w_name} ({z_key})",
                            "message": f"Catch-all zone '{z_key}' ({top_md:.1f}–{bot_md:.1f} m MD, gross {gross_v:.1f} m) exceeds 500 m thickness or starts near surface.",
                            "mitigation": "Excluded unbounded catch-all interval from volumetric Net Pay aggregation; assign explicit formation tops.",
                        }
                    )
                    if has_real_zones:
                        continue

                # Compute TVDss interval if TVD/TVDSS is available for this well
                top_tvdss: Optional[float] = None
                bot_tvdss: Optional[float] = None
                if has_tvd and "TVDSS" in eval_df.columns:
                    z_sub = eval_df[eval_df["ZONES"].astype(str) == z_key]
                    tvdss_sub = pd.to_numeric(z_sub["TVDSS"], errors="coerce").dropna()
                    if not tvdss_sub.empty:
                        top_tvdss = round(float(tvdss_sub.min()), 1)
                        bot_tvdss = round(float(tvdss_sub.max()), 1)

                # Net Reservoir properties (Spec 3.1)
                net_res_v = min(_safe_float(r_res.get("net"), 0.0), gross_v)
                ntg_res_v = min(
                    1.0,
                    max(
                        0.0,
                        _safe_float(
                            r_res.get("ntg"),
                            net_res_v / gross_v if gross_v > 0 else 0.0,
                        ),
                    ),
                )
                has_res = net_res_v > 0.0
                vsh_res_v = _safe_float(r_res.get("av_vshale"), 0.0) if has_res else 0.0
                phie_res_v = _safe_float(r_res.get("av_phit"), 0.0) if has_res else 0.0
                sw_res_v = _safe_float(r_res.get("av_swt"), 1.0) if has_res else 1.0
                perm_gm_res = (
                    _safe_float(r_res.get("av_perm_gm"), 0.0) if has_res else 0.0
                )

                # Net Pay properties (Spec 3.1)
                net_v = min(_safe_float(r_pay.get("net"), 0.0), gross_v)
                ntg_v = min(
                    1.0,
                    max(
                        0.0,
                        _safe_float(
                            r_pay.get("ntg"), net_v / gross_v if gross_v > 0 else 0.0
                        ),
                    ),
                )
                has_pay = net_v > 0.0
                phie_v = _safe_float(r_pay.get("av_phit"), 0.0) if has_pay else 0.0
                sw_v = _safe_float(r_pay.get("av_swt"), 1.0) if has_pay else 1.0
                vsh_v = _safe_float(r_pay.get("av_vshale"), 0.0) if has_pay else 0.0
                bvhc_v = (
                    _safe_float(r_pay.get("av_bvhc"), phie_v * (1.0 - sw_v))
                    if has_pay
                    else 0.0
                )
                hcpt_v = net_v * phie_v * max(0.0, 1.0 - sw_v) if has_pay else 0.0
                perm_gm = _safe_float(r_pay.get("av_perm_gm"), 0.0) if has_pay else 0.0
                perm_am = _safe_float(r_pay.get("av_perm_am"), 0.0) if has_pay else 0.0
                perm_hm = _safe_float(r_pay.get("av_perm_hm"), 0.0) if has_pay else 0.0
                kv_kh = (
                    _safe_float(
                        r_pay.get("kv_kh_ratio"),
                        perm_hm / perm_am if perm_am > 0 else 0.0,
                    )
                    if has_pay
                    else (
                        _safe_float(r_res.get("kv_kh_ratio"), 0.0) if has_res else 0.0
                    )
                )

                if z_key not in evaluated_zones_seen:
                    evaluated_zones_seen.append(z_key)

                well_zonal_rows.append(
                    {
                        "well_name": w_name,
                        "zone": z_key,
                        "top": round(top_md, 1),
                        "bottom": round(bot_md, 1),
                        "top_tvdss": top_tvdss,
                        "bottom_tvdss": bot_tvdss,
                        "tvdss_str": (
                            f"`{top_tvdss:.1f}–{bot_tvdss:.1f}`"
                            if top_tvdss is not None and bot_tvdss is not None
                            else "— (No TVD)"
                        ),
                        "gross": round(gross_v, 2),
                        "net_res": round(net_res_v, 2),
                        "ntg_res": round(ntg_res_v, 3),
                        "vsh_res": round(vsh_res_v, 3),
                        "phie_res": round(phie_res_v, 3),
                        "sw_res": round(sw_res_v, 3),
                        "perm_geom_res": round(perm_gm_res, 2),
                        "net_pay": round(net_v, 2),
                        "ntg": round(ntg_v, 3),
                        "vsh": round(vsh_v, 3),
                        "phie": round(phie_v, 3),
                        "sw": round(sw_v, 3),
                        "bvhc": round(bvhc_v, 3),
                        "hcpt": round(hcpt_v, 2),
                        "perm_geom": round(perm_gm, 2),
                        "perm_arith": round(perm_am, 2),
                        "perm_harm": round(perm_hm, 2),
                        "kv_kh": round(kv_kh, 3),
                    }
                )
        except Exception as exc:
            logger.debug(f"Reservoir summary fallback for {w_name}: {exc}")

        # Per-well Upscaling Summary (`upscale_logs`) — only run on evaluated target intervals
        if need_upscaling:
            try:
                up_src = (
                    eval_df
                    if "eval_df" in locals() and not eval_df.empty
                    else w_df.dropna(subset=[sat_phi_name, sat_sw_name], how="any")
                )
                if not up_src.empty:
                    up_in = pd.DataFrame(
                        {
                            "DEPTH": pd.to_numeric(up_src["DEPTH"], errors="coerce"),
                            "VCLAY": pd.to_numeric(
                                up_src["VCLAY"]
                                if "VCLAY" in up_src.columns
                                else up_src.get("_REPORT_VSHALE", 0.20),
                                errors="coerce",
                            ).fillna(0.20),
                            "_REPORT_VSHALE": pd.to_numeric(
                                up_src["_REPORT_VSHALE"]
                                if "_REPORT_VSHALE" in up_src.columns
                                else up_src.get("VCLAY", 0.20),
                                errors="coerce",
                            ).fillna(0.20),
                            # The upscaler's generic PHIT/PHIE/SWT columns hold the basis porosity and
                            # saturation curves (PHIE/SWE or PHIT/SWT), never a mixture.
                            "PHIT": _col_series(up_src, sat_phi_name, np.nan),
                            "PHIE": _col_series(up_src, sat_phi_name, np.nan),
                            "SWT": _col_series(up_src, sat_sw_name, np.nan),
                            "PERM": _resolve_perm_series(
                                up_src, perm_source=req_perm_source
                            )[0].clip(lower=1e-2),  # NaN stays NaN; upscaler skips it
                            "ZONES": up_src["ZONES"].astype(str),
                        }
                    ).dropna(subset=["DEPTH", "PHIT", "SWT"])
                    if not up_in.empty:
                        up_cell_sz = _safe_float(
                            merged_configs.get(
                                "upscaling_cell_size", w_cfg.get("upscaling_cell_size")
                            ),
                            2.0,
                        )
                        blocked = upscale_logs(
                            up_in,
                            cell_size=up_cell_sz,
                            by_zone=True,
                            depth_col="DEPTH",
                            zone_col="ZONES",
                            perm_method="geometric",
                            cutoffs=ressum_cutoffs,
                        )
                        k_am_col = (
                            "PERM_ARITH"
                            if "PERM_ARITH" in blocked.columns
                            else "PERM_ARITH_UP"
                        )
                        k_gm_col = (
                            "PERM_GEOM"
                            if "PERM_GEOM" in blocked.columns
                            else "PERM_GEOM_UP"
                        )
                        k_hm_col = (
                            "PERM_HARM"
                            if "PERM_HARM" in blocked.columns
                            else "PERM_HARM_UP"
                        )
                        phi_up_col = "PHIT" if "PHIT" in blocked.columns else "PHIT_UP"
                        sw_up_col = "SWT" if "SWT" in blocked.columns else "SWT_UP"

                        k_am = (
                            _safe_float(blocked[k_am_col].mean(), 0.0)
                            if k_am_col in blocked.columns
                            else 0.0
                        )
                        k_gm = (
                            _safe_float(blocked[k_gm_col].mean(), 0.0)
                            if k_gm_col in blocked.columns
                            else 0.0
                        )
                        k_hm = (
                            _safe_float(blocked[k_hm_col].mean(), 0.0)
                            if k_hm_col in blocked.columns
                            else 0.0
                        )
                        gross_m = (
                            round(float(up_in["DEPTH"].max() - up_in["DEPTH"].min()), 1)
                            if "DEPTH" in up_in.columns and len(up_in) > 1
                            else round(float(len(blocked) * up_cell_sz), 1)
                        )

                        # Net-reservoir calculation at fine scale (honor active report cutoffs)
                        v_cut_val = _safe_float(
                            ressum_cutoffs.get("VSHALE", ressum_cutoffs.get("vsh")),
                            vsh_cut,
                        )
                        p_cut_val = _safe_float(
                            ressum_cutoffs.get("PHIT", ressum_cutoffs.get("phie")),
                            phie_cut,
                        )
                        vsh_fine = pd.to_numeric(
                            up_in["_REPORT_VSHALE"]
                            if "_REPORT_VSHALE" in up_in.columns
                            else up_in["VCLAY"],
                            errors="coerce",
                        ).fillna(0.0)
                        phie_fine = pd.to_numeric(
                            up_in["PHIE"] if "PHIE" in up_in.columns else up_in["PHIT"],
                            errors="coerce",
                        ).fillna(0.0)
                        sw_fine = pd.to_numeric(up_in["SWT"], errors="coerce").fillna(
                            1.0
                        )

                        fine_res_mask = (vsh_fine <= v_cut_val) & (
                            phie_fine >= p_cut_val
                        )
                        if fine_res_mask.any():
                            phie_res_fine = round(
                                _safe_float(phie_fine[fine_res_mask].mean(), 0.0), 3
                            )
                            swt_res_fine = round(
                                _safe_float(sw_fine[fine_res_mask].mean(), 1.0), 3
                            )
                        else:
                            phie_res_fine = round(_safe_float(phie_fine.mean(), 0.0), 3)
                            swt_res_fine = round(_safe_float(sw_fine.mean(), 1.0), 3)

                        # Net-reservoir calculation at blocked cellular scale
                        vsh_up_col = (
                            "VCLAY"
                            if "VCLAY" in blocked.columns
                            else (
                                "_REPORT_VSHALE"
                                if "_REPORT_VSHALE" in blocked.columns
                                else None
                            )
                        )
                        vsh_blocked = (
                            pd.to_numeric(blocked[vsh_up_col], errors="coerce").fillna(
                                0.0
                            )
                            if vsh_up_col
                            else pd.Series(0.0, index=blocked.index)
                        )
                        phie_blocked = (
                            pd.to_numeric(blocked[phi_up_col], errors="coerce").fillna(
                                0.0
                            )
                            if phi_up_col in blocked.columns
                            else pd.Series(0.0, index=blocked.index)
                        )
                        sw_blocked = (
                            pd.to_numeric(blocked[sw_up_col], errors="coerce").fillna(
                                1.0
                            )
                            if sw_up_col in blocked.columns
                            else pd.Series(1.0, index=blocked.index)
                        )

                        blocked_res_mask = (vsh_blocked <= v_cut_val) & (
                            phie_blocked >= p_cut_val
                        )
                        if blocked_res_mask.any():
                            n_res_cells = int(blocked_res_mask.sum())
                            ntg_res_up = round(
                                float(n_res_cells / max(len(blocked), 1)), 3
                            )
                            phie_res_up = round(
                                _safe_float(phie_blocked[blocked_res_mask].mean(), 0.0),
                                3,
                            )
                            swt_res_up = round(
                                _safe_float(sw_blocked[blocked_res_mask].mean(), 1.0), 3
                            )
                        else:
                            n_res_cells = int(len(blocked))
                            ntg_res_up = 1.0
                            phie_res_up = round(
                                _safe_float(phie_blocked.mean(), 0.0), 3
                            )
                            swt_res_up = round(_safe_float(sw_blocked.mean(), 1.0), 3)

                        delta_phi_res = round(abs(phie_res_up - phie_res_fine), 3)
                        conservation_status = (
                            "✓ CONSERVED" if delta_phi_res <= 0.015 else "⚠ DIVERGENT"
                        )

                        upscaling_table.append(
                            {
                                "well_name": w_name,
                                "fine_samples": int(len(up_in)),
                                "n_cells": int(len(blocked)),
                                "gross_m": gross_m,
                                "phit_up": round(
                                    _safe_float(blocked[phi_up_col].mean(), 0.0), 3
                                )
                                if phi_up_col in blocked.columns
                                else 0.0,
                                "swt_up": round(
                                    _safe_float(blocked[sw_up_col].mean(), 1.0), 3
                                )
                                if sw_up_col in blocked.columns
                                else 1.0,
                                "k_arith": round(k_am, 1),
                                "k_geom": round(k_gm, 1),
                                "k_harm": round(k_hm, 2),
                                "kv_kh": round(k_hm / max(k_am, 1e-6), 3)
                                if k_am > 0
                                else 0.0,
                                "n_res_cells": n_res_cells,
                                "ntg_res_up": ntg_res_up,
                                "phie_res_up": phie_res_up,
                                "phie_res_fine": phie_res_fine,
                                "swt_res_up": swt_res_up,
                                "swt_res_fine": swt_res_fine,
                                "delta_phi_res": delta_phi_res,
                                "conservation_status": conservation_status,
                            }
                        )
            except Exception as exc:
                logger.debug(f"Upscaling summary fallback for {w_name}: {exc}")

    # Spec 1.2: Enforce strict validation of well datum (KB / RTE) across multi-well projects
    if len(wells_inventory) > 1:
        kb_unique = {w["kb"] for w in wells_inventory}
        if len(kb_unique) == 1:
            uniform_kb = next(iter(kb_unique))
            anomaly_flags.append(
                {
                    "category": "Well Datum (KB / RTE) Uniformity Warning",
                    "target": "Field Well Headers",
                    "message": f"100% of evaluated wells ({len(wells_inventory)}/{len(wells_inventory)}) share an identical KB/RTE datum ({uniform_kb:.1f} m), indicating a default fallback.",
                    "mitigation": "Verify individual rig Kelly Bushing (KB) / Rotary Table Elevations (RTE) in well headers to prevent sub-sea depth shifts in FWL modeling.",
                }
            )

    if missing_prereqs:
        raise ReportPrerequisiteError(sat_basis, missing_prereqs)

    if not combined_dfs and unfiltered_dfs:
        combined_dfs = unfiltered_dfs
    full_df = (
        pd.concat(combined_dfs, ignore_index=True) if combined_dfs else pd.DataFrame()
    )

    # Stratigraphic Target Filtering (`zones` / `target_zones` from Top Bar Zone Filter)
    cfg_target_zones = (
        requested_zones or target_zones or merged_configs.get("target_zones")
    )
    if cfg_target_zones and isinstance(cfg_target_zones, list):
        resolved_target_zones = [
            _normalize_zone_name(z)
            for z in cfg_target_zones
            if z and _normalize_zone_name(z).upper() not in GENERIC_PLACEHOLDER_ZONES
        ]
    else:
        candidate_targets = [
            z
            for z in evaluated_zones_seen
            if z.upper() not in GENERIC_PLACEHOLDER_ZONES
        ]
        resolved_target_zones = (
            candidate_targets
            if candidate_targets
            else (evaluated_zones_seen or all_zones_seen or ["Main Reservoir"])
        )

    target_zones_upper = {z.upper() for z in resolved_target_zones}
    if well_zonal_rows and target_zones_upper:
        filtered_wz = [
            r for r in well_zonal_rows if r["zone"].upper() in target_zones_upper
        ]
        if filtered_wz:
            well_zonal_rows = filtered_wz

    # Spec 3.1: Aggregate Zonal Summary across wells using Net-Thickness & Pore-Thickness weighting
    zonal_summary: List[Dict[str, Any]] = []
    if well_zonal_rows:
        wz_df = pd.DataFrame(well_zonal_rows)
        for z_name, grp in wz_df.groupby("zone", sort=False):
            res_grp = grp[grp["net_res"] > 0]
            pay_grp = grp[grp["net_pay"] > 0]

            # Net Reservoir weighted averages
            if not res_grp.empty:
                w_res = res_grp["net_res"].to_numpy(dtype=float)
                w_res_sum = max(float(np.sum(w_res)), 1e-6)
                vsh_res_mean = float(
                    np.sum(w_res * res_grp["vsh_res"].to_numpy(dtype=float)) / w_res_sum
                )
                phie_res_mean = float(
                    np.sum(w_res * res_grp["phie_res"].to_numpy(dtype=float))
                    / w_res_sum
                )
                k_res_vals = np.clip(
                    res_grp["perm_geom_res"].to_numpy(dtype=float), 1e-3, 1e6
                )
                perm_res_geom = float(
                    np.exp(np.sum(w_res * np.log(k_res_vals)) / w_res_sum)
                )
            else:
                vsh_res_mean = 0.0
                phie_res_mean = 0.0
                perm_res_geom = 0.0

            # Net Pay weighted averages (Thickness-weighted Φe & Vsh, Pore-Thickness-weighted Sw)
            if not pay_grp.empty:
                w_pay = pay_grp["net_pay"].to_numpy(dtype=float)
                w_pay_sum = max(float(np.sum(w_pay)), 1e-6)
                vsh_pay_mean = float(
                    np.sum(w_pay * pay_grp["vsh"].to_numpy(dtype=float)) / w_pay_sum
                )
                phie_pay_mean = float(
                    np.sum(w_pay * pay_grp["phie"].to_numpy(dtype=float)) / w_pay_sum
                )
                pore_w = np.maximum(w_pay * pay_grp["phie"].to_numpy(dtype=float), 1e-6)
                sw_pay_mean = float(
                    np.sum(pore_w * pay_grp["sw"].to_numpy(dtype=float))
                    / float(np.sum(pore_w))
                )
                k_pay_vals = np.clip(
                    pay_grp["perm_geom"].to_numpy(dtype=float), 1e-3, 1e6
                )
                perm_pay_geom = float(
                    np.exp(np.sum(w_pay * np.log(k_pay_vals)) / w_pay_sum)
                )
            else:
                vsh_pay_mean = 0.0
                phie_pay_mean = 0.0
                sw_pay_mean = 1.0
                perm_pay_geom = 0.0

            gross_mean = float(grp["gross"].mean())
            net_res_mean = float(grp["net_res"].mean())
            net_pay_mean = float(grp["net_pay"].mean())

            zonal_summary.append(
                {
                    "zone": str(z_name),
                    "well_count": int(grp["well_name"].nunique()),
                    "gross": round(gross_mean, 1),
                    "net_res": round(net_res_mean, 1),
                    "ntg_res": round(
                        min(1.0, max(0.0, net_res_mean / max(gross_mean, 1e-6))), 2
                    ),
                    "vsh_res": round(vsh_res_mean, 3),
                    "phie_res": round(phie_res_mean, 3),
                    "perm_geom_res": round(perm_res_geom, 1),
                    "net_pay": round(net_pay_mean, 1),
                    "ntg": round(
                        min(1.0, max(0.0, net_pay_mean / max(gross_mean, 1e-6))), 2
                    ),
                    "vsh": round(vsh_pay_mean, 3),
                    "phie": round(phie_pay_mean, 3),
                    "sw": round(sw_pay_mean, 3),
                    "perm_geom": round(perm_pay_geom, 1),
                    "hcpt": round(float(grp["hcpt"].mean()), 2),
                    "total_hcpt": round(float(grp["hcpt"].sum()), 2),
                }
            )

    # Build Markdown table for Well-by-Well Zonal Reservoir Summary (Decoupled Net Reservoir & Net Pay + MD & TVDss)
    is_single_well_ctx = len(wells_inventory) == 1
    phi_sym = "\\phi_{e" if sat_basis == "effective" else "\\phi_{t"
    sw_sym = "S_{we" if sat_basis == "effective" else "S_{wt"
    du_lbl = depth_unit
    if is_single_well_ctx:
        md_rows = [
            f"| Zone | Interval ({du_lbl} MD) | Interval ({du_lbl} TVDss) | Gross ({du_lbl}) | Net Res ({du_lbl}) | $NTG_{{res}}$ | $\\bar{{V}}_{{sh,res}}$ | $\\bar{{{phi_sym},res}}$ | $K_{{geom,res}}$ (mD) | Net Pay ({du_lbl}) | $NTG_{{pay}}$ | $\\bar{{{phi_sym},pay}}$ | $\\bar{{{sw_sym},pay}}$ | $HCPT$ ({du_lbl}) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in well_zonal_rows:
            has_r = r["net_res"] > 0
            has_p = r["net_pay"] > 0
            vsh_r_str = f"{r['vsh_res']:.3f}" if has_r else "—"
            phi_r_str = f"{r['phie_res']:.3f}" if has_r else "—"
            k_r_str = f"{r['perm_geom_res']:.1f}" if has_r else "—"
            phi_p_str = f"{r['phie']:.3f}" if has_p else "—"
            sw_p_str = f"{r['sw']:.3f}" if has_p else "—"
            tvdss_disp = (
                f"`{r['top_tvdss'] * depth_scale:.1f}–{r['bottom_tvdss'] * depth_scale:.1f}`"
                if r.get("top_tvdss") is not None and r.get("bottom_tvdss") is not None
                else r["tvdss_str"]
            )
            md_rows.append(
                f"| **{r['zone']}** | `{r['top'] * depth_scale:.1f}–{r['bottom'] * depth_scale:.1f}` | {tvdss_disp} | "
                f"{r['gross'] * depth_scale:.1f} | {r['net_res'] * depth_scale:.1f} | {r['ntg_res']:.2f} | {vsh_r_str} | {phi_r_str} | {k_r_str} | "
                f"{r['net_pay'] * depth_scale:.1f} | {r['ntg']:.2f} | {phi_p_str} | {sw_p_str} | **{r['hcpt'] * depth_scale:.2f}** |"
            )
    else:
        md_rows = [
            f"| Well | Zone | Interval ({du_lbl} MD) | Interval ({du_lbl} TVDss) | Gross ({du_lbl}) | Net Res ({du_lbl}) | $NTG_{{res}}$ | $\\bar{{V}}_{{sh,res}}$ | $\\bar{{{phi_sym},res}}$ | $K_{{geom,res}}$ (mD) | Net Pay ({du_lbl}) | $NTG_{{pay}}$ | $\\bar{{{phi_sym},pay}}$ | $\\bar{{{sw_sym},pay}}$ | $HCPT$ ({du_lbl}) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in well_zonal_rows:
            has_r = r["net_res"] > 0
            has_p = r["net_pay"] > 0
            vsh_r_str = f"{r['vsh_res']:.3f}" if has_r else "—"
            phi_r_str = f"{r['phie_res']:.3f}" if has_r else "—"
            k_r_str = f"{r['perm_geom_res']:.1f}" if has_r else "—"
            phi_p_str = f"{r['phie']:.3f}" if has_p else "—"
            sw_p_str = f"{r['sw']:.3f}" if has_p else "—"
            tvdss_disp = (
                f"`{r['top_tvdss'] * depth_scale:.1f}–{r['bottom_tvdss'] * depth_scale:.1f}`"
                if r.get("top_tvdss") is not None and r.get("bottom_tvdss") is not None
                else r["tvdss_str"]
            )
            md_rows.append(
                f"| **{r['well_name']}** | {r['zone']} | `{r['top'] * depth_scale:.1f}–{r['bottom'] * depth_scale:.1f}` | {tvdss_disp} | "
                f"{r['gross'] * depth_scale:.1f} | {r['net_res'] * depth_scale:.1f} | {r['ntg_res']:.2f} | {vsh_r_str} | {phi_r_str} | {k_r_str} | "
                f"{r['net_pay'] * depth_scale:.1f} | {r['ntg']:.2f} | {phi_p_str} | {sw_p_str} | **{r['hcpt'] * depth_scale:.2f}** |"
            )
    ressum_markdown_table = "\n".join(md_rows)

    # Spec 1.3: Core-to-Log Depth Alignment, Stratigraphic Masking & Grain Density QC
    # Primary porosity parity: CPORE vs log PHIE (fallback PHIT only if PHIE has <3 overlaps),
    # matching single-well workspace_porosity and multi-well rock-typing defaults.
    # Primary permeability parity: CPERM vs PERM_TRANS/PERM_TRANSFORM when available (strictly
    # distinguished from single-well log PERM to prevent silent log-perm fallback).
    total_core_plugs_loaded = sum(w["core_sample_count"] for w in wells_inventory)
    valid_cal_core_count = 0
    core_poro_curve = req_core_poro_curve
    core_r2 = 0.0
    core_ccc = 0.0
    core_pearson_r = 0.0
    core_rmse = 0.0
    core_mae = 0.0
    core_bias = 0.0
    core_within_2pu_pct = 0.0
    core_poro_phie_stats: Dict[str, Any] = _compute_porosity_parity(
        pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=bool)
    )
    core_poro_phit_stats: Dict[str, Any] = _compute_porosity_parity(
        pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=bool)
    )
    valid_cal_perm_count = 0
    core_perm_curve = "PERM_TRANS"
    core_perm_is_transform = False
    core_perm_r2 = 0.0
    core_perm_ccc = 0.0
    core_perm_pearson_r = 0.0
    core_perm_log_rmse = 0.0
    core_perm_bias_dec = 0.0
    core_perm_factor_err = 1.0
    core_perm_within_half_dec_pct = 0.0
    core_perm_trans_stats: Dict[str, Any] = _compute_perm_parity(
        pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=bool)
    )
    core_perm_log_stats: Dict[str, Any] = _compute_perm_parity(
        pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=bool)
    )
    rhoma_mean = 2.65
    rhoma_std = 0.0
    rhoma_count = 0
    if not full_df.empty:
        tz_mask_core_all = (
            full_df["ZONES"]
            .astype(str)
            .str.strip()
            .str.upper()
            .isin(target_zones_upper)
            if "ZONES" in full_df.columns and target_zones_upper
            else pd.Series(True, index=full_df.index)
        )
        coal_excl = (
            (_col_series(full_df, "COAL_FLAG", 0.0) < 0.5)
            if "COAL_FLAG" in full_df.columns
            else pd.Series(True, index=full_df.index)
        )
        bh_excl = (
            (_col_series(full_df, "BADHOLE", 0.0) < 0.5)
            if "BADHOLE" in full_df.columns
            else pd.Series(True, index=full_df.index)
        )
        clean_core_mask = coal_excl & bh_excl

    if not full_df.empty and "CPERM" in full_df.columns:
        ck_s = _col_series(full_df, "CPERM", np.nan)
        pt_s, pt_col_name = _resolve_perm_trans_series(full_df)
        pl_s = (
            _col_series(full_df, "PERM", np.nan) if "PERM" in full_df.columns else None
        )

        def _best_perm_stats(pred_series: Optional[pd.Series]) -> Dict[str, Any]:
            if pred_series is None:
                return _compute_perm_parity(
                    pd.Series(dtype=float),
                    pd.Series(dtype=float),
                    pd.Series(dtype=bool),
                )
            s_tz_clean = _compute_perm_parity(
                ck_s, pred_series, tz_mask_core_all & clean_core_mask
            )
            if s_tz_clean["count"] >= 3:
                return s_tz_clean
            s_tz = _compute_perm_parity(ck_s, pred_series, tz_mask_core_all)
            if s_tz["count"] >= 3:
                return s_tz
            return _compute_perm_parity(
                ck_s, pred_series, pd.Series(True, index=full_df.index)
            )

        core_perm_trans_stats = _best_perm_stats(pt_s)
        core_perm_log_stats = _best_perm_stats(pl_s)

        if core_perm_trans_stats["count"] >= 3:
            active_k_stats = core_perm_trans_stats
            core_perm_curve = pt_col_name or "PERM_TRANS"
            core_perm_is_transform = True
        elif core_perm_log_stats["count"] >= 3:
            active_k_stats = core_perm_log_stats
            core_perm_curve = "PERM"
            core_perm_is_transform = False
        else:
            active_k_stats = core_perm_trans_stats
            core_perm_curve = pt_col_name or (
                "PERM" if pl_s is not None else "PERM_TRANS"
            )
            core_perm_is_transform = pt_col_name is not None

        if active_k_stats["count"] >= 3:
            valid_cal_perm_count = int(active_k_stats["count"])
            core_perm_r2 = float(active_k_stats["r2"])
            core_perm_ccc = float(active_k_stats.get("ccc", 0.0))
            core_perm_pearson_r = float(active_k_stats.get("pearson_r", 0.0))
            core_perm_log_rmse = float(active_k_stats["log_rmse"])
            core_perm_bias_dec = float(active_k_stats["bias_dec"])
            core_perm_factor_err = float(active_k_stats["factor_err"])
            core_perm_within_half_dec_pct = float(active_k_stats["within_half_dec_pct"])

    if not full_df.empty and "CPORE" in full_df.columns:
        cp_s = _col_series(full_df, "CPORE", np.nan)
        cp_s = pd.Series(np.where(cp_s > 1.0, cp_s / 100.0, cp_s), index=full_df.index)
        phie_s = (
            _col_series(full_df, "PHIE", np.nan)
            if "PHIE" in full_df.columns
            else pd.Series(np.nan, index=full_df.index, dtype=float)
        )
        phit_s = (
            _col_series(full_df, "PHIT", np.nan)
            if "PHIT" in full_df.columns
            else pd.Series(np.nan, index=full_df.index, dtype=float)
        )

        def _best_poro_stats(log_series: pd.Series) -> Dict[str, Any]:
            if not log_series.notna().any():
                return _compute_porosity_parity(
                    pd.Series(dtype=float),
                    pd.Series(dtype=float),
                    pd.Series(dtype=bool),
                )
            s_tz_clean = _compute_porosity_parity(
                cp_s, log_series, tz_mask_core_all & clean_core_mask
            )
            if s_tz_clean["count"] >= 3:
                return s_tz_clean
            s_tz = _compute_porosity_parity(cp_s, log_series, tz_mask_core_all)
            if s_tz["count"] >= 3:
                return s_tz
            return _compute_porosity_parity(
                cp_s, log_series, pd.Series(True, index=full_df.index)
            )

        core_poro_phie_stats = _best_poro_stats(phie_s)
        core_poro_phit_stats = _best_poro_stats(phit_s)

        if req_core_poro_curve == "PHIT":
            if core_poro_phit_stats["count"] >= 3:
                active_p_stats, core_poro_curve = core_poro_phit_stats, "PHIT"
            elif core_poro_phie_stats["count"] >= 3:
                active_p_stats, core_poro_curve = core_poro_phie_stats, "PHIE"
            else:
                active_p_stats, core_poro_curve = core_poro_phit_stats, "PHIT"
        else:
            if core_poro_phie_stats["count"] >= 3:
                active_p_stats, core_poro_curve = core_poro_phie_stats, "PHIE"
            elif core_poro_phit_stats["count"] >= 3:
                active_p_stats, core_poro_curve = core_poro_phit_stats, "PHIT"
            else:
                active_p_stats, core_poro_curve = core_poro_phie_stats, "PHIE"

        if active_p_stats["count"] >= 3:
            valid_cal_core_count = int(active_p_stats["count"])
            core_rmse = float(active_p_stats["rmse"])
            core_mae = float(active_p_stats["mae"])
            core_bias = float(active_p_stats["bias"])
            core_r2 = float(active_p_stats["r2"])
            core_ccc = float(active_p_stats.get("ccc", 0.0))
            core_pearson_r = float(active_p_stats.get("pearson_r", 0.0))
            core_within_2pu_pct = float(active_p_stats["within_2pu_pct"])
            if core_r2 < 0.40 or core_rmse > 0.040:
                anomaly_flags.append(
                    {
                        "category": "Core-to-Log Porosity Calibration (CHK-03)",
                        "target": f"Active Target-Zone RCA Dataset (CPORE vs {core_poro_curve})",
                        "message": f"Core-to-Log porosity correlation (CPORE vs {core_poro_curve}) is low (R² = {core_r2:.2f}, RMSE = {core_rmse:.3f} v/v across {valid_cal_core_count} overlapping plugs out of {total_core_plugs_loaded} total loaded plugs).",
                        "mitigation": "Apply core-to-log gamma/porosity depth shifts and account for heavy-mineral / calcite-cement grain density variations.",
                    }
                )
        elif total_core_plugs_loaded > 0:
            anomaly_flags.append(
                {
                    "category": "Non-Overlapping Core & Log Evaluation Intervals (CHK-03)",
                    "target": "Field RCA Dataset",
                    "message": f"{total_core_plugs_loaded} core plugs are loaded in the database, but 0 plugs overlap depth-evaluated {core_poro_curve} logs in target zones.",
                    "mitigation": "Extend wireline porosity evaluation across cored intervals or restrict core calibration reporting to overlapping target zones.",
                }
            )

        # Grain density (RHOMA / CGD / Apparent Matrix Density)
        for gcol in ("RHOMA", "CGD", "GRAIN_DENSITY", "RHO_MA"):
            if gcol in full_df.columns:
                gs = pd.to_numeric(full_df[gcol], errors="coerce")
                gs_valid = gs[(gs >= 2.45) & (gs <= 2.95)].dropna()
                if len(gs_valid) >= 3:
                    rhoma_mean = round(float(gs_valid.mean()), 3)
                    rhoma_std = round(float(gs_valid.std()), 3)
                    rhoma_count = int(len(gs_valid))
                    break

    # Spec 2.2: Well-by-Well Core Parity Breakdown (CPORE vs PHIE primary + PHIT secondary;
    # CPERM vs PERM_TRANS primary when present, strictly distinguishing PERM_TRANS vs log PERM)
    def _eval_well_poro_stats(
        cp_series: pd.Series,
        log_series: pd.Series,
        tz_mask: pd.Series,
        clean_mask: pd.Series,
        all_mask: pd.Series,
    ) -> Dict[str, Any]:
        st = _compute_porosity_parity(cp_series, log_series, tz_mask & clean_mask)
        if st["count"] >= 3:
            return st
        st = _compute_porosity_parity(cp_series, log_series, tz_mask)
        if st["count"] >= 3:
            return st
        return _compute_porosity_parity(cp_series, log_series, all_mask)

    def _eval_well_perm_stats(
        ck_series: pd.Series,
        pred_series: Optional[pd.Series],
        tz_mask: pd.Series,
        clean_mask: pd.Series,
        all_mask: pd.Series,
    ) -> Dict[str, Any]:
        if pred_series is None:
            return _compute_perm_parity(
                pd.Series(dtype=float),
                pd.Series(dtype=float),
                pd.Series(dtype=bool),
            )
        st = _compute_perm_parity(ck_series, pred_series, tz_mask & clean_mask)
        if st["count"] >= 3:
            return st
        st = _compute_perm_parity(ck_series, pred_series, tz_mask)
        if st["count"] >= 3:
            return st
        return _compute_perm_parity(ck_series, pred_series, all_mask)

    well_core_parity: List[Dict[str, Any]] = []
    unique_wells_for_parity = [w["name"] for w in wells_inventory]
    for wn in unique_wells_for_parity:
        w_df_sub = (
            full_df[
                full_df["WELL_NAME"].astype(str).str.strip().str.upper()
                == wn.strip().upper()
            ]
            if ("WELL_NAME" in full_df.columns and not full_df.empty)
            else full_df
        )
        if w_df_sub.empty:
            continue

        cp_w = _col_series(w_df_sub, "CPORE", np.nan)
        cp_w = pd.Series(np.where(cp_w > 1.0, cp_w / 100.0, cp_w), index=w_df_sub.index)
        phit_w = _col_series(w_df_sub, "PHIT", np.nan)
        phie_w = _col_series(w_df_sub, "PHIE", np.nan)

        tz_sub = (
            w_df_sub["ZONES"]
            .astype(str)
            .str.strip()
            .str.upper()
            .isin(target_zones_upper)
            if "ZONES" in w_df_sub.columns and target_zones_upper
            else pd.Series(True, index=w_df_sub.index)
        )
        coal_w = (
            (_col_series(w_df_sub, "COAL_FLAG", 0.0) < 0.5)
            if "COAL_FLAG" in w_df_sub.columns
            else pd.Series(True, index=w_df_sub.index)
        )
        bh_w = (
            (_col_series(w_df_sub, "BADHOLE", 0.0) < 0.5)
            if "BADHOLE" in w_df_sub.columns
            else pd.Series(True, index=w_df_sub.index)
        )
        clean_w_mask = coal_w & bh_w
        all_w_mask = pd.Series(True, index=w_df_sub.index)

        w_phie_st = _eval_well_poro_stats(
            cp_w, phie_w, tz_sub, clean_w_mask, all_w_mask
        )
        w_phit_st = _eval_well_poro_stats(
            cp_w, phit_w, tz_sub, clean_w_mask, all_w_mask
        )
        if core_poro_curve == "PHIT" and w_phit_st["count"] >= 3:
            w_primary_p, w_poro_col = w_phit_st, "PHIT"
        elif w_phie_st["count"] >= 3:
            w_primary_p, w_poro_col = w_phie_st, "PHIE"
        elif w_phit_st["count"] >= 3:
            w_primary_p, w_poro_col = w_phit_st, "PHIT"
        else:
            w_primary_p, w_poro_col = w_phie_st, core_poro_curve

        valid_p_mask = cp_w.notna() & (cp_w > 0.005) & (cp_w < 0.48) & tz_sub
        if valid_p_mask.sum() < 3:
            valid_p_mask = cp_w.notna() & (cp_w > 0.005) & (cp_w < 0.48)
        n_plugs_w = int(w_primary_p["count"] or valid_p_mask.sum())
        shift_s = _col_series(w_df_sub, "SHIFT_M", 0.0)
        mean_shift_m = (
            float(shift_s[valid_p_mask].mean())
            if (int(valid_p_mask.sum()) > 0 and shift_s.notna().any())
            else 0.0
        )

        r2_phie_w = float(w_phie_st["r2"])
        r2_phit_w = float(w_phit_st["r2"])
        r2_primary_w = float(w_primary_p["r2"])
        rmse_phi_w = float(w_primary_p["rmse"])
        bias_phi_w = float(w_primary_p["bias"])
        within_2pu_w = float(w_primary_p["within_2pu_pct"])

        ck_w = _col_series(w_df_sub, "CPERM", np.nan)
        pt_w, pt_w_col = _resolve_perm_trans_series(w_df_sub)
        pl_w = (
            _col_series(w_df_sub, "PERM", np.nan)
            if "PERM" in w_df_sub.columns
            else None
        )

        w_pt_st = _eval_well_perm_stats(ck_w, pt_w, tz_sub, clean_w_mask, all_w_mask)
        w_pl_st = _eval_well_perm_stats(ck_w, pl_w, tz_sub, clean_w_mask, all_w_mask)
        if w_pt_st["count"] >= 3:
            w_k_primary, w_perm_col = w_pt_st, (pt_w_col or "PERM_TRANS")
        elif w_pl_st["count"] >= 3:
            w_k_primary, w_perm_col = w_pl_st, "PERM"
        else:
            w_k_primary, w_perm_col = w_pt_st, (pt_w_col or "PERM")

        n_perm_w = int(w_k_primary["count"])
        r2_perm_w = float(w_k_primary["r2"])
        rmse_log_k_w = float(w_k_primary["log_rmse"])
        bias_log_k_w = float(w_k_primary["bias_dec"])
        factor_err_k_w = float(w_k_primary["factor_err"])
        within_half_k_w = float(w_k_primary["within_half_dec_pct"])

        if n_plugs_w == 0 and n_perm_w == 0:
            status_w = "NO PLUGS"
            rec_w = "No overlapping core plugs in evaluated intervals."
        elif r2_primary_w >= 0.60 or (abs(bias_phi_w) <= 0.02 and rmse_phi_w <= 0.03):
            status_w = "ALIGNED"
            rec_w = f"Core-to-log porosity ({w_poro_col}) calibration is consistent."
        elif r2_primary_w >= 0.40:
            status_w = "REVIEW"
            rec_w = (
                "Moderate correlation; verify depth matching and mineral grain density."
            )
        else:
            status_w = "MISALIGNED"
            rec_w = "Low correlation / high residual; depth shifting or facies-specific grain density required."

        if n_perm_w < 3:
            perm_status_w = "NO PLUGS"
            perm_rec_w = "Insufficient overlapping core permeability plugs (< 3)."
        elif r2_perm_w >= 0.50 and factor_err_k_w <= 5.0:
            perm_status_w = "ALIGNED"
            perm_rec_w = f"{w_perm_col} reproduces core permeability within tolerance."
        elif r2_perm_w >= 0.30:
            perm_status_w = "REVIEW"
            perm_rec_w = f"Moderate {w_perm_col} parity; inspect rock typing and pore-throat heterogeneity."
        else:
            perm_status_w = "MISALIGNED"
            perm_rec_w = f"Low {w_perm_col} vs CPERM parity; recalibrate rock-type permeability transform."

        well_core_parity.append(
            {
                "well_name": wn,
                "n_plugs": n_plugs_w,
                "poro_curve": w_poro_col,
                "mean_shift_m": round(mean_shift_m, 2),
                "r2_phie": r2_phie_w,
                "r2_phit": r2_phit_w,
                "ccc_poro": float(w_primary_p.get("ccc", 0.0)),
                "rmse_phi": rmse_phi_w,
                "bias_phi": bias_phi_w,
                "within_2pu_pct": within_2pu_w,
                "status": status_w,
                "recommendation": rec_w,
                "n_perm_plugs": n_perm_w,
                "perm_curve": w_perm_col,
                "r2_perm": r2_perm_w,
                "ccc_perm": float(w_k_primary.get("ccc", 0.0)),
                "rmse_log_perm": rmse_log_k_w,
                "bias_log_perm": bias_log_k_w,
                "factor_err_perm": factor_err_k_w,
                "within_half_dec_pct": within_half_k_w,
                "perm_status": perm_status_w,
                "perm_recommendation": perm_rec_w,
            }
        )

    # Well x Zone Core-to-Log Parity & Root-Cause Breakdown (SSOT quick_pp.core_parity)
    well_zone_core_parity: List[Dict[str, Any]] = []
    try:
        from quick_pp.core_parity import evaluate_well_zone_core_parity

        if (
            not full_df.empty
            and "WELL_NAME" in full_df.columns
            and "CPORE" in full_df.columns
        ):
            wz_dfs = []
            for wn in unique_wells_for_parity:
                sub_w = full_df[
                    full_df["WELL_NAME"].astype(str).str.strip().str.upper()
                    == wn.strip().upper()
                ].copy()
                if sub_w.empty:
                    continue
                if "ZONES" in sub_w.columns and target_zones_upper:
                    tz_w = (
                        sub_w["ZONES"]
                        .astype(str)
                        .str.strip()
                        .str.upper()
                        .isin(target_zones_upper)
                    )
                    if tz_w.any():
                        sub_w = sub_w[tz_w]
                if not sub_w.empty:
                    sub_w["WELL_NAME"] = wn
                    wz_dfs.append(sub_w)
            if wz_dfs:
                wz_res = evaluate_well_zone_core_parity(
                    wz_dfs,
                    poro_curve=core_poro_curve,
                    exclude_badhole=True,
                    exclude_coal=True,
                    run_lag_scan=True,
                    max_shift_m=5.0,
                    lag_step_m=0.15,
                )
                for cell in wz_res.get("cells", []):
                    p_st = cell.get("poro") or {}
                    diag = cell.get("diagnosis") or {}
                    lag = cell.get("lag") or {}
                    hints = diag.get("sub_hints") or []
                    well_zone_core_parity.append(
                        {
                            "well_name": cell.get("well_name"),
                            "zone": cell.get("zone"),
                            "poro_curve": p_st.get("curve", core_poro_curve),
                            "n_plugs": int(p_st.get("count") or 0),
                            "excluded": int(p_st.get("excluded_count") or 0),
                            "rmse": p_st.get("rmse"),
                            "unbiased_rmse": p_st.get("unbiased_rmse"),
                            "bias": p_st.get("bias"),
                            "ccc": p_st.get("ccc"),
                            "within_2pu_pct": p_st.get("within_2pu_pct"),
                            "best_lag_m": lag.get("best_lag_m")
                            if lag.get("evaluated")
                            else None,
                            "lag_confidence": lag.get("confidence")
                            if lag.get("evaluated")
                            else None,
                            "status": diag.get("status", "NO_DATA"),
                            "diagnosis": diag.get("diagnosis_label", ""),
                            "primary_diagnosis": diag.get("primary_diagnosis", ""),
                            "top_hint": hints[0] if hints else "",
                        }
                    )
    except Exception:
        logger.debug(
            "Non-fatal error computing zonal core parity for report", exc_info=True
        )

    # Spec 2.2: Dynamic Rock Typing & Permeability Regression via `scipy.stats.linregress`
    # Supports FZI, Winland R35, Lucia RFN, and Vshale DRT methods + PHIE primary porosity
    # + global & multivariate permeability transform fits.
    saved_rt_entry = _load_saved_project_module_entry(
        pid, "rock-typing", resolved_target_zones
    )
    saved_rt_params = (
        saved_rt_entry.get("params") if isinstance(saved_rt_entry, dict) else None
    ) or {}
    raw_rt_method = (
        str(
            requested_model.get("drt_method")
            or saved_rt_params.get("drtMethod")
            or "fzi"
        )
        .strip()
        .lower()
    )
    if raw_rt_method in ("vsh", "vclay", "vcl", "vsh_gr", "vsh_dn", "vshale"):
        saved_rt_method = "vshale"
    elif raw_rt_method in ("winland", "r35"):
        saved_rt_method = "winland"
    elif raw_rt_method in ("lucia", "rfn"):
        saved_rt_method = "lucia"
    else:
        saved_rt_method = "fzi"

    saved_rt_poro_raw = (
        str(saved_rt_params.get("drtLogPoroCurve") or "").strip().upper()
    )
    if saved_rt_poro_raw in ("PHIE", "PHIT") and saved_rt_poro_raw != sat_phi_name:
        anomaly_flags.append(
            {
                "severity": "WARNING",
                "category": "Basis Contract",
                "target": "Discrete Rock Typing (DRT)",
                "message": (
                    f"Saved DRT fit used {saved_rt_poro_raw}, which differs from the active project "
                    f"SSOT basis ({basis_contract.display_label}). Re-run DRT under {sat_phi_name} to align."
                ),
            }
        )
    drt_log_poro_curve = (
        str(requested_model.get("drt_log_poro_curve") or sat_phi_name).strip().upper()
    )
    if drt_log_poro_curve not in ("PHIE", "PHIT"):
        drt_log_poro_curve = sat_phi_name
    drt_vsh_curve = str(
        requested_model.get("drt_vsh_curve")
        or saved_rt_params.get("drtVshCurve")
        or "auto"
    ).strip()
    drt_propagate_vsh_logs = bool(saved_rt_params.get("drtPropagateVshToLogs", False))

    _RT_METHOD_META = {
        "fzi": {
            "label": "Hydraulic Flow Unit (FZI)",
            "indicator": "FZI",
            "unit": "µm",
            "saved_key": "fziCutoffs",
            "req_keys": ("fzi_cutoffs", "fziCutoffs"),
            "default": [0.5, 1.5, 3.0],
            "higher_is_better": True,
        },
        "winland": {
            "label": "Winland R35 Pore-Throat",
            "indicator": "R35",
            "unit": "µm",
            "saved_key": "winlandCutoffs",
            "req_keys": ("winland_cutoffs", "winlandCutoffs"),
            "default": [0.5, 2.0, 10.0],
            "higher_is_better": True,
        },
        "lucia": {
            "label": "Lucia Rock Fabric Number (RFN)",
            "indicator": "RFN",
            "unit": "",
            "saved_key": "luciaCutoffs",
            "req_keys": ("lucia_cutoffs", "luciaCutoffs"),
            "default": [1.5, 2.5],
            "higher_is_better": False,
        },
        "vshale": {
            "label": "Shale Volume (Vshale DRT)",
            "indicator": "Vsh",
            "unit": "v/v",
            "saved_key": "vshaleCutoffs",
            "req_keys": ("vshale_cutoffs", "vshaleCutoffs"),
            "default": [0.15, 0.30, 0.45],
            "higher_is_better": False,
        },
    }
    rt_meta = _RT_METHOD_META[saved_rt_method]
    saved_method_cutoffs = saved_rt_params.get(rt_meta["saved_key"])
    req_method_cutoffs = None
    if isinstance(model_params, dict):
        for rk in rt_meta["req_keys"]:
            if model_params.get(rk):
                req_method_cutoffs = model_params.get(rk)
                break

    cfg_rt_cutoffs = None
    cutoff_source = ""
    # Priority: explicit saved workbench cutoffs take precedence over generic/default request overrides;
    # explicit request cutoffs are honored when no saved workbench entry exists or when specifically matching method.
    cutoff_candidates: List[Tuple[str, Any]] = []
    if saved_rt_entry and saved_method_cutoffs:
        cutoff_candidates.append(
            (
                f"saved workbench rock typing ({saved_rt_entry.get('label', 'project')})",
                saved_method_cutoffs,
            )
        )
    if req_method_cutoffs:
        cutoff_candidates.append(("request override", req_method_cutoffs))
    if not saved_rt_entry and saved_method_cutoffs:
        cutoff_candidates.append(("saved rock typing params", saved_method_cutoffs))
    if saved_rt_method == "fzi":
        cutoff_candidates.append(
            (
                "well configuration",
                merged_configs.get("fzi_cutoffs") or merged_configs.get("fziCutoffs"),
            )
        )

    for src_label, cand in cutoff_candidates:
        if cand and isinstance(cand, (list, tuple)):
            try:
                vals = sorted(float(c) for c in cand if float(c) > 0)
            except (TypeError, ValueError):
                vals = []
            if vals:
                cfg_rt_cutoffs, cutoff_source = vals, src_label
                break
    if cfg_rt_cutoffs:
        resolved_fzi_cutoffs = cfg_rt_cutoffs
    else:
        resolved_fzi_cutoffs = list(rt_meta["default"])
        cutoff_source = f"generic default ({rt_meta['indicator']}; no saved rock typing found; not calibrated to this project)"
        anomaly_flags.append(
            {
                "category": "Rock Typing Cutoffs Not Calibrated",
                "target": "Field Rock Typing (Section 5)",
                "message": f"No saved rock-typing cutoffs were found; generic {rt_meta['indicator']} cutoffs {resolved_fzi_cutoffs} were applied.",
                "mitigation": "Run and save Rock Typing in the multi-well workbench for the target zones, then regenerate the report.",
            }
        )

    # Class labels are neutral and positional; ordering respects indicator polarity
    # (for Vshale/Lucia lower indicator = higher reservoir quality DRT 1).
    rt_Specs = []
    n_cuts = len(resolved_fzi_cutoffs)
    ind_sym = rt_meta["indicator"]
    higher_better = bool(rt_meta["higher_is_better"])
    for i in range(n_cuts + 1):
        idx = i + 1
        if i == 0:
            c_high = resolved_fzi_cutoffs[0]
            quality = (
                "Lowest flow quality" if higher_better else "Cleanest / best quality"
            )
            code = (
                f"DRT 1 ({ind_sym} < {c_high:.2f})"
                if higher_better
                else f"DRT 1 ({ind_sym} ≤ {c_high:.2f})"
            )
            rng_str = f"< {c_high:.2f}" if higher_better else f"≤ {c_high:.2f}"
        elif i == n_cuts:
            c_low = resolved_fzi_cutoffs[-1]
            quality = (
                "Highest flow quality" if higher_better else "Shaliest / lowest quality"
            )
            code = (
                f"DRT {idx} ({ind_sym} ≥ {c_low:.2f})"
                if higher_better
                else f"DRT {idx} ({ind_sym} > {c_low:.2f})"
            )
            rng_str = f"≥ {c_low:.2f}" if higher_better else f"> {c_low:.2f}"
        else:
            c_low = resolved_fzi_cutoffs[i - 1]
            c_high = resolved_fzi_cutoffs[i]
            quality = "Intermediate flow quality"
            code = f"DRT {idx} ({c_low:.2f}–{c_high:.2f})"
            rng_str = f"{c_low:.2f} – {c_high:.2f}"
        rt_Specs.append((idx, f"RT{idx} — {quality}", code, rng_str))

    rock_types: List[Dict[str, Any]] = []
    saved_flag_rows: List[Dict[str, Any]] = []
    perm_transform_summary: Dict[str, Any] = {
        "fit_scope": "per_rt",
        "equation_type": "power_law",
        "equation_label": "Power-Law Permeability Transform ($K = a\\,\\phi^{b}$)",
        "extra_predictors": [],
        "log_poro_curve": drt_log_poro_curve,
        "constrain_physical": True,
        "vsh_curve": drt_vsh_curve,
        "has_saved_fit": False,
    }
    phi_k_separation: Optional[Dict[str, Any]] = None
    rt34_share_pct: Optional[float] = None
    rt34_kh_pct: Optional[float] = None
    dominant_codes: List[str] = []
    dominant_share_pct: Optional[float] = None
    dominant_kh_pct: Optional[float] = None
    rt_basis_source = "Core Plugs (CPORE & CPERM)"

    if not full_df.empty:
        tz_sub_rt = (
            full_df[
                full_df["ZONES"]
                .astype(str)
                .str.strip()
                .str.upper()
                .isin(target_zones_upper)
            ]
            if "ZONES" in full_df.columns
            else full_df
        )
        if tz_sub_rt.empty:
            tz_sub_rt = full_df

        saved_perm_entry = _load_saved_project_module_entry(
            pid, "perm-transform", resolved_target_zones
        )
        saved_perm_p = (
            saved_perm_entry.get("params")
            if isinstance(saved_perm_entry, dict)
            else None
        ) or {}
        saved_pt_poro_raw = (
            str(saved_perm_p.get("permTransformLogPoroCurve") or "").strip().upper()
        )
        if saved_pt_poro_raw in ("PHIE", "PHIT") and saved_pt_poro_raw != sat_phi_name:
            anomaly_flags.append(
                {
                    "severity": "WARNING",
                    "category": "Basis Contract",
                    "target": "Permeability Transform",
                    "message": (
                        f"Saved permeability transform used {saved_pt_poro_raw}, which differs from the active "
                        f"project SSOT basis ({basis_contract.display_label}). Re-run Perm Transform under {sat_phi_name}."
                    ),
                }
            )
        pt_log_poro_curve = (
            str(
                requested_model.get("pt_log_poro_curve")
                or drt_log_poro_curve
                or sat_phi_name
            )
            .strip()
            .upper()
        )
        if pt_log_poro_curve not in ("PHIE", "PHIT"):
            pt_log_poro_curve = sat_phi_name
        saved_eq_type = (
            str(saved_perm_p.get("permTransformEquationType") or "power_law")
            .strip()
            .lower()
        )
        saved_fit_scope = (
            str(saved_perm_p.get("permTransformFitScope") or "per_rt").strip().lower()
        )
        saved_extra_preds = [
            str(p).strip().upper()
            for p in (saved_perm_p.get("permTransformExtraPredictors") or [])
            if str(p).strip().upper() in ("VSHALE", "SWIRR", "DT")
        ]
        saved_constrain = bool(saved_perm_p.get("permTransformConstrainPhysical", True))
        is_cloud_transform = saved_eq_type in ("cloud_transform", "cloud") or (
            "PERM_CLOUD_P50" in tz_sub_rt.columns
            and pd.to_numeric(tz_sub_rt["PERM_CLOUD_P50"], errors="coerce")
            .notna()
            .any()
        )
        if is_cloud_transform:
            saved_eq_type = "cloud_transform"
            eq_lbl_base = "Geostatistical Cloud Transform ($p$-Field Conditional Distribution Simulation)"
        elif saved_eq_type in ("semilog_exp", "semilog", "exponential"):
            eq_lbl_base = "Semi-Log Exponential Permeability Transform ($K = a \\cdot 10^{b\\,\\phi}$)"
        else:
            eq_lbl_base = "Power-Law Permeability Transform ($K = a\\,\\phi^{b}$)"
        if saved_extra_preds and not is_cloud_transform:
            eq_lbl_base += f" + Multivariate ({', '.join(saved_extra_preds)})"
        if saved_fit_scope == "global":
            eq_lbl_base += " [Global Fit]"

        cloud_cfg: Dict[str, Any] = {}
        if is_cloud_transform:
            cloud_cfg = {
                "estimator": str(
                    saved_perm_p.get("permTransformCloudEstimator") or "kernel"
                ),
                "n_bins": int(
                    _safe_float(saved_perm_p.get("permTransformCloudNBins"), 10)
                ),
                "bandwidth": saved_perm_p.get("permTransformCloudBandwidth"),
                "variogram_model": str(
                    saved_perm_p.get("permTransformCloudVariogramModel")
                    or "exponential"
                ),
                "auto_variogram": bool(
                    saved_perm_p.get("permTransformCloudAutoVariogram", True)
                ),
                "vertical_range_m": _safe_float(
                    saved_perm_p.get("permTransformCloudVerticalRange"), 5.0
                ),
                "nugget": _safe_float(
                    saved_perm_p.get("permTransformCloudNugget"), 0.1
                ),
                "n_realizations": int(
                    _safe_float(saved_perm_p.get("permTransformCloudNRealizations"), 25)
                ),
                "condition_to_core": bool(
                    saved_perm_p.get("permTransformCloudConditionToCore", True)
                ),
                "variance_scale": _safe_float(
                    saved_perm_p.get("permTransformCloudVarianceScale"), 1.0
                ),
                "co_variable": saved_perm_p.get("permTransformCloudCoVariable"),
                "qc_metrics": None,
            }
            # Compute Cloud Transform heterogeneity & P10-P90 calibration metrics if curves exist
            try:
                from quick_pp.geostatistics import compute_cloud_qc_metrics

                cp_qc = _col_series(tz_sub_rt, "CPORE", np.nan)
                cp_qc = pd.Series(
                    np.where(cp_qc > 1.0, cp_qc / 100.0, cp_qc), index=tz_sub_rt.index
                )
                ck_qc = _col_series(tz_sub_rt, "CPERM", np.nan)
                phi_sim_qc = _col_series(tz_sub_rt, pt_log_poro_curve, np.nan)
                sim_qc = _col_series(tz_sub_rt, "PERM_TRANS", np.nan)
                p10_qc = _col_series(tz_sub_rt, "PERM_CLOUD_P10", np.nan)
                p50_qc = _col_series(tz_sub_rt, "PERM_CLOUD_P50", np.nan)
                p90_qc = _col_series(tz_sub_rt, "PERM_CLOUD_P90", np.nan)
                c_ok = cp_qc.notna() & ck_qc.notna() & (cp_qc > 0.01) & (ck_qc > 0)
                s_ok = sim_qc.notna() & (sim_qc > 0)
                if int(c_ok.sum()) >= 5 and int(s_ok.sum()) >= 5:
                    ov_m = c_ok & p10_qc.notna() & p90_qc.notna()
                    p10_at = (
                        p10_qc[c_ok].to_numpy(dtype=float) if ov_m.sum() >= 3 else None
                    )
                    p50_at = (
                        p50_qc[c_ok].to_numpy(dtype=float)
                        if (c_ok & p50_qc.notna()).sum() >= 3
                        else None
                    )
                    p90_at = (
                        p90_qc[c_ok].to_numpy(dtype=float) if ov_m.sum() >= 3 else None
                    )
                    qc_m = compute_cloud_qc_metrics(
                        phi_core=cp_qc[c_ok].to_numpy(dtype=float),
                        k_core=ck_qc[c_ok].to_numpy(dtype=float),
                        k_sim=sim_qc[s_ok].to_numpy(dtype=float),
                        phi_sim=phi_sim_qc[s_ok].to_numpy(dtype=float)
                        if phi_sim_qc[s_ok].notna().any()
                        else None,
                        k_p10_at_core=p10_at,
                        k_p50_at_core=p50_at,
                        k_p90_at_core=p90_at,
                    )
                    if isinstance(qc_m, dict):
                        qc_m["n_core"] = int(c_ok.sum())
                        qc_m["n_sim"] = int(s_ok.sum())
                        cloud_cfg["qc_metrics"] = qc_m
            except Exception as exc_qc:
                logger.debug(f"Cloud transform QC metrics skipped: {exc_qc}")

        perm_transform_summary = {
            "fit_scope": saved_fit_scope,
            "equation_type": saved_eq_type,
            "equation_label": eq_lbl_base,
            "extra_predictors": saved_extra_preds,
            "log_poro_curve": pt_log_poro_curve,
            "constrain_physical": saved_constrain,
            "vsh_curve": str(saved_perm_p.get("permTransformVshCurve") or "auto"),
            "has_saved_fit": bool(saved_perm_entry) or is_cloud_transform,
            "cloud": cloud_cfg if is_cloud_transform else None,
        }

        cp_rt = _col_series(tz_sub_rt, "CPORE", np.nan)
        cp_rt = pd.Series(
            np.where(cp_rt > 1.0, cp_rt / 100.0, cp_rt), index=tz_sub_rt.index
        )
        ck_rt = _col_series(tz_sub_rt, "CPERM", np.nan)
        core_rt_mask = (
            cp_rt.notna()
            & ck_rt.notna()
            & (cp_rt > 0.01)
            & (cp_rt < 0.48)
            & (ck_rt > 1e-3)
        )

        # Resolve log porosity strictly honoring drt_log_poro_curve (never backfilling null PHIE with PHIT)
        if (
            drt_log_poro_curve == "PHIE"
            and "PHIE" in tz_sub_rt.columns
            and pd.to_numeric(tz_sub_rt["PHIE"], errors="coerce").notna().any()
        ):
            log_phi_col = "PHIE"
        elif (
            drt_log_poro_curve == "PHIT"
            and "PHIT" in tz_sub_rt.columns
            and pd.to_numeric(tz_sub_rt["PHIT"], errors="coerce").notna().any()
        ):
            log_phi_col = "PHIT"
        else:
            log_phi_col = "PHIE" if "PHIE" in tz_sub_rt.columns else "PHIT"

        rt_sel_mask = core_rt_mask
        if core_rt_mask.sum() >= 12 and saved_rt_method != "vshale":
            p_arr = cp_rt[core_rt_mask].to_numpy(dtype=float)
            k_arr = ck_rt[core_rt_mask].to_numpy(dtype=float)
            rt_basis_source = f"Core Plugs (CPORE & CPERM, n={len(p_arr)})"
        else:
            ph_rt = _col_series(tz_sub_rt, log_phi_col, np.nan)
            pm_rt, pm_rt_col = _resolve_perm_series(tz_sub_rt, perm_source="perm")
            coal_rt_ok = (
                (_col_series(tz_sub_rt, "COAL_FLAG", 0.0) < 0.5)
                if "COAL_FLAG" in tz_sub_rt.columns
                else pd.Series(True, index=tz_sub_rt.index)
            )
            log_rt_mask = (
                ph_rt.notna()
                & pm_rt.notna()
                & (ph_rt > 0.01)
                & (ph_rt < 0.48)
                & (pm_rt > 1e-3)
                & coal_rt_ok
            )
            p_arr = ph_rt[log_rt_mask].to_numpy(dtype=float)
            k_arr = pm_rt[log_rt_mask].to_numpy(dtype=float)
            rt_basis_source = f"Target-Zone Evaluated Logs ({log_phi_col} & {pm_rt_col}, n={len(p_arr)})"
            rt_sel_mask = log_rt_mask

        # Saved workbench ROCK_FLAG classes (or global fit even when ROCK_FLAG is absent)
        has_rf_col = "ROCK_FLAG" in tz_sub_rt.columns
        if len(p_arr) >= 8 and (has_rf_col or saved_fit_scope == "global"):
            if has_rf_col:
                rf_sel = pd.to_numeric(
                    tz_sub_rt.loc[rt_sel_mask, "ROCK_FLAG"], errors="coerce"
                ).to_numpy(dtype=float)
                ok_rf = np.isfinite(rf_sel) & (rf_sel >= 1)
            else:
                rf_sel = np.ones(len(p_arr), dtype=float)
                ok_rf = np.ones(len(p_arr), dtype=bool)
            if ok_rf.sum() >= 8 or (saved_fit_scope == "global" and len(p_arr) >= 8):
                if saved_fit_scope == "global" and not ok_rf.any():
                    rf_sel = np.ones(len(p_arr), dtype=float)
                    ok_rf = np.ones(len(p_arr), dtype=bool)
                n_rf_tot = int(ok_rf.sum())
                manual_fits = (
                    saved_perm_p.get("fits")
                    if saved_perm_p.get("manualEdits")
                    and isinstance(saved_perm_p.get("fits"), dict)
                    else {}
                )
                extra_sel_arrays: Dict[str, np.ndarray] = {}
                if saved_extra_preds:
                    from quick_pp.app.backend.services.rock_typing import (
                        _resolve_vsh_series,
                    )
                    from quick_pp.core_analysis import (
                        eval_multivariate_poroperm,
                        fit_multivariate_poroperm,
                    )

                    sub_sel_df = tz_sub_rt.loc[rt_sel_mask]
                    if "VSHALE" in saved_extra_preds:
                        vsh_r_s, _ = _resolve_vsh_series(
                            sub_sel_df,
                            sub_sel_df.index,
                            vsh_curve=str(
                                saved_perm_p.get("permTransformVshCurve") or "auto"
                            ),
                        )
                        extra_sel_arrays["VSHALE"] = vsh_r_s.to_numpy(dtype=float)
                    if "SWIRR" in saved_extra_preds:
                        sw_r_arr = np.full(len(sub_sel_df), np.nan, dtype=float)
                        for scol in ("SWIRR", "SWI", "SW_IRR", "SWIR"):
                            if scol in sub_sel_df.columns:
                                ss = pd.to_numeric(sub_sel_df[scol], errors="coerce")
                                vp = ss.dropna()
                                vp = vp[vp > 0]
                                if not vp.empty:
                                    if float(vp.quantile(0.98)) > 1.5:
                                        ss = ss / 100.0
                                    sw_r_arr = (
                                        ss.where(ss > 0, np.nan)
                                        .clip(1e-3, 1.0)
                                        .to_numpy(dtype=float)
                                    )
                                    break
                        extra_sel_arrays["SWIRR"] = sw_r_arr
                    if "DT" in saved_extra_preds:
                        dt_r_arr = np.full(len(sub_sel_df), np.nan, dtype=float)
                        for dcol in ("DT", "DTC", "DTCO", "AC", "DT4P"):
                            if dcol in sub_sel_df.columns:
                                ds = pd.to_numeric(sub_sel_df[dcol], errors="coerce")
                                vp = ds.dropna()
                                vp = vp[vp > 0]
                                if not vp.empty:
                                    ds = ds.where(ds > 0, np.nan)
                                    if float(vp.median()) > 135.0:
                                        ds = ds / 3.28084
                                    dt_r_arr = ds.to_numpy(dtype=float)
                                    break
                        extra_sel_arrays["DT"] = dt_r_arr

                kh_total = float(np.sum(k_arr[ok_rf])) or 1e-9
                rf_groups: List[Tuple[Any, np.ndarray]] = (
                    [("Global", ok_rf)]
                    if saved_fit_scope == "global"
                    else [
                        (rf_v, ok_rf & (rf_sel == rf_v))
                        for rf_v in sorted({int(v) for v in rf_sel[ok_rf]})
                    ]
                )
                for rf_v, m_f in rf_groups:
                    n_f = int(m_f.sum())
                    row_f: Dict[str, Any] = {
                        "rock_flag": rf_v,
                        "n_samples": n_f,
                        "share_pct": round(100.0 * n_f / n_rf_tot, 1),
                        "kh_pct": round(
                            100.0 * float(np.sum(k_arr[m_f])) / kh_total, 1
                        ),
                        "a": None,
                        "b": None,
                        "extra_coeffs": {},
                        "r2": None,
                        "source": "insufficient data",
                    }
                    pf, kf = p_arr[m_f], k_arr[m_f]
                    extra_f = {pk: arr_p[m_f] for pk, arr_p in extra_sel_arrays.items()}
                    fit_lookup_key = (
                        "global"
                        if saved_fit_scope == "global" and "global" in manual_fits
                        else str(rf_v)
                    )
                    row_f["source"] = (
                        "geostatistical cloud transform"
                        if is_cloud_transform
                        else row_f["source"]
                    )
                    if is_cloud_transform:
                        p10_col = _col_series(
                            tz_sub_rt.loc[rt_sel_mask], "PERM_CLOUD_P10", np.nan
                        ).to_numpy(dtype=float)
                        p50_col = _col_series(
                            tz_sub_rt.loc[rt_sel_mask], "PERM_CLOUD_P50", np.nan
                        ).to_numpy(dtype=float)
                        p90_col = _col_series(
                            tz_sub_rt.loc[rt_sel_mask], "PERM_CLOUD_P90", np.nan
                        ).to_numpy(dtype=float)
                        v10 = p10_col[m_f]
                        v50 = p50_col[m_f]
                        v90 = p90_col[m_f]
                        v10 = v10[np.isfinite(v10) & (v10 > 0)]
                        v50 = v50[np.isfinite(v50) & (v50 > 0)]
                        v90 = v90[np.isfinite(v90) & (v90 > 0)]
                        row_f["cloud_p10"] = (
                            round(float(np.median(v10)), 2) if len(v10) > 0 else None
                        )
                        row_f["cloud_p50"] = (
                            round(float(np.median(v50)), 2) if len(v50) > 0 else None
                        )
                        row_f["cloud_p90"] = (
                            round(float(np.median(v90)), 2) if len(v90) > 0 else None
                        )
                        saved_flag_rows.append(row_f)
                        continue
                    if fit_lookup_key in manual_fits:
                        try:
                            mf_entry = manual_fits[fit_lookup_key]
                            row_f["a"] = float(mf_entry["a"])
                            row_f["b"] = float(mf_entry["b"])
                            if saved_extra_preds:
                                ec_raw = mf_entry.get("extra_coeffs")
                                ec_parsed: Dict[str, float] = {}
                                if isinstance(ec_raw, dict):
                                    for pk in saved_extra_preds:
                                        if pk in ec_raw and ec_raw[pk] is not None:
                                            ec_parsed[pk] = float(ec_raw[pk])
                                elif (
                                    "VSHALE" in saved_extra_preds
                                    and mf_entry.get("c") is not None
                                ):
                                    ec_parsed["VSHALE"] = float(mf_entry["c"])
                                row_f["extra_coeffs"] = ec_parsed
                            row_f["source"] = (
                                "saved workbench fit (global manual)"
                                if fit_lookup_key == "global"
                                else "saved workbench fit (manual)"
                            )
                        except (TypeError, ValueError, KeyError):
                            pass
                    if (
                        row_f["a"] is None
                        and n_f >= 3
                        and float(np.std(np.log10(pf))) > 1e-3
                    ):
                        if saved_extra_preds:
                            mv_fit = fit_multivariate_poroperm(
                                pf,
                                kf,
                                equation_type=saved_eq_type,
                                extra_values=extra_f,
                                constrain_physical=saved_constrain,
                            )
                            row_f["a"] = float(mv_fit["a"])
                            row_f["b"] = float(mv_fit["b"])
                            row_f["extra_coeffs"] = dict(
                                mv_fit.get("extra_coeffs") or {}
                            )
                            row_f["source"] = (
                                f"fitted multivariate ({'+'.join(saved_extra_preds)})"
                            )
                        else:
                            if saved_eq_type in (
                                "semilog_exp",
                                "semilog",
                                "exponential",
                            ):
                                b_fit, log_a = np.polyfit(
                                    pf,
                                    np.log10(np.clip(kf, 1e-6, None)),
                                    1,
                                )
                            else:
                                b_fit, log_a = np.polyfit(
                                    np.log10(np.clip(pf, 1e-6, None)),
                                    np.log10(np.clip(kf, 1e-6, None)),
                                    1,
                                )
                            row_f["a"], row_f["b"] = float(10.0**log_a), float(b_fit)
                            row_f["source"] = (
                                "fitted global on report samples"
                                if saved_fit_scope == "global"
                                else "fitted on report samples"
                            )
                    if row_f["a"] is not None:
                        if saved_extra_preds and row_f["extra_coeffs"]:
                            valid_ev = (
                                np.isfinite(pf) & (pf > 0) & np.isfinite(kf) & (kf > 0)
                            )
                            for pk, cv in row_f["extra_coeffs"].items():
                                if cv != 0.0 and pk in extra_f:
                                    valid_ev = valid_ev & np.isfinite(extra_f[pk])
                                    if pk in ("SWIRR", "DT"):
                                        valid_ev = valid_ev & (extra_f[pk] > 0)
                            if int(valid_ev.sum()) >= 2:
                                pred_k = eval_multivariate_poroperm(
                                    pf[valid_ev],
                                    row_f["a"],
                                    row_f["b"],
                                    equation_type=saved_eq_type,
                                    extra_values={
                                        pk: arr_p[valid_ev]
                                        for pk, arr_p in extra_f.items()
                                    },
                                    extra_coeffs=row_f["extra_coeffs"],
                                )
                                pred = np.log10(np.clip(pred_k, 1e-6, None))
                                obs = np.log10(np.clip(kf[valid_ev], 1e-6, None))
                                ss_t = float(np.sum((obs - obs.mean()) ** 2))
                                row_f["r2"] = (
                                    round(
                                        1.0 - float(np.sum((obs - pred) ** 2)) / ss_t, 2
                                    )
                                    if ss_t > 1e-12
                                    else None
                                )
                        else:
                            if saved_eq_type in (
                                "semilog_exp",
                                "semilog",
                                "exponential",
                            ):
                                pred_k = row_f["a"] * (
                                    10.0 ** np.clip(row_f["b"] * pf, -20.0, 20.0)
                                )
                            else:
                                pred_k = (
                                    row_f["a"] * np.clip(pf, 1e-6, None) ** row_f["b"]
                                )
                            pred = np.log10(np.clip(pred_k, 1e-6, None))
                            obs = np.log10(np.clip(kf, 1e-6, None))
                            ss_t = float(np.sum((obs - obs.mean()) ** 2))
                            row_f["r2"] = (
                                round(1.0 - float(np.sum((obs - pred) ** 2)) / ss_t, 2)
                                if ss_t > 1e-12
                                else None
                            )
                        row_f["a"] = round(row_f["a"], 3)
                        row_f["b"] = round(row_f["b"], 3)
                        if row_f["extra_coeffs"]:
                            ec_summary = ", ".join(
                                f"{pk}={round(float(cv), 4 if pk == 'DT' else 3)}"
                                for pk, cv in row_f["extra_coeffs"].items()
                            )
                            row_f["source"] = f"{row_f['source']} [{ec_summary}]"
                    saved_flag_rows.append(row_f)

        if len(p_arr) >= 8:
            if saved_rt_method == "vshale":
                from quick_pp.app.backend.services.rock_typing import (
                    _resolve_vsh_series,
                )

                vsh_rt_s, _ = _resolve_vsh_series(
                    tz_sub_rt.loc[rt_sel_mask],
                    tz_sub_rt.loc[rt_sel_mask].index,
                    vsh_curve=drt_vsh_curve,
                )
                indicator_arr = vsh_rt_s.fillna(0.5).to_numpy(dtype=float)
                rt_bins = (
                    np.digitize(indicator_arr, bins=resolved_fzi_cutoffs, right=True)
                    + 1
                )
            elif saved_rt_method == "winland":
                log_r35 = (
                    0.732
                    + 0.588 * np.log10(np.clip(k_arr, 1e-4, None))
                    - 0.864 * np.log10(np.clip(p_arr * 100.0, 0.1, 100.0))
                )
                indicator_arr = 10.0**log_r35
                rt_bins = np.digitize(indicator_arr, bins=resolved_fzi_cutoffs) + 1
            elif saved_rt_method == "lucia":
                from quick_pp.rock_type import calc_lucia_rfn

                indicator_arr = np.asarray(calc_lucia_rfn(p_arr, k_arr), dtype=float)
                rt_bins = (
                    np.digitize(indicator_arr, bins=resolved_fzi_cutoffs, right=True)
                    + 1
                )
            else:
                rqi = 0.0314 * np.sqrt(k_arr / np.clip(p_arr, 1e-4, 0.99))
                phiz = p_arr / np.clip(1.0 - p_arr, 1e-4, 1.0)
                indicator_arr = rqi / np.clip(phiz, 1e-4, 100.0)
                rt_bins = np.digitize(indicator_arr, bins=resolved_fzi_cutoffs) + 1

            try:
                from quick_pp.rock_type import compute_phi_k_separation_metrics

                sep_res = compute_phi_k_separation_metrics(p_arr, k_arr, rt_bins)
                if isinstance(sep_res, dict) and sep_res.get("global_r2") is not None:
                    phi_k_separation = sep_res
            except Exception:
                phi_k_separation = None

            total_n = max(len(p_arr), 1)
            total_kh = max(float(np.sum(k_arr)), 1e-9)

            class_kh: Dict[int, float] = {}
            for rt_idx, r_name, r_code, r_fzi in rt_Specs:
                m_rt = rt_bins == rt_idx
                cnt_rt = int(np.sum(m_rt))
                share_v = round(100.0 * cnt_rt / total_n, 1)
                class_kh[rt_idx] = float(np.sum(k_arr[m_rt])) if cnt_rt else 0.0
                fit_status = "fitted"
                if cnt_rt >= 3 and float(np.std(p_arr[m_rt])) > 1e-4:
                    reg = linregress(
                        p_arr[m_rt], np.log10(np.clip(k_arr[m_rt], 1e-4, 1e6))
                    )
                    slope_v = round(float(reg.slope), 2)
                    inter_v = round(float(reg.intercept), 2)
                    r2_v = round(max(0.0, min(1.0, float(reg.rvalue**2))), 2)
                else:
                    # No invented transform: report the absence of a fit instead of defaults.
                    slope_v = inter_v = r2_v = None
                    fit_status = "insufficient_data"
                rock_types.append(
                    {
                        "name": r_name,
                        "code": r_code,
                        "fzi_range": r_fzi,
                        "n_samples": cnt_rt,
                        "share_pct": share_v,
                        "slope": slope_v,
                        "intercept": inter_v,
                        "r2": r2_v,
                        "fit_status": fit_status,
                        "basis": rt_basis_source,
                    }
                )

            # Flow-capacity concentration: the fewest top classes holding >= 70% of sum(K).
            ranked = sorted(class_kh.items(), key=lambda kv: kv[1], reverse=True)
            run_kh, picked = 0.0, []
            for idx_c, kh_c in ranked:
                if kh_c <= 0:
                    break
                picked.append(idx_c)
                run_kh += kh_c
                if run_kh / total_kh >= 0.70:
                    break
            if picked:
                picked.sort()
                dominant_codes = [f"RT{i}" for i in picked]
                dominant_kh_pct = round(100.0 * run_kh / total_kh, 1)
                dominant_share_pct = round(
                    100.0 * float(np.sum(np.isin(rt_bins, picked))) / total_n, 1
                )
                rt34_share_pct, rt34_kh_pct = dominant_share_pct, dominant_kh_pct

    if not rock_types:
        # Insufficient data: list the configured classes without any fabricated statistics.
        for _, r_name, r_code, r_fzi in rt_Specs:
            rock_types.append(
                {
                    "name": r_name,
                    "code": r_code,
                    "fzi_range": r_fzi,
                    "n_samples": 0,
                    "share_pct": None,
                    "slope": None,
                    "intercept": None,
                    "r2": None,
                    "fit_status": "insufficient_data",
                    "basis": "Insufficient core/log data for rock typing (< 8 valid samples)",
                }
            )
        rt_basis_source = (
            "Insufficient core/log data for rock typing (< 8 valid samples)"
        )

    if model_params and isinstance(model_params, dict):
        merged_configs.update({k: v for k, v in model_params.items() if v is not None})

    # Core Geological Facies vs. Estimated DRT Concordance QC (Section 5.3)
    facies_drt_summary: Dict[str, Any] = {"has_facies": False}
    if (
        not full_df.empty
        and "CORE_FACIES" in full_df.columns
        and "ROCK_FLAG" in full_df.columns
    ):
        try:
            from quick_pp.rock_type import compute_facies_drt_comparison

            fac_df = (
                full_df[
                    full_df["ZONES"]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .isin(target_zones_upper)
                ]
                if "ZONES" in full_df.columns and target_zones_upper
                else full_df
            )
            if fac_df.empty:
                fac_df = full_df
            fac_rank_map = (
                saved_rt_params.get("faciesRankMap")
                if isinstance(saved_rt_params, dict)
                else None
            ) or merged_configs.get("facies_rank_map")
            fac_auto_rank = (
                (
                    saved_rt_params.get("faciesAutoRankBy")
                    if isinstance(saved_rt_params, dict)
                    else None
                )
                or merged_configs.get("facies_auto_rank_by")
                or "fzi"
            )
            fac_phi = _col_series(fac_df, "CPORE", np.nan)
            if fac_phi.isna().all():
                fac_phi = _col_series(fac_df, "PHIE", np.nan)
            fac_perm = _col_series(fac_df, "CPERM", np.nan)
            if fac_perm.isna().all():
                fac_perm = _col_series(fac_df, "PERM_TRANS", np.nan)
            fac_fzi = (
                _col_series(fac_df, "FZI", np.nan) if "FZI" in fac_df.columns else None
            )
            fac_res = compute_facies_drt_comparison(
                facies_list=fac_df["CORE_FACIES"].tolist(),
                rock_flags=pd.to_numeric(fac_df["ROCK_FLAG"], errors="coerce").to_numpy(
                    dtype=float
                ),
                phit=fac_phi.to_numpy(dtype=float) if fac_phi.notna().any() else None,
                perm=fac_perm.to_numpy(dtype=float) if fac_perm.notna().any() else None,
                fzi=fac_fzi.to_numpy(dtype=float)
                if fac_fzi is not None and fac_fzi.notna().any()
                else None,
                facies_rank_map=fac_rank_map
                if isinstance(fac_rank_map, dict)
                else None,
                auto_rank_by=str(fac_auto_rank),
            )
            if isinstance(fac_res, dict) and fac_res.get("has_facies"):
                facies_drt_summary = fac_res
        except Exception as exc_fac:
            logger.debug(f"Core facies vs DRT comparison skipped: {exc_fac}")

    # Pre-query committed fluid contacts for selected project wells to support Tier 2 FWL & fluid type resolution
    well_name_by_id = {w["id"]: w["name"] for w in selected_wells_meta}
    fluid_contacts_rows: List[Dict[str, Any]] = []

    def _map_spatial_zone(
        w_name_target: str, contact_depth: Optional[float], current_zone: Optional[str]
    ) -> Tuple[str, bool]:
        if contact_depth is None:
            return str(current_zone or "All Zones"), False
        cz = str(current_zone or "").strip()
        if cz and cz.upper() not in {
            "ALL ZONES",
            "GENERAL",
            "UNKNOWN",
            "NAN",
            "NONE",
            "",
        }:
            return cz, False
        cands = [zr for zr in well_zonal_rows if zr.get("well_name") == w_name_target]
        if not cands:
            cands = well_zonal_rows
        for zr in cands:
            top_v = (
                zr.get("top_tvdss")
                if zr.get("top_tvdss") is not None
                else zr.get("top")
            )
            bot_v = (
                zr.get("bottom_tvdss")
                if zr.get("bottom_tvdss") is not None
                else zr.get("bottom")
            )
            if top_v is not None and bot_v is not None:
                min_d = min(top_v, bot_v)
                max_d = max(top_v, bot_v) + 15.0
                if min_d <= contact_depth <= max_d:
                    return str(zr["zone"]), True
        return cz or "All Zones", False

    with get_db() as session:
        fc_res = session.execute(
            select(
                db_objects.ORMFluidContact.well_id,
                db_objects.ORMFluidContact.name,
                db_objects.ORMFluidContact.depth,
                db_objects.ORMFluidContact.tvdss,
                db_objects.ORMFluidContact.zone,
                db_objects.ORMFluidContact.contact_type,
                db_objects.ORMFluidContact.fault_block,
                db_objects.ORMFluidContact.source,
                db_objects.ORMFluidContact.remarks,
            )
            .where(db_objects.ORMFluidContact.well_id.in_(list(well_name_by_id.keys())))
            .order_by(db_objects.ORMFluidContact.depth)
        ).all()
        for r in fc_res:
            c_type = str(r.contact_type or r.name or "CONTACT").upper()
            if c_type == "WDT":  # Excluded per user instruction
                continue
            wn = well_name_by_id.get(r.well_id, f"Well-{r.well_id}")
            # Use TVDSS when stored (FPT-committed contacts); fall back to depth for legacy records.
            tvdss_val = getattr(r, "tvdss", None)
            has_numeric_tvdss = (
                isinstance(tvdss_val, (int, float, np.integer, np.floating))
                and not isinstance(tvdss_val, bool)
                and np.isfinite(float(tvdss_val))
            )
            cdepth_tvdss = (
                round(float(tvdss_val), 1)
                if has_numeric_tvdss
                else (round(float(r.depth), 1) if r.depth is not None else None)
            )
            cdepth_md = round(float(r.depth), 1) if r.depth is not None else None
            mapped_z, was_mapped = _map_spatial_zone(wn, cdepth_tvdss, r.zone)
            remarks = str(r.remarks) if r.remarks else ""
            if was_mapped:
                remarks = (
                    remarks + " (Mapped from 'All Zones' by TVDss intersection)"
                ).strip()
            fluid_contacts_rows.append(
                {
                    "well_name": wn,
                    "name": str(r.name),
                    "depth": cdepth_tvdss,  # TVDss – used by all report comparisons
                    "depth_md": cdepth_md,  # MDDF – preserved for display / log-track reference
                    "zone": mapped_z,
                    "contact_type": c_type,
                    "fault_block": str(r.fault_block) if r.fault_block else None,
                    "source": str(r.source)
                    if r.source
                    else "Petrophysical Log Evaluation",
                    "remarks": remarks,
                }
            )

    # Spec 2.1 & CHK-02: True Vertical Depth Sub-Sea (TVDss) & Free Water Level (FWL) Validation
    # Never default FWL to max(Depth) - 15.0! Estimate strictly from target-zone transition interval.
    median_target_tvdss = 2940.0
    inferred_fwl_tvdss = 2943.0
    if not full_df.empty:
        tz_df_fwl = (
            full_df[
                full_df["ZONES"]
                .astype(str)
                .str.strip()
                .str.upper()
                .isin(target_zones_upper)
            ]
            if "ZONES" in full_df.columns
            else full_df
        )
        if tz_df_fwl.empty:
            tz_df_fwl = full_df

        if (
            "TVDSS" in tz_df_fwl.columns
            and pd.to_numeric(tz_df_fwl["TVDSS"], errors="coerce").notna().any()
        ):
            depth_ref_s = pd.to_numeric(tz_df_fwl["TVDSS"], errors="coerce")
        elif (
            "TVD" in tz_df_fwl.columns
            and pd.to_numeric(tz_df_fwl["TVD"], errors="coerce").notna().any()
        ):
            depth_ref_s = pd.to_numeric(tz_df_fwl["TVD"], errors="coerce") - 25.0
        else:
            depth_ref_s = pd.to_numeric(tz_df_fwl["DEPTH"], errors="coerce") - 25.0

        phi_fwl = _col_series(tz_df_fwl, sat_phi_name, np.nan)
        sw_fwl = _col_series(tz_df_fwl, sat_sw_name, np.nan)
        vsh_fwl = _col_series(tz_df_fwl, "_REPORT_VSHALE", np.nan)

        res_mask_fwl = (
            depth_ref_s.notna()
            & phi_fwl.notna()
            & (phi_fwl >= phie_cut)
            & (vsh_fwl <= vsh_cut)
        )
        if res_mask_fwl.any():
            median_target_tvdss = round(
                float(np.nanmedian(depth_ref_s[res_mask_fwl])), 1
            )
        elif depth_ref_s.notna().any():
            median_target_tvdss = round(float(np.nanmedian(depth_ref_s.dropna())), 1)

        # Look for hydrocarbon-water transition zone (0.62 <= Sw <= 0.85) in target reservoir
        trans_mask = res_mask_fwl & sw_fwl.notna() & (sw_fwl >= 0.62) & (sw_fwl <= 0.85)
        hc_mask_fwl = res_mask_fwl & sw_fwl.notna() & (sw_fwl <= sw_cut)
        if trans_mask.sum() >= 3:
            inferred_fwl_tvdss = round(
                float(np.nanpercentile(depth_ref_s[trans_mask], 75)), 1
            )
        elif hc_mask_fwl.any():
            # Deepest Hydrocarbon-Down-To (HDT) + capillary transition offset
            inferred_fwl_tvdss = round(
                float(np.nanpercentile(depth_ref_s[hc_mask_fwl], 95)) + 6.0, 1
            )
        else:
            inferred_fwl_tvdss = round(median_target_tvdss + 15.0, 1)

    # 4-tier FWL resolution hierarchy (GAP-02)
    fwl_val: Optional[float] = None
    fwl_basis_str: str = ""

    # Tier 1: Explicit Request Override
    if fwl_tvdss is not None and np.isfinite(fwl_tvdss):
        fwl_val = round(float(fwl_tvdss), 1)
        fwl_basis_str = "User Request Override"

    # Tier 2: Committed Database Contacts (ORMFluidContact)
    if fwl_val is None and fluid_contacts_rows:

        def _match_zone(z_name: str) -> bool:
            if not z_name or str(z_name).strip().upper() in (
                "ALL ZONES",
                "GENERAL",
                "ALL",
                "-",
                "NONE",
            ):
                return True
            return str(z_name).strip().upper() in target_zones_upper

        fwl_matches = [
            r["depth"]
            for r in fluid_contacts_rows
            if r["depth"] is not None
            and r["contact_type"] == "FWL"
            and _match_zone(r["zone"])
        ]
        if not fwl_matches:
            fwl_matches = [
                r["depth"]
                for r in fluid_contacts_rows
                if r["depth"] is not None and r["contact_type"] == "FWL"
            ]
        if not fwl_matches:
            fwl_matches = [
                r["depth"]
                for r in fluid_contacts_rows
                if r["depth"] is not None
                and r["contact_type"] == "GWC"
                and _match_zone(r["zone"])
            ]
        if not fwl_matches:
            fwl_matches = [
                r["depth"]
                for r in fluid_contacts_rows
                if r["depth"] is not None
                and r["contact_type"] == "OWC"
                and _match_zone(r["zone"])
            ]
        if fwl_matches:
            fwl_val = round(float(np.median(fwl_matches)), 1)
            fwl_basis_str = "Committed Fluid Contact / FWL Optimizer (Pc = 0 datum)"

    # Saved workbench SHF snapshot (FWL, fluid system, per-rock-type J fits) for the active zone selection.
    saved_shf_entry = _load_saved_project_module_entry(
        pid, "shf", resolved_target_zones
    )
    saved_shf_params = (
        saved_shf_entry.get("params") if isinstance(saved_shf_entry, dict) else None
    ) or {}
    saved_shf_inner = (
        saved_shf_params.get("shfParams")
        if isinstance(saved_shf_params.get("shfParams"), dict)
        else {}
    )

    # Tier 3: Project Configuration (workbench-saved SHF FWL takes precedence over well config)
    # NOTE: Use explicit "is not None" guards — `or` chaining treats 0 as falsy and skips a
    # saved FWL of 0.0, which then falls all the way to Tier 4 and produces FWL = 0.0 in CHK-02.
    if fwl_val is None:
        # 3a. Try zone-specific FWL first (shfParams.fwlByZone keyed by zone name)
        saved_fwl_by_zone = saved_shf_inner.get("fwlByZone") or {}
        if (
            isinstance(saved_fwl_by_zone, dict)
            and saved_fwl_by_zone
            and resolved_target_zones
        ):
            for tz in resolved_target_zones:
                zone_fwl_cand = saved_fwl_by_zone.get(tz) or saved_fwl_by_zone.get(
                    tz.upper()
                )
                if zone_fwl_cand is not None:
                    zone_fwl_f = _safe_float(zone_fwl_cand, None)
                    if (
                        zone_fwl_f is not None
                        and np.isfinite(zone_fwl_f)
                        and zone_fwl_f > 0
                    ):
                        if abs(zone_fwl_f - median_target_tvdss) <= 300.0:
                            fwl_val = round(zone_fwl_f, 1)
                            fwl_basis_str = (
                                f"Project SHF Configuration (per-zone FWL for {tz})"
                            )
                            break

        # 3b. Global shfParams.fwl from workbench snapshot
        if fwl_val is None:
            raw_saved_fwl = saved_shf_inner.get("fwl")
            raw_cfg_fwl = merged_configs.get("fwl")
            raw_shf_cfg_fwl = (
                merged_configs.get("shf_params", {}).get("fwl")
                if isinstance(merged_configs.get("shf_params"), dict)
                else None
            )
            # Evaluate each source independently (do NOT use `or` — 0 is falsy but would skip a valid 0 m FWL)
            cfg_fwl = None
            for _raw in (raw_saved_fwl, raw_cfg_fwl, raw_shf_cfg_fwl):
                if _raw is not None:
                    cfg_fwl = _raw
                    break

        if fwl_val is None and cfg_fwl is not None:
            cand_fwl = _safe_float(cfg_fwl, None)
            if cand_fwl is not None and np.isfinite(cand_fwl) and cand_fwl > 0:
                if abs(cand_fwl - median_target_tvdss) <= 300.0:
                    fwl_val = round(cand_fwl, 1)
                    fwl_basis_str = "Project Saturation/SHF Configuration"
                else:
                    anomaly_flags.append(
                        {
                            "category": "Suspicious Free Water Level Depth (CHK-02)",
                            "target": f"FWL = {cand_fwl:.1f} m vs Target Median = {median_target_tvdss:.1f} m TVDss",
                            "message": f"Configured FWL ({cand_fwl:.1f} m) deviates by >300 m from the target reservoir depth ({median_target_tvdss:.1f} m TVDss).",
                            "mitigation": f"Overrode uncalibrated TD/depth fallback with target-zone transition FWL ({inferred_fwl_tvdss:.1f} m TVDss).",
                        }
                    )

    # Tier 4: Transition-Zone Heuristic Fallback
    if fwl_val is None:
        fwl_val = inferred_fwl_tvdss
        fwl_basis_str = "Inferred from Hydrocarbon-Water Transition Zone (TVDss)"

    # Inject saved SHF workbench params (gw, ghc, ift, theta, fluid system) into merged_configs
    # so that shf_cfg (built from merged_configs["shf_params"]) uses the user's workbench values.
    # Only inject when the saved value is a valid finite float (never overwrite with None/NaN).
    if saved_shf_inner and isinstance(saved_shf_inner, dict):
        shf_params_patch: Dict[str, Any] = {}
        for _shf_key, _mc_key in (
            ("gw", "gw"),
            ("ghc", "ghc"),
            ("ift", "ift"),
            ("theta", "theta"),
            ("fluidSystem", "fluid_type"),
        ):
            _raw_v = saved_shf_inner.get(_shf_key)
            if _raw_v is not None:
                if isinstance(_raw_v, str):
                    shf_params_patch[_mc_key] = _raw_v
                else:
                    _fv = _safe_float(_raw_v, None)
                    if _fv is not None and np.isfinite(_fv) and _fv > 0:
                        shf_params_patch[_mc_key] = _fv
        if shf_params_patch:
            existing_shf_params = merged_configs.get("shf_params")
            if isinstance(existing_shf_params, dict):
                existing_shf_params.update(
                    {
                        k: v
                        for k, v in shf_params_patch.items()
                        if k not in existing_shf_params
                        or existing_shf_params[k] is None
                    }
                )
            else:
                merged_configs["shf_params"] = shf_params_patch
            # Also propagate top-level keys used directly by merged_configs lookups
            for _k, _v in shf_params_patch.items():
                if _k not in merged_configs or merged_configs[_k] is None:
                    merged_configs[_k] = _v

    # Spec 3.2, CHK-04, CHK-05: True Probabilistic Monte Carlo / Latin Hypercube Uncertainty Engine (N=1000)
    # Incorporate borehole environmental correction 1-sigma (`NPHI_SIGMA`, `RHOB_SIGMA`, `RT_SIGMA`) when available.
    uncertainty_summary: List[Dict[str, Any]] = []
    rng_mc = np.random.default_rng(42)
    n_mc = 1000
    phi_sigma_mc = 0.018
    sw_sigma_mc = 0.11
    env_sigma_used = False
    if not full_df.empty:
        tz_unc_df = (
            full_df[
                full_df["ZONES"]
                .astype(str)
                .str.strip()
                .str.upper()
                .isin(target_zones_upper)
            ]
            if "ZONES" in full_df.columns and target_zones_upper
            else full_df
        )
        if tz_unc_df.empty:
            tz_unc_df = full_df
        nphi_sig_s = (
            pd.to_numeric(tz_unc_df["NPHI_SIGMA"], errors="coerce").dropna()
            if "NPHI_SIGMA" in tz_unc_df.columns
            else pd.Series(dtype=float)
        )
        rhob_sig_s = (
            pd.to_numeric(tz_unc_df["RHOB_SIGMA"], errors="coerce").dropna()
            if "RHOB_SIGMA" in tz_unc_df.columns
            else pd.Series(dtype=float)
        )
        rt_sig_s = (
            pd.to_numeric(tz_unc_df["RT_SIGMA"], errors="coerce").dropna()
            if "RT_SIGMA" in tz_unc_df.columns
            else pd.Series(dtype=float)
        )
        if not nphi_sig_s.empty or not rhob_sig_s.empty:
            sig_n = float(nphi_sig_s.median()) if not nphi_sig_s.empty else 0.015
            sig_d = float(rhob_sig_s.median()) / 1.65 if not rhob_sig_s.empty else 0.015
            phi_sigma_mc = float(
                np.clip(math.sqrt(0.5 * (sig_n**2 + sig_d**2)), 0.012, 0.045)
            )
            env_sigma_used = True
        if not rt_sig_s.empty:
            sig_rt_dec = float(rt_sig_s.median())
            # Propagate log10(Rt) sigma through Sw ~ Rt^(-1/n) combined with Archie/WS parameter uncertainty
            sw_sigma_mc = float(
                np.clip(
                    math.sqrt(0.095**2 + (0.5 * math.log(10.0) * sig_rt_dec) ** 2),
                    0.09,
                    0.28,
                )
            )
            env_sigma_used = True
    d_phi_mc = rng_mc.normal(0.0, phi_sigma_mc, size=(n_mc, 1))
    d_vsh_mc = rng_mc.normal(0.0, 0.035, size=(n_mc, 1))
    sw_mult_mc = rng_mc.lognormal(0.0, sw_sigma_mc, size=(n_mc, 1))

    for z in zonal_summary:
        z_name = z["zone"]
        det_net_pay = float(z.get("net_pay", 0.0))
        det_hcpt = float(z.get("hcpt", 0.0))

        # Extract evaluated samples for this zone
        z_df = (
            full_df[full_df["ZONES"].astype(str) == z_name]
            if not full_df.empty and "ZONES" in full_df.columns
            else pd.DataFrame()
        )
        phi_z = (
            _col_series(z_df, sat_phi_name, np.nan).to_numpy(dtype=float)
            if not z_df.empty
            else np.array([])
        )
        vsh_z = (
            _col_series(z_df, "_REPORT_VSHALE", np.nan).to_numpy(dtype=float)
            if not z_df.empty
            else np.array([])
        )
        sw_z = (
            _col_series(z_df, sat_sw_name, np.nan).to_numpy(dtype=float)
            if not z_df.empty
            else np.array([])
        )
        valid_z = (
            np.isfinite(phi_z) & np.isfinite(sw_z) & np.isfinite(vsh_z) & (phi_z > 0.0)
        )
        phi_z = phi_z[valid_z]
        vsh_z = vsh_z[valid_z]
        sw_z = sw_z[valid_z]

        n_wells_z = max(1, int(z.get("well_count", 1)))
        det_gross = max(float(z.get("gross", 0.0)), 0.1524)
        if len(phi_z) > 0 and det_net_pay > 0.0:
            if len(phi_z) > 2500:
                idx_s = np.linspace(0, len(phi_z) - 1, 2500, dtype=int)
                phi_mat = phi_z[idx_s][None, :]
                vsh_mat = vsh_z[idx_s][None, :]
                sw_mat = sw_z[idx_s][None, :]
            else:
                phi_mat = phi_z[None, :]
                vsh_mat = vsh_z[None, :]
                sw_mat = sw_z[None, :]

            base_pay_0 = (
                (vsh_mat <= vsh_cut) & (phi_mat >= phie_cut) & (sw_mat <= sw_cut)
            )
            raw_hcpt_0 = float(
                np.sum(np.where(base_pay_0, phi_mat * (1.0 - sw_mat), 0.0))
            )
            if raw_hcpt_0 > 1e-6 and det_hcpt > 0.0:
                step_scale = det_hcpt / raw_hcpt_0
            else:
                step_scale = det_gross / max(float(phi_mat.shape[1]), 1.0)

            phi_real = np.clip(phi_mat + d_phi_mc, 0.0, 0.45)
            vsh_real = np.clip(vsh_mat + d_vsh_mc, 0.0, 1.0)
            sw_real = np.clip(sw_mat * sw_mult_mc, 0.02, 1.0)
            pay_real = (
                (vsh_real <= vsh_cut) & (phi_real >= phie_cut) & (sw_real <= sw_cut)
            )

            hcpt_reals = np.sum(
                np.where(pay_real, phi_real * (1.0 - sw_real) * step_scale, 0.0),
                axis=1,
            )
            net_h_reals = np.sum(np.where(pay_real, step_scale, 0.0), axis=1)
            phi_reals = np.sum(
                np.where(pay_real, phi_real * step_scale, 0.0), axis=1
            ) / np.maximum(net_h_reals, 1e-6)
            pv_reals = np.maximum(net_h_reals * phi_reals, 1e-6)
            sw_reals = (
                np.sum(np.where(pay_real, phi_real * sw_real * step_scale, 0.0), axis=1)
                / pv_reals
            )

            net_p90 = round(float(np.nanpercentile(net_h_reals, 10)), 1)
            net_p50 = round(float(np.nanpercentile(net_h_reals, 50)), 1)
            net_p10 = round(float(np.nanpercentile(net_h_reals, 90)), 1)
            net_p90, net_p50, net_p10 = sorted([net_p90, net_p50, net_p10])

            hcpt_p90 = round(float(np.nanpercentile(hcpt_reals, 10)), 2)
            hcpt_p50 = round(float(np.nanpercentile(hcpt_reals, 50)), 2)
            hcpt_p10 = round(float(np.nanpercentile(hcpt_reals, 90)), 2)

            # Ensure monotonic ordering (CHK-04: P90 <= P50 <= P10)
            hcpt_p90, hcpt_p50, hcpt_p10 = sorted([hcpt_p90, hcpt_p50, hcpt_p10])

            phi_p90 = round(float(np.nanpercentile(phi_reals, 10)), 3)
            phi_p50 = round(float(np.nanpercentile(phi_reals, 50)), 3)
            phi_p10 = round(float(np.nanpercentile(phi_reals, 90)), 3)
            phi_p90, phi_p50, phi_p10 = sorted([phi_p90, phi_p50, phi_p10])

            # Note: for Sw, optimistic High Case (P10) has lower water saturation than Conservative Low Case (P90)
            sw_p10 = round(float(np.nanpercentile(sw_reals, 10)), 3)
            sw_p50 = round(float(np.nanpercentile(sw_reals, 50)), 3)
            sw_p90 = round(float(np.nanpercentile(sw_reals, 90)), 3)
            sw_p10, sw_p50, sw_p90 = sorted([sw_p10, sw_p50, sw_p90])

            if phi_p50 <= 0.0:
                hcpt_p50 = 0.0

            spread_ratio = round(hcpt_p10 / hcpt_p90, 2) if hcpt_p90 > 0.005 else 1.0
            uncertainty_summary.extend(
                [
                    {
                        "zone": z_name,
                        "metric": "Net Pay (m)",
                        "p90_hcpt": hcpt_p90,
                        "p50_hcpt": hcpt_p50,
                        "p10_hcpt": hcpt_p10,
                        "p50_phie": phi_p50,
                        "p90": f"{net_p90:.1f} m",
                        "p50": f"{net_p50:.1f} m",
                        "p10": f"{net_p10:.1f} m",
                        "spread": f"{round(net_p10 / max(net_p90, 0.01), 2):.2f}×"
                        if net_p90 > 0.05
                        else "—",
                    },
                    {
                        "zone": z_name,
                        "metric": "Mean Effective Porosity Φe (v/v)",
                        "p90_hcpt": hcpt_p90,
                        "p50_hcpt": hcpt_p50,
                        "p10_hcpt": hcpt_p10,
                        "p50_phie": phi_p50,
                        "p90": f"{phi_p90:.3f}",
                        "p50": f"{phi_p50:.3f}",
                        "p10": f"{phi_p10:.3f}",
                        "spread": f"{round(phi_p10 / max(phi_p90, 0.001), 2):.2f}×"
                        if phi_p90 > 0.001
                        else "—",
                    },
                    {
                        "zone": z_name,
                        "metric": "Mean Water Saturation Sw (v/v)",
                        "p90_hcpt": hcpt_p90,
                        "p50_hcpt": hcpt_p50,
                        "p10_hcpt": hcpt_p10,
                        "p50_phie": phi_p50,
                        "p90": f"{sw_p90:.3f}",
                        "p50": f"{sw_p50:.3f}",
                        "p10": f"{sw_p10:.3f}",
                        "spread": f"{round(sw_p90 / max(sw_p10, 0.001), 2):.2f}×"
                        if sw_p10 > 0.001
                        else "—",
                    },
                    {
                        "zone": z_name,
                        "metric": "Hydrocarbon Pore Thickness HCPT (m)",
                        "p90_hcpt": hcpt_p90,
                        "p50_hcpt": hcpt_p50,
                        "p10_hcpt": hcpt_p10,
                        "p50_phie": phi_p50,
                        "p90": f"{hcpt_p90:.2f} m",
                        "p50": f"{hcpt_p50:.2f} m",
                        "p10": f"{hcpt_p10:.2f} m",
                        "spread": f"{spread_ratio:.2f}×" if hcpt_p90 > 0.005 else "—",
                        # Numeric twin of `spread` so narratives quote the table value, not a default.
                        "spread_ratio": spread_ratio if hcpt_p90 > 0.005 else None,
                    },
                ]
            )
        else:
            # Spec 3.2 & CHK-05: Zero deterministic Net Pay -> report 0.00 m (no dummy 0.11 / 0.15 / 0.19)
            uncertainty_summary.extend(
                [
                    {
                        "zone": z_name,
                        "metric": "Net Pay (m)",
                        "p90_hcpt": 0.0,
                        "p50_hcpt": 0.0,
                        "p10_hcpt": 0.0,
                        "p50_phie": 0.0,
                        "p90": "0.0 m",
                        "p50": "0.0 m",
                        "p10": "0.0 m",
                        "spread": "—",
                    },
                    {
                        "zone": z_name,
                        "metric": "Mean Effective Porosity Φe (v/v)",
                        "p90_hcpt": 0.0,
                        "p50_hcpt": 0.0,
                        "p10_hcpt": 0.0,
                        "p50_phie": 0.0,
                        "p90": "0.000",
                        "p50": "0.000",
                        "p10": "0.000",
                        "spread": "—",
                    },
                    {
                        "zone": z_name,
                        "metric": "Mean Water Saturation Sw (v/v)",
                        "p90_hcpt": 0.0,
                        "p50_hcpt": 0.0,
                        "p10_hcpt": 0.0,
                        "p50_phie": 0.0,
                        "p90": "1.000",
                        "p50": "1.000",
                        "p10": "1.000",
                        "spread": "—",
                    },
                    {
                        "zone": z_name,
                        "metric": "Hydrocarbon Pore Thickness HCPT (m)",
                        "p90_hcpt": 0.0,
                        "p50_hcpt": 0.0,
                        "p10_hcpt": 0.0,
                        "p50_phie": 0.0,
                        "p90": "0.00 m (Water-bearing / No Pay)",
                        "p50": "0.00 m (Water-bearing / No Pay)",
                        "p10": "0.00 m (Water-bearing / No Pay)",
                        "spread": "—",
                    },
                ]
            )

    uncertainty_drivers_text = (
        "Hydrocarbon pore thickness (HCPT) variance is primarily governed by: "
        "(1) Formation water resistivity ($R_w$) & saturation exponent ($n$)"
        + (
            f" coupled with borehole resistivity 1-sigma ($\\sigma_{{Sw}} = {sw_sigma_mc:.3f}$), "
            if env_sigma_used
            else ", "
        )
        + "(2) Matrix density ($\\rho_{ma}$) & porosity calibration"
        + (
            f" propagating environmental sensor uncertainty ($\\sigma_\\phi = {phi_sigma_mc:.3f}\\text{{ v/v}}$), and "
            if env_sigma_used
            else ", and "
        )
        + (
            f"(3) Net pay cutoff thresholds on the effective basis ($\\Phi_e \\ge {phie_cut:.2f}$, $V_{{sh}} \\le {vsh_cut:.2f}$, $S_{{we}} \\le {sw_cut:.2f}$)."
            if sat_basis == "effective"
            else f"(3) Net pay cutoff thresholds on the total basis ($\\Phi_t \\ge {phie_cut:.2f}$, $V_{{sh}} \\le {vsh_cut:.2f}$, $S_{{wt}} \\le {sw_cut:.2f}$)."
        )
    )

    # Task 1.2: Phase-aware fluid type and fluid densities detection (GAP-07)
    shf_cfg = (
        merged_configs.get("shf_params")
        if isinstance(merged_configs.get("shf_params"), dict)
        else {}
    )
    litho_cfg = (
        merged_configs.get("litho_params")
        if isinstance(merged_configs.get("litho_params"), dict)
        else {}
    )
    raw_fluid_type = (
        str(
            merged_configs.get("fluid_type")
            or shf_cfg.get("fluid_type")
            or litho_cfg.get("hc_fluid_type")
            or merged_configs.get("hc_fluid_type")
            or ""
        )
        .strip()
        .lower()
    )

    # Gather & analyze Formation Pressure Test (FPT) data for Section 6.3 & SHF density reconciliation (GAP-13)
    fpt_summary, raw_fpt_points = _gather_and_analyze_fpt_data(
        project_id=pid,
        wells_inventory=wells_inventory,
        merged_configs=merged_configs,
        fluid_contacts_rows=fluid_contacts_rows,
        target_zones=resolved_target_zones,
        fwl_val=fwl_val,
        fwl_is_committed=not str(fwl_basis_str).startswith("Inferred"),
    )
    fitted_dens = fpt_summary.get("fitted_densities", {})
    water_fit = fitted_dens.get("WATER")
    gas_fit = fitted_dens.get("GAS")
    oil_fit = fitted_dens.get("OIL")

    contact_types_seen = {r["contact_type"] for r in fluid_contacts_rows}
    has_gas_contacts = bool({"GUT", "GDT", "GWC"} & contact_types_seen) or (
        bool(
            gas_fit
            and gas_fit.get("r_squared", 0.0) >= 0.85
            and gas_fit.get("n_points", 0) >= 2
        )
    )
    has_oil_contacts = bool({"OUT", "ODT", "OWC"} & contact_types_seen) or (
        bool(
            oil_fit
            and oil_fit.get("r_squared", 0.0) >= 0.85
            and oil_fit.get("n_points", 0) >= 2
        )
    )

    raw_rho_hc = (
        merged_configs.get("rho_hc") or shf_cfg.get("ghc") or litho_cfg.get("rho_hc")
    )
    rho_hc_cand = _safe_float(raw_rho_hc, None)

    if raw_fluid_type in ("gas", "dry_gas", "wet_gas", "condensate"):
        res_fluid = "gas"
    elif raw_fluid_type in ("oil", "black_oil", "heavy_oil", "volatile_oil"):
        res_fluid = "oil"
    elif has_gas_contacts and not has_oil_contacts:
        res_fluid = "gas"
    elif rho_hc_cand is not None and rho_hc_cand < 0.45:
        res_fluid = "gas"
    else:
        res_fluid = (
            "oil" if has_oil_contacts else ("gas" if has_gas_contacts else "oil")
        )

    # Measured FPT Formation Water Gradient reconciliation
    if (
        water_fit
        and water_fit.get("r_squared", 0.0) >= 0.90
        and water_fit.get("n_points", 0) >= 3
    ):
        gw_val = water_fit["density_gcc"]
        gw_basis = f"Measured FPT Formation Water Gradient ({water_fit['density_gcc']:.3f} g/cc, R²={water_fit['r_squared']:.2f})"
    else:
        gw_val = _safe_float(
            shf_cfg.get("gw")
            or merged_configs.get("rho_w")
            or merged_configs.get("gw"),
            1.05,
        )
        gw_basis = "Configured / Regional Formation Water Density"

    # Measured FPT Hydrocarbon Gradient reconciliation
    if res_fluid == "gas":
        if (
            gas_fit
            and gas_fit.get("r_squared", 0.0) >= 0.90
            and gas_fit.get("n_points", 0) >= 3
        ):
            ghc_val = gas_fit["density_gcc"]
            ghc_basis = f"Measured FPT Gas Gradient ({gas_fit['density_gcc']:.3f} g/cc, R²={gas_fit['r_squared']:.2f})"
        elif rho_hc_cand is not None and rho_hc_cand < 0.45:
            ghc_val = round(rho_hc_cand, 3)
            ghc_basis = "Configured Gas Density"
        else:
            ghc_val = 0.22
            ghc_basis = "Default Dry/Wet Gas Reservoir Density (No PVT/FPT Override)"
    else:
        if (
            oil_fit
            and oil_fit.get("r_squared", 0.0) >= 0.90
            and oil_fit.get("n_points", 0) >= 3
        ):
            ghc_val = oil_fit["density_gcc"]
            ghc_basis = f"Measured FPT Oil Gradient ({oil_fit['density_gcc']:.3f} g/cc, R²={oil_fit['r_squared']:.2f})"
        else:
            ghc_val = round(rho_hc_cand if rho_hc_cand is not None else 0.80, 3)
            ghc_basis = "Configured Oil Density"
    delta_rho = round(gw_val - ghc_val, 3)

    # Re-evaluate SHF curve using resolved FWL, phase-aware delta_rho (GAP-07) and the workbench-saved
    # SCAL Leverett-J or Log-Calibrated Pseudo-J fits (supporting both leverett_pc and height formulations,
    # per_rt and global fit scopes, and phie_swe / phit_swt pairs).
    shf_rmse: Optional[float] = None
    shf_bias: Optional[float] = None
    shf_fit_rows: List[Dict[str, Any]] = []
    shf_fit_source = ""
    shf_n_compared = 0
    saved_shf_sub = (
        saved_shf_params.get("shfParams")
        if isinstance(saved_shf_params.get("shfParams"), dict)
        else {}
    )
    req_shf_sub = (
        requested_model.get("shf_params")
        if isinstance(requested_model.get("shf_params"), dict)
        else {}
    )
    saved_fits_blob = (
        saved_shf_params.get("fits")
        or req_shf_sub.get("fits")
        or requested_model.get("shf_saved_fits")
    )
    saved_fits: Dict[str, Dict[str, Any]] = {}
    saved_fit_model = "leverett_j"
    saved_j_sat_mode = "swn"
    shf_calibration_source = (
        str(
            (
                saved_fits_blob.get("calibration_source")
                if isinstance(saved_fits_blob, dict)
                else None
            )
            or req_shf_sub.get(
                "calibrationSource", req_shf_sub.get("calibration_source")
            )
            or saved_shf_sub.get(
                "calibrationSource", saved_shf_sub.get("calibration_source")
            )
            or "scal"
        )
        .strip()
        .lower()
    )
    if shf_calibration_source not in ("scal", "pseudo_j"):
        shf_calibration_source = "scal"
    shf_pseudo_j_form = (
        str(
            (
                saved_fits_blob.get("pseudo_j_form")
                if isinstance(saved_fits_blob, dict)
                else None
            )
            or req_shf_sub.get("pseudoJForm", req_shf_sub.get("pseudo_j_form"))
            or saved_shf_sub.get("pseudoJForm", saved_shf_sub.get("pseudo_j_form"))
            or "leverett_pc"
        )
        .strip()
        .lower()
    )
    if shf_pseudo_j_form not in ("leverett_pc", "height"):
        shf_pseudo_j_form = "leverett_pc"
    saved_shf_pair_raw = (
        str(
            (
                saved_fits_blob.get("pseudo_j_pair")
                if isinstance(saved_fits_blob, dict)
                else None
            )
            or saved_shf_sub.get("pseudoJPair", saved_shf_sub.get("pseudo_j_pair"))
            or ""
        )
        .strip()
        .lower()
    )
    if (
        saved_shf_pair_raw in ("phie_swe", "phit_swt")
        and saved_shf_pair_raw != basis_contract.pseudo_j_pair
    ):
        anomaly_flags.append(
            {
                "severity": "WARNING",
                "category": "Basis Contract",
                "target": "Saturation-Height Function (SHF)",
                "message": (
                    f"Saved Pseudo-J SHF fit used {saved_shf_pair_raw.upper()}, which differs from the active "
                    f"project SSOT basis ({basis_contract.display_label}). Re-run SHF under {basis_contract.pseudo_j_pair.upper()}."
                ),
            }
        )
    shf_pseudo_j_pair = (
        str(
            req_shf_sub.get("pseudoJPair", req_shf_sub.get("pseudo_j_pair"))
            or basis_contract.pseudo_j_pair
        )
        .strip()
        .lower()
    )
    if shf_pseudo_j_pair not in ("phie_swe", "phit_swt"):
        shf_pseudo_j_pair = basis_contract.pseudo_j_pair
    shf_fit_scope = (
        str(
            (
                saved_fits_blob.get("fit_scope")
                if isinstance(saved_fits_blob, dict)
                else None
            )
            or req_shf_sub.get("fitScope", req_shf_sub.get("fit_scope"))
            or saved_shf_sub.get("fitScope", saved_shf_sub.get("fit_scope"))
            or "per_rt"
        )
        .strip()
        .lower()
    )
    if shf_fit_scope not in ("per_rt", "global"):
        shf_fit_scope = "per_rt"
    shf_swirr_source = (
        str(
            req_shf_sub.get("swirrSource", req_shf_sub.get("swirr_source"))
            or saved_shf_sub.get("swirrSource", saved_shf_sub.get("swirr_source"))
            or "poro_perm"
        )
        .strip()
        .lower()
    )
    used_swn_fits = True
    if isinstance(saved_fits_blob, dict):
        saved_fit_model = (
            str(saved_fits_blob.get("model") or "leverett_j").strip().lower()
        )
        saved_j_sat_mode = (
            str(
                saved_fits_blob.get("j_sat_mode")
                or saved_shf_sub.get("jSatMode")
                or "swn"
            )
            .strip()
            .lower()
        )
        # Prefer fits_swn when available; if only Sw-domain fits exist (j_sat_mode == 'sw'
        # without fits_swn), evaluate directly in Sw domain with swirr = 0.0 to avoid double-shifting.
        if isinstance(saved_fits_blob.get("fits_swn"), dict):
            inner = saved_fits_blob.get("fits_swn")
            used_swn_fits = True
        else:
            inner = saved_fits_blob.get("fits")
            used_swn_fits = saved_j_sat_mode != "sw"
        if isinstance(inner, dict):
            for k, v in inner.items():
                if (
                    isinstance(v, dict)
                    and v.get("a") is not None
                    and v.get("b") is not None
                ):
                    saved_fits[str(k)] = v

    use_saved_fits = bool(saved_fits) and saved_fit_model in ("leverett_j", "pseudo_j")
    shf_entry_label = (
        saved_shf_entry.get("label", "project")
        if isinstance(saved_shf_entry, dict)
        else "request"
    )
    if use_saved_fits:
        cal_tag = (
            f"Pseudo-J ({'Height h√(K/φ)' if shf_pseudo_j_form == 'height' else 'Leverett Pc'}, {shf_pseudo_j_pair.upper()})"
            if shf_calibration_source == "pseudo_j"
            else "Reservoir-Rebased SCAL Leverett-J"
        )
        scope_tag = "Global Fit" if shf_fit_scope == "global" else "Per-RT Fit"
        shf_fit_source = f"saved workbench {cal_tag} [{scope_tag}] ({shf_entry_label})"
        if not used_swn_fits:
            shf_fit_source += " [Sw-domain fit]"
    elif saved_fits:
        shf_fit_source = (
            f"generic fallback J-function (saved fit uses '{saved_fit_model}', "
            "which the report does not evaluate)"
        )
    else:
        shf_fit_source = "generic fallback J-function (no saved SHF fit found)"

    # Load SCAL lab IFT/theta overrides from saved swirr-corr module if present
    saved_swirr_entry = _load_saved_project_module_entry(
        pid, "swirr-corr", resolved_target_zones
    )
    saved_swirr_params = (
        saved_swirr_entry.get("params") if isinstance(saved_swirr_entry, dict) else None
    ) or {}
    scal_fluid_lab_overrides = (
        saved_swirr_params.get("scalFluidLabOverrides")
        if isinstance(saved_swirr_params.get("scalFluidLabOverrides"), dict)
        else {}
    )

    d_col = "TVDSS"
    shf_perm_col = "PERM_TRANS"
    shf_phi_col = "PHIE"
    shf_sat_col = "SWT"
    if not full_df.empty:
        # TVDSS or TVD are required for height-above-FWL; MD fallback is explicitly flagged.
        depth_is_md_fallback = False
        if "TVDSS" in full_df.columns:
            d_col = "TVDSS"
        elif "TVD" in full_df.columns:
            d_col = "TVD"
        else:
            d_col = "DEPTH"
            depth_is_md_fallback = True

        # Choose porosity & saturation pair matching Pseudo-J / SHF calibration pair
        # The pair is exact (PHIT/SWT or PHIE/SWE); a missing curve is flagged, never swapped for the other basis.
        if shf_calibration_source == "pseudo_j":
            shf_pair_phi, shf_pair_sat = (
                ("PHIT", "SWT") if shf_pseudo_j_pair == "phit_swt" else ("PHIE", "SWE")
            )
        else:
            shf_pair_phi, shf_pair_sat = sat_phi_name, sat_sw_name
        phi_col = (
            shf_pair_phi
            if shf_pair_phi in full_df.columns
            and pd.to_numeric(full_df[shf_pair_phi], errors="coerce").notna().any()
            else None
        )
        sat_col = (
            shf_pair_sat
            if shf_pair_sat in full_df.columns
            and pd.to_numeric(full_df[shf_pair_sat], errors="coerce").notna().any()
            else None
        )
        if phi_col is None or sat_col is None:
            anomaly_flags.append(
                {
                    "category": "SHF Basis Curves Missing",
                    "target": "Saturation Height (Section 7)",
                    "message": (
                        f"SHF reconciliation requires {shf_pair_phi}/{shf_pair_sat} but "
                        f"{', '.join(c for c, v in ((shf_pair_phi, phi_col), (shf_pair_sat, sat_col)) if v is None)} "
                        "is missing or empty; no other curve was substituted."
                    ),
                    "mitigation": "Run and save the Porosity and Saturation steps, then regenerate the report.",
                }
            )

        # CRITICAL FIX: Never select sparse core plug CPERM for continuous log SHF evaluation.
        # Prefer core-calibrated PERM_TRANS / PERM_TRANSFORM, falling back to continuous log PERM.
        pt_shf_s, pt_shf_col = _resolve_perm_trans_series(full_df)
        if pt_shf_s is not None and pt_shf_col is not None:
            k_col = pt_shf_col
        elif (
            "PERM" in full_df.columns
            and pd.to_numeric(full_df["PERM"], errors="coerce").notna().any()
        ):
            k_col = "PERM"
        else:
            k_col = None

        shf_perm_col = k_col or "PERM_TRANS"
        shf_phi_col = phi_col or shf_pair_phi
        shf_sat_col = sat_col or shf_pair_sat

        if shf_calibration_source == "pseudo_j" and k_col == "PERM":
            anomaly_flags.append(
                {
                    "category": "Pseudo-J Permeability Circularity Risk",
                    "target": "SHF Evaluation (Section 7)",
                    "message": "Pseudo-J SHF was evaluated using log PERM because PERM_TRANS is absent; resistivity-derived PERM can introduce circularity with Sw.",
                    "mitigation": "Run and save Multi-Well Permeability Transform (PERM_TRANS) before Pseudo-J SHF calibration.",
                }
            )

        if phi_col and k_col and d_col in full_df.columns:
            try:
                from quick_pp.core_analysis import (
                    sw_shf_leverett_j,
                    sw_shf_pseudo_j,
                )

                d_arr = pd.to_numeric(full_df[d_col], errors="coerce").to_numpy(
                    dtype=float
                )
                phi_arr = pd.to_numeric(full_df[phi_col], errors="coerce").to_numpy(
                    dtype=float
                )
                phi_arr = np.where(phi_arr > 1.0, phi_arr / 100.0, phi_arr)
                k_arr = pd.to_numeric(full_df[k_col], errors="coerce").to_numpy(
                    dtype=float
                )
                ift_val = _safe_float(
                    merged_configs.get("ift_res", shf_cfg.get("ift", 30.0)), 30.0
                )
                theta_val = _safe_float(
                    merged_configs.get("theta_res", shf_cfg.get("theta", 30.0)), 30.0
                )
                a_arr = np.full(len(full_df), 0.22, dtype=float)
                b_arr = np.full(len(full_df), 0.50, dtype=float)
                swirr_arr = np.zeros(len(full_df), dtype=float)

                def _fit_swirr(fit_obj: Dict[str, Any]) -> float:
                    if not used_swn_fits:
                        # Sw-domain fit: fitted Swr (0.0 for legacy fits without it)
                        return float(fit_obj.get("swr") or 0.0)
                    return float(
                        fit_obj.get("swirr") or fit_obj.get("swirr_calc") or 0.0
                    )

                if use_saved_fits and shf_fit_scope == "global":
                    g_fit = (
                        saved_fits.get("global")
                        or saved_fits.get("1")
                        or next(iter(saved_fits.values()))
                    )
                    a_arr[:] = float(g_fit["a"])
                    b_arr[:] = float(g_fit["b"])
                    swirr_arr[:] = _fit_swirr(g_fit)
                elif use_saved_fits and "ROCK_FLAG" in full_df.columns:
                    rf_arr = pd.to_numeric(
                        full_df["ROCK_FLAG"], errors="coerce"
                    ).to_numpy(dtype=float)
                    for rf_key, fit in saved_fits.items():
                        try:
                            rf_int = int(rf_key)
                            a_fit, b_fit = float(fit["a"]), float(fit["b"])
                            swirr_fit = _fit_swirr(fit)
                        except (TypeError, ValueError, KeyError):
                            continue
                        m_rf = np.isfinite(rf_arr) & (rf_arr == rf_int)
                        a_arr[m_rf] = a_fit
                        b_arr[m_rf] = b_fit
                        swirr_arr[m_rf] = swirr_fit
                elif use_saved_fits:
                    first_fit = next(iter(saved_fits.values()))
                    a_arr[:] = float(first_fit["a"])
                    b_arr[:] = float(first_fit["b"])
                    swirr_arr[:] = _fit_swirr(first_fit)
                    shf_fit_source += (
                        " (single global pair; no ROCK_FLAG curve on data)"
                    )

                if depth_is_md_fallback:
                    shf_fit_source += " [WARNING: TVD/TVDSS absent — DEPTH (MD) used as height reference; SHF may be inaccurate in deviated wells]"
                    logger.warning(
                        "SHF recomputation: TVDSS/TVD not found in full_df; falling back to DEPTH (MD). SHF height-above-FWL will be wrong in deviated wells."
                    )

                if shf_calibration_source == "pseudo_j":
                    shf_calc = sw_shf_pseudo_j(
                        perm=k_arr,
                        poro=phi_arr,
                        depth=d_arr,
                        fwl=fwl_val,
                        a=a_arr,
                        b=b_arr,
                        gw=gw_val,
                        ghc=ghc_val,
                        ift=ift_val,
                        theta=theta_val,
                        swirr=swirr_arr,
                        unit="metric",
                        formulation=shf_pseudo_j_form,
                        clip=True,
                    )
                else:
                    shf_calc = sw_shf_leverett_j(
                        perm=k_arr,
                        phit=phi_arr,
                        depth=d_arr,
                        fwl=fwl_val,
                        ift=ift_val,
                        theta=theta_val,
                        gw=gw_val,
                        ghc=ghc_val,
                        a=a_arr,
                        b=b_arr,
                        swirr=swirr_arr,
                        unit="metric",
                        clip=True,
                    )
                full_df["SHF"] = shf_calc
            except Exception as exc:
                logger.debug(f"SHF recomputation skipped: {exc}")

        # Reconcile only inside active target zones and above FWL, on rows where both curves exist.
        if "SHF" in full_df.columns and shf_sat_col in full_df.columns:
            rec_df = full_df
            if "ZONES" in full_df.columns and target_zones_upper:
                rec_mask_z = (
                    full_df["ZONES"]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .isin(target_zones_upper)
                )
                if rec_mask_z.any():
                    rec_df = full_df[rec_mask_z]
            rec_depth = pd.to_numeric(
                rec_df[d_col] if d_col in rec_df.columns else rec_df["DEPTH"],
                errors="coerce",
            )
            sw_log = pd.to_numeric(rec_df[shf_sat_col], errors="coerce")
            sw_cap = pd.to_numeric(rec_df["SHF"], errors="coerce")
            rec_ok = (
                sw_log.notna()
                & sw_cap.notna()
                & rec_depth.notna()
                & (rec_depth < fwl_val)
            )
            diff = (sw_log[rec_ok] - sw_cap[rec_ok]).dropna()
            shf_n_compared = int(len(diff))
            if shf_n_compared >= 20:
                shf_rmse = round(float(np.sqrt(np.mean(diff**2))), 4)
                shf_bias = round(float(diff.mean()), 4)

        # Per-rock-type (or global) fit table: carry swirr, calibration point count, and log agreement.
        if use_saved_fits:
            rf_series = (
                pd.to_numeric(full_df["ROCK_FLAG"], errors="coerce")
                if "ROCK_FLAG" in full_df.columns
                else None
            )
            fit_items = (
                [
                    (
                        "Global",
                        saved_fits.get("global")
                        or saved_fits.get("1")
                        or next(iter(saved_fits.values())),
                    )
                ]
                if shf_fit_scope == "global"
                else [
                    (rf_key, saved_fits[rf_key])
                    for rf_key in sorted(
                        saved_fits, key=lambda k: (not str(k).isdigit(), str(k))
                    )
                ]
            )
            for rf_key, fit in fit_items:
                fit_swirr_v = (
                    round(float(fit.get("swirr") or fit.get("swirr_calc") or 0.0), 3)
                    if used_swn_fits
                    else round(float(fit.get("swr") or 0.0), 3)
                )
                row = {
                    "rock_flag": rf_key,
                    "a": round(float(fit["a"]), 4),
                    "b": round(float(fit["b"]), 4),
                    "swirr": fit_swirr_v,
                    "r2": round(float(fit["r2"]), 3)
                    if fit.get("r2") is not None
                    else None,
                    "rmse": round(float(fit["rmse"]), 3)
                    if fit.get("rmse") is not None
                    else None,
                    "n_scal": int(fit.get("count", 0) or 0),
                    "sw_iqr": round(float(fit["sw_iqr"]), 3)
                    if fit.get("sw_iqr") is not None
                    else None,
                    "n_log": None,
                    "log_rmse": None,
                }
                if "SHF" in full_df.columns and shf_sat_col in full_df.columns:
                    if rf_key == "Global":
                        m_c = (
                            pd.to_numeric(full_df[shf_sat_col], errors="coerce").notna()
                            & pd.to_numeric(full_df["SHF"], errors="coerce").notna()
                        )
                    elif rf_series is not None and str(rf_key).isdigit():
                        m_c = (
                            (rf_series == int(rf_key))
                            & pd.to_numeric(
                                full_df[shf_sat_col], errors="coerce"
                            ).notna()
                            & pd.to_numeric(full_df["SHF"], errors="coerce").notna()
                        )
                    else:
                        m_c = pd.Series(False, index=full_df.index)
                    if "ZONES" in full_df.columns and target_zones_upper:
                        m_c &= (
                            full_df["ZONES"]
                            .astype(str)
                            .str.strip()
                            .str.upper()
                            .isin(target_zones_upper)
                        )
                    d_c = (
                        pd.to_numeric(full_df[d_col], errors="coerce")
                        if d_col in full_df.columns
                        else None
                    )
                    if d_c is not None:
                        m_c &= d_c < fwl_val
                    if int(m_c.sum()) >= 10:
                        dd = (
                            pd.to_numeric(
                                full_df.loc[m_c, shf_sat_col], errors="coerce"
                            )
                            - pd.to_numeric(full_df.loc[m_c, "SHF"], errors="coerce")
                        ).dropna()
                        row["n_log"] = int(len(dd))
                        row["log_rmse"] = round(float(np.sqrt(np.mean(dd**2))), 3)
                shf_fit_rows.append(row)

    # Resolve active Lithology, Porosity, and Saturation models from config or evaluated curves
    raw_litho_key = (
        str(
            merged_configs.get("litho_model_key")
            or merged_configs.get("litho_model")
            or ""
        )
        .strip()
        .lower()
    )

    def _has_positive_col(col_name: str, threshold: float = 0.005) -> bool:
        if full_df.empty or col_name not in full_df.columns:
            return False
        s_num = pd.to_numeric(full_df[col_name], errors="coerce").dropna()
        return bool((s_num > threshold).any())

    resolved_litho_key = _resolve_report_litho_model_key(full_df, raw_litho_key)

    carb_cfg = (
        merged_configs.get("carbonate")
        if isinstance(merged_configs.get("carbonate"), dict)
        else {}
    )
    if resolved_litho_key == "carbonate":
        c_mod = str(carb_cfg.get("carbonate_model") or "double").strip().lower()
        c_type = str(carb_cfg.get("carbonate_type") or "limestone").strip().title()
        c_meth = str(carb_cfg.get("carbonate_method") or "neu_den").strip().lower()
        c_meth_lbl = (
            "Density–PEF (Linearized U = PEF·ρb)"
            if c_meth == "den_pef" and carb_cfg.get("carbonate_linearize_pef", True)
            else ("Density–PEF" if c_meth == "den_pef" else "Neutron–Density")
        )
        if c_mod == "single":
            litho_model_display = (
                f"Single-Mineral Carbonate ({c_type}–Clay, {c_meth_lbl})"
            )
        else:
            litho_model_display = (
                f"Double-Mineral Carbonate (Calcite–Dolomite–Clay, {c_meth_lbl})"
            )
    elif resolved_litho_key == "multi_mineral":
        cfg_mins = merged_configs.get("litho_minerals")
        if not cfg_mins or not isinstance(cfg_mins, list):
            cfg_mins = []
            for m_col, m_label in (
                ("VSAND", "Quartz"),
                ("VCALC", "Calcite"),
                ("VDOLO", "Dolomite"),
                ("VCLAY", "Shale"),
                ("VANHY", "Anhydrite"),
                ("VHALI", "Halite"),
            ):
                if _has_positive_col(m_col):
                    cfg_mins.append(m_label)
        min_str = (
            ", ".join(str(m).title() for m in cfg_mins)
            if cfg_mins
            else "Quartz, Calcite, Dolomite, Shale"
        )
        cfg_logs = merged_configs.get("litho_input_logs")
        log_str = (
            ", ".join(str(name).upper() for name in cfg_logs)
            if isinstance(cfg_logs, list) and cfg_logs
            else None
        )
        litho_model_display = f"Multi-Mineral Optimization Solver ({min_str})"
        if log_str:
            litho_model_display += f" — input logs: {log_str}"
    elif resolved_litho_key == "sand_shale":
        litho_model_display = (
            "Binary Sand-Shale Neutron-Density Crossplot Model (Vsh from N-D)"
        )
    elif resolved_litho_key == "vsh_gr":
        gamma_cfg = (
            merged_configs.get("gamma")
            if isinstance(merged_configs.get("gamma"), dict)
            else {}
        )
        tr_key = str(gamma_cfg.get("vsh_gr_transform") or "linear").strip().lower()
        bm_key = (
            str(gamma_cfg.get("vsh_gr_baseline_mode") or "constant").strip().lower()
        )
        tr_labels = {
            "linear": "Linear IGR",
            "larionov_tertiary": "Larionov (1969) Tertiary",
            "larionov_older": "Larionov (1969) Older Rocks",
            "clavier": "Clavier (1971)",
            "steiber": "Steiber (1970)",
            "density_ratio": "Density-Ratio Mass-to-Volume",
        }
        bm_labels = {
            "constant": "Constant Baselines",
            "top_bottom": "Top–Bottom Sloped Baselines",
            "intervals": "Interval / Zonal Baselines",
        }
        tr_disp = tr_labels.get(tr_key, tr_key)
        bm_disp = bm_labels.get(bm_key, bm_key)
        litho_model_display = f"Gamma Ray Shale Volume (Vsh,GR) — {tr_disp}, {bm_disp}"
    elif resolved_litho_key == "vsh_bulk":
        litho_model_display = "Bulk Shale from GR / CGR Density-Balance Model"
    else:
        litho_model_display = "Modified Kuttan Sand-Silt-Clay (SSC) Ternary Model"

    raw_poro_key = (
        str(
            merged_configs.get("porosity_method_key")
            or merged_configs.get("porosity_method")
            or "den"
        )
        .strip()
        .lower()
    )
    if resolved_litho_key == "vsh_bulk":
        poro_method_display = "Bulk Shale Density-Balance Porosity"
    elif raw_poro_key in ("neu_den", "neutron_density", "xplot"):
        poro_method_display = (
            "Neutron-Density Crossplot Total & Clay-Corrected Effective Porosity"
        )
    elif raw_poro_key in (
        "sonic_wyllie",
        "sonic_hunt_raymer",
        "avg_weighted",
        "avg_arithmetic",
        "avg_gaymard",
    ):
        poro_method_display = {
            "sonic_wyllie": "Wyllie Sonic Porosity",
            "sonic_hunt_raymer": "Hunt-Raymer Sonic Porosity",
            "avg_weighted": "Weighted Neutron-Density Porosity",
            "avg_arithmetic": "Arithmetic Neutron-Density Porosity",
            "avg_gaymard": "RMS (Gaymard/Gas) Neutron-Density Porosity",
        }[raw_poro_key]
    else:
        poro_method_display = "Clay-Corrected Matrix Density Total & Effective Porosity"

    raw_sw_key = (
        str(
            merged_configs.get("sw_model_key")
            or merged_configs.get("sw_model")
            or "archie"
        )
        .strip()
        .lower()
    )
    sw_model_display = {
        "archie": "Archie Clean-Sand Water Saturation Model",
        "waxman_smits": "Waxman-Smits Shaly-Sand Cation Exchange ($Q_v$) Model",
        "simandoux": "Simandoux Shaly-Sand Water Saturation Model",
        "indonesian": "Indonesian Shaly-Sand Water Saturation Model",
        "dual_water": "Dual-Water Shaly-Sand Water Saturation Model",
    }.get(raw_sw_key, "Archie Clean-Sand Water Saturation Model")

    perm_prov_cfg = (
        merged_configs.get("perm_provenance")
        if isinstance(merged_configs.get("perm_provenance"), dict)
        else {}
    )
    perm_params_cfg = (
        merged_configs.get("perm_params")
        if isinstance(merged_configs.get("perm_params"), dict)
        else {}
    )
    raw_perm_key = (
        str(
            merged_configs.get("perm_model_key")
            or perm_prov_cfg.get("method")
            or perm_params_cfg.get("method")
            or "choo"
        )
        .strip()
        .lower()
    )
    perm_model_display = {
        "choo": "Choo Sand-Silt-Clay Empirical Model",
        "kozeny_carman": "Kozeny-Carman Pore-Geometry Model",
        "timur": "Timur (1968) Porosity-Swirr Model",
        "tixier": "Tixier (1949) Porosity-Swirr Model",
        "coates": "Coates (1974) Free-Fluid Model",
        "morris_biggs": "Morris-Biggs (1967) Fluid-Specific Model",
    }.get(raw_perm_key, f"{raw_perm_key.title()} Empirical Permeability Model")
    perm_swirr_info_cfg = (
        perm_prov_cfg.get("swirr_info")
        if isinstance(perm_prov_cfg.get("swirr_info"), dict)
        else {}
    )

    dry_sand_pt = merged_configs.get("dry_sand_point")
    dry_clay_pt = merged_configs.get("dry_clay_point")
    fluid_pt = merged_configs.get("fluid_point")
    rho_ma_cfg = (
        _safe_float(dry_sand_pt[1], 2.65)
        if isinstance(dry_sand_pt, (list, tuple)) and len(dry_sand_pt) > 1
        else _safe_float(merged_configs.get("rho_ma"), 2.65)
    )
    nphi_clay_cfg = (
        _safe_float(dry_clay_pt[0], 0.33)
        if isinstance(dry_clay_pt, (list, tuple)) and len(dry_clay_pt) > 0
        else _safe_float(merged_configs.get("nphi_clay"), 0.33)
    )
    rho_clay_cfg = (
        _safe_float(dry_clay_pt[1], 2.70)
        if isinstance(dry_clay_pt, (list, tuple)) and len(dry_clay_pt) > 1
        else _safe_float(merged_configs.get("rho_clay"), 2.70)
    )
    rho_fl_cfg = (
        _safe_float(fluid_pt[1], 1.00)
        if isinstance(fluid_pt, (list, tuple)) and len(fluid_pt) > 1
        else _safe_float(merged_configs.get("rho_fl"), 1.00)
    )
    gr_clean_cfg = _safe_float(merged_configs.get("gr_clean"), 15.0)
    gr_clay_cfg = _safe_float(
        merged_configs.get("gr_clay", merged_configs.get("gr_shale")), 115.0
    )
    bh_treat_raw = str(merged_configs.get("badhole_treatment") or "vsh_gr").strip()
    bh_treat_labels = {
        "vsh_gr": "vsh_gr (GR Shale Fallback)",
        "reconstruct": "reconstruct (Bad-Hole RHOB Reconstruction via Multivariate/Gardner)",
        "interpolate": "interpolate (Depth-Linear Bad-Hole Interpolation)",
        "none": "none (Flag Only, Unmodified)",
        "ignore": "ignore (Bypass Bad-Hole Mitigation)",
    }
    bh_treat_display = bh_treat_labels.get(bh_treat_raw.lower(), bh_treat_raw)

    # Aggregate Field/Well Borehole Environmental Correction, P&T & Invasion Summary
    primary_env = resolved_envs[0] if resolved_envs else environment_from_config({}, {})
    req_env_cfg = (
        merged_configs.get("env_corr_params")
        if isinstance(merged_configs.get("env_corr_params"), dict)
        else {}
    )
    eff_tool_type = str(
        req_env_cfg.get("toolType")
        or req_env_cfg.get("tool_type")
        or merged_configs.get("tool_type")
        or "WL"
    ).upper()
    if eff_tool_type not in ("WL", "LWD"):
        eff_tool_type = "WL"
    eff_res_tool = str(
        req_env_cfg.get("resTool")
        or req_env_cfg.get("res_tool")
        or ("propagation" if eff_tool_type == "LWD" else "induction")
    ).lower()
    if eff_res_tool == "auto":
        eff_res_tool = "propagation" if eff_tool_type == "LWD" else "induction"

    tz_env_df = (
        full_df[
            full_df["ZONES"]
            .astype(str)
            .str.strip()
            .str.upper()
            .isin(target_zones_upper)
        ]
        if not full_df.empty and "ZONES" in full_df.columns and target_zones_upper
        else full_df
    )
    if tz_env_df.empty:
        tz_env_df = full_df

    env_corr_curve_table: List[Dict[str, Any]] = []
    if not tz_env_df.empty:
        reason_tz = (
            pd.to_numeric(tz_env_df["ENV_QC_REASON"], errors="coerce")
            .fillna(0)
            .astype(int)
            if "ENV_QC_REASON" in tz_env_df.columns
            else pd.Series(dtype=int)
        )
        for lg_k in _ENV_CURVE_ORDER:
            c_col = f"{lg_k}_ENV_CORR"
            st_col = f"{lg_k}_QC_STATUS"
            cf_col = f"{lg_k}_QC_CONF"
            sg_col = f"{lg_k}_SIGMA"
            dl_col = f"{lg_k}_CORR_DELTA"
            has_c = (
                c_col in tz_env_df.columns
                and pd.to_numeric(tz_env_df[c_col], errors="coerce").notna().any()
            )
            has_st = (
                st_col in tz_env_df.columns
                and pd.to_numeric(tz_env_df[st_col], errors="coerce").ge(0).any()
            )
            if not (has_c or has_st):
                continue
            if has_st:
                st_s = pd.to_numeric(tz_env_df[st_col], errors="coerce")
                valid_m = st_s >= 0
                nv = int(valid_m.sum())
                good_p = round(100.0 * float((st_s == 0).sum()) / max(nv, 1), 1)
                corr_p = round(100.0 * float((st_s == 1).sum()) / max(nv, 1), 1)
                unrel_p = round(100.0 * float((st_s == 2).sum()) / max(nv, 1), 1)
            else:
                corr_s = pd.to_numeric(tz_env_df[c_col], errors="coerce")
                valid_m = corr_s.notna()
                nv = int(valid_m.sum())
                good_p, corr_p, unrel_p = 0.0, 100.0, 0.0
            cf_mean = (
                round(
                    float(
                        pd.to_numeric(tz_env_df[cf_col], errors="coerce")[
                            valid_m
                        ].mean()
                    ),
                    3,
                )
                if cf_col in tz_env_df.columns and nv > 0
                else None
            )
            sg_mean = (
                round(
                    float(
                        pd.to_numeric(tz_env_df[sg_col], errors="coerce")[
                            valid_m
                        ].mean()
                    ),
                    4,
                )
                if sg_col in tz_env_df.columns and nv > 0
                else None
            )
            if dl_col in tz_env_df.columns:
                dl_s = pd.to_numeric(tz_env_df[dl_col], errors="coerce")[
                    valid_m
                ].dropna()
            elif has_c and lg_k in tz_env_df.columns:
                if lg_k == "RT":
                    dl_s = (
                        np.log10(
                            pd.to_numeric(tz_env_df[c_col], errors="coerce").clip(
                                lower=1e-3
                            )
                        )
                        - np.log10(
                            pd.to_numeric(tz_env_df[lg_k], errors="coerce").clip(
                                lower=1e-3
                            )
                        )
                    )[valid_m].dropna()
                else:
                    dl_s = (
                        pd.to_numeric(tz_env_df[c_col], errors="coerce")
                        - pd.to_numeric(tz_env_df[lg_k], errors="coerce")
                    )[valid_m].dropna()
            else:
                dl_s = pd.Series(dtype=float)
            dom_r = (
                _dominant_env_reason(reason_tz, valid_m)
                if not reason_tz.empty
                else "Clean"
            )
            env_corr_curve_table.append(
                {
                    "curve": lg_k,
                    "corr_curve": c_col,
                    "unit": _ENV_CURVE_UNITS.get(lg_k, ""),
                    "samples": nv,
                    "good_pct": good_p,
                    "corrected_pct": corr_p,
                    "unreliable_pct": unrel_p,
                    "mean_conf": cf_mean,
                    "mean_sigma": sg_mean,
                    "mean_delta": (
                        round(float(dl_s.mean()), 4) if not dl_s.empty else None
                    ),
                    "mean_abs_delta": (
                        round(float(dl_s.abs().mean()), 4) if not dl_s.empty else None
                    ),
                    "p95_abs_delta": (
                        round(float(dl_s.abs().quantile(0.95)), 4)
                        if not dl_s.empty
                        else None
                    ),
                    "dominant_reason": dom_r,
                }
            )

    env_temp_s = (
        pd.to_numeric(tz_env_df["ENV_TEMP_C"], errors="coerce").dropna()
        if not tz_env_df.empty and "ENV_TEMP_C" in tz_env_df.columns
        else pd.Series(dtype=float)
    )
    env_rm_s = (
        pd.to_numeric(tz_env_df["ENV_RM"], errors="coerce").dropna()
        if not tz_env_df.empty and "ENV_RM" in tz_env_df.columns
        else pd.Series(dtype=float)
    )
    env_rmf_s = (
        pd.to_numeric(tz_env_df["ENV_RMF"], errors="coerce").dropna()
        if not tz_env_df.empty and "ENV_RMF" in tz_env_df.columns
        else pd.Series(dtype=float)
    )
    env_rw_s = (
        pd.to_numeric(tz_env_df["ENV_RW"], errors="coerce").dropna()
        if not tz_env_df.empty and "ENV_RW" in tz_env_df.columns
        else pd.Series(dtype=float)
    )
    reason_all = (
        pd.to_numeric(tz_env_df["ENV_QC_REASON"], errors="coerce").fillna(0).astype(int)
        if not tz_env_df.empty and "ENV_QC_REASON" in tz_env_df.columns
        else pd.Series(dtype=int)
    )
    total_cycle_skips = (
        int(
            (
                (reason_all.to_numpy(dtype=int) & ENV_QC_REASON_BITS["CYCLE_SKIP"]) != 0
            ).sum()
        )
        if not reason_all.empty
        else sum(int(r.get("cycle_skips", 0)) for r in env_well_rows)
    )
    total_res_mismatch = (
        int(
            (
                (
                    reason_all.to_numpy(dtype=int)
                    & ENV_QC_REASON_BITS["RES_MUD_MISMATCH"]
                )
                != 0
            ).sum()
        )
        if not reason_all.empty
        else 0
    )
    total_barite_pef = (
        int(
            (
                (
                    reason_all.to_numpy(dtype=int)
                    & ENV_QC_REASON_BITS.get("BARITE_PEF_INVALID", 2048)
                )
                != 0
            ).sum()
        )
        if not reason_all.empty
        else 0
    )

    # Automated Borehole Env QC Assertions & Vendor Pre-Correction Detection
    env_qc_assertions: List[Dict[str, str]] = []
    vendor_corrected_detected: Dict[str, List[str]] = {}
    eff_skip_curves = list(
        req_env_cfg.get("skipCurves") or req_env_cfg.get("skip_curves") or []
    )
    if not tz_env_df.empty:
        try:
            from quick_pp.borehole_corrections import detect_vendor_corrected_curves

            vendor_corrected_detected = detect_vendor_corrected_curves(
                tz_env_df.columns
            )
        except Exception:
            vendor_corrected_detected = {}
        if len(env_corr_curve_table) > 0:
            try:
                from quick_pp.app.backend.services.workspace import (
                    _evaluate_env_qc_assertions,
                )

                env_qc_assertions = _evaluate_env_qc_assertions(
                    tz_env_df,
                    tz_env_df,
                    vendor_detected=vendor_corrected_detected,
                    skip_curves=eff_skip_curves,
                )
            except Exception as exc:
                logger.debug(f"Env QC assertions skipped: {exc}")

    # Automated Hydrocarbon Correction Summary & QC Assertions (crossplot / invaded_zone_standard / sxo_flushed_zone)
    _HC_METHOD_LABELS = {
        "crossplot": "Gaymard-Poupon Crossplot Projection",
        "invaded_zone_standard": "Invaded-Zone Standard (OBM/SBM/WBM + Segesman-Liu Excavation)",
        "sxo_flushed_zone": "Flushed-Zone Sxo Stripping (Direct 1 - Sxo)",
    }
    raw_hc_method = (
        str(
            merged_configs.get("hc_correction_method")
            or merged_configs.get("hcCorrectionMethod")
            or (
                "sxo_flushed_zone"
                if (
                    not tz_env_df.empty
                    and "SHC_INV" in tz_env_df.columns
                    and "VSH_GR" not in tz_env_df.columns
                )
                else "crossplot"
            )
        )
        .strip()
        .lower()
    )
    if raw_hc_method not in _HC_METHOD_LABELS:
        raw_hc_method = "crossplot"
    hc_shale_cut_val = _safe_float(
        merged_configs.get("hc_shale_cutoff", merged_configs.get("hcShaleCutoff")),
        0.50,
    )
    has_hc_curves = (
        not tz_env_df.empty
        and "NPHI_HC" in tz_env_df.columns
        and "RHOB_HC" in tz_env_df.columns
        and pd.to_numeric(tz_env_df["NPHI_HC"], errors="coerce").notna().any()
        and pd.to_numeric(tz_env_df["RHOB_HC"], errors="coerce").notna().any()
    )
    hc_qc_assertions: List[Dict[str, str]] = []
    hc_flagged_count = 0
    hc_flagged_pct = 0.0
    hc_mean_dnphi: Optional[float] = None
    hc_mean_drhob: Optional[float] = None
    hc_mean_dphit: Optional[float] = None
    hc_mean_shc_inv: Optional[float] = None
    hc_core_rmse_raw: Optional[float] = None
    hc_core_rmse_corr: Optional[float] = None
    hc_core_n: int = 0
    if has_hc_curves:
        nphi_pre = _select_conditioned_curve(
            tz_env_df, "NPHI", prefer_hc=False, weight_by_conf=False
        )
        rhob_pre = _select_conditioned_curve(
            tz_env_df, "RHOB", prefer_hc=False, weight_by_conf=False
        )
        nphi_hc_s = pd.to_numeric(tz_env_df["NPHI_HC"], errors="coerce")
        rhob_hc_s = pd.to_numeric(tz_env_df["RHOB_HC"], errors="coerce")
        hc_fl_s = (
            pd.to_numeric(tz_env_df["HC_FLAG"], errors="coerce").fillna(0.0)
            if "HC_FLAG" in tz_env_df.columns
            else ((nphi_hc_s - nphi_pre).abs() > 1e-3).astype(float)
        )
        shc_inv_s = (
            pd.to_numeric(tz_env_df["SHC_INV"], errors="coerce")
            if "SHC_INV" in tz_env_df.columns
            else None
        )
        vsh_gr_s = (
            pd.to_numeric(tz_env_df["VSH_GR"], errors="coerce")
            if "VSH_GR" in tz_env_df.columns
            else (
                pd.to_numeric(tz_env_df["_REPORT_VSHALE"], errors="coerce")
                if "_REPORT_VSHALE" in tz_env_df.columns
                else None
            )
        )
        valid_hc_base = (
            nphi_pre.notna() & rhob_pre.notna() & nphi_hc_s.notna() & rhob_hc_s.notna()
        )
        hc_fl_mask = valid_hc_base & (hc_fl_s >= 0.5)
        n_hc_base = int(valid_hc_base.sum())
        hc_flagged_count = int(hc_fl_mask.sum())
        hc_flagged_pct = (
            round(100.0 * hc_flagged_count / max(n_hc_base, 1), 1)
            if n_hc_base > 0
            else 0.0
        )
        if hc_flagged_count > 0:
            dn_f = (nphi_hc_s - nphi_pre)[hc_fl_mask].dropna()
            dr_f = (rhob_hc_s - rhob_pre)[hc_fl_mask].dropna()
            if not dn_f.empty:
                hc_mean_dnphi = round(float(dn_f.mean()), 4)
            if not dr_f.empty:
                hc_mean_drhob = round(float(dr_f.mean()), 4)
            # Approximate density-neutron porosity shift delta_PHIT
            rho_ma_hc = _safe_float(merged_configs.get("rho_ma"), 2.65)
            rho_fl_hc = _safe_float(merged_configs.get("rho_fl"), 1.0)
            denom_hc = max(rho_ma_hc - rho_fl_hc, 0.5)
            phid_pre = (rho_ma_hc - rhob_pre) / denom_hc
            phid_hc = (rho_ma_hc - rhob_hc_s) / denom_hc
            phit_pre_approx = 0.5 * (phid_pre + nphi_pre)
            phit_hc_approx = 0.5 * (phid_hc + nphi_hc_s)
            dp_f = (phit_hc_approx - phit_pre_approx)[hc_fl_mask].dropna()
            if not dp_f.empty:
                hc_mean_dphit = round(float(dp_f.mean()), 4)
            if shc_inv_s is not None:
                shc_f = shc_inv_s[hc_fl_mask].dropna()
                if not shc_f.empty:
                    hc_mean_shc_inv = round(float(shc_f.mean()), 3)
            # Core CPORE RMSE Raw vs HC-Corrected (when CPORE overlaps HC zone)
            if "CPORE" in tz_env_df.columns:
                cp_hc = pd.to_numeric(tz_env_df["CPORE"], errors="coerce")
                cp_hc = pd.Series(
                    np.where(cp_hc > 1.0, cp_hc / 100.0, cp_hc),
                    index=tz_env_df.index,
                )
                cm_hc = (
                    hc_fl_mask
                    & cp_hc.notna()
                    & (cp_hc > 0.005)
                    & (cp_hc < 0.48)
                    & phit_pre_approx.notna()
                    & phit_hc_approx.notna()
                )
                if int(cm_hc.sum()) < 3:
                    cm_hc = (
                        valid_hc_base
                        & cp_hc.notna()
                        & (cp_hc > 0.005)
                        & (cp_hc < 0.48)
                        & phit_pre_approx.notna()
                        & phit_hc_approx.notna()
                    )
                if int(cm_hc.sum()) >= 3:
                    hc_core_n = int(cm_hc.sum())
                    cp_v = cp_hc[cm_hc].to_numpy(dtype=float)
                    hc_core_rmse_raw = round(
                        float(
                            np.sqrt(
                                np.mean(
                                    (
                                        phit_pre_approx[cm_hc].to_numpy(dtype=float)
                                        - cp_v
                                    )
                                    ** 2
                                )
                            )
                        ),
                        4,
                    )
                    hc_core_rmse_corr = round(
                        float(
                            np.sqrt(
                                np.mean(
                                    (phit_hc_approx[cm_hc].to_numpy(dtype=float) - cp_v)
                                    ** 2
                                )
                            )
                        ),
                        4,
                    )
        try:
            from quick_pp.app.backend.services.workspace import (
                _evaluate_hc_qc_assertions,
            )

            hc_qc_assertions = _evaluate_hc_qc_assertions(
                nphi_raw=nphi_pre,
                rhob_raw=rhob_pre,
                nphi_hc=nphi_hc_s,
                rhob_hc=rhob_hc_s,
                hc_flag=hc_fl_s,
                shc_inv=shc_inv_s,
                vsh_gr=vsh_gr_s,
                correction_method=raw_hc_method,
            )
        except Exception as exc:
            logger.debug(f"HC QC assertions skipped: {exc}")

    hc_coal_skipped = 0
    hc_badhole_skipped = 0
    if has_hc_curves:
        if "COAL_FLAG" in tz_env_df.columns:
            hc_coal_skipped = int(
                (
                    pd.to_numeric(tz_env_df["COAL_FLAG"], errors="coerce").fillna(0.0)
                    >= 0.5
                ).sum()
            )
        bh_col_hc = (
            "BADHOLE"
            if "BADHOLE" in tz_env_df.columns
            else ("BAD_HOLE" if "BAD_HOLE" in tz_env_df.columns else None)
        )
        if bh_col_hc:
            hc_badhole_skipped = int(
                (
                    pd.to_numeric(tz_env_df[bh_col_hc], errors="coerce").fillna(0.0)
                    >= 0.5
                ).sum()
            )

    from quick_pp.qaqc import estimate_hc_hydrogen_index as _est_hi_hc

    _cfg_rho_hc = _safe_float(merged_configs.get("rho_hc"), 0.80)
    _cfg_hi_override = merged_configs.get("hi_hc_override")
    if _cfg_hi_override is None:
        _cfg_hi_override = merged_configs.get("hi_hc")
    _cfg_hi_hc = (
        _safe_float(_cfg_hi_override, 0.90)
        if _cfg_hi_override is not None
        else float(
            _est_hi_hc(
                _cfg_rho_hc,
                str(merged_configs.get("hc_fluid_type") or "auto"),
            )
        )
    )

    hc_corr_summary: Dict[str, Any] = {
        "applied": bool(has_hc_curves),
        "used_for_porosity": bool(
            merged_configs.get("use_hc_corrected", False) and has_hc_curves
        ),
        "method": raw_hc_method,
        "method_label": _HC_METHOD_LABELS.get(raw_hc_method, raw_hc_method),
        "shale_cutoff": round(hc_shale_cut_val, 2),
        "rho_hc": _cfg_rho_hc,
        "hi_hc": _cfg_hi_hc,
        "flagged_count": hc_flagged_count,
        "flagged_pct": hc_flagged_pct,
        "coal_skipped_count": hc_coal_skipped,
        "badhole_skipped_count": hc_badhole_skipped,
        "mean_dnphi": hc_mean_dnphi,
        "mean_drhob": hc_mean_drhob,
        "mean_dphit": hc_mean_dphit,
        "mean_shc_inv": hc_mean_shc_inv,
        "core_n": hc_core_n,
        "core_rmse_raw": hc_core_rmse_raw,
        "core_rmse_hc": hc_core_rmse_corr,
        "rho_fl_pre_hc_rerouted": bool(
            merged_configs.get("rho_fl_pre_hc_rerouted", False)
        ),
        "qc_assertions": hc_qc_assertions,
        "qc_pass_count": sum(1 for a in hc_qc_assertions if a.get("status") == "pass"),
        "qc_warn_count": sum(1 for a in hc_qc_assertions if a.get("status") == "warn"),
        "qc_fail_count": sum(1 for a in hc_qc_assertions if a.get("status") == "fail"),
    }

    # Bad-Hole RHOB Reconstruction QC Summary (Section 3 / Section 4)
    bh_rhob_cfg = (
        merged_configs.get("qaqc_badhole_rhob")
        if isinstance(merged_configs.get("qaqc_badhole_rhob"), dict)
        else {}
    )
    has_rhob_recon = (
        not tz_env_df.empty
        and "RHOB_DEN_CORR" in tz_env_df.columns
        and pd.to_numeric(tz_env_df["RHOB_DEN_CORR"], errors="coerce").notna().any()
    )
    badhole_rhob_summary: Dict[str, Any] = {"applied": False}
    if has_rhob_recon:
        r_raw_s = _select_conditioned_curve(
            tz_env_df, "RHOB", prefer_hc=False, weight_by_conf=False
        )
        r_cor_s = pd.to_numeric(tz_env_df["RHOB_DEN_CORR"], errors="coerce")
        r_syn_s = (
            pd.to_numeric(tz_env_df["RHOB_SYN"], errors="coerce")
            if "RHOB_SYN" in tz_env_df.columns
            else pd.Series(np.nan, index=tz_env_df.index)
        )
        den_fl_s = (
            pd.to_numeric(tz_env_df["DEN_CORR_FLAG"], errors="coerce").fillna(0.0)
            >= 0.5
            if "DEN_CORR_FLAG" in tz_env_df.columns
            else ((r_cor_s - r_raw_s).abs() > 1e-3)
        )
        bh_s = (
            pd.to_numeric(tz_env_df["BADHOLE"], errors="coerce").fillna(0.0) >= 0.5
            if "BADHOLE" in tz_env_df.columns
            else pd.Series(False, index=tz_env_df.index)
        )
        coal_s = (
            pd.to_numeric(tz_env_df["COAL_FLAG"], errors="coerce").fillna(0.0) >= 0.5
            if "COAL_FLAG" in tz_env_df.columns
            else pd.Series(False, index=tz_env_df.index)
        )
        gh_m = r_raw_s.notna() & r_syn_s.notna() & (~bh_s) & (~coal_s)
        gh_r2 = bh_rhob_cfg.get("good_hole_r2")
        gh_rmse = bh_rhob_cfg.get("good_hole_rmse")
        gh_bias = None
        if int(gh_m.sum()) >= 5:
            rx = r_raw_s[gh_m].to_numpy(dtype=float)
            ry = r_syn_s[gh_m].to_numpy(dtype=float)
            diff_r = ry - rx
            gh_rmse = round(float(np.sqrt(np.mean(diff_r**2))), 4)
            gh_bias = round(float(np.mean(diff_r)), 4)
            ss_t = float(np.sum((rx - np.mean(rx)) ** 2))
            if ss_t > 1e-12:
                gh_r2 = round(max(0.0, 1.0 - float(np.sum(diff_r**2)) / ss_t), 3)
        rec_cnt = int(den_fl_s.sum())
        mean_dr = (
            round(float((r_cor_s - r_raw_s)[den_fl_s].dropna().mean()), 4)
            if rec_cnt > 0 and (r_cor_s - r_raw_s)[den_fl_s].notna().any()
            else None
        )
        badhole_rhob_summary = {
            "applied": True,
            "method": str(
                bh_rhob_cfg.get("method_used")
                or bh_rhob_cfg.get("method")
                or merged_configs.get("badhole_rhob_method")
                or "auto"
            ),
            "include_nphi": bool(
                bh_rhob_cfg.get(
                    "include_nphi",
                    merged_configs.get("badhole_rhob_include_nphi", False),
                )
            ),
            "good_hole_r2": round(float(gh_r2), 3) if gh_r2 is not None else None,
            "good_hole_rmse": round(float(gh_rmse), 4) if gh_rmse is not None else None,
            "good_hole_bias": gh_bias,
            "good_hole_n": int(gh_m.sum()),
            "reconstructed_count": rec_cnt,
            "coal_protected_count": int(coal_s.sum()),
            "mean_delta_rhob": mean_dr,
        }

    invasion_rollup: Dict[str, Any] = {}
    if invasion_well_rows:
        tot_inv_s = max(sum(r["samples"] for r in invasion_well_rows), 1)
        di_vals = [
            r["median_di_in"]
            for r in invasion_well_rows
            if r.get("median_di_in") is not None
        ]
        p90_di_vals = [
            r["p90_di_in"] for r in invasion_well_rows if r.get("p90_di_in") is not None
        ]
        invasion_rollup = {
            "invaded_pct": round(
                sum(r["invaded_pct"] * r["samples"] for r in invasion_well_rows)
                / tot_inv_s,
                1,
            ),
            "water_like_pct": round(
                sum(r["water_like_pct"] * r["samples"] for r in invasion_well_rows)
                / tot_inv_s,
                1,
            ),
            "hc_like_pct": round(
                sum(r["hc_like_pct"] * r["samples"] for r in invasion_well_rows)
                / tot_inv_s,
                1,
            ),
            "anomalous_pct": round(
                sum(r["anomalous_pct"] * r["samples"] for r in invasion_well_rows)
                / tot_inv_s,
                1,
            ),
            "tight_pct": round(
                sum(r["tight_pct"] * r["samples"] for r in invasion_well_rows)
                / tot_inv_s,
                1,
            ),
            "median_di_in": round(float(np.median(di_vals)), 1) if di_vals else None,
            "p90_di_in": round(float(max(p90_di_vals)), 1) if p90_di_vals else None,
        }

    all_mud_types = sorted(
        {r["mud_type"] for r in hole_sections_rows if r.get("mud_type")}
        | {e.default_mud_type for e in resolved_envs}
    )
    any_env_applied = len(env_corr_curve_table) > 0 or any(
        r.get("has_env_corr") for r in qaqc_table
    )
    curve_confs = [
        float(r["mean_conf"])
        for r in env_corr_curve_table
        if r.get("mean_conf") is not None
    ]
    curve_unrels = [float(r["unreliable_pct"]) for r in env_corr_curve_table]
    bht_calibrated = any(bool(e.bht_records) for e in resolved_envs)

    env_corr_summary: Dict[str, Any] = {
        "any_applied": any_env_applied,
        "wells_applied": sum(1 for r in qaqc_table if r.get("has_env_corr")),
        "total_wells": len(qaqc_table),
        "tool_type": eff_tool_type,
        "res_tool": eff_res_tool,
        "mud_type": "/".join(all_mud_types)
        if all_mud_types
        else primary_env.default_mud_type,
        "mud_weight_ppg": round(float(primary_env.default_mud_weight_ppg), 2),
        "mud_salinity_ppm": int(round(float(primary_env.default_mud_salinity_ppm))),
        "formation_salinity_ppm": int(round(float(primary_env.formation_salinity_ppm))),
        "offshore": any(e.offshore for e in resolved_envs),
        "water_depth_m": round(
            max((e.water_depth_m for e in resolved_envs), default=0.0), 1
        ),
        "top_temp_c": round(float(primary_env.top_temp_c), 1),
        "gradient_c_per_km": round(float(primary_env.gradient_c_per_km), 1),
        "bht_calibrated": bht_calibrated,
        "hole_section_count": len(hole_sections_rows),
        "hole_sections_table": hole_sections_rows,
        "temp_min_c": (
            round(float(env_temp_s.min()), 1) if not env_temp_s.empty else None
        ),
        "temp_max_c": (
            round(float(env_temp_s.max()), 1) if not env_temp_s.empty else None
        ),
        "temp_median_c": (
            round(float(env_temp_s.median()), 1) if not env_temp_s.empty else None
        ),
        "median_rm": round(float(env_rm_s.median()), 4) if not env_rm_s.empty else None,
        "median_rmf": (
            round(float(env_rmf_s.median()), 4) if not env_rmf_s.empty else None
        ),
        "median_rw": round(float(env_rw_s.median()), 4) if not env_rw_s.empty else None,
        "mean_conf": round(float(np.mean(curve_confs)), 3) if curve_confs else None,
        "min_mean_conf": round(float(min(curve_confs)), 3) if curve_confs else None,
        "max_unreliable_pct": round(max(curve_unrels), 1) if curve_unrels else 0.0,
        "cycle_skip_count": total_cycle_skips,
        "res_mud_mismatch_count": total_res_mismatch,
        "barite_pef_invalid_count": total_barite_pef,
        "kcl_pct": (
            round(float(req_env_cfg.get("kclPct", req_env_cfg.get("kcl_pct"))), 2)
            if req_env_cfg.get("kclPct", req_env_cfg.get("kcl_pct")) is not None
            else None
        ),
        "barite": bool(
            req_env_cfg.get("barite")
            or any(r.get("barite") for r in hole_sections_rows)
        ),
        "nphi_matrix_from": str(
            req_env_cfg.get("nphiMatrixFrom", req_env_cfg.get("nphi_matrix_from", ""))
            or ""
        ),
        "nphi_matrix_to": str(
            req_env_cfg.get("nphiMatrixTo", req_env_cfg.get("nphi_matrix_to", "")) or ""
        ),
        "skip_curves": eff_skip_curves,
        "vendor_corrected_detected": vendor_corrected_detected,
        "qc_assertions": env_qc_assertions,
        "qc_pass_count": sum(1 for a in env_qc_assertions if a.get("status") == "pass"),
        "qc_warn_count": sum(1 for a in env_qc_assertions if a.get("status") == "warn"),
        "qc_fail_count": sum(1 for a in env_qc_assertions if a.get("status") == "fail"),
        "corrected_curves": [r["corr_curve"] for r in env_corr_curve_table],
        "curve_table": env_corr_curve_table,
        "well_table": env_well_rows,
        "has_invasion": len(invasion_well_rows) > 0,
        "invasion_table": invasion_well_rows,
        "invasion_rollup": invasion_rollup,
        "sigma_propagated": env_sigma_used,
        "assumptions": env_assumptions_seen[:8],
    }

    focal_da_well = None
    if depth_align_well_rows:
        focal_da_well = max(
            depth_align_well_rows,
            key=lambda r: (
                r["off_depth_count"],
                r["minor_count"],
                r["max_abs_shift_m"],
            ),
        )["well_name"]
    da_conditioned = sorted(
        {r["curve"] for r in depth_align_curve_rows if r.get("has_ori")}
    )
    depth_alignment_summary: Dict[str, Any] = {
        "evaluated": len(depth_align_curve_rows) > 0,
        "wells_evaluated": len(depth_align_well_rows),
        "total_wells": len(qaqc_table),
        "reference_curve": (
            depth_align_well_rows[0]["ref_curve"]
            if depth_align_well_rows
            else da_ref_curve
        ),
        "max_shift_m": da_max_shift_m,
        "window_size_m": da_win_size_m,
        "exclude_badhole": da_excl_bh,
        "total_curves": len(depth_align_curve_rows),
        "aligned_count": sum(
            1 for r in depth_align_curve_rows if r["status"] == "ALIGNED"
        ),
        "minor_count": sum(1 for r in depth_align_curve_rows if r["status"] == "MINOR"),
        "off_depth_count": sum(
            1 for r in depth_align_curve_rows if r["status"] == "OFF_DEPTH"
        ),
        "variable_drift_count": sum(
            1 for r in depth_align_curve_rows if r.get("variable_drift")
        ),
        "max_abs_shift_m": round(
            max(
                (float(r["max_abs_shift_m"]) for r in depth_align_well_rows),
                default=0.0,
            ),
            3,
        ),
        "conditioned_curves": da_conditioned,
        "focal_well": focal_da_well,
        "focal_report": (
            depth_align_reports_by_well.get(focal_da_well) if focal_da_well else None
        ),
        "well_table": depth_align_well_rows,
        "curve_table": depth_align_curve_rows,
    }

    cali_lim = _safe_float(
        req_env_cfg.get(
            "washoutThold",
            req_env_cfg.get("washout_thold", merged_configs.get("cali_threshold")),
        ),
        2.0,
    )
    drho_lim = _safe_float(merged_configs.get("drho_threshold"), 0.15)
    rhob_m = _safe_float(merged_configs.get("rhob_min"), 1.95)
    cali_deriv_lim = _safe_float(
        merged_configs.get(
            "cali_deriv_threshold",
            merged_configs.get("caliDerivThreshold"),
        ),
        0.0,
    )
    qc_input_flags_cfg = (
        requested_model.get("qc_input_flags")
        if isinstance(requested_model.get("qc_input_flags"), dict)
        else {}
    )
    bh_crit_parts = [
        f"CALI - BS > {cali_lim:.1f} in",
        f"|DRHO| > {drho_lim:.2f} g/cc",
        f"RHOB < {rhob_m:.2f} g/cc",
    ]
    if cali_deriv_lim > 0:
        bh_crit_parts.append(f"|dCALI/dz| > {cali_deriv_lim:.2f} in/m")
    qaqc_params = {
        "caliper_limit": cali_lim,
        "bitsize_in": _safe_float(
            merged_configs.get("bitsize_default", primary_env.default_bit_size_in), 8.5
        ),
        "drho_limit": drho_lim,
        "rhob_min": rhob_m,
        "cali_deriv_threshold": cali_deriv_lim,
        "badhole_treatment": bh_treat_display,
        "badhole_criteria_used": ", ".join(bh_crit_parts),
        "rho_hc": _cfg_rho_hc,
        "hi_hc": _cfg_hi_hc,
        "hc_applied": hc_corr_summary["applied"],
        "hc_method": hc_corr_summary["method"],
        "hc_method_label": hc_corr_summary["method_label"],
        "hc_flagged_pct": hc_corr_summary["flagged_pct"],
        "qc_input_flags": qc_input_flags_cfg,
        "norm_method": "Stratigraphic Zonal P10–P90 Quantile Alignment",
        "env_corr_applied": any_env_applied,
        "tool_type": eff_tool_type,
        "mud_type": env_corr_summary["mud_type"],
        "mud_weight_ppg": env_corr_summary["mud_weight_ppg"],
        "hole_section_count": len(hole_sections_rows),
        "offshore": env_corr_summary["offshore"],
        "water_depth_m": env_corr_summary["water_depth_m"],
        "top_temp_c": env_corr_summary["top_temp_c"],
        "gradient_c_per_km": env_corr_summary["gradient_c_per_km"],
    }
    dry_sand_pt = merged_configs.get("dry_sand_point") or (-0.02, 2.65)
    dry_clay_pt = merged_configs.get("dry_clay_point") or (
        round(nphi_clay_cfg, 2),
        round(rho_clay_cfg, 2),
    )
    dry_silt_pt = merged_configs.get("dry_silt_point")
    silt_angle_cfg = _safe_float(merged_configs.get("silt_line_angle"), 119.0)
    fluid_pt = merged_configs.get("fluid_point") or (1.0, 1.0)

    gamma_cfg = merged_configs.get("gamma") or {}
    gamma_src = (
        str(gamma_cfg.get("source") or gamma_cfg.get("gamma_source") or "")
        .strip()
        .lower()
    )
    if gamma_src in ("cgr", "derived_cgr") and gamma_cfg.get("gamma_clean") is not None:
        gr_clean_active = round(
            _safe_float(gamma_cfg.get("gamma_clean"), gr_clean_cfg), 1
        )
        gr_shale_active = round(
            _safe_float(gamma_cfg.get("gamma_shale"), gr_clay_cfg), 1
        )
    else:
        gr_clean_active = round(gr_clean_cfg, 1)
        gr_shale_active = round(gr_clay_cfg, 1)

    # Separate-Vug Porosity Summary (Carbonate Lucia-Conti / Wang-Lucia)
    vug_poro_summary: Dict[str, Any] = {"computed": False}
    if not tz_env_df.empty and "PHI_VUG" in tz_env_df.columns:
        pv_s = pd.to_numeric(tz_env_df["PHI_VUG"], errors="coerce").dropna()
        if not pv_s.empty:
            pt_vug = _col_series(tz_env_df, "PHIT", np.nan)
            ps_vug = _col_series(tz_env_df, "PHIS", np.nan)
            vf_mask = (
                pt_vug.notna()
                & (pt_vug > 0.01)
                & pd.to_numeric(tz_env_df["PHI_VUG"], errors="coerce").notna()
            )
            vug_frac = (
                round(
                    float(
                        (
                            pd.to_numeric(tz_env_df["PHI_VUG"], errors="coerce")[
                                vf_mask
                            ]
                            / pt_vug[vf_mask]
                        )
                        .clip(0, 1)
                        .mean()
                    ),
                    3,
                )
                if int(vf_mask.sum()) >= 3
                else None
            )
            vug_poro_summary = {
                "computed": True,
                "model": str(merged_configs.get("vug_poro_model") or "base"),
                "alpha": _safe_float(merged_configs.get("vug_alpha"), 1.0),
                "p": _safe_float(merged_configs.get("vug_p"), 2.0),
                "mean_phi_vug": round(float(pv_s.mean()), 4),
                "p90_phi_vug": round(float(pv_s.quantile(0.90)), 4),
                "mean_phis": round(float(ps_vug.dropna().mean()), 4)
                if ps_vug.notna().any()
                else None,
                "mean_vug_fraction": vug_frac,
                "n_samples": int(len(pv_s)),
            }

    litho_params = {
        "model_key": resolved_litho_key,
        "model_name": litho_model_display,
        "rho_clay": round(rho_clay_cfg, 2),
        "nphi_clay": round(nphi_clay_cfg, 2),
        "gr_clean": gr_clean_active,
        "gr_shale": gr_shale_active,
        "dry_sand_point": dry_sand_pt,
        "dry_clay_point": dry_clay_pt,
        "dry_silt_point": dry_silt_pt,
        "silt_line_angle": silt_angle_cfg,
        "fluid_point": fluid_pt,
        "bulk_shale": merged_configs.get("bulk_shale") or {},
        "carbonate": carb_cfg,
        "vug_poro": vug_poro_summary,
        "gamma": gamma_cfg,
    }
    scal_cfg = (
        merged_configs.get("scal_params")
        if isinstance(merged_configs.get("scal_params"), dict)
        else {}
    )
    core_corr_active = bool(
        merged_configs.get("core_corrected")
        or scal_cfg.get("core_corrected")
        or ("CPORE_AMB" in full_df.columns)
        or ("CPORE_ORI" in full_df.columns)
        or ("CPERM_AIR" in full_df.columns)
        or ("CPERM_ORI" in full_df.columns)
    )
    ncs_val = _safe_float(
        merged_configs.get(
            "net_confining_stress", scal_cfg.get("net_confining_stress")
        ),
        3500.0,
    )
    pm_val = _safe_float(
        merged_configs.get("mean_pore_pressure", scal_cfg.get("mean_pore_pressure")),
        45.0,
    )
    core_litho_val = (
        str(
            merged_configs.get("core_lithology")
            or scal_cfg.get("core_lithology")
            or "sandstone"
        )
        .strip()
        .lower()
    )
    if core_litho_val == "carbonate":
        default_c_phi = 2.5e-6
        core_litho_label = "Carbonate (Stiff / Well-Cemented)"
    elif core_litho_val in ("friable_sandstone", "friable"):
        default_c_phi = 8.0e-6
        core_litho_label = "Friable Sandstone"
    else:
        default_c_phi = 4.5e-6
        core_litho_label = "Well-Consolidated Sandstone"
    c_phi_val = _safe_float(
        merged_configs.get("compaction_coeff", scal_cfg.get("compaction_coeff")),
        default_c_phi,
    )
    c_k_val = _safe_float(
        merged_configs.get(
            "perm_compaction_coeff", scal_cfg.get("perm_compaction_coeff")
        ),
        c_phi_val * 5.0,
    )
    klink_method_val = (
        str(
            merged_configs.get("klinkenberg_method")
            or scal_cfg.get("klinkenberg_method")
            or "jones"
        )
        .strip()
        .title()
    )

    core_shift_mode_raw = (
        str(merged_configs.get("core_shift_mode") or "affine").strip().lower()
    )
    core_shift_delta_val = _safe_float(merged_configs.get("core_shift_delta"), 0.0)
    core_stretch_val = _safe_float(merged_configs.get("core_stretch_factor"), 1.0)
    core_tie_pts = (
        merged_configs.get("core_tie_points")
        if isinstance(merged_configs.get("core_tie_points"), list)
        else []
    )
    core_shift_active = bool(
        merged_configs.get("core_shift_applied")
        or abs(core_shift_delta_val) > 1e-4
        or abs(core_stretch_val - 1.0) > 1e-4
        or len(core_tie_pts) > 0
        or ("CPORE_UNSHIFTED" in full_df.columns)
        or ("CPERM_UNSHIFTED" in full_df.columns)
    )
    core_shift_mode_label = (
        f"Piecewise Tie-Point Table ({len(core_tie_pts)} ties)"
        if core_shift_mode_raw == "tie-points" and len(core_tie_pts) > 0
        else "Affine Shift & Stretch"
    )
    core_shift_mean_val = _safe_float(
        merged_configs.get("core_shift_mean_m"), core_shift_delta_val
    )
    core_shift_min_val = _safe_float(
        merged_configs.get("core_shift_min_m"), core_shift_delta_val
    )
    core_shift_max_val = _safe_float(
        merged_configs.get("core_shift_max_m"), core_shift_delta_val
    )
    core_pivot_val = merged_configs.get("core_pivot_depth")

    poro_params = {
        "method_key": raw_poro_key,
        "method_name": poro_method_display,
        "sonic_fluid_dt": merged_configs.get("sonic_fluid_dt"),
        "use_hc_corrected": bool(merged_configs.get("use_hc_corrected", False)),
        "rho_ma": round(rho_ma_cfg, 2),
        "rhoma_mean": rhoma_mean,
        "rhoma_std": rhoma_std,
        "rhoma_count": rhoma_count,
        "rho_fl": round(rho_fl_cfg, 2),
        "core_ref": f"{rho_ma_cfg:.2f} g/cc Matrix (Measured RCA mean = {rhoma_mean:.2f} g/cc)",
        "core_poro_curve": core_poro_curve,
        "core_r2": core_r2,
        "core_ccc": core_ccc,
        "core_pearson_r": core_pearson_r,
        "core_rmse": core_rmse,
        "core_mae": core_mae,
        "core_bias": core_bias,
        "core_within_2pu_pct": core_within_2pu_pct,
        "core_phie_stats": core_poro_phie_stats,
        "core_phit_stats": core_poro_phit_stats,
        "core_count": valid_cal_core_count,
        "total_core_count": total_core_plugs_loaded,
        "core_perm_curve": core_perm_curve,
        "core_perm_is_transform": core_perm_is_transform,
        "core_perm_count": valid_cal_perm_count,
        "core_perm_r2": core_perm_r2,
        "core_perm_ccc": core_perm_ccc,
        "core_perm_pearson_r": core_perm_pearson_r,
        "core_perm_log_rmse": core_perm_log_rmse,
        "core_perm_bias_dec": core_perm_bias_dec,
        "core_perm_factor_err": core_perm_factor_err,
        "core_perm_within_half_dec_pct": core_perm_within_half_dec_pct,
        "core_perm_trans_stats": core_perm_trans_stats,
        "core_perm_log_stats": core_perm_log_stats,
        "perm_source": req_perm_source,
        "perm_model_key": raw_perm_key,
        "perm_model_display": perm_model_display,
        "perm_swirr_mode": (
            perm_swirr_info_cfg.get("mode_used") or perm_params_cfg.get("swirr_mode")
        ),
        "perm_swirr_curve": (
            perm_swirr_info_cfg.get("curve_used") or perm_params_cfg.get("swirr_curve")
        ),
        "perm_swirr_circularity_risk": bool(
            perm_swirr_info_cfg.get("circularity_risk", False)
        ),
        "perm_provenance": perm_prov_cfg or None,
        "core_shift_applied": core_shift_active,
        "core_shift_mode": core_shift_mode_raw,
        "core_shift_mode_label": core_shift_mode_label,
        "core_shift_delta": round(core_shift_delta_val, 3),
        "core_stretch_factor": round(core_stretch_val, 4),
        "core_pivot_depth": (
            round(float(core_pivot_val), 2)
            if isinstance(core_pivot_val, (int, float))
            else None
        ),
        "core_tie_points": core_tie_pts,
        "core_shift_mean_m": round(core_shift_mean_val, 3),
        "core_shift_min_m": round(core_shift_min_val, 3),
        "core_shift_max_m": round(core_shift_max_val, 3),
        "core_corrected": core_corr_active,
        "core_lithology": core_litho_label,
        "net_confining_stress": round(ncs_val, 0),
        "use_log_stress_profile": bool(
            merged_configs.get(
                "use_log_stress_profile", scal_cfg.get("use_log_stress_profile", False)
            )
        ),
        "stress_tvd_curve": str(
            merged_configs.get("stress_tvd_curve")
            or scal_cfg.get("stress_tvd_curve")
            or "TVD"
        ),
        "mean_pore_pressure": round(pm_val, 1),
        "compaction_coeff": c_phi_val,
        "perm_compaction_coeff": c_k_val,
        "klinkenberg_method": klink_method_val,
        "core_poro_amb_mean": merged_configs.get(
            "core_poro_amb_mean", scal_cfg.get("core_poro_amb_mean")
        ),
        "core_poro_res_mean": merged_configs.get(
            "core_poro_res_mean", scal_cfg.get("core_poro_res_mean")
        ),
        "core_perm_air_mean": merged_configs.get(
            "core_perm_air_mean", scal_cfg.get("core_perm_air_mean")
        ),
        "core_perm_liq_mean": merged_configs.get(
            "core_perm_liq_mean", scal_cfg.get("core_perm_liq_mean")
        ),
    }
    sw_cfg = (
        merged_configs.get("sw_params")
        if isinstance(merged_configs.get("sw_params"), dict)
        else {}
    )
    raw_temp = (
        sw_cfg.get("temp")
        or merged_configs.get("formation_temp")
        or merged_configs.get("temp")
    )
    if raw_temp is not None:
        res_temp = round(float(raw_temp), 1)
        temp_basis = "Configured Formation Temperature"
    elif env_corr_summary.get("temp_median_c") is not None:
        res_temp = float(env_corr_summary["temp_median_c"])
        temp_basis = (
            f"Borehole Environment Profile (`ENV_TEMP_C`, {env_corr_summary['gradient_c_per_km']:.1f} °C/km"
            + (
                f", offshore WD={env_corr_summary['water_depth_m']:.0f} m"
                if env_corr_summary["offshore"]
                else ""
            )
            + (", BHT-calibrated)" if env_corr_summary["bht_calibrated"] else ")")
        )
    elif primary_env.offshore or primary_env.explicit.get("temperature"):
        res_temp = round(float(primary_env.temperature_c(median_target_tvdss)), 1)
        temp_basis = (
            f"{'Offshore Seabed-Anchored' if primary_env.offshore else 'BHT-Calibrated'} "
            f"Geothermal Profile ({primary_env.gradient_c_per_km:.1f} °C/km @ {median_target_tvdss:.0f} m TVDss)"
        )
    else:
        surf_temp = _safe_float(merged_configs.get("surface_temp"), 15.0)
        temp_grad = _safe_float(
            merged_configs.get("temp_grad")
            or merged_configs.get("saturation_temp_grad"),
            3.0,
        )
        res_temp = round(surf_temp + temp_grad * (median_target_tvdss / 100.0), 1)
        temp_basis = f"Computed from Geothermal Gradient ({temp_grad:.1f} °C/100m @ {median_target_tvdss:.0f} m TVDss)"

    rw_val = round(_safe_float(merged_configs.get("rw_val"), 0.080), 3)
    from quick_pp.saturation import estimate_b_waxman_smits

    b_conductance = round(float(estimate_b_waxman_smits(res_temp, rw_val)), 2)

    qv_val = _safe_float(
        sw_cfg.get("qv")
        or merged_configs.get("qv")
        or (
            full_df["QV"].median()
            if ("QV" in full_df.columns and full_df["QV"].notna().any())
            else 0.55
        ),
        0.55,
    )
    cec_val = _safe_float(sw_cfg.get("cec") or merged_configs.get("cec"), 12.0)
    phish_val = _safe_float(sw_cfg.get("phish") or merged_configs.get("phish"), 0.25)
    qv_method_raw = (
        str(sw_cfg.get("qv_method") or merged_configs.get("qv_method") or "qvn")
        .strip()
        .lower()
    )
    qv_method_labels = {
        "crossplot": "Crossplot-Calibrated BQv (Shaly-Sand Water Leg)",
        "cec": "Laboratory CEC (Direct Clay Fraction Conversion)",
        "qvn": "Juhasz Qvn Empirical Correlation",
    }
    qv_method = qv_method_labels.get(qv_method_raw, qv_method_raw)
    bqv_slope_val = sw_cfg.get("bqv_slope", merged_configs.get("bqv_slope"))
    bqv_ref_depth_val = sw_cfg.get("bqv_ref_depth", merged_configs.get("bqv_ref_depth"))
    bqv_interval_val = sw_cfg.get("bqv_interval", merged_configs.get("bqv_interval"))

    # Continuous Empirical Cementation Exponent m(phi) & M_CALC curve stats
    cont_m_model = (
        str(merged_configs.get("continuous_m_model") or "constant").strip().lower()
    )
    m_calc_s = (
        pd.to_numeric(tz_env_df["M_CALC"], errors="coerce").dropna()
        if not tz_env_df.empty and "M_CALC" in tz_env_df.columns
        else pd.Series(dtype=float)
    )
    cont_m_applied = bool(
        merged_configs.get("apply_continuous_m", False)
        or (cont_m_model not in ("", "constant", "none") and not m_calc_s.empty)
    )
    cont_m_labels = {
        "sethi": "Sethi (1979) Sandstone [a=1]",
        "humble": "Humble (Winsauer 1952) Sandstone",
        "tixier": "Tixier Sandstone [a=1]",
        "unconsolidated": "Unconsolidated Sandstone [a=1]",
        "byrnes_cluff": "Byrnes & Cluff (2009) Tight Gas Sandstone [a=1]",
        "borai": "Borai (1987) Low-Porosity Carbonate [a=1]",
        "shell": "Shell / Lucia (1983) Carbonate [a=1]",
        "shell_lucia": "Shell / Lucia (1983) Carbonate [a=1]",
        "nugent": "Nugent (1984) Vuggy Carbonate [PHIS/PHIT, a=1]",
        "lucia_vug": "Lucia (1983/2007) Separate-Vug Ratio [a=1]",
        "rasmus": "Rasmus (1983) Fractured Carbonate [PHIS/PHIT, a=1]",
        "curve": "External Continuous m(z) Log Curve",
    }

    swb_mode_key = str(merged_configs.get("sw_swb_mode") or "phie_phit").lower()
    rwb_mode_key = str(merged_configs.get("sw_rwb_mode") or "shale").lower()
    swb_mode_labels = {
        "phie_phit": "Depth-varying (1 − PHIE / PHIT)",
        "vsh_phish": "Depth-varying (VCLAY · PHIT_SH / PHIT)",
        "constant": "Constant Override",
    }
    rwb_mode_labels = {
        "shale": "Shale-Calibrated (PHIT_SH^m · Rsh / a)",
        "clavier_temp": "Clavier Temperature-Shifted Rwb(T)",
        "constant": "Constant Override",
    }
    swb_curve_s = (
        pd.to_numeric(tz_env_df["SWB"], errors="coerce").dropna()
        if not tz_env_df.empty and "SWB" in tz_env_df.columns
        else pd.Series(dtype=float)
    )
    rwb_curve_s = (
        pd.to_numeric(tz_env_df["RWB"], errors="coerce").dropna()
        if not tz_env_df.empty and "RWB" in tz_env_df.columns
        else pd.Series(dtype=float)
    )

    def _opt_pct(series: pd.Series, q: float, cfg_key: str, digits: int):
        if not series.empty:
            return round(float(series.quantile(q)), digits)
        v = merged_configs.get(cfg_key)
        return round(float(v), digits) if isinstance(v, (int, float)) else None

    fs_sal_meta = merged_configs.get("fluid_systems_salinity")
    fs_sal_systems: list[dict[str, Any]] = []
    if isinstance(fs_sal_meta, dict) and isinstance(fs_sal_meta.get("systems"), dict):
        for s_name, s_info in fs_sal_meta["systems"].items():
            if not isinstance(s_info, dict):
                continue
            fs_sal_systems.append(
                {
                    "name": str(s_name),
                    "salinity_ppm": s_info.get("value"),
                    "rw_ref": s_info.get("rw_ref"),
                    "rw_ref_temp_c": s_info.get("rw_ref_temp_c"),
                    "salinity_source": s_info.get("salinity_source"),
                    "rw_p50": s_info.get("rw_p50"),
                    "rows": s_info.get("rows"),
                }
            )

    ze_meta = merged_configs.get("zone_electrical")
    ze_zones: list[dict[str, Any]] = []
    if isinstance(ze_meta, dict) and isinstance(ze_meta.get("zones"), dict):
        for z_name, z_info in ze_meta["zones"].items():
            if not isinstance(z_info, dict):
                continue
            ze_zones.append(
                {
                    "zone_name": str(z_name),
                    "a": z_info.get("a"),
                    "m_mode": z_info.get("m_mode"),
                    "m": z_info.get("m"),
                    "m_p50": z_info.get("m_p50"),
                    "m_p10": z_info.get("m_p10"),
                    "m_p90": z_info.get("m_p90"),
                    "n": z_info.get("n"),
                    "m_source": z_info.get("m_source"),
                    "n_source": z_info.get("n_source"),
                    "exponent_basis": z_info.get("exponent_basis"),
                    "wettability": z_info.get("wettability"),
                    "rows": z_info.get("rows"),
                }
            )

    sw_params = {
        "model_key": raw_sw_key,
        "model_name": sw_model_display,
        "fwl": fwl_val,
        "fwl_basis": fwl_basis_str,
        "median_target_tvdss": median_target_tvdss,
        "salinity": int(_safe_float(merged_configs.get("water_salinity"), 35000.0)),
        "fluid_systems_salinity": fs_sal_systems,
        "zone_electrical": ze_zones,
        "temp_source": merged_configs.get("temp_source"),
        "rw": rw_val,
        "temp": res_temp,
        "temp_basis": temp_basis,
        "a": round(_safe_float(merged_configs.get("sw_a"), 1.0), 2),
        "m": round(_safe_float(merged_configs.get("sw_m"), 2.0), 2),
        "n": round(_safe_float(merged_configs.get("sw_n"), 2.0), 2),
        "continuous_m_applied": cont_m_applied,
        "continuous_m_model": cont_m_model,
        "continuous_m_label": cont_m_labels.get(cont_m_model, cont_m_model.title()),
        "m_calc_p10": round(float(m_calc_s.quantile(0.10)), 2)
        if not m_calc_s.empty
        else None,
        "m_calc_p50": round(float(m_calc_s.quantile(0.50)), 2)
        if not m_calc_s.empty
        else None,
        "m_calc_p90": round(float(m_calc_s.quantile(0.90)), 2)
        if not m_calc_s.empty
        else None,
        "b_conductance": b_conductance,
        "qv": round(qv_val, 3),
        "cec": round(cec_val, 1),
        "phish": round(phish_val, 3),
        "qv_method": qv_method,
        "qv_method_key": qv_method_raw,
        "bqv_slope": round(float(bqv_slope_val), 4)
        if isinstance(bqv_slope_val, (int, float))
        else None,
        "bqv_ref_depth": round(float(bqv_ref_depth_val), 1)
        if isinstance(bqv_ref_depth_val, (int, float))
        else None,
        "bqv_interval": bqv_interval_val,
        "fluid_typing_method": str(
            merged_configs.get("fluid_typing_method") or "neutron_density"
        ),
        "rsh": round(_safe_float(merged_configs.get("sw_rsh"), 2.0), 3),
        "swb_mode": swb_mode_key,
        "swb_mode_label": swb_mode_labels.get(swb_mode_key, swb_mode_key),
        "rwb_mode": rwb_mode_key,
        "rwb_mode_label": rwb_mode_labels.get(rwb_mode_key, rwb_mode_key),
        "swb": round(_safe_float(merged_configs.get("sw_swb"), 0.2), 3),
        "rwb": round(_safe_float(merged_configs.get("sw_rwb"), 0.1), 4),
        "swb_p10": _opt_pct(swb_curve_s, 0.10, "sw_swb_p10", 2),
        "swb_p50": _opt_pct(swb_curve_s, 0.50, "sw_swb_p50", 2),
        "swb_p90": _opt_pct(swb_curve_s, 0.90, "sw_swb_p90", 2),
        "rwb_p10": _opt_pct(rwb_curve_s, 0.10, "sw_rwb_p10", 3),
        "rwb_p50": _opt_pct(rwb_curve_s, 0.50, "sw_rwb_p50", 3),
        "rwb_p90": _opt_pct(rwb_curve_s, 0.90, "sw_rwb_p90", 3),
    }

    # Mud-Gas Chromatograph / Haworth & Pixler Fluid Typing Summary (Section 6.4)
    mud_gas_peaks_all: List[Dict[str, Any]] = []
    for w_meta in selected_wells_meta:
        wn_mg = str(w_meta.get("name") or "")
        for pk in w_meta.get("mud_gas_peaks") or []:
            if not isinstance(pk, dict):
                continue
            c1 = _safe_float(pk.get("c1"), 0.0)
            c2 = _safe_float(pk.get("c2"), 0.0)
            c3 = _safe_float(pk.get("c3"), 0.0)
            c4 = _safe_float(
                pk.get("c4"),
                _safe_float(pk.get("ic4"), 0.0) + _safe_float(pk.get("nc4"), 0.0),
            )
            c5 = _safe_float(
                pk.get("c5"),
                _safe_float(pk.get("ic5"), 0.0) + _safe_float(pk.get("nc5"), 0.0),
            )
            tot_c = c1 + c2 + c3 + c4 + c5
            wh_v = round(100.0 * (c2 + c3 + c4 + c5) / tot_c, 1) if tot_c > 0 else None
            bh_v = round((c1 + c2) / (c3 + c4 + c5), 2) if (c3 + c4 + c5) > 0 else None
            ch_v = round((c4 + c5) / c3, 2) if c3 > 0 else None
            c12_v = round(c1 / c2, 2) if c2 > 0 else None
            c13_v = round(c1 / c3, 2) if c3 > 0 else None
            if wh_v is None:
                diag_lbl = "Unclassified"
            elif wh_v < 0.5:
                diag_lbl = "Very Dry Gas"
            elif wh_v < 17.5:
                diag_lbl = (
                    "Gas / Condensate"
                    if (bh_v is not None and bh_v < wh_v)
                    else "Dry to Wet Gas"
                )
            elif wh_v <= 40.0:
                diag_lbl = "Oil"
            else:
                diag_lbl = "Residual / Heavy Oil"
            mud_gas_peaks_all.append(
                {
                    "well_name": wn_mg,
                    "depth": _safe_float(pk.get("depth"), 0.0),
                    "zone": str(pk.get("zone") or "—"),
                    "tgas": round(_safe_float(pk.get("tgas"), tot_c), 1),
                    "wh": wh_v,
                    "bh": bh_v,
                    "ch": ch_v,
                    "c1_c2": c12_v,
                    "c1_c3": c13_v,
                    "diagnosis": diag_lbl,
                }
            )
    has_mg_curves = (
        not tz_env_df.empty
        and "GAS_WH" in tz_env_df.columns
        and pd.to_numeric(tz_env_df["GAS_WH"], errors="coerce").notna().any()
    )
    has_obm_hs = any(
        str(hs.get("mud_type") or "").strip().upper() in ("OBM", "SBM")
        for hs in hole_sections_rows
    )
    mud_gas_summary: Dict[str, Any] = {"has_data": False}
    if has_mg_curves or mud_gas_peaks_all:
        wh_s = (
            pd.to_numeric(tz_env_df["GAS_WH"], errors="coerce").dropna()
            if has_mg_curves
            else pd.Series(dtype=float)
        )
        bh_s = (
            pd.to_numeric(tz_env_df["GAS_BH"], errors="coerce").dropna()
            if ("GAS_BH" in tz_env_df.columns and not tz_env_df.empty)
            else pd.Series(dtype=float)
        )
        ch_s = (
            pd.to_numeric(tz_env_df["GAS_CH"], errors="coerce").dropna()
            if ("GAS_CH" in tz_env_df.columns and not tz_env_df.empty)
            else pd.Series(dtype=float)
        )
        c12_s = (
            pd.to_numeric(tz_env_df["GAS_C1_C2"], errors="coerce").dropna()
            if ("GAS_C1_C2" in tz_env_df.columns and not tz_env_df.empty)
            else pd.Series(dtype=float)
        )
        c13_s = (
            pd.to_numeric(tz_env_df["GAS_C1_C3"], errors="coerce").dropna()
            if ("GAS_C1_C3" in tz_env_df.columns and not tz_env_df.empty)
            else pd.Series(dtype=float)
        )
        hc_dist: Dict[str, int] = {}
        if not tz_env_df.empty and "HC_TYPE_FLAG" in tz_env_df.columns:
            from quick_pp.fluid_type import HAWORTH_HC_TYPES

            fl_vals = (
                pd.to_numeric(tz_env_df["HC_TYPE_FLAG"], errors="coerce")
                .dropna()
                .astype(int)
            )
            for code_v, cnt_v in fl_vals.value_counts().items():
                if int(code_v) > 0:
                    hc_dist[
                        str(HAWORTH_HC_TYPES.get(int(code_v), f"Code {code_v}"))
                    ] = int(cnt_v)
        mud_gas_summary = {
            "has_data": True,
            "has_curves": bool(has_mg_curves),
            "peak_count": len(mud_gas_peaks_all),
            "peaks_table": mud_gas_peaks_all[:30],
            "n_log_samples": int(len(wh_s)),
            "median_wh": round(float(wh_s.median()), 1) if not wh_s.empty else None,
            "median_bh": round(float(bh_s.median()), 2) if not bh_s.empty else None,
            "median_ch": round(float(ch_s.median()), 2) if not ch_s.empty else None,
            "median_c1_c2": round(float(c12_s.median()), 2)
            if not c12_s.empty
            else None,
            "median_c1_c3": round(float(c13_s.median()), 2)
            if not c13_s.empty
            else None,
            "hc_type_counts": hc_dist,
            "obm_caveat": has_obm_hs,
        }
    ift_res_cfg = _safe_float(
        merged_configs.get(
            "ift_res", scal_cfg.get("ift_res", merged_configs.get("ift"))
        ),
        30.0,
    )
    theta_res_cfg = _safe_float(
        merged_configs.get(
            "theta_res", scal_cfg.get("theta_res", merged_configs.get("theta"))
        ),
        30.0,
    )
    ift_lab_cfg = _safe_float(
        merged_configs.get("ift_lab", scal_cfg.get("ift_lab")), 480.0
    )
    theta_lab_cfg = _safe_float(
        merged_configs.get("theta_lab", scal_cfg.get("theta_lab")), 140.0
    )
    lab_denom = max(abs(ift_lab_cfg * math.cos(math.radians(theta_lab_cfg))), 1e-6)
    res_num = abs(ift_res_cfg * math.cos(math.radians(theta_res_cfg)))
    pc_scale_cfg = _safe_float(
        merged_configs.get("pc_scale_factor", scal_cfg.get("pc_scale_factor")),
        res_num / lab_denom,
    )
    pc_scaling_applied = bool(
        merged_configs.get("pc_scaling_applied") or scal_cfg.get("pc_scaling_applied")
    )
    shf_params = {
        "fwl": fwl_val,
        "fwl_basis": fwl_basis_str,
        "ift": round(ift_res_cfg, 1),
        "theta": round(theta_res_cfg, 1),
        "ift_cos_theta": round(res_num, 1),
        "ift_lab": round(ift_lab_cfg, 1),
        "theta_lab": round(theta_lab_cfg, 1),
        "ift_lab_cos_theta": round(lab_denom, 1),
        "pc_scaling_applied": pc_scaling_applied,
        "pc_scale_factor": round(pc_scale_cfg, 5),
        "pc_lab_ref": _safe_float(
            merged_configs.get("pc_lab_input", scal_cfg.get("pc_lab_input")), 25.0
        ),
        "pc_res_ref": _safe_float(
            merged_configs.get("pc_res_output", scal_cfg.get("pc_res_output")),
            round(25.0 * pc_scale_cfg, 3),
        ),
        "gw": gw_val,
        "gw_basis": gw_basis,
        "ghc": ghc_val,
        "delta_rho": delta_rho,
        "ghc_basis": ghc_basis,
        "reservoir_fluid": res_fluid,
        "reconciliation_rmse": shf_rmse,
        "reconciliation_bias": shf_bias,
        "reconciliation_n": shf_n_compared,
        "fit_source": shf_fit_source,
        "uses_saved_fit": use_saved_fits,
        "calibration_source": shf_calibration_source,
        "pseudo_j_form": shf_pseudo_j_form,
        "pseudo_j_pair": shf_pseudo_j_pair,
        "fit_scope": shf_fit_scope,
        "swirr_source": shf_swirr_source,
        "j_rebased_reservoir": shf_calibration_source == "scal",
        "perm_col": shf_perm_col,
        "poro_col": shf_phi_col,
        "sat_col": shf_sat_col,
        "pseudo_j_config": {
            "vsh_max": _safe_float(saved_shf_sub.get("pseudoJVshMax"), 0.45),
            "phi_min": _safe_float(saved_shf_sub.get("pseudoJPhiMin"), 0.03),
            "perm_min": _safe_float(saved_shf_sub.get("pseudoJPermMin"), 0.01),
            "sw_min": _safe_float(saved_shf_sub.get("pseudoJSwMin"), 0.03),
            "sw_max": _safe_float(saved_shf_sub.get("pseudoJSwMax"), 0.92),
            "h_min": _safe_float(saved_shf_sub.get("pseudoJHMin"), 0.5),
            "use_binning": bool(saved_shf_sub.get("pseudoJUseBinning", True)),
            "n_bins": int(_safe_float(saved_shf_sub.get("pseudoJNBins"), 25)),
        },
        "scal_fluid_lab_overrides": scal_fluid_lab_overrides,
        "j_sat_mode": saved_j_sat_mode,
        "used_swn_fits": used_swn_fits,
        "depth_ref": d_col if not full_df.empty else "TVDSS",
        "fit_rows": shf_fit_rows,
    }
    scal_model_key = (
        str(scal_cfg.get("model") or merged_configs.get("scal_model") or "let")
        .strip()
        .lower()
    )
    is_scal_calibrated = bool(
        any_scal_data
        or scal_cfg.get("user_calibrated")
        or scal_cfg.get("is_calibrated")
    )
    scal_params = {
        "is_analogue": not is_scal_calibrated,
        "model": scal_model_key,
        "source_label": (
            f"Calibrated {scal_model_key.upper()} SCAL & Core Parameterization"
            if is_scal_calibrated
            else f"Regional Analogue / Screening {scal_model_key.upper()} Parameterization"
        ),
        "swirr": _safe_float(
            scal_cfg.get("swirr", merged_configs.get("scal_swirr")), 0.15
        ),
        "sor": _safe_float(scal_cfg.get("sor", merged_configs.get("scal_sor")), 0.20),
        "krw_max": _safe_float(
            scal_cfg.get("krw_max", merged_configs.get("scal_krw_max")), 0.45
        ),
        "kro_max": _safe_float(
            scal_cfg.get("kro_max", merged_configs.get("scal_kro_max")), 0.90
        ),
        "nw": _safe_float(scal_cfg.get("nw", merged_configs.get("scal_nw")), 2.5),
        "no": _safe_float(scal_cfg.get("no", merged_configs.get("scal_no")), 2.5),
        "lw": _safe_float(scal_cfg.get("lw", merged_configs.get("scal_lw")), 2.0),
        "ew": _safe_float(scal_cfg.get("ew", merged_configs.get("scal_ew")), 1.5),
        "tw": _safe_float(scal_cfg.get("tw", merged_configs.get("scal_tw")), 2.0),
        "lo": _safe_float(scal_cfg.get("lo", merged_configs.get("scal_lo")), 2.0),
        "eo": _safe_float(scal_cfg.get("eo", merged_configs.get("scal_eo")), 1.5),
        "to": _safe_float(scal_cfg.get("to", merged_configs.get("scal_to")), 2.0),
        "pc_entry": _safe_float(
            scal_cfg.get("pc_entry", merged_configs.get("scal_pc_entry")), 1.5
        ),
        "pc_max": _safe_float(
            scal_cfg.get("pc_max", merged_configs.get("scal_pc_max")), 50.0
        ),
    }
    relperm_measured, relperm_rt_rows = _collect_relperm_summary(
        pid, [w["name"] for w in wells_inventory], resolved_target_zones
    )
    scal_params["has_lab_kr"] = bool(relperm_measured)
    scal_params["n_lab_kr_tests"] = len(relperm_measured)
    has_custom_up = (
        "upscaling_cell_size" in merged_configs or "upscaling_omega" in merged_configs
    )
    upscaling_params = {
        "cell_size": _safe_float(merged_configs.get("upscaling_cell_size"), 2.0),
        "omega": _safe_float(merged_configs.get("upscaling_omega"), 0.33),
        "basis": "Project Upscaling Config"
        if has_custom_up
        else "Default Simulation Grid Standard",
    }
    mean_kv_kh = (
        round(float(np.mean([r["kv_kh"] for r in upscaling_table])), 3)
        if upscaling_table
        else 0.0
    )
    kv_kh_vals = [
        r["kv_kh"]
        for r in upscaling_table
        if r.get("kv_kh") is not None and r["kv_kh"] > 0
    ]
    min_kv_kh = round(float(np.min(kv_kh_vals)), 3) if kv_kh_vals else mean_kv_kh
    max_kv_kh = round(float(np.max(kv_kh_vals)), 3) if kv_kh_vals else mean_kv_kh
    upscaling_summary = {
        "mean_kv_kh": mean_kv_kh,
        "min_kv_kh": min_kv_kh,
        "max_kv_kh": max_kv_kh,
        "cell_size": upscaling_params["cell_size"],
        "omega": upscaling_params["omega"],
    }

    # If no stored contacts in DB, dynamically extract them from full_df
    if not fluid_contacts_rows and not full_df.empty:
        try:
            from quick_pp.saturation import extract_fluid_contacts_and_limits

            extracted_df = extract_fluid_contacts_and_limits(
                df=full_df,
                fwl_dict={"default": fwl_val},
                sw_col=sat_sw_name,
                phit_col=sat_phi_name,
                sw_pay_cutoff=sw_cut,
                phit_cutoff=phie_cut,
                vsh_cutoff=vsh_cut,
                strict_columns=True,
            )
            if not extracted_df.empty:
                for r in extracted_df.to_dict(orient="records"):
                    c_type = str(r.get("contact_type") or "").upper()
                    if c_type == "WDT":
                        continue
                    fluid_contacts_rows.append(
                        {
                            "well_name": str(r.get("well_name") or "Field"),
                            "name": str(r.get("name") or c_type),
                            "depth": round(float(r["depth"]), 1)
                            if r.get("depth") is not None
                            else None,
                            "zone": str(r.get("zone"))
                            if r.get("zone")
                            else "All Zones",
                            "contact_type": c_type,
                            "fault_block": str(r.get("fault_block"))
                            if r.get("fault_block")
                            else None,
                            "source": str(
                                r.get("source") or "Petrophysical Log Interpretation"
                            ),
                            "remarks": str(r.get("remarks") or ""),
                        }
                    )
        except Exception:
            pass

    # Summarize proved column and uncertainty brackets by (zone, fault_block)
    zonal_contact_groups: Dict[Tuple[str, Optional[str]], Dict[str, Any]] = {}
    for r in fluid_contacts_rows:
        key = (r["zone"], r.get("fault_block"))
        if key not in zonal_contact_groups:
            zonal_contact_groups[key] = {
                "zone": r["zone"],
                "fault_block": r.get("fault_block"),
                "gut": None,
                "gdt": None,
                "out": None,
                "odt": None,
                "wut": None,
                "goc": None,
                "gwc": None,
                "owc": None,
                "fwl": None,
                "_fwl_list": [],
            }
        g = zonal_contact_groups[key]
        ctype = r["contact_type"]
        d = r["depth"]
        if d is None:
            continue
        if ctype == "GUT":
            g["gut"] = min(g["gut"], d) if g["gut"] is not None else d
        elif ctype == "GDT":
            g["gdt"] = max(g["gdt"], d) if g["gdt"] is not None else d
        elif ctype == "OUT":
            g["out"] = min(g["out"], d) if g["out"] is not None else d
        elif ctype == "ODT":
            g["odt"] = max(g["odt"], d) if g["odt"] is not None else d
        elif ctype == "WUT":
            g["wut"] = min(g["wut"], d) if g["wut"] is not None else d
        elif ctype == "GOC":
            g["goc"] = d
        elif ctype == "GWC":
            g["gwc"] = d
        elif ctype == "OWC":
            g["owc"] = d
        elif ctype == "FWL":
            g["_fwl_list"].append(d)

    for g in zonal_contact_groups.values():
        fwl_l = g.pop("_fwl_list", [])
        if fwl_l:
            min_f = min(fwl_l)
            max_f = max(fwl_l)
            if abs(max_f - min_f) < 0.1:
                g["fwl"] = round(min_f, 1)
            else:
                g["fwl"] = f"{min_f:.1f}–{max_f:.1f}"

    fluid_contacts_summary = list(zonal_contact_groups.values())

    # Volumetric Summary Calculation & Handover Readiness Fallback (GAP-12)
    area_acres = _safe_float(
        merged_configs.get("area_acres")
        or merged_configs.get("area")
        or (model_params.get("area_acres") if model_params else None),
        None,
    )
    vol_sum_existing = merged_configs.get("volumetric_summary")
    if isinstance(vol_sum_existing, dict) and "field_totals" in vol_sum_existing:
        volumetric_summary = vol_sum_existing
        volumetric_readiness = None
    elif area_acres is not None and area_acres > 0.0:
        res_fl = (
            str(
                merged_configs.get("reservoir_fluid")
                or (model_params.get("reservoir_fluid") if model_params else "")
                or "oil"
            )
            .strip()
            .lower()
        )
        bg_eff = _safe_float(
            merged_configs.get("bg")
            or (model_params.get("bg") if model_params else None),
            0.0045 if res_fl == "gas" else 0.005,
        )
        bo_eff = _safe_float(
            merged_configs.get("bo")
            or merged_configs.get("boi")
            or (model_params.get("bo") if model_params else None),
            1.25 if res_fl != "gas" else 1.20,
        )
        bg_eff = max(bg_eff, 1e-5)
        bo_eff = max(bo_eff, 0.1)

        zonal_vol_summaries = []
        stoiip_p90_tot = 0.0
        stoiip_p50_tot = 0.0
        stoiip_p10_tot = 0.0
        rec_oil_p50_tot = 0.0
        giip_p90_tot = 0.0
        giip_p50_tot = 0.0
        giip_p10_tot = 0.0
        rec_gas_p50_tot = 0.0

        for z in zonal_summary:
            z_name = z["zone"]
            z_unc_rows = [
                u
                for u in uncertainty_summary
                if u["zone"] == z_name
                and u["metric"] == "Hydrocarbon Pore Thickness HCPT (m)"
            ]
            if z_unc_rows:
                h_p90 = _safe_float(z_unc_rows[0].get("p90_hcpt"), 0.0)
                h_p50 = _safe_float(z_unc_rows[0].get("p50_hcpt"), 0.0)
                h_p10 = _safe_float(z_unc_rows[0].get("p10_hcpt"), 0.0)
            else:
                h_p50 = float(z.get("hcpt", 0.0))
                h_p90 = round(h_p50 * 0.8, 2)
                h_p10 = round(h_p50 * 1.2, 2)

            # 1 m = 3.28084 ft
            # HCPV (acre-ft) = Area (acres) * (HCPT (m) * 3.28084)
            hcpv_p90 = area_acres * (h_p90 * 3.28084)
            hcpv_p50 = area_acres * (h_p50 * 3.28084)
            hcpv_p10 = area_acres * (h_p10 * 3.28084)

            # Gas GIIP (Bcf) = 43560 * HCPV / (Bg * 1e9)
            giip_p90 = round((43560.0 * hcpv_p90) / (bg_eff * 1e9), 2)
            giip_p50 = round((43560.0 * hcpv_p50) / (bg_eff * 1e9), 2)
            giip_p10 = round((43560.0 * hcpv_p10) / (bg_eff * 1e9), 2)
            rec_gas_p50 = round(giip_p50 * 0.70, 2)

            # Oil STOIIP (MMbbl) = 7758 * HCPV / (Bo * 1e6)
            stoiip_p90 = round((7758.0 * hcpv_p90) / (bo_eff * 1e6), 2)
            stoiip_p50 = round((7758.0 * hcpv_p50) / (bo_eff * 1e6), 2)
            stoiip_p10 = round((7758.0 * hcpv_p10) / (bo_eff * 1e6), 2)
            rec_oil_p50 = round(stoiip_p50 * 0.35, 2)

            zonal_vol_summaries.append(
                {
                    "zone": z_name,
                    "stoiip": {
                        "p90": stoiip_p90,
                        "p50": stoiip_p50,
                        "p10": stoiip_p10,
                    },
                    "rec_oil": {"p50": rec_oil_p50},
                    "giip": {"p90": giip_p90, "p50": giip_p50, "p10": giip_p10},
                    "rec_gas": {"p50": rec_gas_p50},
                }
            )
            stoiip_p90_tot += stoiip_p90
            stoiip_p50_tot += stoiip_p50
            stoiip_p10_tot += stoiip_p10
            rec_oil_p50_tot += rec_oil_p50
            giip_p90_tot += giip_p90
            giip_p50_tot += giip_p50
            giip_p10_tot += giip_p10
            rec_gas_p50_tot += rec_gas_p50

        volumetric_summary = {
            "mode": "Drainage Area",
            "n_samples": 1000,
            "zonal_summaries": zonal_vol_summaries,
            "field_totals": {
                "stoiip": {
                    "p90": round(stoiip_p90_tot, 2),
                    "p50": round(stoiip_p50_tot, 2),
                    "p10": round(stoiip_p10_tot, 2),
                },
                "rec_oil": {"p50": round(rec_oil_p50_tot, 2)},
                "giip": {
                    "p90": round(giip_p90_tot, 2),
                    "p50": round(giip_p50_tot, 2),
                    "p10": round(giip_p10_tot, 2),
                },
                "rec_gas": {"p50": round(rec_gas_p50_tot, 2)},
            },
        }
        volumetric_readiness = None
    else:
        volumetric_summary = None
        fs = _compute_field_summary(zonal_summary)
        volumetric_readiness = {
            "status": "AWAITING_RESERVOIR_AREA",
            # `mean_*` keys are per-zone means; `column_*` are sums across zones (a well through every zone).
            "mean_hcpt": fs["mean_zone_hcpt"],
            "mean_net_pay": fs["mean_zone_net_pay"],
            "mean_ntg": fs["ntg_pay"],
            "mean_phie": fs["phie"] if fs["phie"] is not None else 0.0,
            "mean_sw": fs["sw"] if fs["sw"] is not None else 0.0,
            "total_hcpt": fs["column_hcpt"],
            "column_hcpt": fs["column_hcpt"],
            "column_net_pay": fs["column_net_pay"],
            "evaluated_zones": fs["n_zones"],
            "pay_zones": fs["n_pay_zones"],
        }

    zone_ancillary_rows: List[Dict[str, Any]] = []
    try:
        from quick_pp.core.zone_inventory import (
            UNASSIGNED_ZONE_KEY,
            aggregate_field_zone_inventory,
        )

        proj_sum = get_project_summary(pid)
        selected_well_set = {w["name"] for w in wells_inventory}
        scoped_summary_wells = [
            sw
            for sw in (proj_sum.get("wells") or [])
            if sw.get("name") in selected_well_set
        ]
        summary_zones = list(proj_sum.get("all_zones") or [])
        if scoped_summary_wells and summary_zones:
            z_agg = aggregate_field_zone_inventory(scoped_summary_wells, summary_zones)
            # Sort zones in median-depth stratigraphic order when top depths are available
            z_depth_med: Dict[str, float] = {}
            for z in summary_zones:
                z_low = z.strip().lower()
                z_depths = [
                    float(t["depth"])
                    for sw in scoped_summary_wells
                    for t in (sw.get("formation_tops") or [])
                    if str(t.get("name") or "").strip().lower() == z_low
                    and t.get("depth") is not None
                ]
                if z_depths:
                    z_depth_med[z] = float(np.median(z_depths))
            ordered_z = sorted(
                summary_zones,
                key=lambda z: (
                    z not in z_depth_med,
                    z_depth_med.get(z, 0.0),
                    z.lower(),
                ),
            )
            if UNASSIGNED_ZONE_KEY in z_agg:
                ordered_z.append(UNASSIGNED_ZONE_KEY)
            for z in ordered_z:
                row = z_agg.get(z)
                if not row:
                    continue
                is_un = z == UNASSIGNED_ZONE_KEY
                qc_notes: List[str] = []
                if row.get("mixed_core_basis"):
                    qc_notes.append("Mixed API RP 40 core basis")
                if row.get("spatial_bias_warning"):
                    qc_notes.append(
                        f"Concentration: {row.get('dominant_core_well')} "
                        f"({row.get('dominant_core_share_pct')}%)"
                    )
                if row.get("unshifted_core_wells", 0) > 0:
                    qc_notes.append(f"{row['unshifted_core_wells']}w unshifted core")
                if row.get("pressure_zone_conflicts", 0) > 0:
                    qc_notes.append(
                        f"{row['pressure_zone_conflicts']} MDT zone-tag conflict(s)"
                    )
                per_well_rca = {
                    sw["name"]: (
                        int(
                            (sw.get("zone_ancillary") or {})
                            .get(z, {})
                            .get("rca_plugs", 0)
                        )
                        if z in (sw.get("zone_ancillary") or {})
                        else None
                    )
                    for sw in scoped_summary_wells
                }
                zone_ancillary_rows.append(
                    {
                        "zone": "Out-of-Zone / Unassigned" if is_un else z,
                        "is_unassigned": is_un,
                        **row,
                        "per_well_rca": per_well_rca,
                        "qc_flags": "; ".join(qc_notes) if qc_notes else "OK",
                    }
                )
    except Exception as exc:
        logger.warning("Skipping per-zone ancillary inventory table: %s", exc)

    ctx_payload: Dict[str, Any] = {
        "project_id": pid,
        "project_name": project_name,
        "well_names": [w["name"] for w in wells_inventory],
        "wells": wells_inventory,
        "zone_ancillary_rows": zone_ancillary_rows,
        "all_zones": all_zones_seen or ["Main Reservoir"],
        "target_zones": resolved_target_zones,
        "total_logged_thickness": round(total_logged_thickness, 1),
        "cutoffs": {"vsh": vsh_cut, "phie": phie_cut, "sw": sw_cut},
        "sat_basis": sat_basis,
        "sat_porosity_curve": sat_phi_name,
        "sat_saturation_curve": sat_sw_name,
        "depth_unit": depth_unit,
        "depth_scale": depth_scale,
        "qaqc_params": qaqc_params,
        "qaqc_table": qaqc_table,
        "env_corr_summary": env_corr_summary,
        "badhole_rhob_summary": badhole_rhob_summary,
        "hc_corr_summary": hc_corr_summary,
        "depth_alignment_summary": depth_alignment_summary,
        "litho_params": litho_params,
        "poro_params": poro_params,
        "rock_types": rock_types,
        "saved_flag_rows": saved_flag_rows,
        "perm_transform_summary": perm_transform_summary,
        "facies_drt_summary": facies_drt_summary,
        "fzi_cutoffs": resolved_fzi_cutoffs,
        "mud_gas_summary": mud_gas_summary,
        "rt_summary": {
            "basis": rt_basis_source,
            "cutoff_source": cutoff_source,
            "method": saved_rt_method,
            "method_label": rt_meta["label"],
            "indicator": rt_meta["indicator"],
            "indicator_unit": rt_meta["unit"],
            "log_poro_curve": drt_log_poro_curve,
            "vsh_curve": drt_vsh_curve,
            "propagate_vsh_to_logs": drt_propagate_vsh_logs,
            "phi_k_separation": phi_k_separation,
            "dominant_codes": dominant_codes,
            "dominant_share_pct": dominant_share_pct,
            "dominant_kh_pct": dominant_kh_pct,
            "rt34_share_pct": rt34_share_pct,
            "rt34_kh_pct": rt34_kh_pct,
        },
        "sw_params": sw_params,
        "shf_params": shf_params,
        "scal_params": scal_params,
        "relperm_measured": relperm_measured,
        "relperm_rt_rows": relperm_rt_rows,
        "zonal_summary": zonal_summary,
        "well_zonal_summary": well_zonal_rows,
        "ressum_markdown_table": ressum_markdown_table,
        "fluid_contacts_rows": fluid_contacts_rows,
        "fluid_contacts_summary": fluid_contacts_summary,
        "uncertainty_summary": uncertainty_summary,
        "uncertainty_drivers_text": uncertainty_drivers_text,
        "volumetric_summary": volumetric_summary,
        "volumetric_readiness": volumetric_readiness,
        "volumetric_params": merged_configs.get("volumetric_params"),
        "upscaling_params": upscaling_params,
        "upscaling_table": upscaling_table,
        "upscaling_summary": upscaling_summary,
        "fpt_summary": fpt_summary,
        "_fpt_points": raw_fpt_points,
        "anomaly_flags": anomaly_flags,
        "well_core_parity": well_core_parity,
        "well_zone_core_parity": well_zone_core_parity,
        "_full_df": full_df,
    }
    ctx_payload["calc_run_provenance"] = _collect_calc_run_provenance(
        pid, [str(w.get("name")) for w in selected_wells_meta if w.get("name")]
    )
    ctx_payload["gate_checks"] = validate_fdp_report_payload(ctx_payload)
    ctx_payload["gate_summary"] = summarize_gate_checks(ctx_payload["gate_checks"])
    return ctx_payload


def _collect_calc_run_provenance(
    project_id: int, well_names: Sequence[str]
) -> List[Dict[str, Any]]:
    """Load the latest immutable CalcRun per (well, module) for report audit traceability."""
    if not well_names:
        return []
    try:
        from quick_pp.app.backend.services.provenance import _serialize_calc_run
        from quick_pp.app.backend.utils.db import get_db
        from quick_pp.database.models import CalcRun
        from quick_pp.database.models import Well as WellModel

        target_set = {str(w).strip().lower() for w in well_names if str(w).strip()}
        rows_out: List[Dict[str, Any]] = []
        with get_db() as session:
            wells = (
                session.query(WellModel)
                .filter(WellModel.project_id == int(project_id))
                .all()
            )
            well_id_to_name = {
                int(w.well_id): str(w.name)
                for w in wells
                if str(w.name).strip().lower() in target_set
            }
            q = session.query(CalcRun).filter(CalcRun.project_id == int(project_id))
            runs = q.order_by(CalcRun.ts_utc.desc()).limit(300).all()
            seen: set[tuple[Optional[int], str]] = set()
            for r in runs:
                if r.well_id is not None and int(r.well_id) not in well_id_to_name:
                    continue
                key = (
                    int(r.well_id) if r.well_id is not None else None,
                    str(r.module or "").lower(),
                )
                if key in seen:
                    continue
                seen.add(key)
                ser = _serialize_calc_run(r)
                ser["well_name"] = (
                    well_id_to_name.get(int(r.well_id), "—")
                    if r.well_id is not None
                    else "PROJECT"
                )
                rows_out.append(ser)
        rows_out.sort(
            key=lambda x: (
                0 if x.get("well_name") == "PROJECT" else 1,
                str(x.get("well_name") or ""),
                str(x.get("module") or ""),
            )
        )
        return rows_out
    except Exception:
        return []


def get_compact_report_context(
    project_id: Union[int, str],
    well_names: Optional[List[str]] = None,
    cutoffs: Optional[Dict[str, float]] = None,
    zones: Optional[List[str]] = None,
    sat_basis: Optional[str] = None,
) -> Dict[str, Any]:
    """Return a JSON-serializable digest of the project's report context (excludes raw DataFrames)."""
    ctx = build_report_context(
        project_id,
        well_names=well_names,
        cutoffs=cutoffs,
        zones=zones,
        target_zones=zones,
        enabled_section_ids=set(),
        sat_basis=sat_basis,
    )
    return {k: v for k, v in ctx.items() if not k.startswith("_")}
