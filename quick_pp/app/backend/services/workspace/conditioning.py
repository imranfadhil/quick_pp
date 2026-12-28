"""Workspace compute submodule: conditioning."""

import logging
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd
from fastapi import (
    APIRouter,
    HTTPException,
)

from quick_pp.app.backend.schemas.fluid_density import FluidDensityConfig
from quick_pp.app.backend.services.database import (
    _ephemeral_well_headers,
    dataframe_to_columnar,
    resolve_db_well_name,
)
from quick_pp.app.backend.services.fluid_systems import (
    SCF_STB_TO_SM3_SM3,
    group_rows_by_system,
    infer_hc_phase,
    load_fluid_system_rows,
)
from quick_pp.app.backend.services.provenance import (
    build_scope_metadata,
    compute_qc_counts,
    extract_provenance_params_from_request,
    record_workspace_calc_provenance,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.app.backend.utils.json_sanitize import sanitize_json_value
from quick_pp.config import Config
from quick_pp.database import objects as db_objects
from quick_pp.fluid_type import (
    brine_apparent_density,
    brine_density,
    estimate_fluid_properties,
    hydrocarbon_apparent_density,
    obm_filtrate_density,
)
from quick_pp.qaqc import (
    badhole_flagging,
    den_correction,
    den_correction_params_from_endpoints,
    invaded_zone_hc_correction,
    neu_den_xplot_hc_correction,
    neu_den_xplot_hc_correction_angle,
    reconstruct_badhole_nd,
    resolve_badhole_nphi_mask,
    sxo_hc_correction,
)
from quick_pp.utils import nd_triangle_coords

from ._badhole_helpers import (
    _load_well_hole_sections,
    _resolve_badhole_mask,
    _resolve_baseline_badhole_mask,
    _synthesize_bitsize_series,
)
from ._common import (
    _apply_qc_weighted_inputs,
    _curve_summary_stats,
    _fill_series_with_imputed,
    _get_filtered_well_df,
    _load_well_depth_and_curve_units,
    _record_well_model_config,
    _resolve_constant_hi_hc,
    _resolve_log_column,
    _resolve_stored_depth_unit,
    _resolve_well_tvd_array,
    _save_curves_to_well,
    _select_nphi_rhob,
    _stamp_conditioning_provenance,
    _tvd_array_to_meters,
    _update_in_memory_well_cache,
)
from ._fluid_density_helpers import (
    _compute_continuous_rho_fluid,
    _resolve_fluid_zone_array,
)
from ._litho_helpers import (
    _apply_coal_badhole_manual_overrides,
    _apply_litho_manual_overrides,
    _coal_kwargs_from_req,
    _compute_coal_mask,
    _compute_vsh_from_request,
    _resolve_baseline_coal_mask_with_diagnostics,
    _resolve_baseline_tight_mask_with_diagnostics,
    _tight_kwargs_from_req,
)
from ._schemas import (
    WorkspaceBadholeBrushRequest,
    WorkspaceBadholeRequest,
    WorkspaceBadholeRhobReconstructRequest,
    WorkspaceDenCorrectionRequest,
    WorkspaceHCCorrectionRequest,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post(
    "/wells/{well_name}/hc_correction",
    summary="Compute depth-aligned hydrocarbon correction for NPHI/RHOB on server",
)
def workspace_hc_correction(
    project_id: int, well_name: str, req: WorkspaceHCCorrectionRequest
) -> Dict[str, Any]:
    """Compute depth-aligned HC corrections, optionally saving them.

    Dynamic inputs use meters, °C, °C/km, MPa absolute, MPa/km, and
    Sm³/Sm³ for depth, temperature, pressure, and solution GOR respectively.
    TEMP and PRES curve samples, when present, are interpreted as °C and MPa
    absolute; returned TEMP_FL and PRES_FL curves use the same units.
    """
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _apply_qc_weighted_inputs(df, req)
        nphi, rhob = _select_nphi_rhob(
            df,
            use_hc_corrected=False,
            use_enhanced=bool(req.use_enhanced_logs),
            use_imputed=bool(req.use_imputed_logs),
        )
        valid_mask = nphi.notna() & rhob.notna()
        if not valid_mask.any():
            raise ValueError(
                "No valid NPHI and RHOB pairs found in the selected interval"
            )

        # Resolve mud-filtrate metadata once (request > Hole Sections > well header)
        # so Dynamic Crossplot, Invaded Zone, and Flushed (Sxo) share one filtrate source.
        well_header_hc: Dict[str, Any] = {}
        try:
            with get_db() as hdr_sess:
                hdr_proj = db_objects.Project.load(hdr_sess, project_id=project_id)
                hdr_well = hdr_proj.get_well(
                    resolve_db_well_name(project_id, well_name)
                )
                if hdr_well._orm_well and isinstance(
                    hdr_well._orm_well.header_data, dict
                ):
                    well_header_hc = dict(hdr_well._orm_well.header_data)
                if hdr_well._orm_well:
                    if hdr_well._orm_well.depth_uom:
                        well_header_hc["depth_uom"] = hdr_well._orm_well.depth_uom
                        if not well_header_hc.get("depth_unit"):
                            well_header_hc["depth_unit"] = hdr_well._orm_well.depth_uom
                    well_header_hc.setdefault(
                        "curve_units",
                        {
                            str(c.mnemonic).upper(): str(c.unit or "").strip()
                            for c in (getattr(hdr_well._orm_well, "curves", None) or [])
                            if getattr(c, "unit", None)
                        },
                    )
        except Exception:
            well_header_hc = {}
        eph_hdr_hc = _ephemeral_well_headers.get((project_id, well_name))
        if eph_hdr_hc:
            well_header_hc = {**well_header_hc, **eph_hdr_hc}

        hs_hc_shared = _load_well_hole_sections(project_id, well_name)
        deepest_hs_shared = (
            sorted(
                hs_hc_shared,
                key=lambda s: float(s.get("bottom") or 0.0),
                reverse=True,
            )[0]
            if hs_hc_shared
            else None
        )
        shared_mud_type = (
            req.mud_type
            or (
                str(deepest_hs_shared["mud_type"]).strip().upper()
                if deepest_hs_shared and deepest_hs_shared.get("mud_type")
                else None
            )
            or (
                str(well_header_hc["mud_type"]).strip().upper()
                if well_header_hc.get("mud_type")
                else None
            )
            or "WBM"
        )
        if shared_mud_type not in ("WBM", "OBM", "SBM"):
            shared_mud_type = "WBM"
        shared_mf_density: Optional[float] = req.mud_filtrate_density
        if (
            shared_mf_density is None
            and deepest_hs_shared
            and deepest_hs_shared.get("filtrate_density") is not None
        ):
            shared_mf_density = float(deepest_hs_shared["filtrate_density"])
        if (
            shared_mf_density is None
            and well_header_hc.get("mud_filtrate_density") is not None
        ):
            try:
                shared_mf_density = float(well_header_hc["mud_filtrate_density"])
            except (TypeError, ValueError):
                shared_mf_density = None
        shared_mf_salinity: Optional[float] = req.mud_filtrate_salinity
        if (
            shared_mf_salinity is None
            and deepest_hs_shared
            and deepest_hs_shared.get("mud_salinity") is not None
        ):
            shared_mf_salinity = float(deepest_hs_shared["mud_salinity"])
        if (
            shared_mf_salinity is None
            and well_header_hc.get("mud_filtrate_salinity") is not None
        ):
            try:
                shared_mf_salinity = float(well_header_hc["mud_filtrate_salinity"])
            except (TypeError, ValueError):
                shared_mf_salinity = None
        has_explicit_filtrate = (
            shared_mud_type in ("OBM", "SBM")
            or shared_mf_density is not None
            or shared_mf_salinity is not None
        )
        filtrate_source = "formation_brine"

        fluid_curves: Dict[str, np.ndarray] = {}
        tvd: Optional[np.ndarray] = None
        tvd_m: Optional[np.ndarray] = None
        tvd_source: Optional[str] = None
        tvd_unit_resolved: Optional[str] = None
        tvd_valid_pct: Optional[float] = None
        temp_source: Optional[str] = None
        pres_source: Optional[str] = None
        temp_curve_pct: Optional[float] = None
        pres_curve_pct: Optional[float] = None
        phase_source: Optional[str] = None
        oil_pct: Optional[float] = None
        gas_pct: Optional[float] = None
        fluid_systems_meta: Optional[Dict[str, Any]] = None
        if req.mode == "dynamic":
            well_depth_unit, curve_units_upper = _load_well_depth_and_curve_units(
                project_id, well_name
            )
            curve_lookup = {str(column).upper(): column for column in df.columns}
            tvd_sources_used: List[str] = []

            def _merge_tvd_candidate(
                cand_arr: np.ndarray,
                source_label: str,
                unit_hint: Optional[str],
                is_subsea: bool,
            ) -> None:
                nonlocal tvd, tvd_m, tvd_source, tvd_unit_resolved
                if not np.isfinite(cand_arr).any():
                    return
                cand_m, cand_unit = _tvd_array_to_meters(
                    cand_arr,
                    tvd_unit=unit_hint,
                    well_depth_unit=well_depth_unit,
                    is_subsea=is_subsea,
                )
                if tvd_m is None:
                    tvd = cand_arr.copy()
                    tvd_m = cand_m
                    tvd_source = source_label
                    tvd_unit_resolved = cand_unit
                    tvd_sources_used.append(source_label)
                else:
                    missing = (~np.isfinite(tvd_m)) & np.isfinite(cand_m)
                    if missing.any():
                        tvd_m = np.where(missing, cand_m, tvd_m)
                        tvd = np.where(missing, cand_arr, tvd)
                        tvd_sources_used.append(source_label)

            # 1. Try TVD/TVDSS curves in priority order, filling row-wise NaN gaps
            for name in (
                "TVD",
                "DEPT_TVD",
                "DEPTH_TVD",
                "TVDSS",
                "DEPT_TVDSS",
                "DEPTH_TVDSS",
                "TVD_SS",
            ):
                tvd_column = curve_lookup.get(name)
                if tvd_column is None:
                    continue
                candidate_tvd = pd.to_numeric(df[tvd_column], errors="coerce").to_numpy(
                    dtype=float
                )
                _merge_tvd_candidate(
                    candidate_tvd,
                    f"curve:{tvd_column}",
                    curve_units_upper.get(str(tvd_column).upper()),
                    name in ("TVDSS", "DEPT_TVDSS", "DEPTH_TVDSS", "TVD_SS"),
                )
                if tvd_m is not None and np.isfinite(tvd_m).all():
                    break

            # 2. Try directional survey table if TVD is still missing or has NaN gaps
            if tvd_m is None or not np.isfinite(tvd_m).all():
                try:
                    surveys_df = None
                    with get_db() as session:
                        proj = db_objects.Project.load(session, project_id=project_id)
                        anc = (
                            proj.get_well_ancillary_data(
                                resolve_db_well_name(project_id, well_name)
                            )
                            or {}
                        )
                    surveys_raw = (
                        anc.get("well_surveys")
                        if "well_surveys" in anc
                        else anc.get("directional_surveys")
                    )
                    if isinstance(surveys_raw, pd.DataFrame) and not surveys_raw.empty:
                        surveys_df = surveys_raw
                    elif isinstance(surveys_raw, list) and len(surveys_raw) >= 2:
                        surveys_df = pd.DataFrame(surveys_raw)
                    if surveys_df is not None and not surveys_df.empty:
                        md_vals = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                            dtype=float
                        )
                        survey_tvd = _resolve_well_tvd_array(
                            md_vals, df, surveys_df, df_elev=0.0
                        )
                        if np.isfinite(survey_tvd).any():
                            survey_unit_hint = well_depth_unit
                            if well_depth_unit == "ft":
                                s_col_map = {
                                    str(c).lower(): c for c in surveys_df.columns
                                }
                                s_md_col = s_col_map.get("md") or s_col_map.get("depth")
                                if s_md_col is not None:
                                    s_md_valid = pd.to_numeric(
                                        surveys_df[s_md_col], errors="coerce"
                                    ).dropna()
                                    w_md_valid = md_vals[np.isfinite(md_vals)]
                                    if (
                                        not s_md_valid.empty
                                        and w_md_valid.size > 0
                                        and float(s_md_valid.median()) > 0
                                    ):
                                        ratio = float(np.median(w_md_valid)) / float(
                                            s_md_valid.median()
                                        )
                                        if 2.7 < ratio < 3.7:
                                            survey_unit_hint = "m"
                            _merge_tvd_candidate(
                                survey_tvd,
                                "directional_survey",
                                survey_unit_hint,
                                True,
                            )
                except Exception:
                    pass

            # 3. Optional vertical-well MD fallback (also fills residual NaN gaps)
            if (tvd_m is None or not np.isfinite(tvd_m).all()) and req.allow_md_as_tvd:
                md_fallback = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                md_unit_hint = _resolve_stored_depth_unit(
                    md_fallback,
                    header=well_header_hc,
                    curve_units=curve_units_upper,
                    well_depth_unit=well_depth_unit,
                )
                _merge_tvd_candidate(
                    md_fallback,
                    "md_vertical_fallback",
                    md_unit_hint,
                    False,
                )

            if tvd_m is None:
                raise ValueError(
                    "Dynamic fluid modeling requires at least one finite sample in a "
                    "TVD or TVDSS curve (or directional survey). Measured depth "
                    "(DEPT/DEPTH) cannot be used as a substitute unless vertical-well "
                    "fallback is explicitly enabled."
                )
            if len(tvd_sources_used) > 1:
                tvd_source = " + ".join(tvd_sources_used)
            tvd_valid_pct = round(
                float(np.isfinite(tvd_m[valid_mask.to_numpy()]).mean()) * 100.0, 1
            )
            temp_candidates = (
                ("TEMP", "TEMPERATURE", "ENV_TEMP_C")
                if req.use_env_corrected
                else ("TEMP", "TEMPERATURE")
            )
            temp_column = next(
                (
                    curve_lookup[name]
                    for name in temp_candidates
                    if name in curve_lookup
                    and pd.to_numeric(df[curve_lookup[name]], errors="coerce")
                    .notna()
                    .any()
                ),
                None,
            )
            pres_column = next(
                (
                    curve_lookup[name]
                    for name in ("PRES", "PRESSURE")
                    if name in curve_lookup
                    and pd.to_numeric(df[curve_lookup[name]], errors="coerce")
                    .notna()
                    .any()
                ),
                None,
            )
            temp_curve = (
                pd.to_numeric(df[temp_column], errors="coerce").to_numpy(dtype=float)
                if temp_column is not None
                else None
            )
            pres_curve = (
                pd.to_numeric(df[pres_column], errors="coerce").to_numpy(dtype=float)
                if pres_column is not None
                else None
            )
            valid_idx_np = valid_mask.to_numpy()
            if temp_curve is not None:
                temp_source = f"curve:{temp_column}"
                temp_curve_pct = round(
                    float(np.isfinite(temp_curve[valid_idx_np]).mean()) * 100.0, 1
                )
            else:
                temp_source = "gradient"
                temp_curve_pct = 0.0
            if pres_curve is not None:
                pres_source = f"curve:{pres_column}"
                pres_curve_pct = round(
                    float(np.isfinite(pres_curve[valid_idx_np]).mean()) * 100.0, 1
                )
            else:
                pres_source = "gradient"
                pres_curve_pct = 0.0
            fs_rows = (
                load_fluid_system_rows(project_id, df)
                if req.use_fluid_systems
                else None
            )
            fs_groups = (
                [g for g in group_rows_by_system(fs_rows) if g[0]]
                if fs_rows is not None
                else []
            )
            fluid_curves = estimate_fluid_properties(
                tvd=tvd_m,
                temp_grad=req.temp_grad,
                surf_temp=req.surf_temp,
                pres_grad=req.pres_grad,
                surf_pres=req.surf_pres,
                gas_gravity=req.gas_gravity,
                oil_api=req.oil_api,
                gor=req.gor,
                salinity_ppm=req.salinity_ppm,
                temp_curve=temp_curve,
                pres_curve=pres_curve,
            )
            # Per pressure system: recompute fluid properties with that system's inputs
            # (blank inputs keep the request value) and scatter into the full-length curves.
            fs_covered = np.zeros(len(df), dtype=bool)
            fs_fields_overridden: set[str] = set()
            for fs_key, fs_mask in fs_groups:
                sys_vals = fs_rows.systems[fs_key]
                gor_scf = sys_vals.get("gor_scf_stb")
                if sys_vals.get("gas_sg") is not None:
                    fs_fields_overridden.add("gas_gravity")
                if sys_vals.get("oil_api") is not None:
                    fs_fields_overridden.add("oil_api")
                if gor_scf is not None:
                    fs_fields_overridden.add("gor")
                if sys_vals.get("formation_water_salinity_ppm") is not None:
                    fs_fields_overridden.add("salinity_ppm")
                sys_curves = estimate_fluid_properties(
                    tvd=tvd_m,
                    temp_grad=req.temp_grad,
                    surf_temp=req.surf_temp,
                    pres_grad=req.pres_grad,
                    surf_pres=req.surf_pres,
                    gas_gravity=float(sys_vals.get("gas_sg") or req.gas_gravity),
                    oil_api=float(
                        sys_vals["oil_api"]
                        if sys_vals.get("oil_api") is not None
                        else req.oil_api
                    ),
                    gor=(
                        float(gor_scf) * SCF_STB_TO_SM3_SM3
                        if gor_scf is not None
                        else float(req.gor)
                    ),
                    salinity_ppm=float(
                        sys_vals["formation_water_salinity_ppm"]
                        if sys_vals.get("formation_water_salinity_ppm") is not None
                        else req.salinity_ppm
                    ),
                    temp_curve=temp_curve,
                    pres_curve=pres_curve,
                )
                for curve_key, curve_vals in sys_curves.items():
                    base_vals = fluid_curves.get(curve_key)
                    if base_vals is None or np.ndim(curve_vals) == 0:
                        continue
                    merged_vals = np.array(base_vals, dtype=float, copy=True)
                    merged_vals[fs_mask] = np.asarray(curve_vals, dtype=float)[fs_mask]
                    fluid_curves[curve_key] = merged_vals
                fs_covered |= fs_mask

            hc_phase_counts: Dict[str, int] = {}
            if req.hc_fluid_type == "oil":
                oil_fraction = np.ones(len(df), dtype=float)
                gas_fraction = np.zeros(len(df), dtype=float)
                phase_source = "manual:oil"
            elif req.hc_fluid_type == "gas":
                oil_fraction = np.zeros(len(df), dtype=float)
                gas_fraction = np.ones(len(df), dtype=float)
                phase_source = "manual:gas"
            else:
                oil_column = next(
                    (
                        curve_lookup[name]
                        for name in ("OIL_FLAG", "VOIL")
                        if name in curve_lookup
                    ),
                    None,
                )
                gas_column = next(
                    (
                        curve_lookup[name]
                        for name in ("GAS_FLAG", "VGAS")
                        if name in curve_lookup
                    ),
                    None,
                )
                oil_weight = (
                    np.maximum(
                        np.nan_to_num(
                            pd.to_numeric(df[oil_column], errors="coerce").to_numpy(
                                dtype=float
                            ),
                            nan=0.0,
                        ),
                        0.0,
                    )
                    if oil_column is not None
                    else np.ones(len(df), dtype=float)
                )
                gas_weight = (
                    np.maximum(
                        np.nan_to_num(
                            pd.to_numeric(df[gas_column], errors="coerce").to_numpy(
                                dtype=float
                            ),
                            nan=0.0,
                        ),
                        0.0,
                    )
                    if gas_column is not None
                    else np.zeros(len(df), dtype=float)
                )
                total_hc_weight = oil_weight + gas_weight
                has_log_phase = (
                    oil_column is not None or gas_column is not None
                ) and bool((total_hc_weight > 0).any())
                oil_fraction = np.divide(
                    oil_weight,
                    total_hc_weight,
                    out=np.ones_like(oil_weight),
                    where=total_hc_weight > 0,
                )
                gas_fraction = np.divide(
                    gas_weight,
                    total_hc_weight,
                    out=np.zeros_like(gas_weight),
                    where=total_hc_weight > 0,
                )
                phase_source = "log_flags" if has_log_phase else "default_oil"
                # On fluid-system rows, contacts (GOC/OWC/GWC/FWL...) or a single-phase
                # system decide oil vs gas; elsewhere the log-flag blend is unchanged.
                if fs_covered.any():
                    contacts_list: List[Dict[str, Any]] = []
                    try:
                        with get_db() as c_session:
                            c_proj = db_objects.Project.load(
                                c_session, project_id=project_id
                            )
                            c_well = c_proj.get_well(
                                resolve_db_well_name(project_id, well_name)
                            )
                            contacts_list = c_well.get_fluid_contacts().to_dict(
                                "records"
                            )
                    except Exception as exc_c:
                        logger.debug(f"HC correction: contacts unavailable: {exc_c}")
                    contact_phase = _resolve_fluid_zone_array(
                        df, df["DEPTH"], contacts_list
                    )
                    hc_phase = infer_hc_phase(fs_rows, contact_phase)
                    hc_phase = np.where(fs_covered, hc_phase, "")
                    is_gas = hc_phase == "GAS"
                    is_oil = hc_phase == "OIL"
                    if is_gas.any() or is_oil.any():
                        phase_source = "fluid_systems_contacts"
                    oil_fraction = np.where(
                        is_gas, 0.0, np.where(is_oil, 1.0, oil_fraction)
                    )
                    gas_fraction = np.where(
                        is_gas, 1.0, np.where(is_oil, 0.0, gas_fraction)
                    )
                    hc_phase_counts = {
                        "gas_rows": int(is_gas.sum()),
                        "oil_rows": int(is_oil.sum()),
                    }
            fluid_systems_meta = (
                {
                    "rows": int(fs_covered.sum()),
                    "systems": sorted(
                        str(fs_rows.systems[k]["name"]) for k, _ in fs_groups
                    ),
                    "fields_overridden": sorted(fs_fields_overridden),
                    **hc_phase_counts,
                }
                if fs_covered.any()
                else None
            )
            oil_pct = round(float(np.mean(oil_fraction[valid_idx_np])) * 100.0, 1)
            gas_pct = round(float(np.mean(gas_fraction[valid_idx_np])) * 100.0, 1)
            fluid_curves["RHO_H"] = (
                oil_fraction * fluid_curves["RHO_O"]
                + gas_fraction * fluid_curves["RHO_G"]
            )
            fluid_curves["RHO_H_APP"] = (
                oil_fraction * fluid_curves["RHO_O_APP"]
                + gas_fraction * fluid_curves["RHO_G_APP"]
            )
            fluid_curves["HI_H"] = (
                oil_fraction * fluid_curves["HI_O"]
                + gas_fraction * fluid_curves["HI_G"]
            )
            # Dynamic mud-filtrate reference (flushed-zone fluid seen by density/neutron tools).
            # Falls back to formation brine when no mud-filtrate metadata is available.
            use_filt_xplot = (
                bool(req.use_filtrate_in_crossplot) and has_explicit_filtrate
            )
            if use_filt_xplot:
                t_full = fluid_curves["TEMP_FL"]
                p_full = fluid_curves["PRES_FL"]
                if shared_mud_type in ("OBM", "SBM"):
                    base_mf = float(
                        shared_mf_density if shared_mf_density is not None else 0.82
                    )
                    rho_mf_dyn_full = obm_filtrate_density(
                        t_full, p_full, base_oil_density=base_mf
                    )
                    rho_mf_full = np.where(
                        np.isfinite(rho_mf_dyn_full) & (rho_mf_dyn_full > 0),
                        rho_mf_dyn_full,
                        base_mf,
                    )
                    rho_mf_app_full = hydrocarbon_apparent_density(
                        rho_mf_full, fluid_type="oil"
                    )
                    hi_mf_full = np.full(
                        len(df),
                        float(req.hi_mf) if req.hi_mf is not None else 1.0,
                        dtype=float,
                    )
                    filtrate_source = f"mud_filtrate:{shared_mud_type}"
                else:
                    sal_ppm_x = float(
                        shared_mf_salinity
                        if shared_mf_salinity is not None
                        else req.salinity_ppm
                    )
                    sal_frac_x = max(0.0, min(0.35, sal_ppm_x / 1_000_000.0))
                    rho_dyn_w = brine_density(t_full, p_full, sal_ppm_x)
                    if shared_mf_density is not None:
                        rho_surf_w = float(brine_density(25.0, 0.1013, sal_ppm_x))
                        scale_w = (
                            float(shared_mf_density) / rho_surf_w
                            if np.isfinite(rho_surf_w) and rho_surf_w > 0
                            else 1.0
                        )
                        rho_mf_full = np.where(
                            np.isfinite(rho_dyn_w) & (rho_dyn_w > 0),
                            rho_dyn_w * scale_w,
                            float(shared_mf_density),
                        )
                    else:
                        rho_mf_full = rho_dyn_w
                    rho_mf_app_full = brine_apparent_density(rho_mf_full, sal_ppm_x)
                    hi_mf_full = (
                        np.full(len(df), float(req.hi_mf), dtype=float)
                        if req.hi_mf is not None
                        else rho_mf_full * (1.0 - sal_frac_x)
                    )
                    filtrate_source = "mud_filtrate:WBM"
                fluid_curves["RHO_MF"] = np.asarray(rho_mf_full, dtype=float)
                fluid_curves["RHO_MF_APP"] = np.asarray(rho_mf_app_full, dtype=float)
                fluid_curves["HI_MF"] = np.asarray(hi_mf_full, dtype=float)
                rho_fl_angle_ref = (
                    fluid_curves["RHO_MF_APP"]
                    if req.use_apparent_elec_density
                    else fluid_curves["RHO_MF"]
                )
                hi_fl_angle_ref = fluid_curves["HI_MF"]
            else:
                rho_fl_angle_ref = (
                    fluid_curves["RHO_W_APP"]
                    if req.use_apparent_elec_density
                    else fluid_curves["RHO_W"]
                )
                hi_fl_angle_ref = fluid_curves["HI_W"]
                filtrate_source = "formation_brine"

            rho_hc_angle_ref = (
                fluid_curves["RHO_H_APP"]
                if req.use_apparent_elec_density
                else fluid_curves["RHO_H"]
            )
            corr_angle = neu_den_xplot_hc_correction_angle(
                rho_water=rho_fl_angle_ref,
                rho_hc=rho_hc_angle_ref,
                HI_hc=fluid_curves["HI_H"],
                HI_water=hi_fl_angle_ref,
            )
            if not np.isfinite(corr_angle).any():
                raise ValueError(
                    "Dynamic fluid modeling produced no finite correction angles."
                )
        elif req.corr_angle is not None:
            corr_angle = float(req.corr_angle)
            rho_fl_angle_ref = float(req.rho_water)
            rho_hc_angle_ref = float(req.rho_hc)
        else:
            rho_fl_angle_ref = float(req.rho_water)
            rho_hc_angle_ref = float(req.rho_hc)
            corr_angle = neu_den_xplot_hc_correction_angle(
                rho_water=rho_fl_angle_ref,
                rho_hc=rho_hc_angle_ref,
                HI_hc=_resolve_constant_hi_hc(req),
            )

        nphi_hc_full = pd.Series(np.nan, index=df.index, dtype=float)
        rhob_hc_full = pd.Series(np.nan, index=df.index, dtype=float)
        hc_flag_full = pd.Series(np.nan, index=df.index, dtype=float)
        invaded_saturation_full = pd.Series(np.nan, index=df.index, dtype=float)

        # Resolve coal and badhole exclusion masks up front (including manual overrides)
        # so neither coal seams nor washout/badhole intervals are ever HC-corrected.
        baseline_coal, coal_summary = _resolve_baseline_coal_mask_with_diagnostics(
            df,
            enable_coal_flagging=bool(req.enable_coal_flagging),
            **_coal_kwargs_from_req(req),
        )
        if (
            not req.enable_coal_flagging
            and not baseline_coal.any()
            and not any(c in df.columns for c in ("COAL_FLAG_BASE", "COAL_FLAG_RAW"))
        ):
            for col in ("COAL_FLAG", "VCOAL"):
                if col in df.columns:
                    s = pd.to_numeric(df[col], errors="coerce")
                    if s.notna().any():
                        baseline_coal = (s.fillna(0.0) >= 0.5).astype(bool)
                        break

        bh_mode = (req.badhole_treatment or "none").strip().lower()
        baseline_badhole = _resolve_baseline_badhole_mask(
            df, auto_detect_if_missing=(bh_mode != "none")
        )
        baseline_tight, baseline_tight_min, _ = (
            _resolve_baseline_tight_mask_with_diagnostics(
                df,
                enable_tight_flagging=bool(req.enable_tight_flagging),
                badhole_mask=baseline_badhole,
                coal_mask=baseline_coal,
                **_tight_kwargs_from_req(req),
            )
        )
        coal_mask, badhole_mask, tight_mask, _ = _apply_litho_manual_overrides(
            df,
            baseline_coal,
            baseline_badhole,
            baseline_tight,
            baseline_tight_min,
            req.manual_overrides,
            default_tight_mineral=req.tight_mineral,
        )
        exclude_mask = coal_mask | badhole_mask | tight_mask
        exclude_valid = exclude_mask.loc[valid_mask].to_numpy(dtype=bool)
        nphi_valid = nphi.loc[valid_mask].to_numpy(dtype=float)
        rhob_valid = rhob.loc[valid_mask].to_numpy(dtype=float)

        vsh_gr_s = _compute_vsh_from_request(df, req)
        # Keep NaN where GR is missing so those samples are skipped rather than
        # being corrected all the way to the clean-sand line.
        vsh_gr_arr: Optional[np.ndarray] = (
            vsh_gr_s.loc[valid_mask].to_numpy(dtype=float)
            if vsh_gr_s.notna().any()
            else None
        )

        # Auto-select Segesman-Liu lithology coefficient K for carbonate when user left default 1.0
        eff_lith_k = float(req.lithology_coeff)
        if (
            abs(eff_lith_k - 1.0) < 1e-6
            and str(req.model or "").strip().lower() == "carbonate"
        ):
            eff_lith_k = 1.173 if float(req.dry_sand_point[1]) >= 2.80 else 1.046

        corr_angle_for_valid = (
            np.asarray(corr_angle, dtype=float)[valid_mask.to_numpy()]
            if np.ndim(corr_angle) > 0
            else corr_angle
        )
        rho_fl_ref_valid = (
            np.asarray(rho_fl_angle_ref, dtype=float)[valid_mask.to_numpy()]
            if np.ndim(rho_fl_angle_ref) > 0
            else float(rho_fl_angle_ref)
        )
        rho_hc_ref_valid = (
            np.asarray(rho_hc_angle_ref, dtype=float)[valid_mask.to_numpy()]
            if np.ndim(rho_hc_angle_ref) > 0
            else float(rho_hc_angle_ref)
        )
        nphi_c, rhob_c, hc_flag = neu_den_xplot_hc_correction(
            nphi_valid,
            rhob_valid,
            vsh_gr=vsh_gr_arr,
            dry_min1_point=req.dry_sand_point,
            dry_clay_point=req.dry_clay_point,
            water_point=req.water_point,
            corr_angle=corr_angle_for_valid,
            buffer=req.buffer,
            target_mode=req.target_mode,
            flag_mode=req.flag_mode,
            vsh_tol=req.vsh_tol,
            dry_silt_point=req.dry_silt_point,
            model=req.model,
            shale_cutoff=req.shale_cutoff,
            max_shc=req.max_shc,
            rho_fluid_ref=rho_fl_ref_valid,
            rho_hc_ref=rho_hc_ref_valid,
        )
        # Count crossplot points capped by the physical max_shc guardrail
        shc_capped_count = 0
        if req.correction_method == "crossplot" and req.max_shc is not None:
            r_fl_b = np.broadcast_to(
                np.asarray(rho_fl_ref_valid, dtype=float), nphi_valid.shape
            )
            r_hc_b = np.broadcast_to(
                np.asarray(rho_hc_ref_valid, dtype=float), nphi_valid.shape
            )
            vsh_b = (
                np.clip(np.where(np.isfinite(vsh_gr_arr), vsh_gr_arr, 0.0), 0.0, 1.0)
                if vsh_gr_arr is not None
                else np.zeros_like(nphi_valid)
            )
            rho_ma_b = (1.0 - vsh_b) * float(req.dry_sand_point[1]) + vsh_b * float(
                req.dry_clay_point[1]
            )
            rho_fl_min_b = (1.0 - float(req.max_shc)) * r_fl_b + float(
                req.max_shc
            ) * r_hc_b
            phi_b = np.clip(
                (rho_ma_b - rhob_valid) / np.maximum(rho_ma_b - rho_fl_min_b, 0.1),
                0.0,
                0.60,
            )
            max_dr_b = phi_b * float(req.max_shc) * np.maximum(r_fl_b - r_hc_b, 0.0)
            dr_applied = rhob_c - rhob_valid
            shc_capped_count = int(
                (
                    (hc_flag >= 0.5)
                    & (~exclude_valid)
                    & (max_dr_b > 1e-4)
                    & (dr_applied >= max_dr_b - 1e-4)
                ).sum()
            )
        if exclude_valid.any():
            nphi_c = np.where(exclude_valid, nphi_valid, nphi_c)
            rhob_c = np.where(exclude_valid, rhob_valid, rhob_c)
            hc_flag = np.where(exclude_valid, 0.0, hc_flag)
        correction_angles = (
            np.where(exclude_valid, np.nan, corr_angle_for_valid)
            if np.ndim(corr_angle_for_valid) > 0 and exclude_valid.any()
            else corr_angle_for_valid
        )
        if req.correction_method == "invaded_zone_standard":
            eff_mf_density = shared_mf_density
            eff_mf_salinity = shared_mf_salinity
            eff_mud_type = shared_mud_type
            if eff_mud_type in ("OBM", "SBM"):
                if eff_mf_density is None:
                    eff_mf_density = 0.82
                if eff_mf_salinity is None:
                    eff_mf_salinity = 0.0
            if eff_mf_density is None:
                raise ValueError(
                    "Standard invaded-zone correction requires mud-filtrate density "
                    "in well metadata or hole sections (g/cc)."
                )
            if eff_mf_salinity is None:
                raise ValueError(
                    "Standard invaded-zone correction requires mud-filtrate salinity "
                    "in well metadata or hole sections (ppm)."
                )
            rho_hc_for_valid = (
                fluid_curves["RHO_H"][valid_mask.to_numpy()]
                if req.mode == "dynamic"
                else np.full(int(valid_mask.sum()), req.rho_hc, dtype=float)
            )
            explicit_hi_override = (
                float(req.hi_hc_override)
                if req.hi_hc_override is not None
                else (float(req.hi_hc) if req.hi_hc is not None else None)
            )
            hi_hc_for_valid = (
                fluid_curves["HI_H"][valid_mask.to_numpy()]
                if req.mode == "dynamic"
                else explicit_hi_override
            )
            rho_mf_for_valid: Any = eff_mf_density
            hi_mf_for_valid: Any = req.hi_mf
            if req.mode == "dynamic":
                t_val = fluid_curves["TEMP_FL"][valid_mask.to_numpy()]
                p_val = fluid_curves["PRES_FL"][valid_mask.to_numpy()]
                if eff_mud_type in ("OBM", "SBM"):
                    rho_mf_dyn = obm_filtrate_density(
                        t_val, p_val, base_oil_density=float(eff_mf_density)
                    )
                    rho_mf_for_valid = np.where(
                        np.isfinite(rho_mf_dyn) & (rho_mf_dyn > 0),
                        rho_mf_dyn,
                        float(eff_mf_density),
                    )
                    if hi_mf_for_valid is None:
                        hi_mf_for_valid = 1.0
                else:
                    sal_ppm_mf = float(eff_mf_salinity)
                    sal_frac_mf = max(0.0, min(0.35, sal_ppm_mf / 1_000_000.0))
                    rho_surf_ref = float(brine_density(25.0, 0.1013, sal_ppm_mf))
                    rho_dyn_raw = brine_density(t_val, p_val, sal_ppm_mf)
                    scale = (
                        float(eff_mf_density) / rho_surf_ref
                        if np.isfinite(rho_surf_ref) and rho_surf_ref > 0
                        else 1.0
                    )
                    rho_mf_dyn = rho_dyn_raw * scale
                    rho_mf_for_valid = np.where(
                        np.isfinite(rho_mf_dyn) & (rho_mf_dyn > 0),
                        rho_mf_dyn,
                        float(eff_mf_density),
                    )
                    if hi_mf_for_valid is None:
                        hi_mf_for_valid = rho_mf_for_valid * (1.0 - sal_frac_mf)
            vsh_target = (
                vsh_gr_arr
                if vsh_gr_arr is not None
                else np.zeros(int(valid_mask.sum()), dtype=float)
            )
            (
                nphi_c,
                rhob_c,
                invaded_saturation,
                correction_angles,
            ) = invaded_zone_hc_correction(
                nphi=nphi[valid_mask].to_numpy(dtype=float),
                rhob=rhob[valid_mask].to_numpy(dtype=float),
                vsh_gr=vsh_target,
                rho_hc=rho_hc_for_valid,
                rho_mf=rho_mf_for_valid,
                salinity_ppm=eff_mf_salinity,
                dry_sand_point=req.dry_sand_point,
                dry_clay_point=req.dry_clay_point,
                hc_flag=np.asarray(hc_flag) >= 0.5,
                lithology_coeff=eff_lith_k,
                target_mode=req.target_mode,
                mud_type=eff_mud_type,
                hi_mf=hi_mf_for_valid,
                dry_silt_point=req.dry_silt_point,
                model=req.model,
                hi_hc=hi_hc_for_valid,
                hc_fluid_type=req.hc_fluid_type,
                max_shc=req.max_shc,
                shale_cutoff=req.shale_cutoff,
                water_point=req.water_point,
            )
            invaded_saturation_full.loc[valid_mask] = invaded_saturation
        elif req.correction_method == "sxo_flushed_zone":
            # Direct flushed-zone (1 - Sxo) hydrocarbon stripping without VSH_GR anchoring.
            # Prefer a fresh Simandoux/OBM-aware SXO_EST from the continuous RHO_FL solver
            # so Sxo HC correction and RHO_FL density porosity stay in one unified fluid frame.
            eff_mud_type = shared_mud_type
            eff_mf_density_raw = shared_mf_density
            eff_mf_salinity = shared_mf_salinity
            sal_frac = (
                0.0
                if eff_mud_type in ("OBM", "SBM")
                else max(0.0, min(0.35, float(eff_mf_salinity or 0.0) / 1_000_000.0))
            )
            eff_rho_mf = (
                float(eff_mf_density_raw)
                if eff_mf_density_raw is not None
                else (0.82 if eff_mud_type in ("OBM", "SBM") else float(req.rho_water))
            )
            if eff_mud_type == "WBM" and sal_frac > 0.01 and eff_rho_mf <= 1.005:
                eff_rho_mf = max(eff_rho_mf, 1.0 + 0.73 * sal_frac)
            eff_hi_mf = (
                float(req.hi_mf)
                if req.hi_mf is not None
                else (
                    1.0
                    if eff_mud_type in ("OBM", "SBM")
                    else eff_rho_mf * (1.0 - sal_frac)
                )
            )
            sxo_arr = None
            try:
                contacts_sxo: List[Dict[str, Any]] = []
                try:
                    with get_db() as c_sxo_sess:
                        c_sxo_proj = db_objects.Project.load(
                            c_sxo_sess, project_id=project_id
                        )
                        c_sxo_well = c_sxo_proj.get_well(
                            resolve_db_well_name(project_id, well_name)
                        )
                        cdf_sxo = c_sxo_well.get_fluid_contacts()
                        if isinstance(cdf_sxo, pd.DataFrame) and not cdf_sxo.empty:
                            contacts_sxo = cdf_sxo.to_dict(orient="records")
                except Exception:
                    contacts_sxo = []
                fd_cfg_sxo = (
                    req.fluid_density
                    if (
                        req.fluid_density is not None
                        and req.fluid_density.mode != "static"
                    )
                    else FluidDensityConfig(
                        mode="continuous",
                        mud_type=eff_mud_type,
                        mud_salinity_ppm=eff_mf_salinity,
                        obm_filtrate_density=(
                            float(eff_rho_mf)
                            if eff_mud_type in ("OBM", "SBM")
                            else 0.82
                        ),
                        temp_grad=req.temp_grad,
                        surf_temp=req.surf_temp,
                        pres_grad=req.pres_grad,
                        surf_pres=req.surf_pres,
                        gas_gravity=req.gas_gravity,
                        oil_api=req.oil_api,
                        gor_scf_stb=float(req.gor) / SCF_STB_TO_SM3_SM3,
                        water_salinity_ppm=req.salinity_ppm,
                        shale_vsh_cutoff=float(req.shale_cutoff or 0.50),
                    )
                )
                vsh_clean_sxo = (
                    np.clip(
                        np.where(np.isfinite(vsh_gr_arr), vsh_gr_arr, 0.0), 0.0, 1.0
                    )
                    if vsh_gr_arr is not None
                    else np.zeros(len(rhob_valid), dtype=float)
                )
                rho_ma_sxo_est = (1.0 - vsh_clean_sxo) * float(
                    req.dry_sand_point[1]
                ) + vsh_clean_sxo * float(req.dry_clay_point[1])
                sxo_rho_res = _compute_continuous_rho_fluid(
                    df=df.loc[valid_mask],
                    depth=df.loc[valid_mask, "DEPTH"],
                    rhob_v=rhob_valid,
                    rho_ma=rho_ma_sxo_est,
                    cfg=fd_cfg_sxo,
                    well_header=well_header_hc,
                    contacts=contacts_sxo,
                    badhole_mask=badhole_mask.loc[valid_mask],
                    hole_sections=hs_hc_shared,
                    vshale=vsh_gr_arr,
                    project_id=project_id,
                    tvd_m_override=(
                        tvd_m[valid_mask.to_numpy()] if tvd_m is not None else None
                    ),
                )
                cand_sxo_fresh = np.asarray(sxo_rho_res["SXO_EST"], dtype=float)
                if np.isfinite(cand_sxo_fresh).any():
                    sxo_arr = cand_sxo_fresh
            except Exception as exc_sxo:
                logger.debug(
                    f"HC Sxo: inline continuous SXO_EST unavailable, falling back: {exc_sxo}"
                )
            if sxo_arr is None and "SXO_EST" in df.columns:
                cand_sxo = pd.to_numeric(
                    df.loc[valid_mask, "SXO_EST"], errors="coerce"
                ).to_numpy(dtype=float)
                if np.isfinite(cand_sxo).any():
                    sxo_arr = cand_sxo
            if sxo_arr is None:
                # Fallback: derive Sxo via Archie (WBM RXO + ENV_RMF) or Poupon (RT + ENV_RW)
                rho_ma_s = float(req.dry_sand_point[1])
                phi_est = np.clip(
                    (rho_ma_s - rhob_valid) / max(rho_ma_s - eff_rho_mf, 0.1),
                    0.02,
                    0.60,
                )
                rxo_col = (
                    next(
                        (
                            c
                            for c in (
                                "RXO",
                                "RXOZ",
                                "MSFL",
                                "RXO_EST",
                                "RMLL",
                                "MLL",
                                "MCFL",
                                "RS",
                                "RSHAL",
                                "RSHA",
                                "LLS",
                                "SFL",
                                "RLA1",
                            )
                            if c in df.columns
                            and (
                                pd.to_numeric(df.loc[valid_mask, c], errors="coerce")
                                > 0
                            ).any()
                        ),
                        None,
                    )
                    if eff_mud_type == "WBM"
                    else None
                )
                rmf_col = (
                    "ENV_RMF"
                    if (eff_mud_type == "WBM" and "ENV_RMF" in df.columns)
                    else None
                )
                rt_fallback_col = next(
                    (
                        c
                        for c in (
                            "RT_ENV_CORR",
                            *Config.CANONICAL_CURVE_ALIASES.get("RT", ("RT",)),
                        )
                        if c in df.columns
                        and (
                            pd.to_numeric(df.loc[valid_mask, c], errors="coerce") > 0
                        ).any()
                    ),
                    None,
                )
                if rxo_col and rmf_col:
                    rxo_v = pd.to_numeric(
                        df.loc[valid_mask, rxo_col], errors="coerce"
                    ).to_numpy(dtype=float)
                    rmf_v = pd.to_numeric(
                        df.loc[valid_mask, rmf_col], errors="coerce"
                    ).to_numpy(dtype=float)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        sxo_arr = np.clip(
                            (rmf_v / (phi_est**2 * np.maximum(rxo_v, 0.01))) ** 0.5,
                            0.0,
                            1.0,
                        )
                elif rt_fallback_col and "ENV_RW" in df.columns:
                    rt_v = pd.to_numeric(
                        df.loc[valid_mask, rt_fallback_col], errors="coerce"
                    ).to_numpy(dtype=float)
                    rw_v = pd.to_numeric(
                        df.loc[valid_mask, "ENV_RW"], errors="coerce"
                    ).to_numpy(dtype=float)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        sw_v = np.clip(
                            (rw_v / (phi_est**2 * np.maximum(rt_v, 0.01))) ** 0.5,
                            0.02,
                            1.0,
                        )
                        sxo_arr = (
                            sw_v
                            if eff_mud_type in ("OBM", "SBM")
                            else np.clip(sw_v**0.2, sw_v, 1.0)
                        )
            if sxo_arr is None or not np.isfinite(sxo_arr).any():
                raise ValueError(
                    "Flushed-zone Sxo hydrocarbon correction requires SXO_EST, or "
                    "RXO/RXO_EST + ENV_RMF (or RT + ENV_RW). Run Borehole Environmental "
                    "Corrections or Continuous Fluid Density first."
                )
            eff_rho_mf_sxo: Any = eff_rho_mf
            eff_hi_mf_sxo: Any = eff_hi_mf
            if req.mode == "dynamic":
                t_val = fluid_curves["TEMP_FL"][valid_mask.to_numpy()]
                p_val = fluid_curves["PRES_FL"][valid_mask.to_numpy()]
                if eff_mud_type in ("OBM", "SBM"):
                    rho_mf_dyn = obm_filtrate_density(
                        t_val, p_val, base_oil_density=float(eff_rho_mf)
                    )
                    eff_rho_mf_sxo = np.where(
                        np.isfinite(rho_mf_dyn) & (rho_mf_dyn > 0),
                        rho_mf_dyn,
                        float(eff_rho_mf),
                    )
                    if req.hi_mf is None:
                        eff_hi_mf_sxo = 1.0
                else:
                    sal_ppm_sxo = float(eff_mf_salinity or 0.0)
                    rho_surf_ref = float(brine_density(25.0, 0.1013, sal_ppm_sxo))
                    rho_dyn_raw = brine_density(t_val, p_val, sal_ppm_sxo)
                    scale = (
                        float(eff_rho_mf) / rho_surf_ref
                        if np.isfinite(rho_surf_ref) and rho_surf_ref > 0
                        else 1.0
                    )
                    rho_mf_dyn = rho_dyn_raw * scale
                    eff_rho_mf_sxo = np.where(
                        np.isfinite(rho_mf_dyn) & (rho_mf_dyn > 0),
                        rho_mf_dyn,
                        float(eff_rho_mf),
                    )
                    if req.hi_mf is None:
                        eff_hi_mf_sxo = eff_rho_mf_sxo * (1.0 - sal_frac)
                # In dynamic mode, pass BOTH apparent electron densities so exact live-oil/gas
                # w_H from estimate_fluid_properties is preserved without double conversion.
                rho_mf_app_sxo = (
                    hydrocarbon_apparent_density(eff_rho_mf_sxo, fluid_type="oil")
                    if eff_mud_type in ("OBM", "SBM")
                    else brine_apparent_density(
                        eff_rho_mf_sxo, float(eff_mf_salinity or 0.0)
                    )
                )
                rho_hc_sxo_in = fluid_curves["RHO_H_APP"][valid_mask.to_numpy()]
                use_app_inside_sxo = False
                rho_mf_sxo_in = rho_mf_app_sxo
            else:
                rho_mf_sxo_in = eff_rho_mf_sxo
                rho_hc_sxo_in = float(req.rho_hc)
                use_app_inside_sxo = True
            hi_hc_v = (
                fluid_curves["HI_H"][valid_mask.to_numpy()]
                if req.mode == "dynamic"
                else _resolve_constant_hi_hc(req)
            )
            nphi_c, rhob_c, hc_flag, shc_inv = sxo_hc_correction(
                nphi=nphi_valid,
                rhob=rhob_valid,
                sxo=sxo_arr,
                rho_ma=float(req.dry_sand_point[1]),
                rho_mf=rho_mf_sxo_in,
                hi_mf=eff_hi_mf_sxo,
                rho_hc=rho_hc_sxo_in,
                hi_hc=hi_hc_v,
                use_apparent_hc_density=use_app_inside_sxo,
                lithology_coeff=eff_lith_k,
                vsh=vsh_gr_arr,
                rhob_sh=float(req.dry_clay_point[1]),
                shale_cutoff=req.shale_cutoff,
                mud_type=eff_mud_type,
                salinity_ppm=float(eff_mf_salinity or 0.0),
                hc_fluid_type=req.hc_fluid_type,
            )
            if exclude_valid.any():
                nphi_c = np.where(exclude_valid, nphi_valid, nphi_c)
                rhob_c = np.where(exclude_valid, rhob_valid, rhob_c)
                hc_flag = np.where(exclude_valid, 0.0, hc_flag)
                shc_inv = np.where(exclude_valid, np.nan, shc_inv)
            invaded_saturation_full.loc[valid_mask] = shc_inv
            d_n = np.asarray(nphi_c, dtype=float) - nphi_valid
            d_r = np.asarray(rhob_c, dtype=float) - rhob_valid
            correction_angles = np.where(
                np.asarray(hc_flag) >= 0.5, np.degrees(np.arctan2(d_r, d_n)), np.nan
            )

        nphi_hc_full.loc[valid_mask] = np.asarray(nphi_c, dtype=float)
        rhob_hc_full.loc[valid_mask] = np.asarray(rhob_c, dtype=float)
        hc_flag_full.loc[valid_mask] = np.asarray(hc_flag, dtype=float)

        # Preserve original pre-HC NPHI/RHOB values across all coal and badhole intervals.
        if exclude_mask.any():
            nphi_hc_full.loc[exclude_mask] = nphi.loc[exclude_mask]
            rhob_hc_full.loc[exclude_mask] = rhob.loc[exclude_mask]
            hc_flag_full.loc[exclude_mask] = 0.0
            invaded_saturation_full.loc[exclude_mask] = np.nan

        out_cols_dict: Dict[str, Any] = {
            "DEPTH": df["DEPTH"],
            "NPHI_HC": nphi_hc_full,
            "RHOB_HC": rhob_hc_full,
            "HC_FLAG": hc_flag_full,
        }
        if req.correction_method in ("invaded_zone_standard", "sxo_flushed_zone"):
            out_cols_dict["SHC_INV"] = invaded_saturation_full
        for curve_name, curve_values in fluid_curves.items():
            out_cols_dict[curve_name] = pd.Series(
                curve_values, index=df.index, dtype=float
            )
        if vsh_gr_s.notna().any():
            out_cols_dict["VSH_GR"] = vsh_gr_s
        out_df = pd.DataFrame(out_cols_dict)

        hc_active = valid_mask & (hc_flag_full >= 0.5)
        n_valid = int(valid_mask.sum())
        n_hc = int(hc_active.sum())
        n_hc_shifted = (
            int(
                (
                    ((nphi_hc_full.loc[hc_active] - nphi.loc[hc_active]).abs() > 1e-4)
                    | ((rhob_hc_full.loc[hc_active] - rhob.loc[hc_active]).abs() > 1e-4)
                ).sum()
            )
            if n_hc > 0
            else 0
        )
        mean_vsh_gr_hc = (
            round(float(vsh_gr_s.loc[hc_active].mean()), 4)
            if (n_hc > 0 and vsh_gr_s.loc[hc_active].notna().any())
            else None
        )
        mean_dnphi = (
            round(float((nphi_hc_full.loc[hc_active] - nphi.loc[hc_active]).mean()), 4)
            if n_hc > 0
            else 0.0
        )
        mean_drhob = (
            round(float((rhob_hc_full.loc[hc_active] - rhob.loc[hc_active]).mean()), 4)
            if n_hc > 0
            else 0.0
        )
        finite_corr_angles = np.asarray(correction_angles, dtype=float)
        finite_corr_angles = finite_corr_angles[np.isfinite(finite_corr_angles)]
        if finite_corr_angles.size == 0:
            fallback_angles = np.asarray(corr_angle, dtype=float)
            fallback_angles = fallback_angles[np.isfinite(fallback_angles)]
            mean_corr_angle = (
                float(np.mean(fallback_angles)) if fallback_angles.size else 0.0
            )
        else:
            mean_corr_angle = float(np.mean(finite_corr_angles))

        def _median_fluid(key: str, digits: int = 3) -> Optional[float]:
            if key not in fluid_curves:
                return None
            vals = np.asarray(fluid_curves[key], dtype=float)[valid_mask.to_numpy()]
            vals = vals[np.isfinite(vals)]
            return round(float(np.median(vals)), digits) if vals.size > 0 else None

        sand_line_angle_deg = float(
            np.degrees(
                np.arctan2(
                    float(req.dry_sand_point[1]) - float(req.water_point[1]),
                    float(req.dry_sand_point[0]) - float(req.water_point[0]),
                )
            )
        )
        ang_diff_mod = abs(mean_corr_angle - sand_line_angle_deg) % 180.0
        angle_to_sand_line_deg = round(min(ang_diff_mod, 180.0 - ang_diff_mod), 1)
        ray_conditioning_status = (
            "ill_conditioned"
            if angle_to_sand_line_deg < 15.0
            else ("marginal" if angle_to_sand_line_deg < 25.0 else "good")
        )

        qc_assertions = _evaluate_hc_qc_assertions(
            nphi_raw=nphi.loc[valid_mask],
            rhob_raw=rhob.loc[valid_mask],
            nphi_hc=nphi_hc_full.loc[valid_mask],
            rhob_hc=rhob_hc_full.loc[valid_mask],
            hc_flag=hc_flag_full.loc[valid_mask],
            shc_inv=(
                invaded_saturation_full.loc[valid_mask]
                if req.correction_method
                in ("invaded_zone_standard", "sxo_flushed_zone")
                else None
            ),
            vsh_gr=vsh_gr_s.loc[valid_mask] if vsh_gr_s.notna().any() else None,
            correction_method=req.correction_method,
            angle_to_sand_line_deg=angle_to_sand_line_deg,
            shc_capped_count=shc_capped_count,
            max_shc=req.max_shc,
        )
        hc_summary = {
            "correction_method": req.correction_method,
            "mode": req.mode,
            "filtrate_source": filtrate_source,
            "tvd_source": tvd_source,
            "tvd_unit": tvd_unit_resolved,
            "tvd_valid_pct": tvd_valid_pct,
            "temp_source": temp_source,
            "temp_curve_pct": temp_curve_pct,
            "pres_source": pres_source,
            "pres_curve_pct": pres_curve_pct,
            "phase_source": phase_source,
            "oil_pct": oil_pct,
            "gas_pct": gas_pct,
            "median_temp_c": _median_fluid("TEMP_FL", 1),
            "median_pres_mpa": _median_fluid("PRES_FL", 2),
            "median_rho_w": _median_fluid("RHO_W", 3),
            "median_rho_w_app": _median_fluid("RHO_W_APP", 3),
            "median_rho_mf": _median_fluid(
                "RHO_MF_APP" if req.use_apparent_elec_density else "RHO_MF", 3
            ),
            "median_hi_mf": _median_fluid("HI_MF", 3),
            "median_hi_w": _median_fluid("HI_W", 3),
            "median_rho_h": _median_fluid(
                "RHO_H_APP" if req.use_apparent_elec_density else "RHO_H", 3
            ),
            "median_hi_h": _median_fluid("HI_H", 3),
            "fluid_systems_applied": fluid_systems_meta,
            "corr_angle": round(mean_corr_angle, 2),
            "angle_to_sand_line_deg": angle_to_sand_line_deg,
            "ray_conditioning_status": ray_conditioning_status,
            "shc_capped_count": shc_capped_count,
            "max_shc": float(req.max_shc),
            "hc_flagged_count": n_hc,
            "hc_shifted_count": n_hc_shifted,
            "coal_excluded_count": int((valid_mask & coal_mask).sum()),
            "badhole_excluded_count": int(
                (valid_mask & badhole_mask & (~coal_mask)).sum()
            ),
            "valid_count": n_valid,
            "hc_flagged_pct": round((n_hc / n_valid) * 100.0, 1)
            if n_valid > 0
            else 0.0,
            "gr_clean": float(req.gr_clean) if req.gr_clean is not None else None,
            "gr_clay": float(req.gr_clay) if req.gr_clay is not None else None,
            "mean_vsh_gr_hc": mean_vsh_gr_hc,
            "mean_dnphi": mean_dnphi,
            "mean_drhob": mean_drhob,
            "mean_invaded_hc_saturation": (
                round(float(invaded_saturation_full.loc[hc_active].mean()), 4)
                if req.correction_method
                in ("invaded_zone_standard", "sxo_flushed_zone")
                and invaded_saturation_full.loc[hc_active].notna().any()
                else None
            ),
            "qc_assertions": qc_assertions,
        }

        save_cols = [
            c
            for c in (
                "NPHI_HC",
                "RHOB_HC",
                "HC_FLAG",
                "VSH_GR",
                "TEMP_FL",
                "PRES_FL",
                "RHO_W",
                "RHO_W_APP",
                "RHO_MF",
                "RHO_MF_APP",
                "HI_MF",
                "RHO_O",
                "RHO_G",
                "RHO_O_APP",
                "RHO_G_APP",
                "HI_W",
                "HI_O",
                "HI_G",
                "Z_FACTOR",
                "RHO_H",
                "RHO_H_APP",
                "HI_H",
                "SHC_INV",
            )
            if c in out_df.columns
        ]
        saved_rows = 0
        save_mask = valid_mask.copy()
        if tvd is not None:
            save_mask |= pd.Series(np.isfinite(tvd), index=df.index, dtype=bool)
        if req.save:
            save_df = out_df.loc[save_mask, ["DEPTH"] + save_cols]
            saved_rows = _save_curves_to_well(project_id, well_name, save_df)
        else:
            _update_in_memory_well_cache(
                project_id,
                well_name,
                out_df.loc[save_mask, ["DEPTH"] + save_cols],
            )

        stats_out = {
            "NPHI_HC": _curve_summary_stats(nphi_hc_full),
            "RHOB_HC": _curve_summary_stats(rhob_hc_full),
            "HC_FLAG": _curve_summary_stats(hc_flag_full),
        }
        if req.correction_method in ("invaded_zone_standard", "sxo_flushed_zone"):
            stats_out["SHC_INV"] = _curve_summary_stats(invaded_saturation_full)
        if "VSH_GR" in out_df.columns:
            stats_out["VSH_GR"] = _curve_summary_stats(out_df["VSH_GR"])
        for curve_name in fluid_curves:
            stats_out[curve_name] = _curve_summary_stats(out_df[curve_name])

        hc_inputs: Dict[str, tuple[str, Any]] = {}
        for role, col in (
            ("density", "RHOB"),
            ("neutron", "NPHI"),
            ("gamma_ray", "GR"),
            ("resistivity", "RT"),
        ):
            if col in df.columns:
                hc_inputs[role] = (col, df[col])
        hc_warnings: List[str] = []
        if hc_summary and isinstance(hc_summary, dict) and hc_summary.get("warnings"):
            hc_warnings.extend(str(w) for w in hc_summary["warnings"][:5])
        hc_provenance = record_workspace_calc_provenance(
            project_id=project_id,
            well_name=well_name,
            module="hc_correction",
            method=str(req.correction_method or "crossplot"),
            persist=bool(req.save),
            ssot_anchor="method-hc-correction-modes",
            ssot_anchors=[
                "method-hc-correction-modes",
                "method-hc-pt-profiles",
                "method-hc-target-modes",
                "sw-step-3-litho-poro",
            ],
            params_used={
                **extract_provenance_params_from_request(req),
                "correction_method": {"value": req.correction_method, "origin": "user"},
                "mean_corr_angle_deg": {
                    "value": round(mean_corr_angle, 2),
                    "origin": "calibrated",
                },
                "hc_flag_mode": {
                    "value": getattr(req, "flag_mode", "strict"),
                    "origin": "user",
                },
                "use_fluid_systems": {
                    "value": bool(getattr(req, "use_fluid_systems", False)),
                    "origin": "fluid_system"
                    if getattr(req, "use_fluid_systems", False)
                    else "user",
                },
            },
            input_series=hc_inputs,
            output_series={
                "RHOB_HC": rhob_hc_full,
                "NPHI_HC": nphi_hc_full,
                "HC_FLAG": hc_flag_full,
            },
            output_curve_names=list(save_cols),
            units={"mean_corr_angle_deg": "deg", "RHOB_HC": "g/cm3", "NPHI_HC": "v/v"},
            qc=compute_qc_counts(hc_flag_full),
            warnings=hc_warnings,
            scope=build_scope_metadata(
                min_depth=req.min_depth,
                max_depth=req.max_depth,
                zones=req.zones,
                n_rows=len(df),
            ),
            datum={"tvd_source": "TVD" if tvd is not None else "MD"},
        )
        return {
            "well_name": well_name,
            "corr_angle": round(mean_corr_angle, 3),
            "hc_summary": hc_summary,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats_out,
            "provenance": hc_provenance,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"HC correction failed: {e}") from e


@router.post(
    "/wells/{well_name}/den_correction",
    summary="Compute depth-aligned bulk density correction (den_correction) from NPHI and calibrated VSH_GR",
)
def workspace_den_correction(
    project_id: int, well_name: str, req: WorkspaceDenCorrectionRequest
) -> Dict[str, Any]:
    """Reconstruct RHOB from NPHI and calibrated VSH_GR using den_correction."""
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _apply_qc_weighted_inputs(df, req)
        nphi, rhob = _select_nphi_rhob(
            df,
            use_hc_corrected=False,
            use_imputed=bool(getattr(req, "use_imputed_logs", False)),
        )
        valid_mask = nphi.notna() & rhob.notna()
        if not valid_mask.any():
            raise ValueError(
                "No valid NPHI and RHOB pairs found in the selected interval"
            )

        vsh_gr_s = _compute_vsh_from_request(df, req)
        if not vsh_gr_s.notna().any():
            raise ValueError(
                "GR, CGR, or VSH_GR curve is required to run density correction (den_correction)"
            )

        rho_w = float(req.rho_water)
        if req.sync_endpoints:
            rho_ma_val, phin_sh_val, phid_sh_val = den_correction_params_from_endpoints(
                req.dry_sand_point, req.dry_clay_point, rho_water=rho_w
            )
        else:
            rho_ma_val = float(req.rho_ma)
            phin_sh_val = float(req.phin_sh)
            phid_sh_val = float(req.phid_sh)

        # Samples already hydrocarbon-corrected are protected: den_correction assumes
        # water-filled NPHI, and gas-depressed NPHI would synthesize too-dense RHOB.
        if req.protect_hc_rows and "HC_FLAG" in df.columns:
            hc_prev_mask = (
                pd.to_numeric(df["HC_FLAG"], errors="coerce").fillna(0.0) >= 0.5
            )
        else:
            hc_prev_mask = pd.Series(False, index=df.index, dtype=bool)

        if req.enable_coal_flagging:
            coal_mask = _compute_coal_mask(
                df,
                enable_coal_flagging=True,
                **_coal_kwargs_from_req(req),
            )
        else:
            coal_mask = pd.Series(False, index=df.index, dtype=bool)

        scope_mode = (req.scope or "vsh_mismatch").strip().lower()
        if scope_mode == "badhole_only":
            badhole_mask = _resolve_badhole_mask(df, auto_detect_if_missing=True)
            active_mask = valid_mask & (~coal_mask) & badhole_mask & vsh_gr_s.notna()
        elif scope_mode == "vsh_mismatch":
            badhole_mask = _resolve_badhole_mask(df, auto_detect_if_missing=False)
            A = req.dry_sand_point
            C = req.dry_clay_point
            D = (1.0, rho_w)
            # Bulk clay volume from the matrix-clay-water triangle (same convention
            # as VSH_GR and den_correction; independent of endpoint ordering).
            _, vcl_dn_np = nd_triangle_coords(
                nphi.loc[valid_mask].to_numpy(dtype=float),
                rhob.loc[valid_mask].to_numpy(dtype=float),
                A,
                C,
                D,
            )
            vsh_dn_raw = pd.Series(np.nan, index=df.index, dtype=float)
            vsh_dn_raw.loc[valid_mask] = np.clip(vcl_dn_np, 0.0, 1.0)
            mismatch_mask = (vsh_dn_raw - vsh_gr_s).abs() >= float(
                req.vsh_mismatch_threshold
            )
            active_mask = (
                valid_mask
                & (~coal_mask)
                & (badhole_mask | mismatch_mask)
                & vsh_gr_s.notna()
            )
        else:
            active_mask = valid_mask & (~coal_mask) & vsh_gr_s.notna()
        active_mask = active_mask & (~hc_prev_mask)

        nphi_hc_full = nphi.copy()
        rhob_hc_full = rhob.copy()
        den_flag_full = pd.Series(0.0, index=df.index, dtype=float)
        hc_flag_full = pd.Series(0.0, index=df.index, dtype=float)
        if hc_prev_mask.any():
            # Preserve previous hydrocarbon correction results
            hc_flag_full.loc[hc_prev_mask] = 1.0
            for col, target in (("NPHI_HC", nphi_hc_full), ("RHOB_HC", rhob_hc_full)):
                if col in df.columns:
                    prev = pd.to_numeric(df[col], errors="coerce")
                    keep = hc_prev_mask & prev.notna()
                    target.loc[keep] = prev.loc[keep]

        if active_mask.any():
            nphi_act = nphi.loc[active_mask].to_numpy(dtype=float)
            vsh_act = vsh_gr_s.loc[active_mask].to_numpy(dtype=float)
            rhob_rec = np.asarray(
                den_correction(
                    nphi_act,
                    vsh_gr=vsh_act,
                    phin_sh=phin_sh_val,
                    phid_sh=phid_sh_val,
                    rho_ma=rho_ma_val,
                    rho_water=rho_w,
                ),
                dtype=float,
            )
            rhob_hc_full.loc[active_mask] = np.clip(rhob_rec, 1.65, 2.98)
            den_flag_full.loc[active_mask] = 1.0

        out_cols_dict: Dict[str, Any] = {
            "DEPTH": df["DEPTH"],
            "NPHI_HC": nphi_hc_full,
            "RHOB_HC": rhob_hc_full,
            "RHOB_DEN_CORR": rhob_hc_full,
            "DEN_CORR_FLAG": den_flag_full,
            "HC_FLAG": hc_flag_full,
            "VSH_GR": vsh_gr_s,
        }
        out_df = pd.DataFrame(out_cols_dict)

        n_valid = int(valid_mask.sum())
        n_corr = int(active_mask.sum())
        drhob_s = rhob_hc_full.loc[active_mask] - rhob.loc[active_mask]
        mean_drhob = round(float(drhob_s.mean()), 4) if n_corr > 0 else 0.0
        mean_abs_drhob = round(float(drhob_s.abs().mean()), 4) if n_corr > 0 else 0.0
        mean_vsh_gr = (
            round(float(vsh_gr_s.loc[active_mask].mean()), 4) if n_corr > 0 else None
        )

        den_summary = {
            "scope": scope_mode,
            "sync_endpoints": bool(req.sync_endpoints),
            "corrected_count": n_corr,
            "hc_protected_count": int((valid_mask & hc_prev_mask).sum()),
            "valid_count": n_valid,
            "corrected_pct": round((n_corr / n_valid) * 100.0, 1)
            if n_valid > 0
            else 0.0,
            "rho_ma": round(rho_ma_val, 4),
            "phin_sh": round(phin_sh_val, 4),
            "phid_sh": round(phid_sh_val, 4),
            "gr_clean": float(req.gr_clean) if req.gr_clean is not None else None,
            "gr_clay": float(req.gr_clay) if req.gr_clay is not None else None,
            "mean_vsh_gr": mean_vsh_gr,
            "mean_drhob": mean_drhob,
            "mean_abs_drhob": mean_abs_drhob,
        }

        save_cols = [
            "NPHI_HC",
            "RHOB_HC",
            "RHOB_DEN_CORR",
            "DEN_CORR_FLAG",
            "HC_FLAG",
            "VSH_GR",
        ]
        saved_rows = 0
        if req.save:
            save_df = out_df.loc[valid_mask, ["DEPTH"] + save_cols]
            saved_rows = _save_curves_to_well(project_id, well_name, save_df)
        else:
            _update_in_memory_well_cache(
                project_id,
                well_name,
                out_df.loc[valid_mask, ["DEPTH"] + save_cols],
            )

        stats_out = {col: _curve_summary_stats(out_df[col]) for col in save_cols}
        return {
            "well_name": well_name,
            "den_summary": den_summary,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats_out,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Density correction failed: {e}"
        ) from e


def _resolve_active_matrix_endpoints_for_den_corr(
    req: Any, lith_model: str = ""
) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
    """Return endpoint-consistent (dry_matrix_point, dry_clay_point, rho_water) for den_correction."""
    lm = (lith_model or "").strip().lower()
    if hasattr(req, "fluid_point") and req.fluid_point and len(req.fluid_point) > 1:
        rho_w = float(req.fluid_point[1])
    else:
        rho_w = float(getattr(req, "rho_water", 1.0))

    if lm == "carbonate":
        carb_model = getattr(req, "carbonate_model", "double")
        carb_type = getattr(req, "carbonate_type", "limestone")
        if carb_model == "single" and carb_type == "dolostone":
            min1_pt = tuple(
                float(v) for v in getattr(req, "dry_dolo_point", (0.01, 2.87))
            )
        else:
            min1_pt = tuple(
                float(v) for v in getattr(req, "dry_calc_point", (0.0, 2.71))
            )
        raw_clay = getattr(req, "dry_clay_point", None)
        clay_n = (
            float(raw_clay[0])
            if (raw_clay and raw_clay[0] is not None)
            else float(Config.CARB_NEU_DEN_ENDPOINTS["DRY_CLAY_POINT"][0])
        )
        clay_r = (
            float(raw_clay[1])
            if (raw_clay and raw_clay[1] is not None)
            else float(Config.CARB_NEU_DEN_ENDPOINTS["DRY_CLAY_POINT"][1])
        )
        return (min1_pt[0], min1_pt[1]), (clay_n, clay_r), rho_w

    raw_sand = getattr(req, "dry_sand_point", (-0.02, 2.65))
    sand_n = float(raw_sand[0]) if (raw_sand and raw_sand[0] is not None) else -0.02
    sand_r = float(raw_sand[1]) if (raw_sand and raw_sand[1] is not None) else 2.65
    raw_clay = getattr(req, "dry_clay_point", (0.33, 2.7))
    clay_n = float(raw_clay[0]) if (raw_clay and raw_clay[0] is not None) else 0.33
    clay_r = float(raw_clay[1]) if (raw_clay and raw_clay[1] is not None) else 2.7
    return (sand_n, sand_r), (clay_n, clay_r), rho_w


def _sanitize_badhole_summary(
    summary: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Strip per-sample NumPy curve arrays from badhole QC summaries and sanitize for JSON.

    Library functions such as ``reconstruct_badhole_rhob`` attach per-depth
    ``*_PROVENANCE_MASK`` and ``*_RECON_UNCERTAINTY`` NumPy arrays for offline
    physics checks. Those arrays must not leak into FastAPI JSON summary metadata.
    """
    if not isinstance(summary, dict):
        return sanitize_json_value(summary)
    cleaned: Dict[str, Any] = {}
    for key, val in summary.items():
        if isinstance(val, np.ndarray) and (
            key.endswith("_PROVENANCE_MASK") or key.endswith("_RECON_UNCERTAINTY")
        ):
            continue
        if isinstance(val, dict):
            cleaned[key] = _sanitize_badhole_summary(val)
        else:
            cleaned[key] = sanitize_json_value(val)
    return cleaned


def _prepare_badhole_reconstructed_nd(
    df: pd.DataFrame,
    req: Any,
    badhole_mask: pd.Series,
    coal_mask: pd.Series,
    lith_model: str = "",
    method: str = "auto",
    nphi_method: Optional[str] = None,
    nphi_scope: str = "severe_only",
    nphi_dcali_threshold: float = 3.5,
    nphi_max_threshold: float = 0.45,
    nphi_conf_threshold: float = 0.50,
    use_env_corr_in_mild: bool = True,
    include_nphi: bool = False,
    ridge_alpha: float = 1.0,
    use_existing_qaqc: bool = True,
    dtc_scope: str = "off",
    dtc_method: str = "auto",
    dtc_dcali_threshold: float = 4.5,
    dts_scope: str = "off",
    dts_method: str = "auto",
    dts_dcali_threshold: float = 2.5,
    feather_pts: int = 0,
    exclude_hc_from_calibration: bool = False,
    exclude_rt_in_hc: Union[bool, str] = "auto",
    fit_by_zone: bool = False,
    tight_mask: Optional[pd.Series] = None,
    use_hc_corrected: bool = False,
    splice_mode: str = "anchored_taper",
    taper_depth_ft: float = 3.0,
    infill_missing_nd: bool = True,
    max_missing_gap_ft: float = 50.0,
    nphi_coupling: str = "physics_prior",
) -> Dict[str, Any]:
    """Prepare badhole-reconstructed RHOB and NPHI curves and joint QC summaries.

    Reconstructs ``RHOB_DEN_CORR``/``RHOB_SYN``/``DEN_CORR_FLAG`` on active badhole depths
    (and optionally missing-data NaN gaps) and ``NPHI_NEU_CORR``/``NPHI_SYN``/``NEU_CORR_FLAG``
    according to ``nphi_scope`` (``'severe_only'`` default or ``'all_badhole'``).

    When ``use_existing_qaqc`` is True and QAQC-computed curves already cover ALL active
    RHOB and NPHI badhole depths, those curves are reused verbatim; otherwise
    :func:`reconstruct_badhole_nd` runs fresh on good-hole calibration intervals.
    """
    use_enh = bool(getattr(req, "use_enhanced_logs", False))
    use_imp = bool(getattr(req, "use_imputed_logs", False))
    hc_frame_aligned = bool(
        use_hc_corrected
        and "RHOB_HC" in df.columns
        and pd.to_numeric(df["RHOB_HC"], errors="coerce").notna().any()
    )
    rhob_col = _resolve_log_column(
        df,
        "RHOB",
        use_hc_corrected=hc_frame_aligned,
        use_enhanced=use_enh,
        use_imputed=use_imp,
    )
    if rhob_col is None:
        raise ValueError("RHOB curve is required for badhole reconstruction")
    rhob_raw = _fill_series_with_imputed(
        df, pd.to_numeric(df[rhob_col], errors="coerce"), "RHOB", use_imp
    )

    nphi_col = _resolve_log_column(
        df,
        "NPHI",
        use_hc_corrected=hc_frame_aligned,
        use_enhanced=use_enh,
        use_imputed=use_imp,
    )
    nphi_raw = (
        _fill_series_with_imputed(
            df, pd.to_numeric(df[nphi_col], errors="coerce"), "NPHI", use_imp
        )
        if nphi_col is not None
        else None
    )
    nphi_arr = nphi_raw.to_numpy(dtype=float) if nphi_raw is not None else None
    dcali_arr = (
        pd.to_numeric(df["DCALI"], errors="coerce").to_numpy(dtype=float)
        if "DCALI" in df.columns
        else None
    )
    drho_col = next((c for c in ("DRHO", "HDRA", "DCOR") if c in df.columns), None)
    drho_arr = (
        pd.to_numeric(df[drho_col], errors="coerce").to_numpy(dtype=float)
        if drho_col is not None
        else None
    )
    imp_rhob_arr = (
        (
            pd.to_numeric(df["RHOB_IMP_FLAG"], errors="coerce").fillna(0.0).to_numpy()
            >= 0.5
        )
        if "RHOB_IMP_FLAG" in df.columns
        else None
    )
    imp_nphi_arr = (
        (
            pd.to_numeric(df["NPHI_IMP_FLAG"], errors="coerce").fillna(0.0).to_numpy()
            >= 0.5
        )
        if "NPHI_IMP_FLAG" in df.columns
        else None
    )
    tight_arr = (
        tight_mask.to_numpy(dtype=bool)
        if tight_mask is not None
        else (
            (
                pd.to_numeric(df["TIGHT_FLAG"], errors="coerce").fillna(0.0).to_numpy()
                >= 0.5
            )
            if "TIGHT_FLAG" in df.columns
            else None
        )
    )
    nphi_env_s = (
        pd.to_numeric(df["NPHI_ENV_CORR"], errors="coerce")
        if "NPHI_ENV_CORR" in df.columns
        else None
    )
    nphi_env_arr = (
        nphi_env_s.to_numpy(dtype=float)
        if nphi_env_s is not None and nphi_env_s.notna().any()
        else None
    )
    nphi_conf_arr = (
        pd.to_numeric(df["NPHI_QC_CONF"], errors="coerce").to_numpy(dtype=float)
        if "NPHI_QC_CONF" in df.columns
        else None
    )

    active_bh = badhole_mask & (~coal_mask)
    scope_norm = (nphi_scope or "severe_only").strip().lower()
    if scope_norm in ("none", "off", "disabled"):
        scope_norm = "rhob_only"
    elif scope_norm in ("all", "full"):
        scope_norm = "all_badhole"
    elif scope_norm == "severe":
        scope_norm = "severe_only"

    active_nphi_np, mild_bh_np = resolve_badhole_nphi_mask(
        badhole_mask=badhole_mask.to_numpy(dtype=bool),
        coal_mask=coal_mask.to_numpy(dtype=bool),
        scope=scope_norm,
        nphi=nphi_arr,
        dcali=dcali_arr,
        nphi_qc_conf=nphi_conf_arr,
        dcali_threshold=nphi_dcali_threshold,
        nphi_max=nphi_max_threshold,
        conf_threshold=nphi_conf_threshold,
    )
    nphi_enabled = scope_norm != "rhob_only" and nphi_raw is not None
    active_nphi_s = pd.Series(
        active_nphi_np if nphi_enabled else np.zeros(len(df), dtype=bool),
        index=df.index,
        dtype=bool,
    )
    mild_bh_s = pd.Series(
        mild_bh_np if nphi_enabled else active_bh.to_numpy(dtype=bool),
        index=df.index,
        dtype=bool,
    )

    if (
        use_existing_qaqc
        and "RHOB_DEN_CORR" in df.columns
        and "DEN_CORR_FLAG" in df.columns
    ):
        existing_corr = pd.to_numeric(df["RHOB_DEN_CORR"], errors="coerce")
        existing_flag = pd.to_numeric(df["DEN_CORR_FLAG"], errors="coerce").fillna(0.0)
        reusable_rhob = (existing_flag >= 0.5) & existing_corr.notna()
        rhob_covered = (not active_bh.any()) or (
            not (active_bh & (~reusable_rhob)).any()
        )

        nphi_covered = True
        existing_nphi_corr = None
        existing_nphi_flag = None
        reusable_nphi = pd.Series(False, index=df.index, dtype=bool)
        if nphi_enabled and active_nphi_s.any():
            if "NPHI_NEU_CORR" in df.columns and "NEU_CORR_FLAG" in df.columns:
                existing_nphi_corr = pd.to_numeric(df["NPHI_NEU_CORR"], errors="coerce")
                existing_nphi_flag = pd.to_numeric(
                    df["NEU_CORR_FLAG"], errors="coerce"
                ).fillna(0.0)
                reusable_nphi = (existing_nphi_flag >= 0.5) & existing_nphi_corr.notna()
                nphi_covered = not (active_nphi_s & (~reusable_nphi)).any()
            else:
                nphi_covered = False

        if rhob_covered and nphi_covered:
            rhob_syn_s = (
                pd.to_numeric(df["RHOB_SYN"], errors="coerce")
                if "RHOB_SYN" in df.columns
                else pd.Series(np.nan, index=df.index, dtype=float)
            )
            splice_mask = active_bh & reusable_rhob
            rhob_corr_s = rhob_raw.copy()
            rhob_corr_s.loc[splice_mask] = existing_corr.loc[splice_mask]
            flag_s = pd.Series(0.0, index=df.index, dtype=float)
            flag_s.loc[splice_mask] = 1.0

            good_hole = (
                (~badhole_mask)
                & (~coal_mask)
                & rhob_raw.notna()
                & (rhob_raw >= 1.70)
                & (rhob_raw <= 3.05)
            )
            qc_rmse = qc_mae = qc_r2 = qc_ccc = qc_r = qc_bias = None
            if rhob_syn_s.notna().any() and good_hole.any():
                ok = good_hole & rhob_syn_s.notna()
                if ok.any():
                    yt = rhob_raw.loc[ok].to_numpy(dtype=float)
                    yp = rhob_syn_s.loc[ok].to_numpy(dtype=float)
                    err = yp - yt
                    qc_rmse = round(float(np.sqrt(np.mean(err**2))), 4)
                    qc_mae = round(float(np.mean(np.abs(err))), 4)
                    qc_bias = round(float(np.mean(err)), 4)
                    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
                    if ss_tot > 1e-12:
                        qc_r2 = round(float(1.0 - np.sum(err**2) / ss_tot), 4)
                    if len(yt) > 1:
                        vx, vy = float(np.var(yt)), float(np.var(yp))
                        cxy = float(np.mean((yt - np.mean(yt)) * (yp - np.mean(yp))))
                        denom = vx + vy + (float(np.mean(yt)) - float(np.mean(yp))) ** 2
                        if denom > 1e-12:
                            qc_ccc = round(
                                float(max(-1.0, min(1.0, 2.0 * cxy / denom))), 4
                            )
                        if vx > 1e-12 and vy > 1e-12:
                            qc_r = round(
                                float(max(-1.0, min(1.0, cxy / np.sqrt(vx * vy)))), 4
                            )

            delta_ok = splice_mask & rhob_raw.notna()
            mean_drhob = (
                round(
                    float((rhob_corr_s.loc[delta_ok] - rhob_raw.loc[delta_ok]).mean()),
                    4,
                )
                if delta_ok.any()
                else 0.0
            )
            mean_abs_drhob = (
                round(
                    float(
                        (rhob_corr_s.loc[delta_ok] - rhob_raw.loc[delta_ok])
                        .abs()
                        .mean()
                    ),
                    4,
                )
                if delta_ok.any()
                else 0.0
            )
            n_valid = int((rhob_raw.notna() | splice_mask).sum())
            n_recon = int(splice_mask.sum())
            rhob_summary: Dict[str, Any] = {
                "source": "qaqc",
                "method_requested": method,
                "method_used": "qaqc_curve",
                "predictors_used": ["RHOB_DEN_CORR"],
                "reconstructed_count": n_recon,
                "badhole_count": int(active_bh.sum()),
                "valid_count": n_valid,
                "reconstructed_pct": round((n_recon / n_valid) * 100.0, 1)
                if n_valid > 0
                else 0.0,
                "good_hole_count": int(good_hole.sum()),
                "good_hole_rmse": qc_rmse,
                "good_hole_mae": qc_mae,
                "good_hole_r2": qc_r2,
                "good_hole_ccc": qc_ccc,
                "good_hole_pearson_r": qc_r,
                "good_hole_bias": qc_bias,
                "mean_drhob": mean_drhob,
                "mean_abs_drhob": mean_abs_drhob,
                "hc_risk_count": 0,
                "nphi_washout_risk_count": 0,
                "warnings": [],
            }

            # Prepare NPHI reuse outputs
            nphi_syn_s = (
                pd.to_numeric(df["NPHI_SYN"], errors="coerce")
                if "NPHI_SYN" in df.columns
                else pd.Series(np.nan, index=df.index, dtype=float)
            )
            nphi_corr_s = (
                nphi_raw.copy()
                if nphi_raw is not None
                else pd.Series(np.nan, index=df.index, dtype=float)
            )
            neu_flag_s = pd.Series(0.0, index=df.index, dtype=float)
            nphi_mod_mask = pd.Series(False, index=df.index, dtype=bool)
            mild_env_count = 0

            if nphi_enabled and nphi_raw is not None:
                if use_env_corr_in_mild and nphi_env_s is not None and mild_bh_s.any():
                    mild_env_ok = mild_bh_s & nphi_env_s.notna()
                    if mild_env_ok.any():
                        nphi_corr_s.loc[mild_env_ok] = nphi_env_s.loc[mild_env_ok].clip(
                            -0.05, 0.60
                        )
                        nphi_mod_mask |= mild_env_ok
                        mild_env_count = int(mild_env_ok.sum())
                if existing_nphi_corr is not None:
                    n_splice = active_nphi_s & reusable_nphi
                    nphi_corr_s.loc[n_splice] = existing_nphi_corr.loc[n_splice]
                    neu_flag_s.loc[n_splice] = 1.0
                    nphi_mod_mask |= n_splice
                else:
                    n_splice = pd.Series(False, index=df.index, dtype=bool)

                gh_n = (
                    (~badhole_mask)
                    & (~coal_mask)
                    & nphi_raw.notna()
                    & (nphi_raw >= -0.05)
                    & (nphi_raw <= 0.60)
                )
                nq_rmse = nq_mae = nq_r2 = nq_ccc = nq_r = nq_bias = None
                if nphi_syn_s.notna().any() and gh_n.any():
                    ok_n = gh_n & nphi_syn_s.notna()
                    if ok_n.any():
                        ytn = nphi_raw.loc[ok_n].to_numpy(dtype=float)
                        ypn = nphi_syn_s.loc[ok_n].to_numpy(dtype=float)
                        err_n = ypn - ytn
                        nq_rmse = round(float(np.sqrt(np.mean(err_n**2))), 4)
                        nq_mae = round(float(np.mean(np.abs(err_n))), 4)
                        nq_bias = round(float(np.mean(err_n)), 4)
                        ss_tot_n = float(np.sum((ytn - np.mean(ytn)) ** 2))
                        if ss_tot_n > 1e-12:
                            nq_r2 = round(float(1.0 - np.sum(err_n**2) / ss_tot_n), 4)
                        if len(ytn) > 1:
                            vxn, vyn = float(np.var(ytn)), float(np.var(ypn))
                            cxyn = float(
                                np.mean((ytn - np.mean(ytn)) * (ypn - np.mean(ypn)))
                            )
                            denomn = (
                                vxn
                                + vyn
                                + (float(np.mean(ytn)) - float(np.mean(ypn))) ** 2
                            )
                            if denomn > 1e-12:
                                nq_ccc = round(
                                    float(max(-1.0, min(1.0, 2.0 * cxyn / denomn))), 4
                                )
                            if vxn > 1e-12 and vyn > 1e-12:
                                nq_r = round(
                                    float(
                                        max(-1.0, min(1.0, cxyn / np.sqrt(vxn * vyn)))
                                    ),
                                    4,
                                )
                n_delta_ok = n_splice & nphi_raw.notna()
                mean_dnphi = (
                    round(
                        float(
                            (
                                nphi_corr_s.loc[n_delta_ok] - nphi_raw.loc[n_delta_ok]
                            ).mean()
                        ),
                        4,
                    )
                    if n_delta_ok.any()
                    else 0.0
                )
                mean_abs_dnphi = (
                    round(
                        float(
                            (nphi_corr_s.loc[n_delta_ok] - nphi_raw.loc[n_delta_ok])
                            .abs()
                            .mean()
                        ),
                        4,
                    )
                    if n_delta_ok.any()
                    else 0.0
                )
                n_valid_n = int((nphi_raw.notna() | n_splice).sum())
                n_recon_n = int(n_splice.sum())
                nphi_summary: Dict[str, Any] = {
                    "source": "qaqc",
                    "enabled": True,
                    "scope": scope_norm,
                    "dcali_threshold": float(nphi_dcali_threshold),
                    "nphi_max_threshold": float(nphi_max_threshold),
                    "method_requested": nphi_method or "auto",
                    "method_used": "qaqc_curve" if n_recon_n > 0 else "none",
                    "predictors_used": ["NPHI_NEU_CORR"] if n_recon_n > 0 else [],
                    "reconstructed_count": n_recon_n,
                    "severe_badhole_count": int(active_nphi_s.sum()),
                    "mild_badhole_count": int(mild_bh_s.sum()),
                    "mild_env_corr_count": mild_env_count,
                    "valid_count": n_valid_n,
                    "reconstructed_pct": round((n_recon_n / n_valid_n) * 100.0, 1)
                    if n_valid_n > 0
                    else 0.0,
                    "good_hole_count": int(gh_n.sum()),
                    "good_hole_rmse": nq_rmse,
                    "good_hole_mae": nq_mae,
                    "good_hole_r2": nq_r2,
                    "good_hole_ccc": nq_ccc,
                    "good_hole_pearson_r": nq_r,
                    "good_hole_bias": nq_bias,
                    "mean_dnphi": mean_dnphi,
                    "mean_abs_dnphi": mean_abs_dnphi,
                    "hc_risk_count": 0,
                    "warnings": [],
                }
            else:
                nphi_summary = {
                    "source": "qaqc",
                    "enabled": False,
                    "scope": scope_norm,
                    "method_requested": nphi_method or "auto",
                    "method_used": "disabled",
                    "predictors_used": [],
                    "reconstructed_count": 0,
                    "severe_badhole_count": 0,
                    "mild_badhole_count": int(active_bh.sum()),
                    "mild_env_corr_count": 0,
                    "valid_count": int(nphi_raw.notna().sum())
                    if nphi_raw is not None
                    else 0,
                    "reconstructed_pct": 0.0,
                    "good_hole_count": 0,
                    "good_hole_rmse": None,
                    "good_hole_mae": None,
                    "good_hole_r2": None,
                    "good_hole_bias": None,
                    "mean_dnphi": 0.0,
                    "mean_abs_dnphi": 0.0,
                    "hc_risk_count": 0,
                    "warnings": [],
                }

            joint_summary: Dict[str, Any] = {
                "source": "qaqc",
                "nphi_scope": scope_norm,
                "nphi_enabled": nphi_enabled,
                "joint_multivariate": False,
                "anti_circular_enforced": False,
                "badhole_rhob_count": int(active_bh.sum()),
                "badhole_nphi_count": int(active_nphi_s.sum()),
                "mild_badhole_count": int(mild_bh_s.sum()),
                "mild_env_corr_count": mild_env_count,
                "vsh_dn_vs_gr_mae": None,
                "vsh_dn_vs_gr_median_abs": None,
                "phantom_crossover_count": 0,
                "rhob": rhob_summary,
                "nphi": nphi_summary,
                "warnings": [],
            }
            rhob_sig_s = (
                pd.to_numeric(df["RHOB_RECON_SIGMA"], errors="coerce")
                if "RHOB_RECON_SIGMA" in df.columns
                else pd.Series(np.nan, index=df.index, dtype=float)
            )
            nphi_sig_s = (
                pd.to_numeric(df["NPHI_RECON_SIGMA"], errors="coerce")
                if "NPHI_RECON_SIGMA" in df.columns
                else pd.Series(np.nan, index=df.index, dtype=float)
            )
            return {
                "rhob_corr": rhob_corr_s,
                "rhob_syn": rhob_syn_s,
                "den_flag": flag_s,
                "rhob_sigma": rhob_sig_s,
                "nphi_corr": nphi_corr_s,
                "nphi_syn": nphi_syn_s,
                "neu_flag": neu_flag_s,
                "nphi_sigma": nphi_sig_s,
                "missing_rhob_mask": (existing_flag >= 1.5)
                & (existing_flag < 2.5)
                & reusable_rhob,
                "missing_nphi_mask": (
                    (existing_nphi_flag >= 1.5)
                    & (existing_nphi_flag < 2.5)
                    & reusable_nphi
                    if existing_nphi_flag is not None
                    else pd.Series(False, index=df.index, dtype=bool)
                ),
                "nphi_modified_mask": nphi_mod_mask,
                "rhob_summary": rhob_summary,
                "nphi_summary": nphi_summary,
                "joint_summary": joint_summary,
            }

    gr_col = _resolve_log_column(
        df, "GR", use_hc_corrected=False, use_enhanced=use_enh, use_imputed=use_imp
    )
    gr_arr = (
        _fill_series_with_imputed(
            df, pd.to_numeric(df[gr_col], errors="coerce"), "GR", use_imp
        ).to_numpy(dtype=float)
        if gr_col is not None
        else None
    )
    vsh_gr_s = _compute_vsh_from_request(
        df, req, use_enhanced=use_enh, use_imputed=use_imp
    )
    vsh_arr = vsh_gr_s.to_numpy(dtype=float) if vsh_gr_s.notna().any() else None
    dtc_col = next((c for c in ("DTC", "DT", "DTCO", "AC") if c in df.columns), None)
    dtc_arr = (
        pd.to_numeric(df[dtc_col], errors="coerce").to_numpy(dtype=float)
        if dtc_col is not None
        else None
    )
    dts_col = next(
        (c for c in ("DTS", "DTSM", "DT4S", "DTSH") if c in df.columns), None
    )
    dts_arr = (
        pd.to_numeric(df[dts_col], errors="coerce").to_numpy(dtype=float)
        if dts_col is not None
        else None
    )
    dtc_conf_col = next(
        (c for c in ("DTC_QC_CONF", "DT_QC_CONF") if c in df.columns), None
    )
    dtc_conf_arr = (
        pd.to_numeric(df[dtc_conf_col], errors="coerce").to_numpy(dtype=float)
        if dtc_conf_col is not None
        else None
    )
    dts_conf_arr = (
        pd.to_numeric(df["DTS_QC_CONF"], errors="coerce").to_numpy(dtype=float)
        if "DTS_QC_CONF" in df.columns
        else None
    )
    rt_col = next(
        (
            c
            for c in ("RT", "RD", "RDEP", "LLD", "ILD", "RESD", "AT90")
            if c in df.columns
        ),
        None,
    )
    rt_arr = (
        pd.to_numeric(df[rt_col], errors="coerce").to_numpy(dtype=float)
        if rt_col is not None
        else None
    )
    depth_arr = (
        pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
        if "DEPTH" in df.columns
        else None
    )
    hc_arr = (
        pd.to_numeric(df["HC_FLAG"], errors="coerce").to_numpy(dtype=float)
        if "HC_FLAG" in df.columns
        else None
    )

    min1_pt, clay_pt, rho_w = _resolve_active_matrix_endpoints_for_den_corr(
        req, lith_model=lith_model
    )
    sync_ep = bool(getattr(req, "sync_endpoints", True))
    if sync_ep:
        try:
            rho_ma_val, phin_sh_val, phid_sh_val = den_correction_params_from_endpoints(
                min1_pt, clay_pt, rho_water=rho_w
            )
        except ValueError:
            rho_ma_val, phin_sh_val, phid_sh_val = min1_pt[1], clay_pt[0], 0.05
    else:
        rho_ma_val = float(getattr(req, "rho_ma", min1_pt[1]))
        phin_sh_val = float(getattr(req, "phin_sh", clay_pt[0]))
        phid_sh_val = float(getattr(req, "phid_sh", 0.05))

    # Resolve matrix/fluid acoustic slowness matching active lithology
    lith_l = (lith_model or "").strip().lower()
    if lith_l == "carbonate":
        carb_type = str(getattr(req, "carbonate_type", "limestone")).strip().lower()
        dt_ma_val = float(
            Config.MINERALS_LOG_VALUE["DOLOMITE"]["DTC"]
            if carb_type == "dolostone"
            else Config.MINERALS_LOG_VALUE["CALCITE"]["DTC"]
        )
    else:
        dt_ma_val = float(Config.MINERALS_LOG_VALUE["QUARTZ"]["DTC"])
    dt_fl_val = float(getattr(req, "sonic_fluid_dt", 189.0) or 189.0)

    nd_res = reconstruct_badhole_nd(
        rhob=rhob_raw.to_numpy(dtype=float),
        nphi=nphi_arr,
        badhole_mask=badhole_mask.to_numpy(dtype=bool),
        coal_mask=coal_mask.to_numpy(dtype=bool),
        vsh_gr=vsh_arr,
        gr=gr_arr,
        dtc=dtc_arr,
        rt=rt_arr,
        depth=depth_arr,
        dcali=dcali_arr,
        hc_flag=hc_arr,
        nphi_env_corr=nphi_env_arr,
        nphi_qc_conf=nphi_conf_arr,
        method=method,
        nphi_method=nphi_method,
        nphi_scope=scope_norm,
        nphi_dcali_threshold=nphi_dcali_threshold,
        nphi_max_threshold=nphi_max_threshold,
        nphi_conf_threshold=nphi_conf_threshold,
        use_env_corr_in_mild=use_env_corr_in_mild,
        include_nphi_for_rhob=include_nphi,
        ridge_alpha=ridge_alpha,
        rho_ma=rho_ma_val,
        phin_sh=phin_sh_val,
        phid_sh=phid_sh_val,
        rho_water=rho_w,
        dt_ma=dt_ma_val,
        dt_fl=dt_fl_val,
        dts=dts_arr,
        dtc_qc_conf=dtc_conf_arr,
        dts_qc_conf=dts_conf_arr,
        dtc_scope=dtc_scope,
        dtc_method=dtc_method,
        dtc_dcali_threshold=dtc_dcali_threshold,
        dts_scope=dts_scope,
        dts_method=dts_method,
        dts_dcali_threshold=dts_dcali_threshold,
        feather_pts=int(feather_pts),
        exclude_hc_from_calibration=bool(exclude_hc_from_calibration),
        exclude_rt_in_hc=exclude_rt_in_hc,
        lith_model=(
            str(getattr(req, "carbonate_type", "carbonate"))
            if lith_l == "carbonate"
            else lith_l
        ),
        zones=df["ZONES"].to_numpy(dtype=object) if "ZONES" in df.columns else None,
        fit_by_zone=bool(fit_by_zone),
        tight_mask=tight_arr,
        drho=drho_arr,
        imputed_rhob_mask=imp_rhob_arr,
        imputed_nphi_mask=imp_nphi_arr,
        infill_missing_nd=bool(infill_missing_nd),
        max_missing_gap_ft=float(max_missing_gap_ft),
        splice_mode=str(splice_mode or "anchored_taper"),
        taper_depth_ft=float(taper_depth_ft),
        nphi_coupling=str(nphi_coupling or "physics_prior"),
    )

    rhob_summary = nd_res["rhob_summary"]
    nphi_summary = nd_res["nphi_summary"]
    dtc_summary = nd_res["dtc_summary"]
    dts_summary = nd_res["dts_summary"]
    joint_summary = nd_res["joint_summary"]
    rhob_summary["source"] = "inline"
    rhob_summary["hc_frame_aligned"] = hc_frame_aligned
    rhob_summary["rho_ma"] = round(rho_ma_val, 4)
    rhob_summary["phin_sh"] = round(phin_sh_val, 4)
    rhob_summary["phid_sh"] = round(phid_sh_val, 4)
    nphi_summary["source"] = "inline"
    nphi_summary["hc_frame_aligned"] = hc_frame_aligned
    dtc_summary["source"] = "inline"
    dts_summary["source"] = "inline"
    joint_summary["source"] = "inline"
    joint_summary["hc_frame_aligned"] = hc_frame_aligned

    rhob_summary = _sanitize_badhole_summary(rhob_summary) or {}
    nphi_summary = _sanitize_badhole_summary(nphi_summary) or {}
    dtc_summary = _sanitize_badhole_summary(dtc_summary) or {}
    dts_summary = _sanitize_badhole_summary(dts_summary) or {}
    joint_summary = _sanitize_badhole_summary(joint_summary) or {}
    joint_summary["rhob"] = rhob_summary
    joint_summary["nphi"] = nphi_summary
    joint_summary["dtc"] = dtc_summary
    joint_summary["dts"] = dts_summary

    rhob_corr_s = pd.Series(nd_res["rhob_corr"], index=df.index, dtype=float)
    rhob_syn_s = pd.Series(nd_res["rhob_syn"], index=df.index, dtype=float)
    den_flag_s = pd.Series(nd_res["rhob_flag"], index=df.index, dtype=float)
    rhob_sigma_s = pd.Series(nd_res["rhob_sigma"], index=df.index, dtype=float)
    nphi_corr_s = pd.Series(nd_res["nphi_corr"], index=df.index, dtype=float)
    nphi_syn_s = pd.Series(nd_res["nphi_syn"], index=df.index, dtype=float)
    neu_flag_s = pd.Series(nd_res["nphi_flag"], index=df.index, dtype=float)
    nphi_sigma_s = pd.Series(nd_res["nphi_sigma"], index=df.index, dtype=float)
    missing_rhob_s = pd.Series(nd_res["missing_rhob_mask"], index=df.index, dtype=bool)
    missing_nphi_s = pd.Series(nd_res["missing_nphi_mask"], index=df.index, dtype=bool)
    dtc_corr_s = (
        pd.Series(nd_res["dtc_corr"], index=df.index, dtype=float)
        if nd_res.get("dtc_corr") is not None
        else None
    )
    dtc_syn_s = (
        pd.Series(nd_res["dtc_syn"], index=df.index, dtype=float)
        if nd_res.get("dtc_syn") is not None
        else None
    )
    dtc_flag_s = (
        pd.Series(nd_res["dtc_flag"], index=df.index, dtype=float)
        if nd_res.get("dtc_flag") is not None
        else None
    )
    dts_corr_s = (
        pd.Series(nd_res["dts_corr"], index=df.index, dtype=float)
        if nd_res.get("dts_corr") is not None
        else None
    )
    dts_syn_s = (
        pd.Series(nd_res["dts_syn"], index=df.index, dtype=float)
        if nd_res.get("dts_syn") is not None
        else None
    )
    dts_flag_s = (
        pd.Series(nd_res["dts_flag"], index=df.index, dtype=float)
        if nd_res.get("dts_flag") is not None
        else None
    )

    nphi_mod_mask = neu_flag_s >= 0.5
    if (
        nphi_enabled
        and use_env_corr_in_mild
        and nphi_env_s is not None
        and mild_bh_s.any()
    ):
        nphi_mod_mask = nphi_mod_mask | (mild_bh_s & nphi_env_s.notna())

    return {
        "rhob_corr": rhob_corr_s,
        "rhob_syn": rhob_syn_s,
        "den_flag": den_flag_s,
        "rhob_sigma": rhob_sigma_s,
        "nphi_corr": nphi_corr_s,
        "nphi_syn": nphi_syn_s,
        "neu_flag": neu_flag_s,
        "nphi_sigma": nphi_sigma_s,
        "missing_rhob_mask": missing_rhob_s,
        "missing_nphi_mask": missing_nphi_s,
        "dtc_corr": dtc_corr_s,
        "dtc_syn": dtc_syn_s,
        "dtc_flag": dtc_flag_s,
        "dts_corr": dts_corr_s,
        "dts_syn": dts_syn_s,
        "dts_flag": dts_flag_s,
        "nphi_modified_mask": nphi_mod_mask,
        "rhob_summary": rhob_summary,
        "nphi_summary": nphi_summary,
        "dtc_summary": dtc_summary,
        "dts_summary": dts_summary,
        "joint_summary": joint_summary,
    }


def _prepare_badhole_reconstructed_rhob(
    df: pd.DataFrame,
    req: Any,
    badhole_mask: pd.Series,
    coal_mask: pd.Series,
    lith_model: str = "",
    method: str = "auto",
    include_nphi: bool = False,
    ridge_alpha: float = 1.0,
    use_existing_qaqc: bool = True,
) -> Tuple[pd.Series, pd.Series, pd.Series, Dict[str, Any]]:
    """Backward-compatible RHOB-only wrapper around :func:`_prepare_badhole_reconstructed_nd`."""
    res = _prepare_badhole_reconstructed_nd(
        df=df,
        req=req,
        badhole_mask=badhole_mask,
        coal_mask=coal_mask,
        lith_model=lith_model,
        method=method,
        nphi_scope="rhob_only",
        include_nphi=include_nphi,
        ridge_alpha=ridge_alpha,
        use_existing_qaqc=use_existing_qaqc,
    )
    return res["rhob_corr"], res["rhob_syn"], res["den_flag"], res["rhob_summary"]


@router.post(
    "/wells/{well_name}/badhole_nd_reconstruct",
    summary="Jointly reconstruct badhole-affected RHOB and NPHI with decoupled severity masks",
)
@router.post(
    "/wells/{well_name}/badhole_rhob_reconstruct",
    summary="Reconstruct badhole-affected RHOB (and severe-washout NPHI) using good-hole calibrated Ridge, Sonic, or crossplot physics",
)
def workspace_badhole_rhob_reconstruct(
    project_id: int, well_name: str, req: WorkspaceBadholeRhobReconstructRequest
) -> Dict[str, Any]:
    """QAQC curve-level bulk density & neutron porosity reconstruction across flagged BADHOLE (excluding coal) intervals.

    Produces RHOB_DEN_CORR / RHOB_SYN / DEN_CORR_FLAG and (when ``nphi_scope != 'rhob_only'``)
    NPHI_NEU_CORR / NPHI_SYN / NEU_CORR_FLAG without modifying RHOB_HC, NPHI_HC, or HC_FLAG.
    """
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        df = _apply_qc_weighted_inputs(df, req)

        baseline_coal, coal_summary = _resolve_baseline_coal_mask_with_diagnostics(
            df,
            enable_coal_flagging=bool(req.enable_coal_flagging),
            **_coal_kwargs_from_req(req),
        )
        baseline_badhole = _resolve_baseline_badhole_mask(
            df, auto_detect_if_missing=True
        )
        coal_mask, badhole_mask = _apply_coal_badhole_manual_overrides(
            df, baseline_coal, baseline_badhole, req.manual_overrides
        )

        nd_res = _prepare_badhole_reconstructed_nd(
            df=df,
            req=req,
            badhole_mask=badhole_mask,
            coal_mask=coal_mask,
            lith_model="",
            method=req.method,
            nphi_method=req.nphi_method,
            nphi_scope=req.nphi_scope,
            nphi_dcali_threshold=float(req.nphi_dcali_threshold),
            nphi_max_threshold=float(req.nphi_max_threshold),
            nphi_conf_threshold=float(req.nphi_conf_threshold),
            use_env_corr_in_mild=bool(req.use_env_corr_in_mild),
            include_nphi=bool(req.include_nphi),
            ridge_alpha=float(req.ridge_alpha),
            use_existing_qaqc=False,
            dtc_scope=req.dtc_scope,
            dtc_method=req.dtc_method,
            dtc_dcali_threshold=float(req.dtc_dcali_threshold),
            dts_scope=req.dts_scope,
            dts_method=req.dts_method,
            dts_dcali_threshold=float(req.dts_dcali_threshold),
            feather_pts=int(req.feather_pts),
            exclude_hc_from_calibration=bool(req.exclude_hc_from_calibration),
            exclude_rt_in_hc=req.exclude_rt_in_hc,
            fit_by_zone=bool(req.fit_by_zone),
            splice_mode=req.splice_mode,
            taper_depth_ft=float(req.taper_depth_ft),
            infill_missing_nd=bool(req.infill_missing_nd),
            max_missing_gap_ft=float(req.max_missing_gap_ft),
            nphi_coupling=req.nphi_coupling,
        )
        rhob_corr_s = nd_res["rhob_corr"]
        rhob_syn_s = nd_res["rhob_syn"]
        flag_s = nd_res["den_flag"]
        rhob_sigma_s = nd_res.get("rhob_sigma")
        nphi_corr_s = nd_res["nphi_corr"]
        nphi_syn_s = nd_res["nphi_syn"]
        neu_flag_s = nd_res["neu_flag"]
        nphi_sigma_s = nd_res.get("nphi_sigma")
        dtc_corr_s = nd_res.get("dtc_corr")
        dtc_syn_s = nd_res.get("dtc_syn")
        dtc_flag_s = nd_res.get("dtc_flag")
        dts_corr_s = nd_res.get("dts_corr")
        dts_syn_s = nd_res.get("dts_syn")
        dts_flag_s = nd_res.get("dts_flag")
        summary = nd_res["rhob_summary"]
        nphi_summary = nd_res["nphi_summary"]
        dtc_summary = nd_res.get("dtc_summary") or {"enabled": False}
        dts_summary = nd_res.get("dts_summary") or {"enabled": False}
        joint_summary = nd_res["joint_summary"]
        summary["source"] = "qaqc"
        nphi_summary["source"] = "qaqc"
        dtc_summary["source"] = "qaqc"
        dts_summary["source"] = "qaqc"
        joint_summary["source"] = "qaqc"

        out_cols: Dict[str, Any] = {
            "DEPTH": df["DEPTH"],
            "RHOB_DEN_CORR": rhob_corr_s,
            "RHOB_SYN": rhob_syn_s,
            "DEN_CORR_FLAG": flag_s,
        }
        save_cols = ["RHOB_DEN_CORR", "RHOB_SYN", "DEN_CORR_FLAG"]
        if rhob_sigma_s is not None and rhob_sigma_s.notna().any():
            out_cols["RHOB_RECON_SIGMA"] = rhob_sigma_s
            save_cols.append("RHOB_RECON_SIGMA")
        valid_save = rhob_corr_s.notna() | rhob_syn_s.notna()
        if nphi_summary.get("enabled"):
            out_cols["NPHI_NEU_CORR"] = nphi_corr_s
            out_cols["NPHI_SYN"] = nphi_syn_s
            out_cols["NEU_CORR_FLAG"] = neu_flag_s
            save_cols.extend(["NPHI_NEU_CORR", "NPHI_SYN", "NEU_CORR_FLAG"])
            if nphi_sigma_s is not None and nphi_sigma_s.notna().any():
                out_cols["NPHI_RECON_SIGMA"] = nphi_sigma_s
                save_cols.append("NPHI_RECON_SIGMA")
            valid_save = valid_save | nphi_corr_s.notna() | nphi_syn_s.notna()
        if (
            dtc_summary.get("enabled")
            and dtc_corr_s is not None
            and dtc_syn_s is not None
            and dtc_flag_s is not None
        ):
            out_cols["DTC_CORR"] = dtc_corr_s
            out_cols["DTC_SYN"] = dtc_syn_s
            out_cols["DTC_CORR_FLAG"] = dtc_flag_s
            save_cols.extend(["DTC_CORR", "DTC_SYN", "DTC_CORR_FLAG"])
            valid_save = valid_save | dtc_corr_s.notna() | dtc_syn_s.notna()
        if (
            dts_summary.get("enabled")
            and dts_corr_s is not None
            and dts_syn_s is not None
            and dts_flag_s is not None
        ):
            out_cols["DTS_CORR"] = dts_corr_s
            out_cols["DTS_SYN"] = dts_syn_s
            out_cols["DTS_CORR_FLAG"] = dts_flag_s
            save_cols.extend(["DTS_CORR", "DTS_SYN", "DTS_CORR_FLAG"])
            valid_save = valid_save | dts_corr_s.notna() | dts_syn_s.notna()

        out_df = pd.DataFrame(out_cols)
        saved_rows = 0
        if req.save:
            saved_rows = _save_curves_to_well(
                project_id, well_name, out_df.loc[valid_save, ["DEPTH"] + save_cols]
            )
        else:
            _update_in_memory_well_cache(
                project_id, well_name, out_df.loc[valid_save, ["DEPTH"] + save_cols]
            )
        _stamp_conditioning_provenance(
            project_id,
            well_name,
            "bh_recon",
            {
                "origin_scope": "single-well",
                "method": summary.get("method_used") or req.method,
            },
            persist=bool(req.save),
        )

        _record_well_model_config(
            project_id,
            well_name,
            {
                "qaqc_badhole_rhob": {
                    "method": req.method,
                    "method_used": summary.get("method_used"),
                    "include_nphi": bool(req.include_nphi),
                    "ridge_alpha": float(req.ridge_alpha),
                    "good_hole_rmse": summary.get("good_hole_rmse"),
                    "good_hole_r2": summary.get("good_hole_r2"),
                    "reconstructed_count": summary.get("reconstructed_count"),
                    "nphi_scope": req.nphi_scope,
                    "nphi_method": req.nphi_method,
                    "nphi_method_used": nphi_summary.get("method_used"),
                    "nphi_good_hole_rmse": nphi_summary.get("good_hole_rmse"),
                    "nphi_good_hole_r2": nphi_summary.get("good_hole_r2"),
                    "nphi_reconstructed_count": nphi_summary.get("reconstructed_count"),
                    "dtc_scope": req.dtc_scope,
                    "dtc_method": req.dtc_method,
                    "dtc_method_used": dtc_summary.get("method_used"),
                    "dtc_good_hole_rmse": dtc_summary.get("good_hole_rmse"),
                    "dtc_good_hole_r2": dtc_summary.get("good_hole_r2"),
                    "dtc_reconstructed_count": dtc_summary.get("reconstructed_count"),
                    "dts_scope": req.dts_scope,
                    "dts_method": req.dts_method,
                    "dts_method_used": dts_summary.get("method_used"),
                    "dts_good_hole_rmse": dts_summary.get("good_hole_rmse"),
                    "dts_good_hole_r2": dts_summary.get("good_hole_r2"),
                    "dts_reconstructed_count": dts_summary.get("reconstructed_count"),
                    "feather_pts": int(req.feather_pts),
                    "splice_mode": req.splice_mode,
                    "taper_depth_ft": float(req.taper_depth_ft),
                    "infill_missing_nd": bool(req.infill_missing_nd),
                    "nphi_coupling": req.nphi_coupling,
                    "exclude_hc_from_calibration": bool(
                        req.exclude_hc_from_calibration
                    ),
                    "exclude_rt_in_hc": req.exclude_rt_in_hc,
                    "fit_by_zone": bool(req.fit_by_zone),
                }
            },
            persist_db=bool(req.save),
        )

        stats_out = {col: _curve_summary_stats(out_df[col]) for col in save_cols}
        recon_inputs = {}
        for role, col in (
            ("density", "RHOB"),
            ("neutron", "NPHI"),
            ("sonic", "DTC"),
            ("badhole", "BADHOLE"),
        ):
            if col in df.columns:
                recon_inputs[role] = (col, df[col])
        recon_warnings: List[str] = []
        if (
            summary.get("good_hole_r2") is not None
            and float(summary["good_hole_r2"]) < 0.5
        ):
            recon_warnings.append(
                f"Low RHOB reconstruction good-hole R² ({summary['good_hole_r2']:.2f}); review reconstructed intervals."
            )
        recon_provenance = record_workspace_calc_provenance(
            project_id=project_id,
            well_name=well_name,
            module="qaqc-rhob-recon",
            method=str(summary.get("method_used") or req.method or "reconstruct"),
            persist=bool(req.save),
            ssot_anchor="method-badhole-reconstruction",
            ssot_anchors=["method-badhole-reconstruction", "sw-step-2-qaqc"],
            params_used={
                "rhob_method": {
                    "value": summary.get("method_used") or req.method,
                    "origin": "user",
                },
                "nphi_method": {
                    "value": nphi_summary.get("method_used") or req.nphi_method,
                    "origin": "user",
                },
                "dtc_method": {
                    "value": dtc_summary.get("method_used") or req.dtc_method,
                    "origin": "user",
                },
                "splice_mode": {"value": req.splice_mode, "origin": "user"},
                "feather_pts": {"value": int(req.feather_pts), "origin": "user"},
                "fit_by_zone": {"value": bool(req.fit_by_zone), "origin": "user"},
                "rhob_good_hole_r2": {
                    "value": summary.get("good_hole_r2"),
                    "origin": "calibrated",
                },
                "rhob_good_hole_rmse": {
                    "value": summary.get("good_hole_rmse"),
                    "origin": "calibrated",
                },
                "reconstructed_rows": {
                    "value": summary.get("reconstructed_count") or 0,
                    "origin": "calibrated",
                },
            },
            input_series=recon_inputs,
            output_series={c: out_df[c] for c in save_cols if c in out_df.columns},
            output_curve_names=list(save_cols),
            units={"rhob_good_hole_rmse": "g/cm3", "feather_pts": "samples"},
            qc=compute_qc_counts(out_df[save_cols[0]]) if save_cols else {},
            warnings=recon_warnings,
            scope=build_scope_metadata(
                min_depth=req.min_depth,
                max_depth=req.max_depth,
                zones=req.zones,
                n_rows=len(df),
            ),
        )
        return {
            "well_name": well_name,
            "reconstruct_summary": summary,
            "nphi_reconstruct_summary": nphi_summary,
            "dtc_reconstruct_summary": dtc_summary,
            "dts_reconstruct_summary": dts_summary,
            "joint_summary": joint_summary,
            "coal_summary": coal_summary,
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats_out,
            "provenance": recon_provenance,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Badhole reconstruction failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/badhole_flagging",
    summary="Compute depth-aligned BADHOLE flag (Caliper, DRHO, RHOB/NPHI bounds, and Rugosity) on server",
)
def workspace_badhole_flagging(
    project_id: int, well_name: str, req: WorkspaceBadholeRequest
) -> Dict[str, Any]:
    """Compute BADHOLE, BS, and DCALI aligned on DEPTH and optionally save to the database."""
    try:
        df = _get_filtered_well_df(
            project_id, well_name, req.min_depth, req.max_depth, req.zones
        )
        # Drop any previously generated BS column so re-running with updated
        # auto_bitsize / bitsize_default / hole_sections parameters always recomputes BS fresh.
        df_bh_input = df.drop(columns=["BS"], errors="ignore")
        if req.use_hole_sections and "DEPTH" in df_bh_input.columns:
            hs_list = _load_well_hole_sections(project_id, well_name)
            if hs_list:
                bs_from_hs = _synthesize_bitsize_series(df_bh_input["DEPTH"], hs_list)
                if bs_from_hs.notna().any():
                    df_bh_input = df_bh_input.copy()
                    df_bh_input["BS"] = bs_from_hs
        bh_df = badhole_flagging(
            df_bh_input,
            thold=float(req.cali_threshold),
            undergauge_thold=float(req.undergauge_thold),
            use_cali=bool(req.use_cali),
            auto_bitsize=bool(req.auto_bitsize),
            bitsize_default=float(req.bitsize_default),
            use_drho=bool(req.use_drho),
            drho_threshold=float(req.drho_threshold),
            drho_neg_threshold=req.drho_neg_threshold,
            use_rhob_nphi=bool(req.use_rhob_nphi),
            rhob_min=float(req.rhob_min),
            rhob_max=float(req.rhob_max),
            nphi_max=float(req.nphi_max),
            exclude_coal=bool(req.exclude_coal),
            use_rugosity=bool(req.use_rugosity),
            rugosity_window=int(req.rugosity_window),
            rhob_trend_factor=float(req.rhob_trend_factor),
            cali_spike_threshold=float(req.cali_spike_threshold),
            cali_deriv_threshold=float(req.cali_deriv_threshold),
            use_rhob_dtc=bool(req.use_rhob_dtc),
            rhob_dtc_threshold=float(req.rhob_dtc_threshold),
            rhob_dtc_gas_guard=bool(req.rhob_dtc_gas_guard),
            rhob_dtc_salt_guard=bool(req.rhob_dtc_salt_guard),
            rhob_dtc_min_run=int(req.rhob_dtc_min_run),
            use_ovality=bool(req.use_ovality),
            ovality_threshold=float(req.ovality_threshold),
            use_corroborated=bool(req.use_corroborated),
            depth_unit=str(req.depth_unit or "auto"),
            buffer_pts=int(req.buffer_pts),
            bridge_gap=int(req.bridge_gap),
        )
        out_cols = ["DEPTH", "BADHOLE", "BADHOLE_BASE", "BADHOLE_SEV", "BADHOLE_REASON"]
        optional_cols = (
            "BS",
            "DCALI",
            "CALI_FLAG",
            "DRHO_FLAG",
            "BOUNDS_FLAG",
            "RUGOSITY_FLAG",
            "RHOB_DTC_FLAG",
            "OVALITY_FLAG",
            "CALI_OVALITY",
            "RHOB_DTC_PRED",
            "RHOB_DTC_RESID",
        )
        for oc in optional_cols:
            if oc in bh_df.columns and bh_df[oc].notna().any():
                out_cols.append(oc)

        out_df = bh_df[
            [c for c in out_cols if c in bh_df.columns or c in ("DEPTH", "BADHOLE")]
        ].copy()
        out_df["BADHOLE"] = pd.to_numeric(out_df["BADHOLE"], errors="coerce").fillna(
            0.0
        )
        out_df["BADHOLE_BASE"] = out_df["BADHOLE"].copy()

        saved_rows = 0
        if req.save:
            saved_rows = _save_curves_to_well(project_id, well_name, out_df)
        else:
            _update_in_memory_well_cache(project_id, well_name, out_df)

        summary = dict(bh_df.attrs.get("badhole_summary") or {})
        save_stat_cols = [c for c in out_cols if c != "DEPTH" and c in out_df.columns]
        stats = {col: _curve_summary_stats(out_df[col]) for col in save_stat_cols}
        bh_inputs = {}
        for role, col in (
            ("caliper", "CALI"),
            ("bitsize", "BS"),
            ("drho", "DRHO"),
            ("density", "RHOB"),
            ("neutron", "NPHI"),
        ):
            if col in df_bh_input.columns:
                bh_inputs[role] = (col, df_bh_input[col])
        bh_pct = (
            round(
                100.0 * float((out_df["BADHOLE"] >= 0.5).sum()) / max(1, len(out_df)), 1
            )
            if "BADHOLE" in out_df.columns
            else 0.0
        )
        bh_warnings = (
            [
                f"High bad-hole fraction ({bh_pct:.1f}% of interval); review caliper/DRHO thresholds or reconstruct affected logs."
            ]
            if bh_pct > 25.0
            else []
        )
        bh_provenance = record_workspace_calc_provenance(
            project_id=project_id,
            well_name=well_name,
            module="qaqc-badhole",
            method="multi_criterion_badhole",
            persist=bool(req.save),
            ssot_anchor="method-badhole-flagging",
            ssot_anchors=["method-badhole-flagging", "sw-step-2-qaqc"],
            params_used={
                "cali_threshold": {
                    "value": float(req.cali_threshold),
                    "origin": "user",
                },
                "drho_threshold": {
                    "value": float(req.drho_threshold),
                    "origin": "user",
                },
                "rhob_bounds": {
                    "value": f"{req.rhob_min:.2f}–{req.rhob_max:.2f}",
                    "origin": "user",
                },
                "nphi_max": {"value": float(req.nphi_max), "origin": "user"},
                "use_hole_sections": {
                    "value": bool(req.use_hole_sections),
                    "origin": "user",
                },
                "exclude_coal": {"value": bool(req.exclude_coal), "origin": "user"},
                "badhole_pct": {"value": bh_pct, "origin": "calibrated"},
            },
            input_series=bh_inputs,
            output_series={"BADHOLE": out_df["BADHOLE"]},
            output_curve_names=save_stat_cols,
            units={
                "cali_threshold": "in",
                "drho_threshold": "g/cm3",
                "rhob_bounds": "g/cm3",
                "nphi_max": "v/v",
                "badhole_pct": "%",
            },
            qc=compute_qc_counts(out_df["BADHOLE"]),
            warnings=bh_warnings,
            scope=build_scope_metadata(
                min_depth=req.min_depth,
                max_depth=req.max_depth,
                zones=req.zones,
                n_rows=len(df),
            ),
        )
        return {
            "well_name": well_name,
            "saved": req.save,
            "saved_rows": saved_rows,
            "summary": summary,
            "badhole_summary": summary,
            "stats": stats,
            "provenance": bh_provenance,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Badhole flagging failed: {e}"
        ) from e


@router.post(
    "/wells/{well_name}/badhole_brush",
    summary="Apply manual brush override (mark/clear/reset) to BADHOLE while preserving BADHOLE_BASE",
)
def workspace_badhole_brush(
    project_id: int, well_name: str, req: WorkspaceBadholeBrushRequest
) -> Dict[str, Any]:
    """Manually mark or clear BADHOLE on brushed depths, or restore BADHOLE from BADHOLE_BASE."""
    try:
        df = _get_filtered_well_df(project_id, well_name, None, None, None)
        if df.empty or "DEPTH" not in df.columns:
            raise ValueError("Well has no depth samples.")
        depth_arr = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
        cur_bh = (
            pd.to_numeric(df["BADHOLE"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            if "BADHOLE" in df.columns
            else np.zeros(len(df), dtype=float)
        )
        base_bh = (
            pd.to_numeric(df["BADHOLE_BASE"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            if "BADHOLE_BASE" in df.columns
            else cur_bh.copy()
        )
        sev_arr = (
            pd.to_numeric(df["BADHOLE_SEV"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            if "BADHOLE_SEV" in df.columns
            else np.where(cur_bh >= 0.5, 1.0, 0.0)
        )

        updated = cur_bh.copy()
        updated_sev = sev_arr.copy()
        modified_count = 0

        if req.action == "reset_to_base":
            updated = base_bh.copy()
            updated_sev = np.where(updated >= 0.5, np.maximum(updated_sev, 1.0), 0.0)
            modified_count = int(np.sum((updated >= 0.5) != (cur_bh >= 0.5)))
        else:
            if not req.depths:
                raise ValueError("No brushed depths provided.")
            target_depths = np.asarray(req.depths, dtype=float)
            target_depths = target_depths[np.isfinite(target_depths)]
            if target_depths.size == 0:
                raise ValueError("No finite brushed depths provided.")
            # Match within half a sample step (tolerance 0.02 m)
            tol = 0.02
            sorted_targets = np.sort(target_depths)
            idx_pos = np.searchsorted(sorted_targets, depth_arr)
            left_idx = np.clip(idx_pos - 1, 0, sorted_targets.size - 1)
            right_idx = np.clip(idx_pos, 0, sorted_targets.size - 1)
            dist = np.minimum(
                np.abs(depth_arr - sorted_targets[left_idx]),
                np.abs(depth_arr - sorted_targets[right_idx]),
            )
            hit = np.isfinite(depth_arr) & (dist <= tol)
            if req.action == "mark":
                modified_count = int(np.sum(hit & (updated < 0.5)))
                updated[hit] = 1.0
                updated_sev[hit] = np.maximum(updated_sev[hit], 1.0)
            else:
                modified_count = int(np.sum(hit & (updated >= 0.5)))
                updated[hit] = 0.0
                updated_sev[hit] = 0.0

        out_df = pd.DataFrame(
            {
                "DEPTH": df["DEPTH"].to_numpy(),
                "BADHOLE": updated,
                "BADHOLE_BASE": base_bh,
                "BADHOLE_SEV": updated_sev,
            }
        )
        saved_rows = 0
        if req.save:
            saved_rows = _save_curves_to_well(project_id, well_name, out_df)
        else:
            _update_in_memory_well_cache(project_id, well_name, out_df)

        stats = {
            col: _curve_summary_stats(out_df[col])
            for col in ("BADHOLE", "BADHOLE_BASE", "BADHOLE_SEV")
        }
        flagged_n = int(np.sum(updated >= 0.5))
        return {
            "well_name": well_name,
            "action": req.action,
            "modified_count": modified_count,
            "flagged_count": flagged_n,
            "total_samples": int(len(out_df)),
            "saved": req.save,
            "saved_rows": saved_rows,
            "stats": stats,
            **dataframe_to_columnar(out_df),
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Badhole brush override failed: {e}"
        ) from e


def _evaluate_hc_qc_assertions(
    nphi_raw: pd.Series,
    rhob_raw: pd.Series,
    nphi_hc: pd.Series,
    rhob_hc: pd.Series,
    hc_flag: pd.Series,
    shc_inv: Optional[pd.Series] = None,
    vsh_gr: Optional[pd.Series] = None,
    correction_method: str = "crossplot",
    angle_to_sand_line_deg: Optional[float] = None,
    shc_capped_count: int = 0,
    max_shc: Optional[float] = None,
) -> List[Dict[str, str]]:
    """Run automated physical and diagnostic QC checks on hydrocarbon-corrected logs."""
    assertions: List[Dict[str, str]] = []
    nr = pd.to_numeric(nphi_raw, errors="coerce")
    rr = pd.to_numeric(rhob_raw, errors="coerce")
    nh = pd.to_numeric(nphi_hc, errors="coerce")
    rh = pd.to_numeric(rhob_hc, errors="coerce")
    hf = pd.to_numeric(hc_flag, errors="coerce").fillna(0.0)

    non_coal = rr.notna() & (rr >= 1.80) & (rr <= 3.05) & rh.notna() & nh.notna()
    nv = int(non_coal.sum())
    if nv > 0:
        rhob_oob = int(((rh[non_coal] < 1.80) | (rh[non_coal] > 3.05)).sum())
        nphi_oob = int(((nh[non_coal] < -0.05) | (nh[non_coal] > 0.60)).sum())
        total_oob = max(rhob_oob, nphi_oob)
        pct = (total_oob / nv) * 100.0
        status = "pass" if total_oob == 0 else ("warn" if pct <= 2.0 else "fail")
        assertions.append(
            {
                "id": "hc_physical_bounds",
                "label": "Corrected NPHI_HC / RHOB_HC physical bounds",
                "status": status,
                "detail": (
                    f"All {nv} non-coal samples within RHOB [1.80, 3.05] g/cc and NPHI [-0.05, 0.60] v/v."
                    if total_oob == 0
                    else f"{rhob_oob} RHOB_HC and {nphi_oob} NPHI_HC out-of-bounds across {nv} non-coal samples."
                ),
            }
        )

    water_mask = (hf < 0.5) & nr.notna() & rr.notna() & nh.notna() & rh.notna()
    if shc_inv is not None:
        si = pd.to_numeric(shc_inv, errors="coerce")
        water_mask = water_mask & (si.isna() | (si <= 1e-6))
    nw = int(water_mask.sum())
    if nw > 0:
        max_dr = float((rh[water_mask] - rr[water_mask]).abs().max())
        max_dn = float((nh[water_mask] - nr[water_mask]).abs().max())
        status = (
            "pass"
            if (max_dr <= 0.002 and max_dn <= 0.002)
            else ("warn" if (max_dr <= 0.01 and max_dn <= 0.01) else "fail")
        )
        assertions.append(
            {
                "id": "water_zone_null",
                "label": "Water-zone null check (unflagged samples unchanged)",
                "status": status,
                "detail": f"Max |ΔRHOB| = {max_dr:.4f} g/cc, max |ΔNPHI| = {max_dn:.4f} v/v across {nw} water/unflagged samples.",
            }
        )

    hc_mask = (hf >= 0.5) & nr.notna() & rr.notna() & nh.notna() & rh.notna()
    nhc = int(hc_mask.sum())
    if nhc > 0:
        dr_hc = rh[hc_mask] - rr[hc_mask]
        dn_hc = nh[hc_mask] - nr[hc_mask]
        mean_dr = float(dr_hc.mean())
        mean_dn = float(dn_hc.mean())
        shifted_n = int(((dr_hc.abs() > 1e-4) | (dn_hc.abs() > 1e-4)).sum())
        if shifted_n == 0:
            status = "warn"
            detail = (
                f"0/{nhc} flagged samples shifted (Mean ΔRHOB = {mean_dr:+.4f} g/cc, "
                f"ΔNPHI = {mean_dn:+.4f} v/v) — check TVD coverage, correction angle, "
                "or fluid phase."
            )
        else:
            status = "pass" if (mean_dr >= -0.001 and mean_dn >= -0.001) else "warn"
            detail = (
                f"Mean ΔRHOB = {mean_dr:+.4f} g/cc, ΔNPHI = {mean_dn:+.4f} v/v "
                f"over {nhc} flagged samples ({shifted_n} shifted)."
            )
        assertions.append(
            {
                "id": "hc_shift_direction",
                "label": "HC-zone shift direction (NPHI & RHOB restoration)",
                "status": status,
                "detail": detail,
            }
        )
    else:
        assertions.append(
            {
                "id": "hc_shift_direction",
                "label": "HC-zone shift direction (density restoration)",
                "status": "pass",
                "detail": "No hydrocarbon-flagged samples in interval.",
            }
        )

    if vsh_gr is not None:
        vg = pd.to_numeric(vsh_gr, errors="coerce")
        shale_mask = (vg >= 0.5) & nr.notna() & rr.notna() & nh.notna() & rh.notna()
        ns = int(shale_mask.sum())
        if ns > 0:
            shifted = int(
                (
                    ((rh[shale_mask] - rr[shale_mask]).abs() > 0.01)
                    | ((nh[shale_mask] - nr[shale_mask]).abs() > 0.01)
                ).sum()
            )
            pct = (shifted / ns) * 100.0
            status = "pass" if pct <= 2.0 else ("warn" if pct <= 10.0 else "fail")
            assertions.append(
                {
                    "id": "shale_protection",
                    "label": "Shale non-distortion check (VSH_GR ≥ 0.5)",
                    "status": status,
                    "detail": f"{shifted}/{ns} ({pct:.1f}%) shale samples shifted > 0.01.",
                }
            )

    if shc_inv is not None and correction_method in (
        "invaded_zone_standard",
        "sxo_flushed_zone",
    ):
        si = pd.to_numeric(shc_inv, errors="coerce").dropna()
        if len(si) > 0:
            oob = int(((si < -1e-6) | (si > 1.0 + 1e-6)).sum())
            status = "pass" if oob == 0 else "fail"
            assertions.append(
                {
                    "id": "sxo_bounds",
                    "label": "Flushed-zone saturation bounds (0 ≤ SHC_INV ≤ 1)",
                    "status": status,
                    "detail": (
                        f"All {len(si)} finite SHC_INV values within [0, 1] (mean {float(si.mean()):.3f})."
                        if oob == 0
                        else f"{oob}/{len(si)} SHC_INV values outside [0, 1]."
                    ),
                }
            )

    if correction_method == "crossplot" and angle_to_sand_line_deg is not None:
        capped_pct = (shc_capped_count / nhc) * 100.0 if nhc > 0 else 0.0
        if angle_to_sand_line_deg < 15.0:
            cond_status = "fail"
            cond_detail = (
                f"Correction ray is within {angle_to_sand_line_deg:.1f}° of the clean-sand line "
                "(ill-conditioned in oil zones — use Flushed Zone (Sxo) instead)."
            )
        elif angle_to_sand_line_deg < 25.0 or (nhc > 0 and capped_pct > 5.0):
            cond_status = "warn"
            parts_c = [f"Ray-to-sand-line separation is {angle_to_sand_line_deg:.1f}°."]
            if shc_capped_count > 0 and max_shc is not None:
                parts_c.append(
                    f"{shc_capped_count}/{nhc} ({capped_pct:.1f}%) samples hit the S_hi <= {max_shc:.2f} physical cap (check radioactive sand GR or switch to Flushed (Sxo))."
                )
            cond_detail = " ".join(parts_c)
        else:
            cond_status = "pass"
            cond_detail = (
                f"Ray-to-sand-line separation is {angle_to_sand_line_deg:.1f}° (well-conditioned"
                + (
                    f"; {shc_capped_count} capped at S_hi <= {max_shc:.2f}"
                    if shc_capped_count > 0 and max_shc is not None
                    else ""
                )
                + ")."
            )
        assertions.append(
            {
                "id": "hc_ray_conditioning",
                "label": "Crossplot ray conditioning & saturation cap",
                "status": cond_status,
                "detail": cond_detail,
            }
        )

    return assertions
