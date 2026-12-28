"""Workspace compute submodule: _fluid_density_helpers."""

import re
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
)

import numpy as np
import pandas as pd

from quick_pp.app.backend.schemas.fluid_density import FluidDensityConfig
from quick_pp.app.backend.services.database import (
    _ephemeral_well_headers,
    resolve_db_well_name,
)
from quick_pp.app.backend.services.fluid_systems import (
    SCF_STB_TO_SM3_SM3,
    group_rows_by_system,
    load_fluid_system_rows,
    resolve_water_salinity_and_rw,
)
from quick_pp.app.backend.utils.db import get_db
from quick_pp.config import Config
from quick_pp.database import objects as db_objects
from quick_pp.fluid_type import estimate_fluid_properties
from quick_pp.porosity import estimate_continuous_rho_fluid
from quick_pp.saturation import estimate_rw_temperature_salinity
from quick_pp.scal import (
    grain_density_from_correlation,
    grain_density_from_correlation_multivariate,
)

from ._badhole_helpers import (
    _load_well_hole_sections,
    _resolve_badhole_mask,
)
from ._common import (
    _ephemeral_well_configs,
    _extract_stored_curve_units,
    _isolated_evaluation,
    _normalize_depth_unit,
    _resolve_log_column_exact,
    _resolve_stored_depth_unit,
    _tvd_array_to_meters,
)


def _resolve_fluid_zone_array(
    df: pd.DataFrame,
    depth: pd.Series,
    contacts: Optional[List[Dict[str, Any]]] = None,
) -> np.ndarray:
    """Classify each depth sample as 'GAS', 'OIL', 'WATER', or '' (unconstrained) from fluid contacts.

    Matches contacts by ``contact_type``, ``type``, or ``name`` (handling
    prefixed/compound labels such as ``"[B1 - S2] GOC"`` or ``"[B1 - S2] FWL"``).
    Uses ``contact["tvdss"]`` against the well's ``TVDSS`` curve when both are
    available (normalizing negative-down sign conventions), and otherwise
    compares ``contact["depth"]`` (MD) against ``depth`` (MD) so MD and TVDSS
    are never mixed. Supports zone-scoped contacts when ``ZONES`` is present.

    Petrophysical distinction between ``FWL`` and ``OWC``/``GWC``:
      * Explicit ``OWC`` / ``GWC`` acts as a hard hydrocarbon/water boundary.
      * ``FWL`` ($P_c = 0$) guarantees ``WATER`` strictly below ``FWL``, but does
        NOT force ``OIL`` above ``FWL`` when ``OWC`` is unidentifiable — poor/silty
        sands above ``FWL`` can still be 100% wet due to capillary entry pressure.
      * Proved limits (``WUT``, ``ODT``, ``GDT``, ``OUT``, ``GUT``) constrain known
        ``WATER`` (``>= WUT``) and proved ``OIL``/``GAS`` intervals while leaving
        unproved gaps unconstrained (``""``) so log curves decide.
    """

    n = len(df)
    zone = np.full(n, "", dtype=object)
    if not contacts:
        return zone

    def _classify_kinds(c: Dict[str, Any]) -> List[str]:
        raw = " ".join(
            str(c.get(k) or "") for k in ("contact_type", "type", "name")
        ).upper()
        kinds: List[str] = []
        for token in ("GOC", "GWC", "OWC", "FWL", "WUT", "ODT", "GDT", "OUT", "GUT"):
            if re.search(rf"(?<![A-Z0-9]){token}(?![A-Z0-9])", raw):
                kinds.append(token)
        if not kinds:
            if "GAS-OIL" in raw or "GAS/OIL" in raw:
                kinds.append("GOC")
            elif "GAS-WATER" in raw or "GAS/WATER" in raw:
                kinds.append("GWC")
            elif "OIL-WATER" in raw or "OIL/WATER" in raw:
                kinds.append("OWC")
            elif "FREE WATER" in raw:
                kinds.append("FWL")
            elif "WATER UP TO" in raw:
                kinds.append("WUT")
            elif "OIL DOWN TO" in raw:
                kinds.append("ODT")
            elif "GAS DOWN TO" in raw:
                kinds.append("GDT")
        return kinds

    def _safe_float(val: Any) -> Optional[float]:
        if val is None:
            return None
        try:
            f = float(val)
            return f if np.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    md_arr = pd.to_numeric(depth, errors="coerce").to_numpy(dtype=float)
    tvdss_col = next(
        (
            c
            for c in ("TVDSS", "TVD_SS", "DEPT_TVDSS", "DEPTH_TVDSS")
            if c in df.columns
        ),
        None,
    )
    tvdss_arr = (
        pd.to_numeric(df[tvdss_col], errors="coerce").to_numpy(dtype=float)
        if tvdss_col is not None
        else None
    )
    tvdss_is_neg = False
    if tvdss_arr is not None:
        fin_tvd = tvdss_arr[np.isfinite(tvdss_arr)]
        if fin_tvd.size > 0 and float((fin_tvd < 0).mean()) > 0.8:
            tvdss_is_neg = True

    def _pick_contact_ref(
        subset: List[Dict[str, Any]], target_kind: str
    ) -> Optional[Tuple[np.ndarray, float]]:
        for c in subset:
            if target_kind not in _classify_kinds(c):
                continue
            c_tvdss = _safe_float(c.get("tvdss"))
            c_md = _safe_float(c.get("depth"))
            if (
                c_tvdss is not None
                and tvdss_arr is not None
                and np.isfinite(tvdss_arr).any()
            ):
                if tvdss_is_neg and c_tvdss > 0:
                    return np.abs(tvdss_arr), abs(c_tvdss)
                if (not tvdss_is_neg) and c_tvdss < 0:
                    return np.abs(tvdss_arr), abs(c_tvdss)
                ref_cmp = np.abs(tvdss_arr) if tvdss_is_neg else tvdss_arr
                val_cmp = abs(c_tvdss) if tvdss_is_neg else c_tvdss
                return ref_cmp, val_cmp
            if c_md is not None:
                return md_arr, c_md
        return None

    def _apply_contacts_to_mask(mask: np.ndarray, subset: List[Dict[str, Any]]) -> None:
        if not mask.any() or not subset:
            return
        goc = _pick_contact_ref(subset, "GOC")
        owc = _pick_contact_ref(subset, "OWC")
        gwc = _pick_contact_ref(subset, "GWC")
        fwl = _pick_contact_ref(subset, "FWL")
        wut = _pick_contact_ref(subset, "WUT")
        odt = _pick_contact_ref(subset, "ODT")
        gdt = _pick_contact_ref(subset, "GDT")

        gas_base = goc if goc is not None else gwc
        explicit_hc_water = owc if owc is not None else gwc

        if (
            gas_base is None
            and explicit_hc_water is None
            and fwl is None
            and wut is None
            and odt is None
            and gdt is None
        ):
            return

        with np.errstate(invalid="ignore"):
            # 1. Proved hydrocarbon intervals & explicit contacts
            if gas_base is not None:
                g_ref, g_val = gas_base
                zone[mask & (g_ref < g_val)] = "GAS"
            elif gdt is not None:
                gdt_ref, gdt_val = gdt
                zone[mask & (gdt_ref <= gdt_val)] = "GAS"

            if explicit_hc_water is not None:
                w_ref, w_val = explicit_hc_water
                if gas_base is not None:
                    g_ref, g_val = gas_base
                    if gwc is None:  # 3-phase: oil leg between GOC and OWC
                        zone[mask & (g_ref >= g_val) & (w_ref <= w_val)] = "OIL"
                else:
                    zone[mask & (w_ref <= w_val)] = "OIL"
                zone[mask & (w_ref > w_val)] = "WATER"
            else:
                # No explicit log OWC/GWC: FWL does NOT equate to OWC!
                # Only mark proved oil down to ODT (if provided); leave unproved interval
                # between ODT and min(WUT, FWL) unconstrained ("") so logs decide.
                if odt is not None:
                    o_ref, o_val = odt
                    if gas_base is not None:
                        g_ref, g_val = gas_base
                        zone[mask & (g_ref >= g_val) & (o_ref <= o_val)] = "OIL"
                    elif gdt is not None:
                        gdt_ref, gdt_val = gdt
                        zone[mask & (gdt_ref > gdt_val) & (o_ref <= o_val)] = "OIL"
                    else:
                        zone[mask & (o_ref <= o_val)] = "OIL"

                # Below FWL (Pc = 0) is strictly WATER
                if fwl is not None:
                    f_ref, f_val = fwl
                    zone[mask & (f_ref > f_val)] = "WATER"

            # 2. Proved WUT always marks WATER at and below WUT (even if WUT < FWL in poor sand)
            if wut is not None:
                wut_ref, wut_val = wut
                zone[mask & (wut_ref >= wut_val)] = "WATER"

    zones_col = next(
        (c for c in ("ZONES", "ZONE") if c in df.columns),
        None,
    )
    has_scoped_contacts = any(str(c.get("zone") or "").strip() for c in contacts)
    if zones_col is not None and has_scoped_contacts:
        zone_vals = (
            df[zones_col].fillna("").astype(str).str.strip().str.upper().to_numpy()
        )
        unscoped = [c for c in contacts if not str(c.get("zone") or "").strip()]
        # Apply global/unscoped contacts as baseline, or all contacts if no unscoped exist
        _apply_contacts_to_mask(
            np.ones(n, dtype=bool), unscoped if unscoped else contacts
        )
        # Override with zone-specific contacts where zone matches
        by_zone: Dict[str, List[Dict[str, Any]]] = {}
        for c in contacts:
            cz = str(c.get("zone") or "").strip().upper()
            if cz:
                by_zone.setdefault(cz, []).append(c)
        for cz, subset in by_zone.items():
            z_mask = zone_vals == cz
            if z_mask.any():
                _apply_contacts_to_mask(z_mask, subset)
    else:
        _apply_contacts_to_mask(np.ones(n, dtype=bool), contacts)

    return zone


def _resolve_flushed_zone_inputs(
    project_id: int,
    well_name: str,
    df: pd.DataFrame,
    depth: pd.Series,
    temp_arr: np.ndarray,
    rxo_curve: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[str]]:
    """Resolve shallow resistivity (Rxo), downhole Rmf, OBM mask, and badhole flag per depth."""
    from quick_pp.environment import arps_resistivity, rw_from_salinity

    n = len(df)
    nan_arr = np.full(n, np.nan, dtype=float)
    d_arr = pd.to_numeric(depth, errors="coerce").to_numpy(dtype=float)

    def _pick_curve(name: str) -> Optional[np.ndarray]:
        col = name if name in df.columns else None
        if col is None:
            upper = name.upper()
            col = next((c for c in df.columns if str(c).upper() == upper), None)
        if col is None:
            return None
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        return vals if np.isfinite(vals).any() else None

    # 1. Shallow resistivity (Rxo)
    rxo_arr = nan_arr.copy()
    selected_rxo: Optional[str] = None
    rxo_req = (rxo_curve or "").strip().upper()
    if rxo_req == "NONE":
        selected_rxo = None
    elif rxo_req and rxo_req != "AUTO":
        cand = _pick_curve(rxo_curve or "")
        if cand is not None:
            rxo_arr = cand
            selected_rxo = rxo_curve
    else:
        for cand_name in (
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
        ):
            cand = _pick_curve(cand_name)
            if cand is not None and np.any(np.isfinite(cand) & (cand > 0)):
                rxo_arr = cand
                selected_rxo = cand_name
                break

    # 2. Well header fallback (mud_type, rmf, rmf_temp, mud_filtrate_salinity)
    well_header: Dict[str, Any] = {}
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            db_wn = resolve_db_well_name(project_id, well_name)
            if db_wn in set(proj.get_well_names()):
                well_obj = proj.get_well(db_wn)
                if well_obj._orm_well and isinstance(
                    well_obj._orm_well.header_data, dict
                ):
                    well_header = dict(well_obj._orm_well.header_data)
    except Exception:
        well_header = {}
    eph_hdr = _ephemeral_well_headers.get((project_id, well_name))
    if eph_hdr:
        well_header = {**well_header, **eph_hdr}

    default_mud = str(well_header.get("mud_type") or "WBM").strip().upper()
    if default_mud not in ("WBM", "OBM", "SBM"):
        default_mud = "WBM"

    def _opt_float(val: Any) -> Optional[float]:
        if val is None:
            return None
        try:
            f = float(val)
            return f if np.isfinite(f) else None
        except (TypeError, ValueError):
            return None

    hdr_rmf = _opt_float(well_header.get("rmf"))
    hdr_rmf_t = _opt_float(well_header.get("rmf_temp")) or 25.0
    hdr_sal = _opt_float(well_header.get("mud_filtrate_salinity"))

    sec_mud_types = np.full(n, default_mud, dtype=object)
    sec_rmf = np.full(
        n, hdr_rmf if (hdr_rmf is not None and hdr_rmf > 0) else np.nan, dtype=float
    )
    sec_rmf_t = np.full(n, hdr_rmf_t, dtype=float)
    sec_sal = np.full(n, hdr_sal if hdr_sal is not None else np.nan, dtype=float)

    hole_sections = _load_well_hole_sections(project_id, well_name)
    for sec in hole_sections or []:
        t_v = _opt_float(sec.get("top"))
        b_v = _opt_float(sec.get("bottom"))
        if t_v is None or b_v is None:
            continue
        if b_v < t_v:
            t_v, b_v = b_v, t_v
        sel = np.isfinite(d_arr) & (d_arr >= t_v) & (d_arr <= b_v)
        if not sel.any():
            continue
        s_mt = str(sec.get("mud_type") or default_mud).strip().upper()
        if s_mt in ("WBM", "OBM", "SBM"):
            sec_mud_types[sel] = s_mt
        s_rmf = _opt_float(sec.get("rmf"))
        s_sal = _opt_float(sec.get("mud_salinity"))
        s_rmft = _opt_float(sec.get("rmf_temp"))
        if s_rmf is not None and s_rmf > 0:
            sec_rmf[sel] = s_rmf
            if s_sal is None:
                sec_sal[sel] = np.nan
        elif s_sal is not None:
            sec_sal[sel] = s_sal
            sec_rmf[sel] = np.nan
        if s_rmft is not None:
            sec_rmf_t[sel] = s_rmft

    is_obm_arr = np.isin(sec_mud_types, ["OBM", "SBM"])

    # 3. Downhole Rmf for WBM samples: Arps(surface Rmf) > rw_from_salinity(mud_salinity) > ENV_RMF
    rmf_downhole = np.full(n, np.nan, dtype=float)
    has_surf_rmf = (~is_obm_arr) & np.isfinite(sec_rmf) & (sec_rmf > 0)
    if has_surf_rmf.any():
        rmf_downhole[has_surf_rmf] = np.asarray(
            arps_resistivity(
                sec_rmf[has_surf_rmf],
                sec_rmf_t[has_surf_rmf],
                temp_arr[has_surf_rmf],
            ),
            dtype=float,
        ).ravel()
    need_sal_rmf = (
        (~is_obm_arr)
        & (~np.isfinite(rmf_downhole))
        & np.isfinite(sec_sal)
        & (sec_sal > 0)
    )
    if need_sal_rmf.any():
        rmf_downhole[need_sal_rmf] = np.asarray(
            rw_from_salinity(temp_arr[need_sal_rmf], sec_sal[need_sal_rmf]),
            dtype=float,
        ).ravel()
    env_rmf = _pick_curve("ENV_RMF")
    if env_rmf is not None:
        use_env = (
            (~is_obm_arr)
            & (~np.isfinite(rmf_downhole))
            & np.isfinite(env_rmf)
            & (env_rmf > 0)
        )
        if use_env.any():
            rmf_downhole[use_env] = env_rmf[use_env]

    badhole_arr = _resolve_badhole_mask(df, auto_detect_if_missing=False).to_numpy(
        dtype=bool
    )
    return rxo_arr, rmf_downhole, is_obm_arr, badhole_arr, selected_rxo


def _load_well_mud_gas_peaks(project_id: int, well_name: str) -> List[Dict[str, Any]]:
    """Load discrete ancillary mud-gas peaks/shows for a well from ephemeral config or DB."""
    if _isolated_evaluation.get() is not None:
        return []
    eph = _ephemeral_well_configs.get(
        (project_id, well_name)
    ) or _ephemeral_well_configs.get(
        (project_id, resolve_db_well_name(project_id, well_name))
    )
    if isinstance(eph, dict) and isinstance(eph.get("mud_gas_peaks"), list):
        return list(eph["mud_gas_peaks"])
    try:
        with get_db() as session:
            proj = db_objects.Project.load(session, project_id=project_id)
            well_obj = proj.get_well(resolve_db_well_name(project_id, well_name))
            pk_df = well_obj.get_mud_gas_peaks()
            if isinstance(pk_df, pd.DataFrame) and not pk_df.empty:
                return pk_df.to_dict(orient="records")
    except Exception:
        pass
    return []


def _synthesize_mud_gas_from_peaks(
    depths: pd.Series,
    peaks: List[Dict[str, Any]],
    point_half_window_m: float = 5.0,
) -> Dict[str, pd.Series]:
    """Project discrete ancillary mud-gas peaks/intervals onto a well's depth grid.

    - Interval peaks (`depth` to `depth_bottom`) populate all samples inside `[depth, depth_bottom]`.
    - Single-depth point peaks (`depth_bottom is None`) populate samples within
      `depth ± point_half_window_m`, breaking ties in favor of the nearest peak.
    """
    d_arr = pd.to_numeric(depths, errors="coerce").to_numpy(dtype=float)
    n = len(d_arr)
    fields = ("TGAS", "C1", "C2", "C3", "IC4", "NC4", "C4", "IC5", "NC5", "C5")
    arrays = {f: np.full(n, np.nan, dtype=float) for f in fields}
    best_dist = np.full(n, np.inf, dtype=float)
    half_win = max(float(point_half_window_m or 5.0), 0.1)

    for peak in peaks or []:
        if not isinstance(peak, dict):
            continue
        d_top_raw = peak.get("depth")
        if d_top_raw is None:
            continue
        try:
            d_top = float(d_top_raw)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(d_top):
            continue
        d_bot_raw = peak.get("depth_bottom")
        d_bot = None
        if d_bot_raw is not None and pd.notna(d_bot_raw):
            try:
                val_b = float(d_bot_raw)
                if np.isfinite(val_b) and val_b > d_top:
                    d_bot = val_b
            except (TypeError, ValueError):
                d_bot = None

        if d_bot is not None:
            mask = np.isfinite(d_arr) & (d_arr >= d_top) & (d_arr <= d_bot)
            # Interval peaks have priority (distance 0) inside their span
            dist = np.where(mask, 0.0, np.inf)
        else:
            dist = np.abs(d_arr - d_top)
            mask = np.isfinite(d_arr) & (dist <= half_win)

        take = mask & (dist <= best_dist)
        if not np.any(take):
            continue
        best_dist = np.where(take, dist, best_dist)
        for f in fields:
            raw_v = peak.get(f.lower(), peak.get(f))
            if raw_v is not None and pd.notna(raw_v):
                try:
                    fv = float(raw_v)
                    if np.isfinite(fv) and fv >= 0.0:
                        arrays[f][take] = fv
                except (TypeError, ValueError):
                    pass

    return {
        f: pd.Series(arr, index=depths.index, dtype=float)
        for f, arr in arrays.items()
        if np.isfinite(arr).any()
    }


def _compute_continuous_rho_fluid(
    df: pd.DataFrame,
    depth: pd.Series,
    rhob_v: np.ndarray,
    rho_ma: np.ndarray,
    cfg: FluidDensityConfig,
    well_header: Optional[Dict[str, Any]] = None,
    contacts: Optional[List[Dict[str, Any]]] = None,
    badhole_mask: Optional[pd.Series] = None,
    hole_sections: Optional[List[Dict[str, Any]]] = None,
    vshale: Optional[np.ndarray] = None,
    project_id: Optional[int] = None,
    tvd_m_override: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Run the continuous RHO_FL engine for the valid samples of a well.

    Returns depth-aligned arrays for ``PHID``, ``PHID_RAW_100``, ``RHO_FL``,
    ``RHO_MF``, ``SXO_EST``, and ``RHO_FL_TIER``. ``PHID`` falls back to the
    static density porosity when the engine cannot produce a finite value.
    """
    from quick_pp.porosity import RHO_FL_TIER_ZONAL

    n = len(rhob_v)
    header = well_header or {}
    mud_type = str(cfg.mud_type).upper()
    force_tier = RHO_FL_TIER_ZONAL if str(cfg.mode).lower() == "zonal_coupled" else None

    # Depth reference for the P-T profile: prefer explicit tvd_m_override
    # (e.g. directional survey TVD already resolved in meters), else TVDSS/TVD
    # curves, else canonicalized measured depth.
    tvd_col = next(
        (
            c
            for c in ("TVDSS", "TVD_SS", "TVD", "DEPT_TVDSS", "DEPTH_TVDSS")
            if c in df.columns
        ),
        None,
    )
    header_curve_units = _extract_stored_curve_units(header)
    # Prefer canonical DB depth_uom when present; raw LAS header depth_unit/datum_unit
    # often records the original 'ft' source unit even after DEPTH was stored in 'm'.
    well_depth_unit = _normalize_depth_unit(
        header.get("depth_uom") or header.get("depth_unit") or header.get("datum_unit")
    )
    depth_vals = depth.to_numpy(dtype=float)
    depth_unit_resolved = _resolve_stored_depth_unit(
        depth_vals,
        header=header,
        curve_units=header_curve_units,
        well_depth_unit=well_depth_unit,
    )
    depth_m, _ = _tvd_array_to_meters(
        depth_vals,
        tvd_unit=depth_unit_resolved,
        well_depth_unit=well_depth_unit,
        is_subsea=False,
    )
    if tvd_col is not None:
        tvd_raw = pd.to_numeric(df[tvd_col], errors="coerce").to_numpy(dtype=float)
        tvd_col_up = str(tvd_col).upper()
        tvd_col_m, _ = _tvd_array_to_meters(
            tvd_raw,
            tvd_unit=header_curve_units.get(tvd_col_up),
            well_depth_unit=well_depth_unit,
            is_subsea=tvd_col_up in ("TVDSS", "TVD_SS", "DEPT_TVDSS", "DEPTH_TVDSS"),
        )
        tvd_m = np.where(np.isfinite(tvd_col_m), tvd_col_m, depth_m)
    else:
        tvd_m = depth_m
    if tvd_m_override is not None:
        tvd_ov = np.asarray(tvd_m_override, dtype=float).ravel()
        if tvd_ov.size == n and np.isfinite(tvd_ov).any():
            tvd_m = np.where(np.isfinite(tvd_ov), tvd_ov, tvd_m)

    temp_curve = None
    pres_curve = None
    for name in ("TEMP", "TEMPERATURE", "ENV_TEMP_C"):
        if name in df.columns:
            cand_t = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(cand_t).any():
                temp_curve = cand_t
                break
    for name in ("PRES", "PRESSURE"):
        if name in df.columns:
            pres_curve = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
            break

    fluids = estimate_fluid_properties(
        tvd=tvd_m,
        temp_grad=cfg.temp_grad,
        surf_temp=cfg.surf_temp,
        pres_grad=cfg.pres_grad,
        surf_pres=cfg.surf_pres,
        gas_gravity=cfg.gas_gravity,
        oil_api=cfg.oil_api,
        gor=cfg.gor_scf_stb * 0.1781076067,  # scf/stb -> Sm3/Sm3
        salinity_ppm=cfg.water_salinity_ppm,
        temp_curve=temp_curve,
        pres_curve=pres_curve,
    )
    temp_arr = np.asarray(fluids["TEMP_FL"], dtype=float)
    pres_arr = np.asarray(fluids["PRES_FL"], dtype=float)
    rho_w_profile = np.asarray(fluids["RHO_W"], dtype=float)
    rho_o_app_arr = np.asarray(fluids["RHO_O_APP"], dtype=float)
    rho_g_app_arr = np.asarray(fluids["RHO_G_APP"], dtype=float)
    fs_rows_fd = (
        load_fluid_system_rows(project_id, df) if project_id is not None else None
    )
    if fs_rows_fd is not None and fs_rows_fd.systems:
        for fs_key, fs_mask in group_rows_by_system(fs_rows_fd):
            if not fs_key:
                continue
            sys_vals = fs_rows_fd.systems[fs_key]
            fs_sal_arr = fs_rows_fd.array("formation_water_salinity_ppm")[fs_mask]
            sys_sal = (
                float(np.nanmedian(fs_sal_arr))
                if np.isfinite(fs_sal_arr).any()
                else float(cfg.water_salinity_ppm)
            )
            sys_api = (
                float(sys_vals["oil_api"])
                if sys_vals.get("oil_api") is not None
                else float(cfg.oil_api)
            )
            sys_gor = (
                float(sys_vals["gor_scf_stb"])
                if sys_vals.get("gor_scf_stb") is not None
                else float(cfg.gor_scf_stb)
            )
            sys_sg = (
                float(sys_vals["gas_sg"])
                if sys_vals.get("gas_sg") is not None
                else float(cfg.gas_gravity)
            )
            sub_fl = estimate_fluid_properties(
                tvd=tvd_m[fs_mask],
                temp_grad=cfg.temp_grad,
                surf_temp=cfg.surf_temp,
                pres_grad=cfg.pres_grad,
                surf_pres=cfg.surf_pres,
                gas_gravity=sys_sg,
                oil_api=sys_api,
                gor=sys_gor * SCF_STB_TO_SM3_SM3,
                salinity_ppm=sys_sal,
                temp_curve=temp_curve[fs_mask] if temp_curve is not None else None,
                pres_curve=pres_curve[fs_mask] if pres_curve is not None else None,
            )
            rho_w_profile[fs_mask] = np.asarray(sub_fl["RHO_W"], dtype=float)
            rho_o_app_arr[fs_mask] = np.asarray(sub_fl["RHO_O_APP"], dtype=float)
            rho_g_app_arr[fs_mask] = np.asarray(sub_fl["RHO_G_APP"], dtype=float)

    fluid_zone = _resolve_fluid_zone_array(df, depth, contacts)

    # Apparent hydrocarbon density: honour explicit fluid_zone contacts (GAS/OIL)
    # first, falling back to OIL_FLAG/GAS_FLAG (or VOIL/VGAS) weights, else oil.
    def _weight(name: str) -> Optional[np.ndarray]:
        col = next((c for c in df.columns if str(c).upper() == name), None)
        if col is None:
            return None
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        return np.maximum(np.nan_to_num(vals, nan=0.0), 0.0)

    oil_w = _weight("OIL_FLAG")
    if oil_w is None:
        oil_w = _weight("VOIL")
    gas_w = _weight("GAS_FLAG")
    if gas_w is None:
        gas_w = _weight("VGAS")
    if oil_w is None and gas_w is None:
        oil_frac = np.ones(n, dtype=float)
        gas_frac = np.zeros(n, dtype=float)
    else:
        oil_w = oil_w if oil_w is not None else np.zeros(n, dtype=float)
        gas_w = gas_w if gas_w is not None else np.zeros(n, dtype=float)
        total_w = oil_w + gas_w
        oil_frac = np.divide(oil_w, total_w, out=np.ones_like(oil_w), where=total_w > 0)
        gas_frac = np.divide(
            gas_w, total_w, out=np.zeros_like(gas_w), where=total_w > 0
        )
    rho_h_from_flags = oil_frac * rho_o_app_arr + gas_frac * rho_g_app_arr
    rho_h_app = np.where(
        fluid_zone == "GAS",
        rho_g_app_arr,
        np.where(fluid_zone == "OIL", rho_o_app_arr, rho_h_from_flags),
    )
    rho_h_app = np.where(np.isfinite(rho_h_app), rho_h_app, 0.75)

    # Resolve shale volume for shale guard / Simandoux shaly-sand conductivity
    vsh_arr: Optional[np.ndarray] = None
    if vshale is not None:
        vsh_cand = np.asarray(vshale, dtype=float).ravel()
        if vsh_cand.size == n and np.isfinite(vsh_cand).any():
            vsh_arr = np.clip(np.where(np.isfinite(vsh_cand), vsh_cand, 0.0), 0.0, 1.0)
    if vsh_arr is None:
        for col_cand in ("VCLAY", "VSHALE", "VSH"):
            c_match = next((c for c in df.columns if str(c).upper() == col_cand), None)
            if c_match is not None:
                v_vals = pd.to_numeric(df[c_match], errors="coerce").to_numpy(
                    dtype=float
                )
                if np.isfinite(v_vals).any():
                    vsh_arr = np.clip(
                        np.where(np.isfinite(v_vals), v_vals, 0.0), 0.0, 1.0
                    )
                    break

    # Mud-filtrate salinity: explicit config > well header > surface Rmf.
    salinity_ppm = cfg.mud_salinity_ppm
    if salinity_ppm is None:
        hdr_sal = header.get("mud_filtrate_salinity")
        if hdr_sal is not None:
            try:
                salinity_ppm = float(hdr_sal)
            except (TypeError, ValueError):
                salinity_ppm = None
    rmf_surface = cfg.rmf_surface
    if rmf_surface is None:
        hdr_rmf = header.get("rmf")
        if hdr_rmf is not None:
            try:
                rmf_surface = float(hdr_rmf)
            except (TypeError, ValueError):
                rmf_surface = None
    # Rmf measurement temperature: explicit config > well header > 25 degC
    # (same precedence as salinity and Rmf, so a manual edit is never ignored).
    rmf_temp_c = cfg.rmf_meas_temp_c
    if rmf_temp_c is None:
        rmf_temp_c = 25.0
        hdr_rmf_temp = header.get("rmf_temp")
        if hdr_rmf_temp is not None:
            try:
                rmf_temp_c = float(hdr_rmf_temp)
            except (TypeError, ValueError):
                rmf_temp_c = 25.0

    # Single primary WBM filtrate input so density (salinity) and resistivity (Rmf)
    # describe the same filtrate.
    if cfg.filtrate_primary == "rmf" and rmf_surface is not None and rmf_surface > 0:
        from quick_pp.porosity import salinity_from_rmf as _sal_from_rmf

        salinity_ppm = float(_sal_from_rmf(float(rmf_surface), float(rmf_temp_c)))
    elif (
        cfg.filtrate_primary == "salinity"
        and salinity_ppm is not None
        and np.isfinite(salinity_ppm)
    ):
        rmf_surface = None

    obm_base = cfg.obm_filtrate_density
    hdr_mf_density = header.get("mud_filtrate_density")
    if mud_type in ("OBM", "SBM") and hdr_mf_density is not None:
        try:
            obm_base = float(hdr_mf_density)
        except (TypeError, ValueError):
            obm_base = cfg.obm_filtrate_density

    # Resistivity curves for the tier routing.
    def _curve(name: Optional[str]) -> Optional[np.ndarray]:
        if not name:
            return None
        col = name if name in df.columns else None
        if col is None:
            upper = name.upper()
            col = next((c for c in df.columns if str(c).upper() == upper), None)
        if col is None:
            return None
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        return vals if np.isfinite(vals).any() else None

    rxo_req = (cfg.rxo_curve or "").strip().upper()
    if rxo_req == "NONE":
        rxo = None
    elif rxo_req and rxo_req != "AUTO":
        rxo = _curve(cfg.rxo_curve)
    else:
        rxo = None
        for cand in (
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
        ):
            rxo = _curve(cand)
            if rxo is not None:
                break
    rt = _curve(cfg.rt_curve)
    if rt is None:
        for cand in (
            "RT_ENV_CORR",
            *Config.CANONICAL_CURVE_ALIASES.get("RT", ("RT",)),
        ):
            rt = _curve(cand)
            if rt is not None:
                break

    # Downhole Rw for the Sw fallback (respects project Fluid Systems when available).
    if cfg.rw is not None and cfg.rw > 0:
        rw_downhole = np.full(n, float(cfg.rw), dtype=float)
    elif fs_rows_fd is not None and fs_rows_fd.systems:
        _, rw_downhole, _, _ = resolve_water_salinity_and_rw(
            fs_rows_fd, temp_arr, default_salinity=max(cfg.water_salinity_ppm, 100.0)
        )
    else:
        rw_downhole = np.asarray(
            estimate_rw_temperature_salinity(
                temp_arr, max(cfg.water_salinity_ppm, 100.0)
            ),
            dtype=float,
        ).ravel()

    # Downhole Rmf for the Tier 1 Archie Sxo: prefer measured surface Rmf
    # converted to formation temperature via Arps' equation, else derive from
    # WBM salinity via Bateman-Konen, else fall back to ENV_RMF if present.
    from quick_pp.environment import arps_resistivity, rw_from_salinity

    rmf_downhole = None
    if mud_type == "WBM":
        if rmf_surface is not None and rmf_surface > 0:
            rmf_downhole = np.asarray(
                arps_resistivity(rmf_surface, rmf_temp_c, temp_arr), dtype=float
            ).ravel()
        elif salinity_ppm is not None and np.isfinite(salinity_ppm):
            rmf_downhole = np.asarray(
                rw_from_salinity(temp_arr, salinity_ppm), dtype=float
            ).ravel()
        else:
            rmf_downhole = _curve("ENV_RMF")

    badhole_arr = (
        badhole_mask.to_numpy(dtype=bool)
        if badhole_mask is not None
        else np.zeros(n, dtype=bool)
    )

    # Apply per-interval mud properties from Hole Sections when enabled and available
    if getattr(cfg, "use_hole_sections", True) and hole_sections:
        d_arr = pd.to_numeric(depth, errors="coerce").to_numpy(dtype=float)
        sec_mud_types = np.full(n, mud_type, dtype=object)
        default_sal = float(salinity_ppm) if salinity_ppm is not None else np.nan
        sec_sal = np.full(n, default_sal, dtype=float)
        sec_rmf = np.full(
            n,
            float(rmf_surface)
            if (rmf_surface is not None and rmf_surface > 0)
            else np.nan,
            dtype=float,
        )
        sec_rmf_t = np.full(n, float(rmf_temp_c), dtype=float)
        sec_filt_den = np.full(n, np.nan, dtype=float)
        any_matched = False
        for sec in hole_sections:
            try:
                t_v = float(sec.get("top"))
                b_v = float(sec.get("bottom"))
            except (TypeError, ValueError):
                continue
            if b_v < t_v:
                t_v, b_v = b_v, t_v
            sel = np.isfinite(d_arr) & (d_arr >= t_v) & (d_arr <= b_v)
            if not sel.any():
                continue
            any_matched = True
            s_mt = str(sec.get("mud_type") or mud_type).strip().upper()
            if s_mt in ("WBM", "OBM", "SBM"):
                sec_mud_types[sel] = s_mt
            s_sal = sec.get("mud_salinity")
            s_rmf = sec.get("rmf")
            has_sec_sal = s_sal is not None and np.isfinite(float(s_sal))
            has_sec_rmf = (
                s_rmf is not None and np.isfinite(float(s_rmf)) and float(s_rmf) > 0
            )
            if has_sec_sal:
                sec_sal[sel] = float(s_sal)
                if not has_sec_rmf:
                    # Section defines salinity only: do not inherit the fallback Rmf.
                    sec_rmf[sel] = np.nan
            if has_sec_rmf:
                sec_rmf[sel] = float(s_rmf)
                if not has_sec_sal:
                    # Section defines Rmf only: back-fill salinity from it below.
                    sec_sal[sel] = np.nan
            s_rmft = sec.get("rmf_temp")
            if s_rmft is not None and np.isfinite(float(s_rmft)):
                sec_rmf_t[sel] = float(s_rmft)
            s_fden = sec.get("filtrate_density")
            if s_fden is not None and np.isfinite(float(s_fden)) and float(s_fden) > 0:
                sec_filt_den[sel] = float(s_fden)

        if any_matched:
            from quick_pp.environment import arps_resistivity
            from quick_pp.porosity import salinity_from_rmf

            is_obm_mask = np.isin(sec_mud_types, ["OBM", "SBM"])
            # Back-fill WBM salinity from section Rmf where salinity wasn't explicitly set
            need_sal = (~is_obm_mask) & (~np.isfinite(sec_sal)) & np.isfinite(sec_rmf)
            if need_sal.any():
                for idx_s in np.flatnonzero(need_sal):
                    sec_sal[idx_s] = salinity_from_rmf(
                        float(sec_rmf[idx_s]), float(sec_rmf_t[idx_s])
                    )

            rmf_dh_sec = np.full(n, np.nan, dtype=float)
            has_s_rmf = (~is_obm_mask) & np.isfinite(sec_rmf) & (sec_rmf > 0)
            if has_s_rmf.any():
                rmf_dh_sec[has_s_rmf] = arps_resistivity(
                    sec_rmf[has_s_rmf], sec_rmf_t[has_s_rmf], temp_arr[has_s_rmf]
                )
            need_rmf_dh = (
                (~is_obm_mask) & (~np.isfinite(rmf_dh_sec)) & np.isfinite(sec_sal)
            )
            if need_rmf_dh.any():
                rmf_dh_sec[need_rmf_dh] = rw_from_salinity(
                    temp_arr[need_rmf_dh], sec_sal[need_rmf_dh]
                )

            def _run_slice(mask: np.ndarray, m_type: str) -> Dict[str, np.ndarray]:
                sal_in = (
                    None
                    if m_type != "WBM"
                    else np.where(np.isfinite(sec_sal[mask]), sec_sal[mask], 5000.0)
                )
                rmf_dh_in = None if m_type != "WBM" else rmf_dh_sec[mask]
                fden_slice = sec_filt_den[mask]
                if m_type != "WBM" and np.isfinite(fden_slice).any():
                    obm_in: Any = np.where(
                        np.isfinite(fden_slice), fden_slice, float(obm_base)
                    )
                else:
                    obm_in = obm_base
                rho_mf_ovr = (
                    fden_slice
                    if (m_type == "WBM" and np.isfinite(fden_slice).any())
                    else None
                )
                return estimate_continuous_rho_fluid(
                    rhob=rhob_v[mask],
                    rhoma=rho_ma[mask] if np.ndim(rho_ma) > 0 else rho_ma,
                    tvd=tvd_m[mask],
                    temp_c=temp_arr[mask],
                    pressure_mpa=pres_arr[mask],
                    mud_type=m_type,
                    salinity_ppm=sal_in,
                    rmf=None,
                    rmf_temp_c=rmf_temp_c,
                    obm_base_density=obm_in,
                    rho_mf_override=rho_mf_ovr,
                    rho_w=rho_w_profile[mask],
                    rho_h_app=rho_h_app[mask],
                    rxo=rxo[mask] if rxo is not None else None,
                    rt=rt[mask] if rt is not None else None,
                    rmf_downhole=rmf_dh_in,
                    rw_downhole=rw_downhole[mask],
                    badhole_flag=badhole_arr[mask],
                    fluid_zone=fluid_zone[mask],
                    a=cfg.a,
                    m=cfg.m,
                    n=cfg.n,
                    flush_exponent=cfg.flush_exponent,
                    default_shr_gas=cfg.default_shr_gas,
                    default_shr_oil=cfg.default_shr_oil,
                    vshale=vsh_arr[mask] if vsh_arr is not None else None,
                    shale_vsh_cutoff=cfg.shale_vsh_cutoff,
                    rsh=cfg.rsh,
                    min_sxo_wbm=cfg.min_sxo_wbm,
                    force_tier=force_tier,
                    max_iter=cfg.max_iter,
                    tol=cfg.tol,
                )

            if is_obm_mask.all():
                return _run_slice(np.ones(n, dtype=bool), "OBM")
            if (~is_obm_mask).all():
                return _run_slice(np.ones(n, dtype=bool), "WBM")
            wbm_mask = ~is_obm_mask
            res_w = _run_slice(wbm_mask, "WBM")
            res_o = _run_slice(is_obm_mask, "OBM")
            combined_res: Dict[str, np.ndarray] = {}
            for k in res_w.keys():
                arr = np.empty(n, dtype=res_w[k].dtype)
                arr[wbm_mask] = res_w[k]
                arr[is_obm_mask] = res_o[k]
                combined_res[k] = arr
            return combined_res

    result = estimate_continuous_rho_fluid(
        rhob=rhob_v,
        rhoma=rho_ma,
        tvd=tvd_m,
        temp_c=temp_arr,
        pressure_mpa=pres_arr,
        mud_type=mud_type,
        salinity_ppm=salinity_ppm,
        rmf=rmf_surface,
        rmf_temp_c=rmf_temp_c,
        obm_base_density=obm_base,
        rho_w=rho_w_profile,
        rho_h_app=rho_h_app,
        rxo=rxo,
        rt=rt,
        rmf_downhole=rmf_downhole,
        rw_downhole=rw_downhole,
        badhole_flag=badhole_arr,
        fluid_zone=fluid_zone,
        a=cfg.a,
        m=cfg.m,
        n=cfg.n,
        flush_exponent=cfg.flush_exponent,
        default_shr_gas=cfg.default_shr_gas,
        default_shr_oil=cfg.default_shr_oil,
        vshale=vsh_arr,
        shale_vsh_cutoff=cfg.shale_vsh_cutoff,
        rsh=cfg.rsh,
        min_sxo_wbm=cfg.min_sxo_wbm,
        force_tier=force_tier,
        max_iter=cfg.max_iter,
        tol=cfg.tol,
    )
    return result


def _resolve_grain_density_driver(df: pd.DataFrame, preferred: str) -> Optional[str]:
    """Resolve the grain-density correlation driver column (CGR preferred, GR fallback).

    Matches case-insensitively, trying the preferred column first, then CGR, SGR, GR, GAMMA.
    """
    fallbacks = ("CGR", "SGR", "GR", "GAMMA")
    upper_map = {str(c).upper(): c for c in df.columns}
    for candidate in (preferred, *fallbacks):
        key = str(candidate or "").upper()
        if key and key in upper_map:
            return upper_map[key]
    return None


def _apply_grain_density_correlation(
    df: pd.DataFrame,
    valid_mask: pd.Series,
    cfg: Any,
) -> Optional[np.ndarray]:
    """Predict a continuous matrix density from a calibrated (multi-)log correlation.

    Handles both payload shapes:

    * multi-log ridge/Huber (``driver_cols`` + ``coef``/``center``/``scale``) via
      :func:`grain_density_from_correlation_multivariate`, and
    * the single anchored gamma driver via :func:`grain_density_from_correlation`.

    Args:
        df (pd.DataFrame): Full well dataframe (unfiltered by `valid_mask`).
        valid_mask (pd.Series): Boolean mask of rows included in the porosity computation.
        cfg: Calibrated correlation payload (``GrainDensityCorrelation``).

    Returns:
        np.ndarray | None: Predicted rho_ma aligned with the masked rows, or None when a
        requested driver is unavailable in the dataframe.
    """
    selection = valid_mask.to_numpy()

    driver_cols = list(getattr(cfg, "driver_cols", []) or [])
    coef = list(getattr(cfg, "coef", []) or [])
    scale = list(getattr(cfg, "scale", []) or [])
    if driver_cols and coef and scale and len(coef) == len(driver_cols):
        names = [str(n) for n in driver_cols]
        resolved = [_resolve_log_column_exact(df, n) for n in names]
        if any(col is None for col in resolved):
            return None
        matrix = np.column_stack(
            [
                pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)[selection]
                for col in resolved
            ]
        )
        center = list(getattr(cfg, "center", []) or [])
        if len(center) != len(names):
            center = [0.0] * len(names)
        intercept = getattr(cfg, "intercept", None)
        fit = {
            "driver_names": names,
            "center": center,
            "scale": scale,
            "coef": coef,
            "intercept": (
                float(intercept) if intercept is not None else float(cfg.rho_ma_clean)
            ),
            "rho_ma_clean": float(cfg.rho_ma_clean),
            "rho_ma_min": float(cfg.rho_ma_min),
            "rho_ma_max": float(cfg.rho_ma_max),
        }
        return np.asarray(
            grain_density_from_correlation_multivariate(
                matrix, fit, driver_names=names
            ),
            dtype=float,
        )

    driver_col = _resolve_grain_density_driver(df, cfg.driver_col)
    if driver_col is None:
        return None
    driver_v = pd.to_numeric(df[driver_col], errors="coerce").to_numpy(dtype=float)[
        selection
    ]
    return np.asarray(
        grain_density_from_correlation(
            driver_v,
            rho_ma_clean=cfg.rho_ma_clean,
            k=cfg.k,
            driver_clean=cfg.driver_clean,
            rho_ma_min=cfg.rho_ma_min,
            rho_ma_max=cfg.rho_ma_max,
        ),
        dtype=float,
    )
