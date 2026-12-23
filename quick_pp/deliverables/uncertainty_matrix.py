r"""Petrophysical Uncertainty Matrix, Dual-Track OAT Tornado Sensitivity, Correlated LHS Scenarios & 3D Handoff Table.

Produces the senior petrophysicist uncertainty handover package with strict separation between
**Deterministic OAT Sensitivity** (Low / Base / High one-at-a-time parameter swings) and
**Probabilistic Correlated Monte Carlo** (P90 / P50 / P10 / Mean under SPE-PRMS exceedance):

1. **Dual-Track OAT Sensitivity Matrix** (never conflating resistivity CPI with SHF capillary physics):
   - **Log-Based CPI (`LOG_CPI`)**: Perturbs ``Rw`` (with Waxman-Smits clay-conductivity damping when
     shaly-sand mode is active), ``m``, ``n``, ``rho_ma``, ``rho_fl`` (flushed-zone fluid density),
     ``rho_sh`` (shale/clay density), ``Vsh Bias`` (coupled into clay-bound water / ``PHIE`` &
     shale conductance), and cutoffs (``Vsh``, ``Phi``, ``Sw``).
   - **SHF-Initialized Static Model (`SHF_INITIALIZED`)**: Evaluates the actual calibrated SHF
     equation (``leverett_j``, ``pseudo_height``, ``skelt_harrison``, or ``cuddy``, supporting both
     per-RT and ``GLOBAL`` fits) across compartment-specific FWLs, perturbing ``FWL_TVDSS``,
     ``Swirr``, ``SHF Curve Fit (a, b Regression)``, ``SHF IFT·cos(θ) / Capillary Scale``,
     ``k-phi Multiplier`` (inside $J \propto \sqrt{k/\phi}$), ``rho_ma``, ``Vsh Bias`` (coupled into
     clay-bound water ``Swb`` / ``PHIE`` and clay pore-throat permeability occlusion so it is
     physically distinct from ``Vsh Cutoff``), and cutoffs.
2. **Crestal-Well / Capillary Transition-Zone Diagnostic (`shf_diagnostics_df`)**:
   - Quantifies ``HAFWL`` distribution vs. estimated capillary transition-zone height ($H_{TZ}$)
     and reports the percentage of pay samples sitting on the flat $S_{wirr}$ plateau.
   - Automatically evaluates a **Synthetic Flank / Transition-Zone Profile** when crestal well
     tracks sit predominantly above $H_{TZ}$ so the geomodeler does not erroneously screen
     ``FWL_TVDSS``, ``k-phi``, or ``IFT·cos(θ)`` out of the 3D static model uncertainty matrix.
3. **Correlated Latin Hypercube Scenarios (`scenarios_df`)**:
   - Uses a Gaussian copula over LHS realizations to honor physical parameter correlations
     (Pickett water-leg $R_w$–$m$ coupling, $\rho_{ma}$–$m$, and $k$–$S_{wirr}$ anti-correlation),
     reporting probabilistic ``P90 (Low) / P50 (Base) / P10 (High) / Mean`` alongside explicit
     ``DETERMINISTIC_MIN`` / ``DETERMINISTIC_MAX`` bounding envelopes.
4. **Bundled 3D Static Model Handoff Scenarios (`handoff_3d_scenarios_df`)**:
   - Translates internal CPI knobs into per-Rock-Type Petrel/RMS grid inputs (Low/Base/High
     $\Delta\phi$, NTG, SHF $a$/$b$/$S_{w,\min}$, $k$-multipliers, $k_v/k_h$, and compartment FWLs).
5. **Synchronized 2-Panel Tornado PNG (`tornado_sensitivity.png`)**:
   - Identical locked x-axis limits across Log CPI and SHF panels for undistorted visual comparison,
     labeled clearly as **Deterministic Low / Base / High (OAT Sensitivity)**.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, qmc, truncnorm

from quick_pp import logger
from quick_pp.deliverables.context import DeliverablesContext
from quick_pp.deliverables.dynamic_model import DynamicDeliverablesBundle
from quick_pp.deliverables.static_model import StaticDeliverablesBundle
from quick_pp.deliverables.validators import _lookup_sw_from_jfunc_table

# Shared cutoff clamp boundaries used identically for BOTH display labels and evaluation
VSH_CUT_BOUNDS: Tuple[float, float] = (0.05, 0.95)
PHI_CUT_BOUNDS: Tuple[float, float] = (0.01, 0.35)
SW_CUT_BOUNDS: Tuple[float, float] = (0.10, 1.00)


@dataclass
class UncertaintyDeliverablesBundle:
    """Aggregated Petrophysical Uncertainty Matrix, Dual-Track Tornados, Correlated Scenarios & 3D Handoff."""

    matrix_df: pd.DataFrame
    scenarios_df: pd.DataFrame
    log_matrix_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    shf_matrix_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    handoff_3d_scenarios_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    shf_diagnostics_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    tornado_png: Optional[bytes] = None
    base_hcpv: float = 0.0
    base_hcpv_log: float = 0.0
    base_hcpv_shf: float = 0.0
    notes: List[str] = field(default_factory=list)


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _format_vsh_uncertainty_source(ctx: DeliverablesContext) -> str:
    """Summarize the configured Vshale GR transform & baseline provenance for the matrix."""
    transforms: List[str] = []
    modes: List[str] = []
    for w in ctx.wells:
        gamma_cfg = w.config.get("gamma") if isinstance(w.config, dict) else None
        if isinstance(gamma_cfg, dict):
            tr = str(gamma_cfg.get("vsh_gr_transform") or "").strip().lower()
            bm = str(gamma_cfg.get("vsh_gr_baseline_mode") or "").strip().lower()
            if tr:
                transforms.append(tr)
            if bm:
                modes.append(bm)
    if not transforms and not modes:
        return "GR_ND_ENDPOINTS (CBW/PHIE coupled)"
    tr_lbl = transforms[0] if transforms else "linear"
    bm_lbl = modes[0] if modes else "constant"
    return f"GR_ENDPOINTS ({tr_lbl}, {bm_lbl} baseline; CBW/PHIE coupled)"


def _extract_well_param(
    ctx: DeliverablesContext, keys: Tuple[str, ...], default: float
) -> Tuple[float, str]:
    """Pull median parameter value from well configs if persisted, else return default."""
    vals: List[float] = []
    for w in ctx.wells:
        for k in keys:
            v = _safe_float(w.config.get(k))
            if v is not None and v > 0:
                vals.append(v)
                break
    if vals:
        return float(np.median(vals)), "PROJECT_CONFIG"
    return float(default), "DEFAULT_BOUNDS"


def _detect_shaly_sand_mode(ctx: DeliverablesContext) -> bool:
    """Detect whether project wells use Waxman-Smits / Dual-Water / shaly-sand saturation."""
    for w in ctx.wells:
        m_str = str(
            w.config.get("sw_method")
            or w.config.get("saturation_method")
            or w.config.get("water_saturation_model")
            or ""
        ).lower()
        if any(
            tok in m_str
            for tok in ("waxman", "ws", "dual", "simandoux", "indonesia", "shaly")
        ):
            return True
        if any(c in w.df.columns for c in ("SW_WS", "QVN", "B_WS")):
            return True
    return False


def _build_compartment_fwl_map(
    ctx: DeliverablesContext,
    static_bundle: StaticDeliverablesBundle,
    dynamic_bundle: Optional[DynamicDeliverablesBundle],
) -> Tuple[
    Dict[str, Tuple[Optional[float], float]],
    Optional[float],
    float,
    Optional[float],
    str,
]:
    """Build per-zone/compartment FWL (positive-down in target units) and delta_g lookup."""
    sign = -1.0 if ctx.units.tvdss_sign == "negative_down" else 1.0
    default_fwl_pos: Optional[float] = None
    default_delta_g = 0.113 if ctx.units.gradient_unit == "psi/ft" else 0.0256
    fwl_half_spread: Optional[float] = None
    fwl_src = "DEFAULT_BOUNDS"

    zone_map: Dict[str, Tuple[Optional[float], float]] = {}

    if dynamic_bundle is not None and not dynamic_bundle.equil_df.empty:
        spreads: List[float] = []
        fwl_vals: List[float] = []
        for idx_eq, erow in dynamic_bundle.equil_df.iterrows():
            eq_fwl = (
                float(erow["FWL_TVDSS"]) * sign
                if pd.notna(erow.get("FWL_TVDSS"))
                else None
            )
            gw = _safe_float(erow.get("WATER_GRADIENT"))
            go = _safe_float(erow.get("OIL_GRADIENT"))
            gg = _safe_float(erow.get("GAS_GRADIENT"))
            eq_dg = (
                (gw - go)
                if (gw is not None and go is not None and gw > go)
                else (gw - gg)
                if (gw is not None and gg is not None and gw > gg)
                else default_delta_g
            )
            if eq_fwl is not None:
                fwl_vals.append(eq_fwl)
            if idx_eq == 0:
                default_fwl_pos = eq_fwl
                default_delta_g = eq_dg
                fwl_src = str(erow.get("SOURCE") or "EQUIL")

            if pd.notna(erow.get("FWL_P10_TVDSS")) and pd.notna(
                erow.get("FWL_P90_TVDSS")
            ):
                p10_v = float(erow["FWL_P10_TVDSS"]) * sign
                p90_v = float(erow["FWL_P90_TVDSS"]) * sign
                if abs(p90_v - p10_v) > 0.5:
                    spreads.append(0.5 * abs(p90_v - p10_v))

            comp_k = str(erow.get("COMPARTMENT") or "").strip().upper()
            if comp_k and comp_k not in ("ALL", "ALL_ZONES"):
                zone_map[comp_k] = (eq_fwl, eq_dg)
            for z_tok in str(erow.get("ZONES") or "").split(","):
                zk = z_tok.strip().upper()
                if zk and zk not in ("ALL", "ALL_ZONES"):
                    zone_map[zk] = (eq_fwl, eq_dg)

        if fwl_vals and default_fwl_pos is None:
            default_fwl_pos = float(np.median(fwl_vals))
        if spreads:
            fwl_half_spread = float(np.median(spreads))

    comp_df = getattr(static_bundle, "shf_compartments_df", pd.DataFrame())
    if isinstance(comp_df, pd.DataFrame) and not comp_df.empty:
        for _, crow in comp_df.iterrows():
            c_fwl = (
                float(crow["FWL_TVDSS"]) * sign
                if pd.notna(crow.get("FWL_TVDSS"))
                else None
            )
            gw = _safe_float(crow.get("WATER_GRADIENT"))
            ghc = _safe_float(crow.get("HC_GRADIENT"))
            c_dg = (
                (gw - ghc)
                if (gw is not None and ghc is not None and gw > ghc)
                else default_delta_g
            )
            if c_fwl is not None and default_fwl_pos is None:
                default_fwl_pos = c_fwl
                fwl_src = str(crow.get("FWL_SOURCE") or "SHF_COMPARTMENTS")
            comp_k = str(crow.get("COMPARTMENT") or "").strip().upper()
            if comp_k and comp_k not in ("ALL", "ALL_ZONES") and comp_k not in zone_map:
                zone_map[comp_k] = (c_fwl, c_dg)
            for z_tok in str(crow.get("MEMBER_ZONES") or "").split(","):
                zk = z_tok.strip().upper()
                if zk and zk not in ("ALL", "ALL_ZONES") and zk not in zone_map:
                    zone_map[zk] = (c_fwl, c_dg)

    shf_inner = (
        ctx.shf_params.get("shfParams")
        if isinstance(ctx.shf_params.get("shfParams"), dict)
        else ctx.shf_params
    ) or {}
    fwl_by_zone_raw = (
        shf_inner.get("fwlByZone")
        if isinstance(shf_inner.get("fwlByZone"), dict)
        else {}
    )
    for zk_raw, zv_raw in fwl_by_zone_raw.items():
        zk = str(zk_raw).strip().upper()
        zv_m = _safe_float(zv_raw)
        if zk and zv_m is not None and zk not in zone_map:
            zv_target = float(ctx.units.convert_depth(zv_m, source_uom="m") or zv_m)
            zone_map[zk] = (zv_target, default_delta_g)
            if default_fwl_pos is None:
                default_fwl_pos = zv_target
                fwl_src = "SHF_ZONE_FWL"

    if default_fwl_pos is None:
        z_maxs: List[float] = []
        for w in ctx.wells:
            if "TVDSS" in w.df.columns and w.df["TVDSS"].notna().any():
                zm = float(np.nanmax(pd.to_numeric(w.df["TVDSS"], errors="coerce")))
                z_maxs.append(
                    float(ctx.units.convert_depth(zm, source_uom=w.depth_uom) or zm)
                )
        default_fwl_pos = float(np.median(z_maxs)) if z_maxs else 8000.0

    if fwl_half_spread is None or fwl_half_spread <= 0.0:
        fwl_half_spread = 15.0 if ctx.units.depth_unit == "ft" else 5.0

    return zone_map, default_fwl_pos, default_delta_g, fwl_half_spread, fwl_src


def _prepare_well_arrays(
    ctx: DeliverablesContext,
    zone_fwl_map: Dict[str, Tuple[Optional[float], float]],
    default_fwl_pos: float,
    default_delta_g: float,
) -> List[Dict[str, Any]]:
    """Pre-extract vectorized per-well numpy arrays once so OAT and LHS MC run in milliseconds."""
    prepared: List[Dict[str, Any]] = []
    for w in ctx.wells:
        if w.df.empty or not w.poro_col or not w.sw_col:
            continue
        df = w.df.sort_values("DEPTH").reset_index(drop=True)
        n = len(df)
        if n == 0:
            continue

        scale = ctx.units.depth_scale_from(w.depth_uom)
        depths = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
        tvd = (
            pd.to_numeric(df["TVD"], errors="coerce").to_numpy(dtype=float)
            if "TVD" in df.columns and df["TVD"].notna().sum() >= 2
            else depths
        )
        tvdss_raw = (
            pd.to_numeric(df["TVDSS"], errors="coerce").to_numpy(dtype=float) * scale
            if "TVDSS" in df.columns and df["TVDSS"].notna().any()
            else (tvd - w.datum_elevation) * scale
        )
        tvdss_pos = np.where(
            np.isfinite(tvdss_raw) & (tvdss_raw < 0) & (default_fwl_pos > 0),
            -tvdss_raw,
            tvdss_raw,
        )

        dz = np.abs(np.diff(tvd))
        step = float(np.median(dz[dz > 0])) if np.any(dz > 0) else 0.5
        h = np.empty_like(tvd)
        h[0] = dz[0] if len(dz) > 0 and dz[0] > 0 else step
        if len(dz) > 0:
            h[1:] = np.where(dz > 0, dz, step)
        h = h * scale

        phi_0 = pd.to_numeric(df[w.poro_col], errors="coerce").to_numpy(dtype=float)
        sw_0 = pd.to_numeric(df[w.sw_col], errors="coerce").to_numpy(dtype=float)
        vsh_0 = (
            pd.to_numeric(df[w.vsh_col], errors="coerce").to_numpy(dtype=float)
            if w.vsh_col and w.vsh_col in df.columns
            else np.zeros(n, dtype=float)
        )
        k_0 = (
            pd.to_numeric(df[w.perm_col], errors="coerce").to_numpy(dtype=float)
            if w.perm_col and w.perm_col in df.columns
            else np.ones(n, dtype=float)
        )
        rt_arr = (
            pd.to_numeric(df[w.rock_flag_col], errors="coerce")
            .round()
            .fillna(1)
            .astype(int)
            .to_numpy()
            if w.rock_flag_col and w.rock_flag_col in df.columns
            else np.ones(n, dtype=int)
        )
        sn_arr = (
            pd.to_numeric(df["SATNUM"], errors="coerce")
            .fillna(1)
            .astype(int)
            .to_numpy()
            if "SATNUM" in df.columns
            else np.ones(n, dtype=int)
        )

        fwl_arr = np.full(n, default_fwl_pos, dtype=float)
        dg_arr = np.full(n, default_delta_g, dtype=float)
        if "ZONES" in df.columns and zone_fwl_map:
            z_upper = (
                df["ZONES"].fillna("").astype(str).str.strip().str.upper().to_numpy()
            )
            for zk, (z_fwl, z_dg) in zone_fwl_map.items():
                m_z = z_upper == zk
                if np.any(m_z):
                    if z_fwl is not None and np.isfinite(z_fwl):
                        fwl_arr[m_z] = z_fwl
                    dg_arr[m_z] = z_dg

        vsh_cut, phi_cut, sw_cut, perm_cut = ctx.resolve_well_cutoffs(w)
        prepared.append(
            {
                "name": w.name,
                "h": h,
                "tvdss_pos": tvdss_pos,
                "fwl_base_arr": fwl_arr,
                "dg_arr": dg_arr,
                "phi_0": phi_0,
                "sw_0": sw_0,
                "vsh_0": vsh_0,
                "k_0": k_0,
                "rt": rt_arr,
                "satnum": sn_arr,
                "vsh_cut": vsh_cut,
                "phi_cut": phi_cut,
                "sw_cut": sw_cut,
                "perm_cut": perm_cut,
            }
        )
    return prepared


def _build_shf_lookup(
    ctx: DeliverablesContext,
    static_bundle: StaticDeliverablesBundle,
    dynamic_bundle: Optional[DynamicDeliverablesBundle],
) -> Tuple[
    Dict[int, Dict[str, float]],
    Optional[Dict[str, float]],
    str,
    float,
    Dict[int, pd.DataFrame],
]:
    """Extract per-RT & GLOBAL SHF parameters, equation form, IFT*cos(theta), and JFUNC fallback."""
    shf_lookup: Dict[int, Dict[str, float]] = {}
    global_fit: Optional[Dict[str, float]] = None
    eq_form = "leverett_j"
    ift_cos_ow = 26.0

    shf_inner = (
        ctx.shf_params.get("shfParams")
        if isinstance(ctx.shf_params.get("shfParams"), dict)
        else ctx.shf_params
    ) or {}
    pseudo_j_form = (
        str(shf_inner.get("pseudoJForm") or ctx.shf_params.get("pseudo_j_form") or "")
        .strip()
        .lower()
    )

    if not static_bundle.shf_table_df.empty:
        if "EQUATION_FORM" in static_bundle.shf_table_df.columns:
            eq_vals = static_bundle.shf_table_df["EQUATION_FORM"].dropna()
            if not eq_vals.empty:
                eq_form = str(eq_vals.iloc[0]).strip().lower()
        if "IFT_COS_THETA" in static_bundle.shf_table_df.columns:
            v_ift = static_bundle.shf_table_df["IFT_COS_THETA"].dropna()
            if not v_ift.empty:
                ift_cos_ow = max(float(v_ift.iloc[0]), 1.0)
        for _, srow in static_bundle.shf_table_df.iterrows():
            if pd.notna(srow.get("A")) and pd.notna(srow.get("B")):
                entry = {
                    "a": max(float(srow["A"]), 1e-8),
                    "b": float(srow["B"]),
                    "c": float(srow["C"]) if pd.notna(srow.get("C")) else 0.0,
                    "sw_min": float(srow["SW_MIN"])
                    if pd.notna(srow.get("SW_MIN"))
                    else 0.05,
                    "rmse": float(srow["RMSE"]) if pd.notna(srow.get("RMSE")) else 0.05,
                }
                rt_raw = srow.get("ROCK_TYPE")
                try:
                    rt_k = int(float(rt_raw))
                    if rt_k not in shf_lookup:
                        shf_lookup[rt_k] = entry
                except (TypeError, ValueError):
                    if global_fit is None:
                        global_fit = entry

    if pseudo_j_form == "height" and "leverett" in eq_form:
        eq_form = "pseudo_height"

    jfunc_by_sn = dynamic_bundle.jfunc_by_satnum if dynamic_bundle is not None else {}
    return shf_lookup, global_fit, eq_form, ift_cos_ow, jfunc_by_sn


def _eval_log_cpi_metrics(
    wells_data: List[Dict[str, Any]],
    *,
    is_effective_basis: bool,
    is_shaly_sand: bool,
    rw_base: float,
    m_base: float,
    n_base: float,
    rho_ma_base: float,
    rho_fl_base: float,
    rho_sh_base: float,
    rw: float,
    m: float,
    n_exp: float,
    rho_ma: float,
    rho_fl: Optional[float] = None,
    rho_sh: Optional[float] = None,
    d_vsh: float = 0.0,
    d_vsh_cut: float = 0.0,
    d_phi_cut: float = 0.0,
    d_sw_cut: float = 0.0,
    k_mult: float = 1.0,
) -> Tuple[float, float, float]:
    """Evaluate Log-Based CPI ``(total_hcpv, total_net_res_h, total_kh)`` for one parameter set."""
    total_hcpv = 0.0
    total_net_res = 0.0
    total_kh = 0.0
    phi_sh_eff = 0.12

    rho_fl_eff = float(rho_fl_base if rho_fl is None else rho_fl)
    rho_sh_eff = float(rho_sh_base if rho_sh is None else rho_sh)

    d_rho_ma = float(rho_ma) - float(rho_ma_base)
    d_rho_fl = rho_fl_eff - float(rho_fl_base)
    d_rho_sh = rho_sh_eff - float(rho_sh_base)
    denom_rho = max(float(rho_ma_base) - float(rho_fl_base), 0.5)
    rw_ratio_raw = max(float(rw), 1e-4) / max(float(rw_base), 1e-4)

    for wd in wells_data:
        h = wd["h"]
        phi_0 = wd["phi_0"]
        sw_0 = wd["sw_0"]
        vsh_0 = wd["vsh_0"]
        k_0 = wd["k_0"]

        vsh_p = np.clip(vsh_0 + float(d_vsh), 0.0, 1.0)
        # Density-porosity sensitivity to rho_ma, rho_fl (flushed-zone fluid), and rho_sh (clay density)
        # phi_D = (rho_m_eff - rhob)/(rho_m_eff - rho_fl) where rho_m_eff = (1-Vsh)*rho_ma + Vsh*rho_sh
        d_phi_ma = (
            (1.0 - phi_0) * (1.0 - np.clip(vsh_0, 0.0, 1.0)) * (d_rho_ma / denom_rho)
        )
        d_phi_sh = (1.0 - phi_0) * np.clip(vsh_0, 0.0, 1.0) * (d_rho_sh / denom_rho)
        d_phi_fl = phi_0 * (d_rho_fl / denom_rho)
        phi_p = phi_0 + d_phi_ma + d_phi_sh + d_phi_fl
        if is_effective_basis and abs(d_vsh) > 1e-9:
            phi_p = phi_p - float(d_vsh) * phi_sh_eff
        phi_p = np.clip(phi_p, 0.0, 0.50)

        phi_safe_0 = np.maximum(phi_0, 0.01)
        phi_safe_p = np.maximum(phi_p, 0.01)
        sw_safe_0 = np.clip(sw_0, 0.02, 1.0)

        # Shaly-sand clay-conductivity attenuation on Rw sensitivity
        if is_shaly_sand:
            clay_damp = 1.0 / (1.0 + 1.8 * np.clip(vsh_p, 0.0, 0.8))
            rw_eff_ratio = np.power(rw_ratio_raw, clay_damp)
            shale_sw_shift = np.clip(1.0 - 0.12 * float(d_vsh), 0.85, 1.15)
        else:
            rw_eff_ratio = rw_ratio_raw
            shale_sw_shift = 1.0

        f_ratio = (
            rw_eff_ratio
            * shale_sw_shift
            * np.power(phi_safe_0, float(m_base))
            / np.power(phi_safe_p, float(m))
        )
        sw_p = np.power(
            np.maximum(np.power(sw_safe_0, float(n_base)) * f_ratio, 1e-9),
            1.0 / max(float(n_exp), 0.5),
        )
        # Under TOTAL basis (PHIT/SWT), clay volume bias also adds clay-bound water delta_Swb = d_vsh * phi_sh / phi
        if (not is_effective_basis) and abs(d_vsh) > 1e-9:
            d_swb = float(d_vsh) * phi_sh_eff / phi_safe_p
            sw_p = sw_p + d_swb * (1.0 - sw_p)
        sw_p = np.clip(sw_p, 0.02, 1.0)

        vsh_cut = float(np.clip(wd["vsh_cut"] + float(d_vsh_cut), *VSH_CUT_BOUNDS))
        phi_cut = float(np.clip(wd["phi_cut"] + float(d_phi_cut), *PHI_CUT_BOUNDS))
        sw_cut = float(np.clip(wd["sw_cut"] + float(d_sw_cut), *SW_CUT_BOUNDS))

        res_mask = (
            np.isfinite(phi_p)
            & np.isfinite(vsh_p)
            & (vsh_p < vsh_cut)
            & (phi_p > phi_cut)
        )
        if np.any(res_mask):
            total_net_res += float(np.sum(h[res_mask]))

        pay_mask = res_mask & np.isfinite(sw_p) & (sw_p < sw_cut)
        if np.any(pay_mask):
            total_hcpv += float(
                np.sum(phi_p[pay_mask] * (1.0 - sw_p[pay_mask]) * h[pay_mask])
            )
            k_pay = np.where(
                np.isfinite(k_0[pay_mask]) & (k_0[pay_mask] > 0),
                k_0[pay_mask] * float(k_mult),
                0.0,
            )
            total_kh += float(np.sum(k_pay * h[pay_mask]))

    return total_hcpv, total_net_res, total_kh


def _compute_shf_sw_array(
    hafwl: np.ndarray,
    dg_arr: np.ndarray,
    phi_p: np.ndarray,
    k_p: np.ndarray,
    vsh_0: np.ndarray,
    rt_arr: np.ndarray,
    sn_arr: np.ndarray,
    *,
    is_effective_basis: bool,
    jfunc_const: float,
    eq_form: str,
    shf_lookup: Dict[int, Dict[str, float]],
    global_fit: Optional[Dict[str, float]],
    ift_eff: float,
    jfunc_by_sn: Dict[int, pd.DataFrame],
    swirr_shift: float = 0.0,
    shf_fit_scale: float = 1.0,
    d_vsh: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized ``(sw_shf, above_mask, swn_above)`` honoring all SHF equation forms & Vsh coupling."""
    n = len(hafwl)
    above = (
        np.isfinite(hafwl)
        & (hafwl > 0.0)
        & np.isfinite(phi_p)
        & (phi_p > 1e-4)
        & np.isfinite(k_p)
        & (k_p > 1e-6)
    )
    sw_shf = np.ones(n, dtype=float)
    swn_full = np.ones(n, dtype=float)
    if not np.any(above):
        return sw_shf, above, swn_full

    phi_sh_eff = 0.12
    # Clay pore-throat occlusion: higher Vsh degrades effective permeability entering Leverett J
    k_vsh_factor = 10.0 ** (-1.5 * float(d_vsh)) if abs(d_vsh) > 1e-9 else 1.0
    k_eff_above = np.maximum(k_p[above] * k_vsh_factor, 1e-6)
    phi_above = np.maximum(phi_p[above], 1e-4)
    h_above = hafwl[above]
    pc_above = np.maximum(dg_arr[above] * h_above, 0.0)

    if "pseudo" in eq_form and "height" in eq_form:
        j_vals = (
            h_above * np.sqrt(k_eff_above / phi_above) * (26.0 / max(ift_eff, 1e-4))
        )
    else:
        j_vals = (
            jfunc_const
            * (pc_above / max(ift_eff, 1e-4))
            * np.sqrt(k_eff_above / phi_above)
        )

    sw_above = np.ones(int(np.sum(above)), dtype=float)
    swn_above = np.ones(int(np.sum(above)), dtype=float)
    rt_above = rt_arr[above]
    sn_above = sn_arr[above]
    matched_mask = np.zeros(len(sw_above), dtype=bool)

    def _eval_fit(
        fit: Dict[str, float],
        j_sub: np.ndarray,
        h_sub: np.ndarray,
        pc_sub: np.ndarray,
        phi_sub: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        # shf_fit_scale > 1.0 => higher entry pressure / steeper water retention (pessimistic)
        # shf_fit_scale < 1.0 => lower entry pressure / better drainage (optimistic)
        a_v = max(fit["a"] * float(shf_fit_scale), 1e-8)
        b_v = float(fit["b"])
        c_v = float(fit.get("c", 0.0))
        sw_min = float(np.clip(fit["sw_min"] + float(swirr_shift), 0.02, 0.65))

        if "skelt" in eq_form:
            d_v = max(abs(fit.get("d", 1.5)), 0.2)
            b_eff = max(abs(b_v) * float(shf_fit_scale), 1e-4)
            swn_loc = np.clip(
                1.0
                - a_v
                / max(float(shf_fit_scale), 1e-4)
                * np.exp(-np.power(b_eff / np.maximum(h_sub + c_v, 1e-3), d_v)),
                0.0,
                1.0,
            )
            sw_loc = np.clip(sw_min + (1.0 - sw_min) * swn_loc, sw_min, 1.0)
            return sw_loc, swn_loc

        if "cuddy" in eq_form:
            b_abs = max(abs(b_v), 0.05)
            sw_raw = np.clip(
                a_v
                / (
                    np.power(np.maximum(pc_sub, 1e-4), b_abs)
                    * np.maximum(phi_sub, 1e-3)
                ),
                sw_min,
                1.0,
            )
            swn_loc = np.clip((sw_raw - sw_min) / max(1.0 - sw_min, 1e-4), 0.0, 1.0)
            return sw_raw, swn_loc

        # Standard Leverett-J / Pseudo-Height
        j_safe = np.maximum(j_sub, 1e-8)
        if abs(b_v) < 1e-8:
            swn_loc = np.ones_like(j_safe)
        elif b_v > 0.0:
            # quick_pp convention: J = a * Swn^(-b) => Swn = (a / J)^(1 / b)
            swn_loc = np.clip(np.power(a_v / j_safe, 1.0 / b_v), 0.0, 1.0)
        else:
            # Inverse convention: Swn = a * J^b (b < 0)
            swn_loc = np.clip(a_v * np.power(j_safe, b_v), 0.0, 1.0)
        sw_loc = np.clip(sw_min + (1.0 - sw_min) * swn_loc, sw_min, 1.0)
        return sw_loc, swn_loc

    for rt_id, params in shf_lookup.items():
        m_rt = rt_above == rt_id
        if not np.any(m_rt):
            continue
        matched_mask |= m_rt
        sw_r, swn_r = _eval_fit(
            params, j_vals[m_rt], h_above[m_rt], pc_above[m_rt], phi_above[m_rt]
        )
        sw_above[m_rt] = sw_r
        swn_above[m_rt] = swn_r

    unmatched = ~matched_mask
    if np.any(unmatched):
        if global_fit is not None:
            sw_g, swn_g = _eval_fit(
                global_fit,
                j_vals[unmatched],
                h_above[unmatched],
                pc_above[unmatched],
                phi_above[unmatched],
            )
            sw_above[unmatched] = sw_g
            swn_above[unmatched] = swn_g
        elif jfunc_by_sn:
            # Scale J inversely by shf_fit_scale so regression scale moves JFUNC lookup too
            sw_fb = _lookup_sw_from_jfunc_table(
                j_vals[unmatched] / max(float(shf_fit_scale), 1e-4),
                sn_above[unmatched],
                jfunc_by_sn,
            )
            if abs(swirr_shift) > 1e-9:
                sw_fb = np.clip(sw_fb + float(swirr_shift) * (1.0 - sw_fb), 0.02, 1.0)
            sw_above[unmatched] = sw_fb
            swn_above[unmatched] = np.clip((sw_fb - 0.15) / 0.85, 0.0, 1.0)
        else:
            sw_min_fb = float(np.clip(0.15 + float(swirr_shift), 0.02, 0.65))
            swn_fb = np.clip(
                (0.30 * float(shf_fit_scale))
                * np.power(np.maximum(j_vals[unmatched], 1e-8), -0.5),
                0.0,
                1.0,
            )
            sw_above[unmatched] = np.clip(
                sw_min_fb + (1.0 - sw_min_fb) * swn_fb, sw_min_fb, 1.0
            )
            swn_above[unmatched] = swn_fb

    # Under TOTAL basis (PHIT/SWT), Vsh bias adds clay-bound water delta_Swb = d_vsh * phi_sh / phi_t
    if (not is_effective_basis) and abs(d_vsh) > 1e-9:
        d_swb = float(d_vsh) * phi_sh_eff / phi_above
        sw_above = np.clip(sw_above + d_swb * (1.0 - sw_above), 0.02, 1.0)

    sw_shf[above] = sw_above
    swn_full[above] = swn_above
    return sw_shf, above, swn_full


def _eval_shf_model_metrics(
    wells_data: List[Dict[str, Any]],
    *,
    is_effective_basis: bool,
    jfunc_const: float,
    eq_form: str,
    shf_lookup: Dict[int, Dict[str, float]],
    global_fit: Optional[Dict[str, float]],
    ift_cos_base: float,
    jfunc_by_sn: Dict[int, pd.DataFrame],
    rho_ma_base: float,
    swirr_shift: float = 0.0,
    d_fwl: float = 0.0,
    ift_scale: float = 1.0,
    shf_fit_scale: float = 1.0,
    k_mult: float = 1.0,
    rho_ma: Optional[float] = None,
    d_phi_cal: float = 0.0,
    d_vsh: float = 0.0,
    d_vsh_cut: float = 0.0,
    d_phi_cut: float = 0.0,
    d_sw_cut: float = 0.0,
) -> Tuple[float, float, float]:
    """Evaluate SHF-Initialized Model ``(total_hcpv, total_net_res_h, total_kh)`` across all compartments."""
    total_hcpv = 0.0
    total_net_res = 0.0
    total_kh = 0.0
    rho_fl = 1.0
    phi_sh_eff = 0.12

    rho_ma_eff = float(rho_ma_base if rho_ma is None else rho_ma)
    d_rho_ma = rho_ma_eff - float(rho_ma_base)
    denom_rho = max(float(rho_ma_base) - rho_fl, 0.5)
    ift_eff = max(float(ift_cos_base) * float(ift_scale), 1e-4)

    for wd in wells_data:
        h = wd["h"]
        phi_0 = wd["phi_0"]
        vsh_0 = wd["vsh_0"]
        k_0 = wd["k_0"]
        rt_arr = wd["rt"]
        sn_arr = wd["satnum"]
        tvdss_pos = wd["tvdss_pos"]
        fwl_pert = wd["fwl_base_arr"] + float(d_fwl)
        dg_arr = wd["dg_arr"]

        vsh_p = np.clip(vsh_0 + float(d_vsh), 0.0, 1.0)
        phi_p = phi_0 + (1.0 - phi_0) * (d_rho_ma / denom_rho) + float(d_phi_cal)
        if is_effective_basis and abs(d_vsh) > 1e-9:
            phi_p = phi_p - float(d_vsh) * phi_sh_eff
        phi_p = np.clip(phi_p, 0.0, 0.50)

        k_p = np.where(
            np.isfinite(k_0) & (k_0 > 0), k_0 * max(float(k_mult), 1e-4), np.nan
        )
        hafwl = fwl_pert - tvdss_pos

        sw_shf, above, _ = _compute_shf_sw_array(
            hafwl=hafwl,
            dg_arr=dg_arr,
            phi_p=phi_p,
            k_p=k_p,
            vsh_0=vsh_0,
            rt_arr=rt_arr,
            sn_arr=sn_arr,
            is_effective_basis=is_effective_basis,
            jfunc_const=jfunc_const,
            eq_form=eq_form,
            shf_lookup=shf_lookup,
            global_fit=global_fit,
            ift_eff=ift_eff,
            jfunc_by_sn=jfunc_by_sn,
            swirr_shift=swirr_shift,
            shf_fit_scale=shf_fit_scale,
            d_vsh=d_vsh,
        )

        vsh_cut = float(np.clip(wd["vsh_cut"] + float(d_vsh_cut), *VSH_CUT_BOUNDS))
        phi_cut = float(np.clip(wd["phi_cut"] + float(d_phi_cut), *PHI_CUT_BOUNDS))
        sw_cut = float(np.clip(wd["sw_cut"] + float(d_sw_cut), *SW_CUT_BOUNDS))

        res_mask = (
            np.isfinite(phi_p)
            & np.isfinite(vsh_p)
            & (vsh_p < vsh_cut)
            & (phi_p > phi_cut)
        )
        if np.any(res_mask):
            total_net_res += float(np.sum(h[res_mask]))

        pay_mask = res_mask & above & np.isfinite(sw_shf) & (sw_shf < sw_cut)
        if np.any(pay_mask):
            total_hcpv += float(
                np.sum(phi_p[pay_mask] * (1.0 - sw_shf[pay_mask]) * h[pay_mask])
            )
            total_kh += float(np.sum(k_p[pay_mask] * h[pay_mask]))

    return total_hcpv, total_net_res, total_kh


def _compute_shf_transition_diagnostics(
    ctx: DeliverablesContext,
    wells_data: List[Dict[str, Any]],
    *,
    is_effective_basis: bool,
    jfunc_const: float,
    eq_form: str,
    shf_lookup: Dict[int, Dict[str, float]],
    global_fit: Optional[Dict[str, float]],
    ift_cos_base: float,
    jfunc_by_sn: Dict[int, pd.DataFrame],
    fwl_half_spread: float,
) -> Tuple[pd.DataFrame, bool, Dict[str, float]]:
    """Diagnose whether evaluated wells sit on the flat Swirr plateau vs. capillary transition zone.

    Also computes a synthetic vertical flank-column sensitivity (spanning HAFWL from 0 to
    max(3 * H_TZ, median_HAFWL)) so crestal-well datasets still report true 3D flank-structure
    sensitivity for ``FWL_TVDSS``, ``k-phi``, and ``IFT·cos(θ)``.
    """
    rows: List[Dict[str, Any]] = []
    all_plateau_flags: List[bool] = []
    all_phi: List[float] = []
    all_k: List[float] = []
    all_rt: List[int] = []
    all_sn: List[int] = []
    all_dg: List[float] = []
    all_hafwl: List[float] = []

    for wd in wells_data:
        hafwl = wd["fwl_base_arr"] - wd["tvdss_pos"]
        sw_shf, above, swn = _compute_shf_sw_array(
            hafwl=hafwl,
            dg_arr=wd["dg_arr"],
            phi_p=wd["phi_0"],
            k_p=wd["k_0"],
            vsh_0=wd["vsh_0"],
            rt_arr=wd["rt"],
            sn_arr=wd["satnum"],
            is_effective_basis=is_effective_basis,
            jfunc_const=jfunc_const,
            eq_form=eq_form,
            shf_lookup=shf_lookup,
            global_fit=global_fit,
            ift_eff=ift_cos_base,
            jfunc_by_sn=jfunc_by_sn,
        )
        res_m = (
            above
            & np.isfinite(wd["phi_0"])
            & np.isfinite(wd["vsh_0"])
            & (wd["vsh_0"] < wd["vsh_cut"])
            & (wd["phi_0"] > wd["phi_cut"])
            & (sw_shf < wd["sw_cut"])
        )
        n_pay = int(np.sum(res_m))
        if n_pay == 0:
            rows.append(
                {
                    "WELL_NAME": wd["name"],
                    "PAY_SAMPLES_ABOVE_FWL": 0,
                    "MIN_HAFWL": None,
                    "MEDIAN_HAFWL": None,
                    "MAX_HAFWL": None,
                    "EST_TRANSITION_ZONE_HEIGHT": None,
                    "PCT_PAY_ON_SWIRR_PLATEAU": None,
                    "PCT_PAY_IN_TRANSITION_ZONE": None,
                    "DEPTH_UOM": ctx.units.depth_unit,
                    "REGIME_DIAGNOSIS": "NO_PAY_ABOVE_FWL",
                }
            )
            continue

        h_pay = hafwl[res_m]
        swn_pay = swn[res_m]
        # Plateau defined as Swn <= 0.05 (within ~5% normalized saturation of Swirr asymptote)
        on_plateau = swn_pay <= 0.05
        pct_plateau = round(100.0 * float(np.mean(on_plateau)), 1)
        pct_tz = round(100.0 - pct_plateau, 1)
        all_plateau_flags.extend(on_plateau.tolist())
        all_phi.extend(wd["phi_0"][res_m].tolist())
        all_k.extend(wd["k_0"][res_m].tolist())
        all_rt.extend(wd["rt"][res_m].tolist())
        all_sn.extend(wd["satnum"][res_m].tolist())
        all_dg.extend(wd["dg_arr"][res_m].tolist())
        all_hafwl.extend(h_pay.tolist())

        # Estimate transition zone height H_TZ where Swn == 0.05 for median rock properties
        med_phi = float(np.nanmedian(wd["phi_0"][res_m]))
        med_k = float(np.nanmedian(wd["k_0"][res_m]))
        med_dg = float(np.nanmedian(wd["dg_arr"][res_m]))
        med_rt = int(np.median(wd["rt"][res_m]))
        fit_ref = shf_lookup.get(med_rt) or global_fit
        h_tz: Optional[float] = None
        if fit_ref is not None and med_dg > 1e-6 and med_k > 1e-6 and med_phi > 1e-4:
            a_v, b_v = fit_ref["a"], fit_ref["b"]
            if abs(b_v) > 1e-6:
                j_at_tz = (
                    a_v * (0.05 ** (-b_v))
                    if b_v > 0.0
                    else (0.05 / max(a_v, 1e-8)) ** (1.0 / b_v)
                )
                pc_tz = (
                    j_at_tz * (ift_cos_base / jfunc_const) * math.sqrt(med_phi / med_k)
                )
                h_tz = round(float(pc_tz / med_dg), 2)

        diag = (
            "CRESTAL_SWIRR_PLATEAU (Insensitive to FWL/k/IFT on 1D well track; use Flank Benchmark for 3D screening)"
            if pct_plateau >= 90.0
            else "PARTIAL_TRANSITION_ZONE"
            if pct_plateau >= 40.0
            else "ACTIVE_TRANSITION_ZONE (Strong capillary sensitivity)"
        )
        rows.append(
            {
                "WELL_NAME": wd["name"],
                "PAY_SAMPLES_ABOVE_FWL": n_pay,
                "MIN_HAFWL": round(float(np.nanmin(h_pay)), 2),
                "MEDIAN_HAFWL": round(float(np.nanmedian(h_pay)), 2),
                "MAX_HAFWL": round(float(np.nanmax(h_pay)), 2),
                "EST_TRANSITION_ZONE_HEIGHT": h_tz,
                "PCT_PAY_ON_SWIRR_PLATEAU": pct_plateau,
                "PCT_PAY_IN_TRANSITION_ZONE": pct_tz,
                "DEPTH_UOM": ctx.units.depth_unit,
                "REGIME_DIAGNOSIS": diag,
            }
        )

    is_crestal_plateau = bool(all_plateau_flags) and (
        float(np.mean(all_plateau_flags)) >= 0.90
    )

    # Compute Synthetic Flank-Column Sensitivity benchmark (HAFWL from 0 -> column_h)
    flank_swings: Dict[str, float] = {}
    if all_phi and all_k:
        med_phi = float(np.nanmedian(all_phi))
        med_k = float(np.nanmedian(all_k))
        med_dg = float(np.nanmedian(all_dg))
        med_rt = int(np.median(all_rt))
        med_sn = int(np.median(all_sn))
        h_tz_vals = [
            float(r["EST_TRANSITION_ZONE_HEIGHT"])
            for r in rows
            if r.get("EST_TRANSITION_ZONE_HEIGHT") is not None
        ]
        # Build a realistic flank column height spanning ~3x transition zone (clamped to sensible column)
        flank_col_h = max(
            3.0 * float(np.median(h_tz_vals))
            if h_tz_vals
            else (120.0 if ctx.units.depth_unit == "ft" else 35.0),
            3.0 * fwl_half_spread,
        )
        flank_col_h = min(flank_col_h, 300.0 if ctx.units.depth_unit == "ft" else 100.0)
        n_syn = 200
        syn_tvdss = np.linspace(0.0, flank_col_h, n_syn)
        syn_wd = [
            {
                "name": "SYNTHETIC_FLANK_COLUMN",
                "h": np.full(n_syn, flank_col_h / n_syn),
                "tvdss_pos": syn_tvdss,
                "fwl_base_arr": np.full(n_syn, flank_col_h),
                "dg_arr": np.full(n_syn, med_dg),
                "phi_0": np.full(n_syn, med_phi),
                "sw_0": np.full(n_syn, 0.25),
                "vsh_0": np.full(n_syn, 0.10),
                "k_0": np.full(n_syn, med_k),
                "rt": np.full(n_syn, med_rt, dtype=int),
                "satnum": np.full(n_syn, med_sn, dtype=int),
                "vsh_cut": 0.40,
                "phi_cut": 0.05,
                "sw_cut": 0.85,
                "perm_cut": None,
            }
        ]
        base_fl, _, _ = _eval_shf_model_metrics(
            syn_wd,
            is_effective_basis=is_effective_basis,
            jfunc_const=jfunc_const,
            eq_form=eq_form,
            shf_lookup=shf_lookup,
            global_fit=global_fit,
            ift_cos_base=ift_cos_base,
            jfunc_by_sn=jfunc_by_sn,
            rho_ma_base=2.65,
        )
        if base_fl > 1e-6:
            for key_lbl, kw_lo, kw_hi in (
                ("FWL_TVDSS", {"d_fwl": -fwl_half_spread}, {"d_fwl": +fwl_half_spread}),
                ("k-phi", {"k_mult": 0.50}, {"k_mult": 2.00}),
                ("IFT_cos_theta", {"ift_scale": 1.20}, {"ift_scale": 0.80}),
            ):
                lo_f, _, _ = _eval_shf_model_metrics(
                    syn_wd,
                    is_effective_basis=is_effective_basis,
                    jfunc_const=jfunc_const,
                    eq_form=eq_form,
                    shf_lookup=shf_lookup,
                    global_fit=global_fit,
                    ift_cos_base=ift_cos_base,
                    jfunc_by_sn=jfunc_by_sn,
                    rho_ma_base=2.65,
                    **kw_lo,
                )
                hi_f, _, _ = _eval_shf_model_metrics(
                    syn_wd,
                    is_effective_basis=is_effective_basis,
                    jfunc_const=jfunc_const,
                    eq_form=eq_form,
                    shf_lookup=shf_lookup,
                    global_fit=global_fit,
                    ift_cos_base=ift_cos_base,
                    jfunc_by_sn=jfunc_by_sn,
                    rho_ma_base=2.65,
                    **kw_hi,
                )
                flank_swings[key_lbl] = round(100.0 * abs(hi_f - lo_f) / base_fl, 1)

    return pd.DataFrame(rows), is_crestal_plateau, flank_swings


def _sample_correlated_lhs(
    n_samples: int,
    corr_matrix: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Generate correlated unit-interval LHS samples via a Gaussian copula (Cholesky)."""
    d = corr_matrix.shape[0]
    sampler = qmc.LatinHypercube(d=d, seed=seed)
    u_indep = np.clip(sampler.random(n=n_samples), 1e-6, 1.0 - 1e-6)
    z_indep = norm.ppf(u_indep)
    chol = np.linalg.cholesky(corr_matrix)
    z_corr = z_indep @ chol.T
    return np.clip(norm.cdf(z_corr), 1e-6, 1.0 - 1e-6)


def _sample_truncnorm(u: np.ndarray, lo: float, base: float, hi: float) -> np.ndarray:
    """Map unit-interval samples ``u`` to a truncated normal centered at ``base`` spanning ``[lo, hi]``."""
    if hi <= lo:
        return np.full_like(u, base, dtype=float)
    sigma = max((hi - lo) / (2.0 * 1.28155), 1e-9)
    bound_lo = min(lo, base - 2.0 * sigma)
    bound_hi = max(hi, base + 2.0 * sigma)
    a_t = (bound_lo - base) / sigma
    b_t = (bound_hi - base) / sigma
    return truncnorm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6), a_t, b_t, loc=base, scale=sigma)


def _build_3d_static_handoff_scenarios(
    ctx: DeliverablesContext,
    static_bundle: StaticDeliverablesBundle,
    dynamic_bundle: Optional[DynamicDeliverablesBundle],
    *,
    fwl_low_disp: float,
    fwl_base_disp: float,
    fwl_high_disp: float,
    ift_cos_base: float,
    swirr_base: float,
) -> pd.DataFrame:
    """Build per-Rock-Type bundled Low / Base / High 3D Static Model handoff realizations.

    Translates internal CPI knobs into direct Petrel / RMS 3D grid inputs while bundling
    physically correlated parameters (porosity shift, NTG/Vsh shift, SHF curve, k-phi
    multiplier, kv/kh, and compartment FWL range).
    """
    rt_df = (
        dynamic_bundle.rt_satnum_df
        if dynamic_bundle is not None and not dynamic_bundle.rt_satnum_df.empty
        else pd.DataFrame()
    )
    shf_df = static_bundle.shf_table_df
    k_phi_df = (
        dynamic_bundle.k_phi_df
        if dynamic_bundle is not None and not dynamic_bundle.k_phi_df.empty
        else pd.DataFrame()
    )

    shf_by_rt: Dict[int, pd.Series] = {}
    if not shf_df.empty and "ROCK_TYPE" in shf_df.columns:
        for _, r in shf_df.iterrows():
            try:
                shf_by_rt[int(float(r["ROCK_TYPE"]))] = r
            except (TypeError, ValueError):
                pass

    kphi_by_rt: Dict[int, pd.Series] = {}
    if not k_phi_df.empty and "STATIC_RT" in k_phi_df.columns:
        for _, r in k_phi_df.iterrows():
            try:
                kphi_by_rt[int(float(r["STATIC_RT"]))] = r
            except (TypeError, ValueError):
                pass

    poro_col_rt = f"MEAN_{ctx.primary_poro_name}"
    rts = (
        [int(v) for v in rt_df["STATIC_RT"].tolist()]
        if not rt_df.empty and "STATIC_RT" in rt_df.columns
        else sorted(shf_by_rt.keys()) or [1]
    )

    rows: List[Dict[str, Any]] = []
    for rt in rts:
        rt_row = (
            rt_df[rt_df["STATIC_RT"] == rt].iloc[0]
            if not rt_df.empty and (rt_df["STATIC_RT"] == rt).any()
            else None
        )
        shf_row = shf_by_rt.get(rt)
        k_row = kphi_by_rt.get(rt)

        sn = (
            int(rt_row["SATNUM"])
            if rt_row is not None and pd.notna(rt_row.get("SATNUM"))
            else rt
        )
        phi_base = (
            _safe_float(rt_row.get(poro_col_rt), 0.18) if rt_row is not None else 0.18
        )
        k_geom_base = (
            _safe_float(rt_row.get("GEOM_K_MD"), 50.0) if rt_row is not None else 50.0
        )
        kv_kh_base = (
            _safe_float(rt_row.get("KV_KH_RATIO"), 0.10) if rt_row is not None else 0.10
        )
        swirr_rt = _safe_float(shf_row.get("SW_MIN")) if shf_row is not None else None
        if swirr_rt is None and rt_row is not None:
            swirr_rt = _safe_float(rt_row.get("SWIRR_REP"), swirr_base)
        swirr_rt = float(swirr_rt if swirr_rt is not None else swirr_base)

        a_base = _safe_float(shf_row.get("A")) if shf_row is not None else None
        b_base = _safe_float(shf_row.get("B")) if shf_row is not None else None
        k_formula = str(k_row.get("FORMULA") or "") if k_row is not None else ""

        # Bundled correlated 3D scenarios:
        # Low Case: lower phi (-0.015), higher Vsh (+0.04), higher Swirr (+0.03), higher Pc/entry a (+15%), lower k (0.60x), shallower FWL
        # High Case: higher phi (+0.015), lower Vsh (-0.04), lower Swirr (-0.03), lower Pc/entry a (-15%), higher k (1.65x), deeper FWL
        bundles = [
            (
                "LOW (Correlated 3D Case)",
                -0.015,
                +0.04,
                +0.03,
                1.15,
                0.60,
                fwl_low_disp,
            ),
            ("BASE (Reference 3D Case)", 0.000, 0.00, 0.00, 1.00, 1.00, fwl_base_disp),
            (
                "HIGH (Correlated 3D Case)",
                +0.015,
                -0.04,
                -0.03,
                0.85,
                1.65,
                fwl_high_disp,
            ),
        ]
        for sc_lbl, d_phi, d_vsh, d_swirr, a_scale, k_mult, fwl_d in bundles:
            phi_sc = float(np.clip((phi_base or 0.18) + d_phi, 0.02, 0.45))
            swirr_sc = float(np.clip(swirr_rt + d_swirr, 0.03, 0.65))
            rows.append(
                {
                    "ROCK_TYPE": rt,
                    "SATNUM": sn,
                    "SCENARIO": sc_lbl,
                    "PORO_SHIFT_VV": round(d_phi, 4),
                    f"TARGET_MEAN_{ctx.primary_poro_name}": round(phi_sc, 4),
                    "VSH_SHIFT_VV": round(d_vsh, 4),
                    "SHF_A": round(a_base * a_scale, 5) if a_base is not None else None,
                    "SHF_B": round(b_base, 5) if b_base is not None else None,
                    "SHF_SW_MIN": round(swirr_sc, 4),
                    "IFT_COS_THETA": round(ift_cos_base * a_scale, 3),
                    "K_MULTIPLIER": k_mult,
                    "TARGET_GEOM_K_MD": round(float((k_geom_base or 50.0) * k_mult), 3),
                    "KV_KH_RATIO": round(float(kv_kh_base or 0.10), 4),
                    "K_PHI_FORMULA": k_formula,
                    "REF_FWL_TVDSS": fwl_d,
                    "DEPTH_UOM": ctx.units.depth_unit,
                    "PORO_SAT_BASIS": ctx.poro_sat_basis,
                }
            )
    return pd.DataFrame(rows)


def _render_tornado_png(
    log_df: pd.DataFrame,
    shf_df: pd.DataFrame,
    project_name: str,
    depth_unit: str,
    is_crestal_plateau: bool = False,
    flank_swings: Optional[Dict[str, float]] = None,
) -> Optional[bytes]:
    """Render a synchronized 2-panel Deterministic Low/Base/High OAT Tornado PNG."""
    if log_df.empty and shf_df.empty:
        return None
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except Exception as exc:
        logger.debug(f"Matplotlib unavailable for Tornado PNG: {exc}")
        return None

    try:
        panels: List[Tuple[str, pd.DataFrame]] = []
        if not log_df.empty:
            panels.append(("Log-Based CPI (Resistivity / Density)", log_df))
        if not shf_df.empty:
            panels.append(("SHF-Initialized Static Model (Capillary Height)", shf_df))

        n_panels = len(panels)
        max_rows = max(len(df_p) for _, df_p in panels)
        fig_w = 15.6 if n_panels == 2 else 10.5
        fig_h = max(5.6, 0.50 * max_rows + 2.5)

        # Synchronize x-axis scale across BOTH panels for fair visual comparison (P2 Fix 3.2)
        all_vals: List[float] = []
        for _, df_p in panels:
            all_vals.extend(
                pd.to_numeric(df_p["DELTA_HCPV_LOW_PCT"], errors="coerce")
                .fillna(0.0)
                .abs()
                .tolist()
            )
            all_vals.extend(
                pd.to_numeric(df_p["DELTA_HCPV_HIGH_PCT"], errors="coerce")
                .fillna(0.0)
                .abs()
                .tolist()
            )
        global_max_abs = max(max(all_vals) if all_vals else 5.0, 5.0)
        x_lim = math.ceil(global_max_abs * 1.28)

        fig = Figure(figsize=(fig_w, fig_h), dpi=140)
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, n_panels)
        if n_panels == 1:
            axes = [axes]
        fig.patch.set_facecolor("white")

        for ax, (panel_title, df_src) in zip(axes, panels, strict=True):
            df_plot = df_src.sort_values("SWING_PCT", ascending=True).reset_index(
                drop=True
            )
            labels = []
            for _, r in df_plot.iterrows():
                tag = "[Cut] " if str(r.get("CATEGORY", "")) == "CUTOFF_DEF" else ""
                labels.append(
                    f"{tag}{r['PARAMETER']}\n[{r['LOW_CASE']} | {r['BASE_CASE']} | {r['HIGH_CASE']} {r['UNIT']}]"
                )
            lows = (
                pd.to_numeric(df_plot["DELTA_HCPV_LOW_PCT"], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            highs = (
                pd.to_numeric(df_plot["DELTA_HCPV_HIGH_PCT"], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
            )
            y_pos = np.arange(len(df_plot))

            ax.barh(
                y_pos,
                lows,
                height=0.60,
                color="#dc2626",
                alpha=0.84,
                label="Low Case (Deterministic OAT)",
            )
            ax.barh(
                y_pos,
                highs,
                height=0.60,
                color="#2563eb",
                alpha=0.84,
                label="High Case (Deterministic OAT)",
            )
            ax.axvline(0.0, color="#0f172a", lw=1.1)

            ax.set_xlim(-x_lim, x_lim)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=7.6)
            ax.set_xlabel(
                "1D Well-Track HCPT Impact vs. Base Case (%)",
                fontsize=9.0,
                fontweight="bold",
            )
            ax.set_title(panel_title, fontsize=10.2, fontweight="bold", color="#0f172a")
            ax.grid(True, axis="x", alpha=0.3, linestyle="--")
            ax.legend(loc="lower right", fontsize=7.8)

            for idx, (lv, hv) in enumerate(zip(lows, highs, strict=False)):
                if abs(lv) >= 0.15:
                    ha = "right" if lv < 0 else "left"
                    pad = -x_lim * 0.02 if lv < 0 else x_lim * 0.02
                    ax.text(
                        lv + pad,
                        idx,
                        f"{lv:+.1f}%",
                        va="center",
                        ha=ha,
                        fontsize=7.3,
                        color="#991b1b",
                    )
                if abs(hv) >= 0.15:
                    ha = "left" if hv >= 0 else "right"
                    pad = x_lim * 0.02 if hv >= 0 else -x_lim * 0.02
                    ax.text(
                        hv + pad,
                        idx,
                        f"{hv:+.1f}%",
                        va="center",
                        ha=ha,
                        fontsize=7.3,
                        color="#1e3a8a",
                    )

        fig.suptitle(
            f"{project_name} — Petrophysical Uncertainty Tornado (Deterministic Low / Base / High OAT)",
            fontsize=11.5,
            fontweight="bold",
            color="#0f172a",
            y=0.98,
        )
        foot_lines = [
            f"1D well-track HCPT ({depth_unit}) with compartment FWLs & synchronized X-axes; [Cut] = cutoff sensitivity (Sw_cut leaves NTG_RES unchanged)."
        ]
        if is_crestal_plateau and flank_swings:
            foot_lines.append(
                "Crestal Well Alert: >90% of pay sits on the flat Swirr plateau above transition zone. "
                f"Synthetic flank-column swings: FWL ±{flank_swings.get('FWL_TVDSS', 0.0)}%, "
                f"k-phi ±{flank_swings.get('k-phi', 0.0)}%, IFT·cos(θ) ±{flank_swings.get('IFT_cos_theta', 0.0)}% — retain for 3D GRV/model uncertainty."
            )
        else:
            foot_lines.append(
                "Note: Deterministic OAT ranges shown above; correlated probabilistic P90/P50/P10 realizations are reported in Low_Base_High_Scenarios.csv."
            )
        fig.text(
            0.5,
            0.012,
            "\n".join(foot_lines),
            ha="center",
            fontsize=7.5,
            color="#475569",
            style="italic",
        )
        fig.tight_layout(rect=[0, 0.055, 1, 0.94])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140)
        return buf.getvalue()
    except Exception as exc:
        logger.debug(f"Could not render Tornado PNG: {exc}")
        return None


def _rank_oat_rows(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("SWING_PCT", ascending=False).reset_index(drop=True)
    df.insert(0, "TORNADO_RANK", np.arange(1, len(df) + 1))
    return df


def build_petrophysical_uncertainty_matrix(
    ctx: DeliverablesContext,
    static_bundle: StaticDeliverablesBundle,
    dynamic_bundle: Optional[DynamicDeliverablesBundle] = None,
    n_mc: int = 400,
) -> UncertaintyDeliverablesBundle:
    """Build Dual-Track OAT Uncertainty Matrix, SHF Transition Diagnostics, Correlated LHS Scenarios & 3D Handoff."""
    rw_base, rw_src = _extract_well_param(ctx, ("rw", "sw_rw", "rwa"), 0.05)
    m_base, m_src = _extract_well_param(ctx, ("m", "sw_m", "archie_m"), 2.0)
    n_base, n_src = _extract_well_param(ctx, ("n", "sw_n", "archie_n"), 2.0)
    rho_ma_base, rhoma_src = _extract_well_param(
        ctx, ("rho_ma", "rhom", "matrix_density"), 2.65
    )
    rho_fl_base, rhofl_src = _extract_well_param(
        ctx, ("rho_fl", "rhof", "fluid_density"), 1.00
    )
    rho_sh_base, rhosh_src = _extract_well_param(
        ctx, ("rho_sh", "rho_clay", "shale_density"), 2.60
    )
    is_effective = ctx.poro_sat_basis == "EFFECTIVE"
    is_shaly_sand = _detect_shaly_sand_mode(ctx)

    # Active cutoffs and EXACT clamped low/high deltas (Fix 1.2: label ALWAYS equals evaluated cutoff!)
    vsh_cut_base, phi_cut_base, sw_cut_base, _ = ctx.resolve_well_cutoffs(
        ctx.wells[0] if ctx.wells else None
    )
    vsh_cut_lo = float(np.clip(vsh_cut_base - 0.05, *VSH_CUT_BOUNDS))
    vsh_cut_hi = float(np.clip(vsh_cut_base + 0.05, *VSH_CUT_BOUNDS))
    phi_cut_lo = float(
        np.clip(phi_cut_base + 0.015, *PHI_CUT_BOUNDS)
    )  # higher phi cutoff = lower pay
    phi_cut_hi = float(
        np.clip(phi_cut_base - 0.015, *PHI_CUT_BOUNDS)
    )  # lower phi cutoff = higher pay
    sw_cut_lo = float(np.clip(sw_cut_base - 0.05, *SW_CUT_BOUNDS))
    sw_cut_hi = float(np.clip(sw_cut_base + 0.05, *SW_CUT_BOUNDS))

    # Resolve Swirr base from dynamic endpoints or SHF table
    swirr_base = 0.15
    swirr_src = "DEFAULT_BOUNDS"
    if (
        dynamic_bundle is not None
        and not dynamic_bundle.endpoints_df.empty
        and "SWL" in dynamic_bundle.endpoints_df.columns
    ):
        swl_vals = pd.to_numeric(
            dynamic_bundle.endpoints_df["SWL"], errors="coerce"
        ).dropna()
        if not swl_vals.empty:
            swirr_base = float(np.median(swl_vals))
            swirr_src = "SATNUM_ENDPOINTS"
    elif (
        not static_bundle.shf_table_df.empty
        and "SW_MIN" in static_bundle.shf_table_df.columns
    ):
        swm_vals = pd.to_numeric(
            static_bundle.shf_table_df["SW_MIN"], errors="coerce"
        ).dropna()
        if not swm_vals.empty:
            swirr_base = float(np.median(swm_vals))
            swirr_src = "SHF_SW_MIN"

    zone_fwl_map, default_fwl_pos, default_delta_g, fwl_half_spread, fwl_src = (
        _build_compartment_fwl_map(ctx, static_bundle, dynamic_bundle)
    )
    wells_data = _prepare_well_arrays(
        ctx, zone_fwl_map, default_fwl_pos, default_delta_g
    )
    shf_lookup, global_fit, eq_form, ift_cos_base, jfunc_by_sn = _build_shf_lookup(
        ctx, static_bundle, dynamic_bundle
    )

    # Diagnose SHF transition-zone vs. crestal Swirr plateau regime
    shf_diag_df, is_crestal_plateau, flank_swings = _compute_shf_transition_diagnostics(
        ctx,
        wells_data,
        is_effective_basis=is_effective,
        jfunc_const=ctx.units.jfunc_const,
        eq_form=eq_form,
        shf_lookup=shf_lookup,
        global_fit=global_fit,
        ift_cos_base=ift_cos_base,
        jfunc_by_sn=jfunc_by_sn,
        fwl_half_spread=fwl_half_spread,
    )

    sign = -1.0 if ctx.units.tvdss_sign == "negative_down" else 1.0
    fwl_low_disp = round((default_fwl_pos - fwl_half_spread) * sign, 2)
    fwl_base_disp = round(default_fwl_pos * sign, 2)
    fwl_high_disp = round((default_fwl_pos + fwl_half_spread) * sign, 2)

    # ------------------------------------------------------------------
    # TRACK A: Log-Based CPI OAT Sensitivity (Deterministic Low / Base / High)
    # ------------------------------------------------------------------
    log_base_kwargs = {
        "rw": rw_base,
        "m": m_base,
        "n_exp": n_base,
        "rho_ma": rho_ma_base,
        "rho_fl": rho_fl_base,
        "rho_sh": rho_sh_base,
        "d_vsh": 0.0,
        "d_vsh_cut": 0.0,
        "d_phi_cut": 0.0,
        "d_sw_cut": 0.0,
        "k_mult": 1.0,
    }
    base_hcpv_log, base_nres_log, base_kh_log = _eval_log_cpi_metrics(
        wells_data,
        is_effective_basis=is_effective,
        is_shaly_sand=is_shaly_sand,
        rw_base=rw_base,
        m_base=m_base,
        n_base=n_base,
        rho_ma_base=rho_ma_base,
        rho_fl_base=rho_fl_base,
        rho_sh_base=rho_sh_base,
        **log_base_kwargs,
    )

    log_specs = [
        (
            "MODEL_PARAM",
            "Rw (Formation Water Resistivity)",
            "ohm.m",
            round(rw_base * 1.20, 4),
            round(rw_base, 4),
            round(rw_base * 0.80, 4),
            f"{rw_src}{' (WS clay-damped)' if is_shaly_sand else ''}",
            {"rw": rw_base * 1.20},
            {"rw": rw_base * 0.80},
        ),
        (
            "MODEL_PARAM",
            "m (Cementation Exponent)",
            "unitless",
            round(m_base + 0.15, 3),
            round(m_base, 3),
            round(max(1.4, m_base - 0.15), 3),
            m_src,
            {"m": m_base + 0.15},
            {"m": max(1.4, m_base - 0.15)},
        ),
        (
            "MODEL_PARAM",
            "n (Saturation Exponent)",
            "unitless",
            round(n_base + 0.20, 3),
            round(n_base, 3),
            round(max(1.4, n_base - 0.20), 3),
            n_src,
            {"n_exp": n_base + 0.20},
            {"n_exp": max(1.4, n_base - 0.20)},
        ),
        (
            "MODEL_PARAM",
            "rho_ma (Matrix Grain Density)",
            "g/cc",
            round(rho_ma_base - 0.03, 3),
            round(rho_ma_base, 3),
            round(rho_ma_base + 0.03, 3),
            rhoma_src,
            {"rho_ma": rho_ma_base - 0.03},
            {"rho_ma": rho_ma_base + 0.03},
        ),
        (
            "MODEL_PARAM",
            "rho_fl (Flushed-Zone Fluid Density)",
            "g/cc",
            round(max(0.55, rho_fl_base - 0.08), 3),
            round(rho_fl_base, 3),
            round(min(1.25, rho_fl_base + 0.08), 3),
            rhofl_src,
            {"rho_fl": max(0.55, rho_fl_base - 0.08)},
            {"rho_fl": min(1.25, rho_fl_base + 0.08)},
        ),
        (
            "MODEL_PARAM",
            "rho_sh (Shale / Clay Density)",
            "g/cc",
            round(rho_sh_base - 0.05, 3),
            round(rho_sh_base, 3),
            round(rho_sh_base + 0.05, 3),
            rhosh_src,
            {"rho_sh": rho_sh_base - 0.05},
            {"rho_sh": rho_sh_base + 0.05},
        ),
        (
            "MODEL_PARAM",
            "Vsh (Shale Volume Bias)",
            "v/v",
            "+0.05",
            "0.00",
            "-0.05",
            _format_vsh_uncertainty_source(ctx),
            {"d_vsh": 0.05},
            {"d_vsh": -0.05},
        ),
        (
            "CUTOFF_DEF",
            "Vsh Cutoff (Net Res & Pay)",
            "v/v",
            round(vsh_cut_lo, 3),
            round(vsh_cut_base, 3),
            round(vsh_cut_hi, 3),
            "RESSUM_CUTOFFS",
            {"d_vsh_cut": vsh_cut_lo - vsh_cut_base},
            {"d_vsh_cut": vsh_cut_hi - vsh_cut_base},
        ),
        (
            "CUTOFF_DEF",
            f"{ctx.primary_poro_name} Cutoff (Net Res & Pay)",
            "v/v",
            round(phi_cut_lo, 4),
            round(phi_cut_base, 4),
            round(phi_cut_hi, 4),
            "RESSUM_CUTOFFS",
            {"d_phi_cut": phi_cut_lo - phi_cut_base},
            {"d_phi_cut": phi_cut_hi - phi_cut_base},
        ),
        (
            "CUTOFF_DEF",
            f"{ctx.primary_sw_name} Cutoff (Net Pay Only)",
            "v/v",
            round(sw_cut_lo, 3),
            round(sw_cut_base, 3),
            round(sw_cut_hi, 3),
            "RESSUM_CUTOFFS",
            {"d_sw_cut": sw_cut_lo - sw_cut_base},
            {"d_sw_cut": sw_cut_hi - sw_cut_base},
        ),
    ]

    log_rows: List[Dict[str, Any]] = []
    for cat, p_name, p_unit, p_lo, p_base, p_hi, p_src, kw_lo, kw_hi in log_specs:
        h_lo, nr_lo, kh_lo = _eval_log_cpi_metrics(
            wells_data,
            is_effective_basis=is_effective,
            is_shaly_sand=is_shaly_sand,
            rw_base=rw_base,
            m_base=m_base,
            n_base=n_base,
            rho_ma_base=rho_ma_base,
            rho_fl_base=rho_fl_base,
            rho_sh_base=rho_sh_base,
            **{**log_base_kwargs, **kw_lo},
        )
        h_hi, nr_hi, kh_hi = _eval_log_cpi_metrics(
            wells_data,
            is_effective_basis=is_effective,
            is_shaly_sand=is_shaly_sand,
            rw_base=rw_base,
            m_base=m_base,
            n_base=n_base,
            rho_ma_base=rho_ma_base,
            rho_fl_base=rho_fl_base,
            rho_sh_base=rho_sh_base,
            **{**log_base_kwargs, **kw_hi},
        )
        d_lo = (
            round(100.0 * (h_lo - base_hcpv_log) / base_hcpv_log, 2)
            if base_hcpv_log > 1e-6
            else 0.0
        )
        d_hi = (
            round(100.0 * (h_hi - base_hcpv_log) / base_hcpv_log, 2)
            if base_hcpv_log > 1e-6
            else 0.0
        )
        dnr_lo = (
            round(100.0 * (nr_lo - base_nres_log) / base_nres_log, 2)
            if base_nres_log > 1e-6
            else 0.0
        )
        dnr_hi = (
            round(100.0 * (nr_hi - base_nres_log) / base_nres_log, 2)
            if base_nres_log > 1e-6
            else 0.0
        )
        dkh_lo = (
            round(100.0 * (kh_lo - base_kh_log) / base_kh_log, 2)
            if base_kh_log > 1e-6
            else 0.0
        )
        dkh_hi = (
            round(100.0 * (kh_hi - base_kh_log) / base_kh_log, 2)
            if base_kh_log > 1e-6
            else 0.0
        )
        log_rows.append(
            {
                "EVALUATION_BASIS": "LOG_CPI",
                "CATEGORY": cat,
                "PARAMETER": p_name,
                "UNIT": p_unit,
                "LOW_CASE": p_lo,
                "BASE_CASE": p_base,
                "HIGH_CASE": p_hi,
                "BASIS_SOURCE": p_src,
                "DELTA_HCPV_LOW_PCT": d_lo,
                "DELTA_HCPV_HIGH_PCT": d_hi,
                "SWING_PCT": round(abs(d_hi - d_lo), 2),
                "DELTA_NTG_RES_LOW_PCT": dnr_lo,
                "DELTA_NTG_RES_HIGH_PCT": dnr_hi,
                "DELTA_KH_LOW_PCT": dkh_lo,
                "DELTA_KH_HIGH_PCT": dkh_hi,
            }
        )
    log_matrix_df = _rank_oat_rows(log_rows)

    # ------------------------------------------------------------------
    # TRACK B: SHF-Initialized Static Model OAT Sensitivity
    # ------------------------------------------------------------------
    shf_base_kwargs = {
        "swirr_shift": 0.0,
        "d_fwl": 0.0,
        "ift_scale": 1.0,
        "shf_fit_scale": 1.0,
        "k_mult": 1.0,
        "rho_ma": rho_ma_base,
        "d_phi_cal": 0.0,
        "d_vsh": 0.0,
        "d_vsh_cut": 0.0,
        "d_phi_cut": 0.0,
        "d_sw_cut": 0.0,
    }
    base_hcpv_shf, base_nres_shf, base_kh_shf = _eval_shf_model_metrics(
        wells_data,
        is_effective_basis=is_effective,
        jfunc_const=ctx.units.jfunc_const,
        eq_form=eq_form,
        shf_lookup=shf_lookup,
        global_fit=global_fit,
        ift_cos_base=ift_cos_base,
        jfunc_by_sn=jfunc_by_sn,
        rho_ma_base=rho_ma_base,
        **shf_base_kwargs,
    )

    shf_specs = [
        (
            "MODEL_PARAM",
            "FWL_TVDSS (Compartment FWL Shift)",
            ctx.units.depth_unit,
            fwl_low_disp,
            fwl_base_disp,
            fwl_high_disp,
            f"{fwl_src} (±{fwl_half_spread:g} {ctx.units.depth_unit})",
            {"d_fwl": -fwl_half_spread},
            {"d_fwl": +fwl_half_spread},
        ),
        (
            "MODEL_PARAM",
            "Swirr (SHF Irreducible Asymptote)",
            "v/v",
            round(min(0.60, swirr_base + 0.04), 4),
            round(swirr_base, 4),
            round(max(0.03, swirr_base - 0.04), 4),
            swirr_src,
            {"swirr_shift": +0.04},
            {"swirr_shift": -0.04},
        ),
        (
            "MODEL_PARAM",
            "SHF Curve Fit (a, b Regression)",
            "x",
            1.20,
            1.00,
            0.80,
            f"SHF_{eq_form.upper()}_FIT_BOUNDS",
            {"shf_fit_scale": 1.20},
            {"shf_fit_scale": 0.80},
        ),
        (
            "MODEL_PARAM",
            "SHF IFT·cos(θ) / Capillary Scale",
            "dyn/cm",
            round(ift_cos_base * 1.20, 2),
            round(ift_cos_base, 2),
            round(ift_cos_base * 0.80, 2),
            "SHF_SCAL_IFT",
            {"ift_scale": 1.20},
            {"ift_scale": 0.80},
        ),
        (
            "MODEL_PARAM",
            "k-phi Permeability Multiplier",
            "x",
            0.50,
            1.00,
            2.00,
            "CORE_TO_DYNAMIC_SPREAD",
            {"k_mult": 0.50},
            {"k_mult": 2.00},
        ),
        (
            "MODEL_PARAM",
            "rho_ma (Matrix Grain Density)",
            "g/cc",
            round(rho_ma_base - 0.03, 3),
            round(rho_ma_base, 3),
            round(rho_ma_base + 0.03, 3),
            rhoma_src,
            {"rho_ma": rho_ma_base - 0.03},
            {"rho_ma": rho_ma_base + 0.03},
        ),
        (
            "MODEL_PARAM",
            "Core-Log Porosity Calibration Bias",
            "v/v",
            "-0.010",
            "0.000",
            "+0.010",
            "CORE_OVERBURDEN_CAL",
            {"d_phi_cal": -0.010},
            {"d_phi_cal": +0.010},
        ),
        (
            "MODEL_PARAM",
            "Vsh (Shale Bias — CBW & Perm Coupled)",
            "v/v",
            "+0.05",
            "0.00",
            "-0.05",
            "GR_ND_ENDPOINTS (CBW & k coupled)",
            {"d_vsh": 0.05},
            {"d_vsh": -0.05},
        ),
        (
            "CUTOFF_DEF",
            "Vsh Cutoff (Net Res & Pay)",
            "v/v",
            round(vsh_cut_lo, 3),
            round(vsh_cut_base, 3),
            round(vsh_cut_hi, 3),
            "RESSUM_CUTOFFS",
            {"d_vsh_cut": vsh_cut_lo - vsh_cut_base},
            {"d_vsh_cut": vsh_cut_hi - vsh_cut_base},
        ),
        (
            "CUTOFF_DEF",
            f"{ctx.primary_poro_name} Cutoff (Net Res & Pay)",
            "v/v",
            round(phi_cut_lo, 4),
            round(phi_cut_base, 4),
            round(phi_cut_hi, 4),
            "RESSUM_CUTOFFS",
            {"d_phi_cut": phi_cut_lo - phi_cut_base},
            {"d_phi_cut": phi_cut_hi - phi_cut_base},
        ),
        (
            "CUTOFF_DEF",
            f"{ctx.primary_sw_name} Cutoff (Net Pay Only)",
            "v/v",
            round(sw_cut_lo, 3),
            round(sw_cut_base, 3),
            round(sw_cut_hi, 3),
            "RESSUM_CUTOFFS",
            {"d_sw_cut": sw_cut_lo - sw_cut_base},
            {"d_sw_cut": sw_cut_hi - sw_cut_base},
        ),
    ]

    shf_rows: List[Dict[str, Any]] = []
    for cat, p_name, p_unit, p_lo, p_base, p_hi, p_src, kw_lo, kw_hi in shf_specs:
        h_lo, nr_lo, kh_lo = _eval_shf_model_metrics(
            wells_data,
            is_effective_basis=is_effective,
            jfunc_const=ctx.units.jfunc_const,
            eq_form=eq_form,
            shf_lookup=shf_lookup,
            global_fit=global_fit,
            ift_cos_base=ift_cos_base,
            jfunc_by_sn=jfunc_by_sn,
            rho_ma_base=rho_ma_base,
            **{**shf_base_kwargs, **kw_lo},
        )
        h_hi, nr_hi, kh_hi = _eval_shf_model_metrics(
            wells_data,
            is_effective_basis=is_effective,
            jfunc_const=ctx.units.jfunc_const,
            eq_form=eq_form,
            shf_lookup=shf_lookup,
            global_fit=global_fit,
            ift_cos_base=ift_cos_base,
            jfunc_by_sn=jfunc_by_sn,
            rho_ma_base=rho_ma_base,
            **{**shf_base_kwargs, **kw_hi},
        )
        d_lo = (
            round(100.0 * (h_lo - base_hcpv_shf) / base_hcpv_shf, 2)
            if base_hcpv_shf > 1e-6
            else 0.0
        )
        d_hi = (
            round(100.0 * (h_hi - base_hcpv_shf) / base_hcpv_shf, 2)
            if base_hcpv_shf > 1e-6
            else 0.0
        )
        dnr_lo = (
            round(100.0 * (nr_lo - base_nres_shf) / base_nres_shf, 2)
            if base_nres_shf > 1e-6
            else 0.0
        )
        dnr_hi = (
            round(100.0 * (nr_hi - base_nres_shf) / base_nres_shf, 2)
            if base_nres_shf > 1e-6
            else 0.0
        )
        dkh_lo = (
            round(100.0 * (kh_lo - base_kh_shf) / base_kh_shf, 2)
            if base_kh_shf > 1e-6
            else 0.0
        )
        dkh_hi = (
            round(100.0 * (kh_hi - base_kh_shf) / base_kh_shf, 2)
            if base_kh_shf > 1e-6
            else 0.0
        )
        shf_rows.append(
            {
                "EVALUATION_BASIS": "SHF_INITIALIZED",
                "CATEGORY": cat,
                "PARAMETER": p_name,
                "UNIT": p_unit,
                "LOW_CASE": p_lo,
                "BASE_CASE": p_base,
                "HIGH_CASE": p_hi,
                "BASIS_SOURCE": p_src,
                "DELTA_HCPV_LOW_PCT": d_lo,
                "DELTA_HCPV_HIGH_PCT": d_hi,
                "SWING_PCT": round(abs(d_hi - d_lo), 2),
                "DELTA_NTG_RES_LOW_PCT": dnr_lo,
                "DELTA_NTG_RES_HIGH_PCT": dnr_hi,
                "DELTA_KH_LOW_PCT": dkh_lo,
                "DELTA_KH_HIGH_PCT": dkh_hi,
            }
        )
    shf_matrix_df = _rank_oat_rows(shf_rows)
    matrix_df = pd.concat([log_matrix_df, shf_matrix_df], ignore_index=True)

    # ------------------------------------------------------------------
    # CORRELATED PROBABILISTIC LHS MONTE CARLO SCENARIOS
    # Preserves water-leg Pickett (Rw-m: -0.65), rho_ma-m (+0.35), and k-Swirr (-0.60) physics
    # ------------------------------------------------------------------
    n_samples = max(int(n_mc), 100)
    # Order: [Rw, m, n, rho_ma, rho_fl, rho_sh, d_vsh]
    corr_log = np.array(
        [
            [1.00, -0.65, 0.00, 0.00, 0.00, 0.00, 0.00],
            [-0.65, 1.00, 0.25, 0.35, 0.00, 0.00, 0.00],
            [0.00, 0.25, 1.00, 0.00, 0.00, 0.00, 0.00],
            [0.00, 0.35, 0.00, 1.00, 0.00, 0.20, 0.00],
            [0.00, 0.00, 0.00, 0.00, 1.00, 0.00, 0.00],
            [0.00, 0.00, 0.00, 0.20, 0.00, 1.00, 0.00],
            [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 1.00],
        ],
        dtype=float,
    )
    u_log = _sample_correlated_lhs(n_samples, corr_log, seed=42)
    rw_s = _sample_truncnorm(u_log[:, 0], rw_base * 0.80, rw_base, rw_base * 1.20)
    m_s = _sample_truncnorm(u_log[:, 1], max(1.4, m_base - 0.15), m_base, m_base + 0.15)
    n_s = _sample_truncnorm(u_log[:, 2], max(1.4, n_base - 0.20), n_base, n_base + 0.20)
    rhoma_s = _sample_truncnorm(
        u_log[:, 3], rho_ma_base - 0.03, rho_ma_base, rho_ma_base + 0.03
    )
    rhofl_s = _sample_truncnorm(
        u_log[:, 4],
        max(0.55, rho_fl_base - 0.08),
        rho_fl_base,
        min(1.25, rho_fl_base + 0.08),
    )
    rhosh_s = _sample_truncnorm(
        u_log[:, 5], rho_sh_base - 0.05, rho_sh_base, rho_sh_base + 0.05
    )
    dvsh_s = _sample_truncnorm(u_log[:, 6], -0.05, 0.0, 0.05)

    log_hcpv_mc = np.empty(n_samples, dtype=float)
    log_kh_mc = np.empty(n_samples, dtype=float)
    for i in range(n_samples):
        hi, _, khi = _eval_log_cpi_metrics(
            wells_data,
            is_effective_basis=is_effective,
            is_shaly_sand=is_shaly_sand,
            rw_base=rw_base,
            m_base=m_base,
            n_base=n_base,
            rho_ma_base=rho_ma_base,
            rho_fl_base=rho_fl_base,
            rho_sh_base=rho_sh_base,
            rw=float(rw_s[i]),
            m=float(m_s[i]),
            n_exp=float(n_s[i]),
            rho_ma=float(rhoma_s[i]),
            rho_fl=float(rhofl_s[i]),
            rho_sh=float(rhosh_s[i]),
            d_vsh=float(dvsh_s[i]),
        )
        log_hcpv_mc[i] = hi
        log_kh_mc[i] = khi

    # SHF Correlated LHS MC: [d_fwl, d_swirr, shf_fit_scale, ift_scale, log10_k_mult, rho_ma, d_vsh]
    # Better rock quality: higher k_mult correlates negatively with Swirr (-0.60) and shf_fit_scale (-0.40)
    corr_shf = np.array(
        [
            [1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
            [0.00, 1.00, 0.40, 0.00, -0.60, -0.25, 0.35],
            [0.00, 0.40, 1.00, 0.00, -0.40, 0.00, 0.20],
            [0.00, 0.00, 0.00, 1.00, 0.00, 0.00, 0.00],
            [0.00, -0.60, -0.40, 0.00, 1.00, 0.30, -0.35],
            [0.00, -0.25, 0.00, 0.00, 0.30, 1.00, 0.00],
            [0.00, 0.35, 0.20, 0.00, -0.35, 0.00, 1.00],
        ],
        dtype=float,
    )
    u_shf = _sample_correlated_lhs(n_samples, corr_shf, seed=108)
    dfwl_s = _sample_truncnorm(u_shf[:, 0], -fwl_half_spread, 0.0, +fwl_half_spread)
    dswirr_s = _sample_truncnorm(u_shf[:, 1], -0.04, 0.0, +0.04)
    fitsc_s = _sample_truncnorm(u_shf[:, 2], 0.80, 1.0, 1.20)
    ift_sc_s = _sample_truncnorm(u_shf[:, 3], 0.80, 1.0, 1.20)
    log10_km_s = _sample_truncnorm(u_shf[:, 4], math.log10(0.50), 0.0, math.log10(2.00))
    km_s = np.power(10.0, log10_km_s)
    rhoma_shf_s = _sample_truncnorm(
        u_shf[:, 5], rho_ma_base - 0.03, rho_ma_base, rho_ma_base + 0.03
    )
    dvsh_shf_s = _sample_truncnorm(u_shf[:, 6], -0.05, 0.0, 0.05)

    shf_hcpv_mc = np.empty(n_samples, dtype=float)
    shf_kh_mc = np.empty(n_samples, dtype=float)
    for i in range(n_samples):
        hi, _, khi = _eval_shf_model_metrics(
            wells_data,
            is_effective_basis=is_effective,
            jfunc_const=ctx.units.jfunc_const,
            eq_form=eq_form,
            shf_lookup=shf_lookup,
            global_fit=global_fit,
            ift_cos_base=ift_cos_base,
            jfunc_by_sn=jfunc_by_sn,
            rho_ma_base=rho_ma_base,
            swirr_shift=float(dswirr_s[i]),
            d_fwl=float(dfwl_s[i]),
            ift_scale=float(ift_sc_s[i]),
            shf_fit_scale=float(fitsc_s[i]),
            k_mult=float(km_s[i]),
            rho_ma=float(rhoma_shf_s[i]),
            d_vsh=float(dvsh_shf_s[i]),
        )
        shf_hcpv_mc[i] = hi
        shf_kh_mc[i] = khi

    det_min_log_h, _, det_min_log_kh = _eval_log_cpi_metrics(
        wells_data,
        is_effective_basis=is_effective,
        is_shaly_sand=is_shaly_sand,
        rw_base=rw_base,
        m_base=m_base,
        n_base=n_base,
        rho_ma_base=rho_ma_base,
        rho_fl_base=rho_fl_base,
        rho_sh_base=rho_sh_base,
        rw=rw_base * 1.20,
        m=m_base + 0.15,
        n_exp=n_base + 0.20,
        rho_ma=rho_ma_base - 0.03,
        rho_fl=max(0.55, rho_fl_base - 0.08),
        rho_sh=rho_sh_base - 0.05,
        d_vsh=0.05,
        k_mult=0.50,
    )
    det_max_log_h, _, det_max_log_kh = _eval_log_cpi_metrics(
        wells_data,
        is_effective_basis=is_effective,
        is_shaly_sand=is_shaly_sand,
        rw_base=rw_base,
        m_base=m_base,
        n_base=n_base,
        rho_ma_base=rho_ma_base,
        rho_fl_base=rho_fl_base,
        rho_sh_base=rho_sh_base,
        rw=rw_base * 0.80,
        m=max(1.4, m_base - 0.15),
        n_exp=max(1.4, n_base - 0.20),
        rho_ma=rho_ma_base + 0.03,
        rho_fl=min(1.25, rho_fl_base + 0.08),
        rho_sh=rho_sh_base + 0.05,
        d_vsh=-0.05,
        k_mult=2.00,
    )
    det_min_shf_h, _, det_min_shf_kh = _eval_shf_model_metrics(
        wells_data,
        is_effective_basis=is_effective,
        jfunc_const=ctx.units.jfunc_const,
        eq_form=eq_form,
        shf_lookup=shf_lookup,
        global_fit=global_fit,
        ift_cos_base=ift_cos_base,
        jfunc_by_sn=jfunc_by_sn,
        rho_ma_base=rho_ma_base,
        swirr_shift=0.04,
        d_fwl=-fwl_half_spread,
        ift_scale=1.20,
        shf_fit_scale=1.20,
        k_mult=0.50,
        rho_ma=rho_ma_base - 0.03,
        d_phi_cal=-0.010,
        d_vsh=0.05,
    )
    det_max_shf_h, _, det_max_shf_kh = _eval_shf_model_metrics(
        wells_data,
        is_effective_basis=is_effective,
        jfunc_const=ctx.units.jfunc_const,
        eq_form=eq_form,
        shf_lookup=shf_lookup,
        global_fit=global_fit,
        ift_cos_base=ift_cos_base,
        jfunc_by_sn=jfunc_by_sn,
        rho_ma_base=rho_ma_base,
        swirr_shift=-0.04,
        d_fwl=+fwl_half_spread,
        ift_scale=0.80,
        shf_fit_scale=0.80,
        k_mult=2.00,
        rho_ma=rho_ma_base + 0.03,
        d_phi_cal=+0.010,
        d_vsh=-0.05,
    )

    log_p90, log_p50, log_p10 = (
        float(np.percentile(log_hcpv_mc, 10)),
        float(np.percentile(log_hcpv_mc, 50)),
        float(np.percentile(log_hcpv_mc, 90)),
    )
    log_mean = float(np.mean(log_hcpv_mc))
    log_kh_p90, log_kh_p50, log_kh_p10 = (
        float(np.percentile(log_kh_mc, 10)),
        float(np.percentile(log_kh_mc, 50)),
        float(np.percentile(log_kh_mc, 90)),
    )
    shf_p90, shf_p50, shf_p10 = (
        float(np.percentile(shf_hcpv_mc, 10)),
        float(np.percentile(shf_hcpv_mc, 50)),
        float(np.percentile(shf_hcpv_mc, 90)),
    )
    shf_mean = float(np.mean(shf_hcpv_mc))
    shf_kh_p90, shf_kh_p50, shf_kh_p10 = (
        float(np.percentile(shf_kh_mc, 10)),
        float(np.percentile(shf_kh_mc, 50)),
        float(np.percentile(shf_kh_mc, 90)),
    )

    scenarios_df = pd.DataFrame(
        [
            {
                "SCENARIO": "LOW (P90 / Exceedance)",
                "METHOD": f"CORRELATED_LHS_MC (N={n_samples})",
                "TOTAL_HCPV_THICKNESS": round(log_p90, 4),
                "SHF_HCPV_THICKNESS": round(shf_p90, 4),
                "TOTAL_KH": round(shf_kh_p90, 2),
                "LOG_KH": round(log_kh_p90, 2),
                "RW_OHM_M": round(float(np.percentile(rw_s, 90)), 4),
                "M_EXP": round(float(np.percentile(m_s, 90)), 3),
                "N_EXP": round(float(np.percentile(n_s, 90)), 3),
                "RHO_MA_GCC": round(float(np.percentile(rhoma_s, 10)), 3),
                "RHO_FL_GCC": round(float(np.percentile(rhofl_s, 10)), 3),
                "FWL_TVDSS": fwl_low_disp,
                "K_MULTIPLIER": round(float(np.percentile(km_s, 10)), 3),
                "SWIRR": round(min(0.60, swirr_base + 0.04), 4),
                "DEPTH_UOM": ctx.units.depth_unit,
                "KH_UOM": ctx.units.kh_unit,
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
                "CONVENTION": "Correlated Probabilistic Exceedance (P90 = Low, P10 = High)",
            },
            {
                "SCENARIO": "BASE (P50 / Reference)",
                "METHOD": f"CORRELATED_LHS_MC (N={n_samples})",
                "TOTAL_HCPV_THICKNESS": round(log_p50, 4),
                "SHF_HCPV_THICKNESS": round(shf_p50, 4),
                "TOTAL_KH": round(shf_kh_p50, 2),
                "LOG_KH": round(log_kh_p50, 2),
                "RW_OHM_M": round(rw_base, 4),
                "M_EXP": round(m_base, 3),
                "N_EXP": round(n_base, 3),
                "RHO_MA_GCC": round(rho_ma_base, 3),
                "RHO_FL_GCC": round(rho_fl_base, 3),
                "FWL_TVDSS": fwl_base_disp,
                "K_MULTIPLIER": 1.00,
                "SWIRR": round(swirr_base, 4),
                "DEPTH_UOM": ctx.units.depth_unit,
                "KH_UOM": ctx.units.kh_unit,
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
                "CONVENTION": "Correlated Probabilistic Exceedance (P90 = Low, P10 = High)",
            },
            {
                "SCENARIO": "HIGH (P10 / Exceedance)",
                "METHOD": f"CORRELATED_LHS_MC (N={n_samples})",
                "TOTAL_HCPV_THICKNESS": round(log_p10, 4),
                "SHF_HCPV_THICKNESS": round(shf_p10, 4),
                "TOTAL_KH": round(shf_kh_p10, 2),
                "LOG_KH": round(log_kh_p10, 2),
                "RW_OHM_M": round(float(np.percentile(rw_s, 10)), 4),
                "M_EXP": round(float(np.percentile(m_s, 10)), 3),
                "N_EXP": round(float(np.percentile(n_s, 10)), 3),
                "RHO_MA_GCC": round(float(np.percentile(rhoma_s, 90)), 3),
                "RHO_FL_GCC": round(float(np.percentile(rhofl_s, 90)), 3),
                "FWL_TVDSS": fwl_high_disp,
                "K_MULTIPLIER": round(float(np.percentile(km_s, 90)), 3),
                "SWIRR": round(max(0.03, swirr_base - 0.04), 4),
                "DEPTH_UOM": ctx.units.depth_unit,
                "KH_UOM": ctx.units.kh_unit,
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
                "CONVENTION": "Correlated Probabilistic Exceedance (P90 = Low, P10 = High)",
            },
            {
                "SCENARIO": "MEAN (Expected Value)",
                "METHOD": f"CORRELATED_LHS_MC (N={n_samples})",
                "TOTAL_HCPV_THICKNESS": round(log_mean, 4),
                "SHF_HCPV_THICKNESS": round(shf_mean, 4),
                "TOTAL_KH": round(float(np.mean(shf_kh_mc)), 2),
                "LOG_KH": round(float(np.mean(log_kh_mc)), 2),
                "RW_OHM_M": round(rw_base, 4),
                "M_EXP": round(m_base, 3),
                "N_EXP": round(n_base, 3),
                "RHO_MA_GCC": round(rho_ma_base, 3),
                "RHO_FL_GCC": round(rho_fl_base, 3),
                "FWL_TVDSS": fwl_base_disp,
                "K_MULTIPLIER": 1.00,
                "SWIRR": round(swirr_base, 4),
                "DEPTH_UOM": ctx.units.depth_unit,
                "KH_UOM": ctx.units.kh_unit,
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
                "CONVENTION": "Additive Expected Value",
            },
            {
                "SCENARIO": "DETERMINISTIC_MIN (All-Low Bound)",
                "METHOD": "STACKED_EXTREMES_BOUND",
                "TOTAL_HCPV_THICKNESS": round(det_min_log_h, 4),
                "SHF_HCPV_THICKNESS": round(det_min_shf_h, 4),
                "TOTAL_KH": round(det_min_shf_kh, 2),
                "LOG_KH": round(det_min_log_kh, 2),
                "RW_OHM_M": round(rw_base * 1.20, 4),
                "M_EXP": round(m_base + 0.15, 3),
                "N_EXP": round(n_base + 0.20, 3),
                "RHO_MA_GCC": round(rho_ma_base - 0.03, 3),
                "RHO_FL_GCC": round(max(0.55, rho_fl_base - 0.08), 3),
                "FWL_TVDSS": fwl_low_disp,
                "K_MULTIPLIER": 0.50,
                "SWIRR": round(min(0.60, swirr_base + 0.04), 4),
                "DEPTH_UOM": ctx.units.depth_unit,
                "KH_UOM": ctx.units.kh_unit,
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
                "CONVENTION": "Bounding Envelope (All Extremes Stacked)",
            },
            {
                "SCENARIO": "DETERMINISTIC_MAX (All-High Bound)",
                "METHOD": "STACKED_EXTREMES_BOUND",
                "TOTAL_HCPV_THICKNESS": round(det_max_log_h, 4),
                "SHF_HCPV_THICKNESS": round(det_max_shf_h, 4),
                "TOTAL_KH": round(det_max_shf_kh, 2),
                "LOG_KH": round(det_max_log_kh, 2),
                "RW_OHM_M": round(rw_base * 0.80, 4),
                "M_EXP": round(max(1.4, m_base - 0.15), 3),
                "N_EXP": round(max(1.4, n_base - 0.20), 3),
                "RHO_MA_GCC": round(rho_ma_base + 0.03, 3),
                "RHO_FL_GCC": round(min(1.25, rho_fl_base + 0.08), 3),
                "FWL_TVDSS": fwl_high_disp,
                "K_MULTIPLIER": 2.00,
                "SWIRR": round(max(0.03, swirr_base - 0.04), 4),
                "DEPTH_UOM": ctx.units.depth_unit,
                "KH_UOM": ctx.units.kh_unit,
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
                "CONVENTION": "Bounding Envelope (All Extremes Stacked)",
            },
        ]
    )

    handoff_3d_df = _build_3d_static_handoff_scenarios(
        ctx,
        static_bundle,
        dynamic_bundle,
        fwl_low_disp=fwl_low_disp,
        fwl_base_disp=fwl_base_disp,
        fwl_high_disp=fwl_high_disp,
        ift_cos_base=ift_cos_base,
        swirr_base=swirr_base,
    )

    tornado_png = (
        _render_tornado_png(
            log_matrix_df,
            shf_matrix_df,
            ctx.project_name,
            ctx.units.depth_unit,
            is_crestal_plateau=is_crestal_plateau,
            flank_swings=flank_swings,
        )
        if ctx.options.include_qc_plots
        else None
    )

    notes = [
        "OAT Tornado bars represent Deterministic Low / Base / High single-parameter swings with synchronized X-axes.",
        "Low (P90) / Base (P50) / High (P10) scenarios use correlated Latin Hypercube Monte Carlo (honoring Rw-m, rho_ma-m, and k-Swirr physical coupling).",
        "Vsh Bias is physically coupled to clay-bound water (Swb / PHIE) and clay permeability occlusion, keeping it distinct from the binary Vsh Cutoff.",
    ]
    if is_crestal_plateau:
        notes.append(
            f"CRESTAL_PLATEAU_WARNING: >90% of well-track pay sits on the flat Swirr plateau above the capillary transition zone. "
            f"Synthetic flank-column swings are FWL ±{flank_swings.get('FWL_TVDSS', 0.0)}%, "
            f"k-phi ±{flank_swings.get('k-phi', 0.0)}%, IFT·cos(θ) ±{flank_swings.get('IFT_cos_theta', 0.0)}% — do NOT screen these out of 3D modeling."
        )
    if phi_cut_base <= 0.06 or sw_cut_base >= 0.85:
        notes.append(
            f"CUTOFF_REALISM_NOTE: Active cutoffs ({ctx.primary_poro_name} >= {phi_cut_base:.3g}, {ctx.primary_sw_name} <= {sw_cut_base:.3g}) "
            "are relaxed and may behave as near-zero cutoffs; calibrate against core k-h or 95% HCPV retention."
        )

    return UncertaintyDeliverablesBundle(
        matrix_df=matrix_df,
        log_matrix_df=log_matrix_df,
        shf_matrix_df=shf_matrix_df,
        scenarios_df=scenarios_df,
        handoff_3d_scenarios_df=handoff_3d_df,
        shf_diagnostics_df=shf_diag_df,
        tornado_png=tornado_png,
        base_hcpv=round(base_hcpv_log, 4),
        base_hcpv_log=round(base_hcpv_log, 4),
        base_hcpv_shf=round(base_hcpv_shf, 4),
        notes=notes,
    )
