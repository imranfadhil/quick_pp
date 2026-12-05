"""Petrophysical Uncertainty Matrix, OAT Tornado Sensitivity & Low/Base/High Scenarios.

Produces the senior petrophysicist uncertainty handover package:
1. `Petrophysical_Uncertainty_Matrix.csv`: Low / Base / High ranges for `Rw`, `m`, `n`,
   `rho_ma`, `FWL_TVDSS`, `k-phi_multiplier`, and `Swirr`, with One-At-A-Time (OAT)
   HCPV/STOIIP sensitivity (`DELTA_HCPV_LOW_PCT`, `DELTA_HCPV_HIGH_PCT`, `SWING_PCT`, `TORNADO_RANK`).
2. `tornado_sensitivity.png`: Publication-ready horizontal Tornado chart showing which
   petrophysical parameters actually move STOIIP (so the RE avoids wasting simulation runs).
3. `Low_Base_High_Scenarios.csv`: Well/project summary of Low (P10) / Base (P50) / High (P90)
   porosity, saturation, permeability, FWL, and HCPV scenarios.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from quick_pp import logger
from quick_pp.deliverables.context import DeliverablesContext
from quick_pp.deliverables.dynamic_model import DynamicDeliverablesBundle
from quick_pp.deliverables.static_model import StaticDeliverablesBundle


@dataclass
class UncertaintyDeliverablesBundle:
    """Aggregated Petrophysical Uncertainty Matrix, Tornado chart, and Scenario tables."""

    matrix_df: pd.DataFrame
    scenarios_df: pd.DataFrame
    tornado_png: Optional[bytes] = None
    base_hcpv: float = 0.0
    notes: List[str] = field(default_factory=list)


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _extract_well_param(ctx: DeliverablesContext, keys: Tuple[str, ...], default: float) -> Tuple[float, str]:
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


def _compute_well_hcpv_with_overrides(
    ctx: DeliverablesContext,
    rw_base: float,
    m_base: float,
    n_base: float,
    rho_ma_base: float,
    fwl_base_pos: float,
    swirr_base: float,
    rw: float,
    m: float,
    n_exp: float,
    rho_ma: float,
    fwl_pos: float,
    k_mult: float,
    swirr: float,
    delta_g: float,
) -> Tuple[float, float]:
    """Evaluate total HCPV (target depth units) and integrated kh across all wells for one OAT perturbation.

    Uses exact Archie perturbation ratios on log `Sw` (when `RT` is available, else sensitivity scaling),
    density-porosity perturbation for `rho_ma` (when `RHOB` is available), and FWL column-height shift.
    """
    total_hcpv = 0.0
    total_kh = 0.0
    rho_fl = 1.0

    for w in ctx.wells:
        if w.df.empty or not w.poro_col or not w.sw_col:
            continue
        df = w.df.sort_values("DEPTH").reset_index(drop=True)
        scale = ctx.units.depth_scale_from(w.depth_uom)
        depths = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
        tvd = (
            pd.to_numeric(df["TVD"], errors="coerce").to_numpy(dtype=float)
            if "TVD" in df.columns and df["TVD"].notna().sum() >= 2
            else depths
        )
        tvdss_pos = (
            pd.to_numeric(df["TVDSS"], errors="coerce").to_numpy(dtype=float) * scale
            if "TVDSS" in df.columns and df["TVDSS"].notna().any()
            else (tvd - w.datum_elevation) * scale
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
        k_0 = (
            pd.to_numeric(df[w.perm_col], errors="coerce").to_numpy(dtype=float)
            if w.perm_col and w.perm_col in df.columns
            else np.ones(len(df), dtype=float)
        )

        # 1. Perturb porosity via rho_ma shift: d_phi = (1 - phi) * d_rho_ma / (rho_ma - rho_fl)
        d_rho_ma = float(rho_ma) - float(rho_ma_base)
        denom_rho = max(float(rho_ma_base) - rho_fl, 0.5)
        phi_pert = np.clip(phi_0 + (1.0 - phi_0) * (d_rho_ma / denom_rho), 0.0, 0.50)

        # 2. Perturb water saturation via Archie scaling:
        #    Sw_new / Sw_0 = ((rw/rw_0) * (phi_0^m_0 / phi_new^m))^(1/n) * Sw_0^(n_0/n - 1)
        phi_safe_0 = np.maximum(phi_0, 0.01)
        phi_safe_p = np.maximum(phi_pert, 0.01)
        sw_safe_0 = np.clip(sw_0, 0.02, 1.0)

        rw_ratio = max(float(rw), 1e-4) / max(float(rw_base), 1e-4)
        # Archie term ratio relative to base
        f_ratio = rw_ratio * np.power(phi_safe_0, float(m_base)) / np.power(phi_safe_p, float(m))
        sw_pert = np.power(np.maximum(np.power(sw_safe_0, float(n_base)) * f_ratio, 1e-9), 1.0 / max(float(n_exp), 0.5))

        # 3. Apply Swirr floor shift (moves irreducible floor & SHF transition proportionally)
        d_swirr = float(swirr) - float(swirr_base)
        if abs(d_swirr) > 1e-9:
            sw_pert = sw_pert + d_swirr * (1.0 - sw_safe_0)

        # 4. Apply k-phi multiplier via Leverett-J capillary height coupling (J ~ sqrt(k) -> Sw scales ~ k^(-0.25))
        if abs(float(k_mult) - 1.0) > 1e-6:
            sw_pert = sw_pert * (max(float(k_mult), 0.05) ** -0.15)

        sw_pert = np.clip(sw_pert, float(np.clip(swirr, 0.02, 0.60)), 1.0)

        # 5. Apply FWL column-height shift: samples below perturbed FWL become water-bearing (Sw = 1.0)
        #    Samples newly exposed above a deeper FWL take capillary transition Sw based on height above FWL
        above_pert = np.isfinite(tvdss_pos) & (tvdss_pos < float(fwl_pos))
        above_base = np.isfinite(tvdss_pos) & (tvdss_pos < float(fwl_base_pos))
        newly_hc = above_pert & (~above_base)
        if np.any(newly_hc):
            hafwl_new = np.maximum(float(fwl_pos) - tvdss_pos[newly_hc], 0.1)
            # Smooth transition decay above newly deepened FWL
            trans_sw = np.clip(
                float(swirr)
                + (1.0 - float(swirr))
                * np.exp(-0.08 * hafwl_new * max(delta_g, 0.05) / 0.113),
                float(swirr),
                1.0,
            )
            sw_pert = sw_pert.copy()
            sw_pert[newly_hc] = np.minimum(sw_pert[newly_hc], trans_sw)
        sw_pert = np.where(above_pert, sw_pert, 1.0)

        # Pay cutoff check
        phi_cut = float(w.cutoffs.get("PHIE", w.cutoffs.get("PHIT", 0.08)))
        sw_cut = float(w.cutoffs.get("SWE", w.cutoffs.get("SWT", 0.65)))
        vsh_cut = float(w.cutoffs.get("VSHALE", 0.40))
        vsh = (
            pd.to_numeric(df[w.vsh_col], errors="coerce").to_numpy(dtype=float)
            if w.vsh_col and w.vsh_col in df.columns
            else np.zeros(len(df), dtype=float)
        )
        pay_mask = (
            above_pert
            & np.isfinite(phi_pert)
            & np.isfinite(sw_pert)
            & (vsh < vsh_cut)
            & (phi_pert > phi_cut)
            & (sw_pert < sw_cut)
        )
        if np.any(pay_mask):
            total_hcpv += float(np.sum(phi_pert[pay_mask] * (1.0 - sw_pert[pay_mask]) * h[pay_mask]))
            k_pay = np.where(np.isfinite(k_0[pay_mask]) & (k_0[pay_mask] > 0), k_0[pay_mask] * float(k_mult), 0.0)
            total_kh += float(np.sum(k_pay * h[pay_mask]))

    return total_hcpv, total_kh


def _render_tornado_png(matrix_df: pd.DataFrame, project_name: str) -> Optional[bytes]:
    """Render horizontal Tornado sensitivity PNG ranked by HCPV/STOIIP swing (%)."""
    if matrix_df.empty:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.debug(f"Matplotlib unavailable for Tornado PNG: {exc}")
        return None

    try:
        df_plot = matrix_df.sort_values("SWING_PCT", ascending=True).reset_index(drop=True)
        labels = [
            f"{r['PARAMETER']} [{r['LOW_P10']} | {r['BASE_P50']} | {r['HIGH_P90']} {r['UNIT']}]"
            for _, r in df_plot.iterrows()
        ]
        lows = pd.to_numeric(df_plot["DELTA_HCPV_LOW_PCT"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        highs = pd.to_numeric(df_plot["DELTA_HCPV_HIGH_PCT"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        y_pos = np.arange(len(df_plot))

        fig, ax = plt.subplots(figsize=(10.5, max(4.2, 0.58 * len(df_plot) + 1.6)), dpi=140)
        fig.patch.set_facecolor("white")

        ax.barh(y_pos, lows, height=0.58, color="#dc2626", alpha=0.82, label="Low Parameter Case")
        ax.barh(y_pos, highs, height=0.58, color="#2563eb", alpha=0.82, label="High Parameter Case")
        ax.axvline(0.0, color="#0f172a", lw=1.1)

        max_abs = max(float(np.max(np.abs(np.concatenate([lows, highs])))), 5.0)
        ax.set_xlim(-max_abs * 1.25, max_abs * 1.25)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("HCPV / STOIIP Impact vs. Base Case (%)", fontsize=9.5, fontweight="bold")
        ax.set_title(
            f"{project_name} — Petrophysical Uncertainty Tornado (OAT HCPV Sensitivity)",
            fontsize=11,
            fontweight="bold",
            color="#0f172a",
        )
        ax.grid(True, axis="x", alpha=0.3, linestyle="--")
        ax.legend(loc="lower right", fontsize=8.5)

        for idx, (lv, hv) in enumerate(zip(lows, highs, strict=False)):
            if abs(lv) >= 0.2:
                ha = "right" if lv < 0 else "left"
                pad = -max_abs * 0.02 if lv < 0 else max_abs * 0.02
                ax.text(lv + pad, idx, f"{lv:+.1f}%", va="center", ha=ha, fontsize=7.8, color="#991b1b")
            if abs(hv) >= 0.2:
                ha = "left" if hv >= 0 else "right"
                pad = max_abs * 0.02 if hv >= 0 else -max_abs * 0.02
                ax.text(hv + pad, idx, f"{hv:+.1f}%", va="center", ha=ha, fontsize=7.8, color="#1e3a8a")

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140)
        plt.close(fig)
        return buf.getvalue()
    except Exception as exc:
        logger.debug(f"Could not render Tornado PNG: {exc}")
        return None


def build_petrophysical_uncertainty_matrix(
    ctx: DeliverablesContext,
    static_bundle: StaticDeliverablesBundle,
    dynamic_bundle: Optional[DynamicDeliverablesBundle] = None,
) -> UncertaintyDeliverablesBundle:
    """Build Petrophysical Uncertainty Matrix, OAT Tornado sensitivity ranking, and Low/Base/High Scenarios."""
    rw_base, rw_src = _extract_well_param(ctx, ("rw", "sw_rw", "rwa"), 0.05)
    m_base, m_src = _extract_well_param(ctx, ("m", "sw_m", "archie_m"), 2.0)
    n_base, n_src = _extract_well_param(ctx, ("n", "sw_n", "archie_n"), 2.0)
    rho_ma_base, rhoma_src = _extract_well_param(ctx, ("rho_ma", "rhom", "matrix_density"), 2.65)

    # Resolve Swirr base from dynamic endpoints or default
    swirr_base = 0.15
    swirr_src = "DEFAULT_BOUNDS"
    if dynamic_bundle is not None and not dynamic_bundle.endpoints_df.empty and "SWL" in dynamic_bundle.endpoints_df.columns:
        swl_vals = pd.to_numeric(dynamic_bundle.endpoints_df["SWL"], errors="coerce").dropna()
        if not swl_vals.empty:
            swirr_base = float(np.median(swl_vals))
            swirr_src = "SATNUM_ENDPOINTS"

    # Resolve FWL base and P10/P90 uncertainty from EQUIL / FPT regression
    sign = -1.0 if ctx.units.tvdss_sign == "negative_down" else 1.0
    fwl_base_pos: Optional[float] = None
    fwl_low_pos: Optional[float] = None
    fwl_high_pos: Optional[float] = None
    fwl_src = "DEFAULT_BOUNDS"
    delta_g = 0.113 if ctx.units.gradient_unit == "psi/ft" else 0.0256

    if dynamic_bundle is not None and not dynamic_bundle.equil_df.empty:
        r0 = dynamic_bundle.equil_df.iloc[0]
        if pd.notna(r0.get("FWL_TVDSS")):
            fwl_base_pos = float(r0["FWL_TVDSS"]) * sign
            fwl_src = str(r0.get("SOURCE") or "EQUIL")
        if pd.notna(r0.get("FWL_P10_TVDSS")) and pd.notna(r0.get("FWL_P90_TVDSS")):
            p10_v = float(r0["FWL_P10_TVDSS"]) * sign
            p90_v = float(r0["FWL_P90_TVDSS"]) * sign
            if abs(p90_v - p10_v) > 0.5:
                fwl_low_pos = min(p10_v, p90_v)
                fwl_high_pos = max(p10_v, p90_v)
        gw = _safe_float(r0.get("WATER_GRADIENT"))
        go = _safe_float(r0.get("OIL_GRADIENT"))
        if gw is not None and go is not None and gw > go:
            delta_g = gw - go

    if fwl_base_pos is None:
        # Fallback to max reservoir TVDSS across wells
        z_maxs: List[float] = []
        for w in ctx.wells:
            if "TVDSS" in w.df.columns and w.df["TVDSS"].notna().any():
                zm = float(np.nanmax(pd.to_numeric(w.df["TVDSS"], errors="coerce")))
                z_maxs.append(float(ctx.units.convert_depth(zm, source_uom=w.depth_uom) or zm))
        fwl_base_pos = float(np.median(z_maxs)) if z_maxs else 8000.0

    # Default +/- 15 ft (or +/- 5 m) structural FWL uncertainty if FPT P10/P90 unavailable
    fwl_spread = 15.0 if ctx.units.depth_unit == "ft" else 5.0
    if fwl_low_pos is None or fwl_high_pos is None:
        fwl_low_pos = fwl_base_pos - fwl_spread
        fwl_high_pos = fwl_base_pos + fwl_spread

    # Parameter definitions: (name, unit, low, base, high, source, kwargs_low, kwargs_high)
    param_specs = [
        (
            "Rw (Formation Water Resistivity)",
            "ohm.m",
            round(rw_base * 0.80, 4),
            round(rw_base, 4),
            round(rw_base * 1.20, 4),
            rw_src,
            {"rw": rw_base * 0.80},
            {"rw": rw_base * 1.20},
        ),
        (
            "m (Cementation Exponent)",
            "unitless",
            round(max(1.4, m_base - 0.15), 3),
            round(m_base, 3),
            round(m_base + 0.15, 3),
            m_src,
            {"m": max(1.4, m_base - 0.15)},
            {"m": m_base + 0.15},
        ),
        (
            "n (Saturation Exponent)",
            "unitless",
            round(max(1.4, n_base - 0.20), 3),
            round(n_base, 3),
            round(n_base + 0.20, 3),
            n_src,
            {"n_exp": max(1.4, n_base - 0.20)},
            {"n_exp": n_base + 0.20},
        ),
        (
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
            "FWL_TVDSS (Free Water Level)",
            ctx.units.depth_unit,
            round(fwl_low_pos * sign, 2),
            round(fwl_base_pos * sign, 2),
            round(fwl_high_pos * sign, 2),
            fwl_src,
            {"fwl_pos": fwl_low_pos},
            {"fwl_pos": fwl_high_pos},
        ),
        (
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
            "Swirr (Irreducible Water Sat)",
            "v/v",
            round(max(0.03, swirr_base - 0.04), 4),
            round(swirr_base, 4),
            round(min(0.60, swirr_base + 0.04), 4),
            swirr_src,
            {"swirr": max(0.03, swirr_base - 0.04)},
            {"swirr": min(0.60, swirr_base + 0.04)},
        ),
    ]

    base_kwargs = {
        "rw": rw_base,
        "m": m_base,
        "n_exp": n_base,
        "rho_ma": rho_ma_base,
        "fwl_pos": fwl_base_pos,
        "k_mult": 1.0,
        "swirr": swirr_base,
    }
    base_hcpv, base_kh = _compute_well_hcpv_with_overrides(
        ctx,
        rw_base=rw_base,
        m_base=m_base,
        n_base=n_base,
        rho_ma_base=rho_ma_base,
        fwl_base_pos=fwl_base_pos,
        swirr_base=swirr_base,
        delta_g=delta_g,
        **base_kwargs,
    )

    matrix_rows: List[Dict[str, Any]] = []
    for p_name, p_unit, p_low, p_base, p_high, p_src, kw_lo, kw_hi in param_specs:
        h_lo, kh_lo = _compute_well_hcpv_with_overrides(
            ctx,
            rw_base=rw_base,
            m_base=m_base,
            n_base=n_base,
            rho_ma_base=rho_ma_base,
            fwl_base_pos=fwl_base_pos,
            swirr_base=swirr_base,
            delta_g=delta_g,
            **{**base_kwargs, **kw_lo},
        )
        h_hi, kh_hi = _compute_well_hcpv_with_overrides(
            ctx,
            rw_base=rw_base,
            m_base=m_base,
            n_base=n_base,
            rho_ma_base=rho_ma_base,
            fwl_base_pos=fwl_base_pos,
            swirr_base=swirr_base,
            delta_g=delta_g,
            **{**base_kwargs, **kw_hi},
        )
        if base_hcpv > 1e-6:
            d_lo_pct = round(100.0 * (h_lo - base_hcpv) / base_hcpv, 2)
            d_hi_pct = round(100.0 * (h_hi - base_hcpv) / base_hcpv, 2)
        else:
            d_lo_pct, d_hi_pct = 0.0, 0.0
        swing = round(abs(d_hi_pct - d_lo_pct), 2)

        if base_kh > 1e-6:
            dkh_lo = round(100.0 * (kh_lo - base_kh) / base_kh, 2)
            dkh_hi = round(100.0 * (kh_hi - base_kh) / base_kh, 2)
        else:
            dkh_lo, dkh_hi = 0.0, 0.0

        matrix_rows.append(
            {
                "PARAMETER": p_name,
                "UNIT": p_unit,
                "LOW_P10": p_low,
                "BASE_P50": p_base,
                "HIGH_P90": p_high,
                "BASIS_SOURCE": p_src,
                "DELTA_HCPV_LOW_PCT": d_lo_pct,
                "DELTA_HCPV_HIGH_PCT": d_hi_pct,
                "SWING_PCT": swing,
                "DELTA_KH_LOW_PCT": dkh_lo,
                "DELTA_KH_HIGH_PCT": dkh_hi,
            }
        )

    matrix_df = pd.DataFrame(matrix_rows)
    if not matrix_df.empty:
        matrix_df = matrix_df.sort_values("SWING_PCT", ascending=False).reset_index(drop=True)
        matrix_df.insert(0, "TORNADO_RANK", np.arange(1, len(matrix_df) + 1))

    # Build Low / Base / High Scenario Table combining top parameter swings + available P10/P50/P90 curves
    low_case_hcpv, low_case_kh = _compute_well_hcpv_with_overrides(
        ctx,
        rw_base=rw_base,
        m_base=m_base,
        n_base=n_base,
        rho_ma_base=rho_ma_base,
        fwl_base_pos=fwl_base_pos,
        swirr_base=swirr_base,
        delta_g=delta_g,
        rw=rw_base * 1.20,
        m=m_base + 0.15,
        n_exp=n_base + 0.20,
        rho_ma=rho_ma_base - 0.03,
        fwl_pos=fwl_low_pos,
        k_mult=0.50,
        swirr=min(0.60, swirr_base + 0.04),
    )
    high_case_hcpv, high_case_kh = _compute_well_hcpv_with_overrides(
        ctx,
        rw_base=rw_base,
        m_base=m_base,
        n_base=n_base,
        rho_ma_base=rho_ma_base,
        fwl_base_pos=fwl_base_pos,
        swirr_base=swirr_base,
        delta_g=delta_g,
        rw=rw_base * 0.80,
        m=max(1.4, m_base - 0.15),
        n_exp=max(1.4, n_base - 0.20),
        rho_ma=rho_ma_base + 0.03,
        fwl_pos=fwl_high_pos,
        k_mult=2.00,
        swirr=max(0.03, swirr_base - 0.04),
    )

    scenarios_df = pd.DataFrame(
        [
            {
                "SCENARIO": "LOW (P10 / Pessimistic)",
                "RW_OHM_M": round(rw_base * 1.20, 4),
                "M_EXP": round(m_base + 0.15, 3),
                "N_EXP": round(n_base + 0.20, 3),
                "RHO_MA_GCC": round(rho_ma_base - 0.03, 3),
                "FWL_TVDSS": round(fwl_low_pos * sign, 2),
                "K_MULTIPLIER": 0.50,
                "SWIRR": round(min(0.60, swirr_base + 0.04), 4),
                "TOTAL_HCPV_THICKNESS": round(low_case_hcpv, 4),
                "TOTAL_KH": round(low_case_kh, 2),
                "DEPTH_UOM": ctx.units.depth_unit,
                "KH_UOM": ctx.units.kh_unit,
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
            },
            {
                "SCENARIO": "BASE (P50 / Reference)",
                "RW_OHM_M": round(rw_base, 4),
                "M_EXP": round(m_base, 3),
                "N_EXP": round(n_base, 3),
                "RHO_MA_GCC": round(rho_ma_base, 3),
                "FWL_TVDSS": round(fwl_base_pos * sign, 2),
                "K_MULTIPLIER": 1.00,
                "SWIRR": round(swirr_base, 4),
                "TOTAL_HCPV_THICKNESS": round(base_hcpv, 4),
                "TOTAL_KH": round(base_kh, 2),
                "DEPTH_UOM": ctx.units.depth_unit,
                "KH_UOM": ctx.units.kh_unit,
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
            },
            {
                "SCENARIO": "HIGH (P90 / Optimistic)",
                "RW_OHM_M": round(rw_base * 0.80, 4),
                "M_EXP": round(max(1.4, m_base - 0.15), 3),
                "N_EXP": round(max(1.4, n_base - 0.20), 3),
                "RHO_MA_GCC": round(rho_ma_base + 0.03, 3),
                "FWL_TVDSS": round(fwl_high_pos * sign, 2),
                "K_MULTIPLIER": 2.00,
                "SWIRR": round(max(0.03, swirr_base - 0.04), 4),
                "TOTAL_HCPV_THICKNESS": round(high_case_hcpv, 4),
                "TOTAL_KH": round(high_case_kh, 2),
                "DEPTH_UOM": ctx.units.depth_unit,
                "KH_UOM": ctx.units.kh_unit,
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
            },
        ]
    )

    tornado_png = (
        _render_tornado_png(matrix_df, ctx.project_name)
        if ctx.options.include_qc_plots
        else None
    )

    return UncertaintyDeliverablesBundle(
        matrix_df=matrix_df,
        scenarios_df=scenarios_df,
        tornado_png=tornado_png,
        base_hcpv=round(base_hcpv, 4),
    )
