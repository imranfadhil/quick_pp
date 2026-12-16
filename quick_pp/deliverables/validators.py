"""Pre-Flight Subsurface Gate Validators & 4-Stage Static-to-Dynamic STOIIP Reconciliation.

Implements senior petrophysicist handover checks:
- GATE-01: Porosity/Saturation Basis Contract (`PHIE`/`SWE` vs `PHIT`/`SWT`) & SCAL reconciliation
- GATE-02: Water-Leg `NTG_RES` protection (confirms no `Sw` cutoff leaked into grid `NTG`)
- GATE-03: Simulator rock-fluid table monotonicity & endpoint checks (`SWOF`, `SGOF`)
- GATE-04: Calibration provenance disclosure (flags uncalibrated fallback `Pc`/`RelPerm`/`ROCK`)
- GATE-05: `ROCK_FLAG -> SATNUM` coverage & region-count hygiene (3-6 `SATNUM`s recommended)
- GATE-06: `EQUIL` pressure/contact sanity & structural `TVD`/`TVDSS` completeness
- GATE-07: Well-to-Grid upscaling bias gate (3-5 s.u. Sw inflation / thin-bed porosity drift)
- GATE-08: 4-Stage Static-vs-Dynamic STOIIP Reconciliation (2% warn / 5% fail), decomposing
  discrepancies into (a) Log-vs-SHF, (b) Grid Cell Thickness, and (c) `SATNUM` Lumping & Entry Pressure ($P_d$).
- GATE-09: Interpretation freshness (missing computed curves, unsaved parameter edits)
- GATE-10: Export scope (project-level deliverables built from a subset of wells)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from quick_pp.deliverables.context import DeliverablesContext
from quick_pp.deliverables.dynamic_model import DynamicDeliverablesBundle
from quick_pp.deliverables.static_model import StaticDeliverablesBundle


@dataclass
class GateCheck:
    """Single pre-flight handover gate check outcome."""

    code: str
    category: str
    status: str  # "PASS" | "WARN" | "FAIL"
    message: str
    mitigation: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "category": self.category,
            "status": self.status,
            "message": self.message,
            "mitigation": self.mitigation,
            "metrics": self.metrics,
        }


@dataclass
class ValidationReport:
    """Complete pre-flight QA/QC report and 4-stage Static-to-Dynamic reconciliation table."""

    checks: List[GateCheck]
    reconciliation_df: pd.DataFrame
    overall_status: str  # "PASS" | "WARN" | "FAIL"

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "GATE_CODE": c.code,
                    "CATEGORY": c.category,
                    "STATUS": c.status,
                    "MESSAGE": c.message,
                    "MITIGATION": c.mitigation,
                }
                for c in self.checks
            ]
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "pass_count": sum(1 for c in self.checks if c.status == "PASS"),
            "warn_count": sum(1 for c in self.checks if c.status == "WARN"),
            "fail_count": sum(1 for c in self.checks if c.status == "FAIL"),
            "checks": [c.to_dict() for c in self.checks],
            "reconciliation_rows": self.reconciliation_df.replace(
                {np.nan: None}
            ).to_dict(orient="records")
            if not self.reconciliation_df.empty
            else [],
        }


def _eval_shf_sw_for_samples(
    hafwl_target: np.ndarray,
    phi: np.ndarray,
    perm: np.ndarray,
    rt_arr: np.ndarray,
    satnum_arr: np.ndarray,
    delta_g_target: np.ndarray,
    ift_cos_ow: float,
    jfunc_const: float,
    shf_lookup: Dict[int, Dict[str, float]],
    jfunc_by_satnum: Dict[int, pd.DataFrame],
) -> np.ndarray:
    """Evaluate Leverett-J SHF water saturation for sample arrays above FWL.

    Supports both parameter conventions based on the sign of ``b``:
    - ``b > 0`` (standard ``quick_pp`` convention): ``J = a * Swn^(-b)`` => ``Swn = (a / J)^(1 / b)``.
    - ``b < 0`` (inverse convention): ``Swn = a * J^b``.

    For rock types without a calibrated SHF entry in ``shf_lookup``, evaluates consistently
    using that sample's assigned ``SATNUM`` dimensionless ``JFUNC`` curve.
    """
    sw_out = np.ones(len(hafwl_target), dtype=float)
    above = (
        np.isfinite(hafwl_target)
        & (hafwl_target > 0)
        & np.isfinite(phi)
        & (phi > 1e-4)
        & np.isfinite(perm)
        & (perm > 1e-6)
    )
    if not np.any(above):
        return sw_out

    pc = np.maximum(delta_g_target * hafwl_target, 0.0)
    j_vals = (
        jfunc_const
        * (pc / max(ift_cos_ow, 1e-6))
        * np.sqrt(np.maximum(perm, 1e-6) / np.maximum(phi, 1e-4))
    )

    fallback_idx: List[int] = []
    for i in np.flatnonzero(above):
        rt_i = int(round(rt_arr[i])) if np.isfinite(rt_arr[i]) else 1
        params = shf_lookup.get(rt_i)
        if not params:
            fallback_idx.append(int(i))
            continue
        a_v = max(float(params["a"]), 1e-8)
        b_v = float(params["b"])
        sw_min = float(params["sw_min"])
        j_i = max(float(j_vals[i]), 1e-8)
        if abs(b_v) < 1e-8:
            swn = 1.0
        elif b_v > 0.0:
            # Standard quick_pp convention: J = a * Swn^(-b) => Swn = (a / J)^(1 / b)
            swn = float(np.clip((a_v / j_i) ** (1.0 / b_v), 0.0, 1.0))
        else:
            # External inverse convention: Swn = a * J^b (b < 0)
            swn = float(np.clip(a_v * (j_i**b_v), 0.0, 1.0))
        sw_out[i] = float(np.clip(sw_min + (1.0 - sw_min) * swn, sw_min, 1.0))

    if fallback_idx and jfunc_by_satnum:
        idx_arr = np.asarray(fallback_idx, dtype=int)
        sw_out[idx_arr] = _lookup_sw_from_jfunc_table(
            j_vals[idx_arr], satnum_arr[idx_arr], jfunc_by_satnum
        )
    return sw_out


def _lookup_sw_from_pc_table(
    pc_arr: np.ndarray,
    satnum_arr: np.ndarray,
    swof_by_satnum: Dict[int, pd.DataFrame],
) -> np.ndarray:
    """Invert drainage `SWOF` Pc(Sw) table to get dynamic simulator initialized `Sw(Pc)`."""
    sw_out = np.ones(len(pc_arr), dtype=float)
    for sn, df in swof_by_satnum.items():
        if df.empty:
            continue
        m = (satnum_arr == sn) & np.isfinite(pc_arr)
        if not np.any(m):
            continue
        # PCOW decreases as SW increases -> sort ascending by PCOW for np.interp
        pc_tab = df["PCOW"].to_numpy(dtype=float)
        sw_tab = df["SW"].to_numpy(dtype=float)
        ord_idx = np.argsort(pc_tab, kind="mergesort")
        pc_asc = pc_tab[ord_idx]
        sw_asc = sw_tab[ord_idx]
        # For pc <= min(pc_tab) -> Sw=1.0; for pc >= max(pc_tab) -> Sw=Swl
        sw_interp = np.interp(
            pc_arr[m], pc_asc, sw_asc, left=float(sw_tab[-1]), right=float(sw_tab[0])
        )
        sw_out[m] = np.where(
            pc_arr[m] <= 0.0, 1.0, np.clip(sw_interp, float(sw_tab[0]), 1.0)
        )
    return sw_out


def _lookup_sw_from_jfunc_table(
    j_arr: np.ndarray,
    satnum_arr: np.ndarray,
    jfunc_by_satnum: Dict[int, pd.DataFrame],
) -> np.ndarray:
    """Invert dimensionless `JFUNC` J(Sw) table to get J-function initialized `Sw(J)`."""
    sw_out = np.ones(len(j_arr), dtype=float)
    for sn, df in jfunc_by_satnum.items():
        if df.empty:
            continue
        m = (satnum_arr == sn) & np.isfinite(j_arr)
        if not np.any(m):
            continue
        j_tab = df["J"].to_numpy(dtype=float)
        sw_tab = df["SW"].to_numpy(dtype=float)
        ord_idx = np.argsort(j_tab, kind="mergesort")
        j_asc = j_tab[ord_idx]
        sw_asc = sw_tab[ord_idx]
        sw_interp = np.interp(
            j_arr[m], j_asc, sw_asc, left=float(sw_tab[-1]), right=float(sw_tab[0])
        )
        sw_out[m] = np.where(
            j_arr[m] <= 0.0, 1.0, np.clip(sw_interp, float(sw_tab[0]), 1.0)
        )
    return sw_out


def compute_static_dynamic_reconciliation(
    ctx: DeliverablesContext,
    static_bundle: StaticDeliverablesBundle,
    dynamic_bundle: DynamicDeliverablesBundle,
) -> pd.DataFrame:
    """4-Stage Static-vs-Dynamic STOIIP (HCPV) Reconciliation decomposing root causes.

    Stages evaluated above FWL per well:
      1. `HCPV_LOG`: Fine CPI log `Sw`
      2. `HCPV_SHF_FINE`: Fine Static SHF (unlumped `RT`, fine `TVDSS`)
      3. `HCPV_SHF_BLOCKED`: Blocked Static SHF (coarse cell-midpoint `TVDSS`) -> isolates **cell thickness** bias
      4. `HCPV_DYNAMIC_SWOF`: Dynamic `SWOF` Pc lookup on blocked cells -> isolates **`SATNUM` lumping & $P_d$** bias
      (Plus `HCPV_DYNAMIC_JFUNC`: Dynamic `JFUNC` lookup on blocked cells to show lumping reduction.)
    """
    # Build compartment-aware FWL (positive-down in target depth_unit) & delta_g lookup per zone
    sign = -1.0 if ctx.units.tvdss_sign == "negative_down" else 1.0
    default_fwl_pos: Optional[float] = None
    default_delta_g = 0.113 if ctx.units.gradient_unit == "psi/ft" else 0.0256
    ift_cos_ow = float(getattr(dynamic_bundle, "ift_cos_ow", 26.0) or 26.0)

    zone_equil_map: Dict[str, Tuple[Optional[float], float]] = {}
    if not dynamic_bundle.equil_df.empty:
        for idx_eq, erow in dynamic_bundle.equil_df.iterrows():
            eq_fwl = (
                float(erow["FWL_TVDSS"]) * sign
                if pd.notna(erow.get("FWL_TVDSS"))
                else None
            )
            gw = (
                float(erow["WATER_GRADIENT"])
                if pd.notna(erow.get("WATER_GRADIENT"))
                else None
            )
            go = (
                float(erow["OIL_GRADIENT"])
                if pd.notna(erow.get("OIL_GRADIENT"))
                else None
            )
            gg = (
                float(erow["GAS_GRADIENT"])
                if pd.notna(erow.get("GAS_GRADIENT"))
                else None
            )
            eq_dg = (
                (gw - go)
                if (gw is not None and go is not None and gw > go)
                else (gw - gg)
                if (gw is not None and gg is not None and gw > gg)
                else default_delta_g
            )
            if idx_eq == 0:
                default_fwl_pos = eq_fwl
                default_delta_g = eq_dg
            comp_k = str(erow.get("COMPARTMENT") or "").strip().upper()
            if comp_k and comp_k != "ALL":
                zone_equil_map[comp_k] = (eq_fwl, eq_dg)
            zones_str = str(erow.get("ZONES") or "")
            for z_tok in zones_str.split(","):
                zk = z_tok.strip().upper()
                if zk and zk != "ALL":
                    zone_equil_map[zk] = (eq_fwl, eq_dg)

    # Supplement with SHF per-zone FWL overrides if any zone wasn't explicitly in EQUIL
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
        try:
            zv_m = float(zv_raw)
        except (TypeError, ValueError):
            continue
        if zk and zk not in zone_equil_map and np.isfinite(zv_m):
            zv_target = float(ctx.units.convert_depth(zv_m, source_uom="m") or zv_m)
            zone_equil_map[zk] = (zv_target, default_delta_g)

    def _resolve_compartment_arrays(
        n_rows: int,
        zone_series: Optional[pd.Series],
        fallback_fwl: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        fwl_arr = np.full(n_rows, fallback_fwl, dtype=float)
        dg_arr = np.full(n_rows, default_delta_g, dtype=float)
        if zone_series is None or not zone_equil_map:
            return fwl_arr, dg_arr
        z_upper = zone_series.astype(str).str.strip().str.upper().to_numpy()
        for zk, (z_fwl, z_dg) in zone_equil_map.items():
            m_z = z_upper == zk
            if np.any(m_z):
                if z_fwl is not None and np.isfinite(z_fwl):
                    fwl_arr[m_z] = z_fwl
                dg_arr[m_z] = z_dg
        return fwl_arr, dg_arr

    shf_lookup: Dict[int, Dict[str, float]] = {}
    if not static_bundle.shf_table_df.empty:
        if "IFT_COS_THETA" in static_bundle.shf_table_df.columns:
            v_ift = static_bundle.shf_table_df["IFT_COS_THETA"].dropna()
            if not v_ift.empty:
                ift_cos_ow = max(float(v_ift.iloc[0]), 1.0)
        for _, srow in static_bundle.shf_table_df.iterrows():
            if pd.notna(srow.get("A")) and pd.notna(srow.get("B")):
                entry = {
                    "a": float(srow["A"]),
                    "b": float(srow["B"]),
                    "sw_min": float(srow["SW_MIN"])
                    if pd.notna(srow.get("SW_MIN"))
                    else 0.05,
                }
                try:
                    rt_k = int(float(srow["ROCK_TYPE"]))
                    if rt_k not in shf_lookup:
                        shf_lookup[rt_k] = entry
                except (TypeError, ValueError):
                    pass

    # Minimum hydrocarbon column thickness (0.05 ft or ~0.015 m) below which relative % is noise
    min_hcpv_col = 0.05 if ctx.units.depth_unit == "ft" else 0.015

    rows: List[Dict[str, Any]] = []
    for w in ctx.wells:
        if w.df.empty or not w.poro_col or not w.sw_col or not w.perm_col:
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

        # Sample TVT thickness in target depth unit
        dz = np.abs(np.diff(tvd))
        step = float(np.median(dz[dz > 0])) if np.any(dz > 0) else 0.5
        h_fine = np.empty_like(tvd)
        h_fine[0] = dz[0] if len(dz) > 0 and dz[0] > 0 else step
        if len(dz) > 0:
            h_fine[1:] = np.where(dz > 0, dz, step)
        h_fine = h_fine * scale

        phi_f = pd.to_numeric(df[w.poro_col], errors="coerce").to_numpy(dtype=float)
        sw_f = pd.to_numeric(df[w.sw_col], errors="coerce").to_numpy(dtype=float)
        k_f = pd.to_numeric(df[w.perm_col], errors="coerce").to_numpy(dtype=float)
        rt_f = (
            pd.to_numeric(df[w.rock_flag_col], errors="coerce").to_numpy(dtype=float)
            if w.rock_flag_col and w.rock_flag_col in df.columns
            else np.ones(len(df), dtype=float)
        )
        sn_f = (
            pd.to_numeric(df["SATNUM"], errors="coerce")
            .fillna(1)
            .astype(int)
            .to_numpy()
            if "SATNUM" in df.columns
            else np.ones(len(df), dtype=int)
        )

        w_fwl_def = (
            default_fwl_pos
            if default_fwl_pos is not None
            else float(np.nanmax(tvdss_pos))
        )
        fwl_f, dg_f = _resolve_compartment_arrays(
            len(df), df["ZONES"] if "ZONES" in df.columns else None, w_fwl_def
        )
        hafwl_f = fwl_f - tvdss_pos
        above_f = (
            np.isfinite(hafwl_f) & (hafwl_f > 0) & np.isfinite(phi_f) & (phi_f > 0)
        )

        # Stage 1: Fine Log Sw HCPV
        m_log = above_f & np.isfinite(sw_f)
        hcpv_log = float(
            np.sum(
                phi_f[m_log] * (1.0 - np.clip(sw_f[m_log], 0.0, 1.0)) * h_fine[m_log]
            )
        )

        # Stage 2: Fine Static SHF HCPV (calibrated SHF per RT; fallback RTs use their own SATNUM JFUNC)
        sw_shf_f = _eval_shf_sw_for_samples(
            hafwl_f,
            phi_f,
            k_f,
            rt_f,
            sn_f,
            dg_f,
            ift_cos_ow,
            ctx.units.jfunc_const,
            shf_lookup,
            dynamic_bundle.jfunc_by_satnum,
        )
        m_shf_f = above_f & np.isfinite(sw_shf_f)
        hcpv_shf_fine = float(
            np.sum(phi_f[m_shf_f] * (1.0 - sw_shf_f[m_shf_f]) * h_fine[m_shf_f])
        )

        # Stages 3 & 4 on Blocked Cells (if available, else fall back to fine grid)
        blk = static_bundle.blocked_by_well.get(w.name)
        if (
            blk is not None
            and not blk.empty
            and w.poro_col in blk.columns
            and w.perm_col in blk.columns
        ):
            b_phi = pd.to_numeric(blk[w.poro_col], errors="coerce").to_numpy(
                dtype=float
            )
            b_k = pd.to_numeric(blk[w.perm_col], errors="coerce").to_numpy(dtype=float)
            b_h = (
                pd.to_numeric(blk["GROSS"], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
                * scale
            )
            # Convert MD cell thickness to TVT proportion if TVD exists
            if "TVD" in blk.columns and blk["TVD"].notna().sum() >= 2:
                b_tvd = pd.to_numeric(blk["TVD"], errors="coerce").to_numpy(dtype=float)
                tvd_span_ratio = float(
                    (np.nanmax(tvd) - np.nanmin(tvd))
                    / max(np.nanmax(depths) - np.nanmin(depths), 1e-6)
                )
                b_h = b_h * np.clip(tvd_span_ratio, 0.05, 1.0)
                b_tvdss_pos = (
                    pd.to_numeric(blk["TVDSS"], errors="coerce").to_numpy(dtype=float)
                    * scale
                    if "TVDSS" in blk.columns and blk["TVDSS"].notna().any()
                    else (b_tvd - w.datum_elevation) * scale
                )
            else:
                b_mid = pd.to_numeric(blk["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                b_tvdss_pos = (b_mid - w.datum_elevation) * scale

            b_rt = (
                pd.to_numeric(blk["ROCK_FLAG"], errors="coerce")
                .fillna(1)
                .to_numpy(dtype=float)
                if "ROCK_FLAG" in blk.columns
                else np.ones(len(blk), dtype=float)
            )
            b_sn = np.array(
                [
                    dynamic_bundle.satnum_map.get(int(round(r)), 1)
                    if np.isfinite(r) and int(round(r)) > 0
                    else 1
                    for r in b_rt
                ],
                dtype=int,
            )
            b_zones = blk["ZONES"] if "ZONES" in blk.columns else None
        else:
            b_phi, b_k, b_h, b_tvdss_pos, b_rt, b_sn = (
                phi_f,
                k_f,
                h_fine,
                tvdss_pos,
                rt_f,
                sn_f,
            )
            b_zones = df["ZONES"] if "ZONES" in df.columns else None

        fwl_b, dg_b = _resolve_compartment_arrays(len(b_phi), b_zones, w_fwl_def)
        hafwl_b = fwl_b - b_tvdss_pos
        above_b = (
            np.isfinite(hafwl_b) & (hafwl_b > 0) & np.isfinite(b_phi) & (b_phi > 0)
        )
        pc_b = np.maximum(dg_b * hafwl_b, 0.0)
        j_b = (
            ctx.units.jfunc_const
            * (pc_b / max(ift_cos_ow, 1e-6))
            * np.sqrt(np.maximum(b_k, 1e-6) / np.maximum(b_phi, 1e-4))
        )

        # Stage 3: Blocked Static SHF HCPV
        sw_shf_b = _eval_shf_sw_for_samples(
            hafwl_b,
            b_phi,
            b_k,
            b_rt,
            b_sn,
            dg_b,
            ift_cos_ow,
            ctx.units.jfunc_const,
            shf_lookup,
            dynamic_bundle.jfunc_by_satnum,
        )
        m_shf_b = above_b & np.isfinite(sw_shf_b)
        hcpv_shf_blk = float(
            np.sum(b_phi[m_shf_b] * (1.0 - sw_shf_b[m_shf_b]) * b_h[m_shf_b])
        )

        # Stage 4a: Dynamic SWOF Pc lookup (captures SATNUM lumping + entry pressure Pd)
        sw_dyn_swof = _lookup_sw_from_pc_table(
            pc_b, b_sn, dynamic_bundle.swof_by_satnum
        )
        m_dyn = above_b & np.isfinite(sw_dyn_swof)
        hcpv_dyn_swof = float(
            np.sum(b_phi[m_dyn] * (1.0 - sw_dyn_swof[m_dyn]) * b_h[m_dyn])
        )

        # Stage 4b: Dynamic JFUNC lookup (uses cell phi, k)
        sw_dyn_j = _lookup_sw_from_jfunc_table(
            j_b, b_sn, dynamic_bundle.jfunc_by_satnum
        )
        hcpv_dyn_jfunc = float(
            np.sum(b_phi[m_dyn] * (1.0 - sw_dyn_j[m_dyn]) * b_h[m_dyn])
        )

        def _pct_diff(a_val: float, ref_val: float) -> Optional[float]:
            if ref_val < min_hcpv_col and a_val < min_hcpv_col:
                return 0.0
            if ref_val < min_hcpv_col:
                return None
            return round(100.0 * (a_val - ref_val) / ref_val, 2)

        d_log_vs_shf = _pct_diff(hcpv_shf_fine, hcpv_log)
        d_cell_thick = _pct_diff(hcpv_shf_blk, hcpv_shf_fine)
        d_satnum_pd = _pct_diff(hcpv_dyn_swof, hcpv_shf_blk)
        d_static_vs_dyn_swof = _pct_diff(hcpv_dyn_swof, hcpv_shf_fine)
        d_static_vs_dyn_jfunc = _pct_diff(hcpv_dyn_jfunc, hcpv_shf_fine)

        negligible_col = hcpv_shf_fine < min_hcpv_col and hcpv_dyn_swof < min_hcpv_col
        if negligible_col:
            status = "PASS"
            abs_err = 0.0
        elif d_static_vs_dyn_swof is None:
            # Static SHF is near-zero while Dynamic SWOF is non-trivial (e.g. entry pressure / FWL mismatch)
            status = "FAIL"
            abs_err = 100.0
        else:
            abs_err = abs(d_static_vs_dyn_swof)
            status = "FAIL" if abs_err > 5.0 else "WARN" if abs_err >= 2.0 else "PASS"

        causes: List[str] = []
        if negligible_col:
            causes.append(
                f"Negligible hydrocarbon column above FWL (<{min_hcpv_col} {ctx.units.depth_unit})"
            )
        else:
            if d_cell_thick is not None and abs(d_cell_thick) >= 2.0:
                causes.append(f"Grid cell thickness ({d_cell_thick:+.1f}%)")
            if d_satnum_pd is not None and abs(d_satnum_pd) >= 2.0:
                causes.append(f"SATNUM lumping / Pd ({d_satnum_pd:+.1f}%)")
            if d_log_vs_shf is not None and abs(d_log_vs_shf) >= 5.0:
                causes.append(f"Log-vs-SHF offset ({d_log_vs_shf:+.1f}%)")
            if d_static_vs_dyn_swof is None:
                causes.append(
                    f"Near-zero Static SHF HCPV ({hcpv_shf_fine:.3f}) vs Dynamic SWOF ({hcpv_dyn_swof:.3f} {ctx.units.depth_unit})"
                )
            if (
                status != "PASS"
                and d_static_vs_dyn_jfunc is not None
                and abs(d_static_vs_dyn_jfunc) < abs_err
            ):
                causes.append(f"JFUNC reduces error to {d_static_vs_dyn_jfunc:+.1f}%")

        rows.append(
            {
                "WELL_NAME": w.name,
                "HCPV_LOG": round(hcpv_log, 4),
                "HCPV_SHF_FINE": round(hcpv_shf_fine, 4),
                "HCPV_SHF_BLOCKED": round(hcpv_shf_blk, 4),
                "HCPV_DYNAMIC_SWOF": round(hcpv_dyn_swof, 4),
                "HCPV_DYNAMIC_JFUNC": round(hcpv_dyn_jfunc, 4),
                "DELTA_LOG_TO_SHF_PCT": d_log_vs_shf,
                "DELTA_CELL_THICKNESS_PCT": d_cell_thick,
                "DELTA_SATNUM_LUMPING_PD_PCT": d_satnum_pd,
                "DELTA_STATIC_VS_SWOF_PCT": d_static_vs_dyn_swof,
                "DELTA_STATIC_VS_JFUNC_PCT": d_static_vs_dyn_jfunc,
                "DEPTH_UOM": ctx.units.depth_unit,
                "STATUS": status,
                "ROOT_CAUSE_DIAGNOSIS": "; ".join(causes)
                if causes
                else "Reconciled within 2% gate",
            }
        )

    return pd.DataFrame(rows)


def _parse_eclipse_tables(deck_text: str, keyword: str) -> List[List[List[float]]]:
    """Extract numeric row tables under an Eclipse/CMG keyword (``SWOF`` or ``SGOF``).

    Strips ``--`` comments and splits tables on ``/``. Each returned table is a list
    of float rows; a table terminator ``/`` with zero rows is preserved so empty
    tables are flagged.
    """
    lines = deck_text.splitlines()
    in_kw = False
    tables: List[List[List[float]]] = []
    cur_rows: List[List[float]] = []
    kw_up = keyword.strip().upper()
    kw_pattern = re.compile(r"^[A-Z][A-Z0-9_]{1,15}$")

    for raw_line in lines:
        line = raw_line.split("--", 1)[0].strip()
        if not line:
            continue
        first_tok = line.split()[0].upper()
        if not in_kw:
            if first_tok == kw_up:
                in_kw = True
                cur_rows = []
            continue

        # A new Eclipse keyword ends the current keyword block
        if kw_pattern.match(first_tok) and first_tok != kw_up:
            if cur_rows:
                tables.append(cur_rows)
                cur_rows = []
            in_kw = False
            continue

        # Handle one or more '/' terminators on a line
        parts = line.split("/")
        for idx, part in enumerate(parts):
            toks = part.strip().split()
            if toks:
                try:
                    row = [float(t) for t in toks]
                    cur_rows.append(row)
                except ValueError:
                    # Non-numeric token ends keyword block
                    in_kw = False
                    break
            if idx < len(parts) - 1:
                # Encountered '/'
                if cur_rows:
                    tables.append(cur_rows)
                    cur_rows = []
                else:
                    # Standalone '/' after previous table closes the keyword
                    in_kw = False
                    break
    if in_kw and cur_rows:
        tables.append(cur_rows)
    return tables


def validate_simulator_deck_ascii(
    deck_text: str,
    *,
    eps_monotone: float = 1e-12,
    stone_tol: float = 1e-3,
) -> GateCheck:
    """Post-formatting ASCII Simulator Deck Compiler Gate for Eclipse/CMG keywords.

    Validates rendered ASCII ``SWOF``, ``SGOF``, and ``JFUNC`` blocks *after* text
    formatting so rounding collisions (e.g., two adjacent rows rounding to identical
    4-decimal ``Sw``) are caught prior to simulator ingestion.

    Checks:
      - ``SWOF``: strict monotonic increasing ``Sw`` in ``[0, 1]``, ``Swc + Sor < 1``,
        ``krw(Swc) == 0``, ``krow(Sw_max) == 0``, non-decreasing ``krw``, non-increasing
        ``krow`` and ``Pcow``, ``0 <= kr <= 1``.
      - ``SGOF``: strict monotonic increasing ``Sg`` starting at ``0``, non-decreasing
        ``krg`` and ``Pcog``, non-increasing ``krog``, ``0 <= kr <= 1``.
      - Stone I/II 3-phase consistency (when both ``SWOF`` and ``SGOF`` are present):
        ``|krow(Swc) - krog(Sg=0)| <= stone_tol`` and ``Swc + Sg_max <= 1 + 1e-4``.
      - ``JFUNC``: valid phase flag (``WATER``/``OIL``/``GAS``/``BOTH``) and positive IFT.
    """
    errors: List[str] = []
    warnings_list: List[str] = []

    swof_tables = _parse_eclipse_tables(deck_text, "SWOF")
    sgof_tables = _parse_eclipse_tables(deck_text, "SGOF")

    # Validate SWOF tables
    for t_idx, rows in enumerate(swof_tables, start=1):
        if len(rows) < 2:
            errors.append(f"SWOF table {t_idx}: fewer than 2 rows ({len(rows)}).")
            continue
        bad_cols = [r_i + 1 for r_i, r in enumerate(rows) if len(r) < 4]
        if bad_cols:
            errors.append(
                f"SWOF table {t_idx}: rows {bad_cols[:5]} have fewer than 4 columns (Sw krw krow Pcow)."
            )
            continue
        arr = np.asarray([r[:4] for r in rows], dtype=float)
        sw, krw, krow, pcow = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        if not np.all(np.isfinite(arr)):
            errors.append(f"SWOF table {t_idx}: contains NaN or Inf values.")
            continue
        if np.any(sw < -1e-6) or np.any(sw > 1.0 + 1e-6):
            errors.append(
                f"SWOF table {t_idx}: Sw outside [0, 1] ({sw.min():.4f}..{sw.max():.4f})."
            )
        if np.any(np.diff(sw) <= eps_monotone):
            dup_idx = int(np.where(np.diff(sw) <= eps_monotone)[0][0]) + 1
            errors.append(
                f"SWOF table {t_idx}: Sw is not strictly increasing at row {dup_idx + 1} "
                f"({sw[dup_idx - 1]:.5f} -> {sw[dup_idx]:.5f})."
            )
        if np.any((krw < -1e-6) | (krw > 1.0 + 1e-6)) or np.any(
            (krow < -1e-6) | (krow > 1.0 + 1e-6)
        ):
            errors.append(f"SWOF table {t_idx}: relative permeability outside [0, 1].")
        if np.any(np.diff(krw) < -1e-6):
            errors.append(
                f"SWOF table {t_idx}: krw is not monotonically non-decreasing."
            )
        if np.any(np.diff(krow) > 1e-6):
            errors.append(
                f"SWOF table {t_idx}: krow is not monotonically non-increasing."
            )
        if np.any(np.diff(pcow) > 1e-6):
            errors.append(
                f"SWOF table {t_idx}: Pcow is not monotonically non-increasing."
            )
        if krw[0] > 1e-6:
            errors.append(
                f"SWOF table {t_idx}: krw(Swc={sw[0]:.4f}) = {krw[0]:.4f} must be 0.0."
            )
        if krow[-1] > 1e-6:
            errors.append(
                f"SWOF table {t_idx}: krow(Sw_max={sw[-1]:.4f}) = {krow[-1]:.4f} must be 0.0."
            )
        # Mobile oil span: Swc + Sor < 1.0 (equivalently Sw_at_kro0 > Swc)
        zero_kro = np.where(krow <= 1e-6)[0]
        sw_max_oil = float(sw[zero_kro[0]]) if len(zero_kro) > 0 else float(sw[-1])
        sor = max(0.0, 1.0 - sw_max_oil)
        if float(sw[0]) + sor >= 1.0 - 1e-6:
            errors.append(
                f"SWOF table {t_idx}: Swc ({sw[0]:.4f}) + Sor ({sor:.4f}) >= 1.0 (zero mobile oil span)."
            )

    # Validate SGOF tables
    for t_idx, rows in enumerate(sgof_tables, start=1):
        if len(rows) < 2:
            errors.append(f"SGOF table {t_idx}: fewer than 2 rows ({len(rows)}).")
            continue
        bad_cols = [r_i + 1 for r_i, r in enumerate(rows) if len(r) < 4]
        if bad_cols:
            errors.append(
                f"SGOF table {t_idx}: rows {bad_cols[:5]} have fewer than 4 columns (Sg krg krog Pcog)."
            )
            continue
        arr = np.asarray([r[:4] for r in rows], dtype=float)
        sg, krg, krog, pcog = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        if not np.all(np.isfinite(arr)):
            errors.append(f"SGOF table {t_idx}: contains NaN or Inf values.")
            continue
        if abs(sg[0]) > 1e-6:
            errors.append(
                f"SGOF table {t_idx}: first Sg row must be 0.0 (got {sg[0]:.5f})."
            )
        if np.any(np.diff(sg) <= eps_monotone):
            dup_idx = int(np.where(np.diff(sg) <= eps_monotone)[0][0]) + 1
            errors.append(
                f"SGOF table {t_idx}: Sg is not strictly increasing at row {dup_idx + 1}."
            )
        if np.any((krg < -1e-6) | (krg > 1.0 + 1e-6)) or np.any(
            (krog < -1e-6) | (krog > 1.0 + 1e-6)
        ):
            errors.append(f"SGOF table {t_idx}: relative permeability outside [0, 1].")
        if np.any(np.diff(krg) < -1e-6):
            errors.append(
                f"SGOF table {t_idx}: krg is not monotonically non-decreasing."
            )
        if np.any(np.diff(krog) > 1e-6):
            errors.append(
                f"SGOF table {t_idx}: krog is not monotonically non-increasing."
            )
        if np.any(np.diff(pcog) < -1e-6):
            errors.append(
                f"SGOF table {t_idx}: Pcog is not monotonically non-decreasing."
            )

    # Stone I / II 3-phase endpoint compatibility check across paired SWOF & SGOF tables
    for t_idx in range(min(len(swof_tables), len(sgof_tables))):
        sw_rows = swof_tables[t_idx]
        sg_rows = sgof_tables[t_idx]
        if (
            len(sw_rows) >= 2
            and len(sg_rows) >= 2
            and len(sw_rows[0]) >= 3
            and len(sg_rows[0]) >= 3
        ):
            swc = float(sw_rows[0][0])
            krow_at_swc = float(sw_rows[0][2])
            sg_max = float(sg_rows[-1][0])
            krog_at_sg0 = float(sg_rows[0][2])
            if abs(krow_at_swc - krog_at_sg0) > stone_tol:
                errors.append(
                    f"SATNUM {t_idx + 1} Stone I/II incompatibility: krow(Swc)={krow_at_swc:.4f} "
                    f"!= krog(Sg=0)={krog_at_sg0:.4f} (tol={stone_tol})."
                )
            if swc + sg_max > 1.0 + 1e-4:
                errors.append(
                    f"SATNUM {t_idx + 1}: Swc ({swc:.4f}) + Sg_max ({sg_max:.4f}) > 1.0."
                )

    # Validate JFUNC keyword line if present
    jfunc_match = re.search(r"(?im)^\s*JFUNC\s*$\n([^\n/]+)/", deck_text)
    jfunc_checked = False
    if jfunc_match:
        jfunc_checked = True
        j_toks = jfunc_match.group(1).split("--", 1)[0].strip().split()
        if not j_toks or j_toks[0].strip("'\"").upper() not in {
            "WATER",
            "OIL",
            "GAS",
            "BOTH",
        }:
            errors.append(
                f"JFUNC: invalid phase flag {j_toks[0] if j_toks else '(empty)'!r}; "
                "expected WATER, OIL, GAS, or BOTH."
            )
        else:
            for num_idx in (1, 2):
                if num_idx < len(j_toks) and j_toks[num_idx] != "1*":
                    try:
                        ift_v = float(j_toks[num_idx])
                        if ift_v <= 0.0:
                            errors.append(
                                f"JFUNC: interfacial tension must be > 0 (got {ift_v})."
                            )
                    except ValueError:
                        errors.append(
                            f"JFUNC: non-numeric IFT token {j_toks[num_idx]!r}."
                        )

    status = "FAIL" if errors else "WARN" if warnings_list else "PASS"
    return GateCheck(
        code="GATE-11",
        category="Simulator Deck ASCII Compiler Gate",
        status=status,
        message=(
            f"Simulator ASCII deck failed compiler validation with {len(errors)} error(s): {errors[0]}"
            if errors
            else (
                f"ASCII simulator deck passed ({len(swof_tables)} SWOF, {len(sgof_tables)} SGOF"
                f"{', JFUNC' if jfunc_checked else ''})."
            )
        ),
        mitigation=(
            "Fix saturation table rounding/monotonicity or Stone I/II endpoints before exporting to Eclipse/CMG."
            if errors
            else ""
        ),
        metrics={
            "swof_tables": len(swof_tables),
            "sgof_tables": len(sgof_tables),
            "jfunc_checked": jfunc_checked,
            "error_count": len(errors),
            "errors": errors,
        },
    )


def _check_interpretation_freshness(ctx: DeliverablesContext) -> GateCheck:
    """GATE-09: warn when exported interpretation may not reflect the current inputs.

    Flags wells with no usable computed porosity/saturation/volume-of-shale curves, and
    wells carrying live parameter or header edits that have not been saved, because the
    exported curves were computed before those edits.
    """
    no_interp: List[str] = []
    unsaved: List[str] = []
    for w in ctx.wells:
        cols = [w.vsh_col, w.poro_col, w.sw_col]
        usable = (
            not w.df.empty
            and all(c and c in w.df.columns for c in cols)
            and all(pd.to_numeric(w.df[c], errors="coerce").notna().any() for c in cols)
        )
        if not usable:
            no_interp.append(w.name)
        if w.has_unsaved_edits:
            unsaved.append(w.name)

    if not no_interp and not unsaved:
        return GateCheck(
            code="GATE-09",
            category="Interpretation Freshness",
            status="PASS",
            message=f"All {len(ctx.wells)} well(s) carry computed Vsh/porosity/Sw curves and no unsaved parameter edits.",
        )

    parts: List[str] = []
    if no_interp:
        parts.append(
            f"{len(no_interp)} well(s) have no usable computed Vsh/porosity/Sw curves "
            f"({', '.join(no_interp[:5])}); deliverables for them rely on raw or fallback data"
        )
    if unsaved:
        parts.append(
            f"{len(unsaved)} well(s) have unsaved parameter/header edits ({', '.join(unsaved[:5])}); "
            "exported curves may predate those edits"
        )
    return GateCheck(
        code="GATE-09",
        category="Interpretation Freshness",
        status="WARN",
        message="; ".join(parts) + ".",
        mitigation="Re-run the petrophysical workflow and save parameters for the listed wells, then re-export. "
        "Raw logs remain valid either way.",
        metrics={"no_interpretation_wells": no_interp, "unsaved_edit_wells": unsaved},
    )


def _check_export_scope(ctx: DeliverablesContext) -> GateCheck:
    """GATE-10: warn when project-level deliverables are built from a subset of wells."""
    opts = ctx.options
    total = opts.project_well_count
    n = len(ctx.wells)
    if str(opts.scope or "").lower() == "wells" and opts.is_project_level_profile():
        return GateCheck(
            code="GATE-10",
            category="Export Scope",
            status="WARN",
            message=(
                f"Project-level deliverables built from {n} of {total or '?'} wells. "
                "Zone summaries, SHF/SATNUM fits, EQUIL and volumes reflect only the selected wells."
            ),
            mitigation="Clear the well selection to export the whole project, or use the "
            "Project Archive / Interpretation package for per-well handoffs.",
            metrics={"selected_wells": n, "project_well_count": total},
        )
    return GateCheck(
        code="GATE-10",
        category="Export Scope",
        status="PASS",
        message=(
            f"Selected-wells export ({n} of {total or '?'} wells)."
            if str(opts.scope or "").lower() == "wells"
            else f"Whole-project export ({n} well(s))."
        ),
        metrics={"selected_wells": n, "project_well_count": total},
    )


def run_preflight_validation(
    ctx: DeliverablesContext,
    static_bundle: StaticDeliverablesBundle,
    dynamic_bundle: DynamicDeliverablesBundle,
) -> ValidationReport:
    """Run all Senior Petrophysicist & Simulator Pre-Flight Gate Checks."""
    checks: List[GateCheck] = []

    # GATE-01: Porosity/Saturation Basis Contract & SCAL Consistency
    missing_basis_wells = [
        w.name
        for w in ctx.wells
        if not w.df.empty
        and (
            ctx.primary_poro_name not in w.df.columns
            or ctx.primary_sw_name not in w.df.columns
        )
    ]
    if dynamic_bundle.scal_basis_status == "WARN_BASIS_CHECK":
        checks.append(
            GateCheck(
                code="GATE-01",
                category="PHIT vs PHIE Contract",
                status="WARN",
                message=f"{ctx.basis_contract_banner} {dynamic_bundle.scal_basis_notes}",
                mitigation="Reconcile lab SCAL Pc/kr saturation basis with dean_stark_cbw_correction or switch contract to EFFECTIVE (PHIE/SWE).",
                metrics={
                    "basis": ctx.poro_sat_basis,
                    "missing_wells": missing_basis_wells,
                },
            )
        )
    elif missing_basis_wells:
        checks.append(
            GateCheck(
                code="GATE-01",
                category="PHIT vs PHIE Contract",
                status="WARN",
                message=f"Contract is {ctx.poro_sat_basis} ({ctx.primary_poro_name}/{ctx.primary_sw_name}), "
                f"but {len(missing_basis_wells)} well(s) used fallback curves: {', '.join(missing_basis_wells[:5])}.",
                mitigation="Compute consistent PHIE/SWE or PHIT/SWT curves across all wells before freezing the model.",
                metrics={
                    "basis": ctx.poro_sat_basis,
                    "missing_wells": missing_basis_wells,
                },
            )
        )
    else:
        checks.append(
            GateCheck(
                code="GATE-01",
                category="PHIT vs PHIE Contract",
                status="PASS",
                message=ctx.basis_contract_banner,
                metrics={"basis": ctx.poro_sat_basis},
            )
        )

    # GATE-02: Water-Leg NTG_RES Protection ("Know What Not to Cut Off")
    wz_df = static_bundle.ressum_well_zone_df
    water_leg_zones = (
        wz_df[(wz_df["NET_PAY_TVT"] <= 0.0) & (wz_df["GROSS_TVT"] > 0.0)]
        if not wz_df.empty and "NET_PAY_TVT" in wz_df.columns
        else pd.DataFrame()
    )
    active_aquifer_zones = (
        water_leg_zones[water_leg_zones["NTG_RES"] > 0.0]
        if not water_leg_zones.empty and "NTG_RES" in water_leg_zones.columns
        else pd.DataFrame()
    )
    # Check blocked logs never zeroed NTG_RES in clean permeable water-leg cells
    blocked_water_zeroed = 0
    for w in ctx.wells:
        blk = static_bundle.blocked_by_well.get(w.name)
        if blk is None or blk.empty or "NTG_RES" not in blk.columns:
            continue
        if (
            w.poro_col in blk.columns
            and w.vsh_col in blk.columns
            and w.sw_col in blk.columns
        ):
            phi_cut = float(w.cutoffs.get("PHIE", w.cutoffs.get("PHIT", 0.08)))
            vsh_cut = float(w.cutoffs.get("VSHALE", 0.40))
            sw_cut = float(w.cutoffs.get("SWE", w.cutoffs.get("SWT", 0.65)))
            perm_cut = float(w.cutoffs.get("PERM", 0.0) or 0.0)
            clean_water_cells = (
                (pd.to_numeric(blk[w.vsh_col], errors="coerce") < vsh_cut)
                & (pd.to_numeric(blk[w.poro_col], errors="coerce") > phi_cut)
                & (pd.to_numeric(blk[w.sw_col], errors="coerce") >= sw_cut)
            )
            if perm_cut > 0.0 and w.perm_col and w.perm_col in blk.columns:
                clean_water_cells = clean_water_cells & (
                    pd.to_numeric(blk[w.perm_col], errors="coerce") >= perm_cut
                )
            zeroed = clean_water_cells & (
                pd.to_numeric(blk["NTG_RES"], errors="coerce") <= 0.0
            )
            if not zeroed.any():
                continue

            # Confirm on fine samples inside each candidate cell (avoids false positives on
            # heterolithic cells whose averages barely pass cutoffs while no single sample passes all 3)
            if (
                not w.df.empty
                and "DEPTH" in w.df.columns
                and "TOP_DEPTH" in blk.columns
                and "BASE_DEPTH" in blk.columns
            ):
                f_d = pd.to_numeric(w.df["DEPTH"], errors="coerce")
                f_vsh = pd.to_numeric(w.df[w.vsh_col], errors="coerce")
                f_phi = pd.to_numeric(w.df[w.poro_col], errors="coerce")
                f_sw = pd.to_numeric(w.df[w.sw_col], errors="coerce")
                f_res = (f_vsh < vsh_cut) & (f_phi > phi_cut) & (f_sw >= sw_cut)
                if perm_cut > 0.0 and w.perm_col and w.perm_col in w.df.columns:
                    f_res = f_res & (
                        pd.to_numeric(w.df[w.perm_col], errors="coerce") >= perm_cut
                    )
                for _, zrow in blk[zeroed].iterrows():
                    top_d = float(zrow["TOP_DEPTH"])
                    bot_d = float(zrow["BASE_DEPTH"])
                    in_cell = (f_d >= top_d) & (f_d <= bot_d) & f_res
                    if in_cell.any():
                        blocked_water_zeroed += 1
            else:
                blocked_water_zeroed += int(zeroed.sum())

    if blocked_water_zeroed > 0:
        checks.append(
            GateCheck(
                code="GATE-02",
                category="Water-Leg NTG Protection",
                status="FAIL",
                message=f"Detected {blocked_water_zeroed} clean water-leg grid cell(s) with NTG_RES = 0 (possible Sw cutoff leakage).",
                mitigation="Ensure grid NTG uses Net Reservoir cutoffs only (Vsh, Phi, Perm) and never applies an Sw cutoff.",
                metrics={"zeroed_water_cells": blocked_water_zeroed},
            )
        )
    else:
        checks.append(
            GateCheck(
                code="GATE-02",
                category="Water-Leg NTG Protection",
                status="PASS",
                message=(
                    f"NTG_RES is cleanly separated from Sw-filtered NTG_PAY "
                    f"({len(active_aquifer_zones)} water-leg zone(s) retain active aquifer NTG_RES > 0)."
                ),
                metrics={"active_aquifer_zones": int(len(active_aquifer_zones))},
            )
        )

    # GATE-03: Simulator Table Monotonicity & Endpoint Checks (SWOF & SGOF)
    sim_errors: List[str] = []
    for sn, df in dynamic_bundle.swof_by_satnum.items():
        if df.empty or len(df) < 3:
            sim_errors.append(f"SWOF SATNUM {sn}: fewer than 3 rows")
            continue
        sw = df["SW"].to_numpy(dtype=float)
        krw = df["KRW"].to_numpy(dtype=float)
        krow = df["KROW"].to_numpy(dtype=float)
        pcow = df["PCOW"].to_numpy(dtype=float)
        if not np.all(np.diff(sw) > 0):
            sim_errors.append(f"SWOF SATNUM {sn}: SW not strictly increasing")
        if sw[-1] < 0.999:
            sim_errors.append(
                f"SWOF SATNUM {sn}: max SW = {sw[-1]:.4f} (must reach 1.0)"
            )
        if np.any(np.diff(krw) < -1e-6):
            sim_errors.append(f"SWOF SATNUM {sn}: KRW decreases with SW")
        if abs(krw[0]) > 1e-6:
            sim_errors.append(f"SWOF SATNUM {sn}: KRW(Swl) = {krw[0]:.4f} != 0")
        if np.any(np.diff(krow) > 1e-6):
            sim_errors.append(f"SWOF SATNUM {sn}: KROW increases with SW")
        if abs(krow[-1]) > 1e-6:
            sim_errors.append(f"SWOF SATNUM {sn}: KROW(Sw=1) = {krow[-1]:.4f} != 0")
        if np.any(np.diff(pcow) > 1e-4) or np.any(pcow < -1e-6):
            sim_errors.append(
                f"SWOF SATNUM {sn}: PCOW not monotonically non-increasing or negative"
            )

    for sn, df in dynamic_bundle.sgof_by_satnum.items():
        if df.empty or len(df) < 3:
            continue
        sg = df["SG"].to_numpy(dtype=float)
        krg = df["KRG"].to_numpy(dtype=float)
        krog = df["KROG"].to_numpy(dtype=float)
        pcog = df["PCOG"].to_numpy(dtype=float)
        if not np.all(np.diff(sg) > 0):
            sim_errors.append(f"SGOF SATNUM {sn}: SG not strictly increasing")
        if abs(sg[0]) > 1e-6:
            sim_errors.append(f"SGOF SATNUM {sn}: SG[0] = {sg[0]:.4f} != 0.0")
        if abs(krg[0]) > 1e-6:
            sim_errors.append(f"SGOF SATNUM {sn}: KRG(0) = {krg[0]:.4f} != 0.0")
        if np.any(np.diff(krg) < -1e-6):
            sim_errors.append(f"SGOF SATNUM {sn}: KRG decreases with SG")
        if np.any(np.diff(krog) > 1e-6):
            sim_errors.append(f"SGOF SATNUM {sn}: KROG increases with SG")
        if np.any(np.diff(pcog) < -1e-4):
            sim_errors.append(f"SGOF SATNUM {sn}: PCOG decreases with SG")
        # PHY-02: 3-phase oil endpoint identity KROW(SWL) == KROG(SG=0)
        swof_df = dynamic_bundle.swof_by_satnum.get(sn)
        if swof_df is not None and not swof_df.empty:
            krow0 = float(swof_df["KROW"].iloc[0])
            krog0 = float(krog[0])
            if abs(krow0 - krog0) > 1e-3:
                sim_errors.append(
                    f"SATNUM {sn}: 3-phase endpoint mismatch KROW(Swl)={krow0:.4f} != KROG(Sg=0)={krog0:.4f}"
                )

    if sim_errors:
        checks.append(
            GateCheck(
                code="GATE-03",
                category="Simulator Deck Integrity",
                status="FAIL",
                message="; ".join(sim_errors[:5]),
                mitigation="Inspect SCAL/SHF endpoints and re-generate monotonic SWOF/SGOF tables before loading into simulator.",
                metrics={"error_count": len(sim_errors)},
            )
        )
    else:
        checks.append(
            GateCheck(
                code="GATE-03",
                category="Simulator Deck Integrity",
                status="PASS",
                message=(
                    f"All {len(dynamic_bundle.swof_by_satnum)} SATNUM SWOF & SGOF tables passed "
                    "monotonicity, 3-phase endpoint identity (KROW(Swl)=KROG(0)), and Pc sanity checks."
                ),
                metrics={"satnum_count": len(dynamic_bundle.swof_by_satnum)},
            )
        )

    # GATE-04: Calibration Provenance (Fallback Disclosure)
    fallback_items: List[str] = []
    if not dynamic_bundle.endpoints_df.empty:
        fb_pc = dynamic_bundle.endpoints_df[
            dynamic_bundle.endpoints_df["PC_SOURCE"] == "DEFAULT_FALLBACK"
        ]
        fb_rp = dynamic_bundle.endpoints_df[
            dynamic_bundle.endpoints_df["RELPERM_SOURCE"] == "DEFAULT_FALLBACK"
        ]
        if not fb_pc.empty:
            fallback_items.append(f"Pc fallback on SATNUM {fb_pc['SATNUM'].tolist()}")
        if not fb_rp.empty:
            fallback_items.append(
                f"RelPerm (SWOF) fallback on SATNUM {fb_rp['SATNUM'].tolist()}"
            )
        if "SGOF_SOURCE" in dynamic_bundle.endpoints_df.columns:
            fb_sgof = dynamic_bundle.endpoints_df[
                dynamic_bundle.endpoints_df["SGOF_SOURCE"] == "DEFAULT_FALLBACK"
            ]
            if not fb_sgof.empty:
                fallback_items.append(
                    f"Gas-Oil (SGOF) fallback on SATNUM {fb_sgof['SATNUM'].tolist()}"
                )
    if not dynamic_bundle.rock_comp_df.empty:
        emp_cr = dynamic_bundle.rock_comp_df[
            dynamic_bundle.rock_comp_df["SOURCE"] == "EMPIRICAL_CORRELATION"
        ]
        if not emp_cr.empty:
            fallback_items.append(
                "ROCK compressibility from Newman correlation (no triaxial core input)"
            )

    if fallback_items:
        checks.append(
            GateCheck(
                code="GATE-04",
                category="Calibration Provenance",
                status="WARN",
                message="Uncalibrated fallback parameters present: "
                + "; ".join(fallback_items)
                + ".",
                mitigation="Fit SHF/SCAL lab curves and enter lab triaxial compressibility (cr) to replace defaults prior to FDP freeze.",
                metrics={"fallback_items": fallback_items},
            )
        )
    else:
        checks.append(
            GateCheck(
                code="GATE-04",
                category="Calibration Provenance",
                status="PASS",
                message="All SATNUM Pc, RelPerm, and ROCK compressibility parameters are calibrated from project SHF/SCAL/user inputs.",
            )
        )

    # GATE-05: SATNUM Coverage & Region Count Hygiene
    n_satnums = len(set(dynamic_bundle.satnum_map.values()))
    if n_satnums > 6:
        checks.append(
            GateCheck(
                code="GATE-05",
                category="SATNUM Hygiene",
                status="WARN",
                message=f"{n_satnums} SATNUM regions generated (>6). Reservoir simulators typically prefer 3-6 regions unless backed by extensive SCAL.",
                mitigation="Use satnum_mapping to lump geologically similar static RTs into 3-6 dynamic SATNUM regions.",
                metrics={"satnum_count": n_satnums},
            )
        )
    else:
        checks.append(
            GateCheck(
                code="GATE-05",
                category="SATNUM Hygiene",
                status="PASS",
                message=f"{len(dynamic_bundle.satnum_map)} static RT(s) cleanly mapped to {n_satnums} contiguous SATNUM region(s).",
                metrics={
                    "static_rt_count": len(dynamic_bundle.satnum_map),
                    "satnum_count": n_satnums,
                },
            )
        )

    # GATE-06: EQUIL & Structural TVD/TVDSS Completeness
    md_fallback_wells = [
        w.name
        for w in ctx.wells
        if not w.df.empty and ("TVD" not in w.df.columns or w.df["TVD"].isna().all())
    ]
    bad_equil = dynamic_bundle.equil_df.empty or (
        dynamic_bundle.equil_df["DATUM_PRESSURE"].isna().any()
        or (dynamic_bundle.equil_df["DATUM_PRESSURE"] <= 0).any()
    )
    if bad_equil:
        checks.append(
            GateCheck(
                code="GATE-06",
                category="EQUIL & Trajectory",
                status="FAIL",
                message="EQUIL table is empty or contains non-positive/missing datum pressures.",
                mitigation="Load valid MDT/RFT pressure tests or set compartment datum pressure & FWL.",
            )
        )
    elif md_fallback_wells:
        checks.append(
            GateCheck(
                code="GATE-06",
                category="EQUIL & Trajectory",
                status="WARN",
                message=f"EQUIL valid ({len(dynamic_bundle.equil_df)} compartment(s)), but {len(md_fallback_wells)} well(s) lacked TVD/surveys (MD fallback): {', '.join(md_fallback_wells[:5])}.",
                mitigation="Import directional surveys to convert MD thicknesses to true vertical thickness (TVT) and true TVDSS.",
                metrics={"md_fallback_wells": md_fallback_wells},
            )
        )
    else:
        checks.append(
            GateCheck(
                code="GATE-06",
                category="EQUIL & Trajectory",
                status="PASS",
                message=f"{len(dynamic_bundle.equil_df)} EQUIL compartment(s) resolved with valid TVD/TVDSS trajectories across all wells.",
            )
        )

    # GATE-07: Upscaling Bias QC (3-5 s.u. Alert)
    bias_df = static_bundle.upscaling_bias_qc_df
    if bias_df.empty:
        checks.append(
            GateCheck(
                code="GATE-07",
                category="Upscaling Bias QC",
                status="PASS",
                message="Blocked log upscaling skipped or no zones evaluated.",
            )
        )
    else:
        n_fail = int((bias_df["QC_STATUS"] == "FAIL").sum())
        n_warn = int((bias_df["QC_STATUS"] == "WARN").sum())
        if n_fail > 0:
            checks.append(
                GateCheck(
                    code="GATE-07",
                    category="Upscaling Bias QC",
                    status="FAIL",
                    message=f"{n_fail} zone(s) failed Well-to-Grid upscaling bias gate (>= 5 s.u. Sw inflation or >= 5% HCPV drift).",
                    mitigation="Refine vertical grid layering (smaller cell_size) in thin-bed zones or inspect upscaling_qc_*.png.",
                    metrics={"fail_zones": n_fail, "warn_zones": n_warn},
                )
            )
        elif n_warn > 0:
            checks.append(
                GateCheck(
                    code="GATE-07",
                    category="Upscaling Bias QC",
                    status="WARN",
                    message=f"{n_warn} zone(s) triggered upscaling bias warning (>= 3 s.u. Sw or >= 5% thin-bed porosity drift).",
                    mitigation="Review upscaling_bias_qc.csv and Well-to-Grid histograms before freezing 3D grid layering.",
                    metrics={"fail_zones": n_fail, "warn_zones": n_warn},
                )
            )
        else:
            checks.append(
                GateCheck(
                    code="GATE-07",
                    category="Upscaling Bias QC",
                    status="PASS",
                    message=f"All {len(bias_df)} Well x Zone blocks passed Well-to-Grid upscaling bias tolerances (<3 s.u., <2% HCPV).",
                )
            )

    # GATE-08: 4-Stage Static vs Dynamic STOIIP Reconciliation (2% Warn / 5% Fail)
    recon_df = compute_static_dynamic_reconciliation(ctx, static_bundle, dynamic_bundle)
    if recon_df.empty:
        checks.append(
            GateCheck(
                code="GATE-08",
                category="Static vs Dynamic STOIIP",
                status="PASS",
                message="No hydrocarbon column above FWL available for Static-vs-Dynamic reconciliation.",
            )
        )
    else:
        n_rf = int((recon_df["STATUS"] == "FAIL").sum())
        n_rw = int((recon_df["STATUS"] == "WARN").sum())
        max_abs = (
            float(
                np.nanmax(
                    np.abs(
                        pd.to_numeric(
                            recon_df["DELTA_STATIC_VS_SWOF_PCT"], errors="coerce"
                        )
                    )
                )
            )
            if recon_df["DELTA_STATIC_VS_SWOF_PCT"].notna().any()
            else 0.0
        )
        if n_rf > 0:
            checks.append(
                GateCheck(
                    code="GATE-08",
                    category="Static vs Dynamic STOIIP",
                    status="FAIL",
                    message=(
                        f"Static SHF vs. Dynamic SWOF HCPV discrepancy exceeds 5% on {n_rf} well(s) "
                        f"(max {max_abs:.1f}%). Inspect root-cause decomposition (cell thickness, Pd, SATNUM lumping)."
                    ),
                    mitigation="Switch simulator initialization to JFUNC, refine cell thickness near OWC, or reduce SATNUM lumping.",
                    metrics={
                        "fail_wells": n_rf,
                        "warn_wells": n_rw,
                        "max_abs_pct": round(max_abs, 2),
                    },
                )
            )
        elif n_rw > 0:
            checks.append(
                GateCheck(
                    code="GATE-08",
                    category="Static vs Dynamic STOIIP",
                    status="WARN",
                    message=(
                        f"Static SHF vs. Dynamic SWOF HCPV discrepancy is 2-5% on {n_rw} well(s) "
                        f"(max {max_abs:.1f}%). Reconcile entry pressure, layering, or SATNUM lumping."
                    ),
                    mitigation="Review Static_Dynamic_Reconciliation.csv (compare SWOF vs JFUNC columns).",
                    metrics={
                        "fail_wells": n_rf,
                        "warn_wells": n_rw,
                        "max_abs_pct": round(max_abs, 2),
                    },
                )
            )
        else:
            checks.append(
                GateCheck(
                    code="GATE-08",
                    category="Static vs Dynamic STOIIP",
                    status="PASS",
                    message=f"Static SHF and Dynamic SWOF initialization agree within 2% across all {len(recon_df)} well(s) (max {max_abs:.1f}%).",
                    metrics={"max_abs_pct": round(max_abs, 2)},
                )
            )

    # GATE-09: Interpretation Completeness & Freshness
    checks.append(_check_interpretation_freshness(ctx))
    # GATE-10: Export Scope (project vs selected wells)
    checks.append(_check_export_scope(ctx))
    # GATE-11: Post-Formatting ASCII Simulator Deck Compiler Gate
    if dynamic_bundle is not None:
        deck_chunks = [
            str(getattr(dynamic_bundle, attr, "") or "")
            for attr in ("swof_inc", "sgof_inc", "jfunc_inc", "deck_text")
        ]
        combined_deck = "\n".join(ch for ch in deck_chunks if ch.strip())
        if combined_deck:
            checks.append(validate_simulator_deck_ascii(combined_deck))

    statuses = {c.status for c in checks}
    overall = "FAIL" if "FAIL" in statuses else "WARN" if "WARN" in statuses else "PASS"
    return ValidationReport(
        checks=checks, reconciliation_df=recon_df, overall_status=overall
    )
