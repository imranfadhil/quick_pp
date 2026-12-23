"""Static Model (Geomodeler) Deliverables Builder.

Produces Petrel / RMS-ready static geomodeling deliverables:
1. Curated Clean CPI LAS 2.0 curves (honoring the PHIE/SWE vs. PHIT/SWT basis contract)
2. Blocked / Upscaled cellular well logs (CSV + step-log LAS) + Well-to-Grid Bias QC table & PNG plots
3. TVT-integrated Petrophysical Summary Tables (`Well x Zone` and `Well x Zone x Rock_Type`)
4. Saturation-Height Function (SHF) Parameter Table (with Petrel Property Calculator formulas)
5. 1-Page Static Model Upscaling & QC Specification (`Upscaling_and_QC_Spec.md`)
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from quick_pp import __version__ as quick_pp_version
from quick_pp import logger
from quick_pp.deliverables.context import DeliverablesContext
from quick_pp.deliverables.units import GCC_TO_PSI_PER_FT
from quick_pp.ressum import calc_reservoir_summary_wide
from quick_pp.upscaling import compute_upscaling_bias_qc, upscale_logs

CLEAN_CPI_CORE_CURVES: Tuple[str, ...] = (
    "DEPTH",
    "TVD",
    "TVDSS",
    "ZONES",
    "ZONE_ID",
    "VSHALE",
    "VCLAY",
    "VSH_GR",
    "VSAND",
    "VSILT",
    "VCALC",
    "VDOLO",
    "VCOAL",
    "VKERO",
    "TOC",
    "PHIE",
    "PHIT",
    "PHI_VUG",
    "SWE",
    "SWT",
    "SXOT",
    "SXOE",
    "SWIRR",
    "SHF",
    "SW_SHF",
    "CBW",
    "BVWE",
    "BVW",
    "BVHC",
    "BVH_RES",
    "BVH_MOV",
    "PERM_TRANS",
    "PERM",
    "KV",
    "ROCK_FLAG",
    "SATNUM",
    "NTG_RES",
    "RES_FLAG",
    "PAY_FLAG",
    "COAL_FLAG",
    "SOURCE_ROCK_FLAG",
    "NON_RES_FLAG",
    "BADHOLE",
    "HC_FLAG",
    "PHIT_MOD",
    "PHIE_MOD",
    "SWT_MOD",
    "SWE_MOD",
    "PERM_MOD",
)

CLEAN_CPI_UNCERTAINTY_CURVES: Tuple[str, ...] = (
    "PHIT_P10",
    "PHIT_P50",
    "PHIT_P90",
    "PHIE_P10",
    "PHIE_P50",
    "PHIE_P90",
    "SWT_P10",
    "SWT_P50",
    "SWT_P90",
    "SW_P10",
    "SW_P50",
    "SW_P90",
    "BVHC_P10",
    "BVHC_P50",
    "BVHC_P90",
    "PERM_CLOUD_P10",
    "PERM_CLOUD_P50",
    "PERM_CLOUD_P90",
    "PERM_P10",
    "PERM_P50",
    "PERM_P90",
)


@dataclass
class StaticDeliverablesBundle:
    """Aggregated Static Model (Geomodeler) handover artifacts."""

    ressum_well_zone_df: pd.DataFrame
    ressum_well_zone_rt_df: pd.DataFrame
    shf_table_df: pd.DataFrame
    blocked_logs_df: pd.DataFrame
    shf_compartments_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    blocked_by_well: Dict[str, pd.DataFrame] = field(default_factory=dict)
    upscaling_bias_qc_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    upscaling_qc_spec_md: str = ""
    qc_plot_pngs: Dict[str, bytes] = field(default_factory=dict)


def select_clean_cpi_columns(
    df: pd.DataFrame,
    poro_sat_basis: str = "TOTAL",
    include_uncertainty: bool = True,
) -> List[str]:
    """Return ordered subset of clean, final CPI columns present in ``df``."""
    if df is None or df.empty:
        return []
    wanted = list(CLEAN_CPI_CORE_CURVES)
    if include_uncertainty:
        wanted.extend(CLEAN_CPI_UNCERTAINTY_CURVES)
    # Place the contracted porosity/saturation columns cleanly first among petrophysical outputs
    present = [c for c in wanted if c in df.columns]
    if "DEPTH" not in present and "DEPTH" in df.columns:
        present.insert(0, "DEPTH")
    return present


def condition_curves_for_geomodel(
    df: pd.DataFrame,
    cutoffs: Optional[Dict[str, float]] = None,
    poro_sat_basis: str = "TOTAL",
    non_res_mode: str = "clip",
    exclude_badhole: bool = False,
    suffix: str = "_MOD",
) -> pd.DataFrame:
    """Create geomodel/simulator handover-conditioned curves alongside raw diagnostic CPI logs.

    Industry best practice preserves unclipped raw petrophysical curves (``PHIT``, ``PHIE``,
    ``SWT``, ``SWE``, ``PERM``) for auditability and cutoff sensitivity, while exporting
    dedicated conditioned curves (``*_MOD`` + ``NON_RES_FLAG``) so non-reservoir shales,
    coal seams, and organic-rich source rocks never bleed false hydrocarbon saturation or
    permeability into adjacent reservoir grid cells during 3D static/dynamic upscaling.

    Args:
        df: Well CPI DataFrame. Raw input columns are never modified in place.
        cutoffs: Optional dict with ``VSHALE``/``VCLAY``, ``PHIT``/``PHIE``, and optional ``PERM`` cutoffs.
        poro_sat_basis: Active basis (``'TOTAL'`` or ``'EFFECTIVE'``).
        non_res_mode: ``'clip'`` (default: ``PHIE_MOD=0``, ``SWT_MOD=1``, ``SWE_MOD=1``, ``PERM_MOD=0``,
            coal ``PHIT_MOD=0`` while preserving non-coal shale total bound-water porosity) or
            ``'null'`` (sets ``*_MOD`` curves to ``NaN`` in non-reservoir for facies-constrained upscaling).
        exclude_badhole: When True, also treat ``BADHOLE >= 0.5`` as non-reservoir in ``*_MOD``.
        suffix: Suffix appended to conditioned output mnemonics (default ``'_MOD'``).

    Returns:
        Copy of ``df`` with ``NON_RES_FLAG`` and conditioned ``PHIT_MOD`` / ``PHIE_MOD`` /
        ``SWT_MOD`` / ``SWE_MOD`` / ``PERM_MOD`` columns added for each source curve present.
    """
    if df is None or df.empty:
        return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()

    out = df.copy()
    n = len(out)
    mode = str(non_res_mode or "clip").strip().lower()
    basis_u = str(poro_sat_basis or "TOTAL").strip().upper()

    coal_mask = np.zeros(n, dtype=bool)
    for ccol in ("COAL_FLAG", "VCOAL"):
        if ccol in out.columns:
            coal_mask |= (
                pd.to_numeric(out[ccol], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
                >= 0.5
            )

    sr_mask = np.zeros(n, dtype=bool)
    if "SOURCE_ROCK_FLAG" in out.columns:
        sr_mask |= (
            pd.to_numeric(out["SOURCE_ROCK_FLAG"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            >= 0.5
        )

    bh_mask = np.zeros(n, dtype=bool)
    if exclude_badhole and "BADHOLE" in out.columns:
        bh_mask |= (
            pd.to_numeric(out["BADHOLE"], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
            >= 0.5
        )

    non_res = coal_mask | sr_mask | bh_mask

    has_res_flag = (
        "RES_FLAG" in out.columns
        and pd.to_numeric(out["RES_FLAG"], errors="coerce").notna().any()
    )
    if has_res_flag:
        rf = pd.to_numeric(out["RES_FLAG"], errors="coerce").to_numpy(dtype=float)
        non_res |= np.isfinite(rf) & (rf < 0.5)
    elif cutoffs:
        c_up = {str(k).upper(): float(v) for k, v in cutoffs.items() if v is not None}
        vsh_cut = c_up.get("VSHALE", c_up.get("VSH", c_up.get("VCLAY")))
        phi_cut = (
            c_up.get("PHIE", c_up.get("PHIT", c_up.get("PHI")))
            if basis_u == "EFFECTIVE"
            else c_up.get("PHIT", c_up.get("PHIE", c_up.get("PHI")))
        )
        perm_cut = c_up.get("PERM", c_up.get("K", c_up.get("PERM_MIN")))

        vsh_col = next(
            (c for c in ("VSHALE", "VCLAY", "VSH", "VCL") if c in out.columns), None
        )
        if vsh_cut is not None and vsh_col is not None:
            vsh_v = pd.to_numeric(out[vsh_col], errors="coerce").to_numpy(dtype=float)
            non_res |= np.isfinite(vsh_v) & (vsh_v > float(vsh_cut))

        phi_col = (
            next((c for c in ("PHIE", "PHIT") if c in out.columns), None)
            if basis_u == "EFFECTIVE"
            else next((c for c in ("PHIT", "PHIE") if c in out.columns), None)
        )
        if phi_cut is not None and phi_col is not None:
            phi_v = pd.to_numeric(out[phi_col], errors="coerce").to_numpy(dtype=float)
            non_res |= np.isfinite(phi_v) & (phi_v < float(phi_cut))

        perm_col = next((c for c in ("PERM_TRANS", "PERM") if c in out.columns), None)
        if perm_cut is not None and perm_col is not None:
            k_v = pd.to_numeric(out[perm_col], errors="coerce").to_numpy(dtype=float)
            non_res |= np.isfinite(k_v) & (k_v < float(perm_cut))
    elif "FLUID_TYPE" in out.columns:
        ft = out["FLUID_TYPE"].astype(str).str.upper().str.strip().to_numpy()
        non_res |= ft == "NON_RESERVOIR"

    out["NON_RES_FLAG"] = non_res.astype(int)

    if "PHIT" in out.columns:
        phit_m = pd.to_numeric(out["PHIT"], errors="coerce").to_numpy(dtype=float)
        if mode == "null":
            phit_m = np.where(non_res, np.nan, phit_m)
        else:
            # Preserve total bound-water porosity in shales (for density/seismic tie), zero only coal
            phit_m = np.where(coal_mask, 0.0, phit_m)
        out[f"PHIT{suffix}"] = phit_m

    if "PHIE" in out.columns:
        phie_m = pd.to_numeric(out["PHIE"], errors="coerce").to_numpy(dtype=float)
        phie_m = np.where(non_res, np.nan if mode == "null" else 0.0, phie_m)
        out[f"PHIE{suffix}"] = phie_m

    if "SWT" in out.columns:
        swt_m = pd.to_numeric(out["SWT"], errors="coerce").to_numpy(dtype=float)
        swt_m = np.where(non_res, np.nan if mode == "null" else 1.0, swt_m)
        out[f"SWT{suffix}"] = swt_m

    if "SWE" in out.columns:
        swe_m = pd.to_numeric(out["SWE"], errors="coerce").to_numpy(dtype=float)
        swe_m = np.where(non_res, np.nan if mode == "null" else 1.0, swe_m)
        out[f"SWE{suffix}"] = swe_m

    perm_src = (
        "PERM_TRANS"
        if "PERM_TRANS" in out.columns
        else ("PERM" if "PERM" in out.columns else None)
    )
    if perm_src is not None:
        k_m = pd.to_numeric(out[perm_src], errors="coerce").to_numpy(dtype=float)
        k_m = np.where(non_res, np.nan if mode == "null" else 0.0, k_m)
        out[f"PERM{suffix}"] = k_m

    return out


def build_static_reservoir_summaries(
    ctx: DeliverablesContext,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute TVT-integrated `Well x Zone` and `Well x Zone x Rock_Type` summary tables."""
    wz_dfs: List[pd.DataFrame] = []
    wzrt_dfs: List[pd.DataFrame] = []

    for w in ctx.wells:
        if w.df.empty or "DEPTH" not in w.df.columns:
            continue
        if not w.poro_col and not w.vsh_col and not w.sw_col:
            continue

        df = w.df.sort_values("DEPTH").reset_index(drop=True)
        n = len(df)
        depth_arr = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
        tvd_arr = (
            pd.to_numeric(df["TVD"], errors="coerce").to_numpy(dtype=float)
            if "TVD" in df.columns and df["TVD"].notna().sum() >= 2
            else None
        )
        tvdss_arr = None
        if "TVDSS" in df.columns and df["TVDSS"].notna().any():
            raw_tvdss = pd.to_numeric(df["TVDSS"], errors="coerce").to_numpy(
                dtype=float
            )
            sign = -1.0 if ctx.units.tvdss_sign == "negative_down" else 1.0
            tvdss_arr = raw_tvdss * sign

        vsh = (
            pd.to_numeric(df[w.vsh_col], errors="coerce").to_numpy(dtype=float)
            if w.vsh_col
            else np.zeros(n, dtype=float)
        )
        phi = (
            pd.to_numeric(df[w.poro_col], errors="coerce").to_numpy(dtype=float)
            if w.poro_col
            else np.zeros(n, dtype=float)
        )
        sw = (
            pd.to_numeric(df[w.sw_col], errors="coerce").to_numpy(dtype=float)
            if w.sw_col
            else np.ones(n, dtype=float) * 0.5
        )
        perm = (
            pd.to_numeric(df[w.perm_col], errors="coerce").to_numpy(dtype=float)
            if w.perm_col
            else np.ones(n, dtype=float)
        )
        zones = (
            df["ZONES"].fillna("UNZONED").astype(str).to_numpy()
            if "ZONES" in df.columns and df["ZONES"].notna().any()
            else np.array(["UNZONED"] * n)
        )
        fluid_type = (
            df["FLUID_TYPE"].to_numpy()
            if "FLUID_TYPE" in df.columns and df["FLUID_TYPE"].notna().any()
            else None
        )

        depth_scale = ctx.units.depth_scale_from(w.depth_uom)

        wz = calc_reservoir_summary_wide(
            depth=depth_arr,
            vshale=vsh,
            phi=phi,
            sw=sw,
            perm=perm,
            zones=zones,
            cutoffs=w.cutoffs,
            tvd=tvd_arr,
            tvdss=tvdss_arr,
            rock_type=None,
            well_name=w.name,
            fluid_type=fluid_type,
            omega=ctx.options.perm_omega,
            depth_scale=depth_scale,
            poro_sat_basis=ctx.poro_sat_basis,
        )
        if not wz.empty:
            wz["DEPTH_UOM"] = ctx.units.depth_unit
            wz["KH_UOM"] = ctx.units.kh_unit
            wz["MD_FALLBACK"] = wz["THICKNESS_BASIS"] == "MD"
            phi_cut_w = w.cutoffs.get(ctx.primary_poro_name, w.cutoffs.get("PHIT"))
            vsh_cut_w = w.cutoffs.get("VSHALE")
            sw_cut_w = w.cutoffs.get(ctx.primary_sw_name, w.cutoffs.get("SWT"))
            wz["VSH_CUT"] = (
                round(float(vsh_cut_w), 4) if vsh_cut_w is not None else np.nan
            )
            wz["PHI_CUT"] = (
                round(float(phi_cut_w), 4) if phi_cut_w is not None else np.nan
            )
            wz["SW_CUT"] = round(float(sw_cut_w), 4) if sw_cut_w is not None else np.nan
            cut_parts = []
            if phi_cut_w is not None:
                cut_parts.append(f"{ctx.primary_poro_name} >= {float(phi_cut_w):.3g}")
            if vsh_cut_w is not None:
                cut_parts.append(f"VSH <= {float(vsh_cut_w):.3g}")
            if sw_cut_w is not None:
                cut_parts.append(f"{ctx.primary_sw_name} <= {float(sw_cut_w):.3g}")
            wz["CUTOFFS_APPLIED"] = ", ".join(cut_parts) if cut_parts else "None"
            poro_col_w = f"{ctx.primary_poro_name}_AVG"
            if poro_col_w in wz.columns and "NET_PAY_TVT" in wz.columns:
                net_w = pd.to_numeric(wz["NET_PAY_TVT"], errors="coerce").fillna(0.0)
                phi_w = pd.to_numeric(wz[poro_col_w], errors="coerce")
                wz["PHI_H"] = (
                    (net_w * phi_w).where((net_w > 0) & phi_w.notna(), 0.0).round(3)
                )
            wz_dfs.append(wz)

        if w.rock_flag_col and w.rock_flag_col in df.columns:
            rt_vals = df[w.rock_flag_col].to_numpy()
            wzrt = calc_reservoir_summary_wide(
                depth=depth_arr,
                vshale=vsh,
                phi=phi,
                sw=sw,
                perm=perm,
                zones=zones,
                cutoffs=w.cutoffs,
                tvd=tvd_arr,
                tvdss=tvdss_arr,
                rock_type=rt_vals,
                well_name=w.name,
                fluid_type=fluid_type,
                omega=ctx.options.perm_omega,
                depth_scale=depth_scale,
                poro_sat_basis=ctx.poro_sat_basis,
            )
            if not wzrt.empty:
                wzrt["DEPTH_UOM"] = ctx.units.depth_unit
                wzrt["KH_UOM"] = ctx.units.kh_unit
                wzrt["MD_FALLBACK"] = wzrt["THICKNESS_BASIS"] == "MD"
                phi_cut_w = w.cutoffs.get(ctx.primary_poro_name, w.cutoffs.get("PHIT"))
                vsh_cut_w = w.cutoffs.get("VSHALE")
                sw_cut_w = w.cutoffs.get(ctx.primary_sw_name, w.cutoffs.get("SWT"))
                wzrt["VSH_CUT"] = (
                    round(float(vsh_cut_w), 4) if vsh_cut_w is not None else np.nan
                )
                wzrt["PHI_CUT"] = (
                    round(float(phi_cut_w), 4) if phi_cut_w is not None else np.nan
                )
                wzrt["SW_CUT"] = (
                    round(float(sw_cut_w), 4) if sw_cut_w is not None else np.nan
                )
                cut_parts = []
                if phi_cut_w is not None:
                    cut_parts.append(
                        f"{ctx.primary_poro_name} >= {float(phi_cut_w):.3g}"
                    )
                if vsh_cut_w is not None:
                    cut_parts.append(f"VSH <= {float(vsh_cut_w):.3g}")
                if sw_cut_w is not None:
                    cut_parts.append(f"{ctx.primary_sw_name} <= {float(sw_cut_w):.3g}")
                wzrt["CUTOFFS_APPLIED"] = ", ".join(cut_parts) if cut_parts else "None"
                poro_col_w = f"{ctx.primary_poro_name}_AVG"
                if poro_col_w in wzrt.columns and "NET_PAY_TVT" in wzrt.columns:
                    net_w = pd.to_numeric(wzrt["NET_PAY_TVT"], errors="coerce").fillna(
                        0.0
                    )
                    phi_w = pd.to_numeric(wzrt[poro_col_w], errors="coerce")
                    wzrt["PHI_H"] = (
                        (net_w * phi_w).where((net_w > 0) & phi_w.notna(), 0.0).round(3)
                    )
                wzrt_dfs.append(wzrt)

    poro_avg_col = f"{ctx.primary_poro_name}_AVG"
    wz_cols = [
        "WELL_NAME",
        "ZONE",
        "TOP_MD",
        "BASE_MD",
        "TOP_TVDSS",
        "BASE_TVDSS",
        "GROSS_TVT",
        "NET_RES_TVT",
        "NET_PAY_TVT",
        "NTG_RES",
        "NTG_PAY",
        poro_avg_col,
        "SW_AVG",
        "VSH_AVG",
        "K_GEOM",
        "K_ARITH",
        "K_HARM",
        "KV_KH",
        "KH_SUM",
        "KH_SUM_RES",
        "PHI_H",
        "HCPV_THICKNESS",
        "VSH_CUT",
        "PHI_CUT",
        "SW_CUT",
        "CUTOFFS_APPLIED",
        "THICKNESS_BASIS",
        "MD_FALLBACK",
        "PORO_SAT_BASIS",
        "DEPTH_UOM",
        "KH_UOM",
    ]
    wzrt_cols = wz_cols[:2] + ["ROCK_TYPE"] + wz_cols[2:]

    wz_out = (
        pd.concat(wz_dfs, ignore_index=True)
        if wz_dfs
        else pd.DataFrame(columns=wz_cols)
    )
    wzrt_out = (
        pd.concat(wzrt_dfs, ignore_index=True)
        if wzrt_dfs
        else pd.DataFrame(columns=wzrt_cols)
    )
    return wz_out, wzrt_out


def _render_upscaling_qc_plot(
    well_name: str,
    fine_df: pd.DataFrame,
    blocked_df: pd.DataFrame,
    poro_col: Optional[str],
    sw_col: Optional[str],
    perm_col: Optional[str],
    bias_df: pd.DataFrame,
) -> Optional[bytes]:
    """Generate a headless Matplotlib PNG showing raw CPI vs. blocked histograms and depth-matched crossplots."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except Exception as exc:
        logger.debug(f"Matplotlib unavailable for upscaling QC plot: {exc}")
        return None

    try:
        fig = Figure(figsize=(13.5, 7.2), dpi=140)
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 3)
        fig.patch.set_facecolor("white")

        worst_status = "PASS"
        if not bias_df.empty and "QC_STATUS" in bias_df.columns:
            statuses = set(bias_df["QC_STATUS"].astype(str))
            if "FAIL" in statuses:
                worst_status = "FAIL"
            elif "WARN" in statuses:
                worst_status = "WARN"

        status_color = (
            "#15803d"
            if worst_status == "PASS"
            else "#b45309"
            if worst_status == "WARN"
            else "#b91c1c"
        )
        fig.suptitle(
            f"{well_name} — Well-to-Grid Upscaling Bias QC [{worst_status}]",
            fontsize=12,
            fontweight="bold",
            color=status_color,
        )

        # Build step-matched blocked series onto fine_df for scatter crossplots
        d_col = "DEPTH" if "DEPTH" in fine_df.columns else fine_df.columns[0]
        fine_d = pd.to_numeric(fine_df[d_col], errors="coerce").to_numpy(dtype=float)

        # Pre-sort block intervals once for O(N log M) searchsorted expansion
        has_intervals = (
            not blocked_df.empty
            and "TOP" in blocked_df.columns
            and "BOTTOM" in blocked_df.columns
        )
        if has_intervals:
            b_tops_raw = pd.to_numeric(blocked_df["TOP"], errors="coerce").to_numpy(
                dtype=float
            )
            b_bots_raw = pd.to_numeric(blocked_df["BOTTOM"], errors="coerce").to_numpy(
                dtype=float
            )
            valid_blk = np.isfinite(b_tops_raw) & np.isfinite(b_bots_raw)
            blk_order = np.argsort(b_tops_raw[valid_blk], kind="mergesort")
            blk_valid_idx = np.flatnonzero(valid_blk)[blk_order]
            b_tops_sorted = b_tops_raw[blk_valid_idx]
            b_bots_sorted = b_bots_raw[blk_valid_idx]
            fine_valid = np.isfinite(fine_d)
            cand_idx = np.full(len(fine_d), -1, dtype=int)
            if b_tops_sorted.size > 0 and np.any(fine_valid):
                pos = (
                    np.searchsorted(b_tops_sorted, fine_d[fine_valid], side="right") - 1
                )
                in_bounds = (pos >= 0) & (
                    fine_d[fine_valid]
                    <= b_bots_sorted[np.clip(pos, 0, b_bots_sorted.size - 1)]
                )
                resolved = np.where(in_bounds, pos, -1)
                cand_idx[fine_valid] = resolved
        else:
            blk_valid_idx = np.empty(0, dtype=int)
            cand_idx = np.full(len(fine_d), -1, dtype=int)

        def _expand_col(col_name: str) -> np.ndarray:
            arr = np.full(len(fine_df), np.nan, dtype=float)
            if (
                not has_intervals
                or col_name not in blocked_df.columns
                or blk_valid_idx.size == 0
            ):
                return arr
            vals_sorted = pd.to_numeric(blocked_df[col_name], errors="coerce").to_numpy(
                dtype=float
            )[blk_valid_idx]
            hit_mask = cand_idx >= 0
            if np.any(hit_mask):
                arr[hit_mask] = vals_sorted[cand_idx[hit_mask]]
            return arr

        specs = [
            (poro_col, f"{poro_col or 'Porosity'} (v/v)", False, (0.0, 0.45)),
            (sw_col, f"{sw_col or 'Sw'} (v/v)", False, (0.0, 1.0)),
            (perm_col, f"log10({perm_col or 'Perm'}) [mD]", True, None),
        ]

        for col_idx, (cname, xlabel, is_log, xlim) in enumerate(specs):
            ax_h = axes[0, col_idx]
            ax_s = axes[1, col_idx]
            if (
                not cname
                or cname not in fine_df.columns
                or cname not in blocked_df.columns
            ):
                ax_h.text(
                    0.5,
                    0.5,
                    "Curve unavailable",
                    ha="center",
                    va="center",
                    color="#64748b",
                )
                ax_s.text(
                    0.5,
                    0.5,
                    "Curve unavailable",
                    ha="center",
                    va="center",
                    color="#64748b",
                )
                ax_h.set_title(xlabel, fontsize=9)
                continue

            f_vals = pd.to_numeric(fine_df[cname], errors="coerce").to_numpy(
                dtype=float
            )
            b_vals = pd.to_numeric(blocked_df[cname], errors="coerce").to_numpy(
                dtype=float
            )
            b_exp = _expand_col(cname)

            if is_log:
                f_plot = np.log10(f_vals[np.isfinite(f_vals) & (f_vals > 0)])
                b_plot = np.log10(b_vals[np.isfinite(b_vals) & (b_vals > 0)])
                mask_xy = (
                    np.isfinite(f_vals)
                    & (f_vals > 0)
                    & np.isfinite(b_exp)
                    & (b_exp > 0)
                )
                x_sc = np.log10(f_vals[mask_xy])
                y_sc = np.log10(b_exp[mask_xy])
            else:
                f_plot = f_vals[np.isfinite(f_vals)]
                b_plot = b_vals[np.isfinite(b_vals)]
                mask_xy = np.isfinite(f_vals) & np.isfinite(b_exp)
                x_sc = f_vals[mask_xy]
                y_sc = b_exp[mask_xy]

            # Row 0: Overlay Histogram
            if f_plot.size > 0:
                ax_h.hist(
                    f_plot,
                    bins=25,
                    density=True,
                    alpha=0.45,
                    color="#94a3b8",
                    label="Raw CPI",
                )
            if b_plot.size > 0:
                ax_h.hist(
                    b_plot,
                    bins=20,
                    density=True,
                    histtype="step",
                    lw=2.0,
                    color="#1d4ed8",
                    label="Blocked",
                )
            ax_h.set_title(f"Distribution: {xlabel}", fontsize=9, fontweight="bold")
            ax_h.set_xlabel(xlabel, fontsize=8)
            ax_h.set_ylabel("Density", fontsize=8)
            if xlim:
                ax_h.set_xlim(*xlim)
            ax_h.grid(True, alpha=0.25)
            ax_h.legend(fontsize=7.5, loc="upper right")

            # Row 1: Raw vs Blocked Crossplot (subsample to <= 2,500 points for fast rendering)
            if x_sc.size > 0:
                lo = float(min(np.nanmin(x_sc), np.nanmin(y_sc)))
                hi = float(max(np.nanmax(x_sc), np.nanmax(y_sc)))
                if x_sc.size > 2500:
                    sub_idx = np.linspace(0, x_sc.size - 1, 2500, dtype=int)
                    x_plot_sc, y_plot_sc = x_sc[sub_idx], y_sc[sub_idx]
                else:
                    x_plot_sc, y_plot_sc = x_sc, y_sc
                ax_s.scatter(
                    x_plot_sc,
                    y_plot_sc,
                    s=10,
                    alpha=0.35,
                    color="#2563eb",
                    edgecolors="none",
                )
                ax_s.plot([lo, hi], [lo, hi], "k--", lw=1.0, label="1:1")
                if cname == sw_col:
                    ax_s.plot(
                        [lo, hi],
                        [lo + 0.03, hi + 0.03],
                        color="#d97706",
                        ls=":",
                        lw=0.9,
                        label="±3 s.u.",
                    )
                    ax_s.plot(
                        [lo, hi],
                        [lo - 0.03, hi - 0.03],
                        color="#d97706",
                        ls=":",
                        lw=0.9,
                    )
            ax_s.set_title(f"Raw vs. Blocked: {cname}", fontsize=9, fontweight="bold")
            ax_s.set_xlabel(f"Raw {xlabel}", fontsize=8)
            ax_s.set_ylabel(f"Blocked {xlabel}", fontsize=8)
            ax_s.grid(True, alpha=0.25)
            ax_s.legend(fontsize=7.5, loc="upper left")

        fig.tight_layout(rect=[0, 0, 1, 0.94])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140)
        return buf.getvalue()
    except Exception as exc:
        logger.debug(f"Could not render upscaling QC plot for '{well_name}': {exc}")
        return None


def build_blocked_logs_and_bias_qc(
    ctx: DeliverablesContext,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], pd.DataFrame, Dict[str, bytes]]:
    """Block/upscale each well's CPI logs and compute Well-to-Grid Bias QC tables and PNGs."""
    blocked_dfs: List[pd.DataFrame] = []
    blocked_by_well: Dict[str, pd.DataFrame] = {}
    bias_dfs: List[pd.DataFrame] = []
    qc_pngs: Dict[str, bytes] = {}

    if not ctx.options.include_blocked_logs:
        return pd.DataFrame(), {}, pd.DataFrame(), {}

    for w in ctx.wells:
        if w.df.empty or "DEPTH" not in w.df.columns or len(w.df) < 2:
            continue

        # Convert target cell_size (specified in target unit system) into well's native depth unit
        cell_size_target = float(ctx.options.cell_size or 2.0)
        scale_to_target = ctx.units.depth_scale_from(w.depth_uom)
        cell_size_native = max(cell_size_target / max(scale_to_target, 1e-9), 0.1)

        try:
            blk = upscale_logs(
                w.df,
                cell_size=cell_size_native,
                by_zone=("ZONES" in w.df.columns and w.df["ZONES"].notna().any()),
                depth_col="DEPTH",
                zone_col="ZONES" if "ZONES" in w.df.columns else None,
                vsh_col=w.vsh_col,
                perm_col=w.perm_col,
                perm_method=ctx.options.perm_upscale_method,
                omega=ctx.options.perm_omega,
                cutoffs=w.cutoffs,
                net_only=False,
                net_flag_type="reservoir",
                poro_sat_basis=ctx.poro_sat_basis_lower,
            )
        except Exception as exc:
            logger.debug(f"Could not upscale well '{w.name}': {exc}")
            continue

        if blk.empty:
            continue

        if "WELL_NAME" not in blk.columns:
            blk.insert(0, "WELL_NAME", w.name)
        blk["DEPTH_UOM"] = w.depth_uom
        blocked_by_well[w.name] = blk
        blocked_dfs.append(blk)

        bias = compute_upscaling_bias_qc(
            fine_df=w.df,
            blocked_df=blk,
            depth_col="DEPTH",
            zone_col="ZONES" if "ZONES" in w.df.columns else None,
            phi_col=w.poro_col,
            sw_col=w.sw_col,
            perm_col=w.perm_col,
            well_name=w.name,
        )
        if not bias.empty:
            bias_dfs.append(bias)

        if ctx.options.include_qc_plots:
            png_bytes = _render_upscaling_qc_plot(
                well_name=w.name,
                fine_df=w.df,
                blocked_df=blk,
                poro_col=w.poro_col,
                sw_col=w.sw_col,
                perm_col=w.perm_col,
                bias_df=bias,
            )
            if png_bytes:
                qc_pngs[w.name] = png_bytes

    blocked_all = (
        pd.concat(blocked_dfs, ignore_index=True) if blocked_dfs else pd.DataFrame()
    )
    bias_all = pd.concat(bias_dfs, ignore_index=True) if bias_dfs else pd.DataFrame()
    return blocked_all, blocked_by_well, bias_all, qc_pngs


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _build_shf_formula_expression(
    eq_form: str,
    a: Optional[float],
    b: Optional[float],
    c: Optional[float],
    sw_min: Optional[float],
    poro_name: str,
) -> str:
    """Build a copy-pasteable formula string for Petrel Property Calculator / documentation."""
    eq_l = str(eq_form or "leverett_j").strip().lower()
    a_s = f"{a:.5g}" if a is not None else "a"
    b_s = f"{b:.5g}" if b is not None else "b"
    c_s = f"{c:.5g}" if c is not None else "c"
    sw_min_s = f"{sw_min:.4f}" if sw_min is not None else "0.0"

    if "skelt" in eq_l:
        return f"Sw = clip(1 - {a_s} * exp(-({b_s} / (H + {c_s}))^d), {sw_min_s}, 1.0)"
    if "lambda" in eq_l or "brooks" in eq_l:
        return f"Sw = clip({sw_min_s} + (1 - {sw_min_s}) * ({a_s} / Pc)^({b_s}), {sw_min_s}, 1.0)"
    if "pseudo" in eq_l and "height" in eq_l:
        if b is not None and b > 0:
            return f"Sw = clip({sw_min_s} + (1 - {sw_min_s}) * ({a_s} / (H * sqrt(K / {poro_name})))^(1 / {b_s}), {sw_min_s}, 1.0)"
        return f"Sw = clip({sw_min_s} + (1 - {sw_min_s}) * ({a_s} * (H * sqrt(K / {poro_name}))^({b_s})), {sw_min_s}, 1.0)"
    if b is not None and b > 0:
        return f"Sw = clip({sw_min_s} + (1 - {sw_min_s}) * ({a_s} / J)^(1 / {b_s}), {sw_min_s}, 1.0)"
    return f"Sw = clip({sw_min_s} + (1 - {sw_min_s}) * ({a_s} * J^({b_s})), {sw_min_s}, 1.0)"


def _extract_shf_fluid_and_fwl_context(ctx: DeliverablesContext) -> Dict[str, Any]:
    """Extract normalized SHF equation metadata, fluid gradients, IFT/theta, and FWL settings."""
    shf_raw = ctx.shf_params or {}
    shf_inner = (
        dict(shf_raw.get("shfParams"))
        if isinstance(shf_raw.get("shfParams"), dict)
        else dict(shf_raw)
    )

    eq_form = str(
        shf_inner.get("modelType")
        or shf_raw.get("modelType")
        or shf_inner.get("equation_form")
        or "leverett_j"
    )
    cal_src = str(
        shf_inner.get("calibrationSource")
        or shf_raw.get("calibration_source")
        or "scal"
    ).upper()
    fluid_sys = str(
        shf_inner.get("fluidSystem") or shf_inner.get("fluid_type") or "oil"
    ).upper()

    ift = _safe_float(
        shf_inner.get("ift") or shf_inner.get("iftDynesCm") or shf_raw.get("ift"),
        30.0 if fluid_sys != "GAS" else 50.0,
    )
    theta_deg = _safe_float(
        shf_inner.get("theta")
        or shf_inner.get("contactAngleDeg")
        or shf_raw.get("theta"),
        30.0 if fluid_sys != "GAS" else 0.0,
    )
    ift_cos_theta = (
        round(float(ift) * abs(math.cos(math.radians(float(theta_deg)))), 4)
        if ift is not None and theta_deg is not None
        else None
    )

    gw_raw = _safe_float(shf_inner.get("gw"))
    ghc_raw = _safe_float(shf_inner.get("ghc"))
    if gw_raw is None:
        gw_psi_ft = 0.4335
        ghc_psi_ft = 0.32 if fluid_sys != "GAS" else 0.08
    elif 0.80 <= gw_raw <= 1.35:
        gw_psi_ft = gw_raw * GCC_TO_PSI_PER_FT
        ghc_gcc = (
            ghc_raw if ghc_raw is not None else (0.75 if fluid_sys != "GAS" else 0.20)
        )
        ghc_psi_ft = ghc_gcc * GCC_TO_PSI_PER_FT
    elif gw_raw > 1.35:
        gw_psi_ft = gw_raw * 0.3048
        ghc_psi_ft = (
            (ghc_raw * 0.3048)
            if ghc_raw is not None
            else (0.32 if fluid_sys != "GAS" else 0.08)
        )
    else:
        gw_psi_ft = gw_raw
        ghc_psi_ft = (
            ghc_raw if ghc_raw is not None else (0.32 if fluid_sys != "GAS" else 0.08)
        )

    delta_rho_gcc = (
        round((gw_psi_ft - ghc_psi_ft) / GCC_TO_PSI_PER_FT, 4)
        if gw_psi_ft is not None and ghc_psi_ft is not None
        else None
    )
    gw_out = ctx.units.gradient_from_psi_per_ft(gw_psi_ft)
    ghc_out = ctx.units.gradient_from_psi_per_ft(ghc_psi_ft)
    delta_rho_out = ctx.units.density_from_gcc(delta_rho_gcc)

    fwl_m = _safe_float(
        shf_inner.get("fwl")
        or shf_inner.get("fwlTvdss")
        or shf_raw.get("fwl_depth")
        or shf_raw.get("fwl")
    )
    fwl_source = "SHF_MODULE_PARAMS" if fwl_m is not None else "UNSPECIFIED"
    if fwl_m is None:
        fwl_cands: List[float] = []
        for w in ctx.wells:
            if not w.fluid_contacts.empty:
                for _, crow in w.fluid_contacts.iterrows():
                    cname = (
                        str(crow.get("contact_type") or crow.get("name") or "")
                        .strip()
                        .upper()
                    )
                    if "FWL" in cname:
                        tvdss_v = _safe_float(crow.get("tvdss"))
                        if tvdss_v is not None:
                            fwl_cands.append(tvdss_v)
        if fwl_cands:
            fwl_m = float(np.median(fwl_cands))
            fwl_source = "FLUID_CONTACTS_DB"

    fwl_by_zone = (
        shf_inner.get("fwlByZone")
        if isinstance(shf_inner.get("fwlByZone"), dict)
        else {}
    )
    goc_by_zone = (
        shf_inner.get("gocByZone")
        if isinstance(shf_inner.get("gocByZone"), dict)
        else {}
    )
    fluid_by_zone = (
        shf_inner.get("fluidSystemByZone")
        if isinstance(shf_inner.get("fluidSystemByZone"), dict)
        else {}
    )
    zone_groups = shf_inner.get("zoneGroups") or shf_inner.get("zone_groups") or []
    if not isinstance(zone_groups, list):
        zone_groups = []

    return {
        "shf_raw": shf_raw,
        "shf_inner": shf_inner,
        "eq_form": eq_form,
        "cal_src": cal_src,
        "fluid_sys": fluid_sys,
        "ift": ift,
        "theta_deg": theta_deg,
        "ift_cos_theta": ift_cos_theta,
        "gw_out": gw_out,
        "ghc_out": ghc_out,
        "delta_rho_out": delta_rho_out,
        "fwl_m": fwl_m,
        "fwl_source": fwl_source,
        "fwl_by_zone": fwl_by_zone,
        "goc_by_zone": goc_by_zone,
        "fluid_by_zone": fluid_by_zone,
        "zone_groups": zone_groups,
    }


def build_shf_compartments_table(ctx: DeliverablesContext) -> pd.DataFrame:
    """Build compartment/zone-level FWL & Fluid Properties companion table for Static Model SHF.

    Decouples hydraulic compartment boundaries (FWL, GOC, fluid gradients) from rock-type
    capillary curve shapes (`build_shf_parameter_table`), deduplicating custom hydraulic
    zone groups against their member zones.
    """
    info = _extract_shf_fluid_and_fwl_context(ctx)
    fwl_by_zone: Dict[str, Any] = info["fwl_by_zone"]
    goc_by_zone: Dict[str, Any] = info["goc_by_zone"]
    fluid_by_zone: Dict[str, Any] = info["fluid_by_zone"]
    zone_groups: List[Any] = info["zone_groups"]
    default_fwl_m: Optional[float] = info["fwl_m"]
    default_fwl_src: str = info["fwl_source"]

    grouped_members_upper: set[str] = set()
    rows: List[Dict[str, Any]] = []

    def _append_comp_row(
        comp_name: str,
        member_zones: List[str],
        z_fwl_m: Optional[float],
        z_goc_m: Optional[float],
        z_fluid: str,
        src_lbl: str,
    ) -> None:
        fwl_out = ctx.units.format_tvdss(z_fwl_m, source_uom="m")
        goc_out = ctx.units.format_tvdss(z_goc_m, source_uom="m")
        rows.append(
            {
                "COMPARTMENT": comp_name,
                "MEMBER_ZONES": ", ".join(member_zones) if member_zones else comp_name,
                "FLUID_SYSTEM": str(z_fluid or info["fluid_sys"]).upper(),
                "FWL_TVDSS": round(float(fwl_out), 3) if fwl_out is not None else None,
                "GOC_TVDSS": round(float(goc_out), 3) if goc_out is not None else None,
                "WATER_GRADIENT": round(info["gw_out"], 5)
                if info["gw_out"] is not None
                else None,
                "HC_GRADIENT": round(info["ghc_out"], 5)
                if info["ghc_out"] is not None
                else None,
                "FLUID_DENSITY_DIFF": round(info["delta_rho_out"], 4)
                if info["delta_rho_out"] is not None
                else None,
                "IFT": round(info["ift"], 3) if info["ift"] is not None else None,
                "THETA_DEG": round(info["theta_deg"], 2)
                if info["theta_deg"] is not None
                else None,
                "IFT_COS_THETA": info["ift_cos_theta"],
                "DEPTH_UOM": ctx.units.depth_unit,
                "GRADIENT_UOM": ctx.units.gradient_unit,
                "DENSITY_UOM": ctx.units.density_unit,
                "TVDSS_SIGN": ctx.units.tvdss_sign,
                "FWL_SOURCE": src_lbl,
            }
        )

    for grp in zone_groups:
        if not isinstance(grp, dict):
            continue
        g_name = str(grp.get("name") or "").strip()
        g_zones = [str(z).strip() for z in (grp.get("zones") or []) if str(z).strip()]
        if not g_name or not g_zones:
            continue
        for gz in g_zones:
            grouped_members_upper.add(gz.upper())
        z_fwl = _safe_float(fwl_by_zone.get(g_name))
        if z_fwl is None:
            for gz in g_zones:
                z_fwl = _safe_float(fwl_by_zone.get(gz))
                if z_fwl is not None:
                    break
        z_goc = _safe_float(goc_by_zone.get(g_name))
        z_fl = str(fluid_by_zone.get(g_name) or info["fluid_sys"]).upper()
        _append_comp_row(
            comp_name=g_name,
            member_zones=g_zones,
            z_fwl_m=z_fwl if z_fwl is not None else default_fwl_m,
            z_goc_m=z_goc,
            z_fluid=z_fl,
            src_lbl="SHF_HYDRAULIC_GROUP" if z_fwl is not None else default_fwl_src,
        )

    seen_comps_upper = {r["COMPARTMENT"].upper() for r in rows}
    for zk, zv in fwl_by_zone.items():
        zk_s = str(zk).strip()
        if (
            not zk_s
            or zk_s.upper() in grouped_members_upper
            or zk_s.upper() in seen_comps_upper
        ):
            continue
        z_fwl = _safe_float(zv, default_fwl_m)
        z_goc = _safe_float(goc_by_zone.get(zk_s))
        z_fl = str(fluid_by_zone.get(zk_s) or info["fluid_sys"]).upper()
        _append_comp_row(
            comp_name=zk_s,
            member_zones=[zk_s],
            z_fwl_m=z_fwl,
            z_goc_m=z_goc,
            z_fluid=z_fl,
            src_lbl="SHF_ZONE_FWL",
        )
        seen_comps_upper.add(zk_s.upper())

    if not rows:
        _append_comp_row(
            comp_name="ALL_ZONES",
            member_zones=["ALL_ZONES"],
            z_fwl_m=default_fwl_m,
            z_goc_m=_safe_float(info["shf_inner"].get("goc")),
            z_fluid=info["fluid_sys"],
            src_lbl=default_fwl_src,
        )

    return pd.DataFrame(rows)


def build_shf_parameter_table(
    ctx: DeliverablesContext,
    satnum_map: Optional[Dict[int, int]] = None,
) -> pd.DataFrame:
    """Build Rock-Type-indexed Saturation-Height Function (SHF) Parameter Table.

    Produces one clean row per ``ROCK_TYPE`` (mirroring ``k_phi_Transforms_by_RT``) rather
    than duplicating identical capillary parameters across every zone. Per-zone/compartment
    FWL and fluid gradients live in :func:`build_shf_compartments_table`, while ``FWL_TVDSS``
    records the global/median reference FWL and ``FWL_SCOPE`` discloses whether FWLs vary
    by compartment.
    """
    info = _extract_shf_fluid_and_fwl_context(ctx)
    shf_raw = info["shf_raw"]
    shf_inner = info["shf_inner"]
    eq_form = info["eq_form"]
    cal_src = info["cal_src"]
    fluid_sys = info["fluid_sys"]
    ift = info["ift"]
    theta_deg = info["theta_deg"]
    ift_cos_theta = info["ift_cos_theta"]
    gw_out = info["gw_out"]
    ghc_out = info["ghc_out"]
    delta_rho_out = info["delta_rho_out"]
    fwl_m = info["fwl_m"]
    fwl_by_zone = info["fwl_by_zone"]

    # Extract per-rock-type fits if saved (supports flat dicts OR nested MultiWellShf fits_swn / fits blobs)
    raw_fits_blob = (
        shf_raw.get("fits")
        or shf_inner.get("fits")
        or shf_inner.get("jFits")
        or shf_raw.get("jFits")
        or {}
    )
    used_swn_fits = True
    raw_fits: Dict[str, Any] = {}
    if isinstance(raw_fits_blob, dict):
        if isinstance(raw_fits_blob.get("fits_swn"), dict):
            raw_fits = raw_fits_blob["fits_swn"]
            used_swn_fits = True
        elif isinstance(raw_fits_blob.get("fits"), dict):
            raw_fits = raw_fits_blob["fits"]
            j_sat_mode = (
                str(
                    raw_fits_blob.get("j_sat_mode")
                    or shf_inner.get("jSatMode")
                    or "swn"
                )
                .strip()
                .lower()
            )
            used_swn_fits = j_sat_mode != "sw"
        else:
            raw_fits = {
                k: v
                for k, v in raw_fits_blob.items()
                if isinstance(v, dict) and ("a" in v or "b" in v)
            }
            j_sat_mode = str(shf_inner.get("jSatMode") or "swn").strip().lower()
            used_swn_fits = j_sat_mode != "sw"

    # Discover active rock types from wells so uncalibrated RTs are transparently disclosed
    discovered_rts: List[int] = []
    for w in ctx.wells:
        if w.rock_flag_col and w.rock_flag_col in w.df.columns:
            vals = (
                pd.to_numeric(w.df[w.rock_flag_col], errors="coerce")
                .dropna()
                .round()
                .astype(int)
            )
            discovered_rts.extend(v for v in vals.unique().tolist() if v > 0)
    discovered_rts = sorted(set(discovered_rts))

    if isinstance(raw_fits, dict) and raw_fits:
        rt_items = list(raw_fits.items())
        present_rt_ints = set()
        for rk, _ in rt_items:
            try:
                present_rt_ints.add(int(float(rk)))
            except (TypeError, ValueError):
                pass
        for rt in discovered_rts:
            if rt not in present_rt_ints:
                rt_items.append((str(rt), {}))
    elif discovered_rts:
        rt_items = [(str(rt), {}) for rt in discovered_rts]
    else:
        rt_items = [("GLOBAL", {})]

    comp_df = build_shf_compartments_table(ctx)
    n_comps = int(len(comp_df))
    distinct_fwls = (
        comp_df["FWL_TVDSS"].dropna().unique().tolist()
        if not comp_df.empty and "FWL_TVDSS" in comp_df.columns
        else []
    )
    if len(distinct_fwls) > 1 or (fwl_by_zone and n_comps > 1):
        fwl_scope = (
            f"BY_COMPARTMENT ({n_comps} compartments — see SHF_Compartments_FWL)"
        )
        ref_fwl_out = (
            float(np.median(distinct_fwls))
            if distinct_fwls
            else ctx.units.format_tvdss(fwl_m, source_uom="m")
        )
    else:
        fwl_scope = "GLOBAL"
        ref_fwl_out = (
            float(distinct_fwls[0])
            if distinct_fwls
            else ctx.units.format_tvdss(fwl_m, source_uom="m")
        )

    rows: List[Dict[str, Any]] = []
    for rt_key, fit_obj in rt_items:
        fit_d = fit_obj if isinstance(fit_obj, dict) else {}
        try:
            rt_int: Optional[int] = int(float(rt_key))
        except (TypeError, ValueError):
            rt_int = None

        a_val = _safe_float(fit_d.get("a"))
        b_val = _safe_float(fit_d.get("b"))
        c_val = _safe_float(fit_d.get("c"))
        default_sw_min = 0.05 if used_swn_fits else 0.0
        sw_min = (
            _safe_float(
                fit_d.get("sw_min")
                or fit_d.get("swirr")
                or fit_d.get("swirr_calc")
                or shf_inner.get("sw_min"),
                default_sw_min,
            )
            if used_swn_fits
            # Sw-domain fit: Sw = Swr + (1 - Swr) * (a / J)^(1/b) with the fitted Swr
            # (0.0 for legacy fits without it). SW_MIN feeds validators, uncertainty and dynamic model.
            else _safe_float(fit_d.get("swr"), 0.0)
        )
        rmse_val = _safe_float(fit_d.get("rmse"))
        is_calibrated = a_val is not None and b_val is not None

        satnum_val = (
            satnum_map.get(rt_int, rt_int)
            if (satnum_map is not None and rt_int is not None)
            else rt_int
        )

        rows.append(
            {
                "ROCK_TYPE": rt_int if rt_int is not None else str(rt_key),
                "SATNUM": satnum_val,
                "EQUATION_FORM": eq_form,
                "CALIBRATION_SOURCE": cal_src
                if is_calibrated
                else "UNSPECIFIED_FALLBACK",
                "FLUID_SYSTEM": fluid_sys,
                "A": round(a_val, 6) if a_val is not None else None,
                "B": round(b_val, 6) if b_val is not None else None,
                "C": round(c_val, 6) if c_val is not None else None,
                "SW_MIN": round(sw_min, 4) if sw_min is not None else None,
                "RMSE": round(rmse_val, 5) if rmse_val is not None else None,
                "FWL_SCOPE": fwl_scope,
                "FWL_TVDSS": round(float(ref_fwl_out), 3)
                if ref_fwl_out is not None
                else None,
                "WATER_GRADIENT": round(gw_out, 5) if gw_out is not None else None,
                "HC_GRADIENT": round(ghc_out, 5) if ghc_out is not None else None,
                "FLUID_DENSITY_DIFF": round(delta_rho_out, 4)
                if delta_rho_out is not None
                else None,
                "IFT": round(ift, 3) if ift is not None else None,
                "THETA_DEG": round(theta_deg, 2) if theta_deg is not None else None,
                "IFT_COS_THETA": ift_cos_theta,
                "PORO_SAT_BASIS": ctx.poro_sat_basis,
                "DEPTH_UOM": ctx.units.depth_unit,
                "GRADIENT_UOM": ctx.units.gradient_unit,
                "DENSITY_UOM": ctx.units.density_unit,
                "FORMULA_EXPRESSION": _build_shf_formula_expression(
                    eq_form, a_val, b_val, c_val, sw_min, ctx.primary_poro_name
                ),
            }
        )

    return pd.DataFrame(rows)


def generate_upscaling_qc_spec_md(
    ctx: DeliverablesContext,
    ressum_wz_df: pd.DataFrame,
    bias_qc_df: pd.DataFrame,
    shf_df: pd.DataFrame,
) -> str:
    """Generate a 1-Page Static Model Upscaling & QC Handover Specification (Markdown)."""
    poro_c = ctx.primary_poro_name
    sw_c = ctx.primary_sw_name
    perm_c = next((w.perm_col for w in ctx.wells if w.perm_col), "PERM_TRANS")
    vsh_c = next((w.vsh_col for w in ctx.wells if w.vsh_col), "VSHALE")
    rt_c = next((w.rock_flag_col for w in ctx.wells if w.rock_flag_col), "ROCK_FLAG")

    vsh_cut, phi_cut, sw_cut, perm_cut = ctx.resolve_well_cutoffs(
        ctx.wells[0] if ctx.wells else None
    )

    n_fail = (
        int((bias_qc_df["QC_STATUS"] == "FAIL").sum())
        if not bias_qc_df.empty and "QC_STATUS" in bias_qc_df.columns
        else 0
    )
    n_warn = (
        int((bias_qc_df["QC_STATUS"] == "WARN").sum())
        if not bias_qc_df.empty and "QC_STATUS" in bias_qc_df.columns
        else 0
    )
    n_pass = (
        int((bias_qc_df["QC_STATUS"] == "PASS").sum())
        if not bias_qc_df.empty and "QC_STATUS" in bias_qc_df.columns
        else 0
    )

    bias_table_lines = ["_No upscaling bias rows computed._"]
    if not bias_qc_df.empty:
        bias_table_lines = [
            "| Well | Zone | Cells | Δφ (%) | ΔSw (s.u.) | ΔHCPV (%) | Status | Notes |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |",
        ]
        for _, r in bias_qc_df.head(25).iterrows():
            dphi = (
                f"{r['DELTA_PHI_REL_PCT']:+.1f}%"
                if pd.notna(r.get("DELTA_PHI_REL_PCT"))
                else "—"
            )
            dsw = f"{r['DELTA_SW_SU']:+.3f}" if pd.notna(r.get("DELTA_SW_SU")) else "—"
            dhcpv = (
                f"{r['DELTA_HCPV_PCT']:+.1f}%"
                if pd.notna(r.get("DELTA_HCPV_PCT"))
                else "—"
            )
            bias_table_lines.append(
                f"| `{r['WELL_NAME']}` | {r['ZONE']} | {r['N_BLOCKED_CELLS']} | {dphi} | {dsw} | {dhcpv} | **{r['QC_STATUS']}** | {r['QC_NOTES']} |"
            )

    cell_sz = ctx.options.cell_size or 2.0
    perm_cut_str = f", `PERM >= {perm_cut} mD`" if perm_cut is not None else ""

    return rf"""# Static Model Upscaling & QC Specification — `{ctx.project_name}`

> **Basis Contract:** {ctx.basis_contract_banner}
> **Unit System:** `{ctx.units.unit_system}` (Depth: `{ctx.units.depth_unit}`, Pressure/Pc: `{ctx.units.pressure_unit}`, Gradient: `{ctx.units.gradient_unit}`, Perm: `{ctx.units.perm_unit}`, KH: `{ctx.units.kh_unit}`)
> **TVDSS Sign Convention:** `{ctx.units.tvdss_sign}` (`TVDSS = TVD - Datum` if `positive_down`; negated elevation if `negative_down`)
> **Generated by:** `quick_pp v{quick_pp_version}`

---

## 1. Mandatory Log-to-Grid Upscaling Rules (Fine CPI → {cell_sz:g} {ctx.units.depth_unit} Cells)

| Property | Exported Mnemonic | Required Upscaling Algorithm | Weighting / Notes |
| :--- | :--- | :--- | :--- |
| **Porosity** | `{poro_c}` | **Arithmetic** average | Thickness-weighted ($\sum \phi_i h_i / \sum h_i$). |
| **Shale / Clay Volume** | `{vsh_c}` | **Arithmetic** average | Thickness-weighted. |
| **Net-to-Gross (Grid/Sim)** | `NTG_RES` | **Arithmetic** average of `RES_FLAG` | **Flow capacity ONLY (`VSH`, `{poro_c}`{perm_cut_str}) — NO `Sw` cutoff!** Keeps water-leg aquifers active in dynamic simulation. |
| **Net Pay (Volumetrics)** | `NTG_PAY` / `PAY_FLAG` | **Reporting only** | Adds `{sw_c} < {sw_cut}`. **Never** use `NTG_PAY` to zero out simulator cells below OWC/FWL. |
| **Water Saturation** | `{sw_c}` / `SW_SHF` | **Pore-Volume Weighted Arithmetic** | $\overline{{S_w}} = \sum ({poro_c} \cdot S_w \cdot h) / \sum ({poro_c} \cdot h)$ — never unweighted arithmetic. Populate 3D grid via **SHF Parameter Table**, not direct log interpolation. |
| **Horizontal Permeability ($k_h$)** | `{perm_c}_ARITH` / `{perm_c}_GEOM` | **Arithmetic** (layered clastics) or **Geometric** (heterogeneous/carbonates); Cardwell-Parsons $\omega = {ctx.options.perm_omega:g}$ | Primary blocked curve `{perm_c}` uses `{ctx.options.perm_upscale_method}`. |
| **Vertical Permeability ($k_v$)** | `{perm_c}_HARM` | **Harmonic** average | Flow perpendicular to bedding; anisotropy ratio exported as `KV_KH_RATIO`. |
| **Rock Type / Saturation Region** | `{rt_c}` / `SATNUM` | **Most-of (Mode)** | Thickness-weighted majority vote within each cell. |

---

## 2. Active Petrophysical Cutoffs & Scope

- **Net Reservoir (`RES_FLAG` → `NTG_RES`)**: `{vsh_c} < {vsh_cut}`, `{poro_c} > {phi_cut}`{perm_cut_str}
- **Net Pay (`PAY_FLAG` → `NTG_PAY`, Volumetrics Only)**: `RES_FLAG == 1` AND `{sw_c} < {sw_cut}`
- **Wells Included**: {len(ctx.wells)} ({", ".join(f"`{w.name}`" for w in ctx.wells[:10])}{" ..." if len(ctx.wells) > 10 else ""})
- **SHF Parameter Rows**: {len(shf_df)} | **Well × Zone Summary Rows**: {len(ressum_wz_df)}

---

## 3. Well-to-Grid Upscaling Bias QC Summary

Gate Thresholds: **WARN** at $|\Delta S_w| \ge 0.03$ v/v (3 s.u.), thin-bed $|\Delta\phi|/\phi \ge 5\%$, or $|\Delta\text{{HCPV}}| \ge 2\%$; **FAIL** at $|\Delta S_w| \ge 0.05$ v/v (5 s.u.) or $|\Delta\text{{HCPV}}| \ge 5\%$.

- **Result Tally**: `{n_pass}` PASS | `{n_warn}` WARN | `{n_fail}` FAIL

{chr(10).join(bias_table_lines)}

---

## 4. Geomodeler Sign-Off Checklist Before Freezing the 3D Grid

1. Confirm 3D grid cells use **`{poro_c}` / `{sw_c}`** consistently with Dynamic Model SCAL tables (no `PHIT` vs. `PHIE` mixing).
2. Confirm **`NTG_RES`** (not `NTG_PAY`) is assigned to grid `NTG` so water-leg aquifer cells remain active.
3. Verify Well-to-Grid QC histograms (`qc_plots/upscaling_qc_*.png`) and re-check raw CPI vs. blocked well cells vs. 3D populated grid properties.
4. Reconcile Static SHF STOIIP against Dynamic `SWOF`/`JFUNC` initialization within **2–5%** before sign-off.
"""


def build_core_calibration_audit(ctx: DeliverablesContext) -> pd.DataFrame:
    """Build per-well Core-to-Log Calibration, Overburden/Klinkenberg Shift & Exclusion Audit table."""
    excl_by_well: Dict[str, List[Dict[str, Any]]] = {}
    for ex in ctx.core_exclusions:
        if isinstance(ex, dict) and ex.get("well_name"):
            excl_by_well.setdefault(str(ex["well_name"]), []).append(ex)

    rows: List[Dict[str, Any]] = []
    for w in ctx.wells:
        df = w.df
        if df.empty:
            continue

        n_cpore = int(df["CPORE"].notna().sum()) if "CPORE" in df.columns else 0
        n_cperm = int(df["CPERM"].notna().sum()) if "CPERM" in df.columns else 0
        w_excl = excl_by_well.get(w.name, [])
        if n_cpore == 0 and n_cperm == 0 and not w_excl:
            continue

        phi_r2 = np.nan
        phi_rmse = np.nan
        if n_cpore >= 3 and w.poro_col and w.poro_col in df.columns:
            cp = pd.to_numeric(df["CPORE"], errors="coerce").to_numpy(dtype=float)
            cp = np.where(cp > 1.0, cp / 100.0, cp)
            lp = pd.to_numeric(df[w.poro_col], errors="coerce").to_numpy(dtype=float)
            m = np.isfinite(cp) & np.isfinite(lp)
            if np.sum(m) >= 3:
                ss_res = float(np.sum((cp[m] - lp[m]) ** 2))
                ss_tot = float(np.sum((cp[m] - np.mean(cp[m])) ** 2))
                phi_r2 = (
                    round(float(1.0 - ss_res / ss_tot), 4) if ss_tot > 1e-12 else np.nan
                )
                phi_rmse = round(float(np.sqrt(np.mean((cp[m] - lp[m]) ** 2))), 4)

        k_r2_log = np.nan
        k_rmse_log = np.nan
        if n_cperm >= 3 and w.perm_col and w.perm_col in df.columns:
            ck = pd.to_numeric(df["CPERM"], errors="coerce").to_numpy(dtype=float)
            lk = pd.to_numeric(df[w.perm_col], errors="coerce").to_numpy(dtype=float)
            m = np.isfinite(ck) & np.isfinite(lk) & (ck > 0) & (lk > 0)
            if np.sum(m) >= 3:
                lck, llk = np.log10(ck[m]), np.log10(lk[m])
                ss_res = float(np.sum((lck - llk) ** 2))
                ss_tot = float(np.sum((lck - np.mean(lck)) ** 2))
                k_r2_log = (
                    round(float(1.0 - ss_res / ss_tot), 4) if ss_tot > 1e-12 else np.nan
                )
                k_rmse_log = round(float(np.sqrt(np.mean((lck - llk) ** 2))), 4)

        poro_nobp_ratio = np.nan
        if "CPORE" in df.columns and "CPORE_AMB" in df.columns:
            r_p = pd.to_numeric(df["CPORE"], errors="coerce") / pd.to_numeric(
                df["CPORE_AMB"], errors="coerce"
            ).replace(0, np.nan)
            r_p = r_p.replace([np.inf, -np.inf], np.nan).dropna()
            if not r_p.empty:
                poro_nobp_ratio = round(float(r_p.median()), 4)

        perm_nobp_ratio = np.nan
        if "CPERM" in df.columns and "CPERM_AIR" in df.columns:
            r_k = pd.to_numeric(df["CPERM"], errors="coerce") / pd.to_numeric(
                df["CPERM_AIR"], errors="coerce"
            ).replace(0, np.nan)
            r_k = r_k.replace([np.inf, -np.inf], np.nan).dropna()
            if not r_k.empty:
                perm_nobp_ratio = round(float(r_k.median()), 4)

        excl_notes = "; ".join(
            f"@{ex.get('depth')} ({ex.get('note') or 'excluded'})" for ex in w_excl[:10]
        )
        rows.append(
            {
                "WELL_NAME": w.name,
                "CORE_PORO_PLUGS": n_cpore,
                "CORE_PERM_PLUGS": n_cperm,
                "MANUAL_EXCLUSIONS_COUNT": len(w_excl),
                "EXCLUSION_NOTES": excl_notes,
                "PORO_CURVE_COMPARED": w.poro_col or "",
                "CORE_LOG_PORO_R2": phi_r2,
                "CORE_LOG_PORO_RMSE": phi_rmse,
                "PERM_CURVE_COMPARED": w.perm_col or "",
                "CORE_LOG_LOG10K_R2": k_r2_log,
                "CORE_LOG_LOG10K_RMSE": k_rmse_log,
                "PORO_NOBP_TO_AMB_RATIO": poro_nobp_ratio,
                "PERM_NOBP_TO_AIR_RATIO": perm_nobp_ratio,
            }
        )

    return pd.DataFrame(rows)


def build_static_model_deliverables(
    ctx: DeliverablesContext,
    satnum_map: Optional[Dict[int, int]] = None,
) -> StaticDeliverablesBundle:
    """Orchestrate all Static Model (Geomodeler) deliverables from the SSOT context."""
    wz_df, wzrt_df = build_static_reservoir_summaries(ctx)
    shf_df = build_shf_parameter_table(ctx, satnum_map=satnum_map)
    shf_comp_df = build_shf_compartments_table(ctx)
    blocked_all, blocked_by_well, bias_qc_df, qc_pngs = build_blocked_logs_and_bias_qc(
        ctx
    )
    spec_md = generate_upscaling_qc_spec_md(ctx, wz_df, bias_qc_df, shf_df)

    return StaticDeliverablesBundle(
        ressum_well_zone_df=wz_df,
        ressum_well_zone_rt_df=wzrt_df,
        shf_table_df=shf_df,
        shf_compartments_df=shf_comp_df,
        blocked_logs_df=blocked_all,
        blocked_by_well=blocked_by_well,
        upscaling_bias_qc_df=bias_qc_df,
        upscaling_qc_spec_md=spec_md,
        qc_plot_pngs=qc_pngs,
    )
