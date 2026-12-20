"""Reservoir summary, net-to-gross cutoffs, log upscaling, and volumetric calculations.

Provides deterministic and Monte Carlo stochastic reservoir summaries, interval
flagging, sensitivity cutoff analysis, and arithmetic/geometric/harmonic log
blocking.
"""

import random
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import truncnorm

from quick_pp import logger
from quick_pp.uncertainty import (
    calc_stochastic_reservoir_summary,
    mc_volumetric_uncertainty,
    run_log_uncertainty,
)

__all__ = [
    "arith_upscale",
    "block_logs",
    "calc_reservoir_summary",
    "calc_reservoir_summary_wide",
    "calc_stochastic_reservoir_summary",
    "calculate_volume",
    "cardwell_parsons_bounds",
    "cutoffs_analysis",
    "expand_blocked_logs",
    "flag_interval",
    "geom_upscale",
    "harm_upscale",
    "majority_upscale",
    "mc_volumetric_method",
    "mc_volumetric_uncertainty",
    "plot_upscaled_logs",
    "pore_volume_upscale",
    "power_law_upscale",
    "run_log_uncertainty",
    "select_tvd_for_thickness",
    "sensitivity_analysis",
    "upscale_logs",
    "upscale_permeability",
    "volumetric_method",
]


def _weighted_zone_metrics(group: pd.DataFrame, omega: float = 0.33) -> pd.Series:
    """Compute thickness-weighted and pore-volume-weighted petrophysical averages for a zone.

    For valid samples with thickness $h_i$, the averages are:

    $$
    \\bar{x}_h=\\frac{\\sum_i x_i h_i}{\\sum_i h_i},\\qquad
    \\overline{S_w}_{PV}=\\frac{\\sum_i\\phi_{t,i}S_{w,i}h_i}
                              {\\sum_i\\phi_{t,i}h_i},\\qquad
    \\overline{BVHC}_h=
    \\frac{\\sum_i\\phi_{t,i}(1-S_{w,i})h_i}{\\sum_i h_i}
    $$

    Permeability upscaling proxies are

    $$
    k_A=\\frac{\\sum_i k_i h_i}{\\sum_i h_i},\\qquad
    k_G=\\exp\\!\\left(\\frac{\\sum_i h_i\\ln k_i}{\\sum_i h_i}\\right),\\qquad
    k_H=\\frac{\\sum_i h_i}{\\sum_i h_i/k_i},\\qquad
    k_\\omega=\\left(\\frac{\\sum_i h_i k_i^\\omega}{\\sum_i h_i}\\right)^{1/\\omega}
    $$

    The geometric and harmonic means use only positive permeability samples.
    At $\\omega=0$, the power mean is evaluated by its geometric-mean limit.
    The implementation uses these averaging proxies; they are not a substitute
    for flow-based upscaling.

    References:
        Cardwell, W.T., Jr., and Parsons, R.L. (1945). Average Permeabilities
        of Heterogeneous Oil Sands. Transactions of the AIME, 160(1), 34-42.
        https://doi.org/10.2118/945034-g
    """
    h = group["h"].to_numpy(dtype=float)
    vsh = group["vshale"].to_numpy(dtype=float)
    phi = group["phit"].to_numpy(dtype=float)
    sw = group["swt"].to_numpy(dtype=float)
    bvhc = group["bvhc"].to_numpy(dtype=float)
    perm = group["perm"].to_numpy(dtype=float)

    def _thick_mean(vals: np.ndarray) -> float:
        mask = np.isfinite(vals) & np.isfinite(h) & (h > 0)
        if not np.any(mask):
            return np.nan
        return float(np.sum(vals[mask] * h[mask]) / np.sum(h[mask]))

    av_vshale = _thick_mean(vsh)
    av_phit = _thick_mean(phi)
    av_bvhc = _thick_mean(bvhc)

    # Pore-volume weighted water saturation: sum(phi * sw * h) / sum(phi * h)
    pv_mask = np.isfinite(phi) & np.isfinite(sw) & np.isfinite(h) & (h > 0)
    if np.any(pv_mask):
        pv = phi[pv_mask] * h[pv_mask]
        pv_sum = float(np.sum(pv))
        if pv_sum > 0:
            av_swt = float(np.sum(pv * sw[pv_mask]) / pv_sum)
        else:
            av_swt = _thick_mean(sw)
    else:
        av_swt = np.nan

    # Permeability upscaling proxies (thickness-weighted)
    perm_valid = np.isfinite(perm) & np.isfinite(h) & (h > 0)
    if np.any(perm_valid):
        av_perm_am = float(
            np.sum(perm[perm_valid] * h[perm_valid]) / np.sum(h[perm_valid])
        )
        kh_sum = float(np.sum(perm[perm_valid] * h[perm_valid]))
        perm_pos = perm_valid & (perm > 0)
        if np.any(perm_pos):
            h_pos = h[perm_pos]
            k_pos = perm[perm_pos]
            h_pos_sum = float(np.sum(h_pos))
            av_perm_gm = float(np.exp(np.sum(h_pos * np.log(k_pos)) / h_pos_sum))
            av_perm_hm = float(h_pos_sum / np.sum(h_pos / k_pos))
            omega_val = float(omega)
            if abs(omega_val) < 1e-6:
                av_perm_pw = av_perm_gm
            elif np.isclose(omega_val, 1.0, atol=1e-6):
                av_perm_pw = float(np.sum(k_pos * h_pos) / h_pos_sum)
            elif np.isclose(omega_val, -1.0, atol=1e-6):
                av_perm_pw = av_perm_hm
            else:
                av_perm_pw = float(
                    np.power(
                        np.sum(h_pos * np.power(k_pos, omega_val)) / h_pos_sum,
                        1.0 / omega_val,
                    )
                )
        else:
            av_perm_gm = 0.0
            av_perm_hm = 0.0
            av_perm_pw = 0.0
        kv_kh_ratio = float(av_perm_hm / av_perm_am) if av_perm_am > 0 else np.nan
    else:
        av_perm_am = np.nan
        av_perm_gm = np.nan
        av_perm_hm = np.nan
        av_perm_pw = np.nan
        kv_kh_ratio = np.nan
        kh_sum = np.nan

    # Integrated hydrocarbon pore volume thickness: sum(phi * (1 - sw) * h)
    hcpv_mask = np.isfinite(bvhc) & np.isfinite(h) & (h > 0)
    hcpv_thickness = (
        float(np.sum(bvhc[hcpv_mask] * h[hcpv_mask])) if np.any(hcpv_mask) else np.nan
    )

    return pd.Series(
        {
            "av_vshale": av_vshale,
            "av_phit": av_phit,
            "av_swt": av_swt,
            "av_bvhc": av_bvhc,
            "av_perm_am": av_perm_am,
            "av_perm_gm": av_perm_gm,
            "av_perm_hm": av_perm_hm,
            "av_perm_pw": av_perm_pw,
            "kv_kh_ratio": kv_kh_ratio,
            "kh_sum": kh_sum,
            "hcpv_thickness": hcpv_thickness,
        }
    )


# provenance: exempt
def select_tvd_for_thickness(
    candidates: list[tuple[str, pd.Series | np.ndarray | None]],
    *,
    tie_ratio: float = 0.99,
) -> tuple[Optional[pd.Series], str]:
    """Select the most complete valid vertical-depth curve (TVD or TVDSS) for TVT integration.

    A sparse ``TVD`` curve with only a handful of non-null points must not shadow a
    fully populated ``TVDSS`` curve (or vice versa). Candidates are validated for at
    least two finite samples and strictly positive depth span; the curve with the
    highest finite-sample coverage is chosen, preferring earlier candidates (e.g.
    ``TVD`` over ``TVDSS``) when coverage is within ``tie_ratio`` of the best.

    Args:
        candidates: Ordered sequence of ``(name, series_or_array)`` pairs.
        tie_ratio: Fraction of max valid coverage above which candidate order wins.

    Returns:
        ``(selected_series, "TVT")`` if a valid vertical-depth curve exists,
        otherwise ``(None, "MD")``.
    """
    valid: list[tuple[int, int, pd.Series]] = []
    for idx, (_name, raw) in enumerate(candidates):
        if raw is None:
            continue
        cand_s = (
            pd.to_numeric(raw, errors="coerce")
            if isinstance(raw, pd.Series)
            else pd.Series(pd.to_numeric(raw, errors="coerce"), dtype=float)
        )
        arr = cand_s.to_numpy(dtype=float)
        valid_n = int(np.isfinite(arr).sum())
        if valid_n < 2:
            continue
        span = float(np.nanmax(arr) - np.nanmin(arr))
        if np.isfinite(span) and span > 0:
            valid.append((valid_n, idx, cand_s))

    if not valid:
        return None, "MD"

    max_valid = max(item[0] for item in valid)
    threshold = float(tie_ratio) * max_valid
    for valid_n, _idx, cand_s in valid:
        if valid_n >= threshold:
            return cand_s, "TVT"
    best = max(valid, key=lambda item: item[0])
    return best[2], "TVT"


def _infer_sample_thickness_1d(
    values: np.ndarray,
    *,
    max_gap_factor: float = 1.5,
) -> np.ndarray:
    """Infer positive per-sample thickness from a depth or TVD array with gap capping.

    Let $\\Delta z_{med}$ be the median positive absolute depth increment. Any
    increment larger than $f\\Delta z_{med}$ (where $f$ is ``max_gap_factor``)
    is replaced by $\\Delta z_{med}$; otherwise its absolute increment is
    retained. Non-monotone depth arrays use the median increment for every
    sample. Non-finite entries remain ``NaN`` so missing vertical-depth data
    never fabricates TVT. This prevents a large unlogged gap from inflating
    gross/net thickness or HCPV.

    $$
    h_i=
    \\begin{cases}
    \\Delta z_{med}, & |\\Delta z_i|>f\\Delta z_{med},\\\\
    |\\Delta z_i|, & \\text{otherwise}
    \\end{cases}
    $$
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=float)
    finite_mask = np.isfinite(arr)
    n_finite = int(finite_mask.sum())
    if n_finite == 0:
        return np.full(n, np.nan, dtype=float)
    if n == 1:
        return np.ones(1, dtype=float)
    if n_finite == 1:
        return np.where(finite_mask, 1.0, np.nan)

    finite_vals = arr[finite_mask]
    finite_diffs = np.diff(finite_vals)
    pos_diffs = np.abs(finite_diffs)
    pos_diffs = pos_diffs[pos_diffs > 0]
    step = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 1.0
    max_dz = float(max_gap_factor) * step
    if np.all(finite_diffs >= 0) and np.any(finite_diffs > 0):
        # Handles variable TVD spacing and unlogged run gaps without inflating thickness
        diffs = pd.Series(arr).diff().abs().to_numpy(dtype=float, copy=True)
        h_out = np.where(
            finite_mask,
            np.where(np.isfinite(diffs), np.where(diffs > max_dz, step, diffs), step),
            np.nan,
        )
        return h_out
    return np.where(finite_mask, float(step), np.nan)


def calc_reservoir_summary(
    depth,
    vshale,
    phit,
    swt,
    perm,
    zones,
    cutoffs=None,
    h=None,
    omega: float = 0.33,
    fluid_type=None,
    tvd=None,
    coal_mask=None,
):
    """Calculate reservoir summary based on cutoffs on vshale, phit, and swt.

    This function aggregates petrophysical properties over specified zones and flags
    (all, rock, reservoir, pay) using standard petrophysical weighting:
      - Porosity (`av_phit`, `av_phit_pay`) and Vshale (`av_vshale`): thickness-weighted
      - Water saturation (`av_swt`, `av_sw_pay`): pore-volume weighted
      - Permeability upscaling proxies (Cardwell-Parsons):
        * Arithmetic (`av_perm_am`, `av_perm_arith_pay`) — k_h parallel flow proxy
        * Geometric (`av_perm_gm`, `av_perm_geom_pay`) — effective heterogeneous flow proxy
        * Harmonic (`av_perm_hm`, `av_perm_harm_pay`) — k_v vertical series flow proxy
        * Power-Law (`av_perm_pw`, `av_perm_power_pay`) — Cardwell-Parsons power-law proxy with exponent `omega`
        * Anisotropy (`kv_kh_ratio`) — vertical-to-horizontal permeability ratio
          $k_H/k_A$.

    For samples $i$ selected by a zone/flag, the water saturation and
    hydrocarbon pore-volume thickness are

    $$
    \\overline{S_w}_{PV}=\\frac{\\sum_i\\phi_{t,i}S_{w,i}h_i}
                               {\\sum_i\\phi_{t,i}h_i},\\qquad
    HCPV=\\sum_i\\phi_{t,i}(1-S_{w,i})h_i
    $$

    Permeability means follow the definitions in ``_weighted_zone_metrics``.

    Args:
        depth (np.ndarray or float): Depth, either MD or TVD.
        vshale (np.ndarray or float): Volume of shale in fraction.
        phit (np.ndarray or float): Total porosity in fraction.
        swt (np.ndarray or float): Total water saturation in fraction.
        perm (np.ndarray or float): Permeability.
        zones (np.ndarray or str): Zone names.
        cutoffs (dict, optional): A dictionary with 'VSHALE', 'PHIT', and 'SWT' cutoffs.
                                  Defaults to `dict(VSHALE=0.4, PHIT=0.01, SWT=0.9)`.
        h (np.ndarray or float, optional): Sample interval thickness. If None, inferred from `depth`.
        omega (float, optional): Cardwell-Parsons power-law exponent in `[-1, 1]`. Defaults to `0.33`.
        fluid_type (np.ndarray, optional): Optional fluid phase classification array (e.g. `'GAS'`, `'OIL'`, `'WATER'`)
            used to partition net pay summaries by fluid phase. Defaults to None.

    Returns:
        pd.DataFrame: A DataFrame containing the reservoir summary in tabular format.

    Assumptions:
        - Uses true vertical thickness (TVT) from ``tvd`` when provided and
          non-degenerate; otherwise uses measured depth (MD), which overestimates
          thickness in deviated wells.
        - Per-sample thickness inferred from depth caps gaps at ``1.5 * median_step``
          so unlogged intervals do not inflate gross/net thickness or HCPV.
        - ``vshale``, ``phit``, and ``swt`` must share a consistent basis
          (fraction ``v/v``); permeability averages are analytical proxies, not
          flow-based upscaling.

    References:
        Cardwell, W.T., Jr., and Parsons, R.L. (1945). Average Permeabilities
        of Heterogeneous Oil Sands. Transactions of the AIME, 160(1), 34-42.
        https://doi.org/10.2118/945034-g
    """
    logger.debug(
        f"Starting reservoir summary calculation with {len(depth)} data points"
    )
    cutoffs = cutoffs or {"VSHALE": 0.4, "PHIT": 0.01, "SWT": 0.9}

    df = pd.DataFrame(
        {
            "depth": depth,
            "vshale": vshale,
            "phit": phit,
            "swt": swt,
            "perm": perm,
            "zones": zones,
        }
    )
    use_tvd = False
    if tvd is not None:
        tvd_arr = np.asarray(tvd, dtype=float)
        if len(tvd_arr) == len(df) and np.isfinite(tvd_arr).sum() >= 2:
            tvd_span = float(np.nanmax(tvd_arr) - np.nanmin(tvd_arr))
            if tvd_span > 0:
                df["_tvd"] = tvd_arr
                use_tvd = True

    h_md = _infer_sample_thickness_1d(df["depth"].to_numpy(dtype=float))
    zone_gross_map: dict[Any, float] = {}
    zone_basis_map: dict[Any, str] = {}

    if h is not None:
        df["h"] = np.asarray(h, dtype=float)
        for z_name, z_idx in df.groupby("zones").groups.items():
            if use_tvd:
                z_tvd = df.loc[z_idx, "_tvd"].to_numpy(dtype=float)
                n_fin = int(np.isfinite(z_tvd).sum())
                tvd_span = (
                    float(np.nanmax(z_tvd) - np.nanmin(z_tvd)) if n_fin >= 2 else 0.0
                )
                if n_fin >= 2 and tvd_span > 0 and (n_fin / max(len(z_tvd), 1)) >= 0.5:
                    zone_gross_map[z_name] = tvd_span
                    zone_basis_map[z_name] = "TVT"
                    continue
            z_depth = df.loc[z_idx, "depth"].to_numpy(dtype=float)
            zone_gross_map[z_name] = (
                float(np.nanmax(z_depth) - np.nanmin(z_depth))
                if np.isfinite(z_depth).any()
                else 0.0
            )
            zone_basis_map[z_name] = "MD"
    elif use_tvd:
        h_tvd = _infer_sample_thickness_1d(df["_tvd"].to_numpy(dtype=float))
        h_combined = h_md.copy()
        for z_name, z_idx in df.groupby("zones").groups.items():
            pos = df.index.get_indexer(z_idx)
            z_tvd = df.loc[z_idx, "_tvd"].to_numpy(dtype=float)
            n_z = len(z_tvd)
            n_fin = int(np.isfinite(z_tvd).sum())
            tvd_span = float(np.nanmax(z_tvd) - np.nanmin(z_tvd)) if n_fin >= 2 else 0.0
            coverage = n_fin / max(n_z, 1)
            if n_fin >= 2 and tvd_span > 0 and coverage >= 0.5:
                zone_h = np.where(np.isfinite(h_tvd[pos]), h_tvd[pos], h_md[pos])
                h_combined[pos] = zone_h
                zone_gross_map[z_name] = (
                    tvd_span if coverage >= 0.95 else float(np.nansum(zone_h))
                )
                zone_basis_map[z_name] = "TVT"
            else:
                # Zone lacks adequate TVD coverage: fall back explicitly to MD
                h_combined[pos] = h_md[pos]
                z_depth = df.loc[z_idx, "depth"].to_numpy(dtype=float)
                zone_gross_map[z_name] = (
                    float(np.nanmax(z_depth) - np.nanmin(z_depth))
                    if np.isfinite(z_depth).any()
                    else 0.0
                )
                zone_basis_map[z_name] = "MD"
        df["h"] = h_combined
    else:
        df["h"] = h_md
        for z_name, z_idx in df.groupby("zones").groups.items():
            z_depth = df.loc[z_idx, "depth"].to_numpy(dtype=float)
            zone_gross_map[z_name] = (
                float(np.nanmax(z_depth) - np.nanmin(z_depth))
                if np.isfinite(z_depth).any()
                else 0.0
            )
            zone_basis_map[z_name] = "MD"

    df["bvhc"] = df["phit"] * (1 - df["swt"])
    if fluid_type is not None:
        df["fluid_type"] = fluid_type
    df["rock_flag"], df["reservoir_flag"], df["pay_flag"] = flag_interval(
        df["vshale"],
        df["phit"],
        df["swt"],
        cutoffs,
        fluid_type=df["fluid_type"] if "fluid_type" in df.columns else None,
        perm=df["perm"] if "perm" in df.columns else None,
        coal_mask=coal_mask,
    )
    df["all_flag"] = 1

    logger.debug(
        f"Data flags calculated - Rock: {df['rock_flag'].sum()}, "
        f"Reservoir: {df['reservoir_flag'].sum()}, Pay: {df['pay_flag'].sum()}"
    )

    avg_cols = [
        "av_vshale",
        "av_phit",
        "av_swt",
        "av_bvhc",
        "av_perm_am",
        "av_perm_gm",
        "av_perm_hm",
        "av_perm_pw",
        "kv_kh_ratio",
        "kh_sum",
        "hcpv_thickness",
    ]

    ressum_df = pd.DataFrame()
    pay_zone_lookup = {}

    for flag in ["all", "rock", "reservoir", "pay"]:
        temp_df = pd.DataFrame()
        # Calculate net thickness from per-sample thickness h
        df["_net_h"] = np.where(df[f"{flag}_flag"] == 1, df["h"], 0.0)
        temp_df[["zones", "net"]] = (
            df.groupby(["zones"])[["_net_h"]]
            .agg(lambda x: np.nansum(x))
            .reset_index()
            .rename(columns={"_net_h": "net"})
        )

        # Average the properties using thickness / pore-volume weighting and merge
        flag_df = df[df[f"{flag}_flag"] == 1].copy()
        if not flag_df.empty:
            avg_records = []
            for zone_name, zgroup in flag_df.groupby("zones"):
                metrics = _weighted_zone_metrics(zgroup, omega=omega)
                metrics["zones"] = zone_name
                avg_records.append(metrics)
            avg_df = pd.DataFrame(avg_records)
        else:
            avg_df = pd.DataFrame(columns=["zones"] + avg_cols)

        if flag == "pay" and not avg_df.empty:
            for _, row in avg_df.iterrows():
                pay_zone_lookup[row["zones"]] = {
                    "av_phit_pay": row["av_phit"],
                    "av_sw_pay": row["av_swt"],
                    "av_perm_arith_pay": row["av_perm_am"],
                    "av_perm_geom_pay": row["av_perm_gm"],
                    "av_perm_harm_pay": row["av_perm_hm"],
                    "av_perm_power_pay": row["av_perm_pw"],
                }

        temp_df = temp_df.merge(avg_df, on=["zones"], how="left", validate="1:1")

        # Set the maximum depth as bottom depth
        bottom = (
            df.groupby(["zones"])[["depth"]]
            .agg(lambda x: np.nanmax(x))
            .reset_index()
            .rename(columns={"depth": "bottom"})
        )
        temp_df = temp_df.merge(
            bottom[["zones", "bottom"]], on=["zones"], how="left", validate="1:1"
        )

        # Set the minimum depth as top depth
        top = (
            df.groupby(["zones"])[["depth"]]
            .agg(lambda x: np.nanmin(x))
            .reset_index()
            .rename(columns={"depth": "top"})
        )
        temp_df = temp_df.merge(
            top[["zones", "top"]], on=["zones"], how="left", validate="1:1"
        )
        temp_df["flag"] = flag

        # Calculate gross thickness (per-zone TVT when adequately covered, otherwise MD fallback)
        # and cap discrete net <= gross
        temp_df["gross"] = temp_df["zones"].map(lambda z: zone_gross_map.get(z, np.nan))
        missing_gross = temp_df["gross"].isna()
        if missing_gross.any():
            temp_df.loc[missing_gross, "gross"] = (
                temp_df.loc[missing_gross, "bottom"] - temp_df.loc[missing_gross, "top"]
            )
        temp_df["thickness_basis"] = temp_df["zones"].map(
            lambda z: zone_basis_map.get(z, "MD")
        )
        temp_df["net"] = np.minimum(temp_df["net"], temp_df["gross"])

        # Calculate net-to-gross ratio
        temp_df["ntg"] = np.where(
            temp_df["gross"] > 0,
            np.clip(temp_df["net"] / temp_df["gross"], 0.0, 1.0),
            np.nan,
        )

        # Concat to ressum_df
        ressum_df = pd.concat([ressum_df, temp_df], ignore_index=True)

    # Attach zone-level pay averages (av_phit_pay, av_sw_pay, av_perm_*_pay)
    pay_cols = [
        "av_phit_pay",
        "av_sw_pay",
        "av_perm_arith_pay",
        "av_perm_geom_pay",
        "av_perm_harm_pay",
        "av_perm_power_pay",
    ]
    for col in pay_cols:
        ressum_df[col] = ressum_df["zones"].map(
            lambda z, c=col: pay_zone_lookup.get(z, {}).get(c, np.nan)
        )
        # For valid non-pay flag rows in zones without pay, default to 0.0 so row-wise dropna preserves them
        valid_non_pay = (
            ressum_df["av_phit"].notna()
            & (ressum_df["flag"] != "pay")
            & ressum_df[col].isna()
        )
        ressum_df.loc[valid_non_pay, col] = 0.0
    valid_non_pay_kvkh = ressum_df["av_phit"].notna() & ressum_df["kv_kh_ratio"].isna()
    ressum_df.loc[valid_non_pay_kvkh, "kv_kh_ratio"] = 0.0

    ressum_df = ressum_df.round(3)
    ressum_df = ressum_df.sort_values(by=["top"], ignore_index=True)

    # Sort the columns
    cols = [
        "zones",
        "flag",
        "top",
        "bottom",
        "gross",
        "net",
        "ntg",
        "av_vshale",
        "av_phit",
        "av_swt",
        "av_bvhc",
        "av_perm_am",
        "av_perm_gm",
        "av_perm_hm",
        "av_perm_pw",
        "kv_kh_ratio",
        "kh_sum",
        "hcpv_thickness",
        "av_phit_pay",
        "av_sw_pay",
        "av_perm_arith_pay",
        "av_perm_geom_pay",
        "av_perm_harm_pay",
        "av_perm_power_pay",
        "thickness_basis",
    ]

    logger.debug(
        f"Reservoir summary calculation completed with {len(ressum_df)} summary rows"
    )
    return ressum_df[cols]


def calc_reservoir_summary_wide(
    depth,
    vshale,
    phi,
    sw,
    perm,
    zones,
    cutoffs=None,
    tvd=None,
    tvdss=None,
    rock_type=None,
    well_name: str = "",
    fluid_type=None,
    omega: float = 0.33,
    depth_scale: float = 1.0,
    poro_sat_basis: str = "TOTAL",
    coal_mask=None,
) -> pd.DataFrame:
    """Compute a wide Geomodeler Petrophysical Summary Table (one row per Well x Zone [x Rock_Type]).

    Computes TVT-integrated gross/net thicknesses (when `tvd` is available, else MD with explicit
    `THICKNESS_BASIS`), Net Reservoir (`NTG_RES`, no Sw cutoff — safe for dynamic water leg) vs.
    Net Pay (`NTG_PAY`, volumetric reporting), porosity-weighted `Sw_Avg`, directional permeabilities
    (`K_Geom`, `K_Arith`, `K_Harm`, `Kv_Kh`), integrated flow capacity (`KH_Sum`, `KH_Sum_Res`),
    and integrated hydrocarbon pore-volume thickness (`HCPV_Thickness`).

    The principal integrated quantities are

    $$
    HCPV_{thickness}=\\sum_i\\phi_i(1-S_{w,i})h_i,\\qquad
    NTG=\\frac{\\sum_i h_i\\,\\mathbf{1}_{net,i}}{\\sum_i h_i}
    $$

    Here $\\phi_i$ and $S_{w,i}$ use the requested porosity/saturation basis,
    and $h_i$ is TVT-derived sample thickness when available.

    Args:
        depth: Measured depth array.
        vshale: Shale/clay volume fraction array.
        phi: Porosity fraction array (`PHIE` or `PHIT`, matching `poro_sat_basis`).
        sw: Water saturation fraction array (`SWE` or `SWT`, matching `poro_sat_basis`).
        perm: Permeability array (mD).
        zones: Zone label array.
        cutoffs: Cutoff dict `{"VSHALE": ..., "PHIT": ..., "SWT": ...[, "PERM": ...]}`.
        tvd: Optional TVD array for true vertical thickness (TVT) integration.
        tvdss: Optional TVDSS array for structural top/base reporting.
        rock_type: Optional discrete rock type array; when supplied, groups by `Zone x Rock_Type`.
        well_name: Well identifier written to `WELL_NAME`.
        fluid_type: Optional fluid phase array passed to `flag_interval`.
        omega: Cardwell-Parsons permeability exponent. Defaults to `0.33`.
        depth_scale: Linear conversion factor applied to depths/thicknesses/KH_Sum/HCPV_Thickness
            (e.g., `3.280839895` for metres -> feet). Defaults to `1.0`.
        poro_sat_basis: Standardized contract label (`"EFFECTIVE"` or `"TOTAL"`).

    Returns:
        pd.DataFrame: Wide petrophysical summary table ready for Static Model handover.

    Assumptions:
        - Uses true vertical thickness (TVT) when ``tvd`` is supplied, otherwise
          falls back to measured depth (MD) and records ``THICKNESS_BASIS``.
        - Porosity, saturation, and cutoffs must share ``poro_sat_basis``
          (``TOTAL`` or ``EFFECTIVE``); permeability averages are analytical
          Cardwell-Parsons proxies.
        - Net pay is capped so ``NET_PAY_TVT <= NET_RES_TVT <= GROSS_TVT`` per zone.

    References:
        Cardwell, W.T., Jr., and Parsons, R.L. (1945). Average Permeabilities
        of Heterogeneous Oil Sands. Transactions of the AIME, 160(1), 34-42.
        https://doi.org/10.2118/945034-g
        Worthington, P.F. and Cosentino, L. (2005). The Role of Cutoffs in
        Integrated Reservoir Studies. SPE Reservoir Evaluation & Engineering,
        8(4), 276-290.
    """
    basis_norm = (
        "EFFECTIVE"
        if str(poro_sat_basis or "TOTAL").strip().upper().startswith("EFF")
        else "TOTAL"
    )
    poro_col_out = "PHIT_AVG" if basis_norm == "TOTAL" else "PHIE_AVG"
    scale = float(depth_scale) if depth_scale and float(depth_scale) > 0 else 1.0

    depth_arr = np.asarray(depth, dtype=float) * scale
    n = len(depth_arr)
    if n == 0:
        return pd.DataFrame()

    use_tvd = False
    tvd_arr = np.full(n, np.nan, dtype=float)
    if tvd is not None:
        cand_tvd = np.asarray(tvd, dtype=float)
        if len(cand_tvd) == n and np.isfinite(cand_tvd).sum() >= 2:
            if float(np.nanmax(cand_tvd) - np.nanmin(cand_tvd)) > 0:
                tvd_arr = cand_tvd * scale
                use_tvd = True

    tvdss_arr = np.full(n, np.nan, dtype=float)
    if tvdss is not None:
        cand_tvdss = np.asarray(tvdss, dtype=float)
        if len(cand_tvdss) == n:
            tvdss_arr = cand_tvdss * scale

    thickness_basis = "TVT" if use_tvd else "MD"
    h_md_arr = _infer_sample_thickness_1d(depth_arr)
    if use_tvd:
        h_tvd_arr = _infer_sample_thickness_1d(tvd_arr)
        h_arr = np.where(np.isfinite(h_tvd_arr), h_tvd_arr, h_md_arr)
    else:
        h_arr = h_md_arr

    df = pd.DataFrame(
        {
            "depth": depth_arr,
            "tvd": tvd_arr,
            "tvdss": tvdss_arr,
            "h": h_arr,
            "vshale": np.asarray(vshale, dtype=float),
            "phit": np.asarray(phi, dtype=float),
            "swt": np.asarray(sw, dtype=float),
            "perm": np.asarray(perm, dtype=float),
            "zones": pd.Series(zones).fillna("UNZONED").astype(str).to_numpy(),
        }
    )
    df["bvhc"] = df["phit"] * (1.0 - df["swt"])

    cutoffs_eff = cutoffs or {"VSHALE": 0.4, "PHIT": 0.01, "SWT": 0.9}
    if fluid_type is not None:
        df["fluid_type"] = fluid_type
    r_flag, res_flag, p_flag = flag_interval(
        df["vshale"].to_numpy(dtype=float),
        df["phit"].to_numpy(dtype=float),
        df["swt"].to_numpy(dtype=float),
        cutoffs_eff,
        fluid_type=df["fluid_type"].to_numpy() if "fluid_type" in df.columns else None,
        perm=df["perm"].to_numpy(dtype=float),
        coal_mask=coal_mask,
        porosity_basis=basis_norm,
    )
    df["rock_flag"] = r_flag
    df["res_flag"] = res_flag
    df["pay_flag"] = p_flag

    group_cols = ["zones"]
    has_rt = False
    if rock_type is not None:
        rt_series = pd.to_numeric(pd.Series(rock_type), errors="coerce")
        if len(rt_series) == n and rt_series.notna().any():
            df["rock_type"] = rt_series.round().astype("Int64")
            group_cols = ["zones", "rock_type"]
            has_rt = True

    rows = []
    for grp_key, grp in df.groupby(group_cols, sort=False, dropna=True):
        if has_rt:
            z_name, rt_val = grp_key
        else:
            z_name, rt_val = (
                (grp_key[0] if isinstance(grp_key, tuple) else grp_key),
                None,
            )

        top_md = float(np.nanmin(grp["depth"]))
        base_md = float(np.nanmax(grp["depth"]))
        valid_tvdss = grp["tvdss"].dropna()
        top_tvdss = float(valid_tvdss.min()) if not valid_tvdss.empty else np.nan
        base_tvdss = float(valid_tvdss.max()) if not valid_tvdss.empty else np.nan

        if has_rt:
            # For Well x Zone x RT rows, rock types may be interleaved; integrate sample thickness directly
            gross_tvt = float(np.nansum(grp["h"]))
        elif use_tvd:
            valid_tvd = grp["tvd"].dropna()
            gross_tvt = (
                float(valid_tvd.max() - valid_tvd.min())
                if len(valid_tvd) >= 2
                else float(np.nansum(grp["h"]))
            )
        else:
            gross_tvt = max(0.0, base_md - top_md)

        net_res_tvt = float(np.nansum(np.where(grp["res_flag"] == 1, grp["h"], 0.0)))
        net_pay_tvt = float(np.nansum(np.where(grp["pay_flag"] == 1, grp["h"], 0.0)))
        if not has_rt and gross_tvt > 0:
            net_res_tvt = min(net_res_tvt, gross_tvt)
            net_pay_tvt = min(net_pay_tvt, net_res_tvt)

        ntg_res = (
            float(np.clip(net_res_tvt / gross_tvt, 0.0, 1.0))
            if gross_tvt > 0
            else np.nan
        )
        ntg_pay = (
            float(np.clip(net_pay_tvt / gross_tvt, 0.0, 1.0))
            if gross_tvt > 0
            else np.nan
        )

        pay_grp = grp[grp["pay_flag"] == 1]
        res_grp = grp[grp["res_flag"] == 1]

        pay_m = (
            _weighted_zone_metrics(pay_grp, omega=omega)
            if not pay_grp.empty
            else pd.Series(dtype=float)
        )
        res_m = (
            _weighted_zone_metrics(res_grp, omega=omega)
            if not res_grp.empty
            else pd.Series(dtype=float)
        )

        # Compute exact integrated KH_Sum and HCPV_Thickness scaled consistently with net_pay_tvt
        rec = {
            "WELL_NAME": well_name,
            "ZONE": str(z_name),
        }
        if has_rt:
            rec["ROCK_TYPE"] = int(rt_val) if pd.notna(rt_val) else None
        rec.update(
            {
                "TOP_MD": round(top_md, 3),
                "BASE_MD": round(base_md, 3),
                "TOP_TVDSS": round(top_tvdss, 3) if np.isfinite(top_tvdss) else np.nan,
                "BASE_TVDSS": round(base_tvdss, 3)
                if np.isfinite(base_tvdss)
                else np.nan,
                "GROSS_TVT": round(gross_tvt, 3),
                "NET_RES_TVT": round(net_res_tvt, 3),
                "NET_PAY_TVT": round(net_pay_tvt, 3),
                "NTG_RES": round(ntg_res, 4) if np.isfinite(ntg_res) else np.nan,
                "NTG_PAY": round(ntg_pay, 4) if np.isfinite(ntg_pay) else np.nan,
                poro_col_out: round(float(pay_m["av_phit"]), 4)
                if "av_phit" in pay_m and np.isfinite(pay_m["av_phit"])
                else np.nan,
                "SW_AVG": round(float(pay_m["av_swt"]), 4)
                if "av_swt" in pay_m and np.isfinite(pay_m["av_swt"])
                else np.nan,
                "VSH_AVG": round(float(pay_m["av_vshale"]), 4)
                if "av_vshale" in pay_m and np.isfinite(pay_m["av_vshale"])
                else np.nan,
                "K_GEOM": round(float(pay_m["av_perm_gm"]), 4)
                if "av_perm_gm" in pay_m and np.isfinite(pay_m["av_perm_gm"])
                else np.nan,
                "K_ARITH": round(float(pay_m["av_perm_am"]), 4)
                if "av_perm_am" in pay_m and np.isfinite(pay_m["av_perm_am"])
                else np.nan,
                "K_HARM": round(float(pay_m["av_perm_hm"]), 4)
                if "av_perm_hm" in pay_m and np.isfinite(pay_m["av_perm_hm"])
                else np.nan,
                "KV_KH": round(float(pay_m["kv_kh_ratio"]), 4)
                if "kv_kh_ratio" in pay_m and np.isfinite(pay_m["kv_kh_ratio"])
                else np.nan,
                "KH_SUM": round(float(pay_m["kh_sum"]), 3)
                if "kh_sum" in pay_m and np.isfinite(pay_m["kh_sum"])
                else 0.0,
                "KH_SUM_RES": round(float(res_m["kh_sum"]), 3)
                if "kh_sum" in res_m and np.isfinite(res_m["kh_sum"])
                else 0.0,
                "HCPV_THICKNESS": round(float(pay_m["hcpv_thickness"]), 4)
                if "hcpv_thickness" in pay_m and np.isfinite(pay_m["hcpv_thickness"])
                else 0.0,
                "THICKNESS_BASIS": thickness_basis,
                "PORO_SAT_BASIS": basis_norm,
            }
        )
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        sort_cols = ["TOP_MD", "ROCK_TYPE"] if has_rt else ["TOP_MD"]
        out_df = out_df.sort_values(sort_cols, ignore_index=True)
    return out_df


def _resolve_basis_cutoff(c_map: dict, kind: str, basis: Optional[str]):
    """Pick the porosity ('PHI') or saturation ('SW') cutoff matching the evaluation basis.

    Resolution order: the key matching ``basis`` (PHIT/SWT for total, PHIE/SWE for effective),
    then the basis-neutral key (PHI/SW), then the other-basis key with a warning. With no
    ``basis`` the legacy order (total key, neutral key, effective key) is used.
    """
    total_key, eff_key, neutral_key = (
        ("PHIT", "PHIE", "PHI") if kind == "PHI" else ("SWT", "SWE", "SW")
    )
    basis_norm = None
    if basis is not None:
        b = str(basis).strip().upper()
        basis_norm = "EFFECTIVE" if b.startswith("EFF") else "TOTAL"
    if basis_norm is None:
        for key in (total_key, neutral_key, eff_key):
            if key in c_map:
                return c_map[key], key
        return None, None
    match_key, other_key = (
        (total_key, eff_key) if basis_norm == "TOTAL" else (eff_key, total_key)
    )
    if match_key in c_map:
        return c_map[match_key], match_key
    if neutral_key in c_map:
        return c_map[neutral_key], neutral_key
    if other_key in c_map:
        logger.warning(
            f"Cutoff key '{other_key}' applied to {basis_norm.lower()}-basis curves; "
            f"key cutoffs on the active basis ('{match_key}')."
        )
        return c_map[other_key], other_key
    return None, None


# provenance: exempt
def flag_interval(
    vshale,
    phit,
    swt,
    cutoffs: dict,
    fluid_type=None,
    perm=None,
    coal_mask=None,
    porosity_basis: Optional[str] = None,
):
    """Flag interval based on cutoffs.

    Args:
        vshale (np.ndarray or float): Vshale values.
        phit (np.ndarray or float): Porosity values on the evaluation basis (PHIT or PHIE).
        swt (np.ndarray or float): Water saturation values on the same basis (SWT or SWE).
        cutoffs (dict): Cutoffs keyed 'VSHALE', porosity ('PHIT', 'PHIE' or 'PHI') and
            saturation ('SWT', 'SWE' or 'SW'), plus an optional 'PERM' cutoff (k_min).
        fluid_type (np.ndarray or pd.Series, optional): Categorical fluid types (e.g. 'GAS', 'OIL', 'WATER').
        perm (np.ndarray or float, optional): Permeability values for minimum permeability cutoff.
        coal_mask (np.ndarray or pd.Series, optional): Boolean mask where True marks coal intervals
            (excluded from rock, reservoir, and pay flags even when VCLAY=0).
        porosity_basis (str, optional): ``'total'`` or ``'effective'``, the basis of ``phit`` and
            ``swt``. When given, the cutoff keyed on that basis is used first (e.g. PHIE/SWE for
            effective), and a warning is logged if only the other-basis key is present. When
            omitted, the legacy order PHIT > PHI > PHIE (SWT > SW > SWE) is used.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: A tuple containing the rock, reservoir, and pay flags.
    """
    c_map = {str(k).upper(): v for k, v in cutoffs.items()}
    vsh_cut = c_map.get("VSHALE", c_map.get("VSH", c_map.get("VCLAY")))
    phi_cut, _ = _resolve_basis_cutoff(c_map, "PHI", porosity_basis)
    sw_cut, _ = _resolve_basis_cutoff(c_map, "SW", porosity_basis)
    perm_cut = c_map.get("PERM", c_map.get("K", c_map.get("PERM_MIN")))

    if vsh_cut is None or phi_cut is None or sw_cut is None:
        logger.error(f"Invalid cutoffs format: missing required keys in {cutoffs}")
        raise AssertionError(
            "cutoffs must contain at least: {VSHALE: x, PHIT|PHIE: y, SWT|SWE: z}."
        )

    logger.debug(
        f"Flagging intervals with cutoffs: VSHALE={vsh_cut}, "
        f"PHIT={phi_cut}, SWT={sw_cut}"
        + (f", PERM={perm_cut}" if perm_cut is not None else "")
    )

    rock_flag = np.where(vshale < float(vsh_cut), 1, 0)
    if coal_mask is not None:
        coal_arr = np.asarray(coal_mask, dtype=bool)
        if coal_arr.shape == rock_flag.shape:
            rock_flag = np.where(coal_arr, 0, rock_flag)
    reservoir_flag = np.where(rock_flag == 1, np.where(phit > float(phi_cut), 1, 0), 0)

    if perm_cut is not None and perm is not None:
        perm_val = np.asarray(perm, dtype=float)
        valid_perm = np.where(np.isfinite(perm_val), perm_val >= float(perm_cut), False)
        reservoir_flag = np.where(valid_perm, reservoir_flag, 0)

    pay_flag = np.where(reservoir_flag == 1, np.where(swt < float(sw_cut), 1, 0), 0)
    if fluid_type is not None:
        ft_arr = np.asarray(fluid_type, dtype=object)
        ft_series = pd.Series(ft_arr).astype(str).str.upper().str.strip()
        is_hc = ~ft_series.isin(["WATER", "NON_RESERVOIR", "DRY", "WET", "NONE", "NAN"])
        pay_flag = np.where(is_hc.to_numpy(), pay_flag, 0)

    return rock_flag, reservoir_flag, pay_flag


def volumetric_method(
    area_bound: tuple,
    thickness_bound: tuple,
    porosity_bound: tuple,
    water_saturation_bound: tuple,
    volume_factor_bound: tuple,
    recovery_factor_bound: tuple = None,
    random_state=None,
):
    """Generate random samples for volumetric parameters based on specified distributions.

    This function uses truncated normal distributions for area, thickness, porosity,
    water saturation, and recovery factor, and a uniform distribution for the
    volume factor.

    Args:
        area_bound (tuple): (min, max, mean, std) for area in acres.
        thickness_bound (tuple): (min, max, mean, std) for thickness in feet.
        porosity_bound (tuple): (min, max, mean, std) for porosity in fraction.
        water_saturation_bound (tuple): (min, max, mean, std) for water saturation in fraction.
        volume_factor_bound (tuple): (min, max) for the volume factor (unitless).
        recovery_factor_bound (tuple, optional): (min, max, mean, std) for the recovery factor. Defaults to None.
        random_state (int, optional): A seed for the random number generator. Defaults to None.

    Returns:
        tuple: A tuple of the generated random samples for (area, thickness, porosity, sw, bo, rf).

    Assumptions:
        - Field-unit inputs: ``area`` in acres, ``thickness`` in ft, ``porosity``,
          ``water_saturation``, and ``recovery_factor`` in fraction (`v/v`),
          ``volume_factor`` (``Bo``) in rb/stb.
        - Parameters are sampled independently (zero cross-correlation); use
          ``quick_pp.uncertainty.mc_volumetric_uncertainty`` for correlated
          Latin Hypercube sampling.

    References:
        SPE, WPC, AAPG, SPEE, SEG, SPWLA, and EAGE (2018). Petroleum Resources
        Management System (PRMS), Version 1.01.
    """
    logger.debug(
        f"Starting volumetric method calculation with random_state={random_state}"
    )

    random.seed(random_state)
    a_min_transformed = (area_bound[0] - area_bound[2]) / area_bound[3]
    a_max_transformed = (area_bound[1] - area_bound[2]) / area_bound[3]
    a = truncnorm.rvs(
        a_min_transformed,
        a_max_transformed,
        loc=area_bound[2],
        scale=area_bound[3],
        random_state=random_state,
    )

    h_min_transformed = (thickness_bound[0] - thickness_bound[2]) / thickness_bound[3]
    h_max_transformed = (thickness_bound[1] - thickness_bound[2]) / thickness_bound[3]
    h = truncnorm.rvs(
        h_min_transformed,
        h_max_transformed,
        loc=thickness_bound[2],
        scale=thickness_bound[3],
        random_state=random_state,
    )

    poro_min_transformed = (porosity_bound[0] - porosity_bound[2]) / porosity_bound[3]
    poro_max_transformed = (porosity_bound[1] - porosity_bound[2]) / porosity_bound[3]
    poro = truncnorm.rvs(
        poro_min_transformed,
        poro_max_transformed,
        loc=porosity_bound[2],
        scale=porosity_bound[3],
        random_state=random_state,
    )
    sw_min_transformed = (
        water_saturation_bound[0] - water_saturation_bound[2]
    ) / water_saturation_bound[3]
    sw_max_transformed = (
        water_saturation_bound[1] - water_saturation_bound[2]
    ) / water_saturation_bound[3]
    sw = truncnorm.rvs(
        sw_min_transformed,
        sw_max_transformed,
        loc=water_saturation_bound[2],
        scale=water_saturation_bound[3],
        random_state=random_state,
    )

    bo = random.uniform(volume_factor_bound[0], volume_factor_bound[1])

    if recovery_factor_bound is not None:
        rf_min_transformed = (
            recovery_factor_bound[0] - recovery_factor_bound[2]
        ) / recovery_factor_bound[3]
        rf_max_transformed = (
            recovery_factor_bound[1] - recovery_factor_bound[2]
        ) / recovery_factor_bound[3]
        rf = truncnorm.rvs(
            rf_min_transformed,
            rf_max_transformed,
            loc=recovery_factor_bound[2],
            scale=recovery_factor_bound[3],
            random_state=random_state,
        )
    else:
        rf = 1.0

    logger.debug(
        f"Volumetric parameters generated - Area: {a:.2f}, Thickness: {h:.2f}, "
        f"Porosity: {poro:.3f}, Sw: {sw:.3f}, Bo: {bo:.3f}, RF: {rf:.3f}"
    )
    return a, h, poro, sw, bo, rf


def mc_volumetric_method(
    area_bound: tuple,
    thickness_bound: tuple,
    porosity_bound: tuple,
    water_saturation_bound: tuple,
    volume_factor_bound: tuple,
    n_try=10000,
    percentile=None,
    seed: int = 42,
    plot: bool = True,
):
    """Monte Carlo simulation for volumetric method using Latin Hypercube Sampling.
    This function delegates to `mc_volumetric_uncertainty` in `quick_pp.uncertainty`
    to estimate the distribution of in-place hydrocarbon volumes and generates diagnostic plots.

    Args:
        area_bound (tuple): (min, max, mean, std) for area in acres.
        thickness_bound (tuple): (min, max, mean, std) for thickness in feet.
        porosity_bound (tuple): (min, max, mean, std) for porosity in fraction.
        water_saturation_bound (tuple): (min, max, mean, std) for water saturation in fraction.
        volume_factor_bound (tuple): (min, max) for the volume factor (unitless).
        n_try (int, optional): Number of trials. Defaults to 10000.
        percentile (list, optional): Percentiles to calculate and display. Defaults to [10, 50, 90].
        seed (int, optional): Random seed for LatinHypercube sampler. Defaults to 42.
        plot (bool, optional): Whether to render RainCloud and histogram plots. Defaults to True.

    Returns:
        tuple: A tuple containing arrays of `(volumes, area, thickness, porosity, water_saturation, volume_factor)`.

    Assumptions:
        - Wrapper around ``quick_pp.uncertainty.mc_volumetric_uncertainty`` for
          oil STOIIP (``MMbbl``) using field units (acres, ft, fraction ``v/v``,
          ``Bo`` in rb/stb) and independent Latin Hypercube marginals.
        - Reported ``P10/P50/P90`` values are statistical quantiles of the
          simulated volume distribution.

    References:
        SPE, WPC, AAPG, SPEE, SEG, SPWLA, and EAGE (2018). Petroleum Resources
        Management System (PRMS), Version 1.01.
        McKay, M.D., Beckman, R.J., and Conover, W.J. (1979). A Comparison of
        Three Methods for Selecting Values of Input Variables in the Analysis of
        Output from a Computer Code. Technometrics, 21(2), 239-245.
    """
    logger.info(f"Starting LHS Monte Carlo simulation with {n_try} trials")

    percentile = percentile or [10, 50, 90]
    res = mc_volumetric_uncertainty(
        area_bound=area_bound,
        thickness_bound=thickness_bound,
        porosity_bound=porosity_bound,
        water_saturation_bound=water_saturation_bound,
        volume_factor_bound=volume_factor_bound,
        n_try=n_try,
        percentile=percentile,
        seed=seed,
        plot=False,
    )

    volumes = res["volumes"]
    area = res["area"]
    thickness = res["thickness"]
    porosity = res["porosity"]
    water_saturation = res["water_saturation"]
    volume_factor = res["volume_factor"]

    if plot:
        import ptitprince as pt

        data = pd.DataFrame(
            {
                "Area": area,
                "Thickness": thickness,
                "Porosity": porosity,
                "Water Saturation": water_saturation,
                "Volume Factor": volume_factor,
                "Volume": volumes,
            }
        )
        fig, axs = plt.subplots(5, 1, figsize=(7, 11), constrained_layout=True)
        pt.RainCloud(
            data=data,
            y="Area",
            ax=axs[0],
            orient="h",
            bw=0.1,
            width_viol=0.5,
            alpha=0.6,
            dodge=True,
        )
        axs[0].set_ylabel("Area (acre)")
        pt.RainCloud(
            data=data,
            y="Thickness",
            ax=axs[1],
            orient="h",
            bw=0.1,
            width_viol=0.5,
            alpha=0.6,
            dodge=True,
        )
        axs[1].set_ylabel("Thickness (ft)")
        pt.RainCloud(
            data=data,
            y="Porosity",
            ax=axs[2],
            orient="h",
            bw=0.1,
            width_viol=0.5,
            alpha=0.6,
            dodge=True,
        )
        axs[2].set_ylabel("Porosity (frac)")
        pt.RainCloud(
            data=data,
            y="Water Saturation",
            ax=axs[3],
            orient="h",
            bw=0.1,
            width_viol=0.5,
            alpha=0.6,
            dodge=True,
        )
        axs[3].set_ylabel("Water Saturation (frac)")
        pt.RainCloud(
            data=data,
            y="Volume Factor",
            ax=axs[4],
            orient="h",
            bw=0.1,
            width_viol=0.5,
            alpha=0.6,
            dodge=True,
        )
        axs[4].set_ylabel("Volume Factor")
        fig.set_facecolor("aliceblue")
        fig.show()

        plt.figure(figsize=(12, 6))
        a = np.hstack(volumes.tolist())
        _ = plt.hist(a, density=True, bins="auto")
        plt.title(f"Volume Estimation ({n_try} samples)")
        plt.xlabel("Volume (MM bbl)")
        for i, pct in enumerate(np.percentile(volumes, percentile)):
            plt.axvline(
                x=pct,
                color="r",
                linestyle="dashed",
                label=f"P{percentile[i]}: {round(pct)} MM bbl",
            )
        plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")

    return volumes, area, thickness, porosity, water_saturation, volume_factor


def calculate_volume(
    x, area, thickness, porosity, water_saturation, volume_factor, recovery_factor=1
):
    """Calculate volume using the volumetric method.

    This function is a helper for sensitivity analysis, applying a perturbation `x`
    to the calculation.

    Args:
        x (float): A perturbation factor.
        area (float): Area in acres.
        thickness (float): Thickness in feet.
        porosity (float): Porosity in fraction.
        water_saturation (float): Water saturation in fraction.
        volume_factor (float): Volume factor.
        recovery_factor (float, optional): Recovery factor in fraction. Defaults to 1.

    Returns:
        float: Estimated volume in million barrels (MMbbl).

    Assumptions:
        - Deterministic oil STOIIP equation using field-unit conversion
          ``7758 bbl/(acre·ft)`` (``43560 * 0.1781``): ``area`` in acres,
          ``thickness`` in ft, ``porosity``, ``water_saturation``, and
          ``recovery_factor`` in fraction (`v/v`), ``volume_factor`` (``Bo``)
          in rb/stb.
        - Not valid for dry gas (GIIP uses ``43560`` scf/acre·ft and ``Bg`` in rcf/scf).

    References:
        SPE, WPC, AAPG, SPEE, SEG, SPWLA, and EAGE (2018). Petroleum Resources
        Management System (PRMS), Version 1.01.
    """
    return (
        x
        * (43560 * 0.1781)
        * area
        * thickness
        * porosity
        * (1 - water_saturation)
        / (volume_factor)
        * recovery_factor
        * 1e-6
    )


def sensitivity_analysis(
    area_bound: tuple,
    thickness_bound: tuple,
    porosity_bound: tuple,
    water_saturation_bound: tuple,
    volume_factor_bound: tuple,
):
    """Sensitivity analysis for volumetric method.
    This function performs a Sobol sensitivity analysis to determine the influence
    of each input parameter on the final volume calculation and displays the
    results as tornado charts (both volume-based and sensitivity indices).

    Args:
        area_bound (tuple): (min, max) for area.
        thickness_bound (tuple): (min, max) for thickness.
        porosity_bound (tuple): (min, max) for porosity.
        water_saturation_bound (tuple): (min, max) for water saturation.
        volume_factor_bound (tuple): (min, max) for the volume factor.

    Assumptions:
        - Variance-based first-order Sobol sensitivity indices assume mutually
          independent, uniformly distributed inputs across the specified
          ``(min, max)`` bounds in field units (acres, ft, fraction ``v/v``, rb/stb).
        - Uses ``2**10`` Saltelli base samples; second-order interaction indices
          are omitted (``calc_second_order=False``).

    References:
        Sobol, I.M. (2001). Global Sensitivity Indices for Nonlinear Mathematical
        Models and Their Monte Carlo Estimates. Mathematics and Computers in
        Simulation, 55(1-3), 271-280.
        Saltelli, A. (2002). Making Best Use of Model Evaluations to Compute
        Sensitivity Indices. Computer Physics Communications, 145(2), 280-297.
    """
    from SALib.analyze.sobol import analyze
    from SALib.sample.saltelli import sample

    logger.info("Starting sensitivity analysis for volumetric method")

    # Define the model inputs
    problem = {
        "num_vars": 5,
        "names": ["area", "thickness", "porosity", "water_saturation", "volume_factor"],
        "bounds": [
            [area_bound[0], area_bound[1]],
            [thickness_bound[0], thickness_bound[1]],
            [porosity_bound[0], porosity_bound[1]],
            [water_saturation_bound[0], water_saturation_bound[1]],
            [volume_factor_bound[0], volume_factor_bound[1]],
        ],
    }

    logger.debug(
        f"Problem defined with {problem['num_vars']} variables and {2**10} samples"
    )

    # Generate samples
    param_values = sample(problem, 2**10, calc_second_order=False)

    # Evaluate model at each sample point
    x = np.linspace(-1, 1, 100)
    y = np.array([calculate_volume(x, *params) for params in param_values])

    # Perform Sobol analysis
    Si = analyze(problem, y[:, 0], calc_second_order=False)

    # Extract the sensitivity indices
    S1 = Si["S1"]
    S1_conf = Si["S1_conf"]
    names = problem["names"]

    logger.info(
        f"Sensitivity analysis completed. Top parameter: {names[np.argmax(S1)]} "
        f"(S1={S1[np.argmax(S1)]:.3f})"
    )

    # ===== VOLUME-BASED TORNADO CHART (PRIMARY - MORE INTUITIVE) =====
    # Calculate baseline volume at mean parameter values
    baseline_params = {
        name: (bound[0] + bound[1]) / 2
        for name, bound in zip(problem["names"], problem["bounds"], strict=True)
    }
    baseline_volume = calculate_volume(1, **baseline_params)

    # Calculate volume impacts for each parameter
    volume_impacts = []
    for param_name, (min_val, max_val) in zip(
        problem["names"], problem["bounds"], strict=True
    ):
        params_at_min = baseline_params.copy()
        params_at_min[param_name] = min_val
        vol_min = calculate_volume(1, **params_at_min)

        params_at_max = baseline_params.copy()
        params_at_max[param_name] = max_val
        vol_max = calculate_volume(1, **params_at_max)

        volume_impacts.append(
            {
                "name": param_name,
                "vol_min": vol_min,
                "vol_max": vol_max,
                "low_impact": vol_min - baseline_volume,
                "high_impact": vol_max - baseline_volume,
                "range": abs(vol_max - vol_min),
            }
        )

    # Sort by impact range for visualization
    volume_impacts_sorted = sorted(volume_impacts, key=lambda x: x["range"])

    # Create volume-based tornado chart
    plt.figure(figsize=(12, 7))
    y_pos = np.arange(len(volume_impacts_sorted))
    param_names_sorted = [imp["name"] for imp in volume_impacts_sorted]
    low_impacts = np.array([imp["low_impact"] for imp in volume_impacts_sorted])
    high_impacts = np.array([imp["high_impact"] for imp in volume_impacts_sorted])

    plt.barh(
        y_pos,
        low_impacts,
        height=0.6,
        align="center",
        alpha=0.8,
        color="steelblue",
        edgecolor="black",
        linewidth=1.5,
        label="At Minimum",
    )
    plt.barh(
        y_pos,
        high_impacts,
        height=0.6,
        align="center",
        alpha=0.8,
        color="steelblue",
        edgecolor="black",
        linewidth=1.5,
        label="At Maximum",
    )

    # Add baseline reference line
    plt.axvline(x=0, color="red", linestyle="--", linewidth=2.5, alpha=0.8)
    plt.text(
        0,
        len(volume_impacts_sorted) - 0.5,
        f"Baseline: {baseline_volume:.1f} MMbbl",
        ha="center",
        fontsize=10,
        fontweight="bold",
        color="red",
        bbox={"boxstyle": "round", "facecolor": "yellow", "alpha": 0.3},
    )

    # Add value labels on bars
    for i, (low, high) in enumerate(zip(low_impacts, high_impacts, strict=True)):
        if low < 0:
            plt.text(
                low - 5,
                i,
                f"{low:.0f}",
                ha="right",
                va="center",
                fontweight="bold",
                fontsize=9,
            )
        else:
            plt.text(
                low + 5,
                i,
                f"{low:.0f}",
                ha="left",
                va="center",
                fontweight="bold",
                fontsize=9,
            )

        if high > 0:
            plt.text(
                high + 5,
                i,
                f"{high:+.0f}",
                ha="left",
                va="center",
                fontweight="bold",
                fontsize=9,
            )
        else:
            plt.text(
                high - 5,
                i,
                f"{high:.0f}",
                ha="right",
                va="center",
                fontweight="bold",
                fontsize=9,
            )

    plt.yticks(y_pos, [p.replace("_", " ").title() for p in param_names_sorted])
    plt.xlabel("Volume Change from Baseline (MMbbl)", fontsize=12, fontweight="bold")
    plt.title(
        "Tornado Chart - STOIIP Volume Impacts\n(Practical View: Shows Actual Volume Ranges)",
        fontsize=13,
        fontweight="bold",
    )
    plt.grid(True, alpha=0.3, axis="x")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

    # ===== SENSITIVITY INDEX TORNADO CHART (SECONDARY - TECHNICAL REFERENCE) =====
    # Sort by sensitivity index for comparison
    sorted_indices = np.argsort(S1)
    sorted_S1 = S1[sorted_indices]
    sorted_S1_conf = S1_conf[sorted_indices]
    sorted_names = [names[i] for i in sorted_indices]

    plt.figure(figsize=(10, 6))
    plt.barh(
        range(len(sorted_S1)),
        sorted_S1,
        xerr=sorted_S1_conf,
        align="center",
        alpha=0.7,
        color="darkorange",
        ecolor="black",
        capsize=5,
    )
    plt.yticks(
        range(len(sorted_S1)), [n.replace("_", " ").title() for n in sorted_names]
    )
    plt.xlabel("First-order Sensitivity Index (S1)", fontsize=12, fontweight="bold")
    plt.title(
        "Tornado Chart - Sensitivity Indices\n(Technical Reference: Normalized Importance)",
        fontsize=13,
        fontweight="bold",
    )
    plt.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.show()


def cutoffs_analysis(
    df,
    percentile=95,
    plot=False,
    return_dict=False,
    n_steps=50,
    porosity_col=None,
    saturation_col=None,
    vsh_col=None,
    tvd_col=None,
    fluid_type_col=None,
):
    """Perform sensitivity analysis on Vshale, PHIT and SWT cutoffs against hydrocarbon pore volume.

    Calculates the cumulative hydrocarbon pore volume (HCPV) and net pay retention across
    independent marginal cutoff sweeps, determining empirical cutoff thresholds corresponding
    to the specified target recovery percentile (default 95%) plus the joint retained HCPV %.

    For a selected sample set, the HCPV basis is

    $$
    HCPV=\\sum_{i\\in\\mathrm{retained}}\\phi_i(1-S_{w,i})h_i
    $$

    where $h_i$ is the sample thickness (or equal sample weight when no
    true-vertical-thickness column is supplied). The reported cutoffs are
    data-dependent sensitivity results, not universal petrophysical limits.

    Args:
        df (pd.DataFrame): A DataFrame containing Vclay/Vshale, porosity, and saturation columns.
        percentile (float, optional): Target recovery percentage (50-99.9) of maximum HCPV. Defaults to 95.
        plot (bool, optional): Whether to display sensitivity crossplots via matplotlib. Defaults to False.
        return_dict (bool, optional): If True, returns full structured sensitivity curves for UI/APIs. Defaults to False.
        n_steps (int, optional): Number of evaluation points along each sensitivity sweep. Defaults to 50.
        porosity_col (str, optional): Exact porosity column to use (e.g. 'PHIE'). When given there is no
            fallback to other porosity curves. When None, the first of PHIT/PHIE/PHI/POROSITY is used.
        saturation_col (str, optional): Exact saturation column to use (e.g. 'SWE'). When given there is no
            fallback to other saturation curves. When None, the first of SWT/SW/SWE is used.
        vsh_col (str, optional): Exact shale/clay volume column to use (e.g. 'VCLAY' or 'VSHALE') so
            calibration matches the curve used by Reservoir Summary. When None, prefers VCLAY then VSHALE/VSH/VWCL.
        tvd_col (str, optional): Optional TVD/TVDSS column for true vertical thickness (TVT) weighting.
        fluid_type_col (str, optional): Optional fluid-phase column to exclude water-leg intervals from HCPV baseline.

    Returns:
        tuple[float, float, float] or dict: (optimal_vsh_cut, optimal_phit_cut, optimal_sw_cut),
                                            or full sensitivity dictionary when return_dict=True.

    Assumptions:
        - Marginal 1D sweeps evaluate each property independently against total
          hydrocarbon pore volume (HCPV); the joint retained HCPV may be lower
          than the marginal target percentile due to parameter interaction.
        - Porosity, shale volume, and saturation are in fraction (`v/v`); uses
          TVT weights when ``TVD``/``TVDSS`` is provided, otherwise MD.
        - Explicit water legs (``FLUID_TYPE``) and coal seams are excluded from
          the baseline HCPV when those columns are present.

    References:
        Worthington, P.F. and Cosentino, L. (2005). The Role of Cutoffs in
        Integrated Reservoir Studies. SPE Reservoir Evaluation & Engineering,
        8(4), 276-290.
    """
    logger.debug(
        f"Starting cutoffs sensitivity analysis (target percentile={percentile}%)"
    )

    c_cols = {str(c).strip().upper(): c for c in df.columns}
    if vsh_col:
        vsh_key = str(vsh_col).strip().upper()
        resolved_vsh_col = c_cols.get(vsh_key) or next(
            (c_cols[k] for k in ("VCLAY", "VSHALE", "VSH", "VWCL") if k in c_cols),
            None,
        )
    else:
        resolved_vsh_col = next(
            (c_cols[k] for k in ("VCLAY", "VSHALE", "VSH", "VWCL") if k in c_cols),
            None,
        )
    phi_candidates = (
        (str(porosity_col).strip().upper(),)
        if porosity_col
        else ("PHIT", "PHIE", "PHI", "POROSITY")
    )
    sw_candidates = (
        (str(saturation_col).strip().upper(),)
        if saturation_col
        else ("SWT", "SW", "SWE")
    )
    phi_col = next((c_cols[k] for k in phi_candidates if k in c_cols), None)
    sw_col = next((c_cols[k] for k in sw_candidates if k in c_cols), None)

    if not resolved_vsh_col or not phi_col or not sw_col:
        logger.warning(
            "cutoffs_analysis requires Vshale/Vclay, PHIT, and SWT columns; returning defaults."
        )
        if return_dict:
            return {
                "optimal_cutoffs": {"vshale": 0.40, "phit": 0.05, "swt": 0.80},
                "percentile": percentile,
                "vsh_curve": resolved_vsh_col,
                "thickness_basis": "MD",
                "joint_hcpv_pct": 0.0,
                "total_gross": 0.0,
                "total_hcpv": 0.0,
                "vsh_sensitivity": [],
                "phi_sensitivity": [],
                "sw_sensitivity": [],
            }
        return 0.40, 0.05, 0.80

    h_col = next((c_cols[k] for k in ("H", "THICKNESS", "DZ") if k in c_cols), None)
    thickness_basis = "MD"
    tvd_candidates = (str(tvd_col).strip().upper(),) if tvd_col else ("TVD", "TVDSS")
    resolved_tvd_col = next((c_cols[k] for k in tvd_candidates if k in c_cols), None)
    if h_col:
        h_arr = (
            pd.to_numeric(df[h_col], errors="coerce")
            .fillna(0.1524)
            .to_numpy(dtype=float)
        )
        thickness_basis = "TVT" if resolved_tvd_col else "MD"
    elif resolved_tvd_col:
        tvd_vals = pd.to_numeric(df[resolved_tvd_col], errors="coerce").to_numpy(
            dtype=float
        )
        if (
            np.isfinite(tvd_vals).sum() >= 2
            and float(np.nanmax(tvd_vals) - np.nanmin(tvd_vals)) > 0
        ):
            h_arr = _infer_sample_thickness_1d(tvd_vals)
            thickness_basis = "TVT"
        elif "DEPTH" in c_cols or "DEPT" in c_cols:
            d_col = c_cols.get("DEPTH", c_cols.get("DEPT"))
            d = pd.to_numeric(df[d_col], errors="coerce").to_numpy(dtype=float)
            h_arr = _infer_sample_thickness_1d(d)
        else:
            h_arr = np.ones(len(df), dtype=float) * 0.1524
    elif "DEPTH" in c_cols or "DEPT" in c_cols:
        d_col = c_cols.get("DEPTH", c_cols.get("DEPT"))
        d = pd.to_numeric(df[d_col], errors="coerce").to_numpy(dtype=float)
        h_arr = _infer_sample_thickness_1d(d)
    else:
        h_arr = np.ones(len(df), dtype=float) * 0.1524

    vsh_s = (
        pd.to_numeric(df[resolved_vsh_col], errors="coerce")
        .fillna(1.0)
        .to_numpy(dtype=float)
    )
    phi_s = (
        pd.to_numeric(df[phi_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    )
    sw_s = pd.to_numeric(df[sw_col], errors="coerce").fillna(1.0).to_numpy(dtype=float)

    valid = (
        np.isfinite(vsh_s)
        & np.isfinite(phi_s)
        & np.isfinite(sw_s)
        & np.isfinite(h_arr)
        & (h_arr > 0)
    )
    if not np.any(valid):
        if return_dict:
            return {
                "optimal_cutoffs": {"vshale": 0.40, "phit": 0.05, "swt": 0.80},
                "percentile": percentile,
                "vsh_curve": resolved_vsh_col,
                "thickness_basis": thickness_basis,
                "joint_hcpv_pct": 0.0,
                "total_gross": 0.0,
                "total_hcpv": 0.0,
                "vsh_sensitivity": [],
                "phi_sensitivity": [],
                "sw_sensitivity": [],
            }
        return 0.40, 0.05, 0.80

    vsh = np.clip(vsh_s[valid], 0.0, 1.0)
    phi = np.clip(phi_s[valid], 0.0, 1.0)
    sw = np.clip(sw_s[valid], 0.0, 1.0)
    h = h_arr[valid]

    # Exclude non-hydrocarbon water-leg intervals and coal seams from baseline HCPV
    resolved_ft_col = (
        c_cols.get(str(fluid_type_col).strip().upper())
        if fluid_type_col
        else c_cols.get("FLUID_TYPE")
    )
    hc_mask = np.ones(len(vsh), dtype=bool)
    if resolved_ft_col is not None:
        ft_series = (
            pd.Series(df[resolved_ft_col].to_numpy(dtype=object)[valid])
            .astype(str)
            .str.upper()
            .str.strip()
        )
        cand_hc = ~ft_series.isin(
            ["WATER", "NON_RESERVOIR", "DRY", "WET", "NONE", "NAN"]
        )
        if np.any(cand_hc.to_numpy()):
            hc_mask = cand_hc.to_numpy()

    non_coal_mask = np.ones(len(vsh), dtype=bool)
    for c_cand in ("COAL_FLAG", "VCOAL"):
        if c_cand in c_cols:
            c_vals = (
                pd.to_numeric(df[c_cols[c_cand]], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)[valid]
            )
            non_coal_mask &= c_vals < 0.5

    # Baseline Hydrocarbon Pore Volume: h * phi * (1 - sw) (zeroed in explicit water legs & coal)
    raw_hcpv_sample = np.where(
        non_coal_mask, h * phi * np.clip(1.0 - sw, 0.0, 1.0), 0.0
    )
    hcpv_sample = np.where(hc_mask, raw_hcpv_sample, 0.0)
    if float(np.sum(hcpv_sample)) <= 0 and float(np.sum(raw_hcpv_sample)) > 0:
        hcpv_sample = raw_hcpv_sample
    total_hcpv = float(np.sum(hcpv_sample))
    total_gross = float(np.sum(h))

    if total_hcpv <= 0 or total_gross <= 0:
        if return_dict:
            return {
                "optimal_cutoffs": {"vshale": 0.40, "phit": 0.05, "swt": 0.80},
                "percentile": percentile,
                "vsh_curve": resolved_vsh_col,
                "thickness_basis": thickness_basis,
                "joint_hcpv_pct": 0.0,
                "total_gross": round(total_gross, 1),
                "total_hcpv": 0.0,
                "vsh_sensitivity": [],
                "phi_sensitivity": [],
                "sw_sensitivity": [],
            }
        return 0.40, 0.05, 0.80

    pct_target = float(percentile)

    # 1. Marginal Sensitivity Analysis for VSHALE/VCLAY (vsh_cut: 0.05 -> 0.95)
    vsh_steps = np.linspace(0.05, 0.95, n_steps)
    vsh_results = []
    optimal_vsh_cut = 0.40
    found_vsh = False

    for v_cut in vsh_steps:
        m = vsh <= v_cut
        h_ret = float(np.sum(hcpv_sample[m]))
        n_ret = float(np.sum(h[m]))
        h_pct = (h_ret / total_hcpv * 100.0) if total_hcpv > 0 else 0.0
        ntg = (n_ret / total_gross) if total_gross > 0 else 0.0
        vsh_results.append(
            {
                "cutoff": round(float(v_cut), 3),
                "hcpv": round(h_ret, 2),
                "hcpv_pct": round(h_pct, 1),
                "net_pay": round(n_ret, 1),
                "ntg": round(ntg, 3),
            }
        )
        if not found_vsh and h_pct >= pct_target:
            optimal_vsh_cut = round(float(v_cut), 3)
            found_vsh = True

    if not found_vsh and vsh_results:
        optimal_vsh_cut = vsh_results[-1]["cutoff"]

    # 2. Marginal Sensitivity Analysis for Porosity (phi_cut: 0.01 -> 0.35)
    # Evaluated independently against total_hcpv so Step 1's 5% loss does not starve Step 2.
    phi_steps = np.linspace(0.01, 0.35, n_steps)
    phi_results = []
    optimal_phit_cut = 0.05
    found_phi = False

    for p_cut in phi_steps:
        m = phi >= p_cut
        h_ret = float(np.sum(hcpv_sample[m]))
        n_ret = float(np.sum(h[m]))
        h_pct = (h_ret / total_hcpv * 100.0) if total_hcpv > 0 else 0.0
        ntg = (n_ret / total_gross) if total_gross > 0 else 0.0
        phi_results.append(
            {
                "cutoff": round(float(p_cut), 3),
                "hcpv": round(h_ret, 2),
                "hcpv_pct": round(h_pct, 1),
                "net_pay": round(n_ret, 1),
                "ntg": round(ntg, 3),
            }
        )

    # Pick the largest phi cutoff that still retains >= target percentile of HCPV
    for r in phi_results:
        if r["hcpv_pct"] >= pct_target:
            optimal_phit_cut = r["cutoff"]
            found_phi = True

    if not found_phi and phi_results:
        optimal_phit_cut = phi_results[0]["cutoff"]

    # 3. Marginal Sensitivity Analysis for Water Saturation (sw_cut: 0.20 -> 0.95)
    sw_steps = np.linspace(0.20, 0.95, n_steps)
    sw_results = []
    optimal_sw_cut = 0.80
    found_sw = False

    for s_cut in sw_steps:
        m = sw <= s_cut
        h_ret = float(np.sum(hcpv_sample[m]))
        n_ret = float(np.sum(h[m]))
        h_pct = (h_ret / total_hcpv * 100.0) if total_hcpv > 0 else 0.0
        ntg = (n_ret / total_gross) if total_gross > 0 else 0.0
        sw_results.append(
            {
                "cutoff": round(float(s_cut), 3),
                "hcpv": round(h_ret, 2),
                "hcpv_pct": round(h_pct, 1),
                "net_pay": round(n_ret, 1),
                "ntg": round(ntg, 3),
            }
        )
        if not found_sw and h_pct >= pct_target:
            optimal_sw_cut = round(float(s_cut), 3)
            found_sw = True

    if not found_sw and sw_results:
        optimal_sw_cut = sw_results[-1]["cutoff"]

    # Joint HCPV retention when all three marginal optimal cutoffs are applied together
    m_joint = (
        (vsh <= optimal_vsh_cut) & (phi >= optimal_phit_cut) & (sw <= optimal_sw_cut)
    )
    joint_hcpv_pct = round(float(np.sum(hcpv_sample[m_joint])) / total_hcpv * 100.0, 1)

    logger.info(
        f"Optimal cutoffs ({pct_target}% marginal HCPV, {joint_hcpv_pct}% joint, "
        f"curve={resolved_vsh_col}, basis={thickness_basis}) - "
        f"Vsh: {optimal_vsh_cut:.3f}, Phi: {optimal_phit_cut:.3f}, Sw: {optimal_sw_cut:.3f}"
    )

    if plot:
        try:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].plot(
                [r["cutoff"] for r in vsh_results],
                [r["hcpv_pct"] for r in vsh_results],
                "b-",
                label="HCPV %",
            )
            axes[0].axvline(
                optimal_vsh_cut,
                color="r",
                linestyle="--",
                label=f"Opt {resolved_vsh_col}={optimal_vsh_cut}",
            )
            axes[0].set_xlabel(f"{resolved_vsh_col} Cutoff")
            axes[0].set_ylabel("HCPV Retained (%)")
            axes[0].grid(True)
            axes[0].legend()

            axes[1].plot(
                [r["cutoff"] for r in phi_results],
                [r["hcpv_pct"] for r in phi_results],
                "g-",
                label="HCPV %",
            )
            axes[1].axvline(
                optimal_phit_cut,
                color="r",
                linestyle="--",
                label=f"Opt {phi_col}={optimal_phit_cut}",
            )
            axes[1].set_xlabel(f"{phi_col} Cutoff")
            axes[1].grid(True)
            axes[1].legend()

            axes[2].plot(
                [r["cutoff"] for r in sw_results],
                [r["hcpv_pct"] for r in sw_results],
                "m-",
                label="HCPV %",
            )
            axes[2].axvline(
                optimal_sw_cut,
                color="r",
                linestyle="--",
                label=f"Opt {sw_col}={optimal_sw_cut}",
            )
            axes[2].set_xlabel(f"{sw_col} Cutoff")
            axes[2].grid(True)
            axes[2].legend()

            plt.tight_layout()
            plt.show()
        except Exception as exc:
            logger.debug(f"Plotting skipped in cutoffs_analysis: {exc}")

    if return_dict:
        return {
            "optimal_cutoffs": {
                "vshale": optimal_vsh_cut,
                "phit": optimal_phit_cut,
                "swt": optimal_sw_cut,
            },
            "percentile": pct_target,
            "vsh_curve": resolved_vsh_col,
            "thickness_basis": thickness_basis,
            "joint_hcpv_pct": joint_hcpv_pct,
            "total_gross": round(total_gross, 1),
            "total_hcpv": round(total_hcpv, 2),
            "vsh_sensitivity": vsh_results,
            "phi_sensitivity": phi_results,
            "sw_sensitivity": sw_results,
        }

    return optimal_vsh_cut, optimal_phit_cut, optimal_sw_cut


from quick_pp.upscaling import (  # noqa: E402
    arith_upscale,
    block_logs,
    cardwell_parsons_bounds,
    expand_blocked_logs,
    geom_upscale,
    harm_upscale,
    majority_upscale,
    plot_upscaled_logs,
    pore_volume_upscale,
    power_law_upscale,
    upscale_logs,
    upscale_permeability,
)
