"""Industry-standard Core-to-Log Parity QC and Root-Cause Diagnostics (SSOT).

Provides unified, petrophysically rigorous parity evaluation for:
- Core porosity (``CPORE``) vs log-estimated porosity (``PHIT`` / ``PHIE``)
- Core permeability (``CPERM``) vs predicted permeability (``PERM`` / ``PERM_TRANS``)
- Core grain density (``CGD``) vs model matrix grain density (``RHO_MA``)

Includes:
- Exact depth-interpolated sampling matching ``coreParityMetrics.ts``
- MSE bias/variance decomposition, Lin's CCC, Nash-Sutcliffe 1:1 R², Reduced Major Axis slope
- Core-run (barrel) detection & 1D lag-correlogram depth-mismatch diagnostics
- Shoulder-bed gradient flagging & optional core-to-log vertical resolution smoothing
- Automated root-cause classification (depth mismatch, over/under-estimate with CGD/VCLAY/HC/overburden
  sub-hints, slope/endpoint, badhole/washout contamination, thin-bed/heterogeneity)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PERM_LOG_FLOOR_MD = 1e-3
PORO_NARROW_STD_THRESHOLD = 0.02
PERM_NARROW_STD_THRESHOLD = 0.5


def _round(v: Optional[float], dp: int) -> Optional[float]:
    if v is None or not np.isfinite(v):
        return None
    return round(float(v), dp)


def normalize_porosity_fraction(values: np.ndarray) -> np.ndarray:
    """Convert porosity values to v/v fraction if recorded in percent (> 1.0)."""
    arr = np.asarray(values, dtype=float).copy()
    finite = np.isfinite(arr)
    if finite.any() and float(np.nanmedian(arr[finite])) > 1.0:
        arr[finite] = arr[finite] / 100.0
    else:
        arr[finite & (arr > 1.0)] = arr[finite & (arr > 1.0)] / 100.0
    return arr


def sample_log_at_depths(
    log_depths: np.ndarray,
    log_values: np.ndarray,
    target_depths: np.ndarray,
    *,
    tolerance_m: float = 0.5,
    mode: str = "linear",
    excluded_mask: Optional[np.ndarray] = None,
    min_value: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a monotonically increasing depth-indexed log curve at arbitrary plug depths.

    Uses linear (or log10 for permeability) interpolation between clean bracketing
    samples within ``tolerance_m``, falling back to nearest clean neighbor.

    Returns ``(sampled_values, nearest_indices, is_excluded_at_target)``.
    """
    n_t = len(target_depths)
    out_val = np.full(n_t, np.nan, dtype=float)
    out_idx = np.full(n_t, -1, dtype=int)
    out_excl = np.zeros(n_t, dtype=bool)

    if len(log_depths) == 0 or n_t == 0:
        return out_val, out_idx, out_excl

    # Ensure ascending order
    order = np.argsort(log_depths)
    ld = np.asarray(log_depths, dtype=float)[order]
    lv = np.asarray(log_values, dtype=float)[order]
    lex = (
        np.asarray(excluded_mask, dtype=bool)[order]
        if excluded_mask is not None and len(excluded_mask) == len(log_depths)
        else np.zeros(len(ld), dtype=bool)
    )

    valid_curve = np.isfinite(lv)
    if mode == "log10":
        valid_curve &= lv > 0.0
    if min_value is not None:
        valid_curve &= lv >= float(min_value)

    hi_arr = np.searchsorted(ld, target_depths, side="left")
    hi_arr = np.clip(hi_arr, 0, len(ld) - 1)
    lo_arr = np.maximum(hi_arr - 1, 0)

    for i in range(n_t):
        td = float(target_depths[i])
        if not np.isfinite(td):
            continue
        lo = int(lo_arr[i])
        hi = int(hi_arr[i])
        d_lo = float(ld[lo])
        d_hi = float(ld[hi])
        dist_lo = abs(td - d_lo)
        dist_hi = abs(d_hi - td)
        near = lo if dist_lo <= dist_hi else hi
        near_dist = min(dist_lo, dist_hi)

        if not np.isfinite(near_dist) or near_dist > tolerance_m:
            continue

        out_idx[i] = int(order[near])
        out_excl[i] = bool(lex[near])

        if lo == hi or near_dist < 1e-6:
            if valid_curve[near]:
                out_val[i] = float(lv[near])
            continue

        span = d_hi - d_lo
        bracket_clean = (not lex[lo]) and (not lex[hi])
        if (
            span > 1e-9
            and d_lo <= td <= d_hi
            and bracket_clean
            and valid_curve[lo]
            and valid_curve[hi]
        ):
            t = (td - d_lo) / span
            if mode == "log10":
                out_val[i] = float(
                    10.0
                    ** (np.log10(lv[lo]) + t * (np.log10(lv[hi]) - np.log10(lv[lo])))
                )
            else:
                out_val[i] = float(lv[lo] + t * (lv[hi] - lv[lo]))
        elif valid_curve[near]:
            out_val[i] = float(lv[near])

    return out_val, out_idx, out_excl


def compute_agreement_stats(
    xs: np.ndarray, ys: np.ndarray
) -> Dict[str, Optional[float]]:
    """Compute 1:1 Nash-Sutcliffe R², Lin's CCC, Pearson r/r², OLS and RMA slopes."""
    n = len(xs)
    if n < 2:
        return {
            "r2": None,
            "ccc": None,
            "pearson_r": None,
            "pearson_r2": None,
            "std_x": None,
            "std_y": None,
            "slope": 1.0,
            "intercept": 0.0,
            "rma_slope": 1.0,
        }

    mean_x = float(np.mean(xs))
    mean_y = float(np.mean(ys))
    dx = xs - mean_x
    dy = ys - mean_y
    var_x_sum = float(np.sum(dx * dx))
    var_y_sum = float(np.sum(dy * dy))
    cov_sum = float(np.sum(dx * dy))
    sq_err = float(np.sum((ys - xs) ** 2))

    var_x = var_x_sum / n
    var_y = var_y_sum / n
    cov = cov_sum / n
    std_x = float(np.sqrt(var_x))
    std_y = float(np.sqrt(var_y))

    r2 = _round(1.0 - sq_err / var_x_sum, 3) if var_x_sum > 1e-12 else None

    slope = cov_sum / var_x_sum if var_x_sum > 1e-12 else 1.0
    intercept = mean_y - slope * mean_x if var_x_sum > 1e-12 else 0.0

    pearson_r = None
    pearson_r2 = None
    if var_x_sum > 1e-12 and var_y_sum > 1e-12:
        r_raw = float(np.clip(cov_sum / np.sqrt(var_x_sum * var_y_sum), -1.0, 1.0))
        pearson_r = _round(r_raw, 3)
        pearson_r2 = _round(r_raw * r_raw, 3)

    # Reduced Major Axis (geometric mean) slope — preferred when both X and Y have noise
    rma_slope = 1.0
    if std_x > 1e-9 and std_y > 1e-9:
        sign = 1.0 if cov_sum >= 0 else -1.0
        rma_slope = float(sign * (std_y / std_x))

    ccc = None
    ccc_denom = var_x + var_y + (mean_x - mean_y) ** 2
    if ccc_denom > 1e-12:
        ccc = _round(float(np.clip((2.0 * cov) / ccc_denom, -1.0, 1.0)), 3)

    return {
        "r2": r2,
        "ccc": ccc,
        "pearson_r": pearson_r,
        "pearson_r2": pearson_r2,
        "std_x": std_x,
        "std_y": std_y,
        "slope": float(slope),
        "intercept": float(intercept),
        "rma_slope": float(rma_slope),
    }


def compute_porosity_parity_stats(
    core_vals: Sequence[float] | np.ndarray,
    log_vals: Sequence[float] | np.ndarray,
    *,
    excluded_mask: Optional[Sequence[bool] | np.ndarray] = None,
    curve: str = "PHIT",
) -> Dict[str, Any]:
    """Compute Core (CPORE) vs Log Porosity parity metrics (SSOT)."""
    cx_all = np.asarray(core_vals, dtype=float)
    ly_all = np.asarray(log_vals, dtype=float)
    n_in = min(len(cx_all), len(ly_all))
    cx_all = cx_all[:n_in]
    ly_all = ly_all[:n_in]

    excl_arr = (
        np.asarray(excluded_mask, dtype=bool)[:n_in]
        if excluded_mask is not None
        else np.zeros(n_in, dtype=bool)
    )

    valid_all = (
        np.isfinite(cx_all) & np.isfinite(ly_all) & (cx_all > 0.0) & (ly_all >= 0.0)
    )
    clean = valid_all & (~excl_arr)
    total_count = int(valid_all.sum())
    count = int(clean.sum())
    excluded_count = total_count - count

    out: Dict[str, Any] = {
        "curve": str(curve).upper(),
        "count": count,
        "total_count": total_count,
        "excluded_count": excluded_count,
        "rmse": None,
        "unbiased_rmse": None,
        "mae": None,
        "bias": None,
        "bias_mse_pct": None,
        "mape": None,
        "r2": None,
        "ccc": None,
        "pearson_r": None,
        "pearson_r2": None,
        "std_core": None,
        "narrow_range": False,
        "within_2pu_pct": None,
        "slope": 1.0,
        "intercept": 0.0,
        "rma_slope": 1.0,
        "median_err": None,
        "p25_err": None,
        "p75_err": None,
        "iqr_err": None,
        "mean_core": None,
        "mean_log": None,
    }
    if count == 0:
        return out

    xs = cx_all[clean]
    ys = ly_all[clean]
    err = ys - xs
    abs_err = np.abs(err)

    mse = float(np.mean(err * err))
    bias_raw = float(np.mean(err))
    unbiased_mse = max(0.0, mse - bias_raw * bias_raw)

    out["rmse"] = _round(np.sqrt(mse), 4)
    out["unbiased_rmse"] = _round(np.sqrt(unbiased_mse), 4)
    out["mae"] = _round(float(np.mean(abs_err)), 4)
    out["bias"] = _round(bias_raw, 4)
    out["bias_mse_pct"] = (
        int(round((bias_raw * bias_raw * 100.0) / mse)) if mse > 1e-12 else 0
    )
    out["within_2pu_pct"] = _round(float(np.mean(abs_err <= 0.02 + 1e-9) * 100.0), 1)
    out["mean_core"] = _round(float(np.mean(xs)), 4)
    out["mean_log"] = _round(float(np.mean(ys)), 4)

    p25, p50, p75 = np.percentile(err, [25, 50, 75])
    out["p25_err"] = _round(p25, 4)
    out["median_err"] = _round(p50, 4)
    out["p75_err"] = _round(p75, 4)
    out["iqr_err"] = _round(p75 - p25, 4)

    mape_mask = xs > 1e-4
    if mape_mask.any():
        out["mape"] = _round(
            float(np.mean((abs_err[mape_mask] / xs[mape_mask]) * 100.0)), 1
        )

    if count > 1:
        ag = compute_agreement_stats(xs, ys)
        out["r2"] = ag["r2"]
        out["ccc"] = ag["ccc"]
        out["pearson_r"] = ag["pearson_r"]
        out["pearson_r2"] = ag["pearson_r2"]
        out["std_core"] = _round(ag["std_x"], 4)
        out["narrow_range"] = bool(
            ag["std_x"] is not None and ag["std_x"] < PORO_NARROW_STD_THRESHOLD
        )
        out["slope"] = _round(ag["slope"], 4) or 1.0
        out["intercept"] = _round(ag["intercept"], 4) or 0.0
        out["rma_slope"] = _round(ag["rma_slope"], 4) or 1.0

    return out


def compute_perm_parity_stats(
    core_vals: Sequence[float] | np.ndarray,
    log_vals: Sequence[float] | np.ndarray,
    *,
    excluded_mask: Optional[Sequence[bool] | np.ndarray] = None,
    curve: str = "PERM",
) -> Dict[str, Any]:
    """Compute Core (CPERM) vs Predicted Permeability parity metrics in log10(mD) space."""
    kx_all = np.asarray(core_vals, dtype=float)
    ky_all = np.asarray(log_vals, dtype=float)
    n_in = min(len(kx_all), len(ky_all))
    kx_all = kx_all[:n_in]
    ky_all = ky_all[:n_in]
    excl_arr = (
        np.asarray(excluded_mask, dtype=bool)[:n_in]
        if excluded_mask is not None
        else np.zeros(n_in, dtype=bool)
    )

    finite_pos = (
        np.isfinite(kx_all) & np.isfinite(ky_all) & (kx_all > 0.0) & (ky_all > 0.0)
    )
    above_floor = (
        finite_pos & (kx_all >= PERM_LOG_FLOOR_MD) & (ky_all >= PERM_LOG_FLOOR_MD)
    )
    below_floor = int((finite_pos & (~above_floor)).sum())
    clean = above_floor & (~excl_arr)
    total_count = int(above_floor.sum())
    count = int(clean.sum())
    excluded_count = total_count - count

    out: Dict[str, Any] = {
        "curve": str(curve).upper(),
        "count": count,
        "total_count": total_count,
        "excluded_count": excluded_count,
        "below_floor_count": below_floor,
        "log10_rmse": None,
        "unbiased_log10_rmse": None,
        "log10_mae": None,
        "log10_bias": None,
        "bias_mse_pct": None,
        "factor_error": None,
        "bias_factor": None,
        "r2": None,
        "ccc": None,
        "pearson_r": None,
        "pearson_r2": None,
        "std_log10_core": None,
        "narrow_range": False,
        "within_half_dec_pct": None,
        "within_one_dec_pct": None,
        "slope": 1.0,
        "intercept": 0.0,
        "rma_slope": 1.0,
        "median_err": None,
        "p25_err": None,
        "p75_err": None,
    }
    if count == 0:
        return out

    xs = np.log10(kx_all[clean])
    ys = np.log10(ky_all[clean])
    diff = ys - xs
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    bias_raw = float(np.mean(diff))
    mae_raw = float(np.mean(abs_diff))
    unbiased_mse = max(0.0, mse - bias_raw * bias_raw)

    out["log10_rmse"] = _round(np.sqrt(mse), 3)
    out["unbiased_log10_rmse"] = _round(np.sqrt(unbiased_mse), 3)
    out["log10_mae"] = _round(mae_raw, 3)
    out["log10_bias"] = _round(bias_raw, 3)
    out["bias_mse_pct"] = (
        int(round((bias_raw * bias_raw * 100.0) / mse)) if mse > 1e-12 else 0
    )
    out["factor_error"] = _round(10.0**mae_raw, 2)
    out["bias_factor"] = _round(10.0**bias_raw, 2)
    out["within_half_dec_pct"] = _round(
        float(np.mean(abs_diff <= 0.5 + 1e-9) * 100.0), 1
    )
    out["within_one_dec_pct"] = _round(
        float(np.mean(abs_diff <= 1.0 + 1e-9) * 100.0), 1
    )

    p25, p50, p75 = np.percentile(diff, [25, 50, 75])
    out["p25_err"] = _round(p25, 3)
    out["median_err"] = _round(p50, 3)
    out["p75_err"] = _round(p75, 3)

    if count > 1:
        ag = compute_agreement_stats(xs, ys)
        out["r2"] = ag["r2"]
        out["ccc"] = ag["ccc"]
        out["pearson_r"] = ag["pearson_r"]
        out["pearson_r2"] = ag["pearson_r2"]
        out["std_log10_core"] = _round(ag["std_x"], 3)
        out["narrow_range"] = bool(
            ag["std_x"] is not None and ag["std_x"] < PERM_NARROW_STD_THRESHOLD
        )
        out["slope"] = _round(ag["slope"], 4) or 1.0
        out["intercept"] = _round(ag["intercept"], 4) or 0.0
        out["rma_slope"] = _round(ag["rma_slope"], 4) or 1.0

    return out


def compute_grain_density_parity_stats(
    cgd_vals: Sequence[float] | np.ndarray,
    rho_ma_vals: Sequence[float] | np.ndarray,
    *,
    excluded_mask: Optional[Sequence[bool] | np.ndarray] = None,
    rho_fluid: float = 1.0,
) -> Dict[str, Any]:
    """Compare Core Grain Density (CGD) against model matrix density (RHO_MA).

    Quantifies the implied density-porosity bias in porosity units (p.u.):
    $$
    \\Delta\\phi\\approx
    \\frac{\\rho_{ma}-\\rho_{cgd}}{\\rho_{ma}-\\rho_{fluid}}.
    $$
    """
    cx = np.asarray(cgd_vals, dtype=float)
    ly = np.asarray(rho_ma_vals, dtype=float)
    n_in = min(len(cx), len(ly))
    cx = cx[:n_in]
    ly = ly[:n_in]
    excl = (
        np.asarray(excluded_mask, dtype=bool)[:n_in]
        if excluded_mask is not None
        else np.zeros(n_in, dtype=bool)
    )
    valid = (
        np.isfinite(cx)
        & np.isfinite(ly)
        & (cx >= 2.0)
        & (cx <= 3.5)
        & (ly >= 2.0)
        & (ly <= 3.5)
    )
    clean = valid & (~excl)
    count = int(clean.sum())
    if count == 0:
        return {
            "count": 0,
            "total_count": int(valid.sum()),
            "mean_cgd": None,
            "mean_rho_ma": None,
            "bias_gcc": None,
            "rmse_gcc": None,
            "mae_gcc": None,
            "implied_phi_bias_pu": None,
        }
    c_clean = cx[clean]
    m_clean = ly[clean]
    err = m_clean - c_clean
    bias = float(np.mean(err))
    mean_ma = float(np.mean(m_clean))
    denom = max(0.5, mean_ma - float(rho_fluid))
    implied_pu = (bias / denom) * 100.0
    return {
        "count": count,
        "total_count": int(valid.sum()),
        "mean_cgd": _round(float(np.mean(c_clean)), 4),
        "mean_rho_ma": _round(mean_ma, 4),
        "bias_gcc": _round(bias, 4),
        "rmse_gcc": _round(float(np.sqrt(np.mean(err * err))), 4),
        "mae_gcc": _round(float(np.mean(np.abs(err))), 4),
        "implied_phi_bias_pu": _round(implied_pu, 2),
    }


def detect_core_runs(
    depths: Sequence[float] | np.ndarray,
    run_labels: Optional[Sequence[Optional[str]]] = None,
    gap_threshold_m: float = 3.0,
) -> List[Dict[str, Any]]:
    """Partition core plug depths into contiguous core runs / barrels."""
    d_arr = np.asarray(depths, dtype=float)
    valid_idx = np.where(np.isfinite(d_arr))[0]
    if len(valid_idx) == 0:
        return []

    has_explicit = False
    clean_labels: Dict[int, Optional[str]] = {}
    if run_labels is not None and len(run_labels) == len(d_arr):
        for i in valid_idx:
            lbl = run_labels[i]
            if lbl is not None and str(lbl).strip() not in ("", "nan", "None"):
                clean_labels[int(i)] = str(lbl).strip()
                has_explicit = True
            else:
                clean_labels[int(i)] = None

    runs: List[Dict[str, Any]] = []
    if has_explicit:
        by_key: Dict[str, List[int]] = {}
        for i in valid_idx:
            k = clean_labels.get(int(i)) or "Unassigned"
            by_key.setdefault(k, []).append(int(i))
        ordered_keys = sorted(
            by_key.keys(), key=lambda k: float(np.min(d_arr[by_key[k]]))
        )
        for r_idx, k in enumerate(ordered_keys, start=1):
            idxs = sorted(by_key[k], key=lambda ix: float(d_arr[ix]))
            label = k if k.lower().startswith("core") else f"Core {k}"
            runs.append(
                {
                    "run_index": r_idx,
                    "label": label,
                    "top_depth": _round(float(d_arr[idxs[0]]), 3),
                    "bottom_depth": _round(float(d_arr[idxs[-1]]), 3),
                    "plug_count": len(idxs),
                    "indices": idxs,
                }
            )
    else:
        sorted_idx = sorted(valid_idx.tolist(), key=lambda ix: float(d_arr[ix]))
        cur: List[int] = [sorted_idx[0]]
        groups: List[List[int]] = []
        for ix in sorted_idx[1:]:
            if float(d_arr[ix]) - float(d_arr[cur[-1]]) > gap_threshold_m:
                groups.append(cur)
                cur = [ix]
            else:
                cur.append(ix)
        groups.append(cur)
        for r_idx, idxs in enumerate(groups, start=1):
            runs.append(
                {
                    "run_index": r_idx,
                    "label": f"Run {r_idx}",
                    "top_depth": _round(float(d_arr[idxs[0]]), 3),
                    "bottom_depth": _round(float(d_arr[idxs[-1]]), 3),
                    "plug_count": len(idxs),
                    "indices": idxs,
                }
            )
    return runs


def compute_shoulder_bed_mask(
    log_depths: np.ndarray,
    log_values: np.ndarray,
    *,
    rhob_values: Optional[np.ndarray] = None,
    poro_grad_threshold: float = 0.08,
    rhob_grad_threshold: float = 0.25,
) -> np.ndarray:
    """Flag log depths sitting on steep bed-boundary gradients (shoulder-bed effects).

    A 1-inch core plug near a sharp bed boundary sees local rock, whereas wireline
    density/neutron tools average over ~0.45–0.6 m vertical resolution.
    """
    n = len(log_depths)
    mask = np.zeros(n, dtype=bool)
    if n < 3:
        return mask

    d = np.asarray(log_depths, dtype=float)
    v = np.asarray(log_values, dtype=float)
    dz = np.gradient(d)
    safe_dz = np.where(np.abs(dz) > 1e-4, dz, np.nan)

    if np.isfinite(v).sum() >= 3:
        dv = np.abs(np.gradient(v) / safe_dz)
        mask |= np.isfinite(dv) & (dv >= float(poro_grad_threshold))

    if rhob_values is not None and len(rhob_values) == n:
        rb = np.asarray(rhob_values, dtype=float)
        if np.isfinite(rb).sum() >= 3:
            drb = np.abs(np.gradient(rb) / safe_dz)
            mask |= np.isfinite(drb) & (drb >= float(rhob_grad_threshold))

    return mask


def smooth_core_to_log_resolution(
    core_depths: np.ndarray,
    core_vals: np.ndarray,
    *,
    window_m: float = 0.45,
    mode: str = "linear",
) -> np.ndarray:
    """Gaussian depth-weighted smoothing of core plugs to approximate log vertical resolution.

    Only blends plugs within ``±window_m`` of each sample (sigma = window_m / 2.5),
    preserving isolated plugs unchanged.
    """
    d = np.asarray(core_depths, dtype=float)
    v = np.asarray(core_vals, dtype=float)
    out = v.copy()
    valid = np.isfinite(d) & np.isfinite(v)
    if mode == "log10":
        valid &= v > 0.0
    if valid.sum() < 2 or window_m <= 0.0:
        return out

    sigma = max(0.05, float(window_m) / 2.5)
    half_w = float(window_m)
    vd = d[valid]
    vv = np.log10(v[valid]) if mode == "log10" else v[valid]
    smoothed = np.empty_like(vv)
    for i in range(len(vd)):
        dist = np.abs(vd - vd[i])
        nbr = dist <= half_w
        if nbr.sum() <= 1:
            smoothed[i] = vv[i]
        else:
            w = np.exp(-0.5 * (dist[nbr] / sigma) ** 2)
            smoothed[i] = float(np.sum(w * vv[nbr]) / np.sum(w))
    out[valid] = (10.0**smoothed) if mode == "log10" else smoothed
    return out


def compute_lag_correlogram(
    core_depths: np.ndarray,
    core_vals: np.ndarray,
    log_depths: np.ndarray,
    log_values: np.ndarray,
    *,
    max_shift_m: float = 5.0,
    step_m: float = 0.1,
    mode: str = "linear",
    log_excluded_mask: Optional[np.ndarray] = None,
    tolerance_m: float = 0.5,
    min_overlap: int = 4,
) -> Dict[str, Any]:
    """Scan 1D core depth shift ``lag_m`` (``z_new = z_old + lag_m``) against a log curve.

    Optimizes ``unbiased_rmse`` so systematic porosity bias (e.g., wrong rho_ma) does not
    masquerade as a depth shift; reports RMSE reduction, Pearson r gain, and peak confidence.
    """
    empty: Dict[str, Any] = {
        "evaluated": False,
        "best_lag_m": 0.0,
        "zero_lag_rmse": None,
        "best_rmse": None,
        "zero_lag_unbiased_rmse": None,
        "best_unbiased_rmse": None,
        "rmse_reduction_pct": 0.0,
        "zero_lag_r": None,
        "best_r": None,
        "r_gain": 0.0,
        "zero_lag_ccc": None,
        "best_ccc": None,
        "overlap_count": 0,
        "confidence": "low",
        "profile": [],
    }
    cd = np.asarray(core_depths, dtype=float)
    cv = np.asarray(core_vals, dtype=float)
    valid_c = np.isfinite(cd) & np.isfinite(cv)
    if mode == "log10":
        valid_c &= cv >= PERM_LOG_FLOOR_MD
    else:
        valid_c &= cv > 0.0
    if int(valid_c.sum()) < min_overlap or len(log_depths) < 2:
        return empty

    cd = cd[valid_c]
    cv = np.log10(cv[valid_c]) if mode == "log10" else cv[valid_c]

    step = max(0.05, float(step_m))
    max_s = max(step, float(max_shift_m))
    n_half = int(round(max_s / step))
    lags = np.round(np.arange(-n_half, n_half + 1) * step, 3)

    # Pre-sort log curve once for fast vectorized interpolation
    order = np.argsort(log_depths)
    ld = np.asarray(log_depths, dtype=float)[order]
    lv_raw = np.asarray(log_values, dtype=float)[order]
    lex = (
        np.asarray(log_excluded_mask, dtype=bool)[order]
        if log_excluded_mask is not None and len(log_excluded_mask) == len(log_depths)
        else np.zeros(len(ld), dtype=bool)
    )
    if mode == "log10":
        valid_l = np.isfinite(lv_raw) & (lv_raw >= PERM_LOG_FLOOR_MD) & (~lex)
        lv = np.where(valid_l, np.log10(np.maximum(lv_raw, PERM_LOG_FLOOR_MD)), np.nan)
    else:
        valid_l = np.isfinite(lv_raw) & (lv_raw >= 0.0) & (~lex)
        lv = np.where(valid_l, lv_raw, np.nan)

    if int(valid_l.sum()) < 2:
        return empty

    ld_v = ld[valid_l]
    lv_v = lv[valid_l]
    min_ld = float(ld_v[0]) - tolerance_m
    max_ld = float(ld_v[-1]) + tolerance_m

    profile: List[Dict[str, Any]] = []
    zero_entry: Optional[Dict[str, Any]] = None
    best_entry: Optional[Dict[str, Any]] = None

    for lag in lags:
        shifted_d = cd + float(lag)
        in_rng = (shifted_d >= min_ld) & (shifted_d <= max_ld)
        if int(in_rng.sum()) < min_overlap:
            continue
        sd = shifted_d[in_rng]
        sc = cv[in_rng]
        # Verify nearest valid log depth within tolerance_m (prevents bridging large badhole/NaN gaps)
        idx_hi = np.clip(np.searchsorted(ld_v, sd, side="left"), 0, len(ld_v) - 1)
        idx_lo = np.maximum(idx_hi - 1, 0)
        near_dist = np.minimum(np.abs(sd - ld_v[idx_lo]), np.abs(ld_v[idx_hi] - sd))
        close = near_dist <= tolerance_m
        if int(close.sum()) < min_overlap:
            continue

        sd_c = sd[close]
        sc_c = sc[close]
        sl_c = np.interp(sd_c, ld_v, lv_v)
        diff = sl_c - sc_c
        mse = float(np.mean(diff * diff))
        bias = float(np.mean(diff))
        rmse = float(np.sqrt(mse))
        u_rmse = float(np.sqrt(max(0.0, mse - bias * bias)))
        ag = compute_agreement_stats(sc_c, sl_c)

        entry = {
            "lag_m": float(lag),
            "rmse": _round(rmse, 4),
            "unbiased_rmse": _round(u_rmse, 4),
            "pearson_r": ag["pearson_r"],
            "ccc": ag["ccc"],
            "count": int(len(sc_c)),
        }
        profile.append(entry)
        if abs(float(lag)) < 1e-6:
            zero_entry = entry
        if best_entry is None or (
            entry["unbiased_rmse"] is not None
            and best_entry["unbiased_rmse"] is not None
            and entry["unbiased_rmse"] < best_entry["unbiased_rmse"]
        ):
            best_entry = entry

    if not profile or best_entry is None or zero_entry is None:
        return empty

    z_u = float(zero_entry["unbiased_rmse"] or 0.0)
    b_u = float(best_entry["unbiased_rmse"] or 0.0)
    red_pct = ((z_u - b_u) / z_u * 100.0) if z_u > 1e-6 else 0.0
    z_r = zero_entry["pearson_r"]
    b_r = best_entry["pearson_r"]
    r_gain = (float(b_r) - float(z_r)) if (b_r is not None and z_r is not None) else 0.0

    # Peak sharpness: compare best unbiased RMSE against median unbiased RMSE outside ±0.5m of peak
    far_vals = [
        float(p["unbiased_rmse"])
        for p in profile
        if p["unbiased_rmse"] is not None
        and abs(float(p["lag_m"]) - float(best_entry["lag_m"])) >= 0.5
    ]
    far_med = float(np.median(far_vals)) if far_vals else z_u
    contrast_pct = ((far_med - b_u) / far_med * 100.0) if far_med > 1e-6 else 0.0

    # Confidence grading for automated depth-shift detection
    n_ov = int(best_entry["count"])
    if (
        n_ov >= 8
        and red_pct >= 25.0
        and contrast_pct >= 18.0
        and (b_r is not None and b_r >= 0.65)
    ):
        confidence = "high"
    elif (
        n_ov >= 5
        and (red_pct >= 18.0 or r_gain >= 0.15)
        and contrast_pct >= 10.0
        and (b_r is not None and b_r >= 0.45)
    ):
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "evaluated": True,
        "best_lag_m": float(best_entry["lag_m"]),
        "zero_lag_rmse": zero_entry["rmse"],
        "best_rmse": best_entry["rmse"],
        "zero_lag_unbiased_rmse": zero_entry["unbiased_rmse"],
        "best_unbiased_rmse": best_entry["unbiased_rmse"],
        "rmse_reduction_pct": _round(red_pct, 1) or 0.0,
        "zero_lag_r": z_r,
        "best_r": b_r,
        "r_gain": _round(r_gain, 3) or 0.0,
        "zero_lag_ccc": zero_entry["ccc"],
        "best_ccc": best_entry["ccc"],
        "overlap_count": n_ov,
        "contrast_pct": _round(contrast_pct, 1) or 0.0,
        "confidence": confidence,
        "profile": profile,
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 5:
        return None
    ax = a[mask]
    bx = b[mask]
    if float(np.std(ax)) < 1e-6 or float(np.std(bx)) < 1e-6:
        return None
    r = float(np.corrcoef(ax, bx)[0, 1])
    return _round(r, 3) if np.isfinite(r) else None


def diagnose_porosity_cell(
    stats: Dict[str, Any],
    *,
    raw_stats: Optional[Dict[str, Any]] = None,
    alt_basis_stats: Optional[Dict[str, Any]] = None,
    lag_info: Optional[Dict[str, Any]] = None,
    run_lags: Optional[List[Dict[str, Any]]] = None,
    cgd_stats: Optional[Dict[str, Any]] = None,
    errors: Optional[np.ndarray] = None,
    vclay_at_plugs: Optional[np.ndarray] = None,
    sw_at_plugs: Optional[np.ndarray] = None,
    shoulder_pct: float = 0.0,
    no_shoulder_rmse: Optional[float] = None,
    core_overburden_applied: Optional[bool] = None,
    drying_method: Optional[str] = None,
    bias_warn: float = 0.02,
    rmse_warn: float = 0.025,
    rmse_bad: float = 0.04,
    ccc_warn: float = 0.65,
    min_samples: int = 5,
) -> Dict[str, Any]:
    """Classify Well × Zone porosity parity status, primary root cause, and petrophysical hints."""
    n = int(stats.get("count") or 0)
    total_n = int(stats.get("total_count") or n)
    excl_n = int(stats.get("excluded_count") or 0)
    excl_pct = (excl_n / total_n * 100.0) if total_n > 0 else 0.0

    if n == 0:
        if total_n > 0 and excl_n == total_n:
            return {
                "status": "MISALIGNED",
                "primary_diagnosis": "BADHOLE_CONTAMINATED",
                "diagnosis_label": "Badhole / Coal Excluded",
                "recommended_action": "badhole_recon",
                "sub_hints": [
                    f"All {total_n} core plugs fall in BADHOLE/COAL intervals — inspect borehole reconstruction."
                ],
            }
        return {
            "status": "NO_DATA",
            "primary_diagnosis": "NO_DATA",
            "diagnosis_label": "No Paired Plugs",
            "recommended_action": "none",
            "sub_hints": [],
        }

    rmse = float(stats["rmse"]) if stats.get("rmse") is not None else 0.0
    u_rmse = (
        float(stats["unbiased_rmse"])
        if stats.get("unbiased_rmse") is not None
        else rmse
    )
    bias = float(stats["bias"]) if stats.get("bias") is not None else 0.0
    bias_pct = int(stats.get("bias_mse_pct") or 0)
    ccc = stats.get("ccc")
    rma_slope = float(stats.get("rma_slope") or 1.0)
    narrow = bool(stats.get("narrow_range"))
    curve = str(stats.get("curve") or "PHIT")

    sub_hints: List[str] = []

    # 1. Grain density diagnostic
    if (
        cgd_stats
        and int(cgd_stats.get("count") or 0) >= 3
        and cgd_stats.get("bias_gcc") is not None
    ):
        g_bias = float(cgd_stats["bias_gcc"])
        if abs(g_bias) >= 0.03:
            imp_pu = cgd_stats.get("implied_phi_bias_pu")
            sub_hints.append(
                f"Grain density mismatch: model ρ_ma={cgd_stats['mean_rho_ma']:.3f} vs core CGD={cgd_stats['mean_cgd']:.3f} g/cc "
                f"(Δ={g_bias:+.3f} g/cc → ~{imp_pu:+.1f} p.u. porosity shift)."
            )

    # 2. VCLAY / Core drying basis correlation
    if errors is not None and vclay_at_plugs is not None:
        r_vclay = _safe_corr(errors, vclay_at_plugs)
        if r_vclay is not None and abs(r_vclay) >= 0.40:
            dir_txt = "increases" if r_vclay > 0 else "decreases"
            basis_hint = (
                "Check humidity-dried core vs PHIT (effective vs total basis) or ρ_clay."
                if curve == "PHIT" and r_vclay > 0
                else "Check clay density / shale-porosity parameters (VCLAY correlation)."
            )
            sub_hints.append(
                f"Residual {dir_txt} with VCLAY (r={r_vclay:+.2f}). {basis_hint}"
            )

    # 2b. Opposite basis comparison (PHIT vs PHIE)
    if (
        alt_basis_stats
        and int(alt_basis_stats.get("count") or 0) >= 3
        and alt_basis_stats.get("rmse") is not None
    ):
        alt_rmse = float(alt_basis_stats["rmse"])
        alt_curve = str(alt_basis_stats.get("curve") or "")
        if rmse - alt_rmse >= 0.012:
            sub_hints.append(
                f"{alt_curve} fits core markedly better than {curve} (RMSE {alt_rmse:.3f} vs {rmse:.3f} v/v) — "
                f"verify core drying basis{f' (lab: {drying_method})' if drying_method else ''}."
            )

    # 3. Hydrocarbon saturation correlation
    if errors is not None and sw_at_plugs is not None:
        shc = 1.0 - np.asarray(sw_at_plugs, dtype=float)
        r_hc = _safe_corr(errors, shc)
        if r_hc is not None and abs(r_hc) >= 0.40 and abs(bias) >= 0.012:
            sub_hints.append(
                f"Residual correlates with hydrocarbon saturation (r={r_hc:+.2f}) — check ρ_fluid / HC correction."
            )

    # 4. Ambient vs overburden correction hint
    if core_overburden_applied is False and bias <= -0.012:
        sub_hints.append(
            f"Log underestimates ambient CPORE (bias {bias:+.3f} v/v) and no overburden compaction correction is flagged."
        )

    # 5. Shoulder-bed resolution hint
    if (
        shoulder_pct >= 25.0
        and no_shoulder_rmse is not None
        and rmse - no_shoulder_rmse >= 0.006
    ):
        sub_hints.append(
            f"{shoulder_pct:.0f}% of plugs sit on steep bed boundaries; excluding shoulder beds lowers RMSE {rmse:.3f} → {no_shoulder_rmse:.3f} v/v."
        )

    # 6. Multi-barrel differential shift hint
    multi_run_flag = False
    if run_lags and len(run_lags) >= 2:
        sig_runs = [
            rl
            for rl in run_lags
            if rl.get("evaluated")
            and abs(float(rl.get("best_lag_m") or 0.0)) >= 0.25
            and (
                float(rl.get("rmse_reduction_pct") or 0.0) >= 18.0
                or float(rl.get("r_gain") or 0.0) >= 0.15
            )
        ]
        if sig_runs:
            lag_vals = [float(r["best_lag_m"]) for r in sig_runs]
            if len(sig_runs) >= 2 and (max(lag_vals) - min(lag_vals) >= 0.5):
                multi_run_flag = True
                run_desc = ", ".join(
                    f"{r['label']}: {float(r['best_lag_m']):+.2f}m"
                    for r in sig_runs[:4]
                )
                sub_hints.append(
                    f"Differential core-barrel shifts detected ({run_desc}) — use tie-points per barrel."
                )

    # Low sample count guard
    if n < min_samples:
        return {
            "status": "LOW_N",
            "primary_diagnosis": "LOW_N",
            "diagnosis_label": f"Low Sample Count (n={n})",
            "recommended_action": "none",
            "sub_hints": sub_hints,
        }

    # Check depth mismatch criteria
    lag_hit = False
    best_lag = 0.0
    if lag_info and lag_info.get("evaluated"):
        best_lag = float(lag_info.get("best_lag_m") or 0.0)
        red_pct = float(lag_info.get("rmse_reduction_pct") or 0.0)
        r_gain = float(lag_info.get("r_gain") or 0.0)
        conf = str(lag_info.get("confidence") or "low")
        if (
            abs(best_lag) >= 0.25
            and conf in ("high", "medium")
            and (red_pct >= 20.0 or r_gain >= 0.15)
        ):
            lag_hit = True

    # Badhole contamination check (raw failed, clean aligned OR >35% excluded)
    raw_rmse = (
        float(raw_stats["rmse"])
        if (raw_stats and raw_stats.get("rmse") is not None)
        else rmse
    )
    badhole_dominated = excl_pct >= 35.0 and (raw_rmse - rmse >= 0.015)

    # Overall status grading (narrow-range aware: ignore low CCC/R² when std_core < 0.02)
    is_aligned = (
        rmse <= rmse_warn
        and abs(bias) <= bias_warn
        and (narrow or ccc is None or float(ccc) >= ccc_warn)
        and not lag_hit
    )
    is_bad = (
        rmse > rmse_bad
        or abs(bias) > bias_warn * 1.5
        or (not narrow and ccc is not None and float(ccc) < 0.45)
        or (
            lag_hit
            and str((lag_info or {}).get("confidence")) == "high"
            and rmse > rmse_warn
        )
    )

    if is_aligned and not badhole_dominated:
        status = "ALIGNED"
        primary = "ALIGNED"
        label = "Aligned"
        action = "none"
    else:
        status = "MISALIGNED" if is_bad else "REVIEW"
        if badhole_dominated and is_aligned:
            status = "REVIEW"
            primary = "BADHOLE_CONTAMINATED"
            label = f"Badhole Dominated ({excl_pct:.0f}% excl)"
            action = "badhole_recon"
        elif lag_hit or multi_run_flag:
            primary = "DEPTH_MISMATCH"
            if multi_run_flag and not lag_hit:
                label = "Multi-Barrel Depth Shift"
            else:
                label = f"Depth Mismatch ({best_lag:+.2f} m)"
            action = "core_shift"
        elif abs(bias) > bias_warn and bias_pct >= 35:
            primary = "OVERESTIMATE" if bias > 0 else "UNDERESTIMATE"
            pu = bias * 100.0
            label = (
                f"{'Overestimate' if bias > 0 else 'Underestimate'} ({pu:+.1f} p.u.)"
            )
            action = (
                "core_overburden"
                if (
                    core_overburden_applied is False
                    and bias <= -bias_warn
                    and not sub_hints
                )
                else "litho_poro"
            )
        elif (
            not narrow
            and (rma_slope < 0.75 or rma_slope > 1.25)
            and abs(bias) <= bias_warn
        ):
            primary = "SLOPE_ENDPOINT"
            label = f"Slope / Endpoint ({rma_slope:.2f}×)"
            action = "litho_poro"
        elif excl_pct >= 35.0:
            primary = "BADHOLE_CONTAMINATED"
            label = f"Badhole / Washout ({excl_pct:.0f}% excl)"
            action = "badhole_recon"
        elif u_rmse > rmse_warn:
            primary = "RESOLUTION_HETEROGENEITY"
            label = "Thin-Bed / Heterogeneity"
            action = "review_heterogeneity"
        else:
            primary = "OVERESTIMATE" if bias > 0 else "UNDERESTIMATE"
            label = f"Minor Drift ({bias * 100.0:+.1f} p.u.)"
            action = "litho_poro"

    return {
        "status": status,
        "primary_diagnosis": primary,
        "diagnosis_label": label,
        "recommended_action": action,
        "sub_hints": sub_hints,
    }


def diagnose_perm_cell(
    stats: Dict[str, Any],
    *,
    lag_info: Optional[Dict[str, Any]] = None,
    min_samples: int = 5,
) -> Dict[str, Any]:
    """Classify Well × Zone permeability parity (CPERM vs PERM/PERM_TRANS)."""
    n = int(stats.get("count") or 0)
    if n == 0:
        return {
            "status": "NO_DATA",
            "primary_diagnosis": "NO_DATA",
            "diagnosis_label": "No Paired Plugs",
            "recommended_action": "none",
            "sub_hints": [],
        }
    if n < min_samples:
        return {
            "status": "LOW_N",
            "primary_diagnosis": "LOW_N",
            "diagnosis_label": f"Low Sample Count (n={n})",
            "recommended_action": "none",
            "sub_hints": [],
        }

    log_rmse = float(stats.get("log10_rmse") or 0.0)
    log_bias = float(stats.get("log10_bias") or 0.0)
    factor_err = float(stats.get("factor_error") or 1.0)
    bias_factor = float(stats.get("bias_factor") or 1.0)
    bias_pct = int(stats.get("bias_mse_pct") or 0)
    ccc = stats.get("ccc")
    narrow = bool(stats.get("narrow_range"))

    lag_hit = bool(
        lag_info
        and lag_info.get("evaluated")
        and abs(float(lag_info.get("best_lag_m") or 0.0)) >= 0.25
        and str(lag_info.get("confidence") or "low") in ("high", "medium")
        and float(lag_info.get("rmse_reduction_pct") or 0.0) >= 20.0
    )

    if log_rmse <= 0.55 and abs(log_bias) <= 0.30 and factor_err <= 3.5 and not lag_hit:
        return {
            "status": "ALIGNED",
            "primary_diagnosis": "ALIGNED",
            "diagnosis_label": "Aligned",
            "recommended_action": "none",
            "sub_hints": [],
        }

    is_bad = (
        log_rmse > 0.85
        or factor_err > 6.0
        or (not narrow and ccc is not None and float(ccc) < 0.40)
    )
    status = "MISALIGNED" if is_bad else "REVIEW"
    if lag_hit:
        lag_m = float((lag_info or {}).get("best_lag_m") or 0.0)
        return {
            "status": status,
            "primary_diagnosis": "DEPTH_MISMATCH",
            "diagnosis_label": f"Depth Mismatch ({lag_m:+.2f} m)",
            "recommended_action": "core_shift",
            "sub_hints": [
                f"Shifting core by {lag_m:+.2f} m cuts log₁₀ RMSE by {lag_info.get('rmse_reduction_pct')}%."
            ],
        }
    if abs(log_bias) > 0.30 and bias_pct >= 35:
        primary = "OVERESTIMATE" if log_bias > 0 else "UNDERESTIMATE"
        return {
            "status": status,
            "primary_diagnosis": primary,
            "diagnosis_label": f"{'Overestimate' if log_bias > 0 else 'Underestimate'} ({bias_factor:.1f}×)",
            "recommended_action": "perm_transform",
            "sub_hints": [
                f"Systematic log₁₀ bias = {log_bias:+.2f} dec ({bias_factor:.2f}×). Check rock-type transform or Klinkenberg correction."
            ],
        }
    return {
        "status": status,
        "primary_diagnosis": "RESOLUTION_HETEROGENEITY",
        "diagnosis_label": f"High Scatter ({factor_err:.1f}× err)",
        "recommended_action": "perm_transform",
        "sub_hints": [
            "Inspect rock-type partitioning (FZI / Winland R35) and fractured/vuggy intervals."
        ],
    }


def evaluate_well_zone_core_parity(
    well_dfs: Sequence[pd.DataFrame],
    *,
    poro_curve: str = "PHIT",
    perm_curve: str = "AUTO",
    exclude_badhole: bool = True,
    exclude_coal: bool = True,
    exclude_shoulder_beds: bool = False,
    smooth_core_window_m: float = 0.0,
    run_lag_scan: bool = True,
    max_shift_m: float = 5.0,
    lag_step_m: float = 0.1,
    bias_warn: float = 0.02,
    rmse_warn: float = 0.025,
    rmse_bad: float = 0.04,
    ccc_warn: float = 0.65,
    min_samples: int = 5,
    well_provenance: Optional[Dict[str, Dict[str, Any]]] = None,
    max_points_total: int = 8000,
) -> Dict[str, Any]:
    """Compute field-wide, per-well, and Well × Zone Core-to-Log Parity QC + root causes."""
    target_poro = (
        "PHIE" if str(poro_curve or "PHIT").strip().upper() == "PHIE" else "PHIT"
    )
    alt_poro = "PHIT" if target_poro == "PHIE" else "PHIE"
    prov_map = well_provenance or {}

    cells: List[Dict[str, Any]] = []
    well_summaries: List[Dict[str, Any]] = []
    zone_names_seen: List[str] = []
    well_names_seen: List[str] = []
    scatter_points: List[Dict[str, Any]] = []
    perm_scatter_points: List[Dict[str, Any]] = []

    all_poro_core: List[float] = []
    all_poro_log: List[float] = []
    all_poro_excl: List[bool] = []
    all_perm_core: List[float] = []
    all_perm_log: List[float] = []
    all_perm_excl: List[bool] = []
    all_cgd_core: List[float] = []
    all_cgd_log: List[float] = []

    for wdf in well_dfs:
        if wdf is None or wdf.empty or "DEPTH" not in wdf.columns:
            continue
        wn = str(wdf["WELL_NAME"].iloc[0]) if "WELL_NAME" in wdf.columns else "Well"
        wprov = prov_map.get(wn, {})

        df = wdf.copy()
        depths = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
        valid_d = np.isfinite(depths)
        if not valid_d.any():
            continue
        df = df.loc[valid_d].reset_index(drop=True)
        depths = depths[valid_d]
        sort_idx = np.argsort(depths)
        df = df.iloc[sort_idx].reset_index(drop=True)
        depths = depths[sort_idx]

        # Resolve CPORE, CPERM, CGD
        has_cpore = "CPORE" in df.columns
        has_cperm = "CPERM" in df.columns
        has_cgd = "CGD" in df.columns or "GRAIN_DENSITY" in df.columns
        if not has_cpore and not has_cperm and not has_cgd:
            continue

        cpore_arr = (
            normalize_porosity_fraction(
                pd.to_numeric(df["CPORE"], errors="coerce").to_numpy(dtype=float)
            )
            if has_cpore
            else np.full(len(df), np.nan)
        )
        cperm_arr = (
            pd.to_numeric(df["CPERM"], errors="coerce").to_numpy(dtype=float)
            if has_cperm
            else np.full(len(df), np.nan)
        )
        cgd_col = (
            "CGD"
            if "CGD" in df.columns
            else ("GRAIN_DENSITY" if "GRAIN_DENSITY" in df.columns else None)
        )
        cgd_arr = (
            pd.to_numeric(df[cgd_col], errors="coerce").to_numpy(dtype=float)
            if cgd_col is not None
            else np.full(len(df), np.nan)
        )

        n_cpore_well = int(np.isfinite(cpore_arr).sum())
        n_cperm_well = int(np.isfinite(cperm_arr).sum())
        if (
            n_cpore_well == 0
            and n_cperm_well == 0
            and int(np.isfinite(cgd_arr).sum()) == 0
        ):
            continue

        if wn not in well_names_seen:
            well_names_seen.append(wn)

        # Log porosity & alt porosity
        log_poro = (
            normalize_porosity_fraction(
                pd.to_numeric(df[target_poro], errors="coerce").to_numpy(dtype=float)
            )
            if target_poro in df.columns
            else np.full(len(df), np.nan)
        )
        alt_log_poro = (
            normalize_porosity_fraction(
                pd.to_numeric(df[alt_poro], errors="coerce").to_numpy(dtype=float)
            )
            if alt_poro in df.columns
            else np.full(len(df), np.nan)
        )

        # Resolve permeability curve
        perm_req = str(perm_curve or "AUTO").strip().upper()
        if perm_req == "AUTO":
            resolved_perm_col = next(
                (
                    c
                    for c in ("PERM_TRANS", "PERM_CLOUD_P50", "PERM")
                    if c in df.columns
                    and pd.to_numeric(df[c], errors="coerce").notna().any()
                ),
                "PERM",
            )
        else:
            resolved_perm_col = perm_req
        log_perm = (
            pd.to_numeric(df[resolved_perm_col], errors="coerce").to_numpy(dtype=float)
            if resolved_perm_col in df.columns
            else np.full(len(df), np.nan)
        )

        # Resolve RHO_MA / VCLAY / SW / RHOB
        rho_ma_col = next(
            (c for c in ("RHO_MA", "RHOMA", "RHO_MATRIX") if c in df.columns), None
        )
        rho_ma_arr = (
            pd.to_numeric(df[rho_ma_col], errors="coerce").to_numpy(dtype=float)
            if rho_ma_col is not None
            else np.full(len(df), float(wprov.get("default_rho_ma") or 2.65))
        )
        vclay_col = next(
            (c for c in ("VCLAY", "VSHALE", "VSH") if c in df.columns), None
        )
        vclay_arr = (
            pd.to_numeric(df[vclay_col], errors="coerce").to_numpy(dtype=float)
            if vclay_col is not None
            else np.full(len(df), np.nan)
        )
        sw_col = next(
            (
                c
                for c in (("SWE", "SWT") if target_poro == "PHIE" else ("SWT", "SWE"))
                if c in df.columns
            ),
            None,
        )
        sw_arr = (
            pd.to_numeric(df[sw_col], errors="coerce").to_numpy(dtype=float)
            if sw_col is not None
            else np.full(len(df), np.nan)
        )
        rhob_arr = (
            pd.to_numeric(df["RHOB"], errors="coerce").to_numpy(dtype=float)
            if "RHOB" in df.columns
            else None
        )

        # Badhole & coal masks
        bh_mask = np.zeros(len(df), dtype=bool)
        for bcol in ("BADHOLE", "BADHOLE_BASE", "BAD_HOLE", "BAD_HOLE_FLAG"):
            if bcol in df.columns:
                bs = (
                    pd.to_numeric(df[bcol], errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                bh_mask |= bs >= 0.5
        coal_mask = np.zeros(len(df), dtype=bool)
        for ccol in ("COAL_FLAG", "COAL"):
            if ccol in df.columns:
                cs = (
                    pd.to_numeric(df[ccol], errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=float)
                )
                coal_mask |= cs >= 0.5

        shoulder_mask = compute_shoulder_bed_mask(
            depths, log_poro, rhob_values=rhob_arr
        )

        active_excl_mask = np.zeros(len(df), dtype=bool)
        if exclude_badhole:
            active_excl_mask |= bh_mask
        if exclude_coal:
            active_excl_mask |= coal_mask
        if exclude_shoulder_beds:
            active_excl_mask |= shoulder_mask

        # Provenance checks from curves + config
        shift_applied = bool(
            wprov.get("core_shift_applied")
            or (
                "CPORE_UNSHIFTED" in df.columns
                and pd.to_numeric(df["CPORE_UNSHIFTED"], errors="coerce").notna().any()
            )
        )
        applied_shift_m = float(wprov.get("core_shift_mean_m") or 0.0)
        if abs(applied_shift_m) < 1e-6 and "SHIFT_M" in df.columns:
            sh_s = pd.to_numeric(df["SHIFT_M"], errors="coerce").dropna()
            if not sh_s.empty:
                applied_shift_m = float(sh_s.mean())
                if abs(applied_shift_m) > 1e-4:
                    shift_applied = True
        overburden_applied = bool(
            wprov.get("core_corrected")
            or (
                "CPORE_AMB" in df.columns
                and pd.to_numeric(df["CPORE_AMB"], errors="coerce").notna().any()
            )
        )
        drying_method = wprov.get("drying_method")

        # Optional resolution smoothing on core porosity
        cpore_eval_arr = (
            smooth_core_to_log_resolution(
                depths, cpore_arr, window_m=smooth_core_window_m, mode="linear"
            )
            if smooth_core_window_m > 0.0
            else cpore_arr
        )

        # Zones array
        zones_arr = (
            df["ZONES"].fillna("ALL").astype(str).to_numpy()
            if "ZONES" in df.columns
            else np.full(len(df), "ALL", dtype=object)
        )

        # Well-level lag & stats
        w_cp_idx = np.where(np.isfinite(cpore_eval_arr) & (cpore_eval_arr > 0.0))[0]
        w_poro_stats = compute_porosity_parity_stats(
            cpore_eval_arr[w_cp_idx],
            log_poro[w_cp_idx],
            excluded_mask=active_excl_mask[w_cp_idx],
            curve=target_poro,
        )
        w_alt_stats = compute_porosity_parity_stats(
            cpore_eval_arr[w_cp_idx],
            alt_log_poro[w_cp_idx],
            excluded_mask=active_excl_mask[w_cp_idx],
            curve=alt_poro,
        )
        w_raw_stats = compute_porosity_parity_stats(
            cpore_eval_arr[w_cp_idx],
            log_poro[w_cp_idx],
            excluded_mask=np.zeros(len(w_cp_idx), dtype=bool),
            curve=target_poro,
        )
        w_ck_idx = np.where(np.isfinite(cperm_arr) & (cperm_arr > 0.0))[0]
        w_perm_stats = compute_perm_parity_stats(
            cperm_arr[w_ck_idx],
            log_perm[w_ck_idx],
            excluded_mask=active_excl_mask[w_ck_idx],
            curve=resolved_perm_col,
        )
        w_cgd_idx = np.where(np.isfinite(cgd_arr))[0]
        w_cgd_stats = compute_grain_density_parity_stats(
            cgd_arr[w_cgd_idx],
            rho_ma_arr[w_cgd_idx],
            excluded_mask=active_excl_mask[w_cgd_idx],
        )

        w_lag = (
            compute_lag_correlogram(
                depths[w_cp_idx],
                cpore_eval_arr[w_cp_idx],
                depths,
                log_poro,
                max_shift_m=max_shift_m,
                step_m=lag_step_m,
                mode="linear",
                log_excluded_mask=active_excl_mask,
            )
            if (run_lag_scan and len(w_cp_idx) >= 4)
            else None
        )

        # Core run lag scan at well level
        w_runs = detect_core_runs(depths[w_cp_idx]) if len(w_cp_idx) > 0 else []
        w_run_lags: List[Dict[str, Any]] = []
        if run_lag_scan and len(w_runs) >= 1:
            for r in w_runs:
                r_local = w_cp_idx[r["indices"]]
                rl = compute_lag_correlogram(
                    depths[r_local],
                    cpore_eval_arr[r_local],
                    depths,
                    log_poro,
                    max_shift_m=max_shift_m,
                    step_m=lag_step_m,
                    mode="linear",
                    log_excluded_mask=active_excl_mask,
                )
                w_run_lags.append(
                    {
                        "run_index": r["run_index"],
                        "label": r["label"],
                        "top_depth": r["top_depth"],
                        "bottom_depth": r["bottom_depth"],
                        "plug_count": r["plug_count"],
                        "evaluated": rl["evaluated"],
                        "best_lag_m": rl["best_lag_m"],
                        "rmse_reduction_pct": rl["rmse_reduction_pct"],
                        "r_gain": rl["r_gain"],
                        "confidence": rl["confidence"],
                    }
                )

        w_clean_err = (
            (log_poro[w_cp_idx] - cpore_eval_arr[w_cp_idx])[~active_excl_mask[w_cp_idx]]
            if len(w_cp_idx)
            else np.array([])
        )
        w_clean_vclay = (
            vclay_arr[w_cp_idx][~active_excl_mask[w_cp_idx]]
            if len(w_cp_idx)
            else np.array([])
        )
        w_clean_sw = (
            sw_arr[w_cp_idx][~active_excl_mask[w_cp_idx]]
            if len(w_cp_idx)
            else np.array([])
        )
        w_sh_pct = (
            float(shoulder_mask[w_cp_idx].mean() * 100.0) if len(w_cp_idx) else 0.0
        )
        w_no_sh_stats = compute_porosity_parity_stats(
            cpore_eval_arr[w_cp_idx],
            log_poro[w_cp_idx],
            excluded_mask=(active_excl_mask | shoulder_mask)[w_cp_idx],
            curve=target_poro,
        )
        w_diag = diagnose_porosity_cell(
            w_poro_stats,
            raw_stats=w_raw_stats,
            alt_basis_stats=w_alt_stats,
            lag_info=w_lag,
            run_lags=w_run_lags,
            cgd_stats=w_cgd_stats,
            errors=w_clean_err,
            vclay_at_plugs=w_clean_vclay,
            sw_at_plugs=w_clean_sw,
            shoulder_pct=w_sh_pct,
            no_shoulder_rmse=w_no_sh_stats["rmse"],
            core_overburden_applied=overburden_applied,
            drying_method=drying_method,
            bias_warn=bias_warn,
            rmse_warn=rmse_warn,
            rmse_bad=rmse_bad,
            ccc_warn=ccc_warn,
            min_samples=min_samples,
        )
        w_perm_diag = diagnose_perm_cell(w_perm_stats, min_samples=min_samples)

        well_summaries.append(
            {
                "well_name": wn,
                "poro": w_poro_stats,
                "alt_poro": w_alt_stats,
                "perm": w_perm_stats,
                "cgd": w_cgd_stats,
                "diagnosis": w_diag,
                "perm_diagnosis": w_perm_diag,
                "lag": w_lag,
                "core_runs": w_run_lags,
                "provenance": {
                    "shift_applied": shift_applied,
                    "applied_shift_m": _round(applied_shift_m, 3) or 0.0,
                    "overburden_applied": overburden_applied,
                    "drying_method": drying_method,
                    "badhole_plug_pct": _round(
                        float(bh_mask[w_cp_idx].mean() * 100.0)
                        if len(w_cp_idx)
                        else 0.0,
                        1,
                    )
                    or 0.0,
                    "shoulder_plug_pct": _round(w_sh_pct, 1) or 0.0,
                    "n_runs": len(w_runs),
                },
            }
        )

        # Accumulate field-wide arrays
        if len(w_cp_idx) > 0:
            all_poro_core.extend(cpore_eval_arr[w_cp_idx].tolist())
            all_poro_log.extend(log_poro[w_cp_idx].tolist())
            all_poro_excl.extend(active_excl_mask[w_cp_idx].tolist())
        if len(w_ck_idx) > 0:
            all_perm_core.extend(cperm_arr[w_ck_idx].tolist())
            all_perm_log.extend(log_perm[w_ck_idx].tolist())
            all_perm_excl.extend(active_excl_mask[w_ck_idx].tolist())
        if len(w_cgd_idx) > 0:
            all_cgd_core.extend(cgd_arr[w_cgd_idx].tolist())
            all_cgd_log.extend(rho_ma_arr[w_cgd_idx].tolist())

        # Per-zone breakdown inside this well
        unique_zones = list(dict.fromkeys(zones_arr.tolist()))
        for zn in unique_zones:
            z_mask = zones_arr == zn
            z_cp_idx = np.where(
                z_mask & np.isfinite(cpore_eval_arr) & (cpore_eval_arr > 0.0)
            )[0]
            z_ck_idx = np.where(z_mask & np.isfinite(cperm_arr) & (cperm_arr > 0.0))[0]
            z_cgd_idx = np.where(z_mask & np.isfinite(cgd_arr))[0]
            if len(z_cp_idx) == 0 and len(z_ck_idx) == 0 and len(z_cgd_idx) == 0:
                continue
            if zn not in zone_names_seen:
                zone_names_seen.append(zn)

            z_poro_stats = compute_porosity_parity_stats(
                cpore_eval_arr[z_cp_idx],
                log_poro[z_cp_idx],
                excluded_mask=active_excl_mask[z_cp_idx],
                curve=target_poro,
            )
            z_alt_stats = compute_porosity_parity_stats(
                cpore_eval_arr[z_cp_idx],
                alt_log_poro[z_cp_idx],
                excluded_mask=active_excl_mask[z_cp_idx],
                curve=alt_poro,
            )
            z_raw_stats = compute_porosity_parity_stats(
                cpore_eval_arr[z_cp_idx],
                log_poro[z_cp_idx],
                excluded_mask=np.zeros(len(z_cp_idx), dtype=bool),
                curve=target_poro,
            )
            z_perm_stats = compute_perm_parity_stats(
                cperm_arr[z_ck_idx],
                log_perm[z_ck_idx],
                excluded_mask=active_excl_mask[z_ck_idx],
                curve=resolved_perm_col,
            )
            z_cgd_stats = compute_grain_density_parity_stats(
                cgd_arr[z_cgd_idx],
                rho_ma_arr[z_cgd_idx],
                excluded_mask=active_excl_mask[z_cgd_idx],
            )

            z_lag = (
                compute_lag_correlogram(
                    depths[z_cp_idx],
                    cpore_eval_arr[z_cp_idx],
                    depths,
                    log_poro,
                    max_shift_m=max_shift_m,
                    step_m=lag_step_m,
                    mode="linear",
                    log_excluded_mask=active_excl_mask,
                )
                if (run_lag_scan and len(z_cp_idx) >= 4)
                else None
            )

            # Check per-run lags inside this zone when zone spans >1 barrel
            z_runs = detect_core_runs(depths[z_cp_idx]) if len(z_cp_idx) > 0 else []
            z_run_lags: List[Dict[str, Any]] = []
            if run_lag_scan and len(z_runs) >= 2:
                for r in z_runs:
                    r_local = z_cp_idx[r["indices"]]
                    rl = compute_lag_correlogram(
                        depths[r_local],
                        cpore_eval_arr[r_local],
                        depths,
                        log_poro,
                        max_shift_m=max_shift_m,
                        step_m=lag_step_m,
                        mode="linear",
                        log_excluded_mask=active_excl_mask,
                    )
                    z_run_lags.append(
                        {
                            "run_index": r["run_index"],
                            "label": r["label"],
                            "top_depth": r["top_depth"],
                            "bottom_depth": r["bottom_depth"],
                            "plug_count": r["plug_count"],
                            "evaluated": rl["evaluated"],
                            "best_lag_m": rl["best_lag_m"],
                            "rmse_reduction_pct": rl["rmse_reduction_pct"],
                            "r_gain": rl["r_gain"],
                            "confidence": rl["confidence"],
                        }
                    )

            z_clean_mask = ~active_excl_mask[z_cp_idx]
            z_clean_err = (
                (log_poro[z_cp_idx] - cpore_eval_arr[z_cp_idx])[z_clean_mask]
                if len(z_cp_idx)
                else np.array([])
            )
            z_clean_vclay = (
                vclay_arr[z_cp_idx][z_clean_mask] if len(z_cp_idx) else np.array([])
            )
            z_clean_sw = (
                sw_arr[z_cp_idx][z_clean_mask] if len(z_cp_idx) else np.array([])
            )
            z_sh_pct = (
                float(shoulder_mask[z_cp_idx].mean() * 100.0) if len(z_cp_idx) else 0.0
            )
            z_no_sh_stats = compute_porosity_parity_stats(
                cpore_eval_arr[z_cp_idx],
                log_poro[z_cp_idx],
                excluded_mask=(active_excl_mask | shoulder_mask)[z_cp_idx],
                curve=target_poro,
            )

            z_diag = diagnose_porosity_cell(
                z_poro_stats,
                raw_stats=z_raw_stats,
                alt_basis_stats=z_alt_stats,
                lag_info=z_lag,
                run_lags=z_run_lags,
                cgd_stats=z_cgd_stats,
                errors=z_clean_err,
                vclay_at_plugs=z_clean_vclay,
                sw_at_plugs=z_clean_sw,
                shoulder_pct=z_sh_pct,
                no_shoulder_rmse=z_no_sh_stats["rmse"],
                core_overburden_applied=overburden_applied,
                drying_method=drying_method,
                bias_warn=bias_warn,
                rmse_warn=rmse_warn,
                rmse_bad=rmse_bad,
                ccc_warn=ccc_warn,
                min_samples=min_samples,
            )
            z_perm_lag = (
                compute_lag_correlogram(
                    depths[z_ck_idx],
                    cperm_arr[z_ck_idx],
                    depths,
                    log_perm,
                    max_shift_m=max_shift_m,
                    step_m=lag_step_m,
                    mode="log10",
                    log_excluded_mask=active_excl_mask,
                )
                if (run_lag_scan and len(z_ck_idx) >= 5 and z_perm_stats["count"] >= 5)
                else None
            )
            z_perm_diag = diagnose_perm_cell(
                z_perm_stats, lag_info=z_perm_lag, min_samples=min_samples
            )

            top_d = (
                float(np.min(depths[z_cp_idx]))
                if len(z_cp_idx)
                else float(np.min(depths[z_mask]))
            )
            bot_d = (
                float(np.max(depths[z_cp_idx]))
                if len(z_cp_idx)
                else float(np.max(depths[z_mask]))
            )

            cells.append(
                {
                    "well_name": wn,
                    "zone": zn,
                    "top_depth": _round(top_d, 2),
                    "bottom_depth": _round(bot_d, 2),
                    "poro": z_poro_stats,
                    "alt_poro": z_alt_stats,
                    "perm": z_perm_stats,
                    "cgd": z_cgd_stats,
                    "diagnosis": z_diag,
                    "perm_diagnosis": z_perm_diag,
                    "lag": z_lag,
                    "core_runs": z_run_lags,
                    "provenance": {
                        "shift_applied": shift_applied,
                        "applied_shift_m": _round(applied_shift_m, 3) or 0.0,
                        "overburden_applied": overburden_applied,
                        "drying_method": drying_method,
                        "shoulder_plug_pct": _round(z_sh_pct, 1) or 0.0,
                    },
                }
            )

            # Collect scatter points for parity crossplot
            for ix in z_cp_idx:
                if len(scatter_points) >= max_points_total:
                    break
                lv_i = float(log_poro[ix])
                cv_i = float(cpore_eval_arr[ix])
                if not (
                    np.isfinite(lv_i)
                    and np.isfinite(cv_i)
                    and cv_i > 0.0
                    and lv_i >= 0.0
                ):
                    continue
                scatter_points.append(
                    {
                        "well_name": wn,
                        "zone": zn,
                        "depth": _round(float(depths[ix]), 2),
                        "core": _round(cv_i, 4),
                        "log": _round(lv_i, 4),
                        "err": _round(lv_i - cv_i, 4),
                        "excluded": bool(active_excl_mask[ix]),
                        "badhole": bool(bh_mask[ix]),
                        "shoulder": bool(shoulder_mask[ix]),
                        "diagnosis": z_diag["primary_diagnosis"],
                        "status": z_diag["status"],
                    }
                )

            for ix in z_ck_idx:
                if len(perm_scatter_points) >= max_points_total:
                    break
                lk_i = float(log_perm[ix])
                ck_i = float(cperm_arr[ix])
                if not (
                    np.isfinite(lk_i)
                    and np.isfinite(ck_i)
                    and ck_i >= PERM_LOG_FLOOR_MD
                    and lk_i >= PERM_LOG_FLOOR_MD
                ):
                    continue
                perm_scatter_points.append(
                    {
                        "well_name": wn,
                        "zone": zn,
                        "depth": _round(float(depths[ix]), 2),
                        "core": _round(ck_i, 4),
                        "log": _round(lk_i, 4),
                        "excluded": bool(active_excl_mask[ix]),
                        "diagnosis": z_perm_diag["primary_diagnosis"],
                        "status": z_perm_diag["status"],
                    }
                )

    field_poro = compute_porosity_parity_stats(
        all_poro_core, all_poro_log, excluded_mask=all_poro_excl, curve=target_poro
    )
    field_perm = compute_perm_parity_stats(
        all_perm_core, all_perm_log, excluded_mask=all_perm_excl, curve=perm_curve
    )
    field_cgd = compute_grain_density_parity_stats(all_cgd_core, all_cgd_log)

    status_counts = {
        "ALIGNED": 0,
        "REVIEW": 0,
        "MISALIGNED": 0,
        "LOW_N": 0,
        "NO_DATA": 0,
    }
    diag_counts: Dict[str, int] = {}
    for c in cells:
        st = c["diagnosis"]["status"]
        status_counts[st] = status_counts.get(st, 0) + 1
        dg = c["diagnosis"]["primary_diagnosis"]
        diag_counts[dg] = diag_counts.get(dg, 0) + 1

    # Sort cells so worst issues bubble to top by default
    severity_rank = {
        "MISALIGNED": 0,
        "REVIEW": 1,
        "LOW_N": 2,
        "ALIGNED": 3,
        "NO_DATA": 4,
    }
    cells.sort(
        key=lambda c: (
            severity_rank.get(c["diagnosis"]["status"], 9),
            -(c["poro"]["rmse"] if c["poro"]["rmse"] is not None else -1.0),
            c["well_name"],
            c["zone"],
        )
    )

    return {
        "poro_curve": target_poro,
        "alt_poro_curve": alt_poro,
        "perm_curve": perm_curve,
        "wells": well_names_seen,
        "zones": zone_names_seen,
        "field_summary": {
            "cored_wells": len(well_names_seen),
            "evaluated_cells": len(cells),
            "status_counts": status_counts,
            "diagnosis_counts": diag_counts,
            "poro": field_poro,
            "perm": field_perm,
            "cgd": field_cgd,
        },
        "well_summaries": well_summaries,
        "cells": cells,
        "scatter_points": scatter_points,
        "perm_scatter_points": perm_scatter_points,
    }
