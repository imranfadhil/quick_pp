"""Raw-log inter-curve depth alignment QC and depth-shift conditioning.

Detects constant (bulk run tie-in) and depth-varying (cable stretch, yo-yo
stick-slip, splice jump) depth mismatches across wireline/LWD curves using
gap-masked, badhole-aware normalized cross-correlation of smoothed bed-boundary
gradients (``|df/dz|``) — plus direct correlation for same-physics pairs (such
as auxiliary GR runs or resistivity array curves ``RXO``/``RM`` vs ``RT``).

Sign convention
---------------
Matches ``curve_edit`` ``depth_shift`` (+Down / -Up):
If a target curve is recorded *too shallow* by ``0.5 m`` (a bed boundary sits at
``1999.5 m`` on the target curve and at ``2000.0 m`` on the reference curve),
``suggested_shift`` is ``+0.5 m``. Applying ``+0.5 m`` shifts the target curve
downward (``z_new = z_old + 0.5``) so the boundary lands at ``2000.0 m``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

M_PER_FT = 0.3048
FT_PER_M = 3.280839895013123

LOG_SCALE_MNEMONICS = {
    "RT",
    "RD",
    "RDEP",
    "LLD",
    "ILD",
    "RLLD",
    "AT90",
    "RESD",
    "RM",
    "ILM",
    "LLS",
    "RMED",
    "RLA3",
    "AT30",
    "RESM",
    "RXO",
    "MSFL",
    "MLL",
    "RS",
    "RSHAL",
    "RLA1",
    "AT10",
    "RESS",
    "PERM",
}

GR_FAMILY_MNEMONICS = {"GR", "SGR", "CGR", "GRC", "GAMMA"}

DEFAULT_CANDIDATE_CURVES: Tuple[str, ...] = (
    "GR",
    "SGR",
    "CGR",
    "RHOB",
    "NPHI",
    "PEF",
    "RT",
    "RM",
    "RXO",
    "DTC",
    "DT",
    "DTS",
)

RES_SHALLOW_MED_CANDIDATES: Tuple[str, ...] = (
    "RXO",
    "MSFL",
    "RSHAL",
    "RS",
    "RLA1",
    "RM",
    "ILM",
    "RMED",
    "RLA3",
)


def _is_ft(depth_unit: str) -> bool:
    return str(depth_unit or "").strip().lower() in ("ft", "f", "feet", "foot")


def _is_log_curve(name: str) -> bool:
    up = name.strip().upper()
    if up in LOG_SCALE_MNEMONICS:
        return True
    for pfx in ("RT_", "RD_", "RXO_", "RM_", "RES"):
        if up.startswith(pfx):
            return True
    return False


def _is_gr_curve(name: str) -> bool:
    up = name.strip().upper()
    if up in GR_FAMILY_MNEMONICS:
        return True
    return up.startswith("GR_") and not up.endswith(
        (
            "_ENV_CORR",
            "_SIGMA",
            "_QC_CONF",
            "_QC_STATUS",
            "_CORR_DELTA",
            "_ENH",
            "_RECON",
            "_NORM",
            "_ORI",
        )
    )


def _dilate_false_mask(valid: np.ndarray, radius: int) -> np.ndarray:
    """Erode ``valid`` by ``radius`` samples around every False/NaN boundary."""
    if radius <= 0 or valid.size == 0:
        return valid.copy()
    out = valid.copy()
    n = valid.size
    for r in range(1, radius + 1):
        out[: n - r] &= valid[r:]
        out[r:] &= valid[: n - r]
    return out


def _prepare_feature_signal(
    values: np.ndarray,
    curve_name: str,
    dz_m: float,
    badhole_mask: Optional[np.ndarray] = None,
    mode: str = "gradient",
) -> Tuple[np.ndarray, np.ndarray]:
    """Build gap-safe standardized feature signal and valid sample mask.

    Args:
        values: Raw numeric values on a uniform or near-uniform depth grid.
        curve_name: Curve mnemonic (controls log10 scaling for resistivity).
        dz_m: Median sample spacing in meters.
        badhole_mask: Optional boolean mask where True indicates badhole to exclude.
        mode: ``'gradient'`` for ``|df/dz|`` bed-boundary strength (cross-physics),
            or ``'direct'`` for high-pass demeaned signal (same-physics curves).
    """
    arr = np.asarray(values, dtype=float)
    n = arr.size
    finite = np.isfinite(arr)
    if _is_log_curve(curve_name):
        finite &= arr > 0
    if finite.sum() < 12:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=bool)

    work = np.empty(n, dtype=float)
    if _is_log_curve(curve_name):
        work[finite] = np.log10(np.clip(arr[finite], 1e-3, 1e5))
        work[~finite] = np.nan
    else:
        work[:] = np.where(finite, arr, np.nan)

    # Interpolate across internal NaNs purely so smoothing doesn't bleed NaNs,
    # then strictly mask out NaNs + a 2-sample guard band around every gap edge.
    s_interp = pd.Series(work).interpolate(limit_direction="both").to_numpy(dtype=float)
    sigma_samples = float(np.clip(0.22 / max(dz_m, 0.02), 0.8, 2.5))
    smoothed = gaussian_filter1d(s_interp, sigma=sigma_samples, mode="nearest")

    guard_valid = _dilate_false_mask(finite, radius=2)
    if badhole_mask is not None and badhole_mask.size == n:
        guard_valid = guard_valid & (~badhole_mask)

    if guard_valid.sum() < 12:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=bool)

    if mode == "direct":
        hp_win = max(15, int(round(12.0 / max(dz_m, 0.05))))
        baseline = (
            pd.Series(smoothed)
            .rolling(window=hp_win, center=True, min_periods=3)
            .median()
            .bfill()
            .ffill()
            .to_numpy(dtype=float)
        )
        feat = smoothed - baseline
        lo, hi = np.percentile(feat[guard_valid], [0.5, 99.5])
        feat = np.clip(feat, lo, hi)
    else:
        feat = np.abs(np.gradient(smoothed))
        hi = float(np.percentile(feat[guard_valid], 99.5))
        if hi > 0:
            feat = np.minimum(feat, hi)

    mu = float(np.mean(feat[guard_valid]))
    sd = float(np.std(feat[guard_valid]))
    if sd < 1e-9:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=bool)

    normed = np.zeros(n, dtype=float)
    normed[guard_valid] = (feat[guard_valid] - mu) / sd
    return normed, guard_valid


def _ncc_at_lags(
    ref_sig: np.ndarray,
    ref_valid: np.ndarray,
    tgt_sig: np.ndarray,
    tgt_valid: np.ndarray,
    max_lag_samples: int,
    min_overlap: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute overlap-normalized cross-correlation across integer lags ``[-L, +L]``.

    Positive lag ``+k`` means shifting ``tgt`` downward by ``+k`` samples aligns it
    with ``ref``: ``tgt[i - k]`` matches ``ref[i]``.
    """
    n = ref_sig.size
    max_l = max(1, min(int(max_lag_samples), max(1, n // 3)))
    lags = np.arange(-max_l, max_l + 1, dtype=int)
    corrs = np.full(lags.size, np.nan, dtype=float)
    counts = np.zeros(lags.size, dtype=int)

    for idx_l, k in enumerate(lags):
        if k >= 0:
            r_sl = slice(k, n)
            t_sl = slice(0, n - k)
        else:
            r_sl = slice(0, n + k)
            t_sl = slice(-k, n)
        ov = ref_valid[r_sl] & tgt_valid[t_sl]
        cnt = int(ov.sum())
        counts[idx_l] = cnt
        if cnt < min_overlap:
            continue
        rv = ref_sig[r_sl][ov]
        tv = tgt_sig[t_sl][ov]
        rv_c = rv - np.mean(rv)
        tv_c = tv - np.mean(tv)
        denom = float(np.sqrt(np.sum(rv_c * rv_c) * np.sum(tv_c * tv_c)))
        if denom > 1e-12:
            corrs[idx_l] = float(np.sum(rv_c * tv_c) / denom)

    return lags, corrs, counts


def _refine_peak_and_confidence(
    lags: np.ndarray,
    corrs: np.ndarray,
    counts: np.ndarray,
) -> Dict[str, float]:
    """Parabolic sub-sample peak interpolation and SNR-based confidence score."""
    finite = np.isfinite(corrs)
    if not finite.any():
        return {
            "lag_samples": 0.0,
            "peak_corr": 0.0,
            "zero_lag_corr": 0.0,
            "snr": 0.0,
            "confidence": 0.0,
            "overlap_samples": 0,
        }

    safe_corrs = np.where(finite, corrs, -np.inf)
    best_i = int(np.argmax(safe_corrs))
    r0 = float(corrs[best_i])
    sub_delta = 0.0
    if 0 < best_i < len(corrs) - 1:
        y_m1, y_0, y_p1 = corrs[best_i - 1], corrs[best_i], corrs[best_i + 1]
        if np.isfinite(y_m1) and np.isfinite(y_p1):
            denom = y_m1 - 2.0 * y_0 + y_p1
            if abs(denom) > 1e-9 and denom < 0:
                sub_delta = float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))
                r0 = float(y_0 - 0.25 * (y_m1 - y_p1) * sub_delta)

    zero_idx = np.flatnonzero(lags == 0)
    zero_corr = (
        float(corrs[zero_idx[0]])
        if zero_idx.size > 0 and np.isfinite(corrs[zero_idx[0]])
        else 0.0
    )

    # Exclude +/-2 samples around peak when computing background correlation floor
    bg_mask = finite & (np.abs(np.arange(len(corrs)) - best_i) > 2)
    if bg_mask.sum() >= 3:
        bg_med = float(np.median(corrs[bg_mask]))
        bg_mad = float(np.median(np.abs(corrs[bg_mask] - bg_med))) * 1.4826
        bg_std = max(bg_mad, float(np.std(corrs[bg_mask])), 0.03)
        snr = max(0.0, (r0 - bg_med) / bg_std)
    else:
        snr = max(0.0, r0 * 4.0)

    n_ov = int(counts[best_i])
    corr_term = float(np.clip((r0 - 0.12) / 0.55, 0.0, 1.0))
    snr_term = float(np.clip((snr - 1.2) / 3.8, 0.0, 1.0))
    len_term = float(np.clip(n_ov / 80.0, 0.2, 1.0))
    conf = float(np.clip((0.50 * corr_term + 0.50 * snr_term) * len_term, 0.0, 1.0))

    # When zero-lag correlation is already virtually indistinguishable from the peak,
    # avoid reporting noise-induced fractional micro-lags when SNR is weak.
    lag_samp = float(lags[best_i]) + sub_delta
    if r0 - zero_corr < 0.015 and abs(lag_samp) < 0.65:
        lag_samp = 0.0

    return {
        "lag_samples": lag_samp,
        "peak_corr": float(np.clip(r0, -1.0, 1.0)),
        "zero_lag_corr": float(np.clip(zero_corr, -1.0, 1.0)),
        "snr": round(snr, 2),
        "confidence": round(conf, 3),
        "overlap_samples": n_ov,
    }


def _discover_target_curves(df: pd.DataFrame, ref_curve: str) -> List[str]:
    """Pick raw/spliced petrophysical curves present in ``df`` for alignment QC."""
    found: List[str] = []
    seen = {ref_curve.upper()}
    for c in DEFAULT_CANDIDATE_CURVES:
        if c in df.columns and c.upper() not in seen:
            if pd.to_numeric(df[c], errors="coerce").notna().sum() >= 20:
                found.append(c)
                seen.add(c.upper())

    # Also include auxiliary multi-run raw curves such as GR_1, GR_2, RT_2, DTC_2
    skip_suffixes = (
        "_ENV_CORR",
        "_SIGMA",
        "_QC_CONF",
        "_QC_STATUS",
        "_CORR_DELTA",
        "_ENH",
        "_RECON",
        "_NORM",
        "_ORI",
        "_IMP",
        "_PRED",
        "_ML",
        "_SYN",
        "_HC",
        "_DEN_CORR",
        "_EST",
    )
    for col in df.columns:
        up = str(col).strip().upper()
        if up in seen or up in {"DEPTH", "DEPT", "TVD", "TVDSS", "BS", "CALI", "DRHO"}:
            continue
        if up.endswith(skip_suffixes) or up.startswith(("ENV_", "INVASION_")):
            continue
        for pfx in (
            "GR_",
            "RHOB_",
            "NPHI_",
            "RT_",
            "RD_",
            "RXO_",
            "RM_",
            "DT_",
            "DTC_",
        ):
            if up.startswith(pfx):
                if pd.to_numeric(df[col], errors="coerce").notna().sum() >= 20:
                    found.append(col)
                    seen.add(up)
                break
    return found


# provenance: exempt
def evaluate_depth_alignment(
    df: pd.DataFrame,
    ref_curve: str = "GR",
    target_curves: Optional[Sequence[str]] = None,
    max_shift: float = 3.0,
    window_size: float = 40.0,
    window_step: float = 10.0,
    exclude_badhole: bool = True,
    depth_unit: str = "m",
) -> Dict[str, Any]:
    """Evaluate bulk and sliding-window depth alignment across raw well logs.

    Args:
        df: Well DataFrame with ``DEPTH`` sorted or sortable ascending.
        ref_curve: Reference depth curve (default ``'GR'``; falls back to ``'RHOB'``).
        target_curves: Explicit list of curves to check; auto-discovered if ``None``.
        max_shift: Maximum search shift in ``depth_unit`` (default ``3.0 m`` / ``~10 ft``).
        window_size: Sliding window height in ``depth_unit`` for drift profile.
        window_step: Sliding window step in ``depth_unit``.
        exclude_badhole: Mask ``BADHOLE >= 1`` samples during correlation.
        depth_unit: Unit of ``df['DEPTH']`` and shift arguments (``'m'`` or ``'ft'``).

    Returns:
        Structured diagnostic dictionary with per-curve bulk shift, correlogram,
        sliding-window drift profile, resistivity-array tie-in check, and summary.
    """
    is_ft = _is_ft(depth_unit)
    u_label = "ft" if is_ft else "m"
    to_m = M_PER_FT if is_ft else 1.0

    if df is None or df.empty or "DEPTH" not in df.columns:
        return {
            "reference_curve": ref_curve,
            "depth_unit": u_label,
            "step": 0.0,
            "step_m": 0.0,
            "total_samples": 0,
            "curves": [],
            "summary": {
                "evaluated_count": 0,
                "aligned_count": 0,
                "minor_count": 0,
                "off_depth_count": 0,
                "variable_drift_count": 0,
                "worst_curve": None,
                "max_abs_shift_m": 0.0,
            },
        }

    work = df.copy()
    work["DEPTH"] = pd.to_numeric(work["DEPTH"], errors="coerce")
    work = work.dropna(subset=["DEPTH"]).sort_values("DEPTH").reset_index(drop=True)
    n = len(work)
    if n < 20:
        return {
            "reference_curve": ref_curve,
            "depth_unit": u_label,
            "step": 0.0,
            "step_m": 0.0,
            "total_samples": n,
            "curves": [],
            "summary": {
                "evaluated_count": 0,
                "aligned_count": 0,
                "minor_count": 0,
                "off_depth_count": 0,
                "variable_drift_count": 0,
                "worst_curve": None,
                "max_abs_shift_m": 0.0,
            },
        }

    depths = work["DEPTH"].to_numpy(dtype=float)
    diffs = np.diff(depths)
    pos_diffs = diffs[diffs > 1e-6]
    dz = (
        float(np.median(pos_diffs))
        if pos_diffs.size > 0
        else (0.5 if is_ft else 0.1524)
    )
    dz_m = dz * to_m

    # Resolve reference curve
    eff_ref = ref_curve.strip().upper()
    if (
        eff_ref not in work.columns
        or pd.to_numeric(work[eff_ref], errors="coerce").notna().sum() < 20
    ):
        for fallback in ("GR", "RHOB", "NPHI", "DT", "DTC"):
            if (
                fallback in work.columns
                and pd.to_numeric(work[fallback], errors="coerce").notna().sum() >= 20
            ):
                eff_ref = fallback
                break

    if eff_ref not in work.columns:
        return {
            "reference_curve": eff_ref,
            "depth_unit": u_label,
            "step": round(dz, 4),
            "step_m": round(dz_m, 4),
            "total_samples": n,
            "curves": [],
            "summary": {
                "evaluated_count": 0,
                "aligned_count": 0,
                "minor_count": 0,
                "off_depth_count": 0,
                "variable_drift_count": 0,
                "worst_curve": None,
                "max_abs_shift_m": 0.0,
            },
        }

    bh_mask: Optional[np.ndarray] = None
    if exclude_badhole and "BADHOLE" in work.columns:
        bh_mask = (
            pd.to_numeric(work["BADHOLE"], errors="coerce").fillna(0.0).to_numpy()
            >= 0.5
        )
        # Only apply badhole mask if enough clean samples remain
        if int((~bh_mask).sum()) < 25:
            bh_mask = None

    targets = (
        [
            c.strip().upper()
            for c in target_curves
            if c.strip().upper() in work.columns and c.strip().upper() != eff_ref
        ]
        if target_curves is not None
        else _discover_target_curves(work, eff_ref)
    )

    ref_vals = pd.to_numeric(work[eff_ref], errors="coerce").to_numpy(dtype=float)
    ref_grad_sig, ref_grad_valid = _prepare_feature_signal(
        ref_vals, eff_ref, dz_m=dz_m, badhole_mask=bh_mask, mode="gradient"
    )
    ref_dir_sig, ref_dir_valid = _prepare_feature_signal(
        ref_vals, eff_ref, dz_m=dz_m, badhole_mask=bh_mask, mode="direct"
    )

    # Also prepare RT reference if RT is present, so shallow/medium resistivity (RXO/RM)
    # can be checked directly against deep RT when their GR correlation is weaker.
    rt_col = "RT" if "RT" in work.columns else None
    rt_dir_sig = rt_dir_valid = rt_grad_sig = rt_grad_valid = None
    if rt_col and pd.to_numeric(work[rt_col], errors="coerce").notna().sum() >= 20:
        rt_vals = pd.to_numeric(work[rt_col], errors="coerce").to_numpy(dtype=float)
        rt_dir_sig, rt_dir_valid = _prepare_feature_signal(
            rt_vals, rt_col, dz_m=dz_m, badhole_mask=bh_mask, mode="direct"
        )
        rt_grad_sig, rt_grad_valid = _prepare_feature_signal(
            rt_vals, rt_col, dz_m=dz_m, badhole_mask=bh_mask, mode="gradient"
        )

    max_lag_samples = max(2, int(round(max(float(max_shift), dz * 2.0) / dz)))
    win_samples = max(30, int(round(max(float(window_size), dz * 30.0) / dz)))
    step_samples = max(8, int(round(max(float(window_step), dz * 8.0) / dz)))

    minor_thresh_m = max(0.55 * dz_m, 0.08)
    off_thresh_m = max(1.50 * dz_m, 0.23)

    curve_results: List[Dict[str, Any]] = []

    for col in targets:
        t_vals = pd.to_numeric(work[col], errors="coerce").to_numpy(dtype=float)
        same_gr = _is_gr_curve(eff_ref) and _is_gr_curve(col)
        is_shal_res = (
            col in RES_SHALLOW_MED_CANDIDATES and rt_col is not None and col != rt_col
        )

        t_grad_sig, t_grad_valid = _prepare_feature_signal(
            t_vals, col, dz_m=dz_m, badhole_mask=bh_mask, mode="gradient"
        )

        # Primary correlation against eff_ref
        use_r_sig, use_r_val = ref_grad_sig, ref_grad_valid
        use_t_sig, use_t_val = t_grad_sig, t_grad_valid
        paired_ref = eff_ref
        corr_method = "gradient"

        lags, corrs, counts = _ncc_at_lags(
            use_r_sig, use_r_val, use_t_sig, use_t_val, max_lag_samples
        )
        peak = _refine_peak_and_confidence(lags, corrs, counts)

        if same_gr:
            t_dir_sig, t_dir_valid = _prepare_feature_signal(
                t_vals, col, dz_m=dz_m, badhole_mask=bh_mask, mode="direct"
            )
            lags_d, corrs_d, counts_d = _ncc_at_lags(
                ref_dir_sig, ref_dir_valid, t_dir_sig, t_dir_valid, max_lag_samples
            )
            peak_d = _refine_peak_and_confidence(lags_d, corrs_d, counts_d)
            if peak_d["confidence"] >= peak["confidence"]:
                use_r_sig, use_r_val = ref_dir_sig, ref_dir_valid
                use_t_sig, use_t_val = t_dir_sig, t_dir_valid
                lags, corrs, counts, peak = lags_d, corrs_d, counts_d, peak_d
                corr_method = "direct"

        # For shallow/medium resistivity, check direct tie-in against RT as well
        rt_tie_shift_m: Optional[float] = None
        rt_tie_conf: Optional[float] = None
        if is_shal_res and rt_dir_sig is not None and rt_grad_sig is not None:
            t_dir_sig, t_dir_valid = _prepare_feature_signal(
                t_vals, col, dz_m=dz_m, badhole_mask=bh_mask, mode="direct"
            )
            lags_rt, corrs_rt, counts_rt = _ncc_at_lags(
                rt_dir_sig, rt_dir_valid, t_dir_sig, t_dir_valid, max_lag_samples
            )
            peak_rt = _refine_peak_and_confidence(lags_rt, corrs_rt, counts_rt)
            rt_tie_shift_m = round(peak_rt["lag_samples"] * dz_m, 4)
            rt_tie_conf = peak_rt["confidence"]
            if eff_ref == rt_col and peak_rt["confidence"] >= peak["confidence"]:
                use_r_sig, use_r_val = rt_dir_sig, rt_dir_valid
                use_t_sig, use_t_val = t_dir_sig, t_dir_valid
                lags, corrs, counts, peak = lags_rt, corrs_rt, counts_rt, peak_rt
                corr_method = "direct"

        # Two-stage sliding-window drift profile along depth:
        # Remove the integer bulk offset first so residual window correlation searches
        # a tight lag band around the bulk tie-in (avoids cycle-skipping & overlap loss).
        windows: List[Dict[str, float]] = []
        bulk_samp = peak["lag_samples"]
        bulk_int = int(round(bulk_samp))
        if n >= win_samples:
            if bulk_int != 0:
                shifted_t_sig = np.zeros_like(use_t_sig)
                shifted_t_val = np.zeros_like(use_t_val)
                if bulk_int > 0 and bulk_int < n:
                    shifted_t_sig[bulk_int:] = use_t_sig[: n - bulk_int]
                    shifted_t_val[bulk_int:] = use_t_val[: n - bulk_int]
                elif bulk_int < 0 and -bulk_int < n:
                    k_abs = -bulk_int
                    shifted_t_sig[: n - k_abs] = use_t_sig[k_abs:]
                    shifted_t_val[: n - k_abs] = use_t_val[k_abs:]
            else:
                shifted_t_sig = use_t_sig
                shifted_t_val = use_t_val

            starts = list(range(0, n - win_samples + 1, step_samples))
            if (
                starts[-1] != n - win_samples
                and (n - win_samples - starts[-1]) >= step_samples // 2
            ):
                starts.append(n - win_samples)
            # Residual search band around bulk tie-in: up to max(1.0 m, 0.5 * max_shift)
            res_max_lag = min(
                max_lag_samples,
                max(2, win_samples // 4),
                max(
                    3,
                    int(round(max(1.0 / max(dz_m, 0.02), 0.5 * max_lag_samples))),
                ),
            )
            for st_i in starts:
                en_i = st_i + win_samples
                w_lags, w_corrs, w_counts = _ncc_at_lags(
                    use_r_sig[st_i:en_i],
                    use_r_val[st_i:en_i],
                    shifted_t_sig[st_i:en_i],
                    shifted_t_val[st_i:en_i],
                    res_max_lag,
                    min_overlap=max(12, win_samples // 4),
                )
                w_peak = _refine_peak_and_confidence(w_lags, w_corrs, w_counts)
                if w_peak["overlap_samples"] <= 0:
                    continue
                center_d = float(0.5 * (depths[st_i] + depths[en_i - 1]))
                res_samp = float(w_peak["lag_samples"])
                tot_samp = float(bulk_int) + res_samp
                w_shift = tot_samp * dz
                res_shift = (tot_samp - bulk_samp) * dz
                windows.append(
                    {
                        "depth": round(center_d, 3),
                        "depth_m": round(center_d * to_m, 3),
                        "shift": round(w_shift, 4),
                        "shift_m": round(w_shift * to_m, 4),
                        "residual_shift": round(res_shift, 4),
                        "residual_shift_m": round(res_shift * to_m, 4),
                        "shift_samples": round(tot_samp, 2),
                        "peak_corr": round(w_peak["peak_corr"], 3),
                        "confidence": w_peak["confidence"],
                    }
                )

        bulk_shift = bulk_samp * dz
        bulk_shift_m = bulk_samp * dz_m
        conf = peak["confidence"]

        reliable_wins = [w for w in windows if w["confidence"] >= 0.40]
        if reliable_wins:
            abs_shifts_m = np.array(
                [abs(w["shift_m"]) for w in reliable_wins], dtype=float
            )
            signed_shifts_m = np.array(
                [w["shift_m"] for w in reliable_wins], dtype=float
            )
            p95_drift_m = float(np.percentile(abs_shifts_m, 95))
            max_drift_m = float(np.max(abs_shifts_m))
            drift_spread_m = (
                float(
                    np.percentile(signed_shifts_m, 90)
                    - np.percentile(signed_shifts_m, 10)
                )
                if len(reliable_wins) >= 3
                else 0.0
            )
        else:
            p95_drift_m = abs(bulk_shift_m)
            max_drift_m = abs(bulk_shift_m)
            drift_spread_m = 0.0

        variable_drift = bool(
            len(reliable_wins) >= 3 and drift_spread_m > max(1.5 * dz_m, 0.25)
        )

        if conf < 0.28:
            status = "LOW_SIGNAL"
        elif abs(bulk_shift_m) > off_thresh_m or (
            len(reliable_wins) >= 2 and p95_drift_m > off_thresh_m * 1.25
        ):
            status = "OFF_DEPTH"
        elif abs(bulk_shift_m) > minor_thresh_m or variable_drift:
            status = "MINOR"
        else:
            status = "ALIGNED"

        if status in ("OFF_DEPTH", "MINOR") and conf >= 0.35:
            recommended_mode = (
                "dynamic" if (variable_drift and len(reliable_wins) >= 3) else "bulk"
            )
        else:
            recommended_mode = "none"

        finite_lag_mask = np.isfinite(corrs)
        curve_results.append(
            {
                "curve": col,
                "reference_curve": paired_ref,
                "method": corr_method,
                "recommended_mode": recommended_mode,
                "samples": int(peak["overlap_samples"]),
                "shift_samples": round(bulk_samp, 2),
                "suggested_shift": round(bulk_shift, 4),
                "suggested_shift_m": round(bulk_shift_m, 4),
                "p95_abs_drift": round(p95_drift_m / to_m, 4),
                "p95_abs_drift_m": round(p95_drift_m, 4),
                "max_abs_drift_m": round(max_drift_m, 4),
                "drift_spread_m": round(drift_spread_m, 4),
                "variable_drift": variable_drift,
                "peak_corr": round(peak["peak_corr"], 3),
                "zero_lag_corr": round(peak["zero_lag_corr"], 3),
                "snr": peak["snr"],
                "confidence": conf,
                "status": status,
                "rt_tie_shift_m": rt_tie_shift_m,
                "rt_tie_confidence": rt_tie_conf,
                "correlogram": {
                    "lags": [
                        round(float(lag * dz), 4) for lag in lags[finite_lag_mask]
                    ],
                    "lags_m": [
                        round(float(lag * dz_m), 4) for lag in lags[finite_lag_mask]
                    ],
                    "corrs": [round(float(c), 4) for c in corrs[finite_lag_mask]],
                },
                "windows": windows,
            }
        )

    aligned_cnt = sum(1 for r in curve_results if r["status"] == "ALIGNED")
    minor_cnt = sum(1 for r in curve_results if r["status"] == "MINOR")
    off_cnt = sum(1 for r in curve_results if r["status"] == "OFF_DEPTH")
    var_cnt = sum(1 for r in curve_results if r["variable_drift"])
    confident_rows = [r for r in curve_results if r["status"] != "LOW_SIGNAL"]
    worst_row = (
        max(
            confident_rows,
            key=lambda r: max(abs(r["suggested_shift_m"]), r["p95_abs_drift_m"]),
        )
        if confident_rows
        else None
    )

    return {
        "reference_curve": eff_ref,
        "depth_unit": u_label,
        "step": round(dz, 4),
        "step_m": round(dz_m, 4),
        "total_samples": n,
        "curves": curve_results,
        "summary": {
            "evaluated_count": len(curve_results),
            "aligned_count": aligned_cnt,
            "minor_count": minor_cnt,
            "off_depth_count": off_cnt,
            "variable_drift_count": var_cnt,
            "worst_curve": worst_row["curve"] if worst_row else None,
            "max_abs_shift_m": round(
                max(
                    (
                        max(abs(r["suggested_shift_m"]), r["p95_abs_drift_m"])
                        for r in confident_rows
                    ),
                    default=0.0,
                ),
                4,
            ),
        },
    }


def _resample_shifted_curve(
    target_depths: np.ndarray,
    source_depths: np.ndarray,
    source_values: np.ndarray,
    shift_vec: np.ndarray,
    *,
    max_gap_factor: float = 1.5,
) -> np.ndarray:
    """Resample ``source_values`` onto ``target_depths`` after applying ``shift_vec`` without bridging unlogged gaps."""
    valid = (
        np.isfinite(source_depths) & np.isfinite(source_values) & np.isfinite(shift_vec)
    )
    out = np.full(target_depths.size, np.nan, dtype=float)
    if int(valid.sum()) < 2:
        return out

    s_d = source_depths[valid]
    s_v = source_values[valid]
    warped = s_d + shift_vec[valid]
    order = np.argsort(warped, kind="stable")
    w_sorted = warped[order]
    v_sorted = s_v[order]

    # Compute nominal depth step from original source grid
    all_d = source_depths[np.isfinite(source_depths)]
    d_diffs = np.diff(np.sort(all_d))
    pos_diffs = d_diffs[d_diffs > 1e-6]
    median_step = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.1524
    # Account for local stretch in the warped grid when defining unlogged gap threshold
    max_bridge = max(max_gap_factor * median_step, 1e-4)

    interp_vals = np.interp(
        target_depths, w_sorted, v_sorted, left=np.nan, right=np.nan
    )

    # Mask any target depth that falls strictly inside an unlogged source gap
    finite_t = np.isfinite(target_depths)
    idx_hi = np.searchsorted(w_sorted, target_depths, side="left")
    in_bounds = finite_t & (idx_hi > 0) & (idx_hi < w_sorted.size)
    if np.any(in_bounds):
        hi_i = idx_hi[in_bounds]
        lo_i = hi_i - 1
        span = w_sorted[hi_i] - w_sorted[lo_i]
        # Allow slight stretch up to 1.25x on adjacent original samples; mask true gaps
        gap_mask = span > max_bridge * 1.25
        if np.any(gap_mask):
            bad_positions = np.flatnonzero(in_bounds)[gap_mask]
            # Keep exact knot hits within half a step of either valid edge
            dist_lo = np.abs(target_depths[bad_positions] - w_sorted[lo_i[gap_mask]])
            dist_hi = np.abs(w_sorted[hi_i[gap_mask]] - target_depths[bad_positions])
            truly_in_gap = np.minimum(dist_lo, dist_hi) > 0.55 * median_step
            interp_vals[bad_positions[truly_in_gap]] = np.nan

    out[:] = interp_vals
    return out


def _build_monotonic_shift_profile(
    depths: np.ndarray,
    windows: Sequence[Dict[str, Any]],
    fallback_shift: float,
    min_conf: float = 0.40,
    max_strain_pct: float = 8.0,
) -> np.ndarray:
    """Interpolate window shifts onto ``depths`` with monotonic & strain-bounded ``z + shift(z)``."""
    pts = [
        (float(w["depth"]), float(w["shift"]), float(w["confidence"]))
        for w in windows
        if w.get("confidence", 0.0) >= min_conf
        and np.isfinite(w.get("depth", np.nan))
        and np.isfinite(w.get("shift", np.nan))
    ]
    if len(pts) < 2:
        return np.full_like(depths, float(fallback_shift), dtype=float)

    pts.sort(key=lambda t: t[0])
    w_d = np.array([p[0] for p in pts], dtype=float)
    w_s = np.array([p[1] for p in pts], dtype=float)
    if len(w_s) >= 3:
        w_s = (
            pd.Series(w_s)
            .rolling(3, center=True, min_periods=1)
            .median()
            .to_numpy(dtype=float)
        )

    shift_arr = np.interp(depths, w_d, w_s, left=w_s[0], right=w_s[-1])

    # Enforce strict monotonicity and symmetric strain limits:
    # (1 - max_strain) <= dz'/dz <= (1 + max_strain)
    strain = float(np.clip(max_strain_pct / 100.0, 0.01, 0.50))
    min_slope = max(0.25, 1.0 - strain)
    max_slope = 1.0 + strain
    warped = depths + shift_arr
    dz = np.maximum(np.diff(depths), 1e-6)
    min_step = min_slope * dz
    max_step = max_slope * dz
    for i in range(1, warped.size):
        lo = warped[i - 1] + min_step[i - 1]
        hi = warped[i - 1] + max_step[i - 1]
        if warped[i] < lo:
            warped[i] = lo
        elif warped[i] > hi:
            warped[i] = hi
    return warped - depths


def _build_tie_point_shift_profile(
    depths: np.ndarray,
    tie_points: Sequence[Tuple[float, float]],
    *,
    strain_warn_pct: float = 5.0,
    strain_extreme_pct: float = 10.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build piecewise-linear shift vector from ``(source_depth, ref_depth)`` tie-points."""
    analysis = validate_core_tie_points(
        tie_points,
        strain_warn_pct=strain_warn_pct,
        strain_extreme_pct=strain_extreme_pct,
        allow_inversion=False,
    )
    pts = analysis["tie_points"]
    if not pts:
        return np.zeros_like(depths, dtype=float), analysis
    if len(pts) == 1:
        delta = pts[0][1] - pts[0][0]
        return np.full_like(depths, delta, dtype=float), analysis

    src_d = np.array([p[0] for p in pts], dtype=float)
    shifts = np.array([p[1] - p[0] for p in pts], dtype=float)
    shift_vec = np.interp(depths, src_d, shifts, left=shifts[0], right=shifts[-1])
    return shift_vec, analysis


# provenance: exempt
def seed_tie_points_from_alignment(
    alignment_row: Dict[str, Any],
    *,
    max_knots: int = 6,
    min_conf: float = 0.40,
) -> List[Tuple[float, float]]:
    """Convert an evaluated alignment row into editable ``(source_depth, ref_depth)`` tie-points.

    Useful for seeding manual inter-log tie-point editing from automated bulk or
    sliding-window residual dynamic estimates.

    Args:
        alignment_row: Single per-curve dictionary from ``evaluate_depth_alignment()["curves"]``.
        max_knots: Maximum number of evenly spaced tie-point knots to emit (minimum 2).
        min_conf: Minimum sliding-window alignment confidence required to include a window.

    Returns:
        List of ``(source_depth, ref_depth)`` tuples in the DataFrame's depth unit,
        or an empty list if fewer than two reliable windows are available.
    """
    windows = [
        w
        for w in (alignment_row.get("windows") or [])
        if float(w.get("confidence", 0.0)) >= min_conf
        and np.isfinite(w.get("depth", np.nan))
        and np.isfinite(w.get("shift", np.nan))
    ]
    if len(windows) < 2:
        return []

    windows.sort(key=lambda w: float(w["depth"]))
    n = len(windows)
    k = max(2, min(int(max_knots), n))
    if n <= k:
        chosen = windows
    else:
        # Always include endpoints + interior knots spaced evenly across reliable windows
        idxs = sorted(set(np.linspace(0, n - 1, k).round().astype(int).tolist()))
        chosen = [windows[i] for i in idxs]

    knots: List[Tuple[float, float]] = []
    for w in chosen:
        ref_d = float(w["depth"])
        sh = float(w["shift"])
        # z_ref = z_src + shift  =>  z_src = z_ref - shift
        src_d = ref_d - sh
        knots.append((round(src_d, 3), round(ref_d, 3)))
    return knots


# provenance: exempt
def apply_depth_alignment(
    df: pd.DataFrame,
    alignment_report: Dict[str, Any],
    curves_to_shift: Optional[Sequence[str]] = None,
    mode: str = "auto",
    manual_shifts: Optional[Dict[str, float]] = None,
    min_confidence: float = 0.35,
    *,
    per_curve_modes: Optional[Dict[str, str]] = None,
    manual_tie_points: Optional[Dict[str, Sequence[Tuple[float, float]]]] = None,
    linked_groups: Optional[Dict[str, str]] = None,
    max_strain_pct: float = 8.0,
    use_ori_source: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Apply bulk, dynamic, hybrid auto, or manual tie-point depth shifts to curves in ``df``.

    Args:
        df: Input well DataFrame with ``DEPTH``.
        alignment_report: Output from `evaluate_depth_alignment`.
        curves_to_shift: Optional explicit list of curves to shift; defaults to all
            ``OFF_DEPTH`` and ``MINOR`` curves meeting ``min_confidence``.
        mode: Global fallback shift mode:
            - ``'auto'`` / ``'hybrid'``: per-curve bulk + residual dynamic when
              ``variable_drift`` is significant, otherwise bulk constant.
            - ``'bulk'``: constant bulk shift.
            - ``'dynamic'``: two-stage bulk + residual dynamic profile (strain-bounded).
            - ``'tie_points'``: piecewise-linear ``(source_depth, ref_depth)`` knots.
        manual_shifts: Optional ``{curve: shift_in_df_depth_unit}`` constant overrides.
        min_confidence: Minimum alignment confidence required when auto-selecting curves.
        per_curve_modes: Optional ``{curve: mode}`` overrides per curve.
        manual_tie_points: Optional ``{curve: [(src_depth, ref_depth), ...]}`` knots.
        linked_groups: Optional ``{slave_curve: master_curve}`` map so co-recorded
            toolstring curves (e.g. ``NPHI`` -> ``RHOB``) share an identical shift vector.
        max_strain_pct: Maximum allowed stretch/squeeze percentage for dynamic profiles.
        use_ori_source: When True and ``<CURVE>_ORI`` exists in ``df``, resample from
            ``<CURVE>_ORI`` so iterative alignment refinements do not double-interpolate.

    Returns:
        ``(shifted_df, applied_info)`` where ``applied_info[curve]`` summarizes the
        applied shift mode, mean/min/max shift, link target, and any strain warnings.
    """
    out = df.copy()
    if out.empty or "DEPTH" not in out.columns:
        return out, {}

    depth_arr = pd.to_numeric(out["DEPTH"], errors="coerce").to_numpy(dtype=float)
    valid_d = np.isfinite(depth_arr)
    if valid_d.sum() < 2:
        return out, {}

    row_by_curve = {
        str(r["curve"]).upper(): r for r in (alignment_report.get("curves") or [])
    }
    manual_map = {
        str(k).upper(): float(v)
        for k, v in (manual_shifts or {}).items()
        if v is not None
    }
    per_mode_map = {
        str(k).upper(): str(v).strip().lower()
        for k, v in (per_curve_modes or {}).items()
        if v
    }
    tie_map = {
        str(k).upper(): [(float(p[0]), float(p[1])) for p in pts]
        for k, pts in (manual_tie_points or {}).items()
        if pts
    }
    link_map = {
        str(k).upper(): str(v).strip().upper()
        for k, v in (linked_groups or {}).items()
        if v and str(k).strip().upper() != str(v).strip().upper()
    }

    if curves_to_shift is not None:
        selected = [c.strip().upper() for c in curves_to_shift if c and c.strip()]
    elif manual_map or tie_map:
        selected = list(dict.fromkeys(list(manual_map.keys()) + list(tie_map.keys())))
    else:
        selected = [
            r["curve"]
            for r in (alignment_report.get("curves") or [])
            if r.get("status") in ("OFF_DEPTH", "MINOR")
            and float(r.get("confidence", 0.0)) >= min_confidence
        ]

    norm_global_mode = str(mode or "auto").strip().lower()
    if norm_global_mode not in ("auto", "hybrid", "bulk", "dynamic", "tie_points"):
        norm_global_mode = "bulk"

    def _resolve_shift_vec(
        curve_name: str,
    ) -> Tuple[Optional[np.ndarray], str, List[str], int]:
        """Compute shift vector for ``curve_name`` without link indirection."""
        diag = row_by_curve.get(curve_name)
        c_mode = per_mode_map.get(curve_name, norm_global_mode)

        # Explicit manual tie-points take priority when mode is tie_points or provided
        if curve_name in tie_map and (
            c_mode == "tie_points" or curve_name not in manual_map
        ):
            s_vec, analysis = _build_tie_point_shift_profile(
                depth_arr, tie_map[curve_name]
            )
            return (
                s_vec,
                "tie_points",
                list(analysis.get("warnings") or []),
                len(tie_map[curve_name]),
            )

        if curve_name in manual_map:
            return (
                np.full(depth_arr.size, manual_map[curve_name], dtype=float),
                "manual",
                [],
                0,
            )

        if diag is None:
            return None, "none", [], 0

        if c_mode in ("auto", "hybrid"):
            rec = str(diag.get("recommended_mode") or "").lower()
            reliable_cnt = sum(
                1
                for w in (diag.get("windows") or [])
                if float(w.get("confidence", 0.0)) >= 0.40
            )
            use_dyn = (rec == "dynamic") or (
                bool(diag.get("variable_drift")) and reliable_cnt >= 3
            )
            if use_dyn and len(diag.get("windows") or []) >= 2:
                s_vec = _build_monotonic_shift_profile(
                    depth_arr,
                    diag["windows"],
                    fallback_shift=float(diag.get("suggested_shift", 0.0)),
                    max_strain_pct=max_strain_pct,
                )
                return s_vec, "hybrid_dynamic", [], 0
            s_val = float(diag.get("suggested_shift", 0.0))
            return np.full(depth_arr.size, s_val, dtype=float), "hybrid_bulk", [], 0

        if c_mode == "dynamic" and len(diag.get("windows") or []) >= 2:
            s_vec = _build_monotonic_shift_profile(
                depth_arr,
                diag["windows"],
                fallback_shift=float(diag.get("suggested_shift", 0.0)),
                max_strain_pct=max_strain_pct,
            )
            return s_vec, "dynamic", [], 0

        s_val = float(diag.get("suggested_shift", 0.0))
        return np.full(depth_arr.size, s_val, dtype=float), "bulk", [], 0

    computed_vectors: Dict[str, Tuple[np.ndarray, str, List[str], int]] = {}
    applied: Dict[str, Dict[str, Any]] = {}

    # Compute master curves first so linked slave curves reuse exact shift vectors
    masters_needed = [
        link_map[c] for c in selected if c in link_map and link_map[c] not in selected
    ]
    for master in dict.fromkeys(masters_needed + selected):
        if master in link_map:
            continue
        vec, u_mode, warns, n_tp = _resolve_shift_vec(master)
        if vec is not None:
            computed_vectors[master] = (vec, u_mode, warns, n_tp)

    for col in selected:
        if col not in out.columns:
            continue

        # Prefer idempotent resampling from <CURVE>_ORI when present
        src_col = (
            f"{col}_ORI" if (use_ori_source and f"{col}_ORI" in out.columns) else col
        )
        val_arr = pd.to_numeric(out[src_col], errors="coerce").to_numpy(dtype=float)
        valid = valid_d & np.isfinite(val_arr)
        if valid.sum() < 2:
            continue

        linked_to: Optional[str] = None
        if col in link_map and link_map[col] in computed_vectors:
            linked_to = link_map[col]
            shift_vec, base_mode, warns, n_tp = computed_vectors[linked_to]
            used_mode = f"linked:{base_mode}"
        elif col in computed_vectors:
            shift_vec, used_mode, warns, n_tp = computed_vectors[col]
        else:
            vec, used_mode, warns, n_tp = _resolve_shift_vec(col)
            if vec is None:
                continue
            shift_vec = vec

        if np.max(np.abs(shift_vec[valid])) < 1e-6:
            continue

        interp_vals = _resample_shifted_curve(depth_arr, depth_arr, val_arr, shift_vec)
        out[col] = interp_vals

        # Report peak local strain % for transparency
        valid_idx = np.flatnonzero(valid)
        dz_v = np.diff(depth_arr[valid_idx])
        ds_v = np.diff(shift_vec[valid_idx])
        pos_dz = dz_v > 1e-6
        peak_strain_pct = (
            float(np.max(np.abs(ds_v[pos_dz] / dz_v[pos_dz])) * 100.0)
            if np.any(pos_dz)
            else 0.0
        )

        applied[col] = {
            "mode": used_mode,
            "mean_shift": round(float(np.mean(shift_vec[valid])), 4),
            "min_shift": round(float(np.min(shift_vec[valid])), 4),
            "max_shift": round(float(np.max(shift_vec[valid])), 4),
            "max_strain_pct": round(peak_strain_pct, 2),
            "linked_to": linked_to,
            "tie_point_count": n_tp,
            "warnings": warns,
        }

    return out, applied


# ---------------------------------------------------------------------------
# Core Tie-Point Monotonicity & Stretch/Squeeze Strain Validation (Parity w/ TS)
# ---------------------------------------------------------------------------


class DepthInversionError(ValueError):
    """Raised when core-to-log tie-points cross or produce non-monotonic shifted depths."""

    def __init__(self, segments: List[Dict[str, Any]]) -> None:
        self.segments = list(segments)
        msgs = [s["warning"] for s in self.segments if s.get("warning")]
        super().__init__(
            "Core depth shift blocked due to non-monotonic tie-points / depth inversion: "
            + ("; ".join(msgs) if msgs else "dz_log / dz_core <= 0")
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_code": "CORE_DEPTH_INVERSION",
            "segments": self.segments,
            "message": str(self),
        }


# provenance: exempt
def analyze_tie_point_segments(
    tie_points: Sequence[Tuple[float, float]],
    *,
    strain_warn_pct: float = 10.0,
    strain_extreme_pct: float = 12.0,
) -> List[Dict[str, Any]]:
    """Analyze consecutive ``(core_depth, log_depth)`` tie-point segments for stretch and inversions.

    Mirrors ``analyzeTiePointSegments`` in ``coreDepthShift.ts``:
      - ``duplicate_core``: ``|dz_core| < 1e-4`` -> ``severity='bad'``
      - ``inverted``: ``dz_core < -1e-4`` or ``dz_log <= 1e-4`` -> ``severity='bad'``
      - ``|strain_pct| > strain_extreme_pct`` -> ``severity='bad'``
      - ``|strain_pct| > strain_warn_pct`` -> ``severity='warn'``
    """
    pts = [(float(p[0]), float(p[1])) for p in (tie_points or [])]
    if len(pts) < 2:
        return []

    out: List[Dict[str, Any]] = []
    for i in range(len(pts) - 1):
        c0, l0 = pts[i]
        c1, l1 = pts[i + 1]
        core_span = c1 - c0
        log_span = l1 - l0
        duplicate_core = abs(core_span) < 1e-4
        inverted = core_span < -1e-4 or log_span <= 1e-4

        stretch_factor: Optional[float] = None
        stretch_pct: Optional[float] = None
        if not duplicate_core and core_span > 1e-4:
            stretch_factor = log_span / core_span
            stretch_pct = (stretch_factor - 1.0) * 100.0

        severity = "ok"
        warning: Optional[str] = None
        if duplicate_core:
            severity = "bad"
            warning = f"Tie #{i + 1} and #{i + 2} have identical core depth ({c0:.3f})."
        elif core_span < -1e-4:
            severity = "bad"
            warning = f"Tie #{i + 2} core depth ({c1:.3f}) is shallower than #{i + 1} ({c0:.3f})."
        elif inverted:
            severity = "bad"
            warning = (
                f"Depth inversion between Tie #{i + 1} and #{i + 2} "
                f"(log depth changes from {l0:.3f} to {l1:.3f})."
            )
        elif stretch_pct is not None and abs(stretch_pct) > strain_extreme_pct:
            severity = "bad"
            warning = (
                f"Extreme stretch ({stretch_pct:+.1f}%) between Tie #{i + 1} and #{i + 2} "
                "— check for missing core recovery or barrel break."
            )
        elif stretch_pct is not None and abs(stretch_pct) > strain_warn_pct:
            severity = "warn"
            warning = f"Elevated stretch ({stretch_pct:+.1f}%) between Tie #{i + 1} and #{i + 2}."

        out.append(
            {
                "from_idx": i,
                "to_idx": i + 1,
                "core_span": core_span,
                "log_span": log_span,
                "stretch_factor": stretch_factor,
                "stretch_pct": stretch_pct,
                "inverted": inverted,
                "duplicate_core": duplicate_core,
                "severity": severity,
                "warning": warning,
            }
        )
    return out


# provenance: exempt
def validate_core_tie_points(
    tie_points: Sequence[Tuple[float, float]],
    *,
    strain_warn_pct: float = 10.0,
    strain_extreme_pct: float = 12.0,
    allow_inversion: bool = False,
) -> Dict[str, Any]:
    """Sort tie-points by core depth, validate monotonicity, and return strain diagnostics.

    Raises :class:`DepthInversionError` when any segment inverts core sample order
    (``dz_log <= 0``) or has duplicate core depths, unless ``allow_inversion=True``.
    """
    sorted_pts = sorted(
        [(float(p[0]), float(p[1])) for p in (tie_points or [])],
        key=lambda pair: pair[0],
    )
    segments = analyze_tie_point_segments(
        sorted_pts,
        strain_warn_pct=strain_warn_pct,
        strain_extreme_pct=strain_extreme_pct,
    )
    inverted_segs = [s for s in segments if s["inverted"] or s["duplicate_core"]]
    if inverted_segs and not allow_inversion:
        raise DepthInversionError(inverted_segs)

    warnings = [
        s["warning"]
        for s in segments
        if s.get("warning") and not s["inverted"] and not s["duplicate_core"]
    ]
    return {
        "tie_points": sorted_pts,
        "segments": segments,
        "warnings": warnings,
        "has_strain_warning": bool(warnings),
        "has_inversion": bool(inverted_segs),
    }
