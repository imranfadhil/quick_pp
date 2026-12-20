"""Core lithology helper functions (GR/SP shale volume, nonlinear transforms, baselines, and synthetic spectral CGR)."""

from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import detrend

from quick_pp import logger
from quick_pp.utils import minmax_scale

VSH_GR_TRANSFORM_ALIASES: Mapping[str, str] = {
    "linear": "linear",
    "igr": "linear",
    "larionov_tertiary": "larionov_tertiary",
    "larinov_tertiary": "larionov_tertiary",
    "tertiary": "larionov_tertiary",
    "larionov_young": "larionov_tertiary",
    "larionov_older": "larionov_older",
    "larinov_older": "larionov_older",
    "older": "larionov_older",
    "clavier": "clavier",
    "steiber": "steiber",
    "stieber": "steiber",
    "density_ratio": "density_ratio",
    "mass_volume": "density_ratio",
}


def normalize_vsh_gr_transform(method: Optional[str]) -> str:
    """Normalize a Vsh-from-GR transform name to its canonical key."""
    key = (method or "linear").strip().lower().replace("-", "_").replace(" ", "_")
    canonical = VSH_GR_TRANSFORM_ALIASES.get(key)
    if canonical is None:
        raise ValueError(
            f"Unsupported Vshale GR transform '{method}'. "
            "Choose from: linear, larionov_tertiary, larionov_older, clavier, steiber, density_ratio."
        )
    return canonical


def shale_volume_larinov_tertiary(igr):
    """Compute shale volume from gamma ray index using Larionov's (1969) Tertiary/young rock formula.

    $$
    V_{sh}=0.083\\left(2^{3.7I_{GR}}-1\\right)
    $$

    Args:
        igr (np.ndarray or float): Normalized gamma ray index in ``[0, 1]``.

    Returns:
        np.ndarray or float: Shale volume fraction in ``[0, 1]``.

    References:
        Larionov (1969), Tertiary/young-rock gamma-ray transform.
    """
    logger.debug("Calculating shale volume using Larionov's method for tertiary rocks")
    is_scalar = np.ndim(igr) == 0
    igr_arr = np.clip(np.asarray(igr, dtype=float), 0.0, 1.0)
    vshale = np.clip(0.083 * (2.0 ** (3.7 * igr_arr) - 1.0), 0.0, 1.0)
    if is_scalar:
        return float(vshale)
    return vshale


def shale_volume_larinov_older(igr):
    """Compute shale volume from gamma ray index using Larionov's (1969) older/consolidated rock formula.

    $$
    V_{sh}=0.33\\left(2^{2I_{GR}}-1\\right)
    $$

    Args:
        igr (np.ndarray or float): Normalized gamma ray index in ``[0, 1]``.

    Returns:
        np.ndarray or float: Shale volume fraction in ``[0, 1]``.

    References:
        Larionov (1969), older/consolidated-rock gamma-ray transform.
    """
    logger.debug("Calculating shale volume using Larionov's method for older rocks")
    is_scalar = np.ndim(igr) == 0
    igr_arr = np.clip(np.asarray(igr, dtype=float), 0.0, 1.0)
    vshale = np.clip(0.33 * (2.0 ** (2.0 * igr_arr) - 1.0), 0.0, 1.0)
    if is_scalar:
        return float(vshale)
    return vshale


def shale_volume_clavier(igr):
    """Compute shale volume from gamma ray index using Clavier's (1971) empirical correlation.

    $$
    V_{sh}=1.7-\\sqrt{3.38-(I_{GR}+0.7)^2}
    $$

    Args:
        igr (np.ndarray or float): Normalized gamma ray index in ``[0, 1]``.

    Returns:
        np.ndarray or float: Shale volume fraction in ``[0, 1]``.

    References:
        Clavier (1971), empirical gamma-ray transform.
    """
    logger.debug("Calculating shale volume using Clavier's (1971) method")
    is_scalar = np.ndim(igr) == 0
    igr_arr = np.clip(np.asarray(igr, dtype=float), 0.0, 1.0)
    radicand = np.maximum(0.0, 3.38 - (igr_arr + 0.7) ** 2)
    vshale = np.clip(1.7 - np.sqrt(radicand), 0.0, 1.0)
    if is_scalar:
        return float(vshale)
    return vshale


def shale_volume_steiber(igr):
    """Compute shale volume from gamma ray index using Steiber's (1970) correlation.

    $$
    V_{sh}=\\frac{I_{GR}}{3-2I_{GR}}
    $$

    Args:
        igr (np.ndarray or float): Normalized gamma ray index in ``[0, 1]``.

    Returns:
        np.ndarray or float: Shale volume fraction in ``[0, 1]``.

    References:
        Steiber (1970), empirical gamma-ray transform.
    """
    logger.debug("Calculating shale volume using Steiber's method")
    is_scalar = np.ndim(igr) == 0
    igr_arr = np.clip(np.asarray(igr, dtype=float), 0.0, 1.0)
    vshale = np.clip(igr_arr / (3.0 - 2.0 * igr_arr), 0.0, 1.0)
    if is_scalar:
        return float(vshale)
    return vshale


def shale_volume_density_ratio(igr, rhob=None, rho_shale: float = 2.65):
    """Compute mass-to-volume density-corrected shale volume from gamma ray index.

    The implementation applies the correction

    $$
    V_{sh}=\\operatorname{clip}\\!\\left(
    I_{GR}\\frac{\\rho_b}{\\rho_{sh}},0,1\\right).
    $$

    Gamma ray response is mass-weighted rather than volume-weighted; multiplying
    $I_{GR}$ by $\\rho_b/\\rho_{sh}$ approximates density contrast between porous
    clean sand and denser shale. Falls back to linear ``IGR`` wherever ``RHOB``
    is missing or non-positive.

    Args:
        igr (np.ndarray or float): Normalized gamma ray index in ``[0, 1]``.
        rhob (np.ndarray or float, optional): Bulk density log in g/cc.
        rho_shale (float, optional): Reference shale bulk density in g/cc. Defaults to 2.65.

    Returns:
        np.ndarray or float: Shale volume fraction in ``[0, 1]``.
    """
    is_scalar = np.ndim(igr) == 0 and (rhob is None or np.ndim(rhob) == 0)
    igr_arr = np.clip(np.asarray(igr, dtype=float), 0.0, 1.0)
    if rhob is None or not np.isfinite(rho_shale) or rho_shale <= 0:
        return float(igr_arr) if is_scalar else igr_arr.copy()
    rhob_arr = np.asarray(rhob, dtype=float)
    ratio = np.where(
        np.isfinite(rhob_arr) & (rhob_arr > 0.5),
        rhob_arr / float(rho_shale),
        1.0,
    )
    vshale = np.clip(igr_arr * ratio, 0.0, 1.0)
    vshale = np.where(np.isfinite(igr_arr), vshale, np.nan)
    if is_scalar:
        return float(vshale)
    return vshale


def apply_vsh_gr_transform(
    igr,
    method: str = "linear",
    rhob=None,
    rho_shale: float = 2.65,
):
    """Apply a linear or nonlinear Vshale-from-GR transform to a normalized GR index.

    Preserves ``NaN`` entries and clips finite outputs to ``[0, 1]``.

    Args:
        igr (np.ndarray or float): Normalized gamma ray index in ``[0, 1]``.
        method (str): Transform key — one of ``'linear'``, ``'larionov_tertiary'``,
            ``'larionov_older'``, ``'clavier'``, ``'steiber'``, or ``'density_ratio'``.
        rhob (np.ndarray or float, optional): Bulk density log (g/cc), used only for
            ``method='density_ratio'``.
        rho_shale (float, optional): Shale bulk density (g/cc) for ``'density_ratio'``.

    Returns:
        np.ndarray or float: Transformed shale volume in ``[0, 1]``.
    """
    canonical = normalize_vsh_gr_transform(method)
    is_scalar = np.ndim(igr) == 0
    igr_arr = np.asarray(igr, dtype=float)
    valid = np.isfinite(igr_arr)
    clipped = np.where(valid, np.clip(igr_arr, 0.0, 1.0), np.nan)

    if canonical == "linear":
        out = clipped
    elif canonical == "larionov_tertiary":
        out = np.where(valid, shale_volume_larinov_tertiary(clipped), np.nan)
    elif canonical == "larionov_older":
        out = np.where(valid, shale_volume_larinov_older(clipped), np.nan)
    elif canonical == "clavier":
        out = np.where(valid, shale_volume_clavier(clipped), np.nan)
    elif canonical == "steiber":
        out = np.where(valid, shale_volume_steiber(clipped), np.nan)
    elif canonical == "density_ratio":
        out = np.where(
            valid,
            shale_volume_density_ratio(clipped, rhob=rhob, rho_shale=rho_shale),
            np.nan,
        )
    else:  # pragma: no cover - guarded by normalize_vsh_gr_transform
        out = clipped

    if is_scalar:
        return float(out)
    return out


def _extract_interval_attr(interval: Any, key: str, default: Any = None) -> Any:
    if isinstance(interval, Mapping):
        return interval.get(key, default)
    return getattr(interval, key, default)


def compute_vsh_gr_baselines(
    depth: Sequence[float],
    *,
    gr_clean: Optional[float] = None,
    gr_shale: Optional[float] = None,
    gr_clean_bottom: Optional[float] = None,
    gr_shale_bottom: Optional[float] = None,
    baseline_mode: str = "constant",
    intervals: Optional[Sequence[Any]] = None,
    depth_basis: str = "md",
    tvd: Optional[Sequence[float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate depth-dependent ``GR_clean(z)``, ``GR_shale(z)``, and per-sample transform names.

    Supports three modes:
    - ``'constant'``: uniform scalar ``gr_clean`` and ``gr_shale``.
    - ``'top_bottom'``: linear trend from ``(gr_clean, gr_shale)`` at the top of the
      depth array to ``(gr_clean_bottom, gr_shale_bottom)`` at the bottom, interpolated
      along MD or TVD (when ``depth_basis='tvd'`` and finite TVD is supplied).
    - ``'intervals'``: piecewise depth intervals, each with independent top/bottom
      ``gr_clean`` and ``gr_shale`` endpoints (supporting both continuous knots and
      step discontinuities across unconformities or casing shoes) plus optional
      per-interval transform override.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]:
            ``(gr_clean_line, gr_shale_line, interval_transforms)`` where
            ``interval_transforms`` is an object array of optional transform names
            (``None`` means use the global transform).
    """
    md_arr = np.asarray(depth, dtype=float).ravel()
    n = md_arr.shape[0]
    clean_line = np.full(n, np.nan, dtype=float)
    shale_line = np.full(n, np.nan, dtype=float)
    transforms = np.full(n, None, dtype=object)
    if n == 0:
        return clean_line, shale_line, transforms

    mode = (baseline_mode or "constant").strip().lower()
    basis = (depth_basis or "md").strip().lower()

    tvd_arr: Optional[np.ndarray] = None
    if basis == "tvd" and tvd is not None:
        cand = np.asarray(tvd, dtype=float).ravel()
        if cand.shape[0] == n and np.isfinite(cand).any():
            tvd_arr = cand
    interp_coord = tvd_arr if tvd_arr is not None else md_arr

    if mode == "intervals" and intervals:
        parsed = []
        for iv in intervals:
            top = _extract_interval_attr(iv, "top_depth")
            bot = _extract_interval_attr(iv, "bottom_depth")
            c_top = _extract_interval_attr(iv, "gr_clean_top", gr_clean)
            c_bot = _extract_interval_attr(iv, "gr_clean_bottom", c_top)
            s_top = _extract_interval_attr(iv, "gr_shale_top", gr_shale)
            s_bot = _extract_interval_attr(iv, "gr_shale_bottom", s_top)
            tr = _extract_interval_attr(iv, "transform", None)
            if top is None or bot is None or c_top is None or s_top is None:
                continue
            top_f = float(top)
            bot_f = float(bot)
            if not (np.isfinite(top_f) and np.isfinite(bot_f)):
                continue
            if bot_f < top_f:
                top_f, bot_f = bot_f, top_f
                c_top, c_bot = c_bot, c_top
                s_top, s_bot = s_bot, s_top
            parsed.append(
                {
                    "top": top_f,
                    "bot": bot_f,
                    "c_top": float(c_top),
                    "c_bot": float(c_bot if c_bot is not None else c_top),
                    "s_top": float(s_top),
                    "s_bot": float(s_bot if s_bot is not None else s_top),
                    "transform": normalize_vsh_gr_transform(tr) if tr else None,
                }
            )
        parsed.sort(key=lambda item: (item["top"], item["bot"]))

        if parsed:
            for idx_iv, iv in enumerate(parsed):
                if idx_iv < len(parsed) - 1:
                    mask = (
                        np.isfinite(md_arr)
                        & (md_arr >= iv["top"])
                        & (md_arr < iv["bot"])
                    )
                else:
                    mask = (
                        np.isfinite(md_arr)
                        & (md_arr >= iv["top"])
                        & (md_arr <= iv["bot"])
                    )
                if not np.any(mask):
                    continue
                if tvd_arr is not None and np.isfinite(tvd_arr[mask]).any():
                    z_vals = tvd_arr[mask]
                    z0 = float(np.nanmin(z_vals))
                    z1 = float(np.nanmax(z_vals))
                    denom = z1 - z0
                    frac = (
                        np.clip((z_vals - z0) / denom, 0.0, 1.0)
                        if denom > 1e-9
                        else np.zeros_like(z_vals)
                    )
                    frac = np.where(np.isfinite(frac), frac, 0.0)
                else:
                    denom = iv["bot"] - iv["top"]
                    frac = (
                        np.clip((md_arr[mask] - iv["top"]) / denom, 0.0, 1.0)
                        if denom > 1e-9
                        else np.zeros(int(np.sum(mask)), dtype=float)
                    )
                clean_line[mask] = iv["c_top"] + frac * (iv["c_bot"] - iv["c_top"])
                shale_line[mask] = iv["s_top"] + frac * (iv["s_bot"] - iv["s_top"])
                if iv["transform"] is not None:
                    transforms[mask] = iv["transform"]

            # Fill rows outside/between intervals with nearest boundary endpoint
            # (or global fallback if provided and no boundary applies)
            unassigned = np.isfinite(md_arr) & ~np.isfinite(clean_line)
            if np.any(unassigned):
                first_iv = parsed[0]
                last_iv = parsed[-1]
                above = unassigned & (md_arr < first_iv["top"])
                below = unassigned & (md_arr > last_iv["bot"])
                if np.any(above):
                    clean_line[above] = first_iv["c_top"]
                    shale_line[above] = first_iv["s_top"]
                    if first_iv["transform"] is not None:
                        transforms[above] = first_iv["transform"]
                if np.any(below):
                    clean_line[below] = last_iv["c_bot"]
                    shale_line[below] = last_iv["s_bot"]
                    if last_iv["transform"] is not None:
                        transforms[below] = last_iv["transform"]
                # Gaps between non-adjacent intervals: linearly bridge between adjacent endpoints
                still_gap = np.isfinite(md_arr) & ~np.isfinite(clean_line)
                if np.any(still_gap):
                    for left_iv, right_iv in zip(parsed[:-1], parsed[1:], strict=False):
                        gap_mask = (
                            still_gap
                            & (md_arr >= left_iv["bot"])
                            & (md_arr <= right_iv["top"])
                        )
                        if not np.any(gap_mask):
                            continue
                        span = right_iv["top"] - left_iv["bot"]
                        frac = (
                            np.clip(
                                (md_arr[gap_mask] - left_iv["bot"]) / span, 0.0, 1.0
                            )
                            if span > 1e-9
                            else np.zeros(int(np.sum(gap_mask)), dtype=float)
                        )
                        clean_line[gap_mask] = left_iv["c_bot"] + frac * (
                            right_iv["c_top"] - left_iv["c_bot"]
                        )
                        shale_line[gap_mask] = left_iv["s_bot"] + frac * (
                            right_iv["s_top"] - left_iv["s_bot"]
                        )
            return clean_line, shale_line, transforms

    if gr_clean is None or gr_shale is None:
        return clean_line, shale_line, transforms

    c_top = float(gr_clean)
    s_top = float(gr_shale)

    if mode == "top_bottom":
        c_bot = float(gr_clean_bottom) if gr_clean_bottom is not None else c_top
        s_bot = float(gr_shale_bottom) if gr_shale_bottom is not None else s_top
        finite_z = np.isfinite(interp_coord)
        if np.any(finite_z):
            z0 = float(np.nanmin(interp_coord[finite_z]))
            z1 = float(np.nanmax(interp_coord[finite_z]))
            denom = z1 - z0
            if denom > 1e-9:
                frac = np.where(
                    finite_z,
                    np.clip((interp_coord - z0) / denom, 0.0, 1.0),
                    0.0,
                )
            else:
                frac = np.zeros(n, dtype=float)
            clean_line[:] = c_top + frac * (c_bot - c_top)
            shale_line[:] = s_top + frac * (s_bot - s_top)
            return clean_line, shale_line, transforms

    clean_line[:] = c_top
    shale_line[:] = s_top
    return clean_line, shale_line, transforms


def gr_index(
    gr,
    p_low: Optional[float] = None,
    p_high: Optional[float] = None,
    detrend_signal: bool = True,
):
    """Compute normalized gamma ray index in ``[0, 1]`` while preserving ``NaN`` entries.

    With selected lower and upper endpoints, the normalized index is

    $$
    I_{GR}=\\operatorname{clip}\\!\\left(
    \\frac{GR-GR_{low}}{GR_{high}-GR_{low}},0,1\\right).
    $$

    If percentile endpoints are omitted, the function instead min-max scales
    the optionally detrended finite samples.

    Args:
        gr (np.ndarray or float): Gamma ray log in API units.
        p_low (float, optional): Lower percentile (e.g. ``5.0``) for robust endpoint
            scaling. When omitted, uses min-max scaling.
        p_high (float, optional): Upper percentile (e.g. ``95.0``) for robust endpoint
            scaling. When omitted, uses min-max scaling.
        detrend_signal (bool, optional): Apply linear detrending when percentile bounds
            are not specified. Defaults to True for backward compatibility.

    Returns:
        np.ndarray: Normalized gamma ray index in ``[0, 1]`` (with ``NaN`` preserved).
    """
    logger.debug("Computing gamma ray index with NaN-safe normalization")
    gr_arr = np.asarray(gr, dtype=float)
    orig_shape = gr_arr.shape
    flat = gr_arr.ravel()
    valid = np.isfinite(flat)
    out = np.full(flat.shape, np.nan, dtype=float)
    if not np.any(valid):
        return out.reshape(orig_shape)

    work = flat[valid].astype(float, copy=True)
    if p_low is not None and p_high is not None:
        lo = float(np.percentile(work, p_low))
        hi = float(np.percentile(work, p_high))
        span = hi - lo
        if not np.isfinite(span) or abs(span) <= 1e-9:
            out[valid] = 0.0
        else:
            out[valid] = np.clip((work - lo) / span, 0.0, 1.0)
    else:
        if detrend_signal and work.size >= 2:
            work = np.asarray(detrend(work, axis=0), dtype=float) + float(np.mean(work))
        scaled = np.asarray(
            minmax_scale(np.asarray(work, dtype=float).reshape(-1, 1)), dtype=float
        ).ravel()
        out[valid] = np.clip(scaled, 0.0, 1.0)

    logger.debug(f"Gamma ray index range: {np.nanmin(out):.3f} - {np.nanmax(out):.3f}")
    if orig_shape == ():
        return float(out[0])
    return out.reshape(orig_shape)


def spectral_cgr(thorium, potassium, thorium_coefficient, potassium_coefficient):
    """Calculate an estimated uranium-free gamma response (CGR) from Th and K logs.

    $$
    CGR_{syn}=c_{Th}\\,Th+c_K\\,K
    $$

    Coefficients are calibration inputs for the project's synthetic response,
    not universal constants.

    Args:
        thorium (array-like): Thorium concentration in ppm.
        potassium (array-like): Potassium concentration in weight percent (%).
        thorium_coefficient (float): Calibration factor for thorium (gAPI/ppm).
        potassium_coefficient (float): Calibration factor for potassium (gAPI/%).

    Returns:
        np.ndarray: Synthetic uranium-free gamma ray (`CGR_SYN`) in gAPI, with NaN for invalid inputs.
    """
    th = np.asarray(thorium, dtype=float)
    k = np.asarray(potassium, dtype=float)
    if not (
        np.isfinite(thorium_coefficient)
        and np.isfinite(potassium_coefficient)
        and thorium_coefficient > 0
        and potassium_coefficient > 0
    ):
        raise ValueError("CGR coefficients must be finite and positive")
    valid = np.isfinite(th) & np.isfinite(k) & (th >= 0) & (k >= 0)
    return np.where(valid, th * thorium_coefficient + k * potassium_coefficient, np.nan)


def shale_volume_sp(
    sp,
    sp_clean=None,
    sp_shale=None,
    detrend_baseline: bool = False,
    depth=None,
    polarity: str = "normal",
):
    """Estimate linear shale volume (Vsh) from a Spontaneous Potential (SP) curve.

    Computes

    $$
    V_{sh,SP}=\\operatorname{clip}\\!\\left(
    \\frac{SP-SP_{clean}}{SP_{shale}-SP_{clean}},0,1\\right).
    $$

    Handles both normal SP polarity (``SP_clean < SP_shale``, typical WBM with
    ``Rmf > Rw``) and reversed SP polarity (``SP_clean > SP_shale``, salt mud
    with ``Rmf < Rw``). Useful as a fallback in legacy wells lacking GR or in
    radioactive/arkosic sands without spectral GR.

    Args:
        sp (array-like): SP curve in millivolts (mV).
        sp_clean (float, optional): Clean-sand SP endpoint (SSP) in mV. If omitted,
            auto-estimated from the 5th percentile (normal polarity) or 95th percentile
            (reversed polarity) of valid SP samples.
        sp_shale (float, optional): Shale baseline SP endpoint in mV. If omitted,
            defaults to ``0.0`` when ``detrend_baseline=True``, otherwise estimated
            from the 95th percentile (normal) or 5th percentile (reversed).
        detrend_baseline (bool, optional): If True, applies
            `quick_pp.qaqc.sp_baseline_shift` before computing Vsh so depth
            drift is removed. Defaults to False.
        depth (array-like, optional): Depth array passed to ``sp_baseline_shift``
            when ``detrend_baseline=True``.
        polarity (str, optional): ``'normal'`` or ``'reversed'``. Defaults to ``'normal'``.

    Returns:
        np.ndarray: Shale volume fraction clipped to ``[0, 1]`` (NaN where input is NaN).
    """
    sp_arr = np.asarray(sp, dtype=float)
    orig_shape = sp_arr.shape
    flat = sp_arr.ravel()
    valid = np.isfinite(flat)
    out = np.full(flat.shape, np.nan, dtype=float)
    if not np.any(valid):
        return out.reshape(orig_shape)

    polarity_l = (polarity or "normal").strip().lower()
    if polarity_l not in ("normal", "reversed"):
        raise ValueError(
            f"Unsupported polarity '{polarity}'. Choose from 'normal' or 'reversed'."
        )

    work = flat
    if detrend_baseline:
        from quick_pp.qaqc import sp_baseline_shift

        work, _ = sp_baseline_shift(
            flat, depth=depth, method="linear", polarity=polarity_l
        )

    work_valid = work[valid]
    if sp_shale is None:
        shale_val = (
            0.0
            if detrend_baseline
            else float(
                np.percentile(work_valid, 95.0 if polarity_l == "normal" else 5.0)
            )
        )
    else:
        shale_val = float(sp_shale)

    if sp_clean is None:
        clean_val = float(
            np.percentile(work_valid, 5.0 if polarity_l == "normal" else 95.0)
        )
    else:
        clean_val = float(sp_clean)

    denom = shale_val - clean_val
    if not np.isfinite(denom) or abs(denom) <= 1e-6:
        logger.warning(
            "SP clean and shale endpoints are identical or invalid; returning NaN Vsh_SP."
        )
        return out.reshape(orig_shape)

    out[valid] = np.clip((work_valid - clean_val) / denom, 0.0, 1.0)
    return out.reshape(orig_shape)
