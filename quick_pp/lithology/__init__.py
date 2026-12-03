"""Core lithology helper functions (GR/SP shale volume and synthetic spectral CGR)."""

import statistics

import numpy as np
from scipy.signal import detrend

from quick_pp import logger
from quick_pp.utils import minmax_scale


def shale_volume_larinov_tertiary(igr):
    """Compute shale volume from gamma ray index using Larinov's Tertiary rock formula.

    Args:
        igr (np.ndarray or float): Normalized gamma ray index in ``[0, 1]``.

    Returns:
        np.ndarray or float: Shale volume fraction in ``[0, 1]``.
    """
    logger.debug("Calculating shale volume using Larinov's method for tertiary rocks")
    vshale = 0.083 * (2 ** (3.7 * igr) - 1)
    logger.debug(
        f"Tertiary shale volume range: {vshale.min():.3f} - {vshale.max():.3f}"
    )
    return vshale


def shale_volume_larinov_older(igr):
    """Compute shale volume from gamma ray index using Larinov's older rock formula.

    Args:
        igr (np.ndarray or float): Normalized gamma ray index in ``[0, 1]``.

    Returns:
        np.ndarray or float: Shale volume fraction in ``[0, 1]``.
    """
    logger.debug("Calculating shale volume using Larinov's method for older rocks")
    vshale = 0.33 * (2 ** (2 * igr) - 1)
    logger.debug(
        f"Older rocks shale volume range: {vshale.min():.3f} - {vshale.max():.3f}"
    )
    return vshale


def shale_volume_steiber(igr):
    """Compute shale volume from gamma ray index using Steiber's (1970) correlation.

    Args:
        igr (np.ndarray or float): Normalized gamma ray index in ``[0, 1]``.

    Returns:
        np.ndarray or float: Shale volume fraction in ``[0, 1]``.
    """
    logger.debug("Calculating shale volume using Steiber's method")
    vshale = igr / (3 - 2 * igr)
    logger.debug(f"Steiber shale volume range: {vshale.min():.3f} - {vshale.max():.3f}")
    return vshale


def gr_index(gr):
    """Compute detrended and min-max normalized gamma ray index.

    Args:
        gr (np.ndarray or float): Gamma ray log in API units.

    Returns:
        np.ndarray: Normalized gamma ray index in ``[0, 1]``.
    """
    logger.debug("Computing gamma ray index with detrending and normalization")
    gr = np.where(np.isnan(gr), np.min(gr), gr)
    dtr_gr = detrend(gr, axis=0) + statistics.mean(gr)
    igr = minmax_scale(dtr_gr.reshape(-1, 1))
    logger.debug(f"Gamma ray index range: {igr.min():.3f} - {igr.max():.3f}")
    return igr


def spectral_cgr(thorium, potassium, thorium_coefficient, potassium_coefficient):
    """Calculate an estimated uranium-free gamma response (CGR) from Th and K logs.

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

    Computes:
    ``Vsh_SP = clip((SP - SP_clean) / (SP_shale - SP_clean), 0, 1)``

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
