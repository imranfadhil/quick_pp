"""Log quality control (QA/QC), environmental corrections, and curve reconstruction.

Provides out-of-range handling, borehole washout flagging, neutron-density
environmental corrections, curve normalization, and machine-learning / multi-well
synthetic curve reconstruction.
"""

from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quick_pp import logger
from quick_pp.config import Config
from quick_pp.fluid_type import (
    brine_apparent_density,
    hydrocarbon_apparent_density,
)
from quick_pp.ressum import calc_reservoir_summary, flag_interval
from quick_pp.rock_type import estimate_vsh_gr
from quick_pp.utils import length_a_b, line_intersection, nd_triangle_coords

plt.style.use("seaborn-v0_8-paper")


def handle_outer_limit(data, fill=False):
    """Replace values outside of predefined min/max limits with NaN or the limit value.

    This function iterates through the columns of a DataFrame and, for each column
    defined in `Config.VARS` with 'min' or 'max' limits, it replaces out-of-range
    values.

    Args:
        data (pd.DataFrame): The input DataFrame with log data to be processed.
        fill (bool, optional): If True, replaces out-of-range values with the min/max limit.
                               If False, replaces them with NaN. Defaults to False.

    Returns:
        pd.DataFrame: The DataFrame with out-of-range values handled.
    """
    data = data.copy()
    for var, var_dict in Config.VARS.items():
        if ("min" in var_dict.keys()) or ("max" in var_dict.keys()):
            if var in data.columns:
                if not fill:
                    data.loc[:, var] = np.where(
                        data[var] < var_dict["min"], np.nan, data[var]
                    )
                    data.loc[:, var] = np.where(
                        data[var] > var_dict["max"], np.nan, data[var]
                    )
                else:
                    data.loc[:, var] = np.where(
                        data[var] < var_dict["min"], var_dict["min"], data[var]
                    )
                    data.loc[:, var] = np.where(
                        data[var] > var_dict["max"], var_dict["max"], data[var]
                    )
    return data


BADHOLE_REASON_BITS = {
    "CALI": 1,
    "DRHO": 2,
    "BOUNDS": 4,
    "RUGOSITY": 8,
    "RHOB_DTC": 16,
    "OVALITY": 32,
    "CORROBORATED": 64,
    "DILATED": 128,
}

_STANDARD_BIT_SIZES = (
    4.75,
    5.875,
    6.0,
    6.125,
    6.5,
    6.75,
    7.875,
    8.5,
    8.75,
    9.5,
    9.875,
    10.625,
    12.25,
    14.75,
    16.0,
    17.5,
    20.0,
    26.0,
)

_DUAL_CALIPER_PAIRS = (
    ("CAL1", "CAL2"),
    ("C1", "C2"),
    ("CALX", "CALY"),
    ("C13", "C24"),
    ("CALI1", "CALI2"),
    ("HCAL1", "HCAL2"),
)


def _find_dual_caliper_pair(df: pd.DataFrame) -> tuple[str, str] | None:
    """Return the first present dual-axis caliper column pair, or None."""
    cols = set(df.columns)
    for c1, c2 in _DUAL_CALIPER_PAIRS:
        if c1 in cols and c2 in cols:
            return c1, c2
    return None


def _suppress_short_runs(mask: np.ndarray, min_run: int) -> np.ndarray:
    """Zero out contiguous True runs shorter than ``min_run`` samples."""
    m = np.asarray(mask, dtype=bool).copy()
    k = max(1, int(min_run))
    if k <= 1 or m.size == 0 or not np.any(m):
        return m
    n = m.size
    i = 0
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            if (j - i + 1) < k:
                m[i : j + 1] = False
            i = j + 1
        else:
            i += 1
    return m


def _compute_rhob_dtc_consistency(
    well_df: pd.DataFrame,
    prelim_badhole: np.ndarray,
    coal_mask: np.ndarray,
    *,
    rhob_dtc_threshold: float = 0.15,
    gas_guard: bool = True,
    salt_guard: bool = True,
    min_run: int = 2,
    cali_dcali: np.ndarray | None = None,
    drho_arr: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Evaluate Sonic-Density (RHOB vs DTC) washout consistency on a single well.

    Fits a robust Huber-IRLS relationship between ``RHOB`` and compressional slowness
    ``DTC`` (plus ``GR`` when available) on preliminary in-gauge samples, falling back
    to standard Gardner (``0.23 * Vp^0.25``) when fewer than 15 calibration points exist.
    Only one-sided density drops (``RHOB_DTC_PRED - RHOB_smooth > rhob_dtc_threshold``)
    are flagged so dense carbonates/evaporites/tight streaks are never falsely flagged.

    Returns:
        ``(flag, soft_flag, rhob_pred, rhob_resid, meta)``
    """
    n = len(well_df)
    flag = np.zeros(n, dtype=bool)
    soft_flag = np.zeros(n, dtype=bool)
    pred_out = np.full(n, np.nan, dtype=float)
    resid_out = np.full(n, np.nan, dtype=float)
    meta: dict = {
        "evaluated": False,
        "sonic_col": None,
        "calibrated": False,
        "used_gr": False,
        "train_count": 0,
        "cycle_skip_count": 0,
        "gas_protected": 0,
        "salt_protected": 0,
    }

    if n == 0 or "RHOB" not in well_df.columns:
        return flag, soft_flag, pred_out, resid_out, meta

    dtc_col = next(
        (c for c in ("DTC", "DT", "DTCO", "AC") if c in well_df.columns), None
    )
    if dtc_col is None:
        return flag, soft_flag, pred_out, resid_out, meta

    rhob = pd.to_numeric(well_df["RHOB"], errors="coerce").to_numpy(dtype=float)
    dtc_raw = pd.to_numeric(well_df[dtc_col], errors="coerce").to_numpy(dtype=float)
    dtc_usft, _, _ = _normalize_sonic_usft(dtc_raw, is_shear=False, dt_unit="auto")
    if dtc_usft is None:
        return flag, soft_flag, pred_out, resid_out, meta

    dtc_bounds = np.isfinite(dtc_usft) & (dtc_usft >= 40.0) & (dtc_usft <= 180.0)
    if not np.any(dtc_bounds):
        return flag, soft_flag, pred_out, resid_out, meta

    meta["sonic_col"] = dtc_col
    cs_mask = _detect_dtc_cycle_skip_usft(dtc_usft, rhob=rhob, washout=prelim_badhole)
    meta["cycle_skip_count"] = int(np.sum(cs_mask & dtc_bounds))
    dtc_valid = dtc_bounds & (~cs_mask)
    if not np.any(dtc_valid):
        return flag, soft_flag, pred_out, resid_out, meta

    vp_ft_s = np.where(dtc_valid, 1e6 / np.clip(dtc_usft, 40.0, 180.0), np.nan)
    log_vp = np.where(dtc_valid, np.log(vp_ft_s), np.nan)

    # Lightly resolution-match RHOB (~1-1.5 ft) toward DTC (~2-3 ft) for residual comparison
    rhob_s = pd.Series(rhob)
    rhob_smooth = (
        rhob_s.rolling(window=3, center=True, min_periods=1)
        .mean()
        .to_numpy(dtype=float)
    )
    rhob_cmp = np.where(np.isfinite(rhob), rhob_smooth, np.nan)

    gr_arr = (
        pd.to_numeric(well_df["GR"], errors="coerce").to_numpy(dtype=float)
        if "GR" in well_df.columns
        else None
    )

    # Pre-identify halite/salt and clean gas-crossover masks so they neither bias
    # calibration nor trigger false washout flags.
    salt_mask = np.zeros(n, dtype=bool)
    if salt_guard:
        salt_mask = (
            np.isfinite(rhob)
            & (rhob >= 1.98)
            & (rhob <= 2.12)
            & np.isfinite(dtc_usft)
            & (dtc_usft >= 63.0)
            & (dtc_usft <= 72.0)
        )
        if "NPHI" in well_df.columns:
            nphi_s_arr = pd.to_numeric(well_df["NPHI"], errors="coerce").to_numpy(
                dtype=float
            )
            salt_mask &= (~np.isfinite(nphi_s_arr)) | (nphi_s_arr <= 0.05)
        if gr_arr is not None:
            salt_mask &= (~np.isfinite(gr_arr)) | (gr_arr <= 30.0)

    gas_crossover = np.zeros(n, dtype=bool)
    if gas_guard and "NPHI" in well_df.columns:
        nphi_arr = pd.to_numeric(well_df["NPHI"], errors="coerce").to_numpy(dtype=float)
        phid_ss = np.where(np.isfinite(rhob), (2.65 - rhob) / 1.65, np.nan)
        strong_hole_evidence = np.zeros(n, dtype=bool)
        if cali_dcali is not None and cali_dcali.size == n:
            strong_hole_evidence |= np.isfinite(cali_dcali) & (cali_dcali >= 1.5)
        if drho_arr is not None and drho_arr.size == n:
            strong_hole_evidence |= np.isfinite(drho_arr) & (np.abs(drho_arr) >= 0.12)
        gas_crossover = (
            np.isfinite(nphi_arr)
            & np.isfinite(phid_ss)
            & (nphi_arr < 0.25)
            & ((phid_ss - nphi_arr) >= 0.06)
            & (~strong_hole_evidence)
        )

    # Preliminary good-hole calibration mask (exclude known washout, coal, salt, gas, extremes)
    rhob_valid = np.isfinite(rhob) & (rhob >= 1.90) & (rhob <= 3.05)
    train_mask = (
        (~prelim_badhole)
        & (~coal_mask)
        & (~salt_mask)
        & (~gas_crossover)
        & dtc_valid
        & rhob_valid
    )

    train_idx = np.flatnonzero(train_mask)
    eval_idx = np.flatnonzero(dtc_valid)

    # Physically constrained Huber-IRLS Gardner fit: log(RHOB) = log_a + b * log(Vp), b in [0.10, 0.45]
    if train_idx.size >= 15 and np.nanstd(log_vp[train_idx]) > 1e-4:
        x_tr = log_vp[train_idx]
        y_tr = np.log(rhob[train_idx])
        w = np.ones(train_idx.size, dtype=float)
        b_fit = 0.25
        log_a_fit = float(np.median(y_tr - b_fit * x_tr))
        for _ in range(8):
            w_sum = float(np.sum(w))
            if w_sum <= 1e-12:
                break
            xm = float(np.sum(w * x_tr) / w_sum)
            ym = float(np.sum(w * y_tr) / w_sum)
            denom = float(np.sum(w * (x_tr - xm) ** 2))
            if denom > 1e-8:
                b_fit = float(
                    np.clip(
                        np.sum(w * (x_tr - xm) * (y_tr - ym)) / denom,
                        0.10,
                        0.45,
                    )
                )
            log_a_fit = ym - b_fit * xm
            resid = y_tr - (log_a_fit + b_fit * x_tr)
            mad = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
            sigma = max(mad, 0.015)
            delta = 1.5 * sigma
            w_new = np.where(
                np.abs(resid) <= delta, 1.0, delta / np.maximum(np.abs(resid), 1e-12)
            )
            if float(np.max(np.abs(w_new - w))) < 1e-3:
                w = w_new
                break
            w = w_new
        pred_out[eval_idx] = np.clip(
            np.exp(log_a_fit + b_fit * log_vp[eval_idx]), 1.75, 3.05
        )
        meta["calibrated"] = True
        meta["train_count"] = int(train_idx.size)
        meta["gardner_a"] = round(float(np.exp(log_a_fit)), 5)
        meta["gardner_b"] = round(float(b_fit), 4)
    else:
        # Standard Gardner in ft/s: RHOB = 0.23 * Vp(ft/s)^0.25
        pred_out[eval_idx] = np.clip(0.23 * (vp_ft_s[eval_idx] ** 0.25), 1.75, 3.05)
        meta["calibrated"] = False
        meta["train_count"] = int(train_idx.size)

    meta["evaluated"] = True
    valid_cmp = np.isfinite(rhob_cmp) & np.isfinite(pred_out)
    resid_out[valid_cmp] = rhob_cmp[valid_cmp] - pred_out[valid_cmp]

    thr = max(0.03, float(rhob_dtc_threshold))
    # One-sided density drop: RHOB significantly lower than DTC-predicted density
    raw_drop = valid_cmp & ((pred_out - rhob_cmp) > thr)
    soft_drop = valid_cmp & ((pred_out - rhob_cmp) > (0.60 * thr))

    # Guard 1: Coal beds
    raw_drop &= ~coal_mask
    soft_drop &= ~coal_mask

    # Guard 2: Halite / salt bed signature
    if salt_guard:
        meta["salt_protected"] = int(np.sum(raw_drop & salt_mask))
        raw_drop &= ~salt_mask
        soft_drop &= ~salt_mask

    # Guard 3: Gas-crossover guard (RHOB drops AND NPHI drops -> gas pay, not borehole fluid washout)
    if gas_guard:
        meta["gas_protected"] = int(np.sum(raw_drop & gas_crossover))
        raw_drop &= ~gas_crossover
        soft_drop &= ~gas_crossover

    # Suppress isolated 1-sample vertical-resolution edge spikes
    flag = _suppress_short_runs(raw_drop, min_run=min_run)
    soft_flag = soft_drop
    return flag, soft_flag, pred_out, resid_out, meta


def badhole_flagging(
    data: pd.DataFrame,
    thold: float = 4.0,
    use_cali: bool = True,
    auto_bitsize: bool = True,
    bitsize_default: float = 8.5,
    use_drho: bool = False,
    drho_threshold: float = 0.15,
    use_rhob_nphi: bool = False,
    rhob_min: float = 1.95,
    rhob_max: float = 2.95,
    nphi_max: float = 0.45,
    exclude_coal: bool = True,
    use_rugosity: bool = False,
    rugosity_window: int = 21,
    rhob_trend_factor: float = 0.05,
    cali_spike_threshold: float = 0.5,
    cali_deriv_threshold: float = 0.0,
    buffer_pts: int = 0,
    bridge_gap: int = 0,
    undergauge_thold: float = 0.0,
    drho_neg_threshold: float | None = None,
    use_rhob_dtc: bool = False,
    rhob_dtc_threshold: float = 0.15,
    rhob_dtc_gas_guard: bool = True,
    rhob_dtc_salt_guard: bool = True,
    rhob_dtc_min_run: int = 2,
    use_ovality: bool = False,
    ovality_threshold: float = 1.5,
    use_corroborated: bool = False,
    depth_unit: str = "auto",
) -> pd.DataFrame:
    """Generate BADHOLE flags, severity tiers, and diagnostic reason curves.

    Supports complementary industry-standard petrophysical badhole criteria:
    1. **Asymmetric Differential Caliper (`use_cali=True`)**: Estimates bit size (`BS`)
       from `CALI` change-point detection (when `auto_bitsize=True` and `BS` is absent)
       or uses `bitsize_default`, flagging washouts (`CALI - BS >= thold`) and optional
       undergauge/tight-hole intervals (`CALI - BS <= -undergauge_thold`).
    2. **Asymmetric Density Correction (`use_drho=True`)**: Flags intervals where
       `DRHO > drho_threshold` or `DRHO < -drho_neg_threshold` (defaults to symmetric
       `drho_threshold` when `drho_neg_threshold` is None).
    3. **Bulk Density / Neutron Pad Standoff Bounds (`use_rhob_nphi=True`)**: Flags
       extreme washout readings (`RHOB < rhob_min`, `RHOB > rhob_max`, or `NPHI > nphi_max`),
       protecting coal seams when `exclude_coal=True`.
    4. **Per-Well Rolling Trend & Rugosity Spikes (`use_rugosity=True`)**: Flags sharp
       local RHOB drops, CALI spikes, and depth-unit-normalized `|dCALI/dz|` (in/m).
    5. **Sonic-Density Consistency (`use_rhob_dtc=True`)**: Locally calibrated robust
       `RHOB` vs `DTC` (+ `GR`) washout drop detector with sonic cycle-skip, coal,
       gas-crossover, and halite/salt guards.
    6. **Dual-Caliper Breakout / Ovality (`use_ovality=True`)**: Flags borehole
       ellipticity `|CAL1 - CAL2| >= ovality_threshold` when dual-axis calipers exist.
    7. **Corroborated 2-of-N Soft Rule (`use_corroborated=True`)**: Flags intervals where
       at least 2 mild washout indicators agree.

    Emits `BADHOLE` (0/1), `BADHOLE_SEV` (0=Good, 1=Mild/Pad-only, 2=Severe),
    `BADHOLE_REASON` (bitmask), `BS`, `DCALI`, per-criterion flags (`CALI_FLAG`,
    `DRHO_FLAG`, `BOUNDS_FLAG`, `RUGOSITY_FLAG`, `RHOB_DTC_FLAG`, `OVALITY_FLAG`),
    plus `RHOB_DTC_PRED` / `RHOB_DTC_RESID` when Criterion 5 runs and `CALI_OVALITY`
    when dual calipers exist.
    """
    import scipy.stats
    from scipy.signal import find_peaks

    from quick_pp.borehole_corrections import detect_flatline

    try:
        import ruptures as rpt
    except ImportError:
        rpt = None  # type: ignore[assignment]

    df = data.copy()
    if df.empty:
        df["BADHOLE"] = pd.Series(dtype=int)
        df["BADHOLE_SEV"] = pd.Series(dtype=int)
        df["BADHOLE_REASON"] = pd.Series(dtype=int)
        return df

    has_well_col = "WELL_NAME" in df.columns
    if not has_well_col:
        df["WELL_NAME"] = "WELL_1"

    has_depth_col = "DEPTH" in df.columns
    if not has_depth_col and "DEPT" in df.columns:
        df["DEPTH"] = df["DEPT"]

    def reject_outliers(series: pd.Series, m: float = 3.0) -> pd.Series:
        s_clean = series.where((series > 4.5) & (series < 26.5))
        med = s_clean.median()
        d = np.abs(s_clean - med)
        mdev = np.nanmedian(d)
        s = (
            d / mdev
            if (mdev and not np.isnan(mdev) and mdev > 1e-6)
            else pd.Series(0.0, index=s_clean.index, dtype=float)
        )
        return s_clean.where(s < m, med)

    def _snap_bitsize(val: float) -> float:
        return float(min(_STANDARD_BIT_SIZES, key=lambda k: abs(k - val)))

    default_bs = (
        float(bitsize_default) if bitsize_default and bitsize_default > 0 else 8.5
    )

    if "BS" not in df.columns:
        df["BS"] = np.nan
    else:
        df["BS"] = pd.to_numeric(df["BS"], errors="coerce")

    drho_pos_thr = max(0.01, float(drho_threshold))
    drho_neg_thr = (
        max(0.01, float(drho_neg_threshold))
        if drho_neg_threshold is not None and float(drho_neg_threshold) > 0
        else drho_pos_thr
    )
    under_thr = max(0.0, float(undergauge_thold))
    wash_thr = max(0.01, float(thold))

    processed_wells = []
    warnings_list: list[str] = []
    rhob_dtc_meta_summary: dict = {}

    for well, well_data in df.groupby("WELL_NAME", sort=False):
        if "DEPTH" in well_data.columns:
            well_data = well_data.sort_values(by="DEPTH").copy()
        else:
            well_data = well_data.copy()

        well_data["ESTIMATED_BITSIZE"] = default_bs
        dual_pair = _find_dual_caliper_pair(well_data)
        cali_s = (
            pd.to_numeric(well_data["CALI"], errors="coerce")
            if "CALI" in well_data.columns
            else pd.Series(np.nan, index=well_data.index, dtype=float)
        )
        if dual_pair is not None:
            c1_s = pd.to_numeric(well_data[dual_pair[0]], errors="coerce")
            c2_s = pd.to_numeric(well_data[dual_pair[1]], errors="coerce")
            ovality_s = (c1_s - c2_s).abs()
            well_data["CALI_OVALITY"] = ovality_s
            if not cali_s.notna().any():
                cali_s = np.maximum(c1_s, c2_s)
            elif use_ovality:
                # Use worst-axis caliper for breakout washout sensitivity when ovality enabled
                max_dual = np.fmax(
                    c1_s.to_numpy(dtype=float), c2_s.to_numpy(dtype=float)
                )
                cali_eff = np.fmax(cali_s.to_numpy(dtype=float), max_dual)
                cali_s = pd.Series(cali_eff, index=well_data.index, dtype=float)

        if auto_bitsize and cali_s.notna().any():
            logger.info(f"[feature_transformer `badhole_flag`] Processing {well}.")
            signal_data = reject_outliers(cali_s)
            clean_signal = signal_data.dropna()

            estimated_ok = False
            if rpt is not None and len(clean_signal) >= 60:
                try:
                    if clean_signal.nunique() > 1:
                        kde_sample = (
                            clean_signal.iloc[:: max(1, len(clean_signal) // 2500)]
                            if len(clean_signal) > 2500
                            else clean_signal
                        )
                        kde = scipy.stats.gaussian_kde(kde_sample)
                        evaluated = kde.evaluate(
                            np.linspace(clean_signal.min(), clean_signal.max(), 100)
                        )
                        peaks, _ = find_peaks(evaluated, height=0.1)
                    else:
                        peaks = []

                    jump = min(60, max(5, len(signal_data) // 4))
                    algo = rpt.BottomUp(model="l2", jump=jump).fit(
                        signal_data.ffill().bfill().to_numpy(dtype=float)
                    )
                    n_bkps = min(len(peaks), max(0, (len(signal_data) // jump) - 1))
                    my_bkps = (
                        algo.predict(n_bkps=n_bkps)
                        if n_bkps > 0
                        else [len(signal_data)]
                    )

                    indices = [0] + my_bkps
                    bins = list(zip(indices[:-1], indices[1:], strict=True))
                    cali_np = cali_s.to_numpy(dtype=float)
                    fallback_q05 = float(np.nanpercentile(clean_signal, 5))

                    estimated_bits = []
                    for start_idx, end_idx in bins:
                        seg = cali_np[start_idx:end_idx]
                        valid_seg = seg[np.isfinite(seg)]
                        val = (
                            float(np.nanpercentile(valid_seg, 5))
                            if len(valid_seg) > 0
                            else fallback_q05
                        )
                        estimated_bits.append(_snap_bitsize(val))

                    if len(estimated_bits) >= 2:
                        bits_diff_1 = np.array(
                            estimated_bits[1:] + [estimated_bits[-1]]
                        )
                        bits_diff_neg1 = np.array(
                            [estimated_bits[0]] + estimated_bits[:-1]
                        )
                        estimated_bits_arr = np.array(estimated_bits, dtype=float)
                        estimated_bits_arr = np.where(
                            bits_diff_1 == bits_diff_neg1,
                            bits_diff_1,
                            estimated_bits_arr,
                        )
                    else:
                        estimated_bits_arr = np.array(estimated_bits, dtype=float)

                    est_bs_arr = np.full(len(well_data), default_bs, dtype=float)
                    for (start_idx, end_idx), b_val in zip(
                        bins, estimated_bits_arr, strict=True
                    ):
                        est_bs_arr[start_idx:end_idx] = float(b_val)
                    well_data["ESTIMATED_BITSIZE"] = est_bs_arr
                    estimated_ok = True
                except Exception as e:
                    logger.debug(
                        f"[badhole_flagging] Change-point fallback on well {well}: {e}"
                    )

            if not estimated_ok and not clean_signal.empty:
                p05 = float(np.nanpercentile(clean_signal, 5))
                well_data["ESTIMATED_BITSIZE"] = _snap_bitsize(p05)

        # Resolve per-well bit size
        if auto_bitsize:
            bs_arr = np.where(
                well_data["BS"].notna() & (well_data["BS"] > 0),
                well_data["BS"],
                well_data["ESTIMATED_BITSIZE"],
            )
        else:
            bs_arr = np.where(
                well_data["BS"].notna() & (well_data["BS"] > 0),
                well_data["BS"],
                default_bs,
            )
        well_data["BS"] = pd.Series(bs_arr, index=well_data.index, dtype=float)
        well_data.drop(columns=["ESTIMATED_BITSIZE"], errors="ignore", inplace=True)

        m = len(well_data)
        cali_flag_w = np.zeros(m, dtype=bool)
        drho_flag_w = np.zeros(m, dtype=bool)
        bounds_flag_w = np.zeros(m, dtype=bool)
        rugosity_flag_w = np.zeros(m, dtype=bool)
        rhob_dtc_flag_w = np.zeros(m, dtype=bool)
        ovality_flag_w = np.zeros(m, dtype=bool)
        corrob_flag_w = np.zeros(m, dtype=bool)

        dcali_np: np.ndarray | None = None
        drho_np: np.ndarray | None = None

        # 1. Differential Caliper (asymmetric washout + optional undergauge) & stuck-caliper check
        if cali_s.notna().any():
            dcali_s = cali_s - well_data["BS"]
            well_data["DCALI"] = dcali_s
            dcali_np = dcali_s.to_numpy(dtype=float)

            # Stuck-caliper flatline diagnostic
            valid_cali_n = int(cali_s.notna().sum())
            if valid_cali_n >= 25:
                flat_mask = detect_flatline(cali_s.to_numpy(dtype=float), window=20)
                flat_n = int(np.sum(flat_mask))
                if flat_n >= 25 and (flat_n / max(valid_cali_n, 1)) >= 0.25:
                    warnings_list.append(
                        f"Stuck caliper suspected on {well}: {flat_n}/{valid_cali_n} samples "
                        f"({flat_n / valid_cali_n * 100:.0f}%) flatlined — enable DRHO and RHOB–DTC checks."
                    )

            if use_cali:
                wash_hit = np.isfinite(dcali_np) & (dcali_np >= wash_thr)
                under_hit = (
                    np.isfinite(dcali_np) & (dcali_np <= -under_thr)
                    if under_thr > 0
                    else np.zeros(m, dtype=bool)
                )
                cali_flag_w = wash_hit | under_hit

        # Dual-caliper ovality / breakout criterion
        if use_ovality and "CALI_OVALITY" in well_data.columns:
            ov_np = pd.to_numeric(well_data["CALI_OVALITY"], errors="coerce").to_numpy(
                dtype=float
            )
            ovality_flag_w = np.isfinite(ov_np) & (ov_np >= float(ovality_threshold))

        # Identify coal mask per well if exclude_coal is enabled
        coal_mask_w = np.zeros(m, dtype=bool)
        if exclude_coal:
            if "COAL_FLAG" in well_data.columns:
                coal_mask_w |= (
                    pd.to_numeric(well_data["COAL_FLAG"], errors="coerce")
                    .fillna(0.0)
                    .to_numpy()
                    >= 0.5
                )
            if "VCOAL" in well_data.columns:
                coal_mask_w |= (
                    pd.to_numeric(well_data["VCOAL"], errors="coerce")
                    .fillna(0.0)
                    .to_numpy()
                    >= 0.5
                )
            if (
                not np.any(coal_mask_w)
                and "RHOB" in well_data.columns
                and "NPHI" in well_data.columns
            ):
                from quick_pp.machine_learning.feature_engineering import (
                    coal_flagging_from_df,
                )

                coal_s, _ = coal_flagging_from_df(
                    well_data,
                    rhob_threshold=1.95,
                    nphi_threshold=0.35,
                    window_size=41,
                    trend_factor=0.05,
                    gr_max=85.0,
                    rt_min=5.0,
                    rt_contrast_min=1.5,
                    washout_dcali=1.5,
                    drho_max=0.15,
                    exclude_washout=True,
                    buffer_pts=0,
                    bridge_gap=0,
                    adaptive_shoulder=False,
                )
                coal_mask_w = coal_s.to_numpy(dtype=bool)

        # 2. Density Correction (DRHO) criterion (asymmetric positive/negative)
        drho_col = next(
            (c for c in ("DRHO", "HDRA", "DCOR") if c in well_data.columns), None
        )
        if drho_col is not None:
            drho_np = pd.to_numeric(well_data[drho_col], errors="coerce").to_numpy(
                dtype=float
            )
            if use_drho:
                drho_flag_w = np.isfinite(drho_np) & (
                    (drho_np > drho_pos_thr) | (drho_np < -drho_neg_thr)
                )

        # 3. Bulk Density / Neutron Pad Standoff Bounds criterion
        rhob_np = (
            pd.to_numeric(well_data["RHOB"], errors="coerce").to_numpy(dtype=float)
            if "RHOB" in well_data.columns
            else None
        )
        nphi_np = (
            pd.to_numeric(well_data["NPHI"], errors="coerce").to_numpy(dtype=float)
            if "NPHI" in well_data.columns
            else None
        )
        if use_rhob_nphi:
            if rhob_np is not None:
                bounds_flag_w |= np.isfinite(rhob_np) & (
                    (rhob_np < float(rhob_min)) | (rhob_np > float(rhob_max))
                )
            if nphi_np is not None:
                bounds_flag_w |= np.isfinite(nphi_np) & (nphi_np > float(nphi_max))
            if exclude_coal:
                bounds_flag_w &= ~coal_mask_w

        # 4. Per-Well Rolling Trend / Rugosity Spike criterion
        soft_rugosity_w = np.zeros(m, dtype=bool)
        if use_rugosity or use_corroborated:
            win = max(3, int(rugosity_window))
            if use_rugosity and rhob_np is not None and float(rhob_trend_factor) > 0:
                rhob_s = pd.Series(rhob_np, index=well_data.index)
                rhob_trend = rhob_s.rolling(
                    window=win, center=True, min_periods=1
                ).median()
                rhob_drop = (
                    rhob_s.notna()
                    & rhob_trend.notna()
                    & (rhob_s < rhob_trend * (1.0 - float(rhob_trend_factor)))
                ).to_numpy()
                if exclude_coal:
                    rhob_drop = rhob_drop & ~coal_mask_w
                rugosity_flag_w |= rhob_drop
            if cali_s.notna().any() and float(cali_spike_threshold) > 0:
                cali_trend = cali_s.rolling(
                    window=win, center=True, min_periods=1
                ).median()
                cali_spike = (
                    cali_s.notna()
                    & cali_trend.notna()
                    & (np.abs(cali_s - cali_trend) > float(cali_spike_threshold))
                ).to_numpy()
                soft_rugosity_w |= cali_spike
                if use_rugosity:
                    rugosity_flag_w |= cali_spike
            if (
                use_rugosity
                and cali_s.notna().any()
                and "DEPTH" in well_data.columns
                and float(cali_deriv_threshold) > 0
                and m >= 3
            ):
                cali_arr = cali_s.to_numpy(dtype=float)
                dept_arr = pd.to_numeric(well_data["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                du = str(depth_unit or "auto").strip().lower()
                fin_d = dept_arr[np.isfinite(dept_arr)]
                is_ft = (du == "ft") or (
                    du == "auto"
                    and fin_d.size > 0
                    and float(np.nanmax(fin_d)) >= 6000.0
                )
                dept_m = dept_arr * 0.3048 if is_ft else dept_arr
                with np.errstate(divide="ignore", invalid="ignore"):
                    d_cali = np.abs(np.gradient(cali_arr))
                    d_dept = np.abs(np.gradient(dept_m))
                    cali_deriv = np.where(d_dept > 1e-6, d_cali / d_dept, 0.0)
                deriv_spike = np.isfinite(cali_deriv) & (
                    cali_deriv > float(cali_deriv_threshold)
                )
                rugosity_flag_w |= deriv_spike

        # 5. Sonic-Density Consistency (RHOB vs DTC)
        soft_rhob_dtc_w = np.zeros(m, dtype=bool)
        if use_rhob_dtc or use_corroborated:
            prelim_bh_w = cali_flag_w | drho_flag_w | bounds_flag_w | ovality_flag_w
            rd_flag, rd_soft, rd_pred, rd_resid, rd_meta = (
                _compute_rhob_dtc_consistency(
                    well_data,
                    prelim_bh_w,
                    coal_mask_w if exclude_coal else np.zeros(m, dtype=bool),
                    rhob_dtc_threshold=float(rhob_dtc_threshold),
                    gas_guard=bool(rhob_dtc_gas_guard),
                    salt_guard=bool(rhob_dtc_salt_guard),
                    min_run=int(rhob_dtc_min_run),
                    cali_dcali=dcali_np,
                    drho_arr=drho_np,
                )
            )
            soft_rhob_dtc_w = rd_soft
            if use_rhob_dtc:
                rhob_dtc_flag_w = rd_flag
                if rd_meta.get("evaluated"):
                    well_data["RHOB_DTC_PRED"] = rd_pred
                    well_data["RHOB_DTC_RESID"] = rd_resid
                rhob_dtc_meta_summary = rd_meta

        # 6. Corroborated (2-of-N) Soft Criteria Rule
        if use_corroborated:
            soft_votes = np.zeros(m, dtype=int)
            if dcali_np is not None:
                soft_votes += (
                    np.isfinite(dcali_np) & (dcali_np >= 0.5 * wash_thr)
                ).astype(int)
            if drho_np is not None:
                soft_votes += (
                    np.isfinite(drho_np)
                    & (
                        (drho_np > 0.65 * drho_pos_thr)
                        | (drho_np < -0.65 * drho_neg_thr)
                    )
                ).astype(int)
            soft_votes += soft_rhob_dtc_w.astype(int)
            soft_votes += soft_rugosity_w.astype(int)
            if "CALI_OVALITY" in well_data.columns:
                ov_np = pd.to_numeric(
                    well_data["CALI_OVALITY"], errors="coerce"
                ).to_numpy(dtype=float)
                soft_votes += (
                    np.isfinite(ov_np) & (ov_np >= 0.65 * float(ovality_threshold))
                ).astype(int)
            corrob_flag_w = soft_votes >= 2
            if exclude_coal:
                corrob_flag_w &= ~coal_mask_w

        combined_w = (
            cali_flag_w
            | drho_flag_w
            | bounds_flag_w
            | rugosity_flag_w
            | rhob_dtc_flag_w
            | ovality_flag_w
            | corrob_flag_w
        )

        # Optional per-well morphological gap-bridging and shoulder dilation
        buf_n = max(0, int(buffer_pts))
        gap_n = max(0, int(bridge_gap))
        dilated_only_w = np.zeros(m, dtype=bool)
        if (buf_n > 0 or gap_n > 0) and m > 0:
            orig_w = combined_w.copy()
            sub = combined_w.copy()
            if gap_n > 0 and m >= 3:
                true_pos = np.flatnonzero(sub)
                if true_pos.size >= 2:
                    for k in range(true_pos.size - 1):
                        a, b = int(true_pos[k]), int(true_pos[k + 1])
                        if 1 < (b - a) <= (gap_n + 1):
                            sub[a : b + 1] = True
            if buf_n > 0 and m >= 2:
                dilated = sub.copy()
                for shift in range(1, buf_n + 1):
                    dilated[shift:] |= sub[:-shift]
                    dilated[:-shift] |= sub[shift:]
                sub = dilated
            if exclude_coal:
                sub = np.where(coal_mask_w & (~orig_w), False, sub)
            dilated_only_w = sub & (~orig_w)
            combined_w = sub

        # Bitmask reason code
        reason_w = (
            (cali_flag_w.astype(int) * BADHOLE_REASON_BITS["CALI"])
            | (drho_flag_w.astype(int) * BADHOLE_REASON_BITS["DRHO"])
            | (bounds_flag_w.astype(int) * BADHOLE_REASON_BITS["BOUNDS"])
            | (rugosity_flag_w.astype(int) * BADHOLE_REASON_BITS["RUGOSITY"])
            | (rhob_dtc_flag_w.astype(int) * BADHOLE_REASON_BITS["RHOB_DTC"])
            | (ovality_flag_w.astype(int) * BADHOLE_REASON_BITS["OVALITY"])
            | (corrob_flag_w.astype(int) * BADHOLE_REASON_BITS["CORROBORATED"])
            | (dilated_only_w.astype(int) * BADHOLE_REASON_BITS["DILATED"])
        )

        # 2-tier severity: 0=Good, 1=Mild/Pad-only (RHOB/PEF), 2=Severe (All nuclear)
        hard_count_w = (
            cali_flag_w.astype(int)
            + drho_flag_w.astype(int)
            + bounds_flag_w.astype(int)
            + rhob_dtc_flag_w.astype(int)
            + ovality_flag_w.astype(int)
        )
        severe_w = np.zeros(m, dtype=bool)
        if dcali_np is not None:
            severe_w |= np.isfinite(dcali_np) & (dcali_np >= max(3.5, 1.5 * wash_thr))
        if drho_np is not None:
            severe_w |= np.isfinite(drho_np) & (
                (drho_np >= max(0.25, 1.5 * drho_pos_thr))
                | (drho_np <= -max(0.20, 1.5 * drho_neg_thr))
            )
        if rhob_np is not None:
            severe_w |= (
                bounds_flag_w & np.isfinite(rhob_np) & (rhob_np < float(rhob_min))
            )
        if nphi_np is not None:
            severe_w |= (
                bounds_flag_w & np.isfinite(nphi_np) & (nphi_np > float(nphi_max))
            )
        severe_w |= hard_count_w >= 2
        sev_w = np.where(~combined_w, 0, np.where(severe_w, 2, 1))

        well_data["BADHOLE"] = np.where(combined_w, 1, 0)
        well_data["BADHOLE_SEV"] = sev_w
        well_data["BADHOLE_REASON"] = reason_w
        well_data["CALI_FLAG"] = np.where(cali_flag_w, 1, 0)
        well_data["DRHO_FLAG"] = np.where(drho_flag_w, 1, 0)
        well_data["BOUNDS_FLAG"] = np.where(bounds_flag_w, 1, 0)
        well_data["RUGOSITY_FLAG"] = np.where(rugosity_flag_w, 1, 0)
        well_data["RHOB_DTC_FLAG"] = np.where(rhob_dtc_flag_w, 1, 0)
        if "CALI_OVALITY" in well_data.columns:
            well_data["OVALITY_FLAG"] = np.where(ovality_flag_w, 1, 0)

        processed_wells.append(well_data)

    return_df = (
        pd.concat(processed_wells, ignore_index=True) if processed_wells else df.copy()
    )

    if not has_well_col:
        return_df.drop(columns=["WELL_NAME"], errors="ignore", inplace=True)

    n_rows = len(return_df)
    combined_flag = return_df["BADHOLE"].to_numpy(dtype=int) >= 1
    sev_arr = return_df["BADHOLE_SEV"].to_numpy(dtype=int)
    cali_n = int(return_df["CALI_FLAG"].sum())
    drho_n = int(return_df["DRHO_FLAG"].sum())
    bounds_n = int(return_df["BOUNDS_FLAG"].sum())
    rugosity_n = int(return_df["RUGOSITY_FLAG"].sum())
    rhob_dtc_n = int(return_df["RHOB_DTC_FLAG"].sum())
    ovality_n = (
        int(return_df["OVALITY_FLAG"].sum())
        if "OVALITY_FLAG" in return_df.columns
        else 0
    )
    corrob_n = int(
        np.sum(
            (
                return_df["BADHOLE_REASON"].to_numpy(dtype=int)
                & BADHOLE_REASON_BITS["CORROBORATED"]
            )
            > 0
        )
    )

    return_df.attrs["badhole_summary"] = {
        "total_rows": int(n_rows),
        "total_samples": int(n_rows),
        "flagged_count": int(np.sum(combined_flag)),
        "flagged_pct": round(float(np.mean(combined_flag) * 100.0), 2)
        if n_rows > 0
        else 0.0,
        "mild_count": int(np.sum(sev_arr == 1)),
        "severe_count": int(np.sum(sev_arr == 2)),
        "cali_count": cali_n,
        "cali_flagged": cali_n,
        "drho_count": drho_n,
        "drho_flagged": drho_n,
        "bounds_count": bounds_n,
        "rhob_nphi_flagged": bounds_n,
        "rugosity_count": rugosity_n,
        "rugosity_flagged": rugosity_n,
        "rhob_dtc_count": rhob_dtc_n,
        "rhob_dtc_flagged": rhob_dtc_n,
        "ovality_count": ovality_n,
        "ovality_flagged": ovality_n,
        "corroborated_count": corrob_n,
        "corroborated_flagged": corrob_n,
        "rhob_dtc_meta": rhob_dtc_meta_summary,
        "warnings": warnings_list,
    }
    return return_df


def neu_den_xplot_hc_correction(
    nphi,
    rhob,
    vsh_gr=None,
    dry_min1_point: tuple = (),
    dry_clay_point: tuple = (),
    water_point: tuple = (1.0, 1.0),
    corr_angle: float = 50,
    buffer: float = 0.0,
    target_mode: str = "bulk",
    flag_mode: str = "strict",
    vsh_tol: float = 0.05,
    nphi_max: float = 0.45,
    dry_silt_point: tuple = (),
    model: str = "sand_shale",
    shale_cutoff: float | None = None,
    max_shc: float | None = None,
    rho_fluid_ref=None,
    rho_hc_ref=None,
):
    """Correct neutron porosity and bulk density for light hydrocarbon effects.

    Hydrocarbon-affected (NPHI, RHOB) points are shifted along ``corr_angle``
    until the crossplot clay volume reconciles with the gamma-ray shale volume
    ``vsh_gr``. The shift is solved analytically (exact intersection of the
    correction ray with the target iso-Vshale line), so there is no step
    quantization or iteration cap.

    Crossplot coordinates are expressed in the barycentric (porosity, clay)
    frame of the matrix (A), dry clay (C) and water (D) triangle, see
    `quick_pp.utils.nd_triangle_coords`. This makes the result independent
    of whether the dry clay is heavier or lighter than the matrix.

    For Sand-Silt-Clay (SSC) models (``model="ssc"``), the effective 100% shale
    endpoint terminates at the Silt line intersection on line A-C rather than
    the Dry Clay point, because non-sand volume (VSILT + VCLAY = 1 - VSAND) reaches
    1.0 at the Silt boundary.

    Physical Guardrails:
        * ``shale_cutoff``: when provided with ``vsh_gr``, non-reservoir shales
          (``vsh_gr >= shale_cutoff``) are excluded from flagging and shifting.
        * ``max_shc`` + ``rho_fluid_ref`` + ``rho_hc_ref``: caps the ray length
          so the implied density shift never exceeds the physical flushed-zone
          maximum ``phi_est * max_shc * max(rho_fluid_ref - rho_hc_ref, 0)``,
          preventing unphysical >100% saturation shifts when GR overestimates
          shale (e.g., radioactive/feldspathic sands) or in oil zones where the
          correction ray is nearly parallel to the clean-sand line.

    Flagging:
        * ``flag_mode="strict"`` (default): only points plotting beyond the
          clean-sand (D-A) line are flagged, i.e. where the clay fraction of
          solids projected from the water point is below
          ``buffer / |A - C|``. ``buffer`` (crossplot distance along A-C) only
          widens this flagging region; it does not move the correction target.
        * ``flag_mode="vsh_gr"``: additionally flags points inside the triangle
          whose crossplot clay estimate in ``target_mode`` is below
          ``vsh_gr - vsh_tol``. This
          captures shaly gas sands, but may produce false positives where the
          gamma ray overestimates shale (e.g. radioactive/feldspathic sands).

    Target:
        * ``target_mode="solid"``: ``vsh_gr`` is treated as clay fraction
          of the solids, i.e. the target is the line from D through
          ``C + (1 - vsh_gr)(A - C)``.
        * ``target_mode="bulk"`` (default): ``vsh_gr`` is treated as bulk clay
          volume; the target is the iso-Vcl line through ``A + vsh_gr (C - A)``
          parallel to D-A. Consistent with `den_correction`.

    Corrected points never move backwards along the ray (flagged points already
    on the shaly side of the target are left unchanged) and never cross the
    zero-porosity (A-C) line.

    References:
        Gaymard, R. and Poupon, A. (1968). Response of Neutron and Formation
            Density Logs in Hydrocarbon Bearing Formations. The Log Analyst,
            9(5), 3-12 (SPWLA 9th Annual Logging Symposium, Paper Q).
        Schlumberger (1989). Log Interpretation Principles/Applications, Ch. 5.
        Ellis, D.V. and Singer, J.M. (2007). Well Logging for Earth Scientists,
            2nd ed., Chapters 10-11.

    Args:
        nphi (np.ndarray or float): Neutron porosity log in fraction (v/v).
        rhob (np.ndarray or float): Bulk density log in g/cc.
        vsh_gr (np.ndarray or float, optional): Vshale from gamma ray (v/v). NaN values
            are skipped (not corrected, not flagged). If None, a clean-sand target
            (0) is used everywhere. Defaults to None.
        dry_min1_point (tuple): (NPHI, RHOB) of the primary matrix mineral (A).
        dry_clay_point (tuple): (NPHI, RHOB) of dry clay (C).
        water_point (tuple, optional): (NPHI, RHOB) of the formation water (D). Defaults to (1.0, 1.0).
        corr_angle (float, optional): Correction angle in degrees counter-clockwise from the
            positive NPHI axis (tan = dRHOB / dNPHI). See
            `neu_den_xplot_hc_correction_angle`. Defaults to 50.
        buffer (float, optional): Flagging tolerance as crossplot distance along A-C. Only widens
            the strict flagging region. Defaults to 0.0.
        target_mode (str, optional): 'bulk' or 'solid'. Defaults to 'bulk'.
        flag_mode (str, optional): 'strict' or 'vsh_gr'. Defaults to 'strict'.
        vsh_tol (float, optional): Tolerance for ``flag_mode='vsh_gr'``. Defaults to 0.05.
        nphi_max (float, optional): Points with NPHI >= nphi_max are never corrected. Defaults to 0.45.
        dry_silt_point (tuple, optional): (NPHI, RHOB) of dry silt (B). Used when ``model='ssc'``.
        model (str, optional): 'sand_shale' or 'ssc'. Defaults to 'sand_shale'.
        shale_cutoff (float, optional): If provided with ``vsh_gr``, samples with
            ``vsh_gr >= shale_cutoff`` are left unflagged and unchanged. Defaults to None.
        max_shc (float, optional): Optional maximum flushed-zone HC saturation cap
            (0 < max_shc <= 1.0) applied when ``rho_fluid_ref`` and ``rho_hc_ref`` are given.
        rho_fluid_ref (float or np.ndarray, optional): Reference filtrate/water density (g/cc)
            in the same frame as ``rho_hc_ref`` for computing the physical ``max_shc`` cap.
        rho_hc_ref (float or np.ndarray, optional): Reference HC density (g/cc) in the same
            frame as ``rho_fluid_ref`` for computing the physical ``max_shc`` cap.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: A tuple containing:
            - Corrected neutron porosity (NPHI).
            - Corrected bulk density (RHOB).
            - Hydrocarbon flag (1.0 where flagged, 0.0 otherwise).
    """
    target_mode = str(target_mode).strip().lower()
    flag_mode = str(flag_mode).strip().lower()
    model_str = str(model).strip().lower()
    if target_mode not in ("bulk", "solid"):
        raise ValueError("target_mode must be 'bulk' or 'solid'")
    if flag_mode not in ("strict", "vsh_gr"):
        raise ValueError("flag_mode must be 'strict' or 'vsh_gr'")
    if max_shc is not None and (
        not np.isfinite(max_shc) or not (0.0 < float(max_shc) <= 1.0)
    ):
        raise ValueError("max_shc must be in (0, 1].")

    A = (float(dry_min1_point[0]), float(dry_min1_point[1]))
    C_orig = (float(dry_clay_point[0]), float(dry_clay_point[1]))
    C = C_orig
    D = (float(water_point[0]), float(water_point[1]))
    rock_len = float(length_a_b(A, C))
    if rock_len <= 0:
        raise ValueError("dry_min1_point and dry_clay_point must be distinct")

    # In Sand-Silt-Clay (SSC), the reservoir non-sand shale volume (VSILT + VCLAY = 1 - VSAND)
    # reaches 1.0 at the Silt line rather than the Dry Clay point. Substitute the effective
    # Silt line intersection on the rock line (A-C) as the 100% shale endpoint.
    if (
        model_str == "ssc"
        and dry_silt_point is not None
        and len(dry_silt_point) == 2
        and all(v is not None for v in dry_silt_point)
    ):
        B = (float(dry_silt_point[0]), float(dry_silt_point[1]))
        b_eff = line_intersection((A, C), (D, B))
        if all(np.isfinite(coord) for coord in b_eff):
            C = (float(b_eff[0]), float(b_eff[1]))
            rock_len = float(length_a_b(A, C))
            if rock_len <= 0:
                raise ValueError(
                    "dry_min1_point and effective silt point must be distinct"
                )

    nphi = np.asarray(nphi, dtype=float)
    rhob = np.asarray(rhob, dtype=float)
    if vsh_gr is None:
        target_vsh = np.zeros_like(nphi)
    else:
        target_vsh = np.broadcast_to(
            np.clip(np.asarray(vsh_gr, dtype=float), 0.0, 1.0), nphi.shape
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        # Barycentric porosity and bulk clay volume of the raw points
        phi0, vcl0 = nd_triangle_coords(nphi, rhob, A, C, D)
        # Clay fraction of solids == projection from D onto A-C (legacy vsh_dn)
        vsh_dn_solid = vcl0 / (1.0 - phi0)

        valid = (
            np.isfinite(nphi)
            & np.isfinite(rhob)
            & np.isfinite(target_vsh)
            & (nphi < nphi_max)
            & (phi0 < 1.0)
        )
        if vsh_gr is not None and shale_cutoff is not None:
            valid = valid & (target_vsh < float(shale_cutoff))

        # 1. Flag hydrocarbon-affected points
        flag = vsh_dn_solid < (float(buffer) / rock_len)
        if flag_mode == "vsh_gr":
            v_mode = vcl0 if target_mode == "bulk" else vsh_dn_solid
            flag = flag | (v_mode < (target_vsh - float(vsh_tol)))
        flag = flag & valid

        # 2. Correction ray direction, expressed in the (phi, vcl) frame
        angle = np.asarray(corr_angle, dtype=float)
        if angle.ndim == 0:
            rad = np.radians(float(angle))
            ux, uy = float(np.cos(rad)), float(np.sin(rad))
            dphi, dvcl = nd_triangle_coords(A[0] + ux, A[1] + uy, A, C, D)
            dphi, dvcl = float(dphi), float(dvcl)
        else:
            try:
                angle = np.broadcast_to(angle, nphi.shape)
            except ValueError as exc:
                raise ValueError(
                    "corr_angle must be scalar or match the shape of nphi."
                ) from exc
            rad = np.radians(angle)
            ux, uy = np.cos(rad), np.sin(rad)
            dphi, dvcl = nd_triangle_coords(A[0] + ux, A[1] + uy, A, C, D)

        # 3. Exact ray length to reach the target iso-Vshale line
        if target_mode == "bulk":
            denom = np.full_like(phi0, dvcl)
            numer = target_vsh - vcl0
        else:
            denom = dvcl + target_vsh * dphi
            numer = target_vsh * (1.0 - phi0) - vcl0
        s = np.where(np.abs(denom) > 1e-12, numer / denom, np.nan)
        # Do not cross the zero-porosity (A-C) line
        if np.ndim(dphi) == 0:
            if dphi < 0:
                s = np.minimum(s, -phi0 / dphi)
        else:
            s = np.where(dphi < 0, np.minimum(s, -phi0 / dphi), s)

        # Physical flushed-zone saturation cap: ΔRHOB <= phi_est * max_shc * (rho_fl - rho_hc)
        if max_shc is not None and rho_fluid_ref is not None and rho_hc_ref is not None:
            r_fl = np.broadcast_to(np.asarray(rho_fluid_ref, dtype=float), nphi.shape)
            r_hc = np.broadcast_to(np.asarray(rho_hc_ref, dtype=float), nphi.shape)
            shc_lim = float(max_shc)
            drho_fl = np.maximum(r_fl - r_hc, 0.0)
            rho_ma_est = (1.0 - target_vsh) * A[1] + target_vsh * C_orig[1]
            rho_fl_min = (1.0 - shc_lim) * r_fl + shc_lim * r_hc
            phi_est = np.clip(
                (rho_ma_est - rhob) / np.maximum(rho_ma_est - rho_fl_min, 0.1),
                0.0,
                0.60,
            )
            max_drhob = phi_est * shc_lim * drho_fl
            uy_arr = np.broadcast_to(np.asarray(uy, dtype=float), nphi.shape)
            s_cap = np.where(
                np.isfinite(max_drhob) & (uy_arr > 1e-6),
                max_drhob / uy_arr,
                np.inf,
            )
            s = np.minimum(s, s_cap)

        move = flag & np.isfinite(s) & (s > 0)
        nphi_corrected = np.where(move, nphi + s * ux, nphi)
        rhob_corrected = np.where(move, rhob + s * uy, rhob)

    return nphi_corrected, rhob_corrected, flag.astype(float)


def estimate_hc_hydrogen_index(rho_hc, fluid_type: str = "auto"):
    """Estimate the hydrocarbon hydrogen index (HI) from true HC density.

    Uses the Gaymard & Poupon (1968) two-regime linear simplification:

    * gas: $HI=2.2\\rho_{hc}$
    * oil: $HI=\\min(\\rho_{hc}+0.3,1.00)$

    Oil HI is capped at ``1.00`` (fresh-water equivalent, Schlumberger 1989 /
    Kleinberg & Vinegar 1996) so constant-mode reservoir oil does not
    spuriously exceed water HI and invert the NPHI shift direction.

    With ``fluid_type="auto"`` the regime is chosen by density (gas when
    $\\rho_{hc}\\leq0.25$ g/cc). Both regimes give $HI=0.55$ at
    $\\rho_{hc}=0.25$ g/cc, so the auto
    switch is continuous. ``"gas"`` or ``"oil"`` force a regime, which matters
    for dense gas / light condensate (about 0.25-0.4 g/cc) where density alone
    is ambiguous.

    References:
        Gaymard, R. and Poupon, A. (1968). The Log Analyst, 9(5), 3-12.
        Schlumberger (1989). Log Interpretation Principles/Applications, Ch. 5.
        Kleinberg, R.L. and Vinegar, H.J. (1996). The Log Analyst, 37(6), 20-32.

    Args:
        rho_hc (float or np.ndarray): True (not apparent) HC density in g/cc.
        fluid_type (str, optional): ``"auto"``, ``"gas"`` or ``"oil"``. Defaults to ``"auto"``.

    Returns:
        float or np.ndarray: Estimated hydrogen index (v/v).
    """
    ft = (fluid_type or "auto").lower()
    if ft not in ("auto", "gas", "oil"):
        raise ValueError("fluid_type must be 'auto', 'gas' or 'oil'.")
    rho = np.asarray(rho_hc, dtype=float)
    gas = 2.2 * rho
    oil = np.minimum(rho + 0.3, 1.00)
    if ft == "gas":
        hi = gas
    elif ft == "oil":
        hi = oil
    else:
        hi = np.where(rho <= 0.25, gas, oil)
    return float(hi) if hi.ndim == 0 else hi


def neu_den_xplot_hc_correction_angle(
    rho_water=1.0,
    rho_hc=0.3,
    HI_hc=None,
    HI_water=1.0,
    excavation_phi=None,
    excavation_shc=None,
    lithology_coeff: float = 1.0,
):
    """Estimate the hydrocarbon correction angle on the NPHI-RHOB crossplot.

    Replacing mud filtrate / formation water with hydrocarbon lowers NPHI by
    $\\phi S_{hc}(HI_w-HI_{hc})+\\Delta\\phi_{Nex}$ and RHOB by
    $\\phi S_{hc}(\\rho_w-\\rho_{hc})$. Both $\\rho_w$ and $\\rho_{hc}$
    must be supplied in the same density frame (either both true densities or
    both apparent electron densities; see `brine_apparent_density` and
    `hydrocarbon_apparent_density`).

    The correction vector satisfies
    $\\tan(\\theta)=\\Delta RHOB/\\Delta NPHI=
    (\\rho_w-\\rho_{hc})/\\Delta HI_{eff}$
    measured counter-clockwise from the positive NPHI (horizontal) axis,
    matching `neu_den_xplot_hc_correction`.

    When ``excavation_phi`` and ``excavation_shc`` are provided, the excess
    Segesman & Liu (1971) neutron excavation term is included in ``dHI_eff``,
    yielding a shallower, more realistic angle in gas sands.

    References:
        Gaymard, R. and Poupon, A. (1968). The Log Analyst, 9(5), 3-12.
        Segesman, F. and Liu, O. (1971). The Excavation Effect. SPWLA 12th
            Annual Logging Symposium, Paper N.
        Ellis, D.V. and Singer, J.M. (2007). Well Logging for Earth Scientists,
            2nd ed., Chapters 10-11.

    Args:
        rho_water (float or np.ndarray, optional): Water/filtrate density (true
            or apparent, matching ``rho_hc``), typically 0.8-1.2 g/cc. Defaults to 1.0.
        rho_hc (float or np.ndarray, optional): Hydrocarbon density (true or
            apparent, matching ``rho_water``). Defaults to 0.3.
        HI_hc (float or np.ndarray, optional): Hydrogen Index of the hydrocarbon
            (gas: 0.2-0.7, oil: 0.8-1.0). If None, estimated via ``min(2.2 * rho_hc, 1.0)``.
        HI_water (float or np.ndarray, optional): Hydrogen Index of the filtrate /
            formation water (v/v). Defaults to 1.0 (fresh water).
        excavation_phi (float or np.ndarray, optional): Representative porosity (v/v)
            for optional Segesman-Liu excavation adjustment. Defaults to None (disabled).
        excavation_shc (float or np.ndarray, optional): Representative flushed-zone
            HC saturation (v/v) for optional Segesman-Liu excavation adjustment.
        lithology_coeff (float, optional): Segesman-Liu lithology coefficient K
            (1.00 sandstone, 1.046 limestone, 1.173 dolomite). Defaults to 1.0.

    Returns:
        float or np.ndarray: The hydrocarbon correction angle in degrees (90 for
            dHI_eff = 0, > 90 when HI_hc > HI_water).
    """
    rho_w_arr = np.asarray(rho_water, dtype=float)
    rho_h_arr = np.asarray(rho_hc, dtype=float)
    hi_w_arr = np.asarray(HI_water, dtype=float)
    if HI_hc is None:
        hi_h_arr = np.minimum(2.2 * rho_h_arr, 1.0)
    else:
        hi_h_arr = np.asarray(HI_hc, dtype=float)

    d_hi = hi_w_arr - hi_h_arr
    if excavation_phi is not None and excavation_shc is not None:
        phi_e = np.maximum(np.asarray(excavation_phi, dtype=float), 0.0)
        shc_e = np.clip(np.asarray(excavation_shc, dtype=float), 0.0, 1.0)
        denom_e = phi_e * shc_e
        hi_mix = (1.0 - shc_e) * hi_w_arr + shc_e * hi_h_arr
        base_ex = (
            float(lithology_coeff)
            * np.maximum(1.0 - hi_w_arr, 0.0)
            * (2.0 * phi_e**2 * hi_w_arr + 0.04 * phi_e)
        )
        raw_ex = (
            float(lithology_coeff)
            * np.maximum(1.0 - hi_mix, 0.0)
            * (2.0 * phi_e**2 * hi_mix + 0.04 * phi_e)
        )
        ex_delta = np.maximum(raw_ex - base_ex, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            d_hi = d_hi + np.where(denom_e > 1e-6, ex_delta / denom_e, 0.0)

    return np.degrees(np.arctan2(rho_w_arr - rho_h_arr, d_hi))


def invaded_zone_hc_correction(
    nphi,
    rhob,
    vsh_gr,
    rho_hc,
    rho_mf,
    salinity_ppm,
    dry_sand_point,
    dry_clay_point,
    hc_flag,
    lithology_coeff=1.0,
    target_mode="bulk",
    mud_type="WBM",
    hi_mf=None,
    dry_silt_point=(),
    model="sand_shale",
    hi_hc=None,
    hc_fluid_type="auto",
    max_shc=1.0,
    shale_cutoff=None,
    water_point=None,
):
    """Correct NPHI/RHOB using self-consistent invaded-zone saturation iteration.

    The invaded-zone hydrocarbon saturation $S_{hi}=1-S_{xo}$ is searched
    from 0 to ``max_shc`` in 0.01 increments. For each candidate ``S_hi``:
      1. Self-consistent porosity $\\phi(S_{hi})$ is solved from clay-adjusted
         matrix density and the apparent electron density of the mixed flushed-
         zone fluid
         $\\rho_{fl,app}(S_{hi})=(1-S_{hi})\\rho_{mf,app}+S_{hi}\\rho_{hc,app}$.
      2. Bulk density restoration is
         $\\Delta RHOB=\\phi(S_{hi})S_{hi}(\\rho_{mf,app}-\\rho_{hc,app})$.
      3. Freshwater-calibrated neutron restoration is
         $\\Delta NPHI=\\phi(S_{hi})S_{hi}(HI_{mf}-HI_{hc})
         +\\Delta\\phi_{Nex}(S_{hi})$,
         where $\\Delta\\phi_{Nex}$ is the excess Segesman & Liu (1971) excavation
         effect above the 100%-filtrate baseline.
      4. The candidate minimizing
         $|V_{sh,DN}(NPHI+\\Delta NPHI,RHOB+\\Delta RHOB)-V_{sh,GR}|$
         is selected.

    Apparent electron densities for both mud filtrate (WBM brine or OBM/SBM
    base oil) and hydrocarbon (honoring ``hc_fluid_type``) come from the
    shared Ellis & Singer (2007) / Schlumberger (1989) electron-density
    equations in `quick_pp.fluid_type`, guaranteeing zero phantom shift when
    filtrate and hydrocarbon properties are identical.

    References:
        Gaymard, R. and Poupon, A. (1968). The Log Analyst, 9(5), 3-12.
        Segesman, F. and Liu, O. (1971). The Excavation Effect. SPWLA 12th
            Annual Logging Symposium, Paper N.
        Ellis, D.V. and Singer, J.M. (2007). Well Logging for Earth Scientists,
            2nd ed., Chapters 10-11.
        Schlumberger (1989). Log Interpretation Principles/Applications, Ch. 5.
    """
    target_mode = str(target_mode).strip().lower()
    if target_mode not in ("bulk", "solid"):
        raise ValueError("target_mode must be 'bulk' or 'solid'")
    mud_str = str(mud_type or "WBM").strip().upper()
    is_obm = mud_str in ("OBM", "SBM")
    model_str = str(model or "sand_shale").strip().lower()
    ft_str = str(hc_fluid_type or "auto").strip().lower()
    if ft_str not in ("auto", "gas", "oil"):
        raise ValueError("hc_fluid_type must be 'auto', 'gas', or 'oil'.")
    if not np.isfinite(max_shc) or not (0.0 < float(max_shc) <= 1.0):
        raise ValueError("max_shc must be in (0, 1].")

    nphi = np.asarray(nphi, dtype=float)
    rhob = np.asarray(rhob, dtype=float)
    rho_hc = np.broadcast_to(np.asarray(rho_hc, dtype=float), nphi.shape)
    rho_mf_arr = np.broadcast_to(np.asarray(rho_mf, dtype=float), nphi.shape)
    vsh_gr = np.broadcast_to(np.asarray(vsh_gr, dtype=float), nphi.shape)
    hc_flag = np.broadcast_to(np.asarray(hc_flag, dtype=bool), nphi.shape)
    if nphi.ndim != 1 or rhob.shape != nphi.shape:
        raise ValueError("nphi and rhob must be matching one-dimensional arrays.")
    finite_rho_mf = rho_mf_arr[np.isfinite(rho_mf_arr)]
    if finite_rho_mf.size == 0 or np.any(finite_rho_mf <= 0):
        raise ValueError("Mud-filtrate density must be finite and positive.")
    rho_mf_med = float(np.median(finite_rho_mf))
    rho_mf_clean = np.where(np.isfinite(rho_mf_arr), rho_mf_arr, rho_mf_med)
    if not np.isfinite(salinity_ppm) or not 0 <= salinity_ppm <= 1_000_000:
        raise ValueError("Mud-filtrate salinity must be between 0 and 1,000,000 ppm.")
    if not np.isfinite(lithology_coeff) or lithology_coeff < 0:
        raise ValueError("lithology_coeff must be finite and non-negative.")
    if np.any(rho_hc[np.isfinite(rho_hc)] < 0):
        raise ValueError("Hydrocarbon density must be non-negative.")

    target_vsh = np.clip(vsh_gr, 0.0, 1.0)
    target_vsh = np.where(np.isfinite(target_vsh), target_vsh, 0.0)
    hc_flag = hc_flag & np.isfinite(rho_hc) & np.isfinite(nphi) & np.isfinite(rhob)
    if shale_cutoff is not None:
        hc_flag = hc_flag & (target_vsh < float(shale_cutoff))

    salinity = 0.0 if is_obm else float(salinity_ppm) / 1_000_000.0
    if hi_mf is not None:
        hw_arr = np.broadcast_to(np.asarray(hi_mf, dtype=float), nphi.shape)
        finite_hw = hw_arr[np.isfinite(hw_arr)]
        if finite_hw.size == 0 or np.any(finite_hw <= 0):
            raise ValueError("Mud-filtrate hydrogen index must be positive.")
        hw_med = float(np.median(finite_hw))
        hw = np.where(np.isfinite(hw_arr), hw_arr, hw_med)
    elif is_obm:
        hw = np.ones_like(nphi, dtype=float)
        hw_med = 1.0  # OBM/SBM base oil HI is ~1.0 even when rho_mf ~ 0.78-0.85 g/cc
    else:
        hw = rho_mf_clean * (1.0 - salinity)
        if np.any(hw <= 0):
            raise ValueError("Mud-filtrate hydrogen index must be positive.")
        hw_med = float(np.median(hw))

    tri_fluid_pt = (
        (float(water_point[0]), float(water_point[1]))
        if (
            water_point is not None
            and len(water_point) == 2
            and all(v is not None and np.isfinite(v) for v in water_point)
        )
        else (hw_med, rho_mf_med)
    )

    # Resolve effective shale endpoint for SSC models (Silt boundary intersection)
    eff_clay_pt = (float(dry_clay_point[0]), float(dry_clay_point[1]))
    if (
        model_str == "ssc"
        and dry_silt_point is not None
        and len(dry_silt_point) == 2
        and all(v is not None for v in dry_silt_point)
    ):
        sand_pt = (float(dry_sand_point[0]), float(dry_sand_point[1]))
        silt_pt = (float(dry_silt_point[0]), float(dry_silt_point[1]))
        b_eff = line_intersection((sand_pt, eff_clay_pt), (tri_fluid_pt, silt_pt))
        if all(np.isfinite(coord) for coord in b_eff):
            eff_clay_pt = (float(b_eff[0]), float(b_eff[1]))

    hh_default = np.asarray(
        estimate_hc_hydrogen_index(rho_hc, fluid_type=ft_str), dtype=float
    )
    if hi_hc is not None:
        hh_in = np.broadcast_to(np.asarray(hi_hc, dtype=float), nphi.shape)
        hh = np.where(np.isfinite(hh_in), hh_in, hh_default)
    else:
        hh = hh_default

    # Consistent apparent electron densities for both mud filtrate and hydrocarbon
    rho_mf_app = (
        hydrocarbon_apparent_density(rho_mf_clean, fluid_type="oil")
        if is_obm
        else brine_apparent_density(rho_mf_clean, salinity * 1_000_000.0)
    )
    rho_hc_app = hydrocarbon_apparent_density(rho_hc, fluid_type=ft_str)
    coeff_a = rho_mf_app - rho_hc_app
    # Freshwater-calibrated NPHI contrast (no spurious / hw division)
    coeff_b = hw - hh

    rho_sand = float(dry_sand_point[1])
    rho_clay = float(dry_clay_point[1])
    matrix_density = (1.0 - target_vsh) * rho_sand + target_vsh * rho_clay
    if np.any(np.abs(matrix_density - rho_mf_clean) < 1e-8):
        raise ValueError("Matrix density must differ from mud-filtrate density.")

    corrected_nphi = nphi.copy()
    corrected_rhob = rhob.copy()
    selected_saturation = np.full(nphi.shape, np.nan, dtype=float)
    best_error = np.full(nphi.shape, np.inf, dtype=float)
    best_angle = np.full(nphi.shape, np.nan, dtype=float)

    n_steps = max(int(round(float(max_shc) * 100.0)), 1)
    sat_grid = np.linspace(0.0, float(max_shc), n_steps + 1)

    for saturation in sat_grid:
        rho_fl_cand = (1.0 - saturation) * rho_mf_app + saturation * rho_hc_app
        phi_cand = np.clip(
            (matrix_density - rhob) / np.maximum(matrix_density - rho_fl_cand, 0.1),
            0.0,
            0.60,
        )
        mixed_hi = saturation * hh + (1.0 - saturation) * hw
        delta_rhob = coeff_a * phi_cand * saturation
        # Segesman & Liu (1971) excavation excess above 100% mud-filtrate baseline
        base_excavation = (
            lithology_coeff
            * np.maximum(1.0 - hw, 0.0)
            * (2.0 * phi_cand**2 * hw + 0.04 * phi_cand)
        )
        raw_excavation = (
            lithology_coeff
            * np.maximum(1.0 - mixed_hi, 0.0)
            * (2.0 * phi_cand**2 * mixed_hi + 0.04 * phi_cand)
        )
        excavation = np.maximum(raw_excavation - base_excavation, 0.0)
        delta_nphi = coeff_b * phi_cand * saturation + excavation
        candidate_nphi = nphi + delta_nphi
        candidate_rhob = rhob + delta_rhob
        phi, vcl = nd_triangle_coords(
            candidate_nphi,
            candidate_rhob,
            dry_sand_point,
            eff_clay_pt,
            tri_fluid_pt,
        )
        candidate_vsh = (
            vcl
            if target_mode == "bulk"
            else np.divide(
                vcl,
                1.0 - phi,
                out=np.full_like(vcl, np.nan, dtype=float),
                where=np.abs(1.0 - phi) > 1e-12,
            )
        )
        error = np.abs(candidate_vsh - target_vsh)
        better = hc_flag & np.isfinite(error) & (error < best_error)
        corrected_nphi[better] = candidate_nphi[better]
        corrected_rhob[better] = candidate_rhob[better]
        selected_saturation[better] = saturation
        best_error[better] = error[better]
        best_angle[better] = np.degrees(
            np.arctan2(delta_rhob[better], delta_nphi[better])
        )

    return (
        corrected_nphi,
        corrected_rhob,
        selected_saturation,
        best_angle,
    )


def sxo_hc_correction(
    nphi,
    rhob,
    sxo,
    rho_ma=2.65,
    rho_mf=1.0,
    hi_mf=1.0,
    rho_hc=0.25,
    hi_hc=None,
    use_apparent_hc_density: bool = True,
    lithology_coeff: float = 1.0,
    vsh=None,
    rhob_sh=2.70,
    shale_cutoff: float | None = 0.50,
    mud_type: str = "WBM",
    salinity_ppm: float = 0.0,
    hc_fluid_type: str = "auto",
):
    """Strip flushed-zone residual hydrocarbons (1 - Sxo) directly from NPHI and RHOB.

    Implements the flushed-zone mixing equations without requiring ``VSH_GR``
    anchoring (suitable for radioactive/feldspathic sands and carbonates):

    * $\\Delta RHOB=\\phi(1-S_{xo})(\\rho_{mf,eff}-\\rho_{hc,eff})$
    * $\\Delta NPHI=\\phi(1-S_{xo})(HI_{mf}-HI_{hc})+\\Delta\\phi_{Nex}$

    When ``use_apparent_hc_density=True``, BOTH ``rho_mf`` and ``rho_hc`` are
    converted to Compton density-tool apparent electron densities via
    `brine_apparent_density` (WBM) and `hydrocarbon_apparent_density` (OBM
    filtrate and HC, honoring ``hc_fluid_type``), guaranteeing zero phantom
    shift when OBM base-oil filtrate matches in-situ oil density and allowing
    physically negative apparent gas densities at low pressure.

    ``Sxo`` is clamped to ``[0, 1]`` and ``delta_phi_Nex`` is the Segesman &
    Liu (1971) excavation excess above the filtrate baseline. Confirmed water
    zones (``Sxo >= 1.0``) and non-reservoir shales (``vsh >= shale_cutoff``)
    are returned unchanged.

    References:
        Gaymard, R. and Poupon, A. (1968). The Log Analyst, 9(5), 3-12.
        Segesman, F. and Liu, O. (1971). The Excavation Effect. SPWLA 12th
            Annual Logging Symposium, Paper N.
        Ellis, D.V. and Singer, J.M. (2007). Well Logging for Earth Scientists,
            2nd ed., Chapters 10-11.
        Schlumberger (1989). Log Interpretation Principles/Applications, Ch. 5.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            ``(nphi_corr, rhob_corr, hc_flag, shc_inv)``.
    """
    nphi_arr = np.asarray(nphi, dtype=float)
    rhob_arr = np.asarray(rhob, dtype=float)
    shape = nphi_arr.shape
    sxo_arr = np.clip(np.broadcast_to(np.asarray(sxo, dtype=float), shape), 0.0, 1.0)
    shc = 1.0 - sxo_arr

    mud_str = str(mud_type or "WBM").strip().upper()
    is_obm = mud_str in ("OBM", "SBM")
    ft_str = str(hc_fluid_type or "auto").strip().lower()
    if ft_str not in ("auto", "gas", "oil"):
        raise ValueError("hc_fluid_type must be 'auto', 'gas', or 'oil'.")

    rho_ma_arr = np.broadcast_to(np.asarray(rho_ma, dtype=float), shape)
    rho_mf_arr = np.broadcast_to(np.asarray(rho_mf, dtype=float), shape)
    hi_mf_arr = np.broadcast_to(np.asarray(hi_mf, dtype=float), shape)
    rho_hc_arr = np.broadcast_to(np.asarray(rho_hc, dtype=float), shape)
    if hi_hc is None:
        hi_hc_arr = np.asarray(
            estimate_hc_hydrogen_index(rho_hc_arr, fluid_type=ft_str), dtype=float
        )
    else:
        hi_hc_arr = np.broadcast_to(np.asarray(hi_hc, dtype=float), shape)

    if use_apparent_hc_density:
        # Consistent Schlumberger/Ellis-Singer apparent electron density for BOTH
        # mud filtrate and hydrocarbon (no 0.0 floor on low-pressure gas).
        rho_mf_eff = (
            hydrocarbon_apparent_density(rho_mf_arr, fluid_type="oil")
            if is_obm
            else brine_apparent_density(rho_mf_arr, float(salinity_ppm or 0.0))
        )
        rho_hc_eff = hydrocarbon_apparent_density(rho_hc_arr, fluid_type=ft_str)
    else:
        rho_mf_eff = rho_mf_arr
        rho_hc_eff = rho_hc_arr

    if vsh is not None:
        vsh_arr = np.clip(
            np.broadcast_to(np.asarray(vsh, dtype=float), shape), 0.0, 1.0
        )
        vsh_clean = np.where(np.isfinite(vsh_arr), vsh_arr, 0.0)
        rhob_sh_arr = np.broadcast_to(np.asarray(rhob_sh, dtype=float), shape)
        rho_ma_eff = (1.0 - vsh_clean) * rho_ma_arr + vsh_clean * rhob_sh_arr
    else:
        vsh_arr = None
        rho_ma_eff = rho_ma_arr

    rho_fl = sxo_arr * rho_mf_eff + shc * rho_hc_eff
    denom = np.maximum(rho_ma_eff - rho_fl, 0.1)
    phi = np.clip((rho_ma_eff - rhob_arr) / denom, 0.0, 0.60)

    mixed_hi = sxo_arr * hi_mf_arr + shc * hi_hc_arr
    base_exc = (
        float(lithology_coeff)
        * np.maximum(1.0 - hi_mf_arr, 0.0)
        * (2.0 * phi**2 * hi_mf_arr + 0.04 * phi)
    )
    raw_exc = (
        float(lithology_coeff)
        * np.maximum(1.0 - mixed_hi, 0.0)
        * (2.0 * phi**2 * mixed_hi + 0.04 * phi)
    )
    exc = np.maximum(raw_exc - base_exc, 0.0)

    delta_rhob = phi * shc * (rho_mf_eff - rho_hc_eff)
    delta_nphi = phi * shc * (hi_mf_arr - hi_hc_arr) + exc

    active = (
        np.isfinite(nphi_arr)
        & np.isfinite(rhob_arr)
        & np.isfinite(sxo_arr)
        & (shc > 1e-4)
        & (phi > 1e-4)
    )
    if vsh_arr is not None and shale_cutoff is not None:
        active = active & (~np.isfinite(vsh_arr) | (vsh_arr < float(shale_cutoff)))

    nphi_corr = np.where(active, nphi_arr + delta_nphi, nphi_arr)
    rhob_corr = np.where(active, rhob_arr + delta_rhob, rhob_arr)
    hc_flag = active.astype(float)
    shc_out = np.where(active, shc, np.nan)
    return nphi_corr, rhob_corr, hc_flag, shc_out


def den_correction_params_from_endpoints(
    dry_sand_point: tuple, dry_clay_point: tuple, rho_water: float = 1.0
):
    """Derive `den_correction` parameters consistent with crossplot endpoints.

    Maps the dry sand (A), dry clay (C) and water (rho_water) crossplot points to
    ``(rho_ma, phin_sh, phid_sh)`` such that `den_correction` reproduces the
    linear three-component (matrix-clay-water) mixing model exactly, with
    ``vsh_gr`` interpreted as bulk clay volume.

    Args:
        dry_sand_point (tuple): (NPHI, RHOB) of the dry matrix point.
        dry_clay_point (tuple): (NPHI, RHOB) of the dry clay point.
        rho_water (float, optional): Water density in g/cc. Defaults to 1.0.

    Returns:
        tuple[float, float, float]: ``(rho_ma, phin_sh, phid_sh)``.
    """
    nphi_sand, rho_sand = float(dry_sand_point[0]), float(dry_sand_point[1])
    nphi_clay, rho_clay = float(dry_clay_point[0]), float(dry_clay_point[1])
    rho_w = float(rho_water)
    if abs(1.0 - nphi_sand) < 1e-6:
        raise ValueError("Dry sand NPHI must differ from 1.0")
    rho_ma = (rho_sand - nphi_sand * rho_w) / (1.0 - nphi_sand)
    if abs(rho_ma - rho_w) < 1e-6:
        raise ValueError("Matrix density must differ from water density")
    phid_sh = (rho_ma - rho_clay) / (rho_ma - rho_w)
    return rho_ma, nphi_clay, phid_sh


def den_correction(
    nphi,
    gr=None,
    vsh_gr=None,
    phin_sh=0.35,
    phid_sh=0.05,
    rho_ma=2.68,
    rho_water=1.0,
    alpha=0.05,
):
    """Reconstruct bulk density from neutron porosity and gamma-ray shale volume.

    Assumes
    $V_{sh,GR}=V_{sh,DN}=(\\phi_{n}-\\phi_d)/(\\phi_{n,sh}-\\phi_{d,sh})$
    and solves for
    density porosity, then converts it to bulk density. Intended for bad-hole
    (washout) RHOB reconstruction in **water-bearing** intervals.

    Important:
        * ``vsh_gr`` is interpreted as **bulk** clay volume.
        * ``nphi`` must be water-filled or already **hydrocarbon-corrected**
          (e.g. NPHI_HC). Gas-depressed NPHI yields an artificially high RHOB
          (in clean sand $\\phi_d=\\phi_n$).
        * Use `den_correction_params_from_endpoints` to derive
          ``rho_ma``, ``phin_sh`` and ``phid_sh`` consistent with the
          neutron-density crossplot endpoints.

    Args:
        nphi (np.ndarray or float): Neutron porosity log in fraction (water-filled or HC-corrected).
        gr (np.ndarray or float, optional): Gamma ray log in GAPI. Only used when vsh_gr is None.
        vsh_gr (np.ndarray or float, optional): Pre-calculated bulk Vshale from gamma ray. If None, it is
            estimated from ``gr``. Defaults to None.
        phin_sh (float, optional): Neutron porosity of shale. Defaults to .35.
        phid_sh (float, optional): Density porosity of shale. Defaults to .05.
        rho_ma (float, optional): Matrix density. Defaults to 2.68.
        rho_water (float, optional): Fluid density. Defaults to 1.0.
        alpha (float, optional): Alpha value for gamma ray normalization if vsh_gr is not provided. Defaults to 0.05.

    Returns:
        np.ndarray or float: Reconstructed bulk density.
    """
    # Estimate vsh_gr
    if vsh_gr is None:
        if gr is None:
            raise ValueError("Either gr or vsh_gr must be provided")
        vsh_gr = estimate_vsh_gr(gr, alpha=alpha)
    if not np.isscalar(nphi) or not np.isscalar(vsh_gr):
        nphi = np.asarray(nphi, dtype=float)
        vsh_gr = np.asarray(vsh_gr, dtype=float)
    # Estimate phid assuming vsh_gr = vsh_dn = (phin - phid) / (phin_sh - phid_sh)
    phid = nphi - (phin_sh - phid_sh) * vsh_gr
    return rho_ma - (rho_ma - rho_water) * phid


def neu_correction(
    rhob,
    gr=None,
    vsh_gr=None,
    phin_sh=0.35,
    phid_sh=0.05,
    rho_ma=2.68,
    rho_water=1.0,
    alpha=0.05,
):
    """Reconstruct water-filled neutron porosity from bulk density and gamma-ray shale volume.

    Exact crossplot-consistent inverse of :func:`den_correction`. Assumes
    $V_{sh,GR}=V_{sh,DN}=(\\phi_n-\\phi_d)/(\\phi_{n,sh}-\\phi_{d,sh})$
    and solves for neutron porosity from density porosity
    $\\phi_d=(\\rho_{ma}-\\rho_b)/(\\rho_{ma}-\\rho_w)$.
    Intended for reconstructing severely washed-out NPHI using a cleanly repaired
    bulk density (e.g. from Sonic/Gardner or washout-tolerant Multivariate Ridge).

    Args:
        rhob (np.ndarray or float): Clean or reconstructed bulk density log in g/cc.
        gr (np.ndarray or float, optional): Gamma ray log in GAPI. Only used when ``vsh_gr`` is None.
        vsh_gr (np.ndarray or float, optional): Pre-calculated bulk Vshale from gamma ray (v/v).
        phin_sh (float, optional): Neutron porosity of shale (v/v). Defaults to 0.35.
        phid_sh (float, optional): Density porosity of shale (v/v). Defaults to 0.05.
        rho_ma (float, optional): Matrix density (g/cc). Defaults to 2.68.
        rho_water (float, optional): Fluid density (g/cc). Defaults to 1.0.
        alpha (float, optional): Alpha value for gamma ray normalization if ``vsh_gr`` is None.

    Returns:
        np.ndarray or float: Reconstructed water-filled neutron porosity (v/v).
    """
    if abs(float(rho_ma) - float(rho_water)) < 1e-6:
        raise ValueError("Matrix density must differ from water density")
    if vsh_gr is None:
        if gr is None:
            raise ValueError("Either gr or vsh_gr must be provided")
        vsh_gr = estimate_vsh_gr(gr, alpha=alpha)
    if not np.isscalar(rhob) or not np.isscalar(vsh_gr):
        rhob = np.asarray(rhob, dtype=float)
        vsh_gr = np.asarray(vsh_gr, dtype=float)
    phid = (float(rho_ma) - rhob) / (float(rho_ma) - float(rho_water))
    return phid + (float(phin_sh) - float(phid_sh)) * vsh_gr


def resolve_badhole_nphi_mask(
    badhole_mask,
    coal_mask=None,
    scope: str = "severe_only",
    nphi=None,
    dcali=None,
    nphi_qc_conf=None,
    dcali_threshold: float = 3.5,
    nphi_max: float = 0.45,
    nphi_min: float = -0.05,
    conf_threshold: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve tiered badhole masks for NPHI reconstruction vs. mild badhole preservation.

    Because neutron logs (~8–12 in DOI) tolerate mild rugosity and DRHO-only pad standoff
    better than pad density (~2–4 in DOI), ``scope="severe_only"`` (default) restricts full
    synthetic NPHI replacement to intervals showing severe washout (``DCALI >= dcali_threshold``),
    pad/borehole-inflated NPHI bounds (``NPHI > nphi_max``, ``NPHI < nphi_min``, or NaN),
    or low environmental QC confidence (``NPHI_QC_CONF < conf_threshold``).

    Args:
        badhole_mask (array-like of bool): Master badhole flag mask.
        coal_mask (array-like of bool, optional): Coal seam mask (always excluded).
        scope (str, optional): ``"severe_only"`` (default), ``"all_badhole"``, or ``"rhob_only"``.
        nphi (array-like, optional): Neutron porosity curve (v/v).
        dcali (array-like, optional): Differential caliper ``CALI - BS`` (in).
        nphi_qc_conf (array-like, optional): Environmental QC confidence for NPHI in ``[0, 1]``.
        dcali_threshold (float, optional): Caliper enlargement threshold for severe NPHI washout (in).
        nphi_max (float, optional): Upper NPHI bound indicating borehole fluid inflation (v/v).
        nphi_min (float, optional): Lower physical NPHI bound (v/v).
        conf_threshold (float, optional): Minimum NPHI QC confidence before synthetic replacement.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(active_nphi_bh, mild_bh)`` boolean masks.
    """
    bh = np.asarray(badhole_mask, dtype=bool).ravel()
    n = bh.size
    if coal_mask is not None:
        coal = np.asarray(coal_mask, dtype=bool).ravel()
        if coal.size != n:
            coal = np.broadcast_to(coal, (n,)).astype(bool)
    else:
        coal = np.zeros(n, dtype=bool)

    active_rhob_bh = bh & (~coal)
    scope_norm = (scope or "severe_only").strip().lower()
    if scope_norm in ("rhob_only", "none", "off", "disabled"):
        return np.zeros(n, dtype=bool), active_rhob_bh.copy()
    if scope_norm in ("all_badhole", "all", "full"):
        return active_rhob_bh.copy(), np.zeros(n, dtype=bool)
    if scope_norm not in ("severe_only", "severe"):
        raise ValueError(
            f"Unsupported badhole NPHI scope '{scope}'. "
            "Expected one of: 'severe_only', 'all_badhole', 'rhob_only'."
        )

    severe = np.zeros(n, dtype=bool)
    if dcali is not None:
        dc = np.asarray(dcali, dtype=float).ravel()
        if dc.size == n:
            severe |= np.isfinite(dc) & (dc >= float(dcali_threshold))
    if nphi is not None:
        np_arr = np.asarray(nphi, dtype=float).ravel()
        if np_arr.size == n:
            severe |= (
                (~np.isfinite(np_arr))
                | (np_arr > float(nphi_max))
                | (np_arr < float(nphi_min))
            )
    if nphi_qc_conf is not None:
        conf = np.asarray(nphi_qc_conf, dtype=float).ravel()
        if conf.size == n:
            severe |= np.isfinite(conf) & (conf < float(conf_threshold))

    active_nphi_bh = active_rhob_bh & severe
    mild_bh = active_rhob_bh & (~active_nphi_bh)
    return active_nphi_bh, mild_bh


def _fit_predict_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    alpha: float = 1.0,
    robust: bool = True,
    huber_iters: int = 5,
) -> np.ndarray:
    """Fit a robustly standardized L2-regularized linear model (1D or 2D) with Huber IRLS.

    Uses median/IQR feature scaling and optional Huber iteratively reweighted least squares
    so unflagged micro-washouts, tight streaks, or shoulder spikes inside ``BADHOLE == 0``
    do not pull regression slopes.
    """
    center = np.median(X_train, axis=0)
    q75, q25 = np.percentile(X_train, [75, 25], axis=0)
    scale = (q75 - q25) / 1.349
    std = np.std(X_train, axis=0)
    scale = np.where(scale > 1e-6, scale, np.where(std > 1e-6, std, 1.0))

    Z_tr = (X_train - center) / scale
    Z_ev = (X_eval - center) / scale

    n_samples, n_feat = Z_tr.shape
    reg = max(float(alpha), 1e-6) * np.eye(n_feat, dtype=float)
    w = np.ones(n_samples, dtype=float)

    def _solve_weighted(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            w_norm = np.full(n_samples, 1.0 / max(n_samples, 1), dtype=float)
        else:
            w_norm = weights / w_sum
        if y_train.ndim == 1:
            y_m = float(np.sum(w_norm * y_train))
            y_c = y_train - y_m
        else:
            y_m = np.sum(w_norm[:, None] * y_train, axis=0)
            y_c = y_train - y_m
        z_m = np.sum(w_norm[:, None] * Z_tr, axis=0)
        Z_c = Z_tr - z_m
        Zw = Z_c * weights[:, None]
        lhs = Zw.T @ Z_c + reg
        rhs = Zw.T @ y_c
        try:
            c = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            c, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
        intercept = y_m - z_m @ c
        return intercept, c

    intercept, coef = _solve_weighted(w)
    if robust and n_samples >= max(8, n_feat + 4):
        for _ in range(max(1, int(huber_iters))):
            resid = y_train - (intercept + Z_tr @ coef)
            if resid.ndim > 1:
                # Normalize per-target residual by robust scale (floored by 0.75*std to avoid
                # over-aggressive downweighting of genuine clean-sand / fluid clusters).
                med_r = np.median(resid, axis=0)
                mad_r = 1.4826 * np.median(np.abs(resid - med_r), axis=0)
                std_r = np.std(resid, axis=0)
                sig_r = np.maximum(mad_r, 0.75 * std_r)
                sig_r = np.where(sig_r > 1e-6, sig_r, 1.0)
                r_mag = np.sqrt(np.mean((resid / sig_r) ** 2, axis=1))
                delta = 2.5
            else:
                med_r = float(np.median(resid))
                mad_r = 1.4826 * float(np.median(np.abs(resid - med_r)))
                std_r = float(np.std(resid))
                sig_r = max(mad_r, 0.75 * std_r)
                sig_r = sig_r if sig_r > 1e-6 else 1.0
                r_mag = np.abs(resid)
                delta = 2.5 * sig_r
            w_new = np.where(r_mag <= delta, 1.0, delta / np.maximum(r_mag, 1e-12))
            w_mean = float(np.mean(w_new))
            if w_mean > 1e-6:
                w_new = w_new / w_mean
            if float(np.max(np.abs(w_new - w))) < 1e-3:
                w = w_new
                break
            w = w_new
            intercept, coef = _solve_weighted(w)

    return intercept + Z_ev @ coef


def _count_ood_badhole(
    predictors: list[tuple[str, np.ndarray]],
    good_hole: np.ndarray,
    splice_mask: np.ndarray,
) -> int:
    """Count spliced badhole rows where any physical predictor extrapolates outside [p01, p99]."""
    if not predictors or not np.any(splice_mask) or not np.any(good_hole):
        return 0
    ood = np.zeros(splice_mask.size, dtype=bool)
    for name, arr in predictors:
        if name == "DEPTH":
            continue
        tr_vals = arr[good_hole & np.isfinite(arr)]
        if tr_vals.size < 8:
            continue
        p01, p99 = np.percentile(tr_vals, [1, 99])
        margin = 0.05 * max(float(p99 - p01), 1e-6)
        lo = float(p01) - margin
        hi = float(p99) + margin
        ood |= splice_mask & np.isfinite(arr) & ((arr < lo) | (arr > hi))
    return int(ood.sum())


_USM_PER_USFT = 3.28084


def _normalize_sonic_usft(
    arr: np.ndarray | None,
    *,
    is_shear: bool = False,
    dt_unit: str = "auto",
) -> tuple[np.ndarray | None, float, bool]:
    """Normalize sonic slowness array to us/ft, returning ``(arr_usft, scale_to_orig, is_metric)``.

    Metric ``us/m`` logs are detected explicitly from ``dt_unit`` or automatically when the
    median positive slowness exceeds ``220 us/ft`` (compressional) or ``450 us/ft`` (shear).
    """
    if arr is None:
        return None, 1.0, False
    a = np.asarray(arr, dtype=float).ravel()
    unit_norm = str(dt_unit or "auto").strip().lower()
    if unit_norm in ("us/m", "µs/m", "usm", "metric"):
        is_metric = True
    elif unit_norm in ("us/ft", "µs/ft", "usft", "imperial"):
        is_metric = False
    else:
        pos = a[np.isfinite(a) & (a > 0.0)]
        thresh = 450.0 if is_shear else 220.0
        is_metric = bool(pos.size > 0 and float(np.median(pos)) > thresh)
    if is_metric:
        return a / _USM_PER_USFT, _USM_PER_USFT, True
    return a.copy(), 1.0, False


def _detect_dtc_cycle_skip_usft(
    dtc_usft: np.ndarray,
    *,
    rhob: np.ndarray | None = None,
    washout: np.ndarray | None = None,
    mud_dt_threshold: float = 180.0,
) -> np.ndarray:
    """Detect compressional sonic cycle skips and mud arrivals on a ``us/ft`` array."""

    return np.asarray(
        detect_sonic_cycle_skip(
            dtc_usft,
            rhob=rhob,
            washout=washout,
            dt_unit="us/ft",
            mud_dt_threshold=mud_dt_threshold,
        ),
        dtype=bool,
    ).ravel()


def _infer_depth_step_and_taper(
    depth: np.ndarray | None,
    n: int,
    taper_depth_ft: float,
) -> tuple[np.ndarray, float, float]:
    """Return monotonic depth coordinate array, sample step ``dz``, and physical taper length."""
    if depth is not None:
        z_arr = np.asarray(depth, dtype=float).ravel()
        if z_arr.size == n and np.isfinite(z_arr).sum() >= 2:
            z_fin = z_arr[np.isfinite(z_arr)]
            diffs = np.abs(np.diff(z_fin))
            pos_diffs = diffs[diffs > 1e-6]
            dz = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.5
            # Detect metric depths (typical 0.1–0.2 m sampling & max depth < 5500 m)
            z_max = float(np.nanmax(np.abs(z_fin)))
            is_metric = dz < 0.22 and z_max < 5500.0
            taper_len = max(
                float(taper_depth_ft) * (0.3048 if is_metric else 1.0),
                2.0 * dz,
            )
            # Fill any isolated NaN depths linearly by index for distance math
            if not np.all(np.isfinite(z_arr)):
                idx = np.arange(n, dtype=float)
                ok = np.isfinite(z_arr)
                z_arr = np.interp(idx, idx[ok], z_arr[ok])
            return z_arr, dz, taper_len
    dz = 0.5
    z_arr = np.arange(n, dtype=float) * dz
    taper_len = max(float(taper_depth_ft), 2.0 * dz)
    return z_arr, dz, taper_len


def anchor_and_splice_curve(
    raw: np.ndarray,
    syn: np.ndarray,
    splice_mask: np.ndarray,
    *,
    anchor_syn: np.ndarray | None = None,
    depth: np.ndarray | None = None,
    badhole_mask: np.ndarray | None = None,
    coal_mask: np.ndarray | None = None,
    tight_mask: np.ndarray | None = None,
    imputed_mask: np.ndarray | None = None,
    drho: np.ndarray | None = None,
    dcali: np.ndarray | None = None,
    gr: np.ndarray | None = None,
    dtc: np.ndarray | None = None,
    splice_mode: str = "anchored_taper",
    taper_depth_ft: float = 3.0,
    max_anchor_search_ft: float = 3.0,
    cv_rmse: float | None = None,
    default_max_shift: float = 0.18,
    edge_warn_threshold: float = 0.08,
    clip_bounds: tuple[float, float] | None = None,
    feather_pts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Splice ``syn`` into ``raw`` strictly inside ``splice_mask`` with clean shoulder residual tie-in.

    In ``"anchored_taper"`` mode (default), verified gauge-hole samples outside ``splice_mask``
    are never modified. For each contiguous repaired interval ``[i0, i1]``, the local model
    residual ``r = raw - syn`` is evaluated at the nearest clean good-hole anchor above and/or
    below, attenuated across sharp bed boundaries (using ``GR``/``DTC`` similarity), capped at
    ``max(2.5 * cv_rmse, default_max_shift)``, and smoothly tapered strictly *inside* the
    repaired interval over physical depth ``taper_depth_ft``.

    Returns:
        tuple[np.ndarray, dict]: ``(spliced_curve, edge_qc_dict)`` where ``edge_qc_dict``
        contains ``max_edge_step``, ``median_edge_step``, ``discontinuous_edges_count``,
        ``anchored_edges_count``, ``splice_mode``, and ``anchor_weight`` (per-sample ``[0, 1]``).
    """
    raw_arr = np.asarray(raw, dtype=float).ravel()
    syn_arr = np.asarray(syn, dtype=float).ravel()
    ref_syn = (
        np.asarray(anchor_syn, dtype=float).ravel()
        if anchor_syn is not None and np.asarray(anchor_syn).size == raw_arr.size
        else syn_arr
    )
    mask = np.asarray(splice_mask, dtype=bool).ravel() & np.isfinite(syn_arr)
    n = raw_arr.size

    mode_norm = str(splice_mode or "anchored_taper").strip().lower()
    if mode_norm not in ("anchored_taper", "hard_splice"):
        mode_norm = "anchored_taper"

    anchor_weight = np.zeros(n, dtype=float)
    if n == 0 or not np.any(mask):
        return raw_arr.copy(), {
            "splice_mode": mode_norm,
            "taper_depth_ft": float(taper_depth_ft),
            "max_edge_step": None,
            "median_edge_step": None,
            "discontinuous_edges_count": 0,
            "anchored_edges_count": 0,
            "anchor_weight": anchor_weight,
        }

    def _opt_bool(v) -> np.ndarray:
        if v is None:
            return np.zeros(n, dtype=bool)
        a = np.asarray(v, dtype=bool).ravel()
        return a if a.size == n else np.zeros(n, dtype=bool)

    def _opt_flt(v) -> np.ndarray | None:
        if v is None:
            return None
        a = np.asarray(v, dtype=float).ravel()
        return a if a.size == n else None

    z_arr, dz, taper_len = _infer_depth_step_and_taper(depth, n, taper_depth_ft)
    search_len = max(
        float(max_anchor_search_ft) * (taper_len / max(float(taper_depth_ft), 1e-6))
        if taper_depth_ft > 0
        else 3.0 * dz,
        2.0 * dz,
    )

    if mode_norm == "hard_splice":
        out = _apply_feather_splice(raw_arr, syn_arr, mask, feather_pts=feather_pts)
        anchored_edges = 0
    else:
        out = raw_arr.copy()
        bh_b = _opt_bool(badhole_mask)
        coal_b = _opt_bool(coal_mask)
        tight_b = _opt_bool(tight_mask)
        imp_b = _opt_bool(imputed_mask)
        drho_f = _opt_flt(drho)
        dcali_f = _opt_flt(dcali)
        gr_f = _opt_flt(gr)
        dtc_f = _opt_flt(dtc)

        anchor_fallback = (
            (~mask) & np.isfinite(raw_arr) & np.isfinite(ref_syn) & (~coal_b)
        )
        anchor_strict = anchor_fallback & (~bh_b) & (~tight_b) & (~imp_b)
        if drho_f is not None:
            anchor_strict &= (~np.isfinite(drho_f)) | (np.abs(drho_f) <= 0.10)
        if dcali_f is not None:
            anchor_strict &= (~np.isfinite(dcali_f)) | (dcali_f <= 1.0)

        r_cap = float(default_max_shift)
        if cv_rmse is not None and np.isfinite(cv_rmse) and cv_rmse > 0:
            r_cap = max(r_cap, 2.5 * float(cv_rmse))

        def _find_anchor(edge_idx: int, step: int) -> int | None:
            z_edge = z_arr[edge_idx]
            # Prefer immediate neighbor if it is strictly gauge-clean
            j = edge_idx + step
            if 0 <= j < n and anchor_strict[j]:
                return j
            # Otherwise scan outward within search_len for closest strict anchor
            k = j
            while 0 <= k < n and abs(z_arr[k] - z_edge) <= search_len + 1e-9:
                if anchor_strict[k]:
                    return k
                k += step
            # Fallback to immediate finite non-coal neighbor
            if 0 <= j < n and anchor_fallback[j]:
                return j
            k = j + step
            while 0 <= k < n and abs(z_arr[k] - z_edge) <= search_len + 1e-9:
                if anchor_fallback[k]:
                    return k
                k += step
            return None

        def _attenuated_residual(
            anchor_idx: int, interior_idx: int, step: int
        ) -> float:
            # Blend immediate anchor residual with up to 3 nearby clean samples so single-sample
            # nuclear counting noise does not bias the interior while real formation bias ties cleanly.
            r_edge = float(raw_arr[anchor_idx] - ref_syn[anchor_idx])
            loc_resids = [r_edge]
            for off in (1, 2):
                k = anchor_idx + step * off
                if 0 <= k < n and anchor_strict[k]:
                    loc_resids.append(float(raw_arr[k] - ref_syn[k]))
            r_loc = float(np.median(loc_resids))
            r_raw = 0.5 * r_edge + 0.5 * r_loc
            penalty_sq = 0.0
            if (
                gr_f is not None
                and np.isfinite(gr_f[anchor_idx])
                and np.isfinite(gr_f[interior_idx])
            ):
                penalty_sq += ((gr_f[interior_idx] - gr_f[anchor_idx]) / 35.0) ** 2
            if (
                dtc_f is not None
                and np.isfinite(dtc_f[anchor_idx])
                and np.isfinite(dtc_f[interior_idx])
            ):
                penalty_sq += ((dtc_f[interior_idx] - dtc_f[anchor_idx]) / 20.0) ** 2
            gamma = float(np.exp(-0.5 * penalty_sq))
            return float(np.clip(gamma * r_raw, -r_cap, r_cap))

        anchored_edges = 0
        idx = 0
        while idx < n:
            if not mask[idx]:
                idx += 1
                continue
            end = idx
            while end + 1 < n and mask[end + 1]:
                end += 1

            i_top = _find_anchor(idx, -1)
            i_bot = _find_anchor(end, +1)
            r_top = _attenuated_residual(i_top, idx, -1) if i_top is not None else 0.0
            r_bot = _attenuated_residual(i_bot, end, +1) if i_bot is not None else 0.0
            if i_top is not None:
                anchored_edges += 1
            if i_bot is not None:
                anchored_edges += 1

            seg_z = z_arr[idx : end + 1]
            span = abs(float(seg_z[-1] - seg_z[0]))

            if i_top is not None and i_bot is not None and span <= 2.0 * taper_len:
                z_top = z_arr[i_top]
                z_bot = z_arr[i_bot]
                denom = abs(z_bot - z_top)
                if denom > 1e-9:
                    t = np.clip(np.abs(seg_z - z_top) / denom, 0.0, 1.0)
                else:
                    t = np.linspace(0.0, 1.0, seg_z.size)
                s = 0.5 * (1.0 - np.cos(np.pi * t))
                r_seg = (1.0 - s) * r_top + s * r_bot
                anchor_weight[idx : end + 1] = np.maximum(1.0 - s, s)
            else:
                if i_top is not None:
                    d_top = np.abs(seg_z - z_arr[i_top])
                    w_top = 0.5 * (
                        1.0 + np.cos(np.pi * np.clip(d_top / taper_len, 0.0, 1.0))
                    )
                else:
                    w_top = np.zeros(seg_z.size, dtype=float)
                if i_bot is not None:
                    d_bot = np.abs(z_arr[i_bot] - seg_z)
                    w_bot = 0.5 * (
                        1.0 + np.cos(np.pi * np.clip(d_bot / taper_len, 0.0, 1.0))
                    )
                else:
                    w_bot = np.zeros(seg_z.size, dtype=float)
                r_seg = w_top * r_top + w_bot * r_bot
                anchor_weight[idx : end + 1] = np.maximum(w_top, w_bot)

            vals = syn_arr[idx : end + 1] + r_seg
            if clip_bounds is not None:
                vals = np.clip(vals, float(clip_bounds[0]), float(clip_bounds[1]))
            out[idx : end + 1] = vals
            idx = end + 1

    # Compute unexplained boundary-step QC metrics across every contiguous splice run
    edge_steps: list[float] = []
    idx = 0
    while idx < n:
        if not mask[idx]:
            idx += 1
            continue
        end = idx
        while end + 1 < n and mask[end + 1]:
            end += 1
        if idx > 0 and np.isfinite(out[idx - 1]) and np.isfinite(out[idx]):
            raw_jump = float(out[idx] - out[idx - 1])
            if np.isfinite(ref_syn[idx - 1]) and np.isfinite(syn_arr[idx]):
                syn_jump = float(syn_arr[idx] - ref_syn[idx - 1])
                edge_steps.append(abs(raw_jump - syn_jump))
            else:
                edge_steps.append(abs(raw_jump))
        if end + 1 < n and np.isfinite(out[end + 1]) and np.isfinite(out[end]):
            raw_jump = float(out[end + 1] - out[end])
            if np.isfinite(ref_syn[end + 1]) and np.isfinite(syn_arr[end]):
                syn_jump = float(ref_syn[end + 1] - syn_arr[end])
                edge_steps.append(abs(raw_jump - syn_jump))
            else:
                edge_steps.append(abs(raw_jump))
        idx = end + 1

    if edge_steps:
        max_step = round(float(np.max(edge_steps)), 4)
        med_step = round(float(np.median(edge_steps)), 4)
        n_disc = int(sum(1 for e in edge_steps if e > float(edge_warn_threshold)))
    else:
        max_step = None
        med_step = None
        n_disc = 0

    return out, {
        "splice_mode": mode_norm,
        "taper_depth_ft": float(taper_depth_ft),
        "max_edge_step": max_step,
        "median_edge_step": med_step,
        "discontinuous_edges_count": n_disc,
        "anchored_edges_count": int(anchored_edges),
        "anchor_weight": anchor_weight,
    }


def _apply_feather_splice(
    raw: np.ndarray,
    syn: np.ndarray,
    splice_mask: np.ndarray,
    feather_pts: int = 0,
) -> np.ndarray:
    """Splice ``syn`` into ``raw`` on ``splice_mask`` with optional cosine boundary feathering.

    When ``feather_pts > 0``, blends the immediate ``1..feather_pts`` samples outside each
    contiguous ``splice_mask`` interval (where both ``raw`` and ``syn`` are finite) using a
    cosine weight so step discontinuities at washout shoulders are smoothed.
    """
    out = np.where(splice_mask, syn, raw)
    f_n = max(0, int(feather_pts))
    n = out.size
    if f_n == 0 or n < 3 or not np.any(splice_mask):
        return out

    # Compute distance (in samples) to nearest spliced sample, capped at f_n + 1
    dist = np.full(n, f_n + 1, dtype=int)
    dist[splice_mask] = 0
    for i in range(1, n):
        if dist[i - 1] + 1 < dist[i]:
            dist[i] = dist[i - 1] + 1
    for i in range(n - 2, -1, -1):
        if dist[i + 1] + 1 < dist[i]:
            dist[i] = dist[i + 1] + 1

    edge = (
        (~splice_mask)
        & (dist >= 1)
        & (dist <= f_n)
        & np.isfinite(raw)
        & np.isfinite(syn)
    )
    if np.any(edge):
        w = 0.5 * (1.0 + np.cos(np.pi * dist[edge].astype(float) / float(f_n + 1)))
        out[edge] = w * syn[edge] + (1.0 - w) * raw[edge]
    return out


def _block_cv_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute blind validation metrics (RMSE, MAE, R2, CCC, Pearson r, bias) on finite pairs."""
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    n = int(ok.sum())
    if n == 0:
        return {
            "count": 0,
            "rmse": None,
            "mae": None,
            "r2": None,
            "ccc": None,
            "pearson_r": None,
            "bias": None,
        }
    yt = y_true[ok]
    yp = y_pred[ok]
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - np.sum(err**2) / ss_tot) if ss_tot > 1e-12 else None
    ccc = None
    pearson_r = None
    if n > 1:
        vx = float(np.var(yt))
        vy = float(np.var(yp))
        cxy = float(np.mean((yt - np.mean(yt)) * (yp - np.mean(yp))))
        denom = vx + vy + (float(np.mean(yt)) - float(np.mean(yp))) ** 2
        if denom > 1e-12:
            ccc = float(max(-1.0, min(1.0, 2.0 * cxy / denom)))
        if vx > 1e-12 and vy > 1e-12:
            pearson_r = float(max(-1.0, min(1.0, cxy / np.sqrt(vx * vy))))
    return {
        "count": n,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4) if r2 is not None else None,
        "ccc": round(ccc, 4) if ccc is not None else None,
        "pearson_r": round(pearson_r, 4) if pearson_r is not None else None,
        "bias": round(bias, 4),
    }


def _reconstruct_rhob_multivariate(
    rhob: np.ndarray,
    good_hole: np.ndarray,
    predictors: list[tuple[str, np.ndarray]],
    ridge_alpha: float = 1.0,
    min_train_samples: int = 12,
    rhob_clip: tuple[float, float] = (1.65, 2.98),
    out_full: dict | None = None,
) -> tuple[np.ndarray, list[str], dict] | None:
    """Train a good-hole Ridge regression for RHOB with 5-block depth cross-validation."""
    if not predictors:
        return None

    # Keep predictors that have adequate coverage on good_hole samples
    usable: list[tuple[str, np.ndarray]] = []
    for name, arr in predictors:
        if int((good_hole & np.isfinite(arr)).sum()) >= min_train_samples:
            usable.append((name, arr))
    if not usable:
        return None
    # Do not fit depth alone without at least one physical log curve
    if len(usable) == 1 and usable[0][0] == "DEPTH":
        return None

    X_all = np.column_stack([arr for _, arr in usable])
    row_has_x = np.all(np.isfinite(X_all), axis=1)
    train_mask = good_hole & row_has_x
    train_idx = np.flatnonzero(train_mask)
    if train_idx.size < min_train_samples:
        return None

    # Contiguous 5-block cross-validation (avoids depth-autocorrelation leakage)
    n_blocks = min(5, max(2, train_idx.size // 4))
    blocks = np.array_split(train_idx, n_blocks)
    cv_pred = np.full(train_idx.size, np.nan, dtype=float)
    pos = 0
    for b_idx in range(n_blocks):
        val_i = blocks[b_idx]
        tr_i = np.concatenate([blocks[k] for k in range(n_blocks) if k != b_idx])
        if tr_i.size < max(4, len(usable) + 1) or val_i.size == 0:
            pos += val_i.size
            continue
        preds = _fit_predict_ridge(
            X_all[tr_i], rhob[tr_i], X_all[val_i], alpha=ridge_alpha
        )
        cv_pred[pos : pos + val_i.size] = np.clip(preds, rhob_clip[0], rhob_clip[1])
        pos += val_i.size

    metrics = _block_cv_metrics(rhob[train_idx], cv_pred)

    # Final fit on all good-hole samples for badhole/untrained prediction;
    # preserve true out-of-fold CV predictions on train_idx so RHOB_SYN QC is genuinely blind.
    rhob_syn = np.full_like(rhob, np.nan, dtype=float)
    if row_has_x.any():
        pred_all = _fit_predict_ridge(
            X_all[train_idx], rhob[train_idx], X_all[row_has_x], alpha=ridge_alpha
        )
        rhob_syn[row_has_x] = np.clip(pred_all, rhob_clip[0], rhob_clip[1])
    if out_full is not None:
        out_full["full"] = rhob_syn.copy()
    cv_fin = np.isfinite(cv_pred)
    if np.any(cv_fin):
        rhob_syn[train_idx[cv_fin]] = cv_pred[cv_fin]

    return rhob_syn, [name for name, _ in usable], metrics


def _reconstruct_rhob_gardner(
    rhob: np.ndarray,
    good_hole: np.ndarray,
    dtc: np.ndarray,
    min_train_samples: int = 10,
    rhob_clip: tuple[float, float] = (1.65, 2.98),
    dt_unit: str = "auto",
) -> tuple[np.ndarray, dict, float, float, bool] | None:
    """Reconstruct RHOB from compressional slowness (DTC in us/ft or us/m) via locally calibrated Gardner."""
    dtc_usft, _, _ = _normalize_sonic_usft(dtc, is_shear=False, dt_unit=dt_unit)
    if dtc_usft is None:
        return None
    dtc_ok = np.isfinite(dtc_usft) & (dtc_usft >= 35.0) & (dtc_usft <= 220.0)
    if not dtc_ok.any():
        return None

    # Guard both training and prediction against sonic cycle skips and mud arrivals
    cs_mask = _detect_dtc_cycle_skip_usft(dtc_usft, rhob=rhob, washout=(~good_hole))
    dtc_s = pd.Series(np.where(dtc_ok, dtc_usft, np.nan))
    med_dtc = dtc_s.rolling(window=11, center=True, min_periods=3).median().to_numpy()
    no_cycle_skip = (~cs_mask) & (
        (~np.isfinite(med_dtc)) | ((dtc_usft - med_dtc) <= 25.0)
    )
    dtc_valid = dtc_ok & no_cycle_skip

    train_mask = good_hole & dtc_valid & (rhob > 1.0)
    train_idx = np.flatnonzero(train_mask)

    vp_ft_s = np.where(dtc_valid, 1e6 / np.clip(dtc_usft, 35.0, 220.0), np.nan)
    log_vp = np.where(dtc_valid, np.log(vp_ft_s), np.nan)

    def _fit_ab(idx: np.ndarray) -> tuple[float, float]:
        x = log_vp[idx]
        y = np.log(rhob[idx])
        xm = float(np.mean(x))
        ym = float(np.mean(y))
        denom = float(np.sum((x - xm) ** 2))
        if denom < 1e-8:
            b_val = 0.25
        else:
            b_val = float(np.clip(np.sum((x - xm) * (y - ym)) / denom, 0.05, 0.50))
        log_a = ym - b_val * xm
        return float(np.exp(log_a)), b_val

    if train_idx.size >= min_train_samples:
        calibrated = True
        n_blocks = min(5, max(2, train_idx.size // 4))
        blocks = np.array_split(train_idx, n_blocks)
        cv_pred = np.full(train_idx.size, np.nan, dtype=float)
        pos = 0
        for b_idx in range(n_blocks):
            val_i = blocks[b_idx]
            tr_i = np.concatenate([blocks[k] for k in range(n_blocks) if k != b_idx])
            if tr_i.size < 4 or val_i.size == 0:
                pos += val_i.size
                continue
            a_f, b_f = _fit_ab(tr_i)
            cv_pred[pos : pos + val_i.size] = np.clip(
                a_f * (vp_ft_s[val_i] ** b_f), rhob_clip[0], rhob_clip[1]
            )
            pos += val_i.size
        metrics = _block_cv_metrics(rhob[train_idx], cv_pred)
        a_final, b_final = _fit_ab(train_idx)
    else:
        # Standard Gardner in ft/s: RHOB = 0.23 * Vp(ft/s)^0.25
        calibrated = False
        a_final, b_final = 0.23, 0.25
        eval_idx = np.flatnonzero(good_hole & dtc_valid)
        if eval_idx.size > 0:
            pred_eval = np.clip(
                a_final * (vp_ft_s[eval_idx] ** b_final), rhob_clip[0], rhob_clip[1]
            )
            metrics = _block_cv_metrics(rhob[eval_idx], pred_eval)
        else:
            metrics = _block_cv_metrics(np.array([]), np.array([]))

    rhob_syn = np.full_like(rhob, np.nan, dtype=float)
    rhob_syn[dtc_valid] = np.clip(
        a_final * (vp_ft_s[dtc_valid] ** b_final), rhob_clip[0], rhob_clip[1]
    )
    if calibrated:
        cv_fin = np.isfinite(cv_pred)
        if np.any(cv_fin):
            rhob_syn[train_idx[cv_fin]] = cv_pred[cv_fin]
    return rhob_syn, metrics, a_final, b_final, calibrated


def _refine_good_hole_mask(
    base_good_hole: np.ndarray,
    *,
    tight_mask: np.ndarray | None = None,
    imputed_mask: np.ndarray | None = None,
    drho: np.ndarray | None = None,
    dcali: np.ndarray | None = None,
    hc_flag: np.ndarray | None = None,
    exclude_hc_from_calibration: bool = False,
    min_train_samples: int = 12,
) -> tuple[np.ndarray, dict]:
    """Refine a good-hole calibration mask by removing tight streaks, imputed rows, and marginal shoulders.

    Each optional filter is only applied if at least ``min_train_samples`` remain so sparse wells
    degrade gracefully without failing calibration.
    """
    gh = np.asarray(base_good_hole, dtype=bool).ravel().copy()
    n = gh.size
    info = {
        "imputed_excluded": 0,
        "tight_excluded": 0,
        "shoulder_excluded": 0,
        "hc_excluded": 0,
    }

    if imputed_mask is not None:
        imp = np.asarray(imputed_mask, dtype=bool).ravel()
        if imp.size == n and np.any(gh & imp):
            cand = gh & (~imp)
            if int(cand.sum()) >= min_train_samples:
                info["imputed_excluded"] = int((gh & imp).sum())
                gh = cand

    if tight_mask is not None:
        t_m = np.asarray(tight_mask, dtype=bool).ravel()
        if t_m.size == n and np.any(gh & t_m):
            cand = gh & (~t_m)
            if int(cand.sum()) >= min_train_samples:
                info["tight_excluded"] = int((gh & t_m).sum())
                gh = cand

    shoulder = np.zeros(n, dtype=bool)
    if drho is not None:
        dr_a = np.asarray(drho, dtype=float).ravel()
        if dr_a.size == n:
            shoulder |= np.isfinite(dr_a) & (np.abs(dr_a) > 0.10)
    if dcali is not None:
        dc_a = np.asarray(dcali, dtype=float).ravel()
        if dc_a.size == n:
            shoulder |= np.isfinite(dc_a) & (dc_a > 1.0)
    if np.any(gh & shoulder):
        cand = gh & (~shoulder)
        if int(cand.sum()) >= max(min_train_samples, 16):
            info["shoulder_excluded"] = int((gh & shoulder).sum())
            gh = cand

    if exclude_hc_from_calibration and hc_flag is not None:
        hc_a = np.asarray(hc_flag, dtype=float).ravel()
        if hc_a.size == n:
            hc_b = np.isfinite(hc_a) & (hc_a >= 0.5)
            if np.any(gh & hc_b):
                cand = gh & (~hc_b)
                if int(cand.sum()) >= min_train_samples:
                    info["hc_excluded"] = int((gh & hc_b).sum())
                    gh = cand

    return gh, info


def _assemble_wt_predictors(
    *,
    n: int,
    dtc_usft: np.ndarray | None,
    gr_arr: np.ndarray | None,
    vsh_arr: np.ndarray | None,
    rt_arr: np.ndarray | None,
    depth_arr: np.ndarray | None,
    good_hole: np.ndarray,
    hc_arr: np.ndarray | None = None,
    exclude_rt_in_hc: bool | str = "auto",
    include_nphi: bool = False,
    nphi_arr: np.ndarray | None = None,
    min_train_samples: int = 12,
) -> tuple[list[tuple[str, np.ndarray]], dict]:
    """Assemble physics-informed washout-tolerant predictors for multivariate Ridge.

    Uses ``log(DTC)`` (linearizing Gardner's power law) under canonical label ``"DTC"``,
    adds an orthogonalized ``DTC×VSH`` interaction term when both sonic and shale indicators
    are well-populated, guards ``log10(RT)`` against HC-saturation confounding, and omits
    ``DEPTH`` on short intervals (< 500 ft / < 150 m) to prevent block-CV extrapolation drift.
    """
    preds: list[tuple[str, np.ndarray]] = []
    meta = {"rt_auto_dropped": False, "depth_omitted_short_span": False}

    log_dtc: np.ndarray | None = None
    if dtc_usft is not None:
        dtc_clean = np.where((dtc_usft >= 35.0) & (dtc_usft <= 220.0), dtc_usft, np.nan)
        if np.isfinite(dtc_clean).any():
            log_dtc = np.where(np.isfinite(dtc_clean), np.log(dtc_clean), np.nan)
            preds.append(("DTC", log_dtc))

    vsh_for_inter: np.ndarray | None = None
    if gr_arr is not None and np.isfinite(gr_arr).any():
        preds.append(("GR", gr_arr))
        if vsh_arr is not None and np.isfinite(vsh_arr).any():
            vsh_for_inter = np.clip(vsh_arr, 0.0, 1.0)
        else:
            vsh_for_inter = np.clip(
                np.asarray(estimate_vsh_gr(gr_arr), dtype=float).ravel(), 0.0, 1.0
            )
    elif vsh_arr is not None and np.isfinite(vsh_arr).any():
        vsh_for_inter = np.clip(vsh_arr, 0.0, 1.0)
        preds.append(("VSH_GR", vsh_for_inter))

    # Orthogonalized sonic-shale interaction (allows distinct sand vs shale Gardner slopes on N>=55)
    if log_dtc is not None and vsh_for_inter is not None:
        both_gh = good_hole & np.isfinite(log_dtc) & np.isfinite(vsh_for_inter)
        if int(both_gh.sum()) >= max(min_train_samples, 55):
            med_ld = float(np.median(log_dtc[both_gh]))
            med_vs = float(np.median(vsh_for_inter[both_gh]))
            if float(np.std(vsh_for_inter[both_gh])) > 0.08:
                inter = (log_dtc - med_ld) * (vsh_for_inter - med_vs)
                preds.append(("DTC×VSH", inter))

    # Resistivity guard: explicit boolean or auto-drop when HC_FLAG covers >15% of good hole
    drop_rt = False
    if isinstance(exclude_rt_in_hc, str) and exclude_rt_in_hc.strip().lower() == "auto":
        if hc_arr is not None and len(preds) >= 1 and good_hole.any():
            hc_gh = good_hole & np.isfinite(hc_arr) & (hc_arr >= 0.5)
            hc_frac = float(hc_gh.sum()) / max(int(good_hole.sum()), 1)
            if hc_frac > 0.15:
                drop_rt = True
                meta["rt_auto_dropped"] = True
    else:
        drop_rt = bool(exclude_rt_in_hc) and len(preds) >= 1

    if rt_arr is not None and not drop_rt:
        rt_log = np.where(rt_arr > 0.0, np.log10(np.clip(rt_arr, 0.05, 1e5)), np.nan)
        if np.isfinite(rt_log).any():
            preds.append(("log10(RT)", rt_log))

    if include_nphi and nphi_arr is not None:
        nphi_clean = np.where(
            (nphi_arr >= -0.05) & (nphi_arr <= 0.65), nphi_arr, np.nan
        )
        if np.isfinite(nphi_clean).any():
            preds.append(("NPHI", nphi_clean))

    # Only include DEPTH for true compaction spans (>= 500 ft or >= 150 m)
    if depth_arr is not None and np.isfinite(depth_arr).any():
        d_fin = depth_arr[np.isfinite(depth_arr)]
        if d_fin.size > 1:
            span = float(np.ptp(d_fin))
            diffs = np.abs(np.diff(d_fin))
            pos_diffs = diffs[diffs > 1e-6]
            dz = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.5
            is_metric = dz < 0.22 and float(np.nanmax(np.abs(d_fin))) < 5500.0
            min_span = 150.0 if is_metric else 500.0
            if span >= min_span:
                preds.append(("DEPTH", depth_arr))
            elif span > 1e-3:
                meta["depth_omitted_short_span"] = True

    return preds, meta


def _fill_multivariate_subset_gaps(
    y: np.ndarray,
    syn: np.ndarray,
    good_hole: np.ndarray,
    target_mask: np.ndarray,
    predictors: list[tuple[str, np.ndarray]],
    *,
    ridge_alpha: float = 1.0,
    min_train_samples: int = 12,
    clip_bounds: tuple[float, float]
    | tuple[tuple[float, float], tuple[float, float]] = (1.65, 2.98),
) -> np.ndarray:
    """Fill unresolved target rows using the largest available finite predictor subset per row.

    Mutates ``syn`` in place for unresolved target rows and returns a boolean mask of rescued rows.
    Works for both 1D targets (single curve) and 2D targets (joint ``[RHOB, NPHI]``).
    """
    n = good_hole.size
    filled_mask = np.zeros(n, dtype=bool)
    if not predictors or not np.any(target_mask):
        return filled_mask

    is_2d = syn.ndim == 2
    unresolved = (
        target_mask & (~np.all(np.isfinite(syn), axis=1))
        if is_2d
        else target_mask & (~np.isfinite(syn))
    )
    if not np.any(unresolved):
        return filled_mask

    pred_names = [nm for nm, _ in predictors]
    X_full = np.column_stack([arr for _, arr in predictors])
    finite_mat = np.isfinite(X_full)
    y_fin = np.all(np.isfinite(y), axis=1) if is_2d else np.isfinite(y)

    # Group unresolved row indices by their available finite predictor subset
    groups: dict[tuple[int, ...], list[int]] = {}
    for row_i in np.flatnonzero(unresolved):
        avail = tuple(int(j) for j in range(len(pred_names)) if finite_mat[row_i, j])
        # Require at least one physical predictor (not DEPTH alone)
        if not avail or all(pred_names[j] == "DEPTH" for j in avail):
            continue
        groups.setdefault(avail, []).append(int(row_i))

    min_sub = max(6, min(int(min_train_samples), 10))
    for cols, row_list in groups.items():
        cols_idx = list(cols)
        X_sub = X_full[:, cols_idx]
        sub_tr_mask = good_hole & y_fin & np.all(np.isfinite(X_sub), axis=1)
        tr_idx = np.flatnonzero(sub_tr_mask)
        if tr_idx.size < min_sub:
            continue
        ev_idx = np.asarray(row_list, dtype=int)
        preds = _fit_predict_ridge(
            X_sub[tr_idx], y[tr_idx], X_sub[ev_idx], alpha=ridge_alpha
        )
        if is_2d:
            c0, c1 = clip_bounds  # type: ignore[misc]
            p0 = np.clip(preds[:, 0], float(c0[0]), float(c0[1]))
            p1 = np.clip(preds[:, 1], float(c1[0]), float(c1[1]))
            miss0 = ~np.isfinite(syn[ev_idx, 0])
            miss1 = ~np.isfinite(syn[ev_idx, 1])
            syn[ev_idx[miss0], 0] = p0[miss0]
            syn[ev_idx[miss1], 1] = p1[miss1]
            filled_mask[ev_idx[miss0 | miss1]] = True
        else:
            lo, hi = clip_bounds  # type: ignore[misc]
            syn[ev_idx] = np.clip(preds, float(lo), float(hi))
            filled_mask[ev_idx] = True

    return filled_mask


def _reconstruct_nphi_physics_coupled(
    nphi: np.ndarray,
    rhob_syn: np.ndarray,
    good_hole: np.ndarray,
    predictors: list[tuple[str, np.ndarray]],
    *,
    vsh_gr: np.ndarray | None = None,
    gr: np.ndarray | None = None,
    rho_ma: float = 2.68,
    phin_sh: float = 0.35,
    phid_sh: float = 0.05,
    rho_water: float = 1.0,
    ridge_alpha: float = 1.0,
    min_train_samples: int = 12,
    nphi_clip: tuple[float, float] = (-0.05, 0.60),
    target_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str], dict] | None:
    """Reconstruct NPHI as a crossplot-consistent physics prior plus shrunk washout-tolerant residual.

    Computes ``NPHI_prior = neu_correction(RHOB_syn, VSH_GR)`` using the active matrix/clay/fluid
    endpoints, then models only the bounded empirical residual ``delta = NPHI - NPHI_prior`` with
    stronger L2 shrinkage (``2 * ridge_alpha``). Preserves neutron-density crossplot geometry and
    minimizes ``VSH_DN`` vs ``VSH_GR`` divergence while allowing smooth empirical calibration.
    """
    if abs(float(rho_ma) - float(rho_water)) < 1e-6:
        return None
    vsh_use = vsh_gr
    if vsh_use is None and gr is not None and np.isfinite(gr).any():
        vsh_use = np.asarray(estimate_vsh_gr(gr), dtype=float).ravel()
    if vsh_use is None or not np.isfinite(vsh_use).any():
        return None
    vsh_clean = np.clip(vsh_use, 0.0, 1.0)

    valid_prior = np.isfinite(rhob_syn) & np.isfinite(vsh_clean)
    if not valid_prior.any():
        return None

    nphi_prior = np.full_like(nphi, np.nan, dtype=float)
    nphi_prior[valid_prior] = np.clip(
        np.asarray(
            neu_correction(
                rhob_syn[valid_prior],
                vsh_gr=vsh_clean[valid_prior],
                phin_sh=phin_sh,
                phid_sh=phid_sh,
                rho_ma=rho_ma,
                rho_water=rho_water,
            ),
            dtype=float,
        ),
        nphi_clip[0] - 0.05,
        nphi_clip[1] + 0.05,
    )

    usable: list[tuple[str, np.ndarray]] = []
    for name, arr in predictors:
        if int((good_hole & valid_prior & np.isfinite(arr)).sum()) >= min_train_samples:
            usable.append((name, arr))
    if not usable or (len(usable) == 1 and usable[0][0] == "DEPTH"):
        nphi_syn = np.where(
            valid_prior, np.clip(nphi_prior, nphi_clip[0], nphi_clip[1]), np.nan
        )
        eval_m = good_hole & valid_prior & np.isfinite(nphi)
        return (
            nphi_syn,
            ["RHOB_SYN", "VSH_GR"],
            _block_cv_metrics(nphi[eval_m], nphi_syn[eval_m]),
        )

    X_all = np.column_stack([arr for _, arr in usable])
    row_has_x = np.all(np.isfinite(X_all), axis=1)
    train_mask = good_hole & row_has_x & valid_prior & np.isfinite(nphi)
    train_idx = np.flatnonzero(train_mask)
    if train_idx.size < min_train_samples:
        nphi_syn = np.where(
            valid_prior, np.clip(nphi_prior, nphi_clip[0], nphi_clip[1]), np.nan
        )
        eval_m = good_hole & valid_prior & np.isfinite(nphi)
        return (
            nphi_syn,
            ["RHOB_SYN", "VSH_GR"],
            _block_cv_metrics(nphi[eval_m], nphi_syn[eval_m]),
        )

    resid_all = np.where(valid_prior & np.isfinite(nphi), nphi - nphi_prior, np.nan)
    alpha_res = max(2.0 * float(ridge_alpha), 2.0)

    n_blocks = min(5, max(2, train_idx.size // 4))
    blocks = np.array_split(train_idx, n_blocks)
    cv_pred = np.full(train_idx.size, np.nan, dtype=float)
    pos = 0
    for b_idx in range(n_blocks):
        val_i = blocks[b_idx]
        tr_i = np.concatenate([blocks[k] for k in range(n_blocks) if k != b_idx])
        if tr_i.size < max(4, len(usable) + 1) or val_i.size == 0:
            pos += val_i.size
            continue
        r_pred = _fit_predict_ridge(
            X_all[tr_i], resid_all[tr_i], X_all[val_i], alpha=alpha_res
        )
        r_pred = np.clip(r_pred, -0.15, 0.15)
        cv_pred[pos : pos + val_i.size] = np.clip(
            nphi_prior[val_i] + r_pred, nphi_clip[0], nphi_clip[1]
        )
        pos += val_i.size

    metrics = _block_cv_metrics(nphi[train_idx], cv_pred)

    resid_syn = np.full_like(nphi, np.nan, dtype=float)
    eval_mask = row_has_x & valid_prior
    if eval_mask.any():
        r_all = _fit_predict_ridge(
            X_all[train_idx], resid_all[train_idx], X_all[eval_mask], alpha=alpha_res
        )
        resid_syn[eval_mask] = np.clip(r_all, -0.15, 0.15)

    # Subset-fallback for residual on target rows missing a predictor; falls back to pure prior (resid=0)
    if target_mask is not None and np.any(target_mask):
        _fill_multivariate_subset_gaps(
            resid_all,
            resid_syn,
            good_hole & valid_prior,
            target_mask & valid_prior,
            predictors,
            ridge_alpha=alpha_res,
            min_train_samples=min_train_samples,
            clip_bounds=(-0.15, 0.15),
        )

    resid_eff = np.where(np.isfinite(resid_syn), resid_syn, 0.0)
    nphi_syn = np.where(
        valid_prior,
        np.clip(nphi_prior + resid_eff, nphi_clip[0], nphi_clip[1]),
        np.nan,
    )
    cv_fin = np.isfinite(cv_pred)
    if np.any(cv_fin):
        nphi_syn[train_idx[cv_fin]] = cv_pred[cv_fin]

    return nphi_syn, [name for name, _ in usable], metrics


# Canonical mineral/fluid physical bounding boxes for badhole log reconstruction.
# Prevents OOD regressions from extrapolating outside physically possible rock/fluid limits.
PHYSICAL_RECON_BOUNDS: Dict[str, Tuple[float, float]] = {
    "RHOB": (1.0, 3.2),  # g/cm3 (water/coal to heavy mineral/barite)
    "NPHI": (-0.05, 0.70),  # v/v (tight gas anhydrite to high-porosity shale/coal)
    "DTC": (40.0, 200.0),  # us/ft (dolomite/anhydrite to unconsolidated shale/fluid)
    "DTS": (65.0, 450.0),  # us/ft (tight carbonate to soft shale)
    "GR": (0.0, 350.0),  # gAPI
}

# Provenance mask integer codes (0=null, 1=measured, 2=reconstructed, 3=reconstructed_ood_clamped)
PROVENANCE_NULL = 0
PROVENANCE_MEASURED = 1
PROVENANCE_RECONSTRUCTED = 2
PROVENANCE_RECON_OOD_CLAMPED = 3


def build_reconstruction_provenance(
    raw_curve: np.ndarray,
    recon_curve: np.ndarray,
    recon_flag: np.ndarray,
    *,
    curve_name: str,
    good_hole_rmse: Optional[float] = None,
    baseline_sigma: Optional[float] = None,
    physical_bounds: Optional[Tuple[float, float]] = None,
    ood_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Clamp OOD reconstructed predictions to physical mineral/fluid bounds and build
    ``*_PROVENANCE_MASK`` and ``*_RECON_UNCERTAINTY`` curves.

    Provenance mask codes:
      - ``0``: null / missing
      - ``1``: original measured log
      - ``2``: reconstructed across badhole / gap
      - ``3``: reconstructed & clamped to physical mineral/fluid bounding box (or OOD)
    """
    rec = np.asarray(recon_curve, dtype=float).copy()
    rflag = np.asarray(recon_flag, dtype=float)
    n = len(rec)

    is_recon = np.isfinite(rflag) & (rflag > 0.5) & np.isfinite(rec)
    bounds = physical_bounds or PHYSICAL_RECON_BOUNDS.get(curve_name.upper())
    clamped_mask = np.zeros(n, dtype=bool)
    if bounds is not None and np.any(is_recon):
        lo, hi = float(bounds[0]), float(bounds[1])
        clamped_mask = is_recon & ((rec < lo) | (rec > hi))
        rec[is_recon] = np.clip(rec[is_recon], lo, hi)

    ood_arr = (
        np.asarray(ood_mask, dtype=bool)
        if ood_mask is not None and len(ood_mask) == n
        else np.zeros(n, dtype=bool)
    )
    ood_or_clamped = is_recon & (clamped_mask | ood_arr)

    prov_mask = np.full(n, PROVENANCE_NULL, dtype=np.int8)
    prov_mask[np.isfinite(rec) & ~is_recon] = PROVENANCE_MEASURED
    prov_mask[is_recon & ~ood_or_clamped] = PROVENANCE_RECONSTRUCTED
    prov_mask[ood_or_clamped] = PROVENANCE_RECON_OOD_CLAMPED

    default_sigmas = {"RHOB": 0.015, "NPHI": 0.015, "DTC": 1.5, "DTS": 3.0, "GR": 2.0}
    base_sig = (
        float(baseline_sigma)
        if baseline_sigma is not None and np.isfinite(baseline_sigma)
        else default_sigmas.get(curve_name.upper(), 0.02)
    )
    recon_sig = (
        max(float(good_hole_rmse), base_sig)
        if good_hole_rmse is not None and np.isfinite(good_hole_rmse)
        else base_sig * 2.5
    )
    uncert = np.full(n, np.nan, dtype=float)
    uncert[prov_mask == PROVENANCE_MEASURED] = base_sig
    uncert[prov_mask == PROVENANCE_RECONSTRUCTED] = recon_sig
    uncert[prov_mask == PROVENANCE_RECON_OOD_CLAMPED] = recon_sig * 2.0

    return {
        "curve_clamped": rec,
        "provenance_mask": prov_mask,
        "recon_uncertainty": uncert,
        "physical_clamped_count": int(clamped_mask.sum()),
        "bounds_applied": bounds,
    }


def reconstruct_badhole_rhob(
    rhob,
    badhole_mask,
    coal_mask=None,
    nphi=None,
    vsh_gr=None,
    gr=None,
    dtc=None,
    rt=None,
    depth=None,
    dcali=None,
    hc_flag=None,
    method: str = "auto",
    include_nphi: bool = False,
    ridge_alpha: float = 1.0,
    rho_ma: float = 2.68,
    phin_sh: float = 0.35,
    phid_sh: float = 0.05,
    rho_water: float = 1.0,
    rhob_clip: tuple[float, float] = (1.65, 2.98),
    min_train_samples: int = 12,
    dt_unit: str = "auto",
    feather_pts: int = 0,
    exclude_hc_from_calibration: bool = False,
    exclude_rt_in_hc: bool | str = False,
    tight_mask=None,
    drho=None,
    imputed_mask=None,
    infill_missing: bool = False,
    splice_mode: str = "anchored_taper",
    taper_depth_ft: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Reconstruct bulk density (RHOB) across badhole / washout intervals with blind good-hole QC.

    Produces both a continuous synthetic curve (``rhob_syn``) for visual good-hole validation
    and a spliced curve (``rhob_corr``) that replaces ``rhob`` only on ``badhole_mask & ~coal_mask``.

    Supported methods:
        * ``"auto"``: Prefers good-hole multivariate Ridge regression (using washout-tolerant logs
          such as ``DTC``, ``GR``/``VSH_GR``, ``log10(RT)``, ``DEPTH``) when blind validation passes
          (``R² >= 0.20`` and ``RMSE <= 0.18 g/cc``), then locally calibrated Gardner (from ``DTC``),
          then physics ``den_correction`` (``NPHI + VSH_GR``).
        * ``"multivariate"``: Good-hole Ridge regression with 5-block depth cross-validation.
        * ``"gardner"``: Locally calibrated Gardner ($RHOB=aV_p^b$) from ``DTC`` (us/ft).
        * ``"den_correction"``: Physics reconstruction from ``NPHI`` and ``VSH_GR``/``GR``.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
            - ``rhob_corr``: Spliced RHOB (reconstructed in badhole, original elsewhere).
            - ``rhob_syn``: Continuous synthetic RHOB across all valid depths for QC.
            - ``recon_flag``: 1.0 where ``rhob`` was reconstructed/spliced, 0.0 elsewhere.
            - ``summary``: Diagnostics dict including method used, blind good-hole RMSE/MAE/R²/bias,
              badhole delta stats, and petrophysical guardrail warnings.
    """
    rhob_arr = np.asarray(rhob, dtype=float).ravel()
    n = rhob_arr.size
    bh = np.asarray(badhole_mask, dtype=bool).ravel()
    if bh.size != n:
        bh = np.broadcast_to(bh, (n,)).astype(bool)
    if coal_mask is not None:
        coal = np.asarray(coal_mask, dtype=bool).ravel()
        if coal.size != n:
            coal = np.broadcast_to(coal, (n,)).astype(bool)
    else:
        coal = np.zeros(n, dtype=bool)

    def _opt_arr(v) -> np.ndarray | None:
        if v is None:
            return None
        arr = np.asarray(v, dtype=float).ravel()
        if arr.size != n:
            return None
        return arr

    nphi_arr = _opt_arr(nphi)
    vsh_arr = _opt_arr(vsh_gr)
    gr_arr = _opt_arr(gr)
    dtc_arr = _opt_arr(dtc)
    rt_arr = _opt_arr(rt)
    depth_arr = _opt_arr(depth)
    dcali_arr = _opt_arr(dcali)
    hc_arr = _opt_arr(hc_flag)
    drho_arr = _opt_arr(drho)
    tight_b = (
        np.broadcast_to(np.asarray(tight_mask, dtype=bool).ravel(), (n,)).copy()
        if tight_mask is not None
        else np.zeros(n, dtype=bool)
    )
    imp_b = (
        np.broadcast_to(np.asarray(imputed_mask, dtype=bool).ravel(), (n,)).copy()
        if imputed_mask is not None
        else np.zeros(n, dtype=bool)
    )

    method_req = (method or "auto").strip().lower()
    if method_req not in ("auto", "multivariate", "gardner", "den_correction"):
        raise ValueError(
            f"Unsupported badhole RHOB reconstruction method '{method}'. "
            "Expected one of: 'auto', 'multivariate', 'gardner', 'den_correction'."
        )

    base_good_hole = (
        (~bh)
        & (~coal)
        & np.isfinite(rhob_arr)
        & (rhob_arr >= 1.70)
        & (rhob_arr <= 3.05)
    )
    good_hole, gh_hygiene = _refine_good_hole_mask(
        base_good_hole,
        tight_mask=tight_b,
        imputed_mask=imp_b,
        drho=drho_arr,
        dcali=dcali_arr,
        hc_flag=hc_arr,
        exclude_hc_from_calibration=exclude_hc_from_calibration,
        min_train_samples=min_train_samples,
    )
    active_bh = bh & (~coal)
    missing_rhob = (
        (~np.isfinite(rhob_arr)) & (~coal) & (~active_bh) & (~imp_b)
        if infill_missing
        else np.zeros(n, dtype=bool)
    )
    active_splice = active_bh | missing_rhob

    # Normalize sonic units (us/m -> us/ft) and guard against cycle skips / mud arrivals
    dtc_usft: np.ndarray | None = None
    dtc_cycle_skip_count = 0
    if dtc_arr is not None:
        dtc_usft, _, _ = _normalize_sonic_usft(dtc_arr, is_shear=False, dt_unit=dt_unit)
        if dtc_usft is not None:
            cs_mask = _detect_dtc_cycle_skip_usft(
                dtc_usft, rhob=rhob_arr, washout=active_bh
            )
            dtc_cycle_skip_count = int((cs_mask & np.isfinite(dtc_usft)).sum())
            dtc_usft = np.where(cs_mask, np.nan, dtc_usft)

    # Assemble candidate physics-informed washout-tolerant predictors for multivariate Ridge
    mv_predictors, pred_meta = _assemble_wt_predictors(
        n=n,
        dtc_usft=dtc_usft,
        gr_arr=gr_arr,
        vsh_arr=vsh_arr,
        rt_arr=rt_arr,
        depth_arr=depth_arr,
        good_hole=good_hole,
        hc_arr=hc_arr,
        exclude_rt_in_hc=exclude_rt_in_hc,
        include_nphi=include_nphi,
        nphi_arr=nphi_arr,
        min_train_samples=min_train_samples,
    )

    def _run_den_corr() -> tuple[np.ndarray, list[str], dict] | None:
        if nphi_arr is None or (vsh_arr is None and gr_arr is None):
            return None
        vsh_use = vsh_arr
        if vsh_use is None and gr_arr is not None:
            vsh_use = np.asarray(estimate_vsh_gr(gr_arr), dtype=float).ravel()
        valid_dc = np.isfinite(nphi_arr) & np.isfinite(vsh_use)
        if not valid_dc.any():
            return None
        syn = np.full(n, np.nan, dtype=float)
        syn[valid_dc] = np.clip(
            np.asarray(
                den_correction(
                    nphi_arr[valid_dc],
                    vsh_gr=np.clip(vsh_use[valid_dc], 0.0, 1.0),
                    phin_sh=phin_sh,
                    phid_sh=phid_sh,
                    rho_ma=rho_ma,
                    rho_water=rho_water,
                ),
                dtype=float,
            ),
            rhob_clip[0],
            rhob_clip[1],
        )
        # Exclude HC-flagged pay intervals from den_correction's good-hole blind QC
        # (since den_correction assumes water-filled NPHI, gas crossover would skew RMSE).
        eval_gh = good_hole
        if hc_arr is not None:
            gh_water = good_hole & (~(np.isfinite(hc_arr) & (hc_arr >= 0.5)))
            if int(gh_water.sum()) >= 5:
                eval_gh = gh_water
        metrics = _block_cv_metrics(rhob_arr[eval_gh], syn[eval_gh])
        return syn, ["NPHI", "VSH_GR"], metrics

    rhob_syn = np.full(n, np.nan, dtype=float)
    rhob_full_holder: dict = {}
    method_used = method_req
    predictors_used: list[str] = []
    qc_metrics = _block_cv_metrics(np.array([]), np.array([]))
    gardner_info: dict = {}
    warnings_list: list[str] = []

    if method_req == "multivariate":
        res = _reconstruct_rhob_multivariate(
            rhob_arr,
            good_hole,
            mv_predictors,
            ridge_alpha=ridge_alpha,
            min_train_samples=min_train_samples,
            rhob_clip=rhob_clip,
            out_full=rhob_full_holder,
        )
        if res is None:
            raise ValueError(
                "Multivariate RHOB reconstruction requires at least "
                f"{min_train_samples} good-hole samples with valid predictors (DTC, GR, or RT)."
            )
        rhob_syn, predictors_used, qc_metrics = res
        method_used = "multivariate"
    elif method_req == "gardner":
        if dtc_usft is None:
            raise ValueError(
                "Gardner RHOB reconstruction requires a DTC/DT sonic curve."
            )
        res_g = _reconstruct_rhob_gardner(
            rhob_arr,
            good_hole,
            dtc_usft,
            min_train_samples=min(10, min_train_samples),
            rhob_clip=rhob_clip,
            dt_unit="us/ft",
        )
        if res_g is None:
            raise ValueError(
                "No valid DTC samples (35-220 us/ft) for Gardner reconstruction."
            )
        rhob_syn, qc_metrics, a_g, b_g, cal_g = res_g
        predictors_used = ["DTC"]
        method_used = "gardner"
        gardner_info = {
            "gardner_a": round(a_g, 5),
            "gardner_b": round(b_g, 4),
            "gardner_calibrated": cal_g,
        }
    elif method_req == "den_correction":
        res_d = _run_den_corr()
        if res_d is None:
            raise ValueError(
                "NPHI + VSH_GR (den_correction) reconstruction requires NPHI and GR/VSH_GR."
            )
        rhob_syn, predictors_used, qc_metrics = res_d
        method_used = "den_correction"
    else:
        # Auto hierarchy: Multivariate (DTC/GR/RT) -> Calibrated Gardner -> den_correction
        chosen = False
        # Prefer multivariate when DTC is present or >=2 physical predictors exist
        phys_names = [nm for nm, _ in mv_predictors if nm != "DEPTH"]
        if len(phys_names) >= 2 or "DTC" in phys_names:
            res_mv = _reconstruct_rhob_multivariate(
                rhob_arr,
                good_hole,
                mv_predictors,
                ridge_alpha=ridge_alpha,
                min_train_samples=min_train_samples,
                rhob_clip=rhob_clip,
                out_full=rhob_full_holder,
            )
            if res_mv is not None:
                syn_mv, preds_mv, m_mv = res_mv
                r2_ok = m_mv["r2"] is not None and m_mv["r2"] >= 0.20
                rmse_ok = m_mv["rmse"] is not None and m_mv["rmse"] <= 0.18
                covers_bh = (not active_splice.any()) or np.isfinite(
                    syn_mv[active_splice]
                ).any()
                if r2_ok and rmse_ok and covers_bh:
                    rhob_syn, predictors_used, qc_metrics = syn_mv, preds_mv, m_mv
                    method_used = "multivariate"
                    chosen = True

        if not chosen and dtc_usft is not None:
            res_g = _reconstruct_rhob_gardner(
                rhob_arr,
                good_hole,
                dtc_usft,
                min_train_samples=min(10, min_train_samples),
                rhob_clip=rhob_clip,
                dt_unit="us/ft",
            )
            if res_g is not None:
                syn_g, m_g, a_g, b_g, cal_g = res_g
                covers_bh = (not active_splice.any()) or np.isfinite(
                    syn_g[active_splice]
                ).any()
                rmse_ok = m_g["rmse"] is None or m_g["rmse"] <= 0.22
                if covers_bh and rmse_ok:
                    rhob_syn, predictors_used, qc_metrics = syn_g, ["DTC"], m_g
                    method_used = "gardner"
                    gardner_info = {
                        "gardner_a": round(a_g, 5),
                        "gardner_b": round(b_g, 4),
                        "gardner_calibrated": cal_g,
                    }
                    chosen = True

        if not chosen:
            res_d = _run_den_corr()
            if res_d is not None:
                syn_d, preds_d, m_d = res_d
                covers_bh = (not active_splice.any()) or np.isfinite(
                    syn_d[active_splice]
                ).any()
                if covers_bh:
                    rhob_syn, predictors_used, qc_metrics = syn_d, preds_d, m_d
                    method_used = "den_correction"
                    chosen = True

        if not chosen:
            # Last resort: relax R2 threshold on multivariate if anything fits
            res_mv = _reconstruct_rhob_multivariate(
                rhob_arr,
                good_hole,
                mv_predictors,
                ridge_alpha=ridge_alpha,
                min_train_samples=min(6, min_train_samples),
                rhob_clip=rhob_clip,
            )
            if res_mv is not None:
                rhob_syn, predictors_used, qc_metrics = res_mv
                method_used = "multivariate"
                chosen = True

        if not chosen:
            raise ValueError(
                "Unable to reconstruct badhole RHOB: provide DTC, GR+RT, or NPHI+GR/VSH_GR."
            )

    # Fill any unresolved target gaps:
    # 1. Reduced predictor-subset Ridge fallback (e.g. DTC+GR when RT is NaN)
    # 2. Locally calibrated Gardner (when DTC is available)
    # 3. Crossplot den_correction (when NPHI+GR are available)
    subset_filled_mask = np.zeros(n, dtype=bool)
    if active_splice.any() and mv_predictors:
        subset_filled_mask = _fill_multivariate_subset_gaps(
            rhob_arr,
            rhob_syn,
            good_hole,
            active_splice,
            mv_predictors,
            ridge_alpha=ridge_alpha,
            min_train_samples=min_train_samples,
            clip_bounds=rhob_clip,
        )
    if active_splice.any() and dtc_usft is not None:
        still_miss = active_splice & (~np.isfinite(rhob_syn))
        if still_miss.any():
            res_g_fb = _reconstruct_rhob_gardner(
                rhob_arr,
                good_hole,
                dtc_usft,
                min_train_samples=min(10, min_train_samples),
                rhob_clip=rhob_clip,
                dt_unit="us/ft",
            )
            if res_g_fb is not None:
                fill_g = still_miss & np.isfinite(res_g_fb[0])
                if fill_g.any():
                    rhob_syn[fill_g] = res_g_fb[0][fill_g]
                    subset_filled_mask |= fill_g

    gap_filled = 0
    if active_splice.any() and method_used != "den_correction":
        missing_bh = active_splice & (~np.isfinite(rhob_syn))
        if missing_bh.any():
            res_fb = _run_den_corr()
            if res_fb is not None:
                syn_fb = res_fb[0]
                fill_mask = missing_bh & np.isfinite(syn_fb)
                if fill_mask.any():
                    rhob_syn[fill_mask] = syn_fb[fill_mask]
                    gap_filled = int(fill_mask.sum())

    splice_ok = active_splice & np.isfinite(rhob_syn)
    rhob_corr, edge_qc = anchor_and_splice_curve(
        rhob_arr,
        rhob_syn,
        splice_ok,
        anchor_syn=rhob_full_holder.get("full")
        if method_used == "multivariate"
        else None,
        depth=depth_arr,
        badhole_mask=bh,
        coal_mask=coal,
        tight_mask=tight_b,
        imputed_mask=imp_b,
        drho=drho_arr,
        dcali=dcali_arr,
        gr=gr_arr,
        dtc=dtc_usft,
        splice_mode=splice_mode,
        taper_depth_ft=taper_depth_ft,
        cv_rmse=qc_metrics.get("rmse"),
        default_max_shift=0.18,
        edge_warn_threshold=0.08,
        clip_bounds=rhob_clip,
        feather_pts=feather_pts,
    )
    recon_flag = np.zeros(n, dtype=float)
    recon_flag[splice_ok & active_bh] = 1.0
    recon_flag[splice_ok & missing_rhob] = 2.0
    recon_flag[splice_ok & subset_filled_mask & (~active_bh)] = 2.0
    recon_flag[splice_ok & subset_filled_mask & active_bh] = 3.0

    # Petrophysical guardrail warnings
    hc_risk_count = 0
    nphi_washout_risk_count = 0
    uses_nphi = method_used == "den_correction" or (
        method_used == "multivariate" and "NPHI" in predictors_used
    )
    if uses_nphi and splice_ok.any():
        # 1. Potential HC/gas sand inside badhole where water-filled NPHI assumption fails
        hc_risk = np.zeros(n, dtype=bool)
        if hc_arr is not None:
            hc_risk |= np.isfinite(hc_arr) & (hc_arr >= 0.5)
        if rt_arr is not None and good_hole.any():
            rt_good = rt_arr[good_hole & np.isfinite(rt_arr) & (rt_arr > 0)]
            if rt_good.size >= 5:
                rt_thresh = max(10.0, 3.0 * float(np.median(rt_good)))
                rt_elev = np.isfinite(rt_arr) & (rt_arr >= rt_thresh)
                if vsh_arr is not None:
                    rt_elev &= (~np.isfinite(vsh_arr)) | (vsh_arr < 0.45)
                hc_risk |= rt_elev
        if nphi_arr is not None and vsh_arr is not None:
            # Very low NPHI in clean badhole sand can indicate gas excavation
            hc_risk |= (
                np.isfinite(nphi_arr)
                & np.isfinite(vsh_arr)
                & (vsh_arr < 0.30)
                & (nphi_arr < 0.08)
            )
        hc_risk_count = int((splice_ok & hc_risk).sum())
        if hc_risk_count > 0:
            warnings_list.append(
                f"{hc_risk_count} badhole sample(s) show elevated RT or gas-depressed NPHI; "
                "NPHI-based RHOB reconstruction can overestimate density (underestimate porosity) in HC zones. "
                "Prefer Sonic (Gardner) or Multivariate Ridge without NPHI."
            )

        # 2. Severe washout where NPHI itself may be borehole-inflated
        wash_risk = np.zeros(n, dtype=bool)
        if dcali_arr is not None:
            wash_risk |= np.isfinite(dcali_arr) & (dcali_arr > 4.0)
        if nphi_arr is not None:
            wash_risk |= np.isfinite(nphi_arr) & (nphi_arr > 0.42)
        nphi_washout_risk_count = int((splice_ok & wash_risk).sum())
        if nphi_washout_risk_count > 0:
            warnings_list.append(
                f"{nphi_washout_risk_count} badhole sample(s) have severe washout (DCALI > 4 in or NPHI > 0.42); "
                "NPHI may be borehole-inflated and propagate high porosity into reconstructed RHOB."
            )

    ood_count = 0
    if method_used == "multivariate" and splice_ok.any():
        used_pred_pairs = [
            (nm, arr) for nm, arr in mv_predictors if nm in predictors_used
        ]
        ood_count = _count_ood_badhole(used_pred_pairs, good_hole, splice_ok)
        if ood_count > 0:
            warnings_list.append(
                f"{ood_count} badhole sample(s) have predictor values outside the good-hole [p01, p99] "
                "calibration range (extrapolation risk); inspect RHOB_DEN_CORR carefully."
            )

    if qc_metrics["rmse"] is not None and qc_metrics["rmse"] > 0.12:
        warnings_list.append(
            f"Good-hole blind validation RMSE is elevated ({qc_metrics['rmse']:.3f} g/cc); "
            "inspect RHOB_SYN vs RHOB in gauge hole before relying on reconstructed intervals."
        )
    if qc_metrics["r2"] is not None and qc_metrics["r2"] < 0.30:
        warnings_list.append(
            f"Good-hole blind validation R² is low ({qc_metrics['r2']:.2f}); "
            "consider switching reconstruction method or using 'Ignore / Nullify' for severe washouts."
        )

    valid_rhob_n = int((np.isfinite(rhob_arr) | splice_ok).sum())
    n_recon = int(splice_ok.sum())
    delta_ok = splice_ok & np.isfinite(rhob_arr)
    if delta_ok.any():
        drhob = rhob_corr[delta_ok] - rhob_arr[delta_ok]
        mean_drhob = round(float(np.mean(drhob)), 4)
        mean_abs_drhob = round(float(np.mean(np.abs(drhob))), 4)
    else:
        mean_drhob = 0.0
        mean_abs_drhob = 0.0

    prov = build_reconstruction_provenance(
        rhob_arr,
        rhob_corr,
        recon_flag,
        curve_name="RHOB",
        good_hole_rmse=qc_metrics.get("rmse"),
    )
    rhob_corr = prov["curve_clamped"]
    if prov["physical_clamped_count"] > 0:
        warnings_list.append(
            f"{prov['physical_clamped_count']} reconstructed RHOB sample(s) exceeded physical "
            f"mineral/fluid bounds {prov['bounds_applied']} g/cm³ and were clamped."
        )

    summary = {
        "method_requested": method_req,
        "method_used": method_used,
        "predictors_used": predictors_used,
        "reconstructed_count": n_recon,
        "badhole_count": int(active_bh.sum()),
        "missing_infilled_count": int((splice_ok & missing_rhob).sum()),
        "subset_fallback_count": int((splice_ok & subset_filled_mask).sum()),
        "valid_count": valid_rhob_n,
        "reconstructed_pct": round((n_recon / valid_rhob_n) * 100.0, 1)
        if valid_rhob_n > 0
        else 0.0,
        "good_hole_count": int(good_hole.sum()),
        "good_hole_rmse": qc_metrics["rmse"],
        "good_hole_mae": qc_metrics["mae"],
        "good_hole_r2": qc_metrics["r2"],
        "good_hole_ccc": qc_metrics.get("ccc"),
        "good_hole_pearson_r": qc_metrics.get("pearson_r"),
        "good_hole_bias": qc_metrics["bias"],
        "mean_drhob": mean_drhob,
        "mean_abs_drhob": mean_abs_drhob,
        "gap_filled_with_den_corr": gap_filled,
        "dtc_cycle_skip_masked": dtc_cycle_skip_count,
        "ood_count": ood_count,
        "physical_clamped_count": prov["physical_clamped_count"],
        "RHOB_PROVENANCE_MASK": prov["provenance_mask"],
        "RHOB_RECON_UNCERTAINTY": prov["recon_uncertainty"],
        "hc_risk_count": hc_risk_count,
        "nphi_washout_risk_count": nphi_washout_risk_count,
        "splice_mode": edge_qc["splice_mode"],
        "taper_depth_ft": edge_qc["taper_depth_ft"],
        "max_edge_step": edge_qc["max_edge_step"],
        "median_edge_step": edge_qc["median_edge_step"],
        "discontinuous_edges_count": edge_qc["discontinuous_edges_count"],
        "anchored_edges_count": edge_qc["anchored_edges_count"],
        "rt_auto_dropped": pred_meta["rt_auto_dropped"],
        "depth_omitted_short_span": pred_meta["depth_omitted_short_span"],
        "calibration_hygiene": gh_hygiene,
        "warnings": warnings_list,
        **gardner_info,
    }
    return rhob_corr, rhob_syn, recon_flag, summary


def _reconstruct_nd_multivariate_joint(
    rhob: np.ndarray,
    nphi: np.ndarray,
    good_hole: np.ndarray,
    predictors: list[tuple[str, np.ndarray]],
    ridge_alpha: float = 1.0,
    min_train_samples: int = 12,
    rhob_clip: tuple[float, float] = (1.65, 2.98),
    nphi_clip: tuple[float, float] = (-0.05, 0.60),
    out_full: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict, dict] | None:
    """Train a joint multi-output good-hole Ridge regression for [RHOB, NPHI] with 5-block depth CV.

    Fitting both targets on the identical standardized feature matrix and good-hole calibration
    subset preserves empirical NPHI-RHOB covariance and prevents independent regressions from
    drifting apart on the neutron-density crossplot.
    """
    if not predictors:
        return None

    usable: list[tuple[str, np.ndarray]] = []
    for name, arr in predictors:
        if int((good_hole & np.isfinite(arr)).sum()) >= min_train_samples:
            usable.append((name, arr))
    if not usable:
        return None
    if len(usable) == 1 and usable[0][0] == "DEPTH":
        return None

    X_all = np.column_stack([arr for _, arr in usable])
    row_has_x = np.all(np.isfinite(X_all), axis=1)
    train_mask = good_hole & row_has_x & np.isfinite(rhob) & np.isfinite(nphi)
    train_idx = np.flatnonzero(train_mask)
    if train_idx.size < min_train_samples:
        return None

    Y_all = np.column_stack([rhob, nphi])
    n_blocks = min(5, max(2, train_idx.size // 4))
    blocks = np.array_split(train_idx, n_blocks)
    cv_pred = np.full((train_idx.size, 2), np.nan, dtype=float)
    pos = 0
    for b_idx in range(n_blocks):
        val_i = blocks[b_idx]
        tr_i = np.concatenate([blocks[k] for k in range(n_blocks) if k != b_idx])
        if tr_i.size < max(4, len(usable) + 1) or val_i.size == 0:
            pos += val_i.size
            continue
        preds = _fit_predict_ridge(
            X_all[tr_i], Y_all[tr_i], X_all[val_i], alpha=ridge_alpha
        )
        cv_pred[pos : pos + val_i.size, 0] = np.clip(
            preds[:, 0], rhob_clip[0], rhob_clip[1]
        )
        cv_pred[pos : pos + val_i.size, 1] = np.clip(
            preds[:, 1], nphi_clip[0], nphi_clip[1]
        )
        pos += val_i.size

    rhob_metrics = _block_cv_metrics(rhob[train_idx], cv_pred[:, 0])
    nphi_metrics = _block_cv_metrics(nphi[train_idx], cv_pred[:, 1])

    rhob_syn = np.full_like(rhob, np.nan, dtype=float)
    nphi_syn = np.full_like(nphi, np.nan, dtype=float)
    if row_has_x.any():
        pred_all = _fit_predict_ridge(
            X_all[train_idx], Y_all[train_idx], X_all[row_has_x], alpha=ridge_alpha
        )
        rhob_syn[row_has_x] = np.clip(pred_all[:, 0], rhob_clip[0], rhob_clip[1])
        nphi_syn[row_has_x] = np.clip(pred_all[:, 1], nphi_clip[0], nphi_clip[1])
    if out_full is not None:
        out_full["rhob_full"] = rhob_syn.copy()
        out_full["nphi_full"] = nphi_syn.copy()
    cv_fin_r = np.isfinite(cv_pred[:, 0])
    if np.any(cv_fin_r):
        rhob_syn[train_idx[cv_fin_r]] = cv_pred[cv_fin_r, 0]
    cv_fin_n = np.isfinite(cv_pred[:, 1])
    if np.any(cv_fin_n):
        nphi_syn[train_idx[cv_fin_n]] = cv_pred[cv_fin_n, 1]

    return rhob_syn, nphi_syn, [name for name, _ in usable], rhob_metrics, nphi_metrics


def _reconstruct_nphi_sonic_vsh(
    nphi: np.ndarray,
    good_hole: np.ndarray,
    dtc: np.ndarray,
    vsh_gr: np.ndarray | None = None,
    dt_ma: float = 55.5,
    dt_fl: float = 189.0,
    phin_sh: float = 0.35,
    phis_sh: float = 0.15,
    ridge_alpha: float = 1.0,
    min_train_samples: int = 10,
    nphi_clip: tuple[float, float] = (-0.05, 0.60),
    dt_unit: str = "auto",
) -> tuple[np.ndarray, list[str], dict, bool] | None:
    """Reconstruct NPHI from compressional slowness (DTC in us/ft or us/m) + shale bound water (VSH_GR).

    Guards against sonic cycle skips and mud arrivals. When adequate good-hole calibration
    points exist, locally calibrates a Ridge model on ``[PHI_S, VSH_GR]`` with 5-block depth
    cross-validation; otherwise falls back to Wyllie sonic porosity plus shale hydrogen-index
    excess ``VSH_GR * max(phin_sh - phis_sh, 0)``.
    """
    dtc_usft, _, _ = _normalize_sonic_usft(dtc, is_shear=False, dt_unit=dt_unit)
    if dtc_usft is None:
        return None
    dtc_ok = np.isfinite(dtc_usft) & (dtc_usft >= 35.0) & (dtc_usft <= 220.0)
    if not dtc_ok.any():
        return None

    cs_mask = _detect_dtc_cycle_skip_usft(dtc_usft, washout=(~good_hole))
    dtc_s = pd.Series(np.where(dtc_ok, dtc_usft, np.nan))
    med_dtc = dtc_s.rolling(window=11, center=True, min_periods=3).median().to_numpy()
    no_cycle_skip = (~cs_mask) & (
        (~np.isfinite(med_dtc)) | ((dtc_usft - med_dtc) <= 25.0)
    )
    dtc_valid = dtc_ok & no_cycle_skip

    denom_dt = max(float(dt_fl) - float(dt_ma), 10.0)
    phi_s = np.where(
        dtc_valid, np.clip((dtc_usft - float(dt_ma)) / denom_dt, -0.05, 0.60), np.nan
    )

    has_vsh = vsh_gr is not None and bool(np.isfinite(vsh_gr).any())
    vsh_clean = (
        np.clip(vsh_gr, 0.0, 1.0)
        if (has_vsh and vsh_gr is not None)
        else np.zeros_like(nphi, dtype=float)
    )

    if has_vsh:
        X_all = np.column_stack([phi_s, vsh_clean])
        pred_names = ["DTC", "VSH_GR"]
    else:
        X_all = phi_s.reshape(-1, 1)
        pred_names = ["DTC"]

    row_has_x = np.all(np.isfinite(X_all), axis=1)
    train_mask = good_hole & dtc_ok & no_cycle_skip & row_has_x & np.isfinite(nphi)
    train_idx = np.flatnonzero(train_mask)

    nphi_syn = np.full_like(nphi, np.nan, dtype=float)
    if train_idx.size >= min_train_samples:
        calibrated = True
        n_blocks = min(5, max(2, train_idx.size // 4))
        blocks = np.array_split(train_idx, n_blocks)
        cv_pred = np.full(train_idx.size, np.nan, dtype=float)
        pos = 0
        for b_idx in range(n_blocks):
            val_i = blocks[b_idx]
            tr_i = np.concatenate([blocks[k] for k in range(n_blocks) if k != b_idx])
            if tr_i.size < max(4, X_all.shape[1] + 1) or val_i.size == 0:
                pos += val_i.size
                continue
            preds = _fit_predict_ridge(
                X_all[tr_i], nphi[tr_i], X_all[val_i], alpha=ridge_alpha
            )
            cv_pred[pos : pos + val_i.size] = np.clip(preds, nphi_clip[0], nphi_clip[1])
            pos += val_i.size
        metrics = _block_cv_metrics(nphi[train_idx], cv_pred)
        if row_has_x.any():
            pred_all = _fit_predict_ridge(
                X_all[train_idx], nphi[train_idx], X_all[row_has_x], alpha=ridge_alpha
            )
            nphi_syn[row_has_x] = np.clip(pred_all, nphi_clip[0], nphi_clip[1])
        cv_fin = np.isfinite(cv_pred)
        if np.any(cv_fin):
            nphi_syn[train_idx[cv_fin]] = cv_pred[cv_fin]
    else:
        calibrated = False
        sh_excess = max(float(phin_sh) - float(phis_sh), 0.0)
        raw_pred = np.where(
            row_has_x,
            np.clip(phi_s + vsh_clean * sh_excess, nphi_clip[0], nphi_clip[1]),
            np.nan,
        )
        nphi_syn = raw_pred
        eval_mask = good_hole & row_has_x & np.isfinite(nphi)
        metrics = _block_cv_metrics(nphi[eval_mask], nphi_syn[eval_mask])

    return nphi_syn, pred_names, metrics, calibrated


def resolve_badhole_dtc_mask(
    dtc,
    badhole_mask,
    coal_mask=None,
    rhob=None,
    dcali=None,
    dtc_qc_conf=None,
    scope: str = "sonic_qc",
    dcali_threshold: float = 4.5,
    conf_threshold: float = 0.50,
    mud_dt_threshold: float = 180.0,
    dtc_bounds: tuple[float, float] = (35.0, 220.0),
    dt_unit: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve curve-specific compressional sonic (DTC) repair mask and cycle-skip mask.

    Unlike pad-type density (RHOB), compressional sonic has a deeper depth of investigation
    and often remains valid across mild DRHO-only badhole intervals. In ``"sonic_qc"`` mode
    (default), DTC is flagged for repair only where sonic-specific degradation occurs:
    cycle skips, mud arrivals, physical out-of-bounds values, dropouts inside badhole, or
    severe washout deviations.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(active_dtc_mask, cycle_skip_mask)``.
    """
    dtc_raw = np.asarray(dtc, dtype=float).ravel()
    n = dtc_raw.size
    bh = np.asarray(badhole_mask, dtype=bool).ravel()
    if bh.size != n:
        bh = np.broadcast_to(bh, (n,)).astype(bool)
    if coal_mask is not None:
        coal = np.asarray(coal_mask, dtype=bool).ravel()
        if coal.size != n:
            coal = np.broadcast_to(coal, (n,)).astype(bool)
    else:
        coal = np.zeros(n, dtype=bool)

    active_bh = bh & (~coal)
    scope_norm = (scope or "off").strip().lower()
    if scope_norm in ("off", "none", "disabled"):
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    if scope_norm not in ("sonic_qc", "all_badhole", "all", "full"):
        raise ValueError(
            f"Unsupported badhole DTC scope '{scope}'. "
            "Expected one of: 'off', 'sonic_qc', 'all_badhole'."
        )

    dtc_usft, _, _ = _normalize_sonic_usft(dtc_raw, is_shear=False, dt_unit=dt_unit)
    assert dtc_usft is not None
    rhob_arr = (
        np.asarray(rhob, dtype=float).ravel()
        if rhob is not None and np.asarray(rhob).size == n
        else None
    )
    cs_mask = _detect_dtc_cycle_skip_usft(
        dtc_usft,
        rhob=rhob_arr,
        washout=active_bh,
        mud_dt_threshold=mud_dt_threshold,
    )
    out_of_bounds = np.isfinite(dtc_usft) & (
        (dtc_usft < float(dtc_bounds[0])) | (dtc_usft > float(dtc_bounds[1]))
    )
    bh_dropout = active_bh & (~np.isfinite(dtc_usft))

    if scope_norm in ("all_badhole", "all", "full"):
        active_dtc = (active_bh | cs_mask | out_of_bounds) & (~coal)
        return active_dtc, cs_mask & (~coal)

    # "sonic_qc": cycle skips, mud arrivals, out-of-bounds, badhole dropouts, or severe washout anomaly
    dtc_s = pd.Series(
        np.where(
            np.isfinite(dtc_usft)
            & (dtc_usft >= float(dtc_bounds[0]))
            & (dtc_usft <= float(dtc_bounds[1])),
            dtc_usft,
            np.nan,
        )
    )
    med_dtc = dtc_s.rolling(window=15, center=True, min_periods=3).median().to_numpy()
    trend_dev = (
        np.isfinite(dtc_usft)
        & np.isfinite(med_dtc)
        & (np.abs(dtc_usft - med_dtc) > 10.0)
    )

    severe_wash = np.zeros(n, dtype=bool)
    if dcali is not None:
        dc = np.asarray(dcali, dtype=float).ravel()
        if dc.size == n:
            severe_wash |= (
                active_bh & np.isfinite(dc) & (dc >= float(dcali_threshold)) & trend_dev
            )
    if dtc_qc_conf is not None:
        conf = np.asarray(dtc_qc_conf, dtype=float).ravel()
        if conf.size == n:
            severe_wash |= (
                active_bh & np.isfinite(conf) & (conf < float(conf_threshold))
            )

    active_dtc = (cs_mask | out_of_bounds | bh_dropout | severe_wash) & (~coal)
    return active_dtc, cs_mask & (~coal)


def resolve_badhole_dts_mask(
    dts,
    dtc=None,
    badhole_mask=None,
    coal_mask=None,
    dcali=None,
    dts_qc_conf=None,
    scope: str = "sonic_qc",
    dcali_threshold: float = 2.5,
    conf_threshold: float = 0.50,
    vp_vs_bounds: tuple[float, float] = (1.42, 3.0),
    dts_bounds: tuple[float, float] = (65.0, 600.0),
    dt_unit: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve curve-specific dipole shear sonic (DTS) repair mask and unphysical Vp/Vs mask.

    Dipole shear is substantially more sensitive to washout and hole ovalization than monopole
    DTC. In ``"sonic_qc"`` mode (default), flags unphysical ``Vp/Vs`` (``DTS/DTC < 1.42`` or
    ``> 3.0``), out-of-bounds values, local spikes, badhole dropouts, and moderate-to-severe
    washout intervals (``DCALI >= dcali_threshold`` or low QC confidence).

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(active_dts_mask, vp_vs_bad_mask)``.
    """
    dts_raw = np.asarray(dts, dtype=float).ravel()
    n = dts_raw.size
    if badhole_mask is not None:
        bh = np.asarray(badhole_mask, dtype=bool).ravel()
        if bh.size != n:
            bh = np.broadcast_to(bh, (n,)).astype(bool)
    else:
        bh = np.zeros(n, dtype=bool)
    if coal_mask is not None:
        coal = np.asarray(coal_mask, dtype=bool).ravel()
        if coal.size != n:
            coal = np.broadcast_to(coal, (n,)).astype(bool)
    else:
        coal = np.zeros(n, dtype=bool)

    active_bh = bh & (~coal)
    scope_norm = (scope or "off").strip().lower()
    if scope_norm in ("off", "none", "disabled"):
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    if scope_norm not in ("sonic_qc", "all_badhole", "all", "full"):
        raise ValueError(
            f"Unsupported badhole DTS scope '{scope}'. "
            "Expected one of: 'off', 'sonic_qc', 'all_badhole'."
        )

    dts_usft, _, _ = _normalize_sonic_usft(dts_raw, is_shear=True, dt_unit=dt_unit)
    assert dts_usft is not None
    dtc_usft: np.ndarray | None = None
    if dtc is not None and np.asarray(dtc).size == n:
        dtc_usft, _, _ = _normalize_sonic_usft(
            np.asarray(dtc, dtype=float).ravel(), is_shear=False, dt_unit=dt_unit
        )

    out_of_bounds = np.isfinite(dts_usft) & (
        (dts_usft < float(dts_bounds[0])) | (dts_usft > float(dts_bounds[1]))
    )
    bh_dropout = active_bh & (~np.isfinite(dts_usft))

    vp_vs_bad = np.zeros(n, dtype=bool)
    if dtc_usft is not None:
        both_ok = (
            np.isfinite(dts_usft)
            & np.isfinite(dtc_usft)
            & (dtc_usft >= 35.0)
            & (dtc_usft <= 220.0)
            & (dts_usft > 0.0)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            vp_vs = np.where(both_ok, dts_usft / dtc_usft, np.nan)
        vp_vs_bad = both_ok & (
            (vp_vs < float(vp_vs_bounds[0])) | (vp_vs > float(vp_vs_bounds[1]))
        )

    # Local spike detection (>25% and >30 us/ft deviation from rolling median)
    dts_s = pd.Series(
        np.where(
            np.isfinite(dts_usft)
            & (dts_usft >= float(dts_bounds[0]))
            & (dts_usft <= float(dts_bounds[1])),
            dts_usft,
            np.nan,
        )
    )
    med_dts = dts_s.rolling(window=15, center=True, min_periods=5).median().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        diff_dts = np.abs(dts_usft - med_dts)
        rel_dts = np.where(med_dts > 1e-6, diff_dts / med_dts, 0.0)
    dts_spike = (
        np.isfinite(dts_usft)
        & np.isfinite(med_dts)
        & (rel_dts > 0.25)
        & (diff_dts > 30.0)
    )

    if scope_norm in ("all_badhole", "all", "full"):
        active_dts = (active_bh | vp_vs_bad | out_of_bounds | dts_spike) & (~coal)
        return active_dts, vp_vs_bad & (~coal)

    wash_dts = np.zeros(n, dtype=bool)
    if dcali is not None:
        dc = np.asarray(dcali, dtype=float).ravel()
        if dc.size == n:
            wash_dts |= active_bh & np.isfinite(dc) & (dc >= float(dcali_threshold))
    elif active_bh.any():
        # Without DCALI, still flag badhole samples where DTS deviates strongly from trend
        wash_dts |= active_bh & np.isfinite(med_dts) & (diff_dts > 18.0)
    if dts_qc_conf is not None:
        conf = np.asarray(dts_qc_conf, dtype=float).ravel()
        if conf.size == n:
            wash_dts |= active_bh & np.isfinite(conf) & (conf < float(conf_threshold))

    active_dts = (vp_vs_bad | out_of_bounds | bh_dropout | dts_spike | wash_dts) & (
        ~coal
    )
    return active_dts, vp_vs_bad & (~coal)


def _reconstruct_dtc_faust(
    dtc_usft: np.ndarray,
    good_hole: np.ndarray,
    rt: np.ndarray,
    depth: np.ndarray | None = None,
    hc_flag: np.ndarray | None = None,
    min_train_samples: int = 10,
    dtc_clip: tuple[float, float] = (38.0, 210.0),
) -> tuple[np.ndarray, list[str], dict, dict] | None:
    """Reconstruct compressional slowness (DTC in us/ft) via locally calibrated Faust relation.

    Fits $\\log(DTC)=c_0+c_1\\log(z)+c_2\\log(R_t)$ on good-hole (preferring
    water-bearing) samples with 5-block depth cross-validation. Falls back to the classic
    Faust (1953) relation
    $V_p(\\mathrm{ft/s})=1948(z_{ft}R_t)^{1/6}$ when calibration samples
    are insufficient.
    """
    rt_ok = np.isfinite(rt) & (rt > 0.0)
    if not rt_ok.any():
        return None
    has_depth = depth is not None and bool(
        np.isfinite(depth).any() and np.nanmax(depth) > 0.0
    )
    if has_depth and depth is not None:
        z_pos = np.where(np.isfinite(depth) & (depth > 0.0), depth, np.nan)
        log_z = np.log(np.clip(z_pos, 1.0, 1e6))
        z_ok = np.isfinite(z_pos)
    else:
        log_z = np.zeros_like(rt, dtype=float)
        z_ok = np.ones_like(rt_ok, dtype=bool)

    log_rt = np.where(rt_ok, np.log(np.clip(rt, 0.05, 1e5)), np.nan)
    row_ok = rt_ok & z_ok
    if not row_ok.any():
        return None

    train_base = good_hole & row_ok & np.isfinite(dtc_usft) & (dtc_usft > 20.0)
    if hc_flag is not None:
        water_tr = train_base & (~(np.isfinite(hc_flag) & (hc_flag >= 0.5)))
        if int(water_tr.sum()) >= min_train_samples:
            train_base = water_tr
    train_idx = np.flatnonzero(train_base)

    use_z = has_depth and (
        train_idx.size >= min_train_samples
        and float(np.nanstd(log_z[train_idx])) > 1e-4
    )
    preds_used = ["DEPTH", "RT"] if use_z else ["RT"]

    def _fit_predict_log(tr_i: np.ndarray, ev_i: np.ndarray) -> np.ndarray:
        y_tr = np.log(dtc_usft[tr_i])
        if use_z:
            A_tr = np.column_stack([np.ones(tr_i.size), log_z[tr_i], log_rt[tr_i]])
            A_ev = np.column_stack([np.ones(ev_i.size), log_z[ev_i], log_rt[ev_i]])
        else:
            A_tr = np.column_stack([np.ones(tr_i.size), log_rt[tr_i]])
            A_ev = np.column_stack([np.ones(ev_i.size), log_rt[ev_i]])
        # Mild L2 ridge on slopes for physical stability
        reg = np.diag([0.0] + [1e-2] * (A_tr.shape[1] - 1))
        coef = np.linalg.lstsq(A_tr.T @ A_tr + reg, A_tr.T @ y_tr, rcond=None)[0]
        # Physically, deeper burial and higher resistivity reduce slowness (negative slopes)
        if use_z:
            coef[1] = float(np.clip(coef[1], -0.60, 0.15))
            coef[2] = float(np.clip(coef[2], -0.45, 0.05))
            coef[0] = float(
                np.mean(y_tr - coef[1] * log_z[tr_i] - coef[2] * log_rt[tr_i])
            )
        else:
            coef[1] = float(np.clip(coef[1], -0.45, 0.05))
            coef[0] = float(np.mean(y_tr - coef[1] * log_rt[tr_i]))
        return np.clip(np.exp(A_ev @ coef), dtc_clip[0], dtc_clip[1])

    dtc_syn = np.full_like(dtc_usft, np.nan, dtype=float)
    faust_info: dict = {}
    if train_idx.size >= min_train_samples:
        n_blocks = min(5, max(2, train_idx.size // 4))
        blocks = np.array_split(train_idx, n_blocks)
        cv_pred = np.full(train_idx.size, np.nan, dtype=float)
        pos = 0
        for b_idx in range(n_blocks):
            val_i = blocks[b_idx]
            tr_i = np.concatenate([blocks[k] for k in range(n_blocks) if k != b_idx])
            if tr_i.size < 4 or val_i.size == 0:
                pos += val_i.size
                continue
            cv_pred[pos : pos + val_i.size] = _fit_predict_log(tr_i, val_i)
            pos += val_i.size
        metrics = _block_cv_metrics(dtc_usft[train_idx], cv_pred)
        eval_all = np.flatnonzero(row_ok)
        dtc_syn[eval_all] = _fit_predict_log(train_idx, eval_all)
        cv_fin = np.isfinite(cv_pred)
        if np.any(cv_fin):
            dtc_syn[train_idx[cv_fin]] = cv_pred[cv_fin]
        faust_info = {"faust_calibrated": True}
    else:
        if not has_depth or depth is None:
            return None
        # Classic Faust (1953) in ft/s: Vp = 1948 * (z_ft * RT)^(1/6)
        # Convert metres-like depth (< 5000) gently assuming metres if median < 4500 else feet
        z_arr = np.where(row_ok, depth, np.nan)
        z_med = float(np.nanmedian(z_arr))
        z_ft = z_arr * 3.28084 if z_med < 4500.0 else z_arr
        vp_ft_s = 1948.0 * np.power(np.clip(z_ft * rt, 1.0, 1e9), 1.0 / 6.0)
        dtc_syn[row_ok] = np.clip(1e6 / vp_ft_s[row_ok], dtc_clip[0], dtc_clip[1])
        eval_idx = np.flatnonzero(good_hole & row_ok & np.isfinite(dtc_usft))
        metrics = (
            _block_cv_metrics(dtc_usft[eval_idx], dtc_syn[eval_idx])
            if eval_idx.size > 0
            else _block_cv_metrics(np.array([]), np.array([]))
        )
        preds_used = ["DEPTH", "RT"]
        faust_info = {"faust_calibrated": False}

    return dtc_syn, preds_used, metrics, faust_info


def _greenberg_castagna_vs_ms(
    vp_ms: np.ndarray,
    vsh: np.ndarray | None = None,
    lith_model: str = "",
) -> np.ndarray:
    """Estimate wet shear velocity (m/s) via Greenberg & Castagna (1992) Voigt-Reuss-Hill mixing.

    Uses standard empirical polynomials (in km/s):
    - Sandstone: $V_s=0.80416V_p-0.85588$
    - Shale: $V_s=0.76969V_p-0.86735$
    - Limestone: $V_s=-0.05508V_p^2+1.01677V_p-1.03049$
    - Dolomite: $V_s=0.58321V_p-0.07775$
    """
    vp_km = np.clip(vp_ms / 1000.0, 1.2, 7.5)
    vs_sand = np.maximum(0.80416 * vp_km - 0.85588, 0.3)
    vs_shale = np.maximum(0.76969 * vp_km - 0.86735, 0.3)
    vs_lime = np.maximum(-0.05508 * (vp_km**2) + 1.01677 * vp_km - 1.03049, 0.3)
    vs_dolo = np.maximum(0.58321 * vp_km - 0.07775, 0.3)

    lith_l = str(lith_model or "").strip().lower()
    if lith_l in ("dolostone", "dolomite"):
        vs_clean = vs_dolo
    elif lith_l in ("carbonate", "limestone", "calcite"):
        vs_clean = vs_lime
    else:
        vs_clean = vs_sand

    if vsh is None:
        return vs_clean * 1000.0

    vsh_c = np.where(np.isfinite(vsh), np.clip(vsh, 0.0, 1.0), 0.3)
    f_clean = 1.0 - vsh_c
    # Voigt-Reuss-Hill harmonic/arithmetic average of constituent shear velocities
    vs_voigt = f_clean * vs_clean + vsh_c * vs_shale
    vs_reuss = 1.0 / (f_clean / vs_clean + vsh_c / vs_shale)
    return 0.5 * (vs_voigt + vs_reuss) * 1000.0


def _reconstruct_dts_castagna(
    dts_usft: np.ndarray,
    dtc_usft: np.ndarray,
    good_hole: np.ndarray,
    min_train_samples: int = 10,
    dts_clip: tuple[float, float] = (65.0, 550.0),
    vp_vs_bounds: tuple[float, float] = (1.42, 3.0),
    vsh_gr: np.ndarray | None = None,
    lith_model: str = "",
) -> tuple[np.ndarray, dict, float, float, bool] | None:
    """Reconstruct shear slowness (DTS in us/ft) via locally calibrated Castagna / Greenberg-Castagna.

    Fits ``Vs(m/s) = a * Vp(m/s) + b`` on wet good-hole ``(DTC, DTS)`` pairs with 5-block
    depth cross-validation, falling back to Greenberg & Castagna (1992) lithology-mixed
    empirical polynomials when local calibration samples are insufficient.
    """
    dtc_ok = np.isfinite(dtc_usft) & (dtc_usft >= 35.0) & (dtc_usft <= 220.0)
    if not dtc_ok.any():
        return None

    # 1e6 / (dt us/ft) * 0.3048 = 304800 / dt (m/s)
    vp_ms = np.where(dtc_ok, 304800.0 / np.clip(dtc_usft, 35.0, 220.0), np.nan)
    dts_ok = np.isfinite(dts_usft) & (dts_usft >= 65.0) & (dts_usft <= 600.0)
    vs_ms = np.where(dts_ok, 304800.0 / np.clip(dts_usft, 65.0, 600.0), np.nan)

    train_mask = good_hole & dtc_ok & dts_ok
    train_idx = np.flatnonzero(train_mask)

    def _fit_ab(idx: np.ndarray) -> tuple[float, float]:
        x = vp_ms[idx]
        y = vs_ms[idx]
        xm = float(np.mean(x))
        ym = float(np.mean(y))
        denom = float(np.sum((x - xm) ** 2))
        if denom < 1e-6:
            a_val = 0.8042
        else:
            a_val = float(np.clip(np.sum((x - xm) * (y - ym)) / denom, 0.40, 1.10))
        b_val = float(ym - a_val * xm)
        return a_val, b_val

    def _clip_dts_from_vs(idx: np.ndarray, vs_pred_ms: np.ndarray) -> np.ndarray:
        raw_dts = 304800.0 / np.maximum(vs_pred_ms, 300.0)
        lo = np.maximum(dts_clip[0], float(vp_vs_bounds[0]) * dtc_usft[idx])
        hi = np.minimum(dts_clip[1], float(vp_vs_bounds[1]) * dtc_usft[idx])
        hi = np.maximum(hi, lo)
        return np.clip(raw_dts, lo, hi)

    def _pred_dts(idx: np.ndarray, a_val: float, b_val: float) -> np.ndarray:
        return _clip_dts_from_vs(idx, a_val * vp_ms[idx] + b_val)

    dts_syn = np.full_like(dts_usft, np.nan, dtype=float)
    eval_all = np.flatnonzero(dtc_ok)
    if train_idx.size >= min_train_samples:
        calibrated = True
        n_blocks = min(5, max(2, train_idx.size // 4))
        blocks = np.array_split(train_idx, n_blocks)
        cv_pred = np.full(train_idx.size, np.nan, dtype=float)
        pos = 0
        for b_idx in range(n_blocks):
            val_i = blocks[b_idx]
            tr_i = np.concatenate([blocks[k] for k in range(n_blocks) if k != b_idx])
            if tr_i.size < 4 or val_i.size == 0:
                pos += val_i.size
                continue
            a_f, b_f = _fit_ab(tr_i)
            cv_pred[pos : pos + val_i.size] = _pred_dts(val_i, a_f, b_f)
            pos += val_i.size
        metrics = _block_cv_metrics(dts_usft[train_idx], cv_pred)
        a_final, b_final = _fit_ab(train_idx)
        dts_syn[eval_all] = _pred_dts(eval_all, a_final, b_final)
        cv_fin = np.isfinite(cv_pred)
        if np.any(cv_fin):
            dts_syn[train_idx[cv_fin]] = cv_pred[cv_fin]
    else:
        calibrated = False
        a_final, b_final = 0.8042, -855.9
        vsh_sub = vsh_gr[eval_all] if vsh_gr is not None else None
        vs_gc = _greenberg_castagna_vs_ms(
            vp_ms[eval_all], vsh=vsh_sub, lith_model=lith_model
        )
        dts_syn[eval_all] = _clip_dts_from_vs(eval_all, vs_gc)
        eval_idx = np.flatnonzero(good_hole & dtc_ok & dts_ok)
        if eval_idx.size > 0:
            metrics = _block_cv_metrics(dts_usft[eval_idx], dts_syn[eval_idx])
        else:
            metrics = _block_cv_metrics(np.array([]), np.array([]))

    return dts_syn, metrics, a_final, b_final, calibrated


def reconstruct_badhole_dtc(
    dtc,
    badhole_mask,
    coal_mask=None,
    gr=None,
    vsh_gr=None,
    rt=None,
    nphi=None,
    rhob=None,
    depth=None,
    dcali=None,
    hc_flag=None,
    dtc_qc_conf=None,
    scope: str = "sonic_qc",
    method: str = "auto",
    include_nphi: bool = False,
    dtc_dcali_threshold: float = 4.5,
    dtc_conf_threshold: float = 0.50,
    mud_dt_threshold: float = 180.0,
    ridge_alpha: float = 1.0,
    dtc_clip: tuple[float, float] = (38.0, 210.0),
    dt_unit: str = "auto",
    feather_pts: int = 0,
    exclude_hc_from_calibration: bool = False,
    exclude_rt_in_hc: bool = False,
    min_train_samples: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Reconstruct badhole/cycle-skip-corrupted compressional sonic (DTC) with blind good-hole QC.

    Runs prior to RHOB/NPHI reconstruction so cycle skips and washout mud arrivals do not
    contaminate downstream density, neutron, porosity, or rock-physics models.

    Supported methods:
        * ``"auto"``: Good-hole washout-tolerant Ridge (``GR``/``VSH_GR``, ``log10(RT)``, ``DEPTH``)
          -> locally calibrated Faust (``DEPTH``, ``RT``) -> local despike interpolation.
        * ``"multivariate"``: Good-hole Ridge regression with 5-block depth cross-validation.
        * ``"faust"``: Locally calibrated Faust velocity-resistivity-depth relation.
        * ``"despike"``: Local linear/median interpolation across cycle-skip/badhole gaps.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
            ``(dtc_corr, dtc_syn, recon_flag, summary)`` in the input curve's native unit.
    """
    dtc_raw = np.asarray(dtc, dtype=float).ravel()
    n = dtc_raw.size

    def _opt_arr(v) -> np.ndarray | None:
        if v is None:
            return None
        arr = np.asarray(v, dtype=float).ravel()
        return arr if arr.size == n else None

    bh = np.asarray(badhole_mask, dtype=bool).ravel()
    if bh.size != n:
        bh = np.broadcast_to(bh, (n,)).astype(bool)
    coal = (
        np.broadcast_to(np.asarray(coal_mask, dtype=bool).ravel(), (n,)).astype(bool)
        if coal_mask is not None
        else np.zeros(n, dtype=bool)
    )

    gr_arr = _opt_arr(gr)
    vsh_arr = _opt_arr(vsh_gr)
    rt_arr = _opt_arr(rt)
    nphi_arr = _opt_arr(nphi)
    rhob_arr = _opt_arr(rhob)
    depth_arr = _opt_arr(depth)
    dcali_arr = _opt_arr(dcali)
    hc_arr = _opt_arr(hc_flag)
    conf_arr = _opt_arr(dtc_qc_conf)

    scope_norm = (scope or "sonic_qc").strip().lower()
    if scope_norm in ("off", "none", "disabled"):
        return (
            dtc_raw.copy(),
            np.full(n, np.nan, dtype=float),
            np.zeros(n, dtype=float),
            {
                "enabled": False,
                "scope": "off",
                "method_requested": (method or "auto").strip().lower(),
                "method_used": "disabled",
                "predictors_used": [],
                "reconstructed_count": 0,
                "badhole_count": 0,
                "cycle_skip_count": 0,
                "valid_count": int(np.isfinite(dtc_raw).sum()),
                "reconstructed_pct": 0.0,
                "good_hole_count": 0,
                "good_hole_rmse": None,
                "good_hole_mae": None,
                "good_hole_r2": None,
                "good_hole_ccc": None,
                "good_hole_pearson_r": None,
                "good_hole_bias": None,
                "mean_ddtc": 0.0,
                "mean_abs_ddtc": 0.0,
                "hc_risk_count": 0,
                "unit": "us/ft",
                "warnings": [],
            },
        )

    method_req = (method or "auto").strip().lower()
    if method_req not in ("auto", "multivariate", "faust", "despike"):
        raise ValueError(
            f"Unsupported badhole DTC reconstruction method '{method}'. "
            "Expected one of: 'auto', 'multivariate', 'faust', 'despike'."
        )

    dtc_usft, scale_to_orig, is_metric = _normalize_sonic_usft(
        dtc_raw, is_shear=False, dt_unit=dt_unit
    )
    assert dtc_usft is not None
    unit_label = "us/m" if is_metric else "us/ft"

    active_dtc_bh, cycle_skip_mask = resolve_badhole_dtc_mask(
        dtc=dtc_usft,
        badhole_mask=bh,
        coal_mask=coal,
        rhob=rhob_arr,
        dcali=dcali_arr,
        dtc_qc_conf=conf_arr,
        scope=scope_norm,
        dcali_threshold=dtc_dcali_threshold,
        conf_threshold=dtc_conf_threshold,
        mud_dt_threshold=mud_dt_threshold,
        dt_unit="us/ft",
    )

    good_hole = (
        (~bh)
        & (~coal)
        & (~cycle_skip_mask)
        & (~active_dtc_bh)
        & np.isfinite(dtc_usft)
        & (dtc_usft >= 35.0)
        & (dtc_usft <= 220.0)
    )
    if exclude_hc_from_calibration and hc_arr is not None:
        gh_water = good_hole & (~(np.isfinite(hc_arr) & (hc_arr >= 0.5)))
        if int(gh_water.sum()) >= min_train_samples:
            good_hole = gh_water

    # Washout-tolerant predictors (never raw washout RHOB)
    wt_preds: list[tuple[str, np.ndarray]] = []
    if gr_arr is not None and np.isfinite(gr_arr).any():
        wt_preds.append(("GR", gr_arr))
    elif vsh_arr is not None and np.isfinite(vsh_arr).any():
        wt_preds.append(("VSH_GR", np.clip(vsh_arr, 0.0, 1.0)))
    drop_rt_hc = bool(exclude_rt_in_hc) and len(wt_preds) >= 1
    if rt_arr is not None and not drop_rt_hc:
        rt_log = np.where(rt_arr > 0.0, np.log10(np.clip(rt_arr, 0.05, 1e5)), np.nan)
        if np.isfinite(rt_log).any():
            wt_preds.append(("log10(RT)", rt_log))
    if include_nphi and nphi_arr is not None:
        nphi_clean = np.where(
            (nphi_arr >= -0.05) & (nphi_arr <= 0.60), nphi_arr, np.nan
        )
        if np.isfinite(nphi_clean).any():
            wt_preds.append(("NPHI", nphi_clean))
    if depth_arr is not None and np.isfinite(depth_arr).any():
        d_fin = depth_arr[np.isfinite(depth_arr)]
        if d_fin.size > 1 and float(np.ptp(d_fin)) > 1e-3:
            wt_preds.append(("DEPTH", depth_arr))

    def _run_despike() -> tuple[np.ndarray, list[str], dict]:
        # Clean curve with active_dtc_bh masked, then linear interpolate across gaps
        clean_s = pd.Series(
            np.where(
                (~active_dtc_bh)
                & np.isfinite(dtc_usft)
                & (dtc_usft >= 35.0)
                & (dtc_usft <= 220.0),
                dtc_usft,
                np.nan,
            )
        )
        interp = (
            clean_s.interpolate(method="linear", limit_direction="both")
            .clip(dtc_clip[0], dtc_clip[1])
            .to_numpy(dtype=float)
        )
        # Estimate good-hole blind QC via leave-one-out neighbor interpolation on good_hole
        gh_idx = np.flatnonzero(good_hole)
        if gh_idx.size >= 5:
            med_ref = (
                pd.Series(np.where(good_hole, dtc_usft, np.nan))
                .rolling(window=5, center=True, min_periods=2)
                .median()
                .to_numpy(dtype=float)
            )
            metrics_d = _block_cv_metrics(dtc_usft[gh_idx], med_ref[gh_idx])
        else:
            metrics_d = _block_cv_metrics(np.array([]), np.array([]))
        return interp, ["LOCAL_DESPIKE"], metrics_d

    dtc_syn_usft = np.full(n, np.nan, dtype=float)
    method_used = method_req
    predictors_used: list[str] = []
    qc_metrics = _block_cv_metrics(np.array([]), np.array([]))
    extra_info: dict = {}
    warnings_list: list[str] = []

    if method_req == "multivariate":
        res_mv = _reconstruct_rhob_multivariate(
            rhob=dtc_usft,
            good_hole=good_hole,
            predictors=wt_preds,
            ridge_alpha=ridge_alpha,
            min_train_samples=min_train_samples,
            rhob_clip=dtc_clip,
        )
        if res_mv is None:
            raise ValueError(
                "Multivariate DTC reconstruction requires at least "
                f"{min_train_samples} good-hole samples with valid predictors (GR/VSH_GR, RT)."
            )
        dtc_syn_usft, predictors_used, qc_metrics = res_mv
        method_used = "multivariate"
    elif method_req == "faust":
        if rt_arr is None:
            raise ValueError(
                "Faust DTC reconstruction requires a deep resistivity (RT) curve."
            )
        res_f = _reconstruct_dtc_faust(
            dtc_usft=dtc_usft,
            good_hole=good_hole,
            rt=rt_arr,
            depth=depth_arr,
            hc_flag=hc_arr,
            min_train_samples=min(10, min_train_samples),
            dtc_clip=dtc_clip,
        )
        if res_f is None:
            raise ValueError(
                "Faust DTC reconstruction requires valid positive RT (and DEPTH for uncalibrated fallback)."
            )
        dtc_syn_usft, predictors_used, qc_metrics, extra_info = res_f
        method_used = "faust"
    elif method_req == "despike":
        dtc_syn_usft, predictors_used, qc_metrics = _run_despike()
        method_used = "despike"
    else:
        chosen = False
        phys_names = [nm for nm, _ in wt_preds if nm != "DEPTH"]
        if len(phys_names) >= 1:
            res_mv = _reconstruct_rhob_multivariate(
                rhob=dtc_usft,
                good_hole=good_hole,
                predictors=wt_preds,
                ridge_alpha=ridge_alpha,
                min_train_samples=min_train_samples,
                rhob_clip=dtc_clip,
            )
            if res_mv is not None:
                syn_mv, preds_mv, m_mv = res_mv
                r2_ok = m_mv["r2"] is not None and m_mv["r2"] >= 0.15
                rmse_ok = m_mv["rmse"] is not None and m_mv["rmse"] <= 18.0
                covers = (not active_dtc_bh.any()) or np.isfinite(
                    syn_mv[active_dtc_bh]
                ).any()
                if r2_ok and rmse_ok and covers:
                    dtc_syn_usft, predictors_used, qc_metrics = syn_mv, preds_mv, m_mv
                    method_used = "multivariate"
                    chosen = True

        if not chosen and rt_arr is not None:
            res_f = _reconstruct_dtc_faust(
                dtc_usft=dtc_usft,
                good_hole=good_hole,
                rt=rt_arr,
                depth=depth_arr,
                hc_flag=hc_arr,
                min_train_samples=min(10, min_train_samples),
                dtc_clip=dtc_clip,
            )
            if res_f is not None:
                syn_f, preds_f, m_f, f_info = res_f
                covers = (not active_dtc_bh.any()) or np.isfinite(
                    syn_f[active_dtc_bh]
                ).any()
                rmse_ok = m_f["rmse"] is None or m_f["rmse"] <= 24.0
                if covers and rmse_ok:
                    dtc_syn_usft, predictors_used, qc_metrics = syn_f, preds_f, m_f
                    extra_info = f_info
                    method_used = "faust"
                    chosen = True

        if not chosen and len(phys_names) >= 1:
            res_mv = _reconstruct_rhob_multivariate(
                rhob=dtc_usft,
                good_hole=good_hole,
                predictors=wt_preds,
                ridge_alpha=ridge_alpha,
                min_train_samples=min(6, min_train_samples),
                rhob_clip=dtc_clip,
            )
            if res_mv is not None:
                dtc_syn_usft, predictors_used, qc_metrics = res_mv
                method_used = "multivariate"
                chosen = True

        if not chosen:
            dtc_syn_usft, predictors_used, qc_metrics = _run_despike()
            method_used = "despike"

    # Gap-fill any remaining active_dtc_bh NaNs with local despike interpolation
    if active_dtc_bh.any() and method_used != "despike":
        missing_dtc = active_dtc_bh & (~np.isfinite(dtc_syn_usft))
        if missing_dtc.any():
            syn_fb, _, _ = _run_despike()
            fill_m = missing_dtc & np.isfinite(syn_fb)
            if fill_m.any():
                dtc_syn_usft[fill_m] = syn_fb[fill_m]

    splice_ok = active_dtc_bh & np.isfinite(dtc_syn_usft)
    dtc_corr_usft = _apply_feather_splice(
        dtc_usft, dtc_syn_usft, splice_ok, feather_pts=feather_pts
    )
    recon_flag = splice_ok.astype(float)

    # HC guardrail when RT-driven reconstruction splices inside elevated-RT / HC zones
    hc_risk_count = 0
    uses_rt = method_used == "faust" or ("log10(RT)" in predictors_used)
    if uses_rt and splice_ok.any():
        hc_risk = np.zeros(n, dtype=bool)
        if hc_arr is not None:
            hc_risk |= np.isfinite(hc_arr) & (hc_arr >= 0.5)
        if rt_arr is not None and good_hole.any():
            rt_good = rt_arr[good_hole & np.isfinite(rt_arr) & (rt_arr > 0)]
            if rt_good.size >= 5:
                rt_thresh = max(10.0, 3.0 * float(np.median(rt_good)))
                rt_elev = np.isfinite(rt_arr) & (rt_arr >= rt_thresh)
                if vsh_arr is not None:
                    rt_elev &= (~np.isfinite(vsh_arr)) | (vsh_arr < 0.45)
                hc_risk |= rt_elev
        hc_risk_count = int((splice_ok & hc_risk).sum())
        if hc_risk_count > 0:
            warnings_list.append(
                f"{hc_risk_count} repaired DTC sample(s) show elevated RT or HC flags; "
                "RT-driven sonic reconstruction (Ridge/Faust) can bias DTC too fast (low) in hydrocarbon pay."
            )

    ood_count = 0
    if method_used == "multivariate" and splice_ok.any():
        used_pred_pairs = [(nm, arr) for nm, arr in wt_preds if nm in predictors_used]
        ood_count = _count_ood_badhole(used_pred_pairs, good_hole, splice_ok)
        if ood_count > 0:
            warnings_list.append(
                f"{ood_count} repaired DTC sample(s) have predictors outside the good-hole [p01, p99] range."
            )

    if qc_metrics["rmse"] is not None and qc_metrics["rmse"] > 12.0:
        warnings_list.append(
            f"Good-hole blind validation RMSE for DTC is elevated ({qc_metrics['rmse'] * scale_to_orig:.1f} {unit_label}); "
            "inspect DTC_SYN vs DTC in gauge hole before relying on reconstructed sonic."
        )
    if (
        qc_metrics["r2"] is not None
        and qc_metrics["r2"] < 0.25
        and method_used != "despike"
    ):
        warnings_list.append(
            f"Good-hole blind validation R² for DTC is low ({qc_metrics['r2']:.2f}); "
            "consider Local Despike for isolated cycle skips."
        )

    # Convert back to native unit (us/ft or us/m)
    dtc_corr_out = dtc_corr_usft * scale_to_orig
    dtc_syn_out = dtc_syn_usft * scale_to_orig

    delta_ok = splice_ok & np.isfinite(dtc_raw)
    if delta_ok.any():
        ddtc = dtc_corr_out[delta_ok] - dtc_raw[delta_ok]
        mean_ddtc = round(float(np.mean(ddtc)), 2)
        mean_abs_ddtc = round(float(np.mean(np.abs(ddtc))), 2)
    else:
        mean_ddtc = 0.0
        mean_abs_ddtc = 0.0

    valid_n = int((np.isfinite(dtc_raw) | splice_ok).sum())
    n_recon = int(splice_ok.sum())
    summary = {
        "enabled": True,
        "scope": scope_norm,
        "dcali_threshold": float(dtc_dcali_threshold),
        "method_requested": method_req,
        "method_used": method_used,
        "predictors_used": predictors_used,
        "reconstructed_count": n_recon,
        "badhole_count": int(active_dtc_bh.sum()),
        "cycle_skip_count": int(cycle_skip_mask.sum()),
        "valid_count": valid_n,
        "reconstructed_pct": round((n_recon / valid_n) * 100.0, 1)
        if valid_n > 0
        else 0.0,
        "good_hole_count": int(good_hole.sum()),
        "good_hole_rmse": round(qc_metrics["rmse"] * scale_to_orig, 3)
        if qc_metrics["rmse"] is not None
        else None,
        "good_hole_mae": round(qc_metrics["mae"] * scale_to_orig, 3)
        if qc_metrics["mae"] is not None
        else None,
        "good_hole_r2": qc_metrics["r2"],
        "good_hole_ccc": qc_metrics.get("ccc"),
        "good_hole_pearson_r": qc_metrics.get("pearson_r"),
        "good_hole_bias": round(qc_metrics["bias"] * scale_to_orig, 3)
        if qc_metrics["bias"] is not None
        else None,
        "mean_ddtc": mean_ddtc,
        "mean_abs_ddtc": mean_abs_ddtc,
        "ood_count": ood_count,
        "hc_risk_count": hc_risk_count,
        "unit": unit_label,
        "warnings": warnings_list,
        **extra_info,
    }
    return dtc_corr_out, dtc_syn_out, recon_flag, summary


def reconstruct_badhole_dts(
    dts,
    dtc,
    badhole_mask,
    coal_mask=None,
    rhob=None,
    gr=None,
    vsh_gr=None,
    rt=None,
    nphi=None,
    depth=None,
    dcali=None,
    hc_flag=None,
    dts_qc_conf=None,
    scope: str = "sonic_qc",
    method: str = "auto",
    include_nphi: bool = False,
    dts_dcali_threshold: float = 2.5,
    dts_conf_threshold: float = 0.50,
    vp_vs_bounds: tuple[float, float] = (1.42, 3.0),
    ridge_alpha: float = 1.0,
    dts_clip: tuple[float, float] = (65.0, 550.0),
    dt_unit: str = "auto",
    feather_pts: int = 0,
    exclude_hc_from_calibration: bool = True,
    lith_model: str = "",
    min_train_samples: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Reconstruct badhole-corrupted shear sonic (DTS) using clean DTC, RHOB, and wet mudrock physics.

    Runs after DTC and RHOB reconstruction so repaired ``DTC_CORR`` and ``RHOB_DEN_CORR``
    anchor shear reconstruction without propagating monopole or density washout errors.
    Enforces physical $V_p/V_s$ bounds ($1.42\\leq DTS/DTC\\leq3.0$) so reconstructed shear
    never yields unphysical negative Poisson's ratios.

    Supported methods:
        * ``"auto"``: Good-hole Ridge (``DTC``, ``RHOB``, ``GR``/``VSH_GR``, ``DEPTH``) ->
          locally calibrated Castagna mudrock line ($V_s=aV_p+b$).
        * ``"multivariate"``: Good-hole Ridge regression with 5-block depth cross-validation.
        * ``"castagna"``: Locally calibrated Castagna mudrock line (fallback: Castagna 1985).

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
            ``(dts_corr, dts_syn, recon_flag, summary)`` in the input DTS curve's native unit.
    """
    dts_raw = np.asarray(dts, dtype=float).ravel()
    n = dts_raw.size

    def _opt_arr(v) -> np.ndarray | None:
        if v is None:
            return None
        arr = np.asarray(v, dtype=float).ravel()
        return arr if arr.size == n else None

    bh = np.asarray(badhole_mask, dtype=bool).ravel()
    if bh.size != n:
        bh = np.broadcast_to(bh, (n,)).astype(bool)
    coal = (
        np.broadcast_to(np.asarray(coal_mask, dtype=bool).ravel(), (n,)).astype(bool)
        if coal_mask is not None
        else np.zeros(n, dtype=bool)
    )

    dtc_arr = _opt_arr(dtc)
    rhob_arr = _opt_arr(rhob)
    gr_arr = _opt_arr(gr)
    vsh_arr = _opt_arr(vsh_gr)
    rt_arr = _opt_arr(rt)
    nphi_arr = _opt_arr(nphi)
    depth_arr = _opt_arr(depth)
    dcali_arr = _opt_arr(dcali)
    hc_arr = _opt_arr(hc_flag)
    conf_arr = _opt_arr(dts_qc_conf)

    scope_norm = (scope or "sonic_qc").strip().lower()
    if scope_norm in ("off", "none", "disabled"):
        return (
            dts_raw.copy(),
            np.full(n, np.nan, dtype=float),
            np.zeros(n, dtype=float),
            {
                "enabled": False,
                "scope": "off",
                "method_requested": (method or "auto").strip().lower(),
                "method_used": "disabled",
                "predictors_used": [],
                "reconstructed_count": 0,
                "badhole_count": 0,
                "vp_vs_fixed_count": 0,
                "valid_count": int(np.isfinite(dts_raw).sum()),
                "reconstructed_pct": 0.0,
                "good_hole_count": 0,
                "good_hole_rmse": None,
                "good_hole_mae": None,
                "good_hole_r2": None,
                "good_hole_ccc": None,
                "good_hole_pearson_r": None,
                "good_hole_bias": None,
                "mean_ddts": 0.0,
                "mean_abs_ddts": 0.0,
                "hc_risk_count": 0,
                "unit": "us/ft",
                "warnings": [],
            },
        )

    method_req = (method or "auto").strip().lower()
    if method_req not in ("auto", "multivariate", "castagna"):
        raise ValueError(
            f"Unsupported badhole DTS reconstruction method '{method}'. "
            "Expected one of: 'auto', 'multivariate', 'castagna'."
        )

    dts_usft, scale_to_orig, is_metric = _normalize_sonic_usft(
        dts_raw, is_shear=True, dt_unit=dt_unit
    )
    assert dts_usft is not None
    unit_label = "us/m" if is_metric else "us/ft"

    dtc_usft: np.ndarray | None = None
    if dtc_arr is not None:
        dtc_usft, _, _ = _normalize_sonic_usft(dtc_arr, is_shear=False, dt_unit=dt_unit)

    active_dts_bh, vp_vs_bad_mask = resolve_badhole_dts_mask(
        dts=dts_usft,
        dtc=dtc_usft,
        badhole_mask=bh,
        coal_mask=coal,
        dcali=dcali_arr,
        dts_qc_conf=conf_arr,
        scope=scope_norm,
        dcali_threshold=dts_dcali_threshold,
        conf_threshold=dts_conf_threshold,
        vp_vs_bounds=vp_vs_bounds,
        dt_unit="us/ft",
    )

    good_hole = (
        (~bh)
        & (~coal)
        & (~vp_vs_bad_mask)
        & (~active_dts_bh)
        & np.isfinite(dts_usft)
        & (dts_usft >= 65.0)
        & (dts_usft <= 600.0)
    )
    if exclude_hc_from_calibration and hc_arr is not None:
        gh_water = good_hole & (~(np.isfinite(hc_arr) & (hc_arr >= 0.5)))
        if int(gh_water.sum()) >= min_train_samples:
            good_hole = gh_water

    mv_preds: list[tuple[str, np.ndarray]] = []
    if dtc_usft is not None:
        dtc_clean = np.where((dtc_usft >= 35.0) & (dtc_usft <= 220.0), dtc_usft, np.nan)
        if np.isfinite(dtc_clean).any():
            mv_preds.append(("DTC", dtc_clean))
    if rhob_arr is not None:
        rhob_clean = np.where((rhob_arr >= 1.65) & (rhob_arr <= 3.05), rhob_arr, np.nan)
        if np.isfinite(rhob_clean).any():
            mv_preds.append(("RHOB", rhob_clean))
    if gr_arr is not None and np.isfinite(gr_arr).any():
        mv_preds.append(("GR", gr_arr))
    elif vsh_arr is not None and np.isfinite(vsh_arr).any():
        mv_preds.append(("VSH_GR", np.clip(vsh_arr, 0.0, 1.0)))
    if include_nphi and nphi_arr is not None:
        nphi_clean = np.where(
            (nphi_arr >= -0.05) & (nphi_arr <= 0.60), nphi_arr, np.nan
        )
        if np.isfinite(nphi_clean).any():
            mv_preds.append(("NPHI", nphi_clean))
    if depth_arr is not None and np.isfinite(depth_arr).any():
        d_fin = depth_arr[np.isfinite(depth_arr)]
        if d_fin.size > 1 and float(np.ptp(d_fin)) > 1e-3:
            mv_preds.append(("DEPTH", depth_arr))

    dts_syn_usft = np.full(n, np.nan, dtype=float)
    method_used = method_req
    predictors_used: list[str] = []
    qc_metrics = _block_cv_metrics(np.array([]), np.array([]))
    castagna_info: dict = {}
    warnings_list: list[str] = []

    if method_req == "multivariate":
        res_mv = _reconstruct_rhob_multivariate(
            rhob=dts_usft,
            good_hole=good_hole,
            predictors=mv_preds,
            ridge_alpha=ridge_alpha,
            min_train_samples=min_train_samples,
            rhob_clip=dts_clip,
        )
        if res_mv is None:
            raise ValueError(
                "Multivariate DTS reconstruction requires at least "
                f"{min_train_samples} good-hole samples with valid predictors (DTC, RHOB, GR)."
            )
        dts_syn_usft, predictors_used, qc_metrics = res_mv
        method_used = "multivariate"
    elif method_req == "castagna":
        if dtc_usft is None:
            raise ValueError(
                "Castagna DTS reconstruction requires a compressional sonic (DTC/DT) curve."
            )
        res_c = _reconstruct_dts_castagna(
            dts_usft=dts_usft,
            dtc_usft=dtc_usft,
            good_hole=good_hole,
            min_train_samples=min(10, min_train_samples),
            dts_clip=dts_clip,
            vp_vs_bounds=vp_vs_bounds,
            vsh_gr=vsh_arr,
            lith_model=lith_model,
        )
        if res_c is None:
            raise ValueError(
                "No valid DTC samples (35-220 us/ft) for Castagna DTS reconstruction."
            )
        dts_syn_usft, qc_metrics, a_c, b_c, cal_c = res_c
        predictors_used = ["DTC"]
        method_used = "castagna"
        castagna_info = {
            "castagna_a": round(a_c, 4),
            "castagna_b": round(b_c, 1),
            "castagna_calibrated": cal_c,
        }
    else:
        chosen = False
        phys_names = [nm for nm, _ in mv_preds if nm != "DEPTH"]
        if len(phys_names) >= 2 or "DTC" in phys_names:
            res_mv = _reconstruct_rhob_multivariate(
                rhob=dts_usft,
                good_hole=good_hole,
                predictors=mv_preds,
                ridge_alpha=ridge_alpha,
                min_train_samples=min_train_samples,
                rhob_clip=dts_clip,
            )
            if res_mv is not None:
                syn_mv, preds_mv, m_mv = res_mv
                r2_ok = m_mv["r2"] is not None and m_mv["r2"] >= 0.20
                rmse_ok = m_mv["rmse"] is not None and m_mv["rmse"] <= 30.0
                covers = (not active_dts_bh.any()) or np.isfinite(
                    syn_mv[active_dts_bh]
                ).any()
                if r2_ok and rmse_ok and covers:
                    dts_syn_usft, predictors_used, qc_metrics = syn_mv, preds_mv, m_mv
                    method_used = "multivariate"
                    chosen = True

        if not chosen and dtc_usft is not None:
            res_c = _reconstruct_dts_castagna(
                dts_usft=dts_usft,
                dtc_usft=dtc_usft,
                good_hole=good_hole,
                min_train_samples=min(10, min_train_samples),
                dts_clip=dts_clip,
                vp_vs_bounds=vp_vs_bounds,
                vsh_gr=vsh_arr,
                lith_model=lith_model,
            )
            if res_c is not None:
                syn_c, m_c, a_c, b_c, cal_c = res_c
                covers = (not active_dts_bh.any()) or np.isfinite(
                    syn_c[active_dts_bh]
                ).any()
                if covers:
                    dts_syn_usft, predictors_used, qc_metrics = syn_c, ["DTC"], m_c
                    method_used = "castagna"
                    castagna_info = {
                        "castagna_a": round(a_c, 4),
                        "castagna_b": round(b_c, 1),
                        "castagna_calibrated": cal_c,
                    }
                    chosen = True

        if not chosen and len(phys_names) >= 1:
            res_mv = _reconstruct_rhob_multivariate(
                rhob=dts_usft,
                good_hole=good_hole,
                predictors=mv_preds,
                ridge_alpha=ridge_alpha,
                min_train_samples=min(6, min_train_samples),
                rhob_clip=dts_clip,
            )
            if res_mv is not None:
                dts_syn_usft, predictors_used, qc_metrics = res_mv
                method_used = "multivariate"
                chosen = True

        if not chosen:
            raise ValueError(
                "Unable to reconstruct badhole DTS: provide DTC or sufficient good-hole RHOB/GR predictors."
            )

    # Gap-fill any isolated active_dts_bh NaNs with Castagna if multivariate missed them
    if active_dts_bh.any() and method_used != "castagna" and dtc_usft is not None:
        missing_dts = active_dts_bh & (~np.isfinite(dts_syn_usft))
        if missing_dts.any():
            res_fb = _reconstruct_dts_castagna(
                dts_usft=dts_usft,
                dtc_usft=dtc_usft,
                good_hole=good_hole,
                min_train_samples=min(10, min_train_samples),
                dts_clip=dts_clip,
                vp_vs_bounds=vp_vs_bounds,
                vsh_gr=vsh_arr,
                lith_model=lith_model,
            )
            if res_fb is not None:
                syn_fb = res_fb[0]
                fill_m = missing_dts & np.isfinite(syn_fb)
                if fill_m.any():
                    dts_syn_usft[fill_m] = syn_fb[fill_m]

    # Enforce physical Vp/Vs bounds (positive Poisson's ratio) wherever DTC is valid
    if dtc_usft is not None:
        dtc_ok = np.isfinite(dtc_usft) & (dtc_usft >= 35.0) & (dtc_usft <= 220.0)
        syn_ok = dtc_ok & np.isfinite(dts_syn_usft)
        if syn_ok.any():
            lo = np.maximum(dts_clip[0], float(vp_vs_bounds[0]) * dtc_usft[syn_ok])
            hi = np.minimum(dts_clip[1], float(vp_vs_bounds[1]) * dtc_usft[syn_ok])
            hi = np.maximum(hi, lo)
            dts_syn_usft[syn_ok] = np.clip(dts_syn_usft[syn_ok], lo, hi)

    splice_ok = active_dts_bh & np.isfinite(dts_syn_usft)
    dts_corr_usft = _apply_feather_splice(
        dts_usft, dts_syn_usft, splice_ok, feather_pts=feather_pts
    )
    recon_flag = splice_ok.astype(float)

    # Gas / HC guardrail: wet-calibrated DTS from gas-affected DTC can mask Vp/Vs gas anomaly
    hc_risk_count = 0
    if splice_ok.any():
        hc_risk = np.zeros(n, dtype=bool)
        if hc_arr is not None:
            hc_risk |= np.isfinite(hc_arr) & (hc_arr >= 0.5)
        if rt_arr is not None and good_hole.any():
            rt_good = rt_arr[good_hole & np.isfinite(rt_arr) & (rt_arr > 0)]
            if rt_good.size >= 5:
                rt_thresh = max(10.0, 3.0 * float(np.median(rt_good)))
                rt_elev = np.isfinite(rt_arr) & (rt_arr >= rt_thresh)
                if vsh_arr is not None:
                    rt_elev &= (~np.isfinite(vsh_arr)) | (vsh_arr < 0.45)
                hc_risk |= rt_elev
        hc_risk_count = int((splice_ok & hc_risk).sum())
        if hc_risk_count > 0:
            warnings_list.append(
                f"{hc_risk_count} repaired DTS sample(s) lie in elevated-RT or HC-flagged zones; "
                "wet-calibrated DTC→DTS models can artificially slow DTS and dampen Vp/Vs gas anomalies."
            )

    if qc_metrics["rmse"] is not None and qc_metrics["rmse"] > 22.0:
        warnings_list.append(
            f"Good-hole blind validation RMSE for DTS is elevated ({qc_metrics['rmse'] * scale_to_orig:.1f} {unit_label}); "
            "inspect DTS_SYN vs DTS in gauge hole before relying on reconstructed shear sonic."
        )
    if qc_metrics["r2"] is not None and qc_metrics["r2"] < 0.30:
        warnings_list.append(
            f"Good-hole blind validation R² for DTS is low ({qc_metrics['r2']:.2f}); "
            "consider switching DTS method or restricting scope to Sonic QC."
        )

    dts_corr_out = dts_corr_usft * scale_to_orig
    dts_syn_out = dts_syn_usft * scale_to_orig

    delta_ok = splice_ok & np.isfinite(dts_raw)
    if delta_ok.any():
        ddts = dts_corr_out[delta_ok] - dts_raw[delta_ok]
        mean_ddts = round(float(np.mean(ddts)), 2)
        mean_abs_ddts = round(float(np.mean(np.abs(ddts))), 2)
    else:
        mean_ddts = 0.0
        mean_abs_ddts = 0.0

    valid_n = int((np.isfinite(dts_raw) | splice_ok).sum())
    n_recon = int(splice_ok.sum())
    summary = {
        "enabled": True,
        "scope": scope_norm,
        "dcali_threshold": float(dts_dcali_threshold),
        "method_requested": method_req,
        "method_used": method_used,
        "predictors_used": predictors_used,
        "reconstructed_count": n_recon,
        "badhole_count": int(active_dts_bh.sum()),
        "vp_vs_fixed_count": int((splice_ok & vp_vs_bad_mask).sum()),
        "valid_count": valid_n,
        "reconstructed_pct": round((n_recon / valid_n) * 100.0, 1)
        if valid_n > 0
        else 0.0,
        "good_hole_count": int(good_hole.sum()),
        "good_hole_rmse": round(qc_metrics["rmse"] * scale_to_orig, 3)
        if qc_metrics["rmse"] is not None
        else None,
        "good_hole_mae": round(qc_metrics["mae"] * scale_to_orig, 3)
        if qc_metrics["mae"] is not None
        else None,
        "good_hole_r2": qc_metrics["r2"],
        "good_hole_ccc": qc_metrics.get("ccc"),
        "good_hole_pearson_r": qc_metrics.get("pearson_r"),
        "good_hole_bias": round(qc_metrics["bias"] * scale_to_orig, 3)
        if qc_metrics["bias"] is not None
        else None,
        "mean_ddts": mean_ddts,
        "mean_abs_ddts": mean_abs_ddts,
        "hc_risk_count": hc_risk_count,
        "unit": unit_label,
        "warnings": warnings_list,
        **castagna_info,
    }
    return dts_corr_out, dts_syn_out, recon_flag, summary


def reconstruct_badhole_nd(
    rhob,
    nphi,
    badhole_mask,
    coal_mask=None,
    vsh_gr=None,
    gr=None,
    dtc=None,
    rt=None,
    depth=None,
    dcali=None,
    hc_flag=None,
    nphi_env_corr=None,
    nphi_qc_conf=None,
    method: str = "auto",
    nphi_method: str | None = None,
    nphi_scope: str = "severe_only",
    nphi_dcali_threshold: float = 3.5,
    nphi_max_threshold: float = 0.45,
    nphi_conf_threshold: float = 0.50,
    use_env_corr_in_mild: bool = True,
    include_nphi_for_rhob: bool = False,
    ridge_alpha: float = 1.0,
    rho_ma: float = 2.68,
    phin_sh: float = 0.35,
    phid_sh: float = 0.05,
    rho_water: float = 1.0,
    dt_ma: float = 55.5,
    dt_fl: float = 189.0,
    rhob_clip: tuple[float, float] = (1.65, 2.98),
    nphi_clip: tuple[float, float] = (-0.05, 0.60),
    min_train_samples: int = 12,
    dts=None,
    dtc_qc_conf=None,
    dts_qc_conf=None,
    dtc_scope: str = "off",
    dtc_method: str = "auto",
    dtc_dcali_threshold: float = 4.5,
    dtc_conf_threshold: float = 0.50,
    dts_scope: str = "off",
    dts_method: str = "auto",
    dts_dcali_threshold: float = 2.5,
    dts_conf_threshold: float = 0.50,
    dt_unit: str = "auto",
    feather_pts: int = 0,
    exclude_hc_from_calibration: bool = False,
    exclude_rt_in_hc: bool | str = "auto",
    lith_model: str = "",
    zones=None,
    fit_by_zone: bool = False,
    tight_mask=None,
    drho=None,
    imputed_rhob_mask=None,
    imputed_nphi_mask=None,
    infill_missing_nd: bool = True,
    max_missing_gap_ft: float = 50.0,
    splice_mode: str = "anchored_taper",
    taper_depth_ft: float = 3.0,
    nphi_coupling: str = "physics_prior",
) -> dict:
    """Jointly reconstruct badhole-affected RHOB and NPHI with decoupled severity masks and crossplot QC.

    Combines unified washout-tolerant modeling with tool-physics-aware trigger masks:
    - **RHOB** is reconstructed on all active badhole depths (``badhole_mask & ~coal_mask``).
    - **NPHI** obeys ``nphi_scope``:
        * ``"severe_only"`` (default): Reconstructs NPHI only where severe washout degrades
          neutron (``DCALI >= nphi_dcali_threshold``, ``NPHI > nphi_max_threshold``,
          ``NPHI < -0.05``, NaN, or ``NPHI_QC_CONF < nphi_conf_threshold``). On mild badhole
          depths, uses ``nphi_env_corr`` when available and ``use_env_corr_in_mild=True``.
        * ``"all_badhole"``: Reconstructs NPHI on all active badhole depths.
        * ``"rhob_only"``: Leaves NPHI untouched (backward-compatible RHOB-only mode).

    Enforces strict anti-circularity: whenever NPHI is being reconstructed on badhole depths,
    raw NPHI is excluded from RHOB predictors and raw RHOB is never used to predict NPHI.
    Joint multi-output Ridge regression fits ``[RHOB, NPHI]`` simultaneously on identical
    good-hole washout-tolerant predictors (``DTC``, ``GR``/``VSH_GR``, ``log10(RT)``, ``DEPTH``)
    to preserve empirical neutron-density covariance.

    Returns:
        dict: Dictionary containing ``rhob_corr``, ``rhob_syn``, ``rhob_flag``,
            ``nphi_corr``, ``nphi_syn``, ``nphi_flag``, ``badhole_rhob_mask``,
            ``badhole_nphi_mask``, ``rhob_summary``, ``nphi_summary``, and ``joint_summary``.
    """
    rhob_arr = np.asarray(rhob, dtype=float).ravel()
    n = rhob_arr.size

    # Optional zone-stratified calibration: fit each zone with adequate good-hole coverage
    # independently, falling back seamlessly to the global well model for sparse/washed-out zones.
    if fit_by_zone and zones is not None:
        z_arr = np.asarray(zones, dtype=object).ravel()
        if z_arr.size == n:
            z_str = np.array(
                [
                    ""
                    if (v is None or (isinstance(v, float) and np.isnan(v)))
                    else str(v).strip()
                    for v in z_arr
                ],
                dtype=object,
            )
            uniq_zones = [z for z in dict.fromkeys(z_str.tolist()) if z]
            if len(uniq_zones) >= 2:
                base_res = reconstruct_badhole_nd(
                    rhob=rhob,
                    nphi=nphi,
                    badhole_mask=badhole_mask,
                    coal_mask=coal_mask,
                    vsh_gr=vsh_gr,
                    gr=gr,
                    dtc=dtc,
                    rt=rt,
                    depth=depth,
                    dcali=dcali,
                    hc_flag=hc_flag,
                    nphi_env_corr=nphi_env_corr,
                    nphi_qc_conf=nphi_qc_conf,
                    method=method,
                    nphi_method=nphi_method,
                    nphi_scope=nphi_scope,
                    nphi_dcali_threshold=nphi_dcali_threshold,
                    nphi_max_threshold=nphi_max_threshold,
                    nphi_conf_threshold=nphi_conf_threshold,
                    use_env_corr_in_mild=use_env_corr_in_mild,
                    include_nphi_for_rhob=include_nphi_for_rhob,
                    ridge_alpha=ridge_alpha,
                    rho_ma=rho_ma,
                    phin_sh=phin_sh,
                    phid_sh=phid_sh,
                    rho_water=rho_water,
                    dt_ma=dt_ma,
                    dt_fl=dt_fl,
                    rhob_clip=rhob_clip,
                    nphi_clip=nphi_clip,
                    min_train_samples=min_train_samples,
                    dts=dts,
                    dtc_qc_conf=dtc_qc_conf,
                    dts_qc_conf=dts_qc_conf,
                    dtc_scope=dtc_scope,
                    dtc_method=dtc_method,
                    dtc_dcali_threshold=dtc_dcali_threshold,
                    dtc_conf_threshold=dtc_conf_threshold,
                    dts_scope=dts_scope,
                    dts_method=dts_method,
                    dts_dcali_threshold=dts_dcali_threshold,
                    dts_conf_threshold=dts_conf_threshold,
                    dt_unit=dt_unit,
                    feather_pts=feather_pts,
                    exclude_hc_from_calibration=exclude_hc_from_calibration,
                    exclude_rt_in_hc=exclude_rt_in_hc,
                    lith_model=lith_model,
                    zones=None,
                    fit_by_zone=False,
                    tight_mask=tight_mask,
                    drho=drho,
                    imputed_rhob_mask=imputed_rhob_mask,
                    imputed_nphi_mask=imputed_nphi_mask,
                    infill_missing_nd=infill_missing_nd,
                    max_missing_gap_ft=max_missing_gap_ft,
                    splice_mode=splice_mode,
                    taper_depth_ft=taper_depth_ft,
                    nphi_coupling=nphi_coupling,
                )

                def _slice_opt(v, m):
                    if v is None:
                        return None
                    a = np.asarray(v).ravel()
                    return a[m] if a.size == n else None

                bh_all = np.broadcast_to(
                    np.asarray(badhole_mask, dtype=bool).ravel(), (n,)
                )
                coal_all = (
                    np.broadcast_to(np.asarray(coal_mask, dtype=bool).ravel(), (n,))
                    if coal_mask is not None
                    else np.zeros(n, dtype=bool)
                )
                zones_calibrated: list[str] = []
                min_zone_gh = max(int(min_train_samples), 15)
                for z_name in uniq_zones:
                    z_mask = z_str == z_name
                    z_gh = (
                        z_mask
                        & (~bh_all)
                        & (~coal_all)
                        & np.isfinite(rhob_arr)
                        & (rhob_arr >= 1.70)
                        & (rhob_arr <= 3.05)
                    )
                    if int(z_gh.sum()) < min_zone_gh:
                        continue
                    try:
                        z_res = reconstruct_badhole_nd(
                            rhob=rhob_arr[z_mask],
                            nphi=_slice_opt(nphi, z_mask),
                            badhole_mask=bh_all[z_mask],
                            coal_mask=coal_all[z_mask],
                            vsh_gr=_slice_opt(vsh_gr, z_mask),
                            gr=_slice_opt(gr, z_mask),
                            dtc=_slice_opt(dtc, z_mask),
                            rt=_slice_opt(rt, z_mask),
                            depth=_slice_opt(depth, z_mask),
                            dcali=_slice_opt(dcali, z_mask),
                            hc_flag=_slice_opt(hc_flag, z_mask),
                            nphi_env_corr=_slice_opt(nphi_env_corr, z_mask),
                            nphi_qc_conf=_slice_opt(nphi_qc_conf, z_mask),
                            method=method,
                            nphi_method=nphi_method,
                            nphi_scope=nphi_scope,
                            nphi_dcali_threshold=nphi_dcali_threshold,
                            nphi_max_threshold=nphi_max_threshold,
                            nphi_conf_threshold=nphi_conf_threshold,
                            use_env_corr_in_mild=use_env_corr_in_mild,
                            include_nphi_for_rhob=include_nphi_for_rhob,
                            ridge_alpha=ridge_alpha,
                            rho_ma=rho_ma,
                            phin_sh=phin_sh,
                            phid_sh=phid_sh,
                            rho_water=rho_water,
                            dt_ma=dt_ma,
                            dt_fl=dt_fl,
                            rhob_clip=rhob_clip,
                            nphi_clip=nphi_clip,
                            min_train_samples=min_train_samples,
                            dts=_slice_opt(dts, z_mask),
                            dtc_qc_conf=_slice_opt(dtc_qc_conf, z_mask),
                            dts_qc_conf=_slice_opt(dts_qc_conf, z_mask),
                            dtc_scope=dtc_scope,
                            dtc_method=dtc_method,
                            dtc_dcali_threshold=dtc_dcali_threshold,
                            dtc_conf_threshold=dtc_conf_threshold,
                            dts_scope=dts_scope,
                            dts_method=dts_method,
                            dts_dcali_threshold=dts_dcali_threshold,
                            dts_conf_threshold=dts_conf_threshold,
                            dt_unit=dt_unit,
                            feather_pts=feather_pts,
                            exclude_hc_from_calibration=exclude_hc_from_calibration,
                            exclude_rt_in_hc=exclude_rt_in_hc,
                            lith_model=lith_model,
                            zones=None,
                            fit_by_zone=False,
                            tight_mask=_slice_opt(tight_mask, z_mask),
                            drho=_slice_opt(drho, z_mask),
                            imputed_rhob_mask=_slice_opt(imputed_rhob_mask, z_mask),
                            imputed_nphi_mask=_slice_opt(imputed_nphi_mask, z_mask),
                            infill_missing_nd=infill_missing_nd,
                            max_missing_gap_ft=max_missing_gap_ft,
                            splice_mode=splice_mode,
                            taper_depth_ft=taper_depth_ft,
                            nphi_coupling=nphi_coupling,
                        )
                    except ValueError:
                        continue
                    zones_calibrated.append(z_name)
                    for key in (
                        "rhob_corr",
                        "rhob_syn",
                        "rhob_flag",
                        "rhob_sigma",
                        "nphi_corr",
                        "nphi_syn",
                        "nphi_flag",
                        "nphi_sigma",
                        "dtc_corr",
                        "dtc_syn",
                        "dtc_flag",
                        "dts_corr",
                        "dts_syn",
                        "dts_flag",
                    ):
                        if base_res.get(key) is not None and z_res.get(key) is not None:
                            base_res[key][z_mask] = z_res[key]

                if zones_calibrated:
                    gh_r = (
                        (~bh_all)
                        & (~coal_all)
                        & np.isfinite(rhob_arr)
                        & (rhob_arr >= 1.70)
                        & (rhob_arr <= 3.05)
                    )
                    m_r = _block_cv_metrics(rhob_arr[gh_r], base_res["rhob_syn"][gh_r])
                    base_res["rhob_summary"].update(
                        {
                            "good_hole_rmse": m_r["rmse"],
                            "good_hole_mae": m_r["mae"],
                            "good_hole_r2": m_r["r2"],
                            "good_hole_ccc": m_r.get("ccc"),
                            "good_hole_pearson_r": m_r.get("pearson_r"),
                            "good_hole_bias": m_r["bias"],
                            "fit_by_zone": True,
                            "zones_calibrated": zones_calibrated,
                        }
                    )
                    if base_res["nphi_summary"].get("enabled") and nphi is not None:
                        n_arr = np.asarray(nphi, dtype=float).ravel()
                        gh_n = (
                            (~bh_all)
                            & (~coal_all)
                            & np.isfinite(n_arr)
                            & (n_arr >= nphi_clip[0])
                            & (n_arr <= nphi_clip[1])
                        )
                        m_n = _block_cv_metrics(n_arr[gh_n], base_res["nphi_syn"][gh_n])
                        base_res["nphi_summary"].update(
                            {
                                "good_hole_rmse": m_n["rmse"],
                                "good_hole_mae": m_n["mae"],
                                "good_hole_r2": m_n["r2"],
                                "good_hole_ccc": m_n.get("ccc"),
                                "good_hole_pearson_r": m_n.get("pearson_r"),
                                "good_hole_bias": m_n["bias"],
                                "fit_by_zone": True,
                                "zones_calibrated": zones_calibrated,
                            }
                        )
                    base_res["joint_summary"]["fit_by_zone"] = True
                    base_res["joint_summary"]["zones_calibrated"] = zones_calibrated
                return base_res

    def _opt_arr(v) -> np.ndarray | None:
        if v is None:
            return None
        arr = np.asarray(v, dtype=float).ravel()
        if arr.size != n:
            return None
        return arr

    nphi_arr = _opt_arr(nphi)
    vsh_arr = _opt_arr(vsh_gr)
    gr_arr = _opt_arr(gr)
    dtc_arr = _opt_arr(dtc)
    rt_arr = _opt_arr(rt)
    depth_arr = _opt_arr(depth)
    dcali_arr = _opt_arr(dcali)
    hc_arr = _opt_arr(hc_flag)
    nphi_env_arr = _opt_arr(nphi_env_corr)
    nphi_conf_arr = _opt_arr(nphi_qc_conf)
    dts_arr = _opt_arr(dts)
    dtc_conf_arr = _opt_arr(dtc_qc_conf)
    dts_conf_arr = _opt_arr(dts_qc_conf)
    drho_arr = _opt_arr(drho)

    bh = np.asarray(badhole_mask, dtype=bool).ravel()
    if bh.size != n:
        bh = np.broadcast_to(bh, (n,)).astype(bool)
    if coal_mask is not None:
        coal = np.asarray(coal_mask, dtype=bool).ravel()
        if coal.size != n:
            coal = np.broadcast_to(coal, (n,)).astype(bool)
    else:
        coal = np.zeros(n, dtype=bool)
    tight_b = (
        np.broadcast_to(np.asarray(tight_mask, dtype=bool).ravel(), (n,)).copy()
        if tight_mask is not None
        else np.zeros(n, dtype=bool)
    )
    imp_rhob_b = (
        np.broadcast_to(np.asarray(imputed_rhob_mask, dtype=bool).ravel(), (n,)).copy()
        if imputed_rhob_mask is not None
        else np.zeros(n, dtype=bool)
    )
    imp_nphi_b = (
        np.broadcast_to(np.asarray(imputed_nphi_mask, dtype=bool).ravel(), (n,)).copy()
        if imputed_nphi_mask is not None
        else np.zeros(n, dtype=bool)
    )

    method_req = (method or "auto").strip().lower()
    if method_req not in ("auto", "multivariate", "gardner", "den_correction"):
        raise ValueError(
            f"Unsupported badhole RHOB reconstruction method '{method}'. "
            "Expected one of: 'auto', 'multivariate', 'gardner', 'den_correction'."
        )

    scope_req = (nphi_scope or "severe_only").strip().lower()
    if scope_req in ("rhob_only", "none", "off", "disabled"):
        scope_norm = "rhob_only"
    elif scope_req in ("all_badhole", "all", "full"):
        scope_norm = "all_badhole"
    elif scope_req in ("severe_only", "severe"):
        scope_norm = "severe_only"
    else:
        raise ValueError(
            f"Unsupported badhole NPHI scope '{nphi_scope}'. "
            "Expected one of: 'severe_only', 'all_badhole', 'rhob_only'."
        )

    if nphi_method is None or str(nphi_method).strip() == "":
        nphi_method_map = {
            "auto": "auto",
            "multivariate": "multivariate",
            "gardner": "sonic_vsh",
            "den_correction": "neu_from_rhob",
        }
        nphi_method_req = nphi_method_map[method_req]
    else:
        nphi_method_req = str(nphi_method).strip().lower()
        if nphi_method_req not in (
            "auto",
            "multivariate",
            "sonic_vsh",
            "neu_from_rhob",
        ):
            raise ValueError(
                f"Unsupported badhole NPHI reconstruction method '{nphi_method}'. "
                "Expected one of: 'auto', 'multivariate', 'sonic_vsh', 'neu_from_rhob'."
            )

    active_rhob_bh = bh & (~coal)
    active_nphi_bh, mild_bh = resolve_badhole_nphi_mask(
        badhole_mask=bh,
        coal_mask=coal,
        scope=scope_norm,
        nphi=nphi_arr,
        dcali=dcali_arr,
        nphi_qc_conf=nphi_conf_arr,
        dcali_threshold=nphi_dcali_threshold,
        nphi_max=nphi_max_threshold,
        conf_threshold=nphi_conf_threshold,
    )

    nphi_enabled = scope_norm != "rhob_only" and nphi_arr is not None
    if not nphi_enabled:
        active_nphi_bh = np.zeros(n, dtype=bool)
        mild_bh = active_rhob_bh.copy()

    # Inline missing-data (NaN) nuclear gap detection (outside badhole, coal, and Step 2 imputed rows)
    missing_rhob_mask = (
        (~np.isfinite(rhob_arr)) & (~coal) & (~active_rhob_bh) & (~imp_rhob_b)
        if infill_missing_nd
        else np.zeros(n, dtype=bool)
    )
    missing_nphi_mask = (
        (~np.isfinite(nphi_arr)) & (~coal) & (~active_nphi_bh) & (~imp_nphi_b)
        if (infill_missing_nd and nphi_enabled and nphi_arr is not None)
        else np.zeros(n, dtype=bool)
    )
    target_rhob = active_rhob_bh | missing_rhob_mask
    target_nphi = active_nphi_bh | missing_nphi_mask

    # Enforce strict anti-circularity whenever NPHI is actively being repaired
    anti_circular_enforced = False
    include_nphi_eff = bool(include_nphi_for_rhob)
    joint_warnings: list[str] = []
    if nphi_enabled and target_nphi.any() and include_nphi_eff:
        include_nphi_eff = False
        anti_circular_enforced = True
        joint_warnings.append(
            "Excluded raw NPHI from RHOB Ridge predictors on active NPHI badhole intervals "
            "to prevent circular borehole-washout contamination."
        )

    # Warn if any continuous missing-data gap exceeds max_missing_gap_ft
    if infill_missing_nd and (missing_rhob_mask.any() or missing_nphi_mask.any()):
        z_chk, dz_chk, _ = _infer_depth_step_and_taper(depth_arr, n, taper_depth_ft)
        z_max_chk = float(np.nanmax(np.abs(z_chk))) if z_chk.size > 0 else 0.0
        gap_limit = (
            float(max_missing_gap_ft) * 0.3048
            if (dz_chk < 0.22 and z_max_chk < 5500.0)
            else float(max_missing_gap_ft)
        )
        union_miss = missing_rhob_mask | missing_nphi_mask
        max_run_span = 0.0
        idx_m = 0
        while idx_m < n:
            if union_miss[idx_m]:
                end_m = idx_m
                while end_m + 1 < n and union_miss[end_m + 1]:
                    end_m += 1
                run_span = abs(float(z_chk[end_m] - z_chk[idx_m])) + dz_chk
                if run_span > max_run_span:
                    max_run_span = run_span
                idx_m = end_m + 1
            else:
                idx_m += 1
        if max_run_span > gap_limit:
            joint_warnings.append(
                f"A continuous missing RHOB/NPHI gap spans {max_run_span:.1f} depth units "
                f"(exceeding {max_missing_gap_ft:.0f} ft guardrail); verify synthetic infill carefully."
            )

    # Stage 1 (Optional): Repair DTC first so cycle skips / mud arrivals never poison RHOB/NPHI
    dtc_scope_norm = (dtc_scope or "off").strip().lower()
    dtc_corr: np.ndarray | None = None
    dtc_syn: np.ndarray | None = None
    dtc_flag: np.ndarray | None = None
    dtc_summary: dict = {
        "enabled": False,
        "scope": "off",
        "method_requested": (dtc_method or "auto").strip().lower(),
        "method_used": "disabled",
        "predictors_used": [],
        "reconstructed_count": 0,
        "badhole_count": 0,
        "cycle_skip_count": 0,
        "valid_count": int(np.isfinite(dtc_arr).sum()) if dtc_arr is not None else 0,
        "reconstructed_pct": 0.0,
        "good_hole_count": 0,
        "good_hole_rmse": None,
        "good_hole_mae": None,
        "good_hole_r2": None,
        "good_hole_ccc": None,
        "good_hole_pearson_r": None,
        "good_hole_bias": None,
        "mean_ddtc": 0.0,
        "mean_abs_ddtc": 0.0,
        "hc_risk_count": 0,
        "unit": "us/ft",
        "warnings": [],
    }
    dtc_for_nd_usft: np.ndarray | None = None
    if dtc_arr is not None:
        if dtc_scope_norm not in ("off", "none", "disabled"):
            dtc_corr, dtc_syn, dtc_flag, dtc_summary = reconstruct_badhole_dtc(
                dtc=dtc_arr,
                badhole_mask=bh,
                coal_mask=coal,
                gr=gr_arr,
                vsh_gr=vsh_arr,
                rt=rt_arr,
                nphi=nphi_arr if (not nphi_enabled and include_nphi_eff) else None,
                rhob=rhob_arr,
                depth=depth_arr,
                dcali=dcali_arr,
                hc_flag=hc_arr,
                dtc_qc_conf=dtc_conf_arr,
                scope=dtc_scope_norm,
                method=dtc_method,
                include_nphi=False,
                dtc_dcali_threshold=dtc_dcali_threshold,
                dtc_conf_threshold=dtc_conf_threshold,
                ridge_alpha=ridge_alpha,
                dt_unit=dt_unit,
                feather_pts=feather_pts,
                exclude_hc_from_calibration=exclude_hc_from_calibration,
                exclude_rt_in_hc=exclude_rt_in_hc,
                min_train_samples=min_train_samples,
            )
            dtc_for_nd_usft, _, _ = _normalize_sonic_usft(
                dtc_corr, is_shear=False, dt_unit=dt_unit
            )
        else:
            # Even when DTC repair is off, normalize metric us/m and mask cycle skips so RHOB/NPHI stay clean
            dtc_norm_u, _, _ = _normalize_sonic_usft(
                dtc_arr, is_shear=False, dt_unit=dt_unit
            )
            if dtc_norm_u is not None:
                cs_u = _detect_dtc_cycle_skip_usft(
                    dtc_norm_u, rhob=rhob_arr, washout=active_rhob_bh
                )
                dtc_for_nd_usft = np.where(cs_u, np.nan, dtc_norm_u)

    base_gh_rhob = (
        (~bh)
        & (~coal)
        & np.isfinite(rhob_arr)
        & (rhob_arr >= 1.70)
        & (rhob_arr <= 3.05)
    )
    good_hole_rhob, gh_hygiene_r = _refine_good_hole_mask(
        base_gh_rhob,
        tight_mask=tight_b,
        imputed_mask=imp_rhob_b,
        drho=drho_arr,
        dcali=dcali_arr,
        hc_flag=hc_arr,
        exclude_hc_from_calibration=exclude_hc_from_calibration,
        min_train_samples=min_train_samples,
    )
    base_gh_nphi = (
        (~bh)
        & (~coal)
        & np.isfinite(nphi_arr)
        & (nphi_arr >= nphi_clip[0])
        & (nphi_arr <= nphi_clip[1])
        if nphi_arr is not None
        else np.zeros(n, dtype=bool)
    )
    good_hole_nphi, gh_hygiene_n = _refine_good_hole_mask(
        base_gh_nphi,
        tight_mask=tight_b,
        imputed_mask=imp_nphi_b,
        drho=drho_arr,
        dcali=dcali_arr,
        hc_flag=hc_arr,
        exclude_hc_from_calibration=exclude_hc_from_calibration,
        min_train_samples=min_train_samples,
    )
    good_hole_joint = good_hole_rhob & good_hole_nphi

    # Assemble physics-informed washout-tolerant predictors (never includes raw RHOB or raw NPHI)
    wt_predictors, wt_pred_meta = _assemble_wt_predictors(
        n=n,
        dtc_usft=dtc_for_nd_usft,
        gr_arr=gr_arr,
        vsh_arr=vsh_arr,
        rt_arr=rt_arr,
        depth_arr=depth_arr,
        good_hole=good_hole_joint
        if good_hole_joint.sum() >= min_train_samples
        else good_hole_rhob,
        hc_arr=hc_arr,
        exclude_rt_in_hc=exclude_rt_in_hc,
        include_nphi=False,
        nphi_arr=None,
        min_train_samples=min_train_samples,
    )

    # Attempt joint multi-output Ridge when both RHOB & NPHI use multivariate/auto
    joint_mv_used = False
    rhob_corr = rhob_arr.copy()
    rhob_syn = np.full(n, np.nan, dtype=float)
    rhob_flag = np.zeros(n, dtype=float)
    rhob_sigma = np.full(n, np.nan, dtype=float)
    rhob_summary: dict = {}
    rhob_edge_qc: dict = {
        "splice_mode": splice_mode,
        "taper_depth_ft": float(taper_depth_ft),
        "max_edge_step": None,
        "median_edge_step": None,
        "discontinuous_edges_count": 0,
        "anchored_edges_count": 0,
        "anchor_weight": np.zeros(n, dtype=float),
    }

    nphi_corr = (
        nphi_arr.copy() if nphi_arr is not None else np.full(n, np.nan, dtype=float)
    )
    nphi_syn = np.full(n, np.nan, dtype=float)
    nphi_flag = np.zeros(n, dtype=float)
    nphi_sigma = np.full(n, np.nan, dtype=float)
    nphi_warnings: list[str] = []
    nphi_method_used = "disabled"
    nphi_predictors_used: list[str] = []
    nphi_qc = _block_cv_metrics(np.array([]), np.array([]))
    nphi_sonic_calibrated: bool | None = None
    nphi_subset_filled = np.zeros(n, dtype=bool)
    nphi_physics_coupled = False
    nphi_edge_qc: dict = {
        "splice_mode": splice_mode,
        "taper_depth_ft": float(taper_depth_ft),
        "max_edge_step": None,
        "median_edge_step": None,
        "discontinuous_edges_count": 0,
        "anchored_edges_count": 0,
        "anchor_weight": np.zeros(n, dtype=float),
    }

    phys_wt_names = [nm for nm, _ in wt_predictors if nm != "DEPTH"]
    can_try_joint_mv = (
        nphi_enabled
        and nphi_arr is not None
        and (not include_nphi_eff)
        and method_req in ("auto", "multivariate")
        and nphi_method_req in ("auto", "multivariate")
        and (
            method_req == "multivariate"
            or len(phys_wt_names) >= 2
            or "DTC" in phys_wt_names
        )
    )
    if can_try_joint_mv and nphi_arr is not None:
        joint_full_holder: dict = {}
        joint_res = _reconstruct_nd_multivariate_joint(
            rhob=rhob_arr,
            nphi=nphi_arr,
            good_hole=good_hole_joint,
            predictors=wt_predictors,
            ridge_alpha=ridge_alpha,
            min_train_samples=min_train_samples,
            rhob_clip=rhob_clip,
            nphi_clip=nphi_clip,
            out_full=joint_full_holder,
        )
        if joint_res is not None:
            r_syn_j, n_syn_j, preds_j, m_r_j, m_n_j = joint_res

            # Rescue any target rows missing one predictor (e.g. null RT with valid DTC+GR)
            Y_joint_fb = np.column_stack([rhob_arr, nphi_arr])
            syn_joint_fb = np.column_stack([r_syn_j, n_syn_j])
            joint_sub_filled = _fill_multivariate_subset_gaps(
                Y_joint_fb,
                syn_joint_fb,
                good_hole_joint,
                target_rhob | target_nphi,
                wt_predictors,
                ridge_alpha=ridge_alpha,
                min_train_samples=min_train_samples,
                clip_bounds=(rhob_clip, nphi_clip),
            )
            r_syn_j = syn_joint_fb[:, 0]
            n_syn_j = syn_joint_fb[:, 1]

            # Final sonic fallback for any still-unresolved RHOB/NPHI rows when DTC is valid
            if dtc_for_nd_usft is not None:
                still_r = target_rhob & (~np.isfinite(r_syn_j))
                if still_r.any():
                    res_g_j = _reconstruct_rhob_gardner(
                        rhob_arr,
                        good_hole_rhob,
                        dtc_for_nd_usft,
                        min_train_samples=min(10, min_train_samples),
                        rhob_clip=rhob_clip,
                        dt_unit="us/ft",
                    )
                    if res_g_j is not None:
                        fill_rj = still_r & np.isfinite(res_g_j[0])
                        if fill_rj.any():
                            r_syn_j[fill_rj] = res_g_j[0][fill_rj]
                            joint_sub_filled |= fill_rj
                still_n = target_nphi & (~np.isfinite(n_syn_j))
                if still_n.any():
                    vsh_s_fb = vsh_arr
                    if vsh_s_fb is None and gr_arr is not None:
                        vsh_s_fb = np.asarray(
                            estimate_vsh_gr(gr_arr), dtype=float
                        ).ravel()
                    res_s_j = _reconstruct_nphi_sonic_vsh(
                        nphi=nphi_arr,
                        good_hole=good_hole_nphi,
                        dtc=dtc_for_nd_usft,
                        vsh_gr=vsh_s_fb,
                        dt_ma=dt_ma,
                        dt_fl=dt_fl,
                        phin_sh=phin_sh,
                        ridge_alpha=ridge_alpha,
                        min_train_samples=min(10, min_train_samples),
                        nphi_clip=nphi_clip,
                        dt_unit="us/ft",
                    )
                    if res_s_j is not None:
                        fill_nj = still_n & np.isfinite(res_s_j[0])
                        if fill_nj.any():
                            n_syn_j[fill_nj] = res_s_j[0][fill_nj]
                            joint_sub_filled |= fill_nj

            # Optional physics-coupled NPHI residual calibration anchored on neu_correction(RHOB_syn, VSH_GR)
            coupling_norm = str(nphi_coupling or "physics_prior").strip().lower()
            if coupling_norm == "physics_prior":
                coupled_res = _reconstruct_nphi_physics_coupled(
                    nphi=nphi_arr,
                    rhob_syn=r_syn_j,
                    good_hole=good_hole_joint,
                    predictors=wt_predictors,
                    vsh_gr=vsh_arr,
                    gr=gr_arr,
                    rho_ma=rho_ma,
                    phin_sh=phin_sh,
                    phid_sh=phid_sh,
                    rho_water=rho_water,
                    ridge_alpha=ridge_alpha,
                    min_train_samples=min_train_samples,
                    nphi_clip=nphi_clip,
                    target_mask=target_nphi,
                )
                if coupled_res is not None:
                    n_syn_c, _, m_n_c = coupled_res
                    rmse_j = m_n_j.get("rmse")
                    rmse_c = m_n_c.get("rmse")
                    r2_j = m_n_j.get("r2")
                    weak_joint = (
                        (rmse_j is None)
                        or (rmse_j > 0.04)
                        or (r2_j is None)
                        or (r2_j < 0.50)
                    )
                    if rmse_c is not None and (
                        (rmse_j is None)
                        or (rmse_c <= 1.05 * rmse_j)
                        or (weak_joint and rmse_c <= 1.15 * rmse_j)
                    ):
                        n_syn_j = n_syn_c
                        m_n_j = m_n_c
                        nphi_physics_coupled = True

            r_ok = method_req == "multivariate" or (
                (m_r_j["r2"] is not None and m_r_j["r2"] >= 0.20)
                and (m_r_j["rmse"] is not None and m_r_j["rmse"] <= 0.18)
            )
            n_ok = nphi_method_req == "multivariate" or (
                (m_n_j["r2"] is not None and m_n_j["r2"] >= 0.15)
                and (m_n_j["rmse"] is not None and m_n_j["rmse"] <= 0.10)
            )
            r_covers = (not target_rhob.any()) or np.isfinite(
                r_syn_j[target_rhob]
            ).any()
            n_covers = (not target_nphi.any()) or np.isfinite(
                n_syn_j[target_nphi]
            ).any()
            if r_ok and n_ok and r_covers and n_covers:
                joint_mv_used = True
                rhob_syn = r_syn_j
                nphi_syn = n_syn_j
                nphi_subset_filled = joint_sub_filled.copy()

                # Splice RHOB with inside-interval clean shoulder residual tie-in
                r_splice = target_rhob & np.isfinite(rhob_syn)
                rhob_corr, rhob_edge_qc = anchor_and_splice_curve(
                    rhob_arr,
                    rhob_syn,
                    r_splice,
                    anchor_syn=joint_full_holder.get("rhob_full"),
                    depth=depth_arr,
                    badhole_mask=bh,
                    coal_mask=coal,
                    tight_mask=tight_b,
                    imputed_mask=imp_rhob_b,
                    drho=drho_arr,
                    dcali=dcali_arr,
                    gr=gr_arr,
                    dtc=dtc_for_nd_usft,
                    splice_mode=splice_mode,
                    taper_depth_ft=taper_depth_ft,
                    cv_rmse=m_r_j.get("rmse"),
                    default_max_shift=0.18,
                    edge_warn_threshold=0.08,
                    clip_bounds=rhob_clip,
                    feather_pts=feather_pts,
                )
                rhob_flag = np.zeros(n, dtype=float)
                rhob_flag[r_splice & active_rhob_bh] = 1.0
                rhob_flag[r_splice & missing_rhob_mask] = 2.0
                rhob_flag[r_splice & joint_sub_filled & active_rhob_bh] = 3.0

                r_delta_ok = r_splice & np.isfinite(rhob_arr)
                r_mean_d = (
                    round(
                        float(np.mean(rhob_corr[r_delta_ok] - rhob_arr[r_delta_ok])), 4
                    )
                    if r_delta_ok.any()
                    else 0.0
                )
                r_mean_abs_d = (
                    round(
                        float(
                            np.mean(
                                np.abs(rhob_corr[r_delta_ok] - rhob_arr[r_delta_ok])
                            )
                        ),
                        4,
                    )
                    if r_delta_ok.any()
                    else 0.0
                )
                r_valid_n = int((np.isfinite(rhob_arr) | r_splice).sum())
                r_n_recon = int(r_splice.sum())
                r_ood_count = 0
                r_ood_mask = np.zeros(n, dtype=bool)
                if r_splice.any():
                    used_p_j = [(nm, arr) for nm, arr in wt_predictors if nm in preds_j]
                    r_ood_count = _count_ood_badhole(
                        used_p_j, good_hole_joint, r_splice
                    )
                    for nm_p, arr_p in used_p_j:
                        if nm_p == "DEPTH":
                            continue
                        tr_v = arr_p[good_hole_joint & np.isfinite(arr_p)]
                        if tr_v.size >= 8:
                            p01, p99 = np.percentile(tr_v, [1, 99])
                            mrg = 0.05 * max(float(p99 - p01), 1e-6)
                            r_ood_mask |= (
                                r_splice
                                & np.isfinite(arr_p)
                                & ((arr_p < p01 - mrg) | (arr_p > p99 + mrg))
                            )
                    r_rmse_base = (
                        float(m_r_j["rmse"])
                        if (m_r_j.get("rmse") and m_r_j["rmse"] > 0)
                        else 0.06
                    )
                    r_aw = rhob_edge_qc["anchor_weight"]
                    rhob_sigma[r_splice] = np.round(
                        r_rmse_base
                        * np.sqrt(
                            1.0
                            + 0.5 * r_ood_mask[r_splice].astype(float)
                            + 0.35 * (1.0 - r_aw[r_splice])
                        ),
                        4,
                    )
                r_warns: list[str] = []
                if m_r_j["rmse"] is not None and m_r_j["rmse"] > 0.12:
                    r_warns.append(
                        f"Good-hole blind validation RMSE is elevated ({m_r_j['rmse']:.3f} g/cc); "
                        "inspect RHOB_SYN vs RHOB in gauge hole before relying on reconstructed intervals."
                    )
                if m_r_j["r2"] is not None and m_r_j["r2"] < 0.30:
                    r_warns.append(
                        f"Good-hole blind validation R² is low ({m_r_j['r2']:.2f}); "
                        "consider switching reconstruction method or using 'Ignore / Nullify' for severe washouts."
                    )
                rhob_summary = {
                    "method_requested": method_req,
                    "method_used": "multivariate",
                    "joint_multivariate": True,
                    "predictors_used": preds_j,
                    "reconstructed_count": r_n_recon,
                    "badhole_count": int(active_rhob_bh.sum()),
                    "missing_infilled_count": int((r_splice & missing_rhob_mask).sum()),
                    "subset_fallback_count": int((r_splice & joint_sub_filled).sum()),
                    "valid_count": r_valid_n,
                    "reconstructed_pct": round((r_n_recon / r_valid_n) * 100.0, 1)
                    if r_valid_n > 0
                    else 0.0,
                    "good_hole_count": int(good_hole_joint.sum()),
                    "good_hole_rmse": m_r_j["rmse"],
                    "good_hole_mae": m_r_j["mae"],
                    "good_hole_r2": m_r_j["r2"],
                    "good_hole_ccc": m_r_j.get("ccc"),
                    "good_hole_pearson_r": m_r_j.get("pearson_r"),
                    "good_hole_bias": m_r_j["bias"],
                    "mean_drhob": r_mean_d,
                    "mean_abs_drhob": r_mean_abs_d,
                    "gap_filled_with_den_corr": 0,
                    "ood_count": r_ood_count,
                    "hc_risk_count": 0,
                    "nphi_washout_risk_count": 0,
                    "splice_mode": rhob_edge_qc["splice_mode"],
                    "taper_depth_ft": rhob_edge_qc["taper_depth_ft"],
                    "max_edge_step": rhob_edge_qc["max_edge_step"],
                    "median_edge_step": rhob_edge_qc["median_edge_step"],
                    "discontinuous_edges_count": rhob_edge_qc[
                        "discontinuous_edges_count"
                    ],
                    "anchored_edges_count": rhob_edge_qc["anchored_edges_count"],
                    "rt_auto_dropped": wt_pred_meta["rt_auto_dropped"],
                    "depth_omitted_short_span": wt_pred_meta[
                        "depth_omitted_short_span"
                    ],
                    "calibration_hygiene": gh_hygiene_r,
                    "warnings": r_warns,
                }
                nphi_method_used = "multivariate"
                nphi_predictors_used = list(preds_j)
                nphi_qc = m_n_j

    # Fallback / non-joint RHOB solver
    if not joint_mv_used:
        # When NPHI is flagged severe badhole and washout-tolerant logs exist,
        # mask severe NPHI out so RHOB won't pull borehole-inflated NPHI via den_correction/gap-fill.
        has_wt_for_rhob = ("DTC" in phys_wt_names) or (len(phys_wt_names) >= 2)
        nphi_for_rhob = nphi_arr
        if (
            nphi_enabled
            and target_nphi.any()
            and method_req != "den_correction"
            and has_wt_for_rhob
        ):
            if nphi_arr is not None:
                nphi_for_rhob = np.where(target_nphi, np.nan, nphi_arr)

        try:
            rhob_corr, rhob_syn, rhob_flag, rhob_summary = reconstruct_badhole_rhob(
                rhob=rhob_arr,
                badhole_mask=bh,
                coal_mask=coal,
                nphi=nphi_for_rhob,
                vsh_gr=vsh_arr,
                gr=gr_arr,
                dtc=dtc_for_nd_usft,
                rt=rt_arr,
                depth=depth_arr,
                dcali=dcali_arr,
                hc_flag=hc_arr,
                method=method_req,
                include_nphi=include_nphi_eff,
                ridge_alpha=ridge_alpha,
                rho_ma=rho_ma,
                phin_sh=phin_sh,
                phid_sh=phid_sh,
                rho_water=rho_water,
                rhob_clip=rhob_clip,
                min_train_samples=min_train_samples,
                dt_unit="us/ft",
                feather_pts=feather_pts,
                exclude_hc_from_calibration=exclude_hc_from_calibration,
                exclude_rt_in_hc=exclude_rt_in_hc,
                tight_mask=tight_b,
                drho=drho_arr,
                imputed_mask=imp_rhob_b,
                infill_missing=infill_missing_nd,
                splice_mode=splice_mode,
                taper_depth_ft=taper_depth_ft,
            )
        except ValueError:
            # If masking severe NPHI prevented the only available fallback (den_correction),
            # retry with raw NPHI and record an explicit anti-circularity warning.
            if nphi_for_rhob is not nphi_arr:
                rhob_corr, rhob_syn, rhob_flag, rhob_summary = reconstruct_badhole_rhob(
                    rhob=rhob_arr,
                    badhole_mask=bh,
                    coal_mask=coal,
                    nphi=nphi_arr,
                    vsh_gr=vsh_arr,
                    gr=gr_arr,
                    dtc=dtc_for_nd_usft,
                    rt=rt_arr,
                    depth=depth_arr,
                    dcali=dcali_arr,
                    hc_flag=hc_arr,
                    method=method_req,
                    include_nphi=False,
                    ridge_alpha=ridge_alpha,
                    rho_ma=rho_ma,
                    phin_sh=phin_sh,
                    phid_sh=phid_sh,
                    rho_water=rho_water,
                    rhob_clip=rhob_clip,
                    min_train_samples=min_train_samples,
                    dt_unit="us/ft",
                    feather_pts=feather_pts,
                    exclude_hc_from_calibration=exclude_hc_from_calibration,
                    exclude_rt_in_hc=exclude_rt_in_hc,
                    tight_mask=tight_b,
                    drho=drho_arr,
                    imputed_mask=imp_rhob_b,
                    infill_missing=infill_missing_nd,
                    splice_mode=splice_mode,
                    taper_depth_ft=taper_depth_ft,
                )
                joint_warnings.append(
                    "No washout-tolerant sonic/GR+RT predictors were available for RHOB; "
                    "fell back to NPHI-based den_correction. Avoid relying on circular NPHI repair here."
                )
            else:
                raise
        r_rep_m = rhob_flag >= 0.5
        if r_rep_m.any():
            r_rmse_fb = (
                float(rhob_summary["good_hole_rmse"])
                if (
                    rhob_summary.get("good_hole_rmse")
                    and rhob_summary["good_hole_rmse"] > 0
                )
                else 0.06
            )
            rhob_sigma[r_rep_m] = round(r_rmse_fb, 4)

    # Resolve NPHI synthetic curve when enabled and not already produced by joint Ridge
    def _run_neu_from_rhob() -> tuple[np.ndarray, list[str], dict] | None:
        if vsh_arr is None and gr_arr is None:
            return None
        vsh_use = vsh_arr
        if vsh_use is None and gr_arr is not None:
            vsh_use = np.asarray(estimate_vsh_gr(gr_arr), dtype=float).ravel()
        # Use reconstructed RHOB (clean in good hole, repaired in badhole)
        rhob_src = np.where(np.isfinite(rhob_corr), rhob_corr, rhob_syn)
        valid_nc = np.isfinite(rhob_src) & np.isfinite(vsh_use)
        if not valid_nc.any():
            return None
        syn = np.full(n, np.nan, dtype=float)
        syn[valid_nc] = np.clip(
            np.asarray(
                neu_correction(
                    rhob_src[valid_nc],
                    vsh_gr=np.clip(vsh_use[valid_nc], 0.0, 1.0),
                    phin_sh=phin_sh,
                    phid_sh=phid_sh,
                    rho_ma=rho_ma,
                    rho_water=rho_water,
                ),
                dtype=float,
            ),
            nphi_clip[0],
            nphi_clip[1],
        )
        # Good-hole blind QC uses measured RHOB -> neu_correction vs measured NPHI (excluding HC)
        eval_gh = good_hole_joint
        if hc_arr is not None:
            gh_water = good_hole_joint & (~(np.isfinite(hc_arr) & (hc_arr >= 0.5)))
            if int(gh_water.sum()) >= 5:
                eval_gh = gh_water
        metrics = (
            _block_cv_metrics(nphi_arr[eval_gh], syn[eval_gh])
            if nphi_arr is not None
            else _block_cv_metrics(np.array([]), np.array([]))
        )
        return syn, ["RHOB_RECON", "VSH_GR"], metrics

    if nphi_enabled and nphi_arr is not None and not joint_mv_used:
        rhob_used_raw_nphi = rhob_summary.get("method_used") == "den_correction" or (
            "NPHI" in (rhob_summary.get("predictors_used") or [])
        )
        if nphi_method_req == "multivariate":
            res_n_mv = _reconstruct_rhob_multivariate(
                rhob=nphi_arr,
                good_hole=good_hole_nphi,
                predictors=wt_predictors,
                ridge_alpha=ridge_alpha,
                min_train_samples=min_train_samples,
                rhob_clip=nphi_clip,
            )
            if res_n_mv is None:
                raise ValueError(
                    "Multivariate NPHI reconstruction requires at least "
                    f"{min_train_samples} good-hole samples with valid washout-tolerant predictors (DTC, GR, or RT)."
                )
            nphi_syn, nphi_predictors_used, nphi_qc = res_n_mv
            nphi_method_used = "multivariate"
        elif nphi_method_req == "sonic_vsh":
            if dtc_for_nd_usft is None:
                raise ValueError(
                    "Sonic + VSH_GR NPHI reconstruction requires a DTC/DT sonic curve."
                )
            vsh_for_sonic = vsh_arr
            if vsh_for_sonic is None and gr_arr is not None:
                vsh_for_sonic = np.asarray(estimate_vsh_gr(gr_arr), dtype=float).ravel()
            res_s = _reconstruct_nphi_sonic_vsh(
                nphi=nphi_arr,
                good_hole=good_hole_nphi,
                dtc=dtc_for_nd_usft,
                vsh_gr=vsh_for_sonic,
                dt_ma=dt_ma,
                dt_fl=dt_fl,
                phin_sh=phin_sh,
                ridge_alpha=ridge_alpha,
                min_train_samples=min(10, min_train_samples),
                nphi_clip=nphi_clip,
                dt_unit="us/ft",
            )
            if res_s is None:
                raise ValueError(
                    "No valid DTC samples (35-220 us/ft) for Sonic + VSH_GR NPHI reconstruction."
                )
            nphi_syn, nphi_predictors_used, nphi_qc, nphi_sonic_calibrated = res_s
            nphi_method_used = "sonic_vsh"
        elif nphi_method_req == "neu_from_rhob":
            if rhob_used_raw_nphi and active_nphi_bh.any():
                # Strict anti-circularity: neu_from_rhob(den_correction(NPHI_raw)) == NPHI_raw (ΔφN = 0).
                # Automatically pivot NPHI to washout-tolerant predictors if available, else skip NPHI splice.
                n_alt_chosen = False
                if len(phys_wt_names) >= 2 or "DTC" in phys_wt_names:
                    res_alt_mv = _reconstruct_rhob_multivariate(
                        rhob=nphi_arr,
                        good_hole=good_hole_nphi,
                        predictors=wt_predictors,
                        ridge_alpha=ridge_alpha,
                        min_train_samples=min_train_samples,
                        rhob_clip=nphi_clip,
                    )
                    if res_alt_mv is not None:
                        nphi_syn, nphi_predictors_used, nphi_qc = res_alt_mv
                        nphi_method_used = "multivariate"
                        n_alt_chosen = True
                        nphi_warnings.append(
                            "RHOB used raw NPHI (den_correction); automatically pivoted NPHI repair to "
                            "washout-tolerant Ridge to prevent circular NPHI→RHOB→NPHI identity."
                        )
                if not n_alt_chosen and dtc_for_nd_usft is not None:
                    vsh_for_sonic = vsh_arr
                    if vsh_for_sonic is None and gr_arr is not None:
                        vsh_for_sonic = np.asarray(
                            estimate_vsh_gr(gr_arr), dtype=float
                        ).ravel()
                    res_alt_s = _reconstruct_nphi_sonic_vsh(
                        nphi=nphi_arr,
                        good_hole=good_hole_nphi,
                        dtc=dtc_for_nd_usft,
                        vsh_gr=vsh_for_sonic,
                        dt_ma=dt_ma,
                        dt_fl=dt_fl,
                        phin_sh=phin_sh,
                        ridge_alpha=ridge_alpha,
                        min_train_samples=min(10, min_train_samples),
                        nphi_clip=nphi_clip,
                        dt_unit="us/ft",
                    )
                    if res_alt_s is not None:
                        (
                            nphi_syn,
                            nphi_predictors_used,
                            nphi_qc,
                            nphi_sonic_calibrated,
                        ) = res_alt_s
                        nphi_method_used = "sonic_vsh"
                        n_alt_chosen = True
                        nphi_warnings.append(
                            "RHOB used raw NPHI (den_correction); automatically pivoted NPHI repair to "
                            "Sonic + VSH_GR to prevent circular NPHI→RHOB→NPHI identity."
                        )
                if not n_alt_chosen:
                    nphi_method_used = "skipped_circular"
                    nphi_predictors_used = []
                    nphi_warnings.append(
                        "Skipped NPHI splice because RHOB used raw NPHI (den_correction) and no "
                        "washout-tolerant sonic/GR+RT predictors were available; deriving NPHI back from "
                        "RHOB would be circular (ΔφN = 0). Switch primary method to Auto or Ridge."
                    )
            else:
                res_nr = _run_neu_from_rhob()
                if res_nr is None:
                    raise ValueError(
                        "Crossplot-consistent NPHI reconstruction (neu_from_rhob) requires repaired RHOB and GR/VSH_GR."
                    )
                nphi_syn, nphi_predictors_used, nphi_qc = res_nr
                nphi_method_used = "neu_from_rhob"
        else:
            # Auto hierarchy for NPHI: Multivariate (DTC/GR/RT) -> Sonic+Vsh -> neu_from_rhob (when RHOB didn't use NPHI)
            n_chosen = False
            if len(phys_wt_names) >= 2 or "DTC" in phys_wt_names:
                res_n_mv = _reconstruct_rhob_multivariate(
                    rhob=nphi_arr,
                    good_hole=good_hole_nphi,
                    predictors=wt_predictors,
                    ridge_alpha=ridge_alpha,
                    min_train_samples=min_train_samples,
                    rhob_clip=nphi_clip,
                )
                if res_n_mv is not None:
                    syn_nmv, preds_nmv, m_nmv = res_n_mv
                    r2_ok = m_nmv["r2"] is not None and m_nmv["r2"] >= 0.15
                    rmse_ok = m_nmv["rmse"] is not None and m_nmv["rmse"] <= 0.10
                    covers = (not active_nphi_bh.any()) or np.isfinite(
                        syn_nmv[active_nphi_bh]
                    ).any()
                    if r2_ok and rmse_ok and covers:
                        nphi_syn, nphi_predictors_used, nphi_qc = (
                            syn_nmv,
                            preds_nmv,
                            m_nmv,
                        )
                        nphi_method_used = "multivariate"
                        n_chosen = True

            if not n_chosen and dtc_for_nd_usft is not None:
                vsh_for_sonic = vsh_arr
                if vsh_for_sonic is None and gr_arr is not None:
                    vsh_for_sonic = np.asarray(
                        estimate_vsh_gr(gr_arr), dtype=float
                    ).ravel()
                res_s = _reconstruct_nphi_sonic_vsh(
                    nphi=nphi_arr,
                    good_hole=good_hole_nphi,
                    dtc=dtc_for_nd_usft,
                    vsh_gr=vsh_for_sonic,
                    dt_ma=dt_ma,
                    dt_fl=dt_fl,
                    phin_sh=phin_sh,
                    ridge_alpha=ridge_alpha,
                    min_train_samples=min(10, min_train_samples),
                    nphi_clip=nphi_clip,
                    dt_unit="us/ft",
                )
                if res_s is not None:
                    syn_s, preds_s, m_s, cal_s = res_s
                    covers = (not active_nphi_bh.any()) or np.isfinite(
                        syn_s[active_nphi_bh]
                    ).any()
                    rmse_ok = m_s["rmse"] is None or m_s["rmse"] <= 0.12
                    if covers and rmse_ok:
                        nphi_syn, nphi_predictors_used, nphi_qc = syn_s, preds_s, m_s
                        nphi_sonic_calibrated = cal_s
                        nphi_method_used = "sonic_vsh"
                        n_chosen = True

            if not n_chosen and not rhob_used_raw_nphi:
                res_nr = _run_neu_from_rhob()
                if res_nr is not None:
                    nphi_syn, nphi_predictors_used, nphi_qc = res_nr
                    nphi_method_used = "neu_from_rhob"
                    n_chosen = True

            if not n_chosen:
                # Last resort: relaxed multivariate on whatever washout-tolerant logs exist
                res_n_mv = _reconstruct_rhob_multivariate(
                    rhob=nphi_arr,
                    good_hole=good_hole_nphi,
                    predictors=wt_predictors,
                    ridge_alpha=ridge_alpha,
                    min_train_samples=min(6, min_train_samples),
                    rhob_clip=nphi_clip,
                )
                if res_n_mv is not None:
                    nphi_syn, nphi_predictors_used, nphi_qc = res_n_mv
                    nphi_method_used = "multivariate"
                    n_chosen = True

            if not n_chosen:
                nphi_method_used = "unavailable"
                if active_nphi_bh.any():
                    nphi_warnings.append(
                        "Insufficient washout-tolerant predictors (DTC, GR+RT) to reconstruct NPHI "
                        "without circularity; leaving NPHI unchanged on severe badhole depths."
                    )

    # Gap-fill unresolved target NPHI rows via predictor-subset fallback, Sonic+Vsh, and neu_from_rhob
    nphi_gap_filled = 0
    rhob_used_raw_nphi_final = rhob_summary.get("method_used") == "den_correction" or (
        "NPHI" in (rhob_summary.get("predictors_used") or [])
    )
    if (
        nphi_enabled
        and nphi_arr is not None
        and target_nphi.any()
        and nphi_method_used not in ("disabled", "unavailable", "skipped_circular")
    ):
        # 1. Reduced predictor-subset Ridge fallback for NPHI
        if wt_predictors:
            nphi_subset_filled |= _fill_multivariate_subset_gaps(
                nphi_arr,
                nphi_syn,
                good_hole_nphi,
                target_nphi,
                wt_predictors,
                ridge_alpha=ridge_alpha,
                min_train_samples=min_train_samples,
                clip_bounds=nphi_clip,
            )
        # 2. Sonic + VSH_GR fallback when DTC is available
        still_miss_n = target_nphi & (~np.isfinite(nphi_syn))
        if still_miss_n.any() and dtc_for_nd_usft is not None:
            vsh_s_fb2 = vsh_arr
            if vsh_s_fb2 is None and gr_arr is not None:
                vsh_s_fb2 = np.asarray(estimate_vsh_gr(gr_arr), dtype=float).ravel()
            res_s_fb2 = _reconstruct_nphi_sonic_vsh(
                nphi=nphi_arr,
                good_hole=good_hole_nphi,
                dtc=dtc_for_nd_usft,
                vsh_gr=vsh_s_fb2,
                dt_ma=dt_ma,
                dt_fl=dt_fl,
                phin_sh=phin_sh,
                ridge_alpha=ridge_alpha,
                min_train_samples=min(10, min_train_samples),
                nphi_clip=nphi_clip,
                dt_unit="us/ft",
            )
            if res_s_fb2 is not None:
                fill_ns = still_miss_n & np.isfinite(res_s_fb2[0])
                if fill_ns.any():
                    nphi_syn[fill_ns] = res_s_fb2[0][fill_ns]
                    nphi_subset_filled |= fill_ns
        # 3. Crossplot neu_from_rhob fallback (only if RHOB wasn't NPHI-derived)
        if nphi_method_used != "neu_from_rhob" and not rhob_used_raw_nphi_final:
            missing_n_bh = target_nphi & (~np.isfinite(nphi_syn))
            if missing_n_bh.any():
                res_n_fb = _run_neu_from_rhob()
                if res_n_fb is not None:
                    syn_n_fb = res_n_fb[0]
                    fill_n = missing_n_bh & np.isfinite(syn_n_fb)
                    if fill_n.any():
                        nphi_syn[fill_n] = syn_n_fb[fill_n]
                        nphi_gap_filled = int(fill_n.sum())

    # Splice NPHI:
    # 1. Mild badhole: optionally use environmental borehole correction (NPHI_ENV_CORR)
    # 2. Severe badhole / missing gaps (target_nphi): splice synthetic NPHI_SYN with anchored tie-in
    mild_env_corr_count = 0
    if nphi_enabled and nphi_arr is not None:
        nphi_corr = nphi_arr.copy()
        if use_env_corr_in_mild and nphi_env_arr is not None and mild_bh.any():
            mild_env_ok = mild_bh & np.isfinite(nphi_env_arr)
            if mild_env_ok.any():
                nphi_corr[mild_env_ok] = np.clip(
                    nphi_env_arr[mild_env_ok], nphi_clip[0], nphi_clip[1]
                )
                mild_env_corr_count = int(mild_env_ok.sum())

        nphi_splice = target_nphi & np.isfinite(nphi_syn)
        # When NPHI is derived directly from already-anchored RHOB (neu_from_rhob),
        # preserve exact VSH_DN == VSH_GR crossplot consistency without a second offset.
        nphi_eff_splice_mode = (
            "hard_splice" if nphi_method_used == "neu_from_rhob" else splice_mode
        )
        nphi_corr, nphi_edge_qc = anchor_and_splice_curve(
            nphi_corr,
            nphi_syn,
            nphi_splice,
            anchor_syn=(
                joint_full_holder.get("nphi_full")
                if (joint_mv_used and not nphi_physics_coupled)
                else None
            ),
            depth=depth_arr,
            badhole_mask=bh,
            coal_mask=coal,
            tight_mask=tight_b,
            imputed_mask=imp_nphi_b,
            drho=drho_arr,
            dcali=dcali_arr,
            gr=gr_arr,
            dtc=dtc_for_nd_usft,
            splice_mode=nphi_eff_splice_mode,
            taper_depth_ft=taper_depth_ft,
            cv_rmse=nphi_qc.get("rmse"),
            default_max_shift=0.10,
            edge_warn_threshold=0.05,
            clip_bounds=nphi_clip,
            feather_pts=feather_pts,
        )
        nphi_flag = np.zeros(n, dtype=float)
        nphi_flag[nphi_splice & active_nphi_bh] = 1.0
        nphi_flag[nphi_splice & missing_nphi_mask] = 2.0
        nphi_flag[nphi_splice & nphi_subset_filled & active_nphi_bh] = 3.0

        if nphi_splice.any():
            n_rmse_base = (
                float(nphi_qc["rmse"])
                if (nphi_qc.get("rmse") and nphi_qc["rmse"] > 0)
                else 0.04
            )
            n_aw = nphi_edge_qc["anchor_weight"]
            nphi_sigma[nphi_splice] = np.round(
                n_rmse_base * np.sqrt(1.0 + 0.35 * (1.0 - n_aw[nphi_splice])),
                4,
            )

        # NPHI guardrail warnings
        nphi_hc_risk_count = 0
        if nphi_splice.any():
            hc_risk_n = np.zeros(n, dtype=bool)
            if hc_arr is not None:
                hc_risk_n |= np.isfinite(hc_arr) & (hc_arr >= 0.5)
            if rt_arr is not None and good_hole_rhob.any():
                rt_good = rt_arr[good_hole_rhob & np.isfinite(rt_arr) & (rt_arr > 0)]
                if rt_good.size >= 5:
                    rt_thresh = max(10.0, 3.0 * float(np.median(rt_good)))
                    rt_elev = np.isfinite(rt_arr) & (rt_arr >= rt_thresh)
                    if vsh_arr is not None:
                        rt_elev &= (~np.isfinite(vsh_arr)) | (vsh_arr < 0.45)
                    hc_risk_n |= rt_elev
            nphi_hc_risk_count = int((nphi_splice & hc_risk_n).sum())
            if nphi_hc_risk_count > 0:
                nphi_warnings.append(
                    f"{nphi_hc_risk_count} severe badhole sample(s) show elevated RT or HC flags; "
                    "reconstructed NPHI reflects water-leg calibration and may mask gas hydrogen-index depression."
                )

        if nphi_qc["rmse"] is not None and nphi_qc["rmse"] > 0.06:
            nphi_warnings.append(
                f"Good-hole blind validation RMSE for NPHI is elevated ({nphi_qc['rmse']:.3f} v/v); "
                "inspect NPHI_SYN vs NPHI in gauge hole before relying on reconstructed intervals."
            )
        if nphi_qc["r2"] is not None and nphi_qc["r2"] < 0.25:
            nphi_warnings.append(
                f"Good-hole blind validation R² for NPHI is low ({nphi_qc['r2']:.2f}); "
                "consider switching NPHI reconstruction method or restricting scope to severe washouts."
            )

        n_delta_ok = nphi_splice & np.isfinite(nphi_arr)
        if n_delta_ok.any():
            dnphi = nphi_corr[n_delta_ok] - nphi_arr[n_delta_ok]
            mean_dnphi = round(float(np.mean(dnphi)), 4)
            mean_abs_dnphi = round(float(np.mean(np.abs(dnphi))), 4)
        else:
            mean_dnphi = 0.0
            mean_abs_dnphi = 0.0

        valid_nphi_n = int((np.isfinite(nphi_arr) | nphi_splice).sum())
        n_nphi_recon = int(nphi_splice.sum())
        nphi_summary = {
            "enabled": True,
            "scope": scope_norm,
            "dcali_threshold": float(nphi_dcali_threshold),
            "nphi_max_threshold": float(nphi_max_threshold),
            "method_requested": nphi_method_req,
            "method_used": nphi_method_used,
            "joint_multivariate": joint_mv_used,
            "predictors_used": nphi_predictors_used,
            "reconstructed_count": n_nphi_recon,
            "severe_badhole_count": int(active_nphi_bh.sum()),
            "missing_infilled_count": int((nphi_splice & missing_nphi_mask).sum()),
            "subset_fallback_count": int((nphi_splice & nphi_subset_filled).sum()),
            "mild_badhole_count": int(mild_bh.sum()),
            "mild_env_corr_count": mild_env_corr_count,
            "valid_count": valid_nphi_n,
            "reconstructed_pct": round((n_nphi_recon / valid_nphi_n) * 100.0, 1)
            if valid_nphi_n > 0
            else 0.0,
            "good_hole_count": int(
                good_hole_joint.sum() if joint_mv_used else good_hole_nphi.sum()
            ),
            "good_hole_rmse": nphi_qc["rmse"],
            "good_hole_mae": nphi_qc["mae"],
            "good_hole_r2": nphi_qc["r2"],
            "good_hole_ccc": nphi_qc.get("ccc"),
            "good_hole_pearson_r": nphi_qc.get("pearson_r"),
            "good_hole_bias": nphi_qc["bias"],
            "mean_dnphi": mean_dnphi,
            "mean_abs_dnphi": mean_abs_dnphi,
            "gap_filled_with_neu_from_rhob": nphi_gap_filled,
            "physics_coupled": nphi_physics_coupled,
            "splice_mode": nphi_edge_qc["splice_mode"],
            "taper_depth_ft": nphi_edge_qc["taper_depth_ft"],
            "max_edge_step": nphi_edge_qc["max_edge_step"],
            "median_edge_step": nphi_edge_qc["median_edge_step"],
            "discontinuous_edges_count": nphi_edge_qc["discontinuous_edges_count"],
            "anchored_edges_count": nphi_edge_qc["anchored_edges_count"],
            "calibration_hygiene": gh_hygiene_n,
            "hc_risk_count": nphi_hc_risk_count,
            "warnings": nphi_warnings,
        }
        if nphi_sonic_calibrated is not None:
            nphi_summary["sonic_calibrated"] = nphi_sonic_calibrated
    else:
        nphi_summary = {
            "enabled": False,
            "scope": scope_norm,
            "method_requested": nphi_method_req,
            "method_used": "disabled",
            "predictors_used": [],
            "reconstructed_count": 0,
            "severe_badhole_count": 0,
            "mild_badhole_count": int(active_rhob_bh.sum()),
            "mild_env_corr_count": 0,
            "valid_count": int(np.isfinite(nphi_arr).sum())
            if nphi_arr is not None
            else 0,
            "reconstructed_pct": 0.0,
            "good_hole_count": int(good_hole_nphi.sum()),
            "good_hole_rmse": None,
            "good_hole_mae": None,
            "good_hole_r2": None,
            "good_hole_bias": None,
            "mean_dnphi": 0.0,
            "mean_abs_dnphi": 0.0,
            "gap_filled_with_neu_from_rhob": 0,
            "hc_risk_count": 0,
            "warnings": [],
        }

    # Joint NPHI-RHOB crossplot consistency QC on reconstructed badhole rows
    vsh_dn_vs_gr_mae: float | None = None
    vsh_dn_vs_gr_median_abs: float | None = None
    phantom_crossover_count = 0
    vsh_qc_ref = vsh_arr
    if vsh_qc_ref is None and gr_arr is not None and np.isfinite(gr_arr).any():
        vsh_qc_ref = np.asarray(estimate_vsh_gr(gr_arr), dtype=float).ravel()

    any_repaired_bh = (
        (target_rhob | target_nphi) & np.isfinite(rhob_corr) & np.isfinite(nphi_corr)
    )
    if (
        any_repaired_bh.any()
        and vsh_qc_ref is not None
        and abs(float(rho_ma) - float(rho_water)) > 1e-6
        and abs(float(phin_sh) - float(phid_sh)) > 1e-4
    ):
        eval_xplot = any_repaired_bh & np.isfinite(vsh_qc_ref)
        if eval_xplot.any():
            phid_eval = (float(rho_ma) - rhob_corr[eval_xplot]) / (
                float(rho_ma) - float(rho_water)
            )
            vsh_dn_eval = (nphi_corr[eval_xplot] - phid_eval) / (
                float(phin_sh) - float(phid_sh)
            )
            vsh_gr_eval = np.clip(vsh_qc_ref[eval_xplot], 0.0, 1.0)
            vsh_abs_diff = np.abs(np.clip(vsh_dn_eval, 0.0, 1.0) - vsh_gr_eval)
            vsh_dn_vs_gr_mae = round(float(np.mean(vsh_abs_diff)), 4)
            vsh_dn_vs_gr_median_abs = round(float(np.median(vsh_abs_diff)), 4)
            phantom_crossover_count = int(
                np.sum((vsh_gr_eval >= 0.45) & (vsh_dn_eval < -0.05))
            )
            if vsh_dn_vs_gr_median_abs > 0.15:
                joint_warnings.append(
                    f"Reconstructed (NPHI, RHOB) crossplot VSH_DN diverges from VSH_GR "
                    f"(median |ΔVSH| = {vsh_dn_vs_gr_median_abs:.2f}); check NPHI badhole scope or matrix endpoints."
                )
            if phantom_crossover_count > 0:
                joint_warnings.append(
                    f"{phantom_crossover_count} shaly badhole sample(s) show negative VSH_DN "
                    "(phantom gas crossover) after reconstruction."
                )

    # Stage 3 (Optional): Repair DTS last using clean DTC_CORR and RHOB_DEN_CORR
    dts_scope_norm = (dts_scope or "off").strip().lower()
    dts_corr: np.ndarray | None = None
    dts_syn: np.ndarray | None = None
    dts_flag: np.ndarray | None = None
    dts_summary: dict = {
        "enabled": False,
        "scope": "off",
        "method_requested": (dts_method or "auto").strip().lower(),
        "method_used": "disabled",
        "predictors_used": [],
        "reconstructed_count": 0,
        "badhole_count": 0,
        "vp_vs_fixed_count": 0,
        "valid_count": int(np.isfinite(dts_arr).sum()) if dts_arr is not None else 0,
        "reconstructed_pct": 0.0,
        "good_hole_count": 0,
        "good_hole_rmse": None,
        "good_hole_mae": None,
        "good_hole_r2": None,
        "good_hole_ccc": None,
        "good_hole_pearson_r": None,
        "good_hole_bias": None,
        "mean_ddts": 0.0,
        "mean_abs_ddts": 0.0,
        "hc_risk_count": 0,
        "unit": "us/ft",
        "warnings": [],
    }
    if dts_arr is not None and dts_scope_norm not in ("off", "none", "disabled"):
        dtc_for_dts = dtc_corr if dtc_corr is not None else dtc_arr
        dts_corr, dts_syn, dts_flag, dts_summary = reconstruct_badhole_dts(
            dts=dts_arr,
            dtc=dtc_for_dts,
            badhole_mask=bh,
            coal_mask=coal,
            rhob=rhob_corr,
            gr=gr_arr,
            vsh_gr=vsh_arr,
            rt=rt_arr,
            nphi=nphi_corr if nphi_enabled else None,
            depth=depth_arr,
            dcali=dcali_arr,
            hc_flag=hc_arr,
            dts_qc_conf=dts_conf_arr,
            scope=dts_scope_norm,
            method=dts_method,
            include_nphi=False,
            dts_dcali_threshold=dts_dcali_threshold,
            dts_conf_threshold=dts_conf_threshold,
            ridge_alpha=ridge_alpha,
            dt_unit=dt_unit,
            feather_pts=feather_pts,
            exclude_hc_from_calibration=True,
            lith_model=lith_model,
            min_train_samples=min_train_samples,
        )

    combined_warnings = (
        list(joint_warnings)
        + list(dtc_summary.get("warnings") or [])
        + list(rhob_summary.get("warnings") or [])
        + list(nphi_summary.get("warnings") or [])
        + list(dts_summary.get("warnings") or [])
    )
    joint_summary = {
        "nphi_scope": scope_norm,
        "nphi_enabled": nphi_enabled,
        "dtc_scope": dtc_scope_norm,
        "dtc_enabled": bool(dtc_summary.get("enabled")),
        "dts_scope": dts_scope_norm,
        "dts_enabled": bool(dts_summary.get("enabled")),
        "joint_multivariate": joint_mv_used,
        "anti_circular_enforced": anti_circular_enforced,
        "badhole_rhob_count": int(active_rhob_bh.sum()),
        "badhole_nphi_count": int(active_nphi_bh.sum()),
        "missing_rhob_count": int(missing_rhob_mask.sum()),
        "missing_nphi_count": int(missing_nphi_mask.sum()),
        "infill_missing_nd": bool(infill_missing_nd),
        "splice_mode": str(rhob_summary.get("splice_mode", splice_mode)),
        "taper_depth_ft": float(rhob_summary.get("taper_depth_ft", taper_depth_ft)),
        "max_edge_drhob": rhob_summary.get("max_edge_step"),
        "max_edge_dnphi": nphi_summary.get("max_edge_step"),
        "rt_auto_dropped": bool(wt_pred_meta["rt_auto_dropped"]),
        "depth_omitted_short_span": bool(wt_pred_meta["depth_omitted_short_span"]),
        "calibration_hygiene": gh_hygiene_r,
        "badhole_dtc_count": int(dtc_summary.get("badhole_count", 0)),
        "badhole_dts_count": int(dts_summary.get("badhole_count", 0)),
        "mild_badhole_count": int(mild_bh.sum()),
        "mild_env_corr_count": mild_env_corr_count,
        "vsh_dn_vs_gr_mae": vsh_dn_vs_gr_mae,
        "vsh_dn_vs_gr_median_abs": vsh_dn_vs_gr_median_abs,
        "phantom_crossover_count": phantom_crossover_count,
        "dtc": dtc_summary,
        "rhob": rhob_summary,
        "nphi": nphi_summary,
        "dts": dts_summary,
        "warnings": combined_warnings,
    }

    return {
        "rhob_corr": rhob_corr,
        "rhob_syn": rhob_syn,
        "rhob_flag": rhob_flag,
        "rhob_sigma": rhob_sigma,
        "nphi_corr": nphi_corr,
        "nphi_syn": nphi_syn,
        "nphi_flag": nphi_flag,
        "nphi_sigma": nphi_sigma,
        "dtc_corr": dtc_corr,
        "dtc_syn": dtc_syn,
        "dtc_flag": dtc_flag,
        "dts_corr": dts_corr,
        "dts_syn": dts_syn,
        "dts_flag": dts_flag,
        "badhole_rhob_mask": active_rhob_bh,
        "badhole_nphi_mask": active_nphi_bh,
        "missing_rhob_mask": missing_rhob_mask,
        "missing_nphi_mask": missing_nphi_mask,
        "rhob_summary": rhob_summary,
        "nphi_summary": nphi_summary,
        "dtc_summary": dtc_summary,
        "dts_summary": dts_summary,
        "joint_summary": joint_summary,
    }


def quick_qc(well_data, return_fig=False):
    """Perform a quick quality control analysis on processed well data.

    This function generates QC flags, calculates a reservoir summary, and optionally
    creates distribution and depth plots for key petrophysical properties. It is
    designed to process data for a single well.

    Args:
        well_data (pd.DataFrame): The input DataFrame containing processed well log data.
        return_fig (bool, optional): If True, generates and returns matplotlib figures. Defaults to False.

    Returns:
        tuple: A tuple containing:
            - The input DataFrame with added 'QC_FLAG' and other flags.
            - A DataFrame summarizing key petrophysical properties.
            - A distribution plot figure (if `return_fig` is True, else None).
            - A depth plot figure (if `return_fig` is True, else None).
    """
    return_df = well_data.copy()
    return_df["ZONES"] = "ALL"
    return_df["QC_FLAG"] = 0
    return_df["PERM"] = return_df["PERM"].clip(lower=1e-3, upper=1e5)

    cutoffs = {"VSHALE": 0.4, "PHIT": 0.01, "SWT": 0.9}
    _, return_df["RES_FLAG"], _ = flag_interval(
        return_df["VCLAY"], return_df["PHIT"], return_df["SWT"], cutoffs
    )
    return_df["ALL_FLAG"] = 1

    # Check average swt in non-reservoir zone
    return_df["QC_FLAG"] = np.where(
        (return_df["RES_FLAG"] == 0) & (return_df["SWT"] < 0.8), 3, return_df["QC_FLAG"]
    )

    # Summarize
    summary_df = calc_reservoir_summary(
        return_df.DEPTH,
        return_df.VCLAY,
        return_df.PHIT,
        return_df.SWT,
        return_df.PERM,
        return_df.ZONES,
    )
    summary_df.columns = [col.upper() for col in summary_df.columns]
    for group in ["all", "reservoir"]:
        index = (
            return_df["ALL_FLAG"] == 1 if group == "all" else return_df["RES_FLAG"] == 1
        )
        data = return_df[index]

        # Calculate average and standard deviation
        temp_df = data.groupby("ZONES").agg(
            {
                "GR": ["mean", "std"],
                "RT": ["mean", "std"],
                "NPHI": ["mean", "std"],
                "RHOB": ["mean", "std"],
            }
        )
        # Rename columns
        cols_rename = [f"{stat}_{col}" for col, stat in temp_df.columns]
        cols_rename = [
            col.replace("mean", "AV").replace("std", "STD") for col in cols_rename
        ]
        temp_df.columns = cols_rename

        summary_df.loc[
            summary_df.FLAG == group, ["AV_GR", "AV_RT", "AV_NPHI", "AV_RHOB"]
        ] = temp_df[["AV_GR", "AV_RT", "AV_NPHI", "AV_RHOB"]].values

        summary_df.loc[
            summary_df.FLAG == group, ["STD_GR", "STD_RT", "STD_NPHI", "STD_RHOB"]
        ] = temp_df[["STD_GR", "STD_RT", "STD_NPHI", "STD_RHOB"]].values

        summary_df.loc[summary_df.FLAG == group, "QC_FLAG_COUNT"] = (
            data.where(data["QC_FLAG"] == 1, 0).groupby("ZONES")["QC_FLAG"].sum().values
        )

        summary_df.loc[summary_df.FLAG == group, "QC_FLAG_mode"] = (
            data.groupby("ZONES")["QC_FLAG"].agg(lambda x: x.mode()).values
        )

    if return_fig:
        # Distribution plot
        dist_fig, axs = plt.subplots(4, 1, figsize=(5, 10))
        for group, data in return_df.groupby("RES_FLAG"):
            label = "RES" if group == 1 else "NON-RES"
            axs[0].hist(data["VCLAY"], bins=100, alpha=0.7, label=label, range=[0, 1])
            axs[1].hist(data["PHIT"], bins=100, alpha=0.7, label=label, range=[0, 0.5])
            axs[2].hist(data["SWT"], bins=100, alpha=0.7, label=label, range=[0, 1])
            axs[3].hist(
                np.log10(data["PERM"]), bins=100, alpha=0.7, label=f"Log PERM_{label}"
            )
        axs[0].set_title("VSHALE Distribution")
        axs[0].legend()

        axs[1].set_title("PHIT Distribution")
        axs[1].legend()

        axs[2].set_title("SWT Distribution")
        axs[2].set_yscale("log")
        axs[2].legend()

        axs[3].set_title("Log PERM Distribution")
        axs[3].set_yscale("log")
        axs[3].legend()

        dist_fig.tight_layout()

        # Depth plot
        depth_fig, axs = plt.subplots(4, 1, figsize=(20, 5), sharex=True)
        axs[0].plot(return_df["DEPTH"], return_df["VCLAY"], label="VSHALE")
        # Compare vsh_gr and vsh_dn
        if "VSH_GR" in return_df.columns:
            return_df["QC_FLAG"] = np.where(
                abs(return_df["VSH_GR"] - return_df["VCLAY"]) > 0.1,
                1,
                return_df["QC_FLAG"],
            )
            axs[0].plot(return_df["DEPTH"], return_df["VSH_GR"], label="VSH_GR")
        axs[0].set_frame_on(False)
        axs[0].set_title("VSHALE")
        axs[0].legend()

        axs[1].plot(return_df["DEPTH"], return_df["PHIT"], label="PHIT")
        # Compare phit_dn and phit_d
        if "PHID" in return_df.columns:
            return_df["QC_FLAG"] = np.where(
                abs(return_df["PHIT"] - return_df["PHID"]) > 0.1,
                2,
                return_df["QC_FLAG"],
            )
            axs[1].plot(return_df["DEPTH"], return_df["PHID"], label="PHID")
        axs[1].set_frame_on(False)
        axs[1].set_title("PHIT")
        axs[1].legend()

        axs[2].plot(return_df["DEPTH"], return_df["SWT"], label="SWT")
        axs[2].plot(return_df["DEPTH"], return_df["RES_FLAG"], label="RES_FLAG")
        axs[2].set_frame_on(False)
        axs[2].set_title("SWT")
        axs[2].legend()

        axs[3].plot(return_df["DEPTH"], return_df["QC_FLAG"], label="QC_FLAG")
        axs[3].set_frame_on(False)
        axs[3].set_title("QC_FLAG")
        axs[3].legend()

        depth_fig.tight_layout()

        return return_df, summary_df, dist_fig, depth_fig

    else:
        return return_df, summary_df, None, None


def quick_compare(field_data, level="WELL", return_fig=False):
    """Perform a quick comparison of petrophysical properties across multiple wells or zones.

    This function iterates through the field data, performs a quick QC on each well,
    and aggregates the summary statistics. It can optionally generate a figure
    with box plots, histograms, and summary tables for key properties.

    Args:
        field_data (pd.DataFrame): A DataFrame containing data for multiple wells.
        level (str, optional): The level of comparison, either 'WELL' or 'ZONE'. Defaults to 'WELL'.
        return_fig (bool, optional): Whether to return figure. Defaults to False.

    Returns:
        tuple[pd.DataFrame, plt.Figure or None]: A tuple containing the comparison DataFrame and the generated figure (or None).
    """
    assert level in ["WELL", "ZONE"], "Level must be either 'WELL' or 'ZONE'"
    field_data["ZONES"] = "ALL" if level == "WELL" else field_data["ZONES"]
    compare_df = pd.DataFrame()
    for well, well_data in field_data.groupby("WELL_NAME"):
        logger.info(f"Processing {well}")
        _, summary_df, _, _ = quick_qc(well_data, return_fig=False)
        summary_df.insert(0, "WELL_NAME", well)
        compare_df = pd.concat([compare_df, summary_df])
    logger.info("Finished processing all wells.")

    if return_fig:
        # Box plot
        curves = [
            "AV_GR",
            "AV_RT",
            "AV_NPHI",
            "AV_RHOB",
            "AV_VSHALE",
            "AV_PHIT",
            "AV_SWT",
            "AV_PERM_GM",
        ]
        no_curves = len(curves)
        plot_df = compare_df[compare_df.FLAG == "all"]
        idx_percentiles = [
            int(x * (len(plot_df) - 1)) for x in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
        ]
        fig, axes = plt.subplots(
            no_curves,
            3,
            figsize=(7, 2.5 * no_curves),
            gridspec_kw={"width_ratios": [1, 3, 5]},
        )
        for i, curve in enumerate(curves):
            # Box plot
            axes[i, 0].set_title(curve)
            axes[i, 0].boxplot(plot_df[curve], labels=[""])

            # Distribution plot
            axes[i, 1].hist(
                plot_df[curve], bins=25, alpha=0.7, orientation="horizontal"
            )

            # Summary table
            df = (
                plot_df[["WELL_NAME", curve]]
                .sort_values(by=curve, ascending=True)
                .reset_index(drop=True)
            )
            df = df.loc[idx_percentiles, :].round(2)
            df["PERCENTILES"] = ["0%", "10%", "25%", "50%", "75%", "90%", "100%"]
            df = df[["PERCENTILES", curve, "WELL_NAME"]]
            axes[i, 2].table(
                cellText=df.values,
                colLabels=df.columns,
                loc="center",
                cellLoc="center",
                colColours=["#f2f2f2"] * 3,
            )
            axes[i, 2].axis("off")

        plt.tight_layout()
        return compare_df.reset_index(drop=True), fig

    else:
        return compare_df.reset_index(drop=True), None


def extract_quick_stats(compare_df, flag="all"):
    """Extract descriptive statistics from a comparison DataFrame.

    This function filters a comparison DataFrame (typically generated by `quick_compare`)
    by a specified flag and calculates summary statistics for key petrophysical properties.

    Args:
        compare_df (pd.DataFrame): The input comparison DataFrame.
        flag (str, optional): The flag to filter the DataFrame by (e.g., 'all', 'reservoir', 'pay'). Defaults to 'all'.

    Returns:
        pd.DataFrame: A DataFrame containing the descriptive statistics.
    """
    compare_df = compare_df[compare_df.FLAG == flag].copy()
    # Extract quick stats
    reqs = ["PHIT", "SWT"]
    stats_df = pd.DataFrame()
    for col in compare_df.columns:
        if any(req in col for req in reqs) or col in ["NET", "NTG"]:
            stats = compare_df[col].describe(percentiles=[0.1, 0.5, 0.9])
            stats_df[col] = stats

    return round(stats_df, 3)


def log_normalization(
    df: pd.DataFrame,
    logs: list[str] | tuple[str, ...] = ("GR", "NPHI"),
    method: str = "minmax",
    quantiles: tuple[float, float] = (0.05, 0.95),
    inplace: bool = False,
    suffix: str = "_NORM",
) -> pd.DataFrame:
    """Perform global log normalization (min-max, quantile, or z-score) across a DataFrame.

    Args:
        df (pd.DataFrame): Input DataFrame containing well log curves.
        logs (list[str] | tuple[str, ...], optional): Log columns to normalize. Defaults to ("GR", "NPHI").
        method (str, optional): Normalization method: 'minmax', 'quantile', or 'zscore'. Defaults to 'minmax'.
        quantiles (tuple[float, float], optional): Low and high quantiles when `method='quantile'`. Defaults to (0.05, 0.95).
        inplace (bool, optional): If True, overwrites the original log columns. If False, writes to `<log><suffix>`. Defaults to False.
        suffix (str, optional): Suffix for normalized columns when `inplace=False`. Defaults to '_NORM'.

    Returns:
        pd.DataFrame: DataFrame with normalized log curves.
    """
    method_lower = method.lower()
    if method_lower not in ("minmax", "quantile", "zscore", "z-score"):
        raise ValueError(
            f"Unsupported normalization method '{method}'. Choose from 'minmax', 'quantile', or 'zscore'."
        )

    out_df = df.copy()
    if isinstance(logs, str):
        logs = [logs]

    q_low, q_high = quantiles
    if not (0.0 <= q_low < q_high <= 1.0):
        raise ValueError(
            f"quantiles must satisfy 0.0 <= q_low < q_high <= 1.0, got {quantiles}."
        )

    for col in logs:
        if col not in out_df.columns:
            continue
        series = pd.to_numeric(out_df[col], errors="coerce")
        target_col = col if inplace else f"{col}{suffix}"

        if method_lower == "minmax":
            vmin = series.min()
            vmax = series.max()
            denom = vmax - vmin
            if pd.isna(denom) or abs(denom) < 1e-12:
                out_df[target_col] = np.where(series.notna(), 0.0, np.nan)
            else:
                out_df[target_col] = (series - vmin) / denom
        elif method_lower == "quantile":
            vmin = series.quantile(q_low)
            vmax = series.quantile(q_high)
            denom = vmax - vmin
            if pd.isna(denom) or abs(denom) < 1e-12:
                out_df[target_col] = np.where(series.notna(), 0.0, np.nan)
            else:
                out_df[target_col] = (series - vmin) / denom
        else:  # zscore / z-score
            mean_val = series.mean()
            std_val = series.std()
            if pd.isna(std_val) or abs(std_val) < 1e-12:
                out_df[target_col] = np.where(series.notna(), 0.0, np.nan)
            else:
                out_df[target_col] = (series - mean_val) / std_val

    return out_df


def normalize_by_zone(
    df: pd.DataFrame,
    key_well: str | None = None,
    zone_col: str = "ZONES",
    quantiles: tuple[float, float] = (0.05, 0.95),
    logs: list[str] | tuple[str, ...] = ("GR", "NPHI"),
    well_col: str = "WELL_NAME",
    method: str = "quantile",
    n_quantiles: int = 101,
    inplace: bool = False,
    suffix: str = "_NORM",
    return_report: bool = False,
    exclude_badhole: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Perform stratigraphic (zone-by-zone) multi-well quantile or histogram log normalization.

    Normalizes log curves (e.g., GR, NPHI, RHOB, DT) across 50+ multi-vintage wells
    within each stratigraphic formation/zone independently, calibrating each target
    well's distribution to match a reference `key_well` (or the multi-well field
    median per zone if `key_well` is None or absent in a zone). This removes vintage
    tool calibration drift and borehole environmental shifts between wells without
    smearing true geological/lithological differences across zones.

    Supports two stratigraphic normalization modes via `method`:
    1. `'quantile'` (default): Linear shift-and-stretch matching low and high quantile
       anchors `(P_low, P_high)` (e.g., clean sand line and shale baseline):
       $$X_{\\text{norm}} = P_{\\text{low, ref}}^{(z)} + \\frac{X - P_{\\text{low, well}}^{(z)}}{P_{\\text{high, well}}^{(z)} - P_{\\text{low, well}}^{(z)}} \\left(P_{\\text{high, ref}}^{(z)} - P_{\\text{low, ref}}^{(z)}\\right)$$
    2. `'histogram'` (or `'cdf'`): Non-linear empirical CDF / multi-quantile histogram
       matching across `n_quantiles` evaluation points within each zone, aligning the
       full distribution shape of each well to the reference key well or field median CDF.

    Args:
        df (pd.DataFrame): Input multi-well DataFrame.
        key_well (str | None, optional): Name of the reference key well in `well_col`.
            If None or if `key_well` has no valid data in a given zone, the zone-level
            field median of well quantiles is used as the reference anchor. Defaults to None.
        zone_col (str, optional): Column name identifying stratigraphic zones/formations.
            Defaults to 'ZONES'.
        quantiles (tuple[float, float], optional): Tuple of `(q_low, q_high)` quantiles
            in `(0, 1)` used as low and high anchors. Defaults to (0.05, 0.95).
        logs (list[str] | tuple[str, ...], optional): Log curves to normalize.
            Defaults to ('GR', 'NPHI').
        well_col (str, optional): Column name identifying wells. Defaults to 'WELL_NAME'.
        method (str, optional): Normalization method: `'quantile'` (linear two-point
            percentile scaling) or `'histogram'` / `'cdf'` (piecewise empirical CDF
            histogram matching). Defaults to `'quantile'`.
        n_quantiles (int, optional): Number of quantile grid points for `'histogram'`
            matching. Defaults to 101.
        inplace (bool, optional): If True, overwrites the input log columns in the returned
            DataFrame in addition to writing `<log><suffix>`. Defaults to False.
        suffix (str, optional): Suffix appended to normalized log column names.
            Defaults to '_NORM'.
        return_report (bool, optional): If True, returns `(normalized_df, report_df)`
            containing per-well, per-zone, per-log shift, scale, and quantile diagnostics.
            Defaults to False.
        exclude_badhole (bool, optional): If True, excludes rows flagged by `BADHOLE` when
            computing zone quantile/histogram statistics. Defaults to False.

    Returns:
        pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]: A copy of `df` with normalized
        curves (and `report_df` if `return_report=True`).
    """
    q_low, q_high = quantiles
    if not (0.0 <= q_low < q_high <= 1.0):
        raise ValueError(
            f"quantiles must satisfy 0.0 <= q_low < q_high <= 1.0, got {quantiles}."
        )

    method_lower = method.lower()
    if method_lower not in ("quantile", "histogram", "cdf"):
        raise ValueError(
            f"Unsupported method '{method}'. Choose from 'quantile' or 'histogram'."
        )

    if zone_col not in df.columns:
        raise ValueError(f"Zone column '{zone_col}' not found in DataFrame.")
    if well_col not in df.columns:
        raise ValueError(f"Well column '{well_col}' not found in DataFrame.")

    if isinstance(logs, str):
        logs = [logs]

    present_logs = [col for col in logs if col in df.columns]
    if not present_logs:
        raise ValueError(f"None of the specified logs {logs} were found in DataFrame.")

    out_df = df.copy()
    report_rows: list[dict] = []

    # Initialize output columns as float copies of original curves
    for col in present_logs:
        out_df[col] = pd.to_numeric(out_df[col], errors="coerce").astype(float)
        if not inplace and suffix:
            out_df[f"{col}{suffix}"] = out_df[col].copy()

    q_grid = np.linspace(0.0, 1.0, max(int(n_quantiles), 11))

    # Group by stratigraphic zone
    for zone_name, zone_df in out_df.groupby(zone_col, dropna=False):
        if pd.isna(zone_name):
            continue

        for col in present_logs:
            target_col = col if (inplace or not suffix) else f"{col}{suffix}"

            # Compute (p_low, p_high) and full quantile grid for every well in this zone
            well_stats: dict[str, tuple[float, float]] = {}
            well_cdfs: dict[str, np.ndarray] = {}
            for well_name, well_zone_df in zone_df.groupby(well_col, dropna=False):
                val_series = well_zone_df[col]
                if exclude_badhole:
                    for bh_col in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG"):
                        if bh_col in well_zone_df.columns:
                            bh_mask = (
                                pd.to_numeric(
                                    well_zone_df[bh_col], errors="coerce"
                                ).fillna(0.0)
                                >= 0.5
                            )
                            if (~bh_mask & val_series.notna()).sum() >= 5:
                                val_series = val_series.where(~bh_mask)
                            break
                valid_vals = val_series.dropna().to_numpy(dtype=float)
                if len(valid_vals) < 2:
                    continue
                p_low = float(np.nanquantile(valid_vals, q_low))
                p_high = float(np.nanquantile(valid_vals, q_high))
                well_stats[well_name] = (p_low, p_high)
                if method_lower in ("histogram", "cdf"):
                    well_cdfs[well_name] = np.nanquantile(valid_vals, q_grid)

            if not well_stats:
                continue

            # Determine reference (p_low_ref, p_high_ref) and reference CDF from key_well or field median
            if (
                key_well is not None
                and key_well in well_stats
                and (well_stats[key_well][1] - well_stats[key_well][0]) > 1e-12
            ):
                p_low_ref, p_high_ref = well_stats[key_well]
                ref_cdf = well_cdfs.get(key_well)
                ref_source = str(key_well)
            else:
                if key_well is not None and key_well not in well_stats:
                    logger.warning(
                        f"[normalize_by_zone] key_well '{key_well}' missing or insufficient data "
                        f"in zone '{zone_name}' for '{col}'. Falling back to field median quantiles."
                    )
                p_low_ref = float(np.median([v[0] for v in well_stats.values()]))
                p_high_ref = float(np.median([v[1] for v in well_stats.values()]))
                ref_cdf = (
                    np.median(np.vstack(list(well_cdfs.values())), axis=0)
                    if well_cdfs
                    else None
                )
                ref_source = "FIELD_MEDIAN"

            ref_span = p_high_ref - p_low_ref
            if abs(ref_span) < 1e-12:
                continue

            # Normalize each well in this zone toward the reference
            for well_name, well_zone_df in zone_df.groupby(well_col, dropna=False):
                if well_name not in well_stats:
                    continue
                p_low_w, p_high_w = well_stats[well_name]
                well_span = p_high_w - p_low_w
                idx = well_zone_df.index
                raw_series = out_df.loc[idx, col]

                if abs(well_span) < 1e-12:
                    scale = 1.0
                    shift = p_low_ref - p_low_w
                    norm_vals = raw_series + shift
                elif method_lower in ("histogram", "cdf") and ref_cdf is not None:
                    scale = ref_span / well_span
                    shift = p_low_ref - p_low_w * scale
                    w_cdf = well_cdfs[well_name]
                    # Deduplicate knot points for monotonic piecewise linear interpolation
                    unique_w_cdf, unique_idx = np.unique(w_cdf, return_index=True)
                    unique_ref_cdf = ref_cdf[unique_idx]
                    raw_np = raw_series.to_numpy(dtype=float)
                    valid_mask = ~np.isnan(raw_np)
                    norm_np = np.full_like(raw_np, np.nan, dtype=float)
                    if len(unique_w_cdf) >= 2:
                        # Interpolate within empirical range and linearly extrapolate tails using (p_low, p_high) slope
                        interp_vals = np.interp(
                            raw_np[valid_mask], unique_w_cdf, unique_ref_cdf
                        )
                        low_tail = raw_np[valid_mask] < unique_w_cdf[0]
                        high_tail = raw_np[valid_mask] > unique_w_cdf[-1]
                        if np.any(low_tail):
                            interp_vals[low_tail] = (
                                unique_ref_cdf[0]
                                + (raw_np[valid_mask][low_tail] - unique_w_cdf[0])
                                * scale
                            )
                        if np.any(high_tail):
                            interp_vals[high_tail] = (
                                unique_ref_cdf[-1]
                                + (raw_np[valid_mask][high_tail] - unique_w_cdf[-1])
                                * scale
                            )
                        norm_np[valid_mask] = interp_vals
                    else:
                        norm_np[valid_mask] = (
                            p_low_ref + (raw_np[valid_mask] - p_low_w) * scale
                        )
                    norm_vals = pd.Series(norm_np, index=idx)
                else:
                    scale = ref_span / well_span
                    shift = p_low_ref - p_low_w * scale
                    norm_vals = p_low_ref + (raw_series - p_low_w) * scale

                out_df.loc[idx, target_col] = norm_vals
                if inplace and suffix:
                    out_df.loc[idx, f"{col}{suffix}"] = norm_vals

                report_rows.append(
                    {
                        "WELL_NAME": well_name,
                        "ZONE": zone_name,
                        "LOG": col,
                        "METHOD": method_lower,
                        "REFERENCE": ref_source,
                        "P_LOW_ORIG": p_low_w,
                        "P_HIGH_ORIG": p_high_w,
                        "P_LOW_REF": p_low_ref,
                        "P_HIGH_REF": p_high_ref,
                        "SCALE_FACTOR": float(scale),
                        "DRIFT_SHIFT": float(p_low_ref - p_low_w),
                        "SCALE": float(scale),
                        "SHIFT": float(p_low_ref - p_low_w),
                    }
                )

    if return_report:
        return out_df, pd.DataFrame(report_rows)
    return out_df


stratigraphic_normalization = normalize_by_zone


_NON_CONDUCTIVE_MUD_TOKENS = (
    "OBM",
    "SOBM",
    "SBM",
    "OIL",
    "SYNTHETIC",
    "INVERT",
    "AIR",
    "FOAM",
    "GAS",
    "MIST",
)


def is_conductive_mud(mud_type: str | None) -> bool:
    """Return True unless ``mud_type`` explicitly indicates a non-conductive mud (OBM/SBM/air)."""
    if mud_type is None:
        return True
    norm = str(mud_type).strip().upper()
    if not norm:
        return True
    if any(tok in norm for tok in ("WBM", "WATER", "BRINE", "FRESH", "KCL", "POLYMER")):
        return True
    return not any(tok in norm for tok in _NON_CONDUCTIVE_MUD_TOKENS)


def sp_baseline_shift(
    sp,
    depth=None,
    shale_mask=None,
    method: str = "linear",
    polarity: str = "normal",
    percentile: float = 90.0,
    window: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove shale-baseline drift from a Spontaneous Potential (SP) curve.

    Shifts the SP curve so the impermeable shale baseline sits at 0 mV, returning
    ``(sp_norm, sp_baseline)``. In standard water-based mud wells where mud filtrate
    is fresher than formation water (``polarity='normal'``), permeable sands deflect
    negatively relative to the shale baseline.

    Args:
        sp (array-like): Raw SP log in millivolts (mV).
        depth (array-like, optional): Depth array matching ``sp``. Uses sample index if omitted.
        shale_mask (array-like of bool, optional): Boolean mask marking shale intervals.
            When provided, the baseline is fitted directly to the shale samples (works
            for both normal and reversed SP polarity).
        method (str, optional): Baseline model: ``'linear'`` (default, removes linear depth
            drift), ``'constant'`` (single shale baseline shift), or ``'piecewise'``
            (rolling shale envelope to track run-to-run step shifts / nonlinear drift).
        polarity (str, optional): ``'normal'`` (Rmf > Rw, negative sand deflection; shale at
            upper envelope) or ``'reversed'`` (Rmf < Rw, positive sand deflection; shale at
            lower envelope). Ignored when ``shale_mask`` is supplied. Defaults to ``'normal'``.
        percentile (float, optional): Shale-envelope percentile in ``(50, 100]`` used when
            ``shale_mask`` is None. Defaults to 90.0.
        window (int, optional): Rolling window length (samples) for ``method='piecewise'``.
            Auto-selected from curve length when omitted.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(sp_norm, sp_baseline)`` arrays in mV.
    """
    sp_arr = np.asarray(sp, dtype=float).ravel()
    n = sp_arr.size
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    method_l = (method or "linear").strip().lower()
    if method_l not in ("constant", "linear", "piecewise"):
        raise ValueError(
            f"Unsupported method '{method}'. Choose from 'constant', 'linear', or 'piecewise'."
        )
    polarity_l = (polarity or "normal").strip().lower()
    if polarity_l not in ("normal", "reversed"):
        raise ValueError(
            f"Unsupported polarity '{polarity}'. Choose from 'normal' or 'reversed'."
        )
    if not (50.0 < float(percentile) <= 100.0):
        raise ValueError(f"percentile must be in (50, 100], got {percentile}.")

    if depth is None:
        z_arr = np.arange(n, dtype=float)
    else:
        z_arr = np.asarray(depth, dtype=float).ravel()
        if z_arr.size != n:
            raise ValueError("depth must have the same length as sp.")

    valid = np.isfinite(sp_arr) & np.isfinite(z_arr)
    if not np.any(valid):
        nan_arr = np.full(n, np.nan, dtype=float)
        return nan_arr.copy(), nan_arr

    q_pct = float(percentile) if polarity_l == "normal" else (100.0 - float(percentile))

    shale_valid = None
    if shale_mask is not None:
        sm = np.asarray(shale_mask, dtype=bool).ravel()
        if sm.size != n:
            raise ValueError("shale_mask must have the same length as sp.")
        shale_valid = valid & sm

    if method_l == "constant":
        if shale_valid is not None and np.any(shale_valid):
            base_val = float(np.nanmedian(sp_arr[shale_valid]))
        else:
            base_val = float(np.nanpercentile(sp_arr[valid], q_pct))
        sp_baseline = np.full(n, base_val, dtype=float)
    elif method_l == "linear":
        if shale_valid is not None and int(np.sum(shale_valid)) >= 2:
            z_fit = z_arr[shale_valid]
            y_fit = sp_arr[shale_valid]
            # Mild outlier rejection on shale points to ignore isolated spikes
            if y_fit.size >= 6:
                med = float(np.median(y_fit))
                mad = float(np.median(np.abs(y_fit - med)))
                if mad > 1e-6:
                    keep = np.abs(y_fit - med) <= 3.5 * 1.4826 * mad
                    if int(np.sum(keep)) >= 2:
                        z_fit = z_fit[keep]
                        y_fit = y_fit[keep]
        else:
            order = np.argsort(z_arr[valid])
            z_ord = z_arr[valid][order]
            y_ord = sp_arr[valid][order]
            n_valid = y_ord.size
            if n_valid < 4:
                z_fit = z_ord
                y_fit = y_ord
            else:
                n_bins = min(max(n_valid // 25, 4), 20)
                n_bins = min(n_bins, max(n_valid // 2, 2))
                splits = np.array_split(np.arange(n_valid), n_bins)
                z_anchors = []
                y_anchors = []
                for idx in splits:
                    if idx.size == 0:
                        continue
                    z_anchors.append(float(np.median(z_ord[idx])))
                    y_anchors.append(float(np.percentile(y_ord[idx], q_pct)))
                z_fit = np.asarray(z_anchors, dtype=float)
                y_fit = np.asarray(y_anchors, dtype=float)

        if z_fit.size >= 2 and (np.max(z_fit) - np.min(z_fit)) > 1e-9:
            slope, intercept = np.polyfit(z_fit, y_fit, 1)
            # When shale_mask was not provided, reject pure-sand bins that sit far
            # inside the sand deflection side of the shale envelope and refit.
            if shale_valid is None and z_fit.size >= 4:
                for _ in range(3):
                    resid = y_fit - (slope * z_fit + intercept)
                    scale = float(np.median(np.abs(resid))) * 1.4826
                    thresh = max(5.0, 2.5 * scale)
                    if polarity_l == "normal":
                        keep = resid >= -thresh
                    else:
                        keep = resid <= thresh
                    if int(np.sum(keep)) >= 2 and int(np.sum(keep)) < z_fit.size:
                        z_fit = z_fit[keep]
                        y_fit = y_fit[keep]
                        if (np.max(z_fit) - np.min(z_fit)) > 1e-9:
                            slope, intercept = np.polyfit(z_fit, y_fit, 1)
                    else:
                        break
            sp_baseline = slope * z_arr + intercept
        else:
            base_val = float(np.nanmedian(y_fit)) if y_fit.size else 0.0
            sp_baseline = np.full(n, base_val, dtype=float)
    else:
        # method_l == "piecewise": rolling shale envelope tracks nonlinear / step drift
        win = int(window) if window is not None else max(21, min(201, (n // 5) | 1))
        win = max(3, min(win, n))
        if shale_valid is not None and int(np.sum(shale_valid)) >= 2:
            shale_s = pd.Series(np.where(shale_valid, sp_arr, np.nan))
            roll = shale_s.rolling(win, center=True, min_periods=1).median()
            sp_baseline = roll.interpolate(limit_direction="both").to_numpy(dtype=float)
        else:
            sp_s = pd.Series(sp_arr)
            roll = sp_s.rolling(win, center=True, min_periods=1).quantile(q_pct / 100.0)
            sp_baseline = roll.interpolate(limit_direction="both").to_numpy(dtype=float)

    sp_norm = np.where(np.isfinite(sp_arr), sp_arr - sp_baseline, np.nan)
    return sp_norm, sp_baseline


def assess_sp_qc(
    sp,
    depth=None,
    mud_type: str | None = None,
    rmf: float | None = None,
    shale_mask=None,
    polarity: str = "normal",
    min_deflection_mv: float = 10.0,
    spike_tol_mv: float = 35.0,
    flatline_window: int = 15,
) -> dict:
    """Assess Spontaneous Potential (SP) curve quality and applicability for Rw / Vsh.

    Flags the primary SP limitations:
    - Non-conductive mud systems (OBM / SOBM / SBM / air-drilled holes)
    - Weak salinity contrast (``Rmf ≈ Rw``, flat SP deflection < ``min_deflection_mv``)
    - Flatlines / dead electrode and electrical spikes (e.g., rig welding / stray currents)
    - Missing mud filtrate resistivity (``rmf``) required for quantitative Rw estimation

    Args:
        sp (array-like): SP log in millivolts (mV).
        depth (array-like, optional): Depth array matching ``sp``.
        mud_type (str, optional): Drilling mud type (e.g., ``'WBM'``, ``'OBM'``, ``'SBM'``).
        rmf (float, optional): Mud filtrate resistivity in ohm.m (checked for Rw usability).
        shale_mask (array-like of bool, optional): Optional shale mask for baseline detrending.
        polarity (str, optional): ``'normal'`` or ``'reversed'``. Defaults to ``'normal'``.
        min_deflection_mv (float, optional): Minimum |SSP| deflection in mV to confirm
            usable salinity contrast. Defaults to 10.0.
        spike_tol_mv (float, optional): Absolute deviation tolerance (mV) for spike detection.
            Defaults to 35.0.
        flatline_window (int, optional): Minimum constant-sample run for flatline detection.
            Defaults to 15.

    Returns:
        dict: Diagnostic summary with ``usable``, ``usable_for_vsh``, ``usable_for_rw``,
        ``mud_compatible``, ``has_rmf``, ``valid_fraction``, ``flatline_fraction``,
        ``spike_count``, ``estimated_ssp_mv``, ``sp_span_mv``, ``weak_salinity_contrast``,
        and ``warnings``.
    """
    sp_arr = np.asarray(sp, dtype=float).ravel()
    n = sp_arr.size
    warnings_list: list[str] = []

    mud_ok = is_conductive_mud(mud_type)
    if not mud_ok:
        warnings_list.append(
            f"Non-conductive mud type ('{mud_type}'): SP requires conductive water-based mud."
        )

    has_rmf = rmf is not None and np.isfinite(rmf) and float(rmf) > 0.0
    if not has_rmf:
        warnings_list.append(
            "Valid RMF not provided: SP can still be used for qualitative/Vsh checks, but Rw estimation requires RMF."
        )

    if n == 0:
        warnings_list.append("SP curve is empty.")
        return {
            "usable": False,
            "usable_for_vsh": False,
            "usable_for_rw": False,
            "mud_compatible": mud_ok,
            "has_rmf": has_rmf,
            "valid_fraction": 0.0,
            "flatline_fraction": 0.0,
            "spike_count": 0,
            "estimated_ssp_mv": None,
            "sp_span_mv": 0.0,
            "weak_salinity_contrast": True,
            "warnings": warnings_list,
        }

    valid = np.isfinite(sp_arr)
    valid_fraction = float(np.mean(valid))
    if valid_fraction < 0.1:
        warnings_list.append(
            f"SP curve has insufficient valid coverage ({valid_fraction * 100:.1f}%)."
        )

    flat_mask = detect_flatline(sp_arr, window=max(2, int(flatline_window)))
    spike_mask = detect_spikes(sp_arr, tol=float(spike_tol_mv))
    flatline_fraction = float(np.mean(flat_mask)) if n > 0 else 0.0
    spike_count = int(np.sum(spike_mask))

    if spike_count > 0:
        warnings_list.append(
            f"Detected {spike_count} erratic SP spike(s) (possible rig electrical interference or magnetized tool)."
        )

    estimated_ssp_mv: float | None = None
    sp_span_mv = 0.0
    weak_contrast = True

    if np.any(valid):
        sp_norm, _ = sp_baseline_shift(
            sp_arr,
            depth=depth,
            shale_mask=shale_mask,
            method="linear",
            polarity=polarity,
        )
        norm_valid = sp_norm[np.isfinite(sp_norm)]
        if norm_valid.size > 0:
            p05 = float(np.percentile(norm_valid, 5))
            p95 = float(np.percentile(norm_valid, 95))
            sp_span_mv = float(max(0.0, p95 - p05))
            polarity_l = (polarity or "normal").strip().lower()
            estimated_ssp_mv = p05 if polarity_l == "normal" else p95
            weak_contrast = abs(estimated_ssp_mv) < float(
                min_deflection_mv
            ) and sp_span_mv < float(min_deflection_mv)
            if weak_contrast:
                warnings_list.append(
                    f"Weak SP deflection ({estimated_ssp_mv:.1f} mV, span {sp_span_mv:.1f} mV < {min_deflection_mv:.1f} mV): "
                    "salinity contrast between Rmf and Rw may be too small (Rmf ≈ Rw)."
                )
            elif (
                polarity_l == "normal"
                and abs(p95) > 2.0 * max(abs(p05), 1.0)
                and p95 > float(min_deflection_mv)
            ):
                warnings_list.append(
                    f"Dominant positive SP deflection (+{p95:.1f} mV) detected under normal polarity: "
                    "check for reversed SP (salt-saturated mud, Rmf < Rw)."
                )

    is_dead_flatline = bool(
        flatline_fraction >= 0.8 and (weak_contrast or sp_span_mv < 1e-6)
    )
    if is_dead_flatline:
        warnings_list.append(
            f"SP curve is flatlined across {flatline_fraction * 100:.1f}% of samples (possible dead electrode or OBM)."
        )

    usable = bool(
        mud_ok and valid_fraction >= 0.1 and not is_dead_flatline and not weak_contrast
    )
    return {
        "usable": usable,
        "usable_for_vsh": usable,
        "usable_for_rw": bool(usable and has_rmf),
        "mud_compatible": mud_ok,
        "has_rmf": has_rmf,
        "valid_fraction": round(valid_fraction, 4),
        "flatline_fraction": round(flatline_fraction, 4),
        "spike_count": spike_count,
        "estimated_ssp_mv": round(estimated_ssp_mv, 2)
        if estimated_ssp_mv is not None
        else None,
        "sp_span_mv": round(sp_span_mv, 2),
        "weak_salinity_contrast": weak_contrast,
        "warnings": warnings_list,
    }


# Environmental / borehole corrections live in ``quick_pp.borehole_corrections``;
# re-exported here for backward compatibility.
from quick_pp.borehole_corrections import (  # noqa: E402, F401
    ENV_QC_REASON_BITS,
    ENV_QC_STATUS,
    K_FRACTION_IN_KCL,
    TOOL_PROFILES,
    VENDOR_CORRECTED_MNEMONICS,
    ToolProfile,
    apply_environmental_corrections,
    classify_invasion_profile,
    confidence_weighted_curve,
    density_mudcake_correction,
    detect_flatline,
    detect_sonic_cycle_skip,
    detect_spikes,
    detect_vendor_corrected_curves,
    get_tool_profile,
    gr_borehole_correction,
    invert_invasion_profile,
    nphi_environmental_correction,
    nphi_matrix_conversion,
    resistivity_borehole_correction,
    resistivity_invasion_correction,
)
from quick_pp.depth_alignment import (  # noqa: E402, F401
    apply_depth_alignment,
    evaluate_depth_alignment,
)
from quick_pp.imputation import (  # noqa: E402, F401
    ALL_ELIGIBLE_IMPUTATION_TARGETS,
    CONDITIONAL_IMPUTATION_TARGETS,
    CORE_IMPUTATION_TARGETS,
    IMPUTATION_EDGE_THRESHOLDS,
    IMPUTATION_PHYSICAL_BOUNDS,
    IMPUTATION_PREDICTOR_POOL,
    classify_curve_gaps,
    get_physical_bounds,
    grade_edge_step,
    run_petrophysical_imputation,
)
