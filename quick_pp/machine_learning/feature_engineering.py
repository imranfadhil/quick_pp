from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import seaborn as sns
except ImportError:
    sns = None  # type: ignore[assignment]

try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    SMOTE = None  # type: ignore[assignment,misc]

from quick_pp.constants import (
    KFELD_MATRIX_DTC_US_FT,
    KFELD_MATRIX_RHOB_GCC,
    QUARTZ_MATRIX_DTC_US_FT,
    QUARTZ_MATRIX_RHOB_GCC,
    TIGHT_CEMENT_DTC_US_FT,
)
from quick_pp.rock_type import estimate_vsh_gr, find_cutoffs, rock_typing


def rhob_integral(rhob, step=15):
    """Calculate a pseudo-integral of the bulk density log.

    Args:
        rhob (pd.Series): Bulk density log [g/cm³].
        step (int, optional): The step for calculating the difference before integration. Defaults to 15.

    Returns:
        np.ndarray: An array representing the cumulative sum of the stepped difference of RHOB.
    """
    return np.cumsum(rhob.clip(2, 3).diff(int(step)).fillna(0.0).cumsum())


def density_porosity(rhob):
    """Calculate the density porosity from the bulk density log.

    Args:
        rhob (pd.Series): Bulk density log [g/cm³].

    Returns:
        pd.Series: Density porosity, scaled to a typical neutron porosity range.
    """
    rhob_min, rhob_max = 1.95, 2.95
    nphi_min_scale, nphi_max_scale = 0.45, -0.15
    return nphi_min_scale + (rhob - rhob_min) * (nphi_max_scale - nphi_min_scale) / (
        rhob_max - rhob_min
    )


def gas_xover(rhob, nphi):
    """Calculate the gas crossover from the bulk density and neutron porosity logs.

    Args:
        rhob (pd.Series): Bulk density log [g/cm³].
        nphi (pd.Series): Neutron porosity log [v/v].

    Returns:
        pd.Series: A float series (0.0 or 1.0) indicating gas crossover.
    """
    return (nphi < density_porosity(rhob)).astype(float)


def log_perm(perm):
    """Calculate the log permeability from the permeability.

    Args:
        perm (pd.Series): Permeability [mD].

    Returns:
        pd.Series: Log10 of permeability, clipped at a minimum of 1e-3 mD.
    """
    return np.log10(perm.clip(lower=1e-3))


def rock_flag_gr(gr, no_of_rocks=5):
    """Generate rock type flags based on the gamma-ray log.

    This function estimates shale volume from GR, finds optimal cutoffs using
    KMeans clustering, and then assigns rock type flags.

    Args:
        gr (pd.Series): Gamma-ray log [API].
        no_of_rocks (int, optional): The number of rock types to identify. Defaults to 5.

    Returns:
        np.ndarray: An array of integer rock type flags.
    """
    vsh_gr = estimate_vsh_gr(gr)
    cutoffs = find_cutoffs(vsh_gr, no_of_rocks)
    return rock_typing(vsh_gr, cut_offs=cutoffs, higher_is_better=False)


def refine_coal_mask(
    base_mask: np.ndarray,
    rhob: Optional[np.ndarray] = None,
    nphi: Optional[np.ndarray] = None,
    buffer_pts: int = 1,
    bridge_gap: int = 2,
    adaptive_shoulder: bool = True,
    max_adaptive_pts: int = 2,
    rhob_shoulder_max: float = 2.35,
    reject_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Refine a boolean coal mask by bridging thin non-coal gaps, applying top/bottom buffers,
    and adaptively recovering shoulder bed transition samples.

    When ``reject_mask`` is provided (e.g. caliper/DRHO washouts, high-GR shales, or
    low-RT non-coal zones), gap bridging, boundary buffering, and adaptive shoulder
    tracing will never expand into rejected samples.

    Args:
        base_mask (np.ndarray): 1D boolean array indicating initially flagged coal intervals.
        rhob (np.ndarray, optional): Bulk density array [g/cm³].
        nphi (np.ndarray, optional): Neutron porosity array [v/v].
        buffer_pts (int, optional): Symmetric boundary buffer samples to expand top and bottom. Defaults to 1.
        bridge_gap (int, optional): Maximum sample gap between adjacent coal seams to bridge. Defaults to 2.
        adaptive_shoulder (bool, optional): Whether to dynamically extend boundaries into continuous density recovery ramps. Defaults to True.
        max_adaptive_pts (int, optional): Maximum additional samples to trace into the shoulder ramp. Defaults to 2.
        rhob_shoulder_max (float, optional): Maximum bulk density considered part of the coal shoulder transition. Defaults to 2.35.
        reject_mask (np.ndarray, optional): 1D boolean mask of samples forbidden from coal expansion.

    Returns:
        np.ndarray: 1D boolean array of refined coal/shoulder flags.
    """
    mask = np.asarray(base_mask, dtype=bool).copy()
    n = len(mask)
    if n == 0 or not mask.any():
        return mask

    rhob_arr = np.asarray(rhob, dtype=float) if rhob is not None else None
    nphi_arr = np.asarray(nphi, dtype=float) if nphi is not None else None
    if reject_mask is not None:
        rej = np.asarray(reject_mask, dtype=bool).ravel()
        if rej.size != n:
            rej = np.broadcast_to(rej, (n,)).astype(bool)
        rej = rej & (~mask)
    else:
        rej = np.zeros(n, dtype=bool)

    def _is_gas_or_clean_sand(idx: int) -> bool:
        if rhob_arr is None or nphi_arr is None:
            return False
        r_v = rhob_arr[idx]
        n_v = nphi_arr[idx]
        return bool(np.isfinite(r_v) and np.isfinite(n_v) and n_v < 0.12 and r_v > 2.10)

    # 1. Morphological Gap Bridging: close narrow non-coal gaps between coal seams
    if bridge_gap > 0:
        true_indices = np.where(mask)[0]
        if len(true_indices) > 1:
            diffs = np.diff(true_indices)
            for k in range(len(diffs)):
                gap_len = diffs[k] - 1
                if 0 < gap_len <= bridge_gap:
                    lo = int(true_indices[k]) + 1
                    hi = int(true_indices[k + 1])
                    if not rej[lo:hi].any() and not any(
                        _is_gas_or_clean_sand(j) for j in range(lo, hi)
                    ):
                        mask[lo:hi] = True

    # 2. Boundary Buffer: outward dilation at top and bottom edges, respecting reject_mask & gas sand
    if buffer_pts > 0 and mask.any():
        padded = np.pad(mask, (1, 1), mode="constant", constant_values=False)
        diffs_b = np.diff(padded.astype(np.int8))
        b_starts = np.where(diffs_b == 1)[0]
        b_ends = np.where(diffs_b == -1)[0]
        dilated = mask.copy()
        for start, end in zip(b_starts, b_ends, strict=False):
            for step in range(1, buffer_pts + 1):
                idx = int(start) - step
                if idx < 0 or rej[idx] or _is_gas_or_clean_sand(idx):
                    break
                dilated[idx] = True
            for step in range(buffer_pts):
                idx = int(end) + step
                if idx >= n or rej[idx] or _is_gas_or_clean_sand(idx):
                    break
                dilated[idx] = True
        mask = dilated

    # 3. Adaptive Shoulder Recovery: trace upward and downward through the density transition ramp
    if (
        adaptive_shoulder
        and rhob_arr is not None
        and mask.any()
        and max_adaptive_pts > 0
    ):
        padded = np.pad(mask, (1, 1), mode="constant", constant_values=False)
        diffs = np.diff(padded.astype(np.int8))
        run_starts = np.where(diffs == 1)[0]
        run_ends = np.where(diffs == -1)[0]  # exclusive end indices

        for start, end in zip(run_starts, run_ends, strict=False):
            # Trace upward (towards shallower depth, decreasing index)
            cur_idx = start - 1
            steps = 0
            prev_rhob = rhob_arr[start] if np.isfinite(rhob_arr[start]) else 2.0
            while cur_idx >= 0 and steps < max_adaptive_pts:
                if rej[cur_idx] or _is_gas_or_clean_sand(cur_idx):
                    break
                r_val = rhob_arr[cur_idx]
                if not np.isfinite(r_val) or r_val > rhob_shoulder_max:
                    break
                # Must be transitioning away from coal (density increasing away from bed)
                # with small allowance for noise (0.05 g/cc)
                if r_val < prev_rhob - 0.05:
                    break
                mask[cur_idx] = True
                prev_rhob = r_val
                cur_idx -= 1
                steps += 1

            # Trace downward (towards deeper depth, increasing index)
            cur_idx = end
            steps = 0
            prev_rhob = rhob_arr[end - 1] if np.isfinite(rhob_arr[end - 1]) else 2.0
            while cur_idx < n and steps < max_adaptive_pts:
                if rej[cur_idx] or _is_gas_or_clean_sand(cur_idx):
                    break
                r_val = rhob_arr[cur_idx]
                if not np.isfinite(r_val) or r_val > rhob_shoulder_max:
                    break
                if r_val < prev_rhob - 0.05:
                    break
                mask[cur_idx] = True
                prev_rhob = r_val
                cur_idx += 1
                steps += 1

    return mask


def _to_1d_float(values, n: int) -> Optional[np.ndarray]:
    """Convert an optional array-like curve to a 1D float numpy array of length ``n``."""
    if values is None:
        return None
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    if arr.size != n:
        return None
    return arr


def evaluate_coal_flagging(
    nphi,
    rhob,
    rhob_threshold: float = 2.0,
    nphi_threshold: float = 0.30,
    window_size: int = 21,
    trend_factor: float = 0.1,
    include_extreme: bool = True,
    gr=None,
    gr_max: Optional[float] = 85.0,
    rt=None,
    rt_min: Optional[float] = 5.0,
    rt_contrast_min: float = 1.5,
    dtc=None,
    dtc_min: Optional[float] = 105.0,
    pef=None,
    pef_max: Optional[float] = 2.0,
    dcali=None,
    washout_dcali: float = 1.5,
    drho=None,
    drho_max: Optional[float] = 0.15,
    exclude_washout: bool = True,
    buffer_pts: int = 0,
    bridge_gap: int = 0,
    adaptive_shoulder: bool = False,
    max_adaptive_pts: int = 2,
    rhob_shoulder_max: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Multi-log borehole-aware coal detection returning ``(mask, diagnostics)``.

    Primary screening uses bulk density (low ``RHOB``) and neutron porosity (high ``NPHI``)
    with a rolling-median local trend check plus thick-seam extreme fallback. Supporting
    logs (``GR``/``CGR``, ``RT``, ``DTC``, ``PEF``, ``DCALI``, ``DRHO``) are used when
    provided to distinguish genuine coal seams from washed-out shales and washed-out sands:

    - **Washed-out / pad-standoff intervals** (``DCALI >= washout_dcali`` or
      ``|DRHO| >= drho_max``): rejected as badhole unless confirmed by independent deep /
      non-pad coal physics (ultra-low ``RHOB < 1.65`` + low ``GR`` + high ``RT`` + slow
      coal ``DTC >= dtc_min``).
    - **In-gauge intervals**: high-GR shales and low-RT non-coal zones are rejected, while
      preserving thin coals (via local ``RT / median(RT)`` contrast) and uranium-enriched
      ultra-low-density coals (``RHOB < 1.65`` with strong ``RT`` or low ``PEF``, or when
      ``RT`` is absent).
    """
    rhob_s = pd.to_numeric(pd.Series(rhob), errors="coerce").reset_index(drop=True)
    nphi_s = pd.to_numeric(pd.Series(nphi), errors="coerce").reset_index(drop=True)
    n = len(rhob_s)
    empty_diag: Dict[str, Any] = {
        "candidates": 0,
        "rejected_washout": 0,
        "rejected_gr": 0,
        "rejected_rt": 0,
        "rescued_washout_coal": 0,
        "base_count": 0,
        "final_count": 0,
        "guards_active": {
            "washout": False,
            "gr": False,
            "rt": False,
            "dtc": False,
            "pef": False,
        },
    }
    if n == 0 or len(nphi_s) != n:
        return np.zeros(n, dtype=bool), empty_diag

    rhob_arr = rhob_s.to_numpy(dtype=float)
    nphi_arr = nphi_s.to_numpy(dtype=float)
    valid = np.isfinite(rhob_arr) & np.isfinite(nphi_arr)
    if not valid.any():
        return np.zeros(n, dtype=bool), empty_diag

    win = max(int(window_size), 3)
    tf = max(float(trend_factor), 0.0)
    rhob_th = float(rhob_threshold)
    nphi_th = float(nphi_threshold)

    threshold_cond = valid & (rhob_arr < rhob_th) & (nphi_arr > nphi_th)
    if tf > 1e-6:
        # Rolling median prevents thick coal seams from pulling down their own baseline
        rhob_trend = (
            rhob_s.rolling(window=win, center=True, min_periods=1)
            .median()
            .to_numpy(dtype=float)
        )
        nphi_trend = (
            nphi_s.rolling(window=win, center=True, min_periods=1)
            .median()
            .to_numpy(dtype=float)
        )
        trend_cond = (
            np.isfinite(rhob_trend)
            & np.isfinite(nphi_trend)
            & (rhob_arr < rhob_trend * (1.0 - tf))
            & (nphi_arr > nphi_trend * (1.0 + tf))
        )
        cand = threshold_cond & trend_cond
        if include_extreme:
            extreme_cond = (
                valid
                & (rhob_arr < min(rhob_th - 0.12, 1.85))
                & (nphi_arr > max(nphi_th + 0.05, 0.38))
            )
            cand = cand | extreme_cond
    else:
        cand = threshold_cond

    # Supporting curve preparation
    gr_arr = _to_1d_float(gr, n)
    rt_arr = _to_1d_float(rt, n)
    dtc_arr = _to_1d_float(dtc, n)
    pef_arr = _to_1d_float(pef, n)
    dcali_arr = _to_1d_float(dcali, n)
    drho_arr = _to_1d_float(drho, n)

    # Borehole quality (washout / density pad standoff)
    is_dcali_bad = np.zeros(n, dtype=bool)
    if dcali_arr is not None and float(washout_dcali) > 0:
        is_dcali_bad = np.isfinite(dcali_arr) & (dcali_arr >= float(washout_dcali))

    is_drho_bad = np.zeros(n, dtype=bool)
    if drho_arr is not None and drho_max is not None and float(drho_max) > 0:
        is_drho_bad = np.isfinite(drho_arr) & (np.abs(drho_arr) >= float(drho_max))

    washout_active = bool(exclude_washout) and (
        (dcali_arr is not None and np.isfinite(dcali_arr).any())
        or (
            drho_arr is not None
            and drho_max is not None
            and float(drho_max) > 0
            and np.isfinite(drho_arr).any()
        )
    )
    is_washout = (
        (is_dcali_bad | is_drho_bad) if washout_active else np.zeros(n, dtype=bool)
    )

    # Gamma Ray guard
    gr_active = gr_arr is not None and gr_max is not None and np.isfinite(gr_arr).any()
    has_gr = np.isfinite(gr_arr) if gr_active else np.zeros(n, dtype=bool)
    gr_fail = (
        (has_gr & (gr_arr > float(gr_max))) if gr_active else np.zeros(n, dtype=bool)
    )

    # Deep Resistivity guard (absolute floor OR thin-bed local contrast ratio)
    rt_active = (
        rt_arr is not None
        and rt_min is not None
        and float(rt_min) > 0
        and np.isfinite(rt_arr).any()
    )
    has_rt = (
        (np.isfinite(rt_arr) & (rt_arr > 0.0)) if rt_active else np.zeros(n, dtype=bool)
    )
    rt_pass = np.zeros(n, dtype=bool)
    rt_strong = np.zeros(n, dtype=bool)
    if rt_active and has_rt.any():
        rt_min_val = float(rt_min)
        rt_abs_pass = has_rt & (rt_arr >= rt_min_val)
        rt_contrast_pass = np.zeros(n, dtype=bool)
        if float(rt_contrast_min) > 0:
            rt_pos_s = pd.Series(np.where(has_rt, rt_arr, np.nan))
            rt_base = (
                rt_pos_s.rolling(window=max(win, 21), center=True, min_periods=1)
                .median()
                .to_numpy(dtype=float)
            )
            rt_floor = max(0.5 * rt_min_val, 2.0)
            rt_contrast_pass = (
                has_rt
                & np.isfinite(rt_base)
                & (rt_base > 0.0)
                & (rt_arr >= rt_base * float(rt_contrast_min))
                & (rt_arr >= rt_floor)
            )
        rt_pass = rt_abs_pass | rt_contrast_pass
        rt_strong = has_rt & (rt_arr >= max(rt_min_val * 2.5, 15.0))
    rt_fail = has_rt & (~rt_pass)

    # Optional positive sonic confirmation (coal slowness > ~105 us/ft)
    dtc_active = (
        dtc_arr is not None
        and dtc_min is not None
        and float(dtc_min) > 0
        and np.isfinite(dtc_arr).any()
    )
    dtc_confirm = (
        (np.isfinite(dtc_arr) & (dtc_arr >= float(dtc_min)))
        if dtc_active
        else np.zeros(n, dtype=bool)
    )

    # Optional positive PEF confirmation (auto-disabled in barite-weighted mud)
    barite_mud = False
    if pef_arr is not None and np.isfinite(pef_arr).any():
        barite_mud = bool(float(np.nanmedian(pef_arr)) > 4.5)
    pef_active = (
        pef_arr is not None
        and pef_max is not None
        and float(pef_max) > 0
        and not barite_mud
        and np.isfinite(pef_arr).any()
    )
    pef_confirm = (
        (np.isfinite(pef_arr) & (pef_arr > 0.0) & (pef_arr <= float(pef_max)))
        if pef_active
        else np.zeros(n, dtype=bool)
    )

    # Ultra-low unmistakable coal density in-gauge
    ultra_coal = valid & (rhob_arr < 1.65) & (nphi_arr > max(nphi_th + 0.08, 0.40))

    # Regime 1: Washed-out / pad-standoff candidates
    # Reject by default; rescue ONLY when deep non-pad logs jointly prove washed-out coal
    # (low GR + high RT + coal-slow DTC + ultra-low RHOB -> cannot be washed-out shale or sand).
    rescued = (
        cand
        & is_washout
        & ultra_coal
        & has_gr
        & (~gr_fail)
        & has_rt
        & rt_pass
        & dtc_confirm
    )
    washout_rejected = cand & is_washout & (~rescued)

    # Regime 2: In-gauge candidates
    in_gauge_cand = cand & (~is_washout)

    # High-GR rejection: rejects shaly mudstones while allowing uranium-bearing ultra-low-RHOB
    # coal if strongly confirmed by RT/PEF (or if RT is unavailable).
    uranium_coal_ok = ultra_coal & (rt_strong | pef_confirm | (~has_rt))
    gr_rejected = in_gauge_cand & gr_fail & (~uranium_coal_ok)

    # Low-RT rejection: rejects conductive shales/wet sands lacking RT floor & local contrast,
    # unless confirmed by slow coal sonic (+ low GR), ultra-low density + low PEF (+ low GR),
    # or unmistakable in-gauge clean coal (RHOB < 1.65, NPHI > 0.40, low GR, RT >= 2 ohm-m,
    # e.g. wet cleated/lignite/thin shoulder-suppressed coal).
    rt_not_brine = (
        has_rt & (rt_arr >= 2.0) if rt_arr is not None else np.zeros(n, dtype=bool)
    )
    low_rt_coal_ok = (~gr_fail) & (
        dtc_confirm | (ultra_coal & (pef_confirm | rt_not_brine))
    )
    rt_rejected = in_gauge_cand & (~gr_rejected) & rt_fail & (~low_rt_coal_ok)

    base_mask = cand & (~washout_rejected) & (~gr_rejected) & (~rt_rejected)

    # Samples that shoulder/buffer/bridge refinement must never bleed into
    reject_for_refine = (
        is_washout | (has_gr & gr_fail) | (has_rt & rt_fail & (~dtc_confirm))
    ) & (~base_mask)

    if (buffer_pts > 0 or bridge_gap > 0 or adaptive_shoulder) and base_mask.any():
        sh_max = (
            float(rhob_shoulder_max)
            if rhob_shoulder_max is not None
            else min(rhob_th + 0.35, 2.40)
        )
        final_mask = refine_coal_mask(
            base_mask,
            rhob=rhob_arr,
            nphi=nphi_arr,
            buffer_pts=max(int(buffer_pts), 0),
            bridge_gap=max(int(bridge_gap), 0),
            adaptive_shoulder=bool(adaptive_shoulder),
            max_adaptive_pts=max(int(max_adaptive_pts), 0),
            rhob_shoulder_max=sh_max,
            reject_mask=reject_for_refine,
        )
    else:
        final_mask = base_mask

    diagnostics: Dict[str, Any] = {
        "candidates": int(cand.sum()),
        "rejected_washout": int(washout_rejected.sum()),
        "rejected_gr": int(gr_rejected.sum()),
        "rejected_rt": int(rt_rejected.sum()),
        "rescued_washout_coal": int(rescued.sum()),
        "base_count": int(base_mask.sum()),
        "final_count": int(final_mask.sum()),
        "guards_active": {
            "washout": bool(washout_active),
            "gr": bool(gr_active),
            "rt": bool(rt_active),
            "dtc": bool(dtc_active),
            "pef": bool(pef_active),
        },
    }
    return final_mask, diagnostics


def coal_flagging(
    nphi,
    rhob,
    rhob_threshold=2.0,
    nphi_threshold=0.3,
    window_size=21,
    trend_factor=0.1,
    buffer_pts=0,
    bridge_gap=0,
    adaptive_shoulder=False,
    max_adaptive_pts=2,
    *,
    include_extreme=True,
    gr=None,
    gr_max: Optional[float] = 85.0,
    rt=None,
    rt_min: Optional[float] = 5.0,
    rt_contrast_min: float = 1.5,
    dtc=None,
    dtc_min: Optional[float] = 105.0,
    pef=None,
    pef_max: Optional[float] = 2.0,
    dcali=None,
    washout_dcali: float = 1.5,
    drho=None,
    drho_max: Optional[float] = 0.15,
    exclude_washout: bool = True,
    rhob_shoulder_max: Optional[float] = None,
):
    """Flag coal intervals using multi-log density-neutron, GR, RT, and borehole-quality guards.

    Backward-compatible with two-argument ``coal_flagging(nphi, rhob)`` calls; when optional
    ``gr``, ``rt``, ``dtc``, ``pef``, ``dcali``, or ``drho`` curves are provided, washed-out
    shales and low-resistivity non-coal zones are rejected automatically.

    Returns:
        pd.Series: A series of floats (0.0 or 1.0), where 1.0 indicates coal.
    """
    mask, _ = evaluate_coal_flagging(
        nphi=nphi,
        rhob=rhob,
        rhob_threshold=rhob_threshold,
        nphi_threshold=nphi_threshold,
        window_size=window_size,
        trend_factor=trend_factor,
        include_extreme=include_extreme,
        gr=gr,
        gr_max=gr_max,
        rt=rt,
        rt_min=rt_min,
        rt_contrast_min=rt_contrast_min,
        dtc=dtc,
        dtc_min=dtc_min,
        pef=pef,
        pef_max=pef_max,
        dcali=dcali,
        washout_dcali=washout_dcali,
        drho=drho,
        drho_max=drho_max,
        exclude_washout=exclude_washout,
        buffer_pts=buffer_pts,
        bridge_gap=bridge_gap,
        adaptive_shoulder=adaptive_shoulder,
        max_adaptive_pts=max_adaptive_pts,
        rhob_shoulder_max=rhob_shoulder_max,
    )
    return pd.Series(
        mask.astype(float),
        index=rhob.index if hasattr(rhob, "index") else None,
    )


def _pick_first_numeric_col(
    df: pd.DataFrame, candidates: Tuple[str, ...]
) -> Optional[pd.Series]:
    for col in candidates:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().any():
                return s
    return None


def coal_flagging_from_df(
    df: pd.DataFrame,
    rhob_threshold: float = 2.0,
    nphi_threshold: float = 0.30,
    window_size: int = 41,
    trend_factor: float = 0.05,
    include_extreme: bool = True,
    gr_max: Optional[float] = 85.0,
    rt_min: Optional[float] = 5.0,
    rt_contrast_min: float = 1.5,
    dtc_min: Optional[float] = 105.0,
    pef_max: Optional[float] = 2.0,
    washout_dcali: float = 1.5,
    drho_max: Optional[float] = 0.15,
    exclude_washout: bool = True,
    buffer_pts: int = 1,
    bridge_gap: int = 2,
    adaptive_shoulder: bool = True,
    max_adaptive_pts: int = 2,
    rhob_shoulder_max: Optional[float] = None,
    prefer_cgr: bool = True,
    nphi_col: Optional[str] = None,
    rhob_col: Optional[str] = None,
    gr_col: Optional[str] = None,
    rt_col: Optional[str] = None,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """Canonical DataFrame wrapper around :func:`evaluate_coal_flagging`.

    Resolves standard petrophysical curve aliases (preferring uranium-free ``CGR`` over
    ``GR`` when ``prefer_cgr=True``) and normalizes metric ``CALI``/``BS`` (mm -> inches)
    when computing ``DCALI``.
    """
    nphi_s = (
        pd.to_numeric(df[nphi_col], errors="coerce")
        if nphi_col and nphi_col in df.columns
        else _pick_first_numeric_col(df, ("NPHI", "NEU", "TNPH", "NPHI_CORR"))
    )
    rhob_s = (
        pd.to_numeric(df[rhob_col], errors="coerce")
        if rhob_col and rhob_col in df.columns
        else _pick_first_numeric_col(df, ("RHOB", "DEN", "RHOZ", "RHOB_CORR"))
    )
    if nphi_s is None or rhob_s is None:
        return pd.Series(False, index=df.index, dtype=bool), {
            "candidates": 0,
            "rejected_washout": 0,
            "rejected_gr": 0,
            "rejected_rt": 0,
            "rescued_washout_coal": 0,
            "base_count": 0,
            "final_count": 0,
            "guards_active": {
                "washout": False,
                "gr": False,
                "rt": False,
                "dtc": False,
                "pef": False,
            },
        }

    gr_candidates = (
        ("CGR", "GR", "SGR", "GR_EDTC", "GAMMA")
        if prefer_cgr
        else ("GR", "CGR", "SGR", "GR_EDTC", "GAMMA")
    )
    gr_s = (
        pd.to_numeric(df[gr_col], errors="coerce")
        if gr_col and gr_col in df.columns
        else _pick_first_numeric_col(df, gr_candidates)
    )
    rt_s = (
        pd.to_numeric(df[rt_col], errors="coerce")
        if rt_col and rt_col in df.columns
        else _pick_first_numeric_col(
            df, ("RT", "ILD", "LLD", "RESD", "RDEP", "AT90", "RD", "RES_DEEP")
        )
    )
    dtc_s = _pick_first_numeric_col(df, ("DTC", "DT", "DTCO", "DT4P"))
    pef_s = _pick_first_numeric_col(df, ("PEF", "PE", "PEFZ"))
    drho_s = _pick_first_numeric_col(df, ("DRHO", "HDRA", "DCOR"))

    dcali_s = _pick_first_numeric_col(df, ("DCALI",))
    if dcali_s is None and "CALI" in df.columns and "BS" in df.columns:
        cali_num = pd.to_numeric(df["CALI"], errors="coerce")
        bs_num = pd.to_numeric(df["BS"], errors="coerce")
        if cali_num.notna().any() and bs_num.notna().any():
            dcali_s = cali_num - bs_num
            # Auto-convert metric caliper/bitsize (mm) to inches when BS > 30
            bs_med = float(np.nanmedian(bs_num.to_numpy(dtype=float)))
            if np.isfinite(bs_med) and bs_med > 30.0:
                dcali_s = dcali_s / 25.4
    elif dcali_s is not None and "BS" in df.columns:
        bs_num = pd.to_numeric(df["BS"], errors="coerce")
        if bs_num.notna().any():
            bs_med = float(np.nanmedian(bs_num.to_numpy(dtype=float)))
            if np.isfinite(bs_med) and bs_med > 30.0:
                dcali_s = dcali_s / 25.4

    mask, diag = evaluate_coal_flagging(
        nphi=nphi_s,
        rhob=rhob_s,
        rhob_threshold=rhob_threshold,
        nphi_threshold=nphi_threshold,
        window_size=window_size,
        trend_factor=trend_factor,
        include_extreme=include_extreme,
        gr=gr_s,
        gr_max=gr_max,
        rt=rt_s,
        rt_min=rt_min,
        rt_contrast_min=rt_contrast_min,
        dtc=dtc_s,
        dtc_min=dtc_min,
        pef=pef_s,
        pef_max=pef_max,
        dcali=dcali_s,
        washout_dcali=washout_dcali,
        drho=drho_s,
        drho_max=drho_max,
        exclude_washout=exclude_washout,
        buffer_pts=buffer_pts,
        bridge_gap=bridge_gap,
        adaptive_shoulder=adaptive_shoulder,
        max_adaptive_pts=max_adaptive_pts,
        rhob_shoulder_max=rhob_shoulder_max,
    )
    return pd.Series(mask, index=df.index, dtype=bool), diag


def tight_streak_flagging(
    rhob, rt=None, rhob_threshold=2.3, window_size=15, trend_factor=0.03
):
    """Flag tight streak intervals based on high RHOB (and optional resistivity).

    Tight streaks (e.g., carbonate-cemented layers) are characterized by high
    bulk density and low porosity. This function flags these zones by identifying
    points where RHOB deviates significantly from its local trend and crosses an
    absolute threshold.

    Args:
        rhob (pd.Series): Bulk density log [g/cm³].
        rt (pd.Series or float, optional): True resistivity log [ohm.m] or rhob_threshold
                                           for backward compatibility. Defaults to None.
        rhob_threshold (float, optional): Absolute RHOB threshold for a tight streak. Defaults to 2.3.
        window_size (int, optional): The size of the rolling window for trend calculation. Defaults to 15.
        trend_factor (float, optional): A factor to control sensitivity to trend deviation. Defaults to 0.03.

    Returns:
        pd.Series: A series of floats (0.0 or 1.0), 1.0 where a tight streak is flagged.
    """
    if isinstance(rt, (int, float, np.floating)):
        rhob_threshold = float(rt)
        rt = None

    rhob_series = pd.Series(rhob)
    # Calculate rolling averages to establish local trends
    rhob_trend = rhob_series.rolling(
        window=window_size, center=True, min_periods=1
    ).mean()

    # Flag where RHOB are significantly above trend
    trend_condition = rhob_series > rhob_trend * (1 + trend_factor)

    # Flag where values cross absolute thresholds
    threshold_condition = rhob_series > rhob_threshold

    return (trend_condition & threshold_condition).astype(float)


TIGHT_CEMENT_MINERALS = (
    "CALCITE",
    "DOLOMITE",
    "ANHYDRITE",
    "ANKERITE",
    "SIDERITE",
    "KEEP",
    "AUTO",
)

TIGHT_LITHO_MODES = (
    "replace_matrix",
    "pore_filling_fixed",
    "pore_filling_sonic_density",
    "keep",
)


def _normalize_tight_mineral(mineral: Optional[str], default: str = "CALCITE") -> str:
    """Normalize tight-streak cement mineral selector into canonical uppercase token."""
    raw = str(mineral or "").strip().upper()
    aliases = {
        "CALC": "CALCITE",
        "VCALC": "CALCITE",
        "LIMESTONE": "CALCITE",
        "DOLO": "DOLOMITE",
        "VDOLO": "DOLOMITE",
        "DOLOSTONE": "DOLOMITE",
        "ANHY": "ANHYDRITE",
        "VANHY": "ANHYDRITE",
        "ANKE": "ANKERITE",
        "VANKE": "ANKERITE",
        "SIDE": "SIDERITE",
        "VSIDE": "SIDERITE",
        "NONE": "KEEP",
        "TIGHT": "KEEP",
        "TIGHT_ONLY": "KEEP",
        "KEEP_LITHO": "KEEP",
        "QUARTZ": "KEEP",
    }
    raw = aliases.get(raw, raw)
    if raw in TIGHT_CEMENT_MINERALS:
        return raw
    return default if default in TIGHT_CEMENT_MINERALS else "CALCITE"


def _normalize_tight_litho_mode(
    mode: Optional[str], default: str = "replace_matrix"
) -> str:
    """Normalize tight-streak lithology partitioning mode into canonical token."""
    raw = str(mode or "").strip().lower()
    aliases = {
        "replace": "replace_matrix",
        "full": "replace_matrix",
        "binary": "replace_matrix",
        "fixed": "pore_filling_fixed",
        "igv": "pore_filling_fixed",
        "pore_filling": "pore_filling_fixed",
        "sonic_density": "pore_filling_sonic_density",
        "rhob_dtc": "pore_filling_sonic_density",
        "none": "keep",
        "keep_litho": "keep",
    }
    raw = aliases.get(raw, raw)
    if raw in TIGHT_LITHO_MODES:
        return raw
    return default if default in TIGHT_LITHO_MODES else "replace_matrix"


def estimate_pore_filling_cement_fraction(
    rhob,
    dtc=None,
    vclay=None,
    mineral: str = "CALCITE",
    mode: str = "pore_filling_fixed",
    fixed_fraction: float = 0.35,
    min_fraction: float = 0.10,
    max_fraction: float = 0.45,
    host_rhob: float = 2.65,
    host_dtc: Optional[float] = None,
    clay_rhob: float = 2.70,
    clay_dtc: float = 120.0,
    fluid_rhob: float = 1.0,
    fluid_dtc: float = 189.0,
) -> np.ndarray:
    """Estimate non-clay solid cement fraction ``f_cem`` in flagged tight-cement streaks.

    Supports three partitioning modes for the non-clay solid matrix ``(1 - VCLAY)``:

    - ``replace_matrix``: Full replacement ``f_cem = 1.0`` (pure limestone/evaporite
      streaks or extreme quartz-replacement layers).
    - ``pore_filling_fixed``: Fixed pre-compactional intergranular cement fraction
      ``fixed_fraction`` (default ``0.35``, matching typical 30–40% intergranular
      volume in eogenetic/recrystallized calcite-cemented Brent sandstones).
    - ``pore_filling_sonic_density``: Closed-form 2×2 bulk-density and Wyllie
      (1956) time-average slowness solution for ``(x = (1 - phi) * f_cem, phi)`` at
      fixed ``VCLAY``, clipped to ``[min_fraction, max_fraction]``, with automatic
      fallback to ``fixed_fraction`` where ``DTC`` is absent, non-finite, or the
      cement mineral lacks acoustic-density separation from the host sandstone.

    Args:
        rhob (array-like): Bulk density log [g/cc].
        dtc (array-like, optional): Compressional slowness log [us/ft].
        vclay (array-like, optional): Dry-clay solid fraction [v/v of solid matrix].
        mineral (str, optional): Target cement mineral token (e.g. ``'CALCITE'``).
        mode (str, optional): Partition mode (``'replace_matrix'``,
            ``'pore_filling_fixed'``, ``'pore_filling_sonic_density'``, ``'keep'``).
        fixed_fraction (float, optional): Fixed IGV cement fraction [v/v] used for
            fixed-IGV mode and as the sonic-density fallback. Defaults to ``0.35``.
        min_fraction (float, optional): Lower bound [v/v] for sonic-density cement
            fraction. Defaults to ``0.10``.
        max_fraction (float, optional): Upper bound [v/v] for sonic-density cement
            fraction (default ``0.45`` per Beard & Weyl 1973 initial sand IGV; raise
            up to ``1.0`` for grain-replacive carbonate beds).
        host_rhob (float, optional): Host sandstone dry matrix density [g/cc].
            Defaults to ``2.65`` (set ``2.64`` for sub-arkosic Brent sandstones).
        host_dtc (float, optional): Host sandstone matrix slowness [us/ft]. When
            omitted, inferred from ``host_rhob`` along the quartz–K-feldspar mixing
            line (``55.5 us/ft`` at ``2.65 g/cc``, ``~57.0 us/ft`` at ``2.64 g/cc``).
        clay_rhob (float, optional): Dry clay matrix density [g/cc]. Defaults to ``2.70``.
        clay_dtc (float, optional): Clay/shale matrix slowness [us/ft]. Defaults to ``120.0``.
        fluid_rhob (float, optional): Pore fluid density [g/cc]. Defaults to ``1.0``.
        fluid_dtc (float, optional): Pore fluid slowness [us/ft]. Defaults to ``189.0``.

    Returns:
        np.ndarray: Estimated cement share ``f_cem`` of the non-clay solid matrix
        ``[0, 1]`` (``NaN`` where ``rhob`` is non-finite).

    Assumptions:
        - Applies to low-porosity cemented sandstones (typically ``phi < 0.12 v/v``)
          where linear Wyllie (1956) slowness mixing and linear density mixing hold
          to first order.
        - ``VCLAY`` is anchored independently (e.g., ``min(VCLAY_ND, VSH_GR)``) so
          only two unknowns ``(f_cem, phi)`` remain for ``(RHOB, DTC)``.
        - Input units: ``rhob`` in ``g/cc``, ``dtc`` in ``us/ft``, ``vclay`` in ``v/v``.

    References:
        - Wyllie, M.R.J., Gregory, A.R., & Gardner, L.W. (1956). Elastic wave
          velocities in heterogeneous and porous media. Geophysics, 21(1), 41-70.
        - Beard, D.C., & Weyl, P.K. (1973). Influence of texture on porosity and
          permeability of unconsolidated sand. AAPG Bulletin, 57(2), 349-369.
        - Houseknecht, D.W. (1987). Assessing the relative importance of compaction
          processes and cementation to reduction of porosity in sandstones. AAPG
          Bulletin, 71(6), 633-642.
        - Schlumberger (1989). Log Interpretation Principles/Applications.
        - Worden, R.H., Morrall, G.T., Kelly, S., McArdle, P., & Barshep, D.V.
          (2019). A renewed look at calcite cement in marine-deltaic sandstones:
          the Brent Reservoir, Heather Field, northern North Sea, UK. Geological
          Society, London, Special Publications, 484, 305-335.
    """
    from quick_pp.config import Config

    rhob_arr = np.asarray(rhob, dtype=float)
    n = rhob_arr.size
    valid_r = np.isfinite(rhob_arr)
    out = np.full(rhob_arr.shape, np.nan, dtype=float)
    if n == 0 or not np.any(valid_r):
        return out

    norm_mode = _normalize_tight_litho_mode(mode, default="pore_filling_fixed")
    min_key = _normalize_tight_mineral(mineral, default="CALCITE")

    if norm_mode == "keep" or min_key == "KEEP":
        out[valid_r] = 0.0
        return out
    if norm_mode == "replace_matrix":
        out[valid_r] = 1.0
        return out

    f_fix = float(np.clip(fixed_fraction, 0.0, 1.0))
    if norm_mode == "pore_filling_fixed":
        out[valid_r] = f_fix
        return out

    # Mode: pore_filling_sonic_density, with fixed-IGV fallback where DTC is missing
    f_lo = float(np.clip(min_fraction, 0.0, 1.0))
    f_hi = float(np.clip(max_fraction, f_lo, 1.0))
    f_fallback = float(np.clip(f_fix, f_lo, f_hi))
    out[valid_r] = f_fallback

    if dtc is None:
        return out
    dtc_arr = np.asarray(dtc, dtype=float)
    if dtc_arr.shape != rhob_arr.shape:
        return out

    if vclay is None:
        vcl_arr = np.zeros_like(rhob_arr, dtype=float)
    else:
        vcl_arr = np.clip(
            np.nan_to_num(np.asarray(vclay, dtype=float), nan=0.0), 0.0, 0.99
        )
        if vcl_arr.shape != rhob_arr.shape:
            vcl_arr = np.zeros_like(rhob_arr, dtype=float)

    min_props = Config.MINERALS_LOG_VALUE.get(min_key)
    if not min_props or min_key not in TIGHT_CEMENT_DTC_US_FT:
        return out

    rho_c = float(min_props["RHOB"])
    dt_c = float(TIGHT_CEMENT_DTC_US_FT[min_key])
    rho_h = float(host_rhob) if np.isfinite(host_rhob) else QUARTZ_MATRIX_RHOB_GCC
    if host_dtc is not None and np.isfinite(host_dtc):
        dt_h = float(host_dtc)
    else:
        # Sub-arkosic interpolation along quartz (2.65, 55.5) -> K-feldspar (2.56, 68.0)
        kf_share = float(
            np.clip(
                (QUARTZ_MATRIX_RHOB_GCC - rho_h)
                / (QUARTZ_MATRIX_RHOB_GCC - KFELD_MATRIX_RHOB_GCC),
                0.0,
                0.5,
            )
        )
        dt_h = QUARTZ_MATRIX_DTC_US_FT + kf_share * (
            KFELD_MATRIX_DTC_US_FT - QUARTZ_MATRIX_DTC_US_FT
        )

    rho_cl = float(clay_rhob)
    dt_cl = float(clay_dtc)
    rho_fl = float(fluid_rhob)
    dt_fl = float(fluid_dtc)

    valid_sd = valid_r & np.isfinite(dtc_arr) & (dtc_arr > 30.0) & (dtc_arr < 180.0)
    if not np.any(valid_sd):
        return out

    r_v = rhob_arr[valid_sd]
    t_v = dtc_arr[valid_sd]
    vc_v = vcl_arr[valid_sd]
    one_m_vc = np.clip(1.0 - vc_v, 1e-4, 1.0)

    # Zero-cement matrix baseline (host sand + clay)
    rho_0 = vc_v * rho_cl + one_m_vc * rho_h
    dt_0 = vc_v * dt_cl + one_m_vc * dt_h

    # Linear system in unknowns x = (1 - phi) * f_cem and phi:
    #   a11 * x + a12 * phi = b1
    #   a21 * x + a22 * phi = b2
    a11 = one_m_vc * (rho_c - rho_h)
    a12 = rho_fl - rho_0
    a21 = one_m_vc * (dt_c - dt_h)
    a22 = dt_fl - dt_0
    b1 = r_v - rho_0
    b2 = t_v - dt_0

    det = a11 * a22 - a21 * a12
    good_det = np.isfinite(det) & (np.abs(det) > 0.5)

    x_sol = np.where(
        good_det, (b1 * a22 - b2 * a12) / np.where(good_det, det, 1.0), np.nan
    )
    phi_sol = np.where(
        good_det, (a11 * b2 - a21 * b1) / np.where(good_det, det, 1.0), np.nan
    )
    solid_frac = np.clip(1.0 - np.clip(phi_sol, 0.0, 0.35), 0.40, 1.0)
    f_raw = np.where(good_det, x_sol / solid_frac, np.nan)
    f_est = np.where(np.isfinite(f_raw), np.clip(f_raw, f_lo, f_hi), f_fallback)
    out[valid_sd] = f_est
    return out


def _detect_moderate_barite_pef(
    pef_arr: Optional[np.ndarray],
    nphi_arr: np.ndarray,
    rhob_arr: np.ndarray,
    gr_arr: Optional[np.ndarray] = None,
    min_clean_pts: int = 5,
    clean_sand_pef_threshold: float = 3.5,
) -> bool:
    """Detect interval-wide moderate barite mudcake elevation on PEF.

    Clean porous quartz/sub-arkosic sandstones (``NPHI >= 0.14``, ``RHOB <= 2.52``)
    physically exhibit ``PEF ~ 1.5–2.3 b/e``. When median ``PEF`` across porous
    clean-sand intervals exceeds ``3.5 b/e`` (e.g., Heather 2/5-13 reading 4.2–6.0 b/e
    in porous Etive/Tarbert sands), moderate barite weighting is distorting the PEF
    pad even though readings stay below the 10 b/e heavy-barite ceiling.
    """
    if pef_arr is None:
        return False
    porous_clean = (
        np.isfinite(pef_arr)
        & np.isfinite(nphi_arr)
        & np.isfinite(rhob_arr)
        & (nphi_arr >= 0.14)
        & (rhob_arr <= 2.52)
    )
    if gr_arr is not None:
        porous_clean = porous_clean & ((~np.isfinite(gr_arr)) | (gr_arr <= 65.0))
    if int(np.sum(porous_clean)) < int(min_clean_pts):
        return False
    return bool(
        float(np.nanmedian(pef_arr[porous_clean])) > float(clean_sand_pef_threshold)
    )


def evaluate_tight_streak_flagging(
    nphi,
    rhob,
    rhob_min: float = 2.66,
    nphi_max: float = 0.10,
    rhomaa_min: float = 2.68,
    rho_fluid: float = 1.0,
    gr=None,
    gr_max: Optional[float] = 75.0,
    gr_shale_nphi_min: Optional[float] = None,
    pef=None,
    pef_min: Optional[float] = None,
    pef_barite_mask=None,
    detect_moderate_barite: bool = True,
    rt=None,
    rt_min: Optional[float] = None,
    dtc=None,
    dtc_max: Optional[float] = None,
    sonic_candidate: bool = False,
    rhob_sonic_min: float = 2.52,
    badhole_mask=None,
    coal_mask=None,
    exclude_badhole: bool = True,
    bridge_gap: int = 1,
    mineral_mode: str = "CALCITE",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Physics-based multi-log tight / cement streak detector with QC diagnostics.

    Identifies low-porosity, high-matrix-density tight streaks (calcite doggers,
    dolomite/ankerite/anhydrite/siderite cement, or tight quartz beds) while guarding
    against badhole washouts, high-GR dense shales, barite-corrupted PEF, and
    conductive pyrite spikes.

    Optionally activates a sonic-density cement candidate branch
    (``sonic_candidate=True``, requiring ``DTC <= dtc_max``, ``NPHI <= nphi_max``,
    and ``RHOB >= rhob_sonic_min``) to capture sub-arkosic/micaceous calcite-cemented
    sandstones whose K-feldspar content suppresses bulk density below ``2.66 g/cc``
    (e.g., Brent Group Broom/Rannoch horizons in Worden et al., 2019, Figs. 4–6).

    Returns:
        Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
            - Boolean mask of flagged tight streak samples.
            - Array of resolved mineral labels per sample ('' where unflagged, else
              one of 'CALCITE', 'DOLOMITE', 'ANHYDRITE', 'ANKERITE', 'SIDERITE', 'KEEP').
            - Diagnostic summary dict with candidate/rejection/mineral counts.

    Assumptions:
        - Input units: ``rhob`` in ``g/cc``, ``nphi`` in ``v/v``, ``gr`` in ``gAPI``,
          ``pef`` in ``b/e``, ``rt`` in ``ohm.m``, ``dtc`` in ``us/ft``.
        - Setting ``gr_shale_nphi_min`` (e.g., ``0.12 v/v``) restricts the ``GR``
          guard to samples that also exhibit elevated shale neutron response,
          preventing false rejection of micaceous/arkosic cemented sandstones.

    References:
        - Worden, R.H., Morrall, G.T., Kelly, S., McArdle, P., & Barshep, D.V.
          (2019). A renewed look at calcite cement in marine-deltaic sandstones:
          the Brent Reservoir, Heather Field, northern North Sea, UK. Geological
          Society, London, Special Publications, 484, Figs. 4–6, pp. 305-335.
        - Schlumberger (1989). Log Interpretation Principles/Applications.
    """
    nphi_arr = np.asarray(nphi, dtype=float)
    rhob_arr = np.asarray(rhob, dtype=float)
    n = len(rhob_arr)
    mode = _normalize_tight_mineral(mineral_mode, default="CALCITE")

    if n == 0 or len(nphi_arr) != n:
        return (
            np.zeros(n, dtype=bool),
            np.full(n, "", dtype=object),
            {
                "candidates": 0,
                "sonic_candidates": 0,
                "rescued_badhole_tight": 0,
                "barite_pef_inferred": False,
                "rejected_badhole": 0,
                "rejected_gr": 0,
                "rejected_pef": 0,
                "rejected_rt": 0,
                "rejected_dtc": 0,
                "base_count": 0,
                "final_count": 0,
                "mineral_counts": {},
                "guards_active": {
                    "badhole": False,
                    "gr": False,
                    "gr_shale_nphi": False,
                    "pef": False,
                    "rt": False,
                    "dtc": False,
                    "sonic_candidate": False,
                },
            },
        )

    valid = np.isfinite(rhob_arr) & np.isfinite(nphi_arr)
    rhomaa_arr = np.asarray(
        apparent_matrix_density(
            rhob_arr,
            nphi_arr,
            rho_fluid=float(rho_fluid),
            min_rho=2.0,
            max_rho=4.2,
        ),
        dtype=float,
    )

    coal_b = (
        np.asarray(coal_mask, dtype=bool)
        if coal_mask is not None and len(coal_mask) == n
        else np.zeros(n, dtype=bool)
    )
    bh_b = (
        np.asarray(badhole_mask, dtype=bool)
        if badhole_mask is not None and len(badhole_mask) == n
        else np.zeros(n, dtype=bool)
    )

    dtc_arr = (
        np.asarray(dtc, dtype=float) if dtc is not None and len(dtc) == n else None
    )

    cand_dense = (
        valid
        & (~coal_b)
        & (nphi_arr <= float(nphi_max))
        & ((rhob_arr >= float(rhob_min)) | (rhomaa_arr >= float(rhomaa_min)))
    )

    sonic_cand_active = bool(
        sonic_candidate
        and dtc_arr is not None
        and dtc_max is not None
        and float(dtc_max) > 0.0
        and np.any(np.isfinite(dtc_arr) & (dtc_arr > 0.0))
    )
    if sonic_cand_active and dtc_arr is not None:
        cand_sonic = (
            valid
            & (~coal_b)
            & np.isfinite(dtc_arr)
            & (dtc_arr > 0.0)
            & (dtc_arr <= float(dtc_max))
            & (nphi_arr <= float(nphi_max))
            & (rhob_arr >= float(rhob_sonic_min))
        )
        sonic_added_count = int(np.sum(cand_sonic & (~cand_dense)))
        cand = cand_dense | cand_sonic
    else:
        sonic_added_count = 0
        cand = cand_dense

    cand_count = int(np.sum(cand))
    keep = cand.copy()

    rt_arr = np.asarray(rt, dtype=float) if rt is not None and len(rt) == n else None

    rejected_badhole = 0
    rescued_badhole_tight = 0
    badhole_guard_active = bool(exclude_badhole and np.any(bh_b))
    if exclude_badhole and np.any(bh_b):
        # Borehole washouts push RHOB down and NPHI up; when sonic_candidate=True,
        # non-pad fast sonic (DTC <= dtc_max) + elevated deep RT (>= max(15, rt_min))
        # with dense/zero-neutron response confirms a genuine tight cemented bed
        # inside an enlarged hole (e.g., Heather 2/5-H1 Broom with CALI ~ 15-16 in).
        if sonic_cand_active and dtc_arr is not None and rt_arr is not None:
            rt_rescue_floor = max(15.0, float(rt_min or 0.0))
            rescue_bh = (
                keep
                & bh_b
                & np.isfinite(dtc_arr)
                & (dtc_arr > 0.0)
                & (dtc_arr <= float(dtc_max or 0.0))
                & np.isfinite(rt_arr)
                & (rt_arr >= rt_rescue_floor)
                & (rhob_arr >= float(rhob_sonic_min))
                & (nphi_arr <= float(nphi_max))
            )
            rescued_badhole_tight = int(np.sum(rescue_bh))
            rej = keep & bh_b & (~rescue_bh)
            rejected_badhole = int(np.sum(rej))
            keep &= ~(bh_b & (~rescue_bh))
        else:
            rej = keep & bh_b
            rejected_badhole = int(np.sum(rej))
            keep &= ~bh_b

    gr_arr = np.asarray(gr, dtype=float) if gr is not None and len(gr) == n else None
    rejected_gr = 0
    gr_guard_active = bool(
        gr_arr is not None and gr_max is not None and np.any(np.isfinite(gr_arr))
    )
    gr_shale_nphi_active = bool(
        gr_guard_active
        and gr_shale_nphi_min is not None
        and np.isfinite(gr_shale_nphi_min)
    )
    if gr_guard_active and gr_arr is not None:
        if gr_shale_nphi_active and gr_shale_nphi_min is not None:
            # Only reject high-GR rows when NPHI confirms shale hydrogen content,
            # preserving low-NPHI micaceous/sub-arkosic cemented sandstones.
            shale_nphi_b = (~np.isfinite(nphi_arr)) | (
                nphi_arr >= float(gr_shale_nphi_min)
            )
            rej = keep & np.isfinite(gr_arr) & (gr_arr > float(gr_max)) & shale_nphi_b
        else:
            rej = keep & np.isfinite(gr_arr) & (gr_arr > float(gr_max))
        rejected_gr = int(np.sum(rej))
        keep &= ~rej

    pef_arr = (
        np.asarray(pef, dtype=float) if pef is not None and len(pef) == n else None
    )
    explicit_barite_b = (
        np.asarray(pef_barite_mask, dtype=bool)
        if pef_barite_mask is not None and len(pef_barite_mask) == n
        else np.zeros(n, dtype=bool)
    )
    barite_pef_inferred = False
    if pef_arr is not None:
        if detect_moderate_barite:
            barite_pef_inferred = _detect_moderate_barite_pef(
                pef_arr, nphi_arr, rhob_arr, gr_arr
            )
        # Barite mud drives PEF > 10 on ordinary-density rocks (RHOMAA < 3.05);
        # ultra-dense iron carbonates/sulfides (siderite/pyrite, RHOMAA >= 3.05) naturally have PEF 10-17.
        barite_b = (
            explicit_barite_b
            | barite_pef_inferred
            | (np.isfinite(pef_arr) & (pef_arr > 10.0) & (rhomaa_arr < 3.05))
        )
        pef_clean = np.where(barite_b, np.nan, pef_arr)
    else:
        pef_clean = None

    rejected_pef = 0
    pef_guard_active = bool(
        pef_clean is not None
        and pef_min is not None
        and float(pef_min) > 0.0
        and np.any(np.isfinite(pef_clean))
    )
    if pef_guard_active:
        rej = keep & np.isfinite(pef_clean) & (pef_clean < float(pef_min))
        rejected_pef = int(np.sum(rej))
        keep &= ~rej

    rejected_rt = 0
    rt_guard_active = bool(
        rt_arr is not None
        and rt_min is not None
        and float(rt_min) > 0.0
        and np.any(np.isfinite(rt_arr) & (rt_arr > 0.0))
    )
    if rt_guard_active:
        rej = keep & np.isfinite(rt_arr) & (rt_arr > 0.0) & (rt_arr < float(rt_min))
        rejected_rt = int(np.sum(rej))
        keep &= ~rej

    rejected_dtc = 0
    dtc_guard_active = bool(
        dtc_arr is not None
        and dtc_max is not None
        and float(dtc_max) > 0.0
        and np.any(np.isfinite(dtc_arr) & (dtc_arr > 0.0))
    )
    if dtc_guard_active and dtc_arr is not None:
        rej = keep & np.isfinite(dtc_arr) & (dtc_arr > float(dtc_max))
        rejected_dtc = int(np.sum(rej))
        keep &= ~rej

    base_count = int(np.sum(keep))

    # Bridge short interior gaps without spilling into coal or badhole
    gap_lim = max(0, int(bridge_gap or 0))
    if gap_lim > 0 and base_count >= 2:
        idx = np.flatnonzero(keep)
        for k in range(len(idx) - 1):
            gap = int(idx[k + 1] - idx[k] - 1)
            if 0 < gap <= gap_lim:
                sl = slice(int(idx[k]) + 1, int(idx[k + 1]))
                blocked = coal_b[sl] | (bh_b[sl] if exclude_badhole else False)
                if not np.any(blocked):
                    keep[sl] = True

    minerals_arr = np.full(n, "", dtype=object)
    if np.any(keep):
        if mode != "AUTO":
            minerals_arr[keep] = mode
        else:
            flagged_idx = np.flatnonzero(keep)
            for i in flagged_idx:
                rm = float(rhomaa_arr[i]) if np.isfinite(rhomaa_arr[i]) else 2.71
                pv = (
                    float(pef_clean[i])
                    if pef_clean is not None and np.isfinite(pef_clean[i])
                    else np.nan
                )
                rv = (
                    float(rt_arr[i])
                    if rt_arr is not None and np.isfinite(rt_arr[i])
                    else np.nan
                )
                if np.isfinite(pv):
                    if pv < 2.4:
                        minerals_arr[i] = "KEEP"
                    elif pv < 4.0:
                        minerals_arr[i] = "DOLOMITE" if rm >= 2.75 else "CALCITE"
                    elif pv < 9.0:
                        minerals_arr[i] = "ANHYDRITE" if rm >= 2.83 else "CALCITE"
                    else:
                        # High PEF (>9): siderite if resistive, else leave KEEP (possible pyrite)
                        minerals_arr[i] = (
                            "SIDERITE" if (not np.isfinite(rv) or rv >= 2.0) else "KEEP"
                        )
                else:
                    if rm >= 3.10:
                        minerals_arr[i] = (
                            "SIDERITE" if (not np.isfinite(rv) or rv >= 2.0) else "KEEP"
                        )
                    elif rm >= 2.95:
                        minerals_arr[i] = "ANHYDRITE"
                    elif rm >= 2.80:
                        minerals_arr[i] = "DOLOMITE"
                    elif rm >= 2.68:
                        minerals_arr[i] = "CALCITE"
                    else:
                        minerals_arr[i] = (
                            "CALCITE"
                            if (
                                sonic_cand_active
                                and dtc_arr is not None
                                and np.isfinite(dtc_arr[i])
                                and dtc_arr[i] <= float(dtc_max or 0.0)
                            )
                            else "KEEP"
                        )

    mineral_counts: Dict[str, int] = {}
    if np.any(keep):
        vals, cnts = np.unique(minerals_arr[keep], return_counts=True)
        mineral_counts = {
            str(v): int(c) for v, c in zip(vals, cnts, strict=False) if str(v)
        }

    diag = {
        "candidates": cand_count,
        "sonic_candidates": sonic_added_count,
        "rescued_badhole_tight": rescued_badhole_tight,
        "barite_pef_inferred": barite_pef_inferred,
        "rejected_badhole": rejected_badhole,
        "rejected_gr": rejected_gr,
        "rejected_pef": rejected_pef,
        "rejected_rt": rejected_rt,
        "rejected_dtc": rejected_dtc,
        "base_count": base_count,
        "final_count": int(np.sum(keep)),
        "mineral_counts": mineral_counts,
        "guards_active": {
            "badhole": badhole_guard_active,
            "gr": gr_guard_active,
            "gr_shale_nphi": gr_shale_nphi_active,
            "pef": pef_guard_active,
            "rt": rt_guard_active,
            "dtc": dtc_guard_active,
            "sonic_candidate": sonic_cand_active,
        },
    }
    return keep, minerals_arr, diag


def tight_streak_flagging_from_df(
    df: pd.DataFrame,
    rhob_min: float = 2.66,
    nphi_max: float = 0.10,
    rhomaa_min: float = 2.68,
    rho_fluid: float = 1.0,
    gr_max: Optional[float] = 75.0,
    gr_shale_nphi_min: Optional[float] = None,
    pef_min: Optional[float] = None,
    rt_min: Optional[float] = None,
    dtc_max: Optional[float] = None,
    sonic_candidate: bool = False,
    rhob_sonic_min: float = 2.52,
    detect_moderate_barite: bool = True,
    exclude_badhole: bool = True,
    bridge_gap: int = 1,
    mineral_mode: str = "CALCITE",
    badhole_mask: Optional[pd.Series] = None,
    coal_mask: Optional[pd.Series] = None,
    pef_barite_mask: Optional[pd.Series] = None,
    prefer_cgr: bool = True,
    nphi_col: Optional[str] = None,
    rhob_col: Optional[str] = None,
    gr_col: Optional[str] = None,
    rt_col: Optional[str] = None,
) -> Tuple[pd.Series, pd.Series, Dict[str, Any]]:
    """Canonical DataFrame wrapper around :func:`evaluate_tight_streak_flagging`."""
    nphi_s = (
        pd.to_numeric(df[nphi_col], errors="coerce")
        if nphi_col and nphi_col in df.columns
        else _pick_first_numeric_col(df, ("NPHI", "NEU", "TNPH", "NPHI_CORR"))
    )
    rhob_s = (
        pd.to_numeric(df[rhob_col], errors="coerce")
        if rhob_col and rhob_col in df.columns
        else _pick_first_numeric_col(df, ("RHOB", "DEN", "RHOZ", "RHOB_CORR"))
    )
    if nphi_s is None or rhob_s is None:
        return (
            pd.Series(False, index=df.index, dtype=bool),
            pd.Series("", index=df.index, dtype=object),
            {
                "candidates": 0,
                "sonic_candidates": 0,
                "rescued_badhole_tight": 0,
                "barite_pef_inferred": False,
                "rejected_badhole": 0,
                "rejected_gr": 0,
                "rejected_pef": 0,
                "rejected_rt": 0,
                "rejected_dtc": 0,
                "base_count": 0,
                "final_count": 0,
                "mineral_counts": {},
                "guards_active": {
                    "badhole": False,
                    "gr": False,
                    "gr_shale_nphi": False,
                    "pef": False,
                    "rt": False,
                    "dtc": False,
                    "sonic_candidate": False,
                },
            },
        )

    gr_candidates = (
        ("CGR", "GR", "SGR", "GR_EDTC", "GAMMA")
        if prefer_cgr
        else ("GR", "CGR", "SGR", "GR_EDTC", "GAMMA")
    )
    gr_s = (
        pd.to_numeric(df[gr_col], errors="coerce")
        if gr_col and gr_col in df.columns
        else _pick_first_numeric_col(df, gr_candidates)
    )
    rt_s = (
        pd.to_numeric(df[rt_col], errors="coerce")
        if rt_col and rt_col in df.columns
        else _pick_first_numeric_col(
            df, ("RT", "ILD", "LLD", "RESD", "RDEP", "AT90", "RD", "RES_DEEP")
        )
    )
    dtc_s = _pick_first_numeric_col(df, ("DTC", "DT", "DTCO", "DT4P"))
    pef_s = _pick_first_numeric_col(df, ("PEF", "PE", "PEFZ"))

    barite_s = (
        pef_barite_mask.reindex(df.index).fillna(False).astype(bool)
        if pef_barite_mask is not None
        else pd.Series(False, index=df.index, dtype=bool)
    )
    if "ENV_QC_REASON" in df.columns:
        env_reason = (
            pd.to_numeric(df["ENV_QC_REASON"], errors="coerce").fillna(0).astype(int)
        )
        barite_s = barite_s | ((env_reason & 2048) != 0)

    bh_s = (
        badhole_mask.reindex(df.index).fillna(False).astype(bool)
        if badhole_mask is not None
        else pd.Series(False, index=df.index, dtype=bool)
    )
    if badhole_mask is None:
        for bh_col in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG"):
            if bh_col in df.columns:
                bh_s = (
                    pd.to_numeric(df[bh_col], errors="coerce").fillna(0.0) >= 0.5
                ).astype(bool)
                break

    coal_s = (
        coal_mask.reindex(df.index).fillna(False).astype(bool)
        if coal_mask is not None
        else pd.Series(False, index=df.index, dtype=bool)
    )

    mask, minerals_arr, diag = evaluate_tight_streak_flagging(
        nphi=nphi_s,
        rhob=rhob_s,
        rhob_min=rhob_min,
        nphi_max=nphi_max,
        rhomaa_min=rhomaa_min,
        rho_fluid=rho_fluid,
        gr=gr_s,
        gr_max=gr_max,
        gr_shale_nphi_min=gr_shale_nphi_min,
        pef=pef_s,
        pef_min=pef_min,
        pef_barite_mask=barite_s,
        detect_moderate_barite=detect_moderate_barite,
        rt=rt_s,
        rt_min=rt_min,
        dtc=dtc_s,
        dtc_max=dtc_max,
        sonic_candidate=sonic_candidate,
        rhob_sonic_min=rhob_sonic_min,
        badhole_mask=bh_s,
        coal_mask=coal_s,
        exclude_badhole=exclude_badhole,
        bridge_gap=bridge_gap,
        mineral_mode=mineral_mode,
    )
    return (
        pd.Series(mask, index=df.index, dtype=bool),
        pd.Series(minerals_arr, index=df.index, dtype=object),
        diag,
    )


def apparent_matrix_density(
    rhob, nphi, rho_fluid: float = 1.0, min_rho: float = 2.0, max_rho: float = 3.2
):
    """Calculate apparent matrix density (rho_ma,app) from bulk density and neutron porosity.

    Physics relation:
        rho_b = (1 - phi_app) * rho_ma,app + phi_app * rho_fluid
        => rho_ma,app = (rho_b - phi_app * rho_fluid) / (1 - phi_app)

    Helps distinguish quartz (~2.65 g/cc), calcite (~2.71 g/cc), dolomite (~2.87 g/cc),
    and heavy minerals/gas effects before ML regression.

    Args:
        rhob (pd.Series or np.ndarray): Bulk density log [g/cm³].
        nphi (pd.Series or np.ndarray): Neutron porosity log [v/v].
        rho_fluid (float, optional): Pore fluid density [g/cm³]. Defaults to 1.0.
        min_rho (float, optional): Lower physical clip bound [g/cm³]. Defaults to 2.0.
        max_rho (float, optional): Upper physical clip bound [g/cm³]. Defaults to 3.2.

    Returns:
        pd.Series or np.ndarray: Apparent matrix density [g/cm³].
    """
    phi_app = np.clip(nphi, 0.0, 0.60)
    denom = np.clip(1.0 - phi_app, 0.40, None)
    rhoma_app = (rhob - phi_app * rho_fluid) / denom
    return np.clip(rhoma_app, min_rho, max_rho)


def _estimate_dtc_from_rhob_gardner(rhob):
    """Estimate synthetic compressional slowness [us/ft] from bulk density using Gardner's relation.

    Gardner's equation:
        rho_b = 0.23 * Vp_ft_s ** 0.25  =>  Vp_ft_s = (rho_b / 0.23) ** 4
        DTC [us/ft] = 1e6 / Vp_ft_s
    """
    rhob_safe = np.clip(rhob, 1.5, 3.1)
    vp_ft_s = (rhob_safe / 0.23) ** 4
    dtc_syn = 1e6 / np.clip(vp_ft_s, 3500.0, 25000.0)
    return np.clip(dtc_syn, 40.0, 220.0)


def acoustic_impedance_feature(rhob, dtc=None):
    """Calculate Acoustic Impedance (AI = rho_b * Vp) in [(g/cm³)*(m/s)].

    Uses measured sonic slowness (DTC/DT in us/ft) when available, and falls back
    to Gardner-derived synthetic slowness where sonic data is absent or NaN.

    Args:
        rhob (pd.Series or np.ndarray): Bulk density log [g/cm³].
        dtc (pd.Series or np.ndarray, optional): Compressional slowness log [us/ft]. Defaults to None.

    Returns:
        pd.Series or np.ndarray: Acoustic impedance [(g/cm³)*(m/s)].
    """
    from quick_pp.rock_physics.geophysics import calculate_acoustic_impedance

    dtc_fallback = _estimate_dtc_from_rhob_gardner(rhob)
    if dtc is None:
        dtc_eff = dtc_fallback
    else:
        dtc_series = pd.Series(dtc, index=getattr(rhob, "index", None))
        dtc_eff = np.where(
            dtc_series.notna() & (dtc_series > 20.0), dtc_series, dtc_fallback
        )
        if isinstance(rhob, pd.Series):
            dtc_eff = pd.Series(dtc_eff, index=rhob.index)

    return calculate_acoustic_impedance(rhob, dtc_eff)


def mn_lithology_parameters(
    rhob,
    nphi,
    dtc=None,
    dt_fluid: float = 189.0,
    rho_fluid: float = 1.0,
    nphi_fluid: float = 1.0,
):
    """Calculate Burke's M-N lithology crossplot parameters.

    The M and N parameters remove primary porosity dependence by taking the slopes
    of the sonic-density and neutron-density lines relative to the fluid point:
        M = ((dt_fluid - dtc) / (rhob - rho_fluid)) * 0.01
        N = (nphi_fluid - nphi) / (rhob - rho_fluid)

    Args:
        rhob (pd.Series or np.ndarray): Bulk density log [g/cm³].
        nphi (pd.Series or np.ndarray): Neutron porosity log [v/v].
        dtc (pd.Series or np.ndarray, optional): Compressional slowness [us/ft]. Defaults to None.
        dt_fluid (float, optional): Fluid slowness [us/ft]. Defaults to 189.0.
        rho_fluid (float, optional): Fluid density [g/cm³]. Defaults to 1.0.
        nphi_fluid (float, optional): Fluid neutron porosity [v/v]. Defaults to 1.0.

    Returns:
        tuple: (M_LITH, N_LITH) lithology parameters.
    """
    dtc_fallback = _estimate_dtc_from_rhob_gardner(rhob)
    if dtc is None:
        dtc_eff = dtc_fallback
    else:
        dtc_series = pd.Series(dtc, index=getattr(rhob, "index", None))
        dtc_eff = np.where(
            dtc_series.notna() & (dtc_series > 20.0), dtc_series, dtc_fallback
        )
        if isinstance(rhob, pd.Series):
            dtc_eff = pd.Series(dtc_eff, index=rhob.index)

    denom = rhob - rho_fluid
    # Avoid division by zero where rhob approaches rho_fluid
    safe_denom = np.where(np.abs(denom) < 0.1, np.where(denom >= 0, 0.1, -0.1), denom)

    m_lith = ((dt_fluid - dtc_eff) / safe_denom) * 0.01
    n_lith = (nphi_fluid - nphi) / safe_denom

    m_lith = np.clip(m_lith, -0.5, 2.0)
    n_lith = np.clip(n_lith, -0.5, 2.0)

    if isinstance(rhob, pd.Series):
        m_lith = pd.Series(m_lith, index=rhob.index)
        n_lith = pd.Series(n_lith, index=rhob.index)

    return m_lith, n_lith


def velocity_deviation_log(
    rhob=None,
    nphi=None,
    dtc=None,
    phit=None,
    dt_matrix: float = 47.6,
    dt_fluid: float = 189.0,
    rho_matrix: float = 2.68,
    rho_fluid: float = 1.0,
):
    """Calculate the Velocity Deviation Log (VDL = Vp_measured - Vp_Wyllie) in [m/s],
    based on Anselmetti & Eberli (1999).

    Compares measured sonic velocity (Vp = 304800 / DTC) against the synthetic velocity
    predicted from total porosity (or neutron-density porosity) via Wyllie's time-average
    equation:
        DT_Wyllie = (1 - phi_T) * dt_matrix + phi_T * dt_fluid
        Vp_Wyllie = 304800.0 / DT_Wyllie
        VDL = Vp_measured - Vp_Wyllie  [m/s]

    Petrophysical interpretation:
        - VDL > 0 (positive anomaly): Stiff frame-forming pores (intraparticle, moldic, or separate vugs).
        - VDL ~ 0 (zero deviation): Interparticle / intercrystalline matrix porosity following Wyllie.
        - VDL < 0 (negative anomaly): Fractures, microcracks, unconsolidated frame, or gas effect.

    Args:
        rhob (pd.Series or np.ndarray, optional): Bulk density log [g/cm³].
        nphi (pd.Series or np.ndarray, optional): Neutron porosity log [v/v].
        dtc (pd.Series or np.ndarray, optional): Compressional sonic slowness [us/ft or us/m].
        phit (pd.Series or np.ndarray, optional): Total porosity [v/v]. If None, estimated from RHOB/NPHI.
        dt_matrix (float, optional): Matrix sonic transit time [us/ft]. Defaults to 47.6 (carbonate/mixed).
        dt_fluid (float, optional): Fluid sonic transit time [us/ft]. Defaults to 189.0.
        rho_matrix (float, optional): Fallback matrix density [g/cm³] when `phit` is None. Defaults to 2.68.
        rho_fluid (float, optional): Fallback fluid density [g/cm³] when `phit` is None. Defaults to 1.0.

    Returns:
        pd.Series or np.ndarray: Velocity Deviation Log (VDL) in [m/s].
    """
    ref_index = None
    for candidate in (phit, rhob, nphi, dtc):
        if isinstance(candidate, pd.Series):
            ref_index = candidate.index
            break

    # 1. Resolve total porosity phi_t in [0.001, 0.55]
    phi_est = None
    if rhob is not None:
        rhob_arr = np.asarray(rhob, dtype=float)
        phi_d = (float(rho_matrix) - rhob_arr) / max(
            float(rho_matrix) - float(rho_fluid), 0.1
        )
        if nphi is not None:
            nphi_arr = np.asarray(nphi, dtype=float)
            both_nd = np.isfinite(phi_d) & np.isfinite(nphi_arr)
            phi_est = np.where(both_nd, 0.5 * (phi_d + nphi_arr), phi_d)
        else:
            phi_est = phi_d
    elif nphi is not None:
        phi_est = np.asarray(nphi, dtype=float)

    if phit is not None:
        phit_arr = np.asarray(phit, dtype=float)
        if phi_est is not None:
            phi_t = np.where(np.isfinite(phit_arr), phit_arr, phi_est)
        else:
            phi_t = phit_arr
    elif phi_est is not None:
        phi_t = phi_est
    else:
        raise ValueError(
            "At least one of `phit`, `rhob`, or `nphi` must be provided to calculate VDL."
        )

    phi_t_clipped = np.clip(phi_t, 0.001, 0.55)

    # 2. Synthetic Wyllie transit time [us/ft] and velocity [m/s]
    dt_wyllie = (1.0 - phi_t_clipped) * float(dt_matrix) + phi_t_clipped * float(
        dt_fluid
    )
    vp_wyllie = 304800.0 / np.clip(dt_wyllie, 35.0, 220.0)

    # 3. Measured sonic transit time [us/ft] (with Gardner fallback where DTC is missing)
    dtc_fallback = (
        _estimate_dtc_from_rhob_gardner(np.asarray(rhob, dtype=float))
        if rhob is not None
        else dt_wyllie
    )
    if dtc is None:
        dtc_eff = dtc_fallback
    else:
        dtc_arr = np.asarray(dtc, dtype=float)
        valid_dt = np.isfinite(dtc_arr) & (dtc_arr > 20.0)
        if valid_dt.any():
            med_dt = float(np.nanmedian(dtc_arr[valid_dt]))
            if med_dt > 135.0:
                dtc_arr = np.where(valid_dt, dtc_arr / 3.28084, np.nan)
        dtc_eff = np.where(valid_dt, dtc_arr, dtc_fallback)

    vp_meas = 304800.0 / np.clip(dtc_eff, 35.0, 220.0)
    vdl = np.clip(vp_meas - vp_wyllie, -3000.0, 3000.0)

    if ref_index is not None:
        return pd.Series(vdl, index=ref_index, name="VDL")
    return vdl


def generate_fe_features(df):
    """Generate a suite of engineered and physics-derived features from raw well log data.

    Includes:
        - Well-based context features: TIGHT_FLAG, COAL_FLAG, RHOB_INT, ROCK_FLAG
        - Point-based petrophysical features: DPHI, GAS_XOVER, LOG_PERM
        - Domain physics features:
            * RHOMA_APP: Apparent matrix density (g/cm³)
            * AI: Acoustic impedance ((g/cm³)*(m/s))
            * M_LITH, N_LITH: Burke's M-N lithology parameters

    Args:
        df (pd.DataFrame): DataFrame containing raw log data, including 'WELL_NAME' and 'DEPTH'.

    Returns:
        pd.DataFrame: The input DataFrame with added feature-engineered columns.
    """
    df = df.copy()

    # Well based features
    for well_name, well_df in tqdm(
        df.groupby("WELL_NAME"), desc="Generating well-based features"
    ):
        tqdm.write(f"Processing well {well_name}")
        well_df = well_df.sort_values("DEPTH").copy()

        df.loc[well_df.index, "TIGHT_FLAG"] = tight_streak_flagging(
            well_df["RHOB"], well_df.get("RT")
        )

        coal_s, _ = coal_flagging_from_df(
            well_df,
            window_size=21,
            trend_factor=0.1,
            buffer_pts=0,
            bridge_gap=0,
            adaptive_shoulder=False,
        )
        df.loc[well_df.index, "COAL_FLAG"] = coal_s.astype(float)

        rhob_mask = well_df["RHOB"].notna()
        depth_diff_mean = well_df["DEPTH"].diff().mean()
        step = (
            int(np.ceil(depth_diff_mean))
            if pd.notna(depth_diff_mean) and depth_diff_mean > 0
            else 1
        )
        rhob_int_values = rhob_integral(well_df.loc[rhob_mask, "RHOB"], step=step)
        df.loc[well_df.index, "RHOB_INT"] = pd.Series(
            rhob_int_values, index=well_df.loc[rhob_mask].index
        )

        gr_mask = well_df["GR"].notna()
        if gr_mask.sum() >= 5:
            rock_flag_values = rock_flag_gr(well_df.loc[gr_mask, "GR"])
            df.loc[well_df.loc[gr_mask].index, "ROCK_FLAG"] = pd.Series(
                rock_flag_values, index=well_df.loc[gr_mask].index
            )
        else:
            df.loc[well_df.index, "ROCK_FLAG"] = 1

    # Point based features
    df["DPHI"] = density_porosity(df["RHOB"])
    df["GAS_XOVER"] = gas_xover(df["RHOB"], df["NPHI"])

    # Physics-derived domain features
    sonic_col = (
        df["DTC"] if "DTC" in df.columns else (df["DT"] if "DT" in df.columns else None)
    )
    df["RHOMA_APP"] = apparent_matrix_density(df["RHOB"], df["NPHI"])
    df["AI"] = acoustic_impedance_feature(df["RHOB"], sonic_col)
    m_lith, n_lith = mn_lithology_parameters(df["RHOB"], df["NPHI"], sonic_col)
    df["M_LITH"] = m_lith
    df["N_LITH"] = n_lith
    df["VDL"] = velocity_deviation_log(
        df.get("RHOB"), df.get("NPHI"), sonic_col, phit=df.get("PHIT")
    )

    if "PERM" in df.columns and "LOG_PERM" not in df.columns:
        df["LOG_PERM"] = log_perm(df["PERM"])
    elif "CORE_PERM" in df.columns and "LOG_PERM" not in df.columns:
        df["LOG_PERM"] = log_perm(df["CORE_PERM"])
    return df


def perform_rrt_smote(core_data, input_features: list, plot_distribution: bool = True):
    """Address class imbalance for RRT using SMOTE.

    This function uses the Synthetic Minority Over-sampling Technique (SMOTE) to
    address class imbalance in the Reservoir Rock Type (RRT) data. It is assumed
    that the 'ROCK_FLAG' column is the target variable and other numeric columns
    are features.

    Args:
        core_data (pd.DataFrame): DataFrame containing features and the 'ROCK_FLAG' target column.
        input_features (list): A list of column names to be used as features for SMOTE.
        plot_distribution (bool, optional): If True, plots the class distribution before and after SMOTE. Defaults to False.

    Returns:
        pd.DataFrame: A new DataFrame with a balanced class distribution for 'ROCK_FLAG'.
    """
    if SMOTE is None:
        raise ImportError(
            "imbalanced-learn is required for perform_rrt_smote. Install with: uv pip install 'quick-pp[ml]'"
        )
    if "ROCK_FLAG" not in core_data.columns:
        raise ValueError(
            "Input DataFrame must contain a 'ROCK_FLAG' column as the target variable."
        )

    # Drop non-feature columns and rows with missing target values
    data = core_data.dropna(subset=["ROCK_FLAG"])
    y = data["ROCK_FLAG"]
    X = data.drop(columns=["ROCK_FLAG", "WELL_NAME", "DEPTH"], errors="ignore")

    # Select only numeric features for SMOTE
    X_numeric = X[input_features]

    # SMOTE cannot handle NaN values in features, so we drop them.
    # This might reduce the dataset size. Consider imputation as an alternative.
    valid_indices = X_numeric.dropna().index
    X_res = X_numeric.loc[valid_indices]
    y_res = y.loc[valid_indices]

    # Determine the number of samples in the smallest class
    min_class_count = y_res.value_counts().min()

    # k_neighbors must be less than the number of samples in the smallest class.
    # The default for k_neighbors is 5.
    if min_class_count <= 1:
        print("Warning: Cannot apply SMOTE. One of the classes has 1 or fewer samples.")
        return core_data.loc[valid_indices]

    k_neighbors = min(5, min_class_count - 1)

    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
    X_smote, y_smote = smote.fit_resample(X_res, y_res)

    if plot_distribution:
        if sns is None:
            raise ImportError(
                "seaborn is required to plot SMOTE distribution. Install with: uv pip install 'quick-pp[ml]'"
            )
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Before SMOTE
        sns.countplot(x=y_res, ax=axes[0], palette="viridis")
        axes[0].set_title("Class Distribution Before SMOTE")
        axes[0].set_xlabel("ROCK_FLAG")
        axes[0].set_ylabel("Count")

        # After SMOTE
        sns.countplot(x=y_smote, ax=axes[1], palette="viridis")
        axes[1].set_title("Class Distribution After SMOTE")
        axes[1].set_xlabel("ROCK_FLAG")
        axes[1].set_ylabel("Count")

        fig.suptitle("ROCK_FLAG Distribution Before and After SMOTE", fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()

    return pd.concat(
        [
            pd.DataFrame(X_smote, columns=X_res.columns),
            pd.DataFrame(y_smote, columns=["ROCK_FLAG"]),
        ],
        axis=1,
    )
