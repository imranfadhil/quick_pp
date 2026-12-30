"""Pure Petrophysical Depth-Interval Masking, Gap-Safe Shift & Stray-Island Detection.

Featherlight module (NumPy + stdlib + ``quick_pp.core`` only) providing:

- Deterministic depth-interval bound normalization via ``quick_pp.core.units``
- Vectorized depth-interval boolean masking (``below``, ``above``, ``between``, ``outside``)
- Gap-safe linear interpolation for curve depth shifting (never interpolates
  across unlogged depth gaps exceeding ``max_gap_factor * median_step``)
- Automatic stray depth-island detection for QA/QC banners and one-click trim
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple

import numpy as np

from quick_pp.core.errors import PhysicalBoundsError, UnitConversionError
from quick_pp.core.units import UnrecognizedUnitError, convert_values_to_canonical

DepthIntervalCondition = Literal["below", "above", "between", "outside"]


def _convert_depth_scalar_to_m(value: float, depth_unit: str, field_name: str) -> float:
    """Validate and convert a single finite depth bound to canonical metres."""
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise PhysicalBoundsError(
            f"{field_name} must be a finite number.",
            context={"field": field_name, "value": str(value)},
        )
    try:
        arr, _meta = convert_values_to_canonical(
            np.array([float(value)], dtype=np.float64),
            depth_unit,
            "length",
            curve_name="DEPTH",
        )
    except UnrecognizedUnitError as exc:
        raise UnitConversionError(
            str(exc),
            context=exc.to_dict(),
        ) from exc
    return float(arr[0])


def resolve_depth_interval_bounds_m(
    condition: DepthIntervalCondition,
    *,
    top_depth: Optional[float] = None,
    bottom_depth: Optional[float] = None,
    depth_unit: str = "m",
) -> Tuple[Optional[float], Optional[float]]:
    """Validate condition + bounds and convert to canonical metres ``(top_m, bottom_m)``.

    Condition semantics:
    - ``below``: remove depths below ``top_depth`` (cutoff; ``depth > top_m`` or ``>=``)
    - ``above``: remove depths above ``bottom_depth`` (cutoff; ``depth < bottom_m`` or ``<=``)
    - ``between``: remove depths inside ``[top_depth, bottom_depth]``
    - ``outside``: keep ``[top_depth, bottom_depth]`` and remove depths outside it
    """
    cond = str(condition).strip().lower()
    if cond not in ("below", "above", "between", "outside"):
        raise PhysicalBoundsError(
            f"Unsupported depth interval condition '{condition}'. "
            "Expected one of: below, above, between, outside.",
            context={"condition": condition},
        )

    # Validate unit even if only one bound is used
    if cond == "below":
        if top_depth is None:
            raise PhysicalBoundsError(
                "Condition 'below' requires 'top_depth' (cutoff depth).",
                context={"condition": cond},
            )
        top_m = _convert_depth_scalar_to_m(top_depth, depth_unit, "top_depth")
        return top_m, None

    if cond == "above":
        cutoff = bottom_depth if bottom_depth is not None else top_depth
        if cutoff is None:
            raise PhysicalBoundsError(
                "Condition 'above' requires 'bottom_depth' (cutoff depth).",
                context={"condition": cond},
            )
        bot_m = _convert_depth_scalar_to_m(cutoff, depth_unit, "bottom_depth")
        return None, bot_m

    # between / outside require both bounds
    if top_depth is None or bottom_depth is None:
        raise PhysicalBoundsError(
            f"Condition '{cond}' requires both 'top_depth' and 'bottom_depth'.",
            context={"condition": cond},
        )
    top_m = _convert_depth_scalar_to_m(top_depth, depth_unit, "top_depth")
    bot_m = _convert_depth_scalar_to_m(bottom_depth, depth_unit, "bottom_depth")
    if cond == "between" and top_m > bot_m:
        raise PhysicalBoundsError(
            f"top_depth ({top_depth}) must be <= bottom_depth ({bottom_depth}).",
            context={"top_depth": top_depth, "bottom_depth": bottom_depth},
        )
    if cond == "outside" and top_m >= bot_m:
        raise PhysicalBoundsError(
            f"For 'outside' (keep interval), top_depth ({top_depth}) must be < bottom_depth ({bottom_depth}).",
            context={"top_depth": top_depth, "bottom_depth": bottom_depth},
        )
    return top_m, bot_m


def build_depth_interval_mask(
    depths_m: np.ndarray,
    condition: DepthIntervalCondition,
    top_m: Optional[float],
    bottom_m: Optional[float],
    *,
    inclusive: bool = False,
) -> np.ndarray:
    """Return boolean mask of depths matching the deletion condition (always False for NaN)."""
    d = np.asarray(depths_m, dtype=np.float64)
    finite = np.isfinite(d)
    mask = np.zeros(d.shape, dtype=bool)
    if not np.any(finite):
        return mask

    if condition == "below":
        if top_m is None:
            raise PhysicalBoundsError("Condition 'below' requires top_m.")
        mask[finite] = d[finite] >= top_m if inclusive else d[finite] > top_m
    elif condition == "above":
        if bottom_m is None:
            raise PhysicalBoundsError("Condition 'above' requires bottom_m.")
        mask[finite] = d[finite] <= bottom_m if inclusive else d[finite] < bottom_m
    elif condition == "between":
        if top_m is None or bottom_m is None:
            raise PhysicalBoundsError(
                "Condition 'between' requires top_m and bottom_m."
            )
        mask[finite] = (d[finite] >= top_m) & (d[finite] <= bottom_m)
    elif condition == "outside":
        if top_m is None or bottom_m is None:
            raise PhysicalBoundsError(
                "Condition 'outside' requires top_m and bottom_m."
            )
        mask[finite] = (d[finite] < top_m) | (d[finite] > bottom_m)
    return mask


def depth_matches_condition(
    depth_m: float,
    condition: DepthIntervalCondition,
    top_m: Optional[float],
    bottom_m: Optional[float],
    *,
    inclusive: bool = False,
) -> bool:
    """Scalar check whether a depth falls inside the targeted deletion region."""
    if not math.isfinite(depth_m):
        return False
    if condition == "below":
        return (
            (depth_m >= top_m if inclusive else depth_m > top_m)
            if top_m is not None
            else False
        )
    if condition == "above":
        return (
            (depth_m <= bottom_m if inclusive else depth_m < bottom_m)
            if bottom_m is not None
            else False
        )
    if condition == "between":
        return (
            top_m is not None and bottom_m is not None and top_m <= depth_m <= bottom_m
        )
    if condition == "outside":
        return (
            top_m is not None
            and bottom_m is not None
            and (depth_m < top_m or depth_m > bottom_m)
        )
    return False  # type: ignore[unreachable]


def estimate_median_depth_step(depths: np.ndarray) -> float:
    """Estimate nominal positive sampling step from a 1D depth array."""
    d = np.asarray(depths, dtype=np.float64)
    finite = d[np.isfinite(d)]
    if finite.size < 2:
        return 0.1524
    sorted_d = np.sort(finite)
    diffs = np.diff(sorted_d)
    pos = diffs[diffs > 1e-7]
    if pos.size == 0:
        return 0.1524
    return float(np.median(pos))


def gap_safe_depth_shift(
    depths: np.ndarray,
    values: np.ndarray,
    shift: float,
    *,
    max_gap_factor: float = 1.5,
) -> np.ndarray:
    """Shift a curve in depth without interpolating across unlogged depth gaps.

    Samples whose bracketing valid shifted depths are separated by more than
    ``max_gap_factor * median_step`` receive ``np.nan`` instead of a straight
    interpolated line across the gap.
    """
    d = np.asarray(depths, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    out = np.full(d.shape, np.nan, dtype=np.float64)
    if d.size == 0 or v.size != d.size:
        return out

    valid = np.isfinite(d) & np.isfinite(v)
    if int(np.sum(valid)) < 2:
        return out

    median_step = estimate_median_depth_step(d)
    max_allowed_span = max(float(max_gap_factor) * median_step, 1e-6)

    shifted_d = d[valid] + float(shift)
    valid_v = v[valid]
    order = np.argsort(shifted_d, kind="mergesort")
    sd = shifted_d[order]
    sv = valid_v[order]

    # Locate right-bracketing index for each target depth
    finite_target = np.isfinite(d)
    target_d = d[finite_target]
    hi_idx = np.searchsorted(sd, target_d, side="left")

    res = np.full(target_d.shape, np.nan, dtype=np.float64)
    n_pts = sd.size

    # Exact hits at boundary or interior points
    exact_hit = (hi_idx < n_pts) & (
        np.abs(sd[np.minimum(hi_idx, n_pts - 1)] - target_d) <= 1e-9
    )
    res[exact_hit] = sv[hi_idx[exact_hit]]

    # Strictly interior points needing linear interpolation
    interp_mask = (~exact_hit) & (hi_idx > 0) & (hi_idx < n_pts)
    if np.any(interp_mask):
        hi = hi_idx[interp_mask]
        lo = hi - 1
        d0 = sd[lo]
        d1 = sd[hi]
        span = d1 - d0
        within_gap = (span > 1e-9) & (span <= max_allowed_span)
        t_sub = target_d[interp_mask]
        interp_vals = np.full(t_sub.shape, np.nan, dtype=np.float64)
        if np.any(within_gap):
            w = (t_sub[within_gap] - d0[within_gap]) / span[within_gap]
            interp_vals[within_gap] = sv[lo[within_gap]] + w * (
                sv[hi[within_gap]] - sv[lo[within_gap]]
            )
        res[interp_mask] = interp_vals

    out[finite_target] = res
    return out


def detect_stray_depth_islands(
    depths_m: np.ndarray,
    curve_values: Mapping[str, np.ndarray],
    *,
    min_gap_m: float = 50.0,
    min_gap_steps: float = 100.0,
) -> List[Dict[str, Any]]:
    """Detect disconnected depth islands separated by large unlogged gaps.

    Ignores ``*_ORI`` backup curves and protected index columns so only active
    logging runs are evaluated. Returns a list of secondary ("stray") islands
    sorted by gap size descending, each with suggested trim cutoff metadata.
    """
    d = np.asarray(depths_m, dtype=np.float64)
    if d.size < 4:
        return []

    non_log_columns = {
        "DEPTH",
        "DEPT",
        "MD",
        "WELL_NAME",
        "ZONES",
        "TOP_NAME",
        "TVD",
        "TVDSS",
        "TVD_M",
        "TVDSS_M",
        "INC",
        "INCL",
        "AZI",
        "AZIM",
        "DLS",
        "NORTH",
        "EAST",
        "NS",
        "EW",
        "X",
        "Y",
        # Synthesized hole-section / zero-filled QC flag columns should not mask unlogged log gaps
        "BS",
        "ENV_BS",
        "BADHOLE",
        "BADHOLE_BASE",
        "BADHOLE_SEV",
        "COAL_FLAG",
        "TIGHT_FLAG",
    }
    active_cols: Dict[str, np.ndarray] = {}
    any_valid = np.zeros(d.shape, dtype=bool)
    for col, vals in curve_values.items():
        c_up = str(col).strip().upper()
        if not c_up or c_up in non_log_columns or c_up.endswith("_ORI"):
            continue
        arr = np.asarray(vals, dtype=np.float64)
        if arr.shape != d.shape:
            continue
        fin = np.isfinite(arr)
        if np.any(fin):
            active_cols[c_up] = fin
            any_valid |= fin

    valid_rows = np.isfinite(d) & any_valid
    if int(np.sum(valid_rows)) < 4:
        return []

    order = np.argsort(d[valid_rows], kind="mergesort")
    orig_indices = np.flatnonzero(valid_rows)[order]
    sorted_d = d[orig_indices]

    median_step = estimate_median_depth_step(sorted_d)
    gap_threshold = max(float(min_gap_m), float(min_gap_steps) * median_step)

    diffs = np.diff(sorted_d)
    split_positions = np.flatnonzero(diffs >= gap_threshold)
    if split_positions.size == 0:
        return []

    # Partition into contiguous logged segments
    starts = np.concatenate(([0], split_positions + 1))
    ends = np.concatenate((split_positions + 1, [sorted_d.size]))
    segments: List[Dict[str, Any]] = []
    for s_idx, e_idx in zip(starts, ends, strict=True):
        seg_orig = orig_indices[s_idx:e_idx]
        seg_curves = sorted(
            col for col, fin_mask in active_cols.items() if np.any(fin_mask[seg_orig])
        )
        seg_score = int(sum(int(np.sum(active_cols[c][seg_orig])) for c in seg_curves))
        segments.append(
            {
                "start_pos": int(s_idx),
                "end_pos": int(e_idx),
                "top_m": float(sorted_d[s_idx]),
                "bottom_m": float(sorted_d[e_idx - 1]),
                "sample_count": int(e_idx - s_idx),
                "curve_count": len(seg_curves),
                "curves": seg_curves,
                "score": seg_score,
            }
        )

    if len(segments) < 2:
        return []

    main_idx = max(
        range(len(segments)),
        key=lambda i: (segments[i]["score"], segments[i]["sample_count"]),
    )
    main_seg = segments[main_idx]

    islands: List[Dict[str, Any]] = []
    for idx, seg in enumerate(segments):
        if idx == main_idx:
            continue
        if seg["top_m"] > main_seg["bottom_m"]:
            gap_m = float(seg["top_m"] - main_seg["bottom_m"])
            position = "below_main"
            suggested_condition = "below"
            # Place suggested cutoff cleanly in the unlogged gap (5% below main bottom, capped at 10 m)
            margin = min(10.0, 0.05 * gap_m)
            suggested_cutoff_m = float(main_seg["bottom_m"] + margin)
        elif seg["bottom_m"] < main_seg["top_m"]:
            gap_m = float(main_seg["top_m"] - seg["bottom_m"])
            position = "above_main"
            suggested_condition = "above"
            margin = min(10.0, 0.05 * gap_m)
            suggested_cutoff_m = float(main_seg["top_m"] - margin)
        else:
            continue

        islands.append(
            {
                "top_m": seg["top_m"],
                "bottom_m": seg["bottom_m"],
                "gap_m": gap_m,
                "position": position,
                "sample_count": seg["sample_count"],
                "curve_count": seg["curve_count"],
                "curves": seg["curves"],
                "main_top_m": main_seg["top_m"],
                "main_bottom_m": main_seg["bottom_m"],
                "suggested_condition": suggested_condition,
                "suggested_cutoff_m": suggested_cutoff_m,
            }
        )

    islands.sort(key=lambda item: item["gap_m"], reverse=True)
    return islands


__all__ = [
    "DepthIntervalCondition",
    "build_depth_interval_mask",
    "depth_matches_condition",
    "detect_stray_depth_islands",
    "estimate_median_depth_step",
    "gap_safe_depth_shift",
    "resolve_depth_interval_bounds_m",
]
