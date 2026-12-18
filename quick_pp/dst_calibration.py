"""Compare DST / well-test kh against log-derived permeability.

Units (fixed): depth and thickness in m, permeability in mD, kh in mD.m,
oil rate in stb/d, pressure in psi, viscosity in cP, FVF in rb/stb.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

M_PER_FT = 0.3048

DST_TEXT_FIELDS: Tuple[str, ...] = (
    "test_type",
    "test_date",
    "test_quality",
    "fluid_type",
)

DST_NUM_FIELDS: Tuple[str, ...] = (
    "q_oil",
    "q_gas",
    "q_water",
    "pwf",
    "p_avg",
    "viscosity",
    "fvf",
    "rw",
    "re",
    "skin",
    "kh_reported",
    "k_reported",
    "h_reported",
)

EXCLUDED_QUALITIES = frozenset({"EXCLUDED", "INVALID", "FAILED"})


def _num(value: Any) -> Optional[float]:
    """Return a finite float or None."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _clean_text(value: Any) -> Optional[str]:
    """Return a stripped non-empty string or None."""
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


def _normalize_interval(top: float, bottom: float) -> Tuple[float, float]:
    t, b = float(top), float(bottom)
    return (b, t) if b < t else (t, b)


def _merge_intervals(
    intervals: Sequence[Tuple[float, float]],
) -> Tuple[List[Tuple[float, float]], bool]:
    """Sort and merge overlapping (top, bottom) intervals.

    Returns ``(merged_intervals, had_overlap)`` where ``had_overlap`` is True when
    any two intervals strictly overlap (``next_top < cur_bottom``).
    """
    norm = sorted(_normalize_interval(t, b) for t, b in intervals)
    if not norm:
        return [], False
    merged: List[Tuple[float, float]] = [norm[0]]
    had_overlap = False
    for t, b in norm[1:]:
        cur_t, cur_b = merged[-1]
        if t < cur_b:
            had_overlap = True
            merged[-1] = (cur_t, max(cur_b, b))
        elif t == cur_b:
            merged[-1] = (cur_t, max(cur_b, b))
        else:
            merged.append((t, b))
    return merged, had_overlap


def estimate_kh_oil_pss(
    q_oil: float,
    pwf: float,
    p_avg: float,
    viscosity: float,
    fvf: float,
    rw: float,
    re: float,
    skin: float = 0.0,
) -> Optional[float]:
    """Screening kh (mD.m) from stabilised single-phase oil rate, pseudo-steady-state radial flow.

    Evaluates ``kh [mD.ft] = q * mu * B * (ln(re / rw) - 0.75 + s) / (0.00708 * (p_avg - pwf))``
    and converts to ``mD.m``.

    Args:
        q_oil (float): Stabilised oil flow rate [stb/d].
        pwf (float): Flowing bottomhole pressure [psi].
        p_avg (float): Average reservoir pressure [psi].
        viscosity (float): Oil viscosity [cP].
        fvf (float): Oil formation volume factor [rb/stb].
        rw (float): Wellbore radius [ft].
        re (float): Drainage radius [ft].
        skin (float, optional): Mechanical/damage skin factor. Defaults to 0.0.

    Returns:
        float or None: Screening permeability-thickness ``kh`` [mD.m], or None if invalid.
    """
    dp = p_avg - pwf
    if q_oil <= 0 or dp <= 0 or viscosity <= 0 or fvf <= 0 or rw <= 0 or re <= rw:
        return None
    ln_term = np.log(re / rw) - 0.75 + skin
    if ln_term <= 0:
        return None
    kh_md_ft = q_oil * viscosity * fvf * ln_term / (0.00708 * dp)
    return float(kh_md_ft * M_PER_FT)


def resolve_dst_kh(perf: Dict[str, Any]) -> Dict[str, Any]:
    """Pick the kh (mD.m) for one test row, in order of reliability.

    1. ``kh_reported`` (interpreted by pressure-transient analysis)
    2. ``k_reported * h_reported``
    3. Screening estimate from rate/pressure (oil only)

    Args:
        perf (dict): Perforation/DST row dictionary with optional test attributes.

    Returns:
        dict: Keys ``kh_dst`` (float or None) and ``kh_source`` (``'REPORTED'``, ``'K_TIMES_H'``,
        ``'PSS_OIL_SCREENING'``, or ``'NONE'``).
    """
    kh_rep = _num(perf.get("kh_reported"))
    if kh_rep is not None and kh_rep > 0:
        return {"kh_dst": kh_rep, "kh_source": "REPORTED"}
    k_rep, h_rep = _num(perf.get("k_reported")), _num(perf.get("h_reported"))
    if k_rep is not None and h_rep is not None and k_rep > 0 and h_rep > 0:
        return {"kh_dst": k_rep * h_rep, "kh_source": "K_X_H"}

    fluid = str(perf.get("fluid_type") or "OIL").strip().upper()
    if fluid in ("", "OIL", "UNASSIGNED"):
        vals = {
            k: _num(perf.get(k))
            for k in ("q_oil", "pwf", "p_avg", "viscosity", "fvf", "rw", "re")
        }
        if all(v is not None for v in vals.values()):
            skin = _num(perf.get("skin")) or 0.0
            kh = estimate_kh_oil_pss(skin=skin, **vals)  # type: ignore[arg-type]
            if kh is not None:
                return {"kh_dst": kh, "kh_source": "ESTIMATED"}
    return {"kh_dst": None, "kh_source": None}


def _median_depth_step(depth: np.ndarray) -> float:
    finite_depth = depth[np.isfinite(depth)]
    steps = np.diff(finite_depth)
    steps = steps[steps > 0]
    return float(np.median(steps)) if steps.size else 0.0


def _build_tvd_profile(
    depth: np.ndarray,
    tvd: Optional[np.ndarray],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return strictly increasing ``(d_unique, tvd_unique, cos_inc)`` or None if TVD is unusable."""
    if tvd is None:
        return None
    tvd_arr = np.asarray(tvd, dtype=float)
    if tvd_arr.shape != depth.shape:
        return None
    ok = np.isfinite(depth) & np.isfinite(tvd_arr)
    if int(ok.sum()) < 2:
        return None
    order = np.argsort(depth[ok], kind="mergesort")
    d_ok = depth[ok][order]
    z_ok = tvd_arr[ok][order]
    d_u, uniq_idx = np.unique(d_ok, return_index=True)
    if d_u.size < 2:
        return None
    z_u = z_ok[uniq_idx]
    cos_inc = np.clip(np.abs(np.gradient(z_u, d_u)), 0.0, 1.0)
    return d_u, z_u, cos_inc


def _interval_tvt(
    top: float,
    bottom: float,
    tvd_profile: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    if tvd_profile is None:
        return bottom - top
    d_u, z_u, _ = tvd_profile
    return float(abs(np.interp(bottom, d_u, z_u) - np.interp(top, d_u, z_u)))


def interval_kh_log(
    depth: np.ndarray,
    perm: np.ndarray,
    top: float,
    bottom: float,
    net_mask: Optional[np.ndarray] = None,
    tvd: Optional[np.ndarray] = None,
    kr_curve: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Sum k*dz (mD.m) over [top, bottom] using TVD step when ``tvd`` is provided (else MD).

    When ``kr_curve`` (relative permeability ``k_ro(Sw)`` or ``k_rg(Sw)`` in ``[0, 1]``) is
    supplied, computes effective in-situ flow capacity ``sum(k_abs * kr(Sw) * dz)`` to match
    physical DST effective permeability ``(kh)_DST``.
    """
    depth = np.asarray(depth, dtype=float)
    perm = np.asarray(perm, dtype=float)
    t, b = _normalize_interval(top, bottom)
    in_zone = np.isfinite(depth) & (depth >= t) & (depth <= b)
    step = _median_depth_step(depth)
    valid = in_zone & np.isfinite(perm) & (perm >= 0)
    gross_samples = int(valid.sum())

    kr_arr: Optional[np.ndarray] = None
    if kr_curve is not None:
        kr_cand = np.asarray(kr_curve, dtype=float)
        if kr_cand.shape == perm.shape:
            kr_arr = np.where(np.isfinite(kr_cand), np.clip(kr_cand, 0.0, 1.0), 1.0)

    eff_perm = perm * kr_arr if kr_arr is not None else perm

    tvd_profile = _build_tvd_profile(depth, tvd)
    use_tvd = False
    dz = np.full(len(depth), step, dtype=float)
    if tvd_profile is not None and gross_samples > 0:
        d_u, _, cos_inc = tvd_profile
        tvd_arr = np.asarray(tvd, dtype=float)
        md_span = b - t
        tvt_span = _interval_tvt(t, b, tvd_profile)
        if np.isfinite(tvd_arr[valid]).all() and (
            md_span <= 0 or (tvt_span / md_span) > 0.05
        ):
            dz = step * np.interp(depth, d_u, cos_inc)
            use_tvd = True

    result: Dict[str, Any] = {
        "step": step,
        "thickness_basis": "TVD" if use_tvd else "MD",
        "kh_basis": "effective_kr" if kr_arr is not None else "absolute",
        "mean_kr_applied": float(np.mean(kr_arr[valid]))
        if (kr_arr is not None and gross_samples)
        else None,
        "gross_samples": gross_samples,
        "gross_thickness": float(dz[valid].sum()) if gross_samples else 0.0,
        "kh_log_gross": float(np.sum(eff_perm[valid] * dz[valid]))
        if gross_samples
        else None,
        "kh_log_abs_gross": float(np.sum(perm[valid] * dz[valid]))
        if gross_samples
        else None,
        "net_samples": 0,
        "net_thickness": 0.0,
        "kh_log_net": None,
        "kh_log_abs_net": None,
    }
    if net_mask is not None:
        net_valid = valid & np.asarray(net_mask, dtype=bool)
        n = int(net_valid.sum())
        result["net_samples"] = n
        result["net_thickness"] = float(dz[net_valid].sum()) if n else 0.0
        result["kh_log_net"] = (
            float(np.sum(eff_perm[net_valid] * dz[net_valid])) if n else None
        )
        result["kh_log_abs_net"] = (
            float(np.sum(perm[net_valid] * dz[net_valid])) if n else None
        )
    return result


def intervals_kh_log(
    depth: np.ndarray,
    perm: np.ndarray,
    intervals: Sequence[Tuple[float, float]],
    net_mask: Optional[np.ndarray] = None,
    tvd: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Sum k*dz (mD.m) across the union of one or more perforated intervals.

    Uses a boolean union mask so overlapping perforation rows never double-count
    depth samples, and excludes unperforated interbeds between selective perfs.
    When ``tvd`` is provided and valid across the perforated intervals (and not a
    strictly horizontal well), integrates using per-sample TVD thickness ``dz_tvd``;
    otherwise uses MD step. Also returns a per-interval breakdown in depth order.

    Args:
        depth (np.ndarray): Measured depth array [m].
        perm (np.ndarray): Permeability log array [mD].
        intervals (Sequence[tuple[float, float]]): Perforated ``(top, bottom)`` MD intervals [m].
        net_mask (np.ndarray, optional): Boolean net-reservoir/pay mask.
        tvd (np.ndarray, optional): True vertical depth array [m].

    Returns:
        dict: Combined union ``kh_log_gross``/``kh_log_net``, thicknesses, ``thickness_basis``,
        ``had_overlap`` flag, and depth-ordered ``sub_intervals`` breakdown.
    """
    depth = np.asarray(depth, dtype=float)
    perm = np.asarray(perm, dtype=float)
    norm_intervals = sorted(_normalize_interval(t, b) for t, b in intervals)
    merged, had_overlap = _merge_intervals(norm_intervals)
    step = _median_depth_step(depth)
    net_bool = np.asarray(net_mask, dtype=bool) if net_mask is not None else None

    finite_depth = np.isfinite(depth)
    valid_perm = np.isfinite(perm) & (perm >= 0)
    in_union = np.zeros(len(depth), dtype=bool)
    for t, b in norm_intervals:
        in_union |= finite_depth & (depth >= t) & (depth <= b)

    valid = in_union & valid_perm
    gross_samples = int(valid.sum())
    perforated_thickness_md = float(sum(b - t for t, b in merged))

    tvd_profile = _build_tvd_profile(depth, tvd)
    use_tvd = False
    horizontal_fallback = False
    dz = np.full(len(depth), step, dtype=float)
    perforated_thickness = perforated_thickness_md

    if tvd_profile is not None and gross_samples > 0:
        d_u, _, cos_inc = tvd_profile
        tvd_arr = np.asarray(tvd, dtype=float)
        if np.isfinite(tvd_arr[valid]).all():
            perforated_tvt = float(
                sum(_interval_tvt(t, b, tvd_profile) for t, b in merged)
            )
            if (
                perforated_thickness_md <= 0
                or (perforated_tvt / perforated_thickness_md) > 0.05
            ):
                dz = step * np.interp(depth, d_u, cos_inc)
                perforated_thickness = perforated_tvt
                use_tvd = True
            else:
                horizontal_fallback = True

    sub_intervals: List[Dict[str, Any]] = []
    for t, b in norm_intervals:
        in_sub = finite_depth & (depth >= t) & (depth <= b)
        sub_valid = in_sub & valid_perm
        sub_gross_n = int(sub_valid.sum())
        sub_md = b - t
        sub_thick = _interval_tvt(t, b, tvd_profile) if use_tvd else sub_md
        sub_entry: Dict[str, Any] = {
            "top": t,
            "bottom": b,
            "gross_thickness": sub_thick,
            "gross_thickness_md": sub_md,
            "gross_samples": sub_gross_n,
            "kh_log_gross": float(np.sum(perm[sub_valid] * dz[sub_valid]))
            if sub_gross_n
            else None,
            "net_samples": 0,
            "net_thickness": None,
            "kh_log_net": None,
        }
        if net_bool is not None:
            sub_net = sub_valid & net_bool
            sn = int(sub_net.sum())
            sub_entry["net_samples"] = sn
            sub_entry["net_thickness"] = float(dz[sub_net].sum()) if sn else 0.0
            sub_entry["kh_log_net"] = (
                float(np.sum(perm[sub_net] * dz[sub_net])) if sn else None
            )
        sub_intervals.append(sub_entry)

    result: Dict[str, Any] = {
        "step": step,
        "thickness_basis": "TVD" if use_tvd else "MD",
        "horizontal_fallback": horizontal_fallback,
        "gross_samples": gross_samples,
        "gross_thickness": float(dz[valid].sum()) if gross_samples else 0.0,
        "perforated_thickness": perforated_thickness,
        "perforated_thickness_md": perforated_thickness_md,
        "kh_log_gross": float(np.sum(perm[valid] * dz[valid]))
        if gross_samples
        else None,
        "net_samples": 0,
        "net_thickness": 0.0,
        "kh_log_net": None,
        "had_overlap": had_overlap,
        "sub_intervals": sub_intervals,
    }
    if net_bool is not None:
        net_valid = valid & net_bool
        n = int(net_valid.sum())
        result["net_samples"] = n
        result["net_thickness"] = float(dz[net_valid].sum()) if n else 0.0
        result["kh_log_net"] = (
            float(np.sum(perm[net_valid] * dz[net_valid])) if n else None
        )
    return result


def _merge_group_dst_fields(
    rows: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[str]]:
    """Reconcile test-level DST attributes across selective-perf rows in one group.

    Values may be provided on only one row (typically the first) or repeated across
    rows; identical repeats are accepted silently while conflicting non-null values
    emit a QC warning.
    """
    merged: Dict[str, Any] = {}
    conflicts: List[str] = []

    for f in DST_TEXT_FIELDS:
        vals = [v for v in (_clean_text(r.get(f)) for r in rows) if v is not None]
        if not vals:
            merged[f] = None
            continue
        unique_upper = {v.upper() for v in vals}
        if len(unique_upper) > 1:
            conflicts.append(f)
        if f == "test_quality":
            excl = next((v for v in vals if v.upper() in EXCLUDED_QUALITIES), None)
            merged[f] = excl if excl is not None else vals[0]
        else:
            merged[f] = vals[0]

    for f in DST_NUM_FIELDS:
        vals = [v for v in (_num(r.get(f)) for r in rows) if v is not None]
        if not vals:
            merged[f] = None
            continue
        first = vals[0]
        if any(not np.isclose(v, first, rtol=1e-4, atol=1e-6) for v in vals[1:]):
            conflicts.append(f)
        merged[f] = first

    return merged, conflicts


def group_perf_tests(
    perfs: Sequence[Dict[str, Any]],
    require_dst_data: bool = True,
) -> List[List[Dict[str, Any]]]:
    """Group perforation rows sharing the same non-empty ``name`` into logical DST tests.

    Unnamed rows are kept separate so unrelated intervals are never merged. When
    ``require_dst_data`` is True, groups with no numeric DST inputs on any row are
    omitted (plain completion perforations without well-test data).

    Args:
        perfs (Sequence[dict]): Perforation/DST row dictionaries.
        require_dst_data (bool, optional): Exclude groups lacking numeric DST inputs.
            Defaults to True.

    Returns:
        list[list[dict]]: Grouped perforation rows sorted by ``(top, bottom)`` within each test.
    """
    groups: List[List[Dict[str, Any]]] = []
    by_name: Dict[str, int] = {}

    for p in perfs or []:
        if not isinstance(p, dict):
            continue
        top = _num(p.get("top"))
        bottom = _num(p.get("bottom"))
        if top is None or bottom is None:
            continue
        norm_row = dict(p)
        t, b = _normalize_interval(top, bottom)
        norm_row["top"] = t
        norm_row["bottom"] = b
        key = _clean_text(p.get("name"))
        if key:
            idx = by_name.get(key)
            if idx is None:
                by_name[key] = len(groups)
                groups.append([norm_row])
            else:
                groups[idx].append(norm_row)
        else:
            groups.append([norm_row])

    out: List[List[Dict[str, Any]]] = []
    for grp in groups:
        grp.sort(key=lambda r: (float(r["top"]), float(r["bottom"])))
        if require_dst_data and not any(
            _num(r.get(f)) is not None for r in grp for f in DST_NUM_FIELDS
        ):
            continue
        out.append(grp)
    return out


def compare_test_group(
    group_rows: Sequence[Dict[str, Any]],
    depth: np.ndarray,
    perm: np.ndarray,
    net_mask: Optional[np.ndarray],
    use_net: bool = True,
    min_samples: int = 3,
    tvd: Optional[np.ndarray] = None,
    kr_curve: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compare one logical DST (single interval or commingled selective perfs) to log kh.

    Args:
        group_rows (Sequence[dict]): One or more perforation rows belonging to the same DST.
        depth (np.ndarray): Measured depth array [m].
        perm (np.ndarray): Permeability log array [mD].
        net_mask (np.ndarray or None): Boolean net-pay/reservoir mask.
        use_net (bool, optional): Prefer net ``kh`` when ``net_mask`` is supplied. Defaults to True.
        min_samples (int, optional): Minimum valid ``perm`` samples required for usability.
            Defaults to 3.
        tvd (np.ndarray, optional): True vertical depth array [m].

    Returns:
        dict: Comparison summary including ``kh_dst``, ``kh_log``, ``ratio``, ``log10_residual``,
        ``multiplier``, ``is_commingled``, per-interval ``kh_share``, ``usable``, and ``warnings``.
    """
    if not group_rows:
        raise ValueError("group_rows must contain at least one perforation interval")

    sorted_rows = sorted(
        group_rows,
        key=lambda r: _normalize_interval(float(r["top"]), float(r["bottom"])),
    )
    iv_pairs = [
        _normalize_interval(float(r["top"]), float(r["bottom"])) for r in sorted_rows
    ]
    env_top = min(t for t, _ in iv_pairs)
    env_bottom = max(b for _, b in iv_pairs)

    merged_fields, conflicts = _merge_group_dst_fields(sorted_rows)
    test_name = _clean_text(sorted_rows[0].get("name")) or sorted_rows[0].get("name")

    dst = resolve_dst_kh(merged_fields)
    eff_perm = perm
    if kr_curve is not None:
        kr_cand = np.asarray(kr_curve, dtype=float)
        if kr_cand.shape == np.asarray(perm).shape:
            eff_perm = np.asarray(perm, dtype=float) * np.where(
                np.isfinite(kr_cand), np.clip(kr_cand, 0.0, 1.0), 1.0
            )
    log = intervals_kh_log(depth, eff_perm, iv_pairs, net_mask, tvd=tvd)

    warnings: List[str] = []
    if conflicts:
        warnings.append(
            f"Conflicting DST inputs across intervals ({', '.join(conflicts)}); "
            "using first interval's values — rename intervals if tested separately"
        )
    if log["had_overlap"]:
        warnings.append("Overlapping perforation intervals were deduplicated in kh sum")
    if log.get("horizontal_fallback"):
        warnings.append(
            "Horizontal interval (TVT/MD <= 0.05); using MD length instead of TVD"
        )

    quality = str(merged_fields.get("test_quality") or "VALID").strip().upper()
    if quality in EXCLUDED_QUALITIES:
        warnings.append(f"Test quality is {quality}; excluded from calibration")
    if log["gross_samples"] < min_samples:
        warnings.append("Too few PERM samples in the test interval")
    if dst["kh_dst"] is None:
        warnings.append(
            "No kh available: provide kh, k and h, or oil rate with pwf, p_avg, viscosity, fvf, rw and re"
        )
    if dst["kh_source"] == "ESTIMATED":
        warnings.append(
            "kh is a screening estimate (skin and re assumed); low confidence"
        )
    fluid = str(merged_fields.get("fluid_type") or "").strip().upper()
    if fluid in ("GAS", "WATER") and dst["kh_source"] == "ESTIMATED":
        warnings.append("Screening estimate is oil only")

    kh_log = (
        log["kh_log_net"] if use_net and net_mask is not None else log["kh_log_gross"]
    )
    basis = "NET" if use_net and net_mask is not None else "GROSS"
    if use_net and net_mask is not None and log["kh_log_net"] is None:
        warnings.append("No net samples in the interval; fell back to gross")
        kh_log, basis = log["kh_log_gross"], "GROSS"

    ratio = resid = mult = None
    if dst["kh_dst"] and kh_log and kh_log > 0:
        ratio = dst["kh_dst"] / kh_log
        resid = float(np.log10(ratio))
        mult = ratio
        if abs(resid) > 0.5:
            warnings.append(
                "kh differs from the log estimate by more than half a log cycle"
            )
        if kr_curve is None and ratio < 0.7:
            warnings.append(
                f"DST/log kh ratio is {ratio:.2f} without relative permeability kr(Sw) coupling; "
                "DST measures effective flow capacity (k_abs * kr(Sw) * h) rather than absolute k_abs."
            )

    gross_t = float(log["perforated_thickness"])
    gross_t_md = float(log["perforated_thickness_md"])
    net_t = log["net_thickness"] if net_mask is not None else None
    tvd_md_ratio = (gross_t / gross_t_md) if gross_t_md > 0 else None

    intervals_out: List[Dict[str, Any]] = []
    for sub in log["sub_intervals"]:
        sub_kh = sub["kh_log_net"] if basis == "NET" else sub["kh_log_gross"]
        if kh_log is not None and kh_log > 0:
            sub_share: Optional[float] = (
                float(sub_kh / kh_log) if sub_kh is not None else 0.0
            )
        else:
            sub_share = None
        intervals_out.append(
            {
                "top": sub["top"],
                "bottom": sub["bottom"],
                "gross_thickness": sub["gross_thickness"],
                "gross_thickness_md": sub["gross_thickness_md"],
                "net_thickness": sub["net_thickness"],
                "kh_log": sub_kh,
                "kh_log_gross": sub["kh_log_gross"],
                "kh_log_net": sub["kh_log_net"],
                "kh_share": sub_share,
            }
        )

    return {
        "name": test_name,
        "top": env_top,
        "bottom": env_bottom,
        "interval_count": len(iv_pairs),
        "is_commingled": len(iv_pairs) > 1,
        "envelope_thickness": env_bottom - env_top,
        "thickness_basis": log["thickness_basis"],
        "tvd_md_ratio": tvd_md_ratio,
        "intervals": intervals_out,
        "test_type": merged_fields.get("test_type"),
        "test_date": merged_fields.get("test_date"),
        "test_quality": quality,
        "fluid_type": merged_fields.get("fluid_type"),
        "kh_dst": dst["kh_dst"],
        "kh_source": dst["kh_source"],
        "kh_log": kh_log,
        "kh_log_gross": log["kh_log_gross"],
        "kh_log_net": log["kh_log_net"],
        "basis": basis,
        "gross_thickness": gross_t,
        "gross_thickness_md": gross_t_md,
        "net_thickness": net_t,
        "ntg": (net_t / gross_t) if (net_t is not None and gross_t > 0) else None,
        "ratio": ratio,
        "log10_residual": resid,
        "multiplier": mult,
        "usable": bool(
            mult is not None
            and quality not in EXCLUDED_QUALITIES
            and log["gross_samples"] >= min_samples
        ),
        "warnings": warnings,
    }


def compare_test(
    perf: Dict[str, Any],
    depth: np.ndarray,
    perm: np.ndarray,
    net_mask: Optional[np.ndarray],
    use_net: bool = True,
    min_samples: int = 3,
    tvd: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compare one DST/perf row to the log kh over its interval.

    Args:
        perf (dict): Single perforation/DST row dictionary.
        depth (np.ndarray): Measured depth array [m].
        perm (np.ndarray): Permeability log array [mD].
        net_mask (np.ndarray or None): Boolean net mask.
        use_net (bool, optional): Prefer net ``kh`` when available. Defaults to True.
        min_samples (int, optional): Minimum valid samples required. Defaults to 3.
        tvd (np.ndarray, optional): True vertical depth array [m].

    Returns:
        dict: Single-test comparison result from :func:`compare_test_group`.
    """
    return compare_test_group(
        [perf],
        depth,
        perm,
        net_mask,
        use_net=use_net,
        min_samples=min_samples,
        tvd=tvd,
    )


def compare_tests(
    perfs: Sequence[Dict[str, Any]],
    depth: np.ndarray,
    perm: np.ndarray,
    net_mask: Optional[np.ndarray],
    use_net: bool = True,
    min_samples: int = 3,
    require_dst_data: bool = True,
    tvd: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Group selective-perf rows sharing a test name and compare each DST to log kh.

    Args:
        perfs (Sequence[dict]): Perforation/DST row dictionaries.
        depth (np.ndarray): Measured depth array [m].
        perm (np.ndarray): Permeability log array [mD].
        net_mask (np.ndarray or None): Boolean net mask.
        use_net (bool, optional): Prefer net ``kh`` when available. Defaults to True.
        min_samples (int, optional): Minimum valid samples required. Defaults to 3.
        require_dst_data (bool, optional): Skip plain perforations without DST inputs.
            Defaults to True.
        tvd (np.ndarray, optional): True vertical depth array [m].

    Returns:
        list[dict]: Per-DST comparison summaries from :func:`compare_test_group`.
    """
    groups = group_perf_tests(perfs, require_dst_data=require_dst_data)
    return [
        compare_test_group(
            grp,
            depth,
            perm,
            net_mask,
            use_net=use_net,
            min_samples=min_samples,
            tvd=tvd,
        )
        for grp in groups
    ]


def build_net_mask(
    df: pd.DataFrame,
    phie_min: Optional[float],
    vsh_max: Optional[float],
    sw_max: Optional[float],
    phi_cols: Sequence[str] = ("PHIE", "PHIT"),
    sw_cols: Sequence[str] = ("SWT", "SWE", "SW"),
) -> Optional[np.ndarray]:
    """Net flag from available porosity, Vshale and Sw curves; None if no cutoff is applicable.

    Args:
        df (pd.DataFrame): Well log DataFrame.
        phie_min (float or None): Minimum porosity cutoff [fraction].
        vsh_max (float or None): Maximum shale volume cutoff [fraction].
        sw_max (float or None): Maximum water saturation cutoff [fraction].
        phi_cols (Sequence[str], optional): Candidate porosity column names in priority order.
        sw_cols (Sequence[str], optional): Candidate saturation column names in priority order.

    Returns:
        np.ndarray or None: Boolean net mask, or None when no cutoff matched available curves.
    """
    mask = np.ones(len(df), dtype=bool)
    used = False

    def col(*names: str) -> Optional[np.ndarray]:
        for n in names:
            if n in df.columns:
                s = pd.to_numeric(df[n], errors="coerce").to_numpy(dtype=float)
                if np.isfinite(s).any():
                    return s
        return None

    if phie_min is not None:
        phi = col(*phi_cols)
        if phi is not None:
            mask &= np.isfinite(phi) & (phi >= phie_min)
            used = True
    if vsh_max is not None:
        vsh = col("VSHALE", "VCLAY")
        if vsh is not None:
            mask &= np.isfinite(vsh) & (vsh <= vsh_max)
            used = True
    if sw_max is not None:
        sw = col(*sw_cols)
        if sw is not None:
            mask &= np.isfinite(sw) & (sw <= sw_max)
            used = True
    return mask if used else None
