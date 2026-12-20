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
    kr_curve: Optional[np.ndarray] = None,
    badhole_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Sum k*dz (mD.m) across the union of one or more perforated intervals.

    Uses a boolean union mask so overlapping perforation rows never double-count
    depth samples, and excludes unperforated interbeds between selective perfs.
    When ``tvd`` is provided and valid across the perforated intervals (and not a
    strictly horizontal well), integrates using per-sample TVD thickness ``dz_tvd``;
    otherwise uses MD step. When ``kr_curve`` is provided, computes both effective
    ``sum(k_abs * kr(Sw) * dz)`` and absolute ``sum(k_abs * dz)`` capacities.

    References:
        - Craft, B. C. & Hawkins, M. F. (1991). *Applied Petroleum Reservoir Engineering* (2nd ed.).
        - Earlougher, R. C. Jr. (1977). *Advances in Well Test Analysis*. SPE Monograph Vol. 5.

    Assumptions:
        - Depth and TVD arrays are in meters [m]; permeability is in millidarcies [mD].
        - Relative permeability ``kr_curve`` is dimensionless in ``[0, 1]`` for the flowing phase.
        - Missing/null permeability samples are never interpolated across depth gaps.

    Args:
        depth (np.ndarray): Measured depth array [m].
        perm (np.ndarray): Permeability log array [mD].
        intervals (Sequence[tuple[float, float]]): Perforated ``(top, bottom)`` MD intervals [m].
        net_mask (np.ndarray, optional): Boolean net-reservoir/pay mask.
        tvd (np.ndarray, optional): True vertical depth array [m].
        kr_curve (np.ndarray, optional): Phase relative permeability curve in ``[0, 1]``.
        badhole_mask (np.ndarray, optional): Boolean bad-hole / washout mask (True = bad hole).

    Returns:
        dict: Combined union ``kh_log_gross``/``kh_log_net`` (effective when ``kr_curve`` given),
        ``kh_log_abs_gross``/``kh_log_abs_net``, thicknesses, ``thickness_basis``,
        ``perm_coverage_pct``, ``badhole_pct``, ``had_overlap`` flag, and depth-ordered
        ``sub_intervals`` breakdown.
    """
    depth = np.asarray(depth, dtype=float)
    perm = np.asarray(perm, dtype=float)
    norm_intervals = sorted(_normalize_interval(t, b) for t, b in intervals)
    merged, had_overlap = _merge_intervals(norm_intervals)
    step = _median_depth_step(depth)
    net_bool = np.asarray(net_mask, dtype=bool) if net_mask is not None else None
    bh_bool = (
        np.asarray(badhole_mask, dtype=bool)
        if badhole_mask is not None and len(badhole_mask) == len(depth)
        else None
    )

    kr_arr: Optional[np.ndarray] = None
    if kr_curve is not None:
        kr_cand = np.asarray(kr_curve, dtype=float)
        if kr_cand.shape == perm.shape and np.isfinite(kr_cand).any():
            kr_arr = np.where(np.isfinite(kr_cand), np.clip(kr_cand, 0.0, 1.0), 1.0)
    eff_perm = perm * kr_arr if kr_arr is not None else perm

    finite_depth = np.isfinite(depth)
    valid_perm = np.isfinite(perm) & (perm >= 0)
    in_union = np.zeros(len(depth), dtype=bool)
    for t, b in norm_intervals:
        in_union |= finite_depth & (depth >= t) & (depth <= b)

    union_samples = int(in_union.sum())
    valid = in_union & valid_perm
    gross_samples = int(valid.sum())
    perm_coverage_pct = (
        float(100.0 * gross_samples / union_samples) if union_samples > 0 else None
    )
    badhole_pct = (
        float(100.0 * int((in_union & bh_bool).sum()) / union_samples)
        if (bh_bool is not None and union_samples > 0)
        else None
    )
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
            "kh_log_gross": float(np.sum(eff_perm[sub_valid] * dz[sub_valid]))
            if sub_gross_n
            else None,
            "kh_log_abs_gross": float(np.sum(perm[sub_valid] * dz[sub_valid]))
            if sub_gross_n
            else None,
            "net_samples": 0,
            "net_thickness": None,
            "kh_log_net": None,
            "kh_log_abs_net": None,
        }
        if net_bool is not None:
            sub_net = sub_valid & net_bool
            sn = int(sub_net.sum())
            sub_entry["net_samples"] = sn
            sub_entry["net_thickness"] = float(dz[sub_net].sum()) if sn else 0.0
            sub_entry["kh_log_net"] = (
                float(np.sum(eff_perm[sub_net] * dz[sub_net])) if sn else None
            )
            sub_entry["kh_log_abs_net"] = (
                float(np.sum(perm[sub_net] * dz[sub_net])) if sn else None
            )
        sub_intervals.append(sub_entry)

    result: Dict[str, Any] = {
        "step": step,
        "thickness_basis": "TVD" if use_tvd else "MD",
        "kh_basis": "effective_kr" if kr_arr is not None else "absolute",
        "mean_kr_applied": float(np.mean(kr_arr[valid]))
        if (kr_arr is not None and gross_samples)
        else None,
        "horizontal_fallback": horizontal_fallback,
        "union_samples": union_samples,
        "gross_samples": gross_samples,
        "perm_coverage_pct": perm_coverage_pct,
        "badhole_pct": badhole_pct,
        "gross_thickness": float(dz[valid].sum()) if gross_samples else 0.0,
        "perforated_thickness": perforated_thickness,
        "perforated_thickness_md": perforated_thickness_md,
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
        "had_overlap": had_overlap,
        "sub_intervals": sub_intervals,
    }
    if net_bool is not None:
        net_valid = valid & net_bool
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
    kr_source: Optional[str] = None,
    badhole_mask: Optional[np.ndarray] = None,
    sw_curve: Optional[np.ndarray] = None,
    core_basis: Optional[str] = None,
    v_lam_mean: Optional[float] = None,
    zone_thickness: Optional[float] = None,
    core_to_log_ratio: Optional[float] = None,
    mdt_to_log_ratio: Optional[float] = None,
) -> Dict[str, Any]:
    """Compare one logical DST (single interval or commingled selective perfs) to log kh.

    References:
        - Craft, B. C. & Hawkins, M. F. (1991). *Applied Petroleum Reservoir Engineering* (2nd ed.).
        - Earlougher, R. C. Jr. (1977). *Advances in Well Test Analysis*. SPE Monograph Vol. 5.
        - API RP 40 (1998). *Recommended Practices for Core Analysis*.

    Assumptions:
        - Depth/TVD in meters [m]; permeability in [mD]; ``kh`` in [mD.m].
        - When ``kr_curve`` is omitted, ``kh_log`` represents absolute capacity
          ``sum(k_abs * dz)`` whereas DST/PTA measures effective flow capacity.

    Args:
        group_rows (Sequence[dict]): One or more perforation rows belonging to the same DST.
        depth (np.ndarray): Measured depth array [m].
        perm (np.ndarray): Permeability log array [mD].
        net_mask (np.ndarray or None): Boolean net-pay/reservoir mask.
        use_net (bool, optional): Prefer net ``kh`` when ``net_mask`` is supplied. Defaults to True.
        min_samples (int, optional): Minimum valid ``perm`` samples required for usability.
            Defaults to 3.
        tvd (np.ndarray, optional): True vertical depth array [m].
        kr_curve (np.ndarray, optional): Flowing-phase relative permeability curve in ``[0, 1]``.
        kr_source (str, optional): Provenance label for ``kr_curve`` (e.g. ``'LOG_CURVE'``,
            ``'COREY_ESTIMATED'``, or ``'NONE'``).
        badhole_mask (np.ndarray, optional): Boolean bad-hole / washout mask.
        sw_curve (np.ndarray, optional): Water saturation curve [v/v] for diagnostic notes.
        core_basis (str, optional): Underlying core permeability basis (e.g. ``'AMBIENT_AIR'``,
            ``'NOBP_KLINKENBERG'``).
        v_lam_mean (float, optional): Mean laminar shale fraction in the interval [v/v].
        zone_thickness (float, optional): Parent reservoir zone thickness [m] for partial-penetration QC.
        core_to_log_ratio (float, optional): Scale-ladder ``kh_Core / kh_Log`` ratio over cored span.
        mdt_to_log_ratio (float, optional): Scale-ladder ``kh_MDT / kh_Log`` ratio over zone.

    Returns:
        dict: Comparison summary including ``kh_dst``, ``kh_log``, ``kh_log_abs``, ``ratio``,
        ``log10_residual``, ``multiplier``, ``is_commingled``, per-interval ``kh_share``,
        ``confidence``, ``diagnosis``, ``quality_notes``, ``usable``, and ``warnings``.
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
    log = intervals_kh_log(
        depth,
        perm,
        iv_pairs,
        net_mask,
        tvd=tvd,
        kr_curve=kr_curve,
        badhole_mask=badhole_mask,
    )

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
    kh_log_abs = (
        log["kh_log_abs_net"]
        if use_net and net_mask is not None
        else log["kh_log_abs_gross"]
    )
    basis = "NET" if use_net and net_mask is not None else "GROSS"
    if use_net and net_mask is not None and log["kh_log_net"] is None:
        warnings.append("No net samples in the interval; fell back to gross")
        kh_log, kh_log_abs, basis = (
            log["kh_log_gross"],
            log["kh_log_abs_gross"],
            "GROSS",
        )

    ratio = resid = mult = ratio_abs = ratio_gross = ratio_net = None
    if dst["kh_dst"] and kh_log and kh_log > 0:
        ratio = dst["kh_dst"] / kh_log
        resid = float(np.log10(ratio))
        mult = ratio
        if abs(resid) > 0.5:
            warnings.append(
                "kh differs from the log estimate by more than half a log cycle"
            )
        if log["kh_basis"] == "absolute" and ratio < 0.7:
            warnings.append(
                f"DST/log kh ratio is {ratio:.2f} without relative permeability kr(Sw) coupling; "
                "DST measures effective flow capacity (k_abs * kr(Sw) * h) rather than absolute k_abs."
            )
    if dst["kh_dst"] and kh_log_abs and kh_log_abs > 0:
        ratio_abs = dst["kh_dst"] / kh_log_abs
    if dst["kh_dst"] and log["kh_log_gross"] and log["kh_log_gross"] > 0:
        ratio_gross = dst["kh_dst"] / log["kh_log_gross"]
    if dst["kh_dst"] and log["kh_log_net"] and log["kh_log_net"] > 0:
        ratio_net = dst["kh_dst"] / log["kh_log_net"]

    dst_to_core_ratio: Optional[float] = None
    if ratio is not None and core_to_log_ratio is not None and core_to_log_ratio > 1e-6:
        dst_to_core_ratio = round(float(ratio / core_to_log_ratio), 3)

    gross_t = float(log["perforated_thickness"])
    gross_t_md = float(log["perforated_thickness_md"])
    net_t = log["net_thickness"] if net_mask is not None else None
    tvd_md_ratio = (gross_t / gross_t_md) if gross_t_md > 0 else None

    # Mean water saturation inside tested intervals (for kr(Sw) diagnostic context)
    mean_sw: Optional[float] = None
    if sw_curve is not None:
        sw_arr = np.asarray(sw_curve, dtype=float)
        if sw_arr.shape == np.asarray(depth).shape:
            d_arr = np.asarray(depth, dtype=float)
            in_u = np.zeros(len(d_arr), dtype=bool)
            for t, b in iv_pairs:
                in_u |= np.isfinite(d_arr) & (d_arr >= t) & (d_arr <= b)
            sw_ok = in_u & np.isfinite(sw_arr) & (sw_arr >= 0.0) & (sw_arr <= 1.0)
            if sw_ok.any():
                mean_sw = float(np.mean(sw_arr[sw_ok]))

    # Multiphase flow indicators from already-stored rate fields
    q_oil = _num(merged_fields.get("q_oil"))
    q_gas = _num(merged_fields.get("q_gas"))
    q_water = _num(merged_fields.get("q_water"))
    water_cut_frac: Optional[float] = None
    if q_water is not None and q_water >= 0:
        q_liq = (q_oil if (q_oil is not None and q_oil > 0) else 0.0) + q_water
        if q_liq > 0:
            water_cut_frac = float(q_water / q_liq)
    gor_scf_stb: Optional[float] = None
    if q_gas is not None and q_gas >= 0 and q_oil is not None and q_oil > 0:
        # q_gas in Mscf/d, q_oil in stb/d -> scf/stb
        gor_scf_stb = float((q_gas * 1000.0) / q_oil)
    n_flowing_phases = sum(
        1 for q in (q_oil, q_gas, q_water) if q is not None and q > 0
    )
    is_multiphase = bool(
        n_flowing_phases >= 2 or (water_cut_frac is not None and water_cut_frac > 0.05)
    )

    partial_penetration_ratio: Optional[float] = None
    if zone_thickness is not None and zone_thickness > 0 and gross_t > 0:
        partial_penetration_ratio = float(min(gross_t / zone_thickness, 1.0))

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

    dominant_share = max(
        (iv["kh_share"] for iv in intervals_out if iv["kh_share"] is not None),
        default=None,
    )

    usable = bool(
        mult is not None
        and quality not in EXCLUDED_QUALITIES
        and log["gross_samples"] >= min_samples
    )

    qa = assess_kh_comparison_quality(
        kh_dst=dst["kh_dst"],
        kh_source=dst["kh_source"],
        kh_log=kh_log,
        ratio=ratio,
        kh_basis=log["kh_basis"],
        kr_source=kr_source
        or ("LOG_CURVE" if log["kh_basis"] == "effective_kr" else "NONE"),
        mean_kr_applied=log["mean_kr_applied"],
        thickness_basis=log["thickness_basis"],
        horizontal_fallback=bool(log.get("horizontal_fallback")),
        test_quality=quality,
        fluid_type=merged_fields.get("fluid_type"),
        h_reported=_num(merged_fields.get("h_reported")),
        gross_thickness=gross_t,
        net_thickness=net_t,
        perm_coverage_pct=log["perm_coverage_pct"],
        badhole_pct=log["badhole_pct"],
        is_commingled=len(iv_pairs) > 1,
        dominant_share=dominant_share,
        is_multiphase=is_multiphase,
        water_cut_frac=water_cut_frac,
        mean_sw=mean_sw,
        partial_penetration_ratio=partial_penetration_ratio,
        core_basis=core_basis,
        v_lam_mean=v_lam_mean,
        core_to_log_ratio=core_to_log_ratio,
        mdt_to_log_ratio=mdt_to_log_ratio,
        dst_to_core_ratio=dst_to_core_ratio,
        kh_log_gross=log["kh_log_gross"],
        kh_log_net=log["kh_log_net"],
        basis=basis,
        usable=usable,
    )

    return {
        "name": test_name,
        "top": env_top,
        "bottom": env_bottom,
        "interval_count": len(iv_pairs),
        "is_commingled": len(iv_pairs) > 1,
        "dominant_kh_share": dominant_share,
        "envelope_thickness": env_bottom - env_top,
        "thickness_basis": log["thickness_basis"],
        "kh_basis": log["kh_basis"],
        "kr_source": kr_source
        or ("LOG_CURVE" if log["kh_basis"] == "effective_kr" else "NONE"),
        "mean_kr_applied": log["mean_kr_applied"],
        "tvd_md_ratio": tvd_md_ratio,
        "intervals": intervals_out,
        "test_type": merged_fields.get("test_type"),
        "test_date": merged_fields.get("test_date"),
        "test_quality": quality,
        "fluid_type": merged_fields.get("fluid_type"),
        "q_oil": q_oil,
        "q_gas": q_gas,
        "q_water": q_water,
        "water_cut_frac": water_cut_frac,
        "gor_scf_stb": gor_scf_stb,
        "is_multiphase": is_multiphase,
        "skin": _num(merged_fields.get("skin")),
        "h_reported": _num(merged_fields.get("h_reported")),
        "mean_sw": mean_sw,
        "perm_coverage_pct": log["perm_coverage_pct"],
        "badhole_pct": log["badhole_pct"],
        "partial_penetration_ratio": partial_penetration_ratio,
        "kh_dst": dst["kh_dst"],
        "kh_source": dst["kh_source"],
        "kh_log": kh_log,
        "kh_log_abs": kh_log_abs,
        "kh_log_gross": log["kh_log_gross"],
        "kh_log_net": log["kh_log_net"],
        "basis": basis,
        "gross_thickness": gross_t,
        "gross_thickness_md": gross_t_md,
        "net_thickness": net_t,
        "ntg": (net_t / gross_t) if (net_t is not None and gross_t > 0) else None,
        "ratio": ratio,
        "ratio_abs": ratio_abs,
        "ratio_gross": ratio_gross,
        "ratio_net": ratio_net,
        "dst_to_core_ratio": dst_to_core_ratio,
        "log10_residual": resid,
        "multiplier": mult,
        "usable": usable,
        "confidence": qa["confidence"],
        "confidence_reasons": qa["confidence_reasons"],
        "diagnosis": qa["diagnosis"],
        "quality_notes": qa["quality_notes"],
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


# ---------------------------------------------------------------------------
# Relative-permeability coupling, comparison-quality notes & multi-well parity
# ---------------------------------------------------------------------------


def resolve_phase_kr_curve(
    df: pd.DataFrame,
    fluid_type: Optional[str] = None,
    *,
    sw_cols: Sequence[str] = ("SWT", "SWE", "SW"),
    corey_params: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[np.ndarray], str]:
    """Resolve a flowing-phase relative permeability curve ``kr(Sw)`` in ``[0, 1]``.

    Priority:
    1. Explicit log curve on ``df`` matching ``fluid_type`` (``KRO``/``KROW`` for oil,
       ``KRG`` for gas, ``KRW`` for water).
    2. Corey (1954) relative permeability evaluated from ``SWT``/``SWE``/``SW`` using
       ``corey_params`` (when supplied) or documented screening endpoints
       (``swirr=0.15``, ``sor=0.20``, ``kro_max=0.90``, ``krg_max=0.85``,
       ``krw_max=0.30``, ``no=2.5``, ``ng=2.5``, ``nw=3.0``).

    References:
        - Corey, A. T. (1954). The interrelation between gas and oil relative
          permeabilities. *Producers Monthly*, 19(1), 38-41.

    Assumptions:
        - Water saturation curves are in fractional units ``[0, 1]`` (``v/v``).
        - Two-phase Corey screening curves assume drainage/imbibition endpoints uniform
          across the tested interval when no rock-type-specific SCAL curve is saved.

    Args:
        df (pd.DataFrame): Well log DataFrame.
        fluid_type (str, optional): Flowing fluid (``'OIL'``, ``'GAS'``, ``'WATER'``).
            Defaults to ``'OIL'`` when omitted.
        sw_cols (Sequence[str], optional): Candidate water saturation columns.
        corey_params (dict, optional): Optional Corey endpoint/exponent overrides.

    Returns:
        tuple[np.ndarray or None, str]: ``(kr_curve, kr_source)`` where ``kr_source`` is
        ``'LOG_CURVE'``, ``'COREY_SCAL'``, ``'COREY_SCREENING'``, or ``'NONE'``.
    """
    fluid = str(fluid_type or "OIL").strip().upper()
    if fluid in ("GAS", "CONDENSATE", "GAS_CONDENSATE"):
        cand_cols: Tuple[str, ...] = ("KRG", "KRG_EFF", "K_RG")
        phase = "GAS"
    elif fluid in ("WATER", "BRINE"):
        cand_cols = ("KRW", "KRW_EFF", "K_RW")
        phase = "WATER"
    else:
        cand_cols = ("KRO", "KROW", "KRO_EFF", "K_RO")
        phase = "OIL"

    for col in cand_cols:
        if col in df.columns:
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(arr).any():
                return np.clip(arr, 0.0, 1.0), "LOG_CURVE"

    # Fallback: evaluate Corey relative permeability from Sw curve
    sw: Optional[np.ndarray] = None
    for scol in sw_cols:
        if scol in df.columns:
            arr = pd.to_numeric(df[scol], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(arr).any():
                sw = arr
                break
    if sw is None:
        return None, "NONE"

    # Normalize % Sw to v/v if needed
    finite_sw = sw[np.isfinite(sw)]
    if finite_sw.size and float(np.nanmedian(finite_sw)) > 1.0:
        sw = sw / 100.0
    sw = np.clip(sw, 0.0, 1.0)

    params = corey_params or {}
    has_custom = bool(corey_params)
    swirr = float(params.get("swirr", 0.15))
    # Use log SWIRR if available and no explicit override was provided
    if "swirr" not in params and "SWIRR" in df.columns:
        swirr_arr = pd.to_numeric(df["SWIRR"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(swirr_arr).any():
            swirr_use: Any = np.clip(
                np.where(np.isfinite(swirr_arr), swirr_arr, swirr), 0.0, 0.85
            )
        else:
            swirr_use = swirr
    else:
        swirr_use = swirr

    if phase == "GAS":
        sgr = float(params.get("sgr", params.get("sgc", 0.15)))
        krg_max = float(params.get("krg_max", 0.85))
        ng = float(params.get("ng", 2.5))
        denom = np.maximum(1.0 - swirr_use - sgr, 1e-6)
        sg_eff = np.clip((1.0 - sw - sgr) / denom, 0.0, 1.0)
        kr = krg_max * np.power(sg_eff, ng)
    elif phase == "WATER":
        sor = float(params.get("sor", 0.20))
        krw_max = float(params.get("krw_max", 0.30))
        nw = float(params.get("nw", 3.0))
        denom = np.maximum(1.0 - swirr_use - sor, 1e-6)
        sw_eff = np.clip((sw - swirr_use) / denom, 0.0, 1.0)
        kr = krw_max * np.power(sw_eff, nw)
    else:
        sor = float(params.get("sor", 0.20))
        kro_max = float(params.get("kro_max", 0.90))
        no = float(params.get("no", 2.5))
        denom = np.maximum(1.0 - swirr_use - sor, 1e-6)
        so_eff = np.clip((1.0 - sw - sor) / denom, 0.0, 1.0)
        kr = kro_max * np.power(so_eff, no)

    kr = np.where(np.isfinite(sw), np.clip(kr, 0.0, 1.0), np.nan)
    return kr, ("COREY_SCAL" if has_custom else "COREY_SCREENING")


def assess_kh_comparison_quality(
    *,
    kh_dst: Optional[float],
    kh_source: Optional[str],
    kh_log: Optional[float],
    ratio: Optional[float],
    kh_basis: str,
    kr_source: str,
    mean_kr_applied: Optional[float],
    thickness_basis: str,
    horizontal_fallback: bool,
    test_quality: str,
    fluid_type: Optional[str],
    h_reported: Optional[float],
    gross_thickness: float,
    net_thickness: Optional[float],
    perm_coverage_pct: Optional[float],
    badhole_pct: Optional[float],
    is_commingled: bool,
    dominant_share: Optional[float],
    is_multiphase: bool,
    water_cut_frac: Optional[float],
    mean_sw: Optional[float],
    partial_penetration_ratio: Optional[float],
    core_basis: Optional[str],
    v_lam_mean: Optional[float],
    core_to_log_ratio: Optional[float],
    mdt_to_log_ratio: Optional[float],
    usable: bool,
    dst_to_core_ratio: Optional[float] = None,
    kh_log_gross: Optional[float] = None,
    kh_log_net: Optional[float] = None,
    basis: str = "NET",
) -> Dict[str, Any]:
    """Grade comparison quality, emit structured petrophysical notes, and classify diagnosis.

    References:
        - Earlougher, R. C. Jr. (1977). *Advances in Well Test Analysis*. SPE Monograph Vol. 5.
        - API RP 40 (1998). *Recommended Practices for Core Analysis*.
        - Thomas, E. C. & Stieber, S. J. (1975). The distribution of shale in sandstones
          and its effect upon porosity. *SPWLA 16th Annual Logging Symposium*.

    Assumptions:
        - Consistency band is ``0.5x <= kh_DST / kh_Log <= 2.0x`` (``|log10(ratio)| <= 0.30``),
          an established industry heuristic for log-vs-PTA flow-capacity reconciliation.
        - Confidence tiering distinguishes interpretation provenance, physical basis parity
          (effective vs. absolute), trajectory/thickness validity, and log coverage.

    Returns:
        dict: Keys ``confidence`` (``'HIGH'``/``'MEDIUM'``/``'LOW'``/``'EXCLUDED'``),
        ``confidence_reasons``, ``diagnosis``, and ``quality_notes``.
    """
    notes: List[Dict[str, Any]] = []
    reasons: List[str] = []

    def _add(
        code: str,
        category: str,
        severity: str,
        title: str,
        detail: str,
        remediation: str,
    ) -> None:
        notes.append(
            {
                "code": code,
                "category": category,
                "severity": severity,
                "title": title,
                "detail": detail,
                "remediation": remediation,
            }
        )

    # 1. Permeability basis: absolute vs effective kr(Sw)
    if kh_basis == "absolute":
        sw_hint = (
            f" (interval mean Sw = {mean_sw:.2f} v/v)"
            if mean_sw is not None and np.isfinite(mean_sw)
            else ""
        )
        sev = (
            "warning"
            if (
                (ratio is not None and ratio < 0.7)
                or (mean_sw is not None and mean_sw > 0.35)
                or is_multiphase
            )
            else "info"
        )
        _add(
            "ABS_VS_EFF_PERM",
            "permeability_basis",
            sev,
            "Absolute k_abs vs. Effective k_eff Basis",
            f"Log kh is integrated from absolute permeability (sum k_abs*dz){sw_hint}, "
            "whereas DST/PTA measures effective in-situ flow capacity (k_abs*kr(Sw)*h). "
            "Expect kh_DST / kh_Log < 1.0x in transition zones or where kr < 1.",
            "Enable SCAL / Corey kr(Sw) coupling to compare on an effective-permeability basis.",
        )
        if sev == "warning":
            reasons.append("absolute k_abs vs effective DST without kr(Sw)")
    else:
        kr_txt = (
            f"mean kr = {mean_kr_applied:.2f}"
            if mean_kr_applied is not None
            else "kr applied"
        )
        _add(
            "EFF_KR_COUPLED",
            "permeability_basis",
            "info",
            f"Effective kh Coupled ({kr_source})",
            f"Log kh is scaled by flowing-phase relative permeability ({kr_txt}, source={kr_source}) "
            "to match effective DST flow capacity.",
            "Verify SCAL endpoints (Swirr, Sor, kr_max) match the reservoir rock type."
            if kr_source == "COREY_SCREENING"
            else "SCAL/log kr curve applied.",
        )
        if kr_source == "COREY_SCREENING":
            reasons.append("screening Corey kr(Sw) endpoints assumed")

    # 2. Test provenance
    if kh_source == "ESTIMATED":
        _add(
            "PSS_SCREENING_ESTIMATE",
            "test_provenance",
            "warning",
            "Screening PSS Rate Estimate (Not PTA)",
            "kh_DST is estimated from stabilised oil rate using pseudo-steady-state radial inflow "
            "with assumed skin and drainage radius re; far less reliable than pressure-transient buildup.",
            "Replace with interpreted PTA kh_reported from buildup/drawdown analysis when available.",
        )
        reasons.append("PSS rate screening estimate (skin/re assumed)")
    elif kh_source == "K_X_H":
        _add(
            "K_TIMES_H_SOURCE",
            "test_provenance",
            "info",
            "Derived from Reported k * h",
            "kh_DST was computed as k_reported * h_reported; accuracy depends on whether the test "
            "analyst used net pay, gross perforated, or full-sand thickness.",
            "Confirm h_reported matches the log thickness basis (net vs gross).",
        )

    # 3. Multiphase flow
    if is_multiphase:
        wc_str = (
            f" (water cut = {100.0 * water_cut_frac:.0f}%)"
            if water_cut_frac is not None
            else ""
        )
        _add(
            "MULTIPHASE_FLOW",
            "fluid_regime",
            "warning",
            "Multiphase Flow During Test",
            f"Multiple flowing phases reported{wc_str}. Relative permeability lowers single-phase "
            "effective kh, and PTA may report total mobility (k/mu)_t rather than single-phase kh.",
            "Confirm whether kh_reported is phase-effective or total-mobility, and apply kr(Sw) coupling.",
        )
        reasons.append("multiphase flow")

    # 4. Trajectory & thickness basis
    if thickness_basis == "MD":
        _add(
            "MD_THICKNESS_BASIS",
            "trajectory",
            "warning" if not horizontal_fallback else "info",
            "MD Thickness Used (No TVD Survey)"
            if not horizontal_fallback
            else "Horizontal Well MD Fallback",
            "Log kh is integrated over Measured Depth (MD) instead of True Vertical Depth (TVD). "
            "In deviated wells, MD overestimates kh_Log by 1/cos(inclination)."
            if not horizontal_fallback
            else "Horizontal interval (TVT/MD <= 0.05); MD length used as flow length.",
            "Load directional survey (TVD/TVDSS) so kh_Log integrates true vertical thickness.",
        )
        if not horizontal_fallback:
            reasons.append("MD fallback (no TVD)")

    if h_reported is not None and h_reported > 0:
        ref_h = (
            net_thickness
            if (net_thickness is not None and net_thickness > 0)
            else gross_thickness
        )
        if ref_h > 0:
            h_diff_pct = abs(h_reported - ref_h) / ref_h * 100.0
            if h_diff_pct > 25.0:
                _add(
                    "THICKNESS_MISMATCH",
                    "thickness",
                    "warning",
                    "Reported Test h Differs from Log h",
                    f"Reported h_reported ({h_reported:.1f} m) differs from log thickness "
                    f"({ref_h:.1f} m) by {h_diff_pct:.0f}%.",
                    "Check net pay cutoffs or confirm whether the test analyst used full-zone thickness.",
                )
                reasons.append("h_reported vs log h mismatch")

    # 5. Log coverage & bad-hole contamination
    if perm_coverage_pct is not None and perm_coverage_pct < 90.0:
        sev = "critical" if perm_coverage_pct < 60.0 else "warning"
        _add(
            "LOW_PERM_COVERAGE",
            "log_quality",
            sev,
            f"Incomplete PERM Log Coverage ({perm_coverage_pct:.0f}%)",
            f"Only {perm_coverage_pct:.0f}% of samples in the perforated interval have valid PERM. "
            "Null/unlogged gaps are not interpolated and therefore understate kh_Log.",
            "Inspect missing PERM samples / null gaps in the CPI before using this ratio for calibration.",
        )
        reasons.append(f"PERM coverage {perm_coverage_pct:.0f}%")

    if badhole_pct is not None and badhole_pct > 15.0:
        _add(
            "BADHOLE_INTERVAL",
            "log_quality",
            "warning",
            f"Bad-Hole / Washout in Test Interval ({badhole_pct:.0f}%)",
            f"{badhole_pct:.0f}% of the tested interval is flagged bad-hole; washout-biased density "
            "porosity can distort log PERM and kh_Log.",
            "Apply bad-hole RHOB reconstruction prior to permeability estimation.",
        )
        reasons.append(f"bad-hole {badhole_pct:.0f}%")

    # 6. Commingled attribution
    if is_commingled:
        dom_str = (
            f" (dominant interval = {100.0 * dominant_share:.0f}% of kh_Log)"
            if dominant_share is not None
            else ""
        )
        sev = "warning" if (dominant_share is None or dominant_share < 0.80) else "info"
        _add(
            "COMMINGLED_TEST",
            "attribution",
            sev,
            "Commingled Multi-Interval Test",
            f"DST spans multiple perforated intervals{dom_str}. Per-zone bias cannot be uniquely "
            "isolated unless one interval dominates flow capacity (> 80% kh_share).",
            "Exclude non-dominant commingled tests from per-zone multiplier averages or verify with PLT.",
        )
        if sev == "warning":
            reasons.append("commingled (no single dominant interval)")

    # 7. Partial penetration
    if partial_penetration_ratio is not None and partial_penetration_ratio < 0.50:
        _add(
            "PARTIAL_PENETRATION",
            "geometry",
            "info",
            f"Partial Penetration ({100.0 * partial_penetration_ratio:.0f}% of Zone)",
            f"Perforated thickness is {100.0 * partial_penetration_ratio:.0f}% of parent zone thickness. "
            "Spherical/hemispherical flow adds geometric skin and may sample beyond the perforated span "
            "if vertical communication (kv/kh) is high.",
            "Check vertical barriers (shales) and partial-penetration skin in the PTA interpretation.",
        )

    # 8. Core calibration basis & laminated thin-beds
    if core_basis and "AMBIENT" in core_basis.upper():
        _add(
            "AMBIENT_CORE_BASIS",
            "core_stress",
            "warning",
            "Log PERM Calibrated to Ambient Air Core",
            f"Core permeability basis is {core_basis}. Uncorrected ambient air plugs overpredict "
            "in-situ overburden Klinkenberg permeability (API RP 40), biasing kh_DST / kh_Log < 1x.",
            "Apply NOBP overburden and Klinkenberg slippage corrections to core plugs before recalibrating PERM.",
        )
        reasons.append("ambient air core basis")

    if v_lam_mean is not None and v_lam_mean >= 0.20:
        _add(
            "LAMINATED_THIN_BEDS",
            "heterogeneity",
            "info",
            f"Laminated / Thin-Bed Interval (V_lam = {v_lam_mean:.2f} v/v)",
            "In laminated sand-shale sequences, horizontal flow averages arithmetically across sand "
            "laminae while conventional bulk-log PERM can underpredict kh_Log.",
            "Consider Thomas-Stieber sand-fraction permeability reconstruction to improve kh_Log.",
        )

    # 9. Net cutoff masking check (when NET kh << GROSS kh)
    if (
        basis == "NET"
        and kh_log_net is not None
        and kh_log_gross is not None
        and kh_log_gross > 1e-6
        and (kh_log_net / kh_log_gross) < 0.25
    ):
        pct_net = 100.0 * kh_log_net / kh_log_gross
        _add(
            "CUTOFF_MASKING_KH",
            "thickness",
            "warning",
            f"Net Cutoffs Mask {100.0 - pct_net:.0f}% of Perforated kh_Log",
            f"kh_Log (Net) is only {pct_net:.0f}% of kh_Log (Gross). Because DSTs flow from "
            "the full open perforated interval, aggressive petrophysical cutoffs can artificially inflate DST/Log.",
            "Compare against kh_Log (Gross) or relax Phie/Vsh/Sw cutoffs for this interval.",
        )

    # 10. Core-DST conflict ("False Consistency") check
    core_dst_conflict = False
    if (
        ratio is not None
        and 0.5 <= ratio <= 2.0
        and core_to_log_ratio is not None
        and core_to_log_ratio > 0
        and (
            core_to_log_ratio < 0.25
            or core_to_log_ratio > 4.0
            or (
                dst_to_core_ratio is not None
                and (dst_to_core_ratio < 0.25 or dst_to_core_ratio > 4.0)
            )
        )
    ):
        core_dst_conflict = True
        dc_txt = (
            f" (DST/Core = {dst_to_core_ratio:.2f}x)"
            if dst_to_core_ratio is not None
            else ""
        )
        _add(
            "CORE_DST_CONFLICT",
            "scale_ladder",
            "warning",
            f"Core–DST Conflict / False Consistency{dc_txt}",
            f"DST/Log ({ratio:.2f}x) sits inside 0.5x–2.0x, but Core/Log is {core_to_log_ratio:.2f}x{dc_txt}. "
            "Log permeability may be hitting the right DST kh for the wrong reason (e.g., overpredicted matrix k compensating for fractures/super-k or core bias).",
            "Reconcile core-to-log permeability (Core Parity / Perm Transform) before relying on this DST/Log match.",
        )
        reasons.append("Core–DST scale conflict")

    # Confidence grade
    if (
        test_quality in EXCLUDED_QUALITIES
        or not usable
        or kh_dst is None
        or kh_log is None
    ):
        confidence = "EXCLUDED"
        if test_quality in EXCLUDED_QUALITIES:
            reasons.append(f"test_quality={test_quality}")
        elif kh_dst is None:
            reasons.append("no kh_DST available")
        elif kh_log is None or kh_log <= 0:
            reasons.append("no valid kh_Log")
    else:
        critical_count = sum(1 for n in notes if n["severity"] == "critical")
        low_triggers = (
            kh_source == "ESTIMATED"
            or critical_count > 0
            or (is_commingled and (dominant_share is None or dominant_share < 0.80))
        )
        med_triggers = (
            kh_source == "K_X_H"
            or is_multiphase
            or core_dst_conflict
            or (thickness_basis == "MD" and not horizontal_fallback)
            or (perm_coverage_pct is not None and perm_coverage_pct < 90.0)
            or (badhole_pct is not None and badhole_pct > 15.0)
            or (kh_basis == "absolute" and ratio is not None and ratio < 0.7)
            or kr_source == "COREY_SCREENING"
        )
        if low_triggers:
            confidence = "LOW"
        elif med_triggers:
            confidence = "MEDIUM"
        else:
            confidence = "HIGH"

    # Scale-ladder diagnosis
    if test_quality in EXCLUDED_QUALITIES:
        diagnosis = "EXCLUDED"
    elif kh_dst is None or kh_log is None or ratio is None:
        diagnosis = "NO_TEST_KH"
    elif kh_source == "ESTIMATED":
        diagnosis = "LOW_CONFIDENCE_SCREENING"
    elif core_dst_conflict:
        diagnosis = "CORE_DST_CONFLICT"
    elif 0.5 <= ratio <= 2.0:
        diagnosis = "CONSISTENT"
    elif ratio > 2.0:
        # Use scale ladder: if core also >> log, it's a log model underprediction;
        # if core ~ log, it's macro-scale (fractures / vugs / super-k / thin-bed k_h).
        if core_to_log_ratio is not None and core_to_log_ratio > 2.0:
            diagnosis = "MODEL_UNDERPREDICT"
        else:
            diagnosis = "FRACTURE_OR_SUPERK"
    else:
        # ratio < 0.5
        if core_to_log_ratio is not None and core_to_log_ratio < 0.5:
            diagnosis = "MODEL_OVERPREDICT"
        else:
            diagnosis = "DAMAGE_OR_KR_BIAS"

    return {
        "confidence": confidence,
        "confidence_reasons": reasons,
        "diagnosis": diagnosis,
        "quality_notes": notes,
    }


def _summarize_kh_ratios(
    rows: Sequence[Dict[str, Any]],
    *,
    exclude_low_confidence: bool = True,
) -> Dict[str, Any]:
    """Compute geometric mean ratio, factor error, and band compliance for a test group."""
    n_total = len(rows)
    usable_rows = [
        r
        for r in rows
        if r.get("usable") and r.get("ratio") is not None and r["ratio"] > 0
    ]
    n_usable = len(usable_rows)
    n_excluded = sum(1 for r in rows if r.get("confidence") == "EXCLUDED")
    high_med_rows = [
        r for r in usable_rows if r.get("confidence") in ("HIGH", "MEDIUM")
    ]
    n_high_med = len(high_med_rows)

    stat_rows = (
        high_med_rows if (exclude_low_confidence and high_med_rows) else usable_rows
    )
    used_low_fallback = bool(
        exclude_low_confidence and not high_med_rows and usable_rows
    )

    if not stat_rows:
        return {
            "n_tests_total": n_total,
            "n_tests_usable": n_usable,
            "n_tests_high_med": n_high_med,
            "n_tests_in_stats": 0,
            "n_tests_excluded": n_excluded,
            "used_low_confidence_fallback": False,
            "geom_mean_ratio": None,
            "median_ratio": None,
            "min_ratio": None,
            "max_ratio": None,
            "log10_bias": None,
            "log10_rmse": None,
            "factor_error": None,
            "pct_within_2x": None,
            "pct_within_half_dec": None,
            "recommended_multiplier": None,
            "multiplier_confidence": "NONE",
        }

    ratios = np.asarray([float(r["ratio"]) for r in stat_rows], dtype=float)
    log_r = np.log10(ratios)
    log_bias = float(np.mean(log_r))
    log_rmse = float(np.sqrt(np.mean(log_r**2)))
    gm_ratio = float(10.0**log_bias)
    factor_err = float(10.0**log_rmse)
    within_2x = float(100.0 * np.mean((ratios >= 0.5) & (ratios <= 2.0)))
    within_half_dec = float(100.0 * np.mean(np.abs(log_r) <= 0.5))

    if used_low_fallback:
        mult_conf = "LOW"
    elif n_high_med >= 3 and all(
        r.get("confidence") == "HIGH" for r in high_med_rows[:3]
    ):
        mult_conf = "HIGH"
    elif n_high_med >= 1:
        mult_conf = "MEDIUM"
    else:
        mult_conf = "LOW"

    return {
        "n_tests_total": n_total,
        "n_tests_usable": n_usable,
        "n_tests_high_med": n_high_med,
        "n_tests_in_stats": len(stat_rows),
        "n_tests_excluded": n_excluded,
        "used_low_confidence_fallback": used_low_fallback,
        "geom_mean_ratio": round(gm_ratio, 3),
        "median_ratio": round(float(np.median(ratios)), 3),
        "min_ratio": round(float(np.min(ratios)), 3),
        "max_ratio": round(float(np.max(ratios)), 3),
        "log10_bias": round(log_bias, 3),
        "log10_rmse": round(log_rmse, 3),
        "factor_error": round(factor_err, 2),
        "pct_within_2x": round(within_2x, 1),
        "pct_within_half_dec": round(within_half_dec, 1),
        "recommended_multiplier": round(gm_ratio, 3),
        "multiplier_confidence": mult_conf,
    }


def _integrate_span_kh(
    depths: np.ndarray,
    k_vals: np.ndarray,
    tvd: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Integrate permeability-thickness (mD.m) over finite samples with gap capping."""
    valid = np.isfinite(depths) & np.isfinite(k_vals) & (k_vals > 0)
    if int(valid.sum()) < 2:
        return None
    d_v = depths[valid]
    k_v = k_vals[valid]
    order = np.argsort(d_v, kind="mergesort")
    d_v, k_v = d_v[order], k_v[order]
    z_v = (
        tvd[valid][order]
        if (
            tvd is not None
            and len(tvd) == len(depths)
            and np.isfinite(tvd[valid]).all()
        )
        else d_v
    )
    dz = np.abs(np.diff(z_v))
    pos_dz = dz[dz > 0]
    med_step = float(np.median(pos_dz)) if pos_dz.size else 0.0
    if med_step <= 0:
        return None
    # Cap step thickness <= 1.5 * median_step so gaps are never integrated across
    capped = np.where(dz > 0, np.minimum(dz, 1.5 * med_step), med_step)
    h = np.empty_like(z_v)
    h[0] = capped[0]
    h[1:] = capped
    return float(np.sum(k_v * h))


def evaluate_multi_well_kh_parity(
    well_inputs: Sequence[Dict[str, Any]],
    *,
    use_net: bool = True,
    use_tvd: bool = True,
    phie_min: Optional[float] = 0.05,
    vsh_max: Optional[float] = 0.50,
    sw_max: Optional[float] = None,
    apply_kr: bool = False,
    corey_params: Optional[Dict[str, Any]] = None,
    perm_curve: Optional[str] = "AUTO",
    perm_curve_priority: Sequence[str] = (
        "PERM_TRANS",
        "PERM_TRANSFORM",
        "PERM",
        "KLOGH",
        "K",
    ),
    phi_cols: Sequence[str] = ("PHIE", "PHIT"),
    sw_cols: Sequence[str] = ("SWT", "SWE", "SW"),
    min_samples: int = 3,
    exclude_low_confidence_from_summary: bool = True,
) -> Dict[str, Any]:
    """Evaluate multi-well Static-Dynamic kh parity (Log vs. DST/PTA + Core/MDT ladder).

    Aggregates DST/well-test comparisons across all wells in a project, attaches
    per-test comparison-quality grades and structured physical notes, pairs each test
    with matching ``kh_Core / kh_Log`` and ``kh_MDT / kh_Log`` scale-ladder ratios
    where available, and computes field-wide and per-zone geometric mean multipliers.

    References:
        - Craft, B. C. & Hawkins, M. F. (1991). *Applied Petroleum Reservoir Engineering* (2nd ed.).
        - Earlougher, R. C. Jr. (1977). *Advances in Well Test Analysis*. SPE Monograph Vol. 5.
        - Corey, A. T. (1954). The interrelation between gas and oil relative permeabilities.
          *Producers Monthly*, 19(1), 38-41.
        - API RP 40 (1998). *Recommended Practices for Core Analysis*.

    Assumptions:
        - Depths/TVD are in meters [m], permeability in [mD], and ``kh`` in [mD.m].
        - Summary statistics use geometric mean of ``kh_DST / kh_Log`` (log-normal
          permeability distribution) and exclude ``LOW``/``EXCLUDED`` tests by default
          when higher-confidence tests exist.

    Args:
        well_inputs (Sequence[dict]): Per-well dicts containing ``well_name``, ``df``
            (pd.DataFrame), ``perfs`` (list[dict]), and optional ``pressure_tests``
            (pd.DataFrame), ``core_data`` (dict), ``core_basis`` (str).
        use_net (bool): Prefer net-pay ``kh_Log`` when cutoffs apply.
        use_tvd (bool): Use TVD thickness integration when ``TVD`` curve is available.
        phie_min (float, optional): Minimum porosity cutoff [v/v].
        vsh_max (float, optional): Maximum shale volume cutoff [v/v].
        sw_max (float, optional): Maximum water saturation cutoff [v/v].
        apply_kr (bool): Couple flowing-phase relative permeability ``kr(Sw)`` into ``kh_Log``.
        corey_params (dict, optional): Optional SCAL Corey endpoints/exponents.
        perm_curve_priority (Sequence[str]): Permeability column priority order.
        phi_cols (Sequence[str]): Porosity column priority order.
        sw_cols (Sequence[str]): Water saturation column priority order.
        min_samples (int): Minimum valid ``PERM`` samples for a test to be usable.
        exclude_low_confidence_from_summary (bool): Exclude ``LOW`` confidence tests from
            field/zone geometric mean multipliers when ``HIGH``/``MEDIUM`` tests exist.

    Returns:
        dict: Multi-well parity payload with ``tests``, ``zone_summaries``, ``field_summary``,
        ``field_quality_notes``, ``wells_evaluated``, ``wells_with_tests``, and ``config``.
    """
    all_tests: List[Dict[str, Any]] = []
    wells_evaluated: List[str] = []
    wells_with_tests: List[str] = []
    wells_perfs_no_kh: List[str] = []
    wells_no_perm: List[str] = []
    wells_untested: List[str] = []
    available_perm_curves_set: set[str] = set()
    requested_perm = str(perm_curve or "AUTO").strip().upper()
    candidate_priority: Sequence[str] = (
        perm_curve_priority if requested_perm in ("", "AUTO") else (requested_perm,)
    )

    for wi in well_inputs:
        well_name = str(wi.get("well_name") or "").strip()
        df = wi.get("df")
        perfs = wi.get("perfs") or []
        if not well_name or not isinstance(df, pd.DataFrame) or df.empty:
            continue
        if "DEPTH" not in df.columns:
            continue
        wells_evaluated.append(well_name)

        for cand in ("PERM_TRANS", "PERM_TRANSFORM", "PERM", "PERM_DST", "KLOGH", "K"):
            if (
                cand in df.columns
                and pd.to_numeric(df[cand], errors="coerce").notna().any()
            ):
                available_perm_curves_set.add(cand)

        groups = group_perf_tests(perfs, require_dst_data=True)
        all_perf_groups = group_perf_tests(perfs, require_dst_data=False)

        perm_col = next(
            (
                c
                for c in candidate_priority
                if c in df.columns
                and pd.to_numeric(df[c], errors="coerce").notna().any()
            ),
            None,
        )
        if perm_col is None:
            if groups:
                wells_no_perm.append(well_name)
            elif all_perf_groups:
                wells_perfs_no_kh.append(well_name)
            else:
                wells_untested.append(well_name)
            continue

        # Identify alternate permeability curve (PERM <-> PERM_TRANS) for before/after comparison
        alt_perm_col: Optional[str] = None
        if perm_col in ("PERM_TRANS", "PERM_TRANSFORM"):
            if (
                "PERM" in df.columns
                and pd.to_numeric(df["PERM"], errors="coerce").notna().any()
            ):
                alt_perm_col = "PERM"
        elif perm_col == "PERM":
            for cand in ("PERM_TRANS", "PERM_TRANSFORM"):
                if (
                    cand in df.columns
                    and pd.to_numeric(df[cand], errors="coerce").notna().any()
                ):
                    alt_perm_col = cand
                    break

        if not groups:
            if all_perf_groups:
                wells_perfs_no_kh.append(well_name)
            else:
                wells_untested.append(well_name)
            continue
        wells_with_tests.append(well_name)

        depth = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
        perm = pd.to_numeric(df[perm_col], errors="coerce").to_numpy(dtype=float)
        tvd = (
            pd.to_numeric(df["TVD"], errors="coerce").to_numpy(dtype=float)
            if use_tvd and "TVD" in df.columns and df["TVD"].notna().sum() >= 2
            else None
        )
        net_mask = (
            build_net_mask(
                df, phie_min, vsh_max, sw_max, phi_cols=phi_cols, sw_cols=sw_cols
            )
            if use_net
            else None
        )

        # Optional bad-hole mask
        badhole_mask: Optional[np.ndarray] = None
        for bh_col in ("BADHOLE_FLAG", "BAD_HOLE", "WASHOUT_FLAG"):
            if bh_col in df.columns:
                bh_vals = pd.to_numeric(df[bh_col], errors="coerce").to_numpy(
                    dtype=float
                )
                if np.isfinite(bh_vals).any():
                    badhole_mask = np.isfinite(bh_vals) & (bh_vals > 0)
                    break

        # Optional Sw curve & laminar shale volume for diagnostics
        sw_curve: Optional[np.ndarray] = None
        for scol in sw_cols:
            if scol in df.columns:
                s_arr = pd.to_numeric(df[scol], errors="coerce").to_numpy(dtype=float)
                if np.isfinite(s_arr).any():
                    sw_curve = s_arr
                    break

        v_lam_arr: Optional[np.ndarray] = None
        for vl_col in ("VSH_LAM", "VLAM", "V_LAM"):
            if vl_col in df.columns:
                vl_vals = pd.to_numeric(df[vl_col], errors="coerce").to_numpy(
                    dtype=float
                )
                if np.isfinite(vl_vals).any():
                    v_lam_arr = vl_vals
                    break

        zones_arr = (
            df["ZONES"].fillna("UNZONED").astype(str).to_numpy()
            if "ZONES" in df.columns and df["ZONES"].notna().any()
            else np.array(["ALL"] * len(df))
        )

        # Core permeability plugs (from CPERM curve or core_data)
        c_depths_l: List[float] = []
        c_perms_l: List[float] = []
        if "CPERM" in df.columns and df["CPERM"].notna().sum() >= 2:
            cm = df["CPERM"].notna()
            c_depths_l = pd.to_numeric(df.loc[cm, "DEPTH"], errors="coerce").tolist()
            c_perms_l = pd.to_numeric(df.loc[cm, "CPERM"], errors="coerce").tolist()
        elif isinstance(wi.get("core_data"), dict):
            for _, s_info in wi["core_data"].items():
                sd = _num(s_info.get("depth"))
                mdf = s_info.get("measurements")
                if sd is not None and isinstance(mdf, pd.DataFrame) and not mdf.empty:
                    pcol = "property" if "property" in mdf.columns else "property_name"
                    kr = mdf[
                        mdf[pcol].astype(str).str.upper().isin(["CPERM", "PERM", "K"])
                    ]
                    if not kr.empty:
                        kv = _num(kr["value"].iloc[0])
                        if kv is not None and kv > 0:
                            c_depths_l.append(sd)
                            c_perms_l.append(kv)
        c_depths = np.asarray(c_depths_l, dtype=float)
        c_perms = np.asarray(c_perms_l, dtype=float)

        # MDT permeability points
        mdt_df = wi.get("pressure_tests")
        has_mdt = (
            isinstance(mdt_df, pd.DataFrame)
            and not mdt_df.empty
            and "depth" in mdt_df.columns
            and "permeability" in mdt_df.columns
            and mdt_df["permeability"].notna().any()
        )

        core_basis = wi.get("core_basis")

        for grp_idx, grp in enumerate(groups):
            iv_pairs = [
                _normalize_interval(float(r["top"]), float(r["bottom"])) for r in grp
            ]
            env_top = min(t for t, _ in iv_pairs)
            env_bot = max(b for _, b in iv_pairs)
            merged_fields, _ = _merge_group_dst_fields(grp)

            # Determine dominant stratigraphic zone and depth-ordered zones spanned
            in_u = np.zeros(len(depth), dtype=bool)
            for t, b in iv_pairs:
                in_u |= np.isfinite(depth) & (depth >= t) & (depth <= b)
            z_in = zones_arr[in_u]
            d_in = depth[in_u]
            if z_in.size > 0:
                vals_z, counts_z = np.unique(z_in, return_counts=True)
                zone_name = str(vals_z[int(np.argmax(counts_z))])
                # Order distinct zones top-to-bottom by first appearance depth
                order_d = np.argsort(d_in, kind="mergesort")
                spans_zones: List[str] = []
                for zv in z_in[order_d]:
                    zs = str(zv).strip()
                    if zs and zs not in ("UNZONED", "ALL") and zs not in spans_zones:
                        spans_zones.append(zs)
            else:
                zone_name = "UNZONED"
                spans_zones = []

            if len(spans_zones) > 1:
                suffix = "Commingled" if len(iv_pairs) > 1 else "Multi-Zone"
                zone_display = f"{'–'.join(spans_zones)} ({suffix})"
            else:
                zone_display = zone_name

            # Parent zone thickness for partial-penetration QC
            zone_thickness: Optional[float] = None
            zm = zones_arr == zone_name
            if zone_name not in ("ALL", "UNZONED") and int(zm.sum()) >= 2:
                z_coord = (
                    tvd[zm]
                    if (tvd is not None and np.isfinite(tvd[zm]).all())
                    else depth[zm]
                )
                z_fin = z_coord[np.isfinite(z_coord)]
                if z_fin.size >= 2:
                    zone_thickness = float(np.max(z_fin) - np.min(z_fin))

            # Scale ladder: kh_Core / kh_Log over cored span overlapping test envelope
            kh_core: Optional[float] = None
            kh_log_cored: Optional[float] = None
            core_to_log_ratio: Optional[float] = None
            if c_depths.size >= 2:
                c_in = (c_depths >= env_top) & (c_depths <= env_bot)
                if int(c_in.sum()) >= 2:
                    cd_sub = c_depths[c_in]
                    ck_sub = c_perms[c_in]
                    kh_core = _integrate_span_kh(cd_sub, ck_sub)
                    log_c_mask = (
                        np.isfinite(depth)
                        & (depth >= float(np.min(cd_sub)))
                        & (depth <= float(np.max(cd_sub)))
                    )
                    kh_log_cored = _integrate_span_kh(
                        depth[log_c_mask],
                        perm[log_c_mask],
                        tvd[log_c_mask] if tvd is not None else None,
                    )
                    if (
                        kh_core is not None
                        and kh_log_cored is not None
                        and kh_log_cored > 1e-6
                    ):
                        core_to_log_ratio = round(float(kh_core / kh_log_cored), 3)

            # Scale ladder: kh_MDT / kh_Log over test envelope
            kh_mdt: Optional[float] = None
            mdt_to_log_ratio: Optional[float] = None
            if has_mdt and isinstance(mdt_df, pd.DataFrame):
                m_depths = pd.to_numeric(mdt_df["depth"], errors="coerce")
                m_sub = mdt_df[(m_depths >= env_top) & (m_depths <= env_bot)]
                m_k = pd.to_numeric(m_sub["permeability"], errors="coerce").dropna()
                m_k = m_k[m_k > 0]
                if not m_k.empty:
                    gm_k = float(np.exp(np.mean(np.log(m_k.to_numpy(dtype=float)))))
                    env_h = max(env_bot - env_top, 0.0)
                    kh_mdt = round(gm_k * env_h, 2)

            # Resolve optional kr_curve
            kr_curve: Optional[np.ndarray] = None
            kr_source = "NONE"
            if apply_kr:
                kr_curve, kr_source = resolve_phase_kr_curve(
                    df,
                    merged_fields.get("fluid_type"),
                    sw_cols=sw_cols,
                    corey_params=corey_params,
                )

            v_lam_mean: Optional[float] = None
            if v_lam_arr is not None and in_u.any():
                vl_sub = v_lam_arr[in_u]
                vl_sub = vl_sub[np.isfinite(vl_sub)]
                if vl_sub.size:
                    v_lam_mean = float(np.mean(vl_sub))

            res = compare_test_group(
                grp,
                depth,
                perm,
                net_mask,
                use_net=use_net,
                min_samples=min_samples,
                tvd=tvd,
                kr_curve=kr_curve,
                kr_source=kr_source,
                badhole_mask=badhole_mask,
                sw_curve=sw_curve,
                core_basis=core_basis,
                v_lam_mean=v_lam_mean,
                zone_thickness=zone_thickness,
                core_to_log_ratio=core_to_log_ratio,
                mdt_to_log_ratio=mdt_to_log_ratio,
            )

            # Finalize MDT ratio using compared kh_log
            if kh_mdt is not None and res["kh_log"] and res["kh_log"] > 1e-6:
                mdt_to_log_ratio = round(float(kh_mdt / res["kh_log"]), 3)

            # Optional alternate perm curve comparison (PERM vs PERM_TRANS)
            alt_kh_log: Optional[float] = None
            alt_ratio: Optional[float] = None
            if alt_perm_col is not None:
                alt_perm_arr = pd.to_numeric(
                    df[alt_perm_col], errors="coerce"
                ).to_numpy(dtype=float)
                alt_log = intervals_kh_log(
                    depth,
                    alt_perm_arr,
                    iv_pairs,
                    net_mask,
                    tvd=tvd,
                    kr_curve=kr_curve,
                )
                alt_kh_val = (
                    alt_log["kh_log_net"]
                    if (
                        use_net
                        and net_mask is not None
                        and alt_log["kh_log_net"] is not None
                    )
                    else alt_log["kh_log_gross"]
                )
                if alt_kh_val is not None and alt_kh_val > 1e-6:
                    alt_kh_log = round(float(alt_kh_val), 2)
                    if res["kh_dst"] is not None:
                        alt_ratio = round(float(res["kh_dst"] / alt_kh_val), 3)

            test_label = res["name"] or f"Test-{grp_idx + 1}"
            res["well_name"] = well_name
            res["perm_curve"] = perm_col
            res["alt_perm_curve"] = alt_perm_col
            res["alt_kh_log"] = alt_kh_log
            res["alt_ratio"] = alt_ratio
            res["zone"] = zone_name
            res["zone_display"] = zone_display
            res["zones_spanned"] = spans_zones
            res["test_key"] = (
                f"{well_name}::{test_label}::{res['top']:.2f}-{res['bottom']:.2f}"
            )
            res["kh_core"] = round(kh_core, 2) if kh_core is not None else None
            res["kh_log_cored"] = (
                round(kh_log_cored, 2) if kh_log_cored is not None else None
            )
            res["core_to_log_ratio"] = core_to_log_ratio
            res["kh_mdt"] = kh_mdt
            res["mdt_to_log_ratio"] = mdt_to_log_ratio
            all_tests.append(res)

    # Per-zone rollups
    zones_present = sorted({str(t["zone"]) for t in all_tests})
    zone_summaries: List[Dict[str, Any]] = []
    for z in zones_present:
        z_rows = [t for t in all_tests if str(t["zone"]) == z]
        z_stats = _summarize_kh_ratios(
            z_rows, exclude_low_confidence=exclude_low_confidence_from_summary
        )
        z_stats["zone"] = z
        z_stats["wells"] = sorted({str(t["well_name"]) for t in z_rows})
        zone_summaries.append(z_stats)

    field_summary = _summarize_kh_ratios(
        all_tests, exclude_low_confidence=exclude_low_confidence_from_summary
    )
    field_summary_all = _summarize_kh_ratios(all_tests, exclude_low_confidence=False)

    # Field-level systemic quality notes
    field_quality_notes: List[Dict[str, Any]] = []
    if all_tests:
        # Auto-flag error cancellation: GM looks consistent (0.5-2x) while Factor Error > 3x
        gm_v = field_summary.get("geom_mean_ratio")
        fe_v = field_summary.get("factor_error")
        if gm_v is not None and fe_v is not None and 0.5 <= gm_v <= 2.0 and fe_v > 3.0:
            field_quality_notes.append(
                {
                    "code": "FIELD_ERROR_CANCELLATION",
                    "severity": "warning",
                    "title": f"Error Cancellation Masked by Field GM ({gm_v:.2f}× vs. {fe_v:.1f}× Factor Error)",
                    "detail": (
                        f"Field geometric mean ({gm_v:.2f}×) sits inside 0.5×–2.0× only because "
                        f"opposite-signed well/zone biases cancel out (Factor Error = {fe_v:.2f}×). "
                        "Do not apply a single field-wide multiplier."
                    ),
                    "remediation": "Inspect per-zone multipliers and individual test outliers on the scale-ladder strip.",
                }
            )

        n_abs = sum(1 for t in all_tests if t.get("kh_basis") == "absolute")
        n_est = sum(1 for t in all_tests if t.get("kh_source") == "ESTIMATED")
        n_md = sum(1 for t in all_tests if t.get("thickness_basis") == "MD")
        n_mp = sum(1 for t in all_tests if t.get("is_multiphase"))
        n_comm = sum(1 for t in all_tests if t.get("is_commingled"))
        n_low_cov = sum(
            1
            for t in all_tests
            if t.get("perm_coverage_pct") is not None and t["perm_coverage_pct"] < 90.0
        )

        if n_abs == len(all_tests):
            field_quality_notes.append(
                {
                    "code": "FIELD_ABS_ONLY",
                    "severity": "warning"
                    if (
                        field_summary["geom_mean_ratio"] is not None
                        and field_summary["geom_mean_ratio"] < 0.7
                    )
                    else "info",
                    "title": "All Comparisons on Absolute k_abs Basis",
                    "detail": (
                        f"All {n_abs} test(s) compare effective DST kh against absolute log kh "
                        "(kr(Sw) coupling is off)."
                    ),
                    "remediation": "Toggle 'Couple kr(Sw)' to evaluate effective flow capacity (k_abs * kr * h).",
                }
            )
        if n_est > 0:
            field_quality_notes.append(
                {
                    "code": "FIELD_ESTIMATED_TESTS",
                    "severity": "warning",
                    "title": f"{n_est}/{len(all_tests)} Tests Use PSS Rate Screening",
                    "detail": "PSS screening estimates assume skin and drainage radius re; excluded from summary multiplier when PTA tests exist.",
                    "remediation": "Enter interpreted PTA kh_reported values in Ancillary > Perfs where available.",
                }
            )
        if n_md > 0:
            field_quality_notes.append(
                {
                    "code": "FIELD_MD_FALLBACK",
                    "severity": "warning",
                    "title": f"{n_md}/{len(all_tests)} Tests Integrated on MD (No TVD)",
                    "detail": "Missing TVD survey overstates kh_Log by 1/cos(inclination) in deviated wells.",
                    "remediation": "Import directional surveys to compute TVD/TVDSS.",
                }
            )
        if n_mp > 0:
            field_quality_notes.append(
                {
                    "code": "FIELD_MULTIPHASE",
                    "severity": "warning",
                    "title": f"{n_mp}/{len(all_tests)} Multiphase Flow Tests",
                    "detail": "Tests with water cut or mixed oil/gas flow are affected by relative permeability and total-mobility interpretation.",
                    "remediation": "Verify phase-effective vs. total-mobility kh_reported and apply kr(Sw) coupling.",
                }
            )
        if n_comm > 0:
            field_quality_notes.append(
                {
                    "code": "FIELD_COMMINGLED",
                    "severity": "info",
                    "title": f"{n_comm}/{len(all_tests)} Commingled Multi-Interval Tests",
                    "detail": "Commingled tests cannot isolate single-zone bias unless one interval accounts for >80% of kh_Log.",
                    "remediation": "Review per-interval kh_share breakdown or verify with production logs (PLT).",
                }
            )
        if n_low_cov > 0:
            field_quality_notes.append(
                {
                    "code": "FIELD_LOW_COVERAGE",
                    "severity": "warning",
                    "title": f"{n_low_cov}/{len(all_tests)} Tests Have <90% PERM Coverage",
                    "detail": "Missing/null PERM samples inside perforated intervals understate kh_Log.",
                    "remediation": "Check log gaps and bad-hole intervals in the affected wells.",
                }
            )

    return {
        "tests": all_tests,
        "zone_summaries": zone_summaries,
        "field_summary": field_summary,
        "field_summary_all": field_summary_all,
        "field_quality_notes": field_quality_notes,
        "wells_evaluated": wells_evaluated,
        "wells_with_tests": wells_with_tests,
        "well_attrition": {
            "n_evaluated": len(wells_evaluated),
            "n_with_tests": len(wells_with_tests),
            "n_perfs_no_kh": len(wells_perfs_no_kh),
            "n_no_perm": len(wells_no_perm),
            "n_untested": len(wells_untested),
            "wells_perfs_no_kh": wells_perfs_no_kh,
            "wells_no_perm": wells_no_perm,
            "wells_untested": wells_untested,
        },
        "zones": zones_present,
        "available_perm_curves": sorted(available_perm_curves_set),
        "config": {
            "perm_curve": requested_perm or "AUTO",
            "use_net": use_net,
            "use_tvd": use_tvd,
            "phie_min": phie_min,
            "vsh_max": vsh_max,
            "sw_max": sw_max,
            "apply_kr": apply_kr,
            "exclude_low_confidence_from_summary": exclude_low_confidence_from_summary,
        },
    }
