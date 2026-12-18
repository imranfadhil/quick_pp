"""Petrophysical missing-data imputation for wireline well logs.

Follows industry petrophysical data-lineage and physical-coupling standards:

* **Eligible default targets:** Continuous bulk formation logs with causal
  rock-physics coupling (``GR``, ``RHOB``, ``NPHI``, ``DTC``, ``DTS``), plus
  conditional opt-in targets (``RT``, ``PEF``) carrying explicit petrophysical
  caveats.
* **Strictly excluded as targets:** Borehole/tool QC diagnostics (``CALI``,
  ``BS``, ``DRHO``), spectral gamma-ray components (``POTA``, ``THOR``,
  ``URAN``), ``SP``, shallow/flushed-zone resistivities (``RXO``, ``RS``,
  ``RM``), discrete flags, core plugs, and derived petrophysical curves.
* **Non-destructive lineage:** Outputs are always stored as ``*_IMP`` paired
  with ``*_IMP_FLAG`` provenance (and diagnostic out-of-fold ``*_IMP_SYN``
  during preview/QC). Raw curves are never altered.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Industry-standard curve eligibility, physical bounds & QC thresholds
# ---------------------------------------------------------------------------

CORE_IMPUTATION_TARGETS: Tuple[str, ...] = ("GR", "RHOB", "NPHI", "DTC", "DTS")
CONDITIONAL_IMPUTATION_TARGETS: Tuple[str, ...] = ("RT", "PEF")
ALL_ELIGIBLE_IMPUTATION_TARGETS: Tuple[str, ...] = (
    CORE_IMPUTATION_TARGETS + CONDITIONAL_IMPUTATION_TARGETS
)

IMPUTATION_PREDICTOR_POOL: Tuple[str, ...] = (
    "GR",
    "CGR",
    "RHOB",
    "NPHI",
    "DTC",
    "DTS",
    "PEF",
    "RT",
)

RESISTIVITY_MNEMONICS: frozenset[str] = frozenset(
    {
        "RT",
        "RD",
        "RDEP",
        "LLD",
        "ILD",
        "RESD",
        "AT90",
        "HDRS",
        "RXO",
        "RM",
        "RS",
        "MSFL",
        "MLL",
        "SFLU",
        "RLLD",
        "RTRUE",
        "RT_HRLT",
    }
)

# Physical clipping bounds applied to imputed samples (raw domain).
IMPUTATION_PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "GR": (0.0, 400.0),
    "CGR": (0.0, 400.0),
    "RHOB": (1.65, 2.98),
    "NPHI": (-0.05, 0.60),
    "DTC": (35.0, 220.0),
    "DTS": (55.0, 450.0),
    "PEF": (0.5, 12.0),
    "RT": (0.05, 1e5),
}

# (warn_threshold, fail_threshold) for boundary step |edge_delta|.
# For resistivity curves, evaluated in log10(ohm.m) decades.
IMPUTATION_EDGE_THRESHOLDS: Dict[str, Tuple[float, float]] = {
    "RHOB": (0.05, 0.10),
    "NPHI": (0.04, 0.08),
    "GR": (15.0, 30.0),
    "DTC": (8.0, 15.0),
    "DTS": (15.0, 30.0),
    "PEF": (0.6, 1.2),
    "RT": (0.30, 0.60),
}

DEFAULT_MAX_ANCHOR_SHIFT: Dict[str, float] = {
    "RHOB": 0.18,
    "NPHI": 0.10,
    "GR": 35.0,
    "DTC": 20.0,
    "DTS": 35.0,
    "PEF": 1.5,
}


def get_physical_bounds(curve: str) -> Optional[Tuple[float, float]]:
    """Return physical clipping bounds ``(lo, hi)`` for a canonical curve."""
    up = curve.strip().upper()
    if up in IMPUTATION_PHYSICAL_BOUNDS:
        return IMPUTATION_PHYSICAL_BOUNDS[up]
    if up in RESISTIVITY_MNEMONICS:
        return (0.05, 1e5)
    return None


def grade_edge_step(curve: str, max_edge_step: Optional[float]) -> str:
    """Return ``'ok'``, ``'warn'``, or ``'fail'`` for a curve boundary step."""
    if max_edge_step is None or not np.isfinite(max_edge_step):
        return "ok"
    up = curve.strip().upper()
    warn_thr, fail_thr = IMPUTATION_EDGE_THRESHOLDS.get(up, (np.inf, np.inf))
    val = abs(float(max_edge_step))
    if val >= fail_thr:
        return "fail"
    if val >= warn_thr:
        return "warn"
    return "ok"


def classify_curve_gaps(
    values: np.ndarray,
    depths: np.ndarray,
    *,
    gap_scope: str = "internal_only",
    max_gap_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Identify contiguous NaN runs along depth and decide which are eligible to fill.

    Parameters
    ----------
    values : np.ndarray
        Curve samples in arbitrary depth order (will be analyzed in sorted depth order).
    depths : np.ndarray
        Depth array (meters) aligned to ``values``.
    gap_scope : {'internal_only', 'include_tails', 'full_synthesis', 'all'}
        - ``'internal_only'``: Only gaps bounded by observed samples above AND below.
        - ``'include_tails'`` / ``'all'``: Internal gaps plus unlogged top/bottom tails
          (requires at least one observed sample in the well unless ``'full_synthesis'``).
        - ``'full_synthesis'``: Also permits filling a 100%-missing curve in a well
          (e.g., offset-well transfer in multi-well pooled mode).
    max_gap_m : float, optional
        Maximum physical gap thickness (in depth units) eligible to fill. Gaps wider
        than ``max_gap_m`` are skipped (unless ``gap_scope == 'full_synthesis'`` and
        the curve is 100% missing).

    Returns
    -------
    dict
        Contains ``fillable_mask`` (original row order), ``gap_intervals``,
        ``internal_missing``, ``tail_missing``, ``skipped_tail``,
        ``skipped_max_gap``, ``total_missing``, and ``all_missing``.
    """
    vals = np.asarray(values, dtype=float).ravel()
    deps = np.asarray(depths, dtype=float).ravel()
    n = vals.size
    if n == 0:
        return {
            "fillable_mask": np.zeros(0, dtype=bool),
            "gap_intervals": [],
            "internal_missing": 0,
            "tail_missing": 0,
            "skipped_tail": 0,
            "skipped_max_gap": 0,
            "total_missing": 0,
            "all_missing": True,
        }

    order = np.argsort(deps, kind="stable")
    inv_order = np.argsort(order)
    v_ord = vals[order]
    d_ord = deps[order]

    obs = np.isfinite(v_ord)
    obs_idx = np.flatnonzero(obs)
    all_missing = obs_idx.size == 0
    first_obs = int(obs_idx[0]) if not all_missing else n
    last_obs = int(obs_idx[-1]) if not all_missing else -1

    # Estimate nominal step for single-sample gap thickness
    diffs = np.diff(d_ord)
    pos_diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    dz = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 0.1524

    scope = (gap_scope or "internal_only").strip().lower()
    fillable_ord = np.zeros(n, dtype=bool)
    gap_intervals: List[Dict[str, Any]] = []
    internal_missing = 0
    tail_missing = 0
    skipped_tail = 0
    skipped_max_gap = 0

    i = 0
    while i < n:
        if obs[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and not obs[j + 1]:
            j += 1
        count = j - i + 1
        top = float(d_ord[i])
        bottom = float(d_ord[j])
        # Span from upper shoulder to lower shoulder when available, else sample span
        if i > 0 and j < n - 1:
            span = max(float(d_ord[j + 1] - d_ord[i - 1]) - dz, dz * count)
        else:
            span = max(bottom - top + dz, dz)

        if all_missing:
            kind = "all_missing"
            tail_missing += count
        elif i < first_obs or j > last_obs:
            kind = "tail"
            tail_missing += count
        else:
            kind = "internal"
            internal_missing += count

        allowed_by_scope = (
            (kind == "internal")
            or (kind == "tail" and scope in {"include_tails", "all", "full_synthesis"})
            or (kind == "all_missing" and scope in {"all", "full_synthesis"})
        )
        allowed_by_len = True
        if (
            max_gap_m is not None
            and max_gap_m > 0
            and not (kind == "all_missing" and scope == "full_synthesis")
        ):
            allowed_by_len = span <= float(max_gap_m) + 1e-6

        fillable = bool(allowed_by_scope and allowed_by_len)
        skip_reason: Optional[str] = None
        if not allowed_by_scope:
            skipped_tail += count
            skip_reason = "tail_unlogged" if kind == "tail" else "all_missing"
        elif not allowed_by_len:
            skipped_max_gap += count
            skip_reason = "exceeds_max_gap"
        else:
            fillable_ord[i : j + 1] = True

        gap_intervals.append(
            {
                "top": round(top, 3),
                "bottom": round(bottom, 3),
                "length_m": round(float(span), 3),
                "count": int(count),
                "kind": kind,
                "fillable": fillable,
                "skip_reason": skip_reason,
            }
        )
        i = j + 1

    return {
        "fillable_mask": fillable_ord[inv_order],
        "gap_intervals": gap_intervals,
        "internal_missing": int(internal_missing),
        "tail_missing": int(tail_missing),
        "skipped_tail": int(skipped_tail),
        "skipped_max_gap": int(skipped_max_gap),
        "total_missing": int((~obs).sum()),
        "all_missing": bool(all_missing),
    }


def _lin_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    """Compute Lin's Concordance Correlation Coefficient."""
    if y_true.size < 3:
        return None
    mu_t = float(np.mean(y_true))
    mu_p = float(np.mean(y_pred))
    var_t = float(np.var(y_true))
    var_p = float(np.var(y_pred))
    denom = var_t + var_p + (mu_t - mu_p) ** 2
    if denom <= 1e-12:
        return None
    cov = float(np.mean((y_true - mu_t) * (y_pred - mu_p)))
    return float(2.0 * cov / denom)


def _compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, Any]:
    """Compute RMSE, MAE, Bias, R^2 and Lin's CCC on finite pairs."""
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    n_eval = int(valid.sum())
    if n_eval < 3:
        return {
            "n_eval": n_eval,
            "rmse": None,
            "mae": None,
            "bias": None,
            "r2": None,
            "ccc": None,
        }
    yt = y_true[valid]
    yp = y_pred[valid]
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - np.sum(err**2) / ss_tot) if ss_tot > 1e-12 else None
    ccc = _lin_ccc(yt, yp)
    return {
        "n_eval": n_eval,
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "bias": round(bias, 5),
        "r2": round(r2, 4) if r2 is not None else None,
        "ccc": round(ccc, 4) if ccc is not None else None,
    }


def _detect_hc_presence(dfs: Sequence[pd.DataFrame], fit_mask: np.ndarray) -> bool:
    """Detect whether hydrocarbon presence covers >15% of clean rows (RT-in-HC guard)."""
    hc_parts: List[np.ndarray] = []
    for df in dfs:
        n = len(df)
        hc = np.zeros(n, dtype=bool)
        found_explicit = False
        for col in ("HC_FLAG", "OIL_FLAG", "GAS_FLAG"):
            if col in df.columns:
                v = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy()
                if np.isfinite(v).any():
                    hc |= v >= 0.5
                    found_explicit = True
        if not found_explicit and "SWT" in df.columns:
            swt = pd.to_numeric(df["SWT"], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(swt).any():
                hc |= np.isfinite(swt) & (swt < 0.70)
                found_explicit = True
        if not found_explicit and "NPHI" in df.columns and "RHOB" in df.columns:
            # Sandstone-scale density-neutron gas crossover proxy
            nphi = pd.to_numeric(df["NPHI"], errors="coerce").to_numpy(dtype=float)
            rhob = pd.to_numeric(df["RHOB"], errors="coerce").to_numpy(dtype=float)
            dphi = (2.65 - rhob) / (2.65 - 1.0)
            crossover = np.isfinite(nphi) & np.isfinite(dphi) & ((dphi - nphi) > 0.06)
            hc |= crossover
        hc_parts.append(hc)
    if not hc_parts:
        return False
    hc_all = np.concatenate(hc_parts)
    if fit_mask.size != hc_all.size or not fit_mask.any():
        return False
    hc_frac = float((hc_all & fit_mask).sum()) / max(int(fit_mask.sum()), 1)
    return hc_frac > 0.15


def _build_clean_fit_mask(
    dfs: Sequence[pd.DataFrame],
    exclude_badhole_coal: bool,
    target_curve: Optional[str] = None,
) -> np.ndarray:
    """Build boolean mask of clean gauge-hole, non-coal, non-previously-imputed rows."""
    parts: List[np.ndarray] = []
    for df in dfs:
        n = len(df)
        bad = np.zeros(n, dtype=bool)
        if exclude_badhole_coal:
            for bcol in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG", "COAL_FLAG"):
                if bcol in df.columns:
                    bv = pd.to_numeric(df[bcol], errors="coerce").fillna(0.0).to_numpy()
                    bad |= bv >= 0.5
            if "VCOAL" in df.columns:
                vc = pd.to_numeric(df["VCOAL"], errors="coerce").fillna(0.0).to_numpy()
                bad |= vc >= 0.5
        if target_curve:
            flag_col = f"{target_curve}_IMP_FLAG"
            if flag_col in df.columns:
                fv = pd.to_numeric(df[flag_col], errors="coerce").fillna(0.0).to_numpy()
                bad |= fv >= 0.5
        parts.append(~bad)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=bool)


def _predict_single_target_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    method: str,
    neighbors: int = 5,
) -> np.ndarray:
    """Fit and predict a single target curve from predictor matrix ``X``."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    n_eval = X_eval.shape[0]
    if X_train.shape[0] < 3 or X_train.shape[1] == 0 or n_eval == 0:
        return np.full(n_eval, np.nan, dtype=float)

    # Require at least one finite predictor on each eval row
    row_has_pred = np.isfinite(X_eval).any(axis=1)
    preds = np.full(n_eval, np.nan, dtype=float)
    if not row_has_pred.any():
        return preds

    # Drop predictor columns that are completely NaN in training rows
    col_ok = np.isfinite(X_train).any(axis=0)
    if not col_ok.any():
        return preds
    Xt = X_train[:, col_ok]
    Xe = X_eval[row_has_pred][:, col_ok]

    # Pre-impute sparse NaNs in predictors with training median so regressors run cleanly
    med_imp = SimpleImputer(strategy="median")
    Xt_imp = med_imp.fit_transform(Xt)
    Xe_imp = med_imp.transform(Xe)

    if method == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor

        n_est = 60 if Xt_imp.shape[0] <= 8000 else 40
        model = ExtraTreesRegressor(
            n_estimators=n_est,
            min_samples_leaf=3,
            max_features="sqrt" if Xt_imp.shape[1] >= 4 else 1.0,
            random_state=0,
            n_jobs=1,
        )
        model.fit(Xt_imp, y_train)
        preds[row_has_pred] = model.predict(Xe_imp)
    elif method == "knn":
        from sklearn.neighbors import KNeighborsRegressor

        scaler = StandardScaler()
        Xt_s = scaler.fit_transform(Xt_imp)
        Xe_s = scaler.transform(Xe_imp)
        k = max(1, min(int(neighbors), Xt_s.shape[0]))
        model = KNeighborsRegressor(n_neighbors=k, weights="distance")
        model.fit(Xt_s, y_train)
        preds[row_has_pred] = model.predict(Xe_s)
    else:
        # 'iterative' -> Ridge/BayesianRidge linear multivariate regression on clean predictors
        from sklearn.linear_model import BayesianRidge

        scaler = StandardScaler()
        Xt_s = scaler.fit_transform(Xt_imp)
        Xe_s = scaler.transform(Xe_imp)
        model = BayesianRidge()
        model.fit(Xt_s, y_train)
        preds[row_has_pred] = model.predict(Xe_s)

    return preds


def _contiguous_block_oof(
    X: np.ndarray,
    y: np.ndarray,
    fit_mask: np.ndarray,
    method: str,
    neighbors: int = 5,
    n_folds: int = 5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run contiguous-block out-of-fold cross-validation on clean observed rows.

    Contiguous depth blocks prevent autocorrelation leakage that random k-fold
    would suffer on 0.15 m wireline sampling.
    """
    n = y.size
    oof = np.full(n, np.nan, dtype=float)
    valid_idx = np.flatnonzero(fit_mask & np.isfinite(y) & np.isfinite(X).any(axis=1))
    if valid_idx.size < max(12, n_folds * 3):
        return oof, _compute_regression_metrics(np.array([]), np.array([]))

    folds = np.array_split(valid_idx, min(n_folds, max(2, valid_idx.size // 4)))
    for hold_idx in folds:
        if hold_idx.size == 0:
            continue
        train_mask = np.zeros(n, dtype=bool)
        train_mask[valid_idx] = True
        train_mask[hold_idx] = False
        tr_idx = np.flatnonzero(train_mask)
        if tr_idx.size < 5:
            continue
        oof[hold_idx] = _predict_single_target_model(
            X[tr_idx], y[tr_idx], X[hold_idx], method=method, neighbors=neighbors
        )

    metrics = _compute_regression_metrics(y[valid_idx], oof[valid_idx])
    return oof, metrics


def _pchip_or_linear_well(
    values: np.ndarray,
    depths: np.ndarray,
    fillable_mask: np.ndarray,
    method: str,
    bounds: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Apply 1D depth interpolation (``linear`` or ``pchip``) strictly inside ``fillable_mask``."""
    from scipy.interpolate import PchipInterpolator

    out = values.astype(float, copy=True)
    if not fillable_mask.any():
        return out

    order = np.argsort(depths, kind="stable")
    inv_order = np.argsort(order)
    d_ord = depths[order]
    v_ord = values[order].astype(float, copy=True)
    fill_ord = fillable_mask[order]

    obs = np.isfinite(v_ord)
    if obs.sum() < 2:
        return out

    # Restrict strictly to depths inside observed envelope (never extrapolate)
    in_env = fill_ord & (~obs) & (d_ord >= d_ord[obs][0]) & (d_ord <= d_ord[obs][-1])
    if not in_env.any():
        return out

    d_obs = d_ord[obs]
    v_obs = v_ord[obs]
    # Deduplicate identical depths defensively for PCHIP
    if method == "pchip":
        uniq_d, uniq_idx = np.unique(d_obs, return_index=True)
        if uniq_d.size >= 2:
            interp = PchipInterpolator(uniq_d, v_obs[uniq_idx], extrapolate=False)
            pred = interp(d_ord[in_env])
        else:
            pred = np.interp(d_ord[in_env], d_obs, v_obs)
    else:
        pred = np.interp(d_ord[in_env], d_obs, v_obs)

    if bounds is not None:
        pred = np.clip(pred, bounds[0], bounds[1])
    v_ord[in_env] = pred
    out = v_ord[inv_order]
    return out


def _distribution_stats(
    raw_vals: np.ndarray, imp_only_vals: np.ndarray
) -> Dict[str, Optional[float]]:
    """Compute P10/P50/P90 before (observed) vs imputed-segment values."""
    r = raw_vals[np.isfinite(raw_vals)]
    m = imp_only_vals[np.isfinite(imp_only_vals)]

    def _pcts(arr: np.ndarray, prefix: str) -> Dict[str, Optional[float]]:
        if arr.size == 0:
            return {f"{prefix}_p10": None, f"{prefix}_p50": None, f"{prefix}_p90": None}
        p10, p50, p90 = np.percentile(arr, [10, 50, 90])
        return {
            f"{prefix}_p10": round(float(p10), 4),
            f"{prefix}_p50": round(float(p50), 4),
            f"{prefix}_p90": round(float(p90), 4),
        }

    return {**_pcts(r, "raw"), **_pcts(m, "imp")}


def run_petrophysical_imputation(
    dfs: Sequence[pd.DataFrame],
    *,
    target_curves: Sequence[str],
    predictor_curves: Sequence[str],
    method: str = "extra_trees",
    neighbors: int = 5,
    gap_scope: str = "internal_only",
    max_gap_m: Optional[float] = None,
    fit_scope: str = "by_zone",
    exclude_badhole_coal: bool = True,
    exclude_rt_in_hc: str = "auto",
    log_transform_resistivity: bool = True,
    include_depth_trend: bool = False,
    tie_boundaries: bool = True,
    taper_depth_ft: float = 3.0,
) -> Dict[str, Any]:
    """Run non-destructive petrophysical imputation with target/predictor separation & QC.

    Returns a dictionary containing:
    - ``per_well_outputs``: ``{well_name: {curve: array, ...}}`` containing
      ``{T}_IMP``, ``{T}_IMP_FLAG``, and diagnostic ``{T}_IMP_SYN``.
    - ``summaries``: Per-(well, target) rich QC summary dicts including holdout CV
      metrics, gap intervals, edge QC grade, distribution shifts, and warnings.
    """
    targets = [c.strip().upper() for c in target_curves]
    base_predictors = [c.strip().upper() for c in predictor_curves]
    is_1d = method in {"linear", "pchip"}

    per_well_outputs: Dict[str, Dict[str, np.ndarray]] = {
        str(df["WELL_NAME"].iloc[0]): {} for df in dfs
    }
    summaries: List[Dict[str, Any]] = []

    # Prepare well slices & global zone/well arrays
    n_wells = len(dfs)
    well_names = [str(df["WELL_NAME"].iloc[0]) for df in dfs]
    well_slices: List[Tuple[int, int]] = []
    pos = 0
    for df in dfs:
        well_slices.append((pos, pos + len(df)))
        pos += len(df)
    total_rows = pos

    zones_all = np.concatenate(
        [
            df["ZONES"].fillna("ALL").astype(str).to_numpy()
            if "ZONES" in df.columns
            else np.full(len(df), "ALL", dtype=object)
            for df in dfs
        ]
    )
    well_idx_all = np.concatenate(
        [np.full(len(df), w_i, dtype=int) for w_i, df in enumerate(dfs)]
    )

    # Optional normalized depth trend (TVDSS preferred, else DEPTH)
    depth_trend_all: Optional[np.ndarray] = None
    if include_depth_trend:
        d_parts = []
        for df in dfs:
            col = (
                "TVDSS"
                if (
                    "TVDSS" in df.columns
                    and pd.to_numeric(df["TVDSS"], errors="coerce").notna().any()
                )
                else "DEPTH"
            )
            d_parts.append(
                pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            )
        d_cat = np.concatenate(d_parts)
        fin = d_cat[np.isfinite(d_cat)]
        if fin.size >= 10 and (float(np.max(fin) - np.min(fin)) >= 50.0):
            depth_trend_all = d_cat

    def _extract_series(col: str, log_res: bool) -> np.ndarray:
        parts = []
        for df in dfs:
            if col in df.columns:
                arr = pd.to_numeric(df[col], errors="coerce").to_numpy(
                    dtype=float, copy=True
                )
            else:
                arr = np.full(len(df), np.nan, dtype=float)
            arr[~np.isfinite(arr)] = np.nan
            parts.append(arr)
        cat = np.concatenate(parts)
        if log_res and col in RESISTIVITY_MNEMONICS:
            cat = np.where(
                np.isfinite(cat) & (cat > 0.0),
                np.log10(np.clip(cat, 0.05, 1e5)),
                np.nan,
            )
        return cat

    for target in targets:
        is_log_target = bool(
            log_transform_resistivity and target in RESISTIVITY_MNEMONICS
        )
        bounds = get_physical_bounds(target)
        raw_all = _extract_series(target, log_res=False)
        work_y_all = _extract_series(target, log_res=is_log_target)

        # Classify gaps per well
        well_gap_info: List[Dict[str, Any]] = []
        fillable_all = np.zeros(total_rows, dtype=bool)
        for _w_i, (df, (s, e)) in enumerate(zip(dfs, well_slices, strict=True)):
            depths_w = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(dtype=float)
            ginfo = classify_curve_gaps(
                raw_all[s:e],
                depths_w,
                gap_scope=gap_scope,
                max_gap_m=max_gap_m,
            )
            well_gap_info.append(ginfo)
            fillable_all[s:e] = ginfo["fillable_mask"]

        warnings_base: List[str] = []
        if target == "RT":
            warnings_base.append(
                "Resistivity imputation assumes a uniform fluid regime; verify across OWC/GWC contacts."
            )
        elif target == "PEF":
            warnings_base.append(
                "PEF imputation assumes non-barite mud and consistent lithology-porosity coupling."
            )

        if is_1d:
            # Independent 1D depth interpolation per well
            for w_i, (df, (s, e)) in enumerate(zip(dfs, well_slices, strict=True)):
                wn = well_names[w_i]
                depths_w = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                if pd.Index(depths_w).has_duplicates:
                    raise ValueError(
                        f"Duplicate depths in {wn} prevent 1D depth interpolation."
                    )
                raw_w = raw_all[s:e]
                ginfo = well_gap_info[w_i]
                imp_w = _pchip_or_linear_well(
                    raw_w,
                    depths_w,
                    ginfo["fillable_mask"],
                    method=method,
                    bounds=bounds,
                )
                filled_mask_w = (~np.isfinite(raw_w)) & np.isfinite(imp_w)
                per_well_outputs[wn][f"{target}_IMP"] = imp_w
                per_well_outputs[wn][f"{target}_IMP_FLAG"] = np.where(
                    filled_mask_w, 1.0, 0.0
                )
                per_well_outputs[wn][f"{target}_IMP_SYN"] = np.full_like(imp_w, np.nan)

                # Estimate simple edge steps at filled gap boundaries (should be ~0 for continuous 1D)
                max_step = 0.0 if filled_mask_w.any() else None
                dist = _distribution_stats(raw_w, imp_w[filled_mask_w])
                summaries.append(
                    {
                        "well_name": wn,
                        "curve": target,
                        "target_curve": f"{target}_IMP",
                        "flag_curve": f"{target}_IMP_FLAG",
                        "syn_curve": f"{target}_IMP_SYN",
                        "filled": int(filled_mask_w.sum()),
                        "remaining": int((~np.isfinite(imp_w)).sum()),
                        "skipped_tail": ginfo["skipped_tail"],
                        "skipped_max_gap": ginfo["skipped_max_gap"],
                        "gap_count": len(ginfo["gap_intervals"]),
                        "gap_intervals": ginfo["gap_intervals"],
                        "max_edge_step": max_step,
                        "edge_qc_status": "ok",
                        "anchored_edges_count": 0,
                        "predictors_used": [],
                        "rt_auto_dropped": False,
                        "fit_scope_used": "per_well_1d",
                        "cv_metrics": None,
                        "distribution": dist,
                        "warnings": list(warnings_base),
                    }
                )
            continue

        # Multivariate prediction for `target`
        fit_mask_all = _build_clean_fit_mask(
            dfs, exclude_badhole_coal=exclude_badhole_coal, target_curve=target
        )
        # Fallback if clean mask leaves too few observed target samples
        if int((fit_mask_all & np.isfinite(work_y_all)).sum()) < max(neighbors + 2, 10):
            fit_mask_all = np.ones(total_rows, dtype=bool)

        # Build predictor list for this target (never include the target itself!)
        cand_preds = [p for p in base_predictors if p != target]
        rt_auto_dropped = False
        if target not in RESISTIVITY_MNEMONICS:
            has_rt_pred = any(p in RESISTIVITY_MNEMONICS for p in cand_preds)
            non_rt_preds = [p for p in cand_preds if p not in RESISTIVITY_MNEMONICS]
            if has_rt_pred and len(non_rt_preds) >= 1:
                guard = str(exclude_rt_in_hc or "auto").strip().lower()
                if guard == "true":
                    cand_preds = non_rt_preds
                elif guard == "auto" and _detect_hc_presence(dfs, fit_mask_all):
                    cand_preds = non_rt_preds
                    rt_auto_dropped = True

        # Keep predictors that actually have finite observations
        pred_cols: List[str] = []
        X_cols: List[np.ndarray] = []
        for p in cand_preds:
            arr_p = _extract_series(p, log_res=log_transform_resistivity)
            if np.isfinite(arr_p).any():
                pred_cols.append(p)
                X_cols.append(arr_p)
        if depth_trend_all is not None:
            pred_cols.append("DEPTH_TREND")
            X_cols.append(depth_trend_all)

        if not X_cols:
            raise ValueError(f"No valid predictor curves available to impute {target}.")
        X_all = np.column_stack(X_cols)

        # Decide partition groups based on fit_scope
        scope_norm = str(fit_scope or "by_zone").strip().lower()
        pred_work_all = np.full(total_rows, np.nan, dtype=float)
        oof_work_all = np.full(total_rows, np.nan, dtype=float)

        # Global clean training pool (used as fallback when a zone/well has too few clean rows)
        global_tr = np.flatnonzero(
            fit_mask_all & np.isfinite(work_y_all) & np.isfinite(X_all).any(axis=1)
        )
        if global_tr.size < 3:
            raise ValueError(
                f"Insufficient clean observed rows ({global_tr.size}) to fit multivariate model for {target}."
            )

        min_group_rows = max(20, neighbors + 5)

        if scope_norm == "per_well" and n_wells > 1:
            groups = [well_idx_all == w_i for w_i in range(n_wells)]
            fit_scope_used = "per_well"
        elif scope_norm == "by_zone":
            uniq_zones = pd.unique(zones_all)
            if len(uniq_zones) > 1:
                groups = [zones_all == z for z in uniq_zones]
                fit_scope_used = "by_zone"
            else:
                groups = [np.ones(total_rows, dtype=bool)]
                fit_scope_used = "whole_well"
        else:
            groups = [np.ones(total_rows, dtype=bool)]
            fit_scope_used = "pooled" if n_wells > 1 else "whole_well"

        for gmask in groups:
            g_idx = np.flatnonzero(gmask)
            if g_idx.size == 0:
                continue
            g_tr = np.flatnonzero(
                gmask
                & fit_mask_all
                & np.isfinite(work_y_all)
                & np.isfinite(X_all).any(axis=1)
            )
            use_tr = g_tr if g_tr.size >= min_group_rows else global_tr

            # Predict on missing fillable rows inside this group
            eval_fill = np.flatnonzero(
                gmask & fillable_all & (~np.isfinite(work_y_all))
            )
            if eval_fill.size > 0:
                pred_work_all[eval_fill] = _predict_single_target_model(
                    X_all[use_tr],
                    work_y_all[use_tr],
                    X_all[eval_fill],
                    method=method,
                    neighbors=neighbors,
                )

            # Out-of-fold predictions on clean observed rows inside this group
            if g_tr.size >= 12:
                oof_g, _ = _contiguous_block_oof(
                    X_all[g_idx],
                    work_y_all[g_idx],
                    fit_mask_all[g_idx],
                    method=method,
                    neighbors=neighbors,
                )
                oof_work_all[g_idx] = oof_g
            else:
                # Fallback: evaluate global model on observed rows of small group
                g_obs = np.flatnonzero(gmask & fit_mask_all & np.isfinite(work_y_all))
                if g_obs.size > 0:
                    # Exclude g_obs from global_tr for honest out-of-sample evaluation
                    tr_excl = np.setdiff1d(global_tr, g_obs)
                    if tr_excl.size >= 5:
                        oof_work_all[g_obs] = _predict_single_target_model(
                            X_all[tr_excl],
                            work_y_all[tr_excl],
                            X_all[g_obs],
                            method=method,
                            neighbors=neighbors,
                        )

        # Convert predictions back to physical domain
        if is_log_target:
            syn_phys_all = np.where(
                np.isfinite(oof_work_all),
                np.power(10.0, np.clip(oof_work_all, -1.301, 5.0)),
                np.nan,
            )
            pred_phys_all = np.where(
                np.isfinite(pred_work_all),
                np.power(10.0, np.clip(pred_work_all, -1.301, 5.0)),
                np.nan,
            )
        else:
            syn_phys_all = oof_work_all.copy()
            pred_phys_all = pred_work_all.copy()

        if bounds is not None:
            pred_phys_all = np.where(
                np.isfinite(pred_phys_all),
                np.clip(pred_phys_all, bounds[0], bounds[1]),
                np.nan,
            )
            syn_phys_all = np.where(
                np.isfinite(syn_phys_all),
                np.clip(syn_phys_all, bounds[0], bounds[1]),
                np.nan,
            )

        # Splice per well with optional smooth boundary residual tie-in & compute QC
        for w_i, (df, (s, e)) in enumerate(zip(dfs, well_slices, strict=True)):
            wn = well_names[w_i]
            raw_w = raw_all[s:e]
            pred_w = pred_phys_all[s:e]
            oof_w = syn_phys_all[s:e]
            ginfo = well_gap_info[w_i]
            fill_mask_w = (
                ginfo["fillable_mask"] & (~np.isfinite(raw_w)) & np.isfinite(pred_w)
            )

            # Continuous synthetic array = OOF in observed good hole + model prediction in gaps
            syn_continuous_w = np.where(fill_mask_w, pred_w, oof_w)

            # CV metrics for this well (in log10 space for RT so RMSE/R2 are physically meaningful)
            if is_log_target:
                cv_w = _compute_regression_metrics(work_y_all[s:e], oof_work_all[s:e])
            else:
                cv_w = _compute_regression_metrics(raw_w, oof_w)
            if cv_w["n_eval"] == 0:
                # Fall back to global pooled CV if this well had 100% missing curve
                from quick_pp.qaqc import anchor_and_splice_curve

                if is_log_target:
                    cv_w = _compute_regression_metrics(work_y_all, oof_work_all)
                else:
                    cv_w = _compute_regression_metrics(raw_all, syn_phys_all)
                cv_w["source"] = "pooled_offset_wells"
            else:
                cv_w["source"] = "well_block_cv"

            eqc: Dict[str, Any] = {}
            if fill_mask_w.any() and tie_boundaries:
                depths_w = pd.to_numeric(df["DEPTH"], errors="coerce").to_numpy(
                    dtype=float
                )
                bh_w = (
                    pd.to_numeric(df["BADHOLE"], errors="coerce").fillna(0.0).to_numpy()
                    >= 0.5
                    if "BADHOLE" in df.columns
                    else None
                )
                coal_w = (
                    pd.to_numeric(df["COAL_FLAG"], errors="coerce")
                    .fillna(0.0)
                    .to_numpy()
                    >= 0.5
                    if "COAL_FLAG" in df.columns
                    else None
                )
                gr_w = (
                    pd.to_numeric(df["GR"], errors="coerce").to_numpy(dtype=float)
                    if "GR" in df.columns
                    else None
                )
                dtc_w = (
                    pd.to_numeric(df["DTC"], errors="coerce").to_numpy(dtype=float)
                    if "DTC" in df.columns
                    else None
                )

                from quick_pp.qaqc import anchor_and_splice_curve

                if is_log_target:
                    # Perform residual tie-in in log10 space for resistivity
                    raw_log_w = work_y_all[s:e]
                    syn_log_w = np.where(
                        fill_mask_w, pred_work_all[s:e], oof_work_all[s:e]
                    )
                    tied_log, eqc = anchor_and_splice_curve(
                        raw_log_w,
                        syn_log_w,
                        fill_mask_w,
                        depth=depths_w,
                        badhole_mask=bh_w,
                        coal_mask=coal_w,
                        gr=gr_w,
                        dtc=dtc_w,
                        splice_mode="anchored_taper",
                        taper_depth_ft=float(taper_depth_ft),
                        cv_rmse=cv_w.get("rmse"),
                        default_max_shift=0.60,
                        edge_warn_threshold=0.30,
                        clip_bounds=(-1.301, 5.0),
                    )
                    imp_w = np.where(
                        fill_mask_w,
                        np.power(10.0, np.clip(tied_log, -1.301, 5.0)),
                        raw_w,
                    )
                else:
                    default_shift = DEFAULT_MAX_ANCHOR_SHIFT.get(
                        target,
                        float(np.nanstd(raw_w)) * 1.5
                        if np.isfinite(raw_w).sum() > 2
                        else 1e6,
                    )
                    warn_thr = IMPUTATION_EDGE_THRESHOLDS.get(target, (0.08, 0.16))[0]
                    imp_w, eqc = anchor_and_splice_curve(
                        raw_w,
                        syn_continuous_w,
                        fill_mask_w,
                        depth=depths_w,
                        badhole_mask=bh_w,
                        coal_mask=coal_w,
                        gr=gr_w,
                        dtc=dtc_w,
                        splice_mode="anchored_taper",
                        taper_depth_ft=float(taper_depth_ft),
                        cv_rmse=cv_w.get("rmse"),
                        default_max_shift=default_shift,
                        edge_warn_threshold=warn_thr,
                        clip_bounds=bounds,
                    )
            else:
                imp_w = np.where(fill_mask_w, pred_w, raw_w)

            filled_final = (~np.isfinite(raw_w)) & np.isfinite(imp_w)
            per_well_outputs[wn][f"{target}_IMP"] = imp_w
            per_well_outputs[wn][f"{target}_IMP_FLAG"] = np.where(
                filled_final, 1.0, 0.0
            )
            per_well_outputs[wn][f"{target}_IMP_SYN"] = syn_continuous_w

            max_edge = eqc.get("max_edge_step")
            edge_grade = grade_edge_step(target, max_edge)
            w_warns = list(warnings_base)
            if rt_auto_dropped:
                w_warns.append("RT auto-excluded from predictors (HC presence >15%).")
            if edge_grade == "fail":
                w_warns.append(
                    f"Large boundary step (Δ {max_edge:.3f}) — inspect Depth QC before saving."
                )
            elif edge_grade == "warn":
                w_warns.append(
                    f"Moderate boundary step (Δ {max_edge:.3f}) — check gap shoulders."
                )
            if cv_w.get("r2") is not None and cv_w["r2"] < 0.5:
                w_warns.append(
                    f"Weak blind holdout fit (R² = {cv_w['r2']:.2f}) — review predictors."
                )

            dist = _distribution_stats(raw_w, imp_w[filled_final])
            summaries.append(
                {
                    "well_name": wn,
                    "curve": target,
                    "target_curve": f"{target}_IMP",
                    "flag_curve": f"{target}_IMP_FLAG",
                    "syn_curve": f"{target}_IMP_SYN",
                    "filled": int(filled_final.sum()),
                    "remaining": int((~np.isfinite(imp_w)).sum()),
                    "skipped_tail": ginfo["skipped_tail"],
                    "skipped_max_gap": ginfo["skipped_max_gap"],
                    "gap_count": len(ginfo["gap_intervals"]),
                    "gap_intervals": ginfo["gap_intervals"],
                    "max_edge_step": round(float(max_edge), 4)
                    if max_edge is not None and np.isfinite(max_edge)
                    else None,
                    "edge_qc_status": edge_grade,
                    "anchored_edges_count": int(eqc.get("anchored_edges_count", 0)),
                    "predictors_used": pred_cols,
                    "rt_auto_dropped": rt_auto_dropped,
                    "fit_scope_used": fit_scope_used,
                    "cv_metrics": cv_w,
                    "distribution": dist,
                    "warnings": w_warns,
                }
            )

    return {
        "per_well_outputs": per_well_outputs,
        "summaries": summaries,
    }
