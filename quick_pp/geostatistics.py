"""Geostatistical Cloud Transform (p-field simulation) for stochastic permeability modeling.

Implements the Bashore et al. (1994) / geostatistical Cloud Transform workflow for
porosity-permeability transformation that preserves full bivariate scatter,
heteroscedasticity, and vertical spatial continuity:

1. ``CloudTransformModel`` / ``fit_cloud_transform``:
   Constructs empirical conditional CDFs ``F(log10(K) | phi)`` using either a
   smooth Gaussian-kernel local CCDF (default, robust for sparse core datasets)
   or classic equal-frequency quantile binning (Petrel/Techlog parity), with
   linear trend detrending for physically consistent tail extrapolation.
2. ``fit_vertical_variogram``:
   Estimates pooled 1D experimental semivariograms on normal-scored conditional
   residuals along well depth and fits Exponential, Spherical, or Gaussian models.
3. ``simulate_pfield_1d``:
   Generates vertically correlated 1D probability fields using exact irregular-grid
   AR(1) (Exponential) or FFT Moving Average (Spherical/Gaussian), with optional
   exact conditioning to core plugs (Simple Kriging conditioning) and collocated
   co-simulation guided by auxiliary logs (e.g. VSHALE, SWIRR, DT).
4. ``compute_cloud_qc_metrics``:
   Evaluates geostatistical distribution parity: variance reproduction ratio,
   2-sample KS test, Lorenz heterogeneity coefficient match, P10-P90 coverage,
   and log10(K) histogram/CDF comparison arrays.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import curve_fit
from scipy.stats import ks_2samp, norm, rankdata

VARIOGRAM_MODELS = ("exponential", "spherical", "gaussian")
CLOUD_ESTIMATORS = ("power_law", "kernel", "binned")
CLOUD_TREND_TYPES = ("power_law", "semilog_exp")


def _pav_non_decreasing(y: np.ndarray) -> np.ndarray:
    """Pool-Adjacent-Violators (PAV) O(N) isotonic non-decreasing regression."""
    arr = np.asarray(y, dtype=float).ravel()
    n = arr.size
    if n <= 1:
        return arr.copy()
    # Stack of blocks: (sum_val, count)
    sums = arr.tolist()
    counts = [1] * n
    out_sums: List[float] = []
    out_counts: List[int] = []
    for s_val, c_val in zip(sums, counts, strict=True):
        out_sums.append(s_val)
        out_counts.append(c_val)
        while len(out_sums) >= 2 and (out_sums[-2] / out_counts[-2]) > (
            out_sums[-1] / out_counts[-1]
        ):
            s_last = out_sums.pop()
            c_last = out_counts.pop()
            out_sums[-1] += s_last
            out_counts[-1] += c_last
    res = np.empty(n, dtype=float)
    pos = 0
    for s_val, c_val in zip(out_sums, out_counts, strict=True):
        res[pos : pos + c_val] = s_val / float(c_val)
        pos += c_val
    return res


def _enforce_monotone_smooth_resid_table(
    trend_at_nodes: np.ndarray,
    resid_table: np.ndarray,
    smooth_sigma: float = 1.0,
) -> np.ndarray:
    """Enforce non-decreasing log10(K) along porosity for every quantile column.

    By order-preservation of isotonic regression (PAV) and non-negative Gaussian
    convolution, this simultaneously guarantees:
      1. Non-decreasing permeability with increasing porosity at every quantile p.
      2. Zero quantile crossing (P10 <= P25 <= P50 <= P75 <= P90) at every porosity.
    """
    n_nodes, n_probs = resid_table.shape
    if n_nodes <= 1:
        return resid_table
    total_log_k = trend_at_nodes[:, None] + resid_table
    iso_log_k = np.empty_like(total_log_k)
    for j in range(n_probs):
        iso_log_k[:, j] = _pav_non_decreasing(total_log_k[:, j])

    if smooth_sigma > 1e-4 and n_nodes >= 5:
        radius = max(1, int(np.ceil(2.5 * smooth_sigma)))
        kx = np.arange(-radius, radius + 1, dtype=float)
        kern = np.exp(-0.5 * (kx / smooth_sigma) ** 2)
        kern /= float(np.sum(kern))
        padded = np.pad(iso_log_k, ((radius, radius), (0, 0)), mode="edge")
        smoothed = np.empty_like(iso_log_k)
        for i in range(n_nodes):
            smoothed[i] = np.tensordot(
                kern, padded[i : i + 2 * radius + 1], axes=(0, 0)
            )
        iso_log_k = smoothed

    return iso_log_k - trend_at_nodes[:, None]


def _stable_well_seed(base_seed: int, well_name: str, salt: str = "") -> int:
    """Derive a deterministic 32-bit RNG seed for a specific well and scope."""
    key = f"{int(base_seed)}::{well_name}::{salt}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFF


def normal_score_transform(values: np.ndarray) -> np.ndarray:
    """Map a 1D array to standard normal scores using Hazen rank plotting positions.

    Preserves NaN entries at their original indices.
    """
    arr = np.asarray(values, dtype=float).ravel()
    out = np.full_like(arr, np.nan, dtype=float)
    valid = np.isfinite(arr)
    n = int(valid.sum())
    if n < 2:
        if n == 1:
            out[valid] = 0.0
        return out
    ranks = rankdata(arr[valid], method="average")
    u = np.clip((ranks - 0.5) / float(n), 1e-5, 1.0 - 1e-5)
    out[valid] = norm.ppf(u)
    return out


def _weighted_quantiles(
    values: np.ndarray, weights: np.ndarray, probs: np.ndarray
) -> np.ndarray:
    """Compute monotone weighted empirical quantiles with Hazen mid-cumulative weights."""
    order = np.argsort(values)
    v_s = values[order]
    w_s = np.maximum(weights[order], 0.0)
    w_sum = float(np.sum(w_s))
    if w_sum <= 1e-15 or v_s.size == 0:
        return np.zeros_like(probs, dtype=float)
    if v_s.size == 1:
        return np.full_like(probs, float(v_s[0]), dtype=float)
    cdf = (np.cumsum(w_s) - 0.5 * w_s) / w_sum
    return np.interp(probs, cdf, v_s)


def _variogram_gamma(
    h: np.ndarray, model: str, nugget: float, sill: float, v_range: float
) -> np.ndarray:
    """Evaluate 1D semivariogram gamma(h) for lag distances h >= 0."""
    h_arr = np.asarray(h, dtype=float)
    a = max(float(v_range), 1e-6)
    c0 = float(np.clip(nugget, 0.0, 1.0))
    c1 = max(float(sill), 0.0)
    m = str(model or "exponential").strip().lower()

    hr = np.maximum(h_arr, 0.0) / a
    if m == "spherical":
        struct = np.where(hr < 1.0, 1.5 * hr - 0.5 * (hr**3), 1.0)
    elif m == "gaussian":
        struct = 1.0 - np.exp(-3.0 * (hr**2))
    else:
        struct = 1.0 - np.exp(-3.0 * hr)

    gamma = np.where(h_arr <= 1e-12, 0.0, c0 + c1 * struct)
    return gamma


def _variogram_cov(
    h: np.ndarray,
    model: str,
    nugget: float,
    v_range: float,
    include_nugget_at_zero: bool = True,
) -> np.ndarray:
    """Evaluate 1D standardized covariance C(h) for unit-variance normal scores."""
    h_arr = np.asarray(h, dtype=float)
    a = max(float(v_range), 1e-6)
    c0 = float(np.clip(nugget, 0.0, 0.999))
    c1 = 1.0 - c0
    m = str(model or "exponential").strip().lower()

    hr = np.abs(h_arr) / a
    if m == "spherical":
        corr = np.where(hr < 1.0, 1.0 - 1.5 * hr + 0.5 * (hr**3), 0.0)
    elif m == "gaussian":
        corr = np.exp(-3.0 * (hr**2))
    else:
        corr = np.exp(-3.0 * hr)

    cov = c1 * corr
    if include_nugget_at_zero:
        cov = np.where(np.abs(h_arr) <= 1e-12, 1.0, cov)
    return cov


@dataclass
class CloudTransformModel:
    """Empirical conditional distribution model F(log10(K) | phi) for Cloud Transform."""

    estimator: str
    n_bins: int
    bandwidth: float
    n_samples: int
    trend_intercept: float
    trend_slope: float
    phi_min: float
    phi_max: float
    phi_nodes: np.ndarray
    prob_grid: np.ndarray
    resid_table: np.ndarray
    bin_edges: List[float]
    bin_counts: List[int]
    global_resid_std: float
    trend_type: str = "power_law"
    phi_p01: Optional[float] = None
    phi_p99: Optional[float] = None
    r2_p50: Optional[float] = None
    rmse_p50: Optional[float] = None

    def trend_log_k(self, phi: np.ndarray) -> np.ndarray:
        """Evaluate baseline trend in log10(K) vs porosity (power-law default)."""
        phi_a = np.asarray(phi, dtype=float)
        if self.trend_type == "semilog_exp":
            return self.trend_intercept + self.trend_slope * phi_a
        return self.trend_intercept + self.trend_slope * np.log10(
            np.clip(phi_a, 1e-4, None)
        )

    def _interp_resid_row(
        self, phi_arr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Find bracketing phi_node indices and interpolation weights for each phi."""
        phi_c = np.clip(phi_arr, self.phi_nodes[0], self.phi_nodes[-1])
        idx_hi = np.searchsorted(self.phi_nodes, phi_c, side="right")
        idx_hi = np.clip(idx_hi, 1, self.phi_nodes.size - 1)
        idx_lo = idx_hi - 1
        denom = np.maximum(self.phi_nodes[idx_hi] - self.phi_nodes[idx_lo], 1e-12)
        alpha = np.clip((phi_c - self.phi_nodes[idx_lo]) / denom, 0.0, 1.0)
        return idx_lo, idx_hi, alpha

    def sample_log_k(
        self,
        phi: np.ndarray,
        p_field: np.ndarray,
        variance_scale: float = 1.0,
    ) -> np.ndarray:
        """Map porosity and probability field p in (0, 1) to log10(K) values.

        Supports both 1D p_field of shape ``(N,)`` and 2D p_field of shape
        ``(n_realizations, N)``.
        """
        phi_1d = np.asarray(phi, dtype=float).ravel()
        p_arr = np.asarray(p_field, dtype=float)
        was_1d = p_arr.ndim == 1
        if was_1d:
            p_2d = p_arr.reshape(1, -1)
        else:
            p_2d = p_arr

        if p_2d.shape[1] != phi_1d.size:
            raise ValueError(
                f"p_field length ({p_2d.shape[1]}) must match phi length ({phi_1d.size})."
            )

        out = np.full_like(p_2d, np.nan, dtype=float)
        valid_phi = np.isfinite(phi_1d) & (phi_1d > 0)
        if not np.any(valid_phi):
            return out[0] if was_1d else out

        phi_v = phi_1d[valid_phi]
        p_v = np.clip(p_2d[:, valid_phi], 1e-5, 1.0 - 1e-5)

        v_scale = float(np.clip(variance_scale, 0.0, 1.5))
        if abs(v_scale - 1.0) > 1e-6:
            z_v = norm.ppf(p_v) * v_scale
            p_v = np.clip(norm.cdf(z_v), 1e-5, 1.0 - 1e-5)

        p_min = float(self.prob_grid[0])
        p_max = float(self.prob_grid[-1])
        dp = float(self.prob_grid[1] - self.prob_grid[0])
        n_p = self.prob_grid.size

        p_clamped = np.clip(p_v, p_min, p_max)
        p_pos = (p_clamped - p_min) / max(dp, 1e-12)
        p_lo = np.clip(np.floor(p_pos).astype(int), 0, n_p - 2)
        p_hi = p_lo + 1
        beta = np.clip(p_pos - p_lo, 0.0, 1.0)

        idx_lo, idx_hi, alpha = self._interp_resid_row(phi_v)
        # Broadcast phi indices across realizations: shape (n_real, n_valid)
        idx_lo_2d = idx_lo[None, :]
        idx_hi_2d = idx_hi[None, :]
        alpha_2d = alpha[None, :]

        q00 = self.resid_table[idx_lo_2d, p_lo]
        q01 = self.resid_table[idx_lo_2d, p_hi]
        q10 = self.resid_table[idx_hi_2d, p_lo]
        q11 = self.resid_table[idx_hi_2d, p_hi]

        q_lo_phi = q00 + beta * (q01 - q00)
        q_hi_phi = q10 + beta * (q11 - q10)
        resid_pred = q_lo_phi + alpha_2d * (q_hi_phi - q_lo_phi)

        # Smooth Gaussian tail extension outside [p_min, p_max]
        q25_idx = int(np.argmin(np.abs(self.prob_grid - 0.25)))
        q75_idx = int(np.argmin(np.abs(self.prob_grid - 0.75)))
        iqr_lo = self.resid_table[idx_lo, q75_idx] - self.resid_table[idx_lo, q25_idx]
        iqr_hi = self.resid_table[idx_hi, q75_idx] - self.resid_table[idx_hi, q25_idx]
        local_std = np.maximum(
            (iqr_lo + alpha * (iqr_hi - iqr_lo)) / 1.34898,
            self.global_resid_std * 0.25,
        )
        local_std_2d = np.broadcast_to(local_std[None, :], p_v.shape)

        z_p_min = float(norm.ppf(p_min))
        z_p_max = float(norm.ppf(p_max))
        below_mask = p_v < p_min
        if np.any(below_mask):
            dz = np.clip(norm.ppf(p_v[below_mask]) - z_p_min, -2.5, 0.0)
            resid_pred[below_mask] += 0.5 * dz * local_std_2d[below_mask]
        above_mask = p_v > p_max
        if np.any(above_mask):
            dz = np.clip(norm.ppf(p_v[above_mask]) - z_p_max, 0.0, 2.5)
            resid_pred[above_mask] += 0.5 * dz * local_std_2d[above_mask]

        log_k_pred = self.trend_log_k(phi_v)[None, :] + resid_pred
        out[:, valid_phi] = np.clip(log_k_pred, -6.0, 6.0)
        return out[0] if was_1d else out

    def sample(
        self,
        phi: np.ndarray,
        p_field: np.ndarray,
        variance_scale: float = 1.0,
    ) -> np.ndarray:
        """Map porosity and probability field p in (0, 1) to permeability (mD)."""
        log_k = self.sample_log_k(phi, p_field, variance_scale=variance_scale)
        return np.where(np.isfinite(log_k), 10.0**log_k, np.nan)

    def score_to_uniform(self, phi: np.ndarray, perm: np.ndarray) -> np.ndarray:
        """Compute empirical conditional probability u = F(log10(K) | phi) in (0, 1)."""
        phi_1d = np.asarray(phi, dtype=float).ravel()
        perm_1d = np.asarray(perm, dtype=float).ravel()
        out = np.full_like(phi_1d, np.nan, dtype=float)
        valid = (
            np.isfinite(phi_1d) & (phi_1d > 0) & np.isfinite(perm_1d) & (perm_1d > 0)
        )
        if not np.any(valid):
            return out

        phi_v = phi_1d[valid]
        resid_v = np.log10(np.clip(perm_1d[valid], 1e-6, None)) - self.trend_log_k(
            phi_v
        )
        idx_lo, idx_hi, alpha = self._interp_resid_row(phi_v)

        u_vals = np.empty_like(resid_v, dtype=float)
        p_min = float(self.prob_grid[0])
        p_max = float(self.prob_grid[-1])
        for i in range(resid_v.size):
            q_curve = (
                self.resid_table[idx_lo[i]] * (1.0 - alpha[i])
                + self.resid_table[idx_hi[i]] * alpha[i]
            )
            r_val = float(resid_v[i])
            if q_curve[-1] - q_curve[0] <= 1e-12:
                u_vals[i] = 0.5
            else:
                u_vals[i] = float(np.interp(r_val, q_curve, self.prob_grid))
        out[valid] = np.clip(
            u_vals, max(1e-4, p_min * 0.5), min(1.0 - 1e-4, 1.0 - (1.0 - p_max) * 0.5)
        )
        return out

    def score_to_normal(self, phi: np.ndarray, perm: np.ndarray) -> np.ndarray:
        """Compute normal-scored conditional residuals y = Phi^{-1}(F(log10(K) | phi))."""
        u = self.score_to_uniform(phi, perm)
        out = np.full_like(u, np.nan, dtype=float)
        valid = np.isfinite(u)
        if np.any(valid):
            out[valid] = norm.ppf(np.clip(u[valid], 1e-5, 1.0 - 1e-5))
        return out

    def compute_envelope(
        self,
        phi_grid: Optional[np.ndarray] = None,
        n_points: int = 40,
        variance_scale: float = 1.0,
    ) -> Dict[str, List[float]]:
        """Evaluate P10/P25/P50/P75/P90 permeability envelopes across core porosity support."""
        if phi_grid is None:
            raw_lo = self.phi_p01 if self.phi_p01 is not None else self.phi_min
            raw_hi = self.phi_p99 if self.phi_p99 is not None else self.phi_max
            lo = max(0.005, float(raw_lo))
            hi = max(lo + 0.01, min(0.45, float(raw_hi)))
            phi_grid = np.linspace(lo, hi, max(10, int(n_points)))
        else:
            phi_grid = np.asarray(phi_grid, dtype=float).ravel()

        probs = np.array([0.10, 0.25, 0.50, 0.75, 0.90], dtype=float)
        p_mat = np.repeat(probs[:, None], phi_grid.size, axis=1)
        k_mat = self.sample(phi_grid, p_mat, variance_scale=variance_scale)
        return {
            "phi": [round(float(v), 5) for v in phi_grid],
            "p10": [round(float(v), 6) for v in k_mat[0]],
            "p25": [round(float(v), 6) for v in k_mat[1]],
            "p50": [round(float(v), 6) for v in k_mat[2]],
            "p75": [round(float(v), 6) for v in k_mat[3]],
            "p90": [round(float(v), 6) for v in k_mat[4]],
        }


def fit_cloud_transform(
    phi: np.ndarray,
    perm: np.ndarray,
    estimator: str = "kernel",
    n_bins: int = 10,
    bandwidth: Optional[float] = None,
    constrain_physical: bool = True,
    min_bin_samples: int = 5,
    n_phi_nodes: int = 64,
    trend_type: str = "power_law",
) -> CloudTransformModel:
    """Fit a bivariate conditional Cloud Transform model F(log10(K) | phi).

    Args:
        phi: Porosity array (fraction, v/v).
        perm: Permeability array (mD).
        estimator: ``'power_law'`` (smooth power-law backbone + empirical conditional
            residual cloud), ``'kernel'`` (smooth monotonic locally weighted CCDF),
            or ``'binned'`` (classic equal-frequency quantile bins).
        n_bins: Target number of porosity bins when ``estimator='binned'``.
        bandwidth: Optional Gaussian kernel bandwidth in porosity units (v/v).
            If None, estimated adaptively from porosity IQR/std.
        constrain_physical: Enforce non-negative porosity slope and isotonic
            monotonicity of permeability quantiles along porosity.
        min_bin_samples: Minimum samples per bin in ``'binned'`` mode.
        n_phi_nodes: Number of porosity interpolation nodes for lookup table.
        trend_type: Baseline detrending geometry: ``'power_law'`` (default, naturally
            curves and flattens at high porosity) or ``'semilog_exp'``.

    Returns:
        Fitted `CloudTransformModel`.
    """
    phi_arr = np.asarray(phi, dtype=float).ravel()
    perm_arr = np.asarray(perm, dtype=float).ravel()
    valid = (
        np.isfinite(phi_arr)
        & (phi_arr > 0)
        & (phi_arr < 1.0)
        & np.isfinite(perm_arr)
        & (perm_arr > 0)
    )
    phi_v = phi_arr[valid]
    perm_v = perm_arr[valid]
    n_samples = int(phi_v.size)
    if n_samples == 0:
        raise ValueError(
            "No valid positive (porosity, permeability) pairs for Cloud Transform."
        )

    # Subsample deterministically if huge log dataset to keep kernel fit instantaneous
    if n_samples > 3000:
        order_phi = np.argsort(phi_v)
        sub_idx = np.linspace(0, n_samples - 1, 3000, dtype=int)
        phi_fit = phi_v[order_phi[sub_idx]]
        perm_fit = perm_v[order_phi[sub_idx]]
    else:
        phi_fit = phi_v
        perm_fit = perm_v

    log_k_fit = np.log10(np.clip(perm_fit, 1e-6, None))
    phi_min = float(np.min(phi_fit))
    phi_max = float(np.max(phi_fit))
    if phi_fit.size >= 20:
        phi_p01 = float(np.percentile(phi_fit, 1.0))
        phi_p99 = float(np.percentile(phi_fit, 99.0))
        if phi_p99 - phi_p01 <= 1e-5:
            phi_p01, phi_p99 = phi_min, phi_max
    else:
        phi_p01, phi_p99 = phi_min, phi_max
    phi_std = float(np.std(phi_fit))

    trend_norm = (
        "semilog_exp"
        if str(trend_type or "power_law").strip().lower()
        in ("semilog_exp", "semilog", "linear")
        else "power_law"
    )
    est_norm = str(estimator or "kernel").strip().lower()
    if est_norm not in CLOUD_ESTIMATORS:
        est_norm = "kernel"
    if est_norm == "power_law":
        trend_norm = "power_law"

    def _eval_trend(p_in: np.ndarray, icpt: float, slp: float) -> np.ndarray:
        if trend_norm == "semilog_exp":
            return icpt + slp * p_in
        return icpt + slp * np.log10(np.clip(p_in, 1e-4, None))

    # Baseline trend in log10(K) vs log10(phi) (power-law, default) or phi (semilog)
    x_trend = (
        phi_fit
        if trend_norm == "semilog_exp"
        else np.log10(np.clip(phi_fit, 1e-4, None))
    )
    if phi_fit.size >= 2 and float(np.std(x_trend)) > 1e-7:
        slope, intercept = np.polyfit(x_trend, log_k_fit, 1)
        slope = float(slope)
        intercept = float(intercept)
        if constrain_physical and slope < 0.0:
            slope = 0.0
            intercept = float(np.median(log_k_fit))
    else:
        slope = 0.0
        intercept = float(np.median(log_k_fit))

    resid_fit = log_k_fit - _eval_trend(phi_fit, intercept, slope)
    if est_norm == "power_law":
        # Center residuals strictly on median = 0 so P50 follows the exact power-law curve
        med_shift = float(np.median(resid_fit))
        intercept += med_shift
        resid_fit = resid_fit - med_shift

    global_resid_std = float(np.std(resid_fit)) if resid_fit.size >= 2 else 0.0
    prob_grid = np.linspace(0.005, 0.995, 101)

    # Adaptive Gaussian kernel bandwidth (slightly smoother default to avoid chasing local noise)
    if bandwidth is not None and np.isfinite(bandwidth) and float(bandwidth) > 1e-4:
        bw = float(np.clip(bandwidth, 0.01, 0.25))
    else:
        q75, q25 = np.percentile(phi_fit, [75, 25])
        iqr_sigma = float((q75 - q25) / 1.34898) if (q75 > q25) else phi_std
        scale_phi = (
            min(phi_std, iqr_sigma)
            if (phi_std > 1e-6 and iqr_sigma > 1e-6)
            else max(phi_std, iqr_sigma, 0.025)
        )
        silverman = 1.06 * scale_phi * (phi_fit.size ** (-0.2))
        bw = float(np.clip(silverman * 2.0, 0.03, 0.12))

    bin_edges_out: List[float] = []
    bin_counts_out: List[int] = []

    if phi_max - phi_min <= 1e-7 or phi_fit.size < 3:
        phi_nodes = np.array(
            [max(1e-4, phi_min - 0.005), min(0.99, phi_max + 0.005)], dtype=float
        )
        q_row = _weighted_quantiles(resid_fit, np.ones_like(resid_fit), prob_grid)
        resid_table = np.vstack([q_row, q_row])
        actual_bins = 1
        bin_edges_out = [round(phi_min, 5), round(phi_max, 5)]
        bin_counts_out = [int(phi_fit.size)]
    elif est_norm == "power_law":
        # Smooth Power-Law P50 backbone + smoothly varying empirical conditional residual cloud
        actual_bins = max(2, int(n_bins))
        n_nodes = max(12, min(int(n_phi_nodes), 80))
        phi_nodes = np.linspace(phi_p01, phi_p99, n_nodes)
        q_global = _weighted_quantiles(resid_fit, np.ones_like(resid_fit), prob_grid)
        global_iqr = float(np.percentile(resid_fit, 75) - np.percentile(resid_fit, 25))
        global_scale = max(global_iqr / 1.34898, global_resid_std, 1e-4)
        scale_bw = max(bw * 1.5, 0.05)
        resid_table = np.empty((n_nodes, prob_grid.size), dtype=float)
        for idx_n, p_node in enumerate(phi_nodes):
            w = np.exp(-0.5 * ((phi_fit - p_node) / scale_bw) ** 2)
            w_sum = float(np.sum(w))
            if w_sum > 1e-12:
                loc_q25, loc_q75 = _weighted_quantiles(
                    resid_fit, w, np.array([0.25, 0.75], dtype=float)
                )
                loc_scale = max((loc_q75 - loc_q25) / 1.34898, global_scale * 0.55)
                ratio = float(np.clip(loc_scale / global_scale, 0.55, 1.45))
            else:
                ratio = 1.0
            resid_table[idx_n] = q_global * ratio
        if constrain_physical:
            trend_at_nodes = _eval_trend(phi_nodes, intercept, slope)
            resid_table = _enforce_monotone_smooth_resid_table(
                trend_at_nodes, resid_table, smooth_sigma=1.0
            )
        edge_count = max(2, min(actual_bins, max(2, phi_fit.size // 5)))
        bin_edges_out = [
            round(float(e), 5)
            for e in np.quantile(phi_fit, np.linspace(0.0, 1.0, edge_count + 1))
        ]
        bin_counts_out = [int(round(phi_fit.size / edge_count))] * edge_count
    elif est_norm == "binned":
        target_bins = max(2, min(int(n_bins), 25))
        max_feasible = max(1, int(phi_fit.size // max(2, int(min_bin_samples))))
        actual_bins = max(1, min(target_bins, max_feasible))
        if actual_bins == 1:
            phi_nodes = np.array([phi_p01, phi_p99], dtype=float)
            q_row = _weighted_quantiles(resid_fit, np.ones_like(resid_fit), prob_grid)
            resid_table = np.vstack([q_row, q_row])
            bin_edges_out = [round(phi_min, 5), round(phi_max, 5)]
            bin_counts_out = [int(phi_fit.size)]
        else:
            raw_edges = np.quantile(phi_fit, np.linspace(0.0, 1.0, actual_bins + 1))
            edges = np.unique(raw_edges)
            if edges.size < 2:
                edges = np.array([phi_min, phi_max], dtype=float)
            centers: List[float] = []
            rows: List[np.ndarray] = []
            counts: List[int] = []
            for b in range(edges.size - 1):
                if b == edges.size - 2:
                    m = (phi_fit >= edges[b]) & (phi_fit <= edges[b + 1])
                else:
                    m = (phi_fit >= edges[b]) & (phi_fit < edges[b + 1])
                if not np.any(m):
                    continue
                centers.append(float(np.mean(phi_fit[m])))
                counts.append(int(m.sum()))
                r_bin = resid_fit[m]
                rows.append(_weighted_quantiles(r_bin, np.ones_like(r_bin), prob_grid))
            if len(centers) < 2:
                phi_nodes = np.array([phi_p01, phi_p99], dtype=float)
                q_row = _weighted_quantiles(
                    resid_fit, np.ones_like(resid_fit), prob_grid
                )
                resid_table = np.vstack([q_row, q_row])
                actual_bins = 1
                bin_edges_out = [round(phi_min, 5), round(phi_max, 5)]
                bin_counts_out = [int(phi_fit.size)]
            else:
                phi_nodes = np.asarray(centers, dtype=float)
                resid_table = np.vstack(rows)
                if constrain_physical:
                    trend_at_nodes = _eval_trend(phi_nodes, intercept, slope)
                    resid_table = _enforce_monotone_smooth_resid_table(
                        trend_at_nodes, resid_table, smooth_sigma=0.0
                    )
                actual_bins = len(centers)
                bin_edges_out = [round(float(e), 5) for e in edges]
                bin_counts_out = counts
    else:
        # Smooth Gaussian-kernel locally weighted CCDF anchored on [phi_p01, phi_p99]
        actual_bins = max(2, int(n_bins))
        n_nodes = max(12, min(int(n_phi_nodes), 80))
        phi_nodes = np.linspace(phi_p01, phi_p99, n_nodes)
        resid_table = np.empty((n_nodes, prob_grid.size), dtype=float)
        min_eff_n = min(float(max(8, min_bin_samples)), float(phi_fit.size) * 0.6)
        for idx_n, p_node in enumerate(phi_nodes):
            dist = phi_fit - p_node
            cur_bw = bw
            # Ensure adequate effective sample size in sparse porosity tails
            for _ in range(5):
                w = np.exp(-0.5 * (dist / cur_bw) ** 2)
                w_sum = float(np.sum(w))
                w_sq_sum = float(np.sum(w * w))
                n_eff = (w_sum * w_sum) / max(w_sq_sum, 1e-15)
                if n_eff >= min_eff_n or cur_bw >= 0.35:
                    break
                cur_bw *= 1.5
            resid_table[idx_n] = _weighted_quantiles(resid_fit, w, prob_grid)
        if constrain_physical:
            trend_at_nodes = _eval_trend(phi_nodes, intercept, slope)
            resid_table = _enforce_monotone_smooth_resid_table(
                trend_at_nodes, resid_table, smooth_sigma=1.2
            )
        edge_count = max(2, min(actual_bins, max(2, phi_fit.size // 5)))
        bin_edges_out = [
            round(float(e), 5)
            for e in np.quantile(phi_fit, np.linspace(0.0, 1.0, edge_count + 1))
        ]
        bin_counts_out = [int(round(phi_fit.size / edge_count))] * edge_count

    model = CloudTransformModel(
        estimator=est_norm,
        n_bins=actual_bins,
        bandwidth=round(bw, 5),
        n_samples=n_samples,
        trend_intercept=round(intercept, 6),
        trend_slope=round(slope, 6),
        phi_min=round(phi_min, 5),
        phi_max=round(phi_max, 5),
        phi_p01=round(phi_p01, 5),
        phi_p99=round(phi_p99, 5),
        phi_nodes=phi_nodes,
        prob_grid=prob_grid,
        resid_table=resid_table,
        bin_edges=bin_edges_out,
        bin_counts=bin_counts_out,
        global_resid_std=round(global_resid_std, 5),
        trend_type=trend_norm,
    )

    # Evaluate deterministic P50 median fit metrics on full training set
    if n_samples >= 2:
        log_k_true = np.log10(np.clip(perm_v, 1e-6, None))
        log_k_p50 = model.sample_log_k(phi_v, np.full_like(phi_v, 0.5))
        ok = np.isfinite(log_k_true) & np.isfinite(log_k_p50)
        if int(ok.sum()) >= 2:
            ss_res = float(np.sum((log_k_true[ok] - log_k_p50[ok]) ** 2))
            ss_tot = float(np.sum((log_k_true[ok] - np.mean(log_k_true[ok])) ** 2))
            model.r2_p50 = round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-12 else 0.0
            model.rmse_p50 = round(float(np.sqrt(ss_res / int(ok.sum()))), 4)

    return model


def compute_stratigraphic_normalized_depth(
    depth: np.ndarray,
    top_depth: float,
    bottom_depth: float,
) -> np.ndarray:
    """Flatten well depth into dimensionless stratigraphic normalized coordinates
    ``Z_STRAT_NORM in [0, 1]`` between correlated formation top and base.

    Prevents dipping beds across offset wells from distorting multi-well experimental
    variograms.
    """
    z = np.asarray(depth, dtype=float)
    top = float(top_depth)
    bot = float(bottom_depth)
    span = bot - top
    if not np.isfinite(span) or span <= 1e-9:
        raise ValueError(
            f"Invalid stratigraphic interval [{top}, {bot}]: bottom_depth must exceed top_depth."
        )
    return np.clip((z - top) / span, 0.0, 1.0)


def fit_vertical_variogram(
    well_series: Sequence[Tuple[np.ndarray, np.ndarray]],
    model: str = "exponential",
    max_lag: Optional[float] = None,
    n_lags: int = 12,
    default_range: float = 3.0,
    default_nugget: float = 0.1,
    *,
    depth_frame: str = "stratigraphic_norm",
    require_stratigraphic_for_multiwell: bool = False,
) -> Dict[str, Any]:
    """Estimate pooled 1D experimental vertical semivariogram and fit a variogram model.

    Args:
        well_series: Sequence of ``(depths, normal_scores)`` pairs per well.
        model: ``'exponential'``, ``'spherical'``, or ``'gaussian'``.
        max_lag: Optional maximum lag distance (in depth units). Auto-estimated if None.
        n_lags: Number of experimental lag bins.
        default_range: Fallback vertical correlation range if fitting is underdetermined.
        default_nugget: Fallback nugget variance ratio in ``[0, 0.8]``.

    Returns:
        Dictionary with fitted ``model``, ``nugget``, ``sill``, ``vertical_range``,
        ``auto_fitted``, ``pair_count``, ``warning``, and experimental/model curves.
    """
    m_norm = str(model or "exponential").strip().lower()
    if m_norm not in VARIOGRAM_MODELS:
        m_norm = "exponential"
    frame_norm = str(depth_frame or "stratigraphic_norm").strip().lower()
    if (
        require_stratigraphic_for_multiwell
        and len(well_series) > 1
        and frame_norm != "stratigraphic_norm"
    ):
        raise ValueError(
            f"Multi-well variogram estimation ({len(well_series)} wells) requires stratigraphic "
            f"normalized depth (Z_STRAT_NORM in [0, 1]); got depth_frame={depth_frame!r}."
        )
    multiwell_frame_warning: Optional[str] = None
    if len(well_series) > 1 and frame_norm != "stratigraphic_norm":
        multiwell_frame_warning = (
            f"Multi-well variogram pooled across {len(well_series)} wells using '{frame_norm}' "
            "instead of stratigraphic normalized depth (Z_STRAT_NORM); dipping beds may distort correlation range."
        )

    cleaned: List[Tuple[np.ndarray, np.ndarray]] = []
    spans: List[float] = []
    spacings: List[float] = []
    for d_raw, y_raw in well_series:
        d_a = np.asarray(d_raw, dtype=float).ravel()
        y_a = np.asarray(y_raw, dtype=float).ravel()
        valid = np.isfinite(d_a) & np.isfinite(y_a)
        if int(valid.sum()) < 3:
            continue
        d_v = d_a[valid]
        y_v = y_a[valid]
        order = np.argsort(d_v)
        d_v = d_v[order]
        y_v = y_v[order]
        # Subsample huge continuous log arrays for fast experimental variogram
        if d_v.size > 700:
            sub = np.linspace(0, d_v.size - 1, 700, dtype=int)
            d_v = d_v[sub]
            y_v = y_v[sub]
        span = float(d_v[-1] - d_v[0])
        if span <= 1e-6:
            continue
        diffs = np.diff(d_v)
        pos_diffs = diffs[diffs > 1e-6]
        if pos_diffs.size > 0:
            spacings.append(float(np.median(pos_diffs)))
        spans.append(span)
        cleaned.append((d_v, y_v))

    fallback_nugget = float(np.clip(default_nugget, 0.0, 0.85))
    fallback_range = max(0.2, float(default_range))

    def _fallback_result(warning_msg: Optional[str]) -> Dict[str, Any]:
        h_max_fb = max(fallback_range * 2.5, 5.0)
        h_grid = np.linspace(0.0, h_max_fb, 40)
        g_grid = _variogram_gamma(
            h_grid, m_norm, fallback_nugget, 1.0 - fallback_nugget, fallback_range
        )
        return {
            "model": m_norm,
            "nugget": round(fallback_nugget, 4),
            "sill": round(1.0 - fallback_nugget, 4),
            "vertical_range": round(fallback_range, 3),
            "auto_fitted": False,
            "pair_count": 0,
            "warning": warning_msg,
            "lags": [],
            "semivariance": [],
            "lag_counts": [],
            "model_lags": [round(float(v), 4) for v in h_grid],
            "model_gamma": [round(float(v), 4) for v in g_grid],
        }

    if not cleaned:
        return _fallback_result(
            "Insufficient depth-ordered core/log samples to fit a vertical variogram; using default range & nugget."
        )

    med_span = float(np.median(spans))
    med_step = float(np.median(spacings)) if spacings else 0.5
    if max_lag is None or not np.isfinite(max_lag) or float(max_lag) <= 0:
        max_lag_use = float(np.clip(med_span * 0.45, max(med_step * 4.0, 2.0), 60.0))
    else:
        max_lag_use = max(float(max_lag), med_step * 2.0)

    n_bins_lag = max(5, min(int(n_lags), 24))
    lag_edges = np.linspace(0.0, max_lag_use, n_bins_lag + 1)
    sum_sq_diff = np.zeros(n_bins_lag, dtype=float)
    sum_lag = np.zeros(n_bins_lag, dtype=float)
    counts = np.zeros(n_bins_lag, dtype=int)

    for d_v, y_v in cleaned:
        # Compute upper-triangle pairwise lags within max_lag_use
        n_w = d_v.size
        # Slide window since d_v is sorted (avoids O(N^2) memory for large N)
        j_right = np.searchsorted(d_v, d_v + max_lag_use, side="right")
        for i in range(n_w - 1):
            hi = int(j_right[i])
            if hi <= i + 1:
                continue
            dh = d_v[i + 1 : hi] - d_v[i]
            sq = 0.5 * (y_v[i + 1 : hi] - y_v[i]) ** 2
            b_idx = np.searchsorted(lag_edges, dh, side="right") - 1
            ok = (b_idx >= 0) & (b_idx < n_bins_lag)
            if np.any(ok):
                np.add.at(sum_sq_diff, b_idx[ok], sq[ok])
                np.add.at(sum_lag, b_idx[ok], dh[ok])
                np.add.at(counts, b_idx[ok], 1)

    valid_bins = counts >= 3
    total_pairs = int(np.sum(counts))
    if int(valid_bins.sum()) < 3 or total_pairs < 15:
        return _fallback_result(
            f"Too few depth pairs ({total_pairs}) within max lag {max_lag_use:.1f} to fit variogram reliably; using defaults."
        )

    exp_lags = sum_lag[valid_bins] / counts[valid_bins]
    exp_gamma = sum_sq_diff[valid_bins] / counts[valid_bins]
    exp_counts = counts[valid_bins]

    # Fit (nugget, sill, range) to empirical plateau so finite-sample variance deviations
    # do not bias the estimated correlation range; normalize nugget/sill to unit variance afterward.
    all_y_concat = np.concatenate([y_v for _, y_v in cleaned])
    emp_var = max(float(np.var(all_y_concat)), float(np.median(exp_gamma)), 0.1)

    def _fit_fn(h_in: np.ndarray, c0: float, c1: float, a_v: float) -> np.ndarray:
        return _variogram_gamma(h_in, m_norm, c0, c1, a_v)

    range_lo = max(med_step * 0.5, 0.15)
    range_hi = max(max_lag_use * 1.5, range_lo + 1.0)
    init_c0 = float(np.clip(exp_gamma[0] * 0.4, 0.0, 0.6 * emp_var))
    init_c1 = float(np.clip(emp_var - init_c0, 0.1 * emp_var, 1.5 * emp_var))
    init_a = float(np.clip(max_lag_use * 0.3, range_lo * 1.1, range_hi * 0.85))

    warning_msg: Optional[str] = None
    auto_fitted = True
    try:
        popt, _ = curve_fit(
            _fit_fn,
            exp_lags,
            exp_gamma,
            p0=[init_c0, init_c1, init_a],
            bounds=(
                [0.0, 0.05 * emp_var, range_lo],
                [0.85 * emp_var, 2.0 * emp_var, range_hi],
            ),
            sigma=1.0 / np.sqrt(np.maximum(exp_counts, 1.0)),
            maxfev=3000,
        )
        raw_c0 = float(popt[0])
        raw_c1 = float(popt[1])
        total_sill = max(raw_c0 + raw_c1, 1e-6)
        fit_nugget = float(np.clip(raw_c0 / total_sill, 0.0, 0.85))
        fit_range = float(np.clip(popt[2], range_lo, range_hi))
    except Exception:
        fit_nugget = fallback_nugget
        fit_range = fallback_range
        auto_fitted = False
        warning_msg = (
            "Variogram nonlinear fit did not converge; using fallback range & nugget."
        )

    fit_sill = max(0.05, 1.0 - fit_nugget)
    # Normalize experimental semivariance display scale if empirical variance differs from 1.0
    h_grid = np.linspace(0.0, max_lag_use, 45)
    g_grid = _variogram_gamma(h_grid, m_norm, fit_nugget, fit_sill, fit_range)
    scale_disp = 1.0 / max(emp_var, 1e-6)
    exp_gamma_norm = exp_gamma * scale_disp

    if med_step > fit_range:
        warning_msg = (
            f"Median plug spacing ({med_step:.2f}) exceeds fitted vertical range ({fit_range:.2f}); "
            "short-range vertical correlation may be under-resolved."
        )
    if multiwell_frame_warning:
        warning_msg = (
            f"{warning_msg} {multiwell_frame_warning}"
            if warning_msg
            else multiwell_frame_warning
        )

    return {
        "model": m_norm,
        "depth_frame": frame_norm,
        "nugget": round(fit_nugget, 4),
        "sill": round(fit_sill, 4),
        "vertical_range": round(fit_range, 3),
        "auto_fitted": auto_fitted,
        "pair_count": total_pairs,
        "warning": warning_msg,
        "lags": [round(float(v), 4) for v in exp_lags],
        "semivariance": [round(float(v), 4) for v in exp_gamma_norm],
        "lag_counts": [int(c) for c in exp_counts],
        "model_lags": [round(float(v), 4) for v in h_grid],
        "model_gamma": [round(float(v), 4) for v in g_grid],
    }


def _simulate_unconditional_1d(
    depths_sorted: np.ndarray,
    variogram_model: str,
    vertical_range: float,
    nugget: float,
    n_realizations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate (n_realizations, N) unconditional standard normal paths along sorted depths."""
    n = depths_sorted.size
    m = max(1, int(n_realizations))
    c0 = float(np.clip(nugget, 0.0, 1.0))
    c1 = 1.0 - c0
    a = float(vertical_range)
    model_norm = str(variogram_model or "exponential").strip().lower()

    if n == 0:
        return np.empty((m, 0), dtype=float)
    if a <= 1e-6 or c1 <= 1e-6 or n == 1:
        return rng.standard_normal((m, n))

    if model_norm == "exponential":
        # Exact O(N) AR(1) recursion for arbitrary/irregular depth spacing
        eps = rng.standard_normal((m, n))
        w = np.empty((m, n), dtype=float)
        w[:, 0] = eps[:, 0]
        dz = np.maximum(np.diff(depths_sorted), 0.0)
        phi_step = np.exp(-3.0 * dz / a)
        innov_scale = np.sqrt(np.maximum(1.0 - phi_step * phi_step, 0.0))
        for i in range(1, n):
            w[:, i] = phi_step[i - 1] * w[:, i - 1] + innov_scale[i - 1] * eps[:, i]
    else:
        # FFT Moving Average (FFT-MA) on a regular 1D grid for Spherical / Gaussian
        z_min = float(depths_sorted[0])
        z_max = float(depths_sorted[-1])
        span = max(z_max - z_min, 1e-6)
        diffs = np.diff(depths_sorted)
        pos_diffs = diffs[diffs > 1e-6]
        dz_data = (
            float(np.median(pos_diffs)) if pos_diffs.size > 0 else span / max(n - 1, 1)
        )
        dz_grid = min(dz_data, max(a / 12.0, span / 8192.0))
        dz_grid = max(dz_grid, span / 16384.0)
        n_grid = int(np.ceil(span / dz_grid)) + 1
        pad = int(np.ceil(max(2.0 * a, span * 0.25) / dz_grid))
        n_fft = 1
        while n_fft < n_grid + pad:
            n_fft <<= 1

        idx = np.arange(n_fft, dtype=float)
        lags = np.minimum(idx, n_fft - idx) * dz_grid
        cov_seq = _variogram_cov(
            lags, model_norm, nugget=0.0, v_range=a, include_nugget_at_zero=True
        )
        spec = np.maximum(np.fft.rfft(cov_seq).real, 0.0)
        var_spec = float((spec[0] + spec[-1] + 2.0 * np.sum(spec[1:-1])) / float(n_fft))
        if var_spec > 1e-12:
            spec = spec / var_spec
        sqrt_spec = np.sqrt(spec)

        white = rng.standard_normal((m, n_fft))
        w_fft = np.fft.irfft(
            np.fft.rfft(white, axis=1) * sqrt_spec[None, :], n=n_fft, axis=1
        )
        w_grid = w_fft[:, :n_grid]
        z_grid = z_min + np.arange(n_grid, dtype=float) * dz_grid
        w = np.empty((m, n), dtype=float)
        for r_idx in range(m):
            w[r_idx] = np.interp(depths_sorted, z_grid, w_grid[r_idx])

    if c0 > 1e-9:
        noise = rng.standard_normal((m, n))
        return np.sqrt(c1) * w + np.sqrt(c0) * noise
    return w


def simulate_pfield_1d(
    depths: np.ndarray,
    variogram_model: str = "exponential",
    vertical_range: float = 3.0,
    nugget: float = 0.1,
    n_realizations: int = 25,
    seed: int = 42,
    cond_depths: Optional[np.ndarray] = None,
    cond_scores: Optional[np.ndarray] = None,
    aux_scores: Optional[np.ndarray] = None,
    aux_rho: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate vertically correlated 1D probability fields p(z) in (0, 1).

    Supports:
    - Exponential (exact AR(1)), Spherical, and Gaussian 1D variograms.
    - Collocated co-simulation guided by a normal-scored auxiliary log (``aux_scores``).
    - Exact Simple-Kriging conditioning to measured core normal scores (``cond_depths``, ``cond_scores``).

    Returns:
        Tuple ``(p_fields, y_fields)``, each of shape ``(n_realizations, len(depths))``.
    """
    d_arr = np.asarray(depths, dtype=float).ravel()
    n = d_arr.size
    m = max(1, int(n_realizations))
    if n == 0:
        return np.empty((m, 0), dtype=float), np.empty((m, 0), dtype=float)

    order = np.argsort(d_arr)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n)
    d_sorted = d_arr[order]

    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    u_sim = _simulate_unconditional_1d(
        d_sorted,
        variogram_model=variogram_model,
        vertical_range=vertical_range,
        nugget=nugget,
        n_realizations=m,
        rng=rng,
    )

    rho = float(np.clip(aux_rho, -0.92, 0.92))
    mu_aux = np.zeros(n, dtype=float)
    scale_aux = np.ones(n, dtype=float)
    if aux_scores is not None and abs(rho) > 1e-3:
        aux_sorted = np.asarray(aux_scores, dtype=float).ravel()[order]
        ok_aux = np.isfinite(aux_sorted)
        mu_aux[ok_aux] = rho * aux_sorted[ok_aux]
        scale_aux[ok_aux] = float(np.sqrt(max(1.0 - rho * rho, 0.05)))

    y_sim = mu_aux[None, :] + scale_aux[None, :] * u_sim

    # Conditioning by Simple Kriging (Journel's method) to honor core plug measurements
    if cond_depths is not None and cond_scores is not None:
        cd_raw = np.asarray(cond_depths, dtype=float).ravel()
        cs_raw = np.asarray(cond_scores, dtype=float).ravel()
        c_ok = np.isfinite(cd_raw) & np.isfinite(cs_raw)
        if np.any(c_ok):
            cd_v = cd_raw[c_ok]
            cs_v = cs_raw[c_ok]
            # Deduplicate identical conditioning depths by averaging their normal scores
            d_keys = np.round(cd_v, 4)
            uniq_keys, inv_idx = np.unique(d_keys, return_inverse=True)
            cd_u = np.zeros(uniq_keys.size, dtype=float)
            cs_u = np.zeros(uniq_keys.size, dtype=float)
            counts_u = np.zeros(uniq_keys.size, dtype=float)
            np.add.at(cd_u, inv_idx, cd_v)
            np.add.at(cs_u, inv_idx, cs_v)
            np.add.at(counts_u, inv_idx, 1.0)
            cd_u /= counts_u
            cs_u /= counts_u

            # Cap direct global kriging matrix to 500 plugs for speed; otherwise use local K=32
            n_c = cd_u.size
            # Evaluate unconditional simulation at conditioning depths
            y_uncond_at_c = np.empty((m, n_c), dtype=float)
            for r_idx in range(m):
                y_uncond_at_c[r_idx] = np.interp(cd_u, d_sorted, y_sim[r_idx])
            diff_c = cs_u[None, :] - y_uncond_at_c  # (m, n_c)

            # Use a tiny effective nugget for conditioning covariance so exact core tie-points are honored
            cond_nugget = float(np.clip(nugget, 0.0, 0.95)) * 0.25
            a_v = max(float(vertical_range), 1e-4)

            if n_c <= 500:
                h_cc = np.abs(cd_u[:, None] - cd_u[None, :])
                c_cc = _variogram_cov(
                    h_cc,
                    variogram_model,
                    nugget=cond_nugget,
                    v_range=a_v,
                    include_nugget_at_zero=True,
                )
                c_cc[np.diag_indices(n_c)] += 1e-5
                try:
                    c_fac = cho_factor(c_cc, lower=True, check_finite=False)
                    # Solve C_cc @ W = diff_c.T  -> (n_c, m)
                    weights = cho_solve(c_fac, diff_c.T, check_finite=False)
                    # Evaluate C_zc in chunks to keep memory low
                    chunk = 1024
                    for start in range(0, n, chunk):
                        end = min(n, start + chunk)
                        h_zc = np.abs(d_sorted[start:end, None] - cd_u[None, :])
                        c_zc = _variogram_cov(
                            h_zc,
                            variogram_model,
                            nugget=cond_nugget,
                            v_range=a_v,
                            include_nugget_at_zero=True,
                        )
                        y_sim[:, start:end] += (c_zc @ weights).T
                except Exception:
                    # Graceful fallback if covariance matrix is ill-conditioned
                    pass
            else:
                # Local 32-nearest-neighbor Simple Kriging for very dense conditioning sets.
                # Because d_sorted and cd_u are sorted, consecutive depth samples share
                # identical (lo_k, hi_k) neighbor windows; factorize C_cc once per window
                # run and batch-solve all rows in that window.
                k_nn = 32
                if n > 0:
                    pos_arr = np.searchsorted(cd_u, d_sorted)
                    lo_arr = np.maximum(0, pos_arr - k_nn // 2)
                    hi_arr = np.minimum(n_c, lo_arr + k_nn)
                    lo_arr = np.maximum(0, hi_arr - k_nn)
                    changes = (
                        np.flatnonzero(
                            (lo_arr[1:] != lo_arr[:-1]) | (hi_arr[1:] != hi_arr[:-1])
                        )
                        + 1
                    )
                    run_starts = np.concatenate(([0], changes))
                    run_ends = np.concatenate((changes, [n]))
                    max_dist = a_v * 3.0
                    for r_start, r_end in zip(run_starts, run_ends, strict=True):
                        lo_k = int(lo_arr[r_start])
                        hi_k = int(hi_arr[r_start])
                        sub_d = cd_u[lo_k:hi_k]
                        z_run = d_sorted[r_start:r_end]
                        h_zc_full = np.abs(z_run[:, None] - sub_d[None, :])
                        near_mask = np.min(h_zc_full, axis=1) <= max_dist
                        if not np.any(near_mask):
                            continue
                        h_cc = np.abs(sub_d[:, None] - sub_d[None, :])
                        c_cc = _variogram_cov(
                            h_cc,
                            variogram_model,
                            nugget=cond_nugget,
                            v_range=a_v,
                            include_nugget_at_zero=True,
                        )
                        c_cc[np.diag_indices(sub_d.size)] += 1e-5
                        c_zc = _variogram_cov(
                            h_zc_full[near_mask],
                            variogram_model,
                            nugget=cond_nugget,
                            v_range=a_v,
                            include_nugget_at_zero=True,
                        )
                        try:
                            c_fac = cho_factor(c_cc, lower=True, check_finite=False)
                            w_mat = cho_solve(c_fac, c_zc.T, check_finite=False)
                            delta_y = diff_c[:, lo_k:hi_k] @ w_mat
                            if bool(np.all(near_mask)):
                                y_sim[:, r_start:r_end] += delta_y
                            else:
                                near_idx = r_start + np.flatnonzero(near_mask)
                                y_sim[:, near_idx] += delta_y
                        except Exception:
                            continue

    y_out = y_sim[:, inv_order]
    p_out = np.clip(norm.cdf(y_out), 1e-5, 1.0 - 1e-5)
    return p_out, y_out


def _calc_lorenz_coeff(phi: np.ndarray, perm: np.ndarray) -> Optional[float]:
    """Compute Lorenz heterogeneity coefficient Lc in [0, 1] from porosity & permeability."""
    p_a = np.asarray(phi, dtype=float).ravel()
    k_a = np.asarray(perm, dtype=float).ravel()
    ok = np.isfinite(p_a) & (p_a > 0) & np.isfinite(k_a) & (k_a > 0)
    if int(ok.sum()) < 3:
        return None
    p_v = p_a[ok]
    k_v = k_a[ok]
    # Sort descending by permeability-to-porosity ratio (k/phi)
    order = np.argsort(-(k_v / p_v))
    p_ord = p_v[order]
    k_ord = k_v[order]
    storage_cdf = np.concatenate(([0.0], np.cumsum(p_ord) / np.sum(p_ord)))
    flow_cdf = np.concatenate(([0.0], np.cumsum(k_ord) / np.sum(k_ord)))
    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    if trapz_fn is None:
        return None
    auc = float(trapz_fn(flow_cdf, storage_cdf))
    return round(float(np.clip((auc - 0.5) / 0.5, 0.0, 1.0)), 4)


def compute_cloud_qc_metrics(
    phi_core: np.ndarray,
    k_core: np.ndarray,
    k_sim: np.ndarray,
    phi_sim: Optional[np.ndarray] = None,
    k_p10_at_core: Optional[np.ndarray] = None,
    k_p50_at_core: Optional[np.ndarray] = None,
    k_p90_at_core: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute geostatistical distribution & heterogeneity QC metrics for Cloud Transform.

    Compares the reference (core/training) permeability distribution against the
    simulated cloud-transformed permeability distribution.
    """
    p_c = np.asarray(phi_core, dtype=float).ravel()
    k_c = np.asarray(k_core, dtype=float).ravel()
    k_s = np.asarray(k_sim, dtype=float).ravel()

    ok_c = np.isfinite(p_c) & (p_c > 0) & np.isfinite(k_c) & (k_c > 0)
    ok_s = np.isfinite(k_s) & (k_s > 0)

    log_c = np.log10(np.clip(k_c[ok_c], 1e-6, None))
    log_s = np.log10(np.clip(k_s[ok_s], 1e-6, None))

    var_core = float(np.var(log_c)) if log_c.size >= 2 else None
    var_sim = float(np.var(log_s)) if log_s.size >= 2 else None
    variance_ratio = (
        round(var_sim / var_core, 4)
        if (var_core is not None and var_sim is not None and var_core > 1e-9)
        else None
    )
    mean_log_bias = (
        round(float(np.mean(log_s) - np.mean(log_c)), 4)
        if (log_c.size >= 1 and log_s.size >= 1)
        else None
    )

    ks_stat: Optional[float] = None
    ks_pvalue: Optional[float] = None
    if log_c.size >= 3 and log_s.size >= 3:
        ks_res = ks_2samp(log_c, log_s)
        ks_stat = round(float(ks_res.statistic), 4)
        ks_pvalue = round(float(ks_res.pvalue), 4)

    lorenz_core = _calc_lorenz_coeff(p_c[ok_c], k_c[ok_c])
    lorenz_sim: Optional[float] = None
    if phi_sim is not None:
        p_s = np.asarray(phi_sim, dtype=float).ravel()
        if p_s.size == k_s.size:
            lorenz_sim = _calc_lorenz_coeff(p_s, k_s)

    p10_p90_coverage: Optional[float] = None
    if k_p10_at_core is not None and k_p90_at_core is not None:
        p10_a = np.asarray(k_p10_at_core, dtype=float).ravel()
        p90_a = np.asarray(k_p90_at_core, dtype=float).ravel()
        if p10_a.size == k_c.size and p90_a.size == k_c.size:
            cov_ok = ok_c & np.isfinite(p10_a) & np.isfinite(p90_a)
            if int(cov_ok.sum()) >= 1:
                inside = (k_c[cov_ok] >= p10_a[cov_ok]) & (k_c[cov_ok] <= p90_a[cov_ok])
                p10_p90_coverage = round(float(np.mean(inside)), 4)

    r2_p50: Optional[float] = None
    rmse_p50: Optional[float] = None
    if k_p50_at_core is not None:
        p50_a = np.asarray(k_p50_at_core, dtype=float).ravel()
        if p50_a.size == k_c.size:
            ok_p50 = ok_c & np.isfinite(p50_a) & (p50_a > 0)
            if int(ok_p50.sum()) >= 2:
                lt = np.log10(np.clip(k_c[ok_p50], 1e-6, None))
                lp = np.log10(np.clip(p50_a[ok_p50], 1e-6, None))
                ss_res = float(np.sum((lt - lp) ** 2))
                ss_tot = float(np.sum((lt - np.mean(lt)) ** 2))
                r2_p50 = round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-12 else 0.0
                rmse_p50 = round(float(np.sqrt(ss_res / int(ok_p50.sum()))), 4)

    # Binned histogram & empirical CDF for Core vs Simulated log10(K)
    hist_payload: Dict[str, List[float]] = {
        "log_k_centers": [],
        "core_density": [],
        "sim_density": [],
        "core_cdf": [],
        "sim_cdf": [],
    }
    if log_c.size >= 2 and log_s.size >= 2:
        lo_x = float(min(np.percentile(log_c, 1), np.percentile(log_s, 1))) - 0.15
        hi_x = float(max(np.percentile(log_c, 99), np.percentile(log_s, 99))) + 0.15
        if hi_x - lo_x < 0.2:
            lo_x -= 0.5
            hi_x += 0.5
        n_hist = 24
        edges = np.linspace(lo_x, hi_x, n_hist + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        c_dens, _ = np.histogram(log_c, bins=edges, density=True)
        s_dens, _ = np.histogram(log_s, bins=edges, density=True)
        c_cdf = np.searchsorted(np.sort(log_c), centers, side="right") / float(
            log_c.size
        )
        s_cdf = np.searchsorted(np.sort(log_s), centers, side="right") / float(
            log_s.size
        )
        hist_payload = {
            "log_k_centers": [round(float(v), 4) for v in centers],
            "core_density": [round(float(v), 4) for v in c_dens],
            "sim_density": [round(float(v), 4) for v in s_dens],
            "core_cdf": [round(float(v), 4) for v in c_cdf],
            "sim_cdf": [round(float(v), 4) for v in s_cdf],
        }

    return {
        "core_count": int(log_c.size),
        "sim_count": int(log_s.size),
        "core_log_std": round(float(np.sqrt(var_core)), 4)
        if var_core is not None
        else None,
        "sim_log_std": round(float(np.sqrt(var_sim)), 4)
        if var_sim is not None
        else None,
        "variance_ratio": variance_ratio,
        "mean_log_bias": mean_log_bias,
        "ks_stat": ks_stat,
        "ks_pvalue": ks_pvalue,
        "lorenz_core": lorenz_core,
        "lorenz_sim": lorenz_sim,
        "p10_p90_coverage": p10_p90_coverage,
        "r2_p50": r2_p50,
        "rmse_p50": rmse_p50,
        "histogram": hist_payload,
    }


__all__ = [
    "CLOUD_ESTIMATORS",
    "VARIOGRAM_MODELS",
    "CloudTransformModel",
    "compute_cloud_qc_metrics",
    "fit_cloud_transform",
    "fit_vertical_variogram",
    "normal_score_transform",
    "simulate_pfield_1d",
]
