"""Probabilistic uncertainty analysis and Latin Hypercube Monte Carlo engine for quick_pp.

This module promotes volumetric uncertainty and log-level petrophysical parameter uncertainty
into a core module using Latin Hypercube Sampling (`scipy.stats.qmc.LatinHypercube`).

Key capabilities:
1. `mc_volumetric_uncertainty`: Vectorized Latin Hypercube Monte Carlo simulation on
   zone/reservoir volumetric parameters (area, thickness, porosity, water saturation,
   volume factor, recovery factor) with P10/P50/P90 statistics and optional plotting.
2. `run_log_uncertainty`: Log-level Latin Hypercube petrophysical uncertainty propagation
   over uncertain parameters ($a, m, n, R_w, \\rho_{ma}, \\rho_{sh}$) across `Carbonate` or
   `SandSiltClay` lithology/porosity models and `waxman_smits_saturation` / `archie_saturation`,
   outputting P10 / P50 / P90 CPI log curves (`SW_P10`, `SW_P50`, `SW_P90`, `SWT_P10`,
   `SWT_P50`, `SWT_P90`, `PHIT_P10`, `PHIT_P50`, `PHIT_P90`, `VCLAY_P10`, `VCLAY_P50`,
   `VCLAY_P90`, `BVHC_P10`, `BVHC_P50`, `BVHC_P90`).
3. `calc_stochastic_reservoir_summary`: Combines log-level Latin Hypercube realizations
   with `calc_reservoir_summary` and volumetric Monte Carlo to output P10 / P50 / P90
   zone-level reservoir summary metrics and in-place volumes.
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import (
    lognorm,
    norm,
    qmc,
    rankdata,
    spearmanr,
    triang,
    truncnorm,
    uniform,
)

from quick_pp import logger
from quick_pp.config import Config
from quick_pp.lithology import gr_index
from quick_pp.porosity import (
    density_porosity,
    effective_porosity,
    estimate_shale_porosity,
    normalize_volumetric,
)
from quick_pp.saturation import (
    archie_saturation,
    dual_water_saturation,
    estimate_b_waxman_smits,
    estimate_qv,
    estimate_rw_temperature_salinity,
    estimate_rwb,
    formation_temperature_c,
    swe_from_swt,
)
from quick_pp.utils import length_a_b, line_intersection, min_max_line, remove_outliers

MAX_MC_VOLUMETRIC_TRIALS = 50_000
MAX_MC_LOG_REALIZATIONS = 250


def _clamp_mc_volumetric_trials(n_try: int) -> int:
    raw_cap = os.environ.get("QPP_MAX_MC_VOLUMETRIC_TRIALS", "").strip()
    cap = max(100, int(raw_cap)) if raw_cap.isdigit() else MAX_MC_VOLUMETRIC_TRIALS
    return max(10, min(int(n_try), cap))


def _clamp_mc_log_realizations(n_samples: int) -> int:
    raw_cap = os.environ.get("QPP_MAX_MC_LOG_REALIZATIONS", "").strip()
    cap = max(10, int(raw_cap)) if raw_cap.isdigit() else MAX_MC_LOG_REALIZATIONS
    return max(5, min(int(n_samples), cap))


DEFAULT_LOG_PARAM_BOUNDS: Dict[str, Tuple[float, ...]] = {
    "a": (0.8, 1.2, 1.0, 0.1),
    "m": (1.8, 2.2, 2.0, 0.1),
    "n": (1.8, 2.2, 2.0, 0.1),
    "rw": (0.02, 0.15, 0.08, 0.03),
    "rho_ma": (2.63, 2.75, 2.68, 0.03),
    "rho_sh": (2.55, 2.78, 2.68, 0.05),
}


def _map_qmc_column(
    u: np.ndarray,
    bound: Union[Tuple[float, ...], List[float], Dict[str, Any], float, int],
) -> np.ndarray:
    """Map a 1D unit-hypercube sample `u` in [0, 1] to a target distribution defined by `bound`.

    Supported `bound` formats:
      - float or int, or 1-tuple `(val,)`: deterministic constant `val`
      - 2-tuple `(min, max)`: uniform distribution on `[min, max]` (if `min == max`, constant)
      - 3-tuple `(min, mode, max)`: triangular distribution on `[min, max]` peaking at `mode`
      - 4-tuple `(min, max, mean, std)`: truncated normal distribution on `[min, max]`
      - dict with `"dist"` in `{"uniform", "normal", "triangular", "lognormal", "constant"}`:
        * `{"dist": "triangular", "min": lo, "mode": mode, "max": hi}`
        * `{"dist": "lognormal", "mean": mu, "std": sigma, "min": lo?, "max": hi?}`
        * `{"dist": "normal", "min": lo, "max": hi, "mean": mu, "std": sigma}`
        * `{"dist": "uniform", "min": lo, "max": hi}`
    """
    if isinstance(bound, (int, float, np.number)):
        return np.full_like(u, float(bound), dtype=float)

    if isinstance(bound, dict):
        dist_kind = str(bound.get("dist", "uniform")).strip().lower()
        if dist_kind == "constant":
            return np.full_like(u, float(bound["value"]), dtype=float)
        if dist_kind == "uniform":
            lo, hi = float(bound["min"]), float(bound["max"])
            if hi <= lo:
                return np.full_like(u, lo, dtype=float)
            return uniform.ppf(u, loc=lo, scale=hi - lo)
        if dist_kind == "triangular":
            lo = float(bound["min"])
            hi = float(bound["max"])
            mode = float(bound.get("mode", 0.5 * (lo + hi)))
            if hi <= lo:
                return np.full_like(u, lo, dtype=float)
            c = float(np.clip((mode - lo) / (hi - lo), 0.0, 1.0))
            return triang.ppf(u, c, loc=lo, scale=hi - lo)
        if dist_kind == "lognormal":
            mean = float(bound["mean"])
            std = float(bound["std"])
            if mean <= 0:
                raise ValueError(
                    f"Lognormal distribution requires mean > 0, got {mean}."
                )
            if std <= 0:
                vals = np.full_like(u, mean, dtype=float)
            else:
                sigma2 = float(np.log(1.0 + (std / mean) ** 2))
                sigma = float(np.sqrt(sigma2))
                mu_log = float(np.log(mean) - 0.5 * sigma2)
                vals = lognorm.ppf(u, s=sigma, scale=np.exp(mu_log))
            lo_opt = bound.get("min")
            hi_opt = bound.get("max")
            if lo_opt is not None or hi_opt is not None:
                vals = np.clip(
                    vals,
                    float(lo_opt) if lo_opt is not None else -np.inf,
                    float(hi_opt) if hi_opt is not None else np.inf,
                )
            return vals
        if dist_kind in ("normal", "truncnorm"):
            lo, hi = float(bound["min"]), float(bound["max"])
            mean, std = float(bound["mean"]), float(bound["std"])
            if hi <= lo or std <= 0:
                return np.full_like(u, np.clip(mean, lo, hi), dtype=float)
            return truncnorm.ppf(
                u, (lo - mean) / std, (hi - mean) / std, loc=mean, scale=std
            )
        raise ValueError(
            f"Unsupported distribution kind {dist_kind!r} in bound spec {bound!r}."
        )

    b = tuple(float(x) for x in bound)
    if len(b) == 1:
        return np.full_like(u, b[0], dtype=float)
    if len(b) == 2:
        low, high = b
        if high <= low:
            return np.full_like(u, low, dtype=float)
        return uniform.ppf(u, loc=low, scale=high - low)
    if len(b) == 3:
        low, mode, high = b
        if high <= low:
            return np.full_like(u, low, dtype=float)
        c = float(np.clip((mode - low) / (high - low), 0.0, 1.0))
        return triang.ppf(u, c, loc=low, scale=high - low)
    if len(b) == 4:
        low, high, mean, std = b
        if high <= low or std <= 0:
            return np.full_like(u, np.clip(mean, low, high), dtype=float)
        a_trans = (low - mean) / std
        b_trans = (high - mean) / std
        return truncnorm.ppf(u, a_trans, b_trans, loc=mean, scale=std)

    raise ValueError(
        f"Invalid parameter bound format {bound!r}. Expected scalar, (min, max), "
        "(min, mode, max), (min, max, mean, std), or distribution dict."
    )


def apply_iman_conover_correlation(
    samples_df: pd.DataFrame,
    correlations: Dict[Tuple[str, str], float],
    seed: Optional[int] = 42,
) -> pd.DataFrame:
    """Induce target Spearman rank correlations across columns using Iman & Conover (1982).

    Preserves each column's exact marginal distribution by reordering values to match
    the ranks of Cholesky-correlated van der Waerden normal scores.

    Assumptions:
        - Input columns represent continuous marginal samples with finite values;
          constant columns are left unchanged.
        - Target Spearman rank-correlation matrix is symmetrized and clamped to
          ``[-0.999, 0.999]``; non-positive-definite matrices are repaired via
          eigenvalue flooring before Cholesky factorization.
        - Exact target rank correlation is approximated asymptotically; small
          sample sizes (``n < 20``) show sampling variance around the target.

    References:
        Iman, R.L. and Conover, W.J. (1982). A Distribution-Free Approach to
        Inducing Rank Correlation Among Input Variables. Communications in
        Statistics - Simulation and Computation, 11(3), 311-334.
    """
    if samples_df.empty or not correlations:
        return samples_df

    cols = list(samples_df.columns)
    d = len(cols)
    n = len(samples_df)
    if d < 2 or n < 3:
        return samples_df

    col_idx = {c: i for i, c in enumerate(cols)}
    target_C = np.eye(d, dtype=float)
    active = False
    for (c1, c2), rho in correlations.items():
        if c1 in col_idx and c2 in col_idx and c1 != c2:
            r_val = float(np.clip(rho, -0.999, 0.999))
            i, j = col_idx[c1], col_idx[c2]
            target_C[i, j] = r_val
            target_C[j, i] = r_val
            active = True
    if not active:
        return samples_df

    eigvals, eigvecs = np.linalg.eigh(target_C)
    if np.min(eigvals) <= 1e-8:
        eigvals = np.maximum(eigvals, 1e-6)
        target_C = eigvecs @ np.diag(eigvals) @ eigvecs.T
        inv_d = 1.0 / np.sqrt(np.diag(target_C))
        target_C = target_C * np.outer(inv_d, inv_d)
        np.fill_diagonal(target_C, 1.0)

    P = np.linalg.cholesky(target_C)

    rng = np.random.default_rng(seed)
    base_scores = norm.ppf(np.arange(1, n + 1, dtype=float) / (n + 1.0))
    R_mat = np.empty((n, d), dtype=float)
    for j in range(d):
        R_mat[:, j] = rng.permutation(base_scores)

    T_emp = np.corrcoef(R_mat, rowvar=False)
    try:
        Q = np.linalg.cholesky(T_emp)
        R_star = R_mat @ np.linalg.solve(Q.T, P.T)
    except np.linalg.LinAlgError:
        R_star = R_mat @ P.T

    out = samples_df.copy()
    for j, c in enumerate(cols):
        vals = out[c].to_numpy(dtype=float)
        if np.all(vals == vals[0]):
            continue
        sorted_vals = np.sort(vals)
        target_ranks = rankdata(R_star[:, j], method="ordinal").astype(int) - 1
        out[c] = sorted_vals[target_ranks]
    return out


def sample_lhs_parameters(
    param_bounds: Dict[
        str, Union[Tuple[float, ...], List[float], Dict[str, Any], float]
    ],
    n_samples: int = 100,
    seed: Optional[int] = 42,
    correlations: Optional[Dict[Tuple[str, str], float]] = None,
) -> pd.DataFrame:
    """Generate Latin Hypercube samples for a dictionary of parameter bounds,
    with optional Iman-Conover (1982) rank correlation across parameters.

    Assumptions:
        - Unit-hypercube draws are mapped independently via inverse CDFs to each
          specified marginal distribution (uniform, triangular, truncated normal,
          lognormal, or constant), clipped to ``[1e-9, 1 - 1e-9]`` to avoid
          infinite quantiles.
        - When ``correlations`` is provided, rank ordering is applied afterward
          without altering any column's marginal distribution.

    References:
        McKay, M.D., Beckman, R.J., and Conover, W.J. (1979). A Comparison of
        Three Methods for Selecting Values of Input Variables in the Analysis of
        Output from a Computer Code. Technometrics, 21(2), 239-245.
        Iman, R.L. and Conover, W.J. (1982). A Distribution-Free Approach to
        Inducing Rank Correlation Among Input Variables. Communications in
        Statistics - Simulation and Computation, 11(3), 311-334.
    """
    names = list(param_bounds.keys())
    d = len(names)
    if d == 0 or n_samples <= 0:
        return pd.DataFrame(columns=names)

    sampler = qmc.LatinHypercube(d=d, seed=seed)
    u_matrix = sampler.random(n=n_samples)
    u_matrix = np.clip(u_matrix, 1e-9, 1.0 - 1e-9)

    samples = {}
    for idx, name in enumerate(names):
        samples[name] = _map_qmc_column(u_matrix[:, idx], param_bounds[name])

    df = pd.DataFrame(samples)
    if correlations:
        df = apply_iman_conover_correlation(df, correlations, seed=seed)
    return df


def mc_volumetric_uncertainty(
    area_bound: Union[Tuple[float, ...], Dict[str, Any], float],
    thickness_bound: Union[Tuple[float, ...], Dict[str, Any], float],
    porosity_bound: Union[Tuple[float, ...], Dict[str, Any], float],
    water_saturation_bound: Union[Tuple[float, ...], Dict[str, Any], float],
    volume_factor_bound: Union[Tuple[float, ...], Dict[str, Any], float],
    recovery_factor_bound: Optional[
        Union[Tuple[float, ...], Dict[str, Any], float]
    ] = None,
    n_try: int = 10000,
    percentile: Optional[List[float]] = None,
    seed: Optional[int] = 42,
    plot: bool = False,
    *,
    fluid_type: str = "oil",
    ntg_bound: Optional[Union[Tuple[float, ...], Dict[str, Any], float]] = None,
    contact_depth_bound: Optional[
        Union[Tuple[float, ...], Dict[str, Any], float]
    ] = None,
    top_structure_depth_ft: Optional[float] = None,
    correlations: Optional[Dict[Tuple[str, str], float]] = None,
) -> Dict[str, Any]:
    """Latin Hypercube Monte Carlo simulation for STOIIP (MMbbl) or GIIP (Bscf) uncertainty.

    Supports:
      - Uniform, triangular, truncated-normal, and lognormal marginal distributions
      - Iman-Conover (1982) rank correlation (e.g., negative ``porosity``–``water_saturation`` correlation)
      - Net-to-Gross (``ntg_bound``) scaling
      - Fluid contact depth uncertainty (``contact_depth_bound`` + ``top_structure_depth_ft``)
      - Oil STOIIP (``7758 * A * h * NTG * phi * (1 - Sw) / Bo * RF * 1e-6`` MMbbl) and
        Gas GIIP (``43560 * A * h * NTG * phi * (1 - Sw) / Bg * RF * 1e-9`` Bscf)

    Assumptions:
        - Field-unit inputs: ``area`` in acres, ``thickness`` in ft, ``ntg``,
          ``porosity``, ``water_saturation``, and ``recovery_factor`` in fraction
          (``v/v``, clipped to ``[0, 1]``), ``Bo`` in rb/stb, ``Bg`` in rcf/scf.
        - Outputs are STOIIP in ``MMbbl`` for ``fluid_type='oil'`` and GIIP in
          ``Bscf`` for ``fluid_type='gas'``; reported percentiles (``P10/P50/P90``)
          are statistical quantiles of the simulated sample array.
        - Parameter dependence (e.g., negative ``phi``–``Sw`` correlation) is
          captured only when explicitly passed via ``correlations``.

    References:
        SPE, WPC, AAPG, SPEE, SEG, SPWLA, and EAGE (2018). Petroleum Resources
        Management System (PRMS), Version 1.01.
        McKay, M.D., Beckman, R.J., and Conover, W.J. (1979). A Comparison of
        Three Methods for Selecting Values of Input Variables in the Analysis of
        Output from a Computer Code. Technometrics, 21(2), 239-245.
        Iman, R.L. and Conover, W.J. (1982). A Distribution-Free Approach to
        Inducing Rank Correlation Among Input Variables. Communications in
        Statistics - Simulation and Computation, 11(3), 311-334.
    """
    n_try = _clamp_mc_volumetric_trials(n_try)
    percentile = percentile or [10, 50, 90]
    ftype = str(fluid_type or "oil").strip().lower()
    if ftype not in ("oil", "gas"):
        raise ValueError(f"fluid_type must be 'oil' or 'gas', got {fluid_type!r}.")

    param_spec: Dict[str, Any] = {
        "area": area_bound,
        "thickness": thickness_bound,
        "ntg": ntg_bound if ntg_bound is not None else 1.0,
        "porosity": porosity_bound,
        "water_saturation": water_saturation_bound,
        "volume_factor": volume_factor_bound,
        "recovery_factor": recovery_factor_bound
        if recovery_factor_bound is not None
        else 1.0,
    }
    if contact_depth_bound is not None:
        param_spec["contact_depth"] = contact_depth_bound

    samples_df = sample_lhs_parameters(
        param_spec, n_samples=n_try, seed=seed, correlations=correlations
    )
    area = np.maximum(0.0, samples_df["area"].to_numpy(dtype=float))
    thickness = np.maximum(0.0, samples_df["thickness"].to_numpy(dtype=float))
    ntg = np.clip(samples_df["ntg"].to_numpy(dtype=float), 0.0, 1.0)
    if contact_depth_bound is not None:
        contact_d = samples_df["contact_depth"].to_numpy(dtype=float)
        if top_structure_depth_ft is not None:
            column_h = np.maximum(0.0, contact_d - float(top_structure_depth_ft))
            thickness = np.minimum(thickness, column_h)
        else:
            thickness = np.maximum(
                0.0, thickness + (contact_d - float(np.median(contact_d)))
            )

    porosity = np.clip(samples_df["porosity"].to_numpy(dtype=float), 0.0, 1.0)
    water_saturation = np.clip(
        samples_df["water_saturation"].to_numpy(dtype=float), 0.0, 1.0
    )
    volume_factor = np.maximum(1e-6, samples_df["volume_factor"].to_numpy(dtype=float))
    recovery_factor = np.clip(
        samples_df["recovery_factor"].to_numpy(dtype=float), 0.0, 1.0
    )

    if ftype == "gas":
        volumes = (
            43560.0
            * area
            * thickness
            * ntg
            * porosity
            * (1.0 - water_saturation)
            / volume_factor
            * recovery_factor
            * 1e-9
        )
        unit_label = "Bscf"
    else:
        volumes = (
            (43560.0 * 0.1781)
            * area
            * thickness
            * ntg
            * porosity
            * (1.0 - water_saturation)
            / volume_factor
            * recovery_factor
            * 1e-6
        )
        unit_label = "MMbbl"

    achieved_corrs: Dict[str, float] = {}
    if correlations:
        for c1, c2 in correlations:
            if c1 in samples_df.columns and c2 in samples_df.columns:
                r_sp, _ = spearmanr(samples_df[c1], samples_df[c2])
                if np.isfinite(r_sp):
                    achieved_corrs[f"{c1}__{c2}"] = round(float(r_sp), 4)

    pct_values = np.percentile(volumes, percentile)
    pct_dict = {
        f"P{int(p)}": float(val) for p, val in zip(percentile, pct_values, strict=True)
    }

    logger.info(
        f"LHS Monte Carlo volumetric simulation ({n_try} trials, {ftype.upper()}) - "
        f"Mean: {np.mean(volumes):.2f} {unit_label}, Std: {np.std(volumes):.2f} {unit_label}, "
        f"Percentiles: {pct_dict}"
    )

    if plot:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(
            volumes,
            density=True,
            bins="auto",
            alpha=0.7,
            color="steelblue",
            edgecolor="black",
        )
        ax.set_title(f"LHS {ftype.upper()} Volume Estimation ({n_try} realizations)")
        ax.set_xlabel(f"Volume ({unit_label})")
        for p, val in zip(percentile, pct_values, strict=True):
            ax.axvline(
                x=val,
                color="r",
                linestyle="dashed",
                label=f"P{int(p)}: {val:.2f} {unit_label}",
            )
        ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
        fig.tight_layout()
        plt.show()

    return {
        "volumes": volumes,
        "fluid_type": ftype,
        "unit": unit_label,
        "area": area,
        "thickness": thickness,
        "ntg": ntg,
        "porosity": porosity,
        "water_saturation": water_saturation,
        "volume_factor": volume_factor,
        "recovery_factor": recovery_factor,
        "achieved_correlations": achieved_corrs,
        "percentiles": pct_dict,
        "mean": float(np.mean(volumes)),
        "std": float(np.std(volumes)),
    }


def _bound_center(bound: Union[Tuple[float, ...], List[float], float, int]) -> float:
    """Return the nominal center (mean / midpoint / scalar) of a parameter bound spec."""
    if isinstance(bound, (int, float, np.number)):
        return float(bound)
    b = tuple(float(x) for x in bound)
    if len(b) == 1:
        return b[0]
    if len(b) == 2:
        return 0.5 * (b[0] + b[1])
    if len(b) >= 4:
        return b[2]
    return b[0]


def _vectorized_waxman_smits_saturation(
    rt: np.ndarray,
    rw: np.ndarray,
    phit: np.ndarray,
    Qv: Optional[np.ndarray] = None,
    B: Optional[np.ndarray] = None,
    a: Union[np.ndarray, float] = 1.0,
    m: Union[np.ndarray, float] = 2.0,
    n: Union[np.ndarray, float] = 2.0,
    n_iter: int = 40,
    clip_upper: Optional[float] = 1.0,
) -> np.ndarray:
    """Fast, vectorized Waxman-Smits saturation solver without tqdm overhead for 1D or 2D arrays.

    Solves the Waxman-Smits equation (with tortuosity factor `a`):
        $$S_w^n + R_w B Q_v S_w^{n-1} - \\frac{a R_w}{\\phi_t^m R_t} = 0$$
    """
    rt_arr = np.asarray(rt, dtype=float)
    rw_arr = np.asarray(rw, dtype=float)
    phit_arr = np.asarray(phit, dtype=float)
    a_arr = np.asarray(a, dtype=float)
    m_arr = np.asarray(m, dtype=float)
    n_arr = np.asarray(n, dtype=float)

    safe_rw = np.where((rw_arr > 1e-6) & np.isfinite(rw_arr), rw_arr, 0.08)
    safe_rt = np.where((rt_arr > 1e-6) & np.isfinite(rt_arr), rt_arr, 1.0)
    safe_phit = np.where((phit_arr > 1e-4) & np.isfinite(phit_arr), phit_arr, 1e-4)

    if B is None:
        B_arr = (1.0 - 0.83 * np.exp(-0.5 / safe_rw)) * 3.83
    else:
        B_arr = np.asarray(B, dtype=float)
        B_arr = np.where(
            np.isfinite(B_arr), B_arr, (1.0 - 0.83 * np.exp(-0.5 / safe_rw)) * 3.83
        )

    if Qv is None:
        Qv_arr = np.full_like(safe_phit, 0.3, dtype=float)
    else:
        Qv_arr = np.asarray(Qv, dtype=float)
        Qv_arr = np.where(np.isfinite(Qv_arr) & (Qv_arr >= 0.0), Qv_arr, 0.3)

    rhs = a_arr * (safe_phit ** (-m_arr)) * safe_rw / safe_rt
    bq_term = safe_rw * B_arr * Qv_arr
    # Closed-form quadratic root for standard n = 2.0 (Waxman & Smits, 1968):
    # Sw^2 + (Rw * B * Qv) * Sw - rhs = 0  =>  Sw = (-b + sqrt(b^2 + 4*rhs)) / 2
    if np.all(np.abs(n_arr - 2.0) < 1e-6):
        disc = np.maximum(bq_term * bq_term + 4.0 * np.maximum(rhs, 0.0), 0.0)
        swt = 0.5 * (-bq_term + np.sqrt(disc))
    elif clip_upper is None:
        # Guaranteed bracketed bisection supporting unclipped Sw > 1.0 for ratio anchoring
        lo = np.zeros_like(rhs, dtype=float)
        hi = np.clip(
            np.maximum(
                2.0,
                np.power(np.maximum(rhs, 1e-12), 1.0 / np.maximum(n_arr, 0.5)) * 1.1,
            ),
            1.0,
            10.0,
        )
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            fx = (mid**n_arr) + bq_term * (mid ** (n_arr - 1.0)) - rhs
            lo = np.where(fx < 0.0, mid, lo)
            hi = np.where(fx < 0.0, hi, mid)
        swt = 0.5 * (lo + hi)
    else:
        swt = np.ones_like(rhs, dtype=float)
        swt_i = np.zeros_like(rhs, dtype=float)
        for _ in range(n_iter):
            fx = (swt**n_arr) + bq_term * (swt ** (n_arr - 1.0)) - rhs
            delta_sat = np.abs(swt - swt_i) * 0.5
            swt_i = swt
            swt = np.where(fx < 0.0, swt + delta_sat, swt - delta_sat)

    invalid_mask = ~(
        (rt_arr > 0) & np.isfinite(rt_arr) & (phit_arr > 1e-3) & np.isfinite(phit_arr)
    )
    if clip_upper is None:
        swt = np.where(invalid_mask, 1.0, np.clip(swt, 1e-4, 10.0))
    else:
        swt = np.where(invalid_mask, 1.0, np.clip(swt, 0.0, float(clip_upper)))
    return swt


def _vectorized_carbonate_neu_den(
    nphi: np.ndarray,
    rhob: np.ndarray,
    vsh_gr: np.ndarray,
    dry_calc_point: Tuple[float, float],
    dry_dolo_point: Tuple[float, float],
    dry_clay_point: Tuple[float, float],
    fluid_point: Tuple[float, float],
    carbonate_model: str = "double",
    carbonate_type: str = "limestone",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Carbonate lithology estimation for a single realization `(nphi, rhob)`."""
    vcld = np.clip(np.asarray(vsh_gr, dtype=float), 0.0, 1.0)
    if carbonate_model == "single":
        vcarb = 1.0 - vcld
        if carbonate_type == "dolostone":
            return vcld, np.zeros_like(vcld), vcarb
        return vcld, vcarb, np.zeros_like(vcld)

    A = dry_calc_point
    C = dry_dolo_point
    D = fluid_point
    dx = float(C[0]) - float(A[0])
    dy = float(C[1]) - float(A[1])
    denom = dx * dx + dy * dy
    if denom <= 1e-12:
        denom = 1.0

    var_x, var_y = line_intersection((A, C), (D, (nphi, rhob)))
    t = ((var_x - float(A[0])) * dx + (var_y - float(A[1])) * dy) / denom
    vdolo_frac = np.clip(t, 0.0, 1.0)
    vdolo_raw = np.where(np.isfinite(vdolo_frac), vdolo_frac, 0.5)
    vcalc_raw = np.where(np.isfinite(vdolo_frac), 1.0 - vdolo_frac, 0.5)
    vcalc = vcalc_raw * (1.0 - vcld)
    vdolo = vdolo_raw * (1.0 - vcld)
    return vcld, vcalc, vdolo


def _vectorized_ssc_neu_den(
    nphi: np.ndarray,
    rhob: np.ndarray,
    dry_sand_point: Tuple[float, float],
    dry_silt_point: Tuple[float, float],
    dry_clay_point: Tuple[float, float],
    fluid_point: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized SandSiltClay (modified Kuttan) lithology estimation for a single realization."""
    A = dry_sand_point
    B = dry_silt_point
    C = dry_clay_point
    D = fluid_point

    rock_len = float(length_a_b(A, C))
    reservoir_intersection = line_intersection((A, C), (D, B))
    if not all(np.isfinite(coord) for coord in reservoir_intersection):
        raise ValueError(
            "Cannot calculate reservoir length: fluid-silt line does not "
            "intersect the sand-clay line"
        )
    res_len = float(length_a_b(A, reservoir_intersection))
    if rock_len <= 1e-9:
        rock_len = 1.0
    res_ratio = np.clip(res_len / rock_len, 1e-6, 1.0 - 1e-6)
    res_len_eff = rock_len * res_ratio
    non_res_len_eff = rock_len * (1.0 - res_ratio)

    var_x, var_y = line_intersection((A, C), (D, (nphi, rhob)))
    proj_len = np.sqrt((var_x - A[0]) ** 2 + (var_y - A[1]) ** 2)
    pt_ratio = proj_len / rock_len

    siltclayratio = 0.25
    in_res = pt_ratio <= res_ratio

    vsand = np.where(in_res, (-proj_len / res_len_eff) + 1.0, 0.0)
    vsilt = np.where(
        in_res,
        (siltclayratio / res_len_eff) * proj_len,
        (-siltclayratio / non_res_len_eff) * proj_len
        + (rock_len * siltclayratio / non_res_len_eff),
    )
    vcld = np.where(
        in_res,
        ((1.0 - siltclayratio) / res_len_eff) * proj_len,
        (siltclayratio / non_res_len_eff) * proj_len
        + (1.0 - (siltclayratio * rock_len / non_res_len_eff)),
    )

    vsand = np.clip(np.nan_to_num(vsand, nan=0.0), 0.0, 1.0)
    vsilt = np.clip(np.nan_to_num(vsilt, nan=0.0), 0.0, 1.0)
    vcld = np.clip(np.nan_to_num(vcld, nan=0.0), 0.0, 1.0)
    total = vsand + vsilt + vcld
    valid_tot = total > 1e-9
    vsand = np.where(valid_tot, vsand / total, 0.0)
    vsilt = np.where(valid_tot, vsilt / total, 0.0)
    vcld = np.where(valid_tot, vcld / total, 1.0)
    return vsand, vsilt, vcld


def run_log_uncertainty(
    df: pd.DataFrame,
    model: str = "ssc",
    saturation_method: str = "waxman_smits",
    n_samples: int = 100,
    param_bounds: Optional[
        Dict[str, Union[Tuple[float, ...], List[float], float]]
    ] = None,
    carbonate_model: str = "double",
    carbonate_type: str = "limestone",
    temp_grad: Optional[Union[np.ndarray, float]] = None,
    water_salinity: Optional[Union[np.ndarray, float]] = None,
    rw_baseline: Optional[np.ndarray] = None,
    rw_rel_uncertainty: Optional[Union[np.ndarray, float]] = None,
    seed: Optional[int] = 42,
    return_realizations: bool = False,
    anchor_to_interpreted: bool = True,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, np.ndarray]]]:
    """Run Latin Hypercube petrophysical uncertainty propagation across well log intervals.

    Extends the Latin Hypercube engine to log-level petrophysical parameter uncertainty
    ($a, m, n, R_w, \\rho_{ma}, \\rho_{sh}$), running `n_samples` (default 100) realizations of
    `Carbonate` or `SandSiltClay` lithology/porosity + `waxman_smits_saturation` (or `archie_saturation`)
    and computing P10 / P50 / P90 CPI log curves (`SW_P10`, `SW_P50`, `SW_P90`, `SWT_P10`, `SWT_P50`,
    `SWT_P90`, `PHIT_P10`, `PHIT_P50`, `PHIT_P90`, `VCLAY_P10`, `VCLAY_P50`, `VCLAY_P90`,
    `BVHC_P10`, `BVHC_P50`, `BVHC_P90`).

    Args:
        df (pd.DataFrame): Input well log DataFrame containing `NPHI`, `RHOB`, `RT` (or lowercase
            equivalents), and optionally `GR`, `DEPTH`, `TVD`/`TVDSS`, `PHIT`, `VCLAY`.
        model (str, optional): Lithology model to propagate: `'ssc'` (`SandSiltClay`) or
            `'carbonate'` / `'carb'` (`Carbonate`). Defaults to `'ssc'`.
        saturation_method (str, optional): Saturation equation: `'waxman_smits'`, `'archie'`,
            or `'dual_water'`. Defaults to `'waxman_smits'`.
        n_samples (int, optional): Number of Latin Hypercube realizations. Defaults to 100.
        param_bounds (dict, optional): Parameter uncertainty bounds for any subset of
            `('a', 'm', 'n', 'rw', 'rho_ma', 'rho_sh')`. Unspecified parameters use
            `DEFAULT_LOG_PARAM_BOUNDS`. Each entry can be `(min, max, mean, std)`, `(min, max)`, or scalar.
        carbonate_model (str, optional): `'single'` or `'double'` when `model='carbonate'`. Defaults to `'double'`.
        carbonate_type (str, optional): `'limestone'` or `'dolostone'` when `carbonate_model='single'`.
        temp_grad (np.ndarray or float, optional): Formation temperature [degC] for Juhasz `B` estimation.
        water_salinity (float, optional): If provided and `'rw'` is not explicitly overridden in `param_bounds`,
            scales baseline $R_w$ from temperature and salinity.
        seed (int, optional): Random seed for LatinHypercube sampler. Defaults to 42.
        return_realizations (bool, optional): If True, returns `(result_df, realizations_dict)`.

    Returns:
        pd.DataFrame or tuple[pd.DataFrame, dict]: Copy of `df` enriched with P10/P50/P90 CPI log curves
        (`SW_P10`, `SW_P50`, `SW_P90`, `SWT_P10`, `SWT_P50`, `SWT_P90`, `PHIT_P10`, `PHIT_P50`, `PHIT_P90`,
        `VCLAY_P10`, `VCLAY_P50`, `VCLAY_P90`, `BVHC_P10`, `BVHC_P50`, `BVHC_P90`), plus realizations if requested.

    Assumptions:
        - Assumes petrophysical input parameters (``a, m, n, Rw, rho_ma, rho_sh``)
          are constant within each Latin Hypercube realization across the well
          interval (depth-correlated systematic uncertainty rather than independent
          per-sample noise).
        - Porosities, clay volumes, and saturations are in fraction (`v/v`);
          densities in `g/cc`; resistivities in `ohm.m`; temperature in `degC`.
        - Coal seams and badhole-reconstructed intervals are masked/propagated
          according to flags present in ``df``.

    References:
        McKay, M.D., Beckman, R.J., and Conover, W.J. (1979). A Comparison of
        Three Methods for Selecting Values of Input Variables in the Analysis of
        Output from a Computer Code. Technometrics, 21(2), 239-245.
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in
        Determining Some Reservoir Characteristics. Transactions of the AIME,
        146(1), 54-62.
        Waxman, M.H. and Smits, L.J.M. (1968). Electrical Conductivities in
        Oil-Bearing Shaly Sands. Society of Petroleum Engineers Journal, 8(2), 107-122.
        Clavier, C., Coates, G., and Dumanoir, J. (1984). Theoretical and
        Experimental Bases for the Dual-Water Model for Interpretation of Shaly
        Sands. Society of Petroleum Engineers Journal, 24(2), 153-168.
    """
    n_samples = _clamp_mc_log_realizations(n_samples)
    out_df = df.copy()
    n_rows = len(out_df)
    if n_rows == 0:
        return (out_df, {}) if return_realizations else out_df

    col_lookup = {c.upper(): c for c in out_df.columns}

    def _get_col(name: str, default_val: float = np.nan) -> np.ndarray:
        actual = col_lookup.get(name.upper())
        if actual is not None:
            return pd.to_numeric(out_df[actual], errors="coerce").to_numpy(dtype=float)
        return np.full(n_rows, default_val, dtype=float)

    nphi = _get_col("NPHI")
    rhob = _get_col("RHOB")
    rt = _get_col("RT")
    gr = _get_col("GR")
    depth = _get_col("DEPTH", default_val=1000.0)

    # Resolve coal and badhole masks so coal seams and washed-out raw RHOB/NPHI
    # never generate spurious high porosity or fake hydrocarbon pay across LHS realizations.
    coal_mask = np.zeros(n_rows, dtype=bool)
    for c_key in ("COAL_FLAG", "VCOAL"):
        if c_key in col_lookup:
            c_vals = _get_col(c_key, default_val=0.0)
            coal_mask |= np.isfinite(c_vals) & (c_vals >= 0.5)

    badhole_mask = np.zeros(n_rows, dtype=bool)
    for bh_key in ("BADHOLE", "BAD_HOLE", "BAD_HOLE_FLAG"):
        if bh_key in col_lookup:
            bh_vals = _get_col(bh_key, default_val=0.0)
            badhole_mask |= np.isfinite(bh_vals) & (bh_vals >= 0.5)

    # Prefer HC-corrected or badhole-reconstructed RHOB/NPHI where available
    if "RHOB_HC" in col_lookup:
        rhob_hc = _get_col("RHOB_HC")
        rhob = np.where(np.isfinite(rhob_hc), rhob_hc, rhob)
    if "NPHI_HC" in col_lookup:
        nphi_hc = _get_col("NPHI_HC")
        nphi = np.where(np.isfinite(nphi_hc), nphi_hc, nphi)
    den_corr_flag = _get_col("DEN_CORR_FLAG", default_val=0.0)
    neu_corr_flag = _get_col("NEU_CORR_FLAG", default_val=0.0)
    recon_r_mask = badhole_mask | (np.isfinite(den_corr_flag) & (den_corr_flag >= 0.5))
    recon_n_mask = badhole_mask | (np.isfinite(neu_corr_flag) & (neu_corr_flag >= 0.5))
    if np.any(recon_r_mask):
        for r_corr_key in ("RHOB_DEN_CORR", "RHOB_SYN"):
            if r_corr_key in col_lookup:
                r_corr = _get_col(r_corr_key)
                rhob = np.where(recon_r_mask & np.isfinite(r_corr), r_corr, rhob)
                break
    if np.any(recon_n_mask):
        for n_corr_key in ("NPHI_NEU_CORR", "NPHI_SYN"):
            if n_corr_key in col_lookup:
                n_corr = _get_col(n_corr_key)
                nphi = np.where(recon_n_mask & np.isfinite(n_corr), n_corr, nphi)
                break
    rhob_recon_sigma = _get_col("RHOB_RECON_SIGMA", default_val=0.0)
    rhob_recon_sigma = np.where(
        np.isfinite(rhob_recon_sigma) & (rhob_recon_sigma > 0.0),
        np.clip(rhob_recon_sigma, 0.0, 0.35),
        0.0,
    )
    nphi_recon_sigma = _get_col("NPHI_RECON_SIGMA", default_val=0.0)
    nphi_recon_sigma = np.where(
        np.isfinite(nphi_recon_sigma) & (nphi_recon_sigma > 0.0),
        np.clip(nphi_recon_sigma, 0.0, 0.25),
        0.0,
    )
    has_recon_sigma = bool(
        np.any(rhob_recon_sigma > 0.0) or np.any(nphi_recon_sigma > 0.0)
    )
    rng_recon = np.random.default_rng(seed + 7919) if has_recon_sigma else None
    # Prefer positive TVD, then abs(TVDSS), then DEPTH so negative subsea TVDSS never resets temp to 1500m
    tvd = _get_col("TVD", default_val=np.nan)
    if np.all(np.isnan(tvd)):
        tvdss_raw = _get_col("TVDSS", default_val=np.nan)
        if not np.all(np.isnan(tvdss_raw)):
            tvd = np.abs(tvdss_raw)
    if np.all(np.isnan(tvd)):
        tvd = np.abs(depth)

    # Merge user parameter bounds with defaults
    merged_bounds: Dict[str, Union[Tuple[float, ...], List[float], float]] = dict(
        DEFAULT_LOG_PARAM_BOUNDS
    )
    if model.lower() in ("carbonate", "carb") and (
        param_bounds is None or "rho_ma" not in param_bounds
    ):
        merged_bounds["rho_ma"] = (2.68, 2.85, 2.71, 0.04)
        merged_bounds["rho_sh"] = (2.65, 2.82, 2.78, 0.04)
    if param_bounds:
        for k, v in param_bounds.items():
            if v is not None:
                merged_bounds[k] = v

    lhs_df = sample_lhs_parameters(merged_bounds, n_samples=n_samples, seed=seed)

    # Precompute baseline shale volume from GR or existing VCLAY/VSHALE for Carbonate
    existing_vclay = _get_col("VCLAY")
    if np.all(np.isnan(existing_vclay)):
        existing_vclay = _get_col("VSHALE")
    if not np.all(np.isnan(gr)):
        vsh_gr_base = np.asarray(gr_index(pd.Series(gr)), dtype=float)
    elif not np.all(np.isnan(existing_vclay)):
        vsh_gr_base = np.clip(np.nan_to_num(existing_vclay, nan=0.1), 0.0, 1.0)
    else:
        vsh_gr_base = np.zeros(n_rows, dtype=float)

    # Precompute wet clay NPHI/RHOB for SandSiltClay if NPHI & RHOB are present
    has_nphi_rhob = not (np.all(np.isnan(nphi)) or np.all(np.isnan(rhob)))
    wet_clay_point = Config.SSC_ENDPOINTS["WET_CLAY_POINT"]
    if has_nphi_rhob and not all(wet_clay_point):
        try:
            non_coal = ~coal_mask
            rhob_for_wc = rhob[non_coal] if np.any(non_coal) else rhob
            nphi_for_wc = nphi[non_coal] if np.any(non_coal) else nphi
            rhob_clean = remove_outliers(rhob_for_wc)
            nphi_clean = remove_outliers(nphi_for_wc)
            _, rhob_max_line = min_max_line(rhob_clean, 0.1)
            _, nphi_max_line = min_max_line(nphi_clean, 0.1)
            wet_clay_point = (
                float(np.nanmax(nphi_max_line)),
                float(np.nanmin(rhob_max_line)),
            )
        except Exception:
            wet_clay_point = (0.45, 2.35)
    elif not all(wet_clay_point):
        wet_clay_point = (0.45, 2.35)

    silt_angle = float(Config.SSC_ENDPOINTS["SILT_LINE_ANGLE"])
    drysilt_nphi = 1.0 - 1.68 * np.tan((silt_angle - 90.0) * np.pi / 180.0)
    fluid_pt = (1.0, 1.0)

    # Temperature profile for Waxman-Smits B, Dual Water Rwb, and salinity-derived Rw
    if temp_grad is not None:
        temp_arr = np.asarray(temp_grad, dtype=float)
    else:
        temp_col = _get_col("TEMP_C", default_val=np.nan)
        if np.all(np.isnan(temp_col)):
            temp_col = _get_col("ENV_TEMP_C", default_val=np.nan)
        safe_tvd = np.where(np.isfinite(tvd) & (tvd > 0), tvd, 1500.0)
        temp_fallback = np.asarray(
            formation_temperature_c(
                safe_tvd, surface_temp=32.0, gradient=25.0, meas_system="metric"
            ),
            dtype=float,
        )
        temp_arr = np.where(np.isfinite(temp_col), temp_col, temp_fallback)

    existing_phit = _get_col("PHIT")
    existing_phie = _get_col("PHIE")
    existing_swt = _get_col("SWT")
    if np.all(np.isnan(existing_swt)):
        existing_swt = _get_col("SW")
    existing_rhom = _get_col("RHOM")
    if np.all(np.isnan(existing_rhom)):
        existing_rhom = _get_col("RHO_MA")
    existing_rho_fl = _get_col("RHO_FL")
    existing_rw = _get_col("RW")
    existing_rwb = _get_col("RWB")
    existing_m_calc = _get_col("M_CALC")
    existing_n_calc = _get_col("N_CALC")
    existing_a_calc = _get_col("A_CALC")

    # Nominal centers of parameter bounds (used for zero-drift base-anchored perturbation)
    a_center = _bound_center(merged_bounds["a"])
    m_center = _bound_center(merged_bounds["m"])
    n_center = _bound_center(merged_bounds["n"])
    rw_center = _bound_center(merged_bounds["rw"])
    rho_ma_center = _bound_center(merged_bounds["rho_ma"])
    rho_sh_center = _bound_center(merged_bounds["rho_sh"])
    rw_scale_center = (
        _bound_center(merged_bounds["rw_scale"]) if "rw_scale" in merged_bounds else 1.0
    )

    phit_reals = np.zeros((n_samples, n_rows), dtype=float)
    phie_reals = np.zeros((n_samples, n_rows), dtype=float)
    vclay_reals = np.zeros((n_samples, n_rows), dtype=float)
    sw_reals = np.zeros((n_samples, n_rows), dtype=float)

    model_key = model.lower().strip()
    sat_key = saturation_method.lower().strip()

    # Precompute baseline per-row Rw profile (preferring rw_baseline -> saved Step 4 RW -> salinity)
    has_saved_rw = bool(
        anchor_to_interpreted
        and np.any(np.isfinite(existing_rw) & (existing_rw > 1e-4))
    )
    use_rw_profile_base = (
        rw_baseline is not None or water_salinity is not None or has_saved_rw
    ) and (param_bounds is None or "rw" not in param_bounds)
    rw_base_arr: Optional[np.ndarray] = None
    rw_rel_unc_arr: Optional[np.ndarray] = None
    if use_rw_profile_base:
        if rw_baseline is not None:
            rw_base_arr = np.broadcast_to(
                np.asarray(rw_baseline, dtype=float), (n_rows,)
            ).copy()
        elif water_salinity is not None:
            sal_in = np.asarray(water_salinity, dtype=float)
            rw_base_arr = np.broadcast_to(
                np.asarray(
                    estimate_rw_temperature_salinity(temp_arr, sal_in), dtype=float
                ),
                (n_rows,),
            ).copy()
            if has_saved_rw:
                rw_base_arr = np.where(
                    np.isfinite(existing_rw) & (existing_rw > 1e-4),
                    existing_rw,
                    rw_base_arr,
                )
        else:
            rw_base_arr = np.where(
                np.isfinite(existing_rw) & (existing_rw > 1e-4),
                existing_rw,
                rw_center,
            )
        if rw_rel_uncertainty is not None:
            rw_rel_unc_arr = np.broadcast_to(
                np.clip(np.asarray(rw_rel_uncertainty, dtype=float), 0.0, 0.9),
                (n_rows,),
            ).copy()

    rw_spec_default = DEFAULT_LOG_PARAM_BOUNDS["rw"]
    rw_mean_default = float(rw_spec_default[2])
    rw_std_default = float(rw_spec_default[3]) if len(rw_spec_default) >= 4 else 0.02

    # Base-anchored porosity setup when evaluated Step 3 PHIT exists on the well.
    # Guarantees P50 straddles the interpreter's PHIT/PHIE (honoring multi-mineral, neu_den,
    # core-calibrated RHOM, continuous RHO_FL, and zone-specific endpoints) with exact physical
    # density-porosity sensitivity d(phi)/d(rho_ma) = (1 - phi)/(rho_ma - rho_fl).
    valid_interp_phi = (
        np.isfinite(existing_phit)
        if anchor_to_interpreted
        else np.zeros(n_rows, dtype=bool)
    )
    use_anchored_phi = bool(np.any(valid_interp_phi))
    if use_anchored_phi:
        phit_base_anc = np.where(
            valid_interp_phi, np.clip(existing_phit, 0.0, 0.60), 0.0
        )
        vclay_base_raw = np.where(
            np.isfinite(existing_vclay), existing_vclay, vsh_gr_base
        )
        vclay_base_anc = np.clip(
            vclay_base_raw, 0.0, np.maximum(0.0, 1.0 - phit_base_anc)
        )
        phie_base_anc = np.where(
            np.isfinite(existing_phie),
            np.clip(existing_phie, 0.0, phit_base_anc),
            np.clip(phit_base_anc * (1.0 - vclay_base_anc), 0.0, phit_base_anc),
        )
        if np.any(coal_mask):
            phit_base_anc = np.where(coal_mask, 0.0, phit_base_anc)
            phie_base_anc = np.where(coal_mask, 0.0, phie_base_anc)
            vclay_base_anc = np.where(coal_mask, 0.0, vclay_base_anc)
        cbw_base_anc = np.clip(phit_base_anc - phie_base_anc, 0.0, phit_base_anc)
        rho_fl_base_anc = np.where(
            np.isfinite(existing_rho_fl)
            & (existing_rho_fl > 0.1)
            & (existing_rho_fl < 1.5),
            existing_rho_fl,
            1.0,
        )
        rho_ma_fallback = (
            1.0 - vclay_base_anc
        ) * rho_ma_center + vclay_base_anc * rho_sh_center
        rho_ma_base_anc = np.where(
            np.isfinite(existing_rhom) & (existing_rhom > 2.2) & (existing_rhom < 3.3),
            existing_rhom,
            rho_ma_fallback,
        )
        rhob_eff_base_anc = (
            1.0 - phit_base_anc
        ) * rho_ma_base_anc + phit_base_anc * rho_fl_base_anc

    # Continuous / per-zone electrical parameter baselines (if Step 4 saved M_CALC, N_CALC, A_CALC)
    has_m_calc = bool(
        anchor_to_interpreted
        and np.any(np.isfinite(existing_m_calc) & (existing_m_calc > 0.5))
    )
    m_base_arr = (
        np.where(
            np.isfinite(existing_m_calc) & (existing_m_calc > 0.5),
            existing_m_calc,
            m_center,
        )
        if has_m_calc
        else np.full(n_rows, m_center, dtype=float)
    )
    has_n_calc = bool(
        anchor_to_interpreted
        and np.any(np.isfinite(existing_n_calc) & (existing_n_calc > 0.5))
    )
    n_base_arr = (
        np.where(
            np.isfinite(existing_n_calc) & (existing_n_calc > 0.5),
            existing_n_calc,
            n_center,
        )
        if has_n_calc
        else np.full(n_rows, n_center, dtype=float)
    )
    has_a_calc = bool(
        anchor_to_interpreted
        and np.any(np.isfinite(existing_a_calc) & (existing_a_calc > 0.1))
    )
    a_base_arr = (
        np.where(
            np.isfinite(existing_a_calc) & (existing_a_calc > 0.1),
            existing_a_calc,
            a_center,
        )
        if has_a_calc
        else np.full(n_rows, a_center, dtype=float)
    )

    # Saved RWB base (if Step 4 saved RWB)
    has_saved_rwb = bool(
        anchor_to_interpreted
        and np.any(np.isfinite(existing_rwb) & (existing_rwb > 1e-4))
    )

    def _eval_sat_unclipped(
        phit_in: np.ndarray,
        phie_in: np.ndarray,
        vclay_in: np.ndarray,
        phit_sh_in: np.ndarray,
        rw_in: np.ndarray,
        a_in: Union[np.ndarray, float],
        m_in: Union[np.ndarray, float],
        n_in: Union[np.ndarray, float],
        rho_sh_in: float,
        rwb_override: Optional[float] = None,
        rsh_override: Optional[float] = None,
    ) -> np.ndarray:
        """Evaluate the configured saturation equation without [0, 1] upper clipping."""
        safe_phi = np.where((phit_in > 1e-4) & np.isfinite(phit_in), phit_in, 1e-4)
        invalid = ~(
            (rt > 0) & np.isfinite(rt) & (phit_in > 1e-3) & np.isfinite(phit_in)
        )
        if sat_key == "archie":
            sw_raw = archie_saturation(
                rt=rt, rw=rw_in, phit=safe_phi, a=a_in, m=m_in, n=n_in
            )
            return np.where(invalid, 1.0, np.clip(sw_raw, 1e-4, 10.0))
        if sat_key == "dual_water":
            swb_in = np.clip(1.0 - phie_in / np.maximum(safe_phi, 1e-4), 0.0, 1.0)
            if rwb_override is not None:
                rwb_in = np.full(n_rows, max(float(rwb_override), 1e-4), dtype=float)
            elif rsh_override is not None:
                rwb_in = np.asarray(
                    estimate_rwb(
                        method="shale",
                        phit_sh=phit_sh_in,
                        rsh=max(float(rsh_override), 1e-4),
                        a=a_in,
                        m=m_in,
                    ),
                    dtype=float,
                )
            elif has_saved_rwb:
                rwb_clavier = np.asarray(
                    estimate_rwb(method="clavier_temp", temp_c=temp_arr), dtype=float
                )
                rwb_in = np.where(
                    np.isfinite(existing_rwb) & (existing_rwb > 1e-4),
                    existing_rwb,
                    rwb_clavier,
                )
            else:
                rwb_in = np.asarray(
                    estimate_rwb(method="clavier_temp", temp_c=temp_arr),
                    dtype=float,
                )
            sw_raw = dual_water_saturation(
                rt=rt,
                rw=rw_in,
                phit=safe_phi,
                a=a_in,
                m=m_in,
                n=n_in,
                swb=swb_in,
                rwb=rwb_in,
            )
            return np.where(invalid, 1.0, np.clip(sw_raw, 1e-4, 10.0))
        B_in = estimate_b_waxman_smits(temp_arr, rw_in)
        qv_in = estimate_qv(
            vcld=vclay_in,
            phit=safe_phi,
            rho_clay=rho_sh_in,
            cec_clay=0.10,
        )
        return _vectorized_waxman_smits_saturation(
            rt=rt,
            rw=rw_in,
            phit=safe_phi,
            Qv=qv_in,
            B=B_in,
            a=a_in,
            m=m_in,
            n=n_in,
            clip_upper=None,
        )

    # Precompute base unclipped saturation for ratio anchoring around Step 4 SWT
    valid_interp_sw = (
        np.isfinite(existing_swt)
        if anchor_to_interpreted
        else np.zeros(n_rows, dtype=bool)
    )
    use_anchored_sw = bool(np.any(valid_interp_sw))
    sw_model_base: Optional[np.ndarray] = None
    if use_anchored_sw:
        rw_center_profile = (
            np.clip(rw_base_arr * rw_scale_center, 1e-4, 5.0)
            if rw_base_arr is not None
            else np.full(n_rows, max(rw_center, 1e-4), dtype=float)
        )
        phi_for_sw_base = (
            phit_base_anc
            if use_anchored_phi
            else np.where(
                np.isfinite(existing_phit), np.clip(existing_phit, 0.0, 0.60), 0.15
            )
        )
        phie_for_sw_base = (
            phie_base_anc
            if use_anchored_phi
            else np.where(
                np.isfinite(existing_phie),
                np.clip(existing_phie, 0.0, phi_for_sw_base),
                phi_for_sw_base * (1.0 - vsh_gr_base),
            )
        )
        vclay_for_sw_base = vclay_base_anc if use_anchored_phi else vsh_gr_base
        rwb_c = _bound_center(merged_bounds["rwb"]) if "rwb" in merged_bounds else None
        rsh_c = _bound_center(merged_bounds["rsh"]) if "rsh" in merged_bounds else None
        sw_model_base = _eval_sat_unclipped(
            phit_in=phi_for_sw_base,
            phie_in=phie_for_sw_base,
            vclay_in=vclay_for_sw_base,
            phit_sh_in=np.full(n_rows, 0.15, dtype=float),
            rw_in=rw_center_profile,
            a_in=a_base_arr if has_a_calc else a_center,
            m_in=m_base_arr,
            n_in=n_base_arr if has_n_calc else n_center,
            rho_sh_in=rho_sh_center,
            rwb_override=rwb_c,
            rsh_override=rsh_c,
        )

    for i in range(n_samples):
        row_p = lhs_df.iloc[i]
        a_i = float(row_p["a"])
        m_i = float(row_p["m"])
        n_i = float(row_p["n"])
        rw_i = float(row_p["rw"])
        rho_ma_i = float(row_p["rho_ma"])
        rho_sh_i = float(row_p["rho_sh"])
        a_i_eff: Union[np.ndarray, float] = (
            np.clip(a_base_arr + (a_i - a_center), 0.3, 3.0) if has_a_calc else a_i
        )
        m_i_eff = (
            np.clip(m_base_arr + (m_i - m_center), 1.0, 4.0) if has_m_calc else m_i
        )
        n_i_eff: Union[np.ndarray, float] = (
            np.clip(n_base_arr + (n_i - n_center), 1.0, 5.0) if has_n_calc else n_i
        )

        if rw_base_arr is not None:
            if "rw_scale" in lhs_df.columns:
                rw_scale_i = float(row_p["rw_scale"])
                rw_profile = np.clip(rw_base_arr * rw_scale_i, 1e-4, 5.0)
            elif rw_rel_unc_arr is not None:
                # Standardized zero-mean LHS draw scaled by each row's provenance-based
                # relative Rw uncertainty (e.g. +/-5% water sample, +/-15% SP, +/-25% analog).
                z_rw = (rw_i - rw_mean_default) / max(rw_std_default, 1e-6)
                rw_profile = np.clip(
                    rw_base_arr * np.maximum(1.0 + z_rw * rw_rel_unc_arr, 0.1),
                    1e-4,
                    5.0,
                )
            else:
                # Perturb around salinity-derived Rw using the relative LHS factor
                rw_profile = np.clip(
                    rw_base_arr * (rw_i / max(rw_center, 1e-6)), 1e-4, 5.0
                )
        else:
            rw_profile = np.full(n_rows, rw_i, dtype=float)

        z_recon_r = float(rng_recon.normal(0.0, 1.0)) if rng_recon is not None else 0.0
        z_recon_n = float(rng_recon.normal(0.0, 1.0)) if rng_recon is not None else 0.0

        if use_anchored_phi and np.all(valid_interp_phi):
            d_rho_ma = rho_ma_i - rho_ma_center
            d_rho_sh = rho_sh_i - rho_sh_center
            rho_ma_i_arr = (
                rho_ma_base_anc
                + (1.0 - vclay_base_anc) * d_rho_ma
                + vclay_base_anc * d_rho_sh
            )
            denom_phi = np.maximum(rho_ma_i_arr - rho_fl_base_anc, 0.2)
            rhob_eff_i = (
                rhob_eff_base_anc + z_recon_r * rhob_recon_sigma
                if has_recon_sigma
                else rhob_eff_base_anc
            )
            phit_i = np.where(
                phit_base_anc > 1e-4,
                np.clip((rho_ma_i_arr - rhob_eff_i) / denom_phi, 1e-4, 0.60),
                0.0,
            )
            sh_denom = np.maximum(rho_sh_center - rho_fl_base_anc, 0.5)
            cbw_scale_i = np.clip(1.0 + d_rho_sh / sh_denom, 0.5, 1.5)
            phie_i = np.clip(phit_i - cbw_base_anc * cbw_scale_i, 0.0, phit_i)
            vclay_i = np.clip(
                vclay_base_anc * np.clip(1.0 - 0.5 * d_rho_sh / sh_denom, 0.5, 1.5),
                0.0,
                np.maximum(0.0, 1.0 - phit_i),
            )
            phit_sh_i = np.where(
                vclay_i > 1e-3,
                np.clip(
                    cbw_base_anc * cbw_scale_i / np.maximum(vclay_i, 1e-3), 0.01, 0.5
                ),
                0.15,
            )
        elif has_nphi_rhob:
            rhob_mc = (
                np.clip(rhob + z_recon_r * rhob_recon_sigma, 1.5, 3.1)
                if has_recon_sigma
                else rhob
            )
            nphi_mc = (
                np.clip(nphi + z_recon_n * nphi_recon_sigma, -0.05, 0.65)
                if has_recon_sigma
                else nphi
            )
            if model_key in ("carbonate", "carb"):
                calc_pt = (Config.CARB_NEU_DEN_ENDPOINTS["DRY_CALC_POINT"][0], rho_ma_i)
                dolo_delta = (
                    Config.CARB_NEU_DEN_ENDPOINTS["DRY_DOLO_POINT"][1]
                    - Config.CARB_NEU_DEN_ENDPOINTS["DRY_CALC_POINT"][1]
                )
                dolo_pt = (
                    Config.CARB_NEU_DEN_ENDPOINTS["DRY_DOLO_POINT"][0],
                    rho_ma_i + dolo_delta,
                )
                clay_pt = (Config.CARB_NEU_DEN_ENDPOINTS["DRY_CLAY_POINT"][0], rho_sh_i)

                vcld_u, vcalc_u, vdolo_u = _vectorized_carbonate_neu_den(
                    nphi_mc,
                    rhob_mc,
                    vsh_gr_base,
                    dry_calc_point=calc_pt,
                    dry_dolo_point=dolo_pt,
                    dry_clay_point=clay_pt,
                    fluid_point=fluid_pt,
                    carbonate_model=carbonate_model,
                    carbonate_type=carbonate_type,
                )
                rho_ma_log = (
                    vcld_u * rho_sh_i
                    + vcalc_u * rho_ma_i
                    + vdolo_u * (rho_ma_i + dolo_delta)
                )
                phit_i = np.clip(
                    density_porosity(rhob_mc, rho_ma_log, rho_fluid=fluid_pt[1]),
                    1e-4,
                    0.60,
                )
                norms = normalize_volumetric(
                    phit_i, vclay=vcld_u, vcalc=vcalc_u, vdolo=vdolo_u
                )
                vclay_i = np.clip(norms["vclay"], 0.0, 1.0 - phit_i)
            else:
                # SandSiltClay (modified Kuttan)
                sand_pt = (Config.SSC_ENDPOINTS["DRY_SAND_POINT"][0], rho_ma_i)
                silt_pt = (drysilt_nphi, 0.5 * (rho_ma_i + rho_sh_i))
                denom_wc = fluid_pt[0] - wet_clay_point[0]
                m_slope = (
                    (fluid_pt[1] - wet_clay_point[1]) / denom_wc
                    if abs(denom_wc) > 1e-9
                    else -1.5
                )
                dryclay_nphi = ((rho_sh_i - fluid_pt[1]) / m_slope) + fluid_pt[0]
                clay_pt = (float(np.clip(dryclay_nphi, 0.15, 0.75)), rho_sh_i)

                vsand_u, vsilt_u, vcld_u = _vectorized_ssc_neu_den(
                    nphi_mc,
                    rhob_mc,
                    dry_sand_point=sand_pt,
                    dry_silt_point=silt_pt,
                    dry_clay_point=clay_pt,
                    fluid_point=fluid_pt,
                )
                rho_ma_log = (
                    vsand_u * rho_ma_i + vsilt_u * silt_pt[1] + vcld_u * rho_sh_i
                )
                phit_i = np.clip(
                    density_porosity(rhob_mc, rho_ma_log, rho_fluid=fluid_pt[1]),
                    1e-4,
                    0.60,
                )
                norms = normalize_volumetric(
                    phit_i, vsand=vsand_u, vsilt=vsilt_u, vclay=vcld_u
                )
                vclay_i = np.clip(norms["vclay"], 0.0, 1.0 - phit_i)

            phit_sh_i = estimate_shale_porosity(
                nphi,
                phit_i,
                vshale=vcld_u,
                rho_dry_clay=rho_sh_i,
                rho_wet_clay=wet_clay_point[1],
                rho_fluid=fluid_pt[1],
            )
            phie_i = np.clip(
                effective_porosity(phit_i, phit_sh_i, vclay_i), 0.0, phit_i
            )
            # Blend anchored rows if PHIT was only partially populated
            if use_anchored_phi:
                d_rho_ma = rho_ma_i - rho_ma_center
                d_rho_sh = rho_sh_i - rho_sh_center
                rho_ma_i_arr = (
                    rho_ma_base_anc
                    + (1.0 - vclay_base_anc) * d_rho_ma
                    + vclay_base_anc * d_rho_sh
                )
                denom_phi = np.maximum(rho_ma_i_arr - rho_fl_base_anc, 0.2)
                phit_anc = np.where(
                    phit_base_anc > 1e-4,
                    np.clip((rho_ma_i_arr - rhob_eff_base_anc) / denom_phi, 1e-4, 0.60),
                    0.0,
                )
                sh_denom = np.maximum(rho_sh_center - rho_fl_base_anc, 0.5)
                cbw_scale_i = np.clip(1.0 + d_rho_sh / sh_denom, 0.5, 1.5)
                phie_anc = np.clip(phit_anc - cbw_base_anc * cbw_scale_i, 0.0, phit_anc)
                vclay_anc = np.clip(
                    vclay_base_anc * np.clip(1.0 - 0.5 * d_rho_sh / sh_denom, 0.5, 1.5),
                    0.0,
                    np.maximum(0.0, 1.0 - phit_anc),
                )
                phit_i = np.where(valid_interp_phi, phit_anc, phit_i)
                phie_i = np.where(valid_interp_phi, phie_anc, phie_i)
                vclay_i = np.where(valid_interp_phi, vclay_anc, vclay_i)
        else:
            # Fallback if NPHI/RHOB are missing: perturb existing PHIT via matrix/shale density sensitivity
            base_phi = np.where(np.isfinite(existing_phit), existing_phit, 0.15)
            vclay_i = vsh_gr_base
            rho_eff_base = (1.0 - vclay_i) * rho_ma_center + vclay_i * rho_sh_center
            rho_eff_i = (1.0 - vclay_i) * rho_ma_i + vclay_i * rho_sh_i
            rhob_syn = (1.0 - base_phi) * rho_eff_base + base_phi * 1.0
            phit_i = np.clip(
                density_porosity(rhob_syn, rho_eff_i, rho_fluid=1.0), 1e-4, 0.60
            )
            phit_sh_i = np.full(n_rows, 0.15, dtype=float)
            phie_i = np.clip(phit_i * (1.0 - vclay_i), 0.0, phit_i)

        rwb_i_ovr = float(row_p["rwb"]) if "rwb" in lhs_df.columns else None
        rsh_i_ovr = float(row_p["rsh"]) if "rsh" in lhs_df.columns else None
        sw_model_i = _eval_sat_unclipped(
            phit_in=phit_i,
            phie_in=phie_i,
            vclay_in=vclay_i,
            phit_sh_in=phit_sh_i,
            rw_in=rw_profile,
            a_in=a_i_eff,
            m_in=m_i_eff,
            n_in=n_i_eff,
            rho_sh_in=rho_sh_i,
            rwb_override=rwb_i_ovr,
            rsh_override=rsh_i_ovr,
        )
        if use_anchored_sw and sw_model_base is not None:
            ratio_sw = sw_model_i / np.maximum(sw_model_base, 1e-4)
            sw_base_clip = np.clip(np.nan_to_num(existing_swt, nan=1.0), 0.0, 1.0)
            sw_anchor = np.where(
                sw_base_clip >= 0.999,
                np.maximum(sw_base_clip, sw_model_base),
                sw_base_clip,
            )
            sw_anchored_i = np.where(
                phit_i > 1e-3,
                np.clip(sw_anchor * ratio_sw, 0.0, 1.0),
                1.0,
            )
            sw_i = np.where(
                valid_interp_sw, sw_anchored_i, np.clip(sw_model_i, 0.0, 1.0)
            )
        else:
            sw_i = np.clip(sw_model_i, 0.0, 1.0)

        if np.any(coal_mask):
            phit_i = np.where(coal_mask, 0.0, phit_i)
            phie_i = np.where(coal_mask, 0.0, phie_i)
            vclay_i = np.where(coal_mask, 0.0, vclay_i)
            sw_i = np.where(coal_mask, 1.0, sw_i)

        phit_reals[i] = phit_i
        phie_reals[i] = phie_i
        vclay_reals[i] = vclay_i
        sw_reals[i] = sw_i

    swe_reals = swe_from_swt(sw_reals, phit_reals, phie_reals)
    if np.any(coal_mask):
        swe_reals = np.where(coal_mask[None, :], 1.0, swe_reals)
    bvhc_reals = phit_reals * (1.0 - sw_reals)
    if np.any(coal_mask):
        bvhc_reals = np.where(coal_mask[None, :], 0.0, bvhc_reals)

    # Calculate P10, P50, P90 percentiles across realizations (axis=0)
    sw_p10, sw_p50, sw_p90 = np.nanpercentile(sw_reals, [10, 50, 90], axis=0)
    swe_p10, swe_p50, swe_p90 = np.nanpercentile(swe_reals, [10, 50, 90], axis=0)
    phit_p10, phit_p50, phit_p90 = np.nanpercentile(phit_reals, [10, 50, 90], axis=0)
    phie_p10, phie_p50, phie_p90 = np.nanpercentile(phie_reals, [10, 50, 90], axis=0)
    vclay_p10, vclay_p50, vclay_p90 = np.nanpercentile(
        vclay_reals, [10, 50, 90], axis=0
    )
    bvhc_p10, bvhc_p50, bvhc_p90 = np.nanpercentile(bvhc_reals, [10, 50, 90], axis=0)

    out_df["SW_P10"] = sw_p10
    out_df["SW_P50"] = sw_p50
    out_df["SW_P90"] = sw_p90

    out_df["SWT_P10"] = sw_p10
    out_df["SWT_P50"] = sw_p50
    out_df["SWT_P90"] = sw_p90

    out_df["SWE_P10"] = swe_p10
    out_df["SWE_P50"] = swe_p50
    out_df["SWE_P90"] = swe_p90

    out_df["PHIT_P10"] = phit_p10
    out_df["PHIT_P50"] = phit_p50
    out_df["PHIT_P90"] = phit_p90

    out_df["PHIE_P10"] = phie_p10
    out_df["PHIE_P50"] = phie_p50
    out_df["PHIE_P90"] = phie_p90

    out_df["VCLAY_P10"] = vclay_p10
    out_df["VCLAY_P50"] = vclay_p50
    out_df["VCLAY_P90"] = vclay_p90

    out_df["BVHC_P10"] = bvhc_p10
    out_df["BVHC_P50"] = bvhc_p50
    out_df["BVHC_P90"] = bvhc_p90

    # Populate primary curves if missing so plotly_log and calc_reservoir_summary work seamlessly
    if "SWT" not in out_df.columns or out_df["SWT"].isna().all():
        out_df["SWT"] = sw_p50
    if "SW" not in out_df.columns or out_df["SW"].isna().all():
        out_df["SW"] = sw_p50
    if "SWE" not in out_df.columns or out_df["SWE"].isna().all():
        out_df["SWE"] = swe_p50
    if "PHIT" not in out_df.columns or out_df["PHIT"].isna().all():
        out_df["PHIT"] = phit_p50
    if "PHIE" not in out_df.columns or out_df["PHIE"].isna().all():
        out_df["PHIE"] = phie_p50
    if "VCLAY" not in out_df.columns or out_df["VCLAY"].isna().all():
        out_df["VCLAY"] = vclay_p50

    if return_realizations:
        return out_df, {
            "parameters": lhs_df,
            "SW": sw_reals,
            "SWE": swe_reals,
            "PHIT": phit_reals,
            "PHIE": phie_reals,
            "VCLAY": vclay_reals,
            "BVHC": bvhc_reals,
        }
    return out_df


# Alias for CPI uncertainty propagation
run_cpi_uncertainty = run_log_uncertainty


def calc_stochastic_reservoir_summary(
    df: pd.DataFrame,
    cutoffs: Optional[Dict[str, float]] = None,
    model: str = "ssc",
    saturation_method: str = "waxman_smits",
    n_samples: int = 100,
    param_bounds: Optional[
        Dict[str, Union[Tuple[float, ...], List[float], float]]
    ] = None,
    area_bound: Optional[Tuple[float, ...]] = (500.0, 2500.0, 1500.0, 400.0),
    volume_factor_bound: Optional[Tuple[float, ...]] = (1.1, 1.4),
    sat_basis: str = "total",
    water_salinity: Optional[Union[np.ndarray, float]] = None,
    rw_baseline: Optional[np.ndarray] = None,
    rw_rel_uncertainty: Optional[Union[np.ndarray, float]] = None,
    temp_grad: Optional[Union[np.ndarray, float]] = None,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """Run log-level LHS uncertainty and compute P10/P50/P90 CPI curves, 1D zonal HCPV thickness, and summaries.

    Propagates petrophysical input uncertainty (`a, m, n, Rw, rho_ma, rho_sh`) through the well's logs
    and cutoffs, computing true joint per-realization zonal P10/P50/P90 statistics for:
      - HCPV Thickness (`hcpv_p10`, `hcpv_p50`, `hcpv_p90`, in the well's depth unit)
      - Net Pay (`net_p10`, `net_p50`, `net_p90`) and Net-to-Gross (`ntg_p10`, `ntg_p50`, `ntg_p90`)
      - Pay-averaged Porosity, PV-weighted Water Saturation, and BVHC
      - Well-total HCPV thickness & Spearman rank-correlation parameter sensitivity drivers

    Args:
        df (pd.DataFrame): Input well log DataFrame.
        cutoffs (dict, optional): Cutoffs dict `{'VSHALE': 0.4, 'PHIT': 0.01, 'SWT': 0.9}` (plus optional `'PERM'`).
        model (str, optional): `'ssc'` or `'carbonate'`. Defaults to `'ssc'`.
        saturation_method (str, optional): `'waxman_smits'` or `'archie'`. Defaults to `'waxman_smits'`.
        n_samples (int, optional): Number of Latin Hypercube realizations. Defaults to 100.
        param_bounds (dict, optional): Parameter uncertainty bounds for `a, m, n, rw, rho_ma, rho_sh` (and `rw_scale`).
        area_bound (tuple, optional): Optional area bound `(min, max, mean, std)` in acres for legacy STOIIP output.
        volume_factor_bound (tuple, optional): Optional formation volume factor `(min, max)` for legacy STOIIP output.
        sat_basis (str, optional): `'total'` (PHIT/SWT) or `'effective'` (PHIE/SWE). Defaults to `'total'`.
        water_salinity (float, optional): Formation water salinity [ppm NaCl] for temperature-dependent Rw.
        temp_grad (np.ndarray or float, optional): Formation temperature [degC] profile.
        seed (int, optional): Random seed. Defaults to 42.

    Returns:
        dict: Dictionary containing:
            - `cpi_df`: DataFrame with `DEPTH`, `SW_P10/P50/P90`, `SWE_P10/P50/P90`, `PHIT_P10/P50/P90`,
              `PHIE_P10/P50/P90`, `VCLAY_P10/P50/P90`, `BVHC_P10/P50/P90`
            - `summary_df`: Reservoir summary DataFrame enriched with joint per-realization P10/P50/P90 metrics
            - `hcpv_by_zone`: Zone-by-zone 1D HCPV thickness & net pay statistics
            - `well_totals`: Aggregate single-well 1D HCPV thickness & net pay P90(Low)/P50/P10(High)
            - `sensitivity`: Ranked petrophysical parameter drivers of well HCPV thickness variance
            - `volumetrics`: Legacy zone-by-zone volumetric dict (populated when `area_bound` is provided)

    Assumptions:
        - Uses true vertical thickness (TVT) from ``TVD``/``TVDSS`` when
          available; otherwise falls back to measured depth (MD) and records
          ``thickness_basis``.
        - Porosity, shale volume, and saturation cutoffs must match ``sat_basis``
          (``'total'`` vs. ``'effective'``); water-leg intervals identified by
          ``FLUID_TYPE`` and coal seams are excluded from net pay and HCPV.
        - In ``hcpv_by_zone`` and ``well_totals``, PRMS-style ``P90``/``P50``/``P10``
          exceedance labels map to statistical 10th/50th/90th percentiles respectively.

    References:
        McKay, M.D., Beckman, R.J., and Conover, W.J. (1979). A Comparison of
        Three Methods for Selecting Values of Input Variables in the Analysis of
        Output from a Computer Code. Technometrics, 21(2), 239-245.
        SPE, WPC, AAPG, SPEE, SEG, SPWLA, and EAGE (2018). Petroleum Resources
        Management System (PRMS), Version 1.01.
    """
    from quick_pp.ressum import _infer_sample_thickness_1d, calc_reservoir_summary

    cutoffs = cutoffs or {"VSHALE": 0.4, "PHIT": 0.01, "SWT": 0.9}
    basis_key = (
        "effective" if str(sat_basis).lower().strip() == "effective" else "total"
    )

    cpi_df, reals = run_log_uncertainty(
        df,
        model=model,
        saturation_method=saturation_method,
        n_samples=n_samples,
        param_bounds=param_bounds,
        temp_grad=temp_grad,
        water_salinity=water_salinity,
        rw_baseline=rw_baseline,
        rw_rel_uncertainty=rw_rel_uncertainty,
        seed=seed,
        return_realizations=True,
    )

    col_lookup = {c.upper(): c for c in cpi_df.columns}
    depth = pd.to_numeric(
        cpi_df[col_lookup.get("DEPTH", cpi_df.columns[0])], errors="coerce"
    ).to_numpy(dtype=float)

    # Prefer TVD / TVDSS for True Vertical Thickness (TVT) integration in deviated wells
    tvd_arr: Optional[np.ndarray] = None
    thickness_basis = "MD"
    for tvd_key in ("TVD", "TVDSS"):
        tvd_c = col_lookup.get(tvd_key)
        if tvd_c is not None:
            cand = pd.to_numeric(cpi_df[tvd_c], errors="coerce").to_numpy(dtype=float)
            if (
                len(cand) == len(depth)
                and np.isfinite(cand).sum() >= 2
                and float(np.nanmax(cand) - np.nanmin(cand)) > 0
            ):
                tvd_arr = cand
                thickness_basis = "TVT"
                break

    perm_col = col_lookup.get("PERM_TRANS") or col_lookup.get("PERM")
    perm = (
        pd.to_numeric(cpi_df[perm_col], errors="coerce")
        .fillna(10.0)
        .to_numpy(dtype=float)
        if perm_col
        else np.full(len(cpi_df), 10.0, dtype=float)
    )
    zones_col = col_lookup.get("ZONES")
    zones = (
        cpi_df[zones_col].fillna("ALL").astype(str).to_numpy()
        if zones_col
        else np.full(len(cpi_df), "ALL", dtype=object)
    )

    # Respect FLUID_TYPE (fluid contacts) and coal flags so water legs & coal seams are never pay
    ft_col = col_lookup.get("FLUID_TYPE")
    fluid_type_arr = cpi_df[ft_col].to_numpy(dtype=object) if ft_col else None
    hc_ok_all = np.ones(len(depth), dtype=bool)
    if fluid_type_arr is not None:
        ft_series = pd.Series(fluid_type_arr).astype(str).str.upper().str.strip()
        cand_hc = ~ft_series.isin(
            ["WATER", "NON_RESERVOIR", "DRY", "WET", "NONE", "NAN"]
        )
        if np.any(cand_hc.to_numpy()):
            hc_ok_all = cand_hc.to_numpy()

    coal_mask_all = np.zeros(len(depth), dtype=bool)
    for c_key in ("COAL_FLAG", "VCOAL"):
        c_col = col_lookup.get(c_key)
        if c_col is not None:
            c_vals = pd.to_numeric(cpi_df[c_col], errors="coerce").to_numpy(dtype=float)
            coal_mask_all |= np.isfinite(c_vals) & (c_vals >= 0.5)

    phi_p50_col = "PHIE_P50" if basis_key == "effective" else "PHIT_P50"
    sw_p50_col = "SWE_P50" if basis_key == "effective" else "SW_P50"
    phi_reals_all = reals["PHIE"] if basis_key == "effective" else reals["PHIT"]
    sw_reals_all = reals["SWE"] if basis_key == "effective" else reals["SW"]
    vsh_reals_all = reals["VCLAY"]
    bvhc_reals_all = phi_reals_all * np.clip(1.0 - sw_reals_all, 0.0, 1.0)
    if np.any(coal_mask_all):
        bvhc_reals_all = np.where(coal_mask_all[None, :], 0.0, bvhc_reals_all)

    # P50 baseline reservoir summary (preserves all/rock/reservoir/pay rows)
    summary_df = calc_reservoir_summary(
        depth=depth,
        vshale=cpi_df["VCLAY_P50"].to_numpy(dtype=float),
        phit=cpi_df[phi_p50_col].to_numpy(dtype=float),
        swt=cpi_df[sw_p50_col].to_numpy(dtype=float),
        perm=perm,
        zones=zones,
        cutoffs=cutoffs,
        fluid_type=fluid_type_arr,
        tvd=tvd_arr,
        coal_mask=coal_mask_all if np.any(coal_mask_all) else None,
    )

    # Compute per-sample thickness h in TVT (when TVD/TVDSS available) or MD
    h_arr = _infer_sample_thickness_1d(tvd_arr if tvd_arr is not None else depth)

    vsh_cut = float(cutoffs.get("VSHALE", 0.4))
    phi_cut = float(cutoffs.get("PHIT", cutoffs.get("PHIE", 0.01)))
    sw_cut = float(cutoffs.get("SWT", cutoffs.get("SWE", 0.9)))
    perm_cut = cutoffs.get("PERM")
    perm_ok_all = (
        np.isfinite(perm) & (perm >= float(perm_cut))
        if perm_cut is not None
        else np.ones(len(depth), dtype=bool)
    )

    # Per-depth probabilistic pay probability (fraction of LHS realizations passing cutoffs & contacts)
    pay_mask_all = (
        (vsh_reals_all < vsh_cut)
        & (phi_reals_all > phi_cut)
        & (sw_reals_all < sw_cut)
        & perm_ok_all[None, :]
        & hc_ok_all[None, :]
        & (~coal_mask_all[None, :])
    )
    cpi_df["PAY_PROB"] = np.mean(pay_mask_all, axis=0)

    def _safe_pcts(arr: np.ndarray) -> Tuple[float, float, float]:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return (0.0, 0.0, 0.0)
        p10, p50, p90 = np.percentile(finite, [10, 50, 90])
        return (float(p10), float(p50), float(p90))

    # Optional legacy area/Bo sampling for backwards-compatible STOIIP fields
    area_s = None
    bo_s = None
    if area_bound is not None and volume_factor_bound is not None:
        vol_lhs = sample_lhs_parameters(
            {"area": area_bound, "bo": volume_factor_bound},
            n_samples=n_samples,
            seed=seed,
        )
        area_s = np.maximum(0.0, vol_lhs["area"].to_numpy(dtype=float))
        bo_s = np.maximum(1e-6, vol_lhs["bo"].to_numpy(dtype=float))

    hcpv_by_zone: Dict[str, Dict[str, float]] = {}
    zone_stats_map: Dict[str, Dict[str, float]] = {}
    volumetrics_by_zone: Dict[str, Dict[str, float]] = {}

    well_hcpv_reals = np.zeros(n_samples, dtype=float)
    well_net_reals = np.zeros(n_samples, dtype=float)
    well_phi_num_reals = np.zeros(n_samples, dtype=float)
    well_sw_num_reals = np.zeros(n_samples, dtype=float)
    well_gross = 0.0

    # Preserve zone order as encountered along depth
    seen_z: List[str] = []
    for z_val in zones:
        z_str = str(z_val)
        if z_str not in seen_z:
            seen_z.append(z_str)

    for z in seen_z:
        z_mask = zones == z
        if not np.any(z_mask):
            continue
        phi_z = phi_reals_all[:, z_mask]
        sw_z = sw_reals_all[:, z_mask]
        bvhc_z = bvhc_reals_all[:, z_mask]
        h_z = h_arr[z_mask][None, :]
        pay_mask = pay_mask_all[:, z_mask]

        gross_z = float(np.nansum(h_arr[z_mask]))
        well_gross += gross_z

        net_reals = np.nansum(np.where(pay_mask, h_z, 0.0), axis=1)
        ntg_reals = (
            net_reals / gross_z if gross_z > 0 else np.zeros(n_samples, dtype=float)
        )
        hcpv_reals = np.nansum(np.where(pay_mask, bvhc_z * h_z, 0.0), axis=1)

        phi_num = np.nansum(np.where(pay_mask, phi_z * h_z, 0.0), axis=1)
        sw_num = np.nansum(np.where(pay_mask, phi_z * sw_z * h_z, 0.0), axis=1)

        well_hcpv_reals += hcpv_reals
        well_net_reals += net_reals
        well_phi_num_reals += phi_num
        well_sw_num_reals += sw_num

        with np.errstate(divide="ignore", invalid="ignore"):
            av_phi_reals = np.where(net_reals > 0, phi_num / net_reals, np.nan)
            av_sw_reals = np.where(phi_num > 0, sw_num / phi_num, np.nan)
            av_bvhc_reals = np.where(net_reals > 0, hcpv_reals / net_reals, np.nan)

        hcpv_p10, hcpv_p50, hcpv_p90 = _safe_pcts(hcpv_reals)
        net_p10, net_p50, net_p90 = _safe_pcts(net_reals)
        ntg_p10, ntg_p50, ntg_p90 = _safe_pcts(ntg_reals)
        phi_p10, phi_p50, phi_p90 = _safe_pcts(av_phi_reals)
        sw_p10, sw_p50, sw_p90 = _safe_pcts(av_sw_reals)
        bvhc_p10, bvhc_p50, bvhc_p90 = _safe_pcts(av_bvhc_reals)

        zone_stats_map[z] = {
            "gross": round(gross_z, 3),
            "hcpv_p10": round(hcpv_p10, 4),
            "hcpv_p50": round(hcpv_p50, 4),
            "hcpv_p90": round(hcpv_p90, 4),
            "hcpv_mean": round(float(np.nanmean(hcpv_reals)), 4),
            "hcpv_std": round(float(np.nanstd(hcpv_reals)), 4),
            "net_p10": round(net_p10, 3),
            "net_p50": round(net_p50, 3),
            "net_p90": round(net_p90, 3),
            "ntg_p10": round(ntg_p10, 4),
            "ntg_p50": round(ntg_p50, 4),
            "ntg_p90": round(ntg_p90, 4),
            "av_phit_p10": round(phi_p10, 4),
            "av_phit_p50": round(phi_p50, 4),
            "av_phit_p90": round(phi_p90, 4),
            "av_swt_p10": round(sw_p10, 4),
            "av_swt_p50": round(sw_p50, 4),
            "av_swt_p90": round(sw_p90, 4),
            "av_bvhc_p10": round(bvhc_p10, 4),
            "av_bvhc_p50": round(bvhc_p50, 4),
            "av_bvhc_p90": round(bvhc_p90, 4),
        }
        hcpv_by_zone[z] = {
            "gross": round(gross_z, 3),
            "hcpv_p90": round(hcpv_p10, 4),  # Conservative (Low / 10th stat pct)
            "hcpv_p50": round(hcpv_p50, 4),
            "hcpv_p10": round(hcpv_p90, 4),  # Optimistic (High / 90th stat pct)
            "hcpv_mean": round(float(np.nanmean(hcpv_reals)), 4),
            "hcpv_std": round(float(np.nanstd(hcpv_reals)), 4),
            "net_p90": round(net_p10, 3),
            "net_p50": round(net_p50, 3),
            "net_p10": round(net_p90, 3),
            "ntg_p90": round(ntg_p10, 4),
            "ntg_p50": round(ntg_p50, 4),
            "ntg_p10": round(ntg_p90, 4),
        }

        if area_s is not None and bo_s is not None:
            stoiip_reals = (43560.0 * 0.1781) * area_s * hcpv_reals / bo_s * 1e-6
            v_p10, v_p50, v_p90 = _safe_pcts(stoiip_reals)
            volumetrics_by_zone[z] = {
                "stoiip_p10_mmbbl": round(v_p10, 3),
                "stoiip_p50_mmbbl": round(v_p50, 3),
                "stoiip_p90_mmbbl": round(v_p90, 3),
                "stoiip_mean_mmbbl": round(float(np.nanmean(stoiip_reals)), 3),
            }

    # Map joint per-realization percentiles onto summary_df
    stat_cols = [
        "hcpv_p10",
        "hcpv_p50",
        "hcpv_p90",
        "hcpv_mean",
        "hcpv_std",
        "net_p10",
        "net_p50",
        "net_p90",
        "ntg_p10",
        "ntg_p50",
        "ntg_p90",
        "av_phit_p10",
        "av_phit_p50",
        "av_phit_p90",
        "av_swt_p10",
        "av_swt_p50",
        "av_swt_p90",
        "av_bvhc_p10",
        "av_bvhc_p50",
        "av_bvhc_p90",
    ]
    for col in stat_cols:
        summary_df[col] = summary_df["zones"].map(
            lambda z, c=col: zone_stats_map.get(str(z), {}).get(c, 0.0)
        )

    if volumetrics_by_zone:
        summary_df["stoiip_p10_mmbbl"] = summary_df["zones"].map(
            lambda z: volumetrics_by_zone.get(str(z), {}).get("stoiip_p10_mmbbl", 0.0)
        )
        summary_df["stoiip_p50_mmbbl"] = summary_df["zones"].map(
            lambda z: volumetrics_by_zone.get(str(z), {}).get("stoiip_p50_mmbbl", 0.0)
        )
        summary_df["stoiip_p90_mmbbl"] = summary_df["zones"].map(
            lambda z: volumetrics_by_zone.get(str(z), {}).get("stoiip_p90_mmbbl", 0.0)
        )
        summary_df["STOIIP_MMBBL_P90"] = summary_df["stoiip_p10_mmbbl"]
        summary_df["STOIIP_MMBBL_P50"] = summary_df["stoiip_p50_mmbbl"]
        summary_df["STOIIP_MMBBL_P10"] = summary_df["stoiip_p90_mmbbl"]

    summary_df["ZONE"] = summary_df["zones"]
    summary_df = summary_df.round(4)

    # Well-level probabilistic aggregate 1D HCPV thickness, net pay, NTG, and pay/PV-weighted averages
    w_hcpv_p10, w_hcpv_p50, w_hcpv_p90 = _safe_pcts(well_hcpv_reals)
    w_net_p10, w_net_p50, w_net_p90 = _safe_pcts(well_net_reals)
    well_ntg_reals = (
        well_net_reals / well_gross
        if well_gross > 0
        else np.zeros(n_samples, dtype=float)
    )
    w_ntg_p10, w_ntg_p50, w_ntg_p90 = _safe_pcts(well_ntg_reals)
    with np.errstate(divide="ignore", invalid="ignore"):
        well_av_phi_reals = np.where(
            well_net_reals > 0, well_phi_num_reals / well_net_reals, np.nan
        )
        well_av_sw_reals = np.where(
            well_phi_num_reals > 0, well_sw_num_reals / well_phi_num_reals, np.nan
        )
        well_av_bvhc_reals = np.where(
            well_net_reals > 0, well_hcpv_reals / well_net_reals, np.nan
        )
    w_phi_p10, w_phi_p50, w_phi_p90 = _safe_pcts(well_av_phi_reals)
    w_sw_p10, w_sw_p50, w_sw_p90 = _safe_pcts(well_av_sw_reals)
    w_bvhc_p10, w_bvhc_p50, w_bvhc_p90 = _safe_pcts(well_av_bvhc_reals)

    well_totals = {
        "gross": round(well_gross, 3),
        "thickness_basis": thickness_basis,
        "hcpv_low": round(w_hcpv_p10, 4),  # P90 conservative (10th stat pct)
        "hcpv_p50": round(w_hcpv_p50, 4),
        "hcpv_high": round(w_hcpv_p90, 4),  # P10 optimistic (90th stat pct)
        "hcpv_mean": round(float(np.nanmean(well_hcpv_reals)), 4),
        "hcpv_std": round(float(np.nanstd(well_hcpv_reals)), 4),
        "net_low": round(w_net_p10, 3),
        "net_p50": round(w_net_p50, 3),
        "net_high": round(w_net_p90, 3),
        "ntg_low": round(w_ntg_p10, 4),
        "ntg_p50": round(w_ntg_p50, 4),
        "ntg_high": round(w_ntg_p90, 4),
        "av_phit_low": round(w_phi_p10, 4),  # P90 conservative (low porosity)
        "av_phit_p50": round(w_phi_p50, 4),
        "av_phit_high": round(w_phi_p90, 4),  # P10 optimistic (high porosity)
        "av_swt_low": round(w_sw_p90, 4),  # P90 conservative (high Sw = low HC)
        "av_swt_p50": round(w_sw_p50, 4),
        "av_swt_high": round(w_sw_p10, 4),  # P10 optimistic (low Sw = high HC)
        "av_bvhc_low": round(w_bvhc_p10, 4),
        "av_bvhc_p50": round(w_bvhc_p50, 4),
        "av_bvhc_high": round(w_bvhc_p90, 4),
    }

    # Parameter sensitivity drivers on total well HCPV thickness (Spearman rank correlation)
    lhs_params_df = reals.get("parameters")
    sensitivity: List[Dict[str, Any]] = []
    param_labels = {
        "rw": "Formation Water Rw",
        "rw_scale": "Formation Water Rw",
        "m": "Cementation m",
        "n": "Saturation Exp n",
        "a": "Tortuosity a",
        "rho_ma": "Matrix Density ρma",
        "rho_sh": "Shale Density ρsh",
    }
    if (
        isinstance(lhs_params_df, pd.DataFrame)
        and len(lhs_params_df) >= 5
        and np.nanstd(well_hcpv_reals) > 1e-12
    ):
        raw_sens = []
        for col in lhs_params_df.columns:
            if (
                col == "rw"
                and "rw_scale" in lhs_params_df.columns
                and water_salinity is not None
            ):
                continue
            vals = lhs_params_df[col].to_numpy(dtype=float)
            if np.nanstd(vals) <= 1e-12:
                continue
            corr_res = spearmanr(vals, well_hcpv_reals)
            rho = float(corr_res.statistic) if np.isfinite(corr_res.statistic) else 0.0
            raw_sens.append((col, rho, rho * rho))
        total_r2 = sum(item[2] for item in raw_sens)
        if total_r2 > 1e-12:
            for col, rho, r2 in sorted(raw_sens, key=lambda x: x[2], reverse=True):
                sensitivity.append(
                    {
                        "param": col,
                        "label": param_labels.get(col, col),
                        "spearman_r": round(rho, 3),
                        "variance_pct": round(100.0 * r2 / total_r2, 1),
                    }
                )

    return {
        "cpi_df": cpi_df,
        "summary_df": summary_df,
        "hcpv_by_zone": hcpv_by_zone,
        "well_totals": well_totals,
        "sensitivity": sensitivity,
        "volumetrics": volumetrics_by_zone,
    }
