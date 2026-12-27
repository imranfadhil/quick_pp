"""Routine and special core analysis (RCA/SCAL) processing, corrections, and calibration.

Provides core porosity overburden stress correction, Klinkenberg gas slippage
permeability correction, core-to-log depth shifting, poro-perm curve fitting,
capillary pressure J-function fitting, and interactive SCAL diagnostic plots.
"""

import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import curve_fit, lsq_linear, minimize_scalar
from tqdm import tqdm

from quick_pp import logger
from quick_pp.config import Config
from quick_pp.core.errors import InsufficientDataError, PhysicalBoundsError
from quick_pp.core_description import UNCLASSIFIED, classify_core_descriptions
from quick_pp.rock_type import estimate_pore_throat
from quick_pp.utils import (
    inv_power_law_func,
    power_law_func,
    r2_score,
    root_mean_squared_error,
)

plt.style.use("seaborn-v0_8-paper")
plt.rcParams.update(
    {"axes.labelsize": 10, "xtick.labelsize": 10, "legend.fontsize": "small"}
)


# Cross plots
def poroperm_xplot(
    poro, perm, a=None, b=None, core_group=None, label="", log_log=False
):
    """Generate porosity-permeability cross plot.

    Args:
        poro (float): Core porosity (frac).
        perm (float): Core permeability (mD).
        a (float, optional): a constant in perm=a*poro^b. Defaults to None.
        b (float, optional): b constant in perm=a*poro^b. Defaults to None.
        core_group (array-like, optional): Grouping for core samples to be used for coloring. Defaults to None.
        label (str, optional): Label for the data group. Defaults to ''.
        log_log (bool, optional): Whether to plot log-log or not. Defaults to False.
    """
    sc = plt.scatter(poro, perm, marker=".", c=core_group, cmap="Set1")
    if core_group is not None:
        for _, row in enumerate(zip(poro, perm, core_group, strict=False)):
            plt.annotate(row[2], (row[0], row[1]), fontsize=8, alpha=0.7)
    if a and b:
        line_color = sc.get_facecolors()[0]
        line_color[-1] = 0.5
        cpore = np.geomspace(0.01, 0.5, 30)
        plt.plot(
            cpore,
            power_law_func(cpore, a, b),
            color=line_color,
            label=label,
            linestyle="dashed",
        )
        plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    plt.xlabel("CPORE (frac)")
    plt.xlim(0.001, 0.5)
    plt.ylabel("CPERM (mD)")
    plt.ylim(0.001, 1e5)
    plt.yscale("log")
    if log_log:
        plt.xscale("log")


def bvw_xplot(bvw, pc, a=None, b=None, label=None, ylim=None, log_log=False):
    """Generate bulk volume water-capillary pressure cross plot.

    Args:
        bvw (float): Calculated bulk volume water (frac) from core.
        pc (float): Capillary pressure (psi) from core.
        a (float, optional): a constant in pc=a*bvw^b. Defaults to None.
        b (float, optional): b constant in pc=a*bvw^b. Defaults to None.
        label (str, optional): Label for the data group. Defaults to ''.
        ylim (tuple, optional): Range for the y axis in (min, max) format. Defaults to None.
        log_log (bool, optional): Whether to plot log-log or not. Defaults to False.
    """
    sc = plt.plot(bvw, pc, marker="s", label=label)
    if a is not None and b is not None:
        line_color = sc[0].get_color() + "66"  # Set opacity to 0
        cbvw = np.linspace(0.05, 0.35, 30)
        plt.scatter(cbvw, inv_power_law_func(cbvw, a, b), marker="x", color=line_color)
    plt.xlabel("BVW (frac)")
    plt.ylabel("Pc (psi)")
    plt.ylim(ylim) if ylim else plt.ylim(
        0.01, plt.gca().get_lines()[-1].get_ydata().max()
    )
    if label:
        plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    if log_log:
        plt.xscale("log")
        plt.yscale("log")


def pc_xplot(sw, pc, label=None, ylim=None):
    """Generate Pc-Sw cross plot.

    Args:
        sw (float): Core water saturation (frac).
        pc (float): Capillary pressure (psi) from core.
        label (str, optional): Label for the data group. Defaults to ''.
        ylim (tuple, optional): Range for the y axis in (min, max) format. Defaults to None.
    """
    plt.plot(sw, pc, marker=".", label=label)
    plt.xlabel("Sw (frac)")
    plt.xlim(0.01, 1)
    plt.ylabel("Pc (psi)")
    plt.ylim(ylim) if ylim else plt.ylim(
        0.01, plt.gca().get_lines()[-1].get_ydata().max()
    )
    if label:
        plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left")


def pc_xplot_plotly(sw, pc, label=None, ylim=None, fig=go.Figure()):
    """Generate Pc-Sw cross plot using Plotly.

    Args:
        sw (array-like): Core water saturation (frac).
        pc (array-like): Capillary pressure (psi).
        label (str, optional): Label for the data group. Defaults to None.
        ylim (tuple, optional): Range for the y axis in (min, max) format. Defaults to None.
        fig (go.Figure, optional): Existing Plotly figure to append traces to.

    Returns:
        go.Figure: Updated Plotly figure.
    """
    fig.add_trace(go.Scatter(x=sw, y=pc, name=label))
    fig.update_layout(
        xaxis_title="Sw (frac)",
        yaxis_title="Pc (psi)",
        xaxis_range=[0, 1],
        yaxis_range=[0, 50] if ylim is None else [ylim[0], ylim[1]],
        legend={"x": 1.04, "y": 1, "traceorder": "normal"},
        height=500,
        width=800,
    )
    return fig


def j_xplot(
    sw,
    j,
    a=None,
    b=None,
    core_group=None,
    label=None,
    log_log=False,
    ax=None,
    ylim=None,
):
    """Generate J-Sw cross plot.

    Args:
        sw (float): Core water saturation (frac).
        j (float): Calculated J value (unitless).
        a (float, optional): a constant in j=a*sw^b. Defaults to None.
        b (float, optional): b constant in j=a*sw^b. Defaults to None.
        core_group (array-like, optional): Grouping for core samples to be used for coloring. Defaults to None.
        label (str, optional): Label for the data group. Defaults to None.
        log_log (bool, optional): Whether to plot log-log or not. Defaults to False.
        ax (matplotlib.axes.Axes, optional): Matplotlib axes to draw on. Defaults to None.
        ylim (tuple, optional): Range for the y axis in (min, max) format. Defaults to None.
    """
    ax = ax or plt.gca()

    if core_group is not None:
        # Check if core_group contains non-numeric data
        if any(isinstance(item, str) for item in core_group):
            color_data, uniques = pd.factorize(core_group)
            scatter = ax.scatter(sw, j, marker=".", c=color_data, cmap="Set1")
            legend1 = ax.legend(
                handles=scatter.legend_elements()[0],
                labels=uniques.tolist(),
                title="Core Sample",
                bbox_to_anchor=(1.04, 0.9),
                loc="upper left",
            )
            ax.add_artist(legend1)
        else:
            scatter = ax.scatter(sw, j, marker=".", c=core_group, cmap="Set1")
            legend1 = ax.legend(
                *scatter.legend_elements(),
                title="Core Sample",
                bbox_to_anchor=(1.04, 0.9),
                loc="upper left",
            )
            ax.add_artist(legend1)
    else:
        ax.scatter(sw, j, marker=".")

    if a is not None and b is not None:
        csw = np.geomspace(0.01, 1.0, 20)
        ax.plot(csw, inv_power_law_func(csw, a, b), label=label, linestyle="dashed")
    ax.set_xlabel("Sw (frac)")
    ax.set_xlim(0.01, 1)
    ax.set_ylabel("J")
    ax.set_ylim(ylim) if ylim else ax.set_ylim(
        0.01, max(ax.get_lines()[-1].get_ydata())
    )
    if log_log:
        ax.set_yscale("log")
        ax.set_ylim(0.01, 100)
        ax.set_xscale("log")
    if label:
        ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    return ax


# Best-fit functions
def _robust_fit_j_logspace(sw, j, dampen_outliers=True, a_max=50.0, edge_ref=None):
    """Robust log-space IRLS fit for the Leverett-J curve.

    $$
    J=aS_{wn}^{-b}
    $$

    Args:
        sw: Water saturation (or normalized water saturation) values.
        j: Leverett-J or Pseudo-J values.
        dampen_outliers (bool, optional): Apply Tukey/Huber IRLS and asymptote dampening. Defaults to True.
        a_max (float, optional): Upper bound for multiplier constant ``a``. Use a larger value
            (e.g. ``1e7``) for simplified height-form Pseudo-J
            $h\\sqrt{k/\\phi}$. Defaults to 50.0.
        edge_ref (array-like, optional): Normalized saturation (Swn) of each point, same length as ``sw``.
            The asymptote dampening windows (Swn <= 0.055 near Swirr, Swn >= 0.90 near entry) are
            defined on Swn. When fitting on raw Sw, pass Swn here so the windows are applied to the
            correct points instead of raw Sw values. Defaults to ``sw`` itself.

    Returns:
        tuple: (a, b, weights, sw_clean, j_clean)
    """
    a_upper = max(float(a_max), 1.0)
    sw_arr = np.asarray(sw, dtype=float)
    j_arr = np.asarray(j, dtype=float)
    ref_all = None if edge_ref is None else np.asarray(edge_ref, dtype=float)
    if ref_all is not None and ref_all.shape != sw_arr.shape:
        ref_all = None
    mask = np.isfinite(sw_arr) & np.isfinite(j_arr) & (sw_arr > 0) & (j_arr > 0)
    if ref_all is not None:
        mask &= np.isfinite(ref_all)
    sw_arr = sw_arr[mask]
    j_arr = j_arr[mask]
    ref_arr = ref_all[mask] if ref_all is not None else sw_arr
    if len(sw_arr) < 2:
        return 0.2, 0.3, np.ones(len(sw_arr), dtype=float), sw_arr, j_arr

    x = -np.log(np.clip(sw_arr, 1e-6, 1.0))
    y = np.log(np.clip(j_arr, 1e-8, 1e12))

    if float(np.std(x)) < 1e-8:
        a_const = float(np.clip(np.exp(np.median(y)), 1e-4, a_upper))
        return round(a_const, 4), 0.5, np.ones(len(sw_arr), dtype=float), sw_arr, j_arr

    # Fast path for exact or near-noiseless synthetic power-law curves
    slope_ols, intercept_ols = np.polyfit(x, y, 1)
    resid_ols = y - (intercept_ols + slope_ols * x)
    if (
        not dampen_outliers
        or len(sw_arr) <= 5
        and float(np.max(np.abs(resid_ols))) < 0.05
    ):
        a_ols = float(np.clip(np.exp(intercept_ols), 1e-4, a_upper))
        b_ols = float(np.clip(slope_ols, 0.02, 5.0))
        return (
            round(a_ols, 4),
            round(b_ols, 4),
            np.ones(len(sw_arr), dtype=float),
            sw_arr,
            j_arr,
        )

    # Dampen capillary asymptote pile-ups (Swn <= 0.055 at Swirr and Swn >= 0.90 below entry pressure)
    interior_mask = (ref_arr > 0.055) & (ref_arr < 0.90)
    if int(np.sum(interior_mask)) >= 3 and float(np.std(x[interior_mask])) > 0.08:
        w_prior = np.where(
            (ref_arr >= 0.06) & (ref_arr <= 0.88),
            1.0,
            np.where((ref_arr <= 0.04) | (ref_arr >= 0.93), 0.05, 0.25),
        )
    else:
        interior_mask = np.ones(len(sw_arr), dtype=bool)
        w_prior = np.ones(len(sw_arr), dtype=float)

    x_int = x[interior_mask]
    y_int = y[interior_mask]

    # Pairwise Theil-Sen median slope across interior points for outlier-resistant initialization
    pair_slopes = []
    n_int = len(x_int)
    step = max(1, n_int // 40)
    for i in range(0, n_int, step):
        dx = x_int[i + 1 :: step] - x_int[i]
        dy = y_int[i + 1 :: step] - y_int[i]
        valid_dx = np.abs(dx) > 0.12
        if np.any(valid_dx):
            s_vals = dy[valid_dx] / dx[valid_dx]
            pos_s = s_vals[(s_vals > 0.02) & (s_vals < 4.0)]
            if len(pos_s) > 0:
                pair_slopes.extend(pos_s.tolist())

    if pair_slopes:
        b = float(np.clip(np.median(pair_slopes), 0.08, 2.8))
    else:
        b_init, _ = np.polyfit(x_int, y_int, 1)
        b = float(np.clip(b_init, 0.08, 2.8))
    alpha = float(np.median(y_int - b * x_int))

    # Iteratively Reweighted Least Squares (IRLS) with Tukey biweight + Huber tail dampening
    weights = w_prior.copy()
    for _ in range(8):
        resid = y - (alpha + b * x)
        r_ref = resid[interior_mask]
        med_r = float(np.median(r_ref))
        mad = float(np.median(np.abs(r_ref - med_r)))
        sigma = max(1.4826 * mad, 0.15)
        u = np.abs(resid - med_r) / (2.0 * sigma)
        w_out = np.where(u < 1.0, (1.0 - u**2) ** 2, 0.02 / np.maximum(u**2, 1.0))
        weights = w_prior * w_out
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12:
            weights = w_prior.copy()
            break
        x_bar = float(np.sum(weights * x) / w_sum)
        y_bar = float(np.sum(weights * y) / w_sum)
        denom = float(np.sum(weights * ((x - x_bar) ** 2)))
        if denom > 1e-8:
            b_new = float(np.sum(weights * (x - x_bar) * (y - y_bar)) / denom)
            b = float(np.clip(b_new, 0.05, 3.0))
        alpha = float(y_bar - b * x_bar)

    a_val = float(np.clip(np.exp(alpha), 1e-4, a_upper))
    b_val = float(np.clip(b, 0.05, 3.0))
    return round(a_val, 4), round(b_val, 4), weights, sw_arr, j_arr


def fit_j_curve(sw, j, dampen_outliers=True):
    """Estimate a and b constants of best fit given core water saturation and J value.

    Args:
        sw (float or array-like): Core water saturation (frac).
        j (float or array-like): Calculated J value (unitless).
        dampen_outliers (bool, optional): Whether to apply robust log-space IRLS outlier
            and capillary-asymptote dampening. Defaults to True.

    Returns:
        tuple: a and b constants from the best-fit curve.
    """
    try:
        a, b, _, _, _ = _robust_fit_j_logspace(sw, j, dampen_outliers=dampen_outliers)
        return a, b
    except Exception as e:
        logger.error(e)
        return 1, 1


def skelt_harrison_xplot(
    sw, pc, gw, ghc, a, b, c, d, core_group=None, label=None, ylim=None, ax=None
):
    """Generate Skelt-Harrison capillary pressure curve crossplot.

    Args:
        sw (array-like): Core water saturation (frac).
        pc (array-like): Capillary pressure (psi).
        gw (float): Formation water density (g/cc).
        ghc (float): Hydrocarbon density (g/cc).
        a (float): Constant from the best-fit curve (related to Swirr).
        b (float): Constant from the best-fit curve (related to HAFWL).
        c (float): Constant from the best-fit curve (related to PTSD).
        d (float): Constant from the best-fit curve (related to entry pressure).
        core_group (array-like, optional): Grouping for core samples used for coloring. Defaults to None.
        label (str, optional): Legend label for the fitted curve. Defaults to None.
        ylim (tuple, optional): Range for the y axis in `(min, max)` format. Defaults to None.
        ax (matplotlib.axes.Axes, optional): Matplotlib axes to draw on. Defaults to None.

    Returns:
        matplotlib.axes.Axes: Axes containing the Skelt-Harrison plot.
    """
    ax = ax or plt.gca()
    ax.scatter(sw, pc, marker=".", c=core_group, cmap="Set1")
    h = np.geomspace(0.01, 10000, 100)
    pci = h * (gw - ghc) * 0.433  # Convert g/cc to psi/ft
    ax.plot(skelt_harrison_func(h, a, b, c, d), pci, label=label)
    ax.set_ylabel("Pc (psi)")
    ax.set_ylim(ylim) if ylim else ax.set_ylim(
        0.01, ax.get_lines()[-1].get_ydata().max()
    )
    ax.set_xlabel("Sw (frac)")
    ax.set_xlim(0, 1)
    ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
    return ax


def skelt_harrison_func(h, a, b, c, d):
    """Calculate water saturation using the Skelt-Harrison model.

    This function models the relationship between water saturation and the height
    above the free water level using an exponential decay function.

    Args:
        h (float or np.array): Height above free water level (ft).
        a (float): A constant related to irreducible water saturation (Swirr).
                   It influences the maximum water saturation.
        b (float): A constant related to the height above free water level (HAFWL).
                   It controls the rate of saturation change with height.
        c (float): A constant related to the pore throat size distribution (PTSD).
                   It affects the shape of the saturation curve.
        d (float): A constant related to the entry pressure. It shifts the curve
                   along the height axis.

    Returns:
        float or np.array: The calculated water saturation (fraction).
    """
    h_arr = np.maximum(np.asarray(h, dtype=float) + d, 1e-6)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        res = 1 - a * np.exp(-((np.maximum(b, 1e-6) / h_arr) ** c))
    return float(res) if np.isscalar(h) else res


def fit_skelt_harrison_curve(sw, h):
    """Estimate a and b constants of best fit given core water saturation and capillary pressure values.

    Args:
        sw (float): Core water saturation (frac).
        h (float): Height above free water level (ft).

    Returns:
        tuple: a and b constants from the best-fit curve.
    """
    try:
        sw_arr = np.asarray(sw, dtype=float)
        h_arr = np.asarray(h, dtype=float)
        mask = (
            np.isfinite(sw_arr)
            & np.isfinite(h_arr)
            & (h_arr >= 0)
            & (sw_arr >= 0)
            & (sw_arr <= 1.0)
        )
        sw_arr = sw_arr[mask]
        h_arr = h_arr[mask]
        if len(sw_arr) < 4:
            a_est = round(
                float(
                    np.clip(1.0 - np.nanmin(sw_arr) if len(sw_arr) else 0.85, 0.1, 0.98)
                ),
                3,
            )
            b_est = round(
                float(np.clip(np.nanmedian(h_arr) if len(h_arr) else 25.0, 1.0, 500.0)),
                3,
            )
            return a_est, b_est, 1.5, 1.0
        a0 = float(np.clip(1.0 - np.min(sw_arr), 0.2, 0.98))
        pos_h = h_arr[h_arr > 0]
        b0 = float(np.clip(np.median(pos_h) if len(pos_h) else 25.0, 0.5, 2000.0))
        popt, _ = curve_fit(
            skelt_harrison_func,
            h_arr,
            sw_arr,
            p0=[a0, b0, 1.5, 1.5],
            bounds=([0.05, 0.01, 0.1, 0.0], [1.0, 10000.0, 8.0, 500.0]),
            maxfev=8000,
        )
        a = [round(c, 3) for c in popt][0]
        b = [round(c, 3) for c in popt][1]
        c = [round(c, 3) for c in popt][2]
        d = [round(c, 3) for c in popt][3]
        return a, b, c, d
    except Exception as e:
        logger.error(e)
        return 1, 1, 1, 1


def cuddy_func(pc, a, b):
    """Calculate Bulk Volume Water (BVW = PHIT * Sw) using Cuddy's power-law function.

    Args:
        pc (float or np.ndarray): Capillary pressure (psi) or height above FWL.
        a (float): Cuddy multiplier constant.
        b (float): Cuddy exponent constant (evaluated as a * pc ** (-|b|)).

    Returns:
        float or np.ndarray: Bulk volume water (BVW, fraction).
    """
    pc_arr = np.maximum(np.asarray(pc, dtype=float), 1e-6)
    b_abs = np.abs(b)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        res = a * (pc_arr ** (-b_abs))
    return float(res) if np.isscalar(pc) else res


def fit_cuddy_curve(bvw, pc):
    """Estimate Cuddy constants (a, b) from core Bulk Volume Water (BVW = PHIT * Sw) and capillary pressure.

    Fits BVW = a * Pc^(-b) where b > 0.

    Args:
        bvw (float or array-like): Bulk volume water (PHIT * Sw, frac).
        pc (float or array-like): Capillary pressure (psi).

    Returns:
        tuple: (a, b) constants from the best-fit curve.
    """
    try:
        bvw_arr = np.asarray(bvw, dtype=float)
        pc_arr = np.asarray(pc, dtype=float)
        mask = np.isfinite(bvw_arr) & np.isfinite(pc_arr) & (bvw_arr > 0) & (pc_arr > 0)
        bvw_arr = bvw_arr[mask]
        pc_arr = pc_arr[mask]
        if len(bvw_arr) < 2:
            return 0.12, 0.35
        slope, intercept = np.polyfit(np.log(pc_arr), np.log(bvw_arr), 1)
        a0 = float(np.clip(np.exp(intercept), 1e-4, 2.0))
        b0 = float(np.clip(-slope, 0.02, 3.0))
        popt, _ = curve_fit(
            cuddy_func,
            pc_arr,
            bvw_arr,
            p0=[a0, b0],
            bounds=([1e-5, 0.01], [5.0, 5.0]),
            maxfev=5000,
        )
        return round(float(popt[0]), 4), round(float(popt[1]), 4)
    except Exception as e:
        logger.error(e)
        return 0.12, 0.35


def perm_transform(poro, a, b, equation_type="power_law"):
    """Transform porosity to permeability using a and b constants.

    Args:
        poro (float or np.ndarray): Porosity (frac).
        a (float): Multiplier constant from the best-fit curve.
        b (float): Exponent or semi-log slope constant from the best-fit curve.
        equation_type (str, optional): ``'power_law'`` ($K=a\\phi^b$) or
            ``'semilog_exp'`` ($K=a10^{b\\phi}$). Defaults to ``'power_law'``.

    Returns:
        float or np.ndarray: Permeability (mD).
    """
    eq = str(equation_type or "power_law").strip().lower()
    if eq in ("semilog_exp", "semilog", "exponential"):
        is_scalar = np.isscalar(poro)
        exp_arg = np.clip(float(b) * np.asarray(poro, dtype=float), -20.0, 20.0)
        res = float(a) * (10.0**exp_arg)
        return float(res) if is_scalar else res
    return a * poro**b


MULTIVARIATE_PREDICTOR_ORDER = ("VSHALE", "SWIRR", "DT")


def _transform_extra_predictor(name: str, values: np.ndarray) -> np.ndarray:
    """Transform an auxiliary permeability predictor into log10(K) regression space.

    $$
    f_{V_{sh}}=10^{c_{V_{sh}}V_{sh}},\\qquad
    f_{S_{wirr}}=S_{wirr}^{c_{S_{wirr}}},\\qquad
    f_{DT}=10^{c_{DT}DT}
    $$

    The $V_{sh}$ transform remains finite at zero shale volume.
    """
    key = str(name).strip().upper()
    arr = np.asarray(values, dtype=float)
    if key == "SWIRR":
        return np.log10(np.clip(arr, 1e-3, 1.0))
    return arr


def eval_multivariate_poroperm(
    poro,
    a: float,
    b: float,
    equation_type: str = "power_law",
    extra_values: dict | None = None,
    extra_coeffs: dict | None = None,
):
    """Evaluate univariate or multivariate log-linear permeability transform.

    Supports these forms, where $f_j$ are the auxiliary predictor factors:

    $$
    K=a\\phi^b\\prod_j f_j
    \\quad\\text{or}\\quad
    K=a10^{b\\phi}\\prod_j f_j
    $$

    $$
    f_{V_{sh}}=10^{c_{V_{sh}}V_{sh}},\\qquad
    f_{S_{wirr}}=S_{wirr}^{c_{S_{wirr}}},\\qquad
    f_{DT}=10^{c_{DT}DT}
    $$
    """
    is_scalar = np.isscalar(poro)
    poro_arr = np.asarray(poro, dtype=float)
    eq = str(equation_type or "power_law").strip().lower()
    a_safe = max(float(a), 1e-16)
    log_k = np.full(poro_arr.shape, np.log10(a_safe), dtype=float)
    if eq in ("semilog_exp", "semilog", "exponential"):
        log_k = log_k + float(b) * poro_arr
    else:
        log_k = log_k + float(b) * np.log10(np.clip(poro_arr, 1e-6, None))

    if extra_coeffs and extra_values:
        for pred_name, coeff in extra_coeffs.items():
            key = str(pred_name).strip().upper()
            if key not in extra_values or extra_values[key] is None:
                continue
            c_val = float(coeff)
            if not np.isfinite(c_val) or c_val == 0.0:
                continue
            x_t = _transform_extra_predictor(
                key, np.asarray(extra_values[key], dtype=float)
            )
            log_k = log_k + c_val * x_t

    res = np.power(10.0, np.clip(log_k, -12.0, 12.0))
    return float(res) if is_scalar else res


def fit_multivariate_poroperm(
    poro,
    perm,
    equation_type: str = "power_law",
    extra_values: dict | None = None,
    constrain_physical: bool = True,
) -> dict:
    """Fit univariate or multivariate log-linear permeability transform in log10(K) space.

    Args:
        poro: Porosity array (fraction, > 0).
        perm: Permeability array (mD, > 0).
        equation_type: ``'power_law'`` or ``'semilog_exp'``.
        extra_values: Optional mapping of predictor name (``'VSHALE'``, ``'SWIRR'``,
            ``'DT'``) to 1-D array aligned with ``poro`` and ``perm``.
        constrain_physical: When True (default), enforces physical sign bounds
            ($b\\geq0$, $c_{V_{sh}}\\leq0$, $c_{S_{wirr}}\\leq0$; $c_{DT}$ unconstrained).

    Returns:
        dict with keys ``a``, ``b``, ``c`` (VSHALE slope if active), ``extra_coeffs``,
        ``predictor_medians``, ``r2``, ``r2_adj``, ``rmse``, ``count``, ``physical_warning``.
    """
    eq = (
        "semilog_exp"
        if str(equation_type or "power_law").strip().lower()
        in ("semilog_exp", "semilog", "exponential")
        else "power_law"
    )
    poro_arr = np.asarray(poro, dtype=float)
    perm_arr = np.asarray(perm, dtype=float)
    raw_extra = {
        str(k).strip().upper(): np.asarray(v, dtype=float)
        for k, v in (extra_values or {}).items()
        if v is not None
    }
    ordered_extra = [k for k in MULTIVARIATE_PREDICTOR_ORDER if k in raw_extra]
    for k in raw_extra:
        if k not in ordered_extra:
            ordered_extra.append(k)

    valid = (
        np.isfinite(poro_arr) & np.isfinite(perm_arr) & (poro_arr > 0) & (perm_arr > 0)
    )
    for k in ordered_extra:
        arr = raw_extra[k]
        if len(arr) != len(poro_arr):
            continue
        valid = valid & np.isfinite(arr)
        if k in ("SWIRR", "DT"):
            valid = valid & (arr > 0)

    p_v = poro_arr[valid]
    k_v = perm_arr[valid]
    extra_v = {
        k: raw_extra[k][valid]
        for k in ordered_extra
        if len(raw_extra[k]) == len(poro_arr)
    }
    count_n = int(len(p_v))
    predictor_medians = {
        k: round(float(np.median(arr)), 4) for k, arr in extra_v.items() if len(arr) > 0
    }

    default_a, default_b = (0.05, 14.0) if eq == "semilog_exp" else (1.0, 1.0)
    extra_coeffs: dict[str, float] = dict.fromkeys(ordered_extra, 0.0)

    if count_n == 0:
        return {
            "a": default_a,
            "b": default_b,
            "c": extra_coeffs.get("VSHALE"),
            "extra_coeffs": extra_coeffs,
            "predictor_medians": predictor_medians,
            "r2": None,
            "r2_adj": None,
            "rmse": None,
            "count": 0,
            "physical_warning": False,
        }

    if count_n == 1:
        a_single = float(f"{max(1e-8, float(k_v[0])):.4g}")
        return {
            "a": a_single,
            "b": 0.0,
            "c": extra_coeffs.get("VSHALE"),
            "extra_coeffs": extra_coeffs,
            "predictor_medians": predictor_medians,
            "r2": None,
            "r2_adj": None,
            "rmse": None,
            "count": 1,
            "physical_warning": False,
        }

    y = np.log10(np.clip(k_v, 1e-6, None))
    x_phi = p_v if eq == "semilog_exp" else np.log10(np.clip(p_v, 1e-6, None))

    # Build design columns; drop degenerate (near-constant) predictors or when N is too small
    cols: list[np.ndarray] = [np.ones(count_n, dtype=float)]
    col_names: list[str] = ["INTERCEPT"]
    col_scales: list[float] = [1.0]
    lb: list[float] = [-16.0]
    ub: list[float] = [16.0]

    phi_std = float(np.std(x_phi))
    if phi_std > 1e-8:
        cols.append(x_phi / phi_std)
        col_names.append("PHI")
        col_scales.append(phi_std)
        lb.append(0.0 if constrain_physical else -np.inf)
        ub.append(np.inf)

    # Allow extra predictors only when we have enough samples (N >= params + 1) and variance
    for k in ordered_extra:
        if k not in extra_v:
            continue
        if count_n < len(cols) + 2:
            continue
        xk = _transform_extra_predictor(k, extra_v[k])
        xk_std = float(np.std(xk))
        if xk_std <= 1e-6:
            continue
        cols.append(xk / xk_std)
        col_names.append(k)
        col_scales.append(xk_std)
        if constrain_physical and k in ("VSHALE", "SWIRR"):
            lb.append(-np.inf)
            ub.append(0.0)
        else:
            lb.append(-np.inf)
            ub.append(np.inf)

    X = np.column_stack(cols)
    if len(cols) == 1:
        log10_a = float(np.median(y))
        beta_map = {"INTERCEPT": log10_a}
    else:
        try:
            if constrain_physical:
                sol = lsq_linear(X, y, bounds=(lb, ub))
                beta_scaled = sol.x
            else:
                beta_scaled, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            beta_map = {
                name: float(val / scale)
                for name, val, scale in zip(
                    col_names, beta_scaled, col_scales, strict=True
                )
            }
        except Exception as e:
            logger.warning(f"Multivariate poroperm fit failed, using fallback: {e}")
            beta_map = {"INTERCEPT": float(np.median(y))}

    log10_a_fit = float(np.clip(beta_map.get("INTERCEPT", 0.0), -16.0, 16.0))
    a_raw = float(10.0**log10_a_fit)
    a_val = (
        round(a_raw, 2)
        if (eq == "power_law" and a_raw >= 1.0 and a_raw < 1e7)
        else float(f"{max(1e-12, a_raw):.4g}")
    )
    b_val = round(float(beta_map.get("PHI", 0.0)), 3)
    for k in ordered_extra:
        raw_c = float(beta_map.get(k, 0.0))
        # Use 4 decimals for DT (since DT is ~50-120 us/ft, slope is ~0.01-0.05) and 3 decimals otherwise
        extra_coeffs[k] = round(raw_c, 4 if k == "DT" else 3)

    pred_k = eval_multivariate_poroperm(
        p_v,
        a_val,
        b_val,
        equation_type=eq,
        extra_values=extra_v,
        extra_coeffs=extra_coeffs,
    )
    log_k_pred = np.log10(np.clip(pred_k, 1e-6, None))
    ss_res = float(np.sum((y - log_k_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2_val = round(1.0 - ss_res / ss_tot, 4) if ss_tot > 1e-12 else 0.0
    rmse_val = round(float(np.sqrt(ss_res / count_n)), 4)

    n_predictors = max(1, len(cols) - 1)
    if count_n > n_predictors + 1 and ss_tot > 1e-12:
        r2_adj_val = round(
            1.0
            - (1.0 - (1.0 - ss_res / ss_tot))
            * (count_n - 1)
            / (count_n - n_predictors - 1),
            4,
        )
    else:
        r2_adj_val = r2_val

    physical_warning = bool(
        b_val < 0.0
        or extra_coeffs.get("VSHALE", 0.0) > 0.0
        or extra_coeffs.get("SWIRR", 0.0) > 0.0
    )

    return {
        "a": a_val,
        "b": b_val,
        "c": extra_coeffs.get("VSHALE"),
        "extra_coeffs": extra_coeffs,
        "predictor_medians": predictor_medians,
        "r2": r2_val,
        "r2_adj": r2_adj_val,
        "rmse": rmse_val,
        "count": count_n,
        "physical_warning": physical_warning,
    }


def fit_poroperm_curve(poro, perm, equation_type="power_law"):
    """Estimate a and b constants of best fit given core porosity and permeability values.

    Args:
        poro (array-like): Core porosity (frac).
        perm (array-like): Core permeability (mD).
        equation_type (str, optional): ``'power_law'`` ($K=a\\phi^b$) or
            ``'semilog_exp'`` ($K=a10^{b\\phi}$). Defaults to ``'power_law'``.

    Returns:
        tuple: a and b constants from the best-fit curve.
    """
    try:
        poro_arr = np.asarray(poro, dtype=float)
        perm_arr = np.asarray(perm, dtype=float)
        valid_data = (
            np.isfinite(poro_arr)
            & np.isfinite(perm_arr)
            & (poro_arr > 0)
            & (perm_arr > 0)
        )
        if not np.any(valid_data):
            logger.warning("No valid data points for poroperm curve fitting.")
            return 1, 1

        eq = str(equation_type or "power_law").strip().lower()
        p_v = poro_arr[valid_data]
        k_v = perm_arr[valid_data]
        if eq in ("semilog_exp", "semilog", "exponential"):
            if len(p_v) < 2 or float(np.std(p_v)) <= 1e-8:
                return round(float(np.median(k_v)), 4), 0.0
            b_slope, log10_a = np.polyfit(p_v, np.log10(np.clip(k_v, 1e-6, None)), 1)
            a_raw = float(np.clip(10.0**log10_a, 1e-8, 1e8))
            a_val = float(f"{a_raw:.4g}")
            b_val = round(float(b_slope), 3)
            return a_val, b_val

        popt, _ = curve_fit(power_law_func, p_v, k_v, nan_policy="omit")
        a = [round(c) for c in popt][0]
        b = [round(c, 3) for c in popt][1]
        return a, b
    except RuntimeError as e:
        logger.error(f"Curve fit failed for poroperm: {e}")
        return 1, 1
    except Exception as e:
        logger.error(e)
        return 1, 1


from quick_pp.scal import (  # noqa: E402, F401 - public re-exports
    brooks_corey_relperm,
    corey_relperm,
    correct_core_data,
    dean_stark_cbw_correction,
    dean_stark_saturation_correction,
    estimate_cbw_from_qv,
    fit_grain_density_correlation,
    fit_relperm,
    generate_swof_table,
    grain_density_from_correlation,
    humidity_to_total_porosity,
    klinkenberg_permeability_correction,
    let_relperm,
    normalize_water_saturation,
    overburden_permeability_correction,
    overburden_poroperm_correction,
    overburden_porosity_correction,
    pc_lab_to_reservoir,
)


def leverett_j(pc, ift, theta, perm, phit):
    """Estimate Leverett J.

    Args:
        pc (float or np.ndarray): Capillary pressure (psi).
        ift (float): Interfacial tension (dynes/cm).
        theta (float): Wetting angle (degree).
        perm (float or np.ndarray): Permeability (mD).
        phit (float or np.ndarray): Total porosity (frac).

    Returns:
        float or np.ndarray: Leverett J value.
    """
    return (
        Config.LEVERETT_J_CONST
        * pc
        / (ift * abs(np.cos(np.radians(theta))))
        * (np.maximum(perm, 0.0) / np.maximum(phit, 1e-6)) ** (0.5)
    )


def sw_skelt_harrison(depth, fwl, a, b, c, d, clip=True):
    """Estimate water saturation based on Skelt-Harrison.

    Args:
        depth (float or np.ndarray): True vertical depth.
        fwl (float): Free water level in true vertical depth.
        a (float): a constant from the best-fit curve.
        b (float): b constant from the best-fit curve.
        c (float): c constant from the best-fit curve.
        d (float): d constant from the best-fit curve.
        clip (bool, optional): Clip resulting Sw to [0, 1] and enforce Sw=1 at/below FWL.
            Defaults to True.

    Returns:
        float or np.ndarray: Water saturation.
    """
    is_scalar = np.isscalar(depth) and np.isscalar(fwl)
    h = np.maximum(fwl - depth, 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sw = skelt_harrison_func(h, a, b, c, d)
    if clip:
        sw = np.where(fwl - depth <= 0, 1.0, np.clip(sw, 0.0, 1.0))
    return float(sw) if is_scalar else sw


def sw_lambda(phit, h, a, b, lamda):
    """Estimate water saturation based on Lambda model (Thomeer-type Hyperbolic).

    Args:
        phit (float): Total porosity in fraction.
        h (float): Height above free water level.
        a (float): A constant from the best-fit curve.
        b (float): B constant from the best-fit curve.
        lamda (float): Lambda constant from the best-fit curve, related to pore size distribution.

    Returns:
        float: Water saturation.
    """
    return (a / (h * phit**b)) ** (1 / lamda)


def sw_cuddy(phit, h, a, b):
    """Estimate water saturation based on Cuddy's.

    Args:
        phit (float): Total porosity (frac).
        h (float): Height above free water level.
        a (float): Fitting parameter.
        b (float): Fitting parameter (negative value).

    Returns:
        float: Water saturation.
    """
    return a / (h**b * phit)


def sw_shf_leverett_j(
    perm,
    phit,
    depth,
    fwl,
    ift,
    theta,
    gw,
    ghc,
    a,
    b,
    phie=None,
    swirr=0.0,
    unit="imperial",
    clip=True,
):
    """Estimate water saturation based on Leverett J function.

    Args:
        perm (float or np.ndarray): Permeability (mD).
        phit (float or np.ndarray): Total porosity (frac).
        depth (float or np.ndarray): True vertical depth (ft or m).
        fwl (float): Free water level in true vertical depth (ft or m).
        ift (float): Interfacial tension (dynes/cm).
        theta (float): Wetting angle (degree).
        gw (float): Water density (g/cc).
        ghc (float): Hydrocarbon density (g/cc).
        a (float or np.ndarray): A constant from J function ($J = a \\cdot S_{wn}^{-b}$).
        b (float or np.ndarray): B constant from J function.
        phie (float or np.ndarray, optional): Effective porosity (frac), required for clay bound
            water conversion to total water saturation. Defaults to None.
        swirr (float or np.ndarray, optional): Irreducible water saturation fraction to un-normalize
            $S_{wn}$ ($S_w = S_{wirr} + (1 - S_{wirr}) S_{wn}$). Defaults to 0.0.
        unit (str, optional): Depth unit system, `'imperial'`/`'ft'` (0.433 psi/ft per g/cc) or
            `'metric'`/`'m'` (1.4206 psi/m per g/cc). Defaults to `'imperial'`.
        clip (bool, optional): Clip resulting saturation to [0.0, 1.0] and set 1.0 at/below FWL.
            Defaults to True.

    Returns:
        float or np.ndarray: Water saturation from saturation height function.
    """
    is_scalar = (
        np.isscalar(perm)
        and np.isscalar(phit)
        and np.isscalar(depth)
        and np.isscalar(fwl)
        and np.isscalar(a)
        and np.isscalar(b)
    )
    conv = 0.433 * 3.28084 if str(unit).strip().lower() in ("metric", "m") else 0.433
    h = np.maximum(fwl - depth, 0.0)
    pc = h * (gw - ghc) * conv
    j_val = leverett_j(pc, ift, theta, perm, phit)
    b_abs = np.abs(b)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        shf = np.where(
            (h > 0) & (j_val > 0) & (a > 0) & (b_abs > 0),
            (a / j_val) ** (1.0 / b_abs),
            1.0,
        )

    if swirr is not None:
        shf = swirr + (1.0 - swirr) * shf

    if phie is not None:
        swb = np.clip(1.0 - (phie / np.maximum(phit, 1e-6)), 0.0, 1.0)
        shf = shf * (1.0 - swb) + swb

    if clip:
        shf = np.where(fwl - depth <= 0, 1.0, np.clip(shf, 0.0, 1.0))

    if is_scalar:
        return float(shf)
    if isinstance(depth, pd.Series):
        return pd.Series(shf, index=depth.index)
    return shf


def calc_pseudo_j(
    depth,
    fwl,
    perm,
    poro,
    gw=1.05,
    ghc=0.80,
    ift=30.0,
    theta=30.0,
    unit="metric",
    formulation="leverett_pc",
):
    """Compute log-derived Pseudo-J function at open-hole log depths.

    Inverts the capillary-pressure / height-above-FWL relationship directly from
    wireline logs without laboratory SCAL capillary pressure curves:

    1. Height above FWL: $h = \\max(\\text{TVDSS}_{\\text{FWL}} - \\text{TVDSS}, 0)$.
    2. Buoyancy capillary pressure: $P_c = c_{\\text{unit}} (\\rho_w - \\rho_{hc}) h$,
       where $c_{\\text{unit}} = 0.433$ psi/ft (imperial) or $0.433 \\times 3.28084$ psi/m (metric).
    3. Pseudo-J formulation:
       - ``'leverett_pc'`` (default, dimensionless, directly comparable to lab SCAL Leverett-J):
         $$J_{\\text{pseudo}} = 0.2166 \\cdot \\frac{P_c}{\\sigma |\\cos\\theta|} \\sqrt{\\frac{k}{\\phi}}$$
       - ``'height'`` (simplified single-fluid-leg form, omitting $\\Delta\\rho$ and $\\sigma\\cos\\theta$):
         $$J_{\\text{pseudo}} = h \\sqrt{\\frac{k}{\\phi}}$$

    Args:
        depth (float or array-like): True vertical depth subsea (TVDSS, m or ft).
        fwl (float or array-like): Free Water Level (TVDSS, same unit as ``depth``).
        perm (float or array-like): Core-calibrated transform permeability ``PERM_TRANS`` (mD).
        poro (float or array-like): Porosity (``PHIE`` or ``PHIT``, fraction).
        gw (float or array-like, optional): Formation water density (g/cc). Defaults to 1.05.
        ghc (float or array-like, optional): Hydrocarbon density (g/cc). Defaults to 0.80.
        ift (float or array-like, optional): Reservoir interfacial tension (dynes/cm). Defaults to 30.0.
        theta (float or array-like, optional): Contact angle (degrees). Defaults to 30.0.
        unit (str, optional): ``'metric'``/``'m'`` or ``'imperial'``/``'ft'``. Defaults to ``'metric'``.
        formulation (str, optional): ``'leverett_pc'`` or ``'height'``. Defaults to ``'leverett_pc'``.

    Returns:
        float, np.ndarray, or pd.Series: Pseudo-J values (NaN where $h \\le 0$, $k \\le 0$, or $\\phi \\le 0$).
    """
    is_scalar = (
        np.isscalar(depth)
        and np.isscalar(fwl)
        and np.isscalar(perm)
        and np.isscalar(poro)
    )
    depth_is_series = isinstance(depth, pd.Series)
    depth_arr = np.asarray(depth, dtype=float)
    fwl_arr = np.asarray(fwl, dtype=float)
    perm_arr = np.asarray(perm, dtype=float)
    poro_arr = np.asarray(poro, dtype=float)

    h = fwl_arr - depth_arr
    valid = (
        np.isfinite(h)
        & np.isfinite(perm_arr)
        & np.isfinite(poro_arr)
        & (h > 0.0)
        & (perm_arr > 0.0)
        & (poro_arr > 0.0)
    )
    sqrt_kp = np.where(
        valid, np.sqrt(np.maximum(perm_arr, 0.0) / np.maximum(poro_arr, 1e-6)), np.nan
    )

    form = str(formulation or "leverett_pc").strip().lower()
    if form in ("height", "simplified", "h_sqrt_k_phi"):
        j_val = np.where(valid, h * sqrt_kp, np.nan)
    else:
        conv = (
            0.433 * 3.28084
            if str(unit or "metric").strip().lower() in ("metric", "m")
            else 0.433
        )
        delta_rho = np.maximum(
            np.asarray(gw, dtype=float) - np.asarray(ghc, dtype=float), 1e-6
        )
        pc = np.where(valid, h * delta_rho * conv, np.nan)
        ift_arr = np.maximum(np.asarray(ift, dtype=float), 1e-6)
        cos_theta = np.maximum(
            np.abs(np.cos(np.radians(np.asarray(theta, dtype=float)))), 1e-6
        )
        j_val = np.where(
            valid,
            Config.LEVERETT_J_CONST * pc / (ift_arr * cos_theta) * sqrt_kp,
            np.nan,
        )

    if is_scalar:
        return float(j_val)
    if depth_is_series:
        return pd.Series(j_val, index=depth.index)
    return j_val


def sw_shf_pseudo_j(
    perm,
    poro,
    depth,
    fwl,
    a,
    b,
    gw=1.05,
    ghc=0.80,
    ift=30.0,
    theta=30.0,
    phie=None,
    swirr=0.0,
    unit="metric",
    formulation="leverett_pc",
    clip=True,
):
    """Evaluate water saturation from a fitted Pseudo-J Saturation-Height Function.

    Inverts $J_{\\text{pseudo}} = a \\cdot S_w^{-b}$ (or $a \\cdot S_{wn}^{-b}$ when ``swirr > 0``):
      $$S_{w,\\text{SHF}} = S_{wirr} + (1 - S_{wirr}) \\left(\\frac{a}{J_{\\text{pseudo}}}\\right)^{1/b}$$

    Supports both ``'leverett_pc'`` (buoyancy-scaled dimensionless Leverett-J) and
    ``'height'`` (simplified $h\\sqrt{k/\\phi}$) formulations.
    """
    form = str(formulation or "leverett_pc").strip().lower()
    if form not in ("height", "simplified", "h_sqrt_k_phi"):
        return sw_shf_leverett_j(
            perm=perm,
            phit=poro,
            depth=depth,
            fwl=fwl,
            ift=ift,
            theta=theta,
            gw=gw,
            ghc=ghc,
            a=a,
            b=b,
            phie=phie,
            swirr=swirr,
            unit=unit,
            clip=clip,
        )

    is_scalar = (
        np.isscalar(perm)
        and np.isscalar(poro)
        and np.isscalar(depth)
        and np.isscalar(fwl)
        and np.isscalar(a)
        and np.isscalar(b)
    )
    depth_is_series = isinstance(depth, pd.Series)
    h = np.asarray(fwl, dtype=float) - np.asarray(depth, dtype=float)
    j_val = calc_pseudo_j(
        depth=depth,
        fwl=fwl,
        perm=perm,
        poro=poro,
        unit=unit,
        formulation="height",
    )
    b_abs = np.abs(np.asarray(b, dtype=float))
    a_arr = np.asarray(a, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        shf = np.where(
            (h > 0) & np.isfinite(j_val) & (j_val > 0) & (a_arr > 0) & (b_abs > 0),
            (a_arr / j_val) ** (1.0 / b_abs),
            1.0,
        )

    if swirr is not None:
        shf = swirr + (1.0 - swirr) * shf

    if phie is not None:
        swb = np.clip(1.0 - (phie / np.maximum(poro, 1e-6)), 0.0, 1.0)
        shf = shf * (1.0 - swb) + swb

    if clip:
        shf = np.where(h <= 0, 1.0, np.clip(shf, 0.0, 1.0))

    if is_scalar:
        return float(shf)
    if depth_is_series:
        return pd.Series(shf, index=depth.index)
    return shf


def fit_pseudo_j_params(
    log_df: pd.DataFrame,
    sat_col: str = "SW",
    j_col: str = "J_PSEUDO",
    rock_flag_col: str = "ROCK_FLAG",
    fit_scope: str = "per_rt",
    formulation: str = "leverett_pc",
    use_binning: bool = True,
    n_bins: int = 25,
    min_points: int = 4,
    dampen_outliers: bool = True,
) -> dict:
    """Fit Pseudo-J power-law parameters per rock type or globally.

    $$
    J_{pseudo}=aS_w^{-b}
    $$

    Uses optional equal-count quantile binning in ``log(J_pseudo)`` space to prevent
    thick homogeneous pay intervals from dominating transition-zone leverage, followed
    by robust IRLS log-space regression.

    Returns:
        dict with keys:
          - ``fits``: mapping ``str(rf) -> {a, b, rmse, r2, sw_rmse, count, sw_iqr, sw_span}``
          - ``binned_points``: list of ``{rock_flag, sw, j, count}`` bin centroids for plotting
          - ``warnings``: list of diagnostic warning strings (e.g., narrow transition zone)
    """
    form = str(formulation or "leverett_pc").strip().lower()
    a_max = 1e7 if form in ("height", "simplified", "h_sqrt_k_phi") else 50.0
    scope = (
        "global" if str(fit_scope or "per_rt").strip().lower() == "global" else "per_rt"
    )

    if (
        log_df is None
        or log_df.empty
        or sat_col not in log_df.columns
        or j_col not in log_df.columns
    ):
        return {
            "fits": {},
            "binned_points": [],
            "warnings": ["No valid log samples for Pseudo-J fitting."],
        }

    work = log_df.copy()
    work[sat_col] = pd.to_numeric(work[sat_col], errors="coerce")
    work[j_col] = pd.to_numeric(work[j_col], errors="coerce")
    if rock_flag_col not in work.columns or scope == "global":
        work["_RF_FIT"] = 1
    else:
        work["_RF_FIT"] = pd.to_numeric(work[rock_flag_col], errors="coerce")
    work = work[
        work[sat_col].notna()
        & work[j_col].notna()
        & work["_RF_FIT"].notna()
        & (work[sat_col] > 0.0)
        & (work[sat_col] <= 1.0)
        & (work[j_col] > 0.0)
    ].copy()
    if work.empty:
        return {
            "fits": {},
            "binned_points": [],
            "warnings": ["No valid positive (Sw, J_pseudo) pairs after filtering."],
        }

    work["_RF_FIT"] = work["_RF_FIT"].round().astype(int)
    fits: dict = {}
    binned_points: list[dict] = []
    warnings: list[str] = []

    for rf_val, grp in work.groupby("_RF_FIT"):
        sw_raw = grp[sat_col].to_numpy(dtype=float)
        j_raw = grp[j_col].to_numpy(dtype=float)
        n_raw = int(len(sw_raw))
        if n_raw < max(2, int(min_points)):
            warnings.append(
                f"RT {int(rf_val)} has only {n_raw} valid log sample(s) (minimum {min_points}) — skipped."
            )
            continue

        sw_iqr = float(np.percentile(sw_raw, 75) - np.percentile(sw_raw, 25))
        sw_span = float(np.percentile(sw_raw, 95) - np.percentile(sw_raw, 5))
        if sw_iqr < 0.06:
            scope_lbl = "Global fit" if scope == "global" else f"RT {int(rf_val)}"
            warnings.append(
                f"{scope_lbl}: narrow saturation spread (IQR={sw_iqr:.3f}) — limited transition-zone coverage may make exponent b sensitive."
            )

        sw_fit_arr = sw_raw
        j_fit_arr = j_raw
        n_bins_eff = min(max(6, min(int(n_bins), 60)), max(3, n_raw // 2))
        if use_binning and n_raw >= 10:
            log_j = np.log(np.clip(j_raw, 1e-8, 1e12))
            edges = np.quantile(log_j, np.linspace(0.0, 1.0, n_bins_eff + 1))
            edges = np.unique(edges)
            if len(edges) >= 4:
                b_sw = []
                b_j = []
                for bi in range(len(edges) - 1):
                    lo = edges[bi]
                    hi = edges[bi + 1]
                    if bi == len(edges) - 2:
                        m_bin = (log_j >= lo) & (log_j <= hi)
                    else:
                        m_bin = (log_j >= lo) & (log_j < hi)
                    cnt = int(np.sum(m_bin))
                    if cnt >= 2:
                        med_sw = float(np.median(sw_raw[m_bin]))
                        med_j = float(np.median(j_raw[m_bin]))
                        b_sw.append(med_sw)
                        b_j.append(med_j)
                        binned_points.append(
                            {
                                "rock_flag": int(rf_val),
                                "sw": round(med_sw, 5),
                                "j": round(med_j, 5),
                                "count": cnt,
                            }
                        )
                if len(b_sw) >= 3:
                    sw_fit_arr = np.asarray(b_sw, dtype=float)
                    j_fit_arr = np.asarray(b_j, dtype=float)

        a_val, b_val, _, _, _ = _robust_fit_j_logspace(
            sw_fit_arr, j_fit_arr, dampen_outliers=dampen_outliers, a_max=a_max
        )

        # Evaluate fit diagnostics against all raw points in the group
        j_pred = np.clip(
            a_val * np.power(np.clip(sw_raw, 1e-4, 1.0), -b_val), 1e-8, 1e12
        )
        y_log = np.log(np.clip(j_raw, 1e-8, 1e12))
        yp_log = np.log(j_pred)
        ss_res_log = float(np.sum((y_log - yp_log) ** 2))
        ss_tot_log = float(np.sum((y_log - float(np.mean(y_log))) ** 2))
        r2_log = max(0.0, 1.0 - ss_res_log / ss_tot_log) if ss_tot_log > 1e-12 else 0.0

        sw_pred = np.clip(
            np.power(
                np.clip(a_val / np.maximum(j_raw, 1e-8), 1e-12, 1e12),
                1.0 / max(b_val, 1e-4),
            ),
            0.0,
            1.0,
        )
        sw_rmse = float(np.sqrt(np.mean((sw_raw - sw_pred) ** 2)))
        j_rmse = float(np.sqrt(np.mean((j_raw - j_pred) ** 2)))

        fits[str(int(rf_val))] = {
            "a": round(float(a_val), 4),
            "b": round(float(b_val), 4),
            "rmse": round(sw_rmse, 4),
            "sw_rmse": round(sw_rmse, 4),
            "j_rmse": round(j_rmse, 4),
            "r2": round(r2_log, 4),
            "count": n_raw,
            "sw_iqr": round(sw_iqr, 4),
            "sw_span": round(sw_span, 4),
        }

    return {"fits": fits, "binned_points": binned_points, "warnings": warnings}


def sw_shf_cuddy(phit, depth, fwl, gw, ghc, a, b, unit="imperial", clip=True):
    """Estimate water saturation based on Cuddy's saturation height function.

    Args:
        phit (float or np.ndarray): Porosity (frac).
        depth (float or np.ndarray): True vertical depth (ft or m).
        fwl (float): Free water level in true vertical depth (ft or m).
        gw (float): Water density (g/cc).
        ghc (float): Hydrocarbon density (g/cc).
        a (float): Fitting parameter.
        b (float): Fitting parameter.
        unit (str, optional): `'imperial'`/`'ft'` or `'metric'`/`'m'`. Defaults to `'imperial'`.
        clip (bool, optional): Clip resulting saturation to [0.0, 1.0]. Defaults to True.

    Returns:
        float or np.ndarray: Water saturation from saturation height function.
    """
    is_scalar = np.isscalar(phit) and np.isscalar(depth) and np.isscalar(fwl)
    conv = 0.433 * 3.28084 if str(unit).strip().lower() in ("metric", "m") else 0.433
    h = np.maximum(fwl - depth, 0.0)
    b_abs = np.abs(b)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        shf = np.where(
            (h > 0) & (phit > 0),
            a / (((h * (gw - ghc) * conv) ** b_abs) * phit),
            1.0,
        )
    if clip:
        shf = np.where(fwl - depth <= 0, 1.0, np.clip(shf, 0.0, 1.0))
    return float(shf) if is_scalar else shf


# ---------------------------------------------------------------------------
# Brooks-Corey, Thomeer and Lambda capillary-pressure saturation-height models.
# Pc inputs are at reservoir conditions (convert lab Pc with
# quick_pp.scal.pc_lab_to_reservoir first). Pc and Pd share the same unit (e.g. psi).
# ---------------------------------------------------------------------------


def _height_to_pc(depth, fwl, gw, ghc, unit="imperial"):
    """Reservoir capillary pressure [psi] from height above FWL.

    $$
    P_c=h(\\rho_w-\\rho_{hc})c_{unit},\\qquad
    h=\\max(\\mathrm{FWL}-\\mathrm{TVDSS},0)
    $$

    Here $c_{unit}=0.433$ psi/ft per g/cm$^3$ for imperial depths, or
    $0.433\\times3.28084$ psi/m per g/cm$^3$ for metric depths.
    """
    conv = 0.433 * 3.28084 if str(unit).strip().lower() in ("metric", "m") else 0.433
    h = np.maximum(np.asarray(fwl, dtype=float) - np.asarray(depth, dtype=float), 0.0)
    return h * (np.asarray(gw, dtype=float) - np.asarray(ghc, dtype=float)) * conv


def brooks_corey_pc_func(pc, swirr, pd, lam):
    """Water saturation from capillary pressure with the Brooks-Corey (1964) model.

    $$
    S_w=
    \\begin{cases}
    S_{wirr}+(1-S_{wirr})\\left(\\frac{P_d}{P_c}\\right)^\\lambda,
      & P_c>P_d,\\\\
    1, & P_c\\leq P_d
    \\end{cases}
    $$

    Args:
        pc (float or np.ndarray): Capillary pressure (same unit as ``pd``).
        swirr (float): Irreducible water saturation [fraction].
        pd (float): Displacement (entry) pressure.
        lam (float): Pore-size distribution index lambda (> 0).

    Returns:
        float or np.ndarray: Water saturation [fraction].

    References:
        Brooks, R.H. and Corey, A.T. (1964). Hydraulic Properties of Porous Media.
        Hydrology Paper No. 3, Colorado State University.
    """
    pc_arr = np.asarray(pc, dtype=float)
    pd_v = max(float(pd), 1e-9)
    lam_v = max(float(lam), 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        swn = np.where(
            pc_arr > pd_v, np.power(pd_v / np.maximum(pc_arr, 1e-12), lam_v), 1.0
        )
    sw = float(swirr) + (1.0 - float(swirr)) * swn
    sw = np.where(np.isfinite(pc_arr), sw, np.nan)
    return float(sw) if np.ndim(sw) == 0 else sw


def fit_brooks_corey_pc(sw, pc):
    """Fit Brooks-Corey (Swirr, Pd, lambda) to core Sw-Pc data by bounded least squares.

    Args:
        sw (array-like): Core water saturation [fraction].
        pc (array-like): Capillary pressure (positive).

    Returns:
        tuple: ``(swirr, pd, lam)``. Raises ``ValueError`` with fewer than 3 valid points.
    """
    sw_arr = np.asarray(sw, dtype=float)
    pc_arr = np.asarray(pc, dtype=float)
    mask = (
        np.isfinite(sw_arr)
        & np.isfinite(pc_arr)
        & (pc_arr > 0)
        & (sw_arr >= 0)
        & (sw_arr <= 1)
    )
    sw_arr, pc_arr = sw_arr[mask], pc_arr[mask]
    if len(sw_arr) < 3:
        raise ValueError("Brooks-Corey fit needs at least 3 valid (Sw, Pc) points.")
    swirr0 = float(np.clip(np.min(sw_arr) * 0.9, 0.0, 0.9))
    pd0 = float(np.min(pc_arr))
    popt, _ = curve_fit(
        brooks_corey_pc_func,
        pc_arr,
        sw_arr,
        p0=[swirr0, pd0, 1.0],
        bounds=([0.0, 1e-6, 0.05], [0.99, float(np.max(pc_arr)), 10.0]),
        maxfev=8000,
    )
    return tuple(float(v) for v in popt)


def thomeer_func(pc, bv_inf, pd, g):
    """Bulk volume occupied by the non-wetting phase from the Thomeer (1960) hyperbola.

    $$
    B_v=
    \\begin{cases}
    B_{v\\infty}\\exp\\!\\left(
      -\\frac{G}{\\log_{10}(P_c/P_d)}\\right), & P_c>P_d,\\\\
    0, & P_c\\leq P_d
    \\end{cases}
    $$

    Args:
        pc (float or np.ndarray): Capillary pressure (same unit as ``pd``).
        bv_inf (float): Non-wetting bulk volume at infinite Pc [fraction of bulk volume,
            ~ effective porosity].
        pd (float): Displacement (entry) pressure.
        g (float): Pore geometrical factor G (> 0).

    Returns:
        float or np.ndarray: Non-wetting phase bulk volume [fraction of bulk volume].

    References:
        Thomeer, J.H.M. (1960). Introduction of a Pore Geometrical Factor Defined by the
        Capillary Pressure Curve. Journal of Petroleum Technology, 12(3), 73-77.
    """
    pc_arr = np.asarray(pc, dtype=float)
    pd_v = max(float(pd), 1e-9)
    g_v = max(float(g), 1e-9)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_ratio = np.log10(np.maximum(pc_arr, 1e-12) / pd_v)
        bv = np.where(log_ratio > 0.0, float(bv_inf) * np.exp(-g_v / log_ratio), 0.0)
    bv = np.where(np.isfinite(pc_arr), bv, np.nan)
    return float(bv) if np.ndim(bv) == 0 else bv


def fit_thomeer(bv, pc):
    """Fit Thomeer (Bv_inf, Pd, G) to non-wetting bulk-volume vs Pc data (e.g. MICP).

    Args:
        bv (array-like): Non-wetting phase bulk volume [fraction], e.g. ``phi * (1 - Sw)``.
        pc (array-like): Capillary pressure (positive).

    Returns:
        tuple: ``(bv_inf, pd, g)``. Raises ``ValueError`` with fewer than 3 valid points.
    """
    bv_arr = np.asarray(bv, dtype=float)
    pc_arr = np.asarray(pc, dtype=float)
    mask = np.isfinite(bv_arr) & np.isfinite(pc_arr) & (pc_arr > 0) & (bv_arr >= 0)
    bv_arr, pc_arr = bv_arr[mask], pc_arr[mask]
    if len(bv_arr) < 3:
        raise ValueError("Thomeer fit needs at least 3 valid (Bv, Pc) points.")
    bv_max = float(np.max(bv_arr))
    if not 0.0 < bv_max < 1.0:
        raise ValueError("Thomeer fit needs non-wetting bulk volumes in (0, 1).")
    pos = pc_arr[bv_arr > 0]
    pd0 = float(np.min(pos)) * 0.9 if len(pos) else float(np.min(pc_arr))
    popt, _ = curve_fit(
        thomeer_func,
        pc_arr,
        bv_arr,
        p0=[min(bv_max * 1.05, 0.999), pd0, 0.3],
        bounds=([bv_max * 0.5 + 1e-9, 1e-6, 1e-3], [1.0, float(np.max(pc_arr)), 10.0]),
        maxfev=8000,
    )
    return tuple(float(v) for v in popt)


def lambda_func(pc, a, lam, b):
    """Water saturation from capillary pressure with the Lambda power-law model.

    $$
    S_w=AP_c^{-\\lambda}+B
    $$

    Args:
        pc (float or np.ndarray): Capillary pressure (positive).
        a (float): Multiplier A.
        lam (float): Exponent lambda (> 0).
        b (float): Asymptotic saturation B (tends to Swirr at high Pc).

    Returns:
        float or np.ndarray: Water saturation [fraction], not clipped.

    References:
        Wright, H.T. Jr. and Woody, L.D. Jr. (1955). Formation Evaluation of the Borregos and
        Seeligson Field. SPE-512-G, Petroleum Transactions AIME.

        Harrison, B. and Jing, X.D. (2001). Saturation Height Methods and Their Impact on
        Volumetric Hydrocarbon in Place Estimates. SPE-71326.
    """
    pc_arr = np.asarray(pc, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sw = float(a) * np.power(np.maximum(pc_arr, 1e-12), -abs(float(lam))) + float(b)
    sw = np.where(np.isfinite(pc_arr) & (pc_arr > 0), sw, np.nan)
    return float(sw) if np.ndim(sw) == 0 else sw


def fit_lambda_curve(sw, pc):
    """Fit Lambda (A, lambda, B) to core Sw-Pc data by bounded least squares.

    Args:
        sw (array-like): Core water saturation [fraction].
        pc (array-like): Capillary pressure (positive).

    Returns:
        tuple: ``(a, lam, b)``. Raises ``ValueError`` with fewer than 3 valid points.
    """
    sw_arr = np.asarray(sw, dtype=float)
    pc_arr = np.asarray(pc, dtype=float)
    mask = (
        np.isfinite(sw_arr)
        & np.isfinite(pc_arr)
        & (pc_arr > 0)
        & (sw_arr >= 0)
        & (sw_arr <= 1)
    )
    sw_arr, pc_arr = sw_arr[mask], pc_arr[mask]
    if len(sw_arr) < 3:
        raise ValueError("Lambda fit needs at least 3 valid (Sw, Pc) points.")
    b0 = float(np.clip(np.min(sw_arr) * 0.9, 0.0, 0.9))
    popt, _ = curve_fit(
        lambda_func,
        pc_arr,
        sw_arr,
        p0=[max(float(np.max(sw_arr)) - b0, 0.05), 0.5, b0],
        bounds=([0.0, 0.01, 0.0], [10.0, 5.0, 0.99]),
        maxfev=8000,
    )
    return tuple(float(v) for v in popt)


def sw_shf_brooks_corey(
    depth, fwl, gw, ghc, swirr, pd, lam, unit="imperial", clip=True
):
    """Water saturation vs height above FWL with the Brooks-Corey model.

    The capillary pressure is derived from height using
    $P_c=h(\\rho_w-\\rho_{hc})c_{unit}$, with $c_{unit}$ given in
    `_height_to_pc`. The displacement pressure $P_d$ must be in psi at
    reservoir conditions.

    Returns:
        float or np.ndarray: Water saturation [fraction] (1.0 at or below the FWL).
    """
    pc = _height_to_pc(depth, fwl, gw, ghc, unit)
    sw = np.asarray(brooks_corey_pc_func(pc, swirr, pd, lam), dtype=float)
    if clip:
        sw = np.clip(sw, 0.0, 1.0)
    return float(sw) if np.ndim(sw) == 0 else sw


def sw_shf_thomeer(
    phit, depth, fwl, gw, ghc, bv_inf, pd, g, unit="imperial", clip=True
):
    """Water saturation vs height above FWL with the Thomeer model.

    $S_w=1-B_v(P_c)/\\phi_t$, with $P_c$ from height in psi at reservoir
    conditions.

    Returns:
        float or np.ndarray: Water saturation [fraction] (1.0 at or below the FWL). NaN where
        ``phit <= 0``.
    """
    pc = _height_to_pc(depth, fwl, gw, ghc, unit)
    bv = np.asarray(thomeer_func(pc, bv_inf, pd, g), dtype=float)
    phit_a = np.asarray(phit, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sw = np.where(phit_a > 0.0, 1.0 - bv / phit_a, np.nan)
    if clip:
        sw = np.where(np.isfinite(sw), np.clip(sw, 0.0, 1.0), sw)
    return float(sw) if np.ndim(sw) == 0 else sw


def sw_shf_lambda(depth, fwl, gw, ghc, a, lam, b, unit="imperial", clip=True):
    """Water saturation vs height above FWL with the Lambda model.

    Pc is taken from height (psi, reservoir conditions); Sw = 1.0 at or below the FWL.

    Returns:
        float or np.ndarray: Water saturation [fraction].
    """
    pc = _height_to_pc(depth, fwl, gw, ghc, unit)
    sw = np.asarray(lambda_func(np.where(pc > 0, pc, np.nan), a, lam, b), dtype=float)
    sw = np.where(pc > 0, sw, 1.0)
    if clip:
        sw = np.clip(sw, 0.0, 1.0)
    return float(sw) if np.ndim(sw) == 0 else sw


#: Choo (2010) eq. 22 lower bound on clay-bound-water saturation. At this floor
#: eq. 20 returns exactly b = b0 (log10(1 + 1/0.001) ~= 3), i.e. clean rock.
CHOO_SWB_MIN = 0.001


def sw_shf_choo(
    perm, phit, phie, depth, fwl, ift, theta, gw, ghc, b0=0.4, unit="imperial"
):
    """Capillary water saturation from the Choo (2010) dual-water saturation-height function.

    Leverett J (eq. 17), with $P_c = P_b = h(\\rho_w-\\rho_{hc})c_{unit}$ (eq. 16):

    $$
    J=0.2166\\,\\frac{P_c}{\\sigma\\cos\\theta}\\sqrt{\\frac{k}{\\phi_t}}
    $$

    Clay-bound-water saturation (eqs. 21-22):

    $$
    S_{wb}=1-\\frac{\\phi_e}{\\phi_t},\\qquad 0.001\\le S_{wb}\\le 1
    $$

    Entry J and desaturation exponent (eqs. 19-20):

    $$
    \\log J_e=(2b_0-1)\\log(1+S_{wb}^{-1})+\\log(1+S_{wb}),\\qquad
    b=b_0\\,\\frac{\\log(1+S_{wb}^{-1})}{3}
    $$

    Capillary water saturation (eqs. 18, 23):

    $$
    S_{w,cap}=\\min\\left(1,\\ \\frac{J_e}{J^{\\,b}}\\right)
    $$

    Args:
        perm (float or np.ndarray): Absolute permeability $k$ [mD] (e.g. Choo 2010 eq. 9).
        phit (float or np.ndarray): Total porosity $\\phi_t$ incl. CBW [v/v].
        phie (float or np.ndarray): Effective porosity $\\phi_e$ excl. CBW [v/v].
        depth (float or np.ndarray): Sample depth, TVDSS [ft or m per ``unit``].
        fwl (float or np.ndarray): Free water level, TVDSS [same unit as ``depth``].
        ift (float or np.ndarray): Reservoir interfacial tension $\\sigma$ [dyne/cm].
        theta (float): Reservoir contact angle $\\theta$ [degrees], 0 <= theta < 90.
        gw (float or np.ndarray): Water density [g/cm3].
        ghc (float or np.ndarray): Hydrocarbon density [g/cm3]; must be < ``gw``.
        b0 (float): Clean-rock desaturation exponent $b_0$. Defaults to 0.4
            (paper range 0.3-0.5 for clean, homogeneous samples).
        unit (str, optional): Depth unit, ``'imperial'``/``'ft'`` or ``'metric'``/``'m'``.
            Defaults to ``'imperial'``.

    Returns:
        float or np.ndarray: Capillary water saturation [v/v of total pore volume].
        1.0 at or below the FWL; ``np.nan`` where inputs are missing or invalid.

    Raises:
        PhysicalBoundsError: If ``ift <= 0``, ``theta`` outside [0, 90), ``gw <= ghc``
            or ``b0 <= 0``.

    Assumptions:
        - Drainage capillary equilibrium in a water-wet clastic rock; imbibition,
          hysteresis and mixed/oil-wet rock are out of scope.
        - ``depth`` and ``fwl`` must share the same TVDSS datum; MD gives wrong heights.
        - Output is on a total-pore-volume basis (CBW included); compare against total
          water saturation (e.g. Waxman-Smits ``SWT``) as in Choo (2010) Fig. 9.
        - Clay-bound water does not desaturate with buoyancy (paper's dual-water premise);
          ``phie > phit`` (beyond 1e-6 rounding), ``phit`` outside (0, 1) or ``perm <= 0``
          are treated as invalid and return ``np.nan``.
        - $J_e/J^{b} > 1$ means the height is below the entry pressure, so the result
          is set to 1.0 (fully water saturated) rather than clipped silently.

    References:
        Choo, C.F. (2010). State-of-the-Art Permeability Determination from Well Logs
        to Predict Drainage Capillary Water Saturation in Clastic Rocks. SPWLA 51st
        Annual Logging Symposium, Perth, Australia, paper SPWLA-2010-68417, eqs. 16-23.
        Leverett, M.C. (1941). Capillary Behavior in Porous Solids. Trans. AIME, 142, 152-169.
    """
    ift_arr = np.asarray(ift, dtype=float)
    gw_arr = np.asarray(gw, dtype=float)
    ghc_arr = np.asarray(ghc, dtype=float)
    ctx = {
        "ift": float(np.nanmedian(ift_arr)) if ift_arr.size else np.nan,
        "theta": theta,
        "gw": float(np.nanmedian(gw_arr)) if gw_arr.size else np.nan,
        "ghc": float(np.nanmedian(ghc_arr)) if ghc_arr.size else np.nan,
        "b0": b0,
    }
    if ift_arr.size == 0 or not np.all(np.isfinite(ift_arr)) or np.any(ift_arr <= 0.0):
        raise PhysicalBoundsError(
            "Interfacial tension must be > 0 dyne/cm.", context=ctx
        )
    if not (0.0 <= float(theta) < 90.0):
        raise PhysicalBoundsError(
            "Choo SHF assumes water-wet rock: contact angle must be in [0, 90) degrees.",
            context=ctx,
        )
    if (
        gw_arr.size == 0
        or ghc_arr.size == 0
        or not np.all(np.isfinite(gw_arr))
        or not np.all(np.isfinite(ghc_arr))
        or np.any(gw_arr <= ghc_arr)
    ):
        raise PhysicalBoundsError(
            "Water density must be finite and exceed hydrocarbon density for buoyancy.",
            context=ctx,
        )
    if not np.isfinite(float(b0)) or float(b0) <= 0.0:
        raise PhysicalBoundsError("Desaturation exponent b0 must be > 0.", context=ctx)

    is_scalar = all(np.ndim(x) == 0 for x in (perm, phit, phie, depth, ift, gw, ghc))
    k = np.asarray(perm, dtype=float)
    pt = np.asarray(phit, dtype=float)
    pe = np.asarray(phie, dtype=float)
    h_raw = np.asarray(fwl, dtype=float) - np.asarray(depth, dtype=float)
    pc = _height_to_pc(depth, fwl, gw_arr, ghc_arr, unit)  # psi; NaN propagates

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        valid = (
            np.isfinite(k)
            & (k > 0.0)
            & np.isfinite(pt)
            & (pt > 0.0)
            & (pt < 1.0)
            & np.isfinite(pe)
            & (pe >= 0.0)
            & (pe <= pt + 1e-6)
            & np.isfinite(h_raw)
        )
        safe_pt = np.where(valid, pt, 0.5)
        safe_pe = np.where(valid, np.minimum(pe, pt), 0.25)
        swb = np.clip(1.0 - safe_pe / safe_pt, CHOO_SWB_MIN, 1.0)
        log_inv = np.log10(1.0 + 1.0 / swb)
        je = 10.0 ** ((2.0 * b0 - 1.0) * log_inv + np.log10(1.0 + swb))
        b = b0 * log_inv / 3.0
        j = (
            Config.LEVERETT_J_CONST
            * pc
            / (ift_arr * np.cos(np.radians(float(theta))))
            * np.sqrt(np.where(valid, k, 1.0) / safe_pt)
        )
        sw = np.where(j > 0.0, np.minimum(je / j**b, 1.0), 1.0)

    sw = np.where(valid, np.where(h_raw <= 0.0, 1.0, sw), np.nan)
    return float(sw) if is_scalar else sw


def choo_iso_swb_curves(
    b0: float = 0.4,
    swb_values: tuple[float, ...] = (0.05, 0.15, 0.30, 0.50),
    n_points: int = 60,
) -> list[dict]:
    """Generate theoretical iso-$S_{wb}$ Leverett-$J$ vs. $S_w$ curves from Choo (2010) eqs. 18–20.

    Inverts $S_w = J_e / J^b$ to $J(S_w) = (J_e / S_w)^{1/b}$ over
    $S_w \\in [\\max(S_{wb}, 0.02), 1.0]$ for each clay-bound-water saturation level $S_{wb}$.

    Args:
        b0 (float, optional): Clean-rock desaturation exponent $b_0 > 0$. Defaults to 0.4.
        swb_values (tuple[float, ...], optional): Clay-bound-water saturation contours
            [v/v of total pore volume]. Defaults to ``(0.05, 0.15, 0.30, 0.50)``.
        n_points (int, optional): Number of log-spaced $S_w$ points per contour. Defaults to 60.

    Returns:
        list[dict]: One dict per $S_{wb}$ contour with keys ``swb``, ``je``, ``b``,
        ``j_entry``, ``sw`` (list of float), and ``j`` (list of float).

    Raises:
        PhysicalBoundsError: If ``b0 <= 0`` or not finite.

    Assumptions:
        - Water-wet clastic primary drainage equilibrium (Choo 2010 eqs. 18–20).
        - Clay-bound water $S_{wb}$ does not desaturate with buoyancy, so each curve
          terminates at $S_w = \\max(S_{wb}, 0.02)$.

    References:
        Choo, C.F. (2010). State-of-the-Art Permeability Determination from Well Logs
        to Predict Drainage Capillary Water Saturation in Clastic Rocks. SPWLA 51st
        Annual Logging Symposium, Perth, Australia, paper SPWLA-2010-68417, eqs. 18-20.
    """
    b0_f = float(b0)
    if not np.isfinite(b0_f) or b0_f <= 0.0:
        raise PhysicalBoundsError(
            "Desaturation exponent b0 must be > 0.", context={"b0": b0}
        )
    n_pts = max(int(n_points), 10)
    curves: list[dict] = []
    for raw_swb in swb_values:
        swb = float(np.clip(float(raw_swb), CHOO_SWB_MIN, 0.95))
        log_inv = float(np.log10(1.0 + 1.0 / swb))
        je = float(10.0 ** ((2.0 * b0_f - 1.0) * log_inv + np.log10(1.0 + swb)))
        b = float(b0_f * log_inv / 3.0)
        if b <= 1e-9:
            continue
        sw_min = max(swb, 0.02)
        sw_grid = np.geomspace(sw_min, 1.0, n_pts)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            j_grid = (je / sw_grid) ** (1.0 / b)
        valid = np.isfinite(j_grid) & (j_grid > 0.0) & (j_grid <= 1e5)
        curves.append(
            {
                "swb": round(swb, 4),
                "je": round(je, 5),
                "b": round(b, 5),
                "j_entry": round(float(je ** (1.0 / b)), 5),
                "sw": [round(float(x), 5) for x in sw_grid[valid]],
                "j": [round(float(x), 5) for x in j_grid[valid]],
            }
        )
    return curves


def estimate_choo_fwl_from_swt(
    perm,
    phit,
    phie,
    tvdss,
    swt,
    ift: float,
    theta: float,
    gw: float,
    ghc: float,
    *,
    b0: float = 0.4,
    unit: str = "metric",
    mask=None,
    phit_min: float = 0.05,
    max_below_deepest_hc: float | None = None,
) -> dict:
    """Estimate apparent Free Water Level (FWL) by fitting Choo (2010) SHF to total water saturation.

    Holds the clean-rock desaturation exponent ``b0`` fixed (avoiding degenerate
    ``FWL``–``b0`` trade-offs) and performs a bounded 1D search over positive-down
    ``TVDSS`` minimizing RMSE between :func:`sw_shf_choo` and resistivity-derived
    ``SWT`` across valid reservoir samples.

    Args:
        perm (np.ndarray): Absolute permeability $k$ [mD].
        phit (np.ndarray): Total porosity $\\phi_t$ incl. CBW [v/v].
        phie (np.ndarray): Effective porosity $\\phi_e$ excl. CBW [v/v].
        tvdss (np.ndarray): True vertical depth subsea, positive downward [m or ft per ``unit``].
        swt (np.ndarray): Log-derived total water saturation (CBW included) [v/v].
        ift (float): Reservoir interfacial tension $\\sigma$ [dyne/cm].
        theta (float): Reservoir contact angle $\\theta$ [degrees], 0 <= theta < 90.
        gw (float): Formation water density [g/cm3].
        ghc (float): Hydrocarbon density [g/cm3]; must be < ``gw``.
        b0 (float, optional): Fixed clean-rock desaturation exponent $b_0$. Defaults to 0.4.
        unit (str, optional): Depth unit, ``'metric'``/``'m'`` or ``'imperial'``/``'ft'``.
            Defaults to ``'metric'``.
        mask (np.ndarray, optional): Additional boolean inclusion mask (e.g. excluding
            badhole, coal, or inactive zones).
        phit_min (float, optional): Minimum total porosity cutoff [v/v] for fit samples.
            Defaults to 0.05.
        max_below_deepest_hc (float, optional): Maximum search extension below the deepest
            hydrocarbon sample [same unit as ``tvdss``]. Defaults to 600 m (metric) or 2000 ft.

    Returns:
        dict: Keys ``fwl``, ``rmse``, ``mae``, ``bias``, ``n_fit``, ``n_transition``,
        ``hit_bound``, ``poorly_constrained``, ``warnings``.

    Raises:
        PhysicalBoundsError: If fluid/exponent inputs violate Choo (2010) bounds.
        InsufficientDataError: If fewer than 3 valid reservoir samples or no hydrocarbon
            samples (``SWT < 0.95``) exist in the fit interval.

    Assumptions:
        - Single hydrodynamic compartment under primary drainage capillary equilibrium in
          water-wet clastic rock (same assumptions as :func:`sw_shf_choo`).
        - ``tvdss`` must be true vertical depth subsea (never measured depth).
        - Because Leverett $J \\propto h\\sqrt{k/\\phi_t}$, a poorly constrained column
          with no transition zone ($0.20 \\le S_{wt} \\le 0.80$) can trade off ``FWL``
          against systematic ``PERM`` bias; such fits are explicitly flagged via
          ``poorly_constrained``.

    References:
        Choo, C.F. (2010). State-of-the-Art Permeability Determination from Well Logs
        to Predict Drainage Capillary Water Saturation in Clastic Rocks. SPWLA 51st
        Annual Logging Symposium, Perth, Australia, paper SPWLA-2010-68417, eqs. 16-23.
        Leverett, M.C. (1941). Capillary Behavior in Porous Solids. Trans. AIME, 142, 152-169.
    """
    ctx = {"ift": ift, "theta": theta, "gw": gw, "ghc": ghc, "b0": b0}
    if not np.isfinite(float(ift)) or float(ift) <= 0.0:
        raise PhysicalBoundsError(
            "Interfacial tension must be > 0 dyne/cm.", context=ctx
        )
    if not (0.0 <= float(theta) < 90.0):
        raise PhysicalBoundsError(
            "Choo SHF assumes water-wet rock: contact angle must be in [0, 90) degrees.",
            context=ctx,
        )
    if not (
        np.isfinite(float(gw)) and np.isfinite(float(ghc)) and float(gw) > float(ghc)
    ):
        raise PhysicalBoundsError(
            "Water density must be finite and exceed hydrocarbon density for buoyancy.",
            context=ctx,
        )
    if not np.isfinite(float(b0)) or float(b0) <= 0.0:
        raise PhysicalBoundsError("Desaturation exponent b0 must be > 0.", context=ctx)

    k = np.asarray(perm, dtype=float).ravel()
    pt = np.asarray(phit, dtype=float).ravel()
    pe = np.asarray(phie, dtype=float).ravel()
    z = np.asarray(tvdss, dtype=float).ravel()
    sw = np.asarray(swt, dtype=float).ravel()

    valid = (
        np.isfinite(k)
        & (k > 0.0)
        & np.isfinite(pt)
        & (pt >= float(phit_min))
        & (pt < 1.0)
        & np.isfinite(pe)
        & (pe >= 0.0)
        & (pe <= pt + 1e-6)
        & np.isfinite(z)
        & np.isfinite(sw)
        & (sw > 0.0)
        & (sw <= 1.0)
    )
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool).ravel()

    n_fit = int(np.sum(valid))
    if n_fit < 3:
        raise InsufficientDataError(
            f"Need at least 3 valid reservoir samples (PHIT >= {phit_min:.2f}, valid PERM/PHIE/TVDSS/SWT) to estimate FWL (found {n_fit}).",
            context={"n_fit": n_fit, "phit_min": phit_min},
        )

    k_v = k[valid]
    pt_v = pt[valid]
    pe_v = pe[valid]
    z_v = z[valid]
    sw_v = sw[valid]

    hc_mask = sw_v < 0.95
    if not np.any(hc_mask):
        raise InsufficientDataError(
            "Interval appears fully water-bearing (all valid reservoir samples have SWT >= 0.95); cannot estimate an FWL from SWT.",
            context={"n_fit": n_fit},
        )

    is_metric = str(unit).strip().lower() in ("metric", "m")
    max_ext = (
        float(max_below_deepest_hc)
        if max_below_deepest_hc is not None
        else (600.0 if is_metric else 2000.0)
    )
    z_min = float(np.min(z_v))
    z_max = float(np.max(z_v))
    z_deepest_hc = float(np.max(z_v[hc_mask]))
    span_pad = 0.5 if is_metric else 1.5
    near_pad = 30.0 if is_metric else 100.0
    fwl_lo = z_min + span_pad
    fwl_hi = max(z_max, z_deepest_hc) + max(max_ext, near_pad)

    def _rmse(fwl_cand: float) -> float:
        pred = np.asarray(
            sw_shf_choo(
                k_v,
                pt_v,
                pe_v,
                z_v,
                float(fwl_cand),
                ift=ift,
                theta=theta,
                gw=gw,
                ghc=ghc,
                b0=b0,
                unit=unit,
            ),
            dtype=float,
        )
        diff = pred - sw_v
        ok = np.isfinite(diff)
        if not np.any(ok):
            return 1.0
        return float(np.sqrt(np.mean(diff[ok] ** 2)))

    mid_top = min(fwl_hi, max(z_max, z_deepest_hc) + near_pad)
    grid_near = np.linspace(fwl_lo, mid_top, 45)
    grid_far = (
        mid_top + np.geomspace(1.0, max(fwl_hi - mid_top, 2.0), 35)
        if fwl_hi > mid_top + 1.0
        else np.array([], dtype=float)
    )
    grid = np.unique(np.clip(np.concatenate([grid_near, grid_far]), fwl_lo, fwl_hi))
    losses = np.array([_rmse(float(g)) for g in grid], dtype=float)
    best_i = int(np.argmin(losses))
    br_lo = float(grid[max(0, best_i - 1)])
    br_hi = float(grid[min(len(grid) - 1, best_i + 1)])
    if br_hi > br_lo + 1e-6:
        res = minimize_scalar(_rmse, bounds=(br_lo, br_hi), method="bounded")
        fwl_opt = float(res.x)
    else:
        fwl_opt = float(grid[best_i])

    pred_opt = np.asarray(
        sw_shf_choo(
            k_v,
            pt_v,
            pe_v,
            z_v,
            fwl_opt,
            ift=ift,
            theta=theta,
            gw=gw,
            ghc=ghc,
            b0=b0,
            unit=unit,
        ),
        dtype=float,
    )
    diff_opt = pred_opt - sw_v
    rmse = float(np.sqrt(np.mean(diff_opt**2)))
    mae = float(np.mean(np.abs(diff_opt)))
    bias = float(np.mean(diff_opt))
    n_transition = int(np.sum((sw_v >= 0.20) & (sw_v <= 0.80)))
    tol_bound = max(0.01 * (fwl_hi - fwl_lo), 0.5)
    hit_bound = bool((fwl_opt <= fwl_lo + tol_bound) or (fwl_opt >= fwl_hi - tol_bound))
    poorly_constrained = bool(n_transition < 3 or hit_bound)

    warnings: list[str] = []
    if n_transition < 3:
        warnings.append(
            f"Only {n_transition} transition-zone sample(s) (0.20 <= SWT <= 0.80): FWL is weakly constrained and can trade off with PERM bias."
        )
    if hit_bound:
        warnings.append(
            "Estimated FWL reached the search boundary — verify PERM calibration, fluid densities, or known contacts."
        )

    return {
        "fwl": round(fwl_opt, 2),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "bias": round(bias, 4),
        "n_fit": n_fit,
        "n_transition": n_transition,
        "hit_bound": hit_bound,
        "poorly_constrained": poorly_constrained,
        "warnings": warnings,
    }


def autocorrelate_core_depth(
    df,
    replace_ori=False,
    net_confining_stress=None,
    mean_pore_pressure=None,
    cbw=None,
    compaction_coeff=4e-6,
    oven_dried=False,
):
    """
    Automatically shift core depths to match log depths.

    This function aligns core porosity (CPORE) with log porosity (PHIT) for each
    well in the DataFrame. It uses a hybrid approach combining Dynamic Time Warping
    (DTW) for alignment and machine learning models for correction.

    The process is as follows:
    1.  **Segmentation**: Core data is clustered by depth proximity using DBSCAN to
        identify continuous segments.
    2.  **Interpolation & Smoothing**: Within each segment, sparse core porosity is
        interpolated to match log data resolution. Both core and log porosity
        signals are then smoothed to focus on trends.
    3.  **Weighted DTW Alignment**: A weighted Dynamic Time Warping (DTW) is used
        to find the optimal alignment path between the two porosity signals. The
        weighting is achieved by adding a second feature channel that identifies
        peaks and troughs, guiding the alignment.
    4.  **Filtered Model Training**: A RandomForestRegressor model is trained on the
        DTW alignment path. The training data is filtered to include only points
        where the proposed shift is within a plausible window, preventing the
        model from learning from extreme outliers.
    5.  **Correction & Post-processing**: The model predicts the corrected depths.
        This shift is clipped to the window size. A spacing correction ensures
        that core samples are not artificially compressed.
    6.  **Finalization**: Isotonic regression is applied across all corrected depths
        for the well to enforce strict monotonicity.

    Args:
        df (pd.DataFrame): DataFrame containing well log and core data. Must include
                           'WELL_NAME', 'DEPTH', 'PHIT', 'CPORE', 'CPERM', and 'CORE_ID'.
        replace_ori (bool, optional): If True, the original core data columns
                                      (CPORE, CPERM) will be overwritten with
                                      the corrected ones. If False, the original
                                      columns will be preserved with an '_ORI' suffix.
                                      Defaults to False.
        net_confining_stress (float, str, or np.ndarray, optional): Net confining stress (psi)
                                      or column name in `df` for overburden porosity correction
                                      prior to depth alignment. Defaults to None.
        mean_pore_pressure (float, str, or np.ndarray, optional): Mean flowing pore pressure (psi)
                                      or column name in `df` for Klinkenberg permeability correction.
                                      Defaults to None.
        cbw (bool, float, str, or np.ndarray, optional): Clay-bound water volume (frac), column
                                      name, or True to infer `PHIT - PHIE` to reconcile humidity-dried
                                      core porosity before aligning with `PHIT`. Defaults to None.
        compaction_coeff (float, optional): Pore compaction coefficient (1/psi). Defaults to 4e-6.
        oven_dried (bool, optional): Whether core plugs are oven-dried. Defaults to False.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            - A DataFrame with the original data merged with the depth-corrected core data.
            - A summary DataFrame detailing the depth shifts for each core sample.
    """
    from dtw import dtw
    from scipy.interpolate import interp1d
    from scipy.signal import find_peaks
    from sklearn.cluster import DBSCAN
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.isotonic import IsotonicRegression
    from sklearn.preprocessing import minmax_scale

    required_cols = ["WELL_NAME", "DEPTH", "PHIT", "CPORE", "CPERM", "CORE_ID"]
    for col in required_cols:
        if col not in df.columns:
            raise AssertionError(f"Missing required column: {col}")

    df = df.copy()
    if any(x is not None for x in (net_confining_stress, mean_pore_pressure, cbw)):
        df = correct_core_data(
            df,
            net_confining_stress=net_confining_stress,
            mean_pore_pressure=mean_pore_pressure,
            cbw=cbw,
            compaction_coeff=compaction_coeff,
            oven_dried=oven_dried,
            replace_ori=replace_ori,
        )
    # Ensure porosity and permeability columns are numeric, coercing errors.
    df["CPERM"] = pd.to_numeric(df["CPERM"], errors="coerce")
    df["PHIT"] = pd.to_numeric(df["PHIT"], errors="coerce")
    all_wells_data = []
    shift_summaries = []

    for well, data in tqdm(df.groupby("WELL_NAME"), desc="Correlating core depths"):
        core_data = (
            data[["DEPTH", "CORE_ID", "CPORE", "CPERM"]]
            .dropna()
            .sort_values("DEPTH")
            .reset_index(drop=True)
        )

        if core_data.empty:
            all_wells_data.append(data)
            continue

        log_data = (
            data[["DEPTH", "PHIT"]].dropna().sort_values("DEPTH").reset_index(drop=True)
        )
        tqdm.write(
            f"Processing {well}: {len(core_data)} core data and {len(log_data)} log data"
        )

        # Cluster core data into segments based on depth proximity.
        depth_clusters = DBSCAN(eps=0.01, min_samples=3).fit(
            minmax_scale(core_data["DEPTH"].values.reshape(-1, 1))
        )
        core_data = core_data.assign(cluster=depth_clusters.labels_)

        all_alignments = []
        final_corrected_depths = np.zeros(len(core_data))

        # Process each core data segment (cluster) independently.
        for cluster_id in np.unique(core_data["cluster"]):
            cluster_core_data = core_data[core_data["cluster"] == cluster_id]
            core_indices_in_cluster = cluster_core_data.index

            # Create a window of log data around the current core segment
            min_depth, max_depth = (
                cluster_core_data["DEPTH"].min(),
                cluster_core_data["DEPTH"].max(),
            )
            window = 5  # Window size in depth units for log data subset.
            log_subset = log_data[
                (log_data["DEPTH"] >= min_depth - window)
                & (log_data["DEPTH"] <= max_depth + window)
            ].reset_index(drop=True)

            if log_subset.empty:
                # If no log data is found in the window, keep original depths.
                final_corrected_depths[core_indices_in_cluster] = cluster_core_data[
                    "DEPTH"
                ].values
                continue

            # Smooth the log data to focus on trends rather than high-frequency noise.
            log_phit_smooth = (
                log_subset["PHIT"]
                .rolling(window=window, center=True, min_periods=1)
                .mean()
            )

            # Interpolate sparse core data to create a dense signal for DTW.
            core_depths = cluster_core_data["DEPTH"].values
            core_poro = cluster_core_data["CPORE"].values

            # Use cubic interpolation if possible for a smoother curve.
            interp_kind = "cubic" if len(core_depths) >= 4 else "linear"
            interp_func = interp1d(
                core_depths,
                core_poro,
                kind=interp_kind,
                bounds_error=False,
                fill_value="extrapolate",
            )

            dense_core_depths = np.linspace(
                core_depths.min(), core_depths.max(), num=len(log_subset)
            )
            dense_core_poro = interp_func(dense_core_depths)

            # Smooth the interpolated core data to match the smoothing of log data.
            dense_core_poro_smooth = (
                pd.Series(dense_core_poro)
                .rolling(window=window, center=True, min_periods=1)
                .mean()
            )

            # Scale both signals to a [0, 1] range for DTW.
            cpore_vals = minmax_scale(dense_core_poro_smooth)
            phit_vals = minmax_scale(log_phit_smooth.values)

            # Identify peaks and troughs in both signals to act as anchor points.
            # This creates a second feature channel to guide the DTW alignment.
            peaks, _ = find_peaks(phit_vals, prominence=0.1, distance=2)
            troughs, _ = find_peaks(-phit_vals, prominence=0.1, distance=2)
            anchor_indices = np.concatenate([peaks, troughs])

            phit_anchor_channel = np.zeros_like(phit_vals)
            if len(anchor_indices) > 0:
                phit_anchor_channel[anchor_indices] = 1.0

            # Repeat for the core porosity signal.
            peaks, _ = find_peaks(cpore_vals, prominence=0.1, distance=2)
            troughs, _ = find_peaks(-cpore_vals, prominence=0.1, distance=2)
            anchor_indices = np.concatenate([peaks, troughs])
            cpore_anchor_channel = np.zeros_like(cpore_vals)
            if len(anchor_indices) > 0:
                cpore_anchor_channel[anchor_indices] = 1.0

            # Stack signals and anchor channels for 2D DTW.
            weight_factor = 5.0
            cpore_2d = np.vstack([cpore_vals, cpore_anchor_channel * weight_factor]).T
            phit_2d = np.vstack([phit_vals, phit_anchor_channel * weight_factor]).T

            # 5. Run DTW on the augmented 2D data with a bounded Sakoe-Chiba band
            # matching the maximum admissible depth shift so runtime/memory stay O(N*W)
            # instead of O(N^2) while preserving all valid |shift| <= window paths.
            dtw_kwargs = {
                "keep_internals": False,
                "step_pattern": "symmetric2",
            }
            if len(log_subset) > 64:
                log_diffs = np.diff(log_subset["DEPTH"].to_numpy(dtype=float))
                pos_diffs = log_diffs[np.isfinite(log_diffs) & (log_diffs > 0)]
                if pos_diffs.size > 0:
                    dz_log = float(np.median(pos_diffs))
                    # log_subset spans [min_depth - window, max_depth + window] while
                    # dense_core_depths spans [min_depth, max_depth]; allow up to 2*window
                    # index lag so every |aligned_depth - original_depth| <= window remains reachable.
                    win_pts = max(16, int(np.ceil((2.0 * window) / dz_log)) + 4)
                    if win_pts < len(log_subset):
                        dtw_kwargs["window_type"] = "sakoechiba"
                        dtw_kwargs["window_args"] = {"window_size": win_pts}
            alignment = dtw(cpore_2d, phit_2d, **dtw_kwargs)

            cluster_alignment = pd.DataFrame(
                {
                    "original_depth": dense_core_depths[
                        alignment.index1
                    ],  # Interpolated depths
                    "log_idx": log_subset.index[alignment.index2],
                }
            )
            cluster_alignment["aligned_depth"] = log_subset.loc[
                cluster_alignment["log_idx"], "DEPTH"
            ].values
            cluster_alignment["cluster"] = cluster_id
            all_alignments.append(cluster_alignment)

            # Filter the DTW path to create a reliable training set for the model,
            # excluding alignments that suggest an impossibly large shift.
            cluster_alignment["shift"] = (
                cluster_alignment["aligned_depth"] - cluster_alignment["original_depth"]
            )
            training_alignment = cluster_alignment[
                cluster_alignment["shift"].abs() <= window
            ]

            # If filtering removes all points, the alignment is unreliable; skip this cluster.
            if training_alignment.empty:
                tqdm.write(
                    f"Well {well}, Cluster {cluster_id}: No reliable alignment found within window. "
                    f"Skipping shift for this segment."
                )
                final_corrected_depths[core_indices_in_cluster] = cluster_core_data[
                    "DEPTH"
                ].values
                continue

            # Train a model on the filtered, reliable alignment points.
            X_fit = training_alignment["original_depth"].values.reshape(-1, 1)
            y_fit = training_alignment["aligned_depth"].values

            rf = RandomForestRegressor(random_state=42)
            rf.fit(X_fit, y_fit)

            # Predict the corrected depths for the original core points.
            original_depths = cluster_core_data["DEPTH"].values
            corrected_depths_for_cluster = rf.predict(original_depths.reshape(-1, 1))

            # Post-process the predicted depths for this cluster.
            # 1. Clip the shift to the maximum allowed window size.
            shift = corrected_depths_for_cluster - original_depths
            clipped_shift = np.clip(shift, -window, window)
            corrected_depths_for_cluster = original_depths + clipped_shift

            # 2. Ensure the spacing between points is not less than original spacing.
            if len(corrected_depths_for_cluster) > 1:
                original_diffs = cluster_core_data["DEPTH"].diff().to_numpy()
                for i in range(1, len(corrected_depths_for_cluster)):
                    current_position = (
                        corrected_depths_for_cluster[i] - original_depths[i]
                    )
                    min_spacing = (
                        original_diffs[i]
                        if current_position < 0
                        else -original_diffs[i]
                    )
                    current_spacing = (
                        corrected_depths_for_cluster[i]
                        - corrected_depths_for_cluster[i - 1]
                    )
                    if current_spacing < min_spacing:
                        corrected_depths_for_cluster[i] = (
                            corrected_depths_for_cluster[i - 1] + min_spacing
                        )  # Enforce minimum spacing

            final_corrected_depths[core_indices_in_cluster] = (
                corrected_depths_for_cluster
            )

        # Combine alignment results from all clusters for this well.
        alignment_df = (
            pd.concat(all_alignments, ignore_index=True)
            if all_alignments
            else pd.DataFrame()
        )

        # Enforce strict monotonicity across all corrected depths for the well.
        # This ensures no depth inversions occur between different clusters.
        ir = IsotonicRegression(out_of_bounds="clip")
        final_corrected_depths = ir.fit_transform(
            core_data["DEPTH"], final_corrected_depths
        )

        # Create shifted core data and summary
        shifted_core_data = core_data.copy()
        shifted_core_data["DEPTH_CORRECTED"] = final_corrected_depths
        shifted_core_data["DEPTH_SHIFT"] = (
            final_corrected_depths - shifted_core_data["DEPTH"]
        )

        summary = shifted_core_data[
            ["CORE_ID", "DEPTH", "DEPTH_CORRECTED", "DEPTH_SHIFT"]
        ].copy()
        summary.rename(columns={"DEPTH": "ORIGINAL_DEPTH"}, inplace=True)
        summary["WELL_NAME"] = well
        summary = summary[
            ["WELL_NAME", "CORE_ID", "ORIGINAL_DEPTH", "DEPTH_CORRECTED", "DEPTH_SHIFT"]
        ]
        shift_summaries.append(summary)
        tqdm.write(
            f"Well {well}: Applied segmented correction. Mean shift: {summary['DEPTH_SHIFT'].mean():.2f}m"
        )

        # Reconstruct the well's DataFrame with the newly corrected core depths.
        well_corrected_df = apply_autocorrelation_correction(
            data, shifted_core_data, replace_core_data=replace_ori
        )

        well_corrected_df.sort_values("DEPTH", inplace=True)

        all_wells_data.append(well_corrected_df.reset_index(drop=True))

        _plot_autocorrelation_results(
            well, log_data, core_data, shifted_core_data, alignment_df
        )

    # Combine data from all processed wells into the final return DataFrames.
    return_df = pd.concat(all_wells_data, ignore_index=True)

    # Plot xplot comparing the original and shifted data points together with R2 score and RMSE
    _plot_correction_xplot(return_df)

    final_summary_df = (
        pd.concat(shift_summaries, ignore_index=True)
        if shift_summaries
        else pd.DataFrame()
    )

    return return_df, final_summary_df


def apply_autocorrelation_correction(data, shifted_core_data, replace_core_data=False):
    """
    Applies the depth correction to the core data and merges it back into the main DataFrame.

    This function takes the original well data and the core data with corrected depths,
    then merges them. It can either replace the original core data columns or preserve
    them with an '_ORI' suffix.

    Args:
        data (pd.DataFrame): The original DataFrame for a single well.
        shifted_core_data (pd.DataFrame): A DataFrame containing the core data with
            'DEPTH_CORRECTED' and 'DEPTH_SHIFT' columns from the autocorrelation process.
        replace_core_data (bool, optional): If True, the original core data columns
            (CPORE, CPERM) will be overwritten. If False, they will be preserved with an
            '_ORI' suffix. Defaults to False.

    Returns:
        pd.DataFrame: The merged DataFrame with depth-corrected core data.
    """
    corrected_core_df = shifted_core_data.copy()
    corrected_core_df.rename(columns={"DEPTH": "ORIGINAL_DEPTH"}, inplace=True)
    corrected_core_df.rename(columns={"DEPTH_CORRECTED": "DEPTH"}, inplace=True)

    corrected_core_df["REMARKS"] = corrected_core_df.apply(
        lambda row: (
            f"Corrected from {row['ORIGINAL_DEPTH']:.2f} (Shift: {row['DEPTH_SHIFT']:.2f})"
        ),
        axis=1,
    )

    corrected_core_df.drop(columns=["ORIGINAL_DEPTH"], inplace=True, errors="ignore")

    # Prepare for merge
    data_to_merge = data.copy()
    if replace_core_data:
        # Drop original core columns to be replaced by the corrected ones
        cols_to_drop = ["CPORE", "CPERM", "CORE_ID", "REMARKS"]
        data_to_merge.drop(columns=cols_to_drop, inplace=True, errors="ignore")
        suffixes = ("", "")  # No suffix needed as columns are dropped
    else:
        # Clean up any pre-existing _ORI columns before creating new ones
        data_to_merge = data_to_merge.drop(
            columns=[c for c in data_to_merge.columns if "_ORI" in c]
        )
        suffixes = ("_ORI", "")

    data_to_merge.sort_values("DEPTH", inplace=True)
    corrected_core_df.sort_values("DEPTH", inplace=True)

    core_cols_to_merge = ["DEPTH", "CPORE", "CPERM", "CORE_ID", "REMARKS"]
    # Use only columns that exist in corrected_core_df
    core_cols_to_merge = [
        col for col in core_cols_to_merge if col in corrected_core_df.columns
    ]

    well_corrected_df = pd.merge_asof(
        data_to_merge,
        corrected_core_df[core_cols_to_merge],
        on="DEPTH",
        direction="nearest",
        tolerance=1e-2,
        suffixes=suffixes,
    )

    # After merge, drop the temporary shift column
    well_corrected_df.drop(columns=["DEPTH_SHIFT"], inplace=True, errors="ignore")

    return well_corrected_df


def revert_autocorrelation_core_depth(df):
    """
    Reverts the core depth autocorrelation by restoring original depths and data.

    This function undoes the changes made by `autocorrelate_core_depth`. It
    looks for columns with the '_ORI' suffix, which are created during the
    correction process to store the original data. It restores the original
    depth, porosity, and permeability values and removes the columns added
    during correction.

    Args:
        df (pd.DataFrame): A DataFrame that has been processed by
                           `autocorrelate_core_depth`. It is expected to
                           contain columns like 'DEPTH_CORRECTED', 'CPORE_ORI', etc.

    Returns:
        pd.DataFrame: A DataFrame with the core data reverted to its original
                      state before depth correction.
    """
    df_reverted = df.copy()

    # Identify columns that were created during the original merge
    ori_cols = [col for col in df_reverted.columns if col.endswith("_ORI")]

    # Restore original values from the '_ORI' columns
    for col in ori_cols:
        original_col_name = col.replace("_ORI", "")
        # Use np.where to only fill in values where the original existed
        df_reverted[original_col_name] = np.where(
            df_reverted[col].notna(), df_reverted[col], df_reverted[original_col_name]
        )

    # Columns to drop: the backup '_ORI' columns and any correction artifacts
    cols_to_drop = ori_cols + ["REMARKS", "DEPTH_SHIFT", "cluster"]
    df_reverted.drop(columns=cols_to_drop, inplace=True, errors="ignore")

    return df_reverted


def _plot_correction_xplot(df):
    """
    Plots a crossplot comparing log porosity (PHIT) with original and corrected
    core porosity (CPORE), showing R-squared and RMSE for both.

    Args:
        df (pd.DataFrame): DataFrame containing 'PHIT', 'CPORE', 'CPORE_ORI', and 'CORE_ID'.
    """
    # Prepare data by dropping NaNs
    plot_df = df[["PHIT", "CPORE_ORI", "CPORE", "CORE_ID"]].dropna().copy()

    # Calculate metrics for original data
    r2_original = r2_score(plot_df["PHIT"], plot_df["CPORE_ORI"])
    rmse_original = root_mean_squared_error(plot_df["PHIT"], plot_df["CPORE_ORI"])

    # Calculate metrics for corrected data
    r2_corrected = r2_score(plot_df["PHIT"], plot_df["CPORE"])
    rmse_corrected = root_mean_squared_error(plot_df["PHIT"], plot_df["CPORE"])

    # Create the plot
    fig, ax = plt.subplots(figsize=(8, 8))

    # Scatter plot for original and corrected data
    ax.scatter(
        plot_df["PHIT"],
        plot_df["CPORE_ORI"],
        alpha=0.5,
        label=f"Original (R2={r2_original:.2f}, RMSE={rmse_original:.3f})",
        marker="x",
    )
    ax.scatter(
        plot_df["PHIT"],
        plot_df["CPORE"],
        alpha=0.5,
        label=f"Corrected (R2={r2_corrected:.2f}, RMSE={rmse_corrected:.3f})",
        marker="o",
    )

    # Add lines and annotations connecting original to corrected points
    for _, row in plot_df.iterrows():
        # Add a line from the original point to the corrected point
        ax.plot(
            [row["PHIT"], row["PHIT"]],
            [row["CPORE_ORI"], row["CPORE"]],
            color="gray",
            linestyle="--",
            linewidth=0.8,
            alpha=0.7,
        )
        # Annotate the CORE_ID near the corrected point
        ax.text(
            row["PHIT"] * 1.01, row["CPORE"], str(row["CORE_ID"]), fontsize=7, alpha=0.8
        )

    # Add 1:1 line for reference
    lims = [
        min(ax.get_xlim()[0], ax.get_ylim()[0]),
        max(ax.get_xlim()[1], ax.get_ylim()[1]),
    ]
    ax.plot(lims, lims, "k--", alpha=0.75, zorder=0, label="1:1 Line")

    # Formatting
    ax.set_xlabel("Log Porosity (PHIT)")
    ax.set_ylabel("Core Porosity (CPORE)")
    ax.set_title("Core vs. Log Porosity Before and After Depth Correction")
    ax.legend()
    ax.grid(True)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    plt.tight_layout()
    plt.show()


def _plot_autocorrelation_results(
    well_name, log_data, original_core, corrected_core, alignment_df
):
    """
    Visualize the results of the core depth correction using Plotly.

    This helper function generates a two-panel plot for quality control:
    1.  **Porosity Alignment**: Shows log porosity, original core porosity, and
        depth-corrected core porosity versus depth. Lines connect original to
        corrected points to visualize the shifts.
    2.  **DTW Alignment**: Plots the DTW path, showing how original core depths
        were mapped to log depths. A 1:1 line indicates no shift.

    Args:
        well_name (str): The name of the well being plotted.
        log_data (pd.DataFrame): DataFrame with log data ('DEPTH', 'PHIT').
        original_core (pd.DataFrame): DataFrame with original core data.
        corrected_core (pd.DataFrame): DataFrame with depth-corrected core data.
        alignment_df (pd.DataFrame): DataFrame containing the DTW alignment path.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Porosity Alignment", "DTW Alignment & Shift Clusters"),
        shared_yaxes=True,
    )

    # Panel 1: Porosity Alignment Plot
    fig.add_trace(
        go.Scatter(
            x=log_data["PHIT"],
            y=log_data["DEPTH"],
            name="Log PHIT",
            mode="lines",
            line={"color": "black", "width": 1},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=original_core["CPORE"],
            y=original_core["DEPTH"],
            name="Original CPORE",
            mode="lines+markers",
            line={"color": "red"},
            marker={"symbol": "circle-open"},
            text=[f"Core ID: {c}" for c in original_core["CORE_ID"]],
            hoverinfo="x+y+text",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=corrected_core["CPORE"],
            y=corrected_core["DEPTH_CORRECTED"],
            name="Corrected CPORE",
            mode="lines+markers",
            line={"color": "blue"},
            text=[f"Core ID: {c}" for c in corrected_core["CORE_ID"]],
            hoverinfo="x+y+text",
        ),
        row=1,
        col=1,
    )

    # Add lines connecting original to corrected points to show the shift.
    x_lines, y_lines = [], []
    for _, row in corrected_core.iterrows():
        x_lines.extend([row["CPORE"], row["CPORE"], None])
        y_lines.extend([row["DEPTH"], row["DEPTH_CORRECTED"], None])
    fig.add_trace(
        go.Scatter(
            x=x_lines,
            y=y_lines,
            name="Depth Shift",
            mode="lines",
            line={"color": "gray", "dash": "dot", "width": 1},
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # Panel 2: DTW Path and Cluster Visualization
    fig.add_trace(
        go.Scatter(
            x=alignment_df["original_depth"],
            y=alignment_df["aligned_depth"],
            name="DTW Path",
            mode="lines",
            line={"color": "lightgray"},
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=alignment_df["original_depth"],
            y=alignment_df["aligned_depth"],
            name="Clusters",
            mode="markers",
            marker={
                "color": alignment_df["cluster"],
                "colorscale": "Viridis",
                "showscale": False,
                "colorbar": {"title": "Cluster ID"},
                "cmin": 0,
                "cmid": alignment_df["cluster"].max() / 2
                if alignment_df["cluster"].max() > 0
                else 0.5,
            },
            text=[f"Cluster: {c}" for c in alignment_df["cluster"].values],
            hoverinfo="x+y+text",
        ),
        row=1,
        col=2,
    )

    # Add a 1:1 line to represent no depth shift.
    lim_min = min(
        alignment_df["original_depth"].min(), alignment_df["aligned_depth"].min()
    )
    lim_max = max(
        alignment_df["original_depth"].max(), alignment_df["aligned_depth"].max()
    )
    fig.add_shape(
        type="line",
        x0=lim_min,
        y0=lim_min,
        x1=lim_max,
        y1=lim_max,
        line={"color": "black", "width": 2, "dash": "dash"},
        row=1,
        col=2,
    )

    fig.update_layout(
        title_text=f"Core Depth Autocorrelation Results for Well: {well_name}",
        legend_title_text="Data",
        height=700,
        width=1200,
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Porosity (frac)", row=1, col=1)
    fig.update_yaxes(title_text="Depth", row=1, col=1)
    fig.update_xaxes(title_text="Original Core Depth", row=1, col=2)
    fig.update_yaxes(title_text="DTW Aligned Log Depth", row=1, col=2)

    fig.update_xaxes(fixedrange=True)

    fig.show()


def restructure_scal_data(df_wide):
    """
    Restructures a SCAL dataset from a wide format (multiple Pc/Sw columns per depth)
    to a long format (one Pc/Sw pair per row).

    Args:
        df_wide (pd.DataFrame): The input DataFrame in wide format.

    Returns:
        pd.DataFrame: The restructured DataFrame in long format.
    """
    # Identify columns to rename
    columns = df_wide.columns
    new_columns = {}
    for col in columns:
        if col.startswith("Pc") or col.startswith("Sw"):
            new_col = col.split("_")[0]
            new_col = f"{new_col[:2]}.{new_col[-1]}"
            new_columns[col] = new_col

    df_temp = df_wide.rename(columns=new_columns)

    # 2. Apply the wide_to_long function
    cols = [
        "Well",
        "Sample ID",
        "Depth_m",
        "K_mD",
        "PHI_frac",
        "Formation Tops",
        "Model",
    ]
    df_long = pd.wide_to_long(
        df_temp,
        # The 'stubnames' are the prefixes we want to turn into columns
        stubnames=["Pc", "Sw"],
        # 'i' is the column that identifies the groups/rows (Depth)
        i=cols,
        # 'j' is the new column that holds the suffix (the measurement index)
        j="Measurement_Index",
        # The separator used between the stubname and the suffix (e.g., Pc.1 uses '.')
        sep=".",
    ).reset_index()

    # Remove rows where all the newly created measurement columns are NaN (if any exist)
    df_long.dropna(subset=["Pc", "Sw"], how="all", inplace=True)

    # Sort by Depth and Measurement_Index for clean viewing (optional)
    df_long.sort_values(
        by=["Well", "Sample ID", "Depth_m", "Measurement_Index"], inplace=True
    )

    # Finalize columns for output
    df_final = df_long[cols + ["Pc", "Sw"]].copy()

    # Reset index and return
    df_final.reset_index(drop=True, inplace=True)

    return df_final


def string_to_int_hash(s):
    """Converts a string to a stable integer hash of at most 4 digits (0-9999).

    This function uses a SHA256 hash to ensure that the same string always
    produces the same integer, which is useful for creating reproducible
    color mappings or short identifiers.

    Args:
        s (str): The input string to hash.

    Returns:
        int or None: An integer between 0 and 9999, or None if the input is NaN.
    """
    if pd.isna(s):  # Handle NaN values
        return None
    # Use SHA256 for stability across runs
    hash_obj = hashlib.sha256(s.encode("utf-8"))
    # Convert first 4 bytes to a large integer
    large_int = int.from_bytes(hash_obj.digest()[:4], "big", signed=False)
    # Constrain the integer to a 4-digit number (0-9999)
    return large_int % 10000


def normalize_sw(sw):
    """Normalizes water saturation (Sw) values to a range between 0 and 1.

    This function scales the input water saturation values such that the minimum
    value becomes 0 and the maximum value becomes 1.

    Args:
    sw (np.ndarray or pd.Series): Array or Series of water saturation values.

    Returns:
    np.ndarray or pd.Series: Normalized water saturation values.
    """
    return (sw - sw.min()) / (1 - sw.min())


def auto_cluster_scal_data(core_data):
    """Automatically clusters core samples into rock types based on J-function parameters.

    This function first calculates the 'a' and 'b' parameters of the J-curve for
    each individual core sample. It then uses K-Means clustering on these parameters
    to group the samples into a specified number of clusters (rock types). If the
    number of clusters is not provided, it determines the optimal number using the
    Elbow method.

    Args:
        core_data (pd.DataFrame): DataFrame with SCAL data. Must include 'Well',
            'Sample', 'SWN', and 'J' columns.

    Returns:
        pd.DataFrame: The input DataFrame with an added 'ROCK_FLAG' column containing
                      the cluster label for each sample.
    """
    from sklearn.cluster import DBSCAN
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    core_data = core_data.copy()

    # Calculate 'a' and 'b' for each sample
    sample_params = []
    for sample_id, data in core_data.groupby(["ROCK_FLAG", "Well", "Sample"]):
        clean_data = data.dropna(subset=["SWN", "J"]).query("SWN > 0")

        # Ensure there's still data left to fit
        if len(clean_data) < 2:
            continue  # Skip groups with insufficient data after filtering

        a, b = fit_j_curve(clean_data["SWN"], clean_data["J"])
        # Exclude samples where fitting might have failed (returned default values)
        if not (a == 1 and b == 1):
            sample_params.append(
                {
                    "ROCK_FLAG": sample_id[0],
                    "Well": sample_id[1],
                    "Sample": sample_id[2],
                    "CPORE": clean_data["CPORE"].iloc[0],
                    "CPERM": np.log10(clean_data["CPERM"].iloc[0].clip(1e-6)),
                    "a": a,
                    "b": b,
                }
            )

    if not sample_params:
        return core_data.assign(ROCK_FLAG=0)

    params_df = pd.DataFrame(sample_params)
    # Initialize an offset to ensure cluster labels are unique across all ROCK_FLAGs
    cluster_offset = 0
    for _, data in params_df.groupby("ROCK_FLAG"):
        X = data[["CPORE", "CPERM", "a", "b"]].values

        # Scale features for better clustering performance
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 2. Automatically determine the optimal 'eps' for DBSCAN
        min_samples = 2
        if len(X_scaled) <= min_samples:
            # Not enough data to cluster, assign all to a single group
            params_df.loc[data.index, "CORE_CLUSTER"] = 1 + cluster_offset
            cluster_offset += 1
            continue

        neighbors = NearestNeighbors(n_neighbors=min_samples)
        neighbors_fit = neighbors.fit(X_scaled)
        distances, _ = neighbors_fit.kneighbors(X_scaled)
        sorted_distances = np.sort(distances[:, min_samples - 1])
        # The point of maximum curvature (the "knee") is a good estimate for eps
        optimal_eps = sorted_distances[np.argmax(np.diff(sorted_distances, 2))] + 1e-6

        dbscan = DBSCAN(eps=optimal_eps, min_samples=min_samples)
        clusters = dbscan.fit_predict(X_scaled)

        # Assign cluster labels, adding offset to ensure uniqueness across ROCK_FLAGs
        # Noise points (labeled -1 by DBSCAN) are assigned to cluster 0
        params_df.loc[data.index, "CORE_CLUSTER"] = np.where(
            clusters == -1, 0, clusters + 1 + cluster_offset
        )

        # Update the offset for the next ROCK_FLAG group
        if clusters.max() > -1:
            cluster_offset += clusters.max() + 1

    if "CORE_CLUSTER" in core_data.columns:
        core_data = core_data.drop(columns=["CORE_CLUSTER"])

    return pd.merge(
        core_data,
        params_df[["Well", "Sample", "CORE_CLUSTER"]],
        on=["Well", "Sample"],
        how="left",
    )


def _huber_line_fit(x, y, w0, scale, k=1.345, n_iter=25):
    """Weighted Huber M-estimate of $y=\\alpha+bx$ with a fixed residual scale.

    Using a fixed scale and fixed prior weights makes the loss comparable between calls, which is
    required when the loss is profiled over another parameter (here Swr).

    Returns:
        tuple: ``(alpha, b, loss)`` where
        $\\mathrm{loss}=\\sum_iw_{0,i}\\rho(r_i/\\mathrm{scale})$ and

        $$
        \\rho(u)=
        \\begin{cases}
        \\frac{1}{2}u^2,&|u|\\leq k,\\\\
        k|u|-\\frac{1}{2}k^2,&|u|>k
        \\end{cases}
        $$
    """
    w0 = np.asarray(w0, dtype=float)
    s = max(float(scale), 1e-6)

    def _wls(w):
        ws = float(np.sum(w))
        if ws <= 1e-12:
            return None
        xb = float(np.sum(w * x) / ws)
        yb = float(np.sum(w * y) / ws)
        den = float(np.sum(w * (x - xb) ** 2))
        b_ = float(np.sum(w * (x - xb) * (y - yb)) / den) if den > 1e-12 else 0.0
        return yb - b_ * xb, b_

    res = _wls(w0)
    if res is None:
        return float(np.mean(y)), 0.0, float("inf")
    alpha, b = res
    for _ in range(n_iter):
        u = np.abs(y - (alpha + b * x)) / s
        wh = np.where(u <= k, 1.0, k / np.maximum(u, 1e-12))
        res = _wls(w0 * wh)
        if res is None:
            break
        a_new, b_new = res
        if abs(a_new - alpha) < 1e-9 and abs(b_new - b) < 1e-9:
            alpha, b = a_new, b_new
            break
        alpha, b = a_new, b_new
    u = np.abs(y - (alpha + b * x)) / s
    rho = np.where(u <= k, 0.5 * u**2, k * u - 0.5 * k**2)
    return float(alpha), float(b), float(np.sum(w0 * rho))


def fit_j_sw_with_swr(
    sw,
    j,
    swn_ref=None,
    swr_prior=None,
    swr_prior_sd=0.10,
    plug_ids=None,
    step=0.0025,
    a_max=50.0,
    min_plugs=3,
    min_points=6,
):
    """Fit the normalized saturation power law on raw $S_w$, estimating $S_{wr}$.

    $$
    J=a\\left(\\frac{S_w-S_{wr}}{1-S_{wr}}\\right)^{-b},
    \\qquad
    S_{wn}=\\frac{S_w-S_{wr}}{1-S_{wr}}
    $$

    $a$ is $J$ at $S_w=1$ (entry $J$), and $S_{wr}$ is the water saturation
    at which $J$ becomes unbounded. With $S_{wr}=0$, this reduces to the plain
    $S_w$-domain power law.

    Method (profile likelihood):
      1. Candidate Swr values on a grid from 0 to just below the lowest measured Sw.
      2. For each candidate, saturation is normalised and
         $\\ln J=\\ln a+b(-\\ln S_{wn})$ is fitted by a
         weighted Huber M-estimator with a fixed residual scale and fixed point weights, so the
         losses are directly comparable across candidates.
      3. The minimum of
         $\\mathrm{loss}(S_{wr})+\\frac{1}{2}((S_{wr}-\\mathrm{prior})/
         \\mathrm{prior}_{sd})^2$ is selected. The prior
         carries the weight of roughly one observation, so it only decides when the data cannot.

    Point weights come from ``swn_ref`` (the lab-normalised Swn of each point): points at the Swirr
    pile-up (Swn <= 0.04) and below the entry pressure (Swn >= 0.93) are down-weighted. They are
    NOT recomputed per candidate, otherwise the optimiser could lower the loss simply by
    down-weighting the points nearest the trial Swr.

    Uncertainty: the approximate 95% profile interval is the set of $S_{wr}$
    whose loss is within $1.92\\,d_{eff}$ of the minimum, where
    $d_{eff}=n_{points}/n_{plugs}$ is a design effect for the
    correlation of points within one plug (conservative: treats each plug as ~one observation).
    The Swr is reported as unresolved when that interval is wider than 0.15 or spans the whole
    admissible range.

    With fewer than ``min_plugs`` plugs or ``min_points`` points, Swr is fixed at the prior (or 0
    when no prior is given) and only ``a`` and ``b`` are fitted.

    Args:
        sw, j (array-like): Measured water saturation (frac) and Leverett J.
        swn_ref (array-like, optional): Lab-normalised Swn per point used for edge weights.
        swr_prior (float, optional): Prior Swr (lab or poro-perm Swirr of the rock type).
        swr_prior_sd (float): Prior standard deviation in Swr units. Defaults to 0.10.
        plug_ids (array-like, optional): Plug identifier per point, for the design effect.
        step (float): Swr grid step. Defaults to 0.0025.
        a_max (float): Upper bound for ``a``.
        min_plugs, min_points (int): Minimum support to estimate Swr instead of fixing it.

    Returns:
        dict or None: ``a, b, swr, swr_lo, swr_hi, swr_resolved, swr_fixed, swn (array),
        weights (array), j (array)``; None when fewer than 3 valid points.
    """
    sw_a = np.asarray(sw, dtype=float)
    j_a = np.asarray(j, dtype=float)
    ref = None if swn_ref is None else np.asarray(swn_ref, dtype=float)
    pid = None if plug_ids is None else np.asarray(plug_ids).astype(str)
    m = np.isfinite(sw_a) & np.isfinite(j_a) & (sw_a > 0) & (sw_a <= 1.0) & (j_a > 0)
    if ref is not None and ref.shape == sw_a.shape:
        m &= np.isfinite(ref)
    else:
        ref = None
    if pid is not None and pid.shape != sw_a.shape:
        pid = None
    sw_a, j_a = sw_a[m], j_a[m]
    ref = ref[m] if ref is not None else None
    pid = pid[m] if pid is not None else None
    n = len(sw_a)
    if n < 3:
        return None

    y = np.log(np.clip(j_a, 1e-8, 1e12))
    sw_min = float(np.min(sw_a))
    swr_max = max(0.0, sw_min - 0.01)
    prior = None
    if swr_prior is not None and np.isfinite(float(swr_prior)):
        prior = float(np.clip(float(swr_prior), 0.0, swr_max))

    def _to_swn(swr_v):
        return np.clip((sw_a - swr_v) / max(1.0 - swr_v, 1e-6), 1e-6, 1.0)

    # Fixed edge weights (lab Swn when available, else Swn at the prior / zero Swr)
    ref_w = ref if ref is not None else _to_swn(prior if prior is not None else 0.0)
    w0 = np.where(
        (ref_w >= 0.06) & (ref_w <= 0.88),
        1.0,
        np.where((ref_w <= 0.04) | (ref_w >= 0.93), 0.05, 0.25),
    )
    if float(np.sum(w0 >= 1.0)) < 3:
        w0 = np.ones(n, dtype=float)

    # Fixed robust residual scale from a pilot fit at the prior (or 0)
    x_p = -np.log(_to_swn(prior if prior is not None else 0.0))
    a_p, b_p, _ = _huber_line_fit(x_p, y, w0, scale=0.25)
    r_p = y - (a_p + b_p * x_p)
    med = float(np.median(r_p))
    scale = max(1.4826 * float(np.median(np.abs(r_p - med))), 0.05)

    n_plugs = int(len(np.unique(pid))) if pid is not None else n
    swr_fixed = n_plugs < min_plugs or n < min_points or swr_max <= 0.0

    def _fit_at(swr_v):
        x = -np.log(_to_swn(swr_v))
        al, b_v, loss = _huber_line_fit(x, y, w0, scale)
        return al, b_v, loss

    if swr_fixed:
        swr_best = prior if prior is not None else 0.0
        al, b_v, _ = _fit_at(swr_best)
        swr_lo = swr_hi = swr_best
        resolved = False
    else:
        grid = np.arange(0.0, swr_max + 1e-12, step)
        if grid[-1] < swr_max:
            grid = np.append(grid, swr_max)
        losses = np.empty(len(grid))
        for i, g in enumerate(grid):
            _, b_g, loss_g = _fit_at(g)
            # Inadmissible shape (J falling as Sw falls) is rejected
            losses[i] = loss_g if b_g > 0.02 else np.inf
        if not np.any(np.isfinite(losses)):
            swr_best = prior if prior is not None else 0.0
            swr_lo = swr_hi = swr_best
            resolved = False
        else:
            pen = (
                0.5 * ((grid - prior) / max(float(swr_prior_sd), 1e-3)) ** 2
                if prior is not None
                else np.zeros(len(grid))
            )
            obj = losses + pen
            i_best = int(np.nanargmin(obj))
            swr_best = float(grid[i_best])
            deff = max(1.0, n / max(n_plugs, 1))
            within = np.isfinite(losses) & (
                losses <= float(np.nanmin(losses)) + 1.92 * deff
            )
            swr_lo = float(grid[within].min())
            swr_hi = float(grid[within].max())
            spans_all = swr_lo <= grid[0] + 1e-9 and swr_hi >= grid[-1] - 1e-9
            resolved = (swr_hi - swr_lo) <= 0.15 and not spans_all
        al, b_v, _ = _fit_at(swr_best)

    a_v = float(np.clip(np.exp(al), 1e-4, a_max))
    b_v = float(np.clip(b_v, 0.05, 5.0))
    return {
        "a": a_v,
        "b": b_v,
        "swr": float(swr_best),
        "swr_lo": float(swr_lo),
        "swr_hi": float(swr_hi),
        "swr_resolved": bool(resolved),
        "swr_fixed": bool(swr_fixed),
        "swr_prior": prior,
        "n_plugs": n_plugs,
        "swn": _to_swn(swr_best),
        "weights": w0,
        "j": j_a,
    }


def auto_j_params(
    core_data,
    excluded_samples=None,
    cluster_by=None,
    ensure_non_crossing=True,
    dampen_outliers=True,
    sat_col="SWN",
    fit_swr=False,
    swr_prior=None,
    swr_prior_sd=0.10,
):
    """Automatically calculates J-function parameters (a, b) for each rock type.

    This function groups the data by 'ROCK_FLAG', fits a robust outlier-dampened J-curve
    for each group, and enforces non-crossing constraints across rock types over Swn in [0.01, 1.0].

    Args:
        core_data (pd.DataFrame): DataFrame containing 'ROCK_FLAG', 'SWN', and 'J' columns.
        excluded_samples (list, optional): A list of 'Sample' names to exclude from the calculation.
            Defaults to [].
        cluster_by (list, optional): A list of column names to create sub-groups
            within each 'ROCK_FLAG'. If provided, parameters will be calculated
            for each unique combination of 'ROCK_FLAG' and the cluster_by columns.
            Defaults to None.
        ensure_non_crossing (bool, optional): Enforce strict non-crossing ordering across
            rock-type curves over the saturation range Swn in [0.01, 1.0]. Defaults to True.
        dampen_outliers (bool, optional): Dampen extreme SCAL outliers and boundary asymptotes.
            Defaults to True.
        sat_col (str, optional): Column holding the saturation the curve is fitted against
            (``'SWN'`` or ``'SW'``). When it is not ``'SWN'`` and an ``'SWN'`` column exists, SWN is
            used to place the asymptote-dampening windows. Defaults to ``'SWN'``.
        fit_swr (bool, optional): Only with ``sat_col='SW'``. Fit
            $J=a((S_w-S_{wr})/(1-S_{wr}))^{-b}$ with $S_{wr}$ estimated per group by
            :func:`fit_j_sw_with_swr`. The non-crossing step is skipped for these fits, because
            curves with different Swr cannot be ordered by comparing (a, b) alone. Defaults to False.
        swr_prior (float or dict, optional): Prior Swr, either one value or ``{ROCK_FLAG: value}``
            (string or int keys). Defaults to None (no prior).
        swr_prior_sd (float, optional): Prior standard deviation for Swr. Defaults to 0.10.

    Returns:
        list: A list of dictionaries, where each dictionary contains the
              group identifiers (e.g., 'ROCK_FLAG') and the J-parameters ('a', 'b', 'rmse', 'r2', 'count').
              When non-crossing is enforced, ``a_free`` / ``b_free`` hold the independent fit and
              ``ordering_forced`` is True if the constraint moved the curve by more than ~25% in J
              anywhere over Swn in [0.05, 1] (i.e. the data do not support the imposed ordering).
    """
    from scipy.optimize import minimize

    excluded_samples = excluded_samples or []
    if "Sample" in core_data.columns:
        core_data = core_data[~core_data["Sample"].isin(excluded_samples)].copy()
    else:
        core_data = core_data.copy()

    grouping_cols = ["ROCK_FLAG"]
    if cluster_by:
        if not isinstance(cluster_by, list):
            cluster_by = [cluster_by]
        grouping_cols.extend(cluster_by)

    group_records = []
    for group_key, data in core_data.groupby(grouping_cols):
        fit_col = sat_col if sat_col in data.columns else "SWN"
        clean_data = data.dropna(subset=[fit_col, "J"])
        clean_data = clean_data[(clean_data[fit_col] > 0) & (clean_data["J"] > 0)]
        if len(clean_data) < 2:
            continue

        edge_ref = (
            clean_data["SWN"].to_numpy(dtype=float)
            if (fit_col != "SWN" and "SWN" in clean_data.columns)
            else None
        )
        params = {
            col: (
                int(val) if isinstance(val, (np.integer, np.int32, np.int64)) else val
            )
            for col, val in zip(
                grouping_cols,
                group_key if isinstance(group_key, tuple) else [group_key],
                strict=True,
            )
        }

        swr_info = None
        if fit_swr and fit_col == "SW":
            rf_val = params.get("ROCK_FLAG")
            if isinstance(swr_prior, dict):
                prior_v = swr_prior.get(str(rf_val), swr_prior.get(rf_val))
                if prior_v is None:
                    prior_v = swr_prior.get("_global")
            else:
                prior_v = swr_prior
            res_swr = fit_j_sw_with_swr(
                clean_data["SW"],
                clean_data["J"],
                swn_ref=edge_ref,
                swr_prior=prior_v,
                swr_prior_sd=swr_prior_sd,
                plug_ids=(
                    clean_data["PLUG_ID"] if "PLUG_ID" in clean_data.columns else None
                ),
            )
            if res_swr is None:
                continue
            a_init, b_init = res_swr["a"], res_swr["b"]
            weights, sw_arr, j_arr = res_swr["weights"], res_swr["swn"], res_swr["j"]
            swr_info = {
                k: res_swr[k]
                for k in (
                    "swr",
                    "swr_lo",
                    "swr_hi",
                    "swr_resolved",
                    "swr_fixed",
                    "swr_prior",
                    "n_plugs",
                )
            }
        else:
            a_init, b_init, weights, sw_arr, j_arr = _robust_fit_j_logspace(
                clean_data[fit_col],
                clean_data["J"],
                dampen_outliers=dampen_outliers,
                edge_ref=edge_ref,
            )
        if len(sw_arr) < 2:
            continue

        group_records.append(
            {
                "id_params": params,
                "a": float(a_init),
                "b": float(b_init),
                "a_free": float(a_init),
                "b_free": float(b_init),
                "weights": weights,
                # For Swr fits this is the Swn implied by the fitted Swr, so the metrics below
                # evaluate the same model that was fitted.
                "sw": sw_arr,
                "j": j_arr,
                "x": -np.log(np.clip(sw_arr, 1e-6, 1.0)),
                "y": np.log(np.clip(j_arr, 1e-8, 1e8)),
                "count": int(len(clean_data)),
                "swr_info": swr_info,
            }
        )

    # Joint non-crossing optimization across Rock Types in log-log space
    apply_nc = (
        ensure_non_crossing and not cluster_by and not (fit_swr and sat_col == "SW")
    )
    if apply_nc and len(group_records) >= 2:
        group_records.sort(key=lambda r: r["id_params"].get("ROCK_FLAG", 0))
        k_groups = len(group_records)
        u_ref = float(-np.log(0.30))
        u_max = float(-np.log(0.01))

        mu_vals = np.array(
            [np.log(max(r["a"], 1e-4)) + r["b"] * u_ref for r in group_records],
            dtype=float,
        )
        rf_idx = np.arange(k_groups, dtype=float)
        cov_rf_mu = float(
            np.sum((rf_idx - np.mean(rf_idx)) * (mu_vals - np.mean(mu_vals)))
        )

        # Order from lowest J curve to highest J curve following physical rock-type progression
        if cov_rf_mu >= 0.0:
            order = list(range(k_groups))
        else:
            order = list(range(k_groups - 1, -1, -1))

        sqrt_counts = np.array(
            [np.sqrt(max(r["count"], 1)) for r in group_records], dtype=float
        )
        b_raw = np.array([r["b"] for r in group_records], dtype=float)
        b_shared = float(
            np.clip(np.sum(sqrt_counts * b_raw) / np.sum(sqrt_counts), 0.15, 2.2)
        )

        mu_span = max(float(np.max(mu_vals) - np.min(mu_vals)), 0.25 * (k_groups - 1))
        delta = float(np.clip(0.25 * mu_span / max(k_groups - 1, 1), 0.06, 0.18))

        # Initialize monotonic endpoints R_j (at Swn=1, u=0) and L_j (at Swn=0.01, u=u_max)
        mu_ordered = np.array([mu_vals[idx] for idx in order], dtype=float)
        mu_mono = np.zeros(k_groups, dtype=float)
        mu_mono[0] = (
            float(np.min(mu_ordered))
            if mu_ordered[0] > np.median(mu_ordered)
            else float(mu_ordered[0])
        )
        for j_i in range(1, k_groups):
            mu_mono[j_i] = max(float(mu_ordered[j_i]), mu_mono[j_i - 1] + delta * 1.2)
        # Re-center monotonic mid-levels to match the empirical mean level
        mu_mono += float(np.mean(mu_ordered) - np.mean(mu_mono))

        r_init = mu_mono - b_shared * u_ref
        l_init = r_init + b_shared * u_max

        z0 = np.zeros(2 * k_groups, dtype=float)
        z0[0] = r_init[0]
        z0[1:k_groups] = np.maximum(np.diff(r_init), delta)
        z0[k_groups] = l_init[0]
        z0[k_groups + 1 : 2 * k_groups] = np.maximum(np.diff(l_init), delta)

        bounds = (
            [(float(np.log(1e-4)), float(np.log(50.0)))]
            + [(delta, 8.0)] * (k_groups - 1)
            + [(float(np.log(1e-4)), float(np.log(5000.0)))]
            + [(delta, 8.0)] * (k_groups - 1)
        )

        def _joint_loss(z_vec: np.ndarray) -> float:
            r_ends = np.cumsum(z_vec[:k_groups])
            l_ends = np.cumsum(z_vec[k_groups:])
            total = 0.0
            tau = 0.25
            for j_pos, rec_idx in enumerate(order):
                rec = group_records[rec_idx]
                alpha_k = r_ends[j_pos]
                b_k = (l_ends[j_pos] - r_ends[j_pos]) / u_max
                res_k = rec["y"] - (alpha_k + b_k * rec["x"])
                abs_r = np.abs(res_k)
                huber_k = np.where(
                    abs_r <= tau, 0.5 * (abs_r**2), tau * (abs_r - 0.5 * tau)
                )
                w_k = rec["weights"]
                w_sum = max(float(np.sum(w_k)), 1e-8)
                data_loss = float(np.sum(w_k * huber_k) / w_sum)
                slope_pen = (
                    0.18 * ((b_k - b_shared) ** 2)
                    + 0.04 * ((b_k - rec["b"]) ** 2)
                    + 30.0 * (max(0.0, 0.08 - b_k) ** 2)
                    + 30.0 * (max(0.0, b_k - 2.4) ** 2)
                )
                total += data_loss + slope_pen
            return total

        try:
            opt = minimize(
                _joint_loss,
                z0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 600, "ftol": 1e-9},
            )
            z_best = opt.x if opt.success or np.isfinite(opt.fun) else z0
        except Exception:
            z_best = z0

        r_final = np.cumsum(z_best[:k_groups])
        l_final = np.cumsum(z_best[k_groups:])
        for j_pos, rec_idx in enumerate(order):
            alpha_k = float(r_final[j_pos])
            b_k = float(np.clip((l_final[j_pos] - r_final[j_pos]) / u_max, 0.08, 2.5))
            group_records[rec_idx]["a"] = float(np.clip(np.exp(alpha_k), 1e-4, 50.0))
            group_records[rec_idx]["b"] = b_k

        # Guarantee strict non-crossing even after 4-decimal rounding
        for j_pos in range(k_groups):
            rec_idx = order[j_pos]
            a_r = max(round(group_records[rec_idx]["a"], 4), 1e-4)
            b_r = max(round(group_records[rec_idx]["b"], 4), 0.05)
            if j_pos > 0:
                prev_idx = order[j_pos - 1]
                a_prev = group_records[prev_idx]["a"]
                b_prev = group_records[prev_idx]["b"]
                if a_r <= a_prev:
                    a_r = round(a_prev * float(np.exp(delta)), 4)
                    if a_r <= a_prev:
                        a_r = round(a_prev + 0.005, 4)
                j_left_prev = a_prev * (0.01 ** (-b_prev))
                j_left_curr = a_r * (0.01 ** (-b_r))
                if j_left_curr <= j_left_prev * 1.02:
                    b_min_req = float(
                        np.log((j_left_prev * float(np.exp(delta))) / a_r) / u_max
                    )
                    b_r = max(round(b_min_req, 4), 0.05)
            group_records[rec_idx]["a"] = a_r
            group_records[rec_idx]["b"] = b_r

    j_params_list = []
    for rec in group_records:
        a = round(float(rec["a"]), 4)
        b = round(float(rec["b"]), 4)
        sw_arr = rec["sw"]
        j_arr = rec["j"]
        w_arr = rec["weights"]
        j_pred = inv_power_law_func(sw_arr, a, b)

        # Compute outlier-dampened RMSE and log-space / weighted R2
        w_norm = w_arr / max(float(np.sum(w_arr)), 1e-12)
        rmse = round(float(np.sqrt(np.sum(w_norm * ((j_arr - j_pred) ** 2)))), 4)
        y_log = rec["y"]
        y_pred_log = np.log(np.clip(j_pred, 1e-8, 1e8))
        y_mean_log = float(np.sum(w_norm * y_log))
        ss_res = float(np.sum(w_norm * ((y_log - y_pred_log) ** 2)))
        ss_tot = float(np.sum(w_norm * ((y_log - y_mean_log) ** 2)))
        r2 = round(max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0, 4)

        params = dict(rec["id_params"])
        params.update(
            {
                "a": a,
                "b": b,
                "rmse": rmse,
                "r2": r2,
                "count": rec["count"],
            }
        )
        if rec.get("swr_info"):
            si = rec["swr_info"]
            params.update(
                {
                    "swr": round(float(si["swr"]), 4),
                    "swr_lo": round(float(si["swr_lo"]), 4),
                    "swr_hi": round(float(si["swr_hi"]), 4),
                    "swr_resolved": bool(si["swr_resolved"]),
                    "swr_fixed": bool(si["swr_fixed"]),
                    "swr_prior": (
                        round(float(si["swr_prior"]), 4)
                        if si["swr_prior"] is not None
                        else None
                    ),
                    "n_plugs": int(si["n_plugs"]),
                }
            )
        if apply_nc and len(group_records) >= 2:
            # Compare the constrained curve against the independent fit over the data-bearing range
            u_chk = -np.log(np.linspace(0.05, 1.0, 40))
            ln_con = np.log(max(a, 1e-8)) + b * u_chk
            ln_free = np.log(max(rec["a_free"], 1e-8)) + rec["b_free"] * u_chk
            params["a_free"] = round(float(rec["a_free"]), 4)
            params["b_free"] = round(float(rec["b_free"]), 4)
            params["ordering_forced"] = bool(
                float(np.max(np.abs(ln_con - ln_free))) > 0.223
            )
        j_params_list.append(params)

    j_params_list.sort(
        key=lambda x: (x.get("ROCK_FLAG", 0), x.get("a", 0), x.get("b", 0))
    )
    return j_params_list


def bootstrap_j_band(
    data,
    sat_col="SWN",
    cluster_col="PLUG_ID",
    n_boot=200,
    grid=None,
    seed=0,
    min_clusters=3,
    dampen_outliers=True,
):
    """Cluster-bootstrap confidence band for a single J = a * S^-b fit.

    Points from one plug are correlated (same rock, same experiment), so whole plugs are resampled
    rather than individual points; resampling points would understate the uncertainty. Each replicate
    is an independent robust fit (no cross-RT constraint), so the band shows what the data alone support.

    Args:
        data (pd.DataFrame): Points of ONE rock type with ``sat_col``, ``'J'`` and ``cluster_col``
            (and ``'SWN'`` when ``sat_col != 'SWN'``).
        sat_col (str): Saturation column used in the fit.
        cluster_col (str): Column identifying plugs. Falls back to point-level resampling when missing.
        n_boot (int): Number of replicates.
        grid (array-like, optional): Saturation grid for the band. Defaults to 25 log-spaced points
            between 0.05 and 1.
        seed (int): RNG seed so results are reproducible.
        min_clusters (int): Minimum distinct plugs required; below this ``None`` is returned.
        dampen_outliers (bool): Passed to the robust fit.

    Returns:
        dict or None: ``{'grid', 'lo', 'hi', 'a_p05', 'a_p95', 'b_p05', 'b_p95', 'n_clusters', 'n_boot'}``
        with 5th/95th percentile J envelopes, or None if there are too few plugs or valid replicates.
    """
    if data is None or len(data) < 4 or sat_col not in data.columns:
        return None
    grid_arr = (
        np.geomspace(0.05, 1.0, 25) if grid is None else np.asarray(grid, dtype=float)
    )
    df = data.dropna(subset=[sat_col, "J"])
    df = df[(df[sat_col] > 0) & (df["J"] > 0)].reset_index(drop=True)
    if df.empty:
        return None
    if cluster_col in df.columns:
        keys = df[cluster_col].astype(str).to_numpy()
    else:
        keys = np.arange(len(df)).astype(str)
    uniq = np.unique(keys)
    if len(uniq) < min_clusters:
        return None
    groups = {k: np.flatnonzero(keys == k) for k in uniq}
    rng = np.random.default_rng(seed)
    sat_all = df[sat_col].to_numpy(dtype=float)
    j_all = df["J"].to_numpy(dtype=float)
    ref_all = (
        df["SWN"].to_numpy(dtype=float)
        if (sat_col != "SWN" and "SWN" in df.columns)
        else None
    )
    a_s, b_s, curves = [], [], []
    for _ in range(int(n_boot)):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([groups[k] for k in pick])
        try:
            a_b, b_b, _, _, _ = _robust_fit_j_logspace(
                sat_all[idx],
                j_all[idx],
                dampen_outliers=dampen_outliers,
                edge_ref=None if ref_all is None else ref_all[idx],
            )
        except Exception:
            continue
        if not (np.isfinite(a_b) and np.isfinite(b_b)):
            continue
        a_s.append(a_b)
        b_s.append(b_b)
        curves.append(a_b * np.power(grid_arr, -b_b))
    if len(curves) < max(20, int(0.5 * n_boot)):
        return None
    curves_arr = np.asarray(curves)
    return {
        "grid": [round(float(g), 5) for g in grid_arr],
        "lo": [round(float(v), 4) for v in np.percentile(curves_arr, 5, axis=0)],
        "hi": [round(float(v), 4) for v in np.percentile(curves_arr, 95, axis=0)],
        "a_p05": round(float(np.percentile(a_s, 5)), 4),
        "a_p95": round(float(np.percentile(a_s, 95)), 4),
        "b_p05": round(float(np.percentile(b_s, 5)), 4),
        "b_p95": round(float(np.percentile(b_s, 95)), 4),
        "n_clusters": int(len(uniq)),
        "n_boot": int(len(curves)),
    }


def j_fit_residual_by_group(data, a, b, sat_col="SWN", group_col="TEST_TYPE"):
    """Median log-residual of observed $J$ against $J=aS^{-b}$, split by test type.

    The residual is $\\ln(J_{obs}/J_{fit})$: positive values mean the data lie
    above the curve. A method whose median is far from zero
    ($|r|\\gtrsim0.35$, i.e. about 40% in $J$) is systematically biased,
    which is expected when MICP, porous-plate and centrifuge points are pooled.

    Returns:
        dict: ``{group: {'n', 'median_ln_resid', 'mad_ln_resid'}}``; empty when columns are missing.
    """
    out = {}
    if (
        data is None
        or data.empty
        or group_col not in data.columns
        or sat_col not in data.columns
    ):
        return out
    df = data.dropna(subset=[sat_col, "J"])
    df = df[(df[sat_col] > 0) & (df["J"] > 0)]
    for grp, sub in df.groupby(group_col):
        pred = a * np.power(sub[sat_col].to_numpy(dtype=float), -b)
        res = np.log(sub["J"].to_numpy(dtype=float)) - np.log(np.maximum(pred, 1e-12))
        med = float(np.median(res))
        out[str(grp)] = {
            "n": int(len(sub)),
            "median_ln_resid": round(med, 3),
            "mad_ln_resid": round(float(np.median(np.abs(res - med))), 3),
        }
    return out


def auto_skelt_harrison_params(core_data, excluded_samples=None, cluster_by=None):
    """Automatically calculates Skelt-Harrison parameters (a, b, c, d) for each rock type.

    Args:
        core_data (pd.DataFrame): DataFrame containing 'ROCK_FLAG', 'SW' (or 'SWN'), and 'H' columns.
        excluded_samples (list, optional): A list of 'Sample' names to exclude.
        cluster_by (list, optional): Additional columns to group by within each 'ROCK_FLAG'.

    Returns:
        list: List of dictionaries with group identifiers and ('a', 'b', 'c', 'd', 'rmse', 'r2', 'count').
    """
    excluded_samples = excluded_samples or []
    if "Sample" in core_data.columns:
        core_data = core_data[~core_data["Sample"].isin(excluded_samples)].copy()
    else:
        core_data = core_data.copy()

    sw_col = "SW" if "SW" in core_data.columns else "SWN"
    grouping_cols = ["ROCK_FLAG"]
    if cluster_by:
        if not isinstance(cluster_by, list):
            cluster_by = [cluster_by]
        grouping_cols.extend(cluster_by)

    params_list = []
    for group_key, data in core_data.groupby(grouping_cols):
        clean_data = data.dropna(subset=[sw_col, "H"]).query(
            f"{sw_col} >= 0 and H >= 0"
        )
        if len(clean_data) < 2:
            continue

        a, b, c, d = fit_skelt_harrison_curve(clean_data[sw_col], clean_data["H"])
        sw_pred = skelt_harrison_func(clean_data["H"], a, b, c, d)
        rmse = round(root_mean_squared_error(clean_data[sw_col], sw_pred), 4)
        ss_res = float(np.sum((clean_data[sw_col] - sw_pred) ** 2))
        ss_tot = float(np.sum((clean_data[sw_col] - np.mean(clean_data[sw_col])) ** 2))
        r2 = round(max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0, 4)

        params = {
            col: (
                int(val) if isinstance(val, (np.integer, np.int32, np.int64)) else val
            )
            for col, val in zip(
                grouping_cols,
                group_key if isinstance(group_key, tuple) else [group_key],
                strict=True,
            )
        }
        params.update(
            {
                "a": round(float(a), 4),
                "b": round(float(b), 4),
                "c": round(float(c), 4),
                "d": round(float(d), 4),
                "rmse": rmse,
                "r2": r2,
                "count": int(len(clean_data)),
            }
        )
        params_list.append(params)

    params_list.sort(key=lambda x: (x.get("ROCK_FLAG", 0), x.get("b", 0)))
    return params_list


def auto_cuddy_params(core_data, excluded_samples=None, cluster_by=None):
    """Automatically calculates Cuddy BVW parameters (a, b) for each rock type or globally.

    Args:
        core_data (pd.DataFrame): DataFrame containing 'BVW' and 'PC' columns (and optionally 'ROCK_FLAG').
        excluded_samples (list, optional): A list of 'Sample' names to exclude.
        cluster_by (list, optional): Additional columns to group by.

    Returns:
        list: List of dictionaries with group identifiers and ('a', 'b', 'rmse', 'r2', 'count').
    """
    excluded_samples = excluded_samples or []
    if "Sample" in core_data.columns:
        core_data = core_data[~core_data["Sample"].isin(excluded_samples)].copy()
    else:
        core_data = core_data.copy()

    grouping_cols = ["ROCK_FLAG"] if "ROCK_FLAG" in core_data.columns else []
    if cluster_by:
        if not isinstance(cluster_by, list):
            cluster_by = [cluster_by]
        grouping_cols.extend(cluster_by)

    params_list = []
    groups = core_data.groupby(grouping_cols) if grouping_cols else [(0, core_data)]
    for group_key, data in groups:
        clean_data = data.dropna(subset=["BVW", "PC"]).query("BVW > 0 and PC > 0")
        if len(clean_data) < 2:
            continue

        a, b = fit_cuddy_curve(clean_data["BVW"], clean_data["PC"])
        bvw_pred = cuddy_func(clean_data["PC"], a, b)
        rmse = round(root_mean_squared_error(clean_data["BVW"], bvw_pred), 4)
        ss_res = float(np.sum((clean_data["BVW"] - bvw_pred) ** 2))
        ss_tot = float(np.sum((clean_data["BVW"] - np.mean(clean_data["BVW"])) ** 2))
        r2 = round(max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0, 4)

        params = (
            {
                col: (
                    int(val)
                    if isinstance(val, (np.integer, np.int32, np.int64))
                    else val
                )
                for col, val in zip(
                    grouping_cols,
                    group_key if isinstance(group_key, tuple) else [group_key],
                    strict=True,
                )
            }
            if grouping_cols
            else {"ROCK_FLAG": 0}
        )
        params.update(
            {
                "a": round(float(a), 4),
                "b": round(float(b), 4),
                "rmse": rmse,
                "r2": r2,
                "count": int(len(clean_data)),
            }
        )
        params_list.append(params)

    params_list.sort(key=lambda x: (x.get("ROCK_FLAG", 0), x.get("a", 0)))
    return params_list


def auto_group_core_description(core_data, vocab=None, groups=None):
    """Assign each core description to a quality-ordered facies group with a rule-based parser.

    Each ``CORE_DESC`` is parsed into lithology, grain size, sorting, cement, matrix, structures and
    accessory minerals (see :mod:`quick_pp.core_description`). "As above" / "ditto" lines inherit
    the previous description of the same well. The attributes are then mapped to at most ten facies
    groups (``Config.CORE_FACIES_GROUPS``), ordered best to worst reservoir quality, where the
    limiting factor (cement, clay matrix, baffling laminae, poor sorting) decides the group.
    A given description always gets the same group regardless of the other samples in the data.

    Args:
        core_data (pd.DataFrame): DataFrame with a ``CORE_DESC`` column. When ``WELL_NAME`` and
            ``DEPTH`` columns exist they are used to resolve "as above" lines.
        vocab (dict, optional): Per-category overrides of ``Config.CORE_DESCRIPTION_VOCAB``.
        groups (list[dict], optional): Replacement for ``Config.CORE_FACIES_GROUPS``.

    Returns:
        pd.DataFrame: Copy of the input with ``CORE_DESC_GRP`` (facies group, ``'Unclassified'`` when
        no lithology was recognised), ``CORE_DESC_RANK`` (quality rank, 1 = best, NaN for unranked
        groups) and ``CORE_DESC_DETAIL`` (the expanded descriptive label).
    """
    if "CORE_DESC" not in core_data.columns:
        raise ValueError("Input DataFrame must contain a 'CORE_DESC' column.")

    core_data = core_data.copy()
    results = classify_core_descriptions(
        core_data["CORE_DESC"].tolist(),
        well_names=core_data["WELL_NAME"].tolist()
        if "WELL_NAME" in core_data.columns
        else None,
        depths=core_data["DEPTH"].tolist() if "DEPTH" in core_data.columns else None,
        vocab=vocab,
        groups=groups,
    )
    core_data["CORE_DESC_GRP"] = [r["facies"] or UNCLASSIFIED for r in results]
    core_data["CORE_DESC_RANK"] = [
        np.nan if r["rank"] is None else r["rank"] for r in results
    ]
    core_data["CORE_DESC_DETAIL"] = [r["detail"] for r in results]
    return core_data


def plot_ptsd_by_prt(core_data, ift, theta, no_of_rocks=5):
    """Plots Pore Throat Size Distribution (PTSD) for each Petrophysical Rock Type (PRT).

    This function calculates the pore throat radius from capillary pressure data and
    plots the derivative of water saturation with respect to the log of the radius
    (dSw/dLogR) against the log of the radius. This provides a visual representation
    of the pore throat size distribution for different rock types.

    Args:
        core_data (pd.DataFrame): DataFrame with core data, including 'Well', 'Sample',
            'PC_RES', 'SW', and 'ROCK_FLAG'.
        ift (float): Interfacial tension (dynes/cm).
        theta (float): Contact angle (degrees).
        no_of_rocks (int, optional): The number of rock types to plot. Defaults to 5.

    Returns:
        pd.DataFrame: The input DataFrame with added columns 'R', 'LOG_R', and 'DSW'.
    """
    core_data = core_data.copy()

    temp_dfs = []
    for _, data in core_data.groupby(["Well", "Sample"]):
        # Sort by PC to ensure monotonic change in R and LOG_R
        data = data.sort_values("PC_RES", ascending=True).copy()
        data["R"] = estimate_pore_throat(data["PC_RES"], ift, theta)
        data["LOG_R"] = np.log10(data["R"])
        data["DSW"] = np.gradient(data["SWN"], data["LOG_R"])
        temp_dfs.append(data)

    if not temp_dfs:
        print("No data to plot.")
        return

    processed_df = pd.concat(temp_dfs)

    fig, axes = plt.subplots(4, 3, figsize=(15, 17))
    axes = axes.flatten()
    plotted_axes = []
    for i in range(no_of_rocks):
        rock = i + 1
        data = processed_df[processed_df.ROCK_FLAG == rock]
        if data.empty:
            continue  # Skip rock types with no data
        ax = axes[i]
        for sample, sample_data in data.groupby(["Well", "Sample"]):
            ax.plot(
                sample_data["LOG_R"],
                sample_data["DSW"],
                label=f"Sample {sample}",
                zorder=-1,
            )
            color = ax.lines[-1].get_color()
            ax.fill_between(
                sample_data["LOG_R"], sample_data["DSW"], color=color, alpha=0.2
            )

        ax.set_title(
            f"PRT {rock} (n={data[['Well', 'Sample']].drop_duplicates().shape[0]})"
        )
        ax.set_xlabel("Log Pore Throat Radius (microns)")
        ax.set_ylabel("dSw/dLogR")
        ax.legend(loc=2, prop={"size": 5})
        plotted_axes.append(ax)

    # Use one common x and y scale so distributions can be compared across rock types.
    finite = processed_df[
        processed_df.ROCK_FLAG.between(1, no_of_rocks)
        & np.isfinite(processed_df["LOG_R"])
        & np.isfinite(processed_df["DSW"])
    ]
    if plotted_axes and not finite.empty:
        x_pad = max(0.05, 0.04 * (finite["LOG_R"].max() - finite["LOG_R"].min()))
        x_lim = (
            np.floor((finite["LOG_R"].min() - x_pad) * 4) / 4,
            np.ceil((finite["LOG_R"].max() + x_pad) * 4) / 4,
        )
        y_lim = (
            min(0.0, finite["DSW"].min() * 1.05),
            max(finite["DSW"].max() * 1.05, 1e-3),
        )
        for ax in plotted_axes:
            ax.set_xlim(*x_lim)
            ax.set_ylim(*y_lim)

    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    fig.set_facecolor("aliceblue")
    plt.tight_layout()

    return processed_df


def plot_pc_by_prt(core_data, ymax=10):
    """Generates a grid of Pc-Sw plots, one for each Reservoir Rock Type (RRT).

    This function creates subplots to visualize the capillary pressure (Pc) versus
    water saturation (Sw) relationship for each rock type present in the dataset.

    Args:
        core_data (pd.DataFrame): DataFrame containing core data, including 'Well', 'Sample',
            'ROCK_FLAG', 'SW', and 'PC_RES'.
        ymax (int, optional): The maximum limit for the y-axis (Pc). Defaults to 10.
    """
    core_data = core_data.copy()

    # Get unique rock flags
    unique_rock_flags = sorted(core_data["ROCK_FLAG"].unique())

    # Create subplots
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(15, 20))
    axes = axes.flatten()

    # Plot Pc vs SW for each rock flag
    for i, rock in enumerate(unique_rock_flags):
        ax = axes[i]
        data = core_data[core_data["ROCK_FLAG"] == rock]
        if data.empty:
            continue
        for sample, sample_data in data.groupby(["Well", "Sample"]):
            sample_data = sample_data.sort_values("PC_RES").copy()
            ax.plot(
                sample_data["SW"],
                sample_data["PC_RES"],
                label=f"Sample {sample}",
                marker="o",
            )
        ax.set_ylabel("Pc (psia)")
        ax.set_xlabel("SW (frac)")
        ax.set_ylim(0, ymax)
        ax.set_xlim(0, 1)
        ax.set_title(f"RRT {int(rock)}")
        ax.legend()
        ax.grid(True)

    # Hide any unused subplots
    for j in range(len(unique_rock_flags), len(axes)):
        fig.delaxes(axes[j])

    fig.set_facecolor("aliceblue")
    plt.tight_layout()
    plt.show()


def plot_j_by_prt(core_data, mapped_fzi_params, ymax=10, log_log=False):
    """Generates a grid of J-Sw plots, one for each Reservoir Rock Type (RRT).

    This function creates subplots to visualize the Leverett J-function (J) versus
    normalized water saturation (SWN) for each rock type. It also overlays the
    best-fit J-curve using the provided parameters.

    Args:
        core_data (pd.DataFrame): DataFrame containing core data, including 'ROCK_FLAG',
            'SWN', and 'J'.
        mapped_fzi_params (list[dict]): A list of dictionaries, where each dictionary
            contains the 'a' and 'b' parameters for the J-curve for a specific
            rock type, identified by a 'ROCK_FLAG' key.
        ymax (int, optional): The maximum limit for the y-axis (J). Defaults to 10.
        log_log (bool, optional): If True, both axes will be on a logarithmic scale. Defaults to False.
    """
    core_data = core_data.copy()
    # Get unique rock flags
    unique_rock_flags = sorted(core_data["ROCK_FLAG"].unique())

    # Create subplots
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(20, 25))
    axes = axes.flatten()

    # Plot j_xplot for each rock flag
    for i, rock in enumerate(unique_rock_flags):
        ax = axes[i]
        data = core_data[core_data["ROCK_FLAG"] == rock]
        params = next(item for item in mapped_fzi_params if item["ROCK_FLAG"] == rock)
        a, b = params["a"], params["b"]
        ax = j_xplot(
            data["SWN"],
            data["J"],
            a=a,
            b=b,
            label=f"a:{a}\nb:{b}",
            ax=ax,
            ylim=(0.01 if log_log else 0, ymax),
            log_log=log_log,
        )
        ax.set_title(f"RRT {rock}")
        ax.legend()
        ax.grid(True)

    # Hide any unused subplots
    for j in range(len(unique_rock_flags), len(axes)):
        fig.delaxes(axes[j])

    fig.set_facecolor("aliceblue")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# API RP 40 Core Basis Metadata & Mixed-Basis Calibration Guardrails
# ---------------------------------------------------------------------------

VALID_STRESS_STATES = ("ambient", "nob_corrected")
VALID_PERM_BASES = ("k_air", "k_klinkenberg", "k_brine")

_STRESS_STATE_ALIASES = {
    "ambient": "ambient",
    "unconfined": "ambient",
    "room": "ambient",
    "bench": "ambient",
    "nob_corrected": "nob_corrected",
    "nob": "nob_corrected",
    "stressed": "nob_corrected",
    "overburden": "nob_corrected",
    "reservoir": "nob_corrected",
    "ncs": "nob_corrected",
    "net_confining_stress": "nob_corrected",
}

_PERM_BASIS_ALIASES = {
    "k_air": "k_air",
    "kair": "k_air",
    "air": "k_air",
    "ka": "k_air",
    "k_klinkenberg": "k_klinkenberg",
    "klinkenberg": "k_klinkenberg",
    "kl": "k_klinkenberg",
    "k_inf": "k_klinkenberg",
    "kinf": "k_klinkenberg",
    "k_brine": "k_brine",
    "kbrine": "k_brine",
    "brine": "k_brine",
    "kb": "k_brine",
    "liquid": "k_brine",
}


class InvalidCoreBasisError(ValueError):
    """Raised when a core dataset supplies an invalid ``stress_state`` or ``perm_basis`` tag."""

    def __init__(self, field_name: str, raw_value: str, allowed: tuple) -> None:
        self.field_name = field_name
        self.raw_value = str(raw_value)
        self.allowed = list(allowed)
        super().__init__(
            f"Invalid core metadata '{field_name}'={self.raw_value!r}. "
            f"Allowed values: {self.allowed}."
        )

    def to_dict(self) -> dict:
        return {
            "error_code": "INVALID_CORE_BASIS",
            "field": self.field_name,
            "raw_value": self.raw_value,
            "allowed": self.allowed,
            "message": str(self),
        }


class MixedCoreBasisError(ValueError):
    """Raised when a multi-well calibration mixes conflicting core stress states or perm bases."""

    def __init__(
        self,
        *,
        stress_states: list,
        perm_bases: list,
        wells_by_basis: dict,
    ) -> None:
        self.stress_states = sorted(set(stress_states))
        self.perm_bases = sorted(set(perm_bases))
        self.wells_by_basis = dict(wells_by_basis)
        parts = []
        if len(self.stress_states) > 1:
            parts.append(f"conflicting stress_state values {self.stress_states}")
        if len(self.perm_bases) > 1:
            parts.append(f"conflicting perm_basis values {self.perm_bases}")
        detail = " and ".join(parts) or "incompatible core measurement bases"
        super().__init__(
            f"Core calibration blocked (API RP 40): {detail} across datasets "
            f"{self.wells_by_basis}. Apply overburden stress / Klinkenberg conversion "
            "before pooling multi-well core plugs."
        )

    def to_dict(self) -> dict:
        return {
            "error_code": "MIXED_CORE_BASIS",
            "stress_states": self.stress_states,
            "perm_bases": self.perm_bases,
            "wells_by_basis": self.wells_by_basis,
            "message": str(self),
        }


def normalize_core_basis_metadata(
    stress_state=None,
    perm_basis=None,
    *,
    require_explicit: bool = False,
) -> dict:
    """Normalize and validate ``stress_state`` and ``perm_basis`` metadata for a core dataset."""
    out_stress = None
    if stress_state is not None and str(stress_state).strip() != "":
        key = str(stress_state).strip().lower().replace("-", "_").replace(" ", "_")
        if key not in _STRESS_STATE_ALIASES:
            raise InvalidCoreBasisError(
                "stress_state", str(stress_state), VALID_STRESS_STATES
            )
        out_stress = _STRESS_STATE_ALIASES[key]
    elif require_explicit:
        raise InvalidCoreBasisError("stress_state", "", VALID_STRESS_STATES)

    out_perm = None
    if perm_basis is not None and str(perm_basis).strip() != "":
        key = str(perm_basis).strip().lower().replace("-", "_").replace(" ", "_")
        if key not in _PERM_BASIS_ALIASES:
            raise InvalidCoreBasisError("perm_basis", str(perm_basis), VALID_PERM_BASES)
        out_perm = _PERM_BASIS_ALIASES[key]
    elif require_explicit:
        raise InvalidCoreBasisError("perm_basis", "", VALID_PERM_BASES)

    return {
        "stress_state": out_stress,
        "perm_basis": out_perm,
    }


def validate_core_calibration_basis(
    datasets: list,
    *,
    require_explicit_tags: bool = False,
    allow_mixed_basis: bool = False,
) -> dict:
    """Validate API RP 40 stress-state and permeability-basis homogeneity across core datasets.

    Each item in ``datasets`` is a dict with optional keys ``well_name``,
    ``stress_state``, and ``perm_basis``. Raises :class:`MixedCoreBasisError`
    when multiple datasets declare conflicting ``stress_state`` or ``perm_basis``
    values unless ``allow_mixed_basis=True``.
    """
    stress_states: list = []
    perm_bases: list = []
    wells_by_basis: dict = {}
    warnings: list = []

    for idx, ds in enumerate(datasets or []):
        wname = str(ds.get("well_name") or f"dataset_{idx}")
        norm = normalize_core_basis_metadata(
            ds.get("stress_state"),
            ds.get("perm_basis"),
            require_explicit=require_explicit_tags,
        )
        st = norm["stress_state"]
        pb = norm["perm_basis"]
        if st is not None:
            stress_states.append(st)
        if pb is not None:
            perm_bases.append(pb)
        if st is not None or pb is not None:
            tag = f"{st or 'unspecified'}/{pb or 'unspecified'}"
            wells_by_basis.setdefault(tag, []).append(wname)

    unique_stress = sorted(set(stress_states))
    unique_perm = sorted(set(perm_bases))
    is_mixed = len(unique_stress) > 1 or len(unique_perm) > 1
    if is_mixed:
        err = MixedCoreBasisError(
            stress_states=unique_stress,
            perm_bases=unique_perm,
            wells_by_basis=wells_by_basis,
        )
        if not allow_mixed_basis:
            raise err
        warnings.append(str(err))

    return {
        "stress_states": unique_stress,
        "perm_bases": unique_perm,
        "wells_by_basis": wells_by_basis,
        "is_mixed": is_mixed,
        "warnings": warnings,
    }
