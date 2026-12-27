"""Water saturation, irreducible water saturation (Swirr), and saturation height models.

Provides resistivity-based saturation equations (Archie, Waxman-Smits, Dual Water,
Indonesian, Simandoux, Connectivity), Rw / Qv / m estimation utilities, Swirr
correlations (Timur, RQI, semi-log permeability), and capillary pressure / height
above free water level (SHF) calculations.
"""

import warnings
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

from quick_pp import logger
from quick_pp.config import Config
from quick_pp.utils import min_max_line, remove_outliers

plt.style.use("seaborn-v0_8-paper")
plt.rcParams.update(
    {"axes.labelsize": 8, "xtick.labelsize": 10, "legend.fontsize": "small"}
)


def _positive_finite_mask(*arrays):
    """Return a boolean mask that is True where every array is finite and strictly positive.

    Shared input-validity rule for the resistivity saturation solvers: invalid samples
    return NaN rather than a fabricated value (e.g. $S_w=1$), so missing logs stay
    visible as gaps instead of biasing averages and pay flags.
    """
    mask = np.ones(np.shape(arrays[0]), dtype=bool)
    for arr in arrays:
        mask &= np.isfinite(arr) & (arr > 0.0)
    return mask


def archie_saturation(rt, rw, phit, a=1, m=2, n=2):
    """Estimate water saturation based on Archie's model for clean sand.

    The clean-sand relation is

    $$
    S_w = \\left(\\frac{a R_w}{\\phi_t^m R_t}\\right)^{1/n}
    $$

    Args:
        rt (np.ndarray or float): True resistivity or deep resistivity log [ohm.m].
        rw (np.ndarray or float): Formation water resistivity [ohm.m].
        phit (np.ndarray or float): Total porosity [fraction].
        a (np.ndarray or float, optional): Tortuosity factor. Defaults to 1.0.
        m (np.ndarray or float, optional): Cementation exponent. Defaults to 2.0.
        n (np.ndarray or float, optional): Saturation exponent. Defaults to 2.0.

    Returns:
        np.ndarray or float: Water saturation (fraction). Not clipped, so values above 1.0
        stay visible for QC. Samples with non-finite or non-positive ``rt``, ``rw``,
        ``phit``, ``a``, ``m`` or ``n`` return NaN.

    Assumptions:
        - Clean, clay-free, water-wet formations with intergranular porosity;
          ``phit`` in fraction (``v/v``), ``rt`` and ``rw`` in ``ohm.m``.
        - Assumes constant Archie parameters (``a, m, n``); overestimates
          hydrocarbon saturation in shaly sands or low-salinity formations.

    References:
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in
        Determining Some Reservoir Characteristics. Transactions of the AIME,
        146(1), 54-62.

    """
    is_scalar = all(np.ndim(x) == 0 for x in (rt, rw, phit, a, m, n))
    rt_a, rw_a, phit_a, a_a, m_a, n_a = np.broadcast_arrays(
        np.asarray(rt, dtype=float),
        np.asarray(rw, dtype=float),
        np.asarray(phit, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(m, dtype=float),
        np.asarray(n, dtype=float),
    )
    valid = _positive_finite_mask(rt_a, rw_a, phit_a, a_a, m_a, n_a)
    sw = np.full(rt_a.shape, np.nan, dtype=float)
    sw[valid] = np.power(
        (a_a[valid] / np.power(phit_a[valid], m_a[valid]))
        * (rw_a[valid] / rt_a[valid]),
        1.0 / n_a[valid],
    )
    if sw.size > 0 and np.isfinite(sw).any():
        logger.debug(
            f"Archie saturation range: {float(np.nanmin(sw)):.3f} - {float(np.nanmax(sw)):.3f}"
        )
    return float(sw.item()) if is_scalar else sw


def waxman_smits_saturation(
    rt, rw, phit, Qv=None, B=None, m=2, n=2, a=1.0, temp_c=None
):
    """Estimate water saturation using the Waxman-Smits model for shaly sands.

    The equation accounts for clay counter-ion conductivity:

    $$
    S_{wt}^{n} + R_w B Q_v S_{wt}^{n-1}
    = \\frac{a R_w}{\\phi_t^m R_t}
    $$

    Args:
        rt (np.ndarray or float): True resistivity of the formation [ohm.m].
        rw (np.ndarray or float): Formation water resistivity at formation temperature [ohm.m].
        phit (np.ndarray or float): Total porosity [fraction].
        Qv (np.ndarray or float, optional): Cation exchange capacity per unit pore volume [meq/cm³].
            If omitted, 0.3 meq/cm³ is used and a ``UserWarning`` is raised, because this is a
            strong assumption that should be replaced by a CEC-, Swb- or crossplot-derived Qv.
        B (np.ndarray or float, optional): Equivalent counter-ion conductance
            [(S/m)/(meq/cm³)]. If omitted and ``temp_c`` is given, B is computed with the
            temperature-dependent Juhasz (1981) correlation (`estimate_b_waxman_smits`). If both
            are omitted, the 25 °C Waxman-Smits (1968) form
            $B = 3.83\\left(1 - 0.83e^{-0.5/R_w}\\right)$ is used and a ``UserWarning`` is raised,
            since it underestimates B (by ~3x at 90 °C) when $R_w$ is at formation temperature.
        m (np.ndarray or float, optional): Cementation exponent (m*). Defaults to 2.0.
        n (np.ndarray or float, optional): Saturation exponent (n*). Defaults to 2.0.
        a (np.ndarray or float, optional): Tortuosity factor. Defaults to 1.0.
        temp_c (np.ndarray or float, optional): Formation temperature [degC], used only when
            ``B`` is omitted.

    Returns:
        np.ndarray or float: Total water saturation (fraction). Samples with non-finite or
        non-positive ``rt``, ``rw``, ``phit``, ``a``, ``m``, ``n`` (or non-finite Qv/B) return NaN.

    Assumptions:
        - Shaly sandstone formations with dispersed clay; ``phit`` in fraction
          (``v/v``), ``rt`` and ``rw`` in ``ohm.m``, ``qv`` in ``meq/cm³``,
          ``B`` in ``S·m²/meq`` at formation temperature.
        - Requires intrinsic clean-rock exponents (``m*``, ``n*``), not
          apparent Archie exponents inverted from a shaly water leg.

    References:
        Waxman, M.H. and Smits, L.J.M. (1968). Electrical Conductivities in Oil-Bearing Shaly Sands.
        Society of Petroleum Engineers Journal, 8(2), 107-122.

        Juhasz, I. (1981). Normalized Qv—The Key to Shaly Sand Evaluation Using the Waxman-Smits
        Equation in the Absence of Core Data. SPWLA 22nd Annual Logging Symposium.

        Ausburn, B.E. and Freedman, R. (1985). The Waxman-Smits Equation For Shaly Sands:
        I. Simple Methods Of Solution, II. Error Analysis. The Log Analyst, 26.
    """
    logger.debug("Calculating Waxman-Smits saturation")
    rw_in = np.asarray(rw, dtype=float)
    if B is None:
        if temp_c is not None:
            B = estimate_b_waxman_smits(np.asarray(temp_c, dtype=float), rw_in)
        else:
            warnings.warn(
                "waxman_smits_saturation: B not supplied and no temp_c given; using the 25 degC "
                "Waxman-Smits (1968) B, which underestimates B at reservoir temperature. "
                "Pass temp_c (Juhasz 1981) or an explicit B.",
                UserWarning,
                stacklevel=2,
            )
            B = (1.0 - 0.83 * np.exp(-0.5 / np.maximum(rw_in, 1e-6))) * 3.83
    if Qv is None:
        warnings.warn(
            "waxman_smits_saturation: Qv not supplied; using a default of 0.3 meq/cm3.",
            UserWarning,
            stacklevel=2,
        )
        Qv = 0.3

    is_scalar = all(np.ndim(x) == 0 for x in (rt, rw, phit, Qv, B, m, n, a))
    rt_a, rw_a, phit_a, qv_a, b_a, m_a, n_a, a_a = np.broadcast_arrays(
        np.asarray(rt, dtype=float),
        rw_in,
        np.asarray(phit, dtype=float),
        np.asarray(Qv, dtype=float),
        np.asarray(B, dtype=float),
        np.asarray(m, dtype=float),
        np.asarray(n, dtype=float),
        np.asarray(a, dtype=float),
    )

    valid_mask = (
        np.isfinite(rt_a)
        & (rt_a > 0.0)
        & np.isfinite(rw_a)
        & (rw_a > 0.0)
        & np.isfinite(phit_a)
        & (phit_a > 0.0)
        & np.isfinite(qv_a)
        & np.isfinite(b_a)
        & np.isfinite(m_a)
        & (m_a > 0.0)
        & np.isfinite(n_a)
        & (n_a > 0.0)
        & np.isfinite(a_a)
        & (a_a > 0.0)
    )

    swt_arr = np.full(rt_a.shape, np.nan, dtype=float)
    if np.any(valid_mask):
        rt_v = rt_a[valid_mask]
        rw_v = rw_a[valid_mask]
        phit_v = phit_a[valid_mask]
        qv_v = np.maximum(qv_a[valid_mask], 0.0)
        b_v = np.maximum(b_a[valid_mask], 0.0)
        m_v = m_a[valid_mask]
        n_v = n_a[valid_mask]
        a_v = a_a[valid_mask]

        rhs = a_v * np.power(phit_v, -m_v) * (rw_v / rt_v)
        bq_rw = rw_v * b_v * qv_v

        swt_v = np.empty_like(rhs, dtype=float)
        # Closed-form quadratic where n == 2
        is_quad = np.abs(n_v - 2.0) < 1e-12
        if np.any(is_quad):
            bq_q = bq_rw[is_quad]
            rhs_q = rhs[is_quad]
            disc = np.maximum(bq_q * bq_q + 4.0 * rhs_q, 0.0)
            swt_v[is_quad] = (2.0 * rhs_q) / (bq_q + np.sqrt(disc))

        is_gen = ~is_quad
        if np.any(is_gen):
            rhs_g = rhs[is_gen]
            bq_g = bq_rw[is_gen]
            n_g = n_v[is_gen]
            lo = np.zeros_like(rhs_g, dtype=float)
            hi = (
                np.maximum(1.0, np.power(np.maximum(rhs_g, 1e-12), 1.0 / n_g)) * 1.05
                + 0.05
            )
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                f_mid = np.power(mid, n_g) + bq_g * np.power(mid, n_g - 1.0) - rhs_g
                lo = np.where(f_mid < 0.0, mid, lo)
                hi = np.where(f_mid < 0.0, hi, mid)
            swt_v[is_gen] = 0.5 * (lo + hi)

        swt_arr[valid_mask] = swt_v

    if swt_arr.size > 0 and np.isfinite(swt_arr).any():
        logger.debug(
            f"Waxman-Smits saturation range: {float(np.nanmin(swt_arr)):.3f} - {float(np.nanmax(swt_arr)):.3f}"
        )
    return float(swt_arr.item()) if is_scalar else swt_arr


def normalized_waxman_smits_saturation(
    rt, rw, phit, vshale, phit_shale, rt_shale, a=1.0, m=2, n=2
):
    """Estimate water saturation using the normalized Waxman-Smits model (Juhasz, 1981).

    This is a variation of the Waxman-Smits model that uses normalized Qv (Qvn)
    and derives the excess shale conductivity term ``B * Qv_sh`` from shale properties.

    The shale conductivity term and saturation equation are

    $$
    B Q_{v,sh}
    = \\max\\!\\left(\\frac{a}{\\phi_{t,sh}^{m} R_{sh}} - \\frac{1}{R_w},\\ 0\\right)
    $$

    $$
    S_{wt}^{n} + R_w Q_{vn} B Q_{v,sh} S_{wt}^{n-1}
    = \\frac{a R_w}{\\phi_t^m R_t}
    $$

    Args:
        rt (np.ndarray or float): True resistivity of the formation [ohm.m].
        rw (np.ndarray or float): Formation water resistivity [ohm.m].
        phit (np.ndarray or float): Total porosity [fraction].
        vshale (np.ndarray or float): Bulk clay/shale volume [fraction].
        phit_shale (np.ndarray or float): Total porosity of the shale [fraction].
        rt_shale (np.ndarray or float): Resistivity of the shale [ohm.m].
        a (np.ndarray or float, optional): Tortuosity factor. Defaults to 1.0.
        m (np.ndarray or float, optional): Intrinsic cementation exponent (m*). Defaults to 2.0.
        n (np.ndarray or float, optional): Saturation exponent (n*). Defaults to 2.0.

    Returns:
        np.ndarray or float: Water saturation (fraction).

    Assumptions:
        - Juhasz normalized formulation for shaly sands using total porosity
          (``v/v``), resistivities in ``ohm.m``, and clay conductivity ratio
          referenced to adjacent pure wet shale.
        - Assumes intra-reservoir clay has the same CEC/bound-water ratio as
          the reference shale.

    References:
        Juhasz, I. (1981). Normalized Qv—The Key to Shaly Sand Evaluation Using the Waxman-Smits Equation
        in the Absence of Core Data. SPWLA 22nd Annual Logging Symposium.
    """
    logger.debug("Calculating Normalized Waxman-Smits saturation")
    is_scalar = all(
        np.ndim(x) == 0 for x in (rt, rw, phit, vshale, phit_shale, rt_shale, a, m, n)
    )
    rt_a, rw_a, phit_a, vsh_a, phit_sh_a, rsh_a, a_a, m_a, n_a = np.broadcast_arrays(
        np.asarray(rt, dtype=float),
        np.asarray(rw, dtype=float),
        np.asarray(phit, dtype=float),
        np.asarray(vshale, dtype=float),
        np.asarray(phit_shale, dtype=float),
        np.asarray(rt_shale, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(m, dtype=float),
        np.asarray(n, dtype=float),
    )

    valid_mask = (
        np.isfinite(rt_a)
        & (rt_a > 0.0)
        & np.isfinite(rw_a)
        & (rw_a > 0.0)
        & np.isfinite(phit_a)
        & (phit_a > 0.0)
        & np.isfinite(vsh_a)
        & np.isfinite(phit_sh_a)
        & (phit_sh_a > 0.0)
        & np.isfinite(rsh_a)
        & (rsh_a > 0.0)
        & np.isfinite(a_a)
        & (a_a > 0.0)
        & np.isfinite(m_a)
        & (m_a > 0.0)
        & np.isfinite(n_a)
        & (n_a > 0.0)
    )

    swt = np.full(rt_a.shape, np.nan, dtype=float)
    if np.any(valid_mask):
        rt_v = rt_a[valid_mask]
        rw_v = rw_a[valid_mask]
        phit_v = phit_a[valid_mask]
        vsh_v = vsh_a[valid_mask]
        phit_sh_v = np.clip(phit_sh_a[valid_mask], 1e-4, 1.0)
        rsh_v = np.maximum(rsh_a[valid_mask], 1e-4)
        a_v = np.maximum(a_a[valid_mask], 1e-4)
        m_v = m_a[valid_mask]
        n_v = n_a[valid_mask]

        qvn_v = np.clip(
            estimate_qvn(vclay=vsh_v, phit=phit_v, phit_clay=phit_sh_v), 0.0, 1.0
        )
        # Excess shale conductivity B * Qv_sh = (a / (phit_sh^m * Rsh)) - (1 / Rw), clamped >= 0
        b_qvs = np.maximum(
            (a_v * np.power(phit_sh_v, -m_v) / rsh_v) - (1.0 / rw_v), 0.0
        )
        # Multiply through by Rw: Swt^n + (Rw * Qvn * B_qvs) * Swt^(n-1) = a * Rw / (phit^m * Rt)
        rhs = a_v * np.power(phit_v, -m_v) * (rw_v / rt_v)
        bq_rw = rw_v * qvn_v * b_qvs

        swt_v = np.empty_like(rhs, dtype=float)
        is_quad = np.abs(n_v - 2.0) < 1e-12
        if np.any(is_quad):
            bq_q = bq_rw[is_quad]
            rhs_q = rhs[is_quad]
            disc = np.maximum(bq_q * bq_q + 4.0 * rhs_q, 0.0)
            swt_v[is_quad] = (2.0 * rhs_q) / (bq_q + np.sqrt(disc))

        is_gen = ~is_quad
        if np.any(is_gen):
            rhs_g = rhs[is_gen]
            bq_g = bq_rw[is_gen]
            n_g = n_v[is_gen]
            lo = np.zeros_like(rhs_g, dtype=float)
            hi = (
                np.maximum(1.0, np.power(np.maximum(rhs_g, 1e-12), 1.0 / n_g)) * 1.05
                + 0.05
            )
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                f_mid = np.power(mid, n_g) + bq_g * np.power(mid, n_g - 1.0) - rhs_g
                lo = np.where(f_mid < 0.0, mid, lo)
                hi = np.where(f_mid < 0.0, hi, mid)
            swt_v[is_gen] = 0.5 * (lo + hi)

        swt[valid_mask] = swt_v

    if swt.size > 0 and np.isfinite(swt).any():
        logger.debug(
            f"Normalized Waxman-Smits saturation range: {float(np.nanmin(swt)):.3f} - {float(np.nanmax(swt)):.3f}"
        )
    return float(swt.item()) if is_scalar else swt


def dual_water_saturation(rt, rw, phit, a, m, n, swb, rwb):
    """Estimate total water saturation using the Dual Water model (Clavier et al., 1984).

    Solves the Clavier-Coates-Dumanoir conductivity equation:

    $$
    \\frac{1}{R_t}
    = \\frac{\\phi_t^m S_{wt}^n}{a}
    \\left[
      \\frac{1}{R_w}
      + \\frac{S_{wb}}{S_{wt}}
        \\left(\\frac{1}{R_{wb}} - \\frac{1}{R_w}\\right)
    \\right]
    $$

    Uses the exact closed-form quadratic root when ``n == 2`` and a guaranteed-monotonic
    bracketed solver for general ``n > 0``. For noisy/high-Rt samples whose conductivity falls
    below the clay-bound water conductivity floor
    $\\phi_t^m S_{wb}^n/(aR_{wb})$ (i.e. $S_{wt}<S_{wb}$), the mixing relation continuously
    reduces to pure bound-water Archie,
    $S_{wt}=(aR_{wb}/(\\phi_t^mR_t))^{1/n}$,
    so conductivity remains strictly monotonic across all ``Rw, Rwb > 0`` (including high-salinity
    regimes where ``Rwb > Rw``).

    Args:
        rt (np.ndarray or float): True resistivity of the formation [ohm.m].
        rw (np.ndarray or float): Formation (free) water resistivity [ohm.m].
        phit (np.ndarray or float): Total porosity [fraction].
        a (np.ndarray or float): Tortuosity factor.
        m (np.ndarray or float): Intrinsic cementation exponent (m0).
        n (np.ndarray or float): Saturation exponent.
        swb (np.ndarray or float): Bound water saturation [fraction of total porosity].
        rwb (np.ndarray or float): Bound water resistivity [ohm.m].

    Returns:
        np.ndarray or float: Total water saturation (fraction).

    Assumptions:
        - Parallel conductivity of free water (``Rw``) and clay-bound water
          (``Rwb``) in total porosity ``phit`` (``v/v``); resistivities in ``ohm.m``.
        - Enforces ``Swt >= Swb`` physical bound when clays are present;
          requires consistent ``m0`` and ``Rwb`` calibration.

    References:
        Clavier, C., Coates, G., and Dumanoir, J. (1984). The Theoretical and Experimental
        Bases for the "Dual Water" Model for the Interpretation of Shaly Sands.
        Society of Petroleum Engineers Journal, 24(2), 153-168.
    """
    logger.debug("Calculating dual water saturation")
    is_scalar = all(np.ndim(x) == 0 for x in (rt, rw, phit, a, m, n, swb, rwb))
    rt_a, rw_a, phit_a, a_a, m_a, n_a, swb_a, rwb_a = np.broadcast_arrays(
        np.asarray(rt, dtype=float),
        np.asarray(rw, dtype=float),
        np.asarray(phit, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(m, dtype=float),
        np.asarray(n, dtype=float),
        np.asarray(swb, dtype=float),
        np.asarray(rwb, dtype=float),
    )

    valid_mask = (
        np.isfinite(rt_a)
        & (rt_a > 0.0)
        & np.isfinite(rw_a)
        & (rw_a > 0.0)
        & np.isfinite(phit_a)
        & (phit_a > 0.0)
        & np.isfinite(a_a)
        & (a_a > 0.0)
        & np.isfinite(m_a)
        & (m_a > 0.0)
        & np.isfinite(n_a)
        & (n_a > 0.0)
        & np.isfinite(swb_a)
        & np.isfinite(rwb_a)
        & (rwb_a > 0.0)
    )

    swt = np.full(rt_a.shape, np.nan, dtype=float)
    if np.any(valid_mask):
        rt_v = rt_a[valid_mask]
        rw_v = rw_a[valid_mask]
        phit_v = phit_a[valid_mask]
        a_v = a_a[valid_mask]
        m_v = m_a[valid_mask]
        n_v = n_a[valid_mask]
        swb_v = np.clip(swb_a[valid_mask], 0.0, 1.0)
        rwb_v = rwb_a[valid_mask]

        cw = 1.0 / rw_v
        cwb = 1.0 / rwb_v
        # rhs = Ct / (phit^m / a) = a / (phit^m * Rt)
        rhs = a_v / (np.power(phit_v, m_v) * rt_v)
        g_swb = cwb * np.power(swb_v, n_v)

        swt_v = np.empty_like(rhs, dtype=float)

        # Case 1: Below clay-bound water conductivity floor -> pure bound-water Archie
        below_floor = (swb_v > 0.0) & (rhs < g_swb)
        if np.any(below_floor):
            swt_v[below_floor] = np.power(
                rhs[below_floor] / cwb[below_floor], 1.0 / n_v[below_floor]
            )

        # Case 2: Standard Dual Water domain (Swt >= Swb)
        above_floor = ~below_floor
        if np.any(above_floor):
            is_quad = above_floor & (np.abs(n_v - 2.0) < 1e-12)
            if np.any(is_quad):
                cw_q = cw[is_quad]
                cwb_q = cwb[is_quad]
                swb_q = swb_v[is_quad]
                rhs_q = rhs[is_quad]
                bq = swb_q * (cwb_q - cw_q)
                disc = np.maximum(bq * bq + 4.0 * cw_q * rhs_q, 0.0)
                sqrt_disc = np.sqrt(disc)
                # Numerically stable positive root avoiding cancellation for both signs of bq
                swt_v[is_quad] = np.where(
                    bq > 0.0,
                    (2.0 * rhs_q) / (bq + sqrt_disc),
                    (-bq + sqrt_disc) / (2.0 * cw_q),
                )

            is_gen = above_floor & (~is_quad)
            if np.any(is_gen):
                cw_g = cw[is_gen]
                cwb_g = cwb[is_gen]
                swb_g = swb_v[is_gen]
                n_g = n_v[is_gen]
                rhs_g = rhs[is_gen]

                # Direct Archie when Swb == 0
                zero_swb = swb_g <= 0.0
                swt_g = np.empty_like(rhs_g, dtype=float)
                if np.any(zero_swb):
                    swt_g[zero_swb] = np.power(
                        rhs_g[zero_swb] / cw_g[zero_swb], 1.0 / n_g[zero_swb]
                    )
                nz = ~zero_swb
                if np.any(nz):
                    cw_nz = cw_g[nz]
                    cwb_nz = cwb_g[nz]
                    swb_nz = swb_g[nz]
                    n_nz = n_g[nz]
                    rhs_nz = rhs_g[nz]
                    diff_c = cwb_nz - cw_nz

                    lo = swb_nz.copy()
                    c_min = np.minimum(cw_nz, cwb_nz)
                    hi = (
                        np.maximum(lo, np.power(rhs_nz / c_min, 1.0 / n_nz))
                        * (1.0 + 1e-9)
                        + 1e-9
                    )
                    for _ in range(60):
                        mid = 0.5 * (lo + hi)
                        f_mid = (
                            cw_nz * np.power(mid, n_nz)
                            + swb_nz * diff_c * np.power(mid, n_nz - 1.0)
                            - rhs_nz
                        )
                        lo = np.where(f_mid < 0.0, mid, lo)
                        hi = np.where(f_mid < 0.0, hi, mid)
                    swt_g[nz] = 0.5 * (lo + hi)
                swt_v[is_gen] = swt_g

        swt[valid_mask] = swt_v

    if swt.size > 0:
        logger.debug(
            f"Dual water saturation range: {float(np.nanmin(swt)):.3f} - {float(np.nanmax(swt)):.3f}"
        )
    return float(swt.item()) if is_scalar else swt


def indonesian_saturation(rt, rw, phie, vsh, rsh, a, m, n):
    """Estimate water saturation using the Indonesian model (Poupon-Leveaux, 1971).

    This model is often used for shaly sands, particularly in formations with
    fresh water.

    The Poupon-Leveaux relation used here is

    $$
    \\frac{1}{\\sqrt{R_t}}
    = \\frac{V_{sh}^{1 - V_{sh}/2}}{\\sqrt{R_{sh}}}
    + \\sqrt{\\frac{\\phi_e^m}{a R_w}}\\,S_w^{n/2}
    $$

    The implementation solves this expression explicitly for $S_w$.

    Args:
        rt (np.ndarray or float): True resistivity of the formation [ohm.m].
        rw (np.ndarray or float): Formation water resistivity [ohm.m].
        phie (np.ndarray or float): Effective porosity [fraction].
        vsh (np.ndarray or float): Volume of shale [fraction].
        rsh (np.ndarray or float): Resistivity of shale [ohm.m].
        a (np.ndarray or float): Tortuosity factor.
        m (np.ndarray or float): Cementation exponent. Defaults to 2.0.
        n (np.ndarray or float): Saturation exponent.

    Returns:
        np.ndarray or float: Effective water saturation (fraction). Not clipped. Samples with
        non-finite or non-positive ``rt``, ``rw``, ``phie``, ``rsh``, ``a``, ``m``, ``n``, or a
        non-finite ``vsh``, return NaN.

    Assumptions:
        - Empirical shaly-sand model developed for fresh-to-brackish formation
          waters; uses effective porosity ``phie`` and shale volume ``vsh``
          (``v/v``), resistivities in ``ohm.m``.
        - Reduces to Archie as ``vsh -> 0``; empirically calibrated and less
          physically grounded than Waxman-Smits/Dual-Water in very shaly intervals.

    References:
        Poupon, A., and Leveaux, J. (1971). Evaluation of Water Saturation in Shaly Formations.
        The Log Analyst, 12(4).
    """
    logger.debug("Calculating Indonesian saturation")
    is_scalar = all(np.ndim(x) == 0 for x in (rt, rw, phie, vsh, rsh, a, m, n))
    rt_a, rw_a, phie_a, vsh_a, rsh_a, a_a, m_a, n_a = np.broadcast_arrays(
        np.asarray(rt, dtype=float),
        np.asarray(rw, dtype=float),
        np.asarray(phie, dtype=float),
        np.asarray(vsh, dtype=float),
        np.asarray(rsh, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(m, dtype=float),
        np.asarray(n, dtype=float),
    )
    valid = _positive_finite_mask(
        rt_a, rw_a, phie_a, rsh_a, a_a, m_a, n_a
    ) & np.isfinite(vsh_a)
    sw = np.full(rt_a.shape, np.nan, dtype=float)
    vsh_v = np.clip(vsh_a[valid], 0.0, 1.0)
    sw[valid] = np.power(
        np.power(1.0 / rt_a[valid], 0.5)
        / (
            np.power(vsh_v, 1.0 - 0.5 * vsh_v) / np.power(rsh_a[valid], 0.5)
            + np.power(
                np.power(phie_a[valid], m_a[valid]) / (a_a[valid] * rw_a[valid]), 0.5
            )
        ),
        2.0 / n_a[valid],
    )
    if sw.size > 0 and np.isfinite(sw).any():
        logger.debug(
            f"Indonesian saturation range: {float(np.nanmin(sw)):.3f} - {float(np.nanmax(sw)):.3f}"
        )
    return float(sw.item()) if is_scalar else sw


SIMANDOUX_VARIANTS = ("original", "bardon_pied", "modified")


def simandoux_saturation(rt, rw, phit, vsh, rsh, a, m, n=2.0, variant="original"):
    """Estimate effective water saturation with the Simandoux family of shaly-sand models.

    Variants (``variant``):

    * ``'original'`` (default) — Simandoux (1963). The shale term is independent of $S_w$:

      $$
      \\frac{1}{R_t}
      = \\frac{\\phi_e^m}{a R_w} S_w^n + \\frac{V_{sh}}{R_{sh}}
      $$

      Closed form: $S_w = [(1/R_t - V_{sh}/R_{sh}) a R_w / \\phi_e^m]^{1/n}$. Where the shale term
      alone carries at least the measured conductivity ($1/R_t \\leq V_{sh}/R_{sh}$) the model has no
      positive root and Sw is set to 0.0 (the model's lower bound). This over-correction for
      shale in resistive or very shaly intervals is the known limitation of the original form;
      the number of affected samples is logged.

    * ``'bardon_pied'`` — Bardon & Pied (1969). The shale term scales with $S_w$, which is the
      form commonly labelled "Simandoux" in commercial software:

      $$
      \\frac{1}{R_t}
      = \\frac{\\phi_e^m}{a R_w} S_w^n + \\frac{V_{sh}}{R_{sh}} S_w
      $$

    * ``'modified'`` — modified (total-shale) Simandoux, with the clean-sand term inflated by
      $1 / (1 - V_{sh})$:

      $$
      \\frac{1}{R_t}
      = \\frac{\\phi_e^m}{a R_w (1 - V_{sh})} S_w^n
      + \\frac{V_{sh}}{R_{sh}} S_w
      $$

    The $S_w$-dependent variants use the closed-form quadratic root where $n=2$ and a
    bracketed bisection solver otherwise.

    Args:
        rt (np.ndarray or float): True resistivity of the formation [ohm.m].
        rw (np.ndarray or float): Formation water resistivity [ohm.m].
        phit (np.ndarray or float): Porosity entering the clean-sand term $\\phi_t^m$ [fraction]. The
            Simandoux family is written for effective porosity, so pass PHIE and treat the result
            as effective water saturation (SWE).
        vsh (np.ndarray or float): Volume of shale [fraction].
        rsh (np.ndarray or float): Resistivity of shale [ohm.m].
        a (np.ndarray or float): Tortuosity factor.
        m (np.ndarray or float): Cementation exponent.
        n (np.ndarray or float, optional): Saturation exponent. Defaults to 2.0.
        variant (str, optional): ``'original'``, ``'bardon_pied'`` or ``'modified'``.
            Defaults to ``'original'``.

    Returns:
        np.ndarray or float: Water saturation (fraction) on the basis of the porosity supplied.
        Invalid samples (non-finite or non-positive rt, rw, phi, rsh, a, m, n; non-finite vsh;
        and $V_{sh}\\geq1$ for ``'modified'``) return NaN.

    Assumptions:
        - Empirical effective-porosity shaly-sand model (``phie``, ``vsh`` in
          fraction ``v/v``; ``rt``, ``rw``, ``rsh`` in ``ohm.m``).
        - Reduces to Archie as ``vsh -> 0``; valid primarily for dispersed/laminated
          clastics with representative wet-shale resistivity ``rsh``.

    References:
        Simandoux, P. (1963). Mesures diélectriques en milieu poreux, application à la mesure
        des saturations en eau: étude du comportement des massifs argileux. Revue de l'Institut
        Français du Pétrole, Supplementary Issue, 193-215.

        Bardon, C. and Pied, B. (1969). Formation Water Saturation in Shaly Sands.
        SPWLA 10th Annual Logging Symposium, Paper Z.

        Worthington, P.F. (1985). The Evolution of Shaly-Sand Concepts in Reservoir Evaluation.
        The Log Analyst, 26(1), 23-40.
    """
    variant_key = str(variant or "original").strip().lower()
    if variant_key not in SIMANDOUX_VARIANTS:
        raise ValueError(
            f"Unsupported Simandoux variant '{variant}'. Choose from {SIMANDOUX_VARIANTS}."
        )
    logger.debug(f"Calculating Simandoux saturation (variant={variant_key})")
    is_scalar = all(np.ndim(x) == 0 for x in (rt, rw, phit, vsh, rsh, a, m, n))
    rt_a, rw_a, phit_a, vsh_a, rsh_a, a_a, m_a, n_a = np.broadcast_arrays(
        np.asarray(rt, dtype=float),
        np.asarray(rw, dtype=float),
        np.asarray(phit, dtype=float),
        np.asarray(vsh, dtype=float),
        np.asarray(rsh, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(m, dtype=float),
        np.asarray(n, dtype=float),
    )

    valid_mask = (
        np.isfinite(rt_a)
        & (rt_a > 0.0)
        & np.isfinite(rw_a)
        & (rw_a > 0.0)
        & np.isfinite(phit_a)
        & (phit_a > 0.0)
        & np.isfinite(vsh_a)
        & np.isfinite(rsh_a)
        & (rsh_a > 0.0)
        & np.isfinite(a_a)
        & (a_a > 0.0)
        & np.isfinite(m_a)
        & (m_a > 0.0)
        & np.isfinite(n_a)
        & (n_a > 0.0)
    )
    if variant_key == "modified":
        valid_mask &= vsh_a < 1.0

    sw = np.full(rt_a.shape, np.nan, dtype=float)
    if np.any(valid_mask):
        rt_v = rt_a[valid_mask]
        rw_v = rw_a[valid_mask]
        phit_v = phit_a[valid_mask]
        vsh_v = np.clip(vsh_a[valid_mask], 0.0, 1.0)
        rsh_v = rsh_a[valid_mask]
        a_v = a_a[valid_mask]
        m_v = m_a[valid_mask]
        n_v = n_a[valid_mask]

        shale_factor = vsh_v / rsh_v
        phi_m = np.power(phit_v, m_v)
        c_sand = phi_m / (a_v * rw_v)
        if variant_key == "modified":
            c_sand = c_sand / (1.0 - vsh_v)
        ct = 1.0 / rt_v

        if variant_key == "original":
            # Shale conductivity is independent of Sw: Ct - Vsh/Rsh = c_sand * Sw^n
            sand_ct = ct - shale_factor
            no_root = sand_ct <= 0.0
            n_no_root = int(np.count_nonzero(no_root))
            if n_no_root:
                logger.warning(
                    f"Simandoux (original): {n_no_root} sample(s) have Vsh/Rsh >= 1/Rt "
                    "(shale term alone exceeds measured conductivity); Sw set to 0.0."
                )
            sw[valid_mask] = np.where(
                no_root,
                0.0,
                np.power(np.maximum(sand_ct, 0.0) / c_sand, 1.0 / n_v),
            )
            if sw.size > 0 and np.isfinite(sw).any():
                logger.debug(
                    f"Simandoux saturation range: {float(np.nanmin(sw)):.3f} - "
                    f"{float(np.nanmax(sw)):.3f}"
                )
            return float(sw.item()) if is_scalar else sw

        sw_v = np.empty_like(rt_v, dtype=float)
        is_quad = np.abs(n_v - 2.0) < 1e-12
        if np.any(is_quad):
            sf_q = shale_factor[is_quad]
            cs_q = c_sand[is_quad]
            ct_q = ct[is_quad]
            disc = np.maximum(sf_q * sf_q + 4.0 * cs_q * ct_q, 0.0)
            sw_v[is_quad] = (2.0 * ct_q) / (sf_q + np.sqrt(disc))

        is_gen = ~is_quad
        if np.any(is_gen):
            sf_g = shale_factor[is_gen]
            cs_g = c_sand[is_gen]
            ct_g = ct[is_gen]
            n_g = n_v[is_gen]
            lo = np.zeros_like(ct_g, dtype=float)
            hi = np.power(np.maximum(ct_g / cs_g, 1e-12), 1.0 / n_g) * 1.05 + 0.05
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                f_mid = cs_g * np.power(mid, n_g) + sf_g * mid - ct_g
                lo = np.where(f_mid < 0.0, mid, lo)
                hi = np.where(f_mid < 0.0, hi, mid)
            sw_v[is_gen] = 0.5 * (lo + hi)

        sw[valid_mask] = sw_v

    if sw.size > 0 and np.isfinite(sw).any():
        logger.debug(
            f"Simandoux saturation range: {float(np.nanmin(sw)):.3f} - {float(np.nanmax(sw)):.3f}"
        )
    return float(sw.item()) if is_scalar else sw


def swe_from_swt(swt, phit, phie, min_phie: float = 0.01):
    """Convert total water saturation to effective water saturation.

    Hydrocarbon pore volume is basis independent:

    $$
    \\phi_t (1 - S_{wt}) = \\phi_e (1 - S_{we})
    $$

    Therefore, $S_{we} = 1 - \\phi_t (1 - S_{wt}) / \\phi_e$, with
    $S_{wb} = 1 - \\phi_e / \\phi_t$ as the clay-bound water fraction of total porosity.

    Samples with effective porosity below ``min_phie`` (default ``0.01`` v/v = 1 p.u., below
    density/neutron log resolution where $\\phi_t/\\phi_e$ amplifies tiny $S_{wt}$ noise by
    >10x–1000x into spurious $S_{we}=0$ spikes) return ``1.0`` (no resolvable effective pore
    space). Samples where $S_{wt}<S_{wb}$ are clipped to 0. Any NaN input returns NaN.

    Args:
        swt (array-like): Total water saturation [fraction].
        phit (array-like): Total porosity [fraction].
        phie (array-like): Effective porosity [fraction].
        min_phie (float, optional): Minimum resolvable effective porosity [fraction] below which
            ``SWE`` defaults to ``1.0`` to avoid $1/\\phi_e$ singularity amplification. Defaults to ``0.01``.

    Returns:
        np.ndarray: Effective water saturation [fraction], clipped to 0-1.

    Assumptions:
        - Assumes clay-bound water occupies ``Swb = 1 - phie / phit`` and is
          100% water-saturated (Dual-Water / Juhasz identity).
        - ``swt``, ``phit``, and ``phie`` are in fraction (``v/v``); output is
          clipped to ``[0, 1]``.

    References:
        Clavier, C., Coates, G., and Dumanoir, J. (1984). Theoretical and
        Experimental Bases for the Dual-Water Model for Interpretation of Shaly
        Sands. Society of Petroleum Engineers Journal, 24(2), 153-168.
    """
    swt_a = np.asarray(swt, dtype=float)
    phit_a = np.asarray(phit, dtype=float)
    phie_a = np.asarray(phie, dtype=float)
    phi_floor = max(float(min_phie), 1e-6)
    valid = np.isfinite(swt_a) & np.isfinite(phit_a) & np.isfinite(phie_a)
    out = np.full(np.broadcast(swt_a, phit_a, phie_a).shape, np.nan, dtype=float)
    has_pore = valid & (phie_a >= phi_floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        swe = 1.0 - phit_a * (1.0 - swt_a) / phie_a
    out = np.where(has_pore, np.clip(swe, 0.0, 1.0), out)
    out = np.where(valid & ~has_pore, 1.0, out)
    return out


def swt_from_swe(swe, phit, phie):
    """Convert effective water saturation to total water saturation.

    Inverse of `swe_from_swt`:

    $$
    S_{wt}
    = 1 - \\frac{\\phi_e (1 - S_{we})}{\\phi_t}
    = S_{wb} + (1 - S_{wb}) S_{we}
    $$

    Samples with non-positive $\\phi_t$ return 1.0. $\\phi_e$ is capped at $\\phi_t$.
    Any NaN input returns NaN.

    Args:
        swe (array-like): Effective water saturation [fraction].
        phit (array-like): Total porosity [fraction].
        phie (array-like): Effective porosity [fraction].

    Returns:
        np.ndarray: Total water saturation [fraction], clipped to 0-1.

    Assumptions:
        - Inverse of ``swe_from_swt`` assuming ``Swb = 1 - phie / phit`` is
          100% water-saturated clay-bound water.
        - ``swe``, ``phit``, and ``phie`` are in fraction (``v/v``); output is
          clipped to ``[0, 1]``.

    References:
        Clavier, C., Coates, G., and Dumanoir, J. (1984). Theoretical and
        Experimental Bases for the Dual-Water Model for Interpretation of Shaly
        Sands. Society of Petroleum Engineers Journal, 24(2), 153-168.
    """
    swe_a = np.asarray(swe, dtype=float)
    phit_a = np.asarray(phit, dtype=float)
    phie_a = np.asarray(phie, dtype=float)
    valid = np.isfinite(swe_a) & np.isfinite(phit_a) & np.isfinite(phie_a)
    out = np.full(np.broadcast(swe_a, phit_a, phie_a).shape, np.nan, dtype=float)
    has_pore = valid & (phit_a > 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        swt = 1.0 - np.minimum(phie_a, phit_a) * (1.0 - swe_a) / phit_a
    out = np.where(has_pore, np.clip(swt, 0.0, 1.0), out)
    out = np.where(valid & ~has_pore, 1.0, out)
    return out


def enforce_swb_floor(swt, phit, phie, swb=None, min_phie: float = 0.01):
    """Enforce the physical clay-bound water floor $S_{wt} \\geq S_{wb}$ on total water saturation.

    In shaly-sand petrophysics (Dual Water / Waxman-Smits), hydrocarbons cannot displace
    immobile clay-bound water ($\\mathrm{CBW} = \\phi_t - \\phi_e$). On the total-porosity basis,
    physical consistency with the effective pore system requires

    $$
    S_{wt} \\geq S_{wb} = 1 - \\frac{\\phi_e}{\\phi_t}
    $$

    Equivalently, $S_{we} \\geq 0$ and hydrocarbon pore volume is conserved across bases:
    $\\phi_t (1 - S_{wt}) = \\phi_e (1 - S_{we})$. Samples below ``min_phie`` (default ``0.01`` v/v,
    matching ``swe_from_swt``) have no resolvable effective pore space ($S_{wb}=1$) and
    floor at $S_{wt}=1$.

    Args:
        swt (array-like): Total water saturation [fraction].
        phit (array-like): Total porosity [fraction].
        phie (array-like): Effective porosity [fraction].
        swb (array-like, optional): Explicit bound-water saturation [fraction]. When omitted,
            derived directly from $1-\\min(\\phi_e,\\phi_t)/\\phi_t$ so basis conservation holds.
        min_phie (float, optional): Minimum resolvable effective porosity [fraction]. Defaults to ``0.01``.

    Returns:
        np.ndarray: Physically floored total water saturation [fraction], preserving NaNs.

    Assumptions:
        - Enforces the physical Dual-Water lower bound ``Swt >= Swb`` where
          clay-bound water cannot be displaced by hydrocarbons at reservoir
          capillary pressures.
        - Inputs and outputs are in fraction (``v/v``); ``NaN`` values are preserved.

    References:
        Clavier, C., Coates, G., and Dumanoir, J. (1984). Theoretical and
        Experimental Bases for the Dual-Water Model for Interpretation of Shaly
        Sands. Society of Petroleum Engineers Journal, 24(2), 153-168.
    """
    swt_a = np.asarray(swt, dtype=float)
    phit_a = np.asarray(phit, dtype=float)
    phie_a = np.asarray(phie, dtype=float)
    phi_floor = max(float(min_phie), 1e-6)
    out = swt_a.copy()

    if swb is not None:
        swb_a = np.clip(np.asarray(swb, dtype=float), 0.0, 1.0)
        valid = np.isfinite(swt_a) & np.isfinite(swb_a)
        out = np.where(valid, np.clip(np.maximum(swt_a, swb_a), 0.0, 1.0), out)
        return out

    valid = np.isfinite(swt_a) & np.isfinite(phit_a) & np.isfinite(phie_a)
    has_phit = valid & (phit_a > 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        phie_capped = np.clip(phie_a, 0.0, np.maximum(phit_a, 0.0))
        swb_calc = np.where(
            has_phit, np.clip(1.0 - phie_capped / phit_a, 0.0, 1.0), 1.0
        )
    # Below resolvable effective pore space (PHIE < min_phie): SWB = 1.0 -> SWT = 1.0, SWE = 1.0
    swb_calc = np.where(valid & (phie_a < phi_floor), 1.0, swb_calc)
    out = np.where(valid, np.clip(np.maximum(swt_a, swb_calc), 0.0, 1.0), out)
    return out


def connectivity_saturation(rt, rw, phit, mu=2, chi_w=0):
    """Estimate water saturation using the Connectivity Equation (Montaron, 2009).

    The implementation uses

    $$
    S_w
    = \\frac{\\left[R_w (1 + \\chi_w)^\\mu / R_t\\right]^{1/\\mu} + \\chi_w}
    {\\phi_t}
    $$

    where $\\chi_w$ is the water-connectivity correction and $\\mu$ is the conductivity exponent.

    Args:
        rt (np.ndarray or float): True resistivity of the formation [ohm.m].
        rw (np.ndarray or float): Formation water resistivity [ohm.m].
        phit (np.ndarray or float): Total porosity [fraction].
        mu (float, optional): Conductivity exponent, typically 1.6-2.0. Defaults to 2.0.
        chi_w (float, optional): Water connectivity correction index, typically -0.02 to 0.02.
                                 Defaults to 0.

    Returns:
        np.ndarray or float: Water saturation (fraction).

    Assumptions:
        - Percolation/connectivity conductivity formulation using total porosity
          (``v/v``) and resistivities in ``ohm.m``.
        - Assumes calibrated percolation exponent ``mu`` and critical porosity
          threshold for the target pore system.

    References:
        Montaron, B. (2009). The Connectivity Equation: A New Formation Evaluation Concept.
        SPWLA 50th Annual Logging Symposium.
    """
    logger.debug("Calculating connectivity saturation")

    rw_prime = rw * (1 + chi_w) ** mu
    sw = ((rw_prime / rt) ** (1 / mu) + chi_w) / phit
    logger.debug(f"Connectivity saturation range: {sw.min():.3f} - {sw.max():.3f}")
    return sw


def estimate_swb(phit, vsh, nphi_sh):
    """Estimate bound water saturation based on dual water model.

    Uses the volumetric shale-mixing estimate

    $$
    S_{wb} = \\operatorname{clip}\\!\\left(
      \\frac{V_{sh}\\,\\phi_{t,sh}}{\\phi_t}, 0, 1
    \\right)
    $$

    This is a geometric bound-water estimate, not the Dual-Water conductivity equation. The
    function returns ``1.0`` where $\\phi_t\\leq0$ and ``NaN`` where inputs are non-finite.

    Args:
        phit (np.ndarray or float): Total porosity in fraction.
        vsh (np.ndarray or float): Volume of shale in fraction.
        nphi_sh (np.ndarray or float): Shale porosity (PHIT_SH or NPHI_SH) in a 100% shale interval [fraction].

    Returns:
        np.ndarray or float: Bound water saturation [0-1].

    Assumptions:
        - Dual-Water definition ``Swb = Vclay * phit_sh / phit`` (all in bulk
          fraction ``v/v``), clipped to ``[0, 1]``.
        - Valid when shale porosity ``phit_sh`` represents the clay-bound water
          fraction of the intra-reservoir clay minerals.

    References:
        Clavier, C., Coates, G., and Dumanoir, J. (1984). Theoretical and
        Experimental Bases for the Dual-Water Model for Interpretation of Shaly
        Sands. Society of Petroleum Engineers Journal, 24(2), 153-168.
    """
    is_scalar = all(np.ndim(x) == 0 for x in (phit, vsh, nphi_sh))
    phit_a, vsh_a, nphi_a = np.broadcast_arrays(
        np.asarray(phit, dtype=float),
        np.asarray(vsh, dtype=float),
        np.asarray(nphi_sh, dtype=float),
    )
    finite = np.isfinite(phit_a) & np.isfinite(vsh_a) & np.isfinite(nphi_a)
    has_pore = finite & (phit_a > 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.clip(vsh_a, 0.0, 1.0) * np.clip(nphi_a, 0.0, 1.0) / phit_a
    swb = np.full(phit_a.shape, np.nan, dtype=float)
    swb = np.where(has_pore, np.clip(raw, 0.0, 1.0), swb)
    swb = np.where(finite & ~has_pore, 1.0, swb)
    return float(swb.item()) if is_scalar else swb


def estimate_rwb(
    method: str = "shale",
    phit_sh=None,
    rsh=2.0,
    a=1.0,
    m=2.0,
    temp_c=None,
    rwb_ref: float = 0.146,
    temp_ref: float = 25.0,
):
    """Estimate Dual-Water clay-bound water resistivity Rwb [ohm.m].

    Supports physically grounded estimation modes:
      * ``'shale'`` / ``'shale_trend'``: Pure-shale calibration
        $R_{wb} = \\phi_{t,sh}^{m} R_{sh} / a$,
        ensuring a 100% water-bearing pure shale
        ($S_{wb}=1$, $\\phi_t=\\phi_{t,sh}$, $R_t=R_{sh}$) yields $S_{wt}=1$.
        Pass a depth-varying ``rsh`` array (e.g. from ``estimate_shale_resistivity``)
        alongside depth-varying ``phit_sh`` so compaction trends stay self-consistent.
      * ``'clavier_temp'``: Clavier, Coates & Dumanoir (1984) bound-water resistivity shifted
        to formation temperature via Arps' relation
        $R_{wb}(T) = R_{wb,ref} (T_{ref} + 21.5) / (T + 21.5)$, where $R_{wb,ref} \\approx 0.146$ ohm.m
        at 25 degC (from $v_Q=0.30$ cm$^3$/meq and $\\beta_{25}=2.05$ S·m$^2$/meq).

    Args:
        method (str, optional): ``'shale'``, ``'shale_trend'``, or ``'clavier_temp'``. Defaults to ``'shale'``.
        phit_sh (np.ndarray or float, optional): Shale total porosity [fraction] for ``'shale'`` mode.
        rsh (np.ndarray or float, optional): Pure shale resistivity [ohm.m] for ``'shale'`` mode.
        a (np.ndarray or float, optional): Tortuosity factor. Defaults to 1.0.
        m (np.ndarray or float, optional): Intrinsic cementation exponent (m0). Defaults to 2.0.
        temp_c (np.ndarray or float, optional): Formation temperature [degC] for ``'clavier_temp'`` mode.
        rwb_ref (float, optional): Reference bound-water resistivity at ``temp_ref`` [ohm.m]. Defaults to 0.146.
        temp_ref (float, optional): Reference temperature [degC]. Defaults to 25.0.

    Returns:
        np.ndarray or float: Bound-water resistivity Rwb [ohm.m], clipped to ``[1e-4, 100.0]``.

    Assumptions:
        - Infers Dual-Water clay-bound water resistivity ``Rwb`` (``ohm.m``) from
          pure wet shale resistivity and shale porosity (``v/v``).
        - Assumes shales are 100% water-saturated and free of kerogen or
          resistive siltstone laminations.

    References:
        Clavier, C., Coates, G., and Dumanoir, J. (1984). The Theoretical and Experimental
        Bases for the "Dual Water" Model for the Interpretation of Shaly Sands.
        Society of Petroleum Engineers Journal, 24(2), 153-168.
        Arps, J.J. (1953). The effect of temperature on the density and electrical resistivity
        of sodium chloride solutions. Transactions of the AIME, 198, 327-330.
    """
    meth = str(method or "shale").strip().lower()
    if meth in ("clavier_temp", "temp", "temperature", "clavier"):
        t_in = temp_ref if temp_c is None else temp_c
        is_scalar = np.ndim(t_in) == 0
        t_arr = np.asarray(t_in, dtype=float)
        t_safe = np.where(np.isfinite(t_arr), np.clip(t_arr, 2.0, 250.0), temp_ref)
        rwb = float(max(rwb_ref, 1e-4)) * (float(temp_ref) + 21.5) / (t_safe + 21.5)
        rwb = np.clip(rwb, 1e-4, 100.0)
        return float(rwb.item()) if is_scalar else rwb

    # Default: pure-shale calibration Rwb = phit_sh^m * Rsh / a
    phi_in = 0.15 if phit_sh is None else phit_sh
    is_scalar = all(np.ndim(x) == 0 for x in (phi_in, rsh, a, m))
    phi_a, rsh_a, a_a, m_a = np.broadcast_arrays(
        np.asarray(phi_in, dtype=float),
        np.asarray(rsh, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(m, dtype=float),
    )
    phi_safe = np.where(
        np.isfinite(phi_a) & (phi_a > 1e-3), np.clip(phi_a, 1e-3, 1.0), 0.15
    )
    rsh_safe = np.where(np.isfinite(rsh_a) & (rsh_a > 1e-4), rsh_a, 2.0)
    a_safe = np.where(np.isfinite(a_a) & (a_a > 1e-4), a_a, 1.0)
    m_safe = np.where(np.isfinite(m_a) & (m_a > 0.1), np.clip(m_a, 0.5, 4.0), 2.0)
    rwb = np.clip((np.power(phi_safe, m_safe) * rsh_safe) / a_safe, 1e-4, 100.0)
    return float(rwb.item()) if is_scalar else rwb


def estimate_chi_w(s_cw, phit, sigma_cw, sigma_w, mu=2):
    """Estimate the water-connectivity correction index from Montaron's model (2009).

    Inverting the Connectivity Equation gives

    $$
    \\chi_w
    = -S_{cw}\\,\\phi_t
      \\left[
        \\left(\\frac{\\sigma_{cw}}{\\sigma_w}\\right)^{1/\\mu} - 1
      \\right]
    $$

    Args:
        s_cw (np.ndarray or float): Water saturation, ranges from 0 to 1.
        phit (np.ndarray or float): Total porosity.
        sigma_cw (np.ndarray or float): Conductivity of clay water, ranges from 0 to 1.
        sigma_w (np.ndarray or float): Water conductivity, ranges from 0 to 1.
        mu (float, optional): Conductivity exponent, ranges from 1.6 to 2.0. Defaults to 2.0.

    Returns:
        np.ndarray or float: Water connectivity correction index.

    Assumptions:
        - Water-connectivity correction index from Montaron (2009); inputs are
          dimensionless saturations/porosities (``v/v``) and resistivities in ``ohm.m``.
        - Valid within calibrated water-wet to mixed-wet connectivity regimes.

    References:
        Montaron, B. (2009). The Connectivity Equation: A New Formation Evaluation Concept.
        SPWLA 50th Annual Logging Symposium.
    """
    logger.debug("Calculating water connectivity correction index")
    chi_w = -s_cw * phit * ((sigma_cw / sigma_w) ** (1 / mu) - 1)
    logger.debug(
        f"Water connectivity correction index range: {chi_w.min():.3f} - {chi_w.max():.3f}"
    )
    return chi_w


LEGACY_GEOTHERMAL_DEFAULTS = {
    # (surface temperature, gradient) used by the legacy `estimate_temperature_gradient`
    "metric": (32.0, 25.0),  # degC, degC/km
    "imperial": (90.0, 15.0),  # degF, degF/1000 ft
}


def estimate_temperature_gradient(tvd, unit="metric"):
    """Estimate formation temperature [degC] from fixed legacy geothermal defaults.

    .. deprecated::
        The name is misleading: this returns a formation *temperature*, not a gradient, and the
        surface temperature and gradient are hard-coded. Use `formation_temperature_c`, which
        takes the surface temperature and gradient explicitly.

    Defaults (``LEGACY_GEOTHERMAL_DEFAULTS``):

    * ``'metric'``: 32 degC at surface + 25 degC/km, ``tvd`` in metres.
    * ``'imperial'``: 90 degF at surface + 15 degF/1000 ft, ``tvd`` in feet.

    Args:
        tvd (np.ndarray or float): True vertical depth, metres for ``'metric'`` and feet for
            ``'imperial'``.
        unit (str, optional): ``'metric'`` or ``'imperial'``. Defaults to ``'metric'``.

    Returns:
        np.ndarray or float: Formation temperature in degrees Celsius (always), clamped to
        5-250 degC.

    Assumptions:
        - Linear conductive geothermal profile with fixed legacy surface
          temperature and gradient defaults; clamped to ``[5, 250] degC``.
        - Prefer ``formation_temperature_c`` when explicit surface temperature
          and gradient are available.

    References:
        Asquith, G. and Krygowski, D. (2004). Basic Well Log Analysis, 2nd ed.,
        AAPG Methods in Exploration 16, Ch. 2.
    """
    if unit not in LEGACY_GEOTHERMAL_DEFAULTS:
        raise ValueError("Please choose from 'metric' or 'imperial' units.")
    warnings.warn(
        "estimate_temperature_gradient is deprecated; use formation_temperature_c with an "
        "explicit surface temperature and gradient.",
        DeprecationWarning,
        stacklevel=2,
    )
    surface, gradient = LEGACY_GEOTHERMAL_DEFAULTS[unit]
    tvd_arr = np.asarray(tvd, dtype=float)
    tvd_m = tvd_arr / 3.28084 if unit == "imperial" else tvd_arr
    temp = formation_temperature_c(
        tvd_m, surface_temp=surface, gradient=gradient, meas_system=unit
    )
    logger.debug(
        f"Temperature range: {float(np.nanmin(temp)):.1f} - {float(np.nanmax(temp)):.1f} °C"
    )
    return temp


def formation_temperature_c(
    tvd,
    surface_temp=25.0,
    gradient=30.0,
    meas_system="metric",
    t_min=5.0,
    t_max=250.0,
):
    """Formation temperature (degC) from a linear geothermal gradient.

    Parameterised version of `estimate_temperature_gradient`. The result is
    always in degrees Celsius, clamped to ``[t_min, t_max]``.

    The metric form is

    $$
    T(z) = T_s + G_T\\,\\frac{z}{1000}
    $$

    where $G_T$ is in degC/km and $z$ is in metres. The imperial branch converts
    the linear degF/1000 ft result to degC before applying the same output clamp.

    Args:
        tvd (np.ndarray or float): True vertical depth in metres.
        surface_temp (float, optional): Surface temperature. degC for ``'metric'``,
            degF for ``'imperial'``. Defaults to 25.0.
        gradient (float, optional): Geothermal gradient. degC/km for ``'metric'``,
            degF/1000 ft for ``'imperial'``. Defaults to 30.0.
        meas_system (str, optional): ``'metric'`` or ``'imperial'``.
        t_min (float, optional): Lower clamp in degC. Defaults to 5.0.
        t_max (float, optional): Upper clamp in degC. Defaults to 250.0.

    Returns:
        np.ndarray or float: Formation temperature in degC.

    Assumptions:
        - Steady-state linear geothermal gradient from surface (or seabed
          mudline offshore) temperature; depth and gradient must use consistent
          units (``m``/``degC/km`` or ``ft``/``degF/100ft``).

    References:
        Asquith, G. and Krygowski, D. (2004). Basic Well Log Analysis, 2nd ed.,
        AAPG Methods in Exploration 16, Ch. 2.
    """
    if meas_system not in ("metric", "imperial"):
        raise ValueError("meas_system must be 'metric' or 'imperial'.")
    tvd_arr = np.asarray(tvd, dtype=float)
    surface_temp = 25.0 if not np.isfinite(surface_temp) else float(surface_temp)
    gradient = 30.0 if not np.isfinite(gradient) else float(gradient)
    if meas_system == "imperial":
        temp_f = surface_temp + gradient * (tvd_arr * 3.28084 / 1000.0)
        temp_c = (temp_f - 32.0) * 5.0 / 9.0
    else:
        temp_c = surface_temp + gradient * (tvd_arr / 1000.0)
    temp_c = np.clip(temp_c, t_min, t_max)
    return float(temp_c) if temp_c.ndim == 0 else temp_c


def estimate_rw_at_depth(
    tvd,
    water_salinity=35000.0,
    surface_temp=25.0,
    gradient=30.0,
    meas_system="metric",
    min_salinity=100.0,
):
    """Rw (ohm.m) at depth from salinity and a linear geothermal gradient.

    Combines `formation_temperature_c` and
    `estimate_rw_temperature_salinity`, with a salinity floor so that
    fresh-water inputs cannot blow Rw up. Mirrors the frontend ``getRwAtDepth``.

    In sequence, $T(z)$ is calculated from the geothermal gradient and
    $R_w(z) = f(T(z), S_{NaCl})$ from the temperature/salinity correlation below.

    Args:
        tvd (np.ndarray or float): True vertical depth in metres.
        water_salinity (float, optional): NaCl salinity in ppm. Non-finite values
            fall back to 35000. Defaults to 35000.
        surface_temp (float, optional): Surface/seabed reference temperature, degC for
            ``'metric'`` and degF for ``'imperial'``. Defaults to 25.0.
        gradient (float, optional): Geothermal gradient, degC/km for ``'metric'`` and
            degF/1000 ft for ``'imperial'``. Defaults to 30.0.
        meas_system (str, optional): Measurement system (`'metric'` or `'imperial'`). Defaults to `'metric'`.
        min_salinity (float, optional): Salinity floor in ppm. Defaults to 100.

    Returns:
        np.ndarray or float: Rw in ohm.m.

    Assumptions:
        - Combines a linear geothermal temperature profile with the Arps (1953)
          / Bateman & Konen (1977) NaCl-equivalent brine resistivity correlation.
        - Valid for aqueous NaCl-equivalent brines below halite saturation;
          salinity in ``ppm`` by weight, output ``Rw`` in ``ohm.m``.

    References:
        Arps, J.J. (1953). The Effect of Temperature on the Density and
        Electrical Resistivity of Sodium Chloride Solutions. Transactions of
        the AIME, 198, 327-330.
        Bateman, R.M. and Konen, C.E. (1977). The Log Analyst and the
        Programmable Pocket Calculator. The Log Analyst, 18(5).
    """
    sal = 35000.0 if not np.isfinite(water_salinity) else float(water_salinity)
    sal = max(sal, float(min_salinity))
    temp_c = formation_temperature_c(tvd, surface_temp, gradient, meas_system)
    return estimate_rw_temperature_salinity(np.asarray(temp_c, dtype=float), sal)


def estimate_b_waxman_smits(T, rw):
    """Estimate the B parameter (equivalent conductance) for the Waxman-Smits model.

    This function uses the empirical relationship proposed by Juhasz (1981) which
    relates B to formation temperature and water resistivity, clamped to be
    non-negative (preventing unphysical negative conductance below ~5.8 °C).

    $$
    B(T,R_w)
    = \\frac{\\max\\!\\left(-1.28 + 0.225T - 0.0004059T^2,\\ 0\\right)}
    {1 + (0.045T - 0.27)R_w^{1.23}}
    $$

    Args:
        T (np.ndarray or float): Formation temperature in degrees Celsius.
        rw (np.ndarray or float): Formation water resistivity [ohm.m].

    Returns:
        np.ndarray or float: The B parameter for the Waxman-Smits equation
        [(S/m)/(meq/cm³)], i.e. Rw [ohm.m] * B * Qv [meq/cm³] is dimensionless.

    Assumptions:
        - Equivalent clay counterion conductance ``B`` in ``S·m²/meq`` as a
          function of formation water resistivity ``Rw`` (``ohm.m``) and
          temperature (``degC``).
        - Valid for aqueous NaCl-equivalent brines below halite saturation.

    References:
        Juhasz, I. (1981). Normalized Qv—The Key to Shaly Sand Evaluation Using the Waxman-Smits Equation
        in the Absence of Core Data. SPWLA 22nd Annual Logging Symposium.
    """
    logger.debug("Estimating B parameter for Waxman-Smits (Juhasz 1981)")
    is_scalar = np.isscalar(T) and np.isscalar(rw)
    t_arr = np.asarray(T, dtype=float)
    rw_arr = np.maximum(np.asarray(rw, dtype=float), 1e-6)
    num = np.maximum(-1.28 + 0.225 * t_arr - 0.0004059 * t_arr**2, 0.0)
    denom = np.maximum(1.0 + (0.045 * t_arr - 0.27) * np.power(rw_arr, 1.23), 1e-6)
    B = num / denom
    if B.size > 0 and np.any(np.isfinite(B)):
        logger.debug(
            f"B parameter range: {float(np.nanmin(B)):.3f} - {float(np.nanmax(B)):.3f}"
        )
    return float(B.item()) if is_scalar else B


def estimate_rw_temperature_salinity(temp_formation, water_salinity):
    """Estimate formation water resistivity (Rw) from temperature and NaCl-equivalent salinity.

    Uses the Schlumberger Chart Gen-9 / Bateman & Konen (1977) correlation at 75 degF
    followed by the Arps temperature shift:

    $$
    R_{w,75^\\circ F}
    = 0.0123 + \\frac{3647.5}{S_{NaCl}^{0.955}},
    \\qquad
    R_w(T_F)
    = R_{w,75^\\circ F}\\,
      \\frac{75 + 6.77}{T_F + 6.77}
    $$

    Args:
        temp_formation (np.ndarray or float): Formation temperature [degrees Celsius].
        water_salinity (np.ndarray or float): NaCl-equivalent water salinity [ppm wt].

    Returns:
        np.ndarray or float: Estimated formation water resistivity [ohm.m].

    Assumptions:
        - Aqueous NaCl-equivalent brine below halite saturation; salinity in
          ``ppm`` by weight, temperature in ``degC``, output ``Rw`` in ``ohm.m``.
        - Multi-valent ions are assumed equivalent to NaCl conductivity.

    References:
        Schlumberger. Log Interpretation Charts, Chart Gen-9.
        Bateman, R.M., and Konen, C.E. (1977). The log analyst and the programmable pocket
        calculator. The Log Analyst, 18(5).
        Arps, J.J. (1953). The effect of temperature on the density and electrical resistivity
        of sodium chloride solutions. Transactions of the AIME, 198, 327-330.
    """
    logger.debug(
        "Estimating Rw from temperature and salinity (Bateman-Konen Gen-9 + Arps)"
    )
    is_scalar = np.isscalar(temp_formation) and np.isscalar(water_salinity)
    temp_c = np.asarray(temp_formation, dtype=float)
    sal = np.maximum(np.asarray(water_salinity, dtype=float), 100.0)
    temp_f = np.maximum(temp_c * 9.0 / 5.0 + 32.0, 40.0)
    rw_75 = 0.0123 + 3647.5 / np.power(sal, 0.955)
    rw = rw_75 * (75.0 + 6.77) / (temp_f + 6.77)
    if rw.size > 0 and np.any(np.isfinite(rw)):
        logger.debug(
            f"Formation water resistivity range: {float(np.nanmin(rw)):.4f} - {float(np.nanmax(rw)):.4f} ohm.m"
        )
    return float(rw.item()) if is_scalar else rw


def salinity_from_rw(rw, temp_c=25.0):
    """Invert formation water resistivity Rw at temp_c to NaCl-equivalent salinity [ppm wt].

    Exact inverse of `estimate_rw_temperature_salinity` (Schlumberger Gen-9 / Bateman-Konen 1977 + Arps).

    After shifting $R_w(T)$ to 75 degF with the Arps relation, the inverse is

    $$
    S_{NaCl}
    = \\left(
      \\frac{3647.5}{R_{w,75^\\circ F} - 0.0123}
    \\right)^{1/0.955}
    $$

    and is capped at the halite-saturation limit when the shifted resistivity is
    at or below $0.0123$ ohm.m.

    Args:
        rw (np.ndarray or float): Formation water resistivity [ohm.m] at ``temp_c``.
        temp_c (np.ndarray or float, optional): Measurement temperature [degC]. Defaults to 25.0.

    Returns:
        np.ndarray or float: Equivalent NaCl salinity [ppm wt], clipped to [0, 350000].

    Assumptions:
        - Inverse of the Arps / Bateman-Konen correlation for aqueous
          NaCl-equivalent brine below halite saturation; ``rw`` in ``ohm.m``,
          ``temp_c`` in ``degC``, output in ``ppm``.

    References:
        Schlumberger. Log Interpretation Charts, Chart Gen-9.
        Bateman, R.M., and Konen, C.E. (1977). The log analyst and the programmable pocket
        calculator. The Log Analyst, 18(5).
        Arps, J.J. (1953). The effect of temperature on the density and electrical resistivity
        of sodium chloride solutions. Transactions of the AIME, 198, 327-330.
    """
    is_scalar = np.isscalar(rw) and np.isscalar(temp_c)
    rw_arr = np.asarray(rw, dtype=float)
    t_arr = np.asarray(temp_c, dtype=float)
    temp_f = np.maximum(t_arr * 9.0 / 5.0 + 32.0, 40.0)
    rw_75 = rw_arr * (temp_f + 6.77) / (75.0 + 6.77)
    valid = np.isfinite(rw_arr) & (rw_arr > 0.0) & np.isfinite(t_arr)
    sal = np.full(np.broadcast_shapes(rw_arr.shape, t_arr.shape), np.nan, dtype=float)
    sat_mask = valid & (rw_75 <= 0.0123)
    sal = np.where(sat_mask, 350_000.0, sal)
    inv_mask = valid & (rw_75 > 0.0123)
    denom = np.where(inv_mask, rw_75 - 0.0123, 1.0)
    sal_calc = np.power(3647.5 / denom, 1.0 / 0.955)
    sal = np.where(inv_mask, np.clip(sal_calc, 0.0, 350_000.0), sal)
    return float(sal.item()) if is_scalar else sal


def estimate_rwa(rt, phit, a=1.0, m=2.0):
    """Estimate apparent formation water resistivity $R_{wa}$.

    In clean, 100% water-bearing intervals Rwa equals true Rw(z). Comparing Rwa against
    the salinity-derived Rw(z) curve provides direct QC for salinity assumptions,
    fresh-water flushing, waterflood breakthrough, and hydrocarbon-bearing zones.

    From Archie formation factor $F = a/\\phi_t^m$,

    $$
    R_{wa} = \\frac{R_t\\,\\phi_t^m}{a}
    $$

    Args:
        rt (np.ndarray or float): True formation resistivity [ohm.m].
        phit (np.ndarray or float): Total (or effective) porosity [fraction].
        a (np.ndarray or float, optional): Tortuosity factor. Defaults to 1.0.
        m (np.ndarray or float, optional): Cementation exponent. Defaults to 2.0.

    Returns:
        np.ndarray or float: Apparent formation water resistivity Rwa [ohm.m].

    Assumptions:
        - Clean, water-saturated Archie formation (``Rwa = Rt * phit^m / a``);
          ``rt`` in ``ohm.m``, ``phit`` in fraction (``v/v``).
        - Equals true ``Rw`` only in 100% wet, clean rock; hydrocarbons or
          excess clay conductivity distort ``Rwa``.

    References:
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in Determining Some
        Reservoir Characteristics. Transactions of the AIME, 146(1), 54-62.
    """
    is_scalar = all(np.isscalar(x) for x in (rt, phit, a, m))
    rt_a, phi_a, a_a, m_a = np.broadcast_arrays(
        np.asarray(rt, dtype=float),
        np.asarray(phit, dtype=float),
        np.asarray(a, dtype=float),
        np.asarray(m, dtype=float),
    )
    valid = (
        np.isfinite(rt_a)
        & (rt_a > 0.0)
        & np.isfinite(phi_a)
        & (phi_a > 1e-4)
        & np.isfinite(a_a)
        & (a_a > 1e-4)
        & np.isfinite(m_a)
    )
    rwa = np.full(rt_a.shape, np.nan, dtype=float)
    rwa[valid] = rt_a[valid] * np.power(phi_a[valid], m_a[valid]) / a_a[valid]
    return float(rwa.item()) if is_scalar else rwa


# Schlumberger Chart Gen-6 / Desai & Moore (1969) concentration-dependent ion-to-NaCl
# multipliers (interpolated in log10 total ionic concentration [ppm wt]).
# Grid points: [100, 1_000, 10_000, 50_000, 100_000, 200_000, 300_000] ppm.
_GEN6_LOG_CONC_GRID = np.log10(
    np.array([100.0, 1_000.0, 10_000.0, 50_000.0, 100_000.0, 200_000.0, 300_000.0])
)
_GEN6_ION_MULTIPLIERS: dict[str, tuple[np.ndarray, float, int]] = {
    # ion: (multiplier_curve, atomic/molar mass [g/mol], signed charge)
    "NA": (np.array([1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00]), 22.990, +1),
    "CL": (np.array([1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00]), 35.453, -1),
    "K": (np.array([0.92, 0.91, 0.90, 0.89, 0.88, 0.86, 0.85]), 39.098, +1),
    "CA": (np.array([1.32, 1.19, 0.95, 0.72, 0.56, 0.42, 0.35]), 40.078, +2),
    "MG": (np.array([2.20, 1.98, 1.56, 1.15, 0.88, 0.65, 0.52]), 24.305, +2),
    "SO4": (np.array([0.78, 0.68, 0.52, 0.40, 0.33, 0.27, 0.24]), 96.064, -2),
    "HCO3": (np.array([0.40, 0.36, 0.28, 0.22, 0.19, 0.16, 0.14]), 61.017, -1),
    "CO3": (np.array([1.26, 1.13, 0.92, 0.72, 0.58, 0.46, 0.40]), 60.009, -2),
    "BA": (np.array([0.45, 0.40, 0.32, 0.25, 0.20, 0.16, 0.14]), 137.327, +2),
    "SR": (np.array([0.70, 0.63, 0.50, 0.39, 0.32, 0.25, 0.21]), 87.620, +2),
    "FE": (np.array([1.05, 0.95, 0.78, 0.62, 0.50, 0.40, 0.34]), 55.845, +2),
    "BR": (np.array([0.50, 0.49, 0.48, 0.46, 0.45, 0.43, 0.42]), 79.904, -1),
}


def water_chemistry_to_nacl_equivalent(
    ions: dict[str, float],
    unit: str = "mg_l",
    temp_c: float = 25.0,
) -> dict[str, Any]:
    """Convert produced-water / MDT water-analysis ion concentrations to NaCl-equivalent salinity.

    Implements the Dunlap & Hawthorne (1951) / Schlumberger Chart Gen-6 (Desai & Moore, 1969)
    concentration-dependent multiplier workflow, including iterative ``mg/L -> ppm wt``
    brine-density conversion and ionic charge-balance QC (API RP 45).

    Args:
        ions: Mapping of ion symbol (case-insensitive: ``Na``, ``K``, ``Ca``, ``Mg``,
            ``Cl``, ``SO4``, ``HCO3``, ``CO3``, ``Ba``, ``Sr``, ``Fe``, ``Br``) to
            non-negative concentration in ``unit``.
        unit: ``'mg_l'`` (mg/L, standard lab water analysis) or ``'ppm_wt'`` (mg/kg).
        temp_c: Reference temperature [degC] for derived ``rw_ref`` (defaults to 25 degC).

    Returns:
        dict with ``nacl_eq_ppm_wt``, ``tds_ppm_wt``, ``tds_mg_l``, ``brine_density_gcc``,
        ``rw_at_temp``, ``rw_25c``, ``rw_75f``, ``temp_c``, ``charge_balance_error_pct``,
        ``multipliers_used``, and ``warnings``.

    Assumptions:
        - Converts individual dissolved ion concentrations (``mg/L`` or ``ppm``)
          to NaCl-equivalent salinity using conductivity-weighted ionic
          multipliers (Desai & Moore, 1969).
        - Brine density uses Batzle & Wang (1992); resistivity uses Arps (1953)
          / Bateman & Konen (1977) below halite saturation.

    References:
        Desai, K.P. and Moore, E.J. (1969). Equivalent NaCl Determination from
        Ionic Concentrations. The Log Analyst, 10(3), 12-21.
        Arps, J.J. (1953). The Effect of Temperature on the Density and
        Electrical Resistivity of Sodium Chloride Solutions. Transactions of
        the AIME, 198, 327-330.
        Batzle, M. and Wang, Z. (1992). Seismic Properties of Pore Fluids.
        Geophysics, 57(11), 1396-1408.
    """
    unit_norm = str(unit or "mg_l").strip().lower().replace("/", "_")
    if unit_norm in ("ppm", "ppm_wt", "mg_kg", "wt_ppm"):
        unit_norm = "ppm_wt"
    elif unit_norm in ("mg_l", "mgl", "ppm_vol"):
        unit_norm = "mg_l"
    else:
        raise ValueError(
            f"Unsupported water chemistry unit '{unit}'; use 'mg_l' or 'ppm_wt'."
        )

    cleaned: dict[str, float] = {}
    warnings_out: list[str] = []
    for raw_k, raw_v in (ions or {}).items():
        if raw_v is None or (isinstance(raw_v, str) and not raw_v.strip()):
            continue
        key = (
            str(raw_k)
            .strip()
            .upper()
            .replace("+", "")
            .replace("-", "")
            .replace("2", "")
            if str(raw_k).strip().upper()
            not in ("SO4", "HCO3", "CO3", "SO42-", "HCO3-", "CO32-")
            else str(raw_k).strip().upper().replace("2-", "").replace("-", "")
        )
        # Preserve exact polyatomic keys
        k_raw = str(raw_k).strip().upper()
        for poly in ("HCO3", "SO4", "CO3"):
            if k_raw.startswith(poly):
                key = poly
                break
        if key not in _GEN6_ION_MULTIPLIERS:
            warnings_out.append(f"Ignored unrecognized ion '{raw_k}'.")
            continue
        try:
            val = float(raw_v)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid concentration for ion '{raw_k}': {raw_v}"
            ) from exc
        if not np.isfinite(val) or val < 0:
            raise ValueError(
                f"Concentration for ion '{raw_k}' must be finite and non-negative."
            )
        if val > 0:
            cleaned[key] = cleaned.get(key, 0.0) + val

    if not cleaned:
        raise ValueError("Provide at least one positive ion concentration.")

    raw_tds = float(sum(cleaned.values()))
    # Convert mg/L <-> ppm wt using standard surface brine density rho_w(TDS_ppm_wt)
    # at 20-25 degC: rho_w ~= 0.998 + 7.3e-7 * TDS_ppm_wt (exact to <0.5% up to halite sat.)
    if unit_norm == "mg_l":
        rho_w = 1.0
        tds_ppm_wt = raw_tds
        for _ in range(6):
            tds_ppm_wt = raw_tds / rho_w
            rho_w = float(np.clip(0.998 + 7.3e-7 * tds_ppm_wt, 0.998, 1.25))
        ions_ppm_wt = {k: v / rho_w for k, v in cleaned.items()}
        tds_mg_l = raw_tds
    else:
        tds_ppm_wt = raw_tds
        rho_w = float(np.clip(0.998 + 7.3e-7 * tds_ppm_wt, 0.998, 1.25))
        ions_ppm_wt = dict(cleaned)
        tds_mg_l = tds_ppm_wt * rho_w

    log_tds = float(
        np.clip(
            np.log10(max(tds_ppm_wt, 100.0)),
            _GEN6_LOG_CONC_GRID[0],
            _GEN6_LOG_CONC_GRID[-1],
        )
    )
    multipliers_used: dict[str, float] = {}
    nacl_eq_ppm_wt = 0.0
    cations_meq = 0.0
    anions_meq = 0.0
    for ion_k, conc_wt in ions_ppm_wt.items():
        mult_curve, molar_mass, charge = _GEN6_ION_MULTIPLIERS[ion_k]
        mult = float(np.interp(log_tds, _GEN6_LOG_CONC_GRID, mult_curve))
        multipliers_used[ion_k] = round(mult, 3)
        nacl_eq_ppm_wt += conc_wt * mult
        meq = (conc_wt * abs(charge)) / molar_mass
        if charge > 0:
            cations_meq += meq
        else:
            anions_meq += meq

    charge_balance_error_pct: Optional[float] = None
    if (cations_meq + anions_meq) > 0:
        charge_balance_error_pct = round(
            100.0 * (cations_meq - anions_meq) / (cations_meq + anions_meq), 2
        )
        if abs(charge_balance_error_pct) > 10.0:
            warnings_out.append(
                f"Ionic charge balance error is {charge_balance_error_pct:+.1f}% (API RP 45 target ≤ ±5–10%); "
                "verify ion entries or missing major species (e.g. Na+ or Cl-)."
            )

    if nacl_eq_ppm_wt > 260_000.0:
        warnings_out.append(
            f"NaCl-equivalent salinity ({nacl_eq_ppm_wt:,.0f} ppm wt) exceeds surface halite saturation (~260,000 ppm wt)."
        )

    t_ref = float(temp_c) if np.isfinite(temp_c) else 25.0
    rw_at_temp = float(estimate_rw_temperature_salinity(t_ref, nacl_eq_ppm_wt))
    rw_25c = float(estimate_rw_temperature_salinity(25.0, nacl_eq_ppm_wt))
    rw_75f = float(
        estimate_rw_temperature_salinity((75.0 - 32.0) * 5.0 / 9.0, nacl_eq_ppm_wt)
    )

    return {
        "nacl_eq_ppm_wt": round(float(nacl_eq_ppm_wt), 1),
        "tds_ppm_wt": round(float(tds_ppm_wt), 1),
        "tds_mg_l": round(float(tds_mg_l), 1),
        "brine_density_gcc": round(float(rho_w), 4),
        "temp_c": round(t_ref, 2),
        "rw_at_temp": round(rw_at_temp, 4),
        "rw_25c": round(rw_25c, 4),
        "rw_75f": round(rw_75f, 4),
        "charge_balance_error_pct": charge_balance_error_pct,
        "multipliers_used": multipliers_used,
        "warnings": warnings_out,
    }


def estimate_rw_surface(temp_formation, rw_surface, temp_surface=20):
    """Estimate downhole formation water resistivity (Rw) from surface measurements.

    This uses Arps' temperature relation (temperatures in degC):

    $$
    R_w(T_f) = R_w(T_s)\\,
    \\frac{T_s + 21.5}{T_f + 21.5}
    $$

    Args:
        temp_formation (np.ndarray or float): Formation temperature [degrees Celsius].
        rw_surface (np.ndarray or float): Water resistivity measured at surface temperature [ohm.m].
        temp_surface (np.ndarray or float, optional): Surface temperature [degrees Celsius]. Defaults to 20.

    Returns:
        np.ndarray or float: Estimated formation water resistivity at formation temperature [ohm.m].

    Assumptions:
        - Arps temperature conversion assuming constant dissolved salinity
          between surface measurement and reservoir conditions.
        - Resistivities in ``ohm.m``, temperatures in ``degC``.

    References:
        Arps, J.J. (1953). The effect of temperature on the density and electrical resistivity
        of sodium chloride solutions. Transactions of the AIME, 198, 327-330.
    """
    logger.debug(
        "Estimating Rw from surface temperature and resistivity using Arps' formula"
    )
    is_scalar = (
        np.isscalar(temp_formation)
        and np.isscalar(rw_surface)
        and np.isscalar(temp_surface)
    )
    tf = np.asarray(temp_formation, dtype=float)
    r_s = np.asarray(rw_surface, dtype=float)
    t_s = np.asarray(temp_surface, dtype=float)
    rw = r_s * (t_s + 21.5) / np.maximum(tf + 21.5, 1.0)
    if rw.size > 0 and np.any(np.isfinite(rw)):
        logger.debug(
            f"Formation water resistivity range: {float(np.nanmin(rw)):.4f} - {float(np.nanmax(rw)):.4f} ohm.m"
        )
    return float(rw.item()) if is_scalar else rw


def estimate_rw_from_sp(
    ssp,
    rmf,
    rmf_temp_c=25.0,
    formation_temp_c=80.0,
    mud_type=None,
    min_deflection_mv=10.0,
    return_details=False,
):
    """Estimate formation water resistivity (Rw) from Static SP (SSP) deflection.

    Implements the standard Schlumberger SP-2 / Gondouin-Bateman-Konen workflow:
    1. Shift measured $R_{mf}$ to 75 degF and formation temperature using
       $R_2 = R_1 (T_{1,F} + 6.77)/(T_{2,F} + 6.77)$.
    2. Convert $R_{mf,75}$ to equivalent mud-filtrate resistivity $R_{mfe,75}$
       ($0.85 R_{mf,75}$ when $R_{mf,75} > 0.1$ ohm.m; otherwise use the saline
       Bateman-Konen activity relation).
    3. Compute $K_c = 61 + 0.133 T_{f,F}$ and
       $R_{we,T_f} = R_{mfe,T_f}\\,10^{SSP/K_c}$.
       Negative ``SSP`` corresponds to typical WBM wells with ``Rmf > Rw``; positive
       ``SSP`` handles reversed SP in salt-saturated muds (``Rmf < Rw``).
    4. Convert $R_{we,75}$ to $R_{w,75}$ with the Bateman-Konen (1977) Chart SP-2
       relation, which approaches $R_w = R_{we}$ in the dilute limit, then shift
       $R_{w,75}$ to ``formation_temp_c``.

    Best practice: pick ``ssp`` in a thick, clean, water-bearing sand (bed thickness > 3 m)
    after shale-baseline detrending (`quick_pp.qaqc.sp_baseline_shift`).

    Args:
        ssp (np.ndarray or float): Static SP deflection relative to shale baseline [mV].
        rmf (np.ndarray or float): Mud filtrate resistivity [ohm.m] at ``rmf_temp_c``.
        rmf_temp_c (np.ndarray or float, optional): Measurement temperature of ``rmf``
            [degrees Celsius]. Defaults to 25.0.
        formation_temp_c (np.ndarray or float, optional): Formation temperature
            [degrees Celsius]. Defaults to 80.0.
        mud_type (str, optional): Mud system (e.g. ``'WBM'``, ``'OBM'``). Raises
            ``ValueError`` if explicitly non-conductive (OBM/SBM/air).
        min_deflection_mv (float, optional): Warning threshold for weak salinity contrast
            (``|SSP| < min_deflection_mv``). Defaults to 10.0.
        return_details (bool, optional): If True, return a dict containing ``rw``,
            ``rw_75f``, ``rmf_tf``, ``rmfe``, ``rwe``, ``kc``, ``salinity_ppm``, and
            ``warnings``. Defaults to False.

    Returns:
        np.ndarray or float or dict: Estimated formation water resistivity ``Rw`` at
        ``formation_temp_c`` [ohm.m], or a diagnostic dictionary when
        ``return_details=True``.

    Assumptions:
        - Clean, permeable, thick water-bearing beds with pure NaCl-equivalent
          mud filtrate and formation water; temperatures in ``degC``, SP in ``mV``.
        - Hydrocarbons, thin-bed suppression, shale, or high divalent-ion content
          bias SP-derived ``Rw``.

    References:
        Gondouin, M., Tixier, M. P., & Simard, G. L. (1957). An experimental study on the
        influence of the chemical composition of electrolytes on the SP curve. JPT.
        Bateman, R. M., & Konen, C. E. (1977). The log analyst and the programmable pocket
        calculator. The Log Analyst, 18(5).
    """
    from quick_pp.porosity import salinity_from_rmf
    from quick_pp.qaqc import is_conductive_mud

    if not is_conductive_mud(mud_type):
        raise ValueError(
            f"SP-based Rw estimation is not valid for non-conductive mud_type='{mud_type}'."
        )

    is_scalar = (
        np.isscalar(ssp)
        and np.isscalar(rmf)
        and np.isscalar(rmf_temp_c)
        and np.isscalar(formation_temp_c)
    )

    ssp_arr, rmf_arr, tmf_c_arr, tf_c_arr = np.broadcast_arrays(
        np.asarray(ssp, dtype=float),
        np.asarray(rmf, dtype=float),
        np.asarray(rmf_temp_c, dtype=float),
        np.asarray(formation_temp_c, dtype=float),
    )

    valid = (
        np.isfinite(ssp_arr)
        & np.isfinite(rmf_arr)
        & (rmf_arr > 0.0)
        & np.isfinite(tmf_c_arr)
        & np.isfinite(tf_c_arr)
        & (tf_c_arr > -20.0)
    )

    if np.any(np.isfinite(rmf_arr) & (rmf_arr <= 0.0)):
        raise ValueError("rmf must be a positive finite value.")

    warnings_list: list[str] = []
    if np.any(valid):
        max_abs_ssp = float(np.nanmax(np.abs(ssp_arr[valid])))
        if max_abs_ssp < float(min_deflection_mv):
            msg = (
                f"Weak SP deflection (max |SSP|={max_abs_ssp:.1f} mV < {min_deflection_mv:.1f} mV): "
                "Rmf and Rw may have minimal salinity contrast; verify Rw with Pickett/water sample."
            )
            warnings_list.append(msg)
            logger.warning(msg)

    tmf_f = tmf_c_arr * 9.0 / 5.0 + 32.0
    tf_f = tf_c_arr * 9.0 / 5.0 + 32.0

    # Step 1: Arps shift Rmf to 75 degF and formation temperature
    arps_to_75 = (tmf_f + 6.77) / (75.0 + 6.77)
    arps_75_to_tf = (75.0 + 6.77) / (tf_f + 6.77)
    rmf_75 = np.where(valid, rmf_arr * arps_to_75, np.nan)
    rmf_tf = np.where(valid, rmf_75 * arps_75_to_tf, np.nan)

    # Step 2: Rmf@75F -> Rmfe@75F (Schlumberger SP-2 / Bateman-Konen) -> Rmfe@Tf
    rmfe_75_saline = np.maximum((146.0 * rmf_75 - 5.0) / (337.0 * rmf_75 + 77.0), 1e-4)
    rmfe_75 = np.where(rmf_75 > 0.1, 0.85 * rmf_75, rmfe_75_saline)
    rmfe = np.where(valid, rmfe_75 * arps_75_to_tf, np.nan)

    # Step 3: Electrochemical potential coefficient Kc and Rwe@Tf
    kc = 61.0 + 0.133 * tf_f
    exponent = np.clip(np.where(valid, ssp_arr / kc, 0.0), -6.0, 6.0)
    rwe = np.where(valid, rmfe * np.power(10.0, exponent), np.nan)

    # Step 4: Rwe@75F -> Rw@75F (Bateman-Konen Chart SP-2 evaluated at 75 degF,
    # continuous transition at dilute crossover ~1.4745 ohm.m where Rw = Rwe)
    rwe_75 = np.where(valid, rwe / arps_75_to_tf, np.nan)
    _a75 = 0.131 * (10.0 ** ((1.0 / np.log10(75.0 / 19.9)) - 2.0))
    _b75 = 10.0 ** (0.0426 / np.log10(75.0 / 50.8))
    _dilute_crossover = 1.4745023
    rw_75_bk = (rwe_75 + _a75) / np.maximum(-0.5 * rwe_75 + _b75, 1e-6)
    rw_75 = np.where(
        valid,
        np.where(rwe_75 < _dilute_crossover, rw_75_bk, rwe_75),
        np.nan,
    )
    rw = np.where(valid, rw_75 * arps_75_to_tf, np.nan)

    if not return_details:
        return float(rw.item()) if is_scalar else rw

    # Estimate equivalent NaCl salinity (ppm) from Rw@75F using existing salinity_from_rmf
    sal_arr = np.full(rw_75.shape, np.nan, dtype=float)
    for idx in np.ndindex(rw_75.shape):
        val = rw_75[idx]
        if np.isfinite(val) and val > 0.0:
            sal_arr[idx] = salinity_from_rmf(
                float(val), temp_c=(75.0 - 32.0) * 5.0 / 9.0
            )

    def _unwrap(arr):
        return float(arr.item()) if is_scalar else arr

    return {
        "rw": _unwrap(rw),
        "rw_75f": _unwrap(rw_75),
        "rmf_tf": _unwrap(rmf_tf),
        "rmfe": _unwrap(rmfe),
        "rwe": _unwrap(rwe),
        "kc": _unwrap(kc),
        "salinity_ppm": _unwrap(sal_arr),
        "warnings": warnings_list,
    }


def estimate_rw_archie(phit, rt, a=1, m=2):
    """Estimate formation water resistivity (Rw) from a water-bearing interval using Archie's equation.

    This method assumes the interval is 100% water-saturated ($S_w=1$) and calculates
    Rw. It then fits a minimum trend line to the calculated values to find a
    representative Rw.

    For each sample with $S_w=1$,

    $$
    R_w = \\frac{R_t\\,\\phi_t^m}{a}
    $$

    Args:
        phit (np.ndarray or float): Total porosity [fraction].
        rt (np.ndarray or float): True resistivity [ohm.m].
        a (float, optional): Tortuosity factor. Defaults to 1.0.
        m (float, optional): Cementation exponent. Defaults to 2.0.

    Returns:
        np.ndarray or float: Estimated formation water resistivity [ohm.m].

    Assumptions:
        - Clean, 100% water-saturated (``Sw = 1``) formation with known Archie
          parameters (``a, m``); ``rt`` in ``ohm.m``, ``phit`` in fraction (``v/v``).

    References:
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in Determining Some
        Reservoir Characteristics. Transactions of the AIME, 146(1), 54-62.
    """
    logger.debug("Estimating Rw using Archie's equation")
    rw = pd.Series(phit**m * rt / a)
    _, rw = min_max_line(rw, alpha=0.2)
    logger.debug(f"Estimated Rw range: {rw.min():.3f} - {rw.max():.3f} ohm.m")
    return rw


def estimate_rw_waxman_smits(phit, rt, a=1, m=2, B=None, Qv=None):
    """Estimate Rw from a water-bearing interval using the Waxman-Smits equation.

    This method assumes the interval is 100% water-saturated ($S_{wt}=1$) and calculates
    Rw. It then fits a minimum trend line to the calculated values.

    Setting $S_{wt}=1$ in the Waxman-Smits equation and solving for $R_w$ gives

    $$
    R_w
    = \\left[
      \\frac{a}{R_t\\phi_t^m} - BQ_v
    \\right]^{-1}
    $$

    Args:
        phit (np.ndarray or float): Total porosity [fraction].
        rt (np.ndarray or float): True resistivity [ohm.m].
        a (float, optional): Tortuosity factor. Defaults to 1.0.
        m (float, optional): Cementation exponent. Defaults to 2.0.
        B (float, optional): Equivalent conductance of clay exchange cations. Defaults to 2.0.
        Qv (float, optional): Cation exchange capacity. Defaults to 0.3.

    Returns:
        np.ndarray or float: Estimated formation water resistivity [ohm.m].

    Assumptions:
        - 100% water-saturated (``Sw = 1``) shaly sandstone with known ``m*``,
          ``B``, and ``Qv``; ``rt`` in ``ohm.m``, ``phit`` in fraction (``v/v``).

    References:
        Waxman, M.H. and Smits, L.J.M. (1968). Electrical Conductivities in Oil-Bearing Shaly Sands.
        Society of Petroleum Engineers Journal, 8(2), 107-122.
    """
    logger.debug("Estimating Rw using Waxman-Smits equation")
    if B is None:
        B = 2
    if Qv is None:
        Qv = 0.3

    rw = pd.Series(1 / ((a / (phit**m * rt)) - (B * Qv)))
    _, rw = min_max_line(rw, alpha=0.2)
    logger.debug(f"Estimated Rw range: {rw.min():.3f} - {rw.max():.3f} ohm.m")
    return rw


def estimate_rw_from_shale_trend(rt, phit, vshale, depth, m=1.3):
    """Estimate Rw by extrapolating the resistivity trend from shales into sands.

    This method identifies a resistivity trend with depth in nearby shales and
    assumes this trend represents the Ro (resistivity of 100% water-saturated rock)
    baseline. Rw is then calculated from this Ro trend and formation porosity.

    The implementation fits $\\ln R_o(z) = c_0 + c_1\\ln z$ on shale samples and
    estimates $R_w(z) = \\phi_t^m R_o(z)$.

    This is a local empirical trend fit, not a named literature correlation; validate
    the selected shale trend against water-bearing intervals and local geology.

    Args:
        rt (np.ndarray or float): True resistivity [ohm.m].
        phit (np.ndarray or float): Total porosity [fraction].
        vshale (np.ndarray or float): Volume of shale [fraction].
        depth (np.ndarray or float): Depth log.
        m (float, optional): Shale cementation or shape factor. Defaults to 1.3.

    Returns:
        np.ndarray or float: Estimated formation water resistivity [ohm.m].

    Assumptions:
        - Assumes adjacent pure shales are 100% water-saturated and in ionic
          equilibrium with reservoir formation water (``Rwb ~ Rsh * phit_sh^m``).
        - Porosity in fraction (``v/v``), resistivities in ``ohm.m``; sensitive
          to overpressure, clay mineralogy changes, and kerogen in shales.

    References:
        Clavier, C., Coates, G., and Dumanoir, J. (1984). Theoretical and
        Experimental Bases for the Dual-Water Model for Interpretation of Shaly
        Sands. Society of Petroleum Engineers Journal, 24(2), 153-168.
    """
    logger.debug(f"Estimating Rw from shale trend with m={m}")

    # Create a mask for valid, finite data points
    valid_data_mask = (
        np.isfinite(rt)
        & np.isfinite(phit)
        & np.isfinite(vshale)
        & np.isfinite(depth)
        & (depth > 0)
    )

    # Identify shale intervals
    vsh_threshold = np.nanquantile(vshale, 0.5)
    shale_mask = (vshale >= vsh_threshold) & valid_data_mask
    rt_shale = rt[shale_mask]
    depth_shale = depth[shale_mask]

    params = np.polyfit(np.log(depth_shale), np.log(rt_shale), 1)
    min_rt = params[0] * np.log(depth) + params[1]

    rw = phit**m * np.exp(min_rt)
    logger.debug(f"Shale trend Rw range: {rw.min():.3f} - {rw.max():.3f} ohm.m")
    return rw


def estimate_rt_shale(rt, vshale):
    """Estimate shale resistivity (Rsh) from log data.

    This function identifies shale intervals based on a Vshale cutoff (50th percentile),
    applies a rolling average to the resistivity in those intervals, and then
    propagates this value across the entire log interval.

    Args:
        rt (pd.Series or np.ndarray): True resistivity log [ohm.m].
        vshale (pd.Series or np.ndarray): Volume of shale log [fraction].

    Returns:
        pd.Series: Estimated shale resistivity log [ohm.m].

    Assumptions:
        - Extracts deep resistivity in high-shale intervals (``Vsh`` above cutoff)
          assuming those intervals represent wet, hydrocarbon-free pure shale.
        - Output in ``ohm.m``; gas-bearing organic shales or resistive silt
          streaks bias the estimated ``Rsh`` upward.

    References:
        Asquith, G. and Krygowski, D. (2004). Basic Well Log Analysis, 2nd ed.,
        AAPG Methods in Exploration 16, Ch. 6.
    """
    # Identify shale intervals
    vshale = remove_outliers(vshale)

    vsh_threshold = np.nanquantile(vshale, 0.5)
    shale_mask = vshale >= vsh_threshold

    # Create a series with phit values only at shale intervals
    rt_shale = rt.where(shale_mask).rolling(31, center=True, min_periods=1).mean()

    # Forward-fill and then back-fill to propagate shale porosity
    rt_shale = rt_shale.ffill().bfill()
    logger.debug(f"Shale porosity range: {rt_shale.min():.3f} - {rt_shale.max():.3f}")
    return rt_shale


def halite_saturated_rw(temp_c, salinity_ppm: float = 265_000.0):
    """Physical lower bound on aqueous NaCl brine resistivity at halite saturation [ohm.m].

    Used as a Dual-Water QC diagnostic: clay-bound water resistivity ``Rwb`` falling below
    halite-saturated brine resistivity at formation temperature (~0.036 ohm.m at 25 degC,
    ~0.013 ohm.m at 110 degC) indicates an unphysically conductive shale calibration
    (typically low ``PHIT_SH`` paired with a fixed scalar ``Rsh``).

    Assumptions:
        - Evaluates aqueous NaCl brine resistivity at the halite solubility limit
          as a physical lower bound in ``ohm.m`` at formation temperature ``degC``.
        - Does not account for exotic non-NaCl brines (e.g., high CaCl2).

    References:
        Arps, J.J. (1953). The Effect of Temperature on the Density and
        Electrical Resistivity of Sodium Chloride Solutions. Transactions of
        the AIME, 198, 327-330.
    """
    return estimate_rw_temperature_salinity(temp_c, float(salinity_ppm))


def estimate_shale_resistivity(
    rt,
    vshale=None,
    shale_vsh_cutoff: float = 0.65,
    window: int = 31,
    exclude_mask=None,
    fallback_rsh: float = 2.0,
):
    """Estimate a smooth depth-varying pure-shale resistivity trend Rsh(z) [ohm.m].

    Mirrors ``quick_pp.porosity.estimate_shale_porosity`` on the pure-shale mask so that
    depth-varying ``PHIT_SH(z)`` and ``Rsh(z)`` stay mutually consistent across shale
    compaction trends:

    $$
    R_{wb}(z) = \\frac{\\phi_{t,sh}(z)^m R_{sh}(z)}{a}
    $$

    It computes a centered rolling
    median in ``log10(Rt)`` space across non-excluded pure-shale beds and linearly
    interpolates in log-space across reservoir sands, avoiding bias from coal shoulders,
    organic source rocks, or tight streaks.

    Args:
        rt (np.ndarray or float): Deep / true resistivity log [ohm.m].
        vshale (np.ndarray, optional): Shale or clay volume [fraction] for pure-shale mask.
        shale_vsh_cutoff (float, optional): Minimum Vshale for pure-shale mask. Defaults to 0.65.
        window (int, optional): Centered rolling median window (samples). Defaults to 31.
        exclude_mask (np.ndarray, optional): Boolean mask of non-baseline samples to exclude
            (e.g. coal seams, flagged organic source rocks, or bad-hole spikes).
        fallback_rsh (float, optional): Scalar fallback when fewer than 3 shale samples exist.

    Returns:
        np.ndarray or float: Smooth shale resistivity trend [ohm.m], clipped to ``[0.1, 200.0]``.

    Assumptions:
        - Rolling median smoothing of deep resistivity across pure-shale intervals
          assuming shales are wet and free of resistive kerogen or cemented streaks.
        - Output in ``ohm.m``, clipped to ``[0.1, 200.0]`` ohm.m.

    References:
        Asquith, G. and Krygowski, D. (2004). Basic Well Log Analysis, 2nd ed.,
        AAPG Methods in Exploration 16, Ch. 6.
    """
    is_scalar = np.isscalar(rt) and vshale is None
    rt_arr = np.asarray(rt, dtype=float)
    orig_shape = rt_arr.shape
    rt_flat = rt_arr.ravel()
    n = rt_flat.size
    fb = float(
        np.clip(
            fallback_rsh if np.isfinite(fallback_rsh) and fallback_rsh > 0 else 2.0,
            0.1,
            200.0,
        )
    )

    if n == 0:
        return np.array([], dtype=float)
    if is_scalar:
        val = float(rt_flat[0])
        return float(np.clip(val, 0.1, 200.0)) if (np.isfinite(val) and val > 0) else fb

    valid = np.isfinite(rt_flat) & (rt_flat > 0.05) & (rt_flat < 500.0)
    if exclude_mask is not None:
        excl = np.broadcast_to(np.asarray(exclude_mask, dtype=bool), orig_shape).ravel()
        valid = valid & (~excl)

    shale_mask = np.zeros(n, dtype=bool)
    if vshale is not None and n >= 3:
        vsh_flat = np.broadcast_to(np.asarray(vshale, dtype=float), orig_shape).ravel()
        valid_v = valid & np.isfinite(vsh_flat)
        shale_mask = valid_v & (vsh_flat >= float(shale_vsh_cutoff))
        if int(shale_mask.sum()) < 5 and np.any(valid_v):
            thresh = max(0.50, float(np.nanquantile(vsh_flat[valid_v], 0.80)))
            shale_mask = valid_v & (vsh_flat >= thresh)

    if int(shale_mask.sum()) >= 3:
        log_vals = np.where(shale_mask, np.log10(np.clip(rt_flat, 0.1, 200.0)), np.nan)
        win = max(1, int(window))
        smoothed_log = (
            pd.Series(log_vals)
            .rolling(win, center=True, min_periods=1)
            .median()
            .where(shale_mask)
        )
        trend_log = smoothed_log.interpolate(
            method="linear", limit_direction="both"
        ).to_numpy(dtype=float)
        result = np.where(
            np.isfinite(trend_log), np.clip(np.power(10.0, trend_log), 0.1, 200.0), fb
        )
    else:
        result = np.full(n, fb, dtype=float)

    return result.reshape(orig_shape)


def estimate_qv_from_swb(
    swb,
    salinity_ppm=None,
    vq_ref: float = 0.30,
    rwb=None,
    rw=None,
    b_ws=None,
):
    """Derive Waxman-Smits Qv [meq/cm3] from Dual-Water calibration (Clavier et al., 1984).

    Supports two physically consistent modes:

    1. **Exact Dual-Water conductivity match** (when ``rwb``, ``rw``, and Waxman-Smits ``b_ws``
       are provided): equates Dual Water's excess clay-bound conductivity
       $S_{wb}(1/R_{wb}-1/R_w)$ directly to Waxman-Smits $BQ_v$:

       $$
       Q_v = \\max\\!\\left[
         \\frac{S_{wb}}{B}
         \\left(\\frac{1}{R_{wb}} - \\frac{1}{R_w}\\right),\\ 0
       \\right]
       $$

       This honors the calibrated ``Rwb`` (clay mineralogy / shale trend / Clavier temperature)
       and gives $S_{wt}^{WS}=S_{wt}^{DW}$ when $m^*=m$ and $R_{wb}\\leq R_w$ (including
       $S_{wt}=1$ in pure water-bearing shales).

    2. **Clavier bound-water double-layer estimate** (when ``rwb``/``rw``/``b_ws`` are omitted):
       uses $Q_v = S_{wb}/(\\alpha v_Q^H)$ with $v_Q^H=0.30$ cm$^3$/meq and a Gouy-Chapman
       diffuse-layer expansion $\\alpha=\\operatorname{clip}(\\sqrt{0.40/n_w},1,2.5)$ for
       brackish/fresh brines ($n_w=S_{NaCl}/58443$ mol/L).

    Args:
        swb (np.ndarray or float): Clay-bound water saturation [fraction, 0-1].
        salinity_ppm (np.ndarray or float, optional): NaCl-equivalent salinity [ppm wt] for
            diffuse-layer expansion ``alpha`` (used when ``rwb``/``rw``/``b_ws`` are omitted).
        vq_ref (float, optional): High-salinity bound-water volume $v_Q^H$ [cm$^3$/meq].
            Defaults to 0.30.
        rwb (np.ndarray or float, optional): Bound-water resistivity [ohm.m].
        rw (np.ndarray or float, optional): Formation free-water resistivity [ohm.m].
        b_ws (np.ndarray or float, optional): Waxman-Smits equivalent conductance ``B`` [S·m2/meq].

    Returns:
        np.ndarray or float: Cation exchange capacity per unit pore volume ``Qv`` [meq/cm3].

    Assumptions:
        - Links Dual-Water bound water saturation ``Swb`` (``v/v``) to
          Waxman-Smits ``Qv`` (``meq/cm³``) at formation water salinity.
        - Assumes NaCl-equivalent brine obeying Hill-Shirley-Klein hydration.

    References:
        Waxman, M.H. and Smits, L.J.M. (1968). Electrical Conductivities in Oil-Bearing Shaly Sands.
        Society of Petroleum Engineers Journal, 8(2), 107-122.
        Clavier, C., Coates, G., and Dumanoir, J. (1984). The Theoretical and Experimental
        Bases for the "Dual Water" Model for the Interpretation of Shaly Sands.
        Society of Petroleum Engineers Journal, 24(2), 153-168.
        Juhasz, I. (1981). Normalized Qv—The Key to Shaly Sand Evaluation Using the Waxman-Smits
        Equation in the Absence of Core Data. SPWLA 22nd Annual Logging Symposium.
    """
    if rwb is not None and rw is not None and b_ws is not None:
        is_scalar = all(np.ndim(x) == 0 for x in (swb, rwb, rw, b_ws))
        swb_b, rwb_b, rw_b, b_b = np.broadcast_arrays(
            np.asarray(swb, dtype=float),
            np.asarray(rwb, dtype=float),
            np.asarray(rw, dtype=float),
            np.asarray(b_ws, dtype=float),
        )
        valid = (
            np.isfinite(swb_b)
            & np.isfinite(rwb_b)
            & (rwb_b > 0.0)
            & np.isfinite(rw_b)
            & (rw_b > 0.0)
            & np.isfinite(b_b)
            & (b_b > 1e-6)
        )
        qv = np.full(swb_b.shape, np.nan, dtype=float)
        if np.any(valid):
            excess_c = np.maximum((1.0 / rwb_b[valid]) - (1.0 / rw_b[valid]), 0.0)
            qv[valid] = np.clip(swb_b[valid], 0.0, 1.0) * excess_c / b_b[valid]
        return float(qv.item()) if is_scalar else qv

    is_scalar = np.ndim(swb) == 0 and (
        salinity_ppm is None or np.ndim(salinity_ppm) == 0
    )
    swb_arr = np.asarray(swb, dtype=float)
    vq_h = max(float(vq_ref), 0.05)

    if salinity_ppm is not None:
        swb_b, sal_b = np.broadcast_arrays(
            swb_arr, np.asarray(salinity_ppm, dtype=float)
        )
        nw = np.where(np.isfinite(sal_b) & (sal_b > 0.0), sal_b / 58443.0, 0.60)
        alpha = np.clip(np.sqrt(0.40 / np.maximum(nw, 0.01)), 1.0, 2.5)
    else:
        swb_b = swb_arr
        alpha = np.ones_like(swb_b, dtype=float)

    vq = alpha * vq_h
    qv = np.where(
        np.isfinite(swb_b),
        np.clip(swb_b, 0.0, 1.0) / vq,
        np.nan,
    )
    return float(qv.item()) if is_scalar else qv


def estimate_qv(vcld, phit, rho_clay=2.65, cec_clay=0.062):
    """Estimate Qv (cation exchange capacity per unit pore volume) from clay properties.

    $$
    Q_v = \\frac{V_{cld}\\,\\rho_{clay}\\,CEC_{clay}}{\\phi_t}
    $$

    Args:
        vcld (np.ndarray or float): Volume of dry clay [fraction of bulk volume].
        phit (np.ndarray or float): Total porosity [fraction].
        rho_clay (float, optional): Bulk density of dry clay [g/cm³]. Defaults to 2.65.
        cec_clay (float, optional): Cation exchange capacity of clay [meq/g]. Defaults to 0.062.

    Returns:
        np.ndarray or float: Qv in meq/cm³.

    Assumptions:
        - Computes ``Qv`` (``meq/cm³``) from dry clay CEC (``meq/g``), matrix
          density (``g/cc``), clay volume, and total porosity (``v/v``).
        - Assumes uniform clay mineralogy and CEC across the interval.

    References:
        Waxman, M.H. and Smits, L.J.M. (1968). Electrical Conductivities in Oil-Bearing Shaly Sands.
        Society of Petroleum Engineers Journal, 8(2), 107-122.
    """
    logger.debug(
        f"Estimating Qv with clay density={rho_clay} g/cm³, CEC={cec_clay} meq/g"
    )
    qv = vcld * rho_clay * cec_clay / phit
    logger.debug(f"Qv range: {qv.min():.3f} - {qv.max():.3f} meq/cm³")
    return qv


def estimate_qvn(vclay, phit, phit_clay):
    """Estimate normalized Qv (Qvn) for the Juhasz (1981) model.

    $$
    Q_{vn} = \\frac{V_{clay}\\,\\phi_{t,clay}}{\\phi_t}
    $$

    Args:
        vclay (np.ndarray or float): Volume of clay [fraction].
        phit (np.ndarray or float): Total porosity [fraction].
        phit_clay (np.ndarray or float): Total porosity of the clay [fraction].

    Returns:
        np.ndarray or float: Normalized Qv (Qvn).

    Assumptions:
        - Normalized ``Qvn`` (dimensionless in ``[0, 1]``) relative to pure
          reference shale ``Qv_sh``; requires consistent shale baseline.

    References:
        Juhasz, I. (1981). Normalized Qv—The Key to Shaly Sand Evaluation Using the Waxman-Smits
        Equation in the Absence of Core Data. SPWLA 22nd Annual Logging Symposium.
    """
    return vclay * phit_clay / phit


def estimate_qv_ward(rt, phit, B, rw, m, a=1.0):
    """Estimate Qv from water-bearing zone logs using the Ward (1973) method.

    This method inverts the Waxman-Smits equation at $S_w=1$ to solve for $Q_v$:

    $$
    \\frac{1}{R_t}
    = \\frac{\\phi_t^m}{a}
      \\left(\\frac{1}{R_w} + B Q_v\\right)
    $$

    $$
    Q_v = \\frac{1}{B}
    \\left(\\frac{a}{R_t\\phi_t^m} - \\frac{1}{R_w}\\right)
    $$

    Args:
        rt (np.ndarray or float): True resistivity in a water-bearing zone [ohm.m].
        phit (np.ndarray or float): Total porosity [fraction].
        B (float): Equivalent counter-ion conductance [(S/m)/(meq/cm³)].
        rw (float): Formation water resistivity [ohm.m].
        m (float): Cementation exponent (m*).
        a (float, optional): Tortuosity factor. Defaults to 1.0.

    Returns:
        np.ndarray or float: Qv in meq/cm³.

    Assumptions:
        - Log-derived ``Qv`` (``meq/cm³``) from 100% water-bearing intervals;
          hydrocarbon presence biases the estimate.

    References:
        Ward, B. (1973). Internal SIPM Report.
        Waxman, M.H. and Smits, L.J.M. (1968). Electrical Conductivities in Oil-Bearing Shaly Sands.
        Society of Petroleum Engineers Journal, 8(2), 107-122.
    """
    return 1 / B * ((a / (rt * phit**m)) - (1 / rw))


NACL_MOLAR_MASS_G_PER_MOL = 58.443


def nacl_ppm_to_normality(water_salinity_ppm, brine_density_gcc=None):
    """Convert NaCl-equivalent salinity [ppm by weight] to normality [eq/L].

    $$
    N = \\frac{S_{ppm}\\,\\rho_w}{58.443\\times 1000}
    $$

    where $\\rho_w$ is brine density [g/cm$^3$]. When ``brine_density_gcc`` is not
    given, it is estimated at surface conditions with
    $\\rho_w = 0.998 + 7.3\\times10^{-7}S_{ppm}$ (the same approximation used by
    `water_chemistry_to_nacl_equivalent`).

    Args:
        water_salinity_ppm (np.ndarray or float): NaCl-equivalent salinity [ppm wt, mg/kg].
        brine_density_gcc (np.ndarray or float, optional): Brine density [g/cm³].

    Returns:
        np.ndarray or float: Salinity as normality (equivalents per litre).

    Assumptions:
        - Converts aqueous NaCl-equivalent salinity (``ppm`` by weight) to
          normality (``eq/L``) using NaCl molar mass (``58.44 g/mol``) and
          solution density approximation.
        - Valid for NaCl-dominated brines below halite saturation.

    References:
        Hill, H.J., Shirley, O.J., and Klein, G.E. (1979). Bound Water in Shaly
        Sands — Its Relation to Qv and Other Formation Properties. The Log
        Analyst, 20(3), 3-19.
    """
    ppm = np.asarray(water_salinity_ppm, dtype=float)
    if brine_density_gcc is None:
        rho_w = np.clip(0.998 + 7.3e-7 * ppm, 0.998, 1.25)
    else:
        rho_w = np.asarray(brine_density_gcc, dtype=float)
    normality = ppm * rho_w / (NACL_MOLAR_MASS_G_PER_MOL * 1000.0)
    return float(normality) if np.ndim(normality) == 0 else normality


def estimate_qv_hill(vclb, phit, water_salinity=10000):
    """Estimate Qv using the empirical relationship from Hill, Shirley, and Klein (1979).

    Relates $Q_v$ to the clay-bound water saturation and water salinity:

    $$
    S_{wb} = \\frac{V_{clb}}{\\phi_t}
    = Q_v\\left(0.084 C_0^{-0.5} + 0.22\\right)
    $$

    where ``C0`` is the NaCl concentration as **normality [eq/L]**. The salinity supplied in
    ppm is converted to normality with `nacl_ppm_to_normality` before use.

    Args:
        vclb (np.ndarray or float): Volume of clay bound water [fraction of bulk volume].
        phit (np.ndarray or float): Total porosity [fraction].
        water_salinity (float, optional): NaCl-equivalent water salinity [ppm wt].
            Defaults to 10000.

    Returns:
        np.ndarray or float: $Q_v$ in meq/cm³. NaN where $\\phi_t\\leq0$ or salinity $\\leq0$.

    Assumptions:
        - Empirical bound-water salinity correlation from Hill, Shirley, &
          Klein (1979); porosity in fraction (``v/v``), salinity in ``eq/L``,
          output ``Qv`` in ``meq/cm³``.

    References:
        Hill, H.J., Shirley, O.J., and Klein, G.E. (1979). Bound Water in Shaly Sands—Its
        Relation to Qv and Other Formation Properties. The Log Analyst, 20(3).
    """
    logger.debug(
        f"Estimating Qv using Hill method with water salinity={water_salinity} ppm"
    )
    vclb_a = np.asarray(vclb, dtype=float)
    phit_a = np.asarray(phit, dtype=float)
    c0 = np.asarray(nacl_ppm_to_normality(water_salinity), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        swb = np.where(phit_a > 0.0, vclb_a / phit_a, np.nan)
        denom = np.where(c0 > 0.0, 0.084 * np.power(c0, -0.5) + 0.22, np.nan)
        qv = swb / denom
    if np.size(qv) > 0 and np.isfinite(qv).any():
        logger.debug(
            f"Hill Qv range: {float(np.nanmin(qv)):.3f} - {float(np.nanmax(qv)):.3f} meq/cc"
        )
    return float(qv) if np.ndim(qv) == 0 else qv


def estimate_qv_lavers(phit, a=3.05e-4, b=3.49):
    """Estimate Qv from porosity using the Lavers (1975) empirical equation.

    This method provides a quick estimate of Qv based on a power-law relationship
    with total porosity.

    $$
    Q_v = a\\,\\phi_t^{-b}
    $$

    Args:
        phit (np.ndarray or float): Total porosity [fraction].
        a (float, optional): Empirical constant. Defaults to 3.05e-4.
        b (float, optional): Empirical exponent. Defaults to 3.49.

    Returns:
        np.ndarray or float: Qv in meq/cm³.

    Assumptions:
        - Empirical porosity–``Qv`` regression calibrated on North Sea
          sandstones; porosity in fraction (``v/v``), output ``Qv`` in ``meq/cm³``.
        - Requires local core CEC recalibration outside the calibration basin.

    References:
        Lavers, B.A., Smits, L.J.M., and van Baaren, C. (1975). Some fundamental problems of
        formation evaluation in the North Sea. The Log Analyst, 16(3).
    """
    logger.debug(f"Estimating Qv using Lavers method with a={a}, b={b}")
    qv = a * phit**-b
    logger.debug(f"Lavers Qv range: {qv.min():.3f} - {qv.max():.3f} meq/cc")
    return qv


def estimate_bqv(phit, max_phit_clean_sand, C):
    """Estimate bulk-volume clay-bound water from a clean-sand porosity trend.

    This method relates the reduction in porosity from a clean sand trend to the
    amount of clay-bound water.

    $$
    BQ_v = \\frac{\\phi_{t,clean}^{max} - \\phi_t}{C\\,\\phi_t}
    $$

    Args:
        phit (np.ndarray or float): Total porosity [fraction].
        max_phit_clean_sand (float): Maximum porosity of the clean sand trend.
        C (float): A constant that depends on the clay type.

    Returns:
        np.ndarray or float: Bulk volume of clay-bound water [fraction of bulk volume].

    Note:
        This is a configurable empirical transform; ``C`` must be calibrated for the clay
        type and clean-sand trend. No universal coefficients are implied.

    References:
        Waxman, M.H. and Smits, L.J.M. (1968). Electrical Conductivities in
        Oil-Bearing Shaly Sands. Society of Petroleum Engineers Journal, 8(2), 107-122.
        Clavier, C., Coates, G., and Dumanoir, J. (1984). Theoretical and
        Experimental Bases for the Dual-Water Model for Interpretation of Shaly
        Sands. Society of Petroleum Engineers Journal, 24(2), 153-168.
    """
    return (max_phit_clean_sand - phit) / (C * phit)


def estimate_m_archie(rt, rw, phit):
    """Estimate the apparent cementation exponent (m) using Archie's equation.

    This function inverts Archie's equation in a water-bearing zone (assuming $S_w=1$)
    with $a=1$ to solve for $m$:

    $$
    m = \\frac{\\ln(R_w/R_t)}{\\ln(\\phi_t)}
    $$

    Args:
        rt (np.ndarray or float): True resistivity in a water-bearing zone [ohm.m].
        rw (np.ndarray or float): Formation water resistivity [ohm.m].
        phit (np.ndarray or float): Total porosity [fraction].

    Returns:
        np.ndarray or float: Apparent cementation exponent (m).

    Assumptions:
        - Clean, 100% water-saturated (``Sw = 1``) rock with known ``a`` and
          ``Rw`` (``ohm.m``); ``phit`` in fraction (``v/v``), ``rt`` in ``ohm.m``.

    References:
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in Determining Some
        Reservoir Characteristics. Transactions of the AIME, 146(1), 54-62.
    """
    logger.debug("Estimating apparent m using Archie's equation")
    m = np.log(rw / rt) / np.log(phit)
    logger.debug(f"Apparent m range: {m.min():.3f} - {m.max():.3f}")
    return m


def estimate_m_indonesian(rt, rw, phie, vsh, rsh):
    """Estimate the apparent cementation exponent (m) using the Indonesian model.

    This function inverts the Indonesian saturation equation in a water-bearing
    zone (assuming $S_w=1$) to solve for $m$. It is typically used in shaly intervals.

    $$
    m = \\frac{2}{\\ln(\\phi_e)}
    \\ln\\!\\left[
      R_w^{1/2}
      \\left(
        R_t^{-1/2}
        - \\frac{V_{sh}^{1 - V_{sh}/2}}{R_{sh}^{1/2}}
      \\right)
    \\right]
    $$

    Args:
        rt (np.ndarray or float): True resistivity in a water-bearing zone [ohm.m].
        rw (np.ndarray or float): Formation water resistivity [ohm.m].
        phie (np.ndarray or float): Effective porosity [fraction].
        vsh (np.ndarray or float): Volume of shale [fraction].
        rsh (np.ndarray or float): Resistivity of shale [ohm.m].

    Returns:
        np.ndarray or float: Apparent cementation exponent (m).

    Assumptions:
        - 100% water-saturated (``Sw = 1``) shaly sand with known ``Rw`` and
          ``Rsh`` (``ohm.m``); ``phie`` and ``vsh`` in fraction (``v/v``).

    References:
        Poupon, A., and Leveaux, J. (1971). Evaluation of Water Saturation in Shaly Formations.
        The Log Analyst, 12(4).
    """
    logger.debug("Estimating apparent m using Indonesian model")
    m = (2 / np.log(phie)) * np.log(
        rw**0.5 * ((1 / rt) ** 0.5 - (vsh ** (1 - 0.5 * vsh) / rsh**0.5))
    )
    logger.debug(f"Indonesian apparent m range: {m.min():.3f} - {m.max():.3f}")
    return m


def estimate_m_star(m_apparent, b_parameter, qv, rw, phi):
    """Estimate intrinsic cementation exponent (m*) from apparent Archie m in a shaly water zone.

    Corrects an **apparent** cementation exponent inverted from a 100% water-saturated
    shaly formation ($m_{app}=\\ln(a R_w/R_o)/\\ln(\\phi)$) for excess clay conductivity
    using the Waxman-Smits formation-factor relation:

    $$
    F^* = F(1 + BQ_vR_w), \\qquad
    F = \\phi^{-m_{app}}, \\qquad
    F^* = \\phi^{-m^*}
    $$

    Hence

    $$
    m^* = m_{app} - \\frac{\\ln(1 + BQ_vR_w)}{\\ln(\\phi)}
    $$

    (so $m^* \\geq m_{app}$ when $0 < \\phi < 1$).

    Note:
        Do **not** apply this to an already clean-rock cementation exponent ``m`` and then
        pass the result into ``waxman_smits_saturation`` — doing so algebraically cancels
        the clay-conductivity term $1+BQ_vR_w$ at $S_w=1$.

    Args:
        m_apparent (np.ndarray or float): Apparent Archie cementation exponent inverted from a shaly water leg.
        b_parameter (np.ndarray or float): Waxman-Smits equivalent clay conductance B [S·m²/meq].
        qv (np.ndarray or float): Cation exchange capacity per unit pore volume [meq/cm³].
        rw (np.ndarray or float): Formation water resistivity [ohm.m].
        phi (np.ndarray or float): Total porosity [fraction].

    Returns:
        np.ndarray or float: Intrinsic Waxman-Smits cementation exponent (m*).

    References:
        Waxman, M.H. and Smits, L.J.M. (1968). Electrical Conductivities in Oil-Bearing Shaly Sands.
        Society of Petroleum Engineers Journal, 8(2), 107-122.
    """
    clay_correction_factor = np.maximum(1.0, 1.0 + (b_parameter * qv * rw))
    phi_safe = np.clip(phi, 1e-4, 0.999)

    # F* = F * (1 + B * Qv * Rw)  =>  phi**(-m*) = phi**(-m_app) * clay_correction_factor
    # -m* * ln(phi) = -m_app * ln(phi) + ln(clay_correction_factor)
    # m* = m_app - ln(clay_correction_factor) / ln(phi)
    m_star = m_apparent - np.log(clay_correction_factor) / np.log(phi_safe)

    return m_star


UNIT_A_CONTINUOUS_M_MODELS = frozenset(
    {
        "borai",
        "shell",
        "shell_lucia",
        "lucia",
        "sethi",
        "humble",
        "tixier",
        "unconsolidated",
        "byrnes_cluff",
        "nugent",
        "lucia_vug",
        "rasmus",
    }
)


# provenance: exempt
def is_unit_a_continuous_m_model(method):
    """Return True if a continuous $m(\\phi)$ model is formulated for tortuosity factor $a=1$."""
    return str(method or "calibrated").lower().strip() in UNIT_A_CONTINUOUS_M_MODELS


def estimate_m_borai(phi, min_m=1.0, max_m=3.5):
    """Estimate cementation exponent m using Borai (1987) correlation.

    Formulated for $a=1$ in low-porosity carbonates:

    $$
    m = 2.2 - \\frac{0.035}{\\phi + 0.042}
    $$

    Args:
        phi (np.ndarray or float): Total or effective porosity [fraction].
        min_m (float): Lower clip bound. Default 1.0.
        max_m (float): Upper clip bound. Default 3.5.

    Returns:
        np.ndarray or float: Cementation exponent m.

    Assumptions:
        - Empirical low-porosity carbonate correlation; porosity in fraction
          (``v/v``). Not valid for fractured or highly vuggy intervals.

    References:
        Borai, A.M. (1987). A New Correlation for the Cementation Factor in Low-Porosity
        Carbonates. SPE Formation Evaluation, 2(4), 495-499. https://doi.org/10.2118/14401-PA
    """
    phi_arr = np.asarray(phi, dtype=float)
    m = 2.2 - 0.035 / (np.maximum(phi_arr, 1e-4) + 0.042)
    return np.clip(m, min_m, max_m)


def estimate_m_shell(phi, min_m=1.0, max_m=3.5):
    """Estimate cementation exponent m using the Shell low-porosity carbonate formula.

    Shell-attributed empirical correlation for tight, unfractured carbonates
    (formulated for $a=1$):

    $$
    m = 1.87 + \\frac{0.019}{\\phi}
    $$

    The implementation retains the commonly reported Shell attribution, but no
    primary publication for this exact coefficient pair is identified here.

    Args:
        phi (np.ndarray or float): Total or effective porosity [fraction].
        min_m (float): Lower clip bound. Default 1.0.
        max_m (float): Upper clip bound. Default 3.5.

    Returns:
        np.ndarray or float: Cementation exponent m.

    Assumptions:
        - Empirical low-porosity carbonate cementation exponent formula
          (``m = 1.87 + 0.019 / phi``); porosity ``phi`` is in fraction (``v/v``).
        - Designed for tight, non-fractured, non-vuggy carbonates; breaks down
          as ``phi -> 0`` and should not be used in fractured intervals.

    References:
        Borai, A.M. (1987). A New Correlation for the Cementation Factor in
        Low-Porosity Carbonates. SPE Formation Evaluation, 2(4), 495-499.
        Neustaedter, R.H. (1968). Log Evaluation of Deep Ellenburger Gas Zones.
        SPE Mid-Continent Section, SPE 2071 (Shell formula context).
    """
    phi_arr = np.asarray(phi, dtype=float)
    safe_phi = np.maximum(phi_arr, 0.005)
    m = 1.87 + (0.019 / safe_phi)
    return np.clip(m, min_m, max_m)


# provenance: exempt
def estimate_m_shell_lucia(phi, min_m=1.0, max_m=3.5):
    """Backward-compatible alias for `estimate_m_shell`."""
    return estimate_m_shell(phi, min_m=min_m, max_m=max_m)


def estimate_m_sethi(phi, c1=2.05, c2=1.0, min_m=1.0, max_m=3.5):
    """Estimate cementation exponent m using Sethi (1979) variable-m relation for sandstones.

    For the defaults, the unit-$a$ relation across clean granular sandstones is

    $$
    m = 2.05 - \\phi
    $$

    (numerically matches the Humble $a=1$ equivalent within about 0.01 over
    $\\phi \\in [0.03, 0.38]$). The configurable form is $m=c_1-c_2\\phi$.

    Args:
        phi (np.ndarray or float): Total or effective porosity [fraction].
        c1 (float): Zero-porosity intercept. Defaults to 2.05.
        c2 (float): Porosity slope magnitude. Defaults to 1.0.
        min_m (float): Lower clip bound. Default 1.0.
        max_m (float): Upper clip bound. Default 3.5.

    Returns:
        np.ndarray or float: Cementation exponent m.

    Assumptions:
        - Linear/variable cementation exponent model calibrated for
          sandstones; porosity in fraction (``v/v``), clipped to ``[min_m, max_m]``.

    References:
        Sethi, D.K. (1979). Some Considerations About the Formation Resistivity Factor-Porosity
        Relationships. SPWLA 20th Annual Logging Symposium.
    """
    phi_arr = np.asarray(phi, dtype=float)
    safe_phi = np.clip(phi_arr, 0.0, 0.65)
    m = float(c1) - float(c2) * safe_phi
    return np.clip(m, min_m, max_m)


def estimate_m_humble(phi, a=0.62, m0=2.15, min_m=1.0, max_m=3.5):
    """Estimate the $a=1$ equivalent cementation exponent $m$ from the Winsauer/Humble formula.

    Converts $F=a\\phi^{-m_0}$ into an equivalent unit-tortuosity form
    $F=\\phi^{-m(\\phi)}$:

    $$
    m(\\phi)=m_0-\\frac{\\ln(a)}{\\ln(\\phi)}
    $$

    Defaults to the Humble sandstone parameters ($a=0.62$, $m_0=2.15$).

    Args:
        phi (np.ndarray or float): Total or effective porosity [fraction].
        a (float): Tortuosity factor being absorbed into m(phi). Defaults to 0.62.
        m0 (float): Base Humble cementation exponent. Defaults to 2.15.
        min_m (float): Lower clip bound. Default 1.0.
        max_m (float): Upper clip bound. Default 3.5.

    Returns:
        np.ndarray or float: Equivalent $a=1$ cementation exponent $m$.

    Assumptions:
        - Equivalent ``a = 1`` cementation exponent matching the Humble
          formula (``F = 0.62 / phi^2.15``) for consolidated sandstones;
          porosity in fraction (``v/v``).

    References:
        Winsauer, W.O., Shearin, H.M., Jr., Masson, P.H., and Williams, M. (1952).
        Resistivity of Brine-Saturated Sands in Relation to Pore Geometry.
        AAPG Bulletin, 36(2), 253-277.
    """
    phi_arr = np.asarray(phi, dtype=float)
    safe_phi = np.clip(phi_arr, 0.005, 0.65)
    m = float(m0) - np.log(max(float(a), 1e-6)) / np.log(safe_phi)
    return np.clip(m, min_m, max_m)


def estimate_m_tixier(phi, a=0.81, m0=2.0, min_m=1.0, max_m=3.5):
    """Estimate the $a=1$ equivalent cementation exponent $m$ from the Tixier consolidated sandstone formula.

    Converts $F=a\\phi^{-m_0}$ into an equivalent unit-tortuosity form:

    $$
    m(\\phi)=m_0-\\frac{\\ln(a)}{\\ln(\\phi)}
    $$

    Args:
        phi (np.ndarray or float): Total or effective porosity [fraction].
        a (float): Tortuosity factor being absorbed into m(phi). Defaults to 0.81.
        m0 (float): Base cementation exponent. Defaults to 2.0.
        min_m (float): Lower clip bound. Default 1.0.
        max_m (float): Upper clip bound. Default 3.5.

    Returns:
        np.ndarray or float: Equivalent $a=1$ cementation exponent $m$.

    Assumptions:
        - Equivalent ``a = 1`` cementation exponent matching Tixier's
          sandstone formation factor relation; porosity in fraction (``v/v``).

    References:
        Tixier, M.P. (1949). Evaluation of Permeability from Resistivity Gradient on Electric
        Logs, 17, 113-123.
    """
    return estimate_m_humble(phi, a=a, m0=m0, min_m=min_m, max_m=max_m)


def estimate_m_unconsolidated(phi, c1=1.85, c2=0.8, min_m=1.0, max_m=3.5):
    """Estimate cementation exponent m for unconsolidated / high-porosity loose sandstones.

    Configurable linear screening trend:

    $$
    m = c_1 - c_2\\phi
    $$

    The defaults ($c_1=1.85$, $c_2=0.8$, $a=1$) are a project empirical approximation,
    not a separately sourced literature correlation.

    Args:
        phi (np.ndarray or float): Total or effective porosity [fraction].
        c1 (float): Zero-porosity intercept. Defaults to 1.85.
        c2 (float): Porosity slope magnitude. Defaults to 0.8.
        min_m (float): Lower clip bound. Default 1.0.
        max_m (float): Upper clip bound. Default 3.5.

    Returns:
        np.ndarray or float: Cementation exponent m.

    Assumptions:
        - Applies to clean, unconsolidated, high-porosity sandstones where grain
          packing yields lower cementation exponents than consolidated rocks.
        - Porosity in fraction (``v/v``); calibrate against core formation
          factor measurements when available.

    References:
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in
        Determining Some Reservoir Characteristics. Transactions of the AIME,
        146(1), 54-62.
        Asquith, G. and Krygowski, D. (2004). Basic Well Log Analysis, 2nd ed.,
        AAPG Methods in Exploration 16, Ch. 5.
    """
    return estimate_m_sethi(phi, c1=c1, c2=c2, min_m=min_m, max_m=max_m)


def estimate_m_byrnes_cluff(
    phi, salinity_ppm=35000.0, cap_m=1.95, min_m=1.0, max_m=3.5
):
    """Estimate cementation exponent m using Byrnes & Cluff (2009) tight gas sandstone correlation.

    Models the drop in apparent m below ~10–12% porosity due to slot-like pores and surface
    conductance in tight gas sandstones (formulated for $a=1$), with smooth log-salinity
    interpolation between the published 20,000 and 200,000 ppm NaCl brine trends:

    $$
    m_{20k} = 0.23\\ln(100\\phi) + 1.25,
    \\qquad
    m_{200k} = 0.16\\ln(100\\phi) + 1.57
    $$

    The implementation interpolates these trends in $\\log_{10}(S_{NaCl})$ and caps $m$
    at ``cap_m`` (~1.95)
    at higher porosities where tight sandstones flatten out.

    Args:
        phi (np.ndarray or float): Total or effective porosity [fraction].
        salinity_ppm (float): Formation water NaCl salinity [ppm]. Defaults to 35000.0.
        cap_m (float): Upper plateau for moderate/high porosity. Defaults to 1.95.
        min_m (float): Lower clip bound. Default 1.0.
        max_m (float): Upper clip bound. Default 3.5.

    Returns:
        np.ndarray or float: Cementation exponent m.

    Assumptions:
        - Low-porosity tight gas sandstone correlation dependent on porosity
          (``v/v``) and salinity (``ppm``); calibrate to core when available.

    References:
        Byrnes, A.P., Cluff, R.M., and Webb, J.C. (2009). Analysis of Critical Permeability,
        Capillary Pressure, and Electrical Properties for Mesaverde Tight Gas Sandstones.
    """
    phi_arr = np.asarray(phi, dtype=float)
    safe_phi = np.maximum(phi_arr, 0.005)
    if salinity_ppm is None:
        sal = 35000.0
    elif np.ndim(salinity_ppm) == 0:
        sal_f = float(salinity_ppm)
        sal = max(sal_f if np.isfinite(sal_f) else 35000.0, 100.0)
    else:
        sal_raw = np.asarray(salinity_ppm, dtype=float)
        sal = np.maximum(np.where(np.isfinite(sal_raw), sal_raw, 35000.0), 100.0)
    # Log-linear interpolation between 20,000 ppm (t=0) and 200,000 ppm (t=1)
    t = np.clip((np.log10(sal) - np.log10(20000.0)) / 1.0, 0.0, 1.0)
    slope_ln = 0.23 + (0.16 - 0.23) * t
    intercept_1pct = 1.25 + (1.57 - 1.25) * t
    m = slope_ln * np.log(100.0 * safe_phi) + intercept_1pct
    m = np.minimum(m, float(cap_m))
    return np.clip(m, min_m, max_m)


def estimate_m_nugent(phi, phis=None, matrix_m=2.0, min_m=1.0, max_m=3.5):
    """Estimate cementation exponent m for vuggy carbonates using Nugent (1984).

    The separate-vug bound is $m \\geq 2\\ln(\\phi_s)/\\ln(\\phi_t)$ (formulated
    for $a=1$).

    When sonic (matrix) porosity ``phis`` is lower than total porosity ``phi`` (separate vugs),
    ``m`` rises above ``matrix_m``. Where ``phis`` is unavailable, non-positive, or >= ``phi``,
    returns ``matrix_m``.

    Assumptions:
        - Vuggy carbonate model combining total porosity ``phit`` and sonic
          matrix porosity ``phis`` (both in fraction ``v/v``); assumes
          isolated/non-touching vugs.

    References:
        Nugent, W.H. (1984). Letters to the Editor. The Log Analyst, 25(2).
    """
    phi_arr = np.asarray(phi, dtype=float)
    base_m = float(np.clip(matrix_m, min_m, max_m))
    if phis is None:
        return np.full_like(phi_arr, base_m, dtype=float)
    phis_arr = np.broadcast_to(np.asarray(phis, dtype=float), phi_arr.shape)
    out = np.full_like(phi_arr, base_m, dtype=float)
    valid = (
        np.isfinite(phi_arr)
        & np.isfinite(phis_arr)
        & (phi_arr > 0.005)
        & (phi_arr < 0.99)
        & (phis_arr > 0.005)
        & (phis_arr < phi_arr)
    )
    if np.any(valid):
        m_nug = 2.0 * np.log(phis_arr[valid]) / np.log(phi_arr[valid])
        out[valid] = np.maximum(base_m, m_nug)
    return np.clip(out, min_m, max_m)


def estimate_m_lucia_vug(
    phi, phis=None, phi_vug=None, default_m=2.0, min_m=1.0, max_m=3.5
):
    """Estimate cementation exponent m from Lucia (1983/2007) Separate-Vug Ratio (VPR).

    For the $a=1$ formulation,

    $$
    m = 2.14\\,\\frac{\\phi_{sv}}{\\phi_t} + 1.76
    $$

    Uses ``phi_vug`` directly when provided, else derives
    $\\phi_{sv}=\\max(\\phi-\\phi_s,0)$.
    Falls back to ``default_m`` where neither ``phi_vug`` nor ``phis`` is finite.

    Assumptions:
        - Separate-vug carbonate model based on vug-porosity ratio
          (``v/v``); invalid for touching vugs or open fractures.

    References:
        Lucia, F.J. (1983). Petrophysical Parameters Estimated from Visual Descriptions of
        Carbonate Rocks. Journal of Petroleum Technology, 35(3), 629-637.
    """
    phi_arr = np.asarray(phi, dtype=float)
    base_m = float(np.clip(default_m, min_m, max_m))
    out = np.full_like(phi_arr, base_m, dtype=float)

    if phi_vug is not None:
        sv_arr = np.broadcast_to(np.asarray(phi_vug, dtype=float), phi_arr.shape)
        has_sv = np.isfinite(sv_arr)
    else:
        sv_arr = np.full_like(phi_arr, np.nan, dtype=float)
        has_sv = np.zeros(phi_arr.shape, dtype=bool)

    if phis is not None:
        phis_arr = np.broadcast_to(np.asarray(phis, dtype=float), phi_arr.shape)
        from_phis = (~has_sv) & np.isfinite(phis_arr) & np.isfinite(phi_arr)
        sv_arr = np.where(from_phis, np.maximum(phi_arr - phis_arr, 0.0), sv_arr)
        has_sv = has_sv | from_phis

    valid = has_sv & np.isfinite(phi_arr) & (phi_arr > 0.005)
    if np.any(valid):
        vpr = np.clip(np.maximum(sv_arr[valid], 0.0) / phi_arr[valid], 0.0, 1.0)
        out[valid] = 2.14 * vpr + 1.76
    return np.clip(out, min_m, max_m)


def estimate_m_rasmus(phi, phis=None, default_m=2.0, min_m=1.0, max_m=3.5):
    """Estimate cementation exponent m for fractured carbonates using Rasmus (1983).

    For the $a=1$ formulation,

    $$
    m =
    \\frac{
      \\ln\\!\\left[
        \\phi_s^3 + \\phi_s^2(1 - \\phi_t) + (\\phi_t - \\phi_s)
      \\right]
    }{\\ln(\\phi_t)}
    $$

    Reduces identically to $m=2$ when $\\phi_s=\\phi_t$ (no fractures) and approaches $m=1$
    as fracture porosity $(\\phi_t-\\phi_s)$ dominates. Falls back to ``default_m`` when ``phis``
    is missing or invalid.

    Assumptions:
        - Dual-porosity fractured carbonate model combining total and sonic
          porosity (``v/v``); assumes parallel conductive fracture pathways.

    References:
        Rasmus, J.C. (1983). A Variable Cementation Exponent, M, for Fractured Carbonates.
        The Log Analyst, 24(6), 13-23.
    """
    phi_arr = np.asarray(phi, dtype=float)
    base_m = float(np.clip(default_m, min_m, max_m))
    if phis is None:
        return np.full_like(phi_arr, base_m, dtype=float)
    phis_arr = np.broadcast_to(np.asarray(phis, dtype=float), phi_arr.shape)
    out = np.full_like(phi_arr, base_m, dtype=float)
    valid = (
        np.isfinite(phi_arr)
        & np.isfinite(phis_arr)
        & (phi_arr > 0.005)
        & (phi_arr < 0.99)
        & (phis_arr >= 0.0)
    )
    if np.any(valid):
        pt = phi_arr[valid]
        ps = np.clip(phis_arr[valid], 0.0, pt)
        inner = np.maximum(ps**3 + (ps**2) * (1.0 - pt) + (pt - ps), 1e-12)
        out[valid] = np.log(inner) / np.log(pt)
    return np.clip(out, min_m, max_m)


def compute_continuous_m(
    phi,
    method="calibrated",
    slope=None,
    intercept=None,
    default_m=2.0,
    min_m=1.0,
    max_m=3.5,
    salinity_ppm=35000.0,
    phis=None,
    phi_vug=None,
    m_curve=None,
):
    """Compute continuous depth-by-depth cementation exponent m(phi).

    Supported formulations (all m correlations are for $a=1$ unless noted):
      - ``'calibrated'``: Water-leg linear fit, $m = slope\\,\\phi + intercept$.
      - ``'sethi'``: Sethi (1979), $m=2.05-\\phi$.
      - ``'humble'``: Winsauer/Humble equivalent, $m=2.15-\\ln(0.62)/\\ln(\\phi)$.
      - ``'tixier'``: Tixier equivalent, $m=2.0-\\ln(0.81)/\\ln(\\phi)$.
      - ``'unconsolidated'``: Local linear screening trend, $m=1.85-0.8\\phi$.
      - ``'byrnes_cluff'``: Byrnes & Cluff (2009), salinity-dependent tight-gas sandstone trend.
      - ``'borai'``: Borai (1987), $m=2.2-0.035/(\\phi+0.042)$.
      - ``'shell'`` / ``'shell_lucia'``: Shell-attributed trend, $m=1.87+0.019/\\phi$
        (no primary source identified for this exact coefficient pair).
      - ``'nugent'``: Nugent (1984), vuggy-carbonate bound using PHIS and PHIT.
      - ``'lucia_vug'``: Lucia (1983), $m=2.14(\\phi_{vug}/\\phi)+1.76$.
      - ``'rasmus'``: Rasmus (1983), fractured-carbonate model using PHIS and PHIT.
      - 'curve': External continuous m(z) curve (e.g., Dielectric / NMR M_LOG) with fallback to default_m

    Args:
        phi (np.ndarray or float): Porosity [fraction].
        method (str): Model identifier.
        slope (float, optional): Linear slope for 'calibrated'.
        intercept (float, optional): Linear intercept for 'calibrated'.
        default_m (float): Fallback scalar cementation exponent.
        min_m (float): Lower clip bound.
        max_m (float): Upper clip bound.
        salinity_ppm (float): Water salinity [ppm] used by 'byrnes_cluff'. Defaults to 35000.0.
        phis (np.ndarray, optional): Sonic (matrix) porosity [fraction] for 'nugent', 'lucia_vug', 'rasmus'.
        phi_vug (np.ndarray, optional): Separate-vug porosity [fraction] for 'lucia_vug'.
        m_curve (np.ndarray, optional): External continuous m(z) log curve for 'curve' mode.

    Returns:
        np.ndarray: Continuous cementation exponent array.

    Assumptions:
        - Dispatches depth-by-depth cementation exponent ``m(phi)`` calculation
          in fraction (``v/v``); respects each selected correlation's lithology
          and porosity validity envelope.

    References:
        Sethi, D.K. (1979). Some Considerations About the Formation Resistivity Factor-Porosity
        Relationships. SPWLA 20th Annual Logging Symposium.
        Winsauer, W.O., Shearin, H.M., Jr., Masson, P.H., and Williams, M. (1952).
        Resistivity of Brine-Saturated Sands in Relation to Pore Geometry. AAPG Bulletin, 36(2), 253-277.
        Tixier, M.P. (1949). Evaluation of Permeability from Resistivity Gradient on Electric
        Logs, 17, 113-123.
        Borai, A.M. (1987). A New Correlation for the Cementation Factor in Low-Porosity
        Carbonates. SPE Formation Evaluation, 2(4), 495-499. https://doi.org/10.2118/14401-PA
        Byrnes, A.P., Cluff, R.M., and Webb, J.C. (2009). Analysis of Critical Permeability,
        Capillary Pressure, and Electrical Properties for Mesaverde Tight Gas Sandstones.
        Nugent, W.H. (1984). Letters to the Editor. The Log Analyst, 25(2).
        Lucia, F.J. (1983). Petrophysical Parameters Estimated from Visual Descriptions of
        Carbonate Rocks. Journal of Petroleum Technology, 35(3), 629-637.
        Rasmus, J.C. (1983). A Variable Cementation Exponent, M, for Fractured Carbonates.
        The Log Analyst, 24(6), 13-23.
    """
    phi_arr = np.asarray(phi, dtype=float)
    meth = str(method or "calibrated").lower().strip()
    if meth == "constant":
        return np.full_like(
            phi_arr, float(np.clip(default_m, min_m, max_m)), dtype=float
        )
    elif meth == "curve":
        if m_curve is not None:
            mc = np.broadcast_to(np.asarray(m_curve, dtype=float), phi_arr.shape)
            valid = np.isfinite(mc) & (mc >= 0.5) & (mc <= 5.0)
            return np.clip(np.where(valid, mc, float(default_m)), min_m, max_m)
        return np.full_like(
            phi_arr, float(np.clip(default_m, min_m, max_m)), dtype=float
        )
    elif meth == "nugent":
        return estimate_m_nugent(
            phi_arr, phis=phis, matrix_m=default_m, min_m=min_m, max_m=max_m
        )
    elif meth == "lucia_vug":
        return estimate_m_lucia_vug(
            phi_arr,
            phis=phis,
            phi_vug=phi_vug,
            default_m=default_m,
            min_m=min_m,
            max_m=max_m,
        )
    elif meth == "rasmus":
        return estimate_m_rasmus(
            phi_arr, phis=phis, default_m=default_m, min_m=min_m, max_m=max_m
        )
    elif meth == "borai":
        return estimate_m_borai(phi_arr, min_m=min_m, max_m=max_m)
    elif meth in ("shell_lucia", "shell", "lucia"):
        return estimate_m_shell(phi_arr, min_m=min_m, max_m=max_m)
    elif meth == "sethi":
        return estimate_m_sethi(phi_arr, min_m=min_m, max_m=max_m)
    elif meth == "humble":
        return estimate_m_humble(phi_arr, min_m=min_m, max_m=max_m)
    elif meth == "tixier":
        return estimate_m_tixier(phi_arr, min_m=min_m, max_m=max_m)
    elif meth == "unconsolidated":
        return estimate_m_unconsolidated(phi_arr, min_m=min_m, max_m=max_m)
    elif meth == "byrnes_cluff":
        return estimate_m_byrnes_cluff(
            phi_arr, salinity_ppm=salinity_ppm, min_m=min_m, max_m=max_m
        )
    else:
        s = float(slope) if slope is not None else 0.0
        ic = float(intercept) if intercept is not None else float(default_m)
        calc_m = s * phi_arr + ic
        return np.clip(calc_m, min_m, max_m)


def calibrate_water_leg_m(
    rt,
    rw,
    phit,
    vsh=None,
    rsh=2.0,
    method="archie",
    vsh_cutoff=0.30,
    min_phit=0.03,
    max_phit=0.45,
    a=1.0,
    b_parameter=None,
    qv=None,
    swb=None,
    rwb=None,
):
    """Calibrate cementation exponent (m, m*, or m0) strictly from a 100% water-bearing zone.

    Inverts Archie (for clean water sand), Indonesian (for shaly water sand),
    Waxman-Smits (for intrinsic ``m*`` from apparent water-leg ``m_app``), or
    Dual Water (for intrinsic ``m0`` using ``swb`` and ``rwb``) assuming $S_w=1$.
    Computes distribution metrics and fits the linear regression

    $$
    m = a\\phi_t + b
    $$

    Args:
        rt (np.ndarray): True resistivity in the water leg [ohm.m].
        rw (np.ndarray or float): Water resistivity [ohm.m].
        phit (np.ndarray): Porosity in the water leg [fraction].
        vsh (np.ndarray, optional): Shale volume [fraction]. Defaults to None.
        rsh (float, optional): Shale resistivity [ohm.m]. Defaults to 2.0.
        method (str, optional): 'archie', 'indonesian', 'waxman_smits', or 'dual_water'. Defaults to 'archie'.
        vsh_cutoff (float, optional): Maximum Vsh for clean sand in Archie mode. Defaults to 0.30.
        min_phit (float, optional): Minimum porosity cutoff. Defaults to 0.03.
        max_phit (float, optional): Maximum porosity cutoff. Defaults to 0.45.
        a (float, optional): Tortuosity factor used in the Archie, Indonesian, Waxman-Smits,
            and Dual Water inversions. Non-positive or non-finite values fall back to 1.0. Defaults to 1.0.
        b_parameter (np.ndarray or float, optional): Waxman-Smits clay counterion conductance B
            [S·m²/meq] for ``method='waxman_smits'``. Defaults to None.
        qv (np.ndarray or float, optional): Cation exchange capacity per unit pore volume Qv
            [meq/cm³] for ``method='waxman_smits'``. Defaults to None.
        swb (np.ndarray or float, optional): Clay-bound water saturation [fraction] for ``method='dual_water'``.
            Defaults to None (treated as 0.0).
        rwb (np.ndarray or float, optional): Bound-water resistivity [ohm.m] for ``method='dual_water'``.
            Defaults to None (falls back to ``rw``).

    Returns:
        dict: Calibrated results containing:
            - 'm_points': np.ndarray of valid apparent m
            - 'phi_points': np.ndarray of corresponding porosity
            - 'vsh_points': np.ndarray of corresponding vsh
            - 'mean_m': float (mean apparent m)
            - 'median_m': float (median apparent m)
            - 'p10_m': float
            - 'p90_m': float
            - 'count': int
            - 'slope': float ($a$ in $m=a\\phi_t+b$)
            - 'intercept': float ($b$ in $m=a\\phi_t+b$)
            - 'r2': float

    Assumptions:
        - Regresses apparent cementation exponent strictly over 100%
          water-saturated intervals (``Sw = 1``) using known formation water
          resistivity ``Rw`` (``ohm.m``) and porosity (``v/v``).
        - Hydrocarbon presence or erroneous ``Rw`` biases ``m`` high.

    References:
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in
        Determining Some Reservoir Characteristics. Transactions of the AIME,
        146(1), 54-62.
        Pickett, G.R. (1973). Pattern Recognition as a Means of Formation
        Evaluation. The Log Analyst, 14(4), 3-11.
    """
    rt_arr = np.asarray(rt, dtype=float).ravel()
    phit_arr = np.asarray(phit, dtype=float).ravel()
    rw_arr = np.asarray(rw, dtype=float)
    if rw_arr.ndim == 0:
        rw_arr = np.full_like(rt_arr, float(rw_arr))
    else:
        rw_arr = rw_arr.ravel()
    a = float(a) if np.isfinite(a) and a > 0 else 1.0

    n = len(rt_arr)
    vsh_arr = (
        np.asarray(vsh, dtype=float).ravel()
        if vsh is not None
        else np.zeros(n, dtype=float)
    )

    valid_mask = (
        np.isfinite(rt_arr)
        & (rt_arr > 0)
        & np.isfinite(phit_arr)
        & (phit_arr >= min_phit)
        & (phit_arr <= max_phit)
        & np.isfinite(rw_arr)
        & (rw_arr > 0)
    )

    if method == "archie":
        if vsh is not None:
            valid_mask &= np.isfinite(vsh_arr) & (vsh_arr <= vsh_cutoff)
        calc_m = np.full(n, np.nan, dtype=float)
        calc_m[valid_mask] = np.log(
            a * rw_arr[valid_mask] / rt_arr[valid_mask]
        ) / np.log(phit_arr[valid_mask])
    elif method == "indonesian":
        calc_m = np.full(n, np.nan, dtype=float)
        sh_term = np.clip(vsh_arr, 0.0, 1.0) ** (
            1 - 0.5 * np.clip(vsh_arr, 0.0, 1.0)
        ) / np.sqrt(max(float(rsh), 1e-3))
        diff = (1.0 / np.sqrt(np.maximum(rt_arr, 1e-4))) - sh_term
        diff_mask = valid_mask & (diff > 0)
        calc_m[diff_mask] = (2.0 / np.log(phit_arr[diff_mask])) * np.log(
            np.sqrt(a * rw_arr[diff_mask]) * diff[diff_mask]
        )
        valid_mask = diff_mask
    elif method == "waxman_smits":
        calc_m = np.full(n, np.nan, dtype=float)
        b_arr = (
            np.broadcast_to(np.asarray(b_parameter, dtype=float), (n,)).ravel()
            if b_parameter is not None
            else np.zeros(n, dtype=float)
        )
        qv_arr = (
            np.broadcast_to(np.asarray(qv, dtype=float), (n,)).ravel()
            if qv is not None
            else np.zeros(n, dtype=float)
        )
        ws_valid = (
            valid_mask & np.isfinite(b_arr) & np.isfinite(qv_arr) & (qv_arr >= 0.0)
        )
        if np.any(ws_valid):
            m_app = np.log(a * rw_arr[ws_valid] / rt_arr[ws_valid]) / np.log(
                phit_arr[ws_valid]
            )
            calc_m[ws_valid] = estimate_m_star(
                m_app,
                np.maximum(b_arr[ws_valid], 0.0),
                qv_arr[ws_valid],
                rw_arr[ws_valid],
                phit_arr[ws_valid],
            )
        valid_mask = ws_valid
    elif method == "dual_water":
        calc_m = np.full(n, np.nan, dtype=float)
        swb_arr = (
            np.broadcast_to(np.asarray(swb, dtype=float), (n,)).ravel()
            if swb is not None
            else np.zeros(n, dtype=float)
        )
        rwb_arr = (
            np.broadcast_to(np.asarray(rwb, dtype=float), (n,)).ravel()
            if rwb is not None
            else rw_arr.copy()
        )
        dw_valid = (
            valid_mask & np.isfinite(swb_arr) & np.isfinite(rwb_arr) & (rwb_arr > 0.0)
        )
        if np.any(dw_valid):
            swb_c = np.clip(swb_arr[dw_valid], 0.0, 1.0)
            cw_eff = (1.0 - swb_c) / rw_arr[dw_valid] + swb_c / rwb_arr[dw_valid]
            calc_m[dw_valid] = np.log(a / (rt_arr[dw_valid] * cw_eff)) / np.log(
                phit_arr[dw_valid]
            )
        valid_mask = dw_valid
    elif is_unit_a_continuous_m_model(method):
        calc_m = compute_continuous_m(phit_arr, method=method)
    else:
        calc_m = estimate_m_borai(phit_arr)

    # Filter physical range for m
    phys_mask = valid_mask & np.isfinite(calc_m) & (calc_m >= 1.0) & (calc_m <= 3.5)
    m_pts = calc_m[phys_mask]
    phi_pts = phit_arr[phys_mask]
    vsh_pts = vsh_arr[phys_mask]
    count = int(len(m_pts))

    if count < 3:
        return {
            "m_points": m_pts,
            "phi_points": phi_pts,
            "vsh_points": vsh_pts,
            "mean_m": 2.0,
            "median_m": 2.0,
            "p10_m": 2.0,
            "p90_m": 2.0,
            "count": count,
            "slope": 0.0,
            "intercept": 2.0,
            "r2": 0.0,
        }

    mean_m = float(np.mean(m_pts))
    median_m = float(np.median(m_pts))
    p10_m = float(np.percentile(m_pts, 10))
    p90_m = float(np.percentile(m_pts, 90))

    try:
        slope, intercept = np.polyfit(phi_pts, m_pts, 1)
        pred = slope * phi_pts + intercept
        ss_res = np.sum((m_pts - pred) ** 2)
        ss_tot = np.sum((m_pts - mean_m) ** 2)
        r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
    except Exception:
        slope, intercept, r2 = 0.0, mean_m, 0.0

    return {
        "m_points": m_pts,
        "phi_points": phi_pts,
        "vsh_points": vsh_pts,
        "mean_m": round(mean_m, 3),
        "median_m": round(median_m, 3),
        "p10_m": round(p10_m, 3),
        "p90_m": round(p90_m, 3),
        "count": count,
        "slope": round(float(slope), 3),
        "intercept": round(float(intercept), 3),
        "r2": round(max(0.0, float(r2)), 3),
    }


def qv_phit_xplot(phit, qv):
    """Generate a Qv vs 1/PHIT crossplot.

    This plot is used to analyze the relationship between cation exchange capacity (Qv)
    and porosity, which can help in understanding clay distribution. A best-fit
    straight line is overlaid on the data.

    Args:
        phit (np.ndarray or float): Total porosity [fraction].
        qv (np.ndarray or float): Cation exchange capacity per unit pore volume [meq/cm³].

    Assumptions:
        - Plots core or log-derived ``Qv`` (``meq/cm³``) against ``1 / PHIT``
          (``PHIT`` in fraction ``v/v``) to diagnose constant-CEC trend linearity
          in shaly sands.
        - Assumes clay cation exchange capacity is homogeneous across the interval.

    References:
        Waxman, M.H. and Smits, L.J.M. (1968). Electrical Conductivities in
        Oil-Bearing Shaly Sands. Society of Petroleum Engineers Journal, 8(2), 107-122.
        Juhasz, I. (1981). Normalised Qv — The Key to Shaly Sand Evaluation Using
        the Waxman-Smits Equation in the Absence of Core Data. SPWLA 22nd Annual
        Logging Symposium, Paper Z.
    """
    fig, ax = plt.subplots()
    ax.set_title("Qv vs 1/PHIT")

    # Prepare data for plotting and fitting
    x = 1 / phit
    y = qv

    # Remove non-finite values for a clean fit
    mask = np.isfinite(x) & np.isfinite(y)
    ax.scatter(x[mask], y[mask], marker=".")

    # Fit a straight line using np.polyfit
    m, c = np.polyfit(x[mask], y[mask], 1)
    ax.plot(
        x[mask],
        m * x[mask] + c,
        color="r",
        linestyle="--",
        label=f"y = {m:.2f}x + {c:.2f}",
    )

    ax.set_xlabel("1 / PHIT (frac)")
    ax.set_ylabel("Qv (meq/cc)")
    ax.legend()
    ax.minorticks_on()
    ax.grid(True, which="major", linestyle="--", linewidth="0.5", color="gray")
    ax.grid(True, which="minor", linestyle=":", linewidth="0.3", color="gray")


def cwa_qvn_xplot(rt, phit, qvn, m=2.0, rw=0.2, slope=250):
    """Generate a Cwa vs Qvn plot for shaly sand analysis.

    This plot is used to graphically solve for water saturation in the
    normalized Waxman-Smits (Juhasz) model.

    Args:
        rt (np.ndarray or float): True resistivity of the formation [ohm.m].
        phit (np.ndarray or float): Total porosity [fraction].
        qvn (np.ndarray or float): Normalized Qv.
        m (float, optional): Cementation exponent. Defaults to 2.0.
        rw (float, optional): Formation water resistivity [ohm.m]. Used for the trend line. Defaults to 0.2.
        slope (float, optional): Slope of the interpretation line. Defaults to 250.0.

    Assumptions:
        - Diagnostic water-zone plot of apparent water conductivity ``Cwa``
          (``S/m``) versus normalized ``Qvn`` (dimensionless); linear intercept
          estimates ``Cw = 1/Rw`` and slope reflects ``B * Qv_sh`` in shaly sands.
        - Requires 100% water-saturated points for clean intercept estimation.

    References:
        Juhasz, I. (1981). Normalised Qv — The Key to Shaly Sand Evaluation Using
        the Waxman-Smits Equation in the Absence of Core Data. SPWLA 22nd Annual
        Logging Symposium, Paper Z.
    """
    x = qvn
    y = 1 / (rt * phit**m)
    if len(x) != len(y):
        logger.warning(
            f"Length mismatch between Qvn ({len(x)}) and Cwa ({len(y)}). Plot may be incorrect."
        )

    fig, ax = plt.subplots()
    ax.set_title("Cwa vs Qvn")
    ax.scatter(x, y, marker=".")

    # Add straight line
    x_line = np.linspace(0, 1.0, len(x))
    y_line = 1 / rw + x_line * slope
    ax.plot(x_line, y_line, "r--", label=f"m= {m} \nrw= {rw} \nslope= {slope}")

    ax.set_xlabel("Qvn (meq/cc)")
    ax.set_ylabel("Cwa (1 / ohm.m)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 100)
    ax.minorticks_on()
    ax.grid(True)
    fig.tight_layout()
    ax.legend()
    return fig


def cwa_vclay_phit_xplot(rt, phit, vclay, m=2.0, rw=0.2, slope=250):
    """Generate a Cwa vs Vclay/PHIT ratio plot for shaly sand analysis.

    This plot is used to graphically solve for water saturation in shaly sand models
    where the clay volume to porosity ratio is a key parameter.

    Args:
        rt (np.ndarray or float): True resistivity of the formation [ohm.m].
        phit (np.ndarray or float): Total porosity [fraction].
        vclay (np.ndarray or float): Volume of clay [fraction].
        m (float, optional): Cementation exponent. Defaults to 2.0.
        rw (float, optional): Formation water resistivity [ohm.m]. Used for the trend line. Defaults to 0.2.
        slope (float, optional): Slope of the interpretation line. Defaults to 250.0.

    Assumptions:
        - Diagnostic water-zone plot of apparent water conductivity ``Cwa``
          (``S/m``) versus ``Vclay / PHIT`` (both in fraction ``v/v``); linear
          intercept estimates ``Cw = 1/Rw`` assuming uniform clay properties.
        - Hydrocarbon-bearing points plot below the water trend.

    References:
        Juhasz, I. (1981). Normalised Qv — The Key to Shaly Sand Evaluation Using
        the Waxman-Smits Equation in the Absence of Core Data. SPWLA 22nd Annual
        Logging Symposium, Paper Z.
    """
    logger.debug("Creating Cwa vs Vclay/PHIT ratio plot")

    # Calculate Cwa (Conductivity of water-saturated rock)
    cwa = 1 / (rt * phit**m)

    # Calculate Vclay/PHIT ratio
    vclay_phit_ratio = vclay / phit

    fig, ax = plt.subplots()
    ax.set_title("Cwa vs Vclay/PHIT Ratio")
    ax.scatter(vclay_phit_ratio, cwa, marker=".")

    # Add a trend line for interpretation
    x_line = np.linspace(
        0, np.nanmax(vclay_phit_ratio[np.isfinite(vclay_phit_ratio)]), 100
    )
    y_line = 1 / rw + x_line * slope
    ax.plot(x_line, y_line, "r--", label=f"m= {m} \nrw= {rw} \nslope= {slope}")

    ax.set_xlabel("Vclay / PHIT Ratio")
    ax.set_ylabel("Cwa (1 / ohm.m)")
    ax.minorticks_on()
    ax.grid(True)
    fig.tight_layout()
    ax.legend()
    logger.debug("Cwa vs Vclay/PHIT ratio plot created")


def swirr_xplot(swt, phit, c=0.0125, label="", log_log=False, title=""):
    """Generate a Buckles plot (SWT vs. PHIT) to estimate irreducible water saturation.

    This crossplot helps identify the hyperbolic Buckles trend of irreducible
    water saturation:

    $$
    \\phi_t S_{wirr}=C
    $$

    Args:
        swt (np.ndarray or float): Water saturation [fraction].
        phit (np.ndarray or float): Total porosity [fraction].
        c (float, optional): The Buckles constant ($\\phi_t S_{wirr}$) for the iso-line. Defaults to 0.0125.
        label (str, optional): Label for the scattered data points. Defaults to ''.
        log_log (bool, optional): If True, both axes will be on a logarithmic scale. Defaults to False.
        title (str, optional): Title for the plot. Defaults to ''.

    Assumptions:
        - Log-log Buckles crossplot of ``SWT`` versus ``PHIT`` (both in
          fraction ``v/v``); constant ``BVW = phi * Sw`` hyperbolas assume a
          single rock type at irreducible water saturation.

    References:
        Buckles, R.S. (1965). Correlating and Averaging Connate Water Saturation
        Data. SPE 769-G.
    """
    logger.debug(f"Creating Swirr crossplot with constant c={c}")
    fig, ax = plt.subplots()
    ax.set_title(title)
    sc = ax.scatter(swt, phit, marker=".", label=label)
    if c:
        line_color = sc.get_facecolors()[0]
        line_color[-1] = 0.75
        cphit = np.geomspace(0.0001, 0.4, 30)
        ax.plot(
            c / cphit,
            cphit,
            label=rf"$\phi$ S = {c}",
            color=line_color,
            linestyle="dashed",
        )
    ax.set_ylabel("PHIT (frac)")
    ax.set_ylim(1e-3, 1)
    ax.set_xlabel("SWT (frac)")
    ax.set_xlim(1e-3, 1)
    ax.legend()
    if log_log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.minorticks_on()
    ax.grid(True, which="major", linestyle="--", linewidth="0.5", color="gray")
    ax.grid(True, which="minor", linestyle=":", linewidth="0.3", color="gray")
    fig.tight_layout()
    logger.debug("Swirr crossplot created")


def rt_phit_xplot(rt, phit, m=2, rw=0.01):
    """Generate a log-log Rt vs. PHIT crossplot (transposed Pickett plot).

    Visualizes the log-log relationship between true resistivity (y-axis) and
    total porosity (x-axis) with a single Archie $R_o$ ($S_w=1$) reference line.
    For a true linear-porosity vs. $R_t^{-1/m}$ Hingle plot, use ``hingle_plot``.

    Args:
        rt (np.ndarray or float): True resistivity or deep resistivity log [ohm.m].
        phit (np.ndarray or float): Total porosity [fraction].
        m (float, optional): Cementation exponent for the iso-line. Defaults to 2.0.
        rw (float, optional): Formation water resistivity for the iso-line [ohm.m]. Defaults to 0.01.

    Returns:
        matplotlib.figure.Figure: The generated log-log RT vs PHIT plot.

    Assumptions:
        - Log-log crossplot of true resistivity ``Rt`` (``ohm.m``) versus total
          porosity ``PHIT`` (fraction ``v/v``) based on the Archie equation in
          clean, homogeneous formations with constant ``a``, ``m``, and ``Rw``.
        - Iso-saturation lines assume constant saturation exponent ``n``.

    References:
        Pickett, G.R. (1973). Pattern Recognition as a Means of Formation
        Evaluation. The Log Analyst, 14(4), 3-11.
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in
        Determining Some Reservoir Characteristics. Transactions of the AIME,
        146(1), 54-62.
    """
    fig, ax = plt.subplots()
    ax.set_title("RT vs PHIT")
    ax.scatter(phit, rt, marker=".")

    # Add iso-lines
    phit_i = np.geomspace(1e-2, 1.0, 200)
    rt_i = phit_i ** (-abs(m)) * rw
    ax.plot(phit_i, rt_i, "r--", alpha=0.5, label=f"m= {abs(m)} \nrw= {rw}")

    ax.set_ylabel("RT (ohm.m)")
    ax.set_xlabel("PHIT (frac)")
    ax.loglog()
    ax.set_xlim(1e-2, 1)
    ax.set_ylim(1e-2, 1e2)

    ax.minorticks_on()
    ax.grid(True, which="major", linestyle="--", linewidth="0.5", color="gray")
    ax.grid(True, which="minor", linestyle=":", linewidth="0.3", color="gray")
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda x, pos: (
                "{{:.{:1d}f}}".format(int(np.maximum(-np.log10(x), 0)))
            ).format(x)
        )
    )
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda x, pos: (
                "{{:.{:1d}f}}".format(int(np.maximum(-np.log10(x), 0)))
            ).format(x)
        )
    )
    ax.legend()
    fig.tight_layout()
    return fig


def _hingle_rt_ticks(x_max: float, m: float, min_gap_frac: float = 0.08):
    """Select non-overlapping $R_t$ tick locations on a linear $R_t^{-1/m}$ axis."""
    candidates = [
        np.inf,
        1000.0,
        500.0,
        200.0,
        100.0,
        50.0,
        25.0,
        10.0,
        5.0,
        2.0,
        1.0,
        0.5,
        0.2,
        0.1,
        0.05,
        0.02,
        0.01,
    ]
    min_gap = max(x_max * min_gap_frac, 1e-9)
    positions = []
    labels = []
    last_x = -np.inf
    for rt_val in candidates:
        x_val = 0.0 if np.isinf(rt_val) else float(rt_val) ** (-1.0 / m)
        if x_val > x_max * 1.02:
            continue
        if x_val - last_x < min_gap:
            continue
        positions.append(x_val)
        if np.isinf(rt_val):
            labels.append("∞")
        elif rt_val >= 1:
            labels.append(f"{int(rt_val)}")
        else:
            labels.append(f"{rt_val:g}")
        last_x = x_val
    return positions, labels


def hingle_plot(
    rt,
    poro,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
    rw: float = 0.05,
    poro_type: str = "PHIT",
    matrix_val: Optional[float] = None,
    fluid_val: Optional[float] = None,
    sw_lines=(1.0, 0.5, 0.2),
    color=None,
    title: str = "Hingle Plot",
):
    """Generate a true Hingle plot (linear porosity or porosity log vs. $R_t^{-1/m}$).

    Linearizes Archie's equation as

    $$
    R_t^{-1/m}
    = \\left(\\frac{S_w^n}{aR_w}\\right)^{1/m}\\phi_t
    $$

    When plotted against a raw linear porosity log (``RHOB`` or ``DTC``), the
    iso-Sw rays fan out linearly from the zero-porosity matrix intercept at
    $R_t^{-1/m}=0$ ($R_t\\rightarrow\\infty$), allowing simultaneous QC of matrix
    properties (rho_ma or dt_ma) and formation water resistivity (Rw).

    Args:
        rt (np.ndarray or Sequence[float]): True resistivity log [ohm.m].
        poro (np.ndarray or Sequence[float]): Porosity log (``PHIT``, ``PHIE``,
            ``NPHI`` in v/v) or raw porosity log (``RHOB`` in g/cc, ``DTC`` in us/ft).
        a (float, optional): Tortuosity factor. Defaults to 1.0.
        m (float, optional): Cementation exponent (> 0). Defaults to 2.0.
        n (float, optional): Saturation exponent (> 0). Defaults to 2.0.
        rw (float, optional): Formation water resistivity [ohm.m] (> 0). Defaults to 0.05.
        poro_type (str, optional): Porosity axis type: ``'PHIT'``, ``'PHIE'``,
            ``'NPHI'``, ``'RHOB'``, or ``'DTC'``. Defaults to ``'PHIT'``.
        matrix_val (float, optional): Zero-porosity matrix intercept. Defaults to
            ``0.0`` for porosity logs, ``2.65`` g/cc for ``RHOB``, and
            ``55.5`` us/ft for ``DTC``.
        fluid_val (float, optional): Fluid endpoint corresponding to $\\phi=1$.
            Defaults to ``1.0`` for porosity logs, ``1.0`` g/cc for ``RHOB``,
            and ``189.0`` us/ft for ``DTC``.
        sw_lines (Sequence[float], optional): Iso-Sw lines to draw (fractions in (0, 1]).
            Defaults to ``(1.0, 0.5, 0.2)``.
        color (np.ndarray, optional): Optional array for marker coloring (e.g. VCLAY or GR).
        title (str, optional): Plot title. Defaults to ``'Hingle Plot'``.

    Returns:
        matplotlib.figure.Figure: The generated Hingle plot figure.

    Assumptions:
        - Linearized Archie plot with porosity (fraction ``v/v``) on the y-axis
          and ``Rt^(-1/m)`` (``ohm.m^(-1/m)``) on the x-axis; assumes clean
          formation with constant ``a``, ``m``, ``n``, and ``Rw``.
        - Water-zone points define a straight line passing through zero porosity
          at matrix value and slope proportional to ``(a * Rw)^(-1/m)``.

    References:
        Hingle, A.T. (1959). The Use of Logs in Exploration Problems. Society
        of Exploration Geophysicists (SEG) 29th Annual International Meeting.
        Asquith, G. and Krygowski, D. (2004). Basic Well Log Analysis, 2nd ed.,
        AAPG Methods in Exploration 16, Ch. 5.
    """
    if a <= 0 or m <= 0 or n <= 0 or rw <= 0:
        raise ValueError("Archie parameters a, m, n, and rw must be strictly positive.")

    ptype = poro_type.strip().upper()
    defaults = {
        "PHIT": (0.0, 1.0, "Total Porosity PHIT (v/v)"),
        "PHIE": (0.0, 1.0, "Effective Porosity PHIE (v/v)"),
        "NPHI": (0.0, 1.0, "Neutron Porosity NPHI (v/v)"),
        "RHOB": (2.65, 1.0, "Bulk Density RHOB (g/cc)"),
        "DTC": (55.5, 189.0, "Compressional Slowness DTC (us/ft)"),
    }
    if ptype not in defaults:
        raise ValueError(
            f"Unsupported poro_type '{poro_type}'. Choose from {sorted(defaults)}."
        )

    default_mat, default_fl, y_label = defaults[ptype]
    mat = default_mat if matrix_val is None else float(matrix_val)
    fl = default_fl if fluid_val is None else float(fluid_val)
    if np.isclose(fl, mat):
        raise ValueError("fluid_val and matrix_val must be distinct.")

    rt_arr = np.asarray(rt, dtype=float)
    poro_arr = np.asarray(poro, dtype=float)
    valid = np.isfinite(rt_arr) & (rt_arr > 0) & np.isfinite(poro_arr)
    if ptype in ("PHIT", "PHIE", "NPHI"):
        valid &= poro_arr >= 0

    x_vals = rt_arr[valid] ** (-1.0 / m)
    y_vals = poro_arr[valid]

    logger.debug(
        f"Creating Hingle plot (poro_type={ptype}, a={a}, m={m}, n={n}, rw={rw}, mat={mat}, fl={fl})"
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title(title)

    if color is not None:
        c_arr = np.asarray(color, dtype=float)
        sc = ax.scatter(
            x_vals,
            y_vals,
            c=c_arr[valid],
            cmap="YlGnBu",
            s=14,
            alpha=0.85,
            label="Log Data",
        )
        fig.colorbar(sc, ax=ax, pad=0.02)
    else:
        ax.scatter(
            x_vals, y_vals, marker=".", color="#2563EB", alpha=0.8, label="Log Data"
        )

    # Determine x-axis range robustly so outliers don't crush the reservoir cloud
    phi_ref = 0.40
    x_water_ref = ((1.0 / (a * rw)) ** (1.0 / m)) * phi_ref
    if x_vals.size > 0:
        p98 = float(np.percentile(x_vals, 98))
        x_max = max(p98 * 1.15, x_water_ref * 0.6, 0.1)
    else:
        x_max = max(x_water_ref * 1.1, 1.0)

    # Iso-Sw rays fanning linearly from (x=0, y=mat)
    phi_ray = 0.45
    palette = ["#2563EB", "#D97706", "#16A34A", "#9333EA", "#DC2626"]
    for idx_sw, sw in enumerate(sw_lines):
        if sw <= 0:
            continue
        x_end = ((sw**n) / (a * rw)) ** (1.0 / m) * phi_ray
        y_end = mat + phi_ray * (fl - mat)
        is_ro = np.isclose(sw, 1.0)
        lbl = f"Sw={sw * 100:.0f}% (Ro)" if is_ro else f"Sw={sw * 100:.0f}%"
        ax.plot(
            [0.0, x_end],
            [mat, y_end],
            color=palette[idx_sw % len(palette)],
            linestyle="-" if is_ro else "--",
            linewidth=1.5 if is_ro else 1.2,
            label=lbl,
        )

    if ptype in ("RHOB", "DTC"):
        unit = "g/cc" if ptype == "RHOB" else "us/ft"
        sym = "ρma" if ptype == "RHOB" else "Δtma"
        ax.scatter(
            [0.0],
            [mat],
            marker="D",
            s=45,
            color="#DC2626",
            zorder=5,
            label=f"{sym}={mat:g} {unit}",
        )

    ax.set_xlim(0.0, x_max)
    if ptype == "RHOB":
        y_top = min(
            float(np.nanmin(y_vals)) - 0.05 if y_vals.size else 1.9,
            mat - 0.40 * abs(fl - mat),
        )
        y_bot = max(
            float(np.nanmax(y_vals)) + 0.05 if y_vals.size else 2.95, mat + 0.15
        )
        ax.set_ylim(y_bot, y_top)  # Inverted: porosity increases upward
    elif ptype == "DTC":
        y_bot = min(float(np.nanmin(y_vals)) - 5.0 if y_vals.size else 40.0, mat - 5.0)
        y_top = max(
            float(np.nanmax(y_vals)) + 5.0 if y_vals.size else 130.0,
            mat + 0.40 * (fl - mat),
        )
        ax.set_ylim(y_bot, y_top)
    else:
        y_top = max(float(np.nanmax(y_vals)) * 1.1 if y_vals.size else 0.4, 0.4)
        ax.set_ylim(0.0, min(y_top, 1.0))

    tick_pos, tick_lbl = _hingle_rt_ticks(x_max, m)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl)
    ax.set_xlabel(f"True Resistivity Rt (ohm.m) [linear in Rt^(-1/m), m={m:g}]")
    ax.set_ylabel(y_label)
    ax.grid(True, which="major", linestyle="--", linewidth=0.5, color="gray", alpha=0.6)
    ax.legend(loc="best")
    fig.tight_layout()
    logger.debug("Hingle plot created")
    return fig


def pickett_plot(rt, phit, m=-2, min_rw=0.1, shift=0.2, title="Pickett Plot"):
    """Generate a Pickett plot (log-log of Rt vs. PHIT).

    This plot is a graphical tool to determine the cementation exponent (m),
    formation water resistivity (Rw), and water saturation (Sw) from log data.

    Args:
        rt (np.ndarray or float): True resistivity log [ohm.m].
        phit (np.ndarray or float): Total porosity log [fraction].
        m (float, optional): The slope of the water-bearing line (should be negative). Defaults to -2.
        min_rw (float, optional): The Rw value for the 100% water saturation line. Defaults to 0.1.
        shift (float, optional): Increment to generate other iso-Sw lines. Defaults to 0.2.
        title (str, optional): Title for the plot. Defaults to 'Pickett Plot'.

    Returns:
        matplotlib.figure.Figure: The generated Pickett plot figure.

    Assumptions:
        - Log-log crossplot of porosity (fraction ``v/v``) versus true
          resistivity ``Rt`` (``ohm.m``) assuming Archie clean-rock behavior
          with constant ``a``, ``m``, ``n``, and ``Rw`` across the plotted zone.
        - Slope of the ``Sw = 1`` water line equals ``-1/m`` (or ``-m`` depending
          on axis orientation); shaly sands curve leftward due to excess clay
          conductivity.

    References:
        Pickett, G.R. (1973). Pattern Recognition as a Means of Formation
        Evaluation. The Log Analyst, 14(4), 3-11.
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in
        Determining Some Reservoir Characteristics. Transactions of the AIME,
        146(1), 54-62.
    """
    logger.debug(f"Creating Pickett plot with m={m}, min_rw={min_rw}")
    m = m if m < 0 else -m
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_title(title)
    ax.scatter(rt, phit, marker=".", color="b")
    # Add iso-lines
    phit_i = np.geomspace(1e-2, 1.0, 200)
    for i in np.geomspace(1, 5, num=5):
        c = min_rw + (i - 1) * shift
        sw = round(min_rw / c * 100)
        rt_i = (phit_i**m) * c
        ax.plot(rt_i, phit_i, linestyle="dashed", alpha=0.5, label=f"SW={sw}%")
    # Set up y axis
    ax.set_yscale("log")
    ax.set_ylim(0.01, 1)
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda x, pos: (
                "{{:.{:1d}f}}".format(int(np.maximum(-np.log10(x), 0)))
            ).format(x)
        )
    )
    ax.set_ylabel("PHIT (v/v)")
    # Set up x axis
    ax.set_xscale("log")
    ax.set_xlim(0.01, 1000)
    ax.tick_params(top=True, labeltop=True)
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda x, pos: (
                "{{:.{:1d}f}}".format(int(np.maximum(-np.log10(x), 0)))
            ).format(x)
        )
    )
    ax.set_xlabel("RT (ohm.m)")

    ax.legend()
    ax.minorticks_on()
    ax.grid(True, which="major", linestyle="--", linewidth="0.5", color="gray")
    ax.grid(True, which="minor", linestyle=":", linewidth="0.3", color="gray")
    fig.tight_layout()
    logger.debug("Pickett plot created")
    return fig


def RI_plot(sw, rt, ro):
    """Generate a Resistivity Index (RI) vs. Sw plot from lab data.

    Archie resistivity index and saturation relation:

    $$
    I = \\frac{R_t}{R_o} = S_w^{-n}
    $$

    This log-log plot is used to determine the saturation exponent $n$. The
    slope of the best-fit line is $-n$, and the trend line should pass through
    $(S_w, I)=(1,1)$.

    Args:
        sw (np.ndarray or float): Water saturation from core analysis [fraction].
        rt (np.ndarray or float): True resistivity of the core sample at a given Sw [ohm.m].
        ro (np.ndarray or float): Resistivity of the same core sample when 100% water-saturated [ohm.m].

    Returns:
        None: The function generates a plot but does not return any object.

    Assumptions:
        - Log-log Resistivity Index (``RI = Rt / Ro``) versus water
          saturation ``Sw`` (``v/v``) from laboratory SCAL measurements;
          linear slope ``-n`` assumes Archie power-law saturation behavior.

    References:
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in
        Determining Some Reservoir Characteristics. Transactions of the AIME,
        146(1), 54-62.
    """
    logger.debug("Creating resistivity index plot")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_title("Resistivity Index Plot")
    ax.scatter(sw, rt / ro)
    ax.set_xlim(0.01, 1)
    ax.set_ylim(1, 1000)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("SW")
    ax.set_ylabel("RT/Rw")
    ax.grid(True)
    fig.tight_layout()
    logger.debug("Resistivity index plot created")


def FF_plot(phit, ro, rw):
    """Generate a Formation Factor (FF) vs. Porosity plot from lab data.

    Archie formation-factor relation:

    $$
    F = \\frac{R_o}{R_w} = \\frac{a}{\\phi_t^m}
    $$

    This log-log plot is used to determine tortuosity factor $a$ and
    cementation exponent $m$. The slope of the best-fit line is $-m$, and the
    intercept at $\\phi_t=1$ is $a$.

    Args:
        phit (np.ndarray or float): Porosity from core analysis [fraction].
        ro (np.ndarray or float): Resistivity of the 100% water-saturated core sample [ohm.m].
        rw (np.ndarray or float): Resistivity of the saturating water [ohm.m].

    Returns:
        None: The function generates a plot but does not return any object.

    Assumptions:
        - Log-log Formation Factor (``FF = Ro / Rw``) versus porosity
          ``phi`` (``v/v``) from laboratory core measurements; linear slope
          ``-m`` and intercept ``a`` assume clean, clay-free core plugs.

    References:
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in
        Determining Some Reservoir Characteristics. Transactions of the AIME,
        146(1), 54-62.
    """
    logger.debug("Creating formation factor plot")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.set_title("Formation Factor Plot")
    ax.scatter(phit, ro / rw)
    ax.set_xlim(0.01, 1)
    ax.set_ylim(1, 1000)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("PHIT")
    ax.set_ylabel("Ro/Rw")
    ax.grid(True)
    fig.tight_layout()
    logger.debug("Formation factor plot created")


# ==============================================================================
# Multi-Well Contact & Transition Zone Optimizer (SHM vs. Resistivity & MDT/RFT)
# ==============================================================================


def _gravity_conversion_factor(unit: str = "imperial") -> float:
    """Return hydrostatic pressure gradient conversion factor from g/cc to psi/depth_unit."""
    return 0.433 * 3.28084 if str(unit).strip().lower() in ("metric", "m") else 0.433


def estimate_mdt_fwl(
    pressure_df: pd.DataFrame = None,
    tvdss=None,
    pressure=None,
    fluid_type=None,
    depth_col: str = "TVDSS",
    pressure_col: str = "FORMATION_PRESSURE",
    fluid_col: str = "FLUID_TYPE",
    water_label: str = "WATER",
    hc_label: str = "OIL",
    unit: str = "imperial",
) -> dict:
    """Estimate Free Water Level (FWL) and fluid densities from MDT/RFT formation pressure data.

    Fits linear pressure-depth trends $P(z) = m_w z + c_w$ (aquifer water leg) and
    $P(z) = m_{hc} z + c_{hc}$ (hydrocarbon leg) and solves for their intersection depth
    ($P_c = P_{hc} - P_w = 0$):
      $$\\text{FWL}_{MDT} = \\frac{c_{hc} - c_w}{m_w - m_{hc}}$$

    Args:
        pressure_df (pd.DataFrame, optional): DataFrame containing depth, formation pressure,
            and fluid type columns.
        tvdss (array-like, optional): True vertical depth subsea if `pressure_df` is not provided.
        pressure (array-like, optional): Formation pressure (psi) if `pressure_df` is not provided.
        fluid_type (array-like, optional): Fluid label per pressure point (e.g., `'WATER'`, `'OIL'`, `'GAS'`).
        depth_col (str, optional): Depth column name in `pressure_df`. Defaults to `'TVDSS'`.
        pressure_col (str, optional): Pressure column name in `pressure_df`. Defaults to `'FORMATION_PRESSURE'`.
        fluid_col (str, optional): Fluid type column name in `pressure_df`. Defaults to `'FLUID_TYPE'`.
        water_label (str, optional): Label identifying aquifer water points. Defaults to `'WATER'`.
        hc_label (str, optional): Label identifying hydrocarbon points (e.g., `'OIL'` or `'GAS'`).
            If not found, uses any non-water hydrocarbon points (`'OIL'` or `'GAS'`). Defaults to `'OIL'`.
        unit (str, optional): Depth unit (`'imperial'`/`'ft'` or `'metric'`/`'m'`). Defaults to `'imperial'`.

    Returns:
        dict: Dictionary with keys `'fwl'`, `'pressure_at_fwl'`, `'water_gradient'`, `'hc_gradient'`,
              `'water_intercept'`, `'hc_intercept'`, `'gw'`, and `'ghc'`.

    Assumptions:
        - Formation pressure measurements (``psi`` or consistent pressure unit)
          must be plotted against true vertical depth subsea (``TVDSS``), never
          measured depth (``MD``), with an explicit elevation datum.
        - Assumes hydrostatic equilibrium and linear, constant-density fluid
          gradients within each hydraulically connected reservoir compartment.

    References:
        Dake, L.P. (1978). Fundamentals of Reservoir Engineering. Elsevier,
        Ch. 1.
        Brown, A. (2003). Improved Interpretation of Wireline Pressure Data.
        AAPG Bulletin, 87(2), 295-311.
    """
    if pressure_df is not None:
        d_col = depth_col if depth_col in pressure_df.columns else "DEPTH"
        z = np.asarray(pressure_df[d_col], dtype=float)
        p = np.asarray(pressure_df[pressure_col], dtype=float)
        fl = pressure_df[fluid_col].astype(str).str.upper().to_numpy()
    else:
        if tvdss is None or pressure is None or fluid_type is None:
            raise ValueError(
                "Provide either `pressure_df` or (`tvdss`, `pressure`, `fluid_type`)."
            )
        z = np.asarray(tvdss, dtype=float)
        p = np.asarray(pressure, dtype=float)
        fl = pd.Series(fluid_type).astype(str).str.upper().to_numpy()

    valid = np.isfinite(z) & np.isfinite(p)
    w_mask = valid & (fl == water_label.upper())
    hc_mask = valid & (fl == hc_label.upper())
    if np.sum(hc_mask) < 2:
        hc_mask = valid & np.isin(fl, ["OIL", "GAS", "HC", "CONDENSATE"])

    if np.sum(w_mask) < 2 or np.sum(hc_mask) < 2:
        raise ValueError(
            "At least 2 valid pressure points in both water and hydrocarbon legs are required to fit MDT FWL."
        )

    m_w, c_w = np.polyfit(z[w_mask], p[w_mask], 1)
    m_hc, c_hc = np.polyfit(z[hc_mask], p[hc_mask], 1)

    if np.isclose(m_w, m_hc, atol=1e-6):
        raise ValueError(
            f"Water gradient ({m_w:.4f}) and hydrocarbon gradient ({m_hc:.4f}) are nearly parallel."
        )

    fwl_mdt = float((c_hc - c_w) / (m_w - m_hc))
    p_fwl = float(m_w * fwl_mdt + c_w)
    conv = _gravity_conversion_factor(unit)

    return {
        "fwl": fwl_mdt,
        "pressure_at_fwl": p_fwl,
        "water_gradient": float(m_w),
        "hc_gradient": float(m_hc),
        "water_intercept": float(c_w),
        "hc_intercept": float(c_hc),
        "gw": float(m_w / conv),
        "ghc": float(m_hc / conv),
    }


def _normalize_shm_params_map(shm_params, model: str = "leverett_j") -> dict:
    """Normalize `shm_params` into a lookup dict `{rock_flag_key: param_dict}`, `'default'` fallback, and `'poor_rock'`."""
    model_clean = model.strip().lower()
    is_skelt = model_clean in ("skelt_harrison", "skelt")
    is_cuddy = model_clean == "cuddy"
    is_choo = model_clean in ("choo", "choo_shf")

    # Very poor rock parameters (tight / non-reservoir rock where Sw -> 1.0, BVO -> 0)
    if is_skelt:
        poor_p = {"a": 0.0, "b": 100.0, "c": 1.5, "d": 2.0, "swirr": 0.95}
    elif is_cuddy:
        poor_p = {"a": 0.50, "b": 0.05, "swirr": 0.95}
    elif is_choo:
        poor_p = {"b0": 0.4, "swirr": 0.95}
    else:
        poor_p = {"a": 2.50, "b": 0.80, "swirr": 0.90}

    if shm_params is None:
        default_p = (
            {"a": 0.85, "b": 35.0, "c": 1.5, "d": 2.0, "swirr": 0.0}
            if is_skelt
            else (
                {"a": 0.12, "b": 0.40, "swirr": 0.0}
                if is_cuddy
                else (
                    {"b0": 0.4, "swirr": 0.0}
                    if is_choo
                    else {"a": 0.15, "b": 1.5, "swirr": 0.0}
                )
            )
        )
        return {"default": default_p, "poor_rock": poor_p, "by_rock": {}}

    # Case 1: List of dicts (e.g., output of core_analysis.auto_j_params)
    if isinstance(shm_params, list):
        by_rock = {}
        for item in shm_params:
            if isinstance(item, dict) and "ROCK_FLAG" in item:
                rf_val = item["ROCK_FLAG"]
                by_rock[str(rf_val)] = item
                try:
                    by_rock[int(float(rf_val))] = item
                    by_rock[float(rf_val)] = item
                except Exception:
                    pass
        default_item = (
            shm_params[len(shm_params) // 2] if shm_params else {"a": 0.15, "b": 1.5}
        )
        return {"default": default_item, "poor_rock": poor_p, "by_rock": by_rock}

    # Case 2: Dict
    if isinstance(shm_params, dict):
        # Single global parameter dict: e.g. {"a": 0.15, "b": 1.5} or {"b0": 0.4} for Choo
        if ("a" in shm_params and "b" in shm_params) or (
            is_choo and "b0" in shm_params
        ):
            return {"default": shm_params, "poor_rock": poor_p, "by_rock": {}}

        # Mapping of rock_flag -> dict or tuple
        by_rock = {}
        default_item = None
        for k, v in shm_params.items():
            if isinstance(v, (tuple, list)):
                if is_skelt and len(v) >= 4:
                    p_dict = {
                        "a": float(v[0]),
                        "b": float(v[1]),
                        "c": float(v[2]),
                        "d": float(v[3]),
                        "swirr": float(v[4]) if len(v) > 4 else 0.0,
                    }
                else:
                    p_dict = {
                        "a": float(v[0]),
                        "b": float(v[1]),
                        "swirr": float(v[2]) if len(v) > 2 else 0.0,
                    }
            elif isinstance(v, dict):
                p_dict = v
            else:
                continue

            if default_item is None:
                default_item = p_dict
            by_rock[str(k)] = p_dict
            try:
                by_rock[int(float(k))] = p_dict
                by_rock[float(k)] = p_dict
            except Exception:
                pass

        numeric_keys = sorted(
            [k for k in by_rock.keys() if str(k).replace(".", "", 1).isdigit()],
            key=lambda x: float(x),
        )
        if numeric_keys:
            default_item = by_rock[numeric_keys[len(numeric_keys) // 2]]

        return {
            "default": default_item or {"a": 0.15, "b": 1.5},
            "poor_rock": poor_p,
            "by_rock": by_rock,
        }

    # Case 3: Tuple/sequence of parameters (a, b) or (a, b, c, d)
    if isinstance(shm_params, (tuple, list)):
        if is_skelt and len(shm_params) >= 4:
            return {
                "default": {
                    "a": float(shm_params[0]),
                    "b": float(shm_params[1]),
                    "c": float(shm_params[2]),
                    "d": float(shm_params[3]),
                },
                "poor_rock": poor_p,
                "by_rock": {},
            }
        return {
            "default": {"a": float(shm_params[0]), "b": float(shm_params[1])},
            "poor_rock": poor_p,
            "by_rock": {},
        }

    raise ValueError(f"Unsupported shm_params format: {type(shm_params)}")


def _extract_rock_param_arrays(
    n: int,
    rock_flag_arr: np.ndarray = None,
    shm_params=None,
    model: str = "leverett_j",
    non_reservoir_flags=None,
):
    """Map per-sample rock flags to parameter arrays (`a`, `b`, `c`, `d`, `swirr`, `is_non_res`)."""
    norm_map = _normalize_shm_params_map(shm_params, model=model)
    default_p = norm_map["default"]
    poor_p = norm_map.get("poor_rock", default_p)
    by_rock = norm_map["by_rock"]

    a_arr = np.full(n, float(default_p.get("a", 0.15)), dtype=float)
    b_arr = np.full(n, float(default_p.get("b", 1.5)), dtype=float)
    c_arr = np.full(n, float(default_p.get("c", 1.5)), dtype=float)
    d_arr = np.full(n, float(default_p.get("d", 1.5)), dtype=float)
    swirr_arr = np.full(n, float(default_p.get("swirr", 0.0)), dtype=float)
    is_non_res = np.zeros(n, dtype=bool)

    non_res_set = set()
    if non_reservoir_flags is not None:
        if np.isscalar(non_reservoir_flags):
            non_res_set.add(non_reservoir_flags)
        else:
            non_res_set.update(non_reservoir_flags)

    if rock_flag_arr is not None and (len(by_rock) > 0 or len(non_res_set) > 0):
        # Iterate over unique rock flags (typically 2-10 values) instead of all N depth rows
        # to turn O(N * K_evals) Python loops during optimize_fwl into vectorized NumPy masks.
        rf_arr = np.asarray(rock_flag_arr)
        unique_flags = pd.unique(rf_arr)
        for uval in unique_flags:
            if pd.isna(uval):
                continue
            mask = rf_arr == uval
            if uval in non_res_set:
                is_non_res[mask] = True
                if "a" in poor_p:
                    a_arr[mask] = float(poor_p["a"])
                if "b" in poor_p:
                    b_arr[mask] = float(poor_p["b"])
                if "c" in poor_p:
                    c_arr[mask] = float(poor_p["c"])
                if "d" in poor_p:
                    d_arr[mask] = float(poor_p["d"])
                swirr_arr[mask] = float(poor_p.get("swirr", 0.95))
                continue
            if len(by_rock) == 0:
                continue
            p = by_rock.get(uval)
            if p is None:
                p = by_rock.get(str(uval))
            if p is None:
                try:
                    p = by_rock.get(int(float(uval)))
                except Exception:
                    p = None
            if p is None:
                # No specific SCAL fit for this rock type; keep representative reservoir default parameters
                continue
            if "a" in p:
                a_arr[mask] = float(p["a"])
            if "b" in p:
                b_arr[mask] = float(p["b"])
            if "c" in p:
                c_arr[mask] = float(p["c"])
            if "d" in p:
                d_arr[mask] = float(p["d"])
            if "swirr" in p:
                swirr_arr[mask] = float(p["swirr"])

    return a_arr, b_arr, c_arr, d_arr, swirr_arr, is_non_res


def predict_sw_shm(
    df: pd.DataFrame = None,
    fwl: float | dict = None,
    model: str = "leverett_j",
    shm_params=None,
    depth=None,
    phit=None,
    perm=None,
    phie=None,
    rock_flag=None,
    swirr=None,
    ift: float = 30.0,
    theta: float = 30.0,
    gw: float = 1.05,
    ghc: float = 0.80,
    depth_col: str = "DEPTH",
    phit_col: str = "PHIT",
    perm_col: str = "PERM",
    phie_col: str = None,
    rock_flag_col: str = "ROCK_FLAG",
    well_col: str = "WELL_NAME",
    non_reservoir_flags=None,
    unit: str = "imperial",
    clip: bool = True,
) -> np.ndarray | pd.Series:
    """Predict Saturation-Height Model water saturation ($S_{w,SHM}$) using Leverett-$J$, Skelt-Harrison, or Cuddy.

    Supports single-well and multi-well evaluation, global or per-well `fwl` dictionaries,
    and rock-type (`ROCK_FLAG` / FZI) specific capillary parameters.

    The implemented relationships are

    $$
    J = C_J\\,
    \\frac{P_c}{\\sigma |\\cos\\theta|}
    \\sqrt{\\frac{k}{\\phi_t}},
    \\qquad
    S_{wn} = \\left(\\frac{a}{J}\\right)^{1/b},
    \\qquad
    S_w = S_{wirr} + (1-S_{wirr})S_{wn}
    $$

    for Leverett-$J$, and

    $$
    S_w = 1 - A\\exp\\!\\left[-\\left(\\frac{B}{h+D}\\right)^C\\right]
    $$

    for Skelt-Harrison. Cuddy's parameterization is

    $$
    \\mathrm{BVW} = \\phi_t S_w = a P_c^{-b},
    \\qquad
    S_w = \\frac{a}{P_c^b\\phi_t}
    $$

    Args:
        df (pd.DataFrame, optional): Input well log DataFrame. If None, arrays (`depth`, `phit`,
            `perm`, etc.) must be provided directly.
        fwl (float or dict): Free Water Level in true vertical depth (scalar float, or dict mapping
            well name to well FWL).
        model (str, optional): Saturation-height formulation:
            - `'leverett_j'` (or `'j'`): Leverett-$J$ capillary scaling and power-law $J(S_{wn})$.
            - `'skelt_harrison'` (or `'skelt'`): Four-parameter Skelt-Harrison profile.
            - `'cuddy'`: Cuddy's bulk-volume-water power law.
            - `'choo'` (or `'choo_shf'`): Choo (2010) dual-water analytical SHF (total-porosity basis).
            Defaults to `'leverett_j'`.
        shm_params (dict, list[dict], or tuple, optional): Model parameters:
            - For `'leverett_j'`: `{'a': 0.15, 'b': 1.5}` or list of per-rock-type dicts from `auto_j_params`.
            - For `'skelt_harrison'`: `{'a': 0.85, 'b': 35.0, 'c': 1.5, 'd': 2.0}` or per-rock-type mapping.
            - For `'cuddy'`: `{'a': 0.12, 'b': 0.65}`.
            - For `'choo'`: `{'b0': 0.4}`.
        depth (array-like, optional): TVD / TVDSS array if `df` is None.
        phit (array-like, optional): Total porosity (frac) array if `df` is None.
        perm (array-like, optional): Permeability (mD) array if `df` is None.
        phie (array-like, optional): Effective porosity (frac) array for CBW conversion to $S_{wt}$.
        rock_flag (array-like, optional): Discrete rock type flag array if `df` is None.
        swirr (float or array-like, optional): Irreducible water saturation fraction to un-normalize
            $S_{wn} \\to S_w = S_{wirr} + (1 - S_{wirr}) S_{wn}$. Defaults to None.
        ift (float, optional): Reservoir interfacial tension (dynes/cm). Defaults to 30.0.
        theta (float, optional): Reservoir contact angle (degrees). Defaults to 30.0.
        gw (float, optional): Formation water density (g/cc). Defaults to 1.05.
        ghc (float, optional): Hydrocarbon density (g/cc). Defaults to 0.80.
        depth_col (str, optional): Depth column in `df` (tries `'TVDSS'`, `'TVD'`, `'DEPTH'`).
            Defaults to `'DEPTH'`.
        phit_col (str, optional): Porosity column in `df`. Defaults to `'PHIT'`.
        perm_col (str, optional): Permeability column in `df` (falls back to `'CPERM'`).
            Defaults to `'PERM'`.
        phie_col (str, optional): Optional effective porosity column in `df`. Defaults to None.
        rock_flag_col (str, optional): Rock type column in `df`. Defaults to `'ROCK_FLAG'`.
        well_col (str, optional): Well name column in `df` when `fwl` is a dict. Defaults to `'WELL_NAME'`.
        non_reservoir_flags (list or int, optional): Rock flag values representing non-reservoir
            shale/tight intervals where $S_{w,SHM}$ is forced to 1.0. Defaults to None.
        unit (str, optional): `'imperial'`/`'ft'` or `'metric'`/`'m'`. Defaults to `'imperial'`.
        clip (bool, optional): Clip $S_{w,SHM}$ to $[0.0, 1.0]$ and enforce 1.0 at/below FWL.
            Defaults to True.

    Returns:
        pd.Series or np.ndarray: Predicted water saturation $S_{w,SHM}$ (frac).

    References:
        Leverett, M.C. (1941). Capillary Behavior in Porous Solids. Transactions of the AIME,
        142, 152-169.
        Choo, C.F. (2010). State-of-the-Art Permeability Determination from Well Logs to
        Predict Drainage Capillary Water Saturation in Clastic Rocks. SPWLA 51st Annual
        Logging Symposium, Perth, Australia, paper SPWLA-2010-68417.

    Note:
        Skelt-Harrison and Cuddy are empirical parameterizations. Their coefficients must be
        fitted to representative SCAL or log data; this module does not claim universal
        coefficients or a primary publication for the forms.
    """
    if fwl is None:
        raise ValueError("`fwl` (Free Water Level) must be provided to predict_sw_shm.")

    return_series = False
    series_index = None

    if df is not None:
        return_series = True
        series_index = df.index
        d_col = depth_col
        if d_col not in df.columns:
            for cand in ("TVDSS", "TVD", "DEPTH", "depth", "tvdss"):
                if cand in df.columns:
                    d_col = cand
                    break
        depth_arr = np.asarray(df[d_col], dtype=float)
        phit_arr = (
            np.asarray(df[phit_col], dtype=float)
            if phit_col in df.columns
            else np.full(len(df), 0.15, dtype=float)
        )
        p_col = (
            perm_col
            if perm_col in df.columns
            else ("CPERM" if "CPERM" in df.columns else None)
        )
        perm_arr = (
            np.asarray(df[p_col], dtype=float)
            if p_col is not None
            else np.full(len(df), 10.0, dtype=float)
        )
        phie_arr = (
            np.asarray(df[phie_col], dtype=float)
            if (phie_col and phie_col in df.columns)
            else None
        )
        rf_arr = (
            df[rock_flag_col].to_numpy()
            if rock_flag_col in df.columns
            else (np.asarray(rock_flag) if rock_flag is not None else None)
        )
        if isinstance(fwl, dict) and well_col in df.columns:
            default_fwl = float(next(iter(fwl.values())))
            fwl_arr = (
                df[well_col]
                .map(lambda w: float(fwl.get(w, default_fwl)))
                .to_numpy(dtype=float)
            )
        else:
            fwl_arr = np.full(
                len(df),
                float(next(iter(fwl.values())) if isinstance(fwl, dict) else fwl),
                dtype=float,
            )
    else:
        if depth is None:
            raise ValueError(
                "Either `df` or `depth` must be provided to predict_sw_shm."
            )
        if isinstance(depth, pd.Series):
            return_series = True
            series_index = depth.index
        depth_arr = np.asarray(depth, dtype=float)
        n_pts = len(depth_arr)
        phit_arr = (
            np.broadcast_to(np.asarray(phit, dtype=float), (n_pts,))
            if phit is not None
            else np.full(n_pts, 0.15, dtype=float)
        )
        perm_arr = (
            np.broadcast_to(np.asarray(perm, dtype=float), (n_pts,))
            if perm is not None
            else np.full(n_pts, 10.0, dtype=float)
        )
        phie_arr = (
            np.broadcast_to(np.asarray(phie, dtype=float), (n_pts,))
            if phie is not None
            else None
        )
        rf_arr = np.asarray(rock_flag) if rock_flag is not None else None
        fwl_arr = np.broadcast_to(np.asarray(fwl, dtype=float), (n_pts,))

    n = len(depth_arr)
    a_arr, b_arr, c_arr, d_arr, swirr_map_arr, is_non_res = _extract_rock_param_arrays(
        n,
        rock_flag_arr=rf_arr,
        shm_params=shm_params,
        model=model,
        non_reservoir_flags=non_reservoir_flags,
    )

    if swirr is not None:
        if isinstance(swirr, str) and df is not None and swirr in df.columns:
            swirr_use = np.asarray(df[swirr], dtype=float)
        else:
            swirr_use = np.broadcast_to(np.asarray(swirr, dtype=float), (n,))
    else:
        swirr_use = swirr_map_arr

    model_clean = model.strip().lower()
    conv = _gravity_conversion_factor(unit)
    h = np.maximum(fwl_arr - depth_arr, 0.0)

    if model_clean in ("leverett_j", "j"):
        pc = h * (gw - ghc) * conv
        ift_arr = np.broadcast_to(np.asarray(ift, dtype=float), (n,))
        denom = np.maximum(ift_arr * abs(np.cos(np.radians(theta))), 1e-9)
        j_val = (
            Config.LEVERETT_J_CONST
            * (pc / denom)
            * np.sqrt(np.maximum(perm_arr, 0.0) / np.maximum(phit_arr, 1e-6))
        )
        b_abs = np.maximum(np.abs(b_arr), 1e-6)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            swn = np.where(
                (h > 0) & (j_val > 0) & (a_arr > 0) & (perm_arr > 0) & (phit_arr > 0),
                (a_arr / j_val) ** (1.0 / b_abs),
                1.0,
            )
        sw_pred = swirr_use + (1.0 - swirr_use) * swn
    elif model_clean in ("skelt_harrison", "skelt"):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            sw_pred = 1.0 - a_arr * np.exp(
                -((b_arr / np.maximum(h + d_arr, 1e-6)) ** c_arr)
            )
        if np.any(swirr_use > 0):
            sw_pred = np.maximum(sw_pred, swirr_use)
    elif model_clean == "cuddy":
        b_abs = np.maximum(np.abs(b_arr), 1e-6)
        pc = h * (gw - ghc) * conv
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            sw_pred = np.where(
                (h > 0) & (pc > 0) & (phit_arr > 0),
                a_arr / ((pc**b_abs) * np.maximum(phit_arr, 1e-6)),
                1.0,
            )
        if np.any(swirr_use > 0):
            sw_pred = np.maximum(sw_pred, swirr_use)
    elif model_clean in ("choo", "choo_shf"):
        from quick_pp.core_analysis import sw_shf_choo

        norm_choo = _normalize_shm_params_map(shm_params, model="choo")
        b0_val = float(norm_choo["default"].get("b0", 0.4))
        pe_use = phie_arr if phie_arr is not None else phit_arr
        sw_pred = np.asarray(
            sw_shf_choo(
                perm=perm_arr,
                phit=phit_arr,
                phie=pe_use,
                depth=depth_arr,
                fwl=fwl_arr,
                ift=ift,
                theta=theta,
                gw=gw,
                ghc=ghc,
                b0=b0_val,
                unit=unit,
            ),
            dtype=float,
        )
    else:
        raise ValueError(
            f"Unsupported SHM model '{model}'. Choose from 'leverett_j', 'skelt_harrison', 'cuddy', or 'choo'."
        )

    if phie_arr is not None and model_clean not in ("choo", "choo_shf"):
        swb = np.clip(1.0 - (phie_arr / np.maximum(phit_arr, 1e-6)), 0.0, 1.0)
        sw_pred = sw_pred * (1.0 - swb) + swb

    sw_pred = np.where(is_non_res | (fwl_arr - depth_arr <= 0), 1.0, sw_pred)
    if clip:
        sw_pred = np.clip(sw_pred, 0.0, 1.0)

    if return_series:
        return pd.Series(sw_pred, index=series_index, name="SW_SHM")
    return sw_pred


calc_sw_shm = predict_sw_shm


def analyze_transition_zone(
    fwl: float,
    model: str = "leverett_j",
    shm_params=None,
    phit: float | np.ndarray = 0.18,
    perm: float | np.ndarray = 50.0,
    ift: float = 30.0,
    theta: float = 30.0,
    gw: float = 1.05,
    ghc: float = 0.80,
    swirr: float = 0.0,
    sw_owc_threshold: float = 0.95,
    sw_ttz_tol: float = 0.05,
    unit: str = "imperial",
) -> dict:
    """Compute theoretical capillary entry height (OWC), Top of Transition Zone (TTZ), and thickness.

    For a given Free Water Level (`fwl`), rock quality ($\\phi_t, k$), and fluid properties:
      - **Free Water Level (`fwl`)**: Depth where capillary pressure $P_c = 0$.
      - **Oil-Water / Hydrocarbon-Water Contact (`owc`)**: Depth where capillary pressure equals
        the pore-throat displacement / entry pressure $P_{ce}$ (for Leverett-$J$, $J_{entry} = a$ at
        $S_{wn} = 1.0$; for Skelt-Harrison, depth where $S_{w,SHM} = S_{w,owc}$).
      - **Top of Transition Zone (`ttz`)**: Depth above which water saturation reaches within
        `sw_ttz_tol` of irreducible water saturation ($S_{wn} \\le \\text{sw\\_ttz\\_tol}$).
      - **Transition Zone Thickness (`transition_zone_thickness`)**: $\\text{OWC} - \\text{TTZ}$.
      - **Capillary Fringe / Threshold Height (`capillary_entry_height`)**: $\\text{FWL} - \\text{OWC}$.

    Args:
        fwl (float): Free Water Level in true vertical depth (ft or m).
        model (str, optional): `'leverett_j'`, `'skelt_harrison'`, or `'choo'`. Defaults to `'leverett_j'`.
        shm_params (dict, list, or tuple, optional): SHM parameters.
        phit (float or array-like, optional): Representative reservoir porosity (frac). Defaults to 0.18.
        perm (float or array-like, optional): Representative reservoir permeability (mD). Defaults to 50.0.
        ift (float, optional): Interfacial tension (dynes/cm). Defaults to 30.0.
        theta (float, optional): Contact angle (degrees). Defaults to 30.0.
        gw (float, optional): Water density (g/cc). Defaults to 1.05.
        ghc (float, optional): Hydrocarbon density (g/cc). Defaults to 0.80.
        swirr (float, optional): Irreducible water saturation fraction. Defaults to 0.0.
        sw_owc_threshold (float, optional): Saturation threshold defining OWC for Skelt-Harrison.
            Defaults to 0.95.
        sw_ttz_tol (float, optional): Normalized saturation tolerance above $S_{wirr}$ defining
            the Top of Transition Zone (TTZ). Defaults to 0.05.
        unit (str, optional): `'imperial'`/`'ft'` or `'metric'`/`'m'`. Defaults to `'imperial'`.

    Returns:
        dict: Dictionary containing `'fwl'`, `'owc'`, `'ttz'`, `'capillary_entry_height'`,
              `'transition_zone_thickness'`, and `'total_height_to_ttz'`.

    Assumptions:
        - Hydrostatic capillary–gravity equilibrium above Free Water Level
          (``TVDSS`` datum): ``Pc = (gw - ghc) * HAFWL``.
        - Assumes homogeneous wettability, interfacial tension, and fluid
          density contrast across the transition zone.

    References:
        Leverett, M.C. (1941). Capillary Behavior in Porous Solids. Transactions
        of the AIME, 142(1), 152-169.
    """
    norm_map = _normalize_shm_params_map(shm_params, model=model)
    p = norm_map["default"]
    model_clean = model.strip().lower()
    conv = _gravity_conversion_factor(unit)
    ghc_rep = float(np.nanmedian(ghc)) if not np.isscalar(ghc) else float(ghc)
    ift_rep = float(np.nanmedian(ift)) if not np.isscalar(ift) else float(ift)
    delta_rho_grad = max((gw - ghc_rep) * conv, 1e-6)

    phi_rep = float(np.nanmedian(phit)) if not np.isscalar(phit) else float(phit)
    perm_rep = float(np.nanmedian(perm)) if not np.isscalar(perm) else float(perm)
    phi_rep = max(phi_rep, 1e-4)
    perm_rep = max(perm_rep, 1e-4)

    if model_clean in ("leverett_j", "j"):
        a = max(float(p.get("a", 0.15)), 1e-6)
        b = max(abs(float(p.get("b", 1.5))), 1e-3)
        denom = float(ift_rep) * abs(np.cos(np.radians(theta)))
        rqi_term = Config.LEVERETT_J_CONST * np.sqrt(perm_rep / phi_rep)

        # Entry capillary pressure at Swn = 1.0 -> J_entry = a
        pce = (a * denom) / max(rqi_term, 1e-9)
        h_entry = float(pce / delta_rho_grad)

        # Top of transition zone at Swn_top = clip(sw_ttz_tol, 0.01, 0.5)
        swn_top = float(np.clip(sw_ttz_tol, 0.02, 0.50))
        j_top = a * (swn_top ** (-b))
        pc_top = (j_top * denom) / max(rqi_term, 1e-9)
        h_top = float(pc_top / delta_rho_grad)
    elif model_clean in ("choo", "choo_shf"):
        from quick_pp.core_analysis import CHOO_SWB_MIN

        b0 = max(float(p.get("b0", 0.4)), 1e-3)
        swb_rep = float(np.clip(p.get("swb_rep", 0.05), CHOO_SWB_MIN, 0.90))
        log_inv = float(np.log10(1.0 + 1.0 / swb_rep))
        je = float(10.0 ** ((2.0 * b0 - 1.0) * log_inv + np.log10(1.0 + swb_rep)))
        b_exp = max(float(b0 * log_inv / 3.0), 1e-4)
        denom = float(ift_rep) * max(abs(np.cos(np.radians(theta))), 1e-6)
        rqi_term = Config.LEVERETT_J_CONST * np.sqrt(perm_rep / phi_rep)

        # Entry J at Sw = 1.0 -> J_entry = Je^(1/b)
        j_entry = float(je ** (1.0 / b_exp))
        pce = (j_entry * denom) / max(rqi_term, 1e-9)
        h_entry = float(max(pce / delta_rho_grad, 0.0))

        sw_top = float(
            np.clip(
                swb_rep + float(np.clip(sw_ttz_tol, 0.02, 0.50)) * (1.0 - swb_rep),
                swb_rep + 0.01,
                0.95,
            )
        )
        j_top = float((je / sw_top) ** (1.0 / b_exp))
        pc_top = (j_top * denom) / max(rqi_term, 1e-9)
        h_top = float(max(pc_top / delta_rho_grad, h_entry))
    else:
        a = float(np.clip(p.get("a", 0.85), 0.05, 0.999))
        b = max(float(p.get("b", 35.0)), 1e-3)
        c = max(float(p.get("c", 1.5)), 1e-3)
        d = float(p.get("d", 2.0))

        # Solve 1 - a * exp(-((b / (h + d)) ^ c)) = sw_target
        def _solve_h_skelt(sw_target: float) -> float:
            ratio = np.clip((1.0 - sw_target) / a, 1e-6, 1.0 - 1e-6)
            neg_ln = max(-np.log(ratio), 1e-9)
            h_val = (b / (neg_ln ** (1.0 / c))) - d
            return float(max(h_val, 0.0))

        sw_irr_model = 1.0 - a
        sw_owc_eff = float(np.clip(sw_owc_threshold, sw_irr_model + 0.05, 0.99))
        sw_top_eff = float(
            np.clip(sw_irr_model + sw_ttz_tol * a, sw_irr_model + 0.01, 0.90)
        )
        h_entry = _solve_h_skelt(sw_owc_eff)
        h_top = max(_solve_h_skelt(sw_top_eff), h_entry)

    owc = float(fwl - h_entry)
    ttz = float(fwl - h_top)
    tz_thickness = float(max(owc - ttz, 0.0))

    return {
        "fwl": float(fwl),
        "owc": owc,
        "gwc": owc,
        "contact": owc,
        "ttz": ttz,
        "capillary_entry_height": h_entry,
        "transition_zone_thickness": tz_thickness,
        "total_height_to_ttz": h_top,
    }


def effective_3phase_ghc_and_ift(
    depth: np.ndarray | float,
    fwl: float,
    goc: Optional[float],
    gw: float,
    goil: float,
    ggas: float,
    ift_oil: float,
    ift_gas: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute effective hydrocarbon density and IFT for a continuous 3-phase column
    (gas above GOC, oil between GOC and FWL, water below FWL), preserving capillary pressure
    across the GOC:

    $$
    P_c(z)=
    \\begin{cases}
      (z_{FWL}-z_{GOC})(\\rho_w-\\rho_o)c
      +(z_{GOC}-z)(\\rho_w-\\rho_g)c, & z<z_{GOC}, \\\\
      (z_{FWL}-z)(\\rho_w-\\rho_o)c, & z_{GOC}\\leq z<z_{FWL}
    \\end{cases}
    $$

    The returned effective hydrocarbon density makes the single-column pressure-gradient
    calculation reproduce this piecewise pressure.

    Assumptions:
        - Three-phase hydrostatic column (water below FWL, oil leg between FWL
          and GOC, gas cap above GOC) on a consistent ``TVDSS`` elevation datum.
        - Assumes sharp, static fluid contacts and constant phase densities
          within the oil and gas columns.

    References:
        Leverett, M.C. (1941). Capillary Behavior in Porous Solids. Transactions
        of the AIME, 142(1), 152-169.
        Dake, L.P. (1978). Fundamentals of Reservoir Engineering. Elsevier,
        Ch. 1.
    """
    d_arr = np.asarray(depth, dtype=float)
    if goc is None or not np.isfinite(goc):
        return np.full_like(d_arr, float(goil), dtype=float), np.full_like(
            d_arr, float(ift_oil), dtype=float
        )
    goc_f = float(goc)
    fwl_f = float(fwl)
    if goc_f >= fwl_f:
        # No oil leg — gas directly over water
        return np.full_like(d_arr, float(ggas), dtype=float), np.full_like(
            d_arr, float(ift_gas), dtype=float
        )
    in_gas = d_arr < goc_f
    h_tot = np.maximum(fwl_f - d_arr, 1e-6)
    h_oil = fwl_f - goc_f
    h_gas = np.maximum(goc_f - d_arr, 0.0)
    eff_delta_rho = (h_oil * (gw - goil) + h_gas * (gw - ggas)) / h_tot
    eff_ghc_gas = gw - eff_delta_rho
    ghc_out = np.where(in_gas, eff_ghc_gas, float(goil))
    ift_out = np.where(in_gas, float(ift_gas), float(ift_oil))
    return ghc_out, ift_out


def _normalize_zone_groups(
    zone_groups: Optional[list[dict]] = None,
) -> tuple[
    dict[str, str],
    dict[str, list[str]],
    dict[str, str],
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[tuple[str, str], str],
    dict[str, str],
    dict[str, str],
]:
    """Parse zone-group specifications into lookup maps for hydraulic-system analysis.

    Returns:
        (zone_to_group_ci, group_members, group_fluid_system, group_mdt_fwl,
         group_mdt_tol, group_goc, block_zone_to_group_ci, group_fault_block,
         group_pressure_system)
    """
    zone_to_group: dict[str, str] = {}
    group_members: dict[str, list[str]] = {}
    group_fluid_system: dict[str, str] = {}
    group_mdt_fwl: dict[str, float] = {}
    group_mdt_tol: dict[str, float] = {}
    group_goc: dict[str, float] = {}
    block_zone_to_group: dict[tuple[str, str], str] = {}
    group_fault_block: dict[str, str] = {}
    group_pressure_system: dict[str, str] = {}

    if not zone_groups:
        return (
            zone_to_group,
            group_members,
            group_fluid_system,
            group_mdt_fwl,
            group_mdt_tol,
            group_goc,
            block_zone_to_group,
            group_fault_block,
            group_pressure_system,
        )

    for spec in zone_groups:
        if not isinstance(spec, dict):
            continue
        raw_name = str(spec.get("name") or "").strip()
        raw_zones = spec.get("zones") or []
        clean_zones: list[str] = []
        seen_z: set[str] = set()
        for rz in raw_zones:
            z_str = str(rz or "").strip()
            if not z_str:
                continue
            z_up = z_str.upper()
            if z_up not in seen_z:
                seen_z.add(z_up)
                clean_zones.append(z_str)
        if not raw_name or not clean_zones:
            continue
        group_members[raw_name] = clean_zones
        fb_raw = str(spec.get("fault_block") or "").strip()
        ps_raw = str(spec.get("pressure_system") or "").strip()
        if fb_raw:
            group_fault_block[raw_name] = fb_raw
            for z_str in clean_zones:
                block_zone_to_group[(fb_raw.upper(), z_str.upper())] = raw_name
        else:
            for z_str in clean_zones:
                zone_to_group[z_str.upper()] = raw_name
        if ps_raw:
            group_pressure_system[raw_name] = ps_raw

        fl_raw = str(spec.get("fluid_system") or "").strip().lower()
        if fl_raw in ("gas", "gas_water", "gas-water"):
            group_fluid_system[raw_name] = "gas"
        elif fl_raw in ("oil", "oil_water", "oil-water"):
            group_fluid_system[raw_name] = "oil"
        elif fl_raw in (
            "gas_oil_water",
            "3phase",
            "3_phase",
            "oil_gas",
            "gas-oil-water",
        ):
            group_fluid_system[raw_name] = "gas_oil_water"
        elif fl_raw == "auto":
            group_fluid_system[raw_name] = "auto"

        for src_key, target_map in (
            ("mdt_fwl", group_mdt_fwl),
            ("mdt_tolerance", group_mdt_tol),
            ("goc", group_goc),
        ):
            raw_v = spec.get(src_key)
            if raw_v is not None:
                try:
                    fv = float(raw_v)
                    if np.isfinite(fv):
                        target_map[raw_name] = fv
                except (TypeError, ValueError):
                    pass

    return (
        zone_to_group,
        group_members,
        group_fluid_system,
        group_mdt_fwl,
        group_mdt_tol,
        group_goc,
        block_zone_to_group,
        group_fault_block,
        group_pressure_system,
    )


def optimize_fwl(
    df: pd.DataFrame | dict,
    model: str = "leverett_j",
    shm_params=None,
    fwl_bounds: tuple = None,
    ift: float = 30.0,
    theta: float = 30.0,
    gw: float = 1.05,
    ghc: float = 0.80,
    fluid_system: str = "auto",
    ggas: float = 0.15,
    ift_gas: float = 70.0,
    use_fluid_typing: bool = True,
    swirr=None,
    depth_col: str = "DEPTH",
    sw_col: str = "SWT",
    phit_col: str = "PHIT",
    perm_col: str = "PERM",
    phie_col: str = None,
    rock_flag_col: str = "ROCK_FLAG",
    well_col: str = "WELL_NAME",
    vshale_col: str = "VSHALE",
    phit_cutoff: float = 0.03,
    perm_cutoff: float = 0.01,
    vshale_cutoff: float = 0.50,
    non_reservoir_flags=None,
    loss: str = "rmse",
    pore_volume_weighted: bool = False,
    pay_weighted: bool = False,
    equal_well_weights: bool = False,
    mdt_fwl: float = None,
    pressure_df: pd.DataFrame = None,
    mdt_tolerance: float = None,
    mdt_penalty_weight: float = 0.0,
    solve_per_well: bool = True,
    solve_per_zone: bool = True,
    zone_col: str = "ZONES",
    zone_groups: Optional[list[dict]] = None,
    fluid_system_by_zone: Optional[dict[str, str]] = None,
    goc: Optional[float] = None,
    goc_by_zone: Optional[dict[str, float]] = None,
    mdt_priors_by_zone: Optional[dict[str, dict[str, float]]] = None,
    optimize_shm_params: bool = False,
    saturation_method: str = "archie",
    archie_params: dict = None,
    unit: str = "imperial",
) -> dict:
    """Solve for Free Water Level (FWL) across multiple wells simultaneously by minimizing
    the error between resistivity-derived $S_w$ and $J$-function / Skelt-Harrison $S_{w,SHM}$.

    This function reconciles log-derived water saturation ($S_{w,log}$), Special Core Analysis
    capillary pressure Saturation-Height Models ($S_{w,SHM}$), and wireline formation tester
    (MDT/RFT) Free Water Levels across one or more wells simultaneously.

    Key features:
      1. **Multi-Well Simultaneous Optimization**: Solves for a field-wide (or fault-block) FWL
         using a two-stage global grid bracket + bounded Brent local refinement so it never gets
         trapped in flat aquifer/caprock objective plateaus.
      2. **Per-Well FWL Diagnostics**: Optionally solves for each well's individual FWL
         (`well_metrics['fwl_well']`) to diagnose hydrodynamic tilt or fault compartmentalization.
      3. **MDT/RFT Pressure Reconciliation**: Accepts an explicit `mdt_fwl` or raw `pressure_df`
         (via `estimate_mdt_fwl`), supporting hard search bounds (`mdt_tolerance`) and/or soft
         regularization (`mdt_penalty_weight`), and reports `fwl_reconciliation_diff`.
      4. **Transition Zone Delineation**: Computes `owc` (capillary entry depth), `ttz` (top of
         transition zone), `transition_zone_thickness`, and per-sample `TRANSITION_ZONE_FLAG`
         (`'FREE_WATER'`, `'CAPILLARY_FRINGE'`, `'TRANSITION_ZONE'`, `'IRREDUCIBLE_HC'`).

    Args:
        df (pd.DataFrame or dict[str, pd.DataFrame]): Multi-well DataFrame (or dict of per-well
            DataFrames) containing depth, porosity, permeability, and resistivity-derived $S_w$
            (or `RT` and `RW` to compute $S_w$ automatically).
        model (str, optional): SHM formulation, `'leverett_j'` (or `'j'`), `'skelt_harrison'`
            (or `'skelt'`), or `'cuddy'`. Defaults to `'leverett_j'`.
        shm_params (dict, list[dict], or tuple, optional): Capillary parameters for the SHM
            (either global or keyed by `ROCK_FLAG`).
        fwl_bounds (tuple[float, float], optional): `(fwl_min, fwl_max)` search range in TVD/TVDSS.
            If None, inferred automatically from the reservoir depth range (or `mdt_fwl ± mdt_tolerance`).
        ift (float, optional): Reservoir interfacial tension (dynes/cm). Defaults to 30.0.
        theta (float, optional): Reservoir contact angle (degrees). Defaults to 30.0.
        gw (float, optional): Formation water density (g/cc). Defaults to 1.05.
        ghc (float, optional): Hydrocarbon density (g/cc). Defaults to 0.80.
        swirr (float, str, or array-like, optional): Irreducible water saturation fraction.
            Defaults to None.
        depth_col (str, optional): Depth column name (`'DEPTH'`, `'TVDSS'`, or `'TVD'`).
            Defaults to `'DEPTH'`.
        sw_col (str, optional): Resistivity-derived water saturation column name (falls back to
            `'SW'` or computes from `'RT'`/`'RW'`). Defaults to `'SWT'`.
        phit_col (str, optional): Total porosity column name. Defaults to `'PHIT'`.
        perm_col (str, optional): Permeability column name (falls back to `'CPERM'`).
            Defaults to `'PERM'`.
        phie_col (str, optional): Optional effective porosity column name. Defaults to None.
        rock_flag_col (str, optional): Rock type flag column name. Defaults to `'ROCK_FLAG'`.
        well_col (str, optional): Well identifier column name. Defaults to `'WELL_NAME'`.
        vshale_col (str, optional): Shale volume column name for reservoir filtering.
            Defaults to `'VSHALE'`.
        phit_cutoff (float, optional): Minimum porosity cutoff for reservoir optimization mask.
            Defaults to 0.03.
        perm_cutoff (float, optional): Minimum permeability cutoff (mD) for optimization mask.
            Defaults to 0.01.
        vshale_cutoff (float, optional): Maximum shale volume cutoff for optimization mask.
            Defaults to 0.50.
        non_reservoir_flags (list or int, optional): Rock flag values excluded from reservoir
            optimization mask. Defaults to None.
        loss (str, optional): Objective loss function: `'rmse'`, `'mae'`, `'huber'`, or `'bvw'`
            (Bulk Volume Water error). Defaults to `'rmse'`.
        pore_volume_weighted (bool, optional): Weight sample residuals by $\\phi_t \\cdot h_i$.
            Defaults to False.
        equal_well_weights (bool, optional): Weight each well equally in the multi-well objective
            regardless of sample count. Defaults to False.
        mdt_fwl (float, optional): Prior Free Water Level from MDT/RFT pressure gradients.
            Defaults to None.
        pressure_df (pd.DataFrame, optional): Raw MDT/RFT pressure DataFrame; if provided,
            `mdt_fwl` (and fluid densities if not overridden) is estimated via `estimate_mdt_fwl`.
        mdt_tolerance (float, optional): Maximum allowed deviation $|\\text{FWL} - \\text{FWL}_{MDT}|$
            used to bound the optimizer when `mdt_fwl` is present. Defaults to None.
        mdt_penalty_weight (float, optional): Soft regularization weight $\\lambda_{MDT} \\ge 0$
            penalizing normalized distance from `mdt_fwl`. Defaults to 0.0.
        solve_per_well (bool, optional): Also compute individual per-well optimal FWLs in
            `well_metrics` to diagnose contact tilt or compartmentalization. Defaults to True.
        optimize_shm_params (bool, optional): Jointly refine global SHM parameters alongside
            `fwl` using L-BFGS-B / Nelder-Mead. Defaults to False.
        saturation_method (str, optional): Method to compute resistivity $S_w$ if `sw_col` is
            absent (`'archie'` or `'waxman_smits'`). Defaults to `'archie'`.
        archie_params (dict, optional): Parameters `{'a': 1.0, 'm': 2.0, 'n': 2.0, 'rw': 0.05}`
            used if resistivity $S_w$ is computed on the fly. Defaults to None.
        unit (str, optional): `'imperial'`/`'ft'` or `'metric'`/`'m'`. Defaults to `'imperial'`.

    Returns:
        dict: Optimization and reconciliation summary containing:
            - `'fwl'`: Optimal multi-well Free Water Level (float)
            - `'owc'`: Representative Oil-Water / Hydrocarbon-Water Contact (float)
            - `'ttz'`: Representative Top of Transition Zone (float)
            - `'capillary_entry_height'`: Capillary fringe height $\\text{FWL} - \\text{OWC}$ (float)
            - `'transition_zone_thickness'`: Transition zone thickness $\\text{OWC} - \\text{TTZ}$ (float)
            - `'rmse'`: Global $S_w$ RMSE across reservoir intervals (float)
            - `'mae'`: Global $S_w$ MAE across reservoir intervals (float)
            - `'r2'`: Global $S_w$ $R^2$ score across reservoir intervals (float)
            - `'bvw_rmse'`: Global Bulk Volume Water ($\\phi_t S_w$) RMSE (float)
            - `'mdt_fwl'`: MDT/RFT Free Water Level if supplied/estimated, else None
            - `'mdt_details'`: Full dict from `estimate_mdt_fwl` if `pressure_df` supplied
            - `'fwl_reconciliation_diff'`: $\\text{FWL}_{opt} - \\text{FWL}_{MDT}$ if `mdt_fwl` available
            - `'shm_params'`: Active or optimized SHM parameter dictionary/list
            - `'well_metrics'`: Per-well reconciliation `pd.DataFrame`
            - `'grid_profile'`: `pd.DataFrame` of candidate `fwl` vs. `objective_loss`
            - `'df'`: Augmented `pd.DataFrame` with `'SW_SHM'`, `'BVW_LOG'`, `'BVW_SHM'`,
              `'HAFWL'`, `'PC_RES'`, and `'TRANSITION_ZONE_FLAG'`

    Assumptions:
        - Evaluates candidate Free Water Level (``TVDSS`` datum) by minimizing
          saturation-height model mismatch against log-derived ``Sw``/``BVW``.
        - Assumes a single connected hydraulic system sharing the same FWL and
          calibrated saturation-height function across the input wells.

    References:
        Leverett, M.C. (1941). Capillary Behavior in Porous Solids. Transactions
        of the AIME, 142(1), 152-169.
        Skelt, C. and Harrison, B. (1995). An Integrated Approach to Saturation
        Height Analysis. SPWLA 36th Annual Logging Symposium, Paper NNN.
    """
    from scipy.optimize import minimize, minimize_scalar

    # 1. Consolidate input DataFrame (multi-well df or dict of well dfs)
    if isinstance(df, dict):
        parts = []
        for w_name, w_df in df.items():
            tmp = w_df.copy()
            if well_col not in tmp.columns:
                tmp[well_col] = str(w_name)
            parts.append(tmp)
        work_df = pd.concat(parts, ignore_index=True)
    elif isinstance(df, pd.DataFrame):
        work_df = df.copy()
        if well_col not in work_df.columns:
            work_df[well_col] = "WELL_1"
    else:
        raise ValueError(
            "`df` must be a pandas DataFrame or a dict of {well_name: DataFrame}."
        )

    # Resolve depth column
    d_col = depth_col
    if d_col not in work_df.columns:
        for cand in ("TVDSS", "TVD", "DEPTH", "depth", "tvdss"):
            if cand in work_df.columns:
                d_col = cand
                break
    if d_col not in work_df.columns:
        raise ValueError(f"Depth column '{depth_col}' not found in DataFrame.")

    # Resolve porosity & permeability columns
    if phit_col not in work_df.columns:
        for cand in ("PHIT", "PHIE", "CPORE", "phit"):
            if cand in work_df.columns:
                phit_col = cand
                break
    if perm_col not in work_df.columns:
        for cand in ("PERM", "CPERM", "CORE_PERM", "perm"):
            if cand in work_df.columns:
                perm_col = cand
                break

    # Resolve or compute resistivity-derived Sw column
    if sw_col not in work_df.columns:
        if "SW" in work_df.columns:
            sw_col = "SW"
        elif "SWT" in work_df.columns:
            sw_col = "SWT"
        elif "RT" in work_df.columns and phit_col in work_df.columns:
            ap = archie_params or {}
            rw_val = (
                work_df["RW"].to_numpy(dtype=float)
                if "RW" in work_df.columns
                else float(ap.get("rw", 0.05))
            )
            a_arch = float(ap.get("a", 1.0))
            m_arch = float(ap.get("m", 2.0))
            n_arch = float(ap.get("n", 2.0))
            if saturation_method.strip().lower() == "waxman_smits":
                qv_val = (
                    work_df["QV"].to_numpy(dtype=float)
                    if "QV" in work_df.columns
                    else 0.3
                )
                b_val = (
                    work_df["B"].to_numpy(dtype=float)
                    if "B" in work_df.columns
                    else None
                )
                temp_col_ws = next(
                    (c for c in ("TEMP_C", "ENV_TEMP_C", "TEMP_GRAD") if c in work_df),
                    None,
                )
                temp_val = (
                    work_df[temp_col_ws].to_numpy(dtype=float)
                    if b_val is None and temp_col_ws is not None
                    else None
                )
                work_df[sw_col] = np.clip(
                    waxman_smits_saturation(
                        work_df["RT"].to_numpy(dtype=float),
                        rw_val,
                        work_df[phit_col].to_numpy(dtype=float),
                        Qv=qv_val,
                        B=b_val,
                        m=m_arch,
                        n=n_arch,
                        temp_c=temp_val,
                    ),
                    0.0,
                    1.0,
                )
            else:
                work_df[sw_col] = np.clip(
                    archie_saturation(
                        work_df["RT"].to_numpy(dtype=float),
                        rw_val,
                        work_df[phit_col].to_numpy(dtype=float),
                        a=a_arch,
                        m=m_arch,
                        n=n_arch,
                    ),
                    0.0,
                    1.0,
                )
        else:
            raise ValueError(
                f"Water saturation column '{sw_col}' not found and could not be computed from 'RT'."
            )

    # 2. Estimate MDT FWL if pressure_df is provided
    mdt_details = None
    if pressure_df is not None:
        mdt_details = estimate_mdt_fwl(pressure_df, unit=unit)
        if mdt_fwl is None:
            mdt_fwl = mdt_details["fwl"]

    depth_arr = np.asarray(work_df[d_col], dtype=float)
    sw_log_arr = np.clip(np.asarray(work_df[sw_col], dtype=float), 0.0, 1.0)
    phit_arr = (
        np.asarray(work_df[phit_col], dtype=float)
        if phit_col in work_df.columns
        else np.full(len(work_df), 0.15, dtype=float)
    )
    perm_arr = (
        np.asarray(work_df[perm_col], dtype=float)
        if perm_col in work_df.columns
        else np.full(len(work_df), 50.0, dtype=float)
    )
    phie_arr = (
        np.asarray(work_df[phie_col], dtype=float)
        if (phie_col and phie_col in work_df.columns)
        else None
    )
    rf_arr = (
        work_df[rock_flag_col].to_numpy() if rock_flag_col in work_df.columns else None
    )
    wells_arr = work_df[well_col].astype(str).to_numpy()

    # 2b. Fluid phase resolution (Gas vs Oil buoyancy & IFT)
    fl_sys = str(fluid_system or "auto").strip().lower()
    gas_mask_full = np.zeros(len(work_df), dtype=bool)
    if "GAS_FLAG" in work_df.columns:
        gas_mask_full = (
            pd.to_numeric(work_df["GAS_FLAG"], errors="coerce").fillna(0) == 1
        ).to_numpy()
    elif "FLUID_TYPE" in work_df.columns:
        gas_mask_full = (
            work_df["FLUID_TYPE"].astype(str).str.upper() == "GAS"
        ).to_numpy()
    elif "VGAS" in work_df.columns:
        gas_mask_full = (
            pd.to_numeric(work_df["VGAS"], errors="coerce").fillna(0.0) > 0.01
        ).to_numpy()

    if fl_sys in ("gas", "gas_water", "gas-water"):
        ghc_sample_arr = np.full(len(work_df), float(ggas), dtype=float)
        ift_sample_arr = np.full(len(work_df), float(ift_gas), dtype=float)
        is_gas_sys = True
    elif fl_sys in ("oil", "oil_water", "oil-water"):
        ghc_sample_arr = np.full(len(work_df), float(ghc), dtype=float)
        ift_sample_arr = np.full(len(work_df), float(ift), dtype=float)
        is_gas_sys = False
    else:
        # Auto-detect from single-well fluid typing curves
        is_gas_sys = bool(np.any(gas_mask_full))
        ghc_sample_arr = np.where(gas_mask_full, float(ggas), float(ghc))
        ift_sample_arr = np.where(gas_mask_full, float(ift_gas), float(ift))

        if use_fluid_typing and "RHO_HC" in work_df.columns:
            rho_hc_vals = pd.to_numeric(work_df["RHO_HC"], errors="coerce").to_numpy()
            valid_rho = (
                np.isfinite(rho_hc_vals) & (rho_hc_vals >= 0.05) & (rho_hc_vals <= 0.95)
            )
            ghc_sample_arr = np.where(valid_rho, rho_hc_vals, ghc_sample_arr)

    contact_type = "GWC" if is_gas_sys else "OWC"

    # 2c. Resolve hydraulic zone groups & optional per-system/zone fluid, GOC & MDT prior overrides
    (
        zone_to_group_ci,
        group_members_map,
        group_fluid_map,
        group_mdt_fwl_map,
        group_mdt_tol_map,
        group_goc_map,
        block_zone_to_group_ci,
        group_fault_block_map,
        group_pressure_system_map,
    ) = _normalize_zone_groups(zone_groups)
    fluid_by_key_ci: dict[str, str] = {}
    for zk, fv in (fluid_system_by_zone or {}).items():
        zk_clean = str(zk or "").strip().upper()
        fv_norm = str(fv or "").strip().lower()
        if not zk_clean:
            continue
        if fv_norm in ("gas", "gas_water", "gas-water"):
            fluid_by_key_ci[zk_clean] = "gas"
        elif fv_norm in ("oil", "oil_water", "oil-water"):
            fluid_by_key_ci[zk_clean] = "oil"
        elif fv_norm in (
            "gas_oil_water",
            "3phase",
            "3_phase",
            "oil_gas",
            "gas-oil-water",
        ):
            fluid_by_key_ci[zk_clean] = "gas_oil_water"
        elif fv_norm == "auto":
            fluid_by_key_ci[zk_clean] = "auto"
    for gname, gfl in group_fluid_map.items():
        fluid_by_key_ci[gname.upper()] = gfl

    goc_by_key_ci: dict[str, float] = {}
    for zk, gv in (goc_by_zone or {}).items():
        zk_u = str(zk or "").strip().upper()
        if zk_u and gv is not None and np.isfinite(float(gv)):
            goc_by_key_ci[zk_u] = float(gv)
    for gname, ggoc in group_goc_map.items():
        goc_by_key_ci[gname.upper()] = ggoc

    mdt_prior_by_key_ci: dict[str, dict[str, float]] = {}
    for zk, pv in (mdt_priors_by_zone or {}).items():
        zk_u = str(zk or "").strip().upper()
        if not zk_u or not isinstance(pv, dict):
            continue
        fwl_p = pv.get("fwl")
        if fwl_p is not None and np.isfinite(float(fwl_p)):
            entry_p: dict[str, float] = {"fwl": float(fwl_p)}
            tol_p = pv.get("tolerance")
            if tol_p is not None and np.isfinite(float(tol_p)) and float(tol_p) > 0:
                entry_p["tolerance"] = float(tol_p)
            mdt_prior_by_key_ci[zk_u] = entry_p
    for gname, gm_fwl in group_mdt_fwl_map.items():
        entry_g: dict[str, float] = {"fwl": float(gm_fwl)}
        if gname in group_mdt_tol_map and group_mdt_tol_map[gname] > 0:
            entry_g["tolerance"] = float(group_mdt_tol_map[gname])
        mdt_prior_by_key_ci[gname.upper()] = entry_g

    global_is_3phase = fl_sys in (
        "gas_oil_water",
        "3phase",
        "3_phase",
        "oil_gas",
        "gas-oil-water",
    )
    global_goc_val = (
        float(goc) if (goc is not None and np.isfinite(float(goc))) else None
    )

    resolved_zone_col_pre = (
        zone_col
        if zone_col in work_df.columns
        else ("ZONE" if "ZONE" in work_df.columns else None)
    )
    if resolved_zone_col_pre is not None and fluid_by_key_ci:
        z_pre_arr = (
            work_df[resolved_zone_col_pre].fillna("Unknown").astype(str).to_numpy()
        )
        for idx_z, raw_z in enumerate(z_pre_arr):
            rz_up = raw_z.strip().upper()
            sys_n = zone_to_group_ci.get(rz_up, raw_z.strip())
            ov_fl = fluid_by_key_ci.get(sys_n.upper()) or fluid_by_key_ci.get(rz_up)
            if ov_fl == "gas":
                ghc_sample_arr[idx_z] = float(ggas)
                ift_sample_arr[idx_z] = float(ift_gas)
            elif ov_fl == "oil":
                ghc_sample_arr[idx_z] = float(ghc)
                ift_sample_arr[idx_z] = float(ift)
            elif ov_fl == "gas_oil_water":
                sys_goc_i = (
                    goc_by_key_ci.get(sys_n.upper())
                    or goc_by_key_ci.get(rz_up)
                    or global_goc_val
                )
                if (
                    sys_goc_i is not None
                    and np.isfinite(depth_arr[idx_z])
                    and depth_arr[idx_z] < sys_goc_i
                ):
                    ghc_sample_arr[idx_z] = float(ggas)
                    ift_sample_arr[idx_z] = float(ift_gas)
                else:
                    ghc_sample_arr[idx_z] = float(ghc)
                    ift_sample_arr[idx_z] = float(ift)

    # 3. Build valid reservoir mask for optimization
    model_clean = model.strip().lower()
    is_leverett = model_clean in ("leverett_j", "j")
    is_choo = model_clean in ("choo", "choo_shf")
    _, _, _, _, _, is_non_res = _extract_rock_param_arrays(
        len(work_df),
        rock_flag_arr=rf_arr,
        shm_params=shm_params,
        model=model,
        non_reservoir_flags=non_reservoir_flags,
    )

    res_mask = (
        np.isfinite(depth_arr)
        & np.isfinite(sw_log_arr)
        & np.isfinite(phit_arr)
        & (phit_arr >= phit_cutoff)
        & (~is_non_res)
    )
    if is_leverett or is_choo:
        res_mask = res_mask & np.isfinite(perm_arr) & (perm_arr >= perm_cutoff)
    if is_choo and phie_arr is not None:
        res_mask = (
            res_mask
            & np.isfinite(phie_arr)
            & (phie_arr >= 0.0)
            & (phie_arr <= phit_arr + 1e-6)
        )

    for vcol in (vshale_col, "VCLAY", "VSH"):
        if vcol in work_df.columns:
            vsh_vals = np.asarray(work_df[vcol], dtype=float)
            res_mask = res_mask & (np.isnan(vsh_vals) | (vsh_vals <= vshale_cutoff))
            break

    if not np.any(res_mask):
        res_mask = np.isfinite(depth_arr) & np.isfinite(sw_log_arr)

    # Compute sample weights (pore-volume weighting, pay-weighting & equal well weighting)
    weights = np.ones(len(work_df), dtype=float)
    if pore_volume_weighted:
        weights = weights * np.maximum(phit_arr, 1e-4)
    if pay_weighted:
        # Hydrocarbon pay confidence weighting: phi * (1 - Sw)
        # Floor at 0.01 so wet intervals retain gentle regularization without overpowering the oil column
        bvh_proxy = np.maximum(phit_arr * (1.0 - sw_log_arr), 0.01)
        weights = weights * bvh_proxy
    if equal_well_weights:
        for w in np.unique(wells_arr[res_mask]):
            w_m = res_mask & (wells_arr == w)
            sum_w = np.sum(weights[w_m])
            if sum_w > 0:
                weights[w_m] = weights[w_m] / sum_w
    w_res = weights[res_mask]
    w_res = w_res / np.maximum(np.sum(w_res), 1e-12)

    # 4. Determine FWL search bounds and physical constraints (FWL >= ODT)
    d_min = float(np.nanmin(depth_arr[res_mask]))
    d_max = float(np.nanmax(depth_arr[res_mask]))
    d_span = max(d_max - d_min, 50.0)

    # Detect lowest confirmed hydrocarbon depth (Oil Down To / Gas Down To)
    hc_sample_mask = (
        res_mask & (sw_log_arr < 0.75) & (phit_arr >= max(phit_cutoff, 0.05))
    )
    if is_leverett or is_choo:
        hc_sample_mask = hc_sample_mask & (perm_arr >= max(perm_cutoff, 0.1))

    odt = (
        float(np.nanmax(depth_arr[hc_sample_mask])) if np.any(hc_sample_mask) else None
    )

    if fwl_bounds is not None:
        fwl_low, fwl_high = float(fwl_bounds[0]), float(fwl_bounds[1])
    elif mdt_fwl is not None and mdt_tolerance is not None:
        fwl_low = float(mdt_fwl - abs(mdt_tolerance))
        fwl_high = float(mdt_fwl + abs(mdt_tolerance))
    else:
        fwl_low = d_min - 0.10 * d_span
        fwl_high = d_max + 0.50 * d_span
        if mdt_fwl is not None:
            fwl_low = min(fwl_low, float(mdt_fwl) - 0.25 * d_span)
            fwl_high = max(fwl_high, float(mdt_fwl) + 0.25 * d_span)

    # Physical constraint: Free Water Level (Pc = 0) must be at or below lowest confirmed hydrocarbon (ODT)
    if odt is not None:
        fwl_low = max(fwl_low, odt)

    if fwl_high <= fwl_low:
        fwl_high = fwl_low + max(0.20 * d_span, 50.0)

    loss_clean = loss.strip().lower()

    def _compute_loss(
        cand_fwl: float,
        cand_params=shm_params,
        subset_mask: np.ndarray = res_mask,
        subset_weights: np.ndarray = w_res,
        prior_fwl: Optional[float] = mdt_fwl,
        prior_span: float = d_span,
        active_goc: Optional[float] = global_goc_val if global_is_3phase else None,
    ) -> float:
        sub_depths = depth_arr[subset_mask]
        if active_goc is not None and np.isfinite(active_goc):
            sub_ghc, sub_ift = effective_3phase_ghc_and_ift(
                sub_depths,
                fwl=cand_fwl,
                goc=active_goc,
                gw=gw,
                goil=ghc,
                ggas=ggas,
                ift_oil=ift,
                ift_gas=ift_gas,
            )
        else:
            sub_ghc = ghc_sample_arr[subset_mask]
            sub_ift = ift_sample_arr[subset_mask]
        sw_pred = predict_sw_shm(
            df=None,
            fwl=cand_fwl,
            model=model,
            shm_params=cand_params,
            depth=sub_depths,
            phit=phit_arr[subset_mask],
            perm=perm_arr[subset_mask],
            phie=phie_arr[subset_mask] if phie_arr is not None else None,
            rock_flag=rf_arr[subset_mask] if rf_arr is not None else None,
            swirr=swirr[subset_mask]
            if isinstance(swirr, np.ndarray)
            else (
                np.asarray(work_df[swirr], dtype=float)[subset_mask]
                if isinstance(swirr, str) and swirr in work_df.columns
                else swirr
            ),
            ift=sub_ift,
            theta=theta,
            gw=gw,
            ghc=sub_ghc,
            non_reservoir_flags=non_reservoir_flags,
            unit=unit,
            clip=True,
        )
        sw_obs = sw_log_arr[subset_mask]
        if loss_clean in ("bvw", "bvo"):
            phi_sub = phit_arr[subset_mask]
            resid = phi_sub * (sw_obs - sw_pred)
            base_err = float(np.sqrt(np.sum(subset_weights * (resid**2))))
        elif loss_clean == "mae":
            resid = np.abs(sw_obs - sw_pred)
            base_err = float(np.sum(subset_weights * resid))
        elif loss_clean == "huber":
            delta = 0.10
            abs_r = np.abs(sw_obs - sw_pred)
            huber = np.where(
                abs_r <= delta, 0.5 * (abs_r**2), delta * (abs_r - 0.5 * delta)
            )
            base_err = float(np.sqrt(2.0 * np.sum(subset_weights * huber)))
        else:
            resid = sw_obs - sw_pred
            base_err = float(np.sqrt(np.sum(subset_weights * (resid**2))))

        if prior_fwl is not None and mdt_penalty_weight > 0:
            norm_dist = (cand_fwl - float(prior_fwl)) / max(prior_span, 1.0)
            base_err += float(mdt_penalty_weight) * (norm_dist**2)

        return base_err

    # 5. Two-stage global grid search + local bounded refinement for FWL
    n_grid = 250
    grid_fwls = np.linspace(fwl_low, fwl_high, n_grid)
    grid_losses = np.array([_compute_loss(float(f)) for f in grid_fwls], dtype=float)
    best_idx = int(np.argmin(grid_losses))

    left_idx = max(0, best_idx - 2)
    right_idx = min(n_grid - 1, best_idx + 2)
    local_low = float(grid_fwls[left_idx])
    local_high = float(grid_fwls[right_idx])
    if local_high <= local_low:
        local_low, local_high = fwl_low, fwl_high

    opt_res = minimize_scalar(
        _compute_loss,
        bounds=(local_low, local_high),
        method="bounded",
        options={"xatol": 1e-4, "maxiter": 200},
    )
    opt_fwl = (
        float(opt_res.x)
        if opt_res.fun <= grid_losses[best_idx]
        else float(grid_fwls[best_idx])
    )
    active_shm_params = shm_params

    # Optional joint refinement of global SHM parameters + FWL
    if optimize_shm_params:
        norm_p = _normalize_shm_params_map(shm_params, model=model)["default"]
        if is_leverett:
            x0 = np.array(
                [
                    opt_fwl,
                    float(norm_p.get("a", 0.15)),
                    abs(float(norm_p.get("b", 1.5))),
                ],
                dtype=float,
            )
            bounds_joint = [(fwl_low, fwl_high), (1e-4, 5.0), (0.1, 10.0)]

            def _joint_obj_j(x):
                return _compute_loss(
                    float(x[0]), cand_params={"a": float(x[1]), "b": float(x[2])}
                )

            res_j = minimize(_joint_obj_j, x0, method="L-BFGS-B", bounds=bounds_joint)
            if res_j.fun <= _compute_loss(opt_fwl, shm_params):
                opt_fwl = float(res_j.x[0])
                active_shm_params = {
                    "a": round(float(res_j.x[1]), 4),
                    "b": round(float(res_j.x[2]), 4),
                }
        elif model_clean in ("skelt_harrison", "skelt"):
            x0 = np.array(
                [
                    opt_fwl,
                    float(norm_p.get("a", 0.85)),
                    float(norm_p.get("b", 35.0)),
                    float(norm_p.get("c", 1.5)),
                    float(norm_p.get("d", 2.0)),
                ],
                dtype=float,
            )
            bounds_joint = [
                (fwl_low, fwl_high),
                (0.1, 0.999),
                (0.1, 5000.0),
                (0.2, 5.0),
                (0.0, 200.0),
            ]

            def _joint_obj_sh(x):
                return _compute_loss(
                    float(x[0]),
                    cand_params={
                        "a": float(x[1]),
                        "b": float(x[2]),
                        "c": float(x[3]),
                        "d": float(x[4]),
                    },
                )

            res_sh = minimize(_joint_obj_sh, x0, method="L-BFGS-B", bounds=bounds_joint)
            if res_sh.fun <= _compute_loss(opt_fwl, shm_params):
                opt_fwl = float(res_sh.x[0])
                active_shm_params = {
                    "a": round(float(res_sh.x[1]), 4),
                    "b": round(float(res_sh.x[2]), 4),
                    "c": round(float(res_sh.x[3]), 4),
                    "d": round(float(res_sh.x[4]), 4),
                }

    # 6. Evaluate final SW_SHM and transition zone profile across all samples
    sw_shm_full = np.asarray(
        predict_sw_shm(
            df=work_df,
            fwl=opt_fwl,
            model=model,
            shm_params=active_shm_params,
            swirr=swirr,
            ift=ift_sample_arr,
            theta=theta,
            gw=gw,
            ghc=ghc_sample_arr,
            depth_col=d_col,
            phit_col=phit_col,
            perm_col=perm_col,
            phie_col=phie_col,
            rock_flag_col=rock_flag_col,
            well_col=well_col,
            non_reservoir_flags=non_reservoir_flags,
            unit=unit,
            clip=True,
        ),
        dtype=float,
    )

    # Evaluate transition zone on representative pay samples (so tight shaly samples don't inflate TTZ)
    tz_phit = phit_arr[hc_sample_mask] if np.any(hc_sample_mask) else phit_arr[res_mask]
    tz_perm = perm_arr[hc_sample_mask] if np.any(hc_sample_mask) else perm_arr[res_mask]

    tz_info = analyze_transition_zone(
        fwl=opt_fwl,
        model=model,
        shm_params=active_shm_params,
        phit=tz_phit,
        perm=tz_perm,
        ift=ift_sample_arr[hc_sample_mask]
        if np.any(hc_sample_mask)
        else ift_sample_arr[res_mask],
        theta=theta,
        gw=gw,
        ghc=ghc_sample_arr[hc_sample_mask]
        if np.any(hc_sample_mask)
        else ghc_sample_arr[res_mask],
        unit=unit,
    )

    conv = _gravity_conversion_factor(unit)
    hafwl = np.maximum(opt_fwl - depth_arr, 0.0)
    pc_res = hafwl * (gw - ghc_sample_arr) * conv

    tz_flag = np.where(
        depth_arr >= opt_fwl,
        "FREE_WATER",
        np.where(
            depth_arr > tz_info["owc"],
            "CAPILLARY_FRINGE",
            np.where(depth_arr > tz_info["ttz"], "TRANSITION_ZONE", "IRREDUCIBLE_HC"),
        ),
    )

    work_df["SW_SHM"] = sw_shm_full
    work_df["BVW_LOG"] = phit_arr * sw_log_arr
    work_df["BVW_SHM"] = phit_arr * sw_shm_full
    work_df["HAFWL"] = hafwl
    work_df["PC_RES"] = pc_res
    work_df["TRANSITION_ZONE_FLAG"] = tz_flag

    # 7. Global error metrics on reservoir intervals
    sw_obs_res = sw_log_arr[res_mask]
    sw_pred_res = sw_shm_full[res_mask]
    phi_res = phit_arr[res_mask]

    global_rmse = float(np.sqrt(np.mean((sw_obs_res - sw_pred_res) ** 2)))
    global_mae = float(np.mean(np.abs(sw_obs_res - sw_pred_res)))
    global_bvw_rmse = float(
        np.sqrt(np.mean((phi_res * (sw_obs_res - sw_pred_res)) ** 2))
    )
    ss_res = float(np.sum((sw_obs_res - sw_pred_res) ** 2))
    ss_tot = float(np.sum((sw_obs_res - np.mean(sw_obs_res)) ** 2))
    global_r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    # 8. Per-well metrics & per-well FWL tilt / compartmentalization diagnostics
    well_rows = []
    for w_name in pd.unique(wells_arr):
        w_mask = res_mask & (wells_arr == w_name)
        if not np.any(w_mask):
            w_mask = (
                (wells_arr == w_name) & np.isfinite(depth_arr) & np.isfinite(sw_log_arr)
            )
        n_w = int(np.sum(w_mask))
        if n_w == 0:
            continue

        w_obs = sw_log_arr[w_mask]
        w_pred = sw_shm_full[w_mask]
        w_phi = phit_arr[w_mask]
        w_perm = perm_arr[w_mask]

        w_rmse = float(np.sqrt(np.mean((w_obs - w_pred) ** 2)))
        w_mae = float(np.mean(np.abs(w_obs - w_pred)))
        w_bvw_rmse = float(np.sqrt(np.mean((w_phi * (w_obs - w_pred)) ** 2)))

        w_tz = analyze_transition_zone(
            fwl=opt_fwl,
            model=model,
            shm_params=active_shm_params,
            phit=w_phi,
            perm=w_perm,
            ift=ift_sample_arr[w_mask],
            theta=theta,
            gw=gw,
            ghc=ghc_sample_arr[w_mask],
            unit=unit,
        )

        fwl_well_opt = opt_fwl
        if solve_per_well and n_w >= 3:
            w_weights = np.ones(n_w, dtype=float) / float(n_w)
            w_grid_losses = np.array(
                [
                    _compute_loss(
                        float(f),
                        cand_params=active_shm_params,
                        subset_mask=w_mask,
                        subset_weights=w_weights,
                    )
                    for f in grid_fwls
                ],
                dtype=float,
            )
            w_best_i = int(np.argmin(w_grid_losses))
            w_l = float(grid_fwls[max(0, w_best_i - 2)])
            w_r = float(grid_fwls[min(n_grid - 1, w_best_i + 2)])
            if w_r > w_l:
                w_opt = minimize_scalar(
                    lambda f, _mask=w_mask, _weights=w_weights: _compute_loss(
                        float(f),
                        cand_params=active_shm_params,
                        subset_mask=_mask,
                        subset_weights=_weights,
                    ),
                    bounds=(w_l, w_r),
                    method="bounded",
                )
                fwl_well_opt = (
                    float(w_opt.x)
                    if w_opt.fun <= w_grid_losses[w_best_i]
                    else float(grid_fwls[w_best_i])
                )
            else:
                fwl_well_opt = float(grid_fwls[w_best_i])

        well_rows.append(
            {
                well_col: w_name,
                "n_samples": n_w,
                "rmse": w_rmse,
                "mae": w_mae,
                "bvw_rmse": w_bvw_rmse,
                "fwl_global": opt_fwl,
                "fwl_well": fwl_well_opt,
                "fwl_offset_from_global": float(fwl_well_opt - opt_fwl),
                "owc": w_tz["owc"],
                "ttz": w_tz["ttz"],
                "transition_zone_thickness": w_tz["transition_zone_thickness"],
            }
        )

    well_metrics_df = pd.DataFrame(well_rows)
    grid_profile_df = pd.DataFrame({"fwl": grid_fwls, "objective_loss": grid_losses})

    # 9. Per-system / per-zone FWL optimization & transition zone contacts
    zone_rows = []
    fwl_by_zone: dict[str, float] = {}
    fwl_by_group: dict[str, float] = {}
    system_grid_profiles: dict[str, list[dict[str, float]]] = {}
    system_well_metrics: dict[str, list[dict[str, Any]]] = {}
    resolved_zone_col = (
        zone_col
        if zone_col in work_df.columns
        else ("ZONE" if "ZONE" in work_df.columns else None)
    )
    if solve_per_zone and resolved_zone_col is not None:
        zones_raw = work_df[resolved_zone_col].fillna("Unknown").astype(str).to_numpy()
        fb_col_opt = next(
            (c for c in ("FAULT_BLOCK", "fault_block") if c in work_df.columns),
            None,
        )
        ps_col_opt = next(
            (c for c in ("PRESSURE_SYSTEM", "pressure_system") if c in work_df.columns),
            None,
        )
        blocks_raw = (
            work_df[fb_col_opt]
            .where(work_df[fb_col_opt].notna(), "")
            .astype(str)
            .str.strip()
            .to_numpy()
            if fb_col_opt
            else np.array([""] * len(work_df), dtype=object)
        )
        psys_raw = (
            work_df[ps_col_opt]
            .where(work_df[ps_col_opt].notna(), "")
            .astype(str)
            .str.strip()
            .to_numpy()
            if ps_col_opt
            else np.array([""] * len(work_df), dtype=object)
        )
        # Detect zones spanning multiple distinct fault blocks so same-named sands
        # in separate fault blocks do not collide into one FWL.
        zone_distinct_blocks: dict[str, set[str]] = {}
        for z_v, fb_v in zip(zones_raw, blocks_raw, strict=False):
            z_u = z_v.strip().upper()
            if z_u and fb_v:
                zone_distinct_blocks.setdefault(z_u, set()).add(fb_v.upper())
        multi_block_zones = {
            z_u for z_u, bs in zone_distinct_blocks.items() if len(bs) > 1
        }

        resolved_systems_list = []
        for z_v, fb_v in zip(zones_raw, blocks_raw, strict=False):
            z_c = z_v.strip()
            z_u = z_c.upper()
            fb_u = fb_v.upper()
            if fb_u and (fb_u, z_u) in block_zone_to_group_ci:
                resolved_systems_list.append(block_zone_to_group_ci[(fb_u, z_u)])
            elif z_u in zone_to_group_ci:
                resolved_systems_list.append(zone_to_group_ci[z_u])
            elif fb_v and z_u in multi_block_zones:
                resolved_systems_list.append(f"{fb_v} · {z_c}")
            else:
                resolved_systems_list.append(z_c)
        systems_raw = np.array(resolved_systems_list, dtype=object)
        sw_shm_full = sw_shm_full.copy()
        hafwl = hafwl.copy()
        pc_res = pc_res.copy()
        # Sort unique systems by median depth so table is ordered stratigraphically
        unique_systems = [
            s
            for s in pd.unique(systems_raw)
            if str(s).strip() and str(s).strip().upper() not in ("NAN", "NONE", "<NA>")
        ]
        unique_systems.sort(
            key=lambda sn: float(
                np.nanmedian(depth_arr[systems_raw == sn])
                if np.any(systems_raw == sn)
                else 0.0
            )
        )
        for sys_name in unique_systems:
            sys_str = str(sys_name)
            is_custom_grp = sys_str in group_members_map
            members_in_data = sorted(
                {
                    str(z).strip()
                    for z in zones_raw[systems_raw == sys_str]
                    if str(z).strip()
                    and str(z).strip().upper() not in ("NAN", "NONE", "<NA>")
                }
            )
            member_zones = (
                list(group_members_map[sys_str])
                if is_custom_grp
                else members_in_data or [sys_str]
            )

            z_mask = res_mask & (systems_raw == sys_str)
            if int(np.sum(z_mask)) < 3:
                z_mask = (
                    (systems_raw == sys_str)
                    & np.isfinite(depth_arr)
                    & np.isfinite(sw_log_arr)
                    & np.isfinite(phit_arr)
                    & (phit_arr > 0)
                    & (~is_non_res)
                )
                if is_leverett:
                    z_mask = z_mask & np.isfinite(perm_arr) & (perm_arr > 0)
            n_z = int(np.sum(z_mask))
            if n_z < 3:
                continue

            z_depths = depth_arr[z_mask]
            z_d_min = float(np.nanmin(z_depths))
            z_d_max = float(np.nanmax(z_depths))
            z_span = max(z_d_max - z_d_min, 25.0)
            z_low = z_d_min - 0.15 * z_span
            z_high = z_d_max + 0.60 * z_span

            sys_prior_rec = mdt_prior_by_key_ci.get(sys_str.upper())
            if sys_prior_rec is None:
                for mz in member_zones:
                    sys_prior_rec = mdt_prior_by_key_ci.get(mz.strip().upper())
                    if sys_prior_rec is not None:
                        break
            sys_mdt_prior = (
                sys_prior_rec["fwl"] if sys_prior_rec is not None else mdt_fwl
            )
            sys_mdt_tol = (
                sys_prior_rec.get("tolerance")
                if sys_prior_rec is not None
                else mdt_tolerance
            )

            # Resolve system-specific fluid regime & optional 3-phase GOC
            sys_fl_ov = fluid_by_key_ci.get(sys_str.upper())
            if sys_fl_ov is None:
                for mz in member_zones:
                    sys_fl_ov = fluid_by_key_ci.get(mz.strip().upper())
                    if sys_fl_ov is not None:
                        break
            sys_is_3phase = sys_fl_ov == "gas_oil_water" or (
                sys_fl_ov is None and global_is_3phase
            )
            sys_goc_val: Optional[float] = None
            if sys_is_3phase:
                sys_goc_val = goc_by_key_ci.get(sys_str.upper())
                if sys_goc_val is None:
                    for mz in member_zones:
                        sys_goc_val = goc_by_key_ci.get(mz.strip().upper())
                        if sys_goc_val is not None:
                            break
                if sys_goc_val is None:
                    sys_goc_val = global_goc_val

            if (
                sys_mdt_prior is not None
                and sys_mdt_tol is not None
                and sys_mdt_tol > 0
            ):
                z_low = float(sys_mdt_prior) - abs(float(sys_mdt_tol))
                z_high = float(sys_mdt_prior) + abs(float(sys_mdt_tol))
            elif sys_mdt_prior is not None:
                z_low = min(z_low, float(sys_mdt_prior) - 0.25 * z_span)
                z_high = max(z_high, float(sys_mdt_prior) + 0.25 * z_span)

            # Physical constraint per system: FWL >= ODT within this communicating system
            z_hc_mask = (
                z_mask & (sw_log_arr < 0.75) & (phit_arr >= max(phit_cutoff, 0.05))
            )
            if is_leverett:
                z_hc_mask = z_hc_mask & (perm_arr >= max(perm_cutoff, 0.1))
            if np.any(z_hc_mask):
                z_odt = float(np.nanmax(depth_arr[z_hc_mask]))
                z_low = max(z_low, z_odt)

            if z_high <= z_low:
                z_high = z_low + max(0.25 * z_span, 30.0)

            z_w = weights[z_mask]
            z_w = z_w / np.maximum(np.sum(z_w), 1e-12)
            z_grid = np.linspace(z_low, z_high, 120)
            z_losses = np.array(
                [
                    _compute_loss(
                        float(f),
                        cand_params=active_shm_params,
                        subset_mask=z_mask,
                        subset_weights=z_w,
                        prior_fwl=sys_mdt_prior,
                        prior_span=z_span,
                        active_goc=sys_goc_val,
                    )
                    for f in z_grid
                ],
                dtype=float,
            )
            z_best_i = int(np.argmin(z_losses))
            z_l = float(z_grid[max(0, z_best_i - 2)])
            z_r = float(z_grid[min(len(z_grid) - 1, z_best_i + 2)])
            if z_r > z_l:
                z_opt = minimize_scalar(
                    lambda f, _mask=z_mask, _weights=z_w, _p=sys_mdt_prior, _sp=z_span, _g=sys_goc_val: (
                        _compute_loss(
                            float(f),
                            cand_params=active_shm_params,
                            subset_mask=_mask,
                            subset_weights=_weights,
                            prior_fwl=_p,
                            prior_span=_sp,
                            active_goc=_g,
                        )
                    ),
                    bounds=(z_l, z_r),
                    method="bounded",
                )
                fwl_zone_opt = (
                    float(z_opt.x)
                    if z_opt.fun <= z_losses[z_best_i]
                    else float(z_grid[z_best_i])
                )
            else:
                fwl_zone_opt = float(z_grid[z_best_i])

            if sys_is_3phase:
                sys_is_gas = False
                sys_contact_type = "OWC"
                sys_fluid_label = "gas_oil_water"
            elif sys_fl_ov == "gas":
                sys_is_gas = True
                sys_contact_type = "GWC"
                sys_fluid_label = "gas"
            elif sys_fl_ov == "oil":
                sys_is_gas = False
                sys_contact_type = "OWC"
                sys_fluid_label = "oil"
            elif fl_sys in ("gas", "gas_water", "gas-water"):
                sys_is_gas = True
                sys_contact_type = "GWC"
                sys_fluid_label = "gas"
            elif fl_sys in ("oil", "oil_water", "oil-water"):
                sys_is_gas = False
                sys_contact_type = "OWC"
                sys_fluid_label = "oil"
            else:
                sys_is_gas = bool(np.any(gas_mask_full[z_mask]))
                sys_contact_type = "GWC" if sys_is_gas else "OWC"
                sys_fluid_label = "gas" if sys_is_gas else "auto"

            # Per-well FWL spread check within this system (compartmentalization / tilt hint)
            sys_wells = pd.unique(wells_arr[z_mask])
            wells_in_sys = int(len(sys_wells))
            fwl_well_spread: Optional[float] = None
            sys_w_rows: list[dict[str, Any]] = []
            if solve_per_well and wells_in_sys >= 1:
                per_w_fwls: list[float] = []
                z_grid_sub = z_grid[::3]
                for sw_name in sys_wells:
                    sw_mask = z_mask & (wells_arr == sw_name)
                    n_sw = int(np.sum(sw_mask))
                    if n_sw < 5:
                        continue
                    sw_w = weights[sw_mask]
                    sw_w = sw_w / np.maximum(np.sum(sw_w), 1e-12)
                    sw_grid_l = np.array(
                        [
                            _compute_loss(
                                float(f),
                                cand_params=active_shm_params,
                                subset_mask=sw_mask,
                                subset_weights=sw_w,
                                prior_fwl=None,
                                prior_span=z_span,
                            )
                            for f in z_grid_sub
                        ],
                        dtype=float,
                    )
                    w_fwl_est = float(z_grid_sub[int(np.argmin(sw_grid_l))])
                    per_w_fwls.append(w_fwl_est)
                    sys_w_rows.append(
                        {
                            "well_name": str(sw_name),
                            "n_samples": n_sw,
                            "fwl_well": round(w_fwl_est, 2),
                            "fwl_system": round(float(fwl_zone_opt), 2),
                            "fwl_offset_from_system": round(
                                float(w_fwl_est - fwl_zone_opt), 2
                            ),
                        }
                    )
                if len(per_w_fwls) >= 2:
                    fwl_well_spread = round(float(max(per_w_fwls) - min(per_w_fwls)), 2)

            system_grid_profiles[sys_str] = [
                {"fwl": round(float(fv), 2), "objective_loss": round(float(lv), 5)}
                for fv, lv in zip(z_grid[::2], z_losses[::2], strict=True)
            ]
            system_well_metrics[sys_str] = sys_w_rows

            z_phi = phit_arr[z_mask]
            z_perm = perm_arr[z_mask]
            z_tz_phi = phit_arr[z_hc_mask] if np.any(z_hc_mask) else z_phi
            z_tz_perm = perm_arr[z_hc_mask] if np.any(z_hc_mask) else z_perm
            z_tz = analyze_transition_zone(
                fwl=fwl_zone_opt,
                model=model,
                shm_params=active_shm_params,
                phit=z_tz_phi,
                perm=z_tz_perm,
                ift=ift_sample_arr[z_mask],
                theta=theta,
                gw=gw,
                ghc=ghc_sample_arr[z_mask],
                unit=unit,
            )

            z_all_mask = systems_raw == sys_str
            if sys_goc_val is not None:
                z_all_ghc, z_all_ift = effective_3phase_ghc_and_ift(
                    depth_arr[z_all_mask],
                    fwl=fwl_zone_opt,
                    goc=sys_goc_val,
                    gw=gw,
                    goil=ghc,
                    ggas=ggas,
                    ift_oil=ift,
                    ift_gas=ift_gas,
                )
            else:
                z_all_ghc = ghc_sample_arr[z_all_mask]
                z_all_ift = ift_sample_arr[z_all_mask]
            z_sw_pred_all = np.asarray(
                predict_sw_shm(
                    df=work_df.loc[z_all_mask],
                    fwl=fwl_zone_opt,
                    model=model,
                    shm_params=active_shm_params,
                    swirr=swirr[z_all_mask] if isinstance(swirr, np.ndarray) else swirr,
                    ift=z_all_ift,
                    theta=theta,
                    gw=gw,
                    ghc=z_all_ghc,
                    depth_col=d_col,
                    phit_col=phit_col,
                    perm_col=perm_col,
                    phie_col=phie_col,
                    rock_flag_col=rock_flag_col,
                    well_col=well_col,
                    non_reservoir_flags=non_reservoir_flags,
                    unit=unit,
                    clip=True,
                ),
                dtype=float,
            )
            # Update SW_SHM, HAFWL, PC_RES, and BVW_SHM for this system using its system-specific FWL
            sw_shm_full[z_all_mask] = z_sw_pred_all
            z_hafwl = np.maximum(fwl_zone_opt - depth_arr[z_all_mask], 0.0)
            hafwl[z_all_mask] = z_hafwl
            pc_res[z_all_mask] = z_hafwl * (gw - z_all_ghc) * conv

            z_obs = sw_log_arr[z_mask]
            z_pred = sw_shm_full[z_mask]
            z_rmse = float(np.sqrt(np.mean((z_obs - z_pred) ** 2)))
            z_mae = float(np.mean(np.abs(z_obs - z_pred)))
            z_bvw_rmse = float(np.sqrt(np.mean((z_phi * (z_obs - z_pred)) ** 2)))
            z_ss_res = float(np.sum((z_obs - z_pred) ** 2))
            z_ss_tot = float(np.sum((z_obs - np.mean(z_obs)) ** 2))
            z_r2 = (
                float(max(0.0, 1.0 - z_ss_res / z_ss_tot)) if z_ss_tot > 1e-12 else 0.0
            )

            fwl_rounded = round(float(fwl_zone_opt), 2)
            fwl_by_group[sys_str] = fwl_rounded
            sys_fb_vals = sorted(
                {str(b).strip() for b in blocks_raw[z_mask] if str(b).strip()}
            )
            sys_ps_vals = sorted(
                {str(s).strip() for s in psys_raw[z_mask] if str(s).strip()}
            )
            sys_fb = group_fault_block_map.get(sys_str) or (
                sys_fb_vals[0] if len(sys_fb_vals) == 1 else None
            )
            sys_ps = group_pressure_system_map.get(sys_str) or (
                sys_ps_vals[0] if len(sys_ps_vals) == 1 else None
            )
            for mz in member_zones:
                mz_str = str(mz).strip()
                if sys_fb:
                    fwl_by_zone[f"{sys_fb}::{mz_str}"] = fwl_rounded
                if mz_str.upper() not in multi_block_zones:
                    fwl_by_zone[mz_str] = fwl_rounded
            fwl_by_zone[sys_str] = fwl_rounded

            zone_rows.append(
                {
                    "zone": sys_str,
                    "is_group": is_custom_grp,
                    "member_zones": member_zones,
                    "fault_block": sys_fb,
                    "pressure_system": sys_ps,
                    "wells_count": wells_in_sys,
                    "fwl_well_spread": fwl_well_spread,
                    "fluid_system": sys_fluid_label,
                    "n_samples": n_z,
                    "d_min": round(z_d_min, 2),
                    "d_max": round(z_d_max, 2),
                    "fwl": fwl_rounded,
                    "goc": round(float(sys_goc_val), 2)
                    if sys_goc_val is not None
                    else None,
                    "mdt_fwl": round(float(sys_mdt_prior), 2)
                    if sys_mdt_prior is not None
                    else None,
                    "mdt_tolerance": round(float(sys_mdt_tol), 2)
                    if sys_mdt_tol is not None
                    else None,
                    "fwl_reconciliation_diff": (
                        round(float(fwl_zone_opt - float(sys_mdt_prior)), 2)
                        if sys_mdt_prior is not None
                        else None
                    ),
                    "owc": round(float(z_tz["owc"]), 2),
                    "gwc": round(float(z_tz["owc"]), 2) if sys_is_gas else None,
                    "contact": round(float(z_tz["owc"]), 2),
                    "contact_type": sys_contact_type,
                    "ttz": round(float(z_tz["ttz"]), 2),
                    "capillary_entry_height": round(
                        float(z_tz["capillary_entry_height"]), 2
                    ),
                    "transition_zone_thickness": round(
                        float(z_tz["transition_zone_thickness"]), 2
                    ),
                    "rmse": round(z_rmse, 4),
                    "mae": round(z_mae, 4),
                    "bvw_rmse": round(z_bvw_rmse, 4),
                    "r2": round(z_r2, 4),
                }
            )

        if fwl_by_zone:
            work_df["SW_SHM"] = sw_shm_full
            work_df["BVW_SHM"] = phit_arr * sw_shm_full
            work_df["HAFWL"] = hafwl
            work_df["PC_RES"] = pc_res
            sw_obs_res = sw_log_arr[res_mask]
            sw_pred_res = sw_shm_full[res_mask]
            global_rmse = float(np.sqrt(np.mean((sw_obs_res - sw_pred_res) ** 2)))
            global_mae = float(np.mean(np.abs(sw_obs_res - sw_pred_res)))
            global_bvw_rmse = float(
                np.sqrt(np.mean((phi_res * (sw_obs_res - sw_pred_res)) ** 2))
            )
            ss_res = float(np.sum((sw_obs_res - sw_pred_res) ** 2))
            ss_tot = float(np.sum((sw_obs_res - np.mean(sw_obs_res)) ** 2))
            global_r2 = (
                float(max(0.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-12 else 0.0
            )

    zone_metrics_df = pd.DataFrame(zone_rows)

    fwl_reconciliation_diff = (
        float(opt_fwl - float(mdt_fwl)) if mdt_fwl is not None else None
    )

    # Extract comprehensive fluid limits and contacts per well and system/zone
    goc_extract_dict: dict[str, float] = {}
    if global_goc_val is not None:
        goc_extract_dict["default"] = global_goc_val
    for gk, gv in (goc_by_zone or {}).items():
        if gv is not None and np.isfinite(float(gv)):
            goc_extract_dict[str(gk).strip()] = float(gv)
    for gname, ggoc in group_goc_map.items():
        goc_extract_dict[gname] = ggoc

    contacts_df = extract_fluid_contacts_and_limits(
        df=work_df,
        depth_col=depth_col,
        sw_col=sw_col,
        well_col=well_col,
        zone_col=zone_col,
        pressure_df=pressure_df,
        fwl_dict={**fwl_by_zone, **fwl_by_group} or {"default": opt_fwl},
        goc_dict=goc_extract_dict or None,
        fluid_system=fl_sys,
        zone_groups=zone_groups,
        fluid_system_by_zone=fluid_system_by_zone,
    )

    return {
        "fwl": opt_fwl,
        "fwl_by_zone": fwl_by_zone,
        "fwl_by_group": fwl_by_group,
        "owc": tz_info["owc"],
        "gwc": tz_info["owc"] if is_gas_sys else None,
        "contact": tz_info["owc"],
        "contact_type": contact_type,
        "ttz": tz_info["ttz"],
        "capillary_entry_height": tz_info["capillary_entry_height"],
        "transition_zone_thickness": tz_info["transition_zone_thickness"],
        "rmse": global_rmse,
        "mae": global_mae,
        "r2": global_r2,
        "bvw_rmse": global_bvw_rmse,
        "mdt_fwl": float(mdt_fwl) if mdt_fwl is not None else None,
        "mdt_details": mdt_details,
        "fwl_reconciliation_diff": fwl_reconciliation_diff,
        "shm_params": active_shm_params,
        "well_metrics": well_metrics_df,
        "zone_metrics": zone_metrics_df,
        "grid_profile": grid_profile_df,
        "system_grid_profiles": system_grid_profiles,
        "system_well_metrics": system_well_metrics,
        "fluid_contacts": contacts_df,
        "df": work_df,
    }


# provenance: exempt
def extract_fluid_contacts_and_limits(
    df: pd.DataFrame,
    depth_col: str = "TVD",
    sw_col: str = "SWT",
    phit_col: str = "PHIT",
    vsh_col: str = "VSH",
    well_col: str = "WELL_NAME",
    zone_col: Optional[str] = "ZONES",
    fault_block_col: Optional[str] = "FAULT_BLOCK",
    pressure_df: Optional[pd.DataFrame] = None,
    fwl_dict: Optional[Dict[str, float]] = None,
    goc_dict: Optional[Dict[str, float]] = None,
    sw_pay_cutoff: float = 0.65,
    sw_water_cutoff: float = 0.90,
    phit_cutoff: float = 0.05,
    vsh_cutoff: float = 0.50,
    min_sand_thickness: float = 1.0,
    min_sand_samples: int = 5,
    require_pay: bool = True,
    fluid_system: str = "auto",
    strict_columns: bool = False,
    zone_groups: Optional[list[dict]] = None,
    fluid_system_by_zone: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Extract comprehensive petrophysical fluid limits and contacts per well and per zone.

    Identifies and classifies fluid contacts and transition limits from log saturation profiles,
    formation pressure tests (MDT/RFT/FPT), and zonal intervals:
    - Gas limits & contacts: GUT (Gas Up To), GDT (Gas Down To), GOC (Gas-Oil Contact), GWC (Gas-Water Contact)
    - Oil limits & contacts: OUT (Oil Up To), ODT (Oil Down To), OWC (Oil-Water Contact)
    - Water limits & contacts: WUT (Water Up To), FWL (Free Water Level)
    Note: WDT (Water Down To) is explicitly excluded as it carries no petrophysical utility.

    Args:
        df (pd.DataFrame): Well log DataFrame containing depth, water saturation, porosity, and clay/shale curves.
        depth_col (str, optional): Depth column name (TVDSS, TVD, or DEPTH). Defaults to "TVD".
        sw_col (str, optional): Water saturation column name. Defaults to "SWT".
        phit_col (str, optional): Total porosity column name. Defaults to "PHIT".
        vsh_col (str, optional): Shale/clay volume column name. Defaults to "VSH".
        well_col (str, optional): Well identifier column name. Defaults to "WELL_NAME".
        zone_col (str, optional): Reservoir zonation column name. Defaults to "ZONES".
        fault_block_col (str, optional): Fault block column name. Defaults to "FAULT_BLOCK".
        pressure_df (pd.DataFrame, optional): Formation pressure test DataFrame with columns ['DEPTH', 'PRESSURE', 'FLUID_TYPE'].
        fwl_dict (dict[str, float], optional): Optional dictionary mapping zone/well names to Free Water Level depths.
        sw_pay_cutoff (float, optional): Maximum water saturation threshold for hydrocarbon pay. Defaults to 0.65.
        sw_water_cutoff (float, optional): Minimum water saturation threshold for 100% water zone. Defaults to 0.90.
        phit_cutoff (float, optional): Minimum porosity threshold for reservoir rock. Defaults to 0.05.
        vsh_cutoff (float, optional): Maximum shale volume threshold for reservoir rock. Defaults to 0.50.
        min_sand_thickness (float, optional): Minimum vertical net sand thickness required to declare a contact. Defaults to 1.0.
        min_sand_samples (int, optional): Minimum consecutive reservoir samples. Defaults to 5.
        require_pay (bool, optional): Whether to require active pay intervals when establishing contacts. Defaults to True.
        fluid_system (str, optional): Fluid system constraint (`'auto'`, `'oil'`, `'gas'`, `'oil_gas'`). Defaults to `'auto'`.
        strict_columns (bool, optional): Use exactly `sw_col` and `phit_col` with no fallback to other
            saturation/porosity curves (keeps the PHIE/SWE vs PHIT/SWT basis unambiguous). Defaults to False.

    Returns:
        pd.DataFrame: Table of detected fluid contacts and limits with columns:
            ['well_name', 'zone', 'fault_block', 'contact_type', 'depth', 'source', 'remarks'].
    """
    contact_cols = [
        "well_name",
        "zone",
        "fault_block",
        "contact_type",
        "depth",
        "source",
        "remarks",
    ]
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=contact_cols)

    work_df = df.copy()

    # Depth column resolution (prefer TVDSS)
    z_col = None
    for cand in (
        "TVDSS",
        "DEPT_TVDSS",
        "DEPTH_TVDSS",
        "TVD_SS",
        depth_col,
        "TVD",
        "DEPTH",
    ):
        if (
            cand in work_df.columns
            and pd.to_numeric(work_df[cand], errors="coerce").notna().sum() >= 2
        ):
            z_col = cand
            break
    if z_col is None:
        return pd.DataFrame(columns=contact_cols)

    # Coerce depth to positive TVDSS
    z_vals = pd.to_numeric(work_df[z_col], errors="coerce")
    if (z_vals.dropna() < 0).mean() > 0.8:
        z_vals = z_vals.abs()
    work_df["_DEPTH_CALC"] = z_vals

    # Resolve well, zone, fault block
    w_col = next(
        (c for c in (well_col, "WELL_NAME", "WELL", "UWI") if c in work_df.columns),
        None,
    )
    if w_col is None:
        work_df["_WELL_NAME"] = "Field"
        w_col = "_WELL_NAME"

    z_name_col = next(
        (c for c in (zone_col, "ZONES", "ZONE", "FORMATION") if c in work_df.columns),
        None,
    )
    fb_col = next(
        (
            c
            for c in (fault_block_col, "FAULT_BLOCK", "FAULTBLOCK", "BLOCK")
            if c in work_df.columns
        ),
        None,
    )

    # Saturation, porosity, vsh
    s_col = next(
        (
            c
            for c in (
                (sw_col,)
                if strict_columns
                else (sw_col, "SW", "SWT", "SWE", "SW_WS", "SW_ARCHIE")
            )
            if c in work_df.columns
        ),
        None,
    )
    if s_col is None:
        return pd.DataFrame(columns=contact_cols)
    work_df["_SW_CALC"] = pd.to_numeric(work_df[s_col], errors="coerce").clip(0.0, 1.0)

    p_col = next(
        (
            c
            for c in (
                (phit_col,)
                if strict_columns
                else (phit_col, "PHIT", "POR", "PHIE", "POROSITY")
            )
            if c in work_df.columns
        ),
        None,
    )
    if p_col is not None:
        work_df["_PHIT_CALC"] = pd.to_numeric(work_df[p_col], errors="coerce").clip(
            0.0, 0.5
        )
    else:
        work_df["_PHIT_CALC"] = 0.20

    v_col = next(
        (
            c
            for c in (vsh_col, "VSH", "VCL", "VSHALE", "GR_NORM")
            if c in work_df.columns
        ),
        None,
    )
    if v_col is not None:
        work_df["_VSH_CALC"] = pd.to_numeric(work_df[v_col], errors="coerce").clip(
            0.0, 1.0
        )
    else:
        work_df["_VSH_CALC"] = 0.0

    # Gas indicator (either explicit GAS flag/RHOB crossover or RHO_HC)
    has_gas_curve = "GAS_FLAG" in work_df.columns or "IS_GAS" in work_df.columns

    # Hydraulic zone grouping lookup (optional)
    (
        zone_to_group_ci,
        group_members_map,
        group_fluid_map,
        _,
        _,
        group_goc_map,
        block_zone_to_group_ci,
        _,
        _,
    ) = _normalize_zone_groups(zone_groups)
    goc_lookup_ci: dict[str, float] = {}
    for gk, gv in (goc_dict or {}).items():
        if gk and gv is not None and np.isfinite(float(gv)):
            goc_lookup_ci[str(gk).strip().upper()] = float(gv)
    for gname, ggoc in group_goc_map.items():
        goc_lookup_ci[gname.upper()] = ggoc
    fl_by_sys_ci: dict[str, str] = {}
    for zk, fv in (fluid_system_by_zone or {}).items():
        zk_u = str(zk or "").strip().upper()
        fv_l = str(fv or "").strip().lower()
        if zk_u and fv_l:
            fl_by_sys_ci[zk_u] = fv_l
    for gname, gfl in group_fluid_map.items():
        fl_by_sys_ci[gname.upper()] = gfl

    records = []

    # Group by well and optionally system/zone
    group_cols = [w_col]
    if z_name_col:
        if zone_to_group_ci or block_zone_to_group_ci:
            z_vals_c = work_df[z_name_col].fillna("Unknown").astype(str).tolist()
            fb_vals_c = (
                work_df[fb_col]
                .where(work_df[fb_col].notna(), "")
                .astype(str)
                .str.strip()
                .tolist()
                if fb_col and fb_col in work_df.columns
                else [""] * len(work_df)
            )
            work_df["_SYSTEM_CALC"] = [
                block_zone_to_group_ci.get((fb_v.upper(), z_v.strip().upper()))
                or zone_to_group_ci.get(z_v.strip().upper(), z_v.strip())
                for z_v, fb_v in zip(z_vals_c, fb_vals_c, strict=False)
            ]
            group_cols.append("_SYSTEM_CALC")
        else:
            group_cols.append(z_name_col)

    for keys, grp in work_df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        well_val = str(keys[0])
        zone_val = str(keys[1]) if len(keys) > 1 and pd.notna(keys[1]) else None
        member_zones_val = group_members_map.get(zone_val or "", [])
        zone_desc = (
            f"{zone_val} [{', '.join(member_zones_val)}]"
            if zone_val and len(member_zones_val) > 1
            else (zone_val or "reservoir")
        )
        fb_val = (
            str(grp[fb_col].dropna().iloc[0])
            if fb_col and fb_col in grp.columns and grp[fb_col].notna().any()
            else None
        )

        valid = grp[
            grp["_DEPTH_CALC"].notna()
            & grp["_SW_CALC"].notna()
            & (grp["_PHIT_CALC"] >= phit_cutoff)
            & (grp["_VSH_CALC"] <= vsh_cutoff)
        ].sort_values(by="_DEPTH_CALC")

        # Petrophysical Sand Validation:
        # A zone without minimum reservoir sand cannot contain or produce fluids.
        # Eliminates non-reservoir shale/tuff/marl formations (e.g. Sele, Balder Tuff, Montrose shale).
        if len(valid) < min_sand_samples:
            continue

        depths = valid["_DEPTH_CALC"].to_numpy()
        sand_thickness = float(np.max(depths) - np.min(depths))
        if sand_thickness < min_sand_thickness and len(valid) < 10:
            continue

        sws = valid["_SW_CALC"].to_numpy()
        is_hc = sws < sw_pay_cutoff
        is_water = sws >= sw_water_cutoff

        # If require_pay is True, do not register contacts for 100% wet / non-pay zones
        # (prevents auto-setting WUT at the top of purely wet zones where no hydrocarbon exists)
        if require_pay and not np.any(is_hc):
            continue

        # Gas vs Oil separation if gas indicator, 3-phase GOC, or fluid system specified
        sys_fl_override = (
            fl_by_sys_ci.get((zone_val or "").strip().upper()) if zone_val else None
        )
        fl_sys_norm = str(sys_fl_override or fluid_system or "auto").strip().lower()
        z_goc_val: Optional[float] = None
        if zone_val:
            z_goc_val = goc_lookup_ci.get(zone_val.strip().upper())
            if z_goc_val is None and member_zones_val:
                for mz in member_zones_val:
                    z_goc_val = goc_lookup_ci.get(mz.strip().upper())
                    if z_goc_val is not None:
                        break
        if z_goc_val is None:
            z_goc_val = goc_lookup_ci.get("DEFAULT")

        if fl_sys_norm in ("gas", "gas_water", "gas-water"):
            is_gas = is_hc
            is_oil = np.zeros(len(depths), dtype=bool)
        elif fl_sys_norm in ("oil", "oil_water", "oil-water"):
            is_gas = np.zeros(len(depths), dtype=bool)
            is_oil = is_hc
        elif (
            fl_sys_norm
            in ("gas_oil_water", "3phase", "3_phase", "oil_gas", "gas-oil-water")
            and z_goc_val is not None
        ):
            is_gas = is_hc & (depths < z_goc_val)
            is_oil = is_hc & (depths >= z_goc_val)
        elif has_gas_curve:
            gas_col = "GAS_FLAG" if "GAS_FLAG" in valid.columns else "IS_GAS"
            is_gas = is_hc & (valid[gas_col].to_numpy() > 0.5)
            is_oil = is_hc & ~is_gas
        else:
            is_gas = np.zeros(len(depths), dtype=bool)
            is_oil = is_hc

        # 1. Gas Up To (GUT) & Gas Down To (GDT)
        if np.any(is_gas):
            gut = float(np.min(depths[is_gas]))
            gdt = float(np.max(depths[is_gas]))
            records.append(
                {
                    "well_name": well_val,
                    "zone": zone_val,
                    "fault_block": fb_val,
                    "contact_type": "GUT",
                    "depth": gut,
                    "source": "Log Evaluation (Gas column top)",
                    "remarks": f"Proved Gas Up To at {gut:.1f} m TVDss in {zone_val or 'reservoir'}",
                }
            )
            records.append(
                {
                    "well_name": well_val,
                    "zone": zone_val,
                    "fault_block": fb_val,
                    "contact_type": "GDT",
                    "depth": gdt,
                    "source": "Log Evaluation (Lowest proved gas pay)",
                    "remarks": f"Proved Gas Down To at {gdt:.1f} m TVDss in {zone_val or 'reservoir'}",
                }
            )

        # 2. Oil Up To (OUT) & Oil Down To (ODT)
        if np.any(is_oil):
            out = float(np.min(depths[is_oil]))
            odt = float(np.max(depths[is_oil]))
            records.append(
                {
                    "well_name": well_val,
                    "zone": zone_val,
                    "fault_block": fb_val,
                    "contact_type": "OUT",
                    "depth": out,
                    "source": "Log Evaluation (Oil column top)",
                    "remarks": f"Proved Oil Up To at {out:.1f} m TVDss in {zone_val or 'reservoir'}",
                }
            )
            records.append(
                {
                    "well_name": well_val,
                    "zone": zone_val,
                    "fault_block": fb_val,
                    "contact_type": "ODT",
                    "depth": odt,
                    "source": "Log Evaluation (Lowest proved oil pay, Sw < 0.65)",
                    "remarks": f"Proved Oil Down To at {odt:.1f} m TVDss in {zone_val or 'reservoir'} ({well_val})",
                }
            )

        # Lowest confirmed hydrocarbon base (ODT or GDT)
        hc_base = None
        if np.any(is_oil):
            hc_base = float(np.max(depths[is_oil]))
        elif np.any(is_gas):
            hc_base = float(np.max(depths[is_gas]))

        # 3. Water Up To (WUT) - shallowest proved water in the basal water leg
        # Note: WDT is explicitly omitted
        if hc_base is not None:
            # When hydrocarbon is present in the zone, WUT is the shallowest proved 100% water BELOW the HC column
            basal_water_mask = is_water & (depths >= hc_base)
            if np.any(basal_water_mask):
                wut = float(np.min(depths[basal_water_mask]))
                records.append(
                    {
                        "well_name": well_val,
                        "zone": zone_val,
                        "fault_block": fb_val,
                        "contact_type": "WUT",
                        "depth": wut,
                        "source": "Log Evaluation (100% Sw water leg below HC)",
                        "remarks": f"Proved Water Up To at {wut:.1f} m TVDss in {zone_val or 'reservoir'} (below ODT {hc_base:.1f}m)",
                    }
                )
        else:
            # 100% wet reservoir interval without confirmed hydrocarbon pay (only reached if require_pay=False)
            if np.any(is_water):
                wut = float(np.min(depths[is_water]))
                records.append(
                    {
                        "well_name": well_val,
                        "zone": zone_val,
                        "fault_block": fb_val,
                        "contact_type": "WUT",
                        "depth": wut,
                        "source": "Log Evaluation (100% Water-bearing Sand)",
                        "remarks": f"Proved Water-bearing Sand top at {wut:.1f} m TVDss in {zone_val or 'reservoir'} (aquifer interval)",
                    }
                )

        # 4. Inferred Discrete Contacts (GOC, GWC, OWC)
        # Only declare a log-identifiable contact when upper and lower fluids sit in
        # continuous reservoir sand without an intervening non-reservoir shale barrier.
        raw_steps = np.diff(depths)
        pos_steps = raw_steps[raw_steps > 1e-6]
        median_step = float(np.median(pos_steps)) if pos_steps.size > 0 else 0.5
        max_barrier_gap = max(3.0, 1.5 * median_step)

        def _is_continuous_reservoir(
            z_top: float,
            z_bot: float,
            res_depths: np.ndarray = depths,
            gap_limit: float = max_barrier_gap,
        ) -> bool:
            if z_bot <= z_top:
                return False
            span = res_depths[
                (res_depths >= z_top - 1e-6) & (res_depths <= z_bot + 1e-6)
            ]
            if span.size < 2:
                return (z_bot - z_top) <= gap_limit
            return float(np.max(np.diff(span))) <= gap_limit

        if np.any(is_gas) and np.any(is_oil):
            gdt_val = float(np.max(depths[is_gas]))
            out_below_gas = depths[is_oil & (depths >= gdt_val)]
            out_val = (
                float(np.min(out_below_gas))
                if out_below_gas.size > 0
                else float(np.min(depths[is_oil]))
            )
            if gdt_val <= out_val and _is_continuous_reservoir(gdt_val, out_val):
                goc = round(float((gdt_val + out_val) / 2.0), 1)
                records.append(
                    {
                        "well_name": well_val,
                        "zone": zone_val,
                        "fault_block": fb_val,
                        "contact_type": "GOC",
                        "depth": goc,
                        "source": "Calculated (GDT-OUT midpoint bracket)",
                        "remarks": f"Gas-Oil Contact bracketed between GDT ({gdt_val:.1f}m) and OUT ({out_val:.1f}m)",
                    }
                )
        elif np.any(is_gas) and np.any(is_water):
            gdt_val = float(np.max(depths[is_gas]))
            basal_w = depths[is_water & (depths >= gdt_val)]
            if basal_w.size > 0:
                wut_val = float(np.min(basal_w))
                if gdt_val <= wut_val and _is_continuous_reservoir(gdt_val, wut_val):
                    gwc = round(float((gdt_val + wut_val) / 2.0), 1)
                    records.append(
                        {
                            "well_name": well_val,
                            "zone": zone_val,
                            "fault_block": fb_val,
                            "contact_type": "GWC",
                            "depth": gwc,
                            "source": "Calculated (GDT-WUT midpoint bracket)",
                            "remarks": f"Gas-Water Contact bracketed between GDT ({gdt_val:.1f}m) and WUT ({wut_val:.1f}m)",
                        }
                    )

        if np.any(is_oil) and np.any(is_water):
            odt_val = float(np.max(depths[is_oil]))
            basal_w = depths[is_water & (depths >= odt_val)]
            if basal_w.size > 0:
                wut_val = float(np.min(basal_w))
                if odt_val <= wut_val and _is_continuous_reservoir(odt_val, wut_val):
                    owc = round(float((odt_val + wut_val) / 2.0), 1)
                    records.append(
                        {
                            "well_name": well_val,
                            "zone": zone_val,
                            "fault_block": fb_val,
                            "contact_type": "OWC",
                            "depth": owc,
                            "source": "Calculated (ODT-WUT midpoint bracket)",
                            "remarks": f"Oil-Water Contact bracketed between ODT ({odt_val:.1f}m) and WUT ({wut_val:.1f}m)",
                        }
                    )

        # 5. Zonal / System or Well FWL if supplied
        if fwl_dict:
            z_fwl = fwl_dict.get(zone_val) if zone_val else None
            if z_fwl is None and member_zones_val:
                for mz in member_zones_val:
                    if mz in fwl_dict:
                        z_fwl = fwl_dict[mz]
                        break
            if z_fwl is None:
                z_fwl = fwl_dict.get(well_val) or fwl_dict.get("default")
            if z_fwl is not None:
                records.append(
                    {
                        "well_name": well_val,
                        "zone": zone_val,
                        "fault_block": fb_val,
                        "contact_type": "FWL",
                        "depth": round(float(z_fwl), 1),
                        "source": "FWL Optimizer (Capillary Pc = 0 datum)",
                        "remarks": f"Optimized Free Water Level (Pc = 0 datum) for {zone_desc}",
                    }
                )

    # 6. Pressure Test Integration (if pressure_df provided)
    if pressure_df is not None and not pressure_df.empty:
        p_df = pressure_df.copy()
        if "TVD" in p_df.columns or "DEPTH" in p_df.columns:
            p_z_col = "TVD" if "TVD" in p_df.columns else "DEPTH"
            for _, prow in p_df.iterrows():
                p_fl = str(prow.get("FLUID_TYPE") or prow.get("FLUID") or "").upper()
                p_wn = str(prow.get("WELL_NAME") or prow.get("WELL") or "Field")
                p_z = str(prow.get("ZONE") or prow.get("ZONES") or "") or None
                p_fb = str(prow.get("FAULT_BLOCK") or "") or None
                p_d = float(prow[p_z_col]) if pd.notna(prow[p_z_col]) else None
                if p_d is None:
                    continue
                if "GAS" in p_fl:
                    records.append(
                        {
                            "well_name": p_wn,
                            "zone": p_z,
                            "fault_block": p_fb,
                            "contact_type": "GDT",
                            "depth": p_d,
                            "source": "MDT Pre-test (Gas gradient point)",
                            "remarks": f"Proved gas by pressure testing at {p_d} m TVDss",
                        }
                    )
                elif "OIL" in p_fl:
                    records.append(
                        {
                            "well_name": p_wn,
                            "zone": p_z,
                            "fault_block": p_fb,
                            "contact_type": "ODT",
                            "depth": p_d,
                            "source": "MDT Pre-test (Oil gradient point)",
                            "remarks": f"Proved oil by pressure testing at {p_d} m TVDss",
                        }
                    )
                elif "WATER" in p_fl:
                    records.append(
                        {
                            "well_name": p_wn,
                            "zone": p_z,
                            "fault_block": p_fb,
                            "contact_type": "WUT",
                            "depth": p_d,
                            "source": "MDT Pre-test (Water gradient point)",
                            "remarks": f"Proved formation water by pressure testing at {p_d} m TVDss",
                        }
                    )

    out_df = pd.DataFrame(records, columns=contact_cols)
    if not out_df.empty:
        out_df = out_df.sort_values(by=["well_name", "depth"]).reset_index(drop=True)
    return out_df


def plot_fwl_reconciliation(
    opt_result: dict,
    depth_col: str = "DEPTH",
    sw_col: str = "SWT",
    well_col: str = "WELL_NAME",
    title: str = "Multi-Well Contact & Transition Zone Reconciliation",
):
    """Plot a 3-panel diagnostic figure for Multi-Well FWL Optimization & SHM Reconciliation.

    Panels:
      1. Objective Function Profile (Error vs. Candidate FWL) with optimal FWL, OWC, TTZ, and MDT FWL.
      2. Multi-Well Saturation vs. Depth Profile ($S_{w,log}$ vs. $S_{w,SHM}$) with contact horizons.
      3. $S_{w,log}$ vs. $S_{w,SHM}$ 1:1 Reconciliation Crossplot colored by well.

    Args:
        opt_result (dict): Dictionary returned by `optimize_fwl` (or `ContactOptimizer.result_`).
        depth_col (str, optional): Depth column name. Defaults to `'DEPTH'`.
        sw_col (str, optional): Log water saturation column name. Defaults to `'SWT'`.
        well_col (str, optional): Well column name. Defaults to `'WELL_NAME'`.
        title (str, optional): Figure title.

    Returns:
        matplotlib.figure.Figure: Diagnostic matplotlib Figure.
    """
    df = opt_result["df"]
    grid_df = opt_result["grid_profile"]
    fwl = opt_result["fwl"]
    owc = opt_result["owc"]
    ttz = opt_result["ttz"]
    mdt_fwl = opt_result.get("mdt_fwl")

    d_col = (
        depth_col
        if depth_col in df.columns
        else ("TVDSS" if "TVDSS" in df.columns else df.columns[0])
    )
    s_col = (
        sw_col if sw_col in df.columns else ("SW" if "SW" in df.columns else "SW_SHM")
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    fig.suptitle(title, fontsize=11, fontweight="bold")

    # Panel 1: Objective Loss vs. Candidate FWL
    ax0 = axes[0]
    ax0.plot(
        grid_df["objective_loss"],
        grid_df["fwl"],
        color="navy",
        lw=1.8,
        label="Objective Loss",
    )
    ax0.axhline(fwl, color="dodgerblue", ls="-", lw=1.8, label=f"Opt FWL = {fwl:.1f}")
    ax0.axhline(owc, color="forestgreen", ls="--", lw=1.4, label=f"OWC = {owc:.1f}")
    ax0.axhline(ttz, color="darkorange", ls=":", lw=1.4, label=f"TTZ = {ttz:.1f}")
    if mdt_fwl is not None:
        ax0.axhline(
            mdt_fwl, color="crimson", ls="-.", lw=1.5, label=f"MDT FWL = {mdt_fwl:.1f}"
        )
    ax0.invert_yaxis()
    ax0.set_xlabel("Objective Error (Sw / BVW)")
    ax0.set_ylabel("Depth (TVD / TVDSS)")
    ax0.set_title("FWL Objective Profile")
    ax0.grid(True, ls="--", alpha=0.5)
    ax0.legend(loc="best", fontsize=8)

    # Panel 2: Multi-Well Depth vs. Sw & Sw_SHM
    ax1 = axes[1]
    wells = df[well_col].unique() if well_col in df.columns else ["WELL"]
    cmap = plt.get_cmap("tab10")
    for idx, w in enumerate(wells):
        sub = (
            df[df[well_col] == w].sort_values(d_col)
            if well_col in df.columns
            else df.sort_values(d_col)
        )
        color = cmap(idx % 10)
        ax1.scatter(
            sub[s_col], sub[d_col], s=10, alpha=0.45, color=color, label=f"{w} Sw_log"
        )
        ax1.plot(sub["SW_SHM"], sub[d_col], lw=1.5, color=color, label=f"{w} Sw_SHM")
    ax1.axhline(fwl, color="dodgerblue", ls="-", lw=1.6, label="FWL")
    ax1.axhline(owc, color="forestgreen", ls="--", lw=1.3, label="OWC")
    ax1.axhline(ttz, color="darkorange", ls=":", lw=1.3, label="TTZ")
    ax1.invert_yaxis()
    ax1.set_xlim(0.0, 1.05)
    ax1.set_xlabel("Water Saturation (frac)")
    ax1.set_ylabel("Depth (TVD / TVDSS)")
    ax1.set_title("Multi-Well Transition Zone Profile")
    ax1.grid(True, ls="--", alpha=0.5)
    ax1.legend(loc="best", fontsize=7)

    # Panel 3: 1:1 Reconciliation Crossplot
    ax2 = axes[2]
    for idx, w in enumerate(wells):
        sub = df[df[well_col] == w] if well_col in df.columns else df
        ax2.scatter(
            sub[s_col],
            sub["SW_SHM"],
            s=14,
            alpha=0.6,
            color=cmap(idx % 10),
            label=str(w),
        )
    ax2.plot([0, 1], [0, 1], "k--", lw=1.2, label="1:1 Line")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel("Resistivity Sw (frac)")
    ax2.set_ylabel("SHM Sw (frac)")
    ax2.set_title(
        f"Sw Reconciliation (RMSE={opt_result['rmse']:.3f}, R²={opt_result['r2']:.2f})"
    )
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.legend(loc="best", fontsize=8)

    fig.tight_layout()
    return fig


class ContactOptimizer:
    """Multi-Well Free Water Level (FWL) & Capillary Transition Zone Optimizer.

    Object-oriented estimator that solves for the field-wide (and per-well) Free Water Level
    by minimizing the discrepancy between resistivity-derived water saturation ($S_w$) and
    capillary pressure Saturation-Height Modeling ($S_{w,SHM}$ via Leverett-$J$, Skelt-Harrison,
    or Cuddy) across multiple wells simultaneously, with optional MDT/RFT pressure reconciliation.
    """

    def __init__(
        self,
        model: str = "leverett_j",
        shm_params=None,
        ift: float = 30.0,
        theta: float = 30.0,
        gw: float = 1.05,
        ghc: float = 0.80,
        swirr=None,
        loss: str = "rmse",
        pore_volume_weighted: bool = False,
        equal_well_weights: bool = False,
        phit_cutoff: float = 0.03,
        perm_cutoff: float = 0.01,
        vshale_cutoff: float = 0.50,
        non_reservoir_flags=None,
        solve_per_well: bool = True,
        optimize_shm_params: bool = False,
        unit: str = "imperial",
    ):
        self.model = model
        self.shm_params = shm_params
        self.ift = ift
        self.theta = theta
        self.gw = gw
        self.ghc = ghc
        self.swirr = swirr
        self.loss = loss
        self.pore_volume_weighted = pore_volume_weighted
        self.equal_well_weights = equal_well_weights
        self.phit_cutoff = phit_cutoff
        self.perm_cutoff = perm_cutoff
        self.vshale_cutoff = vshale_cutoff
        self.non_reservoir_flags = non_reservoir_flags
        self.solve_per_well = solve_per_well
        self.optimize_shm_params = optimize_shm_params
        self.unit = unit

        self.result_: dict = None
        self.fwl_: float = None
        self.owc_: float = None
        self.ttz_: float = None
        self.shm_params_ = None
        self.well_metrics_: pd.DataFrame = None

    def fit(
        self,
        df: pd.DataFrame | dict,
        fwl_bounds: tuple = None,
        mdt_fwl: float = None,
        pressure_df: pd.DataFrame = None,
        mdt_tolerance: float = None,
        mdt_penalty_weight: float = 0.0,
        depth_col: str = "DEPTH",
        sw_col: str = "SWT",
        phit_col: str = "PHIT",
        perm_col: str = "PERM",
        phie_col: str = None,
        rock_flag_col: str = "ROCK_FLAG",
        well_col: str = "WELL_NAME",
        vshale_col: str = "VSHALE",
        saturation_method: str = "archie",
        archie_params: dict = None,
    ) -> "ContactOptimizer":
        """Fit the optimizer across single or multiple wells to solve for FWL and transition zone contacts."""
        self.result_ = optimize_fwl(
            df=df,
            model=self.model,
            shm_params=self.shm_params,
            fwl_bounds=fwl_bounds,
            ift=self.ift,
            theta=self.theta,
            gw=self.gw,
            ghc=self.ghc,
            swirr=self.swirr,
            depth_col=depth_col,
            sw_col=sw_col,
            phit_col=phit_col,
            perm_col=perm_col,
            phie_col=phie_col,
            rock_flag_col=rock_flag_col,
            well_col=well_col,
            vshale_col=vshale_col,
            phit_cutoff=self.phit_cutoff,
            perm_cutoff=self.perm_cutoff,
            vshale_cutoff=self.vshale_cutoff,
            non_reservoir_flags=self.non_reservoir_flags,
            loss=self.loss,
            pore_volume_weighted=self.pore_volume_weighted,
            equal_well_weights=self.equal_well_weights,
            mdt_fwl=mdt_fwl,
            pressure_df=pressure_df,
            mdt_tolerance=mdt_tolerance,
            mdt_penalty_weight=mdt_penalty_weight,
            solve_per_well=self.solve_per_well,
            optimize_shm_params=self.optimize_shm_params,
            saturation_method=saturation_method,
            archie_params=archie_params,
            unit=self.unit,
        )
        self.fwl_ = self.result_["fwl"]
        self.owc_ = self.result_["owc"]
        self.ttz_ = self.result_["ttz"]
        self.shm_params_ = self.result_["shm_params"]
        self.well_metrics_ = self.result_["well_metrics"]
        return self

    def predict(
        self,
        df: pd.DataFrame,
        use_per_well_fwl: bool = False,
        depth_col: str = "DEPTH",
        phit_col: str = "PHIT",
        perm_col: str = "PERM",
        phie_col: str = None,
        rock_flag_col: str = "ROCK_FLAG",
        well_col: str = "WELL_NAME",
    ) -> pd.Series:
        """Predict $S_{w,SHM}$ on a DataFrame using the fitted FWL and SHM parameters."""
        if self.fwl_ is None:
            raise RuntimeError(
                "ContactOptimizer must be fitted with .fit() before calling .predict()."
            )

        fwl_arg = self.fwl_
        if (
            use_per_well_fwl
            and self.well_metrics_ is not None
            and not self.well_metrics_.empty
            and well_col in self.well_metrics_.columns
        ):
            fwl_arg = dict(
                zip(
                    self.well_metrics_[well_col],
                    self.well_metrics_["fwl_well"],
                    strict=False,
                )
            )

        return predict_sw_shm(
            df=df,
            fwl=fwl_arg,
            model=self.model,
            shm_params=self.shm_params_,
            swirr=self.swirr,
            ift=self.ift,
            theta=self.theta,
            gw=self.gw,
            ghc=self.ghc,
            depth_col=depth_col,
            phit_col=phit_col,
            perm_col=perm_col,
            phie_col=phie_col,
            rock_flag_col=rock_flag_col,
            well_col=well_col,
            non_reservoir_flags=self.non_reservoir_flags,
            unit=self.unit,
            clip=True,
        )

    def transform(
        self,
        df: pd.DataFrame,
        use_per_well_fwl: bool = False,
        depth_col: str = "DEPTH",
        phit_col: str = "PHIT",
        perm_col: str = "PERM",
        phie_col: str = None,
        rock_flag_col: str = "ROCK_FLAG",
        well_col: str = "WELL_NAME",
    ) -> pd.DataFrame:
        """Return a copy of `df` augmented with `SW_SHM`, `HAFWL`, `PC_RES`, and `TRANSITION_ZONE_FLAG`."""
        if self.fwl_ is None:
            raise RuntimeError(
                "ContactOptimizer must be fitted with .fit() before calling .transform()."
            )
        out_df = df.copy()
        out_df["SW_SHM"] = self.predict(
            out_df,
            use_per_well_fwl=use_per_well_fwl,
            depth_col=depth_col,
            phit_col=phit_col,
            perm_col=perm_col,
            phie_col=phie_col,
            rock_flag_col=rock_flag_col,
            well_col=well_col,
        )
        d_col = (
            depth_col
            if depth_col in out_df.columns
            else ("TVDSS" if "TVDSS" in out_df.columns else out_df.columns[0])
        )
        z = np.asarray(out_df[d_col], dtype=float)
        conv = _gravity_conversion_factor(self.unit)
        hafwl = np.maximum(self.fwl_ - z, 0.0)
        out_df["HAFWL"] = hafwl
        out_df["PC_RES"] = hafwl * (self.gw - self.ghc) * conv
        out_df["TRANSITION_ZONE_FLAG"] = np.where(
            z >= self.fwl_,
            "FREE_WATER",
            np.where(
                z > self.owc_,
                "CAPILLARY_FRINGE",
                np.where(z > self.ttz_, "TRANSITION_ZONE", "IRREDUCIBLE_HC"),
            ),
        )
        return out_df

    def summary(self) -> dict:
        """Return a dictionary of fitted contacts, transition zone thickness, and error metrics."""
        if self.result_ is None:
            raise RuntimeError("ContactOptimizer has not been fitted yet.")
        return {
            k: v for k, v in self.result_.items() if k not in ("df", "grid_profile")
        }

    def plot(self, **kwargs):
        """Plot the 3-panel Multi-Well FWL & SHM Reconciliation diagnostic figure."""
        if self.result_ is None:
            raise RuntimeError("ContactOptimizer has not been fitted yet.")
        return plot_fwl_reconciliation(self.result_, **kwargs)


def swirr_rqi(
    poro,
    perm,
    a: float = 0.25,
    b: float = 0.50,
    swirr_min: float = 0.02,
    swirr_max: float = 0.90,
):
    """Estimate irreducible water saturation ($S_{wirr}$) from Reservoir Quality Index (RQI) ratio.

    $$S_{wirr} = \\text{clip}\\left(a \\cdot \\left(\\sqrt{\\frac{k}{\\phi}}\\right)^{-b}, S_{wirr,\\min}, S_{wirr,\\max}\\right)$$

    This is a configurable power-law fit using the porosity/permeability ratio in RQI;
    ``a`` and ``b`` are empirical fit parameters, not universal constants.

    Args:
        poro (np.ndarray or float): Porosity in fraction (v/v).
        perm (np.ndarray or float): Permeability in mD.
        a (float, optional): Power-law multiplier coefficient. Defaults to 0.25.
        b (float, optional): Power-law exponent. Defaults to 0.50.
        swirr_min (float, optional): Lower physical clamp bound. Defaults to 0.02.
        swirr_max (float, optional): Upper physical clamp bound. Defaults to 0.90.

    Returns:
        np.ndarray or float: Modeled irreducible water saturation (fraction).

    Assumptions:
        - Empirical relationship between irreducible water saturation (``v/v``)
          and Reservoir Quality Index ``RQI`` (``µm``); requires calibration
          to core capillary pressure or NMR ``BVI`` per hydraulic flow unit.

    References:
        Amaefule, J.O., Altunbay, M., Tiab, D., Kersey, D.G., and Keelan, D.K. (1993).
        Enhanced Reservoir Description: Using Core and Log Data to Identify Hydraulic
        (Flow) Units and Predict Permeability in Uncored Intervals/Wells. SPE 26436.
    """
    phi_arr = np.asarray(poro, dtype=float)
    k_arr = np.asarray(perm, dtype=float)
    valid = np.isfinite(phi_arr) & np.isfinite(k_arr) & (phi_arr > 0) & (k_arr > 0)
    safe_phi = np.where(valid, np.maximum(phi_arr, 1e-4), 0.1)
    safe_k = np.where(valid, np.maximum(k_arr, 1e-4), 1.0)
    rqi_ratio = np.sqrt(safe_k / safe_phi)
    raw = float(a) * np.power(np.maximum(rqi_ratio, 1e-6), -float(b))
    clipped = np.clip(raw, float(swirr_min), float(swirr_max))
    res = np.where(valid, clipped, np.nan)
    return float(res) if np.ndim(poro) == 0 and np.ndim(perm) == 0 else res


def swirr_semilog_k(
    perm,
    a: float = 0.35,
    b: float = 0.10,
    swirr_min: float = 0.02,
    swirr_max: float = 0.90,
):
    """Estimate irreducible water saturation ($S_{wirr}$) using a semi-log permeability correlation.

    $$S_{wirr} = \\text{clip}\\left(a - b \\cdot \\log_{10}(k), S_{wirr,\\min}, S_{wirr,\\max}\\right)$$

    This is a user-fit empirical form; no universal coefficients or literature source
    are implied. Fit ``a`` and ``b`` to representative core or SCAL data.

    Args:
        perm (np.ndarray or float): Permeability in mD.
        a (float, optional): Intercept at $k = 1\\text{ mD}$. Defaults to 0.35.
        b (float, optional): Slope per log decade of permeability. Defaults to 0.10.
        swirr_min (float, optional): Lower physical clamp bound. Defaults to 0.02.
        swirr_max (float, optional): Upper physical clamp bound. Defaults to 0.90.

    Returns:
        np.ndarray or float: Modeled irreducible water saturation (fraction).

    Assumptions:
        - Empirical semi-logarithmic relationship between irreducible water
          saturation (fraction ``v/v``) and permeability (``mD``, ``> 0``).
        - Requires local calibration to core capillary pressure or NMR ``BVI``
          within a single rock type / pore-geometry class.

    References:
        Timur, A. (1968). An Investigation of Permeability, Porosity, and
        Residual Water Saturation Relationships. SPWLA 9th Annual Logging
        Symposium, Paper J.
    """
    k_arr = np.asarray(perm, dtype=float)
    valid = np.isfinite(k_arr) & (k_arr > 0)
    safe_k = np.where(valid, np.maximum(k_arr, 1e-4), 1.0)
    raw = float(a) - float(b) * np.log10(safe_k)
    clipped = np.clip(raw, float(swirr_min), float(swirr_max))
    res = np.where(valid, clipped, np.nan)
    return float(res) if np.ndim(perm) == 0 else res


def swirr_timur(
    poro,
    perm,
    a: float = 0.15,
    b: float = 1.50,
    c: float = 0.50,
    swirr_min: float = 0.02,
    swirr_max: float = 0.90,
):
    """Estimate irreducible water saturation ($S_{wirr}$) with a Timur-style power-law fit.

    $$S_{wirr} = \\text{clip}\\left(a \\cdot \\frac{\\phi^b}{k^c}, S_{wirr,\\min}, S_{wirr,\\max}\\right)$$

    This configurable power law is a generalized screening form, not the original Timur
    permeability equation. The defaults are not universal; calibrate them to local core data.

    Args:
        poro (np.ndarray or float): Porosity in fraction (v/v).
        perm (np.ndarray or float): Permeability in mD.
        a (float, optional): Multiplier coefficient. Defaults to 0.15.
        b (float, optional): Porosity exponent. Defaults to 1.50.
        c (float, optional): Permeability exponent. Defaults to 0.50.
        swirr_min (float, optional): Lower physical clamp bound. Defaults to 0.02.
        swirr_max (float, optional): Upper physical clamp bound. Defaults to 0.90.

    Returns:
        np.ndarray or float: Modeled irreducible water saturation (fraction).

    Assumptions:
        - Rearranged empirical Timur (1968) sandstone relation; ``phit`` in
          fraction (``v/v``), permeability in ``mD`` (``> 0``). Valid for
          consolidated sandstones at irreducible saturation.

    References:
        Timur, A. (1968). An Investigation of Permeability, Porosity, and Residual Water
        Saturation Relationships for Sandstone Reservoirs. The Log Analyst, 9(4), 8-17.
    """
    phi_arr = np.asarray(poro, dtype=float)
    k_arr = np.asarray(perm, dtype=float)
    valid = np.isfinite(phi_arr) & np.isfinite(k_arr) & (phi_arr > 0) & (k_arr > 0)
    safe_phi = np.where(valid, np.maximum(phi_arr, 1e-4), 0.1)
    safe_k = np.where(valid, np.maximum(k_arr, 1e-4), 1.0)
    raw = float(a) * (np.power(safe_phi, float(b)) / np.power(safe_k, float(c)))
    clipped = np.clip(raw, float(swirr_min), float(swirr_max))
    res = np.where(valid, clipped, np.nan)
    return float(res) if np.ndim(poro) == 0 and np.ndim(perm) == 0 else res


def fit_swirr_correlation(
    poro,
    perm,
    swirr,
    equation_type: str = "rqi_power",
    swirr_min: float = 0.02,
    swirr_max: float = 0.90,
) -> dict:
    """Fit empirical $S_{wirr}$ correlation parameters (`a`, `b`, `c`) from plug porosity, permeability, and $S_{wirr}$.

    Candidate forms are

    $$
    \\begin{aligned}
    \\texttt{rqi\\_power}:\\quad
      &S_{wirr}=a\\left(\\sqrt{k/\\phi}\\right)^{-b}, \\\\
    \\texttt{semilog\\_k}:\\quad
      &S_{wirr}=a-b\\log_{10}(k), \\\\
    \\texttt{timur}:\\quad
      &S_{wirr}=a\\phi^b/k^c
    \\end{aligned}
    $$

    These are fitted empirical forms; only the RQI definition and the Timur model family
    have the literature context cited below. The implemented fit parameters should be
    validated against the selected local core basis.

    Args:
        poro (array-like): Core porosity in fraction (v/v).
        perm (array-like): Core permeability in mD.
        swirr (array-like): Extracted reference irreducible water saturation (fraction).
        equation_type (str, optional): One of `'rqi_power'`, `'semilog_k'`, or `'timur'`. Defaults to `'rqi_power'`.
        swirr_min (float, optional): Lower physical clamp bound. Defaults to 0.02.
        swirr_max (float, optional): Upper physical clamp bound. Defaults to 0.90.

    Returns:
        dict: Fitted parameters `{'a', 'b', 'c', 'r2', 'rmse', 'count'}`.

    Assumptions:
        - Empirical least-squares calibration against core/NMR ``Swirr``
          data (``v/v``) on a consistent stress and saturation basis; fitted
          parameters apply only within the sampled rock-type domain.

    References:
        Amaefule, J.O., Altunbay, M., Tiab, D., Kersey, D.G., and Keelan, D.K. (1993).
        Enhanced Reservoir Description: Using Core and Log Data to Identify Hydraulic
        (Flow) Units and Predict Permeability in Uncored Intervals/Wells. SPE 26436.
        Timur, A. (1968). An Investigation of Permeability, Porosity, and Residual Water
        Saturation Relationships for Sandstone Reservoirs. The Log Analyst, 9(4), 8-17.
    """
    phi_arr = np.asarray(poro, dtype=float).ravel()
    k_arr = np.asarray(perm, dtype=float).ravel()
    sw_arr = np.asarray(swirr, dtype=float).ravel()

    eq = str(equation_type or "rqi_power").strip().lower()
    if eq == "semilog_k":
        mask = np.isfinite(k_arr) & np.isfinite(sw_arr) & (k_arr > 0) & (sw_arr > 0)
    else:
        mask = (
            np.isfinite(phi_arr)
            & np.isfinite(k_arr)
            & np.isfinite(sw_arr)
            & (phi_arr > 0)
            & (k_arr > 0)
            & (sw_arr > 0)
        )

    n = int(np.sum(mask))
    if n == 0:
        return {
            "a": 0.30 if eq != "timur" else 0.80,
            "b": 0.35 if eq == "rqi_power" else (0.08 if eq == "semilog_k" else 1.20),
            "c": 0.45 if eq == "timur" else None,
            "r2": 0.0,
            "rmse": 0.0,
            "count": 0,
        }

    phi_v = np.maximum(phi_arr[mask], 1e-4)
    k_v = np.maximum(k_arr[mask], 1e-4)
    sw_v = np.clip(sw_arr[mask], 1e-3, 0.999)

    a_val, b_val, c_val = 0.30, 0.35, None
    if n == 1:
        if eq == "semilog_k":
            b_val = 0.08
            a_val = float(np.clip(sw_v[0] + b_val * np.log10(k_v[0]), 0.02, 1.5))
        elif eq == "timur":
            b_val, c_val = 1.20, 0.40
            a_val = float(
                np.clip(sw_v[0] * (k_v[0] ** c_val) / (phi_v[0] ** b_val), 0.01, 50.0)
            )
        else:
            b_val = 0.35
            rqi_0 = np.sqrt(k_v[0] / phi_v[0])
            a_val = float(np.clip(sw_v[0] * (rqi_0**b_val), 0.01, 10.0))
    else:
        if eq == "semilog_k":
            x_log = np.log10(k_v)
            if np.std(x_log) > 1e-9:
                slope, intercept = np.polyfit(x_log, sw_v, 1)
                a_val = float(np.clip(intercept, 0.01, 2.0))
                b_val = float(np.clip(-slope, 0.001, 1.0))
            else:
                a_val = float(np.mean(sw_v))
                b_val = 0.05
        elif eq == "timur":
            ln_sw = np.log(sw_v)
            ln_phi = np.log(phi_v)
            ln_k = np.log(k_v)
            if n >= 3 and np.std(ln_phi) > 1e-6 and np.std(ln_k) > 1e-6:
                X = np.column_stack([np.ones(n), ln_phi, -ln_k])
                coeffs, _, _, _ = np.linalg.lstsq(X, ln_sw, rcond=None)
                a_val = float(np.clip(np.exp(coeffs[0]), 1e-4, 100.0))
                b_val = float(np.clip(coeffs[1], -2.0, 4.0))
                c_val = float(np.clip(coeffs[2], 0.01, 2.0))
            else:
                b_val = 1.0
                y_adj = ln_sw - b_val * ln_phi
                if np.std(ln_k) > 1e-6:
                    slope, intercept = np.polyfit(ln_k, y_adj, 1)
                    a_val = float(np.clip(np.exp(intercept), 1e-4, 100.0))
                    c_val = float(np.clip(-slope, 0.01, 2.0))
                else:
                    c_val = 0.40
                    a_val = float(
                        np.clip(
                            np.mean(sw_v * (k_v**c_val) / (phi_v**b_val)), 1e-4, 100.0
                        )
                    )
        else:
            rqi_ratio = np.sqrt(k_v / phi_v)
            ln_x = np.log(np.maximum(rqi_ratio, 1e-6))
            ln_y = np.log(sw_v)
            if np.std(ln_x) > 1e-9:
                slope, intercept = np.polyfit(ln_x, ln_y, 1)
                a_val = float(np.clip(np.exp(intercept), 0.005, 10.0))
                b_val = float(np.clip(-slope, 0.01, 3.0))
            else:
                a_val = float(np.mean(sw_v))
                b_val = 0.25

    if eq == "semilog_k":
        sw_pred = swirr_semilog_k(k_v, a_val, b_val, swirr_min, swirr_max)
    elif eq == "timur":
        sw_pred = swirr_timur(
            phi_v,
            k_v,
            a_val,
            b_val,
            c_val if c_val is not None else 0.5,
            swirr_min,
            swirr_max,
        )
    else:
        sw_pred = swirr_rqi(phi_v, k_v, a_val, b_val, swirr_min, swirr_max)

    sw_pred = np.asarray(sw_pred, dtype=float)
    residuals = sw_v - sw_pred
    rmse = float(np.sqrt(np.mean(residuals**2))) if n > 0 else 0.0
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((sw_v - np.mean(sw_v)) ** 2))
    if ss_tot > 1e-12:
        r2 = float(max(0.0, min(1.0, 1.0 - ss_res / ss_tot)))
    else:
        r2 = 1.0 if rmse < 1e-4 else 0.0

    return {
        "a": round(float(a_val), 4),
        "b": round(float(b_val), 4),
        "c": round(float(c_val), 4) if c_val is not None else None,
        "r2": round(float(r2), 4),
        "rmse": round(float(rmse), 4),
        "count": n,
    }


SXO_TIER_OBM = 0
SXO_TIER_RXO = 1
SXO_TIER_POUPON = 2


def estimate_flushed_zone_saturation(
    swt,
    phit,
    phie,
    method: str = "archie",
    rxo=None,
    rmf=None,
    a: float = 1.0,
    m=2.0,
    m_phie=None,
    m_star=None,
    n: float = 2.0,
    vshale=None,
    vclay=None,
    phit_shale=None,
    rsh: float = 2.0,
    qv=None,
    qv_method: str = "cec",
    temp_c=None,
    swb=None,
    rwb=0.1,
    flush_exponent: float = 0.2,
    badhole_flag=None,
    is_obm=None,
    coal_or_zero_phi=None,
) -> Dict[str, np.ndarray]:
    """Estimate model-consistent flushed-zone water saturation (SXOT / SXOE).

    Evaluates the flushed zone using the exact same resistivity saturation model and
    porosity/cementation parameters as formation water saturation (SWT / SWE), with
    physically guarded degradation per depth sample:

    * Tier 1 (`SXO_TIER_RXO = 1`): Measured shallow resistivity (`rxo`) and downhole
      mud-filtrate resistivity (`rmf`) in WBM good-hole intervals.
    * Tier 2 (`SXO_TIER_POUPON = 2`): Empirical effective-basis transform
      $S_{xoe}=S_{we}^{c}$, mapped back to total basis via `swt_from_swe`, when `rxo` or `rmf` is missing
      or inside badhole washouts where micro-resistivity pads lose wall contact.
    * Tier 0 (`SXO_TIER_OBM = 0`): OBM/SBM intervals. Oil-based mud filtrate miscibly
      displaces mobile hydrocarbons so `rxo` cannot partition residual vs. movable
      hydrocarbons; `SXOT` and `SXOE` are returned as NaN so downstream bulk volumes
      collapse to Total Hydrocarbon (`BVHC`).

    Every valid WBM sample satisfies $S_{wt}\\leq S_{xot}\\leq1$ and $S_{we}\\leq S_{xoe}\\leq1$,
    preserving HCPV basis invariance:

    $$
    \\phi_t(1-S_{xot})=\\phi_e(1-S_{xoe})
    $$

    The Tier 2 exponent is a configurable project empirical fallback, not a universal
    Poupon correlation; fit ``flush_exponent`` to local flushed-zone data where available.

    Args:
        swt (array-like): Total water saturation [fraction].
        phit (array-like): Total porosity [fraction].
        phie (array-like): Effective porosity [fraction].
        method (str, optional): Active resistivity saturation model (``'archie'``,
            ``'waxman_smits'``, ``'simandoux'``, ``'indonesian'``, or ``'dual_water'``).
            Defaults to ``'archie'``.
        rxo (array-like, optional): Flushed-zone shallow resistivity [ohm.m].
        rmf (array-like, optional): Downhole mud-filtrate resistivity [ohm.m].
        a (float, optional): Tortuosity factor. Defaults to 1.0.
        m (float or array-like, optional): Cementation exponent. Defaults to 2.0.
        m_phie (float or array-like, optional): Effective-porosity cementation exponent for
            Simandoux/Indonesian models. Defaults to ``m``.
        m_star (float or array-like, optional): Intrinsic Waxman-Smits cementation exponent.
            Defaults to ``m``.
        n (float, optional): Saturation exponent. Defaults to 2.0.
        vshale (array-like, optional): Shale volume [fraction].
        vclay (array-like, optional): Clay volume [fraction]. Defaults to ``vshale``.
        phit_shale (array-like, optional): Pure shale total porosity [fraction].
        rsh (float, optional): Pure shale resistivity [ohm.m]. Defaults to 2.0.
        qv (array-like, optional): Cation exchange capacity per unit pore volume [meq/mL].
        qv_method (str, optional): ``'cec'`` or ``'qvn'`` for Waxman-Smits. Defaults to ``'cec'``.
        temp_c (array-like, optional): Formation temperature [degC] for Waxman-Smits ``B``.
        swb (array-like, optional): Clay-bound water saturation [fraction] for Dual Water.
        rwb (float or array-like, optional): Bound-water resistivity [ohm.m] for Dual Water.
            Defaults to 0.1.
        flush_exponent (float, optional): Empirical exponent $c$ in $S_{xoe}=S_{we}^{c}$.
            Defaults to 0.2.
        badhole_flag (array-like of bool, optional): Bad-hole mask degrading Tier 1 to Tier 2.
        is_obm (array-like of bool, optional): OBM/SBM mask yielding Tier 0 (NaN ``SXO``).
        coal_or_zero_phi (array-like of bool, optional): Coal or zero-porosity mask forced to 1.0.

    Returns:
        dict[str, np.ndarray]: Dictionary with ``SXOT`` (total-basis flushed saturation),
        ``SXOE`` (effective-basis flushed saturation), and ``SXO_TIER`` integer tier codes.

    Assumptions:
        - Three-tier flushed-zone saturation hierarchy: Tier 1 inverts shallow
          resistivity ``Rxo`` (``ohm.m``) with downhole ``Rmf`` using the active
          saturation model; Tier 2 uses Poupon ``Sxo = Sw^c``; Tier 3 uses
          constant residual hydrocarbon saturation.
        - Assumes mud-filtrate invasion fully displaces mobile hydrocarbons in
          the ``Rxo`` investigation volume.

    References:
        Archie, G.E. (1942). The Electrical Resistivity Log as an Aid in
        Determining Some Reservoir Characteristics. Transactions of the AIME,
        146(1), 54-62.
        Poupon, A., Clavier, C., Dumanoir, J., Gaymard, R., and Misk, A. (1970).
        Log Analysis of Sand-Shale Sequences — A Systematic Approach. Journal of
        Petroleum Technology, 22(7), 867-881.
    """
    swt_a = np.asarray(swt, dtype=float).ravel()
    n_samples = swt_a.size
    if n_samples == 0:
        empty_f = np.array([], dtype=float)
        return {
            "SXOT": empty_f,
            "SXOE": empty_f,
            "SXO_TIER": np.array([], dtype=int),
        }

    def _to_1d(val, default=np.nan):
        if val is None:
            return np.full(n_samples, default, dtype=float)
        arr = np.asarray(val, dtype=float).ravel()
        if arr.size == 1:
            return np.full(n_samples, float(arr[0]), dtype=float)
        return arr

    def _to_bool(val):
        if val is None:
            return np.zeros(n_samples, dtype=bool)
        arr = np.asarray(val, dtype=bool).ravel()
        if arr.size == 1:
            return np.full(n_samples, bool(arr[0]), dtype=bool)
        return arr

    phit_a = _to_1d(phit)
    phie_a = _to_1d(phie)
    phie_eff = np.where(
        np.isfinite(phie_a),
        np.minimum(np.maximum(phie_a, 0.0), np.maximum(phit_a, 0.0)),
        phit_a,
    )
    swe_a = swe_from_swt(swt_a, phit_a, phie_eff)

    rxo_a = _to_1d(rxo)
    rmf_a = _to_1d(rmf)
    m_a = _to_1d(m, 2.0)
    m_phie_a = _to_1d(m_phie, np.nan)
    m_phie_a = np.where(np.isfinite(m_phie_a), m_phie_a, m_a)
    m_star_a = _to_1d(m_star, np.nan)
    m_star_a = np.where(np.isfinite(m_star_a), m_star_a, m_a)
    vsh_a = _to_1d(vshale, 0.0)
    vcl_a = _to_1d(vclay, np.nan)
    vcl_a = np.where(np.isfinite(vcl_a), vcl_a, vsh_a)
    phit_sh_a = _to_1d(phit_shale, 0.15)
    qv_a = _to_1d(qv)
    temp_a = _to_1d(temp_c, 75.0)
    if swb is None:
        swb_a = np.where(
            np.isfinite(phit_a) & (phit_a > 1e-6),
            np.clip(1.0 - phie_eff / np.maximum(phit_a, 1e-6), 0.0, 1.0),
            1.0,
        )
    else:
        swb_a = np.clip(_to_1d(swb, 0.2), 0.0, 1.0)
    rwb_a = np.maximum(_to_1d(rwb, 0.1), 1e-4)
    badhole_a = _to_bool(badhole_flag)
    obm_a = _to_bool(is_obm)
    zero_a = _to_bool(coal_or_zero_phi)

    valid_base = np.isfinite(swt_a) & np.isfinite(phit_a)
    swt_c = np.clip(swt_a, 0.0, 1.0)
    swe_c = np.clip(swe_a, 0.0, 1.0)
    c_exp = float(np.clip(flush_exponent, 0.05, 0.50))

    # Tier 2 Poupon baseline on effective porosity (clay-bound water is immobile)
    sxoe_t2 = np.where(
        valid_base & (phie_eff > 1e-6),
        np.clip(np.power(swe_c, c_exp), swe_c, 1.0),
        np.where(valid_base, 1.0, np.nan),
    )
    sxot_t2 = swt_from_swe(sxoe_t2, phit_a, phie_eff)
    sxot_t2 = np.where(valid_base, np.clip(sxot_t2, swt_c, 1.0), np.nan)

    # Tier 1: Measured Rxo + downhole Rmf in WBM good hole
    tier1_mask = (
        valid_base
        & (~obm_a)
        & (~badhole_a)
        & (~zero_a)
        & (phit_a > 1e-6)
        & np.isfinite(rxo_a)
        & (rxo_a > 0.0)
        & np.isfinite(rmf_a)
        & (rmf_a > 0.0)
    )

    sxot_t1 = np.full(n_samples, np.nan, dtype=float)
    m_key = str(method or "archie").strip().lower()
    a_a = np.maximum(_to_1d(a, 1.0), 1e-4)
    a_a = np.where(np.isfinite(a_a), a_a, 1.0)
    n_a = np.maximum(_to_1d(n, 2.0), 0.1)
    n_a = np.where(np.isfinite(n_a), n_a, 2.0)
    rsh_eff = max(float(rsh), 1e-4)

    if np.any(tier1_mask):
        idx = tier1_mask
        if m_key == "waxman_smits":
            ws_idx = idx & np.isfinite(qv_a) & np.isfinite(vcl_a)
            if str(qv_method or "cec").lower() == "qvn":
                ws_idx = ws_idx & np.isfinite(phit_sh_a) & (phit_sh_a > 0.0)
                if np.any(ws_idx):
                    res = normalized_waxman_smits_saturation(
                        rxo_a[ws_idx],
                        rmf_a[ws_idx],
                        phit_a[ws_idx],
                        vshale=vcl_a[ws_idx],
                        phit_shale=phit_sh_a[ws_idx],
                        rt_shale=rsh_eff,
                        a=a_a[ws_idx],
                        m=m_star_a[ws_idx],
                        n=n_a[ws_idx],
                    )
                    sxot_t1[ws_idx] = np.asarray(res, dtype=float).ravel()
            else:
                if np.any(ws_idx):
                    b_mf = np.asarray(
                        estimate_b_waxman_smits(temp_a[ws_idx], rmf_a[ws_idx]),
                        dtype=float,
                    ).ravel()
                    res = waxman_smits_saturation(
                        rxo_a[ws_idx],
                        rmf_a[ws_idx],
                        phit_a[ws_idx],
                        Qv=qv_a[ws_idx],
                        B=b_mf,
                        m=m_star_a[ws_idx],
                        n=n_a[ws_idx],
                        a=a_a[ws_idx],
                    )
                    sxot_t1[ws_idx] = np.asarray(res, dtype=float).ravel()
        elif m_key == "simandoux":
            eff_idx = idx & (phie_eff > 1e-6) & np.isfinite(vsh_a)
            if np.any(eff_idx):
                sxoe_raw = simandoux_saturation(
                    rxo_a[eff_idx],
                    rmf_a[eff_idx],
                    phie_eff[eff_idx],
                    np.clip(vsh_a[eff_idx], 0.0, 1.0),
                    rsh_eff,
                    a_a[eff_idx],
                    m_phie_a[eff_idx],
                    n=n_a[eff_idx],
                )
                sxoe_raw = np.clip(np.asarray(sxoe_raw, dtype=float).ravel(), 0.0, 1.0)
                sxot_t1[eff_idx] = swt_from_swe(
                    sxoe_raw, phit_a[eff_idx], phie_eff[eff_idx]
                )
            sxot_t1[idx & (phie_eff <= 1e-6)] = 1.0
        elif m_key == "indonesian":
            eff_idx = idx & (phie_eff > 1e-6) & np.isfinite(vsh_a)
            if np.any(eff_idx):
                sxoe_raw = indonesian_saturation(
                    rxo_a[eff_idx],
                    rmf_a[eff_idx],
                    phie_eff[eff_idx],
                    np.clip(vsh_a[eff_idx], 0.0, 1.0),
                    np.full(int(np.sum(eff_idx)), rsh_eff, dtype=float),
                    a_a[eff_idx],
                    m_phie_a[eff_idx],
                    n_a[eff_idx],
                )
                sxoe_raw = np.clip(np.asarray(sxoe_raw, dtype=float).ravel(), 0.0, 1.0)
                sxot_t1[eff_idx] = swt_from_swe(
                    sxoe_raw, phit_a[eff_idx], phie_eff[eff_idx]
                )
            sxot_t1[idx & (phie_eff <= 1e-6)] = 1.0
        elif m_key == "dual_water":
            res = dual_water_saturation(
                rxo_a[idx],
                rmf_a[idx],
                phit_a[idx],
                a_a[idx],
                m_a[idx],
                n_a[idx],
                swb_a[idx],
                rwb_a[idx],
            )
            sxot_t1[idx] = np.asarray(res, dtype=float).ravel()
        else:
            # Archie (default)
            res = archie_saturation(
                rxo_a[idx],
                rmf_a[idx],
                phit_a[idx],
                a_a[idx],
                m_a[idx],
                n_a[idx],
            )
            sxot_t1[idx] = np.asarray(res, dtype=float).ravel()

    use_t1 = tier1_mask & np.isfinite(sxot_t1)
    sxot = np.where(use_t1, sxot_t1, sxot_t2)
    sxot = np.where(valid_base, np.clip(sxot, swt_c, 1.0), np.nan)
    sxot = np.where(
        valid_base & (zero_a | (phit_a <= 1e-6) | (swt_c >= 1.0 - 1e-6)), 1.0, sxot
    )

    tier = np.full(n_samples, SXO_TIER_POUPON, dtype=int)
    tier[use_t1] = SXO_TIER_RXO
    tier[obm_a] = SXO_TIER_OBM

    # OBM/SBM: collapse residual/movable split to Total HC (SXO undefined)
    sxot = np.where(obm_a, np.nan, sxot)
    sxoe = np.where(obm_a, np.nan, swe_from_swt(sxot, phit_a, phie_eff))

    return {
        "SXOT": sxot,
        "SXOE": sxoe,
        "SXO_TIER": tier,
    }


def compute_bulk_volumes(
    phit,
    phie,
    swt,
    sxot=None,
    is_obm=None,
) -> Dict[str, np.ndarray]:
    """Partition total porosity (PHIT) into exact mass-balanced bulk fluid volumes.

    Guarantees exact graphical and volumetric closure at every valid sample:
      * $\\mathrm{CBW}+\\mathrm{BVWE}=\\mathrm{BVW}$ (with $\\mathrm{CBW}$ capped at $\\mathrm{BVW}$ on noisy samples where $S_{wt}<S_{wb}$)
      * $\\mathrm{CBW}+\\mathrm{BVWE}+\\mathrm{BVHC}=\\phi_t$
      * In WBM (where ``sxot`` is finite and ``~is_obm``):
        $\\mathrm{BVH}_{RES}+\\mathrm{BVH}_{MOV}=\\mathrm{BVHC}$ and
        $\\mathrm{CBW}+\\mathrm{BVWE}+\\mathrm{BVH}_{RES}+\\mathrm{BVH}_{MOV}=\\phi_t$.
      * In OBM/SBM (``is_obm`` True or ``sxot`` NaN):
        ``BVH_RES`` and ``BVH_MOV`` are ``NaN`` (collapsed to Total Hydrocarbon ``BVHC``).

    Args:
        phit (array-like): Total porosity [fraction].
        phie (array-like): Effective porosity [fraction].
        swt (array-like): Total water saturation [fraction].
        sxot (array-like, optional): Total-basis flushed-zone water saturation [fraction].
        is_obm (array-like of bool, optional): OBM/SBM indicator mask collapsing movable/residual
            hydrocarbons into ``BVHC``.

    Returns:
        dict[str, np.ndarray]: ``CBW``, ``BVWE``, ``BVW``, ``BVHC``, ``BVH_RES``, ``BVH_MOV``.

    Assumptions:
        - Exact volumetric partition of total porosity ``PHIT`` (fraction ``v/v``)
          into clay-bound water (``CBW``), effective free/capillary water
          (``BVWE``), residual hydrocarbon (``BVH_RES``), and movable hydrocarbon
          (``BVH_MOV``) such that ``BVW + BVHC = PHIT``.
        - Requires basis-consistent ``PHIT``, ``PHIE``, ``SWT``, and ``SXOT``
          in fraction (``v/v``).

    References:
        Clavier, C., Coates, G., and Dumanoir, J. (1984). Theoretical and
        Experimental Bases for the Dual-Water Model for Interpretation of Shaly
        Sands. Society of Petroleum Engineers Journal, 24(2), 153-168.
        Asquith, G. and Krygowski, D. (2004). Basic Well Log Analysis, 2nd ed.,
        AAPG Methods in Exploration 16, Ch. 6.
    """
    phit_a = np.asarray(phit, dtype=float).ravel()
    n_samples = phit_a.size
    if n_samples == 0:
        empty = np.array([], dtype=float)
        return {
            "CBW": empty,
            "BVWE": empty,
            "BVW": empty,
            "BVHC": empty,
            "BVH_RES": empty,
            "BVH_MOV": empty,
        }

    def _to_1d(val, default=np.nan):
        if val is None:
            return np.full(n_samples, default, dtype=float)
        arr = np.asarray(val, dtype=float).ravel()
        if arr.size == 1:
            return np.full(n_samples, float(arr[0]), dtype=float)
        return arr

    phie_a = _to_1d(phie)
    swt_a = _to_1d(swt)
    sxot_a = _to_1d(sxot)
    if is_obm is None:
        obm_a = np.zeros(n_samples, dtype=bool)
    else:
        arr = np.asarray(is_obm, dtype=bool).ravel()
        obm_a = np.full(n_samples, bool(arr[0]), dtype=bool) if arr.size == 1 else arr

    valid = np.isfinite(phit_a) & np.isfinite(swt_a)
    phit_c = np.where(valid, np.clip(phit_a, 0.0, 1.0), np.nan)
    phie_c = np.where(
        valid,
        np.where(np.isfinite(phie_a), np.clip(phie_a, 0.0, phit_c), phit_c),
        np.nan,
    )
    swt_c = np.where(valid, np.clip(swt_a, 0.0, 1.0), np.nan)

    bvw = np.where(valid, np.clip(phit_c * swt_c, 0.0, phit_c), np.nan)
    bvhc = np.where(valid, np.clip(phit_c - bvw, 0.0, phit_c), np.nan)
    cbw_raw = np.where(valid, np.clip(phit_c - phie_c, 0.0, phit_c), np.nan)
    # Cap CBW at BVW if a noisy total-basis sample had SWT < SWB so CBW + BVWE + BVHC == PHIT exactly
    cbw = np.where(valid, np.minimum(cbw_raw, bvw), np.nan)
    bvwe = np.where(valid, np.maximum(bvw - cbw, 0.0), np.nan)

    has_sxo = valid & (~obm_a) & np.isfinite(sxot_a)
    sxot_c = np.where(has_sxo, np.clip(sxot_a, swt_c, 1.0), np.nan)
    bvh_res = np.where(has_sxo, np.clip(phit_c * (1.0 - sxot_c), 0.0, bvhc), np.nan)
    bvh_mov = np.where(has_sxo, np.clip(bvhc - bvh_res, 0.0, bvhc), np.nan)

    return {
        "CBW": cbw,
        "BVWE": bvwe,
        "BVW": bvw,
        "BVHC": bvhc,
        "BVH_RES": bvh_res,
        "BVH_MOV": bvh_mov,
    }
