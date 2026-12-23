"""Formation Pressure Testing (FPT), Fluid Gradient Regression, Contact Estimation, and Gas Composition Analysis.

This module provides petrophysical fluid typing and formation pressure analysis workflows:
- Linear, Huber-IRLS, RANSAC, fixed-slope, and manual fluid gradient fitting (`FormationPressureAnalyzer`, `FluidGradientResult`)
- Gradient intersections for the gas-oil contact (`GOC`) and free water level (`FWL`, from oil-water or gas-water lines) with Monte Carlo P10/P50/P90 uncertainty (`FluidContactResult`)
- Excess pressure profile calculation relative to an aquifer baseline (`FormationPressureAnalyzer.calculate_excess_pressure`)
- Unit-agnostic gradient/density conversion (`gradient_to_density`, `density_to_gradient`)
- Depth-based hydrostatic pressure and mud-filtrate density (`hydrostatic_pressure`, `estimate_rho_mf_at_depth`)
- Haworth (1985) mud-gas composition ratios (`gas_composition_analysis`) and physical fluid segregation (`fix_fluid_segregation`)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from tqdm import tqdm

from quick_pp import logger
from quick_pp.utils import straight_line_func as func

plt.style.use("seaborn-v0_8-paper")
plt.rcParams.update(
    {"axes.labelsize": 10, "xtick.labelsize": 10, "legend.fontsize": "small"}
)


def brine_density(
    temp_c: np.ndarray | float,
    pressure_mpa: np.ndarray | float,
    salinity_ppm: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Batzle & Wang (1992) brine density at in-situ temperature, pressure, and salinity.

    Args:
        temp_c: Temperature in degrees Celsius.
        pressure_mpa: Absolute pressure in MPa.
        salinity_ppm: NaCl-equivalent salinity in ppm by weight (0-1,000,000).

    Returns:
        np.ndarray: Brine density in g/cc.

    References:
        Batzle, M. and Wang, Z. (1992). Seismic properties of pore fluids.
        Geophysics, 57(11), 1396-1408.
    """
    temp = np.asarray(temp_c, dtype=float)
    pres = np.asarray(pressure_mpa, dtype=float)
    salinity = np.asarray(salinity_ppm, dtype=float) / 1_000_000.0
    rho_w0 = 1.0 + 1e-6 * (
        -80.0 * temp
        - 3.3 * temp**2
        + 0.00175 * temp**3
        + 489.0 * pres
        - 2.0 * temp * pres
        + 0.016 * temp**2 * pres
        - 1.3e-5 * temp**3 * pres
        - 0.333 * pres**2
        - 0.002 * temp * pres**2
    )
    rho_w = rho_w0 + salinity * (
        0.668
        + 0.44 * salinity
        + 1e-6
        * (
            300.0 * pres
            - 2400.0 * pres * salinity
            + temp
            * (
                80.0
                + 3.0 * temp
                - 3300.0 * salinity
                - 13.0 * pres
                + 47.0 * pres * salinity
            )
        )
    )
    return np.asarray(rho_w, dtype=float)


def obm_filtrate_density(
    temp_c: np.ndarray | float,
    pressure_mpa: np.ndarray | float,
    base_oil_density: float = 0.82,
) -> np.ndarray:
    """Downhole density of an OBM/SBM base-oil filtrate (dead oil, Batzle & Wang 1992).

    Applies thermal expansion and pressure compressibility to the surface base-oil
    density. With the default 0.82 g/cc surface density this reproduces the
    0.78-0.83 g/cc downhole range typical of synthetic-base muds.

    Args:
        temp_c: Temperature in degrees Celsius.
        pressure_mpa: Absolute pressure in MPa.
        base_oil_density: Surface base-oil density in g/cc.

    Returns:
        np.ndarray: Downhole filtrate density in g/cc.
    """
    base_arr = np.asarray(base_oil_density, dtype=float)
    if not np.all(np.isfinite(base_arr)) or np.any(base_arr <= 0):
        raise ValueError("base_oil_density must be a positive finite value.")
    temp = np.asarray(temp_c, dtype=float)
    pres = np.asarray(pressure_mpa, dtype=float)
    rho_thermal = base_arr / (0.972 + 3.81e-4 * (temp + 17.78) ** 1.175)
    rho = (
        rho_thermal
        + (0.00277 * pres - 1.71e-7 * pres**3) * (rho_thermal - 1.15) ** 2
        + 3.49e-4 * pres
    )
    return np.asarray(rho, dtype=float)


def brine_apparent_density(
    rho_w: np.ndarray | float,
    salinity_ppm: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Density-tool apparent bulk density of NaCl brine from electron density.

    Compton-scattering density tools are calibrated in freshwater-filled
    limestone using $\\rho_b=1.0704\\rho_e-0.1883$, where
    $\\rho_e=2(Z/A)\\rho_{true}$. For NaCl brine with salt weight fraction
    $S$, $2(Z/A)=1.1101(1-S)+0.958S=1.1101-0.152S$,
    yielding:

    $$
    \\rho_{w,app}=(1.188-0.163S)\\rho_w-0.1883
    $$

    At $\\rho_w=1.00$ g/cc and $S=0$, $\\rho_{w,app}=1.000$ g/cc.

    Args:
        rho_w: True brine density in g/cc.
        salinity_ppm: NaCl-equivalent salinity in ppm by weight (0-1,000,000).

    Returns:
        np.ndarray: Apparent density-tool reading in g/cc.

    References:
        Ellis, D.V. and Singer, J.M. (2007). Well Logging for Earth Scientists,
            2nd ed., Springer, Chapter 10 (Gamma-Ray Scattering / Density).
        Schlumberger (1989). Log Interpretation Principles/Applications, Ch. 5.
        Gaymard, R. and Poupon, A. (1968). Response of Neutron and Formation
            Density Logs in Hydrocarbon Bearing Formations. The Log Analyst,
            9(5), 3-12 (SPWLA 9th Annual Logging Symposium, Paper Q).
    """
    rho_arr = np.asarray(rho_w, dtype=float)
    sal = np.clip(np.asarray(salinity_ppm, dtype=float) / 1_000_000.0, 0.0, 1.0)
    return np.asarray((1.188 - 0.163 * sal) * rho_arr - 0.1883, dtype=float)


def gas_hydrogen_mass_fraction(gas_gravity: np.ndarray | float) -> np.ndarray:
    """Stoichiometric hydrogen mass fraction of alkane natural gas (C_n H_{2n+2}).

    For an alkane series with molecular weight $M=28.9647\\gamma_g$, the
    hydrogen weight fraction follows $w_H=1/7+(12/7)/M$, calibrated so
    that pure methane ($\\gamma_g=0.554$) reproduces the Schlumberger
    benchmark $HI_g/\\rho_g=9w_H=2.25$.

    Args:
        gas_gravity: Gas specific gravity relative to air (dimensionless, > 0).

    Returns:
        np.ndarray: Hydrogen mass fraction (dimensionless, ~0.143 to 0.250).

    References:
        Gaymard, R. and Poupon, A. (1968). The Log Analyst, 9(5), 3-12.
        Ellis, D.V. and Singer, J.M. (2007). Well Logging for Earth Scientists,
            2nd ed., Chapter 11 (Neutron Porosity / Hydrogen Index).
    """
    g = np.asarray(gas_gravity, dtype=float)
    w_h = 0.142857 + 0.05936 / np.maximum(g, 0.2)
    return np.asarray(np.clip(w_h, 0.1429, 0.2500), dtype=float)


def live_oil_hydrogen_mass_fraction(
    oil_api: np.ndarray | float,
    rs_sm3_sm3: np.ndarray | float = 0.0,
    gas_gravity: np.ndarray | float = 0.65,
) -> np.ndarray:
    """Mass-balanced hydrogen weight fraction of live reservoir crude oil.

    Combines a monotonic stock-tank crude assay trend in API gravity
    (decreasing from paraffinic light oils ~0.147 toward aromatic heavy crudes
    ~0.112) with dissolved solution gas (``rs_sm3_sm3`` at specific gravity
    ``gas_gravity``) by mass conservation.

    Args:
        oil_api: Stock-tank oil gravity in degrees API.
        rs_sm3_sm3: Effective solution GOR in Sm³/Sm³ (non-negative).
        gas_gravity: Solution gas specific gravity relative to air.

    Returns:
        np.ndarray: Live-oil hydrogen mass fraction (dimensionless, ~0.105-0.165).

    References:
        Kleinberg, R.L. and Vinegar, H.J. (1996). NMR Properties of Reservoir
            Fluids. The Log Analyst, 37(6), 20-32.
        Gaymard, R. and Poupon, A. (1968). The Log Analyst, 9(5), 3-12.
        Ellis, D.V. and Singer, J.M. (2007). Well Logging for Earth Scientists,
            2nd ed., Chapter 11.
    """
    api = np.asarray(oil_api, dtype=float)
    rs = np.maximum(np.asarray(rs_sm3_sm3, dtype=float), 0.0)
    g = np.asarray(gas_gravity, dtype=float)
    rho_o0 = 141.5 / (api + 131.5)
    # Monotonic crude hydrogen mass fraction vs API (avoids quadratic heavy-oil inversion)
    w_h_dead = np.clip(0.095 + 0.00115 * api, 0.105, 0.155)
    w_h_gas = gas_hydrogen_mass_fraction(g)
    # Mass of dissolved gas per unit stock-tank oil volume (rho_air_std ~ 0.001225 g/cc)
    m_gas = 0.001225 * g * rs
    w_h_live = (rho_o0 * w_h_dead + m_gas * w_h_gas) / (rho_o0 + m_gas)
    return np.asarray(np.clip(w_h_live, 0.105, 0.180), dtype=float)


def hydrocarbon_apparent_density(
    rho_hc: np.ndarray | float,
    w_h: np.ndarray | float | None = None,
    fluid_type: str = "auto",
) -> np.ndarray:
    """Density-tool apparent bulk density of hydrocarbon from electron density.

    For any $C_xH_y$ hydrocarbon with hydrogen mass fraction $w_H$,
    $2(Z/A)=1+w_H$ (since $2Z/A=1.000$ for carbon and $1.984$
    for hydrogen), giving the Schlumberger density-tool response:

    $$
    \\rho_{h,app}=1.0704(1+w_H)\\rho_{hc}-0.1883
    $$

    Unlike naive floored approximations, ``rho_h,app`` is NOT clamped at 0.0:
    low-pressure gas (``rho_g < 0.14 g/cc``) legitimately produces negative
    apparent bulk density readings down to ``-0.1883 g/cc`` at ``rho_g -> 0``.

    Args:
        rho_hc: True in-situ hydrocarbon density in g/cc.
        w_h: Optional hydrogen mass fraction (dimensionless). If None, defaults
            to 0.250 for gas ($1.338\\rho-0.1883$) and 0.140 for oil
            ($1.220\\rho-0.1883$), selected via ``fluid_type``.
        fluid_type: ``"auto"`` (gas when $\\rho_{hc}\\leq0.25$), ``"gas"``, or ``"oil"``.

    Returns:
        np.ndarray: Apparent density-tool reading in g/cc.

    References:
        Ellis, D.V. and Singer, J.M. (2007). Well Logging for Earth Scientists,
            2nd ed., Chapter 10 (pp. 262-267).
        Schlumberger (1989). Log Interpretation Principles/Applications, Ch. 5.
        Gaymard, R. and Poupon, A. (1968). The Log Analyst, 9(5), 3-12.
    """
    rho = np.asarray(rho_hc, dtype=float)
    if w_h is not None:
        wh_arr = np.asarray(w_h, dtype=float)
    else:
        ft = (fluid_type or "auto").strip().lower()
        if ft == "gas":
            wh_arr = np.full_like(rho, 0.250, dtype=float)
        elif ft == "oil":
            wh_arr = np.full_like(rho, 0.140, dtype=float)
        else:
            wh_arr = np.where(rho <= 0.25, 0.250, 0.140)
    return np.asarray(1.0704 * (1.0 + wh_arr) * rho - 0.1883, dtype=float)


def estimate_fluid_properties(
    tvd: np.ndarray | float,
    temp_grad: float = 30.0,
    surf_temp: float = 25.0,
    pres_grad: float = 10.2,
    surf_pres: float = 0.1013,
    gas_gravity: float = 0.65,
    oil_api: float = 35.0,
    gor: float = 100.0,
    salinity_ppm: float = 30000.0,
    temp_curve: np.ndarray | None = None,
    pres_curve: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Estimate in-situ brine, oil, and gas properties along a depth profile.

    Uses Batzle & Wang (1992) P-T equations of state for brine density (Eq. 27),
    gas Z-factor and density (Eqs. 10-11), and live-oil bubble-point GOR,
    formation volume factor, and density (Eqs. 18-21). Apparent electron
    densities follow Ellis & Singer (2007) / Schlumberger (1989)
    $\\rho_{b,app}=1.0704\\,2(Z/A)\\rho-0.1883$ consistently across brine,
    oil, and gas. Hydrogen indices follow Gaymard & Poupon (1968) and
    Kleinberg & Vinegar (1996).

    Args:
        tvd: True vertical depth in meters.
        temp_grad: Temperature gradient in degrees Celsius per kilometer.
        surf_temp: Surface temperature in degrees Celsius.
        pres_grad: Pressure gradient in MPa per kilometer.
        surf_pres: Absolute surface pressure in MPa.
        gas_gravity: Gas specific gravity relative to air (dimensionless).
        oil_api: Oil gravity in degrees API.
        gor: Solution gas-oil ratio in standard cubic meters per stock-tank
            cubic meter (Sm³/Sm³).
        salinity_ppm: Brine salinity in ppm by weight.
        temp_curve: Optional temperature curve in degrees Celsius.
        pres_curve: Optional absolute pressure curve in MPa.

    Returns:
        Depth-aligned fluid properties. TEMP_FL is in degrees Celsius, PRES_FL
        is in MPa absolute, true and apparent densities (RHO_W, RHO_W_APP,
        RHO_O, RHO_O_APP, RHO_G, RHO_G_APP) are in g/cc, and hydrogen indices
        (HI_W, HI_O, HI_G) and Z_FACTOR are dimensionless.

    References:
        Batzle, M. and Wang, Z. (1992). Seismic properties of pore fluids.
            Geophysics, 57(11), 1396-1408.
        Gaymard, R. and Poupon, A. (1968). The Log Analyst, 9(5), 3-12.
        Kleinberg, R.L. and Vinegar, H.J. (1996). The Log Analyst, 37(6), 20-32.
        Ellis, D.V. and Singer, J.M. (2007). Well Logging for Earth Scientists,
            2nd ed., Chapters 10-11.

    Finite pressure and temperature curve samples take precedence over their
    synthesized profiles.
    """
    numeric_parameters = {
        "temp_grad": temp_grad,
        "surf_temp": surf_temp,
        "pres_grad": pres_grad,
        "surf_pres": surf_pres,
        "gas_gravity": gas_gravity,
        "oil_api": oil_api,
        "gor": gor,
        "salinity_ppm": salinity_ppm,
    }
    if not all(np.isfinite(value) for value in numeric_parameters.values()):
        raise ValueError("Fluid model parameters must be finite.")
    if gas_gravity <= 0:
        raise ValueError("gas_gravity must be positive.")
    if oil_api <= -131.5:
        raise ValueError("oil_api must be greater than -131.5.")
    if gor < 0:
        raise ValueError("gor must be non-negative.")
    if not 0 <= salinity_ppm <= 1_000_000:
        raise ValueError("salinity_ppm must be between 0 and 1,000,000.")

    depth = np.asarray(tvd, dtype=float)
    if depth.ndim > 1:
        raise ValueError("tvd must be a scalar or one-dimensional array.")

    def resolve_curve(
        curve: np.ndarray | None, profile: np.ndarray, name: str
    ) -> np.ndarray:
        if curve is None:
            return profile
        values = np.asarray(curve, dtype=float)
        if values.ndim > 1:
            raise ValueError(f"{name} must be a scalar or one-dimensional array.")
        try:
            expanded = np.broadcast_to(values, depth.shape)
        except ValueError as exc:
            raise ValueError(f"{name} must match the shape of tvd.") from exc
        return np.where(np.isfinite(expanded), expanded, profile)

    temp_c = resolve_curve(
        temp_curve, surf_temp + temp_grad * depth / 1000.0, "temp_curve"
    )
    pressure_mpa = resolve_curve(
        pres_curve, surf_pres + pres_grad * depth / 1000.0, "pres_curve"
    )
    finite_pressure = np.isfinite(pressure_mpa)
    if np.any(pressure_mpa[finite_pressure] < 0):
        raise ValueError("Pressure must be non-negative.")
    finite_temperature = np.isfinite(temp_c)
    if np.any(temp_c[finite_temperature] + 273.15 <= 0):
        raise ValueError("Temperature must be above absolute zero.")

    salinity = salinity_ppm / 1_000_000.0
    rho_w = brine_density(temp_c, pressure_mpa, salinity_ppm)
    rho_w_app = brine_apparent_density(rho_w, salinity_ppm)
    hi_w = rho_w * (1.0 - salinity)

    p_pc = 4.892 - 0.4048 * gas_gravity
    t_pc = 94.72 + 170.75 * gas_gravity
    p_pr = pressure_mpa / p_pc
    t_pr = np.maximum((temp_c + 273.15) / t_pc, 1.05)
    a = 0.03 + 0.00527 * (3.5 - t_pr) ** 3
    b = 0.642 * t_pr - 0.007 * t_pr**4 - 0.52
    c = 0.109 * (3.85 - t_pr) ** 2
    d = np.exp(-(0.45 + 8.0 * (0.56 - 1.0 / t_pr) ** 2) * p_pr**1.2 / t_pr)
    z_factor = np.maximum(a * p_pr + b + c * d, 0.30)
    rho_g = 28.8 * gas_gravity * pressure_mpa / (z_factor * 8.31446 * (temp_c + 273.15))
    w_h_g = gas_hydrogen_mass_fraction(gas_gravity)
    rho_g_app = hydrocarbon_apparent_density(rho_g, w_h=w_h_g, fluid_type="gas")
    hi_g = 9.0 * rho_g * w_h_g

    rho_o0 = 141.5 / (oil_api + 131.5)
    # Batzle & Wang (1992) Eq. 21a: maximum dissolved GOR at reservoir P-T (Sm³/Sm³)
    rs_max = (
        2.03
        * gas_gravity
        * (pressure_mpa * np.exp(0.02878 * oil_api - 0.00377 * temp_c)) ** 1.205
    )
    rs_eff = np.minimum(gor, rs_max)
    bo_base = 2.495 * rs_eff * np.sqrt(gas_gravity / rho_o0) + temp_c + 17.8
    if np.any(np.isfinite(bo_base) & (bo_base <= 0)):
        raise ValueError(
            "Oil temperature and GOR produce an invalid formation volume factor."
        )
    bo = 0.972 + 0.00038 * bo_base**1.175
    rho_o_g = (rho_o0 + 0.0012 * gas_gravity * rs_eff) / bo
    rho_o = (
        rho_o_g
        + (0.00277 * pressure_mpa - 1.71e-7 * pressure_mpa**3) * (rho_o_g - 1.15) ** 2
        + 3.49e-4 * pressure_mpa
    )
    w_h_o = live_oil_hydrogen_mass_fraction(oil_api, rs_eff, gas_gravity)
    rho_o_app = hydrocarbon_apparent_density(rho_o, w_h=w_h_o, fluid_type="oil")
    hi_o = np.clip(9.0 * rho_o * w_h_o, 0.0, 1.00)

    return {
        "TEMP_FL": np.asarray(temp_c),
        "PRES_FL": np.asarray(pressure_mpa),
        "RHO_W": np.asarray(rho_w),
        "RHO_W_APP": np.asarray(rho_w_app),
        "RHO_O": np.asarray(rho_o),
        "RHO_G": np.asarray(rho_g),
        "RHO_O_APP": np.asarray(rho_o_app),
        "RHO_G_APP": np.asarray(rho_g_app),
        "HI_W": np.asarray(hi_w),
        "HI_O": np.asarray(hi_o),
        "HI_G": np.asarray(hi_g),
        "Z_FACTOR": np.asarray(z_factor),
    }


def hydrostatic_pressure(
    tvd: np.ndarray | float,
    pres_grad: float = 10.2,
    surf_pres: float = 0.1013,
) -> np.ndarray | float:
    """Formation pressure from a linear pressure gradient.

    Args:
        tvd: True vertical depth in meters.
        pres_grad: Pressure gradient in MPa per kilometer. Defaults to 10.2
            (about 1.04 g/cc brine). Use `density_to_gradient` for other fluids.
        surf_pres: Absolute pressure at the reference depth in MPa. Defaults to 0.1013.

    Returns:
        Absolute pressure in MPa, with the same shape as ``tvd``.
    """
    if not (np.isfinite(pres_grad) and np.isfinite(surf_pres)):
        raise ValueError("pres_grad and surf_pres must be finite.")
    depth = np.asarray(tvd, dtype=float)
    pressure = surf_pres + pres_grad * depth / 1000.0
    return float(pressure) if pressure.ndim == 0 else pressure


def estimate_rho_mf_at_depth(
    tvd: np.ndarray | float,
    mud_type: str = "WBM",
    salinity_ppm: float | None = None,
    rmf: float | None = None,
    rmf_temp_c: float = 25.0,
    obm_base_density: float = 0.82,
    temp_grad: float = 30.0,
    surf_temp: float = 25.0,
    pres_grad: float = 10.2,
    surf_pres: float = 0.1013,
) -> np.ndarray | float:
    """Downhole mud-filtrate density (g/cc) along a depth profile.

    Temperature and pressure come from linear gradients. The filtrate density is:

    * WBM: Batzle & Wang brine density. Salinity is ``salinity_ppm`` if given,
      otherwise back-calculated from the surface ``rmf`` with `salinity_from_rmf`,
      otherwise the fresh-mud default used by `estimate_continuous_rho_fluid`.
    * OBM/SBM: `obm_filtrate_density` of the base oil.

    Args:
        tvd: True vertical depth in meters.
        mud_type: ``'WBM'``, ``'OBM'`` or ``'SBM'``.
        salinity_ppm: Filtrate NaCl salinity in ppm (WBM).
        rmf: Filtrate resistivity in ohm.m measured at ``rmf_temp_c`` (WBM).
        rmf_temp_c: Temperature of the ``rmf`` measurement in degrees Celsius.
        obm_base_density: Surface base-oil density in g/cc (OBM/SBM).
        temp_grad: Temperature gradient in degrees Celsius per kilometer.
        surf_temp: Surface temperature in degrees Celsius.
        pres_grad: Pressure gradient in MPa per kilometer.
        surf_pres: Absolute surface pressure in MPa.

    Returns:
        Mud-filtrate density in g/cc, with the same shape as ``tvd``.
    """
    from quick_pp.porosity import DEFAULT_WBM_FRESH_SALINITY_PPM, salinity_from_rmf

    mud = str(mud_type).upper()
    if mud not in ("WBM", "OBM", "SBM"):
        raise ValueError("mud_type must be 'WBM', 'OBM' or 'SBM'.")
    depth = np.asarray(tvd, dtype=float)
    temp_c = surf_temp + temp_grad * depth / 1000.0
    pres_mpa = hydrostatic_pressure(depth, pres_grad, surf_pres)
    if mud in ("OBM", "SBM"):
        rho = obm_filtrate_density(temp_c, pres_mpa, obm_base_density)
    else:
        if salinity_ppm is not None:
            sal = float(salinity_ppm)
        elif rmf is not None and np.isfinite(rmf) and rmf > 0:
            sal = salinity_from_rmf(rmf, rmf_temp_c)
        else:
            sal = float(DEFAULT_WBM_FRESH_SALINITY_PPM)
        rho = brine_density(temp_c, pres_mpa, sal)
    return float(rho) if rho.ndim == 0 else rho


def fit_pressure_gradient(tvdss, formation_pressure):
    """Fit pressure gradient from formation pressure and true vertical depth subsea.

    Args:
        tvdss (array-like): True vertical depth subsea.
        formation_pressure (array-like): Formation pressure.

    Returns:
        tuple: Gradient and intercept of the best-fit line.
    """
    logger.debug(f"Fitting pressure gradient with {len(tvdss)} data points")
    popt, _ = curve_fit(func, tvdss, formation_pressure)
    gradient, intercept = round(popt[0], 3), round(popt[1], 3)
    logger.debug(f"Fitted pressure gradient: {gradient} psi/ft, intercept: {intercept}")
    return gradient, intercept


def fluid_contact_plot(
    tvdss,
    formation_pressure,
    m,
    c,
    fluid_type: str = "WATER",
    ylim: tuple = (5000, 3000),
    xlim: tuple = (1000, 5000),
    goc: float = 0,
    owc: float = 0,
    gwc: float = 0,
):
    """Generate fluid contact plot which is used to determine the fluid contact in a well.

    Args:
        tvdss (array-like): True vertical depth subsea.
        formation_pressure (array-like): Formation pressure.
        m (float): Gradient of the best-fit line.
        c (float): Intercept of the best-fit line.
        fluid_type (str, optional): Type of fluid. Defaults to 'WATER'.
        ylim (tuple, optional): Y-axis limits for the plot. Defaults to (5000, 3000).
        xlim (tuple, optional): X-axis limits for the plot. Defaults to (1000, 5000).
        goc (float, optional): Gas-oil contact. Defaults to 0.
        owc (float, optional): Oil-water contact. Defaults to 0.
        gwc (float, optional): Gas-water contact. Defaults to 0.

    Returns:
        None: The function generates a plot but does not return any object.
    """
    logger.debug(
        f"Creating fluid contact plot for {fluid_type} with gradient {m} psi/ft"
    )
    color_dict = {
        "OIL": ("green", "o"),
        "GAS": ("red", "x"),
        "WATER": ("blue", "^"),
        "HYDROSTATIC": ("brown", "s"),
    }
    marker = color_dict.get(fluid_type.upper(), ("black", "o"))
    label = f"{fluid_type} gradient: {round(m, 3)} psi/ft"
    sc = plt.scatter(
        formation_pressure, tvdss, label=label, c=marker[0], marker=marker[1]
    )

    line_color = sc.get_facecolors()[0]
    line_color[-1] = 0.5
    tvd_pts = np.linspace(ylim[0] - 30, ylim[1] + 30, 30)
    plt.plot(func(tvd_pts, m, c), tvd_pts, color=line_color)

    plt.ylim(ylim)
    plt.ylabel("TVDSS (ft)")
    plt.xlim(xlim)
    plt.xlabel("Formation Pressure (psi)")
    plt.legend()
    plt.title("Fluid Contact Plot")
    logger.debug("Fluid contact plot created successfully")


HAWORTH_HC_TYPES: Dict[int, str] = {
    0: "Non Representative Sample",
    1: "Non Productive Dry Gas",
    2: "Potentially Productive Gas",
    3: "Potentially Productive High GOR Oil",
    4: "Potentially Productive Condensate",
    5: "Potentially Productive Oil",
    6: "Residual / Heavy Oil",
}


def _coerce_gas_array(
    values: Any,
    length: int,
) -> Tuple[np.ndarray, bool]:
    """Coerce a gas component input to a 1-D float64 array with negatives masked to NaN.

    Returns ``(array, has_any_finite)``.
    """
    if values is None:
        return np.full(length, np.nan, dtype=float), False
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        arr = np.full(length, float(arr), dtype=float)
    elif arr.ndim != 1:
        raise ValueError("Gas composition inputs must be scalars or 1-D arrays.")
    elif len(arr) != length:
        raise ValueError(
            f"Gas composition input length mismatch: expected {length}, got {len(arr)}."
        )
    arr = np.where(np.isfinite(arr) & (arr >= 0.0), arr, np.nan)
    return arr, bool(np.isfinite(arr).any())


def _combine_gas_isomers(
    lumped: Any,
    iso_part: Any,
    norm_part: Any,
    length: int,
) -> Tuple[np.ndarray, bool]:
    """Resolve total C4 or C5 from lumped and/or split isomer curves."""
    lumped_arr, has_lumped = _coerce_gas_array(lumped, length)
    iso_arr, has_iso = _coerce_gas_array(iso_part, length)
    norm_arr, has_norm = _coerce_gas_array(norm_part, length)

    has_split = has_iso or has_norm
    if has_split:
        split_valid = np.isfinite(iso_arr) | np.isfinite(norm_arr)
        split_sum = np.where(
            split_valid,
            np.where(np.isfinite(iso_arr), iso_arr, 0.0)
            + np.where(np.isfinite(norm_arr), norm_arr, 0.0),
            np.nan,
        )
    else:
        split_sum = np.full(length, np.nan, dtype=float)

    if has_lumped and has_split:
        # Prefer split sum where available, falling back to lumped total
        combined = np.where(np.isfinite(split_sum), split_sum, lumped_arr)
        return combined, bool(np.isfinite(combined).any())
    if has_split:
        return split_sum, True
    if has_lumped:
        return lumped_arr, True
    return np.full(length, np.nan, dtype=float), False


def gas_composition_analysis(
    c1,
    c2,
    c3,
    ic4=None,
    nc4=None,
    ic5=None,
    nc5=None,
    *,
    c4=None,
    c5=None,
    tg=None,
    min_total_gas: float = 0.0,
) -> pd.DataFrame:
    """Analyze hydrocarbon type based on mud-gas composition (Haworth et al., 1985).

    Supports full split chromatograph logs (``C1..C3, IC4, NC4, IC5, NC5``),
    lumped ``C4`` / ``C5`` curves, and pragmatic partial datasets (``C1–C4`` or
    ``C1–C3``). When ``C4`` and ``C5`` are both absent, ``Character Ratio`` is
    returned as ``NaN`` rather than fabricating a zero ratio.

    Hydrocarbon type flag (``HC_TYPE_FLAG``) categories:
    0: Non Representative Sample (below ``min_total_gas``, missing data, or ambiguous)
    1: Non Productive Dry Gas ($W_h<0.5$ or $B_h>100$)
    2: Potentially Productive Gas ($0.5\\leq W_h\\leq17.5$ and $W_h\\leq B_h\\leq100$)
    3: Potentially Productive High GOR Oil ($0.5\\leq W_h\\leq17.5$, $W_h>B_h$, $C_h\\geq0.5$)
    4: Potentially Productive Condensate ($0.5\\leq W_h\\leq17.5$, $W_h>B_h$, $C_h<0.5$)
    5: Potentially Productive Oil ($17.5<W_h\\leq40$ and $W_h>B_h$)
    6: Residual / Heavy Oil ($W_h>40$)

    Gas quality flag (``GQ_FLAG``) requires an independent Total Gas (``tg``) channel:
    $$
    GQR=\\frac{TG}{C_1+2C_2+3C_3+4C_4+5C_5}
    $$

    The quality flag is $1$ when $0.8\\leq GQR\\leq1.2$, $0$ when outside
    that range, and NaN when ``tg`` is not provided.

    Args:
        c1 (array-like or scalar): Methane concentration (ppm or consistent units).
        c2 (array-like or scalar): Ethane concentration.
        c3 (array-like or scalar): Propane concentration.
        ic4 (array-like or scalar, optional): Iso-butane concentration.
        nc4 (array-like or scalar, optional): Normal butane concentration.
        ic5 (array-like or scalar, optional): Iso-pentane concentration.
        nc5 (array-like or scalar, optional): Normal pentane concentration.
        c4 (array-like or scalar, optional): Total butane concentration (used if split isomers absent/NaN).
        c5 (array-like or scalar, optional): Total pentane concentration (used if split isomers absent/NaN).
        tg (array-like or scalar, optional): Independent Total Gas detector reading (methane-equivalent ppm)
            for Gas Quality Ratio (GQR) QC.
        min_total_gas (float, optional): Minimum total chromatograph gas ``C1+...+C5`` required for
            classification; samples below this threshold remain ``HC_TYPE_FLAG = 0``. Defaults to 0.0.

    Returns:
        pd.DataFrame: Gas composition analysis preserving the input Series index when applicable.
    """
    logger.debug("Performing gas composition analysis using Haworth (1985) method")

    # Preserve input index if any argument is a pandas Series
    out_index = None
    for candidate in (c1, c2, c3, ic4, nc4, ic5, nc5, c4, c5, tg):
        if isinstance(candidate, pd.Series):
            out_index = candidate.index
            break

    c1_raw = np.asarray(c1, dtype=float)
    if c1_raw.ndim == 0:
        length = 1
    elif c1_raw.ndim == 1:
        length = len(c1_raw)
    else:
        raise ValueError("Gas composition inputs must be scalars or 1-D arrays.")

    c1_arr, _ = _coerce_gas_array(c1, length)
    c2_arr, _ = _coerce_gas_array(c2, length)
    c3_arr, _ = _coerce_gas_array(c3, length)
    c4_arr, has_c4 = _combine_gas_isomers(c4, ic4, nc4, length)
    c5_arr, has_c5 = _combine_gas_isomers(c5, ic5, nc5, length)
    tg_arr, has_tg = _coerce_gas_array(tg, length)

    # Core row validity requires finite C1, C2, C3
    core_valid = np.isfinite(c1_arr) & np.isfinite(c2_arr) & np.isfinite(c3_arr)
    c4_eff = np.where(np.isfinite(c4_arr), c4_arr, 0.0)
    c5_eff = np.where(np.isfinite(c5_arr), c5_arr, 0.0)

    total = np.where(core_valid, c1_arr + c2_arr + c3_arr + c4_eff + c5_eff, np.nan)
    heavy_sum = np.where(core_valid, c3_arr + c4_eff + c5_eff, np.nan)
    c2_plus = np.where(core_valid, c2_arr + c3_arr + c4_eff + c5_eff, np.nan)
    c4_c5_sum = np.where(core_valid, c4_eff + c5_eff, np.nan)

    # Gas Quality Ratio (requires independent Total Gas channel)
    weighted_sum = np.where(
        core_valid,
        c1_arr + 2.0 * c2_arr + 3.0 * c3_arr + 4.0 * c4_eff + 5.0 * c5_eff,
        np.nan,
    )
    gqr = np.full(length, np.nan, dtype=float)
    if has_tg:
        valid_gqr = (
            np.isfinite(tg_arr) & np.isfinite(weighted_sum) & (weighted_sum > 0.0)
        )
        np.divide(tg_arr, weighted_sum, out=gqr, where=valid_gqr)
        gq_flag = np.where(
            np.isfinite(gqr),
            np.where((gqr >= 0.8) & (gqr <= 1.2), 1.0, 0.0),
            np.nan,
        )
        finite_gqr = gqr[np.isfinite(gqr)]
        if finite_gqr.size > 0:
            logger.debug(
                f"Gas quality ratio range: {np.min(finite_gqr):.3f} - {np.max(finite_gqr):.3f}"
            )
    else:
        gq_flag = np.full(length, np.nan, dtype=float)

    # Haworth (1985) Wetness Ratio Wh (%)
    wh = np.full(length, np.nan, dtype=float)
    valid_total = np.isfinite(total) & (total > 0.0)
    np.divide(c2_plus * 100.0, total, out=wh, where=valid_total)

    # Haworth (1985) Balance Ratio Bh
    bal = np.full(length, np.nan, dtype=float)
    valid_bal = valid_total & np.isfinite(heavy_sum) & (heavy_sum > 0.0)
    np.divide(c1_arr + c2_arr, heavy_sum, out=bal, where=valid_bal)
    # Pure methane / methane+ethane with zero C3+ is infinitely dry (Bh -> inf)
    pure_light = valid_total & (heavy_sum == 0.0) & ((c1_arr + c2_arr) > 0.0)
    bal = np.where(pure_light, np.inf, bal)

    # Haworth (1985) Character Ratio Ch = (C4 + C5) / C3
    # Only valid when at least C4 or C5 is measured and C3 > 0
    ch = np.full(length, np.nan, dtype=float)
    has_c4_or_c5 = has_c4 or has_c5
    if has_c4_or_c5:
        row_has_heavy = np.isfinite(c4_arr) | np.isfinite(c5_arr)
        valid_ch = valid_total & row_has_heavy & (c3_arr > 0.0)
        np.divide(c4_c5_sum, c3_arr, out=ch, where=valid_ch)

    # Pixler ratios (C1/C2, C1/C3, C1/C4, C1/C5) for companion diagnostics
    def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        out_r = np.full(length, np.nan, dtype=float)
        mask = valid_total & np.isfinite(num) & np.isfinite(den) & (den > 0.0)
        np.divide(num, den, out=out_r, where=mask)
        return out_r

    c1_c2 = _safe_ratio(c1_arr, c2_arr)
    c1_c3 = _safe_ratio(c1_arr, c3_arr)
    c1_c4 = (
        _safe_ratio(c1_arr, c4_arr) if has_c4 else np.full(length, np.nan, dtype=float)
    )
    c1_c5 = (
        _safe_ratio(c1_arr, c5_arr) if has_c5 else np.full(length, np.nan, dtype=float)
    )

    # Minimum show amplitude gate
    min_tg = max(float(min_total_gas or 0.0), 0.0)
    has_show = valid_total & (total >= min_tg)

    hc_type = np.zeros(length, dtype=int)
    # 1: Very dry / Non-productive dry gas (Wh < 0.5, or 0.5 <= Wh <= 17.5 with Bh > 100)
    dry_mask = has_show & ((wh < 0.5) | ((wh <= 17.5) & (bal > 100.0)))
    hc_type = np.where(dry_mask, 1, hc_type)

    # 2: Potentially Productive Gas (0.5 <= Wh <= 17.5 and Wh <= Bh <= 100)
    prod_gas_mask = has_show & (wh >= 0.5) & (wh <= 17.5) & (wh <= bal) & (bal <= 100.0)
    hc_type = np.where(prod_gas_mask, 2, hc_type)

    # 3 & 4: Wet gas / Condensate vs High-GOR Oil (0.5 <= Wh <= 17.5 and Wh > Bh)
    # Resolved via Character Ratio Ch (Ch >= 0.5 -> High GOR Oil, Ch < 0.5 -> Condensate)
    trans_mask = has_show & (wh >= 0.5) & (wh <= 17.5) & (wh > bal) & np.isfinite(ch)
    hc_type = np.where(trans_mask & (ch >= 0.5), 3, hc_type)
    hc_type = np.where(trans_mask & (ch < 0.5), 4, hc_type)

    # 5: Potentially Productive Oil (17.5 < Wh <= 40 and Wh > Bh)
    oil_mask = has_show & (wh > 17.5) & (wh <= 40.0) & (wh > bal)
    hc_type = np.where(oil_mask, 5, hc_type)

    # 6: Residual / Heavy Oil (Wh > 40)
    res_oil_mask = has_show & (wh > 40.0)
    hc_type = np.where(res_oil_mask, 6, hc_type)

    # Replace non-finite Balance Ratio (inf from pure C1) with capped NaN/inf? Keep inf for math,
    # downstream JSON serializers convert inf -> null safely.
    result_df = pd.DataFrame(
        {
            "Gas Quality Ratio": gqr,
            "GQ_FLAG": gq_flag,
            "Wetness Ratio": wh,
            "Balance Ratio": bal,
            "Character Ratio": ch,
            "Hydrocarbon Type": [HAWORTH_HC_TYPES[int(x)] for x in hc_type],
            "HC_TYPE_FLAG": hc_type,
            "C1_C2": c1_c2,
            "C1_C3": c1_c3,
            "C1_C4": c1_c4,
            "C1_C5": c1_c5,
        },
        index=out_index,
    )

    logger.debug(
        f"Gas composition analysis completed. HC types found: {np.unique(hc_type)}"
    )
    return result_df


def fix_fluid_segregation(df: pd.DataFrame) -> pd.DataFrame:
    """Corrects fluid assignments in a DataFrame based on physical segregation.

    This function processes a petrophysical evaluation DataFrame on a per-well,
    per-hydrocarbon-interval basis. It enforces the rule that within a continuous
    hydrocarbon column, gas should be found above oil. If any oil is flagged at or
    above the deepest occurrence of gas within an interval, it is re-assigned as gas.

    The function modifies the DataFrame by creating 'VOIL' and 'VGAS' columns
    and adjusting their values. The original 'VHC' column is zeroed out where
    'VOIL' or 'VGAS' are populated.

    Args:
        df (pd.DataFrame): Input DataFrame containing well data, requiring at least
                           'WELL_NAME', 'DEPTH', 'VHC', 'OIL_FLAG', and 'GAS_FLAG' columns.

    Returns:
        pd.DataFrame: The DataFrame with corrected fluid volume assignments.
    """
    logger.info("Generating fluid volume fractions from OIL_FLAG and GAS_FLAG")
    df = df.copy()
    if "WELL_NAME" not in df.columns:
        df["WELL_NAME"] = "Well_1"
    if "DEPTH" not in df.columns:
        for c in ("DEPT", "TVDSS", "TVD"):
            if c in df.columns:
                df["DEPTH"] = df[c]
                break
    if "VHC" not in df.columns:
        if (
            "VOIL" in df.columns
            and "VGAS" in df.columns
            and (df["VOIL"].notna().any() or df["VGAS"].notna().any())
        ):
            df["VHC"] = df["VOIL"].fillna(0) + df["VGAS"].fillna(0)
        elif "PHIT" in df.columns and "SWT" in df.columns:
            df["VHC"] = pd.to_numeric(df["PHIT"], errors="coerce").fillna(0.2) * (
                1.0
                - pd.to_numeric(df["SWT"], errors="coerce").fillna(1.0).clip(0.0, 1.0)
            )
        elif "BVHC" in df.columns:
            df["VHC"] = df["BVHC"]
        else:
            df["VHC"] = np.where(
                (df.get("OIL_FLAG", 0) == 1) | (df.get("GAS_FLAG", 0) == 1), 1.0, 0.0
            )

    if "OIL_FLAG" not in df.columns:
        df["OIL_FLAG"] = 0
    if "GAS_FLAG" not in df.columns:
        df["GAS_FLAG"] = 0

    df["VOIL"] = df["OIL_FLAG"] * df["VHC"]
    df["VGAS"] = df["GAS_FLAG"] * df["VHC"]

    for well_name, well_df in tqdm(
        df.groupby("WELL_NAME"), desc="Fixing fluid segregation"
    ):
        tqdm.write(f"Processing well {well_name}")
        # Identify hydrocarbon-bearing samples
        hc_active = (
            (well_df["GAS_FLAG"] == 1)
            | (well_df["OIL_FLAG"] == 1)
            | (well_df.get("UNC_FLAG", 0) == 1)
            | (well_df["VHC"] >= 1e-2)
        )
        if not hc_active.any():
            continue

        # If geological ZONES are present, segregate within each zone;
        # otherwise bridge small intra-reservoir shale baffles (<= 10m / 35ft) into contiguous accumulations
        depths_arr = well_df["DEPTH"].to_numpy(dtype=float)
        has_zones = "ZONES" in well_df.columns and well_df["ZONES"].notna().any()

        if has_zones:
            group_keys = well_df["ZONES"].fillna("_NO_ZONE_")
        else:
            bridged = hc_active.to_numpy().copy()
            last_hc = -1
            for i in range(len(bridged)):
                if hc_active.iloc[i]:
                    if last_hc >= 0:
                        dz = abs(depths_arr[i] - depths_arr[last_hc])
                        if dz <= 10.0:  # bridge intra-reservoir non-pay streaks <= 10m
                            bridged[last_hc:i] = True
                    last_hc = i
            group_keys = pd.Series(
                (pd.Series(bridged).diff() != 0).cumsum().to_numpy(),
                index=well_df.index,
            )

        for _, group_df in well_df.groupby(group_keys):
            active_in_group = hc_active.loc[group_df.index]
            if not active_in_group.any():
                continue

            has_gas = (group_df["GAS_FLAG"] == 1).any()
            has_oil = (group_df["OIL_FLAG"] == 1).any()

            if has_gas and has_oil:
                # Find deepest gas in this continuous accumulation / zone
                deepest_gas_depth = group_df[group_df["GAS_FLAG"] == 1]["DEPTH"].max()

                # 1. Any oil or unconfirmed at or above deepest gas MUST be Gas (gas cap)
                in_gas_cap = group_df[
                    (group_df["DEPTH"] <= deepest_gas_depth)
                    & ((group_df["OIL_FLAG"] == 1) | (group_df.get("UNC_FLAG", 0) == 1))
                ].index
                df.loc[in_gas_cap, "VGAS"] = df.loc[in_gas_cap, "VHC"]
                df.loc[in_gas_cap, "VOIL"] = 0
                df.loc[in_gas_cap, "GAS_FLAG"] = 1
                df.loc[in_gas_cap, "OIL_FLAG"] = 0
                if "UNC_FLAG" in df.columns:
                    df.loc[in_gas_cap, "UNC_FLAG"] = 0
                    if "VUNC" in df.columns:
                        df.loc[in_gas_cap, "VUNC"] = 0

                # 2. Check for remaining oil strictly below deepest gas
                oil_below_gas = group_df[
                    (group_df["DEPTH"] > deepest_gas_depth)
                    & (group_df["OIL_FLAG"] == 1)
                ]
                if len(oil_below_gas) > 0:
                    first_oil_below_gas_depth = oil_below_gas["DEPTH"].min()
                    # Any unconfirmed at or below first confirmed oil belongs to the oil leg
                    in_oil_leg = group_df[
                        (group_df["DEPTH"] >= first_oil_below_gas_depth)
                        & (group_df.get("UNC_FLAG", 0) == 1)
                    ].index
                    if len(in_oil_leg) > 0:
                        df.loc[in_oil_leg, "VOIL"] = df.loc[in_oil_leg, "VHC"]
                        df.loc[in_oil_leg, "VGAS"] = 0
                        df.loc[in_oil_leg, "OIL_FLAG"] = 1
                        df.loc[in_oil_leg, "GAS_FLAG"] = 0
                        if "UNC_FLAG" in df.columns:
                            df.loc[in_oil_leg, "UNC_FLAG"] = 0
                            if "VUNC" in df.columns:
                                df.loc[in_oil_leg, "VUNC"] = 0
            elif has_gas and not has_oil:
                # Accumulation is gas: all unconfirmed pay at or above deepest gas belongs to gas cap
                deepest_gas_depth = group_df[group_df["GAS_FLAG"] == 1]["DEPTH"].max()
                gas_indices = group_df[
                    (group_df["DEPTH"] <= deepest_gas_depth)
                    & ((group_df["GAS_FLAG"] == 1) | (group_df.get("UNC_FLAG", 0) == 1))
                ].index
                df.loc[gas_indices, "VGAS"] = df.loc[gas_indices, "VHC"]
                df.loc[gas_indices, "VOIL"] = 0
                df.loc[gas_indices, "GAS_FLAG"] = 1
                if "UNC_FLAG" in df.columns:
                    df.loc[gas_indices, "UNC_FLAG"] = 0
                    if "VUNC" in df.columns:
                        df.loc[gas_indices, "VUNC"] = 0
            elif has_oil and not has_gas:
                # Accumulation is oil: unconfirmed pay in this oil accumulation belongs to oil leg
                oil_indices = group_df[
                    (group_df["OIL_FLAG"] == 1) | (group_df.get("UNC_FLAG", 0) == 1)
                ].index
                df.loc[oil_indices, "VOIL"] = df.loc[oil_indices, "VHC"]
                df.loc[oil_indices, "VGAS"] = 0
                df.loc[oil_indices, "OIL_FLAG"] = 1
                if "UNC_FLAG" in df.columns:
                    df.loc[oil_indices, "UNC_FLAG"] = 0
                    if "VUNC" in df.columns:
                        df.loc[oil_indices, "VUNC"] = 0

    df["OIL_FLAG"] = (df["VOIL"] > 0).astype(int)
    df["GAS_FLAG"] = (df["VGAS"] > 0).astype(int)
    if "UNC_FLAG" in df.columns:
        df["UNC_FLAG"] = np.where(
            (df["GAS_FLAG"] == 1) | (df["OIL_FLAG"] == 1), 0, df["UNC_FLAG"]
        )
        if "VUNC" in df.columns:
            df["VUNC"] = df["UNC_FLAG"] * df["VHC"]
    df["VHC"] = np.where((df["VOIL"] > 0) | (df["VGAS"] > 0), 0, df["VHC"])
    df["GAS_FLAG"] = np.where(df["VGAS"] > 0, 1, 0)
    df["OIL_FLAG"] = np.where(df["VOIL"] > 0, 1, 0)

    return df


def classify_fluid_types(
    df: pd.DataFrame,
    method: Literal[
        "neutron_density",
        "rho_hc",
        "sonic_vp_vs",
        "mud_gas",
        "oil_only",
        "gas_only",
        "none",
    ] = "neutron_density",
    sw_cutoff: float = 0.65,
    phit_cutoff: float = 0.05,
    vsh_cutoff: float = 0.50,
    crossover_cutoff: float = 0.04,
    crossover_oil_cutoff: float = 0.01,
    rho_hc_cutoff: float = 0.40,
    rho_hc_oil_cutoff: float = 0.55,
    vp_vs_cutoff: float = 1.60,
    vp_vs_oil_cutoff: float = 1.70,
    rho_ma: float = 2.65,
    rho_w: float = 1.05,
    rho_fl: float = 1.0,
    allow_unconfirmed: bool = True,
    enforce_segregation: bool = True,
    sw_col: str = "SWT",
    phit_col: str = "PHIT",
    vsh_col: Optional[str] = "VSHALE",
    nphi_col: Optional[str] = "NPHI",
    rhob_col: Optional[str] = "RHOB",
    dtc_col: Optional[str] = "DTC",
    dts_col: Optional[str] = "DTS",
    c1_col: Optional[str] = "C1",
    c2_col: Optional[str] = "C2",
    c3_col: Optional[str] = "C3",
    ic4_col: Optional[str] = "IC4",
    nc4_col: Optional[str] = "NC4",
    c4_col: Optional[str] = "C4",
    ic5_col: Optional[str] = "IC5",
    nc5_col: Optional[str] = "NC5",
    c5_col: Optional[str] = "C5",
    tg_col: Optional[str] = "TGAS",
    min_total_gas: float = 0.0,
    cutoff_sw_col: Optional[str] = None,
    cutoff_phi_col: Optional[str] = None,
    exclude_mask: Optional[Union[np.ndarray, pd.Series]] = None,
) -> pd.DataFrame:
    """Classify reservoir fluid types (GAS, OIL, UNCONFIRMED, WATER) from log curves.

    Differentiates hydrocarbon phases using petrophysical crossplots and log indicators:
    1. 'neutron_density': Neutron-density porosity crossover (Gas: Delta_Phi >= crossover_cutoff,
       Oil: Delta_Phi <= crossover_oil_cutoff, Unconfirmed: between cutoffs)
    2. 'rho_hc': Inverted apparent hydrocarbon density (Gas: rho_hc <= rho_hc_cutoff,
       Oil: rho_hc >= rho_hc_oil_cutoff, Unconfirmed: between cutoffs)
    3. 'sonic_vp_vs': Dipole sonic velocity ratio (Vp/Vs <= vp_vs_cutoff). Requires valid paired DTC & DTS logs.
    4. 'mud_gas': Surface mud gas chromatography using Haworth (1985) ratios (C1-C5). Requires valid gas curves.
    5. 'oil_only': Assign all hydrocarbon pay to oil
    6. 'gas_only': Assign all hydrocarbon pay to gas
    7. 'none': Clear all fluid flags

    Optionally enforces physical gravity segregation (gas sitting above oil within
    continuous reservoir compartments).

    Args:
        df (pd.DataFrame): Well log DataFrame containing depth, saturation, porosity, etc.
        method (str): Identification method. Defaults to 'neutron_density'.
        sw_cutoff (float): Maximum water saturation for hydrocarbon pay. Defaults to 0.65.
        phit_cutoff (float): Minimum total porosity for reservoir. Defaults to 0.05.
        vsh_cutoff (float): Maximum shale/clay volume for reservoir. Defaults to 0.50.
        crossover_cutoff (float): Porosity crossover threshold (Phi_D - Phi_N) for gas. Defaults to 0.04.
        crossover_oil_cutoff (float): Porosity crossover threshold for oil. Defaults to 0.01.
        rho_hc_cutoff (float): Hydrocarbon density threshold in g/cc for gas. Defaults to 0.40.
        rho_hc_oil_cutoff (float): Hydrocarbon density threshold in g/cc for oil. Defaults to 0.55.
        vp_vs_cutoff (float): Vp/Vs ratio threshold for gas. Defaults to 1.60.
        vp_vs_oil_cutoff (float): Vp/Vs ratio threshold for oil. Defaults to 1.70.
        rho_ma (float): Matrix density in g/cc for rho_hc computation. Defaults to 2.65.
        rho_w (float): Formation water density in g/cc. Defaults to 1.05.
        rho_fl (float): Fluid-point density in g/cc for the neutron-density crossover,
            Phi_D = (rho_ma - rhob) / (rho_ma - rho_fl). Defaults to 1.0.
        allow_unconfirmed (bool): Cater for unconfirmed fluid types in ambiguous transition buffers. Defaults to True.
        enforce_segregation (bool): Enforce gas above oil physically. Defaults to True.
        sw_col (str): Column name for water saturation. Defaults to 'SWT'.
        phit_col (str): Column name for total porosity. Defaults to 'PHIT'.
        vsh_col (str, optional): Column name for shale volume. Defaults to 'VSHALE'.
        nphi_col (str, optional): Column name for neutron porosity. Defaults to 'NPHI'.
        rhob_col (str, optional): Column name for bulk density. Defaults to 'RHOB'.
        dtc_col (str, optional): Column name for compressional sonic slowness. Defaults to 'DTC'.
        dts_col (str, optional): Column name for shear sonic slowness. Defaults to 'DTS'.
        c1_col (str, optional): Methane (C1) column name. Defaults to 'C1'.
        c2_col (str, optional): Ethane (C2) column name. Defaults to 'C2'.
        c3_col (str, optional): Propane (C3) column name. Defaults to 'C3'.
        ic4_col (str, optional): Iso-butane (iC4) column name. Defaults to 'IC4'.
        nc4_col (str, optional): Normal-butane (nC4) column name. Defaults to 'NC4'.
        c4_col (str, optional): Lumped butane (C4) fallback column name. Defaults to 'C4'.
        ic5_col (str, optional): Iso-pentane (iC5) column name. Defaults to 'IC5'.
        nc5_col (str, optional): Normal-pentane (nC5) column name. Defaults to 'NC5'.
        c5_col (str, optional): Lumped pentane (C5) fallback column name. Defaults to 'C5'.
        tg_col (str, optional): Total gas column name (`TGAS`) for Gas Quality Ratio. Defaults to 'TGAS'.
        min_total_gas (float, optional): Minimum total gas threshold required to classify shows. Defaults to 0.0.
        cutoff_sw_col (str, optional): Saturation column used ONLY for the `sw_cutoff` pay test
            (e.g. 'SWE' for an effective-basis cutoff). Must exist and hold data; there is no
            fallback to another curve. Defaults to `sw_col`. Volumes (HCPV/VOIL/VGAS) and the
            apparent hydrocarbon density always use the total basis (`sw_col`, `phit_col`) because
            the density log responds to total pore fluid; HCPV is identical on both bases.
        cutoff_phi_col (str, optional): Porosity column used ONLY for the `phit_cutoff` reservoir
            test (e.g. 'PHIE'). Must exist and hold data; there is no fallback. Defaults to `phit_col`.

    Returns:
        pd.DataFrame: Copy of DataFrame with added or updated columns:
            ['HC_FLAG', 'GAS_FLAG', 'OIL_FLAG', 'UNC_FLAG', 'RHO_HC', 'VOIL', 'VGAS', 'VUNC', 'BVHC', 'FLUID_TYPE']
    """
    logger.info(
        f"Classifying fluid types using method='{method}' (Sw_cutoff={sw_cutoff}, Phit_cutoff={phit_cutoff}, allow_unc={allow_unconfirmed})"
    )
    out = df.copy()
    n = len(out)
    if n == 0:
        for c in [
            "HC_FLAG",
            "GAS_FLAG",
            "OIL_FLAG",
            "UNC_FLAG",
            "RHO_HC",
            "VOIL",
            "VGAS",
            "VUNC",
            "BVHC",
            "FLUID_TYPE",
        ]:
            out[c] = pd.Series(dtype=float if c != "FLUID_TYPE" else object)
        return out

    def _resolve(target: Optional[str], fallbacks: Sequence[str]) -> pd.Series:
        if (
            target
            and target in out.columns
            and pd.to_numeric(out[target], errors="coerce").notna().any()
        ):
            return pd.to_numeric(out[target], errors="coerce")
        for fb in fallbacks:
            if (
                fb in out.columns
                and pd.to_numeric(out[fb], errors="coerce").notna().any()
            ):
                return pd.to_numeric(out[fb], errors="coerce")
        return pd.Series(np.nan, index=out.index, dtype=float)

    sw = _resolve(
        sw_col,
        [
            "SWT",
            "SWE",
            "SW",
            "SW_ARCHIE",
            "SW_WS",
            "SW_SIMANDOUX",
            "SW_INDONESIAN",
            "SW_DUAL_WATER",
        ],
    ).clip(0.0, 1.0)
    phit = _resolve(phit_col, ["PHIT", "PHIE", "POR", "POROSITY"]).clip(0.0, 0.5)
    vsh = (
        _resolve(vsh_col, ["VSHALE", "VCLAY", "VSH", "VCL", "VSH_GR"])
        .clip(0.0, 1.0)
        .fillna(0.0)
    )
    rhob = _resolve(rhob_col, ["RHOB", "RHOB_ENH", "RHOZ", "DEN"])
    nphi = _resolve(nphi_col, ["NPHI", "NPHI_ENH", "TNPH", "NPOR", "NEU"])
    dtc = _resolve(dtc_col, ["DTC", "DT", "DTCO", "AC"])
    dts = _resolve(dts_col, ["DTS", "DTSM", "DT4S", "DTSH"])

    # 1. Identify Reservoir and Hydrocarbon Pay
    # Cutoff basis: explicit columns only, never silently substituted.
    def _strict(col: Optional[str], default: pd.Series, upper: float) -> pd.Series:
        if col is None:
            return default
        if (
            col not in out.columns
            or not pd.to_numeric(out[col], errors="coerce").notna().any()
        ):
            raise ValueError(
                f"Cutoff curve '{col}' is missing or empty. Compute it first or switch the "
                "saturation basis so that cutoffs use curves that exist."
            )
        return pd.to_numeric(out[col], errors="coerce").clip(0.0, upper)

    sw_c = _strict(cutoff_sw_col, sw, 1.0)
    phi_c = _strict(cutoff_phi_col, phit, 0.5)

    is_res = (phi_c >= float(phit_cutoff)) & (vsh <= float(vsh_cutoff)) & phi_c.notna()
    # Hydrocarbon-bearing rock: permits slightly shaly sand within HC column to prevent single-sample dropout gaps
    is_hc = (
        (sw_c <= float(sw_cutoff))
        & sw_c.notna()
        & phi_c.notna()
        & (phi_c >= min(float(phit_cutoff), 0.03))
        & (vsh <= max(float(vsh_cutoff) + 0.10, 0.60))
    )
    if exclude_mask is not None:
        excl = pd.Series(
            np.asarray(exclude_mask, dtype=bool), index=out.index, dtype=bool
        )
        is_res = is_res & (~excl)
        is_hc = is_hc & (~excl)
    is_water = is_res & (sw_c > float(sw_cutoff)) & sw_c.notna()

    # 2. Compute Apparent Hydrocarbon Density RHO_HC
    # rho_b = (1 - phi)*rho_ma + phi*[Sw*rho_w + (1 - Sw)*rho_hc]
    # rho_hc = [rho_b - (1 - phi)*rho_ma - phi*Sw*rho_w] / [phi*(1 - Sw)]
    hcpv = phit * (1.0 - sw)
    hcpv_mask = (hcpv >= 0.01) & rhob.notna()
    rho_hc = pd.Series(np.nan, index=out.index, dtype=float)
    if hcpv_mask.any():
        num = (
            rhob[hcpv_mask]
            - (1.0 - phit[hcpv_mask]) * float(rho_ma)
            - phit[hcpv_mask] * sw[hcpv_mask] * float(rho_w)
        )
        den = hcpv[hcpv_mask]
        calc_rho = (num / den).clip(-0.1, 1.5)
        rho_hc.loc[hcpv_mask] = calc_rho

    # 3. Gas vs Oil discrimination
    norm_method = (method or "neutron_density").lower().strip()
    is_gas = np.zeros(n, dtype=bool)
    is_oil = np.zeros(n, dtype=bool)
    is_unc = np.zeros(n, dtype=bool)

    if norm_method == "neutron_density":
        # Density porosity: Phi_D = (rho_ma - rhob) / (rho_ma - rho_fl)
        phid = (float(rho_ma) - rhob) / (float(rho_ma) - float(rho_fl))
        delta_phi = phid - nphi
        valid_nd = is_hc & delta_phi.notna()
        is_gas = valid_nd & (delta_phi >= float(crossover_cutoff))
        if allow_unconfirmed:
            is_oil = valid_nd & (delta_phi <= float(crossover_oil_cutoff))
            is_unc = is_hc & ~is_gas & ~is_oil
        else:
            is_oil = is_hc & ~is_gas
    elif norm_method == "rho_hc":
        valid_rho = is_hc & rho_hc.notna()
        is_gas = valid_rho & (rho_hc <= float(rho_hc_cutoff))
        if allow_unconfirmed:
            is_oil = valid_rho & (rho_hc >= float(rho_hc_oil_cutoff))
            is_unc = is_hc & ~is_gas & ~is_oil
        else:
            is_oil = is_hc & ~is_gas
    elif norm_method == "sonic_vp_vs":
        valid_sonic = dtc.notna() & (dtc > 0) & dts.notna() & (dts > 0)
        if not valid_sonic.any():
            raise ValueError(
                "Dipole sonic fluid typing requires valid compressional (DTC) and shear (DTS) sonic logs, "
                "but no valid paired sonic data was found in the well."
            )
        vp_vs = dts / dtc
        valid_vp = is_hc & valid_sonic
        is_gas = valid_vp & (vp_vs <= float(vp_vs_cutoff))
        if allow_unconfirmed:
            is_oil = valid_vp & (vp_vs >= float(vp_vs_oil_cutoff))
            is_unc = is_hc & ~is_gas & ~is_oil
        else:
            is_oil = is_hc & ~is_gas
    elif norm_method == "mud_gas":
        c1_s = _resolve(c1_col, ["C1", "c1", "METH", "METHANE", "CH4"])
        c2_s = _resolve(c2_col, ["C2", "c2", "ETH", "ETHANE", "C2H6"])
        c3_s = _resolve(c3_col, ["C3", "c3", "PROP", "PROPANE", "C3H8"])
        missing_core = [
            label
            for label, s in (("C1", c1_s), ("C2", c2_s), ("C3", c3_s))
            if not s.notna().any()
        ]
        if missing_core:
            raise ValueError(
                f"Mud gas fluid typing requires valid gas chromatography logs (at least C1–C3), "
                f"but required curves are missing or empty: {', '.join(missing_core)}."
            )

        ic4_s = _resolve(ic4_col, ["IC4", "ic4", "IBUT", "I_C4"])
        nc4_s = _resolve(nc4_col, ["NC4", "nc4", "NBUT", "N_C4"])
        c4_s = _resolve(c4_col, ["C4", "c4", "BUT", "BUTANE"])
        ic5_s = _resolve(ic5_col, ["IC5", "ic5", "IPEN", "I_C5"])
        nc5_s = _resolve(nc5_col, ["NC5", "nc5", "NPEN", "N_C5"])
        c5_s = _resolve(c5_col, ["C5", "c5", "PENT", "PENTANE"])
        tg_s = _resolve(tg_col, ["TGAS", "TG", "TOTGAS", "TOTAL_GAS", "GAS"])

        # Interpolate coarse mud-gas curves (e.g., 0.5–1.0 m mud log merged onto 0.1524 m wireline)
        # across short internal gaps (<= 2.5 m) so pay samples between mud-log stations stay populated.
        depth_col = next(
            (c for c in ("DEPTH", "DEPT", "TVDSS", "TVD") if c in out.columns), None
        )
        depth_vals = (
            pd.to_numeric(out[depth_col], errors="coerce").to_numpy(dtype=float)
            if depth_col is not None
            else None
        )

        def _interp_coarse_gas(series: pd.Series, max_gap_m: float = 2.5) -> pd.Series:
            if not series.notna().any() or depth_vals is None or len(series) < 3:
                return series
            valid_mask = series.notna().to_numpy() & np.isfinite(depth_vals)
            if valid_mask.all() or valid_mask.sum() < 2:
                return series
            valid_d = depth_vals[valid_mask]
            valid_v = series.to_numpy(dtype=float)[valid_mask]
            order = np.argsort(valid_d)
            valid_d = valid_d[order]
            valid_v = valid_v[order]
            # Only fill interior points whose flanking mud-gas stations are <= max_gap_m apart
            idx_right = np.searchsorted(valid_d, depth_vals)
            inside = (
                (~valid_mask)
                & np.isfinite(depth_vals)
                & (idx_right > 0)
                & (idx_right < len(valid_d))
            )
            if not inside.any():
                return series
            left_d = valid_d[idx_right[inside] - 1]
            right_d = valid_d[idx_right[inside]]
            close_enough = (right_d - left_d) <= max_gap_m
            if not close_enough.any():
                return series
            filled = series.to_numpy(dtype=float).copy()
            inside_indices = np.flatnonzero(inside)[close_enough]
            filled[inside_indices] = np.interp(
                depth_vals[inside_indices], valid_d, valid_v
            )
            return pd.Series(filled, index=series.index, dtype=float)

        c1_i = _interp_coarse_gas(c1_s)
        c2_i = _interp_coarse_gas(c2_s)
        c3_i = _interp_coarse_gas(c3_s)
        ic4_i = _interp_coarse_gas(ic4_s) if ic4_s.notna().any() else None
        nc4_i = _interp_coarse_gas(nc4_s) if nc4_s.notna().any() else None
        c4_i = _interp_coarse_gas(c4_s) if c4_s.notna().any() else None
        ic5_i = _interp_coarse_gas(ic5_s) if ic5_s.notna().any() else None
        nc5_i = _interp_coarse_gas(nc5_s) if nc5_s.notna().any() else None
        c5_i = _interp_coarse_gas(c5_s) if c5_s.notna().any() else None
        tg_i = _interp_coarse_gas(tg_s) if tg_s.notna().any() else None

        try:
            g_res = gas_composition_analysis(
                c1_i,
                c2_i,
                c3_i,
                ic4=ic4_i,
                nc4=nc4_i,
                ic5=ic5_i,
                nc5=nc5_i,
                c4=c4_i,
                c5=c5_i,
                tg=tg_i,
                min_total_gas=float(min_total_gas),
            )
            hc_flag_type = (
                g_res["HC_TYPE_FLAG"].reindex(out.index).fillna(0).astype(int)
            )
            # In-situ reservoir phase mapping:
            # Gas phase: 1 (Dry Gas), 2 (Productive Gas), 4 (Condensate)
            # Oil phase: 3 (High GOR Oil), 5 (Productive Oil), 6 (Residual/Heavy Oil)
            # Unconfirmed: 0 (Non Representative / below threshold / ambiguous without Ch)
            is_gas = is_hc & hc_flag_type.isin([1, 2, 4])
            if allow_unconfirmed:
                is_oil = is_hc & hc_flag_type.isin([3, 5, 6])
                is_unc = is_hc & ~is_gas & ~is_oil
            else:
                is_oil = is_hc & ~is_gas

            # Attach Haworth & Pixler curves to output DataFrame for plotting and QC
            out["GAS_WH"] = g_res["Wetness Ratio"].reindex(out.index)
            out["GAS_BH"] = g_res["Balance Ratio"].reindex(out.index)
            out["GAS_CH"] = g_res["Character Ratio"].reindex(out.index)
            out["GAS_GQR"] = g_res["Gas Quality Ratio"].reindex(out.index)
            out["GQ_FLAG"] = g_res["GQ_FLAG"].reindex(out.index)
            out["HC_TYPE_FLAG"] = hc_flag_type
            out["GAS_C1_C2"] = g_res["C1_C2"].reindex(out.index)
            out["GAS_C1_C3"] = g_res["C1_C3"].reindex(out.index)
        except Exception as e_mg:
            raise ValueError(f"Mud gas analysis failed: {e_mg}") from e_mg
    elif norm_method == "oil_only":
        is_gas = np.zeros(n, dtype=bool)
        is_oil = is_hc.to_numpy(dtype=bool)
    elif norm_method == "gas_only":
        is_gas = is_hc.to_numpy(dtype=bool)
        is_oil = np.zeros(n, dtype=bool)
    elif norm_method in ("none", "off"):
        is_gas = np.zeros(n, dtype=bool)
        is_oil = np.zeros(n, dtype=bool)
    else:
        raise ValueError(f"Unknown fluid typing method '{method}'")

    if allow_unconfirmed:
        is_unc = is_hc & ~is_gas & ~is_oil
    else:
        is_unc = np.zeros(n, dtype=bool)

    out["GAS_FLAG"] = np.where(is_gas, 1, 0)
    out["OIL_FLAG"] = np.where(is_oil, 1, 0)
    out["UNC_FLAG"] = np.where(is_unc, 1, 0)
    out["HC_FLAG"] = np.where(is_gas | is_oil | is_unc, 1, 0)
    out["VHC"] = hcpv

    # 4. Enforce physical gravity segregation (Gas above Oil and Unconfirmed alignment)
    if enforce_segregation and (
        ((out["GAS_FLAG"] == 1).any() and (out["OIL_FLAG"] == 1).any())
        or ((out["GAS_FLAG"] == 1).any() and (out["UNC_FLAG"] == 1).any())
        or ((out["OIL_FLAG"] == 1).any() and (out["UNC_FLAG"] == 1).any())
    ):
        out = fix_fluid_segregation(out)

    # 5. Populate volume fractions and categorical fluid type
    out["VOIL"] = out["OIL_FLAG"] * hcpv
    out["VGAS"] = out["GAS_FLAG"] * hcpv
    out["VUNC"] = out["UNC_FLAG"] * hcpv
    out["BVHC"] = out["VOIL"] + out["VGAS"] + out["VUNC"]
    out["RHO_HC"] = rho_hc

    fluid_type = np.full(n, "NON_RESERVOIR", dtype=object)
    fluid_type[is_water] = "WATER"
    fluid_type[out["UNC_FLAG"] == 1] = "UNCONFIRMED"
    fluid_type[out["OIL_FLAG"] == 1] = "OIL"
    fluid_type[out["GAS_FLAG"] == 1] = "GAS"
    out["FLUID_TYPE"] = fluid_type

    return out


# =============================================================================
# Formation Pressure Test (FPT) Fluid Gradient & Contact Analysis
# =============================================================================

FluidPhase = Literal["GAS", "OIL", "WATER"]
FLUID_PHASES: Tuple[str, ...] = ("GAS", "OIL", "WATER")
TEST_QUALITIES: Tuple[str, ...] = (
    "VALID",
    "TIGHT",
    "SUPERCHARGED",
    "LOST_SEAL",
    "EXCLUDED",
)

# Typical in-situ density bounds (g/cc) used for physical sanity checks
FLUID_DENSITY_BOUNDS: Dict[str, Tuple[float, float]] = {
    "GAS": (0.05, 0.45),
    "OIL": (0.50, 0.98),
    "WATER": (0.98, 1.25),
}
# Density break-points used for automatic phase suggestion from local gradients
_AUTO_GAS_OIL_DENSITY = 0.475
_AUTO_OIL_WATER_DENSITY = 0.98

PRESSURE_TO_PA: Dict[str, float] = {"psi": 6894.757293168, "bar": 1.0e5, "kPa": 1.0e3}
DEPTH_TO_M: Dict[str, float] = {"m": 1.0, "ft": 0.3048}
_G = 9.80665  # m/s^2

# Contact (contact_type, fluid_pair, upper_fluid, lower_fluid) for each gradient intersection.
# Pressure-gradient intersections with water strictly locate the Free Water Level (FWL, Pc = 0),
# NOT the log-visible OWC/GWC (which can sit well above FWL in poor rock quality due to capillary
# entry pressure).
CONTACT_PAIRS: Tuple[Tuple[str, str, str, str], ...] = (
    ("GOC", "GAS_OIL", "GAS", "OIL"),
    ("FWL", "OIL_WATER", "OIL", "WATER"),
    ("FWL", "GAS_WATER", "GAS", "WATER"),
)


class InvalidFluidGradientError(ValueError):
    """Raised when fluid gradients cannot yield a physically valid contact
    (parallel lines or inverted densities, i.e. lower fluid lighter than upper fluid)."""


def gradient_to_density(
    gradient: float, pressure_unit: str = "psi", depth_unit: str = "ft"
) -> float:
    """Convert a pressure gradient (`pressure_unit / depth_unit`) to in-situ fluid density (`g/cc`).

    For common unit pairs, the equivalent density in g/cc is
    $$
    \\rho=\\frac{G_{psi/ft}}{0.433527}
    =\\frac{G_{psi/m}}{1.42233}
    =\\frac{G_{bar/m}}{0.0980665}
    =\\frac{G_{kPa/m}}{9.80665}
    $$

    Args:
        gradient (float): Pressure gradient value in `pressure_unit / depth_unit`.
        pressure_unit (str): Pressure unit (`'psi'`, `'bar'`, or `'kPa'`). Defaults to `'psi'`.
        depth_unit (str): Depth unit (`'ft'` or `'m'`). Defaults to `'ft'`.

    Returns:
        float: Equivalent in-situ fluid density in `g/cc`.
    """
    pa_per_m = float(gradient) * PRESSURE_TO_PA[pressure_unit] / DEPTH_TO_M[depth_unit]
    return pa_per_m / (_G * 1000.0)


def density_to_gradient(
    density_gcc: float, pressure_unit: str = "psi", depth_unit: str = "ft"
) -> float:
    """Convert an in-situ fluid density (`g/cc`) to a pressure gradient (`pressure_unit / depth_unit`).

    Args:
        density_gcc (float): In-situ fluid density in `g/cc`.
        pressure_unit (str): Target pressure unit (`'psi'`, `'bar'`, or `'kPa'`). Defaults to `'psi'`.
        depth_unit (str): Target depth unit (`'ft'` or `'m'`). Defaults to `'ft'`.

    Returns:
        float: Equivalent pressure gradient in `pressure_unit / depth_unit`.
    """
    pa_per_m = float(density_gcc) * 1000.0 * _G
    return pa_per_m * DEPTH_TO_M[depth_unit] / PRESSURE_TO_PA[pressure_unit]


def _norm_fluid(v: Any) -> str:
    s = str(v or "").strip().upper()
    if s in ("G", "GAS", "CONDENSATE"):
        return "GAS"
    if s in ("O", "OIL"):
        return "OIL"
    if s in ("W", "WTR", "WATER", "AQUIFER", "BRINE"):
        return "WATER"
    return "UNASSIGNED"


def _norm_quality(v: Any) -> str:
    s = str(v or "").strip().upper().replace(" ", "_").replace("-", "_")
    if not s or s in ("VALID", "GOOD", "OK", "NORMAL"):
        return "VALID"
    if s in ("TIGHT", "DRY"):
        return "TIGHT"
    if s in ("SUPERCHARGED", "SUPERCHARGE", "SC"):
        return "SUPERCHARGED"
    if s in ("LOST_SEAL", "LOSTSEAL", "NO_SEAL", "SEAL_FAILURE"):
        return "LOST_SEAL"
    if s in ("EXCLUDED", "EXCLUDE", "INVALID", "BAD"):
        return "EXCLUDED"
    return "VALID"


@dataclass
class FluidGradientResult:
    """Linear fluid gradient, $P=m\\,\\mathrm{TVDSS}+c$, for one fluid phase."""

    fluid_type: str
    gradient: float  # dP/dz (pressure_unit / depth_unit)
    intercept: float  # Pressure at TVDSS = 0
    density_gcc: float  # Equivalent in-situ fluid density (g/cc)
    r_squared: Optional[float]  # Goodness of fit (None for manual / fixed-slope lines)
    std_err_gradient: float  # Standard error of slope
    std_err_intercept: float  # Standard error of intercept
    cov_matrix: np.ndarray  # 2x2 covariance of (gradient, intercept)
    n_points: int  # Valid points used in regression
    tvdss_range: Tuple[float, float]
    method: str = "ols"  # ols | huber | ransac | fixed_gradient | manual
    pressure_unit: str = "psi"
    depth_unit: str = "ft"
    point_ids: List[Any] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def pressure_at(self, tvdss: Any) -> Any:
        """Evaluate fluid pressure $P=m\\,\\mathrm{TVDSS}+c$ at TVDSS depths.

        Args:
            tvdss (Any): Scalar or array-like True Vertical Depth Sub-Sea values.

        Returns:
            Any: Computed formation pressure in `self.pressure_unit`.
        """
        return self.gradient * np.asarray(tvdss, dtype=float) + self.intercept

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the fluid gradient regression result into a JSON-safe dictionary.

        Returns:
            Dict[str, Any]: Dictionary containing gradient, intercept, density, R2, covariance, and warnings.
        """

        def _f(v: Any) -> Optional[float]:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                return None
            return fv if np.isfinite(fv) else None

        return {
            "fluid_type": self.fluid_type,
            "gradient": _f(self.gradient),
            "intercept": _f(self.intercept),
            "density_gcc": _f(self.density_gcc),
            "r_squared": _f(self.r_squared),
            "std_err_gradient": _f(self.std_err_gradient),
            "std_err_intercept": _f(self.std_err_intercept),
            "cov_matrix": [[_f(x) for x in row] for row in np.asarray(self.cov_matrix)],
            "n_points": int(self.n_points),
            "tvdss_range": [_f(self.tvdss_range[0]), _f(self.tvdss_range[1])],
            "method": self.method,
            "pressure_unit": self.pressure_unit,
            "depth_unit": self.depth_unit,
            "gradient_unit": f"{self.pressure_unit}/{self.depth_unit}",
            "point_ids": list(self.point_ids),
            "warnings": list(self.warnings),
        }


@dataclass
class FluidContactResult:
    """Free-fluid level / pressure contact from the intersection of two fluid gradient lines.

    Note: Pressure-gradient intersections with WATER yield the Free Water Level (``FWL``, Pc = 0),
    not necessarily the log-observed OWC or GWC.
    """

    contact_type: str  # GOC | FWL
    tvdss_p50: float  # Deterministic / median contact TVDSS
    tvdss_p10: float  # Shallow bound (10th percentile)
    tvdss_p90: float  # Deep bound (90th percentile)
    pressure_at_contact: float
    upper_fluid: FluidGradientResult
    lower_fluid: FluidGradientResult
    tvdss_deterministic: float = float("nan")
    std_tvdss: float = 0.0  # Delta-method standard deviation of contact depth
    n_valid_simulations: int = 0
    fluid_pair: str = ""  # GAS_OIL | OIL_WATER | GAS_WATER
    is_bracketed: bool = True
    is_extrapolated: bool = False
    extrapolation_distance: float = 0.0
    station_gap: Optional[float] = None
    water_above_fwl: Optional[float] = None
    buoyancy_pressure_at_shallowest_water: Optional[float] = None
    hc_below_fwl: Optional[float] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the fluid contact result into a JSON-safe dictionary.

        Returns:
            Dict[str, Any]: Dictionary containing P10/P50/P90 contact TVDSS, contact pressure,
                fluid pair, bracketing/extrapolation diagnostics, and fluid densities.
        """

        def _f(v: Any) -> Optional[float]:
            if v is None:
                return None
            try:
                fv = float(v)
            except (TypeError, ValueError):
                return None
            return fv if np.isfinite(fv) else None

        pair = (
            self.fluid_pair
            or f"{self.upper_fluid.fluid_type}_{self.lower_fluid.fluid_type}"
        )
        return {
            "contact_type": self.contact_type,
            "fluid_pair": pair,
            "label": self.contact_type,
            "tvdss_p10": _f(self.tvdss_p10),
            "tvdss_p50": _f(self.tvdss_p50),
            "tvdss_p90": _f(self.tvdss_p90),
            "tvdss_deterministic": _f(self.tvdss_deterministic),
            "std_tvdss": _f(self.std_tvdss),
            "pressure_at_contact": _f(self.pressure_at_contact),
            "upper_fluid": self.upper_fluid.fluid_type,
            "lower_fluid": self.lower_fluid.fluid_type,
            "upper_density_gcc": _f(self.upper_fluid.density_gcc),
            "lower_density_gcc": _f(self.lower_fluid.density_gcc),
            "n_valid_simulations": int(self.n_valid_simulations),
            "is_bracketed": bool(self.is_bracketed),
            "is_extrapolated": bool(self.is_extrapolated),
            "extrapolation_distance": _f(self.extrapolation_distance),
            "station_gap": _f(self.station_gap),
            "water_above_fwl": _f(self.water_above_fwl),
            "buoyancy_pressure_at_shallowest_water": _f(
                self.buoyancy_pressure_at_shallowest_water
            ),
            "hc_below_fwl": _f(self.hc_below_fwl),
            "warnings": list(self.warnings),
        }


def _linear_fit_stats(
    z: np.ndarray,
    p: np.ndarray,
    w: Optional[np.ndarray] = None,
    min_residual_var: float = 0.0,
) -> Tuple[float, float, np.ndarray, Optional[float]]:
    """(Weighted) least-squares fit of p = m*z + c returning (m, c, cov, r2).

    When ``min_residual_var > 0`` (e.g. from gauge repeatability + depth uncertainty),
    the residual variance is floored at ``min_residual_var`` so 2-point fits and
    near-collinear fits propagate realistic measurement uncertainty instead of zero.
    """
    n = len(z)
    if w is None:
        w = np.ones(n, dtype=float)
    X = np.column_stack([z, np.ones(n)])
    W = np.diag(w)
    XtWX = X.T @ W @ X
    beta = np.linalg.solve(XtWX, X.T @ W @ p)
    m, c = float(beta[0]), float(beta[1])
    resid = p - (m * z + c)
    min_var = max(float(min_residual_var), 0.0)
    if n > 2:
        dof = max(float(np.sum(w)) - 2.0, 1.0)
        s2_emp = float(np.sum(w * resid**2)) / dof
        s2 = max(s2_emp, min_var)
        cov = s2 * np.linalg.inv(XtWX)
    elif min_var > 0.0:
        cov = min_var * np.linalg.inv(XtWX)
    else:
        cov = np.zeros((2, 2), dtype=float)
    ss_tot = float(np.sum(w * (p - np.average(p, weights=w)) ** 2))
    r2 = 1.0 - float(np.sum(w * resid**2)) / ss_tot if ss_tot > 1e-12 else None
    return m, c, cov, r2


def _huber_fit(
    z: np.ndarray,
    p: np.ndarray,
    k: float = 1.345,
    max_iter: int = 50,
    min_residual_var: float = 0.0,
) -> Tuple[float, float, np.ndarray, Optional[float]]:
    """Huber robust regression via iteratively re-weighted least squares (IRLS)."""
    w = np.ones(len(z), dtype=float)
    m, c, cov, r2 = _linear_fit_stats(z, p, w, min_residual_var=min_residual_var)
    for _ in range(max_iter):
        resid = p - (m * z + c)
        mad = float(np.median(np.abs(resid - np.median(resid))))
        scale = mad / 0.6745 if mad > 1e-12 else 1e-12
        u = np.abs(resid) / scale
        w_new = np.where(u <= k, 1.0, k / np.maximum(u, 1e-12))
        m_new, c_new, cov, r2 = _linear_fit_stats(
            z, p, w_new, min_residual_var=min_residual_var
        )
        converged = abs(m_new - m) < 1e-10 and abs(c_new - c) < 1e-8
        m, c, w = m_new, c_new, w_new
        if converged:
            break
    return m, c, cov, r2


def _ransac_inliers(
    z: np.ndarray,
    p: np.ndarray,
    threshold: Optional[float] = None,
    n_iter: int = 500,
    random_state: int = 42,
) -> np.ndarray:
    """RANSAC line inlier mask; threshold defaults to 2.5 x MAD of OLS residuals."""
    n = len(z)
    if n < 4:
        return np.ones(n, dtype=bool)
    if threshold is None or threshold <= 0:
        m0, c0, _, _ = _linear_fit_stats(z, p)
        r0 = p - (m0 * z + c0)
        mad = float(np.median(np.abs(r0 - np.median(r0))))
        threshold = max(2.5 * mad / 0.6745, 1e-6)
    rng = np.random.default_rng(random_state)
    best_mask = np.ones(n, dtype=bool)
    best_count, best_sse = -1, np.inf
    for _ in range(n_iter):
        i, j = rng.choice(n, size=2, replace=False)
        if abs(z[j] - z[i]) < 1e-9:
            continue
        m = (p[j] - p[i]) / (z[j] - z[i])
        c = p[i] - m * z[i]
        resid = np.abs(p - (m * z + c))
        mask = resid <= threshold
        cnt = int(mask.sum())
        sse = float(np.sum(resid[mask] ** 2))
        if cnt > best_count or (cnt == best_count and sse < best_sse):
            best_mask, best_count, best_sse = mask, cnt, sse
    if best_count < 2:
        return np.ones(n, dtype=bool)
    return best_mask


class FormationPressureAnalyzer:
    """Fluid gradient regression, contact estimation (P10/P50/P90) and excess pressure from FPT data.

    Units are agnostic: gradients are expressed in `pressure_unit / depth_unit` and in-situ densities
    are derived accordingly (supports psi+ft, psi+m, bar+m, kPa+m, ...). TVDSS is positive downwards.

    Example:
        >>> fpa = FormationPressureAnalyzer(df, pressure_unit="psi", depth_unit="ft")
        >>> fpa.auto_classify_points(min_mobility=0.5)
        >>> fpa.fit_gradient("OIL"); fpa.fit_gradient("WATER")
        >>> contacts = fpa.estimate_contacts()
    """

    def __init__(
        self,
        df: pd.DataFrame,
        pressure_unit: Literal["psi", "bar", "kPa"] = "psi",
        depth_unit: Literal["ft", "m"] = "ft",
        tvdss_col: str = "TVDSS",
        pressure_col: str = "PRESSURE",
        fluid_col: str = "FLUID_TYPE",
        quality_col: str = "TEST_QUALITY",
        mobility_col: str = "MOBILITY",
        id_col: Optional[str] = None,
        gauge_uncertainty: float = 0.0,
        depth_uncertainty: float = 0.0,
    ):
        if pressure_unit not in PRESSURE_TO_PA:
            raise ValueError(f"Unsupported pressure unit '{pressure_unit}'")
        if depth_unit not in DEPTH_TO_M:
            raise ValueError(f"Unsupported depth unit '{depth_unit}'")
        for col in (tvdss_col, pressure_col):
            if col not in df.columns:
                raise ValueError(f"Column '{col}' not found in pressure data")
        self.pressure_unit = pressure_unit
        self.depth_unit = depth_unit
        self.tvdss_col = tvdss_col
        self.pressure_col = pressure_col
        self.fluid_col = fluid_col
        self.quality_col = quality_col
        self.mobility_col = mobility_col
        self.id_col = id_col
        self.gauge_uncertainty = max(float(gauge_uncertainty or 0.0), 0.0)
        self.depth_uncertainty = max(float(depth_uncertainty or 0.0), 0.0)

        self.df = df.copy()
        self.df[tvdss_col] = pd.to_numeric(self.df[tvdss_col], errors="coerce")
        self.df[pressure_col] = pd.to_numeric(self.df[pressure_col], errors="coerce")
        if fluid_col not in self.df.columns:
            self.df[fluid_col] = "UNASSIGNED"
        self.df[fluid_col] = self.df[fluid_col].map(_norm_fluid)
        if quality_col not in self.df.columns:
            self.df[quality_col] = "VALID"
        self.df[quality_col] = self.df[quality_col].map(_norm_quality)

        self.gradients: Dict[str, FluidGradientResult] = {}
        self.contacts: Dict[str, FluidContactResult] = {}
        self.warnings: List[str] = []

    # ------------------------------------------------------------------ helpers
    @property
    def gradient_unit(self) -> str:
        """Return the composite pressure gradient unit string (`'<pressure_unit>/<depth_unit>'`)."""
        return f"{self.pressure_unit}/{self.depth_unit}"

    def to_density(self, gradient: float) -> float:
        """Convert a gradient in `self.gradient_unit` to in-situ fluid density (`g/cc`).

        Args:
            gradient (float): Pressure gradient in `self.gradient_unit`.

        Returns:
            float: Fluid density in `g/cc`.
        """
        return gradient_to_density(gradient, self.pressure_unit, self.depth_unit)

    def from_density(self, density_gcc: float) -> float:
        """Convert an in-situ fluid density (`g/cc`) to a pressure gradient in `self.gradient_unit`.

        Args:
            density_gcc (float): Fluid density in `g/cc`.

        Returns:
            float: Pressure gradient in `self.gradient_unit`.
        """
        return density_to_gradient(density_gcc, self.pressure_unit, self.depth_unit)

    def _finite_mask(self) -> pd.Series:
        return self.df[self.tvdss_col].notna() & self.df[self.pressure_col].notna()

    def valid_mask(self, fluid_type: Optional[str] = None) -> pd.Series:
        """Return a boolean Series selecting rows with finite TVDSS/pressure and `TEST_QUALITY == 'VALID'`.

        Args:
            fluid_type (Optional[str]): Optional fluid phase (`'GAS'`, `'OIL'`, `'WATER'`) to filter by.

        Returns:
            pd.Series: Boolean mask indexed like `self.df`.
        """
        mask = self._finite_mask() & (self.df[self.quality_col] == "VALID")
        if fluid_type is not None:
            mask &= self.df[self.fluid_col] == fluid_type
        return mask

    def _ids(self, mask: pd.Series) -> List[Any]:
        if self.id_col and self.id_col in self.df.columns:
            return self.df.loc[mask, self.id_col].tolist()
        return self.df.index[mask].tolist()

    def _density_warnings(self, fluid_type: str, density: float) -> List[str]:
        lo, hi = FLUID_DENSITY_BOUNDS.get(fluid_type, (-np.inf, np.inf))
        if np.isfinite(density) and not (lo <= density <= hi):
            return [
                f"{fluid_type} density {density:.3f} g/cc outside typical range [{lo:.2f}, {hi:.2f}] g/cc"
            ]
        return []

    # ------------------------------------------------------- QC & classification
    def auto_classify_points(
        self,
        min_mobility: Optional[float] = None,
        ransac_residual_threshold: Optional[float] = None,
        assign_unassigned: bool = True,
        window: int = 2,
        allowed_fluids: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        """Flag tight / supercharged points and suggest fluid phases for UNASSIGNED points.

        * Points with mobility below `min_mobility` are flagged TIGHT.
        * Unassigned VALID points get a phase from the density of a local (+/- `window` neighbour)
          gradient: < 0.475 g/cc GAS, < 0.98 g/cc OIL, otherwise WATER.
        * When `ransac_residual_threshold` is given (pressure units; <= 0 => automatic 2.5 x MAD),
          points per phase lying *above* the RANSAC trend by more than the threshold are flagged
          SUPERCHARGED.
        """
        df = self.df
        if min_mobility is not None and self.mobility_col in df.columns:
            mob = pd.to_numeric(df[self.mobility_col], errors="coerce")
            tight = (
                (df[self.quality_col] == "VALID")
                & mob.notna()
                & (mob < float(min_mobility))
            )
            df.loc[tight, self.quality_col] = "TIGHT"

        allowed_set = (
            {f.upper() for f in allowed_fluids} if allowed_fluids else set(FLUID_PHASES)
        )
        has_gas = "GAS" in allowed_set
        has_oil = "OIL" in allowed_set
        has_water = "WATER" in allowed_set

        if assign_unassigned and len(allowed_set) > 0:
            cand = self.valid_mask() & (df[self.fluid_col] == "UNASSIGNED")
            valid_idx = df.index[self.valid_mask()]
            if cand.any() and len(valid_idx) >= 2:
                sub = df.loc[valid_idx].sort_values(self.tvdss_col)
                z_all = sub[self.tvdss_col].to_numpy(dtype=float)
                p_all = sub[self.pressure_col].to_numpy(dtype=float)
                order_idx = sub.index.to_list()
                for pos, idx in enumerate(order_idx):
                    if not cand.loc[idx]:
                        continue
                    lo, hi = max(0, pos - window), min(len(order_idx), pos + window + 1)
                    zz, pp = z_all[lo:hi], p_all[lo:hi]
                    if len(zz) < 2 or np.ptp(zz) < 1e-6:
                        continue
                    m, _, _, _ = _linear_fit_stats(zz, pp)
                    rho = self.to_density(m)
                    if not np.isfinite(rho) or rho <= 0 or rho > 1.6:
                        continue
                    if has_gas and has_oil and has_water:
                        if rho < _AUTO_GAS_OIL_DENSITY:
                            df.at[idx, self.fluid_col] = "GAS"
                        elif rho < _AUTO_OIL_WATER_DENSITY:
                            df.at[idx, self.fluid_col] = "OIL"
                        else:
                            df.at[idx, self.fluid_col] = "WATER"
                    elif has_oil and has_water:
                        if rho < _AUTO_OIL_WATER_DENSITY:
                            df.at[idx, self.fluid_col] = "OIL"
                        else:
                            df.at[idx, self.fluid_col] = "WATER"
                    elif has_gas and has_water:
                        if rho < _AUTO_OIL_WATER_DENSITY:
                            df.at[idx, self.fluid_col] = "GAS"
                        else:
                            df.at[idx, self.fluid_col] = "WATER"
                    elif has_gas and has_oil:
                        if rho < _AUTO_GAS_OIL_DENSITY:
                            df.at[idx, self.fluid_col] = "GAS"
                        else:
                            df.at[idx, self.fluid_col] = "OIL"
                    elif len(allowed_set) == 1:
                        df.at[idx, self.fluid_col] = next(iter(allowed_set))

        if ransac_residual_threshold is not None:
            thr = float(ransac_residual_threshold)
            for fl in FLUID_PHASES:
                if fl not in allowed_set:
                    continue
                m_fl = self.valid_mask(fl)
                if m_fl.sum() < 4:
                    continue
                idxs = df.index[m_fl]
                z = df.loc[idxs, self.tvdss_col].to_numpy(dtype=float)
                p = df.loc[idxs, self.pressure_col].to_numpy(dtype=float)
                inl = _ransac_inliers(z, p, threshold=thr if thr > 0 else None)
                if inl.sum() < 2:
                    continue
                m, c, _, _ = _linear_fit_stats(z[inl], p[inl])
                resid = p - (m * z + c)
                band = thr if thr > 0 else float(np.max(np.abs(resid[inl]))) + 1e-9
                sc = (~inl) & (resid > band)
                df.loc[idxs[sc], self.quality_col] = "SUPERCHARGED"
        return df

    def _measurement_var(
        self,
        slope: float,
        gauge_uncertainty: Optional[float] = None,
        depth_uncertainty: Optional[float] = None,
    ) -> float:
        """Combined pressure measurement variance sigma_P^2 + (m * sigma_z)^2."""
        sig_p = max(
            float(
                self.gauge_uncertainty
                if gauge_uncertainty is None
                else gauge_uncertainty
            ),
            0.0,
        )
        sig_z = max(
            float(
                self.depth_uncertainty
                if depth_uncertainty is None
                else depth_uncertainty
            ),
            0.0,
        )
        return sig_p**2 + (float(slope) * sig_z) ** 2

    # ------------------------------------------------------------ gradient fits
    def fit_gradient(
        self,
        fluid_type: FluidPhase,
        method: Literal["ols", "huber", "ransac"] = "ols",
        fixed_gradient: Optional[float] = None,
        gauge_uncertainty: Optional[float] = None,
        depth_uncertainty: Optional[float] = None,
    ) -> FluidGradientResult:
        """Fit P = m * TVDSS + c for one phase using only VALID points of that phase.

        With `fixed_gradient`, only the intercept is estimated (works with a single point).
        """
        fluid_type = _norm_fluid(fluid_type)
        if fluid_type == "UNASSIGNED":
            raise ValueError("fluid_type must be GAS, OIL or WATER")
        mask = self.valid_mask(fluid_type)
        z = self.df.loc[mask, self.tvdss_col].to_numpy(dtype=float)
        p = self.df.loc[mask, self.pressure_col].to_numpy(dtype=float)
        ids = self._ids(mask)
        n = len(z)
        if n == 0:
            raise ValueError(f"No VALID {fluid_type} points to fit")

        fit_warnings: List[str] = []
        if fixed_gradient is not None:
            m = float(fixed_gradient)
            cs = p - m * z
            c = float(np.mean(cs))
            meas_var = self._measurement_var(m, gauge_uncertainty, depth_uncertainty)
            var_c_emp = float(np.var(cs, ddof=1) / n) if n > 1 else 0.0
            var_c = max(var_c_emp, meas_var / n)
            cov = np.array([[0.0, 0.0], [0.0, var_c]])
            r2 = None
            used_method = "fixed_gradient"
            if n == 1 and var_c <= 0.0:
                fit_warnings.append(
                    f"{fluid_type}: single-point fixed gradient with zero gauge uncertainty — contact uncertainty is understated"
                )
        else:
            if n < 2 or np.ptp(z) < 1e-6:
                raise ValueError(
                    f"{fluid_type} needs >= 2 VALID points at distinct depths (or a fixed gradient)"
                )
            # Preliminary slope for depth-error projection
            m_init, _, _, _ = _linear_fit_stats(z, p)
            meas_var = self._measurement_var(
                m_init, gauge_uncertainty, depth_uncertainty
            )
            used_method = method
            if method == "huber" and n >= 3:
                m, c, cov, r2 = _huber_fit(z, p, min_residual_var=meas_var)
            elif method == "ransac" and n >= 4:
                inl = _ransac_inliers(z, p)
                m, c, cov, r2 = _linear_fit_stats(
                    z[inl], p[inl], min_residual_var=meas_var
                )
                ids = [i for i, keep in zip(ids, inl, strict=False) if keep]
                n = int(inl.sum())
            else:
                m, c, cov, r2 = _linear_fit_stats(z, p, min_residual_var=meas_var)
                used_method = (
                    "ols" if method == "ols" else f"ols ({method} needs more points)"
                )
            if n == 2 and meas_var <= 0.0:
                fit_warnings.append(
                    f"{fluid_type}: 2-point fit with zero gauge uncertainty — set gauge uncertainty for realistic P10–P90 spread"
                )

        density = self.to_density(m)
        res = FluidGradientResult(
            fluid_type=fluid_type,
            gradient=m,
            intercept=c,
            density_gcc=density,
            r_squared=r2,
            std_err_gradient=float(np.sqrt(max(cov[0, 0], 0.0))),
            std_err_intercept=float(np.sqrt(max(cov[1, 1], 0.0))),
            cov_matrix=np.asarray(cov, dtype=float),
            n_points=int(n),
            tvdss_range=(float(np.min(z)), float(np.max(z))),
            method=used_method,
            pressure_unit=self.pressure_unit,
            depth_unit=self.depth_unit,
            point_ids=ids,
            warnings=self._density_warnings(fluid_type, density) + fit_warnings,
        )
        self.gradients[fluid_type] = res
        return res

    def set_manual_gradient(
        self,
        fluid_type: FluidPhase,
        gradient: float,
        anchor_tvdss: float,
        anchor_pressure: float,
        std_err_gradient: float = 0.0,
        std_err_intercept: float = 0.0,
        gauge_uncertainty: Optional[float] = None,
        depth_uncertainty: Optional[float] = None,
    ) -> FluidGradientResult:
        """Define a synthetic / regional fluid line from one anchor point and a known gradient."""
        fluid_type = _norm_fluid(fluid_type)
        if fluid_type == "UNASSIGNED":
            raise ValueError("fluid_type must be GAS, OIL or WATER")
        m = float(gradient)
        z0, p0 = float(anchor_tvdss), float(anchor_pressure)
        c = p0 - m * z0
        var_m = float(std_err_gradient) ** 2
        anchor_var = float(std_err_intercept) ** 2
        if anchor_var <= 0.0:
            anchor_var = self._measurement_var(m, gauge_uncertainty, depth_uncertainty)
        var_c = var_m * z0**2 + anchor_var
        cov = np.array([[var_m, -z0 * var_m], [-z0 * var_m, var_c]])
        density = self.to_density(m)
        res = FluidGradientResult(
            fluid_type=fluid_type,
            gradient=m,
            intercept=c,
            density_gcc=density,
            r_squared=None,
            std_err_gradient=float(std_err_gradient),
            std_err_intercept=float(np.sqrt(var_c)),
            cov_matrix=cov,
            n_points=0,
            tvdss_range=(z0, z0),
            method="manual",
            pressure_unit=self.pressure_unit,
            depth_unit=self.depth_unit,
            warnings=self._density_warnings(fluid_type, density),
        )
        self.gradients[fluid_type] = res
        return res

    def fit_all(
        self,
        method: Literal["ols", "huber", "ransac"] = "ols",
        overrides: Optional[Dict[str, Dict[str, Any]]] = None,
        allowed_fluids: Optional[Sequence[str]] = None,
        gauge_uncertainty: Optional[float] = None,
        depth_uncertainty: Optional[float] = None,
    ) -> Dict[str, FluidGradientResult]:
        """Fit every phase that has data, applying per-phase overrides.

        `overrides[phase]` may contain `gradient` (fixed slope) and optionally `anchor_tvdss` +
        `anchor_pressure` (manual line) and `std_err_gradient`. A phase with an anchored override
        does not need any measured points.
        """
        overrides = {(_norm_fluid(k)): v for k, v in (overrides or {}).items() if v}
        self.gradients = {}
        allowed_set = (
            {f.upper() for f in allowed_fluids} if allowed_fluids else set(FLUID_PHASES)
        )
        for fl in FLUID_PHASES:
            if fl not in allowed_set:
                continue
            ov = overrides.get(fl) or {}
            grad = ov.get("gradient")
            try:
                if (
                    grad is not None
                    and ov.get("anchor_tvdss") is not None
                    and ov.get("anchor_pressure") is not None
                ):
                    self.set_manual_gradient(
                        fl,
                        float(grad),
                        float(ov["anchor_tvdss"]),
                        float(ov["anchor_pressure"]),
                        std_err_gradient=float(ov.get("std_err_gradient") or 0.0),
                        gauge_uncertainty=gauge_uncertainty,
                        depth_uncertainty=depth_uncertainty,
                    )
                elif self.valid_mask(fl).any():
                    self.fit_gradient(
                        fl,  # type: ignore[arg-type]
                        method=method,
                        fixed_gradient=float(grad) if grad is not None else None,
                        gauge_uncertainty=gauge_uncertainty,
                        depth_uncertainty=depth_uncertainty,
                    )
            except ValueError as exc:
                self.warnings.append(str(exc))
        return self.gradients

    # ------------------------------------------------------------------ contacts
    def solve_contact(
        self, upper: FluidGradientResult, lower: FluidGradientResult
    ) -> Tuple[float, float]:
        """Deterministic intersection (z_contact, P_contact). Raises InvalidFluidGradientError."""
        dm = lower.gradient - upper.gradient
        if abs(dm) < 1e-5 * max(1.0, abs(lower.gradient)):
            raise InvalidFluidGradientError(
                f"{upper.fluid_type} and {lower.fluid_type} gradients are parallel; no contact"
            )
        if dm <= 0:
            raise InvalidFluidGradientError(
                f"Inverted densities: {lower.fluid_type} ({lower.density_gcc:.3f} g/cc) is not denser "
                f"than {upper.fluid_type} ({upper.density_gcc:.3f} g/cc)"
            )
        z = (upper.intercept - lower.intercept) / dm
        return float(z), float(upper.gradient * z + upper.intercept)

    @staticmethod
    def _sample_params_antithetic(
        rng: np.random.Generator,
        mean: Sequence[float],
        cov: np.ndarray,
        n_simulations: int,
    ) -> np.ndarray:
        """Antithetic bivariate normal draws for low-variance P10/P50/P90 contact estimation."""
        mean_arr = np.asarray(mean, dtype=float)
        cov_arr = np.asarray(cov, dtype=float)
        if not np.any(cov_arr):
            return np.broadcast_to(mean_arr, (n_simulations, 2)).copy()
        sym = 0.5 * (cov_arr + cov_arr.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals = np.maximum(eigvals, 0.0)
        transform = eigvecs @ np.diag(np.sqrt(eigvals))
        half = (n_simulations + 1) // 2
        z_half = rng.standard_normal((half, 2))
        z = np.vstack([z_half, -z_half])[:n_simulations]
        return mean_arr + z @ transform.T

    def estimate_contacts(
        self,
        n_simulations: int = 2000,
        random_state: int = 42,
        allowed_fluids: Optional[Sequence[str]] = None,
    ) -> Dict[str, FluidContactResult]:
        """Estimate GOC (gas-oil) and FWL (oil-water or gas-water; Pc = 0) with P10/P50/P90
        depth uncertainty from Monte Carlo sampling of the fit covariances.

        Note: Intersections with the WATER gradient yield ``FWL`` (Free Water Level), not
        necessarily the log-observed OWC or GWC.
        """
        self.contacts = {}
        rng = np.random.default_rng(random_state)
        allowed_set = (
            {f.upper() for f in allowed_fluids} if allowed_fluids else set(FLUID_PHASES)
        )
        have = set(self.gradients.keys()) & allowed_set
        for c_type, pair, up_fl, lo_fl in CONTACT_PAIRS:
            if up_fl not in have or lo_fl not in have:
                continue
            if pair == "GAS_WATER" and "OIL" in have:
                continue
            up, lo = self.gradients[up_fl], self.gradients[lo_fl]
            try:
                z_det, p_det = self.solve_contact(up, lo)
            except InvalidFluidGradientError as exc:
                self.warnings.append(f"{c_type} ({pair}): {exc}")
                continue

            # Delta-method standard deviation of z = (c1 - c2) / (m2 - m1)
            dm = lo.gradient - up.gradient
            grad_vec = np.array(
                [z_det / dm, 1.0 / dm, -z_det / dm, -1.0 / dm]
            )  # d z / d(m1, c1, m2, c2)
            big_cov = np.zeros((4, 4))
            big_cov[:2, :2] = up.cov_matrix
            big_cov[2:, 2:] = lo.cov_matrix
            std_z = float(np.sqrt(max(grad_vec @ big_cov @ grad_vec, 0.0)))

            p10 = p50 = p90 = z_det
            n_ok = 0
            if n_simulations > 0 and (np.any(up.cov_matrix) or np.any(lo.cov_matrix)):
                th1 = self._sample_params_antithetic(
                    rng, [up.gradient, up.intercept], up.cov_matrix, int(n_simulations)
                )
                th2 = self._sample_params_antithetic(
                    rng, [lo.gradient, lo.intercept], lo.cov_matrix, int(n_simulations)
                )
                dms = th2[:, 0] - th1[:, 0]
                ok = dms > 1e-9
                zs = (th1[ok, 1] - th2[ok, 1]) / dms[ok]
                zs = zs[np.isfinite(zs)]
                n_ok = int(len(zs))
                if n_ok >= 10:
                    p10, p50, p90 = (float(v) for v in np.percentile(zs, [10, 50, 90]))

            warnings: List[str] = []
            if n_simulations > 0 and 0 < n_ok < 0.9 * n_simulations:
                warnings.append(
                    f"{n_simulations - n_ok} of {n_simulations} simulations had non-intersecting / inverted gradients"
                )

            # Bracketed vs extrapolated geometry diagnostics
            _u_min, u_max = float(up.tvdss_range[0]), float(up.tvdss_range[1])
            l_min, _l_max = float(lo.tvdss_range[0]), float(lo.tvdss_range[1])
            tol = 1e-3
            station_gap: Optional[float] = None
            water_above_fwl: Optional[float] = None
            buoyancy_at_wut: Optional[float] = None
            hc_below_fwl: Optional[float] = None

            if up.n_points > 0 and lo.n_points > 0:
                station_gap = float(l_min - u_max)
                is_bracketed = bool((u_max - tol) <= z_det <= (l_min + tol))
                is_extrapolated = not is_bracketed
                extrapolation_distance = (
                    0.0
                    if is_bracketed
                    else float(max(u_max - z_det, z_det - l_min, 0.0))
                )
                if c_type == "FWL":
                    if l_min < z_det - tol:
                        water_above_fwl = float(z_det - l_min)
                        buoyancy_at_wut = float(dm * water_above_fwl)
                        warnings.append(
                            f"WATER station(s) observed {water_above_fwl:.1f} {self.depth_unit} above FWL "
                            f"(shallowest {l_min:.1f} vs FWL {z_det:.1f} {self.depth_unit}; "
                            f"~{buoyancy_at_wut:.1f} {self.pressure_unit} buoyancy) — "
                            f"consistent with high capillary entry pressure in poor sand (OWC > FWL) or separate compartment"
                        )
                    if u_max > z_det + tol:
                        hc_below_fwl = float(u_max - z_det)
                        warnings.append(
                            f"{up_fl} station(s) observed {hc_below_fwl:.1f} {self.depth_unit} below FWL "
                            f"(deepest {u_max:.1f} vs FWL {z_det:.1f} {self.depth_unit}) — "
                            f"check supercharging, compartmentalization, tilted FWL, or TVD datum"
                        )
            else:
                # At least one gradient is a manual/anchored line with 0 measured points
                is_bracketed = False
                is_extrapolated = True
                dists: List[float] = []
                if up.n_points > 0:
                    dists.append(abs(z_det - u_max))
                if lo.n_points > 0:
                    dists.append(abs(l_min - z_det))
                extrapolation_distance = float(max(dists)) if dists else 0.0
                if c_type == "FWL":
                    if lo.n_points > 0 and l_min < z_det - tol:
                        water_above_fwl = float(z_det - l_min)
                        buoyancy_at_wut = float(dm * water_above_fwl)
                        warnings.append(
                            f"WATER station(s) observed {water_above_fwl:.1f} {self.depth_unit} above FWL "
                            f"(~{buoyancy_at_wut:.1f} {self.pressure_unit} buoyancy)"
                        )
                    if up.n_points > 0 and u_max > z_det + tol:
                        hc_below_fwl = float(u_max - z_det)
                        warnings.append(
                            f"{up_fl} station(s) observed {hc_below_fwl:.1f} {self.depth_unit} below FWL"
                        )

            self.contacts[c_type] = FluidContactResult(
                contact_type=c_type,
                tvdss_p50=p50,
                tvdss_p10=p10,
                tvdss_p90=p90,
                pressure_at_contact=p_det,
                upper_fluid=up,
                lower_fluid=lo,
                tvdss_deterministic=z_det,
                std_tvdss=std_z,
                n_valid_simulations=n_ok,
                fluid_pair=pair,
                is_bracketed=is_bracketed,
                is_extrapolated=is_extrapolated,
                extrapolation_distance=extrapolation_distance,
                station_gap=station_gap,
                water_above_fwl=water_above_fwl,
                buoyancy_pressure_at_shallowest_water=buoyancy_at_wut,
                hc_below_fwl=hc_below_fwl,
                warnings=warnings,
            )

        if "GOC" in self.contacts and "FWL" in self.contacts:
            if self.contacts["GOC"].tvdss_p50 > self.contacts["FWL"].tvdss_p50:
                self.warnings.append(
                    "GOC is deeper than FWL: check fluid assignments / compartments"
                )
        return self.contacts

    def calculate_fit_residuals(self) -> pd.Series:
        """Per-point pressure residual P_measured - P_fitted(TVDSS) for points whose phase has a fit.

        Points with non-positive pressure (``P <= 0``, no formation pressure acquired)
        return ``NaN`` rather than a spurious negative residual.
        """
        out = pd.Series(np.nan, index=self.df.index, dtype=float)
        z = self.df[self.tvdss_col]
        p = self.df[self.pressure_col]
        fl_col = self.df[self.fluid_col]
        for fl, g in self.gradients.items():
            m = (fl_col == fl) & z.notna() & p.notna() & (p > 0)
            if m.any():
                out.loc[m] = p.loc[m] - g.pressure_at(z.loc[m])
        return out

    # ---------------------------------------------------------- excess pressure
    def reference_line(
        self,
        ref_water_gradient: Optional[float] = None,
        datum_tvdss: Optional[float] = None,
        datum_pressure: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        """Resolve (m_ref, z_datum, P_datum) for the hydrostatic reference used for excess pressure.

        Defaults to the fitted WATER line (else 1.0 g/cc) anchored at the shallowest valid point.
        """
        water = self.gradients.get("WATER")
        m_ref = (
            float(ref_water_gradient)
            if ref_water_gradient is not None
            else (water.gradient if water is not None else self.from_density(1.0))
        )
        if datum_tvdss is not None and datum_pressure is not None:
            return m_ref, float(datum_tvdss), float(datum_pressure)
        if water is not None:
            z0 = (
                float(datum_tvdss)
                if datum_tvdss is not None
                else float(np.mean(water.tvdss_range))
            )
            return m_ref, z0, float(water.pressure_at(z0))
        fin = self.valid_mask() & (self.df[self.pressure_col] > 0)
        if not fin.any():
            fin = self._finite_mask() & (self.df[self.pressure_col] > 0)
        if not fin.any():
            fin = self._finite_mask()
        if not fin.any():
            return m_ref, 0.0, 0.0
        sub = self.df.loc[fin].sort_values(self.tvdss_col)
        return (
            m_ref,
            float(sub[self.tvdss_col].iloc[0]),
            float(sub[self.pressure_col].iloc[0]),
        )

    def calculate_excess_pressure(
        self,
        ref_water_gradient: Optional[float] = None,
        datum_tvdss: Optional[float] = None,
        datum_pressure: Optional[float] = None,
    ) -> pd.Series:
        """Calculate excess pressure, $P_{excess}(z)=P_{measured}(z)-[P_{datum}+m_{ref}(z-z_{datum})]$.

        Non-positive measured pressures (``P <= 0``, e.g. tight/dry pretests where no
        formation pressure was acquired) return ``NaN`` so they do not masquerade as
        large negative underpressures.
        """
        m_ref, z0, p0 = self.reference_line(
            ref_water_gradient, datum_tvdss, datum_pressure
        )
        z = self.df[self.tvdss_col]
        p = self.df[self.pressure_col]
        excess = p - (p0 + m_ref * (z - z0))
        return excess.where(p > 0)

    def trend_lines(
        self, z_min: Optional[float] = None, z_max: Optional[float] = None
    ) -> Dict[str, List[Tuple[float, float]]]:
        """Pre-sampled (pressure, tvdss) end-points of each gradient line over [z_min, z_max]."""
        fin = self._finite_mask()
        zs = self.df.loc[fin, self.tvdss_col]
        lo = (
            float(z_min) if z_min is not None else (float(zs.min()) if len(zs) else 0.0)
        )
        hi = (
            float(z_max) if z_max is not None else (float(zs.max()) if len(zs) else 1.0)
        )
        out: Dict[str, List[Tuple[float, float]]] = {}
        for fl, g in self.gradients.items():
            out[fl] = [(float(g.pressure_at(lo)), lo), (float(g.pressure_at(hi)), hi)]
        return out
