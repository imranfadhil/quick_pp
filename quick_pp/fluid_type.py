"""Formation Pressure Testing (FPT), Fluid Gradient Regression, Contact Estimation, and Gas Composition Analysis.

This module provides petrophysical fluid typing and formation pressure analysis workflows:
- Linear, Huber-IRLS, RANSAC, fixed-slope, and manual fluid gradient fitting (`FormationPressureAnalyzer`, `FluidGradientResult`)
- Free-Fluid Level / Fluid Contact (`GOC`, `OWC`/`FWL`, `GWC`) intersection with Monte Carlo P10/P50/P90 uncertainty (`FluidContactResult`)
- Excess pressure profile calculation relative to an aquifer baseline (`FormationPressureAnalyzer.compute_excess_pressure`)
- Unit-agnostic gradient/density conversion (`gradient_to_density`, `density_to_gradient`)
- Haworth (1985) mud-gas composition ratios (`gas_composition_analysis`) and physical fluid segregation (`fix_fluid_segregation`)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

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
        is in MPa absolute, densities are in g/cc, and hydrogen indices and
        Z_FACTOR are dimensionless.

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
    rho_g_app = 1.335 * rho_g - 0.188
    w_h_g = (4.0 - gas_gravity) / (15.0 + 3.0 * gas_gravity)
    methane_hydrogen_factor = 9.0 * (4.0 - 0.554) / (15.0 + 3.0 * 0.554)
    # Normalize the stated stoichiometric relation to its methane HI/rho benchmark.
    hi_g = 9.0 * rho_g * w_h_g * (2.25 / methane_hydrogen_factor)

    rho_o0 = 141.5 / (oil_api + 131.5)
    rs_max = (
        2.03
        * gas_gravity
        * (pressure_mpa * np.exp(4.12 / rho_o0 - 0.0091 * temp_c)) ** 1.205
    )
    rs_eff = np.minimum(gor, rs_max)
    bo_base = 2.495 * rs_eff * np.sqrt(gas_gravity / rho_o0) + temp_c + 17.8
    if np.any(np.isfinite(bo_base) & (bo_base <= 0)):
        raise ValueError(
            "Oil temperature and GOR produce an invalid formation volume factor."
        )
    bo = 0.972 + 0.00038 * bo_base**1.175
    rho_o_g = (rho_o0 + 0.0012 * gas_gravity * rs_eff) / bo
    rho_o_p = (
        rho_o_g
        + (0.00277 * pressure_mpa - 1.71e-7 * pressure_mpa**3) * (rho_o_g - 1.15) ** 2
        + 3.49e-4 * pressure_mpa
    )
    if gor == 0:
        rho_o = rho_o_p / (0.972 + 3.81e-4 * (temp_c + 17.78) ** 1.175)
    else:
        rho_o = rho_o_p
    rho_o_app = 1.190 * rho_o - 0.188
    w_h_o = 0.15 + 0.20 * (0.9 - rho_o) ** 2
    hi_o = np.clip(9.0 * rho_o * w_h_o, 0.0, 1.05)

    return {
        "TEMP_FL": np.asarray(temp_c),
        "PRES_FL": np.asarray(pressure_mpa),
        "RHO_W": np.asarray(rho_w),
        "RHO_O": np.asarray(rho_o),
        "RHO_G": np.asarray(rho_g),
        "RHO_O_APP": np.asarray(rho_o_app),
        "RHO_G_APP": np.asarray(rho_g_app),
        "HI_W": np.asarray(hi_w),
        "HI_O": np.asarray(hi_o),
        "HI_G": np.asarray(hi_g),
        "Z_FACTOR": np.asarray(z_factor),
    }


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


def gas_composition_analysis(c1, c2, c3, ic4, nc4, ic5, nc5):
    """Analyze hydrocarbon type based on gas composition (Haworth 1985).

    Hydrocarbon type flag (HC_TYPE_FLAG) is classified into 6 categories:
    0: Non Representative Sample
    1: Non Productive Dry Gas
    2: Potentially Productive Gas
    3: Potentially Productive High GOR Oil
    4: Potentially Productive Condensate
    5: Potentially Productive Oil

    Gas quality flag (GQ_FLAG) is classified into 2 categories:
    0: Not within the range of 0.8 to 1.2
    1: Within the range of 0.8 to 1.2

    Args:
        c1 (array-like): Concentration of methane in ppm.
        c2 (array-like): Concentration of ethane in ppm.
        c3 (array-like): Concentration of propane in ppm.
        ic4 (array-like): Concentration of isobutane in ppm.
        nc4 (array-like): Concentration of normal butane in ppm.
        ic5 (array-like): Concentration of isopentane in ppm.
        nc5 (array-like): Concentration of normal pentane in ppm.

    Returns:
        pd.DataFrame: Gas composition analysis.
    """
    logger.debug("Performing gas composition analysis using Haworth 1985 method")
    total = c1 + c2 + c3 + ic4 + nc4 + ic5 + nc5

    # Gas Quality Ratio and flag
    gqr = total / (c1 + 2 * c2 + 3 * c3 + 4 * (ic4 + nc4) + 5 * (ic5 + nc5))
    gq_flag = np.where((gqr > 0.8) & (gqr < 1.2), 1, 0)
    logger.debug(f"Gas quality ratio range: {np.min(gqr):.3f} - {np.max(gqr):.3f}")

    # Wetness ratio
    wh = (c2 + c3 + ic4 + nc4 + ic5 + nc5) / total * 100
    # Balance ration
    bal = (c1 + c2) / (c3 + ic4 + nc4 + ic5 + nc5)
    # Character ratio
    ch = (ic4 + nc4 + ic5 + nc5) / c3

    hc_type_dict = {
        0: "Non Representative Sample",
        1: "Non Productive Dry Gas",
        2: "Potentially Productive Gas",
        3: "Potentially Productive High GOR Oil",
        4: "Potentially Productive Condensate",
        5: "Potentially Productive Oil",
    }
    hc_type = np.zeros(1 if isinstance(c1, int) else len(c1))
    hc_type = np.where((wh < 5) & (bal > 100), 1, hc_type)
    hc_type = np.where((wh > 5) & (wh < 17.5) & (wh < bal) & (bal < 100), 2, hc_type)
    hc_type = np.where((wh > 5) & (wh < 17.5) & (wh > bal) & (ch > 0.5), 3, hc_type)
    hc_type = np.where((wh > 5) & (wh < 17.5) & (wh > bal) & (ch < 0.5), 4, hc_type)
    hc_type = np.where((wh > 17.5) & (wh < 40) & (wh > bal), 5, hc_type)

    result_df = pd.DataFrame(
        {
            "Gas Quality Ratio": gqr,
            "GQ_FLAG": gq_flag,
            "Wetness Ratio": wh,
            "Balance Ratio": bal,
            "Character Ratio": ch,
            "Hydrocarbon Type": [hc_type_dict[x] for x in hc_type],
            "HC_TYPE_FLAG": hc_type,
        }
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
    ic5_col: Optional[str] = "IC5",
    nc5_col: Optional[str] = "NC5",
    cutoff_sw_col: Optional[str] = None,
    cutoff_phi_col: Optional[str] = None,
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
        allow_unconfirmed (bool): Cater for unconfirmed fluid types in ambiguous transition buffers. Defaults to True.
        enforce_segregation (bool): Enforce gas above oil physically. Defaults to True.
        sw_col (str): Column name for water saturation. Defaults to 'SWT'.
        phit_col (str): Column name for total porosity. Defaults to 'PHIT'.
        vsh_col (str, optional): Column name for shale volume. Defaults to 'VSHALE'.
        nphi_col (str, optional): Column name for neutron porosity. Defaults to 'NPHI'.
        rhob_col (str, optional): Column name for bulk density. Defaults to 'RHOB'.
        dtc_col (str, optional): Column name for compressional sonic slowness. Defaults to 'DTC'.
        dts_col (str, optional): Column name for shear sonic slowness. Defaults to 'DTS'.
        c1_col..nc5_col (str, optional): Column names for mud gas chromatograph components.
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
        rho_fl = 1.0
        phid = (float(rho_ma) - rhob) / (float(rho_ma) - rho_fl)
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
        gas_cols = [c1_col, c2_col, c3_col, ic4_col, nc4_col, ic5_col, nc5_col]
        missing_cols = [
            c
            for c in gas_cols
            if c is None
            or c not in out.columns
            or not pd.to_numeric(out[c], errors="coerce").notna().any()
        ]
        if missing_cols:
            raise ValueError(
                f"Mud gas fluid typing requires valid gas chromatography logs (C1-C5), "
                f"but required curves are missing or empty: {', '.join(str(c) for c in missing_cols)}."
            )
        try:
            g_res = gas_composition_analysis(
                out[c1_col],
                out[c2_col],
                out[c3_col],
                out[ic4_col],
                out[nc4_col],
                out[ic5_col],
                out[nc5_col],
            )
            hc_flag_type = g_res["HC_TYPE_FLAG"]
            is_gas = is_hc & (hc_flag_type.isin([1, 2]))
            if allow_unconfirmed:
                is_oil = is_hc & (hc_flag_type.isin([4, 5]))
                is_unc = is_hc & (
                    hc_flag_type.isin([0, 3]) | ~hc_flag_type.isin([1, 2, 4, 5])
                )
            else:
                is_oil = is_hc & ~is_gas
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

# Contact label for each (upper, lower) fluid pair
CONTACT_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("GOC", "GAS", "OIL"),
    ("OWC", "OIL", "WATER"),
    ("GWC", "GAS", "WATER"),
)


class InvalidFluidGradientError(ValueError):
    """Raised when fluid gradients cannot yield a physically valid contact
    (parallel lines or inverted densities, i.e. lower fluid lighter than upper fluid)."""


def gradient_to_density(
    gradient: float, pressure_unit: str = "psi", depth_unit: str = "ft"
) -> float:
    """Convert a pressure gradient (`pressure_unit / depth_unit`) to in-situ fluid density (`g/cc`).

    Equivalent to: `psi/ft / 0.433527`, `psi/m / 1.42233`, `bar/m / 0.0980665`, `kPa/m / 9.80665`.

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
    """Linear fluid gradient P = gradient * TVDSS + intercept for one fluid phase."""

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
        """Evaluate fluid pressure `P = gradient * TVDSS + intercept` at one or more TVDSS depths.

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
    """Free-fluid level / contact from the intersection of two fluid gradient lines."""

    contact_type: str  # GOC | OWC | GWC
    tvdss_p50: float  # Deterministic / median contact TVDSS
    tvdss_p10: float  # Shallow bound (10th percentile)
    tvdss_p90: float  # Deep bound (90th percentile)
    pressure_at_contact: float
    upper_fluid: FluidGradientResult
    lower_fluid: FluidGradientResult
    tvdss_deterministic: float = float("nan")
    std_tvdss: float = 0.0  # Delta-method standard deviation of contact depth
    n_valid_simulations: int = 0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the fluid contact result into a JSON-safe dictionary.

        Returns:
            Dict[str, Any]: Dictionary containing P10/P50/P90 contact TVDSS, contact pressure, and fluid densities.
        """

        def _f(v: Any) -> Optional[float]:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                return None
            return fv if np.isfinite(fv) else None

        return {
            "contact_type": self.contact_type,
            "label": "OWC / FWL" if self.contact_type == "OWC" else self.contact_type,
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
            "warnings": list(self.warnings),
        }


def _linear_fit_stats(
    z: np.ndarray, p: np.ndarray, w: Optional[np.ndarray] = None
) -> Tuple[float, float, np.ndarray, Optional[float]]:
    """(Weighted) least-squares fit of p = m*z + c returning (m, c, cov, r2)."""
    n = len(z)
    if w is None:
        w = np.ones(n, dtype=float)
    X = np.column_stack([z, np.ones(n)])
    W = np.diag(w)
    XtWX = X.T @ W @ X
    beta = np.linalg.solve(XtWX, X.T @ W @ p)
    m, c = float(beta[0]), float(beta[1])
    resid = p - (m * z + c)
    if n > 2:
        dof = max(float(np.sum(w)) - 2.0, 1.0)
        s2 = float(np.sum(w * resid**2)) / dof
        cov = s2 * np.linalg.inv(XtWX)
    else:
        cov = np.zeros((2, 2), dtype=float)
    ss_tot = float(np.sum(w * (p - np.average(p, weights=w)) ** 2))
    r2 = 1.0 - float(np.sum(w * resid**2)) / ss_tot if ss_tot > 1e-12 else None
    return m, c, cov, r2


def _huber_fit(
    z: np.ndarray, p: np.ndarray, k: float = 1.345, max_iter: int = 50
) -> Tuple[float, float, np.ndarray, Optional[float]]:
    """Huber robust regression via iteratively re-weighted least squares (IRLS)."""
    w = np.ones(len(z), dtype=float)
    m, c, cov, r2 = _linear_fit_stats(z, p, w)
    for _ in range(max_iter):
        resid = p - (m * z + c)
        mad = float(np.median(np.abs(resid - np.median(resid))))
        scale = mad / 0.6745 if mad > 1e-12 else 1e-12
        u = np.abs(resid) / scale
        w_new = np.where(u <= k, 1.0, k / np.maximum(u, 1e-12))
        m_new, c_new, cov, r2 = _linear_fit_stats(z, p, w_new)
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

    # ------------------------------------------------------------ gradient fits
    def fit_gradient(
        self,
        fluid_type: FluidPhase,
        method: Literal["ols", "huber", "ransac"] = "ols",
        fixed_gradient: Optional[float] = None,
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

        if fixed_gradient is not None:
            m = float(fixed_gradient)
            cs = p - m * z
            c = float(np.mean(cs))
            var_c = float(np.var(cs, ddof=1) / n) if n > 1 else 0.0
            cov = np.array([[0.0, 0.0], [0.0, var_c]])
            r2 = None
            used_method = "fixed_gradient"
        else:
            if n < 2 or np.ptp(z) < 1e-6:
                raise ValueError(
                    f"{fluid_type} needs >= 2 VALID points at distinct depths (or a fixed gradient)"
                )
            used_method = method
            if method == "huber" and n >= 3:
                m, c, cov, r2 = _huber_fit(z, p)
            elif method == "ransac" and n >= 4:
                inl = _ransac_inliers(z, p)
                m, c, cov, r2 = _linear_fit_stats(z[inl], p[inl])
                ids = [i for i, keep in zip(ids, inl, strict=False) if keep]
                n = int(inl.sum())
            else:
                m, c, cov, r2 = _linear_fit_stats(z, p)
                used_method = (
                    "ols" if method == "ols" else f"ols ({method} needs more points)"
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
            warnings=self._density_warnings(fluid_type, density),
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
    ) -> FluidGradientResult:
        """Define a synthetic / regional fluid line from one anchor point and a known gradient."""
        fluid_type = _norm_fluid(fluid_type)
        if fluid_type == "UNASSIGNED":
            raise ValueError("fluid_type must be GAS, OIL or WATER")
        m = float(gradient)
        z0, p0 = float(anchor_tvdss), float(anchor_pressure)
        c = p0 - m * z0
        var_m = float(std_err_gradient) ** 2
        var_c = var_m * z0**2 + float(std_err_intercept) ** 2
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
                    )
                elif self.valid_mask(fl).any():
                    self.fit_gradient(
                        fl,  # type: ignore[arg-type]
                        method=method,
                        fixed_gradient=float(grad) if grad is not None else None,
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

    def estimate_contacts(
        self,
        n_simulations: int = 2000,
        random_state: int = 42,
        allowed_fluids: Optional[Sequence[str]] = None,
    ) -> Dict[str, FluidContactResult]:
        """GOC (gas-oil), OWC / FWL (oil-water) or GWC (gas-water; only without oil) with
        P10 / P50 / P90 depth uncertainty from Monte Carlo sampling of the fit covariances."""
        self.contacts = {}
        rng = np.random.default_rng(random_state)
        allowed_set = (
            {f.upper() for f in allowed_fluids} if allowed_fluids else set(FLUID_PHASES)
        )
        have = set(self.gradients.keys()) & allowed_set
        for label, up_fl, lo_fl in CONTACT_PAIRS:
            if up_fl not in have or lo_fl not in have:
                continue
            if label == "GWC" and "OIL" in have:
                continue
            up, lo = self.gradients[up_fl], self.gradients[lo_fl]
            try:
                z_det, p_det = self.solve_contact(up, lo)
            except InvalidFluidGradientError as exc:
                self.warnings.append(f"{label}: {exc}")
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
                th1 = rng.multivariate_normal(
                    [up.gradient, up.intercept],
                    up.cov_matrix,
                    size=int(n_simulations),
                    check_valid="ignore",
                )
                th2 = rng.multivariate_normal(
                    [lo.gradient, lo.intercept],
                    lo.cov_matrix,
                    size=int(n_simulations),
                    check_valid="ignore",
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
            self.contacts[label] = FluidContactResult(
                contact_type=label,
                tvdss_p50=p50,
                tvdss_p10=p10,
                tvdss_p90=p90,
                pressure_at_contact=p_det,
                upper_fluid=up,
                lower_fluid=lo,
                tvdss_deterministic=z_det,
                std_tvdss=std_z,
                n_valid_simulations=n_ok,
                warnings=warnings,
            )

        if "GOC" in self.contacts and "OWC" in self.contacts:
            if self.contacts["GOC"].tvdss_p50 > self.contacts["OWC"].tvdss_p50:
                self.warnings.append(
                    "GOC is deeper than OWC: check fluid assignments / compartments"
                )
        return self.contacts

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
        fin = self.valid_mask()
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
        """P_excess(z) = P_measured(z) - [P_datum + m_ref * (z - z_datum)]."""
        m_ref, z0, p0 = self.reference_line(
            ref_water_gradient, datum_tvdss, datum_pressure
        )
        z = self.df[self.tvdss_col]
        return self.df[self.pressure_col] - (p0 + m_ref * (z - z0))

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
