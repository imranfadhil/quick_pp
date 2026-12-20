import collections.abc
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from quick_pp import logger
from quick_pp.rock_type import estimate_vsh_gr


def extrapolate_rhob(rhob, tvd, a, b):
    """Extrapolate density log to the surface using a power law model.
    TODO: Revisit

    Args:
        rhob (np.ndarray or float): Bulk density log [g/cm³].
        tvd (np.ndarray or float): True vertical depth [m].
        a (float): The scaling factor for the power law model.
        b (float): The exponent for the power law model.

    Returns:
        np.ndarray: The extrapolated density log, concatenated with the original [g/cm³].

    Assumptions:
        - Power-law compaction extrapolation from shallowest logged depth to
          surface/mudline using bulk density in ``g/cm³`` and TVD below ground
          or mudline (``m``).
        - Assumes normally compacted clastic overburden without shallow salt
          or heavy igneous intrusions.

    References:
        Traugott, M. (1997). Pore/Fracture Pressure Determinations in Deep
        Water. Deepwater Technology Supplement to World Oil, 68-70.
    """
    logger.debug(f"Extrapolating density log with parameters: a={a}, b={b}")
    rhob_extrapolated = 1.8 + a * tvd**b
    logger.debug(
        f"Extrapolated density range: {np.min(rhob_extrapolated):.3f} - {np.max(rhob_extrapolated):.3f} g/cm³"
    )
    return np.append(rhob_extrapolated, rhob)


def estimate_gardner_density(vp, alpha=0.31, beta=0.25):
    """
    Estimate density from vp using Gardner's relation.

    Args:
        vp (np.ndarray or float): P-wave velocity [m/s].
        alpha (float, optional): Gardner's coefficient. Defaults to 0.31.
        beta (float, optional): Gardner's exponent. Defaults to 0.25.

    Returns:
        np.ndarray or float: Estimated density [g/cm³].

    Assumptions:
        - Empirical P-wave velocity–bulk density relation for brine-saturated
          sedimentary rocks (``vp`` in ``m/s``, output ``rhob`` in ``g/cm³``).
        - Default constants break down in evaporites, coals, and gas-bearing
          formations where low bulk density depresses velocity non-linearly.

    References:
        Gardner, G.H.F., Gardner, L.W., and Gregory, A.R. (1974). Formation
        Velocity and Density — The Diagnostic Basics for Stratigraphic Traps.
        Geophysics, 39(6), 770-780.
    """
    logger.debug(
        f"Estimating density using Gardner's relation with alpha={alpha}, beta={beta}"
    )
    density = alpha * vp**beta
    logger.debug(
        f"Estimated density range: {np.min(density):.3f} - {np.max(density):.3f} g/cm³"
    )
    return density


def estimate_compressional_velocity(density, alpha=0.31, beta=0.25):
    """Estimate compressional wave velocity from density using the empirical relation by Gardner et al. 1974.

    Args:
        density (np.ndarray or float): Bulk density [g/cm³].
        alpha (float, optional): Gardner's coefficient. Defaults to 0.31.
        beta (float, optional): Gardner's exponent. Defaults to 0.25.

    Returns:
        np.ndarray or float: Estimated P-wave velocity [m/s].

    Assumptions:
        - Algebraic inverse of Gardner et al. (1974) for brine-saturated
          sedimentary rocks (``rhob`` in ``g/cm³``, output ``vp`` in ``m/s``).
        - Invalid for evaporites, coals, or hydrocarbon-bearing zones without
          fluid substitution.

    References:
        Gardner, G.H.F., Gardner, L.W., and Gregory, A.R. (1974). Formation
        Velocity and Density — The Diagnostic Basics for Stratigraphic Traps.
        Geophysics, 39(6), 770-780.
    """
    logger.debug(
        f"Estimating compressional velocity using Gardner's relation with alpha={alpha}, beta={beta}"
    )
    vp = (density / alpha) ** (1 / beta)
    logger.debug(
        f"Estimated P-wave velocity range: {np.min(vp):.1f} - {np.max(vp):.1f} m/s"
    )
    return vp


def estimate_shear_velocity(vp):
    """Estimate shear wave velocity from P-wave velocity using the empirical relation by Castagna et al. 1985.

    Args:
        vp (np.ndarray or float): P-wave velocity [m/s].

    Returns:
        np.ndarray or float: Estimated S-wave velocity [m/s].

    Assumptions:
        - Empirical mudrock line (``vs = a * vp + b``) calibrated for
          water-saturated clastic silicate rocks (``vp``, ``vs`` in ``m/s``).
        - Not valid for gas-saturated reservoirs (fluid substitution required)
          or pure carbonates/evaporites without lithology-specific coefficients.

    References:
        Castagna, J.P., Batzle, M.L., and Eastwood, R.L. (1985). Relationships
        Between Compressional-Wave and Shear-Wave Velocities in Clastic
        Silicate Rocks. Geophysics, 50(4), 571-581.
    """
    logger.debug("Estimating shear wave velocity using Castagna et al. 1985 relation")
    vs = 0.8043 * vp - 855.9
    logger.debug(
        f"Estimated S-wave velocity range: {np.min(vs):.1f} - {np.max(vs):.1f} m/s"
    )
    return vs


def estimate_hydrostatic_pressure(tvd, rhob_water=1.0, g=9.81):
    """Estimate hydrostatic pressure of a water column.

    $P=\\rho_w g\\,\\mathrm{TVD}$, with $\\rho_w$ converted from g/cm$^3$ to kg/m$^3$ and the
    result converted from Pa to MPa.

    Args:
        tvd (np.ndarray or float): True vertical depth below the water-column datum [m].
        rhob_water (float, optional): Water density [g/cm³]. Defaults to 1.0.
        g (float, optional): Acceleration due to gravity [m/s²]. Defaults to 9.81.

    Returns:
        np.ndarray or float: Hydrostatic pressure [MPa].

    Assumptions:
        - Computes ``P_hyd = rho_w * g * TVD`` assuming constant fluid density
          (``g/cm³``) and explicit vertical depth datum (``TVD``/``TVDSS``,
          never ``MD``) in meters; output in ``MPa``.

    References:
        Zoback, M.D. (2007). Reservoir Geomechanics. Cambridge University
        Press, Ch. 2.
    """
    logger.debug(
        f"Calculating hydrostatic pressure with water density={rhob_water} g/cm³, g={g} m/s²"
    )
    pressure = 1000.0 * rhob_water * g * np.asarray(tvd, dtype=float) / 1e6
    logger.debug(
        f"Hydrostatic pressure range: {np.min(pressure):.2f} - {np.max(pressure):.2f} MPa"
    )
    return float(pressure) if pressure.ndim == 0 else pressure


def estimate_overburden_pressure(
    rhob,
    tvd,
    rhob_water=1.03,
    water_depth=0,
    g=9.81,
    *,
    air_gap_m: float = 0.0,
    water_depth_m: float | None = None,
    shallow_density_profile: str = "constant",
    mudline_rhob: float = 1.95,
    compaction_exponent: float = 0.6,
    tvd_reference: str = "mudline",
):
    """Estimate overburden (vertical) stress by integrating bulk density over depth.

    $$
    S_v=\\rho_w g\\,z_{water}
    +g\\int_0^{z_{bml}}\\rho_b(z)\\,dz.
    $$

    Supports:
      - Offshore water-column hydrostatic weight (``water_depth_m`` / ``water_depth``)
      - Optional Kelly Bushing / rig air gap (``air_gap_m``) when ``tvd_reference='kb'``
      - Shallow unlogged sediment compaction extrapolation from mudline to top-of-log:
          * ``'constant'`` (default, backwards-compatible): constant ``rhob[0]`` above top-of-log
          * ``'amoco'``: power-law shallow compaction
            $\\rho(z)=\\rho_{ml}+(\\rho_{top}-\\rho_{ml})(z/z_{top})^\\alpha$
            where ``rho_ml`` defaults to ``1.95 g/cm3`` (or ``mudline_rhob``).

    Args:
        rhob (np.ndarray or float): Bulk density log [g/cm³].
        tvd (np.ndarray or float): True vertical depth [m] (below mudline by default, or below KB when ``tvd_reference='kb'``).
        rhob_water (float, optional): Seawater density [g/cm³]. Defaults to 1.03.
        water_depth (float, optional): Water column thickness above the mudline [m]. Defaults to 0.
        g (float, optional): Acceleration due to gravity [m/s²]. Defaults to 9.81.
        air_gap_m (float, optional): Rig air gap above MSL [m] (used when ``tvd_reference='kb'``).
        water_depth_m (float, optional): Explicit alias for ``water_depth`` [m].
        shallow_density_profile (str, optional): ``'constant'`` or ``'amoco'`` shallow sediment trend.
        mudline_rhob (float, optional): Seabed / mudline sediment density [g/cm³] for ``'amoco'`` mode.
        compaction_exponent (float, optional): Compaction exponent ``alpha`` for ``'amoco'`` mode.
        tvd_reference (str, optional): ``'mudline'`` (default) or ``'kb'`` (subtracts ``air_gap_m + wd``).

    Returns:
        np.ndarray or float: Overburden stress [MPa].

    Assumptions:
        - Integrates bulk density (``g/cm³``) vertically over ``TVD`` (``m``,
          never ``MD``) using explicit ``air_gap`` / ``water_depth`` offshore
          datum parameters; output ``Sv`` in ``MPa``.
        - Unlogged shallow section must be extrapolated accurately from mudline
          or surface to avoid systematic offset in ``Sv``.

    References:
        Zoback, M.D. (2007). Reservoir Geomechanics. Cambridge University
        Press, Ch. 2.
    """
    wd = float(water_depth_m) if water_depth_m is not None else float(water_depth)
    if wd < 0 or float(air_gap_m) < 0:
        raise ValueError("water_depth_m and air_gap_m must be non-negative.")
    logger.debug(
        f"Calculating overburden pressure with water_depth={wd} m, air_gap={air_gap_m} m, "
        f"shallow_profile={shallow_density_profile}"
    )
    rhob_arr = np.atleast_1d(np.asarray(rhob, dtype=float))
    tvd_arr = np.atleast_1d(np.asarray(tvd, dtype=float))
    if rhob_arr.size == 1 and tvd_arr.size > 1:
        rhob_arr = np.full(tvd_arr.shape, rhob_arr[0])

    if str(tvd_reference).strip().lower() == "kb":
        tvd_bml = np.maximum(tvd_arr - float(air_gap_m) - wd, 0.0)
    else:
        tvd_bml = tvd_arr

    sediment = _integrate_overburden_mpa(
        rhob_arr,
        tvd_bml,
        shallow_density_profile=shallow_density_profile,
        mudline_rhob=mudline_rhob,
        compaction_exponent=compaction_exponent,
    ) * (g / 9.80665)
    water = 1000.0 * float(rhob_water) * float(g) * wd / 1e6
    pressure = water + sediment
    logger.debug(
        f"Overburden pressure range: {np.nanmin(pressure):.2f} - {np.nanmax(pressure):.2f} MPa"
    )
    return float(pressure[0]) if np.ndim(tvd) == 0 else pressure


def _integrate_overburden_mpa(
    rhob,
    tvd_m,
    *,
    shallow_density_profile: str = "constant",
    mudline_rhob: float = 1.95,
    compaction_exponent: float = 0.6,
):
    density = np.asarray(rhob, dtype=float)
    depth = np.asarray(tvd_m, dtype=float)
    if density.shape != depth.shape or density.ndim != 1:
        raise ValueError(
            "rhob and tvd must be one-dimensional arrays with matching shapes."
        )

    valid = np.isfinite(depth) & np.isfinite(density) & (depth >= 0) & (density > 0)
    if not np.any(valid):
        raise ValueError(
            "At least one finite, non-negative TVD and positive RHOB sample is required."
        )

    valid_depth = depth[valid]
    valid_density = density[valid]
    unique_depth, inverse = np.unique(valid_depth, return_inverse=True)
    density_sum = np.bincount(inverse, weights=valid_density)
    density_count = np.bincount(inverse)
    unique_density = density_sum / density_count

    integration_depth = unique_depth
    integration_density = unique_density
    if unique_depth[0] > 0:
        profile_mode = str(shallow_density_profile or "constant").strip().lower()
        if profile_mode == "amoco":
            # Power-law Amoco shallow sediment compaction from mudline (0 m) to top of RHOB log
            z_top = float(unique_depth[0])
            rho_top = float(unique_density[0])
            rho_ml = min(float(mudline_rhob), rho_top)
            alpha = max(float(compaction_exponent), 0.05)
            z_shallow = np.linspace(0.0, z_top, 32, endpoint=False)
            rho_shallow = rho_ml + (rho_top - rho_ml) * np.power(
                z_shallow / max(z_top, 1e-6), alpha
            )
            integration_depth = np.concatenate((z_shallow, integration_depth))
            integration_density = np.concatenate((rho_shallow, integration_density))
        else:
            integration_depth = np.insert(integration_depth, 0, 0.0)
            integration_density = np.insert(integration_density, 0, unique_density[0])
    max_depth = np.nanmax(depth[np.isfinite(depth) & (depth >= 0)])
    if max_depth > integration_depth[-1]:
        integration_depth = np.append(integration_depth, max_depth)
        integration_density = np.append(integration_density, unique_density[-1])

    cumulative_density_depth = np.concatenate(
        (
            [0.0],
            np.cumsum(
                np.diff(integration_depth)
                * (integration_density[:-1] + integration_density[1:])
                / 2.0
            ),
        )
    )
    integrated = np.interp(
        np.maximum(depth, 0.0), integration_depth, cumulative_density_depth
    )
    pressure = np.full(depth.shape, np.nan, dtype=float)
    valid_depth_rows = np.isfinite(depth) & (depth >= 0)
    pressure[valid_depth_rows] = 0.00980665 * integrated[valid_depth_rows]
    return pressure


def estimate_log_stress_profile(
    md,
    tvd,
    rhob,
    pore_pressure_gradient=0.433,
    biot_coefficient=1.0,
    poisson_ratio=0.25,
    dtc=None,
    dts=None,
    depth_unit="ft",
):
    """Estimate equivalent effective confining stress from well logs.

    Vertical stress is integrated from RHOB, pore pressure is estimated from a
    constant gradient, and horizontal effective stress follows a uniaxial-strain
    approximation using static or DTC/DTS-derived Poisson's ratio.

    Args:
        md (array-like): Measured-depth coordinates aligned with the log arrays.
        tvd (array-like): Positive-down true vertical depth aligned with the logs.
        rhob (array-like): Bulk density [g/cm³].
        pore_pressure_gradient (float): Formation pore-pressure gradient [psi/ft]
            when `depth_unit` is 'ft', otherwise [psi/m].
        biot_coefficient (float): Biot coefficient, from 0 to 1.
        poisson_ratio (float): Fallback Poisson's ratio when sonic values are absent or invalid.
        dtc (array-like, optional): Compressional sonic slowness, in any consistent unit.
        dts (array-like, optional): Shear sonic slowness in the same unit as `dtc`.
        depth_unit (str): 'ft' or 'm'.

    Returns:
        dict[str, np.ndarray]: MD, vertical stress, pore pressure, dynamic Poisson's
            ratio, and equivalent effective confining stress, all stresses in psi.

    Assumptions:
        - Computes vertical effective stress ``sigma_v' = Sv - alpha * Pp`` and
          mean effective confining stress assuming uniaxial strain (``K0 =
          nu / (1 - nu)``) on a ``TVD``/``TVDSS`` depth datum; output in ``psi``.
        - Intended for API RP 40 core stress-basis estimation (ambient vs. NOBP).

    References:
        Zoback, M.D. (2007). Reservoir Geomechanics. Cambridge University
        Press, Ch. 2 & 9.
        API RP 40 (1998). Recommended Practices for Core Analysis, 2nd ed.,
        American Petroleum Institute.
    """
    md_arr = np.asarray(md, dtype=float)
    tvd_arr = np.asarray(tvd, dtype=float)
    rhob_arr = np.asarray(rhob, dtype=float)
    if (
        md_arr.ndim != 1
        or tvd_arr.shape != md_arr.shape
        or rhob_arr.shape != md_arr.shape
    ):
        raise ValueError(
            "md, tvd, and rhob must be one-dimensional arrays with matching shapes."
        )
    if depth_unit not in {"ft", "m"}:
        raise ValueError("depth_unit must be 'ft' or 'm'.")
    if not np.isfinite(pore_pressure_gradient) or pore_pressure_gradient < 0:
        raise ValueError("pore_pressure_gradient must be finite and non-negative.")
    if not np.isfinite(biot_coefficient) or not 0 <= biot_coefficient <= 1:
        raise ValueError("biot_coefficient must be between 0 and 1.")
    if not np.isfinite(poisson_ratio) or not 0 <= poisson_ratio < 0.5:
        raise ValueError("poisson_ratio must be in [0, 0.5).")
    if (dtc is None) != (dts is None):
        raise ValueError("dtc and dts must be provided together.")

    tvd_m = tvd_arr * 0.3048 if depth_unit == "ft" else tvd_arr
    overburden_mpa = _integrate_overburden_mpa(rhob_arr, tvd_m)
    vertical_psi = overburden_mpa * 145.0377377
    pore_pressure_psi = pore_pressure_gradient * tvd_arr
    pore_pressure_psi[~np.isfinite(tvd_arr) | (tvd_arr < 0)] = np.nan

    nu = np.full(md_arr.shape, poisson_ratio, dtype=float)
    if dtc is not None and dts is not None:
        dtc_arr = np.asarray(dtc, dtype=float)
        dts_arr = np.asarray(dts, dtype=float)
        if dtc_arr.shape != md_arr.shape or dts_arr.shape != md_arr.shape:
            raise ValueError("dtc and dts must match the shape of md.")
        valid_sonic = (
            np.isfinite(dtc_arr) & np.isfinite(dts_arr) & (dtc_arr > 0) & (dts_arr > 0)
        )
        vp_vs = np.zeros(md_arr.shape, dtype=float)
        vp_vs[valid_sonic] = dts_arr[valid_sonic] / dtc_arr[valid_sonic]
        valid_sonic &= vp_vs > 1.0
        nu_dynamic = np.zeros(md_arr.shape, dtype=float)
        nu_dynamic[valid_sonic] = 0.5 * (
            (vp_vs[valid_sonic] ** 2 - 2.0) / (vp_vs[valid_sonic] ** 2 - 1.0)
        )
        valid_sonic &= (nu_dynamic >= 0.0) & (nu_dynamic < 0.5)
        nu[valid_sonic] = nu_dynamic[valid_sonic]

    effective_vertical_psi = vertical_psi - biot_coefficient * pore_pressure_psi
    effective_horizontal_psi = nu / (1.0 - nu) * effective_vertical_psi
    equivalent_confining_psi = (
        effective_vertical_psi + 2.0 * effective_horizontal_psi
    ) / 3.0
    return {
        "md": md_arr,
        "sv_psi": vertical_psi,
        "pp_psi": pore_pressure_psi,
        "nu": nu,
        "ncs_equivalent_psi": equivalent_confining_psi,
    }


def estimate_normal_compaction_trend_dt(
    dtc,
    vshale,
    depth,
    vsh_threshold=0.6,
    plot=False,
    min_dtc=40.0,
    min_depth_span=200.0,
):
    """Estimate the normal compaction trend (NCT) of sonic slowness from shale intervals.

    Shale samples ($V_{sh}\\geq V_{sh,threshold}$) are fitted with
    $\\mathrm{DT}_{n}=a\\ln(z)+b$. In a normally compacting shale $a<0$ (slowness
    decreases with depth).

    The function always returns an array with the same shape as ``dtc``. When the trend
    cannot be fitted (fewer than 2 shale samples or a singular fit) it logs a warning and
    returns a copy of ``dtc``, which makes Eaton's ratio     $\\mathrm{DT}_{n}/\\mathrm{DT}$ equal to 1 and
    the pore pressure equal to hydrostatic. Warnings are also logged when the fit is
    poorly constrained: shale samples span less than ``min_depth_span``, slowness
    increases with depth, or the trend drops below ``min_dtc`` (faster than any
    sedimentary rock) within the depth range.

    Args:
        dtc (np.ndarray): Compressional sonic transit time [us/ft].
        vshale (np.ndarray): Volume of shale [v/v].
        depth (np.ndarray): Depth array, typically TVD [m].
        vsh_threshold (float, optional): Vshale cutoff to identify shales [v/v]. Defaults to 0.6.
        plot (bool, optional): Plot shale points and the fitted trend (dtc on a log
            x-axis against depth). Defaults to False.
        min_dtc (float, optional): Lowest physically plausible trend slowness [us/ft]. Defaults to 40.
        min_depth_span (float, optional): Minimum depth span of the shale samples, in depth
            units, below which the fit is flagged as poorly constrained. Defaults to 200.

    Returns:
        np.ndarray: The normal compaction trend over the entire depth range [us/ft].

    Assumptions:
        - Exponential shale compaction decay fitted strictly to clean,
          normally pressured pure-shale intervals; transit time in ``us/ft``,
          depth in consistent vertical units (``TVD``).
        - Breaks down across major unconformities, uplift, or mineralogy shifts.

    References:
        Eaton, B.A. (1975). The Equation for Geopressure Prediction from Well
        Logs. SPE Annual Fall Technical Conference and Exhibition, SPE 5544.
    """
    dtc = np.asarray(dtc, dtype=float)
    vshale = np.asarray(vshale, dtype=float)
    depth = np.asarray(depth, dtype=float)

    valid_data_mask = (
        np.isfinite(dtc) & np.isfinite(vshale) & np.isfinite(depth) & (depth > 0)
    )
    shale_mask = (vshale >= vsh_threshold) & valid_data_mask
    dtc_shale = dtc[shale_mask]
    depth_shale = depth[shale_mask]

    if len(depth_shale) < 2 or np.ptp(depth_shale) <= 0:
        logger.warning(
            "Not enough valid shale data points at distinct depths to estimate the normal "
            "compaction trend. Returning the input dtc (Eaton pore pressure = hydrostatic)."
        )
        return dtc.copy()

    try:
        slope, intercept = np.polyfit(np.log(depth_shale), dtc_shale, 1)
    except np.linalg.LinAlgError as e:
        logger.error(
            f"Failed to fit normal compaction trend due to a linear algebra error: {e}. "
            "Returning the input dtc."
        )
        return dtc.copy()

    with np.errstate(divide="ignore", invalid="ignore"):
        dtc_nct = np.where(depth > 0, slope * np.log(depth) + intercept, np.nan)

    span = float(np.ptp(depth_shale))
    if span < min_depth_span:
        logger.warning(
            f"NCT shale samples span only {span:.0f} depth units (< {min_depth_span:.0f}); "
            "the trend is poorly constrained."
        )
    if slope >= 0:
        logger.warning(
            f"NCT slowness increases with depth (slope {slope:.2f} us/ft per ln-depth); "
            "this is not a normal compaction trend."
        )
    finite_nct = dtc_nct[np.isfinite(dtc_nct)]
    if finite_nct.size and np.min(finite_nct) < min_dtc:
        logger.warning(
            f"NCT falls to {np.min(finite_nct):.1f} us/ft (< {min_dtc:.0f} us/ft) within the "
            "depth range; the trend is not physically plausible there."
        )

    if plot:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(dtc_shale, depth_shale, alpha=0.5, label="Shale data points")
        valid_depth_mask = np.isfinite(dtc_nct) & (dtc_nct > 0)
        order = np.argsort(depth[valid_depth_mask])
        ax.plot(
            dtc_nct[valid_depth_mask][order],
            depth[valid_depth_mask][order],
            "r-",
            label=f"NCT: dtc = {slope:.2f} ln(z) + {intercept:.2f}",
        )
        ax.set_xscale("log")
        ax.set_xlabel("Compressional slowness dtc [us/ft]")
        ax.set_ylabel("Depth [m]")
        ax.set_title("Normal Compaction Trend (NCT) on Shales")
        ax.invert_yaxis()
        ax.grid(True)
        ax.legend()
        fig.tight_layout()

    return dtc_nct


def estimate_pore_pressure_dt(s, p_hyd, dtc, dtc_shale, x=3.0):
    """Estimate pore pressure from sonic transit time and hydrostatic pressure, based on Eaton's method.

    Args:
        s (np.ndarray or float): Overburden stress [MPa].
        p_hyd (np.ndarray or float): Hydrostatic pressure [MPa].
        dtc (np.ndarray or float): Compressional sonic transit time [us/ft].
        dtc_shale (np.ndarray or float): Normal compaction trend for sonic transit time [us/ft].
        x (float, optional): Exponent for the empirical relation. Defaults to 3.0.

    Returns:
        np.ndarray or float: Estimated pore pressure [MPa].

    Assumptions:
        - Eaton sonic method for undercompaction-driven overpressure in shales;
          requires overburden ``Sv``, hydrostatic pressure ``Ph``, and pore
          pressure in ``MPa``, plus accurate normal compaction trend ``dt_nct``
          in ``us/ft``.
        - Underestimates overpressure generated by unloading mechanisms (e.g.,
          hydrocarbon generation, aquathermal expansion) without recalibration.

    References:
        Eaton, B.A. (1975). The Equation for Geopressure Prediction from Well
        Logs. SPE Annual Fall Technical Conference and Exhibition, SPE 5544.
    """
    logger.debug(f"Estimating pore pressure from sonic with exponent x={x}")
    pp = s - (s - p_hyd) * (dtc_shale / dtc) ** x
    logger.debug(f"Pore pressure range: {np.min(pp):.2f} - {np.max(pp):.2f} MPa")
    return pp


def estimate_pore_pressure_res(s, p_hyd, res, res_shale=None, x=1.2):
    """Estimate pore pressure from resistivity and hydrostatic pressure, based on Eaton's method.

    Args:
        s (np.ndarray or float): Overburden stress [MPa].
        p_hyd (np.ndarray or float): Hydrostatic pressure [MPa].
        res (np.ndarray or float): Formation resistivity [ohm.m].
        res_shale (np.ndarray or float): Normal compaction trend for resistivity [ohm.m].
        x (float, optional): Exponent for the empirical relation. Defaults to 1.2.

    Returns:
        np.ndarray or float: Estimated pore pressure [MPa].

    Assumptions:
        - Eaton resistivity method for undercompaction-driven overpressure in
          pure, wet shales; pressures in ``MPa``, resistivities in ``ohm.m``.
        - Sensitive to salinity variations, temperature, clay mineralogy, and
          unloading overpressure mechanisms; requires calibrated exponent ``e``.

    References:
        Eaton, B.A. (1975). The Equation for Geopressure Prediction from Well
        Logs. SPE Annual Fall Technical Conference and Exhibition, SPE 5544.
    """
    if res_shale is None:
        raise ValueError(
            "res_shale is required; provide a calibrated normal compaction resistivity trend."
        )

    logger.debug(f"Estimating pore pressure from resistivity with exponent x={x}")
    pp = s - (s - p_hyd) * (res_shale / res) ** x
    logger.debug(f"Pore pressure range: {np.min(pp):.2f} - {np.max(pp):.2f} MPa")
    return pp


def estimate_fracture_pressure(pp, tvd):
    """Estimate fracture pressure from pore pressure and true vertical depth.
    TODO: Revisit

    Args:
        pp (np.ndarray or float): Pore pressure [MPa].
        tvd (np.ndarray or float): True vertical depth [m].

    Returns:
        tuple[np.ndarray, np.ndarray]: Two estimations of fracture pressure [MPa].

    Assumptions:
        - Empirical effective-stress fracture-gradient correlations (Matthews &
          Kelly / Eaton-style); pressures in ``MPa`` on a ``TVD`` depth datum.
        - Should be calibrated to leak-off tests (LOT) or extended LOT (XLOT)
          in the target field before drilling-window design.

    References:
        Matthews, W.R. and Kelly, J. (1967). How to Predict Formation Pressure
        and Fracture Gradient. Oil and Gas Journal, 65(8), 92-106.
        Eaton, B.A. (1969). Fracture Gradient Prediction and Its Application in
        Oilfield Operations. Journal of Petroleum Technology, 21(10), 1353-1360.
    """
    logger.debug("Estimating fracture pressure using empirical relations")
    pf1 = 1 / 3 * (1 + 2 * pp / tvd)
    pf2 = 1 / 2 * (1 + 2 * pp / tvd)
    logger.debug(
        f"Fracture pressure estimates: {np.min(pf1):.2f} - {np.max(pf1):.2f} MPa (method 1), "
        f"{np.min(pf2):.2f} - {np.max(pf2):.2f} MPa (method 2)"
    )
    return pf1, pf2


def estimate_ucs(dtc):
    """Estimate Unconfined Compressive Strength (UCS) from dtc using the empirical relation by McNally 1987.

    Args:
        dtc (np.ndarray or float): Compressional sonic transit time [us/ft].

    Returns:
        np.ndarray or float: Estimated UCS [MPa].

    Assumptions:
        - Empirical exponential correlation calibrated primarily on fine-grained
          consolidated sedimentary rocks (Australian coal-measure strata);
          ``dtc`` in ``us/ft``, output ``UCS`` in ``MPa``.
        - Requires local triaxial core calibration for other lithologies.

    References:
        McNally, G.H. (1987). Estimation of Coal Measures Rock Strength Using
        Sonic and Neutron Logs. Geoexploration, 24(4-5), 381-395.
    """
    logger.debug("Estimating UCS using McNally 1987 relation")
    ucs = 1200.0 * np.exp(-0.036 * np.asarray(dtc, dtype=float))
    if ucs.size and np.isfinite(ucs).any():
        logger.debug(f"UCS range: {np.nanmin(ucs):.1f} - {np.nanmax(ucs):.1f} MPa")
    return _as_input_type(ucs, dtc)


def estimate_friction_angle(gr):
    """Estimate internal friction angle using GR.

    Args:
        gr (np.ndarray or float): Gamma ray log [API].

    Returns:
        np.ndarray or float: Internal friction angle in degrees, bounded between 15 and 40.

    Assumptions:
        - Empirical gamma-ray proxy for clay-content effect on internal friction
          angle (``gr`` in ``API``, output in degrees clipped to ``[15, 40]``).
        - Should be calibrated against triaxial rock-mechanics core tests.

    References:
        Zoback, M.D. (2007). Reservoir Geomechanics. Cambridge University
        Press, Ch. 4.
    """
    angle = np.clip(40 - 0.1875 * (np.asarray(gr, dtype=float) - 13.33), 15, 40)
    return _as_input_type(angle, gr)


def estimate_cohesion(ucs, friction_angle):
    """Estimate cohesion from UCS and internal friction angle (Mohr-Coulomb).

    $$
    c=\\frac{\\mathrm{UCS}(1-\\sin\\phi)}{2\\cos\\phi},
    \\qquad
    \\mathrm{UCS}=\\frac{2c\\cos\\phi}{1-\\sin\\phi}.
    $$

    Args:
        ucs (np.ndarray or float): Unconfined compressive strength [MPa].
        friction_angle (np.ndarray or float): Internal friction angle [degrees].

    Returns:
        np.ndarray or float: Estimated cohesion [MPa].

    Assumptions:
        - Exact linear Mohr-Coulomb relation between ``UCS`` (``MPa``), cohesion
          ``c`` (``MPa``), and internal friction angle ``phi`` (degrees).
        - Assumes isotropic, intact rock obeying linear shear failure.

    References:
        Jaeger, J.C., Cook, N.G.W., and Zimmerman, R.W. (2007). Fundamentals of
        Rock Mechanics, 4th ed., Blackwell Publishing, Ch. 4.
    """
    phi = np.radians(np.asarray(friction_angle, dtype=float))
    cohesion = np.asarray(ucs, dtype=float) * (1 - np.sin(phi)) / (2 * np.cos(phi))
    return _as_input_type(cohesion, ucs)


def _as_input_type(result, template):
    """Return a float for scalar input, a Series with the template index for Series input, else an array."""
    result = np.asarray(result, dtype=float)
    if isinstance(template, pd.Series) and result.shape == template.shape:
        return pd.Series(result, index=template.index, name=template.name)
    return float(result) if result.ndim == 0 else result


def estimate_poisson_ratio(vp, vs):
    """Estimate dynamic Poisson's ratio from P-wave and S-wave velocities. Usually is assumed the same as static,
     especially if the lab radial strain measurement uncertainty).

    Args:
        vp (np.ndarray or float): P-wave velocity [m/s].
        vs (np.ndarray or float): S-wave velocity [m/s].

    Returns:
        np.ndarray or float: Estimated dynamic Poisson's ratio (unitless).

    Assumptions:
        - Isotropic linear elastic medium; ``vp`` and ``vs`` in consistent
          velocity units (``m/s``) with ``vp / vs > sqrt(2)`` for physical
          ``0 < nu < 0.5``.
        - Dynamic log-derived moduli differ from static core moduli, especially
          in soft, unconsolidated, or clay-rich formations.

    References:
        Mavko, G., Mukerji, T., and Dvorkin, J. (2009). The Rock Physics
        Handbook, 2nd ed., Cambridge University Press, Ch. 2.
    """
    logger.debug("Calculating dynamic Poisson's ratio from P and S wave velocities")
    vp_vs = vp / vs
    poisson_ratio = (0.5 * vp_vs**2 - 1) / (vp_vs**2 - 1)
    logger.debug(
        f"Poisson's ratio range: {np.min(poisson_ratio):.3f} - {np.max(poisson_ratio):.3f}"
    )
    return poisson_ratio


def estimate_shear_modulus(rhob, vs):
    """Estimate dynamic shear modulus from density, S-wave velocity and constant a.
     Shear modulus is the shear stiffness of a material, which is the ratio of shear stress to shear strain.
     Also known as the modulus of rigidity.

    Args:
        rhob (np.ndarray or float): Bulk density [g/cm³].
        vs (np.ndarray or float): S-wave velocity [m/s].

    Returns:
        np.ndarray or float: Estimated dynamic shear modulus [Pa].

    Assumptions:
        - Isotropic linear elasticity (``G = rho * Vs^2``); bulk density
          ``rhob`` in ``g/cm³`` (converted to ``kg/m³``), ``vs`` in ``m/s``,
          output ``G`` in ``Pa``.
        - Dynamic modulus exceeds static modulus in damaged or clay-rich rocks.

    References:
        Mavko, G., Mukerji, T., and Dvorkin, J. (2009). The Rock Physics
        Handbook, 2nd ed., Cambridge University Press, Ch. 2.
    """
    logger.debug("Calculating dynamic shear modulus from density and S-wave velocity")
    shear_modulus = rhob * vs**2
    logger.debug(
        f"Shear modulus range: {np.min(shear_modulus):.2e} - {np.max(shear_modulus):.2e} Pa"
    )
    return shear_modulus


def estimate_bulk_modulus(rhob, vp, vs):
    """Estimate dynamic Bulk modulus from density, P-wave and S-wave velocities.
     Bulk modulus is the measure of resistance of a material to bulk compression.
     It is the reciprocal of compressibility.

    Args:
        rhob (np.ndarray or float): Bulk density [g/cm³].
        vp (np.ndarray or float): P-wave velocity [m/s].
        vs (np.ndarray or float): S-wave velocity [m/s].

    Returns:
        np.ndarray or float: Estimated dynamic Bulk modulus [Pa].

    Assumptions:
        - Isotropic linear elasticity (``K = rho * (Vp^2 - 4/3 * Vs^2)``);
          ``rhob`` in ``g/cm³``, ``vp`` and ``vs`` in ``m/s``, output ``K`` in ``Pa``.
        - Dynamic modulus; sensitive to fluid saturation and pore compliance.

    References:
        Mavko, G., Mukerji, T., and Dvorkin, J. (2009). The Rock Physics
        Handbook, 2nd ed., Cambridge University Press, Ch. 2.
    """
    logger.debug("Calculating bulk modulus from density, P-wave and S-wave velocities")
    shear_modulus = estimate_shear_modulus(rhob, vs)
    bulk_modulus = rhob * vp**2 - 4 / 3 * shear_modulus
    logger.debug(
        f"Bulk modulus range: {np.min(bulk_modulus):.2e} - {np.max(bulk_modulus):.2e} Pa"
    )
    return bulk_modulus


def estimate_young_modulus(rhob, vp, vs):
    """Estimate dynamic Young's modulus from density, P-wave and S-wave velocities.
     Young's modulus is the measure of the resistance of a material to stress.
     It quantifies the relationship between stress and strain in a material.

    Args:
        rhob (np.ndarray or float): Bulk density [g/cm³].
        vp (np.ndarray or float): P-wave velocity [m/s].
        vs (np.ndarray or float): S-wave velocity [m/s].

    Returns:
        np.ndarray or float: Estimated dynamic Young's modulus [Pa].

    Assumptions:
        - Isotropic linear elasticity (``E = 2 * G * (1 + nu)``); ``rhob`` in
          ``g/cm³``, ``vp`` and ``vs`` in ``m/s``, output ``E`` in ``Pa``.
        - Dynamic-to-static empirical conversion is required before use in
          hydraulic fracturing or wellbore stability models.

    References:
        Mavko, G., Mukerji, T., and Dvorkin, J. (2009). The Rock Physics
        Handbook, 2nd ed., Cambridge University Press, Ch. 2.
    """
    logger.debug("Calculating dynamic Young's modulus from density and wave velocities")
    shear_modulus = estimate_shear_modulus(rhob, vs)
    bulk_modulus = estimate_bulk_modulus(rhob, vp, vs)
    young_modulus = (
        shear_modulus
        * (3 * bulk_modulus + shear_modulus)
        / (bulk_modulus + shear_modulus)
    )
    logger.debug(
        f"Young's modulus range: {np.min(young_modulus):.2e} - {np.max(young_modulus):.2e} Pa"
    )
    return young_modulus


def estimate_shmin(vp, vs, rhob, gr, tvd, biot_coef=1, rhob_water=1.0):
    """Estimate total minimum horizontal stress (Shmin) with the uniaxial-strain model.

    $$
    S_{hmin}=\\frac{\\nu}{1-\\nu}(S_v-\\alpha P_p)+\\alpha P_p,
    $$

    where $S_v$ is the
    integrated overburden, ``Pp`` is Eaton sonic pore pressure against a shale normal
    compaction trend, and ``nu`` is the dynamic Poisson's ratio. All pressures are in MPa.
    Where no compaction trend can be fitted, pore pressure falls back to hydrostatic.

    Args:
        vp (np.ndarray): P-wave velocity [m/s].
        vs (np.ndarray): S-wave velocity [m/s].
        rhob (np.ndarray): Bulk density [g/cm³].
        gr (np.ndarray): Gamma ray log [API].
        tvd (np.ndarray): True vertical depth below the mudline [m]. Density above the
            first sample is assumed equal to the first sample.
        biot_coef (float, optional): Biot's coefficient, representing the ratio of fluid
                                     pressure to rock stress. Defaults to 1.
        rhob_water (float, optional): Pore-water density for hydrostatic pressure [g/cm³]. Defaults to 1.0.

    Returns:
        np.ndarray: Estimated total minimum horizontal stress (Shmin) [MPa].

    Assumptions:
        - Uniaxial-strain poroelastic model assuming zero lateral tectonic
          strain; stresses and pore pressure in ``MPa``, Biot coefficient
          ``alpha`` and Poisson's ratio ``nu`` dimensionless (``0 < nu < 0.5``).
        - Does not include tectonic stress terms; calibrate to minifrac/DFIT
          closure stress measurements when available.

    References:
        Eaton, B.A. (1969). Fracture Gradient Prediction and Its Application in
        Oilfield Operations. Journal of Petroleum Technology, 21(10), 1353-1360.
        Zoback, M.D. (2007). Reservoir Geomechanics. Cambridge University
        Press, Ch. 4 & 9.
    """
    vp = np.asarray(vp, dtype=float)
    hydrostatic_pres = estimate_hydrostatic_pressure(tvd, rhob_water=rhob_water)
    overburden_pres = estimate_overburden_pressure(rhob, tvd)
    vshale = estimate_vsh_gr(gr)
    dtc = 1e6 / (vp * 3.28084)  # m/s -> us/ft
    dtc_shale = estimate_normal_compaction_trend_dt(dtc, vshale, tvd)
    pore_pres = estimate_pore_pressure_dt(
        overburden_pres, hydrostatic_pres, dtc, dtc_shale
    )
    pore_pres = np.where(np.isfinite(pore_pres), pore_pres, hydrostatic_pres)
    poisson_ratio = estimate_poisson_ratio(vp, vs)
    k = poisson_ratio / (1 - poisson_ratio)
    return k * (overburden_pres - pore_pres * biot_coef) + pore_pres * biot_coef


def estimate_mohrs_circle(sigma1, sigma3):
    """Estimate Mohr's circle parameters from principal stresses.

    Args:
        sigma1 (np.ndarray or float): Major principal stress.
        sigma3 (np.ndarray or float): Minor principal stress.

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing the shear and normal stresses defining the circle.

    Assumptions:
        - 2D plane-stress transformation with major principal stress
          ``sigma1 >= sigma3`` in consistent stress units (e.g., ``MPa`` or ``psi``).

    References:
        Jaeger, J.C., Cook, N.G.W., and Zimmerman, R.W. (2007). Fundamentals of
        Rock Mechanics, 4th ed., Blackwell Publishing, Ch. 2.
    """
    center = (sigma1 + sigma3) / 2
    radius = (sigma1 - sigma3) / 2
    normal_stress = np.linspace(sigma3, sigma1, 100)
    shear_stress = np.sqrt(radius**2 - (normal_stress - center) ** 2)

    return shear_stress, normal_stress


def estimate_mohrs_coulomb_failure(sigma1, sigma3, return_tangent_points=False):
    """
    Determines the Mohr-Coulomb failure envelope from multiple Mohr's circles.

    This function calculates the best-fit straight line (failure envelope) that is
    tangent to a series of Mohr's circles defined by pairs of major (sigma1) and
    minor (sigma3) principal stresses. It uses linear regression to find the
    cohesion (c) and the angle of internal friction (phi).

    Args:
        sigma1 (np.ndarray or float): Major principal stresses.
        sigma3 (np.ndarray or float): Minor principal stresses.
        return_tangent_points (bool, optional): If True, also returns the coordinates
                                                of the tangent points. Defaults to False.

    Returns:
        tuple: A tuple containing cohesion, friction angle, and optionally,
               the tangent points (normal stress, shear stress, beta angle).

    Assumptions:
        - Linear Mohr-Coulomb shear failure envelope fitted tangent to triaxial
          stress circles (``sigma1 >= sigma3`` in consistent stress units).
        - Valid for intact, isotropic rock within the tested confining-stress
          range; ignores nonlinear curvature at high mean stress.

    References:
        Jaeger, J.C., Cook, N.G.W., and Zimmerman, R.W. (2007). Fundamentals of
        Rock Mechanics, 4th ed., Blackwell Publishing, Ch. 4.
    """
    sigma1 = np.asarray(sigma1)
    sigma3 = np.asarray(sigma3)

    if sigma1.shape != sigma3.shape or sigma1.ndim != 1:
        raise ValueError("sigma1 and sigma3 must be 1D arrays of the same shape.")

    centers = (sigma1 + sigma3) / 2
    radii = (sigma1 - sigma3) / 2

    # Fit a line to the centers and radii of the circles: Radius=sin(ϕ)⋅Center+c⋅cos(ϕ)
    sin_phi, c_cos_phi = np.polyfit(centers, radii, 1)

    # Calculate cohesion (c) and friction angle (phi)
    phi = np.arcsin(sin_phi)
    friction_angle = math.degrees(phi)
    cohesion = c_cos_phi / np.cos(phi)

    if return_tangent_points:
        # Calculate tangent points for plotting
        tangent_normal_stress = centers - radii * np.sin(phi)
        tangent_shear_stress = radii * np.cos(phi)
        # Calculate angle from horizontal east line of the individual circles to the tangent points
        beta2_rad = np.arctan2(tangent_shear_stress, tangent_normal_stress - centers)[0]

        return (
            cohesion,
            friction_angle,
            (tangent_normal_stress, tangent_shear_stress, beta2_rad),
        )

    return cohesion, friction_angle


def plot_mohrs_circle(sigma1, sigma3, ax=None, **kwargs):
    """Plot Mohr's semi-circle on a shear vs. normal stress plot.
    Can plot single or multiple circles if inputs are iterables.

    Args:
        sigma1 (np.ndarray or float): Major principal stress(es).
        sigma3 (np.ndarray or float): Minor principal stress(es).
        ax (matplotlib.axes.Axes, optional): Matplotlib axes object to plot on.
                                              If None, a new figure and axes will be created.
                                              Defaults to None.
        **kwargs: Additional keyword arguments to be passed to `ax.plot()`.

    Returns:
        matplotlib.axes.Axes: The axes object with the Mohr's circle plot.
    """
    if ax is None:
        fig, ax = plt.subplots()

    # Ensure sigma1 and sigma3 are iterable
    if not isinstance(sigma1, collections.abc.Iterable):
        sigma1 = [sigma1]
    if not isinstance(sigma3, collections.abc.Iterable):
        sigma3 = [sigma3]

    if len(sigma1) != len(sigma3):
        raise ValueError("sigma1 and sigma3 must have the same length.")

    cohesion, friction_angle, (tangent_x, tangent_y, beta2_rad) = (
        estimate_mohrs_coulomb_failure(sigma1, sigma3, return_tangent_points=True)
    )
    x = np.linspace(0, np.max(sigma1), 100)
    failure_line = cohesion + np.tan(np.radians(friction_angle)) * x
    beta2 = beta2_rad * 180 / np.pi / 2
    ax.plot(
        x,
        failure_line,
        linestyle="--",
        color="magenta",
        label=f"Cohesion: {cohesion:.2f}\n"
        f"Friction Angle: {friction_angle:.2f}°\n"
        f"Beta Angle: {beta2:.2f}°",
    )

    centers = (np.asarray(sigma1) + np.asarray(sigma3)) / 2
    radii = (np.asarray(sigma1) - np.asarray(sigma3)) / 2
    for s1, s3 in zip(sigma1, sigma3, strict=False):
        shear_stress, normal_stress = estimate_mohrs_circle(s1, s3)
        (line,) = ax.plot(normal_stress, shear_stress, **kwargs)
        # Plot lines from center to tangent points
        center = (s1 + s3) / 2
        radius = (s1 - s3) / 2
        # Find the index of the current circle's tangent point
        idx = np.where(np.isclose(centers, center) & np.isclose(radii, radius))[0][0]
        ax.plot(
            [center, tangent_x[idx]],
            [0, tangent_y[idx]],
            color=line.get_color(),
            linestyle=":",
        )
        # Plot the tangent and center points
        ax.plot(center, 0, "o", markersize=3, color=line.get_color())
        ax.plot(
            tangent_x[idx], tangent_y[idx], "o", markersize=5, color=line.get_color()
        )

    ax.set_xlabel("Normal Stress (σ)")
    ax.set_ylabel("Shear Stress (τ)")
    ax.set_title("Mohr's Circle")
    ax.grid(True)
    ax.axis("equal")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend()

    return ax


def estimate_rock_strength(sigma1, sigma3):
    """Estimate rock strength parameters from triaxial test data (sigma1 vs sigma3).

    This function performs a linear regression on the major (sigma1) and minor (sigma3)
    principal stresses to determine the unconfined compressive strength (UCS) and
    the parameter 'n'. From these, it calculates the cohesion and the internal
    friction angle based on the Mohr-Coulomb failure criterion. It also generates
    a plot of sigma1 vs sigma3 with the best-fit line and annotations.

    Args:
        sigma1 (np.ndarray or float): Major principal stresses.
        sigma3 (np.ndarray or float): Minor principal stresses.

    Returns:
        tuple[float, float, float]: A tuple containing the cohesion, internal friction angle,
                                    and unconfined compressive strength (UCS).

    Assumptions:
        - Linear Mohr-Coulomb regression in principal-stress space
          (``sigma1 = UCS + q * sigma3``) using consistent stress units
          (e.g., ``MPa`` or ``psi``).
        - Assumes isotropic intact rock and linear strength envelope across the
          laboratory triaxial confining pressures.

    References:
        Jaeger, J.C., Cook, N.G.W., and Zimmerman, R.W. (2007). Fundamentals of
        Rock Mechanics, 4th ed., Blackwell Publishing, Ch. 4.
    """
    n, ucs = np.polyfit(sigma3, sigma1, 1)

    sin_phi = (n - 1) / (n + 1)
    phi = np.arcsin(sin_phi)
    cohesion = ucs * (1 - np.sin(phi)) / (2 * np.cos(phi))
    internal_friction_angle = math.degrees(phi)

    _, ax = plt.subplots()
    ax.plot(sigma3, sigma1, "o")
    x = np.linspace(0, np.max(sigma3), 100)
    ax.plot(
        x,
        n * np.asarray(x) + ucs,
        "r-",
        label=f"UCS: {ucs:.2f}\n"
        f"Cohesion: {cohesion:.2f}\n"
        f"Friction Angle: {internal_friction_angle:.2f}°",
    )
    ax.set_xlabel("Sigma 3 (Minor Principal Stress)")
    ax.set_ylabel("Sigma 1 (Major Principal Stress)")
    ax.set_title("Rock Strength Analysis")
    ax.set_xlim(left=-10)
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(True)

    return cohesion, internal_friction_angle, ucs
