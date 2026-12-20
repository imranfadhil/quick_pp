"""Source rock evaluation and Total Organic Carbon (TOC) estimation.

Provides the Passey et al. (1990) Delta Log R (ΔlogR) method for identifying
organic-rich source rocks and quantifying TOC (wt%) from wireline resistivity
and porosity logs (sonic DT, bulk density RHOB, or neutron porosity NPHI).
"""

from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from quick_pp import logger

# Default Passey scaling coefficients
# Sonic: 50 us/ft per resistivity decade -> coeff = 1 / 50 = 0.02
DEFAULT_SONIC_COEFF = 0.02
# Density: 0.25 g/cm3 per decade -> coeff = -1 / 0.25 = -4.0 (or -2.5 in AAPG 1990)
DEFAULT_DENSITY_COEFF = -2.5
# Neutron: 0.25 v/v (or 25 p.u.) per decade -> coeff = +4.0 (for fraction 0-1)
DEFAULT_NEUTRON_COEFF = 4.0

# Standard kerogen petrophysical defaults (Tissot & Welte; Vernik & Landis 1996; Passey et al. 2010)
DEFAULT_KEROGEN_DENSITY = (
    1.20  # g/cm3 (consistent with Config.MINERALS_LOG_VALUE["KEROGEN"]["RHOB"])
)
DEFAULT_KEROGEN_NPHI = 0.65  # v/v apparent hydrogen index
DEFAULT_ORGANIC_CARBON_FRACTION = (
    0.80  # k_oc: g organic carbon per g kerogen (~0.75-0.85)
)
DEFAULT_SOURCE_ROCK_TOC_CUTOFF = (
    2.0  # wt% (Peters & Cassa 1994 "Very Good" source rock)
)
DEFAULT_SOURCE_ROCK_VSH_MIN = (
    0.40  # Minimum shale volume gate to avoid Passey HC-sand false positives
)


def hood_ro_to_lom(
    ro: Union[float, np.ndarray, pd.Series],
) -> Union[float, np.ndarray, pd.Series]:
    """Convert Vitrinite Reflectance (Ro %) to Level of Organic Metamorphism (LOM).

    Based on Hood et al. (1975) empirical maturity scale:
    Ro = 0.40 -> LOM ~ 6.0 (Immature)
    Ro = 0.60 -> LOM ~ 8.3 (Onset of oil window)
    Ro = 0.80 -> LOM ~ 9.6 (Peak oil generation)
    Ro = 1.00 -> LOM ~ 10.6 (Condensate window)
    Ro = 1.20 -> LOM ~ 11.4 (Wet gas)
    Ro = 2.00 -> LOM ~ 13.3 (Dry gas)

    Args:
        ro: Vitrinite reflectance in percent (e.g. 0.8 for 0.8% Ro).

    Returns:
        Level of Organic Metamorphism (LOM, typically 6 to 14).

    Assumptions:
        - Empirical correlation between vitrinite reflectance (``Ro`` in ``%``)
          and thermal maturity index (``LOM``) valid primarily for Type I–III
          kerogen across ``LOM ~ 6–14`` (immature to dry-gas window).

    References:
        Hood, A., Gutjahr, C.C.M., and Heacock, R.L. (1975). Organic
        Metamorphism and the Generation of Petroleum. AAPG Bulletin, 59(6),
        986-996.
    """
    ro_arr = np.asarray(ro, dtype=float)
    # Clip Ro to physically realistic range [0.2, 5.0]
    ro_safe = np.clip(ro_arr, 0.2, 5.0)
    # Natural logarithmic fit accurate across Hood's chart (R^2 > 0.99)
    lom_calc = 10.59 + 4.54 * np.log(ro_safe)
    lom_clamped = np.clip(lom_calc, 6.0, 18.0)

    if np.isscalar(ro):
        return float(lom_clamped)
    return lom_clamped


def hood_lom_to_ro(
    lom: Union[float, np.ndarray, pd.Series],
) -> Union[float, np.ndarray, pd.Series]:
    """Convert Level of Organic Metamorphism (LOM) to Vitrinite Reflectance (Ro %).

    Args:
        lom: Hood et al. (1975) LOM value (typically 6 to 14).

    Returns:
        Vitrinite reflectance (Ro in %).

    Assumptions:
        - Empirical inverse of the Hood et al. (1975) thermal maturity scale;
          ``LOM`` dimensionless (typically ``6–14``), output ``Ro`` in ``%``.

    References:
        Hood, A., Gutjahr, C.C.M., and Heacock, R.L. (1975). Organic
        Metamorphism and the Generation of Petroleum. AAPG Bulletin, 59(6),
        986-996.
    """
    lom_arr = np.asarray(lom, dtype=float)
    lom_safe = np.clip(lom_arr, 6.0, 18.0)
    ro_calc = np.exp((lom_safe - 10.59) / 4.54)

    if np.isscalar(lom):
        return float(ro_calc)
    return ro_calc


# provenance: exempt
def get_default_scaling_coeff(
    porosity_type: str = "sonic", poro_values: Optional[np.ndarray] = None
) -> float:
    """Return standard Passey scaling coefficient for the selected porosity log type.

    Args:
        porosity_type: 'sonic' (DT), 'density' (RHOB), or 'neutron' (NPHI).
        poro_values: Optional sample of curve values to infer units (e.g. fraction vs percent).

    Returns:
        Float scaling coefficient.
    """
    ptype = porosity_type.lower()
    if "son" in ptype or "dt" in ptype:
        return DEFAULT_SONIC_COEFF
    elif "den" in ptype or "rho" in ptype:
        return DEFAULT_DENSITY_COEFF
    elif "neu" in ptype or "nphi" in ptype:
        if poro_values is not None:
            max_val = np.nanmax(poro_values)
            if max_val > 1.5:  # Log is in percent (0 - 100 p.u.)
                return 0.04
        return DEFAULT_NEUTRON_COEFF
    return DEFAULT_SONIC_COEFF


def passey_delta_log_r(
    resistivity: Union[float, np.ndarray, pd.Series],
    porosity_log: Union[float, np.ndarray, pd.Series],
    r_baseline: float,
    poro_baseline: float,
    porosity_type: str = "sonic",
    scaling_coeff: Optional[float] = None,
    porosity_unit: Optional[str] = None,
) -> Union[float, np.ndarray, pd.Series]:
    """Calculate Delta Log R (ΔlogR) from deep resistivity and a porosity log.

    Following Passey et al. (1990):
    ΔlogR = log10(R / R_baseline) + coeff * (Poro_log - Poro_baseline)

    Strictly enforces canonical Passey units:
      - ``sonic``: ``us/ft`` (converts via ``quick_pp.core.units`` when ``porosity_unit`` is supplied;
        rejects unannotated metric ``us/m`` logs > 250 us/ft)
      - ``density``: ``g/cm3`` (converts ``kg/m3`` when ``porosity_unit`` is supplied)
      - ``neutron``: fractional ``v/v`` (converts ``%`` / ``p.u.`` when ``porosity_unit`` is supplied)

    Assumptions:
        - Canonical Passey log units: sonic ``us/ft``, density ``g/cm³``,
          neutron ``v/v``, deep resistivity ``ohm.m``.
        - Requires a valid lean, water-saturated, non-organic shale baseline
          (``R_baseline``, ``Poro_baseline``) at comparable compaction depth.

    References:
        Passey, Q.R., Creaney, S., Kulla, J.B., Moretti, F.J., and Stroud, J.D.
        (1990). A Practical Model for Organic Richness from Porosity and
        Resistivity Logs. AAPG Bulletin, 74(12), 1777-1794.
    """
    from quick_pp.core.units import convert_unit

    if r_baseline <= 0:
        raise ValueError(f"r_baseline must be positive, got {r_baseline}")

    is_series = isinstance(resistivity, pd.Series) or isinstance(
        porosity_log, pd.Series
    )
    is_scalar = np.isscalar(resistivity) and np.isscalar(porosity_log)

    r_arr = np.asarray(resistivity, dtype=float)
    p_arr = np.asarray(porosity_log, dtype=float)
    p_base = float(poro_baseline)
    ptype = str(porosity_type or "sonic").strip().lower()

    if porosity_unit is not None:
        if "son" in ptype or "dt" in ptype:
            p_arr = convert_unit(p_arr, porosity_unit, "us/ft", dimension="slowness")
            p_base = float(
                convert_unit(p_base, porosity_unit, "us/ft", dimension="slowness")
            )
        elif "den" in ptype or "rho" in ptype:
            p_arr = convert_unit(p_arr, porosity_unit, "g/cm3", dimension="density")
            p_base = float(
                convert_unit(p_base, porosity_unit, "g/cm3", dimension="density")
            )
        elif "neu" in ptype or "nphi" in ptype:
            p_arr = convert_unit(p_arr, porosity_unit, "v/v", dimension="porosity")
            p_base = float(
                convert_unit(p_base, porosity_unit, "v/v", dimension="porosity")
            )
    elif ("son" in ptype or "dt" in ptype) and scaling_coeff is None:
        fin_p = p_arr[np.isfinite(p_arr)]
        if fin_p.size > 0 and float(np.median(fin_p)) > 250.0:
            raise ValueError(
                f"Passey sonic input appears to be metric us/m (median={float(np.median(fin_p)):.1f} > 250); "
                "pass porosity_unit='us/m' or convert to canonical us/ft prior to calling passey_delta_log_r."
            )

    if scaling_coeff is None:
        p_sample = p_arr if not is_scalar else None
        scaling_coeff = get_default_scaling_coeff(porosity_type, p_sample)

    # Resistivity must be strictly positive for log10
    with np.errstate(invalid="ignore", divide="ignore"):
        r_safe = np.where(r_arr > 0, r_arr, np.nan)
        res_ratio = r_safe / r_baseline
        log_res_term = np.log10(res_ratio)
        poro_term = scaling_coeff * (p_arr - p_base)
        delta_log_r = log_res_term + poro_term

    if is_scalar:
        return float(delta_log_r)
    if is_series:
        idx = (
            resistivity.index
            if isinstance(resistivity, pd.Series)
            else porosity_log.index
        )
        return pd.Series(delta_log_r, index=idx, name="DELTA_LOG_R")
    return delta_log_r


def estimate_toc_passey(
    delta_log_r: Union[float, np.ndarray, pd.Series],
    lom: Optional[float] = None,
    ro: Optional[float] = None,
    toc_baseline: float = 0.8,
    clamp_negative: bool = True,
    max_toc: float = 50.0,
) -> Union[float, np.ndarray, pd.Series]:
    """Estimate Total Organic Carbon (TOC in weight %) from Delta Log R.

    Passey et al. (1990) equation:

    $$
    \\mathrm{TOC}=\\Delta\\log R\\;10^{2.297-0.1688\\,\\mathrm{LOM}}
    +\\mathrm{TOC}_{baseline}
    $$

    Args:
        delta_log_r: Calculated ΔlogR curve.
        lom: Level of Organic Metamorphism (typically 6 to 14). Default is 10.5 if neither lom nor ro is given.
        ro: Vitrinite reflectance (% Ro). If provided, converts to LOM via Hood et al. (1975).
        toc_baseline: Background non-source TOC in lean shale (wt%, default 0.8%).
        clamp_negative: If True, where ΔlogR <= 0, TOC is clamped to toc_baseline.
        max_toc: Upper bound clamp for TOC (default 50.0 wt%).

    Returns:
        Estimated Total Organic Carbon in wt%.

    Assumptions:
        - Outputs ``TOC`` in weight percent (``wt%``); assumes organic-rich
          shale with known thermal maturity ``LOM`` (dimensionless, typically
          ``6–12``) and properly calibrated lean-shale baselines.
        - Over-mature gas shales (``LOM > 12``) or conductive pyrite streaks
          introduce large uncertainty without core TOC calibration.

    References:
        Passey, Q.R., Creaney, S., Kulla, J.B., Moretti, F.J., and Stroud, J.D.
        (1990). A Practical Model for Organic Richness from Porosity and
        Resistivity Logs. AAPG Bulletin, 74(12), 1777-1794.
    """
    if lom is None:
        if ro is not None:
            lom = float(hood_ro_to_lom(ro))
        else:
            lom = 10.5  # Standard default: peak oil window
    else:
        raw_lom = float(lom)
        if raw_lom < 6.0 or raw_lom > 18.0:
            logger.warning(
                f"LOM={raw_lom:.2f} outside valid Passey/Hood maturity window [6.0, 18.0]; clamping."
            )
            lom = float(np.clip(raw_lom, 6.0, 18.0))
        else:
            lom = raw_lom

    is_series = isinstance(delta_log_r, pd.Series)
    is_scalar = np.isscalar(delta_log_r)

    dlogr_arr = np.asarray(delta_log_r, dtype=float)

    # Passey maturity exponent
    exponent = 2.297 - 0.1688 * float(lom)
    maturity_factor = 10.0**exponent

    with np.errstate(invalid="ignore"):
        calc_toc = dlogr_arr * maturity_factor + float(toc_baseline)
        if clamp_negative:
            # In non-source intervals where ΔlogR < 0, TOC does not fall below background
            calc_toc = np.where(dlogr_arr < 0, toc_baseline, calc_toc)
        calc_toc = np.clip(calc_toc, 0.0, max_toc)

    if is_scalar:
        return float(calc_toc)
    if is_series:
        return pd.Series(calc_toc, index=delta_log_r.index, name="TOC")
    return calc_toc


# provenance: exempt
def auto_detect_shale_baseline(
    df: pd.DataFrame,
    vsh_col: Optional[str] = None,
    res_col: Optional[str] = None,
    poro_col: Optional[str] = None,
    vsh_threshold: float = 0.65,
) -> Dict[str, Any]:
    """Auto-detect candidate baseline values for lean shale from available curves.

    Looks for water-saturated, high-Vshale intervals where organic richness is lowest
    (low resistivity, typical shale compaction).

    Args:
        df: Well logs dataframe.
        vsh_col: Name of Vshale curve (or candidate like 'VSH_GR', 'VSHALE', 'VCLAY').
        res_col: Name of deep resistivity curve ('RD', 'RT', 'ILD', etc.).
        poro_col: Name of porosity curve ('DT', 'DTC', 'RHOB', 'NPHI').
        vsh_threshold: Minimum Vshale to consider an interval as shale (default 0.65).

    Returns:
        Dict with detected r_baseline, poro_baseline, and method summary.
    """
    cols_upper = {c.upper(): c for c in df.columns}

    # Resolve Vshale curve
    vsh_candidate = None
    if vsh_col and vsh_col.upper() in cols_upper:
        vsh_candidate = cols_upper[vsh_col.upper()]
    else:
        for c in ["VSHALE", "VSH_GR", "VSH_DN", "VCLAY", "GR"]:
            if c in cols_upper:
                vsh_candidate = cols_upper[c]
                break

    # Resolve Resistivity
    res_candidate = None
    if res_col and res_col.upper() in cols_upper:
        res_candidate = cols_upper[res_col.upper()]
    else:
        for c in ["RD", "RT", "ILD", "LLD", "AHT90", "AT90", "RES_DEEP"]:
            if c in cols_upper:
                res_candidate = cols_upper[c]
                break

    # Resolve Porosity
    poro_candidate = None
    if poro_col and poro_col.upper() in cols_upper:
        poro_candidate = cols_upper[poro_col.upper()]
    else:
        for c in ["DT", "DTC", "RHOB", "NPHI"]:
            if c in cols_upper:
                poro_candidate = cols_upper[c]
                break

    if not res_candidate or not poro_candidate:
        return {
            "r_baseline": 2.0,
            "poro_baseline": 80.0
            if poro_candidate and "DT" in poro_candidate.upper()
            else 2.50,
            "res_curve": res_candidate,
            "poro_curve": poro_candidate,
            "status": "default_fallback",
        }

    res_series = pd.to_numeric(df[res_candidate], errors="coerce")
    poro_series = pd.to_numeric(df[poro_candidate], errors="coerce")

    # Filter for shale mask
    if vsh_candidate:
        vsh_vals = pd.to_numeric(df[vsh_candidate], errors="coerce")
        if "GR" in vsh_candidate.upper() and vsh_vals.max() > 1.5:
            # Raw GR instead of fraction
            shale_mask = vsh_vals >= np.nanpercentile(vsh_vals, 70)
        else:
            shale_mask = vsh_vals >= vsh_threshold
    else:
        # Without Vshale, pick the lower 30th percentile of resistivity as candidate shale
        shale_mask = res_series <= res_series.quantile(0.35)

    valid_mask = (
        shale_mask & (res_series > 0.1) & res_series.notna() & poro_series.notna()
    )
    if valid_mask.sum() < 5:
        # Fallback to general median
        valid_mask = (res_series > 0.1) & res_series.notna() & poro_series.notna()

    if valid_mask.sum() == 0:
        return {
            "r_baseline": 2.0,
            "poro_baseline": 80.0 if "DT" in poro_candidate.upper() else 2.50,
            "res_curve": res_candidate,
            "poro_curve": poro_candidate,
            "status": "no_valid_data",
        }

    # For lean shale, resistivity is typically low (1 - 5 ohm.m)
    r_base = float(res_series[valid_mask].median())
    poro_base = float(poro_series[valid_mask].median())

    return {
        "r_baseline": round(r_base, 3),
        "poro_baseline": round(poro_base, 3),
        "res_curve": res_candidate,
        "poro_curve": poro_candidate,
        "shale_samples": int(valid_mask.sum()),
        "status": "auto_detected",
    }


# provenance: exempt
def calibrate_toc_to_core(
    delta_log_r: Union[np.ndarray, pd.Series],
    core_toc: Union[np.ndarray, pd.Series],
) -> Dict[str, Any]:
    """Perform least-squares linear calibration of Delta Log R to core TOC measurements.

    Fits the model: Core_TOC = slope * ΔlogR + intercept

    Args:
        delta_log_r: Log-derived ΔlogR values at core depth points.
        core_toc: Measured core TOC values (wt%).

    Returns:
        Dict with slope, intercept, R2, RMSE, sample_count, and implied LOM.
    """
    x = np.asarray(delta_log_r, dtype=float)
    y = np.asarray(core_toc, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y) & (y >= 0)
    if mask.sum() < 3:
        return {
            "success": False,
            "error": "Insufficient valid core TOC and Delta Log R pairs (minimum 3 required)",
            "sample_count": int(mask.sum()),
        }

    x_valid = x[mask]
    y_valid = y[mask]

    slope, intercept = np.polyfit(x_valid, y_valid, deg=1)
    y_pred = slope * x_valid + intercept

    ss_res = np.sum((y_valid - y_pred) ** 2)
    ss_tot = np.sum((y_valid - np.mean(y_valid)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 else 0.0
    rmse = np.sqrt(np.mean((y_valid - y_pred) ** 2))

    # Derive implied LOM from slope: slope = 10^(2.297 - 0.1688 * LOM)
    implied_lom = None
    if slope > 0:
        implied_lom = (2.297 - np.log10(slope)) / 0.1688
        implied_lom = round(float(np.clip(implied_lom, 6.0, 14.0)), 2)

    return {
        "success": True,
        "slope": round(float(slope), 4),
        "intercept": round(float(intercept), 4),
        "r2": round(float(r2), 4),
        "rmse": round(float(rmse), 4),
        "sample_count": int(mask.sum()),
        "implied_lom": implied_lom,
    }


def estimate_kerogen_volume(
    toc_wt_pct: Union[float, np.ndarray, pd.Series],
    rhob: Union[float, np.ndarray, pd.Series],
    rho_kerogen: float = DEFAULT_KEROGEN_DENSITY,
    k_oc: float = DEFAULT_ORGANIC_CARBON_FRACTION,
    vshale: Optional[Union[float, np.ndarray, pd.Series]] = None,
    vsh_min: float = DEFAULT_SOURCE_ROCK_VSH_MIN,
    toc_min: float = 0.0,
    coal_mask: Optional[Union[np.ndarray, pd.Series]] = None,
    max_vkero: float = 0.50,
) -> Union[float, np.ndarray, pd.Series]:
    """Convert Total Organic Carbon (TOC wt%) to bulk solid kerogen volume fraction (VKERO).

    Standard petrophysical mass-to-volume conversion (Vernik & Landis 1996;
    Sondergeld et al. 2010; Passey et al. 2010):

    $$
    W_{ker}=\\frac{\\mathrm{TOC}_{wt\\%}}{100k_{oc}},\\qquad
    V_{ker}=W_{ker}\\frac{\\rho_b}{\\rho_{ker}}
    $$

    Because Passey ΔlogR also responds to movable hydrocarbons in clean reservoir
    sands, supplying ``vshale`` gates kerogen conversion to shaly rocks
    (``vshale >= vsh_min``) so conventional pay porosity is never stripped.

    Args:
        toc_wt_pct: Total Organic Carbon in weight percent (wt%).
        rhob: Bulk density (g/cm3).
        rho_kerogen: Kerogen grain density in g/cm3 (default 1.20).
        k_oc: Organic carbon weight fraction of kerogen (default 0.80, typical 0.75-0.85).
        vshale: Optional shale/clay volume fraction (0-1) used to gate kerogen to fine-grained rocks.
        vsh_min: Minimum shale volume fraction for kerogen conversion when ``vshale`` is supplied.
        toc_min: Optional minimum TOC (wt%) below which kerogen volume is treated as 0 (lean rock).
        coal_mask: Optional boolean mask of coal beds (excluded so coal is tracked by VCOAL).
        max_vkero: Upper bound clip for bulk kerogen volume fraction (default 0.50 v/v).

    Returns:
        Bulk kerogen volume fraction (v/v) matching the input container type.

    Assumptions:
        - Converts organic carbon weight percent (``TOC`` in ``wt%``) to bulk
          solid kerogen volume fraction (``v/v``) using rock bulk density,
          kerogen grain density (``g/cm³``), and organic-carbon-to-kerogen
          conversion factor ``k_c`` (typically ``1.2–1.4`` by kerogen type/maturity).

    References:
        Schmoker, J.W. (1979). Determination of Organic Content of Appalachian
        Devonian Shales from Formation-Density Logs. AAPG Bulletin, 63(9),
        1504-1537.
        Passey, Q.R., Creaney, S., Kulla, J.B., Moretti, F.J., and Stroud, J.D.
        (1990). A Practical Model for Organic Richness from Porosity and
        Resistivity Logs. AAPG Bulletin, 74(12), 1777-1794.
    """
    if rho_kerogen <= 0:
        raise ValueError(f"rho_kerogen must be positive, got {rho_kerogen}")
    if not (0.0 < k_oc <= 1.0):
        raise ValueError(f"k_oc must be in (0, 1], got {k_oc}")

    is_series = isinstance(toc_wt_pct, pd.Series) or isinstance(rhob, pd.Series)
    is_scalar = (
        np.isscalar(toc_wt_pct)
        and np.isscalar(rhob)
        and vshale is None
        and coal_mask is None
    )

    toc_a = np.asarray(toc_wt_pct, dtype=float)
    rhob_a = np.asarray(rhob, dtype=float)

    with np.errstate(invalid="ignore", divide="ignore"):
        valid = np.isfinite(toc_a) & np.isfinite(rhob_a) & (rhob_a > 0.0)
        w_ker = np.where(
            valid & (toc_a >= float(toc_min)) & (toc_a > 0.0),
            (toc_a / 100.0) / float(k_oc),
            0.0,
        )
        v_ker = np.where(valid, w_ker * (rhob_a / float(rho_kerogen)), np.nan)

        if vshale is not None:
            vsh_a = np.asarray(vshale, dtype=float)
            in_shale = np.isfinite(vsh_a) & (vsh_a >= float(vsh_min))
            v_ker = np.where(valid, np.where(in_shale, v_ker, 0.0), np.nan)

        if coal_mask is not None:
            coal_a = np.asarray(coal_mask, dtype=bool)
            v_ker = np.where(valid & coal_a, 0.0, v_ker)

        v_ker = np.where(
            np.isfinite(v_ker), np.clip(v_ker, 0.0, float(max_vkero)), np.nan
        )

    if is_scalar:
        return float(v_ker)
    if is_series:
        idx = toc_wt_pct.index if isinstance(toc_wt_pct, pd.Series) else rhob.index
        return pd.Series(v_ker, index=idx, name="VKERO")
    return v_ker


# provenance: exempt
def flag_source_rock(
    toc_wt_pct: Union[np.ndarray, pd.Series],
    vshale: Optional[Union[np.ndarray, pd.Series]] = None,
    toc_cutoff: float = DEFAULT_SOURCE_ROCK_TOC_CUTOFF,
    vsh_min: float = DEFAULT_SOURCE_ROCK_VSH_MIN,
    coal_mask: Optional[Union[np.ndarray, pd.Series]] = None,
) -> Union[np.ndarray, pd.Series]:
    """Flag organic-rich source-rock shales (``SOURCE_ROCK_FLAG``: 1 = source rock, 0 = other).

    Follows Peters & Cassa (1994) organic richness (default ``TOC >= 2.0 wt%``)
    gated by fine-grained rock volume (``vshale >= vsh_min``) and excluding coal seams.

    Args:
        toc_wt_pct: Total Organic Carbon in weight percent (wt%).
        vshale: Optional shale/clay volume fraction (0-1).
        toc_cutoff: Minimum TOC (wt%) to flag as organic-rich source rock (default 2.0).
        vsh_min: Minimum shale volume fraction when ``vshale`` is supplied (default 0.40).
        coal_mask: Optional boolean mask excluding coal beds.

    Returns:
        Integer 0/1 array or Series named ``SOURCE_ROCK_FLAG``.
    """
    is_series = isinstance(toc_wt_pct, pd.Series)
    toc_a = np.asarray(toc_wt_pct, dtype=float)
    flag = np.isfinite(toc_a) & (toc_a >= float(toc_cutoff))

    if vshale is not None:
        vsh_a = np.asarray(vshale, dtype=float)
        flag = flag & np.isfinite(vsh_a) & (vsh_a >= float(vsh_min))

    if coal_mask is not None:
        flag = flag & (~np.asarray(coal_mask, dtype=bool))

    out = flag.astype(int)
    if is_series:
        return pd.Series(out, index=toc_wt_pct.index, name="SOURCE_ROCK_FLAG")
    return out
