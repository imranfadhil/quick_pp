"""Permeability estimation correlations from petrophysical logs and rock types.

Provides empirical permeability equations including Choo, Timur, Coates, Tixier,
Morris-Biggs, and Kozeny-Carman models, along with Swirr basis conversion,
Buckles irreducible saturation estimation, and log10 core calibration helpers.
"""

from typing import Any, Dict, Optional

import numpy as np
from scipy.optimize import lsq_linear

from quick_pp import logger


def _log_range(label: str, values, fmt: str = ".3e", unit: str = "") -> None:
    """Safely log min/max range for both numpy/pandas arrays and Python scalars."""
    try:
        arr = np.asarray(values, dtype=float)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return
        suffix = f" {unit}" if unit else ""
        logger.debug(
            f"{label} range: {float(np.min(finite)):{fmt}} - {float(np.max(finite)):{fmt}}{suffix}"
        )
    except Exception:
        pass


def _return_like(value, *inputs):
    """Preserve scalar return when all inputs are scalar, otherwise return ndarray."""
    if all(np.ndim(x) == 0 for x in inputs if x is not None):
        return float(np.asarray(value, dtype=float))
    return value


def choo_permeability(
    vclay,
    vsilt,
    phit,
    B: Optional[Any] = None,
    A: Optional[float] = None,
    C: Optional[float] = None,
    m: Any = 2.0,
    c_clay: float = 6.0,
    c_silt: float = 3.0,
):
    """Estimate permeability using Choo's equation. Suitable for shaly sand
    formations.

    $$k = \\frac{A \\cdot \\phi_t^B}{10^{c_{clay} V_{clay} + c_{silt} V_{silt}}}$$

    When ``B`` is None, it is computed from cementation exponent ``m`` (scalar or
    depth-varying array, e.g. ``M_CALC``) and Choo pore-geometry constant ``C``
    as ``B = m * ((2 / C) + 1) + 2``.

    Args:
        vclay (np.ndarray or float): Volume of clay in fraction.
        vsilt (np.ndarray or float): Volume of silt in fraction.
        phit (np.ndarray or float): Total porosity in fraction.
        B (np.ndarray or float, optional): Porosity exponent. If None, calculated from ``m`` and ``C``.
        A (float, optional): Prefactor constant based on ``0.125 * rg**2 / 10``. Defaults to 1.65e7.
        C (float, optional): Choo pore-geometry constant used when ``B`` is None. Defaults to 1.78.
        m (np.ndarray or float, optional): Cementation exponent (scalar or continuous array) used when
            ``B`` is None. Defaults to 2.0.
        c_clay (float, optional): Clay log10 attenuation coefficient. Defaults to 6.0.
        c_silt (float, optional): Silt log10 attenuation coefficient. Defaults to 3.0.

    Returns:
        np.ndarray or float: Choo's permeability in mD.
    """
    A_val = 1.65e7 if A is None else float(A)
    C_val = 1.78 if C is None else float(C)
    if C_val <= 0:
        raise ValueError("Choo constant C must be > 0")
    if B is None:
        if np.ndim(m) == 0:
            B_val: Any = float(m) * ((2.0 / C_val) + 1.0) + 2.0
        else:
            B_val = np.asarray(m, dtype=float) * ((2.0 / C_val) + 1.0) + 2.0
    else:
        B_val = float(B) if np.ndim(B) == 0 else np.asarray(B, dtype=float)

    b_arr = np.asarray(B_val, dtype=float)
    b_finite = b_arr[np.isfinite(b_arr)]
    b_log = (
        f"{float(b_finite[0]):.3f}"
        if b_arr.ndim == 0 and b_finite.size == 1
        else (
            f"median={float(np.median(b_finite)):.3f} [{float(np.min(b_finite)):.3f}-{float(np.max(b_finite)):.3f}]"
            if b_finite.size > 0
            else "nan"
        )
    )
    logger.debug(
        f"Calculating Choo permeability with A={A_val}, B={b_log}, C={C_val}, "
        f"c_clay={c_clay}, c_silt={c_silt}"
    )
    vc = np.asarray(vclay, dtype=float)
    vs = np.asarray(vsilt, dtype=float)
    phi = np.asarray(phit, dtype=float)
    valid = (
        np.isfinite(vc)
        & np.isfinite(vs)
        & np.isfinite(phi)
        & (phi > 0.0)
        & np.isfinite(b_arr)
    )
    safe_phi = np.where(valid, phi, 0.1)
    safe_vc = np.where(valid, vc, 0.0)
    safe_vs = np.where(valid, vs, 0.0)
    safe_b = np.where(valid, b_arr, 3.0)
    exponent = np.clip(float(c_clay) * safe_vc + float(c_silt) * safe_vs, -20.0, 20.0)
    raw = A_val * np.power(safe_phi, safe_b) / np.power(10.0, exponent)
    permeability = np.where(valid, raw, np.nan)
    _log_range("Choo permeability", permeability, unit="mD")
    return _return_like(permeability, vclay, vsilt, phit, m if B is None else B)


def kozeny_carman_permeability(phit, S: float = 0.01):
    """Estimate permeability using Kozeny-Carman's equation. Generally suitable
    for clean and unconsolidated sands.

    $$k = \\frac{\\phi^3}{5 S^2 (1 - \\phi)^2}$$

    Args:
        phit (np.ndarray or float): Porosity in fraction (0 < phi < 1).
        S (float, optional): Specific surface area factor of the grains (> 0). Defaults to 0.01.

    Returns:
        np.ndarray or float: Permeability in mD.
    """
    S_val = float(S)
    if not np.isfinite(S_val) or S_val <= 0.0:
        raise ValueError("Kozeny-Carman specific surface area factor S must be > 0")
    logger.debug(f"Calculating Kozeny-Carman permeability with S={S_val}")
    phi = np.asarray(phit, dtype=float)
    valid = np.isfinite(phi) & (phi > 0.0) & (phi < 1.0)
    safe_phi = np.where(valid, np.clip(phi, 1e-6, 0.999), 0.1)
    raw = np.power(safe_phi, 3.0) / (5.0 * (S_val**2) * np.power(1.0 - safe_phi, 2.0))
    permeability = np.where(valid, raw, np.nan)
    _log_range("Kozeny-Carman permeability", permeability, unit="mD")
    return _return_like(permeability, phit)


def timur_permeability(
    phit,
    Swirr,
    a: float = 0.136,
    b: float = 4.4,
    c: float = 2.0,
):
    """Estimate permeability based on Timur (1968) empirical equation
    established on 155 sandstone samples from 3 different oil fields in North
    America. Best suited for sandstones.

    In percent units: ``k = a * phi_pct**b / Swirr_pct**c``.
    Classic Timur (1968) defaults: ``a=0.136, b=4.4, c=2.0``.

    Args:
        phit (np.ndarray or float): Porosity in fraction (v/v).
        Swirr (np.ndarray or float): Irreducible water saturation in fraction (v/v).
        a (float, optional): Multiplier constant. Defaults to 0.136.
        b (float, optional): Porosity exponent. Defaults to 4.4.
        c (float, optional): Irreducible water saturation exponent. Defaults to 2.0.

    Returns:
        np.ndarray or float: Permeability in mD.
    """
    logger.debug(f"Calculating Timur permeability (a={a}, b={b}, c={c})")
    phi = np.asarray(phit, dtype=float)
    sw = np.asarray(Swirr, dtype=float)
    valid = np.isfinite(phi) & np.isfinite(sw) & (phi > 0.0) & (sw > 0.0)
    safe_phi = np.where(valid, phi, 0.1)
    safe_sw = np.where(valid, np.maximum(sw, 1e-4), 0.2)
    raw = (
        float(a)
        * np.power(safe_phi * 100.0, float(b))
        / np.power(safe_sw * 100.0, float(c))
    )
    permeability = np.where(valid, raw, np.nan)
    _log_range("Timur permeability", permeability, unit="mD")
    return _return_like(permeability, phit, Swirr)


def coates_permeability(
    phie,
    Swirr,
    a: float = 1.0,
    C: float = 100.0,
    b: float = 2.0,
    c: float = 2.0,
):
    """Estimate permeability based on Coates (1974) / Coates Free-Fluid equation.
    Suitable for sandstones, including shaly formations.

    For fraction (v/v) inputs:
    ``k = ((C * phie**b / a) * max(1 - Swirr, 0) / Swirr)**c``.
    Classic Coates (1974) defaults: ``a=1.0, C=100.0, b=2.0, c=2.0``.

    Args:
        phie (np.ndarray or float): Effective porosity in fraction (v/v).
        Swirr (np.ndarray or float): Irreducible water saturation in fraction (v/v).
        a (float, optional): Lithology/calibration denominator constant (> 0). Defaults to 1.0.
        C (float, optional): Multiplier constant. Defaults to 100.0.
        b (float, optional): Inner porosity exponent (outer is b*c). Defaults to 2.0.
        c (float, optional): Outer free-fluid ratio exponent. Defaults to 2.0.

    Returns:
        np.ndarray or float: Coates permeability in mD.
    """
    a_val = float(a)
    if not np.isfinite(a_val) or a_val <= 0.0:
        raise ValueError("Coates constant a must be > 0")
    logger.debug(f"Calculating Coates permeability with a={a_val}, C={C}, b={b}, c={c}")
    phi = np.asarray(phie, dtype=float)
    sw = np.asarray(Swirr, dtype=float)
    valid = np.isfinite(phi) & np.isfinite(sw) & (phi > 0.0) & (sw > 0.0)
    safe_phi = np.where(valid, phi, 0.1)
    safe_sw = np.where(valid, np.clip(sw, 1e-4, 1.0), 0.2)
    free_fluid_ratio = np.maximum(1.0 - safe_sw, 0.0) / safe_sw
    raw = np.power(
        (float(C) * np.power(safe_phi, float(b)) / a_val) * free_fluid_ratio, float(c)
    )
    permeability = np.where(valid, raw, np.nan)
    _log_range("Coates permeability", permeability, unit="mD")
    return _return_like(permeability, phie, Swirr)


def tixier_permeability(
    phit,
    Swirr,
    C: float = 250.0,
    b: float = 3.0,
    c: float = 2.0,
):
    """Estimate permeability based on Tixier (1949). Suitable for clean formations
    at irreducible water saturation.

    For fraction (v/v) inputs: ``k = (C * phit**b / Swirr)**c``.
    Classic Tixier (1949) defaults: ``C=250.0, b=3.0, c=2.0`` (``62500 * phit**6 / Swirr**2``).

    Args:
        phit (np.ndarray or float): Porosity in fraction (v/v).
        Swirr (np.ndarray or float): Irreducible water saturation in fraction (v/v).
        C (float, optional): Multiplier constant. Defaults to 250.0.
        b (float, optional): Inner porosity exponent. Defaults to 3.0.
        c (float, optional): Outer exponent. Defaults to 2.0.

    Returns:
        np.ndarray or float: Permeability in mD.
    """
    logger.debug(f"Calculating Tixier permeability (C={C}, b={b}, c={c})")
    phi = np.asarray(phit, dtype=float)
    sw = np.asarray(Swirr, dtype=float)
    valid = np.isfinite(phi) & np.isfinite(sw) & (phi > 0.0) & (sw > 0.0)
    safe_phi = np.where(valid, phi, 0.1)
    safe_sw = np.where(valid, np.maximum(sw, 1e-4), 0.2)
    raw = np.power(float(C) * np.power(safe_phi, float(b)) / safe_sw, float(c))
    permeability = np.where(valid, raw, np.nan)
    _log_range("Tixier permeability", permeability, unit="mD")
    return _return_like(permeability, phit, Swirr)


def morris_biggs_permeability(
    phit,
    C: float,
    Swirr,
    b: float = 3.0,
    c: float = 2.0,
):
    """Estimate permeability based on Morris and Biggs (1967). Suitable for sandstone
    reservoirs.

    $$k = \\left(\\frac{C \\cdot \\phi^b}{S_{wirr}}\\right)^c$$

    Args:
        phit (np.ndarray or float): Porosity in fraction (v/v).
        C (float): Fluid-dependent constant: 250 for medium oil, 79 (or 80) for gas.
        Swirr (np.ndarray or float): Irreducible water saturation in fraction (v/v).
        b (float, optional): Inner porosity exponent. Defaults to 3.0.
        c (float, optional): Outer exponent. Defaults to 2.0.

    Returns:
        np.ndarray or float: Permeability in mD.
    """
    logger.debug(f"Calculating Morris-Biggs permeability with C={C}, b={b}, c={c}")
    phi = np.asarray(phit, dtype=float)
    sw = np.asarray(Swirr, dtype=float)
    c_arr = np.asarray(C, dtype=float)
    valid = (
        np.isfinite(phi)
        & np.isfinite(sw)
        & np.isfinite(c_arr)
        & (phi > 0.0)
        & (sw > 0.0)
        & (c_arr > 0.0)
    )
    safe_phi = np.where(valid, phi, 0.1)
    safe_sw = np.where(valid, np.maximum(sw, 1e-4), 0.2)
    safe_c = np.where(valid, c_arr, 250.0)
    raw = np.power(safe_c * np.power(safe_phi, float(b)) / safe_sw, float(c))
    permeability = np.where(valid, raw, np.nan)
    _log_range("Morris-Biggs permeability", permeability, unit="mD")
    return _return_like(permeability, phit, C, Swirr)


def morris_biggs_modified_permeability(phit, phie, Vbwi, C: float = 100.0):
    """Estimate permeability based on modified Morris and Biggs (1967) / bound-water
    volume formulation. Suitable for shaly sandstone reservoirs.

    $$k = \\left(C \\cdot \\phi_e^2 \\cdot \\frac{\\max(\\phi_t - V_{bwi}, 0)}{V_{bwi}}\\right)^2$$

    Args:
        phit (np.ndarray or float): Total porosity in fraction (v/v).
        phie (np.ndarray or float): Effective porosity in fraction (v/v).
        Vbwi (np.ndarray or float): Bulk volume of irreducible/bound water in fraction (v/v).
        C (float, optional): Multiplier constant. Defaults to 100.0.

    Returns:
        np.ndarray or float: Permeability in mD.
    """
    logger.debug(f"Calculating modified Morris-Biggs permeability (C={C})")
    pt = np.asarray(phit, dtype=float)
    pe = np.asarray(phie, dtype=float)
    vb = np.asarray(Vbwi, dtype=float)
    valid = (
        np.isfinite(pt)
        & np.isfinite(pe)
        & np.isfinite(vb)
        & (pt > 0.0)
        & (pe > 0.0)
        & (vb > 0.0)
    )
    safe_pt = np.where(valid, pt, 0.2)
    safe_pe = np.where(valid, pe, 0.15)
    safe_vb = np.where(valid, np.maximum(vb, 1e-4), 0.05)
    mobile_pore = np.maximum(safe_pt - safe_vb, 0.0)
    raw = np.power(float(C) * np.power(safe_pe, 2.0) * mobile_pore / safe_vb, 2.0)
    permeability = np.where(valid, raw, np.nan)
    _log_range("Modified Morris-Biggs permeability", permeability, unit="mD")
    return _return_like(permeability, phit, phie, Vbwi)


def buckles_swirr(
    phi,
    bvw_irr: float,
    swirr_min: float = 0.02,
    swirr_max: float = 0.99,
):
    """Estimate depth-varying irreducible water saturation via Buckles (1965) hyperbola.

    $$S_{wirr}(z) = \\text{clip}\\left(\\frac{\\text{BVW}_{irr}}{\\phi(z)}, S_{wirr,\\min}, S_{wirr,\\max}\\right)$$

    Args:
        phi (np.ndarray or float): Porosity in fraction (v/v).
        bvw_irr (float): Constant bulk volume irreducible water (fraction v/v, e.g. 0.02 - 0.12).
        swirr_min (float, optional): Lower physical clamp. Defaults to 0.02.
        swirr_max (float, optional): Upper physical clamp. Defaults to 0.99.

    Returns:
        np.ndarray or float: Modeled Swirr in fraction (v/v).
    """
    bvw_val = float(bvw_irr)
    if not np.isfinite(bvw_val) or bvw_val <= 0.0:
        raise ValueError("Buckles BVW_irr must be > 0")
    phi_arr = np.asarray(phi, dtype=float)
    valid = np.isfinite(phi_arr) & (phi_arr > 0.0)
    safe_phi = np.where(valid, np.maximum(phi_arr, 1e-4), 0.1)
    raw = np.clip(bvw_val / safe_phi, float(swirr_min), float(swirr_max))
    res = np.where(valid, raw, np.nan)
    return _return_like(res, phi)


def convert_swirr_basis(
    swirr,
    phit,
    phie,
    from_basis: str,
    to_basis: str,
    swirr_min: float = 0.02,
    swirr_max: float = 0.99,
):
    """Convert irreducible water saturation between total and effective porosity bases.

    Using the standard Juhasz / Dual-Water identity with $S_{wb} = 1 - \\phi_e / \\phi_t$:
    - Effective -> Total: $S_{wirr,t} = S_{wb} + (1 - S_{wb}) S_{wirr,e}$
    - Total -> Effective: $S_{wirr,e} = (S_{wirr,t} - S_{wb}) / (1 - S_{wb})$

    Args:
        swirr (np.ndarray or float): Input irreducible water saturation (fraction).
        phit (np.ndarray or float): Total porosity (fraction).
        phie (np.ndarray or float): Effective porosity (fraction).
        from_basis (str): Source basis ('total' or 'effective').
        to_basis (str): Target basis ('total' or 'effective').
        swirr_min (float, optional): Lower physical clamp. Defaults to 0.02.
        swirr_max (float, optional): Upper physical clamp. Defaults to 0.99.

    Returns:
        np.ndarray or float: Converted Swirr in target basis.
    """
    fb = str(from_basis or "").strip().lower()
    tb = str(to_basis or "").strip().lower()
    sw_arr = np.asarray(swirr, dtype=float)
    if fb == tb or fb not in ("total", "effective") or tb not in ("total", "effective"):
        return _return_like(sw_arr, swirr)

    pt = np.asarray(phit, dtype=float)
    pe = np.asarray(phie, dtype=float)
    valid = (
        np.isfinite(sw_arr)
        & np.isfinite(pt)
        & np.isfinite(pe)
        & (pt > 1e-4)
        & (pe > 1e-4)
    )
    safe_pt = np.where(valid, np.maximum(pt, 1e-4), 0.2)
    safe_pe = np.where(valid, np.clip(pe, 1e-4, safe_pt), 0.15)
    swb = np.clip(1.0 - safe_pe / safe_pt, 0.0, 0.95)

    if fb == "effective" and tb == "total":
        conv = swb + (1.0 - swb) * sw_arr
    else:
        conv = (sw_arr - swb) / np.maximum(1.0 - swb, 0.05)

    conv = np.clip(conv, float(swirr_min), float(swirr_max))
    # Where PHIT/PHIE are unavailable, fall back to the original Swirr value
    out = np.where(valid, conv, sw_arr)
    return _return_like(out, swirr, phit, phie)


def calibrate_empirical_permeability(
    method: str,
    cperm,
    phi,
    *,
    swirr=None,
    vclay=None,
    vsilt=None,
    vsh_lam=None,
    phie=None,
    vbwi=None,
    mb_c_array=None,
    m_array=None,
    use_thomas_stieber: bool = False,
    fit_exponents: bool = False,
    current_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Calibrate empirical permeability parameters to core permeability (CPERM) in log10(mD) space.

    Minimizes sum of squared residuals in log10(mD), matching standard core parity
    metrics (log10 RMSE / log10 bias / multiplicative factor error).

    Args:
        method (str): One of 'choo', 'kozeny_carman', 'timur', 'tixier', 'coates',
            'morris_biggs', 'morris_biggs_modified'.
        cperm (array-like): Core permeability measurements (mD, > 0).
        phi (array-like): Matched porosity values (fraction, > 0).
        swirr (array-like, optional): Matched Swirr values (fraction) for Swirr-based equations.
        vclay (array-like, optional): Matched clay volume (fraction) for Choo.
        vsilt (array-like, optional): Matched silt volume (fraction) for Choo.
        vsh_lam (array-like, optional): Matched laminar shale fraction when TS is active.
        phie (array-like, optional): Matched effective porosity (fraction) for Modified Morris-Biggs.
        vbwi (array-like, optional): Matched bulk volume irreducible/bound water (fraction) for Modified Morris-Biggs.
        mb_c_array (array-like, optional): Per-sample Morris-Biggs C values (e.g., 79 gas / 250 oil under 'auto').
        m_array (array-like, optional): Per-sample continuous cementation exponent m(z) for Choo when auto_B is active.
        use_thomas_stieber (bool, optional): Whether horizontal permeability is scaled by (1 - Vsh_lam).
        fit_exponents (bool, optional): When True and sample count/spread permit, fit exponents
            in addition to the scaling prefactor (bounded to physically realistic ranges).
        current_params (dict, optional): Existing parameter values to anchor fixed parameters.

    Returns:
        dict: Calibrated parameter subset, sample count, and before/after log10 RMSE & bias.
    """
    m_key = str(method or "").strip().lower()
    cur = dict(current_params or {})

    k_arr = np.asarray(cperm, dtype=float).ravel()
    p_arr = np.asarray(phi, dtype=float).ravel()
    if k_arr.shape != p_arr.shape:
        raise ValueError("cperm and phi must have the same length")

    mask = (
        np.isfinite(k_arr)
        & np.isfinite(p_arr)
        & (k_arr >= 1e-4)
        & (p_arr > 1e-4)
        & (p_arr < 0.999)
    )

    ts_scale = np.ones_like(k_arr, dtype=float)
    if use_thomas_stieber and vsh_lam is not None:
        vlam = np.clip(
            np.nan_to_num(np.asarray(vsh_lam, dtype=float).ravel(), nan=0.0), 0.0, 0.99
        )
        ts_scale = np.maximum(1.0 - vlam, 1e-2)

    if m_key == "choo":
        if vclay is None or vsilt is None:
            raise ValueError(
                "vclay and vsilt are required to calibrate Choo permeability"
            )
        vc_arr = np.asarray(vclay, dtype=float).ravel()
        vs_arr = np.asarray(vsilt, dtype=float).ravel()
        mask &= np.isfinite(vc_arr) & np.isfinite(vs_arr)
    elif m_key in ("timur", "tixier", "coates", "morris_biggs"):
        if swirr is None:
            raise ValueError(f"swirr is required to calibrate {m_key} permeability")
        sw_arr = np.asarray(swirr, dtype=float).ravel()
        mask &= (
            np.isfinite(sw_arr)
            & (sw_arr > 1e-3)
            & (sw_arr < (0.995 if m_key == "coates" else 1.0))
        )
    elif m_key == "morris_biggs_modified":
        if phie is None or vbwi is None:
            raise ValueError(
                "phie and vbwi are required to calibrate morris_biggs_modified permeability"
            )
        pe_arr = np.asarray(phie, dtype=float).ravel()
        vb_arr = np.asarray(vbwi, dtype=float).ravel()
        mask &= (
            np.isfinite(pe_arr)
            & np.isfinite(vb_arr)
            & (pe_arr > 1e-4)
            & (vb_arr > 1e-4)
            & (p_arr > vb_arr + 1e-4)
        )
    elif m_key != "kozeny_carman":
        raise ValueError(f"Unsupported permeability calibration method: {method}")

    n = int(np.sum(mask))
    if n == 0:
        raise ValueError(
            "No valid matched core permeability plugs available for calibration."
        )

    k_v = k_arr[mask]
    p_v = p_arr[mask]
    ts_v = ts_scale[mask]
    # Remove TS laminar factor so calibration targets k_sand directly
    y_log = np.log10(k_v / ts_v)

    def _metrics(pred_k: np.ndarray) -> Dict[str, Optional[float]]:
        pred_eff = np.asarray(pred_k, dtype=float) * ts_v
        ok = np.isfinite(pred_eff) & (pred_eff > 0)
        if not np.any(ok):
            return {"log10_rmse": None, "log10_bias": None, "factor_error": None}
        diff = np.log10(pred_eff[ok]) - np.log10(k_v[ok])
        rmse = float(np.sqrt(np.mean(diff**2)))
        mae = float(np.mean(np.abs(diff)))
        bias = float(np.mean(diff))
        return {
            "log10_rmse": round(rmse, 4),
            "log10_bias": round(bias, 4),
            "factor_error": round(float(10.0**mae), 2),
        }

    calibrated: Dict[str, Any] = {}
    notes: list[str] = []

    if m_key == "choo":
        vc_v = vc_arr[mask]
        vs_v = vs_arr[mask]
        c_clay = float(cur.get("c_clay", 6.0))
        c_silt = float(cur.get("c_silt", 3.0))
        cur_m = float(cur.get("m", 2.0))
        cur_C = float(cur.get("C", 1.78))
        cur_A = float(cur.get("A", 1.65e7))
        if cur.get("auto_B") or cur.get("B") is None:
            if m_array is not None:
                m_arr = np.asarray(m_array, dtype=float).ravel()
                if m_arr.shape != k_arr.shape:
                    raise ValueError("m_array and cperm must have the same length")
                m_v = np.where(
                    np.isfinite(m_arr[mask]) & (m_arr[mask] > 0.5),
                    m_arr[mask],
                    cur_m,
                )
                cur_B: Any = m_v * ((2.0 / cur_C) + 1.0) + 2.0
            else:
                cur_B = cur_m * ((2.0 / cur_C) + 1.0) + 2.0
        else:
            cur_B = float(cur.get("B", 3.0))
        before_k = choo_permeability(
            vc_v, vs_v, p_v, B=cur_B, A=cur_A, c_clay=c_clay, c_silt=c_silt
        )

        log_phi = np.log10(p_v)
        shale_term = c_clay * vc_v + c_silt * vs_v
        if fit_exponents and n >= 3 and float(np.std(log_phi)) > 0.02:
            X = np.column_stack([np.ones(n), log_phi])
            sol = lsq_linear(X, y_log + shale_term, bounds=([2.0, 1.0], [9.0, 8.0]))
            A_opt = float(10.0 ** sol.x[0])
            B_opt: Any = float(sol.x[1])
            calibrated = {
                "A": round(A_opt, 1),
                "B": round(B_opt, 3),
                "auto_B": False,
            }
        else:
            log_A = float(np.mean(y_log + shale_term - cur_B * log_phi))
            A_opt = float(10.0 ** np.clip(log_A, 2.0, 9.0))
            B_opt = cur_B
            calibrated = {"A": round(A_opt, 1)}
            if fit_exponents and n < 3:
                notes.append("Fewer than 3 plugs: calibrated prefactor A only.")

        after_k = choo_permeability(
            vc_v, vs_v, p_v, B=B_opt, A=A_opt, c_clay=c_clay, c_silt=c_silt
        )

    elif m_key == "kozeny_carman":
        cur_s = float(cur.get("s", 0.01))
        before_k = kozeny_carman_permeability(p_v, S=cur_s)
        # k = phi^3 / (5 * S^2 * (1 - phi)^2) -> log10(k) = log10(base) - 2*log10(S)
        base_log = np.log10(np.power(p_v, 3.0) / (5.0 * np.power(1.0 - p_v, 2.0)))
        log_s = 0.5 * float(np.mean(base_log - y_log))
        s_opt = float(np.clip(10.0**log_s, 1e-4, 1.0))
        calibrated = {"s": round(s_opt, 5)}
        after_k = kozeny_carman_permeability(p_v, S=s_opt)

    elif m_key == "timur":
        sw_v = sw_arr[mask]
        cur_a = float(cur.get("timur_a", 0.136))
        cur_b = float(cur.get("timur_b", 4.4))
        cur_c = float(cur.get("timur_c", 2.0))
        before_k = timur_permeability(p_v, sw_v, a=cur_a, b=cur_b, c=cur_c)

        log_phi_pct = np.log10(p_v * 100.0)
        log_sw_pct = np.log10(sw_v * 100.0)
        phi_spread = float(np.std(log_phi_pct)) > 0.02
        sw_spread = float(np.std(log_sw_pct)) > 0.02
        collinear = False
        if phi_spread and sw_spread and n >= 3:
            corr_val = float(np.corrcoef(log_phi_pct, log_sw_pct)[0, 1])
            collinear = bool(np.isfinite(corr_val) and abs(corr_val) >= 0.95)

        if fit_exponents and n >= 5 and phi_spread and sw_spread and not collinear:
            X = np.column_stack([np.ones(n), log_phi_pct, -log_sw_pct])
            sol = lsq_linear(X, y_log, bounds=([-4.0, 1.5, 0.5], [3.0, 7.0, 4.0]))
            a_opt = float(10.0 ** sol.x[0])
            b_opt = float(sol.x[1])
            c_opt = float(sol.x[2])
            calibrated = {
                "timur_a": round(a_opt, 5),
                "timur_b": round(b_opt, 3),
                "timur_c": round(c_opt, 3),
            }
        elif fit_exponents and n >= 3 and phi_spread and collinear:
            # Under Buckles Swirr = BVW_irr / phi, log(phi) and -log(Swirr) are collinear;
            # hold Swirr exponent c fixed and fit (a, b) cleanly without rank deficiency.
            X = np.column_stack([np.ones(n), log_phi_pct])
            sol = lsq_linear(
                X, y_log + cur_c * log_sw_pct, bounds=([-4.0, 1.5], [3.0, 7.0])
            )
            a_opt = float(10.0 ** sol.x[0])
            b_opt = float(sol.x[1])
            c_opt = cur_c
            calibrated = {
                "timur_a": round(a_opt, 5),
                "timur_b": round(b_opt, 3),
            }
            notes.append(
                "Porosity and Swirr are collinear (|r| >= 0.95, e.g., Buckles mode): "
                "held Swirr exponent c fixed and calibrated prefactor a & porosity exponent b."
            )
        else:
            log_a = float(np.mean(y_log - cur_b * log_phi_pct + cur_c * log_sw_pct))
            a_opt = float(10.0 ** np.clip(log_a, -4.0, 3.0))
            b_opt, c_opt = cur_b, cur_c
            calibrated = {"timur_a": round(a_opt, 5)}
            if fit_exponents:
                notes.append(
                    "Insufficient plug count or Swirr spread for exponent fit: calibrated prefactor a only."
                )

        after_k = timur_permeability(p_v, sw_v, a=a_opt, b=b_opt, c=c_opt)

    elif m_key == "coates":
        sw_v = sw_arr[mask]
        cur_a = float(cur.get("coates_a", 1.0))
        cur_b = float(cur.get("coates_b", 2.0))
        cur_c = float(cur.get("coates_c", 2.0))
        before_k = coates_permeability(p_v, sw_v, a=cur_a, b=cur_b, c=cur_c)

        log_phi = np.log10(p_v)
        log_ffr = np.log10(np.maximum(1.0 - sw_v, 1e-4) / sw_v)
        phi_spread = float(np.std(log_phi)) > 0.02
        ffr_spread = float(np.std(log_ffr)) > 0.02
        collinear = False
        if phi_spread and ffr_spread and n >= 3:
            corr_val = float(np.corrcoef(log_phi, log_ffr)[0, 1])
            collinear = bool(np.isfinite(corr_val) and abs(corr_val) >= 0.95)

        if fit_exponents and n >= 5 and phi_spread and ffr_spread and not collinear:
            # log10(k) = c*log10(100/a) + (c*b)*log10(phi) + c*log10((1-Swirr)/Swirr)
            # Fit [alpha, beta, c] where beta = c*b and alpha = c*log10(100/a)
            X = np.column_stack([np.ones(n), log_phi, log_ffr])
            sol = lsq_linear(X, y_log, bounds=([-2.0, 2.0, 1.0], [10.0, 10.0, 3.5]))
            alpha, beta, c_opt = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
            b_opt = float(np.clip(beta / c_opt, 1.0, 4.0))
            a_opt = float(np.clip(100.0 / (10.0 ** (alpha / c_opt)), 0.05, 50.0))
            calibrated = {
                "coates_a": round(a_opt, 4),
                "coates_b": round(b_opt, 3),
                "coates_c": round(c_opt, 3),
            }
        elif fit_exponents and n >= 3 and phi_spread and collinear:
            # Collinear phi & free-fluid ratio (e.g., Buckles mode): hold outer exponent c fixed
            X = np.column_stack([np.ones(n), log_phi])
            sol = lsq_linear(
                X,
                y_log - cur_c * log_ffr,
                bounds=([-2.0, cur_c * 1.0], [10.0, cur_c * 4.0]),
            )
            alpha, beta = float(sol.x[0]), float(sol.x[1])
            c_opt = cur_c
            b_opt = float(np.clip(beta / cur_c, 1.0, 4.0))
            a_opt = float(np.clip(100.0 / (10.0 ** (alpha / cur_c)), 0.05, 50.0))
            calibrated = {
                "coates_a": round(a_opt, 4),
                "coates_b": round(b_opt, 3),
            }
            notes.append(
                "Porosity and free-fluid ratio are collinear (|r| >= 0.95, e.g., Buckles mode): "
                "held outer exponent c fixed and calibrated constant a & inner exponent b."
            )
        else:
            # With fixed b, c: log10(k(a)) = log10(k(1)) - c*log10(a)
            k_unit = coates_permeability(p_v, sw_v, a=1.0, b=cur_b, c=cur_c)
            log_a = float(np.mean(np.log10(np.maximum(k_unit, 1e-12)) - y_log)) / cur_c
            a_opt = float(np.clip(10.0**log_a, 0.05, 50.0))
            b_opt, c_opt = cur_b, cur_c
            calibrated = {"coates_a": round(a_opt, 4)}
            if fit_exponents:
                notes.append(
                    "Insufficient plug count or Swirr spread for exponent fit: calibrated constant a only."
                )

        after_k = coates_permeability(p_v, sw_v, a=a_opt, b=b_opt, c=c_opt)

    elif m_key in ("tixier", "morris_biggs"):
        sw_v = sw_arr[mask]
        param_name = "tixier_c" if m_key == "tixier" else "mb_c"
        cur_C = float(cur.get(param_name, 250.0))
        mb_c_vec: Optional[np.ndarray] = None
        if m_key == "morris_biggs" and mb_c_array is not None:
            cand_c = np.asarray(mb_c_array, dtype=float).ravel()
            if cand_c.shape == k_arr.shape:
                mb_c_vec = cand_c[mask]
        before_k = (
            tixier_permeability(p_v, sw_v, C=cur_C)
            if m_key == "tixier"
            else morris_biggs_permeability(
                p_v, mb_c_vec if mb_c_vec is not None else cur_C, sw_v
            )
        )
        # k = (C * phi^3 / Swirr)^2 -> log10(k) = 2*log10(C) + 2*log10(phi^3/Swirr)
        base_log = 2.0 * np.log10(np.power(p_v, 3.0) / sw_v)
        log_C = 0.5 * float(np.mean(y_log - base_log))
        C_opt = float(np.clip(10.0**log_C, 10.0, 2000.0))
        calibrated = {param_name: round(C_opt, 2)}
        if (
            m_key == "morris_biggs"
            and mb_c_vec is not None
            and len(np.unique(np.round(mb_c_vec, 1))) > 1
        ):
            notes.append(
                "Mixed oil/gas plugs detected under Auto mode: calibrated a single custom C "
                "(filter to oil or gas intervals separately to keep distinct fluid constants)."
            )
        after_k = (
            tixier_permeability(p_v, sw_v, C=C_opt)
            if m_key == "tixier"
            else morris_biggs_permeability(p_v, C_opt, sw_v)
        )

    elif m_key == "morris_biggs_modified":
        pe_v = pe_arr[mask]
        vb_v = vb_arr[mask]
        cur_C = float(cur.get("mbm_c", 100.0))
        before_k = morris_biggs_modified_permeability(p_v, pe_v, vb_v, C=cur_C)
        # k = (C * phie^2 * (phit - Vbwi) / Vbwi)^2
        base_log = 2.0 * np.log10(
            np.power(pe_v, 2.0) * np.maximum(p_v - vb_v, 1e-4) / vb_v
        )
        log_C = 0.5 * float(np.mean(y_log - base_log))
        C_opt = float(np.clip(10.0**log_C, 5.0, 2000.0))
        calibrated = {"mbm_c": round(C_opt, 2)}
        after_k = morris_biggs_modified_permeability(p_v, pe_v, vb_v, C=C_opt)

    return {
        "method": m_key,
        "count": n,
        "fit_exponents": bool(fit_exponents),
        "calibrated_params": calibrated,
        "before": _metrics(before_k),
        "after": _metrics(after_k),
        "notes": notes,
    }


def estimate_krw(swt, swirr):
    """Estimate permeability based on Park Jones (1945)

    Args:
        swt (np.ndarray or float): Total water saturation.
        swirr (np.ndarray or float): Irreducible water saturation.

    Returns:
        np.ndarray or float: Water relative permeability.
    """
    logger.debug("Calculating water relative permeability (Park Jones 1945)")
    krw = ((swt - swirr) / (1 - swirr)) ** 3
    _log_range("Water relative permeability", krw, fmt=".3f")
    return krw


def estimate_kro(swt, swirr):
    """Estimate permeability based on Park Jones (1945)

    Args:
        swt (np.ndarray or float): Total water saturation.
        swirr (np.ndarray or float): Irreducible water saturation.
    Returns:
        np.ndarray or float: Oil relative permeability.
    """
    logger.debug("Calculating oil relative permeability (Park Jones 1945)")
    kro = ((0.9 - swt) / (0.9 - swirr)) ** 2
    _log_range("Oil relative permeability", kro, fmt=".3f")
    return kro


def estimate_wor(krw, kro, A=2):
    """Estimating Water Oil Ratio of surface production. Based on Pirson (1950).

    Args:
        krw (np.ndarray or float): Water relative permeability.
        kro (np.ndarray or float): Oil relative permeability.
        A (float): Constant. Defaults to 2.
            Light oil: 1 - 5
            Medium oil: 10 - 50
            Heavy oil: > 50
    Returns:
        np.ndarray or float: Water Oil Ratio.
    """
    logger.debug(f"Calculating Water Oil Ratio with constant A={A}")
    wor = (krw / kro) * A
    _log_range("Water Oil Ratio", wor, fmt=".3f")
    return wor


def estimate_wc(wor):
    """Estimating Water Cut of surface production.

    Args:
        wor (np.ndarray or float): Water Oil Ratio.
    Returns:
        np.ndarray or float: Water Cut.
    """
    logger.debug("Calculating Water Cut from Water Oil Ratio")
    wc = wor / (1 + wor)
    _log_range("Water Cut", wc, fmt=".3f")
    return wc
