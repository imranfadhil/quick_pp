"""Explicit SCAL (Special Core Analysis) & Core Corrections submodule for quick_pp.

Provides petrophysically rigorous core-to-log and lab-to-reservoir reconciliation routines:
  1. Stress / Overburden Porosity & Permeability Corrections:
     - `overburden_porosity_correction`: Exponential pore-volume compressibility or power-law
       compaction of ambient core porosity ($\\phi_{amb}$) to reservoir net confining stress ($NCS$).
     - `overburden_permeability_correction`: Exponential stress-sensitivity (David et al., 1994),
       power-law (Jones & Owens, 1980), or Kozeny-Carman porosity-coupled permeability compaction
       from ambient lab stress to reservoir net confining stress ($NCS$).
     - `overburden_poroperm_correction`: Joint stress correction returning $(\\phi_{res}, k_{res})$.
  2. Klinkenberg Gas Slippage Correction:
     - `klinkenberg_permeability_correction`: Converts laboratory gas/air permeability ($k_{air}$)
       at mean flowing pressure ($P_m$) to equivalent liquid permeability ($k_{\\infty}$) via
       Klinkenberg (1941), supporting explicit slippage factor $b$, Jones & Owens (1980) empirical
       correlation, or Sampath & Keighin (1982) porosity-dependent correlation.
  3. Clay-Bound Water (CBW) Corrections for Dean-Stark vs. Humidity-Dried Cores:
     - `humidity_to_total_porosity`: Reconciles humidity-dried core porosity ($\\phi_e$, retains CBW)
       and convection oven-dried / Dean-Stark core porosity ($\\phi_t$, drives off CBW).
     - `dean_stark_cbw_correction` (alias `dean_stark_saturation_correction`): Reconciles
       Dean-Stark total water saturation ($S_{wt}$) with effective water saturation ($S_{we}$)
       and corrects apparent saturations reported on a humidity-dried pore volume basis.
  4. Capillary Pressure ($P_c$) Lab-to-Reservoir Conversion:
     - `pc_lab_to_reservoir`: Converts laboratory $P_{c,lab}$ (air-brine, mercury-air MICP, or
       lab oil-brine) to reservoir $P_{c,res}$ accounting for interfacial tension ($\\sigma$),
       contact angle ($\\theta$), and overburden stress shifts in $\\sqrt{k / \\phi}$.
  5. DataFrame Pipeline Helper:
     - `correct_core_data`: Applies overburden porosity/permeability, clay-bound water,
       Dean-Stark saturation, Klinkenberg permeability, and $P_c$ corrections to a core DataFrame.
  5b. Grain / Matrix Density ($\\rho_{ma}$) Correlation:
     - `fit_grain_density_correlation`: Calibrates an anchored linear grain-density trend
       $\\rho_{ma} = \\rho_{ma,clean} + k \\cdot (\\mathrm{driver} - \\mathrm{driver}_{clean})$
       from paired core grain density (CGD) and a log driver (CGR = Th + K, or GR).
     - `grain_density_from_correlation`: Applies a calibrated correlation to a driver log to
       produce a continuous $\\rho_{ma}(z)$ curve for density-porosity in Lithology & Porosity.
          - `fit_grain_density_correlation_multivariate`: Ridge / Huber-robust multi-log equivalent
            that regresses several robustly-standardized drivers (GR/CGR/SGR, RHOB, NPHI,
            Burke $M$-parameter, acoustic impedance, $\\ldots$) jointly, reporting per-driver
            coefficients, variance-inflation factors, and a Breusch-Pagan heteroscedasticity
            test so heteroscedastic gamma drivers do not dominate the fit.
          - `grain_density_from_correlation_multivariate`: Applies the multivariate fit to aligned
            driver arrays using the stored standardization statistics, clamped to bounds.
  6. Two-Phase Relative Permeability ($k_{rw}, k_{ro}$) & Simulator Handover (`SWOF`):
     - `normalize_water_saturation`: Normalizes water saturation $S_w$ between $S_{wirr}$ and $1 - S_{or}$.
     - `corey_relperm`: Modified Corey (1954) power-law water-oil relative permeability model.
     - `brooks_corey_relperm`: Brooks-Corey (1964) pore-size distribution ($\\lambda$) relative permeability model.
     - `let_relperm`: Lomeland-Ebeltoft-Thomas (LET, 2005) 3-parameter flexible SCAL relative permeability model.
     - `fit_relperm`: Non-linear least-squares fitting of Corey or LET parameters to lab SCAL $(S_w, k_{rw}, k_{ro})$ data.
     - `generate_swof_table`: Generates dynamic reservoir simulator `SWOF` tables (`SW`, `KRW`, `KROW`, `PCOW`).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = [
    "CoreyRelPerm",
    "brooks_corey_relperm",
    "corey_relperm",
    "correct_core_data",
    "estimate_rock_compressibility",
    "extract_endscale_endpoints",
    "generate_jfunc_table",
    "generate_sgof_table",
    "generate_swfn_sgfn_tables",
    "dean_stark_cbw_correction",
    "dean_stark_saturation_correction",
    "estimate_cbw_from_qv",
    "fit_grain_density_correlation",
    "fit_grain_density_correlation_multivariate",
    "fit_relperm",
    "generate_swof_table",
    "grain_density_from_correlation",
    "grain_density_from_correlation_multivariate",
    "humidity_to_total_porosity",
    "klinkenberg_permeability_correction",
    "let_relperm",
    "normalize_water_saturation",
    "overburden_permeability_correction",
    "overburden_poroperm_correction",
    "overburden_porosity_correction",
    "pc_lab_to_reservoir",
]


def overburden_porosity_correction(
    core_poro: Union[float, np.ndarray, pd.Series],
    net_confining_stress: Union[float, np.ndarray, pd.Series],
    compaction_coeff: float = 4e-6,
    ambient_stress: float = 0.0,
    method: str = "exponential",
) -> Union[float, np.ndarray, pd.Series]:
    """Correct ambient core porosity to reservoir net confining stress (NCS).

    Applies either an exponential pore-volume compressibility decay or a power-law
    stress compaction model to account for pore volume reduction under overburden stress:
      - Exponential: $\\phi_{res} = \\phi_{amb} \\exp(-c_{\\phi} \\Delta \\sigma)$
      - Power-law: $\\phi_{res} = \\phi_{amb} (\\sigma_{NCS} / \\sigma_{ref})^{-c_{\\phi}}$

    Args:
        core_poro (float or array-like): Ambient/lab core porosity (frac).
        net_confining_stress (float or array-like): Reservoir net confining stress (psi).
        compaction_coeff (float, optional): Pore compaction coefficient ($1/\\text{psi}$ for
            'exponential', or dimensionless exponent for 'power_law'). Defaults to 4e-6.
        ambient_stress (float, optional): Laboratory measurement confining stress (psi).
            Defaults to 0.0 (or 400.0 psi reference for 'power_law' if <= 0).
        method (str, optional): Compaction model, either 'exponential' or 'power_law'.
            Defaults to 'exponential'.

    Returns:
        float or np.ndarray: Stress-corrected core porosity at reservoir conditions (frac).
    """
    delta_stress = np.maximum(net_confining_stress - ambient_stress, 0.0)
    if method == "power_law":
        ref_stress = ambient_stress if ambient_stress > 0 else 400.0
        stress_ratio = np.maximum(net_confining_stress / ref_stress, 1.0)
        return core_poro * (stress_ratio ** (-compaction_coeff))
    return core_poro * np.exp(-compaction_coeff * delta_stress)


def overburden_permeability_correction(
    core_perm: Union[float, np.ndarray, pd.Series],
    net_confining_stress: Union[float, np.ndarray, pd.Series],
    gamma: float = 3e-5,
    ambient_stress: float = 0.0,
    method: str = "exponential",
    core_poro: Optional[Union[float, np.ndarray, pd.Series]] = None,
    res_poro: Optional[Union[float, np.ndarray, pd.Series]] = None,
    poro_compaction_coeff: float = 4e-6,
    poro_exponent: float = 3.0,
) -> Union[float, np.ndarray, pd.Series]:
    """Correct ambient/laboratory core permeability to reservoir net confining stress (NCS).

    Supports three industry-standard petrophysical stress-compaction formulations:
      - `'exponential'` (David et al., 1994):
          $$k_{res} = k_{amb} \\exp(-\\gamma \\Delta \\sigma)$$
      - `'power_law'` (Jones & Owens, 1980; Ostensen, 1983):
          $$k_{res} = k_{amb} \\left(\\frac{\\sigma_{NCS}}{\\sigma_{ref}}\\right)^{-\\gamma}$$
      - `'kozeny_carman'` (Porosity-coupled grain/pore throat compaction, Amaefule et al., 1993):
          $$k_{res} = k_{amb} \\left(\\frac{\\phi_{res}}{\\phi_{amb}}\\right)^{c} \\left(\\frac{1 - \\phi_{amb}}{1 - \\phi_{res}}\\right)^2$$

    Args:
        core_perm (float or array-like): Ambient/laboratory permeability (mD).
        net_confining_stress (float or array-like): Reservoir net confining stress (psi).
        gamma (float, optional): Permeability stress-sensitivity coefficient ($1/\\text{psi}$ for
            'exponential', or dimensionless exponent for 'power_law'). Defaults to 3e-5.
        ambient_stress (float, optional): Laboratory confining stress (psi). Defaults to 0.0
            (or 400.0 psi reference for 'power_law' if <= 0).
        method (str, optional): Stress correction model: `'exponential'`, `'power_law'`, or
            `'kozeny_carman'`. Defaults to `'exponential'`.
        core_poro (float or array-like, optional): Ambient core porosity (frac), used when
            `method='kozeny_carman'`. Defaults to None.
        res_poro (float or array-like, optional): Stress-corrected reservoir porosity (frac),
            used when `method='kozeny_carman'`. If None and `core_poro` is provided, computed
            via `overburden_porosity_correction`. Defaults to None.
        poro_compaction_coeff (float, optional): Pore compaction coefficient ($1/\\text{psi}$) if
            `res_poro` is inferred from `core_poro`. Defaults to 4e-6.
        poro_exponent (float, optional): Porosity ratio exponent $c$ in `'kozeny_carman'` mode.
            Defaults to 3.0.

    Returns:
        float or np.ndarray: Stress-corrected permeability at reservoir conditions (mD).
    """
    method_clean = method.strip().lower()
    delta_stress = np.maximum(net_confining_stress - ambient_stress, 0.0)

    if method_clean == "power_law":
        ref_stress = ambient_stress if ambient_stress > 0 else 400.0
        stress_ratio = np.maximum(net_confining_stress / ref_stress, 1.0)
        return np.maximum(core_perm * (stress_ratio ** (-gamma)), 0.0)

    if method_clean == "kozeny_carman":
        if core_poro is None:
            raise ValueError(
                "core_poro is required when method='kozeny_carman' in overburden_permeability_correction."
            )
        if res_poro is None:
            res_poro = overburden_porosity_correction(
                core_poro,
                net_confining_stress,
                compaction_coeff=poro_compaction_coeff,
                ambient_stress=ambient_stress,
                method="exponential",
            )
        phi_amb_safe = np.clip(core_poro, 1e-6, 1.0 - 1e-6)
        phi_res_safe = np.clip(res_poro, 1e-6, 1.0 - 1e-6)
        kc_factor = ((phi_res_safe / phi_amb_safe) ** poro_exponent) * (
            ((1.0 - phi_amb_safe) / (1.0 - phi_res_safe)) ** 2.0
        )
        return np.maximum(core_perm * kc_factor, 0.0)

    if method_clean != "exponential":
        raise ValueError(
            f"Unsupported overburden permeability method '{method}'. "
            "Choose from 'exponential', 'power_law', or 'kozeny_carman'."
        )

    return np.maximum(core_perm * np.exp(-gamma * delta_stress), 0.0)


def overburden_poroperm_correction(
    core_poro: Union[float, np.ndarray, pd.Series],
    core_perm: Union[float, np.ndarray, pd.Series],
    net_confining_stress: Union[float, np.ndarray, pd.Series],
    poro_compaction_coeff: float = 4e-6,
    perm_compaction_coeff: float = 3e-5,
    ambient_stress: float = 0.0,
    method: str = "exponential",
) -> Tuple[Union[float, np.ndarray, pd.Series], Union[float, np.ndarray, pd.Series]]:
    """Jointly correct ambient core porosity and permeability to reservoir net confining stress.

    Args:
        core_poro (float or array-like): Ambient core porosity (frac).
        core_perm (float or array-like): Ambient core permeability (mD).
        net_confining_stress (float or array-like): Reservoir net confining stress (psi).
        poro_compaction_coeff (float, optional): Porosity compaction coefficient. Defaults to 4e-6.
        perm_compaction_coeff (float, optional): Permeability stress-sensitivity coefficient.
            Defaults to 3e-5.
        ambient_stress (float, optional): Laboratory confining stress (psi). Defaults to 0.0.
        method (str, optional): `'exponential'`, `'power_law'`, or `'kozeny_carman'`.
            Defaults to `'exponential'`.

    Returns:
        tuple: `(poro_res, perm_res)` corrected to reservoir net confining stress.
    """
    poro_method = (
        "power_law" if method.strip().lower() == "power_law" else "exponential"
    )
    poro_res = overburden_porosity_correction(
        core_poro,
        net_confining_stress,
        compaction_coeff=poro_compaction_coeff,
        ambient_stress=ambient_stress,
        method=poro_method,
    )
    perm_res = overburden_permeability_correction(
        core_perm,
        net_confining_stress,
        gamma=perm_compaction_coeff,
        ambient_stress=ambient_stress,
        method=method,
        core_poro=core_poro,
        res_poro=poro_res,
        poro_compaction_coeff=poro_compaction_coeff,
    )
    return poro_res, perm_res


def klinkenberg_permeability_correction(
    k_air: Union[float, np.ndarray, pd.Series],
    mean_pore_pressure: Union[float, np.ndarray, pd.Series],
    b_factor: Optional[Union[float, np.ndarray, pd.Series]] = None,
    method: str = "jones_owens",
    poro: Optional[Union[float, np.ndarray, pd.Series]] = None,
) -> Union[float, np.ndarray, pd.Series]:
    """Correct laboratory gas/air permeability for gas slippage (Klinkenberg effect).

    Converts measured gas permeability ($k_{air}$) at a given mean flowing pore pressure ($P_m$)
    to equivalent liquid permeability ($k_{liquid}$) using Klinkenberg (1941):
      $$k_{liquid} = \\frac{k_{air}}{1 + b / P_m}$$

    If `b_factor` is not provided, it is estimated via empirical correlation:
      - `'jones_owens'` (Jones & Owens, 1980, default): $b = 12.64 \\cdot k_{air}^{-0.33}$ (psi)
      - `'sampath_keighin'` (Sampath & Keighin, 1982): $b = 13.85 \\cdot (k_{air} / \\phi)^{-0.53}$ (psi)

    Args:
        k_air (float or array-like): Measured gas/air permeability (mD).
        mean_pore_pressure (float or array-like): Mean flowing pore pressure (psi).
        b_factor (float or array-like, optional): Klinkenberg gas slippage factor (psi).
            If None, estimated from `k_air` using `method`. Defaults to None.
        method (str, optional): Empirical correlation for `b_factor` when `b_factor=None`:
            `'jones_owens'` or `'sampath_keighin'`. Defaults to `'jones_owens'`.
        poro (float or array-like, optional): Core porosity (frac), required when
            `method='sampath_keighin'`. Defaults to None.

    Returns:
        float or np.ndarray: Equivalent liquid permeability (mD).
    """
    is_scalar = (
        np.isscalar(k_air)
        and np.isscalar(mean_pore_pressure)
        and (b_factor is None or np.isscalar(b_factor))
    )
    k_safe = np.maximum(k_air, 1e-6)
    p_safe = np.maximum(mean_pore_pressure, 1e-6)
    if b_factor is None:
        method_clean = method.strip().lower()
        if method_clean == "sampath_keighin":
            if poro is None:
                raise ValueError(
                    "poro is required when method='sampath_keighin' in klinkenberg_permeability_correction."
                )
            phi_safe = np.maximum(poro, 1e-4)
            b_factor = 13.85 * ((k_safe / phi_safe) ** (-0.53))
        else:
            b_factor = 12.64 * (k_safe ** (-0.33))
    res = np.where(k_air > 0, k_air / (1.0 + (b_factor / p_safe)), 0.0)
    return float(res) if is_scalar else res


def estimate_cbw_from_qv(
    qv: Union[float, np.ndarray, pd.Series],
    phit: Union[float, np.ndarray, pd.Series],
    water_salinity: Union[float, np.ndarray, pd.Series] = 10000.0,
) -> Union[float, np.ndarray, pd.Series]:
    """Estimate bulk volume of clay-bound water ($V_{cbw} = \\phi_t S_{wb}$) from $Q_v$ and salinity.

    Uses the Hill, Shirley, and Klein (1979) empirical relationship:
      $$S_{wb} = (0.084 \\cdot C_{sal}^{-0.5} + 0.22) \\cdot Q_v, \\quad V_{cbw} = \\phi_t \\cdot S_{wb}$$

    Args:
        qv (float or array-like): Cation exchange capacity per unit pore volume (meq/cc).
        phit (float or array-like): Total porosity (frac).
        water_salinity (float or array-like, optional): Formation water salinity (ppm).
            Defaults to 10000.0.

    Returns:
        float or np.ndarray: Bulk volume fraction of clay-bound water $V_{cbw}$ (v/v).
    """
    sal_safe = np.maximum(water_salinity, 1.0)
    swb = np.clip((0.084 * (sal_safe**-0.5) + 0.22) * np.maximum(qv, 0.0), 0.0, 1.0)
    return np.clip(phit * swb, 0.0, np.maximum(phit, 0.0))


def humidity_to_total_porosity(
    core_poro: Union[float, np.ndarray, pd.Series],
    cbw: Union[float, np.ndarray, pd.Series],
    oven_dried: bool = False,
) -> Union[float, np.ndarray, pd.Series]:
    """Reconcile humidity-dried vs. oven-dried / Dean-Stark core plug porosity against PHIT and PHIE.

    Humidity-dried core plugs (e.g., 60°C at 40% RH) retain clay-bound water (CBW) and
    therefore measure effective porosity ($\\phi_e$). Convection oven-dried or Dean-Stark
    extracted core plugs (e.g., 105-115°C) drive off CBW and measure total porosity ($\\phi_t$).

    - When `oven_dried=False` (default): converts humidity-dried core porosity ($\\phi_e$)
      to total porosity ($\\phi_t = \\phi_{core} + V_{cbw}$).
    - When `oven_dried=True`: converts oven-dried / Dean-Stark core porosity ($\\phi_t$)
      to effective porosity ($\\phi_e = \\phi_{core} - V_{cbw}$).

    Args:
        core_poro (float or array-like): Measured core porosity (frac).
        cbw (float or array-like): Bulk volume of clay-bound water (frac, v/v),
            i.e., $V_{sh} \\cdot \\phi_{sh}$ or $\\phi_t - \\phi_e$.
        oven_dried (bool, optional): If True, treats input `core_poro` as oven-dried /
            Dean-Stark ($\\phi_t$) and subtracts `cbw` to return $\\phi_e$. If False, treats
            input as humidity-dried ($\\phi_e$) and adds `cbw` to return $\\phi_t$.
            Defaults to False.

    Returns:
        float or np.ndarray: Reconciled total porosity (or effective porosity if
            `oven_dried=True`), clipped to [0.0, 1.0] (frac).
    """
    reconciled_poro = core_poro - cbw if oven_dried else core_poro + cbw
    return np.clip(reconciled_poro, 0.0, 1.0)


def dean_stark_cbw_correction(
    core_sw: Union[float, np.ndarray, pd.Series],
    swb: Optional[Union[float, np.ndarray, pd.Series]] = None,
    cbw: Optional[Union[float, np.ndarray, pd.Series]] = None,
    phit: Optional[Union[float, np.ndarray, pd.Series]] = None,
    phie: Optional[Union[float, np.ndarray, pd.Series]] = None,
    qv: Optional[Union[float, np.ndarray, pd.Series]] = None,
    water_salinity: float = 10000.0,
    to_effective: bool = True,
    reported_on_humidity_poro: bool = False,
) -> Union[float, np.ndarray, pd.Series]:
    """Correct and reconcile water saturation between Dean-Stark and humidity-dried cores for CBW.

    In Dean-Stark distillation (toluene/xylene extraction at >105°C), extracted water includes
    both free/capillary water and clay-bound water (CBW), yielding total water saturation ($S_{wt}$).
    In contrast, capillary pressure tests on humidity-dried plugs (or effective porosity models)
    represent effective water saturation ($S_{we}$). Furthermore, if Dean-Stark water volume is
    divided by humidity-dried pore volume ($\\phi_e$) rather than total pore volume ($\\phi_t$),
    the reported saturation is artificially inflated by $1 / (1 - S_{wb})$.

    Clay-bound water saturation $S_{wb} \\in [0, 1)$ can be supplied directly via `swb`, or inferred from:
      1. `cbw` and `phit`: $S_{wb} = V_{cbw} / \\phi_t$
      2. `phit` and `phie`: $S_{wb} = (\\phi_t - \\phi_e) / \\phi_t$
      3. `qv` and `water_salinity` (Hill-Shirley-Klein, 1979): $S_{wb} = (0.084 C_{sal}^{-0.5} + 0.22) Q_v$

     Transformations:
      - Optional denominator fix (`reported_on_humidity_poro=True`):
          $$S_{wt} = S_{w,reported} \\cdot (1 - S_{wb})$$
      - Total-to-Effective (`to_effective=True`, default — Dean-Stark $S_{wt} \\to S_{we}$):
          $$S_{we} = \\text{clip}\\left(\\frac{S_{wt} - S_{wb}}{1 - S_{wb}}, 0.0, 1.0\\right)$$
      - Effective-to-Total (`to_effective=False` — humidity-dried/capillary $S_{we} \\to S_{wt}$):
          $$S_{wt} = \\text{clip}\\left(S_{we} (1 - S_{wb}) + S_{wb}, 0.0, 1.0\\right)$$

    Args:
        core_sw (float or array-like): Core water saturation (frac).
        swb (float or array-like, optional): Bound water saturation fraction of total pore volume.
        cbw (float or array-like, optional): Bulk volume of clay-bound water (v/v).
        phit (float or array-like, optional): Total porosity (frac).
        phie (float or array-like, optional): Effective porosity (frac).
        qv (float or array-like, optional): Cation exchange capacity per unit pore volume (meq/cc).
        water_salinity (float, optional): Formation water salinity (ppm) for Hill-Shirley-Klein.
            Defaults to 10000.0.
        to_effective (bool, optional): If True, converts total water saturation ($S_{wt}$) to
            effective saturation ($S_{we}$) by stripping CBW. If False, converts effective
            saturation ($S_{we}$) to total saturation ($S_{wt}$) by adding CBW. Defaults to True.
        reported_on_humidity_poro (bool, optional): Set True if Dean-Stark water volume was
            erroneously normalized by humidity-dried pore volume ($\\phi_e$) instead of $\\phi_t$.
            Defaults to False.

    Returns:
        float or np.ndarray: CBW-corrected core water saturation (frac), clipped to [0.0, 1.0].
    """
    if swb is None:
        if cbw is not None and phit is not None:
            swb = cbw / np.maximum(phit, 1e-6)
        elif phit is not None and phie is not None:
            swb = (phit - phie) / np.maximum(phit, 1e-6)
        elif qv is not None:
            sal_safe = np.maximum(water_salinity, 1.0)
            swb = (0.084 * (sal_safe**-0.5) + 0.22) * np.maximum(qv, 0.0)
        else:
            raise ValueError(
                "Must provide one of: `swb`, (`cbw` and `phit`), (`phit` and `phie`), or `qv`."
            )

    swb_clipped = np.clip(swb, 0.0, 0.99)
    sw_work = core_sw * (1.0 - swb_clipped) if reported_on_humidity_poro else core_sw

    if to_effective:
        res = (sw_work - swb_clipped) / np.maximum(1.0 - swb_clipped, 1e-6)
    else:
        res = sw_work * (1.0 - swb_clipped) + swb_clipped

    return np.clip(res, 0.0, 1.0)


dean_stark_saturation_correction = dean_stark_cbw_correction


def pc_lab_to_reservoir(
    pc_lab: Union[float, np.ndarray, pd.Series],
    ift_lab: float = 72.0,
    theta_lab: float = 0.0,
    ift_res: float = 30.0,
    theta_res: float = 30.0,
    poro_amb: Optional[Union[float, np.ndarray, pd.Series]] = None,
    perm_amb: Optional[Union[float, np.ndarray, pd.Series]] = None,
    poro_res: Optional[Union[float, np.ndarray, pd.Series]] = None,
    perm_res: Optional[Union[float, np.ndarray, pd.Series]] = None,
) -> Union[float, np.ndarray, pd.Series]:
    """Convert laboratory capillary pressure ($P_{c,lab}$) to reservoir conditions ($P_{c,res}$).

    Scales capillary pressure for fluid interfacial tension ($\\sigma$) and wetting contact angle
    ($\\theta$), and optionally accounts for overburden stress shifts in pore throat geometry via
    Leverett $J$-function invariance:
      $$P_{c,res} = P_{c,lab} \\cdot \\frac{\\sigma_{res} |\\cos\\theta_{res}|}{\\sigma_{lab} |\\cos\\theta_{lab}|} \\cdot \\sqrt{\\frac{k_{amb} / \\phi_{amb}}{k_{res} / \\phi_{res}}}$$

    Common laboratory fluid systems:
      - Air-Brine (porous plate / centrifuge): $\\sigma_{lab} \\approx 72$ dynes/cm, $\\theta_{lab} = 0^\\circ$
      - Mercury-Air (MICP): $\\sigma_{lab} \\approx 485$ dynes/cm, $\\theta_{lab} = 140^\\circ$
      - Lab Oil-Brine: $\\sigma_{lab} \\approx 48$ dynes/cm, $\\theta_{lab} = 30^\\circ$

    Args:
        pc_lab (float or array-like): Laboratory capillary pressure (psi).
        ift_lab (float, optional): Laboratory interfacial tension (dynes/cm). Defaults to 72.0.
        theta_lab (float, optional): Laboratory contact angle (degrees). Defaults to 0.0.
        ift_res (float, optional): Reservoir interfacial tension (dynes/cm). Defaults to 30.0.
        theta_res (float, optional): Reservoir contact angle (degrees). Defaults to 30.0.
        poro_amb (float or array-like, optional): Ambient lab porosity (frac). Defaults to None.
        perm_amb (float or array-like, optional): Ambient lab permeability (mD). Defaults to None.
        poro_res (float or array-like, optional): Reservoir stress-corrected porosity (frac).
            Defaults to None.
        perm_res (float or array-like, optional): Reservoir stress-corrected permeability (mD).
            Defaults to None.

    Returns:
        float or np.ndarray: Reservoir capillary pressure $P_{c,res}$ (psi).
    """
    denom_lab = max(float(ift_lab) * abs(np.cos(np.radians(theta_lab))), 1e-9)
    num_res = float(ift_res) * abs(np.cos(np.radians(theta_res)))
    fluid_scale = num_res / denom_lab

    stress_scale = 1.0
    if (
        poro_amb is not None
        and perm_amb is not None
        and poro_res is not None
        and perm_res is not None
    ):
        rqi_amb = np.maximum(perm_amb, 1e-9) / np.maximum(poro_amb, 1e-6)
        rqi_res = np.maximum(perm_res, 1e-9) / np.maximum(poro_res, 1e-6)
        stress_scale = np.sqrt(rqi_amb / rqi_res)

    return np.maximum(pc_lab * fluid_scale * stress_scale, 0.0)


def correct_core_data(
    df: pd.DataFrame,
    net_confining_stress: Optional[Union[float, str, np.ndarray, pd.Series]] = None,
    mean_pore_pressure: Optional[Union[float, str, np.ndarray, pd.Series]] = None,
    cbw: Optional[Union[bool, float, str, np.ndarray, pd.Series]] = None,
    compaction_coeff: float = 4e-6,
    perm_compaction_coeff: Optional[float] = None,
    ambient_stress: float = 0.0,
    compaction_method: str = "exponential",
    b_factor: Optional[Union[float, str, np.ndarray, pd.Series]] = None,
    klinkenberg_method: str = "jones_owens",
    oven_dried: bool = False,
    correct_dean_stark: bool = False,
    dean_stark_to_effective: bool = True,
    reported_on_humidity_poro: bool = False,
    poro_col: str = "CPORE",
    perm_col: str = "CPERM",
    sw_col: str = "CSW",
    replace_ori: bool = False,
) -> pd.DataFrame:
    """Apply SCAL overburden, clay-bound water, Dean-Stark, and Klinkenberg corrections to a DataFrame.

    Args:
        df (pd.DataFrame): DataFrame containing core data (`poro_col`, `perm_col`, and/or `sw_col`).
        net_confining_stress (float, str, or array-like, optional): Net confining stress (psi)
            or column name in `df`. If provided, applies `overburden_porosity_correction` (and
            `overburden_permeability_correction` if `perm_compaction_coeff` is specified).
        mean_pore_pressure (float, str, or array-like, optional): Mean flowing pore pressure (psi)
            or column name in `df`. If provided, applies `klinkenberg_permeability_correction`.
        cbw (bool, float, str, or array-like, optional): Clay-bound water volume fraction (v/v),
            column name in `df`, or True to infer `PHIT - PHIE` from `df`. If provided,
            applies `humidity_to_total_porosity`.
        compaction_coeff (float, optional): Pore compaction coefficient for overburden
            porosity correction (1/psi). Typical values: 4.5e-6 (1/psi) for well-consolidated sandstone,
            8e-6 (1/psi) for friable/poorly cemented sandstone, and 2.5e-6 (1/psi) for carbonate that is
            stiff/well-cemented limestone/dolomite. Defaults to 4e-6.
        perm_compaction_coeff (float, optional): Permeability stress-sensitivity coefficient $\\gamma$
            for overburden permeability correction when `net_confining_stress` is provided.
            Defaults to None.
        ambient_stress (float, optional): Lab confining stress (psi). Defaults to 0.0.
        compaction_method (str, optional): `'exponential'`, `'power_law'`, or `'kozeny_carman'`.
            Defaults to `'exponential'`.
        b_factor (float, str, or array-like, optional): Klinkenberg slippage factor (psi).
            Defaults to None.
        klinkenberg_method (str, optional): `'jones_owens'` or `'sampath_keighin'`.
            Defaults to `'jones_owens'`.
        oven_dried (bool, optional): Passed to `humidity_to_total_porosity`. Defaults to False.
        correct_dean_stark (bool, optional): If True and `sw_col` is present in `df`, applies
            `dean_stark_cbw_correction` using `cbw` or `PHIT`/`PHIE`. Defaults to False.
        dean_stark_to_effective (bool, optional): Passed as `to_effective` to
            `dean_stark_cbw_correction`. Defaults to True.
        reported_on_humidity_poro (bool, optional): Passed to `dean_stark_cbw_correction`.
            Defaults to False.
        poro_col (str, optional): Core porosity column name. Defaults to `'CPORE'`.
        perm_col (str, optional): Core permeability column name. Defaults to `'CPERM'`.
        sw_col (str, optional): Core water saturation column name. Defaults to `'CSW'`.
        replace_ori (bool, optional): If False, preserves uncorrected columns with `_AMB`,
            `_AIR`, and `_RAW` suffixes. Defaults to False.

    Returns:
        pd.DataFrame: DataFrame with corrected core porosity, permeability, and/or saturation.
    """
    df = df.copy()

    def _resolve_arg(val):
        if isinstance(val, str) and val in df.columns:
            return df[val]
        return val

    cbw_val = None
    if cbw is not None:
        if cbw is True:
            if "PHIT" in df.columns and "PHIE" in df.columns:
                cbw_val = (df["PHIT"] - df["PHIE"]).clip(lower=0.0)
            else:
                raise ValueError(
                    "Cannot infer CBW when cbw=True: 'PHIT' and 'PHIE' columns are required."
                )
        else:
            cbw_val = _resolve_arg(cbw)

    poro_amb = None
    poro_res = None
    if poro_col in df.columns and (net_confining_stress is not None or cbw is not None):
        if not replace_ori and f"{poro_col}_AMB" not in df.columns:
            df[f"{poro_col}_AMB"] = df[poro_col]

        poro = pd.to_numeric(df[poro_col], errors="coerce")
        poro_amb = poro.copy()
        if net_confining_stress is not None:
            ncs = _resolve_arg(net_confining_stress)
            poro_method = (
                "power_law"
                if compaction_method.strip().lower() == "power_law"
                else "exponential"
            )
            poro = overburden_porosity_correction(
                poro,
                ncs,
                compaction_coeff=compaction_coeff,
                ambient_stress=ambient_stress,
                method=poro_method,
            )
        poro_res = poro.copy()
        if cbw_val is not None:
            poro = humidity_to_total_porosity(poro, cbw_val, oven_dried=oven_dried)
        df[poro_col] = poro

    if perm_col in df.columns and (
        mean_pore_pressure is not None
        or (net_confining_stress is not None and perm_compaction_coeff is not None)
    ):
        if not replace_ori and f"{perm_col}_AIR" not in df.columns:
            df[f"{perm_col}_AIR"] = df[perm_col]

        perm = pd.to_numeric(df[perm_col], errors="coerce")
        if mean_pore_pressure is not None:
            mpp = _resolve_arg(mean_pore_pressure)
            b_val = _resolve_arg(b_factor) if b_factor is not None else None
            poro_for_klink = (
                pd.to_numeric(df[poro_col], errors="coerce")
                if poro_col in df.columns
                else None
            )
            perm = pd.Series(
                np.where(
                    perm.notna(),
                    klinkenberg_permeability_correction(
                        perm,
                        mpp,
                        b_factor=b_val,
                        method=klinkenberg_method,
                        poro=poro_for_klink,
                    ),
                    np.nan,
                ),
                index=df.index,
            )
        if net_confining_stress is not None and perm_compaction_coeff is not None:
            ncs = _resolve_arg(net_confining_stress)
            perm = pd.Series(
                np.where(
                    perm.notna(),
                    overburden_permeability_correction(
                        perm,
                        ncs,
                        gamma=perm_compaction_coeff,
                        ambient_stress=ambient_stress,
                        method=compaction_method,
                        core_poro=poro_amb,
                        res_poro=poro_res,
                        poro_compaction_coeff=compaction_coeff,
                    ),
                    np.nan,
                ),
                index=df.index,
            )
        df[perm_col] = perm

    if correct_dean_stark and sw_col in df.columns:
        if not replace_ori and f"{sw_col}_RAW" not in df.columns:
            df[f"{sw_col}_RAW"] = df[sw_col]
        csw = pd.to_numeric(df[sw_col], errors="coerce")
        phit_ref = (
            df["PHIT"]
            if "PHIT" in df.columns
            else (df[poro_col] if poro_col in df.columns else None)
        )
        phie_ref = df["PHIE"] if "PHIE" in df.columns else None
        df[sw_col] = dean_stark_cbw_correction(
            csw,
            cbw=cbw_val,
            phit=phit_ref,
            phie=phie_ref,
            to_effective=dean_stark_to_effective,
            reported_on_humidity_poro=reported_on_humidity_poro,
        )

    return df


def normalize_water_saturation(
    sw: Union[float, np.ndarray, pd.Series, Sequence[float]],
    swirr: float = 0.15,
    sor: float = 0.20,
) -> Union[float, np.ndarray, pd.Series]:
    """Compute normalized mobile water saturation $S_{wn} \\in [0, 1]$ between $S_{wirr}$ and $1 - S_{or}$.

    $$S_{wn} = \\text{clip}\\left(\\frac{S_w - S_{wirr}}{1 - S_{wirr} - S_{or}}, 0.0, 1.0\\right)$$

    Args:
        sw: Water saturation (fraction).
        swirr: Irreducible water saturation $S_{wirr}$ (fraction). Defaults to 0.15.
        sor: Residual oil/hydrocarbon saturation $S_{or}$ (fraction). Defaults to 0.20.

    Returns:
        Normalized water saturation $S_{wn} \\in [0.0, 1.0]$.
    """
    denom = max(1.0 - float(swirr) - float(sor), 1e-6)
    is_scalar = np.isscalar(sw)
    is_series = isinstance(sw, pd.Series)
    sw_arr = np.asarray(sw, dtype=float)
    swn = np.clip((sw_arr - float(swirr)) / denom, 0.0, 1.0)
    if is_scalar:
        return float(swn)
    if is_series:
        return pd.Series(swn, index=sw.index, name="SWN")
    return swn


def corey_relperm(
    sw: Union[float, np.ndarray, pd.Series, Sequence[float]],
    swirr: float = 0.15,
    sor: float = 0.20,
    krw_max: float = 0.30,
    kro_max: float = 0.90,
    nw: float = 3.0,
    no: float = 2.5,
    mu_w: float = 0.5,
    mu_o: float = 1.5,
) -> Dict[str, np.ndarray]:
    """Compute water-oil relative permeability ($k_{rw}, k_{ro}$) using the modified Corey (1954) power-law model.

    $$k_{rw}(S_w) = k_{rw,\\max} \\cdot (S_{wn})^{n_w}, \\quad k_{ro}(S_w) = k_{ro,\\max} \\cdot (1 - S_{wn})^{n_o}$$

    Args:
        sw: Water saturation array or scalar (fraction).
        swirr: Irreducible water saturation $S_{wirr}$. Defaults to 0.15.
        sor: Residual hydrocarbon saturation $S_{or}$. Defaults to 0.20.
        krw_max: Endpoint water relative permeability at $1 - S_{or}$. Defaults to 0.30.
        kro_max: Endpoint oil relative permeability at $S_{wirr}$. Defaults to 0.90.
        nw: Corey water exponent $n_w > 0$. Defaults to 3.0.
        no: Corey oil exponent $n_o > 0$. Defaults to 2.5.
        mu_w: Water viscosity (cP) for fractional flow calculation. Defaults to 0.5.
        mu_o: Oil viscosity (cP) for fractional flow calculation. Defaults to 1.5.

    Returns:
        dict: Dictionary containing `sw`, `swn`, `krw`, `kro`, and `fw` (fractional water cut).
    """
    sw_arr = np.atleast_1d(np.asarray(sw, dtype=float))
    swn = np.asarray(
        normalize_water_saturation(sw_arr, swirr=swirr, sor=sor), dtype=float
    )
    krw = np.clip(float(krw_max) * np.power(swn, max(float(nw), 1e-4)), 0.0, 1.0)
    kro = np.clip(float(kro_max) * np.power(1.0 - swn, max(float(no), 1e-4)), 0.0, 1.0)

    mob_w = krw / max(float(mu_w), 1e-6)
    mob_o = kro / max(float(mu_o), 1e-6)
    tot_mob = mob_w + mob_o
    fw = np.where(tot_mob > 1e-12, mob_w / tot_mob, np.where(swn >= 1.0, 1.0, 0.0))

    return {
        "sw": sw_arr,
        "swn": swn,
        "krw": krw,
        "kro": kro,
        "fw": fw,
    }


def brooks_corey_relperm(
    sw: Union[float, np.ndarray, pd.Series, Sequence[float]],
    swirr: float = 0.15,
    sor: float = 0.20,
    krw_max: float = 0.30,
    kro_max: float = 0.90,
    lam: float = 2.0,
    mu_w: float = 0.5,
    mu_o: float = 1.5,
) -> Dict[str, np.ndarray]:
    """Compute relative permeability ($k_{rw}, k_{ro}$) using the Brooks-Corey (1964) pore-size distribution model.

    $$k_{rw}(S_w) = k_{rw,\\max} \\cdot (S_{wn})^{\\frac{2 + 3\\lambda}{\\lambda}}, \\quad k_{ro}(S_w) = k_{ro,\\max} \\cdot (1 - S_{wn})^2 \\left(1 - S_{wn}^{\\frac{2 + \\lambda}{\\lambda}}\\right)$$

    Args:
        sw: Water saturation array or scalar (fraction).
        swirr: Irreducible water saturation $S_{wirr}$. Defaults to 0.15.
        sor: Residual hydrocarbon saturation $S_{or}$. Defaults to 0.20.
        krw_max: Endpoint water relative permeability at $1 - S_{or}$. Defaults to 0.30.
        kro_max: Endpoint oil relative permeability at $S_{wirr}$. Defaults to 0.90.
        lam: Pore-size distribution index $\\lambda > 0$. Defaults to 2.0.
        mu_w: Water viscosity (cP). Defaults to 0.5.
        mu_o: Oil viscosity (cP). Defaults to 1.5.

    Returns:
        dict: Dictionary containing `sw`, `swn`, `krw`, `kro`, and `fw`.
    """
    lam_safe = max(float(lam), 1e-3)
    sw_arr = np.atleast_1d(np.asarray(sw, dtype=float))
    swn = np.asarray(
        normalize_water_saturation(sw_arr, swirr=swirr, sor=sor), dtype=float
    )
    exp_w = (2.0 + 3.0 * lam_safe) / lam_safe
    exp_o = (2.0 + lam_safe) / lam_safe

    krw = np.clip(float(krw_max) * np.power(swn, exp_w), 0.0, 1.0)
    kro = np.clip(
        float(kro_max) * np.power(1.0 - swn, 2.0) * (1.0 - np.power(swn, exp_o)),
        0.0,
        1.0,
    )

    mob_w = krw / max(float(mu_w), 1e-6)
    mob_o = kro / max(float(mu_o), 1e-6)
    tot_mob = mob_w + mob_o
    fw = np.where(tot_mob > 1e-12, mob_w / tot_mob, np.where(swn >= 1.0, 1.0, 0.0))

    return {
        "sw": sw_arr,
        "swn": swn,
        "krw": krw,
        "kro": kro,
        "fw": fw,
    }


def let_relperm(
    sw: Union[float, np.ndarray, pd.Series, Sequence[float]],
    swirr: float = 0.15,
    sor: float = 0.20,
    krw_max: float = 0.30,
    kro_max: float = 0.90,
    lw: float = 2.0,
    ew: float = 1.5,
    tw: float = 2.0,
    lo: float = 2.0,
    eo: float = 1.5,
    to: float = 2.0,
    mu_w: float = 0.5,
    mu_o: float = 1.5,
) -> Dict[str, np.ndarray]:
    """Compute relative permeability ($k_{rw}, k_{ro}$) using the Lomeland-Ebeltoft-Thomas (LET, 2005) correlation.

    $$k_{rw}(S_w) = k_{rw,\\max} \\frac{S_{wn}^{L_w}}{S_{wn}^{L_w} + E_w (1 - S_{wn})^{T_w}}, \\quad k_{ro}(S_w) = k_{ro,\\max} \\frac{(1 - S_{wn})^{L_o}}{(1 - S_{wn})^{L_o} + E_o S_{wn}^{T_o}}$$

    Args:
        sw: Water saturation array or scalar (fraction).
        swirr: Irreducible water saturation $S_{wirr}$. Defaults to 0.15.
        sor: Residual hydrocarbon saturation $S_{or}$. Defaults to 0.20.
        krw_max: Endpoint water relative permeability at $1 - S_{or}$. Defaults to 0.30.
        kro_max: Endpoint oil relative permeability at $S_{wirr}$. Defaults to 0.90.
        lw, ew, tw: LET parameters for water phase ($L_w, E_w, T_w > 0$).
        lo, eo, to: LET parameters for oil/hydrocarbon phase ($L_o, E_o, T_o > 0$).
        mu_w: Water viscosity (cP). Defaults to 0.5.
        mu_o: Oil viscosity (cP). Defaults to 1.5.

    Returns:
        dict: Dictionary containing `sw`, `swn`, `krw`, `kro`, and `fw`.
    """
    sw_arr = np.atleast_1d(np.asarray(sw, dtype=float))
    swn = np.asarray(
        normalize_water_saturation(sw_arr, swirr=swirr, sor=sor), dtype=float
    )
    s_o = 1.0 - swn

    num_w = np.power(swn, max(float(lw), 1e-4))
    den_w = num_w + max(float(ew), 1e-6) * np.power(s_o, max(float(tw), 1e-4))
    krw = np.where(den_w > 1e-12, float(krw_max) * (num_w / den_w), 0.0)

    num_o = np.power(s_o, max(float(lo), 1e-4))
    den_o = num_o + max(float(eo), 1e-6) * np.power(swn, max(float(to), 1e-4))
    kro = np.where(den_o > 1e-12, float(kro_max) * (num_o / den_o), 0.0)

    krw = np.clip(krw, 0.0, 1.0)
    kro = np.clip(kro, 0.0, 1.0)

    mob_w = krw / max(float(mu_w), 1e-6)
    mob_o = kro / max(float(mu_o), 1e-6)
    tot_mob = mob_w + mob_o
    fw = np.where(tot_mob > 1e-12, mob_w / tot_mob, np.where(swn >= 1.0, 1.0, 0.0))

    return {
        "sw": sw_arr,
        "swn": swn,
        "krw": krw,
        "kro": kro,
        "fw": fw,
    }


def _rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return round(float(np.sqrt(np.mean((np.asarray(y) - np.asarray(pred)) ** 2))), 5)


def _fit_relperm_normalized(
    swn_w: np.ndarray,
    y_w: np.ndarray,
    swn_o: np.ndarray,
    y_o: np.ndarray,
    model: str = "corey",
    krw_fixed: Optional[float] = None,
    kro_fixed: Optional[float] = None,
) -> Dict[str, Any]:
    """Fit rel-perm shape parameters on normalised saturation $S_{wn} \\in [0, 1]$.

    Water and oil points may have different saturation arrays. When `krw_fixed` / `kro_fixed`
    are given, the endpoint is held and only the shape parameters are fitted. LET needs at least
    3 points per phase and falls back to Corey for that phase otherwise. Brooks-Corey fits one
    pore-size index $\\lambda$ shared by both phases.
    """
    from scipy.optimize import curve_fit, least_squares

    m = (model or "corey").strip().lower().replace("-", "_")
    if m in ("bc", "brookscorey"):
        m = "brooks_corey"
    out: Dict[str, Any] = {}
    swn_w = np.clip(np.asarray(swn_w, dtype=float), 0.0, 1.0)
    swn_o = np.clip(np.asarray(swn_o, dtype=float), 0.0, 1.0)
    y_w = np.clip(np.asarray(y_w, dtype=float), 0.0, 1.0)
    y_o = np.clip(np.asarray(y_o, dtype=float), 0.0, 1.0)
    has_w = swn_w.size >= 2
    has_o = swn_o.size >= 2

    def _corey_w(s, k, n):
        return k * np.power(s, n)

    def _corey_o(s, k, n):
        return k * np.power(1.0 - s, n)

    def _let_w(s, k, lp, ep, tp):
        num = np.power(s, lp)
        den = num + ep * np.power(1.0 - s, tp)
        return np.where(den > 1e-12, k * num / np.maximum(den, 1e-12), 0.0)

    def _let_o(s, k, lp, ep, tp):
        so = 1.0 - s
        num = np.power(so, lp)
        den = num + ep * np.power(s, tp)
        return np.where(den > 1e-12, k * num / np.maximum(den, 1e-12), 0.0)

    if m == "brooks_corey":
        if not (has_w or has_o):
            return out

        def _bc_w(s, k, lam):
            return k * np.power(s, (2.0 + 3.0 * lam) / lam)

        def _bc_o(s, k, lam):
            return k * np.power(1.0 - s, 2.0) * (1.0 - np.power(s, (2.0 + lam) / lam))

        # Parameter vector: [lam, kw?, ko?] (endpoints only when not fixed)
        free_w = has_w and krw_fixed is None
        free_o = has_o and kro_fixed is None
        x0 = [2.0]
        lo_b = [0.2]
        hi_b = [10.0]
        if free_w:
            x0.append(float(np.clip(np.max(y_w), 0.01, 1.0)))
            lo_b.append(0.01)
            hi_b.append(1.0)
        if free_o:
            x0.append(float(np.clip(np.max(y_o), 0.01, 1.0)))
            lo_b.append(0.01)
            hi_b.append(1.0)

        def _unpack(p):
            lam = p[0]
            i = 1
            kw = krw_fixed
            ko = kro_fixed
            if free_w:
                kw = p[i]
                i += 1
            if free_o:
                ko = p[i]
            return lam, kw, ko

        def _resid(p):
            lam, kw, ko = _unpack(p)
            parts = []
            if has_w:
                parts.append(_bc_w(swn_w, kw, lam) - y_w)
            if has_o:
                parts.append(_bc_o(swn_o, ko, lam) - y_o)
            return np.concatenate(parts)

        res = least_squares(_resid, x0=x0, bounds=(lo_b, hi_b))
        lam, kw, ko = _unpack(res.x)
        out["lam"] = round(float(lam), 4)
        if has_w:
            out["krw_max"] = round(float(kw), 4)
            out["rmse_krw"] = _rmse(y_w, _bc_w(swn_w, kw, lam))
        if has_o:
            out["kro_max"] = round(float(ko), 4)
            out["rmse_kro"] = _rmse(y_o, _bc_o(swn_o, ko, lam))
        return out

    # Corey / LET: phases are independent
    for phase, swn, y, fixed in (
        ("w", swn_w, y_w, krw_fixed),
        ("o", swn_o, y_o, kro_fixed),
    ):
        if swn.size < 2:
            continue
        k_init = float(np.clip(np.max(y) if y.size else 0.5, 0.01, 1.0))
        use_let = m == "let" and swn.size >= 3
        if use_let:
            fn = _let_w if phase == "w" else _let_o
            if fixed is not None:
                k_fix = float(fixed)
                popt, _ = curve_fit(
                    lambda s, lp, ep, tp: fn(s, k_fix, lp, ep, tp),  # noqa: B023
                    swn,
                    y,
                    p0=[2.0, 1.5, 2.0],
                    bounds=([0.2, 0.05, 0.2], [10.0, 20.0, 10.0]),
                    maxfev=5000,
                )
                k_val, lp, ep, tp = k_fix, *popt
            else:
                popt, _ = curve_fit(
                    fn,
                    swn,
                    y,
                    p0=[k_init, 2.0, 1.5, 2.0],
                    bounds=([0.01, 0.2, 0.05, 0.2], [1.0, 10.0, 20.0, 10.0]),
                    maxfev=5000,
                )
                k_val, lp, ep, tp = popt
            pred = fn(swn, k_val, lp, ep, tp)
            out.update(
                {
                    f"kr{phase}_max": round(float(k_val), 4),
                    f"l{phase}": round(float(lp), 4),
                    f"e{phase}": round(float(ep), 4),
                    f"t{phase}": round(float(tp), 4),
                    f"rmse_kr{phase}": _rmse(y, pred),
                }
            )
        else:
            fn = _corey_w if phase == "w" else _corey_o
            p0_n = 3.0 if phase == "w" else 2.5
            if fixed is not None:
                k_fix = float(fixed)
                popt, _ = curve_fit(
                    lambda s, n: fn(s, k_fix, n),  # noqa: B023
                    swn,
                    y,
                    p0=[p0_n],
                    bounds=([0.5], [10.0]),
                    maxfev=3000,
                )
                k_val, n_val = k_fix, popt[0]
            else:
                popt, _ = curve_fit(
                    fn,
                    swn,
                    y,
                    p0=[k_init, p0_n],
                    bounds=([0.01, 0.5], [1.0, 10.0]),
                    maxfev=3000,
                )
                k_val, n_val = popt
            pred = fn(swn, k_val, n_val)
            out.update(
                {
                    f"kr{phase}_max": round(float(k_val), 4),
                    f"n{phase}": round(float(n_val), 4),
                    f"rmse_kr{phase}": _rmse(y, pred),
                }
            )
            if m == "let":
                # Too few points for LET on this phase
                out[f"model_{'water' if phase == 'w' else 'oil'}"] = "corey"
    return out


def extract_relperm_endpoints(
    sw: Sequence[float],
    krw: Optional[Sequence[float]] = None,
    kro: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Read the measured end points of one rel-perm test.

    `krw` and `kro` are aligned with `sw` and may contain NaN / None where a phase was not measured.

    Returns:
        dict: `swc` (lowest measured Sw), `sw_max` (highest measured Sw), `sor` (= 1 - sw_max),
        `krw_at_sor` (krw at the highest Sw with a krw value), `kro_at_swc` (kro at the lowest Sw
        with a kro value), and point counts `n_krw`, `n_kro`.
    """
    sw_arr = np.asarray(sw, dtype=float)
    krw_arr = (
        np.asarray([np.nan if v is None else v for v in krw], dtype=float)
        if krw is not None
        else np.full(sw_arr.shape, np.nan)
    )
    kro_arr = (
        np.asarray([np.nan if v is None else v for v in kro], dtype=float)
        if kro is not None
        else np.full(sw_arr.shape, np.nan)
    )
    mask_w = np.isfinite(sw_arr) & np.isfinite(krw_arr)
    mask_o = np.isfinite(sw_arr) & np.isfinite(kro_arr)
    any_mask = mask_w | mask_o
    out: Dict[str, Any] = {
        "swc": None,
        "sw_max": None,
        "sor": None,
        "krw_at_sor": None,
        "kro_at_swc": None,
        "n_krw": int(mask_w.sum()),
        "n_kro": int(mask_o.sum()),
    }
    if not any_mask.any():
        return out
    swc = float(np.min(sw_arr[any_mask]))
    sw_max = float(np.max(sw_arr[any_mask]))
    out.update(
        {
            "swc": round(swc, 4),
            "sw_max": round(sw_max, 4),
            "sor": round(1.0 - sw_max, 4),
        }
    )
    if mask_w.any():
        idx = np.flatnonzero(mask_w)[np.argmax(sw_arr[mask_w])]
        out["krw_at_sor"] = round(float(krw_arr[idx]), 5)
    if mask_o.any():
        idx = np.flatnonzero(mask_o)[np.argmin(sw_arr[mask_o])]
        out["kro_at_swc"] = round(float(kro_arr[idx]), 5)
    return out


def qc_relperm_sample(
    sw: Sequence[float],
    krw: Optional[Sequence[float]] = None,
    kro: Optional[Sequence[float]] = None,
    tol: float = 0.01,
) -> List[Dict[str, str]]:
    """Quality-check one measured rel-perm test and return a list of flags.

    Each flag is `{"code", "severity", "message"}` with severity `error`, `warning` or `info`.
    Checks: point count, kr range, monotonic krw (rising) and kro (falling) with Sw, krw + kro > 1,
    duplicate Sw, and whether the measured end points reach Swc and Sor.
    """
    sw_arr = np.asarray(sw, dtype=float)
    krw_arr = (
        np.asarray([np.nan if v is None else v for v in krw], dtype=float)
        if krw is not None
        else np.full(sw_arr.shape, np.nan)
    )
    kro_arr = (
        np.asarray([np.nan if v is None else v for v in kro], dtype=float)
        if kro is not None
        else np.full(sw_arr.shape, np.nan)
    )
    flags: List[Dict[str, str]] = []

    def _flag(code: str, severity: str, message: str) -> None:
        flags.append({"code": code, "severity": severity, "message": message})

    finite_sw = np.isfinite(sw_arr)
    mask_w = finite_sw & np.isfinite(krw_arr)
    mask_o = finite_sw & np.isfinite(kro_arr)
    n_pts = int((mask_w | mask_o).sum())
    if n_pts < 3:
        _flag(
            "few_points",
            "warning",
            f"Only {n_pts} saturation point(s); at least 3 are needed for a shape fit.",
        )
    if np.any(sw_arr[finite_sw] < 0) or np.any(sw_arr[finite_sw] > 1):
        _flag("sw_range", "error", "Sw outside 0-1.")
    for name, arr, mask in (("krw", krw_arr, mask_w), ("kro", kro_arr, mask_o)):
        vals = arr[mask]
        if vals.size and (np.any(vals < 0) or np.any(vals > 1)):
            _flag(f"{name}_range", "error", f"{name} outside 0-1.")
    sw_vals = sw_arr[mask_w | mask_o]
    if sw_vals.size != np.unique(np.round(sw_vals, 4)).size:
        _flag("duplicate_sw", "warning", "Repeated Sw values in one test.")
    if mask_w.sum() >= 2:
        order = np.argsort(sw_arr[mask_w])
        d = np.diff(krw_arr[mask_w][order])
        if np.any(d < -tol):
            _flag("krw_non_monotonic", "warning", "krw decreases as Sw increases.")
    if mask_o.sum() >= 2:
        order = np.argsort(sw_arr[mask_o])
        d = np.diff(kro_arr[mask_o][order])
        if np.any(d > tol):
            _flag("kro_non_monotonic", "warning", "kro increases as Sw increases.")
    both = mask_w & mask_o
    if both.any() and np.any(krw_arr[both] + kro_arr[both] > 1.0 + 2 * tol):
        _flag(
            "kr_sum_gt_1",
            "warning",
            "krw + kro > 1 at some points; check the base permeability used for normalisation.",
        )
    ep = extract_relperm_endpoints(sw_arr, krw_arr, kro_arr)
    if ep["kro_at_swc"] is not None and mask_o.sum() >= 2:
        idx_last = np.flatnonzero(mask_o)[np.argmax(sw_arr[mask_o])]
        if float(kro_arr[idx_last]) > 2 * tol:
            _flag(
                "sor_not_reached",
                "info",
                "kro is still above zero at the highest Sw, so 1 - Sw_max overestimates Sor.",
            )
    if ep["krw_at_sor"] is not None and mask_w.sum() >= 2:
        idx_first = np.flatnonzero(mask_w)[np.argmin(sw_arr[mask_w])]
        if float(krw_arr[idx_first]) > tol:
            _flag(
                "swc_not_reached",
                "info",
                "krw is above zero at the lowest Sw, so the true Swc is lower than measured.",
            )
    return flags


def fit_relperm_by_rock_type(
    samples: Sequence[Dict[str, Any]],
    model: str = "corey",
    min_points: int = 3,
    endpoint_stat: str = "mean",
) -> Dict[str, Any]:
    """Fit one rel-perm parameter set per rock type from several measured tests.

    Uses the normalise-average-denormalise approach:
    1. Read each test's end points (Swc, Sor, krw@Sor, kro@Swc).
    2. Normalise each test: Swn = (Sw - Swc)/(1 - Swc - Sor), krw/krw@Sor, kro/kro@Swc.
    3. Pool the normalised points per rock type and fit the shape with end points fixed at 1.
    4. Set the rock-type end points to the mean (or median) of the tests' end points.

    Args:
        samples: Dicts with `rt` (rock type key), `label`, and aligned arrays `sw`, `krw`, `kro`
            (`krw` / `kro` may contain None where a phase was not measured).
        model: `'corey'`, `'let'` or `'brooks_corey'`.
        min_points: Minimum measured points for a test to be used.
        endpoint_stat: `'mean'` or `'median'`.

    Returns:
        dict: `{"fits": {rt: params}, "samples": [per-test end points, QC flags, used flag]}`.
    """
    stat = np.median if str(endpoint_stat).lower() == "median" else np.mean
    per_sample: List[Dict[str, Any]] = []
    by_rt: Dict[str, List[Dict[str, Any]]] = {}

    for s in samples or []:
        sw = np.asarray(s.get("sw") or [], dtype=float)
        krw = np.asarray(
            [np.nan if v is None else v for v in (s.get("krw") or [None] * sw.size)],
            dtype=float,
        )
        kro = np.asarray(
            [np.nan if v is None else v for v in (s.get("kro") or [None] * sw.size)],
            dtype=float,
        )
        rt_key = str(s.get("rt", "all"))
        ep = extract_relperm_endpoints(sw, krw, kro)
        qc = qc_relperm_sample(sw, krw, kro)
        span = None
        if ep["swc"] is not None and ep["sor"] is not None:
            span = 1.0 - ep["swc"] - ep["sor"]
        n_pts = max(ep["n_krw"], ep["n_kro"])
        used = bool(span is not None and span > 0.05 and n_pts >= min_points)
        reason = None
        if not used:
            reason = (
                f"fewer than {min_points} points"
                if n_pts < min_points
                else "mobile saturation range below 0.05"
            )
        rec = {
            "label": s.get("label"),
            "rt": rt_key,
            **ep,
            "qc": qc,
            "used": used,
            "excluded_reason": reason,
        }
        per_sample.append(rec)
        if used:
            by_rt.setdefault(rt_key, []).append(
                {"ep": ep, "sw": sw, "krw": krw, "kro": kro, "label": s.get("label")}
            )

    fits: Dict[str, Any] = {}
    for rt_key, tests in by_rt.items():
        swn_w: List[float] = []
        y_w: List[float] = []
        swn_o: List[float] = []
        y_o: List[float] = []
        swc_l, sor_l, krw0_l, kro0_l = [], [], [], []
        for t in tests:
            ep = t["ep"]
            swc, sor = float(ep["swc"]), float(ep["sor"])
            span = max(1.0 - swc - sor, 1e-6)
            swc_l.append(swc)
            sor_l.append(sor)
            swn = (t["sw"] - swc) / span
            krw0 = ep["krw_at_sor"]
            kro0 = ep["kro_at_swc"]
            if krw0 is not None and krw0 > 1e-4:
                krw0_l.append(float(krw0))
                m_w = np.isfinite(swn) & np.isfinite(t["krw"])
                swn_w.extend(swn[m_w].tolist())
                y_w.extend((t["krw"][m_w] / krw0).tolist())
            if kro0 is not None and kro0 > 1e-4:
                kro0_l.append(float(kro0))
                m_o = np.isfinite(swn) & np.isfinite(t["kro"])
                swn_o.extend(swn[m_o].tolist())
                y_o.extend((t["kro"][m_o] / kro0).tolist())

        shape = _fit_relperm_normalized(
            np.asarray(swn_w),
            np.asarray(y_w),
            np.asarray(swn_o),
            np.asarray(y_o),
            model=model,
            krw_fixed=1.0 if len(swn_w) >= 2 else None,
            kro_fixed=1.0 if len(swn_o) >= 2 else None,
        )
        fit: Dict[str, Any] = {
            "rt": rt_key,
            "model": (model or "corey").strip().lower(),
            "swirr": round(float(stat(swc_l)), 4),
            "sor": round(float(stat(sor_l)), 4),
            "krw_max": round(float(stat(krw0_l)), 4) if krw0_l else None,
            "kro_max": round(float(stat(kro0_l)), 4) if kro0_l else None,
            "n_samples": len(tests),
            "n_points_krw": len(swn_w),
            "n_points_kro": len(swn_o),
            "samples": [t["label"] for t in tests],
            "endpoint_stat": "median" if stat is np.median else "mean",
        }
        for k, v in shape.items():
            if k in ("krw_max", "kro_max"):
                continue
            if k.startswith("rmse_"):
                fit[f"{k}_norm"] = v
            else:
                fit[k] = v
        fits[rt_key] = fit
    return {"fits": fits, "samples": per_sample}


def fit_relperm(
    sw: Sequence[float],
    krw: Optional[Sequence[float]] = None,
    kro: Optional[Sequence[float]] = None,
    model: str = "corey",
    swirr: Optional[float] = None,
    sor: Optional[float] = None,
    anchor_endpoints: bool = False,
    fixed_krw_max: Optional[float] = None,
    fixed_kro_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Fit Corey, LET or Brooks-Corey relative permeability parameters to laboratory SCAL $(S_w, k_{rw}, k_{ro})$ measurements.

    Args:
        sw: Measured water saturation values (fraction).
        krw: Measured water relative permeability values (optional if only fitting oil phase).
        kro: Measured oil/hydrocarbon relative permeability values (optional if only fitting water phase).
        model: `'corey'`, `'let'` or `'brooks_corey'`. Defaults to `'corey'`.
        swirr: Irreducible water saturation. Inferred from `min(sw)` if None.
        sor: Residual oil saturation. Inferred from `1 - max(sw)` if None.
        anchor_endpoints: Hold `krw_max` at the measured krw at the highest Sw and `kro_max` at
            the measured kro at the lowest Sw, and fit only the shape parameters.
        fixed_krw_max: Explicit fixed krw end point (overrides `anchor_endpoints` for water).
        fixed_kro_max: Explicit fixed kro end point (overrides `anchor_endpoints` for oil).

    Returns:
        dict: Fitted parameters (`model`, `swirr`, `sor`, `krw_max`, `kro_max`, shape
        parameters, `rmse_krw` / `rmse_kro`, and `anchored`).
    """
    sw_arr = np.asarray(sw, dtype=float)
    valid_sw = sw_arr[np.isfinite(sw_arr)]
    if len(valid_sw) < 2:
        raise ValueError(
            "At least 2 valid saturation points are required for fit_relperm."
        )

    swirr_val = (
        float(swirr)
        if swirr is not None
        else float(np.clip(np.min(valid_sw), 0.0, 0.6))
    )
    sor_val = (
        float(sor)
        if sor is not None
        else float(np.clip(1.0 - np.max(valid_sw), 0.0, 0.6))
    )
    if swirr_val + sor_val >= 0.95:
        sor_val = max(0.0, 0.90 - swirr_val)

    swn_all = np.asarray(
        normalize_water_saturation(sw_arr, swirr=swirr_val, sor=sor_val), dtype=float
    )
    model_clean = (model or "corey").strip().lower().replace("-", "_")
    if model_clean in ("bc", "brookscorey"):
        model_clean = "brooks_corey"

    out: Dict[str, Any] = {
        "model": model_clean,
        "swirr": round(swirr_val, 4),
        "sor": round(sor_val, 4),
    }

    swn_w = np.asarray([], dtype=float)
    y_w = np.asarray([], dtype=float)
    swn_o = np.asarray([], dtype=float)
    y_o = np.asarray([], dtype=float)
    sw_w = np.asarray([], dtype=float)
    sw_o = np.asarray([], dtype=float)
    if krw is not None:
        krw_arr = np.asarray([np.nan if v is None else v for v in krw], dtype=float)
        mask_w = np.isfinite(swn_all) & np.isfinite(krw_arr)
        swn_w, y_w, sw_w = swn_all[mask_w], krw_arr[mask_w], sw_arr[mask_w]
    if kro is not None:
        kro_arr = np.asarray([np.nan if v is None else v for v in kro], dtype=float)
        mask_o = np.isfinite(swn_all) & np.isfinite(kro_arr)
        swn_o, y_o, sw_o = swn_all[mask_o], kro_arr[mask_o], sw_arr[mask_o]

    krw_fixed = fixed_krw_max
    kro_fixed = fixed_kro_max
    if anchor_endpoints:
        if krw_fixed is None and y_w.size > 0:
            krw_fixed = float(np.clip(y_w[np.argmax(sw_w)], 0.01, 1.0))
        if kro_fixed is None and y_o.size > 0:
            kro_fixed = float(np.clip(y_o[np.argmin(sw_o)], 0.01, 1.0))

    out.update(
        _fit_relperm_normalized(
            swn_w,
            y_w,
            swn_o,
            y_o,
            model=model_clean,
            krw_fixed=krw_fixed,
            kro_fixed=kro_fixed,
        )
    )
    out["anchored"] = bool(krw_fixed is not None or kro_fixed is not None)
    return out


def generate_swof_table(
    n_points: int = 21,
    model: str = "corey",
    swirr: float = 0.15,
    sor: float = 0.20,
    krw_max: float = 0.30,
    kro_max: float = 0.90,
    nw: float = 3.0,
    no: float = 2.5,
    lam: float = 2.0,
    lw: float = 2.0,
    ew: float = 1.5,
    tw: float = 2.0,
    lo: float = 2.0,
    eo: float = 1.5,
    to: float = 2.0,
    pc_entry: float = 1.5,
    pc_exponent: float = 1.5,
    pc_max: float = 50.0,
    pc_values: Optional[Sequence[float]] = None,
    drainage_to_sw1: bool = False,
) -> Dict[str, Any]:
    """Generate a simulator-ready Water-Oil Relative Permeability & Capillary Pressure (`SWOF`) table.

    Produces a strictly monotonic saturation table (`SW`, `KRW`, `KROW`, `PCOW`) from $S_{wirr}$
    to $1.0$ (including the critical residual oil point $1 - S_{or}$) along with an Eclipse / Intersect
    `SWOF` keyword string for dynamic reservoir simulation handover.

    Args:
        n_points: Number of saturation increments across mobile range $[S_{wirr}, 1 - S_{or}]$. Defaults to 21.
        model: `'corey'`, `'brooks_corey'`, or `'let'`. Defaults to `'corey'`.
        swirr: Irreducible water saturation $S_{wirr}$. Defaults to 0.15.
        sor: Residual oil saturation $S_{or}$. Defaults to 0.20.
        krw_max: Endpoint water relative permeability at $1 - S_{or}$. Defaults to 0.30.
        kro_max: Endpoint oil relative permeability at $S_{wirr}$. Defaults to 0.90.
        nw, no: Corey exponents.
        lam: Brooks-Corey $\\lambda$ exponent.
        lw, ew, tw, lo, eo, to: LET parameters.
        pc_entry: Capillary entry pressure $P_{ce}$ (psi or bar). Defaults to 1.5.
        pc_exponent: Capillary pressure pore-throat exponent. Defaults to 1.5.
        pc_max: Maximum clipped capillary pressure at $S_{wirr}$. Defaults to 50.0.
        pc_values: Optional pre-computed drainage $P_c(S_w)$ array matching the generated `SW` grid
            (e.g. from SHF Leverett-J or lab-to-reservoir SCAL conversion).
        drainage_to_sw1: When True (and `pc_values` is None), decays drainage $P_c$ smoothly
            all the way to `Sw = 1.0` instead of zeroing at `1 - Sor`.

    Returns:
        dict: `{"table": pd.DataFrame, "swof_keyword": str}`
    """
    sw_max_mobile = max(1.0 - float(sor), float(swirr) + 0.05)
    sw_grid = np.linspace(float(swirr), sw_max_mobile, max(int(n_points), 5))
    if sw_max_mobile < 1.0:
        if drainage_to_sw1 and (1.0 - sw_max_mobile) > 0.08:
            # Add intermediate transition points between 1 - Sor and 1.0 for smooth drainage Pc
            tail = np.linspace(sw_max_mobile, 1.0, 5)[1:]
            sw_grid = np.concatenate([sw_grid, tail])
        else:
            sw_grid = np.append(sw_grid, 1.0)

    m = model.strip().lower()
    if m == "brooks_corey":
        rp = brooks_corey_relperm(
            sw_grid, swirr=swirr, sor=sor, krw_max=krw_max, kro_max=kro_max, lam=lam
        )
    elif m == "let":
        rp = let_relperm(
            sw_grid,
            swirr=swirr,
            sor=sor,
            krw_max=krw_max,
            kro_max=kro_max,
            lw=lw,
            ew=ew,
            tw=tw,
            lo=lo,
            eo=eo,
            to=to,
        )
    else:
        rp = corey_relperm(
            sw_grid,
            swirr=swirr,
            sor=sor,
            krw_max=krw_max,
            kro_max=kro_max,
            nw=nw,
            no=no,
        )

    krw = rp["krw"].copy()
    kro = rp["kro"].copy()
    if sw_max_mobile < 1.0:
        # Linearly ramp krw from krw_max at (1 - Sor) to 1.0 at Sw = 1.0; kro stays 0
        above_mob = sw_grid > sw_max_mobile + 1e-9
        if np.any(above_mob):
            frac_tail = (sw_grid[above_mob] - sw_max_mobile) / max(
                1.0 - sw_max_mobile, 1e-6
            )
            krw[above_mob] = float(krw_max) + (1.0 - float(krw_max)) * frac_tail
            kro[above_mob] = 0.0
        krw[-1] = 1.0
        kro[-1] = 0.0

    if pc_values is not None and len(pc_values) == len(sw_grid):
        pcow = np.asarray(pc_values, dtype=float).copy()
        pcow = np.clip(
            pcow,
            0.0,
            max(
                float(pc_max),
                float(np.nanmax(pcow)) if np.any(np.isfinite(pcow)) else float(pc_max),
            ),
        )
        # Enforce monotonic non-increasing capillary pressure with Sw
        pcow = np.minimum.accumulate(pcow)
    else:
        swn_pc = np.clip(
            (sw_grid - float(swirr)) / max(1.0 - float(swirr), 1e-6), 1e-3, 1.0
        )
        raw_pc = np.clip(
            float(pc_entry) * np.power(swn_pc, -1.0 / max(float(pc_exponent), 0.1)),
            0.0,
            float(pc_max),
        )
        if drainage_to_sw1:
            pcow = np.where(sw_grid >= 1.0 - 1e-9, 0.0, raw_pc)
        else:
            pcow = np.where(sw_grid >= sw_max_mobile, 0.0, raw_pc)
        pcow = np.minimum.accumulate(pcow)

    table_df = pd.DataFrame(
        {
            "SW": np.round(sw_grid, 4),
            "KRW": np.round(krw, 5),
            "KROW": np.round(kro, 5),
            "PCOW": np.round(pcow, 4),
        }
    )

    lines = ["SWOF", "--   SW       KRW      KROW      PCOW"]
    for _, row in table_df.iterrows():
        lines.append(
            f"  {row['SW']:7.4f}  {row['KRW']:8.5f}  {row['KROW']:8.5f}  {row['PCOW']:8.4f}"
        )
    lines.append("/")

    return {
        "table": table_df,
        "swof_keyword": "\n".join(lines),
    }


def generate_sgof_table(
    n_points: int = 21,
    swirr: float = 0.15,
    sgc: float = 0.05,
    sorg: float = 0.15,
    krg_max: float = 0.85,
    krog_max: float = 0.90,
    ng: float = 2.5,
    nog: float = 2.5,
    pcog_entry: float = 0.5,
    pcog_exponent: float = 1.5,
    pcog_max: float = 35.0,
    pcog_values: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Generate a simulator-ready Gas-Oil Relative Permeability & Capillary Pressure (`SGOF`) table.

    Produces strictly increasing `SG` from `0.0` through `sgc` up to `1 - swirr`, with
    monotonically non-decreasing `KRG`, non-increasing `KROG`, and non-decreasing `PCOG`.
    """
    sg_max = max(1.0 - float(swirr), float(sgc) + 0.10)
    sg_max_mobile = max(sg_max - float(sorg), float(sgc) + 0.05)

    pts = [0.0]
    if float(sgc) > 1e-4:
        pts.append(float(sgc))
    mobile_pts = np.linspace(float(sgc), sg_max_mobile, max(int(n_points) - 2, 5))
    sg_grid = np.unique(np.concatenate([pts, mobile_pts, [sg_max]]))

    sgn_g = np.clip((sg_grid - float(sgc)) / max(sg_max - float(sgc), 1e-6), 0.0, 1.0)
    sgn_o = np.clip((sg_max_mobile - sg_grid) / max(sg_max_mobile, 1e-6), 0.0, 1.0)

    krg = np.clip(float(krg_max) * np.power(sgn_g, max(float(ng), 0.1)), 0.0, 1.0)
    krog = np.clip(float(krog_max) * np.power(sgn_o, max(float(nog), 0.1)), 0.0, 1.0)
    krg[sg_grid <= float(sgc) + 1e-9] = 0.0
    krog[sg_grid >= sg_max_mobile - 1e-9] = 0.0

    if pcog_values is not None and len(pcog_values) == len(sg_grid):
        pcog = np.maximum.accumulate(
            np.maximum(np.asarray(pcog_values, dtype=float), 0.0)
        )
    else:
        s_liq_norm = np.clip((sg_max - sg_grid) / max(sg_max, 1e-6), 1e-3, 1.0)
        pcog = np.where(
            sg_grid <= 1e-9,
            0.0,
            np.clip(
                float(pcog_entry)
                * np.power(s_liq_norm, -1.0 / max(float(pcog_exponent), 0.1)),
                0.0,
                float(pcog_max),
            ),
        )
        pcog = np.maximum.accumulate(pcog)

    table_df = pd.DataFrame(
        {
            "SG": np.round(sg_grid, 4),
            "KRG": np.round(krg, 5),
            "KROG": np.round(krog, 5),
            "PCOG": np.round(pcog, 4),
        }
    )
    lines = ["SGOF", "--   SG       KRG      KROG      PCOG"]
    for _, row in table_df.iterrows():
        lines.append(
            f"  {row['SG']:7.4f}  {row['KRG']:8.5f}  {row['KROG']:8.5f}  {row['PCOG']:8.4f}"
        )
    lines.append("/")
    return {"table": table_df, "sgof_keyword": "\n".join(lines)}


def generate_swfn_sgfn_tables(
    swof_df: pd.DataFrame,
    sgof_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Derive 3-phase `SWFN`, `SGFN`, and `SOF3` tables from `SWOF` and `SGOF` DataFrames."""
    swfn_df = swof_df[["SW", "KRW", "PCOW"]].copy()
    sgfn_df = sgof_df[["SG", "KRG", "PCOG"]].copy()

    # Build SOF3 table on oil saturation SO = 1 - Sw - Sg_min (strictly increasing)
    sw_vals = swof_df["SW"].to_numpy(dtype=float)
    so_from_w = np.clip(1.0 - sw_vals, 0.0, 1.0)
    krow_vals = swof_df["KROW"].to_numpy(dtype=float)
    sg_vals = sgof_df["SG"].to_numpy(dtype=float)
    so_from_g = np.clip(1.0 - float(np.min(sw_vals)) - sg_vals, 0.0, 1.0)
    krog_vals = sgof_df["KROG"].to_numpy(dtype=float)

    # Sort ascending by SO for interpolation
    w_ord = np.argsort(so_from_w)
    g_ord = np.argsort(so_from_g)
    so_grid = np.unique(np.round(np.concatenate([[0.0], so_from_w, so_from_g]), 4))
    so_grid = so_grid[so_grid <= 1.0 - float(np.min(sw_vals)) + 1e-6]
    krow_interp = np.interp(so_grid, so_from_w[w_ord], krow_vals[w_ord])
    krog_interp = np.interp(so_grid, so_from_g[g_ord], krog_vals[g_ord])
    krow_interp = np.maximum.accumulate(krow_interp)
    krog_interp = np.maximum.accumulate(krog_interp)
    sof3_df = pd.DataFrame(
        {
            "SO": np.round(so_grid, 4),
            "KROW": np.round(krow_interp, 5),
            "KROG": np.round(krog_interp, 5),
        }
    )
    return {"swfn": swfn_df, "sgfn": sgfn_df, "sof3": sof3_df}


def generate_jfunc_table(
    sw_grid: Sequence[float],
    a: float,
    b: float,
    sw_min: float = 0.05,
    j_max: float = 50.0,
) -> pd.DataFrame:
    """Build a monotonic dimensionless ``J(Sw)`` table from Leverett-J power-law constants.

    Supports both parameter conventions unambiguously based on the sign of ``b``:
    - ``b > 0`` (standard ``quick_pp`` convention from ``auto_j_params`` / ``sw_shf_leverett_j``):
      ``J = a * Swn^(-b)``  <=>  ``Swn = (a / J)^(1 / b)``.
    - ``b < 0`` (external inverse convention):
      ``Swn = a * J^b``  <=>  ``J = (Swn / a)^(1 / b)``.
    """
    sw_arr = np.asarray(sw_grid, dtype=float)
    a_safe = max(float(a), 1e-6)
    b_safe = float(b) if abs(float(b)) > 1e-6 else 0.5
    swn = np.clip((sw_arr - float(sw_min)) / max(1.0 - float(sw_min), 1e-6), 1e-3, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if b_safe > 0.0:
            j_vals = a_safe * np.power(swn, -b_safe)
        else:
            j_vals = np.power(np.maximum(swn / a_safe, 1e-9), 1.0 / b_safe)
    j_vals = np.where(
        np.isfinite(j_vals), np.clip(j_vals, 0.0, float(j_max)), float(j_max)
    )
    j_vals = np.where(sw_arr >= 1.0 - 1e-9, 0.0, j_vals)
    # Enforce monotonically non-increasing J as Sw increases
    j_vals = np.minimum.accumulate(j_vals)
    return pd.DataFrame({"SW": np.round(sw_arr, 4), "J": np.round(j_vals, 5)})


def extract_endscale_endpoints(
    swof_df: pd.DataFrame,
    sgof_df: Optional[pd.DataFrame] = None,
    satnum: int = 1,
    swcr: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract Eclipse/Intersect `ENDSCALE` saturation & relperm endpoints from `SWOF` / `SGOF` tables."""
    sw = swof_df["SW"].to_numpy(dtype=float)
    krw = swof_df["KRW"].to_numpy(dtype=float)
    krow = swof_df["KROW"].to_numpy(dtype=float)
    pcow = swof_df["PCOW"].to_numpy(dtype=float)

    swl = float(sw[0])
    swu = float(sw[-1])
    mob_w_idx = np.flatnonzero(krw > 1e-6)
    swcr_val = (
        float(swcr)
        if swcr is not None
        else float(sw[max(mob_w_idx[0] - 1, 0)])
        if mob_w_idx.size > 0
        else swl
    )
    zero_o_idx = np.flatnonzero(krow <= 1e-6)
    sw_at_sor = float(sw[zero_o_idx[0]]) if zero_o_idx.size > 0 else swu
    sowcr = max(0.0, round(1.0 - sw_at_sor, 4))
    krwr_at_sor = float(krw[zero_o_idx[0]]) if zero_o_idx.size > 0 else float(krw[-1])
    krocw = float(krow[0])
    pc_max = float(np.nanmax(pcow)) if pcow.size > 0 else 0.0
    pos_pc = pcow[pcow > 1e-6]
    pd_entry = float(pos_pc[-1]) if pos_pc.size > 0 else 0.0

    ep: Dict[str, Any] = {
        "SATNUM": int(satnum),
        "SWL": round(swl, 4),
        "SWCR": round(swcr_val, 4),
        "SWU": round(swu, 4),
        "SOWCR": round(sowcr, 4),
        "KRWR": round(krwr_at_sor, 5),
        "KRW_MAX_SWU": round(float(krw[-1]), 5),
        "KROCW": round(krocw, 5),
        "PC_MAX": round(pc_max, 4),
        "PD_ENTRY": round(pd_entry, 4),
    }

    if sgof_df is not None and not sgof_df.empty:
        sg = sgof_df["SG"].to_numpy(dtype=float)
        krg = sgof_df["KRG"].to_numpy(dtype=float)
        krog = sgof_df["KROG"].to_numpy(dtype=float)
        mob_g = np.flatnonzero(krg > 1e-6)
        sgcr = float(sg[max(mob_g[0] - 1, 0)]) if mob_g.size > 0 else 0.0
        zero_og = np.flatnonzero(krog <= 1e-6)
        sg_at_sorg = float(sg[zero_og[0]]) if zero_og.size > 0 else float(sg[-1])
        sogcr = max(0.0, round(1.0 - swl - sg_at_sorg, 4))
        ep.update(
            {
                "SGL": round(float(sg[0]), 4),
                "SGCR": round(sgcr, 4),
                "SGU": round(float(sg[-1]), 4),
                "SOGCR": round(sogcr, 4),
                "KRGR": round(float(krg[-1]), 5),
            }
        )
    return ep


def estimate_rock_compressibility(
    porosity: float,
    lithology: str = "sandstone",
    method: str = "newman",
) -> Dict[str, Any]:
    """Estimate pore-volume compressibility $c_r$ ($1/\\text{psi}$) via Hall (1953) or Newman (1973).

    Used as an explicitly flagged empirical fallback when triaxial/hydrostatic lab core
    compressibility measurements are not available.
    """
    phi = float(np.clip(porosity, 0.02, 0.45))
    lith = str(lithology or "sandstone").strip().lower()
    meth = str(method or "newman").strip().lower()

    if meth == "hall":
        # Hall (1953) consolidated sandstone correlation: cr = 1.782 / phi^0.438 * 1e-6 (1/psi)
        cr = 1.782e-6 * (phi**-0.438)
        formula = "Hall (1953): cr = 1.782e-6 * phi^(-0.438)"
    elif "carb" in lith or "lime" in lith or "dolo" in lith:
        # Newman (1973) limestone/carbonate correlation
        cr = 0.8535e-6 / ((1.0 + 2.47664 * phi) ** 0.9299) * (1.0 / max(phi, 0.03))
        cr = float(np.clip(cr, 2.0e-6, 1.5e-5))
        formula = "Newman (1973) Limestone"
    elif "friable" in lith or "unconsol" in lith:
        # Newman (1973) friable sandstone
        cr = 5.28e-5 / ((1.0 + 13.0 * phi) ** 1.1)
        cr = float(np.clip(cr, 5.0e-6, 3.0e-5))
        formula = "Newman (1973) Friable Sandstone"
    else:
        # Newman (1973) consolidated sandstone: cr = 97.32e-6 / (1 + 55.8721 * phi)^1.42859
        cr = 97.32e-6 / ((1.0 + 55.8721 * phi) ** 1.42859)
        formula = "Newman (1973) Consolidated Sandstone"

    return {
        "cr_inv_psi": float(round(cr, 9)),
        "method": formula,
        "source": "EMPIRICAL_CORRELATION",
        "porosity_ref": round(phi, 4),
    }


class CoreyRelPerm:
    """Object-oriented modified Corey (1954) water-oil relative permeability model & SCAL fitter.

    Provides an estimator-style interface wrapping `corey_relperm`, `fit_relperm`, and
    `generate_swof_table` for SCAL calibration and Eclipse / Intersect `SWOF` table generation.
    """

    def __init__(
        self,
        swirr: float = 0.15,
        sor: float = 0.20,
        krw_max: float = 0.30,
        kro_max: float = 0.90,
        nw: float = 3.0,
        no: float = 2.5,
        mu_w: float = 0.5,
        mu_o: float = 1.5,
    ):
        self.swirr = float(swirr)
        self.sor = float(sor)
        self.krw_max = float(krw_max)
        self.kro_max = float(kro_max)
        self.nw = float(nw)
        self.no = float(no)
        self.mu_w = float(mu_w)
        self.mu_o = float(mu_o)
        self.fit_result_: Optional[Dict[str, Any]] = None

    def evaluate(
        self, sw: Union[float, np.ndarray, pd.Series, Sequence[float]]
    ) -> Dict[str, np.ndarray]:
        """Evaluate `sw`, `swn`, `krw`, `kro`, and `fw` for the given water saturation array."""
        return corey_relperm(
            sw=sw,
            swirr=self.swirr,
            sor=self.sor,
            krw_max=self.krw_max,
            kro_max=self.kro_max,
            nw=self.nw,
            no=self.no,
            mu_w=self.mu_w,
            mu_o=self.mu_o,
        )

    def __call__(
        self, sw: Union[float, np.ndarray, pd.Series, Sequence[float]]
    ) -> Dict[str, np.ndarray]:
        return self.evaluate(sw)

    def fit(
        self,
        sw: Sequence[float],
        krw: Optional[Sequence[float]] = None,
        kro: Optional[Sequence[float]] = None,
        swirr: Optional[float] = None,
        sor: Optional[float] = None,
    ) -> "CoreyRelPerm":
        """Fit Corey parameters (`krw_max`, `kro_max`, `nw`, `no`) to lab SCAL data."""
        res = fit_relperm(
            sw=sw,
            krw=krw,
            kro=kro,
            model="corey",
            swirr=swirr if swirr is not None else self.swirr,
            sor=sor if sor is not None else self.sor,
        )
        self.swirr = float(res.get("swirr", self.swirr))
        self.sor = float(res.get("sor", self.sor))
        if "krw_max" in res:
            self.krw_max = float(res["krw_max"])
        if "nw" in res:
            self.nw = float(res["nw"])
        if "kro_max" in res:
            self.kro_max = float(res["kro_max"])
        if "no" in res:
            self.no = float(res["no"])
        self.fit_result_ = res
        return self

    def to_swof(
        self,
        n_points: int = 21,
        pc_entry: float = 1.5,
        pc_exponent: float = 1.5,
        pc_max: float = 50.0,
    ) -> Dict[str, Any]:
        """Generate an Eclipse / Intersect `SWOF` table using the current Corey parameters."""
        return generate_swof_table(
            n_points=n_points,
            model="corey",
            swirr=self.swirr,
            sor=self.sor,
            krw_max=self.krw_max,
            kro_max=self.kro_max,
            nw=self.nw,
            no=self.no,
            pc_entry=pc_entry,
            pc_exponent=pc_exponent,
            pc_max=pc_max,
        )


def grain_density_from_correlation(
    driver: Union[float, np.ndarray, pd.Series, Sequence[float]],
    rho_ma_clean: float = 2.65,
    k: float = 0.0,
    driver_clean: float = 0.0,
    rho_ma_min: float = 2.55,
    rho_ma_max: float = 3.00,
) -> Union[float, np.ndarray]:
    r"""Estimate matrix/grain density ($\rho_{ma}$) from a calibrated linear log driver correlation.

    Implements the anchored "matrix-corrected density" form::

        rho_ma(z) = rho_ma_clean + k * (driver(z) - driver_clean)

    where `driver` is typically a uranium-free spectral gamma (CGR = Th + K) or total
    gamma (GR) curve, `rho_ma_clean` is the clean-sand grain density anchor (e.g. 2.65 g/cc
    for quartz), `driver_clean` is the driver reading of the clean/low-clay end member, and
    `k` is a field-calibrated slope (g/cc per driver unit) fit to core grain density.

    Args:
        driver (float or array-like): Driver log value(s), e.g. CGR (GAPI) or GR (GAPI).
        rho_ma_clean (float, optional): Clean end-member grain density anchor (g/cc). Defaults to 2.65.
        k (float, optional): Calibrated slope in g/cc per driver unit. Defaults to 0.0.
        driver_clean (float, optional): Driver reading of the clean end member. Defaults to 0.0.
        rho_ma_min (float, optional): Lower physical clamp (g/cc). Defaults to 2.55.
        rho_ma_max (float, optional): Upper physical clamp (g/cc). Defaults to 3.00.

    Returns:
        float or np.ndarray: Estimated matrix/grain density $\rho_{ma}$ (g/cc), clamped to
        `[rho_ma_min, rho_ma_max]`.
    """
    d = np.asarray(driver, dtype=float)
    rho_ma = float(rho_ma_clean) + float(k) * (d - float(driver_clean))
    rho_ma = np.clip(rho_ma, float(rho_ma_min), float(rho_ma_max))
    if np.ndim(d) == 0:
        return float(rho_ma)
    return rho_ma


def fit_grain_density_correlation(
    driver,
    grain_density,
    rho_ma_clean: Optional[float] = None,
    driver_clean: Optional[float] = None,
    clean_percentile: float = 5.0,
    rho_ma_min: float = 2.55,
    rho_ma_max: float = 3.00,
) -> dict:
    r"""Fit an anchored linear grain-density correlation from core grain density vs. a log driver.

    Calibrates the field-specific slope `k` in::

        rho_ma(z) = rho_ma_clean + k * (driver(z) - driver_clean)

    from paired core grain density (CGD) and a driver log (typically CGR = Th + K, or GR).
    Physically, radioactive accessory minerals (micas, K-feldspar, glauconite, illite) raise
    both the gamma response and the grain density, so a positive `k` is expected in
    mica/arkosic/shaly sands. The form is *anchored* on a clean end member to remain stable
    when core coverage is sparse.

    Args:
        driver (array-like): Driver log values paired with the core samples (e.g. CGR/GR in GAPI).
        grain_density (array-like): Measured core grain density (CGD) in g/cc.
        rho_ma_clean (float, optional): Clean end-member grain density anchor (g/cc). If None,
            defaults to 2.65 (quartz). The regression is pinned through
            `(driver_clean, rho_ma_clean)`.
        driver_clean (float, optional): Driver reading of the clean/low-clay end member. If None,
            it is estimated from the `clean_percentile` of the driver data.
        clean_percentile (float, optional): Percentile of `driver` used to estimate
            `driver_clean` when not supplied. Defaults to 5.0.
        rho_ma_min (float, optional): Lower physical clamp for predictions (g/cc). Defaults to 2.55.
        rho_ma_max (float, optional): Upper physical clamp for predictions (g/cc). Defaults to 3.00.

    Returns:
        dict: Fitted correlation ``{'rho_ma_clean', 'k', 'driver_clean', 'r2', 'rmse', 'count',
        'rho_ma_min', 'rho_ma_max'}``.
    """
    x_arr = np.asarray(driver, dtype=float).ravel()
    y_arr = np.asarray(grain_density, dtype=float).ravel()

    anchor = 2.65 if rho_ma_clean is None else float(rho_ma_clean)

    # Keep only physically plausible paired samples.
    mask = (
        np.isfinite(x_arr)
        & np.isfinite(y_arr)
        & (y_arr >= rho_ma_min)
        & (y_arr <= rho_ma_max)
    )
    n = int(np.sum(mask))

    if n == 0:
        return {
            "rho_ma_clean": round(anchor, 4),
            "k": 0.0,
            "driver_clean": round(float(driver_clean), 4)
            if driver_clean is not None
            else 0.0,
            "r2": 0.0,
            "rmse": 0.0,
            "count": 0,
            "rho_ma_min": float(rho_ma_min),
            "rho_ma_max": float(rho_ma_max),
        }

    x_v = x_arr[mask]
    y_v = y_arr[mask]

    # Estimate the clean driver reading from the low-clay end member if not supplied.
    if driver_clean is None:
        d_clean = float(np.percentile(x_v, float(clean_percentile)))
    else:
        d_clean = float(driver_clean)

    dx = x_v - d_clean
    # Pinned (no-intercept) least squares through (d_clean, anchor):
    #   (y - anchor) = k * dx  ->  k = sum(dx * (y - anchor)) / sum(dx^2)
    denom = float(np.sum(dx * dx))
    if n >= 2 and denom > 1e-9:
        k_val = float(np.sum(dx * (y_v - anchor)) / denom)
    else:
        k_val = 0.0

    # Reasonable physical slope bounds (g/cc per GAPI): clay/mica trends are gentle.
    k_val = float(np.clip(k_val, -0.02, 0.02))

    y_pred = np.clip(anchor + k_val * dx, rho_ma_min, rho_ma_max)
    residuals = y_v - y_pred
    rmse = float(np.sqrt(np.mean(residuals**2)))
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_v - np.mean(y_v)) ** 2))
    if ss_tot > 1e-12:
        r2 = float(max(0.0, min(1.0, 1.0 - ss_res / ss_tot)))
    else:
        r2 = 1.0 if rmse < 1e-4 else 0.0

    return {
        "rho_ma_clean": round(anchor, 4),
        "k": round(k_val, 6),
        "driver_clean": round(d_clean, 4),
        "r2": round(r2, 4),
        "rmse": round(rmse, 5),
        "count": n,
        "rho_ma_min": float(rho_ma_min),
        "rho_ma_max": float(rho_ma_max),
    }


def _robust_standardize(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center/scale a 2-D design matrix using median and IQR (robust to outliers).

    Args:
        x (np.ndarray): 2-D design matrix of driver values.

    Returns:
        tuple: ``(z, center, scale)`` where ``z = (x - center) / scale``.
    """
    center = np.nanmedian(x, axis=0)
    q75 = np.nanpercentile(x, 75, axis=0)
    q25 = np.nanpercentile(x, 25, axis=0)
    scale = q75 - q25
    # Fall back to std, then to unit scale, when a driver is nearly constant.
    fallback = np.nanstd(x, axis=0)
    scale = np.where(scale > 1e-9, scale, fallback)
    scale = np.where(scale > 1e-9, scale, 1.0)
    z = (x - center) / scale
    return z, center, scale


def _ridge_solve(
    z: np.ndarray,
    y: np.ndarray,
    alpha: float,
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Solve ridge regression on an already-standardized design matrix.

    The intercept column (last) is left unpenalized so the fit is not biased toward zero
    when the response mean is non-zero.
    """
    w = np.ones(z.shape[0], dtype=float) if sample_weight is None else sample_weight
    zw = z * w[:, None]
    pen = np.full(z.shape[1], float(alpha), dtype=float)
    pen[-1] = 0.0  # do not shrink the intercept column
    gram = z.T @ zw + np.diag(pen)
    rhs = zw.T @ y
    try:
        return np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(gram, rhs, rcond=None)[0]


def _huber_weights(residuals: np.ndarray, delta: float) -> np.ndarray:
    """Huber IRLS weights: 1 inside ``|r| <= delta``, ``delta / |r|`` outside."""
    abs_r = np.abs(residuals)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
    return np.clip(w, 1e-6, 1.0)


def _variance_inflation_factors(
    z_drivers: np.ndarray, driver_names: Sequence[str]
) -> Dict[str, float]:
    """Compute variance inflation factors (VIF) for each standardized driver.

    ``VIF_j = 1 / (1 - R^2_j)`` where ``R^2_j`` regresses driver ``j`` on the remaining
    drivers. Large VIF (> ~10) flags collinearity, e.g. GR vs. CGR vs. SGR.
    """
    n_cols = z_drivers.shape[1]
    vifs: Dict[str, float] = {}
    if n_cols < 2:
        return {str(name): 1.0 for name in driver_names}

    for j in range(n_cols):
        others = np.delete(z_drivers, j, axis=1)
        target = z_drivers[:, j]
        design = np.column_stack([others, np.ones(others.shape[0])])
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ coef
        ss_res = float(np.sum(resid**2))
        ss_tot = float(np.sum((target - np.mean(target)) ** 2))
        r2_j = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        vifs[str(driver_names[j])] = float(min(1.0 / max(1.0 - r2_j, 1e-6), 1e6))
    return vifs


def _breusch_pagan_stat(
    residuals: np.ndarray, z_drivers: np.ndarray
) -> Tuple[float, float]:
    """Breusch-Pagan LM statistic and p-value for heteroscedasticity.

    Regresses squared residuals on the standardized drivers; a small p-value indicates
    non-constant residual variance, the condition that motivates ridge/Huber fits over OLS.
    """
    n = residuals.shape[0]
    if n < 4 or z_drivers.shape[1] == 0:
        return 0.0, 1.0
    resid_var = float(np.mean(residuals**2))
    if resid_var <= 1e-18:
        return 0.0, 1.0
    g = residuals**2 / resid_var
    design = np.column_stack([z_drivers, np.ones(n)])
    coef, *_ = np.linalg.lstsq(design, g, rcond=None)
    fitted = design @ coef
    ss_reg = float(np.sum((fitted - np.mean(g)) ** 2))
    lm_stat = 0.5 * ss_reg
    p_value = 1.0
    try:
        from scipy.stats import chi2

        p_value = float(chi2.sf(lm_stat, df=z_drivers.shape[1]))
    except Exception:  # pragma: no cover - scipy is a hard dependency
        p_value = 1.0
    return float(lm_stat), p_value


def fit_grain_density_correlation_multivariate(
    drivers: Union[np.ndarray, pd.DataFrame, Dict[str, Sequence[float]]],
    grain_density,
    driver_names: Optional[Sequence[str]] = None,
    rho_ma_clean: Optional[float] = None,
    alpha: float = 1.0,
    robust: bool = True,
    huber_delta: float = 1.345,
    irls_max_iter: int = 25,
    irls_tol: float = 1e-6,
    rho_ma_min: float = 2.55,
    rho_ma_max: float = 3.00,
) -> dict:
    r"""Fit a ridge / Huber-robust multi-log grain-density correlation.

    Models core grain density as a ridge-penalized linear combination of several robustly
    standardized log drivers::

        rho_ma = intercept + sum_j beta_j * (driver_j - center_j) / scale_j

    Using several drivers (GR/CGR/SGR, RHOB, NPHI, Burke's ``M`` parameter, acoustic
    impedance, ...) is preferable to a single gamma driver when that driver is
    heteroscedastic: total GR mixes K/Th/U sources, so a single-log OLS slope is dominated
    by high-gamma outliers (mica, glauconite, heavy minerals). Ridge shrinkage stabilizes
    the coefficients of collinear gamma channels, while the optional Huber IRLS weighting
    down-weights the high-leverage radioactive outliers that break OLS.

    Args:
        drivers (np.ndarray | pd.DataFrame | dict): ``(n, p)`` driver matrix, or a mapping of
            driver name -> values (columns aligned by row).
        grain_density (array-like): Measured core grain density (CGD) in g/cc.
        driver_names (sequence of str, optional): Names for the driver columns. Required when
            `drivers` is an ndarray.
        rho_ma_clean (float, optional): Clean-sand grain density anchor (g/cc). Defaults to
            2.65 (quartz). Reported as the clean reference and used as the fallback intercept
            when no samples are usable.
        alpha (float, optional): Ridge penalty on standardized coefficients. Defaults to 1.0;
            use 0.0 for plain OLS.
        robust (bool, optional): Use Huber IRLS reweighting. Defaults to True.
        huber_delta (float, optional): Huber tuning constant in robust-residual units
            (scaled by the residual MAD). Defaults to 1.345 (~95% Gaussian efficiency).
        irls_max_iter (int, optional): Maximum IRLS iterations. Defaults to 25.
        irls_tol (float, optional): Convergence tolerance on coefficient change. Defaults to 1e-6.
        rho_ma_min (float, optional): Lower physical clamp (g/cc). Defaults to 2.55.
        rho_ma_max (float, optional): Upper physical clamp (g/cc). Defaults to 3.00.

    Returns:
        dict: Fit bundle with ``driver_names``, ``center``/``scale`` (robust standardization),
        ``coef`` (standardized), ``native_slopes`` (g/cc per driver unit), ``intercept``,
        ``rho_ma_clean``, ``r2``/``rmse``/``mae``, ``robust_rmse``/``robust_mae``/``resid_mad``,
        ``vif``, ``breusch_pagan_stat``/``breusch_pagan_p``, ``alpha``/``robust``/``n_iter``,
        ``count``, ``rho_ma_min``/``rho_ma_max``, and ``active_drivers``.
    """
    if isinstance(drivers, pd.DataFrame):
        names = (
            list(driver_names)
            if driver_names is not None
            else [str(c) for c in drivers.columns]
        )
        x_raw = drivers[names].to_numpy(dtype=float)
    elif isinstance(drivers, dict):
        names = list(driver_names) if driver_names is not None else list(drivers.keys())
        x_raw = np.column_stack(
            [np.asarray(drivers[n], dtype=float).ravel() for n in names]
        )
    else:
        x_raw = np.asarray(drivers, dtype=float)
        if x_raw.ndim == 1:
            x_raw = x_raw[:, None]
        names = (
            [f"driver_{j + 1}" for j in range(x_raw.shape[1])]
            if driver_names is None
            else [str(n) for n in driver_names]
        )

    anchor = 2.65 if rho_ma_clean is None else float(rho_ma_clean)
    y = np.asarray(grain_density, dtype=float).ravel()

    if x_raw.ndim != 2 or x_raw.shape[1] != len(names):
        raise ValueError(
            f"Driver matrix shape {x_raw.shape} does not match {len(names)} driver names."
        )
    if x_raw.shape[0] != y.shape[0]:
        raise ValueError(
            f"Driver rows ({x_raw.shape[0]}) must match grain density samples ({y.shape[0]})."
        )

    # Drop rows that are non-finite or physically implausible.
    mask = (
        np.isfinite(y)
        & (y >= rho_ma_min)
        & (y <= rho_ma_max)
        & np.all(np.isfinite(x_raw), axis=1)
    )
    n = int(np.sum(mask))

    if n == 0:
        return {
            "driver_names": names,
            "center": [0.0] * len(names),
            "scale": [1.0] * len(names),
            "coef": [0.0] * len(names),
            "native_slopes": [0.0] * len(names),
            "intercept": round(anchor, 4),
            "rho_ma_clean": round(anchor, 4),
            "r2": 0.0,
            "rmse": 0.0,
            "mae": 0.0,
            "robust_rmse": 0.0,
            "robust_mae": 0.0,
            "resid_mad": 0.0,
            "vif": {str(nm): 1.0 for nm in names},
            "breusch_pagan_stat": 0.0,
            "breusch_pagan_p": 1.0,
            "alpha": float(alpha),
            "robust": bool(robust),
            "n_iter": 0,
            "count": 0,
            "rho_ma_min": float(rho_ma_min),
            "rho_ma_max": float(rho_ma_max),
            "active_drivers": [],
        }

    x_v = x_raw[mask]
    y_v = y[mask]
    z_drivers, center, scale = _robust_standardize(x_v)

    # Design matrix with an explicit intercept column appended last.
    design = np.column_stack([z_drivers, np.ones(n)])

    sample_w = np.ones(n, dtype=float)
    coef = _ridge_solve(design, y_v, float(alpha), sample_w)
    n_iter = 0
    if robust and n >= 4:
        for _ in range(max(int(irls_max_iter), 1)):
            resid = y_v - design @ coef
            resid_mad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
            delta_scaled = float(huber_delta) * max(resid_mad, 1e-6)
            new_w = _huber_weights(resid, delta_scaled)
            new_coef = _ridge_solve(design, y_v, float(alpha), new_w)
            n_iter += 1
            change = float(np.max(np.abs(new_coef - coef)))
            coef, sample_w = new_coef, new_w
            if change < float(irls_tol):
                break

    beta = coef[:-1]
    intercept = float(coef[-1])

    y_pred = np.clip(intercept + z_drivers @ beta, rho_ma_min, rho_ma_max)
    resid = y_v - y_pred
    rmse = float(np.sqrt(np.mean(resid**2)))
    mae = float(np.mean(np.abs(resid)))
    resid_mad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
    abs_dev = np.abs(resid)
    capped = np.minimum(abs_dev, 3.0 * max(resid_mad, 1e-9))
    robust_rmse = float(np.sqrt(np.mean(capped**2)))
    robust_mae = float(np.median(abs_dev))
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y_v - np.mean(y_v)) ** 2))
    r2 = (
        float(max(0.0, min(1.0, 1.0 - ss_res / ss_tot)))
        if ss_tot > 1e-12
        else (1.0 if rmse < 1e-4 else 0.0)
    )

    vif = _variance_inflation_factors(z_drivers, names)
    bp_stat, bp_p = _breusch_pagan_stat(resid, z_drivers)

    # Re-express per-driver slopes in native units (g/cc per driver unit).
    native_slopes = [float(b / s) for b, s in zip(beta, scale, strict=False)]

    return {
        "driver_names": names,
        "center": [round(float(c), 6) for c in center],
        "scale": [round(float(s), 6) for s in scale],
        "coef": [round(float(b), 6) for b in beta],
        "native_slopes": [round(v, 8) for v in native_slopes],
        "intercept": round(intercept, 6),
        "rho_ma_clean": round(anchor, 4),
        "r2": round(r2, 4),
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "robust_rmse": round(robust_rmse, 5),
        "robust_mae": round(robust_mae, 5),
        "resid_mad": round(resid_mad, 5),
        "vif": {k: round(float(v), 3) for k, v in vif.items()},
        "breusch_pagan_stat": round(float(bp_stat), 3),
        "breusch_pagan_p": round(float(bp_p), 4),
        "alpha": float(alpha),
        "robust": bool(robust),
        "n_iter": int(n_iter),
        "count": n,
        "rho_ma_min": float(rho_ma_min),
        "rho_ma_max": float(rho_ma_max),
        "active_drivers": [
            str(nm) for nm, b in zip(names, beta, strict=False) if abs(float(b)) > 1e-9
        ],
    }


def grain_density_from_correlation_multivariate(
    drivers: Union[np.ndarray, pd.DataFrame, Dict[str, Sequence[float]]],
    fit: dict,
    driver_names: Optional[Sequence[str]] = None,
    rho_ma_min: Optional[float] = None,
    rho_ma_max: Optional[float] = None,
) -> np.ndarray:
    """Apply a multivariate grain-density fit produced by the multivariate fitter.

    Re-standardizes each driver with the stored ``center``/``scale`` statistics, then
    evaluates ``rho_ma = intercept + sum_j coef_j * z_j``. Non-finite drivers fall back to
    their center (``z = 0``) so those samples reproduce the clean-sand intercept rather
    than propagating NaNs.

    Args:
        drivers: ``(n, p)`` matrix, DataFrame, or mapping matching the fitted
            ``driver_names`` order (unless `driver_names` overrides it).
        fit (dict): Output of :func:`fit_grain_density_correlation_multivariate`.
        driver_names (sequence of str, optional): Override the driver order to match `fit`.
        rho_ma_min (float, optional): Override the clamp from the fit.
        rho_ma_max (float, optional): Override the clamp from the fit.

    Returns:
        np.ndarray: Predicted grain/matrix density (g/cc), clamped to bounds.
    """
    fit_names = [str(n) for n in fit.get("driver_names", [])]
    if not fit_names:
        raise ValueError("Fit bundle is missing 'driver_names'.")

    order = list(driver_names) if driver_names is not None else fit_names
    center = np.asarray(fit.get("center", [0.0]), dtype=float)
    scale = np.asarray(fit.get("scale", [1.0]), dtype=float)
    coef = np.asarray(fit.get("coef", [0.0]), dtype=float)
    intercept = float(fit.get("intercept", fit.get("rho_ma_clean", 2.65)))
    lo = float(fit.get("rho_ma_min", 2.55) if rho_ma_min is None else rho_ma_min)
    hi = float(fit.get("rho_ma_max", 3.00) if rho_ma_max is None else rho_ma_max)

    if isinstance(drivers, pd.DataFrame):
        x = drivers[order].to_numpy(dtype=float)
    elif isinstance(drivers, dict):
        x = np.column_stack(
            [np.asarray(drivers[n], dtype=float).ravel() for n in order]
        )
    else:
        x = np.asarray(drivers, dtype=float)
        if x.ndim == 1:
            x = x[:, None]

    if x.shape[1] != len(fit_names):
        raise ValueError(
            f"Drivers ({x.shape[1]}) do not match the fitted columns ({len(fit_names)})."
        )
    if len(order) != len(fit_names):
        raise ValueError(
            f"Driver name list ({len(order)}) does not match the fit ({len(fit_names)})."
        )

    z = (x - center) / np.where(np.abs(scale) > 1e-12, scale, 1.0)
    z = np.where(np.isfinite(z), z, 0.0)
    rho_ma = intercept + z @ coef
    return np.clip(np.asarray(rho_ma, dtype=float), lo, hi)
