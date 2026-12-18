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
    "brooks_corey_gas_oil_relperm",
    "brooks_corey_relperm",
    "carlson_scanning_curve",
    "compute_welge_diagnostics",
    "corey_gas_oil_relperm",
    "corey_relperm",
    "correct_core_data",
    "craig_wettability_summary",
    "dean_stark_cbw_correction",
    "dean_stark_saturation_correction",
    "estimate_cbw_from_qv",
    "estimate_rock_compressibility",
    "evaluate_three_phase_grid",
    "extract_endscale_endpoints",
    "extract_relperm_endpoints",
    "fit_endpoint_rock_quality_correlation",
    "fit_grain_density_correlation",
    "fit_grain_density_correlation_multivariate",
    "fit_land_trapping",
    "fit_relperm",
    "fit_relperm_by_rock_type",
    "gas_water_relperm",
    "generate_jfunc_table",
    "generate_scal_uncertainty_cases",
    "generate_sgof_table",
    "generate_swfn_sgfn_tables",
    "generate_swgf_tables",
    "generate_swof_table",
    "grain_density_from_correlation",
    "grain_density_from_correlation_multivariate",
    "humidity_to_total_porosity",
    "killough_scanning_curve",
    "klinkenberg_permeability_correction",
    "land_trapped_saturation",
    "let_gas_oil_relperm",
    "let_relperm",
    "normalize_gas_saturation",
    "normalize_water_saturation",
    "overburden_permeability_correction",
    "overburden_poroperm_correction",
    "overburden_porosity_correction",
    "pc_lab_to_reservoir",
    "predict_endpoint_from_correlation",
    "qc_relperm_sample",
    "rebase_relperm_curves",
    "skjaeveland_imbibition_pc",
    "three_phase_kro",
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
    swcr: Optional[float] = None,
) -> Union[float, np.ndarray, pd.Series]:
    """Compute normalized mobile water saturation $S_{wn} \\in [0, 1]$ between $S_{w,\\text{ref}}$ and $1 - S_{or}$.

    When `swcr` is omitted (default), $S_{w,\\text{ref}} = S_{wirr}$:
    $$S_{wn} = \\text{clip}\\left(\\frac{S_w - S_{wirr}}{1 - S_{wirr} - S_{or}}, 0.0, 1.0\\right)$$
    When `swcr > swirr` is supplied, $S_{w,\\text{ref}} = S_{wcr}$ for mobile water phase normalization.
    """
    sw_ref = (
        float(swcr)
        if (swcr is not None and float(swcr) > float(swirr))
        else float(swirr)
    )
    denom = max(1.0 - sw_ref - float(sor), 1e-6)
    is_scalar = np.isscalar(sw)
    is_series = isinstance(sw, pd.Series)
    sw_arr = np.asarray(sw, dtype=float)
    swn = np.clip((sw_arr - sw_ref) / denom, 0.0, 1.0)
    if is_scalar:
        return float(swn)
    if is_series:
        return pd.Series(swn, index=sw.index, name="SWN")
    return swn


def normalize_gas_saturation(
    sg: Union[float, np.ndarray, pd.Series, Sequence[float]],
    swirr: float = 0.15,
    sgc: float = 0.05,
    sorg: float = 0.15,
) -> Dict[str, np.ndarray]:
    """Normalize gas and oil saturations for a Gas-Oil system in the presence of connate water $S_{wc}$.

    Enforces PHY-01 / PHY-03:
      - $S_{g,\\max} = 1 - S_{wc}$, $S_{g,\\text{mob}} = 1 - S_{wc} - S_{org}$
      - $S_{gn,g} = \\text{clip}((S_g - S_{gc}) / (S_{g,\\text{mob}} - S_{gc}), 0, 1)$ so $k_{rg}$ hits
        $k_{rg}(S_{org})$ at $S_g = 1 - S_{wc} - S_{org}$.
      - $S_{on} = \\text{clip}((S_{g,\\text{mob}} - S_g) / S_{g,\\text{mob}}, 0, 1)$ so $k_{rog}$ hits
        $k_{rog}(S_g=0) = k_{ro}^0$ at $S_g = 0$ and $0$ at $S_g = 1 - S_{wc} - S_{org}$.
    """
    sg_arr = np.atleast_1d(np.asarray(sg, dtype=float))
    swl = float(np.clip(swirr, 0.0, 0.85))
    sgc_v = float(np.clip(sgc, 0.0, max(1.0 - swl - 0.06, 0.0)))
    sg_max = max(1.0 - swl, sgc_v + 0.06)
    sorg_v = float(np.clip(sorg, 0.0, max(sg_max - sgc_v - 0.05, 0.0)))
    sg_max_mobile = max(sg_max - sorg_v, sgc_v + 0.05)

    sgn_g = np.clip((sg_arr - sgc_v) / max(sg_max_mobile - sgc_v, 1e-6), 0.0, 1.0)
    sgn_o = np.clip((sg_max_mobile - sg_arr) / max(sg_max_mobile, 1e-6), 0.0, 1.0)
    return {
        "sg": sg_arr,
        "sl": np.clip(1.0 - sg_arr, 0.0, 1.0),
        "sgn_g": sgn_g,
        "sgn_o": sgn_o,
        "sg_max": np.asarray([sg_max], dtype=float),
        "sg_max_mobile": np.asarray([sg_max_mobile], dtype=float),
    }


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
    swcr: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Compute water-oil relative permeability ($k_{rw}, k_{ro}$) using the modified Corey (1954) power-law model.

    Supports distinct connate ($S_{wl} = S_{wirr}$) and critical ($S_{wcr}$) water saturations:
    when `swcr > swirr`, $k_{rw} = 0$ for $S_w \\le S_{wcr}$ while $k_{ro}$ remains active from $S_{wirr}$.
    """
    sw_arr = np.atleast_1d(np.asarray(sw, dtype=float))
    swn_o = np.asarray(
        normalize_water_saturation(sw_arr, swirr=swirr, sor=sor), dtype=float
    )
    swn_w = (
        np.asarray(
            normalize_water_saturation(sw_arr, swirr=swirr, sor=sor, swcr=swcr),
            dtype=float,
        )
        if swcr is not None and float(swcr) > float(swirr)
        else swn_o
    )
    krw = np.clip(float(krw_max) * np.power(swn_w, max(float(nw), 1e-4)), 0.0, 1.0)
    kro = np.clip(
        float(kro_max) * np.power(1.0 - swn_o, max(float(no), 1e-4)), 0.0, 1.0
    )

    mob_w = krw / max(float(mu_w), 1e-6)
    mob_o = kro / max(float(mu_o), 1e-6)
    tot_mob = mob_w + mob_o
    fw = np.where(tot_mob > 1e-12, mob_w / tot_mob, np.where(swn_o >= 1.0, 1.0, 0.0))

    return {
        "sw": sw_arr,
        "swn": swn_o,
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
    swcr: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Compute relative permeability ($k_{rw}, k_{ro}$) using the Brooks-Corey (1964) pore-size distribution model."""
    lam_safe = max(float(lam), 1e-3)
    sw_arr = np.atleast_1d(np.asarray(sw, dtype=float))
    swn_o = np.asarray(
        normalize_water_saturation(sw_arr, swirr=swirr, sor=sor), dtype=float
    )
    swn_w = (
        np.asarray(
            normalize_water_saturation(sw_arr, swirr=swirr, sor=sor, swcr=swcr),
            dtype=float,
        )
        if swcr is not None and float(swcr) > float(swirr)
        else swn_o
    )
    exp_w = (2.0 + 3.0 * lam_safe) / lam_safe
    exp_o = (2.0 + lam_safe) / lam_safe

    krw = np.clip(float(krw_max) * np.power(swn_w, exp_w), 0.0, 1.0)
    kro = np.clip(
        float(kro_max) * np.power(1.0 - swn_o, 2.0) * (1.0 - np.power(swn_o, exp_o)),
        0.0,
        1.0,
    )

    mob_w = krw / max(float(mu_w), 1e-6)
    mob_o = kro / max(float(mu_o), 1e-6)
    tot_mob = mob_w + mob_o
    fw = np.where(tot_mob > 1e-12, mob_w / tot_mob, np.where(swn_o >= 1.0, 1.0, 0.0))

    return {
        "sw": sw_arr,
        "swn": swn_o,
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
    swcr: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Compute relative permeability ($k_{rw}, k_{ro}$) using the Lomeland-Ebeltoft-Thomas (LET, 2005) correlation."""
    sw_arr = np.atleast_1d(np.asarray(sw, dtype=float))
    swn_o = np.asarray(
        normalize_water_saturation(sw_arr, swirr=swirr, sor=sor), dtype=float
    )
    swn_w = (
        np.asarray(
            normalize_water_saturation(sw_arr, swirr=swirr, sor=sor, swcr=swcr),
            dtype=float,
        )
        if swcr is not None and float(swcr) > float(swirr)
        else swn_o
    )
    s_o = 1.0 - swn_o
    s_o_w = 1.0 - swn_w

    num_w = np.power(swn_w, max(float(lw), 1e-4))
    den_w = num_w + max(float(ew), 1e-6) * np.power(s_o_w, max(float(tw), 1e-4))
    krw = np.where(den_w > 1e-12, float(krw_max) * (num_w / den_w), 0.0)

    num_o = np.power(s_o, max(float(lo), 1e-4))
    den_o = num_o + max(float(eo), 1e-6) * np.power(swn_o, max(float(to), 1e-4))
    kro = np.where(den_o > 1e-12, float(kro_max) * (num_o / den_o), 0.0)

    krw = np.clip(krw, 0.0, 1.0)
    kro = np.clip(kro, 0.0, 1.0)

    mob_w = krw / max(float(mu_w), 1e-6)
    mob_o = kro / max(float(mu_o), 1e-6)
    tot_mob = mob_w + mob_o
    fw = np.where(tot_mob > 1e-12, mob_w / tot_mob, np.where(swn_o >= 1.0, 1.0, 0.0))

    return {
        "sw": sw_arr,
        "swn": swn_o,
        "krw": krw,
        "kro": kro,
        "fw": fw,
    }


def corey_gas_oil_relperm(
    sg: Union[float, np.ndarray, pd.Series, Sequence[float]],
    swirr: float = 0.15,
    sgc: float = 0.05,
    sorg: float = 0.15,
    krg_max: float = 0.85,
    krog_max: float = 0.90,
    ng: float = 2.5,
    nog: float = 2.5,
    mu_g: float = 0.02,
    mu_o: float = 1.5,
) -> Dict[str, np.ndarray]:
    """Compute gas-oil relative permeability ($k_{rg}, k_{rog}$) using the modified Corey power-law model."""
    norm = normalize_gas_saturation(sg, swirr=swirr, sgc=sgc, sorg=sorg)
    sg_arr, sl_arr = norm["sg"], norm["sl"]
    sgn_g, sgn_o = norm["sgn_g"], norm["sgn_o"]

    krg = np.clip(float(krg_max) * np.power(sgn_g, max(float(ng), 1e-4)), 0.0, 1.0)
    krog = np.clip(float(krog_max) * np.power(sgn_o, max(float(nog), 1e-4)), 0.0, 1.0)
    krg[sg_arr <= float(sgc) + 1e-9] = 0.0

    mob_g = krg / max(float(mu_g), 1e-6)
    mob_o = krog / max(float(mu_o), 1e-6)
    tot_mob = mob_g + mob_o
    fg = np.where(tot_mob > 1e-12, mob_g / tot_mob, np.where(sgn_g >= 1.0, 1.0, 0.0))

    return {
        "sg": sg_arr,
        "sl": sl_arr,
        "sgn": sgn_g,
        "sgn_o": sgn_o,
        "krg": krg,
        "krog": krog,
        "fg": fg,
    }


def brooks_corey_gas_oil_relperm(
    sg: Union[float, np.ndarray, pd.Series, Sequence[float]],
    swirr: float = 0.15,
    sgc: float = 0.05,
    sorg: float = 0.15,
    krg_max: float = 0.85,
    krog_max: float = 0.90,
    lam: float = 2.0,
    mu_g: float = 0.02,
    mu_o: float = 1.5,
) -> Dict[str, np.ndarray]:
    """Compute gas-oil relative permeability ($k_{rg}, k_{rog}$) using the Brooks-Corey (1964) model.

    Oil is the wetting phase relative to gas (non-wetting):
      $$k_{rog} = k_{rog,\\max} S_{on}^{(2 + 3\\lambda)/\\lambda}, \\quad
        k_{rg} = k_{rg,\\max} (1 - S_{ln})^2 \\left(1 - S_{ln}^{(2 + \\lambda)/\\lambda}\\right)$$
    where $S_{ln} = 1 - S_{gn,g}$.
    """
    lam_safe = max(float(lam), 1e-3)
    norm = normalize_gas_saturation(sg, swirr=swirr, sgc=sgc, sorg=sorg)
    sg_arr, sl_arr = norm["sg"], norm["sl"]
    sgn_g, sgn_o = norm["sgn_g"], norm["sgn_o"]
    sln = 1.0 - sgn_g

    exp_wet = (2.0 + 3.0 * lam_safe) / lam_safe
    exp_nw = (2.0 + lam_safe) / lam_safe

    krog = np.clip(float(krog_max) * np.power(sgn_o, exp_wet), 0.0, 1.0)
    krg = np.clip(
        float(krg_max) * np.power(1.0 - sln, 2.0) * (1.0 - np.power(sln, exp_nw)),
        0.0,
        1.0,
    )
    krg[sg_arr <= float(sgc) + 1e-9] = 0.0

    mob_g = krg / max(float(mu_g), 1e-6)
    mob_o = krog / max(float(mu_o), 1e-6)
    tot_mob = mob_g + mob_o
    fg = np.where(tot_mob > 1e-12, mob_g / tot_mob, np.where(sgn_g >= 1.0, 1.0, 0.0))

    return {
        "sg": sg_arr,
        "sl": sl_arr,
        "sgn": sgn_g,
        "sgn_o": sgn_o,
        "krg": krg,
        "krog": krog,
        "fg": fg,
    }


def let_gas_oil_relperm(
    sg: Union[float, np.ndarray, pd.Series, Sequence[float]],
    swirr: float = 0.15,
    sgc: float = 0.05,
    sorg: float = 0.15,
    krg_max: float = 0.85,
    krog_max: float = 0.90,
    lg: float = 2.0,
    eg: float = 1.5,
    tg: float = 2.0,
    log: float = 2.0,
    eog: float = 1.5,
    tog: float = 2.0,
    mu_g: float = 0.02,
    mu_o: float = 1.5,
) -> Dict[str, np.ndarray]:
    """Compute gas-oil relative permeability ($k_{rg}, k_{rog}$) using the LET (2005) correlation."""
    norm = normalize_gas_saturation(sg, swirr=swirr, sgc=sgc, sorg=sorg)
    sg_arr, sl_arr = norm["sg"], norm["sl"]
    sgn_g, sgn_o = norm["sgn_g"], norm["sgn_o"]

    num_g = np.power(sgn_g, max(float(lg), 1e-4))
    den_g = num_g + max(float(eg), 1e-6) * np.power(1.0 - sgn_g, max(float(tg), 1e-4))
    krg = np.where(den_g > 1e-12, float(krg_max) * (num_g / den_g), 0.0)
    krg[sg_arr <= float(sgc) + 1e-9] = 0.0

    num_o = np.power(sgn_o, max(float(log), 1e-4))
    den_o = num_o + max(float(eog), 1e-6) * np.power(1.0 - sgn_o, max(float(tog), 1e-4))
    krog = np.where(den_o > 1e-12, float(krog_max) * (num_o / den_o), 0.0)

    krg = np.clip(krg, 0.0, 1.0)
    krog = np.clip(krog, 0.0, 1.0)

    mob_g = krg / max(float(mu_g), 1e-6)
    mob_o = krog / max(float(mu_o), 1e-6)
    tot_mob = mob_g + mob_o
    fg = np.where(tot_mob > 1e-12, mob_g / tot_mob, np.where(sgn_g >= 1.0, 1.0, 0.0))

    return {
        "sg": sg_arr,
        "sl": sl_arr,
        "sgn": sgn_g,
        "sgn_o": sgn_o,
        "krg": krg,
        "krog": krog,
        "fg": fg,
    }


def gas_water_relperm(
    sw: Union[float, np.ndarray, pd.Series, Sequence[float]],
    model: str = "corey",
    swirr: float = 0.15,
    sgr: float = 0.20,
    swcr: Optional[float] = None,
    krw_max: float = 0.35,
    krg_max: float = 0.85,
    nw: float = 3.0,
    ng: float = 2.5,
    lam: float = 2.0,
    lw: float = 2.0,
    ew: float = 1.5,
    tw: float = 2.0,
    lg: float = 2.0,
    eg: float = 1.5,
    tg: float = 2.0,
    mu_w: float = 0.5,
    mu_g: float = 0.02,
) -> Dict[str, np.ndarray]:
    """Compute two-phase Gas-Water relative permeability ($k_{rw}, k_{rg}$) for dry-gas / aquifer-drive systems."""
    m = (model or "corey").strip().lower().replace("-", "_")
    if m in ("bc", "brookscorey"):
        m = "brooks_corey"
    if m == "brooks_corey":
        res = brooks_corey_relperm(
            sw,
            swirr=swirr,
            sor=sgr,
            krw_max=krw_max,
            kro_max=krg_max,
            lam=lam,
            mu_w=mu_w,
            mu_o=mu_g,
            swcr=swcr,
        )
    elif m == "let":
        res = let_relperm(
            sw,
            swirr=swirr,
            sor=sgr,
            krw_max=krw_max,
            kro_max=krg_max,
            lw=lw,
            ew=ew,
            tw=tw,
            lo=lg,
            eo=eg,
            to=tg,
            mu_w=mu_w,
            mu_o=mu_g,
            swcr=swcr,
        )
    else:
        res = corey_relperm(
            sw,
            swirr=swirr,
            sor=sgr,
            krw_max=krw_max,
            kro_max=krg_max,
            nw=nw,
            no=ng,
            mu_w=mu_w,
            mu_o=mu_g,
            swcr=swcr,
        )
    sw_arr = res["sw"]
    krw = res["krw"]
    krg = res["kro"]
    fw = res["fw"]
    return {
        "sw": sw_arr,
        "sg": np.clip(1.0 - sw_arr, 0.0, 1.0),
        "swn": res["swn"],
        "krw": krw,
        "krg": krg,
        "fw": fw,
        "fg": np.clip(1.0 - fw, 0.0, 1.0),
    }


def _rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return round(float(np.sqrt(np.mean((np.asarray(y) - np.asarray(pred)) ** 2))), 5)


def _log_rmse(
    y: np.ndarray, pred: np.ndarray, kr_floor: float = 1e-5
) -> Optional[float]:
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(pred, dtype=float)
    mask = np.isfinite(y_arr) & np.isfinite(p_arr) & (y_arr > kr_floor)
    if not np.any(mask):
        return None
    diff = np.log10(np.maximum(p_arr[mask], kr_floor)) - np.log10(
        np.maximum(y_arr[mask], kr_floor)
    )
    return round(float(np.sqrt(np.mean(diff**2))), 5)


def rebase_relperm_curves(
    kr: Sequence[Optional[float]],
    base_perm_md: Optional[float],
    k_abs_md: Optional[float],
    base_perm_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Rebase laboratory relative permeability to Klinkenberg-corrected absolute permeability $k_{\\infty}$.

    Enforces PHY-04: $k_{r,\\text{abs}} = k_{r,\\text{lab}} \\cdot (k_{\\text{base}} / k_{\\infty})$.
    If `base_perm_type` is already absolute (`k_abs`, `k_inf`, `klinkenberg`, `k_liquid`), or if
    either permeability is missing/non-positive, returns the original curve unchanged with a note.
    """
    arr = np.asarray([np.nan if v is None else float(v) for v in kr], dtype=float)
    btype = (base_perm_type or "").strip().lower().replace("-", "_").replace(" ", "_")
    if btype in ("k_abs", "kabs", "k_inf", "kinf", "klinkenberg", "k_liquid", "k_liq"):
        return {
            "kr": [None if not np.isfinite(v) else float(v) for v in arr],
            "factor": 1.0,
            "applied": False,
            "warning": None,
        }
    if (
        base_perm_md is None
        or k_abs_md is None
        or not np.isfinite(float(base_perm_md))
        or not np.isfinite(float(k_abs_md))
        or float(base_perm_md) <= 0.0
        or float(k_abs_md) <= 0.0
    ):
        return {
            "kr": [None if not np.isfinite(v) else float(v) for v in arr],
            "factor": 1.0,
            "applied": False,
            "warning": "Missing base_perm_md or k_abs_md; could not rebase to absolute permeability.",
        }
    factor = float(base_perm_md) / float(k_abs_md)
    rebased = arr * factor
    warn = None
    if np.any(np.isfinite(rebased) & (rebased > 1.02)):
        warn = (
            f"Rebased kr exceeds 1.0 (factor={factor:.3f}); verify base_perm_md ({base_perm_md}) "
            f"vs k_abs ({k_abs_md})."
        )
    rebased_clipped = np.where(np.isfinite(rebased), np.clip(rebased, 0.0, 1.0), np.nan)
    return {
        "kr": [
            None if not np.isfinite(v) else round(float(v), 5) for v in rebased_clipped
        ],
        "factor": round(factor, 5),
        "applied": True,
        "warning": warn,
    }


def _weighted_residual(
    pred: np.ndarray,
    y: np.ndarray,
    objective: str = "linear",
    kr_floor: float = 1e-5,
) -> np.ndarray:
    """Compute linear, log-decade, or hybrid (linear + scaled log) residuals (PHY-05)."""
    obj = (objective or "linear").strip().lower()
    lin = pred - y
    if obj == "linear":
        return lin
    pos = y > kr_floor
    if not np.any(pos):
        return lin
    log_r = np.log10(np.maximum(pred[pos], kr_floor)) - np.log10(
        np.maximum(y[pos], kr_floor)
    )
    if obj == "log":
        return log_r
    # Hybrid: balance linear peak fidelity with log-decade tail fidelity (~1 decade == 0.25 kr)
    return np.concatenate([lin, 0.25 * log_r])


def _fit_relperm_normalized(
    swn_w: np.ndarray,
    y_w: np.ndarray,
    swn_o: np.ndarray,
    y_o: np.ndarray,
    model: str = "corey",
    krw_fixed: Optional[float] = None,
    kro_fixed: Optional[float] = None,
    objective: str = "linear",
    kr_floor: float = 1e-5,
    phase_names: Tuple[str, str] = ("w", "o"),
    bc_wetting: str = "a",
) -> Dict[str, Any]:
    """Fit rel-perm shape parameters on normalised saturation $S_n \\in [0, 1]$.

    `phase_names = (pa, pb)` controls output keys (`w`/`o`, `g`/`og`, `w`/`g`).
    Phase A (`swn_w`, `y_w`) rises from 0 to 1 with $s$; Phase B (`swn_o`, `y_o`) falls from 1 to 0
    with $s$ (equivalently rises with $1 - s$). `objective` supports `'linear'`, `'log'`, `'hybrid'`.
    `bc_wetting` ('a' for water-oil/gas-water, 'b' for gas-oil) sets which phase uses the wetting
    Brooks-Corey exponent.
    """
    from scipy.optimize import least_squares

    m = (model or "corey").strip().lower().replace("-", "_")
    if m in ("bc", "brookscorey"):
        m = "brooks_corey"
    obj = (objective or "linear").strip().lower()
    if obj not in ("linear", "log", "hybrid"):
        obj = "linear"
    pa, pb = phase_names
    out: Dict[str, Any] = {}
    swn_w = np.clip(np.asarray(swn_w, dtype=float), 0.0, 1.0)
    swn_o = np.clip(np.asarray(swn_o, dtype=float), 0.0, 1.0)
    y_w = np.clip(np.asarray(y_w, dtype=float), 0.0, 1.0)
    y_o = np.clip(np.asarray(y_o, dtype=float), 0.0, 1.0)
    has_w = swn_w.size >= 2
    has_o = swn_o.size >= 2

    def _corey_a(s, k, n):
        return k * np.power(s, n)

    def _corey_b(s, k, n):
        return k * np.power(1.0 - s, n)

    def _let_a(s, k, lp, ep, tp):
        num = np.power(s, lp)
        den = num + ep * np.power(1.0 - s, tp)
        return np.where(den > 1e-12, k * num / np.maximum(den, 1e-12), 0.0)

    def _let_b(s, k, lp, ep, tp):
        sb = 1.0 - s
        num = np.power(sb, lp)
        den = num + ep * np.power(s, tp)
        return np.where(den > 1e-12, k * num / np.maximum(den, 1e-12), 0.0)

    if m == "brooks_corey":
        if not (has_w or has_o):
            return out

        def _bc_a(s, k, lam):
            if bc_wetting == "b":
                sln = 1.0 - s
                return (
                    k
                    * np.power(1.0 - sln, 2.0)
                    * (1.0 - np.power(sln, (2.0 + lam) / lam))
                )
            return k * np.power(s, (2.0 + 3.0 * lam) / lam)

        def _bc_b(s, k, lam):
            if bc_wetting == "b":
                return k * np.power(1.0 - s, (2.0 + 3.0 * lam) / lam)
            return k * np.power(1.0 - s, 2.0) * (1.0 - np.power(s, (2.0 + lam) / lam))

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
                parts.append(
                    _weighted_residual(_bc_a(swn_w, kw, lam), y_w, obj, kr_floor)
                )
            if has_o:
                parts.append(
                    _weighted_residual(_bc_b(swn_o, ko, lam), y_o, obj, kr_floor)
                )
            return np.concatenate(parts)

        res = least_squares(_resid, x0=x0, bounds=(lo_b, hi_b), max_nfev=3000)
        lam, kw, ko = _unpack(res.x)
        out["lam"] = round(float(lam), 4)
        if has_w:
            pred_a = _bc_a(swn_w, kw, lam)
            out[f"kr{pa}_max"] = round(float(kw), 4)
            out[f"rmse_kr{pa}"] = _rmse(y_w, pred_a)
            out[f"log_rmse_kr{pa}"] = _log_rmse(y_w, pred_a, kr_floor)
        if has_o:
            pred_b = _bc_b(swn_o, ko, lam)
            out[f"kr{pb}_max"] = round(float(ko), 4)
            out[f"rmse_kr{pb}"] = _rmse(y_o, pred_b)
            out[f"log_rmse_kr{pb}"] = _log_rmse(y_o, pred_b, kr_floor)
        out["objective"] = obj
        return out

    # Corey / LET: phases are independent
    for is_a, phase, swn, y, fixed in (
        (True, pa, swn_w, y_w, krw_fixed),
        (False, pb, swn_o, y_o, kro_fixed),
    ):
        if swn.size < 2:
            continue
        k_init = float(np.clip(np.max(y) if y.size else 0.5, 0.01, 1.0))
        use_let = m == "let" and swn.size >= 3
        if use_let:
            fn = _let_a if is_a else _let_b
            if fixed is not None:
                k_fix = float(fixed)
                res_ls = least_squares(
                    lambda p, _fn=fn, _kf=k_fix, _s=swn, _y=y: _weighted_residual(
                        _fn(_s, _kf, p[0], p[1], p[2]), _y, obj, kr_floor
                    ),
                    x0=[2.0, 1.5, 2.0],
                    bounds=([0.2, 0.05, 0.2], [10.0, 20.0, 10.0]),
                    max_nfev=5000,
                )
                k_val, lp, ep, tp = k_fix, *res_ls.x
            else:
                res_ls = least_squares(
                    lambda p, _fn=fn, _s=swn, _y=y: _weighted_residual(
                        _fn(_s, p[0], p[1], p[2], p[3]), _y, obj, kr_floor
                    ),
                    x0=[k_init, 2.0, 1.5, 2.0],
                    bounds=([0.01, 0.2, 0.05, 0.2], [1.0, 10.0, 20.0, 10.0]),
                    max_nfev=5000,
                )
                k_val, lp, ep, tp = res_ls.x
            pred = fn(swn, k_val, lp, ep, tp)
            out.update(
                {
                    f"kr{phase}_max": round(float(k_val), 4),
                    f"l{phase}": round(float(lp), 4),
                    f"e{phase}": round(float(ep), 4),
                    f"t{phase}": round(float(tp), 4),
                    f"rmse_kr{phase}": _rmse(y, pred),
                    f"log_rmse_kr{phase}": _log_rmse(y, pred, kr_floor),
                }
            )
        else:
            fn = _corey_a if is_a else _corey_b
            p0_n = 3.0 if is_a else 2.5
            if fixed is not None:
                k_fix = float(fixed)
                res_ls = least_squares(
                    lambda p, _fn=fn, _kf=k_fix, _s=swn, _y=y: _weighted_residual(
                        _fn(_s, _kf, p[0]), _y, obj, kr_floor
                    ),
                    x0=[p0_n],
                    bounds=([0.5], [10.0]),
                    max_nfev=3000,
                )
                k_val, n_val = k_fix, float(res_ls.x[0])
            else:
                res_ls = least_squares(
                    lambda p, _fn=fn, _s=swn, _y=y: _weighted_residual(
                        _fn(_s, p[0], p[1]), _y, obj, kr_floor
                    ),
                    x0=[k_init, p0_n],
                    bounds=([0.01, 0.5], [1.0, 10.0]),
                    max_nfev=3000,
                )
                k_val, n_val = float(res_ls.x[0]), float(res_ls.x[1])
            pred = fn(swn, k_val, n_val)
            out.update(
                {
                    f"kr{phase}_max": round(float(k_val), 4),
                    f"n{phase}": round(float(n_val), 4),
                    f"rmse_kr{phase}": _rmse(y, pred),
                    f"log_rmse_kr{phase}": _log_rmse(y, pred, kr_floor),
                }
            )
            if m == "let":
                phase_lbl = (
                    "water" if phase == "w" else ("gas" if phase == "g" else "oil")
                )
                out[f"model_{phase_lbl}"] = "corey"
    out["objective"] = obj
    return out


def extract_relperm_endpoints(
    sw: Sequence[float],
    krw: Optional[Sequence[float]] = None,
    kro: Optional[Sequence[float]] = None,
    fluid_system: str = "water_oil",
    krg: Optional[Sequence[float]] = None,
    krog: Optional[Sequence[float]] = None,
    swc_test: Optional[float] = None,
) -> Dict[str, Any]:
    """Read the measured end points of one rel-perm test for water-oil, gas-oil, or gas-water.

    For `water_oil`: `sw` is water saturation, phases are `krw` and `kro`.
    For `gas_oil`: `sw` carries gas saturation `Sg`, phases are `krg` (or `krw`) and `krog` (or `kro`),
        and `swc_test` is the connate water saturation during the gas-oil flood (defaults to 0.0 if unknown).
    For `gas_water`: `sw` is water saturation, phases are `krw` and `krg` (or `kro`).
    """
    fs = (fluid_system or "water_oil").strip().lower()
    sat_arr = np.asarray(sw, dtype=float)

    def _to_arr(seq):
        if seq is None:
            return np.full(sat_arr.shape, np.nan)
        return np.asarray([np.nan if v is None else v for v in seq], dtype=float)

    if fs == "gas_oil":
        krg_arr = _to_arr(krg if krg is not None else krw)
        krog_arr = _to_arr(krog if krog is not None else kro)
        mask_g = np.isfinite(sat_arr) & np.isfinite(krg_arr)
        mask_o = np.isfinite(sat_arr) & np.isfinite(krog_arr)
        any_mask = mask_g | mask_o
        swc_v = (
            float(np.clip(swc_test, 0.0, 0.7))
            if swc_test is not None and np.isfinite(swc_test)
            else 0.0
        )
        out: Dict[str, Any] = {
            "fluid_system": "gas_oil",
            "swc": round(swc_v, 4),
            "sgc": None,
            "sg_max": None,
            "sorg": None,
            "krg_at_sorg": None,
            "krog_at_sg0": None,
            "n_krg": int(mask_g.sum()),
            "n_krog": int(mask_o.sum()),
        }
        if not any_mask.any():
            return out
        sg_max = float(np.max(sat_arr[any_mask]))
        # Critical gas saturation: highest measured Sg with krg <= 1e-4, else min(Sg) with krg
        if mask_g.any():
            order_g = np.argsort(sat_arr[mask_g])
            sg_g = sat_arr[mask_g][order_g]
            kg_g = krg_arr[mask_g][order_g]
            zero_g = np.flatnonzero(kg_g <= 1e-4)
            sgc = float(sg_g[zero_g[-1]]) if zero_g.size > 0 else float(sg_g[0])
            out["krg_at_sorg"] = round(float(kg_g[-1]), 5)
        else:
            sgc = float(np.min(sat_arr[any_mask]))
        if mask_o.any():
            idx_o0 = np.flatnonzero(mask_o)[np.argmin(sat_arr[mask_o])]
            out["krog_at_sg0"] = round(float(krog_arr[idx_o0]), 5)
        sorg = max(0.0, 1.0 - swc_v - sg_max)
        out.update(
            {
                "sgc": round(max(0.0, sgc), 4),
                "sg_max": round(sg_max, 4),
                "sorg": round(sorg, 4),
            }
        )
        return out

    if fs == "gas_water":
        krw_arr = _to_arr(krw)
        krg_arr = _to_arr(krg if krg is not None else kro)
        mask_w = np.isfinite(sat_arr) & np.isfinite(krw_arr)
        mask_g = np.isfinite(sat_arr) & np.isfinite(krg_arr)
        any_mask = mask_w | mask_g
        out = {
            "fluid_system": "gas_water",
            "swc": None,
            "swcr": None,
            "sw_max": None,
            "sgr": None,
            "krw_at_sgr": None,
            "krg_at_swc": None,
            "n_krw": int(mask_w.sum()),
            "n_krg": int(mask_g.sum()),
        }
        if not any_mask.any():
            return out
        swc = float(np.min(sat_arr[any_mask]))
        sw_max = float(np.max(sat_arr[any_mask]))
        swcr = swc
        if mask_w.any():
            order_w = np.argsort(sat_arr[mask_w])
            sw_w = sat_arr[mask_w][order_w]
            kw_w = krw_arr[mask_w][order_w]
            zero_w = np.flatnonzero(kw_w <= 1e-4)
            if zero_w.size > 0:
                swcr = max(swc, float(sw_w[zero_w[-1]]))
            out["krw_at_sgr"] = round(float(kw_w[-1]), 5)
        if mask_g.any():
            idx = np.flatnonzero(mask_g)[np.argmin(sat_arr[mask_g])]
            out["krg_at_swc"] = round(float(krg_arr[idx]), 5)
        out.update(
            {
                "swc": round(swc, 4),
                "swcr": round(swcr, 4),
                "sw_max": round(sw_max, 4),
                "sgr": round(max(0.0, 1.0 - sw_max), 4),
            }
        )
        return out

    # Default: water_oil
    krw_arr = _to_arr(krw)
    kro_arr = _to_arr(kro)
    mask_w = np.isfinite(sat_arr) & np.isfinite(krw_arr)
    mask_o = np.isfinite(sat_arr) & np.isfinite(kro_arr)
    any_mask = mask_w | mask_o
    out = {
        "swc": None,
        "swcr": None,
        "sw_max": None,
        "sor": None,
        "krw_at_sor": None,
        "kro_at_swc": None,
        "n_krw": int(mask_w.sum()),
        "n_kro": int(mask_o.sum()),
    }
    if not any_mask.any():
        return out
    swc = float(np.min(sat_arr[any_mask]))
    sw_max = float(np.max(sat_arr[any_mask]))
    swcr = swc
    if mask_w.any():
        order_w = np.argsort(sat_arr[mask_w])
        sw_w = sat_arr[mask_w][order_w]
        kw_w = krw_arr[mask_w][order_w]
        zero_w = np.flatnonzero(kw_w <= 1e-4)
        if zero_w.size > 0:
            swcr = max(swc, float(sw_w[zero_w[-1]]))
        out["krw_at_sor"] = round(float(kw_w[-1]), 5)
    if mask_o.any():
        idx = np.flatnonzero(mask_o)[np.argmin(sat_arr[mask_o])]
        out["kro_at_swc"] = round(float(kro_arr[idx]), 5)
    out.update(
        {
            "swc": round(swc, 4),
            "swcr": round(swcr, 4),
            "sw_max": round(sw_max, 4),
            "sor": round(1.0 - sw_max, 4),
        }
    )
    return out


def qc_relperm_sample(
    sw: Sequence[float],
    krw: Optional[Sequence[float]] = None,
    kro: Optional[Sequence[float]] = None,
    tol: float = 0.01,
    fluid_system: str = "water_oil",
    krg: Optional[Sequence[float]] = None,
    krog: Optional[Sequence[float]] = None,
    swc_test: Optional[float] = None,
    method: Optional[str] = None,
    mu_w: Optional[float] = None,
    mu_o: Optional[float] = None,
    net_stress_psi: Optional[float] = None,
    reservoir_ncs_psi: Optional[float] = None,
    base_perm_type: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Quality-check one measured rel-perm test and return a list of flags.

    Supports `water_oil`, `gas_oil`, and `gas_water`, plus laboratory condition checks
    (unsteady-state low viscosity ratio, ambient vs reservoir net confining stress, base perm).
    """
    fs = (fluid_system or "water_oil").strip().lower()
    sat_arr = np.asarray(sw, dtype=float)

    def _to_arr(seq):
        if seq is None:
            return np.full(sat_arr.shape, np.nan)
        return np.asarray([np.nan if v is None else v for v in seq], dtype=float)

    if fs == "gas_oil":
        sat_name, p1_name, p2_name = "Sg", "krg", "krog"
        p1_arr = _to_arr(krg if krg is not None else krw)
        p2_arr = _to_arr(krog if krog is not None else kro)
    elif fs == "gas_water":
        sat_name, p1_name, p2_name = "Sw", "krw", "krg"
        p1_arr = _to_arr(krw)
        p2_arr = _to_arr(krg if krg is not None else kro)
    else:
        sat_name, p1_name, p2_name = "Sw", "krw", "kro"
        p1_arr = _to_arr(krw)
        p2_arr = _to_arr(kro)

    flags: List[Dict[str, str]] = []

    def _flag(code: str, severity: str, message: str) -> None:
        flags.append({"code": code, "severity": severity, "message": message})

    finite_s = np.isfinite(sat_arr)
    mask_1 = finite_s & np.isfinite(p1_arr)
    mask_2 = finite_s & np.isfinite(p2_arr)
    n_pts = int((mask_1 | mask_2).sum())
    if n_pts < 3:
        _flag(
            "few_points",
            "warning",
            f"Only {n_pts} saturation point(s); at least 3 are needed for a shape fit.",
        )
    if np.any(sat_arr[finite_s] < 0) or np.any(sat_arr[finite_s] > 1):
        _flag(f"{sat_name.lower()}_range", "error", f"{sat_name} outside 0-1.")
    if fs == "gas_oil" and swc_test is not None and np.isfinite(swc_test):
        if np.any(sat_arr[finite_s] + float(swc_test) > 1.0 + tol):
            _flag(
                "sg_plus_swc_gt_1",
                "error",
                f"Sg + Swc ({float(swc_test):.3f}) exceeds 1.0 (PHY-01 violation).",
            )
    for name, arr, mask in ((p1_name, p1_arr, mask_1), (p2_name, p2_arr, mask_2)):
        vals = arr[mask]
        if vals.size and (np.any(vals < 0) or np.any(vals > 1)):
            _flag(f"{name}_range", "error", f"{name} outside 0-1.")
    s_vals = sat_arr[mask_1 | mask_2]
    if s_vals.size != np.unique(np.round(s_vals, 4)).size:
        _flag(
            f"duplicate_{sat_name.lower()}",
            "warning",
            f"Repeated {sat_name} values in one test.",
        )
    if mask_1.sum() >= 2:
        order = np.argsort(sat_arr[mask_1])
        d = np.diff(p1_arr[mask_1][order])
        if np.any(d < -tol):
            _flag(
                f"{p1_name}_non_monotonic",
                "warning",
                f"{p1_name} decreases as {sat_name} increases.",
            )
    if mask_2.sum() >= 2:
        order = np.argsort(sat_arr[mask_2])
        d = np.diff(p2_arr[mask_2][order])
        if np.any(d > tol):
            _flag(
                f"{p2_name}_non_monotonic",
                "warning",
                f"{p2_name} increases as {sat_name} increases.",
            )
    both = mask_1 & mask_2
    if both.any() and np.any(p1_arr[both] + p2_arr[both] > 1.0 + 2 * tol):
        _flag(
            "kr_sum_gt_1",
            "warning",
            f"{p1_name} + {p2_name} > 1 at some points; check the base permeability used for normalisation.",
        )

    if mask_2.sum() >= 2:
        idx_last = np.flatnonzero(mask_2)[np.argmax(sat_arr[mask_2])]
        if float(p2_arr[idx_last]) > 2 * tol:
            res_lbl = (
                "Sorg" if fs == "gas_oil" else ("Sgr" if fs == "gas_water" else "Sor")
            )
            _flag(
                f"{res_lbl.lower()}_not_reached",
                "info",
                f"{p2_name} is still above zero at the highest {sat_name}, so endpoint {res_lbl} is overestimated.",
            )
    if mask_1.sum() >= 2:
        idx_first = np.flatnonzero(mask_1)[np.argmin(sat_arr[mask_1])]
        if float(p1_arr[idx_first]) > tol:
            crit_lbl = "Sgc" if fs == "gas_oil" else "Swc"
            _flag(
                f"{crit_lbl.lower()}_not_reached",
                "info",
                f"{p1_name} is above zero at the lowest {sat_name}, so the true {crit_lbl} is lower than measured.",
            )

    # Laboratory condition & method QC (Phase 3.4)
    meth = (method or "").strip().lower()
    if (
        fs == "water_oil"
        and any(tok in meth for tok in ("unsteady", "uss", "jbn"))
        and mu_w is not None
        and mu_o is not None
        and float(mu_w) > 0
        and (float(mu_o) / float(mu_w)) < 2.0
    ):
        _flag(
            "uss_low_visc_ratio",
            "warning",
            f"Unsteady-state (JBN) test has low viscosity ratio (μo/μw = {float(mu_o) / float(mu_w):.2f} < 2); "
            "piston-like displacement limits intermediate kr resolution.",
        )
    if (
        net_stress_psi is not None
        and reservoir_ncs_psi is not None
        and float(reservoir_ncs_psi) > 500.0
        and float(net_stress_psi) < 0.6 * float(reservoir_ncs_psi)
    ):
        _flag(
            "ambient_vs_reservoir_stress",
            "info",
            f"Test net stress ({float(net_stress_psi):.0f} psi) is well below reservoir NCS "
            f"({float(reservoir_ncs_psi):.0f} psi); verify stress sensitivity.",
        )
    if base_perm_type:
        btype = base_perm_type.strip().lower().replace("-", "_").replace(" ", "_")
        if btype in ("ko_swc", "ko@swc", "k_o_swc", "effective_oil", "k_eff"):
            _flag(
                "ko_swc_base_perm",
                "info",
                "Lab kr normalized to ko@Swc (effective base perm); rebase to k_abs if simulator PERMX is absolute.",
            )
    return flags


def fit_relperm_by_rock_type(
    samples: Sequence[Dict[str, Any]],
    model: str = "corey",
    min_points: int = 3,
    endpoint_stat: str = "mean",
    fluid_system: str = "water_oil",
    objective: str = "linear",
    rebase_to_kabs: bool = False,
    reservoir_ncs_psi: Optional[float] = None,
) -> Dict[str, Any]:
    """Fit one rel-perm parameter set per rock type from several measured tests.

    Uses the normalise-average-denormalise approach across `water_oil`, `gas_oil`, or `gas_water`:
    1. Optionally rebase lab kr to `k_abs` when `rebase_to_kabs=True` (PHY-04).
    2. Read each test's end points and QC flags.
    3. Normalise each test to `[0, 1]` saturation and `kr / kr_max`.
    4. Pool normalised points per rock type and fit Corey / Brooks-Corey / LET shape using
       `'linear'`, `'log'`, or `'hybrid'` objective with endpoints fixed at 1.0.
    5. Combine endpoints by mean or median, and emit RT-level warnings for mixed base perms or methods.
    """
    fs = (fluid_system or "water_oil").strip().lower()
    stat = np.median if str(endpoint_stat).lower() == "median" else np.mean
    per_sample: List[Dict[str, Any]] = []
    by_rt: Dict[str, List[Dict[str, Any]]] = {}

    for s in samples or []:
        sat_raw = (
            s.get("sg")
            if (fs == "gas_oil" and s.get("sg") is not None)
            else s.get("sw")
        )
        sat = np.asarray(sat_raw or [], dtype=float)
        if fs == "gas_oil":
            p1_in = s.get("krg") if s.get("krg") is not None else s.get("krw")
            p2_in = s.get("krog") if s.get("krog") is not None else s.get("kro")
        elif fs == "gas_water":
            p1_in = s.get("krw")
            p2_in = s.get("krg") if s.get("krg") is not None else s.get("kro")
        else:
            p1_in = s.get("krw")
            p2_in = s.get("kro")

        p1_list = p1_in if p1_in is not None else [None] * sat.size
        p2_list = p2_in if p2_in is not None else [None] * sat.size

        base_perm_md = s.get("base_perm_md")
        k_abs_md = s.get("k_abs_md") or s.get("permeability")
        base_perm_type = s.get("base_perm_type")
        rebase_factor = 1.0
        rebase_warn = None
        if rebase_to_kabs and base_perm_md is not None and k_abs_md is not None:
            r1 = rebase_relperm_curves(p1_list, base_perm_md, k_abs_md, base_perm_type)
            r2 = rebase_relperm_curves(p2_list, base_perm_md, k_abs_md, base_perm_type)
            p1_list, p2_list = r1["kr"], r2["kr"]
            rebase_factor = float(r1["factor"])
            rebase_warn = r1["warning"] or r2["warning"]

        p1 = np.asarray([np.nan if v is None else v for v in p1_list], dtype=float)
        p2 = np.asarray([np.nan if v is None else v for v in p2_list], dtype=float)

        rt_key = str(s.get("rt", "all"))
        swc_test = s.get("swc_test")
        ep = extract_relperm_endpoints(
            sat,
            krw=p1 if fs != "gas_oil" else None,
            kro=p2 if fs == "water_oil" else None,
            krg=p1 if fs == "gas_oil" else (p2 if fs == "gas_water" else None),
            krog=p2 if fs == "gas_oil" else None,
            fluid_system=fs,
            swc_test=swc_test,
        )
        qc = qc_relperm_sample(
            sat,
            krw=p1 if fs != "gas_oil" else None,
            kro=p2 if fs == "water_oil" else None,
            krg=p1 if fs == "gas_oil" else (p2 if fs == "gas_water" else None),
            krog=p2 if fs == "gas_oil" else None,
            fluid_system=fs,
            swc_test=swc_test,
            method=s.get("method"),
            mu_w=s.get("mu_w_cp"),
            mu_o=s.get("mu_o_cp"),
            net_stress_psi=s.get("net_stress_psi"),
            reservoir_ncs_psi=reservoir_ncs_psi,
            base_perm_type=base_perm_type,
        )
        if rebase_warn:
            qc.append(
                {
                    "code": "rebase_warning",
                    "severity": "warning",
                    "message": rebase_warn,
                }
            )

        span = None
        if fs == "gas_oil":
            if ep["sgc"] is not None and ep["sg_max"] is not None:
                span = ep["sg_max"] - ep["sgc"]
            n_pts = max(ep["n_krg"], ep["n_krog"])
        elif fs == "gas_water":
            if ep["swc"] is not None and ep["sgr"] is not None:
                span = 1.0 - ep["swc"] - ep["sgr"]
            n_pts = max(ep["n_krw"], ep["n_krg"])
        else:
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
            "fluid_system": fs,
            **ep,
            "rebase_factor": rebase_factor,
            "base_perm_type": base_perm_type,
            "method": s.get("method"),
            "qc": qc,
            "used": used,
            "excluded_reason": reason,
        }
        per_sample.append(rec)
        if used:
            by_rt.setdefault(rt_key, []).append(
                {
                    "ep": ep,
                    "sat": sat,
                    "p1": p1,
                    "p2": p2,
                    "label": s.get("label"),
                    "base_perm_type": (base_perm_type or "").strip().lower(),
                    "method": (s.get("method") or "").strip().lower(),
                }
            )

    fits: Dict[str, Any] = {}
    for rt_key, tests in by_rt.items():
        s_a_list: List[float] = []
        y_a_list: List[float] = []
        s_b_list: List[float] = []
        y_b_list: List[float] = []
        rt_warnings: List[str] = []

        # PHY-04 & Method pooling warnings
        btypes = {t["base_perm_type"] for t in tests if t["base_perm_type"]}
        if len(btypes) > 1 and not rebase_to_kabs:
            rt_warnings.append(
                f"Mixed base permeability types ({', '.join(sorted(btypes))}); enable rebase to k_abs."
            )
        methods_present = {t["method"] for t in tests if t["method"]}
        if len(methods_present) > 1:
            rt_warnings.append(
                f"Pooled multiple test methods ({', '.join(sorted(methods_present))}); check curvature consistency."
            )

        if fs == "gas_oil":
            swc_l, sgc_l, sorg_l, krg0_l, krog0_l = [], [], [], [], []
            for t in tests:
                ep = t["ep"]
                swc_v = float(ep["swc"])
                sgc_v = float(ep["sgc"])
                sg_max_v = float(ep["sg_max"])
                sorg_v = float(ep["sorg"])
                swc_l.append(swc_v)
                sgc_l.append(sgc_v)
                sorg_l.append(sorg_v)

                span_g = max(sg_max_v - sgc_v, 1e-6)
                span_o = max(sg_max_v, 1e-6)
                sgn_g = np.clip((t["sat"] - sgc_v) / span_g, 0.0, 1.0)
                # For _fit_relperm_normalized phase B, 1 - s == sgn_o => s == sg / sg_max_v
                s_for_o = np.clip(t["sat"] / span_o, 0.0, 1.0)

                krg0 = ep["krg_at_sorg"]
                krog0 = ep["krog_at_sg0"]
                if krg0 is not None and krg0 > 1e-4:
                    krg0_l.append(float(krg0))
                    m_g = np.isfinite(sgn_g) & np.isfinite(t["p1"])
                    s_a_list.extend(sgn_g[m_g].tolist())
                    y_a_list.extend((t["p1"][m_g] / krg0).tolist())
                if krog0 is not None and krog0 > 1e-4:
                    krog0_l.append(float(krog0))
                    m_o = np.isfinite(s_for_o) & np.isfinite(t["p2"])
                    s_b_list.extend(s_for_o[m_o].tolist())
                    y_b_list.extend((t["p2"][m_o] / krog0).tolist())

            shape = _fit_relperm_normalized(
                np.asarray(s_a_list),
                np.asarray(y_a_list),
                np.asarray(s_b_list),
                np.asarray(y_b_list),
                model=model,
                krw_fixed=1.0 if len(s_a_list) >= 2 else None,
                kro_fixed=1.0 if len(s_b_list) >= 2 else None,
                objective=objective,
                phase_names=("g", "og"),
                bc_wetting="b",
            )
            fit: Dict[str, Any] = {
                "rt": rt_key,
                "fluid_system": "gas_oil",
                "model": (model or "corey").strip().lower(),
                "objective": shape.get("objective", objective),
                "swirr": round(float(stat(swc_l)), 4),
                "sgc": round(float(stat(sgc_l)), 4),
                "sorg": round(float(stat(sorg_l)), 4),
                "krg_max": round(float(stat(krg0_l)), 4) if krg0_l else None,
                "krog_max": round(float(stat(krog0_l)), 4) if krog0_l else None,
                "n_samples": len(tests),
                "n_points_krg": len(s_a_list),
                "n_points_krog": len(s_b_list),
                "samples": [t["label"] for t in tests],
                "endpoint_stat": "median" if stat is np.median else "mean",
                "warnings": rt_warnings,
            }
            for k, v in shape.items():
                if k in ("krg_max", "krog_max", "objective"):
                    continue
                if k.startswith("rmse_") or k.startswith("log_rmse_"):
                    fit[f"{k}_norm"] = v
                else:
                    fit[k] = v
            fits[rt_key] = fit
            continue

        # water_oil or gas_water
        swc_l, swcr_l, sres_l, kr1_l, kr2_l = [], [], [], [], []
        for t in tests:
            ep = t["ep"]
            swc = float(ep["swc"])
            swcr = float(ep.get("swcr") if ep.get("swcr") is not None else swc)
            sres = float(ep["sgr"] if fs == "gas_water" else ep["sor"])
            span = max(1.0 - swc - sres, 1e-6)
            swc_l.append(swc)
            swcr_l.append(swcr)
            sres_l.append(sres)
            swn = (t["sat"] - swc) / span
            kr10 = ep["krw_at_sgr"] if fs == "gas_water" else ep["krw_at_sor"]
            kr20 = ep["krg_at_swc"] if fs == "gas_water" else ep["kro_at_swc"]
            if kr10 is not None and kr10 > 1e-4:
                kr1_l.append(float(kr10))
                m_1 = np.isfinite(swn) & np.isfinite(t["p1"])
                s_a_list.extend(swn[m_1].tolist())
                y_a_list.extend((t["p1"][m_1] / kr10).tolist())
            if kr20 is not None and kr20 > 1e-4:
                kr2_l.append(float(kr20))
                m_2 = np.isfinite(swn) & np.isfinite(t["p2"])
                s_b_list.extend(swn[m_2].tolist())
                y_b_list.extend((t["p2"][m_2] / kr20).tolist())

        pnames = ("w", "g") if fs == "gas_water" else ("w", "o")
        shape = _fit_relperm_normalized(
            np.asarray(s_a_list),
            np.asarray(y_a_list),
            np.asarray(s_b_list),
            np.asarray(y_b_list),
            model=model,
            krw_fixed=1.0 if len(s_a_list) >= 2 else None,
            kro_fixed=1.0 if len(s_b_list) >= 2 else None,
            objective=objective,
            phase_names=pnames,
            bc_wetting="a",
        )
        if fs == "gas_water":
            fit = {
                "rt": rt_key,
                "fluid_system": "gas_water",
                "model": (model or "corey").strip().lower(),
                "objective": shape.get("objective", objective),
                "swirr": round(float(stat(swc_l)), 4),
                "swcr": round(float(stat(swcr_l)), 4),
                "sgr": round(float(stat(sres_l)), 4),
                "krw_max": round(float(stat(kr1_l)), 4) if kr1_l else None,
                "krg_max": round(float(stat(kr2_l)), 4) if kr2_l else None,
                "n_samples": len(tests),
                "n_points_krw": len(s_a_list),
                "n_points_krg": len(s_b_list),
                "samples": [t["label"] for t in tests],
                "endpoint_stat": "median" if stat is np.median else "mean",
                "warnings": rt_warnings,
            }
            skip_keys = ("krw_max", "krg_max", "objective")
        else:
            fit = {
                "rt": rt_key,
                "fluid_system": "water_oil",
                "model": (model or "corey").strip().lower(),
                "objective": shape.get("objective", objective),
                "swirr": round(float(stat(swc_l)), 4),
                "swcr": round(float(stat(swcr_l)), 4),
                "sor": round(float(stat(sres_l)), 4),
                "krw_max": round(float(stat(kr1_l)), 4) if kr1_l else None,
                "kro_max": round(float(stat(kr2_l)), 4) if kr2_l else None,
                "n_samples": len(tests),
                "n_points_krw": len(s_a_list),
                "n_points_kro": len(s_b_list),
                "samples": [t["label"] for t in tests],
                "endpoint_stat": "median" if stat is np.median else "mean",
                "warnings": rt_warnings,
            }
            skip_keys = ("krw_max", "kro_max", "objective")
        for k, v in shape.items():
            if k in skip_keys:
                continue
            if k.startswith("rmse_") or k.startswith("log_rmse_"):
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
    fluid_system: str = "water_oil",
    objective: str = "linear",
    sg: Optional[Sequence[float]] = None,
    krg: Optional[Sequence[float]] = None,
    krog: Optional[Sequence[float]] = None,
    sgc: Optional[float] = None,
    sorg: Optional[float] = None,
    sgr: Optional[float] = None,
    fixed_krg_max: Optional[float] = None,
    fixed_krog_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Fit Corey, LET or Brooks-Corey relative permeability parameters to laboratory SCAL data.

    Supports `water_oil` (`sw`, `krw`, `kro`), `gas_oil` (`sg`, `krg`, `krog`), and
    `gas_water` (`sw`, `krw`, `krg`), with `linear`, `log`, or `hybrid` objective weighting.
    """
    fs = (fluid_system or "water_oil").strip().lower()
    model_clean = (model or "corey").strip().lower().replace("-", "_")
    if model_clean in ("bc", "brookscorey"):
        model_clean = "brooks_corey"

    if fs == "gas_oil":
        sg_arr = np.asarray(sg if sg is not None else sw, dtype=float)
        valid_sg = sg_arr[np.isfinite(sg_arr)]
        if len(valid_sg) < 2:
            raise ValueError(
                "At least 2 valid gas saturation points are required for gas_oil fit_relperm."
            )
        swirr_val = float(np.clip(swirr, 0.0, 0.7)) if swirr is not None else 0.0
        krg_seq = krg if krg is not None else krw
        krog_seq = krog if krog is not None else kro
        ep_auto = extract_relperm_endpoints(
            sg_arr,
            krg=krg_seq,
            krog=krog_seq,
            fluid_system="gas_oil",
            swc_test=swirr_val,
        )
        sgc_val = float(sgc) if sgc is not None else float(ep_auto["sgc"] or 0.0)
        sorg_val = float(sorg) if sorg is not None else float(ep_auto["sorg"] or 0.1)
        if swirr_val + sgc_val + sorg_val >= 0.95:
            sorg_val = max(0.0, 0.90 - swirr_val - sgc_val)

        norm = normalize_gas_saturation(
            sg_arr, swirr=swirr_val, sgc=sgc_val, sorg=sorg_val
        )
        sgn_g_all = norm["sgn_g"]
        s_o_all = 1.0 - norm["sgn_o"]

        s_g, y_g, sg_g = (
            np.asarray([], dtype=float),
            np.asarray([], dtype=float),
            np.asarray([], dtype=float),
        )
        s_o, y_o, sg_o = (
            np.asarray([], dtype=float),
            np.asarray([], dtype=float),
            np.asarray([], dtype=float),
        )
        if krg_seq is not None:
            arr_g = np.asarray(
                [np.nan if v is None else v for v in krg_seq], dtype=float
            )
            mg = np.isfinite(sgn_g_all) & np.isfinite(arr_g)
            s_g, y_g, sg_g = sgn_g_all[mg], arr_g[mg], sg_arr[mg]
        if krog_seq is not None:
            arr_o = np.asarray(
                [np.nan if v is None else v for v in krog_seq], dtype=float
            )
            mo = np.isfinite(s_o_all) & np.isfinite(arr_o)
            s_o, y_o, sg_o = s_o_all[mo], arr_o[mo], sg_arr[mo]

        krg_fix = fixed_krg_max if fixed_krg_max is not None else fixed_krw_max
        krog_fix = fixed_krog_max if fixed_krog_max is not None else fixed_kro_max
        if anchor_endpoints:
            if krg_fix is None and y_g.size > 0:
                krg_fix = float(np.clip(y_g[np.argmax(sg_g)], 0.01, 1.0))
            if krog_fix is None and y_o.size > 0:
                krog_fix = float(np.clip(y_o[np.argmin(sg_o)], 0.01, 1.0))

        out: Dict[str, Any] = {
            "fluid_system": "gas_oil",
            "model": model_clean,
            "swirr": round(swirr_val, 4),
            "sgc": round(sgc_val, 4),
            "sorg": round(sorg_val, 4),
        }
        out.update(
            _fit_relperm_normalized(
                s_g,
                y_g,
                s_o,
                y_o,
                model=model_clean,
                krw_fixed=krg_fix,
                kro_fixed=krog_fix,
                objective=objective,
                phase_names=("g", "og"),
                bc_wetting="b",
            )
        )
        out["anchored"] = bool(krg_fix is not None or krog_fix is not None)
        return out

    # water_oil or gas_water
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
    res_sat_in = sgr if (fs == "gas_water" and sgr is not None) else sor
    sor_val = (
        float(res_sat_in)
        if res_sat_in is not None
        else float(np.clip(1.0 - np.max(valid_sw), 0.0, 0.6))
    )
    if swirr_val + sor_val >= 0.95:
        sor_val = max(0.0, 0.90 - swirr_val)

    swn_all = np.asarray(
        normalize_water_saturation(sw_arr, swirr=swirr_val, sor=sor_val), dtype=float
    )
    p2_seq = (krg if krg is not None else kro) if fs == "gas_water" else kro
    out = {
        "model": model_clean,
        "swirr": round(swirr_val, 4),
        "sgr" if fs == "gas_water" else "sor": round(sor_val, 4),
    }
    if fs != "water_oil":
        out["fluid_system"] = fs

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
    if p2_seq is not None:
        p2_arr = np.asarray([np.nan if v is None else v for v in p2_seq], dtype=float)
        mask_o = np.isfinite(swn_all) & np.isfinite(p2_arr)
        swn_o, y_o, sw_o = swn_all[mask_o], p2_arr[mask_o], sw_arr[mask_o]

    krw_fixed = fixed_krw_max
    p2_fixed = (
        (fixed_krg_max if fixed_krg_max is not None else fixed_kro_max)
        if fs == "gas_water"
        else fixed_kro_max
    )
    if anchor_endpoints:
        if krw_fixed is None and y_w.size > 0:
            krw_fixed = float(np.clip(y_w[np.argmax(sw_w)], 0.01, 1.0))
        if p2_fixed is None and y_o.size > 0:
            p2_fixed = float(np.clip(y_o[np.argmin(sw_o)], 0.01, 1.0))

    pnames = ("w", "g") if fs == "gas_water" else ("w", "o")
    out.update(
        _fit_relperm_normalized(
            swn_w,
            y_w,
            swn_o,
            y_o,
            model=model_clean,
            krw_fixed=krw_fixed,
            kro_fixed=p2_fixed,
            objective=objective,
            phase_names=pnames,
            bc_wetting="a",
        )
    )
    out["anchored"] = bool(krw_fixed is not None or p2_fixed is not None)
    return out


def skjaeveland_imbibition_pc(
    sw: Union[float, np.ndarray, pd.Series, Sequence[float]],
    swirr: float = 0.15,
    sor: float = 0.20,
    cw: float = 2.0,
    aw: float = 0.5,
    co: float = -1.5,
    ao: float = 0.5,
    pc_min: float = -50.0,
    pc_max: float = 50.0,
) -> Dict[str, Any]:
    """Compute Skjaeveland (2000) imbibition capillary pressure allowing mixed/oil-wet negative crossover.

    $$P_{c,\\text{imb}}(S_w) = \\frac{c_w}{\\left(\\frac{S_w - S_{wl}}{1 - S_{wl}}\\right)^{a_w}}
        + \\frac{c_o}{\\left(\\frac{1 - S_w - S_{or}}{1 - S_{or}}\\right)^{a_o}}$$
    with $c_w \\ge 0$ (spontaneous water imbibition) and $c_o \\le 0$ (forced water imbibition).
    """
    sw_arr = np.atleast_1d(np.asarray(sw, dtype=float))
    swl = float(np.clip(swirr, 0.0, 0.85))
    sor_v = float(np.clip(sor, 0.0, max(0.95 - swl, 0.01)))
    sw_norm = np.clip((sw_arr - swl) / max(1.0 - swl, 1e-6), 1e-3, 1.0)
    so_norm = np.clip((1.0 - sw_arr - sor_v) / max(1.0 - sor_v, 1e-6), 1e-3, 1.0)
    cw_v = max(float(cw), 0.0)
    co_v = min(float(co), 0.0)
    pc = cw_v * np.power(sw_norm, -max(float(aw), 0.05)) + co_v * np.power(
        so_norm, -max(float(ao), 0.05)
    )
    pc = np.clip(pc, float(pc_min), float(pc_max))
    pc = np.minimum.accumulate(pc)

    # Locate Pc = 0 spontaneous-imbibition crossover saturation
    sw_cross = None
    if pc.size >= 2 and float(pc[0]) > 0.0 and float(pc[-1]) < 0.0:
        idx = int(np.searchsorted(-pc, 0.0))
        if 0 < idx < pc.size:
            p0, p1 = float(pc[idx - 1]), float(pc[idx])
            s0, s1 = float(sw_arr[idx - 1]), float(sw_arr[idx])
            frac = p0 / max(p0 - p1, 1e-9)
            sw_cross = round(s0 + frac * (s1 - s0), 4)

    return {"sw": sw_arr, "pc": pc, "sw_crossover": sw_cross}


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
    swcr: Optional[float] = None,
    allow_negative_pc: bool = False,
    skjaeveland_params: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Generate a simulator-ready Water-Oil Relative Permeability & Capillary Pressure (`SWOF`) table.

    Supports distinct connate (`swirr`) and critical (`swcr`) water saturations, drainage or
    Skjaeveland imbibition capillary pressure (including negative forced-imbibition `PCOW`),
    and enforces strict monotonicity (PHY-01, PHY-05, IND-01).
    """
    swl = float(swirr)
    sw_max_mobile = max(1.0 - float(sor), swl + 0.05)
    swcr_eff = (
        float(np.clip(swcr, swl, sw_max_mobile - 0.02))
        if swcr is not None and float(swcr) > swl + 1e-4
        else swl
    )
    sw_grid = np.linspace(swl, sw_max_mobile, max(int(n_points), 5))
    if swcr_eff > swl + 1e-4:
        sw_grid = np.unique(np.round(np.append(sw_grid, swcr_eff), 6))
    if sw_max_mobile < 1.0:
        if drainage_to_sw1 and (1.0 - sw_max_mobile) > 0.08:
            tail = np.linspace(sw_max_mobile, 1.0, 5)[1:]
            sw_grid = np.concatenate([sw_grid, tail])
        else:
            sw_grid = np.append(sw_grid, 1.0)
    sw_grid = np.unique(np.round(sw_grid, 6))

    m = model.strip().lower()
    if m == "brooks_corey":
        rp = brooks_corey_relperm(
            sw_grid,
            swirr=swl,
            sor=sor,
            krw_max=krw_max,
            kro_max=kro_max,
            lam=lam,
            swcr=swcr_eff,
        )
    elif m == "let":
        rp = let_relperm(
            sw_grid,
            swirr=swl,
            sor=sor,
            krw_max=krw_max,
            kro_max=kro_max,
            lw=lw,
            ew=ew,
            tw=tw,
            lo=lo,
            eo=eo,
            to=to,
            swcr=swcr_eff,
        )
    else:
        rp = corey_relperm(
            sw_grid,
            swirr=swl,
            sor=sor,
            krw_max=krw_max,
            kro_max=kro_max,
            nw=nw,
            no=no,
            swcr=swcr_eff,
        )

    krw = rp["krw"].copy()
    kro = rp["kro"].copy()
    krw[sw_grid <= swcr_eff + 1e-9] = 0.0
    if sw_max_mobile < 1.0:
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
        lo_pc = -abs(float(pc_max)) if allow_negative_pc else 0.0
        hi_pc = max(
            float(pc_max),
            float(np.nanmax(pcow)) if np.any(np.isfinite(pcow)) else float(pc_max),
        )
        pcow = np.clip(pcow, lo_pc, hi_pc)
        pcow = np.minimum.accumulate(pcow)
    elif skjaeveland_params is not None:
        sk = skjaeveland_imbibition_pc(
            sw_grid,
            swirr=swl,
            sor=sor,
            cw=float(skjaeveland_params.get("cw", 2.0)),
            aw=float(skjaeveland_params.get("aw", 0.5)),
            co=float(skjaeveland_params.get("co", -1.5)) if allow_negative_pc else 0.0,
            ao=float(skjaeveland_params.get("ao", 0.5)),
            pc_min=-abs(float(pc_max)) if allow_negative_pc else 0.0,
            pc_max=float(pc_max),
        )
        pcow = sk["pc"]
    else:
        swn_pc = np.clip((sw_grid - swl) / max(1.0 - swl, 1e-6), 1e-3, 1.0)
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
    model: str = "corey",
    lam: float = 2.0,
    lg: float = 2.0,
    eg: float = 1.5,
    tg: float = 2.0,
    log: float = 2.0,
    eog: float = 1.5,
    tog: float = 2.0,
    krg_at_swc: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate a simulator-ready Gas-Oil Relative Permeability & Capillary Pressure (`SGOF`) table.

    Supports Corey, Brooks-Corey, and LET formulations. Enforces PHY-03: `KRG` hits `krg_max`
    at `Sg = 1 - Swc - Sorg` (residual oil to gas), and optionally ramps linearly to `krg_at_swc`
    at `Sg = 1 - Swc`. Strictly increasing `SG` from `0.0` through `sgc` up to `1 - swirr`.
    """
    swl = float(np.clip(swirr, 0.0, 0.80))
    sgc_v = float(np.clip(sgc, 0.0, max(1.0 - swl - 0.10, 0.0)))
    sg_max = max(1.0 - swl, sgc_v + 0.10)
    sorg_v = float(np.clip(sorg, 0.0, max(sg_max - sgc_v - 0.05, 0.0)))
    sg_max_mobile = max(sg_max - sorg_v, sgc_v + 0.05)

    pts = [0.0]
    if sgc_v > 1e-4:
        pts.append(sgc_v)
    mobile_pts = np.linspace(sgc_v, sg_max_mobile, max(int(n_points) - 2, 5))
    tail_pts = [sg_max]
    if sg_max - sg_max_mobile > 0.08:
        tail_pts = np.linspace(sg_max_mobile, sg_max, 4)[1:].tolist()
    sg_grid = np.unique(np.round(np.concatenate([pts, mobile_pts, tail_pts]), 6))

    m = (model or "corey").strip().lower().replace("-", "_")
    if m in ("bc", "brookscorey"):
        m = "brooks_corey"
    if m == "brooks_corey":
        rp = brooks_corey_gas_oil_relperm(
            sg_grid,
            swirr=swl,
            sgc=sgc_v,
            sorg=sorg_v,
            krg_max=krg_max,
            krog_max=krog_max,
            lam=lam,
        )
    elif m == "let":
        rp = let_gas_oil_relperm(
            sg_grid,
            swirr=swl,
            sgc=sgc_v,
            sorg=sorg_v,
            krg_max=krg_max,
            krog_max=krog_max,
            lg=lg,
            eg=eg,
            tg=tg,
            log=log,
            eog=eog,
            tog=tog,
        )
    else:
        rp = corey_gas_oil_relperm(
            sg_grid,
            swirr=swl,
            sgc=sgc_v,
            sorg=sorg_v,
            krg_max=krg_max,
            krog_max=krog_max,
            ng=ng,
            nog=nog,
        )

    krg = rp["krg"].copy()
    krog = rp["krog"].copy()
    krg[sg_grid <= sgc_v + 1e-9] = 0.0
    krog[sg_grid >= sg_max_mobile - 1e-9] = 0.0

    # Tail region (1 - Swc - Sorg < Sg <= 1 - Swc): ramp krg to krg_end while krog stays 0
    krg_end = (
        float(np.clip(max(float(krg_max), float(krg_at_swc)), 0.0, 1.0))
        if krg_at_swc is not None
        else float(np.clip(krg_max, 0.0, 1.0))
    )
    above_mob = sg_grid > sg_max_mobile + 1e-9
    if np.any(above_mob):
        frac_tail = (sg_grid[above_mob] - sg_max_mobile) / max(
            sg_max - sg_max_mobile, 1e-6
        )
        krg[above_mob] = float(krg_max) + (krg_end - float(krg_max)) * frac_tail
        krog[above_mob] = 0.0

    if pcog_values is not None and len(pcog_values) == len(sg_grid):
        pcog = np.maximum.accumulate(
            np.maximum(np.asarray(pcog_values, dtype=float), 0.0)
        )
        pcog[sg_grid <= 1e-9] = 0.0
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


def generate_swgf_tables(
    n_points: int = 21,
    model: str = "corey",
    swirr: float = 0.15,
    sgr: float = 0.20,
    swcr: Optional[float] = None,
    krw_max: float = 0.35,
    krg_max: float = 0.85,
    nw: float = 3.0,
    ng: float = 2.5,
    lam: float = 2.0,
    lw: float = 2.0,
    ew: float = 1.5,
    tw: float = 2.0,
    lg: float = 2.0,
    eg: float = 1.5,
    tg: float = 2.0,
    pc_entry: float = 1.5,
    pc_exponent: float = 1.5,
    pc_max: float = 50.0,
    pc_values: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Generate two-phase Gas-Water simulator tables (`SWFN` + `SGFN`) for dry-gas reservoirs."""
    swof_like = generate_swof_table(
        n_points=n_points,
        model=model,
        swirr=swirr,
        sor=sgr,
        krw_max=krw_max,
        kro_max=krg_max,
        nw=nw,
        no=ng,
        lam=lam,
        lw=lw,
        ew=ew,
        tw=tw,
        lo=lg,
        eo=eg,
        to=tg,
        pc_entry=pc_entry,
        pc_exponent=pc_exponent,
        pc_max=pc_max,
        pc_values=pc_values,
        drainage_to_sw1=True,
        swcr=swcr,
    )["table"]
    swfn_df = pd.DataFrame(
        {
            "SW": swof_like["SW"],
            "KRW": swof_like["KRW"],
            "PCWG": swof_like["PCOW"],
        }
    )
    sg_vals = np.clip(1.0 - swof_like["SW"].to_numpy(dtype=float), 0.0, 1.0)
    krg_vals = swof_like["KROW"].to_numpy(dtype=float)
    ord_g = np.argsort(sg_vals)
    sgfn_df = pd.DataFrame(
        {
            "SG": np.round(sg_vals[ord_g], 4),
            "KRG": np.round(np.maximum.accumulate(krg_vals[ord_g]), 5),
            "PCOG": np.zeros(len(sg_vals), dtype=float),
        }
    ).drop_duplicates(subset=["SG"])

    lines = ["SWFN", "--   SW       KRW      PCWG"]
    for _, r in swfn_df.iterrows():
        lines.append(f"  {r['SW']:7.4f}  {r['KRW']:8.5f}  {r['PCWG']:8.4f}")
    lines.extend(["/", "", "SGFN", "--   SG       KRG      PCOG"])
    for _, r in sgfn_df.iterrows():
        lines.append(f"  {r['SG']:7.4f}  {r['KRG']:8.5f}  {r['PCOG']:8.4f}")
    lines.append("/")
    return {
        "swfn": swfn_df,
        "sgfn": sgfn_df,
        "swgf_keyword": "\n".join(lines),
    }


def compute_welge_diagnostics(
    sat: Sequence[float],
    kr_disp: Sequence[float],
    kr_displaced: Sequence[float],
    mu_disp: float = 0.5,
    mu_displaced: float = 1.5,
    sat_init: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute Buckley-Leverett Welge tangent shock-front, breakthrough recovery, and mobility ratio.

    Works identically for water-oil (displacing=water, displaced=oil) and gas-oil (displacing=gas,
    displaced=oil). Finds the tangent from `(sat_init, f(sat_init))` maximizing the slope
    `(f(s) - f_init) / (s - sat_init)` across the mobile saturation range.
    """
    s = np.asarray(sat, dtype=float)
    k1 = np.asarray(kr_disp, dtype=float)
    k2 = np.asarray(kr_displaced, dtype=float)
    mask = np.isfinite(s) & np.isfinite(k1) & np.isfinite(k2)
    s, k1, k2 = s[mask], k1[mask], k2[mask]
    if s.size < 3:
        return {
            "sw_f": None,
            "fw_f": None,
            "sw_avg_bt": None,
            "ed_bt": None,
            "mobility_ratio": None,
            "sat_crossover": None,
            "tangent_x": [],
            "tangent_y": [],
        }
    order = np.argsort(s)
    s, k1, k2 = s[order], k1[order], k2[order]

    m1 = k1 / max(float(mu_disp), 1e-6)
    m2 = k2 / max(float(mu_displaced), 1e-6)
    tot = m1 + m2
    f = np.where(tot > 1e-12, m1 / tot, np.where(k1 > 0, 1.0, 0.0))

    s_init = float(sat_init) if sat_init is not None else float(s[0])
    f_init = float(np.interp(s_init, s, f))

    # Endpoint mobility ratio M = (k1_max / mu1) / (k2_max / mu2)
    k1_max = float(np.max(k1))
    k2_max = float(np.max(k2))
    mob_ratio = (
        round(
            (k1_max / max(float(mu_disp), 1e-6))
            / (k2_max / max(float(mu_displaced), 1e-6)),
            3,
        )
        if k2_max > 1e-9
        else None
    )

    # Crossover saturation where k1 == k2
    diff_k = k1 - k2
    sat_cross = None
    cross_idx = np.flatnonzero(np.diff(np.sign(diff_k)) != 0)
    if cross_idx.size > 0:
        i0 = int(cross_idx[0])
        d0, d1 = float(diff_k[i0]), float(diff_k[i0 + 1])
        frac = -d0 / max(d1 - d0, 1e-12) if (d1 - d0) != 0 else 0.0
        sat_cross = round(float(s[i0] + frac * (s[i0 + 1] - s[i0])), 4)

    # Welge tangent: maximize secant slope (f - f_init) / (s - s_init)
    # Use a dense interpolated grid for smooth tangent placement
    s_dense = np.linspace(max(s_init, float(s[0])), float(s[-1]), 201)
    f_dense = np.interp(s_dense, s, f)
    ds = s_dense - s_init
    valid = ds > 1e-4
    if not np.any(valid):
        return {
            "sw_f": None,
            "fw_f": None,
            "sw_avg_bt": None,
            "ed_bt": None,
            "mobility_ratio": mob_ratio,
            "sat_crossover": sat_cross,
            "tangent_x": [],
            "tangent_y": [],
        }
    slopes = np.where(valid, (f_dense - f_init) / np.maximum(ds, 1e-6), -1.0)
    best_i = int(np.argmax(slopes))
    best_slope = float(slopes[best_i])
    sw_f = float(s_dense[best_i])
    fw_f = float(f_dense[best_i])
    sw_avg_bt = (
        float(
            np.clip(s_init + (1.0 - f_init) / max(best_slope, 1e-6), sw_f, float(s[-1]))
        )
        if best_slope > 1e-6
        else float(s[-1])
    )
    ed_bt = (
        float(np.clip((sw_avg_bt - s_init) / max(1.0 - s_init, 1e-6), 0.0, 1.0))
        if (1.0 - s_init) > 1e-6
        else 0.0
    )

    return {
        "sw_f": round(sw_f, 4),
        "fw_f": round(fw_f, 4),
        "sw_avg_bt": round(sw_avg_bt, 4),
        "ed_bt": round(ed_bt, 4),
        "mobility_ratio": mob_ratio,
        "sat_crossover": sat_cross,
        "tangent_x": [round(s_init, 4), round(sw_f, 4), round(sw_avg_bt, 4)],
        "tangent_y": [round(f_init, 4), round(fw_f, 4), 1.0],
    }


def craig_wettability_summary(
    sw_cross: Optional[float],
    krw_at_sor: Optional[float],
    swirr: Optional[float] = None,
    amott_index: Optional[float] = None,
    usbm_index: Optional[float] = None,
) -> Dict[str, Any]:
    """Classify qualitative wettability using Craig's (1971) rules and cross-check against Amott/USBM."""
    votes = 0
    checks = 0
    if sw_cross is not None and np.isfinite(sw_cross):
        checks += 1
        if float(sw_cross) > 0.50:
            votes += 1
        elif float(sw_cross) < 0.48:
            votes -= 1
    if krw_at_sor is not None and np.isfinite(krw_at_sor):
        checks += 1
        if float(krw_at_sor) < 0.30:
            votes += 1
        elif float(krw_at_sor) > 0.50:
            votes -= 1
    if swirr is not None and np.isfinite(swirr):
        checks += 1
        if float(swirr) > 0.20:
            votes += 1
        elif float(swirr) < 0.12:
            votes -= 1

    if checks == 0:
        craig_class = "Unknown"
    elif votes >= 2:
        craig_class = "Water-Wet"
    elif votes <= -2:
        craig_class = "Oil-Wet"
    else:
        craig_class = "Mixed / Intermediate"

    lab_class = None
    if amott_index is not None and np.isfinite(amott_index):
        ai = float(amott_index)
        lab_class = (
            "Water-Wet"
            if ai > 0.3
            else ("Oil-Wet" if ai < -0.3 else "Mixed / Intermediate")
        )
    elif usbm_index is not None and np.isfinite(usbm_index):
        ui = float(usbm_index)
        lab_class = (
            "Water-Wet"
            if ui > 0.3
            else ("Oil-Wet" if ui < -0.3 else "Mixed / Intermediate")
        )

    mismatch = bool(
        lab_class is not None
        and craig_class != "Unknown"
        and (
            (craig_class == "Water-Wet" and lab_class == "Oil-Wet")
            or (craig_class == "Oil-Wet" and lab_class == "Water-Wet")
        )
    )
    return {
        "craig_class": craig_class,
        "lab_class": lab_class,
        "wettability_mismatch": mismatch,
        "sw_crossover": round(float(sw_cross), 4)
        if sw_cross is not None and np.isfinite(sw_cross)
        else None,
        "krw_at_sor": round(float(krw_at_sor), 4)
        if krw_at_sor is not None and np.isfinite(krw_at_sor)
        else None,
    }


def three_phase_kro(
    sw: Union[float, np.ndarray, Sequence[float]],
    sg: Union[float, np.ndarray, Sequence[float]],
    swof_df: pd.DataFrame,
    sgof_df: pd.DataFrame,
    model: str = "stone1",
    som: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate three-phase oil relative permeability $k_{ro}(S_w, S_g)$ via Stone I, Stone II, or Baker.

    Enforces PHY-02 and PHY-06: reduces identically to `KROW` when $S_g = 0$ and `KROG` when
    $S_w = S_{wc}$, clips to $[0, k_{ro}^0]$, and flags any negative Stone II intermediate values.
    """
    sw_a = np.atleast_1d(np.asarray(sw, dtype=float))
    sg_a = np.atleast_1d(np.asarray(sg, dtype=float))
    so_a = np.clip(1.0 - sw_a - sg_a, 0.0, 1.0)

    sw_t = swof_df["SW"].to_numpy(dtype=float)
    krw_t = swof_df["KRW"].to_numpy(dtype=float)
    krow_t = swof_df["KROW"].to_numpy(dtype=float)
    sg_t = sgof_df["SG"].to_numpy(dtype=float)
    krg_t = sgof_df["KRG"].to_numpy(dtype=float)
    krog_t = sgof_df["KROG"].to_numpy(dtype=float)

    swl = float(sw_t[0])
    krow_swc = float(krow_t[0])
    krog_sg0 = float(krog_t[0])
    krocw = max(krow_swc, 1e-6)

    krw = np.interp(sw_a, sw_t, krw_t)
    krow = np.interp(sw_a, sw_t, krow_t)
    krg = np.interp(sg_a, sg_t, krg_t)
    krog = np.interp(sg_a, sg_t, krog_t)

    # Extract 2-phase residual oil endpoints for Stone I
    zero_ow = np.flatnonzero(krow_t <= 1e-6)
    sorw = max(0.0, 1.0 - float(sw_t[zero_ow[0]])) if zero_ow.size > 0 else 0.0
    zero_og = np.flatnonzero(krog_t <= 1e-6)
    sorg = max(0.0, 1.0 - swl - float(sg_t[zero_og[0]])) if zero_og.size > 0 else 0.0

    m = (model or "stone1").strip().lower().replace("-", "").replace("_", "")
    neg_count = 0

    if m == "baker":
        # Baker (1988) saturation-weighted linear interpolation
        w_w = np.maximum(sw_a - swl, 0.0)
        w_g = np.maximum(sg_a, 0.0)
        denom = w_w + w_g
        kro = np.where(
            denom > 1e-9, (w_w * krow + w_g * krog) / np.maximum(denom, 1e-9), krow
        )
    elif m == "stone2":
        raw = krocw * (((krow / krocw) + krw) * ((krog / krocw) + krg) - (krw + krg))
        neg_count = int(np.sum((so_a > 1e-6) & (raw < -1e-6)))
        kro = np.clip(raw, 0.0, krocw)
    else:
        # Stone I (Aziz-Settari normalized) with Fayers-Matthews Som if som is None
        if som is not None:
            som_arr = np.full_like(so_a, float(som))
        else:
            alpha = np.clip(sg_a / max(1.0 - swl - sorg, 1e-6), 0.0, 1.0)
            som_arr = (1.0 - alpha) * sorw + alpha * sorg
        denom = np.maximum(1.0 - swl - som_arr, 1e-6)
        s_o_star = np.clip((so_a - som_arr) / denom, 0.0, 1.0)
        s_w_star = np.clip((sw_a - swl) / denom, 0.0, 1.0)
        s_g_star = np.clip(sg_a / denom, 0.0, 1.0)
        beta_w = np.where(
            (1.0 - s_w_star) > 1e-6,
            (krow / krocw) / np.maximum(1.0 - s_w_star, 1e-6),
            1.0,
        )
        beta_g = np.where(
            (1.0 - s_g_star) > 1e-6,
            (krog / krocw) / np.maximum(1.0 - s_g_star, 1e-6),
            1.0,
        )
        kro = np.clip(krocw * s_o_star * beta_w * beta_g, 0.0, krocw)
        # Preserve exact 2-phase boundary reduction
        kro = np.where(sg_a <= 1e-9, krow, np.where(sw_a <= swl + 1e-9, krog, kro))

    kro = np.where(so_a <= 1e-9, 0.0, np.clip(kro, 0.0, krocw))
    return {
        "model": m,
        "sw": sw_a,
        "sg": sg_a,
        "so": so_a,
        "kro": kro,
        "krow_at_swc": round(krow_swc, 5),
        "krog_at_sg0": round(krog_sg0, 5),
        "endpoint_delta": round(abs(krow_swc - krog_sg0), 5),
        "consistent": bool(abs(krow_swc - krog_sg0) <= 1e-3),
        "negative_intermediate_count": neg_count,
    }


def evaluate_three_phase_grid(
    swof_df: pd.DataFrame,
    sgof_df: pd.DataFrame,
    model: str = "stone1",
    n_grid: int = 21,
    som: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate 3-phase `kro` over the valid `(Sw, Sg, So)` ternary simplex for visualization & QA."""
    swl = float(swof_df["SW"].iloc[0])
    n = max(int(n_grid), 6)
    sw_pts: List[float] = []
    sg_pts: List[float] = []
    so_pts: List[float] = []
    for i in range(n):
        frac_w = i / (n - 1)
        sw_v = swl + frac_w * (1.0 - swl)
        rem = max(1.0 - sw_v, 0.0)
        n_j = max(2, int(round((1.0 - frac_w) * (n - 1))) + 1)
        for j in range(n_j):
            sg_v = (j / max(n_j - 1, 1)) * rem
            so_v = max(1.0 - sw_v - sg_v, 0.0)
            sw_pts.append(round(sw_v, 4))
            sg_pts.append(round(sg_v, 4))
            so_pts.append(round(so_v, 4))

    res = three_phase_kro(sw_pts, sg_pts, swof_df, sgof_df, model=model, som=som)
    return {
        "model": res["model"],
        "swl": round(swl, 4),
        "sw": [round(float(v), 4) for v in res["sw"]],
        "sg": [round(float(v), 4) for v in res["sg"]],
        "so": [round(float(v), 4) for v in res["so"]],
        "kro": [round(float(v), 5) for v in res["kro"]],
        "krow_at_swc": res["krow_at_swc"],
        "krog_at_sg0": res["krog_at_sg0"],
        "endpoint_delta": res["endpoint_delta"],
        "consistent": res["consistent"],
        "negative_intermediate_count": res["negative_intermediate_count"],
    }


def generate_scal_uncertainty_cases(
    rt_fit: Dict[str, Any],
    sample_endpoints: Optional[Sequence[Dict[str, Any]]] = None,
    fluid_system: str = "water_oil",
    delta_sat: float = 0.03,
    delta_kr_frac: float = 0.15,
    delta_exp: float = 0.4,
) -> Dict[str, Any]:
    """Generate Low (Pessimistic), Base (P50), and High (Optimistic) SCAL rel-perm parameter sets.

    Uses plug-ensemble P10/P90 quantiles when `len(sample_endpoints) >= 3`, otherwise transparent
    engineering deltas tagged `EXPERT_DELTA`. Guarantees physical bounds (PHY-01) and recovery
    ordering: Optimistic has lower residual oil/gas & higher hydrocarbon mobility; Pessimistic
    has higher residual saturation & higher displacing-phase mobility.
    """
    fs = (fluid_system or rt_fit.get("fluid_system") or "water_oil").strip().lower()
    base = dict(rt_fit)
    eps = list(sample_endpoints or [])
    use_ensemble = len(eps) >= 3
    provenance = "PLUG_ENSEMBLE_P10_P90" if use_ensemble else "EXPERT_DELTA"

    def _q(key: str, q: float, fallback: float) -> float:
        vals = [
            float(e[key])
            for e in eps
            if e.get(key) is not None and np.isfinite(float(e[key]))
        ]
        if len(vals) >= 3:
            return float(np.percentile(vals, q))
        return fallback

    low = dict(base)
    high = dict(base)

    if fs == "gas_oil":
        swl = float(base.get("swirr", 0.15))
        sgc = float(base.get("sgc", 0.05))
        sorg = float(base.get("sorg", 0.15))
        krg_m = float(base.get("krg_max", 0.85))
        krog_m = float(base.get("krog_max", 0.90))

        # Pessimistic (early gas breakthrough, high Sorg, higher krg, lower krog)
        low["sorg"] = round(
            float(
                np.clip(
                    _q("sorg", 90, sorg + delta_sat), sorg, max(0.85 - swl - sgc, sorg)
                )
            ),
            4,
        )
        low["sgc"] = round(
            float(np.clip(_q("sgc", 10, max(0.0, sgc - delta_sat * 0.5)), 0.0, sgc)), 4
        )
        low["krg_max"] = round(
            float(
                np.clip(
                    _q("krg_at_sorg", 90, krg_m * (1.0 + delta_kr_frac)), krg_m, 1.0
                )
            ),
            4,
        )
        low["krog_max"] = round(
            float(
                np.clip(
                    _q("krog_at_sg0", 10, krog_m * (1.0 - delta_kr_frac)), 0.05, krog_m
                )
            ),
            4,
        )
        # Optimistic (delayed gas breakthrough, lower Sorg, lower krg, higher krog)
        high["sorg"] = round(
            float(np.clip(_q("sorg", 10, max(0.02, sorg - delta_sat)), 0.02, sorg)), 4
        )
        high["sgc"] = round(
            float(
                np.clip(
                    _q("sgc", 90, sgc + delta_sat * 0.5),
                    sgc,
                    max(0.80 - swl - high["sorg"], sgc),
                )
            ),
            4,
        )
        high["krg_max"] = round(
            float(
                np.clip(
                    _q("krg_at_sorg", 10, krg_m * (1.0 - delta_kr_frac)), 0.05, krg_m
                )
            ),
            4,
        )
        high["krog_max"] = round(
            float(
                np.clip(
                    _q("krog_at_sg0", 90, krog_m * (1.0 + delta_kr_frac)), krog_m, 1.0
                )
            ),
            4,
        )

        if "ng" in base:
            low["ng"] = round(max(1.0, float(base["ng"]) - delta_exp), 3)
            high["ng"] = round(min(8.0, float(base["ng"]) + delta_exp), 3)
        if "nog" in base:
            low["nog"] = round(min(8.0, float(base["nog"]) + delta_exp), 3)
            high["nog"] = round(max(1.0, float(base["nog"]) - delta_exp), 3)
    elif fs == "gas_water":
        swl = float(base.get("swirr", 0.15))
        sgr = float(base.get("sgr", 0.20))
        krw_m = float(base.get("krw_max", 0.35))
        krg_m = float(base.get("krg_max", 0.85))
        low["sgr"] = round(
            float(np.clip(_q("sgr", 90, sgr + delta_sat), sgr, max(0.85 - swl, sgr))), 4
        )
        low["krw_max"] = round(
            float(
                np.clip(_q("krw_at_sgr", 90, krw_m * (1.0 + delta_kr_frac)), krw_m, 1.0)
            ),
            4,
        )
        low["krg_max"] = round(
            float(
                np.clip(
                    _q("krg_at_swc", 10, krg_m * (1.0 - delta_kr_frac)), 0.05, krg_m
                )
            ),
            4,
        )
        high["sgr"] = round(
            float(np.clip(_q("sgr", 10, max(0.02, sgr - delta_sat)), 0.02, sgr)), 4
        )
        high["krw_max"] = round(
            float(
                np.clip(
                    _q("krw_at_sgr", 10, krw_m * (1.0 - delta_kr_frac)), 0.05, krw_m
                )
            ),
            4,
        )
        high["krg_max"] = round(
            float(
                np.clip(_q("krg_at_swc", 90, krg_m * (1.0 + delta_kr_frac)), krg_m, 1.0)
            ),
            4,
        )
        if "nw" in base:
            low["nw"] = round(max(1.0, float(base["nw"]) - delta_exp), 3)
            high["nw"] = round(min(8.0, float(base["nw"]) + delta_exp), 3)
        if "ng" in base:
            low["ng"] = round(min(8.0, float(base["ng"]) + delta_exp), 3)
            high["ng"] = round(max(1.0, float(base["ng"]) - delta_exp), 3)
    else:
        swl = float(base.get("swirr", 0.15))
        sor = float(base.get("sor", 0.20))
        krw_m = float(base.get("krw_max", 0.30))
        kro_m = float(base.get("kro_max", 0.90))
        # Pessimistic: higher Sor, higher krw_max (earlier water breakthrough), lower kro_max
        low["sor"] = round(
            float(np.clip(_q("sor", 90, sor + delta_sat), sor, max(0.85 - swl, sor))), 4
        )
        low["krw_max"] = round(
            float(
                np.clip(_q("krw_at_sor", 90, krw_m * (1.0 + delta_kr_frac)), krw_m, 1.0)
            ),
            4,
        )
        low["kro_max"] = round(
            float(
                np.clip(
                    _q("kro_at_swc", 10, kro_m * (1.0 - delta_kr_frac)), 0.05, kro_m
                )
            ),
            4,
        )
        # Optimistic: lower Sor, lower krw_max, higher kro_max
        high["sor"] = round(
            float(np.clip(_q("sor", 10, max(0.02, sor - delta_sat)), 0.02, sor)), 4
        )
        high["krw_max"] = round(
            float(
                np.clip(
                    _q("krw_at_sor", 10, krw_m * (1.0 - delta_kr_frac)), 0.05, krw_m
                )
            ),
            4,
        )
        high["kro_max"] = round(
            float(
                np.clip(_q("kro_at_swc", 90, kro_m * (1.0 + delta_kr_frac)), kro_m, 1.0)
            ),
            4,
        )
        if "nw" in base:
            low["nw"] = round(max(1.0, float(base["nw"]) - delta_exp), 3)
            high["nw"] = round(min(8.0, float(base["nw"]) + delta_exp), 3)
        if "no" in base:
            low["no"] = round(min(8.0, float(base["no"]) + delta_exp), 3)
            high["no"] = round(max(1.0, float(base["no"]) - delta_exp), 3)

    return {
        "fluid_system": fs,
        "provenance": provenance,
        "n_samples": len(eps),
        "pessimistic": low,
        "base": base,
        "optimistic": high,
    }


def land_trapped_saturation(
    s_init: Union[float, np.ndarray, Sequence[float]],
    land_c: float,
) -> Union[float, np.ndarray]:
    """Compute Land (1968) trapped non-wetting saturation: $S_{gt} = S_{gi} / (1 + C \\cdot S_{gi})$."""
    c_safe = max(float(land_c), 1e-4)
    is_scalar = np.isscalar(s_init)
    si = np.clip(np.asarray(s_init, dtype=float), 0.0, 1.0)
    st = si / (1.0 + c_safe * si)
    st = np.clip(st, 0.0, si)
    return float(st) if is_scalar else st


def fit_land_trapping(
    s_init: Sequence[float],
    s_trapped: Sequence[float],
) -> Dict[str, Any]:
    """Calibrate Land's trapping constant $C > 0$ from measured $(S_{gi}, S_{gt})$ pairs (PHY-06)."""
    from scipy.optimize import least_squares

    si = np.asarray(s_init, dtype=float)
    st = np.asarray(s_trapped, dtype=float)
    mask = np.isfinite(si) & np.isfinite(st) & (si > 1e-4) & (st > 1e-4) & (st <= si)
    if int(np.sum(mask)) == 0:
        return {
            "land_c": 1.5,
            "sgt_max": round(1.0 / 2.5, 4),
            "r2": 0.0,
            "rmse": 0.0,
            "count": 0,
            "source": "DEFAULT_FALLBACK",
        }
    si_v, st_v = si[mask], st[mask]
    c_est = np.clip((1.0 / st_v) - (1.0 / si_v), 0.05, 50.0)
    c0 = float(np.median(c_est))
    res = least_squares(
        lambda p: (si_v / (1.0 + p[0] * si_v)) - st_v,
        x0=[c0],
        bounds=([0.05], [50.0]),
        loss="soft_l1",
    )
    land_c = float(res.x[0])
    pred = si_v / (1.0 + land_c * si_v)
    rmse = float(np.sqrt(np.mean((st_v - pred) ** 2)))
    ss_res = float(np.sum((st_v - pred) ** 2))
    ss_tot = float(np.sum((st_v - np.mean(st_v)) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-12 else 1.0
    return {
        "land_c": round(land_c, 4),
        "sgt_max": round(1.0 / (1.0 + land_c), 4),
        "r2": round(r2, 4),
        "rmse": round(rmse, 5),
        "count": int(si_v.size),
        "source": "SCAL_LAB_FIT",
    }


def carlson_scanning_curve(
    s: Sequence[float],
    s_rev: float,
    s_trapped: float,
    kr_drain_fn,
) -> np.ndarray:
    """Carlson (1981) parallel-shifted non-wetting imbibition scanning curve (bounded by drainage)."""
    s_arr = np.asarray(s, dtype=float)
    sr = float(s_rev)
    st = float(np.clip(s_trapped, 0.0, sr))
    # Free (mobile) non-wetting saturation maps parallel to drainage curve
    s_free = np.where(
        s_arr <= st,
        0.0,
        np.clip(s_arr - st * ((sr - s_arr) / max(sr - st, 1e-6)), 0.0, sr),
    )
    kr_drain = np.asarray(kr_drain_fn(s_arr), dtype=float)
    kr_scan = np.where(s_arr <= st, 0.0, np.asarray(kr_drain_fn(s_free), dtype=float))
    return np.clip(np.minimum(kr_scan, kr_drain), 0.0, 1.0)


def killough_scanning_curve(
    s: Sequence[float],
    s_rev: float,
    s_trapped: float,
    kr_drain_fn,
    kr_imb_fn,
    s_max: float = 0.85,
    s_trapped_max: Optional[float] = None,
) -> np.ndarray:
    """Killough (1976) imbibition scanning curve smoothly normalized between drainage and imbibition."""
    s_arr = np.asarray(s, dtype=float)
    sr = float(s_rev)
    st = float(np.clip(s_trapped, 0.0, sr))
    st_max = float(s_trapped_max) if s_trapped_max is not None else st
    denom = max(sr - st, 1e-6)
    s_norm = st_max + np.clip((s_arr - st) / denom, 0.0, 1.0) * max(
        float(s_max) - st_max, 1e-6
    )
    kr_d_rev = float(np.atleast_1d(kr_drain_fn(np.asarray([sr])))[0])
    kr_i_max = max(float(np.atleast_1d(kr_imb_fn(np.asarray([float(s_max)])))[0]), 1e-6)
    kr_i_norm = np.asarray(kr_imb_fn(s_norm), dtype=float)
    kr_drain = np.asarray(kr_drain_fn(s_arr), dtype=float)
    kr_scan = np.where(s_arr <= st, 0.0, kr_i_norm * (kr_d_rev / kr_i_max))
    return np.clip(np.minimum(kr_scan, kr_drain), 0.0, 1.0)


def fit_endpoint_rock_quality_correlation(
    poro: Sequence[float],
    perm: Sequence[float],
    endpoint_vals: Sequence[float],
    equation: str = "rqi_power",
    clamp: Tuple[float, float] = (0.01, 0.95),
) -> Dict[str, Any]:
    """Fit an empirical rock-quality correlation for ENDSCALE endpoints (Sor, Sorg, krw_max, krg_max).

    Supports `'rqi_power'` ($a \\cdot \\sqrt{k/\\phi}^{-b}$), `'semilog_k'` ($a - b \\log_{10} k$),
    and `'timur'` ($a \\cdot \\phi^b / k^c$).
    """
    from scipy.optimize import least_squares

    phi = np.asarray(poro, dtype=float)
    k = np.asarray(perm, dtype=float)
    y = np.asarray(endpoint_vals, dtype=float)
    mask = (
        np.isfinite(phi)
        & np.isfinite(k)
        & np.isfinite(y)
        & (phi > 1e-4)
        & (k > 1e-4)
        & (y > 0)
    )
    n = int(np.sum(mask))
    eq = (equation or "rqi_power").strip().lower()
    lo_c, hi_c = float(clamp[0]), float(clamp[1])

    if n < 2:
        mean_y = float(
            np.clip(
                np.nanmean(y[np.isfinite(y)]) if np.any(np.isfinite(y)) else 0.25,
                lo_c,
                hi_c,
            )
        )
        return {
            "equation": eq,
            "a": round(mean_y, 5),
            "b": 0.0,
            "c": 0.0 if eq == "timur" else None,
            "r2": 0.0,
            "rmse": 0.0,
            "count": n,
            "clamp": [lo_c, hi_c],
            "formula": f"{mean_y:.4f}",
        }

    phi_v, k_v, y_v = phi[mask], k[mask], y[mask]
    rqi_v = np.sqrt(k_v / phi_v)

    if eq == "semilog_k":
        lk = np.log10(k_v)
        res = least_squares(
            lambda p: np.clip(p[0] - p[1] * lk, lo_c, hi_c) - y_v,
            x0=[float(np.mean(y_v)), 0.05],
            bounds=([-2.0, -2.0], [3.0, 2.0]),
        )
        a_v, b_v, c_v = float(res.x[0]), float(res.x[1]), None
        pred = np.clip(a_v - b_v * lk, lo_c, hi_c)
        formula = f"{a_v:.4f} - {b_v:.4f} * log10(k)"
    elif eq == "timur":
        res = least_squares(
            lambda p: (
                np.clip(p[0] * np.power(phi_v, p[1]) / np.power(k_v, p[2]), lo_c, hi_c)
                - y_v
            ),
            x0=[float(np.mean(y_v)), 0.2, 0.1],
            bounds=([1e-4, -3.0, -2.0], [10.0, 3.0, 2.0]),
        )
        a_v, b_v, c_v = float(res.x[0]), float(res.x[1]), float(res.x[2])
        pred = np.clip(a_v * np.power(phi_v, b_v) / np.power(k_v, c_v), lo_c, hi_c)
        formula = f"{a_v:.4f} * phi^({b_v:.3f}) / k^({c_v:.3f})"
    else:
        eq = "rqi_power"
        res = least_squares(
            lambda p: np.clip(p[0] * np.power(rqi_v, -p[1]), lo_c, hi_c) - y_v,
            x0=[float(np.mean(y_v)), 0.15],
            bounds=([1e-4, -2.0], [10.0, 3.0]),
        )
        a_v, b_v, c_v = float(res.x[0]), float(res.x[1]), None
        pred = np.clip(a_v * np.power(rqi_v, -b_v), lo_c, hi_c)
        formula = f"{a_v:.4f} * sqrt(k/phi)^(-{b_v:.3f})"

    resid = y_v - pred
    rmse = float(np.sqrt(np.mean(resid**2)))
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y_v - np.mean(y_v)) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-12 else 1.0
    return {
        "equation": eq,
        "a": round(a_v, 5),
        "b": round(b_v, 5),
        "c": round(c_v, 5) if c_v is not None else None,
        "r2": round(r2, 4),
        "rmse": round(rmse, 5),
        "count": n,
        "clamp": [lo_c, hi_c],
        "formula": formula,
    }


def predict_endpoint_from_correlation(
    poro: Union[float, np.ndarray, Sequence[float]],
    perm: Union[float, np.ndarray, Sequence[float]],
    fit: Dict[str, Any],
) -> np.ndarray:
    """Evaluate a fitted ENDSCALE endpoint rock-quality correlation on well/grid porosity and perm."""
    phi = np.maximum(np.asarray(poro, dtype=float), 1e-4)
    k = np.maximum(np.asarray(perm, dtype=float), 1e-4)
    eq = str(fit.get("equation", "rqi_power")).strip().lower()
    a_v = float(fit.get("a", 0.25))
    b_v = float(fit.get("b", 0.0))
    c_v = float(fit.get("c") or 0.0)
    clamp = fit.get("clamp") or [0.01, 0.95]
    lo_c, hi_c = float(clamp[0]), float(clamp[1])
    if eq == "semilog_k":
        val = a_v - b_v * np.log10(k)
    elif eq == "timur":
        val = a_v * np.power(phi, b_v) / np.power(k, c_v)
    else:
        val = a_v * np.power(np.sqrt(k / phi), -b_v)
    return np.clip(val, lo_c, hi_c)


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
        krgr_at_sorg = float(krg[zero_og[0]]) if zero_og.size > 0 else float(krg[-1])
        ep.update(
            {
                "SGL": round(float(sg[0]), 4),
                "SGCR": round(sgcr, 4),
                "SGU": round(float(sg[-1]), 4),
                "SOGCR": round(sogcr, 4),
                "KRGR": round(krgr_at_sorg, 5),
                "KRG_MAX_SGU": round(float(krg[-1]), 5),
                "KROG_SG0": round(float(krog[0]), 5),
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
