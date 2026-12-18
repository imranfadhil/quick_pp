"""Special Core Analysis (SCAL) & Relative Permeability API services.

Endpoints for two-phase relative permeability evaluation (Corey, Brooks-Corey, LET),
experimental SCAL curve fitting, Eclipse/Intersect SWOF table generation,
laboratory-to-reservoir capillary pressure conversion, and core plug corrections.
"""

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from quick_pp.rock_physics.geomechanics import estimate_log_stress_profile
from quick_pp.scal import (
    brooks_corey_gas_oil_relperm,
    brooks_corey_relperm,
    carlson_scanning_curve,
    compute_welge_diagnostics,
    corey_gas_oil_relperm,
    corey_relperm,
    correct_core_data,
    craig_wettability_summary,
    evaluate_three_phase_grid,
    fit_endpoint_rock_quality_correlation,
    fit_grain_density_correlation,
    fit_grain_density_correlation_multivariate,
    fit_land_trapping,
    fit_relperm,
    fit_relperm_by_rock_type,
    gas_water_relperm,
    generate_scal_uncertainty_cases,
    generate_sgof_table,
    generate_swgf_tables,
    generate_swof_table,
    grain_density_from_correlation,
    grain_density_from_correlation_multivariate,
    killough_scanning_curve,
    land_trapped_saturation,
    let_gas_oil_relperm,
    let_relperm,
    pc_lab_to_reservoir,
)

router = APIRouter(prefix="/scal", tags=["SCAL"])


class RelPermEvalInput(BaseModel):
    fluid_system: str = Field(
        "water_oil",
        description="Fluid system: 'water_oil', 'gas_oil', or 'gas_water'",
    )
    model: str = Field(
        "let",
        description="Relative permeability formulation ('corey', 'brooks_corey', or 'let')",
    )
    sw: Optional[List[float]] = Field(
        default=None,
        description="Water saturation array (v/v) for water_oil or gas_water.",
    )
    sg: Optional[List[float]] = Field(
        default=None,
        description="Gas saturation array (v/v) for gas_oil.",
    )
    swirr: float = Field(
        0.15, ge=0.0, lt=1.0, description="Irreducible / connate water saturation"
    )
    swcr: Optional[float] = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        description="Optional critical water saturation (>= swirr)",
    )
    sor: float = Field(
        0.20, ge=0.0, lt=1.0, description="Residual hydrocarbon saturation"
    )
    sorw: Optional[float] = Field(
        default=None, description="Optional alias for residual oil saturation (sor)"
    )
    sgc: float = Field(0.05, ge=0.0, lt=1.0, description="Critical gas saturation")
    sorg: float = Field(
        0.15, ge=0.0, lt=1.0, description="Residual oil saturation to gas"
    )
    sgr: float = Field(
        0.20, ge=0.0, lt=1.0, description="Trapped/residual gas saturation to water"
    )
    krw_max: float = Field(
        0.30,
        gt=0.0,
        le=1.0,
        description="Endpoint water rel-perm at 1 - sor (or 1 - sgr)",
    )
    kro_max: float = Field(
        0.90, gt=0.0, le=1.0, description="Endpoint oil rel-perm at swirr"
    )
    krg_max: float = Field(
        0.85,
        gt=0.0,
        le=1.0,
        description="Endpoint gas rel-perm at 1 - swirr - sorg (or swirr)",
    )
    krog_max: float = Field(
        0.90, gt=0.0, le=1.0, description="Endpoint oil-in-gas rel-perm at Sg = 0"
    )
    nw: float = Field(3.0, gt=0.0, description="Corey water exponent")
    no: float = Field(2.5, gt=0.0, description="Corey oil-water exponent")
    ng: float = Field(2.5, gt=0.0, description="Corey gas exponent")
    nog: float = Field(2.5, gt=0.0, description="Corey oil-gas exponent")
    lam: float = Field(
        2.0, gt=0.0, description="Brooks-Corey pore size distribution index"
    )
    lw: float = Field(2.0, gt=0.0, description="LET water lower parameter L_w")
    ew: float = Field(1.5, gt=0.0, description="LET water elevation parameter E_w")
    tw: float = Field(2.0, gt=0.0, description="LET water top parameter T_w")
    lo: float = Field(2.0, gt=0.0, description="LET oil-water lower parameter L_o")
    eo: float = Field(1.5, gt=0.0, description="LET oil-water elevation parameter E_o")
    to: float = Field(2.0, gt=0.0, description="LET oil-water top parameter T_o")
    lg: float = Field(2.0, gt=0.0, description="LET gas lower parameter L_g")
    eg: float = Field(1.5, gt=0.0, description="LET gas elevation parameter E_g")
    tg: float = Field(2.0, gt=0.0, description="LET gas top parameter T_g")
    log: float = Field(2.0, gt=0.0, description="LET oil-gas lower parameter L_og")
    eog: float = Field(1.5, gt=0.0, description="LET oil-gas elevation parameter E_og")
    tog: float = Field(2.0, gt=0.0, description="LET oil-gas top parameter T_og")
    mu_w: float = Field(0.5, gt=0.0, description="Water viscosity (cP)")
    mu_o: float = Field(1.5, gt=0.0, description="Oil viscosity (cP)")
    mu_g: float = Field(0.02, gt=0.0, description="Gas viscosity (cP)")
    amott_index: Optional[float] = Field(
        default=None, description="Optional lab Amott-Harvey index"
    )
    usbm_index: Optional[float] = Field(
        default=None, description="Optional lab USBM index"
    )


class RelPermFitInput(BaseModel):
    fluid_system: str = Field(
        "water_oil", description="'water_oil', 'gas_oil', or 'gas_water'"
    )
    model: str = Field(
        "corey",
        description="Model to fit ('corey', 'let' or 'brooks_corey')",
    )
    objective: str = Field(
        "linear",
        description="Residual weighting ('linear', 'log', or 'hybrid')",
    )
    anchor_endpoints: bool = Field(
        False,
        description="Hold kr endpoints at measured extremes and fit only shape parameters",
    )
    fixed_krw_max: Optional[float] = Field(
        default=None, gt=0.0, le=1.0, description="Explicit fixed krw end point"
    )
    fixed_kro_max: Optional[float] = Field(
        default=None, gt=0.0, le=1.0, description="Explicit fixed kro end point"
    )
    fixed_krg_max: Optional[float] = Field(
        default=None, gt=0.0, le=1.0, description="Explicit fixed krg end point"
    )
    fixed_krog_max: Optional[float] = Field(
        default=None, gt=0.0, le=1.0, description="Explicit fixed krog end point"
    )
    sw: Optional[List[float]] = Field(
        default=None, description="Measured water saturation values (v/v)"
    )
    sg: Optional[List[float]] = Field(
        default=None, description="Measured gas saturation values (v/v) for gas_oil"
    )
    krw: Optional[List[Optional[float]]] = Field(
        default=None, description="Measured water relative permeability values"
    )
    kro: Optional[List[Optional[float]]] = Field(
        default=None, description="Measured oil relative permeability values"
    )
    krg: Optional[List[Optional[float]]] = Field(
        default=None, description="Measured gas relative permeability values"
    )
    krog: Optional[List[Optional[float]]] = Field(
        default=None, description="Measured oil-in-gas relative permeability values"
    )
    swirr: Optional[float] = Field(
        default=None, description="Optional fixed irreducible/connate water saturation"
    )
    sor: Optional[float] = Field(
        default=None, description="Optional fixed residual oil saturation"
    )
    sgc: Optional[float] = Field(
        default=None, description="Optional fixed critical gas saturation"
    )
    sorg: Optional[float] = Field(
        default=None, description="Optional fixed residual oil to gas saturation"
    )
    sgr: Optional[float] = Field(
        default=None, description="Optional fixed trapped gas saturation"
    )


class SWOFTableInput(BaseModel):
    n_points: int = Field(
        21, ge=5, le=200, description="Number of saturation table rows"
    )
    model: str = Field(
        "corey",
        description="Relative permeability model ('corey', 'brooks_corey', or 'let')",
    )
    swirr: float = Field(
        0.15, ge=0.0, lt=1.0, description="Irreducible water saturation"
    )
    swcr: Optional[float] = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        description="Optional critical water saturation (>= swirr)",
    )
    sor: float = Field(0.20, ge=0.0, lt=1.0, description="Residual oil saturation")
    krw_max: float = Field(0.30, gt=0.0, le=1.0, description="Endpoint krw at 1 - sor")
    kro_max: float = Field(0.90, gt=0.0, le=1.0, description="Endpoint kro at swirr")
    nw: float = Field(3.0, gt=0.0, description="Corey water exponent")
    no: float = Field(2.5, gt=0.0, description="Corey oil exponent")
    lam: float = Field(2.0, gt=0.0, description="Brooks-Corey lambda exponent")
    lw: float = Field(2.0, gt=0.0, description="LET water L_w")
    ew: float = Field(1.5, gt=0.0, description="LET water E_w")
    tw: float = Field(2.0, gt=0.0, description="LET water T_w")
    lo: float = Field(2.0, gt=0.0, description="LET oil L_o")
    eo: float = Field(1.5, gt=0.0, description="LET oil E_o")
    to: float = Field(2.0, gt=0.0, description="LET oil T_o")
    pc_entry: float = Field(1.5, ge=0.0, description="Capillary entry pressure (psi)")
    pc_exponent: float = Field(
        1.5, gt=0.0, description="Capillary pressure pore-throat exponent"
    )
    pc_max: float = Field(
        50.0, gt=0.0, description="Maximum capillary pressure at swirr (psi)"
    )
    allow_negative_pc: bool = Field(
        False, description="Allow negative forced-imbibition Pc (Skjaeveland)"
    )
    skjaeveland_params: Optional[Dict[str, float]] = Field(
        default=None,
        description="Optional Skjaeveland imbibition Pc parameters {cw, aw, co, ao}",
    )


class SGOFTableInput(BaseModel):
    n_points: int = Field(21, ge=5, le=200, description="Number of saturation rows")
    model: str = Field("corey", description="'corey', 'brooks_corey', or 'let'")
    swirr: float = Field(
        0.15, ge=0.0, lt=0.9, description="Connate water saturation Swc"
    )
    sgc: float = Field(0.05, ge=0.0, lt=0.9, description="Critical gas saturation")
    sorg: float = Field(
        0.15, ge=0.0, lt=0.9, description="Residual oil saturation to gas"
    )
    krg_max: float = Field(
        0.85, gt=0.0, le=1.0, description="Endpoint krg at 1 - Swc - Sorg"
    )
    krog_max: float = Field(0.90, gt=0.0, le=1.0, description="Endpoint krog at Sg = 0")
    krg_at_swc: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Optional krg endpoint at Sg = 1 - Swc",
    )
    ng: float = Field(2.5, gt=0.0)
    nog: float = Field(2.5, gt=0.0)
    lam: float = Field(2.0, gt=0.0)
    lg: float = Field(2.0, gt=0.0)
    eg: float = Field(1.5, gt=0.0)
    tg: float = Field(2.0, gt=0.0)
    log: float = Field(2.0, gt=0.0)
    eog: float = Field(1.5, gt=0.0)
    tog: float = Field(2.0, gt=0.0)
    pcog_entry: float = Field(
        0.5, ge=0.0, description="Gas-oil capillary entry pressure (psi)"
    )
    pcog_exponent: float = Field(1.5, gt=0.0)
    pcog_max: float = Field(35.0, gt=0.0)


class SWGFTableInput(BaseModel):
    n_points: int = Field(21, ge=5, le=200)
    model: str = Field("corey", description="'corey', 'brooks_corey', or 'let'")
    swirr: float = Field(0.15, ge=0.0, lt=0.9)
    swcr: Optional[float] = Field(default=None, ge=0.0, lt=0.9)
    sgr: float = Field(0.20, ge=0.0, lt=0.9, description="Trapped gas saturation")
    krw_max: float = Field(0.35, gt=0.0, le=1.0)
    krg_max: float = Field(0.85, gt=0.0, le=1.0)
    nw: float = Field(3.0, gt=0.0)
    ng: float = Field(2.5, gt=0.0)
    lam: float = Field(2.0, gt=0.0)
    lw: float = Field(2.0, gt=0.0)
    ew: float = Field(1.5, gt=0.0)
    tw: float = Field(2.0, gt=0.0)
    lg: float = Field(2.0, gt=0.0)
    eg: float = Field(1.5, gt=0.0)
    tg: float = Field(2.0, gt=0.0)
    pc_entry: float = Field(1.5, ge=0.0)
    pc_exponent: float = Field(1.5, gt=0.0)
    pc_max: float = Field(50.0, gt=0.0)


class ThreePhaseEvalInput(BaseModel):
    model: str = Field("stone1", description="'stone1', 'stone2', or 'baker'")
    n_grid: int = Field(21, ge=6, le=51)
    som: Optional[float] = Field(default=None, ge=0.0, lt=0.9)
    swof: SWOFTableInput = Field(default_factory=SWOFTableInput)
    sgof: SGOFTableInput = Field(default_factory=SGOFTableInput)


class ScalUncertaintyInput(BaseModel):
    fluid_system: str = Field("water_oil")
    rt_fit: Dict[str, Any] = Field(...)
    sample_endpoints: Optional[List[Dict[str, Any]]] = Field(default=None)
    delta_sat: float = Field(0.03, gt=0.0, le=0.2)
    delta_kr_frac: float = Field(0.15, gt=0.0, le=0.6)
    delta_exp: float = Field(0.4, ge=0.0, le=3.0)
    n_points: int = Field(31, ge=11, le=101)


class HysteresisEvalInput(BaseModel):
    s_init: Optional[List[float]] = Field(
        default=None, description="Measured initial non-wetting saturations"
    )
    s_trapped: Optional[List[float]] = Field(
        default=None, description="Measured trapped non-wetting saturations"
    )
    land_c: Optional[float] = Field(
        default=None, gt=0.0, description="Explicit Land C (calibrated if omitted)"
    )
    model: str = Field("killough", description="'killough' or 'carlson'")
    s_rev: float = Field(
        0.60,
        gt=0.0,
        le=1.0,
        description="Reversal saturation for scanning curve preview",
    )
    s_min: float = Field(0.05, ge=0.0, lt=1.0)
    s_max: float = Field(0.85, gt=0.0, le=1.0)
    kr_drain_max: float = Field(0.85, gt=0.0, le=1.0)
    kr_imb_max: float = Field(0.75, gt=0.0, le=1.0)
    n_drain: float = Field(2.5, gt=0.1)
    n_imb: float = Field(3.0, gt=0.1)


class EndpointCorrelationInput(BaseModel):
    poro: List[float] = Field(...)
    perm: List[float] = Field(...)
    endpoint_vals: List[float] = Field(...)
    equation: str = Field(
        "rqi_power", description="'rqi_power', 'semilog_k', or 'timur'"
    )
    clamp_min: float = Field(0.01, ge=0.0, lt=1.0)
    clamp_max: float = Field(0.95, gt=0.0, le=1.0)


class CoreCorrectionsInput(BaseModel):
    net_confining_stress: Optional[Union[float, str]] = Field(
        default=2500.0,
        description="Effective reservoir net confining stress (psi) or column name",
    )
    mean_pore_pressure: Optional[Union[float, str]] = Field(
        default=30.0,
        description="Mean flowing gas pressure (psi) for Klinkenberg correction or column name",
    )
    cbw: Optional[Union[bool, float, str]] = Field(
        default=None,
        description="Clay-bound water fraction, column name, or True to infer from PHIT - PHIE",
    )
    compaction_coeff: float = Field(
        4e-6, gt=0.0, description="Pore volume compaction coefficient (1/psi)"
    )
    perm_compaction_coeff: Optional[float] = Field(
        default=None,
        description="Permeability compaction coefficient (1/psi); defaults to 5 * compaction_coeff if omitted",
    )
    ambient_stress: float = Field(
        default=400.0, ge=0.0, description="Ambient laboratory confining stress (psi)"
    )
    compaction_method: str = Field(
        default="exponential",
        description="Overburden compaction model: 'exponential' or 'power_law'",
    )
    klinkenberg_method: str = Field(
        default="jones",
        description="Klinkenberg slippage correlation: 'jones' or 'heithaus'",
    )
    oven_dried: bool = Field(
        False, description="Whether core plugs were oven-dried prior to Dean-Stark"
    )
    replace_ori: bool = Field(
        False,
        description="Overwrite CPORE/CPERM in-place instead of preserving _AMB/_AIR columns",
    )
    data: List[Dict[str, Any]] = Field(..., description="Core/log records")


class StressProfileInput(BaseModel):
    md: List[Optional[float]] = Field(
        ..., description="Measured depth aligned with the log arrays"
    )
    tvd: List[Optional[float]] = Field(
        ..., description="Positive-down true vertical depth aligned with the log arrays"
    )
    rhob: List[Optional[float]] = Field(..., description="Bulk density [g/cm³]")
    dtc: Optional[List[Optional[float]]] = Field(
        default=None, description="Compressional sonic slowness"
    )
    dts: Optional[List[Optional[float]]] = Field(
        default=None, description="Shear sonic slowness; same units as DTC"
    )
    depth_unit: str = Field("m", description="'m' or 'ft', matching TVD")
    pore_pressure_gradient: float = Field(
        1.42, ge=0.0, description="Pore-pressure gradient [psi per selected depth unit]"
    )
    biot_coefficient: float = Field(1.0, ge=0.0, le=1.0)
    poisson_ratio: float = Field(
        0.25,
        ge=0.0,
        lt=0.5,
        description="Fallback Poisson's ratio when sonic data are invalid",
    )


class PcLabToReservoirInput(BaseModel):
    pc_lab: List[float] = Field(..., description="Laboratory capillary pressure (psi)")
    ift_lab: float = Field(
        72.0, gt=0.0, description="Laboratory interfacial tension (dynes/cm)"
    )
    theta_lab: float = Field(
        0.0, ge=0.0, le=180.0, description="Laboratory contact angle (deg)"
    )
    ift_res: float = Field(
        30.0, gt=0.0, description="Reservoir interfacial tension (dynes/cm)"
    )
    theta_res: float = Field(
        30.0, ge=0.0, le=180.0, description="Reservoir contact angle (deg)"
    )
    phi_amb: Optional[Union[float, List[float]]] = Field(
        default=None,
        description="Optional ambient porosity (v/v) for Leverett-J stress correction",
    )
    phi_res: Optional[Union[float, List[float]]] = Field(
        default=None,
        description="Optional reservoir porosity (v/v) for Leverett-J stress correction",
    )
    k_amb: Optional[Union[float, List[float]]] = Field(
        default=None,
        description="Optional ambient permeability (mD) for Leverett-J stress correction",
    )
    k_res: Optional[Union[float, List[float]]] = Field(
        default=None,
        description="Optional reservoir permeability (mD) for Leverett-J stress correction",
    )


@router.post(
    "/relperm",
    summary="Evaluate Two-Phase Relative Permeability Curves (Water-Oil, Gas-Oil, Gas-Water)",
    operation_id="evaluate_scal_relperm",
)
async def evaluate_relperm_endpoint(inputs: RelPermEvalInput):
    """Compute relative permeability, fractional flow, Welge tangent, and Craig wettability diagnostics."""
    try:
        fs = (inputs.fluid_system or "water_oil").strip().lower()
        m = inputs.model.strip().lower().replace("-", "_")
        if m in ("bc", "brookscorey"):
            m = "brooks_corey"

        if fs == "gas_oil":
            sg_max_mob = max(1.0 - inputs.swirr - inputs.sorg, inputs.sgc + 0.05)
            sg_arr = (
                np.asarray(inputs.sg, dtype=float)
                if inputs.sg is not None
                else np.unique(
                    np.concatenate(
                        [
                            [0.0],
                            np.linspace(inputs.sgc, sg_max_mob, 25),
                            [max(1.0 - inputs.swirr, sg_max_mob)],
                        ]
                    )
                )
            )
            if m == "corey":
                res = corey_gas_oil_relperm(
                    sg_arr,
                    swirr=inputs.swirr,
                    sgc=inputs.sgc,
                    sorg=inputs.sorg,
                    krg_max=inputs.krg_max,
                    krog_max=inputs.krog_max,
                    ng=inputs.ng,
                    nog=inputs.nog,
                    mu_g=inputs.mu_g,
                    mu_o=inputs.mu_o,
                )
            elif m == "brooks_corey":
                res = brooks_corey_gas_oil_relperm(
                    sg_arr,
                    swirr=inputs.swirr,
                    sgc=inputs.sgc,
                    sorg=inputs.sorg,
                    krg_max=inputs.krg_max,
                    krog_max=inputs.krog_max,
                    lam=inputs.lam,
                    mu_g=inputs.mu_g,
                    mu_o=inputs.mu_o,
                )
            elif m == "let":
                res = let_gas_oil_relperm(
                    sg_arr,
                    swirr=inputs.swirr,
                    sgc=inputs.sgc,
                    sorg=inputs.sorg,
                    krg_max=inputs.krg_max,
                    krog_max=inputs.krog_max,
                    lg=inputs.lg,
                    eg=inputs.eg,
                    tg=inputs.tg,
                    log=inputs.log,
                    eog=inputs.eog,
                    tog=inputs.tog,
                    mu_g=inputs.mu_g,
                    mu_o=inputs.mu_o,
                )
            else:
                raise ValueError(
                    f"Unsupported model '{inputs.model}'. Choose 'corey', 'brooks_corey', or 'let'."
                )
            welge = compute_welge_diagnostics(
                res["sg"],
                res["krg"],
                res["krog"],
                mu_disp=inputs.mu_g,
                mu_displaced=inputs.mu_o,
                sat_init=0.0,
            )
            df_out = pd.DataFrame(
                {
                    "sg": np.asarray(res["sg"], dtype=float),
                    "sl": np.asarray(res["sl"], dtype=float),
                    "sgn": np.asarray(res["sgn"], dtype=float),
                    "krg": np.asarray(res["krg"], dtype=float),
                    "krog": np.asarray(res["krog"], dtype=float),
                    "fg": np.asarray(res["fg"], dtype=float),
                }
            )
            return {
                "fluid_system": "gas_oil",
                "model": m,
                "data": df_out.replace({np.nan: None}).to_dict(orient="records"),
                "welge": welge,
                "craig": None,
            }

        if fs == "gas_water":
            sw_arr = (
                np.asarray(inputs.sw, dtype=float)
                if inputs.sw is not None
                else np.linspace(
                    inputs.swirr, max(1.0 - inputs.sgr, inputs.swirr + 0.05), 25
                )
            )
            res = gas_water_relperm(
                sw_arr,
                model=m,
                swirr=inputs.swirr,
                sgr=inputs.sgr,
                swcr=inputs.swcr,
                krw_max=inputs.krw_max,
                krg_max=inputs.krg_max,
                nw=inputs.nw,
                ng=inputs.ng,
                lam=inputs.lam,
                lw=inputs.lw,
                ew=inputs.ew,
                tw=inputs.tw,
                lg=inputs.lg,
                eg=inputs.eg,
                tg=inputs.tg,
                mu_w=inputs.mu_w,
                mu_g=inputs.mu_g,
            )
            welge = compute_welge_diagnostics(
                res["sw"],
                res["krw"],
                res["krg"],
                mu_disp=inputs.mu_w,
                mu_displaced=inputs.mu_g,
                sat_init=inputs.swirr,
            )
            df_out = pd.DataFrame(
                {
                    "sw": np.asarray(res["sw"], dtype=float),
                    "sg": np.asarray(res["sg"], dtype=float),
                    "swn": np.asarray(res["swn"], dtype=float),
                    "krw": np.asarray(res["krw"], dtype=float),
                    "krg": np.asarray(res["krg"], dtype=float),
                    "fw": np.asarray(res["fw"], dtype=float),
                    "fg": np.asarray(res["fg"], dtype=float),
                }
            )
            return {
                "fluid_system": "gas_water",
                "model": m,
                "data": df_out.replace({np.nan: None}).to_dict(orient="records"),
                "welge": welge,
                "craig": None,
            }

        # Default: water_oil
        sor_val = inputs.sorw if inputs.sorw is not None else inputs.sor
        if inputs.sw is not None:
            sw_arr = np.asarray(inputs.sw, dtype=float)
        else:
            sw_arr = np.linspace(
                inputs.swirr, max(1.0 - sor_val, inputs.swirr + 0.05), 25
            )
            if inputs.swcr is not None and inputs.swcr > inputs.swirr:
                sw_arr = np.unique(np.append(sw_arr, inputs.swcr))

        if m == "corey":
            res = corey_relperm(
                sw_arr,
                swirr=inputs.swirr,
                sor=sor_val,
                krw_max=inputs.krw_max,
                kro_max=inputs.kro_max,
                nw=inputs.nw,
                no=inputs.no,
                mu_w=inputs.mu_w,
                mu_o=inputs.mu_o,
                swcr=inputs.swcr,
            )
        elif m == "brooks_corey":
            res = brooks_corey_relperm(
                sw_arr,
                swirr=inputs.swirr,
                sor=sor_val,
                krw_max=inputs.krw_max,
                kro_max=inputs.kro_max,
                lam=inputs.lam,
                mu_w=inputs.mu_w,
                mu_o=inputs.mu_o,
                swcr=inputs.swcr,
            )
        elif m == "let":
            res = let_relperm(
                sw_arr,
                swirr=inputs.swirr,
                sor=sor_val,
                krw_max=inputs.krw_max,
                kro_max=inputs.kro_max,
                lw=inputs.lw,
                ew=inputs.ew,
                tw=inputs.tw,
                lo=inputs.lo,
                eo=inputs.eo,
                to=inputs.to,
                mu_w=inputs.mu_w,
                mu_o=inputs.mu_o,
                swcr=inputs.swcr,
            )
        else:
            raise ValueError(
                f"Unsupported model '{inputs.model}'. Choose 'corey', 'brooks_corey', or 'let'."
            )

        welge = compute_welge_diagnostics(
            res["sw"],
            res["krw"],
            res["kro"],
            mu_disp=inputs.mu_w,
            mu_displaced=inputs.mu_o,
            sat_init=inputs.swirr,
        )
        craig = craig_wettability_summary(
            sw_cross=welge.get("sat_crossover"),
            krw_at_sor=inputs.krw_max,
            swirr=inputs.swirr,
            amott_index=inputs.amott_index,
            usbm_index=inputs.usbm_index,
        )
        df_out = pd.DataFrame(
            {
                "sw": np.asarray(res["sw"], dtype=float),
                "swn": np.asarray(res["swn"], dtype=float),
                "krw": np.asarray(res["krw"], dtype=float),
                "kro": np.asarray(res["kro"], dtype=float),
                "fw": np.asarray(res["fw"], dtype=float),
            }
        )
        return {
            "fluid_system": "water_oil",
            "model": m,
            "data": df_out.replace({np.nan: None}).to_dict(orient="records"),
            "welge": welge,
            "craig": craig,
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error evaluating relative permeability: {e}"
        ) from e


@router.post(
    "/fit_relperm",
    summary="Fit Corey, Brooks-Corey, or LET Relative Permeability Model to SCAL Data",
    operation_id="fit_scal_relperm",
)
async def fit_relperm_endpoint(inputs: RelPermFitInput):
    """Calibrate two-phase relative permeability parameters to experimental SCAL plug data."""
    try:
        res = fit_relperm(
            sw=inputs.sw if inputs.sw is not None else (inputs.sg or []),
            krw=inputs.krw,
            kro=inputs.kro,
            model=inputs.model,
            swirr=inputs.swirr,
            sor=inputs.sor,
            anchor_endpoints=inputs.anchor_endpoints,
            fixed_krw_max=inputs.fixed_krw_max,
            fixed_kro_max=inputs.fixed_kro_max,
            fluid_system=inputs.fluid_system,
            objective=inputs.objective,
            sg=inputs.sg,
            krg=inputs.krg,
            krog=inputs.krog,
            sgc=inputs.sgc,
            sorg=inputs.sorg,
            sgr=inputs.sgr,
            fixed_krg_max=inputs.fixed_krg_max,
            fixed_krog_max=inputs.fixed_krog_max,
        )
        return res
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error fitting relative permeability: {e}"
        ) from e


class RelPermSampleInput(BaseModel):
    rt: Union[int, str] = Field("all", description="Rock type key the test belongs to")
    label: Optional[str] = Field(
        None, description="Test label, e.g. 'WELL · PLUG · imbibition'"
    )
    sw: Optional[List[float]] = Field(
        default=None, description="Water saturation (v/v)"
    )
    sg: Optional[List[float]] = Field(
        default=None, description="Gas saturation (v/v) for gas_oil"
    )
    krw: Optional[List[Optional[float]]] = Field(
        default=None, description="krw aligned with sw (null where not measured)"
    )
    kro: Optional[List[Optional[float]]] = Field(
        default=None, description="kro aligned with sw (null where not measured)"
    )
    krg: Optional[List[Optional[float]]] = Field(
        default=None, description="krg aligned with sg/sw (null where not measured)"
    )
    krog: Optional[List[Optional[float]]] = Field(
        default=None, description="krog aligned with sg (null where not measured)"
    )
    swc_test: Optional[float] = Field(
        default=None, description="Connate Sw during gas-oil test"
    )
    base_perm_md: Optional[float] = Field(default=None)
    k_abs_md: Optional[float] = Field(default=None)
    base_perm_type: Optional[str] = Field(default=None)
    method: Optional[str] = Field(default=None)
    mu_w_cp: Optional[float] = Field(default=None)
    mu_o_cp: Optional[float] = Field(default=None)
    net_stress_psi: Optional[float] = Field(default=None)


class RelPermByRockTypeInput(BaseModel):
    fluid_system: str = Field(
        "water_oil", description="'water_oil', 'gas_oil', or 'gas_water'"
    )
    model: str = Field("corey", description="'corey', 'let' or 'brooks_corey'")
    objective: str = Field("linear", description="'linear', 'log', or 'hybrid'")
    min_points: int = Field(
        3, ge=2, le=50, description="Minimum points for a test to be used"
    )
    endpoint_stat: str = Field(
        "mean", description="'mean' or 'median' of the tests' end points"
    )
    rebase_to_kabs: bool = Field(
        False,
        description="Rebase lab kr to k_abs using base_perm_md / k_abs_md when available",
    )
    reservoir_ncs_psi: Optional[float] = Field(default=None)
    samples: List[RelPermSampleInput] = Field(..., min_length=1)


@router.post(
    "/fit_relperm_by_rt",
    summary="Fit one rel-perm parameter set per rock type from several measured tests",
    operation_id="fit_scal_relperm_by_rock_type",
)
async def fit_relperm_by_rt_endpoint(inputs: RelPermByRockTypeInput):
    """Normalise each test by its own end points, pool per rock type, fit the shape, and average the end points."""
    try:
        for s in inputs.samples:
            sat_arr = (
                s.sg
                if (inputs.fluid_system == "gas_oil" and s.sg is not None)
                else (s.sw or [])
            )
            for name, arr in (
                ("krw", s.krw),
                ("kro", s.kro),
                ("krg", s.krg),
                ("krog", s.krog),
            ):
                if arr is not None and len(arr) != len(sat_arr):
                    raise ValueError(
                        f"{name} length ({len(arr)}) does not match saturation length ({len(sat_arr)}) for '{s.label}'."
                    )
        return fit_relperm_by_rock_type(
            samples=[s.model_dump() for s in inputs.samples],
            model=inputs.model,
            min_points=inputs.min_points,
            endpoint_stat=inputs.endpoint_stat,
            fluid_system=inputs.fluid_system,
            objective=inputs.objective,
            rebase_to_kabs=inputs.rebase_to_kabs,
            reservoir_ncs_psi=inputs.reservoir_ncs_psi,
        )
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Error fitting relative permeability by rock type: {e}",
        ) from e


@router.post(
    "/swof",
    summary="Generate Eclipse / Intersect SWOF Saturation Table",
    operation_id="generate_scal_swof_table",
)
async def generate_swof_endpoint(inputs: SWOFTableInput):
    """Generate a two-phase water-oil relative permeability & capillary pressure SWOF table."""
    try:
        res = generate_swof_table(
            n_points=inputs.n_points,
            model=inputs.model,
            swirr=inputs.swirr,
            swcr=inputs.swcr,
            sor=inputs.sor,
            krw_max=inputs.krw_max,
            kro_max=inputs.kro_max,
            nw=inputs.nw,
            no=inputs.no,
            lam=inputs.lam,
            lw=inputs.lw,
            ew=inputs.ew,
            tw=inputs.tw,
            lo=inputs.lo,
            eo=inputs.eo,
            to=inputs.to,
            pc_entry=inputs.pc_entry,
            pc_exponent=inputs.pc_exponent,
            pc_max=inputs.pc_max,
            allow_negative_pc=inputs.allow_negative_pc,
            skjaeveland_params=inputs.skjaeveland_params,
        )
        return {
            "table": res["table"].replace({np.nan: None}).to_dict(orient="records"),
            "swof_keyword": res["swof_keyword"],
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error generating SWOF table: {e}"
        ) from e


@router.post(
    "/sgof",
    summary="Generate Eclipse / Intersect SGOF Saturation Table",
    operation_id="generate_scal_sgof_table",
)
async def generate_sgof_endpoint(inputs: SGOFTableInput):
    """Generate a two-phase gas-oil relative permeability & capillary pressure SGOF table."""
    try:
        res = generate_sgof_table(
            n_points=inputs.n_points,
            model=inputs.model,
            swirr=inputs.swirr,
            sgc=inputs.sgc,
            sorg=inputs.sorg,
            krg_max=inputs.krg_max,
            krog_max=inputs.krog_max,
            krg_at_swc=inputs.krg_at_swc,
            ng=inputs.ng,
            nog=inputs.nog,
            lam=inputs.lam,
            lg=inputs.lg,
            eg=inputs.eg,
            tg=inputs.tg,
            log=inputs.log,
            eog=inputs.eog,
            tog=inputs.tog,
            pcog_entry=inputs.pcog_entry,
            pcog_exponent=inputs.pcog_exponent,
            pcog_max=inputs.pcog_max,
        )
        return {
            "table": res["table"].replace({np.nan: None}).to_dict(orient="records"),
            "sgof_keyword": res["sgof_keyword"],
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error generating SGOF table: {e}"
        ) from e


@router.post(
    "/swgf",
    summary="Generate Two-Phase Gas-Water SWFN / SGFN Simulator Tables",
    operation_id="generate_scal_swgf_tables",
)
async def generate_swgf_endpoint(inputs: SWGFTableInput):
    """Generate coupled SWFN + SGFN tables for dry-gas / gas-water reservoirs."""
    try:
        res = generate_swgf_tables(
            n_points=inputs.n_points,
            model=inputs.model,
            swirr=inputs.swirr,
            swcr=inputs.swcr,
            sgr=inputs.sgr,
            krw_max=inputs.krw_max,
            krg_max=inputs.krg_max,
            nw=inputs.nw,
            ng=inputs.ng,
            lam=inputs.lam,
            lw=inputs.lw,
            ew=inputs.ew,
            tw=inputs.tw,
            lg=inputs.lg,
            eg=inputs.eg,
            tg=inputs.tg,
            pc_entry=inputs.pc_entry,
            pc_exponent=inputs.pc_exponent,
            pc_max=inputs.pc_max,
        )
        return {
            "swfn": res["swfn"].replace({np.nan: None}).to_dict(orient="records"),
            "sgfn": res["sgfn"].replace({np.nan: None}).to_dict(orient="records"),
            "swgf_keyword": res["swgf_keyword"],
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error generating gas-water tables: {e}"
        ) from e


@router.post(
    "/three_phase",
    summary="Evaluate 3-Phase Oil Relative Permeability Grid (Stone I, Stone II, Baker)",
    operation_id="evaluate_scal_three_phase",
)
async def evaluate_three_phase_endpoint(inputs: ThreePhaseEvalInput):
    """Evaluate 3-phase kro(Sw, Sg) over the ternary simplex and verify KROW(Swc) == KROG(0)."""
    try:
        swof_df = generate_swof_table(
            n_points=inputs.swof.n_points,
            model=inputs.swof.model,
            swirr=inputs.swof.swirr,
            swcr=inputs.swof.swcr,
            sor=inputs.swof.sor,
            krw_max=inputs.swof.krw_max,
            kro_max=inputs.swof.kro_max,
            nw=inputs.swof.nw,
            no=inputs.swof.no,
            lam=inputs.swof.lam,
            lw=inputs.swof.lw,
            ew=inputs.swof.ew,
            tw=inputs.swof.tw,
            lo=inputs.swof.lo,
            eo=inputs.swof.eo,
            to=inputs.swof.to,
            drainage_to_sw1=True,
        )["table"]
        sgof_df = generate_sgof_table(
            n_points=inputs.sgof.n_points,
            model=inputs.sgof.model,
            swirr=inputs.sgof.swirr,
            sgc=inputs.sgof.sgc,
            sorg=inputs.sgof.sorg,
            krg_max=inputs.sgof.krg_max,
            krog_max=inputs.sgof.krog_max,
            ng=inputs.sgof.ng,
            nog=inputs.sgof.nog,
            lam=inputs.sgof.lam,
            lg=inputs.sgof.lg,
            eg=inputs.sgof.eg,
            tg=inputs.sgof.tg,
            log=inputs.sgof.log,
            eog=inputs.sgof.eog,
            tog=inputs.sgof.tog,
        )["table"]
        return evaluate_three_phase_grid(
            swof_df=swof_df,
            sgof_df=sgof_df,
            model=inputs.model,
            n_grid=inputs.n_grid,
            som=inputs.som,
        )
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error evaluating 3-phase rel-perm: {e}"
        ) from e


@router.post(
    "/uncertainty",
    summary="Generate Low (P10) / Base (P50) / High (P90) SCAL Uncertainty Envelopes",
    operation_id="evaluate_scal_uncertainty",
)
async def evaluate_scal_uncertainty_endpoint(inputs: ScalUncertaintyInput):
    """Compute Low/Base/High SCAL parameter cases and curve envelopes."""
    try:
        cases = generate_scal_uncertainty_cases(
            rt_fit=inputs.rt_fit,
            sample_endpoints=inputs.sample_endpoints,
            fluid_system=inputs.fluid_system,
            delta_sat=inputs.delta_sat,
            delta_kr_frac=inputs.delta_kr_frac,
            delta_exp=inputs.delta_exp,
        )
        fs = cases["fluid_system"]
        envelopes: Dict[str, Any] = {}
        for case_name in ("pessimistic", "base", "optimistic"):
            p = cases[case_name]
            m = str(p.get("model", "corey")).strip().lower()
            if fs == "gas_oil":
                sg_grid = np.linspace(
                    0.0, max(1.0 - float(p.get("swirr", 0.15)), 0.1), inputs.n_points
                )
                if m == "let":
                    ev = let_gas_oil_relperm(
                        sg_grid,
                        swirr=float(p.get("swirr", 0.15)),
                        sgc=float(p.get("sgc", 0.05)),
                        sorg=float(p.get("sorg", 0.15)),
                        krg_max=float(p.get("krg_max", 0.85)),
                        krog_max=float(p.get("krog_max", 0.90)),
                        lg=float(p.get("lg", 2.0)),
                        eg=float(p.get("eg", 1.5)),
                        tg=float(p.get("tg", 2.0)),
                        log=float(p.get("log", 2.0)),
                        eog=float(p.get("eog", 1.5)),
                        tog=float(p.get("tog", 2.0)),
                    )
                elif m == "brooks_corey":
                    ev = brooks_corey_gas_oil_relperm(
                        sg_grid,
                        swirr=float(p.get("swirr", 0.15)),
                        sgc=float(p.get("sgc", 0.05)),
                        sorg=float(p.get("sorg", 0.15)),
                        krg_max=float(p.get("krg_max", 0.85)),
                        krog_max=float(p.get("krog_max", 0.90)),
                        lam=float(p.get("lam", 2.0)),
                    )
                else:
                    ev = corey_gas_oil_relperm(
                        sg_grid,
                        swirr=float(p.get("swirr", 0.15)),
                        sgc=float(p.get("sgc", 0.05)),
                        sorg=float(p.get("sorg", 0.15)),
                        krg_max=float(p.get("krg_max", 0.85)),
                        krog_max=float(p.get("krog_max", 0.90)),
                        ng=float(p.get("ng", 2.5)),
                        nog=float(p.get("nog", 2.5)),
                    )
                envelopes[case_name] = {
                    "sg": [round(float(v), 4) for v in ev["sg"]],
                    "krg": [round(float(v), 5) for v in ev["krg"]],
                    "krog": [round(float(v), 5) for v in ev["krog"]],
                }
            elif fs == "gas_water":
                sw_grid = np.linspace(float(p.get("swirr", 0.15)), 1.0, inputs.n_points)
                ev = gas_water_relperm(
                    sw_grid,
                    model=m,
                    swirr=float(p.get("swirr", 0.15)),
                    sgr=float(p.get("sgr", 0.20)),
                    krw_max=float(p.get("krw_max", 0.35)),
                    krg_max=float(p.get("krg_max", 0.85)),
                    nw=float(p.get("nw", 3.0)),
                    ng=float(p.get("ng", 2.5)),
                    lam=float(p.get("lam", 2.0)),
                    lw=float(p.get("lw", 2.0)),
                    ew=float(p.get("ew", 1.5)),
                    tw=float(p.get("tw", 2.0)),
                    lg=float(p.get("lg", 2.0)),
                    eg=float(p.get("eg", 1.5)),
                    tg=float(p.get("tg", 2.0)),
                )
                envelopes[case_name] = {
                    "sw": [round(float(v), 4) for v in ev["sw"]],
                    "krw": [round(float(v), 5) for v in ev["krw"]],
                    "krg": [round(float(v), 5) for v in ev["krg"]],
                }
            else:
                sw_grid = np.linspace(float(p.get("swirr", 0.15)), 1.0, inputs.n_points)
                if m == "let":
                    ev = let_relperm(
                        sw_grid,
                        swirr=float(p.get("swirr", 0.15)),
                        sor=float(p.get("sor", 0.20)),
                        krw_max=float(p.get("krw_max", 0.30)),
                        kro_max=float(p.get("kro_max", 0.90)),
                        lw=float(p.get("lw", 2.0)),
                        ew=float(p.get("ew", 1.5)),
                        tw=float(p.get("tw", 2.0)),
                        lo=float(p.get("lo", 2.0)),
                        eo=float(p.get("eo", 1.5)),
                        to=float(p.get("to", 2.0)),
                    )
                elif m == "brooks_corey":
                    ev = brooks_corey_relperm(
                        sw_grid,
                        swirr=float(p.get("swirr", 0.15)),
                        sor=float(p.get("sor", 0.20)),
                        krw_max=float(p.get("krw_max", 0.30)),
                        kro_max=float(p.get("kro_max", 0.90)),
                        lam=float(p.get("lam", 2.0)),
                    )
                else:
                    ev = corey_relperm(
                        sw_grid,
                        swirr=float(p.get("swirr", 0.15)),
                        sor=float(p.get("sor", 0.20)),
                        krw_max=float(p.get("krw_max", 0.30)),
                        kro_max=float(p.get("kro_max", 0.90)),
                        nw=float(p.get("nw", 3.0)),
                        no=float(p.get("no", 2.5)),
                    )
                envelopes[case_name] = {
                    "sw": [round(float(v), 4) for v in ev["sw"]],
                    "krw": [round(float(v), 5) for v in ev["krw"]],
                    "kro": [round(float(v), 5) for v in ev["kro"]],
                }
        return {**cases, "envelopes": envelopes}
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error generating SCAL uncertainty cases: {e}"
        ) from e


@router.post(
    "/hysteresis",
    summary="Calibrate Land Trapping & Evaluate Killough / Carlson Scanning Curves",
    operation_id="evaluate_scal_hysteresis",
)
async def evaluate_scal_hysteresis_endpoint(inputs: HysteresisEvalInput):
    """Calibrate Land's C and evaluate drainage, imbibition, and scanning curves."""
    try:
        if inputs.s_init and inputs.s_trapped:
            land = fit_land_trapping(inputs.s_init, inputs.s_trapped)
            c_val = (
                float(inputs.land_c)
                if inputs.land_c is not None
                else float(land["land_c"])
            )
        else:
            c_val = float(inputs.land_c) if inputs.land_c is not None else 1.5
            land = {
                "land_c": round(c_val, 4),
                "sgt_max": round(1.0 / (1.0 + c_val), 4),
                "r2": 0.0,
                "rmse": 0.0,
                "count": 0,
                "source": "USER_CONFIGURED"
                if inputs.land_c is not None
                else "DEFAULT_FALLBACK",
            }
        s_rev = float(np.clip(inputs.s_rev, inputs.s_min + 0.05, inputs.s_max))
        s_trapped = float(land_trapped_saturation(s_rev, c_val))
        s_trapped_max = float(land_trapped_saturation(inputs.s_max, c_val))
        s_grid = np.linspace(0.0, inputs.s_max, 41)

        def _drain(s):
            sn = np.clip(
                (s - inputs.s_min) / max(inputs.s_max - inputs.s_min, 1e-6), 0.0, 1.0
            )
            return inputs.kr_drain_max * np.power(sn, inputs.n_drain)

        def _imb(s):
            sn = np.clip(
                (s - s_trapped_max) / max(inputs.s_max - s_trapped_max, 1e-6), 0.0, 1.0
            )
            return inputs.kr_imb_max * np.power(sn, inputs.n_imb)

        kr_d = _drain(s_grid)
        kr_i = _imb(s_grid)
        s_scan = np.linspace(s_trapped, s_rev, 25)
        if inputs.model.strip().lower() == "carlson":
            kr_scan = carlson_scanning_curve(s_scan, s_rev, s_trapped, _drain)
        else:
            kr_scan = killough_scanning_curve(
                s_scan,
                s_rev,
                s_trapped,
                _drain,
                _imb,
                s_max=inputs.s_max,
                s_trapped_max=s_trapped_max,
            )

        si_curve = np.linspace(0.0, inputs.s_max, 25)
        st_curve = np.asarray(land_trapped_saturation(si_curve, c_val), dtype=float)
        return {
            "land": land,
            "model": inputs.model.strip().lower(),
            "s_rev": round(s_rev, 4),
            "s_trapped": round(s_trapped, 4),
            "s_trapped_max": round(s_trapped_max, 4),
            "s": [round(float(v), 4) for v in s_grid],
            "kr_drainage": [round(float(v), 5) for v in kr_d],
            "kr_imbibition": [round(float(v), 5) for v in kr_i],
            "s_scan": [round(float(v), 4) for v in s_scan],
            "kr_scan": [round(float(v), 5) for v in kr_scan],
            "land_curve_si": [round(float(v), 4) for v in si_curve],
            "land_curve_st": [round(float(v), 4) for v in st_curve],
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error evaluating SCAL hysteresis: {e}"
        ) from e


@router.post(
    "/endpoint_correlation",
    summary="Fit Rock-Quality Correlation for ENDSCALE Endpoints (Sor, Sorg, krw_max, krg_max)",
    operation_id="fit_scal_endpoint_correlation",
)
async def fit_endpoint_correlation_endpoint(inputs: EndpointCorrelationInput):
    """Fit an empirical porosity/permeability correlation for dynamic ENDSCALE endpoints."""
    try:
        return fit_endpoint_rock_quality_correlation(
            poro=inputs.poro,
            perm=inputs.perm,
            endpoint_vals=inputs.endpoint_vals,
            equation=inputs.equation,
            clamp=(inputs.clamp_min, inputs.clamp_max),
        )
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error fitting endpoint correlation: {e}"
        ) from e


@router.post(
    "/stress_profile",
    summary="Estimate a Log-Based Effective Confining Stress Profile",
    operation_id="estimate_scal_stress_profile",
)
async def estimate_stress_profile_endpoint(inputs: StressProfileInput):
    """Estimate vertical, pore, and equivalent effective confining stress from logs."""
    try:
        if not (len(inputs.md) == len(inputs.tvd) == len(inputs.rhob)):
            raise ValueError("md, tvd, and rhob must have matching lengths.")
        if (inputs.dtc is None) != (inputs.dts is None):
            raise ValueError("Provide both DTC and DTS for dynamic Poisson's ratio.")
        if inputs.dtc is not None and (
            len(inputs.dtc) != len(inputs.md) or len(inputs.dts or []) != len(inputs.md)
        ):
            raise ValueError(
                "DTC and DTS must match the lengths of the other log arrays."
            )

        def to_array(values):
            if values is None:
                return None
            return np.asarray(
                [np.nan if value is None else value for value in values], dtype=float
            )

        result = estimate_log_stress_profile(
            md=to_array(inputs.md),
            tvd=to_array(inputs.tvd),
            rhob=to_array(inputs.rhob),
            dtc=to_array(inputs.dtc),
            dts=to_array(inputs.dts),
            depth_unit=inputs.depth_unit.strip().lower(),
            pore_pressure_gradient=inputs.pore_pressure_gradient,
            biot_coefficient=inputs.biot_coefficient,
            poisson_ratio=inputs.poisson_ratio,
        )
        rows = [
            {
                "DEPTH": float(md) if np.isfinite(md) else None,
                "SV_EST": float(sv) if np.isfinite(sv) else None,
                "PP_EST": float(pp) if np.isfinite(pp) else None,
                "NU_DYN": float(nu) if np.isfinite(nu) else None,
                "NCS_EST": float(ncs) if np.isfinite(ncs) else None,
            }
            for md, sv, pp, nu, ncs in zip(
                result["md"],
                result["sv_psi"],
                result["pp_psi"],
                result["nu"],
                result["ncs_equivalent_psi"],
                strict=False,
            )
        ]
        return {"data": rows}
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error estimating log-based stress profile: {e}"
        ) from e


@router.post(
    "/core_corrections",
    summary="Apply Overburden, Klinkenberg, and Clay-Bound Water Corrections to Core Data",
    operation_id="apply_scal_core_corrections",
)
async def apply_core_corrections_endpoint(inputs: CoreCorrectionsInput):
    """Correct ambient laboratory core plug porosity, permeability, and saturation to reservoir conditions."""
    try:
        df = pd.DataFrame(inputs.data)
        eff_perm_coeff = (
            inputs.perm_compaction_coeff
            if inputs.perm_compaction_coeff is not None
            else (
                float(inputs.compaction_coeff) * 5.0
                if inputs.compaction_coeff
                else 2.0e-5
            )
        )
        corr_df = correct_core_data(
            df,
            net_confining_stress=inputs.net_confining_stress,
            ambient_stress=inputs.ambient_stress,
            mean_pore_pressure=inputs.mean_pore_pressure,
            cbw=inputs.cbw,
            compaction_coeff=inputs.compaction_coeff,
            perm_compaction_coeff=eff_perm_coeff,
            compaction_method=inputs.compaction_method,
            klinkenberg_method=inputs.klinkenberg_method,
            oven_dried=inputs.oven_dried,
            replace_ori=inputs.replace_ori,
        )
        return {"data": corr_df.replace({np.nan: None}).to_dict(orient="records")}
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error applying core corrections: {e}"
        ) from e


class GrainDensityCorrelationInput(BaseModel):
    driver_col: str = Field(
        default="CGR",
        description=(
            "Driver log column to regress grain density against. Preference order falls back "
            "automatically: the given column, else CGR, SGR, GR, GAMMA."
        ),
    )
    grain_density_col: str = Field(
        default="CGD",
        description=(
            "Core grain density column (g/cc). Falls back automatically to GRDEN, RHOG, "
            "RHOMAA, CGD if the given column is absent."
        ),
    )
    rho_ma_clean: Optional[float] = Field(
        default=None,
        description="Clean-sand grain density anchor (g/cc). Defaults to 2.65 (quartz) if omitted.",
    )
    driver_clean: Optional[float] = Field(
        default=None,
        description=(
            "Driver reading of the clean/low-clay end member. If omitted, estimated from the "
            "clean_percentile of the driver data."
        ),
    )
    clean_percentile: float = Field(
        default=5.0,
        ge=0.0,
        le=50.0,
        description="Percentile of driver used to estimate driver_clean when not supplied.",
    )
    rho_ma_min: float = Field(
        default=2.55,
        gt=0.0,
        description="Lower physical clamp for predicted rho_ma (g/cc).",
    )
    rho_ma_max: float = Field(
        default=3.00,
        gt=0.0,
        description="Upper physical clamp for predicted rho_ma (g/cc).",
    )
    data: List[Dict[str, Any]] = Field(
        ...,
        description="Core/log records containing the driver and grain density columns.",
    )


# Column fallback preference order (uppercase match).
# "DRIVER" is accepted last so callers that send a generic driver key still resolve.
_DRIVER_FALLBACKS = ("CGR", "SGR", "GR", "GAMMA", "DRIVER")
_CGD_FALLBACKS = ("CGD", "GRDEN", "RHOG", "RHOMAA", "GRAIN_DEN")


def _resolve_column(df: pd.DataFrame, preferred: str, fallbacks) -> Optional[str]:
    """Resolve a column name case-insensitively, trying `preferred` then `fallbacks`."""
    upper_map = {str(c).upper(): c for c in df.columns}
    for candidate in (preferred, *fallbacks):
        key = str(candidate).upper()
        if key in upper_map:
            return upper_map[key]
    return None


def _resolve_column_exact(df: pd.DataFrame, name: str) -> Optional[str]:
    """Resolve a column case-insensitively without silent substitution.

    Used by the multivariate fitter so a requested driver (e.g. ``NPHI``) is never replaced
    by an unrelated fallback such as ``CGR``.
    """
    key = str(name).upper()
    for col in df.columns:
        if str(col).upper() == key:
            return col
    return None


@router.post(
    "/grain_density_correlation",
    summary="Calibrate an Anchored Grain / Matrix Density Correlation from Core (project-scoped)",
    operation_id="fit_scal_grain_density_correlation",
)
async def fit_grain_density_correlation_endpoint(inputs: GrainDensityCorrelationInput):
    """Fit a field/project-scoped grain density correlation ``rho_ma = rho_ma_clean + k*(driver - driver_clean)``.

    Regresses measured core grain density (CGD) against a log driver (CGR = Th + K preferred,
    GR fallback). Returns the calibrated coefficients plus fit statistics, and echoes a
    predicted continuous rho_ma per input record for immediate QC against the core plugs.
    """
    try:
        df = pd.DataFrame(inputs.data)
        if df.empty:
            raise ValueError("No records supplied.")

        driver_col = _resolve_column(df, inputs.driver_col, _DRIVER_FALLBACKS)
        if driver_col is None:
            raise ValueError(
                f"No driver column found. Looked for '{inputs.driver_col}' and "
                f"fallbacks {_DRIVER_FALLBACKS}."
            )
        cgd_col = _resolve_column(df, inputs.grain_density_col, _CGD_FALLBACKS)
        if cgd_col is None:
            raise ValueError(
                f"No grain density column found. Looked for '{inputs.grain_density_col}' "
                f"and fallbacks {_CGD_FALLBACKS}."
            )

        driver = pd.to_numeric(df[driver_col], errors="coerce").to_numpy(dtype=float)
        cgd = pd.to_numeric(df[cgd_col], errors="coerce").to_numpy(dtype=float)

        fit = fit_grain_density_correlation(
            driver,
            cgd,
            rho_ma_clean=inputs.rho_ma_clean,
            driver_clean=inputs.driver_clean,
            clean_percentile=inputs.clean_percentile,
            rho_ma_min=inputs.rho_ma_min,
            rho_ma_max=inputs.rho_ma_max,
        )

        rho_ma_pred = grain_density_from_correlation(
            driver,
            rho_ma_clean=fit["rho_ma_clean"],
            k=fit["k"],
            driver_clean=fit["driver_clean"],
            rho_ma_min=fit["rho_ma_min"],
            rho_ma_max=fit["rho_ma_max"],
        )
        rho_ma_pred = np.asarray(rho_ma_pred, dtype=float)

        preview = [
            {
                "driver": None if not np.isfinite(d) else round(float(d), 4),
                "CGD": None if not np.isfinite(c) else round(float(c), 4),
                "RHO_MA_PRED": None if not np.isfinite(p) else round(float(p), 4),
            }
            for d, c, p in zip(driver, cgd, rho_ma_pred, strict=False)
        ]

        return {
            "fit": fit,
            "driver_col": driver_col,
            "grain_density_col": cgd_col,
            "preview": preview,
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error fitting grain density correlation: {e}"
        ) from e


class GrainDensityMultivariateInput(BaseModel):
    """Multi-log ridge / Huber-robust grain density correlation request."""

    driver_cols: List[str] = Field(
        default_factory=lambda: ["CGR", "GR", "RHOB", "NPHI"],
        description=(
            "Driver log columns to regress grain density against jointly. Order is preserved "
            "in the returned coefficients. GR/CGR/SGR, RHOB, NPHI, M_LITH, N_LITH and AI are "
            "all valid drivers; use several because gamma alone is heteroscedastic."
        ),
    )
    grain_density_col: str = Field(
        default="CGD",
        description=(
            "Core grain density column (g/cc). Falls back automatically to GRDEN, RHOG, "
            "RHOMAA, GRAIN_DEN if the given column is absent."
        ),
    )
    rho_ma_clean: Optional[float] = Field(
        default=None,
        description="Clean-sand grain density anchor (g/cc). Defaults to 2.65 (quartz) if omitted.",
    )
    alpha: float = Field(
        1.0,
        ge=0.0,
        description=(
            "Ridge penalty on standardized driver coefficients. 0 = plain OLS; ~1 shrinks "
            "collinear gamma channels and stabilizes sparse core coverage."
        ),
    )
    robust: bool = Field(
        True,
        description=(
            "Huber IRLS reweighting. Recommended: down-weights radioactive / heavy-mineral "
            "outliers that drive heteroscedastic single-log fits."
        ),
    )
    huber_delta: float = Field(
        1.345,
        gt=0.0,
        description="Huber tuning constant in robust-residual units (1.345 = 95% Gaussian efficiency).",
    )
    rho_ma_min: float = Field(
        default=2.55,
        gt=0.0,
        description="Lower physical clamp for predicted rho_ma (g/cc).",
    )
    rho_ma_max: float = Field(
        default=3.00,
        gt=0.0,
        description="Upper physical clamp for predicted rho_ma (g/cc).",
    )
    data: List[Dict[str, Any]] = Field(
        ...,
        description="Core/log records containing the driver columns and grain density.",
    )


@router.post(
    "/grain_density_correlation_multivariate",
    summary="Calibrate a Multi-Log Ridge/Huber Grain Density Correlation from Core",
    operation_id="fit_scal_grain_density_correlation_multivariate",
)
async def fit_grain_density_correlation_multivariate_endpoint(
    inputs: GrainDensityMultivariateInput,
):
    """Fit a ridge / Huber-robust multi-driver grain density correlation.

    Regresses measured core grain density (CGD) jointly against several log drivers
    (GR/CGR/SGR, RHOB, NPHI, M-parameter, acoustic impedance, ...). Because total GR and
    CGR/SGR are heteroscedastic (radioactive accessory minerals add high-GR outliers), a
    single-log OLS slope is biased; ridge shrinkage plus Huber reweighting yields a stable
    multi-log trend. Returns standardized coefficients for application on logs, the VIF
    collinearity diagnostics, a Breusch-Pagan heteroscedasticity test, and a per-record
    predicted rho_ma preview.
    """
    try:
        df = pd.DataFrame(inputs.data)
        if df.empty:
            raise ValueError("No records supplied.")

        driver_cols = [c for c in (inputs.driver_cols or []) if c]
        if not driver_cols:
            raise ValueError("At least one driver column is required.")

        resolved_drivers: List[str] = []
        for preferred in driver_cols:
            resolved = _resolve_column_exact(df, preferred)
            if resolved is None:
                raise ValueError(
                    f"Driver column '{preferred}' was not found in the supplied records."
                )
            resolved_drivers.append(resolved)

        cgd_col = _resolve_column(df, inputs.grain_density_col, _CGD_FALLBACKS)
        if cgd_col is None:
            raise ValueError(
                f"No grain density column found. Looked for '{inputs.grain_density_col}' "
                f"and fallbacks {_CGD_FALLBACKS}."
            )

        driver_matrix = np.column_stack(
            [
                pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
                for col in resolved_drivers
            ]
        )
        cgd = pd.to_numeric(df[cgd_col], errors="coerce").to_numpy(dtype=float)

        fit = fit_grain_density_correlation_multivariate(
            driver_matrix,
            cgd,
            driver_names=resolved_drivers,
            rho_ma_clean=inputs.rho_ma_clean,
            alpha=inputs.alpha,
            robust=inputs.robust,
            huber_delta=inputs.huber_delta,
            rho_ma_min=inputs.rho_ma_min,
            rho_ma_max=inputs.rho_ma_max,
        )

        rho_ma_pred = np.asarray(
            grain_density_from_correlation_multivariate(
                driver_matrix, fit, driver_names=resolved_drivers
            ),
            dtype=float,
        )

        preview = [
            {
                **{
                    name: (None if not np.isfinite(v) else round(float(v), 4))
                    for name, v in zip(resolved_drivers, row, strict=False)
                },
                "CGD": None if not np.isfinite(c) else round(float(c), 4),
                "RHO_MA_PRED": None if not np.isfinite(p) else round(float(p), 4),
            }
            for row, c, p in zip(driver_matrix, cgd, rho_ma_pred, strict=False)
        ]

        return {
            "fit": fit,
            "driver_cols": resolved_drivers,
            "grain_density_col": cgd_col,
            "preview": preview,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Error fitting multivariate grain density correlation: {e}",
        ) from e


@router.post(
    "/pc_lab_to_reservoir",
    summary="Convert Laboratory Capillary Pressure to Reservoir Conditions",
    operation_id="convert_pc_lab_to_reservoir",
)
async def convert_pc_lab_to_reservoir_endpoint(inputs: PcLabToReservoirInput):
    """Scale laboratory capillary pressure (MICP / porous plate / centrifuge) to reservoir IFT and wettability."""
    try:
        pc_arr = np.asarray(inputs.pc_lab, dtype=float)

        def _arr(v):
            return None if v is None else np.asarray(v, dtype=float)

        def _scalar(v):
            return v if isinstance(v, (int, float)) else None

        pc_res = pc_lab_to_reservoir(
            pc_arr,
            ift_lab=inputs.ift_lab,
            theta_lab=inputs.theta_lab,
            ift_res=inputs.ift_res,
            theta_res=inputs.theta_res,
            poro_amb=_arr(inputs.phi_amb),
            perm_amb=_arr(inputs.k_amb),
            poro_res=_arr(inputs.phi_res),
            perm_res=_arr(inputs.k_res),
        )
        unit_res = float(
            np.asarray(
                pc_lab_to_reservoir(
                    1.0,
                    ift_lab=inputs.ift_lab,
                    theta_lab=inputs.theta_lab,
                    ift_res=inputs.ift_res,
                    theta_res=inputs.theta_res,
                    poro_amb=_scalar(inputs.phi_amb),
                    perm_amb=_scalar(inputs.k_amb),
                    poro_res=_scalar(inputs.phi_res),
                    perm_res=_scalar(inputs.k_res),
                )
            ).flat[0]
        )
        return {
            "pc_res": [float(x) for x in np.asarray(pc_res).flatten()],
            "scale_factor": round(unit_res, 6),
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Error converting capillary pressure: {e}"
        ) from e
