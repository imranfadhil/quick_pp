"""QAQC API services.

Endpoints for QAQC (Quality Assurance / Quality Control) calculations:

- Hydrocarbon correction for NPHI/RHOB crossplots

Input Pydantic models:

- `HCCorrectionInput` — Hydrocarbon correction for NPHI/RHOB data
"""

from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel, Field

from quick_pp.constants import (
    DEFAULT_GEOTHERMAL_GRADIENT_F_PER_100FT,
    DEFAULT_SURFACE_TEMP_F,
)
from quick_pp.environment import environment_from_config
from quick_pp.qaqc import (
    apply_environmental_corrections,
    invaded_zone_hc_correction,
    neu_den_xplot_hc_correction,
    stratigraphic_normalization,
    sxo_hc_correction,
)

router = APIRouter(prefix="/qaqc", tags=["QAQC"])


class DataPoint(BaseModel):
    nphi: float = Field(..., description="Neutron porosity (fraction)")
    rhob: float = Field(..., description="Bulk density (g/cm^3)")
    vsh_gr: Optional[float] = Field(
        None, description="Calibrated Vshale from Gamma Ray (fraction)"
    )
    gr: Optional[float] = Field(None, description="Gamma Ray log (gAPI)")
    sxo: Optional[float] = Field(
        None,
        description="Flushed-zone water saturation (0-1) for sxo_flushed_zone mode",
    )


class HCCorrectionInput(BaseModel):
    dry_sand_point: Tuple[float, float] = Field(
        (-0.02, 2.65), description="Dry sand point (nphi, rhob)"
    )
    dry_silt_point: Optional[Tuple[float, float]] = Field(
        None, description="Dry silt point (nphi, rhob) when model='ssc'"
    )
    dry_clay_point: Tuple[float, float] = Field(
        (0.33, 2.7), description="Dry clay point (nphi, rhob)"
    )
    water_point: Tuple[float, float] = Field(
        (1.0, 1.0), description="Water point (nphi, rhob)"
    )
    corr_angle: float = Field(50, description="Correction angle (degrees)")
    buffer: float = Field(0.01, description="Buffer for HC flag detection")
    target_mode: Literal["bulk", "solid"] = Field(
        "bulk", description="Clay volume target basis ('bulk' or 'solid')"
    )
    flag_mode: Literal["strict", "legacy"] = Field(
        "strict", description="Crossplot HC flag gating mode"
    )
    vsh_tol: float = Field(0.05, ge=0.0, description="Vshale reconciliation tolerance")
    model: Literal["sand_shale", "ssc"] = Field(
        "sand_shale", description="Crossplot lithology model ('sand_shale' or 'ssc')"
    )
    correction_method: Literal[
        "crossplot", "invaded_zone_standard", "sxo_flushed_zone"
    ] = Field("crossplot", description="Hydrocarbon correction method")
    mud_type: Literal["WBM", "OBM", "SBM"] = Field("WBM")
    mud_filtrate_density: float = Field(1.0, gt=0.0)
    mud_filtrate_salinity: float = Field(0.0, ge=0.0)
    hi_mf: Optional[float] = Field(None, gt=0.0)
    rho_hc: float = Field(0.25, gt=0.0)
    hi_hc: Optional[float] = Field(None, ge=0.0)
    lithology_coeff: float = Field(1.0, gt=0.0)
    shale_cutoff: Optional[float] = Field(0.50, ge=0.0, le=1.0)
    gr_clean: Optional[float] = Field(
        None, description="Clean sand GR endpoint (gAPI) for VSH_GR calculation"
    )
    gr_clay: Optional[float] = Field(
        None, description="Shale GR endpoint (gAPI) for VSH_GR calculation"
    )
    data: List[DataPoint] = Field(..., description="List of NPHI/RHOB data points")


class StratigraphicNormalizationInput(BaseModel):
    key_well: Optional[str] = Field(
        None,
        description="Reference key well name (uses field median per zone if None)",
    )
    zone_col: str = Field("ZONES", description="Stratigraphic zone column name")
    well_col: str = Field("WELL_NAME", description="Well identifier column name")
    quantiles: Tuple[float, float] = Field(
        (0.05, 0.95), description="Low and high quantiles for normalization"
    )
    logs: List[str] = Field(
        default_factory=lambda: ["GR", "NPHI"],
        description="Log curves to normalize",
    )
    method: str = Field(
        "quantile",
        description="Normalization method ('quantile' or 'histogram')",
    )
    data: List[dict] = Field(..., description="Multi-well log records")


class EnvironmentalCorrectionInput(BaseModel):
    bitsize_default: float = Field(8.5, description="Default bit size (inches)")
    mud_weight: float = Field(9.0, description="Drilling mud weight (ppg)")
    surface_temp: float = Field(
        DEFAULT_SURFACE_TEMP_F,
        description="Surface temperature (deg F); canonical default 77.0 degF (25.0 degC)",
    )
    temp_grad: float = Field(
        DEFAULT_GEOTHERMAL_GRADIENT_F_PER_100FT,
        description="Geothermal gradient (deg F / 100 ft); canonical default 1.64592 degF/100ft (30.0 degC/km)",
    )
    salinity_ppm: float = Field(0.0, description="Borehole mud salinity (ppm NaCl)")
    rho_mudcake: float = Field(1.5, description="Mudcake bulk density (g/cm^3)")
    tool_type: Literal["WL", "LWD"] = Field("WL", description="Generic tool profile")
    mud_type: Literal["WBM", "OBM", "SBM"] = Field("WBM")
    res_tool: Optional[Literal["induction", "laterolog", "propagation"]] = Field(None)
    depth_unit: Literal["m", "ft", "auto"] = Field(
        "auto", description="Depth unit of DEPTH/TVD; 'auto' guesses from magnitude"
    )
    formation_salinity_ppm: Optional[float] = Field(None)
    washout_thold: float = Field(2.0, gt=0)
    kcl_pct: Optional[float] = Field(None, ge=0.0)
    barite: Optional[bool] = Field(None)
    rm: Optional[float] = Field(None, gt=0.0)
    rm_temp_c: Optional[float] = Field(None)
    rmf: Optional[float] = Field(None, gt=0.0)
    rmf_temp_c: Optional[float] = Field(None)
    drho_limit: float = Field(0.15, gt=0.0)
    standoff_in: float = Field(0.0, ge=0.0)
    gr_ref_hole_in: Optional[float] = Field(None, gt=0.0)
    nphi_matrix_from: Optional[Literal["limestone", "sandstone", "dolomite"]] = Field(
        None
    )
    nphi_matrix_to: Optional[Literal["limestone", "sandstone", "dolomite"]] = Field(
        None
    )
    skip_curves: Optional[List[str]] = Field(None)
    water_depth: Optional[float] = Field(None, ge=0.0)
    seabed_temp_c: Optional[float] = Field(None)
    bht_records: Optional[List[Dict[str, Any]]] = Field(None)
    mud_program: Optional[List[Dict[str, Any]]] = Field(None)
    data: List[dict] = Field(..., description="Well log records")


@router.post("/hc_correction", tags=["HC Correction"])
async def apply_hc_correction(inputs: HCCorrectionInput):
    """
    Apply hydrocarbon correction to NPHI and RHOB data.
    """
    input_dict = inputs.model_dump()

    # Extract data into arrays
    data_points = input_dict["data"]
    nphi_array = np.array([p["nphi"] for p in data_points], dtype=float)
    rhob_array = np.array([p["rhob"] for p in data_points], dtype=float)

    vsh_gr_array: Optional[np.ndarray] = None
    if any(p.get("vsh_gr") is not None for p in data_points):
        vsh_gr_array = np.clip(
            np.array(
                [
                    float(p["vsh_gr"]) if p.get("vsh_gr") is not None else 0.0
                    for p in data_points
                ],
                dtype=float,
            ),
            0.0,
            1.0,
        )
    elif (
        input_dict.get("gr_clean") is not None
        and input_dict.get("gr_clay") is not None
        and abs(float(input_dict["gr_clay"]) - float(input_dict["gr_clean"])) > 1e-6
        and any(p.get("gr") is not None for p in data_points)
    ):
        gr_clean = float(input_dict["gr_clean"])
        gr_clay = float(input_dict["gr_clay"])
        gr_arr = np.array(
            [
                float(p["gr"]) if p.get("gr") is not None else gr_clean
                for p in data_points
            ],
            dtype=float,
        )
        vsh_gr_array = np.clip((gr_arr - gr_clean) / (gr_clay - gr_clean), 0.0, 1.0)

    method = input_dict["correction_method"]
    dry_silt = input_dict["dry_silt_point"] or ()
    shc_inv_arr: Optional[np.ndarray] = None

    if method == "sxo_flushed_zone":
        sxo_arr = np.array(
            [float(p["sxo"]) if p.get("sxo") is not None else 1.0 for p in data_points],
            dtype=float,
        )
        mud_t = str(input_dict.get("mud_type") or "WBM").strip().upper()
        rho_mf_val = float(input_dict["mud_filtrate_density"])
        sal_ppm_val = float(input_dict.get("mud_filtrate_salinity") or 0.0)
        sal_frac_val = (
            0.0
            if mud_t in ("OBM", "SBM")
            else max(0.0, min(0.35, sal_ppm_val / 1_000_000.0))
        )
        hi_mf_val = (
            float(input_dict["hi_mf"])
            if input_dict.get("hi_mf") is not None
            else (1.0 if mud_t in ("OBM", "SBM") else rho_mf_val * (1.0 - sal_frac_val))
        )
        nphi_corrected, rhob_corrected, hc_flag, shc_inv_arr = sxo_hc_correction(
            nphi_array,
            rhob_array,
            sxo=sxo_arr,
            rho_ma=float(input_dict["dry_sand_point"][1]),
            rho_mf=rho_mf_val,
            hi_mf=hi_mf_val,
            rho_hc=float(input_dict["rho_hc"]),
            hi_hc=input_dict.get("hi_hc"),
            lithology_coeff=float(input_dict["lithology_coeff"]),
            vsh=vsh_gr_array,
            rhob_sh=float(input_dict["dry_clay_point"][1]),
            shale_cutoff=input_dict.get("shale_cutoff"),
            mud_type=mud_t,
            salinity_ppm=sal_ppm_val,
        )
    elif method == "invaded_zone_standard":
        _, _, hc_flag = neu_den_xplot_hc_correction(
            nphi_array,
            rhob_array,
            vsh_gr=vsh_gr_array,
            dry_min1_point=input_dict["dry_sand_point"],
            dry_silt_point=dry_silt,
            dry_clay_point=input_dict["dry_clay_point"],
            water_point=input_dict["water_point"],
            corr_angle=input_dict["corr_angle"],
            buffer=input_dict["buffer"],
            target_mode=input_dict["target_mode"],
            flag_mode=input_dict["flag_mode"],
            vsh_tol=input_dict["vsh_tol"],
            model=input_dict["model"],
        )
        nphi_corrected, rhob_corrected, shc_inv_arr, _ = invaded_zone_hc_correction(
            nphi_array,
            rhob_array,
            vsh_gr=vsh_gr_array
            if vsh_gr_array is not None
            else np.zeros_like(nphi_array),
            rho_hc=float(input_dict["rho_hc"]),
            rho_mf=float(input_dict["mud_filtrate_density"]),
            salinity_ppm=float(input_dict["mud_filtrate_salinity"]),
            dry_sand_point=input_dict["dry_sand_point"],
            dry_clay_point=input_dict["dry_clay_point"],
            hc_flag=hc_flag,
            lithology_coeff=float(input_dict["lithology_coeff"]),
            target_mode=input_dict["target_mode"],
            mud_type=input_dict["mud_type"],
            hi_mf=input_dict.get("hi_mf"),
            dry_silt_point=dry_silt,
            model=input_dict["model"],
        )
    else:
        nphi_corrected, rhob_corrected, hc_flag = neu_den_xplot_hc_correction(
            nphi_array,
            rhob_array,
            vsh_gr=vsh_gr_array,
            dry_min1_point=input_dict["dry_sand_point"],
            dry_silt_point=dry_silt,
            dry_clay_point=input_dict["dry_clay_point"],
            water_point=input_dict["water_point"],
            corr_angle=input_dict["corr_angle"],
            buffer=input_dict["buffer"],
            target_mode=input_dict["target_mode"],
            flag_mode=input_dict["flag_mode"],
            vsh_tol=input_dict["vsh_tol"],
            model=input_dict["model"],
        )

    # Return corrected data as list of dicts (sanitize non-finite floats for strict JSON)
    def _clean_float(val: Any) -> Optional[float]:
        f = float(val)
        return f if np.isfinite(f) else None

    results = []
    for idx, (nphi, rhob, flag) in enumerate(
        zip(nphi_corrected, rhob_corrected, hc_flag, strict=True)
    ):
        row: Dict[str, Any] = {
            "nphi": _clean_float(nphi),
            "rhob": _clean_float(rhob),
            "hc_flag": _clean_float(flag),
        }
        if shc_inv_arr is not None:
            row["shc_inv"] = _clean_float(shc_inv_arr[idx])
        results.append(row)

    return results


@router.post("/normalize_by_zone", tags=["Normalization"])
@router.post("/stratigraphic_normalization", tags=["Normalization"])
async def apply_stratigraphic_normalization(inputs: StratigraphicNormalizationInput):
    """Apply stratigraphic (zone-by-zone) multi-well quantile or histogram normalization."""
    df = pd.DataFrame(inputs.data)
    norm_df, report_df = stratigraphic_normalization(
        df,
        key_well=inputs.key_well,
        zone_col=inputs.zone_col,
        quantiles=inputs.quantiles,
        logs=inputs.logs,
        well_col=inputs.well_col,
        method=inputs.method,
        return_report=True,
    )
    return {
        "data": norm_df.replace({np.nan: None}).to_dict(orient="records"),
        "report": report_df.replace({np.nan: None}).to_dict(orient="records"),
    }


@router.post("/environmental_corrections", tags=["Environmental Corrections"])
async def run_environmental_corrections(inputs: EnvironmentalCorrectionInput):
    """Apply borehole environmental and invasion corrections to well log data."""
    df = pd.DataFrame(inputs.data)
    env = None
    if any(
        v is not None
        for v in (
            inputs.kcl_pct,
            inputs.barite,
            inputs.rm,
            inputs.rmf,
            inputs.water_depth,
            inputs.seabed_temp_c,
            inputs.bht_records,
            inputs.mud_program,
        )
    ):
        cfg: Dict[str, Any] = {
            "mud_type": inputs.mud_type,
            "mud_weight_ppg": inputs.mud_weight,
            "surface_temp": inputs.surface_temp,
            "surface_temp_unit": "degF",
            "temp_gradient_c_per_km": float(inputs.temp_grad)
            * (5.0 / 9.0)
            * (1000.0 / 30.48),
            "mud_salinity_ppm": inputs.salinity_ppm,
            "formation_salinity_ppm": inputs.formation_salinity_ppm,
            "kcl_pct": inputs.kcl_pct,
            "barite": inputs.barite,
            "rm": inputs.rm,
            "rm_temp": inputs.rm_temp_c,
            "rm_temp_unit": "degC" if inputs.rm_temp_c is not None else None,
            "rmf": inputs.rmf,
            "rmf_temp": inputs.rmf_temp_c,
            "rmf_temp_unit": "degC" if inputs.rmf_temp_c is not None else None,
            "water_depth": inputs.water_depth,
            "seabed_temp_c": inputs.seabed_temp_c,
            "bht_records": inputs.bht_records,
            "mud_program": inputs.mud_program,
        }
        du = "m" if inputs.depth_unit == "auto" else inputs.depth_unit
        env = environment_from_config(cfg, depth_unit=du)

    corr_df = apply_environmental_corrections(
        df,
        bitsize_default=inputs.bitsize_default,
        mud_weight=inputs.mud_weight,
        surface_temp=inputs.surface_temp,
        temp_grad=inputs.temp_grad,
        salinity_ppm=inputs.salinity_ppm,
        rho_mudcake=inputs.rho_mudcake,
        tool_type=inputs.tool_type,
        mud_type=inputs.mud_type,
        res_tool=inputs.res_tool,
        depth_unit=inputs.depth_unit,
        formation_salinity_ppm=inputs.formation_salinity_ppm,
        washout_thold=inputs.washout_thold,
        environment=env,
        drho_limit=inputs.drho_limit,
        standoff_in=inputs.standoff_in,
        gr_ref_hole_in=inputs.gr_ref_hole_in,
        nphi_matrix_from=inputs.nphi_matrix_from,
        nphi_matrix_to=inputs.nphi_matrix_to,
        skip_curves=inputs.skip_curves,
    )
    clean_df = corr_df.astype(object).where(pd.notna(corr_df), None)
    return {
        "data": clean_df.to_dict(orient="records"),
        "assumptions": list(corr_df.attrs.get("env_assumptions") or []),
    }
