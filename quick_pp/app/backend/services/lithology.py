"""Lithology API services.

Endpoints for lithology-related calculations:

- Estimate Sand / Silt / Clay (SSC)
- Estimate volume of shale (Vsh) from Gamma Ray (GR)
- Hydrocarbon correction for NPHI/RHOB crossplots
- Multi-mineral lithology estimation with fluid volumes

Input Pydantic models:

- `LithologySSCInput` — see `quick_pp.app.backend.schemas.lithology_ssc.LithologySSCInput`
- `LithologyVshGRInput` — see `quick_pp.app.backend.schemas.lithology_vsh_gr.LithologyVshGRInput`
- `LithologyHCCorrectionInput` — see `quick_pp.app.backend.schemas.lithology_hc_correction.LithologyHCCorrectionInput`
- `LithologyMultiMineralInput` — see `quick_pp.app.backend.schemas.lithology_multi_mineral.LithologyMultiMineralInput`
"""

import numpy as np
import pandas as pd
from fastapi import APIRouter

from quick_pp.app.backend.schemas.lithology_carbonate import (
    LithologyCarbonateInput,
)
from quick_pp.app.backend.schemas.lithology_hc_correction import (
    LithologyHCCorrectionInput,
)
from quick_pp.app.backend.schemas.lithology_multi_mineral import (
    LithologyMultiMineralInput,
)
from quick_pp.app.backend.schemas.lithology_sand_shale import (
    LithologySandShaleInput,
)
from quick_pp.app.backend.schemas.lithology_ssc import LithologySSCInput
from quick_pp.app.backend.schemas.lithology_vsh_gr import LithologyVshGRInput
from quick_pp.app.backend.utils.json_sanitize import (
    dataframe_to_json_records,
    sanitize_json_value,
)
from quick_pp.config import Config
from quick_pp.lithology import (
    apply_vsh_gr_transform,
    compute_vsh_gr_baselines,
    gr_index,
    normalize_vsh_gr_transform,
)
from quick_pp.lithology.carbonate import Carbonate
from quick_pp.lithology.multi_mineral import MultiMineral
from quick_pp.lithology.sand_shale import SandShale
from quick_pp.lithology.sand_silt_clay import SandSiltClay
from quick_pp.qaqc import neu_den_xplot_hc_correction

router = APIRouter(prefix="/lithology", tags=["Lithology"])


def _validate_points(input_dict, required_points):
    """
    Validate that all required endpoint keys in input_dict are present and contain two elements (NPHI, RHOB),
    and that required points are not None or contain None values.
    Raises ValueError if validation fails.
    """
    for k in [key for key in input_dict if key.endswith("_point")]:
        if not (isinstance(input_dict[k], (list, tuple)) and len(input_dict[k]) == 2):
            raise ValueError(
                f"'{k}' must be a tuple/list of length 2 (NPHI, RHOB). Got: {input_dict[k]}"
            )
    for k in required_points:
        pt = input_dict.get(k)
        if pt is None or len(pt) != 2 or any(v is None for v in pt):
            raise ValueError(f"'{k}' point must not be None or contain None values.")


def _clean_for_json(value):
    """Convert NaN and Inf values to None for JSON serialization."""
    return sanitize_json_value(value)


def _to_dataframe(data, columns=None):
    """
    Convert a list of dicts to a pandas DataFrame and check for required columns.
    Raises ValueError if any required columns are missing.
    """
    df = pd.DataFrame.from_records(data)
    if columns:
        missing = set(columns) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns in input data: {missing}")
    return df


@router.post(
    "/ssc",
    summary="Estimate Sand, Silt, and Clay (SSC) Volume Fractions",
    description=(
        """
        Estimate sand, silt, and clay (SSC) volume fractions based on a multi-endpoint lithology model.

        Input model: LithologySSCInput (see quick_pp.app.backend.schemas.lithology_ssc.LithologySSCInput).

        Request body must be a JSON object with the following fields:
        - dry_sand_point: [float, float] (required)
        - dry_silt_point: [float, float] or [null, null] (optional)
        - dry_clay_point: [float, float] or [null, null] (optional)
        - fluid_point: [float, float] (required)
        - wet_clay_point: [float, float] or [null, null] (optional)
        - method: string (optional)
        - silt_line_angle: float (required)
        - data: list of objects, each with keys 'nphi' (float) and 'rhob' (float) (required)

        Example:
        {
            'dry_sand_point': [0.1, 2.65],
            'dry_silt_point': [0.2, 2.5],
            'dry_clay_point': [0.3, 2.4],
            'fluid_point': [1.0, 1.0],
            'wet_clay_point': [0.5, 2.2],
            'method': 'default',
            'silt_line_angle': 119.0,
            'data': [{'nphi': 0.25, 'rhob': 2.45}, ... ]
        }
        """
    ),
    operation_id="estimate_sand_silt_clay_lithology",
)
async def estimate_ssc(inputs: LithologySSCInput):
    """
    Estimate sand, silt, and clay (SSC) volume fractions from well log data using a multi-endpoint lithology model.

    Parameters
    ----------
    inputs : LithologySSCInput
        Pydantic model containing:
            - dry_sand_point: Tuple[float, float]
            - dry_silt_point: Tuple[Optional[float], Optional[float]]
            - dry_clay_point: Tuple[Optional[float], Optional[float]]
            - fluid_point: Tuple[float, float]
            - wet_clay_point: Tuple[Optional[float], Optional[float]]
            - method: str
            - silt_line_angle: float
            - data: List[dict] with 'nphi' and 'rhob' keys

    Returns
    -------
    List[dict]
        List of dictionaries, each containing the estimated volume fractions:
            - 'VSAND': float (sand fraction)
            - 'VSILT': float (silt fraction)
            - 'VCLAY': float (clay fraction)

    Raises
    ------
    ValueError
        If endpoint validation fails or required data columns are missing.

    Technical Details
    ----------------
    - Validates endpoint coordinates for completeness and correct dimensionality.
    - Constructs a SandSiltClay model using the provided endpoints and silt line angle.
    - Estimates lithology fractions for each input data point using neutron porosity and bulk density logs.
    - Returns results as a list of dictionaries, preserving input order.
    """
    input_dict = inputs.model_dump()
    _validate_points(input_dict, required_points=["dry_sand_point", "fluid_point"])
    df = _to_dataframe(input_dict["data"], columns=["nphi", "rhob"])
    ssc_model = SandSiltClay(
        dry_sand_point=input_dict["dry_sand_point"],
        dry_silt_point=input_dict["dry_silt_point"],
        dry_clay_point=input_dict["dry_clay_point"],
        fluid_point=input_dict["fluid_point"],
        wet_clay_point=input_dict["wet_clay_point"],
        silt_line_angle=input_dict["silt_line_angle"],
    )
    vsand, vsilt, vcld, _ = ssc_model.estimate_lithology(df["nphi"], df["rhob"])
    return dataframe_to_json_records(
        pd.DataFrame({"VSAND": vsand, "VSILT": vsilt, "VCLAY": vcld}, index=df.index)
    )


@router.post(
    "/sand_shale",
    summary="Estimate Sand and Clay (Sand-Shale) Volume Fractions",
    description=(
        """
        Estimate sand and clay (Vsh from N-D) volume fractions using binary SandShale crossplot model.

        Input model: LithologySandShaleInput (see quick_pp.app.backend.schemas.lithology_sand_shale.LithologySandShaleInput).
        """
    ),
    operation_id="estimate_sand_shale_lithology",
)
async def estimate_sand_shale(inputs: LithologySandShaleInput):
    """Estimate binary sand-shale lithology volumetrics from NPHI and RHOB."""
    input_dict = inputs.model_dump()
    _validate_points(input_dict, required_points=["dry_sand_point", "fluid_point"])
    df = _to_dataframe(input_dict["data"], columns=["nphi", "rhob"])
    ss_model = SandShale(
        dry_sand_point=input_dict["dry_sand_point"],
        dry_clay_point=input_dict["dry_clay_point"],
        fluid_point=input_dict["fluid_point"],
        wet_clay_point=input_dict["wet_clay_point"],
    )
    vsand, vcld, _ = ss_model.estimate_lithology(df["nphi"], df["rhob"])
    return dataframe_to_json_records(
        pd.DataFrame({"VSAND": vsand, "VCLAY": vcld, "VSHALE": vcld}, index=df.index)
    )


@router.post(
    "/carbonate",
    summary="Estimate Carbonate (Calcite, Dolomite, Clay) Volume Fractions",
    description=(
        """
        Estimate calcite, dolomite, and clay volume fractions using single-mineral
        (limestone or dolostone + clay) or double-mineral (calcite + dolomite + clay)
        carbonate models via Neutron-Density or Density-PEF (U = PEF * RHOB) crossplots.

        Input model: LithologyCarbonateInput.
        """
    ),
    operation_id="estimate_carbonate_lithology",
)
async def estimate_carbonate(inputs: LithologyCarbonateInput):
    """Estimate carbonate lithology volumetrics from NPHI, RHOB, optional PEF and VSH_GR."""
    input_dict = inputs.model_dump()
    _validate_points(
        input_dict,
        required_points=[
            "dry_calc_point",
            "dry_dolo_point",
            "dry_clay_point",
            "fluid_point",
        ],
    )
    df = _to_dataframe(input_dict["data"], columns=["nphi", "rhob"])
    carb_model = Carbonate(
        dry_calc_point=input_dict["dry_calc_point"],
        dry_dolo_point=input_dict["dry_dolo_point"],
        dry_clay_point=input_dict["dry_clay_point"],
        fluid_point=input_dict["fluid_point"],
        pef_calc=input_dict["pef_calc"],
        pef_dolo=input_dict["pef_dolo"],
        pef_clay=input_dict["pef_clay"],
        pef_fluid=input_dict["pef_fluid"],
    )
    pef = (
        df["pef"].to_numpy(dtype=float)
        if "pef" in df.columns and df["pef"].notna().any()
        else None
    )
    vsh_gr = (
        df["vsh_gr"].to_numpy(dtype=float)
        if "vsh_gr" in df.columns and df["vsh_gr"].notna().any()
        else None
    )
    vcld, vcalc, vdolo = carb_model.estimate_lithology(
        df["nphi"].to_numpy(dtype=float),
        df["rhob"].to_numpy(dtype=float),
        pef=pef,
        vsh_gr=vsh_gr,
        model=input_dict["model"],
        method=input_dict["method"],
        carbonate_type=input_dict["carbonate_type"],
        vclay_source=input_dict["vclay_source"],
        apply_clay_correction=input_dict["apply_clay_correction"],
        linearize_pef=input_dict["linearize_pef"],
    )
    res_df = pd.DataFrame(
        {"VCALC": vcalc, "VDOLO": vdolo, "VCLAY": vcld, "VSHALE": vcld},
        index=df.index,
    )
    return [
        {k: _clean_for_json(v) for k, v in rec.items()}
        for rec in res_df.to_dict(orient="records")
    ]


@router.post(
    "/vsh_gr",
    summary="Estimate Volume of Shale (Vsh) from Gamma Ray Log Data",
    description=(
        """
        Estimate volume of shale (Vsh) using gamma ray log data. Requires gamma ray (GR) measurements.

        Input model: LithologyVshGRInput (see quick_pp.app.backend.schemas.lithology_vsh_gr.LithologyVshGRInput).

        Request body must be a JSON object with the following field:
        - data: list of objects, each with key 'gr' (float) (required)

        Example:
        {'data': [{'gr': 85.0}, {'gr': 110.0}, ... ]}
        """
    ),
    operation_id="estimate_vshale_gamma_ray",
)
async def estimate_vsh_gr(inputs: LithologyVshGRInput):
    """
    Estimate the volume of shale (Vsh) from gamma ray (GR) log data.

    Parameters
    ----------
    inputs : LithologyVshGRInput
        Pydantic model containing:
            - data: List[dict] with 'gr' key (gamma ray log values)

    Returns
    -------
    List[dict]
        List of dictionaries, each with a single key 'GR'.
        Each value represents the estimated volume of shale for the corresponding input record.

    Raises
    ------
    ValueError
        If required data columns are missing.

    Technical Details
    ----------------
    - Converts input data to a DataFrame and checks for the 'gr' column.
    - Applies the gamma ray index calculation using the gr_index function.
    - Returns the result as a list of dictionaries, preserving input order.
    """
    input_dict = inputs.model_dump()
    df = _to_dataframe(input_dict["data"], columns=["gr"])
    gr_arr = pd.to_numeric(df["gr"], errors="coerce").to_numpy(dtype=float)
    depth_arr = (
        pd.to_numeric(df["depth"], errors="coerce").to_numpy(dtype=float)
        if "depth" in df.columns and df["depth"].notna().any()
        else np.arange(len(df), dtype=float)
    )
    tvd_arr = (
        pd.to_numeric(df["tvd"], errors="coerce").to_numpy(dtype=float)
        if "tvd" in df.columns and df["tvd"].notna().any()
        else None
    )
    rhob_arr = (
        pd.to_numeric(df["rhob"], errors="coerce").to_numpy(dtype=float)
        if "rhob" in df.columns and df["rhob"].notna().any()
        else None
    )
    transform = normalize_vsh_gr_transform(input_dict.get("transform", "linear"))
    clean_arr, shale_arr, iv_transforms = compute_vsh_gr_baselines(
        depth_arr,
        gr_clean=input_dict.get("gr_clean"),
        gr_shale=input_dict.get("gr_shale"),
        gr_clean_bottom=input_dict.get("gr_clean_bottom"),
        gr_shale_bottom=input_dict.get("gr_shale_bottom"),
        baseline_mode=input_dict.get("baseline_mode", "constant"),
        intervals=input_dict.get("intervals"),
        depth_basis=input_dict.get("depth_basis", "md"),
        tvd=tvd_arr,
    )
    span_arr = shale_arr - clean_arr
    valid_base = np.isfinite(clean_arr) & np.isfinite(shale_arr) & (span_arr > 1e-6)
    if np.any(valid_base):
        igr_arr = np.where(
            valid_base & np.isfinite(gr_arr),
            np.clip((gr_arr - clean_arr) / span_arr, 0.0, 1.0),
            np.nan,
        )
    else:
        igr_arr = np.asarray(gr_index(gr_arr), dtype=float).ravel()

    vsh_arr = np.asarray(
        apply_vsh_gr_transform(
            igr_arr,
            method=transform,
            rhob=rhob_arr,
            rho_shale=float(input_dict.get("rho_shale", 2.65)),
        ),
        dtype=float,
    )
    for tr_name in {t for t in iv_transforms if t is not None}:
        mask = np.array([t == tr_name for t in iv_transforms], dtype=bool)
        if np.any(mask):
            vsh_arr[mask] = np.asarray(
                apply_vsh_gr_transform(
                    igr_arr[mask],
                    method=tr_name,
                    rhob=rhob_arr[mask] if rhob_arr is not None else None,
                    rho_shale=float(input_dict.get("rho_shale", 2.65)),
                ),
                dtype=float,
            )
    return [
        {"GR": _clean_for_json(float(v)) if np.isfinite(v) else None}
        for v in vsh_arr.ravel()
    ]


@router.post(
    "/hc_corr",
    summary="Estimate Hydrocarbon Correction and Lithology Fractions",
    description=(
        """
        Estimate hydrocarbon correction and lithology fractions from well log data.

        Requires neutron porosity (NPHI) and bulk density (RHOB) measurements,
        along with reference points for dry sand, silt, clay, and fluid as well as correction angle.

        Input model: LithologyHCCorrectionInput
        (see quick_pp.app.backend.schemas.lithology_hc_correction.LithologyHCCorrectionInput).

        Request body must be a JSON object with the following fields:
        - dry_sand_point: [float, float] (required)
        - dry_silt_point: [float, float] or [null, null] (optional)
        - dry_clay_point: [float, float] or [null, null] (required)
        - fluid_point: [float, float] (required)
        - wet_clay_point: [float, float] or [null, null] (optional)
        - method: string (optional)
        - silt_line_angle: float (required)
        - corr_angle: float (required)
        - data: list of objects, each with keys 'nphi' (float) and 'rhob' (float) (required)

        Example:
        {
            'dry_sand_point': [0.1, 2.65],
            'dry_silt_point': [0.2, 2.5],
            'dry_clay_point': [0.3, 2.4],
            'fluid_point': [1.0, 1.0],
            'wet_clay_point': [0.5, 2.2],
            'method': 'default',
            'silt_line_angle': 35.0,
            'corr_angle': 12.0,
            'data': [{'nphi': 0.25, 'rhob': 2.45}, ... ]
        }
        """
    ),
    operation_id="estimate_hydro_carbon_correction",
)
async def estimate_hc_correction(inputs: LithologyHCCorrectionInput):
    """
    Estimate hydrocarbon correction and lithology fractions from input data.

    Parameters
    ----------
    inputs : LithologyHCCorrectionInput
        Pydantic model containing:
            - dry_sand_point: Tuple[float, float]
            - dry_silt_point: Tuple[Optional[float], Optional[float]]
            - dry_clay_point: Tuple[Optional[float], Optional[float]]
            - fluid_point: Tuple[float, float]
            - wet_clay_point: Tuple[Optional[float], Optional[float]]
            - method: str
            - silt_line_angle: float
            - corr_angle: float
            - data: List[dict] with 'nphi' and 'rhob' keys

    Returns
    -------
    List[dict]
        List of dictionaries, each containing the estimated volume fractions:
            - 'VSAND': float (sand fraction)
            - 'VSILT': float (silt fraction)
            - 'VCLAY': float (clay fraction)

    Raises
    ------
    ValueError
        If endpoint validation fails or required data columns are missing.

    Technical Details
    ----------------
    - Validates endpoint coordinates for completeness and correct dimensionality.
    - Applies hydrocarbon correction to neutron porosity and bulk density logs using neu_den_xplot_hc_correction,
      which rotates the crossplot by the specified correction angle.
    - Constructs a SandSiltClay model using the provided endpoints and silt line angle.
    - Estimates lithology fractions for each corrected data point.
    - Returns results as a list of dictionaries, preserving input order.
    """
    input_dict = inputs.model_dump()
    _validate_points(
        input_dict, required_points=["dry_sand_point", "dry_clay_point", "fluid_point"]
    )
    df = _to_dataframe(input_dict["data"], columns=["nphi", "rhob"])
    vsh_gr_arr = None
    if any(
        isinstance(r, dict) and r.get("vsh_gr") is not None for r in input_dict["data"]
    ):
        vsh_gr_arr = np.clip(
            np.array(
                [
                    float(r["vsh_gr"])
                    if isinstance(r, dict) and r.get("vsh_gr") is not None
                    else 0.0
                    for r in input_dict["data"]
                ],
                dtype=float,
            ),
            0.0,
            1.0,
        )
    nphihc, rhobhc, _ = neu_den_xplot_hc_correction(
        df["nphi"],
        df["rhob"],
        vsh_gr=vsh_gr_arr,
        dry_min1_point=input_dict["dry_sand_point"],
        dry_silt_point=input_dict["dry_silt_point"],
        dry_clay_point=input_dict["dry_clay_point"],
        water_point=input_dict["fluid_point"],
        model=input_dict["method"],
        corr_angle=input_dict["corr_angle"],
    )
    df_corr = pd.DataFrame({"NPHI": nphihc, "RHOB": rhobhc}).astype(float)
    ssc_model = SandSiltClay(
        dry_sand_point=input_dict["dry_sand_point"],
        dry_silt_point=input_dict["dry_silt_point"],
        dry_clay_point=input_dict["dry_clay_point"],
        fluid_point=input_dict["fluid_point"],
        wet_clay_point=input_dict["wet_clay_point"],
        silt_line_angle=input_dict["silt_line_angle"],
    )
    vsand, vsilt, vcld, _ = ssc_model.estimate_lithology(
        df_corr["NPHI"], df_corr["RHOB"]
    )
    return dataframe_to_json_records(
        pd.DataFrame({"VSAND": vsand, "VSILT": vsilt, "VCLAY": vcld}, index=df.index)
    )


@router.post(
    "/multi_mineral",
    summary="Estimate Multi-Mineral Lithology and Fluid Volumes",
    description=(
        """
        Estimate mineral volumes and fluid fractions using an optimization-based multi-mineral model.

        Input model: LithologyMultiMineralInput
        (see quick_pp.app.backend.schemas.lithology_multi_mineral.LithologyMultiMineralInput).

        Request body must be a JSON object with the following fields:
        - minerals: list of strings (optional, defaults to ['QUARTZ', 'CALCITE', 'DOLOMITE', 'SHALE'])
        - auto_scale: boolean (optional, defaults to True)
        - data: list of objects with keys 'gr', 'nphi', 'rhob', and optionally 'pef', 'dtc' (required)

        Example:
        {
            'minerals': ['QUARTZ', 'CALCITE', 'DOLOMITE', 'SHALE'],
            'auto_scale': True,
            'data': [
                {'gr': 85.0, 'nphi': 0.25, 'rhob': 2.45, 'pef': 2.5, 'dtc': 65.0},
                {'gr': 110.0, 'nphi': 0.35, 'rhob': 2.35, 'pef': 3.0, 'dtc': 80.0}
            ]
        }
        """
    ),
    operation_id="estimate_multi_mineral_lithology",
)
async def estimate_multi_mineral(inputs: LithologyMultiMineralInput):
    """
    Estimate mineral volumes and fluid fractions using an optimization-based multi-mineral model.

    Parameters
    ----------
    inputs : LithologyMultiMineralInput
    Pydantic model containing:
        - minerals: List[str] of mineral names
        - auto_scale: bool whether to apply automatic scaling
            - data: List[dict] with 'gr', 'nphi', 'rhob' keys and optional 'pef', 'dtc'

    Returns
    -------
    List[dict]
        List of dictionaries, each containing the estimated volume fractions:
            - Mineral volumes (e.g., 'VQTZ', 'VCAL', 'VDOL', 'VSHA')
            - Fluid volumes: 'VOIL', 'VGAS', 'VWATER'
            - Total porosity: 'PHIT_CONSTRUCTED'
            - Error metrics: 'AVG_ERROR', 'OPTIMIZER_SUCCESS'
            - Reconstructed logs: 'GR_RECONSTRUCTED', 'NPHI_RECONSTRUCTED', 'RHOB_RECONSTRUCTED',
                                  'PEF_RECONSTRUCTED', 'DTC_RECONSTRUCTED'

    Raises
    ------
    ValueError
        If required data columns are missing.

    Technical Details
    ----------------
    - Initializes a MultiMineral model with the specified minerals.
    - Extracts log arrays from input data, replacing None with np.nan for optional logs.
    - Estimates lithology for each depth point using scipy.optimize.minimize with SLSQP method.
    - Returns results as a list of dictionaries, preserving input order.
    """
    input_dict = inputs.model_dump()
    df = _to_dataframe(input_dict["data"], columns=["gr", "nphi", "rhob"])

    # Initialize the MultiMineral model
    mm_model = MultiMineral(
        minerals=input_dict["minerals"],
    )

    # Prepare log arrays, handling optional columns and None values
    gr = np.array(
        [np.nan if v is None else float(v) for v in df["gr"].values], dtype=float
    )
    nphi = np.array(
        [np.nan if v is None else float(v) for v in df["nphi"].values], dtype=float
    )
    rhob = np.array(
        [np.nan if v is None else float(v) for v in df["rhob"].values], dtype=float
    )

    # Handle optional columns
    if "pef" in df.columns:
        pef = np.array(
            [np.nan if v is None else float(v) for v in df["pef"].values],
            dtype=float,
        )
    else:
        pef = np.full_like(gr, np.nan, dtype=float)

    if "dtc" in df.columns:
        dtc = np.array(
            [np.nan if v is None else float(v) for v in df["dtc"].values],
            dtype=float,
        )
    else:
        dtc = np.full_like(gr, np.nan, dtype=float)

    # Estimate lithology
    results_df = mm_model.estimate_lithology(
        gr=gr,
        nphi=nphi,
        rhob=rhob,
        pef=pef,
        dtc=dtc,
        auto_scale=input_dict["auto_scale"],
    )

    # Ensure unselected mineral volume columns are explicitly zeroed (0.0) on valid rows
    valid_rows = results_df["PHIT_CONSTRUCTED"].notna()
    for min_col in Config.MINERALS_NAME_MAPPING.values():
        if min_col not in results_df.columns:
            results_df[min_col] = np.where(valid_rows, 0.0, np.nan)

    # Convert DataFrame to list of dicts and clean NaN/Inf values
    results_list = results_df.to_dict(orient="records")

    # Clean each record for JSON serialization
    cleaned_results = []
    for record in results_list:
        cleaned_record = {k: _clean_for_json(v) for k, v in record.items()}
        cleaned_results.append(cleaned_record)

    return cleaned_results
