import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

from quick_pp.app.backend.schemas.permeability_choo import InputData as PermChInputData
from quick_pp.app.backend.schemas.permeability_others import (
    InputData as PermOthersInputData,
)
from quick_pp.permeability import (
    choo_permeability,
    coates_permeability,
    kozeny_carman_permeability,
    morris_biggs_permeability,
    timur_permeability,
    tixier_permeability,
)

router = APIRouter(prefix="/permeability", tags=["Permeability"])
logger = logging.getLogger("api.services.permeability")


def _perm_records(perm) -> List[Dict[str, Optional[float]]]:
    arr = np.asarray(perm, dtype=float).ravel()
    return [{"PERM": (float(v) if np.isfinite(v) else None)} for v in arr]


@router.post(
    "/choo",
    summary="Estimate Choo permeability",
    operation_id="estimate_choo_permeability",
)
async def estimate_perm_choo(
    inputs: PermChInputData,
) -> List[Dict[str, Optional[float]]]:
    """Estimate permeability using the Choo empirical model."""
    try:
        input_dict = inputs.model_dump()
        input_df = pd.DataFrame.from_records(input_dict["data"])
        perm = choo_permeability(
            input_df["vclay"],
            input_df["vsilt"],
            input_df["phit"],
            m=input_dict.get("m", 2.0),
            A=input_dict.get("A"),
            B=input_dict.get("B"),
            C=input_dict.get("C"),
            c_clay=input_dict.get("c_clay", 6.0),
            c_silt=input_dict.get("c_silt", 3.0),
        )
        return _perm_records(perm)
    except Exception as e:
        logger.error(f"Error in estimate_perm_choo: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post(
    "/timur",
    summary="Estimate Timur permeability",
    operation_id="estimate_timur_permeability",
)
async def estimate_perm_timur(
    inputs: PermOthersInputData,
) -> List[Dict[str, Optional[float]]]:
    """Estimate permeability using the Timur (1968) empirical equation."""
    try:
        input_dict = inputs.model_dump()
        input_df = pd.DataFrame.from_records(input_dict["data"])
        if "swirr" not in input_df.columns or input_df["swirr"].isna().all():
            raise ValueError("swirr values are required for Timur permeability.")
        perm = timur_permeability(input_df["phit"], input_df["swirr"])
        return _perm_records(perm)
    except Exception as e:
        logger.error(f"Error in estimate_perm_timur: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post(
    "/tixier",
    summary="Estimate Tixier permeability",
    operation_id="estimate_tixier_permeability",
)
async def estimate_perm_tixier(
    inputs: PermOthersInputData,
) -> List[Dict[str, Optional[float]]]:
    """Estimate permeability using the Tixier (1949) empirical correlation."""
    try:
        input_dict = inputs.model_dump()
        input_df = pd.DataFrame.from_records(input_dict["data"])
        if "swirr" not in input_df.columns or input_df["swirr"].isna().all():
            raise ValueError("swirr values are required for Tixier permeability.")
        perm = tixier_permeability(
            input_df["phit"], input_df["swirr"], C=input_dict.get("C", 250.0)
        )
        return _perm_records(perm)
    except Exception as e:
        logger.error(f"Error in estimate_perm_tixier: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post(
    "/coates",
    summary="Estimate Coates permeability",
    operation_id="estimate_coates_permeability",
)
async def estimate_perm_coates(
    inputs: PermOthersInputData,
) -> List[Dict[str, Optional[float]]]:
    """Estimate permeability using the Coates (1974) empirical correlation."""
    try:
        input_dict = inputs.model_dump()
        input_df = pd.DataFrame.from_records(input_dict["data"])
        if "swirr" not in input_df.columns or input_df["swirr"].isna().all():
            raise ValueError("swirr values are required for Coates permeability.")
        phi_col = (
            input_df["phie"].fillna(input_df["phit"])
            if "phie" in input_df.columns and input_df["phie"].notna().any()
            else input_df["phit"]
        )
        perm = coates_permeability(
            phi_col, input_df["swirr"], a=input_dict.get("a", 1.0)
        )
        return _perm_records(perm)
    except Exception as e:
        logger.error(f"Error in estimate_perm_coates: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post(
    "/morris_biggs",
    summary="Estimate Morris-Biggs permeability",
    operation_id="estimate_morris_biggs_permeability",
)
async def estimate_perm_morris_biggs(
    inputs: PermOthersInputData,
) -> List[Dict[str, Optional[float]]]:
    """Estimate permeability using the Morris-Biggs (1967) correlation."""
    try:
        input_dict = inputs.model_dump()
        input_df = pd.DataFrame.from_records(input_dict["data"])
        if "swirr" not in input_df.columns or input_df["swirr"].isna().all():
            raise ValueError("swirr values are required for Morris-Biggs permeability.")
        perm = morris_biggs_permeability(
            input_df["phit"], input_dict.get("C", 250.0), input_df["swirr"]
        )
        return _perm_records(perm)
    except Exception as e:
        logger.error(f"Error in estimate_perm_morris_biggs: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post(
    "/kozeny_carman",
    summary="Estimate Kozeny-Carman permeability",
    operation_id="estimate_kozeny_carman_permeability",
)
async def estimate_perm_kozeny_carman(
    inputs: PermOthersInputData,
) -> List[Dict[str, Optional[float]]]:
    """Estimate permeability using the Kozeny-Carman equation."""
    try:
        input_dict = inputs.model_dump()
        input_df = pd.DataFrame.from_records(input_dict["data"])
        perm = kozeny_carman_permeability(input_df["phit"], S=input_dict.get("S", 0.01))
        return _perm_records(perm)
    except Exception as e:
        logger.error(f"Error in estimate_perm_kozeny_carman: {e}")
        raise HTTPException(status_code=400, detail=str(e)) from e
