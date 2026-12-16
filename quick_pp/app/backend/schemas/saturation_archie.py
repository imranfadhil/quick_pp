from typing import List

from pydantic import BaseModel, Field


class Data(BaseModel):
    """Archie saturation input data for a single sample."""

    rt: float = Field(..., gt=0.0, description="True resistivity (ohm.m)")
    rw: float = Field(
        ..., gt=0.0, description="Water resistivity at formation temperature (ohm.m)"
    )
    phit: float = Field(..., gt=0.0, le=1.0, description="Total porosity (v/v)")
    a: float = Field(1.0, gt=0.0, le=5.0, description="Tortuosity factor a")
    m: float = Field(2.0, ge=1.0, le=5.0, description="Cementation exponent m")
    n: float = Field(2.0, ge=1.0, le=5.0, description="Saturation exponent n")


class InputData(BaseModel):
    """Archie saturation input data for a batch of samples."""

    data: List[Data] = Field(
        [
            Data(rt=1.834, rw=0.343, phit=0.141),
            Data(rt=1.955, rw=0.343, phit=0.152),
            Data(rt=2.833, rw=0.335, phit=0.198),
            Data(rt=3.469, rw=0.334, phit=0.192),
            Data(rt=3.788, rw=0.337, phit=0.108),
            Data(rt=8.11, rw=0.332, phit=0.191),
            Data(rt=2.315, rw=0.338, phit=0.167),
            Data(rt=1.827, rw=0.343, phit=0.151),
            Data(rt=2.654, rw=0.336, phit=0.115),
            Data(rt=3.628, rw=0.334, phit=0.198),
        ],
        description="List of input data for Archie saturation calculation.",
    )
