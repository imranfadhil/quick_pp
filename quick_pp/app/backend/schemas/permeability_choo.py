from typing import List, Optional

from pydantic import BaseModel, Field


class Data(BaseModel):
    """Input record for Choo permeability estimation."""

    vclay: float = Field(..., description="Volume of clay (fraction)")
    vsilt: float = Field(..., description="Volume of silt (fraction)")
    phit: float = Field(..., description="Total porosity (fraction)")


class InputData(BaseModel):
    """Input data wrapper for Choo permeability endpoint."""

    m: float = Field(2.0, description="Cementation exponent (used when B is omitted)")
    A: Optional[float] = Field(
        None, description="Choo prefactor constant A (default 1.65e7)"
    )
    B: Optional[float] = Field(
        None,
        description="Porosity exponent B; when omitted, derived as m * ((2 / C) + 1) + 2",
    )
    C: Optional[float] = Field(
        None, description="Choo pore-geometry constant C (default 1.78)"
    )
    c_clay: float = Field(6.0, description="Clay log10 attenuation coefficient")
    c_silt: float = Field(3.0, description="Silt log10 attenuation coefficient")
    data: List[Data] = Field(
        [
            Data(vclay=0.662, vsilt=0.264, phit=0.102),
            Data(vclay=0.618, vsilt=0.22, phit=0.147),
            Data(vclay=0.301, vsilt=0.187, phit=0.21),
            Data(vclay=0.684, vsilt=0.226, phit=0.098),
            Data(vclay=0.663, vsilt=0.259, phit=0.113),
            Data(vclay=0.553, vsilt=0.228, phit=0.258),
            Data(vclay=0.725, vsilt=0.129, phit=0.145),
            Data(vclay=0.806, vsilt=0.103, phit=0.108),
            Data(vclay=0.021, vsilt=0.013, phit=0.273),
            Data(vclay=0.052, vsilt=0.032, phit=0.448),
        ],
        description="List of input data for Choo permeability estimation.",
    )
