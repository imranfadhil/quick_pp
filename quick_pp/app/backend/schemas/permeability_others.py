from typing import List, Optional

from pydantic import BaseModel, Field


class Data(BaseModel):
    """Input record for permeability estimation (other models)."""

    phit: float = Field(..., description="Total porosity (fraction)")
    phie: Optional[float] = Field(
        None, description="Effective porosity (fraction), used by Coates when supplied"
    )
    swirr: Optional[float] = Field(
        None, description="Irreducible water saturation (fraction)"
    )


class InputData(BaseModel):
    """Input data wrapper for permeability endpoints (other models)."""

    a: float = Field(
        1.0, description="Coates constant a (or Timur multiplier if overridden)"
    )
    C: float = Field(
        250.0, description="Morris-Biggs / Tixier constant C (250 oil, 79 gas)"
    )
    S: float = Field(0.01, description="Kozeny-Carman specific surface area factor S")
    data: List[Data] = Field(
        [
            Data(phit=0.328, swirr=0.05),
            Data(phit=0.114, swirr=0.22),
            Data(phit=0.111, swirr=0.30),
            Data(phit=0.278, swirr=0.08),
            Data(phit=0.245, swirr=0.13),
            Data(phit=0.116, swirr=0.18),
            Data(phit=0.131, swirr=0.16),
            Data(phit=0.109, swirr=0.42),
            Data(phit=0.2, swirr=0.23),
            Data(phit=0.143, swirr=0.15),
        ],
        description="List of input data for permeability estimation using other models.",
    )
