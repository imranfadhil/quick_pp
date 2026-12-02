"""Schema for stateless Carbonate lithology API endpoint."""

from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, Field


class CarbonateDataPoint(BaseModel):
    nphi: float = Field(..., description="Neutron porosity [v/v]")
    rhob: float = Field(..., description="Bulk density [g/cc]")
    pef: Optional[float] = Field(None, description="Photoelectric factor [b/e]")
    vsh_gr: Optional[float] = Field(None, description="Shale volume from GR/CGR [v/v]")


class LithologyCarbonateInput(BaseModel):
    dry_calc_point: Tuple[float, float] = Field((0.0, 2.71))
    dry_dolo_point: Tuple[float, float] = Field((0.01, 2.87))
    dry_clay_point: Tuple[float, float] = Field((0.24, 2.78))
    fluid_point: Tuple[float, float] = Field((1.0, 1.0))
    pef_calc: float = Field(5.08, gt=0.0)
    pef_dolo: float = Field(3.14, gt=0.0)
    pef_clay: float = Field(2.2, gt=0.0)
    pef_fluid: float = Field(0.36, gt=0.0)
    model: Literal["single", "double"] = Field("double")
    method: Literal["neu_den", "den_pef"] = Field("neu_den")
    carbonate_type: Literal["limestone", "dolostone"] = Field("limestone")
    vclay_source: Literal["gamma", "neu_den"] = Field("gamma")
    linearize_pef: bool = Field(True)
    apply_clay_correction: bool = Field(True)
    data: List[CarbonateDataPoint]
