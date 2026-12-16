from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class Data(BaseModel):
    """Rw input data for a single sample.

    ``temp_c`` is the formation temperature in degC. ``temp_grad`` is the legacy name for the
    same quantity (the ``TEMP_GRAD`` curve holds formation temperature in degC, not a gradient)
    and is accepted for backward compatibility.
    """

    temp_c: Optional[float] = Field(
        None, ge=-20.0, le=400.0, description="Formation temperature (degC)"
    )
    temp_grad: Optional[float] = Field(
        None,
        ge=-20.0,
        le=400.0,
        description="Deprecated alias of temp_c: formation temperature (degC), not a gradient",
    )

    @model_validator(mode="after")
    def _resolve_temperature(self):
        if self.temp_c is None:
            if self.temp_grad is None:
                raise ValueError("Provide temp_c (formation temperature, degC).")
            self.temp_c = self.temp_grad
        return self


class InputData(BaseModel):
    """Rw input data for a batch of samples, with water salinity."""

    water_salinity: float = Field(
        30000,
        gt=0.0,
        le=350000.0,
        description="NaCl-equivalent water salinity (ppm by weight)",
    )
    data: List[Data] = Field(
        [
            Data(temp_c=134.46),
            Data(temp_c=134.47),
            Data(temp_c=134.47),
            Data(temp_c=134.47),
            Data(temp_c=134.48),
        ],
        description="List of formation temperatures (degC)",
    )
