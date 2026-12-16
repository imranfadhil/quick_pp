from typing import List, Literal

from pydantic import BaseModel, Field


class Data(BaseModel):
    """Formation temperature input data for a single sample."""

    tvdss: float = Field(
        ...,
        description="True vertical depth (metres for 'metric', feet for 'imperial')",
    )


class InputData(BaseModel):
    """Formation temperature input for a batch of samples, with measurement system.

    Uses the legacy fixed geothermal defaults: 32 degC + 25 degC/km (metric) or
    90 degF + 15 degF/1000 ft (imperial). Output is always formation temperature in degC.
    Prefer ``/saturation/rw_at_depth``, which takes the surface temperature and gradient.
    """

    meas_system: Literal["metric", "imperial"] = Field(
        "metric", description="Measurement system: 'metric' or 'imperial'"
    )
    data: List[Data] = Field(
        [
            Data(tvdss=4098.49),
            Data(tvdss=4098.65),
            Data(tvdss=4098.8),
            Data(tvdss=4098.95),
            Data(tvdss=4099.1),
        ],
        description="List of true vertical depths.",
    )
