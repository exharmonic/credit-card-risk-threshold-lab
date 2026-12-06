from typing import Annotated

from pydantic import BaseModel, Field

Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class CompareRequest(BaseModel):
    thresholds: list[Probability] = Field(
        min_length=2, max_length=5, default=[0.37, 0.50]
    )
    capacity_rate: float = Field(gt=0.0, le=1.0, default=0.15)
