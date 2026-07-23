from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    # A window of telemetry frames: [[rssi, snr, distance_m], ...]
    sequence: list[list[float]] = Field(min_length=1)


class PredictResponse(BaseModel):
    # Allow "model_"-prefixed fields without pydantic's protected-namespace warning.
    model_config = ConfigDict(protected_namespaces=())

    source: str
    target: str
    failure_probability: float
    reliability: float
    model_name: str
    model_loaded: bool
