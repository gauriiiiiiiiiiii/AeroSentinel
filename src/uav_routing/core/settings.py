from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(env_prefix="UAV_", env_file=".env", extra="ignore")

    env: str = "dev"
    seed: int = 42

    sequence_length: int = Field(default=16, ge=4, le=512)
    prediction_horizon: int = Field(default=5, ge=1, le=120)

    model_name: str = "tcn"
    model_path: str = "artifacts/models/tcn.pt"

    mlflow_tracking_uri: str = "mlruns"

    api_host: str = "0.0.0.0"
    api_port: int = 8000


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
