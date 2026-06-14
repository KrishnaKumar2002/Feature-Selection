from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Feature Selection Service"
    app_version: str = "0.1.0"
    environment: str = "local"
    log_level: str = "INFO"
    max_rows: int = Field(default=200000, ge=1000)
    max_columns: int = Field(default=5000, ge=1)
    random_state: int = 42


@lru_cache
def get_settings() -> Settings:
    return Settings()

