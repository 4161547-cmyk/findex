"""Configuration from the environment (12-factor, rule III): nothing path-like is hard-coded."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Read from environment variables (and a ``.env`` file in development).

    ``INDEX_PATH=/data/index.bin LOG_LEVEL=debug findex serve``
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    index_path: Path = Path("index.bin")
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)  # Render/Fly/Railway set PORT
    cache_size: int = Field(default=256, ge=0, description="query cache entries; 0 disables it (for load tests)")
    semantic: bool = Field(default=True, description="load <index>.emb.npy and the embedding model if present")
    model_cache: Path | None = Field(default=None, description="fastembed model cache directory")
    search_async: bool = Field(default=False, description="benchmark only: serve /search from an `async def` route")
