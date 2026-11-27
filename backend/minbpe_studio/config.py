"""Configuration settings for minbpe-fast-studio."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

TRAIN_MAX_INPUT_BYTES = 120_000
STREAM_MAX_TOKEN_IDS = 10_000


class StudioSettings(BaseSettings):
    """Runtime server settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="MINBPE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173"
    sealed_benchmark_dir: str = "../_sealed_benchmarks/minbpe-fast-studio"
    max_input_bytes: int = Field(default=524_288, ge=1024, le=8_388_608)
    chunk_cache_size: int = Field(default=16_384, ge=64, le=200_000)

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, value: str) -> str:
        """Allow only explicit, serialized HTTP or HTTPS origins."""
        for origin in (part.strip() for part in value.split(",") if part.strip()):
            try:
                parsed = urlsplit(origin)
                host = parsed.hostname
                port = parsed.port
            except ValueError:
                raise ValueError("CORS requires explicit HTTP(S) origins") from None
            if (
                not origin.isascii()
                or any(ch.isspace() or ch in "*\\?#@" for ch in origin)
                or not host
                or parsed.scheme not in {"http", "https"}
                or parsed.path
                or port == 0
                or origin != f"{parsed.scheme}://{parsed.netloc}"
            ):
                raise ValueError("CORS requires explicit HTTP(S) origins")
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        """Return clean CORS allow-list."""
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def repo_root(self) -> Path:
        """Resolve repository root cleanly."""
        return Path(__file__).resolve().parents[2]

    def resolved_metrics_path(self) -> Path:
        """Return path to docs/test_metrics.json."""
        return (self.repo_root / "docs" / "test_metrics.json").resolve()


@lru_cache(maxsize=1)
def get_settings() -> StudioSettings:
    """Return cached runtime studio settings."""
    return StudioSettings()
