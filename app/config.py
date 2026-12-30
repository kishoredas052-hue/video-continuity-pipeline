"""Centralized environment configuration safe for Render.com deployment."""

from functools import lru_cache
from typing import Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables (and optional .env)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Video Continuity Pipeline"
    app_version: str = "0.1.0"
    environment: str = Field(default="development")
    log_level: str = Field(default="INFO")

    # Layer 3: Gemini API credentials (never logged or returned in responses)
    gemini_api_key: Optional[SecretStr] = Field(default=None)
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_thinking_level: Optional[str] = Field(default="minimal")
    gemini_timeout_seconds: float = Field(default=90.0, gt=0.0, le=300.0)
    gemini_allow_fallback_without_key: Optional[bool] = Field(
        default=None,
        description="If None, defaults to True outside production and False in production.",
    )

    # Layer 4: Rendering engine credentials & defaults
    veo_api_key: Optional[SecretStr] = Field(default=None)
    veo_model: str = Field(default="gemini-omni-1.2-flash")
    kling_api_key: Optional[SecretStr] = Field(default=None)
    kling_api_base_url: str = Field(default="https://api.klingai.com")
    kling_model: str = Field(default="kling-v1-6")
    render_allow_fallback_without_key: Optional[bool] = Field(
        default=None,
        description="If None, defaults to True outside production and False in production.",
    )
    render_poll_interval_seconds: float = Field(default=3.0, gt=0.0, le=60.0)
    render_timeout_seconds: float = Field(default=120.0, gt=0.0, le=900.0)
    mock_render_delay_seconds: float = Field(default=0.05, ge=0.0, le=10.0)
    max_video_download_bytes: int = Field(default=50 * 1024 * 1024, gt=0)  # 50 MiB
    media_storage_dir: str = Field(default="/tmp/video_pipeline_media")

    # CORS: comma-separated origins for mobile/web clients
    allowed_origins: str = Field(
        default="http://localhost:3000,http://localhost:5173"
    )

    # Guardrails for mobile uploads on free/small Render instances
    max_request_body_bytes: int = Field(default=15 * 1024 * 1024, gt=0)  # 15 MiB
    max_reference_frame_bytes: int = Field(default=10 * 1024 * 1024, gt=0)  # 10 MiB
    allow_http_reference_urls: bool = Field(default=False)
    frame_fetch_timeout_seconds: float = Field(default=15.0, gt=0.0, le=60.0)

    @property
    def allow_missing_key_fallback(self) -> bool:
        if self.gemini_allow_fallback_without_key is not None:
            return self.gemini_allow_fallback_without_key
        return not self.is_production

    @property
    def allow_render_mock_fallback(self) -> bool:
        if self.render_allow_fallback_without_key is not None:
            return self.render_allow_fallback_without_key
        return not self.is_production

    @property
    def effective_veo_api_key(self) -> Optional[str]:
        """Use dedicated VEO_API_KEY if set, otherwise fall back to GEMINI_API_KEY."""
        if self.veo_api_key and self.veo_api_key.get_secret_value().strip():
            return self.veo_api_key.get_secret_value().strip()
        if self.gemini_api_key and self.gemini_api_key.get_secret_value().strip():
            return self.gemini_api_key.get_secret_value().strip()
        return None

    @property
    def is_veo_configured(self) -> bool:
        return self.effective_veo_api_key is not None

    @property
    def is_kling_configured(self) -> bool:
        return bool(self.kling_api_key and self.kling_api_key.get_secret_value().strip())

    @property
    def cors_origins(self) -> list[str]:
        origins = [o.strip() for o in self.allowed_origins.split(",") if o.strip()]
        return origins

    @property
    def is_gemini_configured(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
