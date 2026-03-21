"""
main/backend/core/config.py
─────────────────────────────────────────────────────────────────────────────
Single source of truth for all runtime configuration.
Values are loaded from the .env file sitting next to main/ at
  `main/.env`
and from actual environment variables (env vars win over the file).

Usage anywhere in the backend:
    from backend.core.config import settings
    settings.GITHUB_PAT
    settings.LLM_BASE_URL
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

# Resolve path to main/.env relative to this file:
#   this file is  main/backend/core/config.py  →  3 parents up = main/
_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ── GitHub ────────────────────────────────────────────────────────────
    GITHUB_PAT: str = ""

    # ── LLM ──────────────────────────────────────────────────────────────
    LLM_BASE_URL: str = "http://127.0.0.1:1234/v1"
    LLM_API_KEY: str = "local"
    LLM_MODEL: str = "qwen3-2b"

    # ── Server ────────────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8080

    # ── CORS (comma-separated origins, or "*" for dev) ────────────────────
    CORS_ORIGINS: str = "*"

    @property
    def cors_origins_list(self) -> list[str]:
        """Return CORS_ORIGINS as a parsed list."""
        return [o.strip() for o in self.CORS_ORIGINS.split(",")]


# ── Module-level singleton ─────────────────────────────────────────────────
settings = Settings()
