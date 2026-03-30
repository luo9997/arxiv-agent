"""Configuration management via environment variables."""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key, "")
    if not val:
        return default
    return val.lower() in ("1", "true", "yes")


@dataclass(frozen=True)
class LLMConfig:
    """LLM provider settings."""
    api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))
    base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "https://api.openai.com/v1"))
    model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-4o-mini"))
    timeout: int = int(_env("LLM_TIMEOUT", "120"))
    max_retries: int = int(_env("LLM_MAX_RETRIES", "3"))


@dataclass(frozen=True)
class ServerConfig:
    host: str = field(default_factory=lambda: _env("HOST", "0.0.0.0"))
    port: int = int(_env("PORT", "8000"))
    reload: bool = field(default_factory=lambda: _env_bool("RELOAD", True))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "info"))


@dataclass(frozen=True)
class AppConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    debug: bool = field(default_factory=lambda: _env_bool("DEBUG", False))


# Singleton
config = AppConfig()
