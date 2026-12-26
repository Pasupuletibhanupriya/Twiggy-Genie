"""Application configuration loaded securely from environment variables and local .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Load local .env if present; never overrides variables already set in the shell.
load_dotenv(PROJECT_ROOT / ".env", override=False)

_PLACEHOLDER_KEYS = {
    "",
    "your_groq_api_key_here",
    "replace_with_your_groq_api_key",
    "changeme",
}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    groq_temperature: float
    groq_max_tokens: int
    groq_timeout_seconds: float
    dataset_dir: Path
    database_path: Path
    avg_delivery_speed_kmph: float
    eta_buffer_minutes: int
    high_value_order_threshold_inr: int = 2000
    confirmation_ttl_seconds: int = 300
    auth_token_ttl_seconds: int = 86400
    max_tool_iterations: int = 6

    @property
    def groq_configured(self) -> bool:
        """True only when a non-placeholder GROQ_API_KEY is available."""
        key = self.groq_api_key.strip()
        return key.lower() not in _PLACEHOLDER_KEYS

    def safe_llm_status(self) -> dict[str, object]:
        """Public-safe LLM status metadata — NEVER includes GROQ_API_KEY."""
        return {
            "provider": "groq",
            "configured": self.groq_configured,
            "model": self.groq_model,
        }


def get_settings() -> Settings:
    """Build settings dynamically from the current process environment."""
    dataset_raw = os.getenv(
        "DATASET_DIR",
        r"C:\Users\pasup\Downloads\1797832421911-twiggy_genie_v1\twiggy_genie_v1",
    )
    db_raw = os.getenv("DATABASE_PATH", str(PROJECT_ROOT / "data" / "twiggy_genie.db"))
    db_path = Path(db_raw)
    if not db_path.is_absolute():
        db_path = (PROJECT_ROOT / db_path).resolve()

    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
        groq_temperature=_env_float("GROQ_TEMPERATURE", 0.2),
        groq_max_tokens=_env_int("GROQ_MAX_TOKENS", 1024),
        groq_timeout_seconds=_env_float("GROQ_TIMEOUT_SECONDS", 30.0),
        dataset_dir=Path(dataset_raw),
        database_path=db_path,
        avg_delivery_speed_kmph=_env_float("AVG_DELIVERY_SPEED_KMPH", 22.0),
        eta_buffer_minutes=_env_int("ETA_BUFFER_MINUTES", 5),
        high_value_order_threshold_inr=_env_int("HIGH_VALUE_ORDER_THRESHOLD_INR", 2000),
        confirmation_ttl_seconds=_env_int("CONFIRMATION_TTL_SECONDS", 300),
        auth_token_ttl_seconds=_env_int("AUTH_TOKEN_TTL_SECONDS", 86400),
        max_tool_iterations=_env_int("MAX_TOOL_ITERATIONS", 6),
    )
