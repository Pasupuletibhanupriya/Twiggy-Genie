"""Official Groq Python SDK wrapper (server-side only).

Security requirements:
- Reads GROQ_API_KEY and GROQ_MODEL strictly from environment / Settings.
- Never logs, returns, or exposes the API key.
- Raises a clear error if called while GROQ_API_KEY is missing or a placeholder.
"""

from __future__ import annotations

from typing import Any

from backend.config import Settings, get_settings
from backend.safety import validate_no_secret_leak


class GroqNotConfiguredError(RuntimeError):
    """Raised when a live Groq call is attempted without a valid GROQ_API_KEY."""


class GroqLLMClient:
    """Thin backend-only wrapper around the official `groq.Groq` SDK client."""

    def __init__(self, settings: Settings | None = None, client: Any | None = None):
        self.settings = settings or get_settings()
        self._client = client

    @property
    def model(self) -> str:
        return self.settings.groq_model

    @property
    def is_configured(self) -> bool:
        return self._client is not None or self.settings.groq_configured

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.settings.groq_configured:
            raise GroqNotConfiguredError(
                "GROQ_API_KEY is not configured. Copy .env.example to .env and set your Groq API key."
            )
        from groq import Groq

        self._client = Groq(
            api_key=self.settings.groq_api_key,
            timeout=self.settings.groq_timeout_seconds,
        )
        return self._client

    def create_chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> Any:
        """Send a chat completion request via the official Groq SDK."""
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.settings.groq_model,
            "messages": messages,
            "temperature": self.settings.groq_temperature,
            "max_tokens": self.settings.groq_max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        return client.chat.completions.create(**kwargs)

    def sanitize_output(self, text: str | None) -> str:
        """Prevent accidental secret leakage in outbound model text."""
        return validate_no_secret_leak(text or "", self.settings.groq_api_key)

    def status(self) -> dict[str, object]:
        """Safe status metadata for health/status endpoints (no secret exposed)."""
        return {
            "provider": "groq",
            "configured": self.is_configured,
            "model": self.model,
        }
