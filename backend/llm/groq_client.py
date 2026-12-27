"""Official Groq Python SDK wrapper (server-side only).

Security requirements:
- Reads GROQ_API_KEY and GROQ_MODEL strictly from environment / Settings.
- Never logs, returns, or exposes the API key.
- Raises a clear error if called while GROQ_API_KEY is missing or a placeholder.
"""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import random
import re
import time
from typing import Any

from groq import RateLimitError

from backend.config import Settings, get_settings
from backend.safety import validate_no_secret_leak


class GroqNotConfiguredError(RuntimeError):
    """Raised when a live Groq call is attempted without a valid GROQ_API_KEY."""


class GroqRateLimitError(RuntimeError):
    """Safe rate-limit result carrying only retry metadata for the API layer."""

    def __init__(self, retry_after_seconds: int | None, quota_exhausted: bool = False):
        super().__init__("Groq rate limit reached.")
        self.retry_after_seconds = retry_after_seconds
        self.quota_exhausted = quota_exhausted


def _parse_retry_seconds(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    duration_parts = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", raw.lower())
    if duration_parts:
        scales = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
        return sum(float(amount) * scales[unit] for amount, unit in duration_parts)
    try:
        retry_at = parsedate_to_datetime(raw)
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def _rate_limit_metadata(exc: RateLimitError) -> tuple[float | None, bool]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {}) or {}
    retry_values: list[float] = []
    for name in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        value = headers.get(name) or headers.get(name.title())
        parsed = _parse_retry_seconds(value)
        if parsed is not None:
            retry_values.append(parsed)

    body = getattr(exc, "body", None)
    if not isinstance(body, (dict, list)) and response is not None:
        try:
            body = response.json()
        except Exception:
            body = None

    quota_exhausted = False
    retry_keys = {"retry_after", "retry_after_seconds", "retry_after_ms"}
    quota_markers = ("insufficient_quota", "quota_exceeded", "billing_hard_limit")
    text_values = [str(exc)]

    def inspect(value: Any, parent_key: str = "") -> None:
        nonlocal quota_exhausted
        if isinstance(value, dict):
            for key, item in value.items():
                normalized_key = str(key).lower()
                if normalized_key in retry_keys:
                    parsed = _parse_retry_seconds(item)
                    if parsed is not None:
                        if normalized_key == "retry_after_ms":
                            parsed /= 1000
                        retry_values.append(parsed)
                if normalized_key in ("code", "type", "message", "reason"):
                    text_values.append(str(item))
                inspect(item, normalized_key)
        elif isinstance(value, list):
            for item in value:
                inspect(item, parent_key)

    inspect(body)
    provider_text = " ".join(text_values).lower()
    quota_exhausted = any(marker in provider_text for marker in quota_markers) or (
        "quota" in provider_text
        and any(word in provider_text for word in ("exceed", "exhaust", "billing", "insufficient"))
    )
    return (max(retry_values) if retry_values else None, quota_exhausted)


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
            max_retries=0,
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

        max_retries = max(0, self.settings.groq_rate_limit_max_retries)
        max_wait = max(0.0, self.settings.groq_rate_limit_max_wait_seconds)
        base_delay = max(0.0, self.settings.groq_rate_limit_base_delay_seconds)
        waited = 0.0

        for attempt in range(max_retries + 1):
            try:
                return client.chat.completions.create(**kwargs)
            except RateLimitError as exc:
                retry_after, quota_exhausted = _rate_limit_metadata(exc)
                remaining = max_wait - waited
                if quota_exhausted or attempt >= max_retries or remaining <= 0:
                    raise GroqRateLimitError(
                        math.ceil(retry_after) if retry_after is not None else None,
                        quota_exhausted=quota_exhausted,
                    ) from exc

                backoff_ceiling = min(base_delay * (2**attempt), remaining)
                jittered = random.uniform(0.0, backoff_ceiling) if backoff_ceiling > 0 else 0.0
                delay = max(retry_after or 0.0, jittered)
                if delay <= 0 or delay > remaining:
                    raise GroqRateLimitError(
                        math.ceil(retry_after) if retry_after is not None else None,
                        quota_exhausted=False,
                    ) from exc
                time.sleep(delay)
                waited += delay

        raise RuntimeError("Groq completion retry loop exited unexpectedly.")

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
