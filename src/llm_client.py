"""Optional OpenAI-compatible LLM API client using environment configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import httpx

from src.config import AppConfig
from src.exceptions import LLMClientError
from src.logger import get_logger

logger = get_logger("llm_client")


@dataclass(frozen=True)
class LLMMessage:
    """Minimal chat turn representation sent to an LLM endpoint."""

    role: str
    content: str


class OptionalLLMClient:
    """Client for OpenAI-compatible Chat Completions APIs."""

    def __init__(self, config: AppConfig, http_client: httpx.Client | None = None) -> None:
        self.config = config
        self._external_client = http_client

    @property
    def is_available(self) -> bool:
        """Return True when LLM integration is enabled and configured with an API key."""
        return self.config.is_llm_configured

    def generate_reply(
        self,
        user_message: str,
        history: Sequence[LLMMessage] = (),
    ) -> str:
        """Request a completion from the configured LLM endpoint."""
        if not self.is_available:
            raise LLMClientError("LLM client is not enabled or API key is missing.")

        endpoint = f"{self.config.llm_base_url}/chat/completions"
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.config.llm_system_prompt}
        ]

        max_turns = self.config.llm_max_history_turns
        if max_turns > 0 and history:
            recent = list(history)[-max_turns * 2 :]
            for item in recent:
                if item.role in {"user", "assistant"} and item.content.strip():
                    messages.append({"role": item.role, "content": item.content.strip()})

        messages.append({"role": "user", "content": user_message})

        payload = {
            "model": self.config.llm_model,
            "messages": messages,
            "temperature": self.config.llm_temperature,
            "max_tokens": self.config.llm_max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.config.llm_api_key}",
            "Content-Type": "application/json",
        }

        try:
            if self._external_client is not None:
                response = self._external_client.post(
                    endpoint,
                    json=payload,
                    headers=headers,
                    timeout=self.config.llm_timeout_seconds,
                )
            else:
                with httpx.Client(timeout=self.config.llm_timeout_seconds) as client:
                    response = client.post(endpoint, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            logger.warning("LLM request timed out after %.1fs.", self.config.llm_timeout_seconds)
            raise LLMClientError("The LLM service timed out.") from exc
        except httpx.HTTPError as exc:
            logger.warning("LLM HTTP transport error: %s", exc.__class__.__name__)
            raise LLMClientError("Network error while contacting the LLM service.") from exc

        if response.status_code >= 400:
            logger.warning("LLM API returned HTTP status %d.", response.status_code)
            raise LLMClientError(f"LLM service returned HTTP {response.status_code}.")

        try:
            data = response.json()
            choices = data["choices"]
            if not choices:
                raise KeyError("choices is empty")
            content = choices[0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty assistant message")
            return content.strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            logger.warning("Unexpected LLM response schema: %s", exc)
            raise LLMClientError("Received an invalid response format from the LLM service.") from exc
