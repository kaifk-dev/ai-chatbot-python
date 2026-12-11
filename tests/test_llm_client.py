"""Unit tests for the optional OpenAI-compatible LLM client."""

import json

import httpx
import pytest

from src.config import AppConfig
from src.exceptions import LLMClientError
from src.llm_client import LLMMessage, OptionalLLMClient


def _llm_config(enabled: bool = True, api_key: str = "test-key") -> AppConfig:
    return AppConfig(
        llm_enabled=enabled,
        llm_api_key=api_key,
        llm_base_url="https://api.example.com/v1",
        llm_model="test-model",
        llm_max_history_turns=1,
    )


def test_disabled_client_raises_error() -> None:
    client = OptionalLLMClient(_llm_config(enabled=False, api_key=""))
    assert client.is_available is False
    with pytest.raises(LLMClientError, match="not enabled"):
        client.generate_reply("Hello")


def test_generate_reply_success_and_history_window() -> None:
    captured_payload: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        captured_payload.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Mocked LLM reply."}}]},
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = OptionalLLMClient(_llm_config(), http_client=http_client)
        history = [
            LLMMessage(role="user", content="older message"),
            LLMMessage(role="assistant", content="older answer"),
            LLMMessage(role="user", content="recent question"),
            LLMMessage(role="assistant", content="recent answer"),
        ]
        reply = client.generate_reply("Follow up", history=history)

    assert reply == "Mocked LLM reply."
    sent_roles = [m["role"] for m in captured_payload["messages"]]
    assert sent_roles == ["system", "user", "assistant", "user"]
    assert captured_payload["messages"][1]["content"] == "recent question"


def test_generate_reply_http_error_raises_llm_client_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"error": "bad gateway"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = OptionalLLMClient(_llm_config(), http_client=http_client)
        with pytest.raises(LLMClientError, match="HTTP 502"):
            client.generate_reply("Hello")


def test_generate_reply_timeout_raises_llm_client_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = OptionalLLMClient(_llm_config(), http_client=http_client)
        with pytest.raises(LLMClientError, match="timed out"):
            client.generate_reply("Hello")
