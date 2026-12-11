"""Integration tests for ChatbotEngine routing across NLP, LLM, and fallback."""

from pathlib import Path

from src.config import AppConfig
from src.engine import ChatMessage, ChatbotEngine
from src.exceptions import LLMClientError
from src.nlp.classifier import IntentClassifier
from src.nlp.dataset import load_intents


class _FakeLLMClient:
    def __init__(self, available: bool = True, reply: str = "LLM answer", fail: bool = False) -> None:
        self.is_available = available
        self._reply = reply
        self._fail = fail

    def generate_reply(self, user_message: str, history=()) -> str:
        if self._fail:
            raise LLMClientError("simulated failure")
        return self._reply


def _build_engine(tmp_path: Path, llm_client=None) -> ChatbotEngine:
    config = AppConfig(
        intents_path=Path("data/intents.json"),
        model_path=tmp_path / "model.joblib",
        confidence_threshold=0.40,
        similarity_threshold=0.15,
    )
    dataset = load_intents(config.intents_path)
    classifier = IntentClassifier(
        confidence_threshold=config.confidence_threshold,
        similarity_threshold=config.similarity_threshold,
    )
    classifier.fit(dataset)
    return ChatbotEngine(config=config, classifier=classifier, llm_client=llm_client)


def test_engine_routes_matched_intent_to_nlp(tmp_path: Path) -> None:
    engine = _build_engine(tmp_path, llm_client=_FakeLLMClient(available=True))
    reply = engine.process_message("hello")
    assert reply.source == "nlp"
    assert reply.intent == "greeting"
    assert reply.text


def test_engine_routes_unmatched_query_to_llm_when_enabled(tmp_path: Path) -> None:
    engine = _build_engine(tmp_path, llm_client=_FakeLLMClient(available=True, reply="From LLM"))
    history = [
        ChatMessage(role="user", content="hi", timestamp="2026-01-01T10:00:00+00:00")
    ]
    reply = engine.process_message(
        "Explain general relativity in simple terms",
        history=history,
        allow_llm=True,
    )
    assert reply.source == "llm"
    assert reply.text == "From LLM"


def test_engine_falls_back_gracefully_when_llm_fails(tmp_path: Path) -> None:
    engine = _build_engine(tmp_path, llm_client=_FakeLLMClient(available=True, fail=True))
    reply = engine.process_message("Explain general relativity in simple terms")
    assert reply.source == "fallback"
    assert reply.error_note == "simulated failure"
    assert "unavailable" in reply.text.lower()


def test_engine_handles_blank_input(tmp_path: Path) -> None:
    engine = _build_engine(tmp_path, llm_client=_FakeLLMClient(available=False))
    reply = engine.process_message("   ")
    assert reply.source == "fallback"
    assert "non-empty" in reply.text.lower()
