"""Core chatbot orchestration engine combining NLP, optional LLM, and fallback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, Sequence

from src.config import AppConfig
from src.exceptions import LLMClientError
from src.fallback import FallbackResponder
from src.llm_client import LLMMessage, OptionalLLMClient
from src.logger import get_logger
from src.nlp.classifier import IntentClassifier, IntentPrediction, TrainingSummary

logger = get_logger("engine")

ReplySource = Literal["nlp", "llm", "fallback", "system"]


def current_timestamp_iso() -> str:
    """Return the current local time as an ISO-8601 string with seconds precision."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def format_timestamp_display(iso_timestamp: str) -> str:
    """Format an ISO-8601 timestamp for concise display in chat bubbles."""
    try:
        parsed = datetime.fromisoformat(iso_timestamp)
        return parsed.strftime("%H:%M:%S")
    except ValueError:
        return iso_timestamp


@dataclass(frozen=True)
class ChatMessage:
    """Represents a single turn in the conversation history."""

    role: Literal["user", "assistant"]
    content: str
    timestamp: str
    source: ReplySource = "system"
    intent: str | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class BotReply:
    """Structured response produced by ChatbotEngine."""

    text: str
    source: ReplySource
    intent: str | None
    confidence: float
    similarity: float
    timestamp: str
    error_note: str | None = None


class ChatbotEngine:
    """Routes user messages through TF-IDF NLP classification, optional LLM, and fallback."""

    def __init__(
        self,
        config: AppConfig,
        classifier: IntentClassifier,
        llm_client: OptionalLLMClient | None = None,
        fallback_responder: FallbackResponder | None = None,
    ) -> None:
        self.config = config
        self.classifier = classifier
        self.llm_client = llm_client or OptionalLLMClient(config)
        self.fallback = fallback_responder or FallbackResponder()

    @classmethod
    def from_config(
        cls,
        config: AppConfig,
        force_retrain: bool = False,
    ) -> tuple[ChatbotEngine, TrainingSummary | None]:
        """Instantiate a ChatbotEngine by loading or training the intent classifier."""
        classifier, summary = IntentClassifier.load_or_train(
            intents_path=config.intents_path,
            model_path=config.model_path,
            confidence_threshold=config.confidence_threshold,
            similarity_threshold=config.similarity_threshold,
            force_retrain=force_retrain,
        )
        engine = cls(config=config, classifier=classifier)
        return engine, summary

    def retrain(self) -> TrainingSummary:
        """Retrain the underlying NLP classifier from the configured intents file."""
        classifier, summary = IntentClassifier.load_or_train(
            intents_path=self.config.intents_path,
            model_path=self.config.model_path,
            confidence_threshold=self.config.confidence_threshold,
            similarity_threshold=self.config.similarity_threshold,
            force_retrain=True,
        )
        self.classifier = classifier
        assert summary is not None
        return summary

    def update_thresholds(self, confidence_threshold: float, similarity_threshold: float) -> None:
        """Update runtime classification thresholds without retraining."""
        self.classifier.confidence_threshold = confidence_threshold
        self.classifier.similarity_threshold = similarity_threshold

    def process_message(
        self,
        user_message: str,
        history: Sequence[ChatMessage] = (),
        allow_llm: bool = True,
    ) -> BotReply:
        """Process a user message and return a structured BotReply."""
        timestamp = current_timestamp_iso()
        cleaned_input = user_message.strip() if isinstance(user_message, str) else ""

        if not cleaned_input:
            return BotReply(
                text="Please enter a non-empty message so I can help.",
                source="fallback",
                intent=None,
                confidence=0.0,
                similarity=0.0,
                timestamp=timestamp,
            )

        prediction: IntentPrediction = self.classifier.predict(cleaned_input)
        logger.debug(
            "Prediction for input (%d chars): matched=%s tag=%s conf=%.3f sim=%.3f",
            len(cleaned_input),
            prediction.matched,
            prediction.tag,
            prediction.confidence,
            prediction.similarity,
        )

        if prediction.matched and prediction.tag is not None:
            response_text = self.classifier.sample_response(prediction.tag)
            return BotReply(
                text=response_text,
                source="nlp",
                intent=prediction.tag,
                confidence=prediction.confidence,
                similarity=prediction.similarity,
                timestamp=timestamp,
            )

        llm_error_note: str | None = None
        llm_attempted = False
        if allow_llm and self.llm_client.is_available:
            llm_attempted = True
            llm_history = [
                LLMMessage(role=msg.role, content=msg.content)
                for msg in history
            ]
            try:
                llm_text = self.llm_client.generate_reply(cleaned_input, history=llm_history)
                return BotReply(
                    text=llm_text,
                    source="llm",
                    intent=None,
                    confidence=prediction.confidence,
                    similarity=prediction.similarity,
                    timestamp=timestamp,
                )
            except LLMClientError as exc:
                llm_error_note = str(exc)
                logger.warning("LLM fallback failed; using local fallback (%s)", exc)

        fallback_text = self.fallback.generate(
            cleaned_input,
            prediction=prediction,
            llm_attempted=llm_attempted,
        )
        return BotReply(
            text=fallback_text,
            source="fallback",
            intent=None,
            confidence=prediction.confidence,
            similarity=prediction.similarity,
            timestamp=timestamp,
            error_note=llm_error_note,
        )
