"""Intelligent, context-aware fallback response generator."""

from __future__ import annotations

import re

from src.nlp.classifier import IntentPrediction
from src.nlp.preprocessor import normalize_text


_CODE_KEYWORDS = {
    "python",
    "code",
    "error",
    "exception",
    "bug",
    "stack",
    "traceback",
    "api",
    "json",
    "streamlit",
    "sklearn",
    "function",
    "class",
    "module",
    "git",
    "docker",
    "sql",
}

_HOW_WHY_PREFIXES = ("how ", "why ", "what ", "when ", "where ", "who ", "can ", "could ", "explain ")


class FallbackResponder:
    """Generates helpful, non-repetitive fallback replies when NLP/LLM do not answer."""

    def __init__(self, near_miss_threshold: float = 0.22) -> None:
        self.near_miss_threshold = near_miss_threshold
        self._last_response: str | None = None

    def generate(
        self,
        user_message: str,
        prediction: IntentPrediction | None = None,
        llm_attempted: bool = False,
    ) -> str:
        """Select a contextually appropriate fallback message."""
        normalized = normalize_text(user_message)
        if not normalized:
            return self._dedupe(
                "I did not catch any words in that message. Try asking a question or typing `help`."
            )

        tokens = set(normalized.split())
        near_miss = self._format_near_miss(prediction)

        if any(word in tokens for word in _CODE_KEYWORDS):
            base = (
                "That sounds like a technical or coding question outside my trained local intents. "
                "If you enable optional LLM mode in `.env`, I can generate detailed technical answers."
            )
            return self._dedupe(f"{base}{near_miss}")

        if normalized.startswith(_HOW_WHY_PREFIXES) or "?" in user_message:
            if llm_attempted:
                base = (
                    "I could not match your question confidently locally, and the external LLM "
                    "was temporarily unavailable."
                )
            else:
                base = (
                    "I am not completely sure about that question yet—my local TF-IDF model is "
                    "trained on a focused set of intents."
                )
            suggestion = near_miss or (
                " You can ask about my architecture, Python tips, TF-IDF classification, "
                "or enable an LLM key in `.env` for open-ended Q&A."
            )
            return self._dedupe(f"{base}{suggestion}")

        if len(tokens) <= 2:
            return self._dedupe(
                "Could you share a bit more detail? You can ask `what can you do` to see topics I know."
            )

        candidates = [
            (
                "I did not recognize a specific intent in that message. "
                "Try rephrasing, ask `help` to see supported topics, or enable LLM mode for open-ended chat."
            ),
            (
                "That topic is outside my current local intent dataset. "
                "You can expand `data/intents.json` and retrain, or enable an external LLM in `.env`."
            ),
        ]
        for option in candidates:
            full = f"{option}{near_miss}"
            if full != self._last_response:
                self._last_response = full
                return full
        return f"{candidates[0]}{near_miss}"

    def _format_near_miss(self, prediction: IntentPrediction | None) -> str:
        """Suggest close candidate intents when confidence is borderline."""
        if prediction is None or not prediction.candidates:
            return ""
        close = [
            candidate.tag.replace("_", " ")
            for candidate in prediction.candidates[:2]
            if candidate.confidence >= self.near_miss_threshold
        ]
        if not close:
            return ""
        if len(close) == 1:
            return f" (Closest topic: **{close[0]}**.)"
        return f" (Closest topics: **{close[0]}**, **{close[1]}**.)"

    def _dedupe(self, response: str) -> str:
        """Avoid returning the exact same fallback string twice in a row if possible."""
        clean = re.sub(r"\s+", " ", response).strip()
        self._last_response = clean
        return clean
