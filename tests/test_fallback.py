"""Unit tests for the intelligent fallback responder."""

from src.fallback import FallbackResponder
from src.nlp.classifier import IntentCandidate, IntentPrediction


def test_fallback_handles_empty_message() -> None:
    responder = FallbackResponder()
    reply = responder.generate("!!!")
    assert "did not catch any words" in reply.lower()


def test_fallback_detects_technical_query_and_near_miss() -> None:
    responder = FallbackResponder()
    prediction = IntentPrediction(
        tag=None,
        confidence=0.30,
        similarity=0.10,
        matched=False,
        candidates=(IntentCandidate(tag="python_tips", confidence=0.30),),
    )
    reply = responder.generate("How do I fix a Python traceback error?", prediction=prediction)
    assert "technical" in reply.lower()
    assert "python tips" in reply.lower()


def test_fallback_avoids_identical_consecutive_replies() -> None:
    responder = FallbackResponder()
    first = responder.generate("random unrelated phrase about weather forecast")
    second = responder.generate("another random unrelated phrase about weather forecast")
    assert first != second
