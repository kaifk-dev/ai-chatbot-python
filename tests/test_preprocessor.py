"""Unit tests for text preprocessing utilities."""

from src.nlp.preprocessor import normalize_text, tokenize


def test_normalize_expands_contractions_and_strips_punctuation() -> None:
    assert normalize_text("What's up? I don't know!") == "what is up i do not know"


def test_normalize_handles_curly_apostrophe() -> None:
    assert normalize_text("It’s working great!") == "it is working great"


def test_normalize_handles_empty_and_whitespace() -> None:
    assert normalize_text("   \t\n  ") == ""
    assert normalize_text("...!!!") == ""


def test_tokenize_splits_normalized_tokens() -> None:
    assert tokenize("Hello, Python 3.12!") == ["hello", "python", "3", "12"]
    assert tokenize("") == []
