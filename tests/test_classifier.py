"""Unit tests for the TF-IDF + LogisticRegression intent classifier."""

from pathlib import Path

import pytest

from src.exceptions import ModelNotTrainedError
from src.nlp.classifier import IntentClassifier
from src.nlp.dataset import load_intents


def test_predict_before_fit_raises() -> None:
    classifier = IntentClassifier()
    with pytest.raises(ModelNotTrainedError):
        classifier.predict("hello")


def test_fit_predict_and_save_roundtrip(tmp_path: Path) -> None:
    dataset = load_intents(Path("data/intents.json"))
    classifier = IntentClassifier(confidence_threshold=0.35, similarity_threshold=0.15)
    summary = classifier.fit(dataset)

    assert summary.num_intents == len(dataset.intents)
    assert summary.training_accuracy >= 0.90

    greeting_pred = classifier.predict("hello there")
    assert greeting_pred.matched is True
    assert greeting_pred.tag == "greeting"
    assert greeting_pred.confidence >= 0.35

    out_of_scope = classifier.predict("quantum entanglement thermodynamics superconductor")
    assert out_of_scope.matched is False
    assert out_of_scope.tag is None

    model_file = tmp_path / "model.joblib"
    classifier.save(model_file)
    reloaded = IntentClassifier.load(model_file)
    reloaded_pred = reloaded.predict("explain your architecture")
    assert reloaded_pred.matched is True
    assert reloaded_pred.tag == "architecture"


def test_empty_input_returns_unmatched() -> None:
    dataset = load_intents(Path("data/intents.json"))
    classifier = IntentClassifier()
    classifier.fit(dataset)

    pred = classifier.predict("   !!!")
    assert pred.matched is False
    assert pred.tag is None
    assert pred.confidence == 0.0
