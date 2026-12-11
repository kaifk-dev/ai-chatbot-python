"""Unit tests for intent dataset loading and validation."""

import json
from pathlib import Path

import pytest

from src.exceptions import DatasetError
from src.nlp.dataset import load_intents


def test_load_sample_dataset_succeeds() -> None:
    dataset = load_intents(Path("data/intents.json"))
    assert len(dataset.intents) >= 10
    texts, labels = dataset.training_pairs()
    assert len(texts) == len(labels)
    assert len(texts) > len(dataset.intents)


def test_load_missing_file_raises_dataset_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        load_intents(tmp_path / "missing.json")


def test_load_invalid_json_raises_dataset_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(DatasetError, match="Invalid JSON"):
        load_intents(bad_file)


def test_duplicate_tags_raise_dataset_error(tmp_path: Path) -> None:
    payload = {
        "intents": [
            {"tag": "dup", "patterns": ["hi"], "responses": ["hello"]},
            {"tag": "dup", "patterns": ["hey"], "responses": ["hi"]},
        ]
    }
    dup_file = tmp_path / "dup.json"
    dup_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DatasetError, match="Duplicate intent tag"):
        load_intents(dup_file)


def test_empty_patterns_raise_dataset_error(tmp_path: Path) -> None:
    payload = {
        "intents": [
            {"tag": "a", "patterns": [], "responses": ["hello"]},
            {"tag": "b", "patterns": ["bye"], "responses": ["cya"]},
        ]
    }
    bad_file = tmp_path / "empty_patterns.json"
    bad_file.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DatasetError, match="non-empty list"):
        load_intents(bad_file)
