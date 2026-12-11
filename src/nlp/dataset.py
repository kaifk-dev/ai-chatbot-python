"""Intent dataset loader and schema validator."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from src.exceptions import DatasetError


@dataclass(frozen=True)
class IntentEntry:
    """Represents a single intent category with training patterns and responses."""

    tag: str
    patterns: tuple[str, ...]
    responses: tuple[str, ...]
    description: str = ""


@dataclass(frozen=True)
class IntentDataset:
    """Validated collection of intent entries."""

    intents: tuple[IntentEntry, ...]
    version: str = "1.0.0"

    @property
    def tag_map(self) -> dict[str, IntentEntry]:
        """Return a mapping from intent tag to its entry."""
        return {entry.tag: entry for entry in self.intents}

    def training_pairs(self) -> tuple[list[str], list[str]]:
        """Flatten dataset into parallel lists of `(patterns, labels)`."""
        texts: list[str] = []
        labels: list[str] = []
        for entry in self.intents:
            for pattern in entry.patterns:
                texts.append(pattern)
                labels.append(entry.tag)
        return texts, labels


def _validate_string_list(raw_value: object, field_name: str, tag: str) -> tuple[str, ...]:
    """Validate that a JSON field is a non-empty list of non-empty strings."""
    if not isinstance(raw_value, list) or not raw_value:
        raise DatasetError(f"Intent '{tag}' must define a non-empty list for '{field_name}'.")
    cleaned: list[str] = []
    for item in raw_value:
        if not isinstance(item, str) or not item.strip():
            raise DatasetError(
                f"Intent '{tag}' contains an invalid or empty item in '{field_name}'."
            )
        cleaned.append(item.strip())
    return tuple(cleaned)


def load_intents(path: Path | str) -> IntentDataset:
    """Load and validate an intent dataset JSON file."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise DatasetError(f"Intents file not found: {dataset_path}")

    try:
        raw_content = dataset_path.read_text(encoding="utf-8")
        payload = json.loads(raw_content)
    except OSError as exc:
        raise DatasetError(f"Unable to read intents file '{dataset_path}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"Invalid JSON in intents file '{dataset_path}': {exc}") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("intents"), list):
        raise DatasetError("Intents JSON must be an object containing an 'intents' list.")

    raw_intents = payload["intents"]
    if len(raw_intents) < 2:
        raise DatasetError("Intents dataset must contain at least 2 distinct intents.")

    seen_tags: set[str] = set()
    entries: list[IntentEntry] = []

    for index, raw_item in enumerate(raw_intents):
        if not isinstance(raw_item, dict):
            raise DatasetError(f"Intent at index {index} must be a JSON object.")

        raw_tag = raw_item.get("tag")
        if not isinstance(raw_tag, str) or not raw_tag.strip():
            raise DatasetError(f"Intent at index {index} must define a non-empty 'tag' string.")
        tag = raw_tag.strip()

        if tag in seen_tags:
            raise DatasetError(f"Duplicate intent tag found: '{tag}'.")
        seen_tags.add(tag)

        patterns = _validate_string_list(raw_item.get("patterns"), "patterns", tag)
        responses = _validate_string_list(raw_item.get("responses"), "responses", tag)

        raw_desc = raw_item.get("description", "")
        description = raw_desc.strip() if isinstance(raw_desc, str) else ""

        entries.append(
            IntentEntry(
                tag=tag,
                patterns=patterns,
                responses=responses,
                description=description,
            )
        )

    version = str(payload.get("version", "1.0.0"))
    return IntentDataset(intents=tuple(entries), version=version)
