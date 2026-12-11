"""CLI script to train and evaluate the TF-IDF intent classification model."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from src.config import AppConfig
from src.exceptions import ChatbotError
from src.logger import get_logger, setup_logging
from src.nlp.classifier import IntentClassifier
from src.nlp.dataset import load_intents


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for model training."""
    parser = argparse.ArgumentParser(
        description="Train and persist the TF-IDF + LogisticRegression intent classifier."
    )
    parser.add_argument(
        "--intents",
        type=Path,
        default=None,
        help="Path to intents JSON file (defaults to INTENTS_PATH from config).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path where the trained model artifact should be saved.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute model training and report validation results."""
    args = parse_args(argv)
    config = AppConfig.from_env()
    setup_logging(level=config.log_level, log_file=config.log_file)
    logger = get_logger("train")

    intents_path = args.intents or config.intents_path
    output_path = args.output or config.model_path

    try:
        dataset = load_intents(intents_path)
        classifier = IntentClassifier(
            confidence_threshold=config.confidence_threshold,
            similarity_threshold=config.similarity_threshold,
        )
        summary = classifier.fit(dataset)
        saved_path = classifier.save(output_path)
    except ChatbotError as exc:
        logger.error("Training failed: %s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    cv_display = (
        f"{summary.cv_accuracy:.4f} ({summary.cv_folds}-fold CV)"
        if summary.cv_accuracy is not None
        else "N/A"
    )
    print(
        f"Training complete.\n"
        f"  Intents:           {summary.num_intents}\n"
        f"  Training patterns: {summary.num_patterns}\n"
        f"  Training accuracy: {summary.training_accuracy:.4f}\n"
        f"  Cross-validation:  {cv_display}\n"
        f"  Saved artifact:    {saved_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
