"""TF-IDF and scikit-learn intent classifier with confidence and similarity gating."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path
import random
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, make_pipeline

from src.exceptions import DatasetError, ModelNotTrainedError
from src.logger import get_logger
from src.nlp.dataset import IntentDataset, IntentEntry, load_intents
from src.nlp.preprocessor import normalize_text

logger = get_logger("nlp.classifier")


@dataclass(frozen=True)
class IntentCandidate:
    """A single candidate intent prediction."""

    tag: str
    confidence: float


@dataclass(frozen=True)
class IntentPrediction:
    """Full prediction output for a user message."""

    tag: str | None
    confidence: float
    similarity: float
    matched: bool
    candidates: tuple[IntentCandidate, ...]


@dataclass(frozen=True)
class TrainingSummary:
    """Summary metrics produced after fitting the intent classifier."""

    num_intents: int
    num_patterns: int
    training_accuracy: float
    cv_accuracy: float | None
    cv_folds: int | None
    model_path: Path | None = None


class IntentClassifier:
    """Intent classifier combining TF-IDF features, Logistic Regression, and cosine gating."""

    def __init__(
        self,
        confidence_threshold: float = 0.45,
        similarity_threshold: float = 0.20,
        random_state: int = 42,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.similarity_threshold = similarity_threshold
        self.random_state = random_state

        self._vectorizer: FeatureUnion | None = None
        self._classifier: LogisticRegression | None = None
        self._train_matrix: Any = None
        self._intent_map: dict[str, IntentEntry] = {}
        self._is_trained: bool = False

    @property
    def is_trained(self) -> bool:
        """Return whether the classifier has been fitted or loaded."""
        return self._is_trained

    @property
    def intent_tags(self) -> list[str]:
        """Return sorted list of known intent tags."""
        return sorted(self._intent_map.keys())

    @staticmethod
    def _build_vectorizer() -> FeatureUnion:
        """Build a combined word + character-ngram TF-IDF feature extractor."""
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        preprocessor=normalize_text,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=1,
                        strip_accents="unicode",
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        preprocessor=normalize_text,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        min_df=1,
                        strip_accents="unicode",
                    ),
                ),
            ]
        )

    def _build_classifier(self) -> LogisticRegression:
        """Construct LogisticRegression using `alpha` on sklearn >= 1.10 or `C` on older versions."""
        params = inspect.signature(LogisticRegression.__init__).parameters
        reg_kwargs = {"alpha": 0.2} if "alpha" in params else {"C": 5.0}
        return LogisticRegression(
            **reg_kwargs,
            max_iter=1000,
            class_weight="balanced",
            random_state=self.random_state,
        )

    def fit(self, dataset: IntentDataset) -> TrainingSummary:
        """Train the TF-IDF vectorizer and LogisticRegression classifier on a dataset."""
        texts, labels = dataset.training_pairs()
        if len(set(labels)) < 2:
            raise DatasetError("Training requires at least 2 distinct intent classes.")

        normalized_texts = [normalize_text(text) for text in texts]
        if any(not text for text in normalized_texts):
            raise DatasetError("Dataset contains patterns that become empty after normalization.")

        vectorizer = self._build_vectorizer()
        feature_matrix = vectorizer.fit_transform(texts)

        classifier = self._build_classifier()
        classifier.fit(feature_matrix, labels)

        train_preds = classifier.predict(feature_matrix)
        training_accuracy = float(np.mean(train_preds == np.array(labels)))

        cv_accuracy: float | None = None
        cv_folds: int | None = None
        min_class_count = min(labels.count(tag) for tag in set(labels))
        if min_class_count >= 2:
            n_splits = min(5, min_class_count)
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            cv_pipeline = make_pipeline(self._build_vectorizer(), self._build_classifier())
            scores = cross_val_score(cv_pipeline, texts, labels, cv=cv, scoring="accuracy")
            cv_accuracy = float(np.mean(scores))
            cv_folds = n_splits

        self._vectorizer = vectorizer
        self._classifier = classifier
        self._train_matrix = feature_matrix
        self._intent_map = dataset.tag_map
        self._is_trained = True

        logger.info(
            "Trained IntentClassifier on %d intents (%d patterns). Train acc: %.3f, CV acc: %s",
            len(dataset.intents),
            len(texts),
            training_accuracy,
            f"{cv_accuracy:.3f} ({cv_folds}-fold)" if cv_accuracy is not None else "n/a",
        )

        return TrainingSummary(
            num_intents=len(dataset.intents),
            num_patterns=len(texts),
            training_accuracy=training_accuracy,
            cv_accuracy=cv_accuracy,
            cv_folds=cv_folds,
        )

    def predict(self, text: str, top_k: int = 3) -> IntentPrediction:
        """Predict the intent of a user message and report confidence and similarity."""
        if not self._is_trained or self._vectorizer is None or self._classifier is None:
            raise ModelNotTrainedError("IntentClassifier must be trained or loaded before predict().")

        cleaned = normalize_text(text)
        if not cleaned:
            return IntentPrediction(
                tag=None,
                confidence=0.0,
                similarity=0.0,
                matched=False,
                candidates=(),
            )

        query_vec = self._vectorizer.transform([cleaned])
        similarities = cosine_similarity(query_vec, self._train_matrix).ravel()
        max_similarity = float(np.max(similarities)) if similarities.size > 0 else 0.0

        probabilities = self._classifier.predict_proba(query_vec)[0]
        classes = self._classifier.classes_

        sorted_indices = np.argsort(probabilities)[::-1][: max(1, top_k)]
        candidates = tuple(
            IntentCandidate(tag=str(classes[idx]), confidence=float(probabilities[idx]))
            for idx in sorted_indices
        )

        best = candidates[0]
        matched = (
            best.confidence >= self.confidence_threshold
            and max_similarity >= self.similarity_threshold
        )

        return IntentPrediction(
            tag=best.tag if matched else None,
            confidence=best.confidence,
            similarity=max_similarity,
            matched=matched,
            candidates=candidates,
        )

    def sample_response(self, tag: str, rng: random.Random | None = None) -> str:
        """Select a response string for a matched intent tag."""
        entry = self._intent_map.get(tag)
        if entry is None:
            raise KeyError(f"Unknown intent tag: '{tag}'")
        chooser = rng if rng is not None else random
        return chooser.choice(entry.responses)

    def get_intent_entry(self, tag: str) -> IntentEntry | None:
        """Return the IntentEntry metadata for a given tag, if known."""
        return self._intent_map.get(tag)

    def save(self, path: Path | str) -> Path:
        """Persist the trained classifier state to disk using joblib."""
        if not self._is_trained:
            raise ModelNotTrainedError("Cannot save an untrained IntentClassifier.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "vectorizer": self._vectorizer,
            "classifier": self._classifier,
            "train_matrix": self._train_matrix,
            "intent_map": self._intent_map,
            "confidence_threshold": self.confidence_threshold,
            "similarity_threshold": self.similarity_threshold,
            "random_state": self.random_state,
        }
        joblib.dump(artifact, target)
        logger.info("Saved trained intent model to %s", target)
        return target

    @classmethod
    def load(
        cls,
        path: Path | str,
        confidence_threshold: float | None = None,
        similarity_threshold: float | None = None,
    ) -> IntentClassifier:
        """Load a previously saved IntentClassifier artifact from disk."""
        target = Path(path)
        if not target.exists():
            raise ModelNotTrainedError(f"Saved model artifact not found: {target}")

        artifact = joblib.load(target)
        instance = cls(
            confidence_threshold=(
                confidence_threshold
                if confidence_threshold is not None
                else float(artifact.get("confidence_threshold", 0.45))
            ),
            similarity_threshold=(
                similarity_threshold
                if similarity_threshold is not None
                else float(artifact.get("similarity_threshold", 0.20))
            ),
            random_state=int(artifact.get("random_state", 42)),
        )
        instance._vectorizer = artifact["vectorizer"]
        instance._classifier = artifact["classifier"]
        instance._train_matrix = artifact["train_matrix"]
        instance._intent_map = artifact["intent_map"]
        instance._is_trained = True
        logger.info("Loaded trained intent model from %s", target)
        return instance

    @classmethod
    def load_or_train(
        cls,
        intents_path: Path | str,
        model_path: Path | str,
        confidence_threshold: float = 0.45,
        similarity_threshold: float = 0.20,
        force_retrain: bool = False,
    ) -> tuple[IntentClassifier, TrainingSummary | None]:
        """Load an existing model artifact or train from the dataset and persist it."""
        model_file = Path(model_path)
        if model_file.exists() and not force_retrain:
            try:
                classifier = cls.load(
                    model_file,
                    confidence_threshold=confidence_threshold,
                    similarity_threshold=similarity_threshold,
                )
                return classifier, None
            except Exception as exc:
                logger.warning("Failed loading model at %s (%s); retraining.", model_file, exc)

        dataset = load_intents(intents_path)
        classifier = cls(
            confidence_threshold=confidence_threshold,
            similarity_threshold=similarity_threshold,
        )
        summary = classifier.fit(dataset)
        saved_path = classifier.save(model_file)
        summary = TrainingSummary(
            num_intents=summary.num_intents,
            num_patterns=summary.num_patterns,
            training_accuracy=summary.training_accuracy,
            cv_accuracy=summary.cv_accuracy,
            cv_folds=summary.cv_folds,
            model_path=saved_path,
        )
        return classifier, summary
