"""Application configuration loaded from environment variables."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

from src.exceptions import ConfigurationError

BASE_DIR = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse common truthy/falsy strings into a boolean."""
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float(name: str, value: str | None, default: float) -> float:
    """Parse a float environment variable with descriptive errors."""
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be a valid float.") from exc


def _parse_int(name: str, value: str | None, default: int) -> int:
    """Parse an integer environment variable with descriptive errors."""
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be a valid integer.") from exc


def _resolve_path(raw_path: str | None, default_relative: str) -> Path:
    """Resolve a relative or absolute path against the project root."""
    candidate = Path(raw_path.strip()) if raw_path and raw_path.strip() else Path(default_relative)
    if candidate.is_absolute():
        return candidate
    return BASE_DIR / candidate


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration container for the chatbot."""

    app_name: str = "AI Assistant"
    log_level: str = "INFO"
    log_file: Path = BASE_DIR / "logs" / "chatbot.log"

    intents_path: Path = BASE_DIR / "data" / "intents.json"
    model_path: Path = BASE_DIR / "models" / "intent_model.joblib"
    confidence_threshold: float = 0.45
    similarity_threshold: float = 0.20

    llm_enabled: bool = False
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: float = 20.0
    llm_temperature: float = 0.7
    llm_max_tokens: int = 512
    llm_system_prompt: str = (
        "You are a helpful, concise, and accurate AI assistant."
    )
    llm_max_history_turns: int = 6

    @property
    def is_llm_configured(self) -> bool:
        """Return True when LLM routing is enabled and an API key is available."""
        return self.llm_enabled and bool(self.llm_api_key.strip())

    def validate(self) -> None:
        """Validate configuration bounds."""
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ConfigurationError("INTENT_CONFIDENCE_THRESHOLD must be between 0.0 and 1.0.")
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ConfigurationError("INTENT_SIMILARITY_THRESHOLD must be between 0.0 and 1.0.")
        if self.llm_timeout_seconds <= 0:
            raise ConfigurationError("LLM_TIMEOUT_SECONDS must be positive.")
        if not 0.0 <= self.llm_temperature <= 2.0:
            raise ConfigurationError("LLM_TEMPERATURE must be between 0.0 and 2.0.")
        if self.llm_max_tokens <= 0:
            raise ConfigurationError("LLM_MAX_TOKENS must be positive.")
        if self.llm_max_history_turns < 0:
            raise ConfigurationError("LLM_MAX_HISTORY_TURNS must be non-negative.")

    @classmethod
    def from_env(cls, env_file: Path | str | None = None) -> AppConfig:
        """Load configuration from `.env` (if present) and process environment variables."""
        target_env = Path(env_file) if env_file is not None else BASE_DIR / ".env"
        if target_env.exists():
            load_dotenv(dotenv_path=target_env, override=False)

        config = cls(
            app_name=os.getenv("APP_NAME", "AI Assistant").strip() or "AI Assistant",
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
            log_file=_resolve_path(os.getenv("LOG_FILE"), "logs/chatbot.log"),
            intents_path=_resolve_path(os.getenv("INTENTS_PATH"), "data/intents.json"),
            model_path=_resolve_path(os.getenv("MODEL_PATH"), "models/intent_model.joblib"),
            confidence_threshold=_parse_float(
                "INTENT_CONFIDENCE_THRESHOLD",
                os.getenv("INTENT_CONFIDENCE_THRESHOLD"),
                0.45,
            ),
            similarity_threshold=_parse_float(
                "INTENT_SIMILARITY_THRESHOLD",
                os.getenv("INTENT_SIMILARITY_THRESHOLD"),
                0.20,
            ),
            llm_enabled=_parse_bool(os.getenv("LLM_ENABLED"), default=False),
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_base_url=(
                os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
                or "https://api.openai.com/v1"
            ),
            llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
            llm_timeout_seconds=_parse_float(
                "LLM_TIMEOUT_SECONDS",
                os.getenv("LLM_TIMEOUT_SECONDS"),
                20.0,
            ),
            llm_temperature=_parse_float(
                "LLM_TEMPERATURE",
                os.getenv("LLM_TEMPERATURE"),
                0.7,
            ),
            llm_max_tokens=_parse_int(
                "LLM_MAX_TOKENS",
                os.getenv("LLM_MAX_TOKENS"),
                512,
            ),
            llm_system_prompt=(
                os.getenv(
                    "LLM_SYSTEM_PROMPT",
                    "You are a helpful, concise, and accurate AI assistant.",
                ).strip()
                or "You are a helpful, concise, and accurate AI assistant."
            ),
            llm_max_history_turns=_parse_int(
                "LLM_MAX_HISTORY_TURNS",
                os.getenv("LLM_MAX_HISTORY_TURNS"),
                6,
            ),
        )
        config.validate()
        return config
