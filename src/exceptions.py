"""Custom exception classes for the AI chatbot application."""


class ChatbotError(Exception):
    """Base exception for all chatbot-related errors."""


class ConfigurationError(ChatbotError):
    """Raised when application configuration is invalid."""


class DatasetError(ChatbotError):
    """Raised when the intent dataset cannot be loaded or fails validation."""


class ModelNotTrainedError(ChatbotError):
    """Raised when inference is attempted before a model is trained or loaded."""


class LLMClientError(ChatbotError):
    """Raised when an optional LLM API request fails."""
