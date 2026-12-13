"""Factory for the provider selected in application settings."""
from __future__ import annotations

from src.config.settings import settings
from src.exceptions.rag_exceptions import ConfigurationError
from src.factory.gemini_provider import GeminiProvider
from src.factory.model_provider import ModelProvider
from src.factory.openai_provider import OpenAIProvider


class ModelProviderFactory:
    """Construct the model provider selected in application settings."""

    @staticmethod
    def get_provider() -> ModelProvider:
        """Build the configured model provider."""
        if settings.provider == "openai":
            return OpenAIProvider()
        if settings.provider == "gemini":
            return GeminiProvider()
        raise ConfigurationError(f"Unsupported RAG_PROVIDER: {settings.provider}")
