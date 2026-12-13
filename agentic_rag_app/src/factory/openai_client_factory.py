"""Construct an OpenAI client only when an API operation is requested."""
from __future__ import annotations

from openai import OpenAI

from src.config.settings import settings
from src.exceptions.rag_exceptions import ConfigurationError


class OpenAIClientFactory:
    """Construct the OpenAI API client from application settings."""

    @staticmethod
    def get_client() -> OpenAI:
        """Build a client or raise when its API key is not configured."""
        if not settings.openai_api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is not configured. Add it to .env before indexing "
                "or asking questions."
            )
        return OpenAI(api_key=settings.openai_api_key)
