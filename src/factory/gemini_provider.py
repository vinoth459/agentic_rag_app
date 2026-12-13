"""Gemini implementation of the RAG model provider."""
from __future__ import annotations

from google import genai
from google.genai.errors import APIError

from src.config.settings import settings
from src.exceptions.rag_exceptions import ConfigurationError, ProviderRequestError


class GeminiProvider:
    """Use Gemini embeddings and content generation for RAG."""

    def _client(self) -> genai.Client:
        """Create the Gemini client or report missing API configuration."""
        if not settings.gemini_api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured. Add it to .env before indexing "
                "or asking questions."
            )
        return genai.Client(api_key=settings.gemini_api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed text batches using the Gemini API's supported request shape."""
        embeddings: list[list[float]] = []
        try:
            with self._client() as client:
                for start in range(0, len(texts), 32):
                    batch = texts[start:start + 32]
                    response = client.models.embed_content(
                        model=settings.embedding_model,
                        contents=[[text] for text in batch],
                    )
                    values = [item.values for item in (response.embeddings or [])]
                    if len(values) != len(batch) or any(value is None for value in values):
                        raise ProviderRequestError(
                            "Gemini returned an incomplete embedding response."
                        )
                    embeddings.extend(list(value) for value in values if value is not None)
        except APIError as exc:
            raise ProviderRequestError(
                f"Gemini embedding request failed with status {exc.code}. "
                "Check the API key, model name, quota, and API access."
            ) from exc
        return embeddings

    def generate_text(self, prompt: str) -> str:
        """Generate an answer with Gemini's content-generation API."""
        try:
            with self._client() as client:
                response = client.models.generate_content(
                    model=settings.generation_model,
                    contents=prompt,
                )
        except APIError as exc:
            raise ProviderRequestError(
                f"Gemini generation request failed with status {exc.code}. "
                "Check the API key, model name, quota, and API access."
            ) from exc
        if not response.text:
            raise ProviderRequestError("Gemini returned no answer text.")
        return response.text
