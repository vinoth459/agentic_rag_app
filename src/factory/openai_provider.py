"""OpenAI implementation of the RAG model provider."""
from __future__ import annotations

from openai import OpenAIError

from src.config.settings import settings
from src.exceptions.rag_exceptions import ProviderRequestError
from src.factory.openai_client_factory import OpenAIClientFactory


class OpenAIProvider:
    """Use OpenAI embeddings and the Responses API for RAG."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed text batches while preserving the order supplied by the caller."""
        embeddings: list[list[float]] = []
        try:
            client = OpenAIClientFactory.get_client()
            for start in range(0, len(texts), 100):
                response = client.embeddings.create(
                    model=settings.embedding_model,
                    input=texts[start:start + 100],
                )
                batch = sorted(response.data, key=lambda item: item.index)
                if len(batch) != len(texts[start:start + 100]):
                    raise ProviderRequestError("OpenAI returned an incomplete embedding response.")
                embeddings.extend(item.embedding for item in batch)
        except OpenAIError as exc:
            raise ProviderRequestError(
                f"OpenAI embedding request failed ({type(exc).__name__}). "
                "Check the API key, model name, quota, and API access."
            ) from exc
        return embeddings

    def generate_text(self, prompt: str) -> str:
        """Generate an answer with the OpenAI Responses API."""
        try:
            response = OpenAIClientFactory.get_client().responses.create(
                model=settings.generation_model,
                input=prompt,
            )
        except OpenAIError as exc:
            raise ProviderRequestError(
                f"OpenAI generation request failed ({type(exc).__name__}). "
                "Check the API key, model name, quota, and API access."
            ) from exc
        if not response.output_text:
            raise ProviderRequestError("OpenAI returned no answer text.")
        return response.output_text
