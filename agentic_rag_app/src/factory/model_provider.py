"""Provider interface used by the RAG pipeline."""
from __future__ import annotations

from typing import Protocol


class ModelProvider(Protocol):
    """Embedding and text-generation operations required by RAG."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed text values in their original order."""
        ...

    def generate_text(self, prompt: str) -> str:
        """Generate a response for the supplied prompt."""
        ...
