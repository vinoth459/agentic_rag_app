"""Create the persistent Chroma collection."""
from __future__ import annotations

import chromadb

from src.config.settings import settings


class ChromaFactory:
    """Create and return the persistent Chroma collection."""

    @staticmethod
    def get_collection():
        """Return the persistent collection, creating it when needed."""
        settings.ensure_directories()
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        return client.get_or_create_collection(
            name=settings.active_chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
