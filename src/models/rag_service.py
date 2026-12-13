"""Indexing, retrieval, and grounded answer generation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.config.settings import settings
from src.constants.rag import RAGConstants
from src.data.pdf_loader import PDFLoader
from src.data.text_chunker import TextChunker
from src.exceptions.rag_exceptions import RetrievalError
from src.factory.chroma_factory import ChromaFactory
from src.factory.provider_factory import ModelProviderFactory


@dataclass(frozen=True)
class IndexedDocument:
    """Counts and source name returned after indexing a document."""

    source_file: str
    page_count: int
    chunk_count: int


@dataclass(frozen=True)
class RetrievedSource:
    """Source location and retrieval distance for a matched text chunk."""

    source_file: str
    page: int
    chunk_id: str
    distance: float


@dataclass(frozen=True)
class AnswerResult:
    """Grounded answer text and the handbook sources supporting it."""

    answer: str
    sources: list[RetrievedSource]


class RAGService:
    """Production form of the notebook's PDF-to-answer workflow."""
    def collection(self):
        """Return the persistent collection used by this service."""
        return ChromaFactory.get_collection()

    def count(self) -> int:
        """Return the total number of indexed chunks."""
        return self.collection().count()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings through the configured provider."""
        return ModelProviderFactory.get_provider().embed_texts(texts)

    def index_file(self, pdf_path: Path) -> IndexedDocument:
        """Extract, chunk, embed, and persist one PDF, replacing older chunks.

        Raises:
            RAGApplicationError: If the PDF cannot be read or the selected provider fails.
        """
        pages = PDFLoader.read_pdf(pdf_path)
        chunks = TextChunker.chunk_pages(
            pages,
            pdf_path,
            settings.chunk_size,
            settings.chunk_overlap,
        )
        collection = self.collection()
        embeddings = self._embed([chunk.text for chunk in chunks])
        previous = collection.get(where={"source_file": pdf_path.name}, include=[])
        if previous["ids"]:
            collection.delete(ids=previous["ids"])
        batch_size = 100
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            collection.add(
                ids=[chunk.chunk_id for chunk in batch],
                documents=[chunk.text for chunk in batch],
                embeddings=embeddings[start : start + batch_size],
                metadatas=[
                    {
                        "source_file": chunk.source_file,
                        "page": chunk.page,
                        "start_offset": chunk.start_offset,
                    }
                    for chunk in batch
                ],
            )
        return IndexedDocument(pdf_path.name, len(pages), len(chunks))

    def answer(self, question: str, top_k: int = 3) -> AnswerResult:
        """Answer a question from the nearest indexed chunks and cite their pages.

        Raises:
            RetrievalError: If no documents or relevant chunks are indexed.
            RAGApplicationError: If the selected provider is not configured or fails.
        """
        if self.count() == 0:
            raise RetrievalError(
                "No document is indexed yet. Add the PDF to datasets/raw and call "
                "/documents/index first."
            )
        question_embedding = self._embed([question])[0]
        result = self.collection().query(
            query_embeddings=[question_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"][0]
        metadata = result["metadatas"][0]
        ids = result["ids"][0]
        distances = result["distances"][0]
        if not documents:
            raise RetrievalError("No relevant document chunks were found.")
        context = "\n\n".join(
            f"[Source: {item['source_file']}, page {item['page']}]\n{text}"
            for text, item in zip(documents, metadata)
        )
        prompt = (
            f"{RAGConstants.ANSWER_SYSTEM_INSTRUCTION}\n\nRetrieved context:\n"
            f"{context}\n\nUser question: {question}"
        )
        answer = ModelProviderFactory.get_provider().generate_text(prompt)
        sources = [
            RetrievedSource(
                str(item["source_file"]),
                int(item["page"]),
                chunk_id,
                float(distance),
            )
            for item, chunk_id, distance in zip(metadata, ids, distances)
        ]
        return AnswerResult(answer=answer, sources=sources)
