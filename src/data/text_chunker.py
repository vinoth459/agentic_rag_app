"""Overlap-based text chunking with page source metadata."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.data.pdf_loader import PDFPage


@dataclass(frozen=True)
class TextChunk:
    """Text segment with stable identity and source-page metadata."""

    chunk_id: str
    text: str
    source_file: str
    page: int
    start_offset: int


class TextChunker:
    """Split extracted PDF pages into overlapping text chunks."""

    @staticmethod
    def chunk_pages(
        pages: list[PDFPage],
        source_path: Path,
        chunk_size: int,
        overlap: int,
    ) -> list[TextChunk]:
        """Split extracted pages into overlapping chunks with source references.

        Raises:
            ValueError: If the overlap is not smaller than the chunk size or no text remains.
        """
        if overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        chunks: list[TextChunk] = []
        for page in pages:
            text = page.text.strip()
            for start in range(0, len(text), chunk_size - overlap):
                part = text[start:start + chunk_size].strip()
                if part:
                    chunks.append(
                        TextChunk(
                            f"{source_path.stem}-page-{page.page_number}-chunk-{len(chunks)}",
                            part,
                            source_path.name,
                            page.page_number,
                            start,
                        )
                    )
        if not chunks:
            raise ValueError("The PDF contains no usable text chunks.")
        return chunks
