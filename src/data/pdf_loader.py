"""Extract text from handbook PDFs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from src.exceptions.rag_exceptions import DocumentNotFoundError, RAGApplicationError


@dataclass(frozen=True)
class PDFPage:
    """Extracted text associated with its original one-based page number."""

    page_number: int
    text: str


class PDFLoader:
    """Extract text content from PDF files."""

    @staticmethod
    def read_pdf(pdf_path: Path) -> list[PDFPage]:
        """Extract non-empty text from each page of a PDF.

        Raises:
            DocumentNotFoundError: If the PDF path does not exist.
            RAGApplicationError: If the file is invalid or contains no extractable text.
        """
        if not pdf_path.is_file():
            raise DocumentNotFoundError(f"PDF not found: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            raise RAGApplicationError("Only PDF documents can be indexed.")
        try:
            reader = PdfReader(str(pdf_path))
            pages = [
                PDFPage(number, page.extract_text() or "")
                for number, page in enumerate(reader.pages, start=1)
            ]
        except Exception as exc:
            raise RAGApplicationError(f"Unable to read PDF '{pdf_path.name}': {exc}") from exc
        if not any(page.text.strip() for page in pages):
            raise RAGApplicationError(
                "No extractable text was found. The PDF may be image-only or encrypted."
            )
        return pages
