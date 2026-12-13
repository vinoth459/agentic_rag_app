"""Typed request and response contracts for the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ProviderSelectionRequest(BaseModel):
    """Request to select an AI provider for subsequent operations."""

    provider: Literal["openai", "gemini"]


class ProviderSelectionResponse(BaseModel):
    """Active provider and indexing state after a provider selection."""

    provider: str
    embedding_model: str
    generation_model: str
    collection: str
    indexed_chunks: int
    requires_indexing: bool


class ProviderOption(BaseModel):
    """Provider and generation model offered in the admin selector."""

    provider: str
    generation_model: str
    configured: bool


class IndexRequest(BaseModel):
    """Request to index a PDF identified by its file name."""

    file_name: str = Field(..., min_length=1, examples=["WEKNOWTH_Employee_Handbook.pdf"])


class IndexResponse(BaseModel):
    """Summary of a successfully indexed PDF."""

    source_file: str
    pages: int
    chunks: int


class UploadResponse(BaseModel):
    """Name and size of a successfully uploaded PDF."""

    file_name: str
    size_bytes: int


class DocumentMetadata(BaseModel):
    """Indexing and filesystem metadata for one processed PDF."""

    file_name: str
    size_bytes: int
    modified_at: str
    indexed: bool
    pages: int
    chunks: int


class AdminMetadataResponse(BaseModel):
    """Vector-store configuration and document inventory for admins."""

    indexed_chunks: int
    provider: str
    provider_options: list[ProviderOption]
    collection: str
    embedding_model: str
    generation_model: str
    chunk_size: int
    chunk_overlap: int
    documents: list[DocumentMetadata]


class AuthResponse(BaseModel):
    """Authenticated account name and resolved application role."""

    username: str
    role: str


class AskRequest(BaseModel):
    """Question and retrieval limit for handbook search."""

    question: str = Field(..., min_length=3, max_length=2_000)
    top_k: int = Field(default=3, ge=1, le=10)


class SourceResponse(BaseModel):
    """Handbook page and vector chunk used to answer a question."""

    source_file: str
    page: int
    chunk_id: str
    distance: float


class AskResponse(BaseModel):
    """Generated handbook answer and its supporting sources."""

    answer: str
    sources: list[SourceResponse]


class HealthResponse(BaseModel):
    """API health and indexed vector count."""

    status: str
    indexed_chunks: int
