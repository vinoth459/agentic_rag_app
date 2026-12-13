"""Typed application configuration loaded from the local .env file."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Environment-backed model settings and paths for application data."""

    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")
    provider: Literal["openai", "gemini"] = Field(default="openai", validation_alias="RAG_PROVIDER")
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    gemini_api_key: str | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    openai_embedding_model: str = Field(
        default="text-embedding-3-small",
        validation_alias="OPENAI_EMBEDDING_MODEL",
    )
    openai_generation_model: str = Field(
        default="gpt-4.1-mini",
        validation_alias="OPENAI_GENERATION_MODEL",
    )
    gemini_embedding_model: str = Field(
        default="gemini-embedding-2-preview",
        validation_alias="GEMINI_EMBEDDING_MODEL",
    )
    gemini_generation_model: str = Field(
        default="gemini-3.5-flash-lite",
        validation_alias="GEMINI_GENERATION_MODEL",
    )
    embedding_model_override: str | None = Field(default=None, validation_alias="EMBEDDING_MODEL")
    generation_model_override: str | None = Field(default=None, validation_alias="GENERATION_MODEL")
    chroma_collection: str = "employee_handbook"
    chunk_size: int = Field(default=500, ge=100)
    chunk_overlap: int = Field(default=50, ge=0)

    @property
    def embedding_model(self) -> str:
        """Return the embedding model selected for the active provider."""
        if self.provider == "openai" and self.embedding_model_override:
            return self.embedding_model_override
        if self.provider == "openai":
            return self.openai_embedding_model
        return self.gemini_embedding_model

    @property
    def generation_model(self) -> str:
        """Return the generation model selected for the active provider."""
        if self.provider == "openai" and self.generation_model_override:
            return self.generation_model_override
        if self.provider == "openai":
            return self.openai_generation_model
        return self.gemini_generation_model

    @property
    def active_chroma_collection(self) -> str:
        """Separate provider indexes because embedding vector dimensions can differ."""
        if self.provider == "openai":
            return self.chroma_collection
        return f"{self.chroma_collection}_gemini"

    @property
    def artifacts_dir(self) -> Path:
        """Return the directory for generated application artifacts."""
        return PROJECT_ROOT / "artifacts"

    @property
    def chroma_dir(self) -> Path:
        """Return the persistent Chroma database directory."""
        return self.artifacts_dir / "chroma_db"

    @property
    def raw_data_dir(self) -> Path:
        """Return the directory for source documents used by the CLI."""
        return PROJECT_ROOT / "datasets" / "raw"

    @property
    def processed_data_dir(self) -> Path:
        """Return the directory where admin uploads are staged."""
        return PROJECT_ROOT / "datasets" / "processed"

    @property
    def frontend_file(self) -> Path:
        """Return the standalone HTML portal served by FastAPI."""
        return PROJECT_ROOT / "templates" / "index.html"

    @property
    def log_file(self) -> Path:
        """Return the application log file path."""
        return PROJECT_ROOT / "logs" / "application.log"

    def ensure_directories(self) -> None:
        """Create the directories required for data, vectors, and logs."""
        directories = (
            self.artifacts_dir,
            self.chroma_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.log_file.parent,
        )
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
