"""FastAPI controller classes for indexing and answering."""
from __future__ import annotations

import hmac
from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from src.config.settings import settings
from src.controller.schemas import (
    AdminMetadataResponse,
    AskRequest,
    AskResponse,
    AuthResponse,
    DocumentMetadata,
    HealthResponse,
    IndexRequest,
    IndexResponse,
    ProviderOption,
    ProviderSelectionRequest,
    ProviderSelectionResponse,
    SourceResponse,
    UploadResponse,
)
from src.exceptions.rag_exceptions import DocumentNotFoundError, RAGApplicationError
from src.models.rag_service import RAGService


class DemoAuthenticator:
    """Authenticate demo accounts using HTTP Basic credentials."""

    DEMO_USERS = {"admin": ("admin", "admin"), "vinoth": ("vinoth", "vinoth")}
    SECURITY = HTTPBasic()

    def __call__(
        self,
        credentials: HTTPBasicCredentials = Depends(SECURITY),
    ) -> str:
        """Validate credentials and return the authenticated account name."""
        expected = self.DEMO_USERS.get(credentials.username)
        valid = expected is not None
        if expected is None:
            expected = ("", "")
        valid = valid and hmac.compare_digest(credentials.username, expected[0])
        valid = valid and hmac.compare_digest(credentials.password, expected[1])
        if not valid:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password",
                headers={"WWW-Authenticate": "Basic"},
            )
        return credentials.username


class AdminAuthenticator:
    """Require the authenticated account to have administrator access."""

    def __call__(
        self,
        username: Annotated[str, Depends(DemoAuthenticator())],
    ) -> str:
        """Reject authenticated employees from admin-only operations."""
        if username != "admin":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin access is required",
            )
        return username


CurrentUser = Annotated[str, Depends(DemoAuthenticator())]
AdminUser = Annotated[str, Depends(AdminAuthenticator())]


class RouteController:
    """Build and serve API routes backed by one RAG service instance."""

    def __init__(self, service: RAGService) -> None:
        """Keep the service instance used by request handlers."""
        self.service = service

    def create_router(self) -> APIRouter:
        """Register controller methods as FastAPI route endpoints."""
        router = APIRouter()
        router.add_api_route("/", self.portal, methods=["GET"], include_in_schema=False)
        router.add_api_route(
            "/auth/me",
            self.auth_me,
            methods=["GET"],
            response_model=AuthResponse,
            tags=["system"],
        )
        router.add_api_route(
            "/health",
            self.health,
            methods=["GET"],
            response_model=HealthResponse,
            tags=["system"],
        )
        router.add_api_route(
            "/documents/upload",
            self.upload_document,
            methods=["POST"],
            response_model=UploadResponse,
            tags=["documents"],
        )
        router.add_api_route(
            "/documents/index",
            self.index_document,
            methods=["POST"],
            response_model=IndexResponse,
            tags=["documents"],
        )
        router.add_api_route(
            "/admin/metadata",
            self.admin_metadata,
            methods=["GET"],
            response_model=AdminMetadataResponse,
            tags=["admin"],
        )
        router.add_api_route(
            "/admin/provider",
            self.select_provider,
            methods=["POST"],
            response_model=ProviderSelectionResponse,
            tags=["admin"],
        )
        router.add_api_route(
            "/ask",
            self.ask,
            methods=["POST"],
            response_model=AskResponse,
            tags=["questions"],
        )
        return router

    def portal(self) -> FileResponse:
        """Serve the standalone HTML application portal."""
        return FileResponse(settings.frontend_file, media_type="text/html")

    def auth_me(self, username: CurrentUser) -> AuthResponse:
        """Return the authenticated account name and resolved role."""
        role = "admin" if username == "admin" else "employee"
        return AuthResponse(username=username, role=role)

    def health(self, _: AdminUser) -> HealthResponse:
        """Return API status and the number of indexed chunks."""
        return HealthResponse(status="ok", indexed_chunks=self.service.count())

    def upload_document(self, _: AdminUser, file: UploadFile = File(...)) -> UploadResponse:
        """Save an admin-uploaded PDF in the processed dataset directory."""
        file_name = Path((file.filename or "").replace("\\", "/")).name
        if not file_name or Path(file_name).suffix.lower() != ".pdf":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF documents can be uploaded.",
            )
        destination = settings.processed_data_dir / file_name
        if destination.exists():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A file with this name already exists in datasets/processed.",
            )
        settings.ensure_directories()
        size_bytes = 0
        created = False
        try:
            with destination.open("xb") as output:
                created = True
                while chunk := file.file.read(1024 * 1024):
                    size_bytes += len(chunk)
                    output.write(chunk)
        except FileExistsError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A file with this name already exists in datasets/processed.",
            ) from exc
        except OSError as exc:
            if created:
                destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unable to save the uploaded PDF.",
            ) from exc
        finally:
            file.file.close()
        return UploadResponse(file_name=file_name, size_bytes=size_bytes)

    def index_document(self, request: IndexRequest, _: AdminUser) -> IndexResponse:
        """Embed and index a PDF selected by an administrator."""
        if Path(request.file_name.replace("\\", "/")).name != request.file_name:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="file_name must not contain a path",
            )
        candidate = settings.processed_data_dir / request.file_name
        if not candidate.is_file():
            candidate = settings.raw_data_dir / request.file_name
        try:
            indexed = self.service.index_file(candidate)
        except DocumentNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
                headers={"X-Error-Code": exc.code.value},
            ) from exc
        except RAGApplicationError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
                headers={"X-Error-Code": exc.code.value},
            ) from exc
        return IndexResponse(
            source_file=indexed.source_file,
            pages=indexed.page_count,
            chunks=indexed.chunk_count,
        )

    def admin_metadata(self, _: AdminUser) -> AdminMetadataResponse:
        """Return vector-store configuration and processed PDF metadata."""
        collection = self.service.collection()
        indexed_files: dict[str, set[int]] = {}
        indexed_chunks: dict[str, int] = {}
        for item in collection.get(include=["metadatas"])["metadatas"]:
            source_file = item.get("source_file")
            if source_file:
                name = str(source_file)
                indexed_files.setdefault(name, set()).add(int(item.get("page", 0)))
                indexed_chunks[name] = indexed_chunks.get(name, 0) + 1

        documents = []
        pdfs = (
            path for path in settings.processed_data_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        )
        for path in sorted(pdfs, key=lambda item: item.name.casefold()):
            stat = path.stat()
            pages = indexed_files.get(path.name, set())
            documents.append(
                DocumentMetadata(
                    file_name=path.name,
                    size_bytes=stat.st_size,
                    modified_at=datetime.fromtimestamp(stat.st_mtime)
                    .astimezone()
                    .isoformat(timespec="seconds"),
                    indexed=path.name in indexed_files,
                    pages=len(pages),
                    chunks=indexed_chunks.get(path.name, 0),
                )
            )

        return AdminMetadataResponse(
            indexed_chunks=self.service.count(),
            provider=settings.provider,
            provider_options=[
                ProviderOption(
                    provider="openai",
                    generation_model=(
                        settings.generation_model_override
                        or settings.openai_generation_model
                    ),
                    configured=bool(settings.openai_api_key),
                ),
                ProviderOption(
                    provider="gemini",
                    generation_model=settings.gemini_generation_model,
                    configured=bool(settings.gemini_api_key),
                ),
            ],
            collection=settings.active_chroma_collection,
            embedding_model=settings.embedding_model,
            generation_model=settings.generation_model,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            documents=documents,
        )

    def select_provider(
        self,
        request: ProviderSelectionRequest,
        _: AdminUser,
    ) -> ProviderSelectionResponse:
        """Select a configured provider and report whether its index is ready."""
        api_key = (
            settings.openai_api_key
            if request.provider == "openai"
            else settings.gemini_api_key
        )
        if not api_key:
            environment_variable = (
                "OPENAI_API_KEY" if request.provider == "openai" else "GEMINI_API_KEY"
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"{environment_variable} is not configured.",
                headers={"X-Error-Code": "CONFIGURATION"},
            )

        settings.provider = request.provider
        indexed_chunks = self.service.count()
        return ProviderSelectionResponse(
            provider=settings.provider,
            embedding_model=settings.embedding_model,
            generation_model=settings.generation_model,
            collection=settings.active_chroma_collection,
            indexed_chunks=indexed_chunks,
            requires_indexing=indexed_chunks == 0,
        )

    def ask(self, request: AskRequest, _: CurrentUser) -> AskResponse:
        """Answer a question with retrieved handbook context and source pages."""
        try:
            result = self.service.answer(request.question, request.top_k)
        except RAGApplicationError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
                headers={"X-Error-Code": exc.code.value},
            ) from exc
        sources = [
            SourceResponse(
                source_file=source.source_file,
                page=source.page,
                chunk_id=source.chunk_id,
                distance=source.distance,
            )
            for source in result.sources
        ]
        return AskResponse(answer=result.answer, sources=sources)
