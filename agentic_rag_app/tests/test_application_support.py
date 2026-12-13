from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config.settings import settings
from src.controller.routes import RouteController
from src.enums.error_code import ErrorCode
from src.exceptions.rag_exceptions import (
    ConfigurationError,
    DocumentNotFoundError,
    ProviderRequestError,
    RAGApplicationError,
    RetrievalError,
)
from src.utils.logging import LoggingConfigurator


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (RAGApplicationError("Invalid PDF"), ErrorCode.INVALID_DOCUMENT),
        (DocumentNotFoundError("Missing PDF"), ErrorCode.DOCUMENT_NOT_FOUND),
        (ConfigurationError("Missing API key"), ErrorCode.CONFIGURATION),
        (ProviderRequestError("Provider failed"), ErrorCode.PROVIDER_REQUEST),
        (RetrievalError("No chunks found"), ErrorCode.RETRIEVAL),
    ],
)
def test_application_errors_expose_stable_codes(
    error: RAGApplicationError,
    expected_code: ErrorCode,
) -> None:
    assert error.code is expected_code
    assert str(error) == error.message


def test_index_error_response_includes_stable_code_header() -> None:
    service = Mock()
    service.index_file.side_effect = DocumentNotFoundError("PDF not found")
    app = FastAPI()
    app.include_router(RouteController(service).create_router())

    with TestClient(app) as client:
        response = client.post(
            "/documents/index",
            auth=("admin", "admin"),
            json={"file_name": "missing.pdf"},
        )

    assert response.status_code == 404
    assert response.json()["detail"] == "PDF not found"
    assert response.headers["X-Error-Code"] == ErrorCode.DOCUMENT_NOT_FOUND.value


def test_question_error_response_includes_stable_code_header() -> None:
    service = Mock()
    service.answer.side_effect = RetrievalError("No relevant chunks")
    app = FastAPI()
    app.include_router(RouteController(service).create_router())

    with TestClient(app) as client:
        response = client.post(
            "/ask",
            auth=("vinoth", "vinoth"),
            json={"question": "What is the leave policy?"},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "No relevant chunks"
    assert response.headers["X-Error-Code"] == ErrorCode.RETRIEVAL.value


def test_admin_can_switch_provider_and_get_provider_index_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "provider", "openai")
    monkeypatch.setattr(settings, "gemini_api_key", "test-gemini-key")
    service = Mock()
    service.count.return_value = 0
    app = FastAPI()
    app.include_router(RouteController(service).create_router())

    with TestClient(app) as client:
        response = client.post(
            "/admin/provider",
            auth=("admin", "admin"),
            json={"provider": "gemini"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "provider": "gemini",
        "embedding_model": settings.gemini_embedding_model,
        "generation_model": settings.gemini_generation_model,
        "collection": "employee_handbook_gemini",
        "indexed_chunks": 0,
        "requires_indexing": True,
    }
    assert settings.provider == "gemini"


def test_provider_switch_requires_configured_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "provider", "gemini")
    monkeypatch.setattr(settings, "openai_api_key", None)
    app = FastAPI()
    app.include_router(RouteController(Mock()).create_router())

    with TestClient(app) as client:
        response = client.post(
            "/admin/provider",
            auth=("admin", "admin"),
            json={"provider": "openai"},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "OPENAI_API_KEY is not configured."
    assert response.headers["X-Error-Code"] == ErrorCode.CONFIGURATION.value
    assert settings.provider == "gemini"


def test_employee_cannot_switch_provider() -> None:
    app = FastAPI()
    app.include_router(RouteController(Mock()).create_router())

    with TestClient(app) as client:
        response = client.post(
            "/admin/provider",
            auth=("vinoth", "vinoth"),
            json={"provider": "gemini"},
        )

    assert response.status_code == 403


def test_portal_contains_admin_provider_selector() -> None:
    app = FastAPI()
    app.include_router(RouteController(Mock()).create_router())

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert 'id="provider-select"' in response.text
    assert 'id="provider-form"' in response.text
    assert "WeKnowTH HR Hub" in response.text


def test_logging_rotates_application_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log_file = tmp_path / "logs" / "application.log"
    root = logging.getLogger()
    original_level = root.level
    monkeypatch.setattr(LoggingConfigurator, "MAX_LOG_BYTES", 32)
    monkeypatch.setattr(LoggingConfigurator, "LOG_BACKUP_COUNT", 1)

    try:
        LoggingConfigurator.configure_logging(log_file)
        handler = next(
            handler
            for handler in root.handlers
            if isinstance(handler, RotatingFileHandler)
            and handler.baseFilename == str(log_file.resolve())
        )
        root.info("first log message large enough to roll")
        root.info("second log message triggers rollover")
        handler.flush()

        assert (log_file.parent / "application.log.1").is_file()
    finally:
        for handler in root.handlers[:]:
            if (
                isinstance(handler, RotatingFileHandler)
                and handler.baseFilename == str(log_file.resolve())
            ):
                root.removeHandler(handler)
                handler.close()
        root.setLevel(original_level)
