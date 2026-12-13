"""Stable string codes for application error categories."""
from enum import StrEnum


class ErrorCode(StrEnum):
    """Application error categories used for consistent error identification."""

    DOCUMENT_NOT_FOUND = "DOCUMENT_NOT_FOUND"
    INVALID_DOCUMENT = "INVALID_DOCUMENT"
    CONFIGURATION = "CONFIGURATION"
    PROVIDER_REQUEST = "PROVIDER_REQUEST"
    RETRIEVAL = "RETRIEVAL"
