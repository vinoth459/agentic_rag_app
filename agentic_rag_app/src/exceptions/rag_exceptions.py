"""Expected exceptions raised by handbook retrieval and indexing operations."""

from src.enums.error_code import ErrorCode


class RAGApplicationError(Exception):
    """Base exception for expected application errors."""

    default_code = ErrorCode.INVALID_DOCUMENT

    def __init__(self, message: str, *, code: ErrorCode | None = None) -> None:
        self.code = code or self.default_code
        self.message = message
        super().__init__(message)


class DocumentNotFoundError(RAGApplicationError):
    """Raised when a supplied handbook PDF does not exist."""

    default_code = ErrorCode.DOCUMENT_NOT_FOUND


class ConfigurationError(RAGApplicationError):
    """Raised when a required local configuration value is missing."""

    default_code = ErrorCode.CONFIGURATION


class ProviderRequestError(RAGApplicationError):
    """Raised when a configured AI provider fails to complete a request."""

    default_code = ErrorCode.PROVIDER_REQUEST


class RetrievalError(RAGApplicationError):
    """Raised when no indexed context can be retrieved."""

    default_code = ErrorCode.RETRIEVAL
