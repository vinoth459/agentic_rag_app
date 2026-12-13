"""Application metadata configuration."""
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    """Metadata exposed by the API."""

    project_name: str = "Employee Handbook RAG API"
    version: str = "1.0.0"
    description: str = "PDF-based employee handbook retrieval and grounded answer API."


APP_CONFIG = AppConfig()
