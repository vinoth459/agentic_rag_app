"""Class-based application entry point for the Employee Handbook RAG service."""
from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from src.config.app_config import APP_CONFIG
from src.config.settings import settings
from src.controller.routes import RouteController
from src.models.rag_service import RAGService
from src.utils.logging import LoggingConfigurator


class RAGApplication:
    """Create the web API and provide command-line application workflows."""

    @staticmethod
    def create_application() -> FastAPI:
        """Build the API without contacting an AI provider during import."""
        settings.ensure_directories()
        LoggingConfigurator.configure_logging(settings.log_file)
        application = FastAPI(
            title=APP_CONFIG.project_name,
            version=APP_CONFIG.version,
            description=APP_CONFIG.description,
        )
        application.include_router(RouteController(RAGService()).create_router())
        return application

    @staticmethod
    def parse_args() -> argparse.Namespace:
        """Parse the optional index or ask command-line arguments."""
        parser = argparse.ArgumentParser(description="Employee Handbook RAG service")
        subparsers = parser.add_subparsers(dest="command")
        index_parser = subparsers.add_parser("index", help="Index a PDF document")
        index_parser.add_argument("pdf", type=Path)
        ask_parser = subparsers.add_parser("ask", help="Ask a question from indexed documents")
        ask_parser.add_argument("question")
        ask_parser.add_argument("--top-k", type=int, default=3)
        return parser.parse_args()

    @classmethod
    def run(cls) -> None:
        """Run the selected CLI command or start the local API server."""
        args = cls.parse_args()
        service = RAGService()
        if args.command == "index":
            indexed = service.index_file(args.pdf)
            print(f"Indexed {indexed.chunk_count} chunks from {indexed.source_file}.")
        elif args.command == "ask":
            result = service.answer(args.question, args.top_k)
            print(result.answer)
            for source in result.sources:
                print(f"- {source.source_file}, page {source.page}, distance {source.distance:.4f}")
        else:
            uvicorn.run(
                "main:app",
                host="127.0.0.1",
                port=8000,
                reload=True,
                app_dir=str(Path(__file__).resolve().parent),
                reload_dirs=[str(Path(__file__).resolve().parent)],
            )


app = RAGApplication.create_application()


if __name__ == "__main__":
    RAGApplication.run()
