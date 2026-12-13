"""Logging configuration for the application."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


class LoggingConfigurator:
    """Configure console and rotating file logging for the application."""

    MAX_LOG_BYTES = 2_000_000
    LOG_BACKUP_COUNT = 3

    @classmethod
    def configure_logging(cls, log_file: Path) -> None:
        """Configure logging once per destination without creating duplicate handlers."""
        log_file.parent.mkdir(parents=True, exist_ok=True)
        root = logging.getLogger()
        root.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        if not any(
            isinstance(handler, logging.StreamHandler)
            and not isinstance(handler, logging.FileHandler)
            for handler in root.handlers
        ):
            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(formatter)
            root.addHandler(stream_handler)

        resolved_log_file = str(log_file.resolve())
        if not any(
            isinstance(handler, RotatingFileHandler)
            and handler.baseFilename == resolved_log_file
            for handler in root.handlers
        ):
            # Replace a same-file non-rotating handler before enabling rollover.
            for handler in root.handlers[:]:
                if (
                    isinstance(handler, logging.FileHandler)
                    and handler.baseFilename == resolved_log_file
                ):
                    root.removeHandler(handler)
                    handler.close()
            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=cls.MAX_LOG_BYTES,
                backupCount=cls.LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            root.addHandler(file_handler)
