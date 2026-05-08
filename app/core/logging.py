"""
Logging configuration for Multi-RAG Obsidian
Uses structlog for structured, JSON-formatted logs
"""
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import structlog
from structlog.contextvars import merge_contextvars
from structlog.processors import (
    JSONRenderer,
    KeyValueRenderer,
    StackInfoRenderer,
    TimeStamper,
    add_log_level,
    format_exc_info,
)
from structlog.types import Processor

from .config import Settings, get_settings


class LogLevel(str):
    """Log level enum"""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


def configure_processors(log_format: str = "json") -> list[Processor]:
    """
    Configure structlog processors based on format
    """
    processors: list[Processor] = [
        merge_contextvars,
        add_log_level,
        StackInfoRenderer(),
        format_exc_info,
    ]
    
    if log_format == "json":
        processors.append(TimeStamper(fmt="iso"))
        processors.append(JSONRenderer())
    else:
        processors.append(TimeStamper(fmt="iso"))
        processors.append(KeyValueRenderer())
    
    return processors


def setup_logging(settings: Optional[Settings] = None) -> structlog.BoundLogger:
    """
    Setup structured logging for the application
    
    Args:
        settings: Application settings (uses get_settings() if None)
    
    Returns:
        Bound logger instance
    """
    if settings is None:
        settings = get_settings()
    
    log_config = settings.logging
    log_level = getattr(logging, log_config.level.upper(), logging.INFO)
    log_format = log_config.format
    log_output = log_config.output
    log_file = log_config.file_path
    
    # Configure processors
    processors = configure_processors(log_format)
    
    # Configure structlog
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.BoundLogger,
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(sys.stderr),
        cache_logger_on_first_use=True,
    )
    
    # Set up standard logging
    logging.basicConfig(
        level=log_level,
        handlers=[
            logging.StreamHandler(sys.stderr),
        ],
        format="%(message)s",
    )
    
    # Add file handler if configured
    if log_output == "both" or log_output == "file":
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(logging.Formatter("%(message)s"))
        logging.getLogger().addHandler(file_handler)
    
    # Get root logger
    logger = structlog.get_logger()
    
    # Log startup
    logger.info(
        "Multi-RAG Obsidian starting",
        app_name=settings.app.name,
        environment=settings.app.environment,
        debug=settings.app.debug,
        log_level=log_level,
        log_format=log_format,
    )
    
    return logger


def get_logger(name: str = "multi_rag_obsidian") -> structlog.BoundLogger:
    """
    Get a named logger instance
    
    Args:
        name: Logger name (used for context)
    
    Returns:
        Bound logger instance
    """
    return structlog.get_logger(name)


class LogContext:
    """
    Context manager for structured logging
    Adds context to all logs within the scope
    """
    def __init__(self, logger: structlog.BoundLogger, **context: Any):
        self.logger = logger
        self.context = context
    
    def __enter__(self) -> structlog.BoundLogger:
        self.logger = self.logger.bind(**self.context)
        return self.logger
    
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_val:
            self.logger.error(
                "Exception in context",
                exc_type=str(exc_type),
                exc_val=str(exc_val),
            )


def log_request(logger: structlog.BoundLogger, 
                request_id: str, 
                method: str, 
                path: str, 
                **extra: Dict[str, Any]) -> None:
    """Log an HTTP request"""
    logger.info(
        "HTTP request",
        request_id=request_id,
        method=method,
        path=path,
        **extra
    )


def log_response(logger: structlog.BoundLogger,
                 request_id: str,
                 status_code: int,
                 duration_ms: float,
                 **extra: Dict[str, Any]) -> None:
    """Log an HTTP response"""
    logger.info(
        "HTTP response",
        request_id=request_id,
        status_code=status_code,
        duration_ms=duration_ms,
        **extra
    )


def log_query(logger: structlog.BoundLogger,
              query: str,
              mode: str,
              rags_used: list[str],
              **extra: Dict[str, Any]) -> None:
    """Log a query execution"""
    logger.info(
        "Query executed",
        query=query[:100] + "..." if len(query) > 100 else query,
        mode=mode,
        rags_used=rags_used,
        **extra
    )


def log_retrieval(logger: structlog.BoundLogger,
                  rag: str,
                  results_count: int,
                  top_k: int,
                  duration_ms: float,
                  **extra: Dict[str, Any]) -> None:
    """Log retrieval results"""
    logger.debug(
        "Retrieval results",
        rag=rag,
        results_count=results_count,
        top_k=top_k,
        duration_ms=duration_ms,
        **extra
    )


def log_error(logger: structlog.BoundLogger,
              error: Exception,
              context: str = "",
              **extra: Dict[str, Any]) -> None:
    """Log an error with context"""
    logger.error(
        f"Error: {error}",
        context=context,
        error_type=type(error).__name__,
        error_message=str(error),
        **extra
    )
