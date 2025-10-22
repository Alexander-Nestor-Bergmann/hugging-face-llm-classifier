"""Centralized logging configuration for tweet classifier.

This module provides structured logging with console and file output,
supporting different log levels and automatic log rotation.

Usage:
    from tweet_classifier.utils.logging import get_logger, setup_logging

    # Setup logging once at application start
    setup_logging(level="INFO")

    # Get logger in any module
    logger = get_logger(__name__)
    logger.info("Processing started", extra={"records": 1000})
"""

import logging
import logging.handlers
import os
import sys
from pathlib import Path
from typing import Any


class ColoredFormatter(logging.Formatter):
    """Custom formatter that adds colors to console output."""

    # ANSI color codes
    COLORS = {
        "DEBUG": "\033[36m",  # Cyan
        "INFO": "\033[32m",  # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",  # Red
        "CRITICAL": "\033[35m",  # Magenta
    }
    RESET = "\033[0m"

    def __init__(self, fmt: str | None = None, datefmt: str | None = None):
        """Initialize the colored formatter.

        Args:
            fmt: Format string for log messages
            datefmt: Format string for timestamps
        """
        super().__init__(fmt, datefmt)

        # Check if terminal supports colors
        self.use_colors = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

    def format(self, record: logging.LogRecord) -> str:
        """Format log record with colors.

        Args:
            record: Log record to format

        Returns:
            Formatted log message with colors if supported
        """
        # Format the base message
        message = super().format(record)

        # Add colors if supported
        if self.use_colors and record.levelname in self.COLORS:
            # Color the level name
            level_color = self.COLORS[record.levelname]
            colored_level = f"{level_color}{record.levelname}{self.RESET}"
            message = message.replace(record.levelname, colored_level)

        return message


def setup_logging(
    level: str = "INFO",
    log_dir: Path | None = None,
    log_to_file: bool = True,
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
) -> None:
    """Setup centralized logging configuration.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files (default: ./logs)
        log_to_file: Whether to log to file in addition to console
        max_bytes: Maximum size of log file before rotation
        backup_count: Number of backup files to keep
    """
    # Get configuration from environment variables
    env_level = os.getenv("LOG_LEVEL", level).upper()
    env_log_dir = os.getenv("LOG_DIR")

    # Validate log level
    numeric_level = getattr(logging, env_level, None)
    if not isinstance(numeric_level, int):
        print(f"Warning: Invalid log level '{env_level}', using INFO")
        numeric_level = logging.INFO

    # Setup log directory
    if env_log_dir:
        log_dir = Path(env_log_dir)
    elif log_dir is None:
        log_dir = Path("./logs")
    else:
        log_dir = Path(log_dir)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Clear any existing handlers
    root_logger.handlers.clear()

    # Console handler with colored output
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)

    # Console format: concise and colored
    console_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    console_formatter = ColoredFormatter(fmt=console_format, datefmt="%H:%M:%S")
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    # File handler with rotation
    if log_to_file:
        try:
            # Create log directory if it doesn't exist
            log_dir.mkdir(parents=True, exist_ok=True)

            # Create rotating file handler
            log_file = log_dir / "tweet_classifier.log"
            file_handler = logging.handlers.RotatingFileHandler(
                filename=str(log_file),
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
            file_handler.setLevel(numeric_level)

            # File format: detailed with full timestamp
            file_format = (
                "%(asctime)s - %(name)s - %(levelname)s - "
                "%(filename)s:%(lineno)d - %(funcName)s() - %(message)s"
            )
            file_formatter = logging.Formatter(
                fmt=file_format, datefmt="%Y-%m-%d %H:%M:%S"
            )
            file_handler.setFormatter(file_formatter)
            root_logger.addHandler(file_handler)

            # Log successful setup
            logging.info(f"Logging initialized: level={env_level}, log_dir={log_dir}")

        except OSError as e:
            # Fall back to console-only logging
            logging.warning(
                f"Failed to create log file in {log_dir}: {e}. "
                "Falling back to console-only logging."
            )

    # Suppress verbose third-party loggers
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("datasets").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> logging.Logger:
    """Get a logger instance for a module.

    Args:
        name: Logger name (typically __name__ from the calling module)

    Returns:
        Configured logger instance

    Example:
        logger = get_logger(__name__)
        logger.info("Starting process")
    """
    # Handle None or empty string
    if not name:
        name = "tweet_classifier"

    # Get or create logger
    logger = logging.getLogger(name)

    # Ensure logger uses parent's handlers if no handlers set
    if not logger.handlers:
        logger.propagate = True

    return logger


def log_dict(
    logger: logging.Logger, level: int, message: str, data: dict[str, Any]
) -> None:
    """Helper to log dictionary data in a structured way.

    Args:
        logger: Logger instance
        level: Log level
        message: Main log message
        data: Dictionary of additional data
    """
    # Format the dictionary as key=value pairs
    extra_info = " ".join(f"{k}={v}" for k, v in data.items())
    full_message = f"{message} | {extra_info}" if extra_info else message
    logger.log(level, full_message)


def log_dataframe_info(logger: logging.Logger, df_name: str, df: Any) -> None:
    """Helper to log pandas DataFrame information.

    Args:
        logger: Logger instance
        df_name: Name of the DataFrame for identification
        df: pandas DataFrame (imported dynamically to avoid dependency)
    """
    try:
        info = {
            "name": df_name,
            "shape": df.shape,
            "columns": len(df.columns),
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
            "nulls": df.isnull().sum().sum(),
        }
        log_dict(logger, logging.INFO, "DataFrame info", info)
    except Exception as e:
        logger.warning(f"Could not log DataFrame info: {e}")


# Initialize logging when module is imported (with defaults)
# This ensures basic logging is available even if setup_logging is not called
if not logging.getLogger().handlers:
    # Only setup if no handlers exist (avoid duplicate setup)
    setup_logging(level="INFO", log_to_file=False)
