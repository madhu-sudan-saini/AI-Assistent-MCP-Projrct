"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load a .env file next to the project without overriding real environment vars.
load_dotenv(PROJECT_ROOT / ".env", override=False)


class ConfigurationError(RuntimeError):
    """Raised when an environment variable has an invalid value."""


def _get_str(name: str, default: str) -> str:
    value = os.getenv(name, default)
    return value.strip() if value else default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"{name} must be a number, but got {raw!r}."
        ) from exc


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"{name} must be an integer, but got {raw!r}."
        ) from exc


def _get_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    ollama_model: str
    ollama_base_url: str
    ollama_timeout: float
    ollama_temperature: float
    max_tool_iterations: int
    history_limit: int
    mcp_server_script: Path
    notes_file: Path
    tool_timeout: float
    log_level: str


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return application settings, cached for the lifetime of the process."""

    max_iterations = _get_int("MCP_MAX_TOOL_ITERATIONS", 6)
    if max_iterations < 1:
        raise ConfigurationError("MCP_MAX_TOOL_ITERATIONS must be at least 1.")

    temperature = _get_float("OLLAMA_TEMPERATURE", 0.2)
    if not 0.0 <= temperature <= 2.0:
        raise ConfigurationError("OLLAMA_TEMPERATURE must be between 0 and 2.")

    history_limit = _get_int("CHAT_HISTORY_LIMIT", 20)
    if history_limit < 0:
        raise ConfigurationError("CHAT_HISTORY_LIMIT cannot be negative.")

    return Settings(
        ollama_model=_get_str("OLLAMA_MODEL", "llama3.2:3b"),
        ollama_base_url=_get_str("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
        ollama_timeout=_get_float("OLLAMA_TIMEOUT", 180.0),
        ollama_temperature=temperature,
        max_tool_iterations=max_iterations,
        history_limit=history_limit,
        mcp_server_script=_get_path("MCP_SERVER_SCRIPT", PROJECT_ROOT / "mcp_server.py"),
        notes_file=_get_path("NOTES_FILE", PROJECT_ROOT / "data" / "notes.json"),
        tool_timeout=_get_float("MCP_TOOL_TIMEOUT", 60.0),
        log_level=_get_str("LOG_LEVEL", "INFO").upper(),
    )


def python_executable() -> str:
    """Return the interpreter that should run the MCP server subprocess."""

    return sys.executable or "python"
