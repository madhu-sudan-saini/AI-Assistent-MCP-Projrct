"""MCP server exposing the AI Personal Assistant tools.

Run directly:
    python mcp_server.py

The server uses the stdio transport, so it is normally started by the MCP
client (see mcp_client.py) rather than by a person.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field

# ---------------------------------------------------------------------------
# Logging must go to stderr: stdout is reserved exclusively for the MCP
# JSON-RPC protocol when using the stdio transport.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    stream=sys.stderr,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ai-assistant.mcp-server")

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_NOTES_FILE = PROJECT_ROOT / "data" / "notes.json"


def _resolve_notes_file() -> Path:
    raw = os.getenv("NOTES_FILE", "").strip()
    path = Path(raw).expanduser() if raw else DEFAULT_NOTES_FILE
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


class NotesStoreError(RuntimeError):
    """Raised when the notes file cannot be read or written safely."""


class NotesStore:
    """Small JSON-backed notes store with atomic writes.

    The format is::

        {"notes": [{"title": ..., "content": ..., ...}]}
    """

    MAX_TITLE_LENGTH = 200
    MAX_CONTENT_LENGTH = 50_000

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()

    # -- low-level file helpers ------------------------------------------------
    def _ensure_file(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write({"notes": []})

    def _read(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_file()
            try:
                raw = self.path.read_text(encoding="utf-8")
            except OSError as exc:
                raise NotesStoreError(
                    f"Could not read the notes file at {self.path}: {exc}"
                ) from exc

            if not raw.strip():
                return {"notes": []}

            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise NotesStoreError(
                    f"The notes file at {self.path} contains invalid JSON. "
                    "Please fix or remove the file and try again."
                ) from exc

            if not isinstance(data, dict) or not isinstance(data.get("notes"), list):
                raise NotesStoreError(
                    f"The notes file at {self.path} has an unexpected format. "
                    'Expected {"notes": [...]}.'
                )

            valid_notes = [note for note in data["notes"] if isinstance(note, dict)]
            return {"notes": valid_notes}

    def _write(self, data: dict[str, Any]) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            try:
                temp_path.write_text(
                    json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                os.replace(temp_path, self.path)
            except OSError as exc:
                raise NotesStoreError(
                    f"Could not save the notes file at {self.path}: {exc}"
                ) from exc
            finally:
                if temp_path.exists():
                    try:
                        temp_path.unlink()
                    except OSError:
                        pass

    # -- domain helpers --------------------------------------------------------
    @staticmethod
    def _normalise_title(title: str) -> str:
        return " ".join(title.strip().split())

    def _validate_title(self, title: str) -> str:
        title = self._normalise_title(title)
        if not title:
            raise NotesStoreError(
                "A note title is required. Please provide a non-empty 'title'."
            )
        if len(title) > self.MAX_TITLE_LENGTH:
            raise NotesStoreError(
                f"The note title is too long (maximum {self.MAX_TITLE_LENGTH} characters)."
            )
        return title

    def _validate_content(self, content: str) -> str:
        content = content.strip()
        if not content:
            raise NotesStoreError("Note content cannot be empty.")
        if len(content) > self.MAX_CONTENT_LENGTH:
            raise NotesStoreError(
                f"The note content is too long (maximum {self.MAX_CONTENT_LENGTH} characters)."
            )
        return content

    @staticmethod
    def _find_index(notes: list[dict[str, Any]], title: str) -> int | None:
        needle = title.casefold()
        for index, note in enumerate(notes):
            if str(note.get("title", "")).casefold() == needle:
                return index
        return None

    @staticmethod
    def _titles(notes: list[dict[str, Any]]) -> list[str]:
        return [str(note.get("title", "")) for note in notes]

    def _public_note(self, note: dict[str, Any]) -> dict[str, Any]:
        return {
            "title": str(note.get("title", "")),
            "content": str(note.get("content", "")),
            "created_at": str(note.get("created_at", "")),
            "updated_at": str(note.get("updated_at", "")),
        }

    def save(self, title: str, content: str, *, must_be_new: bool = False) -> dict[str, Any]:
        title = self._validate_title(title)
        content = self._validate_content(content)

        with self._lock:
            data = self._read()
            notes: list[dict[str, Any]] = data["notes"]
            index = self._find_index(notes, title)
            now = datetime.now().astimezone().isoformat(timespec="seconds")

            if index is None:
                note = {
                    "title": title,
                    "content": content,
                    "created_at": now,
                    "updated_at": now,
                }
                notes.append(note)
                data["notes"] = notes
                self._write(data)
                return {
                    "success": True,
                    "message": f"Created note '{title}'.",
                    "note": self._public_note(note),
                }

            if must_be_new:
                raise NotesStoreError(
                    f"A note titled '{title}' already exists. "
                    "Use action='save' to update it."
                )

            notes[index]["content"] = content
            notes[index]["title"] = title
            notes[index]["updated_at"] = now
            self._write(data)
            return {
                "success": True,
                "message": f"Updated note '{title}'.",
                "note": self._public_note(notes[index]),
            }

    def search(self, query: str) -> dict[str, Any]:
        query = query.strip()
        if not query:
            raise NotesStoreError("A search query is required.")
        needle = query.casefold()
        with self._lock:
            notes = self._read()["notes"]
            matches = [
                self._public_note(note)
                for note in notes
                if needle in str(note.get("title", "")).casefold()
                or needle in str(note.get("content", "")).casefold()
            ]
        return {
            "success": True,
            "query": query,
            "count": len(matches),
            "notes": matches,
            "message": (
                f"Found {len(matches)} matching note(s)."
                if matches
                else f"No notes matched '{query}'."
            ),
        }

    def list_all(self) -> dict[str, Any]:
        with self._lock:
            notes = [self._public_note(n) for n in self._read()["notes"]]
        notes.sort(key=lambda note: note.get("updated_at", ""), reverse=True)
        return {
            "success": True,
            "count": len(notes),
            "notes": notes,
            "message": (
                f"You have {len(notes)} saved note(s)."
                if notes
                else "You do not have any saved notes yet."
            ),
        }

    def get(self, title: str) -> dict[str, Any]:
        title = self._normalise_title(title)
        if not title:
            raise NotesStoreError("A note title is required to retrieve a note.")
        with self._lock:
            notes = self._read()["notes"]
            index = self._find_index(notes, title)
            if index is None:
                return {
                    "success": False,
                    "error": f"No note found titled '{title}'.",
                    "available_titles": self._titles(notes),
                }
            return {
                "success": True,
                "note": self._public_note(notes[index]),
                "message": f"Retrieved note '{notes[index].get('title', title)}'.",
            }

    def delete(self, title: str) -> dict[str, Any]:
        title = self._normalise_title(title)
        if not title:
            raise NotesStoreError("A note title is required to delete a note.")
        with self._lock:
            data = self._read()
            notes: list[dict[str, Any]] = data["notes"]
            index = self._find_index(notes, title)
            if index is None:
                return {
                    "success": False,
                    "error": f"No note found titled '{title}'.",
                    "available_titles": self._titles(notes),
                }
            removed = notes.pop(index)
            data["notes"] = notes
            self._write(data)
        return {
            "success": True,
            "message": f"Deleted note '{removed.get('title', title)}'.",
            "deleted_title": str(removed.get("title", title)),
        }


NOTES_FILE = _resolve_notes_file()
notes_store = NotesStore(NOTES_FILE)

mcp = FastMCP(
    name="AI Personal Assistant Tools",
    instructions=(
        "This MCP server provides three tools: calculator for arithmetic, "
        "get_current_datetime for the current date/time, and manage_notes for "
        "creating, saving, searching, listing, retrieving, and deleting notes."
    ),
    log_level="WARNING",
)


# ---------------------------------------------------------------------------
# Tool 1: Calculator
# ---------------------------------------------------------------------------
_OPERATION_ALIASES = {
    "add": "add",
    "addition": "add",
    "plus": "add",
    "sum": "add",
    "+": "add",
    "subtract": "subtract",
    "subtraction": "subtract",
    "minus": "subtract",
    "difference": "subtract",
    "-": "subtract",
    "multiply": "multiply",
    "multiplication": "multiply",
    "multiplied": "multiply",
    "times": "multiply",
    "product": "multiply",
    "*": "multiply",
    "×": "multiply",
    "x": "multiply",
    "divide": "divide",
    "division": "divide",
    "divided": "divide",
    "quotient": "divide",
    "/": "divide",
    "÷": "divide",
}


def _clean_number(value: float) -> int | float:
    return int(value) if float(value).is_integer() else value


@mcp.tool(
    name="calculator",
    description=(
        "Perform basic arithmetic accurately. Use this tool for any addition, "
        "subtraction, multiplication, or division instead of calculating in your "
        "head. Operations: add, subtract, multiply, divide."
    ),
)
def calculator(
    operation: Annotated[
        str,
        Field(description="Arithmetic operation: add, subtract, multiply, or divide."),
    ],
    a: Annotated[float, Field(description="The first number.")],
    b: Annotated[float, Field(description="The second number.")],
) -> dict[str, Any]:
    """Calculate the result of a basic arithmetic operation."""

    if not math.isfinite(a) or not math.isfinite(b):
        return {
            "success": False,
            "error": "Both numbers must be finite numbers.",
        }

    raw_operation = str(operation).strip().casefold()
    normalised = _OPERATION_ALIASES.get(raw_operation)
    if normalised is None:
        return {
            "success": False,
            "error": (
                f"Unsupported operation '{operation}'. "
                "Use one of: add, subtract, multiply, divide."
            ),
        }

    if normalised == "divide" and b == 0:
        return {
            "success": False,
            "operation": normalised,
            "a": _clean_number(a),
            "b": _clean_number(b),
            "error": "Division by zero is not allowed.",
        }

    try:
        if normalised == "add":
            result = a + b
        elif normalised == "subtract":
            result = a - b
        elif normalised == "multiply":
            result = a * b
        else:
            result = a / b
    except (ArithmeticError, ValueError) as exc:
        return {"success": False, "error": f"Calculation failed: {exc}"}

    if not math.isfinite(result):
        return {
            "success": False,
            "error": "The calculation produced a result that is too large to represent.",
        }

    symbols = {"add": "+", "subtract": "-", "multiply": "×", "divide": "÷"}
    a_display = _clean_number(a)
    b_display = _clean_number(b)
    result_display = _clean_number(result)
    return {
        "success": True,
        "operation": normalised,
        "a": a_display,
        "b": b_display,
        "result": result_display,
        "expression": f"{a_display} {symbols[normalised]} {b_display} = {result_display}",
    }


# ---------------------------------------------------------------------------
# Tool 2: Date and time
# ---------------------------------------------------------------------------
@mcp.tool(
    name="get_current_datetime",
    description=(
        "Get the current local date, time, day of the week, timezone, and Unix "
        "timestamp. Use this whenever the user asks about today's date, the "
        "current time, or the current day."
    ),
)
def get_current_datetime() -> dict[str, Any]:
    """Return structured information about the current local date and time."""

    now = datetime.now().astimezone()
    return {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "day": now.strftime("%A"),
        "iso_datetime": now.isoformat(timespec="seconds"),
        "timezone": now.tzname() or "local",
        "utc_offset": now.strftime("%z"),
        "unix_timestamp": int(now.timestamp()),
    }


# ---------------------------------------------------------------------------
# Tool 3: Notes management
# ---------------------------------------------------------------------------
_ACTION_ALIASES = {
    "create": "create",
    "add": "save",
    "save": "save",
    "update": "save",
    "store": "save",
    "search": "search",
    "find": "search",
    "list": "list",
    "list_all": "list",
    "all": "list",
    "retrieve_all": "list",
    "show_all": "list",
    "get": "get",
    "retrieve": "get",
    "read": "get",
    "show": "get",
    "open": "get",
    "delete": "delete",
    "remove": "delete",
}


@mcp.tool(
    name="manage_notes",
    description=(
        "Create, save, search, list, retrieve, or delete notes stored in a local "
        "JSON file. Actions: 'save' creates or updates a note (requires title and "
        "content), 'create' creates a new note (requires title and content, fails "
        "if it exists), 'search' finds notes by keyword (requires query), 'list' "
        "returns all saved notes, 'get' retrieves one note by exact title, and "
        "'delete' removes a note by exact title."
    ),
)
def manage_notes(
    action: Annotated[
        str,
        Field(
            description=(
                "One of: save, create, search, list, get, delete. "
                "Use 'save' to create or update a note."
            )
        ),
    ],
    title: Annotated[
        str,
        Field(description="Note title (required for save, create, get, delete)."),
    ] = "",
    content: Annotated[
        str,
        Field(description="Note content (required for save and create)."),
    ] = "",
    query: Annotated[
        str,
        Field(description="Search keyword (required for search)."),
    ] = "",
) -> dict[str, Any]:
    """Manage notes stored in a local JSON file."""

    normalised = _ACTION_ALIASES.get(str(action).strip().casefold())
    if normalised is None:
        return {
            "success": False,
            "error": (
                f"Unsupported action '{action}'. "
                "Use one of: save, create, search, list, get, delete."
            ),
        }

    try:
        if normalised == "save":
            return notes_store.save(title, content)
        if normalised == "create":
            return notes_store.save(title, content, must_be_new=True)
        if normalised == "search":
            return notes_store.search(query)
        if normalised == "list":
            return notes_store.list_all()
        if normalised == "get":
            return notes_store.get(title)
        return notes_store.delete(title)
    except NotesStoreError as exc:
        return {"success": False, "error": str(exc)}
    except Exception as exc:  # Defensive: never let a tool call crash the server.
        logger.exception("Unexpected error in manage_notes")
        return {
            "success": False,
            "error": f"An unexpected error occurred while managing notes: {exc}",
        }


def main() -> None:
    """Start the MCP server using the stdio transport."""

    logger.info("Starting MCP server; notes file: %s", NOTES_FILE)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
