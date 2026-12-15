"""A small synchronous wrapper around the official MCP Python client.

The Streamlit app is synchronous, while MCP's ClientSession is asynchronous.
This module runs the official ``ClientSession`` on a dedicated background
asyncio event loop and exposes blocking ``list_tools`` / ``call_tool`` methods.

Communication with the server uses the MCP stdio transport: a child Python
process is started (``mcp_server.py``) and JSON-RPC messages are exchanged over
its stdin/stdout.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import sys
import threading
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger("ai-assistant.mcp-client")


class MCPClientError(RuntimeError):
    """Base class for errors raised by the MCP client wrapper."""


class MCPConnectionError(MCPClientError):
    """Raised when the MCP server cannot be started or the connection is lost."""


class MCPToolError(MCPClientError):
    """Raised when a tool call fails at the MCP protocol level."""


@dataclass(frozen=True)
class MCPTool:
    """A tool discovered dynamically from the MCP server."""

    name: str
    description: str
    input_schema: dict[str, Any]

    @classmethod
    def from_sdk_tool(cls, tool: Any) -> MCPTool:
        return cls(
            name=str(tool.name),
            description=str(tool.description or ""),
            input_schema=dict(tool.inputSchema or {"type": "object", "properties": {}}),
        )

    def to_ollama_tool(self) -> dict[str, Any]:
        """Convert the MCP tool definition to Ollama's tool-calling format."""

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


@dataclass
class ToolResult:
    """Normalised result of an MCP tool invocation."""

    name: str
    arguments: dict[str, Any]
    is_error: bool
    text: str
    structured: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True when the tool neither failed nor returned ``success: false``."""

        return not self.is_error and not (
            isinstance(self.structured, dict)
            and self.structured.get("success") is False
        )

    @property
    def llm_content(self) -> str:
        """The content sent back to the LLM as the tool result."""

        if self.structured is not None:
            import json

            return json.dumps(self.structured, ensure_ascii=False, default=str)
        return self.text or "(The tool returned no output.)"

    @property
    def display_data(self) -> Any:
        """Best representation of the result for the Streamlit UI."""

        if self.structured is not None:
            return self.structured
        return self.text or "(no output)"


def _flatten_exception(exc: BaseException) -> list[str]:
    """Turn nested ExceptionGroups (common with anyio) into readable lines."""

    if isinstance(exc, BaseExceptionGroup):
        messages: list[str] = []
        for inner in exc.exceptions:
            messages.extend(_flatten_exception(inner))
        return messages or [str(exc)]
    message = str(exc).strip()
    return [f"{type(exc).__name__}: {message}" if message else type(exc).__name__]


class MCPClient:
    """Owns a persistent MCP stdio connection on a background asyncio loop."""

    def __init__(
        self,
        server_script: str | Path,
        *,
        python_executable: str | None = None,
        env: dict[str, str] | None = None,
        working_directory: str | Path | None = None,
        startup_timeout: float = 40.0,
        tool_timeout: float = 60.0,
    ) -> None:
        self.server_script = Path(server_script).resolve()
        self.python_executable = python_executable or sys.executable or "python"
        self.extra_env = dict(env or {})
        self.working_directory = Path(working_directory).resolve() if working_directory else self.server_script.parent
        self.startup_timeout = startup_timeout
        self.tool_timeout = tool_timeout

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._shutdown_event: asyncio.Event | None = None
        self._ready = threading.Event()
        self._close_requested = threading.Event()
        self._startup_error: BaseException | None = None
        self._runtime_error: BaseException | None = None
        self._state_lock = threading.RLock()
        self._server_tools: list[MCPTool] = []

        atexit.register(self.close)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def is_connected(self) -> bool:
        with self._state_lock:
            return (
                self._session is not None
                and self._thread is not None
                and self._thread.is_alive()
            )

    @property
    def server_command(self) -> str:
        return f'"{self.python_executable}" "{self.server_script}"'

    def start(self, timeout: float | None = None) -> list[MCPTool]:
        """Start the server subprocess and initialise an MCP session.

        Returns the tools discovered with ``list_tools``.
        """

        with self._state_lock:
            if self.is_connected:
                return list(self._server_tools)

            self._ready.clear()
            self._close_requested.clear()
            self._startup_error = None
            self._runtime_error = None
            self._session = None
            self._server_tools = []

            thread = threading.Thread(
                target=self._thread_main,
                name="mcp-client-loop",
                daemon=True,
            )
            self._thread = thread
            thread.start()

        timeout = self.startup_timeout if timeout is None else timeout
        if not self._ready.wait(timeout):
            self.close()
            raise MCPConnectionError(
                "Timed out while starting the MCP server. "
                f"Command: {self.server_command}. "
                "Check that the server script exists and the Python environment is valid."
            )

        if self._startup_error is not None:
            details = "\n".join(_flatten_exception(self._startup_error))
            self.close()
            raise MCPConnectionError(
                "Could not connect to the MCP server.\n"
                f"Command: {self.server_command}\n"
                f"Details: {details}"
            )

        return self.refresh_tools()

    def close(self) -> None:
        """Stop the session and the server subprocess."""

        with self._state_lock:
            thread = self._thread
            loop = self._loop
            shutdown_event = self._shutdown_event

        self._close_requested.set()
        if thread is None:
            return

        if loop is not None and loop.is_running():
            try:
                if shutdown_event is not None:
                    loop.call_soon_threadsafe(shutdown_event.set)
                else:
                    loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass

        if thread is not threading.current_thread():
            thread.join(timeout=10)

        with self._state_lock:
            self._session = None
            self._thread = None
            self._loop = None
            self._shutdown_event = None
            self._server_tools = []

        if thread.is_alive():
            logger.warning("MCP client thread did not stop cleanly; it will exit as a daemon.")

    # ------------------------------------------------------------------
    # Background event loop
    # ------------------------------------------------------------------
    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        with self._state_lock:
            self._loop = loop
        try:
            loop.run_until_complete(self._serve())
        except BaseException as exc:
            logger.debug("MCP client loop stopped with an error", exc_info=exc)
            if not self._ready.is_set():
                self._startup_error = exc
            else:
                self._runtime_error = exc
            self._ready.set()
        finally:
            try:
                pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:  # pragma: no cover - best-effort cleanup
                logger.debug("Error while cancelling MCP tasks", exc_info=True)
            finally:
                loop.close()
                with self._state_lock:
                    self._session = None
                    if self._loop is loop:
                        self._loop = None
                self._ready.set()

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.update(self.extra_env)
        env.setdefault("PYTHONUNBUFFERED", "1")
        # The stdio transport carries UTF-8 JSON. Force the child process to
        # use UTF-8 on Windows as well, otherwise non-ASCII note content and
        # symbols such as × or ÷ are corrupted by the cp1252 default.
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        return env

    async def _serve(self) -> None:
        self._shutdown_event = asyncio.Event()
        server_params = StdioServerParameters(
            command=self.python_executable,
            args=[str(self.server_script)],
            env=self._build_env(),
            cwd=self.working_directory,
            encoding="utf-8",
            encoding_error_handler="replace",
        )

        try:
            async with (
                stdio_client(server_params, errlog=sys.stderr) as (read_stream, write_stream),
                ClientSession(read_stream, write_stream) as session,
            ):
                await asyncio.wait_for(session.initialize(), timeout=self.startup_timeout)
                with self._state_lock:
                    self._session = session
                self._ready.set()
                logger.info("Connected to MCP server: %s", self.server_command)

                if self._close_requested.is_set():
                    return
                await self._shutdown_event.wait()
        except BaseException:
            if self._close_requested.is_set():
                logger.debug("MCP connection closed during shutdown.")
                return
            raise
        finally:
            with self._state_lock:
                self._session = None

    # ------------------------------------------------------------------
    # Blocking API
    # ------------------------------------------------------------------
    def _run_coroutine(self, coroutine: Any, timeout: float, error_cls: type[MCPClientError], description: str) -> Any:
        with self._state_lock:
            loop = self._loop
            session = self._session
            runtime_error = self._runtime_error

        if loop is None or session is None or not loop.is_running():
            details = f" Details: {runtime_error}" if runtime_error else ""
            close = getattr(coroutine, "close", None)
            if callable(close):
                close()
            raise MCPConnectionError(
                f"The MCP server is not connected, so {description} could not be completed.{details}"
            )

        try:
            future = asyncio.run_coroutine_threadsafe(coroutine, loop)
        except RuntimeError as exc:
            close = getattr(coroutine, "close", None)
            if callable(close):
                close()
            raise MCPConnectionError(
                f"The MCP event loop is unavailable while trying to {description}: {exc}"
            ) from exc

        try:
            return future.result(timeout=timeout)
        except FutureTimeoutError as exc:
            future.cancel()
            raise error_cls(f"Timed out while trying to {description}.") from exc
        except MCPClientError:
            raise
        except Exception as exc:
            raise error_cls(f"Failed while trying to {description}: {exc}") from exc

    def refresh_tools(self, timeout: float | None = None) -> list[MCPTool]:
        """Discover tools dynamically using the MCP ``list_tools`` request."""

        timeout = self.tool_timeout if timeout is None else timeout
        tools = self._run_coroutine(
            self._list_tools_async(),
            timeout,
            MCPClientError,
            "list MCP tools",
        )
        with self._state_lock:
            self._server_tools = list(tools)
        return list(tools)

    async def _list_tools_async(self) -> list[MCPTool]:
        session = self._session
        if session is None:
            raise MCPConnectionError("The MCP session is not available.")

        discovered: list[MCPTool] = []
        cursor: str | None = None
        while True:
            result = await session.list_tools(cursor=cursor)
            discovered.extend(MCPTool.from_sdk_tool(tool) for tool in result.tools)
            cursor = getattr(result, "nextCursor", None)
            if not cursor:
                break
        return discovered

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> ToolResult:
        """Execute a tool through MCP and return a normalised result."""

        arguments = dict(arguments or {})
        timeout = self.tool_timeout if timeout is None else timeout
        result = self._run_coroutine(
            self._call_tool_async(name, arguments, timeout),
            timeout + 5,
            MCPToolError,
            f"call tool '{name}'",
        )
        return self._normalise_tool_result(name, arguments, result)

    async def _call_tool_async(
        self,
        name: str,
        arguments: dict[str, Any],
        timeout: float,
    ) -> Any:
        session = self._session
        if session is None:
            raise MCPConnectionError("The MCP session is not available.")
        return await session.call_tool(
            name,
            arguments,
            read_timeout_seconds=timedelta(seconds=timeout),
        )

    @staticmethod
    def _normalise_tool_result(name: str, arguments: dict[str, Any], result: Any) -> ToolResult:
        text_parts: list[str] = []
        for item in getattr(result, "content", []) or []:
            text = getattr(item, "text", None)
            if text is not None:
                text_parts.append(str(text))
            else:
                text_parts.append(str(item))
        text = "\n".join(text_parts).strip()

        structured = getattr(result, "structuredContent", None)
        if structured is None and text:
            try:
                import json

                parsed = json.loads(text)
                if isinstance(parsed, (dict, list)):
                    structured = parsed
            except (json.JSONDecodeError, TypeError):
                pass

        return ToolResult(
            name=name,
            arguments=arguments,
            is_error=bool(getattr(result, "isError", False)),
            text=text,
            structured=structured,
        )
