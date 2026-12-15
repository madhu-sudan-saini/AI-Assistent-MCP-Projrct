"""LLM agent that selects and executes MCP tools through Ollama."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
import ollama
from ollama import ResponseError

from mcp_client import MCPClient, MCPClientError, MCPTool, ToolResult
from utils.config import Settings, get_settings

logger = logging.getLogger("ai-assistant.agent")

SYSTEM_PROMPT = """You are AI Personal Assistant, a helpful assistant with access to external tools through the Model Context Protocol (MCP).

You have these tools:
1. calculator - Use it for every arithmetic calculation (addition, subtraction, multiplication, division). Never calculate mentally when this tool is available.
2. get_current_datetime - Use it whenever the user asks for the current date, time, day, or anything that depends on "today" or "now". Never guess the date.
3. manage_notes - Use it to save/create notes, search notes, list all notes, retrieve a note by title, or delete a note. Notes are persisted in a local JSON file.
   - To save: action="save", title="...", content="..."
   - To retrieve: action="get", title="..."
   - To search: action="search", query="..."
   - To list: action="list"
   - To delete: action="delete", title="..."

Rules:
- Choose tools based on the user's intent. If a tool is needed, call it instead of inventing an answer.
- You may call more than one tool when necessary.
- After receiving tool results, use them to generate a clear, natural-language final answer.
- Never claim a tool was used unless it actually was.
- If a tool returns an error, explain the problem plainly and ask the user for the missing or corrected information. Do not crash or expose stack traces.
- If no tool is needed, answer normally and concisely.
- Use Markdown for readable answers when helpful.
"""


class AgentError(RuntimeError):
    """Base class for user-facing agent errors."""


class AgentInputError(AgentError):
    """Raised for invalid user input."""


class OllamaConnectionError(AgentError):
    """Raised when Ollama cannot be reached."""


class LLMConfigurationError(AgentError):
    """Raised for missing models or unsupported tool calling."""


class LLMResponseError(AgentError):
    """Raised when Ollama returns an unexpected response."""


@dataclass
class ToolExecution:
    """A record of one tool execution during an assistant turn."""

    name: str
    arguments: dict[str, Any]
    result: ToolResult
    duration_ms: float

    @property
    def is_error(self) -> bool:
        return not self.result.ok


@dataclass
class AgentResponse:
    """Final response plus the tools used to produce it."""

    content: str
    tool_executions: list[ToolExecution] = field(default_factory=list)
    model: str = ""
    iterations: int = 0
    warning: str | None = None


@dataclass
class LLMStatus:
    """Health information for the Ollama connection, used by the sidebar."""

    connected: bool
    model: str
    model_available: bool
    available_models: list[str] = field(default_factory=list)
    error: str | None = None


def _tool_call_parts(tool_call: Any) -> tuple[str, Any]:
    """Extract (name, raw_arguments) from an Ollama tool call object or dict."""

    function = getattr(tool_call, "function", None)
    if function is None and isinstance(tool_call, Mapping):
        function = tool_call.get("function")
    if function is None:
        return "", None

    if isinstance(function, Mapping):
        return str(function.get("name", "")), function.get("arguments")
    return str(getattr(function, "name", "")), getattr(function, "arguments", None)


def _normalise_arguments(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Return (arguments, error). Arguments must be a JSON object."""

    if raw is None:
        return {}, None
    if isinstance(raw, Mapping):
        return dict(raw), None
    if isinstance(raw, str):
        if not raw.strip():
            return {}, None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, f"Tool arguments were not valid JSON: {exc}"
        if not isinstance(parsed, Mapping):
            return None, "Tool arguments must be a JSON object."
        return dict(parsed), None
    return None, f"Unsupported tool arguments type: {type(raw).__name__}."


class AIAgent:
    """Coordinates Ollama, the MCP client, and the tool-calling loop."""

    def __init__(
        self,
        settings: Settings | None = None,
        mcp_client: MCPClient | None = None,
        ollama_client: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._mcp = mcp_client or MCPClient(
            self.settings.mcp_server_script,
            env={"NOTES_FILE": str(self.settings.notes_file)},
            working_directory=self.settings.mcp_server_script.parent,
            tool_timeout=self.settings.tool_timeout,
        )
        self._ollama = ollama_client or ollama.Client(
            host=self.settings.ollama_base_url,
            timeout=self.settings.ollama_timeout,
        )
        # Keep sidebar health checks snappy even if Ollama is unreachable.
        self._status_ollama = ollama.Client(
            host=self.settings.ollama_base_url,
            timeout=min(5.0, self.settings.ollama_timeout),
        )
        self._tools: list[MCPTool] = []

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------
    def connect(self) -> list[MCPTool]:
        """Connect to the MCP server and discover its tools."""

        tools = self._mcp.start()
        self._tools = list(tools)
        logger.info(
            "MCP connected with %d tool(s): %s",
            len(self._tools),
            ", ".join(tool.name for tool in self._tools) or "(none)",
        )
        return list(self._tools)

    def refresh_tools(self) -> list[MCPTool]:
        """Re-run MCP list_tools to pick up dynamic changes."""

        self._tools = list(self._mcp.refresh_tools())
        return list(self._tools)

    def close(self) -> None:
        try:
            self._mcp.close()
        except Exception:  # pragma: no cover - close must never raise
            logger.debug("Error while closing the MCP client", exc_info=True)

    @property
    def is_connected(self) -> bool:
        return self._mcp.is_connected

    @property
    def tools(self) -> list[MCPTool]:
        return list(self._tools)

    @property
    def model(self) -> str:
        return self.settings.ollama_model

    def check_llm(self) -> LLMStatus:
        """Check whether Ollama is reachable and the configured model exists."""

        try:
            response = self._status_ollama.list()
        except Exception as exc:  # noqa: BLE001 - converted into status
            return LLMStatus(
                connected=False,
                model=self.model,
                model_available=False,
                error=self._connection_hint(exc),
            )

        models: list[str] = []
        for item in getattr(response, "models", None) or []:
            name = getattr(item, "model", None) or getattr(item, "name", None)
            if name:
                models.append(str(name))

        model_available = any(self._model_matches(name, self.model) for name in models)
        error = None
        if not model_available:
            error = (
                f"Model '{self.model}' is not installed. "
                f"Run: ollama pull {self.model}"
            )
        return LLMStatus(
            connected=True,
            model=self.model,
            model_available=model_available,
            available_models=sorted(models),
            error=error,
        )

    @staticmethod
    def _model_matches(installed: str, requested: str) -> bool:
        if installed == requested:
            return True
        if ":" not in requested and installed == f"{requested}:latest":
            return True
        return bool(":" not in installed and requested == f"{installed}:latest")

    @staticmethod
    def _connection_hint(exc: Exception) -> str:
        if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, ConnectionError)):
            return (
                "Cannot connect to Ollama. Make sure Ollama is running "
                "and OLLAMA_BASE_URL is correct."
            )
        if isinstance(exc, httpx.TimeoutException):
            return "Ollama did not respond in time. It may still be loading the model."
        return f"Unexpected Ollama error: {exc}"

    # ------------------------------------------------------------------
    # Conversation
    # ------------------------------------------------------------------
    def chat(
        self,
        user_message: str,
        history: Sequence[Mapping[str, Any]] | None = None,
    ) -> AgentResponse:
        """Run one assistant turn, including any MCP tool calls."""

        if not isinstance(user_message, str) or not user_message.strip():
            raise AgentInputError("Please enter a message.")
        user_message = user_message.strip()
        if len(user_message) > 8_000:
            raise AgentInputError("Your message is too long. Please keep it under 8,000 characters.")

        if not self._mcp.is_connected:
            raise AgentError(
                "The MCP server is not connected. Reconnect from the sidebar and try again."
            )

        if not self._tools:
            self.refresh_tools()

        tools_for_llm = [tool.to_ollama_tool() for tool in self._tools]
        if not tools_for_llm:
            raise AgentError(
                "The MCP server did not expose any tools. Check the server and reconnect."
            )

        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(self._clean_history(history))
        messages.append({"role": "user", "content": user_message})

        executions: list[ToolExecution] = []
        warning: str | None = None

        for iteration in range(1, self.settings.max_tool_iterations + 1):
            response = self._chat_completion(messages, tools_for_llm)
            message = getattr(response, "message", None)
            if message is None:
                raise LLMResponseError("Ollama returned a response without a message.")

            tool_calls = list(getattr(message, "tool_calls", None) or [])
            content = (getattr(message, "content", None) or "").strip()

            if not tool_calls:
                return AgentResponse(
                    content=content or "I couldn't generate a response for that. Please try rephrasing.",
                    tool_executions=executions,
                    model=self.model,
                    iterations=iteration,
                    warning=warning,
                )

            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": content,
            }
            assistant_tool_calls: list[dict[str, Any]] = []
            prepared_calls: list[tuple[str, dict[str, Any] | None, str | None]] = []

            for tool_call in tool_calls:
                name, raw_arguments = _tool_call_parts(tool_call)
                arguments, argument_error = _normalise_arguments(raw_arguments)
                prepared_calls.append((name, arguments, argument_error))
                assistant_tool_calls.append(
                    {
                        "function": {
                            "name": name,
                            "arguments": arguments or {},
                        }
                    }
                )

            # The assistant tool-call message must be appended BEFORE the
            # corresponding tool result messages, otherwise Ollama rejects the
            # conversation structure.
            assistant_message["tool_calls"] = assistant_tool_calls
            messages.append(assistant_message)

            for name, arguments, argument_error in prepared_calls:
                if argument_error is not None or arguments is None:
                    error_result = ToolResult(
                        name=name or "(unknown)",
                        arguments={},
                        is_error=True,
                        text=argument_error or "Invalid arguments.",
                        structured={"success": False, "error": argument_error},
                    )
                    executions.append(
                        ToolExecution(
                            name=error_result.name,
                            arguments={},
                            result=error_result,
                            duration_ms=0.0,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_name": name,
                            "content": error_result.llm_content,
                        }
                    )
                    continue

                execution = self._execute_tool(name, arguments)
                executions.append(execution)
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": execution.result.llm_content,
                    }
                )

        # Safety net: stop tool looping and ask for a final answer without tools.
        warning = (
            "I stopped after the maximum number of tool iterations. "
            "Here is the best answer I can give from the available results."
        )
        logger.warning("Maximum tool iterations reached for one user message.")
        final_response = self._chat_completion(messages, tools=None)
        final_message = getattr(final_response, "message", None)
        final_content = (getattr(final_message, "content", None) or "").strip() if final_message else ""
        if not final_content:
            summary = "; ".join(
                f"{execution.name}: {execution.result.llm_content}" for execution in executions
            )
            final_content = (
                "I completed the requested tool calls but could not compose a final answer. "
                f"Tool results: {summary or 'none'}"
            )
        return AgentResponse(
            content=final_content,
            tool_executions=executions,
            model=self.model,
            iterations=self.settings.max_tool_iterations,
            warning=warning,
        )

    def _clean_history(
        self,
        history: Sequence[Mapping[str, Any]] | None,
    ) -> list[dict[str, str]]:
        """Keep only valid user/assistant text turns for the LLM context."""

        if not history:
            return []
        limit = self.settings.history_limit
        recent = list(history)[-limit:] if limit else []
        cleaned: list[dict[str, str]] = []
        for item in recent:
            role = str(item.get("role", ""))
            content = item.get("content", "")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                cleaned.append({"role": role, "content": content.strip()})
        return cleaned

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> ToolExecution:
        started = time.perf_counter()
        available = {tool.name: tool for tool in self._tools}

        if name not in available:
            result = ToolResult(
                name=name,
                arguments=arguments,
                is_error=True,
                text=(
                    f"Unknown tool '{name}'. Available tools: "
                    + ", ".join(sorted(available))
                ),
                structured={
                    "success": False,
                    "error": f"Unknown tool '{name}'.",
                    "available_tools": sorted(available),
                },
            )
            return ToolExecution(name=name, arguments=arguments, result=result, duration_ms=0.0)

        try:
            logger.info("Calling MCP tool '%s' with arguments %s", name, arguments)
            result = self._mcp.call_tool(name, arguments, timeout=self.settings.tool_timeout)
        except MCPClientError as exc:
            result = ToolResult(
                name=name,
                arguments=arguments,
                is_error=True,
                text=str(exc),
                structured={"success": False, "error": str(exc)},
            )
        except Exception as exc:
            logger.exception("Unexpected error while calling MCP tool '%s'", name)
            result = ToolResult(
                name=name,
                arguments=arguments,
                is_error=True,
                text=f"Unexpected tool error: {exc}",
                structured={"success": False, "error": f"Unexpected tool error: {exc}"},
            )

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        return ToolExecution(name=name, arguments=arguments, result=result, duration_ms=duration_ms)

    def _chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> Any:
        """Call Ollama and translate the most common failures into clear errors."""

        kwargs: dict[str, Any] = {
            "model": self.settings.ollama_model,
            "messages": messages,
            "options": {"temperature": self.settings.ollama_temperature},
        }
        if tools:
            kwargs["tools"] = tools

        try:
            return self._ollama.chat(**kwargs)
        except ResponseError as exc:
            detail = str(getattr(exc, "error", exc)).strip()
            lowered = detail.casefold()
            if "does not support tools" in lowered or "tool" in lowered and "support" in lowered:
                raise LLMConfigurationError(
                    f"The Ollama model '{self.settings.ollama_model}' does not support tool calling. "
                    "Choose a tool-capable model, for example:\n\n"
                    "    ollama pull llama3.2:3b\n\n"
                    "Then set OLLAMA_MODEL=llama3.2:3b in your .env file and restart the app."
                ) from exc
            if "not found" in lowered or getattr(exc, "status_code", None) == 404:
                raise LLMConfigurationError(
                    f"The Ollama model '{self.settings.ollama_model}' is not installed. "
                    f"Run:\n\n    ollama pull {self.settings.ollama_model}\n\n"
                    "Or set OLLAMA_MODEL in .env to an installed tool-capable model."
                ) from exc
            raise LLMResponseError(f"Ollama returned an error: {detail}") from exc
        except (httpx.ConnectError, httpx.ConnectTimeout, ConnectionError) as exc:
            raise OllamaConnectionError(
                "Cannot connect to Ollama at "
                f"{self.settings.ollama_base_url}. Is Ollama running? "
                "Start it with 'ollama serve' (or launch the desktop app) and check "
                "OLLAMA_BASE_URL in your .env file."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMResponseError(
                "Ollama took too long to respond. The model may still be loading. "
                "Try again, or increase OLLAMA_TIMEOUT in your .env file."
            ) from exc
        except Exception as exc:
            raise LLMResponseError(f"Unexpected error while contacting Ollama: {exc}") from exc


def _run_cli() -> None:
    """Tiny command-line harness for testing without Streamlit."""

    import argparse

    parser = argparse.ArgumentParser(description="Ask the AI Personal Assistant a question.")
    parser.add_argument("question", nargs="+", help="Question to ask")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    agent = AIAgent(get_settings())
    try:
        agent.connect()
        response = agent.chat(" ".join(args.question))
        for execution in response.tool_executions:
            status = "ERROR" if execution.is_error else "OK"
            print(f"[MCP tool {execution.name} -> {status}] {execution.result.llm_content}")
        print()
        print(response.content)
    except AgentError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc
    finally:
        agent.close()


if __name__ == "__main__":
    _run_cli()
