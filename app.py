"""Streamlit chat interface for the AI Personal Assistant."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import streamlit as st

from ai_agent import AgentError, AIAgent, LLMStatus, ToolExecution
from utils.config import ConfigurationError, get_settings

st.set_page_config(
    page_title="AI Personal Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

_ENV_KEYS = (
    "OLLAMA_MODEL",
    "OLLAMA_BASE_URL",
    "OLLAMA_API_KEY",
    "OLLAMA_TIMEOUT",
    "OLLAMA_TEMPERATURE",
    "MCP_MAX_TOOL_ITERATIONS",
    "CHAT_HISTORY_LIMIT",
    "MCP_SERVER_SCRIPT",
    "NOTES_FILE",
    "MCP_TOOL_TIMEOUT",
    "LOG_LEVEL",
)


def _apply_streamlit_secrets() -> None:
    """Expose Streamlit secrets as environment variables.

    Locally the app is configured through ``.env``. On Streamlit Community
    Cloud there is no ``.env`` file, so the same settings can be provided in
    the app's Secrets dashboard. Real environment variables always win.
    """

    try:
        secrets = st.secrets
    except Exception:  # no secrets.toml configured (normal for local runs)
        return

    for key in _ENV_KEYS:
        if os.getenv(key):
            continue
        try:
            value = secrets[key]
        except Exception:  # key not present in secrets
            continue
        if value is not None:
            os.environ[key] = str(value)


_apply_streamlit_secrets()


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        :root {
            --brand-1: #6366f1;
            --brand-2: #8b5cf6;
            --brand-3: #06b6d4;
            --ink: #0f172a;
            --muted: #64748b;
        }

        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
            max-width: 1100px;
        }

        .hero {
            position: relative;
            overflow: hidden;
            padding: 1.6rem 1.8rem;
            border-radius: 20px;
            margin-bottom: 1.25rem;
            color: #ffffff;
            background: linear-gradient(135deg, var(--brand-1) 0%, var(--brand-2) 55%, var(--brand-3) 120%);
            box-shadow: 0 18px 45px rgba(79, 70, 229, 0.22);
        }

        .hero::after {
            content: "";
            position: absolute;
            width: 280px;
            height: 280px;
            right: -80px;
            top: -120px;
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.13);
        }

        .hero-kicker {
            font-size: 0.72rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            font-weight: 700;
            opacity: 0.9;
            margin-bottom: 0.4rem;
        }

        .hero h1 {
            margin: 0;
            font-size: clamp(1.7rem, 3.4vw, 2.5rem);
            line-height: 1.15;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #ffffff;
        }

        .hero p {
            margin: 0.55rem 0 0;
            max-width: 680px;
            font-size: 0.98rem;
            line-height: 1.55;
            color: rgba(255, 255, 255, 0.92);
        }

        div[data-testid="stChatMessage"] {
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 16px;
            padding: 0.65rem 0.8rem;
            margin-bottom: 0.7rem;
            background: rgba(255, 255, 255, 0.55);
        }

        div[data-testid="stChatMessage"] p {
            line-height: 1.6;
        }

        .empty-state {
            border: 1px dashed rgba(99, 102, 241, 0.35);
            border-radius: 16px;
            padding: 1.2rem 1.3rem;
            background: rgba(99, 102, 241, 0.04);
            margin: 0.4rem 0 1.1rem;
        }

        .empty-state h3 {
            margin: 0 0 0.35rem;
            font-size: 1.02rem;
            color: #312e81;
        }

        .empty-state p {
            margin: 0;
            color: #475569;
            font-size: 0.92rem;
        }

        .tool-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.7rem;
            margin-top: 0.65rem;
        }

        .tool-card {
            border: 1px solid rgba(148, 163, 184, 0.3);
            border-radius: 12px;
            padding: 0.75rem 0.85rem;
            background: #ffffff;
        }

        .tool-card strong {
            color: #1e293b;
            font-size: 0.9rem;
        }

        .tool-card span {
            display: block;
            color: #64748b;
            font-size: 0.8rem;
            margin-top: 0.2rem;
            line-height: 1.4;
        }

        .example {
            font-size: 0.85rem;
            color: #475569;
            padding: 0.32rem 0;
        }

        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.22);
        }

        @media (max-width: 640px) {
            .block-container { padding-top: 0.8rem; }
            .hero { padding: 1.2rem; border-radius: 16px; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
try:
    SETTINGS = get_settings()
except ConfigurationError as exc:
    st.error(f"Configuration error: {exc}")
    st.stop()

logging.basicConfig(
    level=getattr(logging, SETTINGS.log_level, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("ai-assistant.app")

TOOL_ICONS = {
    "calculator": "🧮",
    "get_current_datetime": "🕒",
    "manage_notes": "📝",
}
TOOL_SUMMARIES = {
    "calculator": "Accurate arithmetic: add, subtract, multiply, divide.",
    "get_current_datetime": "Current date, time, day, and timezone.",
    "manage_notes": "Save, search, list, retrieve, and delete notes.",
}


def _initialise_session() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "connection_error" not in st.session_state:
        st.session_state.connection_error = None
    if "llm_status" not in st.session_state:
        st.session_state.llm_status = None
        st.session_state.llm_status_time = 0.0

    if "agent" not in st.session_state:
        agent = AIAgent(SETTINGS)
        error: str | None = None
        try:
            agent.connect()
        except Exception as exc:
            logger.exception("Failed to connect to the MCP server")
            error = str(exc)
            agent.close()
        st.session_state.agent = agent
        st.session_state.connection_error = error


_initialise_session()
agent: AIAgent = st.session_state.agent


def _reconnect_mcp() -> None:
    try:
        agent.close()
        agent.connect()
        st.session_state.connection_error = None
        st.session_state.llm_status_time = 0.0
    except Exception as exc:
        logger.exception("MCP reconnect failed")
        st.session_state.connection_error = str(exc)


def _refresh_tools() -> None:
    try:
        agent.refresh_tools()
        st.session_state.connection_error = None
    except Exception as exc:
        logger.exception("Refreshing MCP tools failed")
        st.session_state.connection_error = str(exc)


def _get_llm_status(force: bool = False) -> LLMStatus:
    now = time.time()
    cached = st.session_state.llm_status
    if (
        force
        or cached is None
        or now - float(st.session_state.llm_status_time) > 10.0
    ):
        try:
            cached = agent.check_llm()
        except Exception as exc:  # noqa: BLE001 - defensive
            cached = LLMStatus(
                connected=False,
                model=agent.model,
                model_available=False,
                error=f"Could not check Ollama: {exc}",
            )
        st.session_state.llm_status = cached
        st.session_state.llm_status_time = now
    return cached


def _serialise_executions(executions: list[ToolExecution]) -> list[dict[str, Any]]:
    return [
        {
            "name": execution.name,
            "arguments": execution.arguments,
            "result": execution.result.display_data,
            "is_error": execution.is_error,
            "duration_ms": execution.duration_ms,
        }
        for execution in executions
    ]


def _render_tool_executions(records: list[dict[str, Any]]) -> None:
    for record in records:
        name = record.get("name", "unknown")
        failed = bool(record.get("is_error"))
        icon = "❌" if failed else "✅"
        duration = record.get("duration_ms", 0)
        label = f"{icon} MCP tool · {name} · {duration} ms"
        with st.expander(label, expanded=False):
            st.markdown("**Arguments**")
            st.json(record.get("arguments", {}))
            st.markdown("**MCP result**")
            st.json(record.get("result", {}))
            if failed:
                st.caption(
                    "This tool reported an error. The assistant was given the error "
                    "and asked to explain it rather than crash."
                )


def _render_assistant_meta(message: dict[str, Any]) -> None:
    details: list[str] = []
    if message.get("model"):
        details.append(f"Model: `{message['model']}`")
    records = message.get("tools") or []
    if records:
        details.append(f"{len(records)} MCP tool call(s)")
    if details:
        st.caption(" · ".join(details))


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
llm_status = _get_llm_status()

with st.sidebar:
    st.markdown("### ⚙️ Control Center")
    st.caption("Live status for the MCP server and local LLM.")

    mcp_connected = agent.is_connected
    if mcp_connected:
        st.success("MCP server connected", icon="✅")
    else:
        st.error("MCP server disconnected", icon="❌")

    if not mcp_connected and st.session_state.connection_error:
        with st.expander("Connection details", expanded=False):
            st.code(st.session_state.connection_error, language="text")

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Reconnect", use_container_width=True, type="primary"):
            with st.spinner("Starting MCP server..."):
                _reconnect_mcp()
            st.rerun()
    with col_b:
        if st.button("Refresh tools", use_container_width=True, disabled=not mcp_connected):
            with st.spinner("Discovering tools..."):
                _refresh_tools()
            st.rerun()

    st.divider()

    if llm_status.connected and llm_status.model_available:
        st.success("Ollama connected", icon="✅")
    elif llm_status.connected:
        st.warning("Model not installed", icon="⚠️")
    else:
        st.error("Ollama unavailable", icon="❌")

    st.markdown(f"**Model** · `{SETTINGS.ollama_model}`")
    st.markdown(f"**Ollama URL** · `{SETTINGS.ollama_base_url}`")
    if llm_status.error:
        with st.expander("Ollama details", expanded=False):
            st.code(llm_status.error, language="text")
            if llm_status.available_models:
                st.caption("Installed models: " + ", ".join(llm_status.available_models))
    elif llm_status.available_models and st.toggle("Show installed models", value=False):
        st.caption(", ".join(llm_status.available_models))

    st.divider()

    st.markdown("### 🧰 Available MCP Tools")
    if agent.tools:
        for tool in agent.tools:
            icon = TOOL_ICONS.get(tool.name, "🔧")
            with st.expander(f"{icon} {tool.name}"):
                st.caption(tool.description or TOOL_SUMMARIES.get(tool.name, "MCP tool"))
                st.markdown("**Input schema**")
                st.json(tool.input_schema)
    else:
        st.info(
            "No tools discovered. The MCP server must be connected for tools to appear."
        )

    if mcp_connected and len(agent.tools) != 3:
        st.warning(f"Expected 3 MCP tools, discovered {len(agent.tools)}.")

    st.divider()
    if st.button(
        "🗑️ Clear chat",
        use_container_width=True,
        disabled=not st.session_state.messages,
    ):
        st.session_state.messages = []
        st.rerun()

    st.caption("All tool calls run through the MCP stdio client-server protocol.")


# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">MCP · Ollama · Streamlit</div>
        <h1>AI Personal Assistant</h1>
        <p>
            Ask questions in natural language. A local LLM decides which MCP tool to use,
            the tool runs in a separate MCP server, and the result is sent back to the
            model for a final answer.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.markdown(
        """
        <div class="empty-state">
            <h3>👋 What can I help you with?</h3>
            <p>I can calculate, tell you the current date and time, and manage your notes.</p>
            <div class="tool-grid">
                <div class="tool-card"><strong>🧮 Calculator</strong><span>“What is 25 multiplied by 8?”</span></div>
                <div class="tool-card"><strong>🕒 Date &amp; Time</strong><span>“What is today's date and time?”</span></div>
                <div class="tool-card"><strong>📝 Notes</strong><span>“Save a note titled Python with content ...”</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="example">Try: “Show me all my notes.” · '
        '“Search my notes for programming.” · '
        "“What is today's day?” · “Explain what MCP is.”</div>",
        unsafe_allow_html=True,
    )

# Replay chat history.
for message in st.session_state.messages:
    role = message.get("role", "assistant")
    with st.chat_message(role, avatar="🧑‍💻" if role == "user" else "🤖"):
        if message.get("tools"):
            _render_tool_executions(message["tools"])
        st.markdown(message.get("content") or "_(no content)_")
        if message.get("warning"):
            st.warning(message["warning"])
        if role == "assistant":
            _render_assistant_meta(message)


# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
prompt = st.chat_input("Ask about math, the date, notes, or anything else…")

if prompt is not None:
    prompt = prompt.strip()
    if not prompt:
        st.warning("Please enter a non-empty message.")
    elif len(prompt) > 8_000:
        st.warning("Your message is too long. Please keep it under 8,000 characters.")
    else:
        history = [
            {"role": message["role"], "content": message["content"]}
            for message in st.session_state.messages
            if message.get("role") in {"user", "assistant"} and message.get("content")
        ]

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="🤖"):
            tool_records: list[dict[str, Any]] = []
            warning: str | None = None
            model_name = SETTINGS.ollama_model

            if not agent.is_connected:
                content = (
                    "⚠️ The MCP server is not connected. Use **Reconnect** in the "
                    "sidebar, then send your message again."
                )
            else:
                try:
                    with st.spinner("Thinking and selecting MCP tools…"):
                        response = agent.chat(prompt, history=history)
                    content = response.content
                    tool_records = _serialise_executions(response.tool_executions)
                    warning = response.warning
                    model_name = response.model
                except AgentError as exc:
                    content = f"⚠️ {exc}"
                except Exception:
                    logger.exception("Unexpected error while processing a chat message")
                    content = (
                        "⚠️ Something unexpected went wrong while processing your message. "
                        "Please try again or reconnect from the sidebar."
                    )

            if tool_records:
                _render_tool_executions(tool_records)
            st.markdown(content)
            if warning:
                st.warning(warning)
            st.caption(f"Model: `{model_name}`" + (f" · {len(tool_records)} MCP tool call(s)" if tool_records else ""))

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": content,
                "tools": tool_records,
                "warning": warning,
                "model": model_name,
            }
        )
