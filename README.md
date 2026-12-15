# AI Personal Assistant Using MCP

A fully working, local-first AI assistant that demonstrates **real Model Context Protocol (MCP) client–server communication**. The assistant understands natural-language questions, lets a local Ollama LLM decide which external tool to use, executes that tool in a separate MCP server over **stdio**, and sends the result back to the LLM for a final answer.

The project ships one MCP server exposing exactly three tools:

| Tool | Purpose |
| --- | --- |
| `calculator` | Addition, subtraction, multiplication, and division with divide-by-zero protection |
| `get_current_datetime` | Current date, time, day of the week, timezone, and Unix timestamp |
| `manage_notes` | Save, create, search, list, retrieve, and delete notes stored in `data/notes.json` |

---

## Table of Contents

1. [What is MCP?](#what-is-mcp)
2. [Why MCP in this application?](#why-mcp-in-this-application)
3. [Architecture](#architecture)
4. [Features](#features)
5. [The three MCP tools](#the-three-mcp-tools)
6. [Technology stack](#technology-stack)
7. [Project structure](#project-structure)
8. [Installation](#installation)
9. [Ollama setup](#ollama-setup)
10. [Configuration](#configuration)
11. [Running the application](#running-the-application)
12. [Example questions and expected outputs](#example-questions-and-expected-outputs)
13. [How a request flows](#how-a-request-flows)
14. [Testing](#testing)
15. [Error handling](#error-handling)
16. [Troubleshooting](#troubleshooting)
17. [Notes on design](#notes-on-design)

---

## What is MCP?

The **Model Context Protocol (MCP)** is an open protocol that standardises how AI applications connect to external data and tools. Instead of hard-coding integrations directly into an AI application, MCP defines a client–server contract:

- An **MCP server** exposes *tools*, *resources*, and *prompts* through a well-defined protocol.
- An **MCP client** connects to the server, discovers what it offers with `list_tools()`, and invokes tools with `call_tool()`.
- The protocol messages are JSON-RPC 2.0. For local tools, MCP commonly uses a **stdio transport**, where the client launches the server as a child process and communicates over stdin/stdout.

Think of MCP as a universal adapter between an LLM application and external capabilities. The same MCP server can later be reused by other MCP-compatible clients without rewriting the tools.

## Why MCP in this application?

The purpose of this project is to demonstrate the complete MCP loop rather than merely simulate tool use:

1. The Streamlit frontend sends a user question to the agent.
2. The agent discovers tools from a **real MCP server** using the official Python SDK.
3. The LLM receives those discovered tool definitions and decides whether a tool is needed.
4. The agent invokes the selected tool through a **real `ClientSession`** over stdio.
5. The MCP server executes the tool and returns a structured result.
6. The result is sent back to the LLM, which writes the final natural-language answer.

No frontend code imports or calls the calculator, datetime, or notes functions directly. Every tool execution crosses the MCP boundary.

## Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Chat Interface<br/>app.py]
    UI --> AG[AI Agent / Tool Selection<br/>ai_agent.py]
    AG -->|chat + tool definitions| LLM[Local LLM<br/>Ollama]
    LLM -->|tool_calls| AG
    AG -->|list_tools / call_tool| MC[MCP Client<br/>ClientSession + stdio]
    MC -->|JSON-RPC over stdin/stdout| MS[MCP Server<br/>FastMCP]
    MS --> T1[🧮 calculator]
    MS --> T2[🕒 get_current_datetime]
    MS --> T3[📝 manage_notes]
    T3 --> DB[(data/notes.json)]
    T1 --> R[Tool execution result]
    T2 --> R
    T3 --> R
    R --> MC
    MC --> AG
    AG -->|tool result message| LLM
    LLM -->|natural-language answer| AG
    AG --> UI
    UI --> U
```

### Message sequence

```mermaid
sequenceDiagram
    autonumber
    participant User
    participant UI as Streamlit UI
    participant Agent as AI Agent
    participant Ollama
    participant Client as MCP Client
    participant Server as MCP Server (FastMCP)

    User->>UI: "What is 25 multiplied by 8?"
    UI->>Agent: chat(message, history)
    Agent->>Client: start() + list_tools()
    Client->>Server: initialize + tools/list
    Server-->>Client: 3 tool definitions
    Agent->>Ollama: chat(messages, tools)
    Ollama-->>Agent: tool_call calculator(operation="multiply", a=25, b=8)
    Agent->>Client: call_tool("calculator", {...})
    Client->>Server: tools/call
    Server-->>Client: {"success": true, "result": 200}
    Client-->>Agent: tool result
    Agent->>Ollama: assistant tool_call + tool result
    Ollama-->>Agent: "25 multiplied by 8 is 200."
    Agent-->>UI: answer + execution metadata
    UI-->>User: rendered answer + tool details
```

## Features

- **Real MCP architecture** — official `mcp` Python SDK, FastMCP server, `ClientSession` client, stdio transport.
- **Dynamic tool discovery** — tool definitions are fetched with MCP `list_tools()` at connection time and converted to Ollama's tool format.
- **LLM-driven tool selection** — no keyword rules or hard-coded routing; the model decides when to call a tool.
- **Multi-step tool loop** — tool results are sent back to the LLM before the final answer, with multiple tool calls and iterations supported.
- **Local LLM** — Ollama, with model name and base URL configured through environment variables.
- **Modern Streamlit UI** — chat history, tool-call indicators, expandable tool results, connection status, discovered tool list, and clear-chat control.
- **Safe notes storage** — JSON file with atomic writes, case-insensitive lookup, duplicate handling, and corruption detection.
- **Defensive error handling** — MCP failures, Ollama failures, invalid arguments, division by zero, empty/missing notes, and bad user input are reported without crashing the app.
- **Automated tests** — 25 MCP tool/agent-loop tests plus 5 end-to-end LLM workflow tests.

## The three MCP tools

### 1. `calculator`

Performs accurate basic arithmetic.

**Input**

| Parameter | Type | Description |
| --- | --- | --- |
| `operation` | string | `add`, `subtract`, `multiply`, or `divide` (aliases such as `+`, `-`, `*`, `/`, `times`, `plus` are accepted) |
| `a` | number | First operand |
| `b` | number | Second operand |

**Example**

```json
{
  "operation": "multiply",
  "a": 25,
  "b": 8
}
```

**Result**

```json
{
  "success": true,
  "operation": "multiply",
  "a": 25,
  "b": 8,
  "result": 200,
  "expression": "25 × 8 = 200"
}
```

Division by zero returns `{"success": false, "error": "Division by zero is not allowed."}` instead of raising an exception.

### 2. `get_current_datetime`

Returns structured information about the current local time. It takes no arguments.

**Example result**

```json
{
  "date": "2026-12-09",
  "time": "21:45:10",
  "day": "Wednesday",
  "iso_datetime": "2026-12-09T21:45:10+05:30",
  "timezone": "IST",
  "utc_offset": "+0530",
  "unix_timestamp": 1796832910
}
```

### 3. `manage_notes`

Manages notes in `data/notes.json` with a single action-based tool.

| Parameter | Type | Description |
| --- | --- | --- |
| `action` | string | `save`, `create`, `search`, `list`, `get`, or `delete` |
| `title` | string | Note title (required for `save`, `create`, `get`, `delete`) |
| `content` | string | Note body (required for `save`, `create`) |
| `query` | string | Search keyword (required for `search`) |

**Actions**

- `save` — create a note, or update its content if the title already exists.
- `create` — create a new note; fails clearly if the title already exists.
- `search` — case-insensitive substring search over titles and content.
- `list` — return every saved note.
- `get` — retrieve one note by its exact title (case-insensitive).
- `delete` — remove a note by title.

**Example: save**

```json
{
  "action": "save",
  "title": "Python",
  "content": "Python is a programming language."
}
```

**Example: retrieve**

```json
{"action": "get", "title": "Python"}
```

**Notes file format**

```json
{
  "notes": [
    {
      "title": "Python",
      "content": "Python is a programming language.",
      "created_at": "2026-12-09T21:45:10+05:30",
      "updated_at": "2026-12-09T21:45:10+05:30"
    }
  ]
}
```

## Technology stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11+ |
| Frontend | Streamlit |
| LLM runtime | Ollama |
| LLM client | `ollama` Python package |
| MCP server | Official MCP Python SDK — `FastMCP` |
| MCP client | Official MCP Python SDK — `ClientSession` + `stdio_client` |
| Transport | stdio (JSON-RPC 2.0) |
| Async runtime | `asyncio` on a dedicated background thread |
| Notes storage | Local JSON file |
| Configuration | `python-dotenv` + environment variables |

Tested with Python 3.13.2, `mcp` 1.30.0, `ollama` 0.6.5, and Streamlit 1.68.0.

## Project structure

```text
<project-root>/
├── app.py                     # Streamlit chat UI
├── mcp_server.py              # FastMCP server with the three tools
├── mcp_client.py              # MCP ClientSession wrapper (sync API over async loop)
├── ai_agent.py                # Ollama integration + tool-calling loop
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   └── notes.json             # Notes database (created/updated at runtime)
├── utils/
│   ├── __init__.py
│   └── config.py              # Environment-based settings
└── tests/
    ├── __init__.py
    ├── test_mcp_tools.py      # Tool tests through real MCP stdio calls
    ├── test_agent_loop.py     # Tool-loop message ordering with a fake LLM
    └── test_agent_workflow.py # End-to-end Ollama + MCP workflow tests
```

## Installation

### Prerequisites

- Python **3.11 or newer**
- [Ollama](https://ollama.com/) installed and running
- A tool-capable Ollama model (for example `llama3.2:3b`)

### 1. Create and activate a virtual environment

**Windows (PowerShell)**

```powershell
cd "path\to\your-project-folder"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**

```bash
cd ai-personal-assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Create your `.env`

**Windows**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

Edit `.env` if you want a different model or Ollama URL. No API keys are required — everything runs locally.

### 3. Set up Ollama

See the next section.

## Ollama setup

### Install Ollama

- **Windows / macOS**: download and run the installer from <https://ollama.com/download>, then launch the Ollama app.
- **Linux**:

  ```bash
  curl -fsSL https://ollama.com/install.sh | sh
  systemctl --user enable --now ollama
  ```

If the desktop app is not running, start the server manually:

```bash
ollama serve
```

### Pull a tool-capable model

```bash
ollama pull llama3.2:3b
ollama list
```

`llama3.2:3b` is a good default: small, fast on CPU, and supports tool calling. Other compatible options include:

- `qwen2.5:3b` / `qwen2.5:7b`
- `llama3.1:8b`
- `mistral:7b` (depending on the Ollama version)

> **Important:** not every Ollama model supports tool calling. If you choose a model without tool support, the app shows a clear message telling you to pull a compatible model and update `OLLAMA_MODEL`.

### Verify Ollama

```bash
curl http://localhost:11434/api/tags
```

Or, from Python:

```bash
python -c "import ollama; print(ollama.Client().list())"
```

### Using Ollama from WSL

If Ollama runs on **Windows** and Streamlit runs inside **WSL2**, `localhost` may not reach the Windows Ollama service:

1. On Windows, set the environment variable `OLLAMA_HOST=0.0.0.0` and restart Ollama.
2. In `.env`, point `OLLAMA_BASE_URL` to the Windows host IP, for example:

   ```env
   OLLAMA_BASE_URL=http://172.20.160.1:11434
   ```

3. Allow the Ollama port through Windows Firewall if needed.

Running Ollama and the app in the same environment is simplest.

## Configuration

All configuration is read from `.env` (or real environment variables):

| Variable | Default | Description |
| --- | --- | --- |
| `OLLAMA_MODEL` | `llama3.2:3b` | Model used for chat and tool calling |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL (`https://ollama.com` for Ollama Cloud) |
| `OLLAMA_API_KEY` | — | Bearer token for Ollama Cloud (optional locally) |
| `OLLAMA_TIMEOUT` | `180` | Seconds to wait for an LLM response |
| `OLLAMA_TEMPERATURE` | `0.2` | Sampling temperature |
| `MCP_MAX_TOOL_ITERATIONS` | `6` | Maximum LLM ↔ tool round trips per message |
| `CHAT_HISTORY_LIMIT` | `20` | Previous messages sent to the LLM |
| `NOTES_FILE` | `data/notes.json` | Notes storage path (relative to project root) |
| `MCP_TOOL_TIMEOUT` | `60` | Seconds to wait for one MCP tool call |
| `MCP_SERVER_SCRIPT` | `mcp_server.py` | Optional MCP server path override |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |

On Streamlit Community Cloud there is no `.env` file. Put the same keys in the
app's **Secrets** dashboard instead (flat TOML, for example
`OLLAMA_BASE_URL = "https://your-ollama-host"`) — the app copies them into the
environment at startup. See `.streamlit/secrets.toml.example`.

## Deploying on Streamlit Community Cloud

This repository is ready to deploy, but two things are worth knowing:

1. **Keep `server.headless = true`** (already set in `.streamlit/config.toml`).
   Streamlit Cloud has no interactive terminal. With `headless = false` the
   first-run "Welcome to Streamlit / Email:" onboarding prompt blocks forever,
   the server never binds port 8501, and the platform reports:
   `healthz ... connection refused`.
2. **A cloud container cannot reach `http://localhost:11434`.** Choose one of
   the two options below, because Ollama is not running inside the Streamlit
   container.

### Option 1 — Ollama Cloud (recommended for an always-on app)

Create an API key at <https://ollama.com/settings/keys>, then add to the
Streamlit **Secrets** dashboard:

```toml
OLLAMA_BASE_URL = "https://ollama.com"
OLLAMA_API_KEY = "your_ollama_cloud_api_key"
OLLAMA_MODEL = "gpt-oss:20b"
```

`gpt-oss:20b` supports tool calling and is one of the cheapest cloud models;
see <https://ollama.com/pricing>. The `ollama` Python client automatically
turns `OLLAMA_API_KEY` into a `Authorization: Bearer …` header, and the app
copies the secrets into the environment before creating the client. Nothing
else is required — no second computer and no code changes.

### Option 2 — Tunnel to Ollama on your own computer

Keep Ollama running locally and expose it with a tunnel, for example
[cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/):

```powershell
cloudflared tunnel --url http://localhost:11434
```

It prints a public URL such as `https://random-words.trycloudflare.com`. Add it
to the Streamlit Secrets dashboard:

```toml
OLLAMA_BASE_URL = "https://random-words.trycloudflare.com"
OLLAMA_MODEL = "llama3.2:3b"
```

Caveats: your computer must stay awake with Ollama and the tunnel running, and
a quick-tunnel URL changes every time you restart the tunnel (update the secret
and reboot the app). The tunnel URL has no authentication, so anyone who learns
it can use your Ollama instance — stop the tunnel when you are done. Do **not**
use ngrok's free tier here: its browser-warning page breaks API calls.

Notes are stored in `data/notes.json` inside the container, so on Streamlit
Cloud they are reset whenever the app is rebuilt.


## Running the application

```bash
streamlit run app.py
```

Open the URL Streamlit prints (usually <http://localhost:8501>).

You do **not** need to start `mcp_server.py` manually. The MCP client launches it as a child process over stdio and manages its lifecycle. Starting the server manually is only useful for debugging:

```bash
python mcp_server.py
```

The process will wait for JSON-RPC messages on stdin; it does not print a normal web UI.

### What you should see

- A **Connected** status for the MCP server.
- A **Connected** status for Ollama and the configured model.
- All three discovered MCP tools listed in the sidebar.
- A chat box at the bottom of the page.
- Each assistant tool call displayed as an expandable **MCP tool** panel with arguments and raw results.
- A **Clear chat** button.

If a status is red, use the sidebar **Reconnect** / **Refresh tools** buttons and check the troubleshooting section.

## Example questions and expected outputs

| User question | Tool selected | Expected result |
| --- | --- | --- |
| What is 25 multiplied by 8? | `calculator` | **200** |
| What is 100 divided by 0? | `calculator` | A clear “division by zero” message; no crash |
| What is today's date and time? | `get_current_datetime` | Today's date, current time, day, and timezone |
| What day of the week is it? | `get_current_datetime` | The current weekday |
| Save a note titled Python with content Python is a programming language. | `manage_notes` (`save`) | Confirmation that the note was saved |
| Show me my Python note. | `manage_notes` (`get`) | The saved note's content |
| Search my notes for programming. | `manage_notes` (`search`) | Matching notes |
| List all my notes. | `manage_notes` (`list`) | Every saved note |
| Delete the note titled Python. | `manage_notes` (`delete`) | Confirmation of deletion |
| Explain what the Model Context Protocol is. | *none* | A normal answer without tool calls |

Each answer is generated by the LLM **after** the tool result is returned to it, not by a hard-coded response.

## How a request flows

1. Streamlit adds the user message to chat history and calls `AIAgent.chat()`.
2. `AIAgent` builds a system prompt plus recent conversation context.
3. On first connect, `MCPClient.start()` launches `python mcp_server.py` via stdio and performs the MCP `initialize` handshake.
4. `MCPClient.refresh_tools()` calls `session.list_tools()`. The definitions are converted to Ollama's `tools=[...]` format.
5. Ollama receives the messages and tool definitions. It either answers directly or returns one or more `tool_calls`.
6. For each tool call, the agent:
   - validates the arguments are a JSON object,
   - calls `session.call_tool(name, arguments)`,
   - normalises the MCP result,
   - appends a `tool` message containing the result.
7. The updated conversation is sent back to Ollama. The loop repeats until the model returns a normal message or the iteration limit is reached.
8. The final answer and tool metadata are returned to Streamlit, which renders both the answer and an expandable record of each MCP call.

The MCP client runs the async `ClientSession` on a dedicated background thread so Streamlit's synchronous rerun model can use blocking `list_tools()` and `call_tool()` methods safely.

## Testing

### 1. Tool tests (no Ollama required)

These 21 tests start a real MCP server and exercise every tool through actual stdio MCP calls:

```bash
python -m unittest tests.test_mcp_tools -v
```

Covered:

- dynamic discovery of exactly three tools,
- Ollama tool-definition conversion,
- all calculator operations, aliases, invalid operations, missing arguments, and division by zero,
- date/time structure and timestamp validity,
- note save/get/update/create/search/list/delete,
- empty notes, missing notes, duplicate titles, empty fields, invalid actions,
- corrupted JSON handling,
- Unicode note round-trips (UTF-8 stdio encoding),
- unknown tool invocation and protocol-level errors.

### 2. Agent loop tests (no Ollama required)

These four tests use a deterministic fake LLM but execute every tool through the
real MCP server. They verify that the assistant tool-call message is placed
before the tool result, and that unknown tools or invalid arguments are returned
to the model instead of crashing:

```bash
python -m unittest tests.test_agent_loop -v
```

### 3. End-to-end workflow tests (requires Ollama)

```bash
ollama serve
ollama pull llama3.2:3b
python -m unittest tests.test_agent_workflow -v
```

These tests verify:

1. A math question triggers `calculator` and returns 200.
2. A date question triggers `get_current_datetime`.
3. A note can be saved and retrieved in a separate message.
4. A general question does not use tools.
5. A search request selects `manage_notes` based on intent.

If Ollama is down or the configured model is not installed, these tests are skipped automatically with a clear reason.

### 4. All tests

```bash
python -m unittest discover -s tests -t . -v
```

The full suite contains **30 tests**: 21 MCP tool tests, 4 agent-loop tests, and
5 end-to-end Ollama tests. It was verified with `llama3.2:3b` on Ollama.

## Error handling

| Failure | Behaviour |
| --- | --- |
| MCP server fails to start or disconnects | Sidebar shows a red status and connection details; **Reconnect** restarts the session |
| Ollama is not running | Chat shows a clear connection error with the configured URL and startup hint |
| Model is missing | Error explains `ollama pull <model>` |
| Model does not support tool calling | Error recommends a tool-capable model and shows how to configure it |
| Division by zero | The tool returns a structured error; the LLM explains it; the app stays responsive |
| Invalid/missing tool arguments | Validation error is returned to the LLM; no crash |
| Unknown tool name | MCP error result is sent back to the LLM; no crash |
| Empty note title/content | Tool returns a validation error |
| Missing note | Tool returns a “not found” error plus available titles |
| No notes saved | `list` returns count 0 and a friendly message |
| Corrupted `notes.json` | Tool reports invalid JSON and asks the user to fix/remove the file |
| Empty user input / oversized message | UI warning; the agent rejects it cleanly |
| Max tool iterations reached | Agent stops looping, requests one final answer without tools, and shows a warning |

## Troubleshooting

### “MCP server disconnected”

- Confirm the virtual environment contains `mcp`: `pip install -r requirements.txt`.
- Click **Reconnect** in the sidebar and expand **Connection details** for the underlying error.
- Make sure `mcp_server.py` exists at the project root (or set `MCP_SERVER_SCRIPT`).
- Check that no security software is blocking the Python child process.
- Verify the server works independently with:

  ```bash
  python -m unittest tests.test_mcp_tools -v
  ```

### “Cannot connect to Ollama”

- Start the desktop app or run `ollama serve`.
- Verify the port:

  ```bash
  curl http://localhost:11434/api/tags
  ```

- Check `OLLAMA_BASE_URL` in `.env` (no trailing slash required).
- Inside WSL, see the WSL note above.

### “Model is not installed”

```bash
ollama pull llama3.2:3b
```

Then set `OLLAMA_MODEL=llama3.2:3b` in `.env` and restart Streamlit.

### “Model does not support tools”

Pick a different model:

```bash
ollama pull llama3.2:3b
```

Update `.env`:

```env
OLLAMA_MODEL=llama3.2:3b
```

Restart Streamlit so the environment is reloaded.

### The LLM answers without calling a tool

- Try a more explicit request: “Use the calculator to compute 25 × 8.”
- Use a stronger tool-capable model such as `qwen2.5:7b` or `llama3.1:8b`.
- Lower `OLLAMA_TEMPERATURE` (e.g. `0.1`).
- Check that all three tools appear in the sidebar. If not, click **Refresh tools**.

### The model calls tools repeatedly

- Lower `MCP_MAX_TOOL_ITERATIONS` (for example to `3`).
- Use a model with better tool-calling behaviour.
- Rephrase the request to be more specific.

### Notes changes are not visible

- Each browser session starts its own MCP server process, but all processes read the same `NOTES_FILE`. Use **List all my notes** to refresh the view.
- Check that the app has write permission to `data/notes.json`.

## Notes on design

- **Why a background thread?** MCP's `ClientSession` is asynchronous. Streamlit executes synchronously on each rerun. A long-lived asyncio loop on a background thread lets the app keep one MCP connection alive without recreating it on every interaction.
- **Why one `manage_notes` tool?** A single action-based tool keeps the LLM-facing API small and mirrors how real MCP servers commonly batch related operations. The required create/save/search/list/get behaviour is fully covered.
- **Structured results.** Tools return dictionaries. FastMCP exposes them as structured content plus JSON text, so the LLM receives machine-readable results while the UI renders the same data.
- **No secrets.** No cloud API keys are used; Ollama runs locally. `.env` is git-ignored.
- **Isolated tests.** Tool tests use a temporary notes file and a real MCP server subprocess, so they never touch your personal notes.

---

Built as an educational, end-to-end demonstration of MCP. The important part is not the assistant itself, but the protocol boundary: the LLM proposes tool calls, the MCP client executes them, and the MCP server owns the actual capability.
