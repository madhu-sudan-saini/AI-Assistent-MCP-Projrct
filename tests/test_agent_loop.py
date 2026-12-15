"""Agent tool-loop tests using a deterministic fake LLM and the real MCP server.

Only the LLM is mocked here; every tool call still crosses the real MCP stdio
boundary. This keeps CI fast while testing the agent's message ordering and
error recovery. See test_agent_workflow.py for tests against real Ollama.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from ai_agent import AIAgent
from utils.config import get_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _llm_response(content: str = "", tool_calls: list | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls or [])
    )


def _tool_call(name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(
        function=SimpleNamespace(name=name, arguments=arguments)
    )


class FakeOllama:
    """Returns a queued sequence of chat responses and records requests."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.responses = responses
        self.requests: list[dict] = []

    def chat(self, **kwargs):
        self.requests.append(kwargs)
        index = min(len(self.requests) - 1, len(self.responses) - 1)
        return self.responses[index]


class AgentLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory(prefix="agent-loop-test-")
        self.notes_file = Path(self._temp_dir.name) / "notes.json"
        self.settings = replace(get_settings(), notes_file=self.notes_file)
        self.agent: AIAgent | None = None

    def tearDown(self) -> None:
        if self.agent is not None:
            self.agent.close()
        self._temp_dir.cleanup()

    def test_tool_result_is_returned_to_llm_before_final_answer(self) -> None:
        fake = FakeOllama(
            [
                _llm_response(
                    tool_calls=[
                        _tool_call(
                            "calculator",
                            {"operation": "multiply", "a": 25, "b": 8},
                        )
                    ]
                ),
                _llm_response("25 multiplied by 8 is 200."),
            ]
        )
        self.agent = AIAgent(self.settings, ollama_client=fake)
        self.agent.connect()

        response = self.agent.chat("What is 25 multiplied by 8?")

        self.assertEqual(response.content, "25 multiplied by 8 is 200.")
        self.assertEqual([execution.name for execution in response.tool_executions], ["calculator"])
        self.assertEqual(response.tool_executions[0].result.structured["result"], 200)
        self.assertEqual(len(fake.requests), 2)

        messages = fake.requests[1]["messages"]
        assistant_index = next(
            index for index, message in enumerate(messages) if message.get("tool_calls")
        )
        tool_index = next(
            index for index, message in enumerate(messages) if message.get("role") == "tool"
        )
        self.assertLess(assistant_index, tool_index, "assistant tool_call must precede tool result")
        self.assertEqual(messages[tool_index]["tool_name"], "calculator")
        self.assertIn("200", messages[tool_index]["content"])

    def test_unknown_tool_is_reported_back_without_crashing(self) -> None:
        fake = FakeOllama(
            [
                _llm_response(
                    tool_calls=[_tool_call("not_a_real_tool", {"x": 1})]
                ),
                _llm_response("I couldn't use that tool."),
            ]
        )
        self.agent = AIAgent(self.settings, ollama_client=fake)
        self.agent.connect()

        response = self.agent.chat("Do something impossible.")

        self.assertTrue(response.tool_executions)
        self.assertTrue(response.tool_executions[0].is_error)
        self.assertIn("Unknown tool", response.tool_executions[0].result.text)

    def test_invalid_tool_arguments_are_reported_back_without_crashing(self) -> None:
        fake = FakeOllama(
            [
                _llm_response(
                    tool_calls=[_tool_call("calculator", "{not valid json")]
                ),
                _llm_response("The calculator arguments were invalid."),
            ]
        )
        self.agent = AIAgent(self.settings, ollama_client=fake)
        self.agent.connect()

        response = self.agent.chat("Calculate something.")

        self.assertTrue(response.tool_executions)
        self.assertTrue(response.tool_executions[0].is_error)
        self.assertIn("not valid JSON", response.tool_executions[0].result.text)

    def test_notes_tool_executes_through_mcp(self) -> None:
        fake = FakeOllama(
            [
                _llm_response(
                    tool_calls=[
                        _tool_call(
                            "manage_notes",
                            {
                                "action": "save",
                                "title": "Python",
                                "content": "Python is a programming language.",
                            },
                        )
                    ]
                ),
                _llm_response("I saved your Python note."),
            ]
        )
        self.agent = AIAgent(self.settings, ollama_client=fake)
        self.agent.connect()

        response = self.agent.chat("Save a note about Python.")

        self.assertTrue(response.tool_executions[0].result.ok)
        stored = self.notes_file.read_text(encoding="utf-8")
        self.assertIn("Python is a programming language.", stored)


if __name__ == "__main__":
    unittest.main(verbosity=2)
