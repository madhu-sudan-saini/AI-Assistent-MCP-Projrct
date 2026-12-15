"""End-to-end tests for the Ollama + MCP tool-calling workflow.

The tests are skipped automatically when Ollama is not running or the
configured model is not installed. To run them:

    ollama serve
    ollama pull llama3.2:3b
    python -m unittest tests.test_agent_workflow -v
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from ai_agent import AIAgent
from utils.config import get_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class AgentWorkflowTests(unittest.TestCase):
    """Full user -> Ollama -> MCP -> Ollama -> user workflow tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._temp_dir = tempfile.TemporaryDirectory(prefix="mcp-agent-test-")
        cls.notes_file = Path(cls._temp_dir.name) / "notes.json"

        settings = replace(get_settings(), notes_file=cls.notes_file)
        cls.agent = AIAgent(settings)

        status = cls.agent.check_llm()
        if not status.connected:
            cls.agent.close()
            raise unittest.SkipTest(status.error or "Ollama is not available.")
        if not status.model_available:
            cls.agent.close()
            raise unittest.SkipTest(status.error or "The configured model is not installed.")

        cls.agent.connect()

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "agent"):
            cls.agent.close()
        cls._temp_dir.cleanup()

    def setUp(self) -> None:
        self.notes_file.parent.mkdir(parents=True, exist_ok=True)
        self.notes_file.write_text('{"notes": []}\n', encoding="utf-8")

    def history_from(self, pairs: list[tuple[str, str]]) -> list[dict[str, str]]:
        history: list[dict[str, str]] = []
        for user, assistant in pairs:
            history.append({"role": "user", "content": user})
            history.append({"role": "assistant", "content": assistant})
        return history

    def test_01_calculator_selected_for_math(self) -> None:
        response = self.agent.chat("What is 25 multiplied by 8?")
        names = [execution.name for execution in response.tool_executions]
        self.assertIn("calculator", names, f"Tools used: {names}. Answer: {response.content}")
        calculator_results = [
            execution.result.llm_content
            for execution in response.tool_executions
            if execution.name == "calculator"
        ]
        self.assertTrue(any("200" in result for result in calculator_results))
        self.assertIn("200", response.content)

    def test_02_datetime_selected_for_date_question(self) -> None:
        response = self.agent.chat(
            "What is today's date, the current time, and the day of the week?"
        )
        names = [execution.name for execution in response.tool_executions]
        self.assertIn("get_current_datetime", names, f"Tools used: {names}")
        self.assertTrue(response.content.strip())

    def test_03_save_and_retrieve_note_across_messages(self) -> None:
        save_question = (
            "Save a note titled Python with content: Python is a programming language."
        )
        save_response = self.agent.chat(save_question)
        save_names = [execution.name for execution in save_response.tool_executions]
        self.assertIn("manage_notes", save_names, f"Tools used: {save_names}")
        save_execution = next(
            execution
            for execution in save_response.tool_executions
            if execution.name == "manage_notes"
        )
        self.assertIn('"success": true', save_execution.result.llm_content.lower())

        get_question = "Show me my Python note."
        history = self.history_from([(save_question, save_response.content)])
        get_response = self.agent.chat(get_question, history=history)
        get_names = [execution.name for execution in get_response.tool_executions]
        self.assertIn("manage_notes", get_names, f"Tools used: {get_names}")
        self.assertIn("programming language", get_response.content.lower())

    def test_04_general_question_uses_no_tools(self) -> None:
        response = self.agent.chat(
            "Explain what the Model Context Protocol is in one short sentence. "
            "Do not use any tools."
        )
        self.assertTrue(response.content.strip())
        self.assertEqual(response.tool_executions, [])

    def test_05_search_notes_by_intent(self) -> None:
        save_response = self.agent.chat(
            "Save a note titled AI with content: AI assistants can use tools through MCP."
        )
        self.assertTrue(save_response.tool_executions)

        search_response = self.agent.chat(
            "Search my notes for the keyword MCP.",
            history=self.history_from(
                [
                    (
                        "Save a note titled AI with content: AI assistants can use tools through MCP.",
                        save_response.content,
                    )
                ]
            ),
        )
        self.assertIn(
            "manage_notes",
            [execution.name for execution in search_response.tool_executions],
        )
        self.assertIn("MCP", search_response.content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
