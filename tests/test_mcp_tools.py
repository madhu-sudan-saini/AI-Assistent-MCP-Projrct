"""Tests for the three MCP tools, exercised through real MCP stdio communication.

These tests never import or call the tool functions directly. Every assertion
goes through MCPClient -> ClientSession -> mcp_server.py -> tool.
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from mcp_client import MCPClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_TOOLS = {"calculator", "get_current_datetime", "manage_notes"}


class MCPToolTests(unittest.TestCase):
    """Integration tests for all MCP tools using the stdio transport."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._temp_dir = tempfile.TemporaryDirectory(prefix="mcp-tools-test-")
        cls.notes_file = Path(cls._temp_dir.name) / "notes.json"
        cls.client = MCPClient(
            PROJECT_ROOT / "mcp_server.py",
            env={"NOTES_FILE": str(cls.notes_file), "LOG_LEVEL": "WARNING"},
            startup_timeout=60,
            tool_timeout=30,
        )
        cls.tools = cls.client.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.close()
        cls._temp_dir.cleanup()

    def setUp(self) -> None:
        # Fresh notes for every test while the long-lived MCP server stays up.
        self.notes_file.parent.mkdir(parents=True, exist_ok=True)
        self.notes_file.write_text('{"notes": []}\n', encoding="utf-8")

    def call(self, name: str, arguments: dict | None = None):
        return self.client.call_tool(name, arguments or {})

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------
    def test_01_list_tools_discovers_exactly_three_tools(self) -> None:
        names = {tool.name for tool in self.tools}
        self.assertEqual(names, EXPECTED_TOOLS)
        for tool in self.tools:
            self.assertTrue(tool.description, f"{tool.name} has no description")
            self.assertIn("type", tool.input_schema)
            self.assertEqual(tool.input_schema["type"], "object")

    def test_02_ollama_tool_conversion(self) -> None:
        converted = {tool.name: tool.to_ollama_tool() for tool in self.tools}
        calculator = converted["calculator"]
        self.assertEqual(calculator["type"], "function")
        self.assertEqual(calculator["function"]["name"], "calculator")
        self.assertIn("parameters", calculator["function"])

    # ------------------------------------------------------------------
    # Calculator
    # ------------------------------------------------------------------
    def test_10_calculator_multiplication(self) -> None:
        result = self.call("calculator", {"operation": "multiply", "a": 25, "b": 8})
        self.assertTrue(result.ok, result.text)
        self.assertEqual(result.structured["result"], 200)
        self.assertIn("200", result.text)

    def test_11_calculator_all_operations(self) -> None:
        cases = [
            ("add", 10, 5, 15),
            ("subtract", 10, 5, 5),
            ("multiply", 10, 5, 50),
            ("divide", 10, 5, 2),
            ("division", 5, 2, 2.5),
            ("+", 2, 3, 5),
            ("×", 4, 5, 20),
        ]
        for operation, a, b, expected in cases:
            with self.subTest(operation=operation):
                result = self.call("calculator", {"operation": operation, "a": a, "b": b})
                self.assertTrue(result.ok, result.text)
                self.assertEqual(result.structured["result"], expected)

    def test_12_calculator_division_by_zero(self) -> None:
        result = self.call("calculator", {"operation": "divide", "a": 10, "b": 0})
        self.assertFalse(result.ok)
        self.assertIn("Division by zero", result.structured["error"])

    def test_13_calculator_invalid_operation(self) -> None:
        result = self.call("calculator", {"operation": "power", "a": 2, "b": 3})
        self.assertFalse(result.ok)
        self.assertIn("Unsupported operation", result.structured["error"])

    def test_14_calculator_invalid_arguments_do_not_crash(self) -> None:
        result = self.call("calculator", {"operation": "add", "a": 2})
        self.assertTrue(result.is_error)
        self.assertFalse(result.ok)

    # ------------------------------------------------------------------
    # Date and time
    # ------------------------------------------------------------------
    def test_20_get_current_datetime(self) -> None:
        result = self.call("get_current_datetime")
        self.assertTrue(result.ok)
        data = result.structured
        self.assertRegex(data["date"], r"^\d{4}-\d{2}-\d{2}$")
        self.assertRegex(data["time"], r"^\d{2}:\d{2}:\d{2}$")
        self.assertTrue(data["day"])
        self.assertIsInstance(data["unix_timestamp"], int)
        datetime.strptime(data["date"], "%Y-%m-%d")
        datetime.strptime(data["time"], "%H:%M:%S")

    # ------------------------------------------------------------------
    # Notes
    # ------------------------------------------------------------------
    def test_30_notes_list_empty(self) -> None:
        result = self.call("manage_notes", {"action": "list"})
        self.assertTrue(result.ok)
        self.assertEqual(result.structured["count"], 0)
        self.assertEqual(result.structured["notes"], [])

    def test_31_save_and_get_note(self) -> None:
        saved = self.call(
            "manage_notes",
            {
                "action": "save",
                "title": "Python",
                "content": "Python is a programming language.",
            },
        )
        self.assertTrue(saved.ok, saved.text)
        self.assertEqual(saved.structured["note"]["title"], "Python")

        fetched = self.call("manage_notes", {"action": "get", "title": "python"})
        self.assertTrue(fetched.ok, fetched.text)
        self.assertEqual(
            fetched.structured["note"]["content"],
            "Python is a programming language.",
        )

    def test_32_save_updates_existing_note(self) -> None:
        self.call("manage_notes", {"action": "save", "title": "ToDo", "content": "one"})
        first = self.call("manage_notes", {"action": "get", "title": "ToDo"})
        created_at = first.structured["note"]["created_at"]

        updated = self.call(
            "manage_notes", {"action": "save", "title": "ToDo", "content": "one, two"}
        )
        self.assertTrue(updated.ok)
        self.assertEqual(updated.structured["note"]["content"], "one, two")
        self.assertEqual(updated.structured["note"]["created_at"], created_at)

        listed = self.call("manage_notes", {"action": "list"})
        self.assertEqual(listed.structured["count"], 1)

    def test_33_create_rejects_duplicate(self) -> None:
        first = self.call(
            "manage_notes", {"action": "create", "title": "Duplicate", "content": "first"}
        )
        self.assertTrue(first.ok, first.text)
        second = self.call(
            "manage_notes", {"action": "create", "title": "Duplicate", "content": "second"}
        )
        self.assertFalse(second.ok)
        self.assertIn("already exists", second.structured["error"])

    def test_34_search_notes(self) -> None:
        self.call(
            "manage_notes",
            {
                "action": "save",
                "title": "Python",
                "content": "Python is a programming language.",
            },
        )
        self.call(
            "manage_notes",
            {
                "action": "save",
                "title": "MCP",
                "content": "MCP connects AI models to tools.",
            },
        )

        found = self.call("manage_notes", {"action": "search", "query": "programming"})
        self.assertTrue(found.ok)
        self.assertEqual(found.structured["count"], 1)
        self.assertEqual(found.structured["notes"][0]["title"], "Python")

        missing = self.call("manage_notes", {"action": "search", "query": "zigzag"})
        self.assertTrue(missing.ok)
        self.assertEqual(missing.structured["count"], 0)
        self.assertIn("No notes matched", missing.structured["message"])

    def test_35_list_all_notes(self) -> None:
        for index in range(3):
            self.call(
                "manage_notes",
                {
                    "action": "save",
                    "title": f"Note {index}",
                    "content": f"Content {index}",
                },
            )
        result = self.call("manage_notes", {"action": "list"})
        self.assertTrue(result.ok)
        self.assertEqual(result.structured["count"], 3)
        self.assertEqual(len(result.structured["notes"]), 3)

    def test_36_get_missing_note(self) -> None:
        self.call("manage_notes", {"action": "save", "title": "Existing", "content": "hello"})
        result = self.call("manage_notes", {"action": "get", "title": "Missing"})
        self.assertFalse(result.ok)
        self.assertIn("No note found", result.structured["error"])
        self.assertEqual(result.structured["available_titles"], ["Existing"])

    def test_37_delete_note(self) -> None:
        self.call("manage_notes", {"action": "save", "title": "Temporary", "content": "bye"})
        deleted = self.call("manage_notes", {"action": "delete", "title": "Temporary"})
        self.assertTrue(deleted.ok)
        fetched = self.call("manage_notes", {"action": "get", "title": "Temporary"})
        self.assertFalse(fetched.ok)

    def test_38_notes_validation_errors_are_handled(self) -> None:
        empty_title = self.call(
            "manage_notes", {"action": "save", "title": "  ", "content": "x"}
        )
        self.assertFalse(empty_title.ok)
        self.assertIn("title", empty_title.structured["error"].lower())

        empty_content = self.call(
            "manage_notes", {"action": "save", "title": "Valid", "content": "  "}
        )
        self.assertFalse(empty_content.ok)
        self.assertIn("content", empty_content.structured["error"].lower())

        empty_search = self.call("manage_notes", {"action": "search", "query": " "})
        self.assertFalse(empty_search.ok)

        bad_action = self.call("manage_notes", {"action": "explode"})
        self.assertFalse(bad_action.ok)
        self.assertIn("Unsupported action", bad_action.structured["error"])

    def test_39_corrupt_notes_file_is_reported(self) -> None:
        self.notes_file.write_text("this is not json", encoding="utf-8")
        try:
            result = self.call("manage_notes", {"action": "list"})
            self.assertFalse(result.ok)
            self.assertIn("invalid JSON", result.structured["error"])
        finally:
            self.notes_file.write_text('{"notes": []}\n', encoding="utf-8")

    # ------------------------------------------------------------------
    # Protocol errors
    # ------------------------------------------------------------------
    def test_40_unknown_tool_returns_error_result(self) -> None:
        result = self.call("does_not_exist", {})
        self.assertTrue(result.is_error)
        self.assertFalse(result.ok)
        self.assertIn("does_not_exist", result.text)

    def test_41_tool_result_text_is_json(self) -> None:
        result = self.call("get_current_datetime")
        parsed = json.loads(result.text)
        self.assertEqual(parsed["date"], result.structured["date"])
        self.assertTrue(re.match(r"^\d{2}:\d{2}:\d{2}$", parsed["time"]))

    def test_42_unicode_notes_round_trip(self) -> None:
        title = "नमस्ते"
        content = "Unicode test: 25 × 8 = 200 and 🚀."
        saved = self.call(
            "manage_notes",
            {"action": "save", "title": title, "content": content},
        )
        self.assertTrue(saved.ok, saved.text)
        fetched = self.call("manage_notes", {"action": "get", "title": title})
        self.assertTrue(fetched.ok, fetched.text)
        self.assertEqual(fetched.structured["note"]["content"], content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
