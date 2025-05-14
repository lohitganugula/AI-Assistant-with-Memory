"""
tests/test_assistant.py

Unit tests for MemoryAssistant, MemoryManager, and ContextBuilder.
All external calls (OpenAI, Mem0) are mocked — no API keys required.
"""

import os
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("OPENAI_API_KEY", "sk-test")
os.environ.setdefault("MEM0_API_KEY", "m0-test")


# ---------------------------------------------------------------------------
# ContextBuilder
# ---------------------------------------------------------------------------
class TestContextBuilder(unittest.TestCase):

    def setUp(self):
        from src.context_builder import ContextBuilder
        self.builder = ContextBuilder()

    def test_format_memories_returns_bullets(self):
        memories = [
            {"memory": "User likes Python", "score": 0.9},
            {"memory": "User is based in Hyderabad", "score": 0.8},
        ]
        result = self.builder.format_memories(memories)
        self.assertIn("- User likes Python", result)
        self.assertIn("- User is based in Hyderabad", result)

    def test_filters_low_score(self):
        memories = [
            {"memory": "High confidence fact", "score": 0.9},
            {"memory": "Low confidence noise", "score": 0.1},
        ]
        result = self.builder.format_memories(memories)
        self.assertIn("High confidence fact", result)
        self.assertNotIn("Low confidence noise", result)

    def test_deduplicates_identical_memories(self):
        memories = [
            {"memory": "User likes Python", "score": 0.9},
            {"memory": "User likes Python", "score": 0.85},
        ]
        result = self.builder.format_memories(memories)
        self.assertEqual(result.count("User likes Python"), 1)

    def test_returns_empty_string_when_no_memories_pass(self):
        memories = [{"memory": "junk", "score": 0.05}]
        result = self.builder.format_memories(memories)
        self.assertEqual(result, "")

    def test_format_memory_list_no_memories(self):
        result = self.builder.format_memory_list([])
        self.assertEqual(result, "No memories stored yet.")

    def test_format_memory_list_with_entries(self):
        memories = [{"id": "abc12345", "memory": "Prefers dark mode"}]
        result = self.builder.format_memory_list(memories)
        self.assertIn("abc12345"[:8], result)
        self.assertIn("Prefers dark mode", result)


# ---------------------------------------------------------------------------
# MemoryManager
# ---------------------------------------------------------------------------
class TestMemoryManager(unittest.TestCase):

    @patch("src.memory_manager.MemoryClient")
    def setUp(self, MockClient):
        self.mock_client = MockClient.return_value
        from src.memory_manager import MemoryManager
        self.manager = MemoryManager(user_id="test_user")
        self.manager.client = self.mock_client

    def test_search_returns_list(self):
        self.mock_client.search.return_value = [
            {"memory": "fact one", "score": 0.9}
        ]
        results = self.manager.search("something")
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 1)

    def test_search_handles_exception_gracefully(self):
        self.mock_client.search.side_effect = Exception("network error")
        results = self.manager.search("something")
        self.assertEqual(results, [])

    def test_add_calls_client(self):
        messages = [{"role": "user", "content": "hello"}]
        self.manager.add(messages)
        self.mock_client.add.assert_called_once_with(messages, user_id="test_user")

    def test_add_handles_exception_gracefully(self):
        self.mock_client.add.side_effect = Exception("timeout")
        # should not raise
        self.manager.add([{"role": "user", "content": "hi"}])

    def test_get_all_returns_list(self):
        self.mock_client.get_all.return_value = [{"memory": "stored fact"}]
        results = self.manager.get_all()
        self.assertIsInstance(results, list)

    def test_delete_all_calls_client(self):
        self.manager.delete_all()
        self.mock_client.delete_all.assert_called_once_with(user_id="test_user")

    def test_memory_count(self):
        self.mock_client.get_all.return_value = [{"memory": "a"}, {"memory": "b"}]
        self.assertEqual(self.manager.memory_count(), 2)


# ---------------------------------------------------------------------------
# MemoryAssistant
# ---------------------------------------------------------------------------
class TestMemoryAssistant(unittest.TestCase):

    @patch("src.assistant.MemoryManager")
    @patch("src.assistant.OpenAI")
    def setUp(self, MockOpenAI, MockMemoryManager):
        self.mock_openai = MockOpenAI.return_value
        self.mock_memory_manager = MockMemoryManager.return_value

        from src.assistant import MemoryAssistant
        self.assistant = MemoryAssistant(user_id="test_user")
        self.assistant.openai = self.mock_openai
        self.assistant.memory = self.mock_memory_manager

    def _mock_completion(self, content: str):
        mock_choice = MagicMock()
        mock_choice.message.content = content
        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        self.mock_openai.chat.completions.create.return_value = mock_response

    def test_chat_returns_string(self):
        self.mock_memory_manager.search.return_value = []
        self._mock_completion("Hello there!")
        result = self.assistant.chat("hi")
        self.assertIsInstance(result, str)
        self.assertEqual(result, "Hello there!")

    def test_chat_appends_to_history(self):
        self.mock_memory_manager.search.return_value = []
        self._mock_completion("Sure!")
        self.assistant.chat("remember this")
        self.assertEqual(len(self.assistant.conversation_history), 2)

    def test_chat_calls_memory_add(self):
        self.mock_memory_manager.search.return_value = []
        self._mock_completion("Got it.")
        self.assistant.chat("I work at a startup")
        self.mock_memory_manager.add_from_exchange.assert_called_once()

    def test_chat_injects_memory_context(self):
        self.mock_memory_manager.search.return_value = [
            {"memory": "User is a backend engineer", "score": 0.95}
        ]
        self._mock_completion("As a backend engineer, you might want to...")
        result = self.assistant.chat("any advice?")
        call_args = self.mock_openai.chat.completions.create.call_args
        system_msg = call_args[1]["messages"][0]["content"]
        self.assertIn("backend engineer", system_msg)

    def test_clear_session_resets_history(self):
        self.mock_memory_manager.search.return_value = []
        self._mock_completion("ok")
        self.assistant.chat("message one")
        self.assistant.clear_session()
        self.assertEqual(self.assistant.conversation_history, [])

    def test_clear_all_memory_calls_manager(self):
        self.assistant.clear_all_memory()
        self.mock_memory_manager.delete_all.assert_called_once()

    def test_get_all_memories_delegates_to_manager(self):
        self.mock_memory_manager.get_all.return_value = [{"memory": "fact"}]
        result = self.assistant.get_all_memories()
        self.assertEqual(len(result), 1)


if __name__ == "__main__":
    unittest.main()
