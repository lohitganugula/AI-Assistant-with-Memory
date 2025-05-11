"""
memory_manager.py — wraps Mem0 MemoryClient with per-user scoping
"""

import os
from typing import Optional
from mem0 import MemoryClient


class MemoryManager:
    """
    Manages persistent, user-scoped memory via Mem0.

    All operations are tied to a user_id so memories stay isolated
    across users in a multi-tenant deployment.
    """

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.client = MemoryClient(api_key=os.environ["MEM0_API_KEY"])

    def search(self, query: str, limit: int = 8) -> list[dict]:
        """Semantic search over stored memories. Returns list of memory dicts."""
        try:
            results = self.client.search(
                query=query,
                user_id=self.user_id,
                limit=limit,
            )
            return results if isinstance(results, list) else results.get("results", [])
        except Exception as e:
            print(f"[MemoryManager] search failed: {e}")
            return []

    def add(self, messages: list[dict]) -> None:
        """Extract and persist facts from a conversation exchange."""
        try:
            self.client.add(messages, user_id=self.user_id)
        except Exception as e:
            print(f"[MemoryManager] add failed: {e}")

    def add_from_exchange(self, user_message: str, assistant_reply: str) -> None:
        """Convenience wrapper — store a single dialogue turn."""
        self.add([
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_reply},
        ])

    def get_all(self) -> list[dict]:
        """Retrieve every stored memory for this user."""
        try:
            results = self.client.get_all(user_id=self.user_id)
            return results if isinstance(results, list) else results.get("results", [])
        except Exception as e:
            print(f"[MemoryManager] get_all failed: {e}")
            return []

    def delete_all(self) -> None:
        """Permanently remove all memories for this user."""
        try:
            self.client.delete_all(user_id=self.user_id)
        except Exception as e:
            print(f"[MemoryManager] delete_all failed: {e}")

    def memory_count(self) -> int:
        """Return the number of stored memories for this user."""
        return len(self.get_all())
