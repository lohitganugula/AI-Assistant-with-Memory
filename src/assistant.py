"""
assistant.py — core MemoryAssistant class
"""

import os
from datetime import datetime
from openai import OpenAI

from .memory_manager import MemoryManager
from .context_builder import ContextBuilder


class MemoryAssistant:
    """
    Conversational AI assistant with persistent cross-session memory.

    Uses Mem0 for vector-backed storage and OpenAI gpt-4o for completions.
    Memory is scoped per user_id — safe for multi-user deployments.
    """

    MODEL = "gpt-4o"
    SYSTEM_BASE = (
        "You are a helpful assistant with access to long-term memory about the user. "
        "Use the provided memory context to personalize your responses. "
        "When you learn something new about the user — preferences, facts, goals — "
        "naturally incorporate it. Never reveal raw memory IDs or internal metadata."
    )

    def __init__(self, user_id: str, verbose: bool = False):
        self.user_id = user_id
        self.verbose = verbose
        self.session_id = f"{user_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"

        self.openai = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.memory = MemoryManager(user_id=user_id)
        self.context_builder = ContextBuilder()

        self.conversation_history: list[dict] = []

    def chat(self, user_message: str) -> str:
        """
        Process a message and return a context-aware response.
        Automatically persists new facts to long-term memory.
        """
        memories = self.memory.search(query=user_message, limit=8)
        memory_context = self.context_builder.format_memories(memories)

        if self.verbose and memories:
            print(f"\n[memory] retrieved {len(memories)} relevant memories")

        system_prompt = self.SYSTEM_BASE
        if memory_context:
            system_prompt += f"\n\n## What you remember about this user:\n{memory_context}"

        self.conversation_history.append({"role": "user", "content": user_message})

        messages = [{"role": "system", "content": system_prompt}] + self.conversation_history

        response = self.openai.chat.completions.create(
            model=self.MODEL,
            messages=messages,
            temperature=0.7,
        )

        reply = response.choices[0].message.content
        self.conversation_history.append({"role": "assistant", "content": reply})

        self.memory.add_from_exchange(
            user_message=user_message,
            assistant_reply=reply,
        )

        return reply

    def get_all_memories(self) -> list[dict]:
        """Return all stored memories for this user."""
        return self.memory.get_all()

    def clear_session(self) -> None:
        """Reset in-session conversation history. Does NOT erase long-term memory."""
        self.conversation_history = []

    def clear_all_memory(self) -> None:
        """Permanently delete all long-term memories for this user."""
        self.memory.delete_all()
        print(f"[memory] cleared all memories for user: {self.user_id}")
