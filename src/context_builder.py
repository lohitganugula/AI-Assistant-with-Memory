"""
context_builder.py — formats Mem0 results into system prompt context
"""

from typing import Optional


class ContextBuilder:
    """
    Converts a list of Mem0 memory objects into a formatted string
    ready for injection into a system prompt.

    Filters below a relevance threshold and deduplicates near-identical entries.
    """

    SCORE_THRESHOLD = 0.3

    def format_memories(
        self,
        memories: list[dict],
        threshold: Optional[float] = None,
    ) -> str:
        """
        Returns a clean bullet-point block from raw Mem0 search results.
        Returns empty string if no memories clear the threshold.
        """
        threshold = threshold or self.SCORE_THRESHOLD
        filtered = self._filter_and_dedupe(memories, threshold)

        if not filtered:
            return ""

        lines = []
        for mem in filtered:
            text = mem.get("memory", "").strip()
            if text:
                lines.append(f"- {text}")

        return "\n".join(lines)

    def _filter_and_dedupe(self, memories: list[dict], threshold: float) -> list[dict]:
        """Drop low-score and exact-duplicate memories."""
        seen: set[str] = set()
        result = []

        for mem in memories:
            score = mem.get("score", 1.0)
            text = mem.get("memory", "").strip().lower()

            if score < threshold:
                continue
            if text in seen:
                continue

            seen.add(text)
            result.append(mem)

        return result

    def format_memory_list(self, memories: list[dict]) -> str:
        """Human-readable memory list for the CLI --memories flag."""
        if not memories:
            return "No memories stored yet."

        lines = ["Stored Memories:", "─" * 40]
        for i, mem in enumerate(memories, start=1):
            mem_id = mem.get("id", "unknown")[:8]
            text = mem.get("memory", "(empty)")
            created = mem.get("created_at", "")[:10] if mem.get("created_at") else ""
            timestamp = f"  [{created}]" if created else ""
            lines.append(f"{i:>3}. [{mem_id}] {text}{timestamp}")

        return "\n".join(lines)
