"""
main.py — CLI entry point for AI Memory Assistant
"""

import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()


def _require_env() -> None:
    missing = [k for k in ("OPENAI_API_KEY", "MEM0_API_KEY") if not os.getenv(k)]
    if missing:
        print(f"[error] missing environment variables: {', '.join(missing)}")
        print("copy .env.example -> .env and fill in your keys")
        sys.exit(1)


def _confirm(prompt: str) -> bool:
    return input(f"{prompt} [y/N] ").strip().lower() == "y"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI assistant with persistent cross-session memory.",
    )
    parser.add_argument("--user", default="default", help="user ID to scope memory (default: 'default')")
    parser.add_argument("--verbose", action="store_true", help="print retrieved memory count each turn")
    parser.add_argument("--memories", action="store_true", help="list stored memories and exit")
    parser.add_argument("--clear", action="store_true", help="clear all memories for this user and exit")
    args = parser.parse_args()

    _require_env()

    from src.assistant import MemoryAssistant
    from src.context_builder import ContextBuilder

    assistant = MemoryAssistant(user_id=args.user, verbose=args.verbose)
    context_builder = ContextBuilder()

    if args.memories:
        memories = assistant.get_all_memories()
        print(context_builder.format_memory_list(memories))
        return

    if args.clear:
        if _confirm(f"permanently delete all memories for user '{args.user}'?"):
            assistant.clear_all_memory()
        else:
            print("aborted.")
        return

    print(f"\n  AI Memory Assistant  (user: {args.user})")
    print("  type 'quit' to exit  |  '/memories' to inspect  |  '/clear' to wipe\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("bye.")
            break
        if user_input.lower() == "/memories":
            print(context_builder.format_memory_list(assistant.get_all_memories()))
            continue
        if user_input.lower() == "/clear":
            if _confirm("permanently delete all memories?"):
                assistant.clear_all_memory()
            continue

        response = assistant.chat(user_input)
        print(f"\nAssistant: {response}\n")


if __name__ == "__main__":
    main()
