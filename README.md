# AI Assistant with Memory

An AI assistant that remembers context across sessions — not just within a single conversation.

Built with [Mem0](https://mem0.ai) for vector-backed persistent memory and OpenAI `gpt-4o` for completions. Each exchange is semantically indexed. Relevant context is retrieved and injected on every turn. Come back a week later and it still knows who you are.

```
You: I just switched to a backend role at a fintech startup.
Assistant: That's a solid move. What stack are they running?

# -- new session, days later --

You: What should I be learning this quarter?
Assistant: Given your recent move into backend at a fintech startup, distributed
           systems and payment protocol fundamentals would be a good place to start.
```

---

## How it works

```
user message
     │
     ▼
mem0 semantic search ──► relevant memories (top-k)
     │
     ▼
inject into system prompt
     │
     ▼
openai gpt-4o completion
     │
     ▼
response returned to user
     │
     ▼
new facts extracted + stored in mem0
```

Memory is scoped per `user_id`. Multiple users, no cross-contamination.

---

## Stack

| | |
|---|---|
| LLM | OpenAI `gpt-4o` |
| Memory | Mem0 (vector search) |
| CLI | Python `argparse` + `python-dotenv` |
| Tests | `pytest` + `unittest.mock` |
| CI | GitHub Actions — Python 3.10 / 3.11 / 3.12 |

---

## Setup

**Requires:** Python 3.10+, an [OpenAI API key](https://platform.openai.com/api-keys), a [Mem0 API key](https://mem0.ai)

```bash
git clone https://github.com/lohitganugula/AI-Assistant-with-Memory.git
cd AI-Assistant-with-Memory

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# add your keys to .env
```

Verify everything is connected before the first run:

```bash
python smoke_test.py
```

```
── smoke test ──

  ✓ env vars present
  ✓ openai — gpt-4o reachable
  ✓ mem0 — write ok
  ✓ mem0 — search ok
  ✓ mem0 — cleanup ok

  ✓ all good — run: python main.py
```

---

## Usage

```bash
# default user
python main.py

# named user (memory is scoped to this ID)
python main.py --user alice

# show retrieved memory count on each turn
python main.py --user alice --verbose

# list all stored memories and exit
python main.py --user alice --memories

# wipe all memory for a user and exit
python main.py --user alice --clear
```

In-session commands:

```
/memories    view stored memories mid-conversation
/clear       wipe memory (asks for confirmation)
quit         exit
```

---

## Use as a library

```python
from src.assistant import MemoryAssistant

assistant = MemoryAssistant(user_id="alice")

response = assistant.chat("What should I focus on this quarter?")
print(response)

# inspect stored memories
for m in assistant.get_all_memories():
    print(m["memory"])

# clear session history only (long-term memory stays)
assistant.clear_session()

# permanently delete all memories for this user
assistant.clear_all_memory()
```

---

## Tests

Fully mocked — no API credentials needed.

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Coverage report:

```bash
pytest tests/ --cov=src --cov-report=term-missing
```

---

## Project structure

```
AI-Assistant-with-Memory/
├── main.py                   # CLI entry point
├── smoke_test.py             # connectivity check
├── src/
│   ├── __init__.py
│   ├── assistant.py          # MemoryAssistant — core chat logic
│   ├── memory_manager.py     # Mem0 client wrapper
│   └── context_builder.py    # memory formatting + deduplication
├── tests/
│   ├── __init__.py
│   └── test_assistant.py     # unit tests (mocked)
├── .github/
│   └── workflows/ci.yml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
└── LICENSE
```

---

## Extending

**Swap the LLM** — replace `OpenAI` in `assistant.py` with any provider that exposes a messages API (Anthropic, Groq, Mistral, etc.)

**Add a web UI** — `MemoryAssistant` is a plain class, drop it behind FastAPI and wire up a frontend

**Self-hosted memory** — Mem0 supports local Qdrant via `mem0ai[local]`, swap `MemoryClient` for `Memory` in `memory_manager.py`

---

## License

[MIT](LICENSE)
