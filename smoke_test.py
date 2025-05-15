"""
smoke_test.py — verify env + live API connectivity before first run
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv()

PASS = "\033[32m✓\033[0m"
FAIL = "\033[31m✗\033[0m"

errors: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    icon = PASS if ok else FAIL
    suffix = f"  ({detail})" if detail else ""
    print(f"  {icon} {label}{suffix}")
    if not ok:
        errors.append(label)


print("\n── smoke test ──\n")

openai_key = os.getenv("OPENAI_API_KEY", "")
mem0_key = os.getenv("MEM0_API_KEY", "")

check("env vars present", bool(openai_key and mem0_key),
      "set OPENAI_API_KEY and MEM0_API_KEY in .env")

if not (openai_key and mem0_key):
    print(f"\n{FAIL}  missing keys, stopping here.\n")
    sys.exit(1)

try:
    from openai import OpenAI
    OpenAI(api_key=openai_key).models.retrieve("gpt-4o")
    check("openai — gpt-4o reachable", True)
except Exception as e:
    check("openai — gpt-4o reachable", False, str(e))

try:
    from mem0 import MemoryClient
    mem = MemoryClient(api_key=mem0_key)
    mem.add([{"role": "user", "content": "smoke test"}], user_id="_smoke_test_")
    check("mem0 — write ok", True)
except Exception as e:
    mem = None
    check("mem0 — write ok", False, str(e))

if mem:
    try:
        results = mem.search(query="smoke test", user_id="_smoke_test_", limit=1)
        check("mem0 — search ok", isinstance(results, (list, dict)))
    except Exception as e:
        check("mem0 — search ok", False, str(e))

    try:
        mem.delete_all(user_id="_smoke_test_")
        check("mem0 — cleanup ok", True)
    except Exception as e:
        check("mem0 — cleanup ok", False, str(e))

print()
if errors:
    print(f"{FAIL}  {len(errors)} check(s) failed\n")
    sys.exit(1)
else:
    print(f"{PASS}  all good — run: python main.py\n")
