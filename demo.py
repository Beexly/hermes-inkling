"""Smoke test for both endpoints; writes results.json with the real outcome.

Run:  python3 demo.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from inkling import agent_run, chat

results: dict = {}


def record(name: str, fn) -> None:
    t0 = time.time()
    try:
        value = fn()
        results[name] = {"ok": True, "elapsed_s": round(time.time() - t0, 2), "output": value}
    except Exception as e:  # noqa: BLE001
        results[name] = {
            "ok": False,
            "elapsed_s": round(time.time() - t0, 2),
            "error": f"{type(e).__name__}: {e}",
        }


record("chat", lambda: chat("Reply with exactly: hello-from-inkling", max_new_tokens=256))
record(
    "agent_run",
    lambda: agent_run("Reply with exactly: agent-ok", max_steps=2, max_tokens=256).as_dict(),
)

out = Path(__file__).with_name("results.json")
out.write_text(json.dumps(results, indent=2, default=str))
print(json.dumps(results, indent=2, default=str))
print(f"\nwrote {out}")
