"""The /agent_run proof check: a research task must execute >=1 tool and answer."""

from __future__ import annotations

from checks import _failed, _run
from inkling import agent_run

TASK = (
    "Look up the current official USD to JPY exchange rate from a single authoritative "
    "source, then reply with the rate and the source URL. Use your web search tool."
)


def check_agent_research() -> dict:
    ok, run, elapsed, error = _run(
        agent_run, TASK, max_steps=4, max_tokens=512, reasoning_effort="low"
    )
    if not ok:
        return _failed(elapsed, error)

    steps = run.steps
    answer = (run.final_answer or "").strip()
    has_url = "http" in answer.lower()
    stop_reason = run.tool_trace.get("stop_reason") if isinstance(run.tool_trace, dict) else "n/a"
    passed = steps >= 1 and bool(answer) and has_url
    return {
        "status": "PASS" if passed else "FAIL",
        "ok": passed,
        "detail": (
            f"tool_steps={steps} answer_chars={len(answer)} url={has_url} "
            f"stop_reason={stop_reason} elapsed_s={elapsed:.1f}"
        ),
        "elapsed_s": round(elapsed, 2),
        "steps": steps,
        "final_answer": run.final_answer,
        "tool_trace": run.tool_trace,
    }
