"""Turn an OpenAI-style message list into a prompt for the Inkling /chat endpoint.

The Space has no tools and no tool-call protocol, so this module renders the
conversation as text and asks Inkling to answer in plain text or emit one
strict-JSON tool call. Tool execution stays with the caller (Hermes).

GPU time on the Space is metered (ZeroGPU), and prefill cost grows with prompt
size, so everything sent is budgeted: Hermes' own system prompt (memory dump,
skills index, ...) is trimmed, old turns are dropped oldest-first, and long
tool results / tool descriptions are clipped. Budgets are env-tunable.
"""

from __future__ import annotations

import json
import os
import re

FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)
SKILLS_BLOCK = re.compile(r"<available_skills>.*?</available_skills>", re.S | re.I)

BASE_INSTRUCTIONS = (
    "You are Inkling, accessed through an API. "
    "If you want to call a tool, reply with ONLY a JSON object of the form "
    '{"tool_call": {"name": "<exact tool name>", "arguments": {<args as a JSON object>}}} '
    "using one of the tool names provided. Make one call per reply. "
    "If you can answer directly, reply with plain text only."
)


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def budgets() -> dict:
    """Current budgets in characters (0 disables a limit). Read per call so env edits apply."""
    return {
        "system": _env_int("INKLING_SYSTEM_CHARS", 6000),
        "history": _env_int("INKLING_HISTORY_CHARS", 12000),
        "tool_result": _env_int("INKLING_TOOL_RESULT_CHARS", 3000),
        "tool_desc": _env_int("INKLING_TOOL_DESC_CHARS", 160),
        "tools_total": _env_int("INKLING_TOOLS_CHARS", 3500),
    }


def clip(text: str, limit: int, head_ratio: float = 0.7) -> str:
    """Keep the head and tail of text within limit chars, marking the cut."""
    if not limit or len(text) <= limit:
        return text
    marker = f"\n[... {len(text) - limit} chars trimmed ...]\n"
    keep = limit - len(marker)
    if keep <= 0:
        return text[:limit]
    head = int(keep * head_ratio)
    tail = keep - head
    return text[:head] + marker + (text[len(text) - tail:] if tail else "")


def trim_system(text: str, limit: int) -> str:
    """Drop the skills index (Inkling cannot load skills), then clip head+tail."""
    text = SKILLS_BLOCK.sub("[skills index omitted]", text)
    return clip(text, limit, head_ratio=0.6)


def build_messages(
    messages: list[dict],
    tools: list[dict] | None = None,
    stats: dict | None = None,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for the Space.

    If stats is a dict it is filled with before/after sizes for logging.
    """
    b = budgets()
    tools = tools or []

    raw_system = "\n\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
    system_text = trim_system(raw_system, b["system"]) if raw_system else ""

    system_parts = [BASE_INSTRUCTIONS]
    if system_text:
        system_parts.append(system_text)
    if tools:
        lines = []
        for tool in tools:
            fn = tool.get("function", tool)
            desc = " ".join(str(fn.get("description", "")).split())
            lines.append(f"- {fn.get('name', '?')}: {clip(desc, b['tool_desc'], 1.0)}")
        listing = "\n".join(lines)
        if b["tools_total"] and len(listing) > b["tools_total"]:
            # Over budget: names only, which is all the model needs to emit a call.
            listing = "\n".join(f"- {(t.get('function', t)).get('name', '?')}" for t in tools)
            listing = clip(listing, b["tools_total"], 1.0)
        system_parts.append("Tools available:\n" + listing)
    system_prompt = "\n\n".join(p for p in system_parts if p)

    turns = [m for m in messages if m.get("role") != "system"]
    rendered = _render_turns(turns, b["tool_result"])
    kept = _fit_history(rendered, b["history"])
    user_prompt = "\n\n".join(kept)

    if stats is not None:
        stats.update(
            system_before=len(raw_system),
            system_after=len(system_prompt),
            history_before=sum(len(r) for r in rendered),
            history_after=len(user_prompt),
            turns_before=len(rendered),
            turns_after=len(kept),
            tools=len(tools),
        )
    return system_prompt, user_prompt


def _fit_history(rendered: list[str], limit: int) -> list[str]:
    """Keep the newest turns that fit; the final turn is always kept (clipped if huge)."""
    if not rendered or not limit:
        return rendered
    kept: list[str] = []
    used = 0
    for i, part in enumerate(reversed(rendered)):
        if i == 0:
            part = clip(part, limit, head_ratio=0.5)
        elif used + len(part) + 2 > limit:
            break
        kept.append(part)
        used += len(part) + 2
    kept.reverse()
    if len(kept) < len(rendered):
        kept.insert(0, f"[{len(rendered) - len(kept)} earlier message(s) omitted]")
    return kept


def _render_turns(messages: list[dict], tool_result_limit: int) -> list[str]:
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        if role == "tool":
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, default=str)
            parts.append(
                f"Tool result ({msg.get('tool_call_id', 'unknown')}):\n{clip(content, tool_result_limit, 0.6)}"
            )
        elif role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                parts.append(f"Assistant called {fn.get('name')}: {fn.get('arguments')}")
        else:
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, default=str)
            parts.append(f"{role.upper()}: {content}")
    return parts


def _render(messages: list[dict]) -> str:  # kept for callers of the old API
    return "\n\n".join(_render_turns(messages, 0))


def _iter_json_objects(text: str):
    """Yield brace-balanced JSON objects from text, string/escape aware."""
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        depth = 0
        in_str = False
        escaped = False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        yield json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        pass
                    break


def extract_tool_call(text: str) -> dict | None:
    """Return {'name':..., 'arguments': {...}} if the reply contains a tool call."""
    if not text:
        return None
    candidate = text
    fenced = FENCE.search(text)
    if fenced:
        candidate = fenced.group(1)
    for obj in _iter_json_objects(candidate):
        if not isinstance(obj, dict):
            continue
        call = obj.get("tool_call")
        if isinstance(call, dict) and call.get("name"):
            args = call.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw": args}
            if not isinstance(args, dict):
                args = {"value": args}
            return {"name": str(call["name"]), "arguments": args}
    return None
