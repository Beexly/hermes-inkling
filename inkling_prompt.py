"""Turn an OpenAI-style message list into a prompt for the Inkling /chat endpoint.

The Space has no tools and no tool-call protocol, so this module renders the
conversation as text and asks Inkling to answer in plain text or emit one
strict-JSON tool call. Tool execution stays with the caller (Hermes).
"""

from __future__ import annotations

import json
import re

FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)

BASE_INSTRUCTIONS = (
    "You are Inkling, accessed through an API. "
    "If you want to call a tool, reply with ONLY a JSON object of the form "
    '{"tool_call": {"name": "<exact tool name>", "arguments": {<args as a JSON object>}}} '
    "using one of the tool names provided. Make one call per reply. "
    "If you can answer directly, reply with plain text only."
)


def build_messages(messages: list[dict], tools: list[dict] | None = None) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for the Space."""
    tools = tools or []
    system_parts = [BASE_INSTRUCTIONS]
    for msg in messages:
        if msg.get("role") == "system":
            system_parts.append(str(msg.get("content", "")))
    if tools:
        lines = []
        for tool in tools:
            fn = tool.get("function", tool)
            lines.append(f"- {fn.get('name', '?')}: {fn.get('description', '')}")
        system_parts.append("Tools available:\n" + "\n".join(lines))
    system_prompt = "\n\n".join(p for p in system_parts if p)

    turns = [m for m in messages if m.get("role") != "system"]
    return system_prompt, _render(turns)


def _render(messages: list[dict]) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        if role == "tool":
            parts.append(f"Tool result ({msg.get('tool_call_id', 'unknown')}):\n{msg.get('content', '')}")
        elif role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function", {})
                parts.append(f"Assistant called {fn.get('name')}: {fn.get('arguments')}")
        else:
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content, default=str)
            parts.append(f"{role.upper()}: {content}")
    return "\n\n".join(parts)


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
