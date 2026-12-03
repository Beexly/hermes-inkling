"""Streaming OpenAI-compatible shim for the Inkling Space."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from inkling import DEFAULT_SPACE, InklingError, chat, iter_chat
from inkling_prompt import build_messages, extract_tool_call

DEFAULT_MODEL = "inkling"
MAX_STEPS = 3
MIN_TOKENS, MAX_TOKENS = 128, 2048
SPACE = os.environ.get("INKLING_SPACE", DEFAULT_SPACE)
ERROR_MARKERS = ("quota exhausted", "zerogpu quota", "out of memory", "generation failed", "failed to load")


def _sse(obj) -> bytes:
    if obj == "[DONE]":
        return b"data: [DONE]\n\n"
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def _looks_like_error(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in ERROR_MARKERS)


def _resp(content=None, tool_calls=None, model=DEFAULT_MODEL):
    message = {"role": "assistant"}
    if content is not None:
        message["content"] = content
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _tool_call(call, model):
    return _resp(
        tool_calls=[{
            "id": f"call_{int(time.time() * 1000)}",
            "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
        }],
        model=model,
    )


def _attempt_stream(user_prompt, system_prompt, on_delta, max_new_tokens):
    """One /chat call forwarded chunk by chunk. Returns (text, tool_call).

    The Space yields cumulative snapshots of the answer (each chunk contains
    everything generated so far), not deltas, so only the new suffix is sent.
    A prefix that looks like a tool call is buffered until the call is
    complete, so Hermes never receives half a tool-call JSON.
    """
    full = ""
    prev = ""
    mode = "decide"
    chunks = 0
    t0 = time.time()
    t_first = None
    for chunk in iter_chat(user_prompt, system_prompt=system_prompt, max_new_tokens=max_new_tokens, space=SPACE):
        chunks += 1
        if t_first is None:
            t_first = time.time()
        if chunk.strip() in ("…", "..."):
            continue
        if chunk.startswith(prev):
            delta = chunk[len(prev):]
        else:
            delta = chunk
        prev = chunk
        full = chunk
        if mode == "text":
            if delta:
                on_delta(delta)
            continue
        call = extract_tool_call(full)
        if call:
            return "", call
        if full.lstrip().startswith(("{", "```")):
            if len(full) < 2000:
                continue
            on_delta(delta)
            mode = "text"
        else:
            on_delta(delta)
            mode = "text"
    print(
        f"[shim] iter_chat: {chunks} chunk(s), {len(full)} chars, first at {t_first - t0:.2f}s",
        file=sys.stderr,
    )
    call = extract_tool_call(full)
    if call:
        return "", call
    if mode == "decide" and full.strip():
        on_delta(full)
    return full, None

def _completion(messages, tools, model, max_new_tokens=1024):
    started = time.time()
    system_prompt, user_prompt = build_messages(messages, tools)
    for attempt in range(1, MAX_STEPS + 1):
        if time.time() - started > 240:
            return None, "[hermes-inkling] timed out waiting for the model"
        t0 = time.time()
        try:
            text = str(chat(user_prompt, system_prompt=system_prompt, max_new_tokens=max_new_tokens, reasoning_effort="low", space=SPACE))
        except InklingError as e:
            return None, f"[hermes-inkling] {e}"
        except Exception as e:  # noqa: BLE001
            return None, f"[hermes-inkling] {type(e).__name__}: {e}"
        print(f"[shim] attempt {attempt}: {len(text)} chars in {time.time() - t0:.1f}s", file=sys.stderr)
        call = extract_tool_call(text)
        if call:
            return _tool_call(call, model), None
        if _looks_like_error(text):
            return None, f"[hermes-inkling] {text.strip()[:400]}"
        if text.strip():
            return _resp(content=text, model=model), None
        user_prompt += "\n\nAssistant: (empty answer) Please answer or emit a tool call."
    return None, "[hermes-inkling] no answer produced"


def _completion_stream(messages, tools, on_delta, model, max_new_tokens=1024):
    started = time.time()
    system_prompt, user_prompt = build_messages(messages, tools)
    for attempt in range(1, MAX_STEPS + 1):
        if time.time() - started > 240:
            return None, "[hermes-inkling] timed out waiting for the model"
        t0 = time.time()
        try:
            text, tool = _attempt_stream(user_prompt, system_prompt, on_delta, max_new_tokens)
        except InklingError as e:
            return None, f"[hermes-inkling] {e}"
        except Exception as e:  # noqa: BLE001
            return None, f"[hermes-inkling] {type(e).__name__}: {e}"
        print(f"[shim] attempt {attempt}: {len(text)} chars streamed in {time.time() - t0:.1f}s, tool_call={bool(tool)}", file=sys.stderr)
        if tool:
            return _tool_call(tool, model), None
        if _looks_like_error(text):
            return None, f"[hermes-inkling] {text.strip()[:400]}"
        if text.strip():
            return _resp(content=text, model=model), None
        user_prompt += "\n\nAssistant: (empty answer) Please answer or emit a tool call."
    return None, "[hermes-inkling] no answer produced"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/v1/models", "/v1/models/"):
            self._send(200, {"object": "list", "data": [{"id": DEFAULT_MODEL, "object": "model"}]})
        elif self.path in ("/health", "/healthz"):
            self._send(200, {"ok": True, "model": DEFAULT_MODEL, "space": SPACE})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/v1/chat/completions/"):
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid JSON body"})
            return
        model = body.get("model") or DEFAULT_MODEL
        messages = body.get("messages") or []
        tools = body.get("tools") or []
        try:
            max_tokens = max(MIN_TOKENS, min(MAX_TOKENS, int(body.get("max_tokens") or 1024)))
        except (TypeError, ValueError):
            max_tokens = 1024
        if body.get("stream"):
            self._stream_begin()
            try:
                result, error = _completion_stream(
                    messages, tools,
                    lambda s: self._write_chunk(_sse({"choices": [{"delta": {"content": s}, "index": 0}]})),
                    model, max_tokens,
                )
            except Exception as e:  # noqa: BLE001
                self._write_chunk(_sse({"error": f"{type(e).__name__}: {e}"}))
                self._write_chunk(b"")
                return
            if error:
                self._write_chunk(_sse({"error": error}))
                self._write_chunk(b"")
                return
            choice = result["choices"][0]
            delta = {}
            if choice["message"].get("tool_calls"):
                delta["tool_calls"] = [{
                    "index": 0,
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]},
                } for tc in choice["message"]["tool_calls"]]
            self._write_chunk(_sse({"choices": [{"delta": delta, "index": 0}]}))
            self._write_chunk(_sse({"choices": [{"delta": {}, "finish_reason": choice["finish_reason"], "index": 0}]}))
            self._write_chunk(b"data: [DONE]\n\n")
            self._write_chunk(b"")
            return
        result, error = _completion(messages, tools, model, max_tokens)
        if error:
            self._send(502, {"error": error})
        else:
            self._send(200, result)

    def _stream_begin(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self._write_chunk(_sse({"choices": [{"delta": {"role": "assistant"}, "index": 0}]}))

    def _write_chunk(self, data):
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def log_message(self, fmt, *args):
        print(f"[shim] {fmt % args}", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description="OpenAI-compatible shim for Beexly/hermes-inkling")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8137)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[shim] http://{args.host}:{args.port}/v1 ready (space={SPACE})", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
