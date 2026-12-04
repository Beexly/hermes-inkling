"""Streaming OpenAI-compatible shim for the Inkling Space.

Hermes speaks OpenAI chat-completions; the Space speaks Gradio /chat, a
generator that yields CUMULATIVE snapshots of the reply. This shim forwards only
the new suffix of each snapshot as an SSE delta, budgets the prompt (GPU time on
the Space is metered), and turns Space/quota failures into readable messages.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from inkling import DEFAULT_SPACE, REASONING_EFFORTS, InklingError, chat, iter_chat
from inkling_prompt import build_messages, extract_tool_call

DEFAULT_MODEL = "inkling"
MIN_TOKENS, MAX_TOKENS = 128, 2048
SPACE = os.environ.get("INKLING_SPACE", DEFAULT_SPACE)
ERROR_MARKERS = ("quota exhausted", "zerogpu quota", "out of memory", "generation failed", "failed to load")
PLACEHOLDERS = ("…", "...")
HOLD_LIMIT = 2000  # buffer a possible tool-call JSON up to this many chars


def _env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


MAX_STEPS = _env_int("INKLING_MAX_ATTEMPTS", 2)  # each retry costs GPU seconds
READY_TIMEOUT = _env_int("INKLING_READY_TIMEOUT", 45)  # fail fast if the Space is paused
CONTEXT_LENGTH = _env_int("INKLING_CONTEXT", 32768)  # advertised to Hermes for compression
DEFAULT_EFFORT = os.environ.get("INKLING_EFFORT", "low")
if DEFAULT_EFFORT not in REASONING_EFFORTS:
    DEFAULT_EFFORT = "low"
# Hermes sends reasoning_effort (often "high") on every call. Thinking tokens are
# GPU seconds on a metered quota, so the shim's own setting wins unless opted in.
CLIENT_EFFORT = os.environ.get("INKLING_CLIENT_EFFORT", "0") == "1"


def _sse(obj) -> bytes:
    if obj == "[DONE]":
        return b"data: [DONE]\n\n"
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def _looks_like_error(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in ERROR_MARKERS)


def friendly_error(exc_or_text) -> str:
    """Readable one-liner for Space/quota failures (shown to the user in Hermes)."""
    msg = str(exc_or_text)
    low = msg.lower()
    if "quota" in low:
        m = re.search(r"try again in ([0-9:]+)", msg, re.I)
        when = f" Resets in {m.group(1)}." if m else ""
        return (
            f"[hermes-inkling] ZeroGPU quota exhausted for this account.{when} "
            "Switch models with /model until then, or add credits at huggingface.co/settings."
        )
    if "did not become ready" in low or ("503" in low and "info" in low):
        return (
            "[hermes-inkling] The Space is not responding (paused or still starting). "
            "Check Beexly/hermes-inkling on huggingface.co and restart it if needed; cold start takes about 3 minutes."
        )
    return f"[hermes-inkling] {msg.strip()[:400]}"


class SnapshotForwarder:
    """Turn the Space's cumulative snapshots into append-only text deltas.

    - snapshots that extend the previous one emit only the new suffix;
    - a possible tool-call JSON prefix is held back until it parses (or is long
      enough to be prose), then everything held is flushed in one piece;
    - a snapshot that does NOT extend the previous one is a rewrite. The Space
      does this once at the end: while the model is thinking it shows the
      thinking text, then replaces it with the clean answer. If that answer is
      already contained in what was streamed it is not sent a second time;
    - the placeholder "…" the Space shows before any text is ignored.
    """

    def __init__(self):
        self.prev = ""
        self.full = ""
        self.emitted = ""
        self.mode = "decide"
        self.chunks = 0
        self.tool = None

    def _emit(self, text: str) -> str:
        self.emitted += text
        return text

    def _rewrite(self, snap: str) -> str:
        if snap in self.emitted:
            return ""
        return self._emit(("\n\n" if self.emitted else "") + snap)

    def feed(self, snap: str) -> str:
        """Return the text to send now ('' = nothing)."""
        if snap.strip() in PLACEHOLDERS:
            return ""
        extends = snap.startswith(self.prev)
        delta = snap[len(self.prev):] if extends else None
        self.prev = snap
        self.full = snap
        self.chunks += 1
        if self.mode == "text":
            return self._emit(delta) if delta is not None else self._rewrite(snap)
        call = extract_tool_call(snap)
        if call:
            self.tool = call
            return ""
        if snap.lstrip().startswith(("{", "```")) and len(snap) < HOLD_LIMIT:
            return ""
        self.mode = "text"
        return self._emit(snap)

    def finish(self):
        """Return (flush_text, final_text, tool_call) once the Space is done."""
        call = self.tool or extract_tool_call(self.full)
        if call:
            return "", "", call
        flush = ""
        if self.mode == "decide" and self.full.strip():
            self.mode = "text"
            flush = self._emit(self.full)
        return flush, self.full, None


def _resp(content=None, tool_calls=None, model=DEFAULT_MODEL):
    message = {"role": "assistant"}
    if content is not None:
        message["content"] = content
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _tool_call(call, model):
    return _resp(
        tool_calls=[{
            "id": f"call_{uuid.uuid4().hex[:16]}",
            "type": "function",
            "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
        }],
        model=model,
    )


def _log_prompt(stats: dict, effort: str, max_new_tokens: int):
    print(
        f"[shim] prompt: system {stats['system_before']}->{stats['system_after']} chars, "
        f"history {stats['history_before']}->{stats['history_after']} chars "
        f"({stats['turns_before']}->{stats['turns_after']} turns), tools={stats['tools']}, "
        f"effort={effort}, max_new_tokens={max_new_tokens}",
        file=sys.stderr,
    )


def _attempt_stream(user_prompt, system_prompt, on_delta, max_new_tokens, effort=DEFAULT_EFFORT):
    """One /chat call forwarded snapshot by snapshot. Returns (text, tool_call)."""
    fwd = SnapshotForwarder()
    t0 = time.time()
    t_first = None
    for snap in iter_chat(
        user_prompt,
        system_prompt=system_prompt,
        max_new_tokens=max_new_tokens,
        reasoning_effort=effort,
        space=SPACE,
        ready_timeout=READY_TIMEOUT,
    ):
        if t_first is None:
            t_first = time.time()
        out = fwd.feed(snap)
        if out:
            on_delta(out)
    flush, text, call = fwd.finish()
    if flush:
        on_delta(flush)
    first = f"{t_first - t0:.2f}s" if t_first else "n/a"
    print(
        f"[shim] iter_chat: {fwd.chunks} chunk(s), {len(fwd.full)} chars, first at {first}, total {time.time() - t0:.1f}s",
        file=sys.stderr,
    )
    return text, call


def _completion(messages, tools, model, max_new_tokens=1024, effort=DEFAULT_EFFORT):
    started = time.time()
    stats: dict = {}
    system_prompt, user_prompt = build_messages(messages, tools, stats)
    _log_prompt(stats, effort, max_new_tokens)
    for attempt in range(1, MAX_STEPS + 1):
        if time.time() - started > 240:
            return None, "[hermes-inkling] timed out waiting for the model"
        t0 = time.time()
        try:
            text = str(chat(
                user_prompt, system_prompt=system_prompt, max_new_tokens=max_new_tokens,
                reasoning_effort=effort, space=SPACE, ready_timeout=READY_TIMEOUT,
            ))
        except InklingError as e:
            return None, friendly_error(e)
        except Exception as e:  # noqa: BLE001
            return None, friendly_error(f"{type(e).__name__}: {e}")
        print(f"[shim] attempt {attempt}: {len(text)} chars in {time.time() - t0:.1f}s", file=sys.stderr)
        call = extract_tool_call(text)
        if call:
            return _tool_call(call, model), None
        if _looks_like_error(text):
            return None, friendly_error(text)
        if text.strip():
            return _resp(content=text, model=model), None
        user_prompt += "\n\nAssistant: (empty answer) Please answer or emit a tool call."
    return None, "[hermes-inkling] no answer produced"


def _completion_stream(messages, tools, on_delta, model, max_new_tokens=1024, effort=DEFAULT_EFFORT):
    started = time.time()
    stats: dict = {}
    system_prompt, user_prompt = build_messages(messages, tools, stats)
    _log_prompt(stats, effort, max_new_tokens)
    for attempt in range(1, MAX_STEPS + 1):
        if time.time() - started > 240:
            return None, "[hermes-inkling] timed out waiting for the model"
        t0 = time.time()
        try:
            text, tool = _attempt_stream(user_prompt, system_prompt, on_delta, max_new_tokens, effort)
        except InklingError as e:
            return None, friendly_error(e)
        except Exception as e:  # noqa: BLE001
            return None, friendly_error(f"{type(e).__name__}: {e}")
        print(
            f"[shim] attempt {attempt}: {len(text)} chars streamed in {time.time() - t0:.1f}s, tool_call={bool(tool)}",
            file=sys.stderr,
        )
        if tool:
            return _tool_call(tool, model), None
        if _looks_like_error(text):
            return None, friendly_error(text)
        if text.strip():
            return _resp(content=text, model=model), None
        user_prompt += "\n\nAssistant: (empty answer) Please answer or emit a tool call."
    return None, "[hermes-inkling] no answer produced"


def _pick_effort(body: dict) -> str:
    if not CLIENT_EFFORT:
        return DEFAULT_EFFORT
    asked = body.get("reasoning_effort")
    if asked is None and isinstance(body.get("reasoning"), dict):
        asked = body["reasoning"].get("effort")
    return asked if asked in REASONING_EFFORTS else DEFAULT_EFFORT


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
            self._send(200, {"object": "list", "data": [{
                "id": DEFAULT_MODEL,
                "object": "model",
                "owned_by": "beexly",
                "context_length": CONTEXT_LENGTH,
                "max_model_len": CONTEXT_LENGTH,
            }]})
        elif self.path in ("/health", "/healthz"):
            self._send(200, {"ok": True, "model": DEFAULT_MODEL, "space": SPACE, "effort": DEFAULT_EFFORT})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        # Always consume the body first: leaving it unread on a keep-alive
        # connection corrupts the next request ("Bad request syntax" noise).
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if self.path not in ("/v1/chat/completions", "/v1/chat/completions/"):
            self._send(404, {"error": "not found"})
            return
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid JSON body"})
            return
        model = body.get("model") or DEFAULT_MODEL
        messages = body.get("messages") or []
        tools = body.get("tools") or []
        effort = _pick_effort(body)
        try:
            max_tokens = max(MIN_TOKENS, min(MAX_TOKENS, int(body.get("max_tokens") or 1024)))
        except (TypeError, ValueError):
            max_tokens = 1024
        if body.get("stream"):
            self._stream(messages, tools, model, max_tokens, effort)
            return
        result, error = _completion(messages, tools, model, max_tokens, effort)
        if error:
            self._send(502, {"error": error})
        else:
            self._send(200, result)

    def _stream(self, messages, tools, model, max_tokens, effort):
        rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        def frame(delta, finish=None):
            return _sse({
                "object": "chat.completion.chunk",
                "id": rid,
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            })

        self._stream_begin(frame({"role": "assistant"}))
        try:
            result, error = _completion_stream(
                messages, tools, lambda s: self._write_chunk(frame({"content": s})), model, max_tokens, effort,
            )
        except Exception as e:  # noqa: BLE001
            result, error = None, friendly_error(f"{type(e).__name__}: {e}")
        if error:
            # Deliver as a normal assistant message and finish cleanly. An SSE
            # error object makes clients retry, and each retry can burn GPU time.
            self._write_chunk(frame({"content": error}))
            self._write_chunk(frame({}, "stop"))
            self._write_chunk(b"data: [DONE]\n\n")
            self._write_chunk(b"")
            return
        choice = result["choices"][0]
        if choice["message"].get("tool_calls"):
            self._write_chunk(frame({"tool_calls": [{
                "index": 0,
                "id": tc["id"],
                "type": "function",
                "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]},
            } for tc in choice["message"]["tool_calls"]]}))
        self._write_chunk(frame({}, choice["finish_reason"]))
        self._write_chunk(b"data: [DONE]\n\n")
        self._write_chunk(b"")

    def _stream_begin(self, first_frame: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self._write_chunk(first_frame)

    def _write_chunk(self, data):
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def log_message(self, fmt, *args):
        print(f"[shim] {fmt % args}", file=sys.stderr)


class QuietServer(ThreadingHTTPServer):
    """Clients (Hermes, curl) drop connections routinely; don't print a traceback each time."""

    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def main(argv=None):
    parser = argparse.ArgumentParser(description="OpenAI-compatible shim for Beexly/hermes-inkling")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8137)
    args = parser.parse_args(argv)
    server = QuietServer((args.host, args.port), Handler)
    print(f"[shim] http://{args.host}:{args.port}/v1 ready (space={SPACE}, effort={DEFAULT_EFFORT})", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
