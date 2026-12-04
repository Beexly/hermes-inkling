"""Streaming OpenAI-compatible shim for the Inkling Space.

Hermes speaks OpenAI chat-completions; the Space speaks Gradio /chat, a
generator that yields CUMULATIVE snapshots of the reply. This shim forwards only
the new suffix of each snapshot as an SSE delta, budgets the prompt (GPU time on
the Space is metered), and turns Space/quota failures into readable messages.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import time
import threading
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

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
# Advertised to Hermes. Hermes refuses models below 64K, and compresses at roughly half of
# this, so 262144 means ~130K-token conversations: long ones go to the free 1M-context
# models (see LONG_CHARS) and Inkling only ever sees the trimmed slice.
CONTEXT_LENGTH = max(65536, _env_int("INKLING_CONTEXT", 262144))
DEFAULT_EFFORT = os.environ.get("INKLING_EFFORT", "minimal")
if DEFAULT_EFFORT not in REASONING_EFFORTS:
    DEFAULT_EFFORT = "minimal"
# Hermes sends reasoning_effort (often "high") on every call. Thinking tokens are
# GPU seconds on a metered quota, so the shim's own setting wins unless opted in.
CLIENT_EFFORT = os.environ.get("INKLING_CLIENT_EFFORT", "0") == "1"

# --- free fallback + GPU budget ------------------------------------------------
# Inkling runs on metered ZeroGPU. The shim keeps a per-day ledger of GPU seconds
# (wall time of each Inkling call, which slightly over-counts) and, once the daily
# budget is spent or Inkling is unavailable, forwards the request to a free
# OpenRouter model instead of failing. 0 minutes = never use Inkling; unset = 5.
# Free models with 1M context + tool calling, tried in order (OpenRouter `models` routing
# moves on if one is rate-limited or down).
FALLBACK_MODELS = [m.strip() for m in os.environ.get(
    "INKLING_FALLBACK_MODEL",
    "nvidia/nemotron-3.5-lightning:free,nvidia/nemotron-3-ultra-550b-a55b:free,"
    "particle-ai/particle-1:free,google/gemma-4-31b-it:free",
).split(",") if m.strip()]
FALLBACK_MODEL = FALLBACK_MODELS[0]
# Conversations longer than this (chars, excluding the system prompt) go straight to the
# free long-context models: Inkling's Space handles ~100K tokens per call at most and every
# token of prefill is paid GPU time. 0 disables.
LONG_CHARS = _env_int("INKLING_LONG_CHARS", 100000)
BANK_DAYS = 3  # unused daily budget carries over for this many days
FALLBACK_URL = os.environ.get("INKLING_FALLBACK_URL", "https://openrouter.ai/api/v1/chat/completions")
FALLBACK_FIELDS = ("messages", "tools", "tool_choice", "temperature", "top_p", "max_tokens", "stop")
_LEDGER_LOCK = threading.Lock()


def _daily_budget_sec() -> float:
    try:
        return max(0.0, float(os.environ.get("INKLING_DAILY_GPU_MIN", "10"))) * 60
    except ValueError:
        return 600.0


def _ledger_path() -> Path:
    return Path(os.environ.get("INKLING_LEDGER") or (Path.home() / ".hermes-inkling" / "gpu_ledger.json"))


def _read_ledger():
    """Return (balance_seconds, today). The balance gains one day's allowance per elapsed
    day, capped at BANK_DAYS days, so an every-other-day user can spend two days at once."""
    daily = _daily_budget_sec()
    today = datetime.date.today()
    try:
        data = json.loads(_ledger_path().read_text(encoding="utf-8"))
        last = datetime.date.fromisoformat(data["date"])
        balance = float(data["balance"])
    except (OSError, ValueError, KeyError, TypeError):
        return daily, today
    days = max(0, (today - last).days)
    return min(daily * BANK_DAYS, balance + days * daily), today


def gpu_balance_seconds() -> float:
    return _read_ledger()[0]


def add_gpu_seconds(seconds: float) -> None:
    with _LEDGER_LOCK:
        balance, today = _read_ledger()
        balance -= max(0.0, seconds)
        path = _ledger_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"date": today.isoformat(), "balance": round(balance, 1)}), encoding="utf-8")
        except OSError as e:
            print(f"[shim] could not write GPU ledger: {e}", file=sys.stderr)


def budget_exhausted() -> bool:
    return gpu_balance_seconds() <= 0


def conversation_chars(messages) -> int:
    total = 0
    for m in messages:
        if m.get("role") == "system":
            continue
        c = m.get("content")
        total += len(c) if isinstance(c, str) else len(json.dumps(c, default=str)) if c else 0
        for tc in m.get("tool_calls") or []:
            total += len(str((tc.get("function") or {}).get("arguments", "")))
    return total


def route_reason(messages):
    """Why this request should skip Inkling and use the free tier, or None to use Inkling."""
    if budget_exhausted():
        return f"Inkling GPU budget used ({_daily_budget_sec() / 60:g} min/day, banked {BANK_DAYS} days)"
    if LONG_CHARS and openrouter_key():
        n = conversation_chars(messages)
        if n > LONG_CHARS:
            return f"conversation is {n // 1000}K chars, beyond what Inkling's GPU can take"
    return None


def openrouter_key():
    """Key from the environment or Hermes' own .env. Never logged or printed."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key.strip()
    candidates = [os.environ.get("HERMES_ENV_FILE")]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.append(str(Path(local) / "hermes" / ".env"))
    candidates.append(str(Path.home() / ".hermes" / ".env"))
    for c in candidates:
        if not c:
            continue
        try:
            for line in Path(c).read_text(encoding="utf-8").splitlines():
                if line.startswith("OPENROUTER_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip("'\"")
                    if val:
                        return val
        except OSError:
            continue
    return None


def fallback_payload(body: dict, stream: bool) -> dict:
    payload = {k: body[k] for k in FALLBACK_FIELDS if body.get(k) is not None}
    payload["model"] = FALLBACK_MODEL
    if len(FALLBACK_MODELS) > 1:
        payload["models"] = FALLBACK_MODELS
    payload["stream"] = stream
    return payload


def open_fallback(payload: dict, key: str):
    req = urllib.request.Request(
        FALLBACK_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-Title": "hermes-inkling-shim",
        },
    )
    return urllib.request.urlopen(req, timeout=120)


def notice(reason: str) -> str:
    return f"[hermes-inkling] {reason}; answered by free model ({FALLBACK_MODEL} preferred).\n\n"


def short_reason(error) -> str:
    low = str(error or "").lower()
    if "quota" in low:
        return "ZeroGPU quota exhausted"
    if "not responding" in low or "did not become ready" in low:
        return "Inkling Space not running"
    return "Inkling gave no answer"


def used_no_gpu(error) -> bool:
    low = str(error or "").lower()
    return "quota" in low or "not responding" in low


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
            self._send(200, {
                "ok": True, "model": DEFAULT_MODEL, "space": SPACE, "effort": DEFAULT_EFFORT,
                "gpu_balance_seconds": round(gpu_balance_seconds()), "gpu_daily_seconds": round(_daily_budget_sec()),
                "fallback": FALLBACK_MODEL if openrouter_key() else None,
            })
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
            self._stream(body, messages, tools, model, max_tokens, effort)
            return
        self._non_stream(body, messages, tools, model, max_tokens, effort)

    def _non_stream(self, body, messages, tools, model, max_tokens, effort):
        error, reason = None, None
        reason = route_reason(messages)
        if reason is None:
            t0 = time.time()
            result, error = _completion(messages, tools, model, max_tokens, effort)
            if not used_no_gpu(error):
                add_gpu_seconds(time.time() - t0)
            if not error:
                self._send(200, result)
                return
            reason = short_reason(error)
        key = openrouter_key()
        if key:
            try:
                with open_fallback(fallback_payload(body, False), key) as resp:
                    out = json.loads(resp.read())
                msg = (out.get("choices") or [{}])[0].get("message") or {}
                if isinstance(msg.get("content"), str):
                    msg["content"] = notice(reason) + msg["content"]
                self._send(200, out)
                return
            except Exception as e:  # noqa: BLE001
                why = f"{type(e).__name__}"
        else:
            why = "no OPENROUTER_API_KEY found"
        self._send(502, {"error": error or f"[hermes-inkling] {reason}; free fallback unavailable: {why}"})

    def _stream(self, body, messages, tools, model, max_tokens, effort):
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
        emitted = []

        def on_delta(s):
            emitted.append(1)
            self._write_chunk(frame({"content": s}))

        error, reason = None, None
        reason = route_reason(messages)
        if reason is None:
            t0 = time.time()
            try:
                result, error = _completion_stream(messages, tools, on_delta, model, max_tokens, effort)
            except Exception as e:  # noqa: BLE001
                result, error = None, friendly_error(f"{type(e).__name__}: {e}")
            if not used_no_gpu(error):
                add_gpu_seconds(time.time() - t0)
            if not error:
                self._finish_inkling(frame, result)
                return
            if not emitted:
                reason = short_reason(error)
        if reason:
            ok, why = self._fallback_stream(body, frame, reason)
            if ok:
                return
            error = f"{error} (free fallback unavailable: {why})" if error else (
                f"[hermes-inkling] {reason}; free fallback unavailable: {why}"
            )
        # Deliver as a normal assistant message and finish cleanly. An SSE error
        # object makes clients retry, and each retry can burn GPU time.
        self._write_chunk(frame({"content": error}))
        self._write_chunk(frame({}, "stop"))
        self._write_chunk(b"data: [DONE]\n\n")
        self._write_chunk(b"")

    def _finish_inkling(self, frame, result):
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

    def _fallback_stream(self, body, frame, reason):
        """Pipe a free OpenRouter model's SSE stream to the client. Returns (ok, why_not)."""
        key = openrouter_key()
        if not key:
            return False, "no OPENROUTER_API_KEY found"
        try:
            resp = open_fallback(fallback_payload(body, True), key)
        except urllib.error.HTTPError as e:
            return False, f"HTTP {e.code} from {FALLBACK_MODEL}"
        except Exception as e:  # noqa: BLE001
            return False, f"{type(e).__name__}"
        print(f"[shim] fallback: {reason} -> {FALLBACK_MODEL}", file=sys.stderr)
        self._write_chunk(frame({"content": notice(reason)}))
        saw_done = False
        with resp:
            for line in resp:
                if line.strip() == b"data: [DONE]":
                    saw_done = True
                self._write_chunk(line)
        if not saw_done:
            self._write_chunk(b"data: [DONE]\n\n")
        self._write_chunk(b"")
        return True, ""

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
