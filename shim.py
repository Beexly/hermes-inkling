"""Local OpenAI-compatible shim: lets Hermes use the Inkling Space as its model.

Hermes speaks /v1/chat/completions (with optional tools and tool results). This
process translates those into the Space's /chat endpoint, asks Inkling for plain
text or one strict-JSON tool call, and returns it in OpenAI shape. The caller
(Hermes) executes tools with its own permissions and posts results back as
"tool" messages, which this shim feeds into the next prompt.

Run:  python shim.py --port 8137
Then point Hermes at http://127.0.0.1:8137/v1 (see SHIM.md).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from inkling import InklingError, chat
from inkling_prompt import build_messages, extract_tool_call

DEFAULT_MODEL = "inkling"
MAX_STEPS = 3


def _resp(content: str | None = None, tool_calls: list | None = None, model: str = DEFAULT_MODEL) -> dict:
    message: dict = {"role": "assistant"}
    if content is not None:
        message["content"] = content
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _tool_call(call: dict, model: str) -> dict:
    return _resp(
        tool_calls=[
            {
                "id": f"call_{int(time.time() * 1000)}",
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call["arguments"]),
                },
            }
        ],
        model=model,
    )


def _completion(messages: list[dict], tools: list[dict], model: str) -> tuple[dict, str | None]:
    started = time.time()
    system_prompt, user_prompt = build_messages(messages, tools)
    print(f"[shim] model call: {len(user_prompt)} chars prompt, {len(tools)} tools", file=sys.stderr)
    for attempt in range(1, MAX_STEPS + 1):
        if time.time() - started > 240:
            return _resp(content="[hermes-inkling] timed out waiting for the model", model=model), None
        attempt_start = time.time()
        try:
            text = str(
                chat(user_prompt, system_prompt=system_prompt, max_new_tokens=1024, reasoning_effort="low")
            )
        except InklingError as e:
            return _resp(content=f"[hermes-inkling] {e}", model=model), None
        except Exception as e:  # noqa: BLE001
            return _resp(content=f"[hermes-inkling] {type(e).__name__}: {e}", model=model), None
        elapsed = time.time() - attempt_start
        call = extract_tool_call(text)
        print(
            f"[shim] attempt {attempt}: {len(text)} chars in {elapsed:.1f}s, tool_call={bool(call)}",
            file=sys.stderr,
        )
        if call:
            return _tool_call(call, model), None
        if text.strip():
            return _resp(content=text, model=model), None
        user_prompt += "\n\nAssistant: (empty answer) Please answer or emit a tool call."
    return _resp(content="[hermes-inkling] no answer produced", model=model), None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/v1/models", "/v1/models/"):
            self._send(200, {"object": "list", "data": [{"id": DEFAULT_MODEL, "object": "model"}]})
        elif self.path in ("/health", "/healthz"):
            self._send(200, {"ok": True, "model": DEFAULT_MODEL})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path not in ("/v1/chat/completions", "/v1/chat/completions/"):
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid JSON body"})
            return
        streaming = bool(body.get("stream"))
        if streaming:
            self._stream_begin()
        result, error = _completion(
            body.get("messages") or [], body.get("tools") or [], body.get("model") or DEFAULT_MODEL
        )
        if streaming:
            self._stream_end(result, error)
        elif error:
            self._send(502, {"error": error})
        else:
            self._send(200, result)

    def _stream_begin(self) -> None:
        """Open the SSE stream immediately.

        The underlying Space call is one-shot (this shim does not forward partial
        tokens), so bytes are buffered until it returns. Emitting the headers and
        an opening chunk here keeps the client's stream watchdog from firing
        during a slow model call.
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self._write_chunk(
            json.dumps(
                {
                    "object": "chat.completion.chunk",
                    "choices": [{"delta": {"role": "assistant"}, "index": 0}],
                }
            ).encode()
        )

    def _stream_end(self, result: dict, error: str | None) -> None:
        if error:
            events = [None, {"error": error}]
        else:
            choice = result["choices"][0]
            message = choice["message"]
            delta: dict = {"role": "assistant"}
            if message.get("content"):
                delta["content"] = message["content"]
            if message.get("tool_calls"):
                delta["tool_calls"] = [
                    {
                        "index": 0,
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]},
                    }
                    for tc in message["tool_calls"]
                ]
            events = [
                {"object": "chat.completion.chunk", "choices": [{"delta": delta, "index": 0}]},
                {
                    "object": "chat.completion.chunk",
                    "choices": [{"delta": {}, "finish_reason": choice["finish_reason"], "index": 0}],
                },
                None,
            ]
        for event in events:
            payload = b"[DONE]" if event is None else json.dumps(event).encode()
            self._write_chunk(b"data: " + payload + b"\n\n")
        self._write_chunk(b"")

    def _write_chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def log_message(self, fmt, *args) -> None:
        print(f"[shim] {fmt % args}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAI-compatible shim for Beexly/hermes-inkling")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8137)
    args = parser.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[shim] http://{args.host}:{args.port}/v1 ready", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
