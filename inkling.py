"""Python client for the Beexly/hermes-inkling Gradio Space.

Endpoints (verified live, Space sha 3c07ded2):
  /chat       -> str  (the JSON-decoded value from the "Response" panel)
  /agent_run  -> (final_answer: str, tool_trace_json: str)

Usage:
    from inkling import chat, agent_run, doctor

    print(chat("Hello!!", system_prompt="Be brief."))
    run = agent_run("Summarize the latest release notes", max_steps=4)
    print(run.final_answer, run.steps)
    print(doctor())

CLI (installed as `hermes-inkling`):
    hermes-inkling chat "Hello!!" --json
    hermes-inkling agent "What is 2+2?" --max-steps 3 --json
    hermes-inkling doctor
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

DEFAULT_SPACE = os.environ.get("INKLING_SPACE", "Beexly/hermes-inkling")
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")
CHAT_MIN_TOKENS, CHAT_MAX_TOKENS = 128, 2048
DEFAULT_READY_TIMEOUT = 600  # ZeroGPU cold start is ~3 min

_client = None
_ready_at = 0.0


def _space_host(space: str) -> str:
    owner, name = space.split("/", 1)
    return f"{owner}-{name}".lower() + ".hf.space"


def _get_info(space: str) -> dict:
    url = f"https://{_space_host(space)}/gradio_api/info"
    req = urllib.request.Request(url, headers={"User-Agent": "hermes-inkling/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise RuntimeError(
                f"{space} returned HTTP {e.code}; pass token=... (or set HF_TOKEN) if it is private"
            ) from e
        raise


def wait_ready(space: str = DEFAULT_SPACE, timeout: int = DEFAULT_READY_TIMEOUT, poll: int = 10) -> dict:
    """Block until /gradio_api/info answers, then return the API manifest.

    Cold-starting a ZeroGPU Space takes ~3 min; a bare Client() call can fail with
    a bare RuntimeError while the worker is still initializing.
    """
    global _ready_at
    if _ready_at and (time.time() - _ready_at) < 600:
        return {}
    deadline = time.time() + timeout
    last: Exception | str = "not started"
    while time.time() < deadline:
        try:
            info = _get_info(space)
            _ready_at = time.time()
            return info
        except Exception as e:  # noqa: BLE001 - keep polling until deadline
            last = e
            time.sleep(poll)
    raise RuntimeError(f"{space} did not become ready within {timeout}s (last error: {last})")


def _get_client(
    token: str | None = None,
    space: str = DEFAULT_SPACE,
    ready_timeout: int = DEFAULT_READY_TIMEOUT,
):
    """Lazily build (and cache) the Gradio client, waiting out cold start."""
    global _client
    if _client is None:
        from gradio_client import Client

        wait_ready(space, timeout=ready_timeout)
        hf_token = token or os.environ.get("HF_TOKEN")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _client = Client(space, hf_token=hf_token) if hf_token else Client(space)
    return _client
def _check_effort(reasoning_effort: str) -> str:
    if reasoning_effort not in REASONING_EFFORTS:
        raise ValueError(
            f"reasoning_effort must be one of {REASONING_EFFORTS}, got {reasoning_effort!r}"
        )
    return reasoning_effort


def chat(
    message: str,
    system_prompt: str = "",
    max_new_tokens: float = 1024,
    reasoning_effort: str = "low",
    token: str | None = None,
    space: str = DEFAULT_SPACE,
    ready_timeout: int = DEFAULT_READY_TIMEOUT,
) -> Any:
    """Send one turn to /chat and return the raw Response value."""
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string")
    max_new_tokens = max(CHAT_MIN_TOKENS, min(CHAT_MAX_TOKENS, float(max_new_tokens)))

    client = _get_client(token, space, ready_timeout)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            result = client.predict(
                message=message,
                system_prompt=system_prompt or "",
                max_new_tokens=max_new_tokens,
                reasoning_effort=_check_effort(reasoning_effort),
                api_name="/chat",
            )
    except Exception as e:
        if "quota exhausted" in str(e).lower():
            raise InklingError(str(e)) from e
        raise
    return result


def iter_chat(
    message: str,
    system_prompt: str = "",
    max_new_tokens: float = 1024,
    reasoning_effort: str = "low",
    token: str | None = None,
    space: str = DEFAULT_SPACE,
    ready_timeout: int = DEFAULT_READY_TIMEOUT,
):
    """Yield text deltas from /chat as the model generates them.

    /chat is a Gradio generator, so the queue exposes intermediate outputs.
    predict() returns only the final value; submit() returns a Job that can be
    iterated to get each output as it arrives. If an endpoint ever stops being
    a generator, this still works — it simply yields the single final value.
    """
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message must be a non-empty string")
    max_new_tokens = max(CHAT_MIN_TOKENS, min(CHAT_MAX_TOKENS, float(max_new_tokens)))

    client = _get_client(token, space, ready_timeout)
    job = client.submit(
        message=message,
        system_prompt=system_prompt or "",
        max_new_tokens=max_new_tokens,
        reasoning_effort=_check_effort(reasoning_effort),
        api_name="/chat",
    )
    for out in job:
        if out is None:
            continue
        if isinstance(out, str):
            if out:
                yield out
        else:
            yield str(out)
    # Iterating a failed Job just ends silently; result() re-raises the real
    # error (e.g. ZeroGPU quota) instead of letting callers see "no output".
    try:
        job.result(timeout=10)
    except Exception as e:  # noqa: BLE001
        if "quota" in str(e).lower():
            raise InklingError(str(e)) from e
        raise


@dataclass
class AgentRun:
    """Result of /agent_run."""

    task: str
    final_answer: str
    tool_trace: Any
    raw: tuple = field(repr=False, default=())

    @property
    def steps(self) -> int:
        """Number of tool calls recorded in the trace, if it is JSON."""
        trace = self.tool_trace
        if isinstance(trace, list):
            return len(trace)
        if isinstance(trace, dict):
            for key in ("steps", "tool_calls", "messages", "trace"):
                if isinstance(trace.get(key), list):
                    return len(trace[key])
        return 0

    def as_dict(self) -> dict:
        return {
            "task": self.task,
            "final_answer": self.final_answer,
            "steps": self.steps,
            "tool_trace": self.tool_trace,
        }

    def __str__(self) -> str:
        return self.final_answer
class InklingError(RuntimeError):
    """The Space answered with a friendly error instead of a result."""


def _trace_error(trace_json):
    """Return the app-level error text if /agent_run answered with one."""
    if isinstance(trace_json, str):
        try:
            trace_json = json.loads(trace_json)
        except json.JSONDecodeError:
            return None
    if isinstance(trace_json, dict):
        for key in ("error", "message"):
            value = trace_json.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return None


def agent_run(
    task: str,
    max_steps: float = 6,
    max_tokens: float = 768,
    reasoning_effort: str = "low",
    token: str | None = None,
    space: str = DEFAULT_SPACE,
    ready_timeout: int = DEFAULT_READY_TIMEOUT,
) -> AgentRun:
    """Run /agent_run and return the final answer plus parsed tool trace."""
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string")
    if int(max_steps) < 1:
        raise ValueError("max_steps must be >= 1")

    client = _get_client(token, space, ready_timeout)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        final_answer, trace_json = client.predict(
            task=task,
            max_steps=int(max_steps),
            max_tokens=float(max_tokens),
            reasoning_effort=_check_effort(reasoning_effort),
            api_name="/agent_run",
        )

    error = _trace_error(trace_json)
    if error:
        raise InklingError(error)

    try:
        trace: Any = (
            json.loads(trace_json)
            if isinstance(trace_json, str) and trace_json.strip()
            else trace_json
        )
    except (TypeError, json.JSONDecodeError):
        trace = trace_json

    return AgentRun(
        task=task,
        final_answer=final_answer or "",
        tool_trace=trace,
        raw=(final_answer, trace_json),
    )


def doctor(space: str = DEFAULT_SPACE, ready_timeout: int = 120) -> dict:
    """Report Space readiness and exposed endpoints (no generation)."""
    t0 = time.time()
    try:
        info = wait_ready(space, timeout=ready_timeout)
        return {
            "ok": True,
            "space": space,
            "endpoints": sorted((info.get("named_endpoints") or {}).keys()),
            "api_ready_s": round(time.time() - t0, 1),
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "space": space, "error": f"{type(e).__name__}: {e}"}
