"""Command-line front end for the Beexly/hermes-inkling Space.

Installed as `hermes-inkling`. Waits out ZeroGPU cold start (~3 min) before the
first call: a bare Client() during worker init surfaces as a bare RuntimeError,
which is exactly the failure the fix is meant to prevent.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
import urllib.request

from inkling import (
    DEFAULT_SPACE,
    REASONING_EFFORTS,
    agent_run,
    chat,
)

def _call(fn, *args, **kwargs):
    """Call a gradio_client function with its stdout banner suppressed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*args, **kwargs)


def _trace_error(trace):
    """Return the app-level error text if /agent_run answered with one."""
    if isinstance(trace, str):
        try:
            trace = json.loads(trace)
        except json.JSONDecodeError:
            return None
    if isinstance(trace, dict):
        for key in ("error", "message"):
            value = trace.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return None


def _agent_error(run):
    """Surface a quota/app refusal from /agent_run as a real failure."""
    err = _trace_error(run.tool_trace)
    if err:
        return err
    answer = (run.final_answer or "").lower()
    if run.steps == 0 and any(m in answer for m in QUOTA_MARKERS):
        return run.final_answer
    return None


READY_TIMEOUT = 600
QUOTA_MARKERS = ("zerogpu quota exhausted", "exceeded your zerogpu runs limit", "quota exhausted")


def _space_host(space: str) -> str:
    owner, name = space.split("/", 1)
    return f"{owner}-{name}".lower() + ".hf.space"


def _note(msg: str) -> None:
    print(f"[inkling] {msg}", file=sys.stderr)


def wait_ready(space: str = DEFAULT_SPACE, timeout: int = READY_TIMEOUT, poll: int = 15) -> dict:
    """Block until /gradio_api/info answers; return the API manifest."""
    deadline = time.time() + timeout
    last: Exception | str = "not started"
    while time.time() < deadline:
        try:
            url = f"https://{_space_host(space)}/gradio_api/info"
            req = urllib.request.Request(url, headers={"User-Agent": "hermes-inkling-cli/0.1"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                info = json.load(resp)
            _note(f"{space} is ready")
            return info
        except Exception as e:  # noqa: BLE001 - keep polling until deadline
            last = e
            time.sleep(poll)
    raise RuntimeError(f"{space} not ready after {timeout}s (last error: {last})")


def doctor(space: str = DEFAULT_SPACE, timeout: int = 120) -> dict:
    """Readiness + endpoint manifest, no generation (cheap, safe to poll)."""
    t0 = time.time()
    try:
        info = wait_ready(space, timeout=timeout)
        return {
            "ok": True,
            "space": space,
            "endpoints": sorted((info.get("named_endpoints") or {}).keys()),
            "ready_s": round(time.time() - t0, 1),
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "space": space, "error": f"{type(e).__name__}: {e}"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hermes-inkling", description="Client for Beexly/hermes-inkling (/chat, /agent_run)"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chat = sub.add_parser("chat", help="send one turn to /chat")
    p_chat.add_argument("message", nargs="?", default="-")
    p_chat.add_argument("--system", default="", help="system prompt")
    p_chat.add_argument("--tokens", type=float, default=1024, help="max_new_tokens (128-2048)")
    p_chat.add_argument("--reasoning", default="low", choices=REASONING_EFFORTS)
    p_chat.add_argument("--json", action="store_true", help="emit a JSON envelope")
    p_chat.add_argument("--space", default=DEFAULT_SPACE)

    p_agent = sub.add_parser("agent", help="run an autonomous task with /agent_run")
    p_agent.add_argument("task", nargs="?", default="-")
    p_agent.add_argument("--max-steps", type=int, default=6)
    p_agent.add_argument("--max-tokens", type=float, default=768, help="max tokens per step")
    p_agent.add_argument("--reasoning", default="low", choices=REASONING_EFFORTS)
    p_agent.add_argument("--show-trace", action="store_true")
    p_agent.add_argument("--json", action="store_true", help="emit a JSON envelope")
    p_agent.add_argument("--space", default=DEFAULT_SPACE)

    p_doctor = sub.add_parser("doctor", help="check readiness and endpoints (no generation)")
    p_doctor.add_argument("--json", action="store_true")
    p_doctor.add_argument("--space", default=DEFAULT_SPACE)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.cmd == "doctor":
        report = doctor(args.space)
        if args.json:
            print(json.dumps(report, indent=2))
        elif report["ok"]:
            print(f"{args.space}: ready")
            print(f"  endpoints: {', '.join(report['endpoints'])}")
            print(f"  /gradio_api/info in {report['ready_s']}s")
        else:
            print(f"{args.space}: NOT ready -> {report['error']}", file=sys.stderr)
        return 0 if report["ok"] else 1

    # Warm the Space first so the first real call doesn't die in worker init.
    try:
        wait_ready(args.space)
    except Exception as e:  # noqa: BLE001
        if args.json:
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        else:
            print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    if args.cmd == "chat":
        message = sys.stdin.read() if args.message == "-" else args.message
        try:
            out = _call(chat, message, args.system, args.tokens, args.reasoning, space=args.space)
        except Exception as e:  # noqa: BLE001
            if args.json:
                print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
            else:
                print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        print(json.dumps({"ok": True, "space": args.space, "output": out}) if args.json else out)
        return 0

    task = sys.stdin.read() if args.task == "-" else args.task
    try:
        run = _call(agent_run, task, args.max_steps, args.max_tokens, args.reasoning, space=args.space)
        _err = _agent_error(run)
        if _err:
            raise RuntimeError(_err)
    except Exception as e:  # noqa: BLE001
        if args.json:
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        else:
            print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"ok": True, "space": args.space, **run.as_dict()}, default=str))
    else:
        print(run.final_answer)
        if args.show_trace:
            print("\n--- tool trace ---")
            print(json.dumps(run.tool_trace, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def main_cli() -> int:
    """Entry point for the `hermes-inkling` console script."""
    return main()
