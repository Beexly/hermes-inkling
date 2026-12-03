"""Individual proof checks for the Beexly/hermes-inkling API.

Each check returns a dict with at least: status ("PASS"/"FAIL"/"BLOCKED"), ok, detail.
BLOCKED means the Space or the caller's ZeroGPU quota prevented the run -- not a
product failure. See proofrun.py for the runner.
"""

from __future__ import annotations

import signal
import time

from inkling import InklingError, agent_run, chat

QUOTA_MARKERS = ("quota exhausted", "exceeded your zerogpu runs limit", "zerogpu runs limit")
TIMEOUT = 420


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout("call exceeded deadline")


signal.signal(signal.SIGALRM, _alarm)


def _run(fn, *args, timeout: int = TIMEOUT, **kwargs):
    """Run a client call under a wall-clock deadline -> (ok, value, elapsed, error)."""
    t0 = time.time()
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        return True, fn(*args, **kwargs), time.time() - t0, None
    except Exception as e:  # noqa: BLE001
        return False, None, time.time() - t0, e
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def _is_quota(error) -> bool:
    return error is not None and any(m in str(error).lower() for m in QUOTA_MARKERS)


def _failed(elapsed: float, error) -> dict:
    if _is_quota(error):
        return {"status": "BLOCKED", "ok": False, "detail": f"quota: {error}"}
    return {
        "status": "FAIL",
        "ok": False,
        "detail": f"{type(error).__name__}: {error}",
        "elapsed_s": round(elapsed, 2),
    }


def check_basic_chat() -> dict:
    ok, value, elapsed, error = _run(chat, "Reply with exactly: proof-chat-ok", max_new_tokens=256)
    if not ok:
        return _failed(elapsed, error)
    text = str(value)
    passed = text.strip() == "proof-chat-ok"
    return {
        "status": "PASS" if passed else "FAIL",
        "ok": passed,
        "detail": f"exact_match={passed} elapsed={elapsed:.1f}s output={text[:80]!r}",
        "elapsed_s": round(elapsed, 2),
        "output": text,
    }


def check_error_path() -> dict:
    """Bad params must fail cleanly, locally or as a clean app error."""
    try:
        chat("hi", reasoning_effort="turbo")  # type: ignore[arg-type]
    except ValueError as e:
        if "must be one of" in str(e):
            return {"status": "PASS", "ok": True, "detail": f"rejected locally: {e}"}
        return {"status": "FAIL", "ok": False, "detail": f"unexpected ValueError: {e}"}
    except Exception as e:  # noqa: BLE001
        return {"status": "FAIL", "ok": False, "detail": f"unexpected {type(e).__name__}: {e}"}

    ok, value, elapsed, error = _run(chat, "Reply with exactly: ok", max_new_tokens=64)
    if not ok:
        return _failed(elapsed, error)
    return {
        "status": "FAIL",
        "ok": False,
        "detail": "invalid reasoning_effort was accepted by the stack",
        "elapsed_s": round(elapsed, 2),
    }


def check_code_fix() -> dict:
    prompt = (
        "Write Python code defining add_one(x) that returns x + 1, then show the exact "
        "output of print(add_one(41)). Include an assert statement inside the code. "
        "Reply with the code block and the number on the last line."
    )
    ok, value, elapsed, error = _run(chat, prompt, max_new_tokens=1024)
    if not ok:
        return _failed(elapsed, error)

    text = str(value)
    has_assert = "assert" in text.lower()
    has_func = "add_one" in text
    has_answer = "42" in text
    passed = has_assert and has_func and has_answer
    return {
        "status": "PASS" if passed else "FAIL",
        "ok": passed,
        "detail": (
            f"assert={has_assert} add_one={has_func} result_42={has_answer} "
            f"chars={len(text)} elapsed={elapsed:.1f}s"
        ),
        "elapsed_s": round(elapsed, 2),
        "output": text,
    }


def check_long_generation() -> dict:
    prompt = (
        "Describe, in exactly 45 short numbered bullets, how a transformer MoE layer "
        "routes tokens to experts. Keep each bullet under 12 words."
    )
    ok, value, elapsed, error = _run(chat, prompt, max_new_tokens=1024)
    if not ok:
        return _failed(elapsed, error)

    text = str(value)
    likely_truncated = len(text) < 400 or (len(text) > 6000 and text[-1] not in ".!?)\"'")
    return {
        "status": "PASS" if not likely_truncated else "FAIL",
        "ok": not likely_truncated,
        "detail": (
            f"chars={len(text)} elapsed_s={elapsed:.1f} "
            f"chars_per_s={len(text)/max(elapsed,1e-9):.0f} likely_truncated={likely_truncated}"
        ),
        "elapsed_s": round(elapsed, 2),
        "chars": len(text),
        "output": text,
    }
