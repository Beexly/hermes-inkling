"""A/B reasoning_effort on the live Space: latency, GPU-heavy chunk counts, thinking leak.

Run when ZeroGPU quota is available (each effort costs a few GPU seconds):
    py bench_effort.py            # none, minimal, low
    py bench_effort.py none low   # chosen efforts
Pick the cheapest effort whose answer is still correct and leak-free, then set
INKLING_EFFORT in start-shim.cmd.
"""

import sys
import time

from inkling import InklingError, iter_chat

PROMPT = "Count from 1 to 8, one number per line."


def run(effort: str) -> dict:
    t0 = time.time()
    snaps = []
    try:
        for s in iter_chat(PROMPT, system_prompt="Be brief.", max_new_tokens=256, reasoning_effort=effort):
            snaps.append((time.time() - t0, s))
    except InklingError as e:
        return {"effort": effort, "error": str(e)[:200]}
    if not snaps:
        return {"effort": effort, "error": "no output"}
    real = [s for _, s in snaps if s.strip() not in ("…", "...")]
    final = real[-1] if real else ""
    leaked = any(not final.startswith(s) and not s.startswith(final) for s in real[:-1])
    first_text = next((t for t, s in snaps if s.strip() not in ("…", "...")), None)
    return {
        "effort": effort,
        "total_s": round(time.time() - t0, 1),
        "first_text_s": round(first_text, 1) if first_text is not None else None,
        "snapshots": len(snaps),
        "final_chars": len(final),
        "thinking_leak": leaked,
        "correct": all(str(n) in final for n in range(1, 9)),
    }


if __name__ == "__main__":
    for effort in (sys.argv[1:] or ["none", "minimal", "low"]):
        print(run(effort), flush=True)
