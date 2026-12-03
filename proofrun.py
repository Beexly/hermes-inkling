"""Proof-run harness for Beexly/hermes-inkling, driven through the public API.

Runs the five checks the Space's 23:20 CT proof run has to establish:

  1. basic_chat       /chat returns an exact string
  2. error_path       bad parameters fail cleanly (friendly-error mapping)
  3. code_fix         /chat emits an assert'd function and the correct +1 result
  4. long_generation  /chat at max_new_tokens=1024 completes; records duration/length
  5. agent_research   /agent_run executes >=1 tool step and answers with a source URL

Quota refusals are BLOCKED, not FAIL: the Space is healthy, the caller's ZeroGPU
window is empty. Exit codes: 0 all PASS, 1 at least one FAIL, 2 nothing ran.

Usage:
  python3 proofrun.py
  python3 proofrun.py --only basic_chat,agent_research
  python3 proofrun.py --json-out /tmp/proof.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from checks import check_basic_chat, check_code_fix, check_error_path, check_long_generation
from checks_agent import check_agent_research

CHECKS = {
    "basic_chat": check_basic_chat,
    "error_path": check_error_path,
    "code_fix": check_code_fix,
    "long_generation": check_long_generation,
    "agent_research": check_agent_research,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Proof-run the Beexly/hermes-inkling API end to end")
    parser.add_argument("--only", help="comma-separated subset of: " + ", ".join(CHECKS))
    parser.add_argument("--json-out", default="proof_run.json")
    args = parser.parse_args(argv)

    names = [n.strip() for n in args.only.split(",") if n.strip()] if args.only else list(CHECKS)
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        print(f"unknown checks: {unknown}", file=sys.stderr)
        return 64

    print(f"proof run {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", flush=True)
    results: dict = {}
    for name in names:
        print(f"-> {name}", flush=True)
        results[name] = CHECKS[name]()

    statuses = [r["status"] for r in results.values()]
    summary = {
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checks": results,
        "summary": {
            "PASS": statuses.count("PASS"),
            "FAIL": statuses.count("FAIL"),
            "BLOCKED": statuses.count("BLOCKED"),
            "ran": len(names),
        },
    }
    out = Path(args.json_out)
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(
        "\nsummary: "
        f"{summary['summary']['PASS']} pass, "
        f"{summary['summary']['FAIL']} fail, "
        f"{summary['summary']['BLOCKED']} blocked -> {out}"
    )
    if summary["summary"]["FAIL"]:
        return 1
    if summary["summary"]["PASS"] == 0:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
