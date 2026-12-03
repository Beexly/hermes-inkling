# Status — hermes-inkling client (2026-12-03 ~21:40Z)

Space under test: `Beexly/hermes-inkling` @ `3c07ded2` (FP8 expert packing).

## Done

- Client package + `hermes-inkling` CLI on PATH (`chat`, `agent`, `doctor`,
  `--json`, stdin, real exit codes).
- Python API: `chat`, `agent_run` (`AgentRun.final_answer/.steps/.tool_trace`),
  `doctor`, `InklingError`.
- Cold-start handling (~3 min ZeroGPU): waits on `/gradio_api/info` before the
  first call; token clamp 128–2048; local `reasoning_effort` validation;
  gradio banner suppressed so `--json` stays parseable.
- `proofrun.py` — five checks matching the doc's proof list (basic chat, error
  path, code fix with asserts, 1024-token generation, agent research with
  >=1 tool step). Quota refusals report `BLOCKED`, not `FAIL`.
- Skill `hermes-inkling` registered for this agent.
- `results.json` — verified calls and the quota behaviour.

## Verified live (sha 3c07ded2)

- `/chat` returns model text (`cli-chat-ok`), plain and through the CLI JSON.
- `/agent_run` returns `(answer, trace)` with `steps`, `stop_reason`, `usage`.
- Friendly-error path confirmed: quota refusal is a readable sentence, not a
  bare `Error`.

## Blocked

Anonymous ZeroGPU quota exhausted (rolling window; the pass notes a ~23:06 CT
reset). As of 21:37Z the harness ran: **1 PASS (local validation), 4 BLOCKED** —
see `proof_run.json`. No production check failed.

## In flight

None — waiting on the quota window. No background job is running.

## Next

1. After the reset: `cd /opt/data/hermes-inkling && python3 proofrun.py`
2. Positive `/agent_run` through the installed CLI is still unverified (the
   earlier positive was the raw `gradio_client` call before the gate filled).
3. Long-generation timing vs the app's 360 s estimator needs the 1024-token case.
