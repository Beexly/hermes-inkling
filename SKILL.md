---
name: hermes-inkling
description: "Use hermes-inkling for /chat and /agent_run Space calls."
version: 0.1.0
author: Beexly session
license: MIT
platforms: [linux]
metadata:
  hermes:
    tags: [hermes-inkling, gradio, inference-client, zerogpu, agent-run]
---

# hermes-inkling

Client for the public Gradio Space `Beexly/hermes-inkling` (Inkling-2-Mini).

Two endpoints:

| Endpoint | Does | Returns |
| --- | --- | --- |
| `/chat` | One chat turn | the "Response" value (string in practice) |
| `/agent_run` | Autonomous worker: `web_search`, `web_fetch`, `current_datetime`, until final answer or step budget | `(final_answer, tool_trace_json)` — trace has `steps`, `stop_reason`, `usage` |

## When to Use

Any turn that needs the Space's chat model, or an autonomous worker with web
search/fetch, or the user mentions hermes-inkling/Inkling. Skip it for local work.

## Availability

- Console command `hermes-inkling` on PATH (`/usr/local/bin/hermes-inkling`).
- Python: `from inkling import chat, agent_run, AgentRun, doctor, InklingError`.
- Package dir: `/opt/data/hermes-inkling` (`pip install .` to reinstall the command).
- Space is public; add `token=` or `HF_TOKEN` if it is ever private or quota-limited.

## CLI

```bash
hermes-inkling doctor                                   # readiness + endpoints, no generation
hermes-inkling chat "Hello!!" --tokens 512 --reasoning low --json
hermes-inkling agent "Summarize X" --max-steps 3 --max-tokens 512 --json
hermes-inkling chat - < prompt.txt                       # prompt on stdin
```

`--json` prints one JSON object and nothing else on stdout:

- success: `{"ok": true, "space": ..., "output": ...}` or `{"ok": true, ..., "final_answer": ..., "steps": N, "tool_trace": ...}`
- failure: `{"ok": false, "error": "..."}`, exit code 1

Exit code and `ok` are authoritative — the raw text is not.

## Python

```python
from inkling import chat, agent_run, InklingError

print(chat("Hello!!", system_prompt="Be brief.", max_new_tokens=512))

try:
    run = agent_run("What is 2+2?", max_steps=2, max_tokens=256)
except InklingError as e:          # quota refusal arrives inside the payload, not as a transport error
    print("worker refused:", e)
else:
    print(run.final_answer, run.steps, run.tool_trace.get("stop_reason"))
```

`chat` clamps `max_new_tokens` to 128–2048 and rejects bad `reasoning_effort`
values locally. `agent_run` accepts `max_steps` >= 1.

## Rules of thumb

- Cold start is ~3 min on ZeroGPU; `wait_ready()` / the CLI handle it. A bare
  `Client()` call during startup can surface as a bare `RuntimeError`.
- ZeroGPU quota is a rolling window per caller and is easy to exhaust. When a
  call fails with "ZeroGPU quota exhausted", that is a quota gate, not an app
  bug: back off, retry later, or use a token with quota. Do not retry in a tight
  loop — it burns the window.
- `hermes-inkling doctor` only proves `/gradio_api/info` answers; it does not
  prove inference quota is available.
- `/agent_run` is one GPU slot: do not fan out parallel calls. Keep `max_steps`
  at 2–3 for one-shot tasks so a stray tool call does not burn the budget.
- `steps == 0` plus a quota sentence in the answer means the worker refused —
  treat it as failure, never as an answer.
- Do not send credentials or other secrets as `message` / `task` / `system_prompt`;
  this is a remote inference endpoint.
- `reasoning_effort` ∈ {none, minimal, low, medium, high}; default `low`.

## Verification record

2026-12-03, Space sha `3c07ded2` (FP8 expert packing):

- `/chat` — live calls returned model text (`hello-from-inkling`, `cli-chat-ok`).
- `/agent_run` — live call returned `('agent-ok', trace with steps [], stop_reason
  final_answer, usage {...})` before the anonymous quota window filled.
- After the quota gate engaged, both endpoints returned a plain-language
  ZeroGPU quota refusal; the CLI maps that to `{"ok": false, ...}` + exit 1
  (previously it would have looked like a successful answer).

Positive `/agent_run` proof is pending the next quota window (the Space's own
proof run is scheduled for 23:20 CT). Details in
`/opt/data/hermes-inkling/results.json`.

## Installing on another machine / another Hermes CLI agent

```bash
cd hermes-inkling && pip install .
hermes-inkling doctor
```

Then copy this skill into that agent's skills dir, e.g.
`~/.hermes/skills/software-development/hermes-inkling/SKILL.md`. If the CLI agent
runs in this same container, only `pip install .` is needed.
