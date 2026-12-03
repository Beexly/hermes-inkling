# hermes-inkling

Python client for the [Beexly/hermes-inkling](https://huggingface.co/spaces/Beexly/hermes-inkling)
Gradio Space — `Inkling-2-Mini`, exposed as two API endpoints:

| Endpoint | Purpose | Returns |
| --- | --- | --- |
| `/chat` | One chat turn | `str` (the JSON-decoded "Response" value) |
| `/agent_run` | Autonomous worker (web_search / web_fetch / current_datetime until it answers or hits the step budget) | `(final_answer: str, tool_trace_json: str)` |

Both were verified live against the Space at commit `3c07ded2` (FP8 expert packing fix).

## Install

```bash
pip install gradio_client
# or, from this directory (installs the `hermes-inkling` command too):
pip install -e .
```

## Python

```python
from inkling import chat, agent_run

print(chat("Hello!!", system_prompt="Be brief.", max_new_tokens=512))

run = agent_run("Summarize the latest release notes", max_steps=4, max_tokens=768)
print(run.final_answer)
print("tool steps:", run.steps)
print(run.tool_trace)  # parsed JSON: steps, stop_reason, usage
```

### `/chat` parameters

| Name | Type | Default | Notes |
| --- | --- | --- | --- |
| `message` | str (required) | — | User turn |
| `system_prompt` | str | `""` | Optional system prompt |
| `max_new_tokens` | float | `1024` | Slider range 128–2048; the client clamps to that range |
| `reasoning_effort` | `none` \| `minimal` \| `low` \| `medium` \| `high` | `"low"` | Validated locally |

Returns the value from the "Response" JSON component (any valid JSON; the model
returns a plain string in practice).

### `/agent_run` parameters

| Name | Type | Default | Notes |
| --- | --- | --- | --- |
| `task` | str (required) | — | What the worker should do |
| `max_steps` | int | `6` | Step budget (tool calls + final answer) |
| `max_tokens` | float | `768` | Per-step token cap |
| `reasoning_effort` | same enum | `"low"` | Validated locally |

Returns a tuple: `[0]` final answer text, `[1]` tool-trace JSON. The trace carries
`steps` (list, may be empty when no tool was needed), `stop_reason`
(`final_answer`, `loop_detected`, …) and `usage` (token counts). Use `max_steps=2`
for trivial tasks so a stray tool call doesn't burn the budget.

## CLI

```bash
hermes-inkling doctor                      # readiness + endpoints, no generation
hermes-inkling chat "Hello!!" --json
hermes-inkling agent "What is 2+2?" --max-steps 3 --json
hermes-inkling chat - < prompt.txt         # read the prompt from stdin
```

Output is the raw text by default, or a JSON envelope with `--json`:

```json
{"ok": true, "space": "Beexly/hermes-inkling", "output": "..."}
```

`--json` exits non-zero and reports `{"ok": false, "error": ...}` on failure, so
it is safe to call from scripts and agent loops.

## Operational notes

- **Cold start.** ZeroGPU Spaces take ~3 min to start. The CLI waits on
  `/gradio_api/info` first; calling `chat()` during startup can surface as a
  bare `RuntimeError` from `gradio_client` rather than a useful error.
- **ZeroGPU quota.** Anonymous calls are rate-limited per IP ("exceeded your
  ZeroGPU runs limit"). That is a quota gate, not an app fault — retry later or
  use your own HF token (`token=` or `HF_TOKEN`) for private Spaces.
- **Quotas are shared.** `/agent_run` runs an autonomous loop; keep
  `max_steps` small for one-shot tasks and don't fan out parallel calls, the
  worker is a single GPU slot.
- Do not send credentials or other secrets as the task/system prompt — this is a
  remote inference endpoint.

## Files

- `inkling.py` — library (`chat`, `agent_run`, `AgentRun`, `doctor`)
- `cli.py` — `hermes-inkling` command (installs over `inkling.py`)
- `demo.py` — smoke test of both endpoints, writes `results.json`
