# Using Inkling as Hermes' model (local shim)

This makes the Beexly/hermes-inkling Space the model behind Hermes: Hermes keeps
its tools, permissions and approvals; the shim only translates Hermes'
OpenAI-compatible `/v1/chat/completions` requests into the Space's `/chat` calls,
and turns Inkling's replies back into OpenAI messages — including tool calls.
Inkling can therefore ask Hermes to run any tool Hermes exposes (terminal, browser,
files...), subject to Hermes' normal approval settings.

## 1. Install

```powershell
py -m pip install --upgrade "git+https://github.com/Beexly/hermes-inkling.git"
```

## 2. Run the shim (keep this window open)

```powershell
hermes-inkling-shim --port 8137
```

Health check: http://127.0.0.1:8137/health — should return `{"ok":true,...}`.
It binds to localhost only; do not expose it.

## 3. Register it with Hermes

Use `hermes config set` (never hand-edit `config.yaml`):

```powershell
hermes config set providers.inkling '{"name":"inkling","base_url":"http://127.0.0.1:8137/v1","api_key":"inkling","api_mode":"chat_completions","models":{"inkling":{}}}'
hermes config set 'model_aliases.inkling' '{"model":"inkling","provider":"inkling","base_url":"http://127.0.0.1:8137/v1","api_key":"inkling"}'
```

`model_aliases.*` may print "not a recognized config key" — that notice is
expected; the value is still written. Verify with `hermes config get
model.default` (should be unchanged) and `hermes config get providers.inkling`.

## 4. Use it

```powershell
hermes chat -q "reply exactly ok" -m inkling
```

In a session: `/model inkling`. Once it works reliably, make it your default with
`hermes model` (or your version's equivalent) — the docs at
https://hermes-agent.nousresearch.com/docs/integrations/providers cover the
custom-provider map and aliases.

## 5. What a turn does, and the limits

- Hermes sends the conversation; the shim renders it and calls the Space's
  `/chat`; Inkling replies with plain text or ONE strict-JSON tool call; the shim
  returns that as an OpenAI tool message, Hermes executes the tool with its own
  permissions, and posts the result back as a `tool` message; the shim feeds it
  into the next call. Up to 8 rounds per request.
- Replies stream: the Space's /chat yields cumulative snapshots and the shim
  forwards only each new suffix as an SSE delta (see "Streaming, budgets and
  quota" below). Each round re-sends the transcript, but the shim budgets it.
- Tool reliability depends on Inkling emitting valid JSON. If it doesn't, you get
  plain text and Hermes answers from that — no crash.
- The Space's ZeroGPU quota applies to every call. A refusal comes back as text
  starting `[hermes-inkling]`.
- The shim is a translation layer, not a model runner: it cannot add abilities
  Hermes doesn't have, and it cannot approve anything. Permissions, approvals and
  tool sets remain Hermes'.

## Troubleshooting

- `Connection refused` from Hermes → the shim isn't running, or you changed ports.
- `404` on `/v1/models` → you pointed at `/` instead of `/v1`.
- Replies that ignore tools → try `--reasoning`/lower token limits on the Space,
  or a shorter task; the model is asked for one JSON object and small prompts
  comply more reliably than long ones.

## Streaming, budgets and quota

Start with `start-shim.cmd` (or `py -m shim --port 8137`). The startup line shows
the default reasoning effort. Every request logs one `prompt:` line (system and
history sizes before -> after) and one `iter_chat:` line (chunks, first-chunk
latency, total).

GPU time on the Space is metered (ZeroGPU: roughly 25 GPU-minutes a day on Pro),
and prefill cost grows with prompt size, so the shim budgets what it sends:

| Env var | Default | What it caps |
|---|---|---|
| INKLING_SYSTEM_CHARS | 6000 | Hermes' system prompt (skills index is dropped first) |
| INKLING_HISTORY_CHARS | 24000 | conversation turns, oldest dropped first |
| INKLING_TOOL_RESULT_CHARS | 3000 | each tool result (head + tail kept) |
| INKLING_TOOL_DESC_CHARS / INKLING_TOOLS_CHARS | 160 / 3500 | tool listing |
| INKLING_EFFORT | minimal | none, minimal, low, medium, high (run `bench_effort.py` to choose) |
| INKLING_READY_TIMEOUT | 45 | seconds to wait for a paused/starting Space before failing fast |
| INKLING_MAX_ATTEMPTS | 2 | retries on an empty answer (each costs GPU seconds) |
| INKLING_DAILY_GPU_MIN | 10 | Inkling GPU-minutes per day (0 = never). Unused days bank up to 3 days. Ledger: `~/.hermes-inkling/gpu_ledger.json` |
| INKLING_LONG_CHARS | 100000 | conversations longer than this go straight to the free 1M-context models |
| INKLING_FALLBACK_MODEL | nemotron-3.5-lightning, nemotron-3-ultra-550b, particle-1, gemma-4-31b (all `:free`) | comma list, tried in order |
| INKLING_CONTEXT | 262144 | context length advertised on /v1/models (Hermes rejects anything under 64K; floor enforced) |

Failures (quota exhausted, Space paused) come back as a normal assistant message
starting `[hermes-inkling]`, not an SSE error, so clients do not retry-storm.
Hermes sends `reasoning_effort` (often `high`) on every call; the shim ignores it and
uses INKLING_EFFORT, because thinking tokens are GPU seconds. Set
INKLING_CLIENT_EFFORT=1 to let the request override it.

Known limit: while the model is thinking, the Space's /chat shows the thinking
text as if it were the answer, then replaces it with the clean answer at the end.
The shim never sends the clean answer twice, but thinking text can still appear in
the stream. The permanent fix is on the Space side: see `docs/SPACE_PATCH.md`.
Offline tests: `py -m unittest -v test_shim`.

## Free-first fallback

Order of use: Inkling while the daily GPU budget lasts, then a free OpenRouter model.
The fallback also kicks in when ZeroGPU quota is exhausted, the Space is paused, or
Inkling produced no answer, but never after Inkling has already started answering
(a half-answer is not replayed). The original, untrimmed request is forwarded, and
the reply starts with one line saying who answered and why. The OpenRouter key is
read from `OPENROUTER_API_KEY` or Hermes' own `.env`; it is never logged.
`/health` shows `gpu_seconds_today`, `gpu_budget_seconds` and the active fallback.

Measured on the live Space (single samples, count-to-8 prompt): `none` 31.6 s total,
`minimal` 16.9 s. The model thinks at every setting, so `minimal` is the default.

## Cost model (measured on the live Space, minimal effort)

- 20-line reply, tiny prompt: 44 s of GPU.
- Heavy turn, about 24K chars (~6K tokens) of context: 57 s, about $0.10 beyond the
  free ZeroGPU allowance. 1M tokens all on Inkling would be ~170 such turns (~$16).
- So the default 10 min/day (banked to 30) buys ~10 to 30 heavy turns on a busy day;
  everything else, and anything over INKLING_LONG_CHARS, runs free on 1M-context models.
- Inkling cannot take 1M tokens on this Space: ZeroGPU caps a call at 360 s, and prefill
  runs at a few hundred tokens/s, so ~100K tokens per call is the ceiling.
- `/health` shows the remaining balance.

## Space patch

Applied to the Space as commit 02252514 (see docs/SPACE_PATCH.md). Live check: the
reply for "count to 20" is exactly the 20 lines, with no thinking text.
