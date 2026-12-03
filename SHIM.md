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
- The stream opens immediately, but the reply text arrives as one block when
  the model returns (this shim does not forward partial tokens yet), so long
  generations look idle for the duration. Each round also re-sends the full
  transcript, so long sessions get slower and larger.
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
