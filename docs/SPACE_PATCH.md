# Optional Space patch: stop /chat from showing thinking as the answer

APPLIED to the Space as commit 02252514 (+13/-3 lines, rebuild about 3 minutes, verified live).
To revert, re-upload the original `app.py` from commit 3c07ded2:
`hf_hub_download('Beexly/hermes-inkling','app.py',repo_type='space',revision='3c07ded2')` then
`upload_file(..., path_in_repo='app.py', repo_type='space')`.

Cause: in `chat()` the answer only parses once `<|end_message|>` arrives. Until then
`parse_completion` falls back to the raw text with markers stripped, which is the
model's thinking. The final yield then replaces it with the clean answer.

Fix: yield only the (possibly still-open) `<|content_text|>` block while streaming.

Add near `parse_completion`:

```python
def partial_text(raw):
    """Text of completed AND still-open <|content_text|> blocks (for live streaming)."""
    raw = raw.split("<|content_model_end_sampling|>")[0]
    parts = [m.group(1) for m in re.finditer(
        r"<\|content_text\|>(.*?)(?:<\|end_message\|>|\Z)", raw, re.S)]
    return "\n".join(t.strip() for t in parts).strip()
```

In `chat()`, inside the streaming loop, replace

```python
        if tool_calls:
            shown = _format_tool_calls(tool_calls)
        elif text:
            shown = text
        else:
            shown = "…"
```

with

```python
        if tool_calls:
            shown = _format_tool_calls(tool_calls)
        else:
            shown = partial_text(raw_acc) or "…"
```

Leave the final `yield text or "(empty response)"` as is. The shim already ignores `…`.
`partial_text` was checked against thinking-only, open-text and closed-text inputs.
