# Request fidelity: what Inspect AI sends vs what run_evals.py sends

Read from the installed source of inspect-ai 0.3.297 (`inspect_ai/model/_providers/anthropic.py`,
`_claude.py`). The body fields `model`, `max_tokens`, `thinking` and `output_config`, and the effort
beta, were confirmed offline by calling the provider's own `completion_config()` with a dummy key (no
network). The binding beta, the system and `tools` shapes, and `cache_control` come from reading the
source; the Task 7 canaries check them on real requests. Result: **no SDK fallback is needed**, so the port has none: every call goes through Inspect's model API.

| Field | run_evals.py | Inspect port | Same? |
|---|---|---|---|
| Santa model, max_tokens | `claude-haiku-5-5`, 400 | same | yes |
| Santa thinking | `{"type": "disabled"}` | `reasoning_effort="none"` → `{"type": "disabled"}` (`_claude.py` `resolve_thinking`; Haiku 5.5 is `AdaptiveOnly(Off("disabled", "high"))`) | yes |
| Santa effort | `output_config.effort: low` | `effort="low"` → `output_config.effort: low` (`anthropic.py` `completion_config`) | yes, plus a beta header (below) |
| Judge model, max_tokens | `claude-sonnet-5-5`, 1000 | same | yes |
| Judge thinking | `{"type": "between_tools"}` | `reasoning_effort="none"` → `{"type": "between_tools"}` (Sonnet 5.5 is `AdaptiveOnly(Off("between_tools", "high"))`) | yes |
| Prompt caching | none | Inspect caches by default; `cache_prompt=False` turns it off (`anthropic.py`, `cache_prompt` checks), so no `cache_control` is added | yes, once set |
| Beta headers | none | `effort-2025-11-24` whenever `effort` is set; `thinking-binding-controls-2026-08-01` on every 5.5 request (thinking-block binding, which only matters when thinking blocks are replayed, and none are here) | **no**: extra headers, no change to the body |
| Retries | SDK `max_retries=0`; `run_evals.create()` tries 3 times and counts each attempt | Inspect's own retry loop (`max_retries=2`). The SDK client under Inspect retries twice by itself by default, so the port passes model arg `max_retries=0` (`common.MODEL_ARGS`) to leave one retry layer | equivalent attempts (3), different counting |
| Timeout | SDK `timeout=60` per request | `attempt_timeout=60` (per attempt; `timeout` would be the whole call including retries) | yes |
| Refusal | `stop_reason == "refusal"` | mapped to `content_filter` (`message_stop_reason`); `common.reply_text` maps it back | yes, via the adapter |
| Reply text | text blocks joined with `""` | `output.completion` would join with newlines; `common.reply_text` joins text parts with `""` | yes, via the adapter |
| Inspect `max_retries` default | — | unlimited if unset; the port always sets 2 | — |
| System prompt shape | a string | a list with one text block holding the same text (`anthropic.py` ~2205) | same text, different JSON shape |
| `tools` | omitted | `tools: []` always set (`anthropic.py` ~1056) | extra empty field |
| Empty Santa reply in history | an empty assistant string (`speakable("*chuckles*")` is `""`); the API most likely rejects it, so the trial errors | Inspect's serializer sends `"(no content)"` instead (`anthropic.py` ~3714, `NO_CONTENT`), so the call goes on | **no**: rare; the port keeps going where the baseline fails |
| Failed request | raises | some HTTP errors come back as an output with `error` and stand-in text (`anthropic.py` ~2061–2099); `common.reply_text` raises on `error` | yes, via the adapter |

Other facts the plan relies on:

- Each Inspect-level attempt writes its own `ModelEvent` (`_model.py` ~2183). `ModelEvent.retries` counts only
  SDK-level retries, which the port turns off (`MODEL_ARGS = {"max_retries": 0}`), so `compare.attempts()` counts events as attempts and derives logical calls from played turns
  and judge verdicts. `request_ids` is filled on real calls (Task 7 canaries).
- `ModelUsage` has `input_tokens`, `output_tokens`, `input_tokens_cache_read`, `input_tokens_cache_write`.
- `EvalLog.stats.model_usage` is keyed by the provider-qualified name (`anthropic/claude-haiku-5-5`,
  `anthropic/claude-sonnet-5-5`; `_model.py` ~4395), so cost lookups strip the `provider/` prefix.
- `@metric(scores="unreduced")` gives a metric one score per sample per epoch (used by `pooled()`).

Counts against Inspect in the write-up: the two extra beta headers cannot be turned off from
`GenerateConfig`; prompt caching and unlimited retries are on by default and must be turned off by
hand; the system prompt and an empty `tools` list are sent in a different JSON shape; refusals,
failed requests and multi-block replies need an adapter to read the way the Anthropic API reports them.
