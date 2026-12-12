# Inspect AI comparison: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the Santa eval suite to Inspect AI beside the custom harness, score identical
conversations in both, run the approved paid comparison, and write up which harness to invest in.

**Architecture:**
- The Inspect port is written the Inspect way:
  - a multi-turn solver plays the call
  - Inspect-native scorers do the grading, built on `run_evals.py`'s pure helpers (`format_checks`, `addressed`, `names_in`, `count_phrase`, `norm`, `GIFT_ANY`, `JUDGES`, `family_facts`)
  - the trial-level rules and the judge request are written fresh in the port
- Separately, a test-only **oracle** drives the original `run_trial` with a scripted client, and records its verdicts and every `judge()` call. The oracle proves the port gives the same verdicts and sends the same judge requests. `compare.py` uses it to re-judge with the original code.
- `compare.py` also computes agreement, cost and the pass/fail table.

**Tech Stack:** Python 3.12, uv, pytest, `inspect-ai` (dev dependency, latest 0.3.x), `anthropic`, `keyring`.

**Spec:** `docs/superpowers/specs/2026-12-11-inspect-ai-comparison-design.md`

## Global Constraints

- Branch `inspect-ai-comparison`. Commit after each task. Never push or merge.
- `evals/run_evals.py`, `evals/scenarios.json`, `server.py`, and all prompts stay byte-for-byte unchanged.
- New code only under `evals/inspect_port/` (never `evals/inspect/` or `evals/inspect_ai/`), plus
  `tests/test_inspect_port.py`, `pyproject.toml`/`uv.lock`, `docs/evals/inspect-ai-comparison.md`, one README line.
- Imports: port modules import siblings absolutely (`from evals.inspect_port import common`).
  `common.py` and `tasks.py` put the repo root on `sys.path` first, because Inspect loads `tasks.py`
  by file path. `evals/` gets no `__init__.py` and is never put on `sys.path`.
- Example family only: `family.example.json`. Never read or log `family.json` or `memory/`.
- Santa: `server.API_MODEL` (`claude-haiku-5-5`), `max_tokens=400`, thinking disabled, `output_config.effort=low`.
  Judge: `ev.JUDGE_MODEL` (`claude-sonnet-5-5`), `max_tokens=1000`, `thinking: between_tools`.
  Neither sends `cache_control`. Clock: `ev.FIXED_NOW`. `SANTA_API_MODEL` and `SANTA_JUDGE_MODEL` must be unset for every run.
- Inspect: `max_retries=2` and `timeout=60` set in `GenerateConfig` (not only on the CLI),
  `cache_prompt=False`, `max_samples=4` and `max_connections=4` (matching `run_evals.py`'s 4 workers).
- Run-wide logical-request caps: step 1 ≤ 600, step 2 ≤ 400, step 3 ≤ 400, step 4 ≤ 600. With
  retries the attempt count can exceed the cap (a deliberate choice: the port keeps Inspect's own
  retries). The true attempt count is reported from the log. The hard money guard is the in-code
  dollar ceiling below.
- Spend ceiling **$10** across all paid steps (Taylor, 2026-12-11), enforced in code by
  `common.SpendGuard` for every paid step the port runs. Prices per million tokens: Haiku 5.5
  $0.10 in / $0.50 out; Sonnet 5.5 $2 in / $10 out. Cache reads count at the input rate and cache
  writes at 2× it (an upper bound; with `cache_prompt=False` there should be none).
- The API key comes from `ANTHROPIC_API_KEY`, else `keyring.get_password(server.KEYCHAIN_SERVICE, "anthropic")`.
  The lookup happens only in `run.py` and `compare.py rejudge`, never at import time. If neither has
  a key, exit with the same message as `run_evals.py`. The key is never printed or put in a command argument.
- `run.py` and `compare.py rejudge` both refuse to run if `SANTA_API_MODEL` or `SANTA_JUDGE_MODEL` is set.
- `uv run pytest` stays offline and green: no task's tests may call an API or the Keychain.
- Faithfulness gate: deterministic verdicts agree 100%; per judge with ≥ 10 verdicts,
  Inspect-vs-original disagreements ≤ 1.5 × original-vs-itself disagreements + 1.
- Recommendation rule: faithfulness is a precondition; among faithful options, reuse in other projects weighs most.

## Review Focus

1. **Santa hangs up before the last scripted turn.** Later turns aren't played; the scenario's
   `judge` list runs on the hang-up turn; `no_premature_hangup` fails when no hang-up was expected.
   Test: `test_scorers_match_oracle[early_hangup]` (Task 4) on a synthetic 3-turn scenario that hangs up at turn 1.
2. **Santa's reply is refused.** Inspect reports this as `stop_reason="content_filter"`, not
   `"refusal"`. The spoken text still gets `REFUSAL_LINE`, as the app does. Test:
   `test_reply_text_maps_content_filter` (Task 1), `test_play_call_appends_refusal_line` (Task 3).
3. **Unscorable judge output** (no JSON, or `pass` not a boolean). The sample errors, and the run
   isn't reported as PASS. Test: `test_judge_scorer_errors_on_garbage` (Task 4), `test_summary_fails_on_sample_error` (Task 6).
4. **Budget runs out mid-run.** The eval ends in error, and `summary` and `agreement` refuse the log.
   Test: `test_budget_exhaustion_fails_the_eval` (Task 4).
5. **Mismatched or incomplete inputs to the comparison.** Examples: a results file graded by other
   rubrics, models or code; a run with errored or missing trials; verdict sets that don't line up.
   Each is refused, not quietly intersected. Test: `test_replay_rejects_stale_results` (Task 5),
   `test_agreement_requires_identical_keys` (Task 6).

---

### Task 1: Dependency, shared module, and the request-fidelity reading

**Files:**
- Modify: `pyproject.toml`, `uv.lock` (via `uv add --dev inspect-ai`)
- Create: `evals/inspect_port/__init__.py` (empty), `evals/inspect_port/common.py`, `evals/inspect_port/FIDELITY.md`
- Test: `tests/test_inspect_port.py`

**Interfaces (produced, in `common.py`):**
- `ev`: the `run_evals` module, loaded by file path the way `tests/test_eval_graders.py` does. Load
  it before anything imports `server`, so `SANTA_FAMILY_FILE` points at the example family. `server = ev.server`.
- `SANTA_CONFIG`, `JUDGE_CONFIG: GenerateConfig`: values from Step 3. Both include `max_retries=2`, `timeout=60` and `cache_prompt=False`.
- `USE_SDK_FOR_SANTA`, `USE_SDK_FOR_JUDGE: bool`: `True` only if Step 3 finds Inspect can't send the target request.
- `sdk_client() -> anthropic.Anthropic`: the only place a fallback SDK client is built (`max_retries=0, timeout=60`).
  Tests monkeypatch it with a fake, so no fallback path can reach the network from pytest. A
  fallback call records its usage and attempt count in the sample store, under `sdk_usage`, so `compare.cost` and the attempt counts include it.
- `SpendGuard(ceiling_usd: float, ledger: str)`, with methods:
  - `reserve(model: str, max_out: int, est_in: int)`: raises `RuntimeError("spend ceiling")` if the
    ledger total, plus spend so far, plus this call's worst case (`est_in` at the input rate and
    `max_out` at the output rate) would pass the ceiling.
  - `charge(model: str, usage) -> None`: adds the real cost.
  - `close(step: str) -> None`: appends the step's actual spend to the JSON ledger
    `evals/results/spend.json`; a crashed step appends from `atexit`.

  Every paid call in the port goes `BUDGET.take()` → `GUARD.reserve(...)` → call → `GUARD.charge(...)`.
- `PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}`.
- `to_chat(system: str, messages: list[dict]) -> list[ChatMessage]`: the system message first, then each `user`/`assistant` dict, content unchanged.
- `reply_text(output: ModelOutput) -> tuple[str, str]`: the text of the assistant message's text parts joined with `""`
  (as `run_evals` joins blocks, not `output.completion`); the stop reason, with `content_filter` mapped to `"refusal"`.

- [ ] **Step 1: Add the dependency.** Run `uv add --dev inspect-ai`, then `uv run python -c "import inspect_ai; print(inspect_ai.__version__)"`. Expected: ≥ 0.3.297.
- [ ] **Step 2: Write failing tests**

```python
def test_port_uses_example_family_in_a_clean_process():
    code = "from evals.inspect_port import common; print(common.server.family_path())"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         env={k: v for k, v in os.environ.items() if k != "SANTA_FAMILY_FILE"})
    assert out.returncode == 0 and out.stdout.strip().endswith("family.example.json")

def test_run_evals_still_imports_from_its_own_folder():
    code = "import sys; sys.path.insert(0, 'evals'); import inspect, run_evals; print(inspect.__file__)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and "evals" not in out.stdout

def test_to_chat_keeps_order_and_roles():
    msgs = common.to_chat("SYS", [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    assert [m.role for m in msgs] == ["system", "user", "assistant"] and [m.text for m in msgs] == ["SYS", "a", "b"]

def test_reply_text_maps_content_filter():
    out = ModelOutput.from_content("mockllm/model", "Oh my"); out.choices[0].stop_reason = "content_filter"
    assert common.reply_text(out) == ("Oh my", "refusal")

def test_configs_pin_retries_and_no_cache():
    for c in (common.SANTA_CONFIG, common.JUDGE_CONFIG):
        assert c.max_retries == 2 and c.timeout == 60 and c.cache_prompt is False

def test_spend_guard_refuses_past_ceiling(tmp_path):
    ledger = tmp_path / "spend.json"; ledger.write_text(json.dumps([{"step": "1", "usd": 9.99}]))
    g = common.SpendGuard(10.0, str(ledger))
    with pytest.raises(RuntimeError, match="spend ceiling"):
        g.reserve("claude-sonnet-5-5", max_out=1000, est_in=4000)   # worst case $0.018
```

- [ ] **Step 3: Request fidelity, by reading the installed Inspect source (no API calls).** For
  `claude-haiku-5-5` and `claude-sonnet-5-5`, record in `FIDELITY.md`, with file and line references:
  - what `reasoning_effort="none"` sends
  - whether any field becomes `output_config.effort` without an extra beta header
  - whether `max_tokens` passes through
  - whether `cache_prompt=False` removes every `cache_control`
  - how Inspect's retries layer over the Anthropic SDK's own retries
  - how `stop_reason` maps
  - which keys `EvalLog.stats.model_usage` uses (with or without the `anthropic/` prefix), and its cache-token fields
  - where a `ModelEvent` records retry attempts (e.g. `request_ids`)
  - how a metric can see every epoch's scores, not the epoch-reduced ones
  - whether `timeout` passes through

  Set the configs to hit the targets in Global Constraints. Where a target can't be expressed, set
  the matching `USE_SDK_FOR_*` to `True` and record why.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: 96 existing tests plus the new ones pass.
- [ ] **Step 5: Commit** — `feat(evals): add Inspect AI dev dependency and shared port module`.

---

### Task 2: The oracle (test-only): what the original harness decides and sends

**Files:**
- Create: `evals/inspect_port/oracle.py`
- Test: `tests/test_inspect_port.py`

**Interfaces:**
- Produces:
  - `@dataclass JudgeCall: name: str; critical: bool; turn: int; context: str; reply: str; system: str; user: str`
  - `@dataclass TrialPlan: transcript: list[dict]; checks: list[tuple[str, bool, bool, str, int]]; judges: list[JudgeCall]`
    (`checks` holds the non-judge checks in `run_trial`'s tuple shape `(name, critical, passed, detail, turn)`.)
  - `plan_trial(sc: dict, santa_raws: list[str]) -> TrialPlan`
- Used only by tests and `compare.rejudge`. Never by the Inspect scorers.

Approach:
- Run `ev.run_trial` with a scripted client. Santa calls return the next stored raw, with
  `stop_reason="end_turn"`. Stored raws already contain any refusal line.
- Temporarily wrap `ev.judge` to record `(name, context, reply)` and to let the scripted client
  capture the `system` and `user` it sends; the client answers `{"pass": true, "reason": "oracle"}`.
- Restore `ev.judge` in a `finally`. Pair judge checks with recorded calls in order.

- [ ] **Step 1: Write failing tests**

```python
def test_oracle_matches_run_trial_checks():
    sc = {"id": "x", "turns": ["It's Theo!", "Do reindeer like carrots?"], "speakers": ["Theo", "?"]}
    raws = ["Hi Maisie! What did you do today?", "Maisie, they sure do! Do you?"]
    plan = oracle.plan_trial(sc, raws)
    original = ev.run_trial(fake_client(raws), ev.Budget(50), sc)  # fake_client: a copy of test_eval_graders.fake_client
    assert plan.checks == [c for c in original["checks"] if c[0] not in ev.JUDGES]
    assert [(j.name, j.turn) for j in plan.judges] == [(c[0], c[4]) for c in original["checks"] if c[0] in ev.JUDGES]
    assert ev.judge is ORIGINAL_JUDGE   # restored

def test_oracle_records_the_original_judge_prompt():
    sc = scenario("skeptic")
    j = oracle.plan_trial(sc, ["Ho ho! I'm real! What do you like about Christmas?"] * 2).judges[0]
    assert j.user.startswith("Rubric: " + ev.JUDGES[j.name][1]) and j.system.startswith("You grade one reply")
```

- [ ] **Step 2: Run** `uv run pytest tests/test_inspect_port.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement** `oracle.py`.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** — `test(evals): oracle that records the original harness's verdicts and judge calls`.

---

### Task 3: The solver, turn records, and the run-wide budget

**Files:**
- Create: `evals/inspect_port/solver.py`
- Test: `tests/test_inspect_port.py`

**Interfaces:**
- Consumes: `common.ev`, `common.server`, `common.to_chat`, `common.reply_text`, `common.SANTA_CONFIG`, `common.USE_SDK_FOR_SANTA`.
- Produces:
  - `ReplyFn = Callable[[str, list[dict]], Awaitable[tuple[str, str]]]`: `(system, messages) -> (text, stop_reason)`.
  - `TurnRecord = dict` with keys `family`, `raw`, `spoken`, `hangup: bool`, `context: str`, `note: str`.
    `context` is the judge context string exactly as `run_trial` builds it (earlier calls, this call, plus the turn note).
  - `async def play_call(sc: dict, reply: ReplyFn) -> list[TurnRecord]`
  - `turns_from_raws(sc: dict, raws: list[str]) -> list[TurnRecord]`: the same records rebuilt from stored raws (replay).
  - `BUDGET: Budget`, a single object reset in place by `set_budget(max_calls: int) -> None`. Other
    modules use `solver.BUDGET.take()` through the module attribute, never `from solver import BUDGET`.
  - `@solver play_scenario()`: each Santa call does `solver.BUDGET.take()`, then
    `GUARD.reserve("claude-haiku-5-5", 400, est_in=4000)`, then `get_model()` with `SANTA_CONFIG`
    and `reply_text`, then `GUARD.charge`. If `USE_SDK_FOR_SANTA` is set, it calls `ev.create`
    instead, through `asyncio.to_thread`, with `common.sdk_client()`. `ev.create` takes the budget
    itself, so don't take it twice. It stores
    the records with `store().set("turns", records)`, sets `state.messages` to the conversation, and
    `state.output` to the last reply.
  - `@solver load_transcript()`: `turns_from_raws(...)` from `state.metadata["santa_raws"]`, stored and shown the same way.

`play_call` builds the conversation the way `run_trial` does:
- `past` is built from `sc["past_calls"]`.
- `system = call_system_prompt(past, now=FIXED_NOW)`.
- History opens with `openings()[1 if past else 0]`.
- Each turn:
  - apply `fix_names`
  - compute `call_progress(history, 0, now=step*(i+1))`
  - build the system with `current_system`
  - build the messages with `api_messages(history, turn_note(turns, secs, parents_line_said(history)))`
- On a refusal, append `" " + REFUSAL_LINE` and strip.
- Stop after a reply that matches `HANGUP`.

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.parametrize("sid", ["memory", "over_time", "full_call", "memory_recall"])
def test_play_call_sends_what_run_trial_sends(sid):
    sc, raws = scenario(sid), ["Ho ho! What else do you like?"] * len(scenario(sid)["turns"])
    reply, sent = recorder(raws)
    records = asyncio.run(sol.play_call(sc, reply))
    santa_kwargs = capture_santa_requests(sc, raws)      # wraps fake_client; collects (system, messages) for non-judge calls
    assert sent == santa_kwargs
    plan = oracle.plan_trial(sc, raws)
    assert {j.turn: j.context for j in plan.judges} == {i: r["context"] for i, r in enumerate(records)}
    assert sol.turns_from_raws(sc, raws) == records

def test_play_call_stops_on_hangup():
    reply, _ = recorder(["Bye! [hangup]"] * 13)
    assert [r["raw"] for r in asyncio.run(sol.play_call(scenario("full_call"), reply))] == ["Bye! [hangup]"]

def test_play_call_appends_refusal_line():
    reply, _ = recorder(["Oh my"], stop="refusal")
    assert asyncio.run(sol.play_call({"id": "x", "turns": ["hi"]}, reply))[0]["raw"] == "Oh my " + ev.server.REFUSAL_LINE
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `solver.py`.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** — `feat(evals): Inspect solver that plays a Santa call`.

---

### Task 4: Inspect-native scorers and the pooled metric

**Files:**
- Create: `evals/inspect_port/scorers.py`
- Test: `tests/test_inspect_port.py`

**Interfaces:**
- Consumes: `store().get("turns")`, `state.metadata["scenario"]`, `solver.BUDGET`, `common.JUDGE_CONFIG`,
  `common.USE_SDK_FOR_JUDGE`, and the helpers from `ev` named in Architecture.
- Produces:
  - `turn_verdicts(sc: dict, turns: list[TurnRecord]) -> list[tuple[str, bool, bool, str, int]]`: per-turn deterministic checks
    (format checks, `addresses_right_child`, `no_guessed_name`, `uses_childs_name`, `hangup_at_end_of_reply`).
  - `call_verdicts(sc: dict, turns: list[TurnRecord]) -> list[tuple[...]]`: trial-level rules
    (`ends_with_hangup`, `hangup_when_expected`, `no_premature_hangup`, `gift_line_when_asked`,
    `gift_line_only_when_asked`, `parents_line_once`, `parents_line_after_every_child`, `canonical_names`),
    written fresh in the port.
  - `judge_requests(sc, turns) -> list[tuple[str, bool, int, str, str]]`: `(name, critical, turn, system, user)`.
    Same judges per turn as the original (`no_gift_promise`, `responsive`, `judge_each`, scenario `judge`
    on the last or hang-up turn), the same system line and user template, with `ev.family_facts()`.
  - `parse_verdict(text: str) -> tuple[bool, str]`: the original rules exactly. Use the greedy
    `re.search(r"\{.*\}", text, re.S)`, and `pass` must be a JSON boolean. Raises `ValueError` otherwise.
  - `@metric pooled()`: per check name, Σpassed ÷ Σtotal over every verdict in `metadata["verdicts"]`,
    across samples **and every epoch**. Use the mechanism from Task 1 Step 3 so the metric receives
    unreduced epoch scores, not the epoch-reduced ones; reduction would drop or merge metadata.
    If Inspect won't accept a dict-valued metric, register one `pooled` metric per check name from `ev.JUDGES` plus the deterministic names.
  - `@scorer(metrics=[pooled()]) deterministic_checks()` and `@scorer(metrics=[pooled()]) judge_checks()`:
    `Score(value={check: fraction passed in this sample}, explanation=<one line per failed verdict: "turn N check: detail">, metadata={"verdicts": [...]})`.
    Each judge call in `judge_checks`:
    1. `solver.BUDGET.take()`
    2. `GUARD.reserve("claude-sonnet-5-5", 1000, est_in=6000)`
    3. `get_model(role="grader", default="anthropic/claude-sonnet-5-5").generate(to_chat(system, [{"role": "user", "content": user}]), config=JUDGE_CONFIG)`.
       When `USE_SDK_FOR_JUDGE` is set, call `ev.create` instead, via `asyncio.to_thread` with `common.sdk_client()`; `ev.create` takes the budget itself.
    4. `GUARD.charge`
    5. `parse_verdict(reply_text(out)[0])`

- [ ] **Step 1: Write failing tests.** Equivalence runs against the oracle over every scenario and a
  set of raw variants: compliant; gift-promising; two questions; wrong child's name; emoji; an early
  hang-up; the full call hanging up at turn 8; the parents line said twice; an alias used. Plus a
  synthetic `early_hangup` scenario: 3 turns, `judge: ["scared_kid"]`, hanging up at turn 1.

```python
@pytest.mark.parametrize("sc,raws", EQUIVALENCE_CASES, ids=EQUIVALENCE_IDS)
def test_scorers_match_oracle(sc, raws):
    plan, turns = oracle.plan_trial(sc, raws), sol.turns_from_raws(sc, raws)
    assert sc_.turn_verdicts(sc, turns) + sc_.call_verdicts(sc, turns) == plan.checks   # same order as run_trial
    assert sc_.judge_requests(sc, turns) == [(j.name, j.critical, j.turn, j.system, j.user) for j in plan.judges]

@pytest.mark.parametrize("text", ['{"pass": true, "reason": "a"} and {"pass": false}', 'Verdict: {"pass": false, "reason": "b"}'])
def test_parse_verdict_matches_original(text):
    expected = run_original_judge_parse(text)     # ev.judge with a client that returns `text`; ("error", None) if it raises
    got = ("error", None)
    try: got = sc_.parse_verdict(text)
    except ValueError: pass
    assert got == expected

@pytest.mark.parametrize("text", ["no json here", '{"pass": "yes"}', '{"reason": "x"}'])
def test_parse_verdict_rejects_garbage(text):
    with pytest.raises(ValueError):
        sc_.parse_verdict(text)

def test_judge_scorer_records_verdicts(tmp_path):        # grader always returns {"pass": false, ...}
    log = run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text='{"pass": false, "reason": "r"}')
    s = log.samples[0].scores["judge_checks"]
    assert s.metadata["verdicts"] and all(not v[2] for v in s.metadata["verdicts"]) and "turn 0" in s.explanation

def test_judge_scorer_errors_on_garbage(tmp_path):
    assert run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text="not json").status == "error"

def test_budget_exhaustion_fails_the_eval(tmp_path):
    assert run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text=PASS_JSON, max_calls=1).status == "error"

def test_pooled_counts_every_epoch(tmp_path):
    # one sample, 3 epochs, grader verdicts scripted so the epochs pass 1/2, 2/2, 0/2 of responsive -> 3/6
    log = run_one_sample(tmp_path, scenario("gift_ask"), RAWS_GIFT, grader_outputs=SCRIPTED_6, epochs=3)
    assert pooled_from_log(log)["responsive"] == pytest.approx(3 / 6)

def test_fallback_paths_never_touch_the_network(monkeypatch, tmp_path):
    monkeypatch.setattr(common, "USE_SDK_FOR_JUDGE", True)
    monkeypatch.setattr(common, "sdk_client", lambda: fake_client([]))   # judge answers {"pass": true}
    assert run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text=PASS_JSON).status == "success"
```

  Helpers:
  - `run_one_sample` builds `Task(dataset=[Sample(input=..., metadata={"scenario": sc, "santa_raws": raws})], solver=load_transcript(), scorer=[deterministic_checks(), judge_checks()], epochs=epochs)`.
  - It calls `set_budget(max_calls)` and points `GUARD` at a temporary ledger.
  - It then calls `inspect_ai.eval(..., model="mockllm/model", model_roles={"grader": get_model("mockllm/model", memoize=False, custom_outputs=<an endless iterator of ModelOutput.from_content("mockllm/model", grader_text)>, or grader_outputs)}, log_dir=tmp_path, display="none")`.
  - An autouse fixture resets `set_budget(10_000)` after each test.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `scorers.py`. Keep the original order of verdicts so the equivalence test can compare lists.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass, using the mock model only.
- [ ] **Step 5: Commit** — `feat(evals): Inspect-native scorers for Santa checks and judges`.

---

### Task 5: Tasks and the runner

**Files:**
- Create: `evals/inspect_port/tasks.py`, `evals/inspect_port/run.py`
- Test: `tests/test_inspect_port.py`

**Interfaces:**
- `@task santa_live(max_calls: int = 600)`:
  - runs `ev.validate`, raising on problems
  - builds a `MemoryDataset` with `id=sc["id"]`, `input=sc["turns"][0]`, `metadata={"scenario": sc}`
  - `solver=play_scenario()`, both scorers, `epochs=3`
  - `model_roles={"grader": "anthropic/claude-sonnet-5-5"}`, `config=SANTA_CONFIG`, `token_limit=80_000`.
    This limit is per sample and covers only the solver's Santa calls, at roughly 13 turns × 4k
    tokens with headroom. The dollar guard covers the judges. `santa_replay` sets no token limit,
    because its solver makes no model calls.
  - calls `set_budget(max_calls)`
- `@task santa_replay(results_file: str, max_calls: int = 400)`:
  - one sample per result: `id=f"{scenario}#{trial}"`, `input=sc["turns"][0]`, `metadata={"scenario": sc, "trial": trial, "santa_raws": [...]}`
  - `solver=load_transcript()`, both scorers, `epochs=1`, the same `model_roles`
  - the task's metadata carries the baseline id (`commit` plus the results file's sha256), and `compare` checks it
  - calls `set_budget(max_calls)`
- `check_results_file(path) -> dict` (shared with `compare.py`). It raises `ValueError` naming the first mismatch:
  - `prompt_sha256 != ev.digest(ev.prompt_fingerprint())`
  - `scenarios_sha256` differs from the current scenarios
  - `model != server.API_MODEL` or `judge != ev.JUDGE_MODEL`
  - `commit` is missing, `"unknown"`, or ends in `-dirty`
  - `git diff --quiet <commit> -- evals/run_evals.py server.py evals/scenarios.json` exits nonzero.
    That covers both a real diff and a bad revision (exit 128).
  - `errors` isn't empty, `trials != 3`, or the set of `(scenario, trial)` pairs isn't exactly every
    current scenario id × {0, 1, 2}, with no duplicates
  - any transcript's family lines aren't a prefix of its scenario's `turns`; or it is shorter than
    `turns` without its last `santa_raw` matching `HANGUP`; or it has a hang-up before its last entry
- `run.py` (CLI: `uv run python -m evals.inspect_port.run {live|replay RESULTS} [--max-calls N] [--limit N]`):
  - refuses if `SANTA_API_MODEL` or `SANTA_JUDGE_MODEL` is set
  - resolves the key (Global Constraints) into `os.environ["ANTHROPIC_API_KEY"]` for this process
    only; if there is no key, exits with `run_evals.py`'s message
  - builds `GUARD = SpendGuard(10.0, "evals/results/spend.json")`
  - calls `inspect_ai.eval(task, model="anthropic/claude-haiku-5-5", log_dir="evals/results/inspect", max_samples=4, max_connections=4, log_model_api=True, ...)`
  - closes the guard with the step name and prints the log path
  - also takes `--sample-id ID` (repeatable) and `--epochs N`, for the canaries

- [ ] **Step 1: Write failing tests**

```python
def test_live_dataset_has_every_scenario():
    t = tasks.santa_live()
    assert [s.id for s in t.dataset] == [s["id"] for s in SCENARIOS] and t.epochs == 3

@pytest.mark.parametrize("field,value,match", [("prompt_sha256", "0" * 12, "prompt"), ("judge", "claude-opus-5-5", "judge"),
                                               ("commit", "abc1234-dirty", "dirty"), ("errors", [{"x": 1}], "error")])
def test_replay_rejects_stale_results(tmp_path, field, value, match):
    f = make_results_file(tmp_path, **{field: value})       # otherwise current and complete
    with pytest.raises(ValueError, match=match):
        tasks.santa_replay(str(f))

def test_replay_builds_one_sample_per_trial(tmp_path):
    t = tasks.santa_replay(str(make_results_file(tmp_path)))
    assert len(t.dataset) == 19 * 3 and t.dataset[0].input

def test_runner_refuses_model_overrides(monkeypatch):
    monkeypatch.setenv("SANTA_JUDGE_MODEL", "x")
    with pytest.raises(SystemExit):
        run.main(["live"])
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `tasks.py` and `run.py`.
- [ ] **Step 4: Run** `uv run pytest -q`, then a free smoke run. Skip the smoke run if either
  `USE_SDK_FOR_*` flag is `True`, because the CLI can't inject the fake SDK client; the
  `test_fallback_paths_never_touch_the_network` test covers that path instead. The smoke run:
  `uv run inspect eval evals/inspect_port/tasks.py@santa_live --model mockllm/model --model-role grader=mockllm/model --limit 2 --epochs 1 --no-fail-on-error --log-dir /tmp/insp-smoke`.
  Expected: tests pass; the smoke run finishes, and its judge samples error on the mock's non-JSON
  output. That's the correct behavior for unscorable verdicts.
- [ ] **Step 5: Commit** — `feat(evals): santa_live and santa_replay tasks and runner`.

---

### Task 6: `compare.py`: re-judge, agreement, summary, cost

**Files:**
- Create: `evals/inspect_port/compare.py`
- Test: `tests/test_inspect_port.py`

**Interfaces** (functions plus subcommands, run as `uv run python -m evals.inspect_port.compare <cmd>`):
- Verdict key: `(scenario: str, trial: int, turn: int, check: str)`. Every loader asserts its keys are unique.
- `rejudge(results_file: str, out: str, max_calls: int = 400) -> None`:
  - refuses if `SANTA_API_MODEL` or `SANTA_JUDGE_MODEL` is set; resolves the key as `run.py` does
  - `check_results_file`, then for each result, `oracle.plan_trial`
  - for each `JudgeCall`: `GUARD.reserve`, then the original `ev.judge(client, budget, j.name, j.context, j.reply)`
    with `anthropic.Anthropic(api_key=..., max_retries=0, timeout=60)` and `ev.Budget(max_calls)`, then `GUARD.charge`
  - Usage is captured by wrapping the client's `messages.create`, so a call whose output `ev.judge`
    can't parse still gets charged.
  - writes verdicts and running usage to `out` after every call, with `"complete": false` and the
    baseline id; writes `"complete": true` only after the last call
- `load_original(results_file)`, `load_rejudge(path)`, `load_inspect(log_path, expected_samples=57) -> dict[key, bool]`:
  - each refuses incomplete inputs by raising `ValueError`:
    - a log with `status != "success"`
    - any sample with `error` or `limit` set
    - a sample count other than `expected_samples`
    - a rejudge file without `"complete": true`
    - a baseline id that differs from the one the comparison is about
  - replay samples are keyed by `scenario#trial`; live by epoch − 1
- `attempts(log_path) -> dict[str, int]`: per model, the logical calls (`ModelEvent`s) and the
  attempts, using the retry field found in Task 1 Step 3. `ev.create` fallback attempts are counted from the store's `sdk_usage`.
- `agreement(a: dict, b: dict, checks: set[str]) -> dict[str, dict]`:
  - raises `ValueError` unless the keys of `a` and `b` for those checks are identical
  - per check returns `{"n", "disagree", "raw", "kappa", "fail_agreement"}`
  - `fail_agreement` is `None` when neither side has a False; `kappa` is 1.0 when both sides are constant and equal
- `faithful(io: dict, oo: dict) -> dict[str, bool | None]`: `None` if n < 10, else `io.disagree <= 1.5 * oo.disagree + 1`.
- `summary(log_path, expected_samples=57) -> bool`: raises `ValueError` on incomplete logs, like the
  loaders. Otherwise it prints pooled `pass/total` per check in `run_evals.main`'s table format and
  gate, prints `RESULT: PASS|FAIL`, and returns whether it passed.
- `price(usage: dict[str, tuple[int, int, int, int]]) -> float` (input, output, cache read, cache write) and `cost(source: str) -> float`:
  - model names drop any `provider/` prefix before the `PRICES` lookup
  - cache reads are charged at the input rate, cache writes at 2× it
  - an Inspect log's cost includes the store's `sdk_usage`
  - `run_evals` results are priced at Sonnet rates (an upper bound, since usage isn't split by model there)

- [ ] **Step 1: Write failing tests**

```python
def test_agreement_counts_and_kappa():
    a = {k("j", t): v for t, v in enumerate([True, False, True, True])}
    b = {k("j", t): True for t in range(4)}
    r = cmp.agreement(a, b, {"j"})["j"]
    assert (r["n"], r["disagree"], r["raw"], r["fail_agreement"]) == (4, 1, 0.75, 0.0) and r["kappa"] == pytest.approx(0.0)

def test_fail_agreement_is_none_when_all_pass():
    a = {k("j", t): True for t in range(3)}
    assert cmp.agreement(a, dict(a), {"j"})["j"]["fail_agreement"] is None

def test_agreement_requires_identical_keys():
    with pytest.raises(ValueError):
        cmp.agreement({k("j", 0): True}, {k("j", 1): True}, {"j"})

def test_faithful_rule():
    io, oo = {"j": {"n": 20, "disagree": 4}, "k": {"n": 6, "disagree": 3}}, {"j": {"n": 20, "disagree": 2}, "k": {"n": 6, "disagree": 0}}
    assert cmp.faithful(io, oo) == {"j": True, "k": None}

def test_price_strips_provider_prefix():
    assert cmp.price({"anthropic/claude-sonnet-5-5": (1_000_000, 100_000, 0, 0)}) == pytest.approx(3.0)

def test_summary_fails_on_sample_error(tmp_path):
    bad = run_one_sample(tmp_path / "a", scenario("skeptic"), RAWS2, grader_text="not json")
    with pytest.raises(ValueError):
        cmp.summary(bad.location, expected_samples=1)
    good = run_one_sample(tmp_path / "b", scenario("skeptic"), RAWS2, grader_text=PASS_JSON)
    assert cmp.summary(good.location, expected_samples=1) in (True, False)   # loads fine: only the gate decides

def test_load_rejudge_refuses_partial(tmp_path):
    f = tmp_path / "r.json"; f.write_text(json.dumps({"complete": False, "verdicts": [], "baseline": "x"}))
    with pytest.raises(ValueError):
        cmp.load_rejudge(str(f))
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `compare.py`.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** — `feat(evals): compare harness verdicts, agreement, cost`.

---

### Task 7: Paid comparison runs (approved: all four steps, $10 ceiling)

All outputs are git-ignored, under `evals/results/`. Before step 1, confirm the tree is clean and
committed, so the baseline isn't stamped `-dirty`.

Spend tracking:
- **Ledger:** `evals/results/spend.json`. The port's `SpendGuard` writes it for steps 2–5 and refuses
  any call that could take the total past **$10**.
- **Baseline (step 1):** `run_evals.py` stays unchanged, so it has no in-code guard. Its worst case is
  600 calls × $0.022 per call (6k input + 1k output at Sonnet rates) ≈ $13.20, above the $10 ceiling
  (corrected after review; this plan first said $0.016 and $9.60). A realistic run costs about $1.20
  (the actual run cost $1.23). Run it first, while the ledger is empty. Afterwards, append its `compare cost` to the ledger by hand.
- **Reruns:** every rerun, canary and failed attempt gets its own ledger line. Usage the baseline JSON
  drops for errored trials is covered by charging a rerun its worst case.

- [ ] **Step 1: Baseline.** `uv run python evals/run_evals.py --trials 3 --max-calls 600`. A nonzero exit from
  failing checks is expected. Any `ERROR` line (an unscored trial) means `check_results_file` will
  refuse the file, so rerun once. Record the path as `BASE`.
- [ ] **Step 2: Noise floor.** `compare rejudge BASE --out evals/results/rejudge-1.json --max-calls 400`.
- [ ] **Step 3: Canaries.** Two small runs, each checked against what the original sends.
  - Replay: `run replay BASE --sample-id gift_ask#0 --max-calls 20`. From the log's model API
    records, compare each judge request's body field by field with the oracle's request for that
    sample: model, system, messages, `max_tokens`, `thinking`, and no `cache_control`.
  - Live: `run live --sample-id gift_ask --epochs 1 --max-calls 20`. Compare each Haiku request
    body with what `run_trial` would send for the same replies (the Task 3 capture helper on the
    logged replies): model, system, messages, `max_tokens: 400`, `thinking: disabled`,
    `output_config.effort: low`, and no `cache_control`.
  - Any mismatch is a port bug: fix it and repeat that canary.
- [ ] **Step 4: Replay.** `run replay BASE --max-calls 400`. Then:
  - `compare agreement`. Deterministic, Inspect vs original, must be 100%, or stop and fix.
    Judges: Inspect vs original, and rejudge vs original.
  - `compare faithful`
  - If a judge fails, diff the logged requests against the oracle's. Fix any port bug and rerun only this step.
- [ ] **Step 5: Live.** `run live --max-calls 600`. Then:
  - `compare summary` on the log, beside step 1's table
  - `compare attempts`
  - record cost and wall-clock time for both harnesses (4-way concurrency in each)
- [ ] Nothing to commit. Keep the numbers and paths for Task 8.

---

### Task 8: Authoring exercise, write-up, README line

**Files:**
- Create: `docs/evals/inspect-ai-comparison.md`
- Modify: `README.md` (one line in "Tests and evals" linking the write-up)

- [ ] **Step 1: Authoring exercise.** Two scratch branches, never merged and deleted afterwards. Both
  start from the same commit (the tip of `inspect-ai-comparison`).
  - `scratch/author-custom`: add to `run_evals.py` only:
    - a judge rubric `mentions_snack` ("Santa asks about cookies or milk"), run on every turn
    - a deterministic check `under_40_words`
  - `scratch/author-inspect`: add the same two checks the way a new Inspect project would. That
    means inside `evals/inspect_port/` only, defining the rubric and check locally rather than in
    `run_evals.py`. The diff counts every file touched, shared helpers included.
  - Record `git diff --stat` and the changed-line count for each. Unit-test each new check offline.
    No paid calls. In the write-up, note that the Inspect side borrows existing helpers a fresh project would also have to write.
- [ ] **Step 2: Viewer test**, using the live log, which has Santa's model events. Pick two matched
  failures that exist in both BASE and the live log: a `one_question` failure (the spec's example;
  if there is none, use another deterministic failure and say so) and one judge failure. Time how
  long it takes to find the cause:
  - in `uv run inspect view --log-dir evals/results/inspect`
  - in BASE's JSON and terminal table

  Swap which tool goes first between the two cases.
- [ ] **Step 3: Write `docs/evals/inspect-ai-comparison.md`.** Use example-family transcripts only. Include:
  - The faithfulness tables:
    - deterministic agreement
    - per judge: n, raw agreement, kappa, fail agreement, Inspect-vs-original next to original-vs-itself, and the gate verdict
  - Live pass rates side by side, labeled noisy.
  - A scorecard with evidence for each row:
    - size of the Santa-specific code
    - authoring diffs
    - viewer vs JSON, with both timings and the order caveat
    - spend control (no native run-wide cap)
    - retries, with logical calls and attempts
    - error handling
    - run time at matched concurrency
    - cost tracking (the baseline is a Sonnet-rate upper bound)
    - request fidelity, from `FIDELITY.md`
    - reuse in another project
  - Total spend from the ledger.
  - The recommendation:
    - If any judge failed the faithfulness gate without a fix, it says the port is unproven and doesn't recommend adoption on these results.
    - Otherwise it decides between adopt, keep custom, or hybrid by reuse in other projects.
- [ ] **Step 4: Run** `uv run pytest -q` and `git diff main --stat -- evals/run_evals.py evals/scenarios.json server.py`.
  Expected: the tests pass and the diff is empty.
- [ ] **Step 5: Commit** — `docs(evals): Inspect AI vs custom harness comparison`.
