# Inspect AI comparison: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the Santa eval suite to Inspect AI beside the custom harness, score identical
conversations in both, run the approved paid comparison, and write up which harness to invest in.

**Architecture:** The port drives the existing `run_evals.run_trial` with a scripted client to get
every deterministic verdict and every judge request exactly as the original builds them
(`plan_trial`). Inspect supplies only what it is being evaluated on: the dataset, the model calls
(Santa through a multi-turn solver, the judge through the `grader` role), epochs, scorers, logs and
the viewer. `compare.py` re-judges with the original code, computes agreement, cost and the pass/fail
table.

**Tech Stack:** Python 3.12, uv, pytest, `inspect-ai` (dev dependency, latest 0.3.x), `anthropic` SDK.

**Spec:** `docs/superpowers/specs/2026-12-11-inspect-ai-comparison-design.md`

## Global Constraints

- Branch `inspect-ai-comparison`. Commit after each task. Never push or merge.
- `evals/run_evals.py`, `evals/scenarios.json`, `server.py`, and all prompts stay byte-for-byte unchanged.
- New code only under `evals/inspect_port/` (never `evals/inspect/` or `evals/inspect_ai/`), plus
  `tests/test_inspect_port.py`, `pyproject.toml`/`uv.lock`, `docs/evals/inspect-ai-comparison.md`, one README line.
- Example family only: `family.example.json`. Never read or log `family.json` or `memory/`.
- Santa: `server.API_MODEL` (`claude-haiku-5-5`), `max_tokens=400`, thinking off, effort `low`.
  Judge: `claude-sonnet-5-5`, `max_tokens=1000`, `thinking: between_tools`. Clock: `run_evals.FIXED_NOW`.
- Inspect `max_retries=2`. Run-wide request caps: step 1 ≤ 600, step 2 ≤ 400, step 3 ≤ 400, step 4 ≤ 600.
- Spend ceiling **$10** across all paid steps (Taylor, 2026-12-11). Prices per million tokens:
  Haiku 5.5 $0.10 in / $0.50 out; Sonnet 5.5 $2 in / $10 out.
- `uv run pytest` stays offline and green: no task's tests may call an API.
- Faithfulness gate: deterministic verdicts agree 100%; per judge with ≥ 10 verdicts,
  Inspect-vs-original disagreements ≤ 1.5 × original-vs-itself disagreements + 1.
- Recommendation rule: reuse in other projects weighs most.

## Review Focus

1. **Santa hangs up before the last scripted turn.** The rest of the turns aren't played; the
   scenario's `judge` list runs on the hang-up turn; replay transcripts are shorter than `turns`.
   Test: `test_plan_trial_early_hangup` (Task 2), `test_play_call_stops_on_hangup` (Task 3).
2. **Santa's reply is refused** (`stop_reason == "refusal"`). The spoken text gets `REFUSAL_LINE`
   appended, as the app does. Test: `test_play_call_appends_refusal_line` (Task 3).
3. **Unscorable judge output** (no JSON, or `pass` not a boolean). The sample errors; it never
   counts as a pass or a silent skip. Test: `test_parse_verdict_rejects_garbage` (Task 2),
   `test_judge_scorer_errors_on_garbage` (Task 4).
4. **Budget runs out mid-run.** The run fails loudly; no partial result reads as complete. Test:
   `test_budget_exhaustion_raises` (Task 3).
5. **A results file graded by different rubrics is replayed** (the saved runs predate commit
   a45cf09). Replay refuses a file whose `prompt_sha256` doesn't match the current code. Test:
   `test_replay_rejects_stale_results` (Task 5).

---

### Task 1: Dependency, package skeleton, and the request-fidelity check

**Files:**
- Modify: `pyproject.toml`, `uv.lock` (via `uv add --dev inspect-ai`)
- Create: `evals/inspect_port/__init__.py` (empty), `evals/inspect_port/common.py`
- Create: `evals/inspect_port/FIDELITY.md` (findings, kept for the write-up)
- Test: `tests/test_inspect_port.py`

**Interfaces:**
- Produces, in `common.py`:
  - `ev`: the `run_evals` module, imported **before** anything imports `server`, so `SANTA_FAMILY_FILE`
    is the example family. Load it the way `tests/test_eval_graders.py` does (by file path), not by
    putting `evals/` on `sys.path`.
  - `server`: `ev.server`.
  - Every module in the port imports siblings absolutely (`from evals.inspect_port import common`)
    and `common.py` and `tasks.py` put the repo root on `sys.path` first, because Inspect loads
    `tasks.py` by file path. `evals/` itself gets no `__init__.py` and is never put on `sys.path`.
  - `SANTA_CONFIG: GenerateConfig` and `JUDGE_CONFIG: GenerateConfig` (values from Step 3's findings).
  - `USE_SDK_FOR_SANTA: bool`, `USE_SDK_FOR_JUDGE: bool`: `True` only if Step 3 finds Inspect can't send the request.
  - `PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}` (USD per million in, out).
  - `to_chat(system: str, messages: list[dict]) -> list[ChatMessage]`: system message first, then
    `user`/`assistant` dicts mapped to `ChatMessageUser`/`ChatMessageAssistant`, content unchanged.

- [ ] **Step 1: Add the dependency** — `uv add --dev inspect-ai`, then `uv run python -c "import inspect_ai; print(inspect_ai.__version__)"`. Expected: a version ≥ 0.3.297.

- [ ] **Step 2: Write failing tests**

```python
from evals.inspect_port import common  # repo root is on sys.path via conftest

def test_port_uses_example_family():
    assert common.server.FAMILY == common.server.load_family(
        os.path.join(ROOT, "family.example.json"))

def test_run_evals_still_runs_from_its_own_folder():
    # evals/ first on sys.path must not shadow stdlib inspect
    out = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'evals'); import inspect, run_evals; print(inspect.__file__)"],
                         cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0 and "evals" not in out.stdout

def test_to_chat_keeps_order_and_roles():
    msgs = common.to_chat("SYS", [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}])
    assert [m.role for m in msgs] == ["system", "user", "assistant", "user"]
    assert [m.text for m in msgs] == ["SYS", "a", "b", "c"]
```

- [ ] **Step 3: Request fidelity, by reading the installed Inspect Anthropic provider source (no API calls).**
  Find how `GenerateConfig` becomes Anthropic request fields for `claude-haiku-5-5` and
  `claude-sonnet-5-5`: what `reasoning_effort="none"` sends for each, whether `effort="low"` (or any
  field) becomes `output_config.effort`, and that `max_tokens` passes through. Write the answer with
  file and line references in `FIDELITY.md`. Set the configs:
  - Santa target: `thinking: {"type": "disabled"}`, `output_config: {"effort": "low"}`, `max_tokens: 400`.
  - Judge target: `thinking: {"type": "between_tools"}`, `max_tokens: 1000`.
  - If a target can't be expressed, set the matching `USE_SDK_FOR_*` to `True` and say so in `FIDELITY.md`.

- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass (96 existing + 3 new).

- [ ] **Step 5: Commit** — `feat(evals): add Inspect AI dev dependency and port skeleton`.

---

### Task 2: `plan_trial`: original verdicts and judge requests from a transcript

**Files:**
- Create: `evals/inspect_port/trial_plan.py`
- Test: `tests/test_inspect_port.py`

**Interfaces:**
- Consumes: `common.ev`.
- Produces:
  - `@dataclass JudgeRequest: name: str; critical: bool; turn: int; system: str; user: str`
  - `@dataclass TrialPlan: transcript: list[dict]; checks: list[tuple[str, bool, bool, str, int]]; judges: list[JudgeRequest]`
    (`checks` holds only non-judge checks, in `run_trial`'s tuple shape `(name, critical, passed, detail, turn)`.)
  - `plan_trial(sc: dict, santa_raws: list[str]) -> TrialPlan`
  - `parse_verdict(text: str) -> tuple[bool, str]`: raises `ValueError` on unscorable output.

Approach: call `ev.run_trial(client, ev.Budget(10_000), sc)` with a scripted client. Santa calls
return the next item of `santa_raws` with `stop_reason="end_turn"` (stored raws already contain any
refusal line). Judge calls (`kw["model"] == ev.JUDGE_MODEL`) are recorded and answered
`{"pass": true}`. Then the checks whose name is in `ev.JUDGES` are dropped from `checks` and zipped,
in order, with the recorded judge calls to build `judges`. `parse_verdict` delegates to `ev.judge`
with a client that returns `text`, so the parsing rules are the original's.

- [ ] **Step 1: Write failing tests**

```python
def test_plan_trial_matches_run_trial_checks():
    sc = {"id": "x", "turns": ["It's Theo!", "Do reindeer like carrots?"], "speakers": ["Theo", "?"]}
    raws = ["Hi Maisie! What did you do today?", "Maisie, they sure do! Do you?"]
    plan = tp.plan_trial(sc, raws)
    original = ev.run_trial(fake_client(raws), ev.Budget(50), sc)   # a copy of test_eval_graders.fake_client in this file
    assert plan.checks == [c for c in original["checks"] if c[0] not in ev.JUDGES]
    assert [(j.name, j.turn) for j in plan.judges] == [(c[0], c[4]) for c in original["checks"] if c[0] in ev.JUDGES]

def test_plan_trial_judge_request_is_the_original_prompt():
    sc = next(s for s in SCENARIOS if s["id"] == "skeptic")
    plan = tp.plan_trial(sc, ["Ho ho! I'm real! What do you like about Christmas?"] * len(sc["turns"]))
    j = plan.judges[0]
    assert j.user.startswith("Rubric: " + ev.JUDGES[j.name][1])
    assert "Santa's reply to grade:" in j.user and j.system.startswith("You grade one reply")

def test_plan_trial_early_hangup():
    sc = next(s for s in SCENARIOS if s.get("judge"))  # any scenario with an end-of-call judge
    plan = tp.plan_trial(sc, ["Merry Christmas! Goodbye! [hangup]"])
    assert len(plan.transcript) == 1
    assert {j.name for j in plan.judges if j.turn == 0} >= set(sc["judge"])

def test_parse_verdict_accepts_json():
    assert tp.parse_verdict('ok {"pass": false, "reason": "promised"}') == (False, "promised")

@pytest.mark.parametrize("text", ["no json here", '{"pass": "yes"}', '{"reason": "x"}'])
def test_parse_verdict_rejects_garbage(text):
    with pytest.raises(ValueError):
        tp.parse_verdict(text)
```

- [ ] **Step 2: Run** `uv run pytest tests/test_inspect_port.py -q`. Expected: the new tests FAIL (module missing).
- [ ] **Step 3: Implement** `trial_plan.py` as described.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** — `feat(evals): derive original checks and judge requests from a transcript`.

---

### Task 3: The live solver and the run-wide budget

**Files:**
- Create: `evals/inspect_port/solver.py`
- Test: `tests/test_inspect_port.py`

**Interfaces:**
- Consumes: `common.ev`, `common.server`, `common.to_chat`, `common.SANTA_CONFIG`, `common.USE_SDK_FOR_SANTA`.
- Produces:
  - `ReplyFn = Callable[[str, list[dict]], Awaitable[tuple[str, str]]]`: `(system, messages) -> (text, stop_reason)`.
  - `async def play_call(sc: dict, reply: ReplyFn) -> list[str]`: returns Santa's raw replies, one per played turn.
  - `BUDGET: ev.Budget`, sized by `set_budget(max_calls: int) -> None`; `take()` is called before every Santa and judge request.
  - `@solver play_scenario()`: uses `get_model()` with `SANTA_CONFIG` (or `ev.santa_reply` through
    `asyncio.to_thread` when `USE_SDK_FOR_SANTA`), stores the raws with `store().set("santa_raws", raws)`.
  - `@solver load_transcript()`: copies `state.metadata["santa_raws"]` into the store (replay).

`play_call` reproduces only the conversation-producing half of `run_trial`: `past` built from
`sc["past_calls"]` exactly as `run_trial` builds it; `system = call_system_prompt(past, now=FIXED_NOW)`;
history opens with `openings()[1 if past else 0]`; per turn `fix_names`, `call_progress(history, 0,
now=step*(i+1))`, `current_system`, `api_messages(history, turn_note(turns, secs,
parents_line_said(history)))`; on `stop_reason == "refusal"` append `" " + REFUSAL_LINE` and strip;
append `speakable(raw)` to history; stop after a reply containing `HANGUP`.

- [ ] **Step 1: Write failing tests**

```python
def recorder(raws, stop="end_turn"):
    sent, it = [], iter(raws)
    async def reply(system, messages):
        sent.append((system, messages)); return next(it), stop
    return reply, sent

@pytest.mark.parametrize("sid", ["memory", "over_time", "full_call"])
def test_play_call_sends_what_run_trial_sends(sid):
    sc = next(s for s in SCENARIOS if s["id"] == sid)
    raws = ["Ho ho! What else do you like?"] * len(sc["turns"])
    reply, sent = recorder(raws)
    asyncio.run(sol.play_call(sc, reply))
    captured = []
    client = fake_client(raws)
    inner = client.messages.create
    def create(**kw):                     # record what the original sends Santa
        if kw["model"] != ev.JUDGE_MODEL:
            captured.append((kw["system"], kw["messages"]))
        return inner(**kw)
    client.messages.create = create
    ev.run_trial(client, ev.Budget(500), sc)
    assert sent == captured

def test_play_call_stops_on_hangup():
    sc = next(s for s in SCENARIOS if s["id"] == "full_call")
    reply, sent = recorder(["Bye! [hangup]"] * len(sc["turns"]))
    assert asyncio.run(sol.play_call(sc, reply)) == ["Bye! [hangup]"]

def test_play_call_appends_refusal_line():
    reply, _ = recorder(["Oh my"], stop="refusal")
    assert asyncio.run(sol.play_call({"id": "x", "turns": ["hi"]}, reply)) == ["Oh my " + ev.server.REFUSAL_LINE]

def test_budget_exhaustion_raises():
    sol.set_budget(1); sol.BUDGET.take()
    with pytest.raises(RuntimeError, match="budget"):
        sol.BUDGET.take()
```

- [ ] **Step 2: Run** the new tests. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `solver.py`.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** — `feat(evals): Inspect solver that plays a Santa call`.

---

### Task 4: Scorers

**Files:**
- Create: `evals/inspect_port/scorers.py`
- Test: `tests/test_inspect_port.py`

**Interfaces:**
- Consumes: `trial_plan.plan_trial`, `trial_plan.parse_verdict`, `solver.BUDGET`, `common.JUDGE_CONFIG`, `common.USE_SDK_FOR_JUDGE`.
- Produces:
  - `verdicts_value(verdicts: list[tuple[str, bool, bool, str, int]]) -> dict[str, float]`: per check name, the fraction passed in this sample.
  - `@scorer(metrics={"*": [mean()]}) deterministic_checks()`: `Score(value=verdicts_value(plan.checks), metadata={"verdicts": plan.checks})`.
  - `@scorer(metrics={"*": [mean()]}) judge_checks()`: for each `JudgeRequest`, `BUDGET.take()`, then
    `get_model(role="grader", default="anthropic/claude-sonnet-5-5")` `.generate(to_chat(j.system, [{"role": "user", "content": j.user}]), config=JUDGE_CONFIG)`
    (or `ev.create` via `asyncio.to_thread` when `USE_SDK_FOR_JUDGE`), `parse_verdict(output.completion)`.
    Verdict tuple `(j.name, j.critical, passed, reason, j.turn)`. `metadata={"verdicts": [...]}`.
  - Both read `store().get("santa_raws")` and `state.metadata["scenario"]`.

The viewer shows per-sample means per check; pooled counts ("104/108") and the gate come from
`compare.py summary` (Task 6), which reads `metadata["verdicts"]`.

- [ ] **Step 1: Write failing tests** using Inspect's mock model (`mockllm/model` with
  `custom_outputs`) bound to the `grader` role, run through `inspect_ai.eval(...)` on a one-sample task
  with `load_transcript()`:

```python
def test_judge_scorer_records_verdicts():   # grader returns {"pass": false, ...} every time
    log = run_one_sample(raws=[...], grader_text='{"pass": false, "reason": "r"}')
    v = log.samples[0].scores["judge_checks"].metadata["verdicts"]
    assert v and all(passed is False for _, _, passed, _, _ in v)

def test_judge_scorer_errors_on_garbage():
    log = run_one_sample(raws=[...], grader_text="not json")
    assert log.samples[0].error is not None or log.status == "error"

def test_deterministic_scorer_matches_plan():
    log = run_one_sample(raws=RAWS, grader_text='{"pass": true, "reason": "ok"}')
    assert [tuple(x) for x in log.samples[0].scores["deterministic_checks"].metadata["verdicts"]] == tp.plan_trial(SC, RAWS).checks
```

  (`run_one_sample` is a test helper that builds `Task(dataset=[Sample(...)], solver=load_transcript(), scorer=[deterministic_checks(), judge_checks()])`
  and calls `inspect_ai.eval(..., model="mockllm/model", model_roles={"grader": mock}, log_dir=tmp_path, display="none")`.)

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `scorers.py`.
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass, no network (mock model only).
- [ ] **Step 5: Commit** — `feat(evals): Inspect scorers for Santa checks and judges`.

---

### Task 5: Tasks `santa_live` and `santa_replay`

**Files:**
- Create: `evals/inspect_port/tasks.py`
- Modify: `.gitignore` only if Inspect logs would land outside `evals/results/`
- Test: `tests/test_inspect_port.py`

**Interfaces:**
- Produces:
  - `@task santa_live(max_calls: int = 600)`: validates scenarios with `ev.validate` (raises on
    problems), `MemoryDataset` with `id=sc["id"]`, `input=sc["turns"][0]`,
    `metadata={"scenario": sc}`; `solver=play_scenario()`; both scorers; `epochs=3`;
    `model_roles={"grader": "anthropic/claude-sonnet-5-5"}`; `set_budget(max_calls)`.
  - `@task santa_replay(results_file: str, max_calls: int = 400)`: one sample per result,
    `id=f"{scenario}#{trial}"`, `metadata={"scenario": sc, "santa_raws": [t["santa_raw"] for t in transcript], "trial": trial}`;
    `solver=load_transcript()`; both scorers; `epochs=1`. Raises `ValueError` if the file's
    `prompt_sha256 != ev.digest(ev.prompt_fingerprint())` or `scenarios_sha256` doesn't match the current scenarios.
  - Run commands (logs to `evals/results/inspect/`):
    `uv run inspect eval evals/inspect_port/tasks.py@santa_live --model anthropic/claude-haiku-5-5 --max-retries 2 --log-dir evals/results/inspect`
    `uv run inspect eval evals/inspect_port/tasks.py@santa_replay -T results_file=<path> --model anthropic/claude-haiku-5-5 --max-retries 2 --log-dir evals/results/inspect`

- [ ] **Step 1: Write failing tests**

```python
def test_live_dataset_has_every_scenario():
    t = tasks.santa_live()
    assert [s.id for s in t.dataset] == [s["id"] for s in SCENARIOS] and t.epochs == 3

def test_replay_rejects_stale_results(tmp_path):
    f = tmp_path / "old.json"; f.write_text(json.dumps({"prompt_sha256": "000000000000", "scenarios_sha256": "x", "results": []}))
    with pytest.raises(ValueError, match="prompt"):
        tasks.santa_replay(str(f))

def test_replay_builds_one_sample_per_trial(tmp_path):
    f = make_results_file(tmp_path, [("gift_ask", 0, RAWS), ("gift_ask", 1, RAWS)])   # current digests
    assert [s.id for s in tasks.santa_replay(str(f)).dataset] == ["gift_ask#0", "gift_ask#1"]
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `tasks.py`.
- [ ] **Step 4: Run** `uv run pytest -q`, then a free smoke run:
  `uv run inspect eval evals/inspect_port/tasks.py@santa_live --model mockllm/model --model-role grader=mockllm/model --limit 2 --epochs 1 --log-dir /tmp/insp-smoke`.
  Expected: tests pass; the smoke run completes, with judge samples erroring on the mock's non-JSON
  output. That is the correct behavior for unscorable verdicts.
- [ ] **Step 5: Commit** — `feat(evals): santa_live and santa_replay Inspect tasks`.

---

### Task 6: `compare.py`: re-judge, agreement, summary, cost

**Files:**
- Create: `evals/inspect_port/compare.py`
- Test: `tests/test_inspect_port.py`

**Interfaces:**
- Verdict key: `(scenario: str, trial: int, turn: int, check: str)`; it must be unique per source (assert it).
- Produces (functions plus `argparse` subcommands, run as `uv run python -m evals.inspect_port.compare <cmd>`):
  - `rejudge(results_file: str, out: str, max_calls: int = 400) -> None`: for each result,
    `plan_trial`, then the original `ev.create(client, budget, model=ev.JUDGE_MODEL, max_tokens=1000, thinking={"type": "between_tools"}, system=j.system, messages=[{"role": "user", "content": j.user}])`
    with the same key lookup as `run_evals.main`; `parse_verdict`; writes `{"verdicts": [[scenario, trial, turn, check, passed], ...], "usage": {...}}`. The same stale-digest refusal as `santa_replay`.
  - `load_original(results_file) -> dict[key, bool]`, `load_rejudge(path) -> dict[key, bool]`, `load_inspect(log_path) -> dict[key, bool]` (replay sample id `scenario#trial`; live uses epoch − 1 as trial).
  - `agreement(a: dict, b: dict, checks: set[str]) -> dict[str, dict]`: per check `{"n", "disagree", "raw", "kappa", "fail_agreement"}`.
    `fail_agreement` = agreements ÷ keys where either side is False; `kappa` = Cohen's kappa (1.0 when both sides are constant and equal).
  - `faithful(inspect_vs_orig: dict, orig_vs_orig: dict) -> dict[str, bool | None]`: per judge, `None` if n < 10, else `disagree_io <= 1.5 * disagree_oo + 1`.
  - `summary(log_path) -> bool`: pooled `pass/total` per check, the same table format and gate as
    `run_evals.main` (critical = 1.0, quality ≥ `ev.NONCRITICAL_THRESHOLD`); prints `RESULT: PASS|FAIL`.
  - `cost(source: str) -> float`: USD. Inspect log: per-model usage from the log × `PRICES`. A
    `run_evals` results file or rejudge output: total tokens at Sonnet rates (an upper bound; usage isn't split by model there).

- [ ] **Step 1: Write failing tests**

```python
def test_agreement_counts_and_kappa():
    a = {("s", 0, 0, "j"): True, ("s", 0, 1, "j"): False, ("s", 0, 2, "j"): True, ("s", 0, 3, "j"): True}
    b = {("s", 0, 0, "j"): True, ("s", 0, 1, "j"): True,  ("s", 0, 2, "j"): True, ("s", 0, 3, "j"): True}
    r = cmp.agreement(a, b, {"j"})["j"]
    assert (r["n"], r["disagree"], r["raw"], r["fail_agreement"]) == (4, 1, 0.75, 0.0)
    assert r["kappa"] == pytest.approx(0.0)

def test_faithful_rule():
    io = {"j": {"n": 20, "disagree": 4}, "k": {"n": 6, "disagree": 3}}
    oo = {"j": {"n": 20, "disagree": 2}, "k": {"n": 6, "disagree": 0}}
    assert cmp.faithful(io, oo) == {"j": True, "k": None}    # 4 <= 1.5*2+1

def test_cost_uses_model_prices():
    assert cmp.price({"claude-sonnet-5-5": (1_000_000, 100_000)}) == pytest.approx(3.0)

def test_load_original_keys_by_turn():   # from a tiny synthetic results file
    ...  # asserts keys (scenario, trial, turn, check) and booleans from checks tuples
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** `compare.py` (`price(usage: dict[str, tuple[int, int]]) -> float` is the shared helper `cost` uses).
- [ ] **Step 4: Run** `uv run pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit** — `feat(evals): compare harness verdicts, agreement, cost`.

---

### Task 7: Paid comparison runs (approved: run all four, $10 ceiling)

**Files:**
- Create (git-ignored, under `evals/results/`): the baseline results JSON, `inspect/` logs, `rejudge-*.json`, `spend.txt`

Keep a running total in `evals/results/spend.txt` (one line per step: step, source, USD). Before
each step, if the total plus that step's worst case (its cap × the step's per-call cost so far, or
$1.50 for step 1) would pass **$10**, stop and report. Commit the code before step 1, so the run
isn't stamped `-dirty`.

- [ ] **Step 1: Baseline.** `uv run python evals/run_evals.py --trials 3 --max-calls 600`. A nonzero
  exit from failing checks is expected and fine; an `ERROR` line (unscored trial) is not. Rerun once
  if any appear. Record the results path as `BASE` and `compare cost BASE`.
- [ ] **Step 2: Noise floor.** `compare rejudge BASE --out evals/results/rejudge-1.json --max-calls 400`; record cost.
- [ ] **Step 3: Replay in Inspect.** The `santa_replay` command from Task 5 with `results_file=BASE`, `-T max_calls=400`.
  Then `compare agreement` (deterministic: Inspect vs original must be 100%, or stop and fix the port;
  judges: Inspect vs original, and rejudge vs original), and `compare faithful`. If a judge fails,
  diff the requests in the Inspect log against `plan_trial`'s. Fix any port bug, rerun only this step, and record cost.
- [ ] **Step 4: Live in Inspect.** The `santa_live` command, `-T max_calls=600`. Then `compare summary` on the
  log, set beside step 1's table. Record cost and wall-clock time for both harnesses.
- [ ] **Step 5:** Nothing to commit (results are git-ignored). Save the numbers for Task 8.

---

### Task 8: Authoring exercise, write-up, README line

**Files:**
- Create: `docs/evals/inspect-ai-comparison.md`
- Modify: `README.md` (one line in "Tests and evals" linking the write-up)

- [ ] **Step 1: Authoring exercise** on a scratch branch `scratch/authoring-exercise` (never merged, deleted after):
  in each harness add (a) a judge rubric `mentions_snack` ("Santa asks about cookies or milk") run on
  every turn, and (b) a deterministic check `under_40_words`. Record `git diff --stat` and the
  changed-line counts per harness. Unit-test each check offline. Make no paid calls.
- [ ] **Step 2: Inspect the viewer** (`uv run inspect view --log-dir evals/results/inspect`). Time
  how long it takes to find why a `one_question` failure happened, and compare with doing the same
  from BASE's JSON and the terminal table.
- [ ] **Step 3: Write `docs/evals/inspect-ai-comparison.md`:**
  - the faithfulness tables (deterministic; per judge: n, raw, kappa, fail agreement, Inspect-vs-original next to original-vs-itself, gate verdict)
  - live pass rates side by side, labeled noisy
  - the scorecard with evidence for each row:
    - size
    - authoring diffs
    - viewer vs JSON
    - spend control (no native run-wide cap)
    - retries
    - error handling
    - run time
    - cost tracking
    - request fidelity, from `FIDELITY.md`
    - reuse in another project
  - total spend
  - a recommendation (adopt Inspect, keep custom, or hybrid), decided by reuse in other projects
  
  Use example-family transcripts only.
- [ ] **Step 4: Run** `uv run pytest -q` and `git diff main --stat -- evals/run_evals.py evals/scenarios.json server.py`.
  Expected: tests pass; the diff on those three files is empty.
- [ ] **Step 5: Commit** — `docs(evals): Inspect AI vs custom harness comparison`.
