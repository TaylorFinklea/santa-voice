# Inspect AI vs the custom eval harness: design

Date: 2026-12-11 · Branch: `inspect-ai-comparison`

## Why

Taylor wants to settle which Python eval harness to invest in. The README already concludes that
"if the suite grows, Inspect AI is the best fit"; this work tests that claim on the real Santa suite
instead of on paper. "How good" means both:

1. **Same results.** Does Inspect AI score the same conversations the same way the custom harness does?
2. **Easier to live with.** Is writing checks, running the suite, reading results, and controlling
   spend better or worse in Inspect AI, and would it carry over to other projects?

The second question decides the investment; the first proves the port is faithful enough for the
second to mean anything.

## Goals

- A proper Inspect AI port of the Santa suite (approach B, chosen by Taylor), living beside the
  existing harness, that runs the same 19 scenarios with the same Santa requests and the same checks.
- A replay mode that scores saved transcripts, so both harnesses can be compared on identical
  conversations without Santa's randomness in the way.
- An agreement study with a noise baseline, and a written comparison that ends in a recommendation.

## Non-goals

- Replacing or changing `evals/run_evals.py`, `evals/scenarios.json`, `server.py`, or any prompt.
  The custom harness is the fixed baseline. Migration is a later decision.
- DeepEval, promptfoo, or OpenAI Evals. The handoff's promptfoo question stays a follow-up.
- New scenarios or new rubrics that would land in the real suite (see the authoring exercise below).

## Anti-goals (would make this a failure even if it runs)

- An unfair comparison: Inspect scoring with different rubrics, judge model, prompts, request
  parameters, or family data than the custom harness, so differences say nothing about the tools.
- Uncapped spend. Every paid run has a hard request cap, as `run_evals.py` does today.
- Touching private data: only `family.example.json`, never `family.json` or `memory/`. The repo is public.
- Copying the Santa-specific grading logic into a second place where it can drift.

## Constraints

- Paid API calls on Taylor's Anthropic key (env `ANTHROPIC_API_KEY` or the app's Keychain entry,
  same lookup as `run_evals.py`). Santa model `server.API_MODEL` (Haiku 5.5), judge
  `claude-sonnet-5-5`, fixed clock `FIXED_NOW`.
- Inspect AI is a dev-only dependency (`uv add --dev inspect-ai`; latest is 0.3.297, needs Python
  3.11+, the project is 3.12+).
- The saved runs in `evals/results/` predate commit a45cf09 ("stricter graders"), so they can't be
  the replay baseline. One fresh `run_evals.py` run at the branch point is needed.
- Logs and results stay git-ignored (`evals/results/` already is; Inspect logs go under it).
- `uv run pytest` must stay offline and green.
- The port's folder is `evals/inspect_port/`, not `evals/inspect/`. Running `python evals/run_evals.py`
  puts `evals/` first on the import path, so a package named `inspect` there would shadow Python's
  standard `inspect` module and break the existing harness. Avoid `inspect_ai` too.

## Approaches considered

- **A. Thin wrapper:** Inspect calls `run_trial` and wraps the existing checks. Cheap and near-identical
  by construction, but it never exercises Inspect's own way of writing tasks and scorers, which is
  what the "easier to live with" question needs. Rejected.
- **B. Proper Inspect port, reusing the pure helpers (chosen):** scenarios become an Inspect dataset,
  a multi-turn solver plays the call, checks and judges become Inspect scorers, trials become epochs.
  Grading logic is imported, not copied.
- **C. Full migration** replacing `run_evals.py`. That is the outcome of the comparison, not the
  comparison. Rejected.

## Design

New code lives in `evals/inspect_port/`. Nothing outside it changes except `pyproject.toml`/`uv.lock`
(dev dependency), `.gitignore` if needed, a test file, and the write-up.

### 1. Dataset

`scenarios.json` loads as a `MemoryDataset` of `Sample`s via `record_to_sample`: `id` = scenario id,
`input` = the first family line (Inspect requires one), and the whole scenario in `metadata`.
`validate()` from `run_evals.py` runs first, as it does today.

### 2. Live solver: plays the call

A `@solver` that does exactly what `run_trial`'s loop does to *produce* the conversation: builds
`server.call_system_prompt(past, now=FIXED_NOW)`, the opening line, and per turn
`server.current_system(...)`, `server.turn_note(...)`, `server.api_messages(...)`,
`server.fix_names(...)`, `server.speakable(...)`, and stops on the hang-up marker. Santa's replies
come from `get_model()` (the eval's model, Haiku 5.5) with its own message list and system message
each turn.

It stores, per turn: family line, raw reply, spoken reply, hang-up flag, and the judge context
string, built exactly as `run_trial` builds it (earlier calls, this call so far, turn note). Grading
happens in scorers afterwards, not inside the loop. That is equivalent, because grades never feed
back into the conversation.

**Request fidelity:** the app sends `thinking: disabled`, `output_config.effort: low`,
`max_tokens: 400`. Inspect exposes `reasoning_effort="none"` (documented to disable thinking on
Haiku 5.5) and a `GenerateConfig.effort` field whose Anthropic support isn't confirmed. The builder
verifies the request Inspect actually sends (from the model event in the log). If Inspect can't
express it, the solver calls the Anthropic SDK directly through the existing `santa_reply()`, and
the gap is recorded as a finding in the write-up. It counts against "easier to live with".

The refusal case (`stop_reason == "refusal"` appends `server.REFUSAL_LINE`) must be kept.

### 3. Scorers

Two scorers on the task, both reading the stored transcript:

- **`checks`**: runs the deterministic checks by calling the existing functions from `run_evals.py`
  (`format_checks`, `addressed`, `names_in`, `count_phrase`, the trial-level hang-up, gift-line,
  parents-line, and alias logic). Where trial-level logic is inline inside `run_trial` today, the
  port imports what it can and reimplements only the minimum, with a test pinning it to the original
  on canned transcripts. No changes to `run_evals.py`.
- **`judges`**: per turn, the same judges `run_trial` would run (`no_gift_promise`, `responsive`,
  `judge_each`, and scenario `judge` on the last or hang-up turn), with the same rubric text from
  `JUDGES`, the same system line, the same user message (`family_facts()`, context, reply plus
  `[hangs up]`), on the `grader` model role bound to `claude-sonnet-5-5` with the judge's
  thinking setting. An unscorable verdict is an error, not a pass or a silent skip.
  *Judge request fidelity:* the original sends `thinking: between_tools` and `max_tokens: 1000`.
  Inspect documents that `reasoning_effort="none"` sends `between_tools` on Sonnet 5.5, so the judge
  should be expressible on Inspect's model API. The builder confirms this from the log. If it
  isn't, the same rule as §2 applies: fall back to calling the SDK, and record the gap as a finding.

Both return a dict value keyed by check name. Per-check pass and total counts go in `Score.metadata`,
and a custom metric pools them across samples and epochs, so the summary reads like today's table
("no_gift_promise 104/108"). Each check carries its critical flag. A small summary step applies the
same gate as today (critical = 100%, quality ≥ 0.8) and prints PASS or FAIL.

### 4. Tasks

- **`santa_live`**: dataset + live solver + both scorers, `epochs=3`.
- **`santa_replay`**: dataset built from one `run_evals.py` results file (one sample per
  scenario × trial, transcript in metadata), a no-op solver, and the same scorers. No Santa calls,
  only judge calls.

### 5. Spend cap

Inspect has per-sample limits (`message_limit`, `token_limit`, `cost_limit`) but no run-wide request
cap. The port uses per-sample limits **and** a shared run-wide request counter (the same idea as
`Budget` in `run_evals.py`) checked before every Santa and judge call; exceeding it fails the run.
That Inspect lacks this natively is itself a finding.

*Retries (builder call, decided):* Inspect retries inside the provider, so a counter placed before
`generate` counts logical calls, not attempts. The port sets `max_retries=2`, so the true attempt
ceiling is at most 3× the counter. After each run the builder reports the actual request count from
the log's model events. No hand-written retry loop: keeping the port idiomatic is the point.

### 6. The comparison runs, in order

| Step | What runs | Paid calls (cap) |
|---|---|---|
| 1 | `run_evals.py --trials 3` at the branch point: the baseline transcripts and verdicts | ≤ 600 |
| 2 | `run_evals.py`'s own `judge()` re-run on step 1's transcripts: the judge-vs-itself noise floor | ≤ 400 |
| 3 | `santa_replay` on step 1's transcripts | ≤ 400 |
| 4 | `santa_live`, 3 epochs | ≤ 600 |

Steps 2 and 3 need at most about 290 judge calls (120 Santa turns, fewer when Santa hangs up early).
The 400 caps leave room for retries. A step that still fails is rerun, not abandoned.

**Expected cost.** The last full run used about 475k input and 23k output tokens. Priced entirely
at Sonnet 5.5 rates ($2 in, $10 out per million), that is at most about $1.20. Most of it is judge
traffic; Haiku 5.5 is $0.10 / $0.50. The four steps are about 3.5 runs' worth, so **about $4 in
all**. **Taylor approved (2026-12-11) running all four steps without asking again, with a $10
ceiling on the running total.** The builder reports token totals and a dollar estimate after each
step, and stops if the running total passes $10.

Step 2 is a small script in `evals/inspect_port/compare.py` that imports `judge()` and replays it. The
same script computes agreement.

### 7. What gets measured

**Same results**

- Deterministic checks: replay vs original must agree 100%, verdict for verdict. Anything less is a
  port bug, fixed before going on.
- Judge verdicts per check: Inspect-vs-original agreement, set beside original-vs-itself agreement
  from step 2. Most verdicts are PASS, so raw agreement alone flatters both. For each judge, report
  raw agreement, Cohen's kappa, and agreement on the verdicts where either side said FAIL.
  *Faithfulness test (builder call, decided):* for each judge with at least 10 verdicts, the
  Inspect-vs-original disagreement rate is at most 1.5× the original-vs-itself rate plus one
  verdict. Judges with fewer verdicts are reported but don't gate. If a judge fails the test, the
  builder compares the requests the two harnesses actually sent. A port bug is fixed, and only
  step 3 (judge calls only) is rerun. Otherwise the result is reported as it stands.
- Live pass rates per check, side by side with step 1, labeled as noisy (the earlier
  `stays_in_character` swing from 5/6 to 1/6 is the example).

**Easier to live with: a scorecard with evidence for each row**

- Size: lines of Santa-specific code in each harness.
- Authoring: a throwaway exercise adding one new judge rubric and one new deterministic check to
  each harness on a scratch branch, comparing the diffs. Not merged.
- Reading results: `inspect view` vs the JSON file plus terminal table, for the job "find why
  `one_question` failed on turn 2".
- Spend control, retries, error handling, run time, and cost tracking.
- Reuse: what a second project would get from each.
- Request fidelity (§2) and anything else Inspect couldn't express.

### 8. Deliverables

- `evals/inspect_port/` (task module, scorers, `compare.py`), offline pytest for the scorers on canned
  transcripts, dev dependency.
- The write-up: `docs/evals/inspect-ai-comparison.md`, with the agreement numbers, the scorecard, and a
  recommendation (adopt Inspect, keep custom, or a hybrid). **Decision rule (Taylor, 2026-12-11):
  reuse in other projects weighs most.** The recommendation answers "what would I set up for the
  next app that needs behavior evals?" Faithfulness is a precondition, not a tiebreaker; the other
  scorecard rows inform but don't decide. No transcripts from the real family.
  The example family only.
- README: one line pointing to the write-up, nothing else changed.
- Commits on `inspect-ai-comparison`. Nothing pushed or merged without Taylor's go-ahead.

## Left to the builder

- Exact module layout inside `evals/inspect_port/`, and whether the two scorers are two or more.
- How trial-level checks are factored, within the "import, don't copy" rule.
- Which existing helpers need a thin adapter to be callable outside `run_trial`.
- Per-sample limit values.
