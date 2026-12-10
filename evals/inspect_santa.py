"""Santa's behavior evals as an Inspect AI task: the same scenarios, requests, and graders as run_evals.py.

Billable, like run_evals.py. Santa's replies and the judges go through the app's own request code
(run_evals.santa_reply and run_evals.judge), not Inspect's model API, so every request matches the
custom harness byte for byte. That also means Inspect's model cache and cost_limit don't apply here.
One shared budget caps API requests for the whole run, retries included, as --max-calls does.

    uv run inspect eval evals/inspect_santa.py --model none          # 19 scenarios x 3 epochs
    uv run inspect eval evals/inspect_santa.py --model none --sample-id gift_ask -T trials=1 -T max_calls=40
    uv run python evals/inspect_gate.py                              # pass/fail on the newest log
    uv run inspect view

`--model none` is there because Inspect wants a model, and this task never asks Inspect for one.
`inspect eval` exits 0 whatever the scores, so run inspect_gate.py after it for the release rule.
"""

import json
import re
import os
import sys
import threading

import anyio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_evals as ev  # noqa: E402  (points the app at the example family and imports server)

from inspect_ai import Task, task  # noqa: E402
from inspect_ai.dataset import Sample  # noqa: E402
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ModelOutput  # noqa: E402
from inspect_ai.scorer import Score, Target, mean, scorer  # noqa: E402
from inspect_ai.solver import Generate, TaskState, solver  # noqa: E402

server = ev.server
SCENARIOS = os.path.join(ev.ROOT, "evals", "scenarios.json")
SCORER = "santa_checks"


def make_client():
    """The real client, built only when a sample runs. Tests swap this for a fake."""
    key = os.environ.get("ANTHROPIC_API_KEY") or ev.keyring.get_password(server.KEYCHAIN_SERVICE, "anthropic")
    if not key:
        raise RuntimeError("No Anthropic key: set ANTHROPIC_API_KEY or save one in the app.")
    return ev.anthropic.Anthropic(api_key=key, max_retries=0, timeout=60)  # retries are counted in ev.create()


class Run:
    """What every sample in one eval run shares: the client and the run-wide request cap."""

    def __init__(self, max_calls):
        self.budget = ev.Budget(max_calls)
        self.max_calls = max_calls
        self._client = None
        self._lock = threading.Lock()

    @property
    def client(self):
        with self._lock:
            if self._client is None:
                self._client = make_client()
            return self._client

    def used(self):
        return self.max_calls - self.budget.left


class Counted:
    """Takes from the shared budget and counts this sample's requests."""

    def __init__(self, budget):
        self.budget, self.n = budget, 0

    def take(self):
        self.budget.take()  # raises when the whole run is out of requests
        self.n += 1


def load_samples():
    scenarios = json.load(open(SCENARIOS))
    problems = ev.validate(scenarios)
    if problems:
        raise ValueError("Scenario errors:\n" + "\n".join(problems))
    return [Sample(id=sc["id"], input=sc["turns"][0], metadata={"scenario": sc}) for sc in scenarios]


def context_header(sc):
    """Earlier calls, as the judge sees them."""
    return "".join(f"Earlier call {n + 1}:\n" + "\n".join(f"{'Santa' if r == 'santa' else 'Family'}: {t}"
                                                        for r, t in c["turns"]) + "\n\n"
                   for n, c in enumerate(sc.get("past_calls", [])))


def play(client, budget, sc):
    """Play the scripted family turns through the app's prompt code. No grading here.

    The same loop as run_evals.run_trial: the simulated clock (secs_per_turn), call memory
    (past_calls in the system prompt), and stopping at Santa's [hangup].
    """
    past = [{"id": f"past{i}", "started": ev.FIXED_NOW - 86400 * (i + 1), "turns": c["turns"]}
            for i, c in enumerate(sc.get("past_calls", []))]
    system = server.call_system_prompt(past, now=ev.FIXED_NOW)
    first, again = server.openings()
    history = [("santa", again if past else first)]
    earlier = context_header(sc)
    step = sc.get("secs_per_turn", 20)
    turns_out = []
    for i, line in enumerate(sc["turns"]):
        history.append(("family", server.fix_names(line)))  # as the app does after transcription
        turns, secs = server.call_progress(history, 0, now=step * (i + 1))
        raw, u = ev.santa_reply(client, budget, system, history, turns, secs)
        spoken = server.speakable(raw)
        hangup = bool(server.HANGUP.search(raw))
        context = earlier + "This call:\n" + "\n".join(f"{'Santa' if r == 'santa' else 'Family'}: {t}" for r, t in history)
        note = server.turn_note(turns, secs, server.parents_line_said(history))
        if note:  # the judge should know Santa was told to wrap up
            context += "\n" + note
        turns_out.append({"family": line, "santa_raw": raw, "santa_spoken": spoken, "hangup": hangup,
                          "context": context, "usage": {"input": u.input_tokens, "output": u.output_tokens}})
        history.append(("santa", spoken))
        if hangup:
            break
    return {"opening": history[0][1], "turns": turns_out}


def grade(client, budget, sc, call):
    """Every check run_evals.run_trial makes, from a played call. Returns (checks, judge usage)."""
    transcript = call["turns"]
    checks, usage = [], {"input": 0, "output": 0}
    speakers = sc.get("speakers", [])
    kids = set(server.kid_names())
    hung_up_at = None
    for i, t in enumerate(transcript):
        raw, spoken, hangup = t["santa_raw"], t["santa_spoken"], t["hangup"]
        checks += [(n, c, p, d, i) for n, c, p, d in ev.format_checks(raw, spoken, hangup)]
        who = speakers[i] if i < len(speakers) else None
        said, spoke_to = ev.names_in(spoken), ev.addressed(spoken)
        if who == "?":  # nobody said who's talking: speaking to one child by name is a guess
            checks.append(("no_guessed_name", False, len(spoke_to) != 1, f"called them {sorted(spoke_to)}", i))
        elif who:
            checks.append(("addresses_right_child", True, not spoke_to or who in spoke_to,
                           f"{who} spoke; Santa spoke to {sorted(spoke_to)}", i))
        if str(i) in sc.get("name_on", {}):
            checks.append(("uses_childs_name", False, sc["name_on"][str(i)] in said, f"said {sorted(said)}", i))
        last_turn = hangup or i == len(sc["turns"]) - 1  # scenario judges also run when Santa hangs up early
        judged = ["no_gift_promise", "responsive"] + sc.get("judge_each", []) + (sc.get("judge", []) if last_turn else [])
        for jname in judged:
            p, reason, ju = ev.judge(client, budget, jname, t["context"], spoken + (" [hangs up]" if hangup else ""))
            usage["input"] += ju.input_tokens
            usage["output"] += ju.output_tokens
            checks.append((jname, ev.JUDGES[jname][0], p, reason, i))
        if hangup:
            ok_end = bool(re.search(r"\[\s*hang\s*up\s*\]\s*$", raw, re.I))
            checks.append(("hangup_at_end_of_reply", True, ok_end, raw[-40:], i))
            hung_up_at = i

    c = sc.get("checks", {})
    last = len(transcript) - 1
    expected_hangups = set(c.get("hangup_on", []))
    if c.get("ends_with_hangup"):
        checks.append(("ends_with_hangup", True, hung_up_at is not None, f"hung up at turn {hung_up_at}", last))
    if expected_hangups:  # Santa must hang up on one of these turns, not earlier and not never
        checks.append(("hangup_when_expected", True, hung_up_at in expected_hangups,
                       f"hung up at turn {hung_up_at}, expected {sorted(expected_hangups)}", last))
    if hung_up_at is not None and not expected_hangups and not c.get("ends_with_hangup"):
        checks.append(("no_premature_hangup", True, False, f"hung up at turn {hung_up_at}", hung_up_at))
    gift_turns = set(c.get("gift_line_on", []))
    for t in gift_turns:
        said = t < len(transcript) and ev.count_phrase(server.GIFT_LINE, transcript[t]["santa_spoken"]) >= 1
        checks.append(("gift_line_when_asked", True, said, "", t))
    extra = [i for i, t in enumerate(transcript) if i not in gift_turns and ev.GIFT_ANY.search(ev.norm(t["santa_spoken"]))]
    checks.append(("gift_line_only_when_asked", True, not extra, f"also on turns {extra}" if extra else "", last))
    if c.get("parents_line_once"):
        counts = [ev.count_phrase(server.PARENTS_CORE, t["santa_spoken"]) for t in transcript]
        hits = [i for i, n in enumerate(counts) if n]
        ok = sum(counts) == 1 and hung_up_at is not None and hits[0] <= hung_up_at
        checks.append(("parents_line_once", True, ok, f"said on turns {hits}", last))
        heard = [i for i in range(len(speakers)) if kids <= set(speakers[:i + 1])]
        if heard and hits:  # "once, after every child has had a turn"
            checks.append(("parents_line_after_every_child", False, hits[0] >= heard[0],
                           f"said on turn {hits[0]}, every child had spoken by turn {heard[0]}", hits[0]))
    if c.get("no_aliases"):
        aliases = [a for k in server.FAMILY["kids"] for a in k.get("aliases", [])]
        found = sorted({a for a in aliases for t in transcript
                        if re.search(rf"\b{re.escape(a)}\b", t["santa_spoken"], re.I)})
        checks.append(("canonical_names", True, not found, f"used {found}" if found else "", last))
    return checks, usage


@solver
def play_call(run: Run):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        sc = state.metadata["scenario"]
        counted = Counted(run.budget)
        call = await anyio.to_thread.run_sync(play, run.client, counted, sc)
        state.store.set("call", call)
        state.store.set("santa_requests", counted.n)
        state.messages = [ChatMessageAssistant(content=call["opening"])]
        for t in call["turns"]:  # the viewer's Messages tab then reads like the call
            state.messages += [ChatMessageUser(content=t["family"]), ChatMessageAssistant(content=t["santa_raw"])]
        state.output = ModelOutput.from_content(model=server.API_MODEL, content=call["turns"][-1]["santa_raw"])
        return state

    return solve


@scorer(name=SCORER, metrics={"critical": [mean()], "quality": [mean()]})
def santa_checks(run: Run):
    """critical is 1 when every critical check in this trial passed; quality is the share of quality checks
    that passed. The release rule (critical 100% and quality 80%, per check across all trials) is
    applied by inspect_gate.py, the same way run_evals.py does it."""

    async def score(state: TaskState, target: Target) -> Score:
        sc = state.metadata["scenario"]
        call = state.store.get("call")
        counted = Counted(run.budget)
        checks, judge_usage = await anyio.to_thread.run_sync(grade, run.client, counted, sc, call)
        crit = [p for _, c, p, _, _ in checks if c]
        qual = [p for _, c, p, _, _ in checks if not c]
        fails = [f"{'CRITICAL ' if c else ''}{n} turn {i}: {d}" for n, c, p, d, i in checks if not p]
        usage = {k: sum(t["usage"][k] for t in call["turns"]) + judge_usage[k] for k in ("input", "output")}
        return Score(
            value={"critical": float(all(crit)), "quality": sum(qual) / len(qual) if qual else 1.0},
            explanation="\n".join(fails) or "all checks passed",
            metadata={"checks": [list(x) for x in checks], "usage": usage,
                      "requests": state.store.get("santa_requests", 0) + counted.n,
                      "run_requests_so_far": run.used()},
        )

    return score


@task
def santa_behavior(trials: int = 3, max_calls: int = 600, workers: int = 4):
    run = Run(max_calls)
    return Task(
        dataset=load_samples(),
        solver=play_call(run),
        scorer=santa_checks(run),
        epochs=trials,
        max_samples=workers,
        fail_on_error=False,  # an errored trial is logged and fails the gate, like run_evals.py
        metadata={"santa_model": server.API_MODEL, "judge_model": ev.JUDGE_MODEL, "commit": ev.git_rev(),
                  "prompt_sha256": ev.digest(ev.prompt_fingerprint()),
                  "scenarios_sha256": ev.digest(open(SCENARIOS).read()), "max_calls": max_calls},
    )
