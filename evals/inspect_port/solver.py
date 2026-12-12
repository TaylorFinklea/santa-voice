"""Inspect solvers that play a Santa call (live) or reload a saved one (replay), plus the run-wide request budget.

The call is built exactly as run_evals.run_trial builds it; tests pin every request and every judge
context against the original.
"""
from collections.abc import Awaitable, Callable

from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.util import store

from evals.inspect_port import common
from evals.inspect_port.common import ev, server, to_chat

ReplyFn = Callable[[str, list[dict]], Awaitable[tuple[str, str]]]
TurnRecord = dict  # family, raw, spoken, hangup, context, note

BUDGET = ev.Budget(10_000)


def set_budget(max_calls: int) -> None:
    """Reset the shared budget in place, so every module holding it sees the new cap."""
    with BUDGET.lock:
        BUDGET.left = max_calls


def _lines(turns) -> str:
    return "\n".join(f"{'Santa' if r == 'santa' else 'Family'}: {t}" for r, t in turns)


class Call:
    """One scripted call, turn by turn: `request()` gives Santa's next request, `record(raw)` takes the reply."""

    def __init__(self, sc: dict):
        self.sc = sc
        past = [{"id": f"past{i}", "started": ev.FIXED_NOW - 86400 * (i + 1), "turns": c["turns"]}
                for i, c in enumerate(sc.get("past_calls", []))]
        self.base_system = server.call_system_prompt(past, now=ev.FIXED_NOW)
        first, again = server.openings()
        self.history = [("santa", again if past else first)]
        self.earlier = "".join(f"Earlier call {n + 1}:\n" + _lines(c["turns"]) + "\n\n"
                               for n, c in enumerate(sc.get("past_calls", [])))
        self.step = sc.get("secs_per_turn", 20)
        self.records: list[TurnRecord] = []
        self.done = not sc["turns"]

    def request(self) -> tuple[str, list[dict]]:
        i = len(self.records)
        self.history.append(("family", server.fix_names(self.sc["turns"][i])))
        self.turns, self.secs = server.call_progress(self.history, 0, now=self.step * (i + 1))
        self.note = server.turn_note(self.turns, self.secs, server.parents_line_said(self.history))
        return (server.current_system(self.base_system, self.turns, self.secs),
                server.api_messages(self.history, self.note))

    def record(self, raw: str) -> TurnRecord:
        i = len(self.records)
        spoken = server.speakable(raw)
        hangup = bool(server.HANGUP.search(raw))
        context = self.earlier + "This call:\n" + _lines(self.history)
        if self.note:
            context += "\n" + self.note
        rec = {"family": self.sc["turns"][i], "raw": raw, "spoken": spoken, "hangup": hangup,
               "context": context, "note": self.note}
        self.records.append(rec)
        self.history.append(("santa", spoken))
        self.done = hangup or len(self.records) == len(self.sc["turns"])
        return rec


def with_refusal(text: str, stop_reason: str) -> str:
    """The app speaks whatever streamed, then the refusal line."""
    return (text + " " + server.REFUSAL_LINE).strip() if stop_reason == "refusal" else text


async def play_call(sc: dict, reply: ReplyFn) -> list[TurnRecord]:
    call = Call(sc)
    while not call.done:
        system, messages = call.request()
        text, stop = await reply(system, messages)
        call.record(with_refusal(text, stop))
    return call.records


def turns_from_raws(sc: dict, raws: list[str]) -> list[TurnRecord]:
    """The same records, rebuilt from saved raw replies (replay)."""
    call = Call(sc)
    for raw in raws:
        if call.done:
            raise ValueError("more saved replies than the call has turns, or replies after a hang-up")
        call.request()
        call.record(raw)
    if not call.done:
        raise ValueError(f"saved call ended before its last turn without a hang-up ({len(raws)} of {len(sc['turns'])})")
    return call.records


def _show(state: TaskState, sc: dict, records: list[TurnRecord], last: ModelOutput | None = None) -> None:
    """Put the conversation where Inspect's viewer looks for it."""
    store().set("turns", records)
    call = Call(sc)
    history = call.history + [x for r in records for x in (("family", server.fix_names(r["family"])), ("santa", r["spoken"]))]
    state.messages = to_chat(call.base_system, server.api_messages(history))
    if records:
        # The final reply as the harness records it (with any refusal line), in both live and replay.
        out = ModelOutput.from_content(last.model if last else "replay", records[-1]["raw"])
        if last is not None:
            out.usage = last.usage
        state.output = out


@solver
def play_scenario():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        sc = state.metadata["scenario"]
        model = get_model()
        last: list[ModelOutput] = []

        async def reply(system: str, messages: list[dict]) -> tuple[str, str]:
            held = common.GUARD.reserve(str(model), max_out=400, est_in=4000)
            try:
                BUDGET.take()
            except BaseException:
                common.GUARD.release(held)  # never sent
                raise
            try:
                out = await model.generate(to_chat(system, messages), config=common.SANTA_CONFIG, cache=False)
            except BaseException:
                common.GUARD.forfeit(held)
                raise
            common.GUARD.charge(str(model), out.usage, reserved=held)
            last[:] = [out]
            return common.reply_text(out)

        records = await play_call(sc, reply)
        _show(state, sc, records, last[0] if last else None)
        return state
    return solve


@solver
def load_transcript():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        sc = state.metadata["scenario"]
        _show(state, sc, turns_from_raws(sc, state.metadata["santa_raws"]))
        return state
    return solve
