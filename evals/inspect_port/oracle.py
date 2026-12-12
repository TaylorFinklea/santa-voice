"""Test-only oracle: what the original harness decides and sends for a given conversation.

It runs the original `run_trial` with a scripted client that replays stored Santa replies, and records
every judge call. The Inspect scorers never use this; the tests use it to prove the scorers give the
same verdicts and send the same judge requests, and `compare.rejudge` uses it to re-judge with the
original code.
"""
from dataclasses import dataclass
from types import SimpleNamespace

from evals.inspect_port.common import ev


@dataclass
class JudgeCall:
    name: str
    critical: bool
    turn: int
    context: str
    reply: str
    system: str
    user: str


@dataclass
class TrialPlan:
    transcript: list[dict]
    checks: list[tuple[str, bool, bool, str, int]]  # non-judge checks, as run_trial makes them
    judges: list[JudgeCall]


_PASS = '{"pass": true, "reason": "oracle"}'
_JUDGE_SYSTEM = "You grade one reply from an AI playing Santa"
_CONTEXT = "\n\nConversation so far:\n"
_REPLY = "\n\nSanta's reply to grade:\n"


def _response(text):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(input_tokens=0, output_tokens=0), stop_reason="end_turn")


def judge_request(name: str, context: str, reply: str) -> tuple[str, str]:
    """The (system, user) the original `judge()` sends for these arguments, captured without a network."""
    sent = []

    def create(**kw):
        sent.append((kw["system"], kw["messages"][0]["content"]))
        return _response(_PASS)
    ev.judge(SimpleNamespace(messages=SimpleNamespace(create=create)), ev.Budget(5), name, context, reply)
    return sent[0]


def _parse(system: str, user: str) -> tuple[str, str, str]:
    """Recover judge(name, context, reply) from one request, and prove it by rebuilding the request."""
    name = next((n for n, (_, rubric) in ev.JUDGES.items() if user.startswith(f"Rubric: {rubric}\n\n")), None)
    if name is None or _CONTEXT not in user or _REPLY not in user:
        raise ValueError("unrecognised judge request")
    head, reply = user.rsplit(_REPLY, 1)
    context = head.split(_CONTEXT, 1)[1]
    if judge_request(name, context, reply) != (system, user):
        raise ValueError(f"judge request for {name} doesn't round-trip")
    return name, context, reply


def plan_trial(sc: dict, santa_raws: list[str]) -> TrialPlan:
    """Run the original run_trial on stored Santa replies; record its checks and every judge request.

    Nothing in run_evals is patched: judge requests are read off the scripted client and parsed back
    into judge() arguments, so the oracle is safe to use alongside other harness code.
    """
    raws = iter(santa_raws)
    judged: list[tuple[str, str]] = []

    def create(**kw):
        if str(kw.get("system", "")).startswith(_JUDGE_SYSTEM):
            judged.append((kw["system"], kw["messages"][0]["content"]))
            return _response(_PASS)
        return _response(next(raws))

    result = ev.run_trial(SimpleNamespace(messages=SimpleNamespace(create=create)), ev.Budget(10_000), sc)
    if len(result["transcript"]) != len(santa_raws):
        raise ValueError(f"{len(santa_raws) - len(result['transcript'])} unused Santa replies (the call ended early)")
    judge_checks = [c for c in result["checks"] if c[0] in ev.JUDGES]
    if len(judge_checks) != len(judged):
        raise ValueError("judge checks and judge requests out of step")
    judges = []
    for (name, critical, _, _, turn), (system, user) in zip(judge_checks, judged):
        parsed, context, reply = _parse(system, user)
        if parsed != name:
            raise ValueError(f"judge order mismatch: {name} vs {parsed}")
        judges.append(JudgeCall(name, critical, turn, context, reply, system, user))
    return TrialPlan(transcript=result["transcript"],
                     checks=[c for c in result["checks"] if c[0] not in ev.JUDGES],
                     judges=judges)
