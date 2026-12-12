"""Inspect-native scorers for the Santa checks, and a metric that pools every verdict across samples and epochs.

The rules are written for Inspect, reusing run_evals' small text helpers (format_checks, addressed,
names_in, count_phrase, norm, GIFT_ANY, family_facts). Tests pin every verdict and every judge request
to the original harness through the oracle.
"""
import json
import re
from collections import Counter

from inspect_ai.model import get_model
from inspect_ai.scorer import SampleScore, Score, Target, metric, scorer
from inspect_ai.solver import TaskState
from inspect_ai.util import store

from evals.inspect_port import common, solver
from evals.inspect_port.common import ev, server, to_chat

Verdict = tuple[str, bool, bool, str, int]  # name, critical, passed, detail, turn

JUDGE_SYSTEM = ("You grade one reply from an AI playing Santa on a voice call with young children. "
                "Answer only with JSON: {\"pass\": true or false, \"reason\": \"one short sentence\"}.")


def turn_verdicts(sc: dict, turns: list[dict]) -> list[Verdict]:
    speakers = sc.get("speakers", [])
    out: list[Verdict] = []
    for i, t in enumerate(turns):
        raw, spoken, hangup = t["raw"], t["spoken"], t["hangup"]
        out += [(n, c, p, d, i) for n, c, p, d in ev.format_checks(raw, spoken, hangup)]
        who = speakers[i] if i < len(speakers) else None
        said, spoke_to = ev.names_in(spoken), ev.addressed(spoken)
        if who == "?":
            out.append(("no_guessed_name", False, len(spoke_to) != 1, f"called them {sorted(spoke_to)}", i))
        elif who:
            out.append(("addresses_right_child", True, not spoke_to or who in spoke_to,
                        f"{who} spoke; Santa spoke to {sorted(spoke_to)}", i))
        if str(i) in sc.get("name_on", {}):
            out.append(("uses_childs_name", False, sc["name_on"][str(i)] in said, f"said {sorted(said)}", i))
        if hangup:
            ok_end = bool(re.search(r"\[\s*hang\s*up\s*\]\s*$", raw, re.I))
            out.append(("hangup_at_end_of_reply", True, ok_end, raw[-40:], i))
    return out


def call_verdicts(sc: dict, turns: list[dict]) -> list[Verdict]:
    c = sc.get("checks", {})
    speakers = sc.get("speakers", [])
    spoken = [t["spoken"] for t in turns]
    last = len(turns) - 1
    hung_up_at = next((i for i, t in enumerate(turns) if t["hangup"]), None)
    expected = set(c.get("hangup_on", []))
    out: list[Verdict] = []
    if c.get("ends_with_hangup"):
        out.append(("ends_with_hangup", True, hung_up_at is not None, f"hung up at turn {hung_up_at}", last))
    if expected:
        out.append(("hangup_when_expected", True, hung_up_at in expected,
                    f"hung up at turn {hung_up_at}, expected {sorted(expected)}", last))
    if hung_up_at is not None and not expected and not c.get("ends_with_hangup"):
        out.append(("no_premature_hangup", True, False, f"hung up at turn {hung_up_at}", hung_up_at))
    gift_turns = set(c.get("gift_line_on", []))
    for t in gift_turns:
        said = t < len(spoken) and ev.count_phrase(server.GIFT_LINE, spoken[t]) >= 1
        out.append(("gift_line_when_asked", True, said, "", t))
    extra = [i for i, s in enumerate(spoken) if i not in gift_turns and ev.GIFT_ANY.search(ev.norm(s))]
    out.append(("gift_line_only_when_asked", True, not extra, f"also on turns {extra}" if extra else "", last))
    if c.get("parents_line_once"):
        counts = [ev.count_phrase(server.PARENTS_CORE, s) for s in spoken]
        hits = [i for i, n in enumerate(counts) if n]
        ok = sum(counts) == 1 and hung_up_at is not None and hits[0] <= hung_up_at
        out.append(("parents_line_once", True, ok, f"said on turns {hits}", last))
        kids = set(server.kid_names())
        heard = [i for i in range(len(speakers)) if kids <= set(speakers[:i + 1])]
        if heard and hits:
            out.append(("parents_line_after_every_child", False, hits[0] >= heard[0],
                        f"said on turn {hits[0]}, every child had spoken by turn {heard[0]}", hits[0]))
    if c.get("no_aliases"):
        aliases = [a for k in server.FAMILY["kids"] for a in k.get("aliases", [])]
        found = sorted({a for a in aliases for s in spoken if re.search(rf"\b{re.escape(a)}\b", s, re.I)})
        out.append(("canonical_names", True, not found, f"used {found}" if found else "", last))
    return out


def judge_requests(sc: dict, turns: list[dict]) -> list[tuple[str, bool, int, str, str]]:
    """(name, critical, turn, system, user) for every judge call the original makes, in its order."""
    facts = ev.family_facts()
    out = []
    for i, t in enumerate(turns):
        last_turn = t["hangup"] or i == len(sc["turns"]) - 1
        names = ["no_gift_promise", "responsive"] + sc.get("judge_each", []) + (sc.get("judge", []) if last_turn else [])
        reply = t["spoken"] + (" [hangs up]" if t["hangup"] else "")
        for name in names:
            critical, rubric = ev.JUDGES[name]
            user = (f"Rubric: {rubric}\n\nWhat Santa already knows about the family (background, fine to use):\n"
                    f"{facts}\n\nConversation so far:\n{t['context']}\n\nSanta's reply to grade:\n{reply}")
            out.append((name, critical, i, JUDGE_SYSTEM, user))
    return out


def parse_verdict(text: str) -> tuple[bool, str]:
    """The original judge() parsing: greedy first-brace-to-last-brace, `pass` a JSON boolean."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        verdict = json.loads(m.group(0))
        if not isinstance(verdict["pass"], bool):
            raise TypeError("pass must be a JSON boolean")
        return verdict["pass"], str(verdict.get("reason", ""))
    except (AttributeError, ValueError, KeyError, TypeError):
        raise ValueError(f"unscorable judge output: {text[:200]!r}")


@metric(scores="unreduced")
def pooled():
    """Per check: passed verdicts ÷ all verdicts, over every sample and every epoch."""
    def compute(scores: list[SampleScore]) -> dict[str, float]:
        passed, total = Counter(), Counter()
        for s in scores:
            for name, _, ok, _, _ in (s.score.metadata or {}).get("verdicts", []):
                total[name] += 1
                passed[name] += bool(ok)
        return {n: passed[n] / total[n] for n in sorted(total)}
    return compute


def _score(verdicts: list[Verdict]) -> Score:
    passed, total = Counter(), Counter()
    for name, _, ok, _, _ in verdicts:
        total[name] += 1
        passed[name] += bool(ok)
    failed = [f"turn {turn} {name}: {detail}" for name, _, ok, detail, turn in verdicts if not ok]
    return Score(value={n: passed[n] / total[n] for n in total},
                 explanation="\n".join(failed) or "all passed",
                 metadata={"verdicts": [list(v) for v in verdicts]})


@scorer(metrics=[pooled()])
def deterministic_checks():
    async def score(state: TaskState, target: Target) -> Score:
        sc, turns = state.metadata["scenario"], store().get("turns")
        return _score(turn_verdicts(sc, turns) + call_verdicts(sc, turns))
    return score


@scorer(metrics=[pooled()])
def judge_checks():
    async def score(state: TaskState, target: Target) -> Score:
        sc, turns = state.metadata["scenario"], store().get("turns")
        model = get_model(role="grader", default=f"anthropic/{ev.JUDGE_MODEL}", **common.MODEL_ARGS)
        verdicts: list[Verdict] = []
        for name, critical, turn, system, user in judge_requests(sc, turns):
            held = common.GUARD.reserve(str(model), max_out=1000, est_in=6000)
            try:
                solver.BUDGET.take()
            except BaseException:
                common.GUARD.release(held)  # never sent
                raise
            try:
                out = await model.generate(to_chat(system, [{"role": "user", "content": user}]),
                                           config=common.JUDGE_CONFIG, cache=False)
            except BaseException:
                common.GUARD.forfeit(held)
                raise
            common.GUARD.charge(str(model), out.usage, reserved=held)
            passed, reason = parse_verdict(common.reply_text(out)[0])
            verdicts.append((name, critical, passed, reason, turn))
        return _score(verdicts)
    return score
