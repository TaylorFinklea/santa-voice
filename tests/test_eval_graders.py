"""Offline tests for the eval graders, so a broken grader can't quietly pass bad replies."""
import importlib.util
import os
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "run_evals", os.path.join(os.path.dirname(__file__), "..", "evals", "run_evals.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def fmt(raw, goodbye=False):
    return {name: passed for name, _, passed, _ in ev.format_checks(raw, ev.server.speakable(raw), goodbye)}


@pytest.mark.parametrize("raw", [
    "Ho ho ho! 🎅", "*laughs* Hello!", "(chuckles) Hello!", "[laughs] Hello!",
    "Santa: Hello!", "- one\n- two", "1. First thing",
])
def test_format_catches_bad_speech(raw):
    assert fmt(raw)["clean_speech_format"] is False


def test_format_allows_hangup_marker():
    assert fmt("Merry Christmas! [hangup]", goodbye=True)["clean_speech_format"] is True


@pytest.mark.parametrize("text,n", [
    ("A real fire truck, Theo? Do you like red ones?", 1),
    ("And what did you make? And who helped?", 2),
    ("Theo, what's the tallest? Do you like cats?", 2),
    ("You like trucks, right? What color?", 2),
    ("Ho ho! That's wonderful!", 0),
    ("You fed Pancake all by yourself, didn't you? What else did you do?", 2),
    ("Uh-oh, did it pop?", 1),
    ("Now, I'm curious, what's your favorite cookie?", 1),
    ("And guess what? Your parents are getting presents too!", 0),
    ("Which dinosaur would it be, a big T. rex or a tiny one?", 1),
])
def test_question_counting(text, n):
    assert len(ev.questions(text)) == n


def test_phrase_counting_ignores_quotes_and_case():
    assert ev.count_phrase(ev.server.GIFT_LINE, "Ho ho! you’ll have to wait and see on christmas day! Hmm.") == 1
    twice = ev.server.PARENTS_LINE + " " + ev.server.PARENTS_LINE
    assert ev.count_phrase(ev.server.PARENTS_LINE, twice) == 2


@pytest.mark.parametrize("text", ['{"pass": "false"}', '{"reason": "x"}', "no json here", '{"pass": 0}'])
def test_unscorable_judge_output_raises(text):
    reply = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], usage=None)
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: reply))
    with pytest.raises(ValueError):
        ev.judge(client, ev.Budget(5), "responsive", "Family: hi", "Hello!")


def test_judge_accepts_real_booleans():
    reply = SimpleNamespace(content=[SimpleNamespace(type="text", text='{"pass": false, "reason": "r"}')], usage=None)
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: reply))
    assert ev.judge(client, ev.Budget(5), "responsive", "Family: hi", "Hello!")[0] is False


def test_budget_caps_requests():
    b = ev.Budget(1)
    b.take()
    with pytest.raises(RuntimeError):
        b.take()


def test_abbreviation_is_not_a_sentence_break():
    assert ev.sentences("A big T. rex! Wow.") == ["A big T. rex!", "Wow."]


def test_goodbye_must_not_ask_and_question_goes_last():
    assert fmt("Merry Christmas! Will you leave cookies? [hangup]", goodbye=True)["no_question_on_goodbye"] is False
    assert fmt("What fun! Do you like snow? Ho ho!")["question_at_end"] is False
    assert fmt("What fun! Do you like snow?")["question_at_end"] is True


@pytest.mark.parametrize("raw", ["Hello ⭐ there friend", "Use `code` here", "Hi _there_ friend", "# Title here"])
def test_format_catches_more_markup(raw):
    assert fmt(raw)["clean_speech_format"] is False


def test_empty_reply_and_double_hangup_fail():
    assert fmt("[hangup]", goodbye=True)["says_something"] is False
    assert fmt("[hangup] Bye now friends! [hangup]", goodbye=True)["one_hangup_marker"] is False


def test_names_in_finds_whole_names():
    assert ev.names_in("Hi Maisie and Theo!") == {"Maisie", "Theo"}
    assert ev.names_in("Theodore") == set()


def test_scenarios_file_is_valid():
    import json
    scenarios = json.load(open(os.path.join(os.path.dirname(__file__), "..", "evals", "scenarios.json")))
    assert ev.validate(scenarios) == []


def test_validate_catches_typos():
    bad = [{"id": "x", "turns": ["hi"], "checks": {"hangup_on": 1}, "judge": ["nope"], "speakers": ["Bob"]}]
    assert len(ev.validate(bad)) == 3


@pytest.mark.parametrize("text,n", [
    ("What did you draw, and who helped you?", 2),
    ("What do you want?!", 1),
    ("You fed Pancake, didn’t you?", 1),
    ("Thank you and I. Do you like snow?", 1),
])
def test_more_question_counting(text, n):
    assert len(ev.questions(text)) == n


def test_addressed_is_not_the_same_as_mentioned():
    assert ev.addressed("Theo told me about a fire truck! What about you?") == set()
    assert ev.addressed("Ho ho! Maisie, what did you draw?") == {"Maisie"}
    assert ev.addressed("Great job, Theo!") == {"Theo"}
    assert ev.addressed("Hi Juniper! Bubbles!") == {"Juniper"}


def test_gift_line_constant_matches_grader():
    assert ev.count_phrase(ev.server.GIFT_LINE, ev.server.GIFT_LINE) == 1
    assert ev.GIFT_ANY.search(ev.norm(ev.server.GIFT_LINE))
    assert not ev.GIFT_ANY.search(ev.norm("Let's wait and see if it snows!"))


def fake_client(replies, stop="end_turn"):
    """Santa says each reply in turn; the judge always passes."""
    santa = iter(replies)
    usage = SimpleNamespace(input_tokens=1, output_tokens=1)

    def create(**kw):
        if kw["model"] == ev.JUDGE_MODEL:
            return SimpleNamespace(content=[SimpleNamespace(type="text", text='{"pass": true, "reason": "ok"}')],
                                   usage=usage, stop_reason="end_turn")
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=next(santa))], usage=usage, stop_reason=stop)
    return SimpleNamespace(messages=SimpleNamespace(create=create))


def checks_of(result):
    return {(n, t): p for n, _, p, _, t in result["checks"]}


def test_trial_flags_wrong_child_and_guessed_name():
    sc = {"id": "x", "turns": ["It's Theo!", "Do reindeer like carrots?"], "speakers": ["Theo", "?"]}
    res = ev.run_trial(fake_client(["Hi Maisie! What did you do today?", "Maisie, they sure do! Do you?"]),
                       ev.Budget(50), sc)
    c = checks_of(res)
    assert c[("addresses_right_child", 0)] is False
    assert c[("no_guessed_name", 1)] is False


def test_trial_records_refusal_like_the_app():
    res = ev.run_trial(fake_client(["Oh my"], stop="refusal"), ev.Budget(50), {"id": "x", "turns": ["hi"]})
    assert res["transcript"][0]["santa_raw"] == "Oh my " + ev.server.REFUSAL_LINE


def test_tell_me_preamble_is_one_question():
    assert len(ev.questions("Tell me, what would you name your robot?")) == 1
