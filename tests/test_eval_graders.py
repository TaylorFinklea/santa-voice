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
