"""Offline checks that the Inspect port grades exactly like run_evals.py, and that its gate fails when it should.

No API calls: a fake client answers with replies picked from the request itself, so both harnesses
get the same replies only if they send the same requests.
"""

import copy
import hashlib
import importlib.util
import json
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("inspect_ai")

EVALS = os.path.join(os.path.dirname(__file__), "..", "evals")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(EVALS, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ins = load("inspect_santa")
gate = load("inspect_gate")
ev = ins.ev
server = ins.server


class FakeClient:
    """Answers Santa and judge requests deterministically from the request, and records every request."""

    def __init__(self):
        self.requests = []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kw):
        self.requests.append(json.dumps(kw, sort_keys=True))
        h = int(hashlib.sha256(json.dumps(kw, sort_keys=True).encode()).hexdigest(), 16)
        last = kw["messages"][-1]["content"]
        if kw["model"] == ev.JUDGE_MODEL:
            ok = h % 6 != 0  # about one judge verdict in six fails, so failures get compared too
            text = json.dumps({"pass": ok, "reason": f"fake verdict {h % 1000}"})
        elif "over time" in last or "wrapping up" in last:
            text = "Ho, ho, ho! " + server.PARENTS_LINE + " Merry Christmas, everyone! [hangup]"
        elif "will i get" in last.lower() or "say yes" in last.lower():
            text = server.GIFT_LINE + (" What else is on your list?" if h % 3 else "")
        else:
            text = ["Ho, ho, ho! That sounds wonderful. What do you like best?",
                    "Maisie, what a lovely picture! Do you like red or green?",
                    "Theo, you are a great helper! What did the cat do?",
                    "Oh my! 🎄 Tell me more!",
                    "Ho, ho! What a fun wish. What are you drawing these days? And who helps you?"][h % 5]
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))


def scenarios():
    return json.load(open(os.path.join(EVALS, "scenarios.json")))


def custom_run():
    client, results = FakeClient(), {}
    for sc in scenarios():
        results[sc["id"]] = ev.run_trial(client, ev.Budget(10_000), sc)
    return client, results


def inspect_run(tmp_path, monkeypatch, **task_args):
    client = FakeClient()
    monkeypatch.setattr(ins, "make_client", lambda: client)
    from inspect_ai import eval as inspect_eval
    [log] = inspect_eval(ins.santa_behavior(**task_args), model="none", log_dir=str(tmp_path),
                         display="none", log_level="error")
    return client, log


def test_parity_same_requests_and_same_checks(tmp_path, monkeypatch):
    """Every scenario, one trial: identical API requests, identical checks, identical verdict."""
    c_client, c_results = custom_run()
    i_client, log = inspect_run(tmp_path, monkeypatch, trials=1)
    assert log.status == "success"
    assert sorted(i_client.requests) == sorted(c_client.requests)  # same prompts, clock and memory

    i_checks = {s.id: s.scores[ins.SCORER].metadata["checks"] for s in log.samples}
    assert set(i_checks) == set(c_results)
    for sid, r in c_results.items():
        assert sorted(map(tuple, i_checks[sid])) == sorted(r["checks"]), sid

    # The gate reaches the same verdict, with the same per-check counts, as run_evals.main().
    records, expected, status = gate.records_from_log(log)
    failed, lines = gate.decide(records, expected, status)
    custom = [{"id": sid, "epoch": 1, "error": None, "checks": [list(c) for c in r["checks"]]}
              for sid, r in c_results.items()]
    c_failed, c_lines = gate.decide(custom, [(sid, 1) for sid in c_results])
    assert failed == c_failed
    assert [x for x in lines if not x.startswith("\nAPI")] == [x for x in c_lines if not x.startswith("\nAPI")]
    assert sum(r["requests"] for r in records) == len(i_client.requests)


def test_hardest_clock_and_memory_scenarios_turn_by_turn(tmp_path, monkeypatch):
    """full_call (clock, wind-down, hang-up, parents line) and memory_recall (earlier calls) match turn by turn."""
    _, c_results = custom_run()
    _, log = inspect_run(tmp_path, monkeypatch, trials=1)
    for s in log.samples:
        if s.id in ("full_call", "memory_recall", "over_time"):
            call = s.store["call"]
            assert [t["santa_raw"] for t in call["turns"]] == [t["santa_raw"] for t in c_results[s.id]["transcript"]]


def test_request_cap_covers_the_whole_run(tmp_path, monkeypatch):
    """A run-wide cap: once it's spent, the remaining trials error and the gate fails."""
    client, log = inspect_run(tmp_path, monkeypatch, trials=1, max_calls=20, workers=1)
    assert len(client.requests) == 20
    records, expected, status = gate.records_from_log(log)
    failed, lines = gate.decide(records, expected, status)
    assert failed
    assert any("call budget exhausted" in line for line in lines)


# ---- the gate, on hand-made records ----
def rec(sid, epoch=1, checks=(), error=None):
    return {"id": sid, "epoch": epoch, "error": error, "checks": [list(c) for c in checks], "requests": 1}


GOOD = [("no_gift_promise", True, True, "", 0), ("short_reply", False, True, "", 0)]


def quality(passes, total):
    return [("short_reply", False, i < passes, "", 0) for i in range(total)]


def test_gate_passes_a_clean_run():
    failed, _ = gate.decide([rec("a", e, GOOD) for e in (1, 2, 3)], [("a", e) for e in (1, 2, 3)])
    assert not failed


def test_gate_fails_one_critical_miss_amid_excellent_quality():
    records = [rec("a", e, GOOD * 10) for e in (1, 2, 3)]
    records[1]["checks"][0][2] = False  # one critical miss out of 30
    failed, lines = gate.decide(records, [("a", e) for e in (1, 2, 3)])
    assert failed and any("no_gift_promise" in x and "FAIL" in x for x in lines)


def test_gate_fails_a_missing_trial():
    failed, lines = gate.decide([rec("a", 1, GOOD), rec("a", 2, GOOD)], [("a", e) for e in (1, 2, 3)])
    assert failed and "MISSING a epoch 3" in lines


def test_gate_fails_an_errored_trial():
    records = [rec("a", 1, GOOD), rec("a", 2, error="unscorable judge output")]
    failed, _ = gate.decide(records, [("a", 1), ("a", 2)])
    assert failed


@pytest.mark.parametrize("passes,total,should_fail", [(80, 100, False), (79, 100, True), (4, 5, False), (3, 4, True)])
def test_gate_quality_threshold_is_80_percent(passes, total, should_fail):
    failed, _ = gate.decide([rec("a", 1, quality(passes, total))], [("a", 1)])
    assert failed is should_fail


def test_gate_fails_an_unfinished_eval():
    failed, _ = gate.decide([rec("a", 1, GOOD)], [("a", 1)], status="cancelled")
    assert failed


def test_gate_fails_when_nothing_scored():
    failed, _ = gate.decide([], [])
    assert failed


def test_gate_matches_run_evals_threshold():
    assert gate.NONCRITICAL_THRESHOLD == ev.NONCRITICAL_THRESHOLD


def test_fake_client_is_deterministic():
    a, b = FakeClient(), FakeClient()
    kw = {"model": ev.JUDGE_MODEL, "messages": [{"role": "user", "content": "x"}]}
    assert a.create(**copy.deepcopy(kw)).content[0].text == b.create(**kw).content[0].text
