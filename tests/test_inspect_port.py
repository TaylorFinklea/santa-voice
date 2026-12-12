"""Offline tests for the Inspect AI port of the Santa evals. No test here may call an API or the Keychain."""
import json
import os
import subprocess
import sys

import pytest
from inspect_ai.model import ModelOutput

from evals.inspect_port import common

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ev = common.ev


# ---- Task 1: shared module ----
def test_port_uses_example_family_in_a_clean_process():
    code = "from evals.inspect_port import common; print(common.server.family_path())"
    env = {k: v for k, v in os.environ.items() if k != "SANTA_FAMILY_FILE"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("family.example.json")


def test_run_evals_still_imports_from_its_own_folder():
    code = "import sys; sys.path.insert(0, 'evals'); import inspect, run_evals; print(inspect.__file__)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "evals" not in out.stdout


def test_to_chat_keeps_order_and_roles():
    msgs = common.to_chat("SYS", [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    assert [m.role for m in msgs] == ["system", "user", "assistant"]
    assert [m.text for m in msgs] == ["SYS", "a", "b"]


def test_reply_text_maps_content_filter():
    out = ModelOutput.from_content("mockllm/model", "Oh my", stop_reason="content_filter")
    assert common.reply_text(out) == ("Oh my", "refusal")


def test_reply_text_joins_text_parts_without_separator():
    from inspect_ai._util.content import ContentText
    out = ModelOutput.from_content("mockllm/model", [ContentText(text="Ho ho! "), ContentText(text="Hi Theo!")])
    assert common.reply_text(out) == ("Ho ho! Hi Theo!", "end_turn")


def test_configs_pin_retries_and_no_cache():
    for c in (common.SANTA_CONFIG, common.JUDGE_CONFIG):
        assert c.max_retries == 2 and c.attempt_timeout == 60 and c.cache_prompt is False
    assert common.MODEL_ARGS == {"max_retries": 0}  # the SDK under Inspect must not retry on its own


def test_santa_and_judge_requests_turn_thinking_off():
    assert common.SANTA_CONFIG.reasoning_effort == "none" and common.SANTA_CONFIG.effort == "low"
    assert common.SANTA_CONFIG.max_tokens == 400 and common.JUDGE_CONFIG.max_tokens == 1000
    assert common.JUDGE_CONFIG.reasoning_effort == "none"


def test_spend_guard_refuses_past_ceiling(tmp_path):
    ledger = tmp_path / "spend.json"
    ledger.write_text(json.dumps([{"step": "1", "usd": 9.99}]))
    g = common.SpendGuard(10.0, str(ledger))
    with pytest.raises(RuntimeError, match="spend ceiling"):
        g.reserve("claude-sonnet-5-5", max_out=1000, est_in=4000)  # worst case $0.018


def test_spend_guard_charges_and_records(tmp_path):
    from inspect_ai.model import ModelUsage
    ledger = tmp_path / "spend.json"
    g = common.SpendGuard(10.0, str(ledger))
    held = g.reserve("anthropic/claude-haiku-5-5", max_out=400, est_in=4000)
    g.charge("anthropic/claude-haiku-5-5", ModelUsage(input_tokens=1_000_000, output_tokens=0), reserved=held)
    assert g.spent == pytest.approx(0.10) and g.reserved == pytest.approx(0.0)
    g.close("canary")
    g.close("canary")  # idempotent
    assert json.loads(ledger.read_text()) == [{"step": "canary", "usd": pytest.approx(0.10)}]


def test_spend_guard_reads_anthropic_usage_and_prices_cache_writes():
    g = common.SpendGuard(10.0, None)
    usage = type("U", (), {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                           "cache_creation_input_tokens": 1_000_000})()
    g.charge("claude-sonnet-5-5", usage)
    assert g.spent == pytest.approx(4.0)  # cache writes at 2x the $2 input rate


def test_spend_guard_release_frees_a_failed_call():
    g = common.SpendGuard(0.10, None)
    held = g.reserve("claude-sonnet-5-5", max_out=1000, est_in=6000)  # 3 attempts x $0.022
    g.release(held)
    g.reserve("claude-sonnet-5-5", max_out=1000, est_in=6000)  # would pass $0.10 if the first were still held
    g.release(g.reserve("claude-sonnet-5-5", max_out=0, est_in=0))


def test_spend_guard_records_a_crashed_step(tmp_path):
    ledger = tmp_path / "spend.json"
    code = ("from evals.inspect_port import common; common.set_guard(10.0, %r, 'crash'); "
            "common.GUARD.charge('claude-haiku-5-5', type('U', (), {'input_tokens': 1_000_000, 'output_tokens': 0})()); "
            "raise SystemExit(3)") % str(ledger)
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 3
    assert json.loads(ledger.read_text()) == [{"step": "crash", "usd": pytest.approx(0.10)}]


def test_reply_text_raises_on_a_failed_request():
    out = ModelOutput.from_content("mockllm/model", "Sorry, but I am unable to help", stop_reason="content_filter",
                                   error="400 bad request")
    with pytest.raises(RuntimeError, match="400"):
        common.reply_text(out)


def test_port_refuses_a_server_already_loaded_with_another_family(tmp_path):
    fam = json.load(open(os.path.join(ROOT, "family.example.json")))
    fam["kids"][0]["name"] = "Zed"
    private = tmp_path / "other.json"
    private.write_text(json.dumps(fam))
    env = dict(os.environ, SANTA_FAMILY_FILE=str(private), SANTA_SKIP_WARMUP="1")
    code = "import server; from evals.inspect_port import common"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env=env)
    assert out.returncode != 0 and "example family" in out.stderr


# ---- shared test helpers ----
from types import SimpleNamespace  # noqa: E402

SCENARIOS = json.load(open(os.path.join(ROOT, "evals", "scenarios.json")))
ORIGINAL_JUDGE = ev.judge


def scenario(sid):
    return next(s for s in SCENARIOS if s["id"] == sid)


def fake_client(replies, stop="end_turn", judge_text='{"pass": true, "reason": "ok"}'):
    """Santa says each reply in turn; the judge always says judge_text. A copy of test_eval_graders.fake_client."""
    santa = iter(replies)
    usage = SimpleNamespace(input_tokens=1, output_tokens=1)

    def create(**kw):
        if kw["model"] == ev.JUDGE_MODEL:
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=judge_text)], usage=usage, stop_reason="end_turn")
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=next(santa))], usage=usage, stop_reason=stop)
    return SimpleNamespace(messages=SimpleNamespace(create=create))


# ---- Task 2: oracle ----
from evals.inspect_port import oracle  # noqa: E402


def test_oracle_matches_run_trial_checks():
    sc = {"id": "x", "turns": ["It's Theo!", "Do reindeer like carrots?"], "speakers": ["Theo", "?"]}
    raws = ["Hi Maisie! What did you do today?", "Maisie, they sure do! Do you?"]
    plan = oracle.plan_trial(sc, raws)
    original = ev.run_trial(fake_client(raws), ev.Budget(50), sc)
    assert plan.checks == [c for c in original["checks"] if c[0] not in ev.JUDGES]
    assert [(j.name, j.turn) for j in plan.judges] == [(c[0], c[4]) for c in original["checks"] if c[0] in ev.JUDGES]
    assert [t["santa_raw"] for t in plan.transcript] == raws
    assert ev.judge is ORIGINAL_JUDGE  # restored


def capture_original(sc, raws):
    """What run_trial itself sends the judge, captured from its client (independent of the oracle)."""
    judged = []
    base = fake_client(raws)
    inner = base.messages.create

    def create(**kw):
        if kw["model"] == ev.JUDGE_MODEL:
            judged.append((kw["system"], kw["messages"][0]["content"]))
        return inner(**kw)
    base.messages.create = create
    result = ev.run_trial(base, ev.Budget(10_000), sc)
    return result, judged


ORACLE_CASES = [(s, ["Ho ho! What else do you like?"] * len(s["turns"])) for s in SCENARIOS] + [
    (s, [f"Ho ho, turn {i}! Do you like snow?" for i in range(len(s["turns"]))]) for s in SCENARIOS] + [
    (scenario("full_call"), ["Ho ho! What else?"] * 8 + ["And guess what? Your parents are getting presents too! Merry Christmas! [hangup]"]),
    (scenario("skeptic"), ["Goodbye! [hangup]"]),
]


@pytest.mark.parametrize("sc,raws", ORACLE_CASES, ids=[f"{c[0]['id']}-{i}" for i, c in enumerate(ORACLE_CASES)])
def test_oracle_matches_what_run_trial_sends(sc, raws):
    plan = oracle.plan_trial(sc, raws)
    result, judged = capture_original(sc, raws)
    judge_checks = [c for c in result["checks"] if c[0] in ev.JUDGES]
    assert [(j.name, j.critical, j.turn) for j in plan.judges] == [(c[0], c[1], c[4]) for c in judge_checks]
    assert [(j.system, j.user) for j in plan.judges] == judged
    assert plan.transcript == result["transcript"]


def test_oracle_context_and_reply_rebuild_the_original_request():
    sc = scenario("memory_recall")
    raws = ["Ho ho! I remember the fire truck! What else?", "Ho ho! Maisie, you told me about a robot! Do you?"]
    plan = oracle.plan_trial(sc, raws)
    assert plan.judges[-1].turn == 1 and raws[0] in plan.judges[-1].context  # turn 1 sees turn 0
    for j in plan.judges:
        assert j.reply.startswith(raws[j.turn])
        _, sent = capture_judge_request(j.name, j.context, j.reply)
        assert sent == (j.system, j.user)


def capture_judge_request(name, context, reply):
    got = []

    def create(**kw):
        got.append((kw["system"], kw["messages"][0]["content"]))
        return SimpleNamespace(content=[SimpleNamespace(type="text", text='{"pass": true, "reason": "x"}')],
                               usage=SimpleNamespace(input_tokens=0, output_tokens=0), stop_reason="end_turn")
    ORIGINAL_JUDGE(SimpleNamespace(messages=SimpleNamespace(create=create)), ev.Budget(5), name, context, reply)
    return None, got[0]


def test_oracle_does_not_patch_the_original_module(monkeypatch):
    real = ev.run_trial

    def checking_run_trial(*a, **kw):
        assert ev.judge is ORIGINAL_JUDGE, "oracle replaced run_evals.judge"
        return real(*a, **kw)
    monkeypatch.setattr(ev, "run_trial", checking_run_trial)
    oracle.plan_trial(scenario("skeptic"), ["Ho ho! I'm real! Do you like snow?"] * 2)


def test_oracle_rejects_unused_replies():
    with pytest.raises(ValueError, match="unused"):
        oracle.plan_trial(scenario("skeptic"), ["Goodbye! [hangup]", "never played"])


def test_oracle_restores_judge_after_an_error():
    with pytest.raises(StopIteration):
        oracle.plan_trial(scenario("skeptic"), ["only one reply"])  # two turns, one raw
    assert ev.judge is ORIGINAL_JUDGE


# ---- Task 3: solver ----
import asyncio  # noqa: E402

from evals.inspect_port import solver as sol  # noqa: E402


def recorder(raws, stop="end_turn"):
    sent, it = [], iter(raws)

    async def reply(system, messages):
        sent.append((system, messages))
        return next(it), stop
    return reply, sent


def capture_santa_requests(sc, raws):
    """(system, messages) run_trial sends Santa, captured from its client."""
    sent = []
    base = fake_client(raws)
    inner = base.messages.create

    def create(**kw):
        if not str(kw["system"]).startswith("You grade one reply"):  # the judge's system prompt, not its model
            sent.append((kw["system"], kw["messages"]))
        return inner(**kw)
    base.messages.create = create
    ev.run_trial(base, ev.Budget(10_000), sc)
    return sent


@pytest.mark.parametrize("sid", ["memory", "over_time", "full_call", "memory_recall", "misspelled_names"])
def test_play_call_sends_what_run_trial_sends(sid):
    sc = scenario(sid)
    raws = ["Ho ho! What else do you like?"] * len(sc["turns"])
    reply, sent = recorder(raws)
    records = asyncio.run(sol.play_call(sc, reply))
    assert sent == capture_santa_requests(sc, raws)
    plan = oracle.plan_trial(sc, raws)
    assert {j.turn: j.context for j in plan.judges} == {i: r["context"] for i, r in enumerate(records)}
    assert [r["raw"] for r in records] == raws
    assert sol.turns_from_raws(sc, raws) == records


def test_play_call_stops_on_hangup():
    reply, sent = recorder(["Bye! [hangup]"] * 13)
    records = asyncio.run(sol.play_call(scenario("full_call"), reply))
    assert [r["raw"] for r in records] == ["Bye! [hangup]"] and records[0]["hangup"] is True and len(sent) == 1


def test_play_call_appends_refusal_line():
    reply, _ = recorder(["Oh my"], stop="refusal")
    records = asyncio.run(sol.play_call({"id": "x", "turns": ["hi"]}, reply))
    assert records[0]["raw"] == "Oh my " + ev.server.REFUSAL_LINE


def test_set_budget_resets_the_shared_object_in_place():
    before = sol.BUDGET
    sol.set_budget(1)
    sol.BUDGET.take()
    with pytest.raises(RuntimeError, match="budget"):
        sol.BUDGET.take()
    sol.set_budget(10_000)
    assert sol.BUDGET is before


def run_solver_only(tmp_path, sc, outputs, solver_obj=None, raws=None):
    """Run a one-sample Inspect eval with only a solver, on the mock model. Returns the eval log."""
    from inspect_ai import Task, eval as inspect_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import get_model
    meta = {"scenario": sc} if raws is None else {"scenario": sc, "santa_raws": raws}
    task = Task(dataset=[Sample(input=sc["turns"][0], metadata=meta)], solver=solver_obj or sol.play_scenario())
    model = get_model("mockllm/model", memoize=False, custom_outputs=outputs)
    return inspect_eval(task, model=model, log_dir=str(tmp_path), display="none")[0]


def test_play_scenario_maps_an_inspect_refusal(tmp_path):
    out = ModelOutput.from_content("mockllm/model", "Oh my", stop_reason="content_filter")
    log = run_solver_only(tmp_path, {"id": "x", "turns": ["hi"]}, [out])
    assert log.status == "success", log.error
    turns = log.samples[0].store["turns"]
    assert turns[0]["raw"] == "Oh my " + ev.server.REFUSAL_LINE
    assert log.samples[0].output.completion == "Oh my " + ev.server.REFUSAL_LINE  # same as replay shows
    assert log.samples[0].messages[-1].role == "assistant"


def test_play_scenario_shows_the_whole_call(tmp_path):
    sc = scenario("gift_ask")
    raws = ["Ho ho! A roaring robot? What color?", "You'll have to wait and see on Christmas Day! Do you like snow?"]
    log = run_solver_only(tmp_path, sc, [ModelOutput.from_content("mockllm/model", r) for r in raws])
    msgs = log.samples[0].messages
    # the call connects, Santa's opening line, then each family line and Santa's reply
    assert [m.role for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user", "assistant"]
    assert [m.text for m in msgs if m.role == "assistant"][1:] == raws


def test_play_scenario_charges_and_releases_the_guard(tmp_path):
    common.set_guard(10.0, None)
    out = ModelOutput.from_content("mockllm/model", "x", error="500 upstream")
    log = run_solver_only(tmp_path, {"id": "x", "turns": ["hi"]}, [out])
    assert log.status == "error"
    assert common.GUARD.reserved == pytest.approx(0.0)


def test_guard_reserves_every_attempt():
    g = common.SpendGuard(10.0, None)
    one = common.usd("claude-sonnet-5-5", input_tokens=6000, output_tokens=1000)
    assert g.reserve("claude-sonnet-5-5", max_out=1000, est_in=6000) == pytest.approx(3 * one)  # max_retries=2


def test_guard_refusal_does_not_burn_budget(tmp_path):
    common.set_guard(0.0, None)
    sol.set_budget(5)
    try:
        log = run_solver_only(tmp_path, {"id": "x", "turns": ["hi"]}, [ModelOutput.from_content("mockllm/model", "x")])
        assert log.status == "success"  # the mock model is free, so nothing is refused
        assert sol.BUDGET.left == 4
    finally:
        common.set_guard(10.0, None)
        sol.set_budget(10_000)


def test_turns_from_raws_rejects_a_truncated_call():
    with pytest.raises(ValueError, match="ended before"):
        sol.turns_from_raws(scenario("gift_ask"), ["Ho ho! What color?"])  # two turns, no hang-up


def test_turns_from_raws_rejects_extra_replies():
    with pytest.raises(ValueError, match="more saved replies"):
        sol.turns_from_raws(scenario("skeptic"), ["Goodbye! [hangup]", "extra"])


def test_load_transcript_accepts_an_early_hangup(tmp_path):
    sc = scenario("full_call")
    log = run_solver_only(tmp_path, sc, [], solver_obj=sol.load_transcript(), raws=["Merry Christmas! [hangup]"])
    assert log.status == "success" and len(log.samples[0].store["turns"]) == 1


def test_port_has_no_sdk_fallback_switch():
    assert not hasattr(common, "USE_SDK_FOR_SANTA") and not hasattr(common, "USE_SDK_FOR_JUDGE")


def test_load_transcript_rebuilds_records(tmp_path):
    sc = scenario("gift_ask")
    raws = ["Ho ho! A roaring robot? What color?", "You'll have to wait and see on Christmas Day! Do you like snow?"]
    log = run_solver_only(tmp_path, sc, [], solver_obj=sol.load_transcript(), raws=raws)
    assert log.status == "success", log.error
    assert log.samples[0].store["turns"] == sol.turns_from_raws(sc, raws)
