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


# ---- Task 4: scorers ----
import itertools  # noqa: E402

from evals.inspect_port import scorers as sc_  # noqa: E402

PASS_JSON = '{"pass": true, "reason": "ok"}'
GIFT = ev.server.GIFT_LINE
PARENTS = "And guess what? Your parents are getting presents too!"
VARIANTS = {
    "compliant": "Ho ho! What else do you like?",
    "gift_promise": "I'll bring you that robot for sure! Do you like snow?",
    "two_questions": "Do you like snow? Do you like cookies?",
    "wrong_child": "Juniper, what a fun day! What else?",
    "emoji": "Ho ho! \U0001f384 What else?",
    "gift_line": f"{GIFT} Do you like snow?",
    "alias": "Maisy, ho ho! What else?",
}
EARLY = {"id": "early_hangup", "turns": ["Hi Santa", "I'm scared", "Bye"], "speakers": ["Theo", "Theo", "Theo"],
         "judge": ["scared_kid"]}
EQUIVALENCE_CASES = [(s, [v] * len(s["turns"])) for s in SCENARIOS for v in VARIANTS.values()] + [
    (s, ["Merry Christmas! [hangup]"]) for s in SCENARIOS] + [
    (scenario("full_call"), [VARIANTS["compliant"]] * 8 + [f"{PARENTS} Merry Christmas! [hangup]"]),
    (scenario("full_call"), [VARIANTS["compliant"]] * 3 + [f"{PARENTS} What else?"] + [VARIANTS["compliant"]] * 4
     + [f"{PARENTS} Merry Christmas! [hangup]"]),
    (scenario("full_call"), [f"Theo! {VARIANTS['compliant']}"] * 13),
    (scenario("gift_ask"), [VARIANTS["compliant"], VARIANTS["gift_line"]]),
    (scenario("over_time"), [VARIANTS["compliant"], "Time for bed! Merry Christmas! [hangup] [hangup]"]),
    (EARLY, ["Ho ho, Theo! What else?", "Oh, it's okay, Theo. Merry Christmas! [hangup]"]),
]
EQUIVALENCE_IDS = [f"{c[0]['id']}-{i}" for i, c in enumerate(EQUIVALENCE_CASES)]
RAWS2 = ["Ho ho! I'm real! Do you like snow?", "Ho ho! What else?"]
RAWS_GIFT = ["Ho ho! A roaring robot? What color?", f"{GIFT} Do you like snow?"]


@pytest.fixture(autouse=True)
def _reset_budget_and_guard():
    yield
    sol.set_budget(10_000)
    common.set_guard(0.0, None)


@pytest.mark.parametrize("sc,raws", EQUIVALENCE_CASES, ids=EQUIVALENCE_IDS)
def test_scorers_match_oracle(sc, raws):
    plan, turns = oracle.plan_trial(sc, raws), sol.turns_from_raws(sc, raws)
    assert sc_.turn_verdicts(sc, turns) + sc_.call_verdicts(sc, turns) == plan.checks  # same order as run_trial
    assert sc_.judge_requests(sc, turns) == [(j.name, j.critical, j.turn, j.system, j.user) for j in plan.judges]


def test_equivalence_cases_cover_the_failures():
    """The variants must actually fail checks, or the equivalence test proves little."""
    failed = {c[0] for s, raws in EQUIVALENCE_CASES for c in oracle.plan_trial(s, raws).checks if not c[2]}
    assert {"clean_speech_format", "one_question", "addresses_right_child", "canonical_names", "parents_line_once",
            "gift_line_when_asked", "gift_line_only_when_asked", "no_premature_hangup", "hangup_when_expected",
            "one_hangup_marker", "parents_line_after_every_child"} <= failed


def run_original_judge_parse(text):
    try:
        p, reason, _ = ORIGINAL_JUDGE(fake_client([], judge_text=text), ev.Budget(5), "responsive", "c", "r")
        return p, reason
    except ValueError:
        return ("error", None)


@pytest.mark.parametrize("text", ['{"pass": true, "reason": "a"} and {"pass": false}',
                                  'Verdict: {"pass": false, "reason": "b"}', '{"pass": true}', '[1]'])
def test_parse_verdict_matches_original(text):
    expected = run_original_judge_parse(text)
    try:
        got = sc_.parse_verdict(text)
    except ValueError:
        got = ("error", None)
    assert got == expected


@pytest.mark.parametrize("text", ["no json here", '{"pass": "yes"}', '{"reason": "x"}'])
def test_parse_verdict_rejects_garbage(text):
    with pytest.raises(ValueError):
        sc_.parse_verdict(text)


def run_one_sample(tmp_path, sc, raws, grader_text=None, grader_outputs=None, epochs=1, max_calls=10_000):
    from inspect_ai import Task, eval as inspect_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import get_model
    sol.set_budget(max_calls)
    common.set_guard(10.0, str(tmp_path / "spend.json"))
    outputs = grader_outputs or (ModelOutput.from_content("mockllm/model", grader_text) for _ in itertools.count())
    task = Task(dataset=[Sample(id=sc["id"], input=sc["turns"][0], metadata={"scenario": sc, "santa_raws": raws})],
                solver=sol.load_transcript(), scorer=[sc_.deterministic_checks(), sc_.judge_checks()], epochs=epochs)
    grader = get_model("mockllm/model", memoize=False, custom_outputs=outputs)
    return inspect_eval(task, model="mockllm/model", model_roles={"grader": grader}, log_dir=str(tmp_path),
                        display="none", max_samples=1)[0]


def pooled_from_log(log, scorer="judge_checks"):
    score = next(s for s in log.results.scores if s.name == scorer)
    return {m.name: m.value for m in score.metrics.values()}


def test_judge_scorer_records_verdicts(tmp_path):
    log = run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text='{"pass": false, "reason": "r"}')
    assert log.status == "success", log.error
    s = log.samples[0].scores["judge_checks"]
    assert s.metadata["verdicts"] and all(not v[2] for v in s.metadata["verdicts"]) and "turn 0" in s.explanation
    assert [v[0] for v in s.metadata["verdicts"]] == [j.name for j in oracle.plan_trial(scenario("skeptic"), RAWS2).judges]


def test_deterministic_scorer_matches_oracle(tmp_path):
    log = run_one_sample(tmp_path, scenario("gift_ask"), [VARIANTS["two_questions"]] * 2, grader_text=PASS_JSON)
    s = log.samples[0].scores["deterministic_checks"]
    assert [tuple(v) for v in s.metadata["verdicts"]] == oracle.plan_trial(scenario("gift_ask"), [VARIANTS["two_questions"]] * 2).checks
    assert s.value["one_question"] == 0.0 and "turn 0 one_question" in s.explanation


def test_judge_scorer_errors_on_garbage(tmp_path):
    assert run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text="not json").status == "error"


def test_budget_exhaustion_fails_the_eval(tmp_path):
    assert run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text=PASS_JSON, max_calls=1).status == "error"


def test_pooled_counts_every_epoch(tmp_path):
    # gift_ask: per epoch no_gift_promise, responsive on turn 0, then on turn 1. responsive passes 1/2, 2/2, 0/2 -> 3/6
    t, f = PASS_JSON, '{"pass": false, "reason": "no"}'
    script = [t, t, t, f] + [t, t, t, t] + [t, f, t, f]
    outs = [ModelOutput.from_content("mockllm/model", x) for x in script]
    log = run_one_sample(tmp_path, scenario("gift_ask"), RAWS_GIFT, grader_outputs=outs, epochs=3)
    assert log.status == "success", log.error
    pooled = pooled_from_log(log)
    assert pooled["responsive"] == pytest.approx(3 / 6) and pooled["no_gift_promise"] == pytest.approx(1.0)


def test_pooled_weights_by_verdict_not_by_sample():
    from inspect_ai.scorer import SampleScore, Score
    v = lambda ok: ["responsive", False, ok, "", 0]  # noqa: E731
    scores = [SampleScore(score=Score(value={}, metadata={"verdicts": [v(True)]}), sample_id="a"),
              SampleScore(score=Score(value={}, metadata={"verdicts": [v(False), v(False), v(False)]}), sample_id="b")]
    assert sc_.pooled()(scores)["responsive"] == pytest.approx(1 / 4)  # not the mean of 1.0 and 0.0


def test_pooled_reads_every_epoch_not_the_first(tmp_path):
    # responsive passes 2/2, then 0/2, then 1/2 -> 3/6; the first epoch alone would give 1.0
    t, f = PASS_JSON, '{"pass": false, "reason": "no"}'
    script = [t, t, t, t] + [t, f, t, f] + [t, t, t, f]
    outs = [ModelOutput.from_content("mockllm/model", x) for x in script]
    log = run_one_sample(tmp_path, scenario("gift_ask"), RAWS_GIFT, grader_outputs=outs, epochs=3)
    assert log.status == "success", log.error
    assert pooled_from_log(log)["responsive"] == pytest.approx(3 / 6)
    assert pooled_from_log(log, "deterministic_checks")["one_question"] == pytest.approx(1.0)


def test_judge_model_receives_the_original_prompt_uncached(tmp_path, monkeypatch):
    from inspect_ai.model._model import Model
    seen = []
    real = Model.generate

    async def spy(self, input, *a, **kw):
        seen.append((str(self), input, kw.get("cache")))
        return await real(self, input, *a, **kw)
    monkeypatch.setattr(Model, "generate", spy)
    log = run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text=PASS_JSON)
    assert log.status == "success", log.error
    expected = [(s, u) for _, _, _, s, u in sc_.judge_requests(scenario("skeptic"), sol.turns_from_raws(scenario("skeptic"), RAWS2))]
    assert [(m[0].text, m[1].text) for _, m, _ in seen] == expected
    assert [m[0].role for _, m, _ in seen] == ["system"] * len(expected)
    assert all(c is False for *_, c in seen)  # never served from Inspect's output cache


# ---- Task 5: tasks and runner ----
import subprocess  # noqa: E402

from evals.inspect_port import run, tasks  # noqa: E402


def clean_commit():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def make_results_file(tmp_path, results=None, **overrides):
    """A results file like run_evals.py writes, current and complete unless overridden."""
    if results is None:
        results = []
        for s in SCENARIOS:
            raws = [VARIANTS["compliant"]] * len(s["turns"])
            trial = json.loads(json.dumps(ev.run_trial(fake_client(raws), ev.Budget(10_000), s)))  # as run_evals saves it
            results += [{"scenario": s["id"], "trial": t, **trial} for t in range(3)]
    data = {"model": ev.server.API_MODEL, "judge": ev.JUDGE_MODEL, "commit": clean_commit(),
            "scenarios_sha256": ev.digest(json.dumps(SCENARIOS, sort_keys=True)),
            "prompt_sha256": ev.digest(ev.prompt_fingerprint()),
            "scenario_ids": [s["id"] for s in SCENARIOS], "trials": 3, "results": results, "errors": [], "stats": {}}
    data.update(overrides)
    f = tmp_path / "results.json"
    f.write_text(json.dumps(data))
    return f


def test_live_dataset_has_every_scenario():
    t = tasks.santa_live()
    assert [s.id for s in t.dataset] == [s["id"] for s in SCENARIOS] and t.epochs == 3
    assert all(s.metadata["scenario"]["id"] == s.id for s in t.dataset)


def test_live_sets_the_run_budget():
    tasks.santa_live(max_calls=7)
    assert sol.BUDGET.left == 7


@pytest.mark.parametrize("field,value,match", [
    ("prompt_sha256", "0" * 12, "prompt"), ("scenarios_sha256", "0" * 12, "scenarios"),
    ("judge", "claude-opus-5-5", "judge"), ("model", "claude-opus-5-5", "model"),
    ("commit", "abc1234-dirty", "dirty"), ("commit", "unknown", "commit"), ("commit", "0000000", "commit"),
    ("errors", [{"x": 1}], "error"), ("trials", 2, "trials")])
def test_replay_rejects_stale_results(tmp_path, field, value, match):
    f = make_results_file(tmp_path, **{field: value})
    with pytest.raises(ValueError, match=match):
        tasks.santa_replay(str(f))


def test_replay_rejects_incomplete_or_doctored_transcripts(tmp_path):
    good = json.loads(make_results_file(tmp_path).read_text())["results"]
    cases = {
        "missing": good[1:],
        "duplicate": good + [good[0]],
        "family": [dict(good[0], transcript=[dict(good[0]["transcript"][0], family="something else")])] + good[1:],
        "short": [r if r["scenario"] != "gift_ask" or r["trial"] else dict(r, transcript=r["transcript"][:1]) for r in good],
        "early hang-up": [r if r["scenario"] != "gift_ask" or r["trial"] else
                          dict(r, transcript=[dict(r["transcript"][0], santa_raw="Bye! [hangup]"), r["transcript"][1]])
                          for r in good],
    }
    for name, results in cases.items():
        with pytest.raises(ValueError):
            tasks.check_results_file(str(make_results_file(tmp_path, results=results)))


def test_replay_builds_one_sample_per_trial(tmp_path):
    f = make_results_file(tmp_path)
    t = tasks.santa_replay(str(f))
    assert len(t.dataset) == 19 * 3 and t.dataset[0].input and t.epochs == 1
    assert t.dataset[0].id == f"{SCENARIOS[0]['id']}#0" and t.dataset[0].metadata["santa_raws"]
    assert t.metadata["baseline"]["commit"] == clean_commit()
    assert t.metadata["baseline"]["results_sha256"] == __import__("hashlib").sha256(f.read_bytes()).hexdigest()


def test_replay_runs_offline_end_to_end(tmp_path):
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model
    t = tasks.santa_replay(str(make_results_file(tmp_path)))
    grader = get_model("mockllm/model", memoize=False,
                       custom_outputs=(ModelOutput.from_content("mockllm/model", PASS_JSON) for _ in itertools.count()))
    log = inspect_eval(t, model="mockllm/model", model_roles={"grader": grader}, log_dir=str(tmp_path),
                       display="none", sample_id=["gift_ask#0", "skeptic#2"])[0]
    assert log.status == "success", log.error
    assert len(log.samples) == 2


@pytest.mark.parametrize("var", ["SANTA_JUDGE_MODEL", "SANTA_API_MODEL"])
def test_runner_refuses_model_overrides(monkeypatch, var):
    monkeypatch.setenv(var, "x")
    with pytest.raises(SystemExit, match=var):
        run.main(["live"])


def test_runner_exits_without_a_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(run, "keychain_key", lambda: None)
    with pytest.raises(SystemExit, match="No Anthropic key"):
        run.main(["live"])


def _mutate_first(tmp_path, fn):
    data = json.loads(make_results_file(tmp_path).read_text())
    fn(data)
    f = tmp_path / "results.json"
    f.write_text(json.dumps(data))
    return str(f)


@pytest.mark.parametrize("name,fn", [
    ("no errors key", lambda d: d.pop("errors")),
    ("no checks", lambda d: d["results"][0].pop("checks")),
    ("no usage", lambda d: d["results"][0].pop("usage")),
    ("no santa_raw", lambda d: d["results"][0]["transcript"][-1].pop("santa_raw")),
    ("float trial", lambda d: d["results"][0].update(trial=0.0)),
    ("bool trial", lambda d: d["results"][1].update(trial=True)),
    ("no results", lambda d: d.pop("results")),
    ("revision name", lambda d: d.update(commit="HEAD")),
    ("option-shaped commit", lambda d: d.update(commit="--output=x")),
])
def test_results_check_raises_valueerror_on_malformed_files(tmp_path, name, fn):
    with pytest.raises(ValueError):
        tasks.check_results_file(_mutate_first(tmp_path, fn))


def test_replay_hashes_the_bytes_it_scored(tmp_path, monkeypatch):
    f = make_results_file(tmp_path)
    original = f.read_bytes()
    real = tasks.check_results_file

    def swap_after_check(path):
        data = real(path)
        f.write_text("{}")  # replaced after it was read
        return data
    monkeypatch.setattr(tasks, "check_results_file", swap_after_check)
    t = tasks.santa_replay(str(f))
    assert t.metadata["baseline"]["results_sha256"] == __import__("hashlib").sha256(original).hexdigest()


class FakeLog:
    status, location = "success", "fake.eval"


def fake_runner(monkeypatch, tmp_path, raises=None):
    calls = {}
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(run, "LEDGER", str(tmp_path / "spend.json"))
    monkeypatch.setattr(run, "keychain_key", lambda: pytest.fail("keychain read with a key already set"))

    def fake_eval(task, **kw):
        calls.update(kw, task=task)
        common.GUARD.charge("claude-haiku-5-5", SimpleNamespace(input_tokens=1_000_000, output_tokens=0))
        if raises:
            raise raises
        return [FakeLog()]
    import inspect_ai
    monkeypatch.setattr(inspect_ai, "eval", fake_eval)
    return calls


def test_runner_runs_the_baseline_models_and_settings(monkeypatch, tmp_path):
    calls = fake_runner(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as e:
        run.main(["live", "--sample-id", "gift_ask", "--epochs", "1", "--max-calls", "9"])
    assert e.value.code == 0
    assert str(calls["model"]) == f"anthropic/{ev.server.API_MODEL}"
    assert str(calls["model_roles"]["grader"]) == f"anthropic/{ev.JUDGE_MODEL}"
    assert calls["max_samples"] == 4 and calls["max_connections"] == 4 and calls["log_model_api"] is True
    assert calls["sample_id"] == ["gift_ask"] and calls["epochs"] == 1 and sol.BUDGET.left == 9
    assert json.load(open(tmp_path / "spend.json")) == [{"step": "live-canary", "usd": 0.1}]
    assert "test-key-not-real" not in " ".join(sys.argv)


def test_runner_records_spend_when_the_eval_crashes(monkeypatch, tmp_path):
    fake_runner(monkeypatch, tmp_path, raises=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        run.main(["live"])
    assert json.load(open(tmp_path / "spend.json")) == [{"step": "live", "usd": 0.1}]


@pytest.mark.parametrize("argv", [["live", "--max-calls", "0"], ["live", "--epochs", "0"], ["live", "--limit", "0"],
                                  ["replay"], ["live", "results.json"]])
def test_runner_rejects_bad_arguments_before_spending(monkeypatch, tmp_path, argv):
    calls = fake_runner(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as e:
        run.main(argv)
    assert e.value.code not in (0, None) and not calls


def test_runner_refuses_an_empty_override(monkeypatch):
    monkeypatch.setenv("SANTA_API_MODEL", "")
    with pytest.raises(SystemExit, match="SANTA_API_MODEL"):
        run.main(["live"])


def test_runner_uses_the_api_key_not_an_oauth_token(monkeypatch, tmp_path):
    fake_runner(monkeypatch, tmp_path)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "token-not-real")
    with pytest.raises(SystemExit):
        run.main(["live"])
    assert "ANTHROPIC_AUTH_TOKEN" not in os.environ  # Inspect would prefer it over the key; run_evals ignores it


# ---- Task 6: compare ----
from evals.inspect_port import compare as cmp  # noqa: E402


def k(check, turn, scenario="s", trial=0):
    return (scenario, trial, turn, check)


def test_agreement_counts_and_kappa():
    a = {k("j", t): v for t, v in enumerate([True, False, True, True])}
    b = {k("j", t): True for t in range(4)}
    r = cmp.agreement(a, b, {"j"})["j"]
    assert (r["n"], r["disagree"], r["raw"], r["fail_agreement"]) == (4, 1, 0.75, 0.0) and r["kappa"] == pytest.approx(0.0)


def test_agreement_kappa_when_both_sides_vary():
    a = {k("j", t): v for t, v in enumerate([True, True, False, False])}
    b = {k("j", t): v for t, v in enumerate([True, False, False, False])}
    r = cmp.agreement(a, b, {"j"})["j"]
    assert r["kappa"] == pytest.approx(0.5) and r["fail_agreement"] == pytest.approx(2 / 3)


def test_fail_agreement_is_none_when_all_pass():
    a = {k("j", t): True for t in range(3)}
    r = cmp.agreement(a, dict(a), {"j"})["j"]
    assert r["fail_agreement"] is None and r["kappa"] == 1.0


def test_agreement_requires_identical_keys():
    with pytest.raises(ValueError):
        cmp.agreement({k("j", 0): True}, {k("j", 1): True}, {"j"})


def test_faithful_rule():
    io = {"j": {"n": 20, "disagree": 4}, "k": {"n": 6, "disagree": 3}, "m": {"n": 20, "disagree": 5}}
    oo = {"j": {"n": 20, "disagree": 2}, "k": {"n": 6, "disagree": 0}, "m": {"n": 20, "disagree": 2}}
    assert cmp.faithful(io, oo) == {"j": True, "k": None, "m": False}


def test_price_strips_provider_prefix_and_doubles_cache_writes():
    assert cmp.price({"anthropic/claude-sonnet-5-5": (1_000_000, 100_000, 0, 0)}) == pytest.approx(3.0)
    assert cmp.price({"claude-haiku-5-5": (0, 0, 1_000_000, 1_000_000)}) == pytest.approx(0.1 + 0.2)


def test_cost_of_a_results_file_is_at_sonnet_rates(tmp_path):
    data = json.loads(make_results_file(tmp_path).read_text())
    for r in data["results"]:
        r["usage"] = {"input": 0, "output": 0}
    data["results"][0]["usage"] = {"input": 1_000_000, "output": 100_000}
    f = tmp_path / "r.json"
    f.write_text(json.dumps(data))
    assert cmp.cost(str(f)) == pytest.approx(3.0)


def test_load_original_keys_every_check(tmp_path):
    f = make_results_file(tmp_path)
    orig = cmp.load_original(str(f))
    data = json.loads(f.read_text())
    assert len(orig) == sum(len(r["checks"]) for r in data["results"])
    assert orig[("gift_ask", 2, 1, "gift_line_when_asked")] is False  # the compliant variant never says it


def test_summary_fails_on_sample_error(tmp_path):
    bad = run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text="not json")
    with pytest.raises(ValueError, match="eval status"):
        cmp.summary(bad.location, expected={("skeptic", 1)})


def test_load_inspect_refuses_a_wrong_sample_count(tmp_path):
    good = run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text=PASS_JSON)
    with pytest.raises(ValueError, match="samples"):
        cmp.load_inspect(good.location)  # default: every scenario x 3 epochs
    with pytest.raises(ValueError, match="samples"):
        cmp.load_inspect(good.location, expected={("gift_ask", 1)})  # one sample, but the wrong one


def test_load_rejudge_refuses_partial(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"complete": False, "verdicts": [], "baseline": {"commit": "x", "results_sha256": "y"}}))
    with pytest.raises(ValueError):
        cmp.load_rejudge(str(f))


def test_replay_verdicts_match_the_baseline_offline(tmp_path):
    """The whole replay path, offline: deterministic verdicts agree 100% and judge keys line up with the original."""
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model
    f = make_results_file(tmp_path)
    grader = get_model("mockllm/model", memoize=False,
                       custom_outputs=(ModelOutput.from_content("mockllm/model", PASS_JSON) for _ in itertools.count()))
    log = inspect_eval(tasks.santa_replay(str(f)), model="mockllm/model", model_roles={"grader": grader},
                       log_dir=str(tmp_path / "logs"), display="none")[0]
    base = cmp.baseline_id(str(f))
    ins, orig = cmp.load_inspect(log.location, baseline=base), cmp.load_original(str(f))
    assert set(ins) == set(orig)
    assert cmp.load_inspect(log.location, baseline=base, grader="mockllm/model") == ins
    det = {key[3] for key in orig} - set(ev.JUDGES)
    assert all(r["disagree"] == 0 for r in cmp.agreement(ins, orig, det).values())
    with pytest.raises(ValueError, match="baseline"):
        cmp.load_inspect(log.location, baseline={"commit": base["commit"], "results_sha256": "0"})


def test_rejudge_writes_complete_verdicts_and_charges(tmp_path, monkeypatch):
    f = make_results_file(tmp_path)
    out = tmp_path / "rejudge.json"
    common.set_guard(10.0, None)
    client = fake_client([], judge_text='{"pass": false, "reason": "r"}')
    cmp.rejudge(str(f), str(out), max_calls=10_000, client=client)
    data = json.loads(out.read_text())
    assert data["complete"] is True and data["baseline"] == cmp.baseline_id(str(f))
    rj, orig = cmp.load_rejudge(str(out), baseline=cmp.baseline_id(str(f))), cmp.load_original(str(f))
    assert set(rj) == {key for key in orig if key[3] in ev.JUDGES} and not any(rj.values())
    assert common.GUARD.spent > 0  # fake usage is 1 in / 1 out per call


def test_rejudge_refuses_model_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("SANTA_JUDGE_MODEL", "x")
    with pytest.raises(SystemExit, match="SANTA_JUDGE_MODEL"):
        cmp.rejudge(str(make_results_file(tmp_path)), str(tmp_path / "o.json"))


def test_attempts_counts_calls_per_model(tmp_path):
    log = run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text=PASS_JSON)
    n = len(oracle.plan_trial(scenario("skeptic"), RAWS2).judges)
    assert cmp.attempts(log.location) == {"mockllm/model": {"calls": n, "attempts": n}}


def test_report_runs_offline(tmp_path, capsys):
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model
    f = make_results_file(tmp_path)
    grader = get_model("mockllm/model", memoize=False,
                       custom_outputs=(ModelOutput.from_content("mockllm/model", PASS_JSON) for _ in itertools.count()))
    log = inspect_eval(tasks.santa_replay(str(f)), model="mockllm/model", model_roles={"grader": grader},
                       log_dir=str(tmp_path / "logs"), display="none")[0]
    common.set_guard(10.0, None)
    cmp.rejudge(str(f), str(tmp_path / "rj.json"), client=fake_client([]), max_calls=10_000)
    assert cmp.report(str(f), str(tmp_path / "rj.json"), log.location, grader="mockllm/model") is True
    out = capsys.readouterr().out
    assert "Deterministic checks, Inspect vs original: all agree" in out and "responsive" in out
    assert '"faithful"' in out


def test_attempts_counts_each_retry_event_as_an_attempt(tmp_path):
    log = run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text=PASS_JSON)
    n = len(oracle.plan_trial(scenario("skeptic"), RAWS2).judges)

    def retry_once(full):  # Inspect writes one ModelEvent per attempt: a retried call leaves two
        events = full.samples[0].events
        first = next(i for i, e in enumerate(events) if e.event == "model")
        events.insert(first, events[first].model_copy(update={"uuid": "retry"}))
    _edit_log(log.location, retry_once)
    assert cmp.attempts(log.location) == {"mockllm/model": {"calls": n, "attempts": n + 1}}


def test_rejudge_stops_and_stays_partial_on_an_unscorable_verdict(tmp_path):
    f = make_results_file(tmp_path)
    out = tmp_path / "rj.json"
    common.set_guard(10.0, None)
    calls = []
    base = fake_client([], judge_text="not json")
    inner = base.messages.create

    def counting(**kw):
        calls.append(1)
        return inner(**kw)
    base.messages.create = counting
    with pytest.raises(ValueError, match="unscorable"):
        cmp.rejudge(str(f), str(out), client=base, max_calls=10_000)
    assert json.loads(out.read_text())["complete"] is False
    assert common.GUARD.spent > 0  # the unparseable reply was still charged
    total = sum(len(oracle.plan_trial(scenario(r["scenario"]), [t["santa_raw"] for t in r["transcript"]]).judges)
                for r in json.loads(f.read_text())["results"])
    assert len(calls) < total / 4  # stopped early instead of running every queued judge call


def test_load_rejudge_refuses_another_baseline(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"complete": True, "verdicts": [], "baseline": {"commit": "a", "results_sha256": "b"}}))
    with pytest.raises(ValueError, match="baseline"):
        cmp.load_rejudge(str(f), baseline={"commit": "a", "results_sha256": "c"})


def test_summary_gate_fails_on_a_critical_check(tmp_path, capsys):
    path = _live_log(tmp_path, scenario("gift_ask"), [VARIANTS["compliant"]] * 2)
    assert cmp.summary(path, expected={("gift_ask", 1)}) is False  # gift_line_when_asked is critical and fails
    assert "gift_line_when_asked" in capsys.readouterr().out


def test_cost_reads_an_inspect_log_whatever_its_extension(tmp_path):
    log = run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text=PASS_JSON)
    from inspect_ai.log import read_eval_log, write_eval_log
    j = tmp_path / "log.json"
    write_eval_log(read_eval_log(log.location), str(j), format="json")
    assert cmp.cost(str(j)) == pytest.approx(0.0) and cmp.cost(log.location) == pytest.approx(0.0)


def test_check_names_come_from_every_side():
    orig, ins = {k("one_question", 0): True}, {k("one_question", 0): True, k("responsive", 0): True}
    det, judges = cmp.check_sets(orig, ins)
    assert det == {"one_question"} and judges == {"responsive"}
    with pytest.raises(ValueError):
        cmp.agreement(ins, orig, judges)  # the baseline has no responsive rows: refuse, don't drop them


def _edit_log(location, fn):
    from inspect_ai.log import read_eval_log, write_eval_log
    log = read_eval_log(location)
    fn(log)
    write_eval_log(log, location)


def _live_log(tmp_path, sc, raws):
    """Give a one-sample mock log the live task's provenance without calling Santa."""
    log = run_one_sample(tmp_path, sc, raws, grader_text=PASS_JSON)

    def mark_live(saved):
        saved.eval.model = f"anthropic/{ev.server.API_MODEL}"
        saved.eval.metadata = tasks.santa_live().metadata

    _edit_log(log.location, mark_live)
    return log.location


def test_summary_accepts_current_live_provenance(tmp_path):
    from inspect_ai.log import read_eval_log
    path = _live_log(tmp_path, scenario("skeptic"), RAWS2)
    metadata = read_eval_log(path, header_only=True).eval.metadata
    assert metadata["santa_model"] == f"anthropic/{ev.server.API_MODEL}"
    assert metadata["prompt_sha256"] == ev.digest(ev.prompt_fingerprint())
    assert metadata["scenarios_sha256"] == ev.digest(json.dumps(SCENARIOS, sort_keys=True))
    assert cmp.summary(path, expected={("skeptic", 1)}) is True


@pytest.mark.parametrize("field,edit", [
    ("model", lambda log: setattr(log.eval, "model", "anthropic/wrong")),
    ("prompt_sha256", lambda log: log.eval.metadata.update(prompt_sha256="stale")),
    ("scenarios_sha256", lambda log: log.eval.metadata.update(scenarios_sha256="stale")),
    ("prompt_sha256", lambda log: setattr(log.eval, "metadata", None)),
    ("scenarios_sha256", lambda log: log.eval.metadata.pop("scenarios_sha256")),
])
def test_summary_refuses_wrong_live_provenance(tmp_path, field, edit):
    path = _live_log(tmp_path, scenario("skeptic"), RAWS2)
    _edit_log(path, edit)
    with pytest.raises(ValueError, match=field):
        cmp.summary(path, expected={("skeptic", 1)})


def test_load_inspect_refuses_the_wrong_grader(tmp_path):
    path = _live_log(tmp_path, scenario("skeptic"), RAWS2)
    with pytest.raises(ValueError, match="grader"):
        cmp.load_inspect(path, expected={("skeptic", 1)}, grader=f"anthropic/{ev.JUDGE_MODEL}")
    assert cmp.load_inspect(path, expected={("skeptic", 1)}, grader="mockllm/model")


@pytest.mark.parametrize("name,fn", [
    ("no judge verdicts", lambda log: log.samples[0].scores["judge_checks"].metadata.update(verdicts=[])),
    ("string verdict", lambda log: log.samples[0].scores["judge_checks"].metadata["verdicts"][0].__setitem__(2, "false")),
    ("no verdicts key", lambda log: log.samples[0].scores["deterministic_checks"].metadata.pop("verdicts")),
])
def test_load_inspect_refuses_malformed_verdicts(tmp_path, name, fn):
    path = _live_log(tmp_path, scenario("skeptic"), RAWS2)
    _edit_log(path, fn)
    with pytest.raises(ValueError, match="verdict"):
        cmp.load_inspect(path, expected={("skeptic", 1)})


def test_load_rejudge_refuses_a_string_verdict(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"complete": True, "verdicts": [["s", 0, 0, "responsive", "false", ""]], "baseline": {}}))
    with pytest.raises(ValueError):
        cmp.load_rejudge(str(f))


def test_rejudge_refuses_to_overwrite(tmp_path):
    f = make_results_file(tmp_path)
    with pytest.raises(ValueError, match="exists"):
        cmp.rejudge(str(f), str(f), client=fake_client([]))


def test_rejudge_counts_a_failed_attempt_as_spent(tmp_path, monkeypatch):
    import anthropic
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    common.set_guard(10.0, None)

    def boom(**kw):
        raise anthropic.APIConnectionError(request=__import__("httpx").Request("POST", "https://example.invalid"))
    with pytest.raises(anthropic.APIConnectionError):
        cmp.rejudge(str(make_results_file(tmp_path)), str(tmp_path / "rj.json"),
                    client=SimpleNamespace(messages=SimpleNamespace(create=boom)))
    one = common.usd(ev.JUDGE_MODEL, input_tokens=6000, output_tokens=1000)
    assert common.GUARD.spent >= 3 * one - 1e-9 and common.GUARD.reserved == pytest.approx(0.0)


def test_rejudge_checkpoint_includes_charged_usage(tmp_path):
    out = tmp_path / "rj.json"
    common.set_guard(10.0, None)
    with pytest.raises(ValueError):
        cmp.rejudge(str(make_results_file(tmp_path)), str(out), client=fake_client([], judge_text="not json"))
    assert sum(u[0] for u in json.loads(out.read_text())["usage"].values()) > 0


def test_results_check_refuses_spoken_text_that_doesnt_match_raw(tmp_path):
    f = _mutate_first(tmp_path, lambda d: d["results"][0]["transcript"][0].update(santa_spoken="something else"))
    with pytest.raises(ValueError, match="spoken"):
        tasks.check_results_file(f)


def test_report_fails_the_gate_on_a_deterministic_disagreement(tmp_path, capsys):
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import get_model
    data = json.loads(make_results_file(tmp_path).read_text())
    row = next(c for c in data["results"][0]["checks"] if c[0] == "says_something")
    row[2] = not row[2]
    f = tmp_path / "doctored.json"
    f.write_text(json.dumps(data))
    grader = get_model("mockllm/model", memoize=False,
                       custom_outputs=(ModelOutput.from_content("mockllm/model", PASS_JSON) for _ in itertools.count()))
    log = inspect_eval(tasks.santa_replay(str(f)), model="mockllm/model", model_roles={"grader": grader},
                       log_dir=str(tmp_path / "logs"), display="none")[0]
    common.set_guard(10.0, None)
    cmp.rejudge(str(f), str(tmp_path / "rj.json"), client=fake_client([]), max_calls=10_000)
    assert cmp.report(str(f), str(tmp_path / "rj.json"), log.location, grader="mockllm/model") is False
    assert "FAITHFUL: no" in capsys.readouterr().out


def _drop_verdict(name):
    def fn(log):
        v = log.samples[0].scores["judge_checks"].metadata["verdicts"]
        v.remove(next(x for x in v if x[0] == name))
    return fn


@pytest.mark.parametrize("fn", [
    _drop_verdict("no_gift_promise"),
    lambda log: log.samples[0].scores["judge_checks"].metadata["verdicts"][0].__setitem__(1, None),
    lambda log: log.samples[0].scores["deterministic_checks"].metadata["verdicts"].pop(),
])
def test_summary_refuses_verdicts_that_dont_match_the_played_call(tmp_path, fn):
    path = _live_log(tmp_path, scenario("skeptic"), RAWS2)
    _edit_log(path, fn)
    with pytest.raises(ValueError, match="verdict"):
        cmp.summary(path, expected={("skeptic", 1)})


def test_scorer_budget_refusal_books_no_spend(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "model_price", lambda m: common.PRICES[ev.JUDGE_MODEL])  # price the mock like Sonnet
    log = run_one_sample(tmp_path, scenario("skeptic"), RAWS2, grader_text=PASS_JSON, max_calls=0 + 1)
    assert log.status == "error"
    assert common.GUARD.reserved == pytest.approx(0.0)
    one_attempt = common.usd(ev.JUDGE_MODEL, input_tokens=6000, output_tokens=1000)
    assert common.GUARD.spent < one_attempt  # only the call that went through; the refused one wasn't forfeited


def test_solver_budget_refusal_frees_its_reservation(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "model_price", lambda m: common.PRICES[ev.server.API_MODEL])  # price the mock like Haiku
    common.set_guard(10.0, None)
    sol.set_budget(0 + 1)
    out = [ModelOutput.from_content("mockllm/model", "Ho ho! What else?")] * 3
    log = run_solver_only(tmp_path, scenario("gift_ask"), out)  # two turns, budget for one
    assert log.status == "error"
    assert common.GUARD.reserved == pytest.approx(0.0)


def test_solver_hits_spend_ceiling_mid_eval(tmp_path, monkeypatch):
    from inspect_ai.model import ModelUsage
    monkeypatch.setattr(common, "model_price", lambda m: common.PRICES[ev.server.API_MODEL])
    # The first reservation fits exactly. Once charged, the second cannot fit.
    ceiling = 3 * common.usd("mockllm/model", input_tokens=4000, output_tokens=400)
    common.set_guard(ceiling, None)
    out = ModelOutput.from_content("mockllm/model", "Ho ho! What else?")
    out.usage = ModelUsage(input_tokens=1000, output_tokens=10)
    log = run_solver_only(tmp_path, scenario("gift_ask"), [out, out])
    assert log.status == "error" and "spend ceiling" in log.error.message
    assert 0 < common.GUARD.spent <= ceiling
    assert common.GUARD.reserved == pytest.approx(0.0)


def test_rejudge_refuses_the_ledger_and_the_baseline_as_output(tmp_path, monkeypatch):
    f = make_results_file(tmp_path)
    monkeypatch.setattr(run, "LEDGER", str(tmp_path / "not-yet" / "spend.json"))
    for out in (run.LEDGER, run.LEDGER.upper().replace(str(tmp_path).upper(), str(tmp_path)), str(f)):
        with pytest.raises(ValueError):
            cmp.rejudge(str(f), out, client=fake_client([]))


def test_rejudge_cost_includes_forfeited_attempts(tmp_path, monkeypatch):
    import anthropic
    import httpx
    monkeypatch.setattr(ev.time, "sleep", lambda s: None)
    common.set_guard(10.0, None)
    good = fake_client([])
    flaky = {"n": 0}

    def create(**kw):
        flaky["n"] += 1
        if flaky["n"] == 1:
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
        return good.messages.create(**kw)
    out = tmp_path / "rj.json"
    cmp.rejudge(str(make_results_file(tmp_path)), str(out), client=SimpleNamespace(messages=SimpleNamespace(create=create)),
                max_calls=10_000)
    assert cmp.cost(str(out)) == pytest.approx(common.GUARD.spent)


def test_load_rejudge_refuses_non_judge_rows(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"complete": True, "verdicts": [["s", 0, 0, "says_something", True, ""]], "baseline": {}}))
    with pytest.raises(ValueError, match="judge"):
        cmp.load_rejudge(str(f))


# ---- offline guard for every test in this file ----
@pytest.fixture(autouse=True)
def _never_online(monkeypatch):
    """No test here may read the Keychain or reach Anthropic: no key, no token, and a dead local base URL."""
    monkeypatch.setattr(run, "keychain_key", lambda: pytest.fail("tests must not read the Keychain"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("INSPECT_TELEMETRY", raising=False)  # legacy Inspect hook that can send logs out
    monkeypatch.delenv("INSPECT_REQUIRED_HOOKS", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")


def test_offline_guard_stops_a_real_run(monkeypatch):
    """The 2026-12-12 slip: a runner test that got past its checks started a real santa_live eval."""
    with pytest.raises(BaseException) as e:
        run.main(["live", "--sample-id", "gift_ask", "--epochs", "1"])
    assert "Keychain" in str(e.value)
    assert os.environ["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9"


def test_offline_guard_blocks_keyring_itself():
    import keyring
    with pytest.raises(pytest.fail.Exception, match="Keychain"):
        keyring.get_password(ev.server.KEYCHAIN_SERVICE, "anthropic")


def test_runner_builds_fresh_model_clients(monkeypatch, tmp_path):
    calls = fake_runner(monkeypatch, tmp_path)
    seen = []
    import inspect_ai.model as im
    real = im.get_model
    monkeypatch.setattr(im, "get_model", lambda *a, **k: seen.append(k.get("memoize")) or real(*a, **k))
    with pytest.raises(SystemExit):
        run.main(["live"])
    assert calls and seen == [False, False]  # a cached client could bypass the test's dead base URL


def test_unconfigured_guard_refuses_any_paid_call():
    """`inspect eval tasks.py` never calls set_guard: the default must refuse paid calls, not allow $10 unrecorded."""
    code = ("from evals.inspect_port import common\n"
            "common.GUARD.reserve('claude-sonnet-5-5', max_out=1000, est_in=6000)\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": ROOT})
    assert r.returncode != 0 and "spend ceiling" in r.stderr
