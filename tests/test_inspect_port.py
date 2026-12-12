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
    g = common.SpendGuard(0.05, None)
    held = g.reserve("claude-sonnet-5-5", max_out=1000, est_in=6000)  # $0.022
    g.release(held)
    g.reserve("claude-sonnet-5-5", max_out=1000, est_in=6000)  # would pass $0.05 if the first were still held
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
