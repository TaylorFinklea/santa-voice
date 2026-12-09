import json
import os
import stat

import numpy as np
import pytest

import server


# ---- family and prompt ----
def test_example_family_is_fictional():
    assert server.kid_names() == ["Maisie", "Theo", "Juniper"]


def test_join_names():
    assert server.join_names(["A"]) == "A"
    assert server.join_names(["A", "B"]) == "A and B"
    assert server.join_names(["A", "B", "C"]) == "A, B, and C"


def test_openings_greet_every_kid():
    first, again = server.openings()
    for name in server.kid_names():
        assert name in first and name in again
    assert "again" in again


def test_family_needs_kids(tmp_path):
    p = tmp_path / "f.json"
    p.write_text(json.dumps({"kids": []}))
    with pytest.raises(ValueError):
        server.load_family(str(p))


def test_system_prompt_has_rules_family_and_aliases():
    sp = server.call_system_prompt([], now=0)
    assert server.GIFT_LINE in sp and server.PARENTS_LINE in sp
    assert "Three kids (Maisie, Theo, and Juniper)" in sp
    assert "Maisie as Maisy or Macy" in sp
    assert "orange cat named Pancake" in sp
    assert "earlier calls" not in sp


def test_system_prompt_count_for_one_kid():
    fam = {"kids": [{"name": "Solo", "age": 5}], "voices": {}}
    assert "One child (Solo)" in server.call_system_prompt([], fam=fam, now=0)


def test_system_prompt_includes_only_recent_calls():
    past = [{"id": str(i), "started": 0, "turns": [["family", f"call number {i}"]]} for i in range(12)]
    sp = server.call_system_prompt(past, now=0)
    assert "call number 11" in sp and "call number 4" in sp
    assert "call number 3" not in sp


# ---- turn notes ----
@pytest.mark.parametrize("turns,secs,expect", [
    (0, 0, ""), (7, 100, ""),
    (8, 0, "start wrapping up"), (0, 240, "start wrapping up"),
    (12, 0, "[hangup]"), (0, 360, "over time"),
])
def test_turn_note_thresholds(turns, secs, expect):
    note = server.turn_note(turns, secs, parents_said=True)
    assert (expect in note) if expect else note == ""


def test_api_messages_merge_and_note():
    history = [("santa", "Hi!"), ("family", "Hello"), ("family", "Santa?"), ("santa", "Yes?"), ("family", "Bye")]
    msgs = server.api_messages(history, "NOTE")
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[2]["content"] == "Hello Santa?"
    assert msgs[-1]["content"].endswith("\n\nNOTE")


def test_api_messages_no_note_when_santa_last():
    msgs = server.api_messages([("santa", "Hi!")], "NOTE")
    assert "NOTE" not in json.dumps(msgs)


def test_current_system_status_line():
    assert server.current_system("SYS", 3, 125).endswith("3 things said by the family so far, 2 minutes in.")


# ---- speech cleanup ----
@pytest.mark.parametrize("raw,clean", [
    ("Ho ho ho! 🎅🎄", "Ho ho ho!"),
    ("*chuckles* Merry Christmas!", "Merry Christmas!"),
    ("Merry Christmas! [hangup]", "Merry Christmas!"),
    ("Bye! [ Hang Up ]", "Bye!"),
    ("A star ⭐ and a heart ❤️ and a family 👨‍👩‍👧", "A star and a heart and a family"),
])
def test_speakable(raw, clean):
    assert server.speakable(raw) == clean


def test_to_16k_s16_and_f32():
    s16 = (np.ones(48000, dtype=np.int16) * 16384).tobytes()
    out = server.to_16k(s16, 48000, "s16")
    assert out.dtype == np.float32 and len(out) == 16000 and abs(out[0] - 0.5) < 1e-3
    f32 = np.zeros(16000, dtype=np.float32).tobytes()
    assert len(server.to_16k(f32, 16000)) == 16000


# ---- memory ----
def test_save_call_skips_santa_only_calls():
    server.state.update(call_id="a", started=1, history=[("santa", "Hi")])
    server.save_call()
    assert server.load_calls() == []


def test_save_call_upserts_and_is_private():
    server.state.update(call_id="a", started=1, history=[("santa", "Hi"), ("family", "Hello")])
    server.save_call()
    server.state["history"].append(("santa", "How are you?"))
    server.save_call()
    calls = server.load_calls()
    assert len(calls) == 1 and len(calls[0]["turns"]) == 3
    assert stat.S_IMODE(os.stat(server.memory_file()).st_mode) == 0o600


# ---- voices ----
def test_no_voice_without_keys():
    assert server.active_voice() == "none"


def test_fish_needs_key_and_voice_id(monkeypatch):
    monkeypatch.setattr(server, "get_key", lambda n: "k" if n == "fish" else None)
    assert server.active_voice() == "none"  # example family has no voice ids
    monkeypatch.setitem(server.FAMILY["voices"], "fish_voice_id", "v")
    assert server.active_voice() == "fish"


def test_fake_tts_env(monkeypatch):
    monkeypatch.setenv("SANTA_FAKE_TTS", "1")
    assert server.active_voice() == "fake"


def test_fix_names_swaps_known_misspellings():
    assert server.fix_names("Hi, it's macy and Teo!") == "Hi, it's Maisie and Theo!"
    assert server.fix_names("Teodora is here") == "Teodora is here"  # whole words only


def test_turn_note_reminds_parents_line_until_said():
    assert server.PARENTS_LINE in server.turn_note(12, 0, parents_said=False)
    assert server.PARENTS_LINE not in server.turn_note(12, 0, parents_said=True)
    said = [("santa", "Oh! And guess what? Your parents are getting presents too! Bye!")]
    assert server.parents_line_said(said) and not server.parents_line_said([("family", server.PARENTS_LINE)])
