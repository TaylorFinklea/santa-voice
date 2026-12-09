import json

import pytest
from fastapi.testclient import TestClient

import server

PCM = b"\x00\x00" * 16000  # one second of 16 kHz silence (transcription is stubbed)


@pytest.fixture
def client(monkeypatch):
    heard = {"text": "Hi Santa, it's Maisie!"}
    reply = {"pieces": ["Ho, ho, ho, Maisie! ", "What did you ", "do today?"]}

    monkeypatch.setattr(server, "transcribe", lambda samples: heard["text"])
    monkeypatch.setattr(server, "active_backend", lambda: "api")

    async def fake_stream(history):
        for p in reply["pieces"]:
            yield p

    monkeypatch.setattr(server, "stream_api", fake_stream)

    async def fake_tts(text, previous, q):
        await q.put(b"\x01\x00" * 10)
        await q.put(None)

    monkeypatch.setattr(server, "_fill_tts", fake_tts)
    with TestClient(server.app) as c:
        c.heard, c.reply = heard, reply
        yield c


def talk(c, body=PCM):
    r = c.post("/api/talk", content=body,
               headers={"X-Sample-Rate": "16000", "X-Format": "s16", "X-Call-Id": server.state["call_id"] or ""})
    assert r.status_code == 200
    return [json.loads(line) for line in r.text.splitlines() if line.strip()]


def test_talk_requires_a_call(client):
    assert client.post("/api/talk", content=PCM).status_code == 409


def test_full_turn(client):
    start = client.post("/api/start").json()
    assert "Maisie, Theo, and Juniper" in start["reply"] and start["audio"].startswith("/api/tts/")
    events = talk(client)
    assert events[0] == {"heard": "Hi Santa, it's Maisie!"}
    sentences = [e["sentence"] for e in events if "sentence" in e]
    assert sentences == ["Ho, ho, ho, Maisie!", "What did you do today?"]
    assert events[-1] == {"done": True}
    audio = client.get(events[1]["audio"])
    assert audio.status_code == 200 and audio.content == b"\x01\x00" * 10
    assert server.load_calls()[0]["turns"][-1] == ["santa", "Ho, ho, ho, Maisie! What did you do today?"]


def test_hangup_marker_split_across_chunks(client):
    client.reply["pieces"] = ["Merry Christmas, everyone! [hang", "up]"]
    client.post("/api/start")
    events = talk(client)
    assert {"hangup": True} in events
    assert all("[" not in e.get("sentence", "") for e in events)


def test_short_audio_is_ignored(client):
    client.post("/api/start")
    events = talk(client, b"\x00\x00" * 1000)
    assert events == [{"heard": ""}, {"done": True}]


def test_end_saves_and_forget_wipes(client):
    cid = client.post("/api/start").json()["call_id"]
    talk(client)
    client.post("/api/end", headers={"X-Call-Id": cid})
    assert client.get("/api/status").json()["remembered_calls"] == 1
    again = client.post("/api/start").json()["reply"]
    assert "hear from you again" in again
    client.post("/api/forget")
    assert client.get("/api/status").json()["remembered_calls"] == 0


def test_stale_turn_does_not_leak_into_next_call(client, monkeypatch):
    # A turn whose call ends (and a new call starts) mid-transcription must not reply into the new call.
    client.post("/api/start")
    orig = server.transcribe

    def transcribe_then_new_call(samples):
        server.state["call_id"] = "a-newer-call"
        return orig(samples)

    monkeypatch.setattr(server, "transcribe", transcribe_then_new_call)
    events = talk(client)
    assert events == [{"heard": "Hi Santa, it's Maisie!"}, {"done": True}]
    assert all(r == "santa" for r, _ in server.state["history"])


def test_other_websites_cannot_post(client):
    r = client.post("/api/forget", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403


def test_same_origin_post_is_allowed(client):
    assert client.post("/api/forget", headers={"Origin": "http://testserver"}).status_code == 200


def test_unknown_host_is_rejected(client):
    assert client.get("/api/status", headers={"Host": "rebind.example"}).status_code == 403


def test_tailnet_host_is_allowed():
    assert server.host_ok("my-mac.tail1234.ts.net:8443") and server.host_ok("127.0.0.1:8790")
    assert not server.host_ok("ts.net.evil.example")


def test_old_tab_cannot_talk_into_or_end_a_newer_call(client):
    old = client.post("/api/start").json()["call_id"]
    new = client.post("/api/start").json()["call_id"]
    assert old != new
    r = client.post("/api/talk", content=PCM, headers={"X-Call-Id": old, "X-Sample-Rate": "16000", "X-Format": "s16"})
    assert r.status_code == 409
    assert client.post("/api/end", headers={"X-Call-Id": old}).json().get("stale")
    assert server.state["active"] and server.state["call_id"] == new


@pytest.mark.parametrize("headers,body,code", [
    ({"X-Sample-Rate": "abc"}, PCM, 400),
    ({"X-Sample-Rate": "1000000", "X-Format": "s16"}, PCM, 400),
    ({"X-Sample-Rate": "16000", "X-Format": "wav"}, PCM, 400),
    ({"X-Sample-Rate": "16000", "X-Format": "s16"}, b"\x00\x00" * 16000 * 31, 413),
])
def test_bad_audio_is_rejected(client, headers, body, code):
    cid = client.post("/api/start").json()["call_id"]
    assert client.post("/api/talk", content=body, headers={**headers, "X-Call-Id": cid}).status_code == code


def test_odd_length_audio_is_trimmed(client):
    client.post("/api/start")
    events = talk(client, PCM + b"\x00")
    assert events[0] == {"heard": "Hi Santa, it's Maisie!"}


def test_each_sentence_audio_has_one_reader(client):
    url = client.post("/api/start").json()["audio"]
    assert client.get(url).status_code == 200
    assert client.get(url).status_code == 404


def test_corrupt_memory_is_set_aside(client):
    import os
    os.makedirs(server.MEMORY_DIR, exist_ok=True)
    with open(server.memory_file(), "w") as f:
        f.write("{not json")
    assert client.get("/api/status").json()["remembered_calls"] == 0
    assert any(n.startswith("calls.json.corrupt-") for n in os.listdir(server.MEMORY_DIR))


def test_talk_and_end_need_the_call_id(client):
    client.post("/api/start")
    r = client.post("/api/talk", content=PCM, headers={"X-Sample-Rate": "16000", "X-Format": "s16"})
    assert r.status_code == 409
    assert client.post("/api/end").json().get("stale") and server.state["active"]


@pytest.mark.parametrize("content", ["null", "[{}]", '{"a": 1}'])
def test_wrong_shape_memory_is_set_aside(client, content):
    import os
    os.makedirs(server.MEMORY_DIR, exist_ok=True)
    with open(server.memory_file(), "w") as f:
        f.write(content)
    assert client.get("/api/status").json()["remembered_calls"] == 0
    assert client.post("/api/start").status_code == 200


def test_forget_also_erases_set_aside_copies(client):
    import os
    os.makedirs(server.MEMORY_DIR, exist_ok=True)
    with open(server.memory_file(), "w") as f:
        f.write("{bad")
    client.get("/api/status")
    client.post("/api/forget")
    assert not [n for n in os.listdir(server.MEMORY_DIR) if n.startswith("calls.json")]
