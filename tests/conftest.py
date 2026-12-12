import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Never touch the real family, memory, Keychain, or speech model from tests.
os.environ["SANTA_FAMILY_FILE"] = os.path.join(ROOT, "family.example.json")
os.environ["SANTA_SKIP_WARMUP"] = "1"
os.environ["SANTA_ALLOWED_HOSTS"] = "testserver"
os.environ.pop("SANTA_FAKE_TTS", None)

import server  # noqa: E402


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "MEMORY_DIR", str(tmp_path / "memory"))
    monkeypatch.setattr(server, "get_key", lambda name: None)
    monkeypatch.setattr(server.keyring, "get_password", lambda *a, **k: pytest.fail("tests must not read the Keychain"))
    monkeypatch.setattr(server.keyring, "set_password", lambda *a: pytest.fail("tests must not write the Keychain"))
    server.state.update(active=False, history=[], tts={}, call_id=None, started=0, system="")
    yield
    server.state["history"] = []
    server.state["tts"] = {}
