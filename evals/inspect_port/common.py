"""Shared pieces of the Inspect AI port: the original harness module, request configs, and spend control.

Importing this loads evals/run_evals.py by file path, which points SANTA_FAMILY_FILE at the example
family before `server` is imported, so the port never reads family.json.
"""
import atexit
import importlib.util
import json
import os
import sys
import tempfile
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_spec = importlib.util.spec_from_file_location("run_evals", os.path.join(ROOT, "evals", "run_evals.py"))
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)
server = ev.server

# run_evals points SANTA_FAMILY_FILE at the example family, but a `server` imported earlier keeps
# whatever family it loaded then. Refuse to run on anything but the example family.
_EXAMPLE_FAMILY = os.path.join(ROOT, "family.example.json")
if server.FAMILY != server.load_family(_EXAMPLE_FAMILY):
    raise RuntimeError("server was loaded with a family other than the example family; "
                       "import evals.inspect_port before server")

from inspect_ai.model import (  # noqa: E402
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    ModelOutput,
)

# Request settings: see FIDELITY.md for how each maps onto the Anthropic request Inspect sends.
SANTA_CONFIG = GenerateConfig(max_tokens=400, reasoning_effort="none", effort="low",
                              max_retries=2, attempt_timeout=60, cache_prompt=False)
JUDGE_CONFIG = GenerateConfig(max_tokens=1000, reasoning_effort="none",
                              max_retries=2, attempt_timeout=60, cache_prompt=False)
# The Anthropic SDK inside Inspect retries twice on its own by default; Inspect's max_retries is the only retry layer.
MODEL_ARGS = {"max_retries": 0}

PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}  # USD per million tokens, in / out


def to_chat(system: str, messages: list[dict]) -> list[ChatMessage]:
    out: list[ChatMessage] = [ChatMessageSystem(content=system)]
    for m in messages:
        cls = ChatMessageUser if m["role"] == "user" else ChatMessageAssistant
        out.append(cls(content=m["content"]))
    return out


_STOP = {"stop": "end_turn", "content_filter": "refusal"}


def reply_text(output: ModelOutput) -> tuple[str, str]:
    """The reply text as run_evals joins it (text blocks, no separator), and the Anthropic-style stop reason.

    Inspect turns some failed requests into an output with `error` set and stand-in text; run_evals
    would raise on those, so this does too.
    """
    if output.error:
        raise RuntimeError(f"model request failed: {output.error}")
    content = output.message.content
    text = content if isinstance(content, str) else "".join(c.text for c in content if c.type == "text")
    return text, _STOP.get(output.stop_reason, output.stop_reason)


def model_price(model: str) -> tuple[float, float]:
    if model.startswith("mockllm/"):
        return 0.0, 0.0  # Inspect's offline mock model, used by the tests
    return PRICES[model.split("/")[-1]]


def usd(model: str, input_tokens=0, output_tokens=0, cache_read=0, cache_write=0) -> float:
    p_in, p_out = model_price(model)
    return ((input_tokens or 0) + (cache_read or 0) + 2 * (cache_write or 0)) * p_in / 1e6 + (output_tokens or 0) * p_out / 1e6


class SpendGuard:
    """Refuses any paid call whose worst case would take the ledger past the ceiling."""

    def __init__(self, ceiling_usd: float, ledger: str | None):
        self.lock = threading.Lock()
        self.configure(ceiling_usd, ledger)

    def configure(self, ceiling_usd: float, ledger: str | None):
        self.ceiling, self.ledger = ceiling_usd, ledger
        self.spent = self.reserved = 0.0
        self.closed = False

    def ledger_total(self) -> float:
        if not self.ledger or not os.path.exists(self.ledger):
            return 0.0
        return sum(e["usd"] for e in json.load(open(self.ledger)))

    def reserve(self, model: str, max_out: int, est_in: int, attempts: int = 3) -> float:
        """Hold the worst case for one call: every attempt Inspect may make (max_retries=2) fully billed."""
        worst = attempts * usd(model, input_tokens=est_in, output_tokens=max_out)
        with self.lock:
            if self.ledger_total() + self.spent + self.reserved + worst > self.ceiling:
                raise RuntimeError(f"spend ceiling ${self.ceiling:.2f} would be passed")
            self.reserved += worst
        return worst

    def release(self, reserved: float) -> None:
        """Free a reservation whose call was never sent."""
        with self.lock:
            self.reserved = max(0.0, self.reserved - reserved)

    def forfeit(self, reserved: float) -> None:
        """A call failed after it may have been sent (a timeout can still be billed): count the whole reservation as spent."""
        with self.lock:
            self.reserved = max(0.0, self.reserved - reserved)
            self.spent += reserved

    def charge(self, model: str, usage, reserved: float = 0.0) -> None:
        """Add a call's real cost. `usage` is an Inspect ModelUsage or an Anthropic SDK Usage."""
        cost = usd(model,
                   input_tokens=getattr(usage, "input_tokens", 0),
                   output_tokens=getattr(usage, "output_tokens", 0),
                   cache_read=getattr(usage, "input_tokens_cache_read", None) or getattr(usage, "cache_read_input_tokens", 0),
                   cache_write=getattr(usage, "input_tokens_cache_write", None) or getattr(usage, "cache_creation_input_tokens", 0))
        with self.lock:
            self.spent += cost
            self.reserved = max(0.0, self.reserved - reserved)

    def close(self, step: str) -> None:
        """Append this step's spend to the ledger once; the file is replaced atomically."""
        with self.lock:
            if self.closed or not self.ledger:
                return
            entries = json.load(open(self.ledger)) if os.path.exists(self.ledger) else []
            entries.append({"step": step, "usd": round(self.spent, 6)})
            fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(self.ledger)), suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(entries, f, indent=1)
            os.replace(tmp, self.ledger)
            self.closed = True


GUARD = SpendGuard(0.0, None)  # refuses every paid call until run.py or compare sets the ceiling and ledger


def set_guard(ceiling_usd: float, ledger: str | None, step: str | None = None) -> None:
    """Point the shared guard at a ledger. With a step name, the step's spend is recorded at exit even if it crashes."""
    GUARD.configure(ceiling_usd, ledger)
    if ledger and step:
        atexit.register(GUARD.close, step)
