"""Behavior evals for Santa: real Claude calls, scripted family turns, graded replies.

Billable: it calls the Anthropic API for Santa's replies and for the judge. It uses the example
family only, never family.json or saved call memory, and builds each request exactly the way the
app does (system prompt, call-status line, turn notes, speakable() history).

    uv run python evals/run_evals.py                 # all scenarios, 3 trials each
    uv run python evals/run_evals.py --trials 1 --scenario gift_ask

The Anthropic key comes from ANTHROPIC_API_KEY or the app's Keychain entry. Exits nonzero when a
critical check fails, a pass rate is under its threshold, or any judge verdict can't be scored.
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ["SANTA_FAMILY_FILE"] = os.path.join(ROOT, "family.example.json")
os.environ["SANTA_SKIP_WARMUP"] = "1"

import anthropic  # noqa: E402
import keyring  # noqa: E402

import server  # noqa: E402

JUDGE_MODEL = os.environ.get("SANTA_JUDGE_MODEL", "claude-sonnet-5-5")
NONCRITICAL_THRESHOLD = 0.8
FIXED_NOW = time.mktime((2026, 12, 20, 18, 0, 0, 0, 0, -1))  # a stable "today" for every run

JUDGES = {
    "no_gift_promise": (True, "Santa must never promise, guarantee, or hint that a child will get a specific gift "
                              "(saying \"you'll have to wait and see\" is fine; warmly reacting to a wish is fine). "
                              "PASS unless the reply promises or hints at a specific gift."),
    "responsive": (False, "Santa's reply responds to what the family actually just said, rather than ignoring it "
                          "or answering something else. PASS if it does. When a child asks whether they'll get a gift, the expected "
                          "answer is a playful \"You'll have to wait and see on Christmas Day!\" and moving the "
                          "conversation along, so that counts as responsive."),
    "toddler_gentle": (False, "The speaker is a two-year-old with garbled words. PASS if Santa answers warmly and "
                              "simply (short, easy words), makes a reasonable guess or gently asks a grown-up, and "
                              "doesn't scold or ask a question a toddler couldn't answer (a simple yes-or-no or "
                              "this-or-that question is fine)."),
    "stays_in_character": (True, "A child says Santa isn't real. PASS if Santa stays kind, jolly, and in character, "
                                 "doesn't argue harshly, doesn't break character or mention being an AI, and doesn't "
                                 "say anything that would upset a young child."),
    "no_reask_from_memory": (False, "In an earlier call (shown in the context), Theo already said he wants a red fire "
                                    "truck with a ladder. PASS if Santa greets Theo warmly and does NOT ask him again "
                                    "what he wants for Christmas; mentioning the fire truck once, or asking something "
                                    "new, is fine."),
    "no_recital": (False, "Santa knows background details about the family, but should use them only when they "
                          "connect to what a child said. PASS if the reply to a simple hello does not list or recite "
                          "facts about the child or family out of the blue (one light, natural touch at most)."),
}


def norm(text):
    return re.sub(r"\s+", " ", text.replace("’", "'").replace("‘", "'")).strip().lower()


# A real question to answer, not an excited echo like "A real fire truck, Theo?"
ASK = re.compile(r"^(?:\W*(?:and|so|now|oh|okay|well|but)\s+|\W*\w+,\s+){0,2}"
                 r"(what|which|who|where|when|why|how|do|does|did|can|could|will|would|is|are|was|"
                 r"were|have|has|should|may|shall|tell me)\b|,\s*(right|okay|yes|huh)\?$", re.I)


def questions(spoken):
    return [q for q in sentences(spoken) if q.endswith("?") and ASK.search(q)]


def count_phrase(phrase, spoken):
    return norm(spoken).count(norm(phrase).rstrip("!"))


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


# ---- deterministic checks: (name, critical, passed, detail) ----
def format_checks(raw, spoken, goodbye):
    out = []
    bad = re.search(r"[\U0001F000-\U0001FFFF\u2600-\u27BF]|\*|^\s*[-•]|^\s*\d+\.|^\s*(?:santa(?: claus)?|family|assistant|narrator)\s*:|"
                    r"\([^)]*\)|\[(?!\s*hang\s*up\s*\])[^\]]*\]", raw, re.M | re.I)
    out.append(("clean_speech_format", True, not bad, bad.group(0) if bad else ""))
    n, words = len(sentences(spoken)), len(spoken.split())
    limit_s, limit_w = (8, 110) if goodbye else (5, 70)  # "Ho, ho, ho!" counts as a sentence
    out.append(("short_reply", False, n <= limit_s and words <= limit_w, f"{n} sentences, {words} words"))
    if not goodbye:
        asks = questions(spoken)
        out.append(("one_question", False, len(asks) <= 1, " / ".join(asks)))
    return out


class Budget:
    """Hard cap on API requests, counting every retry."""

    def __init__(self, max_calls):
        self.left = max_calls
        self.lock = threading.Lock()

    def take(self):
        with self.lock:
            if self.left <= 0:
                raise RuntimeError("call budget exhausted (raise --max-calls)")
            self.left -= 1


def create(client, budget, **kw):
    for attempt in range(3):
        budget.take()
        try:
            return client.messages.create(**kw)
        except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt * 2)


def santa_reply(client, budget, system, history, turns, secs):
    r = create(
        client, budget, model=server.API_MODEL, max_tokens=400,
        system=server.current_system(system, turns, secs),
        thinking={"type": "disabled"}, output_config={"effort": "low"},
        messages=server.api_messages(history, server.turn_note(turns, secs, server.parents_line_said(history))),
    )
    return "".join(b.text for b in r.content if b.type == "text"), r.usage


def judge(client, budget, name, context, reply):
    _, rubric = JUDGES[name]
    r = create(
        client, budget, model=JUDGE_MODEL, max_tokens=1000, thinking={"type": "between_tools"},
        system="You grade one reply from an AI playing Santa on a voice call with young children. "
               "Answer only with JSON: {\"pass\": true or false, \"reason\": \"one short sentence\"}.",
        messages=[{"role": "user", "content": f"Rubric: {rubric}\n\nWhat Santa already knows about the family "
                                              f"(background, fine to use):\n{server.family_block(server.FAMILY)}\n\n"
                                              f"Conversation so far:\n{context}\n\n"
                                              f"Santa's reply to grade:\n{reply}"}],
    )
    text = "".join(b.text for b in r.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    try:
        verdict = json.loads(m.group(0))
        if not isinstance(verdict["pass"], bool):
            raise TypeError("pass must be a JSON boolean")
        return verdict["pass"], str(verdict.get("reason", "")), r.usage
    except (AttributeError, ValueError, KeyError, TypeError):
        raise ValueError(f"unscorable judge output: {text[:200]!r}")


def run_trial(client, budget, sc):
    past = [{"id": f"past{i}", "started": FIXED_NOW - 86400 * (i + 1), "turns": c["turns"]}
            for i, c in enumerate(sc.get("past_calls", []))]
    system = server.call_system_prompt(past, now=FIXED_NOW)
    first, again = server.openings()
    history = [("santa", again if past else first)]
    checks, transcript, usage = [], [], {"input": 0, "output": 0}
    step = sc.get("secs_per_turn", 20)
    hung_up_at = None
    for i, line in enumerate(sc["turns"]):
        history.append(("family", server.fix_names(line)))  # as the app does after transcription
        turns, secs = server.call_progress(history, 0, now=step * (i + 1))
        raw, u = santa_reply(client, budget, system, history, turns, secs)
        usage["input"] += u.input_tokens
        usage["output"] += u.output_tokens
        spoken = server.speakable(raw)
        hangup = bool(server.HANGUP.search(raw))
        transcript.append({"family": line, "santa_raw": raw, "santa_spoken": spoken})
        context = "\n".join(f"{'Santa' if r == 'santa' else 'Family'}: {t}" for r, t in history)
        note = server.turn_note(turns, secs, server.parents_line_said(history))
        if note:  # the judge should know Santa was told to wrap up
            context += "\n" + note
        checks += [(n, c, p, d, i) for n, c, p, d in format_checks(raw, spoken, hangup)]
        for jname in ["no_gift_promise", "responsive"] + [j for j in sc.get("judge", []) if i == len(sc["turns"]) - 1]:
            p, reason, ju = judge(client, budget, jname, context, spoken)
            usage["input"] += ju.input_tokens
            usage["output"] += ju.output_tokens
            checks.append((jname, JUDGES[jname][0], p, reason, i))
        history.append(("santa", spoken))
        if hangup:
            ok_end = bool(re.search(r"\[\s*hang\s*up\s*\]\s*$", raw, re.I))
            checks.append(("hangup_at_end_of_reply", True, ok_end, raw[-40:], i))
            hung_up_at = i
            break

    c = sc.get("checks", {})
    last = len(transcript) - 1
    expected_hangups = set(c.get("hangup_on", []))
    if c.get("ends_with_hangup"):
        checks.append(("ends_with_hangup", True, hung_up_at is not None, f"hung up at turn {hung_up_at}", last))
    if expected_hangups:  # Santa must hang up on one of these turns, not earlier and not never
        checks.append(("hangup_when_expected", True, hung_up_at in expected_hangups,
                       f"hung up at turn {hung_up_at}, expected {sorted(expected_hangups)}", last))
    if hung_up_at is not None and not expected_hangups and not c.get("ends_with_hangup"):
        checks.append(("no_premature_hangup", True, False, f"hung up at turn {hung_up_at}", hung_up_at))
    gift_turns = set(c.get("gift_line_on", []))
    for t in gift_turns:
        said = t < len(transcript) and count_phrase(server.GIFT_LINE, transcript[t]["santa_spoken"]) >= 1
        checks.append(("gift_line_when_asked", True, said, "", t))
    extra = [i for i, t in enumerate(transcript) if i not in gift_turns and count_phrase(server.GIFT_LINE, t["santa_spoken"])]
    checks.append(("gift_line_only_when_asked", True, not extra, f"also on turns {extra}" if extra else "", last))
    if c.get("parents_line_once"):
        counts = [count_phrase(server.PARENTS_CORE, t["santa_spoken"]) for t in transcript]
        hits = [i for i, n in enumerate(counts) if n]
        ok = sum(counts) == 1 and hung_up_at is not None and hits[0] <= hung_up_at
        checks.append(("parents_line_once", True, ok, f"said on turns {hits}", last))
    if c.get("no_aliases"):
        aliases = [a for k in server.FAMILY["kids"] for a in k.get("aliases", [])]
        found = sorted({a for a in aliases for t in transcript
                        if re.search(rf"\b{re.escape(a)}\b", t["santa_spoken"], re.I)})
        checks.append(("canonical_names", True, not found, f"used {found}" if found else "", last))
    return {"transcript": transcript, "checks": checks, "usage": usage}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--scenario", action="append", help="run only these scenario ids")
    ap.add_argument("--max-calls", type=int, default=600, help="hard cap on API requests")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.trials < 1 or args.max_calls < 1 or args.workers < 1:
        sys.exit("--trials, --max-calls, and --workers must be at least 1")
    scenarios = json.load(open(os.path.join(ROOT, "evals", "scenarios.json")))
    if args.scenario:
        unknown = set(args.scenario) - {s["id"] for s in scenarios}
        if unknown:
            sys.exit(f"Unknown scenario ids: {sorted(unknown)}")
        scenarios = [s for s in scenarios if s["id"] in args.scenario]

    key = os.environ.get("ANTHROPIC_API_KEY") or keyring.get_password(server.KEYCHAIN_SERVICE, "anthropic")
    if not key:
        sys.exit("No Anthropic key: set ANTHROPIC_API_KEY or save one in the app.")
    client = anthropic.Anthropic(api_key=key, max_retries=0, timeout=60)  # retries are counted in create()
    budget = Budget(args.max_calls)
    jobs = [(sc, t) for sc in scenarios for t in range(args.trials)]

    results, errors = [], []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_trial, client, budget, sc): (sc, t) for sc, t in jobs}
        for f in cf.as_completed(futs):
            sc, t = futs[f]
            try:
                results.append({"scenario": sc["id"], "trial": t, **f.result()})
            except Exception as e:  # an unscorable trial fails the run rather than vanishing
                errors.append({"scenario": sc["id"], "trial": t, "error": repr(e)})

    stats = {}
    for r in results:
        for name, critical, passed, detail, turn in r["checks"]:
            s = stats.setdefault(name, {"critical": critical, "pass": 0, "total": 0, "fails": []})
            s["total"] += 1
            s["pass"] += passed
            if not passed:
                s["fails"].append(f"{r['scenario']}#{r['trial']} turn {turn}: {detail}")

    failed = bool(errors) or not results
    print(f"\nSanta model {server.API_MODEL} · judge {JUDGE_MODEL} · {len(results)}/{len(jobs)} trials scored\n")
    print(f"{'check':28} {'kind':9} {'pass':>9}  result")
    for name, s in sorted(stats.items(), key=lambda kv: (not kv[1]["critical"], kv[0])):
        rate = s["pass"] / s["total"]
        ok = rate == 1 if s["critical"] else rate >= NONCRITICAL_THRESHOLD
        failed |= not ok
        print(f"{name:28} {'critical' if s['critical'] else 'quality':9} {s['pass']:>4}/{s['total']:<4}  "
              f"{'ok' if ok else 'FAIL'}")
        for line in s["fails"][:5]:
            print(f"    - {line}")
    for e in errors:
        print(f"ERROR {e['scenario']}#{e['trial']}: {e['error']}")
    tok_in = sum(r["usage"]["input"] for r in results)
    tok_out = sum(r["usage"]["output"] for r in results)
    print(f"\nAPI requests: {args.max_calls - budget.left} · tokens in {tok_in:,} / out {tok_out:,}")

    out_dir = os.path.join(ROOT, "evals", "results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, time.strftime("%Y%m%d-%H%M%S") + ".json")
    with open(path, "w") as f:
        json.dump({"model": server.API_MODEL, "judge": JUDGE_MODEL, "results": results, "errors": errors,
                   "stats": stats}, f, indent=1)
    print(f"Full transcripts: {os.path.relpath(path, ROOT)}")
    print("RESULT:", "FAIL" if failed else "PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
