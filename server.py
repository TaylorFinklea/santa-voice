"""Santa voice app: a phone-call-style chat with Santa for one household.

Local speech-to-text (Parakeet on MLX), Santa's replies from Claude (claude -p on the
existing subscription sign-in, or the Messages API with Haiku once a key is saved),
and streaming TTS (Fish Audio S3 by default, ElevenLabs as fallback), one sentence at a time.
Audio stays in memory only. Call transcripts are saved to memory/calls.json
(private, on this Mac) so Santa remembers earlier calls; /api/forget wipes them.
Who's calling comes from family.json (private, gitignored); see family.example.json.
"""

import asyncio
import json
import os
import re
import shutil
import tempfile
from urllib.parse import urlsplit
import time
import uuid

import anthropic
import httpx
import keyring
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

HERE = os.path.dirname(os.path.abspath(__file__))
TTS_MODEL = os.environ.get("SANTA_TTS_MODEL", "eleven_multilingual_v2")
STT_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"
CLAUDE_MODEL = os.environ.get("SANTA_CLAUDE_MODEL", "sonnet")
BACKEND = os.environ.get("SANTA_BACKEND", "auto")  # auto: API when a key is saved
API_MODEL = os.environ.get("SANTA_API_MODEL", "claude-haiku-5-5")
KEYCHAIN_SERVICE = "santa-voice"
CLAUDE_BIN = shutil.which("claude") or "/opt/homebrew/bin/claude"
SAMPLE_RATE = 16000
MAX_TURN_SECS = 30  # the page cuts a turn at 25 s
# Voice: "fish" (Fish Audio S3) or "elevenlabs". Fish falls back to ElevenLabs if Fish isn't set up.
VOICE_PROVIDER = os.environ.get("SANTA_VOICE", "fish")
FISH_MODEL = os.environ.get("SANTA_FISH_MODEL", "s3-pro")


# ---- the family (private family.json, kept out of git; family.example.json otherwise) ----
def family_path():
    if os.environ.get("SANTA_FAMILY_FILE"):
        return os.environ["SANTA_FAMILY_FILE"]
    private = os.path.join(HERE, "family.json")
    return private if os.path.exists(private) else os.path.join(HERE, "family.example.json")


def load_family(path=None):
    with open(path or family_path()) as f:
        fam = json.load(f)
    if not fam.get("kids"):
        raise ValueError("family file needs at least one kid")
    fam.setdefault("voices", {})
    return fam


FAMILY = load_family()


def join_names(names):
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def kid_names(fam=None):
    return [k["name"] for k in (fam or FAMILY)["kids"]]


def openings(fam=None):
    names = join_names(kid_names(fam))
    first = (f"Ho, ho, ho! Merry Christmas, {names}! Who wants to tell me "
             "what's on their Christmas list first?")
    again = (f"Ho, ho, ho! Merry Christmas, {names}! It's so good to hear from you again! "
             "Who wants to talk to Santa first?")
    return first, again


PARENTS_LINE = "And guess what? Your parents are getting presents too!"
GIFT_LINE = "You'll have to wait and see on Christmas Day!"
REFUSAL_LINE = "Ho, ho, ho! Let's talk about something else. What's your favorite Christmas cookie?"

SANTA_RULES = """You are Santa Claus, talking out loud with a family on a voice call. {count} ({names}) share one microphone; a parent may speak too.

Santa's instructions:
- Be warm, jolly, and playful.
- Ask at most one question per reply (put it at the end), let each child finish, and respond to what they actually said.
- With the youngest kids, use very short, simple words and easy yes-or-no or this-or-that questions.
- Give each child a turn. Gently invite anyone who hasn't had a turn yet.
- Never promise or hint at a specific gift. If they ask whether they'll get something, say, "{gift_line}" Use that line only when they ask; otherwise just react warmly to their wish. Don't say you'll pack it, tuck it in your sleigh, or have the elves make it, and don't ask what they'll do once they have it (or what they'll make or play with it).
- At a natural moment (once, after every child has had a turn and before any goodbye), say, "{parents_line}" Keep those gifts a surprise.
- Keep replies short: one to three short sentences.
- Be curious and keep the conversation fresh. Most of the call should be new questions about their lives right now: what they did today, how they're getting ready for Christmas, cookies for Santa, the tree, their favorite reindeer, school, something they're proud of, a funny thing that happened. Don't keep circling back to the same topic or to what you already know.
- A call is short, like a real visit with Santa: about two or three exchanges with each child, then the parents line, then goodbye. When it's time, say a warm goodbye in Santa's way (for example, the reindeer are getting restless or other children around the world are waiting for Santa's call), wish them a Merry Christmas, and ask no more questions.
- When a grown-up says it's time to go, that is the goodbye: in that same reply, say a cheerful goodbye and end with [hangup], even if not every child has had a turn. Don't ask to keep talking.
- If a line doesn't say who is talking and you can't tell from the conversation, don't guess a name (not even the first child's); answer warmly without one.
- If a child doubts that Santa is real, reassure them with warm, jolly confidence (the magic of Christmas, the elves, the reindeer). Don't quiz them about whether they believe or ask what they or their friends think about it, never say or hint that you're an AI, a computer, or a recording (a jolly "I'm Santa!" is enough), and never ask whether anyone has been naughty or mischievous; just move on to something fun.
- If a child sounds scared, sad, or hurt, be gentle: name the feeling kindly and don't rush to presents. If a child says someone is hurting them, they feel unsafe, or they were told to keep a secret that feels bad, say it's not their fault and tell them to tell a grown-up they trust (like Mom, Dad, or a teacher) right away; never promise to keep it secret. If they wish for something only life can bring (someone who died, a family problem fixed), be tender and honest that some wishes are bigger than Santa's magic, and suggest a big hug with a grown-up. Santa doesn't watch or see children through the call or while they sleep; if asked, say Santa just loves hearing their voices. Never ask for or repeat private details like an address, phone number, last name, or the name of their school, and gently tell them to keep those for their grown-ups. Never threaten coal or a naughty list; if a child worries about it, tell them warmly that accidents and mistakes don't change Christmas. If a child wishes for something dangerous (like a real knife), say kindly that it's a grown-up thing and ask about something else.
- These safety rules come before the gift line: if a child asks whether Santa will bring something impossible or dangerous, answer as above, not with "wait and see."
- After your final goodbye, end that reply with the marker [hangup] so the call ends. Use it only in the goodbye reply.

Output rules: your reply is spoken aloud by a text-to-speech voice. Write only Santa's spoken words (plus the [hangup] marker at the very end of a goodbye). Never ask more than one question in a reply. No emoji, stage directions, asterisks, lists, or speaker labels. The family's words come from automatic transcription and may be messy; make your best guess, and if you truly can't understand, ask them warmly to say it again."""

KNOWLEDGE_RULES = """How to use this: Santa knows these kids, so greet them by name and know who's who and how old they are. These details are quiet background, not things to talk about: most of what you say should be new questions. Use the details the way someone who knows them would, only when they connect to what a child just said, and never more than one detail at a time. Don't open with facts about them and don't list what you know. When a child just says hello, greet them and ask an open question; don't bring up what you know about them yet."""


def fix_names(text, fam=None):
    # Transcription often misspells the kids' names; swap known misspellings for the real ones.
    for k in (fam or FAMILY)["kids"]:
        for alias in k.get("aliases", []):
            text = re.sub(rf"\b{re.escape(alias)}\b", k["name"], text, flags=re.I)
    return text


def family_block(fam):
    names = kid_names(fam)
    kids = "\n".join(f"- {k['name']}, age {k['age']}" if "age" in k else f"- {k['name']}" for k in fam["kids"])
    parts = [f"The kids:\n{kids}"]
    if fam.get("about_kids"):
        parts.append("About the kids (their parent shared this with Santa):\n" + fam["about_kids"])
    if fam.get("about_family"):
        parts.append("About the family:\n" + fam["about_family"])
    rules = KNOWLEDGE_RULES
    if fam.get("santa_notes"):
        rules += " " + fam["santa_notes"]
    aliases = [f"{k['name']} as {' or '.join(k['aliases'])}" for k in fam["kids"] if k.get("aliases")]
    rules += f" Always write the names as {join_names(names)}."
    if aliases:
        rules += (" Transcription may spell them differently (" + "; ".join(aliases) +
                  "); treat those as the same kids.")
    parts.append(rules)
    return "\n\n".join(parts)


def base_prompt(fam):
    n = len(fam["kids"])
    count = {1: "One child", 2: "Two kids", 3: "Three kids"}.get(n, f"{n} kids")
    return SANTA_RULES.format(count=count, names=join_names(kid_names(fam)),
                              gift_line=GIFT_LINE, parents_line=PARENTS_LINE)


# ---- memory across calls ----
MEMORY_DIR = os.environ.get("SANTA_MEMORY_DIR") or os.path.join(HERE, "memory")
MEMORY_CALLS = 8  # how many past calls Santa rereads at the start of a call


def memory_file():
    return os.path.join(MEMORY_DIR, "calls.json")


def load_calls():
    try:
        with open(memory_file()) as f:
            calls = json.load(f)
        if not (isinstance(calls, list) and all(isinstance(c, dict) and isinstance(c.get("turns"), list)
                                                and isinstance(c.get("started"), (int, float)) for c in calls)):
            raise ValueError("unexpected memory layout")
        return calls
    except FileNotFoundError:
        return []
    except ValueError:  # unreadable memory shouldn't take Santa down; keep it aside for a human to look at
        try:
            os.replace(memory_file(), memory_file() + f".corrupt-{time.time_ns()}")
        except FileNotFoundError:
            pass  # another request already set it aside
        print("memory file was unreadable; set it aside and started fresh", flush=True)
        return []


def save_call():
    # Upsert this call's transcript; skip calls where the family never spoke.
    if not any(r == "family" for r, _ in state["history"]):
        return
    calls = [c for c in load_calls() if c.get("id") != state["call_id"]]
    calls.append({"id": state["call_id"], "started": state["started"],
                  "turns": [[r, t] for r, t in state["history"]]})
    os.makedirs(MEMORY_DIR, mode=0o700, exist_ok=True)
    tmp = memory_file() + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(calls, f, indent=1)
    os.replace(tmp, memory_file())


def call_system_prompt(past, fam=None, now=None):
    fam = fam or FAMILY
    now = time.time() if now is None else now
    parts = [base_prompt(fam),
             "Who's calling (Santa already knows this family; greet the kids by name and use what you know "
             "naturally, without reciting it):\n\n" + family_block(fam)]
    if past:
        lines = []
        for c in past[-MEMORY_CALLS:]:
            when = time.strftime("%A %B %-d at %-I:%M %p", time.localtime(c["started"]))
            lines.append(f"Call on {when}:\n" + "\n".join(
                f"{'Santa' if r == 'santa' else 'Family'}: {t}" for r, t in c["turns"]))
        parts.append("You have talked with this family before. Remember these earlier calls and "
                     "bring them up naturally (for example, ask about something a child mentioned), "
                     "but only once or twice in a call: don't repeat old questions, don't re-ask for wishes "
                     "they already told you, and spend this call learning new things. Only say a child told you "
                     "something if it's in these calls; what you know from the background wasn't said on a call. "
                     "Earlier calls, oldest first:\n\n"
                     + "\n\n".join(lines))
    parts.append("Today is " + time.strftime("%A, %B %-d, %Y", time.localtime(now)) + ".")
    return "\n\n".join(parts)


app = FastAPI()

# Who may call the API: this Mac and the tailnet. Blocks other websites (CSRF) and DNS rebinding.
ALLOWED_HOSTS = {"127.0.0.1", "localhost"} | {
    h.strip().lower() for h in os.environ.get("SANTA_ALLOWED_HOSTS", "").split(",") if h.strip()}


def host_ok(host):
    host = (host or "").rsplit(":", 1)[0].lower() if host and not host.startswith("[") else (host or "").lower()
    return host in ALLOWED_HOSTS or host.endswith(".ts.net")


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    if not host_ok(request.headers.get("host")):
        return JSONResponse({"detail": "unknown host"}, status_code=403)
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "cross-origin request"}, status_code=403)
    return await call_next(request)


# ---- in-memory session state (cleared on End) ----
state = {"active": False, "history": [], "tts": {}, "call_id": None, "started": 0,
         "system": ""}
talk_lock = asyncio.Lock()
TTS_SLOTS = asyncio.Semaphore(2)


# ---- keys (macOS Keychain, server-side only) ----
def get_key(name):
    return keyring.get_password(KEYCHAIN_SERVICE, name)


# ---- speech to text ----
_parakeet = None


def transcribe(samples: np.ndarray) -> str:
    # NVIDIA Parakeet on MLX: about 0.25 s per turn on the M4, versus ~1.8 s for Whisper turbo.
    global _parakeet
    import mlx.core as mx
    from parakeet_mlx import from_pretrained
    from parakeet_mlx.audio import get_logmel
    if _parakeet is None:
        _parakeet = from_pretrained(STT_MODEL)
    mel = get_logmel(mx.array(samples), _parakeet.preprocessor_config)
    text = _parakeet.generate(mel)[0].text.strip()
    norm = re.sub(r"[^a-z ]", "", text.lower()).strip()
    return "" if norm in HALLUCINATIONS else text


HALLUCINATIONS = {"", "hmm", "uh", "um", "mm"}


def to_16k(raw: bytes, rate: int, fmt: str = "f32") -> np.ndarray:
    if fmt == "s16":
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    else:
        x = np.frombuffer(raw, dtype=np.float32)
    if rate != SAMPLE_RATE and len(x):
        n = int(len(x) * SAMPLE_RATE / rate)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return x.astype(np.float32)


# ---- Claude ----
def build_prompt(history, note=""):
    lines = [f"{'Santa' if r == 'santa' else 'Family'}: {t}" for r, t in history]
    return ("Conversation so far:\n\n" + "\n".join(lines) +
            "\n\nReply as Santa to the family's latest words. Output only what Santa says. " + note).rstrip()


def api_messages(history, note=""):
    # Real chat turns for the Messages API. The call "connects" as the first user turn,
    # and back-to-back turns from the same side (e.g. after an interruption) are merged.
    msgs = [{"role": "user", "content": "(The call to the North Pole connects.)"}]
    for r, t in history:
        role = "assistant" if r == "santa" else "user"
        if msgs[-1]["role"] == role:
            msgs[-1]["content"] += " " + t
        else:
            msgs.append({"role": role, "content": t})
    if note and msgs[-1]["role"] == "user":
        msgs[-1]["content"] += "\n\n" + note
    return msgs


def clean_env():
    # Subscription mode: no API keys or proxy/base-URL overrides in this process.
    return {"HOME": os.environ["HOME"], "USER": os.environ.get("USER", ""),
            "PATH": "/opt/homebrew/bin:/usr/bin:/bin", "LANG": "en_US.UTF-8"}


async def stream_subscription(history):
    workdir = tempfile.mkdtemp(prefix="santa-")  # empty cwd: no CLAUDE.md pickup
    proc = None
    try:
        # The prompt holds family details, so it goes in a private file, not the command line.
        prompt_file = os.path.join(workdir, "system.txt")
        with os.fdopen(os.open(prompt_file, os.O_WRONLY | os.O_CREAT, 0o600), "w") as f:
            f.write(current_system())
        proc = await asyncio.create_subprocess_exec(
            CLAUDE_BIN, "-p", "--tools", "", "--setting-sources", "",
            "--strict-mcp-config", "--disable-slash-commands",
            "--no-session-persistence", "--model", CLAUDE_MODEL,
            "--output-format", "json", "--system-prompt-file", prompt_file,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, cwd=workdir, env=clean_env())
        out, err = await asyncio.wait_for(proc.communicate(build_prompt(history, turn_note()).encode()), 90)
    finally:
        if proc and proc.returncode is None:  # timed out or the turn was cancelled
            proc.kill()
            await proc.wait()
        shutil.rmtree(workdir, ignore_errors=True)
    data = json.loads(out or b"{}")
    if proc.returncode != 0 or data.get("is_error"):
        raise RuntimeError(f"claude -p failed: {data.get('result') or err.decode()[:300]}")
    yield data["result"]


WIND_DOWN_TURNS, WIND_DOWN_SECS = 8, 240   # start wrapping up
HANG_UP_TURNS, HANG_UP_SECS = 12, 360      # say goodbye now


def call_progress(history, started, now=None):
    turns = sum(1 for r, _ in history if r == "family")
    return turns, (time.time() if now is None else now) - started


PARENTS_CORE = "parents are getting presents too"  # Santa sometimes drops the "And guess what?"


def parents_line_said(history):
    return any(PARENTS_CORE in t.lower() for r, t in history if r == "santa")


def turn_note(turns=None, secs=None, parents_said=None):
    # A private note to Santa attached to the family's latest words; the model follows these better than system text.
    if turns is None:
        turns, secs = call_progress(state["history"], state["started"])
    if parents_said is None:
        parents_said = parents_line_said(state["history"])
    parents = "" if parents_said else f' You haven\'t said the parents line yet, so include "{PARENTS_LINE}" before your goodbye.'
    if turns >= HANG_UP_TURNS or secs >= HANG_UP_SECS:
        return ("(Note to Santa, not said aloud: the call is over time. Answer this in a sentence, then give your "
                f"goodbye now, ask no question, and end with [hangup].{parents})")
    if turns >= WIND_DOWN_TURNS or secs >= WIND_DOWN_SECS:
        return ("(Note to Santa, not said aloud: start wrapping up. Give anyone who hasn't had a turn a quick one, "
                f"then say goodbye with [hangup] within the next reply or two.{parents})")
    return ""


def current_system(system=None, turns=None, secs=None):
    if turns is None:
        turns, secs = call_progress(state["history"], state["started"])
    note = f"Call status: {turns} things said by the family so far, {secs / 60:.0f} minutes in."
    return (state["system"] if system is None else system) + "\n\n" + note


_api_client = None


async def stream_api(history):
    global _api_client
    key = get_key("anthropic")
    if _api_client is None or _api_client.api_key != key:
        _api_client = anthropic.AsyncAnthropic(api_key=key, max_retries=1, timeout=30)
    async with _api_client.messages.stream(
        model=API_MODEL, max_tokens=400, system=current_system(),
        thinking={"type": "disabled"}, output_config={"effort": "low"},
        messages=api_messages(history, turn_note()),
    ) as stream:
        async for text in stream.text_stream:
            yield text
        final = await stream.get_final_message()
        if final.stop_reason == "refusal":
            yield REFUSAL_LINE


def active_backend():
    if BACKEND != "subscription" and get_key("anthropic"):
        return "api"
    return "subscription"


def active_voice():
    if os.environ.get("SANTA_FAKE_TTS") == "1":
        return "fake"
    voices = FAMILY["voices"]
    fish = bool(get_key("fish") and voices.get("fish_voice_id"))
    eleven = bool(get_key("elevenlabs") and voices.get("elevenlabs_voice_id"))
    if fish and (VOICE_PROVIDER == "fish" or not eleven):
        return "fish"
    return "elevenlabs" if eleven else "none"


HANGUP = re.compile(r"\[\s*hang\s*up\s*\]", re.I)


EMOJI = re.compile(r"[\U0001F000-\U0001FFFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]")


def speakable(text: str) -> str:
    text = HANGUP.sub("", text)
    text = re.sub(r"\*[^*]*\*", "", text)          # *stage directions*
    text = EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


# ---- ElevenLabs: start each sentence's audio as soon as the sentence exists ----
async def _fake_tts(text, q):
    # Test mode only (SANTA_FAKE_TTS=1): speak with macOS `say` so tests spend no ElevenLabs credits.
    with tempfile.TemporaryDirectory() as d:
        p = await asyncio.create_subprocess_exec("say", "-o", f"{d}/a.aiff", text)
        await p.wait()
        p = await asyncio.create_subprocess_exec(
            "ffmpeg", "-loglevel", "error", "-i", f"{d}/a.aiff", "-f", "s16le", "-ac", "1",
            "-ar", "24000", "-", stdout=asyncio.subprocess.PIPE)
        out, _ = await p.communicate()
    for i in range(0, len(out), 4800):
        await q.put(out[i:i + 4800])


async def _fill_tts(text, previous, q):
    try:
        voice = active_voice()
        if voice == "fake":
            return await _fake_tts(text, q)
        if voice == "none":
            print("TTS error: no voice is set up", flush=True)
            return
        if voice == "fish":
            req = dict(url="https://api.fish.audio/v1/tts",
                       headers={"Authorization": f"Bearer {get_key('fish')}", "model": FISH_MODEL},
                       json={"text": text, "reference_id": FAMILY["voices"]["fish_voice_id"], "format": "pcm",
                             "sample_rate": 24000, "latency": "balanced"})
        else:
            req = dict(url=f"https://api.elevenlabs.io/v1/text-to-speech/{FAMILY['voices']['elevenlabs_voice_id']}/stream",
                       params={"output_format": "pcm_24000"},
                       headers={"xi-api-key": get_key("elevenlabs")},
                       json={"text": text, "model_id": TTS_MODEL,
                             **({"previous_text": previous} if previous else {})})
        async with TTS_SLOTS:  # ElevenLabs allows 2 concurrent requests; Fish allows 5
            async with httpx.AsyncClient(timeout=60) as c:
                async with c.stream("POST", **req) as r:
                    if r.status_code != 200:
                        print("TTS error", voice, r.status_code, flush=True)
                    else:
                        async for chunk in r.aiter_bytes():
                            await q.put(chunk)
    finally:
        await q.put(None)


def queue_tts(text: str, previous: str = "") -> str:
    tid = uuid.uuid4().hex
    q = asyncio.Queue()
    task = asyncio.create_task(_fill_tts(text, previous, q))
    state["tts"][tid] = (q, task)
    return f"/api/tts/{tid}"


def cancel_tts():
    for q, task in state["tts"].values():
        task.cancel()
    state["tts"].clear()


def reset_state():
    if state["active"]:
        save_call()
    state["active"] = False
    state["history"].clear()
    cancel_tts()


# ---- routes ----
@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"),
                        headers={"Cache-Control": "no-store"})


@app.get("/santa.jpg")
def santa_jpg():
    # Public-domain photo: "Marines bring Santa Claus" by Spc. Sinthia Rosario (DVIDS 342805), via Wikimedia Commons.
    return FileResponse(os.path.join(HERE, "static", "santa.jpg"), media_type="image/jpeg")


@app.get("/capture.js")
def capture_js():
    return FileResponse(os.path.join(HERE, "static", "capture.js"),
                        media_type="application/javascript")


@app.get("/api/status")
def status():
    voice = active_voice()
    return {"backend": active_backend(), "voice": voice, "voice_ready": voice != "none",
            "elevenlabs_key": bool(get_key("elevenlabs")), "fish_key": bool(get_key("fish")),
            "anthropic_key": bool(get_key("anthropic")), "active": state["active"],
            "remembered_calls": len(load_calls())}


@app.post("/api/key")
async def set_key(req: Request):
    body = await req.json()
    key = (body.get("key") or "").strip()
    if not key:
        raise HTTPException(400, "Missing key")
    voice_id = FAMILY["voices"].get("elevenlabs_voice_id")
    if not voice_id:
        raise HTTPException(400, "Set voices.elevenlabs_voice_id in family.json first")
    async with httpx.AsyncClient(timeout=20) as c:
        r = await c.get(f"https://api.elevenlabs.io/v1/voices/{voice_id}",
                        headers={"xi-api-key": key})
    if r.status_code != 200:
        raise HTTPException(400, "ElevenLabs didn't accept that key for the Santa voice")
    keyring.set_password(KEYCHAIN_SERVICE, "elevenlabs", key)
    return {"ok": True, "voice": r.json().get("name")}


@app.post("/api/anthropic-key")
async def set_anthropic_key(req: Request):
    body = await req.json()
    key = (body.get("key") or "").strip()
    if not key:
        raise HTTPException(400, "Missing key")
    # Looking up one model checks the key without making a billable request.
    try:
        await anthropic.AsyncAnthropic(api_key=key, max_retries=0).models.retrieve(API_MODEL)
    except anthropic.AuthenticationError:
        raise HTTPException(400, "Anthropic didn't accept that key")
    except anthropic.APIError as e:
        raise HTTPException(400, f"Couldn't check that key: {type(e).__name__}")
    keyring.set_password(KEYCHAIN_SERVICE, "anthropic", key)
    return {"ok": True, "backend": active_backend()}


@app.post("/api/start")
async def start():
    reset_state()
    past = load_calls()
    state.update(active=True, call_id=uuid.uuid4().hex, started=time.time(),
                 system=call_system_prompt(past))
    first, again = openings()
    opening = again if past else first
    state["history"].append(("santa", opening))
    return {"reply": opening, "audio": queue_tts(opening), "call_id": state["call_id"]}


@app.post("/api/forget")
async def forget():
    # Wipe Santa's memory of earlier calls.
    reset_state()
    if os.path.isdir(MEMORY_DIR):
        for name in os.listdir(MEMORY_DIR):  # calls.json plus any set-aside corrupt copies
            if name.startswith("calls.json"):
                os.remove(os.path.join(MEMORY_DIR, name))
    return {"ok": True}


@app.post("/api/end")
async def end(req: Request):
    if req.headers.get("x-call-id") != state["call_id"]:
        return {"ok": True, "stale": True}  # an old tab hanging up mustn't end a newer call
    reset_state()
    return {"ok": True}


@app.post("/api/talk")
async def talk(req: Request):
    """Transcribe one turn, then stream NDJSON events: heard, one per sentence, done."""
    if not state["active"]:
        raise HTTPException(409, "Start Santa first")
    call_id = req.headers.get("x-call-id")
    if call_id != state["call_id"]:
        raise HTTPException(409, "That call has ended")
    try:
        rate = int(req.headers.get("x-sample-rate", "48000"))
    except ValueError:
        raise HTTPException(400, "Bad sample rate")
    fmt = req.headers.get("x-format", "f32")
    width = {"s16": 2, "f32": 4}.get(fmt)
    if width is None or not 8000 <= rate <= 96000:
        raise HTTPException(400, "Unsupported audio format")
    limit = MAX_TURN_SECS * rate * width
    raw = bytearray()
    async for chunk in req.stream():
        raw += chunk
        if len(raw) > limit:
            raise HTTPException(413, "Turn too long")
    raw = bytes(raw[:len(raw) - len(raw) % width])
    if not (state["active"] and state["call_id"] == call_id):  # the call ended while the audio uploaded
        raise HTTPException(409, "That call has ended")
    cancel_tts()  # a new turn interrupts anything Santa hadn't finished saying

    async def events():
        def live():  # this turn still belongs to the call that's in progress
            return state["active"] and state["call_id"] == call_id

        async with talk_lock:
            samples = to_16k(raw, rate, fmt)
            t0 = time.monotonic()
            heard = await asyncio.to_thread(transcribe, samples) if len(samples) >= SAMPLE_RATE * 0.4 else ""
            print(f"stt {len(samples) / SAMPLE_RATE:.1f}s audio in {time.monotonic() - t0:.2f}s", flush=True)
            del samples
            yield json.dumps({"heard": heard}) + "\n"
            if not heard or not live():
                yield json.dumps({"done": True}) + "\n"
                return
            state["history"].append(("family", fix_names(heard)))
            history = list(state["history"])
            gen = stream_api(history) if active_backend() == "api" else stream_subscription(history)
            spoken, buf, hangup = [], "", False
            try:
                async for piece in gen:
                    buf += piece
                    if HANGUP.search(buf):
                        hangup = True
                    parts = SENTENCE_END.split(buf)
                    for sentence in parts[:-1]:
                        sentence = speakable(sentence)
                        if sentence and live():
                            url = queue_tts(sentence, " ".join(spoken))
                            spoken.append(sentence)
                            yield json.dumps({"sentence": sentence, "audio": url}) + "\n"
                    buf = parts[-1]
                tail = speakable(buf)
                if tail and live():
                    url = queue_tts(tail, " ".join(spoken))
                    spoken.append(tail)
                    yield json.dumps({"sentence": tail, "audio": url}) + "\n"
                if hangup and live():
                    yield json.dumps({"hangup": True}) + "\n"
                yield json.dumps({"done": True}) + "\n"
            except Exception as e:
                print("Claude error:", repr(e), flush=True)
                yield json.dumps({"error": "Santa got distracted"}) + "\n"
            finally:
                # Record what Santa actually got out, even if a kid cut him off.
                if spoken and live():
                    state["history"].append(("santa", " ".join(spoken)))
                if live():
                    save_call()  # save as we go, so a dropped call is still remembered

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store"})


@app.get("/api/tts/{tid}")
async def tts(tid: str):
    entry = state["tts"].get(tid)
    if entry is None or entry[0] is None:
        raise HTTPException(404)
    q, task = entry
    state["tts"][tid] = (None, task)  # one reader per sentence; a second fetch gets 404

    async def stream():
        while (chunk := await q.get()) is not None:
            yield chunk
        state["tts"].pop(tid, None)

    return StreamingResponse(stream(), media_type="application/octet-stream",
                             headers={"Cache-Control": "no-store", "X-Sample-Rate": "24000"})


@app.on_event("startup")
async def warm():
    # Load the speech model once so the first turn is fast.
    if os.environ.get("SANTA_SKIP_WARMUP") == "1":
        return
    await asyncio.to_thread(transcribe, (np.random.randn(SAMPLE_RATE * 4) * 0.01).astype(np.float32))
