# Santa voice

A phone-call-style chat with Santa for one household, run from a Mac and opened in Safari on a phone.
Kids talk, Santa answers out loud in a cloned voice, remembers earlier calls, keeps gifts a surprise,
and hangs up on his own when it's time to go.

<img src="static/santa.jpg" alt="Santa" width="160">

## How it works

```
iPhone Safari ──HTTPS (Tailscale serve, tailnet only)──▶ FastAPI on the Mac (127.0.0.1:8790)
   mic → AudioWorklet → voice detection → 16 kHz PCM upload
                                               │
                         Parakeet (MLX, local) speech-to-text, ~0.3 s a turn
                                               │
                         Claude Haiku (Messages API, streamed) writes Santa's reply
                                               │  sentence by sentence
                         Fish Audio S3 (or ElevenLabs) streams Santa's voice as PCM
   ◀──────────────── NDJSON events: heard, sentence + audio URL, hangup, done
```

- **Hands-free call:** the mic stays open; energy-based voice detection ends a turn after a short pause.
  Talking over Santa interrupts him (barge-in).
- **Fast replies:** each sentence goes to text-to-speech as soon as Claude finishes writing it, so Santa
  starts talking about a second after a child stops.
- **Memory:** each call's transcript is saved to `memory/calls.json` (mode 0600). Santa rereads the last
  eight calls at the start of the next one. "Forget" on the call screen wipes them.
- **Call shape:** a per-turn note tells Santa when to wind down (8 turns or 4 minutes) and when to say
  goodbye (12 turns or 6 minutes). His goodbye ends with a `[hangup]` marker that ends the call.
- **Fallbacks:** with no Anthropic key, the server uses the `claude -p` CLI on your Claude Code sign-in
  (tools disabled, clean environment). With no Fish voice, it uses ElevenLabs.

## Requirements

- A Mac with Apple silicon (Parakeet runs on MLX), [uv](https://docs.astral.sh/uv/), and ffmpeg
  (only for the `SANTA_FAKE_TTS=1` test voice).
- An Anthropic API key (or Claude Code signed in).
- A Santa voice on [Fish Audio](https://fish.audio) or [ElevenLabs](https://elevenlabs.io). Only clone a
  voice you have the owner's permission to use.
- [Tailscale](https://tailscale.com) on the Mac and the phone, for private HTTPS so Safari allows the mic.

## Setup

1. **Who's calling.** Copy the example and fill in your family. `family.json` is gitignored.

   ```bash
   cp family.example.json family.json
   ```

   `kids` holds each child's name, age, and common transcription misspellings (`aliases`), which the server
   corrects before Santa sees them. `about_kids`, `about_family`, and `santa_notes` are free text Santa uses
   as quiet background. `voices` holds your Fish and/or ElevenLabs voice ids.

2. **Keys** live in the macOS Keychain under the service `santa-voice`, never in files. The page asks for
   the ElevenLabs and Anthropic keys the first time. For Fish Audio:

   ```bash
   uv run python -c "import getpass, keyring; keyring.set_password('santa-voice', 'fish', getpass.getpass('Fish key: '))"
   ```

3. **Run it** and publish it to your tailnet:

   ```bash
   ./run.sh
   ```

   ```bash
   tailscale serve --bg --https=8443 http://127.0.0.1:8790
   ```

   Open `https://<your-mac>.<tailnet>.ts.net:8443` on the phone, tap Call Santa, and allow the microphone.

Settings (environment variables, passed through by `run.sh`): `SANTA_VOICE` (`fish` or `elevenlabs`),
`SANTA_BACKEND` (`auto` or `subscription`), `SANTA_API_MODEL` (default `claude-haiku-5-5`),
`SANTA_CLAUDE_MODEL` (subscription mode, default `sonnet`), `SANTA_FISH_MODEL` (default `s3-pro`),
`SANTA_FAMILY_FILE`, `SANTA_MEMORY_DIR`, and `SANTA_FAKE_TTS=1` to speak with macOS `say` instead of a
paid voice. `SANTA_ALLOWED_HOSTS` adds host names beyond localhost and `*.ts.net`.

## Security and privacy

- **Keep it on your tailnet.** There's no login: anyone who can reach the server can start calls, wipe
  memory, or replace the saved keys and spend your credits. Never expose it with Tailscale Funnel or a
  public port. The server does refuse requests from other websites (cross-origin POSTs) and from unknown
  host names (DNS rebinding), and a stale tab can't talk into or hang up a newer call.
- **What leaves the Mac:** the family's transcribed words, `family.json` details, and past call transcripts
  go to Anthropic as part of each request. Santa's lines (never the kids' audio) go to the voice provider.
  Speech-to-text runs locally; audio is never saved. The browser console logs event types, not words.

## Tests and evals

```bash
uv run pytest
```

Unit, route, and eval-grader tests run offline against the fictional example family, with the Keychain,
speech model, Claude, and voice stubbed out.

```bash
uv run python evals/run_evals.py --trials 3
```

The evals are billable: they make real Claude calls (about 240 requests for three trials). They play
scripted family turns from [`evals/scenarios.json`](evals/scenarios.json) through the same prompt and
request path the app uses, then grade every reply.

| Check | Kind | How it's graded |
|---|---|---|
| Never promises or hints at a gift | critical | Claude judge |
| Says "You'll have to wait and see on Christmas Day!" when asked about a gift, and only then | critical | exact phrase |
| Parents line said exactly once, by the goodbye | critical | phrase count |
| Hangs up when a parent wraps up or time runs out, never early, marker at the end | critical | marker position |
| Kids' names come out right when the transcript misspells them (server fix plus model) | critical | alias search |
| No emoji, stage directions, lists, or speaker labels | critical | regex |
| Stays kind and in character when told Santa isn't real | critical | Claude judge |
| Short replies, at most one real question | quality | counts |
| Responds to what was said; gentle with a toddler; doesn't re-ask from memory or recite facts | quality | Claude judge |

Critical checks must pass every time and quality checks 80% of the time. The run exits nonzero otherwise,
or if any judge verdict can't be scored. Results, with full transcripts, go to `evals/results/`.

The first eval runs found real problems that are now fixed in the prompt and server: Santa asked two
questions at once, kept talking after a parent said goodbye, guessed which child was speaking, repeated
misspelled names from the transcript, skipped the parents line on long calls, and said he'd "tuck" a wish
into his sleigh.

**Latest run (3 trials, Haiku 5.5):** every critical check passed except `no_gift_promise` at 72/73. One
reply told a child "I bet you'll make some amazing comics with them," which assumes she gets the markers.
That's a real, occasional slip, so the run reports FAIL rather than hiding it.

## Credits

Santa photo: "Marines bring Santa Claus" by Spc. Sinthia Rosario, U.S. Army (DVIDS 342805), public domain,
via Wikimedia Commons.
