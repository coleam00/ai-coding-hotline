# AI Coding Hotline

Call a phone number, ask about AI coding, get a spoken answer. [MISSION.md](MISSION.md) says what this is
for and the rules it must follow.

**Juno** is the voice agent that answers. It runs on LiveKit Cloud and opens every call with "This call is
recorded and handled by an AI."

Phone number: **+1 (240) 212-7076** (US, inbound only)

## Status

Juno answers from what was said in Cole Medin's public YouTube videos and live streams, and says which video
covers it and roughly where. When the videos don't cover a question, Juno says so and doesn't guess. Juno
can't send or show links. `knowledge/coverage.json` lists any video that isn't indexed, and why. Calls end
after 10 minutes. The agent records its calls once the [call record](#the-call-record) is set up. Per-caller
limits, the website, payments and the ledger aren't built.

## Work on it

You need [uv](https://docs.astral.sh/uv/) and the [LiveKit CLI](https://docs.livekit.io/intro/basics/cli/).
Copy `.env.example` to `.env.local` and fill it in (never commit it).

```console
uv sync
uv run pytest
uv run ruff check && uv run ruff format --check
lk agent console                                          # talk to it
lk agent simulate text --scenarios scenarios.yaml --yes   # simulated calls
lk agent deploy                                           # ship to LiveKit Cloud
```

- `src/agent.py`: Juno's prompt, voice, tools and call handling
- `src/videos.py`: how the words of a video become passages, and how they are searched
- `src/refresh_videos.py`: builds and refreshes `knowledge/`
- `src/transcribe.py`: turns a video's audio into text when YouTube refuses its captions
- `src/hotline/`: the call record and the numbers read from it
- `telephony/dispatch-rule.json`: sends calls on the phone number to the agent
- `livekit.toml`: which LiveKit Cloud agent this repo deploys to

## Refresh the videos

`knowledge/` holds the words and embeddings of every video Juno knows, and ships inside the agent. To pick up
new videos:

```console
uv run --group transcribe src/refresh_videos.py   # fetch what is new
uv run src/videos.py                              # check the index and model, and time the search
```

- Only new videos are fetched. Renamed videos are updated, and ones no longer public are removed.
- The words are YouTube's captions. When a video has none, or YouTube refuses them (it blocks an address that
  asks for many), the command downloads the audio, transcribes it with Whisper on this machine and deletes it.
  That needs ffmpeg, node and an NVIDIA GPU. **On the factory's desktop, start the command through the GPU
  guard**, as [rulings.md](.archon/factory/policy/rulings.md) says.
- Each video in `knowledge/videos/` says its `source`, `captions` or `whisper`. `knowledge/coverage.json` counts
  both, and says how many videos are eligible, how many are indexed, and why any are missing.
- It is safe to stop and run again: finished videos are kept, and failed ones are tried again. Run it from a
  normal machine: YouTube often blocks cloud addresses outright.
- Callers hear new videos only once the refreshed `knowledge/` is merged and deployed. The image build
  runs `src/videos.py`, so it fails if the index is missing.

## Simulations

The Simulations workflow runs the scenarios on every push to `main`, using the `LIVEKIT_URL`,
`LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` repo secrets.

## The call record

One Postgres database (Neon, free plan) holds calls, callers, the sources of answers and what visitors do on
the site. The agent and the site share it. [`src/hotline/schema.sql`](src/hotline/schema.sql) defines the
tables and what each number means. It never holds a phone number or a caller's words.

```console
uv run python -m hotline.setup_db                       # create or update the tables, safe to re-run
uv run python -m hotline.metrics --since 2026-12-21     # print the numbers as JSON
```

Both commands read `DATABASE_URL` from the environment or `.env.local`.

To set it up:

1. In the Vercel project, under Storage, create a Neon database on the free plan and connect it to the
   project. That gives the site its `DATABASE_URL`.
2. Put the same `DATABASE_URL` in `.env.local` and run `hotline.setup_db`.
3. Make LiveKit name each call's room after the hotline's own number, as `telephony/dispatch-rule.json` does.
   Deploying the agent doesn't change the live rule, and a rule that names rooms after the caller puts their
   number in LiveKit's logs. Find the rule's id with `lk sip dispatch list --json`, then run
   `lk sip dispatch update --id <rule id> --callee call- --randomize`. List the rules again and check that this
   one shows `dispatchRuleCallee` and still has its trunk and the `ai-coding-hotline` agent.
4. Make a salt with `python -c "import secrets; print(secrets.token_hex(32))"` and keep a copy somewhere safe.
5. Give it and `DATABASE_URL` to the deployed agent, which restarts it:
   `lk agent update-secrets --secrets "DATABASE_URL=..." --secrets "CALLER_HASH_SALT=..."`

| Setting | Agent | Site | What it is |
| --- | --- | --- | --- |
| `DATABASE_URL` | yes | yes | Neon's connection string. Secret. |
| `CALLER_HASH_SALT` | yes | no | Mixed into the hash that stands in for a phone number. Secret. If it changes, every past phone caller looks new. |

Without either setting the agent still takes calls. It logs that they aren't recorded.

- **Who counts:** phone callers, and browser callers whose LiveKit token carries the participant attribute
  `hotline.browser_id`, a random UUID the site keeps in the browser. Simulations, local runs and LiveKit's
  Agent Console don't count.
- **Time to first audio** runs from the caller joining the room to the first audio leaving the agent. It leaves
  out the ringing before that and the network on the way to the caller.

Built from LiveKit's [Python agent starter](https://github.com/livekit-examples/agent-starter-python) (MIT).
