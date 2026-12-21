# AI Coding Hotline

Call a phone number, ask about AI coding, get a spoken answer. [MISSION.md](MISSION.md) says what this is
for and the rules it must follow.

**Juno** is the voice agent that answers. It runs on LiveKit Cloud and opens every call with "This call is
recorded and handled by an AI."

Phone number: **+1 (240) 212-7076** (US, inbound only)

## Status

Juno answers calls and talks about AI coding in general. It has **no knowledge base yet**, so it says it
can't look up Cole Medin's videos and doesn't guess. Calls end after 10 minutes. Per-caller limits, the
website, payments and the ledger aren't built.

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

- `src/agent.py`: Juno's prompt, voice and call handling
- `scenarios.yaml`: the simulated calls every change must pass
- `scenarios-smoke.yaml`: three of them, run against the agent after each deploy
- `telephony/dispatch-rule.json`: sends calls on the phone number to the agent
- `livekit.toml`: which LiveKit Cloud agent this repo deploys to

The Simulations workflow runs the scenarios on every push to `main`, using the `LIVEKIT_URL`,
`LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` repo secrets.

Built from LiveKit's [Python agent starter](https://github.com/livekit-examples/agent-starter-python) (MIT).
