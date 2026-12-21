# AI Coding Hotline

Call a phone number, ask about AI coding, get a spoken answer. [MISSION.md](MISSION.md) says what this is
for and the rules it must follow.

**Juno** is the voice agent that answers. It runs on LiveKit Cloud and opens every call with "This call is
recorded and handled by an AI."

Phone number: **+1 (240) 212-7076** (US, inbound only)

## Status

Juno answers from the captions of Cole Medin's public YouTube videos and live streams, and says which video
covers it and roughly where. When the videos don't cover a question, Juno says so and doesn't guess. Juno
can't send or show links. **Not every video is indexed yet**: YouTube blocks bulk caption requests, so
`knowledge/coverage.json` lists what is still missing. Calls end after 10 minutes. Per-caller limits, the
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

- `src/agent.py`: Juno's prompt, voice, tools and call handling
- `src/videos.py`: how captions become passages, and how they are searched
- `src/refresh_videos.py`: builds and refreshes `knowledge/`
- `telephony/dispatch-rule.json`: sends calls on the phone number to the agent
- `livekit.toml`: which LiveKit Cloud agent this repo deploys to

## Refresh the videos

`knowledge/` holds the captions and embeddings of every video Juno knows, and ships inside the agent. To pick
up new videos:

```console
uv run src/refresh_videos.py                 # fetch what is new
uv run src/refresh_videos.py --keep-trying   # the same, but wait out YouTube's blocks
uv run src/videos.py                         # check the index and model, and time the search
```

- Only new videos are fetched. Renamed videos are updated, and ones no longer public are removed.
- `knowledge/coverage.json` says how many videos are eligible, how many are indexed, and why any are missing.
- YouTube blocks an address that asks for many captions. The command then stops, keeps what it has and exits
  with an error. Run it again later, or use `--keep-trying` to carry on every half hour. Run it from a
  normal machine: cloud addresses are often blocked outright.
- Callers hear new videos only once the refreshed `knowledge/` is merged and deployed. The image build
  runs `src/videos.py`, so it fails if the index is missing.

## Simulations

The Simulations workflow runs the scenarios on every push to `main`, using the `LIVEKIT_URL`,
`LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` repo secrets.

Built from LiveKit's [Python agent starter](https://github.com/livekit-examples/agent-starter-python) (MIT).
