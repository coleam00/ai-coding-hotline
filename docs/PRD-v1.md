# PRD: AI Coding Hotline v1

Read `MISSION.md` first. This is the first version the factory builds; after it, real calls and the daily
numbers decide the work.

## The bet

People learning AI coding will call a hotline that answers their question out loud, fast, from Cole's
videos, and tells them where to watch more. If it answers well and quickly, they come back and some pay.

## Who it is for

Developers learning AI coding and coding agents (beginners to factory builders), often hands-busy. Cole's
YouTube audience and the Dynamous community call first.

## What v1 is

1. **Its own knowledge base.** A pipeline that fetches the captions (with timestamps) of every public video
   and live stream on Cole's YouTube channel (no Shorts), chunks and indexes them for hybrid search
   (keyword + semantic), and can be re-run to pick up new videos. Stored with the agent so search is fast
   on a call.
2. **A search tool the agent calls** that returns the best passages with the video title, link and
   timestamp, and a way to read more of one transcript when a passage is not enough.
3. **The hotline's voice and persona.** Its own name and voice (LiveKit Inference TTS), short spoken
   answers, says which video covers it, says "I don't know" rather than invent. Opens every call with
   "This call is recorded and handled by an AI." Never claims to be Cole.
4. **Call guardrails.** A maximum call length, a per-caller limit per day (by phone number or browser
   session), and refusal of off-topic, adult, medical, legal and financial requests.
5. **The phone number and a talk-in-the-browser page**, both reaching the same agent.
6. **The website** (Vercel, from `main`): what it is and how to call, the talk page, the sources of recent
   answers (video + timestamp, no caller words), a public **scoreboard** (calls, median time to first
   words, merges, Cole's nudges), the **ledger** (spend from `superloop-runtime` exports, LiveKit marked
   as an estimate) and the **changelog** (what changed and why, from merged PRs).
7. **A paid offer, in test mode.** A free tier and a paid tier of the factory's design, with a Stripe
   Checkout in test mode on the site (keys arrive ~12/23; build against env vars and mock it in tests).
   Nothing is ever paid by voice.
8. **Measurement.** The site records visits, talk-page starts, paywall views and checkouts (no personal
   data), so the daily business review has a funnel to read.
9. **The voice check.** `scenarios.yaml` (the starter's, at the repo root) with scenarios for: a beginner question, a specific
   video question, a question the videos do not cover (must say so), an off-topic request (must decline),
   an interruption, and the disclosure line. Plus `scenarios-smoke.yaml` (3 fast scenarios) for the
   staging smoke test.

## How we know v1 worked (acceptance)

- `uv run pytest -q` and `lk agent simulate text --scenarios scenarios.yaml --yes` pass on `main`.
- Every core scenario passes `-k 3 --pass-rate 0.75`.
- On the scenarios that ask about a covered topic, the agent names a real video and a timestamp inside it.
- Time to first agent audio is measured on day one and reported on the scoreboard; v1 is done when it is
  measured, not when it hits a number (the number becomes the signals loop's target).
- A call to the phone number and a browser session both reach the deployed agent and hear the disclosure.
- The site shows the scoreboard, ledger and changelog from real data, and a test-mode checkout completes.

## Not in v1

Outbound calls, SMS, accounts and logins beyond what the paid tier needs, avatars, other languages, any
content other than the public YouTube channel.
