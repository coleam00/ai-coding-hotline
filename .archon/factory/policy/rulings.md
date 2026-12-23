# Rulings

One entry per question already answered. Every stage reads this before it asks.

- **Knowledge source** (Cole, 2026-12-21): only the public YouTube channel's captions (videos and live
  streams, no Shorts). Never DynaChat's database, private or paid content. The retrieval design may follow
  DynaChat's (agentic search, hybrid keyword + semantic, read the full transcript when needed).
- **Voice and name** (Cole, 2026-12-21): the hotline has its own voice and name, chosen by the factory.
  Never Cole's voice, never speaking as Cole.
- **Stripe** (Cole, 2026-12-21): test mode until Cole switches it live. Build the checkout against env
  vars (`STRIPE_SECRET_KEY`, `STRIPE_PUBLISHABLE_KEY`, `STRIPE_WEBHOOK_SECRET`) and mock Stripe in tests;
  the test keys arrive around 12/23. Do not ask for them.
- **Budget number** (Cole, 2026-12-21): no public budget figure yet. Show spend on the ledger; do not show
  a cap until Cole sets one.
- **Language** (2026-12-21): Python for the agent (the starter's). The site's stack is the factory's choice;
  prefer the simplest thing Vercel deploys with no extra services.
- **GPU use** (Cole, 2026-12-22/23, a HARD rule: the house breaker tripped three times, the last at 00:17 on
  12/23 with only Whisper on GPU 1 and the factory's CPU work): agents use NO GPU on this desktop, ever. No CUDA,
  no torch or faster-whisper on GPU, no GPU trials. A watchdog kills any agent process that loads CUDA within a
  second, and `gpu_guard.py run` refuses every job. CPU-heavy work runs with at most 4 threads/workers. The
  local Whisper backfill is NOT run by agents: ship with the videos already indexed; the transcribe tool stays
  in the repo for Cole to run by hand. CPU-light parallel runs are unaffected.
