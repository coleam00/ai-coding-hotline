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
- **GPU use** (Cole, 2026-12-22, a HARD rule after the house breaker tripped twice): this desktop's two
  GPUs must never both be under load. GPU 0 drives the screens and is Cole's; agents may use only GPU 1.
  Start EVERY GPU command (Whisper, torch, CUDA, anything that touches a GPU, including a quick trial)
  through the guard: `python C:/Users/colem/dynamous-engine/.claude/scripts/gpu_guard.py run --wait -- <command>`.
  It pins the job to GPU 1, runs one GPU job at a time, and waits while GPU 0 is busy. A watchdog kills
  any GPU 1 job while GPU 0 is under load, so an unguarded job is killed, not allowed. Never set
  `CUDA_VISIBLE_DEVICES` yourself. CPU-only work is unaffected and runs in parallel as before.
