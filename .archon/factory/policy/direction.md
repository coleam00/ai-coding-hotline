# Direction: what this product is and is not

Read `MISSION.md` at the repository root first. It is the contract; this file says how to judge work against it.

## What it is

The AI coding hotline: a voice agent people call (phone or browser) to ask about AI coding, coding agents,
Claude Code, Archon and AI software factories, answered from Cole Medin's public YouTube videos with the
video and timestamp shown on the site. Plus the business around it: the site, the scoreboard, the ledger,
the changelog, a free tier and a paid offer (Stripe test mode until Cole switches it live).

## Judge an item by

1. **Does a caller notice it?** Faster first words, a right answer instead of "I don't know", the right
   video and timestamp, fewer hang-ups. These come first.
2. **Does it follow from real evidence?** Issues filed from calls (`from-calls`) or the daily numbers
   (`business`) carry it. Prefer them over speculative features.
3. **Is it the smallest change that moves the number?** Narrow anything that bundles unrelated changes.

## Take as given (no ask needed)

- Python, the LiveKit Agents starter's structure, LiveKit Inference for STT, LLM and TTS (pick models on
  measured latency and quality), LiveKit Cloud for hosting, the `lk` CLI for everything LiveKit.
- The knowledge base is built only from the public YouTube channel's captions (MISSION.md, "Knowledge").
- The site is on Vercel, deployed from `main`.

## Refuse or narrow

- Anything that breaks a rule in MISSION.md (disclosure, inbound only, no voice payments, callers' words
  private, untrusted caller input, own name and voice, call limits).
- Anything that spends money or buys a service, a domain or ads: reshape it into a `cole-nudge` request.
- Changes to MISSION.md, `.archon/`, the budget, or the deploy and loop machinery outside this repository.
- Making LiveKit the subject of the product.
- Private or paid content, other products' databases, or anyone's likeness or voice.
