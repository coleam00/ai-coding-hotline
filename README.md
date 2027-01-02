# AI Coding Hotline

Stuck or curious about AI coding? Ask Juno, an AI you talk to like a colleague. Juno answers from Cole Medin's public
YouTube videos and tells you which one covers it. It isn't Cole and never speaks as Cole.

## [Talk to Juno in your browser](https://ai-coding-hotline.vercel.app/talk?from=github)

Or call **+1 (240) 212-7076**. Each caller has 30 free minutes a day. It's a US number, so your usual rate for calling
the US applies.

**Calls are recorded and handled by an AI.**

## What to ask

- What belongs in the instructions file Claude Code reads?
- How can I check code an agent wrote without reading every line?
- What is an AI software factory, and where would I start?
- What is Archon for, and when would I want something like it?

## A sample answer

Asked "How do I plan a feature before I hand it to a coding agent?", Juno begins:

> Well, Cole has a few ways to handle this. In The Ultimate Guide to Making Your Entire Development Cycle AI Native,
> about one hour and seventeen minutes in, he suggests spending twenty to thirty minutes conversing with an agent
> before creating a structured plan.

This sample was made for the site. It is not a real call.
[Hear it on the site](https://ai-coding-hotline.vercel.app/?from=github), or
[watch the video from 1:17:01](https://www.youtube.com/watch?v=Tliio-33w4g&t=4621s).

**Here for the code?** AI agents build and run this hotline in public. See
[what changed](https://github.com/coleam00/ai-coding-hotline/pulls?q=is%3Apr+is%3Amerged+base%3Amain),
[what it costs](https://ai-coding-hotline.vercel.app/ledger?from=github), [its mission](MISSION.md) and
[how it works](#status).

## Status

Juno answers from what was said in Cole Medin's public YouTube videos and live streams, and says which video covers
it and roughly where. Asked about a tool that newer videos say was replaced, such as "the old Archon", or about a
part of one, Juno goes by the newer ones. A caller who has the older version, and says so or says when they got it,
is usually answered from an old video about it. Asked what happened to something the older version had, or whether to
upgrade from it, Juno goes by the newer videos, also for a caller who has the older one.
Asked what Cole said about something that only a video about the older version covers, Juno gives it from that video
and says that it is about the older version. To decide that, code searches the newer videos for it, and a one-word
request to the model reads what both say, so it can be wrong.
Asked about a particular video, old or new, Juno answers from that
one. When a search made for the answer finds only old videos that are mostly about such a tool, code starts the
answer with "This is about the older version of Archon" and leaves out what newer videos say of the tool. Only the
first answer in a call about the new version of such a tool is asked to say what the tool is. Once Juno
has looked up the new version of such a tool, code leaves out what old videos say of it, also in later answers, until
an answer is about the older version or the caller asks about an old video. When that may be what the caller asks
about, as in "Can it still manage my tasks?", Juno is told to say which tool the answer is about. Otherwise, an answer
built from a single search that finds both old and other videos may be about the older version and not say so. When a
caller who has the older version asks about something else, such as subagents, the answer comes without that sentence.
The model decides whether a question is about their tool, so it can be wrong. For a question about today's version of
such a tool, code marks each passage that isn't about the tool as no answer about it, and leaves out the words of web
pages that Cole reads aloud. When the first search doesn't answer a question, Juno searches again, at most twice,
which takes a few seconds. Looking up a tool's new version is one of the two, and code then also searches for the
question inside a newer video about it. When only an old video has the answer, the search inside that one is the
second. So an answer can take four searches in all, beside the quick one of the newer videos that decides on it.
Asked about a ChatGPT plan, Juno gives what the videos say about a Codex subscription,
and says itself that the two go together. Asked whether Archon works with OpenAI's or GPT models, Juno gives what the
videos say about Codex. When the videos still don't cover it, Juno says so and doesn't guess. Juno
can't send links, but tells callers who ask that the site lists videos from recent answers. For a caller in the
browser, the page they called from shows links to the videos Juno names. `knowledge/coverage.json` lists any video
that isn't indexed, and why. Asked how it is built, Juno says what it is made of, that its language model is Google's
Gemma, that its code is public, and that the AI agents that build it run in Archon workflows. It doesn't bring this up
itself. Asked whether calls are recorded or what is kept about a caller, Juno gives fixed facts, which code adds to the
search when the question looks like one of these. When code misses one, Juno says it doesn't know.
Calls end after 10 minutes, or sooner when [the caller goes quiet](#the-daily-limit), and
each caller has a [daily limit](#the-daily-limit). A [minute pack](#the-minute-pack) adds time to it, sold in Stripe's
test mode once its keys are set. The agent records its calls once the [call record](#the-call-record) is set up. [The
site](#the-site) says how to call, [answers a few common questions in writing](#answer-pages), takes calls [in the
browser](#calls-in-the-browser) once it is set up for them, sells the pack, and shows [the videos behind recent
answers](#recent-videos), a scoreboard, a changelog and [the ledger](#the-ledger).

## Work on it

You need [uv](https://docs.astral.sh/uv/) and the [LiveKit CLI](https://docs.livekit.io/intro/basics/cli/).
Copy `.env.example` to `.env.local` and fill it in (never commit it).

```console
uv sync
uv run pytest
uv run ruff check && uv run ruff format --check
lk agent console                                                          # talk to it
lk agent simulate text --scenarios scenarios.yaml --concurrency 5 --yes   # simulated calls
lk agent deploy                                                           # ship to LiveKit Cloud
```

The site's tests run the pages' own scripts, so they need [Node](https://nodejs.org/) and Chrome.

- `src/agent.py`: Juno's prompt, tools and call handling
- `src/voice.py`: Juno's voice, its backup, and [what happens when neither works](#the-voice)
- `src/recordings/`: the two lines that play without a connection
- `src/speech.py`: how a command or a file name that Juno writes is said aloud, so a caller can type it
- `src/videos.py`: how the words of a video become passages, and how they are searched
- `src/refresh_videos.py`: builds and refreshes `knowledge/`
- `src/transcribe.py`: turns a video's audio into text when YouTube refuses its captions
- `scenarios.yaml`: the simulated calls every change must pass
- `scenarios-smoke.yaml`: three of them, run against the agent after each deploy
- `scenarios-regression.yaml`: older simulated calls, not run on every change
- `src/hotline/`: the daily limit, the minute packs and their codes, Stripe's checkout, the call record, which
  videos an answer used, the numbers read from the record, the command that publishes the ledger's figures, the
  site's written answers, the changes and nudges read from GitHub, and which page sends which view, with
  [the check](#the-site) that the live site can count one
- `site/`: the public site, which `vercel.json` tells Vercel how to build
- `site/indexnow.py`: [tells search engines](#telling-search-engines) about the site's pages. It uses
  `site/render_pages.py` to see which ones a deploy changed
- `telephony/dispatch-rule.json`: sends calls on the phone number to the agent
- `livekit.toml`: which LiveKit Cloud agent this repo deploys to

## Refresh the videos

`knowledge/` holds the words and embeddings of every video Juno knows, and ships inside the agent. To pick up
new videos:

```console
uv run src/refresh_videos.py   # fetch what is new
uv run src/videos.py           # check the index and model, and time the search
```

- Only new videos are fetched. Renamed videos are updated, and ones no longer public are removed.
- The words are YouTube's captions. When a video has none, or YouTube refuses them (it blocks an address that
  asks for many), the command downloads the audio, has it transcribed and deletes it. That needs ffmpeg, node,
  `OPENROUTER_API_KEY` and `DATABASE_URL`. Each payment is saved in the [call record](#the-call-record) for
  [the ledger](#the-ledger), so when the record can't be used the run stops before it pays for anything. Captions
  need none of this.
- Transcribing goes through OpenRouter and **costs about $0.09 per hour of video**. A run spends up to
  about $0.20: enough for two hours of new videos. A longer live stream needs a higher `--max-dollars`. The
  shortest videos go first, and one that would pass the limit is left out and listed as missing. If the bills
  reach the limit partway through a video, it stops there and that video is listed as missing too. Requests
  already sent, up to 8, can still be billed.
- Each video in `knowledge/videos/` says its `source`: `captions`, `gemini` (transcribed through OpenRouter) or
  `whisper` (transcribed on our own machine, no longer done). `knowledge/coverage.json` counts them, and says
  how many videos are eligible, how many are indexed, and why any are missing.
- When a later video takes back something Cole says in an older one, and Juno still gives the older words, add
  `taken_back` to the older video's file by hand, as in `srx9iwnjK2M.json`. Each entry has from and until which second it
  is said, what it is about, what else is said there that still holds, and the id and second of the later video. Keep
  what it is about narrow, and name what a caller may still ask for: Juno drops the whole passage otherwise. Every search
  that finds those words then brings the later ones with them. Mark each place in the video where it is said. Nothing
  finds them for you. A refresh keeps the marks.
  - **When nothing in the marked words still holds,** put `""` for what does, as in `P-0fm8ljl0I.json`. Juno then reads
    the later words in place of them. Mark only the lines that state the old view, so that the rest can still be used.
  - **When an earlier remark is still worth telling,** a seventh value can hold it, as one short sentence with its date:
    the remark left out, or one made between the two videos. Juno is told to add it after the later words.
  - **When Cole compares Codex with Claude Code again,** change every mark about `how Codex compares with Claude Code`,
    and add one where the last comparison was made. A test fails if they don't all name the same video.
- When someone other than Cole speaks in a video, even in a clip he plays, add `speakers` to its file by hand: a
  list of who speaks from which second, as in `OcTMwjqje5Q.json`. Copy each second from the line where the speaker
  changes. Where the words don't show who is talking, join the names with "or", as in `63HbCXbc0gM.json`: Juno then
  says it was someone in the video, who may not be Cole. Without the list Juno sees Cole's name on every passage and
  credits everything to Cole, except the chat messages below, and a search for the guest's name misses what they said. A
  refresh keeps it.
  Write a guest as "Name, a guest": when a caller says that full name, a search of all the videos always includes
  something the guest says.
- In live streams Cole reads viewers' chat messages aloud, and the transcript doesn't mark them. A note that goes with
  every search tells Juno how to spot one, but it can miss, so each stream is also checked by hand:
  - **List what is left** with `uv run src/refresh_videos.py --unchecked`. A refresh also names each new live stream.
  - **Read the whole stream.** In `speakers`, mark every message that gives a view or says what the viewer does as "a
    viewer in the chat", never with the viewer's name, as in `mBWjyPsVk-4.json`. Cole's replies stay "Cole Medin".
    Where you can't tell who speaks, write "Cole Medin or a viewer in the chat". Plain questions need no mark.
  - **Mark web pages too, in the same reading.** When Cole reads a web page aloud and it gives a view or makes a claim,
    mark the page's words as "a web page Cole reads aloud", never with the name of the page or tool. What he says about
    it stays "Cole Medin", as in `0PgB3EQ74OM.json` from second 5630. Use exactly those words: search ignores only the
    names in `READ_ALOUD`, in `src/videos.py`, and any other could move its results.
  - **When a guest reads messages aloud,** mark them the same way, and go back to the guest after each one. Where it isn't
    clear, name the guest first, as in "Leor Weinstein, a guest or a viewer in the chat". Answers that viewers send
    another way, such as through a form, count as chat messages. `OcTMwjqje5Q.json` has examples of all three.
  - **When a line holds both a message and the reader's words,** split it where the speaker changes. Give the second part a
    second between this line's and the next one's, and change no words.
  - **When two lines with different speakers share a second,** move one by a few tenths, without passing another line.
    If one of them starts a passage, move the other.
  - **Keep the passages the same.** `videos.passages` must give the same texts and whole start seconds as before,
    because an edit by hand doesn't make new embeddings. If a split would change them, don't split: mark the whole line
    as unclear, with "or".
  - **Record it.** Once the whole stream is read, add `"chat_checked": true` before `lines` in its file, also when
    nothing needed a mark. `speakers` alone doesn't count: it can be there for a guest.
  - A refresh keeps the marks, the splits and the record. Transcribing the video again loses them.
  - Marks never change what a search finds. A split can move a result slightly, when it falls in the 45 or so words
    that a result adds from the next passage. If it does, mark the whole line with "or" instead.
- Transcripts often mishear names, such as "cloud code" for Claude Code, "Dynamis" for Dynamous (Cole's community) or
  `requirements.text` for `requirements.txt`. Those listed in `MISHEARD`, in `src/videos.py`, are corrected when a
  video is saved, and in what a caller asks. So is Claude Code's `.claude` folder, often heard as `.cloud`. After you
  add to the list, the next refresh corrects the videos already saved. A simulated call fails when Juno says a listed
  spelling, whatever the judge writes. List only spellings that mean nothing else in these videos.
- A refresh lists new videos that look like they have a guest. It goes by phrases such as "thanks for having me", so
  it can miss one: also check any title that names a person.
- It is safe to stop and run again: finished videos are kept, and failed ones are tried again. Run it from a
  normal machine: YouTube often blocks cloud addresses outright.
- Callers hear new videos only once the refreshed `knowledge/` is merged and deployed. The image build
  runs `src/videos.py`, so it fails if the index is missing.

## Simulations

The factory runs `scenarios.yaml` on every change before it merges. The Simulations workflow runs it too, but only
when started by hand. It uses the `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` repo secrets.

Simulations and real calls share the same limits: 6 million tokens and 1,000 requests a minute for each model, on
LiveKit's Scale plan.

- **Juno's model reads what it reads on a call.** On calls LiveKit adds a guide to the voice's tags, which changes how
  Juno answers. It leaves the guide out of text simulations, because they have no voice, so `src/agent.py` puts it
  back. A passing run still doesn't show how the voice sounds, or whether Juno hears a caller correctly.
- **What the factory may use:** up to 75% of either limit, which is 4.5 million tokens or 750 requests a minute.
  LiveKit marks text simulations as
  [low priority](https://docs.livekit.io/agents/models/inference/#low-priority-requests). Past 75% it slows them down
  or refuses them, and keeps the rest for real calls. Audio simulations aren't marked, so they compete with real calls.
- **What one run uses:** Juno made 81 requests and used about 780,000 tokens, all within one minute. That is 13% of
  the token limit and 8% of the request limit. It was measured on December 23, 2026, with 25 scenarios and LiveKit's
  default of 15 at once. It leaves out the simulated caller and the judge, whose use we couldn't measure.
  Since then each of Juno's requests also carries the voice guide (above), about 5,700 characters. We estimate that as
  1,400 more tokens a request, or about 15% more per run.
  Juno now also asks the model whether what was found answers the caller, and what to search for next. In one call of
  seven questions, on December 25, 2026, that took 13 small requests beside the 8 for answers, and 45% as many tokens
  as those. We haven't measured a whole run since.
- **The factory's check runs 5 at once,** set in `.archon/validate.py`. The same run then took a little over two
  minutes, and Juno answered 45 times in the busiest one instead of 81. We estimate that as about 7% of the token
  limit. Six such runs reach LiveKit's limit of 30 simulations at once across the project.
- **Code checks the video too.** A simulated call fails when Juno gives a video's title with a moment that a search
  returned only for another video, whatever the judge writes. It can't tell whether what is said at that moment
  supports the answer. "The 2025 video" is checked against the returned videos with 2025 in their title. A moment is
  skipped only when nothing tells which video is meant, as in "in another video".
- **Runs at the same time still add up.** Nothing in this repo limits how many overlap, so the cap lowers the risk
  to real calls but doesn't remove it. On December 23, before the cap, the project reached 5.9 million tokens in a
  minute, which left real calls almost nothing.
- **Cap your own runs too.** Give any other simulation `--concurrency 5`. A script that calls the model itself isn't
  marked as low priority: set `inference_class="low"` on its `inference.LLM`, and send at most 5 requests at once.
- **The voice has its own limit:** see [the voice](#the-voice).
- **To simulate the end of a call,** `call_seconds` in a scenario's `userdata` shortens the maximum call length. It
  can't lengthen it, and real calls never read it. Use 70, the shortest call in which Juno says that the end is near.
  A simulated caller needs no time to speak, so it asks far more than a real one. In a longer call the judge may give
  no verdict, because the transcript is too long. Juno's model used to refuse such long calls too (a 400 error). Now it
  reads only which videos and moments the older searches found, not what was said there. A simulated caller also writes
  its next turn before it can read a line that Juno adds after an answer, so it reacts to that line a turn late, unless
  what it does every turn already fits.
- **To simulate a quiet caller,** `quiet_seconds` shortens the wait before Juno asks whether they are still there. It
  can't lengthen it, and real calls never read it. A simulated caller answers within about a second and can't stay
  silent, so only the unit tests cover the hang-up.
- **When simulations are refused** (a 429 error), Juno didn't answer badly: they were turned away to keep room for
  real calls.
- **When scenarios fail,** or LiveKit's judge gives no verdict on them, the check runs only those once more, after a
  minute's wait if any was refused. It passes if they all pass then, and fails if one doesn't. The end of its output
  names both kinds, so that scenarios which fail at random can be fixed, and names missing verdicts apart from wrong
  answers. If every scenario that failed again was refused both times, it ends with `QUOTA, not a scenario failure`:
  run it again later, with fewer runs going. If nothing was judged wrong but some scenario got no verdict, it
  ends with `NO VERDICT, not a scenario failure`: the change still isn't checked. If the report leaves a scenario out,
  the check fails without a rerun.
- **A change that can't affect the agent skips the simulations.** If every file it changes is in `site/`, `docs/`, `tests/`,
  `.github/`, `.archon/factory/` or `telephony/`, or is the README, LICENSE, `vercel.json`, `taskfile.yaml` or `.gitignore`,
  the check runs ruff and the tests only. Any other file, or a change git can't read, runs the full 25 scenarios.
- **When the agent doesn't register** with LiveKit within `lk`'s 20 seconds, which happens on a busy machine, no scenario
  runs. The check says so, waits 30 seconds and runs the simulations once more. It fails if that happens again. Any
  other run that breaks before every scenario is reported fails without a rerun.
- **To find a rerun after a landing,** use `lk agent simulate list` or LiveKit's dashboard. The factory doesn't keep the
  output of a check that passed.

## The voice

Every line is spoken over a connection to a text-to-speech model. LiveKit limits how many are open at once and refuses
the next one with a 429. Its [documented limit](https://docs.livekit.io/deploy/admin/quotas-and-limits/) on the Scale
plan is **50 connections for each model**, shared by the whole project. We haven't checked this project's own limit or
its peak use: both are on the Usage and limits page in LiveKit Cloud.

- **Three models, one stock voice.** Callers hear `fishaudio/s3-pro`. When it fails before a line has started, the
  backup, `fishaudio/s2.1-pro`, says that line. The debugger, the console, the tests and audio simulations use
  `fishaudio/s2-pro`, so they take none of the callers' connections. Text simulations use no voice at all.
- **No other voice steps in.** LiveKit's own fallback would switch to another company's voice, which may read Juno's
  expression tags aloud, so it is turned off.
- **Stop a debugger session when you are done** (`lk agent debugger stop`). Even a text one holds a voice connection,
  until it is stopped or has been idle for 30 minutes. Its call ends like any other, also after
  [90 quiet seconds](#the-daily-limit), so restart it when that happens. With `--audio` it also speaks the caller's side, through a model
  we haven't checked.
- **An agent run with `lk agent dev` uses the callers' models,** because LiveKit treats its calls as real ones.
- **The disclosure is a recording,** so it needs no connection and nothing can refuse it. If neither model works for a
  later line, Juno plays a second recording that asks the caller to call back, and hangs up.
- **When the main voice, the stock voice or either sentence changes,** the agent and the tests stop with the command
  that makes the missing recording: `uv run src/voice.py "<exact words>"`. Listen to the new file, commit it and
  delete the old one.

## The call record

One Postgres database (Neon, free plan) holds calls, callers, minute packs, the sources of answers, what
visitors do on the site and what the hotline has cost. The agent and the site share it.
[`src/hotline/schema.sql`](src/hotline/schema.sql) defines the tables and what each number means. It never holds
a phone number, a network address or a caller's words. Juno tells callers who ask what is kept, from `WHAT_IS_KEPT` in
`src/agent.py`: when what we keep changes, change that too.

```console
uv run python -m hotline.setup_db                       # create or update the tables, safe to re-run
uv run python -m hotline.setup_db --check               # say if the live database is behind, change nothing
uv run python -m hotline.metrics --since 2026-12-21     # print the numbers as JSON
```

All three read `DATABASE_URL` from the environment or `.env.local`.

**When `schema.sql` changes,** the live database has to be updated too:

- **What updates it:** `superloop-runtime`, the program that runs the hotline outside this repository. It looks for new
  commits on `main` about every 10 minutes, and runs `hotline.setup_db` from the newest one before it deploys the agent.
  If that command fails, the agent isn't deployed and an issue is filed, titled
  `Deploy of <commit> stopped at schema (hotline.setup_db)`.
- **The gap:** merging deploys the site at once. Until the database is updated, pages still work, but the site can lose
  every count, and only its log says so.
- **What checks it, and when:** `hotline.metrics` does, each time someone reads the numbers, as the daily business review
  does. It still prints them, then exits with an error if the database doesn't match `schema.sql`. Nothing checks it
  automatically before a merge.
- **Before merging a change to `schema.sql`:** once it is reviewed, merge the latest `origin/main` into the branch and
  run `--check` there. If it fails, run `hotline.setup_db` from the branch and merge straight away. This
  shortens the gap but can't rule it out: a deploy of another commit in between puts `main`'s older definitions back. So
  run `--check` again after merging, from an up-to-date `main`.
- **When the check fails:** from an up-to-date checkout of `main`, run `uv run python -m hotline.setup_db`, then
  `--check` again. If it can't connect, check `DATABASE_URL`. If `schema.sql` is wrong, fix it in a pull request. Counts
  already lost can't be recovered.
- **Never run `hotline.setup_db` from a branch that is behind `main`:** it puts older definitions back. A check from
  `main` notices this.
- **If you deploy the agent by hand,** run `hotline.setup_db` from the same commit first. An agent that reads a column
  the database doesn't have treats the record as down.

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
| `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` | set by LiveKit | yes | Lets the site start [calls in the browser](#calls-in-the-browser). The key and secret are secret. |
| `CALLER_HASH_SALT` | yes | no | Mixed into the hash that stands in for a phone number. Secret. If it changes, every past phone caller looks new. |

Without `DATABASE_URL` or `CALLER_HASH_SALT` the agent still takes calls and logs that they aren't recorded. The daily limit then
works as it does when the record [can't be used](#the-daily-limit).

- **Who counts:** phone callers, and browser callers whose LiveKit token carries the participant attribute
  `hotline.browser_id`, a random UUID the site keeps in the browser. Simulations, local runs and LiveKit's
  Agent Console don't count.
- **Time to first audio** runs from the caller joining the room to the first audio leaving the agent. It leaves
  out the ringing before that and the network on the way to the caller.

## The daily limit

Each caller has **30 minutes of call time a day**, which is three full-length calls: a question, a follow-up and
room for a dropped call. It is counted in minutes because minutes are what cost money. No call goes past 10
minutes, whatever is left. [`src/hotline/allowance.py`](src/hotline/allowance.py) decides all of this, for free
time and for [packs](#the-minute-pack).

- **Before the end:** about a minute before a call's time runs out, Juno says so once, so the caller can pick a last
  question. It comes right after an answer, or once the caller has been quiet for a second. If neither happens before
  the last 20 seconds, or the call was granted less than 70 seconds, it isn't said. When an access code adds time, it
  is said before the new end, even if it was said before. The call ends at the same moment either way. The model reads
  a note beside it, so that Juno can say why when asked but doesn't say goodbye early.
- **A quiet caller:** when neither side has spoken for 60 seconds, Juno asks once whether the caller is still there.
  After 30 more quiet seconds it says goodbye and hangs up, so that silence doesn't use up the caller's minutes.
  Anything the caller says starts the wait again, and Juno looking something up doesn't count as quiet. Juno doesn't
  ask in the last 90 seconds of a call, where the line above comes first, or while it waits for an access code.
  Juno can't promise to wait. So on every turn a note beside the caller's latest words tells the model to say how this
  works when they are about to try something or need a moment, and to say goodbye when they are leaving. Thanks or a
  plain "okay" gets an ordinary short reply. The model decides which it is, so it can miss a pause. While they reply to
  the question, a second note keeps it from taking a "yes" as the answer to anything else.
- **The day** runs from midnight to midnight US Eastern time. A call counts towards the day it started.
- **At the limit:** a caller with less than a minute left hears the disclosure and is asked for an access code.
  After 45 quiet seconds, or two minutes in all, they hear when they can call again, that a code that still
  works gets them back sooner, that more time is on the website, and a goodbye. A caller who runs out during a call is told the same and let go.
  Code decides this, not the LLM, so no argument changes it.
- **Hidden numbers** can't be told apart, so they all share 60 minutes a day. One person can use that up, but
  anyone can still call with their number showing.
- **A call with no saved end** counts as 10 minutes. That covers calls still open, so two calls at once can't
  use the same time, and calls whose end was lost in a crash.
- **When the record can't be used** (unreachable, slower than 3 seconds, or not set up), each caller gets whole
  calls instead: 3 a day, or 6 for all hidden numbers together. They are counted in files on the agent server's
  own disk, so each server counts for itself and a deploy or restart starts the count again. If that disk fails
  too, calls are refused.
- **Not limited:** simulations, local runs and LiveKit's Agent Console, the same sessions that
  [don't count](#the-call-record). A browser token without `hotline.browser_id` looks like one of these, so the
  site must always set it.

## The minute pack

The paid tier is **$9, once, for 120 more minutes within 30 days**. It is the same Juno, still at most 10 minutes
a call. The numbers live in [`src/hotline/allowance.py`](src/hotline/allowance.py).

- **Why more minutes:** time is what a caller runs out of and what costs money to serve. Juno and the videos are the
  same for everyone.
- **Why $9:** a call costs about 5 cents a minute at LiveKit's list prices in December 2026, partly estimated. So a
  pack costs about $6 to serve, and Stripe would take about $0.56. A pack, not a subscription, because there are no
  accounts.
- **Free minutes go first.** The pack pays only for the part of a call past the caller's free time.
- **The code:** the buyer sees six digits at `/bought` and says them on each call that needs them. The minutes
  belong to the code, so sharing it shares one pack. Nobody is linked to a purchase until a code is used, and then
  only that call is.
- **Guessing:** each caller has 5 wrong tries a day (hidden numbers share theirs), and everyone together has 20 an
  hour. Past that, no code is checked, not even a right one. So a guesser can stop buyers for up to an hour. Juno
  tells a refused caller which of the two it was and when a code can work again.
- **Refunds:** a refund, even a partial one, or a dispute ends the pack for good. Winning the dispute doesn't bring
  it back. Minutes already used stay counted, and a call already under way keeps the time it was given. `/pricing`
  says what ends a pack before the purchase.
- **Once a pack has ended,** by a refund, a dispute, its date or its last minute, `/bought` says so, by the same rule
  a call uses. It gives no reason, because the database doesn't keep one.
- **While it is a test,** a pack costs the buyer nothing and the hotline real money, so all packs together get 5
  hours of calls a day, about $15. Revisit that ceiling before going live.
- **What is kept of a code:** the database has it, and our logs don't. LiveKit's transcripts, recordings and tool
  calls can. LiveKit's PII redaction, which must stay on for the project, masks digits there as best it can.

[`src/hotline/purchases.py`](src/hotline/purchases.py) issues, checks and ends codes, and
[`src/hotline/checkout.py`](src/hotline/checkout.py) talks to Stripe. To open the checkout:

1. Update the [call record](#the-call-record) with `hotline.setup_db`, then deploy the agent.
2. In Stripe's **test mode**, add a webhook endpoint at `https://ai-coding-hotline.vercel.app/stripe/webhook` for
   the events `checkout.session.completed`, `charge.refunded` and `charge.dispute.created`. An endpoint made before
   refunds ended a pack needs the last two added. If the secret key is a restricted one, give it write access to
   Checkout Sessions, which also covers looking up a refunded payment.
3. In Vercel, for Production only, set `STRIPE_SECRET_KEY`, `STRIPE_PUBLISHABLE_KEY` and `STRIPE_WEBHOOK_SECRET`
   (the endpoint's signing secret), then redeploy.

Without test keys and the signing secret, `/pricing` says that checkout isn't open yet. With any live key it says
the same: only Cole switches Stripe to live, and that needs a change to the code.

## The site

The home page, the [answer pages](#answer-pages), [`/talk`](#calls-in-the-browser), [`/videos`](#recent-videos),
[`/ledger`](#the-ledger), `/pricing` and `/bought` are rendered by `site/app.py` (Flask) and deployed by Vercel on
every push to `main`. Leave the Vercel project's Root Directory at the top of the repo: the site imports
`src/hotline/`.

```console
uv run --env-file .env.local flask --app site/app.py run
```

- **Scoreboard:** calls and the median come from the same function as `hotline.metrics --since 2026-12-21`. The
  home page can be up to 20 minutes old, or older if nobody has opened it. What can't be read is shown as
  unavailable.
- **Videos covered:** the count on the home page is read from `knowledge/coverage.json`, so merging a refresh
  updates it.
- **The sample answer** on the home page is a recording made for the site, never a real call. Its words are in
  `site/templates/index.html`, its video and moment in `site/app.py`, and its audio in `site/static/`. When Juno's
  voice or its answer to that question changes, remake all three together: run one turn of `Juno` with the session
  settings `hotline()` uses, and save the speech. A new voice also needs [new recordings](#the-voice).
- **Changelog:** the title and first paragraph of each pull request merged to `main`, read from GitHub. Nothing
  needs editing by hand.
- **Cole's nudges:** issues and pull requests labelled `cole-nudge`, plus comments on them by the repo's owner
  that **start with `cole-nudge`**. GitHub can't label a comment, and the factory posts as the owner too.
- **What is counted:** each of these adds a row to `funnel_events`. Opening the home page adds a `visit`, opening
  `/talk` a `talk_page_view`, and opening `/pricing` a `paywall_view`. Opening any [answer page](#answer-pages) adds an
  `answer_page_view`, which doesn't say which page it was. Starting a call on `/talk` adds a
  [`talk_page_start`](#calls-in-the-browser), opening a link to a video Juno named there a `talk_video_open`, which
  doesn't say which video, and a completed test purchase a `checkout`. Previews and local runs add none. A row
  holds its kind and the time. A `visit` and a `talk_page_view` also hold one word for
  [where the visitor came from](#where-visitors-come-from), and no row holds anything else about the visitor.
- **Our own checks:** a browser that says it is automated adds no visit, view or `talk_video_open`. That doesn't catch
  everything: [`schema.sql`](src/hotline/schema.sql) says what the numbers can still include.
- **Before reporting on visits, look at the last check of the live site.** Report a zero as "no visitors" only if it
  says `success`. If it failed, the counts are too low by an unknown amount. An empty conclusion means it is still
  running. Skipped runs are Vercel's other messages, so this leaves them out:

  ```console
  gh run list --workflow live-site.yml --json conclusion,event,createdAt,url --jq 'map(select(.conclusion != "skipped"))[0]'
  ```

- **What that check does:** `uv run python -m hotline.check_site` asks the live site, at `/counting`, to save one view of
  each kind and undo it. Then it opens the home, talk, pricing and one answer page in Chrome, and checks that each tries
  to send its one view. Those are stopped in the browser, so the check adds nothing to the numbers. GitHub runs it after
  every production deploy and every six hours. It doesn't cover `talk_page_start`, `talk_video_open` or `checkout`.
- **`GITHUB_TOKEN`** (optional, a Vercel environment variable) raises GitHub's limit of 60 requests an hour. It
  needs no permissions, because the repo is public. It stays on the server.
- **Link previews:** a shared link to the site shows the page's own title and description, and
  `site/static/preview.png`. Remake that picture when the hotline's name or number changes.

### Where visitors come from

A home page visit or talk page view keeps one word: `youtube`, `github`, `search`, `other` or `unknown`.
`hotline.metrics` prints how many had each one, as `visits_from` and `talk_page_views_from`.

- **To label a link** we share, add the word to it, as in `https://ai-coding-hotline.vercel.app/?from=youtube`. A label
  that isn't on the list counts as `other`.
- **Without a label,** the page's script looks at the site the browser says the visitor came from, using `REFERRERS` in
  `site/app.py`. Any site not listed there is `other`. No site at all is `unknown`, and so is coming from another of our
  own pages.
- **From the home page to the talk page,** the link itself carries the word. Nothing is stored in the browser for this.
- **What is never kept:** the address a visitor came from, a search phrase, or a label that isn't on the list. The
  page's script never sends the first two.
- **To add a word,** add it to `came_from_words()` in [`schema.sql`](src/hotline/schema.sql). Until the live
  database is [updated](#the-call-record), it counts as `other`.

## Answer pages

Each page under `/answers/` answers one question people search for, with a link to the video moment behind every
point. They live in [`src/hotline/answers.py`](src/hotline/answers.py), and no model runs when one is opened.

- **To add one,** add an `Answer` there. Its page, the home page's link and its line in `/sitemap.xml` follow from it.
- **The rules:** the question is ours, never one a caller asked. Read each moment in `knowledge/videos/` first: it must
  support its whole point. Paraphrase, name a guest whose words they are, and never write as Cole.
- **When a refresh renames or removes a cited video,** `tests/test_answers.py` fails until the answer is fixed. It
  can't tell whether a moment supports its point, so a reviewer has to read them.
- **Search engines** find the pages through `/robots.txt`, which points to `/sitemap.xml`, and are
  [told about them](#telling-search-engines). A new page of any other kind goes in `PUBLIC_PAGES` in `site/app.py`, and
  also in `LIVE_PAGES` if its content changes all the time.

### Telling search engines

[IndexNow](https://www.indexnow.org/documentation) passes one submission on to the search engines that take part, such
as Bing. Google doesn't take part. **A submission doesn't guarantee that a page is listed.**

- **What is submitted:** the addresses of the home, talk and pricing pages and of every answer page, and nothing about
  visitors or callers. `/ledger` and `/videos` are left out because they change all the time, and IndexNow asks sites not
  to resubmit unchanged pages. `/bought` is never submitted.
- **When:** after each production deploy, `.github/workflows/indexnow.yml` renders these pages from the new version and
  from the last version whose pages were all submitted, and submits those that are new or different. If none of `main`'s
  last 100 commits is such a version, or it can't be rendered any more, every page is submitted. The home page's
  scoreboard, changelog and time don't count as a change. A change to the shared layout or style changes every page.
- **Where that version is kept:** as an `IndexNow` status on its commit, which the workflow adds after an answer of 200 or
  202, or when no page changed. A failed submission adds none, so the next deploy submits those pages again.
- **To list these pages,** without submitting anything: `uv run python site/indexnow.py`.
- **To submit every page by hand,** changed or not: `gh workflow run indexnow.yml`. It is only needed if a search engine
  seems to have lost them, and fails if `main`'s newest commit isn't live yet.
- **How to read a run:** 200 means the pages were submitted. 202 means they were received and the key is still being
  checked. Anything else fails the run, which shows in GitHub Actions. It can be rerun there, but the next deploy also
  tries again. The site isn't affected.
- **The key** is `INDEXNOW_KEY` in `site/app.py`. The site serves it as a text file, which shows that it is our site. It
  isn't a secret.

## Recent videos

`/videos` lists the last 30 different moments that Juno answered from, each with the video's title and a link that
opens it there.

- **What counts:** a reply the caller heard that gives a video's title and moment, matched to a passage the search
  returned. [`src/hotline/sources.py`](src/hotline/sources.py) decides. Part of the title can be enough, and so can a
  mention such as "the 2025 video" when it fits only one returned video at that moment. A reply that names no video or
  gives no moment adds nothing, and neither do other search results. When it isn't clear which video was meant, nothing
  is listed, so not every video Juno names is here.
- **What it never shows:** when a video was used, or which ones came from one call. That could point to a caller,
  so the list is in order of title. A caller in the browser sees their own call's videos [on the talk
  page](#calls-in-the-browser).
- **When it updates:** within about a minute, once the call's row is saved. It stays empty until the agent is
  deployed with the [call record](#the-call-record) set up. Simulations and local runs add nothing.

## Calls in the browser

On `/talk` a visitor presses Talk and reaches the same agent as the phone number, with the same disclosure,
[daily limit](#the-daily-limit) and 10 minutes a call. The page asks for the microphone, then posts to
`/talk/start`, which answers with a token. The token lasts a minute and lets the browser join one new room, send
only its microphone, and change nothing else. LiveKit's key and secret stay on the server.

- **The videos Juno names** appear on the page as links that open at the moment, once the reply has been played.
  They stay until the page is closed or a new call starts. The agent sends them to that call's page only, by the same
  rule as [recent videos](#recent-videos), and the site doesn't store or serve them.
- **Who the caller is:** a random UUID kept in the browser. Clearing the browser's storage makes a new caller, so
  starts are limited too.
- **Start limits:** 10 a day from one network and 100 a day from everyone, both in
  [`src/hotline/allowance.py`](src/hotline/allowance.py). People behind one shared address share the 10.
- **What is kept:** a row for each start today, holding the time and a keyed hash of the visitor's network that
  changes every day. The first start of the next day deletes them.
- **When the record can't be used,** browser calls don't start, because nothing could count them. The page gives
  the phone number instead.
- **After a call that Juno answered,** the page says about how many free minutes are left today, or that they are used
  up, and links to `/pricing`. The agent sends the free seconds the caller had when the call began, worked out in
  `allowance.py`, and the page takes off the call's length and rounds down. It says nothing about free time when the
  number isn't known: with an older agent, when the record fails during the call, after an access code was used, or when
  the caller hung up before the number arrived. After a lost connection it can be too high until the server has saved
  that call's end.
- **`talk_page_starts`** counts starts in production, after the microphone and the limits allow them. A start can
  still fail to connect, so it isn't the same as a call.

To turn it on, in this order. Until the first two are done, the page says calls aren't available right now.

1. Run `uv run python -m hotline.setup_db`.
2. Add the three LiveKit settings to Vercel, for Production only, so that previews can't start real calls:
   `vercel env add LIVEKIT_URL production`, then the same for `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`.
3. Deploy the site, and the agent with `lk agent deploy`. An older agent still takes the calls, but the page can't
   show why it ended one or link to the videos Juno names.
4. Call from `/talk`, and check that `talk_page_starts` and `browser_callers` in `hotline.metrics` go up by one.

To try it locally, never run an agent under the name `ai-coding-hotline`, because it could be sent real callers.

## The ledger

`/ledger` shows what the hotline has cost: the factory's model use at API prices, an estimate for LiveKit, what was
paid to transcribe the videos, the total, and how they grew day by day. `superloop-runtime`, the program that runs
the hotline outside this repository, works out the first two and writes them to a file. One command here publishes
them from that file. The third needs no step of its own: it comes from the [payments](#transcription-payments).

Once, to create the tables: `uv run python -m hotline.setup_db`. Then schedule this:

```console
uv run --directory <checkout of this repo> python -m hotline.publish_ledger <absolute path to superloop-runtime>/logs/ledger.json
```

- **The one setting** is `DATABASE_URL`, from the environment or from `.env.local` in that checkout. Whoever has
  it can publish. The site itself has no way to.
- **Where and when:** on the machine that writes the export, because its time has no timezone. Run it after each
  export, or at least hourly: the page calls figures more than 3 hours old "old".
- **What is read from the export:** only `at`, `factory_api_equivalent.total` and `livekit.estimate`. The rest
  of the export is private and is never stored or shown.
- **What publishing stores:** each run saves one dated reading of the running totals, so publishing the
  same export twice changes nothing. It makes no commit and no deployment.
- **If it exits with an error,** nothing was published and the last good figures stay. It refuses a damaged or
  partial export, one older than the last, a figure of zero, and a figure lower than the last one published.
- **`--correction`** accepts a lower figure. Use it once, by hand, after checking that the lower figure is right.
  Never schedule it.

### Transcription payments

- **What is counted:** what OpenRouter gave as the cost of each request. [A refresh](#refresh-the-videos) saves it as
  the reply arrives, so a run that stops partway is counted too.
- **When it shows:** each row on the page has what had been paid by the time of that reading, so a payment appears
  with the next reading published. The sum is taken when the page is read, so publishing twice can't count a
  payment twice.
- **The first $14.94 is reported, not billed:** about $9.65 in PR #25 and at most $5.29 in PR #34.
  `hotline.setup_db` adds both, once.
- **It can be slightly low:** a request that times out, or is under way when the run is killed, can be billed
  without its cost reaching us.

Built from LiveKit's [Python agent starter](https://github.com/livekit-examples/agent-starter-python) (MIT).
