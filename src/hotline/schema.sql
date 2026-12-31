-- The shared record of the hotline: the contract between the voice agent and the site.
--
-- This file is safe to re-run (`uv run python -m hotline.setup_db`), so later changes
-- must be too: append `alter table ... add column if not exists ...` and the like.
--
-- Never store a caller's words or a phone number here. A phone caller is only ever the
-- salted hash that src/hotline/callers.py makes, and a visitor's network only a keyed one.

create table if not exists callers (
    id text primary key,
    -- A 'withheld' caller hid their number, so every such call has a caller of its own.
    kind text not null check (kind in ('phone', 'browser', 'withheld')),
    first_seen_at timestamptz not null default now()
);

create table if not exists calls (
    id uuid primary key,
    caller_id text not null references callers,
    channel text not null check (channel in ('phone', 'browser')),
    -- When the caller joined the room.
    started_at timestamptz not null,
    ended_at timestamptz,
    -- From started_at to the first agent audio. Null if the caller heard none.
    first_audio_ms integer check (first_audio_ms >= 0)
);
create index if not exists calls_started_at on calls (started_at);
create index if not exists calls_caller on calls (caller_id, started_at);

-- The moments in the videos that answers came from: only those a caller heard Juno name,
-- once per call. The site lists them, but never cited_at or call_id, which could point to
-- a caller.
create table if not exists answer_sources (
    id bigint generated always as identity primary key,
    call_id uuid not null references calls,
    video_id text not null,
    video_title text not null,
    start_seconds integer not null check (start_seconds >= 0),
    cited_at timestamptz not null default now()
);

-- Every word that can say where a visitor came from. To add one, add it here only.
create or replace function came_from_words() returns text[]
language sql immutable as $$
    select array['youtube', 'github', 'search', 'other', 'unknown']
$$;

-- What visitors do on the site.
create table if not exists funnel_events (
    id bigint generated always as identity primary key,
    kind text not null,
    session_id text,
    occurred_at timestamptz not null default now()
);
-- The kinds of event. Replaced on every run, so that a new kind reaches a live table.
alter table funnel_events drop constraint if exists funnel_events_kind_check;
alter table funnel_events add constraint funnel_events_kind_check check (
    kind in (
        'visit', 'answer_page_view', 'talk_page_view', 'talk_page_start',
        'talk_video_open', 'paywall_view', 'checkout'
    )
);
-- For a visit or a talk_page_view, one word for where the visitor came from. Null on other
-- kinds, and on rows from before this column existed. Never store the address they came
-- from, a search phrase or a label that isn't on the list.
alter table funnel_events add column if not exists came_from text
    check (came_from = any(came_from_words()));
create index if not exists funnel_events_kind on funnel_events (kind, occurred_at);

-- A minute pack someone bought. No email, name or Stripe customer is kept.
create table if not exists purchases (
    id bigint generated always as identity primary key,
    checkout_session_id text not null unique,
    -- Plain text: the site shows it again and the agent looks it up. There are only a
    -- million codes, so a hash of one would protect nothing.
    code text not null unique check (code ~ '^[0-9]{6}$'),
    -- What was sold. Kept here, so changing the offer leaves sold packs alone.
    seconds integer not null check (seconds > 0),
    paid_at timestamptz not null default now(),
    expires_at timestamptz not null
);

-- Both are set when a code is accepted on the call. free_seconds is how much of the call
-- the free allowance covers, and the pack pays for the rest.
alter table calls add column if not exists purchase_id bigint references purchases;
alter table calls add column if not exists free_seconds integer;
create index if not exists calls_purchase on calls (purchase_id)
    where purchase_id is not null;

-- Wrong access codes, to limit guessing. Never store the digits.
create table if not exists code_attempts (
    id bigint generated always as identity primary key,
    -- Whose try it was: allowance.bucket.
    bucket text not null,
    attempted_at timestamptz not null default now()
);
create index if not exists code_attempts_at on code_attempts (attempted_at);

-- Today's calls started on the site, to limit them. Rows from earlier days are deleted
-- when the next call starts. `network` is a keyed hash that changes every day
-- (hide_network in src/hotline/callers.py), and nothing links it to a call or a caller.
create table if not exists browser_starts (
    id bigint generated always as identity primary key,
    network text not null,
    started_at timestamptz not null default now()
);
create index if not exists browser_starts_started_at on browser_starts (started_at);

-- What the hotline has cost so far, as published by hotline.publish_ledger. Each row is a
-- cumulative reading, so never add rows together. Never store a budget or cap here.
create table if not exists spend_snapshots (
    -- When the figures were worked out.
    at timestamptz primary key,
    -- The factory's model use at API prices.
    factory_usd numeric(12, 2) not null check (factory_usd > 0),
    livekit_estimate_usd numeric(12, 2) not null check (livekit_estimate_usd > 0)
);

-- What was paid to transcribe videos, one row per payment, so add them up. src/transcribe.py
-- writes a row for each request, with the cost OpenRouter gives in its reply.
create table if not exists transcription_payments (
    id uuid primary key default gen_random_uuid(),
    paid_at timestamptz not null default now(),
    -- Not rounded: a request costs a fraction of a cent.
    usd numeric not null check (usd > 0),
    -- Where a figure that someone reported comes from. Null when it is OpenRouter's own.
    reported_in text unique
);
-- Paid before this table existed. The times are when the transcripts were committed.
insert into transcription_payments (paid_at, usd, reported_in) values
    ('2026-12-23 16:03:57+00', 9.65, 'PR #25'),
    ('2026-12-23 19:34:24+00', 5.29, 'PR #34')
on conflict do nothing;

-- What the hotline's numbers mean. The metrics command and the site both call this.
--
-- Only calls started, and events that occurred, at or after `since` count.
-- browser_callers: distinct callers with one of those calls made in the browser.
-- repeat_callers: callers with two or more of those calls. A withheld caller is
--   distinct on every call, so never a repeat.
-- repeat_rate: repeat_callers / distinct_callers, or 0 with no callers.
-- visits, answer_page_views, talk_page_views, paywall_views: times the home page, any of
--   the /answers pages, /talk and /pricing were opened in production, as sent by a script
--   on the page. Which answer it was isn't kept. These are openings, not people: a
--   reload counts again. A browser that says it is automated (navigator.webdriver) sends
--   none. That misses automated checks that don't say so, and people on the team opening
--   the site. Visits and paywall views from before talk_page_views existed (December
--   2026) can include our own automated checks.
-- visits_from, talk_page_views_from: those same openings by the word for where the visitor
--   came from, so each adds up to its total. The word is the label in the link that was
--   opened (`?from=youtube`), or else it stands for the site the browser says it came from.
--   other: any other label or site.
--   unknown: neither a label nor a site, a row from before the word was kept, or a visitor
--   coming from another of our own pages. The home page's link to /talk carries the word.
-- talk_page_starts: calls the site let a browser start. Automated browsers count here and
--   in calls, so both can include our own tests.
-- talk_video_opens: times a link to a video that Juno named was opened on /talk in
--   production. Openings, not people, and never which video. Automated browsers send none.
-- p50/p95_first_audio_ms: over the calls that reached first audio, or null with none.
create or replace function hotline_metrics(since timestamptz) returns json
language sql stable as $$
    with per_caller as (
        select count(*) as calls, bool_or(channel = 'browser') as by_browser
        from calls where started_at >= since
        group by caller_id
    ),
    callers_seen as (
        select
            coalesce(sum(calls), 0)::integer as calls,
            count(*) as distinct_callers,
            count(*) filter (where by_browser) as browser_callers,
            count(*) filter (where calls >= 2) as repeat_callers
        from per_caller
    ),
    latency as (
        select
            round(percentile_cont(0.5) within group (order by first_audio_ms))::integer as p50,
            round(percentile_cont(0.95) within group (order by first_audio_ms))::integer as p95
        from calls where started_at >= since
    ),
    funnel as (
        select
            count(*) filter (where kind = 'visit') as visits,
            count(*) filter (where kind = 'answer_page_view') as answer_page_views,
            count(*) filter (where kind = 'talk_page_view') as talk_page_views,
            count(*) filter (where kind = 'talk_page_start') as talk_page_starts,
            count(*) filter (where kind = 'talk_video_open') as talk_video_opens,
            count(*) filter (where kind = 'paywall_view') as paywall_views,
            count(*) filter (where kind = 'checkout') as checkouts
        from funnel_events where occurred_at >= since
    ),
    came_from as (
        select
            json_object_agg(word, visits order by position) as visits_from,
            json_object_agg(word, talk_page_views order by position) as talk_page_views_from
        from (
            select
                word,
                position,
                count(*) filter (where kind = 'visit') as visits,
                count(*) filter (where kind = 'talk_page_view') as talk_page_views
            from unnest(came_from_words()) with ordinality as words (word, position)
            left join funnel_events
                on coalesce(came_from, 'unknown') = word and occurred_at >= since
            group by word, position
        ) by_word
    )
    select json_build_object(
        'calls', calls,
        'distinct_callers', distinct_callers,
        'browser_callers', browser_callers,
        'repeat_callers', repeat_callers,
        'repeat_rate', coalesce(round(repeat_callers::numeric / nullif(distinct_callers, 0), 4), 0),
        'visits', visits,
        'visits_from', visits_from,
        'answer_page_views', answer_page_views,
        'talk_page_views', talk_page_views,
        'talk_page_views_from', talk_page_views_from,
        'talk_page_starts', talk_page_starts,
        'talk_video_opens', talk_video_opens,
        'paywall_views', paywall_views,
        'checkouts', checkouts,
        'p50_first_audio_ms', p50,
        'p95_first_audio_ms', p95
    )
    from callers_seen, latency, funnel, came_from
$$;
