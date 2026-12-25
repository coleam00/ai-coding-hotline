"""Reads and writes the shared record. schema.sql says what is in it."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import psycopg

from hotline import allowance
from hotline.callers import Caller
from hotline.sources import Source

SCHEMA = Path(__file__).with_name("schema.sql")

# The seconds a row of `calls` counts for. `least` ignores nulls, which is what makes a
# call with no saved end, whether still open or crashed, count as %(max_seconds)s.
CALL_SECONDS = """greatest(0, least(
    %(max_seconds)s, extract(epoch from calls.ended_at - calls.started_at)
))"""

# Every column, rule, index and function in the current schema, as (name, definition).
SCHEMA_PARTS = """
select 'column ' || relname || '.' || attname,
    concat_ws(' ', format_type(atttypid, atttypmod), attnotnull, attidentity,
              attgenerated, pg_get_expr(adbin, adrelid))
from pg_class t join pg_attribute on attrelid = t.oid
left join pg_attrdef on adrelid = t.oid and adnum = attnum
where relnamespace = current_schema()::regnamespace and relkind = 'r'
    and attnum > 0 and not attisdropped
union all
-- Not-null rules ('n') are part of the columns above.
select 'rule ' || conname || ' on ' || conrelid::regclass, pg_get_constraintdef(oid)
from pg_constraint
where connamespace = current_schema()::regnamespace and contype <> 'n'
union all
select 'index ' || relname,
    replace(pg_get_indexdef(oid), ' ON ' || current_schema() || '.', ' ON ')
from pg_class where relnamespace = current_schema()::regnamespace and relkind = 'i'
union all
select 'function ' || proname || '(' || pg_get_function_identity_arguments(oid) || ')',
    concat_ws(' ', pg_get_function_result(oid), provolatile, prosrc)
from pg_proc where pronamespace = current_schema()::regnamespace
"""


@dataclass
class Call:
    caller: Caller
    started_at: datetime
    first_audio_ms: int | None = None
    ended_at: datetime | None = None
    id: uuid.UUID = field(default_factory=uuid.uuid4)
    sources: list[Source] = field(default_factory=list)


@dataclass(frozen=True)
class Spend:
    """The running totals that an export publishes, as they were at the time `at`."""

    at: datetime
    factory_usd: Decimal
    livekit_estimate_usd: Decimal


@dataclass(frozen=True)
class LedgerEntry(Spend):
    """Everything the hotline had cost by the time `at`."""

    transcription_usd: Decimal

    @property
    def total_usd(self) -> Decimal:
        return self.factory_usd + self.livekit_estimate_usd + self.transcription_usd


class SpendRefusedError(ValueError):
    """Figures that must not be published. The message never repeats a value."""


def connect() -> psycopg.Connection:
    """Connect to DATABASE_URL.

    Don't log or print the message of a psycopg error: it can repeat the connection
    string or a row's values. Its class name is safe.
    """
    url = os.environ.get("DATABASE_URL")
    if not url:
        # An empty string would make libpq look for a database on this machine.
        raise psycopg.OperationalError("DATABASE_URL is not set")
    # Neon's pooled connections don't keep prepared statements.
    return psycopg.connect(url, connect_timeout=3, prepare_threshold=None)


def apply_schema() -> None:
    with connect() as conn:
        conn.execute(SCHEMA.read_text(encoding="utf-8"))


def schema_differences() -> list[str]:
    """Name the parts of schema.sql that the database lacks or defines differently.

    Postgres builds schema.sql in a scratch schema that is always rolled back, so this
    changes nothing, and no page or call waits for it. What only the database has is
    left out: before a merge it can be ahead of `main`.
    """
    with connect() as conn, conn.transaction(force_rollback=True):
        conn.execute("set local statement_timeout = '10s'")
        live = dict(conn.execute(SCHEMA_PARTS).fetchall())
        conn.execute("create schema schema_check")
        # Alone, or schema.sql would find the live tables and alter those.
        conn.execute("set local search_path = schema_check")
        conn.execute(SCHEMA.read_text(encoding="utf-8"))
        wanted = dict(conn.execute(SCHEMA_PARTS).fetchall())
    return sorted(
        name for name, definition in wanted.items() if live.get(name) != definition
    )


def save_call(call: Call) -> None:
    """Write what is known of a call so far.

    A call is saved more than once. A save never erases what another one wrote, so they
    can land in any order, or one can be lost.
    """
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        write_call(conn, call)


def start_call(call: Call, max_seconds: int) -> float:
    """Write a call that is starting, and return the free seconds already used that day.

    Those are the seconds used from the allowance this caller draws on, without this
    call and without what a pack paid for. A call with no saved end counts as max_seconds.
    So the row reserves the time this call may take, and calls that start together can't
    be given the same time twice.
    """
    bucket = allowance.bucket(call.caller)
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        # Its own statement, so that the next one sees what the last holder committed.
        conn.execute("select pg_advisory_xact_lock(hashtextextended(%s, 0))", (bucket,))
        used = conn.execute(
            # free_seconds is null on a call without a pack, and `least` ignores that.
            # The `case` is allowance.bucket for stored callers.
            f"""
            select coalesce(sum(least({CALL_SECONDS}, free_seconds)), 0)
            from calls join callers on callers.id = caller_id
            where started_at >= %(day)s
                and calls.id <> %(call)s
                and case when kind = 'withheld' then 'withheld' else callers.id end
                    = %(bucket)s
            """,
            {
                "max_seconds": max_seconds,
                "day": allowance.day_start(call.started_at),
                "call": call.id,
                "bucket": bucket,
            },
        ).fetchone()[0]
        write_call(conn, call)
    return float(used)


def write_call(conn: psycopg.Connection, call: Call) -> None:
    conn.execute(
        "insert into callers (id, kind) values (%s, %s) on conflict do nothing",
        (call.caller.id, call.caller.kind),
    )
    conn.execute(
        """
        insert into calls
            (id, caller_id, channel, started_at, ended_at, first_audio_ms)
        values (%s, %s, %s, %s, %s, %s)
        on conflict (id) do update set
            ended_at = coalesce(excluded.ended_at, calls.ended_at),
            first_audio_ms = coalesce(excluded.first_audio_ms, calls.first_audio_ms)
        """,
        (
            call.id,
            call.caller.id,
            call.caller.channel,
            call.started_at,
            call.ended_at,
            call.first_audio_ms,
        ),
    )
    # Every save writes the sources that an earlier one lost. The row above stays locked
    # until this one commits, so two saves can't both find a source missing.
    for source in list(call.sources):  # A copy: the call goes on in another thread.
        moment = (call.id, source.video_id, source.start_seconds)
        conn.execute(
            """
            insert into answer_sources (call_id, video_id, start_seconds, video_title)
            select %s, %s, %s, %s
            where not exists (
                select from answer_sources
                where call_id = %s and video_id = %s and start_seconds = %s
            )
            """,
            (*moment, source.title, *moment),
        )


def read_sources(limit: int) -> list[Source]:
    """Return the `limit` moments that answers came from most recently, by title.

    This is public. The order they were used in would show when calls happened and which
    moments came from the same call, so it is lost here.
    """
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        rows = conn.execute(
            """
            select video_id, video_title, start_seconds
            from (
                select distinct on (video_id, start_seconds)
                    video_id, video_title, start_seconds, cited_at
                from answer_sources
                order by video_id, start_seconds, cited_at desc
            ) moments
            order by cited_at desc limit %s
            """,
            (limit,),
        ).fetchall()
    sources = [Source(*row) for row in rows]
    return sorted(sources, key=lambda s: (s.title.lower(), s.start_seconds))


def start_browser_call(network: str, at: datetime) -> str | None:
    """Count a call starting in the browser, unless a limit is reached.

    Returns that limit, from allowance.reached_start_limit, or None if the call may start.
    `network` is what callers.hide_network returns, never an address.
    """
    today = allowance.day_start(at)
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        # Its own statement, so that the next ones see what the last holder committed.
        conn.execute("select pg_advisory_xact_lock(hashtextextended('browser', 0))")
        conn.execute("delete from browser_starts where started_at < %s", (today,))
        starts = conn.execute(
            "select count(*) filter (where network = %s), count(*) from browser_starts",
            (network,),
        ).fetchone()
        limit = allowance.reached_start_limit(*starts)
        if limit is None:
            conn.execute(
                "insert into browser_starts (network, started_at) values (%s, %s)",
                (network, at),
            )
    return limit


def save_event(kind: str, came_from: str | None = None) -> None:
    """Write that a visitor did something on the site.

    schema.sql lists the kinds, and the words for where a visitor came from. Any other
    word is written as `other`, so a visitor can't put text of their own in the record.
    """
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        write_event(conn, kind, came_from)


def try_events(events: list[tuple[str, str | None]]) -> None:
    """Raise psycopg.Error if any of these couldn't be saved now. None of them is kept."""
    with connect() as conn, conn.transaction(force_rollback=True):
        conn.execute("set local statement_timeout = '3s'")
        for kind, came_from in events:
            write_event(conn, kind, came_from)


def write_event(conn: psycopg.Connection, kind: str, came_from: str | None) -> None:
    conn.execute(
        """
        insert into funnel_events (kind, came_from) values (
            %(kind)s,
            case
                when %(came_from)s::text is null
                    or %(came_from)s = any(came_from_words())
                then %(came_from)s
                else 'other'
            end
        )
        """,
        {"kind": kind, "came_from": came_from},
    )


def read_metrics(since: datetime) -> dict:
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        return conn.execute("select hotline_metrics(%s)", (since,)).fetchone()[0]


def save_spend(spend: Spend, correction: bool = False) -> bool:
    """Publish a reading, or return False if it is already the last one published.

    Costs only grow, so a lower figure means the reading is incomplete, unless the
    operator says it is a correction.
    """
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        # One publisher at a time, or a lower reading could slip in. Readers don't wait.
        conn.execute("lock table spend_snapshots in exclusive mode")
        row = conn.execute(
            """
            select at, factory_usd, livekit_estimate_usd
            from spend_snapshots order by at desc limit 1
            """
        ).fetchone()
        if row:
            last = Spend(*row)
            if spend == last:
                return False
            if spend.at < last.at:
                raise SpendRefusedError("newer figures are already published")
            if spend.at == last.at:
                raise SpendRefusedError(
                    "different figures are already published for the same time"
                )
            for name in ("factory_usd", "livekit_estimate_usd"):
                if getattr(spend, name) < getattr(last, name) and not correction:
                    raise SpendRefusedError(
                        f"{name} is lower than the last published figure. If the lower "
                        "figure is right, publish it once with --correction"
                    )
        conn.execute(
            """
            insert into spend_snapshots (at, factory_usd, livekit_estimate_usd)
            values (%s, %s, %s)
            """,
            (spend.at, spend.factory_usd, spend.livekit_estimate_usd),
        )
    return True


def check_transcription_payments() -> None:
    """Raise psycopg.Error if a payment for a transcription couldn't be saved now."""
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        conn.execute("select from transcription_payments limit 1")


def save_transcription_payment(payment_id: uuid.UUID, usd: float) -> None:
    """Save what one request cost. Saving the same id again changes nothing."""
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        conn.execute(
            """
            insert into transcription_payments (id, usd) values (%s, %s)
            on conflict (id) do nothing
            """,
            (payment_id, usd),
        )


def read_spend() -> list[LedgerEntry]:
    """Return the last reading of each UTC day, newest first, with times in UTC.

    The first is the current figure. An empty list means nothing has been published.
    Each has what had been paid for transcription by its own time, so a payment made
    since the last reading shows up with the next one.
    """
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        rows = conn.execute(
            """
            select distinct on ((at at time zone 'UTC')::date)
                at, factory_usd, livekit_estimate_usd,
                (
                    select coalesce(round(sum(usd), 2), 0)
                    from transcription_payments where paid_at <= spend_snapshots.at
                )
            from spend_snapshots
            order by (at at time zone 'UTC')::date desc, at desc
            """
        ).fetchall()
    return [LedgerEntry(at.astimezone(timezone.utc), *figures) for at, *figures in rows]
