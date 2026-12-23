"""Reads and writes the shared record. schema.sql says what is in it."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg

from hotline import allowance

if TYPE_CHECKING:
    # Only for its type: callers needs LiveKit, which the site does not install.
    from hotline.callers import Caller

SCHEMA = Path(__file__).with_name("schema.sql")

# The seconds a row of `calls` counts for. `least` ignores nulls, which is what makes a
# call with no saved end, whether still open or crashed, count as %(max_seconds)s.
CALL_SECONDS = """greatest(0, least(
    %(max_seconds)s, extract(epoch from calls.ended_at - calls.started_at)
))"""


@dataclass
class Call:
    caller: Caller
    started_at: datetime
    first_audio_ms: int | None = None
    ended_at: datetime | None = None
    id: uuid.UUID = field(default_factory=uuid.uuid4)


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


def save_event(kind: str) -> None:
    """Write that a visitor did something on the site. schema.sql lists the kinds."""
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        conn.execute("insert into funnel_events (kind) values (%s)", (kind,))


def read_metrics(since: datetime) -> dict:
    with connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        return conn.execute("select hotline_metrics(%s)", (since,)).fetchone()[0]
