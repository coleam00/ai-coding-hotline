"""Reads and writes the shared record. schema.sql says what is in it."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg

if TYPE_CHECKING:
    # Only for its type: callers needs LiveKit, which the site does not install.
    from hotline.callers import Caller

SCHEMA = Path(__file__).with_name("schema.sql")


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
