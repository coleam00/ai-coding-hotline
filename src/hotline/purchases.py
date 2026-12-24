"""Sells and redeems minute packs: the site issues a code, and the agent takes it."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import UUID

import psycopg

from hotline import allowance, record
from hotline.allowance import Grant

# A code is one of a million, so what keeps guessing hopeless is how few tries there are.
# Everyone's is counted by the hour, so that an attacker can lock buyers out for an hour
# at most and not for a day.
CALLER_TRIES_A_DAY = 5
EVERYONES_TRIES_AN_HOUR = 20

# The seconds of a call that its pack pays for: what goes past the free time.
PAID_SECONDS = f"greatest(0, {record.CALL_SECONDS} - free_seconds)"

Outcome = Literal[
    "accepted",
    "already",  # This call has a pack.
    "wrong",
    "ended",  # The pack has expired, was refunded or disputed, or is used up.
    "busy",  # All packs together have used their time for today.
    # Too many wrong tries, so the code was not looked at.
    "locked",  # The caller's own. Lasts until the day ends.
    "paused",  # Everyone's together. Lasts up to an hour.
    "unavailable",  # It couldn't be checked.
]


@dataclass(frozen=True)
class Purchase:
    code: str
    seconds: int
    expires_at: datetime
    ended: bool  # As a call would find it now.


@dataclass(frozen=True)
class Redemption:
    outcome: Outcome
    grant: Grant
    pack_seconds_left: int = 0


def issue(checkout_session_id: str, count: bool) -> None:
    """Make a pack and its code for a paid checkout, once however often it is called.

    `count` adds it to the funnel's checkouts.
    """
    with record.connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        while True:
            issued = conn.execute(
                """
                insert into purchases (checkout_session_id, code, seconds, expires_at)
                values (%s, %s, %s, now() + %s)
                on conflict do nothing
                returning id
                """,
                (
                    checkout_session_id,
                    f"{secrets.randbelow(10**6):06}",
                    allowance.PACK_SECONDS,
                    timedelta(days=allowance.PACK_DAYS),
                ),
            ).fetchone()
            if issued:
                break
            # Either this checkout already has its pack, or the code is taken.
            if conn.execute(
                "select 1 from purchases where checkout_session_id = %s",
                (checkout_session_id,),
            ).fetchone():
                return
        if count:
            conn.execute("insert into funnel_events (kind) values ('checkout')")


def end(checkout_session_id: str, count: bool) -> None:
    """End a pack whose payment was refunded or disputed. Its past calls stay as they are.

    `count` is as in issue. The pack is issued first if it isn't there, because Stripe
    can report a refund before the sale. The late sale then finds a pack that has ended.
    """
    issue(checkout_session_id, count)
    with record.connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        conn.execute(
            """
            update purchases set expires_at = least(expires_at, now())
            where checkout_session_id = %s
            """,
            (checkout_session_id,),
        )


def find(checkout_session_id: str) -> Purchase | None:
    with record.connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        row = conn.execute(
            """
            select id, code, seconds, expires_at, expires_at <= now()
            from purchases where checkout_session_id = %s
            """,
            (checkout_session_id,),
        ).fetchone()
        if row is None:
            return None
        purchase_id, code, sold, expires_at, expired = row
        left = _seconds_left(
            conn, purchase_id, sold, expired, allowance.MAX_CALL_SECONDS
        )
    return Purchase(code, sold, expires_at, ended=left == 0)


def _seconds_left(
    conn: psycopg.Connection,
    purchase_id: int,
    sold: int,
    expired: bool,
    max_seconds: int,
    call_id: UUID | None = None,
) -> int:
    """The seconds a pack can still give a call, or 0 if the pack has ended.

    This alone decides whether a pack has ended, for a call and for the site. `call_id`
    is the call that asks, whose own reservation doesn't count.
    """
    if expired:
        return 0
    [used] = conn.execute(
        f"""
        select coalesce(sum({PAID_SECONDS}), 0) from calls
        where purchase_id = %(purchase)s and id is distinct from %(call)s
        """,
        {"purchase": purchase_id, "max_seconds": max_seconds, "call": call_id},
    ).fetchone()
    left = int(sold - used)
    return left if left >= allowance.MIN_CALL_SECONDS else 0


def redeem(call: record.Call, code: str, free: Grant, max_seconds: int) -> Redemption:
    """Check a code said on a call that was granted `free`, and link the call to its pack.

    A refusal leaves the call its free grant. An accepted call reserves the pack time it
    may take until its end is saved, as record.start_call does with free time.
    """
    bucket = allowance.bucket(call.caller)
    with record.connect() as conn:
        conn.execute("set local statement_timeout = '3s'")
        # One redemption at a time, so that neither tries nor minutes are counted twice.
        # Its own statement, so that the next one sees what the last holder committed.
        conn.execute("select pg_advisory_xact_lock(hashtextextended('redeem', 0))")

        now = datetime.now(timezone.utc)
        by_caller, by_everyone = conn.execute(
            """
            select
                (select count(*) from code_attempts
                    where bucket = %s and attempted_at >= %s),
                (select count(*) from code_attempts where attempted_at > %s)
            """,
            (bucket, allowance.day_start(now), now - timedelta(hours=1)),
        ).fetchone()
        if by_caller >= CALLER_TRIES_A_DAY:
            return Redemption("locked", free)
        if by_everyone >= EVERYONES_TRIES_AN_HOUR:
            return Redemption("paused", free)

        purchase = conn.execute(
            "select id, seconds, expires_at <= now() from purchases where code = %s",
            (code,),
        ).fetchone()
        if purchase is None:
            conn.execute("insert into code_attempts (bucket) values (%s)", (bucket,))
            return Redemption("wrong", free)

        purchase_id, sold, expired = purchase
        left = _seconds_left(conn, purchase_id, sold, expired, max_seconds, call.id)
        if left == 0:
            return Redemption("ended", free)
        [used_today] = conn.execute(
            f"""
            select coalesce(sum({PAID_SECONDS}), 0) from calls
            where purchase_id is not null and started_at >= %(day)s and id <> %(call)s
            """,
            {
                "day": allowance.day_start(call.started_at),
                "max_seconds": max_seconds,
                "call": call.id,
            },
        ).fetchone()
        left_today = int(allowance.PACKS_DAILY_SECONDS - used_today)
        if left_today < allowance.MIN_CALL_SECONDS:
            return Redemption("busy", free)

        # The call is only in the record already if the record worked when it started.
        record.write_call(conn, call)
        conn.execute(
            "update calls set purchase_id = %s, free_seconds = %s where id = %s",
            (purchase_id, free.seconds, call.id),
        )
    grant = allowance.with_pack(free, min(left, left_today), max_seconds)
    return Redemption("accepted", grant, left)
