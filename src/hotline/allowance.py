"""How much call time each caller gets a day, and how many browser calls may start.

The only place that decides either.
"""

import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from hotline.callers import Caller

# Minutes, because minutes are what cost money. Thirty is three full-length calls: a
# question, a follow-up, and room for a dropped call.
DAILY_SECONDS = 30 * 60

# Callers who hide their number can't be told apart, so they all share this much. Anyone
# can leave the pool by showing their number.
WITHHELD_DAILY_SECONDS = 60 * 60

# Less than this left counts as none, so nobody is greeted and cut off at once.
MIN_CALL_SECONDS = 60

# A visitor can get a new browser id, and with it a new allowance, by clearing the browser's
# storage, so calls started on the site are also counted by network. Ten is room for a
# household or a small office, and for dropped calls.
NETWORK_DAILY_STARTS = 10

# For everyone together, so that changing networks can't drain the budget either.
BROWSER_DAILY_STARTS = 100

# The hotline has a US number. Callers are told "midnight Eastern time".
DAY_ZONE = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class Grant:
    """How long one call may last. 0 seconds means the caller is refused."""

    seconds: int
    withheld: bool = False


def daily_allowance(caller: Caller) -> int:
    """The caller's seconds of call time a day. A paid tier changes this function."""
    return WITHHELD_DAILY_SECONDS if caller.kind == "withheld" else DAILY_SECONDS


def bucket(caller: Caller) -> str:
    """The name of the allowance this caller draws on."""
    return "withheld" if caller.kind == "withheld" else caller.id


def day_start(at: datetime) -> datetime:
    """The Eastern midnight that began the day `at` falls in."""
    return at.astimezone(DAY_ZONE).replace(hour=0, minute=0, second=0, microsecond=0)


def grant(caller: Caller, used_seconds: float, max_seconds: int) -> Grant:
    left = daily_allowance(caller) - used_seconds
    seconds = int(min(max_seconds, left)) if left >= MIN_CALL_SECONDS else 0
    return Grant(seconds, caller.kind == "withheld")


def reached_start_limit(
    network_starts: int, all_starts: int
) -> Literal["network", "everyone"] | None:
    """Which limit stops one more browser call today, given those already started."""
    if network_starts >= NETWORK_DAILY_STARTS:
        return "network"
    if all_starts >= BROWSER_DAILY_STARTS:
        return "everyone"
    return None


def outage_grant(caller: Caller, at: datetime, max_seconds: int) -> Grant:
    """Grant a call without the shared record: the same allowance, as whole calls.

    Each call takes one of the caller's files for the day, on this agent server's disk.
    Calls run in separate processes, and only one of them can create a given file.
    """
    folder = Path(tempfile.gettempdir()) / "hotline-outage"
    folder.mkdir(exist_ok=True)
    # Windows doesn't allow ":" in a file name.
    name = f"{day_start(at).date()}-{bucket(caller).replace(':', '-')}"
    withheld = caller.kind == "withheld"
    for n in range(daily_allowance(caller) // max_seconds):
        try:
            (folder / f"{name}-{n}").touch(exist_ok=False)
        except FileExistsError:
            continue
        return Grant(max_seconds, withheld)
    return Grant(0, withheld)
