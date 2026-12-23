from datetime import datetime, timezone

import pytest

from hotline import allowance
from hotline.allowance import DAILY_SECONDS, Grant
from hotline.callers import Caller

ANN = Caller("phone:ann", "phone", "phone")


@pytest.mark.parametrize(
    ("left", "seconds"),
    [(-300, 0), (0, 0), (59, 0), (60, 60), (599, 599), (600, 600), (1800, 600)],
)
def test_a_call_gets_what_is_left_up_to_the_longest_call(left, seconds) -> None:
    assert allowance.grant(ANN, DAILY_SECONDS - left, 600) == Grant(seconds)


@pytest.mark.parametrize(
    ("at", "start"),
    [
        # Midnight Eastern is 05:00 UTC in winter and 04:00 UTC in summer.
        ("2026-12-22T04:59:59", "2026-12-21T05:00:00"),
        ("2026-12-22T05:00:00", "2026-12-22T05:00:00"),
        ("2026-07-02T03:59:59", "2026-07-01T04:00:00"),
        ("2026-07-02T04:00:00", "2026-07-02T04:00:00"),
    ],
)
def test_the_day_starts_at_midnight_eastern(at, start) -> None:
    def utc(text):
        return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)

    assert allowance.day_start(utc(at)) == utc(start)
