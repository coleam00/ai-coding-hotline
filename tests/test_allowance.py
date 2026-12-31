import tempfile
from datetime import datetime, timedelta, timezone

import pytest

from hotline import allowance
from hotline.allowance import DAILY_SECONDS, Grant
from hotline.callers import Caller

ANN = Caller("phone:ann", "phone", "phone")
HIDDEN = Caller("withheld:x", "withheld", "phone")


@pytest.mark.parametrize(
    ("left", "seconds"),
    [(-300, 0), (0, 0), (59, 0), (60, 60), (599, 599), (600, 600), (1800, 600)],
)
def test_a_call_gets_what_is_left_up_to_the_longest_call(left, seconds) -> None:
    granted = allowance.grant(ANN, DAILY_SECONDS - left, 600)

    # What is left is kept as it is, also when it is too little for a call.
    assert granted == Grant(seconds, free_left=max(0, left))


def test_hidden_numbers_have_a_larger_allowance_and_are_marked() -> None:
    granted = allowance.grant(HIDDEN, 1800, 600)

    assert granted == Grant(600, withheld=True, free_left=1800)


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


def test_without_the_record_callers_are_served_again_the_next_day(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    midnight = datetime(2026, 12, 22, 5, tzinfo=timezone.utc)  # Eastern
    before = midnight - timedelta(minutes=1)

    for _ in range(6):
        assert allowance.outage_grant(HIDDEN, before, 600).seconds == 600
    assert allowance.outage_grant(HIDDEN, before, 600) == Grant(0, withheld=True)

    assert allowance.outage_grant(HIDDEN, midnight, 600) == Grant(600, withheld=True)
