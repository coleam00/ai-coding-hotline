import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from hotline import metrics, record
from hotline.callers import Caller

START = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
ANN = Caller("phone:ann", "phone", "phone")
BOB = Caller("phone:bob", "phone", "phone")

EMPTY = {
    "calls": 0,
    "distinct_callers": 0,
    "repeat_callers": 0,
    "repeat_rate": 0,
    "talk_page_starts": 0,
    "paywall_views": 0,
    "checkouts": 0,
    "p50_first_audio_ms": None,
    "p95_first_audio_ms": None,
}


def run_metrics(monkeypatch, tmp_path, since: str) -> None:
    monkeypatch.chdir(tmp_path)  # Away from any real .env.local.
    monkeypatch.setattr(sys, "argv", ["hotline.metrics", "--since", since])
    metrics.main()


def test_setting_up_again_keeps_the_record(db) -> None:
    record.save_call(record.Call(ANN, START))

    record.apply_schema()

    assert record.read_metrics(START)["calls"] == 1


def test_an_empty_period_prints_zeros_and_nulls(
    db, monkeypatch, tmp_path, capsys
) -> None:
    run_metrics(monkeypatch, tmp_path, "2026-12-21")

    printed = json.loads(capsys.readouterr().out)
    assert printed == EMPTY
    assert list(printed) == list(EMPTY)


def test_repeat_callers_and_latency(db) -> None:
    for caller, first_audio_ms in ((ANN, 1000), (ANN, 2000), (BOB, None)):
        record.save_call(record.Call(caller, START, first_audio_ms))

    assert record.read_metrics(START) == EMPTY | {
        "calls": 3,
        "distinct_callers": 2,
        "repeat_callers": 1,
        "repeat_rate": 0.5,
        "p50_first_audio_ms": 1500,
        "p95_first_audio_ms": 1950,
    }


def test_since_excludes_what_came_earlier(db, monkeypatch, tmp_path, capsys) -> None:
    midnight = datetime(2026, 12, 21, tzinfo=timezone.utc)
    for at in (midnight - timedelta(seconds=1), midnight):
        record.save_call(record.Call(ANN, at, 1000))
        db.execute(
            "insert into funnel_events (kind, occurred_at) values ('checkout', %s)",
            (at,),
        )

    run_metrics(monkeypatch, tmp_path, "2026-12-21")

    printed = json.loads(capsys.readouterr().out)
    assert (printed["calls"], printed["checkouts"]) == (1, 1)
    assert printed["repeat_callers"] == 0


def test_funnel_events_are_counted_by_kind(db) -> None:
    kinds = ["visit"] * 4 + ["talk_page_start"] * 3 + ["paywall_view"] * 2
    for kind in [*kinds, "checkout"]:
        db.execute("insert into funnel_events (kind) values (%s)", (kind,))

    assert record.read_metrics(START - timedelta(days=9999)) == EMPTY | {
        "talk_page_starts": 3,
        "paywall_views": 2,
        "checkouts": 1,
    }


def test_saves_of_one_call_can_land_in_any_order(db) -> None:
    ended = START + timedelta(minutes=1)
    call_id = record.Call(ANN, START).id

    record.save_call(record.Call(ANN, START, ended_at=ended, id=call_id))
    record.save_call(record.Call(ANN, START, first_audio_ms=900, id=call_id))

    rows = db.execute("select ended_at, first_audio_ms from calls").fetchall()
    assert rows == [(ended, 900)]


@pytest.mark.parametrize("url", ["", "postgresql://u:hunter2@127.0.0.1:1/db"])
def test_a_record_that_cannot_be_read_is_an_error_not_zeros(
    monkeypatch, tmp_path, capsys, url
) -> None:
    monkeypatch.setenv("DATABASE_URL", url)

    with pytest.raises(SystemExit) as stopped:
        run_metrics(monkeypatch, tmp_path, "2026-12-21")

    assert "Could not read the record" in stopped.value.code
    assert "hunter2" not in stopped.value.code
    assert capsys.readouterr().out == ""


def test_the_site_can_import_the_package_without_livekit() -> None:
    code = (
        "import sys, hotline.record, hotline.changes, hotline.allowance, "
        "hotline.purchases, hotline.checkout; sys.exit('livekit' in sys.modules)"
    )
    src = record.SCHEMA.parents[1]

    assert subprocess.run([sys.executable, "-c", code], cwd=src).returncode == 0


def save_past_call(caller, started_at, minutes) -> None:
    ended_at = None if minutes is None else started_at + timedelta(minutes=minutes)
    record.save_call(record.Call(caller, started_at, ended_at=ended_at))


def test_time_used_today_is_this_callers_calls_since_midnight(db) -> None:
    midnight = datetime(2026, 12, 21, 5, tzinfo=timezone.utc)  # Eastern
    save_past_call(ANN, midnight - timedelta(seconds=1), 9)
    save_past_call(BOB, midnight, 8)
    save_past_call(ANN, midnight, 2)
    save_past_call(ANN, midnight + timedelta(hours=1), 3)
    assert record.start_call(record.Call(ANN, START), 600) == 5 * 60

    # That call is still open, so it holds the ten minutes it may take.
    assert record.start_call(record.Call(ANN, START), 600) == 15 * 60


def test_a_call_waits_for_the_one_checked_before_it(db, monkeypatch) -> None:
    """The first check is held between reading and writing while the second starts."""
    write = record.write_call
    reading = threading.Event()
    second_started = threading.Event()

    def slow_write(conn, call) -> None:
        if not reading.is_set():
            reading.set()
            second_started.wait(5)
            time.sleep(0.3)  # Long enough for an unlocked second check to finish.
        write(conn, call)

    monkeypatch.setattr(record, "write_call", slow_write)
    with ThreadPoolExecutor() as threads:
        first = threads.submit(record.start_call, record.Call(ANN, START), 600)
        reading.wait(5)
        second = threads.submit(record.start_call, record.Call(ANN, START), 600)
        second_started.set()

    assert (first.result(), second.result()) == (0, 600)


def test_withheld_callers_share_one_allowance(db) -> None:
    for name in ("one", "two"):
        save_past_call(Caller(f"withheld:{name}", "withheld", "phone"), START, 4)
    save_past_call(ANN, START, 5)

    third = record.Call(Caller("withheld:three", "withheld", "phone"), START)
    assert record.start_call(third, 600) == 8 * 60


def test_spend_is_the_last_reading_of_each_utc_day(db) -> None:
    midnight = datetime(2026, 12, 22, tzinfo=timezone.utc)
    readings = [
        record.Spend(midnight + timedelta(minutes=minutes), Decimal(usd), Decimal(1))
        for minutes, usd in ((-60, 10), (-1, 20), (1, 30), (600, 40))
    ]
    for reading in readings:
        assert record.save_spend(reading)

    assert record.read_spend() == [readings[3], readings[1]]
