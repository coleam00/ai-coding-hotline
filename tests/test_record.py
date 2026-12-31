import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import psycopg
import pytest

from hotline import allowance, metrics, record, setup_db
from hotline.callers import Caller
from hotline.sources import Source

START = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
ANN = Caller("phone:ann", "phone", "phone")
BOB = Caller("phone:bob", "phone", "phone")
WEB = Caller("browser:web", "browser", "browser")

NOWHERE = {"youtube": 0, "github": 0, "search": 0, "other": 0, "unknown": 0}
EMPTY = {
    "calls": 0,
    "distinct_callers": 0,
    "browser_callers": 0,
    "repeat_callers": 0,
    "repeat_rate": 0,
    "visits": 0,
    "visits_from": NOWHERE,
    "answer_page_views": 0,
    "talk_page_views": 0,
    "talk_page_views_from": NOWHERE,
    "talk_page_starts": 0,
    "talk_video_opens": 0,
    "paywall_views": 0,
    "checkouts": 0,
    "p50_first_audio_ms": None,
    "p95_first_audio_ms": None,
}


def run_metrics(monkeypatch, tmp_path, since: str) -> None:
    monkeypatch.chdir(tmp_path)  # Away from any real .env.local.
    monkeypatch.setattr(sys, "argv", ["hotline.metrics", "--since", since])
    metrics.main()


def run_setup_db(monkeypatch, tmp_path, *flags: str) -> None:
    monkeypatch.chdir(tmp_path)  # Away from any real .env.local.
    monkeypatch.setattr(sys, "argv", ["hotline.setup_db", *flags])
    setup_db.main()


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


def test_two_calls_from_one_browser_are_one_repeat_browser_caller(db) -> None:
    for caller in (WEB, WEB, ANN):
        record.save_call(record.Call(caller, START))
    record.save_call(
        record.Call(Caller("browser:old", "browser", "browser"), START - timedelta(1))
    )

    assert record.read_metrics(START) == EMPTY | {
        "calls": 3,
        "distinct_callers": 2,
        "browser_callers": 1,
        "repeat_callers": 1,
        "repeat_rate": 0.5,
    }


def test_since_excludes_what_came_earlier(db, monkeypatch, tmp_path, capsys) -> None:
    midnight = datetime(2026, 12, 21, tzinfo=timezone.utc)
    for at in (midnight - timedelta(seconds=1), midnight):
        record.save_call(record.Call(ANN, at, 1000))
        for kind in ("visit", "talk_page_view", "checkout"):
            db.execute(
                "insert into funnel_events (kind, came_from, occurred_at)"
                " values (%s, 'github', %s)",
                (kind, at),
            )

    run_metrics(monkeypatch, tmp_path, "2026-12-21")

    printed = json.loads(capsys.readouterr().out)
    assert (printed["calls"], printed["checkouts"]) == (1, 1)
    assert (printed["visits"], printed["talk_page_views"]) == (1, 1)
    for counts in (printed["visits_from"], printed["talk_page_views_from"]):
        assert counts == NOWHERE | {"github": 1}
    assert printed["repeat_callers"] == 0


def test_funnel_events_are_counted_by_kind(db) -> None:
    kinds = ["visit"] * 5 + ["talk_page_view"] * 4 + ["talk_page_start"] * 3
    kinds += ["answer_page_view"] * 6 + ["talk_video_open"] * 7
    for kind in [*kinds, "paywall_view", "paywall_view", "checkout"]:
        db.execute("insert into funnel_events (kind) values (%s)", (kind,))

    assert record.read_metrics(START - timedelta(days=9999)) == EMPTY | {
        "visits": 5,
        "visits_from": NOWHERE | {"unknown": 5},
        "answer_page_views": 6,
        "talk_page_views": 4,
        "talk_page_views_from": NOWHERE | {"unknown": 4},
        "talk_page_starts": 3,
        "talk_video_opens": 7,
        "paywall_views": 2,
        "checkouts": 1,
    }


def test_only_a_listed_word_for_where_a_visitor_came_from_is_stored(db) -> None:
    for word in (*NOWHERE, "made up"):
        record.save_event("visit", word)

    stored = db.execute("select came_from from funnel_events order by id").fetchall()
    assert [word for (word,) in stored] == [*NOWHERE, "other"]
    with pytest.raises(psycopg.errors.CheckViolation):
        db.execute(
            "insert into funnel_events (kind, came_from) values ('visit', 'made up')"
        )


def test_setting_up_again_brings_an_older_table_up_to_date(db) -> None:
    old_rows = [("visit", START), ("checkout", START + timedelta(hours=1))]
    read = "select kind, occurred_at from funnel_events order by id"
    try:
        db.execute("drop table funnel_events")
        # As it was first created on the live database.
        db.execute(
            """
            create table if not exists funnel_events (
                id bigint generated always as identity primary key,
                kind text not null
                    check (kind in ('visit', 'talk_page_start', 'paywall_view', 'checkout')),
                session_id text,
                occurred_at timestamptz not null default now()
            )
            """
        )
        for row in old_rows:
            db.execute(
                "insert into funnel_events (kind, occurred_at) values (%s, %s)", row
            )
        with pytest.raises(psycopg.errors.CheckViolation):
            db.execute("insert into funnel_events (kind) values ('talk_page_view')")

        record.apply_schema()
        record.apply_schema()

        record.save_event("talk_page_view", "youtube")
        record.save_event("visit", "github")
        *kept, (new_kind, _), _ = db.execute(read).fetchall()
        assert (kept, new_kind) == (old_rows, "talk_page_view")
        assert record.read_metrics(START) == EMPTY | {
            "visits": 2,
            "visits_from": NOWHERE | {"github": 1, "unknown": 1},
            "talk_page_views": 1,
            "talk_page_views_from": NOWHERE | {"youtube": 1},
            "checkouts": 1,
        }
        with pytest.raises(psycopg.errors.CheckViolation):
            record.save_event("something else")
    finally:
        # Every test shares this database.
        db.execute("drop table if exists funnel_events")
        record.apply_schema()


# As a new kind of event finds a live database that nobody has updated.
WITHOUT_A_KIND = """
    alter table funnel_events drop constraint funnel_events_kind_check;
    alter table funnel_events add constraint funnel_events_kind_check
        check (kind in ('visit', 'talk_page_view', 'talk_page_start', 'paywall_view', 'checkout'))
"""


def test_checking_a_current_record_passes_and_changes_nothing(
    db, monkeypatch, tmp_path, capsys
) -> None:
    record.save_event("visit", "github")
    count = """
        select (select count(*) from funnel_events),
            (select count(*) from transcription_payments),
            (select count(*) from pg_namespace where nspname = 'schema_check')
    """
    before = db.execute(count).fetchone()

    run_setup_db(monkeypatch, tmp_path, "--check")

    assert capsys.readouterr().out == "The record is up to date.\n"
    assert db.execute(count).fetchone() == before == (1, 0, 0)


@pytest.mark.parametrize(
    ("make_older", "part"),
    [
        (
            "alter table funnel_events drop column came_from",
            "column funnel_events.came_from",
        ),
        (WITHOUT_A_KIND, "rule funnel_events_kind_check on funnel_events"),
        (
            "create or replace function hotline_metrics(since timestamptz) returns json "
            "language sql stable as $$ select '{}'::json $$",
            "function hotline_metrics(since timestamp with time zone)",
        ),
    ],
    ids=["missing column", "missing event kind", "older function put back"],
)
def test_checking_an_older_record_names_the_part_and_the_fix(
    db, monkeypatch, tmp_path, make_older, part
) -> None:
    try:
        db.execute(make_older)

        with pytest.raises(SystemExit) as stopped:
            run_setup_db(monkeypatch, tmp_path, "--check")
        assert part in stopped.value.code
        assert "uv run python -m hotline.setup_db" in stopped.value.code

        run_setup_db(monkeypatch, tmp_path)
        run_setup_db(monkeypatch, tmp_path, "--check")
    finally:
        # Every test shares this database.
        record.apply_schema()


def test_the_numbers_from_an_older_record_come_with_an_error(
    db, monkeypatch, tmp_path, capsys
) -> None:
    try:
        db.execute(WITHOUT_A_KIND)

        with pytest.raises(SystemExit, match=r"hotline\.setup_db"):
            run_metrics(monkeypatch, tmp_path, "2026-12-21")

        assert json.loads(capsys.readouterr().out) == EMPTY
    finally:
        # Every test shares this database.
        record.apply_schema()


def test_a_record_that_cannot_be_checked_is_an_error_without_the_address(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@127.0.0.1:1/db")

    with pytest.raises(SystemExit, match="Could not check the record") as stopped:
        run_setup_db(monkeypatch, tmp_path, "--check")

    printed = capsys.readouterr()
    assert "hunter2" not in stopped.value.code + printed.out + printed.err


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
        "import sys, hotline.record, hotline.changes, hotline.callers, "
        "hotline.allowance, hotline.purchases, hotline.checkout, hotline.sources; "
        "sys.exit('livekit' in sys.modules)"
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


def test_a_source_is_stored_once_however_often_its_call_is_saved(db) -> None:
    call = record.Call(ANN, START)
    call.sources.append(Source("abc", "A title", 725))
    # The call's first save, from before it had a source, never arrived.
    for _ in range(3):
        record.save_call(call)

    rows = db.execute(
        "select call_id, video_id, video_title, start_seconds from answer_sources"
    ).fetchall()
    assert rows == [(call.id, "abc", "A title", 725)]


def test_recent_sources_are_the_latest_moments_in_title_order(db) -> None:
    def cite(source: Source, minute: int) -> None:
        call = record.Call(ANN, START, sources=[source])
        record.save_call(call)
        db.execute(
            "update answer_sources set cited_at = %s where call_id = %s",
            (START + timedelta(minutes=minute), call.id),
        )

    old = Source("old", "An old one", 5)
    again = Source("b", "beta", 60)
    later_moment = Source("b", "beta", 120)
    alpha = Source("a", "Alpha", 30)
    cite(again, 0)
    cite(old, 1)
    cite(later_moment, 2)
    cite(alpha, 3)
    cite(again, 4)

    assert record.read_sources(3) == [alpha, again, later_moment]
    assert record.read_sources(30) == [alpha, old, again, later_moment]


def browser_starts(db) -> int:
    return db.execute("select count(*) from browser_starts").fetchone()[0]


def test_all_networks_together_have_a_limit(db) -> None:
    db.execute(
        "insert into browser_starts (network, started_at)"
        " select 'network ' || n, %s from generate_series(2, %s) n",
        (START, allowance.BROWSER_DAILY_STARTS),
    )
    assert record.start_browser_call("the last", START) is None

    assert record.start_browser_call("one more", START) == "everyone"
    assert browser_starts(db) == allowance.BROWSER_DAILY_STARTS


def test_a_new_eastern_day_starts_the_count_again_and_forgets_the_last(db) -> None:
    midnight = datetime(2026, 12, 22, 5, tzinfo=timezone.utc)
    before = midnight - timedelta(seconds=1)
    for _ in range(allowance.NETWORK_DAILY_STARTS):
        record.start_browser_call("home", before)
    assert record.start_browser_call("home", before) == "network"

    assert record.start_browser_call("home", midnight) is None
    assert browser_starts(db) == 1


def test_starts_at_the_same_moment_cannot_pass_the_limit(db, monkeypatch) -> None:
    decide = allowance.reached_start_limit

    def slow_decide(*starts):
        time.sleep(0.05)  # Long enough for an unlocked check to read the same count.
        return decide(*starts)

    monkeypatch.setattr(allowance, "reached_start_limit", slow_decide)
    count = allowance.NETWORK_DAILY_STARTS + 5
    with ThreadPoolExecutor(count) as threads:
        limits = list(
            threads.map(
                lambda _: record.start_browser_call("home", START), range(count)
            )
        )

    assert limits.count(None) == allowance.NETWORK_DAILY_STARTS
    assert browser_starts(db) == allowance.NETWORK_DAILY_STARTS


def test_spend_is_the_last_reading_of_each_utc_day(db) -> None:
    midnight = datetime(2026, 12, 22, tzinfo=timezone.utc)
    readings = [
        record.Spend(midnight + timedelta(minutes=minutes), Decimal(usd), Decimal(1))
        for minutes, usd in ((-60, 10), (-1, 20), (1, 30), (600, 40))
    ]
    for reading in readings:
        assert record.save_spend(reading)

    assert record.read_spend() == [
        record.LedgerEntry(*astuple(reading), transcription_usd=Decimal(0))
        for reading in (readings[3], readings[1])
    ]


def test_setting_up_twice_leaves_the_reported_payments_in_once(db) -> None:
    record.apply_schema()
    record.apply_schema()

    rows = db.execute("select reported_in, usd from transcription_payments").fetchall()
    assert dict(rows) == {"PR #25": Decimal("9.65"), "PR #34": Decimal("5.29")}
    assert len(rows) == 2


def test_a_reading_has_what_transcription_had_cost_by_then(db) -> None:
    def pay(at: datetime, usd: str) -> None:
        db.execute(
            "insert into transcription_payments (paid_at, usd) values (%s, %s)",
            (at, Decimal(usd)),
        )

    def publish(at: datetime) -> None:
        record.save_spend(record.Spend(at, Decimal(10), Decimal(1)))

    def figures() -> list[tuple]:
        return [(e.transcription_usd, e.total_usd) for e in record.read_spend()]

    day = timedelta(days=1)
    publish(START)
    for _ in range(3):  # Each would round to nothing by itself.
        pay(START + timedelta(hours=1), "0.004")
    publish(START + day)
    pay(START + day + timedelta(hours=1), "2")
    before, first = (Decimal(0), Decimal(11)), (Decimal("0.01"), Decimal("11.01"))
    assert figures() == [first, before]

    publish(START + 2 * day)
    assert figures() == [(Decimal("2.01"), Decimal("13.01")), first, before]
