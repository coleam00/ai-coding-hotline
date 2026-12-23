import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone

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
    code = "import sys, hotline.record, hotline.changes; sys.exit('livekit' in sys.modules)"
    src = record.SCHEMA.parents[1]

    assert subprocess.run([sys.executable, "-c", code], cwd=src).returncode == 0
