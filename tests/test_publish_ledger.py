import json
import sys
from dataclasses import astuple
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import app as site
import pytest

from hotline import publish_ledger, record

NOW = datetime.now(timezone.utc).replace(microsecond=0)
EARLIER = NOW - timedelta(hours=1)
PUBLISHED = record.Spend(EARLIER, Decimal("40.10"), Decimal("2.05"))


def export(at=NOW, factory=41.25, livekit=3.5) -> dict:
    """An export as the outside program writes it: `at` is local, with no offset."""
    return {
        "at": at.astimezone().replace(tzinfo=None).isoformat(),
        "factory_api_equivalent": {"total": factory, "today": 1.5},
        "livekit": {"estimate": livekit, "sessions_seen": 3},
    }


@pytest.fixture
def publish(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # Away from any real .env.local.

    def run(content, *options: str) -> None:
        path = tmp_path / "ledger.json"
        if content is not None:
            text = content if isinstance(content, str) else json.dumps(content)
            path.write_text(text, encoding="utf-8")
        monkeypatch.setattr(
            sys, "argv", ["hotline.publish_ledger", str(path), *options]
        )
        publish_ledger.main()

    return run


def stored(db) -> list[tuple]:
    return db.execute("select * from spend_snapshots order by at").fetchall()


def test_the_page_shows_the_exports_figures_and_nothing_private(
    db, publish, capsys
) -> None:
    private = {
        "caps": {"total": 98761, "note": "secret-cap"},
        "hard_stop": "secret-stop: 98762 reached",
        "hold_set": "secret-hold",
    }

    publish(export() | private)

    assert stored(db) == [(NOW, Decimal("41.25"), Decimal("3.50"))]
    page = site.app.test_client().get("/ledger").text
    for shown in ("$41.25", "$3.50", "$44.75", f"{NOW:%H:%M} UTC"):
        assert shown in page
    output = capsys.readouterr()
    for secret in ("98761", "98762", "secret"):
        assert secret not in page + output.out + output.err + str(stored(db))


def test_publishing_twice_changes_nothing(db, publish, capsys) -> None:
    db.execute(
        "insert into transcription_payments (paid_at, usd) values (%s, 14.94)",
        (EARLIER,),
    )
    publish(export())
    before = record.read_spend()
    publish(export())

    assert len(stored(db)) == 1
    assert record.read_spend() == before
    assert before[0].transcription_usd == Decimal("14.94")
    assert before[0].total_usd == Decimal("59.69")
    assert "already published" in capsys.readouterr().out


def without(*path: str) -> dict:
    content = section = export()
    for key in path[:-1]:
        section = section[key]
    del section[path[-1]]
    return content


@pytest.mark.parametrize(
    "content",
    [
        None,  # No file.
        json.dumps(export())[:-20],
        "[]",
        without("at"),
        without("factory_api_equivalent"),
        without("factory_api_equivalent", "total"),
        without("livekit", "estimate"),
        export() | {"livekit": 98761},
        *(
            export(factory=bad)
            for bad in (0, 0.001, -98761, float("nan"), float("inf"), True, "98761")
        ),
        json.dumps(export(factory=98761)).replace("98761", "98761e99999"),
        json.dumps(export(factory=98761)).replace("98761", "-98761e99999"),
        export(livekit=0),
        export() | {"at": "98761"},
        export() | {"at": 98761},
        export(at=NOW + timedelta(days=1)),
    ],
)
def test_a_damaged_export_is_refused_and_the_last_figures_stay(
    db, publish, capsys, content
) -> None:
    record.save_spend(PUBLISHED)

    # --correction turns off the lower-figure rule, so validation has to refuse these.
    with pytest.raises(SystemExit) as stopped:
        publish(content, "--correction")

    assert stopped.value.code.startswith("Nothing was published")
    assert "98761" not in stopped.value.code
    assert capsys.readouterr().out == ""
    assert stored(db) == [astuple(PUBLISHED)]


@pytest.mark.parametrize(
    ("content", "correctable"),
    [
        (export(factory=40.09), True),
        (export(livekit=2.04), True),
        (export(at=EARLIER - timedelta(minutes=1)), False),
        (export(at=EARLIER), False),
    ],
)
def test_a_reading_that_cannot_follow_the_last_one_is_refused(
    db, publish, content, correctable
) -> None:
    record.save_spend(PUBLISHED)

    with pytest.raises(SystemExit, match="Nothing was published"):
        publish(content)
    assert len(stored(db)) == 1

    if correctable:
        publish(content, "--correction")
        assert len(stored(db)) == 2
    else:
        with pytest.raises(SystemExit, match="Nothing was published"):
            publish(content, "--correction")
        assert len(stored(db)) == 1


def test_an_unreachable_record_is_an_error(publish, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@127.0.0.1:1/db")

    with pytest.raises(SystemExit) as stopped:
        publish(export())

    assert stopped.value.code.startswith("Nothing was published")
    assert "hunter2" not in stopped.value.code
