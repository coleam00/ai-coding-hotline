import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import app as site
import pytest

from hotline import record

# Not a Caller, which needs LiveKit: these tests also run with only what the site installs.
ANN = SimpleNamespace(id="phone:ann-hash", kind="phone", channel="phone")
NO_DATABASE = "postgresql://u:hunter2@127.0.0.1:1/db"


@pytest.fixture
def client():
    return site.app.test_client()


def scoreboard(page: str) -> dict[str, str]:
    return dict(re.findall(r"<dt>(.*?)</dt>\s*<dd.*?>(.*?)</dd>", page))


def save_calls(*first_audio_ms: int | None) -> None:
    for ms in first_audio_ms:
        record.save_call(record.Call(ANN, site.SINCE, ms))


def test_the_scoreboard_shows_the_metrics_commands_numbers(db, github, client) -> None:
    save_calls(1000, 2000, None)
    record.save_call(record.Call(ANN, site.SINCE - timedelta(seconds=1), 9000))
    github.merge(1)
    github.labelled = [{"number": 1}, {"number": 2}]

    response = client.get("/")

    metrics = record.read_metrics(site.SINCE)
    assert (metrics["calls"], metrics["p50_first_audio_ms"]) == (3, 1500)
    assert scoreboard(response.text) == {
        "Calls": "3",
        "Median time to first words": "1.50 s",
        "Merged changes": "1",
        "Cole's nudges": "2",
    }
    assert "Since 21 December 2026" in response.text
    assert "s-maxage=600" in response.headers["Vercel-CDN-Cache-Control"]


def test_a_median_with_nothing_to_measure_is_not_a_number(db, github, client) -> None:
    page = client.get("/").text

    assert scoreboard(page)["Calls"] == "0"
    assert scoreboard(page)["Median time to first words"] == "Not measured yet"
    assert "No changes have been merged yet." in page


@pytest.mark.parametrize(
    ("record_down", "github_down"), [(True, False), (False, True), (True, True)]
)
def test_the_page_loads_and_says_what_it_cannot_reach(
    db, github, client, monkeypatch, caplog, record_down, github_down
) -> None:
    save_calls(1000)
    github.merge(1)
    if record_down:
        monkeypatch.setenv("DATABASE_URL", NO_DATABASE)
    if github_down:
        github.broken = "pulls"

    response = client.get("/")

    missing = "Unavailable right now"
    assert response.status_code == 200
    assert "tel:+12402127076" in response.text
    assert scoreboard(response.text) == {
        "Calls": missing if record_down else "1",
        "Median time to first words": missing if record_down else "1.00 s",
        "Merged changes": missing if github_down else "1",
        "Cole's nudges": missing if github_down else "0",
    }
    assert ("can't be reached right now" in response.text) == github_down
    assert response.headers["Vercel-CDN-Cache-Control"] == "s-maxage=60"
    assert "hunter2" not in caplog.text


def test_a_newly_merged_change_appears_and_its_text_is_escaped(
    db, github, client
) -> None:
    assert "/pull/7" not in client.get("/").text

    github.merge(7, "<script>alert(1)</script>", "Bad <script>alert(2)</script> text.")

    page = client.get("/").text
    assert f'href="https://github.com/{site.changes.REPO}/pull/7"' in page
    assert "&lt;script&gt;alert(1)" in page
    assert "Bad &lt;script&gt;alert(2)" in page
    assert "<script>alert" not in page


def test_nothing_else_in_the_record_reaches_the_page(db, github, client) -> None:
    save_calls(1000, 2000)
    call_ids = [str(row[0]) for row in db.execute("select id from calls")]

    page = client.get("/").text

    for private in (ANN.id, "ann-hash", *call_ids, "distinct_callers"):
        assert private not in page


def test_a_visit_is_recorded_without_personal_data(db, client, monkeypatch) -> None:
    monkeypatch.setenv("VERCEL_ENV", "production")

    response = client.post("/visit", headers={"User-Agent": "someone's phone"})

    assert response.status_code == 204
    assert "Set-Cookie" not in response.headers
    rows = db.execute("select kind, session_id from funnel_events").fetchall()
    assert rows == [("visit", None)]


def test_a_visit_to_a_preview_does_not_count(db, client, monkeypatch) -> None:
    monkeypatch.setenv("VERCEL_ENV", "preview")

    assert client.post("/visit").status_code == 204
    assert db.execute("select count(*) from funnel_events").fetchone() == (0,)


def test_a_visit_is_fine_without_the_record(client, monkeypatch, caplog) -> None:
    monkeypatch.setenv("VERCEL_ENV", "production")
    monkeypatch.setenv("DATABASE_URL", NO_DATABASE)

    assert client.post("/visit").status_code == 204
    assert "hunter2" not in caplog.text


def save_spend(at: datetime, factory: str, livekit: str) -> None:
    record.save_spend(record.Spend(at, Decimal(factory), Decimal(livekit)))


def test_the_ledger_shows_the_last_figures_and_each_days_running_total(
    db, client
) -> None:
    save_spend(datetime(2026, 12, 21, 23, 59, tzinfo=timezone.utc), "900.10", "1.05")
    save_spend(datetime(2026, 12, 22, 8, tzinfo=timezone.utc), "1000", "2")
    save_spend(datetime(2026, 12, 22, 9, 5, tzinfo=timezone.utc), "1234.5", "3.25")

    page = client.get("/ledger").text

    assert scoreboard(page) == {
        "AI factory's model use, at API prices": "$1,234.50",
        "LiveKit (estimate)": "$3.25",
        "Total, including the estimate": "$1,237.75",
    }
    assert "Last updated 22 December 2026, 09:05 UTC" in page
    assert re.findall(r"<td>(.*?)</td>", page) == [
        *("22 December 2026", "$1,234.50", "$3.25", "$1,237.75"),
        *("21 December 2026", "$900.10", "$1.05", "$901.15"),
    ]


@pytest.mark.parametrize(("minutes", "old"), [(175, False), (185, True)])
def test_the_ledger_says_when_its_figures_are_old(db, client, minutes, old) -> None:
    save_spend(datetime.now(timezone.utc) - timedelta(minutes=minutes), "10", "2")

    page = client.get("/ledger").text

    assert ("These figures are old." in page) == old
    assert "$12.00" in page


def test_a_ledger_without_figures_shows_no_amount(
    db, client, monkeypatch, caplog
) -> None:
    empty = client.get("/ledger")
    monkeypatch.setenv("DATABASE_URL", NO_DATABASE)
    unreachable = client.get("/ledger")

    assert "No figures have been published yet." in empty.text
    assert "The figures can't be read right now." in unreachable.text
    for response in (empty, unreachable):
        assert response.status_code == 200
        assert "$" not in response.text
    assert "hunter2" not in caplog.text


def test_the_home_page_links_to_the_ledger(db, github, client) -> None:
    assert 'href="/ledger"' in client.get("/").text
