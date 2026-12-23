import re
from datetime import timedelta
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
