import html
import json
import logging
import re
import struct
import subprocess
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from urllib.parse import urlsplit

import app as site
import pytest
from livekit import api

import videos
from hotline import AGENT_NAME, allowance, record
from hotline.callers import Caller
from hotline.sources import Source, used_in

ANN = Caller("phone:ann-hash", "phone", "phone")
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


def test_the_page_says_how_many_videos_juno_answers_from(db, github, client) -> None:
    coverage = json.loads(site.COVERAGE.read_text(encoding="utf-8"))

    page = client.get("/").text

    assert f"({coverage['indexed']} of {coverage['eligible']} so far)" in page
    assert "general knowledge" not in page


def test_the_page_loads_without_the_video_count(
    db, github, client, monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(site, "COVERAGE", tmp_path / "missing.json")

    response = client.get("/")

    assert response.status_code == 200
    assert "tel:+12402127076" in response.text
    assert "Juno answers from" in response.text
    assert "so far" not in response.text


def test_nothing_else_in_the_record_reaches_the_page(db, github, client) -> None:
    save_calls(1000, 2000)
    call_ids = [str(row[0]) for row in db.execute("select id from calls")]

    page = client.get("/").text

    for private in (ANN.id, "ann-hash", *call_ids, "distinct_callers"):
        assert private not in page


# Stands in for a browser that opens a page: runs the scripts that say where the visitor
# came from, and prints what they send and where the home page's talk link then goes.
BROWSER = """
const { scripts, url, referrer, automated } = JSON.parse(require("fs").readFileSync(0));
const sent = [];
const link = { href: "/talk" };
const page = require("vm").createContext({
  URLSearchParams,
  location: new URL(url),
  document: { referrer, querySelector: () => link },
  navigator: { webdriver: automated, sendBeacon: (...beacon) => sent.push(beacon) },
});
for (const script of scripts) require("vm").runInContext(script, page);
console.log(JSON.stringify({ sent, talk_link: link.href }));
"""


def open_page(text: str, path: str, referrer: str = "", automated=False) -> dict:
    scripts = re.findall(r"<script>(.*?)</script>", text, re.DOTALL)
    visit = {
        "scripts": [script for script in scripts if "cameFrom" in script],
        "url": site.SITE + path,
        "referrer": referrer,
        "automated": automated,
    }
    done = subprocess.run(
        ["node", "-e", BROWSER],
        input=json.dumps(visit),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout)


VIEWS = pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("/visit", "visit"),
        ("/answers/view", "answer_page_view"),
        ("/talk/view", "talk_page_view"),
        ("/talk/video-open", "talk_video_open"),
    ],
)


@VIEWS
def test_a_view_is_recorded_without_personal_data(
    db, client, monkeypatch, path, kind
) -> None:
    monkeypatch.setenv("VERCEL_ENV", "production")

    response = client.post(path, headers={"User-Agent": "someone's phone"})

    assert response.status_code == 204
    assert "Set-Cookie" not in response.headers
    rows = db.execute("select kind, session_id, came_from from funnel_events")
    word = "unknown" if kind in ("visit", "talk_page_view") else None
    assert rows.fetchall() == [(kind, None, word)]


@VIEWS
def test_a_view_of_a_preview_does_not_count(
    db, client, monkeypatch, path, kind
) -> None:
    monkeypatch.setenv("VERCEL_ENV", "preview")

    assert client.post(path).status_code == 204
    assert db.execute("select count(*) from funnel_events").fetchone() == (0,)


@VIEWS
def test_a_view_is_fine_without_the_record(
    client, monkeypatch, caplog, path, kind
) -> None:
    monkeypatch.setenv("VERCEL_ENV", "production")
    monkeypatch.setenv("DATABASE_URL", NO_DATABASE)

    assert client.post(path).status_code == 204
    assert "hunter2" not in caplog.text


@pytest.mark.parametrize(
    ("page", "path"),
    [
        ("/", "/visit"),
        ("/answers/plan-a-feature", "/answers/view"),
        ("/talk", "/talk/view"),
        ("/pricing", "/paywall-view"),
    ],
)
def test_a_page_sends_one_view_unless_the_browser_is_automated(
    db, github, client, page, path
) -> None:
    text = client.get(page).text

    assert text.count("sendBeacon") == 1
    assert open_page(text, page)["sent"] == [[path, "unknown"]]
    assert open_page(text, page, automated=True)["sent"] == []


@pytest.mark.parametrize(
    ("query", "referrer", "word"),
    [
        ("?from=youtube", "", "youtube"),
        ("?from=github", "https://www.youtube.com/", "github"),
        ("?from=<b>made up</b>", "", "other"),
        ("?from=", "", "unknown"),
        ("", "", "unknown"),
        ("", f"{site.SITE}/pricing", "unknown"),
        ("", "https://www.youtube.com/", "youtube"),
        ("", "android-app://com.google.android.youtube/", "youtube"),
        ("", "https://github.com/coleam00", "github"),
        ("", "https://www.google.co.uk/search?q=a+secret", "search"),
        ("", "https://duckduckgo.com/", "search"),
        ("", "https://mail.google.com/", "other"),
        ("", "https://notgithub.com/", "other"),
    ],
)
def test_where_a_visitor_came_from_is_kept_as_one_word_up_to_the_talk_page(
    db, github, client, monkeypatch, query, referrer, word
) -> None:
    monkeypatch.setenv("VERCEL_ENV", "production")

    home = open_page(client.get("/").text, f"/{query}", referrer)
    talk = open_page(client.get("/talk").text, home["talk_link"], f"{site.SITE}/")

    assert "secret" not in str(home)
    for path, body in home["sent"] + talk["sent"]:
        assert client.post(path, data=body).status_code == 204
    rows = db.execute("select kind, came_from from funnel_events order by id")
    assert rows.fetchall() == [("visit", word), ("talk_page_view", word)]


@pytest.mark.parametrize("page", ["/", "/talk", "/pricing"])
def test_a_shared_link_has_a_preview(db, github, client, page) -> None:
    text = client.get(page).text
    tags = dict(
        re.findall(
            r'<meta (?:property|name)="((?:og|twitter):.*?)" content="(.*?)">', text
        )
    )

    assert tags["og:title"] == re.search(r"<title>(.+?)</title>", text)[1]
    description = re.search(r'<meta name="description" content="(.+?)">', text)[1]
    assert tags["og:description"] == description
    assert tags["twitter:card"] == "summary_large_image"
    # Some sites send clicks to this address, which would lose a link's label.
    assert "og:url" not in tags

    assert tags["og:image"].startswith("https://ai-coding-hotline.vercel.app/")
    image = client.get(tags["og:image"].removeprefix(site.SITE))
    assert (image.status_code, image.mimetype) == (200, "image/png")
    size = (int(tags["og:image:width"]), int(tags["og:image:height"]))
    assert struct.unpack(">II", image.data[16:24]) == size


@pytest.mark.parametrize("page", ["/videos", "/ledger"])
def test_other_pages_send_no_view(db, client, page) -> None:
    assert "sendBeacon" not in client.get(page).text


def test_a_slow_call_library_does_not_hold_up_the_view(client) -> None:
    page = client.get("/talk").text

    assert page.index("sendBeacon") < page.index("https://cdn.jsdelivr.net")


KEY = "test-key"
SECRET = "test-secret-" + "x" * 32
ADDRESS = "203.0.113.7"


@pytest.fixture
def livekit(monkeypatch):
    """The settings the site needs to start calls. Nothing connects with them."""
    monkeypatch.setenv("LIVEKIT_URL", "wss://hotline.example")
    monkeypatch.setenv("LIVEKIT_API_KEY", KEY)
    monkeypatch.setenv("LIVEKIT_API_SECRET", SECRET)
    monkeypatch.setenv("VERCEL_ENV", "production")


def start(client, browser_id=None, address=ADDRESS):
    return client.post(
        "/talk/start",
        json={"browser_id": browser_id or str(uuid.uuid4())},
        headers={"X-Vercel-Forwarded-For": address},
    )


def test_the_talk_page_says_what_answers_before_a_call(client, livekit) -> None:
    page = client.get("/talk").text

    assert "Calls are recorded and handled by an AI." in page
    assert "tel:+12402127076" in page
    assert SECRET not in page
    assert KEY not in page


def test_the_sample_answer_is_true_to_the_video_it_links_to(db, github, client) -> None:
    page = client.get("/").text
    words = re.search(r'<blockquote id="sample-answer">(.*?)</blockquote>', page)[1]
    path = videos.KNOWLEDGE / "videos" / f"{site.SAMPLE.video_id}.json"
    video = json.loads(path.read_text(encoding="utf-8"))
    passages = [
        {
            "video_id": video["id"],
            "title": video["title"],
            "moment": videos.spoken_moment(start),
            "start_seconds": int(start),
        }
        for start, _ in videos.passages(video["lines"])
    ]

    [named] = used_in(html.unescape(words), passages)

    starts = [passage["start_seconds"] for passage in passages]
    next_start = starts[starts.index(named.start_seconds) + 1]
    assert site.SAMPLE.title == video["title"]
    assert named.start_seconds <= site.SAMPLE.start_seconds < next_start
    assert f'href="{html.escape(site.SAMPLE.url)}"' in page


def test_the_front_page_offers_both_calls_then_a_sample(db, github, client) -> None:
    page = client.get("/").text

    calls = re.search(r'<div class="cta">(.*?)</div>', page, re.DOTALL)[1]
    assert re.findall(r'<a class="call" href="(.*?)"', calls) == [
        "/talk",
        "tel:+12402127076",
    ]
    assert "Calls are recorded and handled by an AI." in calls
    question = re.search(r"The question: <strong>(.*?)</strong>", page)[1]
    assert f'<li><a href="/answers/plan-a-feature">{question}</a></li>' in page
    assert "not a real call" in page


def test_the_readme_opening_says_what_the_site_says(db, github, client) -> None:
    readme = (site.HERE.parent / "README.md").read_text(encoding="utf-8")
    opening, status, _ = readme.partition("\n## Status\n")
    assert status
    words = " ".join(opening.split())
    page = html.unescape(client.get("/").text)

    asked = re.findall(r"^- (.*)$", opening, re.MULTILINE)
    listed = re.search(r"<h2>What to ask</h2>.*?<ul>(.*?)</ul>", page, re.DOTALL)[1]
    items = re.findall(r"<li>(?:<a [^>]*>)?(.*?)(?:</a>)?</li>", listed)
    assert 3 <= len(asked) <= 4
    assert set(asked) <= set(items)

    assert re.search(r"The question: <strong>(.*?)</strong>", page)[1] in words
    quote = " ".join(re.findall(r"^> (.*)$", opening, re.MULTILINE))
    sample = re.search(r'<blockquote id="sample-answer">(.*?)</blockquote>', page)[1]
    assert quote and quote in sample, (
        "The README's opening quotes the home page's sample answer, so change both together."
    )
    assert site.SAMPLE.url in words
    assert site.SAMPLE.clock in words
    assert "not a real call" in words

    assert site.PHONE in words
    assert f"{allowance.DAILY_SECONDS // 60} free minutes a day" in words
    assert "Calls are recorded and handled by an AI." in words

    links = [
        urlsplit(link)
        for link in re.findall(r"\]\((.*?)\)", opening)
        if link.startswith(site.SITE)
    ]
    assert "/talk" in {link.path for link in links}
    assert {link.query for link in links} == {"from=github"}


def test_the_sample_plays_only_when_asked_and_in_parts(db, github, client) -> None:
    player = re.search(r"<audio .*?>", client.get("/").text)[0]
    assert " controls" in player
    assert 'preload="none"' in player
    assert "autoplay" not in player

    # Safari plays nothing from a server that can't send part of a file.
    recording = re.search(r'src="(.*?)"', player)[1]
    response = client.get(recording, headers={"Range": "bytes=0-1"})
    assert response.status_code == 206
    assert response.mimetype == "audio/mpeg"


def test_a_start_gives_the_browser_its_own_call_with_juno_for_a_minute(
    db, client, livekit
) -> None:
    browser_id = str(uuid.uuid4())

    response = start(client, browser_id)
    other = start(client, browser_id)

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert SECRET not in response.text
    assert set(response.json) == {"url", "token"}
    assert response.json["url"] == "wss://hotline.example"

    verifier = api.TokenVerifier(KEY, SECRET)
    claims = verifier.verify(response.json["token"])
    assert claims.attributes == {"hotline.browser_id": browser_id}
    assert browser_id not in claims.identity
    assert claims.video == api.VideoGrants(
        room_join=True,
        room=claims.video.room,
        can_subscribe=True,
        can_publish=True,
        can_publish_sources=["microphone"],
        can_publish_data=False,
        can_update_own_metadata=False,
    )
    assert [agent.agent_name for agent in claims.room_config.agents] == [AGENT_NAME]

    raw = api.access_token.jwt.decode(
        response.json["token"], SECRET, algorithms=["HS256"]
    )
    assert raw["exp"] - raw["nbf"] == 60

    second = verifier.verify(other.json["token"])
    assert second.video.room != claims.video.room
    assert second.identity != claims.identity


def test_only_allowed_starts_are_counted_and_a_script_is_stopped(
    db, client, livekit
) -> None:
    allowed = [start(client) for _ in range(allowance.NETWORK_DAILY_STARTS)]
    refused = start(client)
    elsewhere = start(client, address="203.0.113.8")

    assert {response.status_code for response in allowed} == {200}
    assert refused.status_code == 429
    assert "from your network" in refused.json["message"]
    assert "token" not in refused.json
    assert elsewhere.status_code == 200
    starts = record.read_metrics(site.SINCE)["talk_page_starts"]
    assert starts == allowance.NETWORK_DAILY_STARTS + 1


def test_the_limit_for_everyone_has_its_own_message(
    db, client, livekit, monkeypatch
) -> None:
    monkeypatch.setattr(allowance, "BROWSER_DAILY_STARTS", 0)

    response = start(client)

    assert response.status_code == 429
    assert "today's calls in the browser" in response.json["message"]


def test_a_start_keeps_no_personal_data(db, client, livekit, caplog) -> None:
    browser_id = str(uuid.uuid4())

    with caplog.at_level(logging.DEBUG):
        token = start(client, browser_id).json["token"]

    stored = db.execute(
        "select (select json_agg(s) from browser_starts s)::text"
        " || (select json_agg(e) from funnel_events e)::text"
    ).fetchone()[0]
    assert "talk_page_start" in stored
    for private in (browser_id, ADDRESS, token):
        assert private not in stored + caplog.text


@pytest.mark.parametrize(
    "request_body",
    [
        {"json": {}},
        {"json": []},
        {"json": {"browser_id": None}},
        {"json": {"browser_id": 7}},
        {"json": {"browser_id": "+12025550100"}},
        {"data": "not json", "content_type": "application/json"},
        # What a form on another website could send.
        {
            "data": f'{{"browser_id": "{uuid.UUID(int=1)}"}}',
            "content_type": "text/plain",
        },
    ],
)
def test_a_start_without_a_browser_id_is_refused(db, client, livekit, request_body):
    response = client.post("/talk/start", **request_body)

    assert response.status_code == 400
    assert site.PHONE in response.json["message"]
    assert db.execute("select count(*) from browser_starts").fetchone() == (0,)


@pytest.mark.parametrize(
    "problem",
    ["LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "record"],
)
def test_calls_do_not_start_when_they_cannot_be_counted_or_connected(
    client, livekit, monkeypatch, caplog, problem
) -> None:
    monkeypatch.setenv("DATABASE_URL", NO_DATABASE)
    if problem != "record":
        monkeypatch.delenv(problem)

    response = start(client)

    assert response.status_code == 503
    assert response.json == {"message": site.CANNOT_START}
    assert (f"{problem} not set" in caplog.text) == (problem != "record")
    for private in (SECRET, "hunter2", ADDRESS):
        assert private not in caplog.text


def save_spend(at: datetime, factory: str, livekit: str) -> None:
    record.save_spend(record.Spend(at, Decimal(factory), Decimal(livekit)))


def test_the_ledger_shows_the_last_figures_and_each_days_running_total(
    db, client
) -> None:
    save_spend(datetime(2026, 12, 21, 23, 59, tzinfo=timezone.utc), "900.10", "1.05")
    save_spend(datetime(2026, 12, 22, 8, tzinfo=timezone.utc), "1000", "2")
    save_spend(datetime(2026, 12, 22, 9, 5, tzinfo=timezone.utc), "1234.5", "3.25")
    db.execute(
        "insert into transcription_payments (paid_at, usd) values (%s, 14.94)",
        (datetime(2026, 12, 22, 7, tzinfo=timezone.utc),),
    )

    page = client.get("/ledger").text

    assert scoreboard(page) == {
        "AI factory's model use, at API prices": "$1,234.50",
        "LiveKit (estimate)": "$3.25",
        "Transcribing the videos, money paid": "$14.94",
        "Total, including the estimate": "$1,252.69",
    }
    assert "Last updated 22 December 2026, 09:05 UTC" in page
    assert re.findall(r"<td>(.*?)</td>", page) == [
        *("22 December 2026", "$1,234.50", "$3.25", "$14.94", "$1,252.69"),
        *("21 December 2026", "$900.10", "$1.05", "$0.00", "$901.15"),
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


def test_recent_videos_link_to_their_moments_and_show_nothing_else(db, client) -> None:
    for source in (
        Source("zzz", "Zed", 4623),
        Source("abc", "Agents <script>alert(1)</script>", 725),
    ):
        record.save_call(record.Call(ANN, site.SINCE, sources=[source]))

    cited_at = datetime(2027, 3, 4, 21, 48, tzinfo=timezone.utc)
    db.execute("update answer_sources set cited_at = %s", (cited_at,))

    response = client.get("/videos")
    page = response.text

    rows = re.findall(r'<td><a href="(.*?)">(.*?)</a></td><td>(.*?)</td>', page)
    assert rows == [
        (
            "https://www.youtube.com/watch?v=abc&amp;t=725s",
            "Agents &lt;script&gt;alert(1)&lt;/script&gt;",
            "12:05",
        ),
        ("https://www.youtube.com/watch?v=zzz&amp;t=4623s", "Zed", "1:17:03"),
    ]
    assert response.headers["Vercel-CDN-Cache-Control"] == "s-maxage=60"
    ids = [str(row[0]) for row in db.execute("select id from calls")]
    times = ("2027", "21:48", site.day(cited_at))
    for private in (ANN.id, "ann-hash", *ids, *times):
        assert private not in page


def test_recent_videos_say_when_there_are_none_or_they_cannot_be_read(
    db, client, monkeypatch, caplog
) -> None:
    empty = client.get("/videos")
    monkeypatch.setenv("DATABASE_URL", NO_DATABASE)
    unreachable = client.get("/videos")

    assert "No recent answers from a video yet." in empty.text
    assert "The list can't be read right now." in unreachable.text
    assert empty.status_code == unreachable.status_code == 200
    assert "hunter2" not in caplog.text


def test_the_front_and_talk_pages_lead_to_the_recent_videos(db, github, client) -> None:
    assert 'href="/videos"' in client.get("/").text
    # In a new tab, because leaving the talk page ends a call.
    assert 'href="/videos" target="_blank"' in client.get("/talk").text
