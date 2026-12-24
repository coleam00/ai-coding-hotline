import html
import json
import re
from urllib.parse import urlsplit
from xml.etree import ElementTree

import app as site
import pytest

import videos
from hotline.answers import ANSWERS

# Pages without an argument that search engines are not told about.
UNLISTED = {"/bought", "/robots.txt", "/sitemap.xml"}

EACH_ANSWER = pytest.mark.parametrize("answer", ANSWERS.values(), ids=ANSWERS)


@pytest.fixture
def client():
    return site.app.test_client()


def listed(client) -> list[str]:
    """The addresses in the sitemap."""
    response = client.get("/sitemap.xml")
    assert response.status_code == 200
    assert response.mimetype == "application/xml"
    names = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locations = ElementTree.fromstring(response.data).findall("s:url/s:loc", names)
    return [location.text for location in locations]


@EACH_ANSWER
def test_every_cited_moment_is_in_a_video_juno_knows(answer) -> None:
    for point in answer.points:
        path = videos.KNOWLEDGE / "videos" / f"{point.source.video_id}.json"
        video = json.loads(path.read_text(encoding="utf-8"))
        assert point.source.title == video["title"]
        assert 0 <= point.source.start_seconds < video["duration"]


@EACH_ANSWER
def test_an_answer_page_shows_its_answer_its_moments_and_how_to_ask(
    client, answer
) -> None:
    response = client.get(f"/answers/{answer.slug}")
    page = html.unescape(response.text)

    assert response.status_code == 200
    assert f"<h1>{answer.question}</h1>" in page
    assert answer.short in page
    assert "Cole did not write it." in page
    for point in answer.points:
        source = point.source
        link = f'<a href="{source.url}">{source.title}</a>, at {source.clock}'
        # Right after its own point, or a reader can't tell what it supports.
        assert re.search(
            rf"<h2>{re.escape(point.heading)}</h2>\s*<p>{re.escape(point.text)}</p>"
            rf"\s*<p[^>]*>From {re.escape(link)}</p>",
            page,
        )
    calls = re.search(r'<div class="cta">(.*?)</div>', page, re.DOTALL)[1]
    assert 'href="/talk"' in calls
    assert 'href="tel:+12402127076"' in calls
    assert "Calls are recorded and handled by an AI." in calls


def test_each_answer_has_its_own_title_and_description(client) -> None:
    pages = [client.get(f"/answers/{slug}").text for slug in ANSWERS]

    for tag in (r"<title>(.+?)</title>", r'<meta name="description" content="(.+?)">'):
        assert len({re.search(tag, page)[1] for page in pages}) == len(ANSWERS)


def test_an_unknown_answer_is_not_found(client) -> None:
    assert client.get("/answers/something-else").status_code == 404


def test_the_home_page_links_to_every_answer(db, github, client) -> None:
    page = html.unescape(client.get("/").text)

    for answer in ANSWERS.values():
        link = f'<a href="/answers/{answer.slug}">{answer.question}</a>'
        assert f"<li>{link}</li>" in page


def test_the_sitemap_lists_every_public_page(client) -> None:
    pages = {
        rule.rule
        for rule in site.app.url_map.iter_rules()
        if "GET" in rule.methods and not rule.arguments
    }
    answers = {f"/answers/{slug}" for slug in ANSWERS}

    addresses = listed(client)

    assert len(addresses) == len(set(addresses))
    assert set(addresses) == {site.SITE + path for path in (pages - UNLISTED) | answers}


def test_the_sitemap_names_the_public_site_wherever_it_is_read(client) -> None:
    preview = client.get("/sitemap.xml", headers={"X-Forwarded-Host": "preview.test"})

    assert "preview.test" not in preview.text


def test_robots_txt_leads_to_the_sitemap(client) -> None:
    response = client.get("/robots.txt")

    assert response.status_code == 200
    assert response.mimetype == "text/plain"
    [sitemap] = re.findall(r"^Sitemap: (.*)$", response.text, re.MULTILINE)
    assert sitemap.startswith(site.SITE)
    assert client.get(urlsplit(sitemap).path).status_code == 200
