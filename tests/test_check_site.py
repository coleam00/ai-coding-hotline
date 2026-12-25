import threading
from types import SimpleNamespace

import app as site
import pytest
from werkzeug.serving import make_server
from werkzeug.wrappers import Response

from hotline import check_site, record
from hotline.views import VIEWS

NO_DATABASE = "postgresql://u:hunter2@127.0.0.1:1/db"
SEND = "if (!navigator.webdriver) navigator.sendBeacon("


@pytest.fixture(autouse=True)
def production(monkeypatch):
    """Counting is on, so a view that slips out of a check would add a row."""
    monkeypatch.setenv("VERCEL_ENV", "production")
    site.views_can_be_saved.cache_clear()
    yield
    # The next test's minute can be the same one.
    site.views_can_be_saved.cache_clear()


@pytest.fixture
def client():
    return site.app.test_client()


@pytest.fixture
def serve():
    """Serves the site over HTTP, with one piece of text on one page replaced."""
    servers = []

    def start(path: str = "", old: str = "", new: str = "") -> str:
        def changed(environ, start_response):
            response = Response.from_app(site.app, environ)
            if environ["PATH_INFO"] == path:
                text = response.get_data(as_text=True)
                assert text.count(old) == 1
                response.set_data(text.replace(old, new))
            return response(environ, start_response)

        server = make_server("127.0.0.1", 0, changed, threaded=True)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def rows(db) -> list[tuple]:
    return db.execute("select * from funnel_events order by id").fetchall()


def test_a_working_site_can_save_every_view_and_keeps_none(db, client) -> None:
    record.save_event("visit", "github")
    record.save_event("checkout")
    before = rows(db)

    response = client.get("/counting")

    assert (response.status_code, response.text) == (200, "ok")
    assert rows(db) == before
    assert len(before) == 2


def without_kind(kind: str) -> str:
    others = ", ".join(f"'{view.kind}'" for view in VIEWS if view.kind != kind)
    return f"""
        alter table funnel_events drop constraint funnel_events_kind_check;
        alter table funnel_events add constraint funnel_events_kind_check
            check (kind in ({others}))
    """


@pytest.mark.parametrize(
    "break_it",
    [
        "alter table funnel_events drop column came_from",
        *(without_kind(view.kind) for view in VIEWS),
    ],
    ids=["no came_from", *(f"no {view.kind}" for view in VIEWS)],
)
def test_a_database_that_refuses_a_view_is_a_failure(db, client, break_it) -> None:
    try:
        db.execute(break_it)

        response = client.get("/counting")

        assert (response.status_code, response.text) == (503, "failed")
        assert rows(db) == []
    finally:
        # Every test shares this database.
        record.apply_schema()


def test_an_unreachable_database_is_a_failure_without_details(
    client, monkeypatch, caplog
) -> None:
    monkeypatch.setenv("DATABASE_URL", NO_DATABASE)

    response = client.get("/counting")

    assert (response.status_code, response.text) == (503, "failed")
    assert "OperationalError" in caplog.text
    assert "hunter2" not in caplog.text


@pytest.mark.parametrize("environment", ["preview", None])
def test_only_production_tries_the_database(client, monkeypatch, environment) -> None:
    if environment:
        monkeypatch.setenv("VERCEL_ENV", environment)
    else:
        monkeypatch.delenv("VERCEL_ENV")
    monkeypatch.setattr(record, "try_events", lambda _: pytest.fail("tried"))

    assert client.get("/counting").status_code == 503


@pytest.mark.parametrize("works", [True, False])
def test_the_database_is_tried_once_a_minute_however_often_it_is_asked(
    db, client, monkeypatch, works
) -> None:
    if not works:
        monkeypatch.setenv("DATABASE_URL", NO_DATABASE)
    tries = []
    try_events = record.try_events
    monkeypatch.setattr(
        record, "try_events", lambda events: (tries.append(events), try_events(events))
    )
    clock = SimpleNamespace(time=lambda: 60)
    monkeypatch.setattr(site, "time", clock)

    answers = {client.get(f"/counting?{n}").status_code for n in range(3)}

    assert answers == {200 if works else 503}
    assert len(tries) == 1

    clock.time = lambda: 120
    client.get("/counting")
    assert len(tries) == 2


def test_the_command_passes_on_a_working_site_and_adds_nothing(
    db, github, serve
) -> None:
    assert check_site.check_pages(serve()) == []
    assert rows(db) == []


@pytest.mark.parametrize(
    ("old", "new", "sent"),
    [
        ("const site =", "throw new Error('broken'); const site =", "it sent []"),
        (f'{SEND}"/visit"', f'{SEND}"/visits"', "it sent [['/visits', 'unknown']]"),
        (
            SEND,
            f'navigator.sendBeacon("/visit", "unknown"); {SEND}',
            "it sent [['/visit', 'unknown'], ['/visit', 'unknown']]",
        ),
        (SEND, f'fetch("/visit", {{ method: "POST" }}); {SEND}', "'POST http://"),
    ],
    ids=["script throws", "wrong address", "sent twice", "sent another way"],
)
def test_a_page_that_sends_the_wrong_thing_is_named(
    db, github, serve, old, new, sent
) -> None:
    [problem] = check_site.check_pages(serve("/", old, new))

    assert problem.startswith("/ should send only [['/visit', 'unknown']]")
    assert sent in problem
    assert rows(db) == []


def test_the_command_believes_only_a_success(db, serve, monkeypatch) -> None:
    address = serve()
    assert check_site.check_counting(address) == []
    [missing] = check_site.check_counting(address + "/nothing-here")
    assert "404" in missing

    site.views_can_be_saved.cache_clear()
    monkeypatch.setenv("DATABASE_URL", NO_DATABASE)
    [refused] = check_site.check_counting(address)
    assert "503" in refused


def test_the_command_runs_both_parts_and_reports_every_failure(monkeypatch) -> None:
    monkeypatch.setattr(check_site, "SITE", "http://127.0.0.1:1")

    with pytest.raises(SystemExit) as failure:
        check_site.main()

    message = str(failure.value.code)
    assert "/counting can't be reached" in message
    for view in VIEWS:
        assert f"{view.page} couldn't be checked" in message
