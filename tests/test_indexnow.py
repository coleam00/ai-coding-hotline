import functools
import json
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import app as site
import indexnow
import pytest

from hotline.answers import ANSWERS

ROOT = indexnow.HERE.parent
SLUG = next(iter(ANSWERS))
EVERY_ADDRESS = {
    f"https://ai-coding-hotline.vercel.app{path}"
    for path in ("/", "/talk", "/pricing", *(f"/answers/{slug}" for slug in ANSWERS))
}


@pytest.fixture(autouse=True)
def nothing_real(monkeypatch):
    """No test here can reach IndexNow, even one that forgets the fake."""
    monkeypatch.setattr(indexnow, "ENDPOINT", "http://127.0.0.1:1/")


class FakeIndexNow:
    """Keeps each request, and answers with `status`, or never when that is None."""

    def __init__(self) -> None:
        self.status: int | None = 200
        self.requests: list[tuple[dict, dict]] = []
        self.closing = threading.Event()


@pytest.fixture
def engine(monkeypatch):
    fake = FakeIndexNow()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            fake.requests.append((dict(self.headers), json.loads(body)))
            if fake.status is None:
                fake.closing.wait(10)
                return
            self.send_response(fake.status)
            self.end_headers()

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}/indexnow"
    monkeypatch.setattr(indexnow, "ENDPOINT", address)
    yield fake
    fake.closing.set()
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def render_once():
    """The real rendering, once for each folder: each takes a new process."""
    kept = functools.cache(indexnow.render)
    return lambda folder, paths: kept(folder, tuple(paths))


@pytest.fixture
def older(tmp_path, monkeypatch, render_once):
    """Return a function that copies the site as an older version, with a line added to answers.py."""
    monkeypatch.setattr(indexnow, "render", render_once)

    def copy(line: str = ""):
        for folder in ("site", "src"):
            shutil.copytree(
                ROOT / folder,
                tmp_path / folder,
                ignore=shutil.ignore_patterns("__pycache__", "static", "recordings"),
            )
        (tmp_path / "knowledge").mkdir()
        shutil.copy(site.COVERAGE, tmp_path / "knowledge")
        with (tmp_path / "src/hotline/answers.py").open("a", encoding="utf-8") as file:
            file.write(f"\n{line}\n")
        return str(tmp_path)

    return copy


def sent(engine) -> set[str]:
    [(_, body)] = engine.requests
    assert len(body["urlList"]) == len(set(body["urlList"]))
    return set(body["urlList"])


def test_the_key_file_holds_exactly_the_key() -> None:
    response = site.app.test_client().get(f"/{site.INDEXNOW_KEY}.txt")

    assert response.status_code == 200
    assert response.mimetype == "text/plain"
    assert response.text == site.INDEXNOW_KEY
    # What IndexNow accepts as a key.
    assert re.fullmatch(r"[A-Za-z0-9-]{8,128}", site.INDEXNOW_KEY)


def test_every_page_that_stays_the_same_between_deploys_is_submitted(engine) -> None:
    indexnow.main(["--send"])

    [(headers, body)] = engine.requests
    assert headers["Content-Type"] == "application/json; charset=utf-8"
    assert body["host"] == "ai-coding-hotline.vercel.app"
    assert body["key"] == site.INDEXNOW_KEY
    # So not /bought, /ledger or /videos, and nothing with a label.
    assert sent(engine) == EVERY_ADDRESS


def test_nothing_is_submitted_without_send(engine, capsys) -> None:
    indexnow.main([])

    assert engine.requests == []
    assert set(capsys.readouterr().out.splitlines()) >= EVERY_ADDRESS


@pytest.mark.parametrize(
    ("status", "says"), [(200, "submitted"), (202, "key is still being checked")]
)
def test_an_accepted_submission_passes(engine, capsys, status, says) -> None:
    engine.status = status

    indexnow.main(["--send"])

    assert says in capsys.readouterr().out


@pytest.mark.parametrize("status", [403, 422, 429])
def test_a_refused_submission_fails(engine, status) -> None:
    engine.status = status

    with pytest.raises(SystemExit, match=f"failed: IndexNow answered {status}"):
        indexnow.main(["--send"])

    assert len(engine.requests) == 1


def test_a_submission_that_gets_no_answer_fails(engine, monkeypatch) -> None:
    engine.status = None
    monkeypatch.setattr(indexnow, "TIMEOUT_SECONDS", 0.5)

    with pytest.raises(SystemExit, match="failed: TimeoutError"):
        indexnow.main(["--send"])


def test_a_deploy_that_changes_no_page_submits_nothing(engine, older, capsys) -> None:
    indexnow.main(["--before", older(), "--send"])

    assert engine.requests == []
    assert "No page changed" in capsys.readouterr().out


def test_a_changed_answer_is_submitted_alone(engine, older) -> None:
    shorter = f"replace(ANSWERS[{SLUG!r}], points=ANSWERS[{SLUG!r}].points[:1])"
    before = older(f"from dataclasses import replace\nANSWERS[{SLUG!r}] = {shorter}")

    indexnow.main(["--before", before, "--send"])

    assert sent(engine) == {f"{site.SITE}/answers/{SLUG}"}


def test_a_new_answer_is_submitted_with_the_home_page_that_links_to_it(
    engine, older
) -> None:
    indexnow.main(["--before", older(f"del ANSWERS[{SLUG!r}]"), "--send"])

    assert sent(engine) == {f"{site.SITE}/", f"{site.SITE}/answers/{SLUG}"}


def test_what_changes_without_a_deploy_is_not_a_changed_page(db, render_once) -> None:
    """The database is there to be read, and the clock is not at the fixed time."""
    page = render_once(ROOT, ["/"])["/"]

    assert "Updated 1 January 2027, 00:00 UTC" in page
    assert page.count("Unavailable right now") == 4


def test_a_version_that_cannot_be_rendered_submits_nothing(engine, tmp_path) -> None:
    with pytest.raises(SystemExit, match="could not be rendered"):
        indexnow.main(["--before", str(tmp_path), "--send"])

    assert engine.requests == []


def test_a_page_that_no_longer_loads_submits_nothing(engine, monkeypatch) -> None:
    monkeypatch.setattr(
        indexnow, "render", lambda _, paths: dict.fromkeys(paths, "page") | {"/": None}
    )

    with pytest.raises(SystemExit, match="Nothing was submitted: / did not load"):
        indexnow.main(["--before", "older", "--send"])

    assert engine.requests == []
