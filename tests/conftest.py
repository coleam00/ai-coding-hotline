import io
import json
import re
import threading
import urllib.error
from urllib.parse import parse_qs, urlsplit

import pixeltable_pgserver
import psycopg
import pytest

from hotline import changes, record


def turns(text: str) -> list[tuple[str, str]]:
    """Who says which words of a search result: a (name, words) for each name in it."""
    before, *parts = re.split(r"\[([^\]]+):\] ", text)
    assert before == "", "words before the first name"
    return [
        (who, words.strip()) for who, words in zip(parts[::2], parts[1::2], strict=True)
    ]


@pytest.fixture(scope="session")
def postgres(tmp_path_factory):
    """A real Postgres of our own. No test needs a live database."""
    server = pixeltable_pgserver.get_server(
        tmp_path_factory.mktemp("postgres"), cleanup_mode="stop", start=False
    )
    # The package makes every server of this user wait for one lock file to start or stop, so test runs
    # in other checkouts would queue. Only this run uses this data folder, so a lock of its own is enough.
    # It is private to the package: fail here if an update renames it, or the queue would quietly return.
    assert hasattr(server, "_lock")
    server._lock = threading.Lock()
    server.start()
    yield server.get_uri()
    server.cleanup()


@pytest.fixture
def db(postgres, monkeypatch):
    """The shared record, set up and empty, with DATABASE_URL pointing at it."""
    monkeypatch.setenv("DATABASE_URL", postgres)
    record.apply_schema()
    with psycopg.connect(postgres, autocommit=True) as conn:
        conn.execute(
            "truncate callers, calls, answer_sources, funnel_events, browser_starts, "
            "purchases, code_attempts, spend_snapshots, transcription_payments"
        )
        yield conn


class FakeGitHub:
    """Answers for GitHub, in pages like the real one. A path in `broken` fails."""

    def __init__(self) -> None:
        self.pulls: list[dict] = []
        self.labelled: list[dict] = []
        self.comments: list[dict] = []
        self.broken: str | None = None

    def merge(
        self, number: int, title: str = "A change", body: str | None = ""
    ) -> None:
        self.pulls.append(
            {
                "number": number,
                "title": title,
                "body": body,
                "merged_at": f"2026-12-22T00:{number // 60:02}:{number % 60:02}Z",
            }
        )

    def urlopen(self, request, timeout):
        url = urlsplit(request.full_url)
        query = parse_qs(url.query)
        if self.broken and self.broken in request.full_url:
            raise urllib.error.URLError("unreachable")
        items = {
            "pulls": self.pulls,
            "issues": self.labelled,
            "issues/comments": self.comments,
        }[url.path.removeprefix(f"/repos/{changes.REPO}/")]
        size, page = int(query["per_page"][0]), int(query["page"][0])
        return io.BytesIO(json.dumps(items[(page - 1) * size : page * size]).encode())


@pytest.fixture
def github(monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setattr(changes.urllib.request, "urlopen", fake.urlopen)
    return fake
