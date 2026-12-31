import functools
import json
import re
import shutil
import subprocess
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


DEPLOYED = {"Vercel": "SUCCESS"}
SUBMITTED = DEPLOYED | {"IndexNow": "SUCCESS"}
WITH_ONE_POINT = (
    "from dataclasses import replace\n"
    f"ANSWERS[{SLUG!r}] = replace(ANSWERS[{SLUG!r}], points=ANSWERS[{SLUG!r}].points[:1])"
)


@pytest.fixture(autouse=True)
def nothing_real(monkeypatch):
    """No test here can reach IndexNow or GitHub, even one that forgets the fake."""
    monkeypatch.setattr(indexnow, "ENDPOINT", "http://127.0.0.1:1/")
    monkeypatch.setattr(indexnow, "GITHUB", "http://127.0.0.1:1")
    monkeypatch.setenv("GITHUB_REPOSITORY", "someone/site")
    monkeypatch.setenv("GITHUB_TOKEN", "a-token")


class FakeEngine:
    """IndexNow and GitHub.

    IndexNow keeps each request, and answers with `status`, or never when that is None.
    GitHub has main's commits, newest first, each with its statuses.
    """

    def __init__(self) -> None:
        self.status: int | None = 200
        self.requests: list[tuple[dict, dict]] = []
        self.closing = threading.Event()
        self.commits: dict[str, dict[str, str]] = {"new": DEPLOYED, "old": DEPLOYED}
        self.version = "new"
        # A line that each older version has at the end of answers.py.
        self.older: dict[str, str] = {}
        self.unreadable: dict | None = None
        self.refuses_marks = False

    def github(self, path: str, body: dict) -> tuple[int, dict]:
        if path == "/graphql":
            assert body["variables"] == {"owner": "someone", "name": "site"}
            return 200, self.unreadable or self.history()
        repository, commit = path.split("/statuses/")
        assert repository == "/repos/someone/site"
        if self.refuses_marks:
            return 403, {}
        mark = {body["context"]: body["state"].upper()}
        self.commits[commit] = self.commits[commit] | mark
        return 201, {}

    def history(self) -> dict:
        nodes = []
        for commit, statuses in self.commits.items():
            contexts = [{"context": c, "state": s} for c, s in statuses.items()]
            status = {"contexts": contexts} if contexts else None
            nodes.append({"oid": commit, "status": status})
        main = {"target": {"history": {"nodes": nodes}}}
        return {"data": {"repository": {"defaultBranchRef": main}}}

    def marked(self) -> set[str]:
        return {commit for commit, has in self.commits.items() if "IndexNow" in has}

    def checkout(self, commit: str, folder) -> None:
        """Copy the site as this older version."""
        if commit not in self.older:
            raise subprocess.CalledProcessError(128, "git worktree add")
        for name in ("site", "src"):
            shutil.copytree(
                ROOT / name,
                folder / name,
                ignore=shutil.ignore_patterns("__pycache__", "static", "recordings"),
            )
        (folder / "knowledge").mkdir()
        shutil.copy(site.COVERAGE, folder / "knowledge")
        with (folder / "src/hotline/answers.py").open("a", encoding="utf-8") as file:
            file.write(f"\n{self.older[commit]}\n")


@pytest.fixture
def engine(monkeypatch, render_once):
    fake = FakeEngine()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            answer = {}
            if self.path == "/indexnow":
                fake.requests.append((dict(self.headers), body))
                if fake.status is None:
                    fake.closing.wait(10)
                    return
                status = fake.status
            else:
                assert self.headers["Authorization"] == "Bearer a-token"
                status, answer = fake.github(self.path, body)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode())

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(indexnow, "ENDPOINT", f"{address}/indexnow")
    monkeypatch.setattr(indexnow, "GITHUB", address)
    monkeypatch.setattr(indexnow, "this_version", lambda: fake.version)
    monkeypatch.setattr(indexnow, "checkout", fake.checkout)
    monkeypatch.setattr(indexnow, "render", render_once)
    yield fake
    fake.closing.set()
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def render_once():
    """The real rendering, once for each folder: each takes a new process."""
    kept = functools.cache(indexnow.render)
    return lambda folder, paths: kept(folder, tuple(paths))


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


def test_every_page_is_submitted_when_no_version_was(engine) -> None:
    indexnow.main(["--send"])

    [(headers, body)] = engine.requests
    assert headers["Content-Type"] == "application/json; charset=utf-8"
    assert body["host"] == "ai-coding-hotline.vercel.app"
    assert body["key"] == site.INDEXNOW_KEY
    # So not /bought, /ledger or /videos, and nothing with a label.
    assert sent(engine) == EVERY_ADDRESS
    assert engine.marked() == {"new"}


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
    assert engine.marked() == set()


def test_a_submission_that_gets_no_answer_fails(engine, monkeypatch) -> None:
    engine.status = None
    monkeypatch.setattr(indexnow, "TIMEOUT_SECONDS", 0.5)

    with pytest.raises(SystemExit, match="failed: TimeoutError"):
        indexnow.main(["--send"])

    assert engine.marked() == set()


def test_a_deploy_that_changes_no_page_submits_nothing(engine, capsys) -> None:
    engine.commits["old"] = SUBMITTED
    engine.older["old"] = ""

    indexnow.main(["--send"])

    assert engine.requests == []
    assert "No page changed" in capsys.readouterr().out
    # Or the last submitted version would one day be too far back to find.
    assert engine.marked() == {"new", "old"}


def test_a_changed_answer_is_submitted_alone(engine) -> None:
    engine.commits["old"] = SUBMITTED
    engine.older["old"] = WITH_ONE_POINT

    indexnow.main(["--send"])

    assert sent(engine) == {f"{site.SITE}/answers/{SLUG}"}


def test_a_new_answer_is_submitted_with_the_home_page_that_links_to_it(engine) -> None:
    engine.commits["old"] = SUBMITTED
    engine.older["old"] = f"del ANSWERS[{SLUG!r}]"

    indexnow.main(["--send"])

    assert sent(engine) == {f"{site.SITE}/", f"{site.SITE}/answers/{SLUG}"}


def test_a_failed_submission_is_sent_again_on_a_deploy_that_changes_no_page(
    engine,
) -> None:
    engine.commits["old"] = SUBMITTED
    engine.older = {"old": WITH_ONE_POINT, "new": ""}
    engine.status = 429
    with pytest.raises(SystemExit):
        indexnow.main(["--send"])
    engine.requests.clear()

    engine.status = 200
    engine.commits = {"newer": DEPLOYED, **engine.commits}
    engine.version = "newer"
    indexnow.main(["--send"])

    assert sent(engine) == {f"{site.SITE}/answers/{SLUG}"}
    assert engine.marked() == {"newer", "old"}


def test_an_older_deploy_that_finishes_late_does_nothing(engine) -> None:
    engine.commits["new"] = SUBMITTED
    engine.version = "old"

    indexnow.main(["--send"])

    assert engine.requests == []
    assert engine.marked() == {"new"}


def test_the_newest_submitted_version_counts_not_the_last_one_marked(engine) -> None:
    """As after two runs at once, when the older version is marked last."""
    engine.commits = {"new": DEPLOYED, "old": SUBMITTED, "older": DEPLOYED}
    engine.older = {"old": "", "older": WITH_ONE_POINT}
    indexnow.mark("older")

    indexnow.main(["--send"])

    assert engine.requests == []


def test_a_version_that_is_not_on_main_submits_nothing(engine, capsys) -> None:
    engine.version = "a-branch"

    indexnow.main(["--send"])

    assert engine.requests == []
    assert engine.marked() == set()
    assert "isn't a recent version of main" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["GITHUB_REPOSITORY", "GITHUB_TOKEN"])
def test_a_local_run_submits_nothing(engine, monkeypatch, name) -> None:
    monkeypatch.delenv(name)

    with pytest.raises(SystemExit, match="Nothing was submitted"):
        indexnow.main(["--send"])

    assert engine.requests == []


@pytest.mark.parametrize(
    "answer",
    [
        {"data": {"repository": None}},
        {"errors": [{"message": "slow"}], **FakeEngine().history()},
    ],
)
def test_an_unreadable_history_is_not_taken_for_no_submission(engine, answer) -> None:
    engine.unreadable = answer

    with pytest.raises(SystemExit, match="Nothing was submitted: GitHub"):
        indexnow.main(["--send"])

    assert engine.requests == []


def test_a_submission_that_cannot_be_recorded_fails(engine) -> None:
    engine.refuses_marks = True

    with pytest.raises(SystemExit, match="could not be recorded"):
        indexnow.main(["--send"])

    assert len(engine.requests) == 1


def test_a_run_started_by_hand_submits_unchanged_pages_too(engine) -> None:
    engine.commits["new"] = SUBMITTED

    indexnow.main(["--send", "--every-page"])

    assert sent(engine) == EVERY_ADDRESS


def test_a_run_started_by_hand_before_the_deploy_submits_nothing(engine) -> None:
    engine.commits["new"] = {}

    with pytest.raises(SystemExit, match="isn't live yet"):
        indexnow.main(["--send", "--every-page"])

    assert engine.requests == []


def test_what_changes_without_a_deploy_is_not_a_changed_page(db, render_once) -> None:
    """The database is there to be read, and the clock is not at the fixed time."""
    page = render_once(ROOT, ["/"])["/"]

    assert "Updated 1 January 2027, 00:00 UTC" in page
    assert page.count("Unavailable right now") == 4


@pytest.mark.parametrize("older", [{}, {"old": "raise ValueError"}])
def test_every_page_is_submitted_when_the_last_version_cannot_be_rendered(
    engine, older
) -> None:
    engine.commits["old"] = SUBMITTED
    engine.older = older

    indexnow.main(["--send"])

    assert sent(engine) == EVERY_ADDRESS


def test_a_version_that_cannot_be_rendered_submits_nothing(engine, monkeypatch) -> None:
    def broken(*_):
        raise subprocess.CalledProcessError(1, "render_pages.py")

    monkeypatch.setattr(indexnow, "render", broken)

    with pytest.raises(SystemExit, match="could not be rendered"):
        indexnow.main(["--send"])

    assert engine.requests == []
    assert engine.marked() == set()


def test_a_page_that_no_longer_loads_submits_nothing(engine, monkeypatch) -> None:
    monkeypatch.setattr(
        indexnow, "render", lambda _, paths: dict.fromkeys(paths, "page") | {"/": None}
    )

    with pytest.raises(SystemExit, match="Nothing was submitted: / did not load"):
        indexnow.main(["--send"])

    assert engine.requests == []
    assert engine.marked() == set()
