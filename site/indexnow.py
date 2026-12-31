"""Tells search engines about the site's pages: `python site/indexnow.py --send`.

It uses IndexNow (https://www.indexnow.org/documentation), which passes one submission on
to every search engine that takes part. .github/workflows/indexnow.yml runs it after each
production deploy. Without --send it only lists the pages.

An `IndexNow` status on a commit of main means that every page of that version has been
submitted. Each run compares its own version with the newest commit that has one, and
marks its own once nothing is left to submit. So a submission that failed is part of the
next one, and a run that finishes late can't undo a newer one.
"""

import argparse
import http.client
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from app import INDEXNOW_KEY, LIVE_PAGES, SITE, app, public_paths

HERE = Path(__file__).resolve().parent
ENDPOINT = "https://api.indexnow.org/indexnow"
GITHUB = "https://api.github.com"
TIMEOUT_SECONDS = 30

SUBMITTED = "IndexNow"
RECENT_VERSIONS = """
query($owner: String!, $name: String!) {
  repository(owner: $owner, name: $name) {
    defaultBranchRef { target { ... on Commit {
      history(first: 100) { nodes { oid status { contexts { context state } } } }
    } } }
  }
}
"""

ACCEPTED = {
    200: "IndexNow answered 200: the pages were submitted.",
    202: "IndexNow answered 202: the pages were received, and the key is still being checked.",
}
REFUSED = {
    403: "the key is not valid",
    422: "the addresses don't belong to the site, or the key doesn't match",
    429: "too many requests",
}


def this_version() -> str:
    """Return the commit that is checked out."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=HERE.parent,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def checkout(commit: str, folder: Path) -> None:
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(folder), commit],
        cwd=HERE.parent,
        check=True,
    )


def ask_github(path: str, body: dict) -> dict:
    request = urllib.request.Request(
        GITHUB + path,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "Content-Type": "application/json",
            "User-Agent": "ai-coding-hotline",
        },
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return json.load(response)


def recent_versions() -> dict[str, dict[str, str]]:
    """Return main's last 100 commits, newest first, each with the state of its statuses."""
    owner, name = os.environ["GITHUB_REPOSITORY"].split("/")
    query = {"query": RECENT_VERSIONS, "variables": {"owner": owner, "name": name}}
    try:
        answer = ask_github("/graphql", query)
        # GitHub answers 200 even when it couldn't read everything.
        if "errors" in answer:
            raise ValueError(answer["errors"])
        main_branch = answer["data"]["repository"]["defaultBranchRef"]["target"]
        return {
            commit["oid"]: {
                status["context"]: status["state"]
                for status in (commit["status"] or {"contexts": []})["contexts"]
            }
            for commit in main_branch["history"]["nodes"]
        }
    except (
        OSError,
        http.client.HTTPException,
        ValueError,
        LookupError,
        TypeError,
    ) as e:
        sys.exit(
            "Nothing was submitted: GitHub didn't say which version was submitted last: "
            f"{type(e).__name__}: {e}"
        )


def mark(commit: str) -> None:
    """Record that every page of this version has been submitted."""
    status = {
        "state": "success",
        "context": SUBMITTED,
        "description": "Search engines were told about every page of this version.",
    }
    path = f"/repos/{os.environ['GITHUB_REPOSITORY']}/statuses/{commit}"
    try:
        ask_github(path, status)
    except (OSError, http.client.HTTPException, ValueError) as error:
        sys.exit(
            "Nothing is left to submit, but that could not be recorded, so the next deploy "
            f"tries again: {type(error).__name__}: {error}"
        )


def render(folder: Path, paths: list[str]) -> dict[str, str | None]:
    """Return the HTML of each path in the site in this folder, or None if it has none."""
    result = subprocess.run(
        [sys.executable, str(HERE / "render_pages.py"), str(folder), *paths],
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(result.stdout)


def not_submitted(paths: list[str], baseline: str | None) -> list[str]:
    """Return the paths that are new or different since the baseline, or all without one."""
    try:
        new = render(HERE.parent, paths)
    except subprocess.CalledProcessError:
        sys.exit("Nothing was submitted: this version could not be rendered.")
    if broken := [path for path in paths if new[path] is None]:
        sys.exit(f"Nothing was submitted: {', '.join(broken)} did not load.")
    if baseline is None:
        return paths

    try:
        with tempfile.TemporaryDirectory() as folder:
            before = Path(folder) / "before"
            checkout(baseline, before)
            old = render(before, paths)
    except subprocess.CalledProcessError:
        # Failing here would fail every later run too, because the baseline stays the same.
        print(f"{baseline} could not be rendered, so every page counts as changed.")
        return paths
    return [path for path in paths if new[path] != old[path]]


def submit(addresses: list[str]) -> str:
    """Send the addresses to IndexNow. Return what its answer means, or exit."""
    body = {
        "host": urlsplit(SITE).netloc,
        "key": INDEXNOW_KEY,
        "urlList": addresses,
    }
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "ai-coding-hotline",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            status = response.status
    except urllib.error.HTTPError as error:
        status = error.code
    except (OSError, http.client.HTTPException) as error:
        sys.exit(f"The submission failed: {type(error).__name__}: {error}")
    if status not in ACCEPTED:
        meaning = REFUSED.get(status, "not an answer that means success")
        sys.exit(f"The submission failed: IndexNow answered {status}, {meaning}.")
    return ACCEPTED[status]


def send(paths: list[str], every_page: bool) -> None:
    """Submit what search engines haven't been told yet, and record this version."""
    if not (os.environ.get("GITHUB_REPOSITORY") and os.environ.get("GITHUB_TOKEN")):
        sys.exit("Nothing was submitted: only .github/workflows/indexnow.yml submits.")

    version = this_version()
    recent = recent_versions()
    if version not in recent:
        print(f"{version} isn't a recent version of main, so nothing was submitted.")
        return

    if every_page:
        if recent[version].get("Vercel") != "SUCCESS":
            sys.exit(
                f"Nothing was submitted: {version} isn't live yet. Try again later."
            )
        baseline = None
    else:
        marked = (
            c for c, states in recent.items() if states.get(SUBMITTED) == "SUCCESS"
        )
        baseline = next(marked, None)
        newest_first = list(recent)
        if baseline and newest_first.index(baseline) <= newest_first.index(version):
            print(f"{baseline}, this version or a newer one, was already submitted.")
            return

    if changed := not_submitted(paths, baseline):
        addresses = [SITE + path for path in changed]
        print("Submitting:", *addresses, sep="\n", flush=True)
        print(submit(addresses))
    else:
        print("No page changed, so nothing was submitted.")
    mark(version)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tell search engines about the site.")
    parser.add_argument(
        "--send",
        action="store_true",
        help="submit the pages that are new or different since the last submission",
    )
    parser.add_argument(
        "--every-page",
        action="store_true",
        help="with --send: submit the unchanged pages too",
    )
    options = parser.parse_args(arguments)
    if options.every_page and not options.send:
        parser.error("--every-page needs --send")

    with app.test_request_context():
        paths = public_paths(leave_out=LIVE_PAGES)
    if options.send:
        send(paths, options.every_page)
    else:
        print(*(SITE + path for path in paths), sep="\n")


if __name__ == "__main__":
    main()
