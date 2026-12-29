"""Tells search engines about the site's pages: `uv run python site/indexnow.py --send`.

It uses IndexNow (https://www.indexnow.org/documentation), which passes one submission on
to every search engine that takes part. Without --send it only prints what it would
submit. .github/workflows/indexnow.yml runs it after each production deploy.
"""

import argparse
import http.client
import json
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from app import INDEXNOW_KEY, LIVE_PAGES, SITE, app, public_paths

HERE = Path(__file__).resolve().parent
ENDPOINT = "https://api.indexnow.org/indexnow"
TIMEOUT_SECONDS = 30

ACCEPTED = {
    200: "IndexNow answered 200: the pages were submitted.",
    202: "IndexNow answered 202: the pages were received, and the key is still being checked.",
}
REFUSED = {
    403: "the key is not valid",
    422: "the addresses don't belong to the site, or the key doesn't match",
    429: "too many requests",
}


def render(folder: Path, paths: list[str]) -> dict[str, str | None]:
    """Return the HTML of each path in the site in this folder, or None if it has none."""
    result = subprocess.run(
        [sys.executable, str(HERE / "render_pages.py"), str(folder), *paths],
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(result.stdout)


def changed(paths: list[str], before: Path) -> list[str]:
    """Return the paths that are new or different since the site in the folder `before`."""
    try:
        new = render(HERE.parent, paths)
        old = render(before, paths)
    except subprocess.CalledProcessError:
        sys.exit(could_not_compare("a version of the site could not be rendered"))
    if broken := [path for path in paths if new[path] is None]:
        sys.exit(could_not_compare(f"{', '.join(broken)} did not load"))
    return [path for path in paths if new[path] != old[path]]


def could_not_compare(why: str) -> str:
    return (
        f"Nothing was submitted: {why}. If the live site's pages work, submit them all "
        "with: gh workflow run indexnow.yml"
    )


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


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tell search engines about the site.")
    parser.add_argument(
        "--before",
        type=Path,
        metavar="FOLDER",
        help="a checkout of an older version: leave out pages that are the same in it",
    )
    parser.add_argument(
        "--send", action="store_true", help="submit the pages, not only print them"
    )
    options = parser.parse_args(arguments)

    with app.test_request_context():
        paths = public_paths(leave_out=LIVE_PAGES)
    if options.before:
        paths = changed(paths, options.before)
    if not paths:
        print("No page changed, so nothing was submitted.")
        return

    addresses = [SITE + path for path in paths]
    print("Submitting:" if options.send else "Would submit, with --send:")
    print(*addresses, sep="\n", flush=True)
    if options.send:
        print(submit(addresses))


if __name__ == "__main__":
    main()
