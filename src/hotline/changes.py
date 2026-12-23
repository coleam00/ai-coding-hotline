"""What changed in the hotline, and Cole's nudges, read from its GitHub repository."""

import http.client
import json
import os
import re
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone

REPO = "coleam00/ai-coding-hotline"

PAGE_SIZE = 100
WHY_LENGTH = 600


class ChangesUnavailableError(Exception):
    """GitHub could not be read in full, so there is no true count to show."""


@dataclass(frozen=True)
class Change:
    number: int
    title: str
    why: str  # Plain text written by whoever opened the pull request. Escape it.
    merged_at: datetime


@dataclass(frozen=True)
class Changes:
    merged: list[Change]  # newest first
    nudges: int


def read_changes() -> Changes:
    """Return every change merged to main, and the number of Cole's nudges.

    A nudge is an issue or pull request labelled `cole-nudge`, or a comment on one by
    the repository's owner that starts with `cole-nudge`. GitHub can't label a comment,
    and the author alone isn't enough, because the factory also posts as the owner.
    """
    try:
        merged = [
            Change(
                number=int(pull["number"]),
                title=str(pull["title"]),
                why=_why(pull["body"] or ""),
                merged_at=_time(pull["merged_at"]),
            )
            for pull in _fetch_all("pulls?state=closed&base=main")
            if pull["merged_at"]
        ]
        labelled = _fetch_all("issues?labels=cole-nudge&state=all")
        marked = [
            comment
            for comment in _fetch_all("issues/comments?sort=created")
            if comment["author_association"] == "OWNER"
            and (comment["body"] or "").lstrip().lower().startswith("cole-nudge")
        ]
    except (
        OSError,  # The network, a timeout or an HTTP error status.
        http.client.HTTPException,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ) as error:
        raise ChangesUnavailableError(type(error).__name__) from error
    merged.sort(key=lambda change: change.merged_at, reverse=True)
    return Changes(merged, nudges=len(labelled) + len(marked))


def _fetch_all(path: str) -> list[dict]:
    items: list[dict] = []
    page = 1
    while True:
        batch = _fetch(f"{path}&per_page={PAGE_SIZE}&page={page}")
        if not isinstance(batch, list):
            raise TypeError("expected a list")
        items += batch
        if len(batch) < PAGE_SIZE:
            return items
        page += 1


def _fetch(path: str) -> object:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "ai-coding-hotline",
    }
    # Optional: the repository is public, a token only raises GitHub's rate limit.
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/{path}", headers=headers
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.load(response)


def _time(text: str) -> datetime:
    # datetime.fromisoformat only accepts the "Z" from Python 3.11 on.
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


_NOT_PROSE = re.compile(
    r"<!--.*?(?:-->|\Z)"  # comments
    r"|^ {0,3}(```|~~~).*?(?:^ {0,3}\1|\Z)"  # fenced code
    r"|^ {0,3}#{1,6}\s[^\n]*",  # headings
    re.DOTALL | re.MULTILINE,
)
# A list, table, quote, rule or indented code, or the "Generated with" footer.
_NOT_A_PARAGRAPH = re.compile(r" {4}|\t| {0,3}(?:[-*+] |\d+[.)] |\||>|-{3}|\*{3}|🤖)")
_ISSUE_REFERENCE = re.compile(
    r"(?:(?:closes|fixes|resolves|part of)\s+#\d+\s*(?:\.\s*|\n|\Z))+", re.IGNORECASE
)


def _why(body: str) -> str:
    """Return the first ordinary paragraph of a pull request's description, as text."""
    prose = _NOT_PROSE.sub("\n\n", body.replace("\r\n", "\n"))
    for block in re.split(r"\n\s*?\n", prose):
        text = _ISSUE_REFERENCE.sub("", block.strip("\n"), count=1)
        if not text.strip() or _NOT_A_PARAGRAPH.match(text):
            continue
        text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
        text = " ".join(text.replace("**", "").replace("`", "").split())
        if len(text) > WHY_LENGTH:
            text = text[:WHY_LENGTH].rsplit(" ", 1)[0] + "…"
        return text
    return ""
