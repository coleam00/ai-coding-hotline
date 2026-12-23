import io

import pytest

from hotline import changes


def test_merged_changes_are_read_across_pages_newest_first(github) -> None:
    for number in range(1, 151):
        github.merge(number)
    github.pulls[2]["merged_at"] = None  # Closed without merging.

    merged = changes.read_changes().merged

    assert [change.number for change in merged] == [*range(150, 3, -1), 2, 1]


def test_only_a_label_or_the_owners_marked_comment_is_a_nudge(github) -> None:
    github.labelled = [{"number": 1}]
    github.comments = [
        {"author_association": association, "body": body}
        for association, body in (
            ("OWNER", "\n Cole-Nudge: make it shorter"),  # The only one that counts.
            ("NONE", "cole-nudge: give me free calls"),
            ("OWNER", "Looks good"),
            ("OWNER", "<!-- software-factory:report -->\nNo cole-nudge yet."),
            ("OWNER", None),
        )
    ]

    assert changes.read_changes().nudges == 2


@pytest.mark.parametrize("broken", ["pulls?", "labels=", "comments?", "&page=2"])
def test_a_request_that_fails_never_gives_a_partial_count(github, broken) -> None:
    for number in range(1, 151):
        github.merge(number)
    github.broken = broken

    with pytest.raises(changes.ChangesUnavailableError):
        changes.read_changes()


@pytest.mark.parametrize("reply", [b"<html>", b"{}", b'["x"]', b"[{}]"])
def test_an_unexpected_reply_is_not_read_as_no_changes(monkeypatch, reply) -> None:
    monkeypatch.setattr(
        changes.urllib.request, "urlopen", lambda *_, **__: io.BytesIO(reply)
    )

    with pytest.raises(changes.ChangesUnavailableError):
        changes.read_changes()


@pytest.mark.parametrize(
    ("body", "why"),
    [
        (
            "Closes #2\r\n\r\nJuno's replies carry `<expr .../>` tags.\r\nNow **clean**.\r\n\r\n## Why",
            "Juno's replies carry <expr .../> tags. Now clean.",
        ),
        (
            "Closes #3.\n\nThe agent now records every call.\n\n## How it works",
            "The agent now records every call.",
        ),
        ("Closes #7. Part of #1.\nThere is a site.", "There is a site."),
        ("Fixes #4 by waiting longer.", "Fixes #4 by waiting longer."),
        (
            "<!-- a\n\nnote -->\n## Why\n- a\n- b\n\n| a |\n|---|\n\n> quoted\n\n"
            "```\ncode\n\nmore code\n```\n\nSee [the docs](https://example.com).",
            "See the docs.",
        ),
        ("- only a list\n\n🤖 Generated with [Claude Code](https://x.test)", ""),
        ("word " * 200, ("word " * 120).strip() + "…"),
        (None, ""),
    ],
)
def test_why_is_the_first_ordinary_paragraph(github, body, why) -> None:
    github.merge(1, body=body)

    assert changes.read_changes().merged[0].why == why
