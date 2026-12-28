import json

import pytest

from hotline.sources import Source, links, used_in
from videos import spoken_moment


def passage(title: str, start_seconds: int, video_id: str | None = None) -> dict:
    return {
        "video_id": video_id or title,
        "title": title,
        "start_seconds": start_seconds,
        "moment": spoken_moment(start_seconds),
    }


TESTS = passage("Agents That Test Themselves", 725)
LONG = passage("Pydantic AI + DeepSeek V3 - The BEST AI Agent Combo", 77 * 60)
EARLY = passage("The Other Combo", 17 * 60)
START = passage("STOP Paying for GPT, Claude, & Other LLMs", 0)
START_TOO = passage("Learn 90% of Building AI Agents in 30 Minutes", 10)
LATER_TESTS = passage("Agents That Test Themselves", 1500)
SIBLING = passage("Agents That Plan Their Work", 725)
FACTORY = passage(
    "Run Your AI Software Factory Like a Real Engineering Org (Here's How)", 0
)
ROTTING = passage("Your AI Second Brain Is Slowly Rotting (Here's How to Fix It)", 0)
HOW_TO = passage(
    "How to Actually Run Your Coding Agent Safely (And Avoid the Horror Stories)", 0
)
SEPARATES = passage(
    "THIS Is What Separates Great AI Agents From Bad Ones (Agent Experience)", 65
)
BUILT = passage("I Built My Own Coding Agent", 725)
ARCHON = passage("Introducing Archon - The Revolutionary Operating System", 725)


@pytest.mark.parametrize(
    ("reply", "passages", "used"),
    [
        ("In Agents That Test, about 12 minutes in, he does.", [TESTS], [TESTS]),
        ("About twelve minutes in, in Agents That Test Themselves.", [TESTS], [TESTS]),
        ("In Introducing Archon, about 12 minutes in, he does.", [ARCHON], [ARCHON]),
        # "17 minutes in" is also the end of the longer moment.
        (
            "The Other Combo aside, in Pydantic AI plus DeepSeek V3, about one hour and "
            "17 minutes in, he compares them.",
            [EARLY, LONG],
            [LONG],
        ),
        (
            "In Stop Paying for GPT, Claude, and Other LLMs, right at the start, he says "
            "so. And in Learn ninety percent of Building, right at the start, too.",
            [START],
            [START],
        ),
        (
            "In Stop Paying for GPT, right at the start, he says so. "
            "In Pydantic AI, about 1 hour and 17 minutes in, he says why.",
            [LONG, START],
            [START, LONG],
        ),
        (
            "In Stop Paying for GPT, Claude, and Other LLMs, right at the start, he says "
            "so, and in Learn 90% of Building, right at the start, he shows how.",
            [START, START_TOO],
            [START, START_TOO],
        ),
        # One title, with only one of its moments said, and then with both.
        (
            "In Agents That Test Themselves, about 25 minutes in, he shows it.",
            [TESTS, LATER_TESTS],
            [LATER_TESTS],
        ),
        (
            "In Agents That Test Themselves, about 12 minutes in, and about twenty five "
            "minutes in.",
            [TESTS, LATER_TESTS],
            [TESTS, LATER_TESTS],
        ),
        # Titles that open with the same words.
        (
            "In Agents That Plan Their Work, about 12 minutes in, he plans.",
            [TESTS, SIBLING],
            [SIBLING],
        ),
        # A title that holds the opening words of another one.
        (
            "In Run Your AI Software Factory Like a Real Engineering Org (Here's How), "
            "right at the start, Cole says so.",
            [ROTTING, FACTORY],
            [FACTORY],
        ),
        # The moment is said about a video that has no passage there.
        (
            "The latest one is called THIS Is What Separates Great AI Agents From Bad "
            "Ones. In it, right at the start, he explains how to set up a system. How to "
            "Actually Run Your Coding Agent Safely is another one.",
            [SEPARATES, HOW_TO],
            [],
        ),
        # Everyday words, and a single word, don't name a video.
        ("Right at the start, he explains how to set it up.", [HOW_TO], []),
        ("How to do it? He says so right at the start.", [HOW_TO], []),
        ("He says I built my own tests, about 12 minutes in.", [BUILT], []),
        # Two videos fit what was said.
        ("In Agents That, about 12 minutes in, he says so.", [TESTS, SIBLING], []),
        # Nothing was used, whatever the search returned.
        ("The videos don't cover it. In general, start small.", [TESTS, START], []),
        ("Agents That Test Themselves covers that.", [TESTS], []),
        ("He says so about 12 minutes in.", [TESTS], []),
    ],
)
def test_only_a_title_and_its_moment_make_a_source(reply, passages, used) -> None:
    found = used_in(reply, passages)

    assert {(s.title, s.start_seconds) for s in found} == {
        (p["title"], p["start_seconds"]) for p in used
    }
    assert len(found) == len(used)


def test_a_title_that_two_videos_share_names_neither() -> None:
    one, other = passage("Live Q&A", 60, "one"), passage("Live Q&A", 60, "other")

    assert used_in("In Live Q and A, about 1 minute in.", [one, other]) == []


def test_links_hold_only_the_title_and_the_moment() -> None:
    sources = [Source("abc", 'Say "Hi"', 725), Source("xyz", "Later", 4621)]

    assert json.loads(links(sources)) == [
        {
            "title": 'Say "Hi"',
            "url": "https://www.youtube.com/watch?v=abc&t=725s",
            "clock": "12:05",
        },
        {
            "title": "Later",
            "url": "https://www.youtube.com/watch?v=xyz&t=4621s",
            "clock": "1:17:01",
        },
    ]
