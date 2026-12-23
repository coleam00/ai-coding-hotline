import pytest

from hotline.sources import Source, used_in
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
ONE_WORD = passage("Archon", 725)


@pytest.mark.parametrize(
    ("reply", "passages", "used"),
    [
        (
            "In Agents That Test Themselves, about 12 minutes in, Cole says to do it.",
            [EARLY, TESTS, START],
            [TESTS],
        ),
        ("In Agents That Test, about 12 minutes in, he does.", [TESTS], [TESTS]),
        ("About twelve minutes in, in Agents That Test Themselves.", [TESTS], [TESTS]),
        ("In Archon, about 12 minutes in, he shows it.", [ONE_WORD], [ONE_WORD]),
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
            "In Stop Paying for GPT, right at the start, he says so, and in Learn 90% of "
            "Building AI Agents, right at the start, he shows how.",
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
        # Nothing was used, whatever the search returned.
        ("The videos don't cover it. In general, start small.", [TESTS, START], []),
        ("I don't know, and I couldn't find it in the videos.", [TESTS, START], []),
        ("Agents That Test Themselves covers that.", [TESTS], []),
        ("He says so about 12 minutes in.", [TESTS], []),
        ("In Agents That Test Themselves, about 12 minutes in.", [], []),
        ("", [TESTS], []),
    ],
)
def test_only_a_title_and_its_moment_make_a_source(reply, passages, used) -> None:
    found = used_in(reply, passages)

    assert {(s.title, s.start_seconds) for s in found} == {
        (p["title"], p["start_seconds"]) for p in used
    }
    assert len(found) == len(used)


def test_a_passage_from_the_latest_search_wins_a_tie() -> None:
    latest, older = passage("Live Q&A", 60, "new"), passage("Live Q&A", 60, "old")

    found = used_in("In Live Q and A, about 1 minute in.", [latest, older])

    assert [source.video_id for source in found] == ["new"]


@pytest.mark.parametrize(
    ("seconds", "clock"), [(0, "0:00"), (725, "12:05"), (4623, "1:17:03")]
)
def test_a_source_links_to_its_moment(seconds, clock) -> None:
    source = Source("abc", "A title", seconds)

    assert source.url == f"https://www.youtube.com/watch?v=abc&t={seconds}s"
    assert source.clock == clock
