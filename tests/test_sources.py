import pytest

from hotline.sources import misplaced_in, telling_words, used_in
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
TINY = passage("11 Tiny Coding Agent Fixes With A Stupid Amount Of Payoff", 157)
MORE_TINY = passage(
    "11 More Tiny Coding Agent Fixes With A Stupid Amount Of Payoff (Learn These Now)",
    271,
)
WEBSITE = passage("Turn ANY Website into LLM Knowledge in SECONDS", 157)
EVOLVED = passage("Turn ANY Website into LLM Knowledge in Seconds - EVOLVED", 434)
FILE = passage("Turn ANY File into LLM Knowledge in SECONDS", 60)
DOMINATE = passage("How to DOMINATE with AI in 2025", 300)
WORKFLOW = passage(
    "\U0001f534LIVE - My AI Coding Workflow has 10x'd Again with Archon - See it in Action",
    300,
)
ROADMAP = passage("\U0001f534LIVE - What's Next for Archon - Live Roadmap Session", 300)
CHESS = passage(
    "Live AI Q&A + Crushing it in Chess at the Same Time - Come Hang Out!", 300
)
LESSONS = passage("My Top 20 Lessons from Building 100s of AI Agents", 540)
BLUEPRINT = passage("Build ANY AI Agent with this Context Engineering Blueprint", 60)
# What Juno says before it goes on to a second video.
FIRST = "In 11 Tiny Coding Agent Fixes, about 3 minutes in, he says so. "


@pytest.mark.parametrize(
    ("reply", "passages", "used"),
    [
        ("In Agents That Test, about 12 minutes in, he does.", [TESTS], [TESTS]),
        ("About twelve minutes in, in Agents That Test Themselves.", [TESTS], [TESTS]),
        ("In Introducing Archon, about 12 minutes in, he does.", [ARCHON], [ARCHON]),
        # The first word of a title loses its capital in mid-sentence.
        (
            "Agents That Test Themselves aside, in the Other Combo, about 17 minutes in.",
            [TESTS, EARLY],
            [EARLY],
        ),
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
        # A second video, named by less than its title or after its moment.
        (
            FIRST + "Then, in the 2025 video, about 5 minutes in, he says why.",
            [TINY, DOMINATE],
            [TINY, DOMINATE],
        ),
        (
            FIRST + "In My AI Coding Workflow has 10x'd Again with Archon, about 5 "
            "minutes in, he says why.",
            [TINY, WORKFLOW],
            [TINY, WORKFLOW],
        ),
        (
            FIRST
            + "About 5 minutes in a video called How to DOMINATE with AI in 2025.",
            [TINY, DOMINATE],
            [TINY, DOMINATE],
        ),
        (
            FIRST + "In a live Q&A, about 5 minutes in, he says why.",
            [TINY, CHESS],
            [TINY],
        ),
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


@pytest.mark.parametrize(
    ("reply", "passages", "misplaced"),
    [
        (
            "In 11 Tiny Coding Agent Fixes, about 5 minutes in, Cole says to ask for proof.",
            [TINY, MORE_TINY],
            ["about 5 minutes in"],
        ),
        (
            "In 11 More Tiny Coding Agent Fixes, about five minutes in, he says so.",
            [TINY, MORE_TINY],
            [],
        ),
        (
            "In 11 Tiny Coding Agent Fixes, about 3 minutes in, he says so.",
            [TINY, MORE_TINY],
            [],
        ),
        # The whole title of one video, which another one's title goes on from. No search
        # has to return that video.
        (
            "In Turn ANY Website into LLM Knowledge in Seconds, about 7 minutes in.",
            [EVOLVED, WEBSITE],
            ["about 7 minutes in"],
        ),
        (
            "In Turn ANY Website into LLM Knowledge in Seconds, about 7 minutes in.",
            [EVOLVED],
            ["about 7 minutes in"],
        ),
        # "Learn 90%" only opens the title of a video that wasn't returned.
        (
            "In Turn ANY Website into LLM Knowledge in Seconds - EVOLVED, he says to "
            "Learn 90% of it first, about 7 minutes in.",
            [EVOLVED],
            [],
        ),
        ("He says so about 5 minutes in.", [TINY, MORE_TINY], []),
        # The second video is mentioned without its title, so no title is wrong.
        (
            "In 11 Tiny Coding Agent Fixes, about 3 minutes in, he says so. Also, in a "
            "live Q&A video, about 5 minutes in, he says why.",
            [TINY, MORE_TINY],
            [],
        ),
        (
            "In 11 Tiny Coding Agent Fixes, about 3 minutes in, he says so. He says about "
            "5 minutes in another video that it works.",
            [TINY, MORE_TINY],
            [],
        ),
        # Still the video that was named.
        (
            "In 11 Tiny Coding Agent Fixes, about 3 minutes in, he says so. About 5 "
            "minutes in of that same video, he says why.",
            [TINY, MORE_TINY],
            ["about 5 minutes in"],
        ),
        (
            FIRST + "In that same video, about 5 minutes in, he says why.",
            [TINY, CHESS],
            ["about 5 minutes in"],
        ),
        # The second video is told by a word of its title.
        (
            FIRST + "Then, in the 2025 video, about 5 minutes in, he says why.",
            [TINY, DOMINATE],
            [],
        ),
        (
            FIRST + "Then, in the 2025 video, about 5 minutes in, he says why.",
            [TINY, CHESS, passage(DOMINATE["title"], 900)],
            ["about 5 minutes in"],
        ),
        # Its title loses what comes before or after a " - ".
        (
            FIRST + "In My AI Coding Workflow has 10x'd Again with Archon, about 5 "
            "minutes in, he says why.",
            [TINY, WORKFLOW],
            [],
        ),
        (
            FIRST + "In a Live Roadmap Session, about 5 minutes in, he says why.",
            [TINY, ROADMAP],
            [],
        ),
        # Nothing tells which video it is.
        (
            FIRST + "In a separate Q and A video, about 5 minutes in, he says why.",
            [TINY, CHESS],
            [],
        ),
        (
            FIRST + "In a live Q&amp;A, about 5 minutes in, he says why.",
            [TINY, CHESS],
            [],
        ),
        (
            FIRST + "In an older video, about 5 minutes in, he says why.",
            [TINY, DOMINATE],
            [],
        ),
        (
            FIRST + "He runs it in the terminal. In another video, about 5 minutes in, "
            "he says why.",
            [TINY, DOMINATE],
            [],
        ),
        # The title comes after the moment.
        (
            FIRST
            + "About 5 minutes in a video called How to DOMINATE with AI in 2025.",
            [TINY, DOMINATE],
            [],
        ),
        (
            FIRST
            + "About 5 minutes in a video called How to DOMINATE with AI in 2025.",
            [TINY, CHESS],
            ["about 5 minutes in"],
        ),
        # Advice from one video, given under the title of another.
        (
            "In Build ANY AI Agent with this Context Engineering Blueprint, about nine "
            "minutes in, he says to start small.",
            [LESSONS],
            ["about 9 minutes in"],
        ),
    ],
)
def test_a_moment_given_with_another_videos_title_is_misplaced(
    reply, passages, misplaced
) -> None:
    titles = [
        video["title"]
        for video in (
            TINY,
            MORE_TINY,
            WEBSITE,
            EVOLVED,
            START_TOO,
            DOMINATE,
            WORKFLOW,
            ROADMAP,
            CHESS,
            LESSONS,
            BLUEPRINT,
        )
    ]

    assert misplaced_in(reply, passages, titles) == misplaced


@pytest.mark.parametrize(
    ("longer", "other", "word"),
    [
        (MORE_TINY, TINY, "More"),
        (EVOLVED, WEBSITE, "EVOLVED"),
        (FILE, WEBSITE, None),
    ],
)
def test_the_word_that_keeps_a_title_from_being_another_videos(
    longer, other, word
) -> None:
    told = telling_words((other["title"], longer["title"]))

    assert told == ([(longer["title"], word, other["title"])] if word else [])
