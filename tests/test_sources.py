import pytest

from hotline.sources import RightTitles, misplaced_in, telling_words, used_in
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
            [TINY, MORE_TINY],
            [],
        ),
        # The title comes after the moment.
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


def corrected(reply: str, now: list, earlier: list = (), titles=(), size=None) -> str:
    """The reply as the caller hears it, when the model writes `size` letters at a time."""
    right = RightTitles(now, [*now, *earlier], titles)
    size = size or len(reply)
    parts = [right.add(reply[i : i + size]) for i in range(0, len(reply), size)]
    return "".join(parts) + right.rest()


GUIDE = "Full Archon Guide - Build AI Coding Harnesses That Actually Ship (LIVE)"
OFFICIAL = "The OFFICIAL Archon Guide - 10x Your AI Coding Workflow"
NEXT = ROADMAP["title"]
GUIDE_START = passage(GUIDE, 5)
GUIDE_1 = passage(GUIDE, 58)
GUIDE_52 = passage(GUIDE, 52 * 60)
GUIDE_59 = passage(GUIDE, 58 * 60 + 59)
GUIDE_74 = passage(GUIDE, 74 * 60)
OFFICIAL_3 = passage(OFFICIAL, 180)
NEXT_1 = passage(NEXT, 46)
NEXT_2 = passage(NEXT, 96)
AN_HOUR = passage("My NEW Remote Agentic Coding System", 3600)
ALSO_2 = passage("Shipping the First Real Application Live", 121)
MORE_TINY_2 = MORE_TINY | {"start_seconds": 120, "moment": spoken_moment(120)}


@pytest.mark.parametrize("size", [None, 1, 4, 7])
@pytest.mark.parametrize(
    ("reply", "now", "earlier", "heard"),
    [
        # Nearly the same titles, and a tag for the voice that touches one.
        (
            'Nice! <expr type="expression" label="calm"/>11 Tiny Coding Agent Fixes With A '
            "Stupid Amount Of Payoff, about five minutes in, has one.",
            [TINY, MORE_TINY],
            [],
            f'Nice! <expr type="expression" label="calm"/>{MORE_TINY["title"]}, about five '
            "minutes in, has one.",
        ),
        # The title was never found, only the one that goes on from it.
        (
            "In Turn ANY Website into LLM Knowledge in Seconds, about 7 minutes in, he does.",
            [EVOLVED],
            [],
            f"In {EVOLVED['title']}, about 7 minutes in, he does.",
        ),
        # A shortened title. Only this turn has the moment from one video.
        (
            "In the Full Archon Guide, about two minutes in, he shows it.",
            [GUIDE_74, NEXT_2],
            [ALSO_2, MORE_TINY_2],
            f"In the {NEXT}, about two minutes in, he shows it.",
        ),
        # Only the last part of a title.
        (
            "In the Live Roadmap Session, about 52 minutes in, he clones it.",
            [NEXT_2, GUIDE_52],
            [],
            f"In the {GUIDE}, about 52 minutes in, he clones it.",
        ),
        # The moment comes from an earlier turn, and its number is in two words.
        (
            "In the OFFICIAL Archon Guide, about fifty two minutes in, he clones it.",
            [OFFICIAL_3],
            [GUIDE_52],
            f"In {GUIDE}, about fifty two minutes in, he clones it.",
        ),
        # An earlier turn found something else at that moment of the video that was named.
        (
            f"In {GUIDE}, about 1 minute in, he says what it is.",
            [GUIDE_START, NEXT_1],
            [GUIDE_1],
            f"In {NEXT}, about 1 minute in, he says what it is.",
        ),
        # The next moment was about the title that is gone, until another video is meant.
        (
            f"In {GUIDE}, about 2 minutes in, he does. He also shows, about 1 hour and 14 "
            "minutes in, a page. And about 1 hour and 14 minutes in, more.",
            [GUIDE_74, NEXT_2],
            [],
            f"In {NEXT}, about 2 minutes in, he does. He also shows, in {GUIDE}, about 1 "
            "hour and 14 minutes in, a page. And about 1 hour and 14 minutes in, more.",
        ),
        (
            "In the Full Archon Guide, about 2 minutes in, he does. In another video, about "
            "1 hour and 14 minutes in, he doesn't.",
            [GUIDE_74, NEXT_2],
            [],
            f"In the {NEXT}, about 2 minutes in, he does. In another video, about "
            "1 hour and 14 minutes in, he doesn't.",
        ),
    ],
)
def test_a_title_said_with_another_videos_moment_is_corrected(
    size, reply, now, earlier, heard
) -> None:
    assert corrected(reply, now, earlier, [WEBSITE["title"]], size) == heard


@pytest.mark.parametrize("size", [None, 1, 7])
@pytest.mark.parametrize(
    ("reply", "now", "earlier"),
    [
        ("In 11 Tiny Coding Agent Fixes, about 3 minutes in.", [TINY, MORE_TINY], []),
        (
            "In the Full Archon Guide, about 52 minutes in, he does, and in the Live "
            "Roadmap Session, about 2 minutes in, he says why.",
            [GUIDE_52, NEXT_2],
            [],
        ),
        # Said again in a later turn, which found another video with the same moment.
        (
            "In the Full Archon Guide, about 2 minutes in.",
            [ALSO_2],
            [passage(GUIDE, 120)],
        ),
        # Two videos have the moment.
        (
            "In the Full Archon Guide, about 2 minutes in.",
            [NEXT_2, ALSO_2],
            [GUIDE_52],
        ),
        # A rounded moment of the right video.
        (
            "In the Full Archon Guide, about 1 hour in, he does.",
            [GUIDE_59, AN_HOUR],
            [],
        ),
        # The title and the moment aren't side by side.
        (
            "The Full Archon Guide covers it. In another video, about 2 minutes in, too.",
            [GUIDE_52, NEXT_2],
            [],
        ),
        (
            "In the Full Archon Guide he runs it right at the start of every conversation.",
            [GUIDE_52, START],
            [],
        ),
        # No lookup found that moment, and a reply can end anywhere.
        ("In the Full Archon Guide, about 9 minutes in, he does.", [NEXT_2], []),
        ("It's in 11 Tiny Coding Agent", [TINY, MORE_TINY], []),
        ("It's about fifty", [GUIDE_52], []),
    ],
)
def test_any_other_title_is_left_as_it_was_said(size, reply, now, earlier) -> None:
    assert corrected(reply, now, earlier, size=size) == reply


def test_words_that_cannot_become_a_title_or_a_moment_are_not_held_back() -> None:
    right = RightTitles([TINY], [TINY], [MORE_TINY["title"]])

    assert right.add("Oh, nice! You could start ") == "Oh, nice! You could "
    assert right.add("with 11 Tiny Coding ") == "start with "
    assert right.add("agents, as ") == "11 Tiny Coding agents, "
    assert right.rest() == "as "
