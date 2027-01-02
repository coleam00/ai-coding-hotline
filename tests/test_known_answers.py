"""Questions with known answers, asked of the shipped index with the real model.

The windows were chosen by reading the transcripts, not by copying what search returned.
"""

import itertools
import json
import re

import pytest
from conftest import turns

from agent import NEW_VERSION_SEARCH
from refresh_videos import correct_lines
from videos import KNOWLEDGE, Videos, passages

FILES = sorted((KNOWLEDGE / "videos").glob("*.json"))


@pytest.fixture(scope="module")
def index() -> Videos:
    return Videos.load()


@pytest.mark.parametrize(
    ("question", "video_id", "start", "end"),
    [
        # Exact names.
        ("What is Jev?", "Cl3OWig5hkk", 0, 175),
        ("Fable effort level", "fLjGgbW0Ki8", 675, 850),
        ("PR factory", "r5iPi8RL7A8", 585, 730),
        ("Obsidian", "jYMhDEzNAN0", 375, 455),
        ("step.run durable execution", "doT2Ngir3KA", 575, 670),
        ("Whisper transcription", "a90pZ1DSyls", 670, 760),
        ("Bun rewritten from Zig to Rust", "r5iPi8RL7A8", 540, 595),
        ("Cal Newport quote about focus", "zj1TJlP7c9Y", 80, 130),
        # Loose wording.
        ("Is it still worth learning how to build software?", "PMOnd8T7Py0", 0, 175),
        ("keep my agent from reading the env file", "0q0UbO4oqgQ", 715, 805),
        ("a leaked API key could cost me a lot", "0q0UbO4oqgQ", 595, 645),
        ("he plays chess to avoid switching tasks", "zj1TJlP7c9Y", 450, 535),
        ("a model that decides things but writes no text", "bA8WeHYmJko", 165, 250),
        ("Are open models good enough for long jobs?", "RYIV5E2Xq60", 215, 390),
        ("grading agents like a football quarterback", "LUknbl8bMIQ", 1090, 1180),
        # Older videos.
        ("how do I send easy requests to a cheaper model", "ZzRCrhA3JUQ", 84, 200),
        ("Why is Bubble's pricing unpredictable?", "rbVp40BIBBs", 117, 260),
        ("the Bolt.new fork becoming official with StackBlitz", "p8BTuuTr5iU", 15, 110),
        # Live streams.
        ("Can my agent harness use my Claude subscription?", "63HbCXbc0gM", 1840, 1930),
        ("Fable 5 compared to Mythos 5", "CrLMktzEzmM", 225, 345),
        ("Is a computer science degree worth it?", "jSDLMYZAfac", 1085, 1190),
        ("How much was the Kiro hackathon prize pool?", "NZn7PdWF64I", 660, 915),
        (
            "How do I run Claude Code on Minimax instead of Anthropic?",
            "Xg0tNz9pICI",
            1320,
            1550,
        ),
        ("Is GPT 5.5 as good as Claude?", "Xh1z23uBZo0", 7254, 7285),
    ],
)
def test_search_finds_the_right_moment(index, question, video_id, start, end) -> None:
    found = [(hit["video_id"], hit["start_seconds"]) for hit in index.search(question)]

    assert any(id_ == video_id and start <= at <= end for id_, at in found[:3]), found


def test_the_new_version_of_a_tool_is_found(index) -> None:
    """What Juno searches for when a first search finds old videos. Those of 2025 describe
    another Archon, one that managed knowledge and tasks. A caller who asks how to install
    "that one" has no other search that finds the steps."""
    hits = index.search(NEW_VERSION_SEARCH.format(tool="Archon"))

    assert any("shifted from the old Archon" in hit["text"] for hit in hits)
    # Why its old features went, for "What happened to its knowledge base?"
    assert any("essentially built into coding agents" in hit["text"] for hit in hits)
    found = [(hit["video_id"], hit["start_seconds"]) for hit in hits]
    assert any(id_ == "srx9iwnjK2M" and 1255 <= at <= 1301 for id_, at in found), found


def test_only_a_tool_that_was_replaced_counts_as_replaced(index) -> None:
    """Counted by mistake, Juno withholds what older videos say about it."""
    tools = ["Claude Code", "Codex", "Cursor", "n8n", "MCP server", "Open WebUI"]

    assert [tool for tool in tools if index.replaced(tool)] == []
    assert index.replaced("Archon MCP server") == ["Archon"]


def test_only_old_videos_about_archon_show_the_older_one(index) -> None:
    """Many others only mention it. Counted by mistake, Juno opens an answer about something
    else by saying that it is about the older Archon."""
    about = ["8pRc_s2VQIo", "DMXyDpnzNpY", "GjR5UsVGE60"]
    about.append("Ri3iyi3qFlI")  # Its title doesn't say so.
    mention = ["TXVyxJdlzQs", "1_z3h2r93OY", "amEUIuBKwvg", "5gUR55_gbzc"]
    mention.append("HJ9VvIG3Rps")  # Uses it to build something else.
    newer = "srx9iwnjK2M"  # About today's Archon.

    assert [index.shows_older(id_) for id_ in about] == ["Archon"] * len(about)
    assert not any(index.shows_older(id_) for id_ in [*mention, newer])


@pytest.mark.parametrize(
    ("video_id", "second", "concerns"),
    [
        # A video about Archon, in a passage that doesn't name it.
        ("qMnClynCAmM", 1192, True),
        # A video about GitHub that names Archon once.
        ("upwbqZ67UBA", 460, True),
        ("upwbqZ67UBA", 834, False),
    ],
)
def test_a_passage_concerns_a_tool_if_it_or_its_video_is_about_it(
    index, video_id, second, concerns
) -> None:
    """Missed, Juno is told that what Cole says about Archon is no answer about it."""
    passage = passage_at(index, video_id, second)
    assert index.concerns(passage, "Archon") == concerns


@pytest.mark.parametrize(
    ("question", "video_id", "start", "end", "phrase"),
    [
        (
            "What does Cole say about engineers who resist AI?",
            "OcTMwjqje5Q",
            8113,
            8200,
            "open your laptop",
        ),
        (
            "How does Cole deal with engineers who are resistant to using AI?",
            "OcTMwjqje5Q",
            8113,
            8200,
            "open your laptop",
        ),
        (
            "How do I get senior engineers who resist AI coding to try it?",
            "OcTMwjqje5Q",
            8113,
            8200,
            "open your laptop",
        ),
        (
            "Which project got first place in the hackathon?",
            "-4U_SbjS41M",
            3026,
            3090,
            "Jamal",
        ),
        ("Which project won the hackathon?", "-4U_SbjS41M", 3026, 3090, "Jamal"),
        ("Who won the hackathon?", "-4U_SbjS41M", 3026, 3090, "Jamal"),
        ("Who was the winner of the hackathon?", "-4U_SbjS41M", 3026, 3090, "Jamal"),
        ("Who was the hackathon winner?", "-4U_SbjS41M", 3026, 3090, "Jamal"),
        ("What won the hackathon?", "-4U_SbjS41M", 3026, 3090, "Jamal"),
        (
            "What is the new unit of work for engineers?",
            "6XgSpFdD3EU",
            2299,
            2375,
            "epic is the new unit of work",
        ),
        (
            "Could Claude play the bug swarm game?",
            "IsWEWB-Ownk",
            3058,
            3134,
            "think fast enough",
        ),
        (
            "Is there a yolo mode in the Kiro CLI?",
            "NZn7PdWF64I",
            3946,
            4022,
            "trust all",
        ),
        (
            "How will the Archon workflow marketplace keep out malicious workflows?",
            "Pk4pBrBQrxo",
            1826,
            1902,
            "approval process",
        ),
        (
            "Is BMAD the same thing as the loop Cole teaches in his course?",
            "6XgSpFdD3EU",
            2346,
            2422,
            "connection between",
        ),
        (
            "Is Fable worth the price for starting a brand new project?",
            "CrLMktzEzmM",
            1928,
            2004,
            "$50, $100",
        ),
        (
            "Is there a Discord where I can talk about AI with Cole's viewers?",
            "X1yn84n5lIY",
            1966,
            2042,
            "Discord community",
        ),
        (
            "Did anyone suggest a 24 hour live stream of an agent coding?",
            "63HbCXbc0gM",
            4470,
            4546,
            "24-hour live stream",
        ),
        (
            "I work alone, do I need a ticket system like Jira?",
            "Tliio-33w4g",
            3608,
            3684,
            "bypass Jira",
        ),
        (
            "Can a small model distilled from Opus match the real Opus?",
            "CrLMktzEzmM",
            2221,
            2297,
            "pales in comparison",
        ),
        ("Who ended up winning the hackathon?", "-4U_SbjS41M", 3026, 3090, "Jamal"),
        (
            "Who got the five thousand dollar prize in the hackathon?",
            "-4U_SbjS41M",
            3026,
            3090,
            "Jamal",
        ),
        # The transcripts misheard these names, and the last caller was misheard too.
        ("How do I sign up for Kiro?", "NZn7PdWF64I", 3850, 3925, "login command"),
        (
            "How do I log in to the Kiro CLI?",
            "NZn7PdWF64I",
            3850,
            3925,
            "login command",
        ),
        (
            "What does Kiro call global rules?",
            "O8KI2paEBbM",
            220,
            300,
            "Kiro calls global rules",
        ),
        (
            "Does Kiro have a memory feature?",
            "mBWjyPsVk-4",
            6450,
            6525,
            "Kiro IDE has a memory MCP",
        ),
        (
            "Is Claude Code open source?",
            "lK9o5Wu2upU",
            2850,
            2925,
            "isn't even open source",
        ),
        ("What does the word Archon mean?", "0PgB3EQ74OM", 3420, 3495, "Greek term"),
        (
            "Where do I put my own subagents in Claude Code?",
            "HJ9VvIG3Rps",
            400,
            460,
            ".claude/agents folder",
        ),
        (
            "Which folder do Claude Code skills go in?",
            "jYMhDEzNAN0",
            800,
            870,
            ".claude/skills folder",
        ),
        (
            "Is cloud code open source?",
            "lK9o5Wu2upU",
            2850,
            2925,
            "isn't even open source",
        ),
    ],
)
def test_search_returns_the_part_that_answers(
    index, question, video_id, start, end, phrase
) -> None:
    hits = index.search(question)

    assert any(
        hit["video_id"] == video_id
        and start <= hit["start_seconds"] <= end
        and phrase in hit["text"]
        for hit in hits
    ), [(hit["video_id"], hit["start_seconds"]) for hit in hits]


@pytest.mark.parametrize(
    "question",
    [
        "Where do I put my Claude Code skills in a project?",
        "Where do I put a Claude Code skill?",
        "Where do I save my own skill in my repo?",
        "Where do I put my SKILL.md file?",
        "What path do my Claude Code skills go in?",
        "How do I add a skill to my project in Claude Code?",
        "Where does Claude Code look for skills?",
        "Where do I save skills so Claude Code finds them?",
        "Where do my skills go?",
        "What path do skills go in?",
    ],
)
def test_however_it_is_worded_the_skills_folder_is_found(index, question) -> None:
    found = [(hit["video_id"], hit["start_seconds"]) for hit in index.search(question)]

    assert ("Tliio-33w4g", 2255) in found


AGENTS = ("HJ9VvIG3Rps", 417), ".claude/agents"
# Says it in two parts, "within your .claude folder" and "another folder called commands".
COMMANDS = ("amEUIuBKwvg", 688), ".claude/commands"
SETTINGS = ("0q0UbO4oqgQ", 520), ".claude/settings"
WORKFLOWS = ("RSk6R_2GYZo", 1868), ".archon/workflows"


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Where do my subagents go?", AGENTS),
        ("Where does my custom agent file go?", AGENTS),
        ("Where do I save an agent in Claude Code?", AGENTS),
        ("What path do slash commands go in?", COMMANDS),
        ("Where does a command in Claude Code go?", COMMANDS),
        ("Where do I put a Claude Code command?", COMMANDS),
        ("Where do my slash commands go?", COMMANDS),
        ("A slash command I wrote myself", COMMANDS),
        ("Where does settings.json go?", SETTINGS),
        ("Where do I change Claude Code's settings?", SETTINGS),
        ("Where's the settings file for Claude Code?", SETTINGS),
        ("Where do Archon workflows go?", WORKFLOWS),
        ("Where do I put workflows for Archon?", WORKFLOWS),
    ],
)
def test_other_things_are_found_with_their_folder(index, question, expected) -> None:
    place, folder = expected
    first = index.search(question)[0]

    assert (first["video_id"], first["start_seconds"]) == place
    # Only the passage on commands doesn't write its folder whole, so it carries the path.
    if expected == COMMANDS:
        assert f"`{folder}`" in first["folder"]
    else:
        assert folder in first["text"]


@pytest.mark.parametrize(
    "question",
    [
        "Where do I put my AGENTS.md file?",
        "Where does my agents dot MD file go?",
        "Which coding agent should I use in Claude Code?",
        "What is the Claude Agent SDK?",
        "How do agent teams work in Claude Code?",
        "Where do I put a custom command for Archon?",
        "What's the git command to undo the last commit?",
        "Where do I type that in my command prompt?",
        "Where do GitHub Actions workflow files live in my repo?",
    ],
)
def test_a_question_about_something_else_gets_no_folder_added(index, question) -> None:
    assert len(index.search(question)) == 9


@pytest.mark.parametrize(
    ("question", "place"),
    [
        (
            "How big a job should I give a software factory?",
            ("r5iPi8RL7A8", 766),
        ),
        (
            "How much work should I give a software factory at once?",
            ("r5iPi8RL7A8", 766),
        ),
        (
            "How many issues should I hand to an AI software factory?",
            ("r5iPi8RL7A8", 766),
        ),
        (
            "How much work should I give a software factory on an existing codebase?",
            ("GQatuTWSRqY", 603),
        ),
        (
            "How big a job should I give a software factory on an existing codebase?",
            ("GQatuTWSRqY", 603),
        ),
    ],
)
def test_searching_inside_a_video_finds_how_much_work_to_give_a_factory(
    index, question, place
) -> None:
    """Cole says "tickets" and "epic". A search of all videos finds that only for callers who
    say so too, so Juno asks again inside one."""
    [text] = [
        hit["text"]
        for hit in index.search(question, video_id=place[0])
        if (hit["video_id"], hit["start_seconds"]) == place
    ]
    assert re.search("10 (to|and) 20 tickets", text)


@pytest.mark.parametrize(
    "question",
    [
        "Does Cole recommend using a software factory on an existing codebase?",
        "Can I use a software factory on an existing codebase?",
        "software factory on an existing codebase",
        "Can I point an AI software factory at my existing app?",
        "Will a software factory work with a codebase I already have?",
    ],
)
def test_a_video_that_fills_the_results_does_not_hide_the_one_that_answers(
    index, question
) -> None:
    hits = index.search(question)

    [advice] = [
        hit["text"]
        for hit in hits
        if (hit["video_id"], hit["start_seconds"]) == ("GQatuTWSRqY", 562)
    ]
    assert "small epic" in advice


# Found since search reads the names of who speaks and weighs keywords by how well they fit.
# Each place is a video and the first and last second at which its passage may start.
@pytest.mark.parametrize(
    ("question", "places"),
    [
        (
            "What does Leor Weinstein say about engineers who resist AI?",
            [("OcTMwjqje5Q", 7967, 7967)],
        ),
        (
            "How do I set up an AGENTS dot MD file for my project?",
            [("goOZSXmrYQ4", 945, 945), ("ttdWPDmBN_4", 264, 264)],
        ),
        (
            "How do I set up an AGENTS.md file?",
            [("goOZSXmrYQ4", 945, 945), ("ttdWPDmBN_4", 264, 264)],
        ),
        (
            "What should I put in my AGENTS.md file?",
            [("goOZSXmrYQ4", 945, 945), ("ttdWPDmBN_4", 264, 264)],
        ),
        (
            "What did Max from n8n say about agentic steps going wrong?",
            [("BN2ozB7LfvE", 559, 559)],
        ),
        (
            "What did Max Tkacz say about agentic steps going wrong?",
            [("BN2ozB7LfvE", 559, 559)],
        ),
        (
            "What does Max say about what happens when agentic steps go wrong?",
            [("BN2ozB7LfvE", 559, 559)],
        ),
        (
            "Am I allowed to use my Anthropic subscription with the agent SDK?",
            [("qSs8hC2Cz8k", 5200, 5290)],
        ),
        ("Why did Cole rename the dark factory?", [("YHKuUjicB3M", 80, 170)]),
        (
            "How do I turn a whole YouTube channel into a knowledge base?",
            [("8JWhwhxWtJw", 780, 870)],
        ),
        (
            "What does Tony Holdstock-Brown think about unit tests for agents?",
            [("doT2Ngir3KA", 1510, 1520)],
        ),
        ("What did Tony say about unit testing agents?", [("doT2Ngir3KA", 1510, 1520)]),
        ("What does Rasmus say a PRP is?", [("Mk87sFlUG28", 690, 690)]),
        (
            "What did Rasmus Widing say about running long PRPs on Claude 4?",
            [("Mk87sFlUG28", 1310, 1310)],
        ),
        (
            "What feedback did Max Tkacz give everyone who entered?",
            [("BN2ozB7LfvE", 559, 559)],
        ),
        (
            "What does Brian Madison say about engineers who don't have time to try AI?",
            [("6XgSpFdD3EU", 4789, 4789)],
        ),
        (
            "What does Rasmus say about running agents in the background?",
            [("5gUR55_gbzc", 1259, 1259)],
        ),
        (
            "How do I avoid falling behind with AI?",
            [("k-Cj6H6Zwos", 441, 441)],
        ),
    ],
)
def test_the_wording_does_not_hide_the_answer(index, question, places) -> None:
    found = [(hit["video_id"], hit["start_seconds"]) for hit in index.search(question)]

    assert any(
        id_ == video_id and start <= at <= end
        for id_, at in found
        for video_id, start, end in places
    ), found


@pytest.mark.parametrize(
    "question",
    [
        "So who won the hackathon in the end?",
        "Who won Cole's hackathon?",
        "Who got first place in the hackathon?",
        "Who came first in the hackathon?",
        "Who took first place in the Kiro hackathon?",
        # As Juno words it.
        "Who won first place in the Kiro AI coding hackathon?",
        "Who were the winners of the Dynamis and Kiro AI coding hackathon?",
        "Who won first place in the AI Coding Hackathon Winners Revealed LIVE video?",
    ],
)
def test_searching_inside_the_right_video_names_the_winner(index, question) -> None:
    hits = index.search(question, video_id="-4U_SbjS41M")

    # Where Cole announces him, not where he congratulates him later.
    assert any("Jamal" in hit["text"] for hit in hits if hit["start_seconds"] < 3100)


def test_the_whole_question_finds_the_stream_with_the_winner(index) -> None:
    """What Juno searches for after "No, the one with Kiro. Who won that?"."""
    hits = index.search("Who won the Kiro AI coding hackathon?")

    assert "-4U_SbjS41M" in [hit["video_id"] for hit in hits]


@pytest.mark.parametrize(
    "question", ["What do I get in Dynamous?", "What is the Dynamous community?"]
)
def test_a_question_about_the_community_finds_it(index, question) -> None:
    # The capital leaves out "locked and dynamous", a misheard word in the hackathon stream.
    about_it = ["Dynamous" in hit["text"] for hit in index.search(question)]

    assert about_it[0]
    assert sum(about_it) >= 6


# "In the ..." can be what the question is about, and not where to look.
@pytest.mark.parametrize(
    ("question", "video_id", "start"),
    [
        ("What happened in the logistics company story?", "OcTMwjqje5Q", 2165),
        ("What should I put in the CLAUDE.md file?", "amEUIuBKwvg", 302),
    ],
)
def test_searching_inside_a_video_keeps_the_topic(
    index, question, video_id, start
) -> None:
    hits = index.search(question, video_id=video_id)

    assert start in [hit["start_seconds"] for hit in hits]


SUBAGENT_VIDEO = [("HJ9VvIG3Rps", 0), ("HJ9VvIG3Rps", 319), ("HJ9VvIG3Rps", 417)]


# Each side lists the passages that say what that thing is or what it is for.
@pytest.mark.parametrize(
    ("question", "skill", "subagent"),
    [
        (
            "What's the difference between a skill and a subagent?",
            [("efRIrLXoOVA", 966)],
            SUBAGENT_VIDEO,
        ),
        (
            "difference between skills and subagents",
            [("efRIrLXoOVA", 966)],
            SUBAGENT_VIDEO,
        ),
        (
            "What's the difference between a skill and a sub agent?",
            [("6XgSpFdD3EU", 1247)],
            [("mHBk8Z7Exag", 1369), ("-1K_ZWDKpU0", 671)],
        ),
    ],
)
def test_a_comparison_finds_both_sides(index, question, skill, subagent) -> None:
    found = {(hit["video_id"], hit["start_seconds"]) for hit in index.search(question)}

    assert found & set(skill), found
    assert found & set(subagent), found


def names(hit: dict) -> list[str]:
    """Everyone heard in a result, once each."""
    return list(dict.fromkeys(who for who, _ in turns(hit["text"])))


def test_the_workshops_guest_is_told_from_cole(index) -> None:
    def speakers(start: float) -> list[list[str]]:
        return [names(hit) for hit in index.read("OcTMwjqje5Q", start)]

    guest = ["Leor Weinstein, a guest"]
    assert all(heard == guest for heard in speakers(2300))  # His company's agents.
    assert all(heard == guest for heard in speakers(8550)[:2])  # His community.
    assert all(heard == ["Cole Medin"] for heard in speakers(5520))


COLE = "Cole Medin"
TONY = "Tony Holdstock-Brown, a guest"
BRIAN = "Brian Madison, a guest"
RAY = "Ray Fernando, a guest"
RASMUS = "Rasmus Widing, a guest"
SEAN = "Sean Buck, a guest"
MAX = "Max Tkacz, a guest"
LEOR = "Leor Weinstein, a guest"
VIEWER = "a viewer in the chat"
PAGE = "a web page Cole reads aloud"


@pytest.mark.parametrize(
    ("video_id", "second", "speakers"),
    [
        ("doT2Ngir3KA", 1517, [TONY]),  # Unit tests for agents.
        ("doT2Ngir3KA", 1270, [COLE]),  # Changing agents that are running.
        ("6XgSpFdD3EU", 272, [BRIAN]),
        ("6XgSpFdD3EU", 96, [COLE]),
        ("63HbCXbc0gM", 236, [RAY]),
        ("63HbCXbc0gM", 102, [COLE]),
        ("Mk87sFlUG28", 908, [RASMUS]),
        ("Mk87sFlUG28", 1554, [COLE]),
        ("5gUR55_gbzc", 1070, [RASMUS]),
        ("5gUR55_gbzc", 1300, [COLE]),
        ("8pRc_s2VQIo", 1163, [SEAN]),
        ("8pRc_s2VQIo", 1676, [COLE]),
        ("BN2ozB7LfvE", 598, [MAX]),
        ("BN2ozB7LfvE", 769, [COLE]),
        ("VnyGs43eiAA", 84, [COLE, "Boris Cherny, in a clip Cole plays"]),
    ],
)
def test_other_speakers_are_told_from_cole(index, video_id, second, speakers) -> None:
    assert names(passage_at(index, video_id, second)) == speakers


# Topics these guests don't talk about. Finding nothing of theirs, Juno said that they
# aren't in the videos.
@pytest.mark.parametrize(
    ("question", "guest"),
    [
        *(
            (f"Has {guest.removesuffix(', a guest')} built a second brain?", guest)
            for guest in (RAY, RASMUS, LEOR, TONY, BRIAN, MAX, SEAN)
        ),
        ("Has Rasmus Widing hit rate limits with Claude Code?", RASMUS),
        ("Has Brian Madison hit rate limits with Claude Code?", BRIAN),
    ],
)
def test_a_guest_is_found_whatever_the_question_is_about(
    index, question, guest
) -> None:
    hits = index.search(question)

    assert any(guest in names(hit) for hit in hits), [names(hit) for hit in hits]


def passage_at(index: Videos, video_id: str, second: int) -> dict:
    read = index.read(video_id, second)
    return [hit for hit in read if hit["start_seconds"] <= second][-1]


def who_says(phrase: str, hit: dict) -> list[str]:
    return [who for who, words in turns(hit["text"]) if phrase in words]


def test_words_are_credited_where_cole_and_a_guest_share_a_passage(index) -> None:
    acp = passage_at(index, "5gUR55_gbzc", 1212)
    assert who_says("build this out with Archon", acp) == [COLE]
    assert who_says("imagine an interface here", acp) == [RASMUS]

    stream = passage_at(index, "63HbCXbc0gM", 3908)
    assert who_says("what about rate limits", stream) == [RAY]
    assert who_says("I have not hit a rate limit", stream) == [COLE]


def test_coles_words_inside_a_guests_turn_are_credited_to_him(index) -> None:
    idea = passage_at(index, "63HbCXbc0gM", 4616)
    assert who_says("Thanks, Ray", idea) == [COLE]
    assert who_says("a little video game", idea) == [RAY]

    # The guest reads out an answer that Cole sent in.
    hire = passage_at(index, "OcTMwjqje5Q", 1835)
    assert who_says("immediately upload to YouTube", hire) == [COLE]
    assert who_says("good example", hire) == [LEOR]


def test_words_are_credited_where_a_guest_starts_in_the_run_on(index) -> None:
    question = (
        "In the ACP video, who imagines an interface where you select your agents, "
        "and what is it like?"
    )
    [hit] = [
        hit
        for hit in index.search(question)
        if (hit["video_id"], hit["start_seconds"]) == ("5gUR55_gbzc", 972)
    ]
    assert who_says("thanks for having me again", hit) == [RASMUS]
    # Cole's until then: the passage's own words end before Rasmus speaks.
    assert names(hit) == [COLE, RASMUS]
    assert names(passage_at(index, "5gUR55_gbzc", 972)) == [COLE]


def test_a_chat_message_cole_reads_aloud_is_told_from_his_reply(index) -> None:
    kiro = passage_at(index, "mBWjyPsVk-4", 7389)
    assert who_says("it skips things a lot", kiro) == [VIEWER]
    assert who_says("Claude is definitely more aware", kiro) == [COLE]
    assert who_says("a little bit of coaxing", kiro) == [COLE]
    # Captions often had the message and his reply on one line, split by hand.
    assert who_says("Planning on doing something with it", kiro) == [VIEWER]
    assert who_says("amp is good", kiro) == [COLE]

    fable = passage_at(index, "CrLMktzEzmM", 2738)
    assert who_says("Anthropic must stand their ground", fable) == [VIEWER]

    kimi = passage_at(index, "BGpYeE1dKI8", 8464)
    assert who_says("The key skill will be", kimi) == [VIEWER]
    assert who_says("as the tools and LLMs get more powerful", kimi) == [COLE]

    # He answers between the viewer's two messages.
    glm = passage_at(index, "0PgB3EQ74OM", 5717)
    assert who_says("use it as my Opus", glm) == [VIEWER]
    assert who_says("that explains why it's so expensive now", glm) == [COLE]
    assert who_says("use GLM for implementation", glm) == [COLE]

    # The passage starts in the middle of the message.
    codex = passage_at(index, "Xh1z23uBZo0", 7254)
    assert who_says("goes further than the Claude 200", codex) == [VIEWER]
    assert who_says("I believe it", codex) == [COLE]

    # The message goes on after his reply.
    nodes = passage_at(index, "4azVjKhqDzw", 5603)
    assert who_says("define the model for each node", nodes) == [VIEWER]
    assert who_says("I love it, too", nodes) == [COLE]
    assert who_says("very token efficient", nodes) == [VIEWER]

    anthropic = passage_at(index, "lK9o5Wu2upU", 3696)
    assert who_says("just a terrible company", anthropic) == [VIEWER]
    assert who_says("take it that far", anthropic) == [COLE]

    vercel = passage_at(index, "5rfIq9WAXj8", 4415)
    assert who_says("Hello from Chennai", vercel) == [VIEWER]
    assert who_says("That's cool", vercel) == [COLE]

    # He agrees, in almost the same words.
    vercel = passage_at(index, "5rfIq9WAXj8", 6106)
    assert who_says("JavaScript bugs are a nightmare", vercel) == [VIEWER]
    assert who_says("They are a nightmare", vercel) == [COLE]

    yaml = passage_at(index, "Pk4pBrBQrxo", 2099)
    assert who_says("I think YAML is cool", yaml) == [VIEWER]
    assert who_says("the point of YAML workflows", yaml) == [COLE]

    apology = passage_at(index, "RSk6R_2GYZo", 3333)
    assert who_says("my main Claude session has apologized", apology) == [VIEWER]
    assert who_says("that's how coding agents are", apology) == [COLE]

    # The only two in the longest stream. Cole says the viewer's name before each.
    nvidia = passage_at(index, "QDy5ZXurI6c", 18391)
    assert who_says("Hoping to start a multi agentic workflow", nvidia) == [VIEWER]
    assert who_says("That sounds super exciting", nvidia) == [COLE]
    nvidia = passage_at(index, "QDy5ZXurI6c", 18977)
    assert who_says("moving all docs to Azure Cosmos", nvidia) == [VIEWER]
    assert who_says("That is awesome", nvidia) == [COLE]

    tokens = passage_at(index, "ZHcXavLTA5s", 6015)
    assert who_says("the code reviewing and testing agents", tokens) == [VIEWER]
    assert who_says("context engineering", tokens) == [COLE]

    # What he dictates to his agent sounds like a message, but is his.
    rust = passage_at(index, "NZn7PdWF64I", 7145)
    assert who_says("built for production", rust) == [VIEWER]
    assert who_says("freaking fast", rust) == [COLE]
    assert who_says("You should be using the play right MCP server", rust) == [COLE]

    ask = passage_at(index, "mo6JSQdPkYo", 10981)
    assert who_says("I put the Jira comment in", ask) == [VIEWER]
    assert who_says("Just ask your favorite LLM's questions", ask) == [VIEWER]
    assert who_says("That's really good advice", ask) == [COLE]

    archon = passage_at(index, "iz9V9dVtRto", 566)
    assert who_says("it's a game changer", archon) == [VIEWER]
    assert who_says("is a beast right now", archon) == [COLE]


def test_chat_messages_in_the_qa_and_early_streams_are_told_from_cole(index) -> None:
    may = passage_at(index, "X1yn84n5lIY", 6800)
    assert who_says("2026 is the year of cognition", may) == [VIEWER]
    assert who_says("the year for like protocols", may) == [COLE]
    college = passage_at(index, "X1yn84n5lIY", 6670)
    assert who_says("college is more about politics", college) == [VIEWER]

    april = passage_at(index, "jSDLMYZAfac", 5646)
    assert who_says("Vibe coding won't solve that gap", april) == [VIEWER]
    assert who_says("That's really what I've been saying", april) == [COLE]
    degree = passage_at(index, "jSDLMYZAfac", 1144)
    assert who_says("computer science degree is still a good idea", degree) == [COLE]

    n8n = passage_at(index, "56D91EcaUnM", 3216)
    assert who_says("I always advocate for self-hosted", n8n) == [VIEWER]
    reply = passage_at(index, "56D91EcaUnM", 3223)
    assert who_says("it just depends a lot", reply) == [COLE]

    bolt = passage_at(index, "_YzTntvUWN4", 1160)
    assert who_says("You're missing a source of income", bolt) == [VIEWER]
    assert who_says("I want my channel to continue", bolt) == [COLE]


def test_a_web_page_about_archon_is_told_from_what_cole_says_of_it(index) -> None:
    def said_by(phrase: str, second: int) -> list[str]:
        return who_says(phrase, passage_at(index, "C1dS-oFoyhk", second))

    assert said_by("rigid portable harness", 2555) == [PAGE]
    assert said_by("how I would personally explain it", 2560) == [COLE]
    assert said_by("the Docker for AI", 2572) == [PAGE]
    assert said_by("maybe not the best explanation", 2576) == [COLE]
    assert said_by("self-healing loops", 2605) == [PAGE]
    assert said_by("in the last live stream", 2612) == [COLE]
    assert said_by("alternative to Claude or cursor", 2628) == [PAGE]
    assert said_by("just like I said earlier", 2633) == [COLE]
    assert said_by("execution engine or cognitive worker", 2634) == [PAGE]
    assert said_by("any model provider supported", 2650) == [PAGE]
    assert said_by("it totally hallucinated that", 2652) == [COLE]


def test_a_web_page_cole_reads_aloud_is_not_credited_to_him(index) -> None:
    slogans = passage_at(index, "0PgB3EQ74OM", 5638)
    assert who_says("Yes, this is true", slogans) == [PAGE]
    assert who_says("They want you locked in", slogans) == [PAGE]
    assert who_says("We did the work", slogans) == [PAGE]
    assert who_says("I haven't used it myself before", slogans) == [COLE]
    assert who_says("I appreciate the ideas", slogans) == [COLE]
    assert who_says("I mean, fair enough", slogans) == [COLE]

    after = passage_at(index, "0PgB3EQ74OM", 5654)
    assert who_says("it's kind of like a harness", after) == [COLE]
    assert who_says("opinionated harness", after) == [COLE]


def test_a_chat_message_is_told_from_whoever_reads_it_beside_a_guest(index) -> None:
    # A guest reads the answers that viewers sent.
    coaching = passage_at(index, "OcTMwjqje5Q", 762)
    assert who_says("coaching requires human-to-human", coaching) == [VIEWER]
    assert who_says("This is funny", coaching) == [LEOR]

    trees = passage_at(index, "63HbCXbc0gM", 1940)
    assert who_says("Cole made a great video on that", trees) == [VIEWER]
    assert who_says("Just kind of curious", trees) == [RAY]

    limits = passage_at(index, "63HbCXbc0gM", 4065)
    assert who_says("no rate limits for me", limits) == [VIEWER]
    assert who_says("good to try different coding assistants", limits) == [COLE]

    bloated = passage_at(index, "-4U_SbjS41M", 8522)
    assert who_says("insanely bloated, over-engineered", bloated) == [VIEWER]
    assert who_says("definitely the most powerful coding agent", bloated) == [COLE]

    glitches = passage_at(index, "BN2ozB7LfvE", 6272)
    assert who_says("Tried the browser use feature", glitches) == [VIEWER]
    assert who_says("a very unrefined technology", glitches) == [COLE]


def test_chat_messages_in_the_factory_streams_are_told_from_his_replies(index) -> None:
    art = passage_at(index, "Xg0tNz9pICI", 7043)
    assert who_says("The appearance of value is very important", art) == [VIEWER]
    assert who_says("is the norm of the future", art) == [VIEWER]
    assert who_says("people crave individual attention", art) == [COLE]

    game = passage_at(index, "IsWEWB-Ownk", 2054)
    assert who_says("the gaming industry needs this", game) == [VIEWER]
    assert who_says("a lot of gamers that like will refuse", game) == [COLE]

    stats = passage_at(index, "qSs8hC2Cz8k", 3446)
    assert who_says("I have forked and added a stats page", stats) == [VIEWER]
    assert who_says("I love those kinds of stats", stats) == [COLE]

    # His reply is the first of two lines on the same second.
    plans = passage_at(index, "qGm6gtHpJq0", 1547)
    assert who_says("I have a workflow just to make plans", plans) == [VIEWER]
    assert who_says("Yeah, I love that", plans) == [COLE]

    # His reply was on the message's last line, split by hand.
    qwen = passage_at(index, "C1dS-oFoyhk", 4589)
    assert who_says("Archon works pretty well for implementation", qwen) == [VIEWER]
    assert who_says("That's cool.", qwen) == [COLE]


def test_every_list_of_speakers_is_in_order() -> None:
    for file in FILES:
        video = json.loads(file.read_text(encoding="utf-8"))
        if "speakers" not in video:
            continue
        starts = [since for since, _ in video["speakers"]]
        names = [who for _, who in video["speakers"]]
        assert starts[0] == 0, file.name
        assert starts == sorted(set(starts)), file.name
        assert starts[-1] < video["duration"], file.name
        assert all(names), file.name
        assert all(a != b for a, b in itertools.pairwise(names)), file.name


def test_everything_marked_as_taken_back_is_in_a_later_video() -> None:
    saved = [json.loads(file.read_text(encoding="utf-8")) for file in FILES]
    by_id = {video["id"]: video for video in saved}
    newest = {}  # By what the words that are left out are about.
    for video in saved:
        for since, until, about, holds, later, at, *earlier in video.get(
            "taken_back", ()
        ):
            assert any(since <= second < until for second, _ in video["lines"]), since
            assert about
            assert len(earlier) <= 1 and all(earlier)
            if not holds:
                # A newer comparison has to replace this one in every file.
                assert newest.setdefault(about, (later, at, earlier)) == (
                    later,
                    at,
                    earlier,
                ), video["id"]
            assert by_id[later]["published"] > video["published"]
            assert 0 <= at < by_id[later]["duration"]


def test_codex_is_compared_with_claude_code_by_the_newest_video(index) -> None:
    """Juno gave the verdict of September 2025 to callers who asked about Archon."""
    found = index.search("Is it as good as with Claude?")
    assert not any("better by a decent amount" in hit["text"] for hit in found)
    [test] = [
        hit
        for hit in found
        if (hit["video_id"], hit["start_seconds"]) == ("P-0fm8ljl0I", 603)
    ]
    assert test["taken_back_later"]["video_id"] == "IsWEWB-Ownk"
    assert "a lot more polished" in test["taken_back_later"]["text"]


@pytest.mark.parametrize(
    ("video_id", "second", "gone", "kept"),
    [
        ("srx9iwnjK2M", 6361, ["Claude code is better"], "a second subscription"),
        (
            "qyB52HIiou8",
            6777,
            ["not quite as good", "had as good of an experience"],
            "Archon already supports Codex",
        ),
        (
            "CrLMktzEzmM",
            3702,
            ["just as good results", "not the clear winner"],
            "running with Pi and Codex now",
        ),
    ],
)
def test_older_remarks_on_codex_and_claude_code_give_way_to_the_newest(
    index, video_id, second, gone, kept
) -> None:
    hits = index.read(video_id, second)
    text = " ".join(hit["text"] for hit in hits)
    assert not [words for words in gone if words in text]
    assert any(
        kept in hit["text"]
        and hit.get("taken_back_later", {}).get("video_id") == "IsWEWB-Ownk"
        for hit in hits
    )


def test_how_stable_codex_is_in_archon_goes_by_what_cole_said_last(index) -> None:
    """In May 2026 he said that everything except Codex crashes once in a while. April's
    remark is told with its date, or Juno said that he doesn't speak of it."""
    [hit] = [
        hit
        for hit in index.search("Is Codex stable in Archon?")
        if (hit["video_id"], hit["start_seconds"]) == ("srx9iwnjK2M", 3000)
    ]
    assert "not quite as stable" not in hit["text"]
    assert "You can use Codex as well" in hit["text"]
    assert hit["taken_back_later"]["video_id"] == "C1dS-oFoyhk"
    assert "everything except Codex" in hit["taken_back_later"]["text"]
    assert "in April 2026 he said Codex was not quite as stable" in hit["warning"]


def test_the_windows_activation_command_has_no_stray_space(index) -> None:
    # Corrected by hand from ". /". Transcribing the video again would lose it.
    [text] = [
        hit["text"]
        for hit in index.read("8jpVeUTNExI", 911)
        if hit["start_seconds"] == 911
    ]
    assert "do ./ and then the name of your virtual environment" in text


def test_every_saved_transcript_has_its_misheard_names_corrected() -> None:
    # Fails when MISHEARD grows and the videos aren't saved again.
    for file in FILES:
        lines = json.loads(file.read_text(encoding="utf-8"))["lines"]
        assert correct_lines(lines) == lines, file.name


def test_what_newer_videos_say_is_found_when_old_ones_say_more(index) -> None:
    """Old videos fill a search of all of them. Juno then gave last year's warning not to
    host Archon, though a newer video shows how to do that with Docker."""
    question = "What does Cole say about running it in Docker?"
    found = index.search_recent(f"Archon: {question}")

    hosting = [hit for hit in found if hit["video_id"] == "qSs8hC2Cz8k"]
    assert any("docker" in hit["text"].lower() for hit in hosting)


def test_every_passage_starts_inside_its_video() -> None:
    for file in FILES:
        video = json.loads(file.read_text(encoding="utf-8"))
        starts = [start for start, _ in passages(video["lines"])]
        assert starts, file.name
        assert starts == sorted(starts), file.name
        assert 0 <= starts[0] <= starts[-1] <= video["duration"], file.name


def test_the_report_matches_the_files() -> None:
    report = json.loads((KNOWLEDGE / "coverage.json").read_text(encoding="utf-8"))
    saved = [json.loads(file.read_text(encoding="utf-8")) for file in FILES]
    missing = {video["id"] for video in report["missing"]}

    assert report["indexed"] == len(FILES)
    assert report["eligible"] == len(FILES) + len(missing)
    # Any other source would be left out of the counts, so they would not add up.
    assert report["sources"] == {
        source: sum(video["source"] == source for video in saved)
        for source in ("captions", "whisper", "gemini")
    }
    assert sum(report["sources"].values()) == len(FILES)
    assert not missing & {file.stem for file in FILES}
    assert all(video["reason"] for video in report["missing"])
