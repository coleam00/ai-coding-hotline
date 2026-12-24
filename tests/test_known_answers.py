"""Questions with known answers, asked of the shipped index with the real model.

The windows were chosen by reading the transcripts, not by copying what search returned.
"""

import itertools
import json

import pytest
from conftest import turns

from agent import NEW_VERSION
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
    ],
)
def test_search_finds_the_right_moment(index, question, video_id, start, end) -> None:
    found = [(hit["video_id"], hit["start_seconds"]) for hit in index.search(question)]

    assert any(id_ == video_id and start <= at <= end for id_, at in found[:3]), found


def test_the_new_version_of_a_tool_is_found(index) -> None:
    """What Juno searches for when a first search finds old videos. Those of 2025 describe
    another Archon, one that managed knowledge and tasks."""
    hits = index.search(f"{NEW_VERSION} Archon")

    assert any("shifted from the old Archon" in hit["text"] for hit in hits)


def test_only_a_tool_that_was_replaced_counts_as_replaced(index) -> None:
    """Counted by mistake, Juno withholds what older videos say about it."""
    tools = ["Claude Code", "Codex", "Cursor", "n8n", "MCP server", "Open WebUI"]

    assert [tool for tool in tools if index.replaced(tool)] == []
    assert index.replaced("Archon MCP server") == ["Archon"]


def test_an_old_video_is_found_by_what_it_was_about(index) -> None:
    """Ranking older videos lower hid it."""
    question = "What did Cole say in the video where he built an AI agent that builds other agents?"
    assert "GjR5UsVGE60" in [hit["video_id"] for hit in index.search(question)]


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
