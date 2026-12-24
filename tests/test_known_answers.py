"""Questions with known answers, asked of the shipped index with the real model.

The windows were chosen by reading the transcripts, not by copying what search returned.
"""

import json
import re

import pytest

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


@pytest.mark.parametrize(
    "question",
    [
        "What is Archon?",
        "What's Archon?",
        "What does Archon do?",
        "Tell me about Archon.",
        "What's Archon, and should I use it?",
    ],
)
def test_search_finds_what_archon_is_now(index, question) -> None:
    """The videos of 2025 describe another Archon, one that managed knowledge and tasks."""
    now = re.compile(
        r"harness builder|build your own (\w+ ){0,3}harness", re.IGNORECASE
    )
    hits = index.search(question)

    assert any(
        hit["published"] >= "2026-04" and now.search(hit["text"]) for hit in hits
    ), [(hit["title"], hit["moment"]) for hit in hits]


def test_an_old_video_is_found_by_what_it_was_about(index) -> None:
    """Counting age for more than AGE_LIMIT_YEARS hid it behind newer videos."""
    question = "What was Cole's video about where he built an AI agent that builds other agents?"

    assert "GjR5UsVGE60" in [hit["video_id"] for hit in index.search(question)]


def test_the_workshops_guest_is_told_from_cole(index) -> None:
    def speakers(start: float) -> list[list[str]]:
        return [hit["speakers"] for hit in index.read("OcTMwjqje5Q", start)]

    guest = ["Leor Weinstein, a guest"]
    assert all(heard == guest for heard in speakers(2300))  # His company's agents.
    assert all(heard == guest for heard in speakers(8550)[:2])  # His community.
    assert all(heard == ["Cole Medin"] for heard in speakers(5520))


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
