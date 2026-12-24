import numpy as np
import pytest

import videos
from videos import Videos, passages, spoken_moment


def lines(*texts: str, every: int = 60) -> list:
    """Caption lines, each long enough to be a passage of its own."""
    return [[i * every, f"{text} " + "um " * 150] for i, text in enumerate(texts)]


def video(video_id: str, *texts: str, published: str = "2026-01-01") -> dict:
    return {
        "id": video_id,
        "title": f"Title of {video_id}",
        "published": published,
        "duration": len(texts) * 60,
        "lines": lines(*texts),
    }


def index(monkeypatch, *items: dict) -> Videos:
    """An index where meaning says nothing, so keywords alone decide."""
    monkeypatch.setattr(videos, "embed_query", lambda query: np.zeros(2))
    return Videos(list(items), [np.zeros((len(v["lines"]), 2)) for v in items])


def test_a_passage_starts_when_its_first_line_is_said() -> None:
    half = "word " * 75
    captions = [[3.5, half], [9.0, half], [20.2, half], [31.0, "the end"]]

    assert [start for start, _ in passages(captions)] == [3.5, 20.2]
    assert passages(captions)[1][1].endswith("the end")


def test_a_few_closing_words_are_not_a_passage_of_their_own() -> None:
    captions = [[0.0, "word " * 150], [60.0, "bye"]]

    assert [start for start, _ in passages(captions)] == [0.0]
    assert passages(captions)[0][1].endswith("bye")


def test_vectors_that_do_not_match_the_captions_are_refused() -> None:
    with pytest.raises(ValueError, match="refresh_videos"):
        Videos([video("a", "one", "two")], [np.zeros((1, 2))])


@pytest.mark.parametrize(
    "query", ['what\'s "Archon"?', "archon AND (", "NEAR archon* -x:y", "ARCHON!!!"]
)
def test_punctuation_does_not_break_keyword_search(monkeypatch, query) -> None:
    found = index(monkeypatch, video("a", *["filler"] * 40), video("b", "archon"))

    assert "b" in [hit["video_id"] for hit in found.search(query)]


def test_a_passage_says_who_speaks_when_it_is_not_only_cole(monkeypatch) -> None:
    shared = video("a", "opening", "handover", "talk")
    shared["speakers"] = [[0, "Cole"], [90, "Ada, a guest"]]
    found = index(monkeypatch, shared, video("b", "solo"))

    assert [hit["speakers"] for hit in found.read("a", 0)] == [
        ["Cole"],
        ["Cole", "Ada, a guest"],
        ["Ada, a guest"],
    ]
    assert "speakers" not in found.read("b", 0)[0]


def test_a_query_of_only_common_words_still_searches(monkeypatch) -> None:
    assert index(monkeypatch, video("a", "one")).search("what is it?")


def test_one_video_gets_at_most_two_hits(monkeypatch) -> None:
    found = index(
        monkeypatch, video("a", *["archon"] * 6), video("b", "archon", "other")
    )

    ids = [hit["video_id"] for hit in found.search("archon")]
    assert ids.count("a") == 2
    assert "b" in ids


def test_searching_one_video_stays_inside_it(monkeypatch) -> None:
    found = index(monkeypatch, video("a", *["archon"] * 6), video("b", *["other"] * 6))

    hits = found.search("archon", video_id="b")
    assert [hit["video_id"] for hit in hits] == ["b"] * 5
    with pytest.raises(ValueError):
        found.search("archon", video_id="nope")


def test_latest_looks_only_inside_the_newest_video(monkeypatch) -> None:
    old = video("old", *["archon"] * 3, published="2026-01-01")
    new = video("new", *["other"] * 3, published="2026-01-02")

    found = index(monkeypatch, old, new)
    hits = found.search("archon", latest=True)

    assert [hit["video_id"] for hit in hits] == ["new"] * 3
    # An ordinary search says which passages are from the newest video.
    for hit in found.search("archon other"):
        assert hit["is_newest_video"] == (hit["video_id"] == "new")


def test_of_two_equal_passages_the_newer_comes_first(monkeypatch) -> None:
    old = video("old", "archon", published="2024-12-01")
    new = video("new", "archon", published="2026-01-01")
    found = index(monkeypatch, old, new)

    assert [hit["video_id"] for hit in found.search("archon")] == ["new", "old"]


def test_an_old_video_is_still_found_when_only_it_fits(monkeypatch) -> None:
    old = video("old", "bolt", published="2023-01-01")
    new = video("new", *["archon"] * 6, published="2026-01-01")

    hits = index(monkeypatch, old, new).search("bolt")
    assert hits[0]["video_id"] == "old"


def test_a_passage_says_roughly_when_its_video_came_out(monkeypatch) -> None:
    found = index(monkeypatch, video("a", "archon", published="2025-08-14"))

    assert found.search("archon")[0]["published"] == "2025-08"


def test_a_video_is_old_a_year_after_the_newest_one(monkeypatch) -> None:
    found = index(
        monkeypatch,
        video("old", "archon", published="2024-12-01"),
        video("recent", "archon", published="2025-03-01"),
        video("new", "archon", published="2026-01-01"),
    )

    assert [found.is_old(id_) for id_ in ("old", "recent", "new")] == [
        True,
        False,
        False,
    ]


def test_reading_starts_one_passage_early_and_covers_four_minutes(monkeypatch) -> None:
    texts = [f"part{i}" for i in range(12)]
    read = index(monkeypatch, video("a", *texts)).read("a", 185)

    assert [hit["text"].split()[0] for hit in read] == texts[2:8]
    assert [hit["start_seconds"] for hit in read] == [120, 180, 240, 300, 360, 420]


@pytest.mark.parametrize("place", [("nope", 0), ("a", -1), ("a", 9999)])
def test_reading_outside_the_videos_is_refused(monkeypatch, place) -> None:
    with pytest.raises(ValueError):
        index(monkeypatch, video("a", "one", "two")).read(*place)


@pytest.mark.parametrize(
    ("seconds", "said"),
    [
        (10, "right at the start"),
        (65, "about 1 minute in"),
        (725, "about 12 minutes in"),
        (3600, "about 1 hour in"),
        (7500, "about 2 hours and 5 minutes in"),
    ],
)
def test_moments_are_worded_for_speech(seconds, said) -> None:
    assert spoken_moment(seconds) == said
