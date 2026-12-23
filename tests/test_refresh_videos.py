import json
from types import SimpleNamespace

import numpy as np
import pytest

import refresh_videos
from refresh_videos import NoTranscriptFound, RequestBlocked, refresh


def entry(video_id: str, **extra) -> dict:
    # Later letters are newer.
    return {
        "id": video_id,
        "title": f"Title {video_id}",
        "timestamp": 1_790_000_000 + ord(video_id) * 86_400,
        "duration": 60,
        **extra,
    }


@pytest.fixture
def channel(monkeypatch):
    """A pretend channel: change `tabs` and `errors`, read what was asked in `fetched`."""
    fake = SimpleNamespace(
        tabs={"videos": [entry("a"), entry("b")], "streams": [entry("c")]},
        errors={},
        fetched=[],
    )

    def fetch(video_id: str) -> list:
        fake.fetched.append(video_id)
        if video_id in fake.errors:
            raise fake.errors[video_id]
        return [[0.0, "hello there"]]

    monkeypatch.setattr(refresh_videos, "list_tab", lambda tab: fake.tabs[tab])
    monkeypatch.setattr(refresh_videos, "fetch_lines", fetch)
    monkeypatch.setattr(refresh_videos, "SECONDS_BETWEEN_FETCHES", 0)
    monkeypatch.setattr(
        refresh_videos.videos,
        "embed_passages",
        lambda texts: np.zeros((len(texts), 2)),
    )
    return fake


def saved(folder) -> list[str]:
    return sorted(file.name for file in (folder / "videos").iterdir())


def report(folder) -> dict:
    return json.loads((folder / "coverage.json").read_text(encoding="utf-8"))


def test_a_second_run_fetches_only_what_is_new(tmp_path, channel) -> None:
    assert refresh(tmp_path)
    assert channel.fetched == ["c", "b", "a"]

    channel.fetched.clear()
    channel.tabs = {**channel.tabs, "videos": [entry("d"), entry("a"), entry("b")]}
    assert refresh(tmp_path)

    assert channel.fetched == ["d"]
    assert saved(tmp_path) == [f"{i}.{x}" for i in "abcd" for x in ("json", "npy")]
    assert report(tmp_path)["indexed"] == 4


def test_a_block_stops_at_once_and_keeps_finished_work(tmp_path, channel) -> None:
    channel.errors["b"] = RequestBlocked("b")

    assert not refresh(tmp_path)

    assert channel.fetched == ["c", "b"]
    assert saved(tmp_path) == ["c.json", "c.npy"]
    missing = report(tmp_path)["missing"]
    assert [video["id"] for video in missing] == ["b", "a"]
    assert {video["reason"] for video in missing} == {refresh_videos.BLOCKED}


def test_missing_captions_are_reported_and_retried(tmp_path, channel) -> None:
    channel.errors["b"] = NoTranscriptFound("b", ["en"], None)
    assert refresh(tmp_path)
    assert report(tmp_path)["missing"] == [
        {"id": "b", "title": "Title b", "reason": "no English captions"}
    ]

    channel.errors.clear()
    assert refresh(tmp_path)
    assert report(tmp_path)["missing"] == []


def test_private_and_unfinished_videos_are_left_out(tmp_path, channel) -> None:
    channel.tabs = {
        "videos": [entry("a"), entry("m", availability="subscriber_only")],
        "streams": [entry("u", live_status="is_upcoming")],
    }
    refresh(tmp_path)

    assert channel.fetched == ["a"]
    assert {v["id"]: v["reason"] for v in report(tmp_path)["ineligible"]} == {
        "m": "not public: subscriber_only",
        "u": "not finished yet: is_upcoming",
    }


def test_removed_and_renamed_videos_are_brought_up_to_date(tmp_path, channel) -> None:
    refresh(tmp_path)
    channel.fetched.clear()
    channel.tabs = {**channel.tabs, "videos": [entry("a", title="New title")]}
    refresh(tmp_path)

    assert channel.fetched == []
    assert saved(tmp_path) == ["a.json", "a.npy", "c.json", "c.npy"]
    text = (tmp_path / "videos" / "a.json").read_text(encoding="utf-8")
    assert json.loads(text)["title"] == "New title"


def test_a_failed_listing_deletes_nothing(tmp_path, channel) -> None:
    refresh(tmp_path)
    before = saved(tmp_path)
    channel.tabs = {**channel.tabs, "streams": []}

    with pytest.raises(RuntimeError):
        refresh(tmp_path)

    assert saved(tmp_path) == before


def test_a_partly_loaded_listing_is_an_error(monkeypatch) -> None:
    asked = {}

    class YoutubeDL:
        def __init__(self, options) -> None:
            asked.update(options)

        def __enter__(self):
            return self

        def __exit__(self, *_) -> None:
            pass

        def extract_info(self, url, download) -> dict:
            return {"entries": []}

    monkeypatch.setattr(refresh_videos.yt_dlp, "YoutubeDL", YoutubeDL)
    refresh_videos.list_tab("videos")

    assert asked["extractor_args"]["youtube"] == {"raise_incomplete_data": [""]}


def test_changing_the_model_embeds_again_without_fetching(
    tmp_path, channel, monkeypatch
) -> None:
    refresh(tmp_path)
    channel.fetched.clear()
    monkeypatch.setattr(refresh_videos.videos, "EMBEDDING_KEY", "another model")
    monkeypatch.setattr(
        refresh_videos.videos,
        "embed_passages",
        lambda texts: np.ones((len(texts), 2)),
    )
    refresh(tmp_path)

    assert channel.fetched == []
    assert np.load(tmp_path / "videos" / "a.npy").all()
    assert report(tmp_path)["embedding_key"] == "another model"
