import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from youtube_transcript_api import (
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
)
from yt_dlp.utils import DownloadError

import refresh_videos
import transcribe
from refresh_videos import refresh
from videos import Videos, passages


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
    """A pretend channel: change `tabs`, `captions` and `audio` (an exception is raised),
    read what was asked in `fetched` and `transcribed`."""
    fake = SimpleNamespace(
        tabs={"videos": [entry("a"), entry("b")], "streams": [entry("c")]},
        captions={},
        audio={},
        fetched=[],
        transcribed=[],
    )

    def answer(value):
        if isinstance(value, Exception):
            raise value
        return value

    def fetch(video_id: str) -> list:
        fake.fetched.append(video_id)
        return answer(fake.captions.get(video_id, [[0.0, "hello there"]]))

    def transcribe_audio(video_id: str) -> tuple:
        fake.transcribed.append(video_id)
        lines = answer(fake.audio.get(video_id, [[0.0, "heard this"]]))
        return lines, "2023-04-05"

    monkeypatch.setattr(refresh_videos, "list_tab", lambda tab: fake.tabs[tab])
    monkeypatch.setattr(refresh_videos, "fetch_captions", fetch)
    monkeypatch.setattr(refresh_videos, "transcribe", transcribe_audio)
    monkeypatch.setattr(refresh_videos, "SECONDS_BETWEEN_FETCHES", 0)
    monkeypatch.setattr(
        refresh_videos.videos,
        "embed_passages",
        lambda texts: np.zeros((len(texts), 2)),
    )
    return fake


def saved(folder) -> list[str]:
    return sorted(file.name for file in (folder / "videos").iterdir())


def video(folder, video_id: str) -> dict:
    text = (folder / "videos" / f"{video_id}.json").read_text(encoding="utf-8")
    return json.loads(text)


def report(folder) -> dict:
    return json.loads((folder / "coverage.json").read_text(encoding="utf-8"))


def test_a_second_run_fetches_only_what_is_new(tmp_path, channel) -> None:
    refresh(tmp_path)
    assert channel.fetched == ["c", "b", "a"]

    channel.fetched.clear()
    channel.tabs = {**channel.tabs, "videos": [entry("d"), entry("a"), entry("b")]}
    refresh(tmp_path)

    assert channel.fetched == ["d"]
    assert saved(tmp_path) == [f"{i}.{x}" for i in "abcd" for x in ("json", "npy")]
    assert report(tmp_path)["indexed"] == 4


def test_after_a_block_the_rest_is_transcribed(tmp_path, channel) -> None:
    channel.captions["b"] = RequestBlocked("b")

    refresh(tmp_path)

    assert channel.fetched == ["c", "b"]  # Asking again would prolong the block.
    assert channel.transcribed == ["b", "a"]
    assert report(tmp_path)["sources"] == {"captions": 1, "whisper": 2}
    assert report(tmp_path)["missing"] == []
    assert video(tmp_path, "c")["source"] == "captions"
    assert video(tmp_path, "a")["source"] == "whisper"
    assert video(tmp_path, "a")["published"] == "2023-04-05"


@pytest.mark.parametrize(
    "captions", [NoTranscriptFound("b", ["en"], None), TranscriptsDisabled("b"), []]
)
def test_a_video_without_captions_is_transcribed(tmp_path, channel, captions) -> None:
    channel.captions["b"] = captions

    refresh(tmp_path)

    assert channel.fetched == ["c", "b", "a"]
    assert channel.transcribed == ["b"]
    assert report(tmp_path)["indexed"] == 3


@pytest.mark.parametrize(
    ("audio", "reason"),
    [
        (
            DownloadError("HTTP Error 403\nmore"),
            "could not be downloaded: HTTP Error 403",
        ),
        (subprocess.CalledProcessError(1, "ffmpeg"), "could not be decoded"),
        ([], "no speech found"),
    ],
)
def test_a_video_that_fails_is_reported_and_retried(
    tmp_path, channel, audio, reason
) -> None:
    channel.captions["b"] = RequestBlocked("b")
    channel.audio["b"] = audio

    refresh(tmp_path)

    assert saved(tmp_path) == ["a.json", "a.npy", "c.json", "c.npy"]
    [missing] = report(tmp_path)["missing"]
    assert missing["id"] == "b"
    assert reason in missing["reason"]
    assert "more" not in missing["reason"]

    channel.audio.clear()
    refresh(tmp_path)
    assert report(tmp_path)["missing"] == []


def test_a_machine_fault_stops_the_run_and_keeps_finished_work(
    tmp_path, channel
) -> None:
    channel.captions["b"] = RequestBlocked("b")
    channel.audio["b"] = RuntimeError("CUDA failed")

    with pytest.raises(RuntimeError, match="CUDA failed"):
        refresh(tmp_path)

    assert saved(tmp_path) == ["c.json", "c.npy"]
    assert report(tmp_path)["indexed"] == 1
    missing = report(tmp_path)["missing"]
    assert [(v["id"], v["reason"]) for v in missing] == [
        ("b", "not reached yet"),
        ("a", "not reached yet"),
    ]


def test_refused_captions_end_as_searchable_moments(
    tmp_path, channel, monkeypatch
) -> None:
    """The real path from audio to search, with only the download, ffmpeg, the speech
    model and the embedding model faked."""
    folders = []

    def download(video_id: str, folder) -> tuple:
        folders.append(folder)
        (folder / "audio.webm").write_bytes(b"sound")
        return folder / "audio.webm", "2023-04-05"

    # One word a second. Segments are far longer than a line, as real ones are.
    words = [SimpleNamespace(word=f" w{i}", start=np.float64(i)) for i in range(300)]
    segments = [SimpleNamespace(words=words[:170]), SimpleNamespace(words=words[170:])]
    model = SimpleNamespace(transcribe=lambda samples, **options: (segments, None))
    monkeypatch.setattr(transcribe, "download_audio", download)
    monkeypatch.setattr(transcribe, "decode", lambda audio: audio.read_bytes())
    monkeypatch.setattr(transcribe, "load_model", lambda: model)
    monkeypatch.setattr(refresh_videos, "transcribe", transcribe.transcribe)
    monkeypatch.setattr(
        refresh_videos.videos,
        "embed_passages",
        lambda texts: np.eye(2)[: len(texts)],
    )
    monkeypatch.setattr(
        refresh_videos.videos, "embed_query", lambda query: np.array([0.0, 1.0])
    )
    channel.tabs = {"videos": [entry("a")], "streams": [entry("s")]}
    channel.captions["s"] = RequestBlocked("s")

    refresh(tmp_path)

    stream = video(tmp_path, "s")
    assert (stream["source"], stream["kind"]) == ("whisper", "stream")
    assert stream["published"] == "2023-04-05"
    assert stream["lines"][1] == [10.0, "w10 w11 w12 w13 w14 w15 w16 w17 w18 w19"]
    assert [start for start, _ in passages(stream["lines"])] == [0.0, 150.0]
    hit = Videos.load(tmp_path).search("w200", video_id="s")[0]
    assert (hit["video_id"], hit["start_seconds"]) == ("s", 150)
    assert len(folders) == 2
    assert not any(folder.exists() for folder in folders)


def test_the_audio_is_deleted_when_it_cannot_be_decoded(monkeypatch) -> None:
    folders = []

    def download(video_id: str, folder) -> tuple:
        folders.append(folder)
        (folder / "audio.webm").write_bytes(b"not sound")
        return folder / "audio.webm", "2023-04-05"

    def decode(audio):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr(transcribe, "download_audio", download)
    monkeypatch.setattr(transcribe, "decode", decode)

    with pytest.raises(subprocess.CalledProcessError):
        transcribe.transcribe("a")

    assert folders and not folders[0].exists()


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
    assert video(tmp_path, "a")["title"] == "New title"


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
