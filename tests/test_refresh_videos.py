import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import psycopg
import pytest
from requests import HTTPError, Timeout
from youtube_transcript_api import (
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
)
from yt_dlp.utils import DownloadError

import refresh_videos
import transcribe
from hotline import record
from refresh_videos import guest_signs, refresh
from transcribe import TranscriptionError
from videos import KNOWLEDGE, Videos, passages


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
    """A pretend channel: change `tabs`, `captions`, `audio` (an exception is raised) and
    the `bill` for each transcription, read what was asked in `fetched` and `transcribed`."""
    fake = SimpleNamespace(
        tabs={"videos": [entry("a"), entry("b")], "streams": [entry("c")]},
        captions={},
        audio={},
        fetched=[],
        transcribed=[],
        bill=0.001,
    )

    def answer(value):
        if isinstance(value, Exception):
            raise value
        return value

    def fetch(video_id: str) -> list:
        fake.fetched.append(video_id)
        return answer(fake.captions.get(video_id, [[0.0, "hello there"]]))

    def transcribe_audio(video_id: str, title: str, bills: list, max_dollars) -> tuple:
        fake.transcribed.append(video_id)
        bills.append(fake.bill)
        lines = answer(fake.audio.get(video_id, [[0.0, "heard this"]]))
        return lines, "2023-04-05"

    monkeypatch.setattr(refresh_videos, "list_tab", lambda tab: fake.tabs[tab])
    monkeypatch.setattr(refresh_videos, "fetch_captions", fetch)
    monkeypatch.setattr(refresh_videos, "transcribe", transcribe_audio)
    monkeypatch.setattr(refresh_videos, "SECONDS_BETWEEN_FETCHES", 0)
    monkeypatch.setattr(
        refresh_videos.videos,
        "embed_passages",
        lambda title, texts: np.zeros((len(texts), 2)),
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
    assert report(tmp_path)["sources"] == {"captions": 1, "whisper": 0, "gemini": 2}
    assert report(tmp_path)["missing"] == []
    assert video(tmp_path, "c")["source"] == "captions"
    assert video(tmp_path, "a")["source"] == "gemini"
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
    ("captions", "audio", "reason"),
    [
        (
            RequestBlocked("b"),
            DownloadError("HTTP Error 403\nmore"),
            "YouTube refused the captions, "
            "and the audio could not be downloaded: HTTP Error 403",
        ),
        (
            RequestBlocked("b"),
            subprocess.CalledProcessError(1, "ffmpeg"),
            "YouTube refused the captions, and the audio could not be decoded",
        ),
        (
            RequestBlocked("b"),
            TranscriptionError("its times are wrong"),
            "YouTube refused the captions, "
            "and no usable transcript: its times are wrong",
        ),
        (
            NoTranscriptFound("b", ["en"], None),
            [],
            "no captions could be fetched, and no speech found in the audio",
        ),
    ],
)
def test_a_video_that_fails_is_reported_and_retried(
    tmp_path, channel, captions, audio, reason
) -> None:
    channel.captions["b"] = captions
    channel.audio["b"] = audio

    refresh(tmp_path)

    assert saved(tmp_path) == ["a.json", "a.npy", "c.json", "c.npy"]
    [missing] = report(tmp_path)["missing"]
    assert missing == {"id": "b", "title": "Title b", "reason": reason}

    channel.audio.clear()
    refresh(tmp_path)
    assert report(tmp_path)["missing"] == []


def test_a_fault_that_is_not_the_videos_stops_the_run_and_keeps_finished_work(
    tmp_path, channel
) -> None:
    channel.captions["b"] = RequestBlocked("b")
    channel.audio["b"] = HTTPError("402 no credit")

    with pytest.raises(HTTPError, match="no credit"):
        refresh(tmp_path)

    assert saved(tmp_path) == ["c.json", "c.npy"]
    assert report(tmp_path)["indexed"] == 1
    missing = report(tmp_path)["missing"]
    assert [(v["id"], v["reason"]) for v in missing] == [
        ("b", "not reached yet"),
        ("a", "not reached yet"),
    ]


def test_the_spending_limit_leaves_out_the_longest_videos(tmp_path, channel) -> None:
    channel.captions = {i: RequestBlocked(i) for i in "abc"}
    channel.bill = transcribe.DOLLARS_PER_HOUR
    hour = 3600
    channel.tabs = {
        "videos": [entry("a", duration=2 * hour), entry("b", duration=hour)],
        "streams": [entry("c", duration=hour + 60)],
    }

    # Enough for the longest alone, but not after the other two.
    refresh(tmp_path, max_dollars=3.5 * transcribe.DOLLARS_PER_HOUR)

    assert channel.transcribed == ["b", "c"]
    [missing] = report(tmp_path)["missing"]
    assert missing["id"] == "a"
    assert "spending limit" in missing["reason"]


@pytest.fixture
def audio(db, monkeypatch):
    """Audio of `seconds`, with only the download, ffmpeg and the model faked. The model
    gives `replies` in turn: text, a whole reply, or an exception. Payments go to `db`,
    never to a real record that .env.local names."""
    fake = SimpleNamespace(seconds=[600], replies=[], asked=[], folders=[])

    def download(video_id: str, folder) -> tuple:
        fake.folders.append(folder)
        (folder / "audio.webm").write_bytes(b"sound")
        return folder / "audio.webm", "2023-04-05"

    def split(path) -> list[bytes]:
        assert path.exists()
        return [bytes(s * transcribe.BYTES_PER_SECOND) for s in fake.seconds]

    def ask(chunk: bytes, title: str, temperature: float) -> dict:
        fake.asked.append(temperature)
        reply = fake.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            choice = {"finish_reason": "stop", "message": {"content": reply}}
            reply = {"choices": [choice], "usage": {"cost": 0.01}}
        return reply

    monkeypatch.setattr(transcribe, "download_audio", download)
    monkeypatch.setattr(transcribe, "split", split)
    monkeypatch.setattr(transcribe, "ask_model", ask)
    monkeypatch.setattr(transcribe, "RETRY_SECONDS", 0)
    monkeypatch.setattr(transcribe, "REQUESTS_AT_ONCE", 1)
    return fake


def spoken(first: int, seconds: int, word: str = "word") -> str:
    """A transcript with 20 words every 10 seconds."""
    times = range(first, seconds, 10)
    return "\n".join(f"[{t // 60:02}:{t % 60:02}] {f'{word} ' * 20}" for t in times)


def test_refused_captions_end_as_searchable_moments(
    tmp_path, channel, audio, monkeypatch
) -> None:
    audio.seconds = [600, 300]
    audio.replies = [spoken(0, 600, "early"), spoken(0, 300, "late")]
    monkeypatch.setattr(refresh_videos, "transcribe", transcribe.transcribe)
    # The question means what the passage at 640 seconds means.
    monkeypatch.setattr(
        refresh_videos.videos,
        "embed_passages",
        lambda title, texts: np.array(
            [[i == 8] for i in range(len(texts))], np.float16
        ),
    )
    monkeypatch.setattr(refresh_videos.videos, "embed_query", lambda q: np.ones(1))
    channel.tabs = {"videos": [entry("a")], "streams": [entry("s", duration=900)]}
    channel.captions["s"] = RequestBlocked("s")

    refresh(tmp_path, max_dollars=1)

    stream = video(tmp_path, "s")
    assert (stream["source"], stream["kind"]) == ("gemini", "stream")
    assert stream["published"] == "2023-04-05"
    # The second chunk's times count on from the first.
    assert [start for start, _ in stream["lines"]] == [10.0 * i for i in range(90)]
    assert [start for start, _ in passages(stream["lines"])][:2] == [0.0, 80.0]
    hit = Videos.load(tmp_path).search("late", video_id="s")[0]
    assert (hit["video_id"], hit["start_seconds"]) == ("s", 640)
    assert hit["text"].startswith("[Cole Medin:] late")
    assert audio.folders and not any(folder.exists() for folder in audio.folders)


CUT_OFF = {
    "choices": [{"finish_reason": "length", "message": {"content": "[00:00] so so"}}],
    "usage": {"cost": 0.01},
}


@pytest.mark.parametrize(
    "bad",
    [
        CUT_OFF,
        {"error": {"message": "busy"}},
        "no time on this line",
        spoken(0, 600) + "\n[11:00] past the end",
        spoken(0, 600) + "\n[04:00] back in the middle",
        "[09:59] ten minutes in one line",
        "NO SPEECH",
        "[00:00] NO SPEECH",
        Timeout("lost"),
    ],
    ids=lambda bad: str(bad)[-24:],
)
def test_a_bad_transcript_is_asked_for_again(audio, bad) -> None:
    audio.replies = [bad, spoken(0, 600)]

    lines, _ = transcribe.transcribe("a", "Title", [], 1)

    assert len(lines) == 60
    assert audio.asked == [0, 0.3]  # The same request would fail the same way.


def test_bad_transcripts_are_paid_for_and_given_up_on(audio) -> None:
    audio.replies = [CUT_OFF] * transcribe.TRIES
    bills = []

    with pytest.raises(TranscriptionError):
        transcribe.transcribe("a", "Title", bills, 1)

    assert sum(bills) == pytest.approx(0.01 * transcribe.TRIES)
    assert audio.folders and not audio.folders[0].exists()


def test_the_spending_limit_stops_a_video_partway(audio) -> None:
    audio.seconds = [600] * 4
    audio.replies = [spoken(0, 600)] * 4
    bills = []

    with pytest.raises(TranscriptionError, match="spending limit"):
        transcribe.transcribe("a", "Title", bills, max_dollars=0.02)

    assert len(audio.asked) == 2
    assert sum(bills) == pytest.approx(0.02)


def payments(db) -> list[float]:
    rows = db.execute("select usd from transcription_payments order by paid_at")
    return [float(usd) for (usd,) in rows]


def test_a_rejected_transcript_and_its_retry_are_both_recorded(db, audio) -> None:
    unbilled = {"error": {"message": "busy"}}
    audio.replies = [CUT_OFF | {"usage": {"cost": 0.02}}, unbilled, spoken(0, 600)]

    transcribe.transcribe("a", "Title", [], 1)

    assert payments(db) == [0.02, 0.01]


def test_a_run_that_stops_partway_has_recorded_what_it_paid(
    tmp_path, db, channel, audio, monkeypatch
) -> None:
    audio.seconds = [600, 600]
    refused = HTTPError(response=SimpleNamespace(status_code=401))
    audio.replies = [spoken(0, 600), refused]
    monkeypatch.setattr(refresh_videos, "transcribe", transcribe.transcribe)
    channel.captions["a"] = RequestBlocked("a")

    with pytest.raises(HTTPError):
        refresh(tmp_path, max_dollars=1)

    assert payments(db) == [0.01]


def test_a_payment_saved_twice_counts_once(db, audio, monkeypatch) -> None:
    save, tries = record.save_transcription_payment, []

    def lose_the_first_answer(*payment) -> None:
        save(*payment)
        tries.append(payment)
        if len(tries) == 1:
            raise psycopg.OperationalError("connection lost")

    monkeypatch.setattr(record, "save_transcription_payment", lose_the_first_answer)
    audio.replies = [spoken(0, 600)]

    transcribe.transcribe("a", "Title", [], 1)

    assert len(tries) == 2
    assert len(audio.asked) == 1  # Only the save is tried again, not the paid request.
    assert payments(db) == [0.01]


def test_only_a_paid_transcription_needs_the_record(
    tmp_path, channel, audio, monkeypatch
) -> None:
    # Malformed, because only then does psycopg's message repeat the password.
    monkeypatch.setenv("DATABASE_URL", "postgres//u:hunter2@h/db")
    monkeypatch.chdir(tmp_path)  # Away from any real .env.local.
    monkeypatch.setattr(sys, "argv", ["refresh_videos.py"])
    monkeypatch.setattr(refresh_videos, "transcribe", transcribe.transcribe)
    monkeypatch.setattr(
        refresh_videos, "refresh", lambda max_dollars: refresh(tmp_path, max_dollars)
    )
    channel.captions["b"] = RequestBlocked("b")

    with pytest.raises(SystemExit, match="can't record") as stopped:
        refresh_videos.main()

    assert "hunter2" not in stopped.value.code
    assert report(tmp_path)["indexed"] == 1
    assert audio.folders == audio.asked == []


def test_audio_is_split_without_a_sliver_at_the_end(tmp_path, monkeypatch) -> None:
    second = transcribe.BYTES_PER_SECOND

    def ffmpeg(command: list, check: bool) -> None:
        for i, size in enumerate([600 * second, 30 * second, second // 3]):
            (tmp_path / f"chunk{i:04}.mp3").write_bytes(bytes(size))

    monkeypatch.setattr(subprocess, "run", ffmpeg)

    chunks = transcribe.split(tmp_path / "audio.webm")

    assert [len(chunk) // second for chunk in chunks] == [600, 30]


def test_a_silence_heard_every_time_is_real(audio) -> None:
    audio.replies = [spoken(300, 600)] * transcribe.TRIES

    lines, _ = transcribe.transcribe("a", "Title", [], 1)

    assert lines[0][0] == 300.0


def test_a_refused_key_is_not_tried_again(audio) -> None:
    audio.replies = [HTTPError(response=SimpleNamespace(status_code=401))]

    with pytest.raises(HTTPError):
        transcribe.transcribe("a", "Title", [], 1)

    assert len(audio.asked) == 1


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


@pytest.mark.parametrize(
    "video_id",
    [
        "doT2Ngir3KA",
        "6XgSpFdD3EU",
        "63HbCXbc0gM",
        "Mk87sFlUG28",
        "5gUR55_gbzc",
        "8pRc_s2VQIo",
        "BN2ozB7LfvE",
    ],
)
def test_videos_known_to_have_a_guest_look_like_it(video_id) -> None:
    assert guest_signs(video(KNOWLEDGE, video_id)["lines"])


def test_a_sign_of_a_guest_is_timed_and_a_mention_is_not_one() -> None:
    lines = [[0.0, "Welcome."], [4.5, "Hi, thanks for"], [6.0, "having me on."]]

    assert guest_signs(lines) == [(4.5, "for having me")]
    assert guest_signs([[0.0, "Rasmus said in the chat that it works"]]) == []


def test_a_refresh_points_out_new_videos_with_a_likely_guest(
    tmp_path, channel, capsys
) -> None:
    channel.captions["c"] = [[0.0, "Welcome."], [7.0, "Thanks for having me."]]
    channel.captions["b"] = RequestBlocked("b")
    channel.audio["b"] = HTTPError("402 no credit")

    with pytest.raises(HTTPError):
        refresh(tmp_path)  # Stopped early, but the guest is already saved.
    assert '  c Title c: "for having me" at 7 s' in capsys.readouterr().out

    channel.audio.clear()
    refresh(tmp_path)
    assert "Someone other than Cole" not in capsys.readouterr().out


def test_a_refresh_names_only_the_new_live_streams_to_check(
    tmp_path, channel, capsys
) -> None:
    refresh(tmp_path)
    _, listed = capsys.readouterr().out.split("not checked for viewers' chat messages")
    assert "  c Title c\n" in listed
    assert "Title a" not in listed
    assert "Title b" not in listed

    refresh(tmp_path)
    assert "not checked" not in capsys.readouterr().out


def test_streams_nobody_read_for_chat_messages_are_listed(tmp_path, capsys) -> None:
    (tmp_path / "videos").mkdir()
    guest = {"speakers": [[0, "Cole Medin"], [30, "Ada Park, a guest"]]}
    for id_, about in {
        "plain": {"kind": "video"},
        "checked": {"kind": "stream", "chat_checked": True},
        "older": {"kind": "stream", "published": "2025-01-01"},
        "guest": {"kind": "stream", **guest},
    }.items():
        saved = {"id": id_, "title": "Title", "published": "2026-01-01", **about}
        file = tmp_path / "videos" / f"{id_}.json"
        file.write_text(json.dumps(saved), encoding="utf-8")

    refresh_videos.list_unchecked(tmp_path)

    *streams, count = capsys.readouterr().out.splitlines()
    assert streams == ["guest Title", "older Title"]
    assert count.startswith("2 ")


def test_removed_and_renamed_videos_are_brought_up_to_date(tmp_path, channel) -> None:
    refresh(tmp_path)
    speakers = [[0, "Cole Medin"], [30, "Ada Park, a guest"]]
    by_hand = {"speakers": speakers, "chat_checked": True}
    refresh_videos.save(tmp_path / "videos", {**video(tmp_path, "a"), **by_hand})
    channel.fetched.clear()
    channel.tabs = {**channel.tabs, "videos": [entry("a", title="New title")]}
    refresh(tmp_path)

    assert channel.fetched == []
    assert saved(tmp_path) == ["a.json", "a.npy", "c.json", "c.npy"]
    assert video(tmp_path, "a")["title"] == "New title"
    assert video(tmp_path, "a").items() >= by_hand.items()


def test_a_new_video_is_found_by_names_its_transcript_misheard(
    tmp_path, channel, monkeypatch
) -> None:
    monkeypatch.setattr(refresh_videos.videos, "embed_query", lambda q: np.zeros(2))
    filler = " um" * 150  # Makes each part a passage of its own.
    google = [
        [0.0, "We host it on Google Cloud." + filler],
        [60.0, "Google Cloud Code is an extension." + filler],
    ]
    channel.captions["a"] = [
        *google,
        [120.0, "Then I opened cloud"],
        [122.5, "code in a terminal." + filler],
        [180.0, "Ciro has specs." + filler],
    ]

    refresh(tmp_path)

    assert video(tmp_path, "a")["lines"] == [
        *google,
        [120.0, "Then I opened Claude"],
        [122.5, "code in a terminal." + filler],
        [180.0, "Kiro has specs." + filler],
    ]
    index = Videos.load(tmp_path)
    assert index.search("Claude", video_id="a")[0]["start_seconds"] == 120
    assert index.search("Kiro", video_id="a")[0]["start_seconds"] == 180


def test_a_name_misheard_in_a_saved_video_is_corrected(tmp_path, channel) -> None:
    refresh(tmp_path)
    speakers = [[0, "Cole Medin"], [30, "Ada Park, a guest"]]
    # A match across two lines would leave one line fewer than there are times.
    apart = [[7.0, "It meets the requirements."], [9.0, "text files are next"]]
    heard = [[1.5, "Ciro CLI"], *apart]
    old = {**video(tmp_path, "a"), "speakers": speakers, "lines": heard}
    file = tmp_path / "videos" / "a.json"
    file.write_text(json.dumps(old), encoding="utf-8")
    channel.fetched.clear()

    refresh(tmp_path)

    assert channel.fetched == []
    right = [[1.5, "Kiro CLI"], *apart]
    assert video(tmp_path, "a") == {**old, "lines": right}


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
        lambda title, texts: np.ones((len(texts), 2)),
    )
    refresh(tmp_path)

    assert channel.fetched == []
    assert np.load(tmp_path / "videos" / "a.npy").all()
    assert report(tmp_path)["embedding_key"] == "another model"
