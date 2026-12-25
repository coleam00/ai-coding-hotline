"""Builds and refreshes knowledge/ from Cole Medin's public YouTube channel.

    uv run src/refresh_videos.py [--max-dollars 0.2]
    uv run src/refresh_videos.py --unchecked

Lists every public video and live stream (no Shorts), gets the text of the ones not
saved yet, embeds it, and writes knowledge/coverage.json. The text is YouTube's captions,
or a paid transcription of the audio when there are none to be had: YouTube blocks an
address that asks for many captions. Safe to stop and run again.

A run pays for about two hours of new video. A longer live stream takes a higher
--max-dollars. Paying for any needs DATABASE_URL, because the public ledger shows the cost.

With --unchecked it fetches nothing. It lists the saved live streams that nobody has read
for viewers' chat messages yet (see the README).
"""

import argparse
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psycopg
import requests
import yt_dlp
from dotenv import load_dotenv
from youtube_transcript_api import (
    RequestBlocked,
    YouTubeTranscriptApi,
    YouTubeTranscriptApiException,
)

import videos
from transcribe import DOLLARS_PER_HOUR, TranscriptionError, transcribe

CHANNEL = "https://www.youtube.com/@ColeMedin"
# Shorts live in a tab of their own, so they never show up in these.
TABS = {"videos": "video", "streams": "stream"}
ENGLISH = ["en", "en-US", "en-GB"]
# Where a video's text can come from. "whisper" is a local transcription, no longer made.
SOURCES = ("captions", "whisper", "gemini")

SECONDS_BETWEEN_FETCHES = 10
MAX_DOLLARS = 0.2  # For one run. About two hours of video.

# What gets said when someone other than Cole is in a video, or in a clip he plays. Some
# videos with only Cole match too: a wasted look costs less than a missed guest.
GUEST_PHRASES = re.compile(
    r"\b(?:for having (?:me|us)|introduce (?:yourself|himself|herself)|interview with"
    r"|(?:special|my|a) guest|have you on|(?:thanks|back to you),? cole"
    r"|(?:check out|play|watch) this clip)\b",
    re.IGNORECASE,
)


def list_tab(tab: str) -> list[dict]:
    options = {
        "extract_flat": True,
        "quiet": True,
        "extractor_args": {
            "youtubetab": {"approximate_date": [""]},
            # Without this, a page that fails to load is only a warning, and the videos
            # on it would look like they had left the channel.
            "youtube": {"raise_incomplete_data": [""]},
        },
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        return list(ydl.extract_info(f"{CHANNEL}/{tab}", download=False)["entries"])


def list_channel() -> tuple[dict[str, dict], list[dict]]:
    """Every eligible video by id, newest first, and the ones left out with the reason.

    Raises when a tab can't be listed in full: a video missing from the list is removed
    from the knowledge base, so half a list must never look like a whole one.
    """
    eligible, ineligible = {}, {}
    for tab, kind in TABS.items():
        entries = list_tab(tab)
        if not entries:
            raise RuntimeError(f"YouTube listed nothing under /{tab}")
        for entry in entries:
            reason = None
            if entry.get("availability") not in (None, "public"):
                reason = f"not public: {entry['availability']}"
            elif entry.get("live_status") in ("is_upcoming", "is_live"):
                reason = f"not finished yet: {entry['live_status']}"
            if reason:
                ineligible[entry["id"]] = {"id": entry["id"], "reason": reason}
                continue
            # Worked out from "1 month ago", so up to weeks off. Good for putting videos
            # in order, never for telling anyone a date.
            published = datetime.fromtimestamp(entry["timestamp"], UTC)
            eligible[entry["id"]] = {
                "id": entry["id"],
                "title": entry["title"],
                "kind": kind,
                "published": published.date().isoformat(),
                "duration": entry["duration"],
            }
    newest_first = sorted(
        eligible.values(), key=lambda video: video["published"], reverse=True
    )
    return {video["id"]: video for video in newest_first}, list(ineligible.values())


def fetch_captions(video_id: str) -> list[list]:
    captions = YouTubeTranscriptApi().fetch(video_id, languages=ENGLISH)
    lines = [[round(c.start, 1), " ".join(c.text.split())] for c in captions]
    return [line for line in lines if line[1]]


class NoTextError(Exception):
    """The audio didn't give this video's text either. The message says why."""


def fetch_transcription(video: dict, bills: list[float], max_dollars: float) -> dict:
    """Raises NoTextError for what is wrong with this one video. A refused key or a missing
    program would fail every video, so those come through as they are and stop the run."""
    if sum(bills) + video["duration"] / 3600 * DOLLARS_PER_HOUR > max_dollars:
        raise NoTextError("transcribing it would pass the spending limit")
    try:
        lines, published = transcribe(video["id"], video["title"], bills, max_dollars)
    except yt_dlp.utils.DownloadError as error:
        reason = str(error).splitlines()[0]
        raise NoTextError(f"the audio could not be downloaded: {reason}") from error
    except subprocess.CalledProcessError as error:
        raise NoTextError("the audio could not be decoded") from error
    except TranscriptionError as error:
        raise NoTextError(f"no usable transcript: {error}") from error
    if not lines:
        raise NoTextError("no speech found in the audio")
    # The channel listing only knows roughly when a video came out.
    return {"source": "gemini", "published": published, "lines": lines}


def guest_signs(lines: list) -> list[tuple[float, str]]:
    """Phrases that suggest someone other than Cole speaks, and when each is said. Only
    a hint: whoever reads the transcript decides, and writes the video's `speakers`."""
    text, starts = "", []
    for seconds, words in lines:
        starts.append((len(text), seconds))
        text += f"{words} "
    return [
        (max(start for start in starts if start[0] <= found.start())[1], found.group())
        for found in GUEST_PHRASES.finditer(text)
    ]


def chat_unchecked(video: dict) -> bool:
    """Whether nobody has read this live stream for viewers' chat messages. Whoever does
    writes `chat_checked` in its file. `speakers` alone can be there for a guest."""
    return video["kind"] == "stream" and not video.get("chat_checked")


def list_unchecked(knowledge: Path = videos.KNOWLEDGE) -> None:
    files = (knowledge / "videos").glob("*.json")
    saved = [json.loads(file.read_text(encoding="utf-8")) for file in files]
    unchecked = [video for video in saved if chat_unchecked(video)]
    unchecked.sort(key=lambda video: video["published"], reverse=True)
    for video in unchecked:
        print(f"{video['id']} {video['title']}")
    print(f"{len(unchecked)} live streams not checked for viewers' chat messages")


def correct_lines(lines: list) -> list[list]:
    """The lines with misheard names put right. Joined first: a name can run from one line
    into the next."""
    text = videos.correct_names("\n".join(words for _, words in lines))
    return [
        [seconds, words]
        for (seconds, _), words in zip(lines, text.split("\n"), strict=True)
    ]


def save(folder: Path, video: dict) -> None:
    """The vectors go first: a video counts as saved once its .json is there."""
    video = {**video, "lines": correct_lines(video["lines"])}
    texts = [text for _, text in videos.passages(video["lines"])]
    np.save(folder / f"{video['id']}.npy", videos.embed_passages(video["title"], texts))
    lines = ",\n".join(json.dumps(line, ensure_ascii=False) for line in video["lines"])
    about = {key: value for key, value in video.items() if key != "lines"}
    head = json.dumps(about, ensure_ascii=False, indent=0)[:-2]
    (folder / f"{video['id']}.json").write_text(
        f'{head},\n"lines": [\n{lines}\n]\n}}\n', encoding="utf-8", newline="\n"
    )


def update_saved(folder: Path, eligible: dict[str, dict], key_changed: bool) -> None:
    """Drops videos that left the channel, and saves again what no longer matches: the
    title, what the vectors were made with, or a name that is now known to be misheard."""
    for file in folder.glob("*.json"):
        listed = eligible.get(file.stem)
        if listed is None:
            print(f"removing {file.stem}: no longer a public video on the channel")
            file.unlink()
            file.with_suffix(".npy").unlink(missing_ok=True)
            continue
        video = json.loads(file.read_text(encoding="utf-8"))
        if (
            key_changed
            or video["title"] != listed["title"]
            or video["lines"] != correct_lines(video["lines"])
        ):
            save(folder, {**video, "title": listed["title"]})


def write_report(knowledge: Path, eligible, ineligible, failed: dict) -> dict:
    files = (knowledge / "videos").glob("*.json")
    saved = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in files}
    sources = Counter(video["source"] for video in saved.values())
    report = {
        "refreshed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "embedding_key": videos.EMBEDDING_KEY,
        "eligible": len(eligible),
        "indexed": len(saved),
        "sources": {source: sources[source] for source in SOURCES},
        "ineligible": ineligible,
        "missing": [
            {
                "id": video["id"],
                "title": video["title"],
                "reason": failed.get(video["id"], "not reached yet"),
            }
            for video in eligible.values()
            if video["id"] not in saved
        ],
    }
    (knowledge / "coverage.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def refresh(
    knowledge: Path = videos.KNOWLEDGE, max_dollars: float = MAX_DOLLARS
) -> None:
    """Asks for no more transcriptions once they have cost `max_dollars`."""
    folder = knowledge / "videos"
    folder.mkdir(parents=True, exist_ok=True)
    eligible, ineligible = list_channel()

    coverage = knowledge / "coverage.json"
    old_key = (
        coverage.exists()
        and json.loads(coverage.read_text(encoding="utf-8"))["embedding_key"]
    )
    update_saved(folder, eligible, key_changed=old_key != videos.EMBEDDING_KEY)

    waiting = [
        video
        for video in eligible.values()
        if not (folder / f"{video['id']}.json").exists()
    ]
    # Shortest first, so that the spending limit covers as many videos as it can.
    waiting.sort(key=lambda video: video["duration"])
    print(f"{len(eligible)} eligible videos, {len(waiting)} to fetch", flush=True)
    failed, bills, blocked = {}, [], False
    likely_guests, new_streams = [], []
    try:
        for i, video in enumerate(waiting):
            if i and not blocked:
                time.sleep(SECONDS_BETWEEN_FETCHES * random.uniform(0.8, 1.5))
            lines = []
            if not blocked:
                try:
                    lines = fetch_captions(video["id"])
                except RequestBlocked:
                    blocked = True
                    print("YouTube refuses captions, transcribing instead", flush=True)
                except (YouTubeTranscriptApiException, requests.RequestException):
                    pass  # This video has none to be had, whatever the reason.
            try:
                text = (
                    {"source": "captions", "lines": lines}
                    if lines
                    else fetch_transcription(video, bills, max_dollars)
                )
            except NoTextError as reason:
                captions = (
                    "YouTube refused the captions"
                    if blocked
                    else "no captions could be fetched"
                )
                failed[video["id"]] = f"{captions}, and {reason}"
                print(f"missing {video['id']}: {failed[video['id']]}", flush=True)
                continue
            save(folder, {**video, **text})
            print(f"saved {video['id']} {video['title']}", flush=True)
            if signs := guest_signs(text["lines"]):
                likely_guests.append((video, signs))
            if chat_unchecked(video):
                new_streams.append(video)
    finally:
        report = write_report(knowledge, eligible, ineligible, failed)
        print(f"transcriptions cost ${sum(bills):.4f}", flush=True)
        if likely_guests:
            print(
                "Someone other than Cole may speak in these new videos. Read them and add "
                "`speakers` (see the README). Until then Juno credits every word to Cole:"
            )
        for video, signs in likely_guests:
            heard = ", ".join(f'"{words}" at {at:g} s' for at, words in signs[:3])
            print(f"  {video['id']} {video['title']}: {heard}", flush=True)
        if new_streams:
            print(
                "These new live streams are not checked for viewers' chat messages. Read "
                "them and mark the messages (see the README). --unchecked lists all such "
                "streams:"
            )
        for video in new_streams:
            print(f"  {video['id']} {video['title']}", flush=True)

    print(
        f"{len(waiting) - len(failed)} new, "
        f"{report['indexed']} of {report['eligible']} videos indexed, "
        f"{len(ineligible)} ineligible, {len(report['missing'])} missing"
    )
    for video in [*ineligible, *report["missing"]]:
        print(f"  {video['id']} {video.get('title', '')}: {video['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--max-dollars",
        type=float,
        default=MAX_DOLLARS,
        help="stop transcribing before a run costs more than this",
    )
    parser.add_argument(
        "--unchecked",
        action="store_true",
        help="only list the live streams not checked for viewers' chat messages",
    )
    sys.stdout.reconfigure(encoding="utf-8")
    args = parser.parse_args()
    if args.unchecked:
        list_unchecked()
        return
    load_dotenv(".env.local")
    try:
        refresh(max_dollars=args.max_dollars)
    except psycopg.Error as error:
        sys.exit(
            f"Stopped: can't record what transcribing costs ({type(error).__name__}). "
            "Check that DATABASE_URL is set and reachable, and that hotline.setup_db "
            "has run. If a transcription had started, its last payments may be missing "
            "from the ledger."
        )


if __name__ == "__main__":
    main()
