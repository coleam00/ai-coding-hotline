"""Builds and refreshes knowledge/ from Cole Medin's public YouTube channel.

    uv run src/refresh_videos.py [--keep-trying]

Lists every public video and live stream (no Shorts), fetches captions for the ones not
saved yet, embeds them, and writes knowledge/coverage.json. Safe to stop and run again.
YouTube blocks an address that asks for many captions: the command then stops asking,
and carries on from there next time, or by itself every half hour with --keep-trying.
"""

import argparse
import json
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import requests
import yt_dlp
from youtube_transcript_api import (
    AgeRestricted,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
    YouTubeTranscriptApiException,
)

import videos

CHANNEL = "https://www.youtube.com/@ColeMedin"
# Shorts live in a tab of their own, so they never show up in these.
TABS = {"videos": "video", "streams": "stream"}
ENGLISH = ["en", "en-US", "en-GB"]

SECONDS_BETWEEN_FETCHES = 10
BLOCK_WAIT_SECONDS = 30 * 60

BLOCKED = "not fetched yet: YouTube blocked requests"
REASONS = {
    NoTranscriptFound: "no English captions",
    TranscriptsDisabled: "captions are turned off",
    AgeRestricted: "age-restricted",
}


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


def fetch_lines(video_id: str) -> list[list]:
    captions = YouTubeTranscriptApi().fetch(video_id, languages=ENGLISH)
    lines = [[round(c.start, 1), " ".join(c.text.split())] for c in captions]
    return [line for line in lines if line[1]]


def save(folder: Path, video: dict) -> None:
    """The vectors go first: a video counts as saved once its .json is there."""
    texts = [text for _, text in videos.passages(video["lines"])]
    np.save(folder / f"{video['id']}.npy", videos.embed_passages(texts))
    lines = ",\n".join(json.dumps(line, ensure_ascii=False) for line in video["lines"])
    about = {key: value for key, value in video.items() if key != "lines"}
    head = json.dumps(about, ensure_ascii=False, indent=0)[:-2]
    (folder / f"{video['id']}.json").write_text(
        f'{head},\n"lines": [\n{lines}\n]\n}}\n', encoding="utf-8", newline="\n"
    )


def update_saved(folder: Path, eligible: dict[str, dict], key_changed: bool) -> None:
    """Drops videos that left the channel, and embeds again what no longer matches."""
    for file in folder.glob("*.json"):
        listed = eligible.get(file.stem)
        if listed is None:
            print(f"removing {file.stem}: no longer a public video on the channel")
            file.unlink()
            file.with_suffix(".npy").unlink(missing_ok=True)
            continue
        video = json.loads(file.read_text(encoding="utf-8"))
        if key_changed or video["title"] != listed["title"]:
            save(folder, {**video, "title": listed["title"]})


def write_report(knowledge: Path, eligible, ineligible, failed: dict) -> dict:
    saved = {file.stem for file in (knowledge / "videos").glob("*.json")}
    report = {
        "refreshed_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "embedding_key": videos.EMBEDDING_KEY,
        "eligible": len(eligible),
        "indexed": len(saved),
        "ineligible": ineligible,
        "missing": [
            {
                "id": video["id"],
                "title": video["title"],
                "reason": failed.get(video["id"], BLOCKED),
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


def refresh(knowledge: Path = videos.KNOWLEDGE, keep_trying: bool = False) -> bool:
    """Returns whether every eligible video was asked for, so False after a block."""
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
    print(f"{len(eligible)} eligible videos, {len(waiting)} to fetch", flush=True)
    failed, fetched = {}, 0
    while waiting:
        video = waiting[0]
        try:
            lines = fetch_lines(video["id"])
        except RequestBlocked:
            write_report(knowledge, eligible, ineligible, failed)
            print(f"blocked by YouTube, {len(waiting)} still to fetch", flush=True)
            if not keep_trying:
                break
            time.sleep(BLOCK_WAIT_SECONDS)
            continue
        except (YouTubeTranscriptApiException, requests.RequestException) as error:
            name = type(error).__name__
            failed[video["id"]] = REASONS.get(type(error), f"fetch failed: {name}")
        else:
            if lines:
                save(folder, {**video, "lines": lines})
                fetched += 1
                print(f"saved {video['id']} {video['title']}", flush=True)
            else:
                failed[video["id"]] = "captions are empty"
        waiting.pop(0)
        if waiting:
            time.sleep(SECONDS_BETWEEN_FETCHES * random.uniform(0.8, 1.5))

    report = write_report(knowledge, eligible, ineligible, failed)
    print(
        f"{fetched} new, {report['indexed']} of {report['eligible']} videos indexed, "
        f"{len(ineligible)} ineligible, {len(report['missing'])} missing"
    )
    for video in [*ineligible, *report["missing"]]:
        print(f"  {video['id']} {video.get('title', '')}: {video['reason']}")
    return not waiting


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--keep-trying",
        action="store_true",
        help="when YouTube blocks requests, wait half an hour and carry on",
    )
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(0 if refresh(keep_trying=parser.parse_args().keep_trying) else 1)
