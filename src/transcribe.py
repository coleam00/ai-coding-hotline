"""Turns a video's audio into timed lines, for videos whose captions can't be fetched.

The audio goes to a speech-capable model on OpenRouter, which is paid. Each payment is saved
in the shared record, for the public ledger. Runs when the videos are refreshed, never inside
the agent. Needs OPENROUTER_API_KEY, DATABASE_URL, ffmpeg and node.
"""

import base64
import os
import re
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import psycopg
import requests
import yt_dlp
from yt_dlp.networking.impersonate import ImpersonateTarget

from hotline import record

MODEL = "google/gemini-3.5-flash-lite"
DOLLARS_PER_HOUR = 0.09  # Of audio. Measured on videos where nobody stops talking.

CHUNK_SECONDS = 600  # The model loses track of the time in longer audio.
BYTES_PER_SECOND = 4_000  # 32 kbit/s, plenty for speech.
REQUESTS_AT_ONCE = 8
TRIES = 3
RETRY_SECONDS = 5
# Twice what ten minutes of fast speech takes, so a model that repeats itself is cut off.
MAX_TOKENS = 8_000
SLACK_SECONDS = 5  # How far off a time may be and still be used.
LONG_SILENCE_SECONDS = 60

NO_SPEECH = "NO SPEECH"
# Without the length of the recording, the model often counts the time wrong.
PROMPT = f"""Transcribe this recording word for word. Write a new line every 20 words or \
so, each starting with the time its first word is said, as [MM:SS], then a space and the \
words. The recording starts at [00:00] and lasts {{length}}. Write nothing else. If nobody \
speaks, write {NO_SPEECH}. The recording is from a video called "{{title}}". It is about AI \
coding, so expect names like Claude Code, Codex, Archon, Haiku and Opus."""


class TranscriptionError(Exception):
    """The model gave no usable transcript of this recording. The message says why."""


def download_audio(video_id: str, folder: Path) -> tuple[Path, str]:
    """The audio file, and the exact day the video was published."""
    options = {
        "format": "bestaudio",
        "outtmpl": str(folder / "%(id)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
        # Without a browser's fingerprint YouTube refuses some downloads.
        "impersonate": ImpersonateTarget("chrome"),
        "js_runtimes": {"node": {}},
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}")
        path = Path(info["requested_downloads"][0]["filepath"])
    return path, datetime.strptime(info["upload_date"], "%Y%m%d").date().isoformat()


def split(audio: Path) -> list[bytes]:
    """The audio as MP3s of CHUNK_SECONDS each, the last one shorter.

    Leaves out a last one of under a second, which the model refuses as malformed.
    """
    command = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(audio)]
    command += ["-ac", "1", "-ar", "16000", "-b:a", f"{BYTES_PER_SECOND * 8}"]
    command += ["-f", "segment", "-segment_time", str(CHUNK_SECONDS)]
    subprocess.run([*command, str(audio.parent / "chunk%04d.mp3")], check=True)
    chunks = [f.read_bytes() for f in sorted(audio.parent.glob("chunk*.mp3"))]
    return [chunk for chunk in chunks if len(chunk) >= BYTES_PER_SECOND]


def ask_model(chunk: bytes, title: str, temperature: float) -> dict:
    """The model's reply to one chunk, as OpenRouter returns it."""
    audio = {"data": base64.b64encode(chunk).decode(), "format": "mp3"}
    minutes, seconds = divmod(int(len(chunk) / BYTES_PER_SECOND), 60)
    prompt = PROMPT.format(title=title, length=f"{minutes:02}:{seconds:02}")
    content = [
        {"type": "text", "text": prompt},
        {"type": "input_audio", "input_audio": audio},
    ]
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": MAX_TOKENS,
            "temperature": temperature,
            "reasoning": {"effort": "minimal"},
        },
        timeout=300,
    )
    response.raise_for_status()
    return response.json()


def to_lines(text: str, seconds: float) -> list[list]:
    """The timed lines in a transcript of `seconds` of audio.

    Raises TranscriptionError when the times can't be right. The model sometimes repeats
    itself, or loses count and is wrong from there on.
    """
    lines, latest = [], 0
    for line in filter(str.strip, text.replace(NO_SPEECH, "").splitlines()):
        found = re.search(r"(\d+):([0-5]\d)\b\]?\s*(.*)", line)
        if not found:
            raise TranscriptionError("a line has no time")
        start = int(found[1]) * 60 + int(found[2])
        if not latest - SLACK_SECONDS <= start <= seconds + SLACK_SECONDS:
            raise TranscriptionError("its times are wrong")
        latest = max(latest, min(start, int(seconds)))
        if found[3]:
            lines.append([latest, found[3].strip()])
    return lines


def longest_silence(lines: list[list], seconds: float) -> float:
    times = [0, *(start for start, _ in lines), seconds]
    return max(after - before for before, after in pairwise(times))


def read_reply(reply: dict, seconds: float) -> list[list]:
    if not reply.get("choices"):
        raise TranscriptionError("the model gave no answer")
    [choice] = reply["choices"]
    if choice["finish_reason"] != "stop":
        raise TranscriptionError(f"it was cut off: {choice['finish_reason']}")
    return to_lines(choice["message"]["content"] or "", seconds)


def save_payment(dollars: float) -> None:
    payment_id = uuid.uuid4()  # The same on every try, so that it can't count twice.
    for attempt in range(TRIES):
        time.sleep(RETRY_SECONDS * attempt)
        try:
            return record.save_transcription_payment(payment_id, dollars)
        except psycopg.OperationalError:
            if attempt == TRIES - 1:
                raise


def transcribe_chunk(
    chunk: bytes, title: str, bills: list[float], max_dollars: float
) -> list[list]:
    """Raises TranscriptionError when no try gives a usable transcript, or once `bills`
    has reached `max_dollars`. What would fail every chunk, such as a refused key, no
    connection or a payment that can't be saved, comes through as it is."""
    seconds = len(chunk) / BYTES_PER_SECOND
    for attempt in range(TRIES):
        last = attempt == TRIES - 1
        time.sleep(RETRY_SECONDS * attempt)
        if sum(bills) >= max_dollars:
            raise TranscriptionError("the spending limit was reached partway")
        try:
            # Asked the same way again, the model makes the same mistake again.
            reply = ask_model(chunk, title, temperature=0.3 * attempt)
            cost = reply.get("usage", {}).get("cost") or 0
            bills.append(cost)
            if cost > 0:
                save_payment(cost)
            lines = read_reply(reply, seconds)
            # The model may skip minutes of speech. A silence is real if it keeps hearing it.
            if last or longest_silence(lines, seconds) <= LONG_SILENCE_SECONDS:
                return lines
        except (TranscriptionError, requests.RequestException) as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            refused = status in (400, 401, 402, 403, 404)
            if refused or last:
                raise


def transcribe(
    video_id: str, title: str, bills: list[float], max_dollars: float
) -> tuple[list[list], str]:
    """The video's timed lines and publish date. The audio is gone when this returns.

    Adds what each request cost, in dollars, to `bills`, whether or not it was of use.
    Asks for nothing more once they reach `max_dollars`, but up to REQUESTS_AT_ONCE requests
    already sent can still be billed.

    Each payment is also saved in the shared record. Raises psycopg.Error when it can't be
    used, before anything is paid for if that is already so at the start.
    """
    record.check_transcription_payments()
    with tempfile.TemporaryDirectory() as folder:
        audio, published = download_audio(video_id, Path(folder))
        chunks = split(audio)
    with ThreadPoolExecutor(REQUESTS_AT_ONCE) as pool:
        parts = list(
            pool.map(lambda c: transcribe_chunk(c, title, bills, max_dollars), chunks)
        )
    lines = [
        [float(i * CHUNK_SECONDS + start), text]
        for i, part in enumerate(parts)
        for start, text in part
    ]
    return lines, published
