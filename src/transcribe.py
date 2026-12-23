"""Turns a video's audio into timed lines, for videos whose captions can't be fetched.

Runs on a GPU with faster-whisper, never inside the agent. Needs the `transcribe`
dependency group, ffmpeg and node. It takes whichever GPU it is given: on the factory's
desktop that is the GPU guard's choice (.archon/factory/policy/rulings.md).
"""

import functools
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import yt_dlp
from yt_dlp.networking.impersonate import ImpersonateTarget

MODEL = "large-v3"
SAMPLE_RATE = 16_000
WORDS_PER_LINE = 10  # About as long as a caption line, so passages start on time.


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


def decode(audio: Path) -> np.ndarray:
    # Not faster-whisper's own decoder: it breaks on the `av` release the agent uses.
    command = ["ffmpeg", "-v", "error", "-i", str(audio)]
    command += ["-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"]
    raw = subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, np.float32)


@functools.cache
def load_model():
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    model = WhisperModel(MODEL, device="cuda", compute_type="float16")
    return BatchedInferencePipeline(model)


def to_lines(words: list) -> list[list]:
    """Short lines, each with the second its first word is said."""
    lines = []
    for i in range(0, len(words), WORDS_PER_LINE):
        line = words[i : i + WORDS_PER_LINE]
        text = "".join(word.word for word in line).strip()
        lines.append([round(float(line[0].start), 1), text])
    return lines


def transcribe(video_id: str) -> tuple[list[list], str]:
    """The video's timed lines and publish date. The audio is gone when this returns."""
    with tempfile.TemporaryDirectory() as folder:
        audio, published = download_audio(video_id, Path(folder))
        samples = decode(audio)
    segments, _ = load_model().transcribe(
        samples, language="en", word_timestamps=True, batch_size=8
    )
    return to_lines([word for s in segments for word in s.words]), published
