"""Juno's knowledge base: the words of Cole Medin's public YouTube videos.

`refresh_videos.py` writes knowledge/ and this module reads it: how a video's words become
passages, which embedding model reads them, and how they are searched. Run it to check
that the index and the model are really there, and how fast search is:

    uv run src/videos.py
"""

import functools
import json
import re
import sqlite3
import threading
import time
from datetime import date
from pathlib import Path

import numpy as np

KNOWLEDGE = Path(__file__).parent.parent / "knowledge"

MODEL = "BAAI/bge-small-en-v1.5"
PASSAGE_WORDS = 150  # Roughly 40 to 60 seconds of speech.
# How much of its video's title each passage's vector carries. Enough to tell what a loose
# passage is about. More made the passages of a video look alike, and hid the right one.
TITLE_WEIGHT = 0.15
# Similarity taken off a passage for each year its video is older than the newest one, so
# that of two that fit about equally, the one about today's tools wins. It stops growing at
# the limit, because every bit of it also hides an old video from a caller who asks about
# that one. These are the smallest that find everything in tests/test_known_answers.py: 0.03
# a year, or a limit of 1 year, loses the current Archon.
AGE_PENALTY = 0.04
AGE_LIMIT_YEARS = 1.25
# A video this much older than the newest one may show things that are gone by now.
OLD_YEARS = 1
# What stored vectors were made with. A refresh embeds everything again when it changes.
EMBEDDING_KEY = f"{MODEL}, {PASSAGE_WORDS}-word passages, {TITLE_WEIGHT} of the title"
# The model was trained to find passages for questions that start like this.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

HITS = 5
HITS_PER_VIDEO = 2
READ_SECONDS = 4 * 60

# Words that carry no topic. Left in, they decide the keyword ranking on their own.
COMMON_WORDS = frozenset(
    """a about all an and any anything are as at be but by can cole could did do does for
    from get give had has have he her him his how i if in into is it its just me my no
    not of on or our s say said says should so some t tell than that the their them then
    there they think thinks this to too us use video videos was we were what when where
    which who why will with would you your""".split()  # noqa: SIM905
)


def passages(lines: list) -> list[tuple[float, str]]:
    """Joins caption lines into passages, each starting when its first line is said.

    A short ending joins the passage before it: alone, a few closing words match anything.
    """
    result = []
    start, words = None, []
    for seconds, text in lines:
        if start is None:
            start = seconds
        words += text.split()
        if len(words) >= PASSAGE_WORDS:
            result.append((start, " ".join(words)))
            start, words = None, []
    if result and len(words) < PASSAGE_WORDS / 2:
        before, text = result.pop()
        result.append((before, " ".join([text, *words])))
    elif words:
        result.append((start, " ".join(words)))
    return result


@functools.cache
def _model(threads: int):
    from fastembed import TextEmbedding  # Slow to import, so only when it is used.

    return TextEmbedding(MODEL, threads=threads)


def embed_passages(title: str, texts: list[str]) -> np.ndarray:
    about, *vectors = _model(threads=4).embed([title, *texts], batch_size=32)
    return (np.array(vectors) + TITLE_WEIGHT * about).astype(np.float16)


def embed_query(query: str) -> np.ndarray:
    return next(iter(_model(threads=2).query_embed([QUERY_PREFIX + query])))


def spoken_moment(seconds: float) -> str:
    """How Juno says a timestamp out loud, so the LLM never does the arithmetic."""
    minutes = round(seconds / 60)
    if minutes < 1:
        return "right at the start"
    hours, minutes = divmod(minutes, 60)
    parts = [
        f"{count} {unit}{'' if count == 1 else 's'}"
        for count, unit in ((hours, "hour"), (minutes, "minute"))
        if count
    ]
    return f"about {' and '.join(parts)} in"


class Videos:
    """The whole index, held in memory. Safe to use from several threads."""

    def __init__(self, videos: list[dict], vectors: list[np.ndarray]) -> None:
        """`videos` are the saved files, oldest first, each with its own vectors."""
        self._videos = {video["id"]: video for video in videos}
        self._newest = videos[-1]["id"]
        self._passages = []  # One (video, start_seconds, text) per row.
        self._rows = {}  # Which rows belong to each video.
        for video, rows in zip(videos, vectors, strict=True):
            found = passages(video["lines"])
            if len(found) != len(rows):
                raise ValueError(
                    f"{video['id']} has {len(found)} passages but {len(rows)} vectors: "
                    "run src/refresh_videos.py"
                )
            first = len(self._passages)
            self._passages += [(video, start, text) for start, text in found]
            self._rows[video["id"]] = (first, len(self._passages))
        self._vectors = np.concatenate(vectors).astype(np.float32)
        self._age_penalty = np.array(
            [
                AGE_PENALTY * min(self._years_old(video), AGE_LIMIT_YEARS)
                for video, _, _ in self._passages
            ],
            dtype=np.float32,
        )

        self._lock = threading.Lock()
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute(
            "create virtual table passages "
            "using fts5(title, text, tokenize='porter unicode61')"
        )
        self._db.executemany(
            "insert into passages(rowid, title, text) values (?, ?, ?)",
            (
                (row, video["title"], text)
                for row, (video, _, text) in enumerate(self._passages)
            ),
        )

    @classmethod
    def load(cls, folder: Path = KNOWLEDGE) -> "Videos":
        files = list((folder / "videos").glob("*.json"))
        if not files:
            raise FileNotFoundError(f"no videos in {folder}")
        videos = [json.loads(file.read_text(encoding="utf-8")) for file in files]
        videos.sort(key=lambda video: video["published"])
        vectors = [np.load(folder / "videos" / f"{v['id']}.npy") for v in videos]
        loaded = cls(videos, vectors)
        loaded.search("warm up the model")
        return loaded

    def __len__(self) -> int:
        return len(self._videos)

    @property
    def passage_count(self) -> int:
        return len(self._passages)

    def _years_old(self, video: dict) -> float:
        """Compared with the newest video, not today, so results depend on the index only."""
        newest = date.fromisoformat(self._videos[self._newest]["published"])
        return (newest - date.fromisoformat(video["published"])).days / 365

    def is_old(self, video_id: str) -> bool:
        return self._years_old(self._videos[video_id]) > OLD_YEARS

    def search(
        self, query: str, latest: bool = False, video_id: str | None = None
    ) -> list[dict]:
        """The best passages, at most two from any video. With `video_id`, the best ones
        in that video. With `latest`, the best ones in the newest video."""
        vector = embed_query(query)
        if latest:
            video_id = self._newest
        if video_id:
            best = self._rank(query, vector, *self._rows_of(video_id))
            return [self._hit(row) for row in best[:HITS]]

        hits, per_video = [], {}
        for row in self._rank(query, vector, 0, len(self._passages)):
            video_id = self._passages[row][0]["id"]
            per_video[video_id] = per_video.get(video_id, 0) + 1
            if per_video[video_id] <= HITS_PER_VIDEO:
                hits.append(self._hit(row))
        return hits[:HITS]

    def _rows_of(self, video_id: str) -> tuple[int, int]:
        if video_id not in self._rows:
            raise ValueError(f"no video with id {video_id!r}")
        return self._rows[video_id]

    def _rank(self, query: str, vector: np.ndarray, first: int, end: int) -> list[int]:
        """Rows from `first` up to `end`, best first, by keyword and by meaning."""
        fit = self._vectors[first:end] @ vector - self._age_penalty[first:end]
        by_meaning = first + np.argsort(-fit)[:30]
        by_keyword = []
        words = [w for w in re.findall(r"\w+", query.lower()) if w not in COMMON_WORDS]
        if words:
            with self._lock:
                by_keyword = self._db.execute(
                    "select rowid from passages where passages match ? "
                    "and rowid >= ? and rowid < ? order by bm25(passages) limit 30",
                    (" OR ".join(f'"{word}"' for word in words), first, end),
                ).fetchall()

        # Reciprocal rank fusion. The small constant lets a passage that is clearly best
        # in one ranking win, so rare exact names are found. Tuned on known answers.
        scores = {}
        for weight, rows in ((1, by_meaning), (0.7, [row for (row,) in by_keyword])):
            for rank, row in enumerate(rows):
                scores[int(row)] = scores.get(int(row), 0) + weight / (5 + rank)
        return sorted(scores, key=scores.get, reverse=True)

    def read(self, video_id: str, start_seconds: float) -> list[dict]:
        """About four minutes of one video, from the passage before `start_seconds`."""
        first, end = self._rows_of(video_id)
        if not 0 <= start_seconds <= self._videos[video_id]["duration"]:
            raise ValueError(f"{start_seconds} is outside the video")
        started = [
            row for row in range(first, end) if self._passages[row][1] <= start_seconds
        ]
        begin = started[-2] if len(started) > 1 else first
        return [
            self._hit(row)
            for row in range(begin, end)
            if self._passages[row][1] <= start_seconds + READ_SECONDS
        ]

    def _speakers(self, row: int) -> list[str]:
        """Who is heard in a passage of a video that isn't Cole's alone, else nobody.

        Such a video's file has `speakers`, written by hand: who speaks from which second.
        """
        video, start, _ = self._passages[row]
        last = row + 1 == self._rows[video["id"]][1]
        end = video["duration"] if last else self._passages[row + 1][1]
        turns = video.get("speakers", [])
        heard = [who for since, who in turns if since <= start][-1:]
        heard += [who for since, who in turns if start < since < end]
        return list(dict.fromkeys(heard))

    def _hit(self, row: int) -> dict:
        video, start, text = self._passages[row]
        speakers = self._speakers(row)
        return {
            "video_id": video["id"],
            "title": video["title"],
            # Year and month. Some dates are rough (see refresh_videos.py): good for
            # telling older from newer, never for saying aloud.
            "published": video["published"][:7],
            "is_newest_video": video["id"] == self._newest,
            "start_seconds": int(start),
            "moment": spoken_moment(start),
            **({"speakers": speakers} if speakers else {}),
            "text": text,
        }


def main() -> None:
    started = time.perf_counter()
    videos = Videos.load()
    print(
        f"{len(videos)} videos, {videos.passage_count} passages, "
        f"loaded in {time.perf_counter() - started:.2f} s"
    )
    questions = [
        "How do I stop my coding agent from losing context?",
        "What is Archon?",
        "Which Claude Code features should a beginner learn first?",
        "Is it still worth learning to program?",
    ]
    timings = []
    for i in range(100):
        started = time.perf_counter()
        hits = videos.search(questions[i % len(questions)], latest=i % 10 == 9)
        timings.append((time.perf_counter() - started) * 1000)
        if not hits:
            raise SystemExit("search found nothing")
    p50, p95 = np.percentile(timings, [50, 95])
    print(f"search p50 {p50:.0f} ms, p95 {p95:.0f} ms")


if __name__ == "__main__":
    main()
