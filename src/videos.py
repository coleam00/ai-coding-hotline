"""Juno's knowledge base: the words of Cole Medin's public YouTube videos.

`refresh_videos.py` writes knowledge/ and this module reads it: how a video's words become
passages, which embedding model reads them, and how they are searched. Run it to check
that the index and the model are really there, and how fast search is:

    uv run src/videos.py
"""

import bisect
import difflib
import functools
import json
import re
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

KNOWLEDGE = Path(__file__).parent.parent / "knowledge"

MODEL = "BAAI/bge-small-en-v1.5"
PASSAGE_WORDS = 150  # Roughly 40 to 60 seconds of speech.
# How much of its video's title each passage's vector carries. Enough to tell what a loose
# passage is about. More made the passages of a video look alike, and hid the right one.
TITLE_WEIGHT = 0.15
# What stored vectors were made with. A refresh embeds everything again when it changes.
EMBEDDING_KEY = f"{MODEL}, {PASSAGE_WORDS}-word passages, {TITLE_WEIGHT} of the title"
# The model was trained to find passages for questions that start like this.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

HITS = 5
HITS_PER_VIDEO = 3
# Added from inside the best video. It is often the right one while its best passages
# overall aren't the ones that answer. A search inside one video returns HITS and these.
HITS_INSIDE = 4
# How many of the closest in meaning always come back, in place of some of those. When a
# question compares two things, the rarer name can fill the results: "subagent" hid every
# passage that says what a skill is.
HITS_IN_MEANING = 2
# How much the best keyword match adds to its passage's likeness in meaning, which is a
# cosine. Other matches add in proportion. Tuned on known answers, and the range is narrow:
# 0.15 and 0.25 each lost one.
KEYWORD_WEIGHT = 0.2
# Only this many keyword matches count. 100 lost answers, and all of them took 8 ms more.
KEYWORD_ROWS = 300
# How far a hit's text runs on into the next passage, for an answer that the cut between
# the two would split.
RUN_ON_WORDS = 45
READ_SECONDS = 4 * 60

# Words that carry no topic. Left in, they decide the keyword ranking on their own. "Medin"
# is one: only videos with a list of speakers have it on every passage of Cole's.
COMMON_WORDS = frozenset(
    """a about all an and any anything are as at be but by can cole could did do does for
    from get give had has have he her him his how i if in into is it its just me medin my no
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


def without_title(query: str, title: str) -> str:
    """The query less any four or more words in a row that quote the title. Inside that
    video they fit every passage, and hid the answer. Three can be a topic, such as
    "AI coding hackathon"."""
    words = query.split()
    asked, named = (
        [re.sub(r"\W", "", word).lower() for word in text]
        for text in (words, title.split())
    )
    quote = difflib.SequenceMatcher(None, asked, named, False).find_longest_match()
    if quote.size < 4:
        return query
    return " ".join(words[: quote.a] + words[quote.a + quote.size :]) or query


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

        self._lock = threading.Lock()
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute(
            "create virtual table passages "
            "using fts5(title, speakers, text, tokenize='porter unicode61')"
        )
        self._db.executemany(
            "insert into passages(rowid, title, speakers, text) values (?, ?, ?, ?)",
            map(self._keywords, range(len(self._passages))),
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

    def search(
        self, query: str, latest: bool = False, video_id: str | None = None
    ) -> list[dict]:
        """The best passages, at most three from any video, then the best others inside the
        video of the first one, then the closest in meaning. With `video_id`, as many from
        that video alone. With `latest`, from the newest video alone."""
        if latest:
            video_id = self._newest
        if video_id:
            first, end = self._rows_of(video_id)
            query = without_title(query, self._videos[video_id]["title"])
            scores = self._meaning(query) + self._keyword(query)
            inside = self._best(scores, first, end)
            return self._hits(inside[: HITS + HITS_INSIDE])

        meaning = self._meaning(query)
        scores = meaning + self._keyword(query)
        rows, per_video = [], {}
        for row in self._best(scores, 0, len(self._passages)):
            video_id = self._passages[row][0]["id"]
            per_video[video_id] = per_video.get(video_id, 0) + 1
            if per_video[video_id] <= HITS_PER_VIDEO:
                rows.append(row)
            if len(rows) == HITS:
                break
        best_video = self._passages[rows[0]][0]["id"]
        closest = np.argsort(-meaning)[:HITS_IN_MEANING].tolist()
        inside = self._best(scores, *self._rows_of(best_video))
        chosen = list(dict.fromkeys(rows + closest + inside))[: HITS + HITS_INSIDE]
        # The closest go last, unless they were coming back anyway.
        return self._hits(
            [row for row in dict.fromkeys(rows + inside + closest) if row in chosen]
        )

    def _rows_of(self, video_id: str) -> tuple[int, int]:
        if video_id not in self._rows:
            raise ValueError(f"no video with id {video_id!r}")
        return self._rows[video_id]

    def _keywords(self, row: int) -> tuple[int, str, str, str]:
        """What keywords find a passage by: its title, who is heard in it, and the words a
        hit returns, so an answer that starts in the run-on counts too."""
        _, end = self._spoken(row, run_on=False)
        text, _ = self._spoken(row, run_on=True)
        title = self._passages[row][0]["title"]
        return row, title, ", ".join(self._speakers(row, end)), text

    def _meaning(self, query: str) -> np.ndarray:
        """How close each passage is to the query in meaning."""
        return self._vectors @ embed_query(query)

    def _keyword(self, query: str) -> np.ndarray:
        """What the query's words add to each passage's score."""
        scores = np.zeros(len(self._passages), dtype=np.float32)
        # A name with dots in it, such as agents.md, is one word, said with "dot" or not.
        spoken = re.sub(r"\s+dot\s+(?=\w)", ".", query.lower())
        words = [
            word
            for word in re.findall(r"\w+(?:\.\w+)*", spoken)
            if word not in COMMON_WORDS
        ]
        if not words:
            return scores
        with self._lock:
            found = self._db.execute(
                "select rowid, -bm25(passages) from passages where passages match ? "
                "order by bm25(passages) limit ?",
                (" OR ".join(f'"{word}"' for word in words), KEYWORD_ROWS),
            ).fetchall()
        if found:
            rows, fits = zip(*found, strict=True)
            scores[list(rows)] = KEYWORD_WEIGHT * np.array(fits) / fits[0]
        return scores

    def _best(self, scores: np.ndarray, first: int, end: int) -> list[int]:
        """Rows from `first` up to `end`, best first."""
        order = np.argsort(-scores[first:end], kind="stable")
        return (first + order).tolist()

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

    def _spoken(self, row: int, run_on: bool) -> tuple[str, float]:
        """The text of a passage, and the second at which that text ends."""
        video, _, text = self._passages[row]
        if row + 1 == self._rows[video["id"]][1]:
            return text, video["duration"]
        end = self._passages[row + 1][1]
        if not run_on:
            return text, end
        lines, words = video["lines"], []
        for seconds, line in lines[bisect.bisect_left(lines, [end]) :]:
            if len(words) >= RUN_ON_WORDS:
                return " ".join([text, *words]), seconds
            words += line.split()
        return " ".join([text, *words]), video["duration"]

    def _speakers(self, row: int, end: float) -> list[str]:
        """Who is heard from the start of a passage until `end`, in a video that isn't
        Cole's alone, else nobody.

        Such a video's file has `speakers`, written by hand: who speaks from which second.
        """
        video, start, _ = self._passages[row]
        turns = video.get("speakers", [])
        heard = [who for since, who in turns if since <= start][-1:]
        heard += [who for since, who in turns if start < since < end]
        return list(dict.fromkeys(heard))

    def _hits(self, rows: list[int]) -> list[dict]:
        """What a search returns. A passage doesn't run on into another of the hits."""
        return [self._hit(row, run_on=row + 1 not in rows) for row in rows]

    def _hit(self, row: int, run_on: bool = False) -> dict:
        video, start, _ = self._passages[row]
        text, end = self._spoken(row, run_on)
        speakers = self._speakers(row, end)
        return {
            "video_id": video["id"],
            "title": video["title"],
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
