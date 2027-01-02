"""Juno's knowledge base: the words of Cole Medin's public YouTube videos.

`refresh_videos.py` writes knowledge/ and this module reads it: how a video's words become
passages, which embedding model reads them, and how they are searched. Run it to check
that the index and the model are really there, and how fast search is:

    uv run src/videos.py
"""

import bisect
import functools
import itertools
import json
import re
import sqlite3
import threading
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np

KNOWLEDGE = Path(__file__).parent.parent / "knowledge"

MODEL = "BAAI/bge-small-en-v1.5"
PASSAGE_WORDS = 150  # Roughly 40 to 60 seconds of speech.
# How much of its video's title each passage's vector carries. Enough to tell what a loose
# passage is about. More made the passages of a video look alike, and hid the right one.
TITLE_WEIGHT = 0.15
# A video this much older than the newest one may show things that are gone by now. Compared
# with the newest video, not with today, so that answers depend on the index only.
OLD_DAYS = 365
OLD = "an old video"
# How a video names a tool that was replaced: the words after it that have a capital.
OLD_TOOL = re.compile(r"\b(?i:the old|old version of)\s+([A-Z]\w*(?:\s+[A-Z]\w*)*)")
# A video is about a tool when this share of its passages name it. The old videos about
# Archon have 0.67 or more. One that uses it to build something else has 0.59, and the other
# old ones have 0.3 or less. Among newer videos the line is less clear: a stream that answers
# questions about Archon has 0.55. So concerns() also counts any passage that names the tool.
ABOUT_SHARE = 0.65
# What stored vectors were made with. A refresh embeds everything again when it changes.
EMBEDDING_KEY = f"{MODEL}, {PASSAGE_WORDS}-word passages, {TITLE_WEIGHT} of the title"
# The model was trained to find passages for questions that start like this.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

HITS = 5
HITS_PER_VIDEO = 3
# Added from inside the best video. It is often the right one while its best passages
# overall aren't the ones that answer.
HITS_INSIDE = 4
# On a topic that many videos cover, their best passages score almost the same, and still one
# video fills the results. Then other videos that score within CLOSE of the best one get those
# last places, if there are at least CLOSE_VIDEOS. Added to the results instead, they found a
# little more, but the LLM took 58 ms longer to start its answer. Tuned on known answers, and
# the range is narrow: 0.085 lost one about software factories on existing code, and 0.1 lost
# one about where skills go.
CLOSE = 0.09
CLOSE_VIDEOS = 3
# From a search inside one video. The passage in which Cole announces who won a hackathon came
# 12th to 15th in its video for five plain ways to ask, such as "Who was the winner?".
HITS_IN_VIDEO = 15
# How much the best keyword match adds to its passage's likeness in meaning, which is a
# cosine. Other matches add in proportion. Tuned on known answers, and the range is narrow:
# 0.15 and 0.25 each lost one.
KEYWORD_WEIGHT = 0.2
# Only this many keyword matches count. 100 lost answers, and all of them took 8 ms more.
KEYWORD_ROWS = 300
# How far a hit's text runs on into the next passage, for an answer that the cut between
# the two would split.
RUN_ON_WORDS = 45
# Where a sentence ends, for a passage that starts in the middle of one.
SENTENCE_ENDS = (".", "?", "!")
READ_SECONDS = 4 * 60
# Who speaks in a video whose file has no `speakers`. Named like anyone else, because the
# LLM gave words without a name to the guest a caller asked about, or said that guest
# wasn't in the videos, a few questions into a call.
COLE_ALONE = ((0, "Cole Medin"),)
# How `speakers` names a guest, unlike someone in a clip.
GUEST = re.compile(r"(.+), a guest")
# Who Juno is told is speaking where a video's `speakers` names several people, joined by
# "or". Given their names, the LLM picked one of them. Without "maybe not Cole" it said
# Cole late in a call, when the caller asked what Cole says.
UNCLEAR_SPEAKER = "someone in the video, maybe not Cole"
# Goes with each passage that has such words. In the prompt, or in the note after the
# passages, the LLM forgot it a few questions into a call.
UNCLEAR_WARNING = (
    f'Nobody knows who says the words after "[{UNCLEAR_SPEAKER}:]". Say '
    f'"{UNCLEAR_SPEAKER}, says" for them, never "Cole says" or a guest\'s name. If the '
    "caller asks who it was, or whether it was Cole or his opinion, say that you don't "
    "know whether it may or may not have been Cole: the video doesn't show it."
)
# Goes with a passage that names a folder only in two parts, as in "a folder called commands"
# inside ".claude". Without it Juno repeated those words and never said the path. Without
# the example in quotes it did so too.
FOLDER_IN_PARTS = (
    "This names the folder `{0}`. If the caller asks where something goes, say that path, "
    "as in 'put it in `{0}`', never as a folder inside another folder, and say what kind of "
    "file goes there if the passage does."
)

# Goes with a passage that has words which a later video takes back. Given only both
# passages, the LLM still told some callers just the older one.
TAKEN_BACK_WARNING = (
    "What this passage says about {about} no longer holds. If the caller asks about any "
    "part of that, say what taken_back_later says, with its title and moment, even if you "
    "also give something from this passage. The rest of it, such as {holds}, still holds: if "
    "the caller asks about that, answer with it."
)
# Instead of words that a later video takes back when nothing in them still holds. Told only
# that they no longer hold, the LLM still gave last year's verdict on Codex and Claude Code,
# because the newer one favours the same side.
LEFT_OUT_NOTE = (
    "[What Cole said here about {about} is left out, because he has said something newer "
    "since: see taken_back_later.]"
)
# Goes with a passage that has LEFT_OUT_NOTE, in place of TAKEN_BACK_WARNING.
NEWER_WARNING = (
    "taken_back_later is newer than this passage and is what Cole says now about {about}. "
    "If the caller asks about any part of that, answer with what taken_back_later says, "
    "with its title and moment."
)
# After it, when an earlier remark is still worth telling. Asked to "add briefly" what that
# was, the LLM mostly left it out.
EARLIER = " After that, say in one short clause that {0}."

# How `speakers` names what is read aloud: a viewer's chat message, or a web page.
WEB_PAGE = "a web page Cole reads aloud"
READ_ALOUD = frozenset({"a viewer in the chat", WEB_PAGE})

# Words that carry no topic. Left in, they decide the keyword ranking on their own. "Cole"
# and "Medin" are here because his name is on nearly every passage.
COMMON_WORDS = frozenset(
    """a about all an and any anything are as at be but by can cole could did do does for
    from get give had has have he her him his how i if in into is it its just me medin my no
    not of on or our s say said says should so some t tell than that the their them then
    there they think thinks this to too us use video videos was we were what when where
    which who why will with would you your""".split()  # noqa: SIM905
)
# Inside one video these carry none either: "What database is behind it?" found the passages
# that say "behind". Over all videos they help: "falling behind" finds what Cole says of it.
COMMON_INSIDE = COMMON_WORDS | {"behind", "beneath", "under", "underneath"}

# Names that transcripts often mishear, and the right ones. Only spellings that
# can't mean anything else in these videos: "cloud" alone stays, because it is also
# hosting. "Kira" is always Kiro so far: take it out if someone with that name appears.
# ".cloud" is Claude Code's folder when it starts a word or follows one such as "the" or
# "our" ("our.cloud agents"). After any other name it is a domain: "example.cloud".
# A right name with more or fewer words than the wrong one moves where passages start.
MISHEARD = tuple(
    (re.compile(misheard, re.IGNORECASE), name)
    for misheard, name in (
        (
            r"(?<!google\s)\b(?:cloud|claud|clowd|clod|clawed|clog|quad)"
            r"(?=\s+(?:code|desktop|agent\s+sdk|sonnet|opus|haiku)\b)",
            "Claude",
        ),
        (r"(?<!google\s)\bcloudcode\b", "Claude Code"),
        (r"\b(?:cloud|claud|clowd|clod)\.md\b", "CLAUDE.md"),
        (r"\b(?:ciro|curo|kuro|kira|kirao)\b", "Kiro"),
        (r"\bar[ck]on(?=\b|diy)", "Archon"),
        (r"\bsuperbase\b", "Supabase"),
        (r"\bolama\b", "Ollama"),
        # "GBT 40" stays two words: captions also write GPT-4o as "GPT 40".
        (r"\bchatgbt(?=\s?\.com\b)", "chatgpt"),
        (r"\bchatgbt", "ChatGPT"),
        (r"\bgbt", "GPT"),
        (r"\bcodext\b", "Codex"),
        # Cole's community. "Dynamics", "Dynamo" and the like are words of their own, so
        # they count only before "community". The last few are heard only in its address.
        (
            r"\b(?:dynamis|dynamus|dynamos|dynamists?|dynomus|dynomyst|dynismus|dynis|dynas"
            r"|dinymus|dinamous|dinomiss|dymus|dymis|dymos|dimus|dunamis|dyus"
            r"|(?:dynamics|dynamo|dynasty|dynomite|dinos|dimes|dimas)(?=\s+community\b)"
            r"|(?:dinamo|dinas|dominis|dimish|dimest)(?=\.ai\b))\b",
            "Dynamous",
        ),
        # "text" in small letters only: "the requirements. Text me" is two sentences.
        # Never every ".text": response.text is code.
        (r"\b(requirements|robots)(?:\. ?| dot )(?-i:text)\b", r"\1.txt"),
        # llms.txt is often heard as lms, and llms-full.txt as "llms-dashful.text".
        (
            r"\bl?lm'?s(?:[- ](?:dash[- ]?)?(?:full?|fold)(?:\.| dot )(?-i:text)"
            r"|-text\.full)\b",
            "llms-full.txt",
        ),
        (r"\bl?lm'?s(?:\.| dot )(?-i:text)\b", "llms.txt"),
        (r"(?<!\S)\.cloudsettings\b", ".claude/settings"),
        (
            r"((?<!\S)\.|\b(?:a|the|no|my|our|your|global)(?:\.|\s+dot\s+))"
            r"(?:cloud|claud|clowd|clod)[de]?\b(?!\s+(?:domain|address|website)|\.\w)",
            r"\1claude",
        ),
        (r"(?<!\S)\.claude skills\b", ".claude/skills"),
    )
)


def correct_names(text: str) -> str:
    for misheard, name in MISHEARD:
        text = misheard.sub(name, text)
    return text


def _names(text: str, tool: str) -> bool:
    return bool(re.search(rf"\b{tool}\b", text, re.IGNORECASE))


def _plain(text: str) -> str:
    """Only the words, so that a hyphen or a "'s" doesn't hide a name."""
    return " ".join(re.findall(r"\w+", text.lower()))


def _cut(lines: list) -> list[tuple[int, int]]:
    """Which caption lines make up each passage: its first, and the one after its last.

    A short ending joins the passage before it: alone, a few closing words match anything.
    """
    result = []
    first, words = 0, 0
    for i, (_, text) in enumerate(lines):
        words += len(text.split())
        if words >= PASSAGE_WORDS:
            result.append((first, i + 1))
            first, words = i + 1, 0
    if result and words < PASSAGE_WORDS / 2:
        before, _ = result.pop()
        result.append((before, len(lines)))
    elif words:
        result.append((first, len(lines)))
    return result


def passages(lines: list) -> list[tuple[float, str]]:
    """Joins caption lines into passages, each starting when its first line is said."""
    return [
        (
            lines[first][0],
            " ".join(word for _, text in lines[first:end] for word in text.split()),
        )
        for first, end in _cut(lines)
    ]


@functools.cache
def _model(threads: int):
    from fastembed import TextEmbedding  # Slow to import, so only when it is used.

    return TextEmbedding(MODEL, threads=threads)


def embed_passages(title: str, texts: list[str]) -> np.ndarray:
    about, *vectors = _model(threads=4).embed([title, *texts], batch_size=32)
    return (np.array(vectors) + TITLE_WEIGHT * about).astype(np.float16)


def embed_query(query: str) -> np.ndarray:
    return next(iter(_model(threads=2).query_embed([QUERY_PREFIX + query])))


# Where a question says to look: "in the Kiro hackathon", or the name in "winners of the
# Kiro AI coding hackathon" up to its last word. Without that word, "winners" found others.
# Never a file, as in "in the CLAUDE.md file": that is what the question is about.
PLACE = re.compile(
    r"\s+(?:in|at|from|during)\s+(?:the|this|that)\s(?![^?.!]*\.\w)[^?.!]*"
    r"|(?P<of>\s+of\s+(?:the|this|that)\s+)(?:[^\s?.!]+\s+){2,}(?=[^\s?.!]+(?:[?.!]|$))",
    re.IGNORECASE,
)

# A caller who pays for ChatGPT. People use Codex with that plan, but the videos only ever say
# "Codex subscription", so no search for "ChatGPT plan" found what Cole says about using one.
# Not when the word after "plan" or "plus" shows that it means something else, as in "Can
# ChatGPT plan my project?" and "ChatGPT plus Claude Code".
CHATGPT_PLAN = re.compile(
    r"\bchat[\s-]?gpt(?:'s)?\s+(?:(?:paid|plus|pro|team|business|monthly)\s+)?"
    r"(?:plans?|subscriptions?|plus|pro)\b(?!\s+(?:an?|my|our|the|out|claude)\b)"
    r"|\b(?:pay(?:ing)?\s+for|subscri\w+\s+to)\s+chat[\s-]?gpt\b",
    re.IGNORECASE,
)

# What callers call OpenAI's models. Some videos say "Codex" and never "OpenAI", so no search
# inside them for "OpenAI models" found that Archon works with it.
OPENAI = re.compile(r"\bopen[\s-]?ai\b", re.IGNORECASE)
OPENAI_MODELS = re.compile(
    rf"{OPENAI.pattern}|\b(?:chat[\s-]?)?gpt(?![a-z])", re.IGNORECASE
)

# The folders that Claude Code and Archon read, and the names in a question that mean what
# goes in each. Never what it asks about them: a list of ways to ask always lacked one.
# A thing and its tool count anywhere: "an agent in Claude Code", "Claude Code's agents".
# Without a tool, only names that seldom mean anything else do: "agent" alone is a coding
# agent, and "command" a shell command.
_CLAUDE = r"(?=.*\bclaude\b(?!\.md)).*"
_NO_TOOL = r"(?!.*\b(?:claude|archon)\b).*"
FOLDERS = {
    folder: re.compile("|".join(names), re.IGNORECASE | re.DOTALL)
    for folder, names in {
        # Any skill, though people have skills too: telling those apart took a list of
        # wordings. Juno isn't led astray, because without_folders in agent.py keeps the next
        # search out of a video that is only here for its folder.
        ".claude/skills": (r".*\bskills?\b",),
        ".claude/agents": (
            r".*\bsub[- ]?agents?\b",
            # Not AGENTS.md, nor what only has "agent" in its name.
            _CLAUDE + r"(?<!coding )(?<!ai )\bagents?\b"
            r"(?!(?:\.|\s+dot\s+)md\b|\s+(?:sdk|teams?|skills?|harness)\b)",
            _NO_TOOL + r"\b(?:custom agents?|my agents)\b(?!(?:\.|\s+dot\s+)md\b)",
        ),
        ".claude/commands": (
            _CLAUDE + r"\bcommands?\b(?! (?:prompt|line)\b)",
            _NO_TOOL + r"\b(?:(?:slash|custom) commands?|my commands)\b",
        ),
        ".claude/settings": (
            _CLAUDE + r"\bsettings\b",
            _NO_TOOL + r"\b(?:my settings|settings\.json)\b",
        ),
        ".archon/workflows": (
            r"(?=.*\barchon\b).*(?<!github )(?<!actions )\bworkflows?\b",
        ),
    }.items()
}


def topic_words(query: str, common: frozenset[str] = COMMON_WORDS) -> list[str]:
    """The words that keywords search for. A name with dots in it, such as agents.md, is
    one word, said with "dot" or not."""
    spoken = re.sub(r"\s+dot\s+(?=\w)", ".", query.lower())
    words = re.findall(r"\w+(?:\.\w+)*", spoken)
    return [word for word in words if word not in common]


def without_place(query: str, title: str) -> str:
    """The query less where it says to look, if that shares a word with the title of the
    video searched. Every passage is from there, so naming it only hid the answer."""
    named = set(topic_words(title))

    def cut(place: re.Match) -> str:
        return place["of"] or "" if named & set(topic_words(place[0])) else place[0]

    rest = PLACE.sub(cut, query)
    return rest if topic_words(rest) else query


def who_search_knows(video: dict) -> Sequence:
    """Whose words search takes each turn for. A chat message or a web page counts as
    whoever's turn it was read in, Cole's or a guest's, and so does what may be either. Else
    marking them moved the results, and "chat" found the marks."""
    speaker, turns = "Cole Medin", []
    for second, who in video.get("speakers", COLE_ALONE):
        names = [name for name in who.split(" or ") if name not in READ_ALOUD]
        speaker = " or ".join(names) or speaker
        turns.append((second, speaker))
    return turns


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
        self.titles = tuple(video["title"] for video in videos)
        self._passages = []  # One (video, start_seconds, first_line, end_line) per row.
        self._rows = {}  # Which rows belong to each video.
        for video, rows in zip(videos, vectors, strict=True):
            lines = video["lines"]
            found = _cut(lines)
            if len(found) != len(rows):
                raise ValueError(
                    f"{video['id']} has {len(found)} passages but {len(rows)} vectors: "
                    "run src/refresh_videos.py"
                )
            start = len(self._passages)
            self._passages += [
                (video, lines[first][0], first, end) for first, end in found
            ]
            self._rows[video["id"]] = (start, len(self._passages))
        self._guests = self._find_guests()
        self._replaced = self._find_replaced()
        self._about = self._find_about()
        self._vectors = np.concatenate(vectors).astype(np.float32)
        self._folders = self._find_folders()

        self._lock = threading.Lock()
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute(
            "create virtual table passages "
            "using fts5(title, text, tokenize='porter unicode61')"
        )
        # The words a hit returns, with who says them if there is a guest: its run-on can
        # start the answer.
        self._db.executemany(
            "insert into passages(rowid, title, text) values (?, ?, ?)",
            (
                (row, video["title"], self._text(row, True, who_search_knows(video)))
                for row, (video, *_) in enumerate(self._passages)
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

    def published(self, video_id: str) -> str:
        """Year and month, and whether that is old. Some dates are rough (see
        refresh_videos.py): good for telling older from newer, never for saying aloud."""
        video, newest = self._videos[video_id], self._videos[self._newest]
        age = date.fromisoformat(newest["published"]) - date.fromisoformat(
            video["published"]
        )
        month = video["published"][:7]
        return f"{month}, {OLD}" if age.days > OLD_DAYS else month

    def replaced(self, text: str) -> list[str]:
        """The tools that `text` names, by name or by a part such as "Archon MCP server",
        when what old videos show of them is gone."""
        text = correct_names(text)
        return [tool for tool in self._replaced if _names(text, tool)]

    def shows_older(self, video_id: str) -> str:
        """The replaced tool that an old video is about, or "". Many old videos only mention
        one, and what they say of other things still holds."""
        return self._about.get(video_id, "") if OLD in self.published(video_id) else ""

    def concerns(self, passage: dict, tool: str) -> bool:
        """Whether a passage says something about a replaced tool: its video is about the
        tool, or the passage or the title names it."""
        words = f"{passage['title']} {passage['text']}"
        about = self._about.get(passage["video_id"])
        return about == tool or tool in self.replaced(words)

    def _find_replaced(self) -> list[str]:
        """The tools that videos which aren't old call "the old" one, or speak of the "old
        version" of. One such video can mean something else, so it takes two. Only names
        with a capital count, or "the old way" would make "way" a tool."""
        videos = {}
        for video_id, video in self._videos.items():
            if OLD in self.published(video_id):
                continue
            words = " ".join(text for _, text in video["lines"])
            for name in OLD_TOOL.findall(words):
                parts = name.split()
                # "The old Archon MCP server" is also about Archon.
                for end in range(1, len(parts) + 1):
                    videos.setdefault(" ".join(parts[:end]), set()).add(video_id)
        return [tool for tool, found_in in videos.items() if len(found_in) > 1]

    def _find_about(self) -> dict[str, str]:
        """The replaced tool that each video, old or new, is about."""
        videos = {}
        for video_id, video in self._videos.items():
            texts = [text for _, text in passages(video["lines"])]
            for tool in self._replaced:
                named = sum(_names(text, tool) for text in texts)
                if named >= ABOUT_SHARE * len(texts):
                    videos.setdefault(video_id, tool)
        return videos

    def _find_folders(self) -> dict[str, int]:
        """The passage that says best what goes in each folder. Only among those that name
        it, whole or in two parts, as in "in .claude, a folder called commands": the best of
        all could be about another folder, and Juno answered from it. Chosen here, so that a
        caller's wording can't change it."""
        naming = {folder: [] for folder in FOLDERS}
        for row, (video, _, first, end) in enumerate(self._passages):
            text = " ".join(line for _, line in video["lines"][first:end])
            for folder in FOLDERS:
                outer, inner = folder.split("/")
                if outer in text and (
                    folder in text
                    or re.search(
                        rf"\b(?:folder|directory) (?:called|named) {inner}\b", text
                    )
                ):
                    naming[folder].append(row)
        found = {}
        for folder, rows in naming.items():
            if rows:
                thing = folder.split("/")[1]
                meaning = self._meaning(f"which folder do Claude Code {thing} go in?")
                found[folder] = max(rows, key=meaning.__getitem__)
        return found

    def _folders_for(self, query: str) -> dict[str, int]:
        """The folder of each thing that the query names, and the passage that names it."""
        return {
            folder: row
            for folder, row in self._folders.items()
            if FOLDERS[folder].match(query)
        }

    def search(
        self, query: str, latest: bool = False, video_id: str | None = None
    ) -> list[dict]:
        """The best passages, at most three from any video, then the best others inside the
        video of the first one, or from other videos when one video fills the results of a
        topic that many cover. The closest in meaning is always among them, and so is one
        where each guest that the query names in full speaks. First, even when it is one
        of these, comes one that names the folder of each thing the query names, such as a
        skill. With `video_id`, the best of that video alone, and more of them. With
        `latest`, the same from the newest. A query about OpenAI's models looks for Codex in
        a video that says "Codex" and never "OpenAI", even if it also says "GPT"."""
        query = correct_names(query)  # A caller's words can be misheard the same way.
        if latest:
            video_id = self._newest
        if CHATGPT_PLAN.search(query) or (
            video_id
            and OPENAI_MODELS.search(query)
            and self._says_codex_for_openai(video_id)
        ):
            # In front, because without_place can cut the end of a query.
            query = f"Codex subscription: {query}"
        if video_id:
            first, end = self._rows_of(video_id)
            query = without_place(query, self._videos[video_id]["title"])
            scores = self._meaning(query) + self._keyword(query, COMMON_INSIDE)
            inside = self._best(scores, first, end)
            return self._hits(inside[:HITS_IN_VIDEO], whole_sentence=True)

        meaning = self._meaning(query)
        scores = meaning + self._keyword(query)
        best = self._best(scores, 0, len(self._passages))
        rows, per_video = [], {}
        for row in best:
            video_id = self._passages[row][0]["id"]
            per_video[video_id] = per_video.get(video_id, 0) + 1
            if per_video[video_id] <= HITS_PER_VIDEO:
                rows.append(row)
            if len(rows) == HITS:
                break
        others = []
        if max(per_video.values()) >= HITS_PER_VIDEO:
            others = self._close_others(scores, best, set(per_video))[:HITS_INSIDE]
        best_video = self._passages[rows[0]][0]["id"]
        inside = self._best(scores, *self._rows_of(best_video))
        inside = [row for row in inside if row not in rows]
        rows += inside[: HITS_INSIDE - len(others)] + others
        # These must be among the results. The closest in meaning: when a question compares
        # two things, the rarer name can fill the results, and "subagent" hid every passage
        # that says what a skill is. And one of each guest it names: a strong topic hid the
        # guest, and Juno said that person isn't in the videos.
        needed = [int(np.argmax(meaning))]
        needed += [max(said, key=scores.__getitem__) for said in self._said_by(query)]
        missing = [row for row in dict.fromkeys(needed) if row not in rows]
        excess = max(0, len(rows) + len(missing) - (HITS + HITS_INSIDE))
        dropped = [row for row in reversed(rows) if row not in needed][:excess]
        rows = [row for row in rows if row not in dropped] + missing
        # Without the folder that something goes in, Juno said only "the skills directory".
        # Added to the others, so that a question about something else loses nothing. First,
        # also when it was found anyway: lower down it was overlooked. Juno searched again,
        # took "What path do my skills go in?" for a learning path, and asked what a caller
        # meant by a Claude Code command.
        folders = self._folders_for(query)
        first = list(dict.fromkeys(folders.values()))
        hits = self._hits(first + [row for row in rows if row not in first])
        for folder, row in folders.items():
            hit = hits[first.index(row)]
            if row not in rows:
                hit["only_for_folder"] = True
            elif row != rows[0]:
                hit["moved_for_folder"] = True  # So that the best can still be told.
            # Never when the passage has the path: it can say more, as in
            # ".claude/settings.json", and ".claude/settings" would be wrong.
            if folder not in hit["text"]:
                hit["folder"] = FOLDER_IN_PARTS.format(folder)
        return hits

    def search_recent(self, query: str) -> list[dict]:
        """The best passages of the videos that aren't old. In a search of all of them, old
        videos that say more about something can fill the results."""
        query = correct_names(query)
        scores = self._meaning(query) + self._keyword(query)
        rows = (
            row
            for row in self._best(scores, 0, len(self._passages))
            if not self._is_old(row)
        )
        return self._hits(list(itertools.islice(rows, HITS + HITS_INSIDE)))

    def _close_others(
        self, scores: np.ndarray, best: list[int], shown: set[str]
    ) -> list[int]:
        """The best passage of each video not in `shown` that scores nearly as well as the
        best one, or none when only a few do. `best` has all rows, best first.

        Juno tells from the results whether an answer is about an older version of a tool. So
        old videos don't count, and nothing does when the best video is old."""
        if self._is_old(best[0]):
            return []
        others = {}
        for row in best:
            if scores[row] < scores[best[0]] - CLOSE:
                break
            video_id = self._passages[row][0]["id"]
            if video_id not in shown and not self._is_old(row):
                others.setdefault(video_id, row)
        return list(others.values()) if len(others) >= CLOSE_VIDEOS else []

    def _is_old(self, row: int) -> bool:
        return OLD in self.published(self._passages[row][0]["id"])

    def _find_guests(self) -> dict[str, list[int]]:
        """The passages in which each guest speaks, by the words of the guest's name. People
        joined by "or" have none, because Juno isn't told their names."""
        guests = {}
        for video_id, video in self._videos.items():
            for label in {who for _, who in video.get("speakers", ())}:
                if guest := GUEST.fullmatch(label):
                    guests.setdefault(_plain(guest[1]), []).extend(
                        row
                        for row in range(*self._rows[video_id])
                        if f"[{label}:]" in self._text(row, run_on=False)
                    )
        return {name: rows for name, rows in guests.items() if rows}

    def _said_by(self, query: str) -> list[list[int]]:
        """The passages of each guest that the query names in full. "Max" alone is also a
        Claude plan."""
        words = f" {_plain(query)} "
        return [rows for name, rows in self._guests.items() if f" {name} " in words]

    def _rows_of(self, video_id: str) -> tuple[int, int]:
        if video_id not in self._rows:
            raise ValueError(f"no video with id {video_id!r}")
        return self._rows[video_id]

    def _says_codex_for_openai(self, video_id: str) -> bool:
        """Whether this video says "Codex" and never "OpenAI". It may still say "GPT", as the
        Full Archon Guide does."""
        self._rows_of(video_id)  # Refuses an unknown id.
        words = " ".join(text for _, text in self._videos[video_id]["lines"])
        return _names(words, "codex") and not OPENAI.search(words)

    def _meaning(self, query: str) -> np.ndarray:
        """How close each passage is to the query in meaning."""
        return self._vectors @ embed_query(query)

    def _keyword(self, query: str, common: frozenset[str] = COMMON_WORDS) -> np.ndarray:
        """What the query's words add to each passage's score."""
        scores = np.zeros(len(self._passages), dtype=np.float32)
        words = topic_words(query, common)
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

    def _lines(self, row: int, run_on: bool, whole_sentence: bool = False) -> list:
        """The lines of a passage. With `whole_sentence`, from where its first sentence
        starts, if that is near. One started with "plan? I think yes", and the LLM gave
        Cole's yes as the answer to what the caller had asked about a plan."""
        video, _, first, end = self._passages[row]
        lines = video["lines"]
        if whole_sentence:
            start = first
            while start and not lines[start - 1][1].endswith(SENTENCE_ENDS):
                start -= 1
            before = sum(len(words.split()) for _, words in lines[start:first])
            first = start if before <= RUN_ON_WORDS else first
        if run_on:
            added = 0
            while end < len(lines) and added < RUN_ON_WORDS:
                added += len(lines[end][1].split())
                end += 1
        return lines[first:end]

    def _text(self, row: int, run_on: bool, turns: Sequence | None = None) -> str:
        """The words of a passage. Each turn is on a line of its own, after the speaker's
        name in brackets. On one line, the LLM gave the end of a long turn to whoever the
        passage opened with.

        A video that isn't Cole's alone has `speakers` in its file, written by hand: who
        speaks from which second.
        """
        turns = turns or self._passages[row][0].get("speakers", COLE_ALONE)
        return self._said(self._lines(row, run_on), turns)

    def _said(self, lines: list, turns: Sequence) -> str:
        said, speaker = [], None  # The words of each turn.
        for seconds, line in lines:
            turn = bisect.bisect_right(turns, seconds, key=lambda turn: turn[0]) - 1
            who = turns[turn][1]
            if " or " in who:
                who = UNCLEAR_SPEAKER
            if who != speaker:
                speaker = who
                said.append([f"[{who}:]"])
            said[-1] += line.split()
        return "\n".join(" ".join(words) for words in said)

    def _hits(self, rows: list[int], whole_sentence: bool = False) -> list[dict]:
        """What a search returns. A passage doesn't run on into another of the hits."""
        return [self._hit(row, row + 1 not in rows, whole_sentence) for row in rows]

    def _hit(
        self, row: int, run_on: bool = False, whole_sentence: bool = False
    ) -> dict:
        video, start, *_ = self._passages[row]
        lines = self._lines(row, run_on, whole_sentence)
        text = self._without_left_out(video, lines)
        taken_back, later = self._taken_back(video, lines)
        warnings = [UNCLEAR_WARNING] if f"[{UNCLEAR_SPEAKER}:]" in text else []
        warnings += [taken_back] if later else []
        return {
            "video_id": video["id"],
            "title": video["title"],
            "is_newest_video": video["id"] == self._newest,
            "start_seconds": int(start),
            "moment": spoken_moment(start),
            "text": text,
            **({"taken_back_later": later} if later else {}),
            # Last. Before what it speaks of, the LLM gave only the later words.
            **({"warning": " ".join(warnings)} if warnings else {}),
        }

    def _without_left_out(self, video: dict, lines: list) -> str:
        """The words of these lines, with LEFT_OUT_NOTE in place of those that a later video
        takes back and in which nothing still holds."""

        def left_out(line: list) -> str | None:
            """What the line is about, if it is left out."""
            for since, until, about, holds, *_ in video.get("taken_back", ()):
                if not holds and since <= line[0] < until:
                    return about
            return None

        turns = video.get("speakers", COLE_ALONE)
        return "\n".join(
            LEFT_OUT_NOTE.format(about=about) if about else self._said(list(run), turns)
            for about, run in itertools.groupby(lines, left_out)
        )

    def _taken_back(self, video: dict, lines: list) -> tuple[str, dict | None]:
        """The warning when these lines say something that no longer holds, and the passage of
        a later video that says so. A search doesn't always find both, and then the LLM gave
        the old words as current.

        The older video has `taken_back` in its file, written by hand: from and until which
        second it is said, what it is about, something there that still holds, and the later
        video and second. When nothing there still holds, that is empty, and the words are left
        out of the passage. A seventh value is optional: an earlier remark to add, with its
        date."""
        for since, until, about, holds, video_id, at, *earlier in video.get(
            "taken_back", ()
        ):
            if any(since <= second < until for second, _ in lines):
                first, end = self._rows_of(video_id)
                later = max(r for r in range(first, end) if self._passages[r][1] <= at)
                warning = TAKEN_BACK_WARNING if holds else NEWER_WARNING
                warning = warning.format(about=about, holds=holds)
                warning += "".join(map(EARLIER.format, earlier))
                return warning, self._hit(later)
        return "", None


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
