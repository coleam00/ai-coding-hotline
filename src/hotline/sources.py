"""Which moments in the videos an answer came from, worked out from what Juno said.

Standard library only: the site imports this too.
"""

import functools
import itertools
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

_ONES = """zero one two three four five six seven eight nine ten eleven twelve thirteen
    fourteen fifteen sixteen seventeen eighteen nineteen""".split()  # noqa: SIM905
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
# A video mentioned without its title, in the words of `_words`: "in a live Q&A".
_UNNAMED = re.compile(r"\bin (?:a|another) (?:\w+ ){0,3}?(?:video|stream|q and a)\b")


@dataclass(frozen=True)
class Source:
    """A moment in a video."""

    video_id: str
    title: str
    start_seconds: int

    @property
    def url(self) -> str:
        return (
            f"https://www.youtube.com/watch?v={self.video_id}&t={self.start_seconds}s"
        )

    @property
    def clock(self) -> str:
        """The moment as YouTube shows it: 12:05, or 1:17:03 past an hour."""
        minutes, seconds = divmod(self.start_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f"{hours}:{minutes:02}:{seconds:02}"
        return f"{minutes}:{seconds:02}"


def links(sources: list[Source]) -> str:
    """The sources as JSON, with all the talk page needs to link to each one."""
    return json.dumps(
        [{"title": s.title, "url": s.url, "clock": s.clock} for s in sources]
    )


def linked_titles(shown: str) -> list[str]:
    """The titles in what `links` wrote, each once. None for "", when nothing was."""
    return list(dict.fromkeys(link["title"] for link in json.loads(shown or "[]")))


def used_in(reply: str, passages: list[dict]) -> list[Source]:
    """The sources a reply names, by title and moment.

    `passages` are what searching the videos returned (Videos._hit), latest first. Most of
    them were never used, so when it isn't clear which one a reply names, it has no source:
    missing one is better than listing one that wasn't used.

    When the video named with a moment has no passage there, no other video gets the credit.
    """
    found = {}
    for moment, titles in _said_moments(reply, passages):
        matches = _at(moment, titles, passages)
        if len({passage["video_id"] for passage in matches}) == 1:
            best = matches[0]
            source = Source(best["video_id"], best["title"], best["start_seconds"])
            found[source.video_id, source.start_seconds] = source
    return list(found.values())


def misplaced_in(reply: str, passages: list[dict], titles: Iterable[str]) -> list[str]:
    """The moments a reply gives with the title of a video that has no passage there, so a
    caller who opens that video hears something else. `titles` are those of all videos: one
    said whole names its own video, also when no search returned that."""
    return [
        moment
        for moment, named in _said_moments(reply, passages, titles)
        if not _at(moment, named, passages)
    ]


@functools.cache  # The titles stay the same, and comparing them all takes a while.
def telling_words(titles: tuple[str, ...]) -> list[tuple[str, str, str]]:
    """Each title that becomes another of `titles` when words are left out, with the first
    word that tells it apart, and the other title: "11 More Tiny Fixes", "More" and "11 Tiny
    Fixes"."""
    found = []
    words_of = {title: [word for word, _ in _words(title)] for title in titles}
    for title, words in words_of.items():
        for other, shorter in words_of.items():
            rest = iter(words)
            if words == shorter or not all(word in rest for word in shorter):
                continue
            pairs = itertools.zip_longest(words, shorter)
            told = next(word for word, same in pairs if word != same)
            written = re.search(rf"\b{told}\b", title, re.I)
            found.append((title, written[0] if written else told, other))
    return found


def _at(moment: str, titles: list[str], passages: list[dict]) -> list[dict]:
    """The passages of the videos with these titles at a moment."""
    return [
        passage
        for passage in passages
        if passage["moment"] == moment and passage["title"] in titles
    ]


def _said_moments(
    reply: str, passages: list[dict], others: Iterable[str] = ()
) -> Iterator[tuple[str, list[str]]]:
    """Each moment of the passages that a reply gives, with the titles it can belong to.

    A moment belongs to the title said last before it, or else to the first one after it.
    When a video without its title was mentioned last, as in "in another video", the moment
    is that one's, and no title gets it.
    The whole moment has to match, "about" included, or "12 minutes in" would be found
    inside "1 hour and 12 minutes in".
    """
    said = _words(reply)
    heard = [word for word, _ in said]
    named = _named_titles({passage["title"] for passage in passages}, said, others)
    text = " ".join(heard)
    for mention in _UNNAMED.finditer(text):
        place = text.count(" ", 0, mention.start())
        named[place, place] = []
    for moment in dict.fromkeys(passage["moment"] for passage in passages):
        phrase = [word for word, _ in _words(moment)]
        for place in range(len(heard)):
            if not named or heard[place : place + len(phrase)] != phrase:
                continue
            # The "in" of "5 minutes in another video" belongs to both.
            before = [span for span in named if span[0] < place + len(phrase)]
            if titles := named[max(before) if before else min(named)]:
                yield moment, titles


def _named_titles(
    titles: set[str], said: list[tuple[str, bool]], others: Iterable[str] = ()
) -> dict[tuple[int, int], list[str]]:
    """The titles a reply names, by the first and last place of their words in it.

    The model says a title's opening words but often drops the rest. It keeps the title's
    capitals, except on a first word such as "The" in mid-sentence, and two capitalized
    words are what tell a title from everyday words: "How to Actually Run" names a video,
    and "how to set up" doesn't.

    A title said whole names only its own video, also when another title goes on from there.
    Only said whole does one of `others` count: ordinary words can open one of them.
    """
    spans = {}
    whole = {}  # The same, but only the titles said to their last word.
    for title in titles.union(others):
        words = _words(title)
        for start in range(len(said)):
            matched = capitals = 0
            for (word, capital), (heard, heard_capital) in zip(
                words, said[start:], strict=False
            ):
                if word != heard or (matched and capital and not heard_capital):
                    break
                matched += 1
                capitals += capital and heard_capital
            if capitals >= 2 and (title in titles or matched == len(words)):
                span = start, start + matched - 1
                spans.setdefault(span, []).append(title)
                if matched == len(words):
                    whole.setdefault(span, []).append(title)
    # Many titles hold the opening words of another one, which isn't named by that.
    return {
        span: whole.get(span, names)
        for span, names in spans.items()
        if not any(
            other != span and other[0] <= span[0] and span[1] <= other[1]
            for other in spans
        )
    }


def _words(text: str) -> list[tuple[str, bool]]:
    """The words of a text, spelled one way, and whether each has a capital or a digit."""
    text = re.sub("['\u2019]", "", text)
    text = text.replace("&", " and ").replace("+", " plus ")
    words = []
    tens = 0  # Of the word before, when it can take a one: "twenty" in "twenty two".
    for written in re.findall(r"\w+", text):
        word = written.lower()
        if word in _TENS:
            tens = _TENS[word]
            words.append((str(tens), True))
            continue
        if word in _ONES:
            number = _ONES.index(word)
            if tens and 0 < number < 10:
                words[-1] = (str(tens + number), True)
            else:
                words.append((str(number), True))
        else:
            capital = written != word or any(c.isdigit() for c in word)
            words.append((word, capital))
        tens = 0
    return words
