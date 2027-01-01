"""Which moments in the videos an answer came from, worked out from what Juno said.

Standard library only: the site imports this too.
"""

import functools
import itertools
import json
import logging
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import NamedTuple

logger = logging.getLogger("hotline")

_ONES = """zero one two three four five six seven eight nine ten eleven twelve thirteen
    fourteen fifteen sixteen seventeen eighteen nineteen""".split()  # noqa: SIM905
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_ROUND = {str(tens) for tens in _TENS.values()}
# A video mentioned as one, in the words of `_words`: "in a live Q&A", "in the 2025 video" or
# "in a video called". No "in" or "the" can follow, because the next sentence starts there: "in
# the terminal. In another video".
_MENTION = re.compile(
    r"\bin (an?|another|the|that|his) (?:(?!(?:in|an?|another|the|that|this|his)\b)\w+ ){0,3}?"
    r"(?:video|stream|q and a(?: video)?)\b(?: (?:called|titled|named)\b)?"
)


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


class _Word(NamedTuple):
    """A word of a text, spelled one way, and where it is written there."""

    word: str
    capital: bool  # Or a digit.
    start: int
    end: int


def passages_in(output: str) -> list[dict]:
    """The passages that one search or reading returned to Juno. The later video of words
    that were taken back is one too, because Juno is told to name it."""
    found = json.loads(output)["passages"]
    return found + [p["taken_back_later"] for p in found if "taken_back_later" in p]


def links(sources: list[Source]) -> str:
    """The sources as JSON, with all the talk page needs to link to each one."""
    return json.dumps(
        [{"title": s.title, "url": s.url, "clock": s.clock} for s in sources]
    )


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


class RightTitles:
    """Corrects a reply while it is being written: a title said right before a moment of
    another video becomes that video's, so that a caller who opens it hears what Juno said.

    It changes a title only when exactly one video found has that moment: in this turn, or
    else in the whole call. It never changes the moment. `now` is what this turn's lookups
    returned and `passages` what all of the call's did, latest first. `titles` are those of
    all videos.
    """

    def __init__(
        self, now: list[dict], passages: list[dict], titles: Iterable[str]
    ) -> None:
        self._now = now
        self._passages = passages
        self._titles = set(titles)
        found = {passage["title"] for passage in passages}
        names = {
            tuple(word for word, _ in _known(name))
            for _, name in _names(found, self._titles)
        }
        self._names = names - {()}
        moments = {passage["moment"] for passage in passages}
        self._openings = {
            tuple(words[:count])
            for words in ([word for word, _ in _known(moment)] for moment in moments)
            for count in range(1, len(words) + 1)
        }
        self._reply = ""  # As the model wrote it.
        self._passed = 0  # How much of it has been passed on.

    def add(self, text: str) -> str:
        """What can be said once the model has written `text` too."""
        self._reply += text
        return self._pass_on(self._settled())

    def rest(self) -> str:
        """What was still held back, when nothing follows it."""
        return self._pass_on(len(self._reply))

    def _settled(self) -> int:
        """How much of the reply can no longer change: all before the first words that can
        still become a title and its moment, or a moment alone."""
        said = _located(self._reply[self._passed :])
        if not said:
            return len(self._reply)
        # More letters can follow the last word, and "two" can follow "fifty".
        heard = [word.word for word in said[:-1]]
        if heard and heard[-1] in _ROUND:
            heard.pop()
        places = {}
        for place, word in enumerate(heard):
            places.setdefault(word, []).append(place)
        first = len(heard)
        for place in range(len(heard)):
            if tuple(heard[place:]) in self._openings:
                first = place
                break
        for name in self._names:
            for place in places.get(name[0], ()):
                if place >= first:
                    break
                after = place
                for word, same in zip(name, heard[place:], strict=False):
                    if word != same:
                        break
                    after += 1
                if after == len(heard) or tuple(heard[after:]) in self._openings:
                    first = place
        return self._passed + said[first].start

    def _pass_on(self, end: int) -> str:
        """The reply from where it was left up to `end`, corrected."""
        text, at = "", self._passed
        self._passed = end
        # A moment is held back until it is whole, so it is never in two parts of the reply.
        if not _moments_in(_located(self._reply[at:end]), self._passages):
            return self._reply[at:end]
        for start, stop, words, wrong in self._corrections(self._reply[:end]):
            if start < at:  # Passed on already.
                continue
            text += self._reply[at:start] + words
            at = stop
            if wrong:  # Titles of videos, and never the reply.
                logger.info(
                    "corrected a video's title", extra={"wrong": wrong, "right": words}
                )
        return text + self._reply[at:end]

    def _corrections(self, reply: str) -> list[tuple[int, int, str, list[str]]]:
        """What to write in place of which parts of the reply, from left to right, each with
        the titles that were wrong there."""
        said = _located(reply)
        found, wrong = [], None
        for place, moment, span, named in sorted(
            _placed_moments(said, self._passages, self._titles)
        ):
            first, last = span
            if last == place - 1:
                wrong = None
                if title := self._right_title(moment, named):
                    stop = said[last].end
                    # Such as the bracket that closes the title.
                    ends = [known[_located(known)[-1].end :] for known in named]
                    closing = [end for end in ends if reply.startswith(end, stop)]
                    stop += max(map(len, closing), default=0)
                    found.append((said[first].start, stop, title, named))
                    wrong = span
            # A later moment without a title was about the title that is now gone.
            elif span == wrong and (own := _at(moment, named, self._passages)):
                start = said[place].start
                found.append((start, start, f"in {own[0]['title']}, ", []))
                wrong = None
        return found

    def _right_title(self, moment: str, named: list[str]) -> str | None:
        """The title to say with a moment in place of `named`, or None to leave that."""
        # When this turn found the named video too, only what it found of it counts. Juno
        # gave a moment of another video with that title, and an earlier turn had found
        # something else there.
        own = [p for p in self._now if p["title"] in named] or self._passages
        if _at(moment, named, own):
            return None
        at = [p for p in self._now if p["moment"] == moment] or [
            p for p in self._passages if p["moment"] == moment
        ]
        title, minute = at[0]["title"], round(at[0]["start_seconds"] / 60)
        if title in named or len({passage["video_id"] for passage in at}) != 1:
            return None
        # The title can be right and the moment rounded: "about 1 hour in" for 58:59.
        if minute % 60 == 0 and any(
            p["title"] in named and abs(p["start_seconds"] / 60 - minute) < 2
            for p in own
        ):
            return None
        return title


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
    """Each moment of the passages that a reply gives, with the titles it can belong to."""
    for _, moment, _, titles in _placed_moments(_located(reply), passages, others):
        if titles:
            yield moment, titles


def _placed_moments(
    said: list[_Word], passages: list[dict], others: Iterable[str]
) -> Iterator[tuple[int, str, tuple[int, int], list[str]]]:
    """Each moment of the passages that was said: its place among the words, the moment, the
    first and last place of the title it belongs to, and the videos' titles which that can be.

    A moment belongs to the title said last before it, or else to the first one after it.
    A mention of a video counts as a title too. "In a video called" means the title that
    follows, and "in the 2025 video" each of the passages' titles with 2025 in it. "In
    another video" doesn't tell which one, so no title gets the moment. "In that same video"
    is still the title said last.
    The whole moment has to match, "about" included, or "12 minutes in" would be found
    inside "1 hour and 12 minutes in".
    """
    places = _moments_in(said, passages)
    if not places:  # Comparing all the titles takes longer.
        return
    returned = {passage["title"] for passage in passages}
    named = _named_titles(returned, said, others)
    titles_from = {start: titles for (start, _), titles in named.items()}
    text = " ".join(word.word for word in said)
    for mention in _MENTION.finditer(text):
        place = text.count(" ", 0, mention.start())
        end = text.count(" ", 0, mention.end()) + 1
        titles = titles_from.get(end, [])
        if not titles and mention[1] in ("the", "that", "his"):
            telling = {word.word for word in said[place + 2 : end] if word.capital}
            if telling:
                titles = [t for t in returned if telling <= {w for w, _ in _known(t)}]
            if not titles:
                continue
        named[place, place] = titles
    if not named:
        return
    for place, moment, length in places:
        # The "in" of "5 minutes in another video" belongs to both.
        before = [span for span in named if span[0] < place + length]
        span = max(before) if before else min(named)
        yield place, moment, span, named[span]


def _moments_in(said: list[_Word], passages: list[dict]) -> list[tuple[int, str, int]]:
    """The moments of the passages among these words: the place of each, the moment, and how
    many words it has."""
    heard = [word.word for word in said]
    phrases = {
        moment: [word for word, _ in _known(moment)]
        for moment in dict.fromkeys(passage["moment"] for passage in passages)
    }
    return [
        (place, moment, len(phrase))
        for moment, phrase in phrases.items()
        for place in range(len(heard))
        if heard[place : place + len(phrase)] == phrase
    ]


def _names(titles: set[str], others: Iterable[str]) -> list[tuple[str, str]]:
    """What can name each video: its title, and the later parts of one of `titles`."""
    names = [(title, title) for title in titles.union(others)]
    return names + [(t, part) for t in titles for part in t.split(" - ")[1:]]


def _named_titles(
    titles: set[str], said: list[_Word], others: Iterable[str]
) -> dict[tuple[int, int], list[str]]:
    """The titles a reply names, by the first and last place of their words in it.

    The model says a title's opening words but often drops the rest. It keeps the title's
    capitals, except on a first word such as "The" in mid-sentence, and two capitalized
    words are what tell a title from everyday words: "How to Actually Run" names a video,
    and "how to set up" doesn't.

    It also drops what comes before a " - ", such as "LIVE". So a later part of a title names
    the video too, but only said whole: its opening words can be the title of another one.

    A title said whole names only its own video, also when another title goes on from there.
    Only said whole does one of `others` count: ordinary words can open one of them.
    """
    spans = {}
    whole = {}  # The same, but only the titles said to their last word.
    places = {}
    for place, heard in enumerate(said):
        places.setdefault(heard.word, []).append(place)
    for title, name in _names(titles, others):
        words = _known(name)
        for start in places.get(words[0][0], ()) if words else ():
            matched = capitals = 0
            for (word, capital), (heard, heard_capital, *_) in zip(
                words, said[start:], strict=False
            ):
                if word != heard or (matched and capital and not heard_capital):
                    break
                matched += 1
                capitals += capital and heard_capital
            if capitals >= 2 and (name in titles or matched == len(words)):
                span = start, start + matched - 1
                spans.setdefault(span, []).append(title)
                if name == title and matched == len(words):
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
    return [(word.word, word.capital) for word in _located(text)]


# For titles and moments, which are compared again with every few letters of a reply.
_known = functools.lru_cache(maxsize=4096)(_words)


def _located(text: str) -> list[_Word]:
    """The words of a text, and where each one is in it.

    The model sometimes writes "&" as "&amp;".
    """
    words = []
    tens = 0  # Of the word before, when it can take a one: "twenty" in "twenty two".
    for found in re.finditer(r"&(?:amp;)?|\+|\w+(?:['\u2019]+\w+)*", text):
        written = re.sub("['\u2019]", "", found[0])
        written = {"&": "and", "&amp;": "and", "+": "plus"}.get(written, written)
        word = written.lower()
        start, end = found.span()
        if word in _TENS:
            tens = _TENS[word]
            words.append(_Word(str(tens), True, start, end))
            continue
        if word in _ONES:
            number = _ONES.index(word)
            if tens and 0 < number < 10:
                start = words.pop().start
                number += tens
            words.append(_Word(str(number), True, start, end))
        else:
            capital = written != word or any(c.isdigit() for c in word)
            words.append(_Word(word, capital, start, end))
        tens = 0
    return words
