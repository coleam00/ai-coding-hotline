"""Which moments in the videos an answer came from, worked out from what Juno said.

Standard library only: the site imports this too.
"""

import json
import re
from dataclasses import dataclass

_ONES = """zero one two three four five six seven eight nine ten eleven twelve thirteen
    fourteen fifteen sixteen seventeen eighteen nineteen""".split()  # noqa: SIM905
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}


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


def used_in(reply: str, passages: list[dict]) -> list[Source]:
    """The sources a reply names, by title and moment.

    `passages` are what searching the videos returned (Videos._hit), latest first. Most of
    them were never used, so when it isn't clear which one a reply names, it has no source:
    missing one is better than listing one that wasn't used.

    A moment belongs to the title said last before it, or else to the first one after it.
    When that video has no passage at the moment, no other video gets the credit. The whole
    moment has to match, "about" included, or "12 minutes in" would be found inside
    "1 hour and 12 minutes in".
    """
    said = _words(reply)
    heard = [word for word, _ in said]
    named = _named_titles({passage["title"] for passage in passages}, said)
    found = {}
    for moment in dict.fromkeys(passage["moment"] for passage in passages):
        phrase = [word for word, _ in _words(moment)]
        for place in range(len(heard)):
            if not named or heard[place : place + len(phrase)] != phrase:
                continue
            before = [span for span in named if span[0] < place]
            titles = named[max(before) if before else min(named)]
            matches = [
                passage
                for passage in passages
                if passage["moment"] == moment and passage["title"] in titles
            ]
            if len({passage["video_id"] for passage in matches}) == 1:
                best = matches[0]
                source = Source(best["video_id"], best["title"], best["start_seconds"])
                found[source.video_id, source.start_seconds] = source
    return list(found.values())


def _named_titles(
    titles: set[str], said: list[tuple[str, bool]]
) -> dict[tuple[int, int], list[str]]:
    """The titles a reply names, by the first and last place of their words in it.

    The model says a title's opening words but often drops the rest. It keeps the title's
    capitals, and two capitalized words are what tell a title from everyday words: "How to
    Actually Run" names a video, and "how to set up" doesn't.
    """
    spans = {}
    for title in titles:
        words = _words(title)
        for start in range(len(said)):
            matched = capitals = 0
            for (word, capital), (heard, heard_capital) in zip(
                words, said[start:], strict=False
            ):
                if word != heard or (capital and not heard_capital):
                    break
                matched += 1
                capitals += capital
            if capitals >= 2:
                spans.setdefault((start, start + matched - 1), []).append(title)
    # Many titles hold the opening words of another one, which isn't named by that.
    return {
        span: names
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
