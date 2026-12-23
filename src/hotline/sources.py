"""Which moments in the videos an answer came from, worked out from what Juno said.

Standard library only: the site imports this too.
"""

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


def used_in(reply: str, passages: list[dict]) -> list[Source]:
    """The sources a reply names, by title and moment.

    `passages` are what searching the videos returned (Videos._hit), latest first. Most of
    them were never used, so a reply that names no title or no moment has no source:
    missing one is better than listing one that wasn't used.

    The model says a title's opening words but often drops the rest, and may say its
    numbers as words. The whole moment has to match, "about" included, or "12 minutes in"
    would be found inside "1 hour and 12 minutes in".
    """
    said = _words(reply)
    found = {}
    for moment in dict.fromkeys(passage["moment"] for passage in passages):
        candidates = [passage for passage in passages if passage["moment"] == moment]
        phrase = _words(moment)
        for place in range(len(said)):
            if said[place : place + len(phrase)] != phrase:
                continue
            best, best_key = None, None
            for passage in candidates:
                for start, matched in _title_places(_words(passage["title"]), said):
                    # A title before the moment, then the nearest, then the fullest.
                    before = start < place
                    key = (before, start if before else -start, matched)
                    if best_key is None or key > best_key:
                        best, best_key = passage, key
            if best:
                source = Source(best["video_id"], best["title"], best["start_seconds"])
                found[source.video_id, source.start_seconds] = source
    return list(found.values())


def _title_places(title: list[str], said: list[str]) -> list[tuple[int, int]]:
    """Where a title's opening words are said, and how many of them in a row."""
    places = []
    for start in range(len(said)):
        matched = 0
        for word, heard in zip(title, said[start:], strict=False):
            if word != heard:
                break
            matched += 1
        if matched and matched >= min(2, len(title)):
            places.append((start, matched))
    return places


def _words(text: str) -> list[str]:
    """The words of a text, written the same way however the model spelled them."""
    text = re.sub("['\u2019]", "", text.lower())
    text = text.replace("&", " and ").replace("+", " plus ")
    words = []
    tens = 0  # Of the word before, when it can take a one: "twenty" in "twenty two".
    for word in re.findall(r"\w+", text):
        if word in _TENS:
            tens = _TENS[word]
            words.append(str(tens))
            continue
        if word in _ONES:
            number = _ONES.index(word)
            if tens and 0 < number < 10:
                words[-1] = str(tens + number)
            else:
                words.append(str(number))
        else:
            words.append(word)
        tens = 0
    return words
