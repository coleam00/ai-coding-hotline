"""How the commands and file names Juno writes are said aloud, so a caller can type them.

The prompt has Juno write each as it is typed, between backticks. The words for its
symbols are chosen here and not by the model, which dropped dashes and made up flags when
it had to spell a command out itself, and said "dot text" for ".txt".
"""

import re
from collections.abc import AsyncIterable, AsyncIterator

SYMBOLS = {
    "-": "dash",
    ".": "dot",
    "/": "slash",
    "\\": "backslash",
    "~": "tilde",
    "_": "underscore",
    "=": "equals",
    ":": "colon",
    ";": "semicolon",
    ",": "comma",
    "@": "at",
    "+": "plus",
    "*": "star",
    "^": "caret",
    "#": "hash",
    "%": "percent",
    "&": "ampersand",
    "|": "pipe",
    "$": "dollar sign",
    "!": "exclamation mark",
    "?": "question mark",
    "<": "less than",
    ">": "greater than",
    "(": "open parenthesis",
    ")": "close parenthesis",
    "[": "open bracket",
    "]": "close bracket",
    "{": "open brace",
    "}": "close brace",
    '"': "quote",
    "'": "single quote",
}

# Now and then the model puts one of the voice's tags inside a command. It isn't typed.
VOICE_TAG = re.compile(r"</?expr\b[^<>]*>")
# <name> or [name] standing alone is a blank to fill in: its brackets aren't typed.
BLANK = re.compile(r"(?<!\S)(?:<([^<>]+)>|\[([^\[\]]+)\])(?!\S)")
# The letters after a single dash, as in -b, -D or -am.
LETTERS = re.compile(r"(?<!\S)-([A-Za-z]+)")
# A caller can guess the space between two words and the one before a flag. Next to any
# other symbol they can't: "app dot" is both `app .` and `app.`.
UNGUESSABLE_SPACE = re.compile(r"(?<![^\W_]) | (?!-{0,2}[^\W_])")


def spoken(command: str) -> str:
    """`git branch -D old` becomes "git branch dash capital D old"."""
    command = VOICE_TAG.sub("", command)
    command = BLANK.sub(lambda blank: blank[1] or blank[2], command)
    command = UNGUESSABLE_SPACE.sub(" space ", " ".join(command.split()))
    command = LETTERS.sub(
        lambda flag: (
            "-" + " ".join(f"capital {x}" if x.isupper() else x for x in flag[1]) + " "
        ),
        command,
    )
    said = "".join(f" {SYMBOLS[x]} " if x in SYMBOLS else x for x in command)
    return " ".join(said.split())


async def speak_commands(text: AsyncIterable[str]) -> AsyncIterator[str]:
    """Puts each command or file name between backticks into spoken words, on the way to
    the voice.

    Everything else passes straight through, so only these wait for their end."""
    command: str | None = None  # what has arrived since an opening backtick
    async for chunk in text:
        said = ""
        for i, part in enumerate(chunk.split("`")):
            if i and command is None:
                command = ""
            elif i:
                said += spoken(command)
                command = None
            if command is None:
                said += part
            else:
                command += part
        if said:
            yield said
    if command:  # never closed, so there is no telling where the command ends
        yield command
