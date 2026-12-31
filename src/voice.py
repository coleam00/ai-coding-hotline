"""Juno's voice: the models it speaks with, and what happens when none of them works.

LiveKit refuses a new connection to a voice model that is already at its limit, and limits
each model separately. So a line falls back to a second model, and the lines a caller must
hear even with no connection at all are played from recordings.

    uv run src/voice.py "<exact words>"    records a line into src/recordings/
"""

import asyncio
import hashlib
import logging
import sys
import wave
from collections.abc import AsyncIterable, AsyncIterator
from pathlib import Path

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    APIConnectOptions,
    APIError,
    ModelSettings,
    inference,
    utils,
)

logger = logging.getLogger("voice")

# "Hannah", a stock Fish Audio voice. Not a clone of anyone connected to the hotline, and
# never to be replaced by one (MISSION.md).
VOICE = "9a9cf47702da476aa4629e2506d4a857"

# All three speak with that voice. Our own checks have a model to themselves, so that they
# never hold a connection a caller needs.
MODEL = "fishaudio/s3-pro"
BACKUP_MODEL = "fishaudio/s2.1-pro"
CHECK_MODEL = "fishaudio/s2-pro"

RECORDINGS_FOLDER = Path(__file__).parent / "recordings"
SAMPLE_RATE = 24000  # Of the recordings, which are mono and 16-bit.
# At the start of a recording. A phone line can swallow the first moment of a call, and
# the first word with it.
LEAD_SECONDS = 0.4

# Said before hanging up on a caller when no voice works.
NO_VOICE_MESSAGE = (
    "Sorry, I can't talk right now. Please call back in a few minutes. Goodbye."
)


def tts_for(model: str) -> inference.TTS:
    return inference.TTS(
        model=model,
        voice=VOICE,
        language="en",
        sample_rate=SAMPLE_RATE,
        # LiveKit's own fallback is another company's voice, which may read tags aloud.
        disable_system_default_fallback=True,
    )


async def speak(
    speaker: Agent, text: AsyncIterable[str], model_settings: ModelSettings
) -> AsyncIterator[rtc.AudioFrame]:
    """The line in Juno's voice, from the backup model when the main one fails.

    Ends the call when neither works. The session's userdata must be its CallTime.
    """
    started = False
    # Read by a task of its own. LiveKit cancels its reader when the main voice fails, and
    # that would end `text` itself, leaving the backup with half a line.
    line = utils.aio.Chan[str]()

    async def read() -> None:
        try:
            async for chunk in text:
                line.send_nowait(chunk)
        finally:
            line.close()

    reading = asyncio.create_task(read())
    words, same_words = utils.aio.itertools.tee(line, 2)
    try:
        try:
            async for frame in Agent.default.tts_node(speaker, words, model_settings):
                started = True
                yield frame
            return
        except APIError as error:
            if started:
                raise
            _log_failure(speaker.session.tts.model, error)
        try:
            async for frame in _speak_with_backup(same_words):
                started = True
                yield frame
        except APIError as error:
            _log_failure(BACKUP_MODEL, error)
            # A line with nothing to pronounce is no reason to hang up. LiveKit raises a
            # plain APIError for it, as for an error its server reports, but without a body.
            nothing_to_say = type(error) is APIError and error.body is None
            if not started and not nothing_to_say:
                speaker.session.userdata.end_now(NO_VOICE_MESSAGE, "no voice works")
            raise
    finally:
        await utils.aio.cancel_and_wait(reading)


def _log_failure(model: str, error: APIError) -> None:
    # Never the message, which could repeat what is being said.
    logger.error(
        "%s did not speak: %s %s",
        model,
        type(error).__name__,
        getattr(error, "status_code", ""),
    )


async def _speak_with_backup(text: AsyncIterable[str]) -> AsyncIterator[rtc.AudioFrame]:
    # Made for each line, so that a normal call never holds a second connection.
    backup = tts_for(BACKUP_MODEL)
    # As LiveKit does for the session's own voice. Without it a tag can be split in two,
    # and then it is read aloud.
    backup._set_expressive(True)
    try:
        async with backup.stream(conn_options=APIConnectOptions(max_retry=1)) as stream:

            async def push() -> None:
                async for chunk in text:
                    stream.push_text(chunk)
                stream.end_input()

            pushing = asyncio.create_task(push())
            try:
                async for event in stream:
                    yield event.frame
            finally:
                await utils.aio.cancel_and_wait(pushing)
    finally:
        await backup.aclose()


def recording_path(text: str) -> Path:
    """Named after the model, the voice and the words, so changing one needs a new file."""
    spoken = "\n".join((MODEL, VOICE, text))
    return RECORDINGS_FOLDER / f"{hashlib.sha256(spoken.encode()).hexdigest()[:12]}.wav"


def load_recording(text: str) -> bytes:
    path = recording_path(text)
    if not path.exists():
        raise FileNotFoundError(
            f'{path} is missing. Make it with: uv run src/voice.py "{text}"'
        )
    with wave.open(str(path), "rb") as file:
        return file.readframes(file.getnframes())


async def play(recording: bytes) -> AsyncIterator[rtc.AudioFrame]:
    """The recording as the audio of one `say()`."""
    step = SAMPLE_RATE // 50 * 2  # 20 ms of 16-bit samples.
    for start in range(0, len(recording), step):
        samples = recording[start : start + step]
        yield rtc.AudioFrame(samples, SAMPLE_RATE, 1, len(samples) // 2)


async def record(text: str) -> Path:
    async with utils.http_context.open():
        tts = tts_for(MODEL)
        try:
            audio = await tts.synthesize(text).collect()
        finally:
            await tts.aclose()
    path = recording_path(text)
    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(
            bytes(2 * round(SAMPLE_RATE * LEAD_SECONDS)) + bytes(audio.data)
        )
    return path


if __name__ == "__main__":
    load_dotenv(".env.local")
    print(asyncio.run(record(sys.argv[1])))
