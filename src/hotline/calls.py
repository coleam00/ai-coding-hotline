"""Records each real call without ever getting in its way."""

import asyncio
import logging
import os
from datetime import datetime, timezone

from livekit import rtc
from livekit.agents import AgentSession, AgentStateChangedEvent, JobContext

from hotline import record
from hotline.callers import identify

logger = logging.getLogger("hotline")

SAVE_TIMEOUT_SECONDS = 5  # The SDK gives the whole shutdown 10 seconds.


def record_call(ctx: JobContext, session: AgentSession) -> None:
    """Record this call in the background. Call it before the session starts.

    Never raises, and never touches the database before the first agent audio, so a slow
    or missing record can't delay or break a call.

    The time to first audio runs from the caller joining the room to the first audio
    leaving the agent. It includes starting the agent, and leaves out the ringing before
    the room and the network on the way to the caller's ear.
    """
    try:
        _record_call(ctx, session)
    except Exception as error:
        logger.warning("could not start recording the call: %s", type(error).__name__)


def _record_call(ctx: JobContext, session: AgentSession) -> None:
    if ctx.is_fake_job() or ctx.simulation_context() is not None:
        return  # The local console, the debugger or a simulation, not a real call.

    settings = ("DATABASE_URL", "CALLER_HASH_SALT")
    if missing := [name for name in settings if not os.environ.get(name)]:
        logger.warning("calls are not recorded: %s not set", " and ".join(missing))
        return
    salt = os.environ["CALLER_HASH_SALT"]

    call: record.Call | None = None
    caller_identity: str | None = None
    first_audio_at: float | None = None
    first_save: asyncio.Task | None = None  # Kept so it isn't garbage collected.

    async def save() -> None:
        try:
            await asyncio.wait_for(
                asyncio.to_thread(record.save_call, call), SAVE_TIMEOUT_SECONDS
            )
        except Exception as error:
            # Only the class name: see record.connect.
            logger.warning("could not record the call: %s", type(error).__name__)

    def save_first_audio() -> None:
        nonlocal first_save
        if call is None or first_audio_at is None:
            return
        waited = first_audio_at - call.started_at.timestamp()
        call.first_audio_ms = max(0, round(waited * 1000))
        first_save = asyncio.create_task(save())

    async def on_caller(_: JobContext, participant: rtc.RemoteParticipant) -> None:
        nonlocal call, caller_identity
        if call is not None:
            return
        caller = identify(participant, salt)
        if caller is None:
            logger.info("participant did not come by phone or the site, not counted")
            return
        started_at = participant.joined_at or datetime.now(timezone.utc)
        call = record.Call(caller, started_at)
        caller_identity = participant.identity
        save_first_audio()

    def on_agent_state(event: AgentStateChangedEvent) -> None:
        nonlocal first_audio_at
        if first_audio_at is None and event.new_state == "speaking":
            first_audio_at = event.created_at
            save_first_audio()

    def on_participant_left(participant: rtc.RemoteParticipant) -> None:
        if call is not None and participant.identity == caller_identity:
            call.ended_at = datetime.now(timezone.utc)

    async def on_shutdown() -> None:
        if call is not None:
            call.ended_at = call.ended_at or datetime.now(timezone.utc)
            await save()

    ctx.add_participant_entrypoint(on_caller)
    session.on("agent_state_changed", on_agent_state)
    ctx.room.on("participant_disconnected", on_participant_left)
    ctx.add_shutdown_callback(on_shutdown)
