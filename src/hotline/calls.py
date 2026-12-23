"""Records each real call and decides how long it may last, without getting in its way."""

import asyncio
import json
import logging
import os
from datetime import datetime, timezone

from livekit import rtc
from livekit.agents import (
    AgentSession,
    AgentStateChangedEvent,
    CloseEvent,
    ConversationItemAddedEvent,
    FunctionToolsExecutedEvent,
    JobContext,
)

from hotline import allowance, record
from hotline.allowance import Grant
from hotline.callers import identify
from hotline.sources import used_in

logger = logging.getLogger("hotline")

CHECK_TIMEOUT_SECONDS = 3  # About as long as the disclosure takes to say.
SAVE_TIMEOUT_SECONDS = 5  # The SDK gives the whole shutdown 10 seconds.

# Juno's tools that return passages of the videos.
VIDEO_TOOLS = ("search_videos", "read_transcript")


def record_call(
    ctx: JobContext, session: AgentSession, max_seconds: int
) -> asyncio.Future[Grant]:
    """Record this call in the background. Call it before the session starts.

    Returns the time the caller is granted, which is known soon after they join: the check
    runs beside the disclosure, and gives up on the record after CHECK_TIMEOUT_SECONDS.
    If nobody joins, it is never known.

    Never raises, and the database is only used in threads, so a slow or missing record
    can't delay the first words or break a call.

    The time to first audio runs from the caller joining the room to the first audio
    leaving the agent. It includes starting the agent, and leaves out the ringing before
    the room and the network on the way to the caller's ear.
    """
    grant: asyncio.Future[Grant] = asyncio.get_running_loop().create_future()
    try:
        _record_call(ctx, session, max_seconds, grant)
    except Exception as error:
        logger.warning("could not start recording the call: %s", type(error).__name__)
        grant.set_result(Grant(max_seconds))
    return grant


def _record_call(
    ctx: JobContext,
    session: AgentSession,
    max_seconds: int,
    grant: asyncio.Future[Grant],
) -> None:
    if ctx.is_fake_job() or ctx.simulation_context() is not None:
        # The local console, the debugger or a simulation, not a real call.
        grant.set_result(Grant(max_seconds))
        return

    settings = ("DATABASE_URL", "CALLER_HASH_SALT")
    missing = [name for name in settings if not os.environ.get(name)]
    if missing:
        logger.warning("calls are not recorded: %s not set", " and ".join(missing))
    # The limit still has to tell callers apart without the salt, so it borrows a secret
    # the agent can't run without. Nothing is recorded then, so those ids are never stored.
    salt = os.environ.get("CALLER_HASH_SALT") or os.environ["LIVEKIT_API_SECRET"]

    call: record.Call | None = None
    first_audio_at: float | None = None
    saves: set[asyncio.Task] = set()  # Kept so they aren't garbage collected.
    # Everything Juno was shown, latest first: a follow-up can be answered from an earlier
    # search.
    passages: list[dict] = []

    async def save() -> None:
        if missing:
            return
        try:
            await asyncio.wait_for(
                asyncio.to_thread(record.save_call, call), SAVE_TIMEOUT_SECONDS
            )
        except Exception as error:
            # Only the class name: see record.connect.
            logger.warning("could not record the call: %s", type(error).__name__)

    def save_soon() -> None:
        task = asyncio.create_task(save())
        saves.add(task)
        task.add_done_callback(saves.discard)

    def save_first_audio() -> None:
        if call is None or first_audio_at is None:
            return
        waited = first_audio_at - call.started_at.timestamp()
        call.first_audio_ms = max(0, round(waited * 1000))
        save_soon()

    async def check_allowance() -> Grant:
        if not missing:
            try:
                used = await asyncio.wait_for(
                    asyncio.to_thread(record.start_call, call, max_seconds),
                    CHECK_TIMEOUT_SECONDS,
                )
                return allowance.grant(call.caller, used, max_seconds)
            except Exception as error:
                logger.warning(
                    "could not check the daily limit in the record: %s",
                    type(error).__name__,
                )
        try:
            return allowance.outage_grant(call.caller, call.started_at, max_seconds)
        except Exception as error:
            # Nothing is left to count with, and serving uncounted calls has no limit.
            logger.error("refusing an uncountable call: %s", type(error).__name__)
            return Grant(0, call.caller.kind == "withheld")

    async def on_caller(_: JobContext, participant: rtc.RemoteParticipant) -> None:
        nonlocal call
        if call is not None:
            return
        caller = identify(participant, salt)
        if caller is None:
            logger.info("participant did not come by phone or the site, not counted")
            granted = Grant(max_seconds)
        else:
            started_at = participant.joined_at or datetime.now(timezone.utc)
            call = record.Call(caller, started_at)
            save_first_audio()
            granted = await check_allowance()
        if not grant.done():
            grant.set_result(granted)

    def on_agent_state(event: AgentStateChangedEvent) -> None:
        nonlocal first_audio_at
        if first_audio_at is None and event.new_state == "speaking":
            first_audio_at = event.created_at
            save_first_audio()

    # These two log only the class name of an error. Its message could repeat what was said.
    def on_tools_executed(event: FunctionToolsExecutedEvent) -> None:
        try:
            for output in event.function_call_outputs:
                if output.name in VIDEO_TOOLS and not output.is_error:
                    passages[:0] = json.loads(output.output)["passages"]
        except Exception as error:
            logger.warning("could not read a video lookup: %s", type(error).__name__)

    # A reply is added once it has been played, with only the part that was heard.
    def on_item_added(event: ConversationItemAddedEvent) -> None:
        item = event.item
        if call is None or item.type != "message" or item.role != "assistant":
            return
        try:
            used = used_in(item.text_content or "", passages)
            new = [source for source in used if source not in call.sources]
            if new:
                call.sources += new
                save_soon()
        except Exception as error:
            logger.warning("could not tell a reply's videos: %s", type(error).__name__)

    # The session closes when the caller hangs up, but not when their connection drops and
    # they may come back. The job can go on for a while after, and until the end is saved
    # this call counts in full against a caller who redials.
    def on_session_closed(_: CloseEvent) -> None:
        if call is not None:
            call.ended_at = datetime.now(timezone.utc)
            save_soon()

    async def on_shutdown() -> None:
        if call is not None:
            call.ended_at = call.ended_at or datetime.now(timezone.utc)
            await save()

    session.on("agent_state_changed", on_agent_state)
    session.on("function_tools_executed", on_tools_executed)
    session.on("conversation_item_added", on_item_added)
    session.on("close", on_session_closed)
    ctx.add_shutdown_callback(on_shutdown)
    ctx.add_participant_entrypoint(on_caller)
