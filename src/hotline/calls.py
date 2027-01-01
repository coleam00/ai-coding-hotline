"""Records each real call and decides how long it may last, without getting in its way."""

import asyncio
import json
import logging
import math
import os
from collections.abc import Callable, Coroutine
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

from hotline import (
    FREE_SECONDS_ATTRIBUTE,
    SOURCES_ATTRIBUTE,
    allowance,
    purchases,
    record,
)
from hotline.allowance import Grant
from hotline.callers import identify
from hotline.purchases import Redemption
from hotline.sources import Source, linked_titles, links, used_in
from voice import LEAD_SECONDS

logger = logging.getLogger("hotline")

CHECK_TIMEOUT_SECONDS = 3  # About as long as the disclosure takes to say.
SAVE_TIMEOUT_SECONDS = 5  # The SDK gives the whole shutdown 10 seconds.
REDEEM_TIMEOUT_SECONDS = 5  # The caller is waiting in silence.
SHOW_TIMEOUT_SECONDS = 2  # The goodbye waits for this before it is said.

# Juno's tools that return passages of the videos.
VIDEO_TOOLS = ("search_videos", "read_transcript")

_running: set[asyncio.Task] = set()  # Kept so they aren't garbage collected.


class CallTime:
    """How long this call may last, and whether it must end now. The only thing that says
    so while it runs."""

    def __init__(self, max_seconds: float) -> None:
        self.max_seconds = max_seconds  # The longest it may last, whatever is granted.
        # What the caller is granted when they join. Never known if nobody joins.
        self.first: asyncio.Future[Grant] = asyncio.get_running_loop().create_future()
        self.grant: Grant | None = None  # What holds now.
        # What Juno says before hanging up and the reason that is logged, once the call
        # can't go on, whatever time is left.
        self.last_words: tuple[str, str] | None = None
        # When it ends if nothing ends it sooner, on time.monotonic()'s clock. Kept by
        # agent.end_call_at_limit.
        self.ends = math.inf
        self.ending = False  # The caller has been told that the end is near.
        self.changed = asyncio.Event()  # Set whenever `grant` or `last_words` is.
        # Checks an access code, in a thread. None on a call that can't take one.
        self.check_code: Callable[[str], Redemption] | None = None
        # Shows every grant on the caller's page. None on a call without one.
        self.on_grant: Callable[[Grant], None] | None = None
        # The titles that the caller's page links to now. None on a call without one.
        self.videos_on_page: Callable[[], list[str]] | None = None
        self._checking = asyncio.Lock()

    def set(self, grant: Grant) -> None:
        self.grant = grant
        if not self.first.done():
            self.first.set_result(grant)
        self.changed.set()
        if self.on_grant is not None:
            self.on_grant(grant)

    def end_now(self, message: str, reason: str) -> None:
        self.last_words = message, reason
        self.changed.set()

    async def redeem(self, code: str) -> Redemption:
        """Raise the grant if the code is good. Nothing else a caller says can."""
        # Shielded, because cancelling the wait would cancel the future for everyone.
        await asyncio.shield(self.first)
        async with self._checking:
            if self.grant.paid:
                return Redemption("already", self.grant)
            if self.check_code is None:
                return Redemption("unavailable", self.grant)
            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(self.check_code, code), REDEEM_TIMEOUT_SECONDS
                )
            except Exception as error:
                # Only the class name: see record.connect.
                logger.warning("could not check a code: %s", type(error).__name__)
                return Redemption("unavailable", self.grant)
            if result.outcome == "accepted":
                self.set(result.grant)
            return result

    async def settled(self) -> Grant | None:
        """The grant, once no code is being checked."""
        async with self._checking:
            return self.grant


async def show_on_page(ctx: JobContext, attribute: str, value: str) -> None:
    """Give the caller's talk page something to show. A failure is only logged."""
    try:
        await asyncio.wait_for(
            ctx.room.local_participant.set_attributes({attribute: value}),
            SHOW_TIMEOUT_SECONDS,
        )
    except Exception as error:
        # Only the class name: the message could repeat the value.
        logger.warning(
            "could not send %s to the page: %s", attribute, type(error).__name__
        )


def _in_background(work: Coroutine) -> None:
    task = asyncio.create_task(work)
    _running.add(task)
    task.add_done_callback(_running.discard)


def _show_sources(ctx: JobContext, sources: list[Source]) -> None:
    """Link to these on the caller's page. Always all of the call's, so that this also
    makes up for a send that failed."""
    _in_background(show_on_page(ctx, SOURCES_ATTRIBUTE, links(sources)))


def _videos_on_page(ctx: JobContext) -> list[str]:
    """The titles that the caller's page links to now, read from what the page itself reads.

    Not from whether the send worked: set_attributes returns without an error even when
    LiveKit refuses the change."""
    shown = ctx.room.local_participant.attributes.get(SOURCES_ATTRIBUTE, "")
    return linked_titles(shown)


def _follow_sources(
    session: AgentSession, sources: list[Source], on_new: Callable[[], None]
) -> None:
    """Add each moment that Juno's replies name to `sources`, and call `on_new` after."""
    # Everything Juno was shown, latest first: a follow-up can be answered from an earlier
    # search.
    passages: list[dict] = []

    # These two log only the class name of an error. Its message could repeat what was said.
    def on_tools_executed(event: FunctionToolsExecutedEvent) -> None:
        try:
            for output in event.function_call_outputs:
                if output.name in VIDEO_TOOLS and not output.is_error:
                    found = json.loads(output.output)["passages"]
                    later = [
                        p["taken_back_later"] for p in found if "taken_back_later" in p
                    ]
                    passages[:0] = found + later
        except Exception as error:
            logger.warning("could not read a video lookup: %s", type(error).__name__)

    # A reply is added once it has been played, with only the part that was heard.
    def on_item_added(event: ConversationItemAddedEvent) -> None:
        item = event.item
        if item.type != "message" or item.role != "assistant":
            return
        try:
            used = used_in(item.text_content or "", passages)
            new = [source for source in used if source not in sources]
            if new:
                sources.extend(new)
                on_new()
        except Exception as error:
            logger.warning("could not tell a reply's videos: %s", type(error).__name__)

    session.on("function_tools_executed", on_tools_executed)
    session.on("conversation_item_added", on_item_added)


def record_call(ctx: JobContext, session: AgentSession, max_seconds: int) -> CallTime:
    """Record this call in the background. Call it before the session starts.

    Returns the time the caller is granted, which is known soon after they join: the check
    runs beside the disclosure, and gives up on the record after CHECK_TIMEOUT_SECONDS.

    Never raises, and the database is only used in threads, so a slow or missing record
    can't delay the first words or break a call.

    The time to first audio runs from the caller joining the room to the first audio
    leaving the agent, past the silence that opens the disclosure's recording. It includes
    starting the agent, and leaves out the ringing before the room and the network on the
    way to the caller's ear.
    """
    time = CallTime(max_seconds)
    try:
        _record_call(ctx, session, max_seconds, time)
    except Exception as error:
        logger.warning("could not start recording the call: %s", type(error).__name__)
        time.set(Grant(max_seconds))
    return time


def _simulate(
    ctx: JobContext,
    session: AgentSession,
    scenario: dict,
    max_seconds: int,
    time: CallTime,
) -> None:
    """Give a simulated call the time and the code in its scenario's `userdata`.

    `code_outcome` is the purchases.Outcome of saying `access_code`: "accepted" if left out.
    `call_seconds` lowers the maximum call length. It can't raise it. `quiet_seconds` is
    read in agent.hotline(), because a session takes it only when it is created. `browser`
    makes it a call from the talk page: the room is given the links that the page would show.
    """
    max_seconds = min(max_seconds, scenario.get("call_seconds", max_seconds))
    time.max_seconds = max_seconds
    free = Grant(scenario.get("free_seconds", max_seconds))
    outcome = scenario.get("code_outcome", "accepted")

    def check_code(code: str) -> Redemption:
        if code != scenario.get("access_code"):
            return Redemption("wrong", free)
        if outcome != "accepted":
            return Redemption(outcome, free)
        left = allowance.PACK_SECONDS
        return Redemption(
            "accepted", allowance.with_pack(free, left, max_seconds), left
        )

    time.check_code = check_code
    if scenario.get("browser"):
        sources: list[Source] = []
        time.videos_on_page = lambda: _videos_on_page(ctx)
        _follow_sources(session, sources, lambda: _show_sources(ctx, sources))
    time.set(free)


def _record_call(
    ctx: JobContext, session: AgentSession, max_seconds: int, time: CallTime
) -> None:
    # The local console, the debugger or a simulation, not a real call. LiveKit marks a
    # simulation on the job itself, where a caller can't.
    simulation = ctx.simulation_context()
    if simulation is not None:
        _simulate(ctx, session, simulation.userdata(), max_seconds, time)
        return
    if ctx.is_fake_job():
        time.set(Grant(max_seconds))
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
    sources: list[Source] = []  # The call's own list, also before the caller joins.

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
        _in_background(save())

    def show_free_time(grant: Grant) -> None:
        left = "" if grant.free_left is None else str(grant.free_left)
        _in_background(show_on_page(ctx, FREE_SECONDS_ATTRIBUTE, left))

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
            call = record.Call(caller, started_at, sources=sources)
            save_first_audio()
            if caller.kind == "browser":
                time.on_grant = show_free_time
                time.videos_on_page = lambda: _videos_on_page(ctx)
            granted = await check_allowance()
            if not missing:
                time.check_code = lambda code: purchases.redeem(
                    call, code, granted, max_seconds
                )
        if not time.first.done():
            time.set(granted)

    def on_agent_state(event: AgentStateChangedEvent) -> None:
        nonlocal first_audio_at
        if first_audio_at is None and event.new_state == "speaking":
            first_audio_at = event.created_at + LEAD_SECONDS
            save_first_audio()

    def on_new_sources() -> None:
        if call is None:
            return
        save_soon()
        if call.caller.kind == "browser":
            _show_sources(ctx, sources)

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
    session.on("close", on_session_closed)
    _follow_sources(session, sources, on_new_sources)
    ctx.add_shutdown_callback(on_shutdown)
    ctx.add_participant_entrypoint(on_caller)
