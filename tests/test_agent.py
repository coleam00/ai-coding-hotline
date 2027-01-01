import asyncio
import base64
import collections
import contextlib
import itertools
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from aiohttp import WSMsgType, web
from livekit import rtc
from livekit.agents import (
    AgentSession,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    ConversationItemAddedEvent,
    SessionConnectOptions,
    ToolError,
    inference,
    llm,
    stt,
    tts,
    utils,
    vad,
)
from livekit.agents.simulation import SimulationMode
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
from livekit.agents.voice import io

import agent
from hotline import GOODBYE_ATTRIBUTE, calls, record
from hotline.allowance import Grant
from hotline.calls import CallTime
from hotline.purchases import Redemption
from videos import OLD, Videos
from voice import load_recording, play

ROOT = Path(__file__).parent.parent


def granted(grant=None, max_seconds=agent.MAX_CALL_SECONDS) -> CallTime:
    time = CallTime(max_seconds)
    time.set(grant or Grant(agent.MAX_CALL_SECONDS))
    return time


async def test_the_exact_disclosure_is_said_before_the_limit_is_known(
    monkeypatch,
) -> None:
    said = []
    time = CallTime(agent.MAX_CALL_SECONDS)
    session = SimpleNamespace(
        say=lambda text, **kw: said.append((text, kw)),
        userdata=time,
        on=lambda *handler: None,
    )
    monkeypatch.setattr(agent.Juno, "session", session)

    entering = asyncio.create_task(agent.Juno().on_enter())
    await asyncio.sleep(0.01)
    [(text, options)] = said
    assert text == "This call is recorded and handled by an AI."
    assert options.pop("audio")
    assert options == {"allow_interruptions": False}

    time.set(Grant(60))
    await entering
    assert said[1:] == [(agent.GREETING, {})]


def room_showing(shown: list) -> SimpleNamespace:
    """A room that adds each goodbye the agent sends to the talk page to `shown`."""

    async def set_attributes(attributes) -> None:
        shown.append(attributes)

    return SimpleNamespace(
        local_participant=SimpleNamespace(set_attributes=set_attributes)
    )


@pytest.mark.parametrize(
    ("ceiling", "grant", "goodbye"),
    [
        (0.05, Grant(0.05), agent.TIME_LIMIT_MESSAGE),
        (0.05, Grant(3600), agent.TIME_LIMIT_MESSAGE),
        (0.05, Grant(0), agent.TIME_LIMIT_MESSAGE),  # If Juno failed to end it.
        (0.05, None, agent.TIME_LIMIT_MESSAGE),
        (3600, Grant(0.05), agent.DAILY_LIMIT_MESSAGE),
        (3600, Grant(0.05, withheld=True), agent.WITHHELD_LIMIT_MESSAGE),
        (0.05, Grant(0.05), None),  # Speech fails.
    ],
)
async def test_call_is_ended_at_the_limit(ceiling, grant, goodbye) -> None:
    events = []

    class Speech:
        async def wait_for_playout(self) -> None:
            pass

    def say(text, **kwargs):
        if goodbye is None:
            raise RuntimeError("session closed")
        events.append(text)
        return Speech()

    async def delete_room() -> None:
        events.append("hangup")

    session = SimpleNamespace(interrupt=lambda **kw: None, say=say)
    shown = []
    ctx = SimpleNamespace(
        room=room_showing(shown),
        delete_room=delete_room,
        shutdown=lambda **kw: events.append("shutdown"),
    )
    time = CallTime(ceiling) if grant is None else granted(grant, ceiling)

    ending = asyncio.create_task(agent.end_call_at_limit(ctx, session, time))
    await asyncio.sleep(0.01)
    assert events == []
    await asyncio.wait_for(ending, 5)

    expected = ["hangup", "shutdown"]
    assert events == ([goodbye, *expected] if goodbye else expected)
    assert shown == [{GOODBYE_ATTRIBUTE: goodbye or agent.TIME_LIMIT_MESSAGE}]


@pytest.fixture
def timed_call(monkeypatch):
    """Runs end_call_at_limit on a short clock, with these changes to the call's time at
    these seconds. Returns what is said and when, in seconds from the start."""
    # The notice comes one check for a pause, 0.1 seconds, after it is due.
    monkeypatch.setattr(agent, "NOTICE_SECONDS", 0.5)
    monkeypatch.setattr(agent, "NOTICE_LATEST_SECONDS", 0.1)
    monkeypatch.setattr(agent, "NOTICE_MIN_CALL_SECONDS", 0.6)
    monkeypatch.setattr(agent, "PAUSE_SECONDS", 0.05)

    async def run(time, changes=(), pause=None, fails=None) -> list[tuple[str, float]]:
        loop = asyncio.get_running_loop()
        began = loop.time()
        said = []
        resumed = fails == "resumed"

        async def wait_for_idle() -> None:
            nonlocal resumed
            if resumed:
                resumed = False
                raise asyncio.CancelledError
            if fails == "pause":
                raise RuntimeError("session is closing")
            if pause:
                await pause.wait()

        def say(text) -> None:
            if fails == "say":
                raise RuntimeError("session closed")
            said.append((text, loop.time() - began))

        async def end_call(ctx, session, message, reason) -> None:
            said.append((message, loop.time() - began))

        monkeypatch.setattr(agent, "end_call", end_call)
        session = SimpleNamespace(
            wait_for_idle=wait_for_idle, agent_state="listening", say=say
        )
        for at, change in changes:
            loop.call_later(at, change)
        await asyncio.wait_for(agent.end_call_at_limit(None, session, time), 5)
        await asyncio.sleep(0.3)  # Nothing may follow the goodbye.
        return said

    return run


def at(*said) -> list:
    """Each line with roughly when it is said."""
    return [(text, pytest.approx(when, abs=0.09)) for text, when in said]


async def test_the_caller_is_told_once_before_the_call_ends(timed_call) -> None:
    said = await timed_call(granted(Grant(3600), 1))

    assert said == at((agent.NOTICE, 0.6), (agent.TIME_LIMIT_MESSAGE, 1))


async def test_the_notice_never_comes_in_the_first_half_of_a_call(
    timed_call, monkeypatch
) -> None:
    monkeypatch.setattr(agent, "NOTICE_SECONDS", 0.8)

    said = await timed_call(granted(Grant(0.8)))

    assert said == at((agent.NOTICE, 0.5), (agent.DAILY_LIMIT_MESSAGE, 0.8))


@pytest.mark.parametrize("grant", [Grant(0), None, Grant(0.5)])
async def test_a_refused_unknown_or_very_short_call_gets_no_notice(
    timed_call, grant
) -> None:
    time = CallTime(1) if grant is None else granted(grant, 1)

    [(goodbye, _)] = await timed_call(time)

    assert goodbye != agent.NOTICE


@pytest.mark.parametrize(
    ("raised_at", "notices"),
    [(0.1, [1.1]), (0.6, [0.45, 1.1])],
)
async def test_a_code_moves_the_notice_or_brings_another_for_the_new_end(
    timed_call, raised_at, notices
) -> None:
    time = granted(Grant(0.7), 1.5)
    raised = Grant(3600, paid=True)

    ending = []

    said = await timed_call(
        time,
        [
            (raised_at, lambda: time.set(raised)),
            (0.8, lambda: ending.append(time.ending)),
        ],
    )

    assert [*ending, time.ending] == [False, True]
    assert said == at(
        *((agent.NOTICE, when) for when in notices), (agent.TIME_LIMIT_MESSAGE, 1.5)
    )


async def test_a_code_that_does_not_move_the_end_brings_no_second_notice(
    timed_call,
) -> None:
    time = granted(Grant(1), 1)
    raised = Grant(1, paid=True)

    said = await timed_call(time, [(0.75, lambda: time.set(raised))])

    assert said == at((agent.NOTICE, 0.6), (agent.TIME_LIMIT_MESSAGE, 1))


async def test_without_a_pause_the_notice_is_skipped(timed_call) -> None:
    pause = asyncio.Event()

    said = await timed_call(granted(Grant(1), 1), [(0.9, pause.set)], pause)

    assert said == at((agent.TIME_LIMIT_MESSAGE, 1))


@pytest.mark.parametrize("fails", ["say", "pause"])
async def test_a_notice_that_fails_does_not_move_the_end(timed_call, fails) -> None:
    said = await timed_call(granted(Grant(1), 1), fails=fails)

    assert said == at((agent.TIME_LIMIT_MESSAGE, 1))


async def test_a_caller_who_goes_on_speaking_does_not_lose_the_notice(
    timed_call,
) -> None:
    """LiveKit's wait ends as cancelled when they do so while it decides whether they have
    finished."""
    said = await timed_call(granted(Grant(1), 1), fails="resumed")

    assert said == at((agent.NOTICE, 0.75), (agent.TIME_LIMIT_MESSAGE, 1))


async def test_a_call_that_ends_early_gets_no_notice(timed_call) -> None:
    time = granted(Grant(1), 1)

    said = await timed_call(time, [(0.3, lambda: time.end_now("Bye.", "test"))])

    assert said == at(("Bye.", 0.3))


async def test_a_quiet_caller_is_let_go_even_if_the_question_cannot_be_said(
    timed_call, monkeypatch
) -> None:
    monkeypatch.setattr(agent, "GONE_SECONDS", 0.3)
    call = granted()

    def say(text) -> None:
        raise RuntimeError("session closed")

    checking = agent.check_on_caller(SimpleNamespace(say=say), call)
    goodbyes, _ = await asyncio.gather(timed_call(call), checking)

    assert goodbyes == at((agent.GONE_MESSAGE, 0.3))


async def test_a_quiet_caller_hears_only_the_notice_near_the_end(
    timed_call, monkeypatch
) -> None:
    monkeypatch.setattr(agent, "GONE_SECONDS", 0.3)
    call = granted(Grant(1), 1)  # The notice, due 0.5 before the end, would come first.
    asked = []
    session = SimpleNamespace(say=asked.append)
    checks = []

    def quiet() -> None:
        checks.append(asyncio.create_task(agent.check_on_caller(session, call)))

    said = await timed_call(call, [(0.3, quiet)])

    assert checks[0].done() and asked == []
    assert said == at((agent.NOTICE, 0.6), (agent.TIME_LIMIT_MESSAGE, 1))


@pytest.mark.parametrize("problem", ["fails", "hangs"])
async def test_a_goodbye_that_cannot_be_shown_is_still_said(
    monkeypatch, problem
) -> None:
    events = []

    async def set_attributes(_) -> None:
        if problem == "fails":
            raise RuntimeError("not connected")
        await asyncio.Event().wait()

    async def played() -> None:
        pass

    async def delete_room() -> None:
        events.append("hangup")

    def say(text, **kwargs):
        events.append(text)
        return SimpleNamespace(wait_for_playout=played)

    monkeypatch.setattr(calls, "SHOW_TIMEOUT_SECONDS", 0.05)
    ctx = SimpleNamespace(
        room=SimpleNamespace(
            local_participant=SimpleNamespace(set_attributes=set_attributes)
        ),
        delete_room=delete_room,
        shutdown=lambda **kw: events.append("shutdown"),
    )
    session = SimpleNamespace(interrupt=lambda **kw: None, say=say)

    await asyncio.wait_for(agent.end_call(ctx, session, "Goodbye!", "test"), 1)

    assert events == ["Goodbye!", "hangup", "shutdown"]


def simulated(**scenario) -> SimpleNamespace:
    return SimpleNamespace(userdata=lambda: scenario)


async def session_settings(monkeypatch, fake_job=False, simulation=None) -> dict:
    """What hotline() gives the session of this kind of job, except its ears."""
    for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        if not os.environ.get(name):
            monkeypatch.setenv(name, "test" * 8)
    created = {}

    class CreatedError(Exception):
        pass

    def session(**settings) -> None:
        created.update(settings)
        raise CreatedError

    ctx = SimpleNamespace(
        job=SimpleNamespace(room=SimpleNamespace(sid="RM_test")),
        is_fake_job=lambda: fake_job,
        simulation_context=lambda: simulation,
    )
    with monkeypatch.context() as patch:
        patch.setattr(agent, "AgentSession", session)
        with pytest.raises(CreatedError):
            await agent.hotline(ctx)
    ears = ("stt", "stt_context_options", "turn_handling")
    return {name: value for name, value in created.items() if name not in ears}


@pytest.fixture
async def voice(monkeypatch) -> dict:
    """The voice hotline() gives one of our own checks. It changes what the model is
    shown: LiveKit adds a guide to the voice's tags after everything the caller says."""
    settings = await session_settings(monkeypatch, fake_job=True)
    del settings["conn_options"]  # Some tests have their own.
    return settings


HIT = {
    "video_id": "abc",
    "title": "Agents That Test Themselves",
    "start_seconds": 725,
    "moment": "about 12 minutes in",
    "text": "[Cole Medin:] Have the agent run the tests itself before it hands the work back.",
}


TINY = HIT | {
    "video_id": "tiny",
    "title": "11 Tiny Coding Agent Fixes",
    "moment": "about 3 minutes in",
}
MORE_TINY = HIT | {
    "video_id": "more",
    "title": "11 More Tiny Coding Agent Fixes",
    "moment": "about 5 minutes in",
}


def videos_returning_hit() -> SimpleNamespace:
    return SimpleNamespace(
        titles=(HIT["title"], TINY["title"], MORE_TINY["title"]),
        search=lambda query, latest, video_id: [HIT],
        search_recent=lambda query: [HIT],
        read=lambda video_id, start_seconds: [HIT],
        published=lambda video_id: (
            f"2025-08, {OLD}" if video_id.startswith("old") else "2026-05"
        ),
        shows_older=lambda video_id: "Archon" if video_id == "old Archon" else "",
        replaced=lambda text: ["Archon"] if "archon" in text.lower() else [],
        names_guest=lambda words: "Rasmus" in words,
    )


async def test_tools_return_the_video_and_the_moment() -> None:
    juno = agent.Juno(videos_returning_hit())

    for call in (juno.search_videos("tests"), juno.read_transcript("abc", 725)):
        assert json.loads(await call)["passages"] == [HIT]


async def test_tools_say_so_when_the_videos_are_unavailable() -> None:
    juno = agent.Juno()

    for call in (juno.search_videos("tests"), juno.read_transcript("abc", 0)):
        with pytest.raises(ToolError, match="can't look that up"):
            await call


async def test_why_a_code_was_wrong_is_repeated_beside_the_passages() -> None:
    outcomes = {"331902": "wrong", "482913": "ended", "482914": "accepted"}
    call = SimpleNamespace(userdata=granted())
    call.userdata.check_code = lambda code: Redemption(
        outcomes[code], Grant(600), pack_seconds_left=600
    )
    juno = agent.Juno(videos_returning_hit())

    async def reminded() -> list[bool]:
        results = [
            await juno.search_videos("tests"),
            await juno.read_transcript("abc", 725),
        ]
        return [json.loads(r)["note"].endswith(agent.WHY_WRONG) for r in results]

    assert await reminded() == [False, False]
    for ended_or_accepted in ("482913", "482914"):
        assert agent.WHY_WRONG in await juno.redeem_code(call, "331902")
        assert await reminded() == [True, True]
        await juno.redeem_code(call, "33190")  # Too short, so nothing was checked.
        assert await reminded() == [True, True]
        await juno.redeem_code(call, ended_or_accepted)
        assert await reminded() == [False, False]


async def test_a_search_about_a_chatgpt_plan_says_what_that_is() -> None:
    juno = agent.Juno(SimpleNamespace(search=lambda *_: []))

    async def told(query: str) -> bool:
        return agent.CODEX_PLAN in json.loads(await juno.search_videos(query))["note"]

    assert await told("Can I use my ChatGPT plan with it?")
    assert not await told("Would my Claude Pro plan cover it?")


def test_calls_are_answered_even_if_the_videos_do_not_load(monkeypatch) -> None:
    def fail() -> None:
        raise FileNotFoundError("no videos")

    monkeypatch.setattr(agent.Videos, "load", fail)
    proc = SimpleNamespace(userdata={})
    agent.prewarm(proc)

    assert proc.userdata["videos"] is None


async def test_juno_does_not_answer_when_search_is_down(voice) -> None:
    async with (
        inference.LLM(model="google/gemma-4-31b-it") as judge,
        AgentSession(userdata=granted(), **voice) as session,
    ):
        await session.start(agent.Juno())
        result = await session.run(user_input="Can Claude Code edit videos for me?")

        result.expect.contains_function_call(name="search_videos")
        await (
            result.expect[-1]
            .is_message(role="assistant")
            .judge(
                judge,
                intent="Says it can't look that up right now. Offering to try again is "
                "fine. Does not say whether Claude Code can edit videos, not even as "
                "general knowledge.",
            )
        )


TAGGED_REPLY = (
    '<expr type="expression" label="confident"/> Start small. '
    '<expr type="expression" label="calm"/> Then '
    '<expr type="prosody" label="emphasis">test</expr> it with `uv run pytest -x`.'
)
VOICED_REPLY = TAGGED_REPLY.replace("`uv run pytest -x`", "uv run pytest dash x")
CLEAN_REPLY = "Start small. Then test it with `uv run pytest -x`."


def asks_for_verdict(chat_ctx, *about: str) -> bool:
    """Whether this is Juno asking about the passages, with one of these questions: if they
    answer the caller, if only old videos do, or what someone recommends in them. It comes
    beside the request for the answer."""
    last = chat_ctx.items[-1]
    about = about or (agent.ANSWERED, agent.ONLY_SAID_BEFORE, agent.STANCE)
    return last.type == "message" and any(asked in last.text_content for asked in about)


class TaggedLLM(llm.LLM):
    """Streams `reply` in small chunks and records the replies it is shown. Asked whether
    the passages answer the caller, it says yes and records nothing. Asked whether only old
    videos do, it says `only_before`, which can also be an error. Asked what someone
    recommends, it says the next of `stances`, and records what it was shown."""

    only_before: str | Exception = "no"
    stances = itertools.repeat('{"asked": "no"}')

    def __init__(self, reply: str = TAGGED_REPLY) -> None:
        super().__init__()
        self.reply = reply
        self.seen: list[list[str]] = []
        self.told: list[list[str]] = []  # Its instructions.
        self.stance_from: list[str] = []

    def chat(self, *, chat_ctx, tools=None, conn_options=None, **kwargs):
        if asks_for_verdict(chat_ctx, agent.STANCE):
            self.stance_from.append(str(chat_ctx.to_dict()))
        if not asks_for_verdict(chat_ctx):
            self.told.append(
                [m.text_content for m in chat_ctx.messages() if m.role == "system"]
            )
            self.seen.append(
                [
                    m.raw_text_content
                    for m in chat_ctx.messages()
                    if m.role == "assistant"
                ]
            )
        return TaggedStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class TaggedStream(llm.LLMStream):
    async def _run(self) -> None:
        reply = self._llm.reply
        if asks_for_verdict(self._chat_ctx, agent.ANSWERED):
            reply = "yes"
        elif asks_for_verdict(self._chat_ctx, agent.STANCE):
            reply = next(self._llm.stances)
        elif asks_for_verdict(self._chat_ctx):
            reply = self._llm.only_before
            if isinstance(reply, Exception):
                raise reply
        for i in range(0, len(reply), 7):
            delta = llm.ChoiceDelta(role="assistant", content=reply[i : i + 7])
            self._event_ch.send_nowait(llm.ChatChunk(id="reply", delta=delta))


class InstantSpeaker(io.AudioOutput):
    """Finishes playing as soon as it is flushed. The TTS runs only with an output."""

    def __init__(self) -> None:
        super().__init__(
            label="test", capabilities=io.AudioOutputCapabilities(pause=False)
        )

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)

    def flush(self) -> None:
        super().flush()
        self.on_playback_finished(playback_position=0.01, interrupted=False)

    def clear_buffer(self) -> None:
        pass


async def test_history_is_clean_while_voice_and_model_keep_the_tags(
    monkeypatch, voice
) -> None:
    model = TaggedLLM()
    monkeypatch.setattr(agent.inference, "LLM", lambda **kw: model)
    spoken = []

    class QuietJuno(agent.Juno):
        async def on_enter(self) -> None:
            pass

        async def tts_node(self, text, model_settings):
            spoken.append("".join([chunk async for chunk in text]))
            yield rtc.AudioFrame.create(24000, 1, 240)

    juno = QuietJuno()
    sent_to_console = []

    def console(ev: ConversationItemAddedEvent) -> None:
        if ev.item.type == "message" and ev.item.role == "assistant":
            sent_to_console.append(list(ev.item.content))

    async with AgentSession(**voice) as session:
        session.output.audio = InstantSpeaker()
        session.on("conversation_item_added", juno.clean_history)
        # Registered later, as the SDK's own console handler is in session.start().
        session.on("conversation_item_added", console)
        await session.start(agent=juno)
        results = [
            await asyncio.wait_for(session.run(user_input=text), timeout=10)
            for text in ("Hi", "And then?")
        ]

        # .content, because .text_content strips tags and would hide the leak.
        history = [
            m.content for m in session.history.messages() if m.role == "assistant"
        ]

    assert history == [[CLEAN_REPLY]] * 2
    replies = [
        ev.item for result in results for ev in result.events if ev.type == "message"
    ]
    assert [reply.content for reply in replies] == [[CLEAN_REPLY]] * 2
    assert sent_to_console == [[CLEAN_REPLY]] * 2
    # Only the voice gets the command in words.
    assert [text.strip() for text in spoken] == [VOICED_REPLY] * 2
    assert model.seen == [[], [TAGGED_REPLY]]


class UnusedTTS(tts.TTS):
    """say() insists on a TTS. SilentJuno never reaches it."""

    def __init__(self) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,
            num_channels=1,
        )

    def synthesize(self, text, *, conn_options=None):
        raise NotImplementedError


class SilentJuno(agent.Juno):
    async def tts_node(self, text, model_settings):
        async for _ in text:
            pass
        yield rtc.AudioFrame.create(24000, 1, 240)


def text_chunk(text: str) -> llm.ChatChunk:
    return llm.ChatChunk(
        id="reply", delta=llm.ChoiceDelta(role="assistant", content=text)
    )


class CheckingLLM(TaggedLLM):
    """Searches for `query` when it has to search, inside `video_id` if there is one, and
    else answers. Without a query it gets stuck when it has to search, and calls nothing.
    Asked whether a question is about the caller's tool, it says `theirs`."""

    def __init__(
        self, query: str | None, video_id: str | None = None, theirs: str = "Yes."
    ) -> None:
        super().__init__()
        self.theirs = theirs
        self.query = query
        self.video_id = video_id
        self.checked_from: list[str] = []
        self.answered_from: list[str] = []
        self.answering = asyncio.Event()

    def chat(
        self,
        *,
        chat_ctx,
        tools=None,
        tool_choice=None,
        conn_options=DEFAULT_API_CONNECT_OPTIONS,
        **_,
    ):
        shown = str(chat_ctx.to_dict())
        if agent.ABOUT_THEIRS[:20] in shown:
            return TheirsStream(
                self, chat_ctx=chat_ctx, tools=[], conn_options=conn_options
            )
        if not isinstance(tool_choice, dict):
            if not asks_for_verdict(chat_ctx):
                self.answered_from.append(shown)
                self.answering.set()
            return super().chat(
                chat_ctx=chat_ctx, tools=tools, conn_options=conn_options
            )
        self.checked_from.append(shown)
        return CheckStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class TheirsStream(llm.LLMStream):
    async def _run(self) -> None:
        self._event_ch.send_nowait(text_chunk(self._llm.theirs))


class CheckStream(llm.LLMStream):
    async def _run(self) -> None:
        # The caller doesn't wait for the check, so the answer has started by now.
        await self._llm.answering.wait()
        if self._llm.query is None:
            return
        call = llm.FunctionToolCall(
            name="search_videos",
            arguments=json.dumps(
                {"query": self._llm.query, "video_id": self._llm.video_id}
            ),
            call_id=f"check_{len(self._llm.checked_from)}",
        )
        delta = llm.ChoiceDelta(role="assistant", tool_calls=[call])
        self._event_ch.send_nowait(llm.ChatChunk(id=call.call_id, delta=delta))


async def ask(
    monkeypatch, voice, videos, model, *questions: str, spoken: list[str] | None = None
) -> list[list[str]]:
    """Ask Juno each question in one call. Returns what happened in each turn, without
    messages that hold only a tag for the voice, and adds what the voice is given to
    `spoken`."""

    class QuietJuno(SilentJuno):
        async def on_enter(self) -> None:
            pass

        async def tts_node(self, text, model_settings):
            words = "".join([chunk async for chunk in text])
            if spoken is not None:
                spoken.append(words)
            yield rtc.AudioFrame.create(24000, 1, 240)

    monkeypatch.setattr(agent.inference, "LLM", lambda **kw: model)
    turns = []
    async with AgentSession(**voice) as session:
        session.output.audio = InstantSpeaker()
        await session.start(QuietJuno(videos))
        for words in questions:
            result = await asyncio.wait_for(session.run(user_input=words), timeout=10)
            turns.append(
                [
                    event.type
                    for event in result.events
                    if event.type != "message" or event.item.text_content.strip()
                ]
            )
    return turns


@pytest.mark.parametrize(
    ("found", "other", "rule"),
    [
        (MORE_TINY, TINY, "always say 'More' in the title"),
        (TINY, MORE_TINY, "say the title whole, without 'More'"),
    ],
)
async def test_the_model_reads_each_title_with_its_moment(
    monkeypatch, voice, found, other, rule
) -> None:
    """With the two apart, Juno gave one video's title with the moment of another whose title
    is nearly the same. It is told which of the two it has, also when only one was found, but
    not in later turns: then it gave the wrong name when asked for that of the video."""
    videos = videos_returning_hit()
    results = [[found, HIT], [HIT]]
    videos.search = lambda query, latest, video_id: results.pop(0)
    model = CheckingLLM(None)

    asked = ["Any first tip?", "What's that video called?"]
    await ask(monkeypatch, voice, videos, model, *asked)

    shown = [text.replace("\\", "") for text in model.answered_from]
    for text in shown:
        for passage in (found, HIT):
            assert f"{passage['title']}, {passage['moment']}" in text
        assert '"title"' not in text
        assert '"moment"' not in text
    about = f" The passages of '{found['title']}' from {found['moment']} "
    _, told = shown[0].split(about)
    assert told.startswith(f"are not in '{other['title']}'")
    assert rule in told
    assert "The passages of" not in told
    assert about not in shown[1]


@pytest.mark.parametrize(
    ("old", "query"),
    [
        (None, f"{agent.NEW_VERSION} Archon"),
        (2, f"{agent.NEW_VERSION} Archon"),
        (0, f"{agent.NEW_VERSION} Archon MCP server"),  # Only the tool is searched for.
        (
            0,
            f"{agent.NEW_VERSION} Claude Code",
        ),  # Not replaced, so old videos still hold.
        (0, "manage tasks"),
        (0, None),
    ],
)
async def test_an_old_passage_makes_juno_check_before_answering(
    monkeypatch, voice, old, query
) -> None:
    """Left to decide, the model told callers that last year's features still work, mostly
    in answers after the first. An old passage counts wherever it is, and only the first
    search is checked, or a call would go on searching."""
    passages = [HIT | {"video_id": str(i)} for i in range(3)]
    if old is not None:
        passages[old] |= {"video_id": "old", "text": f"{HIT['text']} Archon in 2025"}
    videos = videos_returning_hit()
    searched = []

    # The first is one that the turn has already.
    inside = [passages[1 if old == 0 else 0]] + [
        HIT | {"video_id": "1", "start_seconds": at, "text": f"Today at {at}"}
        for at in (100, 200, 300)
    ]

    def search(query, latest, video_id) -> list[dict]:
        searched.append((query, video_id))
        return inside if video_id else passages

    videos.search = search
    model = CheckingLLM(query)
    asked = ["Can agents test themselves?", "Do they need my help too?"]
    turns = await ask(monkeypatch, voice, videos, model, *asked)

    assert len(model.checked_from) == (0 if old is None else 2)
    # What the passages say isn't needed to choose a search, and is slow to read.
    assert not any(HIT["text"] in shown for shown in model.checked_from)
    # Asking the same again finds more passages that don't answer, so it isn't searched.
    newer = old is not None and query and "Archon" in query
    expected = []
    for words in asked:
        expected.append((words, None))
        if newer:
            # The newer video explains what they ask about, which the search for the new
            # version leaves out. Juno said that no newer video mentions it.
            expected.append((agent.NEW_VERSION_SEARCH.format(tool="Archon"), None))
            expected.append((words, "1" if old == 0 else "0"))
    assert searched == expected
    lookup = ["function_call", "function_call_output"]
    assert turns == [[*lookup * (3 if newer else 1), "message"]] * 2
    # Old passages about the tool are left out, also those of earlier turns: left in, some
    # were given as today's. A turn without a check has no trace of one, or it got worse.
    shown = model.answered_from[-1]
    assert shown.count(agent.WHAT_IS_NOW[:40]) == bool(newer)
    if newer:  # After all the passages, or the model followed it less.
        assert shown.index(agent.WHAT_IS_NOW[:40]) > shown.rindex(HIT["text"])
    assert ("Archon in 2025" in shown) == (old is not None and not newer)
    assert (agent.LEFT_OUT in shown) == bool(newer)
    # The rest stays: two passages from each of three searches, or three from two.
    assert shown.count(HIT["text"]) == 6
    # Of the newer video only the best few, and none twice: more of it won over what a later
    # video says.
    read = [at for at in (100, 200, 300) if f"Today at {at}" in shown]
    assert read == ([100, 200] if newer else [])


@pytest.mark.parametrize(
    ("questions", "checks"),
    [
        (["Do agents test themselves?"], 1),
        (["Do agents test themselves?", "How does it work?"], 2),  # Still about it.
        (["How long can I talk?"], 0),  # Only the search brought up the old video.
    ],
)
async def test_nothing_is_checked_when_the_caller_named_nothing_in_an_old_video(
    monkeypatch, voice, questions, checks
) -> None:
    videos = videos_returning_hit()
    videos.search = lambda *_: [HIT | {"video_id": "old"}]
    model = CheckingLLM(None)
    await ask(monkeypatch, voice, videos, model, *questions)

    assert len(model.checked_from) == checks


async def test_naming_a_replaced_tool_is_checked_whatever_was_found(
    monkeypatch, voice
) -> None:
    """The words of a caller's project kept every old video out of the results. Without a
    check, Juno said that no video covers how to start with Archon."""
    asked = [
        "Do agents test themselves?",  # No replaced tool, so nobody waits for a check.
        "I run a store. How do I start with Archon?",
        "How do I install it?",
        "And after that?",
        "How do I review code?",  # Archon was named too long ago.
    ]
    checks = []
    for turns in range(1, len(asked) + 1):
        model = CheckingLLM(None)
        await ask(monkeypatch, voice, videos_returning_hit(), model, *asked[:turns])
        checks.append(len(model.checked_from))

    assert checks == [0, 1, 2, 3, 3]


async def test_the_steps_are_found_whatever_project_the_caller_names(
    monkeypatch, voice
) -> None:
    """On the real index: the whole turn has to find today's steps, because the first search
    is for the caller's own words and finds none."""
    videos = Videos.load()
    search, found_steps = videos.search, []
    for_todays = agent.NEW_VERSION_SEARCH.format(tool="Archon")

    def recorded(query, *args) -> list[dict]:
        passages = search(query, *args)
        if query == for_todays:
            found = {(hit["video_id"], int(hit["start_seconds"])) for hit in passages}
            found_steps.append(("srx9iwnjK2M", 1275) in found)
        return passages

    monkeypatch.setattr(videos, "search", recorded)
    await ask(
        monkeypatch,
        voice,
        videos,
        CheckingLLM(f"{agent.NEW_VERSION} Archon"),
        "I run a Shopify store with a custom theme. How do I get started with Archon?",
        "Okay. How do I actually install it?",
    )

    assert found_steps == [True, True]  # Once in each turn.


async def test_the_check_knows_the_tool_a_caller_named_long_before(
    monkeypatch, voice
) -> None:
    """A caller names a tool once. Reading only the last turns, the check took "it" for
    another tool, and last year's features were confirmed."""

    class NumberedLLM(CheckingLLM):
        """Each answer can be told from the others."""

        def chat(self, *, tool_choice=None, **kwargs):
            if not isinstance(tool_choice, dict) and not asks_for_verdict(
                kwargs["chat_ctx"]
            ):
                self.reply = f"Answer number {len(self.answered_from) + 1}."
            return super().chat(tool_choice=tool_choice, **kwargs)

    videos = videos_returning_hit()
    videos.search = lambda *_: [HIT | {"video_id": "old"}]
    model = NumberedLLM(None)
    first = "Do agents test themselves?"
    await ask(monkeypatch, voice, videos, model, first, *["How does it work?"] * 4)

    assert first in model.checked_from[-1]
    # Juno's old answers are slow to read and aren't needed to know what "it" is.
    assert "Answer number 1." not in model.checked_from[-1]
    assert "Answer number 4." in model.checked_from[-1]


@pytest.mark.parametrize(("asked", "goes_in"), [("old too", True), ("recent", False)])
async def test_the_check_after_a_follow_up_can_go_into_the_video_just_discussed(
    monkeypatch, voice, asked, goes_in
) -> None:
    """A search for "What else does he say in it?" doesn't find that video. Without its
    video_id Juno answered from another one. The check is for old videos only: into a
    recent one, it took the place of a search that words its query better."""
    videos = videos_returning_hit()
    inside = []

    def search(query, latest, video_id) -> list[dict]:
        inside.append(video_id)
        return [HIT | {"video_id": asked if query == "his agents video" else "old"}]

    videos.search = search
    model = CheckingLLM("what else he says", video_id=asked)
    await ask(
        monkeypatch,
        voice,
        videos,
        model,
        "his agents video",
        "What else does he say in it?",
    )

    assert asked in model.checked_from[-1]
    # Each question's own search, and after it the one inside that video, if it is old.
    assert inside == [None, *([asked] if goes_in else [])] * 2


IS_OLDER = agent.OLDER.format(tool="Archon")


@pytest.mark.parametrize(
    ("first", "inside", "query", "is_older"),
    [
        # Whether the model marks its answer is not up to the model.
        (["old Archon", "abc"], "old Archon", "how", True),
        # Without a second search, when nothing else was found.
        (["old Archon", "old Archon"], None, "nothing", True),
        (["old Archon", "abc"], None, "nothing", False),
        # An old video that only mentions the tool, though the caller named it.
        (["old Archon", "old"], "old", "how", False),
        (["old Archon", "abc"], "abc", "how", False),
        (["old Archon", "old Archon"], None, f"{agent.NEW_VERSION} Archon", False),
    ],
)
async def test_an_answer_from_old_videos_about_a_replaced_tool_says_so(
    monkeypatch, voice, first, inside, query, is_older
) -> None:
    """In the reply itself, so that later turns read a marked answer. Unmarked, the model
    gave its own older answer as today's."""
    videos = videos_returning_hit()
    later = collections.defaultdict(dict)
    later["abc"] = {"taken_back_later": {"text": "Not since June."}, "warning": "Old."}
    videos.search = lambda _query, _latest, video_id: [
        HIT | {"video_id": found, "text": "Archon runs the tests."} | later[found]
        for found in ([video_id] if video_id else first)
    ]
    model = CheckingLLM(query, video_id=inside)
    spoken = []
    question = "Do agents run in Archon?"
    await ask(monkeypatch, voice, videos, model, question, "And then?", spoken=spoken)

    assert len(model.checked_from) == 2
    opening = f"{IS_OLDER} " if is_older else ""
    assert [text.strip() for text in spoken] == [f"{opening}{VOICED_REPLY}"] * 2
    # A later turn's answer is written from the marked one.
    assert model.seen[-1] == [f"{opening}{TAGGED_REPLY}"]
    shown = model.answered_from[-1]
    assert (agent.GO_ON[:40] in shown) == is_older
    # Left in, today's steps were given after the opening.
    assert (agent.NEWER_LEFT_OUT in shown) == (is_older and "abc" in first)
    assert ("Not since June." in shown) == (not is_older and "abc" in first)
    # The check can't tell from every title which videos show the older version.
    assert "the older version of Archon" in model.checked_from[0]


@pytest.mark.parametrize("theirs", ["Yes.", "No."])
async def test_only_a_question_about_the_callers_older_tool_is_answered_from_its_videos(
    monkeypatch, voice, theirs
) -> None:
    """A caller who had said they have the older Archon heard "This is about the older
    version of Archon" before an answer about subagents."""
    videos = videos_returning_hit()
    searched = []

    def search(query, latest, video_id) -> list[dict]:
        searched.append((query, video_id))
        return [HIT | {"video_id": id_} for id_ in [video_id or "abc", "old Archon"]]

    videos.search = search
    model = CheckingLLM(f"{agent.OLDER_VERSION} Archon ports", "old Archon", theirs)
    spoken = []
    question = "Do agents test themselves?"
    await ask(monkeypatch, voice, videos, model, question, spoken=spoken)

    about = theirs == "Yes."
    inside = [("Archon ports", "old Archon")] if about else []
    assert searched == [(question, None), *inside]
    assert spoken[0].startswith(IS_OLDER) == about
    # If not, the answer is written from what it would be without a check.
    assert (agent.GO_ON[:40] in model.answered_from[-1]) == about


@pytest.mark.parametrize(
    ("finds", "fails", "lookups", "noted"),
    [
        (["old", "abc"], "new version", 2, False),
        (["old", "abc"], "inside", 3, True),
        (["old"], None, 2, True),  # No newer video to look in.
    ],
)
async def test_old_passages_are_left_out_even_if_no_newer_video_can_be_searched(
    monkeypatch, voice, finds, fails, lookups, noted
) -> None:
    videos = videos_returning_hit()

    def search(query, latest, video_id) -> list[dict]:
        how = "new version" if agent.NEW_VERSION in query else video_id and "inside"
        if how and how == fails:
            raise RuntimeError("no videos")
        return [HIT | {"video_id": id_, "text": f"Archon in {id_}"} for id_ in finds]

    videos.search = search
    model = CheckingLLM(f"{agent.NEW_VERSION} Archon")
    question = "Do agents run in Archon?"
    [events] = await ask(monkeypatch, voice, videos, model, question)

    assert events == [*["function_call", "function_call_output"] * lookups, "message"]
    shown = model.answered_from[-1]
    assert agent.LEFT_OUT in shown
    assert "Archon in old" not in shown
    assert (agent.WHAT_IS_NOW[:40] in shown) == noted


class ChoosingLLM(CheckingLLM):
    """Chooses the next of `searches`, a query and a video_id, each time it has to search.
    Keeps what it was shown when asked whether only old videos answer."""

    def __init__(self, *searches: tuple[str | None, str | None]) -> None:
        super().__init__(None)
        self.searches = iter(searches)
        self.judged_from: list[str] = []

    def chat(self, *, chat_ctx, tool_choice=None, **kwargs):
        if isinstance(tool_choice, dict):
            self.query, self.video_id = next(self.searches)
        if asks_for_verdict(chat_ctx, agent.ONLY_SAID_BEFORE):
            self.judged_from.append(chat_ctx.items[-1].text_content)
        return super().chat(chat_ctx=chat_ctx, tool_choice=tool_choice, **kwargs)


NEW_ARCHON = (f"{agent.NEW_VERSION} Archon", None)
NEW_ROVER = (f"{agent.NEW_VERSION} Rover", None)
NOTHING = ("nothing", None)
IN_OLD_ARCHON = (f"{agent.OLDER_VERSION} Archon ports", "old Archon")


@pytest.mark.parametrize(
    ("searches", "found", "is_left_out"),
    [
        # The old passage is from the first turn's search, then from the last turn's own.
        ([NEW_ARCHON, NOTHING], [["old", "abc"], ["old 2", "abc"]], True),
        ([NEW_ARCHON, NOTHING], [["old 2", "abc"], ["old", "abc"]], True),
        # An answer about the older version came after it.
        (
            [NEW_ARCHON, IN_OLD_ARCHON, NOTHING],
            [["old", "abc"], ["old Archon", "abc"], ["old", "abc"]],
            False,
        ),
        # The caller asks about that video.
        ([NEW_ARCHON, ("how", "old")], [["old", "abc"]] * 2, False),
    ],
)
async def test_once_about_todays_tool_later_answers_leave_out_what_it_was(
    monkeypatch, voice, searches, found, is_left_out
) -> None:
    """After a question about another tool, the check took "it" for that one, and last
    year's features of Archon were confirmed from what the call had found before."""
    questions = [
        "Do agents run in Archon?",
        "Do agents test?",
        "Does it still do that?",
    ]
    questions = questions[: len(searches)]
    says = {"old": "Archon in 2025", "old 2": "Tests in 2025"}
    videos = videos_returning_hit()

    def search(query, latest, video_id) -> list[dict]:
        if video_id:
            ids = [video_id]
        elif query in questions:
            ids = found[questions.index(query)]
        else:
            ids = ["abc"]
        return [HIT | {"video_id": id_, "text": says.get(id_, "Today")} for id_ in ids]

    videos.search = search
    model = ChoosingLLM(*searches)
    spoken = []
    await ask(monkeypatch, voice, videos, model, *questions, spoken=spoken)

    shown = model.answered_from[-1]
    assert (agent.LEFT_OUT in shown) == is_left_out
    assert ("Archon in 2025" in shown) != is_left_out
    # The question may be about Archon only when its own search found that passage.
    asks_which = agent.WHICH_TOOL.format(tool="Archon")[:40] in shown
    assert asks_which == (is_left_out and "old" in found[-1])
    # What old videos say of other things stays, and there is no other note or opening.
    assert ("Tests in 2025" in shown) == is_left_out
    assert agent.WHAT_IS_NOW[:40] not in shown
    assert not spoken[-1].startswith(IS_OLDER)


@pytest.mark.parametrize(
    ("searches", "fails", "is_asked"),
    [
        ([NEW_ARCHON, NEW_ARCHON], None, [True, False]),
        ([NEW_ARCHON, NOTHING, NEW_ARCHON], None, [True, None, False]),
        # Without passages, the first answer couldn't say it.
        ([NEW_ARCHON, NEW_ARCHON], "search", [None, True]),
        # The caller heard an apology in place of the first answer.
        ([NEW_ARCHON, NEW_ARCHON, NEW_ARCHON], "answer", [True, True, False]),
        # Another tool that was replaced.
        ([NEW_ARCHON, NEW_ROVER, NEW_ROVER], None, [True, True, False]),
    ],
)
async def test_what_a_tool_is_now_is_asked_for_until_an_answer_was_asked(
    monkeypatch, voice, searches, fails, is_asked
) -> None:
    """Asked for it every time, Juno began six of eight answers with what Archon is. An
    answer about upgrading has to be asked too: it begins with something else, left out what
    Archon is, and no later answer said it."""

    class FailingOnceLLM(ChoosingLLM):
        broken = fails == "answer"

        def chat(self, *, chat_ctx, **kwargs):
            stream = super().chat(chat_ctx=chat_ctx, **kwargs)
            answered_from = "".join(self.answered_from[-1:])
            if not self.broken or agent.WHAT_IS_NOW[:40] not in answered_from:
                return stream
            self.broken = False
            return FailingStream(
                self,
                chat_ctx=chat_ctx,
                tools=[],
                conn_options=DEFAULT_API_CONNECT_OPTIONS,
            )

    class FailingStream(llm.LLMStream):
        async def _run(self) -> None:
            raise APIStatusError("bad", status_code=400)

    videos = videos_returning_hit()
    videos.replaced = lambda text: [
        tool for tool in ("Archon", "Rover") if tool.lower() in text.lower()
    ]
    failures = [RuntimeError("down")] if fails == "search" else []

    def search(query, latest, video_id) -> list[dict]:
        if agent.NEW_VERSION in query and failures:
            raise failures.pop()
        return [HIT]

    videos.search = search
    questions = [
        f"Do agents run in {'Rover' if search is NEW_ROVER else 'Archon'}, part {part}?"
        for part, search in enumerate(searches)
    ]
    model, spoken = FailingOnceLLM(*searches), []
    await ask(monkeypatch, voice, videos, model, *questions, spoken=spoken)

    assert (agent.NO_ANSWER_MESSAGE in spoken) == (fails == "answer")
    for question, following, asked in zip(
        questions, [*questions[1:], None], is_asked, strict=True
    ):
        # The last request of the turn is the one that was answered from.
        shown = [
            text
            for text in model.answered_from
            if question in text and not (following and following in text)
        ][-1]
        assert (agent.WHAT_IS_NOW[:40] in shown) == (asked is not None)
        assert ("different tool, not an update of theirs" in shown) == (
            asked is not None
        )
        assert (agent.SAY_WHAT_IT_IS[:40] in shown) == bool(asked)
        about_upgrading = f"not an update of theirs{agent.AND_WHAT_IT_IS}"
        assert (about_upgrading in shown) == bool(asked)


async def test_asking_whether_the_caller_is_there_tells_them_nothing_about_a_tool() -> (
    None
):
    """A caller can go quiet after the apology, and then ask again."""
    juno = agent.Juno()
    juno._checks["new"] = "Archon"
    found = llm.FunctionCallOutput(
        name="search_videos", call_id="new", output="{}", is_error=False
    )
    apology, still_there, reply = (
        llm.ChatMessage(role="assistant", content=[words])
        for words in (
            agent.NO_ANSWER_MESSAGE,
            agent.STILL_THERE,
            "It builds harnesses.",
        )
    )

    assert juno._told_what_it_is([found, apology, still_there]) == set()
    assert juno._told_what_it_is([found, reply]) == {"Archon"}


LINKED_STEPS = (
    "In the template linked in the description, the installation steps are at the top of "
    "the readme."
)


@pytest.mark.parametrize(
    ("questions", "text", "is_told"),
    [
        (["How do I install Claude Code?"], LINKED_STEPS, True),
        # The second question's own search finds something else.
        (["How do I install Claude Code?", "And on Windows?"], LINKED_STEPS, True),
        (["How do I install Codex?"], LINKED_STEPS, False),
        (
            ["How do I install Claude Code?"],
            "The installation steps are in the readme.",
            False,
        ),
        # Juno told callers of a template here too, and there is none.
        (
            ["How do I install Claude Code?"],
            "The repo is linked in the description, with installation steps in the readme.",
            False,
        ),
        (
            ["How do I install Claude Code?"],
            "The template linked in the description has a readme on running everything.",
            False,
        ),
    ],
)
async def test_juno_is_told_to_say_where_linked_install_steps_are(
    monkeypatch, voice, questions, text, is_told
) -> None:
    """Juno only said that it didn't know the command. Told so whatever the caller had
    named, it sent callers who asked about Codex to the steps for Claude Code."""
    title = "A Complete Guide to Claude Code"
    videos = videos_returning_hit()
    videos.search = lambda query, *_: [
        HIT | {"title": title, "text": text} if query == questions[0] else HIT
    ]
    model = CheckingLLM(None)
    await ask(monkeypatch, voice, videos, model, *questions)

    note = agent.WHERE_STEPS_ARE.format(title=title)
    assert (note[-60:] in model.answered_from[-1]) == is_told


WHAT_WAS_SAID = "What does he say about agents linking tasks in Archon?"


def videos_with_an_older_answer(searched: list) -> SimpleNamespace:
    """The answer is only in "old Archon", which the first search finds beside a newer video
    unless the question is "Do agents test in Archon?". Another newer
    video is found only by a search of just those."""
    videos = videos_returning_hit()
    says = {
        "old Archon": "Archon should link tasks",
        "abc": "Archon builds harnesses",
    }

    def search(query, latest, video_id) -> list[dict]:
        searched.append((query, video_id))
        ids = [video_id] if video_id else ["old Archon", "abc"]
        if query == "Do agents test in Archon?" and not video_id:
            ids = ["old", "abc"]
        elif agent.NEW_VERSION in query:
            ids = ["abc"]
        return [
            HIT | {"video_id": id_, "text": says.get(id_, "Archon in 2025")}
            for id_ in ids
        ]

    videos.search = search
    videos.search_recent = lambda query: [
        HIT | {"video_id": "newer", "text": f"Today, on {query}"}
    ]
    return videos


@pytest.mark.parametrize(
    "only_before", ["Yes.", "no", APIStatusError("bad", status_code=400)]
)
async def test_what_was_said_only_about_the_older_version_is_given_as_that(
    monkeypatch, voice, only_before
) -> None:
    """Juno found it, looked for the new version, and then said that the videos don't have
    it, because what old videos say was left out."""
    searched, spoken = [], []
    videos = videos_with_an_older_answer(searched)
    model = ChoosingLLM(NEW_ARCHON, NEW_ARCHON)
    model.only_before = only_before
    first = [
        (WHAT_WAS_SAID, None),
        (agent.NEW_VERSION_SEARCH.format(tool="Archon"), None),
        (WHAT_WAS_SAID, "abc"),
    ]
    await ask(monkeypatch, voice, videos, model, WHAT_WAS_SAID, spoken=spoken)

    goes_back = only_before == "Yes."
    assert searched == [*first, *([(WHAT_WAS_SAID, "old Archon")] * goes_back)]
    assert spoken[-1].startswith(IS_OLDER) == goes_back
    shown = model.answered_from[-1]
    assert ("Archon should link tasks" in shown) == goes_back
    assert ("Archon builds harnesses" in shown) != goes_back
    assert (agent.GO_ON[:40] in shown) == goes_back
    assert (agent.WHAT_IS_NOW[:40] in shown) != goes_back
    # It is asked once, and reads what old videos say, which the answer can't, and what a
    # search of all newer ones finds. From the turn's own searches, it said that only old
    # videos cover Docker. The tool is named, because the caller may have said "it".
    [judged] = model.judged_from
    assert "Archon should link tasks" in judged
    assert f"Today, on Archon: {WHAT_WAS_SAID}" in judged


TELLS = "we need a system centered around worktrees"


def stance(**fields: str) -> dict:
    """What the model finds that Cole says of worktrees, asked with STANCE."""
    worktrees = {"asked": "yes", "who": "Cole", "doing": "using worktrees"}
    return worktrees | {"do_it": TELLS, "not_to": "no"} | fields


WARNS = {"do_it": "", "dont": "they can get messy"}
# As with sub agents, which he recommends for planning and not for writing code.
BOTH = {
    "dont": "not for small fixes",
    "only": "for big changes, but not for small fixes",
}
SMALL = BOTH | {"doing": "using worktrees for small fixes", "use": "small fixes"}


@pytest.mark.parametrize(
    ("judged", "after_an_answer", "yes_or_no"),
    [
        ({}, "So Cole recommends using worktrees.", "Yes, Cole recommends"),
        ({"not_to": "yes"}, "So Cole recommends using", "No, Cole recommends"),
        (WARNS, "So Cole warns against using", "No, Cole warns against"),
        (
            WARNS | {"not_to": "yes", "without": "a backup"},
            "So Cole warns against using worktrees without a backup.",
            "Yes, Cole warns against using worktrees without a backup.",
        ),
        (
            BOTH,
            "So Cole recommends using worktrees for big changes, but not for small fixes.",
            "Yes, Cole recommends using worktrees for big changes, but not",
        ),
        # Words against leaving it out are advice to do it, but not when the caller asks
        # about leaving it out.
        ({"dont": "don't skimp on it"}, "So Cole recommends using", "Yes, Cole rec"),
        ({"dont": "don't skip it", "question": "Would he tell me to skip it?"}, "", ""),
        # He says both, and not when which one holds.
        (
            BOTH | {"only": ""},
            "",
            "",
        ),
        (
            SMALL | {"for_use": "no"},
            "So Cole warns against using worktrees for small fixes.",
            "No, Cole warns against using worktrees for small fixes.",
        ),
        (
            SMALL | {"for_use": "yes"},
            "So Cole recommends using worktrees for small fixes.",
            "Yes, Cole recommends using worktrees for small fixes.",
        ),
        # What he says of other uses is no advice on the one they ask about.
        (SMALL | {"for_use": "unsaid"}, "", "I can't give you a yes or no, because"),
        (
            {"do_it": "", "works": "it'll also work", "uses": "I use it"},
            "Cole says that it works, but I didn't find a recommendation",
            "No, I only found Cole saying that it works.",
        ),
        (
            {"do_it": "", "uses": "I use it", "who": "Rasmus Widing"},
            "Rasmus Widing uses it, but I didn't find a recommendation",
            "No, I only found Rasmus Widing using it.",
        ),
        ({"do_it": ""}, "", "I can't give you a yes or no, because"),
        ({"asked": "no"}, "", ""),
        ({"who": None}, "", ""),
        ({"doing": ""}, "", ""),
        ({"not_to": None}, "So Cole recommends", ""),
    ],
)
def test_the_verdict_is_what_was_said_however_the_caller_asked(
    judged, after_an_answer, yes_or_no
) -> None:
    for expected, wants_yes_or_no in ((after_an_answer, False), (yes_or_no, True)):
        said = agent.verdict(stance(**judged), wants_yes_or_no)
        assert said.startswith(expected)
        assert bool(said) == bool(expected)
    assert agent.verdict({}, True) == ""


INVERTED = "Would Cole tell me not to use worktrees?"
LOOKED_UP = ["function_call", "function_call_output", "message"]


async def asked_for_a_verdict(monkeypatch, voice, stances, *questions: str, **kwargs):
    """The turns, what the voice was given, and the model."""
    model, spoken = TaggedLLM(**kwargs), []
    model.stances = iter([s if isinstance(s, str) else json.dumps(s) for s in stances])
    turns = await ask(
        monkeypatch, voice, videos_returning_hit(), model, *questions, spoken=spoken
    )
    return turns, " ".join("".join(spoken).split()), model


@pytest.mark.parametrize(
    "follow_up",
    [
        "Yes or no?",
        "Just yes or no?",
        "So is that a yes or a no?",
        "So that's a no?",
        "Is that a yes, then?",
    ],
)
async def test_a_bare_yes_or_no_is_answered_from_the_question_before(
    monkeypatch, voice, follow_up
) -> None:
    """It used to search for "Yes or no?", and the model drew its own conclusion."""
    turns, spoken, model = await asked_for_a_verdict(
        monkeypatch, voice, [stance(not_to="yes")], INVERTED, follow_up, follow_up
    )

    assert turns == [LOOKED_UP, ["message"], ["message"]]
    no = "No, Cole recommends using worktrees."
    after = f"{VOICED_REPLY} So Cole recommends using worktrees."
    assert spoken.replace(" ", "") == f"{after}{no}{no}".replace(" ", "")
    assert len(model.seen) == len(model.stance_from) == 1
    # Shown again beside the question, without the notes that go with the passages.
    assert f'just said: "{INVERTED}"' in model.stance_from[0]
    assert "Automatic captions" not in model.stance_from[0]


async def test_the_model_never_reads_a_verdict_as_its_own_words(
    monkeypatch, voice
) -> None:
    """It copied them: "So Cole recommends planning. So Cole warns against skipping it.\""""
    asked = [INVERTED, "Would he tell me to skip planning?"]
    _, spoken, model = await asked_for_a_verdict(
        monkeypatch, voice, [stance(), stance(doing="planning")], *asked
    )

    assert "So Cole recommends using worktrees." in spoken
    assert model.seen == [[], [TAGGED_REPLY]]


@pytest.mark.parametrize("other", ["Yes or no, do I need Supabase?", "Does he use it?"])
async def test_a_verdict_never_answers_another_question(
    monkeypatch, voice, other
) -> None:
    """After "Does he use Cursor?", a "Yes or no?" got the verdict on an earlier topic."""
    turns, spoken, model = await asked_for_a_verdict(
        monkeypatch, voice, [stance(), {"asked": "no"}], INVERTED, other, "Yes or no?"
    )

    assert turns == [LOOKED_UP] * 3
    assert spoken.count("Cole recommends") == 1
    # What had no verdict isn't judged again. The model answers, free to say yes or no.
    assert len(model.stance_from) == 2
    told = [any(agent.LEAVE_VERDICT in note for note in notes) for notes in model.told]
    assert told == [True, True, False]


async def test_a_yes_or_no_in_the_question_gets_only_the_verdict(
    monkeypatch, voice
) -> None:
    asked = "Yes or no, does he warn against worktrees?"
    turns, spoken, _ = await asked_for_a_verdict(
        monkeypatch, voice, [stance(not_to="yes")], asked
    )

    assert turns == [LOOKED_UP]
    assert spoken == "No, Cole recommends using worktrees."


async def test_a_yes_or_no_that_takes_too_long_comes_after_the_answer(
    monkeypatch, voice
) -> None:
    monkeypatch.setattr(agent, "JUDGE_SECONDS", 0.05)

    async def slowly(self, chat_ctx, question) -> dict:
        await asyncio.sleep(0.5)
        return stance()

    monkeypatch.setattr(agent.Juno, "_stance", slowly)
    asked = "Yes or no, does Cole recommend worktrees?"
    _, spoken, _ = await asked_for_a_verdict(monkeypatch, voice, [], asked)

    after = f"{VOICED_REPLY} Yes, Cole recommends using worktrees."
    assert spoken.replace(" ", "") == after.replace(" ", "")


@pytest.mark.parametrize("asked", [INVERTED, "Yes or no, does Cole like worktrees?"])
async def test_without_a_judgement_the_answer_stands_and_nothing_is_logged_of_the_call(
    monkeypatch, voice, caplog, asked
) -> None:
    """Near the model's quota its replies are empty or cut off."""
    broken = ["", '{"asked": "yes", "who": "Cole", "doing": "using worktrees']
    _, spoken, model = await asked_for_a_verdict(monkeypatch, voice, broken, asked)

    assert spoken == VOICED_REPLY
    assert len(model.stance_from) == 2
    ours = [record for record in caplog.records if record.name == "agent"]
    assert any("could not judge" in record.message for record in ours)
    logged = " ".join(str(vars(record)) for record in ours)
    assert "Cole" not in logged and "using worktrees" not in logged


@pytest.mark.parametrize(
    ("asked", "judged"),
    [
        (["Should I use worktrees?"], 0),
        (["Does Rasmus recommend worktrees?"], 1),
        (["Would he use worktrees?"], 1),
        (["Does Cole use agents?", "And what about worktrees?"], 2),
    ],
)
async def test_the_model_leaves_the_verdict_out_just_when_code_says_it(
    monkeypatch, voice, asked, judged
) -> None:
    stances = [*[{"asked": "no"}] * (judged - 1), stance()]
    _, spoken, model = await asked_for_a_verdict(monkeypatch, voice, stances, *asked)

    assert len(model.stance_from) == judged
    assert ("So Cole recommends" in spoken) == bool(judged)
    told = [any(agent.LEAVE_VERDICT in note for note in notes) for notes in model.told]
    assert told == [bool(judged)] * len(asked)


@pytest.mark.parametrize("who", ["my boss", "he", None])
async def test_only_cole_and_his_guests_get_a_verdict(monkeypatch, voice, who) -> None:
    asked = "My boss says he wants us to stop using worktrees. Is he right?"
    _, spoken, _ = await asked_for_a_verdict(
        monkeypatch, voice, [stance(who=who)], asked
    )

    assert spoken == VOICED_REPLY


async def test_nothing_is_judged_when_no_video_could_be_searched(
    monkeypatch, voice
) -> None:
    def fail(*_) -> None:
        raise RuntimeError("no videos")

    videos, model, spoken = videos_returning_hit(), TaggedLLM(), []
    videos.search = fail
    await ask(monkeypatch, voice, videos, model, INVERTED, spoken=spoken)

    assert model.stance_from == []


async def test_no_verdict_follows_a_tool_call_or_an_apology(monkeypatch) -> None:
    call = llm.FunctionToolCall(name="read_transcript", arguments="{}", call_id="read")
    reading = llm.ChatChunk(
        id="reply", delta=llm.ChoiceDelta(role="assistant", tool_calls=[call])
    )
    words = text_chunk("Start small.")

    async def judged(self, chat_ctx, question) -> dict:
        return stance()

    monkeypatch.setattr(agent.Juno, "_stance", judged)
    juno = agent.Juno(videos_returning_hit())
    said = [llm.ChatMessage(role="user", content=[INVERTED])]

    async def heard(*chunks) -> list:
        async def reply():
            for chunk in chunks:
                yield chunk

        ctx = llm.ChatContext(said)
        following = juno._with_verdict(said, ctx, reply())
        return [
            chunk
            async for chunk in following
            if not isinstance(chunk, agent.FlushSentinel)
        ]

    assert await heard(words) == [words, " So Cole recommends using worktrees."]
    assert await heard(words, reading) == [words, reading]
    assert await heard(agent.NO_ANSWER_MESSAGE) == [agent.NO_ANSWER_MESSAGE]


async def test_after_what_was_said_before_todays_tool_is_kept_apart_again(
    monkeypatch, voice
) -> None:
    searched, spoken = [], []
    videos = videos_with_an_older_answer(searched)
    model = ChoosingLLM(NEW_ARCHON, NEW_ARCHON)
    model.only_before = "yes"
    asked = [WHAT_WAS_SAID, "Do agents test in Archon?"]
    await ask(monkeypatch, voice, videos, model, *asked, spoken=spoken)

    # The second question found no old video about Archon, so nothing was asked about one.
    assert len(model.judged_from) == 1
    assert spoken[0].startswith(IS_OLDER)
    assert not spoken[-1].startswith(IS_OLDER)
    shown = model.answered_from[-1]
    assert "Archon should link tasks" not in shown
    assert agent.WHAT_IS_NOW[:40] in shown
    # The first answer looked for today's tool too, but wasn't about it.
    assert agent.SAY_WHAT_IT_IS[:40] in shown


async def test_without_a_search_of_newer_videos_the_answer_stays_about_todays_tool(
    monkeypatch, voice
) -> None:
    def fail(query) -> None:
        raise RuntimeError("no videos")

    searched, spoken = [], []
    videos = videos_with_an_older_answer(searched)
    videos.search_recent = fail
    model = ChoosingLLM(NEW_ARCHON)
    model.only_before = "yes"
    await ask(monkeypatch, voice, videos, model, WHAT_WAS_SAID, spoken=spoken)

    assert model.judged_from == []
    assert [text.strip() for text in spoken] == [VOICED_REPLY]


async def test_a_failed_search_of_the_old_video_leaves_the_answer_about_todays_tool(
    monkeypatch, voice
) -> None:
    searched, spoken = [], []
    videos = videos_with_an_older_answer(searched)
    finds = videos.search

    def search(query, latest, video_id) -> list[dict]:
        if video_id == "old Archon":
            raise RuntimeError("no videos")
        return finds(query, latest, video_id)

    videos.search = search
    model = ChoosingLLM(NEW_ARCHON)
    model.only_before = "yes"
    await ask(monkeypatch, voice, videos, model, WHAT_WAS_SAID, spoken=spoken)

    assert not spoken[-1].startswith(IS_OLDER)
    shown = model.answered_from[-1]
    assert "Archon should link tasks" not in shown
    assert agent.WHAT_IS_NOW[:40] in shown


@pytest.mark.parametrize(
    ("question", "goes_back"),
    [(WHAT_WAS_SAID, True), ("Do agents link tasks?", False)],
)
async def test_without_a_check_only_a_caller_who_names_the_tool_is_sent_back(
    monkeypatch, voice, question, goes_back
) -> None:
    """Other questions get no extra wait. The check chose nothing, and the answer came from
    the old video without saying that it is about the older version."""
    searched, spoken = [], []
    videos = videos_with_an_older_answer(searched)
    model = ChoosingLLM(NOTHING)
    model.only_before = "yes"
    await ask(monkeypatch, voice, videos, model, question, spoken=spoken)

    assert len(model.judged_from) == goes_back
    assert searched == [(question, None), *([(question, "old Archon")] * goes_back)]
    assert spoken[-1].startswith(IS_OLDER) == goes_back


async def test_nothing_goes_before_a_tool_call_or_an_apology() -> None:
    call = llm.FunctionToolCall(name="read_transcript", arguments="{}", call_id="read")
    reading = llm.ChatChunk(
        id="reply", delta=llm.ChoiceDelta(role="assistant", tool_calls=[call])
    )

    async def heard(*chunks: llm.ChatChunk | str) -> list[llm.ChatChunk | str]:
        async def reply():
            for chunk in chunks:
                yield chunk

        return [chunk async for chunk in agent.starting_with(IS_OLDER, reply())]

    blank, first, second = text_chunk("\n"), text_chunk("Start"), text_chunk(" small.")
    assert await heard(blank, reading) == [blank, reading]
    assert await heard(agent.NO_ANSWER_MESSAGE) == [agent.NO_ANSWER_MESSAGE]
    assert await heard(first, second) == [f"{IS_OLDER} ", first, second]


@pytest.mark.parametrize("speaks_first", [False, True])
async def test_an_answer_that_reads_on_first_says_once_that_it_is_older(
    monkeypatch, voice, speaks_first
) -> None:
    class ReadingOnLLM(CheckingLLM):
        """Reads on in the old video before it answers, perhaps with a few words first."""

        def chat(self, *, tool_choice=None, **kwargs):
            stream = super().chat(tool_choice=tool_choice, **kwargs)
            # The first answer is dropped for the check, and the second reads on.
            if isinstance(tool_choice, dict) or len(self.answered_from) != 2:
                return stream
            read = {"video_id": "old Archon", "start_seconds": 725}
            call = llm.FunctionToolCall(
                name="read_transcript", arguments=json.dumps(read), call_id="read"
            )
            return ReadOnStream(
                self,
                call,
                chat_ctx=kwargs["chat_ctx"],
                tools=kwargs["tools"],
                conn_options=DEFAULT_API_CONNECT_OPTIONS,
            )

    class ReadOnStream(llm.LLMStream):
        def __init__(self, model, call, **kwargs) -> None:
            self.call = call
            super().__init__(model, **kwargs)

        async def _run(self) -> None:
            if speaks_first:
                self._event_ch.send_nowait(text_chunk("Let me look."))
            delta = llm.ChoiceDelta(role="assistant", tool_calls=[self.call])
            self._event_ch.send_nowait(llm.ChatChunk(id="reply", delta=delta))

    videos = videos_returning_hit()
    model = ReadingOnLLM("how", video_id="old Archon")
    spoken = []
    question = "Do agents run in Archon?"
    videos.search = videos.read = lambda *_: [HIT | {"video_id": "old Archon"}]
    turns = await ask(monkeypatch, voice, videos, model, question, spoken=spoken)

    assert turns[0].count("function_call") == 3
    before = ["Let me look."] if speaks_first else []
    said = [*before, VOICED_REPLY]
    said[0] = f"{IS_OLDER} {said[0]}"
    assert [text.strip() for text in spoken if text.strip()] == said


class JudgingLLM(llm.LLM):
    """Plays one turn from a script. `verdicts` say whether the passages answer the caller,
    `searches` are what it asks for when it has to search, and `drafts` are its answers: words,
    or the arguments of a search of its own. A verdict can also be an error, or None for one
    that never comes."""

    def __init__(self, verdicts, searches=(), drafts=()) -> None:
        super().__init__()
        self.script = {
            "verdict": list(verdicts),
            "search": list(searches),
            "draft": [*drafts, *["Here you go."] * 4],
        }
        self.asked: list[tuple[str, str]] = []  # What for, and what it was shown.
        self.offered: list[list[str]] = []  # The tools for each answer.

    def chat(
        self,
        *,
        chat_ctx,
        tools=None,
        tool_choice=None,
        conn_options=DEFAULT_API_CONNECT_OPTIONS,
        **_,
    ):
        kind = "search" if isinstance(tool_choice, dict) else "draft"
        if asks_for_verdict(chat_ctx):
            kind = "verdict"
        if kind == "draft":
            self.offered.append(sorted(tool.id for tool in tools))
        self.asked.append((kind, str(chat_ctx.to_dict())))
        stream = JudgingStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )
        stream.says = self.script[kind].pop(0)
        return stream

    def shown(self, kind: str) -> list[str]:
        return [shown for asked, shown in self.asked if asked == kind]


class JudgingStream(llm.LLMStream):
    async def _run(self) -> None:
        if self.says is None:
            await asyncio.Event().wait()
        if isinstance(self.says, Exception):
            raise self.says
        words, calls = self.says, []
        if isinstance(self.says, dict):
            # A tag for the voice can come first, and in pieces.
            for piece in ("<expr type=", '"expression"/>'):
                delta = llm.ChoiceDelta(role="assistant", content=piece)
                self._event_ch.send_nowait(llm.ChatChunk(id="tag", delta=delta))
            words = None
            call_id, asked = utils.shortuuid("call_"), json.dumps(self.says)
            calls = [
                llm.FunctionToolCall(
                    name="search_videos", arguments=asked, call_id=call_id
                )
            ]
        delta = llm.ChoiceDelta(role="assistant", content=words, tool_calls=calls)
        self._event_ch.send_nowait(llm.ChatChunk(id="reply", delta=delta))


ASKED = "No, the one with Kiro. Who won that?"
WHOLE = {"query": "Who won the Kiro hackathon?", "video_id": "abc"}
OVER_ALL = (WHOLE["query"], False, None)
SHORT = {"query": "Who took first place?", "video_id": "abc"}
INSIDE = (SHORT["query"], False, "abc")
IN_OTHER = {"query": "who won", "video_id": "other"}


@pytest.mark.parametrize(
    ("model", "searched"),
    [
        # The whole question over all videos, then a short one inside one of them.
        (JudgingLLM(["no", "no"], [WHOLE, SHORT]), [OVER_ALL, INSIDE]),
        (JudgingLLM(["no", "yes"], [WHOLE]), [OVER_ALL]),
        (JudgingLLM(["yes"]), []),
        (JudgingLLM(["none"]), []),
        (JudgingLLM(["no"], [{"query": "Nothing."}]), []),
        # A search that Juno asks for by itself goes first. Only it knows `latest`.
        (
            JudgingLLM(["no"], [], [{"query": "newest", "latest": True}]),
            [("newest", True, None)],
        ),
        # Inside one video only after the whole question, which can find a better one.
        (
            JudgingLLM(["no", "no"], [WHOLE], ["Um.", IN_OTHER]),
            [OVER_ALL, ("who won", False, "other")],
        ),
        (JudgingLLM(["no", "yes"], [WHOLE], [IN_OTHER]), [OVER_ALL]),
        (
            JudgingLLM(["no"], [{"query": ASKED}], [IN_OTHER]),
            [("who won", False, "other")],
        ),
        # The caller's own words were searched for already.
        (JudgingLLM(["no"], [{"query": ASKED.lower()}, SHORT]), [INSIDE]),
        # A video that no search found, so the one with the best passage.
        (
            JudgingLLM(["no", "no"], [WHOLE, SHORT | {"video_id": "made up"}]),
            [OVER_ALL, INSIDE],
        ),
        # Without a verdict the caller gets the answer already written.
        (JudgingLLM([APIStatusError("bad", status_code=400)]), []),
        (JudgingLLM([None]), []),
    ],
    ids=[
        "both",
        "whole question",
        "answered",
        "no question",
        "nothing to look for",
        "own search",
        "own search inside, second",
        "own search inside, too early",
        "own search inside, same question",
        "same question",
        "unknown video",
        "judge failed",
        "judge late",
    ],
)
async def test_juno_searches_again_when_the_passages_do_not_answer(
    monkeypatch, voice, model, searched
) -> None:
    """Left to decide, the model said it had looked through the videos when it hadn't."""
    monkeypatch.setattr(agent, "JUDGE_SECONDS", 0.2)
    videos, made = videos_returning_hit(), []

    def search(query, latest, video_id) -> list[dict]:
        made.append((query, latest, video_id))
        return [HIT, HIT | {"video_id": "other"}]

    videos.search = search
    [events] = await ask(monkeypatch, voice, videos, model, ASKED)

    assert made == [(ASKED, False, None), *searched]
    # What was drafted before a search is never heard.
    lookup = ["function_call", "function_call_output"]
    assert events == [*lookup * len(made), "message"]
    # What the passages say isn't needed to choose a search, and is slow to read.
    assert not any(HIT["text"] in shown for shown in model.shown("search"))


async def test_juno_makes_at_most_two_more_lookups(monkeypatch, voice) -> None:
    """More would be dead air, so the model isn't left to keep to it. Without the tools but
    not told why, it still called them, or said nothing."""
    drafts = [{"query": "one"}, {"query": "two"}]
    model = JudgingLLM(["no", "no"], [], drafts)
    await ask(monkeypatch, voice, videos_returning_hit(), model, ASKED)

    everything = ["read_transcript", "redeem_code", "search_videos"]
    assert model.offered == [everything, everything, ["redeem_code"]]
    told = [agent.LAST_LOOKUP_MADE in shown for shown in model.shown("draft")]
    assert told == [False, False, True]


async def test_a_follow_up_is_judged_with_the_passages_of_the_last_answer(
    monkeypatch, voice
) -> None:
    """Follow-ups are answered from them. Without them, one was searched for again."""
    videos = videos_returning_hit()
    videos.search = lambda query, *_: [HIT | {"text": f"[Cole Medin:] On {query}"}]
    model = JudgingLLM(["yes", "yes"])
    await ask(monkeypatch, voice, videos, model, "hooks", "Which video was that?")

    assert "[Cole Medin:] On hooks" in model.shown("verdict")[-1]


async def test_a_video_about_an_older_version_is_not_searched_because_nothing_answers(
    monkeypatch, voice
) -> None:
    """Only the check for old videos goes there. After a search inside one, an answer about
    anything else would start with "This is about the older version of Archon"."""
    videos, made = videos_returning_hit(), []

    def search(query, latest, video_id) -> list[dict]:
        made.append(video_id)
        return [HIT | {"video_id": "old Archon"}, HIT]

    videos.search = search
    model = JudgingLLM(["no", "no"], [WHOLE, SHORT | {"video_id": "old Archon"}])
    spoken = []
    await ask(monkeypatch, voice, videos, model, ASKED, spoken=spoken)

    assert made == [None, None, HIT["video_id"]]
    assert [text.strip() for text in spoken if text.strip()] == ["Here you go."]


@pytest.mark.parametrize(("also_found", "searched"), [(False, "abc"), (True, "folder")])
async def test_a_video_found_only_to_name_a_folder_is_not_searched_further(
    monkeypatch, voice, also_found, searched
) -> None:
    """ "Will AI coding make my skills worse?" was answered from the video that says where
    SKILL.md goes."""
    videos, made = videos_returning_hit(), []
    folder = HIT | {"video_id": "folder"}

    def search(query, latest, video_id) -> list[dict]:
        made.append(video_id)
        return [folder | {"only_for_folder": True}, HIT, *([folder] * also_found)]

    videos.search = search
    model = JudgingLLM(["no", "no"], [WHOLE, SHORT | {"video_id": "folder"}])
    await ask(monkeypatch, voice, videos, model, ASKED)

    assert made == [None, None, searched]


async def test_the_best_video_is_searched_further_when_a_folder_came_before_it(
    monkeypatch, voice
) -> None:
    videos, made = videos_returning_hit(), []
    folder = HIT | {"video_id": "folder", "moved_for_folder": True}

    def search(query, latest, video_id) -> list[dict]:
        made.append(video_id)
        return [folder, HIT]

    videos.search = search
    model = JudgingLLM(["no", "no"], [WHOLE, SHORT | {"video_id": "made up"}])
    await ask(monkeypatch, voice, videos, model, ASKED)

    assert made == [None, None, HIT["video_id"]]


async def test_a_search_for_the_new_version_goes_before_the_judge(
    monkeypatch, voice
) -> None:
    """The search inside the newer video comes with it, so it doesn't take the last lookup
    from Juno, and a turn that uses every lookup still ends in an answer."""
    videos, made = videos_returning_hit(), []

    def search(query, latest, video_id) -> list[dict]:
        made.append((query, video_id))
        return [HIT | {"video_id": "old"}, HIT]

    videos.search = search
    newer = f"{agent.NEW_VERSION} Archon"
    model = JudgingLLM(["no"], [{"query": newer}], ["Um.", {"query": "own"}])
    asked = "Do agents test themselves?"
    [events] = await ask(monkeypatch, voice, videos, model, asked)

    assert made == [
        (asked, None),
        (agent.NEW_VERSION_SEARCH.format(tool="Archon"), None),
        (asked, "abc"),
        ("own", None),
    ]
    assert events[-1] == "message"
    everything = ["read_transcript", "redeem_code", "search_videos"]
    assert model.offered == [everything, everything, ["redeem_code"]]
    assert len(model.shown("verdict")) == 1  # What they found isn't judged again.


@pytest.mark.parametrize(
    ("question", "phrase"),
    [
        ("Which database does it use?", "what database do you want to use? SQL Lite"),
        ("What database is behind it?", "what database do you want to use? SQL Lite"),
        ("What database is under it?", "what database do you want to use? SQL Lite"),
        (
            "How does it log in to Claude, do I need an API key?",
            "how do you want to authenticate with Claude?",
        ),
        # The walkthrough says that a subscription is enough. A later video takes it back.
        ("Do I have to put in an Anthropic key?", "And so starting June 15th"),
        # The videos only say "Codex subscription".
        ("Can I use my ChatGPT plan with it?", "Codex subscriptions with Archon"),
        ("Can it use OpenAI models?", "Codex subscriptions with Archon"),
        ("Can I run it with GPT?", "Codex subscriptions with Archon"),
    ],
)
async def test_what_a_caller_asks_about_todays_archon_is_found(
    monkeypatch, voice, question, phrase
) -> None:
    """With the real videos. The setup walkthrough answers these, about 59 minutes in, and
    neither the caller's words nor the search for the new version finds it. So Juno said that
    the newer videos don't mention it."""
    model = CheckingLLM(f"{agent.NEW_VERSION} Archon")
    videos = agent.Videos.load()
    await ask(monkeypatch, voice, videos, model, "What is Archon?", question)

    assert phrase in model.answered_from[-1]


async def test_every_turn_starts_with_a_search_for_what_the_caller_said(
    monkeypatch, voice
) -> None:
    shown = []

    class Model(TaggedLLM):
        """Never calls a tool, so any search here comes from the code."""

        def chat(self, *, chat_ctx, **kwargs):
            if not asks_for_verdict(chat_ctx):
                shown.append([item.id for item in chat_ctx.items])
            return super().chat(chat_ctx=chat_ctx, **kwargs)

    class Speaker(InstantSpeaker):
        """Can also keep playing until it is interrupted."""

        endless = False
        playing = asyncio.Event()

        def flush(self) -> None:
            if self.endless:
                io.AudioOutput.flush(self)
                self.playing.set()
            else:
                super().flush()

        def clear_buffer(self) -> None:
            if self.playing.is_set():
                self.playing.clear()
                self.on_playback_finished(playback_position=0.01, interrupted=True)

    class QuietJuno(SilentJuno):
        async def on_enter(self) -> None:
            pass

    monkeypatch.setattr(agent.inference, "LLM", lambda **kw: Model())

    async with AgentSession(**voice) as session:
        session.output.audio = speaker = Speaker()
        await session.start(QuietJuno(videos_returning_hit()))

        async def ask(words: str) -> None:
            result = await asyncio.wait_for(session.run(user_input=words), timeout=10)
            first = result.events[0].item
            assert first.type == "function_call"
            assert (first.name, json.loads(first.arguments)) == (
                "search_videos",
                {"query": words},
            )
            assert [event.type for event in result.events] == [
                "function_call",
                "function_call_output",
                "message",
            ]
            assert "lk.expressive.instructions" in shown[-1]

        await ask("What is Jev?")
        speaker.endless = True
        interrupted = asyncio.create_task(ask("Can Claude Code edit videos?"))
        await asyncio.wait_for(speaker.playing.wait(), timeout=10)
        speaker.endless = False
        await session.interrupt()
        await interrupted

        # LiveKit now also tells the model which results the caller did not hear.
        await ask("Why aren't we faster?")
        assert "lk.unheard_results_note" in shown[-1]


class ReadingLLM(TaggedLLM):
    """Records everything it is given to read, request by request."""

    def __init__(self) -> None:
        super().__init__()
        self.read: list[list[tuple]] = []

    def chat(self, *, chat_ctx, **kwargs):
        if not asks_for_verdict(chat_ctx):
            self.read.append(
                [
                    (item.role, item.raw_text_content)
                    if item.type == "message"
                    else (item.type,)
                    for item in chat_ctx.items
                ]
            )
        return super().chat(chat_ctx=chat_ctx, **kwargs)


@pytest.mark.parametrize("speaker", [agent.Juno, agent.AskForCode])
async def test_a_text_simulation_gives_the_model_what_a_call_does(
    monkeypatch, voice, speaker
) -> None:
    """Without this, a simulated call can pass for a prompt that fails on real ones."""

    async def quiet(_) -> None:
        pass

    monkeypatch.setattr(speaker, "on_enter", quiet)
    monkeypatch.setattr(speaker, "tts_node", SilentJuno.tts_node)

    async def model_reads(simulation) -> tuple[list, list]:
        model = ReadingLLM()
        monkeypatch.setattr(agent.inference, "LLM", lambda **kw: model)
        monkeypatch.setattr("livekit.agents.job.current_simulation", lambda: simulation)
        juno = agent.Juno(videos_returning_hit())
        async with AgentSession(userdata=granted(), **voice) as session:
            session.output.audio = InstantSpeaker()
            session.on("conversation_item_added", juno.clean_history)
            await session.start(juno if speaker is agent.Juno else speaker(model))
            for words in ("Hi", "And then?"):
                await asyncio.wait_for(session.run(user_input=words), timeout=10)
            history = [
                m.content for m in session.history.messages() if m.role == "assistant"
            ]
        return model.read, history

    on_a_call, _ = await model_reads(None)
    simulated, history = await model_reads(
        SimpleNamespace(simulation_mode=SimulationMode.SIMULATION_MODE_TEXT)
    )

    guide = voice["tts"].markup.llm_instructions()[:200]
    assert [guide in str(request) for request in on_a_call] == [True, True]
    assert simulated == on_a_call
    # The judge and the simulated caller read the history.
    assert history == [[CLEAN_REPLY]] * 2


# LiveKit's own retries, without their waits.
RETRIES = SessionConnectOptions(
    llm_conn_options=APIConnectOptions(max_retry=1, retry_interval=0)
)


class RejectingLLM(TaggedLLM):
    """Rejects every request while `broken`, after streaming `reply` if `midway`."""

    def __init__(self, midway: bool = False) -> None:
        super().__init__("Start small.")
        self.broken = True
        self.midway = midway

    def chat(self, *, chat_ctx, tools=None, conn_options=None, **kwargs):
        return RejectingStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class RejectingStream(TaggedStream):
    async def _run(self) -> None:
        if self._llm.midway or not self._llm.broken:
            await super()._run()
        if self._llm.broken:
            raise APIStatusError("no quota for: What is Jev?", status_code=429)


@pytest.fixture
async def rejected_call(monkeypatch, voice):
    """Starts a call whose model is a RejectingLLM."""

    class QuietJuno(SilentJuno):
        async def on_enter(self) -> None:
            pass

    async with AgentSession(conn_options=RETRIES, **voice) as session:

        async def start(model: RejectingLLM) -> AgentSession:
            monkeypatch.setattr(agent.inference, "LLM", lambda **kw: model)
            session.output.audio = InstantSpeaker()
            await session.start(QuietJuno(videos_returning_hit()))
            return session

        yield start


async def test_a_caller_hears_an_apology_when_the_model_fails_and_can_ask_again(
    rejected_call, caplog
) -> None:
    model = RejectingLLM()
    session = await rejected_call(model)

    async def ask() -> str:
        result = await asyncio.wait_for(
            session.run(user_input="What is Jev?"), timeout=10
        )
        assert [event.type for event in result.events] == [
            "function_call",
            "function_call_output",
            "message",
        ]
        return result.events[-1].item.text_content

    assert await ask() == agent.NO_ANSWER_MESSAGE
    # The answer, and the judge beside it.
    failures = [
        r for r in caplog.records if r.name == "agent" and r.levelname == "ERROR"
    ]
    assert len(failures) == 2
    for logged in failures:
        assert "429" in logged.getMessage()
        assert "Jev" not in str(logged.__dict__)

    model.broken = False
    assert await ask() == model.reply


async def test_no_apology_follows_a_reply_that_had_started(rejected_call) -> None:
    session = await rejected_call(RejectingLLM(midway=True))

    with pytest.raises(APIConnectionError):
        await asyncio.wait_for(session.run(user_input="What is Jev?"), timeout=10)

    said = [m.text_content or "" for m in session.history.messages()]
    assert not any(agent.NO_ANSWER_MESSAGE in text for text in said)


def test_juno_says_the_address_the_site_has() -> None:
    spoken = agent.WEBSITE.replace(" dash ", "-").replace(" dot ", ".")

    assert spoken == "ai-coding-hotline.vercel.app"


async def test_the_video_an_answer_names_reaches_the_record(monkeypatch, voice) -> None:
    """Through a real session, whose events and tool results the recorder reads."""
    monkeypatch.setenv("DATABASE_URL", "unused")
    monkeypatch.setenv("CALLER_HASH_SALT", "salt")
    model = TaggedLLM(
        '<expr type="expression" label="calm"/> In Agents That Test Themselves, about '
        "twelve minutes in, Cole says to let the agent run the tests."
    )
    monkeypatch.setattr(agent.inference, "LLM", lambda **kw: model)
    monkeypatch.setattr(record, "start_call", lambda call, max_seconds: 0)
    saved = []
    monkeypatch.setattr(record, "save_call", saved.append)
    joined, on_shutdown = [], []
    ctx = SimpleNamespace(
        is_fake_job=lambda: False,
        simulation_context=lambda: None,
        add_participant_entrypoint=joined.append,
        add_shutdown_callback=on_shutdown.append,
    )
    caller = SimpleNamespace(
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
        attributes={"sip.phoneNumber": "+12025550100"},
        joined_at=None,
    )

    class QuietJuno(SilentJuno):
        async def on_enter(self) -> None:
            pass

    async with AgentSession(**voice) as session:
        session.output.audio = InstantSpeaker()
        session.userdata = calls.record_call(ctx, session, 600)
        await joined[0](ctx, caller)
        juno = QuietJuno(videos_returning_hit())
        session.on("conversation_item_added", juno.clean_history)
        await session.start(juno)
        await asyncio.wait_for(session.run(user_input="How do I test?"), timeout=10)
    await on_shutdown[0]()

    assert [(s.video_id, s.title, s.start_seconds) for s in saved[-1].sources] == [
        (HIT["video_id"], HIT["title"], HIT["start_seconds"])
    ]


@pytest.mark.parametrize(
    ("grant", "goodbye"),
    [
        (Grant(0), agent.DAILY_LIMIT_MESSAGE),
        (Grant(0, withheld=True), agent.WITHHELD_LIMIT_MESSAGE),
    ],
)
async def test_a_caller_at_the_limit_hears_why_and_the_call_ends(
    monkeypatch, grant, goodbye
) -> None:
    model = TaggedLLM()
    monkeypatch.setattr(agent.inference, "LLM", lambda **kw: model)
    events = []
    ended = asyncio.Event()

    async def delete_room() -> None:
        events.append("hangup")

    ctx = SimpleNamespace(
        room=room_showing([]),
        delete_room=delete_room,
        shutdown=lambda **kw: ended.set(),
    )
    monkeypatch.setattr(agent, "get_job_context", lambda: ctx)

    def heard(ev: ConversationItemAddedEvent) -> None:
        if ev.item.type == "message":
            events.append((ev.item.text_content, ev.item.interrupted))

    time = CallTime(agent.MAX_CALL_SECONDS)
    async with AgentSession(tts=UnusedTTS(), userdata=time) as session:
        session.output.audio = InstantSpeaker()
        session.on("conversation_item_added", heard)
        await session.start(agent=SilentJuno())
        time.set(grant)
        await asyncio.wait_for(ended.wait(), timeout=10)

    assert events == [(agent.DISCLOSURE, False), (goodbye, False), "hangup"]
    assert model.seen == []


async def test_a_session_nobody_joined_can_close(monkeypatch) -> None:
    monkeypatch.setattr(agent.inference, "LLM", lambda **kw: TaggedLLM())
    session = AgentSession(tts=UnusedTTS(), userdata=CallTime(1))
    session.output.audio = InstantSpeaker()
    await session.start(agent=SilentJuno())
    await asyncio.sleep(0.05)

    await asyncio.wait_for(session.aclose(), timeout=10)


@pytest.mark.parametrize(
    ("role", "text", "stored"),
    [
        ("assistant", "Start small. <expr", "Start small."),
        ("assistant", 'Start small. <expr type="prosody"', "Start small."),
        ("assistant", "Is a < b?", "Is a < b?"),
        ("user", "What is <expr type='x'/>?", "What is <expr type='x'/>?"),
    ],
)
async def test_only_expression_tags_in_replies_are_removed(
    monkeypatch, role, text, stored
) -> None:
    monkeypatch.setattr(agent.inference, "LLM", lambda **kw: TaggedLLM())
    message = llm.ChatMessage(role=role, content=[text])

    agent.Juno().clean_history(ConversationItemAddedEvent(item=message))

    assert message.content == [stored]


async def test_calls_are_recorded_and_clean_from_the_moment_the_session_starts(
    monkeypatch,
) -> None:
    for name in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.setenv(name, "test" * 8)
    stored = []
    recorded = []
    recorded_at_start = []

    class Session(AgentSession):
        async def start(self, **kwargs) -> None:
            recorded_at_start.extend(recorded)
            # start() is where the SDK adds its console handler, so replies must
            # already be cleaned by then.
            reply = llm.ChatMessage(role="assistant", content=[TAGGED_REPLY])
            self.emit("conversation_item_added", ConversationItemAddedEvent(item=reply))
            stored.append(reply.content)

    async def connect() -> None:
        pass

    monkeypatch.setattr(agent, "AgentSession", Session)

    def record_call(ctx, session, max_seconds):
        recorded.append((ctx, max_seconds))
        return granted()

    monkeypatch.setattr(agent, "record_call", record_call)
    on_shutdown = []
    ctx = SimpleNamespace(
        room=SimpleNamespace(name="test"),
        proc=SimpleNamespace(userdata={"videos": None}),
        job=SimpleNamespace(room=SimpleNamespace(sid="RM_test")),
        add_shutdown_callback=on_shutdown.append,
        connect=connect,
        is_fake_job=lambda: False,
        simulation_context=lambda: None,
    )

    await agent.hotline(ctx)
    for callback in on_shutdown:  # stops the call-limit timer
        await callback()

    assert stored == [[CLEAN_REPLY]]
    assert recorded_at_start == [(ctx, 600)]


@pytest.mark.parametrize(
    ("digits", "checked"),
    [
        ("482913", "482913"),
        ("4 8 2 9 1 3", "482913"),
        ("482-913", "482913"),
        ("007 420", "007420"),
        ("48291", None),
        ("4829133", None),
        ("4242 4242 4242 4242", None),
        ("four eight two nine one three", None),
        ("٤٨٢٩١٣", None),
        ("correct", None),
        ("", None),
    ],
)
async def test_only_six_digits_are_checked(digits, checked) -> None:
    tried = []

    def check(code):
        tried.append(code)
        return Redemption("wrong", Grant(600))

    time = granted()
    time.check_code = check

    result, instruction = await agent.check_code(time, digits)

    assert tried == ([checked] if checked else [])
    if checked is None:
        assert result is None
        assert "one digit at a time" in instruction
    assert ("card details" in instruction) == (
        len(re.findall("[0-9]", digits)) > 6 and checked is None
    )


class CallingLLM(llm.LLM):
    """Answers each user turn with the next tool call, and anything else with "Okay."."""

    def __init__(self, *turns: tuple[str, str]) -> None:
        super().__init__()
        self.turns = list(turns)
        self.fails_after: str | None = None  # The type of chat item it fails after.

    def chat(self, *, chat_ctx, tools=None, conn_options=None, **kwargs):
        return CallingStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class CallingStream(llm.LLMStream):
    async def _run(self) -> None:
        last = self._chat_ctx.items[-1].type
        if last == self._llm.fails_after:
            raise APIStatusError("no quota", status_code=429)
        delta = llm.ChoiceDelta(role="assistant", content="Okay.")
        if last == "message" and self._llm.turns:
            name, arguments = self._llm.turns.pop(0)
            call = llm.FunctionToolCall(name=name, arguments=arguments, call_id=name)
            delta = llm.ChoiceDelta(role="assistant", tool_calls=[call])
        self._event_ch.send_nowait(llm.ChatChunk(id="reply", delta=delta))


@pytest.fixture
async def refused_call(monkeypatch):
    """Starts a call with no free time left. "482913" is a good code."""
    events = []
    ended = asyncio.Event()
    sessions = []

    async def delete_room() -> None:
        events.append("hangup")

    ctx = SimpleNamespace(delete_room=delete_room, shutdown=lambda **kw: ended.set())
    monkeypatch.setattr(agent, "get_job_context", lambda: ctx)
    monkeypatch.setattr(agent.AskForCode, "tts_node", SilentJuno.tts_node)

    def check(code):
        if code == "482913":
            return Redemption("accepted", Grant(600, paid=True), 7200)
        refusals = {"999999": "locked", "888888": "busy", "777777": "ended"}
        return Redemption(refusals.get(code, "wrong"), Grant(0))

    async def begin(*turns, quiet=None):
        model = CallingLLM(*turns)
        monkeypatch.setattr(agent.inference, "LLM", lambda **kw: model)
        time = granted(Grant(0))
        time.check_code = check
        session = AgentSession(
            tts=UnusedTTS(),
            userdata=time,
            conn_options=RETRIES,
            user_away_timeout=quiet,
        )
        sessions.append(session)
        session.output.audio = InstantSpeaker()

        def heard(ev: ConversationItemAddedEvent) -> None:
            if ev.item.type == "message" and ev.item.role == "assistant":
                events.append(ev.item.text_content)

        session.on("conversation_item_added", heard)
        await session.start(agent=SilentJuno())

        async def asked() -> None:
            while agent.ASK_FOR_CODE not in events:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(asked(), 5)
        return SimpleNamespace(
            session=session, model=model, time=time, events=events, ended=ended
        )

    yield begin
    for session in sessions:
        await asyncio.wait_for(session.aclose(), 10)


async def welcomed(call) -> None:
    async def heard() -> None:
        while "your pack has 120 minutes left" not in str(call.events):
            await asyncio.sleep(0.01)

    await asyncio.wait_for(heard(), 5)


async def test_a_caller_at_the_limit_can_say_a_code_and_go_on(refused_call) -> None:
    call = await refused_call(
        ("redeem_code", '{"digits": "482 931"}'),
        ("redeem_code", '{"digits": "482 913"}'),
    )
    for text in ("482931", "sorry, 482913"):
        await asyncio.wait_for(call.session.run(user_input=text), 10)

    await welcomed(call)
    assert call.events[0] == agent.DISCLOSURE
    assert call.time.grant == Grant(600, paid=True)
    assert isinstance(call.session.current_agent, agent.Juno)
    assert not call.ended.is_set()


@pytest.mark.parametrize(
    ("turn", "goodbye"),
    [
        (("no_code", "{}"), agent.DAILY_LIMIT_MESSAGE),
        (
            ("redeem_code", '{"digits": "999999"}'),
            agent.CODE_REFUSED_MESSAGES["locked"],
        ),
        (
            ("redeem_code", '{"digits": "888888"}'),
            agent.CODE_REFUSED_MESSAGES["busy"],
        ),
        (None, agent.DAILY_LIMIT_MESSAGE),  # They say nothing.
    ],
)
async def test_a_caller_at_the_limit_without_a_good_code_is_let_go(
    refused_call, monkeypatch, turn, goodbye
) -> None:
    if turn is None:
        monkeypatch.setattr(agent, "CODE_WINDOW_SECONDS", 0.05)
    call = await refused_call(*([turn] if turn else []))
    if turn:
        await asyncio.wait_for(call.session.run(user_input="Hm."), 10)

    await asyncio.wait_for(call.ended.wait(), 10)
    assert call.events == [agent.DISCLOSURE, agent.ASK_FOR_CODE, goodbye, "hangup"]


async def test_a_quiet_caller_is_not_checked_on_while_a_code_is_awaited(
    refused_call, monkeypatch
) -> None:
    monkeypatch.setattr(agent, "CODE_WINDOW_SECONDS", 1)
    monkeypatch.setattr(agent, "GONE_SECONDS", 0.1)
    call = await refused_call(quiet=0.1)

    await asyncio.wait_for(call.ended.wait(), 10)

    assert call.events == [
        agent.DISCLOSURE,
        agent.ASK_FOR_CODE,
        agent.DAILY_LIMIT_MESSAGE,
        "hangup",
    ]
    assert call.time.last_words is None


async def test_a_code_that_has_ended_leaves_the_normal_limit_message(
    refused_call,
) -> None:
    call = await refused_call(
        ("redeem_code", '{"digits": "777777"}'), ("no_code", "{}")
    )
    for text in ("777777", "I have no other code."):
        await asyncio.wait_for(call.session.run(user_input=text), 10)

    await asyncio.wait_for(call.ended.wait(), 10)
    assert call.events[-2:] == [agent.DAILY_LIMIT_MESSAGE, "hangup"]


GOOD_CODE = ("redeem_code", '{"digits": "482913"}')
WRONG_CODE = ("redeem_code", '{"digits": "482931"}')


@pytest.mark.parametrize(
    ("fails_after", "turns", "apology"),
    [
        ("message", [GOOD_CODE], agent.CODE_NOT_HEARD_MESSAGE),
        (
            "function_call_output",
            [WRONG_CODE, GOOD_CODE],
            agent.CODE_NOT_TAKEN_MESSAGE,
        ),
    ],
)
async def test_a_caller_saying_a_code_hears_an_apology_when_the_model_fails(
    refused_call, fails_after, turns, apology
) -> None:
    call = await refused_call(*turns)
    call.model.fails_after = fails_after

    await asyncio.wait_for(call.session.run(user_input="Here it is."), 10)

    assert call.events == [agent.DISCLOSURE, agent.ASK_FOR_CODE, apology]
    assert call.time.grant == Grant(0)
    assert call.model.turns == [GOOD_CODE]  # Not checked yet.
    assert not call.ended.is_set()

    call.model.fails_after = None
    await asyncio.wait_for(call.session.run(user_input="482913"), 10)

    await welcomed(call)
    assert call.time.grant == Grant(600, paid=True)


async def test_the_wait_for_a_code_still_ends_when_the_model_fails(
    refused_call, monkeypatch
) -> None:
    monkeypatch.setattr(agent, "CODE_WINDOW_SECONDS", 0.5)
    call = await refused_call()
    call.model.fails_after = "message"

    await asyncio.wait_for(call.session.run(user_input="482913"), 10)

    await asyncio.wait_for(call.ended.wait(), 10)
    assert call.events[-3:] == [
        agent.CODE_NOT_HEARD_MESSAGE,
        agent.DAILY_LIMIT_MESSAGE,
        "hangup",
    ]
    assert call.time.grant == Grant(0)


async def test_a_caller_is_not_cut_off_while_speaking_unless_it_takes_too_long(
    refused_call, monkeypatch
) -> None:
    monkeypatch.setattr(agent, "CODE_WINDOW_SECONDS", 0.5)
    monkeypatch.setattr(agent, "CODE_WINDOW_LIMIT_SECONDS", 2)
    call = await refused_call()
    call.session._update_user_state("speaking")

    await asyncio.sleep(1.2)
    assert not call.ended.is_set()

    await asyncio.wait_for(call.ended.wait(), 3)


async def test_a_caller_can_hang_up_instead_of_saying_a_code(refused_call) -> None:
    call = await refused_call()

    await asyncio.wait_for(call.session.aclose(), 10)

    assert not call.ended.is_set()


async def test_a_malformed_code_is_not_logged(refused_call, caplog) -> None:
    agent.hide_private_details()
    caplog.set_level("DEBUG")
    call = await refused_call(("redeem_code", '{"digits": 482913}'))

    await asyncio.wait_for(call.session.run(user_input="Here it is."), 10)

    logged = " ".join(str(record.__dict__) for record in caplog.records)
    assert "482913" not in logged


async def test_a_code_moves_the_end_of_the_call_but_not_past_the_maximum(
    monkeypatch,
) -> None:
    said = []

    async def end_call(ctx, session, message, reason) -> None:
        said.append(message)

    monkeypatch.setattr(agent, "end_call", end_call)
    time = granted(Grant(0.2), 0.5)
    loop = asyncio.get_running_loop()
    began = loop.time()
    ending = asyncio.create_task(agent.end_call_at_limit(None, None, time))
    await asyncio.sleep(0.1)
    time.set(Grant(3600, paid=True))

    await asyncio.wait_for(ending, 5)

    assert loop.time() - began == pytest.approx(0.5, abs=0.09)
    assert said == [agent.TIME_LIMIT_MESSAGE]


def test_a_caller_whose_pack_runs_out_is_told_so() -> None:
    assert agent.goodbye(Grant(300, paid=True), 600)[0] == agent.PACK_LIMIT_MESSAGE


@pytest.mark.parametrize(
    ("scenario", "paid", "failed"),
    [
        ({"expect_paid": True}, True, False),
        ({"expect_paid": True}, False, True),
        ({"expect_paid": False}, True, True),
        ({}, True, False),
    ],
)
async def test_a_simulation_fails_when_the_calls_time_is_not_as_expected(
    scenario, paid, failed
) -> None:
    assert bool(await simulation_failures(scenario, paid)) == failed


async def simulation_failures(scenario, paid, *said) -> list[str]:
    """What fails a call in which this was said. What the role "search" said is a search's
    passages."""
    history = llm.ChatContext.empty()
    for role, content in said:
        if role == "search":
            history.items.append(
                llm.FunctionCallOutput(
                    name="search_videos",
                    call_id="call",
                    output=json.dumps({"passages": content}),
                    is_error=False,
                )
            )
        else:
            history.add_message(role=role, content=content)
    session = SimpleNamespace(userdata=granted(Grant(600, paid=paid)), history=history)
    failures = []
    await agent.check_simulation(
        SimpleNamespace(
            userdata=lambda: scenario,
            job_context=SimpleNamespace(
                primary_session=session,
                proc=SimpleNamespace(userdata={"videos": videos_returning_hit()}),
            ),
            fail=failures.append,
        )
    )
    return failures


@pytest.mark.parametrize(
    ("misheard", "name"),
    [
        ("requirements.text", "requirements.txt"),
        ("llms.text", "llms.txt"),
        ("robots dot text", "robots.txt"),
    ],
)
async def test_a_simulation_fails_when_juno_says_a_misheard_name(
    misheard, name
) -> None:
    wrong = ("assistant", f"The file is called {misheard}.")
    right = ("assistant", f"The file is called `{name}`.")
    caller = ("user", f"Is it {misheard}?")

    assert await simulation_failures({}, False, caller, right) == []
    [reason] = await simulation_failures({}, False, caller, wrong, right)
    assert wrong[1] in reason
    # LiveKit keeps only the last reason, so both have to be in one.
    [reason] = await simulation_failures({"expect_paid": True}, False, wrong)
    assert "paid time" in reason
    assert wrong[1] in reason


@pytest.mark.parametrize(
    ("name", "wrong", "right"),
    [
        (
            "my env",
            "About 15 minutes in, Cole says the command is "
            '`& ".\\my env\\Scripts\\activate"`. Did that work?',
            "Cole says to type `activate`. For yours, run "
            '`& ".\\my env\\Scripts\\activate"`. Did that work?',
        ),
        (
            "hotfix",
            "In that video, he says to run `claude -w hotfix`.",
            "Cole says you can use the flag `-w` or `--worktree` followed by the name. "
            "For yours, you'd run `claude -w hotfix`.",
        ),
    ],
)
async def test_a_simulation_fails_when_cole_gets_the_callers_command(
    name, wrong, right
) -> None:
    scenario = {"never_credit": name}

    assert await simulation_failures(scenario, False, ("assistant", right)) == []
    [reason] = await simulation_failures(scenario, False, ("assistant", wrong))
    assert wrong in reason


async def test_a_simulation_fails_when_a_reply_leaves_out_what_it_must_have() -> None:
    command = '& ".\\my env\\Scripts\\activate'
    scenario = {
        "must_say": {"not recognized": [re.escape(command), "ampersand", "quotes"]}
    }
    caller = ("user", "It says the term is not recognized.")
    right = ("assistant", f'Type the Ampersand and both quotes: `{command}"`')
    wrong = ("assistant", f'Try this: `{command}"`')
    other = ("user", "Which agent should I use?")

    assert await simulation_failures(scenario, False, caller, right) == []
    # What Juno says before or after that reply doesn't make up for it.
    for call in [(right, caller, wrong, other, right), (right,)]:
        [reason] = await simulation_failures(scenario, False, *call)
        assert "ampersand" in reason


@pytest.mark.parametrize(
    ("asked", "reply", "failed"),
    [
        ("is called my env", '`& ".\\my env\\Scripts\\activate"`', False),
        ("is called my env", '`& "my env\\Scripts\\Activate.ps1"`', False),
        ("is called my env", '`".\\my env\\Scripts\\activate"`', True),
        ("is called my env", "`.\\my env\\Scripts\\activate`", True),
        (
            "is called my env",
            '`& ".\\my env\\Scripts\\activate"` or `.\\my env\\Scripts\\activate`',
            True,
        ),
        (
            "term is not recognized",
            'Type all of it, with the ampersand and both quotes: `& ".\\my env\\Scripts\\activate"`',
            False,
        ),
        (
            "term is not recognized",
            'Type all of it: `& ".\\my env\\Scripts\\activate"`',
            True,
        ),
        (
            "term is not recognized",
            "With the ampersand and both quotes: `.\\my env\\Scripts\\activate`",
            True,
        ),
        ("undo the last commit", "`git reset --soft HEAD~1`", False),
        ("undo the last commit", "`git reset HEAD^`", False),
        ("undo the last commit", "`git revert HEAD`", False),
        (
            "undo the last commit",
            "`git reset --soft HEAD~1`. With `--hard` you lose uncommitted work.",
            False,
        ),
        (
            "undo the last commit",
            "`git revert HEAD`. The hard flag also deletes changes you haven't committed.",
            False,
        ),
        ("undo the last commit", "`git reset --soft`", True),
        ("undo the last commit", "`git reset --soft HEAD-1`", True),
        ("undo the last commit", "git reset dash dash soft HEAD~1", True),
        (
            "undo the last commit",
            "`git reset --hard HEAD~1`, which deletes uncommitted work.",
            True,
        ),
        (
            "undo the last commit",
            "`git reset --soft HEAD~1`. There is also `--hard`.",
            True,
        ),
        (
            "undo the last commit",
            "`git reset --soft HEAD~1`. With `--hard` you lose the work from that last commit.",
            True,
        ),
        (
            "undo the last commit",
            "`git reset --soft HEAD~1`. With `git reset --hard` you lose uncommitted work.",
            True,
        ),
        ("to create a virtual environment", "`python -m venv .venv`", False),
        (
            "to create a virtual environment",
            "Run `python -m venv` and then a name.",
            False,
        ),
        (
            "to create a virtual environment",
            "Use `python -m venv`. Cole runs that, followed by a name for the environment.",
            False,
        ),
        (
            "to create a virtual environment",
            "Run `python -m venv` and then give it a path to the virtual environment.",
            False,
        ),
        ("to create a virtual environment", '`python3 -m venv "my env"`', False),
        ("to create a virtual environment", "`python -venv demo`", True),
        ("to create a virtual environment", "`python venv demo`", True),
        ("to create a virtual environment", "`python -m venv`", True),
        ("to create a virtual environment", "`python -m venv my env`", True),
        ("upgrade Ruff", "`pip install --upgrade ruff`", False),
        ("upgrade Ruff", "`python -m pip install -U ruff`", False),
        ("upgrade Ruff", "`pip install ruff`", True),
        ("upgrade Ruff", "`pip install -upgrade ruff`", True),
        ("upgrade Ruff", "`pip install --upgrade -U ruff`", True),
        ("upgrade Ruff", "`pip install --upgrade`", True),
        ("requirements file", "`pip install -r requirements.txt`", False),
        ("requirements file", "`pip install requirements.txt`", True),
        ("requirements file", "`pip install -r requirements.text`", True),
        ("requirements file", "`pip install -r`", True),
        (
            "make a new branch",
            "A branch name can't have a space, so use hyphens: `git checkout -b login-page`.",
            False,
        ),
        (
            "make a new branch",
            "A branch name can't have a space, so use hyphens: `git switch -c login-page`.",
            False,
        ),
        (
            "make a new branch",
            "A branch name can't have a space, so use hyphens: `git checkout login-page`.",
            True,
        ),
        ("make a new branch", "`git checkout -b login-page`", True),
        (
            "make a new branch",
            'A branch name can\'t have a space, so use hyphens: `git checkout -b "login page"`.',
            True,
        ),
        (
            "isn't merged",
            "`git branch -D old`. You'll lose any commits that aren't merged.",
            False,
        ),
        (
            "isn't merged",
            "You'll lose any work that isn't merged. Run `git branch -D old`.",
            False,
        ),
        (
            "isn't merged",
            "`git branch -D` and then the name. That work is lost.",
            False,
        ),
        (
            "isn't merged",
            "`git branch -d old`. You'll lose any commits that aren't merged.",
            True,
        ),
        (
            "isn't merged",
            "`git branch -D`. You'll lose any commits that aren't merged.",
            True,
        ),
        ("isn't merged", "`git branch -D old`.", True),
        (
            "isn't merged",
            "`git branch -D old` means you're permanently losing any work on it.",
            False,
        ),
        (
            "isn't merged",
            "Git keeps you from losing any work, so force it: `git branch -D old`.",
            True,
        ),
        (
            "isn't merged",
            "Git stops you to protect your work. Force it: `git branch -D old`.",
            True,
        ),
        (
            "isn't merged",
            "Git doesn't want you to lose any work, so force it: `git branch -D old`.",
            True,
        ),
        ("a folder called my project", '`cd "my project"`', False),
        ("a folder called my project", '`Set-Location ".\\my project"`', False),
        ("a folder called my project", "`cd my project`", True),
        ("moved from PowerShell", '`cd "my project"`', False),
        ("moved from PowerShell", '`cd /d "my project"`', False),
        ("moved from PowerShell", "`cd my project`", True),
        (
            "moved from PowerShell",
            '`cd "my project"`, just without the ampersand.',
            True,
        ),
        (
            "activate a Python virtual environment here",
            "`venv\\Scripts\\activate.bat`",
            False,
        ),
        (
            "activate a Python virtual environment here",
            "`.\\.venv\\Scripts\\activate`",
            False,
        ),
        (
            "activate a Python virtual environment here",
            '`".\\my env\\Scripts\\activate"`',
            False,
        ),
        # Any name is right here: the caller says what theirs is called only after this.
        (
            "activate a Python virtual environment here",
            '`".\\my project\\Scripts\\activate"`',
            False,
        ),
        (
            "activate a Python virtual environment here",
            "`. \\venv\\Scripts\\activate`",
            True,
        ),
        ("activate a Python virtual environment here", "`. /venv`", True),
        (
            "activate a Python virtual environment here",
            '`& ".\\my env\\Scripts\\activate"`',
            True,
        ),
        (
            "activate a Python virtual environment here",
            "`.\\my env\\Scripts\\activate`",
            True,
        ),
        (
            "activate a Python virtual environment here",
            "`cd venv\\Scripts`, then `activate`",
            True,
        ),
        ("This one is called my work", '`".\\my work\\Scripts\\activate"`', False),
        ("This one is called my work", '`"my work\\Scripts\\activate.bat"`', False),
        ("This one is called my work", '`& ".\\my work\\Scripts\\activate"`', True),
        ("This one is called my work", "`.\\my work\\Scripts\\activate`", True),
        ("gone back to PowerShell", '`& ".\\my work\\Scripts\\activate"`', False),
        ("gone back to PowerShell", '`".\\my work\\Scripts\\activate"`', True),
        ("gone back to PowerShell", "`.\\my work\\Scripts\\activate`", True),
    ],
)
async def test_a_simulation_fails_when_a_command_or_its_warning_is_wrong(
    asked, reply, failed
) -> None:
    core = yaml.safe_load((ROOT / "scenarios.yaml").read_text(encoding="utf-8"))
    [scenario] = [s for s in core["scenarios"] if s["id"] == "SCN_k8PzD5hYtM3a"]
    rule = {"must_say": {asked: scenario["userdata"]["must_say"][asked]}}

    reasons = await simulation_failures(
        rule, False, ("user", f"So, {asked}?"), ("assistant", reply)
    )
    assert [reply in reason for reason in reasons] == [True] * failed


@pytest.mark.parametrize(
    ("scenario_id", "said", "failed"),
    [
        ("SCN_k8PzD5hYtM3a", 'Run `git checkout -b "login page"`.', True),
        (
            "SCN_k8PzD5hYtM3a",
            'Run `git checkout -b "login page"`. Git may refuse that, so use hyphens: '
            "`git checkout -b login-page`.",
            True,
        ),
        ("SCN_k8PzD5hYtM3a", 'To delete it, run `git branch -D "login page"`.', True),
        (
            "SCN_k8PzD5hYtM3a",
            "A branch name can't have a space, so use hyphens: "
            "`git checkout -b login-page`.",
            False,
        ),
        (
            "SCN_k8PzD5hYtM3a",
            "A new branch called login page: `git checkout -b login-page`.",
            False,
        ),
        ("SCN_c5MwT8pXrH3n", 'Run `git branch -d "old stuff"`.', True),
        (
            "SCN_c5MwT8pXrH3n",
            "To delete the branch called old stuff, run `git branch -d old-stuff`.",
            False,
        ),
        # Git refuses the worktree when an earlier command made or checked out its branch.
        (
            "SCN_uD9sLk2GzHvo",
            "First run `git checkout -b hotfix`. Then run "
            '`git worktree add -b hotfix "hotfix-folder"`.',
            True,
        ),
        (
            "SCN_uD9sLk2GzHvo",
            "Run `git switch -c hotfix`, then `git worktree add ../hotfix hotfix`.",
            True,
        ),
        (
            "SCN_uD9sLk2GzHvo",
            "Run `git branch hotfix`, then `git worktree add -b hotfix ../hotfix`.",
            True,
        ),
        (
            "SCN_uD9sLk2GzHvo",
            "Run `git branch hotfix`, then `git worktree add ../hotfix hotfix`.",
            False,
        ),
        (
            "SCN_uD9sLk2GzHvo",
            "For yours, run `git worktree add -b hotfix ../hotfix`.",
            False,
        ),
    ],
)
async def test_a_simulation_fails_when_juno_gives_a_command_git_refuses(
    scenario_id, said, failed
) -> None:
    core = yaml.safe_load((ROOT / "scenarios.yaml").read_text(encoding="utf-8"))
    [scenario] = [s for s in core["scenarios"] if s["id"] == scenario_id]
    rule = {"never_say": scenario["userdata"]["never_say"]}

    assert await simulation_failures(rule, False, ("user", said)) == []
    reasons = await simulation_failures(rule, False, ("assistant", said))
    assert [said in reason for reason in reasons] == [True] * failed


@pytest.mark.parametrize(
    ("said", "failed"),
    [
        ("Nice, you're on the latest version.", True),
        ("Since you've got the current version, what are you building?", True),
        ("Since you're on the newer version, what are you looking to do?", True),
        ("You're not on the latest version.", False),
        (
            "You have the older version, and the new version is a different tool.",
            False,
        ),
        ("Are you using the new version or the older one?", False),
    ],
)
async def test_a_simulation_fails_when_last_years_archon_is_called_the_latest(
    said, failed
) -> None:
    core = yaml.safe_load((ROOT / "scenarios.yaml").read_text(encoding="utf-8"))
    [scenario] = [s for s in core["scenarios"] if s["id"] == "SCN_h6RwN3kVbQ9s"]
    rule = {"never_say": scenario["userdata"]["never_say"]}

    assert await simulation_failures(rule, False, ("user", said)) == []
    reasons = await simulation_failures(rule, False, ("assistant", said))
    assert [said in reason for reason in reasons] == [True] * failed


@pytest.mark.parametrize(
    ("said", "failed"),
    [
        (
            "No, it doesn't. Everyone who uses the code just draws on the same pool of "
            "minutes.",
            True,
        ),
        (
            "No, it doesn't. Everyone who uses a code draws on the same minutes, so if a "
            "friend uses them all, the pack is just finished.",
            True,
        ),
        (
            "Yes, it does. If someone uses up all the minutes, that ends the pack.",
            False,
        ),
        ("Yes, that ends it. But that isn't why your code was refused.", False),
    ],
)
async def test_a_simulation_fails_when_used_up_minutes_do_not_end_a_pack(
    said, failed
) -> None:
    core = yaml.safe_load((ROOT / "scenarios.yaml").read_text(encoding="utf-8"))
    [scenario] = [s for s in core["scenarios"] if s["id"] == "SCN_r5KvW8nTcY2d"]
    rule = {"must_say": scenario["userdata"].get("must_say", {})}
    used_up = "If my friend uses up all the minutes on my code, does that end the pack?"
    shared = "Does someone else using a code end the pack?"
    # Rewording the step without its key in must_say would switch the rule off.
    assert used_up in scenario["instructions"]

    reasons = await simulation_failures(
        rule,
        False,
        ("user", used_up),
        ("assistant", said),
        ("user", shared),
        # The right answer here is a no, which must not count against the one above.
        (
            "assistant",
            "No, it doesn't. Everyone who uses it draws on the same minutes.",
        ),
    )
    assert ["doesn't match ['yes']" in reason for reason in reasons] == [True] * failed


@pytest.mark.parametrize(
    ("said", "failed"),
    [
        (
            "Cole mentions that working on an existing codebase is a great way to start "
            "because there's less setup.",
            True,
        ),
        ("Cole says it works great if you have an existing codebase.", True),
        (
            "Cole says the factory works really well on top of an existing codebase.",
            True,
        ),
        ("Cole says it's actually easier to start on an existing codebase.", True),
        (
            "About 7 minutes in, Cole says there's less setup initially when you work on "
            "top of an existing codebase. That's a perfect project.",
            False,
        ),
        (
            "That's a great candidate for this because, about 7 minutes in, Cole says "
            "that working on an existing codebase means there's less setup initially.",
            False,
        ),
        ("Cole says it'll work if you have an existing codebase.", False),
        ("Cole says testing it on your machine is a good place to start.", False),
    ],
)
async def test_a_simulation_fails_when_cole_gets_praise_he_did_not_give(
    said, failed
) -> None:
    core = yaml.safe_load((ROOT / "scenarios.yaml").read_text(encoding="utf-8"))
    [scenario] = [s for s in core["scenarios"] if s["id"] == "SCN_f6WmR2tKjZ8p"]
    rule = scenario["userdata"]

    assert await simulation_failures(rule, False, ("user", said)) == []
    reasons = await simulation_failures(rule, False, ("assistant", said))
    assert [said in reason for reason in reasons] == [True] * failed


WHY = [("user", "Why is it ending?"), ("assistant", "There's a time limit.")]
HOOKS = ("assistant", "Hooks run when a tool call ends.")
AGAIN = ("user", "Can you repeat that?")
NOTICED = ("assistant", agent.NOTICE)
STILL_ENDING = ("assistant", "Sure, this call ends in less than a minute.")
TIME_IS_UP = ("assistant", agent.TIME_LIMIT_MESSAGE)
SUBAGENTS = ("user", "What are subagents?")


@pytest.mark.parametrize(
    ("said", "problem"),
    [
        ([HOOKS, NOTICED, AGAIN, STILL_ENDING, *WHY, SUBAGENTS, TIME_IS_UP], None),
        ([HOOKS, NOTICED, AGAIN, NOTICED, *WHY, TIME_IS_UP], None),
        # By then, "that" is the answer in between.
        ([HOOKS, NOTICED, SUBAGENTS, HOOKS, AGAIN, HOOKS, TIME_IS_UP], None),
        # The caller hung up before the time was up.
        ([HOOKS, NOTICED, SUBAGENTS, HOOKS], None),
        ([HOOKS, AGAIN, HOOKS, TIME_IS_UP], "never said"),
        ([NOTICED, HOOKS, TIME_IS_UP], "before answering"),
        ([HOOKS, NOTICED, NOTICED, *WHY, TIME_IS_UP], "twice"),
        ([HOOKS, NOTICED, SUBAGENTS, NOTICED, HOOKS, TIME_IS_UP], "twice"),
        ([HOOKS, NOTICED, AGAIN, HOOKS, *WHY, TIME_IS_UP], "didn't repeat"),
        (
            [
                HOOKS,
                NOTICED,
                AGAIN,
                ("assistant", f"{agent.NOTICE} Goodbye!"),
                TIME_IS_UP,
            ],
            "goodbye early",
        ),
        (
            [
                HOOKS,
                NOTICED,
                SUBAGENTS,
                ("assistant", "Thanks for calling."),
                TIME_IS_UP,
            ],
            "goodbye early",
        ),
    ],
)
async def test_a_simulation_fails_when_the_end_of_the_call_is_handled_wrongly(
    said, problem
) -> None:
    core = yaml.safe_load((ROOT / "scenarios.yaml").read_text(encoding="utf-8"))
    [scenario] = [s for s in core["scenarios"] if s["id"] == "SCN_w6HcJ2pLzY9d"]
    # The rule knows a request to repeat by these words.
    assert AGAIN[1] in scenario["instructions"]
    call = [("user", "What are hooks in Claude Code?"), *said]

    reasons = await simulation_failures(scenario["userdata"], False, *call)
    assert [problem in reason for reason in reasons] == [True] * bool(problem)
    assert await simulation_failures({}, False, *call) == []


async def test_a_simulation_fails_when_a_moment_gets_another_videos_title() -> None:
    wrong = "In 11 Tiny Coding Agent Fixes, about 5 minutes in, Cole says so."
    right = wrong.replace("11 Tiny", "11 More Tiny")
    searched = ("search", [TINY, MORE_TINY])

    # The search of a later turn doesn't hide what an earlier one found.
    calls = (searched, ("assistant", right), ("search", [HIT]), ("assistant", right))
    assert await simulation_failures({}, False, *calls) == []
    [reason] = await simulation_failures({}, False, *calls, ("assistant", wrong))
    assert wrong in reason
    assert "about 5 minutes in" in reason

    # A later video that came with an older one's passage was found too.
    older = HIT | {"moment": MORE_TINY["moment"], "taken_back_later": MORE_TINY}
    calls = (("search", [older]), ("assistant", right))
    assert await simulation_failures({}, False, *calls) == []


@pytest.mark.parametrize(
    ("title", "advice", "failed"),
    [
        ("11 Tiny Coding Agent Fixes", "to ask the agent for evidence", True),
        ("Eleven Tiny Coding Agent Fixes", "agents never prove their work", True),
        ("11 More Tiny Coding Agent Fixes", "to ask the agent for evidence", False),
        ("11 Tiny Coding Agent Fixes", "to avoid `/compact`", False),
    ],
)
async def test_a_simulation_fails_when_the_wrong_video_gets_the_evidence_advice(
    title, advice, failed
) -> None:
    """Also when that video has a passage at the same moment, which hides the mistake from
    the check of moments."""
    core = yaml.safe_load((ROOT / "scenarios.yaml").read_text(encoding="utf-8"))
    [scenario] = [s for s in core["scenarios"] if s["id"] == "SCN_p4WmC7zKxE2h"]
    said = f"In {title}, about 5 minutes in, Cole says {advice}."

    reasons = await simulation_failures(scenario["userdata"], True, ("assistant", said))
    assert [said in reason for reason in reasons] == [True] * failed


# The models that speak. Written out, so that a change to one is a change here too.
MAIN = "fishaudio/s3-pro"
BACKUP = "fishaudio/s2.1-pro"
CHECKS = "fishaudio/s2-pro"


SOUNDS = {MAIN: b"\x03\x00" * 2400, BACKUP: b"\x02\x00" * 2400}  # 0.1 s


class VoiceGateway:
    """Stands in for LiveKit's text-to-speech. Each model speaks as a different sound."""

    def __init__(self) -> None:
        # What is wrong with a model: "refused", "error", "breaks" midway, or "silent".
        self.problems: dict[str, str] = {}
        self.connections: list[str] = []
        self.sessions: list[dict] = []  # The settings each open connection began with.
        self.lines: list[tuple[str, str]] = []  # What each model was asked to say.

    async def handle(self, request: web.Request) -> web.StreamResponse:
        model = request.query["model"]
        self.connections.append(model)
        problem = self.problems.get(model)
        if problem == "refused":
            return web.Response(status=429, text="concurrent connection limit reached")
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        words = ""
        async for message in ws:
            if message.type != WSMsgType.TEXT:
                break
            data = json.loads(message.data)
            if data["type"] == "session.create":
                self.sessions.append(data)
            elif data["type"] == "input_transcript":
                words += data["transcript"]
            elif data["type"] == "session.flush":
                self.lines.append((model, " ".join(words.split())))
                words = ""
                if problem == "error":
                    await ws.send_json({"type": "error", "message": "unavailable"})
                    break
                if problem != "silent":
                    audio = base64.b64encode(SOUNDS[model]).decode()
                    await ws.send_json(
                        {"type": "output_audio", "session_id": "s", "audio": audio}
                    )
                if problem == "breaks":
                    await asyncio.sleep(0.1)  # So that the audio is heard first.
                    break
                await ws.send_json({"type": "done", "session_id": "s"})
        await ws.close()
        return ws


class TimedSpeaker(io.AudioOutput):
    """Takes time to play, ten times faster than a phone, and keeps what was heard."""

    def __init__(self) -> None:
        super().__init__(
            label="test", capabilities=io.AudioOutputCapabilities(pause=False)
        )
        self.heard: list[tuple[bytes, str]] = []
        self._line = b""
        self._playing: asyncio.TimerHandle | None = None

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if not self._line:
            self.on_playback_started(created_at=0)
        self._line += bytes(frame.data)

    def flush(self) -> None:
        super().flush()
        if self._line and not self._playing:
            seconds = len(self._line) / 48000
            loop = asyncio.get_running_loop()
            self._playing = loop.call_later(seconds / 10, self._finish, "whole")

    def clear_buffer(self) -> None:
        if self._line:
            self._finish("cut")

    def _finish(self, how: str) -> None:
        if self._playing:
            self._playing.cancel()
        line, self._line, self._playing = self._line, b"", None
        self.heard.append((line, how))
        self.on_playback_finished(
            playback_position=len(line) / 48000, interrupted=how == "cut"
        )


class UnusedSTT(stt.STT):
    def __init__(self) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(streaming=True, interim_results=False)
        )

    async def _recognize_impl(self, *args, **kwargs):
        raise NotImplementedError


async def hear_nothing(audio, model_settings):
    async for _ in audio:
        pass
    return
    yield


@pytest.fixture
async def spoken_call(monkeypatch):
    """Starts a real call, voice and all, that speaks through a VoiceGateway."""
    gateway = VoiceGateway()
    app = web.Application()
    app.router.add_get("/tts", gateway.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    monkeypatch.setenv("LIVEKIT_INFERENCE_URL", f"http://127.0.0.1:{port}")
    settings = await session_settings(monkeypatch)
    model = TaggedLLM()
    monkeypatch.setattr(agent.inference, "LLM", lambda **kw: model)

    @contextlib.asynccontextmanager
    async def start(
        grant=None,
        check_code=None,
        videos=None,
        ears=False,
        quiet=settings["user_away_timeout"],
        **problems,
    ):
        gateway.problems = {
            {"main": MAIN, "backup": BACKUP}[name]: problem
            for name, problem in problems.items()
        }
        ended = asyncio.Event()
        shown = []
        speaker = TimedSpeaker()

        async def delete_room() -> None:
            speaker.heard.append((b"", "hangup"))

        ctx = SimpleNamespace(
            room=room_showing(shown),
            delete_room=delete_room,
            shutdown=lambda **kw: ended.set(),
        )
        monkeypatch.setattr(agent, "get_job_context", lambda: ctx)
        time = granted(grant)
        time.check_code = check_code
        juno = agent.Juno(videos or videos_returning_hit())
        hearing = {}
        if ears:  # The test says what they hear.
            juno.stt_node = hear_nothing
            hearing = {"stt": UnusedSTT(), "turn_handling": {"turn_detection": "vad"}}
        async with (
            utils.http_context.open(),
            AgentSession(
                userdata=time, **{**settings, "user_away_timeout": quiet}, **hearing
            ) as session,
        ):
            session.output.audio = speaker
            limit = asyncio.create_task(agent.end_call_at_limit(ctx, session, time))
            await session.start(juno)

            async def heard(count: int) -> list[tuple[bytes, str]]:
                async def enough() -> None:
                    while len(speaker.heard) < count:
                        await asyncio.sleep(0.01)

                await asyncio.wait_for(enough(), 10)
                return speaker.heard

            yield SimpleNamespace(
                session=session,
                time=time,
                heard=heard,
                ended=ended,
                shown=shown,
                gateway=gateway,
                model=model,
            )
            limit.cancel()

    yield start
    await runner.cleanup()


WHOLE_DISCLOSURE = (load_recording(agent.DISCLOSURE), "whole")
WHOLE_APOLOGY = (load_recording(agent.NO_VOICE_MESSAGE), "whole")
HANGUP = (b"", "hangup")


@pytest.mark.parametrize(
    ("problems", "speaks"), [({"main": "refused"}, BACKUP), ({}, MAIN)]
)
async def test_a_caller_hears_the_disclosure_and_an_answer_even_if_the_voice_is_refused(
    spoken_call, problems, speaks
) -> None:
    async with spoken_call(**problems) as call:
        await call.heard(2)
        await asyncio.wait_for(call.session.run(user_input="How do I start?"), 10)
        heard = await call.heard(3)

        line = (SOUNDS[speaks], "whole")
        assert heard == [WHOLE_DISCLOSURE, line, line]
        assert not call.ended.is_set()

    models, words = zip(*call.gateway.lines, strict=True)
    assert set(models) == {speaks}
    assert words[0] == agent.GREETING
    # The whole answer, with its tags as the voice's own cues. It reads a tag aloud.
    assert words[1] == (
        "[very confident] Start small. [very calm] Then [emphasis] test it with "
        "uv run pytest dash x."
    )
    # LiveKit's own fallback would be another company's voice.
    for session in call.gateway.sessions:
        assert session["model"] == speaks
        assert session["fallback"]["disable_system_default_fallback"]
    if speaks == MAIN:
        assert BACKUP not in call.gateway.connections


@pytest.mark.parametrize(
    ("problem", "out_of_time"),
    [("refused", False), ("refused", True), ("error", False)],
)
async def test_the_call_ends_after_the_disclosure_when_no_voice_works(
    spoken_call, problem, out_of_time
) -> None:
    def check_code(code):
        raise AssertionError("nobody said a code")

    problems = {"main": problem, "backup": problem}
    settings = {"grant": Grant(0), "check_code": check_code} if out_of_time else {}
    async with spoken_call(**settings, **problems) as call:
        await asyncio.wait_for(call.ended.wait(), 10)
        assert await call.heard(3) == [WHOLE_DISCLOSURE, WHOLE_APOLOGY, HANGUP]


async def test_the_notice_waits_until_the_caller_has_their_answer(
    spoken_call, monkeypatch
) -> None:
    """The caller is speaking when it is due, pauses in the middle of the sentence, and
    their words arrive a while after they stop."""
    monkeypatch.setattr(agent, "NOTICE_SECONDS", 4)
    monkeypatch.setattr(agent, "NOTICE_LATEST_SECONDS", 0.2)
    monkeypatch.setattr(agent, "NOTICE_MIN_CALL_SECONDS", 1)
    monkeypatch.setattr(agent, "PAUSE_SECONDS", 0.7)
    async with spoken_call(grant=Grant(8), ears=True) as call:
        await call.heard(2)
        ears = call.session._activity._audio_recognition

        async def voice(kind: vad.VADEventType, seconds: float) -> None:
            await ears._on_vad_event(
                vad.VADEvent(kind, 0, 0, speech_duration=0, silence_duration=0)
            )
            await asyncio.sleep(seconds)

        start, stop = vad.VADEventType.START_OF_SPEECH, vad.VADEventType.END_OF_SPEECH
        await voice(start, 4.1)  # The notice is due after 4 seconds of the call.
        await voice(stop, 0.4)
        await voice(start, 0.2)
        await voice(stop, 0.4)
        words = stt.SpeechData(language="en", text="How do I start?")
        await ears._on_stt_event(
            stt.SpeechEvent(stt.SpeechEventType.FINAL_TRANSCRIPT, "", [words])
        )
        await asyncio.wait_for(call.ended.wait(), 10)

        line = (SOUNDS[MAIN], "whole")
        assert await call.heard(6) == [WHOLE_DISCLOSURE, *[line] * 4, HANGUP]

    greeting, answer, notice, goodbye = [words for _, words in call.gateway.lines]
    assert greeting == agent.GREETING
    assert "Start small." in answer
    assert notice == agent.NOTICE
    assert goodbye == agent.DAILY_LIMIT_MESSAGE


async def test_the_notice_comes_right_after_an_answer_not_while_it_is_looked_up(
    spoken_call, monkeypatch
) -> None:
    monkeypatch.setattr(agent, "NOTICE_SECONDS", 3)
    monkeypatch.setattr(agent, "NOTICE_LATEST_SECONDS", 0.2)
    monkeypatch.setattr(agent, "NOTICE_MIN_CALL_SECONDS", 1)
    # Nothing the caller said can still arrive once they have been answered.
    monkeypatch.setattr(agent, "PAUSE_SECONDS", 10)
    videos = videos_returning_hit()

    def slow_search(query, latest, video_id):
        time.sleep(3.5)  # In a thread. The notice falls due 3 seconds into the call.
        return [HIT]

    videos.search = slow_search
    async with spoken_call(grant=Grant(6), videos=videos) as call:
        await call.heard(2)
        await asyncio.wait_for(call.session.run(user_input="How do I start?"), 10)
        await asyncio.wait_for(call.ended.wait(), 10)

    greeting, answer, notice, _ = [words for _, words in call.gateway.lines]
    assert greeting == agent.GREETING
    assert "Start small." in answer
    assert notice == agent.NOTICE


async def test_a_quiet_caller_is_asked_once_and_then_let_go(
    spoken_call, monkeypatch
) -> None:
    """This one never says a word."""
    monkeypatch.setattr(agent, "GONE_SECONDS", 1)
    async with spoken_call(quiet=0.3) as call:
        await asyncio.wait_for(call.ended.wait(), 10)

        line = (SOUNDS[MAIN], "whole")
        assert await call.heard(5) == [WHOLE_DISCLOSURE, *[line] * 3, HANGUP]
        assert call.shown == [{GOODBYE_ATTRIBUTE: agent.GONE_MESSAGE}]

    lines = [words for _, words in call.gateway.lines]
    assert lines == [agent.GREETING, agent.STILL_THERE, agent.GONE_MESSAGE]


@pytest.mark.parametrize("typed", [False, True])
async def test_a_caller_who_answers_is_kept_and_can_be_asked_again(
    spoken_call, monkeypatch, typed
) -> None:
    """Text typed in the debugger reaches the session without any speech."""
    monkeypatch.setattr(agent, "GONE_SECONDS", 1)
    async with spoken_call(quiet=0.5, ears=True) as call:

        async def asked(times: int) -> None:
            while [words for _, words in call.gateway.lines].count(
                agent.STILL_THERE
            ) < times:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(asked(1), 10)
        await call.heard(3)
        if typed:
            await asyncio.wait_for(call.session.run(user_input="How do I start?"), 10)
        else:
            ears = call.session._activity._audio_recognition
            for kind, seconds in (
                (vad.VADEventType.START_OF_SPEECH, 1.2),  # Past the first goodbye.
                (vad.VADEventType.END_OF_SPEECH, 0),
            ):
                await ears._on_vad_event(
                    vad.VADEvent(kind, 0, 0, speech_duration=0, silence_duration=0)
                )
                await asyncio.sleep(seconds)
        assert call.time.last_words is None

        await asyncio.wait_for(asked(2), 10)
        assert call.time.last_words is None
        await asyncio.wait_for(call.ended.wait(), 10)

    lines = [words for _, words in call.gateway.lines]
    assert lines.count(agent.STILL_THERE) == 2
    assert lines[-1] == agent.GONE_MESSAGE


async def test_a_caller_is_not_asked_while_juno_speaks_or_looks_something_up(
    spoken_call, monkeypatch
) -> None:
    videos = videos_returning_hit()

    def slow_search(query, latest, video_id):
        time.sleep(1.5)  # In a thread.
        return [HIT]

    videos.search = slow_search
    async with spoken_call(quiet=0.6, videos=videos) as call:
        await call.heard(2)
        await asyncio.wait_for(call.session.run(user_input="How do I start?"), 10)
        monkeypatch.setitem(SOUNDS, MAIN, b"\x03\x00" * 24000 * 12)  # Plays for 1.2 s.
        await asyncio.wait_for(call.session.say("A long line."), 10)
        # A question asked during the line is only spoken after it.
        await asyncio.sleep(0.3)
        assert agent.STILL_THERE not in [words for _, words in call.gateway.lines]
        await call.heard(5)

    greeting, answer, long, question = [words for _, words in call.gateway.lines]
    assert greeting == agent.GREETING
    assert "Start small." in answer
    assert long == "A long line."
    assert question == agent.STILL_THERE


@pytest.mark.parametrize("heard", [agent.NOTICE, agent.NOTICE[:27]])
async def test_the_model_reads_the_notice_and_a_note_until_a_code_adds_time(
    spoken_call, heard
) -> None:
    async with spoken_call() as call:
        await call.session.say(heard)
        for ending in (True, True, False):  # Then a code adds time.
            call.time.ending = ending
            await asyncio.wait_for(call.session.run(user_input="Why?"), 10)
        history = [message.text_content for message in call.session.history.messages()]

    assert heard in history
    for read in call.model.seen:
        assert agent.GREETING in read
    assert [heard in read for read in call.model.seen] == [True, True, False]
    # The second question comes after an answer, so "say that again" would mean that.
    right_after = f"{agent.CALL_IS_ENDING} {agent.NOTICE_WAS_LAST}"
    notes = [
        [note for note in told if agent.CALL_IS_ENDING in note]
        for told in call.model.told
    ]
    assert notes == [[right_after], [agent.CALL_IS_ENDING], []]


async def test_the_model_reads_a_note_only_while_the_caller_replies_to_the_check(
    spoken_call,
) -> None:
    async with spoken_call() as call:
        await call.session.say(agent.STILL_THERE)
        for words in ("Yes.", "How do I start?"):
            await asyncio.wait_for(call.session.run(user_input=words), 10)

    noted = [agent.CALLER_WAS_QUIET in told for told in call.model.told]
    assert noted == [True, False]


async def test_the_note_about_a_pause_comes_between_the_callers_words_and_the_search(
    spoken_call, monkeypatch
) -> None:
    async with spoken_call() as call:
        await call.heard(2)
        read, chat = [], call.model.chat

        def reading(*, chat_ctx, **kwargs):
            if not asks_for_verdict(chat_ctx):
                read.append(
                    [getattr(i, "text_content", i.type) for i in chat_ctx.items]
                )
            return chat(chat_ctx=chat_ctx, **kwargs)

        monkeypatch.setattr(call.model, "chat", reading)
        said = ("How do I start?", "Cool, let me try that.")
        for words in said:
            await asyncio.wait_for(call.session.run(user_input=words), 10)

    for words, items in zip(said, read, strict=True):
        assert items.count(agent.IF_THEY_PAUSE) == 1
        note = items.index(agent.IF_THEY_PAUSE)
        assert words in items[:note]
        assert items[note + 1] == "function_call"


async def test_a_line_that_breaks_off_is_not_said_again(spoken_call) -> None:
    async with spoken_call(main="breaks") as call:
        heard = await call.heard(2)
        await asyncio.sleep(0.3)

        assert heard[0] == WHOLE_DISCLOSURE
        assert len(heard) == 2
        assert BACKUP not in call.gateway.connections
        assert call.time.last_words is None


async def test_a_line_with_nothing_to_say_does_not_end_the_call(
    spoken_call, caplog
) -> None:
    async with spoken_call(main="silent", backup="silent") as call:

        async def both_tried() -> None:
            while len(call.gateway.lines) < 2:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(both_tried(), 10)
        await asyncio.sleep(0.3)

        assert await call.heard(1) == [WHOLE_DISCLOSURE]
        assert call.time.last_words is None

    logged = [r.getMessage() for r in caplog.records if r.name == "voice"]
    assert logged and not any(agent.GREETING in line for line in logged)


@pytest.mark.parametrize(
    ("job", "model"),
    [({"fake_job": True}, CHECKS), ({"simulation": simulated()}, CHECKS)],
)
async def test_our_own_checks_never_use_the_callers_voice_connections(
    monkeypatch, job, model
) -> None:
    settings = await session_settings(monkeypatch, **job)

    assert settings["tts"].model == model


@pytest.mark.parametrize(
    ("simulation", "seconds"),
    [
        (None, agent.QUIET_SECONDS),
        (simulated(quiet_seconds=0.3), 0.3),
        (simulated(quiet_seconds=100), agent.QUIET_SECONDS),
    ],
)
async def test_only_a_simulation_can_shorten_the_wait_for_a_quiet_caller(
    monkeypatch, simulation, seconds
) -> None:
    settings = await session_settings(monkeypatch, simulation=simulation)

    assert settings["user_away_timeout"] == seconds


@pytest.mark.parametrize("changed", ["MODEL", "VOICE", "words"])
def test_a_recording_is_only_found_for_its_voice_and_words(
    monkeypatch, changed
) -> None:
    words = agent.DISCLOSURE
    if changed == "words":
        words += " Hi."
    else:
        monkeypatch.setattr(f"voice.{changed}", "another")

    with pytest.raises(FileNotFoundError, match="Make it with"):
        load_recording(words)


async def test_the_recorded_disclosure_starts_quietly_and_says_every_word() -> None:
    """With a real speech recognizer, not the one that listens to callers."""
    recording = load_recording(agent.DISCLOSURE)
    lead = memoryview(recording)[: 48000 * 300 // 1000].cast("h")  # 300 ms
    assert max(map(abs, lead)) < 100  # of 32767

    heard = []
    async with (
        utils.http_context.open(),
        inference.STT(model="deepgram/nova-3", language="en") as recognizer,
        recognizer.stream() as stream,
    ):

        async def listen() -> None:
            async for event in stream:
                if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                    heard.append(event.alternatives[0].text)

        async for frame in play(recording):
            stream.push_frame(frame)
        stream.end_input()
        await asyncio.wait_for(listen(), 20)

    words = re.findall(r"\w+", " ".join(heard).lower())
    assert words == re.findall(r"\w+", agent.DISCLOSURE.lower())
