import asyncio
from types import SimpleNamespace

import pytest
from livekit import rtc
from livekit.agents import AgentSession, ConversationItemAddedEvent, llm, tts
from livekit.agents.voice import io

import agent
from hotline import GOODBYE_ATTRIBUTE
from hotline.allowance import Grant


def granted(seconds=agent.MAX_CALL_SECONDS, **kwargs) -> asyncio.Future[Grant]:
    grant = asyncio.get_running_loop().create_future()
    grant.set_result(Grant(seconds, **kwargs))
    return grant


async def test_the_exact_disclosure_is_said_before_the_limit_is_known(
    monkeypatch,
) -> None:
    said = []
    session = SimpleNamespace(say=lambda text, **kw: said.append((text, kw)))
    monkeypatch.setattr(agent.Juno, "session", session)
    grant = asyncio.get_running_loop().create_future()

    entering = asyncio.create_task(agent.Juno(grant).on_enter())
    await asyncio.sleep(0.01)
    disclosure = (
        "This call is recorded and handled by an AI.",
        {"allow_interruptions": False},
    )
    assert said == [disclosure]

    grant.set_result(Grant(60))
    await entering
    assert said == [disclosure, (agent.GREETING, {})]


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
async def test_call_is_ended_at_the_limit(monkeypatch, ceiling, grant, goodbye) -> None:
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

    monkeypatch.setattr(agent, "MAX_CALL_SECONDS", ceiling)
    session = SimpleNamespace(interrupt=lambda **kw: None, say=say)
    shown = []
    ctx = SimpleNamespace(
        room=room_showing(shown),
        delete_room=delete_room,
        shutdown=lambda **kw: events.append("shutdown"),
    )
    pending = asyncio.get_running_loop().create_future()
    if grant is not None:
        pending.set_result(grant)

    ending = asyncio.create_task(agent.end_call_at_limit(ctx, session, pending))
    await asyncio.sleep(0.01)
    assert events == []
    await asyncio.wait_for(ending, 5)

    expected = ["hangup", "shutdown"]
    assert events == ([goodbye, *expected] if goodbye else expected)
    assert shown == [{GOODBYE_ATTRIBUTE: goodbye or agent.TIME_LIMIT_MESSAGE}]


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

    monkeypatch.setattr(agent, "SHOW_GOODBYE_TIMEOUT_SECONDS", 0.05)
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


TAGGED_REPLY = (
    '<expr type="expression" label="confident"/> Start small. '
    '<expr type="expression" label="calm"/> Then '
    '<expr type="prosody" label="emphasis">test</expr> it.'
)
CLEAN_REPLY = "Start small. Then test it."


class TaggedLLM(llm.LLM):
    """Streams TAGGED_REPLY in small chunks and records the replies it is shown."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list[list[str]] = []

    def chat(self, *, chat_ctx, tools=None, conn_options=None, **kwargs):
        self.seen.append(
            [m.raw_text_content for m in chat_ctx.messages() if m.role == "assistant"]
        )
        return TaggedStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class TaggedStream(llm.LLMStream):
    async def _run(self) -> None:
        for i in range(0, len(TAGGED_REPLY), 7):
            delta = llm.ChoiceDelta(role="assistant", content=TAGGED_REPLY[i : i + 7])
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
    monkeypatch,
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

    juno = QuietJuno(granted())
    sent_to_console = []

    def console(ev: ConversationItemAddedEvent) -> None:
        if ev.item.type == "message" and ev.item.role == "assistant":
            sent_to_console.append(list(ev.item.content))

    async with AgentSession(expressive=True) as session:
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
    assert [ev.item.content for result in results for ev in result.events] == [
        [CLEAN_REPLY]
    ] * 2
    assert sent_to_console == [[CLEAN_REPLY]] * 2
    assert [text.strip() for text in spoken] == [TAGGED_REPLY] * 2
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

    shown = []
    ctx = SimpleNamespace(
        room=room_showing(shown),
        delete_room=delete_room,
        shutdown=lambda **kw: ended.set(),
    )
    monkeypatch.setattr(agent, "get_job_context", lambda: ctx)

    def heard(ev: ConversationItemAddedEvent) -> None:
        if ev.item.type == "message":
            events.append((ev.item.text_content, ev.item.interrupted))

    pending = asyncio.get_running_loop().create_future()
    async with AgentSession(tts=UnusedTTS()) as session:
        session.output.audio = InstantSpeaker()
        session.on("conversation_item_added", heard)
        await session.start(agent=SilentJuno(pending))
        pending.set_result(grant)
        await asyncio.wait_for(ended.wait(), timeout=10)

    assert events == [(agent.DISCLOSURE, False), (goodbye, False), "hangup"]
    assert shown == [{GOODBYE_ATTRIBUTE: goodbye}]
    assert model.seen == []


async def test_a_session_nobody_joined_can_close(monkeypatch) -> None:
    monkeypatch.setattr(agent.inference, "LLM", lambda **kw: TaggedLLM())
    session = AgentSession(tts=UnusedTTS())
    session.output.audio = InstantSpeaker()
    await session.start(agent=SilentJuno(asyncio.get_running_loop().create_future()))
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

    agent.Juno(granted()).clean_history(ConversationItemAddedEvent(item=message))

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
        job=SimpleNamespace(room=SimpleNamespace(sid="RM_test")),
        add_shutdown_callback=on_shutdown.append,
        connect=connect,
    )

    await agent.hotline(ctx)
    for callback in on_shutdown:  # stops the call-limit timer
        await callback()

    assert stored == [[CLEAN_REPLY]]
    assert recorded_at_start == [(ctx, 600)]
