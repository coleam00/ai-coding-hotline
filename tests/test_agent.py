import asyncio
from types import SimpleNamespace

import pytest
from livekit import rtc
from livekit.agents import AgentSession, ConversationItemAddedEvent, llm
from livekit.agents.voice import io

import agent


@pytest.mark.asyncio
async def test_call_opens_with_the_exact_disclosure(monkeypatch) -> None:
    said = []
    session = SimpleNamespace(say=lambda text, **kw: said.append((text, kw)))
    monkeypatch.setattr(agent.Juno, "session", session)

    await agent.Juno().on_enter()

    assert said[0] == (
        "This call is recorded and handled by an AI.",
        {"allow_interruptions": False},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("speech_fails", [False, True])
async def test_call_is_ended_at_the_limit(monkeypatch, speech_fails) -> None:
    events = []

    class Speech:
        async def wait_for_playout(self) -> None:
            events.append("goodbye")

    def say(*args, **kwargs):
        if speech_fails:
            raise RuntimeError("session closed")
        return Speech()

    async def delete_room() -> None:
        events.append("hangup")

    monkeypatch.setattr(agent, "MAX_CALL_SECONDS", 0)
    session = SimpleNamespace(interrupt=lambda **kw: None, say=say)
    ctx = SimpleNamespace(
        delete_room=delete_room, shutdown=lambda **kw: events.append("shutdown")
    )

    await agent.end_call_at_limit(ctx, session)

    expected = ["hangup", "shutdown"]
    assert events == (expected if speech_fails else ["goodbye", *expected])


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

    juno = QuietJuno()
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
    monkeypatch.setattr(agent, "record_call", lambda ctx, _: recorded.append(ctx))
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
    assert recorded_at_start == [ctx]
