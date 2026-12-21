from types import SimpleNamespace

import pytest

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
