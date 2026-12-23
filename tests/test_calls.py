import asyncio
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from livekit import rtc

from hotline import record
from hotline.calls import record_call

NUMBER = "+12025550100"
JOINED = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)


class FakeCall:
    """The parts of the SDK's job, room and session that record_call hooks into."""

    def __init__(self, *, fake_job=False, simulation=None) -> None:
        self.hooks = {}
        self.room = SimpleNamespace(on=self.hooks.__setitem__)
        self.on = self.hooks.__setitem__
        self.is_fake_job = lambda: fake_job
        self.simulation_context = lambda: simulation

    def add_participant_entrypoint(self, callback) -> None:
        self.hooks["joined"] = callback

    def add_shutdown_callback(self, callback) -> None:
        self.hooks["shutdown"] = callback

    async def caller_joins(self, number=NUMBER) -> None:
        self.caller = SimpleNamespace(
            kind=rtc.ParticipantKind.PARTICIPANT_KIND_SIP,
            identity=f"sip_{number}",
            attributes={"sip.phoneNumber": number},
            joined_at=JOINED,
        )
        await self.hooks["joined"](self, self.caller)

    def agent_speaks(self, after_seconds: float) -> None:
        at = (JOINED + timedelta(seconds=after_seconds)).timestamp()
        self.hooks["agent_state_changed"](
            SimpleNamespace(new_state="speaking", created_at=at)
        )

    async def ends(self) -> None:
        self.hooks["participant_disconnected"](self.caller)
        await self.hooks["shutdown"]()


@pytest.fixture
def salt(monkeypatch):
    monkeypatch.setenv("CALLER_HASH_SALT", "salt")


def start(**kwargs) -> FakeCall:
    call = FakeCall(**kwargs)
    record_call(call, call)
    return call


@pytest.mark.parametrize("audio_first", [False, True])
async def test_a_call_is_recorded_without_the_number(db, salt, audio_first) -> None:
    call = start()
    if audio_first:
        call.agent_speaks(1.25)
        await call.caller_joins()
    else:
        await call.caller_joins()
        call.agent_speaks(1.25)
    call.agent_speaks(30)  # Later speech doesn't change the time to first audio.
    await call.ends()

    rows = db.execute(
        "select channel, started_at, first_audio_ms, ended_at > started_at from calls"
    ).fetchall()
    assert rows == [("phone", JOINED, 1250, True)]
    stored = db.execute(
        "select calls::text || callers::text from calls join callers "
        "on callers.id = caller_id"
    ).fetchone()[0]
    assert "2025550100" not in stored


async def test_two_calls_from_one_number_are_one_repeat_caller(db, salt) -> None:
    for number in (NUMBER, NUMBER, "+12025550101"):
        call = start()
        await call.caller_joins(number)
        call.agent_speaks(1)
        await call.ends()

    numbers = record.read_metrics(JOINED)
    assert (numbers["calls"], numbers["distinct_callers"]) == (3, 2)
    assert (numbers["repeat_callers"], numbers["repeat_rate"]) == (1, 0.5)


async def test_a_caller_who_leaves_before_any_audio_is_recorded(db, salt) -> None:
    call = start()
    await call.caller_joins()
    await call.ends()

    assert db.execute("select first_audio_ms from calls").fetchall() == [(None,)]


async def test_nothing_is_saved_before_the_first_words(monkeypatch, salt) -> None:
    monkeypatch.setenv("DATABASE_URL", "unused")
    saves = []
    monkeypatch.setattr(record, "save_call", saves.append)

    call = start()
    await call.caller_joins()
    await asyncio.sleep(0.05)
    assert saves == []

    call.agent_speaks(1)
    await asyncio.sleep(0.05)
    assert len(saves) == 1


async def test_an_unreachable_record_is_only_logged(monkeypatch, salt, caplog) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@127.0.0.1:1/db")

    call = start()
    await call.caller_joins()
    call.agent_speaks(1)
    await call.ends()

    assert "could not record the call: " in caplog.text
    assert "hunter2" not in caplog.text
    assert NUMBER not in caplog.text


@pytest.mark.parametrize("missing", ["DATABASE_URL", "CALLER_HASH_SALT"])
def test_recording_is_off_without_its_settings(monkeypatch, caplog, missing) -> None:
    monkeypatch.setenv("DATABASE_URL", "secret-url")
    monkeypatch.setenv("CALLER_HASH_SALT", "secret-salt")
    monkeypatch.delenv(missing)

    assert start().hooks == {}

    assert f"{missing} not set" in caplog.text
    assert "secret-" not in caplog.text


@pytest.mark.parametrize("test_call", [{"fake_job": True}, {"simulation": object()}])
def test_simulations_and_local_runs_are_not_recorded(
    monkeypatch, salt, test_call
) -> None:
    monkeypatch.setenv("DATABASE_URL", "unused")

    assert start(**test_call).hooks == {}


def test_a_failure_to_start_recording_does_not_break_the_call(
    monkeypatch, salt, caplog
) -> None:
    monkeypatch.setenv("DATABASE_URL", "unused")

    with caplog.at_level(logging.WARNING):
        record_call(SimpleNamespace(), SimpleNamespace())

    assert "could not start recording the call" in caplog.text
