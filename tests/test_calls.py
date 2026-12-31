import asyncio
import json
import logging
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from livekit import rtc
from livekit.agents import llm

from hotline import FREE_SECONDS_ATTRIBUTE, SOURCES_ATTRIBUTE, calls, purchases, record
from hotline.allowance import Grant
from hotline.callers import BROWSER_ID_ATTRIBUTE, identify
from hotline.calls import record_call

NUMBER = "+12025550100"
MAX = 600
SIP = rtc.ParticipantKind.PARTICIPANT_KIND_SIP
BROWSER_ID = "7d9f1b5e-6f0b-4a39-9a56-0c1a4b1f2d11"
JOINED = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)


class FakeCall:
    """The parts of the SDK's job, room and session that record_call hooks into."""

    def __init__(self, *, fake_job=False, simulation=None) -> None:
        self.hooks = {}
        self.on = self.hooks.__setitem__
        self.is_fake_job = lambda: fake_job
        self.simulation_context = lambda: simulation
        self.shown = []  # What the caller's page was sent.
        self.attributes = {}  # What it has now.
        self.room = SimpleNamespace(local_participant=self)

    async def set_attributes(self, attributes: dict) -> None:
        self.shown.append(attributes)
        self.attributes.update(attributes)

    def add_participant_entrypoint(self, callback) -> None:
        self.hooks["joined"] = callback

    def add_shutdown_callback(self, callback) -> None:
        self.hooks["shutdown"] = callback

    async def caller_joins(self, number=NUMBER) -> None:
        caller = SimpleNamespace(
            kind=SIP,
            identity=f"sip_{number}",
            attributes={"sip.phoneNumber": number},
            joined_at=JOINED,
        )
        await self.hooks["joined"](self, caller)

    async def visitor_joins(self, browser_id: str) -> None:
        visitor = SimpleNamespace(
            kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD,
            attributes={BROWSER_ID_ATTRIBUTE: browser_id},
            joined_at=JOINED,
        )
        await self.hooks["joined"](self, visitor)

    def agent_speaks(self, after_seconds: float) -> None:
        at = (JOINED + timedelta(seconds=after_seconds)).timestamp()
        self.hooks["agent_state_changed"](
            SimpleNamespace(new_state="speaking", created_at=at)
        )

    def looks_up(self, output: str) -> None:
        result = llm.FunctionCallOutput(
            name="search_videos", call_id="call", output=output, is_error=False
        )
        self.hooks["function_tools_executed"](
            SimpleNamespace(function_call_outputs=[result])
        )

    def says(self, text: str, role="assistant") -> None:
        message = llm.ChatMessage(role=role, content=[text])
        self.hooks["conversation_item_added"](SimpleNamespace(item=message))

    async def ends(self) -> None:
        self.hooks["close"](None)
        await self.hooks["shutdown"]()


@pytest.fixture
def salt(monkeypatch):
    monkeypatch.setenv("CALLER_HASH_SALT", "salt")


@pytest.fixture
def settings(monkeypatch, salt):
    """Everything the record needs, for tests that never reach a real one."""
    monkeypatch.setenv("DATABASE_URL", "secret-url")


@pytest.fixture(autouse=True)
def outage_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path / "hotline-outage"


def start(**kwargs) -> FakeCall:
    call = FakeCall(**kwargs)
    call.time = record_call(call, call, MAX)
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
    # The disclosure's recording opens with 0.4 seconds of silence.
    assert rows == [("phone", JOINED, 1650, True)]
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


async def test_a_browser_has_the_same_daily_limit_as_a_phone(db, salt) -> None:
    granted = []
    for _ in range(4):
        call = start()  # Left open, so each one holds its full ten minutes.
        await call.visitor_joins(BROWSER_ID)
        granted.append(call.time.grant.seconds)

    assert granted == [MAX, MAX, MAX, 0]
    numbers = record.read_metrics(JOINED)
    assert (numbers["calls"], numbers["browser_callers"]) == (4, 1)
    assert numbers["repeat_callers"] == 1


async def test_a_caller_who_leaves_before_any_audio_is_recorded(db, salt) -> None:
    call = start()
    await call.caller_joins()
    await call.ends()

    assert db.execute("select first_audio_ms from calls").fetchall() == [(None,)]


async def test_a_slow_record_does_not_hold_up_the_call(
    monkeypatch, settings, outage_folder
) -> None:
    monkeypatch.setattr(calls, "CHECK_TIMEOUT_SECONDS", 0.05)
    answered = threading.Event()
    monkeypatch.setattr(record, "start_call", lambda *_: answered.wait(5))

    call = start()
    joining = asyncio.create_task(call.caller_joins())
    await asyncio.sleep(0)
    assert not call.time.first.done()  # And the event loop is free to speak meanwhile.

    await asyncio.wait_for(joining, 1)
    answered.set()
    assert call.time.grant == Grant(MAX)
    assert len(list(outage_folder.iterdir())) == 1


async def test_an_unreachable_record_is_only_logged(monkeypatch, salt, caplog) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@127.0.0.1:1/db")

    call = start()
    await call.caller_joins()
    call.agent_speaks(1)
    await call.ends()

    assert "could not record the call: " in caplog.text
    assert "hunter2" not in caplog.text
    assert NUMBER not in caplog.text


def passage(video_id: str, title: str) -> dict:
    return {
        "video_id": video_id,
        "title": title,
        "start_seconds": 725,
        "moment": "about 12 minutes in",
        "text": "Test it.",
    }


LOOKUP = json.dumps(
    {"passages": [passage("abc", "Agents That Test"), passage("xyz", "Another One")]}
)
REPLY = "In Agents That Test, about 12 minutes in, Cole says to test it."


async def test_only_the_video_juno_named_is_stored_with_the_call(db, salt) -> None:
    call = start()
    await call.caller_joins()
    call.looks_up(LOOKUP)
    call.says("In Another One, about 12 minutes in?", role="user")
    call.says("The videos don't cover that.")
    call.looks_up(json.dumps({"passages": []}))
    call.says(REPLY)  # From the earlier search.
    call.says(REPLY)
    await call.ends()

    rows = db.execute(
        "select video_id, video_title, start_seconds, call_id = calls.id"
        " from answer_sources, calls"
    ).fetchall()
    assert rows == [("abc", "Agents That Test", 725, True)]


OTHER_REPLY = "In Another One, about 12 minutes in, he says why."
FIRST = {
    "title": "Agents That Test",
    "url": "https://www.youtube.com/watch?v=abc&t=725s",
    "clock": "12:05",
}
OTHER = {
    "title": "Another One",
    "url": "https://www.youtube.com/watch?v=xyz&t=725s",
    "clock": "12:05",
}


async def test_a_browser_caller_is_sent_each_video_juno_names_once(
    monkeypatch, settings
) -> None:
    # The links don't need the record.
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret-key")
    monkeypatch.delenv("DATABASE_URL")
    call = start()
    await call.visitor_joins(BROWSER_ID)
    call.looks_up(LOOKUP)

    def lists() -> list[list[dict]]:
        sent = [shown.get(SOURCES_ATTRIBUTE) for shown in call.shown]
        return [json.loads(sources) for sources in sent if sources is not None]

    sent = []
    for reply in ("The videos don't cover that.", REPLY, REPLY, OTHER_REPLY):
        call.says(reply)
        await asyncio.sleep(0.01)
        sent.append(len(lists()))

    assert sent == [0, 1, 1, 2]
    assert lists() == [[FIRST], [FIRST, OTHER]]


async def test_juno_can_tell_which_videos_a_browser_callers_page_links_to(
    db, salt
) -> None:
    call = start()
    await call.visitor_joins(BROWSER_ID)
    call.looks_up(LOOKUP)

    linked = [call.time.videos_on_page()]
    for reply in ("The videos don't cover that.", REPLY, OTHER_REPLY):
        call.says(reply)
        await asyncio.sleep(0.01)
        linked.append(call.time.videos_on_page())

    both = ["Agents That Test", "Another One"]
    assert linked == [[], [], both[:1], both]


@pytest.mark.parametrize("problem", ["raises", "hangs", "is refused"])
async def test_a_video_that_did_not_reach_the_page_is_not_taken_to_be_there(
    db, salt, monkeypatch, problem
) -> None:
    async def set_attributes(attributes: dict) -> None:
        if problem == "raises":
            raise RuntimeError("not connected")
        if problem == "hangs":
            await asyncio.Event().wait()
        # LiveKit's SDK returns as usual when the server refuses the change.

    monkeypatch.setattr(calls, "SHOW_TIMEOUT_SECONDS", 0.02)
    call = start()
    works, call.set_attributes = call.set_attributes, set_attributes
    await call.visitor_joins(BROWSER_ID)
    call.looks_up(LOOKUP)
    call.says(REPLY)
    await asyncio.sleep(0.1)
    assert call.time.videos_on_page() == []

    call.set_attributes = works
    call.says(OTHER_REPLY)
    await asyncio.sleep(0.01)
    assert call.time.videos_on_page() == ["Agents That Test", "Another One"]


@pytest.mark.parametrize("number", [NUMBER, "anonymous"])
async def test_a_phone_caller_is_sent_nothing(db, salt, number) -> None:
    call = start()
    await call.caller_joins(number)
    call.looks_up(LOOKUP)
    call.says(REPLY)
    await call.ends()

    assert db.execute("select count(*) from answer_sources").fetchone() == (1,)
    assert call.shown == []
    assert call.time.videos_on_page is None


@pytest.mark.parametrize("problem", ["RuntimeError", "TimeoutError"])
async def test_a_video_that_cannot_be_sent_is_still_saved(
    db, salt, monkeypatch, caplog, problem
) -> None:
    async def set_attributes(attributes: dict) -> None:
        if problem == "RuntimeError":
            raise RuntimeError(f"not connected: {attributes}")
        await asyncio.Event().wait()

    monkeypatch.setattr(calls, "SHOW_TIMEOUT_SECONDS", 0.05)
    call = start()
    call.set_attributes = set_attributes
    await call.visitor_joins(BROWSER_ID)
    call.looks_up(LOOKUP)
    call.says(REPLY)
    await asyncio.sleep(0.1)
    await call.ends()

    rows = db.execute("select video_id, start_seconds from answer_sources").fetchall()
    assert rows == [("abc", 725)]
    assert f"could not send {SOURCES_ATTRIBUTE} to the page: {problem}" in caplog.text
    for private in ("not connected", "Agents That Test", "abc"):
        assert private not in caplog.text


async def test_a_later_video_that_came_with_an_older_one_is_stored(db, salt) -> None:
    older = passage("xyz", "Another One")
    older["taken_back_later"] = passage("abc", "Agents That Test")
    call = start()
    await call.caller_joins()
    call.looks_up(json.dumps({"passages": [older]}))
    call.says(REPLY)
    await call.ends()

    assert db.execute("select video_id from answer_sources").fetchall() == [("abc",)]


async def test_sources_never_break_a_call_or_reach_the_log(
    monkeypatch, salt, caplog
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@127.0.0.1:1/db")

    call = start()
    await call.caller_joins()
    call.looks_up("not what was said")
    call.looks_up(json.dumps({"passages": [{"title": "Agents That Test"}]}))
    call.says(REPLY)
    call.looks_up(LOOKUP)
    await call.ends()

    assert "could not read a video lookup: JSONDecodeError" in caplog.text
    assert "could not tell a reply's videos: KeyError" in caplog.text
    for private in ("what was said", "Agents That Test", "hunter2"):
        assert private not in caplog.text


async def test_a_caller_gets_what_the_record_says_is_left(db, salt) -> None:
    caller = identify(
        SimpleNamespace(kind=SIP, attributes={"sip.phoneNumber": NUMBER}), "salt"
    )
    for minutes in (10, 10, 5):
        ended_at = JOINED + timedelta(minutes=minutes)
        record.save_call(record.Call(caller, JOINED, ended_at=ended_at))

    call = start()
    await call.caller_joins()
    assert call.time.grant == Grant(5 * 60, free_left=5 * 60)

    refused = start()  # The one before is still open.
    await refused.caller_joins()
    assert refused.time.grant == Grant(0, free_left=0)


async def test_a_call_is_saved_as_soon_as_the_caller_hangs_up(db, salt) -> None:
    call = start()
    await call.caller_joins()
    call.hooks["close"](None)

    async def saved() -> None:
        while db.execute("select ended_at from calls").fetchone() == (None,):
            await asyncio.sleep(0.02)

    await asyncio.wait_for(saved(), 5)


@pytest.mark.parametrize("problem", ["unreachable", "DATABASE_URL", "CALLER_HASH_SALT"])
async def test_without_the_record_each_caller_gets_three_calls(
    monkeypatch, settings, outage_folder, caplog, problem
) -> None:
    """Also when a setting is missing. Nothing is written to the record then."""
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret-key")
    if problem == "unreachable":
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@127.0.0.1:1/db")
    else:
        monkeypatch.delenv(problem)
        monkeypatch.setattr(record, "connect", lambda: pytest.fail("used the record"))

    async def grants(number, count) -> list[int]:
        made = [start() for _ in range(count)]
        await asyncio.gather(*(call.caller_joins(number) for call in made))
        return sorted(call.time.grant.seconds for call in made)

    assert await grants(NUMBER, 4) == [0, MAX, MAX, MAX]
    assert await grants("+12025550101", 1) == [MAX]
    assert await grants("anonymous", 7) == [0, *[MAX] * 6]

    if problem != "unreachable":
        assert f"{problem} not set" in caplog.text
    names = " ".join(file.name for file in outage_folder.iterdir())
    for private in ("2025550100", "hunter2", "secret-"):
        assert private not in caplog.text + names


async def test_a_call_nothing_can_count_is_refused(
    monkeypatch, settings, tmp_path, caplog
) -> None:
    monkeypatch.delenv("DATABASE_URL")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))

    call = start()
    await call.caller_joins()

    assert call.time.grant == Grant(0)
    assert "refusing an uncountable call" in caplog.text


@pytest.mark.parametrize(
    "test_call", [{"fake_job": True}, {"simulation": SimpleNamespace(userdata=dict)}]
)
async def test_simulations_and_local_runs_use_nobodys_allowance(
    settings, outage_folder, test_call
) -> None:
    call = start(**test_call)

    assert call.time.grant == Grant(MAX)
    assert call.hooks == {}  # So nothing is recorded or counted.
    assert call.time.videos_on_page is None


async def test_a_scenario_can_have_the_links_of_the_talk_page(
    monkeypatch, settings
) -> None:
    monkeypatch.setattr(record, "connect", lambda: pytest.fail("used the record"))
    call = start(simulation=SimpleNamespace(userdata=lambda: {"browser": True}))
    call.looks_up(LOOKUP)
    assert call.time.videos_on_page() == []
    call.says(REPLY)
    await asyncio.sleep(0.01)

    assert call.time.videos_on_page() == ["Agents That Test"]
    # Nothing else is followed, so nothing is recorded or counted.
    assert set(call.hooks) == {"function_tools_executed", "conversation_item_added"}


async def test_someone_who_is_not_a_caller_uses_nobodys_allowance(
    monkeypatch, settings, outage_folder
) -> None:
    monkeypatch.setattr(record, "connect", lambda: pytest.fail("used the record"))
    console = SimpleNamespace(
        kind=rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD, attributes={}
    )

    call = start()
    await call.hooks["joined"](call, console)
    call.looks_up(LOOKUP)
    call.says(REPLY)

    assert call.time.grant == Grant(MAX)
    assert call.time.videos_on_page is None
    assert not outage_folder.exists()


async def test_a_failure_to_start_recording_does_not_break_the_call(
    settings, caplog
) -> None:
    with caplog.at_level(logging.WARNING):
        time = record_call(SimpleNamespace(), SimpleNamespace(), MAX)

    assert time.grant == Grant(MAX)
    assert "could not start recording the call" in caplog.text


@pytest.fixture
def pack_code(db, salt) -> str:
    purchases.issue("cs_test_secret", count=False)
    return purchases.find("cs_test_secret").code


async def test_a_code_raises_the_calls_grant_once(db, pack_code) -> None:
    call = start()
    await call.caller_joins()
    call.time.changed.clear()

    # Twice at once, as a model can call a tool.
    results = await asyncio.gather(*(call.time.redeem(pack_code) for _ in range(2)))

    assert [result.outcome for result in results] == ["accepted", "already"]
    assert call.time.grant == Grant(MAX, paid=True)
    assert call.time.changed.is_set()
    rows = db.execute("select purchase_id is null, free_seconds from calls").fetchall()
    assert rows == [(False, MAX)]


@pytest.mark.parametrize("problem", ["unreachable", "slow"])
async def test_a_code_that_cannot_be_checked_leaves_the_free_time(
    db, pack_code, monkeypatch, caplog, problem
) -> None:
    call = start()
    await call.caller_joins()
    if problem == "unreachable":
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@127.0.0.1:1/db")
    else:
        monkeypatch.setattr(calls, "REDEEM_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(purchases, "redeem", lambda *_: threading.Event().wait(0.3))

    assert (await call.time.redeem(pack_code)).outcome == "unavailable"
    assert call.time.grant == Grant(MAX, free_left=1800)
    assert "could not check a code: " in caplog.text
    for private in (pack_code, "cs_test_secret", "hunter2"):
        assert private not in caplog.text


def free_seconds(*values: str) -> list[dict]:
    return [{FREE_SECONDS_ATTRIBUTE: value} for value in values]


@pytest.mark.parametrize(
    ("used_minutes", "sent"),
    [((), "1800"), ((10, 10, 5), "300"), ((10, 10, 10), "0")],
)
async def test_a_browser_caller_is_sent_the_free_time_they_have(
    db, salt, used_minutes, sent
) -> None:
    kind = rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD
    attributes = {BROWSER_ID_ATTRIBUTE: BROWSER_ID}
    caller = identify(SimpleNamespace(kind=kind, attributes=attributes), "salt")
    for minutes in used_minutes:
        ended_at = JOINED + timedelta(minutes=minutes)
        record.save_call(record.Call(caller, JOINED, ended_at=ended_at))

    call = start()
    await call.visitor_joins(BROWSER_ID)
    await call.ends()

    assert call.shown == free_seconds(sent)


async def test_an_access_code_takes_the_free_time_off_the_page(db, pack_code) -> None:
    call = start()
    await call.visitor_joins(BROWSER_ID)
    assert (await call.time.redeem(pack_code)).outcome == "accepted"
    await call.ends()

    assert call.shown == free_seconds("1800", "")


async def test_an_outage_sends_no_number(monkeypatch, salt) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@127.0.0.1:1/db")
    call = start()
    await call.visitor_joins(BROWSER_ID)
    await call.ends()

    assert call.time.grant == Grant(MAX)
    assert call.shown == free_seconds("")


@pytest.mark.parametrize("problem", ["RuntimeError", "TimeoutError"])
async def test_free_time_that_cannot_be_sent_holds_up_nothing(
    db, salt, monkeypatch, caplog, problem
) -> None:
    tried = asyncio.Event()

    async def set_attributes(attributes: dict) -> None:
        tried.set()
        if problem == "RuntimeError":
            raise RuntimeError(f"not connected: {attributes}")
        await asyncio.Event().wait()

    call = start()
    call.set_attributes = set_attributes
    if problem == "TimeoutError":
        monkeypatch.setattr(calls, "SHOW_TIMEOUT_SECONDS", 0.5)
    await call.visitor_joins(BROWSER_ID)
    # Known before the send has even begun.
    assert call.time.grant == Grant(MAX, free_left=1800)
    assert not tried.is_set()

    await call.ends()
    assert db.execute("select ended_at is null from calls").fetchall() == [(False,)]

    async def logged() -> None:
        while FREE_SECONDS_ATTRIBUTE not in caplog.text:
            await asyncio.sleep(0.02)

    await asyncio.wait_for(logged(), 5)
    for private in ("not connected", "1800"):
        assert private not in caplog.text


async def test_codes_are_not_taken_without_the_record(settings, monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL")
    call = start()
    await call.caller_joins()

    assert call.time.check_code is None
    assert (await call.time.redeem("123456")).outcome == "unavailable"


async def test_a_scenario_sets_a_simulated_calls_time_and_code() -> None:
    scenario = {"free_seconds": 0, "access_code": "482913"}
    call = start(simulation=SimpleNamespace(userdata=lambda: scenario))

    assert call.time.grant == Grant(0)
    assert (await call.time.redeem("000000")).outcome == "wrong"
    assert (await call.time.redeem("482913")).outcome == "accepted"
    assert call.time.grant == Grant(MAX, paid=True)


@pytest.mark.parametrize("outcome", ["ended", "busy"])
async def test_a_scenario_can_have_its_code_refused(outcome: str) -> None:
    scenario = {"access_code": "482913", "code_outcome": outcome}
    call = start(simulation=SimpleNamespace(userdata=lambda: scenario))

    assert (await call.time.redeem("000000")).outcome == "wrong"
    assert (await call.time.redeem("482913")).outcome == outcome
    assert call.time.grant == Grant(MAX)


async def test_a_scenario_can_shorten_a_simulated_call() -> None:
    scenario = {"call_seconds": 70, "access_code": "482913"}
    call = start(simulation=SimpleNamespace(userdata=lambda: scenario))

    assert call.time.max_seconds == 70
    assert call.time.grant == Grant(70)
    assert (await call.time.redeem("482913")).outcome == "accepted"
    assert call.time.grant == Grant(70, paid=True)


async def test_a_scenario_cannot_lengthen_a_simulated_call() -> None:
    scenario = {"call_seconds": MAX + 1}
    call = start(simulation=SimpleNamespace(userdata=lambda: scenario))

    assert call.time.max_seconds == MAX
    assert call.time.grant == Grant(MAX)
