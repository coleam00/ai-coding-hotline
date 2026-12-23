import logging
import uuid
from types import SimpleNamespace

import pytest
from livekit import rtc

from hotline.callers import hide_private_details, identify

SIP = rtc.ParticipantKind.PARTICIPANT_KIND_SIP
STANDARD = rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD


def participant(kind, **attributes):
    return SimpleNamespace(kind=kind, attributes=attributes)


def phone(number):
    return participant(SIP, **{"sip.phoneNumber": number})


def test_a_phone_caller_is_a_salted_hash_of_the_number() -> None:
    caller = identify(phone("+12025550100"), "salt")

    assert (caller.kind, caller.channel) == ("phone", "phone")
    assert "2025550100" not in caller.id
    assert identify(phone("+12025550100"), "salt") == caller
    assert identify(phone("+12025550101"), "salt") != caller
    assert identify(phone("+12025550100"), "other salt") != caller


@pytest.mark.parametrize(
    "withheld",
    [participant(SIP), phone(""), phone("anonymous"), phone("+266696687")],
)
def test_withheld_numbers_are_never_the_same_caller(withheld) -> None:
    first, second = identify(withheld, "salt"), identify(withheld, "salt")

    assert first.kind == second.kind == "withheld"
    assert first.id != second.id


def test_a_browser_caller_is_the_id_kept_in_the_browser() -> None:
    browser_id = str(uuid.uuid4())

    caller = identify(participant(STANDARD, **{"hotline.browser_id": browser_id}), "s")

    assert (caller.id, caller.kind) == (f"browser:{browser_id}", "browser")


@pytest.mark.parametrize("attributes", [{}, {"hotline.browser_id": "+12025550100"}])
def test_someone_not_from_the_site_is_not_a_caller(attributes) -> None:
    assert identify(participant(STANDARD, **attributes), "salt") is None


def test_the_sdk_cannot_log_a_phone_number(caplog) -> None:
    hide_private_details()

    with caplog.at_level(logging.INFO):
        logging.getLogger("livekit.agents").info(
            "closing for %s",
            "sip_+12025550100",
            extra={"participant": "+12025550100", "room": "call-_+12025550100_a1"},
        )
        logging.getLogger("livekit").info("sip_12025550100 left")

    agents, rtc_line = caplog.records
    assert agents.getMessage() == "closing for [number]"
    assert (agents.participant, agents.room) == ("[number]", "call-_[number]_a1")
    assert rtc_line.getMessage() == "[number] left"
