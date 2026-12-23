import logging
import uuid
from datetime import date
from types import SimpleNamespace

import pytest
from livekit import rtc

from hotline.callers import hide_network, hide_private_details, identify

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


TODAY = date(2026, 12, 23)


@pytest.mark.parametrize(
    ("address", "same_network"),
    [
        ("203.0.113.7", "::ffff:203.0.113.7"),
        ("2001:db8:1:2::1", "2001:db8:1:2:ffff:ffff:ffff:ffff"),
    ],
)
def test_one_network_has_one_stand_in(address, same_network) -> None:
    hidden = hide_network(address, TODAY, "secret")

    assert hide_network(same_network, TODAY, "secret") == hidden
    assert address not in hidden


@pytest.mark.parametrize(
    "other",
    [
        ("203.0.113.8", TODAY, "secret"),
        ("203.0.113.7", date(2026, 12, 24), "secret"),
        ("203.0.113.7", TODAY, "other secret"),
    ],
)
def test_a_stand_in_depends_on_the_network_the_day_and_the_secret(other) -> None:
    assert hide_network(*other) != hide_network("203.0.113.7", TODAY, "secret")


def test_neighbouring_ipv6_networks_are_told_apart() -> None:
    first, second = ("2001:db8:1:2::1", "2001:db8:1:3::1")

    assert hide_network(first, TODAY, "s") != hide_network(second, TODAY, "s")
