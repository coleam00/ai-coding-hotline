"""Who a caller is, without ever keeping their phone number."""

import hashlib
import hmac
import logging
import re
import uuid
from dataclasses import dataclass

from livekit import rtc

# The site puts the random id it keeps in the visitor's browser (a UUID) into this
# participant attribute of the LiveKit token.
BROWSER_ID_ATTRIBUTE = "hotline.browser_id"

# "anonymous", "restricted", "blocked", "unknown" and "unavailable" spelled on a phone
# keypad, which some carriers send in place of a withheld number.
WITHHELD_NUMBERS = {
    "266696687",
    "7378742833",
    "2562533",
    "8656696",
    "86282452253",
}


@dataclass(frozen=True)
class Caller:
    id: str
    kind: str  # phone, browser or withheld
    channel: str  # phone or browser


def identify(participant: rtc.RemoteParticipant, salt: str) -> Caller | None:
    """Return the caller, or None for someone who did not come by phone or the site.

    That last case is a test session, such as LiveKit's Agent Console.
    """
    if participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
        digits = re.sub(r"\D", "", participant.attributes.get("sip.phoneNumber", ""))
        if not 7 <= len(digits) <= 15 or digits in WITHHELD_NUMBERS:
            # A new id for each call, so hidden numbers never merge into one caller.
            return Caller(f"withheld:{uuid.uuid4()}", "withheld", "phone")
        hashed = hmac.new(salt.encode(), digits.encode(), hashlib.sha256).hexdigest()
        return Caller(f"phone:{hashed}", "phone", "phone")

    try:
        browser_id = uuid.UUID(participant.attributes.get(BROWSER_ID_ATTRIBUTE, ""))
    except ValueError:
        return None
    return Caller(f"browser:{browser_id}", "browser", "browser")


class _HidePrivateDetails(logging.Filter):
    # A caller's identity ("sip_+1555...") or a room name with their number in it.
    _number = re.compile(r"(?:sip_\+?|\+)\d{6,15}")

    def _hide(self, value: object) -> object:
        return self._number.sub("[number]", value) if isinstance(value, str) else value

    def filter(self, record: logging.LogRecord) -> bool:
        # Fields passed as `extra` are attributes of the record, next to its message. The
        # SDK marks the private ones, such as a tool's arguments, which can be a code.
        for name, value in list(record.__dict__.items()):
            if name.startswith("lk.pii."):
                del record.__dict__[name]
            else:
                record.__dict__[name] = self._hide(value)
        if isinstance(record.args, tuple):
            record.args = tuple(self._hide(arg) for arg in record.args)
        return True


_hide_private_details = _HidePrivateDetails()


def hide_private_details() -> None:
    """Keep callers' numbers and access codes out of the LiveKit SDK's own log lines.

    The SDK logs a caller's identity, which for a phone call can be their number, and the
    arguments of a tool call it can't parse. The filter goes on the loggers, not on
    handlers, so it also covers handlers added later.
    """
    for name in ("livekit", "livekit.agents"):
        logging.getLogger(name).addFilter(_hide_private_details)
