"""The hotline's public site: calls, recent videos, a scoreboard, a changelog and a ledger."""

import json
import logging
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
from flask import Flask, render_template, request
from livekit import api

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from hotline import (  # noqa: E402
    AGENT_NAME,
    GOODBYE_ATTRIBUTE,
    allowance,
    changes,
    record,
)
from hotline.callers import BROWSER_ID_ATTRIBUTE, hide_network  # noqa: E402

logger = logging.getLogger("site")

# The day the public run and the repository began.
SINCE = datetime(2026, 12, 21, tzinfo=timezone.utc)
CHANGELOG_LENGTH = 20
RECENT_SOURCES = 30
# How many of the videos Juno knows, written by src/refresh_videos.py.
COVERAGE = HERE.parent / "knowledge" / "coverage.json"
# The figures are worked out every few minutes, so after this long something has stopped.
SPEND_OLD_AFTER = timedelta(hours=3)

PHONE = "+1 (240) 212-7076"

# The talk page shows these as they are.
CANNOT_START = f"Calls in the browser aren't available right now. You can call {PHONE}."
START_LIMIT_MESSAGES = {
    "network": (
        "Too many calls were started from your network today. You can start one here "
        f"again after midnight Eastern time, or call {PHONE}."
    ),
    "everyone": (
        "All of today's calls in the browser are used up. You can start one here again "
        f"after midnight Eastern time, or call {PHONE}."
    ),
}

# Not __name__: Vercel loads this file as `site.app`, and Python has its own `site`.
app = Flask("hotline_site", root_path=str(HERE))
app.jinja_env.globals.update(
    phone=PHONE, phone_link="tel:+" + "".join(filter(str.isdigit, PHONE))
)


@app.template_global()
def day(at: datetime) -> str:
    return f"{at.day} {at.strftime('%B %Y')}"


@app.get("/")
def index():
    try:
        metrics = record.read_metrics(SINCE)
        # Only these two are public. The template never sees the others.
        calls = {
            "count": metrics["calls"],
            "p50_first_audio_ms": metrics["p50_first_audio_ms"],
        }
    except psycopg.Error as error:
        logger.warning("could not read the record (%s)", type(error).__name__)
        calls = None

    try:
        changed = changes.read_changes()
    except changes.ChangesUnavailableError as error:
        logger.warning("could not read GitHub (%s)", error)
        changed = None

    try:
        coverage = json.loads(COVERAGE.read_text(encoding="utf-8"))
    except OSError as error:
        logger.warning("could not read the video count (%s)", type(error).__name__)
        coverage = None

    page = render_template(
        "index.html",
        since=SINCE,
        now=datetime.now(timezone.utc),
        calls=calls,
        changes=changed,
        coverage=coverage,
        changelog_length=CHANGELOG_LENGTH,
        repo=changes.REPO,
    )
    # GitHub allows 60 anonymous requests an hour and a page needs at least 3, so the
    # CDN answers most visitors.
    complete = calls is not None and changed is not None
    cdn = "s-maxage=600, stale-while-revalidate=600" if complete else "s-maxage=60"
    return page, {"Cache-Control": "no-cache", "Vercel-CDN-Cache-Control": cdn}


@app.get("/ledger")
def ledger():
    try:
        spend = record.read_spend()
    except psycopg.Error as error:
        logger.warning("could not read the ledger (%s)", type(error).__name__)
        spend = None

    old = bool(spend) and datetime.now(timezone.utc) - spend[0].at > SPEND_OLD_AFTER
    page = render_template("ledger.html", spend=spend, old=old)
    return page, {
        "Cache-Control": "no-cache",
        "Vercel-CDN-Cache-Control": "s-maxage=60",
    }


@app.get("/videos")
def videos():
    try:
        sources = record.read_sources(RECENT_SOURCES)
    except psycopg.Error as error:
        logger.warning("could not read the recent videos (%s)", type(error).__name__)
        sources = None

    page = render_template("videos.html", sources=sources)
    # Not long, because a caller may look for the video right after hanging up.
    return page, {
        "Cache-Control": "no-cache",
        "Vercel-CDN-Cache-Control": "s-maxage=60",
    }


def record_event(kind: str) -> None:
    """Count something a visitor did. A failure is only logged."""
    # Previews share production's database, so they must not count.
    if os.environ.get("VERCEL_ENV") == "production":
        try:
            record.save_event(kind)
        except psycopg.Error as error:
            logger.warning("could not record a %s (%s)", kind, type(error).__name__)


@app.post("/visit")
def visit():
    """Count a visit. Nothing about the visitor is read or kept."""
    record_event("visit")
    return "", 204


@app.get("/talk")
def talk():
    page = render_template("talk.html", goodbye_attribute=GOODBYE_ATTRIBUTE)
    return page, {
        "Cache-Control": "no-cache",
        "Vercel-CDN-Cache-Control": "s-maxage=600, stale-while-revalidate=600",
    }


@app.post("/talk/start")
def start_talking():
    """Let a visitor's browser join one new call. Never log who they are or the token."""
    try:
        # None unless it was sent as JSON, which another website's form can't do.
        browser_id = uuid.UUID(request.get_json(silent=True)["browser_id"])
    except (AttributeError, KeyError, TypeError, ValueError):
        return {"message": f"The call couldn't start. You can call {PHONE}."}, 400

    names = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        logger.error("calls can't start: %s not set", " and ".join(missing))
        return {"message": CANNOT_START}, 503
    url, key, secret = (os.environ[name] for name in names)

    now = datetime.now(timezone.utc)
    # Vercel sets this header itself, so a visitor can't choose it.
    address = request.headers.get("X-Vercel-Forwarded-For") or request.remote_addr
    network = hide_network(address, allowance.day_start(now).date(), secret)
    try:
        limit = record.start_browser_call(network, now)
    except psycopg.Error as error:
        # Calls nobody counts have no limit.
        logger.error("refusing an uncountable start (%s)", type(error).__name__)
        return {"message": CANNOT_START}, 503
    if limit:
        return {"message": START_LIMIT_MESSAGES[limit]}, 429

    record_event("talk_page_start")
    token = call_token(browser_id, key, secret)
    return {"url": url, "token": token}, {"Cache-Control": "no-store"}


def call_token(browser_id: uuid.UUID, key: str, secret: str) -> str:
    """Return what lets a browser join one new call with Juno, for the next minute."""
    return (
        api.AccessToken(key, secret)
        .with_ttl(timedelta(minutes=1))
        # Not the browser id, because LiveKit logs identities.
        .with_identity(f"visitor-{uuid.uuid4()}")
        .with_attributes({BROWSER_ID_ATTRIBUTE: str(browser_id)})
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=f"browser-{uuid.uuid4()}",
                can_subscribe=True,
                can_publish_sources=["microphone"],
                can_publish_data=False,
                # Or a visitor could swap the browser id for a new one.
                can_update_own_metadata=False,
            )
        )
        .with_room_config(
            api.RoomConfiguration(agents=[api.RoomAgentDispatch(agent_name=AGENT_NAME)])
        )
        .to_jwt()
    )
