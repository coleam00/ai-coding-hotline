"""The hotline's public site: calls, written answers, recent videos, a scoreboard, a changelog, a ledger and the pack."""

import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from functools import lru_cache, partial
from pathlib import Path

import psycopg
from flask import Flask, abort, redirect, render_template, request, url_for
from livekit import api
from werkzeug.middleware.proxy_fix import ProxyFix

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from hotline import (  # noqa: E402
    AGENT_NAME,
    FREE_SECONDS_ATTRIBUTE,
    GOODBYE_ATTRIBUTE,
    SITE,
    SOURCES_ATTRIBUTE,
    allowance,
    changes,
    checkout,
    purchases,
    record,
)
from hotline.answers import ANSWERS  # noqa: E402
from hotline.callers import BROWSER_ID_ATTRIBUTE, hide_network  # noqa: E402
from hotline.sources import Source  # noqa: E402
from hotline.views import UNKNOWN, VIEWS, View  # noqa: E402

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

# The pages search engines are told about, besides the answers. Never /bought, because
# its address leads to a code.
PUBLIC_PAGES = ("index", "talk", "videos", "pricing", "ledger")
# Those whose content changes all the time. site/indexnow.py leaves them out, because
# IndexNow asks sites to submit a page only when it changes.
LIVE_PAGES = ("videos", "ledger")
# Shows search engines that what site/indexnow.py submits comes from this site. Public by
# design: the site serves it to anyone.
INDEXNOW_KEY = "8cf317d8e700417af4c3fe9c825b7acd"

# The word for a visitor whose link had no label, by the host they came from. The page's
# script tests these in the browser, so each must be a valid JavaScript pattern too. The
# words themselves are listed in schema.sql. An Android app gives its package name as host.
REFERRERS = {
    "youtube": r"(^|\.)(youtube\.com|youtu\.be)$|^com\.google\.android\.youtube$",
    "github": r"(^|\.)github\.com$",
    "search": "|".join(
        (
            r"^(www\.)?google(\.[a-z]{2,3}){1,2}$",
            r"^com\.google\.android\.googlequicksearchbox$",
            r"^((www|cn)\.)?bing\.com$",
            r"^(www\.)?duckduckgo\.com$",
            r"(^|\.)search\.yahoo\.com$",
            r"^search\.brave\.com$",
            r"^(www\.)?ecosia\.org$",
        )
    ),
}

# For pages that only change when the site is deployed.
FIXED_PAGE_CACHING = {
    "Cache-Control": "no-cache",
    "Vercel-CDN-Cache-Control": "s-maxage=600, stale-while-revalidate=600",
}

# Where the home page's sample answer comes from: the second its advice is given. Its
# words are in index.html and its recording is static/sample-answer.mp3.
SAMPLE = Source(
    "Tliio-33w4g",
    "The Ultimate Guide to Making Your Entire Development Cycle AI Native",
    4621,
)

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
# Vercel ends HTTPS in front of the app, and Stripe has to send buyers back to https.
# x_for=0 because /talk/start reads the visitor's address itself.
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=0, x_proto=1, x_host=1)
app.jinja_env.globals.update(
    phone=PHONE,
    phone_link="tel:+" + "".join(filter(str.isdigit, PHONE)),
    # What is free, what is sold and for how much.
    offer=allowance,
    site=SITE,
    referrers=REFERRERS,
    # Where a page sends its view, by kind.
    views={view.kind: view.address for view in VIEWS},
    unknown=UNKNOWN,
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
        sample=SAMPLE,
        answers=ANSWERS,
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


def counts() -> bool:
    """Whether to count what visitors do. Previews share production's database."""
    return os.environ.get("VERCEL_ENV") == "production"


def record_event(kind: str, came_from: str | None = None) -> None:
    """Count something a visitor did. A failure is only logged."""
    if counts():
        try:
            record.save_event(kind, came_from)
        except psycopg.Error as error:
            logger.warning("could not record a %s (%s)", kind, type(error).__name__)


def sent_word() -> str:
    """Return the word a page's script sent for where its visitor came from, unchecked."""
    return request.get_data(as_text=True) or UNKNOWN


def count_view(view: View):
    """Count a page view. At most the word for where it came from is read or kept."""
    record_event(view.kind, sent_word() if view.keeps_word else None)
    return "", 204


for _view in VIEWS:
    app.add_url_rule(
        _view.address, _view.kind, partial(count_view, _view), methods=["POST"]
    )


@lru_cache(maxsize=1)
def views_can_be_saved(minute: int) -> bool:
    """Whether every kind of view could be saved in this minute. None of them is kept.

    The answer, good or bad, is remembered for the minute, so that calling /counting
    often can't tie up the database's connections.
    """
    if not counts():
        logger.warning("views can't be saved: this isn't the production site")
        return False
    try:
        record.try_events([(v.kind, UNKNOWN if v.keeps_word else None) for v in VIEWS])
    except psycopg.Error as error:
        logger.warning("views can't be saved (%s)", type(error).__name__)
        return False
    return True


# Or requests that arrive together would each try the database.
counting_lock = threading.Lock()


@app.get("/counting")
def counting():
    """Tell hotline.check_site whether this site can save a view.

    A view that can't be saved is only logged, so nothing else shows it from outside.
    Anyone can call this, so it reads nothing from the request and gives no reason.
    """
    with counting_lock:
        saved = views_can_be_saved(int(time.time() // 60))
    if not saved:
        return "failed", 503, {"Cache-Control": "no-store"}
    return "ok", {
        "Cache-Control": "no-cache",
        "Vercel-CDN-Cache-Control": "s-maxage=60",
    }


@app.get("/answers/<slug>")
def answer(slug: str):
    if slug not in ANSWERS:
        abort(404)
    return render_template("answer.html", answer=ANSWERS[slug]), FIXED_PAGE_CACHING


def public_paths(leave_out: tuple[str, ...] = ()) -> list[str]:
    """Return the path of every page search engines are told about."""
    paths = [url_for(page) for page in PUBLIC_PAGES if page not in leave_out]
    return paths + [url_for("answer", slug=slug) for slug in ANSWERS]


@app.get("/sitemap.xml")
def sitemap():
    addresses = [SITE + path for path in public_paths()]
    page = render_template("sitemap.xml", addresses=addresses)
    return page, {"Content-Type": "application/xml"}


@app.get("/robots.txt")
def robots():
    text = f"User-agent: *\nAllow: /\n\nSitemap: {SITE}{url_for('sitemap')}\n"
    return text, {"Content-Type": "text/plain"}


@app.get(f"/{INDEXNOW_KEY}.txt")
def indexnow_key():
    return INDEXNOW_KEY, {"Content-Type": "text/plain"}


@app.get("/talk")
def talk():
    page = render_template(
        "talk.html",
        goodbye_attribute=GOODBYE_ATTRIBUTE,
        free_seconds_attribute=FREE_SECONDS_ATTRIBUTE,
        sources_attribute=SOURCES_ATTRIBUTE,
    )
    return page, FIXED_PAGE_CACHING


@app.post("/talk/video-open")
def talk_video_open():
    """Count an opened link to a video. The page never sends which video it was."""
    record_event("talk_video_open")
    return "", 204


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


def pricing_page(failed: bool = False) -> str:
    return render_template("pricing.html", open=checkout.is_open(), failed=failed)


@app.get("/pricing")
def pricing():
    return pricing_page(), {"Cache-Control": "no-cache"}


@app.post("/checkout")
def start_checkout():
    if not checkout.is_open():
        return pricing_page(), 503
    # Stripe fills in the braces, so they must not be escaped.
    success_url = (
        url_for("bought", _external=True) + "?session_id={CHECKOUT_SESSION_ID}"
    )
    try:
        page = checkout.start(success_url, url_for("pricing", _external=True))
    except checkout.CheckoutError as error:
        logger.warning("could not start a checkout (%s)", error)
        return pricing_page(failed=True), 502
    return redirect(page, 303)


@app.post("/stripe/webhook")
def stripe_webhook():
    """Stripe says a pack was paid for, refunded or disputed.

    The only thing that issues a code or ends a pack early.
    """
    if not checkout.is_open():
        return "", 503
    try:
        notification = checkout.read_notification(
            request.get_data(), request.headers.get("Stripe-Signature")
        )
    except checkout.BadSignatureError:
        return "", 400
    except checkout.CheckoutError as error:
        logger.error("could not look up a refunded or disputed payment (%s)", error)
        return "", 503  # Stripe sends it again later.
    if notification:
        update = purchases.end if notification.returned else purchases.issue
        try:
            update(notification.session_id, count=counts())
        except psycopg.Error as error:
            logger.error("could not update a pack (%s)", type(error).__name__)
            return "", 503  # Stripe sends it again later.
    return "", 200


@app.get("/bought")
def bought():
    session_id = request.args.get("session_id", "")
    if not re.fullmatch(r"cs_test_[A-Za-z0-9]+", session_id):
        abort(404)
    try:
        purchase = purchases.find(session_id)
    except psycopg.Error as error:
        logger.warning("could not look up a purchase (%s)", type(error).__name__)
        purchase = None
    # Whoever has this page's address has the code.
    return render_template("bought.html", purchase=purchase), {
        "Cache-Control": "no-store",
        "Vercel-CDN-Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
    }
