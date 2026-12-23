"""The hotline's public site: calling, a scoreboard, a changelog, a ledger and the pack."""

import logging
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
from flask import Flask, abort, redirect, render_template, request, url_for
from werkzeug.middleware.proxy_fix import ProxyFix

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from hotline import allowance, changes, checkout, purchases, record  # noqa: E402

logger = logging.getLogger("site")

# The day the public run and the repository began.
SINCE = datetime(2026, 12, 21, tzinfo=timezone.utc)
CHANGELOG_LENGTH = 20
# The figures are worked out every few minutes, so after this long something has stopped.
SPEND_OLD_AFTER = timedelta(hours=3)

# Not __name__: Vercel loads this file as `site.app`, and Python has its own `site`.
app = Flask("hotline_site", root_path=str(HERE))
# Vercel ends HTTPS in front of the app, and Stripe has to send buyers back to https.
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
# What is free, what is sold and for how much, for every page.
app.jinja_env.globals["offer"] = allowance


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

    page = render_template(
        "index.html",
        since=SINCE,
        now=datetime.now(timezone.utc),
        calls=calls,
        changes=changed,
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


def counts() -> bool:
    """Whether to count what visitors do. Previews share production's database."""
    return os.environ.get("VERCEL_ENV") == "production"


def count_event(kind: str):
    """Count an event. Nothing about the visitor is read or kept."""
    if counts():
        try:
            record.save_event(kind)
        except psycopg.Error as error:
            logger.warning("could not record a %s (%s)", kind, type(error).__name__)
    return "", 204


@app.post("/visit")
def visit():
    return count_event("visit")


@app.post("/paywall-view")
def paywall_view():
    return count_event("paywall_view")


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
    """Stripe says a checkout was paid. The only thing that issues a code."""
    if not checkout.is_open():
        return "", 503
    try:
        session_id = checkout.paid_session(
            request.get_data(), request.headers.get("Stripe-Signature")
        )
    except checkout.BadSignatureError:
        return "", 400
    if session_id:
        try:
            purchases.issue(session_id, count=counts())
        except psycopg.Error as error:
            logger.error("could not issue a code (%s)", type(error).__name__)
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
