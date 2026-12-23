"""The hotline's public site: how to call, a live scoreboard, a changelog and a ledger."""

import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
from flask import Flask, render_template

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from hotline import changes, record  # noqa: E402

logger = logging.getLogger("site")

# The day the public run and the repository began.
SINCE = datetime(2026, 12, 21, tzinfo=timezone.utc)
CHANGELOG_LENGTH = 20
# The figures are worked out every few minutes, so after this long something has stopped.
SPEND_OLD_AFTER = timedelta(hours=3)

# Not __name__: Vercel loads this file as `site.app`, and Python has its own `site`.
app = Flask("hotline_site", root_path=str(HERE))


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


@app.post("/visit")
def visit():
    """Count a visit. Nothing about the visitor is read or kept."""
    # Previews share production's database, so they must not count.
    if os.environ.get("VERCEL_ENV") == "production":
        try:
            record.save_event("visit")
        except psycopg.Error as error:
            logger.warning("could not record a visit (%s)", type(error).__name__)
    return "", 204
