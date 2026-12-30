"""Renders pages of one version of the site: `python site/render_pages.py <checkout folder> <path>...`.

Prints JSON: the HTML of each path, or null for one that isn't a page of that version.
site/indexnow.py runs it once for each version it compares, because one Python process
can't hold two versions of the site.

What changes without a deploy (the scoreboard, the changelog and the time) is left out or
fixed, so that two versions differ only where a deploy changed something.
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

RENDERED_AT = datetime(2027, 1, 1, tzinfo=timezone.utc)


class FixedClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return RENDERED_AT.astimezone(tz)


def load_site(folder: Path):
    """Import the site in this folder, cut off from the live database and GitHub."""
    for name in ("DATABASE_URL", "VERCEL_ENV", "STRIPE_PUBLISHABLE_KEY"):
        os.environ.pop(name, None)
    # The pricing page as visitors see it, with the checkout open. Nothing calls Stripe.
    os.environ["STRIPE_SECRET_KEY"] = "sk_test_x"
    os.environ["STRIPE_WEBHOOK_SECRET"] = "x"

    sys.path.insert(0, str(folder / "site"))
    import app as site

    import hotline

    # `hotline` is also installed from the current checkout, which may be another version.
    for module in (site, hotline):
        if not Path(module.__file__).resolve().is_relative_to(folder):
            sys.exit(f"{module.__name__} was loaded from outside {folder}")

    def no_github():
        raise site.changes.ChangesUnavailableError("not read when comparing pages")

    site.changes.read_changes = no_github
    site.datetime = FixedClock
    return site


def main() -> None:
    folder, *paths = sys.argv[1:]
    client = load_site(Path(folder).resolve()).app.test_client()
    responses = {path: client.get(path) for path in paths}
    pages = {
        path: response.text if response.status_code == 200 else None
        for path, response in responses.items()
    }
    print(json.dumps(pages))


if __name__ == "__main__":
    main()
