"""The page views the site counts.

The site's pages and counting addresses, the check that it can save a view, and
hotline.check_site all read VIEWS, so a view can't be counted one way and checked another.
"""

from dataclasses import dataclass

from hotline.answers import ANSWERS

# The word for a visitor whose link had no label and whose browser named no site.
UNKNOWN = "unknown"


@dataclass(frozen=True)
class View:
    kind: str  # As in schema.sql.
    page: str  # A page whose opening counts as one.
    address: str  # Where that page's script sends it.
    keeps_word: bool  # Whether the word for where the visitor came from is kept.


VIEWS = (
    View("visit", "/", "/visit", True),
    # Every answer page has the same script, so one stands for them all.
    View("answer_page_view", f"/answers/{next(iter(ANSWERS))}", "/answers/view", False),
    View("talk_page_view", "/talk", "/talk/view", True),
    View("paywall_view", "/pricing", "/paywall-view", False),
)
