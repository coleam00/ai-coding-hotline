"""Checks that the live site can count a visitor: `uv run python -m hotline.check_site`.

It asks the site to save one view of each kind and undo it, then opens the pages in Chrome
and looks at what they would send. Neither part adds to the numbers.
"""

import sys
import urllib.error
import urllib.request

from playwright.sync_api import Browser, Error, Route, sync_playwright

from hotline import SITE
from hotline.views import UNKNOWN, VIEWS, View

# Runs before a page's own scripts. The pages send nothing from an automated browser, so
# this one doesn't say it is one. What they send is kept here and never leaves.
RECORDER = """
Object.defineProperty(Navigator.prototype, "webdriver", { get: () => false });
window.sentViews = [];
navigator.sendBeacon = (address, body) => {
  window.sentViews.push([address, body]);
  return true;
};
"""


def check_counting(site: str) -> list[str]:
    """Say what is wrong if the site can't save a view."""
    try:
        with urllib.request.urlopen(site + "/counting", timeout=60) as response:
            status = response.status
    except urllib.error.HTTPError as error:
        status = error.code
    except OSError as error:
        return [f"/counting can't be reached ({type(error).__name__})"]
    if status != 200:
        return [f"the site can't save a view: /counting answered {status}"]
    return []


def check_pages(site: str) -> list[str]:
    """Name each page that doesn't try to send exactly the one view it should."""
    try:
        with sync_playwright() as playwright:
            # The Chrome that is already installed, so none is downloaded.
            browser = playwright.chromium.launch(channel="chrome")
            return [
                problem
                for view in VIEWS
                if (problem := check_page(browser, site, view))
            ]
    except Error as error:
        return [f"Chrome didn't run: {error.message}"]


def check_page(browser: Browser, site: str, view: View) -> str | None:
    others = []

    def only_load(route: Route) -> None:
        request = route.request
        if request.method == "GET" and request.url.startswith(site + "/"):
            route.continue_()
            return
        if request.method != "GET":
            others.append(f"{request.method} {request.url}")
        route.abort()

    try:
        with browser.new_context() as context:
            # Both before the page opens, or a view could reach the site and be counted.
            context.add_init_script(RECORDER)
            context.route("**/*", only_load)
            page = context.new_page()
            response = page.goto(site + view.page)
            if not response.ok:
                return f"{view.page} answered {response.status}"
            sent = page.evaluate("window.sentViews")
    except Error as error:
        return f"{view.page} couldn't be checked: {error.message}"
    # This browser has no label and comes from no site, so only one word is right.
    expected = [[view.address, UNKNOWN]]
    if sent == expected and not others:
        return None
    return f"{view.page} should send only {expected}, but it sent {sent + others}"


def main() -> None:
    failures = []
    for name, check in (
        ("The site can save a view", check_counting),
        ("Each page sends its view", check_pages),
    ):
        problems = check(SITE)
        print(f"{name}: {'FAILED' if problems else 'yes'}", flush=True)
        failures += problems
    if failures:
        sys.exit("\n".join(failures))


if __name__ == "__main__":
    main()
