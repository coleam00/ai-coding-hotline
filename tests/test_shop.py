"""The site's minute pack: the offer, the checkout, Stripe's notification and the code."""

import hashlib
import hmac
import json
import re
import time
from types import SimpleNamespace

import app as site
import pytest

from hotline import checkout, record

NO_DATABASE = "postgresql://u:hunter2@127.0.0.1:1/db"
SECRET = "whsec_test"
SESSION = "cs_test_a1B2"
KEYS = {
    "STRIPE_SECRET_KEY": "sk_test_1",
    "STRIPE_PUBLISHABLE_KEY": "pk_test_1",
    "STRIPE_WEBHOOK_SECRET": SECRET,
}


@pytest.fixture
def client(monkeypatch):
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("VERCEL_ENV", "production")
    return site.app.test_client()


@pytest.fixture
def stripe(monkeypatch):
    """Stands in for creating a session, the one call that needs Stripe's network."""
    fake = SimpleNamespace(
        created=[],
        session=SimpleNamespace(livemode=False, url="https://checkout.stripe.com/x"),
        error=None,
    )

    def create(params):
        fake.created.append(params)
        if fake.error:
            raise fake.error
        return fake.session

    sessions = SimpleNamespace(create=create)
    client = SimpleNamespace(
        v1=SimpleNamespace(checkout=SimpleNamespace(sessions=sessions))
    )
    monkeypatch.setattr(checkout.stripe, "StripeClient", lambda *a, **kw: client)
    return fake


def paid_event(**changes) -> dict:
    session = {
        "id": SESSION,
        "object": "checkout.session",
        "livemode": False,
        "payment_status": "paid",
        "metadata": {"offer": checkout.OFFER, "environment": "production"},
    }
    return {
        "id": "evt_1",
        "object": "event",
        "type": changes.pop("type", "checkout.session.completed"),
        "livemode": changes.pop("event_livemode", False),
        "data": {"object": session | changes},
    }


def notify(client, event, secret=SECRET, at=None):
    """Send an event the way Stripe does, signed."""
    body = json.dumps(event)
    at = at or int(time.time())
    signed = hmac.new(secret.encode(), f"{at}.{body}".encode(), hashlib.sha256)
    return client.post(
        "/stripe/webhook",
        data=body,
        headers={"Stripe-Signature": f"t={at},v1={signed.hexdigest()}"},
    )


def sold(db) -> tuple[int, int]:
    """Packs sold, and checkouts counted."""
    packs = db.execute("select count(*) from purchases").fetchone()[0]
    return packs, record.read_metrics(site.SINCE)["checkouts"]


def bought(client):
    return client.get(f"/bought?session_id={SESSION}")


def test_the_offer_shows_both_tiers_and_that_it_is_a_test(client) -> None:
    page = client.get("/pricing").text

    for text in ("30 minutes of calls a day", "120 more minutes", "$9", "30 days"):
        assert text in page
    assert "This is a test. No real money is taken" in page
    assert 'action="/checkout"' in page


def test_a_visitor_is_sent_to_stripe_and_back_over_https(client, stripe) -> None:
    response = client.post(
        "/checkout",
        headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "hotline.example"},
    )

    assert (response.status_code, response.location) == (303, stripe.session.url)
    [params] = stripe.created
    assert params["success_url"] == (
        "https://hotline.example/bought?session_id={CHECKOUT_SESSION_ID}"
    )
    assert params["cancel_url"] == "https://hotline.example/pricing"
    assert params["line_items"][0]["price_data"]["unit_amount"] == 900


@pytest.mark.parametrize(
    "keys",
    [
        {"STRIPE_SECRET_KEY": "sk_live_1"},
        {"STRIPE_SECRET_KEY": "rk_live_1"},
        {"STRIPE_PUBLISHABLE_KEY": "pk_live_1"},
        {"STRIPE_WEBHOOK_SECRET": ""},
        dict.fromkeys(KEYS, ""),
    ],
)
def test_without_test_keys_checkout_is_closed(
    client, stripe, monkeypatch, keys
) -> None:
    for name, value in keys.items():
        monkeypatch.setenv(name, value)

    page = client.get("/pricing")
    assert page.status_code == 200
    assert "Checkout isn't open yet." in page.text
    assert "<form" not in page.text.lower()
    assert client.post("/checkout").status_code == 503
    assert notify(client, paid_event()).status_code == 503
    assert stripe.created == []


def test_the_publishable_key_is_optional(client, monkeypatch) -> None:
    monkeypatch.setenv("STRIPE_PUBLISHABLE_KEY", "")
    assert checkout.is_open()


@pytest.mark.parametrize("problem", ["error", "live"])
def test_a_checkout_that_cannot_start_says_so(client, stripe, caplog, problem) -> None:
    if problem == "error":
        stripe.error = checkout.stripe.AuthenticationError("bad key sk_test_1")
    else:
        stripe.session.livemode = True

    response = client.post("/checkout")

    assert response.status_code == 502
    assert "Please try again in a minute" in response.text
    assert "sk_test_1" not in caplog.text


def test_the_buyer_sees_the_code_once_stripe_confirms(db, client) -> None:
    waiting = bought(client)
    assert "Confirming your payment" in waiting.text
    assert 'http-equiv="refresh"' in waiting.text

    assert notify(client, paid_event()).status_code == 200

    page = bought(client)
    [code] = db.execute("select code from purchases").fetchone()
    assert re.search(r'class="code">(\d+)<', page.text)[1] == code
    assert 'http-equiv="refresh"' not in page.text
    assert page.headers["Cache-Control"] == "no-store"
    assert page.headers["Referrer-Policy"] == "no-referrer"
    assert sold(db) == (1, 1)


def test_a_repeated_notification_changes_nothing(db, client) -> None:
    notify(client, paid_event())
    first = bought(client).text

    assert notify(client, paid_event()).status_code == 200

    assert bought(client).text == first
    assert sold(db) == (1, 1)


@pytest.mark.parametrize(
    "event",
    [
        paid_event(type="checkout.session.expired", payment_status="unpaid"),
        paid_event(type="payment_intent.payment_failed"),
        paid_event(payment_status="unpaid"),
        paid_event(livemode=True),
        paid_event(event_livemode=True),
        paid_event(metadata={}),
        paid_event(metadata=None),
        paid_event(metadata={"offer": checkout.OFFER, "environment": "preview"}),
    ],
    ids=[
        "cancelled",
        "failed",
        "unpaid",
        "live",
        "live event",
        "other product",
        "no metadata",
        "other environment",
    ],
)
def test_anything_but_our_paid_test_checkout_gives_no_code(db, client, event) -> None:
    assert notify(client, event).status_code == 200

    assert "Confirming your payment" in bought(client).text
    assert sold(db) == (0, 0)


def test_a_notification_stripe_did_not_sign_is_refused(db, client) -> None:
    assert notify(client, paid_event(), secret="whsec_guess").status_code == 400
    assert notify(client, paid_event(), at=int(time.time()) - 999).status_code == 400
    assert client.post("/stripe/webhook", json=paid_event()).status_code == 400
    assert client.post("/stripe/webhook", data=b"\xff").status_code == 400

    assert sold(db) == (0, 0)


def test_stripe_is_asked_to_try_again_when_the_record_is_down(
    client, monkeypatch, caplog
) -> None:
    monkeypatch.setenv("DATABASE_URL", NO_DATABASE)

    assert notify(client, paid_event()).status_code == 503
    assert bought(client).status_code == 200
    for private in ("hunter2", SESSION):
        assert private not in caplog.text


@pytest.mark.parametrize("session", ["", "cs_live_a1", "cs_test_", "cs_test_a'--"])
def test_the_code_page_needs_a_test_checkout(client, session) -> None:
    assert (
        client.get("/bought", query_string={"session_id": session}).status_code == 404
    )


def test_only_production_counts_views_and_sales(db, client, monkeypatch) -> None:
    assert client.post("/paywall-view").status_code == 204
    monkeypatch.setenv("VERCEL_ENV", "preview")
    assert client.post("/paywall-view").status_code == 204
    preview = {"offer": checkout.OFFER, "environment": "preview"}
    notify(client, paid_event(metadata=preview))

    assert record.read_metrics(site.SINCE)["paywall_views"] == 1
    assert sold(db) == (1, 0)
