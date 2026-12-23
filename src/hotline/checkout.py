"""Takes payment for a minute pack through Stripe Checkout, in test mode only.

Only the site uses this. The agent never takes payment and doesn't install Stripe.
"""

from __future__ import annotations

import json
import os

import stripe

from hotline import allowance

# Marks the checkouts that are ours, since the Stripe account may sell other things and
# would tell our webhook about those too.
OFFER = "hotline-minute-pack"


class CheckoutError(Exception):
    """Stripe could not start a checkout. The message is safe to log."""


class BadSignatureError(Exception):
    """A notification that Stripe did not sign."""


def is_open() -> bool:
    """Whether the keys are here and are test keys. Only Cole switches Stripe to live."""
    # Hosted Checkout doesn't use the publishable key, but a live one means that someone
    # is setting up real payments.
    return bool(
        os.environ.get("STRIPE_SECRET_KEY", "").startswith(("sk_test_", "rk_test_"))
        and os.environ.get("STRIPE_WEBHOOK_SECRET")
        and (os.environ.get("STRIPE_PUBLISHABLE_KEY") or "pk_test_").startswith(
            "pk_test_"
        )
    )


def _metadata() -> dict[str, str]:
    # With the environment, so that a preview's checkout never becomes a pack in
    # production, where the webhook hears of both.
    return {"offer": OFFER, "environment": os.environ.get("VERCEL_ENV", "development")}


def start(success_url: str, cancel_url: str) -> str:
    """Start a checkout and return the address of its page on Stripe.

    Check is_open first.
    """
    client = stripe.StripeClient(
        os.environ["STRIPE_SECRET_KEY"],
        http_client=stripe.RequestsClient(timeout=10),
    )
    try:
        session = client.v1.checkout.sessions.create(
            {
                "mode": "payment",
                # A card is paid by the time the checkout completes. Other methods can
                # settle, or fail, days later.
                "payment_method_types": ["card"],
                "line_items": [
                    {
                        "quantity": 1,
                        "price_data": {
                            "currency": "usd",
                            "unit_amount": allowance.PACK_PRICE_CENTS,
                            "product_data": {
                                "name": f"AI Coding Hotline: {allowance.PACK_SECONDS // 60}"
                                " more minutes (test, no real money)"
                            },
                        },
                    }
                ],
                "metadata": _metadata(),
                "success_url": success_url,
                "cancel_url": cancel_url,
            }
        )
    except stripe.StripeError as error:
        # Only the class name: the message can repeat part of the key.
        raise CheckoutError(type(error).__name__) from None
    if session.livemode or not session.url:
        raise CheckoutError("not a test-mode checkout page")
    return session.url


def paid_session(body: bytes, signature: str | None) -> str | None:
    """Return the id of the checkout this notification says was paid for a pack.

    None for any other event. Raises BadSignatureError if Stripe didn't send it.
    """
    try:
        stripe.Webhook.construct_event(
            body, signature, os.environ["STRIPE_WEBHOOK_SECRET"]
        )
    except (stripe.SignatureVerificationError, ValueError):
        raise BadSignatureError from None
    event = json.loads(body)
    session = event["data"]["object"]
    ours = (
        event["type"] == "checkout.session.completed"
        and event["livemode"] is False
        and session["livemode"] is False
        and session["payment_status"] == "paid"
        and (session.get("metadata") or {}) == _metadata()
    )
    return session["id"] if ours else None
