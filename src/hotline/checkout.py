"""Takes payment for a minute pack through Stripe Checkout, in test mode only.

Only the site uses this. The agent never takes payment and doesn't install Stripe.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import stripe

from hotline import allowance

# Marks the checkouts that are ours, since the Stripe account may sell other things and
# would tell our webhook about those too.
OFFER = "hotline-minute-pack"


class CheckoutError(Exception):
    """Stripe could not start or look up a checkout. The message is safe to log."""


class BadSignatureError(Exception):
    """A notification that Stripe did not sign."""


@dataclass(frozen=True)
class Notification:
    """What Stripe says happened to the payment for one of our packs."""

    session_id: str
    returned: bool  # Refunded, even in part, or disputed. Otherwise it was paid.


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


def _is_ours(metadata: dict | None) -> bool:
    return (metadata or {}) == _metadata()


def _client() -> stripe.StripeClient:
    return stripe.StripeClient(
        os.environ["STRIPE_SECRET_KEY"],
        http_client=stripe.RequestsClient(timeout=10),
    )


def start(success_url: str, cancel_url: str) -> str:
    """Start a checkout and return the address of its page on Stripe.

    Check is_open first.
    """
    try:
        session = _client().v1.checkout.sessions.create(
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


def read_notification(body: bytes, signature: str | None) -> Notification | None:
    """Return what this notification says about a pack's payment.

    None if it isn't about one. Raises BadSignatureError if Stripe didn't send it, and
    CheckoutError if Stripe can't be asked which checkout was refunded or disputed.
    """
    try:
        stripe.Webhook.construct_event(
            body, signature, os.environ["STRIPE_WEBHOOK_SECRET"]
        )
    except (stripe.SignatureVerificationError, ValueError):
        raise BadSignatureError from None
    event = json.loads(body)
    subject = event["data"]["object"]
    if event["livemode"] is not False or subject.get("livemode") is not False:
        return None
    if event["type"] == "checkout.session.completed":
        if subject["payment_status"] == "paid" and _is_ours(subject.get("metadata")):
            return Notification(subject["id"], returned=False)
    elif event["type"] in ("charge.refunded", "charge.dispute.created"):
        session_id = _find_our_session(subject.get("payment_intent"))
        if session_id:
            return Notification(session_id, returned=True)
    return None


def _find_our_session(payment_intent: str | None) -> str | None:
    """Return the pack's checkout that this payment was made in, if there is one.

    Charges and disputes don't carry the checkout's id or metadata, so Stripe is asked.
    """
    if not payment_intent:  # Without it, Stripe would list every checkout.
        return None
    try:
        sessions = _client().v1.checkout.sessions.list(
            {"payment_intent": payment_intent}
        )
    except stripe.StripeError as error:
        raise CheckoutError(type(error).__name__) from None
    for session in sessions.data:
        # As a dict, because Stripe's own objects never equal one.
        if _is_ours(session.to_dict().get("metadata")):
            return session.id
    return None
