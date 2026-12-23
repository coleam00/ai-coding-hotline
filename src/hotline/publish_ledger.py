"""Publishes what the hotline has cost: `uv run python -m hotline.publish_ledger <export>`.

The export is written by the program that runs the hotline, outside this repository. It
also holds private figures, so only read_export's three fields are ever taken from it, and
nothing here prints or logs what it contains.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from hotline import record
from hotline.record import SpendRefusedError


def read_export(path: Path) -> record.Spend:
    try:
        export = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    except ValueError:  # Not UTF-8 or not JSON. The error itself holds the content.
        raise SpendRefusedError("the export is not readable JSON") from None
    return record.Spend(
        at=_time(_field(export, "at")),
        factory_usd=_dollars(export, "factory_api_equivalent", "total"),
        livekit_estimate_usd=_dollars(export, "livekit", "estimate"),
    )


def _field(export: object, *path: str) -> object:
    value = export
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise SpendRefusedError(f"{'.'.join(path)} is missing")
        value = value[key]
    return value


def _dollars(export: object, *path: str) -> Decimal:
    value = _field(export, *path)
    # NaN and Infinity are the only floats: read_export parses the rest as Decimal.
    if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
        raise SpendRefusedError(f"{'.'.join(path)} is not a number")
    # Checked before rounding, which fails on a number too long to be an amount.
    if 0 < value < 10**9:
        amount = Decimal(value).quantize(Decimal("0.01"))
        # The exporting program writes 0 when it fails to collect a figure.
        if amount > 0:
            return amount
    raise SpendRefusedError(f"{'.'.join(path)} is not a plausible amount")


def _time(value: object) -> datetime:
    try:
        # The export's time has no offset: it is this machine's local time.
        at = datetime.fromisoformat(value).astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError, OSError):
        raise SpendRefusedError("at is not a date and time") from None
    if at > datetime.now(timezone.utc):
        raise SpendRefusedError("at is in the future")
    return at


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="hotline.publish_ledger",
        description="Publish the spending figures in an export to the site's ledger.",
    )
    parser.add_argument("export", type=Path, help="the export file, a JSON file")
    parser.add_argument(
        "--correction",
        action="store_true",
        help="accept a figure lower than the last published one (never schedule this)",
    )
    args = parser.parse_args()

    load_dotenv(".env.local")
    try:
        published = record.save_spend(read_export(args.export), args.correction)
    except SpendRefusedError as error:
        sys.exit(f"Nothing was published: {error}.")
    except OSError as error:
        sys.exit(
            f"Nothing was published: can't read the export ({type(error).__name__})."
        )
    except psycopg.Error as error:
        sys.exit(
            f"Nothing was published: can't use the record ({type(error).__name__}). "
            "Check that DATABASE_URL is set and reachable, and that hotline.setup_db "
            "has run."
        )
    print(
        "Published the figures."
        if published
        else "These figures are already published."
    )


if __name__ == "__main__":
    main()
