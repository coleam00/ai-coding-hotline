"""Prints the hotline's numbers: `uv run python -m hotline.metrics --since <date>`.

schema.sql defines what each number means. After the numbers, this exits with an error if
the database doesn't match schema.sql, because then some may not have been counted.
"""

import argparse
import json
import sys
from datetime import datetime, timezone

import psycopg
from dotenv import load_dotenv

from hotline import record, setup_db


def iso_date(text: str) -> datetime:
    date = datetime.fromisoformat(text)
    return date if date.tzinfo else date.replace(tzinfo=timezone.utc)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="hotline.metrics", description="Print the hotline's numbers as JSON."
    )
    parser.add_argument(
        "--since",
        type=iso_date,
        required=True,
        help="count from this ISO date or datetime on (UTC unless it says otherwise)",
    )
    since = parser.parse_args().since

    load_dotenv(".env.local")
    try:
        metrics = record.read_metrics(since)
    except psycopg.Error as error:
        sys.exit(
            f"Could not read the record ({type(error).__name__}). Check that "
            "DATABASE_URL is set and reachable, and that hotline.setup_db has run."
        )
    print(json.dumps(metrics, indent=2))
    setup_db.check()


if __name__ == "__main__":
    main()
