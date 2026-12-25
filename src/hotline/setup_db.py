"""Creates or updates the shared record: `uv run python -m hotline.setup_db`.

With `--check` it only says whether the record matches schema.sql, and changes nothing.
"""

import argparse
import sys

import psycopg
from dotenv import load_dotenv

from hotline import record


def check() -> None:
    """Exit with an error that names the fix, unless the record matches schema.sql."""
    try:
        differences = record.schema_differences()
    except psycopg.Error as error:
        sys.exit(
            f"Could not check the record ({type(error).__name__}). "
            "Check that DATABASE_URL is set and reachable."
        )
    if differences:
        sys.exit(
            "The live database doesn't match this checkout's schema.sql, so visits and "
            f"calls may not be counted. Missing or different: {', '.join(differences)}. "
            "If this checkout has everything in origin/main, run "
            "`uv run python -m hotline.setup_db`. If it doesn't, update it first."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="hotline.setup_db", description="Create or update the shared record."
    )
    parser.add_argument(
        "--check", action="store_true", help="compare only, change nothing"
    )
    only_check = parser.parse_args().check

    load_dotenv(".env.local")
    if only_check:
        check()
        print("The record is up to date.")
        return
    try:
        record.apply_schema()
    except psycopg.Error as error:
        sys.exit(
            f"Could not set up the record ({type(error).__name__}). "
            "Check that DATABASE_URL is set and reachable."
        )
    print("The record is set up.")


if __name__ == "__main__":
    main()
