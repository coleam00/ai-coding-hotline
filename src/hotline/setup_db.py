"""Creates or updates the shared record: `uv run python -m hotline.setup_db`."""

import sys

import psycopg
from dotenv import load_dotenv

from hotline import record


def main() -> None:
    load_dotenv(".env.local")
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
