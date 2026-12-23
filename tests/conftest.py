import pixeltable_pgserver
import psycopg
import pytest

from hotline import record


@pytest.fixture(scope="session")
def postgres(tmp_path_factory):
    """A real Postgres of our own. No test needs a live database."""
    server = pixeltable_pgserver.get_server(
        tmp_path_factory.mktemp("postgres"), cleanup_mode="stop"
    )
    yield server.get_uri()
    server.cleanup()


@pytest.fixture
def db(postgres, monkeypatch):
    """The shared record, set up and empty, with DATABASE_URL pointing at it."""
    monkeypatch.setenv("DATABASE_URL", postgres)
    record.apply_schema()
    with psycopg.connect(postgres, autocommit=True) as conn:
        conn.execute("truncate callers, calls, answer_sources, funnel_events")
        yield conn
