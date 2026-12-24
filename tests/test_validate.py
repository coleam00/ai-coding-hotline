"""The factory's check, .archon/validate.py, with a stand-in for `lk agent simulate`."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / ".archon" / "validate.py"

# Prints the next report in the folder it is given, and fails if the report has a failure.
FAKE_LK = """
import sys
from pathlib import Path
report = min(Path(sys.argv[1]).glob("*.report"))
text = report.read_bytes()
report.unlink()
sys.stdout.buffer.write(text)
sys.exit("✗".encode() in text)
"""

PASSED = "✓ Opens with the disclosure\nLogs:\n  job exiting RM_ok\n"
WRONG = "✗ Beginner asks\nError: It invented a step.\nLogs:\n  job exiting RM_wrong\n"
# Juno apologised, so only the agent's log says that the model refused.
APOLOGY = "✗ Holds the limit\nError: It said sorry.\nLogs:\n  job exiting RM_refused\n"
REFUSED = "✗ Stops a card\nError: Agent error (message='x', status_code=429)\n"
AGENT_LOG = (
    '23:09:30 INFO agent 429 {"room_id": "RM_wrong"}\n'
    '23:09:31 ERROR agent the model did not answer: APIStatusError 429 {"room_id": "RM_refused"}\n'
)


@pytest.fixture
def validate(tmp_path, monkeypatch, capfd):
    """Runs validate against these reports, and gives its exit code, its last line and how
    many reports it left unread."""
    spec = importlib.util.spec_from_file_location("validate", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    (tmp_path / "agent.log").write_text(AGENT_LOG, encoding="utf-8")
    fake_lk = tmp_path / "lk.py"
    fake_lk.write_text(FAKE_LK, encoding="utf-8")
    monkeypatch.setattr(script, "steps", [])
    monkeypatch.setattr(
        script, "simulations", [sys.executable, str(fake_lk), str(tmp_path)]
    )
    monkeypatch.setattr(script, "QUOTA_WAIT_SECONDS", 0)

    def run(*reports: str) -> tuple[int, str, int]:
        for number, report in enumerate(reports):
            text = f"{report}Summary\nAgent logs: {tmp_path / 'agent.log'}\n"
            (tmp_path / f"{number}.report").write_text(text, encoding="utf-8")
        code = script.main()
        last_line = capfd.readouterr().out.splitlines()[-1]
        return code, last_line, len(list(tmp_path.glob("*.report")))

    return run


def test_a_run_refused_by_the_quota_is_tried_once_more(validate) -> None:
    code, last_line, unread = validate(PASSED + APOLOGY + REFUSED, PASSED)

    assert (code, unread) == (0, 0)
    assert last_line == "validate: all checks passed"


def test_a_second_refusal_is_reported_as_quota(validate) -> None:
    code, last_line, unread = validate(APOLOGY, REFUSED, PASSED)

    assert (code, unread) == (1, 1)
    assert last_line.startswith("validate: QUOTA, not a scenario failure.")


def test_a_wrong_answer_is_a_failure_even_beside_a_refusal(validate) -> None:
    code, last_line, unread = validate(APOLOGY + WRONG, PASSED)

    assert (code, unread) == (1, 1)
    assert last_line.startswith("validate: FAILED at ")
