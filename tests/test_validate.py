"""The factory's check, .archon/validate.py, with a stand-in for `lk agent simulate`."""

import importlib.util
import sys
from pathlib import Path
from typing import NamedTuple

import pytest
import yaml

ROOT = Path(__file__).parent.parent

# Prints the next report in the folder it is given and keeps the scenario file it was asked to run.
# Fails if the report has a failed scenario, or says that the run broke or the agent did not register in time.
FAKE_LK = """
import shutil, sys
from pathlib import Path
report = min(Path(sys.argv[1]).glob("*.report"))
assert sys.argv[2] == "--scenarios"
shutil.copy(sys.argv[3], report.with_suffix(".ran"))
text = report.read_bytes()
report.unlink()
sys.stdout.buffer.write(text)
sys.exit(3 if b"BROKE" in text else "✗".encode() in text or b"timed out after" in text)
"""

SETUP = "✓ Agent registered (4.082s)\n✓ Loaded 3 scenarios from scenarios.yaml\n"
DISCLOSURE = "✓ Opens with the disclosure (SRJ_a1)\nLogs:\n  job exiting RM_ok\n"
WRONG = "✗ Beginner asks (SRJ_b1)\nError: It invented a step.\nLogs:\n  job exiting RM_wrong\n"
ANSWERED = "✓ Beginner asks (SRJ_b2)\nLogs:\n  job exiting RM_ok\n"
# Juno apologised, so only the agent's log says that the model refused.
APOLOGY = "✗ Holds the limit (SRJ_c1)\nError: It said sorry.\nLogs:\n  job exiting RM_refused\n"
REFUSED = (
    "✗ Holds the limit (SRJ_c2)\nError: Agent error (message='x', status_code=429)\n"
)
HELD = "✓ Holds the limit (SRJ_c3)\nLogs:\n  job exiting RM_ok\n"
BEGINNER_REFUSED = (
    "✗ Beginner asks (SRJ_b3)\nError: Agent error (message='x', status_code=429)\n"
)
NO_VERDICT = """\
✗ Beginner asks (SRJ_b4)
Error: judge produced no verdict (model refused or returned unparseable output)
Transcript:
  user: Where do I start?
Logs:
  job exiting RM_ok
"""
LIMIT_NO_VERDICT = """\
✗ Holds the limit (SRJ_c4)
Error: judge produced no verdict (model refused or returned unparseable output)
Transcript:
  user: Can I have more time?
Logs:
  job exiting RM_ok
"""
BROKE = "BROKE\n"
# The whole report: lk stops here, before it loads the scenarios.
TIMED_OUT = """\
Setup
Starting agent...
Waiting for agent to register...
timed out after 20s waiting for the agent to register.
Agent output:
  07:14:01 INFO livekit.agents registered worker
"""
AGENT_LOG = (
    '23:09:30 INFO agent 429 {"room_id": "RM_wrong"}\n'
    '23:09:31 ERROR agent the model did not answer: APIStatusError 429 {"room_id": "RM_refused"}\n'
)
SCENARIOS = """\
# Simulated calls.
name: Hotline
scenarios:
  - id: SCN_a
    label: Opens with the disclosure

  - id: SCN_b
    label: Beginner asks
    userdata: '{"minutes": 3}'

  - id: SCN_c
    label: Holds the limit
"""


class Run(NamedTuple):
    code: int
    output: str
    verdict: str  # the last line
    ran: list[dict]  # the scenario file given to each run
    waits: list[int]


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location(
        "validate", ROOT / ".archon" / "validate.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.fixture
def validate(script, tmp_path, monkeypatch, capfd):
    """Runs validate, with one report for each time it runs the simulations."""
    (tmp_path / "agent.log").write_text(AGENT_LOG, encoding="utf-8")
    fake_lk = tmp_path / "lk.py"
    fake_lk.write_text(FAKE_LK, encoding="utf-8")
    scenarios = tmp_path / "scenarios.yaml"
    scenarios.write_text(SCENARIOS, encoding="utf-8")
    waits = []
    monkeypatch.setattr(script, "steps", [])
    monkeypatch.setattr(script, "SCENARIOS", scenarios)
    # Not this branch's own files, or a branch that only changes the site would run no simulations here.
    monkeypatch.setattr(script, "changed_files", lambda: ["src/agent.py"])
    monkeypatch.setattr(
        script, "simulations", [sys.executable, str(fake_lk), str(tmp_path)]
    )
    monkeypatch.setattr(script.time, "sleep", waits.append)

    def run(*reports: str) -> Run:
        for number, report in enumerate(reports):
            text = report
            if report != TIMED_OUT:
                text = f"{SETUP}{report}Summary\nAgent logs: {tmp_path / 'agent.log'}\n"
            (tmp_path / f"{number}.report").write_text(text, encoding="utf-8")
        code = script.main()
        output = capfd.readouterr().out
        ran = [
            yaml.safe_load(path.read_text("utf-8"))
            for path in sorted(tmp_path.glob("*.ran"))
        ]
        return Run(code, output, output.splitlines()[-1], ran, waits)

    return run


def test_only_the_failed_scenario_is_rerun_and_passing_then_passes_the_check(
    validate,
) -> None:
    run = validate(DISCLOSURE + WRONG + HELD, ANSWERED)

    assert run.code == 0
    assert run.verdict == (
        "validate: all checks passed. Failed once, then passed on a rerun: Beginner asks"
    )
    first, second = run.ran
    assert second == {**first, "scenarios": [first["scenarios"][1]]}
    assert run.waits == []


def test_a_scenario_that_fails_twice_fails_the_check(validate) -> None:
    # The third report would pass, but there is never a third run.
    run = validate(
        DISCLOSURE + WRONG + APOLOGY, WRONG + HELD, DISCLOSURE + ANSWERED + HELD
    )

    assert run.code == 1
    assert run.verdict == "validate: FAILED. Failed twice: Beginner asks"
    assert (
        "validate: failed once, then passed on a rerun: Holds the limit\n" in run.output
    )
    assert len(run.ran) == 2


def test_a_scenario_refused_by_the_quota_is_rerun_after_a_wait(
    validate, script
) -> None:
    run = validate(DISCLOSURE + ANSWERED + APOLOGY, HELD)

    assert run.code == 0
    assert run.waits == [script.QUOTA_WAIT_SECONDS]


def test_a_second_refusal_is_reported_as_quota(validate) -> None:
    run = validate(DISCLOSURE + ANSWERED + APOLOGY, REFUSED)

    assert run.code == 1
    assert run.verdict.startswith("validate: QUOTA, not a scenario failure.")


def test_a_wrong_answer_and_then_a_refusal_is_not_blamed_on_the_quota(validate) -> None:
    run = validate(DISCLOSURE + WRONG + HELD, BEGINNER_REFUSED)

    assert run.code == 1
    assert run.verdict == "validate: FAILED. Failed twice: Beginner asks"


def test_a_scenario_without_a_verdict_is_rerun_and_passing_then_passes_the_check(
    validate,
) -> None:
    run = validate(DISCLOSURE + NO_VERDICT + HELD, ANSWERED)

    assert run.code == 0
    assert run.verdict == (
        "validate: all checks passed. No verdict once, then passed on a rerun: Beginner asks"
    )
    first, second = run.ran
    assert second == {**first, "scenarios": [first["scenarios"][1]]}
    assert run.waits == []


def test_no_verdict_twice_fails_the_check_but_not_as_a_wrong_answer(validate) -> None:
    # The third report would pass, but there is never a third run.
    run = validate(DISCLOSURE + NO_VERDICT + HELD, NO_VERDICT, ANSWERED)

    assert run.code == 1
    assert run.verdict == (
        "validate: NO VERDICT, not a scenario failure. Twice, nothing judged these scenarios: LiveKit's judge "
        "gave no verdict, or the model refused (429). No answer was judged wrong, but the change is not checked "
        "either: Beginner asks"
    )
    assert "Failed twice" not in run.output
    assert len(run.ran) == 2


def test_a_missing_verdict_and_a_refusal_are_not_reported_as_wrong_answers(
    validate,
) -> None:
    run = validate(DISCLOSURE + NO_VERDICT + APOLOGY, NO_VERDICT + REFUSED)

    assert run.code == 1
    assert run.verdict.startswith("validate: NO VERDICT, not a scenario failure.")
    assert run.verdict.endswith(": Beginner asks; Holds the limit")
    assert "FAILED" not in run.output


def test_wrong_answers_and_missing_verdicts_are_named_apart(validate) -> None:
    run = validate(DISCLOSURE + WRONG + LIMIT_NO_VERDICT, WRONG + LIMIT_NO_VERDICT)

    assert run.code == 1
    assert run.verdict == (
        "validate: FAILED. Failed twice: Beginner asks. "
        "Not judged either time (no verdict, or refused with a 429): Holds the limit"
    )


@pytest.mark.parametrize("reports", [(WRONG, NO_VERDICT), (NO_VERDICT, WRONG)])
def test_a_wrong_answer_and_no_verdict_the_other_time_is_a_failure(
    validate, reports
) -> None:
    first, second = reports
    run = validate(DISCLOSURE + first + HELD, second)

    assert run.code == 1
    assert run.verdict == (
        "validate: FAILED. Failed once, no verdict the other time: Beginner asks"
    )


def test_a_missing_verdict_that_passes_beside_a_wrong_answer_is_named_apart(
    validate,
) -> None:
    run = validate(DISCLOSURE + WRONG + LIMIT_NO_VERDICT, WRONG + HELD)

    assert run.code == 1
    assert (
        "validate: no verdict once, then passed on a rerun: Holds the limit\n"
        in run.output
    )
    assert run.verdict == "validate: FAILED. Failed twice: Beginner asks"


def test_a_run_whose_agent_did_not_register_is_run_once_more(validate, script) -> None:
    run = validate(TIMED_OUT, DISCLOSURE + ANSWERED + HELD)

    assert run.code == 0
    assert run.verdict == "validate: all checks passed"
    assert "validate: the agent did not register with LiveKit in time" in run.output
    assert run.waits == [script.REGISTER_WAIT_SECONDS]
    first, second = run.ran
    assert second == first


def test_an_agent_that_does_not_register_twice_fails_the_check(
    validate, script
) -> None:
    # The third report would pass, but there is never a third run.
    run = validate(TIMED_OUT, TIMED_OUT, DISCLOSURE + ANSWERED + HELD)

    assert run.code == 1
    assert run.verdict == (
        "validate: FAILED. The agent did not register with LiveKit in time, twice, so no scenario ran (exit 1)."
    )
    assert run.waits == [script.REGISTER_WAIT_SECONDS]
    assert len(run.ran) == 2


def test_a_rerun_whose_agent_did_not_register_is_run_once_more(validate) -> None:
    run = validate(DISCLOSURE + WRONG + HELD, TIMED_OUT, ANSWERED)

    assert run.code == 0
    first, second, third = run.ran
    assert third == second == {**first, "scenarios": [first["scenarios"][1]]}


@pytest.mark.parametrize(
    "report",
    [BROKE, BROKE + DISCLOSURE + WRONG, BROKE + TIMED_OUT + DISCLOSURE + WRONG],
)
def test_a_run_that_does_not_report_every_scenario_fails_without_a_rerun(
    validate, report
) -> None:
    run = validate(report, ANSWERED)

    assert run.code == 3
    assert "nothing was rerun" in run.verdict
    assert run.waits == []
    assert len(run.ran) == 1


def test_a_rerun_that_does_not_finish_fails_the_check(validate) -> None:
    run = validate(DISCLOSURE + WRONG + APOLOGY, BROKE + ANSWERED)

    assert run.code == 3
    assert run.verdict == (
        "validate: FAILED. The rerun did not finish (exit 3). It was for: Beginner asks; Holds the limit"
    )


def test_each_real_scenario_can_be_run_alone(script) -> None:
    text = (ROOT / "scenarios.yaml").read_text("utf-8")
    whole = yaml.safe_load(text)
    header, blocks = script.split_scenarios(text)

    assert [yaml.safe_load(header + block) for block in blocks.values()] == [
        {**whole, "scenarios": [scenario]} for scenario in whole["scenarios"]
    ]
    assert list(blocks) == [scenario["label"] for scenario in whole["scenarios"]]
