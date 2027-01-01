"""The factory's validate_command: ruff, pytest, then the text simulations in scenarios.yaml.

Why a script: the factory checks a change in folders deep inside the Archon home, and on Windows a virtualenv
inside such a folder puts LiveKit's native library past the 260-character path limit, so it cannot load
(2026-12-21, PR #12). The virtualenv therefore lives at a short path outside the tree, one per checkout folder
so checks running side by side never share one: C:/sv/<hash> on Windows, the default .venv elsewhere.

A scenario that fails, or that LiveKit's judge gives no verdict on, is run once more, alone. The check fails if it
doesn't pass then. A missing verdict is reported as that, not as a wrong answer.
A run whose agent did not register with LiveKit in time is run once more too.
A change that only touches the site, docs, tests, CI or factory policy skips the simulations.
Simulations share the model's quota with real callers. README.md, "Simulations", has the numbers.
"""

import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

root = Path(__file__).resolve().parent.parent
env = dict(os.environ)
if os.name == "nt":
    env["UV_PROJECT_ENVIRONMENT"] = (
        "C:/sv/" + hashlib.sha1(str(root).lower().encode()).hexdigest()[:10]
    )


def tool(name: str) -> str:
    """The tool wherever it is installed: PATH first, then the usual Windows install folders."""
    import glob
    import shutil

    found = shutil.which(name)
    if found:
        return found
    home = Path.home()
    for pat in (
        home / ".local" / "bin" / f"{name}.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Microsoft"
        / "WinGet"
        / "Links"
        / f"{name}.exe",
        Path(os.environ.get("LOCALAPPDATA", ""))
        / "Microsoft"
        / "WinGet"
        / "Packages"
        / "LiveKit.LiveKitCLI_*"
        / f"{name}.exe",
    ):
        hits = glob.glob(str(pat))
        if hits:
            return hits[0]
    return name


SCENARIOS = root / "scenarios.yaml"
# LiveKit's default is 15. At 5, one run uses about 7% of the quota, and the project-wide limit of 30
# simulations at once still has room for several runs.
CONCURRENCY = 5
# LiveKit counts the quota over the last 60 seconds.
QUOTA_WAIT_SECONDS = 60
# lk gives the agent 20 seconds to register and has no option to change that. A busy machine can take longer,
# so wait for the load to pass.
REGISTER_WAIT_SECONDS = 30

steps = [
    [tool("uv"), "sync", "--dev", "--quiet"],
    [tool("uv"), "run", "ruff", "check", "."],
    [tool("uv"), "run", "pytest", "-q"],
]
simulations = [
    *(tool("lk"), "agent", "simulate", "text"),
    *("--concurrency", str(CONCURRENCY), "--yes"),
]


def run(cmd: list[str]) -> int:
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=root, env=env).returncode


def split_scenarios(text: str) -> tuple[str, dict[str, str]]:
    """What comes before the first scenario in a scenario file, and each scenario's own text by its label."""
    header, *blocks = re.split(r"^(?=  - id:)", text, flags=re.M)
    return header, {
        re.search(r"^    label: (.+)$", block, re.M)[1]: block for block in blocks
    }


class Result(NamedTuple):
    """How a run went: lk's exit code, and the labels of its scenarios."""

    code: int
    passed: set[str]
    failed: set[str]
    refused: set[str]  # those of the failed that the model quota refused (a 429)
    unjudged: set[str]  # those of the failed that LiveKit's judge gave no verdict on
    unregistered: bool  # the agent did not register in time, so no scenario ran

    def explains_failure(self, labels: set[str]) -> bool:
        """Whether scenarios failed, and the report says how each of these went. If not, the run itself broke."""
        return bool(self.failed) and self.passed | self.failed == labels


def simulate(scenarios: Path) -> Result:
    """Runs the scenarios, and once more if the agent did not register in time."""
    result = simulate_once(scenarios)
    if not result.unregistered:
        return result
    print(
        "validate: the agent did not register with LiveKit in time, so no scenario ran. "
        f"Waiting {REGISTER_WAIT_SECONDS} seconds, then running the simulations once more.",
        flush=True,
    )
    time.sleep(REGISTER_WAIT_SECONDS)
    return simulate_once(scenarios)


def simulate_once(scenarios: Path) -> Result:
    cmd = [*simulations, "--scenarios", str(scenarios)]
    print("$ " + " ".join(cmd), flush=True)
    output = b""
    with subprocess.Popen(
        cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as lk:
        for line in lk.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            output += line
    report = output.decode("utf-8", "replace").replace("\r\n", "\n")
    # Setup lines such as "✓ Agent registered (4.1s)" have the same marks, but no simulation id.
    _, *parts = re.split(r"^([✓✗]) (.+) \(SRJ_\w+\)$", report, flags=re.M)
    marks, labels, bodies = parts[::3], parts[1::3], parts[2::3]
    passed = {label for mark, label in zip(marks, labels) if mark == "✓"}
    failed = {
        label: body for mark, label, body in zip(marks, labels, bodies) if mark == "✗"
    }
    # Juno apologises when the model refuses it, so the report shows only a bad answer. The 429 is in the
    # agent's own log, with the call's room, which the report also gives.
    log = re.search(r"^Agent logs: *(.+)$", report, re.M)
    refused_rooms = re.findall(
        r'ERROR agent .*\b429\b.*"room_id": "(\w+)"',
        Path(log[1].strip()).read_text("utf-8", "replace") if log else "",
    )
    refused = {
        label
        for label, body in failed.items()
        if re.search(r"^Error: .*status_code=429", body, re.M)
        or any(room in body for room in refused_rooms)
    }
    # lk marks these as failed too. What is said in a call is indented, so it can't match.
    unjudged = {
        label
        for label, body in failed.items()
        if re.search(r"^Error: judge produced no verdict", body, re.M)
    }
    unregistered = (
        lk.returncode != 0
        and not labels
        and bool(
            re.search(
                r"^timed out after \S+ waiting for the agent to register", report, re.M
            )
        )
    )
    return Result(lk.returncode, passed, set(failed), refused, unjudged, unregistered)


# 2026-12-28 (Cole: spend less on simulations): a change whose files are ALL in these places cannot change how
# the agent answers, so the simulations are skipped. Anything else, including a file nobody listed, runs them.
NO_AGENT_EFFECT = (
    "site/",
    "docs/",
    "tests/",
    ".github/",
    ".archon/factory/",
    "telephony/",
)
NO_AGENT_EFFECT_FILES = {
    "README.md",
    "LICENSE",
    "vercel.json",
    "taskfile.yaml",
    ".gitignore",
}


def changed_files() -> list[str] | None:
    """Files this change touches against origin/main, committed or not. None when git can't say."""

    def git(*a: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True)

    base = git("merge-base", "HEAD", "origin/main")
    if base.returncode != 0:
        return None
    diff = git(
        "diff", "--name-only", base.stdout.strip()
    )  # against the working tree: commits and edits
    untracked = git("ls-files", "--others", "--exclude-standard")
    if diff.returncode != 0 or untracked.returncode != 0:
        return None
    return sorted(
        {f for f in (diff.stdout + untracked.stdout).splitlines() if f.strip()}
    )


def agent_unaffected(files: list[str] | None) -> bool:
    return (
        files is not None
        and bool(files)
        and all(
            f in NO_AGENT_EFFECT_FILES or f.startswith(NO_AGENT_EFFECT) for f in files
        )
    )


def main() -> int:
    for cmd in steps:
        code = run(cmd)
        if code != 0:
            print(f"validate: FAILED at {' '.join(cmd)} (exit {code})", flush=True)
            return code

    files = changed_files()
    if agent_unaffected(files):
        print(
            f"validate: all checks passed. Simulations skipped: the {len(files)} changed file(s) cannot change "
            "how the agent answers ("
            + ", ".join(files[:8])
            + ("..." if len(files) > 8 else "")
            + ").",
            flush=True,
        )
        return 0

    first = simulate(SCENARIOS)
    if first.code == 0:
        print("validate: all checks passed", flush=True)
        return 0
    header, blocks = split_scenarios(SCENARIOS.read_text("utf-8"))
    if not first.explains_failure(set(blocks)):
        reason = (
            "The agent did not register with LiveKit in time, twice, so no scenario ran"
            if first.unregistered
            else "The report does not say how every scenario went, so nothing was rerun"
        )
        print(f"validate: FAILED. {reason} (exit {first.code}).", flush=True)
        return first.code

    print(
        "validate: these scenarios failed or had no verdict. Rerunning only them, once:"
    )
    for label in sorted(first.failed):
        print(f"  {label}{' (no verdict)' if label in first.unjudged else ''}")
    if first.refused:
        print(
            f"validate: the model quota refused some (429), so waiting {QUOTA_WAIT_SECONDS} seconds first.",
            flush=True,
        )
        time.sleep(QUOTA_WAIT_SECONDS)
    with tempfile.TemporaryDirectory() as folder:
        only_failed = Path(folder) / "scenarios.yaml"
        only_failed.write_text(
            header
            + "".join(blocks[label] for label in blocks if label in first.failed),
            encoding="utf-8",
        )
        second = simulate(only_failed)

    # The verdict stays on the last line: whoever reads a failure often sees only the end of it.
    if second.code == 0:
        passed = grouped(
            ("Failed once, then passed on a rerun", first.failed - first.unjudged),
            ("No verdict once, then passed on a rerun", first.unjudged),
        )
        print(f"validate: all checks passed. {passed}", flush=True)
        return 0
    if not second.explains_failure(first.failed):
        print(
            f"validate: FAILED. The rerun did not finish (exit {second.code}). It was for: {names(first.failed)}",
            flush=True,
        )
        return second.code
    if second.passed:
        passed = grouped(
            ("failed once, then passed on a rerun", second.passed - first.unjudged),
            ("no verdict once, then passed on a rerun", second.passed & first.unjudged),
        )
        print(f"validate: {passed}")
    # Never judged wrong: each time the model refused it or the judge gave no verdict.
    undecided = (first.refused | first.unjudged) & (second.refused | second.unjudged)
    wrong = second.failed - undecided
    wrong_once = wrong & (first.unjudged | second.unjudged)
    if second.failed <= first.refused & second.refused:
        print(
            "validate: QUOTA, not a scenario failure. The model refused every failed scenario (429), twice. "
            "Nothing is known to be wrong with the change: run validate again later, with fewer runs going.",
            flush=True,
        )
    elif not wrong:
        print(
            "validate: NO VERDICT, not a scenario failure. Twice, nothing judged these scenarios: LiveKit's judge "
            "gave no verdict, or the model refused (429). No answer was judged wrong, but the change is not checked "
            f"either: {names(second.failed)}",
            flush=True,
        )
    else:
        failures = grouped(
            ("Failed twice", wrong - wrong_once),
            ("Failed once, no verdict the other time", wrong_once),
            (
                "Not judged either time (no verdict, or refused with a 429)",
                undecided,
            ),
        )
        print(f"validate: FAILED. {failures}", flush=True)
    return second.code


def names(labels: set[str]) -> str:
    return "; ".join(sorted(labels))


def grouped(*groups: tuple[str, set[str]]) -> str:
    return ". ".join(f"{what}: {names(labels)}" for what, labels in groups if labels)


if __name__ == "__main__":
    sys.exit(main())
