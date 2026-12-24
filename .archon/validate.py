"""The factory's validate_command: ruff, pytest, then the text simulations in scenarios.yaml.

Why a script: the factory checks a change in folders deep inside the Archon home, and on Windows a virtualenv
inside such a folder puts LiveKit's native library past the 260-character path limit, so it cannot load
(2026-12-21, PR #12). The virtualenv therefore lives at a short path outside the tree, one per checkout folder
so checks running side by side never share one: C:/sv/<hash> on Windows, the default .venv elsewhere.

Simulations share the model's quota with real callers. README.md, "Simulations", has the numbers.
"""

import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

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


# LiveKit's default is 15. At 5, one run uses about 7% of the quota, and the project-wide limit of 30
# simulations at once still has room for several runs.
CONCURRENCY = 5
# LiveKit counts the quota over the last 60 seconds.
QUOTA_WAIT_SECONDS = 60

steps = [
    [tool("uv"), "sync", "--dev", "--quiet"],
    [tool("uv"), "run", "ruff", "check", "."],
    [tool("uv"), "run", "pytest", "-q"],
]
simulations = [
    *(tool("lk"), "agent", "simulate", "text", "--scenarios", "scenarios.yaml"),
    *("--concurrency", str(CONCURRENCY), "--yes"),
]


def run(cmd: list[str]) -> int:
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=root, env=env).returncode


def simulate(cmd: list[str]) -> tuple[int, bool]:
    """The exit code, and whether every failed scenario was refused by the model quota (a 429)."""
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
    failed = [
        scenario
        for scenario in re.split(r"^(?=[✓✗] )", report, flags=re.M)
        if scenario.startswith("✗")
    ]
    # Juno apologises when the model refuses it, so the report shows only a bad answer. The 429 is in the
    # agent's own log, with the call's room, which the report also gives.
    log = re.search(r"^Agent logs: *(.+)$", report, re.M)
    refused_rooms = re.findall(
        r'ERROR agent .*\b429\b.*"room_id": "(\w+)"',
        Path(log[1].strip()).read_text("utf-8", "replace") if log else "",
    )
    refused = [
        scenario
        for scenario in failed
        if re.search(r"^Error: .*status_code=429", scenario, re.M)
        or any(room in scenario for room in refused_rooms)
    ]
    return lk.returncode, bool(failed) and refused == failed


def main() -> int:
    for cmd in steps:
        code = run(cmd)
        if code != 0:
            print(f"validate: FAILED at {' '.join(cmd)} (exit {code})", flush=True)
            return code

    code, quota = simulate(simulations)
    if code != 0 and quota:
        print(
            f"validate: every failure was a model quota error (429). Trying once more in {QUOTA_WAIT_SECONDS} seconds.",
            flush=True,
        )
        time.sleep(QUOTA_WAIT_SECONDS)
        code, quota = simulate(simulations)
    if code != 0 and quota:
        print(
            "validate: QUOTA, not a scenario failure. The model refused every failed scenario (429), twice. "
            "Nothing is known to be wrong with the change: run validate again later, with fewer runs going.",
            flush=True,
        )
    elif code != 0:
        print(f"validate: FAILED at {' '.join(simulations)} (exit {code})", flush=True)
    else:
        print("validate: all checks passed", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
