"""The factory's validate_command: ruff, pytest, then the text simulations in scenarios.yaml.

Why a script: the factory checks a change in folders deep inside the Archon home, and on Windows a virtualenv
inside such a folder puts LiveKit's native library past the 260-character path limit, so it cannot load
(2026-12-21, PR #12). The virtualenv therefore lives at a short path outside the tree, one per checkout folder
so checks running side by side never share one: C:/sv/<hash> on Windows, the default .venv elsewhere.
"""

import hashlib
import os
import subprocess
import sys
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


steps = [
    [tool("uv"), "sync", "--dev", "--quiet"],
    [tool("uv"), "run", "ruff", "check", "."],
    [tool("uv"), "run", "pytest", "-q"],
    [tool("lk"), "agent", "simulate", "text", "--scenarios", "scenarios.yaml", "--yes"],
]
for cmd in steps:
    print("$ " + " ".join(cmd), flush=True)
    code = subprocess.run(cmd, cwd=root, env=env).returncode
    if code != 0:
        print(f"validate: FAILED at {' '.join(cmd)} (exit {code})", flush=True)
        sys.exit(code)
print("validate: all checks passed", flush=True)
