#!/usr/bin/env python3
"""Create a Python virtual environment and install requirements.txt.

The script is idempotent: an existing environment is reused and its packages
are synchronized with requirements.txt. It does not delete or recreate an
existing environment.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def environment_python(venv: Path) -> Path:
    if sys.platform == "win32":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def run(command: list[str]) -> None:
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a virtual environment and install requirements.txt.")
    parser.add_argument(
        "--venv",
        type=Path,
        default=ROOT / "venv",
        help="Virtual-environment directory (default: PROJECT/venv).",
    )
    parser.add_argument(
        "--requirements",
        type=Path,
        default=ROOT / "requirements.txt",
        help="Requirements file (default: PROJECT/requirements.txt).",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to create the environment.",
    )
    parser.add_argument(
        "--upgrade-pip",
        action="store_true",
        help="Upgrade pip before installing requirements.",
    )
    args = parser.parse_args()

    venv = args.venv.expanduser().resolve()
    requirements = args.requirements.expanduser().resolve()
    if not requirements.is_file():
        parser.error(f"requirements file not found: {requirements}")

    venv_python = environment_python(venv)
    if not venv_python.is_file():
        if venv.exists() and any(venv.iterdir()):
            parser.error(
                f"directory exists but is not a usable virtual environment: {venv}")
        venv.parent.mkdir(parents=True, exist_ok=True)
        print(f"Creating virtual environment: {venv}")
        run([args.python, "-m", "venv", str(venv)])
    else:
        print(f"Reusing virtual environment: {venv}")

    if args.upgrade_pip:
        run([str(venv_python), "-m", "pip", "install", "--upgrade", "pip"])

    run([str(venv_python), "-m", "pip", "install", "-r", str(requirements)])

    print("\nEnvironment ready.")
    print(f"Python: {venv_python}")
    if sys.platform == "win32":
        print(f"Activate: {venv / 'Scripts' / 'activate'}")
    else:
        print(f"Activate: source {venv / 'bin' / 'activate'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as error:
        print(f"ERROR: command failed with exit code {error.returncode}", file=sys.stderr)
        raise SystemExit(error.returncode)

