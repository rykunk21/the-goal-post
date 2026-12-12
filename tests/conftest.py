"""pytest configuration and shared fixtures."""
import os
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def subprocess_env():
    """Return env dict with PYTHONPATH set so subprocesses can find src/ packages."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if "PYTHONPATH" in env else "")
    return env
