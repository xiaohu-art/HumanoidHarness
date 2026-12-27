"""Shared locations for the simulation and motion generation processes."""

import os
from pathlib import Path
import sys

from .paths import ARDY, DEMOS, DOJO, HARNESS_ROOT, ROLLOUTS, SONIC

__all__ = ["ARDY", "DEMOS", "DOJO", "HARNESS_ROOT", "ROLLOUTS", "SONIC", "use_sim_python"]


def use_sim_python():
    """Launch CLI tasks with the adjacent simulator environment when installed."""
    python = SONIC.python
    if python.is_file() and Path(sys.executable) != python:
        os.execv(python, [str(python), "-B", *sys.argv])
