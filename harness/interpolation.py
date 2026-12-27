"""Linear interpolation for Python actions and standalone scripts."""

import numpy as np


def interpolate(start, end, steps: int):
    """Return evenly spaced values after start through end, using only end's keys."""
    if isinstance(end, dict):
        initial = [start[key] for key in end]
        values = np.linspace(initial, list(end.values()), steps + 1)
        return [dict(zip(end, row)) for row in values[1:].tolist()]
    return np.linspace(start, end, steps + 1)[1:]
