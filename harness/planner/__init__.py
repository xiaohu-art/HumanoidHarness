"""Host-side ARDY client. Inference runs outside the simulator and its control lock."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np

from adapter.sonic import BODY_NAMES
from adapter.trajectory import HZ
from config import ARDY, HARNESS_ROOT
from .trajectory import MotionBuffer, local_history


class MotionError(ValueError):
    """Message safe to send back to the action caller."""


class ArdyPlanner:
    def __init__(self):
        self.process = None

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()

    def generate(self, text, seconds, constraints, seed, history):
        if (
            not isinstance(text, str)
            or not text.strip()
            or any("\u4e00" <= ch <= "\u9fff" for ch in text)
        ):
            raise MotionError("Use a nonempty English description of the motion.")
        if type(seconds) not in (int, float) or not 0.12 <= seconds <= 180:
            raise MotionError("Duration must be between 0.12 and 180 seconds.")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise MotionError("Use an unsigned 32-bit integer seed.")
        if constraints is not None and not isinstance(constraints, dict):
            raise MotionError("constraints must be a dictionary.")
        steps = round(seconds * HZ)
        frames = (steps + 1) // 2
        history = local_history(history)
        request = dict(
            text=text,
            frames=frames,
            seconds=seconds,
            constraints=constraints,
            seed=seed,
            history=history,
        )
        if constraints and constraints.get("full_body"):
            request["current"] = dict(zip(("g1_" + n for n in BODY_NAMES), history[-1, 7:]))
        message = json.dumps(request, allow_nan=False, default=lambda x: x.tolist())
        try:
            if self.process is None or self.process.poll() is not None:
                self.close()
                env = dict(
                    os.environ,
                    PYTHONPATH=os.pathsep.join(
                        filter(
                            None, (str(HARNESS_ROOT), str(ARDY.source), os.environ.get("PYTHONPATH"))
                        )
                    ),
                    HF_HUB_OFFLINE="1",
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="6",
                    HF_HUB_DISABLE_PROGRESS_BARS="1",
                    TRANSFORMERS_VERBOSITY="error",
                )
                self.process = subprocess.Popen(
                    [ARDY.python, "-B", Path(__file__).with_name("worker.py")],
                    cwd=ARDY.root,
                    env=env,
                    text=True,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                )
            self.process.stdin.write(message + "\n")
            self.process.stdin.flush()
            response = json.loads(self.process.stdout.readline())
        except (OSError, json.JSONDecodeError) as exc:
            self.close()
            raise MotionError("ARDY worker unavailable. Check the local ARDY environment.") from exc
        if "error" in response:
            raise MotionError(response["error"])
        qpos = np.asarray(response["qpos"], dtype=float)
        if qpos.shape != (frames, 36):
            raise MotionError("Unexpected ARDY trajectory shape.")
        return MotionBuffer(qpos, response["joints"], response["fps"], history[-1], steps)
