"""One isolated Python interpreter per episode, connected by an anonymous socket."""

from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
from time import monotonic

import numpy as np

from .rpc import RobotRPC, encode_array


def worker_command():
    runtime = Path(sys.executable).resolve()
    packages = Path(np.__file__).resolve().parent.parent
    site = f"/runtime/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    # Hide the training environment's other packages. No host home, proc, project,
    # devices or network are needed by the worker.
    command = ["/usr/bin/bwrap", "--unshare-all", "--new-session", "--die-with-parent"]
    command.extend(["--cap-drop", "ALL"])
    for name in ("lib", "lib64"):
        command.extend(["--ro-bind", f"/usr/{name}", f"/usr/{name}"])
        command.extend(["--symlink", f"usr/{name}", f"/{name}"])
    command.extend(["--ro-bind", runtime, "/runtime/bin/python"])
    command.extend(["--ro-bind", runtime.parents[1] / "lib", "/runtime/lib"])
    command.extend(["--tmpfs", site])
    for name in ("numpy", "numpy.libs"):
        command.extend(["--ro-bind", packages / name, f"{site}/{name}"])
    for module in ("interpolation.py", "perception/mask.py", "perception/hull.py"):
        helper = Path(__file__).parent / module
        command.extend(["--ro-bind", helper, f"{site}/harness/{module}"])
    command.extend(["--remount-ro", site])
    command.extend(["--ro-bind", Path(__file__).with_name("worker.py"), "/worker.py"])
    command.extend(
        ["--remount-ro", "/", "--", "/runtime/bin/python", "-IB", "/worker.py"]
    )
    return command


class Sandbox:
    def __init__(self, rpc, channel):
        self.rpc = rpc
        self.channel = channel
        self.reader = channel.makefile("rb")

    def send(self, message):
        raw = json.dumps(message, default=encode_array, separators=(",", ":"))
        self.channel.sendall(raw.encode() + b"\n")

    def receive(self):
        # A full camera mask fits in 2 MiB. Never unpickle worker data.
        line = self.reader.readline(2 << 20)
        if not line.endswith(b"\n"):
            raise RuntimeError("Sandbox exited or exceeded the RPC message limit")
        return json.loads(line)

    def execute(self, code):
        self.send(code)
        budget = 15.0
        while budget > 0:
            self.channel.settimeout(budget)
            start = monotonic()
            message = self.receive()
            budget -= monotonic() - start
            if "call" in message:
                # Waiting for the simulation does not consume the Python budget.
                self.send(self.rpc.dispatch(message))
                continue
            output, error = message["output"], message["error"]
            if not isinstance(output, str) or not isinstance(error, (str, type(None))):
                raise ValueError("Invalid sandbox output")
            return output, error
        raise TimeoutError("Python cell exceeded its time budget")


@contextmanager
def sandbox(robot):
    rpc = RobotRPC(robot)
    host, worker = socket.socketpair()
    with (
        host,
        worker,
        subprocess.Popen(
            worker_command(),
            stdin=worker,
            stdout=worker,
            stderr=subprocess.DEVNULL,
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        ) as process,
    ):
        worker.close()
        host.settimeout(10)
        session = Sandbox(rpc, host)
        try:
            session.send(list(session.rpc.methods))
            if session.receive() != {"ready": True}:
                raise RuntimeError("Sandbox failed to initialize")
            yield session
        finally:
            session.reader.close()
            process.kill()
