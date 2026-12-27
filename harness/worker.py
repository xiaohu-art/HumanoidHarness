"""Standalone execution process. Only the supervisor can access the simulator."""

import base64
import builtins
from contextlib import redirect_stderr, redirect_stdout
import ctypes
import errno
from io import StringIO
import json
import resource
import sys

import numpy as np
import numpy.random  # Load this lazy module before blocking file access.

from harness.interpolation import interpolate
from harness.perception.hull import visual_hull
from harness.perception.mask import Mask


def restrict_process():
    """After imports, allow computation and I/O on existing descriptors only."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 31))

    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.restype = ctypes.c_void_p
    deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO
    allow = 0x7FFF0000  # SCMP_ACT_ALLOW
    rules = ctypes.c_void_p(seccomp.seccomp_init(deny))
    if not rules:
        raise RuntimeError("Cannot initialize seccomp")
    calls = """
        read write close fstat lseek brk mmap munmap mprotect mremap madvise
        futex clock_gettime gettimeofday getrandom getpid gettid sched_yield
        rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack exit exit_group
    """
    for name in calls.split():
        number = seccomp.seccomp_syscall_resolve_name(name.encode())
        if number < 0 or seccomp.seccomp_rule_add(rules, allow, number, 0):
            raise RuntimeError(f"Cannot allow syscall {name}")
    if seccomp.seccomp_load(rules):
        raise RuntimeError("Cannot activate seccomp")
    seccomp.seccomp_release(rules)


def encode(value):
    if isinstance(value, Mask):
        if value.cam != "ego":
            raise ValueError("Only ego masks have aligned depth")
        return {"mask_id": value.id}
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError("Robot arguments must be numeric arrays or JSON values")


def decode(value):
    if "sam3_mask" in value:
        fields = value["sam3_mask"]
        h, w = value["shape"]
        pixels = np.unpackbits(fields["pixels"], count=h * w)
        fields["pixels"] = pixels.reshape(h, w).view(bool)
        return Mask(**fields)
    if "array" in value:
        data = base64.b64decode(value["array"])
        return np.frombuffer(data, value["dtype"]).reshape(value["shape"]).copy()
    return value


def send(message):
    data = json.dumps(message, default=encode, separators=(",", ":"))
    sys.__stdout__.write(data + "\n")
    sys.__stdout__.flush()


class Robot:
    """Only sensor and motion calls need the host. Hulls use local mask data."""

    hull = staticmethod(visual_hull)

    def __init__(self, methods):
        self.methods = frozenset(methods)

    def __getattr__(self, name):
        if name not in self.methods:
            raise PermissionError(f"Robot interface does not expose {name}")

        def call(*args, **kwargs):
            send({"call": name, "args": args, "kwargs": kwargs})
            reply = json.loads(sys.stdin.readline(), object_hook=decode)
            if "error" in reply:
                raise ValueError(reply["error"])
            return reply["result"]

        return call


def numpy_import(name, *args, **kwargs):
    # NumPy's C methods resolve cached helpers when printing dtypes or computing means.
    if name.startswith("numpy.") and name in sys.modules:
        return builtins.__import__(name, *args, **kwargs)
    raise ImportError("Imports are disabled in robot actions")


def main():
    # A small namespace keeps normal mistakes visible. The OS enforces isolation.
    names = """
        abs all any bool dict enumerate filter float int isinstance len list map
        max min next print range reversed round set slice sorted str sum tuple zip
        Exception ValueError TypeError RuntimeError KeyError IndexError
    """
    functions = {name: getattr(builtins, name) for name in names.split()}
    functions["__import__"] = numpy_import
    namespace = {
        "__builtins__": functions,
        "np": np,
        "interpolate": interpolate,
        "robot": Robot(json.loads(sys.stdin.readline())),
    }
    restrict_process()
    send({"ready": True})
    for line in sys.stdin:
        code = json.loads(line)
        output = StringIO()
        error = None
        with redirect_stdout(output), redirect_stderr(output):
            try:
                exec(code, namespace)
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"
        send({"output": output.getvalue()[:65536], "error": error})


if __name__ == "__main__":
    main()
