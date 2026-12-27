from .dojo import load_runtime

_runtime = load_runtime()

from .adapter import HumanoidDojoAdapter

__all__ = ["HumanoidDojoAdapter"]
