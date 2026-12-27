"""Real-time evaluation and synchronous, action-driven collection."""

from copy import copy
from threading import Condition, Event, Thread
from time import monotonic


class Simulation:
    """Run a background clock only for evaluation. Collection owns its GL context."""

    def __init__(self, adapter, *, dataset=None):
        self.adapter = adapter
        self.dataset = dataset
        self.step_condition = Condition()
        self.stop_event = Event()
        self.control_thread = Thread(target=self.control_loop, name="dojo-control")
        self.thread_error = None
        self.step_count = 0

    def __enter__(self):
        if self.dataset is None:
            self.control_thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        if self.dataset is None:
            self.control_thread.join()
        if self.thread_error is not None:
            raise self.thread_error

    @property
    def done(self) -> bool:
        with self.step_condition:
            return self.stop_event.is_set() or self.adapter.done

    def control_loop(self):
        period = self.adapter.control_period
        deadline = monotonic() + period
        try:
            while not self.stop_event.wait(max(0, deadline - monotonic())):
                with self.step_condition:
                    if self.done:
                        break
                    if self.adapter.step_control():
                        self.step_count += 1
                        self.step_condition.notify_all()
                # Keep the clock anchored without replaying a backlog after a stall.
                deadline = max(deadline + period, monotonic())
        except Exception as exc:
            self.thread_error = exc
        finally:
            with self.step_condition:
                self.stop_event.set()
                self.step_condition.notify_all()

    def capture(self, camera, *, depth=True):
        """Copy one control state and release the clock before rendering all views."""
        with self.step_condition:
            state = self.adapter.observe()
            data = copy(self.adapter.env.data)
        return state, camera.render(data, depth=depth)

    def snapshot(self, rgbd: bool) -> tuple[dict, dict | None]:
        if rgbd:
            return self.capture(self.adapter.camera)
        return self.observe(), None

    def observe(self) -> dict:
        with self.step_condition:
            return self.adapter.observe()

    def render(self) -> dict:
        return self.capture(self.adapter.camera)[1]

    def motion_history(self):
        with self.step_condition:
            return self.adapter.motion_history()

    def execute_move(self, move) -> dict:
        """Install once and advance exactly the requested ticks, unless the episode ends."""
        with self.step_condition:
            if self.done:
                return self.adapter.observe()
            self.adapter.controller.start_move(move)
            end = self.step_count + move.steps
            if self.dataset is None:
                self.step_condition.wait_for(lambda: self.step_count >= end or self.done)
                return self.adapter.observe()
        while self.step_count < end and not self.done:
            with self.step_condition:
                if self.adapter.step_control(record=self.dataset.record):
                    self.step_count += 1
            if self.adapter.viewer:
                self.adapter.viewer.wait(self.adapter.control_period)
        return self.observe()
