"""Rewind a live search on one Dojo adapter at a 50 Hz control boundary."""

from copy import deepcopy

import mujoco
import numpy as np


class Checkpoint:
    spec = mujoco.mjtState.mjSTATE_INTEGRATION

    def __init__(self, adapter, step):
        if adapter.done or adapter.evaluation is None:
            raise RuntimeError("A checkpoint requires an active task")
        self.step = step
        self.adapter = adapter
        env, c = adapter.env, adapter.controller
        self.state = np.empty(mujoco.mj_stateSize(env.model, self.spec))
        mujoco.mj_getState(env.model, env.data, self.state, self.spec)

        # Some scene effects live outside mjData (office board and retail guards).
        self.magnet = (env.magnet.previous.copy(), env.magnet.previous_drag.copy())
        self.ink = env.whiteboard.erased.copy()
        proximity = env.proximity_collision
        if proximity is not None:
            self.guards = proximity.active.copy(), proximity.next_update, proximity.peak_total

        # The monitor's temporary audit file is write-only. Keep its current handles
        # and rewind the verdict machines, timers, bindings and physical evidence.
        monitor = {
            k: v
            for k, v in vars(adapter.evaluation.online).items()
            if k not in ("stream", "writer", "root")
        }
        shared = [env, env.model, env.data, c.encoder.session, c.decoder.session]
        if c.planner is not None:
            shared.append(c.planner.session)
        self.shared = {id(item): item for item in shared}
        self.saved = deepcopy((adapter.history, c, monitor), self.shared.copy())

    def restore(self):
        a = self.adapter
        if a.evaluation.finished:
            # A terminal trial closed its audit stream. Open a fresh one at reset.
            a.reset(autonomous=True)
        env = a.env
        a.history, a.controller, monitor = deepcopy(self.saved, self.shared.copy())
        vars(a.evaluation.online).update(monitor)
        env.magnet.previous[:], env.magnet.previous_drag[:] = self.magnet
        env.whiteboard.reset(env.model)
        env.whiteboard.erased[:] = self.ink
        for erased, geom in zip(self.ink, env.whiteboard.geoms):
            if erased:
                env.model.geom_rgba[geom, 3] = 0
        proximity = env.proximity_collision
        if proximity is not None:
            active, proximity.next_update, proximity.peak_total = self.guards
            proximity.set_active(active)
        mujoco.mj_setState(env.model, env.data, self.state, self.spec)
        mujoco.mj_forward(env.model, env.data)
        # mj_forward rebuilds observations but also changes the solver warm start.
        mujoco.mj_setState(env.model, env.data, self.state, self.spec)
        a.cached_frame = None
