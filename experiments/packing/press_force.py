"""Measure switch forces on replay, keeping all physical diagnostics outside the controller."""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from . import protocol as p

DT = 0.002
STEPS = 25


def groups(model):
    """Group collisions by physical body. Decorative lights are not collision shapes."""
    arm = np.zeros(model.ngeom, dtype=bool)
    switch = np.zeros(model.ngeom, dtype=bool)
    for i in range(model.ngeom):
        name = model.body(model.geom_bodyid[i]).name
        arm[i] = name.startswith("ur5e/")
        switch[i] = name.startswith("button_") and name.removeprefix("button_").isdigit()
    p.check(arm.any() and switch.any(), "Missing contact bodies")
    return arm, switch


@contextmanager
def sample(env):
    """Return one vector of 25 simulated contact loads per control step.

    An entry sums normal reaction magnitudes over contacts between arm
    geometry and movable button bodies. Opposing contact directions do
    not cancel. This is neither a net wrist wrench nor pressure.
    """
    import mujoco as mj

    from . import press

    world = env.unwrapped
    model = world._model
    p.check(model.opt.timestep == DT and world._n_steps == STEPS, "Time base")
    arm, switch = groups(model)
    step = mj.mj_step
    reset = press.reset
    active = False
    rows = []
    wrench = np.zeros(6)

    def begin(*args, **kwargs):
        nonlocal active
        result = reset(*args, **kwargs)
        active = True
        return result

    def measure(m, d, nstep):
        if not active:
            step(m, d, nstep=nstep)
            return
        p.check(m is model and nstep == STEPS, "Unexpected physics step")
        values = np.zeros(nstep, dtype=np.float64)
        for h in range(nstep):
            step(m, d)
            if not d.ncon:
                continue
            pair = d.contact.geom
            # MuJoCo uses -1 for a flex. This environment only has rigid contacts.
            for k, (x, y) in enumerate(pair):
                if (arm[x] and switch[y]) or (arm[y] and switch[x]):
                    mj.mj_contactForce(m, d, k, wrench)
                    values[h] += wrench[0]
        rows.append(values)

    with patch.object(press, "reset", begin), patch.object(mj, "mj_step", measure):
        yield rows


def summarize(force, events):
    x = np.asarray(force)
    q = np.asarray(events)
    if (
        x.ndim != 2
        or x.shape[1] != STEPS
        or len(x) < 1
        or not np.isfinite(x).all()
        or (x < 0).any()
        or q.ndim != 1
        or q.dtype.kind not in "iu"
        or (q < 1).any()
        or (q > len(x)).any()
        or (np.diff(q) <= 0).any()
    ):
        raise ValueError("Wrong contact record")
    return dict(
        peak_n=float(x.max()),
        impulse_ns=float(x.sum() * DT),
        contact_ms=int((x > 0).sum() * 2),
        event_peak_n=float(x[q - 1].max(1).mean()) if len(q) else 0.0,
        last_n=float(x[q - 1, -1].mean()) if len(q) else 0.0,
    )
