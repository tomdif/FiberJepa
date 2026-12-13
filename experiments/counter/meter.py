"""Read training targets from an isolated copy of Dojo's active contact solver.

No installed file is edited. All states and images come from the uninstrumented
solver. A duplicate calculation on exactly the same inputs reports impulses.
The upstream implementation is by Haddy Alchaer, MIT, licenses/jepa-dojo.txt.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from experiments.slip.meter import instrument as scalar_meter
from experiments.transfer.records import require

SECTORS = 8
CHANNELS = ("normal", "signed_tangent", "absolute_tangent", "signed_moment")


def instrument(path):
    """Group pusher impulses by contact bearing in the body frame at each substep."""
    code = scalar_meter(path)
    mark = "                            meter[e, 2] = meter[e, 2] + wp.abs(lam_t[contact])"
    require(code.count(mark) == 1, "Pusher contact accumulator")
    patch = """
                            ax = lrx[contact]
                            ay = lry[contact]
                            bearing = wp.atan2(ay*c - ax*s, ax*c + ay*s)
                            idx = 4 + wp.clamp(int(wp.floor((bearing + 3.14159265)*1.27323954)), 0, 7)*4
                            fn = lam_n[contact]
                            ft = lam_t[contact]
                            fx = fn * lnx[contact] - ft * lny[contact]
                            fy = fn * lny[contact] + ft * lnx[contact]
                            meter[e, idx] = meter[e, idx] + fn
                            meter[e, idx+1] = meter[e, idx+1] + ft
                            meter[e, idx+2] = meter[e, idx+2] + wp.abs(ft)
                            meter[e, idx+3] = meter[e, idx+3] + cross2(ax, ay, fx, fy)"""
    return code.replace(mark, mark + patch)


@contextmanager
def meter():
    """Compile the private kernel from a source file so Warp can inspect it."""
    from jepa_dojo.pusht_pro import warp_sim

    name = warp_sim.__package__ + ".sector_meter"
    require(name not in sys.modules, "Training meter already loaded")
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "sector_meter.py"
        path.write_text(instrument(warp_sim.__file__))
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
            yield mod.active_kernel
        finally:
            del sys.modules[name]


def observe(kernel, sim, state, action):
    """Report aggregates and angular bins of impulses in solver units over a single command."""
    import torch
    import warp as wp

    pos, vel, pose = (s.contiguous() for s in state)
    batch = len(pos)
    load = pos.new_zeros(batch, 4 + SECTORS * len(CHANNELS))
    end = tuple(torch.empty_like(t) for t in (pos, vel, pose))
    goal, cost, _ = sim._none
    w = wp.from_torch
    wp.launch(
        kernel,
        dim=batch,
        device=sim.wdev,
        inputs=[
            w(pos),
            w(vel),
            w(pose),
            w(action.contiguous().view(batch, 1, 2)),
            1,
            1,
            *sim._physics(),
            0,
            w(goal),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            w(cost),
            1,
            *map(w, end),
            w(load),
        ],
    )
    # Never feed the duplicate solver back into an episode.
    true_end = sim.step(pos, vel, pose, action)
    drift = torch.stack([(a - b).abs().amax() for a, b in zip(end, true_end, strict=True)])
    return true_end, load, drift
