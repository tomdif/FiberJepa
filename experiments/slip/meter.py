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

from experiments.transfer.records import require, sha

SOURCE = "0291a42d9771e41ca866af571631380a82bcee0786ba6872e12faee7357f9efb"
CHANNELS = ("normal", "signed_tangent", "absolute_tangent", "wall_normal")


def instrument(path):
    """Append one output and read each contact exactly once per substep."""
    require(sha(path) == SOURCE, "Unexpected upstream warp_sim.py")
    code = Path(path).read_text()
    slot = "    pose_f: wp.array2d(dtype=float),\n"
    mark = "                    # A pinned block stops the pusher."
    require(code.count(slot) == code.count(mark) == 1, "Expected one active solver")
    extra = """                    for contact in range(n):
                        if contact < n_p:
                            meter[e, 0] = meter[e, 0] + lam_n[contact]
                            meter[e, 1] = meter[e, 1] + lam_t[contact]
                            meter[e, 2] = meter[e, 2] + wp.abs(lam_t[contact])
                        else:
                            meter[e, 3] = meter[e, 3] + lam_n[contact]
"""
    return code.replace(slot, slot + "    meter: wp.array2d(dtype=float),\n").replace(
        mark, extra + mark
    )


@contextmanager
def meter():
    """Compile the private kernel from a source file so Warp can inspect it."""
    from jepa_dojo.pusht_pro import warp_sim

    name = warp_sim.__package__ + ".fiber_meter"
    require(name not in sys.modules, "Training meter already loaded")
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "fiber_meter.py"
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
    """Report total contact impulses in solver units over a single command."""
    import torch
    import warp as wp

    pos, vel, pose = (s.contiguous() for s in state)
    batch = len(pos)
    load = pos.new_zeros(batch, len(CHANNELS))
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
