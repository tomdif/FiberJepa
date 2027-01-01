"""Evaluate camera training regimes using endpoint images from the locked DROID response windows.
The policy sees neither the calibration prefix, nor pose, site or source identifiers.
"""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from . import omni_v12_droid_consensus as research
from . import omni_v12_droid_response as locked
from . import omni_v12_droid_stationary as previous
from .omni_v12_droid_arc import SEEDS, path
from .omni_v12_droid_path_cache import digest, load


@torch.inference_mode()
def run(fit):
    torch.set_num_threads(1)
    root = research.RESULT
    spec = locked.manifest()
    assert set(spec["sites"]).isdisjoint(spec["train"])
    plan = dict(
        source=digest(Path(__file__)),
        held=digest(locked.ROOT / "plan.json"),
        models=digest(root / "plan.json"),
        earlier=digest(previous.RESULT / "plan.json"),
        truth=digest(locked.ROOT / "observations.json"),
        methods=["pin", "flow"] + research.MODES,
        primary="Paired minus self in mm. Three training seeds. Equal site weighting. Matched inputs and compute. Wrong shifts the paired target. Flow and pin use older 8500-step schedules. Previously analyzed windows.",
    )
    lock = root / "held/plan.json"
    locked.exact(lock, plan)
    if not fit:
        return
    x, _, target = locked.panel(spec["rows"])
    assert np.array_equal(target, load(locked.ROOT / "observations.json")["actual"])
    frames = x[:, 4:6].contiguous()
    assert frames.shape[1] == 2
    for mode in plan["methods"]:
        file = lock.parent / f"{mode}_{fit}.json"
        new = mode in research.MODES
        folder = root if new else previous.RESULT
        steps = 6500 if new else 8500
        f = folder / mode / f"s{fit}_{steps}.pt"
        cert = load(f.with_suffix(".json"))
        assert cert["weights"] == digest(f) and cert["seed"] == fit and cert["step"] == steps
        net = (research.Consensus if new else previous.Anchored)()
        net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)["state"])
        net.eval().to("cuda", memory_format=torch.channels_last)
        if file.exists():
            assert load(file)["weights"] == digest(f)
            continue
        tick = monotonic()
        c, p = [torch.cat(z).cpu().numpy() for z in zip(*(net(b.cuda()) for b in frames.split(128)))]
        elapsed = monotonic() - tick
        choices = path(c, p)[..., :3]
        assert choices.shape == target.shape and np.isfinite(choices).all()
        locked.exact(
            file,
            dict(
                weights=digest(f),
                protocol=digest(lock),
                fit=fit,
                mode=mode,
                actions=choices.tolist(),
                elapsed=elapsed,
            ),
        )
        print(mode, fit, len(choices), elapsed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", choices=[0, *SEEDS], type=int, default=0)
    run(p.parse_args().fit)
