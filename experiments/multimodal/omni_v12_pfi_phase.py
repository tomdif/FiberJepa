"""25-command planning with learned visual phases and an integrated predictor.

Reuse the winding policy with both the angle reader and the motor response
replaced. The RGB encoder and the phase response are learned jointly. The
first degree of freedom can wrap. The other uses a cut estimated from replay.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from . import omni_v12_pfi_harmonic as independent
from . import omni_v12_pfi_second as evaluation
from . import omni_v12_pfi_synchronized as shared
from . import omni_v12_pfi_winding as winding
from .omni_v12_cache import file_digest
from .omni_v12_cycle import read
from .omni_v12_pfi_split import OUT, SEEDS

METHODS = {
    "harmonic": (independent, "lag"),
    "synced": (shared, "lag"),
    "unfiltered": (shared, "instant"),
    "unaligned": (shared, "shuffled"),
}


class Learned(winding.Winding):
    def __init__(self, net, meta):
        self.net = net
        self.center = np.asarray(meta["centers"])
        super().__init__(np.diag(meta["rate"]), "delayed")

    @torch.inference_mode()
    def encode(self, x):
        inp = cv2.resize(x, (56, 56), interpolation=cv2.INTER_AREA)
        z, _ = self.net(torch.from_numpy(inp)[None])
        q = z[0].numpy()
        angle = np.arctan2(q[:, 1], q[:, 0]) - self.center
        return np.arctan2(np.sin(angle), np.cos(angle))

    def reset(self, goal):
        with patch.object(winding, "one", self.encode):
            super().reset(goal)

    def decide(self, x):
        with patch.object(winding, "one", self.encode):
            return super().decide(x)


def select(task, method, fit):
    assert task == "reacher"
    module, mode = METHODS[method]
    f = module.ROOT / f"{mode}_{fit}"
    meta = read(f / "done.json")
    assert meta["plan"] == file_digest(f / "plan.json") and meta["sha"] == file_digest(f / "model.pt")
    train = read(f / "plan.json")
    assert train["code"] == file_digest(Path(module.__file__)) and train["panels"] == file_digest(
        OUT / task / "panels.json"
    )
    assert train["fit"] == fit and train["mode"] == mode
    net = module.Harmonic()
    state = torch.load(f / "model.pt", map_location="cpu", weights_only=True)
    assert state["config"] == train
    net.load_state_dict(state["state"])
    assert np.allclose(meta["rate"], net.rate().detach().numpy())
    proof = dict(
        model=meta["sha"],
        record=file_digest(f / "done.json"),
        source=file_digest(Path(__file__)),
        schedule=file_digest(Path(winding.__file__)),
        pulse=file_digest(Path(winding.integral.__file__)),
    )
    return Learned(net.eval().to(memory_format=torch.channels_last), meta), proof


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, choices=SEEDS, required=True)
    p.add_argument("--method", choices=list(METHODS), required=True)
    p.add_argument("--settings", nargs="+", default=["cross", "off", "p3", "p10", "far"])
    p.add_argument("--hi", type=int, default=10)
    a = p.parse_args()
    with patch.object(evaluation, "select", select):
        evaluation.run("reacher", a.fit, a.method, a.settings, 1, a.hi)
