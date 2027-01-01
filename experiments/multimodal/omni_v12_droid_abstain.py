"""An abstention diagnostic fixed from development image differences.
Reject minimal visual evidence or scene-wide changes. Decisions use RGB only.
"""

from pathlib import Path

import numpy as np
import torch

from .omni_v12_droid_arc import dataset_index, validation
from .omni_v12_droid_path_cache import OUT, SHARDS, digest, load, save
from .omni_v12_droid_path_score import benchmark_inputs


def reject(x):
    # An almost unchanged image has under 1% high-contrast channel changes.
    # A majority of changed pixels suggests a camera or exposure change.
    motion = (x[:, 0].float() - x[:, 1]).abs().numpy()
    rate = np.mean(motion > 28, axis=(1, 2, 3))
    return (rate < 0.01) | (rate > 0.5), rate


def main():
    torch.set_num_threads(1)
    path = OUT / "gate" / "plan.json"
    cfg = dict(
        source=digest(Path(__file__)),
        mode="predict zero outside [1%,50%] of channels changing by >28",
        decisions={},
    )
    for k in ["reserve", "bench"]:
        if k == "bench":
            x, _ = benchmark_inputs()
        else:
            x, _, _ = validation(dataset_index(SHARDS), "reserve")
        flags, r = reject(x)
        cfg["decisions"][k] = dict(mask=flags.tolist(), rates=r.tolist())
    if path.exists():
        assert load(path) == cfg
    else:
        save(path, cfg)


if __name__ == "__main__":
    main()
