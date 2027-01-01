"""Per-task weights with the shared method: sixteen-fold Integral schedule on one task.

Step two of the comparison design (one method and one set of hyperparameters, per-task weights
allowed). Nothing about the network, loss, batch, optimizer, seeds or schedule changes from
omni_v12_extend16_fit. The four equal 32-example strata of each minibatch are all drawn from the
single task named by SOLO_TASK, so stratum-wise action scaling and contrast are computed exactly
as in the shared run. No inference input changes.
"""

import argparse
import os
from pathlib import Path

import torch

from . import omni_v12_integral as base
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import SEEDS

FACTOR = 16
UPDATES = FACTOR * 9600
SNAPSHOTS = [38400, 76800, 115200, 153600]
TASK = os.environ.get("SOLO_TASK", "pusht")
assert TASK in base.TASKS
ROOT = Path(f"/workspace/fiber_solo_{TASK}/fit")
PROTOCOL = (
    "Registered before any score: train the identical sixteen-fold model on one task only, four 32-example "
    "strata per minibatch all from that task, same seeds, optimizer and schedule. Score every snapshot on "
    "the same development starts in the same harness and compare with the shared sixteen-fold model "
    "(1,030, 1,036, 1,042, 1,043 of 1,152; PushT 238 of 288 at the final snapshot). Per-task weights are "
    "reported as a separate track and are not eligible for promotion as the one shared model."
)


def configure():
    assert (base.UPDATES, base.BATCH, base.SNAPSHOTS[-1]) == (9600, 128, 9600)
    base.UPDATES = UPDATES
    base.SNAPSHOTS = SNAPSHOTS
    base.ROOT = ROOT
    base.TASKS = [TASK] * 4


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", choices=SEEDS, nargs="+", type=int, default=SEEDS)
    a = p.parse_args()
    configure()
    ROOT.mkdir(parents=True, exist_ok=True)
    spec = dict(
        code=file_digest(Path(__file__)),
        parent=file_digest(Path(base.__file__)),
        factor=FACTOR,
        updates=UPDATES,
        snapshots=SNAPSHOTS,
        batch=base.BATCH,
        task=TASK,
        protocol=PROTOCOL,
    )
    note = ROOT / "extend.json"
    if note.exists():
        assert read(note) == spec
    else:
        save_json(note, spec)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.11)
    torch.backends.cudnn.allow_tf32 = True
    replay = [base.data(TASK)] * 4
    for s in a.fit:
        base.train(replay, "integral", s)
