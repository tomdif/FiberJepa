"""Stretch the shared Integral schedule to four times as many updates.

The network, loss, replay, batch size, optimizer, seeds and data order rule
are those of omni_v12_integral. Only the update count and snapshot list
change, so the cosine decay covers the longer run. No inference input changes.
"""

import argparse
from pathlib import Path

import torch

from . import omni_v12_integral as base
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import SEEDS

FACTOR = 4
UPDATES = FACTOR * 9600
SNAPSHOTS = [9600, 19200, 28800, 38400]
ROOT = Path("/workspace/fiber_extend/fit")
PROTOCOL = (
    "The shared four-domain Integral model drew about 307,000 windows per domain, fewer than the "
    "single-domain controllers. Train the identical model for four times as many updates with the same "
    "batch of 32 windows per domain and report every snapshot. Screen on internal development starts with "
    "the three-command policy against the 9,600-update parent in the same harness. Lost parent successes "
    "block promotion. Public Strict is a single confirmation at the final snapshot, compared with the "
    "parent and with published joint Direct. A null result means the gap to single-domain training has "
    "another cause."
)


def configure():
    assert (base.UPDATES, base.BATCH, base.SNAPSHOTS[-1]) == (9600, 128, 9600)
    base.UPDATES = UPDATES
    base.SNAPSHOTS = SNAPSHOTS
    base.ROOT = ROOT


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
    replay = [base.data(t) for t in base.TASKS]
    for s in a.fit:
        base.train(replay, "integral", s)
