"""Stretch the shared Integral schedule to sixteen times as many updates.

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

FACTOR = 16
UPDATES = FACTOR * 9600
SNAPSHOTS = [38400, 76800, 115200, 153600]
ROOT = Path("/workspace/fiber_extend16/fit")
PROTOCOL = (
    "The four-fold schedule raised PushT development success at its halfway snapshot with other domains "
    "level. Registered before its final or public scores: train the identical model for sixteen times the "
    "original updates, same batch, seeds and optimizer, cosine stretched. Compare every snapshot with the "
    "9,600-update parent and the four-fold run on the same development starts in the same harness. Lost "
    "parent successes block promotion. Public Strict only as a single confirmation at the final snapshot."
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
