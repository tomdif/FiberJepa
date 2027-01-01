"""Independent repeat of the standard four-fold shared Integral run.

Three changed four-fold runs (decorrelation, detour pairs, DINOv2 target) all scored 221 or 222 of
288 on PushT development starts at 38,400 updates against 202 for the standard run. This repeat
changes nothing but the random streams (initial weights and replay draws), to measure how far the
standard recipe moves between runs. Same network, loss, replay, batch, optimizer and schedule.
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
SNAPSHOTS = [19200, 38400]
ROOT = Path("/workspace/fiber_repeat/fit")
PROTOCOL = (
    "Registered before any score: repeat the standard four-fold run with the torch seed offset by 7919 "
    "before the network is built and 1,000 replay draws discarded before the first batch. Score both "
    "snapshots on the same development starts. The spread against the original run (981 and 988 of "
    "1,152; PushT 209 and 202) is the yardstick for the changed runs."
)
build0, sample0 = base.build, base.sample
state = dict(burned=False)


def build(mode):
    torch.manual_seed(torch.initial_seed() + 7919)
    return build0(mode)


def sample(replay, net, rng, *args, **kwargs):
    if not state["burned"]:
        rng.random(1000)
        state["burned"] = True
    return sample0(replay, net, rng, *args, **kwargs)


def configure():
    assert (base.UPDATES, base.BATCH, base.SNAPSHOTS[-1]) == (9600, 128, 9600)
    base.UPDATES = UPDATES
    base.SNAPSHOTS = SNAPSHOTS
    base.ROOT = ROOT
    base.build = build
    base.sample = sample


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
        state["burned"] = False
        base.train(replay, "integral", s)
