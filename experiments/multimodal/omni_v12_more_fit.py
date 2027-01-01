"""Sixteen-fold shared Integral schedule with the unused PushT reserve episodes added.

Half of each PushT stratum comes from the existing replay and half from the reserve replay
built by omni_v12_more_cache. Network, loss, batch, optimizer, seeds, the other three
domains and all inference inputs are those of the sixteen-fold run.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_control as core
from . import omni_v12_integral as base
from . import omni_v12_more_cache as more
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import SEEDS

FACTOR = 16
UPDATES = FACTOR * 9600
SNAPSHOTS = [38400, 76800, 115200, 153600]
ROOT = Path("/workspace/fiber_more/fit")
PROTOCOL = (
    "The shared model trains on 4,197 of 18,685 PushT episodes. Wider networks, refresh length and seed "
    "averaging left PushT development success near the sixteen-fold level. Registered before any score: "
    "add the reserve PushT episodes, none of them in a public manifest, held panel or development file, "
    "and train the sixteen-fold schedule unchanged. Compare each snapshot with the sixteen-fold run on "
    "the same development starts. Lost successes are reported. Public Strict once, at the final snapshot."
)


def data(task):
    fn, cache, layout = base.data(task)
    if task != "pusht":
        return fn, cache, layout
    spec = read(more.OUT / "more.json")
    assert read(more.OUT / "progress.json") == dict(
        processed=len(spec["episodes"]), split=file_digest(more.OUT / "more.json")
    )
    assert spec["code"] == file_digest(Path(more.__file__))
    extra = tuple(np.load(more.OUT / (k + ".npy"), mmap_mode="r") for k in ("rgb", "actions"))
    n = np.array(spec["lengths"])
    assert n.min() > 30 and n.sum() == len(extra[0]) == len(extra[1])
    segments = (n.cumsum() - n, n)

    def draw(_, rng, model, count, dev, gap, drop, arrival, __):
        a = fn(cache, rng, model, count // 2, dev, gap, drop, arrival, layout)
        b = core.batch(extra, rng, model, count - count // 2, dev, gap, drop, arrival, segments)
        return tuple(torch.cat(v) for v in zip(a, b, strict=True))

    return draw, cache, layout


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
        more=file_digest(more.OUT / "more.json"),
    )
    note = ROOT / "extend.json"
    if note.exists():
        assert read(note) == spec
    else:
        save_json(note, spec)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.11)
    torch.backends.cudnn.allow_tf32 = True
    replay = [data(t) for t in base.TASKS]
    for s in a.fit:
        base.train(replay, "integral", s)
