"""Sixteen-fold shared Integral schedule with the reserve and the spare PushT episodes added.

A third of each PushT stratum comes from the existing replay, a third from the reserve replay of
omni_v12_more_cache and the rest from the spare replay of omni_v12_spare_cache. Network, loss,
batch, optimizer, seeds, the other three domains and all inference inputs are those of the
sixteen-fold run.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_control as core
from . import omni_v12_integral as base
from . import omni_v12_more_cache as more
from . import omni_v12_spare_cache as spare
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import SEEDS

FACTOR = 16
UPDATES = FACTOR * 9600
SNAPSHOTS = [38400, 76800, 115200, 153600]
ROOT = Path("/workspace/fiber_spare/fit")
PROTOCOL = (
    "Doubling PushT episodes raised imagine-and-select on 1,431 development episodes from 1,289 to "
    "1,324 and public Strict PushT from 808 to 843 of 900. Registered before any score: add the spare "
    "PushT episodes of the earlier generation, none of them public, in a CLEAR manifest, a held panel, "
    "the fresh development file or a registered evaluation set, and train the sixteen-fold schedule "
    "unchanged. Compare with the added-data run under the same controller on the same development "
    "starts. Lost successes are reported. Public Strict once, at the final snapshot, if development improves."
)


def extra(mod):
    spec = read(mod.OUT / "more.json")
    assert read(mod.OUT / "progress.json") == dict(
        processed=len(spec["episodes"]), split=file_digest(mod.OUT / "more.json")
    )
    assert spec["code"] == file_digest(Path(mod.__file__))
    local = Path("/dev/shm") / mod.OUT.parent.name  # byte copy of the replay; the network volume reads too slowly
    src = local if local.exists() else mod.OUT
    assert all((src / (k + ".npy")).stat().st_size == (mod.OUT / (k + ".npy")).stat().st_size for k in ("rgb", "actions"))
    x = tuple(np.load(src / (k + ".npy"), mmap_mode="r") for k in ("rgb", "actions"))
    n = np.array(spec["lengths"])
    assert n.min() > 30 and n.sum() == len(x[0]) == len(x[1])
    return x, (n.cumsum() - n, n)


def data(task):
    fn, cache, layout = base.data(task)
    if task != "pusht":
        return fn, cache, layout
    (xa, sa), (xb, sb) = extra(more), extra(spare)
    assert not set(read(more.OUT / "more.json")["episodes"]) & set(read(spare.OUT / "more.json")["episodes"])

    def draw(_, rng, model, count, dev, gap, drop, arrival, __):
        k = count // 3
        a = fn(cache, rng, model, k, dev, gap, drop, arrival, layout)
        b = core.batch(xa, rng, model, k, dev, gap, drop, arrival, sa)
        c = core.batch(xb, rng, model, count - 2 * k, dev, gap, drop, arrival, sb)
        return tuple(torch.cat(v) for v in zip(a, b, c, strict=True))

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
        spare=file_digest(spare.OUT / "more.json"),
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
