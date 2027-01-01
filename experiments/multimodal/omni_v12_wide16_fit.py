"""Capacity test for the shared Integral model at the sixteen-fold schedule.

Inner convolution widths double, the inverse hidden width goes from 768 to 2048 and the
predictor from 512 to 1024. Interfaces, latent size, loss, replay, batch, optimizer, seeds
and inference inputs are those of omni_v12_integral.
"""

import argparse
from pathlib import Path

import torch

from . import omni_v12_control as core
from . import omni_v12_integral as base
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import SEEDS

FACTOR = 16
UPDATES = FACTOR * 9600
SNAPSHOTS = [38400, 76800, 115200, 153600]
ROOT = Path("/workspace/fiber_wide16/fit")
PROTOCOL = (
    "At the four-fold schedule the wider network raised PushT and Cube development success over the "
    "standard width on two seeds at equal updates, by less than sixteen-fold training did. Registered "
    "before any score of this run: train the wider network on the sixteen-fold schedule, three seeds, "
    "and compare each snapshot with the standard-width sixteen-fold run on the same development starts. "
    "Lost successes are reported. Public Strict only once, at the final snapshot, if development improves."
)


def build(mode):
    assert mode == "integral"
    net = core.DirectJEPA(**base.CFG)
    b = core.block
    net.encoder.cnn = torch.nn.Sequential(
        b(3, 96, 4, 2, 1),
        b(96, 128, 4, 2, 1),
        b(128, 64),
        b(64, 192, 4, 2, 1),
        b(192, 256),
        b(256, 96),
    )
    net.inverse = core.mlp(net.inverse[0].in_features, net.inverse[-1].out_features, 2048)
    net.predict = core.mlp(net.predict[0].in_features, net.predict[-1].out_features, 1024)

    def replace(layer):
        for k, child in layer.named_children():
            if isinstance(child, torch.nn.BatchNorm2d):
                setattr(layer, k, torch.nn.GroupNorm(8, child.num_features))
            else:
                replace(child)

    replace(net.encoder)
    return net


def configure():
    assert (base.UPDATES, base.BATCH, base.SNAPSHOTS[-1]) == (9600, 128, 9600)
    base.UPDATES = UPDATES
    base.SNAPSHOTS = SNAPSHOTS
    base.ROOT = ROOT
    base.build = build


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
    torch.cuda.set_per_process_memory_fraction(0.2)
    torch.backends.cudnn.allow_tf32 = True
    replay = [base.data(t) for t in base.TASKS]
    for s in a.fit:
        base.train(replay, "integral", s)
