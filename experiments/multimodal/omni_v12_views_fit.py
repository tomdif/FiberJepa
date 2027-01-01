"""Shared Integral model with same-state view pairs and a decorrelation term.

arXiv 2610.39302 ties a shared latent across models to two ingredients together: positive pairs
that are two observations of the same world state, and a whitening constraint. The decorrelation
term alone (omni_v12_white_fit) raised development success but lowered seed agreement. Here each
image also gets a second, photometrically altered view (channel mixing, contrast, brightness,
noise; no spatial change, since position is state) and the two latents are pulled together after
removing the task-stratum mean. Network, replay, batch, optimizer, seeds and inference inputs are
those of omni_v12_integral at the four-fold schedule. No external model, released pixels only.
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
ROOT = Path("/workspace/fiber_views/fit")
WEIGHT = 0.1
PULL = 0.5
PROTOCOL = (
    "Registered before any score: decorrelation as in omni_v12_white_fit at weight 0.1, plus one minus "
    "the cosine between the latents of each image and of a photometric second view (3x3 channel mix "
    "with 0.3 noise around identity, contrast 0.6 to 1.4, brightness +-30, pixel noise up to 8), both "
    "centered on the task-stratum mean, at weight 0.5. Four-fold schedule. Compare with the standard "
    "and decorrelation four-fold runs on the same development starts, together with seed agreement "
    "and effective rank. Lost successes are reported. No public evaluation unless development improves."
)
original = base.loss
record = {}


def decorrelate(z):
    x = z - z.mean(1, keepdim=True)
    cov = x.transpose(1, 2) @ x / (x.shape[1] - 1)
    off = cov - torch.diag_embed(cov.diagonal(dim1=1, dim2=2))
    return off.square().sum((1, 2)).mean() / z.shape[-1]


def loss(net, pixels, past, u, y, mode):
    hook = net.encoder.register_forward_hook(lambda m, i, o: record.__setitem__("z", o))
    try:
        total, stats = original(net, pixels, past, u, y, mode)
    finally:
        hook.remove()
    z = record.pop("z")
    # Strata follow the batch axis. Pool the three images of each sample within its task.
    extra = decorrelate(base.strata(z.float().reshape(len(pixels), 3, -1)).flatten(1, 2))
    stats = stats.clone()
    flat = pixels.flatten(0, 1).float()
    n = len(flat)
    mix = torch.eye(3, device=flat.device) + 0.3 * torch.randn(n, 3, 3, device=flat.device)
    mix = mix / mix.sum(2, keepdim=True).clamp_min(0.3)
    view = torch.einsum("nhwc,ndc->nhwd", flat, mix)
    mean = view.mean((1, 2, 3), keepdim=True)
    shape = (n, 1, 1, 1)
    view = (view - mean) * torch.empty(shape, device=flat.device).uniform_(0.6, 1.4) + mean
    view = view + torch.empty(shape, device=flat.device).uniform_(-30.0, 30.0)
    view = view + torch.randn_like(view) * torch.empty(shape, device=flat.device).uniform_(0.0, 8.0)
    other = net.encoder(view.clamp_(0.0, 255.0)).float().reshape(len(pixels), 3, -1)
    first = z.float().reshape(len(pixels), 3, -1)
    a, b = base.strata(first).flatten(1, 2), base.strata(other).flatten(1, 2)
    center = 0.5 * (a.mean(1, keepdim=True) + b.mean(1, keepdim=True)).detach()
    pull = 1 - torch.nn.functional.cosine_similarity(a - center, b - center, dim=-1).mean()
    stats[4] = pull.detach()
    return total + WEIGHT * extra + PULL * pull, stats


def configure():
    assert (base.UPDATES, base.BATCH, base.SNAPSHOTS[-1]) == (9600, 128, 9600)
    base.UPDATES = UPDATES
    base.SNAPSHOTS = SNAPSHOTS
    base.ROOT = ROOT
    base.loss = loss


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
        weight=WEIGHT,
        pull=PULL,
    )
    note = ROOT / "extend.json"
    if note.exists():
        assert read(note) == spec
    else:
        save_json(note, spec)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.16)
    torch.backends.cudnn.allow_tf32 = True
    replay = [base.data(t) for t in base.TASKS]
    for s in a.fit:
        base.train(replay, "integral", s)
