"""Shared Integral model with a frozen pretrained image model as a training target.

A linear probe showed that pooled patch features of a frozen DINOv2 carry PushT block
position and angle more precisely than the shared latent. Here a training-only head maps
each latent to those 4x4 pooled patch features of the same image, standardized within
each task stratum of the batch. The teacher and the
head are never used at inference. Network, replay, batch, optimizer, seeds and inference
inputs are those of omni_v12_integral at the four-fold schedule.
"""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from . import omni_v12_integral as base
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import SEEDS

FACTOR = 16
UPDATES = FACTOR * 9600
SNAPSHOTS = [38400, 76800, 115200, 153600]
ROOT = Path("/workspace/fiber_platonic16/fit")
TEACHER = "facebook/dinov2-with-registers-base"
SIDE = 168
WEIGHT = 0.3
PROTOCOL = (
    "More updates, width and PushT data left PushT development success level. A ridge probe on 12,000 "
    "PushT frames gave block error 3.8 px and angle error 3.4 degrees from frozen DINOv2 4x4 pooled "
    "patches against 6.7 px and 6.3 degrees from the shared latent. Registered before any score: add a "
    "training-only head from the latent to those teacher features, standardized within each task stratum of the batch, cosine loss weight 0.3, sixteen-fold "
    "schedule (registered after the four-fold run scored 1,031/1,152 against 988 and 1,019 for two standard runs, with linear block readout 5.8 px and 4.1 degrees against 9.4 px and 9.9 degrees), and compare on the same development starts with the standard sixteen-fold run at equal "
    "updates. Lost successes are reported. No public evaluation unless development improves."
)
teacher = None
original = base.build


def build(mode):
    net = original(mode)
    net.platonic = torch.nn.Sequential(
        torch.nn.Linear(256, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 16 * 768)
    )
    return net


@torch.no_grad()
def target(pixels):
    x = pixels.permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, size=(SIDE, SIDE), mode="bilinear", antialias=False, align_corners=False)
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    h = teacher(pixel_values=(x - mean) / std).last_hidden_state[:, 5:]
    n, p, d = h.shape
    side = SIDE // 14
    assert p == side * side and d == 768
    grid = F.adaptive_avg_pool2d(h.view(n, side, side, d).permute(0, 3, 1, 2).float(), 4)
    # Remove what every image of a scene family shares. The raw features are
    # dominated by one common direction, which a head can match without pose.
    grid = base.strata(grid.flatten(2).transpose(1, 2))
    grid = (grid - grid.mean(1, keepdim=True)) / grid.std(1, keepdim=True).clamp_min(1.0e-4)
    return F.normalize(grid.flatten(0, 1), dim=-1)


def loss(net, pixels, past, u, y, mode):
    shape = (len(pixels), 1, 1, 1, 3)
    gain = torch.empty(shape, device=pixels.device).uniform_(0.97, 1.03)
    bias = torch.empty(shape, device=pixels.device).uniform_(-2.0, 2.0)
    pixels = (pixels * gain + bias).clamp_(0.0, 255.0)
    flat = pixels.flatten(0, 1)
    z = net.encoder(flat)
    a, b, g = z.reshape(len(pixels), 3, -1).unbind(1)
    control = net.commands(a, g, past)
    near = net.commands(a, b, past)
    step = net.next_state(a, u, past)

    inv = base.cost(control, y, mode) + 0.65 * base.cost(near, u, mode)
    with torch.autocast("cuda", enabled=False):
        match, spread = base.within(step, a, b)
    score, heading, acc = base.contrast(net, a, past, u, step, b, mode)
    want = target(flat)
    got = F.normalize(net.platonic(z).float().view(len(z), 16, 768), dim=-1)
    align = 1 - (got * want).sum(-1).mean()
    total = inv + 0.25 * match + 0.10 * spread + WEIGHT * align
    mae = (control - y).abs().view(4, -1).mean(1)
    return total, torch.cat([torch.stack([total, inv, match, score, align, acc]), mae]).detach()


def configure():
    assert (base.UPDATES, base.BATCH, base.SNAPSHOTS[-1]) == (9600, 128, 9600)
    base.UPDATES = UPDATES
    base.SNAPSHOTS = SNAPSHOTS
    base.ROOT = ROOT
    base.build = build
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
        teacher=TEACHER,
        side=SIDE,
        weight=WEIGHT,
    )
    note = ROOT / "extend.json"
    if note.exists():
        assert read(note) == spec
    else:
        save_json(note, spec)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.12)
    torch.backends.cudnn.allow_tf32 = True
    from transformers import AutoModel

    teacher = AutoModel.from_pretrained(TEACHER).cuda().eval().requires_grad_(False)
    replay = [base.data(t) for t in base.TASKS]
    for s in a.fit:
        base.train(replay, "integral", s)
