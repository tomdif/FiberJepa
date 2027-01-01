"""Shared Integral model with a regression rollout loss on its own predictor.

Finding that motivates it (December 21): the shared predictor is fitted by cosine and in-batch
identification only, and chained for five chunks it is no better than predicting no change; a dynamics
head fitted afterwards on the frozen latents memorises training episodes (the demonstration's own
commands are imagined to miss the goal in 32% of held-out PushT pairs against 6% of training pairs).
Here the predictor is also trained by squared error against the stop-gradient encoder latent, chained
for three chunks on its own outputs, so the latent is shaped to be predictable in the metric that
planning uses. Encoder, inverse, replay, optimizer, seeds and inference inputs are those of
omni_v12_integral at the sixteen-fold schedule (omni_v12_roll_fit is the four-fold run); each sample carries two more frames (ten and fifteen
steps ahead) and their command chunks, drawn after the standard draws so those are unchanged.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_control as core
from . import omni_v12_integral as base
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import SEEDS

FACTOR = 16
UPDATES = FACTOR * 9600
SNAPSHOTS = [38400, 76800, 115200, 153600]
ROOT = Path("/workspace/fiber_roll16/fit")
CHUNKS = 3
WEIGHT = 1.0
PROTOCOL = (
    "Registered before any score: add WEIGHT times the mean over three chained chunks of the squared "
    "error between the predictor's output (fed its own previous output) and the stop-gradient encoder "
    "latent of the real frame. Sixteen-fold schedule, started after one four-fold fit scored 437 of 477 with imagine-and-select against 427 for its control. Report (1) development starts against the standard "
    "sixteen-fold run (1,030, 1,036, 1,042, 1,043 of 1,152 by snapshot), (2) the imagined end "
    "distance of demonstration commands on held-out and training PushT pairs using the model's own "
    "predictor, (3) imagine-and-select with that predictor in place of the per-task dynamics head."
)
batch0 = core.batch


def batch(cache, rng, model, n, dev, goal_max, history_drop, arrival=0.0, layout=None):
    """core.batch with identical draws, plus frames at 2k and 3k steps and the command chunks to reach them."""
    images, actions = cache
    k, h = model.chunk, model.history
    assert goal_max >= CHUNKS * k
    if layout is None:
        eps = rng.integers(len(images), size=n)
        t = rng.integers(0, images.shape[1] - goal_max, size=n)
    else:
        offsets, lengths = layout
        eps = rng.integers(len(lengths), size=n)
        t = rng.integers(0, lengths[eps] - goal_max)
    gap = rng.integers(k, goal_max + 1, size=n)
    gap[rng.random(n) < 0.35] = min(25, goal_max)
    if arrival:
        near = rng.random(n) < arrival
        gap[near] = rng.integers(0, k, size=near.sum())
    grid = np.stack([t, t + k, t + gap] + [t + j * k for j in range(2, CHUNKS + 1)], axis=1)
    prev_idx = t[:, None] + np.arange(-h, 0)[None]
    y = t[:, None] + np.arange(CHUNKS * k)[None]
    if layout is None:
        obs = images[eps[:, None], grid]
        prev = actions[eps[:, None], np.maximum(0, prev_idx)].copy()
        future = actions[eps[:, None], y]
    else:
        base_ = offsets[eps, None]
        obs = images[base_ + grid]
        prev = actions[base_ + np.maximum(0, prev_idx)].copy()
        future = actions[base_ + y]
    prev[prev_idx < 0] = 0
    prev[rng.random(n) < history_drop] = 0
    desired = future[:, :k].copy()
    desired[np.arange(k)[None] >= gap[:, None]] = 0.0
    return tuple(
        torch.from_numpy(np.ascontiguousarray(x)).to(dev, non_blocking=True)
        for x in (obs, prev, future, desired)
    )


def loss(net, pixels, past, u, y, mode):
    k = net.chunk
    shape = (len(pixels), 1, 1, 1, 3)
    gain = torch.empty(shape, device=pixels.device).uniform_(0.97, 1.03)
    bias = torch.empty(shape, device=pixels.device).uniform_(-2.0, 2.0)
    pixels = (pixels * gain + bias).clamp_(0.0, 255.0)
    z = net.encoder(pixels.flatten(0, 1)).reshape(len(pixels), 2 + CHUNKS, -1)
    a, b, g = z[:, 0], z[:, 1], z[:, 2]
    targets = [b] + [z[:, 2 + j] for j in range(1, CHUNKS)]
    u0 = u[:, :k]
    control = net.commands(a, g, past)
    near = net.commands(a, b, past)
    step = net.next_state(a, u0, past)
    inv = base.cost(control, y, mode) + 0.65 * base.cost(near, u0, mode)
    with torch.autocast("cuda", enabled=False):
        match, spread = base.within(step, a, b)
    score, heading, acc = base.contrast(net, a, past, u0, step, b, mode)
    state, prev, roll, last = step, u0, 0.0, None
    for j in range(CHUNKS):
        if j:
            cmd = u[:, j * k : (j + 1) * k]
            state, prev = net.next_state(state, cmd, prev), cmd
        last = (state.float() - targets[j].detach().float()).square().mean()
        roll = roll + last / CHUNKS
    total = inv + 0.25 * match + 0.10 * spread + WEIGHT * roll
    mae = (control - y).abs().view(4, -1).mean(1)
    # Slots four and five report the mean rollout error and the error at the last chunk.
    return total, torch.cat([torch.stack([total, inv, match, score, roll.detach(), last.detach()]), mae]).detach()


def configure():
    assert (base.UPDATES, base.BATCH, base.SNAPSHOTS[-1]) == (9600, 128, 9600)
    base.UPDATES = UPDATES
    base.SNAPSHOTS = SNAPSHOTS
    base.ROOT = ROOT
    base.loss = loss
    core.batch = batch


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
        chunks=CHUNKS,
        weight=WEIGHT,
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
