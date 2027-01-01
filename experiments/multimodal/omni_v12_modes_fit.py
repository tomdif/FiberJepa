"""Shared Integral model with a four-mode command head.

Every representation, sampling, capacity and controller change tried on PushT has been null; only
training length moved it. The inverse is a single regression, which returns the mean when replay
holds several different command chunks for like (state, goal) pairs, and the public failures end
with the agent stopped beside a displaced block. Here the last inverse layer emits four command
chunks and four logits. Training fits only the chunk closest to the replay target (5% of samples a
random chunk, so none starves) and trains the logits to name it. Inference issues the chunk with
the largest logit: one deterministic pass, no sampling, no search. Encoder, predictor, replay,
batch, optimizer, seeds and inference inputs are those of omni_v12_integral at the four-fold schedule.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from . import omni_v12_control as core
from . import omni_v12_integral as base
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import SEEDS

FACTOR = 4
UPDATES = FACTOR * 9600
SNAPSHOTS = [19200, 38400]
ROOT = Path("/workspace/fiber_modes/fit")
K = 4
EXPLORE = 0.05
WEIGHT = 0.05
PROTOCOL = (
    "Registered before any score: four command chunks and four logits from the last inverse layer; "
    "the chunk with the lowest mean absolute error to the replay target is fitted with the unchanged "
    "command cost (a random chunk for 5% of samples), cross-entropy on the logits toward that chunk at "
    "weight 0.05, for both the goal and the next-frame command terms; inference takes the largest "
    "logit. Four-fold schedule; compare on the same development starts with the two standard "
    "four-fold runs at equal updates (981 and 992 at 19,200; 988 and 1,019 at 38,400 of 1,152; PushT "
    "202 to 220). Lost successes are reported. No public evaluation unless development improves."
)
build0 = base.build


class Modes(core.DirectJEPA):
    def modes(self, z, goal, prev):
        inp = torch.cat((z, goal, goal - z, prev.flatten(1) * 3), -1)
        out = self.inverse(inp).float()
        n = K * self.chunk * self.axes
        return out[:, :n].reshape(-1, K, self.chunk, self.axes).tanh(), out[:, n:]

    def commands(self, z, goal, prev):
        chunks, logits = self.modes(z, goal, prev)
        return chunks[torch.arange(len(chunks), device=chunks.device), logits.argmax(1)]


def build(mode):
    net = build0(mode)
    last = net.inverse[-1]
    net.inverse[-1] = torch.nn.Linear(last.in_features, K * net.chunk * net.axes + K)
    net.__class__ = Modes
    return net


def pick(net, z, goal, past, target):
    chunks, logits = net.modes(z, goal, past)
    with torch.no_grad():
        win = (chunks - target[:, None]).abs().mean((2, 3)).argmin(1)
        free = torch.rand(len(win), device=win.device) < EXPLORE
        win = torch.where(free, torch.randint_like(win, K), win)
    chosen = chunks[torch.arange(len(win), device=win.device), win]
    return chosen, F.cross_entropy(logits, win), (logits.argmax(1) == win).float().mean()


def loss(net, pixels, past, u, y, mode):
    shape = (len(pixels), 1, 1, 1, 3)
    gain = torch.empty(shape, device=pixels.device).uniform_(0.97, 1.03)
    bias = torch.empty(shape, device=pixels.device).uniform_(-2.0, 2.0)
    pixels = (pixels * gain + bias).clamp_(0.0, 255.0)
    a, b, g = net.encoder(pixels.flatten(0, 1)).reshape(len(pixels), 3, -1).unbind(1)
    control, ce, hit = pick(net, a, g, past, y)
    near, ce_near, _ = pick(net, a, b, past, u)
    step = net.next_state(a, u, past)
    inv = base.cost(control, y, mode) + 0.65 * base.cost(near, u, mode)
    with torch.autocast("cuda", enabled=False):
        match, spread = base.within(step, a, b)
    score, heading, acc = base.contrast(net, a, past, u, step, b, mode)
    total = inv + 0.25 * match + 0.10 * spread + WEIGHT * (ce + 0.65 * ce_near)
    mae = (control - y).abs().view(4, -1).mean(1)
    # Slots four and five report the logit cross-entropy and how often the largest logit names the fitted chunk.
    return total, torch.cat([torch.stack([total, inv, match, score, ce, hit]), mae]).detach()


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
        modes=K,
        explore=EXPLORE,
        weight=WEIGHT,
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
