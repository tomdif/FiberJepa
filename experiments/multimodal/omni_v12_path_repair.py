"""Can a predicted miss be converted to one correction of an entire action tape?

The same head maps the start, goal, command history, planned actions and
forecast residual into corrections on every environment. Training uses
only RGB and commands. A matched control blanks out the final forecast.
"""

import argparse
import fcntl
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("feedback", "blank")
UPDATES = 1800
GROUP = 48
LR = 0.00045


class Repair(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(4 * 256 + 150, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 125),
        )
        nn.init.zeros_(self.layer[-1].weight)
        nn.init.zeros_(self.layer[-1].bias)

    def forward(self, features):
        return self.layer(features).reshape(-1, 25, 5)


def features(start, goal, prev, action, end, mode):
    assert mode in MODES
    error = goal - end if mode == "feedback" else torch.zeros_like(goal)
    return torch.cat((start, goal, goal - start, error, prev.flatten(1) * 3, action.flatten(1) * 3), 1)


def correct(delta, base, mask):
    # Compose in pre-squash action coordinates without disturbing exact zeros.
    change = delta.tanh()
    return ((base + change) / (1 + base * change).clamp_min(1.0e-6)).clamp(-1, 1) * mask


def unroll(net, z, goal, history, mask, tape=None):
    blocks = []
    for i in range(5):
        cmd = (net.commands(z, goal, history) if tape is None else tape[:, 5 * i : 5 * i + 5]) * mask
        z = net.next_state(z, cmd, history)
        history = cmd
        blocks.append(cmd)
    return torch.cat(blocks, 1), z


def distance(end, goal):
    return (end - goal).square().mean(-1)


def objective(path, target, scale, mask):
    # Each active axis is measured in RMS command units from training.
    delta = (path - target) / scale
    accumulated = delta.cumsum(dim=1)
    size = torch.arange(1, 26, device=delta.device).sqrt()[None, :, None]

    def error(d):
        cost = F.smooth_l1_loss(d, torch.zeros_like(d), beta=0.4, reduction="none") * mask
        return cost.sum((1, 2)) / (25 * mask.sum((1, 2)))

    return 0.45 * error(delta) + 0.55 * error(accumulated / size)


def prepare(net, fit, bank):
    values = []
    meta = {}
    for task in bank.TASKS:
        p = bank.BANK / f"{task}.json"
        m = bank.read(p)
        f = bank.FILES / f"{task}.pt"
        assert m["source"] == bank.file_digest(Path(bank.__file__))
        assert m["sha"] == bank.file_digest(f)
        assert m["parents"][str(fit)] == bank.file_digest(bank.ROOT / f"integral/integral_{fit}/ema_9600.pt")
        raw = torch.load(f, weights_only=True, map_location="cpu")
        assert raw["ids"].tolist() == m["index_ids"] and raw["t"].tolist() == m["time"]
        assert hashlib.sha256(raw["commands"].numpy().tobytes()).hexdigest() == m["actions"]
        assert not set(m["episodes"][: bank.N]) & set(m["episodes"][bank.N :])
        meta[task] = bank.file_digest(p)
        d = m["axes"]
        # Only the adapter handles unused coordinates. Scaling is used exclusively in the loss.
        mask = torch.zeros(1, 1, 5, device="cuda")
        mask[:, :, :d] = 1
        u = F.pad(raw["commands"].cuda(), (0, 5 - d))
        observed = u[:, :5]
        target = u[:, 5:].clamp(-1, 1)
        scale = target[: bank.N].square().mean((0, 1), keepdim=True).sqrt().clamp_min(0.05)
        start, goal = raw["frames"][fit].cuda().unbind(1)
        outputs = []
        for j in range(0, len(u), 512):
            sl = slice(j, j + 512)
            outputs.append(unroll(net, start[sl], goal[sl], observed[sl], mask))
        tape, end = [torch.cat(x) for x in zip(*outputs, strict=True)]
        values.append(
            (
                start,
                goal,
                observed,
                tape,
                end,
                target,
                mask.expand(len(u), -1, -1),
                scale.expand(len(u), -1, -1),
            )
        )
    return tuple(torch.cat(x) for x in zip(*values, strict=True)), meta


@torch.no_grad()
def evaluate(head, net, values, mode, bank):
    idx = torch.arange(bank.V, device="cuda") + bank.N
    idx = (idx[None] + torch.arange(4, device="cuda")[:, None] * (bank.N + bank.V)).flatten()
    z, g, h, b, e, y, mask, scale = [x[idx] for x in values]
    trial = correct(head(features(z, g, h, b, e, mode)), b, mask)
    _, after = unroll(net, z, g, h, mask, trial)
    safe = distance(after, g) < 0.75 * distance(e, g)
    base = objective(b, y, scale, mask)
    summary = {}
    for label, c in [
        ("initial", b),
        ("proposed", trial),
        ("guarded", torch.where(safe[:, None, None], trial, b)),
    ]:
        loss = objective(c, y, scale, mask)
        raw = ((c - y).abs() * mask).sum((1, 2)) / (25 * mask.sum((1, 2)))
        summary[label] = dict(
            error=loss.unflatten(0, (4, -1)).tolist(),
            mean_abs=raw.unflatten(0, (4, -1)).tolist(),
            gain=(loss < base).unflatten(0, (4, -1)).sum(1).tolist(),
            loss=(loss > base).unflatten(0, (4, -1)).sum(1).tolist(),
        )
    return dict(scores=summary, trigger=safe.unflatten(0, (4, -1)).sum(1).tolist())


def train(mode, fit, net, cert, values, meta, bank):
    root = bank.ROOT / f"comparison/path_repair/{fit}/{mode}"
    root.mkdir(exist_ok=True, parents=True)
    lock = (root / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.manual_seed(fit + 61423)
    head = Repair().cuda()
    spec = dict(
        mode=mode,
        fit=fit,
        parent=cert["sha"],
        data=meta,
        tasks=bank.TASKS,
        updates=UPDATES,
        group=GROUP,
        lr=LR,
        seed=fit + 61423,
        params=sum(p.numel() for p in head.parameters()),
        source=bank.file_digest(Path(__file__)),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        primary="Paired replay error. Always compare to the same parent, blank and guarded correction. No intermediate snapshot selection. Physical starts have separate criteria and both deadlines.",
    )
    p = root / "protocol.json"
    if not p.exists():
        bank.save_json(p, spec)
    assert bank.read(p) == spec
    model = bank.FILES / f"repair_{fit}_{mode}.pt"
    result = root / "score.json"
    if result.exists():
        assert bank.read(result)["sha"] == bank.file_digest(model)
        return
    assert not model.exists()
    rng = np.random.default_rng(fit + 61423)
    samples = rng.integers(0, bank.N, size=(UPDATES, 4, GROUP)) + np.arange(4)[None, :, None] * (
        bank.N + bank.V
    )
    draws = torch.from_numpy(samples.reshape(UPDATES, -1)).cuda()
    z, g, h, b, e, y, mask, scale = values
    inputs = features(z, g, h, b, e, mode)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, fused=True, weight_decay=0.018)
    before = time.monotonic()
    history = []
    total = 0.0
    for i, idx in enumerate(draws, 1):
        opt.param_groups[0]["lr"] = (
            LR * min(1.0, i / 80) * (0.07 + 0.93 * math.cos(i * math.pi / (2 * UPDATES)) ** 2)
        )
        opt.zero_grad(set_to_none=True)
        delta = head(inputs[idx])
        act = correct(delta, b[idx], mask[idx])
        loss = objective(act, y[idx], scale[idx], mask[idx]).mean() + 0.015 * delta.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        total = total + loss.detach()
        if i % 300 == 0:
            history.append(float(total / 300))
            assert np.isfinite(history[-1])
            print("loss", fit, mode, i, history[-1], round(time.monotonic() - before, 1), flush=True)
            total = 0.0
    summary = evaluate(head.eval(), net, values, mode, bank)
    protocol = bank.file_digest(p)
    bank.tr.core.atomic_save(model, dict(head=head.state_dict(), protocol=protocol, parent=cert["sha"]))
    record = dict(
        sha=bank.file_digest(model),
        protocol=protocol,
        draws=hashlib.sha256(samples.tobytes()).hexdigest(),
        train=history,
        seconds=time.monotonic() - before,
        peak=torch.cuda.max_memory_allocated(),
        **summary,
    )
    bank.save_json(result, record)
    print("done", fit, mode, summary["trigger"], flush=True)


def run(fit):
    from . import omni_v12_path_bank as bank

    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.065)
    torch.backends.cuda.matmul.allow_tf32 = False
    net, cert = bank.base.direct.get_model(fit, "integral", 9600)
    net = net.eval().cuda().requires_grad_(False)
    with torch.no_grad():
        values, meta = prepare(net, fit, bank)
    for mode in MODES:
        train(mode, fit, net, cert, values, meta, bank)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, required=True, choices=(3072, 3073, 3074))
    run(p.parse_args().fit)
