"""Cache frozen, visual forecasts of the eight paths for each possible witness.

A row represents one reset, one material and one horizon. The sequence of
commands on each path comes from the same fixed recording at nominal grip.
Every entry [row, i, j] depends on i's history through that horizon and j's
commands through it. The extra row with index 8 contains zero-memory forecasts.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from experiments.slip.data import BLOCK, HELD, LEARN, TEACHER, read_groups, sequence, teacher
from experiments.slip.fit import restore
from experiments.slip.model import advance, innovation, normalize, proposal
from experiments.slip.swap import validate
from experiments.tempo.tournament import REPEATS, STEPS
from experiments.transfer.records import read, require, sha, write
from fiber.pro.model import local

TIMES = (3, 6, 9, 12, 16, 21)
R = REPEATS
K = len(TIMES)
BASE = Path("models/slip/visual_0.pt")
DEST = Path("scratch/counter")
SPLITS = {"train": LEARN[:224], "dev": LEARN[224:], "extension": HELD}
assert set(LEARN).isdisjoint(HELD) and set(SPLITS["train"]).isdisjoint(SPLITS["dev"])


def backbone(device):
    for bundle, path in [("tempo-models", TEACHER), ("slip-fits", BASE)]:
        records = read(Path(f"benchmarks/artifacts/{bundle}.json"))["files"]
        require(sha(path) == records[str(path)]["sha256"], "Frozen model changed")
    return teacher(device), restore(BASE, device, "visual")


def memory(state, action, base, net):
    """The cumulative sum ends at the last *observed* frame of the witness."""
    x = state[:, :-1]
    f, frame, _, y, _ = proposal(base, x, action)
    discrepancy, w = innovation(x, y, state[:, 1:], frame)
    inc, _ = net.memory(f, discrepancy, w)
    return normalize(inc.cumsum(1))


def record(base, x, start, step, past):
    # Comparable snapshots in the initial object's local frame. Angles have
    # no branch cut. The path token averages all the predicted visual codes.
    r = start[..., 4:6]
    rel = torch.cat(
        (
            local(x[..., :2] - x[..., 2:4], x[..., 4:6]) / 32,
            local(x[..., 2:4] - start[..., 2:4], r) / 64,
            local(x[..., 4:6], r),
            local(x[..., 10:12], r) / 20,
            local(x[..., 12:14], r) / 16,
            x[..., 14:15] * 4,
        ),
        -1,
    )
    z = base.code(x)
    total = past + z
    return rel, torch.cat((z, total / step), -1), total


def keys(h):
    return tuple((q * h + 3) // 4 for q in range(1, 5))


def summary(start, frames, base, requested):
    """Return only the snapshots ending at each requested observation."""
    parts, saved, total = [], [], 0.0
    for step, x in enumerate(frames, 1):
        rel, z, total = record(base, x, start, step, total)
        saved.append(rel)
        if step in requested:
            parts.append(torch.cat((x[..., :6], z, *(saved[p - 1] for p in keys(step))), -1))
    return torch.stack(parts, -2)


def paths(first, commands, evidence, base, net):
    """No images after the reset enter this rollout. Memory is held fixed."""
    x = first
    for u in commands:
        x, _, _ = advance(net, base, x, u, evidence)
        yield x


def predicted(start, action, history, base, net, h):
    # At fixed h, synthesize each alternative j using only the memory of
    # the designated witness i. Index R is the no-evidence control.
    b = start.size(0)
    history = torch.cat([history, torch.zeros_like(history[:, :1])], 1)
    evidence = history[:, :, None].expand(-1, -1, R, -1).reshape(b * (R + 1) * R, -1)
    x = start[:, None, None].expand(-1, R + 1, R, -1).reshape(len(evidence), -1)
    u = action[:, None, :, :h].expand(-1, R + 1, -1, -1, -1).reshape(len(x), h, 2)
    frames = paths(x, u.unbind(1), evidence, base, net)
    return summary(x, frames, base, [h]).view(b, R + 1, R, -1)


def differences(action):
    """Number of identical initial commands, and mean distance by horizon."""
    d = action[:, :, None] - action[:, None]
    length = d.norm(dim=-1)
    prefix = (d == 0).all(-1).long().cumprod(-1).sum(-1)
    mean = length.cumsum(-1)[..., [h - 1 for h in TIMES]] / action.new_tensor(TIMES)
    return prefix, mean.movedim(-1, 1)


@torch.no_grad()
def build(base, net, state, action, check=True):
    if check:
        validate(state, action)
    require(state.size(1) == STEPS + 1 and action.size(1) == STEPS, "Route length")
    b = len(state) // R
    x0 = state[::R, 0].contiguous()
    require(
        torch.equal(x0[:, None].expand(-1, R, -1), state[:, 0].view(b, R, -1)), "Different starts"
    )
    commands = action.reshape(b, R, STEPS, 2)
    from_h = [h - 1 for h in TIMES]
    evidence = memory(state, action, base, net)[:, from_h].view(b, R, K, -1).transpose(1, 2)
    seen = (
        summary(state[:, 0], state[:, 1:].unbind(1), base, TIMES).view(b, R, K, -1).transpose(1, 2)
    )
    forecasts = torch.stack(
        [predicted(x0, commands, evidence[:, j], base, net, h) for j, h in enumerate(TIMES)], 1
    )
    prefix, distance = differences(commands)

    # Keep coordinates and trigonometric channels at full precision. Compress
    # context only. All methods read the identical cache.
    def split(t):
        return t[..., :6].contiguous(), t[..., 6:].half()

    endpoint, visual = split(seen)
    rollout, tokens = split(forecasts)
    return dict(
        initial=x0[:, None].expand(-1, K, -1),
        history=evidence,
        observed=endpoint,
        encoded=visual,
        rollout=rollout,
        tokens=tokens,
        horizon=torch.tensor(TIMES, device=state.device).expand(b, -1),
        common=prefix[:, None].expand(-1, K, -1, -1).contiguous(),
        distance=distance,
    )


def write_chunk(dest, j, data):
    cpu = {k: x.flatten(0, 1).contiguous().cpu() for k, x in data.items()}
    require(all(torch.isfinite(x).all() for x in cpu.values()), "Non-finite inputs")
    name = dest / f"cache{j:04d}.pt"
    tmp = name.with_suffix(".part")
    torch.save(cpu, tmp)
    tmp.replace(name)
    return sha(name)


def generate(split, device="cuda", dest=DEST, limit=None):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    base, net = backbone(device)
    groups = SPLITS[split]
    require(limit is None or limit > 0 and limit % BLOCK == 0, "Use whole chunks")
    dest.mkdir(exist_ok=True, parents=True)
    cfg = dest / "format.json"
    meta = dict(
        source=sha(__file__),
        horizons=list(TIMES),
        teacher=sha(TEACHER),
        adaptation=sha(BASE),
        groups=sha("data/slip/index.json"),
        code=sha("experiments/slip/model.py"),
        precision="highest",
    )
    if not cfg.exists():
        require(not any(dest.iterdir()), "Cache already exists")
        write(cfg, meta)
    require(read(cfg) == meta, "Incompatible cache")
    start = time.monotonic()
    hashes = {}
    for i, raw in enumerate(read_groups(groups[:limit])):
        j = groups[i * BLOCK]
        path = dest / f"cache{j:04d}.pt"
        if not path.exists():
            data = build(base, net, *sequence(*raw, device)[:2])
            write_chunk(dest, j, data)
        hashes[str(j)] = sha(path)
        if i < 2 or (i + 1) % 4 == 0:
            print(
                split,
                j,
                len(hashes),
                round(time.monotonic() - start, 2),
                path.stat().st_size,
                round(torch.cuda.max_memory_allocated() / 1e9, 3),
                flush=True,
            )
    if len(hashes) * BLOCK == len(groups):
        name = dest / f"{split}.json"
        if not name.exists():
            write(name, hashes)
        require(read(name) == hashes, "Cache changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=SPLITS)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--dest", type=Path, default=DEST)
    cli.add_argument("--limit", type=int)
    generate(**vars(cli.parse_args()))
