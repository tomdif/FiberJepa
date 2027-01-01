"""Learn shortcuts on training replay by differentiating a two-block rollout.

The same two-step forecast is used everywhere. A separate prediction of the
recorded immediate transition gates each target. No extra collection or
simulator. The learned student only sees initial and goal observations.
"""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_transport_fit as original
from .omni_v12_cache import file_digest, save_json

cache = original.cache
read = original.read
OUT = original.OUT.parent / "shortcut"
DEST = Path("scratch/v12_shortcut")
BATCH = 32
STRENGTH = [0.0, 0.12, 0.36, 0.72]


def cost(z, g, y, commands):
    gap = (z - g).square().mean(-1)
    w = 0.2 + 0.8 * gap / gap.mean(-1, keepdim=True).clamp_min(1.0e-5)
    error = ((y.float() - g[:, None]).square().mean(-1) * w[:, None]).mean(-1)
    jitter = commands.flatten(1, 2).diff(dim=1).square().mean((1, 2))
    return error[:, 1] + 0.25 * error[:, 0] + 0.008 * jitter


def edit(ref, grad, mask):
    active = mask[:, None, None, :]
    delta = -grad * active
    # Prefer a change sustained over each four-command interval.
    delta = 0.6 * delta.mean(2, keepdim=True) + 0.4 * delta
    rms = (delta.square().sum((1, 2, 3)) / (8 * mask.sum(-1).clamp_min(1))).sqrt()
    delta = delta / rms.clamp_min(1e-6)[:, None, None, None]
    r = grad.new_tensor(STRENGTH)
    return (ref[:, None] + r[None, :, None, None, None] * delta[:, None]).clamp(-1, 1) * active[:, None]


def choose(scores, real, copy, zero, steps):
    # Both heads must support an improvement, both on the real action
    # versus stationary alternatives and on the shorter proposed plan.
    worst = (scores / scores[:, :1].clamp_min(1.0e-6)).amax(-1)
    best = worst.argmin(-1)
    gain = (1.0 - worst.amin(-1)).clamp_min(0)
    confidence = 1.0 - (real / torch.minimum(copy[:, None], zero).clamp_min(1.0e-6)).amax(-1)
    reliable = (confidence > 0.05) & (steps > 2) & (gain > 0.02)
    return best, reliable


def rollout(world, z, g, v, mask, actions):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, a, b = world.rollout_twin(z, v, actions, mask)
    return torch.stack([cost(z, g, y, actions) for y in [a, b]], -1)


@torch.no_grad()
def generate(net, z, g, v, mask, last, label, nxt, steps):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ctx = net.flow.encode_context(z, g, v, mask, z.new_full((len(z),), 0.25), last)
        ref = net.flow.sample(ctx, mask, k=2, steps=8)[:, 0, :2].float().clone()
        repeat = lambda x: x.repeat_interleave(2, 0)
        a, b = net.world.step_twin(
            repeat(z), repeat(v), torch.stack([label, torch.zeros_like(label)], 1).flatten(0, 1), repeat(mask)
        )
    actual = repeat(nxt)
    errors = torch.stack([(q.float() - actual).square().mean((-2, -1)) for q in [a, b]], -1).reshape(
        len(z), 2, 2
    )
    real, zero = errors.unbind(1)
    copy = (nxt - z).square().mean((-2, -1))
    with torch.enable_grad():
        u = ref.detach().clone().requires_grad_(True)
        score = rollout(net.world, z, g, v, mask, u)
        grad = torch.autograd.grad(score.mean(1).sum(), u)[0]
    options = edit(ref, grad, mask)
    scores = [score.detach()]
    for actions in options.unbind(1)[1:]:
        scores.append(rollout(net.world, z, g, v, mask, actions))
    scores = torch.stack(scores, 1)
    choice, reliable = choose(scores, real, copy, zero, steps)
    best = options[torch.arange(len(z), device=z.device), choice]
    return dict(
        root=ref,
        optimized=best,
        scores=scores,
        real=real,
        zero=zero,
        copy=copy,
        choice=choice,
        enabled=reliable,
        gradient=grad,
    )


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.38)
    cache.training.cache.f.seed(721612)
    (z, u, m), groups, extra = cache.training.load()
    net, _ = cache.training.cache.clips.get.load()
    parent = original.OUT / "plan.json"
    prior = read(parent)
    assert prior["model"] == cache.training.cache.clips.get.WEIGHT and prior["code"] == file_digest(
        Path(original.__file__)
    )
    assert (
        prior["groups"] == [8 * x for x in groups]
        and read(cache.training.OUT / "plan.json")["records"] == extra
    )
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    OUT.mkdir(exist_ok=True, parents=True)
    DEST.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    plan = dict(
        model=prior["model"],
        code=file_digest(Path(__file__)),
        parent=file_digest(parent),
        groups=groups,
        batch=BATCH,
        scales=STRENGTH,
        seed=721612,
        forecasts=2 + 2 * len(STRENGTH),
        backward_blocks=2,
        criterion="Use every clock training row. Two-block flow at zero noise with gradient changes smoothed within a block. A shortcut must improve both twin forecasts by over two percent. Match to real data must beat zero and copying by five percent on both heads. Goals must be farther than two blocks in the recording. Compare students on the same accepted rows with no change to training architecture. Keep original training targets on all other rows.",
    )
    if path.exists():
        assert read(path) == plan
    else:
        save_json(path, plan)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for j, count in enumerate(groups):
        out = OUT / f"group_{j}.json"
        dest = DEST / f"group_{j}.npz"
        if out.exists():
            assert read(out)["plan"] == lock and read(out)["sha"] == file_digest(dest)
            continue
        assert not dest.exists()
        start = time.monotonic()
        source = cache.OUT / f"group_{j}.json"
        assert file_digest(source) == prior["records"][j]
        r = read(source)
        ds = torch.tensor(r["frames"], device=z.device)
        cold = torch.tensor(r["cold"], device=z.device)
        ids = torch.arange(count * 8, device=z.device)
        pieces = []
        torch.manual_seed(plan["seed"] + j)
        for i in ids.split(BATCH):
            b = i // 8 + sum(groups[:j])
            t = i % 8
            before = (t - 1).clamp_min(0)
            here = z[b, t].float()
            past = z[b, before].float()
            goal = z[b, t + ds[i]].float()
            reset = cold[i, None, None]
            vel = (here - past).masked_fill(reset, 0)
            last = u[b, before].masked_fill(reset, 0)
            pack = generate(net, here, goal, vel, m[b], last, u[b, t], z[b, t + 1].float(), ds[i])
            pieces.append({k: v.cpu().numpy() for k, v in pack.items()})
            if len(pieces) % 40 == 0:
                print(j, len(pieces), round(time.monotonic() - start, 1), flush=True)
        table = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
        assert all(np.isfinite(a).all() and len(a) == 8 * count for a in table.values())
        tmp = dest.with_suffix(".part.npz")
        np.savez(tmp, **table)
        tmp.rename(dest)
        save_json(
            out,
            dict(
                plan=lock,
                group=j,
                source=file_digest(source),
                sha=file_digest(dest),
                n=len(ids),
                enabled=int(table["enabled"].sum()),
                seconds=time.monotonic() - start,
            ),
        )
        print("finished", j, len(ids), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run()
