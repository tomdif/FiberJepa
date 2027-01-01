"""Construct training-only direct-action proposals and effect errors.
Each clip is encoded once already. Sample one later goal per start and
predict command effects for the fixed 20 alternatives at the first block.
"""

import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_clock_policy as policy
from . import omni_v12_horizon_fit as training
from .omni_v12_cache import file_digest, save_json

OUT = training.OUT.parent / "clock_data"
DEST = Path("scratch/v12_clock_proposals")
SEED = 73897241
STARTS = 8
BATCH = 8


@torch.inference_mode()
def generate(net, z, u, mask, offset, draws, cold):
    n = len(draws)
    outputs = []
    ids = np.arange(n)
    for begin in range(0, n, BATCH):
        j = ids[begin : begin + BATCH]
        i = torch.tensor(j // STARTS + offset, device=z.device)
        t = torch.tensor(j % STARTS, device=z.device)
        prev = (t - 1).clamp_min(0)
        gap = torch.tensor(draws[j], device=z.device)
        reset = torch.tensor(cold[j], device=z.device)[:, None, None]
        here = z[i, t].float()
        goal = z[i, t + gap].float()
        velocity = (here - z[i, prev].float()).masked_fill(reset, 0)
        last = u[i, prev].masked_fill(reset, 0)
        axes = mask[i]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bank = policy.library(net.flow, here, goal, velocity, last, axes)
        features = policy.summary(here, goal, velocity, bank, last)
        # Compute the teacher now. No future state is required by the actor.
        repeats = lambda v: v.repeat_interleave(policy.K, 0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            a, b = net.world.step_twin(repeats(here), repeats(velocity), bank.flatten(0, 1), repeats(axes))
        prediction = F.layer_norm(0.5 * (a.float() + b.float()), (256,)).reshape(len(i), policy.K, 256, 256)
        nxt = z[i, t + 1].float()
        cost = (prediction - nxt[:, None]).square().mean((-2, -1))
        outputs.append([features, bank, u[i, t], cost])
    return [torch.cat(v).cpu().numpy() for v in zip(*outputs)]


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.28)
    training.cache.f.seed(SEED)
    (z, u, m), groups, extra = training.load()
    net, _ = training.cache.clips.get.load()
    parent = training.OUT / "plan.json"
    reg = training.read(parent)
    assert (
        reg["records"] == extra
        and reg["groups"] == groups
        and reg["code"] == file_digest(Path(training.__file__))
    )
    OUT.mkdir(exist_ok=True, parents=True)
    DEST.mkdir(exist_ok=True, parents=True)
    plan = OUT / "plan.json"
    spec = dict(
        model=training.cache.clips.get.WEIGHT,
        code=file_digest(Path(__file__)),
        policy=file_digest(Path(policy.__file__)),
        parent=file_digest(parent),
        seed=SEED,
        starts=STARTS,
        batch=BATCH,
        groups=groups,
        width=policy.WIDTH,
        n=policy.K,
        criterion="Use the seven-source training replay only. One goal at a random available offset from 1 to 8 and a cold start with probability one third for each of eight earlier states per sequence. No success, simulator state or task label. Compare recorded-action prediction to adding teacher predictions. Only the latter has effect supervision. Charge teacher computation separately.",
    )
    if plan.exists():
        assert training.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for number, count in enumerate(groups):
        out = OUT / f"group_{number}.json"
        archive = DEST / f"group_{number}.npz"
        if out.exists():
            assert training.read(out)["sha"] == file_digest(archive) and training.read(out)["plan"] == lock
            continue
        assert not archive.exists()
        tic = time.monotonic()
        n = STARTS * count
        t = np.arange(n) % STARTS
        rng = np.random.default_rng(SEED + number)
        draws = rng.integers(1, 1 + np.minimum(8, 10 - t))
        cold = (t == 0) | (rng.random(n) < 1 / 3)
        x, bank, label, cost = generate(net, z, u, m, sum(groups[:number]), draws, cold)
        assert (
            x.shape == (n, policy.WIDTH)
            and bank.shape == (n, 20, 4, 8)
            and label.shape == (n, 4, 8)
            and cost.shape == (n, 20)
        )
        assert all(np.isfinite(v).all() for v in (x, bank, label, cost))
        assert abs(bank).max() <= 1 and abs(label).max() <= 1
        tmp = archive.with_suffix(".part.npz")
        np.savez(tmp, x=x, bank=bank, label=label, cost=cost, steps=draws, cold=cold)
        tmp.rename(archive)
        save_json(
            out,
            dict(
                plan=lock,
                group=number,
                count=count,
                sha=file_digest(archive),
                samples=n,
                frames=draws.tolist(),
                cold=cold.tolist(),
                forecasts=n * policy.K,
                seconds=time.monotonic() - tic,
            ),
        )
        print(number, n, round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
