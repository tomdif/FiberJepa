"""Balanced training of two image-only transition models on the joint registry."""

import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_branch_fit as data
from . import omni_v12_motion_mass as model
from .omni_v12_cache import file_digest, save_json

OUT = data.OUT.parent / "mass_fit"
STEPS = 1600
PER = 8
SEEDS = [42, 3072, 3073]
read = data.read


def sample(starts, sizes, begin, counts, gen):
    dev = starts.device
    n = len(starts) * PER
    draw = lambda *shape: torch.rand(*shape, device=dev, generator=gen)
    ids = (starts[:, None] + (draw(len(starts), PER) * sizes[:, None]).long()).flatten()
    t = (draw(n) * (counts[ids] - 1)).long()
    cur = begin[ids] + t
    valid = ((t >= 2) & (draw(n) > 0.4)).long()
    return torch.stack([cur - valid * 2, cur, cur + 2, valid], 1)


def digest(v):
    return hashlib.sha256(v.cpu().contiguous().numpy().tobytes()).hexdigest()


def fit(seed, mode, data_, starts, sizes, lk):
    dst = OUT / f"{mode}_{seed}.pt"
    r = dst.with_suffix(".json")
    if r.exists():
        assert read(r)["plan"] == lk and read(r)["sha"] == file_digest(dst)
        return
    assert not dst.exists()
    rgb, _, _, begin, counts = data_
    torch.manual_seed(seed)
    net = model.Net(mode).cuda().to(memory_format=torch.channels_last)
    init = digest(torch.cat([v.detach().flatten() for v in net.parameters()]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0009, fused=True, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=0.00004)
    gen = torch.Generator(device="cuda").manual_seed(771119 + seed)
    trace = []
    index = []
    tic = time.monotonic()
    for step in range(1, STEPS + 1):
        idx = sample(starts, sizes, begin, counts, gen)
        index.append(idx)
        old, cur, end, valid = idx.unbind(1)
        past, x, future = rgb[old], rgb[cur], rgb[end]
        y = model.observed(x, future)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q = net(x, past, valid[:, None].float())
        loss = model.loss(q, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 200 == 0:
            row = [
                step,
                float(loss.detach()),
                float((q.detach().sum(-1) - 1).abs().max()),
                time.monotonic() - tic,
            ]
            assert np.isfinite(row).all() and row[2] < 1.0e-5
            print("step", seed, mode, *row, flush=True)
            trace.append(row)
    draws = torch.stack(index)
    token = digest(draws)
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    nx = int(draws[:, :, -1].sum())
    tmp = dst.with_suffix(".tmp")
    torch.save(dict(plan=lk, seed=seed, mode=mode, state=state, sampling=token), tmp)
    tmp.rename(dst)
    save_json(
        r,
        dict(
            plan=lk,
            sha=file_digest(dst),
            seed=seed,
            mode=mode,
            trace=trace,
            initial=init,
            sampling=token,
            history=nx,
            peak=torch.cuda.max_memory_allocated(),
            params=sum(x.numel() for x in net.parameters()),
        ),
    )


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.29)
    raw, groups, index = data.replay()
    book = read(data.OUT / "plan.json")
    assert index == book["inputs"] and groups == book["groups"]
    parent = file_digest(data.OUT / "plan.json")
    n = len(raw[0])
    assert raw[0].shape == (n, 11, 112, 112, 3)
    data_ = (
        raw[0].flatten(0, 1),
        raw[1],
        raw[2],
        torch.arange(n, device="cuda") * 11,
        torch.full((n,), 10, device="cuda", dtype=torch.long),
    )
    sizes = torch.tensor(groups, device="cuda")
    starts = sizes.cumsum(0) - sizes
    assert len(groups) == 9
    OUT.mkdir(exist_ok=True, parents=True)
    spec = dict(
        code=file_digest(Path(__file__)),
        net=file_digest(Path(model.__file__)),
        parent=parent,
        loader=file_digest(Path(data.__file__)),
        seeds=SEEDS,
        modes=model.MODES,
        per=PER,
        steps=STEPS,
        groups=data.SOURCES,
        sizes=groups,
        criterion="One shared predictor for nine sources, present RGB with optional RGB eight commands earlier. Draw eight windows per source per update. Forecast the distribution of squared RGB change over patches eight commands later. No task identifiers, command values, simulator variables, segmentation, success targets or reconstruction. Fit twice per seed with identical initialization, windows and channels. Test a direct prior on outgoing activity (.75 previous change and .25 gradient, reverting to gradient without history) against no direct prior. Both have these statistics as features. Require identical draws and 1600 steps. Evaluate final weights across matched views against those priors with the same smoothing and in all four simulations on distinct diagnostic starts. No controller promotion without further testing.",
    )
    path = OUT / "plan.json"
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lk = file_digest(path)
    print("sealed", lk, flush=True)
    for seed in SEEDS:
        for mode in model.MODES:
            fit(seed, mode, data_, starts, sizes, lk)
        a, b = [read(OUT / f"{mode}_{seed}.json") for mode in model.MODES]
        assert all(a[k] == b[k] for k in ("sampling", "initial", "params", "history"))


if __name__ == "__main__":
    run()
