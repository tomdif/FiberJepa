"""Balanced training of two latent transition models on the joint registry."""

import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_branch_fit as data
from . import omni_v12_motion_latent as model
from .omni_v12_cache import file_digest, save_json

OUT = data.OUT.parent / "latent_arrow_fit"
STEPS = 1500
PER = 8
SEEDS = [42, 3072, 3073]
read = data.read


def sample(starts, sizes, gen):
    dev = starts.device
    draw = lambda *shape: torch.rand(*shape, device=dev, generator=gen)
    ids = (starts[:, None] + (draw(len(starts), PER) * sizes[:, None]).long()).flatten()
    t = (draw(len(ids)) * 7).long()
    return torch.stack((ids, t), 1)


def digest(v):
    return hashlib.sha256(v.cpu().contiguous().numpy().tobytes()).hexdigest()


def fit(seed, mode, data_, starts, sizes, lk):
    dst = OUT / f"{mode}_{seed}.pt"
    r = dst.with_suffix(".json")
    if r.exists():
        assert read(r)["plan"] == lk and read(r)["sha"] == file_digest(dst)
        return
    assert not dst.exists()
    rgb, commands, masks = data_
    offset = torch.arange(4, device="cuda")
    torch.manual_seed(seed)
    net = model.Predict().cuda().to(memory_format=torch.channels_last)
    init = digest(torch.cat([v.detach().flatten() for v in net.parameters()]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.00045, fused=True, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=0.00004)
    gen = torch.Generator(device="cuda").manual_seed(982233 + seed)
    trace = []
    index = []
    tic = time.monotonic()
    for step in range(1, STEPS + 1):
        idx = sample(starts, sizes, gen)
        index.append(idx)
        ids, t = idx.unbind(1)
        x = rgb[ids[:, None], torch.stack((t, t + 4), 1)]
        u = commands[ids[:, None], t[:, None] + offset].flatten(1, 2)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, stats = model.loss(net, x, u, masks[ids], mode, PER)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 250 == 0:
            row = [step, float(loss.detach()), *stats.tolist(), time.monotonic() - tic]
            assert np.isfinite(row).all() and 0 <= row[5] <= 1.0
            print("step", seed, mode, *row, flush=True)
            trace.append(row)
    draws = torch.stack(index)
    token = digest(draws)
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    nx = torch.bincount(draws[:, :, 1].flatten(), minlength=7).cpu().tolist()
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
            histogram=nx,
            peak=torch.cuda.max_memory_allocated(),
            params=sum(x.numel() for x in net.parameters()),
        ),
    )


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.23)
    raw, groups, index = data.replay()
    book = read(data.OUT / "plan.json")
    assert index == book["inputs"] and groups == book["groups"]
    parent = file_digest(data.OUT / "plan.json")
    n = len(raw[0])
    assert raw[0].shape == (n, 11, 112, 112, 3)
    data_ = raw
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
        criterion="All nine sources with eight samples each. Same fixed 16 commands for all sources, no previous commands. One shared spatial encoder, action predictor and objective per fit. The target is the normalized endpoint feature or normalized feature change. Both use cosine prediction and a within-source softmax against seven alternative sequences. Same weights at initialization, patches, options, optimizer and update count. Fit 1500 steps without selection. Primary test is six-way sequence identification on recorded images from the same 25 panels. Test image dependence with reversed, earlier and unrelated endpoints. No hardware control or policy promotion.",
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
        assert all(a[k] == b[k] for k in ("sampling", "initial", "params", "histogram"))


if __name__ == "__main__":
    run()
