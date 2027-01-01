"""Fit history models on the training data only."""

import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_optic_replay as bank

data = bank.bank
from . import omni_v12_optic_model as model
from .omni_v12_cache import file_digest, save_json

OUT = data.OUT.parent / "optic_fit"
STEPS = 1500
PER = 8
SEEDS = [42, 3072, 3073]
read = data.read


def sample(starts, sizes, gen):
    dev = starts.device
    draw = lambda *shape: torch.rand(*shape, device=dev, generator=gen)
    ids = (starts[:, None] + (draw(len(starts), PER) * sizes[:, None]).long()).flatten()
    t = (draw(len(ids)) * 3).long()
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
    motion, commands, masks = data_
    offset = torch.arange(4, device="cuda")
    torch.manual_seed(seed)
    net = model.Model().cuda()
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
        sel = t[:, None] + offset
        past = motion[ids[:, None], sel]
        target = motion[ids, 6 + t]
        command = commands[ids[:, None], sel]
        u = commands[ids[:, None], sel + 4].flatten(1, 2)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, stats = model.loss(net, past, command, target, u, masks[ids], mode, PER)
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
    nx = torch.bincount(draws[:, :, 1].flatten(), minlength=3).cpu().tolist()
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
    doc = bank.ROOT / "plan.json"
    inputs = bank.ROOT / "train.json"
    p = read(doc)
    train = read(inputs)
    parent = file_digest(doc)
    assert train["plan"] == parent and train["ref"] == p["parent"] == file_digest(data.OUT / "plan.json")
    assert p["code"] == file_digest(Path(bank.__file__)) and p["loader"] == file_digest(Path(data.__file__))
    groups = p["training"]
    raw = bank.CACHE / "train.npz"
    assert train["n"] == sum(groups) and train["name"] == "train" and train["sha"] == file_digest(raw)
    with np.load(raw, allow_pickle=False) as a:
        data_ = [torch.from_numpy(a[k]).cuda() for k in ("flow", "actions", "mask")]
    assert (
        data_[0].shape == (train["n"], 9, 7, 7, 8)
        and data_[1].shape == (train["n"], 10, 4, 8)
        and data_[2].shape == (train["n"], 8)
    )
    assert all(torch.isfinite(v).all() for v in data_)
    sizes = torch.tensor(groups, device="cuda")
    starts = sizes.cumsum(0) - sizes
    assert len(groups) == 9
    OUT.mkdir(exist_ok=True, parents=True)
    spec = dict(
        code=file_digest(Path(__file__)),
        net=file_digest(Path(model.__file__)),
        parent=parent,
        loader=file_digest(Path(bank.__file__)),
        train=file_digest(inputs),
        mlp=file_digest(Path(model.core.__file__)),
        seeds=SEEDS,
        modes=model.MODES,
        per=PER,
        steps=STEPS,
        groups=data.SOURCES,
        sizes=groups,
        criterion="Each fit uses the same nine sources and three temporal offsets within each of 14658 clips. Estimate the motion embedding of a 16-command sequence from commands and four earlier command blocks. Commands receives no visual history, Coupled also observes the corresponding four earlier motions. Both use identical initialization, training indices and 1500 steps. Symmetric contrastive loss with seven alternatives from the same source for visual outcomes and for actions. Compare on the same 25 panels as the previous global model. Require no lost capability. Repeat with incorrectly assigned visual history and wrong, previous and reversed goals. Test does not establish physical control.",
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
