"""Test whether action differences from an identical history recover goal use.

The same policy learns from the full nine-source replay and new interaction
sets. Two runs differ only in the branch loss, where subtracting a group
mean removes every effect shared across alternative future commands.
No sibling is required for inference. The history-only prior stays frozen.
"""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_chord_direct as source
from . import omni_v12_chord_net as policy
from . import omni_v12_response_fit as ref
from . import omni_v12_scope_cache as registry
from . import omni_v12_sibling_data as branch
from .omni_v12_cache import file_digest, save_json

REPLAY = Path("scratch/v12_shared_replay")
BASE = REPLAY / registry.OUT
PARENT = "7629965cf66eb9e1b847b8bf01267db823876416263af63fadd9c951fd455fb8"
OLD = registry.OUT.parent / "branch_fit"
OUT = registry.OUT.parent / "branch_train"
read = registry.read
MODES = ["relative", "absolute"]
SOURCES = ref.SOURCES
BATCH = 72
SETS = 8
STEPS = 2000
SEED = 9181


def replay():
    lock = file_digest(BASE / "plan.json")
    spec = read(BASE / "plan.json")
    assert spec["code"] == file_digest(Path(registry.__file__))
    assert lock == PARENT
    size = []
    meta = {}
    index = {}
    for group in SOURCES:
        n = 0
        for name in group:
            label = BASE / (name + ".json")
            info = read(label)
            assert info["plan"] == lock and info["name"] == name
            n += info["n"]
            index[name] = file_digest(label)
            meta[name] = info
        size.append(n)
    arrays = torch.empty(sum(size), 11, 112, 112, 3, dtype=torch.uint8, device="cuda")
    actions = torch.zeros(sum(size), 10, 4, 8, dtype=torch.float, device="cuda")
    masks = torch.zeros(sum(size), 8, dtype=torch.float, device="cuda")
    offset = 0
    for name, info in meta.items():
        src = REPLAY / registry.CACHE / (name + ".npz")
        assert file_digest(src) == info["sha"]
        with np.load(src, allow_pickle=False) as inputs:
            assert inputs["episode"].tolist() == spec["registry"][name]["ids"]
            n = info["n"]
            d = info["axes"]
            span = slice(offset, offset + n)
            arrays[span].copy_(torch.from_numpy(inputs["rgb"]))
            u = inputs["commands"]
            assert (np.abs(u) > 1).sum() == info["outside"]
            actions[span, :, :, :d].copy_(torch.from_numpy(u.clip(-1.0, 1.0)))
            masks[span, :d] = 1
            offset += n
    assert offset == len(arrays)
    return (arrays, actions, masks), size, index


def draw(rgb, u, mask, starts, size):
    device = rgb.device
    assert BATCH % len(starts) == 0
    i = (
        starts[:, None] + (torch.rand(len(size), BATCH // len(size), device=device) * size[:, None]).long()
    ).flatten()
    h = torch.randint(1, 9, (BATCH,), device=device)
    h = torch.where(torch.rand(BATCH, device=device) < 0.35, 6, h)
    t = (torch.rand(BATCH, device=device) * (11 - h)).long()
    prev = (t - 1).clamp_min(0)
    keep = ((t > 0) & (torch.rand(BATCH, device=device) > 0.35)).float()[:, None]
    offsets = torch.arange(8, device=device)
    future = u[i[:, None], t[:, None] + torch.minimum(h[:, None] - 1, offsets)]
    return rgb[i[:, None], torch.stack((prev, t, t + 1, t + h), 1)], u[i, prev], future, mask[i], keep, h


def sample(bank, starts, sizes):
    dev = starts.device
    assert SETS % len(sizes) == 0
    ids = (
        starts[:, None] + (torch.rand(len(sizes), SETS // len(sizes), device=dev) * sizes[:, None]).long()
    ).flatten()
    h = torch.randint(1, 7, (SETS,), device=dev)
    h = torch.where(torch.rand(SETS, device=dev) < 0.35, 6, h)
    visible = (bank["visible"][ids] * (torch.rand(SETS, device=dev) > 0.35).float())[:, None]
    mask = (torch.arange(8, device=dev)[None] < bank["axes"][ids, None]).float()
    return (
        bank["context"][ids],
        bank["goals"][ids, :, 0],
        bank["goals"][ids, :, h - 1],
        bank["previous"][ids],
        bank["commands"][ids],
        mask,
        visible,
        h,
    )


def center(t, mode):
    if mode == "absolute":
        return t
    assert mode == "relative" and len(t) % 4 == 0
    x = t.unflatten(0, (-1, 4))
    return (x - x.mean(1, keepdim=True)).flatten(0, 1)


def branch_loss(net, context, near, goal, previous, future, mask, valid, h, mode):
    dev = h.device
    count = len(h)
    shift = (count, 1, 1, 1, 3)
    gain = torch.empty(shift, device=dev).uniform_(0.97, 1.03)
    off = torch.empty(shift, device=dev).uniform_(-2.0, 2.0)
    imgs = (torch.cat([context, near, goal], 1).float() * gain + off).clamp(0, 255)
    z = net.encoder(imgs.flatten(0, 1)).float().reshape(count, 10, policy.D)
    repeat = lambda x: x.repeat_interleave(4, dim=0)
    before, now = repeat(z[:, 0]), repeat(z[:, 1])
    near, goal = z[:, 2:6].flatten(0, 1), z[:, 6:].flatten(0, 1)
    previous, mask, valid, h = map(repeat, (previous, mask, valid, h))
    ctx, b, j = net.local(before, now, previous, mask, valid)
    est = net.estimate(previous, mask, valid)
    a, route = net.steer(ctx, now, goal, mask, est, "chord")
    short, local = net.steer(ctx, now, near, mask, est, "chord")
    with torch.amp.autocast("cuda", enabled=False):
        fut = torch.nn.functional.pad(future.flatten(0, 1), (0, 0, 0, 0, 0, 2))
        u = fut[:, 0]
        c = lambda x: center(x, mode)
        # Sibling commands are antipodal. Targets average to zero.
        # The objective changes on predictions even with this symmetry.
        aim = policy.imitation(c(a), c(u), mask, count)
        close = policy.imitation(c(short), c(u), mask, count)
        path = policy.match(c(route), c(policy.moments(fut, h)), mask, count)
        local_path = policy.match(c(local), c(policy.moments(fut, torch.ones_like(h))), mask, count)
        actual = policy.advance(now, b, j, u)
        desired = near.detach()
        denom = 0.05 + (desired - now.detach()).square().mean(-1)
        err = (c(actual) - c(desired)).square().mean(-1) / denom
        obj = aim + 0.65 * close + 0.55 * (path + 0.35 * local_path) + 0.28 * err.mean()
        return obj, torch.stack([aim, close, path, local_path, err.mean()]).detach()


def fit(data, sizes, bank, counts, teacher, mode, lock):
    size = torch.tensor(sizes, device="cuda")
    starts = size.cumsum(0) - size
    torch.manual_seed(SEED)
    model = policy.Model().to(device="cuda", memory_format=torch.channels_last)
    model.load_state_dict(teacher.state_dict())
    model.prior.requires_grad_(False)
    ns = torch.tensor(counts, device="cuda")
    start = ns.cumsum(0) - ns
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.00012, fused=True, weight_decay=0.02
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=0.00001)
    tic = time.monotonic()
    events = []
    states = []
    for step in range(1, STEPS + 1):
        batch = draw(*data, starts, size)
        bundle = sample(bank, start, ns)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            original, parts = policy.loss(model, *batch, len(sizes), "chord")
            added, diag = branch_loss(model, *bundle, mode)
            loss = original + (32 / 72) * added
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        if step == 1 or step % 250 == 0:
            row = [step, float(loss.detach()), *parts.tolist(), *diag.tolist(), time.monotonic() - tic]
            assert np.isfinite(row).all()
            print(mode, *[round(v, 5) for v in row], flush=True)
            events.append(row)
            states.append(branch.s.sha(torch.cuda.get_rng_state().numpy()))
        if step in (1000, STEPS):
            dest = OUT / f"{mode}_{step}.pt"
            record = dest.with_suffix(".json")
            if record.exists():
                assert read(record)["plan"] == lock and read(record)["sha"] == file_digest(dest)
                continue
            assert not dest.exists()
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            temp = dest.with_suffix(".tmp")
            torch.save(dict(plan=lock, seed=SEED, mode=mode, step=step, state=state), temp)
            temp.rename(dest)
            save_json(
                record,
                dict(
                    plan=lock,
                    mode=mode,
                    step=step,
                    sha=file_digest(dest),
                    events=events,
                    states=states,
                    params=sum(x.numel() for x in model.parameters()),
                    peak=torch.cuda.max_memory_allocated(),
                ),
            )


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.34)
    assert branch.s.TASKS == registry.ORIGINAL and len(SOURCES) == 9
    teacher, hashes = source.load()
    data, sizes, index = replay()
    bank, counts = branch.scan("train")
    assert sizes == read(source.FITS / "plan.json")["groups"]
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    book = dict(
        code=file_digest(Path(__file__)),
        base=PARENT,
        reader=file_digest(Path(branch.__file__)),
        original=file_digest(source.FITS / "plan.json"),
        parent=hashes["chord"],
        direct=file_digest(Path(source.__file__)),
        policy=file_digest(Path(policy.__file__)),
        sources=SOURCES,
        groups=sizes,
        inputs=index,
        branches=file_digest(branch.PLAN),
        counts=counts,
        modes=MODES,
        seed=SEED,
        steps=STEPS,
        batch=BATCH,
        sets=SETS,
        criterion="From Chord 3000, freeze only the action prior. For both variants, include eight new four-way interaction sets plus 72 equal-source replay windows in each update. Same initialization, crops, colors, batches and duration. Relative removes shared offsets when fitting interaction features and commands, Absolute keeps the original levels. No task or view ID, no switch, no siblings at deployment. At 2000 steps compare both variants to Chord on four-choice first-command accuracy using images at step 24, also step 4, with ties split and all valid development contexts included. Record absolute RMSE and effect of swapping goals. Execute actions on the control panel at 25 and 50 and verify retention on all 25 recorded groups. No promotion on regressions. Reserve the untouched split for a later check. Extra interactions are counted separately from offline training.",
    )
    assert list(OLD.iterdir()) == [OLD / "plan.json"]
    failed = read(OLD / "plan.json")
    assert all(v == failed[k] for k, v in book.items() if k != "code")
    book["first"] = file_digest(OLD / "plan.json")
    if path.exists():
        assert read(path) == book
    else:
        save_json(path, book)
    lock = file_digest(path)
    print("sealed", lock, sizes, counts, flush=True)
    for mode in MODES:
        final = OUT / f"{mode}_{STEPS}.json"
        if final.exists():
            assert read(final)["plan"] == lock and read(final)["sha"] == file_digest(final.with_suffix(".pt"))
        else:
            fit(data, sizes, bank, counts, teacher["chord"], mode, lock)
    assert read(OUT / f"relative_{STEPS}.json")["states"] == read(OUT / f"absolute_{STEPS}.json")["states"]


if __name__ == "__main__":
    run()
