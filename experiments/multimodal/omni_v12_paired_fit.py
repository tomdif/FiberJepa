"""Control for the number of optimizer steps and extra examples.

Compare 32 new views from eight identical-history sets with 32 ordinary
windows from those same four sources. Both have identical 72-window
nine-source core updates. The ordinary control encodes more context images.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_branch_fit as parent
from .omni_v12_cache import file_digest, save_json

policy = parent.policy
draw = parent.draw
read = parent.read
OUT = parent.OUT.parent / "paired_fit"
PRETRAIN = parent.source.FITS.parent / "chord_seeds"
SEEDS = {42: 9181, 3072: 9182, 3073: 9183}
STEPS = parent.STEPS


def resample(rgb, u, masks, starts, sizes, side):
    # Match calls to the shared generator, using a separate stream
    # only for record and window selection within the control.
    dev = rgb.device
    assert len(starts) == 4
    torch.rand(4, 2, device=dev)
    horizon = torch.randint(1, 7, (8,), device=dev)
    h = torch.where(torch.rand(8, device=dev) < 0.35, 6, horizon).repeat_interleave(4)
    keep = (torch.rand(8, device=dev) > 0.35).repeat_interleave(4)
    i = (starts[:, None] + (torch.rand(4, 8, device=dev, generator=side) * sizes[:, None]).long()).flatten()
    t = (torch.rand(32, device=dev, generator=side) * (11 - h)).long()
    prev = (t - 1).clamp_min(0)
    valid = (keep & (t > 0)).float()[:, None]
    offset = torch.arange(6, device=dev)
    fut = u[i[:, None], t[:, None] + torch.minimum(h[:, None] - 1, offset)]
    return rgb[i[:, None], torch.stack([prev, t, t + 1, t + h], 1)], u[i, prev], fut, masks[i], valid, h


def extra(net, imgs, previous, future, mask, valid, h):
    count = len(h) // 4
    shape = (count, 1, 1, 1, 3)
    gain = torch.empty(shape, device=h.device).uniform_(0.97, 1.03).repeat_interleave(4, 0)
    off = torch.empty(shape, device=h.device).uniform_(-2.0, 2.0).repeat_interleave(4, 0)
    x = (imgs.float() * gain + off).clamp(0, 255)
    before, now, near, goal = net.encoder(x.flatten(0, 1)).float().reshape(len(h), 4, policy.D).unbind(1)
    ctx, b, j = net.local(before, now, previous, mask, valid)
    est = net.estimate(previous, mask, valid)
    a, route = net.steer(ctx, now, goal, mask, est, "chord")
    short, local = net.steer(ctx, now, near, mask, est, "chord")
    with torch.amp.autocast("cuda", enabled=False):
        fut = torch.nn.functional.pad(future, (0, 0, 0, 0, 0, 2))
        u = fut[:, 0]
        aim = policy.imitation(a, u, mask, count)
        close = policy.imitation(short, u, mask, count)
        path = policy.match(route, policy.moments(fut, h), mask, count)
        local_path = policy.match(local, policy.moments(fut, torch.ones_like(h)), mask, count)
        actual = policy.advance(now, b, j, u)
        desired = near.detach()
        denom = 0.05 + (desired - now.detach()).square().mean(-1)
        err = (actual - desired).square().mean(-1) / denom
        obj = aim + 0.65 * close + 0.55 * (path + 0.35 * local_path) + 0.28 * err.mean()
        return obj, torch.stack([aim, close, path, local_path, err.mean()]).detach()


def fit(data, sizes, bank, counts, teacher, mode, lock, seed, destdir):
    size = torch.tensor(sizes, device="cuda")
    starts = size.cumsum(0) - size
    torch.manual_seed(seed)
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
    side = torch.Generator(device="cuda").manual_seed(seed + 222)
    events = []
    states = []
    for step in range(1, STEPS + 1):
        batch = draw(*data, starts, size)
        bundle = (
            parent.sample(bank, start, ns)
            if mode == "absolute"
            else resample(*data, starts[:4], size[:4], side)
        )
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            original, parts = policy.loss(model, *batch, len(sizes), "chord")
            added, diag = (
                parent.branch_loss(model, *bundle, mode) if mode == "absolute" else extra(model, *bundle)
            )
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
            states.append(parent.branch.s.sha(torch.cuda.get_rng_state().numpy()))
        if step in (1000, STEPS):
            dest = destdir / f"{mode}_{step}.pt"
            record = dest.with_suffix(".json")
            if record.exists():
                assert read(record)["plan"] == lock and read(record)["sha"] == file_digest(dest)
                continue
            assert not dest.exists()
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            temp = dest.with_suffix(".tmp")
            torch.save(dict(plan=lock, seed=seed, mode=mode, step=step, state=state), temp)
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


def initial(seed, ref):
    if seed == 42:
        loc = parent.source.FITS
    else:
        loc = PRETRAIN / str(seed)
    spec = read(loc / "plan.json")
    if seed != 42:
        assert spec["parent_run"] == ref["original"] and spec["launcher"] == file_digest(
            Path("experiments/multimodal/omni_v12_chord_seeds.py")
        )
    assert (
        spec["seed"] == seed
        and spec["steps"] == 3000
        and spec["policy"] == ref["policy"]
        and spec["parent"] == ref["base"]
    )
    path = loc / "chord_3000.pt"
    meta = read(path.with_suffix(".json"))
    assert meta["plan"] == file_digest(loc / "plan.json") and meta["sha"] == file_digest(path)
    v = torch.load(path, map_location="cpu", weights_only=True)
    assert v["mode"] == "chord" and v["step"] == 3000 and v["seed"] == seed and v["plan"] == meta["plan"]
    model = policy.Model()
    model.load_state_dict(v["state"])
    return model, meta


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", choices=list(SEEDS), required=True, type=int)
    seed = p.parse_args().seed
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.34)
    ref = read(parent.OUT / "plan.json")
    assert ref["code"] == file_digest(Path(parent.__file__)) and ref["policy"] == file_digest(
        Path(policy.__file__)
    )
    assert ref["branches"] == file_digest(parent.branch.PLAN) and ref["steps"] == 2000
    teacher, base = initial(seed, ref)
    data, sizes, digests = parent.replay()
    assert sizes == ref["groups"] and digests == ref["inputs"]
    if seed == 42:
        assert base["sha"] == ref["parent"]
        bank = None
        counts = ref["counts"]
    else:
        bank, counts = parent.branch.scan("train")
        assert counts == ref["counts"]
    dest = OUT / str(seed)
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        parent=file_digest(parent.OUT / "plan.json"),
        start=base["sha"],
        start_plan=base["plan"],
        seed=seed,
        tune=SEEDS[seed],
        steps=STEPS,
        groups=sizes,
        counts=counts,
        modes=["replay", "absolute"],
        reuse=seed == 42,
        criterion="Each pair starts with a distinct full nine-source training seed and shares its Chord checkpoint. Compare Absolute to an equal-update control replacing the 32 added views by 32 windows from the same four replay sources. Both use the 72 original joint examples with identical draws and shared history prior. Step 2000 only. Reuse original Absolute for seed 42. Primary endpoint mean per-start final RGB MSE at command 24 on the 493 reserved starts in each of the four environments, compare to replay and Chord. Include zero and target permutations. Report seed-level differences and resample starts with seeds and goals paired. Check native retention separately before any promotion. No seed selection.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    print("sealed", seed, lock, flush=True)
    rng = None
    for mode in spec["modes"]:
        reuse = seed == 42 and mode == "absolute"
        f = (parent.OUT if reuse else dest) / f"{mode}_{STEPS}.json"
        if not f.exists():
            assert not reuse
            fit(data, sizes, bank, counts, teacher, mode, lock, SEEDS[seed], dest)
        info = read(f)
        assert info["plan"] == (spec["parent"] if reuse else lock) and info["sha"] == file_digest(
            f.with_suffix(".pt")
        )
        if rng is not None:
            assert rng == info["states"]
        rng = info["states"]


if __name__ == "__main__":
    run()
