"""Test reversal-sensitive learning on the same original and permuted controls."""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_latent_arrow_fit as prior
from . import omni_v12_order_objective as task
from . import omni_v12_orders_data as sample
from .omni_v12_cache import file_digest, save_json

data = prior.data
read = prior.read
OUT = prior.OUT.parent / "orders_fit"
MODES = ["ordinary", "ordered"]
STEPS = 1000


def fit(src, seed, mode, replay, bank, offsets, counts, lk):
    dest = OUT / f"{mode}_{seed}.pt"
    entry = dest.with_suffix(".json")
    if entry.exists():
        assert read(entry)["plan"] == lk and read(entry)["sha"] == file_digest(dest)
        return
    assert not dest.exists()
    torch.manual_seed(seed)
    net = prior.model.Predict()
    obj = torch.load(src, map_location="cpu", weights_only=True)
    assert (
        obj["seed"] == seed
        and obj["mode"] == "change"
        and obj["plan"] == file_digest(prior.OUT / "plan.json")
    )
    net.load_state_dict(obj["state"], strict=True)
    net.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00012, weight_decay=0.02, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=0.00001)
    gen = torch.Generator(device="cuda").manual_seed(1220197 + seed)
    rgb, actions, masks = replay
    logs = []
    trace = []
    tic = time.monotonic()
    span = torch.arange(4, device="cuda")
    axes = torch.arange(8, device="cuda")
    for step in range(1, STEPS + 1):
        idx = prior.sample(offsets[0], counts[0], gen)
        ids, t = idx.unbind(1)
        # Sample four different indices per source, even in small groups.
        r = torch.rand(4, int(max(counts[2])), device="cuda", generator=gen)
        available = torch.arange(r.shape[1], device="cuda")[None] < counts[1][:, None]
        keys = (r.masked_fill(~available, 2).argsort(dim=1)[:, :4] + offsets[1][:, None]).flatten()
        logs.append(torch.cat([idx.flatten(), keys]))
        frames = rgb[ids[:, None], torch.stack([t, t + 4], 1)]
        u = actions[ids[:, None], t[:, None] + span].flatten(1, 2)
        x = bank["context"][keys, 1]
        g = bank["goals"][keys, :, 3]
        c = bank["commands"][keys, :, :4].flatten(2, 3)
        mask = (axes[None] < bank["axes"][keys, None]).float()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            replay_loss, v = prior.model.loss(net, frames, u, masks[ids], "change", prior.PER)
            branch_loss, w = task.loss(net, x, g, c, mask, mode)
            loss = replay_loss + branch_loss * (64 / 72)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 250 == 0:
            row = [step, float(loss.detach()), *v.tolist(), *w.tolist(), time.monotonic() - tic]
            assert np.isfinite(row).all()
            print("step", seed, mode, *[round(a, 5) for a in row], flush=True)
            trace.append(row)
    sampling = prior.digest(torch.stack(logs))
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    tmp = dest.with_suffix(".tmp")
    torch.save(dict(plan=lk, seed=seed, mode=mode, sampling=sampling, state=state), tmp)
    tmp.rename(dest)
    save_json(
        entry,
        dict(
            plan=lk,
            seed=seed,
            mode=mode,
            sampling=sampling,
            trace=trace,
            sha=file_digest(dest),
            initial=file_digest(src),
            peak=torch.cuda.max_memory_allocated(),
        ),
    )


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.34)
    p = read(prior.OUT / "plan.json")
    assert p["code"] == file_digest(Path(prior.__file__)) and p["net"] == file_digest(
        Path(task.model.__file__)
    )
    assert p["loader"] == file_digest(Path(data.__file__)) and p["seeds"] == prior.SEEDS
    ref = read(data.OUT / "plan.json")
    rgb, sizes, index = data.replay()
    bank, counts = sample.scan("train")
    assert ref["groups"] == sizes == p["sizes"] and index == ref["inputs"] and min(counts) >= 4
    assert sample.s.TASKS == data.registry.ORIGINAL and len(sizes) == 9
    assert ref["branches"] == file_digest(data.branch.PLAN) and p["parent"] == file_digest(
        data.OUT / "plan.json"
    )
    models = {s: prior.OUT / f"change_{s}.pt" for s in prior.SEEDS}
    h = {str(s): file_digest(a) for s, a in models.items()}
    for s, a in models.items():
        assert read(a.with_suffix(".json"))["sha"] == h[str(s)]
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        task=file_digest(Path(task.__file__)),
        data=file_digest(sample.PLAN),
        reader=file_digest(Path(sample.__file__)),
        parent=file_digest(prior.OUT / "plan.json"),
        weights=h,
        seeds=prior.SEEDS,
        modes=MODES,
        steps=STEPS,
        sizes=sizes,
        counts=counts,
        criterion="Continue all three Change networks, using nine shared replay sources and the four-way reverse order set from training only. Same example streams and starts. Ordinary uses the standard within-start action choice and alignment. Ordered adds the angular loss between changes caused by reversing pairs of actions, every other detail unchanged. Evaluate paired order discrimination first, then four-way action matching within a common visual start. Check for transfer to the prior external sample, then a distinct family of motions with new seeds across all four external environments, and for regressions on all 25 earlier panels and measured proposal successes. Development for decisions only. No privileged state or flexible task routing.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lk = file_digest(path)
    n = [torch.tensor(a, device="cuda") for a in (sizes, counts)]
    starts = [a.cumsum(0) - a for a in n]
    print("sealed", lk, counts, flush=True)
    for seed, src in models.items():
        for mode in MODES:
            fit(src, seed, mode, rgb, bank, starts, [*n, counts], lk)
        a, b = [read(OUT / f"{mode}_{seed}.json") for mode in MODES]
        assert a["sampling"] == b["sampling"] and a["trace"][0][2:6] == b["trace"][0][2:6]


if __name__ == "__main__":
    run()
