"""Fit two matched direct JEPA policies across nine sources.

Only the explicit projection differs. Each variant gets the same indexed
training windows, augmentation, starting parameters and training budget.
"""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_coherence as covariance
from . import omni_v12_response_net as policy
from . import omni_v12_scope_cache as registry
from .omni_v12_cache import file_digest, save_json

OUT = registry.OUT.parent / "response_fit"
read = registry.read
SOURCES = [[t] for t in registry.ORIGINAL] + [
    ["droid1", "droid2"],
    ["fourroom"],
    ["ant"],
    ["libero_rgb", "libero_wrist"],
    ["cria_rgb"],
]
STEPS = 3000
BATCH = 72
SEED = 42


def load():
    lock = file_digest(registry.OUT / "plan.json")
    spec = read(registry.OUT / "plan.json")
    assert spec["code"] == file_digest(Path(registry.__file__))
    assert spec["extra"] == file_digest(registry.EXTRA) and spec["split"] == file_digest(registry.SPLIT)
    size = []
    meta = {}
    index = {}
    for group in SOURCES:
        n = 0
        for name in group:
            label = registry.OUT / (name + ".json")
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
        src = registry.CACHE / (name + ".npz")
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
    return rgb[i[:, None], torch.stack((prev, t, t + 1, t + h), 1)], u[i, prev], u[i, t], mask[i], keep


def fit(data, sizes, mode, lock):
    size = torch.tensor(sizes, device="cuda")
    starts = size.cumsum(0) - size
    torch.manual_seed(SEED)
    model = policy.Model().to(device="cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00045, fused=True, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=0.00003)
    tic = time.monotonic()
    events = []
    for step in range(1, STEPS + 1):
        batch = draw(*data, starts, size)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = policy.loss(model, *batch, len(sizes), mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        if step == 1 or step % 250 == 0:
            row = [step, float(loss.detach()), *parts.tolist(), time.monotonic() - tic]
            assert np.isfinite(row).all()
            print(mode, *[round(v, 5) for v in row], flush=True)
            events.append(row)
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
                    params=sum(x.numel() for x in model.parameters()),
                    peak=torch.cuda.max_memory_allocated(),
                ),
            )


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.24)
    data, sizes, index = load()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    book = dict(
        code=file_digest(Path(__file__)),
        parent=file_digest(registry.OUT / "plan.json"),
        policy=file_digest(Path(policy.__file__)),
        encoder=file_digest(Path(policy.core.__file__)),
        covariance=file_digest(Path(covariance.__file__)),
        sources=SOURCES,
        groups=sizes,
        inputs=index,
        modes=policy.MODES,
        seed=SEED,
        steps=STEPS,
        batch=BATCH,
        criterion="Pilot on all nine sources with same optimizer budget. Compare the final 3000-step projection-enabled and projection-masked direct policies. Use 1000 steps only as a trajectory diagnostic. Measure control in all original simulators and goal dependence in every available recorded source including the external robot, before any decision. No task branches, normalization by ID, per-camera adjustments or test-time training. Results share a single initialization seed. No replacement on regressions.",
    )
    if path.exists():
        assert read(path) == book
    else:
        save_json(path, book)
    lock = file_digest(path)
    print("sealed", lock, sizes, flush=True)
    for mode in policy.MODES:
        final = OUT / f"{mode}_{STEPS}.json"
        if final.exists():
            assert read(final)["plan"] == lock and read(final)["sha"] == file_digest(final.with_suffix(".pt"))
        else:
            fit(data, sizes, mode, lock)


if __name__ == "__main__":
    run()
