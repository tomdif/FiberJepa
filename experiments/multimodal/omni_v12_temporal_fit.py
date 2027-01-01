"""Paired nine-source refinement controlling for extra optimization and source counts."""

import copy
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_way_eval as prev
from . import omni_v12_way_fit as old
from .omni_v12_cache import file_digest, save_json
from .omni_v12_way_fit import BATCH, FITS, STEPS, data, guide, objective, read, sample

ROOT = old.ROOT.parent / "temporal_fit"
WEIGHTS = Path("scratch/v12_temporal")
COVER = Path("/dev/shm/omnifiber-v12-way")
SOURCE = "c872c5b9fa766968d09f04d894d549e33f7e8d572d651967b9f0b5c691986dda"
MODES = ("original", "expanded")


def extend(replay, groups):
    checksum = COVER / "coverage_lock.json"
    assert file_digest(checksum) == SOURCE
    lock = read(checksum)
    assert [[k] for k in lock] == data.SOURCES[:4]
    size = [v["n"] for v in lock.values()] + groups[4:]
    n = sum(size)
    x, u, m = [a.new_zeros((n, *a.shape[1:])) for a in replay]
    off = 0
    for name, spec in lock.items():
        p = COVER / (name + ".json")
        assert file_digest(p) == spec["plan"]
        manifest = read(p)
        assert manifest["source"] == data.PARENT and manifest["task"] == name
        d = spec["axes"]
        start = off
        for (key, h, sha, batch, ids), part in zip(spec["parts"], manifest["parts"], strict=True):
            assert [key, h] == part
            file = COVER / (key + ".npz")
            assert file_digest(file) == sha
            sl = slice(off, off + batch)
            with np.load(file, allow_pickle=False) as z:
                rows = np.stack([z[k] for k in ("episode", "row", "start")], 1).astype("<i8")
                assert rows.shape == (batch, 3) and hashlib.sha256(rows.tobytes()).hexdigest() == ids
                delta = z["delta"]
                assert delta.shape == (batch, 11, 112, 112, 3) and delta.dtype == np.uint8
                np.cumsum(delta, axis=1, dtype=np.uint8, out=delta)
                x[sl].copy_(torch.from_numpy(delta))
                a = z["u"]
                assert a.shape == (batch, 10, 4, d) and np.isfinite(a).all()
                u[sl, :, :, :d].copy_(torch.from_numpy(a.clip(-1.0, 1.0)))
                m[sl, :d] = 1
                del delta
            off += batch
        assert off - start == spec["n"]
        print("loaded", name, off, flush=True)
    for a, b in zip((x, u, m), replay, strict=True):
        a[off:].copy_(b[sum(groups[:4]) :])
    return (x, u, m), size


def train(fit, mode, replay, groups, index, scale):
    dest = ROOT / mode / str(fit)
    dest.mkdir(exist_ok=True, parents=True)
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    final = WEIGHTS / f"{mode}_{fit}.pt"
    assert not final.exists() and not (dest / "plan.json").exists()
    seed = 718401 + fit
    net, parent, origin = prev.load_net(fit)
    torch.manual_seed(seed)
    net.requires_grad_(True)
    net = net.to(device="cuda", memory_format=torch.channels_last).train()
    teacher = copy.deepcopy(net).requires_grad_(False).eval()
    # The extra output channels are not used to condition the old axes.
    strata = torch.tensor(groups, device="cuda")
    offsets = strata.cumsum(0) - strata
    weights = scale.repeat_interleave(BATCH // 9, 0)[:, None]
    spec = dict(
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(__file__).with_name("omni_v12_" + k + ".py"))
            for k in (
                "way_fit",
                "way_eval",
                "way_guide",
                "path_test",
                "branch_fit",
                "scope_cache",
                "coherence",
                "control",
            )
        },
        keys=prev.KEYS,
        mode=mode,
        coverage=SOURCE,
        origin=origin,
        fit=fit,
        parent=parent,
        seed=seed,
        source=data.PARENT,
        inputs=index,
        groups=groups,
        names=data.SOURCES,
        scale=scale.tolist(),
        steps=STEPS,
        batch=BATCH,
        params=sum(p.numel() for p in net.parameters()),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        protocol="Identical starting net and optimizer, one checkpoint per seed and condition across all nine sources. Equal draws per source, original axis scales, coupled random samples and timings. Change only which pre-existing training windows are available. Evaluate the direct inverse at three commands per observation and monitor replay and goal dependence. Any loss of a paired success or an input discrepancy blocks adoption.",
    )
    save_json(dest / "plan.json", spec)
    lock = file_digest(dest / "plan.json")
    slow = list(net.encoder.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": slow},
            {"params": [p for k, p in net.named_parameters() if not k.startswith("encoder.")]},
        ],
        lr=0.00025,
        weight_decay=0.012,
        fused=True,
    )
    tic = time.monotonic()
    stats = 0.0
    ids = []
    curves = []
    for i in range(1, STEPS + 1):
        gain = min(1, i / 240) * (0.07 + 0.93 * math.cos(0.5 * math.pi * i / STEPS) ** 2)
        for group, lr in zip(opt.param_groups, [0.00006, 0.00022], strict=True):
            group["lr"] = gain * lr
        rgb, h, u, m, actions = sample(replay, offsets, strata)
        ids.append(actions.int())
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, values = objective(net, rgb, h, u, m, weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(teacher.parameters()), list(net.parameters()), max(0.007, 8 / (i + 8)))
        stats = stats + values
        if i % 200 == 0:
            report = (stats / 200).tolist()
            assert np.isfinite(report).all()
            curves.append(dict(i=i, measure=report, seconds=time.monotonic() - tic))
            print(mode, fit, i, np.round(report[:7], 5), round(curves[-1]["seconds"], 1), flush=True)
            stats = 0.0
    draw = torch.stack(ids).cpu()
    guide.core.atomic_save(final, dict(state=teacher.cpu().state_dict(), plan=lock))
    save_json(
        dest / "score.json",
        dict(
            plan=lock,
            sha=file_digest(final),
            schedule=hashlib.sha256(draw[:, :, 1:].contiguous().numpy().tobytes()).hexdigest(),
            unchanged=hashlib.sha256(
                (draw[:, 48:] - torch.tensor([sum(groups[:4]), 0, 0], dtype=torch.int32))
                .contiguous()
                .numpy()
                .tobytes()
            ).hexdigest(),
            draw=hashlib.sha256(draw.numpy().tobytes()).hexdigest(),
            curves=curves,
            peak=torch.cuda.max_memory_allocated(),
            seconds=time.monotonic() - tic,
        ),
    )
    print("saved", fit, file_digest(final))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.61)
    torch.backends.cudnn.allow_tf32 = True
    src, groups, index = data.replay()
    assert len(groups) == 9 and sum(groups) == 14658
    assert read(data.OUT / "plan.json")["inputs"] == index
    scale = torch.stack([x.square().mean((0, 1, 2)).sqrt().clamp_min(0.055) for x in src[1].split(groups)])
    inputs = {"original": (src, groups)}
    for fit in FITS:
        for mode in MODES:
            if mode not in inputs:
                for _ in range(200):
                    if len(list(COVER.glob("*.npz"))) == 55 and len(list(COVER.glob("*.json"))) == 5:
                        break
                    time.sleep(5)
                inputs[mode] = extend(src, groups)
            x, g = inputs[mode]
            train(fit, mode, x, g, index, scale)
