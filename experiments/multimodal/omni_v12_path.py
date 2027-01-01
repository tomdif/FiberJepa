"""Self-supervised probes of order and inverse control in the visual latent.

Given a pair of images, predict the first two levels of the log signature of
the recorded commands between them. The signed areas encode which axes moved
first. No counterfactual state is labeled as true. Test-time inference is the
unmodified visual policy. The auxiliary decoder is discarded after training.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import omni_v12_control as control
from .omni_v12_cache import file_digest, save_json


def path_terms(u, mask):
    """First-order increments and oriented areas, computed on actual prefixes only."""
    with torch.autocast(device_type=u.device.type, enabled=False):
        x = u.float() * mask[..., None]
        before = x.cumsum(1) - x
        cross = before.transpose(1, 2) @ x
        area = 0.5 * (cross - cross.transpose(1, 2))
        idx = torch.triu_indices(x.size(2), x.size(2), offset=1, device=x.device)
        return x.sum(1), area[:, idx[0], idx[1]]


def target_features(u, mask):
    displacement, area = path_terms(u, mask)
    # Bound very long travel while keeping small rotations well resolved.
    return torch.asinh(displacement / 2.0), torch.asinh(area / 3.0)


def sample(images, actions, layout, rng, dev, n):
    if layout is None:
        ids = rng.integers(len(images), size=n)
        t = rng.integers(0, images.shape[1] - 30, size=n)
    else:
        offsets, lengths = layout
        ids = rng.integers(len(lengths), size=n)
        t = rng.integers(0, lengths[ids] - 30)
    gap = rng.integers(6, 31, size=n)
    gap[rng.random(n) < 0.35] = 25
    frames = np.stack((t, t + 6, t + gap), axis=1)
    past = t[:, None] + np.arange(-3, 0)
    path = t[:, None] + np.arange(30)
    if layout is None:
        obs = images[ids[:, None], frames]
        prev = actions[ids[:, None], np.maximum(0, past)]
        u = actions[ids[:, None], path]
    else:
        index = offsets[ids, None]
        obs = images[index + frames]
        prev = actions[index + np.maximum(0, past)]
        u = actions[index + path]
    prev[past < 0] = 0
    prev[rng.random(n) < 0.50] = 0
    return tuple(
        torch.from_numpy(np.ascontiguousarray(x)).to(dev, non_blocking=True) for x in (obs, prev, u, gap)
    )


class PathReadout(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.net = control.mlp(3 * 256, d + d * (d - 1) // 2, 512)

    def loss(self, codes, path, gap, kind):
        start, mid, end = codes.reshape(len(path), 3, -1).unbind(1)
        a = torch.cat((start, mid, start), 0)
        b = torch.cat((mid, end, end), 0)
        predicted = self.net(torch.cat((a, b, b - a), 1)).float()
        ticks = torch.arange(path.size(1), device=path.device)[None]
        observed = ticks < gap[:, None]
        masks = torch.cat(((ticks < 6).expand_as(observed), observed & (ticks >= 6), observed), 0)
        d, w = target_features(path.repeat(3, 1, 1), masks)
        delta_loss = F.smooth_l1_loss(predicted[:, : self.d], d, beta=0.25)
        order_loss = F.smooth_l1_loss(predicted[:, self.d :], w, beta=0.25)
        if kind == "path":
            return delta_loss + order_loss
        if kind == "endpoint":
            return delta_loss
        raise ValueError(kind)


def train(a, readout=PathReadout, source=None):
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / ".train.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cache = a.cache
    spec = json.loads(a.index.read_text())
    expected = dict(processed=len(spec["splits"]["train"]), split=file_digest(a.index))
    if json.loads((cache / "progress.json").read_text()) != expected:
        raise ValueError("Stale replay")
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12, dev.index)
        torch.backends.cudnn.allow_tf32 = True
    images = np.load(cache / "rgb.npy", mmap_mode="r")
    actions = np.load(cache / "actions.npy", mmap_mode="r")
    layout = None
    if "lengths" in spec:
        lengths = np.asarray(spec["lengths"], np.int64)
        if min(lengths) <= 30 or lengths.sum() != len(images) or len(images) != len(actions):
            raise ValueError("Packed replay mismatch")
        layout = (lengths.cumsum() - lengths, lengths)
    elif images.shape[:2] != (expected["processed"], 201) or actions.shape[:2] != (len(images), 200):
        raise ValueError("Replay mismatch")
    rng = np.random.default_rng(a.seed + 9145)
    torch.manual_seed(a.seed)
    cfg = dict(axes=actions.shape[-1], chunk=6)
    model = control.DirectJEPA(**cfg).to(dev, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    head = readout(cfg["axes"]).to(dev)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=0.0007, weight_decay=0.01, fused=dev.type == "cuda")
    meta = dict(
        seed=a.seed,
        steps=a.steps,
        index_sha256=expected["split"],
        source_sha256=file_digest(Path(__file__)),
        readout_sha256=file_digest(source or Path(__file__)),
        base_sha256=file_digest(Path(control.__file__)),
        kind=a.kind,
        aux_weight=a.weight,
        batch=a.batch,
        train_parameters=sum(p.numel() for p in params),
        deployed_parameters=sum(p.numel() for p in model.parameters()),
    )
    record = out / "run.json"
    if record.exists() and json.loads(record.read_text()) != meta:
        raise RuntimeError("Run ID collision")
    save_json(record, meta)
    state_file = out / "training.pt"
    start = 0
    if state_file.exists():
        ck = torch.load(state_file, weights_only=True, map_location="cpu")
        if ck["meta"] != meta:
            raise ValueError("Cannot mix trials")
        for key, part in (("net", model), ("ema", ema), ("head", head), ("opt", opt)):
            part.load_state_dict(ck[key])
        rng.bit_generator.state = ck["rng"]
        torch.random.set_rng_state(ck["cpu"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda"], device=dev)
        start = ck["step"]
        del ck
    captures = []

    def keep_codes(m, args, out):
        captures.append(out)

    # The hook exposes exactly the encoder values used in the baseline loss.
    hook = model.encoder.register_forward_hook(keep_codes)
    print("Path training", meta, "starting after", start, flush=True)
    then = time.monotonic()
    sums = torch.zeros(5, device=dev)
    count = 0
    for step in range(start + 1, a.steps + 1):
        warm = min(200, max(1, a.steps // 10))
        mult = (
            step / warm
            if step < warm
            else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm)))
        )
        opt.param_groups[0]["lr"] = 0.0007 * mult
        rgb, prev, u, gap = sample(images, actions, layout, rng, dev, a.batch)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            base, stats = control.joint_loss(model, rgb, prev, u[:, :6], 0.25, 0.35, 0.03)
            if len(captures) != 1:
                raise ValueError("Expected a single shared encoder pass")
            aux = head.loss(captures.pop(), u, gap, a.kind)
            loss = base + a.weight * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(model.parameters()), max(0.015, 1 / (1.0 + step))
            )
            for x, y in zip(ema.buffers(), model.buffers(), strict=True):
                if x.is_floating_point():
                    x.lerp_(y, max(0.03, 1 / (1.0 + step)))
                else:
                    x.copy_(y)
            sums[:4] += stats
            sums[4] += aux.detach()
        count += 1
        if step == start + 1 or step % 100 == 0 or step == a.steps:
            vals = (sums / count).tolist()
            if not all(math.isfinite(v) for v in vals):
                raise FloatingPointError("Nonfinite training loss")
            info = dict(
                step=step,
                action_mae=vals[1],
                latent_retrieval=vals[3],
                path_loss=vals[4],
                steps_per_second=(step - start) / (time.monotonic() - then),
            )
            with (out / "training.jsonl").open("a") as f:
                print(json.dumps(info), file=f)
            print(info, flush=True)
            sums.zero_()
            count = 0
        if step % 1000 == 0 or step == a.steps:
            dst = out / f"model_{step}.pt"
            control.atomic_save(dst, dict(meta=meta, step=step, cfg=cfg, state=ema.state_dict()))
            control.atomic_save(
                state_file,
                dict(
                    meta=meta,
                    step=step,
                    ema=ema.state_dict(),
                    net=model.state_dict(),
                    head=head.state_dict(),
                    opt=opt.state_dict(),
                    rng=rng.bit_generator.state,
                    cpu=torch.random.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                ),
            )
    hook.remove()
    save_json(out / "done.json", dict(step=a.steps, sha256=file_digest(out / f"model_{a.steps}.pt")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, default=Path("results/multimodal/omni_v12/cube/index.json"))
    p.add_argument("--cache", type=Path, default=Path("/dev/shm/omni_v12_cube"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kind", choices=["endpoint", "path"], required=True)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weight", type=float, default=0.18)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="cuda")
    train(p.parse_args())
