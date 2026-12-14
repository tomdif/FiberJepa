"""Compare teaching both fields on every observation to varying one at a time."""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import request, tempo

from ..packing import kinetic
from ..packing import protocol as p
from . import tempo_capture as data
from . import tempo_rate as rate
from . import tempo_sensors as sensors
from . import tempo_words as words

ROOT = data.ROOT / "language"
STEPS = 1600
BATCH = 48
ARMS = (
    "complete",
    "separate",
    "voice",
    "text",
    "complete_voice",
    "complete_text",
    "complete_memory",
    "complete_local",
    "separate_memory",
    "separate_local",
)


def inputs(table, arm):
    """Retrain the same network with either source of evidence removed."""
    batch = dict(table)
    if arm.endswith("_memory"):
        batch["tokens"] = torch.zeros_like(batch["tokens"])
    elif arm.endswith("_local"):
        batch["keys"] = torch.zeros_like(batch["keys"])
    return batch


def reference():
    x = sensors.load("teach")["xyz", "arc"]
    return tempo.Directions(tempo.moments(x).mean(0))


def name(arm, seed):
    return f"request_{arm}_{seed}"


def objective(logits, y, arm):
    movement = y != 6
    # Conditioning on the other factor removes the spurious association
    # between "steady" and "normal" in the four teaching groups.
    rate_mask = movement if arm.startswith("complete") else (movement & (y % 2 == 0))
    shape_mask = movement if arm.startswith("complete") else ((y // 2) == 1)

    def cost(z, target, mask):
        loss = F.cross_entropy(z, target.masked_fill(~mask, -100), reduction="none")
        return loss.sum() / mask.sum().clamp_min(1)

    pace = cost(logits[:, :3], y // 2, rate_mask)
    smooth = cost(logits[:, 3:5], y % 2, shape_mask)
    decline = F.cross_entropy(logits[:, 5:7], (y == 6).long())
    return pace + smooth + decline


def sample(gen, n, m, arm):
    idx = torch.randint(n, (BATCH,), generator=gen)
    v = torch.randint(1, m, (BATCH,), generator=gen)
    u = torch.zeros_like(v)
    if arm.endswith("voice"):
        u = v % (m - 1) + 1
    if arm.endswith("text"):
        v = u
    return idx.repeat(2), torch.cat((u, v))


def fit(table, arm, seed, device):
    x = table["keys"]
    n = x.shape[1]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 254300)
    model = request.Request()
    model.calibrate(x[1:] if arm.endswith("voice") else x[:1] if arm.endswith("text") else x)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    draw = [sample(gen, n, len(x), arm) for _ in range(STEPS)]
    idx, views = [torch.stack(r).to(device) for r in zip(*draw, strict=True)]
    x, t, y = (table[k].to(device) for k in ("keys", "tokens", "labels"))
    trace = []
    for j in range(STEPS):
        i, v = idx[j], views[j]
        logits = model(x[v, i], t[v, i], v != 0)
        loss = objective(logits, y[i], arm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        lr = 0.00005 + 0.00075 * (1 + math.cos(math.pi * j / (STEPS - 1)))
        opt.param_groups[0]["lr"] = lr
        opt.step()
        trace.append([float(loss.detach()), float(norm), lr])
    return model.cpu().eval(), np.array(trace)


@torch.inference_mode()
def scores(model, table):
    x, t = table["keys"], table["tokens"]
    values = []
    for k in range(len(x)):
        audio = torch.full((len(x[k]),), k != 0, dtype=torch.bool)
        values.append(
            torch.cat(
                [
                    model(x[k, i : i + 64], t[k, i : i + 64], audio[i : i + 64])
                    for i in range(0, len(audio), 64)
                ]
            )
        )
    return torch.stack(values).numpy()


def load(arm, seed):
    file = rate.MODEL / (name(arm, seed) + ".pt")
    meta = torch.load(file, map_location="cpu", weights_only=True)
    p.check(
        meta["model"] == kinetic.SHA and meta["arm"] == arm and meta["seed"] == seed,
        "Wrong language readout",
    )
    net = request.Request()
    net.load_state_dict(meta["weights"], strict=True)
    p.check(all(torch.isfinite(v).all() for v in net.parameters()), "Invalid weight")
    return net.eval()


def main(arms, seeds, device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p.check(not data.LOCK.exists(), "Frozen models")
    train, valid = words.read("teach"), words.read("check")
    p.check(set(train["labels"].tolist()) == set(words.TEACH), "Unexpected teaching examples")
    ref = reference()
    rate.MODEL.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for arm in arms:
            dest = rate.MODEL / (name(arm, seed) + ".pt")
            log = ROOT / (name(arm, seed) + ".npz")
            p.check(not dest.exists() and not log.exists(), "Already trained")
            then = time.monotonic()
            model, trace = fit(inputs(train, arm), arm, seed, device)
            torch.save(
                dict(
                    weights=model.state_dict(),
                    model=kinetic.SHA,
                    arm=arm,
                    seed=seed,
                    torch=str(torch.__version__),
                ),
                dest,
            )
            values = scores(load(arm, seed), inputs(valid, arm))
            np.savez_compressed(log, trace=trace, check=values)
            hits = request.edits(values, ref) == valid["labels"].numpy()
            print(
                arm,
                seed,
                sum(x.numel() for x in model.parameters()),
                hits.sum(1).tolist(),
                len(hits[0]),
                round(trace[-1, 0], 4),
                round(time.monotonic() - then, 2),
                flush=True,
            )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    q.add_argument("--seeds", nargs="+", type=int, choices=rate.SEEDS, default=rate.SEEDS)
    q.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    main(**vars(q.parse_args()))
