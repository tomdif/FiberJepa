"""Matched visual, impulse-prediction and supervised material fits.

No coefficient or impulse is supplied to the forward pass. At decision t
the input to the dynamics comes from the prefix ending with observation t.
This training program never reads the held-out groups or task outcomes.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.transfer.records import read, require, sha

from .data import FOLDER, LEARN, OUT, ROOT, TEACHER, cache, teacher
from .model import MODES, Adaptation, corrected, prior

FORECAST = ("f", "frame", "gate", "y", "z")
STEPS, BATCH = 16000, 192
COLUMNS = ("loss", "center", "angle_scaled", "tip", "embedding", "impulse", "past", "material")


def predict(net, data, remember=True):
    evidence, hidden = net.memory(data["f"], data["discrepancy"], data["weight"])
    history = prior(evidence)
    if not remember:
        history = torch.zeros_like(history)
    out, code, reaction = corrected(net, [data[k] for k in FORECAST], history)
    return out, code, reaction, hidden, history


def errors(out, actual):
    e = out - actual

    def length(q):
        return (q.square().sum(-1, keepdim=True) + 0.05**2).sqrt()

    return length(e[..., 2:4]), length(e[..., 4:6] * 23), length(e[..., :2])


def objective(net, data, mode):
    remember, joint, impulse, label = MODES[mode]
    out, code, reaction, hidden, history = predict(net, data, remember)
    p, a, tip = errors(out, data["actual"])
    wt = 0.5 + 1.8 * data["active"]

    def loss(y, goal, scale=0.15):
        return (wt * F.smooth_l1_loss(y, goal, beta=scale, reduction="none")).mean()

    pose = (wt * (p + 1.20 * a + 0.40 * tip)).mean()
    future = loss(code, data["future"])
    # Keep the normal term's weight unchanged when adding the three shear channels.
    n = 1 if mode == "pressure" else 4
    ground = data["impulse"][..., :n]
    push = (n / 4) * loss(reaction[..., :n], ground)
    past = (n / 4) * loss(net.memory.past(hidden)[..., :n], ground)
    # Material labels are used only as a separate diagnostic training arm.
    m = data["mu"].expand_as(p)
    supervised = loss(net.memory.material(history), (m - 0.3) * 3)
    total = pose
    if joint:
        total = total + 1.25 * future
    if impulse:
        total = total + 0.85 * push + 0.40 * past
    if label:
        total = total + 0.6 * supervised
    return total, torch.stack(
        (total, p.mean(), a.mean(), tip.mean(), future, push, past, supervised)
    ).detach()


def train_one(mode, data, seed, steps, batch, device):
    # Sampling is uniform over complete sequences. Preserve every prefix.
    torch.manual_seed(seed)
    net = Adaptation().train().to(device)
    target = copy.deepcopy(net).eval().requires_grad_(False)
    params, average = list(net.parameters()), list(target.parameters())
    rate = 0.0015
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=0.01, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, rate, steps, pct_start=0.10, cycle_momentum=False
    )

    def gradient():
        opt.zero_grad(set_to_none=True)
        index = torch.randint(len(data["f"]), (batch,), device=device)
        sample = {k: v[index] for k, v in data.items()}
        value, metrics = objective(net, sample, mode)
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        return metrics, index

    graph = None
    log = []
    total = torch.zeros(len(COLUMNS), device=device)
    started = time.monotonic()
    count = 0
    receipt = torch.zeros(batch, dtype=torch.int64, device=device)
    for i in range(steps):
        if device == "cuda" and i == 8:
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                stats, ids = gradient()
        if graph is None:
            stats, ids = gradient()
        else:
            graph.replay()
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(average, params, max(0.01, 1 / (i + 1)))
            total.add_(stats)
            receipt.add_(ids, alpha=i + 1)
            count += 1
            if i + 1 == steps or (i + 1) % 1000 == 0:
                require(torch.isfinite(total).all(), "Divergence")
                means = (total / count).tolist()
                log.append(dict(through=i + 1, averages=means))
                print(
                    mode,
                    i + 1,
                    "loss",
                    round(means[0], 5),
                    "center",
                    round(means[1], 4),
                    "elapsed",
                    round(time.monotonic() - started, 2),
                    flush=True,
                )
                total.zero_()
                count = 0
    return target.cpu().state_dict(), log, receipt.tolist()


def metadata(directory, folder, indices, steps, batch):
    return dict(
        training=list(indices),
        source=sha(folder / "practice.json"),
        replay=[sha(directory / f"set{j:04d}.npz") for j in indices],
        settings=sha(directory / "settings.json"),
        teacher=sha(TEACHER),
        columns=list(COLUMNS),
        steps=steps,
        batch=batch,
        modules={
            name: sha(Path(__file__).with_name(name + ".py")) for name in ("fit", "model", "data")
        },
    )


def restore(path, device, mode=None):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if mode is not None:
        require(ck["mode"] == mode, "Material training arm")
    require(ck["history"][-1]["through"] == ck["steps"], "Partial fit")
    net = Adaptation()
    net.load_state_dict(ck["model"], strict=True)
    return net.eval().requires_grad_(False).to(device)


def run(modes, directory, folder, out, device, seed, steps, batch, groups):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    out.mkdir(exist_ok=True, parents=True)
    indices = LEARN[:groups]
    if out == OUT:
        require(
            groups == len(LEARN) and steps == STEPS and batch == BATCH, "Choose a preview folder"
        )
        require(len(read(directory / "index.json")) >= len(indices), "Missing practice index")
    meta = metadata(directory, folder, indices, steps, batch)
    inputs = None
    checksum = None
    for mode in modes:
        path = out / f"{mode}_{seed}.pt"
        if not path.exists():
            if inputs is None:
                inputs = cache(teacher(device), device, indices, directory, folder)
                print("Cached", len(inputs["f"]), "trajectories", flush=True)
            model, log, receipt = train_one(mode, inputs, seed, steps, batch, device)
            with path.with_suffix(".part").open("xb") as file:
                torch.save(
                    dict(**meta, mode=mode, seed=seed, model=model, history=log, receipt=receipt),
                    file,
                )
            path.with_suffix(".part").replace(path)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        require(
            ck["mode"] == mode and ck["seed"] == seed and all(ck[k] == v for k, v in meta.items()),
            "Mismatched run",
        )
        restore(path, "cpu", mode)
        if checksum is None:
            checksum = ck["receipt"]
        require(checksum == ck["receipt"], "Different training schedule")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("modes", nargs="+", choices=list(MODES))
    cli.add_argument("--directory", type=Path, default=ROOT)
    cli.add_argument("--folder", type=Path, default=FOLDER)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--steps", type=int, default=STEPS)
    cli.add_argument("--batch", type=int, default=BATCH)
    cli.add_argument(
        "--groups", type=int, choices=range(1, len(LEARN) + 1), default=len(LEARN), metavar="N"
    )
    run(**vars(cli.parse_args()))
