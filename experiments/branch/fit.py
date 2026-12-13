"""Learn the utility of a push from a bank of physical continuations.

All variants allocate and evaluate every head, see the same input, use
identical samples, and share the optimizer schedule. Setting a loss weight
to zero leaves the corresponding head without that training signal.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.transfer.records import read, require, sha, write
from fiber.branch.model import Choice

from .dataset import load
from .opportunity import value
from .practice import GROUPS, HERE, LEARN, ROOT

OUT = Path("models/branch")
# Whether there is direct outcome training, embedding alignment, and a pair loss.
MODES = {
    "motion": (False, 0.0, False),
    "single": (True, 0.0, False),
    "direct": (True, 0.0, True),
    "branch": (True, 1.0, True),
    "embed": (False, 1.0, False),
}
STEPS = 5500
BATCH = 192
LR = 0.0016
FILES = tuple(
    [HERE / f"{s}.py" for s in ("practice", "opportunity", "dataset", "fit")]
    + [Path(f"fiber/branch/{s}.py") for s in ("model", "features", "bank")]
)
INPUTS = ("feats", "valid", "motion", "latent", "grade", "soft")


def objective(outputs, batch, mode):
    direct, embed, rank = MODES[mode]
    z, p, s, motion = outputs
    ok = batch["valid"].float()
    count = ok.sum().clamp_min(1.0)

    def avg(x):
        return (x.mean(-1) * ok).sum() / count

    correction = avg(F.smooth_l1_loss(motion, batch["motion"], beta=0.16, reduction="none"))
    latent = avg(F.smooth_l1_loss(z, batch["latent"], beta=0.18, reduction="none"))
    label = batch["grade"]
    bce = avg(F.binary_cross_entropy_with_logits(p, label, reduction="none"))
    smooth = avg((s.sigmoid() - batch["soft"]).square())
    expected = value(p.sigmoid(), s.sigmoid())
    measured = value(label, batch["soft"])
    margin = measured.unsqueeze(-1) - measured.unsqueeze(-2)
    difference = expected.unsqueeze(-1) - expected.unsqueeze(-2)
    # Each comparison is within the exact same start and goal.
    weights = ok.unsqueeze(-1) * ok.unsqueeze(-2) * margin.abs()
    regret = (weights * (difference - margin).square()).sum() / weights.sum().clamp_min(1.0)
    total = (
        correction
        + embed * 1.75 * latent
        + float(direct) * (bce + 1.2 * smooth)
        + float(rank) * 0.95 * regret
    )
    return total, torch.stack([total, correction, bce, smooth, regret, latent]).detach()


def predict(net, feats, project, mode):
    z, p, s, m = net(feats)
    if mode == "embed":
        # The projection reconstructs a neighborhood of shifted goals.
        # Read closeness at the nominal pose and the nominal tolerance.
        field = project.reconstruct(z).unflatten(-1, (3, 21, 5))
        present, average, best = field[..., 0, 1].clamp(0.0, 1.0).unbind(-1)
        score = 0.67 * present + 0.19 * average + 0.14 * best
    else:
        score = value(p.sigmoid(), s.sigmoid())
    return score, m, z


def evaluate(net, data, project, mode, stream=1024):
    batches = [predict(net, q, project, mode) for q in data["feats"].split(stream)]
    score, shift, code = [torch.cat(xs) for xs in zip(*batches, strict=True)]
    mask = data["valid"]
    measures = {
        "motion_mae": (shift - data["motion"])[mask].abs().mean(),
        "latent_mae": (code - data["latent"])[mask].abs().mean(),
    }
    return score, {k: round(float(v), 7) for k, v in measures.items()}


def cpu(state):
    return {k: v.detach().cpu() for k, v in state.items()}


def fit(data, mode, seed, steps, batch, device):
    torch.manual_seed(seed)
    net = Choice().to(device)
    net.calibrate(data["feats"][data["valid"]])
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.012, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        LR,
        total_steps=steps,
        cycle_momentum=False,
        pct_start=0.08,
        div_factor=8.0,
        final_div_factor=10.0,
    )
    # Host indices are fixed before training and independent of the variant.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 6571453]))
    order = rng.integers(0, len(data["feats"]), (steps, batch), dtype="<i8")
    digest = hashlib.sha256(order.tobytes()).hexdigest()
    order = torch.as_tensor(order, device=device)
    params = list(ema.parameters())
    learned = [v.detach() for v in net.parameters()]
    start = time.perf_counter()
    stats = order.new_zeros(6, dtype=torch.float32)
    history = []
    for j in range(steps):
        group = {k: data[k].index_select(0, order[j]) for k in INPUTS}
        opt.zero_grad(set_to_none=True)
        obj, metrics = objective(net(group["feats"]), group, mode)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        schedule.step()
        torch._foreach_lerp_(params, learned, max(0.012, 1.0 / (1 + j)))
        stats += metrics
        if (j + 1) % 500 == 0 or j + 1 == steps:
            row = (stats / (j + 1)).cpu().tolist()
            require(np.isfinite(row).all(), "Nonfinite optimization")
            history.append(dict(through=j + 1, average=row))
            print(
                mode,
                seed,
                j + 1,
                "objective",
                round(row[0], 5),
                "time",
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    return ema, history, digest


def run(modes, seed, directory, out, device, steps, batch, learn):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if out == OUT:
        require(learn == LEARN and steps == STEPS and batch == BATCH, "Separate preview")
    out.mkdir(parents=True, exist_ok=True)
    held = GROUPS - LEARN if learn == LEARN else 0
    tic = time.perf_counter()
    data, dev, projection = load(directory, device, learn, held)
    print(
        "Loaded",
        len(data["valid"]),
        round(float(projection.retained), 6),
        round(time.perf_counter() - tic, 2),
        flush=True,
    )
    meta = dict(
        files={str(f): sha(f) for f in FILES},
        training=sha(directory / "index.json"),
        setup=read(directory / "setup.json"),
        seed=seed,
        steps=steps,
        batch=batch,
        learn=learn,
        parameters=sum(x.numel() for x in Choice().parameters()),
    )
    for mode in modes:
        path = out / f"{mode}_{seed}.pt"
        require(not path.exists(), str(path))
        net, history, digest = fit(data, mode, seed, steps, batch, device)
        if dev is not None:
            with torch.no_grad():
                _, errors = evaluate(net, dev, projection, mode)
            print(mode, errors, flush=True)
        else:
            errors = None
        record = dict(**meta, mode=mode, receipt=digest, history=history, errors=errors)
        with path.with_suffix(".part").open("xb") as f:
            torch.save(
                dict(
                    **record, model=cpu(net.state_dict()), projection=cpu(projection.state_dict())
                ),
                f,
            )
        path.with_suffix(".part").replace(path)
        write(path.with_suffix(".json"), dict(**record, sha256=sha(path)))


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("modes", nargs="+", choices=list(MODES))
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--directory", type=Path, default=ROOT)
    c.add_argument("--out", type=Path, default=OUT)
    c.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    c.add_argument("--steps", type=int, default=STEPS)
    c.add_argument("--batch", type=int, default=BATCH)
    c.add_argument("--learn", type=int, default=LEARN)
    run(**vars(c.parse_args()))
