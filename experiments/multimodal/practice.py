"""Continue a single multimodal fit on image goals while revisiting all earlier sensors."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import audit, continual, objective, streams, train
from . import goal_learning as goals
from .download import digest
from .robot_data import ensure

STEPS = 11700
RATE = 0.0002
REPLAY_SEED = 78615


def code():
    return {
        **continual.code(),
        **{
            str(Path("experiments/multimodal") / (k + ".py")): digest(
                Path("experiments/multimodal") / (k + ".py")
            )
            for k in ("goal_learning", "practice")
        },
    }


def update(model, optimizer, sets, windows, old, aux, g, step, spec):
    device = g.device
    lr = train.schedule(step, spec["steps"], spec["lr"])
    params = list(model.parameters())
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    context = dict(
        device_type=device.type, enabled=spec["precision"] == "bf16", dtype=torch.bfloat16
    )
    index = spec["seed"] * 10000019 + step
    g.manual_seed(index + 7305411)
    previous, side = old
    with torch.autocast(**context):
        rehearsal, _ = objective.batch_loss(
            model, sets[previous], spec["batch"], g, secondary=side, reciprocal=True
        )
    rehearsal.backward()
    stats = dict(old_loss=rehearsal.detach())
    source, d = aux
    if source is not None:
        first = continual.save_gradients(params)
        g.manual_seed(index + 313313)
        data = goals.examples(sets[source], windows[source], d, spec["batch"], g)
        with torch.autocast(**context):
            loss, values = goals.objective_pair(model, *data, spec["mode"] != "cue", g)
        loss.backward()
        stats.update({k: v.detach() for k, v in values.items()})
        grad = continual.install(params, first, project=True)
        stats["goal_norm"] = grad.pop("caption_norm")
        stats.update(grad)
    else:
        stats["rehearsal_norm"] = torch.nn.utils.clip_grad_norm_(
            params, max_norm=1.0, error_if_nonfinite=True
        )
    values = torch.stack(list(stats.values())).float().tolist()
    ensure(all(math.isfinite(x) for x in values), "Invalid gradient or objective")
    probe = (step + 1) % spec["probe"] == 0 or step + 1 in (1, 16, spec["steps"])
    if probe:
        before = torch.cat([p.detach().flatten() for p in params])
    optimizer.step()
    record = dict(
        step=step + 1,
        lr=lr,
        source=previous,
        secondary=side,
        practice=source,
        distance=d,
        **dict(zip(stats, values, strict=True)),
    )
    if probe:
        after = torch.cat([p.detach().flatten() for p in params])
        rate = float((after - before).norm() / before.norm().clamp_min(1e-12))
        ensure(math.isfinite(rate), "Invalid update")
        record["relative_update"] = rate
    return record


def fit(a):
    ensure(
        a.name
        and a.name.replace("_", "").isalnum()
        and a.mode in goals.MODES
        and a.batch >= goals.OPTIONS
        and a.batch % 4 == 0
        and 0 < a.lr < 0.01
        and a.seed >= 0
        and min(a.probe, a.steps, a.save, a.report) > 0
        and (a.stop is None or 0 < a.stop <= a.steps),
        "Invalid setup",
    )
    out = a.output / (a.name + ".pt")
    checkpoint = a.work / (a.name + ".pt")
    log = a.logs / (a.name + ".json")
    ensure(
        not out.exists() and not log.exists() and a.resume == checkpoint.exists(),
        "Resume or output conflict",
    )
    device = torch.device(a.device)
    train.setup(device, a.seed)
    if a.precision == "bf16":
        ensure(device.type == "cuda" and torch.cuda.is_bf16_supported(), "BF16 support")
    pack = load_checkpoint(a.parent, device=device, sha256=a.sha256)
    ensure("practice" not in pack.info and pack.model.refiner is None, "Unexpected parent")
    sets = continual.replay(a, pack, device)
    windows = {k: goals.eligible(sets[k]) for k in goals.SOURCES}
    old = train.order(a.seed + REPLAY_SEED, a.steps, list(sets))
    new = goals.schedule(a.seed, a.steps, a.mode)
    spec = dict(
        parent=pack.info["sha256"],
        steps=a.steps,
        mode=a.mode,
        seed=a.seed,
        batch=a.batch,
        lr=a.lr,
        probe=a.probe,
        precision=a.precision,
        code=code(),
        eligible={k: len(v) for k, v in windows.items()},
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        torch=str(torch.__version__),
    )
    model = pack.model.train()
    for stem in (model.encoder.sensors.rgb, model.encoder.sensors.audio):
        stem.to(memory_format=torch.channels_last)
    optimizer = continual.optimize(model, device)
    generator = torch.Generator(device=device)
    history = []
    if a.resume:
        snapshot = torch.load(checkpoint, map_location="cpu", weights_only=True)
        ensure(snapshot["spec"] == spec, "Different experiment")
        model.load_state_dict(snapshot["model"])
        optimizer.load_state_dict(snapshot["optimizer"])
        history = snapshot["trace"]
        ensure(0 < len(history) == snapshot["steps"] <= a.steps, "Resume trace")
        del snapshot
    start = len(history)
    print(a.name, pack.info["count"], spec["eligible"], spec["parent"], flush=True)
    origin = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(start, a.steps):
        row = update(model, optimizer, sets, windows, old[i], new[i], generator, i, spec)
        history.append(row)
        j = i + 1
        if j % a.report == 0 or j in (1, 16, a.steps):
            block = history[max(start, j - a.report) :]
            stats = [
                (k, round(float(np.mean([r[k] for r in block])), 5))
                for k in ("old_loss", "goal_loss", "control", "program_hit")
                if k in row
            ]
            print(
                "step",
                j,
                *stats,
                "s/step",
                round((time.perf_counter() - origin) / (j - start), 4),
                "peak_GiB",
                round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
                if device.type == "cuda"
                else 0,
                flush=True,
            )
        if j % a.save == 0 or j == a.stop:
            train.store(
                checkpoint,
                dict(
                    spec=spec,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    steps=j,
                    trace=history,
                ),
            )
        if j == a.stop and j < a.steps:
            return
    file = torch.load(a.parent, map_location="cpu", weights_only=True)
    ensure(digest(a.parent) == spec["parent"], "Changed parent")
    file.update(
        model={k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        practice=spec,
    )
    ensure(all(torch.isfinite(x).all() for x in file["model"].values()), "Nonfinite final weights")
    train.store(out, file)
    child = load_checkpoint(out)
    ensure(
        child.info["practice"] == spec and child.calibration == pack.calibration,
        "Invalid final model",
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as fp:
        json.dump(
            dict(
                checkpoint=child.info["sha256"],
                count=child.info["count"],
                practice=spec,
                trace=history,
            ),
            fp,
            allow_nan=False,
            separators=(",", ":"),
        )
        fp.write("\n")
    print("Complete", out, child.info["sha256"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=goals.MODES, default="slots")
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--media-cache", type=Path, default=Path("scratch/media59"))
    p.add_argument("--output", type=Path, default=audit.MODELS)
    p.add_argument("--work", type=Path, default=Path("scratch/resume"))
    p.add_argument("--logs", type=Path, default=audit.ROOT / "practice")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--precision",
        choices=("fp32", "bf16"),
        default="bf16" if torch.cuda.is_available() else "fp32",
    )
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--lr", type=float, default=RATE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report", type=int, default=260)
    p.add_argument("--probe", type=int, default=64)
    p.add_argument("--save", type=int, default=1170)
    p.add_argument("--stop", type=int)
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    fit(parser().parse_args())
