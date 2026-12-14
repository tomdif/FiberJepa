"""Diagnose a missing force sensor while holding commands and readings fixed.

The motor and the latent observation encoder receive separate masks. Some
controls use 4096 unlabeled training measurements as support for estimating
the missing reading. Nothing from the future is retrieved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint
from fiberjepa import instruments as instruments
from fiberjepa.kinematics import ACTUATORS

from . import motor_data as bank
from . import motor_evaluate as ev
from . import motor_lock as lock
from . import train
from .download import digest
from .robot_data import ensure

NAMES = ("cube", "cria", "shear")
PANELS = tuple((n, "test") for n in NAMES) + (
    ("cria", "novel_contact"),
    ("shear", "pairs"),
    ("shear", "new_surface"),
)
MODES = (
    "measured",
    "absent",
    "layout",
    "zero",
    "cross",
    "reciprocal",
    "shuffled",
    "neighbor",
    "direct",
)
ROOT = Path("results/multimodal/instruments")
SEED = 6488201


def path(name, split):
    return ROOT / (name + "_" + split + ".npz")


def world_view(net, kind, x, other):
    memory = net.observe({kind: Signal.now(x)}, check=False)
    target = net.encoder.embed(memory)
    result = net.predict(memory, [(other, 0)], check=False)
    return target, result.latent[:, 0], result.values[:, 0]


def support(net, name, width, contact, device):
    """Subsample paired measurements from the training portion only."""
    trainset = bank.load(name, "train", device)
    obs = trainset.obs
    eligible = torch.nonzero(obs.visible[:, :width].all(1)).flatten().cpu().numpy()
    rng = np.random.default_rng([SEED, NAMES.index(name)])
    # Training windows may be sampled with replacement. Take one reference per row.
    _, unique = np.unique(trainset.row.cpu().numpy()[eligible], return_index=True)
    select = rng.choice(eligible[unique], 4096, replace=False)
    ids = torch.as_tensor(select, device=device)
    x, t = obs.state[ids, :width], obs.touch[ids, :contact]
    z, pred, _ = world_view(net, "touch", t, "state")
    return x, t, z, pred, trainset.row[ids].cpu().numpy()


def impute(net, measurements, view):
    # None of these methods receives a current or future touch measurement.
    x, t, z, p = measurements[:4]
    state, query, numeric = world_view(net, "state", view, "touch")
    width = t.size(-1)
    one = query @ z.T
    both = 0.5 * (one + state @ p.T)
    near = torch.cdist(view, x).topk(16, largest=False).indices

    def fill(score, values):
        return torch.softmax(32 * score, dim=1) @ values

    return dict(
        cross=fill(one, t),
        reciprocal=fill(both, t),
        shuffled=fill(both, t.roll(len(t) // 2, 0)),
        neighbor=t[near].mean(1),
        direct=numeric[:, :width],
    )


def spec(name, split):
    source = "test" if split == "pairs" else split
    meta = json.loads((bank.streams.DATA / name / "index.json").read_text())
    return dict(
        name=name,
        split=split,
        seed=SEED,
        archive=meta[source]["sha256"],
        train=meta["train"]["sha256"],
        lock=digest(lock.LOCK),
        views=list(MODES),
        seeds=list(lock.SEEDS),
        estimator=digest(Path(__file__)),
        layout=digest(Path(instruments.__file__)),
        sampling=digest(Path(ev.__file__)),
    )


@torch.inference_mode()
def run(bundle, models, name, split, device):
    source = "test" if split == "pairs" else split
    meta = spec(name, split)
    dest = path(name, split)
    record = dest.with_suffix(".json")
    if record.exists():
        ensure(
            json.loads(record.read_text()) == dict(meta, ledger=digest(dest)),
            "Different diagnostic",
        )
        return
    cal = bundle.calibration[name]
    width = len(cal.stats["state"][0])
    contact = len(cal.stats["touch"][0])
    net = bundle.model
    refs = support(net, name, width, contact, device)
    action = ACTUATORS[name]
    arrays, rows, _ = bank.collection(name, source, cal)
    idx = ev.indices(name, split, rows) if split != "dev" else bank.load(name, "dev").row.numpy()

    def data(k, r):
        return torch.as_tensor(arrays[k][r], device=device)

    errors = []
    fills = []
    carts = []
    for i in range(0, len(idx), 512):
        ix = idx[i : i + 512]
        x = data("state", ix)
        prev = data("action", ix[:, None] + np.arange(-bank.PAST, 0))
        plan = data("action", ix[:, None] + np.arange(bank.H))
        ensure(plan.size(-1) == action, "Wrong actuator width")
        seen = torch.ones_like(x, dtype=torch.bool)
        blank, _ = bank.features(net, x, seen, None, prev, plan, reference=False)
        zeros = cal.normalize("touch", x.new_zeros(len(x), contact))
        variants = dict(
            absent=blank,
            layout=instruments.preserve_layout(blank, contact),
            zero=instruments.preserve_layout(blank, contact, zeros),
        )
        for k, t in impute(net, refs, x).items():
            variants[k] = instruments.preserve_layout(blank, contact, t)
        # Actual contact is used only in the fully observed control and in scoring.
        true_contact = data("touch", ix)
        full, _ = bank.features(net, x, seen, true_contact, prev, plan, reference=False)
        variants["measured"] = full
        result = (
            torch.stack(
                [
                    torch.stack([m(variants[k], plan).change[:, -1, :width] for m in models])
                    for k in MODES
                ]
            )
            + x
        )
        y = data("state", ix + bank.H)
        errors.append((result - y).square().cpu())
        fills.append(
            torch.stack(
                [(variants[k].touch[:, :contact] - true_contact).square().mean(-1) for k in MODES]
            ).cpu()
        )
        if name == "shear":
            carts.append(result[:, :, :, 2].cpu())
    d = dict(
        squared=torch.cat(errors, 2).numpy(),
        imputation=torch.cat(fills, 1).numpy(),
        episode=arrays["episode"][idx],
        row=idx,
        support=refs[-1],
    )
    if name == "shear":
        d.update(cart=torch.cat(carts, 2).numpy(), truth=arrays["state"][idx + bank.H, 2])
    bank.ensure(all(np.isfinite(r).all() for r in d.values()), "Invalid numbers")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file, **d)
    tmp.replace(dest)
    tmp.write_text(json.dumps(dict(meta, ledger=digest(dest)), indent=2) + "\n")
    tmp.replace(record)
    print(
        name,
        split,
        "state",
        np.sqrt(d["squared"].mean((-1, -2))).mean(1).round(5).tolist(),
        flush=True,
    )
    print(name, split, "touch", np.sqrt(d["imputation"].mean(-1)).round(5).tolist(), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("part", choices=("dev", "test"))
    q.add_argument("--device", default="cuda")
    a = q.parse_args()
    device = torch.device(a.device)
    train.setup(device, SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    b = load_checkpoint(bank.FILE, sha256=bank.PARENT, device=device)
    registry = json.loads(lock.LOCK.read_text())
    models = [
        lock.load(k, registry["models"][k]["sha256"], device)[0]
        for k in (f"response_joint_s{s}" for s in lock.SEEDS)
    ]
    for name, split in [(m, "dev") for m in NAMES] if a.part == "dev" else PANELS:
        run(b, models, name, split, device)
