"""Forecast held-out trajectories under the same actions and matched sensor removals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import motor_data as bank
from . import motor_lock as lock
from . import train
from .download import digest
from .robot_data import ensure

OUT = Path("results/multimodal/motor")
MODELS = ("hold", "parent", *lock.NAMES)
PANELS = tuple((name, "test") for name in bank.SOURCES) + (
    ("shear", "pairs"),
    ("shear", "new_surface"),
    ("cria", "novel_contact"),
    ("libero", "new_tasks"),
)


def views(name, split):
    options = ["observed"]
    if name != "shear":
        options.extend(["camera", "swapped"])
    if name in ("cube", "shear", "cria"):
        options.append("no_contact")
    if name == "cube":
        options.append("sparse")
    return options


def file(name, split, view):
    return OUT / f"{name}_{split}_{view}.npz"


def indices(name, split, rows):
    """Reproduce the registered sample. Additional matched-pair panels use every row."""
    if split in ("pairs", "new_surface"):
        ensure(name == "shear" and len(rows) == 8192, "Incomplete pairs")
        return rows.copy()
    salt = list(bank.SIZES).index(split) if split in bank.SIZES else 83
    rng = np.random.default_rng([bank.SEED, bank.SOURCES.index(name), salt])
    return np.sort(rng.choice(rows, min(len(rows), 4096), replace=False))


def scramble(episode):
    """Derange by episode, preserving exactly the same set of frames."""
    order = np.argsort(episode, kind="stable")
    n = len(order)
    ans = np.empty(n, int)
    ans[order] = np.roll(order, n // 2)
    ensure((episode[ans] != episode).all(), "Cannot permute without same-episode collisions")
    return ans


def metadata(name, split, view, sha, stats):
    return dict(
        name=name,
        split=split,
        view=view,
        sha256=sha,
        lock=digest(lock.LOCK),
        std=stats["state"][1],
        code=digest(Path(__file__)),
        models=list(MODELS),
    )


@torch.inference_mode()
def evaluate(b, models, name, split, device):
    source = "test" if split == "pairs" else split
    cal = b.calibration[name]
    data, rows, sha = bank.collection(name, source, cal)
    idx = indices(name, split, rows)
    width = data["state"].shape[1]
    ep = data["episode"][idx]

    def tensor(a):
        return torch.as_tensor(a, device=device)

    for view in views(name, split):
        dest = file(name, split, view)
        record = dest.with_suffix(".json")
        meta = metadata(name, split, view, sha, cal.stats)
        if record.exists():
            ensure(
                json.loads(record.read_text()) == dict(meta, ledger=digest(dest)),
                "Existing panel changed",
            )
            continue
        frames = scramble(ep) if view == "swapped" else np.arange(len(ep))
        errors = []
        positions = []
        previous = []
        for i in range(0, len(idx), 512):
            section = slice(i, i + 512)
            a = idx[section]
            old = a[:, None] + np.arange(-bank.PAST, 0)
            signal = a[:, None] + np.arange(bank.H)
            now = tensor(data["state"][a])
            visible = torch.ones_like(now, dtype=torch.bool)
            if view == "sparse":
                visible[:, 5] = False
            frame = (
                tensor(data["rgb"][idx[frames[section]]]) if view in ("camera", "swapped") else None
            )
            touch = tensor(data["touch"][a]) if "touch" in data and view != "no_contact" else None
            plan = tensor(data["action"][signal])
            obs, raw = bank.features(
                b.model, now, visible, touch, tensor(data["action"][old]), plan, frame
            )
            # No target is passed to either predictor.
            values = [torch.zeros_like(raw), raw]
            for model in models.values():
                values.append(model(obs, plan).change[:, -1])
            change = torch.stack(values)[:, :, :width]
            given = now.masked_fill(~visible, 0)
            estimate = change + given
            target = tensor(data["state"][a + bank.H])
            errors.append(((estimate - target).square() * visible).cpu())
            previous.append(given.cpu())
            if name == "shear":
                positions.append(torch.cat((estimate[:, :, 2], target[None, :, 2]), 0).cpu())
        squared = torch.cat(errors, 1).numpy()
        ensure(
            squared.shape == (len(MODELS), len(ep), width) and np.isfinite(squared).all(),
            "Incomplete predictions",
        )
        keep = np.ones(width, bool)
        if view == "sparse":
            keep[5] = False
        d = dict(episode=ep, row=idx, channels=keep, squared=squared)
        if view in ("camera", "swapped"):
            d["frame_row"] = idx[frames]
        if name == "shear":
            d["cart"] = torch.cat(positions, 1).numpy()
        if split == "test" and view == "observed":
            control = bank.load(name, split)
            np.testing.assert_array_equal(idx, control.row.numpy())
            np.testing.assert_array_equal(ep, control.episode.numpy())
            torch.testing.assert_close(
                torch.cat(previous), control.obs.state[:, :width], atol=0, rtol=0
            )
            torch.testing.assert_close(
                torch.from_numpy(squared[1]),
                (control.reference - control.change[:, -1])[:, :width].square(),
                rtol=1e-4,
                atol=3e-6,
            )
        dest.parent.mkdir(exist_ok=True, parents=True)
        temp = dest.with_suffix(".partial")
        with temp.open("wb") as f:
            np.savez_compressed(f, **d)
        temp.replace(dest)
        meta.update(ledger=digest(dest))
        temp.write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
        temp.replace(record)
        print(
            dest.stem,
            len(idx),
            np.sqrt(squared[:, :, keep].mean((1, 2))).round(5).tolist(),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--sources", nargs="+", choices=bank.SOURCES, default=list(bank.SOURCES))
    a = p.parse_args()
    device = torch.device(a.device)
    train.setup(device, bank.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = load_checkpoint(bank.FILE, device=device, sha256=bank.PARENT)
    panel = json.loads(lock.LOCK.read_text())
    nets = {n: lock.load(n, panel["models"][n]["sha256"], device)[0] for n in lock.NAMES}
    for name, split in PANELS:
        if name in a.sources:
            evaluate(bundle, nets, name, split, device)
