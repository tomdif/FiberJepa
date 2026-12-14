"""Evaluate one frozen sensor check on different scenes, matched scenes and time shifts."""

import argparse
from dataclasses import replace

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import agreement_data as data
from . import audit, tables, train
from . import droid_scenes as scenes
from . import relation_fit as fit
from .download import digest
from .robot_data import ensure, store

PARENT = "unified_s0"
NAME = "relations11_history"
OUT = audit.ROOT / "reference" / NAME
LABELS = ("consistent", "rgb", "wrist", "state")
CONDITIONS = ("support", "between", "same", "shift")


def layout(condition):
    """Reconstruct every intervention from numeric clip and scene IDs alone."""
    ensure(condition in CONDITIONS, "Unknown intervention")
    fixed = audit.record(scenes.INDEX)
    part = "dev" if condition == "support" else "test"
    actual = fixed[part]
    scene = np.array(actual["scene"])
    episode = np.array([x[0] for x in actual["starts"]])
    ids, first, sizes = np.unique(scene, return_index=True, return_counts=True)
    ensure(np.all(np.diff(ids) > 0) and np.all(np.diff(scene) >= 0) and max(sizes) <= 2, "Grouping")
    if condition == "support":
        rows = first * 48 + 2 + np.random.default_rng(385420).integers(38, size=len(first))
        pairs = np.arange(len(rows))
    else:
        if condition == "between":
            valid = (first[:, None] * 48 + np.arange(2, 40)).reshape(-1)
            rows = valid[data.pairing("droid", "test", episode[valid // 48])]
        else:
            matched = condition == "same"
            clips = first[sizes == 2] if matched else first
            rng = np.random.default_rng(385421 if matched else 385422)
            frac = (rng.uniform(size=(len(clips), 4)) + np.arange(4)) / 4
            earlier = 48 * clips[:, None] + 2 + ((38 if matched else 19) * frac).astype(np.int64)
            rows = np.stack((earlier, earlier + (48 if matched else 19)), axis=-1)
        pairs = np.repeat(np.arange(len(rows)), 8)
        rows = rows.ravel()
        frames = rows.reshape(-1, 2) // 48
        ensure(
            ((scene[frames[:, 0]] == scene[frames[:, 1]]) == (condition != "between")).all(),
            "Invalid scene pair",
        )
        ensure(
            ((frames[:, 0] == frames[:, 1]) == (condition == "shift")).all(),
            "Invalid donor episode",
        )
    ensure(
        ((rows % 48 >= 2) & (rows % 48 <= 39)).all(),
        "Invalid origins",
    )
    return dict(row=rows, episode=episode[rows // 48], scene=scene[rows // 48], pair=pairs)


def signature(file, condition):
    part = "dev" if condition == "support" else "test"
    spec = audit.record(fit.REGISTRY)[NAME]
    return dict(
        parent=PARENT,
        weight=tables.identity(PARENT),
        head=spec["sha256"],
        condition=condition,
        pack=audit.record(scenes.INDEX)[part]["sha256"],
        labels=list(LABELS),
        sha256=digest(file),
    )


@torch.inference_mode()
def predict(ds, rows, model, head, support):
    device = ds.rows.device
    indexes = torch.as_tensor(rows, device=device)
    ensure(torch.isin(indexes, ds.rows).all(), "Unknown origin")
    values = []
    for index in indexes.split(128):
        hist = ds.window(index).history
        clean = head.assess(model, hist)
        ensure(clean.labels == LABELS, "Different sensors")
        batch = [clean.probabilities]
        if not support:
            donor = torch.arange(len(index), device=device) ^ 1
            for k in LABELS[1:]:
                s = hist[k]
                ensure(
                    s.present is None
                    and s.channels is None
                    and (s.times is None or s.times.ndim == 1),
                    "Different coverage",
                )
                switched = {**hist, k: replace(s, values=s.values[donor])}
                batch.append(head.assess(model, switched).probabilities)
        values.append(torch.stack(batch, dim=1).cpu())
    return torch.cat(values).numpy()


def run(device):
    train.setup(device, data.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_checkpoint(
        audit.MODELS / (PARENT + ".pt"), device=device, sha256=tables.identity(PARENT)
    )
    entry = audit.record(fit.REGISTRY)[NAME]
    head, _ = fit.restore(NAME, PARENT, entry["sha256"])
    head.to(device)
    for split, conditions in (("dev", CONDITIONS[:1]), ("test", CONDITIONS[1:])):
        ds = scenes.load(split, model.calibration["droid"].stats, device)
        for condition in conditions:
            plan = layout(condition)
            score = predict(ds, plan["row"], model.model, head, split == "dev")
            file = OUT / (condition + ".npz")
            store(file, prediction=score, **plan)
            tables.setfile(
                file.with_suffix(".json"),
                signature(file, condition),
                not file.with_suffix(".json").exists(),
            )
            print(condition, score.shape, flush=True)
        del ds


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    run(torch.device(p.parse_args().device))
