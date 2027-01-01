"""Regenerate the v10 event-replay control and cache train-only features for Grid9 routing."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .omni_v10_grid9_event_replay_ablation import (
    Grid9EntityFiberV2Cat,
    _load_grid9_splits,
    build_train_rgb_event_index,
    train_direct_head_arm,
)

HEADS = ("sys1_conv.", "sys1_head.", "sys1_cat_head.")
ARM = "event_randomized_end"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_pt(path, obj):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def pooled(tokens):
    x = tokens.float()
    return torch.cat([x.mean(1), x.amax(1), x.amin(1), x.std(1, unbiased=False)], -1)


def sample_train(splits, events, seed, views=4):
    """No episode or source identifiers are included in the model inputs."""
    rng = np.random.default_rng(seed + 118)
    for key, sp in splits.items():
        positive = {e for e, _, _ in events[key]["event_starts"]}
        for eid in sp["train_eps"]:
            off, length = int(sp["ep_off"][eid]), int(sp["ep_len"][eid])
            ix = off + rng.integers(length, size=views)
            yield sp["pixels"][ix], int(eid in positive)


@torch.inference_mode()
def extract(model, splits, events, seed, dev):
    blocks, labels = zip(*sample_train(splits, events, seed))
    images = torch.from_numpy(np.stack(blocks))
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        xs = [pooled(model.encoder(b.to(dev))).cpu() for b in images.flatten(0, 1).split(128)]
    return torch.cat(xs).view(images.size(0), images.size(1), -1), torch.tensor(labels)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("/root/CleanJepa/data_grid9"))
    p.add_argument("--refs", type=Path, default=Path("results/multimodal/omni_v10"))
    p.add_argument("--models", type=Path, default=Path("models/multimodal"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 42, 3072])
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    lock = (a.out / ".control.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20, dev.index)
    splits = _load_grid9_splits(a.data)
    events = build_train_rgb_event_index(splits)
    for s in a.seeds:
        ref = json.loads((a.refs / f"v10_grid9_event_replay_ablation_s{s}.json").read_text())
        path = a.models / ref["frozen_base_ckpt"]
        base_sha = sha(path)
        if base_sha != ref["base_sha256"]:
            raise ValueError(f"Wrong model for {s}")
        dest = a.out / f"control_s{s}.pt"
        if dest.exists():
            cached = torch.load(dest, map_location="cpu", weights_only=True)
            if (
                cached["base_sha256"] != base_sha
                or cached["source_sha256"] != sha(Path(__file__))
                or cached["seed"] != s
            ):
                raise RuntimeError(f"Incompatible existing control {dest}")
            continue
        ck = torch.load(path, map_location="cpu", weights_only=True)
        base = Grid9EntityFiberV2Cat(n_slots=int(ck["n_slots"])).eval().to(dev)
        base.load_state_dict(ck["state"], strict=True)
        print(f"Restoring ordinary policy from {path}", flush=True)
        train = ref["arms"][ARM]["train"]
        model, info = train_direct_head_arm(base, splits, events, dev, arm=ARM, steps=train["steps"], seed=s)
        if info["distinct_train_pairs_seen"] != train["distinct_train_pairs_seen"]:
            raise RuntimeError(f"Unexpected replay sampling for seed {s}")
        feats, targets = extract(base, splits, events, s, dev)
        heads = {k: v.cpu() for k, v in model.state_dict().items() if k.startswith(HEADS)}
        atomic_pt(
            dest,
            dict(
                seed=s,
                base_sha256=base_sha,
                source_sha256=sha(Path(__file__)),
                train=info,
                heads=heads,
                features=feats,
                event_target=targets,
            ),
        )
        print("Ready", dest, info, feats.shape, int(targets.sum()), flush=True)


if __name__ == "__main__":
    main()
