"""Measure the simulated outcomes with the frozen image features, never a grade."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from fiber.shared.parts import Parts
from fiber.shared.tracker import load

from .data import digest, signature
from .loop_sources import DIR, DOC, GROUPS, HORIZONS, INDEX, SIZE, N, inputs, store, unpack
from .palette import PATH
from .parts_cache import measure
from .prior_fit import FOLDER, Pool
from .rare import features
from .transcript import FITS, check, emit, read

FILE = DIR / "features.npz"
MANIFEST = DOC / "outcomes.json"


def batch(j):
    return DIR / f"images_{j:02d}.npz"


def encode(device):
    """Keep only inexpensive measurements for repeated path model fitting."""
    net = Parts(read(PATH)["centers"]).eval().to(device)
    batches = []
    names = {}
    for j in range(GROUPS):
        rgb = unpack(batch(j))["rgb"]
        check(rgb.shape == (SIZE, 2, 112, 112, 3) and rgb.dtype == np.uint8, "RGB")
        names[str(j)] = signature(rgb)
        y = measure(net, rgb.reshape(-1, 112, 112, 3), device)
        batches.append(y.reshape(SIZE, 2, *y.shape[1:]))
        if j % 8 == 7:
            print("Measured", j + 1, flush=True)
    saved = np.concatenate(batches)
    store(FILE, dict(y=saved))
    return saved, names


def measure_outcomes(seed, frames, length):
    p = FOLDER / f"mobility_{seed}.pt"
    roles = load(p)[0].lens.roles.requires_grad_(False).eval()
    entries = torch.from_numpy(frames).flatten(0, 1)
    track = torch.cat([Pool.pack(roles, v) for v in entries.split(8192)]).reshape(N, 2, -1)
    cos, r, w = features(track[:, 0], track[:, 1])
    result = {}
    for t in HORIZONS:
        idx = torch.from_numpy(length == t)
        ok = idx & (w > 0.5)
        big = ok & (cos <= -0.5)
        result[str(t)] = dict(
            size=int(idx.sum()),
            reliable=int(ok.sum()),
            large=int(big.sum()),
            returns=int((ok & (r <= 0.5)).sum()),
            both=int((big & (r <= 0.5)).sum()),
        )
    return dict(encoder=digest(p), stats=result)


@torch.inference_mode()
def main(mode, device):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    values = inputs()
    if mode == "verify":
        doc = read(MANIFEST)
        for j in range(GROUPS):
            check(signature(unpack(batch(j))["rgb"]) == doc["rgb"][str(j)], "Changed images")
        y = unpack(FILE)["y"]
        hashes = doc["rgb"]
    else:
        y, hashes = encode(device)
    result = dict(
        draw=digest(INDEX),
        rgb=hashes,
        features=signature(y),
        source=digest("fiber/shared/parts.py"),
        fits={str(s): measure_outcomes(s, y, values["length"]) for s in FITS},
    )
    emit(MANIFEST, result, mode == "write")
    for s, v in result["fits"].items():
        print(
            s,
            [sum(c[k] for c in v["stats"].values()) for k in ("size", "reliable", "large", "both")],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("write", "rebuild", "verify"))
    cli.add_argument("--device", default="cpu")
    main(**vars(cli.parse_args()))
