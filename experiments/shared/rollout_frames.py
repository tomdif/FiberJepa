"""Recover all intermediate RGB observations for the existing 25-step training inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.shared.interface import images
from fiber.shared.parts import Parts

from .data import digest, pad, signature
from .loop_features import MANIFEST, batch
from .loop_sources import GROUPS, INDEX, SEED, SIZE, STARTS, TASK, inputs, store, unpack
from .palette import PATH
from .parts_cache import measure
from .transcript import DOCS, check, emit, read
from .transfer import pool, setup

DIR = Path("scratch/rollout")
OUT = DIR / "windows.npz"
HOME = DOCS / "rollout"
LEDGER = HOME / "frames.json"
COUNT = 33218
SPAN = 25


def group(j):
    return DIR / f"sequence_{j:02d}.npz"


def ids(data, j):
    rows = j * SIZE + np.flatnonzero(data["length"][j * SIZE : (j + 1) * SIZE] == SPAN)
    check(len(rows) > 0, "Empty draw")
    return rows


def check_inputs():
    data = inputs()
    manifest = read(MANIFEST)
    check(
        digest(INDEX) == manifest["draw"] and int((data["length"] == SPAN).sum()) == COUNT,
        "Training sources",
    )
    return data, manifest


def original(j, index, manifest):
    rgb = unpack(batch(j))["rgb"]
    check(signature(rgb) == manifest["rgb"][str(j)], "Endpoints")
    return rgb[index - j * SIZE]


def render(groups, smoke):
    setup()
    data, manifest = check_inputs()
    resets = unpack(STARTS)
    check({k: signature(v) for k, v in resets.items()} == read(INDEX)["resets"], "Reset identity")
    with pool(TASK, 1) as envs:
        env = envs[0]
        for j in groups:
            ix = ids(data, j)
            if smoke:
                ix = ix[:4]
            target = original(j, ix, manifest)
            rgb = np.empty((len(ix), SPAN + 1, 112, 112, 3), np.uint8)
            for local, i in enumerate(ix):
                x = resets["pose"][data["ids"][i]]
                env.reset(seed=SEED + int(i), options=dict(state=x.copy(), goal_state=x.copy()))
                frames = [env.render().copy()]
                for cmd in data["commands"][i, :SPAN]:
                    _, _, _, stop, _ = env.step(cmd.astype(np.float64))
                    check(not stop, "Truncated")
                    frames.append(env.render().copy())
                rgb[local] = images(np.stack(frames))
                check(np.array_equal(rgb[local, [0, -1]], target[local]), "Replayed endpoints")
            if not smoke:
                store(group(j), dict(index=ix, rgb=rgb))
            print(j, len(ix), signature(rgb), flush=True)


@torch.inference_mode()
def encode(device, write):
    setup()
    data, manifest = check_inputs()
    net = Parts(read(PATH)["centers"]).to(device).eval()
    hashes = {}
    parts = []
    for j in range(GROUPS):
        ix = ids(data, j)
        sample = unpack(group(j))
        rgb = sample["rgb"]
        check(np.array_equal(ix, sample["index"]), "Indices")
        check(rgb.shape == (len(ix), 26, 112, 112, 3) and rgb.dtype == np.uint8, "RGB shape")
        check(np.array_equal(rgb[:, [0, -1]], original(j, ix, manifest)), "Endpoints")
        y = measure(net, rgb.reshape(-1, 112, 112, 3), device)
        parts.append(y.reshape(len(ix), 26, *y.shape[1:]))
        hashes[str(j)] = dict(rows=len(ix), indices=signature(ix), rgb=signature(rgb))
        if j % 8 == 7:
            print(j + 1, "batches complete", flush=True)
    ix = np.flatnonzero(data["length"] == SPAN)
    output = dict(y=np.concatenate(parts), index=ix, commands=pad(data["commands"][ix, :SPAN]))
    store(OUT, output)
    record = dict(
        feature_source=digest("fiber/shared/parts.py"),
        code=digest(__file__),
        original=digest(MANIFEST),
        groups=hashes,
        arrays={k: signature(v) for k, v in output.items()},
        frames=COUNT * 26,
        commands=COUNT * SPAN,
        torch=str(torch.__version__),
        device=device,
    )
    emit(LEDGER, record, write)


def windows():
    doc = read(LEDGER)
    data = unpack(OUT)
    check(doc["code"] == digest(__file__) and doc["original"] == digest(MANIFEST), "Replay program")
    check(doc["feature_source"] == digest("fiber/shared/parts.py"), "Measurements")
    check(doc["arrays"] == {k: signature(v) for k, v in data.items()}, "Training features")
    check(
        data["y"].shape[:2] == (COUNT, SPAN + 1) and data["commands"].shape == (COUNT, SPAN, 5),
        "Counts",
    )
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("render", "smoke", "encode", "verify"))
    p.add_argument("--groups", type=int, nargs="+", choices=range(GROUPS), default=range(GROUPS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.mode in ("smoke", "render"):
        render(args.groups, args.mode == "smoke")
    elif args.mode == "encode":
        encode(args.device, args.write)
    else:
        print("Training observations verified", len(windows()["index"]))
