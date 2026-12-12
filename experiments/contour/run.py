"""Register, run and exactly replay the contact-frame transfer comparison."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from experiments.replication.design import COUNT, GROUPS
from experiments.replication.run import Inputs, score
from experiments.replication.run import verify as verify_parent
from experiments.transfer.design import SEEDS, Body, Camera
from experiments.transfer.planners import Controller
from experiments.transfer.records import read, require, sha, write
from experiments.transfer.run import now, replay, runtime, simulate
from experiments.transfer.scene import Renderer, Simulator
from fiber.contour.controller import ContourPolicy, checkpoint_model

from .design import ARMS, LOCK, PANELS, PARENT, PLAY, TRACES, index, key, load, weights


def verify():
    parent = read(PARENT)
    parent.pop("utc")
    require(parent == verify_parent(), "Changed replication code, simulator or checkpoints")
    require(cv2.__version__ == "4.12.0", "OpenCV version")
    data = {v: sha(f"data/contour/{v}/play.json") for v in ("varied", "fixed")}
    data[""] = "8d3a37dad7a5"
    models = {}
    kernels = {}
    for family, source in PLAY.items():
        for seed in SEEDS:
            path = weights(family, seed)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            metadata = dict(
                seed=seed,
                steps=20000,
                step=19999,
                size=1536,
                lr=0.0018,
                config=dict(width=160, latent=32),
                match=family != "unmatched",
                mixed=source,
                data=data[source],
            )
            require(all(payload[k] == v for k, v in metadata.items()), str(path))
            model = checkpoint_model(path, "cpu")
            require(all(torch.isfinite(v).all() for v in model.state_dict().values()), str(path))
            require(
                torch.equal(kernels.setdefault(source, model.kernel), model.kernel),
                "Unpaired action response",
            )
            models[str(path)] = dict(sha256=sha(path), **metadata)
    require(not torch.equal(kernels["varied"], kernels[""]), "Use independent play for Contour")
    return dict(**index(), training=data, models=models)


def register():
    require(not TRACES.exists() and not LOCK.exists(), "Already registered or scored")
    for panel in PANELS:
        load(panel)
    from .play import PLAY_SEED, calibrate, pool

    # Check every training file and reproduce both command calibrations.
    for name in ("varied", "fixed"):
        meta = read(f"data/contour/{name}/play.json")
        require(
            meta["draw"] == PLAY_SEED and meta["phase_lock"] and meta["fixed"] == (name == "fixed"),
            "Play configuration",
        )
        z, a, *_ = pool("cpu", name)
        response = calibrate(z, a)
        family = "contour" if name == "varied" else name
        kernel = checkpoint_model(weights(family, SEEDS[0]), "cpu").kernel
        require(np.array_equal(kernel[:3].numpy(), response), "Different action calibration")
    write(LOCK, dict(utc=now(), **verify()))
    print("Registered", sha(LOCK), flush=True)


def controller(arm, seed, device):
    family, method, fast = ARMS[arm]
    path = weights(family, seed)
    if arm == "legacy":
        return Controller(COUNT, device, path, method)
    return ContourPolicy(COUNT, device, path, method=method, fast=fast, rectify=False)


def episode(policy, sim, eye, tasks, rng):
    adapted = Inputs(policy, "rectified", rng)
    raw, record = simulate(sim, eye, adapted, tasks)
    processed = adapted.collect(record)
    if isinstance(policy, ContourPolicy):
        record["geometry"] = policy.geometry.cpu().numpy()
    replay(sim, tasks, record)
    return raw, processed, record


def check(shared, j, row, record):
    initial = (row["raw"], row["processed"])
    require(shared.setdefault(("inputs", j), initial) == initial, "Images or RNG differ")
    mode = "new" if "geometry" in record else "old"
    for k, data in (("goal", record["goal"]), ("start", record["observation"][:, 0])):
        require(
            np.array_equal(shared.setdefault((k, mode, j), data.copy()), data), "Different pose"
        )
    if mode == "new":
        geo = record["geometry"]
        require(np.array_equal(shared.setdefault(("geometry", j), geo), geo), "Different shape fit")


def verified(folder, tasks, body, registry):
    row = read(folder / "receipt.json")
    file = folder / "trajectory.npz"
    require(row["registry"] == registry and folder.name == row["key"], "Different study or run")
    require(row["replay"] is True and sha(file) == row["trajectory"], "Changed trace")
    with np.load(file, allow_pickle=False) as data:
        record = dict(data)
    require(score(tasks, body, record) == row["outcome"], "Changed outcome")
    return row, record


@torch.no_grad()
def study(root, command, device, panels):
    frozen = read(LOCK)
    frozen.pop("utc")
    require(verify() == frozen, "Changes since registration")
    registry = sha(LOCK)
    start = time.monotonic()
    if command == "run":
        root.mkdir(parents=True, exist_ok=True)
    for panel in panels:
        settings, cases = load(panel)
        shared = {}
        for seed in SEEDS:
            for arm in PANELS[panel]:
                policy = None
                for j, (s, tasks) in enumerate(zip(settings, cases, strict=True)):
                    body = Body(**s["body"])
                    tag = key(panel, j, arm, seed)
                    folder = root / tag
                    if folder.exists() or command == "replay":
                        row, record = verified(folder, tasks, body, registry)
                        check(shared, j, row, record)
                        if command == "replay":
                            replay(Simulator(body, COUNT, device), tasks, record)
                            print("Replayed", tag, flush=True)
                        continue
                    if policy is None:
                        policy = controller(arm, seed, device)
                    sim = Simulator(body, COUNT, device)
                    eye = Renderer(body, Camera(**s["camera"]), device)
                    begin = now()
                    raw, processed, record = episode(policy, sim, eye, tasks, s["rng"])
                    with TemporaryDirectory(dir=root) as tmp:
                        staging = Path(tmp)
                        file = staging / "trajectory.npz"
                        np.savez_compressed(file, **record)
                        row = dict(
                            key=tag,
                            registry=registry,
                            trajectory=sha(file),
                            begin=begin,
                            finish=now(),
                            raw=raw,
                            processed=processed,
                            replay=True,
                            runtime=dict(**runtime(), opencv=cv2.__version__),
                            outcome=score(tasks, body, record),
                        )
                        check(shared, j, row, record)
                        write(staging / "receipt.json", row)
                        os.rename(staging, folder)
                    print(
                        "Recorded and replayed", tag, round(time.monotonic() - start, 2), flush=True
                    )
                del policy
                torch.cuda.empty_cache()
        require(len(shared) == 6 * GROUPS, "Incomplete panel")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["lock", "run", "replay"])
    parser.add_argument("--root", type=Path, default=TRACES)
    parser.add_argument("--panels", choices=PANELS, nargs="+", default=list(PANELS))
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Keep assertions enabled")
    torch.set_num_threads(2)
    if args.command == "lock":
        register()
    else:
        study(args.root, args.command, torch.device("cuda"), args.panels)
