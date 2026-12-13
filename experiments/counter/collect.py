"""Replay practice with eight sectors of contact. No model training or scoring."""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from experiments.slip.collect import FRICTION, GROUPS, ROOT
from experiments.slip.meter import SOURCE
from experiments.tempo.tournament import BATCH, FOLDER, STEPS, scene
from experiments.transfer.records import read, require, sha, write

from .meter import CHANNELS, SECTORS, meter, observe

DEST = Path("data/sector")


@torch.no_grad()
def gather(kernel, source, j, grips=FRICTION):
    from experiments.transfer.scene import Simulator

    body, _, cases, _ = scene(j)
    sim = Simulator(body, BATCH, "cuda")
    cases = cases.repeat(BATCH // len(cases), 0)
    commands = torch.from_numpy(source["action"]).to("cuda").transpose(0, 1).contiguous()
    rows = []
    for mu in grips:
        sim.mu = mu
        state = sim.scene(cases[:, 0])
        for u in commands:
            state, forces, diff = observe(kernel, sim, state, u)
            rows.append((sim.center_pose(state[2]), state[0], forces, diff))
    pose, finger, impulse, drift = [torch.stack(x) for x in zip(*rows, strict=True)]

    def sequence(a):
        return a.view(len(grips), STEPS, BATCH, -1).transpose(1, 2).cpu().numpy()

    forces = sequence(impulse)
    return dict(
        start=cases[:, 0].astype(np.float32),
        goal=cases[:, 1].astype(np.float32),
        pose=sequence(pose),
        finger=sequence(finger),
        impulse=forces[..., :4],
        field=forces[..., 4:].reshape(*forces.shape[:3], SECTORS, len(CHANNELS)),
        drift=drift.amax(0).cpu().numpy(),
    )


def verify(data, control, grips=FRICTION):
    k = (len(grips), BATCH, STEPS)
    for name, dims in dict(
        pose=(*k, 3),
        finger=(*k, 2),
        impulse=(*k, 4),
        drift=(3,),
        field=(*k, SECTORS, 4),
        start=(BATCH, 5),
        goal=(BATCH, 5),
    ).items():
        a = data[name]
        require(a.shape == dims and np.isfinite(a).all(), name)
    require((data["drift"] == 0).all(), "Solver divergence")
    require(np.array_equal(data["impulse"], control), "Different replay")
    v = data["field"].astype(np.float64)
    n, t, a, m = np.moveaxis(v, -1, 0)
    require((n >= 0).all(), "Normal")
    require((np.abs(t) <= a + 1e-5 * (1 + a)).all(), "Signed shear")
    require((a <= np.asarray(grips)[:, None, None, None] * n + 1e-5 * (1 + n)).all(), "Shear bound")
    require((m[n == 0] == 0).all(), "Moment without force")
    err = np.abs(v.sum(-2)[..., :3] - control[..., :3])
    require((err <= 1e-5 * (1 + control[..., 0:1])).all(), "Bins disagree with total")


def practice(destination=DEST, limit=len(GROUPS), verify_only=False):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    destination.mkdir(parents=True, exist_ok=True)
    practice = read(FOLDER / "practice.json")
    ref = {v["id"]: v["sha256"] for v in read(ROOT / "index.json")}
    record = dict(
        generator=sha(__file__),
        adapter=sha(Path(__file__).with_name("meter.py")),
        simulator=SOURCE,
        channels=list(CHANNELS),
        sectors=SECTORS,
        mu=list(FRICTION),
        practice=sha(FOLDER / "practice.json"),
        control=sha(ROOT / "index.json"),
        ids=list(GROUPS),
    )
    manifest = destination / "settings.json"
    if not manifest.exists():
        require(not verify_only and not any(destination.iterdir()), "Expected empty folder")
        write(manifest, record)
    require(record == read(manifest), "Changed settings")
    index = []
    start = time.monotonic()
    with nullcontext() if verify_only else meter() as kernel:
        for i, j in enumerate(GROUPS[:limit]):
            name = f"set{j:04d}.npz"
            path = destination / name
            require(sha(FOLDER / name) == practice[j]["digest"], "Practice digest")
            require(sha(ROOT / name) == ref[j], "Control digest")
            with np.load(ROOT / name, allow_pickle=False) as pack:
                control = pack["impulse"]
            if not path.exists():
                require(not verify_only, "Missing group")
                with np.load(FOLDER / name, allow_pickle=False) as pack:
                    data = gather(kernel, pack, j)
                verify(data, control)
                tmp = path.with_suffix(".part")
                with tmp.open("xb") as f:
                    np.savez_compressed(f, **data)
                tmp.replace(path)
            with np.load(path, allow_pickle=False) as pack:
                verify(dict(pack), control)
            index.append(dict(id=j, sha256=sha(path)))
            if i < 3 or (i + 1) % 20 == 0:
                print(i + 1, j, round(time.monotonic() - start, 2), flush=True)
    if limit == len(GROUPS):
        target = destination / "index.json"
        if not target.exists():
            require(not verify_only, "Missing index")
            write(target, index)
        require(read(target) == index, "Replay changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination", type=Path, default=DEST)
    cli.add_argument(
        "--limit", type=int, choices=range(1, len(GROUPS) + 1), default=len(GROUPS), metavar="N"
    )
    cli.add_argument("--verify-only", action="store_true")
    practice(**vars(cli.parse_args()))
