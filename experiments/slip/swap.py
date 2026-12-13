"""Does reuse of past visual motion transfer grip across paths and starts?"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.tempo.tournament import LANES, REPEATS
from experiments.transfer.records import read, require, sha

from .collect import FRICTION
from .data import HELD, ROOT, TEACHER, read_groups, sequence, teacher
from .fit import restore
from .model import advance, innovation, normalize, proposal
from .probe import residual

TICK = 12
HORIZONS = (1, 9)
FITS = (0, 42, 3072)
MODES = ("visual", "pressure", "shear", "motion", "label")
OUT = Path("results/slip/swap")
DOC = Path("benchmarks/slip/swap")
G = len(FRICTION)
SLICE = G * LANES * REPEATS


def input_files():
    for seed in FITS:
        root = Path("models/slip") if seed == 0 else Path("models/slip-repeats")
        for tag in MODES:
            yield tag, seed, root / f"{tag}_{seed}.pt"


def load_models(device):
    hashes = {}
    for group in ("slip-fits", "slip-repeats", "tempo-models"):
        records = read(Path(f"benchmarks/artifacts/{group}.json"))["files"]
        hashes.update({k: v["sha256"] for k, v in records.items()})
    require(sha(TEACHER) == hashes[str(TEACHER)], "Tempo model")
    nets = {}
    for k, s, p in input_files():
        require(sha(p) == hashes[str(p)], "Grip fit")
        nets[k, s] = restore(p, device, k)
    return nets


def encode(net, state, action, base):
    """Use only the first twelve transitions. Never pass measured impulses."""
    require(state.size(1) == TICK + 1 and action.size(1) == TICK, "Calibration length")
    before = state[:, :-1]
    f, frame, _, y, _ = proposal(base, before, action)
    discrepancy, w = innovation(before, y, state[:, 1:], frame)
    inc, _ = net.memory(f, discrepancy, w)
    return normalize(inc.cumsum(-2)[:, -1])


def alternatives(z):
    """Sixteen memories per forecast, with every donor used once per permutation."""
    v = z.reshape(-1, G, LANES, REPEATS, z.size(-1))
    paths = v.roll(REPEATS // 2, 3)
    starts = v.roll(LANES // 2, 2)
    bank = [view.roll(i, 1) for view in (v, paths, starts) for i in range(G)]
    return torch.stack([*bank, torch.zeros_like(v)], -2).reshape(len(z), 3 * G + 1, -1)


def errors(base, model, origin, controls, observations, memory):
    """Hold current measured state and next nine commands fixed across donors."""
    require(
        controls.size(1) == max(HORIZONS) and observations.size(1) == len(HORIZONS),
        "Forecast horizons",
    )
    ds = []
    for part in memory.split(4, dim=1):
        n, m, w = part.shape
        h = part.reshape(n * m, w)
        q = origin.repeat_interleave(m, 0)
        errs = []
        for i, u in enumerate(controls.unbind(1), 1):
            q, _, _ = advance(model, base, q, u.repeat_interleave(m, 0), h)
            if i in HORIZONS:
                measured = observations[:, HORIZONS.index(i)]
                r = residual(q, measured.repeat_interleave(m, 0))[:, 0]
                errs.append(r.view(n, m))
        ds.append(torch.stack(errs, -1))
    return torch.cat(ds, 1)


def validate(state, action):
    def split(x):
        return x.reshape(-1, G, LANES, REPEATS, *x.shape[1:])

    a = split(action)
    state0 = split(state[:, 0])
    require(torch.equal(a, a[:, :1].expand_as(a)), "Commands differ across grips")
    require(torch.equal(state0, state0[:, :1, :, :1].expand_as(state0)), "Unmatched starts")
    require(
        (state0[..., 0:6] != state0.roll(LANES // 2, 2)[..., 0:6]).any(-1).all(),
        "Donor repeats original start",
    )
    diff = a[:, :, :, :, :TICK]
    return int((diff == diff.roll(REPEATS // 2, 3)).all(-1).all(-1).sum())


@torch.no_grad()
def run(device, root, out, preview=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    base = teacher(device)
    models = load_models(device)
    groups = HELD[:1] if preview else HELD
    if preview:
        models = {("visual", 0): models["visual", 0]}
        require(out != OUT, "Preview path")
    out.mkdir(exist_ok=True, parents=True)
    tick = time.monotonic()
    seen = 0
    duplicates = []
    for batch in read_groups(groups, root):
        state, action, _, _ = sequence(*batch, device)
        n = len(state) // SLICE
        duplicates.append(validate(state, action))
        obs = state[:, [TICK + t for t in HORIZONS]]
        args = (state[:, TICK], action[:, TICK : TICK + max(HORIZONS)], obs)
        bundle = {}
        for (k, s), net in models.items():
            z = encode(net, state[:, : TICK + 1], action[:, :TICK], base)
            swap = alternatives(z)
            require(torch.equal(z, swap[:, 0]) and torch.isfinite(swap).all(), "Memory")
            result = errors(base, net, *args, swap)
            bundle[f"{k}_{s}"] = (
                result.view(n, G, LANES, REPEATS, 3 * G + 1, len(HORIZONS)).cpu().numpy()
            )
        require(all(np.isfinite(v).all() and v.min() >= 0 for v in bundle.values()), "Finite error")
        file = out / f"groups{seen:02d}.npz"
        with file.open("xb") as f:
            np.savez_compressed(f, **bundle, duplicates=np.array(duplicates[-1]))
        seen += n
        print("Complete", seen, "groups", round(time.monotonic() - tick, 1), "seconds", flush=True)
    require(seen == len(groups), "Group count")
    print("Same action prefixes with alternate plan", sum(duplicates))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--preview", action="store_true")
    run(**vars(p.parse_args()))
