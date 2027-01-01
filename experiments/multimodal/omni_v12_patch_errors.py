"""Separate error of each patch under all original action alternatives.

The controller does not have access to the held-out action assignments.
Each of four history views scores the four commands seen in history. Then
six options are scored in each of six queries in their original order.
Query forecasts see only the input observation and one command at a time.
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_ordinal_plan as method
from . import omni_v12_outcomes as held
from .omni_v12_cache import file_digest, save_json

OUT = held.OUT.parent / "patch_errors"
f = held.f


from torch.nn import functional as F

CACHE = Path("scratch/v12_patch_errors")


def estimate(net, current, u):
    n = len(u)
    d = u.size(-1)
    mask = current.new_zeros((n, 8))
    mask[:, :d] = 1
    start = current.expand(n, -1, -1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        a, b = net.world.step_twin(start, torch.zeros_like(start), F.pad(u, (0, 8 - d)), mask)
    return F.layer_norm(0.5 * (a.float() + b.float()), (start.shape[-1],))


def errors(net, z, cmd, models, order):
    u = torch.as_tensor(cmd, device=z.device).float().clamp(-1.0, 1.0)
    first = []
    for j in range(4):
        prediction = estimate(net, z[j : j + 1], u[:4])
        first.append((prediction - z[j + 1]).square().mean(-1))
    earlier = torch.stack(first)
    query = []
    for j, idx in enumerate(order):
        prediction = estimate(net, z[j + 4 : j + 5], u[4:][idx])
        query.append((prediction - z[j + 5]).square().mean(-1))
    maps = torch.stack([model(z[5:]) for model in models.values()])
    return earlier, torch.stack(query), maps, (z[1:5] - z[:4]).square().mean(-1)


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.15)
    f.seed(8435)
    net, ssl = held.get.load()
    models, hashes = method.load()
    parent = held.OUT / "plan.json"
    prior = f.read(parent)
    assert prior["model"] == held.get.WEIGHT and prior["code"] == file_digest(Path(held.__file__))
    registry = held.input_plan()
    assert registry == prior["registry"]
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    plan = dict(
        model=prior["model"],
        parent=file_digest(parent),
        code=file_digest(Path(__file__)),
        procedure=file_digest(Path(method.__file__)),
        weights=hashes,
        training=file_digest(method.training.OUT / "plan.json"),
        kinds=method.KINDS,
        criterion="Same recorded images, actions, orders and predictor across all conditions. Measure six-way retrieval using original, goal-only temporal order weights, shifted weights, empirical patchwise action advantage measured on the four observed transitions and inverse previous error variance. Uniform weights are the primary reference. Each test query independent. Use ties as fractional credit. Require improvements without losses. Development only. No queries for fitting or parameter selection.",
    )
    if path.exists():
        assert f.read(path) == plan
    else:
        save_json(path, plan)
    lock = file_digest(path)
    for t, reg in registry.items():
        dest = OUT / (t + ".json")
        bundle = CACHE / (t + ".npz")
        if dest.exists():
            assert file_digest(bundle) == f.read(dest)["sha"]
            assert f.read(dest)["plan"] == lock
            continue
        x, u = held.get_data(t, reg)
        rows = []
        values = []
        for i, rgb in enumerate(x):
            src = held.OUT / t / f"case_{i:03}.json"
            prev = f.read(src)
            images = np.stack([cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR) for a in rgb])
            assert prev["images"] == f.sha(images) and prev["plan"] == plan["parent"] and prev["i"] == i
            np.testing.assert_array_equal(u[i], prev["actions"])
            z = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(images))[1]).float()
            first, query, maps, copy = errors(net, z, u[i], models, prev["order"])
            assert (first.shape, query.shape, maps.shape, copy.shape) == (
                (4, 4, 256),
                (6, 6, 256),
                (3, 6, 256),
                (4, 256),
            )
            values.append([v.cpu().numpy() for v in [first, query, maps, copy]])
            rows.append(dict(i=i, episode=prev["episode"], original=file_digest(src)))
        assert not bundle.exists()
        tmp = bundle.with_suffix(".part.npz")
        np.savez(
            tmp,
            **{
                k: np.stack(v)
                for k, v in zip(["earlier", "query", "weights", "copy"], zip(*values), strict=True)
            },
        )
        tmp.rename(bundle)
        save_json(dest, dict(plan=lock, source=t, rows=rows, sha=file_digest(bundle)))
        print(t, len(rows), flush=True)


if __name__ == "__main__":
    run()
