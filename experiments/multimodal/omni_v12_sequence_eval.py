"""Forecast six blocks without seeing a future frame.

The selector only sees the observed history. Foils from other episodes
belong to the same data source and view, and cover the same time slice.
The v10 world and the shared patch predictors use identical commands and
their own predicted velocities after the initial observation.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_widow_eval as widow
from .omni_v12_cache import file_digest, save_json

nine = widow.nine
f = nine.f
OUT = nine.OUT.parent / "sequence_eval"
SEED = 941539
B = 8


def options(n):
    assert n >= 6
    rng = np.random.default_rng(SEED + n)
    base = np.arange(n)
    return np.stack([np.r_[i, rng.choice(base[base != i], 5, replace=False)] for i in base])


def make_actions(actions, idx):
    assert actions.ndim == 4 and actions.shape[1:3] == (10, 4)
    u = actions[idx, 4:]
    repeat = actions[idx[:, 0], 3:4].expand(-1, 6, -1, -1)
    hold = actions[idx[:, 0], 3:4, -1:].expand(-1, 6, 4, -1)
    return torch.cat((u, -u[:, :1], repeat[:, None], hold[:, None], u[:, :1].flip(2)), 1)


def step(world, model, cur, v, u, mask):
    if model is None:
        a, b = world.step_twin(cur, v, u, mask)
        return F.layer_norm(0.5 * (a + b), (256,))
    return model(cur, v, u, mask)


def prefix(world, model, initial, act, mask):
    n = len(initial)
    cur = initial[:, :4].flatten(0, 1)
    pred = step(
        world, model, cur, torch.zeros_like(cur), act[:, :4].flatten(0, 1), mask.repeat_interleave(4, 0)
    )
    return (pred.float() - initial[:, 1:].flatten(0, 1)).square().mean((-1, -2)).view(n, 4)


def rollout(world, model, initial, paths, mask):
    k = paths.size(1)
    cur = initial[:, -1].repeat_interleave(k, 0)
    v = cur - initial[:, -2].repeat_interleave(k, 0)
    mask = mask.repeat_interleave(k, 0)
    tape = []
    for u in paths.flatten(0, 1).unbind(1):
        p = step(world, model, cur, v, u, mask)
        tape.append(p)
        cur, v = p, p - cur
    return torch.stack(tape, 1).reshape(len(initial), k, 6, 256, 256).float()


def files():
    spec = f.read(nine.OUT / "plan.json")
    assert spec["code"] == file_digest(Path(nine.__file__))
    data = {s.OUT.name: s for s in (nine.held, nine.extra, nine.stamp.data)}
    groups = {}
    for s in data.values():
        path = s.OUT / "plan.json"
        assert file_digest(path) == spec["parents"][s.OUT.name] and s.input_plan() == f.read(path)["registry"]
    for group, (s, t) in spec["groups"].items():
        src = data[s]
        reg = f.read(src.OUT / "plan.json")["registry"][t]
        groups[group] = (src, t, reg)
    for t in ("primary", "wrist"):
        groups["bridge_" + t] = (None, t, None)
    return groups


def get(src, t, reg):
    if src is None:
        path = Path(f"scratch/v12_widow/{t}.npz")
        assert file_digest(path) == f.read(widow.DATA / (t + ".json"))["sha"]
        with np.load(path, allow_pickle=False) as a:
            x = a["rgb"]
            u = a["commands"]
            ids = a["episode"].tolist()
        meta = f.read(widow.OUT / (t + ".json"))
        assert meta["plan"] == file_digest(widow.OUT / "plan.json")
        past = meta["rows"]
        for i, p in enumerate(past):
            assert p["commands"] == f.sha(u[i])
    else:
        x, u = src.get_data(t, reg)
        ids = reg["ids"]
        if src == nine.stamp.data:
            past = f.read(src.OUT / (t + ".json"))["rows"]
        else:
            past = [f.read(src.OUT / t / f"case_{i:03}.json") for i in range(len(ids))]
        for i, p in enumerate(past):
            np.testing.assert_array_equal(u[i], p["actions"])
    assert len(x) == len(ids) == len(past) == len(u) and len(x) >= 6
    assert u.shape[1:3] == (10, 4) and u.shape[-1] <= 8 and np.isfinite(u).all()
    assert [p["episode"] for p in past] == ids
    return x, u, ids, [p["images"] for p in past]


def evaluate(net, ssl, heads, source):
    x, u, ids, hashes = get(*source)
    actions = torch.tensor(u, dtype=torch.float, device="cuda").clamp(-1, 1)
    d = u.shape[-1]
    actions = F.pad(actions, (0, 8 - d))
    opts = options(len(x))
    results = []
    for start in range(0, len(x), B):
        end = min(len(x), start + B)
        imgs = np.stack(
            [[cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR) for a in rgb] for rgb in x[start:end]]
        )
        assert [f.sha(v) for v in imgs] == hashes[start:end]
        n = len(imgs)
        mask = actions.new_zeros(n, 8)
        mask[:, :d] = 1

        def encode(frames):
            return (
                net.vision_disreg.encode_patches(
                    ssl.encode_rgb_world(
                        torch.from_numpy(np.ascontiguousarray(frames.reshape(-1, 224, 224, 3)))
                    )[1]
                )
                .float()
                .reshape(n, -1, 256, 256)
            )

        initial = encode(imgs[:, :5])
        menus = torch.tensor(opts[start:end], device="cuda")
        paths = make_actions(actions, menus)
        hcopy = initial.diff(dim=1).square().mean((-1, -2))
        hist = {}
        preds = {}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for key, model in heads.items():
                hist[key] = prefix(net.world, model, initial, actions[start:end], mask)
                preds[key] = rollout(net.world, model, initial, paths, mask)
        future = encode(imgs[:, 5:])
        errors = {k: (v - future[:, None]).square().mean((-2, -1)).cpu().numpy() for k, v in preds.items()}
        copy = (future - initial[:, 4:5]).square().mean((-1, -2))
        for i in range(n):
            j = start + i
            results.append(
                dict(
                    i=j,
                    id=ids[j],
                    images=hashes[j],
                    choices=opts[j].tolist(),
                    hcopy=hcopy[i].tolist(),
                    history={k: v[i].tolist() for k, v in hist.items()},
                    copy=copy[i].tolist(),
                    errors={k: v[i].tolist() for k, v in errors.items()},
                )
            )
    return results


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.20)
    f.seed(8435)
    net, ssl = nine.held.get.load()
    current, weights = nine.load()
    heads = {"v10": None, **{k: v for k, v in current.items() if k.startswith("matched_")}}
    groups = files()
    assert len(groups) == 25 and len(heads) == 4
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    book = dict(
        code=file_digest(Path(__file__)),
        nine=file_digest(nine.OUT / "plan.json"),
        bridge=file_digest(widow.OUT / "plan.json"),
        model=nine.held.get.WEIGHT,
        seed=SEED,
        batch=B,
        weights={k: v for k, v in weights.items() if k in heads},
        groups=list(groups),
        criterion="Complete 25 panels before analysis. Primary is terminal six-way action sequence identification at four blocks. Earlier and later recordings reported separately. Use identical four-transition relative error rule as nine_eval, computed on this batch. No observation after block four during prediction. The first six options are real and five distinct other episode suffixes in the same group, followed by negation, repeated previous block, held previous command and reverse block order. Report endpoint MSE against copy and v10, horizons 1, 2, 4, 6, accuracy by fit and paired recording bootstrap. New question on already seen test recordings. These comparisons are offline.",
    )
    if path.exists():
        assert f.read(path) == book
    else:
        save_json(path, book)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for group, source in groups.items():
        dest = OUT / (group + ".json")
        if dest.exists():
            assert f.read(dest)["plan"] == lock
            continue
        tic = time.monotonic()
        rows = evaluate(net, ssl, heads, source)
        save_json(dest, dict(plan=lock, group=group, rows=rows, seconds=time.monotonic() - tic))
        print(group, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
