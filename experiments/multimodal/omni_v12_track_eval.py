"""Paired endpoint and action tests for short unrolled training.

Use the same clips, controls and distractor episodes as the previous test.
Use the original within-clip menus separately to check one-step retention.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_sequence_eval as reference
from . import omni_v12_track_fit as training
from .omni_v12_cache import file_digest, save_json

f = reference.f
nine = reference.nine
policy = training.policy
held = nine.held
OUT = training.OUT.parent / "track_eval"
B = reference.B
SEED = reference.SEED
files = reference.files
get = reference.get
options = reference.options
make_actions = reference.make_actions
prefix = reference.prefix
rollout = reference.rollout


def load():
    fit = training.OUT / "plan.json"
    spec = f.read(fit)
    assert (
        spec["code"] == file_digest(Path(training.__file__))
        and spec["model"] == held.get.WEIGHT
        and spec["policy"] == file_digest(Path(policy.__file__))
    )
    models = {}
    weights = {}
    for kind in spec["kinds"]:
        for s in spec["seeds"]:
            ck = training.OUT / kind / f"seed_{s}.pt"
            info = f.read(ck.with_suffix(".json"))
            assert info["plan"] == file_digest(fit) and info["sha"] == file_digest(ck)
            state = torch.load(ck, map_location="cpu", weights_only=True)
            assert state["plan"] == info["plan"] and state["seed"] == s and state["kind"] == kind
            name = f"{kind}_{s}"
            model = policy.Dynamics()
            model.load_state_dict(state["state"])
            models[name] = model.cuda().eval().requires_grad_(False)
            weights[name] = info["sha"]
    return models, weights


def orders(src, t, reg):
    if src is None:
        rows = f.read(reference.widow.OUT / (t + ".json"))["rows"]
    elif src == nine.stamp.data:
        rows = f.read(src.OUT / (t + ".json"))["rows"]
    else:
        rows = [f.read(src.OUT / t / f"case_{i:03}.json") for i in range(len(reg["ids"]))]
    return [p["order"] for p in rows]


def evaluate(net, ssl, heads, source):
    x, u, ids, hashes = get(*source)
    actions = torch.tensor(u, dtype=torch.float, device="cuda").clamp(-1, 1)
    d = u.shape[-1]
    actions = F.pad(actions, (0, 8 - d))
    opts = options(len(x))
    menus_one = orders(*source)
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
            rgb = torch.from_numpy(imgs[i])
            cmd = actions[j, :, :, :d].contiguous()
            first = net.vision_disreg.encode_patches(ssl.encode_rgb_world(rgb[:5])[1]).float()
            h1 = nine.stamp.history(heads, first, cmd[:4])
            grid = net.vision_disreg.encode_patches(ssl.encode_rgb_world(rgb)[1]).float()
            order = torch.tensor(menus_one[j], device=grid.device)
            pred = nine.prior.forecast(heads, grid[4:10], grid[4:10] - grid[3:9], cmd[4:], order)
            one = {k: (v[0] - grid[5:, None]).square().mean((-2, -1)).tolist() for k, v in pred.items()}
            results.append(
                dict(
                    one=one,
                    h1=h1,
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
    heads, weights = load()
    groups = files()
    assert len(groups) == 25 and len(heads) == 6
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    previous = reference.OUT / "plan.json"
    assert f.read(previous)["code"] == file_digest(Path(reference.__file__))
    book = dict(
        code=file_digest(Path(__file__)),
        reference=file_digest(previous),
        training=file_digest(training.OUT / "plan.json"),
        model=nine.held.get.WEIGHT,
        seed=SEED,
        batch=B,
        weights=weights,
        groups=list(groups),
        criterion="Primary is unroll plus strict switch compared to initial matched model with same strict switch at four blocks. Switch if four observed wins over v10 and v10 is worse overall than copy. Also report v10, observed training, three wins and one-step retention on the original within-episode menus. All 25 groups before comparisons. Frozen shared estimates across all panels.",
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
