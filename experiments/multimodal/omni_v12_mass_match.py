"""Reconstruct spatial endpoint errors for the 16-command action test.

Reuse the exact histories, random draws, encodings and forecasts. Save the
unweighted errors at every patch before applying the frozen motion masks.
"""

import base64
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_mass_wide as prior
from . import omni_v12_sequence_eval as ref
from .omni_v12_cache import file_digest, save_json

nine, f = ref.nine, ref.f
OUT = ref.OUT.parent / "mass_match"
B = ref.B


def evaluate(net, ssl, heads, source):
    x, u, ids, hashes = ref.get(*source)
    actions = torch.tensor(u, dtype=torch.float, device="cuda").clamp(-1, 1)
    d = u.shape[-1]
    actions = F.pad(actions, (0, 8 - d))
    opts = ref.options(len(x))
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
        paths = ref.make_actions(actions, menus)
        hcopy = initial.diff(dim=1).square().mean((-1, -2))
        hist = {}
        preds = {}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for key, model in heads.items():
                hist[key] = ref.prefix(net.world, model, initial, actions[start:end], mask)
                preds[key] = ref.rollout(net.world, model, initial, paths, mask)
        future = encode(imgs[:, 5:])
        err = torch.stack([(p[:, :6, 3] - future[:, None, 3]).square().mean(-1) for p in preds.values()], 1)
        assert torch.isfinite(err).all() and err.shape == (n, 4, 6, 256)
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
                    patch=base64.b64encode(err[i].cpu().numpy().astype("<f4").tobytes()).decode("ascii"),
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
    groups = ref.files()
    assert len(groups) == 25 and len(heads) == 4
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    book = dict(
        code=file_digest(Path(__file__)),
        nine=file_digest(nine.OUT / "plan.json"),
        prior=file_digest(prior.OUT / "plan.json"),
        sequence=file_digest(ref.OUT / "plan.json"),
        reader=file_digest(Path(ref.__file__)),
        model=nine.held.get.WEIGHT,
        seed=ref.SEED,
        batch=B,
        weights={k: v for k, v in weights.items() if k in heads},
        groups=list(groups),
        models=list(heads),
        criterion="Same endpoint forecasts and switch as before using only history through command zero. Estimate patch noise from the frozen Carry forecast with eight-command history. Primary test divides squared error by one plus 256 times spatial probability. Compare with the original uniform weighting, opposite multiplication, simple prior division and shifted probability division. Primary score is six-way identification at command 16 with shared tie credit. Pair fits and camera views. Use archived controls to check repeated outputs, note any changes. Test all 25 before scoring. No controller change.",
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
