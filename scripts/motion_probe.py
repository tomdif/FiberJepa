"""Development-only robustness checks from first and last left images."""

import argparse

import numpy as np
import torch

from fiber import droid, motion
from scripts.test_droid import clip_set, groups, metrics


def simple(x):
    # Visibility of foreground change, in image regions, as a rough independent check.
    a = x[:, 0].float() - x[:, 1].float()
    color = a - a.mean((1, 2), keepdim=True)
    d = a.abs().mean(-1)
    diff = color.abs().mean(-1)
    out = [d.mean((1, 2)), diff.mean((1, 2))]
    for threshold in [12.0, 28.0, 55.0, 90.0]:
        out.append((diff > threshold).float().mean((1, 2)))
    for res in (4, 16, 32):
        pool = torch.nn.functional.avg_pool2d(diff[:, None], res)
        out.append(pool.flatten(1).amax(1))
    return torch.stack(out, 1)


@torch.inference_mode()
def probe(seed):
    model = droid.load(f"models/droid_full_{seed}.pt", "cuda")
    gate = motion.load("models/droid_motion.pt", "cuda")
    frames, a, ids = clip_set("dev")
    info = np.load(f"results/droid/dev/raw_s{seed}.npz")
    assert np.array_equal(ids, info["ids"]) and np.array_equal(a, info["truth"])
    settings = [
        (0, 0, 1.0, 0.0),
        (1, 0, 1.0, 0.0),
        (-1, 0, 1.0, 0.0),
        (0, 1, 1.0, 0.0),
        (0, -1, 1.0, 0.0),
        (0, 0, 0.94, 0.0),
        (0, 0, 1.06, 0.0),
        (0, 0, 0.9, 15.0),
        (0, 0, 1.0, -12.0),
    ]
    chunks = []
    for batch in torch.as_tensor(frames).split(128):
        z = batch.cuda()
        pred = []
        reverse = []
        x = simple(z)
        for dy, dx, k, c in settings:
            v = torch.roll(z, (dy, dx), (2, 3))
            if dy:
                v[:, :, 0 if dy > 0 else -1, :, :] = v[:, :, 1 if dy > 0 else -2, :, :]
            if dx:
                v[:, :, :, 0 if dx > 0 else -1, :] = v[:, :, :, 1 if dx > 0 else -2, :]
            if k != 1.0 or c:
                v = (v.float() * k + c).clamp(0, 255)
            pred.append(model.plan(v))
            reverse.append(-model.plan(v.flip(1)).flip(1))
        g = torch.stack([gate(z.flip(ax)) for ax in [[], [2], [3], [2, 3], [1, 2, 3]]], 1)
        chunks.append(
            [t.cpu().numpy() for t in [x, torch.stack(pred, 1), torch.stack(reverse, 1), g]]
        )
    stats, pr, rev, gv = [np.concatenate(parts) for parts in zip(*chunks)]
    assert np.allclose(pr[:, 0], info["planned"], atol=1.0e-5)
    nearest = np.where(info["floor"] < 0.005)[0]
    for i in nearest:
        print(
            "stationary",
            ids[i, 0],
            stats[i].round(4),
            gv[i, :, 1].round(1),
            "variation",
            np.linalg.norm(pr[i, :, :, :3].sum(1).std(0)).round(4),
            flush=True,
        )
    print("q5 q25 med", np.percentile(stats, [5, 25, 50], axis=0).round(4))
    np.savez_compressed(
        f"results/droid/dev/inspect_s{seed}.npz", stats=stats, pred=pr, rev=rev, logits=gv, ids=ids
    )
    for mode in ["raw", "avg"]:
        g = pr[:, 0] if mode == "raw" else pr.mean(1)
        r = rev[:, 0] if mode == "raw" else rev.mean(1)
        for blend in [0.0, 0.25, 0.5]:
            y = g * (1.0 - blend) + r * blend
            m = metrics(y, a)
            q = groups(m, ids)
            print(
                mode,
                blend,
                {
                    k: [round(row[j], 4) for j in ("skill", "median", "normalized", "end_l1")]
                    for k, row in q.items()
                },
                flush=True,
            )


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    probe(p.parse_args().seed)
