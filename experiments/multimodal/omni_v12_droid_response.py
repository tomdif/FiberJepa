"""Try an earlier, disjoint movement as a coordinate reference for DROID.
The camera may see the robot from an unfamiliar direction. Use four earlier
frames and measured displacements as support. These observations are additional
inputs compared with the published two-view test. No model updates.
"""

from pathlib import Path

import numpy as np
import torch

from .omni_v12_droid_arc import SEEDS, Arc, dataset_index, diff, path, read_video
from .omni_v12_droid_contest import RESULT as ORIGINAL
from .omni_v12_droid_grasp_cache import split_sites
from .omni_v12_droid_path_cache import OUT, SHARDS, digest, load, save
from .omni_v12_droid_stationary import RESULT, Anchored

HOLD = [10, 17, 25, 28, 36]
SITES = [1, 4, 7, 8, 10]
ROOT = OUT / "response"
METHODS = {"flow": (RESULT, Anchored), "pin": (RESULT, Anchored), "inverse": (ORIGINAL, Arc)}


def query(sid, k):
    assert k > 72
    j = 36 + int(sid[16:24], 16) % (k - 72)
    return [0, 8, 16, 24, j, j + 36]


def manifest():
    split, _ = split_sites()
    train = {split[sid] for _, role, sid, _, _ in dataset_index(SHARDS) if role == "train"}
    assert not train.intersection(SITES)
    dataset_index(SHARDS + HOLD)
    rows = []
    for nr, role, sid, cam, k in dataset_index(HOLD):
        if not cam and split[sid] in SITES and k > 72:
            rows.append(dict(shard=nr, group=role, id=sid, site=split[sid], k=k, indices=query(sid, k)))
    assert len({r["id"] for r in rows}) == len(rows) and {r["site"] for r in rows} == set(SITES)
    plan = dict(
        source=digest(Path(__file__)),
        cache={str(i): digest(OUT / f"cache_{i:02}.json") for i in HOLD},
        rows=rows,
        sites=SITES,
        train=sorted(train),
        seeds=SEEDS,
        methods={m: digest(f / "plan.json") for m, (f, _) in METHODS.items()},
        primary="Polar rotation from six prefix pairs on flow, against unchanged trajectories. Mean Frechet distance in mm on all episodes, each site equally weighted. No threshold for motion. Secondary tests include inverse and pin, pooled linear change, latent regression, wrong recording and reversed correspondence.",
        ridge=0.04,
        latent=0.5,
        comment="Same labs and recordings as earlier experiments. Hash-selected later windows with 12 or more samples of separation. Support uses camera images and recorded XYZ. Offline probe of calibration, no physical trials.",
    )
    lock = ROOT / "plan.json"
    if lock.exists():
        assert load(lock) == plan
    else:
        save(lock, plan)
    return plan


def panel(rows):
    images = []
    past = []
    target = []
    a, b = np.triu_indices(4, k=1)
    for r in rows:
        x, pose = read_video((r["shard"], r["group"], r["id"], 0, r["k"]))
        t = r["indices"]
        images.append(x[t])
        xyz = pose[t[:4], :3]
        past.append(xyz[b] - xyz[a])
        target.append(diff(pose[t[-2] : t[-1] + 1])[:, :3])
    return torch.from_numpy(np.stack(images)), np.stack(past), np.stack(target)


@torch.inference_mode()
def forward(net, x):
    # Six same-view support displacements, plus the displacement of interest.
    z = net.embed(x.reshape(-1, 2, *x.shape[2:])).reshape(len(x), 6, -1)
    a, b = torch.triu_indices(4, 4, 1, device=z.device)
    pairs = torch.cat([torch.stack([z[:, a], z[:, b]], 2), z[:, None, 4:]], 1)
    c, u = net.estimate(pairs.flatten(0, 1))
    p = (u * net.scale).reshape(len(x), 7, 6, 7)
    features = (pairs[:, :, 1] - pairs[:, :, 0]).float()
    gram = features @ features.transpose(1, 2) / features.size(-1)
    return p[:, :6, -1, :3], p[:, -1, :, :3], gram


def exact(p, data):
    if p.exists():
        assert load(p) == data
    else:
        save(p, data)


def main():
    torch.set_num_threads(1)
    plan = manifest()
    x, y, t = panel(plan["rows"])
    print(len(x), np.unique([v["site"] for v in plan["rows"]], return_counts=True), flush=True)
    target = ROOT / "observations.json"
    exact(target, dict(plan=digest(ROOT / "plan.json"), past=y.tolist(), actual=t.tolist()))
    for s in SEEDS:
        for name, (folder, kind) in METHODS.items():
            f = folder / name / f"s{s}_8500.pt"
            record = load(f.with_suffix(".json"))
            assert record["weights"] == digest(f) and record["seed"] == s
            net = kind()
            net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)["state"])
            net.eval().to("cuda", memory_format=torch.channels_last)
            start, curve, gram = [
                torch.cat(z).cpu().numpy() for z in zip(*(forward(net, u.cuda()) for u in x.split(64)))
            ]
            actions = path(curve[:, -1], curve)
            assert actions.shape == t.shape and np.isfinite(actions).all()
            exact(
                ROOT / f"{name}_{s}.json",
                dict(
                    weights=digest(f),
                    proof=digest(target),
                    support=start.tolist(),
                    actions=actions.tolist(),
                    gram=gram.tolist(),
                ),
            )
            print(name, s, flush=True)


if __name__ == "__main__":
    main()
