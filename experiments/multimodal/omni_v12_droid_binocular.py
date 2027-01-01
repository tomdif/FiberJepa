"""Confirmation on two unused public DROID shards. No held trajectory
or pose information enters prediction. Only the endpoint RGB pairs are input.
"""

from pathlib import Path

import numpy as np
import torch

from . import omni_v12_droid_recrop as crop
from . import omni_v12_droid_stationary as stationary
from . import omni_v12_droid_stereo as stereo
from .omni_v12_droid_arc import SEEDS, dataset_index, diff, read_video
from .omni_v12_droid_grasp_cache import split_sites
from .omni_v12_droid_path_cache import OUT, digest, load
from .omni_v12_droid_response import exact

ROOT = OUT / "binocular"
FRESH = [18, 34]
PRIOR = [
    2,
    5,
    8,
    9,
    10,
    11,
    12,
    13,
    16,
    17,
    19,
    22,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    32,
    35,
    36,
    38,
    42,
    46,
    48,
    52,
    58,
]


def select():
    previous = dataset_index(PRIOR)
    fresh = dataset_index(FRESH)
    assert not ({s for _, _, s, _, _ in previous} & {s for _, _, s, _, _ in fresh})
    labs, _ = split_sites()
    learned = {labs[s] for n, r, s, i, k in previous if r == "train" and n in [2, 12, 22, 32, 42, 52]}
    nobs = {(sid, i): length for n, role, sid, i, length in fresh}
    rows = []
    for n, role, sid, i, k in fresh:
        if i or labs[sid] in learned or (sid, 1) not in nobs:
            continue
        z = nobs[sid, 1]
        size = min(k, z)
        if size < 37:
            continue
        t = int(sid[24:32], 16) % (size - 36)
        rows.append(dict(shard=n, partition=role, id=sid, site=labs[sid], lengths=[k, z], start=t))
    assert len(rows) > 200
    spec = dict(
        rows=rows,
        source=digest(Path(__file__)),
        cache={str(i): digest(OUT / f"cache_{i:02}.json") for i in FRESH},
        earlier=PRIOR,
        excluded=sorted(learned),
        seeds=SEEDS,
        modes=["flow", "scramble", "pin"],
        stereo=digest(Path(stereo.__file__)),
        recrop=digest(Path(crop.__file__)),
        training=digest(stationary.RESULT / "plan.json"),
        primary="Flow with soft evidence versus equal path average, two cameras. Absolute discrete Frechet distance in mm, all eligible recordings, equal site weights. Single-camera soft scoring over eight variants versus their mean as secondary. No outcome filtering.",
    )
    exact(ROOT / "plan.json", spec)
    return spec


def data(spec):
    images = []
    truth = []
    for d in spec["rows"]:
        t = d["start"]
        x = []
        for cam, k in enumerate(d["lengths"]):
            rgb, motion = read_video((d["shard"], d["partition"], d["id"], cam, k))
            assert len(rgb) == k
            x.append(rgb[[t, t + 36]])
        images.append(x)
        truth.append(diff(motion[t : t + 37])[:, :3])
    return torch.from_numpy(np.asarray(images)), np.stack(truth)


def infer(m, x, k):
    y, values = stereo.solve(m, x, k)
    paths = y[..., :3]
    scores = torch.softmax(values / 0.045, dim=-1)
    turns = stereo.mix(paths, torch.linspace(0.0, 1.0, 9, device=x.device))
    out = dict(first=paths[:, 0], second=paths[:, 1], average=paths.mean(1))
    if k != "pin":
        out.update(
            check=torch.einsum("bh,bhtc->btc", scores[:, 0], turns),
            mismatch=torch.einsum("bh,bhtc->btc", scores[:, 1], turns),
        )
        bank, ranking = crop.candidates(m, x[:, 0])
        for h in (8, 16):
            w = torch.softmax(ranking[:, :, :h] / 0.045, dim=-1)
            out[f"mean{h}"] = bank[:, :h].mean(1)
            out[f"score{h}"] = torch.einsum("bh,bhtc->btc", w[:, 0], bank[:, :h])
    return {name: val.cpu() for name, val in out.items()}


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    spec = select()
    x, y = data(spec)
    print(len(x), "new synchronized camera pairs", flush=True)
    exact(ROOT / "observed.json", dict(plan=digest(ROOT / "plan.json"), actual=y.tolist()))
    for s in SEEDS:
        for k in spec["modes"]:
            f = stationary.RESULT / k / f"s{s}_8500.pt"
            out = ROOT / f"{k}_{s}.json"
            if out.exists():
                assert load(out)["plan"] == digest(ROOT / "plan.json")
                continue
            assert digest(f) == load(f.with_suffix(".json"))["weights"]
            m = stationary.Anchored()
            m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)["state"])
            m.eval().cuda().to(memory_format=torch.channels_last)
            v = [infer(m, b.cuda(), k) for b in x.split(64)]
            pred = {j: torch.cat([p[j] for p in v]).tolist() for j in v[0]}
            exact(out, dict(plan=digest(ROOT / "plan.json"), weights=digest(f), mode=k, fit=s, curves=pred))
            print(s, k, flush=True)


if __name__ == "__main__":
    run()
