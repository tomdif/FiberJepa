"""Re-use direction-dependent selection without retuning on two more sites."""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_droid_binocular as binocular
from . import omni_v12_droid_directions as policy
from . import omni_v12_droid_response as response
from . import omni_v12_droid_stationary as stationary
from .omni_v12_droid_arc import SEEDS, read_video
from .omni_v12_droid_path_cache import OUT, digest, load

ROOT = OUT / "vectors"


def lock():
    manifest = binocular.select()
    source = binocular.ROOT / "plan.json"
    cfg = dict(
        source=digest(Path(__file__)),
        policy=digest(Path(policy.__file__)),
        reference=digest(source),
        training=digest(stationary.RESULT / "plan.json"),
        rows=len(manifest["rows"]),
        seeds=SEEDS,
        networks=["flow", "scramble"],
        grid=125,
        primary="Unchanged 125 product versus 125 scalar. Site-weighted absolute discrete Frechet error with all 2189 recordings. Frozen temperature .045.",
    )
    response.exact(ROOT / "plan.json", cfg)
    return cfg, manifest


def panel(rows):
    images = []
    for d in rows:
        t = d["start"]
        x = []
        for cam, k in enumerate(d["lengths"]):
            rgb, _ = read_video((d["shard"], d["partition"], d["id"], cam, k))
            assert len(rgb) == k
            x.append(rgb[[t, t + 36]])
        images.append(x)
    return torch.from_numpy(np.asarray(images))


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    cfg, manifest = lock()
    x = panel(manifest["rows"])
    for seed in SEEDS:
        for k in cfg["networks"]:
            f = stationary.RESULT / k / f"s{seed}_8500.pt"
            proof = load(f.with_suffix(".json"))
            assert digest(f) == proof["weights"] and seed == proof["seed"]
            out = ROOT / f"{k}_{seed}.json"
            if out.exists():
                assert load(out)["plan"] == digest(ROOT / "plan.json")
                continue
            m = stationary.Anchored()
            m.load_state_dict(torch.load(f, weights_only=True, map_location="cpu")["state"])
            m.eval().cuda().to(memory_format=torch.channels_last)
            tic = time.monotonic()
            paths, scores = [
                torch.cat(u).cpu().numpy() for u in zip(*(policy.solve(m, t.cuda(), k) for t in x.split(32)))
            ]
            dt = time.monotonic() - tic
            assert (
                paths.shape == (len(x), 2, 6, 7)
                and scores.shape == (len(x), 2, 250)
                and np.isfinite(paths).all()
                and np.isfinite(scores).all()
            )
            response.exact(
                out,
                dict(
                    weights=proof["weights"],
                    plan=digest(ROOT / "plan.json"),
                    curves=paths[:, :, :, :3].tolist(),
                    scores=scores.tolist(),
                    mode=k,
                    seed=seed,
                    seconds=dt,
                ),
            )
            print(seed, k, len(x), dt, flush=True)


if __name__ == "__main__":
    run()
