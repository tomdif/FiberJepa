"""Reserve and public comparisons after freezing the study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .policies import METHODS, create, weights
from .sources import DOC, digest, identity, require, source
from .trial import FITS, OUT, SIZE, batch_eval


@torch.inference_mode()
def run(split, arms, seeds, device):
    import stable_worldmodel as swm

    from fiber.hbench import REPO

    from .lock import verify

    verify()
    torch.set_num_threads(2)
    require(
        (REPO / "stable_worldmodel").resolve() == Path(swm.__file__).resolve().parent, "World fork"
    )
    raw = source(split)
    n = len(raw["data"])
    cfg = yaml.safe_load((REPO / "h_jepa/config/eval/cube_flat.yaml").read_text())
    require(n % SIZE == 0, "Incomplete batch")
    dest = OUT / split
    dest.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for arm in arms:
            path = dest / f"{arm}_{seed}.npz"
            meta = dict(
                lock=digest(DOC / "lock.json"),
                model=digest(weights(arm, seed)),
                split=split,
                rule=arm,
                seed=seed,
                rows=identity(raw),
                n=n,
            )
            if path.exists():
                with np.load(path, allow_pickle=False) as v:
                    require(meta == json.loads(v["record"].tobytes()), "Stale result")
                continue
            policy = create(arm, seed, device)
            np.random.seed(seed)
            torch.manual_seed(seed)
            entries = [batch_eval(swm, policy, raw, i, cfg) for i in range(0, n, SIZE)]
            first, actions = (np.concatenate(x) for x in zip(*entries, strict=True))
            require(np.isfinite(actions).all() and np.abs(actions).max() <= 1, "Invalid action")
            tmp = path.with_suffix(".part")
            with tmp.open("xb") as f:
                np.savez_compressed(
                    f,
                    first=first,
                    actions=actions,
                    record=np.frombuffer(
                        json.dumps(meta, sort_keys=True, allow_nan=False).encode(), np.uint8
                    ),
                )
            tmp.replace(path)
            print("Verified", split, arm, seed, n, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=["reserve", "public"])
    cli.add_argument("--arms", nargs="+", choices=METHODS, default=list(METHODS))
    cli.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=list(FITS))
    cli.add_argument("--device", default="cuda")
    run(**vars(cli.parse_args()))
