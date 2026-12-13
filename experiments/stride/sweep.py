"""Test contact-aware timing rules in the published Cube evaluator."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .control import RULES
from .panel import data, identity
from .phase import PHASES, Schedule
from .trial import FITS, OUT, SIZE, batch_eval


@torch.no_grad()
def run(split, rules, seeds, device="cuda", out=OUT):
    import stable_worldmodel as swm

    from fiber.hbench import REPO
    from scripts.run_hjepa import build_policy

    torch.set_num_threads(2)
    if (REPO / "stable_worldmodel").resolve() != Path(swm.__file__).resolve().parent:
        raise ValueError("Use the pinned Stable WorldModel fork")
    cfg = yaml.safe_load((REPO / "h_jepa/config/eval/cube_flat.yaml").read_text())
    raw = data(split)
    rows = identity(raw)
    dest = out / split
    dest.mkdir(exist_ok=True, parents=True)
    sources = [
        Path(__file__).with_name(f"{name}.py")
        for name in ("trial", "control", "panel", "phase", "sweep")
    ]
    sources.extend(map(Path, ["scripts/native_h.py", "fiber/neural.py", "scripts/run_hjepa.py"]))
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    n = len(rows)
    if n % SIZE:
        raise ValueError("Use complete batches")
    start = time.monotonic()
    for seed in seeds:
        base = build_policy("cube", seed, device)
        for name in rules:
            path = dest / f"{name}_{seed}.npz"
            if path.exists():
                continue
            policy = Schedule(base, name)
            np.random.seed(seed)
            torch.manual_seed(seed)
            results = []
            for i in range(0, n, SIZE):
                results.append(batch_eval(swm, policy, raw, i, cfg))
            hits, actions = (np.concatenate(items) for items in zip(*results, strict=True))
            meta = dict(
                split=split,
                seed=seed,
                rule=name,
                model=base.meta["ckpt"],
                n=n,
                rows=rows,
                source=source,
            )
            temporary = path.with_suffix(".partial")
            with temporary.open("xb") as f:
                np.savez_compressed(
                    f,
                    first=hits,
                    actions=actions,
                    record=np.frombuffer(
                        json.dumps(meta, sort_keys=True, allow_nan=False).encode(), np.uint8
                    ),
                )
            temporary.replace(path)
            print(
                "Pace",
                name,
                seed,
                *[int(((hits > 0) & (hits <= h)).sum()) for h in (10, 15, 20, 25, 30)],
                round(float(np.where(hits, hits, 30).mean()), 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=["dev", "public", "reserve"])
    cli.add_argument("--rules", choices=[*RULES, *PHASES], nargs="+", default=list(PHASES))
    cli.add_argument("--seeds", choices=FITS, nargs="+", type=int, default=[0])
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--out", type=Path, default=OUT)
    run(**vars(cli.parse_args()))
