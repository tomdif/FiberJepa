"""Refit three RGB controllers after blocking the Planning from Imitation episodes.
The inverse-only control uses identical draws and no forward loss.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import omni_v12_control as direct
from .omni_v12_cache import file_digest
from .omni_v12_cycle import ROOT, read
from .omni_v12_hjepa_clean import Subset
from .omni_v12_pfi_split import OUT, SEEDS, register


def restricted(base, ids):
    def draw(cache, rng, model, n, dev, gap, drop, arrival, layout):
        if layout is None:
            cache = tuple(Subset(x, ids) for x in cache)
        else:
            # Restrict episode offsets BEFORE the batch sampler sees them.
            layout = tuple(x[ids] for x in layout)
        return base(cache, rng, model, n, dev, gap, drop, arrival, layout)

    return draw


def fit(task, seed, method):
    _, ids = register(task)
    dst = OUT / task
    ref = "replication_v1/coherence" if task == "cube" else "replication_baseline/baseline"
    f = ROOT / task / f"{ref}_s{seed}" / "run.json"
    cfg = read(f)
    assert cfg.pop("source_sha256") == file_digest(Path(direct.__file__))
    assert cfg.pop("index_sha256") == file_digest(Path(cfg["index"]))
    cfg.pop("parameters")
    if task == "cube":
        assert cfg.pop("visual_source_sha256") == file_digest(
            Path(__file__).with_name("omni_v12_coherence.py")
        )
    folder = dst / f"{method}_{seed}"
    if method == "inverse":
        cfg["forward"] = 0.0
    cfg.update(
        out=folder,
        cache=Path(cfg["cache"]),
        index=Path(cfg["index"]),
        split=file_digest(dst / "panels.json"),
        driver=file_digest(Path(__file__)),
        recipe=file_digest(f),
    )
    if not (folder / "done.json").exists():
        with patch.object(direct, "batch", restricted(direct.batch, ids)):
            direct.train(argparse.Namespace(**cfg))
    saved = read(folder / "run.json")
    assert all(saved[k] == (str(v) if isinstance(v, Path) else v) for k, v in cfg.items() if k != "out")
    print(task, seed, method, "ready", file_digest(folder / f"model_{cfg['steps']}.pt"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["cube", "tworoom", "reacher"], required=True)
    p.add_argument("--method", choices=["joint", "inverse"], required=True)
    a = p.parse_args()
    for seed in SEEDS:
        fit(a.task, seed, a.method)
