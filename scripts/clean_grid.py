"""Learn the two-room local interaction costs in a separate directory."""

import contextlib
import json

import torch

from fiber.data import SEEDS
from fiber.evaluate import sha
from fiber.grid import train_grid
from scripts.grid_cache import grid_data
from scripts.restricted import BASE, ROOT, isolate

if __name__ == "__main__":
    torch.set_num_threads(2)
    wd = BASE / "tworoom"
    d = wd / "data"
    d.mkdir(exist_ok=True, parents=True)
    target = BASE / "models"
    target.mkdir(exist_ok=True)
    if not (wd / "models").exists():
        (wd / "models").symlink_to(target, target_is_directory=True)
    assert (wd / "models").resolve() == target.resolve()
    for name in ["tworoom.h5", "tworoom.optical.npy"]:
        p = d / name
        if not p.exists():
            p.symlink_to(ROOT / "data" / name)
        assert p.resolve() == ROOT / "data" / name
    spec = json.loads((BASE / "tworoom_920809.json").read_text())
    with contextlib.chdir(wd), isolate():
        grid_data("tworoom", 800)
        for seed in SEEDS:
            p = train_grid("tworoom", seed)
            episodes = torch.load(p, weights_only=True, map_location="cpu")["episodes"]
            assert len(episodes) == 800 and set(episodes) <= set(spec["training"])
            print(seed, sha(p), flush=True)
