"""Isolate long-window replay sampling from the effect of removing the goal effector."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import omni_v12_control as control
from . import omni_v12_invariant as invariant
from .omni_v12_cache import file_digest
from .omni_v12_invariant import CACHE, DATA, far


def run(a):
    cfg = argparse.Namespace(
        cache=CACHE,
        index=DATA / "index.json",
        out=DATA / a.name,
        device="cuda",
        seed=a.seed,
        visual="spatial",
        chunk=6,
        gap=30,
        drop=0.5,
        lr=0.0007,
        noise=0.03,
        forward=0.25,
        local=0.35,
        steps=5000,
        interval=1000,
        batch=128,
        arrival=0.0,
        cumulative=0.0,
        mode="far_unmasked",
        trainer=file_digest(Path(__file__)),
        sampler=file_digest(Path(invariant.__file__)),
    )
    with patch.object(control, "batch", far):
        control.train(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="unmasked_far_s0")
    run(parser.parse_args())
