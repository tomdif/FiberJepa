"""Freeze paired inverse+flow fits with and without visual prediction, before testing."""

import fcntl
from argparse import Namespace
from pathlib import Path

from . import omni_v12_orbit as orbit
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_polar import DATA, POLAR, STATES

OUT = POLAR / "locked_v1"
SEEDS = (3072, 3073, 3074)
ARMS = {"full": 0.65, "no_pred": 0.0}


def config():
    code = Path(__file__).parent
    return dict(
        experiment="Local-frame action prediction, primary full, shared inverse and flow losses, independent fits",
        selection="self mode only for all held-out tasks, 3-command commit, 6 predicted",
        seeds=list(SEEDS),
        arms=ARMS,
        steps=8500,
        batch=768,
        include=0.55,
        far=75,
        index=file_digest(DATA / "index.json"),
        train=file_digest(STATES),
        color=file_digest(DATA / "motor_color.json"),
        sources={
            f: file_digest(code / f"omni_v12_{f}.py")
            for f in ["orbit_fits", "polar", "orbit", "orbit_eval", "evaluate", "cross", "invariant"]
        },
        fresh="reserve first 1400 for moderate H75 110 and cross 100 using cross.sample confirm n=160. Reserve 1400:2200 for short strict 50 n=200 panel seed 0. Control previous 3072..3074 signed. Paired per fit. Secondary at step 25.",
        public="All three 100-pair CLEAR Strict manifests with full model, using registered 3-step commit. Repeated public tasks. Report separately from original signed tests.",
        development="No changes after fitting begins. Long-window masked comparison, other landing policies and new samples exploratory only.",
    )


def name(k, seed):
    return f"locked_v1/{k}_s{seed}"


def check():
    assert read(OUT / "plan.json")["config"] == config()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    guard = (OUT / ".lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = OUT / "plan.json"
    if not path.exists():
        save_json(path, dict(config=config(), when=stamp()))
    check()
    hashes = {}
    for j, seed in enumerate(SEEDS):
        for k in list(ARMS) if j % 2 == 0 else list(ARMS)[::-1]:
            check()
            n = name(k, seed)
            args = Namespace(name=n, seed=seed, steps=8500, batch=768, far=75, include=0.55, predict=ARMS[k])
            print(stamp(), n, flush=True)
            orbit.train(args)
            folder = POLAR / n
            assert read(folder / "config.json")["args"] == vars(args)
            hashes[n] = file_digest(folder / "weights.pt")
            assert read(folder / "done.json")["sha"] == hashes[n]
    check()
    if (OUT / "weights.json").exists():
        assert hashes == read(OUT / "weights.json")["fits"]
    else:
        save_json(OUT / "weights.json", dict(fits=hashes, when=stamp(), protocol=file_digest(path)))
    print(stamp(), "locked", len(hashes), flush=True)


if __name__ == "__main__":
    run()
