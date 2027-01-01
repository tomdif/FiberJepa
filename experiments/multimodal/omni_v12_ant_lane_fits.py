"""Preregister visual AntMaze lane navigation with a matched inverse-only control."""

import fcntl
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

from . import omni_v12_ant_lane as lane
from . import omni_v12_ant_stride as stride
from .omni_v12_ant_stride import RGB, ROOT_A
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp

OUT = ROOT_A / "native_v1"
FIT = [3072, 3073, 3074]
EXPERIMENTS = {"full": 1.0, "inverse": 0.0}


def spec():
    return dict(
        task="visual-antmaze-medium-v0 via OGBench 1.2.1 visual-antmaze-medium-stitch-v0",
        primary="Native success within env 1000, averaged over 20 identical resets per task, five fixed tasks and three fits. Report per fit and task. Secondary paired full minus inverse.",
        development="10 starts per variant, stride model seed 0. Lookahead 14 gain 1.18. Unseen evaluation seeds.",
        implementation=file_digest(Path(__file__)),
        controller=file_digest(Path(lane.__file__)),
        trainer=file_digest(Path(stride.__file__)),
        visual=read(ROOT_A / "rhythm_dev/plan.json")["encoder"],
        graph=file_digest(ROOT_A / "route_dev/video.npz"),
        rgb_source="visual_antmaze_medium_explore_stitch_train.h5, first 5000 episodes subsampled every fifth global row, plus stride 5301 for estimating background texture",
        inputs={key: (RGB / key).stat().st_size for key in ["ep_len.npy", "action.npy", "rgb5.npy"]},
        train_seeds=FIT,
        w=EXPERIMENTS,
        goal="reset RGB",
        seed=8610000,
        reps=20,
        ahead=14.0,
        gain=1.18,
        steps=8500,
        batch=384,
        episodes=5000,
        horizon=1000,
    )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    guard = (OUT / ".lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock = OUT / "plan.json"
    if not lock.exists():
        save_json(lock, dict(start=stamp(), plan=spec()))
    assert read(lock)["plan"] == spec()
    saved = {}
    for i, seed in enumerate(FIT):
        for label in list(EXPERIMENTS) if i % 2 == 0 else list(EXPERIMENTS)[::-1]:
            assert read(lock)["plan"] == spec()
            name = f"native_v1/{label}_{seed}"
            print(stamp(), name, flush=True)
            cfg = Namespace(name=name, seed=seed, w=EXPERIMENTS[label], episodes=5000, steps=8500, batch=384)
            stride.train(cfg)
            folder = ROOT_A / name
            assert read(folder / "plan.json")["args"] == vars(cfg)
            saved[name] = file_digest(folder / "model_8500.pt")
            assert saved[name] == read(folder / "done.json")["sha"]
    if not (OUT / "weights.json").exists():
        save_json(OUT / "weights.json", dict(saved=saved, plan=file_digest(lock), time=stamp()))
    assert read(OUT / "weights.json")["saved"] == saved
    print(stamp(), "Fitted", len(saved), flush=True)

    def evaluate(name):
        assert saved[name] == file_digest(ROOT_A / name / "model_8500.pt")
        assert read(lock)["plan"] == spec()
        log = OUT / (name.split("/")[-1] + ".log")
        with log.open("a") as f:
            return subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    lane.__name__,
                    "--name",
                    name,
                    "--out",
                    name + "/evaluation",
                    "--ahead",
                    "14",
                    "--gain",
                    "1.18",
                    "--seed",
                    "8610000",
                    "--reps",
                    "20",
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
            )

    workers = [evaluate(name) for name in saved]
    codes = [p.wait() for p in workers]
    if any(codes):
        raise RuntimeError(codes)
    print(stamp(), "Finished", flush=True)


if __name__ == "__main__":
    run()
