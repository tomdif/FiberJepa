"""Collect calibrated camera views of random rows of OGBench's offline play data.

Only offline training/validation examples, never an evaluation reset, supply
cube labels. The raw observation is used here for offline chart supervision.
"""

import argparse
import time

import numpy as np

from fiber.multi.bench import ROOT, close


def generate(count, n, validation, view):
    if count in (4, 8):
        from fiber.multi.large import make, play
    else:
        from fiber.multi.bench import make, play
    t = time.monotonic()
    with np.load(play(count, validation)) as data:
        qpos = data["qpos"]
        qvel = data["qvel"]
        obs = data["observations"]
    rows = np.random.default_rng(125647 + int(validation)).choice(len(obs), n, replace=False)
    folder = ROOT / (f"{view}{count}" + ("_val" if validation else ""))
    folder.mkdir(exist_ok=True)
    if view == "rgb":
        env = make(count)
    else:
        assert count in (2, 3)
        import gymnasium as gym
        import ogbench  # noqa: F401

        env = gym.make(
            f"visual-cube-{'double' if count == 2 else 'triple'}-v0", render_mode="rgb_array"
        )
    try:
        env.reset(seed=1600, options={"task_id": 1})
        base = env.unwrapped
        raw = base.render(camera="front_pixels")
        rgb = np.lib.format.open_memmap(
            folder / "rgb.npy", mode="w+", shape=(n, *raw.shape), dtype=np.uint8
        )
        for j, r in enumerate(rows):
            base.set_state(qpos[r], qvel[r])
            rgb[j] = base.render(camera="front_pixels")
            if j % 2500 == 0:
                print(count, n, j, "seconds", round(time.monotonic() - t, 2), flush=True)
        rgb.flush()
        del rgb
        np.savez(folder / "obs.npz", obs=obs[rows], rows=rows)
        print("cached", folder, "seconds", round(time.monotonic() - t, 2), flush=True)
    finally:
        close(env)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--val", action="store_true")
    p.add_argument("--view", choices=["rgb", "pixels"], default="rgb")
    a = p.parse_args()
    generate(a.count, a.n, a.val, a.view)
